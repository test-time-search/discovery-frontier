"""CPU-only evidence persistence tests using the existing rollout test stubs."""

import ast
import builtins
import gzip
import json
from argparse import ArgumentParser
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest

from test_tt_two_phase_rollout import Sample, _args, _install_fake_state, _run, _Tokenizer, sglang_rollout


def _read_records(directory):
    records = []
    for path in sorted(directory.glob("*.json.gz")):
        with gzip.open(path, "rt", encoding="utf-8") as stream:
            records.append(json.load(stream))
    return records


def _output(tokens, *, text="backend response", finish=None, completion_tokens=None):
    return {
        "text": text,
        "output_ids": list(tokens),
        "meta_info": {
            "output_token_logprobs": [(-0.123456, token) for token in tokens],
            "completion_tokens": len(tokens) if completion_tokens is None else completion_tokens,
            "finish_reason": finish or {"type": "stop", "matched": 151645},
            "prompt_tokens": 1,
            "num_retractions": 3,
        },
    }


def _sample():
    return Sample(
        prompt="SECRET PROMPT",
        index=17,
        group_index=2,
        session_id="session-17",
        metadata={"tt_context": {"rollout_id": 0, "child_attempt_id": "child-17"}},
    )


def _setup(monkeypatch):
    _install_fake_state(monkeypatch, _Tokenizer({"SECRET PROMPT": [1], "</think>": [800, 801]}))


def test_diagnostics_cli_flag_defaults_to_none():
    source = Path(__file__).resolve().parents[1] / "slime/utils/arguments.py"
    tree = ast.parse(source.read_text())
    call = next(
        node
        for node in ast.walk(tree)
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Attribute)
        and node.func.attr == "add_argument"
        and node.args
        and isinstance(node.args[0], ast.Constant)
        and node.args[0].value == "--tt-generation-diagnostics-dir"
    )
    parser = ArgumentParser()
    # Execute only the real add_argument expression, never the GPU-facing module.
    eval(compile(ast.Expression(call), str(source), "eval"), {"parser": parser, "str": str})
    assert parser.parse_args([]).tt_generation_diagnostics_dir is None
    assert parser.parse_args(["--tt-generation-diagnostics-dir", "/shared/evidence"]).tt_generation_diagnostics_dir == "/shared/evidence"


def test_disabled_diagnostics_do_not_import_or_write(monkeypatch, tmp_path):
    _setup(monkeypatch)
    real_import = builtins.__import__

    def guarded_import(name, *args, **kwargs):
        assert name != "slime.utils.tt_generation_diagnostics"
        return real_import(name, *args, **kwargs)

    async def post(*_args, **_kwargs):
        return _output([10])

    monkeypatch.setattr(builtins, "__import__", guarded_import)
    monkeypatch.setattr(sglang_rollout, "post", post)
    result = _run(sglang_rollout.generate(_args(), _sample(), {"max_new_tokens": 16}))
    assert result.response == "<decoded-response>"
    assert list(tmp_path.iterdir()) == []


def test_opt_in_capture_preserves_actual_request_ids(monkeypatch, tmp_path):
    _setup(monkeypatch)
    requests = []

    async def post(_url, payload, **_kwargs):
        requests.append(payload)
        return _output([10])

    monkeypatch.setattr(sglang_rollout, "post", post)
    args = _args(tt_generation_diagnostics_dir=str(tmp_path), tt_capture_input_ids=True)
    _run(sglang_rollout.generate(args, _sample(), {"max_new_tokens": 16}))
    record = _read_records(tmp_path)[0]
    assert record["request"]["input_token_ids"] == requests[0]["input_ids"]
    assert record["request"]["sampling_params"] == requests[0]["sampling_params"]


def test_both_phases_preserve_raw_and_processed_responses(monkeypatch, tmp_path):
    _setup(monkeypatch)
    calls = []

    async def post(_url, payload, **_kwargs):
        calls.append(payload)
        if len(calls) == 1:
            return _output([10, 11], text="backend thinking", finish={"type": "length", "length": 2})
        first = _read_records(tmp_path)
        assert len(first) == 1
        assert first[0]["processing_status"] == "phase_processed"
        assert first[0]["raw"]["text"] == "backend thinking"
        return _output([12], text="backend final", finish={"type": "stop", "matched": 151645})

    monkeypatch.setattr(sglang_rollout, "post", post)
    args = _args(tt_generation_diagnostics_dir=str(tmp_path), tt_phase1_max_tokens=3)
    result = _run(sglang_rollout.generate(args, _sample(), {
        "max_new_tokens": 16, "stop_token_ids": [151645], "no_stop_trim": True,
    }))
    records = {record["phase"]: record for record in _read_records(tmp_path)}
    assert set(records) == {"phase1", "phase2"}
    first, second = records["phase1"], records["phase2"]
    assert first["schema_version"] == "tt_generation_diagnostics_v1"
    assert first["sample"]["index"] == 17
    assert first["sample"]["rollout_id"] == 0
    assert first["sample"]["session_id"] == "session-17"
    assert first["sample"]["child_attempt_id"] == "child-17"
    assert first["request"]["input_token_count"] == 1
    assert first["request"]["max_new_tokens"] == 2
    assert first["request"]["no_stop_trim"] is True
    assert first["raw"]["logprob_token_ids"] == [10, 11]
    assert first["raw"]["output_ids"] == [10, 11]
    assert first["raw"]["num_retractions"] == 3
    assert first["processed"]["run_phase2"] is True
    assert first["processed"]["completion_count_matches_parsed"] is True
    assert second["raw"]["finish_reason"] == {"type": "stop", "matched": 151645}
    assert "</think>" in second["processed"]["forced_final_prefill"]
    assert second["processed"]["prefill_token_count"] == 4
    assert second["request"]["input_token_count"] == 7
    assert second["processed"]["cumulative_response_before_renderer"].endswith("backend final")
    for record in records.values():
        assert record["processing_status"] == "complete"
        assert record["final"]["response"] == result.response == "<decoded-response>"
        assert record["final"]["two_phase"]["phase2_started"] is True
        assert "input_token_ids" not in record["request"]
        assert "sampling_params" not in record["request"]
        assert "SECRET PROMPT" not in json.dumps(record)
        assert "-0.123456" not in json.dumps(record)
    assert not list(tmp_path.glob(".*"))


def test_length_mismatch_is_recorded_without_changing_phase2_decision(monkeypatch, tmp_path):
    _setup(monkeypatch)

    async def post(*_args, **_kwargs):
        output = _output([10], completion_tokens=12, text="complete backend text")
        output["output_ids"] = [8, 9, 10]
        return output

    monkeypatch.setattr(sglang_rollout, "post", post)
    result = _run(sglang_rollout.generate(
        _args(tt_generation_diagnostics_dir=str(tmp_path)), _sample(), {"max_new_tokens": 16},
    ))
    record, = _read_records(tmp_path)
    assert record["raw"]["text"] == "complete backend text"
    assert record["raw"]["completion_tokens"] == 12
    assert record["raw"]["output_ids"] == [8, 9, 10]
    assert record["raw"]["logprob_token_ids"] == [10]
    assert record["processed"]["completion_count_matches_parsed"] is False
    assert record["processed"]["output_ids_match_parsed"] is False
    assert record["processed"]["run_phase2"] is False
    assert result.metadata["tt_two_phase"]["phase2_started"] is False


@pytest.mark.parametrize("broken_phase", ["phase1", "phase2"])
def test_raw_response_survives_logprob_parse_failure(monkeypatch, tmp_path, broken_phase):
    _setup(monkeypatch)
    calls = []

    async def post(*_args, **_kwargs):
        calls.append(None)
        if broken_phase == "phase2" and len(calls) == 1:
            return _output([10, 11], finish={"type": "length"})
        output = _output([12], text="raw text survives malformed token logprobs")
        output["meta_info"]["output_token_logprobs"] = [[-0.1]]
        return output

    monkeypatch.setattr(sglang_rollout, "post", post)
    with pytest.raises(IndexError):
        _run(sglang_rollout.generate(
            _args(tt_generation_diagnostics_dir=str(tmp_path), tt_phase1_max_tokens=3),
            _sample(), {"max_new_tokens": 16},
        ))
    record = next(record for record in _read_records(tmp_path) if record["phase"] == broken_phase)
    assert record["processing_status"] == "parsing_failed"
    assert record["raw"]["text"] == "raw text survives malformed token logprobs"
    assert record["raw"]["output_ids"] == [12]
    assert record["raw"]["logprob_token_ids_parse_error"]["type"] == "IndexError"
    assert record["processing_error"]["type"] == "IndexError"
    assert "final" not in record


def test_raw_response_survives_renderer_failure(monkeypatch, tmp_path):
    _setup(monkeypatch)

    async def post(*_args, **_kwargs):
        return _output([10], text="original raw backend text")

    def broken_renderer(*_args):
        raise ValueError("tokenizer decode failed")

    monkeypatch.setattr(sglang_rollout, "post", post)
    monkeypatch.setattr(sglang_rollout, "extract_tt_response_text", broken_renderer)
    with pytest.raises(ValueError, match="tokenizer decode failed"):
        _run(sglang_rollout.generate(
            _args(tt_generation_diagnostics_dir=str(tmp_path)), _sample(), {"max_new_tokens": 16},
        ))
    record, = _read_records(tmp_path)
    assert record["processing_status"] == "phase_processed"
    assert record["raw"]["text"] == "original raw backend text"
    assert record["processed"]["cumulative_response_before_renderer"] == "original raw backend text"
    assert "final" not in record


def test_persistence_failure_is_not_suppressed(monkeypatch, tmp_path):
    _setup(monkeypatch)
    occupied_path = tmp_path / "not-a-directory"
    occupied_path.touch()

    async def post(*_args, **_kwargs):
        return _output([10])

    monkeypatch.setattr(sglang_rollout, "post", post)
    with pytest.raises(FileExistsError):
        _run(sglang_rollout.generate(
            _args(tt_generation_diagnostics_dir=str(occupied_path)), _sample(), {"max_new_tokens": 16},
        ))


def test_concurrent_identical_sample_ids_never_overwrite(tmp_path):
    from slime.utils.tt_generation_diagnostics import GenerationPhaseDiagnostic

    def save(index):
        diagnostic = GenerationPhaseDiagnostic(
            tmp_path, sample=_sample(), payload={"input_ids": [1], "sampling_params": {"max_new_tokens": 3}},
            output=_output([index], text=f"response-{index}"), phase="phase1", evaluation=False,
            renderer_style="qwen38_medium",
        )
        return diagnostic.path

    with ThreadPoolExecutor(max_workers=4) as executor:
        paths = list(executor.map(save, range(16)))
    assert len(set(paths)) == 16
    records = _read_records(tmp_path)
    assert {record["raw"]["text"] for record in records} == {f"response-{index}" for index in range(16)}
    assert not list(tmp_path.glob(".*"))


def test_batch_audit_execution_identity_overrides_prompt_context(tmp_path):
    from slime.utils.tt_generation_diagnostics import GenerationPhaseDiagnostic

    sample = _sample()
    sample.metadata["tt_batch_audit"] = {
        "rollout_id": 3,
        "child_attempt_id": "audited-child-17",
        "audit_attempt_uuid": "attempt-3",
    }
    GenerationPhaseDiagnostic(
        tmp_path, sample=sample, payload={"input_ids": [1], "sampling_params": {"max_new_tokens": 3}},
        output=_output([10]), phase="phase1", evaluation=False, renderer_style="qwen38_medium",
    )
    record, = _read_records(tmp_path)
    assert record["sample"]["rollout_id"] == 3
    assert record["sample"]["child_attempt_id"] == "audited-child-17"
    assert record["sample"]["audit_attempt_uuid"] == "attempt-3"


def test_request_timing_is_recorded_and_input_ids_are_opt_in(tmp_path):
    from slime.utils.tt_generation_diagnostics import GenerationPhaseDiagnostic

    for persist in (False, True):
        diagnostic = GenerationPhaseDiagnostic(
            tmp_path, sample=_sample(), payload={"input_ids": [1, 2], "sampling_params": {"max_new_tokens": 3}},
            output=_output([10]), phase="phase1", evaluation=False, renderer_style="qwen38_xhigh",
            started_at_unix_s=100.25, response_received_at_unix_s=123.5, persist_input_ids=persist,
        )
        assert diagnostic.record["request"]["started_at_unix_s"] == 100.25
        assert diagnostic.record["raw"]["response_received_at_unix_s"] == 123.5
        assert ("input_token_ids" in diagnostic.record["request"]) is persist
        if persist:
            assert diagnostic.record["request"]["input_token_ids"] == [1, 2]
            assert diagnostic.record["request"]["sampling_params"] == {"max_new_tokens": 3}
