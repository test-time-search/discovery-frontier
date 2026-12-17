from __future__ import annotations

import importlib.util
import os
import sys
import traceback
from pathlib import Path
from types import ModuleType, SimpleNamespace

import pytest
import torch

from openevolve_adapted.examples.gpu_mode import local_backend


ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def mla_eval(monkeypatch):
    # Import the actual evaluator without candidate code or CUDA allocations.
    for name, attributes in {
        "utils": {"set_seed": lambda _: None},
        "task": {"TestSpec": dict},
        "submission": {"custom_kernel": lambda _: None},
        "reference": {"check_implementation": lambda _: "", "generate_input": lambda **_: None},
    }.items():
        module = ModuleType(name)
        module.__dict__.update(attributes)
        monkeypatch.setitem(sys.modules, name, module)
    spec = importlib.util.spec_from_file_location(
        "mla_eval_failure_test", ROOT / "openevolve_adapted/examples/gpu_mode/lib/mla-decode/eval.py"
    )
    module = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, spec.name, module)
    spec.loader.exec_module(module)
    return module


def _failed_run(module, callback):
    read_fd, write_fd = os.pipe()
    try:
        with module.PopcornOutput(write_fd):
            callback()
    except Exception:
        stderr = traceback.format_exc()
    else:
        pytest.fail("Expected injected evaluator exception")
    with os.fdopen(read_fd) as reader:
        verdict = dict(line.strip().split(": ", 1) for line in reader if line.strip())
    return SimpleNamespace(success=False, passed=False, exit_code=1, stderr=stderr, result=verdict)


def _evaluate(run, stage="leaderboard"):
    passed = SimpleNamespace(success=True, passed=True, exit_code=0, stderr="", result={})
    return local_backend.evaluate_full_result(
        result=SimpleNamespace(success=True, runs={
            "test": SimpleNamespace(run=run if stage == "test" else passed),
            "leaderboard": SimpleNamespace(run=run),
        }),
        task=SimpleNamespace(ranking_by="last"), score_scale=5000.0,
        environment={"gpu_type_match": True},
    )


@pytest.mark.parametrize("stage", ["test", "leaderboard"])
@pytest.mark.parametrize("boundary,phase", [
    ("check_implementation", "reference_check"),
    ("generate_input", "input_generation"),
])
def test_verifier_oom_keeps_phase_traceback_exit_and_never_scores(mla_eval, monkeypatch, stage, boundary, phase):
    def trusted_verifier_work(_):
        raise torch.OutOfMemoryError("CUDA out of memory. Tried to allocate 24.00 GiB")

    monkeypatch.setattr(mla_eval, f"_{boundary}", trusted_verifier_work)
    monkeypatch.setattr(local_backend, "compute_score_seconds_from_leaderboard",
                        lambda *_: pytest.fail("Must not score a crashed verifier"))
    run = _failed_run(mla_eval, lambda: getattr(mla_eval, boundary)(None))
    payload = _evaluate(run, stage)
    assert payload["status"] == "verifier_out_of_memory"
    assert payload["infrastructure_status"] == "failed"
    assert payload["error_type"] == "gpu_verifier_out_of_memory"
    assert payload["details"]["stage"] == stage
    assert payload["details"]["verifier_error_phase"] == phase
    assert f"{stage}/{phase}" in payload["message"]
    assert payload["details"]["exit_code"] == 1
    assert payload["details"]["stderr"] == run.stderr
    assert "torch.OutOfMemoryError" in run.stderr
    assert "24.00 GiB" in run.stderr
    assert payload["normalized_metrics"]["raw_score"] is None


@pytest.mark.parametrize("stage", ["test", "leaderboard"])
def test_candidate_oom_is_not_verifier_infrastructure_failure(mla_eval, stage):
    def candidate():
        raise torch.OutOfMemoryError("CUDA out of memory")

    run = _failed_run(mla_eval, candidate)
    payload = _evaluate(run, stage)
    assert run.result == {}
    assert payload["status"] == f"{stage}_execution_failed"
    assert "infrastructure_status" not in payload
    assert payload["details"]["stderr"] == run.stderr
    assert "benchmark-count" not in payload["message"]


def test_other_check_exceptions_are_not_mislabeled_as_oom(mla_eval, monkeypatch):
    def malformed_candidate_output(_):
        raise ValueError("not enough values to unpack")

    monkeypatch.setattr(mla_eval, "_check_implementation", malformed_candidate_output)
    run = _failed_run(mla_eval, lambda: mla_eval.check_implementation(None))
    payload = _evaluate(run)
    assert payload["status"] == "leaderboard_execution_failed"
    assert "infrastructure_status" not in payload
    assert "ValueError" in payload["details"]["stderr"]


@pytest.mark.parametrize("stage", ["test", "leaderboard"])
def test_numeric_rejection_retains_candidate_failure(stage):
    payload = _evaluate(SimpleNamespace(
        success=True, passed=False, exit_code=112, stderr="",
        result={"check": "fail", "test.0.error": "mismatch found on MLA output"},
    ), stage)
    assert payload["status"] == "correctness_failed"
    assert "infrastructure_status" not in payload
    assert payload["normalized_metrics"]["correctness"] == 0.0


def test_success_score_and_reward_are_unchanged():
    payload = _evaluate(SimpleNamespace(
        success=True, passed=True, exit_code=0, stderr="",
        result={"benchmark-count": "1", "benchmark.0.mean": "3741265"},
    ))
    assert payload["status"] == "success"
    assert payload["normalized_metrics"]["raw_score"] == pytest.approx(3741.265)
    assert payload["normalized_metrics"]["reward"] == pytest.approx(5000.0 / 3741.265)
    assert "infrastructure_status" not in payload


def test_failed_leaderboard_exit_is_checked_even_if_success_flag_is_wrong(monkeypatch):
    monkeypatch.setattr(local_backend, "compute_score_seconds_from_leaderboard",
                        lambda *_: pytest.fail("A nonzero exit must not enter scoring"))
    payload = _evaluate(SimpleNamespace(success=True, passed=True, exit_code=1, stderr="crashed", result={}))
    assert payload["status"] == "leaderboard_execution_failed"


@pytest.mark.parametrize("reference_oom", [True, False])
def test_verifier_classification_reaches_gym_audit_and_v2(mla_eval, monkeypatch, reference_oom):
    monkeypatch.syspath_prepend(str(ROOT / "openevolve_adapted"))
    from openevolve.evolving_gym.single_task_gym import SingleTaskEvolvingGym
    from openevolve_adapted.examples.gpu_mode.evaluators.evaluator_modular import (
        _evaluation_result_from_local_payload,
    )

    def fail(_=None):
        raise torch.OutOfMemoryError("CUDA out of memory")

    monkeypatch.setattr(mla_eval, "_check_implementation", fail)
    callback = (lambda: mla_eval.check_implementation(None)) if reference_oom else fail
    result = _evaluation_result_from_local_payload(_evaluate(_failed_run(mla_eval, callback)), "candidate")
    failures, evidence = [], []
    gym = SimpleNamespace(
        _tt_sampler=SimpleNamespace(get_state=lambda _: object()),
        _active_tt_discover_family=lambda: None,
        _tt_record_failure=lambda context, **kw: failures.append(kw) or [],
        tt_execution_evidence_v2_enabled=True,
    )
    monkeypatch.setattr(SingleTaskEvolvingGym, "_record_tt_execution_evidence_v2_child",
                        lambda self, **kw: evidence.append(kw))
    status = SingleTaskEvolvingGym._tt_update_from_result(
        gym, {"state_id": "parent"}, SimpleNamespace(id="child"), result.metrics, result.artifacts,
    )
    assert status == "rejected_recorded"
    assert failures[0]["evaluation_completed"] is not reference_oom
    expected_error = "gpu_verifier_out_of_memory" if reference_oom else "correctness_nonpositive"
    assert evidence[0]["infrastructure_status"] == ("failed" if reference_oom else "ok")
    assert evidence[0]["evaluation_status"] == ("not_completed" if reference_oom else "completed")
    assert evidence[0]["error_type"] == expected_error
    assert result.artifacts["tt_batch_audit"]["error_type"] == expected_error
    assert result.artifacts["verifier_details"]["stage"] == "leaderboard"
    assert result.artifacts["verifier_details"]["exit_code"] == 1
    assert "CUDA out of memory" in result.artifacts["verifier_details"]["stderr"]
