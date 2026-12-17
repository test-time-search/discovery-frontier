from __future__ import annotations

import asyncio
from pathlib import Path
from types import SimpleNamespace

import pytest

from openevolve.database import Program
from openevolve.evaluator import Evaluator
from openevolve.evolving_gym.single_task_gym import SingleTaskEvolvingGym
from openevolve.phased_verifier import (
    AdoptedExternalEvaluation,
    ConsumedExternalEvaluation,
    ExternalEvaluationPayload,
    PhasedEvaluationBatch,
    PreparedExternalEvaluation,
    PreparedTerminalFailure,
)


_GPU_BUILDER = "openevolve_adapted.examples.gpu_mode.prompt_builder:build_trimul_prompt"


def _gpu_gym() -> SingleTaskEvolvingGym:
    gym = object.__new__(SingleTaskEvolvingGym)
    gym.evolving_gym_mode = "tt_discover"
    gym.config = SimpleNamespace(
        language="python",
        diff_based_evolution=True,
        max_code_length=100_000,
        prompt=SimpleNamespace(builder_ref=_GPU_BUILDER),
        template_variables={"PROBLEM_TYPE": "trimul"},
    )
    gym.database = SimpleNamespace(programs={})
    gym.log_prompts = False
    return gym


def _parent() -> Program:
    return Program(
        id="parent",
        code="def run():\n    return 0\n",
        language="python",
        metrics={"reward": 0.0},
    )


def test_prepare_is_mutation_free_for_terminal_and_external_children():
    gym = _gpu_gym()
    gym._tt_record_failure = lambda *_args, **_kwargs: (_ for _ in ()).throw(
        AssertionError("prepare mutated sampler/evidence")
    )
    context = {"state_id": "state-0", "nested": {"value": 1}}

    terminal = gym.prepare_response_for_external_verifier(
        "no code block",
        _parent(),
        context,
        child_program_id="child-terminal",
    )
    assert isinstance(terminal, PreparedTerminalFailure)
    assert terminal.child_program_id == "child-terminal"
    assert terminal.error_type == "no_code_block"

    prepared = gym.prepare_response_for_external_verifier(
        "```python\ndef run():\n    return 1\n```",
        _parent(),
        context,
        child_program_id="child-external",
    )
    assert isinstance(prepared, PreparedExternalEvaluation)
    assert prepared.child_program_id == "child-external"
    assert prepared.evaluation_code == "def run():\n    return 1"
    context["nested"]["value"] = 99
    assert prepared.tt_context["nested"]["value"] == 1


def test_evaluator_adoption_renames_runtime_and_consumes_exactly_once(tmp_path: Path):
    evaluator = object.__new__(Evaluator)
    evaluator._pending_artifacts = {}
    evaluator._pending_runtime_environments = {}

    source_root = tmp_path / "actor-run"
    source_root.mkdir()
    token = "runtime-token-a"
    source_runtime = source_root / token
    source_runtime.mkdir()
    (source_runtime / "kernel.ptx").write_text("artifact", encoding="utf-8")
    payload = ExternalEvaluationPayload(
        result_id="result-a",
        preparation_id="preparation-a",
        child_program_id="child-a",
        metrics={"combined_score": 1.0, "correctness": 1.0},
        artifacts={"stdout": "ok"},
        runtime_environment_path=str(source_runtime),
        source_runtime_root=str(source_root),
        ownership_token=token,
    )

    handle = evaluator.adopt_external_evaluation(payload)
    manager_root = Path(evaluator._external_runtime_root)
    assert manager_root.parent == Path("/tmp")
    assert handle.ownership_token == token
    assert not source_runtime.exists()
    manager_runtime = Path(handle.runtime_environment_path)
    assert (manager_runtime / "kernel.ptx").read_text(encoding="utf-8") == "artifact"
    assert evaluator.get_pending_runtime_environment("child-a") == str(manager_runtime)
    source_root.rmdir()
    assert manager_runtime.exists(), "actor root cleanup must not delete manager-owned runtime"

    consumed = evaluator.consume_external_evaluation(handle)
    assert consumed.metrics["combined_score"] == 1.0
    assert consumed.artifacts == {"stdout": "ok"}
    assert consumed.ownership_token == token
    with pytest.raises(RuntimeError, match="already consumed"):
        evaluator.consume_external_evaluation(handle)
    assert evaluator.release_external_evaluation(handle) is False
    with pytest.raises(ValueError, match="child_program_id was already adopted"):
        evaluator.adopt_external_evaluation(
            ExternalEvaluationPayload(
                result_id="result-a-rewrapped",
                preparation_id="preparation-a-rewrapped",
                child_program_id="child-a",
                metrics={"combined_score": 1.0},
            )
        )

    gym = object.__new__(SingleTaskEvolvingGym)
    gym.evaluator = evaluator
    gym.tt_execution_evidence_v2_enabled = False
    gym.abort_phased_tt_execution(
        rollout_id=0,
        reason="test_abort_after_consume",
        batch=PhasedEvaluationBatch(rollout_id=0, adoptions=(handle,)),
    )
    assert manager_runtime.exists(), "abort must not release an already consumed result"

    evaluator.config = SimpleNamespace(preserve_temp_directories=False)
    evaluator.cleanup_runtime_environments()
    assert not manager_runtime.exists()
    assert not manager_root.exists()
    assert evaluator._external_runtime_root is None


def test_evaluator_release_deletes_unconsumed_manager_runtime(tmp_path: Path):
    evaluator = object.__new__(Evaluator)
    evaluator._pending_artifacts = {}
    evaluator._pending_runtime_environments = {}
    source_root = tmp_path / "actor-run"
    source_root.mkdir()
    token = "runtime-token-b"
    source_runtime = source_root / token
    source_runtime.mkdir()

    handle = evaluator.adopt_external_evaluation(
        ExternalEvaluationPayload(
            result_id="result-b",
            preparation_id="preparation-b",
            child_program_id="child-b",
            metrics={"combined_score": 0.0},
            runtime_environment_path=str(source_runtime),
            source_runtime_root=str(source_root),
            ownership_token=token,
        )
    )
    manager_runtime = Path(handle.runtime_environment_path)
    assert evaluator.release_external_evaluation(handle) is True
    assert evaluator.release_external_evaluation(handle) is False
    assert not manager_runtime.exists()
    assert not source_runtime.exists()


def test_ordered_finalize_uses_save_false_and_preserves_child_identity():
    gym = _gpu_gym()
    prepared = gym.prepare_response_for_external_verifier(
        "```python\ndef run():\n    return 1\n```",
        _parent(),
        {"state_id": "state-0"},
        child_program_id="child-finalized",
    )
    handle = AdoptedExternalEvaluation(
        result_id="result-finalized",
        preparation_id=prepared.preparation_id,
        child_program_id=prepared.child_program_id,
    )

    class FakeEvaluator:
        def consume_external_evaluation(self, adopted):
            assert adopted == handle
            return ConsumedExternalEvaluation(
                result_id=adopted.result_id,
                preparation_id=adopted.preparation_id,
                child_program_id=adopted.child_program_id,
                metrics={
                    "combined_score": 1.0,
                    "correctness": 1.0,
                    "reward": 1.0,
                    "raw_score": 2.0,
                },
                artifacts={"stdout": "verified"},
            )

    gym.evaluator = FakeEvaluator()
    gym._finalize_tt_child_metrics = lambda metrics: dict(metrics)
    update_call = {}

    def update(context, child, metrics, artifacts, **kwargs):
        update_call.update(
            context=context,
            child=child,
            metrics=metrics,
            artifacts=artifacts,
            kwargs=kwargs,
        )
        return "update_attempted:added"

    gym._tt_update_from_result = update
    result = asyncio.run(gym.finalize_prepared_response(prepared, handle))

    assert result.child_program.id == "child-finalized"
    assert result.artifacts["stdout"] == "verified"
    assert result.artifacts["tt_update_status"] == "update_attempted:added"
    assert update_call["kwargs"] == {
        "sampler_save": False,
        "strict_core_mutations": True,
    }


def test_terminal_finalize_is_deferred_no_save_and_core_failure_is_strict(monkeypatch):
    gym = _gpu_gym()
    gym.score_transform_config = None
    mutation_calls = []
    gym._tt_record_failure = lambda *args, **kwargs: mutation_calls.append((args, kwargs)) or []
    gym._tt_update_from_result = lambda *_args, **_kwargs: (_ for _ in ()).throw(
        AssertionError("terminal failure must not use the successful-child update path")
    )
    monkeypatch.setattr(
        SingleTaskEvolvingGym,
        "_record_tt_execution_evidence_v2_child",
        lambda *_args, **_kwargs: None,
    )

    prepared = gym.prepare_response_for_external_verifier(
        "no code block",
        _parent(),
        {"state_id": "state-0"},
        child_program_id="terminal-child",
    )
    assert mutation_calls == []
    result = asyncio.run(gym.finalize_prepared_response(prepared))
    assert result.child_program.id == "terminal-child"
    assert len(mutation_calls) == 1

    prepared_strict = gym.prepare_response_for_external_verifier(
        "still no code block",
        _parent(),
        {"state_id": "state-0"},
        child_program_id="terminal-child-strict",
    )
    gym._tt_record_failure = lambda *_args, **_kwargs: (_ for _ in ()).throw(
        RuntimeError("core failure mutation failed")
    )
    with pytest.raises(RuntimeError, match="core failure mutation failed"):
        asyncio.run(gym.finalize_prepared_response(prepared_strict))
