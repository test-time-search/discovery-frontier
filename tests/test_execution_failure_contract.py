"""Shared execution failure contracts, independent of retired local backends."""
from __future__ import annotations

import asyncio
from pathlib import Path
import pickle
from types import SimpleNamespace
import sys

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "openevolve_adapted"))

from openevolve.config import EvaluatorConfig
from openevolve.evaluation_result import EvaluationResult
from openevolve.evaluator import Evaluator
from openevolve.modular_utils.evaluation_controller import BaseProblemEvaluator, UniversalEvaluationController
from openevolve.modular_utils import evaluation_controller as evaluation_controller_module
from openevolve.modular_utils.resource_containment import ResourceContainmentFatal
from openevolve.evolving_gym.single_task_gym import _prompt_safe_metrics, SingleTaskEvolvingGym


def _controller_config():
    return {"time_limit": 1, "execution_backend": {"type": "slurm_bwrap", "slurm_bwrap": {
        "python_executable": sys.executable, "runtime_roots": [],
        "step_cpus": 1, "logical_cpus": 2, "memory_mb": 0,
    }}}


class _ProblemEvaluator(BaseProblemEvaluator):
    def validate_solution(self, solution_data):
        return True, ""

    def compute_objective_score(self, full_data):
        return 1.0, {"raw_score": 1.0}


def test_resource_containment_fatal_round_trips_across_process_boundaries():
    original = ResourceContainmentFatal(
        "synthetic_reason",
        "synthetic message",
        diagnostics={"rollout_id": 7, "drained": False},
    )

    restored = pickle.loads(pickle.dumps(original))

    assert isinstance(restored, ResourceContainmentFatal)
    assert str(restored) == "synthetic message"
    assert restored.reason_code == "synthetic_reason"
    assert restored.diagnostics == {"rollout_id": 7, "drained": False}


def test_universal_controller_does_not_turn_containment_fatal_into_score(tmp_path: Path):
    controller = UniversalEvaluationController(_ProblemEvaluator(), _controller_config())

    class _FatalBackend:
        def run_program(self, **_kwargs):
            raise ResourceContainmentFatal("synthetic", "synthetic fatal")

    controller.execution_backend = _FatalBackend()
    program = tmp_path / "program.py"
    program.write_text("pass\n", encoding="utf-8")

    with pytest.raises(ResourceContainmentFatal, match="synthetic fatal"):
        controller.evaluate(str(program), str(tmp_path))


def test_memory_limit_failure_never_reads_partial_solution(
    tmp_path: Path,
    monkeypatch,
):
    controller = UniversalEvaluationController(_ProblemEvaluator(), _controller_config())

    class _MemoryLimitedBackend:
        def run_program(self, **_kwargs):
            return SimpleNamespace(
                success=False,
                exit_code=-15,
                stdout="",
                stderr="candidate process tree exceeded its memory limit",
                runtime_seconds=0.1,
                timeout_occurred=False,
                resource_telemetry={
                    "peak_tree_rss_mb": 8193.0,
                    "max_tree_rss_mb": 8192.0,
                    "closure_verified": True,
                    "survivor_count": 0,
                    "terminal_status": "memory_limit_exceeded",
                },
            )

    controller.execution_backend = _MemoryLimitedBackend()
    monkeypatch.setattr(
        evaluation_controller_module,
        "extract_solution_data_universal",
        lambda *_args, **_kwargs: (_ for _ in ()).throw(
            AssertionError("partial candidate output must not be loaded")
        ),
    )
    program = tmp_path / "program.py"
    program.write_text("pass\n", encoding="utf-8")

    result = controller.evaluate(str(program), str(tmp_path))

    assert result.metrics["validity"] == 0.0
    assert result.metrics["program_exit_code"] == -15
    assert (
        result.metrics[
            "execution_telemetry_v1_terminal_status_memory_limit_exceeded"
        ]
        == 1.0
    )
    assert result.artifacts["error_type"] == "memory_limit_exceeded"


def test_evaluator_never_retries_or_overwrites_containment_fatal(
    tmp_path: Path,
):
    evaluation_file = tmp_path / "evaluation.py"
    evaluation_file.write_text(
        "def evaluate(program_path, temp_dir=None):\n"
        "    return {'combined_score': 0.0}\n",
        encoding="utf-8",
    )
    evaluator = Evaluator(
        EvaluatorConfig(timeout=5, max_retries=3, parallel_evaluations=1),
        str(evaluation_file),
        executor_workers=1,
    )
    calls = []
    collection_calls = []

    def fatal_evaluate(*_args):
        calls.append(1)
        raise ResourceContainmentFatal("synthetic", "single attempt")

    evaluator.evaluate_function = fatal_evaluate
    evaluator._collect_runtime_environment = lambda *_args: (
        collection_calls.append(1)
        or (_ for _ in ()).throw(RuntimeError("cleanup must not replace fatal"))
    )
    try:
        with pytest.raises(ResourceContainmentFatal, match="single attempt"):
            asyncio.run(evaluator.evaluate_program("pass\n", "candidate"))
    finally:
        evaluator.shutdown(wait=True)

    assert len(calls) == 1
    assert collection_calls == []


def test_telemetry_is_explicitly_mapped_to_metrics():
    controller = UniversalEvaluationController(_ProblemEvaluator(), _controller_config())
    execution = SimpleNamespace(
        runtime_seconds=1.0,
        exit_code=0,
        timeout_occurred=False,
        stdout="",
        resource_telemetry={
            "peak_tree_rss_mb": 123.5,
            "peak_live_processes": 4,
            "monitor_samples": 8,
            "survivor_count": 0,
            "closure_verified": True,
            "observed_descendant": True,
            "terminal_status": "completed",
            "late_cleanup_triggered": True,
            "late_cleanup_wait_seconds": 12.5,
            "late_cleanup_initial_survivor_count": 2,
        },
    )
    result: EvaluationResult = controller.create_success_result(
        1.0,
        execution,
        1.1,
    )

    assert result.metrics["execution_telemetry_v1_peak_tree_rss_mb"] == 123.5
    assert result.metrics["execution_telemetry_v1_peak_live_processes"] == 4
    assert result.metrics["execution_telemetry_v1_closure_verified"] == 1.0
    assert result.metrics["execution_telemetry_v1_terminal_status_completed"] == 1.0
    assert not any("late_cleanup" in key for key in result.metrics)

    memory_metrics = controller._execution_telemetry_metrics(
        SimpleNamespace(
            resource_telemetry={
                "peak_tree_rss_mb": 8193.0,
                "max_tree_rss_mb": 8192.0,
                "terminal_status": "memory_limit_exceeded",
            }
        )
    )
    assert memory_metrics["execution_telemetry_v1_max_tree_rss_mb"] == 8192.0
    assert (
        memory_metrics[
            "execution_telemetry_v1_terminal_status_memory_limit_exceeded"
        ]
        == 1.0
    )


def test_execution_telemetry_is_not_exposed_to_future_prompts():
    metrics = {
        "raw_score": 0.95,
        "execution_telemetry_v1_peak_tree_rss_mb": 123.5,
        "execution_telemetry_v1_peak_live_processes": 4,
    }

    assert _prompt_safe_metrics(metrics) == {"raw_score": 0.95}
    assert "execution_telemetry_v1_peak_tree_rss_mb" in metrics


def test_gym_shutdown_does_not_wait_unbounded_for_executor():
    shutdown_wait_values = []

    class _StuckEvaluator:
        def begin_shutdown(self):
            return 1

        def wait_for_executor_idle(self, _timeout):
            return False

        def shutdown(self, wait=True):
            shutdown_wait_values.append(wait)

    gym = SingleTaskEvolvingGym.__new__(SingleTaskEvolvingGym)
    gym.evaluator = _StuckEvaluator()

    with pytest.raises(
        ResourceContainmentFatal,
        match="closure",
    ):
        gym.shutdown()

    assert shutdown_wait_values == [False]
