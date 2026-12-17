"""Standalone initial evaluation cleanup without Slurm, LLMs, or worker pools."""
from __future__ import annotations

import asyncio
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "openevolve_adapted"))

from openevolve.config import Config, EvaluatorConfig, LLMConfig
from openevolve import controller as controller_module
from openevolve.controller import OpenEvolve
from openevolve.modular_utils.resource_containment import ResourceContainmentFatal


async def _with_loop_ticks(awaitable):
    task = asyncio.create_task(awaitable)
    while not task.done():
        await asyncio.sleep(0.002)
    return await task


def _controller(tmp_path, monkeypatch, *, delay=0.2, ordinary_error=False):
    initial = tmp_path / "initial.py"
    initial.write_text("pass\n")
    runtime = tmp_path / "registered-runtime"
    runtime.mkdir()
    started, finished = tmp_path / "started", tmp_path / "finished"
    evaluator_file = tmp_path / "evaluator.py"
    evaluator_file.write_text(
        "import time\nfrom pathlib import Path\n"
        "def evaluate(program_path, temp_dir=None):\n"
        f"    Path({str(started)!r}).write_text(temp_dir)\n"
        f"    time.sleep({delay!r})\n"
        # This write must finish before registered runtime cleanup removes it.
        f"    Path({str(runtime / 'thread-finished')!r}).write_text('done')\n"
        f"    Path({str(finished)!r}).write_text('done')\n"
        + ("    raise ValueError('ordinary candidate error')\n" if ordinary_error
           else "    return {'combined_score': 1.0}\n")
    )
    work = tmp_path / "temporary-work"
    work.mkdir()
    monkeypatch.setattr(tempfile, "tempdir", str(work))
    monkeypatch.setattr(OpenEvolve, "_setup_logging", lambda self: None)
    config = Config(
        llm=LLMConfig(models=[], evaluator_models=[]),
        evaluator=EvaluatorConfig(timeout=0.02, max_retries=0, cascade_evaluation=False),
        execution_backend={"type": "slurm_bwrap", "slurm_bwrap": {
            "python_executable": sys.executable, "runtime_roots": [],
            "step_cpus": 1, "logical_cpus": 2, "memory_mb": 0,
            "scheduling_timeout_seconds": 0.03, "startup_timeout_seconds": 0.01,
            "cleanup_timeout_seconds": 0.01,
        }},
        language="python", diff_based_evolution=False,
    )
    controller = OpenEvolve(str(initial), str(evaluator_file), config=config,
                            output_dir=str(tmp_path / "output"))
    controller.evaluator._pending_runtime_environments["existing"] = str(runtime)
    return controller, runtime, started, finished


def _assert_closed_and_drained(controller, runtime, finished, *, retain_runtime=False):
    evaluator = controller.evaluator
    assert finished.read_text() == "done"
    assert runtime.exists() is retain_runtime
    assert evaluator._executor_futures == set()
    assert evaluator._executor is None
    assert evaluator._accepting_evaluations is False
    assert evaluator.list_pending_runtime_environments() == (
        {"existing": str(runtime)} if retain_runtime else {}
    )
    assert controller.parallel_controller is None
    assert controller.database.programs == {}
    with pytest.raises(RuntimeError, match="rejects new evaluations"):
        asyncio.run(evaluator.evaluate_program("pass", "after-shutdown"))


@pytest.mark.parametrize("shutdown_fails", [False, True])
def test_run_initial_watchdog_drains_thread_and_preserves_fatal(tmp_path, monkeypatch, shutdown_fails):
    controller, runtime, started, finished = _controller(tmp_path, monkeypatch)
    evaluator = controller.evaluator
    original_evaluate = evaluator.evaluate_program
    observed = []

    async def record_original_fatal(*args, **kwargs):
        try:
            return await original_evaluate(*args, **kwargs)
        except ResourceContainmentFatal as exc:
            observed.append(exc)
            raise

    monkeypatch.setattr(evaluator, "evaluate_program", record_original_fatal)
    if shutdown_fails:
        shutdown = evaluator.shutdown

        def fail_after_shutdown(*args, **kwargs):
            shutdown(*args, **kwargs)
            raise ResourceContainmentFatal("cleanup_failure", "secondary cleanup failure")

        monkeypatch.setattr(evaluator, "shutdown", fail_after_shutdown)

    with pytest.raises(ResourceContainmentFatal) as caught:
        asyncio.run(_with_loop_ticks(controller.run(iterations=1)))
    assert caught.value is observed[0]
    assert caught.value.reason_code == "evaluator_watchdog_timeout"
    assert caught.value.diagnostics["infrastructure_watchdog_seconds"] == pytest.approx(0.12)
    _assert_closed_and_drained(controller, runtime, finished, retain_runtime=True)
    # Fatal shutdown retains all runtime evidence rather than risking shared
    # storage or logging I/O after the executor has already drained.
    assert (runtime / "thread-finished").read_text() == "done"
    assert Path(started.read_text()).is_dir()


def test_run_initial_cancellation_waits_for_thread_and_retains_evidence(tmp_path, monkeypatch):
    controller, runtime, started, finished = _controller(tmp_path, monkeypatch, delay=0.06)

    async def cancel_initial():
        task = asyncio.create_task(controller.run(iterations=1))
        while not started.exists():
            await asyncio.sleep(0.002)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task

    asyncio.run(cancel_initial())
    _assert_closed_and_drained(controller, runtime, finished, retain_runtime=True)
    assert Path(started.read_text()).is_dir()


@pytest.mark.parametrize("ordinary_error", [False, True])
def test_run_normal_completion_keeps_existing_evaluator_reuse(tmp_path, monkeypatch, ordinary_error):
    controller, runtime, _started, finished = _controller(
        tmp_path, monkeypatch, delay=0, ordinary_error=ordinary_error,
    )
    stopped = []
    monkeypatch.setattr(controller_module, "ProcessParallelController", lambda *args: SimpleNamespace(
        start=lambda: None, stop=lambda: stopped.append(True), request_shutdown=lambda: None,
    ))
    monkeypatch.setattr(controller_module.signal, "signal", lambda *args: None)

    async def no_evolution(*args):
        pass

    monkeypatch.setattr(controller, "_run_evolution_with_checkpoints", no_evolution)
    monkeypatch.setattr(controller, "_save_best_program", lambda *args: None)
    monkeypatch.setattr(controller.performance_tracker, "finalize", lambda: None)
    monkeypatch.setattr(controller, "_create_performance_visualizations", lambda **kwargs: None)
    evaluator = controller.evaluator
    try:
        result = asyncio.run(_with_loop_ticks(controller.run(iterations=1)))
        assert result.metrics == ({"error": 0.0} if ordinary_error else {"combined_score": 1.0})
        assert stopped == [True]
        assert finished.exists() and not runtime.exists()
        assert evaluator.list_pending_runtime_environments() == {}
        assert evaluator._accepting_evaluations is True
        assert evaluator._executor is not None
        assert evaluator._executor_futures == set()
        # Prove the remaining executor still accepts work after a normal run.
        assert asyncio.run(_with_loop_ticks(evaluator._run_on_executor(lambda: "reused"))) == "reused"
    finally:
        evaluator.shutdown(wait=True)


@pytest.mark.parametrize("primary_fails", [False, True])
def test_run_late_stop_fatal_closes_evaluator_and_preserves_primary(tmp_path, monkeypatch, primary_fails):
    controller, runtime, _started, finished = _controller(tmp_path, monkeypatch, delay=0)
    primary = ResourceContainmentFatal(
        "closure_unverified", "primary evolution failure", diagnostics={"phase": "evolution"},
    )
    late = ResourceContainmentFatal(
        "worker_containment_failed", "late worker failure", diagnostics={"phase": "shutdown"},
    )
    events, saved = [], []

    def stop():
        events.append("stop")
        raise late

    monkeypatch.setattr(controller_module, "ProcessParallelController", lambda *args: SimpleNamespace(
        start=lambda: events.append("start"), stop=stop, request_shutdown=lambda: None,
    ))
    monkeypatch.setattr(controller_module.signal, "signal", lambda *args: None)

    async def evolve(*args):
        events.append("evolve")
        assert finished.exists()
        assert len(controller.database.programs) == 1
        assert next(iter(controller.database.programs.values())).metrics == {"combined_score": 1.0}
        if primary_fails:
            raise primary

    monkeypatch.setattr(controller, "_run_evolution_with_checkpoints", evolve)
    monkeypatch.setattr(controller, "_save_best_program", saved.append)
    monkeypatch.setattr(controller.performance_tracker, "finalize", lambda: None)
    monkeypatch.setattr(controller, "_create_performance_visualizations", lambda **kwargs: None)

    with pytest.raises(ResourceContainmentFatal) as caught:
        asyncio.run(_with_loop_ticks(controller.run(iterations=1)))
    assert caught.value is (primary if primary_fails else late)
    assert events == ["start", "evolve", "stop"]
    assert saved == []
    evaluator = controller.evaluator
    assert evaluator._executor is None
    assert evaluator._executor_futures == set()
    assert evaluator._accepting_evaluations is False
    assert evaluator.list_pending_runtime_environments() == {}
    assert not runtime.exists()
    assert controller.parallel_controller is None
    with pytest.raises(RuntimeError, match="rejects new evaluations"):
        asyncio.run(evaluator.evaluate_program("pass", "after-late-fatal"))
