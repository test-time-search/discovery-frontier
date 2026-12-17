"""Evaluator boundary proofs; remote execution requires the separate Slurm test."""
from __future__ import annotations

import asyncio
import inspect
import json
import logging
import os
from pathlib import Path
import sys
import threading
import time
from types import ModuleType

import pytest

from openevolve.config import EvaluatorConfig
from openevolve.evaluator import Evaluator
from openevolve.modular_utils.resource_containment import ResourceContainmentFatal
from openevolve.modular_utils import execution_diagnostics


BACKEND = {"type": "slurm_bwrap", "slurm_bwrap": {
    "python_executable": "/usr/bin/python3", "runtime_roots": [],
    "step_cpus": 1, "logical_cpus": 2, "memory_mb": 0,
    "scheduling_timeout_seconds": 1, "startup_timeout_seconds": 1,
    "cleanup_timeout_seconds": 1,
}}


class PoolStub:
    def __init__(self, work_root):
        self.work_root = work_root
        self.calls = []
        self.events = []
        self.started = threading.Event()
        self.release = threading.Event()
        self.block = False
        self.failure = None
        self.abort_failure = None

    def evaluate(self, callback, program_path, temp_dir):
        self.calls.append((callback, Path(program_path), Path(temp_dir)))
        self.started.set()
        if self.block and not self.release.wait(2):
            raise AssertionError("Evaluator did not abort the blocked pool")
        if self.failure is not None:
            raise self.failure
        if "temp_dir" in inspect.signature(callback).parameters:
            return callback(program_path, temp_dir)
        return callback(program_path)

    def abort(self, reason, *, failure=None):
        self.events.append(("abort", reason))
        if self.abort_failure is None:
            self.abort_failure = failure
        self.release.set()

    def close(self):
        self.events.append(("close", None))
        self.release.set()


@pytest.fixture
def pool_evaluator(monkeypatch, tmp_path):
    root = tmp_path / "shared-run" / "cpu_pool" / "work"
    root.mkdir(parents=True)
    pool = PoolStub(root)
    factory_calls = []
    module = ModuleType("openevolve.modular_utils.cpu_pool")

    def get_cpu_pool(evaluation_file, execution_backend_config):
        factory_calls.append((evaluation_file, execution_backend_config))
        return pool

    module.get_cpu_pool = get_cpu_pool
    monkeypatch.setitem(sys.modules, module.__name__, module)
    monkeypatch.setenv("TT_CPU_POOL_CONFIG_JSON", '{"test_pool":true}')
    monkeypatch.setenv("ENABLE_ARTIFACTS", "true")
    evaluation_file = tmp_path / "evaluate.py"
    evaluation_file.write_text(
        "from pathlib import Path\n"
        "import json\n"
        "from openevolve.evaluation_result import EvaluationResult\n"
        "def evaluate(program_path, temp_dir=None):\n"
        "    work = Path(temp_dir) if temp_dir else Path(program_path).parent\n"
        "    assert Path(program_path).read_text() == 'candidate source\\n'\n"
        "    assert (work / 'support.txt').read_text() == 'copied support'\n"
        "    output = work / 'output'\n"
        "    output.mkdir()\n"
        "    (output / 'result.json').write_text(json.dumps({'data':[1,2]}))\n"
        "    return EvaluationResult(metrics={'correctness':1.0,'raw_score':0.5},\n"
        "        artifacts={'search_info':{'data':[1,2]},\n"
        "                   'execution_telemetry_v1':{'closure_verified':1}})\n",
        encoding="utf-8",
    )
    (tmp_path / "support.txt").write_text("copied support")
    evaluator = Evaluator(
        EvaluatorConfig(timeout=1, max_retries=3, cascade_evaluation=False,
                        collect_runtime_environments=True,
                        runtime_environment_patterns=["program.py", "output/*"],
                        copy_files=["support.txt"]),
        str(evaluation_file), executor_workers=1, execution_backend_config=BACKEND,
    )
    try:
        yield evaluator, pool, factory_calls, evaluation_file
    finally:
        pool.release.set()
        evaluator.shutdown(wait=True)


def run_async(coroutine):
    async def exercise():
        task = asyncio.create_task(coroutine)

        async def tick():
            # Keep the restricted local runtime's selector awake while a worker
            # finishes, as in the existing CPU supervision boundary tests.
            while not task.done():
                await asyncio.sleep(0.005)

        ticker = asyncio.create_task(tick())
        try:
            return await task
        finally:
            await ticker

    return asyncio.run(exercise())


@pytest.mark.parametrize("accepts_temp_dir", [True, False])
def test_pool_keeps_metrics_artifacts_and_runtime_collection(pool_evaluator, accepts_temp_dir):
    evaluator, pool, factory_calls, evaluation_file = pool_evaluator
    if not accepts_temp_dir:
        original = evaluator.evaluate_function
        evaluator.evaluate_function = lambda program_path: original(program_path)
    tmpdir_before = os.environ.get("TMPDIR")
    result = run_async(evaluator.evaluate_program("candidate source\n", "child"))
    assert result == {"correctness": 1.0, "raw_score": 0.5}
    assert factory_calls == [(str(evaluation_file), BACKEND)]
    assert len(pool.calls) == 1
    callback, program, work = pool.calls[0]
    assert callback is evaluator.evaluate_function
    assert program == work / "program.py" and work.parent == pool.work_root
    assert not work.exists()
    assert os.environ.get("TMPDIR") == tmpdir_before
    assert evaluator.get_pending_artifacts("child") == {
        "search_info": {"data": [1, 2]},
        "execution_telemetry_v1": {"closure_verified": 1},
    }
    runtime = Path(evaluator.get_pending_runtime_environment("child"))
    assert not runtime.is_relative_to(pool.work_root)
    assert (runtime / "program.py").read_text() == "candidate source\n"
    assert json.loads((runtime / "output" / "result.json").read_text()) == {"data": [1, 2]}
    evaluator.shutdown(wait=True)
    assert not runtime.exists()
    assert any(event[0] == "close" for event in pool.events)


@pytest.mark.parametrize("level,expected_scans", [(logging.INFO, 0), (logging.DEBUG, 1)])
def test_pending_runtime_debug_logging_does_not_scan_history_at_info_level(
    pool_evaluator, caplog, level, expected_scans,
):
    evaluator, _pool, _factory_calls, _evaluation_file = pool_evaluator

    class PendingRuntimes(dict):
        scans = 0

        def keys(self):
            self.scans += 1
            return super().keys()

    pending = PendingRuntimes()
    evaluator._pending_runtime_environments = pending
    with caplog.at_level(level, logger="openevolve.evaluator"):
        result = run_async(evaluator.evaluate_program("candidate source\n", "child"))
    assert pending.scans == expected_scans
    assert result == {"correctness": 1.0, "raw_score": 0.5}
    assert Path(pending["child"], "output/result.json").is_file()


def test_pool_fatal_is_not_retried_scored_or_collected(pool_evaluator, monkeypatch):
    evaluator, pool, _, _ = pool_evaluator
    failure = ResourceContainmentFatal("remote_closure_unverified", "keep the typed fatal",
                                       diagnostics={"node": "worker-1"})
    pool.failure = failure

    def forbidden_collection(*_args):
        pytest.fail("Runtime collection must not obscure an infrastructure fatal")

    monkeypatch.setattr(evaluator, "_collect_runtime_environment", forbidden_collection)
    with pytest.raises(ResourceContainmentFatal) as caught:
        run_async(evaluator.evaluate_program("candidate source\n", "fatal-child"))
    assert caught.value is failure
    assert caught.value.diagnostics["node"] == "worker-1"
    evaluator._execution_failure_writer.join(timeout=2)
    assert not evaluator._execution_failure_writer.is_alive()
    assert Path(caught.value.diagnostics["failure_record_path"]).is_file()
    assert len(pool.calls) == 1
    assert pool.calls[0][2].is_dir()
    assert evaluator.get_pending_artifacts("fatal-child") is None
    assert evaluator.get_pending_runtime_environment("fatal-child") is None
    assert ("abort", "evaluation_containment_failed") in pool.events
    assert pool.abort_failure is failure


def test_diagnostic_io_cannot_delay_cancel_pool_abort_or_executor_drain(
    pool_evaluator, monkeypatch,
):
    evaluator, pool, _, _ = pool_evaluator
    primary = ResourceContainmentFatal("original_failure", "original")
    later = ResourceContainmentFatal("later_failure", "secondary")
    entered, release = threading.Event(), threading.Event()
    worker_entered, worker_release = threading.Event(), threading.Event()
    abort_done = threading.Event()
    persist = execution_diagnostics.persist_first_failure
    recorded = []
    preserved_runtime = pool.work_root.parent / "earlier-runtime"
    preserved_runtime.mkdir()
    evaluator._pending_runtime_environments["earlier"] = str(preserved_runtime)

    def blocked():
        entered.set()
        assert release.wait(5), "test did not release diagnostic I/O"

    def record(failure, directory, **kwargs):
        recorded.append(failure)
        blocked()
        return persist(failure, directory, **kwargs)

    monkeypatch.setattr(execution_diagnostics, "persist_first_failure", record)

    def worker():
        worker_entered.set()
        assert worker_release.wait(3)

    def abort():
        try:
            evaluator._abort_cpu_pool("first", failure=primary)
        finally:
            abort_done.set()

    abort_thread = threading.Thread(target=abort, daemon=True)

    async def exercise():
        task = asyncio.create_task(evaluator._run_on_executor(worker))
        while not worker_entered.is_set():
            await asyncio.sleep(.005)
        abort_thread.start()
        try:
            assert entered.wait(1)
            assert abort_done.wait(.3), "diagnostics blocked cancellation"
            assert evaluator._execution_scope.cancelled.is_set()
            assert pool.abort_failure is primary
            assert ("abort", "first") in pool.events
            assert evaluator._execution_failure_writer.daemon
            started = time.monotonic()
            assert not evaluator.wait_for_executor_idle(.03)
            assert time.monotonic() - started < .3
            evaluator._abort_cpu_pool("later", failure=later)
            assert evaluator._execution_scope.first_failure is primary
            worker_release.set()
            assert evaluator.wait_for_executor_idle(1)
            started = time.monotonic()
            evaluator.shutdown(wait=False)
            assert time.monotonic() - started < .3
            assert evaluator._execution_failure_writer.is_alive()
            started = time.monotonic()
            evaluator.shutdown(wait=True)
            assert time.monotonic() - started < 2.5
            assert evaluator._execution_failure_writer.is_alive()
            assert preserved_runtime.is_dir()
        finally:
            worker_release.set()
            release.set()
            abort_thread.join(timeout=1)
            writer = evaluator._execution_failure_writer
            if writer is not None:
                writer.join(timeout=2)
            await asyncio.gather(task, return_exceptions=True)

    run_async(exercise())
    assert recorded == [primary]
    assert primary.diagnostics["failure_record_status"] == "written"
    record_data = json.loads(Path(primary.diagnostics["failure_record_path"]).read_text())
    assert record_data["reason_code"] == "original_failure"


@pytest.mark.parametrize("interruption", ["cancel", "watchdog"])
def test_pool_interruption_aborts_remote_work_and_preserves_directory(pool_evaluator, interruption):
    evaluator, pool, _, _ = pool_evaluator
    pool.block = True
    if interruption == "watchdog":
        evaluator.execution_watchdog_seconds = 0.03

    async def exercise():
        task = asyncio.create_task(evaluator.evaluate_program("candidate source\n", "interrupted-child"))
        if interruption == "cancel":
            async def wait_started():
                while not pool.started.is_set():
                    await asyncio.sleep(0.005)
            await asyncio.wait_for(wait_started(), timeout=1)
            task.cancel()
        return await task

    expected = asyncio.CancelledError if interruption == "cancel" else ResourceContainmentFatal
    with pytest.raises(expected) as caught:
        run_async(exercise())
    if interruption == "watchdog":
        assert caught.value.reason_code == "evaluator_watchdog_timeout"
    assert len(pool.calls) == 1
    assert pool.calls[0][2].is_dir()
    reason = "evaluation_cancelled" if interruption == "cancel" else "evaluator_watchdog_timeout"
    assert ("abort", reason) in pool.events
    assert evaluator.wait_for_executor_idle(1)
    assert evaluator.get_pending_runtime_environment("interrupted-child") is None


def test_begin_shutdown_aborts_pool_before_waiting_for_idle(pool_evaluator):
    evaluator, pool, _, _ = pool_evaluator
    evaluator.begin_shutdown()
    assert pool.events[0] == ("abort", "evaluator_shutdown")
    with pytest.raises(RuntimeError, match="shutting down"):
        run_async(evaluator.evaluate_program("candidate source\n", "late-child"))
    assert pool.calls == []
