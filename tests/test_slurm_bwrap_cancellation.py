"""Single-node cancellation without live Slurm or an auxiliary CPU pool."""
from __future__ import annotations

import asyncio
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import signal
import subprocess
import threading
from types import SimpleNamespace

import pytest

from openevolve.config import EvaluatorConfig
from openevolve.evaluator import Evaluator
from openevolve.modular_utils import execution_diagnostics
from openevolve.modular_utils import slurm_bwrap_backend as backend
from openevolve.modular_utils.resource_containment import ResourceContainmentFatal


class SlurmHarness:
    def __init__(self, monkeypatch, tmp_path):
        self.root = tmp_path
        self.started = True
        self.close_step = True
        self.orphan_before_ready = False
        self.result_success = None
        self.result_phase = "prepare"
        self.result_overrides = {}
        self.result_leaves_populated = False
        self.ignore_sigint = False
        self.scancel_fails = False
        self.launchers = []
        self.commands = []
        self.launched = threading.Event()
        for key in ("TT_CPU_POOL_CONFIG_JSON", "TT_CPU_POOL_STOP_FILE",
                    "TT_CPU_POOL_CLOSURE_LEDGER", "SLURM_HET_SIZE", "TT_CPU_POOL_HET_GROUP"):
            monkeypatch.delenv(key, raising=False)
        monkeypatch.setenv("SLURM_JOB_ID", "564853")
        monkeypatch.setattr(backend.shutil, "which", lambda _: "/fake/srun")
        mkdtemp = backend.tempfile.mkdtemp
        monkeypatch.setattr(backend.tempfile, "mkdtemp", lambda **kw: mkdtemp(
            **{**kw, "dir": str(tmp_path)},
        ))
        monkeypatch.setattr(backend.subprocess, "Popen", self.popen)
        monkeypatch.setattr(backend.subprocess, "run", self.run)
        self.config = backend.SlurmBwrapExecutionBackendConfig(
            python_executable="/usr/bin/python3", runtime_roots=[], step_cpus=1,
            logical_cpus=2, memory_mb=0, cleanup_timeout_seconds=.3,
        )
        self.program = tmp_path / "candidate.py"
        self.program.write_text("pass\n")

    def popen(self, command, **kwargs):
        harness = self
        control = Path(command[-1])
        request = json.loads((control / "request.json").read_text())
        token = request["token"]
        step = control / "cgroup"
        step.mkdir()
        (step / "cgroup.events").write_text("populated 1\n")
        if self.started:
            (control / "started.json").write_text(json.dumps({
                "token": token, "step_path": str(step), "step_id": "564853.17",
                "parent_elapsed": 0,
            }))

        class Launcher:
            returncode = None
            signals = []

            def poll(self):
                return self.returncode

            def send_signal(self, value):
                self.signals = [*self.signals, value]
                if harness.ignore_sigint:
                    return
                self.returncode = 130
                if harness.close_step:
                    (step / "cgroup.events").write_text("populated 0\n")

            def wait(self, timeout):
                if self.returncode is None:
                    raise subprocess.TimeoutExpired(command, timeout)
                return self.returncode

            def kill(self):
                self.killed = True
                self.returncode = -9

        launcher = Launcher()
        launcher.control = control
        launcher.token = token
        launcher.killed = False
        if self.result_success is not None:
            launcher.returncode = 0
            if not self.result_leaves_populated:
                (step / "cgroup.events").write_text("populated 0\n")
            (control / "result.json").write_text(json.dumps({
                "token": token, "fatal": None, "success": self.result_success,
                "exit_code": 0 if self.result_success else 1, "stdout": "",
                "stderr": "trusted error", "timeout_occurred": False,
                "runtime_seconds": .1, "resource_telemetry": {"failed_phase": self.result_phase},
                **self.result_overrides,
            }))
        self.launchers.append(launcher)
        self.launched.set()
        return launcher

    def run(self, command, **kwargs):
        self.commands.append(command)
        if command[0] == "scancel":
            assert command == ["scancel", "--signal=KILL", "564853.17"]
            if self.scancel_fails:
                raise subprocess.TimeoutExpired(command, kwargs["timeout"])
            return SimpleNamespace(returncode=0, stdout="")
        assert command[0] == "squeue", "tests must never cancel an allocation"
        output = ""
        if self.orphan_before_ready:
            output = "564853.17|tt-cpu-" + self.launchers[-1].token + "\n"
        return SimpleNamespace(returncode=0, stdout=output)

    def execute(self, scope):
        with backend.execution_cancellation_scope(scope):
            return backend.SlurmBwrapExecutionBackend(self.config).run_program(
                str(self.program), str(self.root), timeout_seconds=600,
            )


@pytest.fixture
def slurm(monkeypatch, tmp_path):
    return SlurmHarness(monkeypatch, tmp_path)


@pytest.mark.parametrize("started", [False, True])
def test_single_node_cancel_stops_scheduling_or_running_step_and_proves_closure(slurm, started):
    slurm.started = started
    scope = backend.ExecutionCancellationScope()
    with ThreadPoolExecutor(1) as executor:
        result = executor.submit(slurm.execute, scope)
        assert slurm.launched.wait(2)
        scope.cancel()
        with pytest.raises(ResourceContainmentFatal) as caught:
            result.result(timeout=2)
    assert caught.value.reason_code == "evaluation_cancelled"
    assert scope.cleanup_failure is None
    assert slurm.launchers[0].signals == [signal.SIGINT]
    assert (slurm.launchers[0].control / "cancel").exists()
    assert bool(slurm.commands) is not started


@pytest.mark.parametrize("started", [False, True])
def test_thread_exit_without_step_closure_remains_fatal(slurm, started):
    slurm.started = started
    slurm.close_step = False
    slurm.orphan_before_ready = True
    scope = backend.ExecutionCancellationScope()
    with ThreadPoolExecutor(1) as executor:
        result = executor.submit(slurm.execute, scope)
        assert slurm.launched.wait(2)
        scope.cancel()
        with pytest.raises(ResourceContainmentFatal) as caught:
            result.result(timeout=2)
    assert caught.value.reason_code == "evaluation_cancelled"
    assert scope.cleanup_failure.reason_code == "closure_unverified"
    assert caught.value.diagnostics["cleanup_failure"]["reason_code"] == "closure_unverified"
    assert slurm.launchers[0].poll() is not None


def test_cancelled_scope_does_not_poison_a_new_evaluator_or_launch_more_work(slurm):
    first = backend.ExecutionCancellationScope()
    first.cancel()
    with pytest.raises(ResourceContainmentFatal, match="stopped isolated"):
        slurm.execute(first)
    assert slurm.launchers == []
    second = backend.ExecutionCancellationScope()
    slurm.result_success = True
    assert slurm.execute(second).success
    assert backend.current_execution_cancellation_scope() is None


@pytest.mark.parametrize("success", [False, True])
def test_failure_control_records_survive_and_success_cleans_up(slurm, success):
    slurm.result_success = success
    result = slurm.execute(backend.ExecutionCancellationScope())
    assert result.success is success
    assert result.resource_telemetry["request_token"] == slurm.launchers[0].token
    assert Path(result.resource_telemetry["control_dir"]).exists() is not success


def test_ordinary_candidate_failure_does_not_accumulate_control_directories(slurm):
    slurm.result_success = False
    slurm.result_phase = "candidate"
    result = slurm.execute(backend.ExecutionCancellationScope())
    assert not result.success
    assert not Path(result.resource_telemetry["control_dir"]).exists()


def _candidate_timeout_with_slow_cleanup(slurm):
    slurm.result_success = False
    slurm.result_overrides = {
        "fatal": "closure_unverified", "exit_code": -9, "timeout_occurred": True,
        "resource_telemetry": {"failed_phase": "candidate", "resource_status": "timeout"},
    }


def test_candidate_timeout_is_nonfatal_after_outer_step_closure(slurm):
    _candidate_timeout_with_slow_cleanup(slurm)
    scope = backend.ExecutionCancellationScope()
    result = slurm.execute(scope)
    assert not result.success and result.timeout_occurred and result.exit_code == -9
    assert result.resource_telemetry["terminal_status"] == "timeout"
    assert result.resource_telemetry["closure_verified"] == 1
    assert result.resource_telemetry["runner_cleanup_timed_out"] is True
    assert scope.first_failure is None and scope.cleanup_failure is None
    assert not scope.cancelled.is_set()
    assert not Path(result.resource_telemetry["control_dir"]).exists()
    slurm.result_success = True
    slurm.result_overrides = {}
    assert slurm.execute(scope).success


@pytest.mark.parametrize("overrides,reason", [
    ({"fatal": "isolation_infrastructure_error"}, "isolation_infrastructure_error"),
    ({"fatal": "evaluation_parent_exited"}, "evaluation_parent_exited"),
    ({"timeout_occurred": False}, "closure_unverified"),
    ({"success": True}, "closure_unverified"),
    ({"token": "foreign-step"}, "step_result_invalid"),
    ({"resource_telemetry": {"failed_phase": "prepare", "resource_status": "timeout"}}, "closure_unverified"),
    ({"resource_telemetry": {"failed_phase": "score", "resource_status": "timeout"}}, "closure_unverified"),
    ({"resource_telemetry": {"failed_phase": "candidate", "resource_status": "completed"}}, "closure_unverified"),
    ({"resource_telemetry": {}}, "closure_unverified"),
])
def test_step_closure_does_not_downgrade_other_runner_failures(slurm, overrides, reason):
    _candidate_timeout_with_slow_cleanup(slurm)
    slurm.result_overrides.update(overrides)
    with pytest.raises(ResourceContainmentFatal) as caught:
        slurm.execute(backend.ExecutionCancellationScope())
    assert caught.value.reason_code == reason


def test_timed_out_candidate_with_populated_step_remains_fatal(slurm, monkeypatch):
    _candidate_timeout_with_slow_cleanup(slurm)
    slurm.result_leaves_populated = True
    clock = [100.0]
    monkeypatch.setattr(backend.time, "monotonic", lambda: clock[0])
    monkeypatch.setattr(backend.time, "sleep", lambda duration: clock.__setitem__(0, clock[0] + duration))
    scope = backend.ExecutionCancellationScope()
    with pytest.raises(ResourceContainmentFatal) as caught:
        slurm.execute(scope)
    assert caught.value.reason_code == "closure_unverified"
    assert caught.value.diagnostics["closure_verified"] == 0
    assert scope.cleanup_failure is not None


def test_slow_cleanup_recovery_does_not_hide_launcher_failure(slurm, monkeypatch):
    _candidate_timeout_with_slow_cleanup(slurm)
    popen = slurm.popen

    def failed_launcher(*args, **kwargs):
        launcher = popen(*args, **kwargs)
        launcher.returncode = 1
        return launcher

    monkeypatch.setattr(backend.subprocess, "Popen", failed_launcher)
    with pytest.raises(ResourceContainmentFatal) as caught:
        slurm.execute(backend.ExecutionCancellationScope())
    assert caught.value.reason_code == "closure_unverified"
    assert caught.value.diagnostics["launcher_exit"] == 1


def test_slow_cleanup_recovery_does_not_ignore_concurrent_cancellation(slurm, monkeypatch):
    _candidate_timeout_with_slow_cleanup(slurm)
    scope = backend.ExecutionCancellationScope()
    popen = slurm.popen

    def cancel_after_exit(*args, **kwargs):
        launcher = popen(*args, **kwargs)
        scope.cancel()
        return launcher

    monkeypatch.setattr(backend.subprocess, "Popen", cancel_after_exit)
    with pytest.raises(ResourceContainmentFatal) as caught:
        slurm.execute(scope)
    assert caught.value.reason_code == "evaluation_cancelled"
    assert caught.value.diagnostics["closure_verified"] == 1


def _evaluator(slurm, *, workers=2):
    evaluation_file = slurm.root / "evaluator.py"
    evaluation_file.write_text("def evaluate(program_path, temp_dir=None): return {}\n")
    return Evaluator(
        EvaluatorConfig(timeout=30, max_retries=0, cascade_evaluation=False),
        str(evaluation_file), executor_workers=workers,
        execution_backend_config={"type": "slurm_bwrap", "slurm_bwrap": {
            "python_executable": "/usr/bin/python3", "runtime_roots": [],
            "step_cpus": 1, "logical_cpus": 2, "memory_mb": 0,
            "cleanup_timeout_seconds": slurm.config.cleanup_timeout_seconds,
        }}, diagnostics_dir=str(slurm.root / "diagnostics"),
    )


def _run_async(awaitable):
    async def tick_until_done():
        task = asyncio.create_task(awaitable)
        while not task.done():
            await asyncio.sleep(.005)
        return await task
    return asyncio.run(tick_until_done())


def test_single_node_siblings_are_cancelled_before_first_fatal_is_persisted(slurm, monkeypatch):
    evaluator = _evaluator(slurm)
    primary = ResourceContainmentFatal("denoising_trusted_phase_failed", "prepare failed")
    persisted = []
    persist = execution_diagnostics.persist_first_failure

    def record(failure, directory, **kwargs):
        assert failure is primary
        assert evaluator._execution_scope.cancelled.is_set()
        path = persist(failure, directory, **kwargs)
        persisted.append(path)
        return path

    monkeypatch.setattr(execution_diagnostics, "persist_first_failure", record)

    def evaluate(program_path, temp_dir=None):
        if Path(program_path).read_text() == "fail":
            assert slurm.launched.wait(2)
            raise primary
        execution = backend.SlurmBwrapExecutionBackend(slurm.config)
        assert execution.execution_scope is evaluator._execution_scope
        return execution.run_program(program_path, temp_dir, 600)

    evaluator.evaluate_function = evaluate

    async def exercise():
        tasks = [asyncio.create_task(evaluator.evaluate_program(source, source)) for source in ("wait", "fail")]
        while not all(task.done() for task in tasks):
            await asyncio.sleep(.005)
        failures = await asyncio.gather(*tasks, return_exceptions=True)
        assert all(failure is primary for failure in failures)
        assert evaluator.wait_for_executor_idle(evaluator.execution_drain_timeout_seconds)
        evaluator.ensure_execution_closed()

    try:
        _run_async(exercise())
        evaluator._execution_failure_writer.join(timeout=2)
        assert not evaluator._execution_failure_writer.is_alive()
        assert len(persisted) == 1 and persisted[0].exists()
        assert evaluator._executor_futures == set()
        assert evaluator._accepting_evaluations is False
        assert slurm.launchers[0].signals == [signal.SIGINT]
        assert evaluator.execution_drain_timeout_seconds > slurm.config.cleanup_timeout_seconds
    finally:
        evaluator.shutdown(wait=True)


def test_late_thread_cleanup_failure_is_visible_after_async_cancellation(slurm):
    slurm.close_step = False
    evaluator = _evaluator(slurm)

    def evaluate(program_path, temp_dir=None):
        return backend.SlurmBwrapExecutionBackend(slurm.config).run_program(program_path, temp_dir, 600)

    evaluator.evaluate_function = evaluate

    async def exercise():
        task = asyncio.create_task(evaluator.evaluate_program("wait", "cancelled"))
        while not slurm.launched.is_set():
            await asyncio.sleep(.005)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        assert evaluator.wait_for_executor_idle(evaluator.execution_drain_timeout_seconds)
        with pytest.raises(ResourceContainmentFatal) as caught:
            evaluator.ensure_execution_closed()
        assert caught.value.reason_code == "closure_unverified"

    try:
        _run_async(exercise())
    finally:
        evaluator.shutdown(wait=True)


def test_primary_watchdog_and_cleanup_failure_are_both_retained(slurm):
    slurm.started = False
    slurm.orphan_before_ready = True
    slurm.config.scheduling_timeout_seconds = .01
    evaluator = _evaluator(slurm)
    try:
        with pytest.raises(ResourceContainmentFatal) as caught:
            evaluator._run_with_execution_scope(
                lambda: backend.SlurmBwrapExecutionBackend(slurm.config).run_program(
                    str(slurm.program), str(slurm.root), 600,
                ),
            )
        assert caught.value.reason_code == "step_watchdog_timeout"
        assert evaluator._execution_scope.first_failure is caught.value
        evaluator._execution_failure_writer.join(timeout=2)
        assert not evaluator._execution_failure_writer.is_alive()
        record = json.loads(Path(caught.value.diagnostics["failure_record_path"]).read_text())
        assert record["reason_code"] == "step_watchdog_timeout"
        assert record["diagnostics"]["cleanup_failure"]["reason_code"] == "closure_unverified"
        with pytest.raises(ResourceContainmentFatal, match="cleanup"):
            evaluator.ensure_execution_closed()
    finally:
        evaluator.shutdown(wait=True)


def test_exited_launcher_with_populated_step_uses_one_cleanup_deadline(slurm, monkeypatch):
    slurm.result_success = True
    slurm.result_leaves_populated = True
    clock = [100.0]
    monkeypatch.setattr(backend.time, "monotonic", lambda: clock[0])
    monkeypatch.setattr(backend.time, "sleep", lambda duration: clock.__setitem__(0, clock[0] + duration))
    scope = backend.ExecutionCancellationScope()
    with pytest.raises(ResourceContainmentFatal) as caught:
        slurm.execute(scope)
    assert caught.value.reason_code == "closure_unverified"
    assert scope.cleanup_failure is not None
    assert clock[0] - 100 <= slurm.config.cleanup_timeout_seconds + .101
    assert slurm.launchers[0].returncode == 0


def test_failed_scancel_still_kills_and_reaps_launcher(slurm):
    slurm.ignore_sigint = True
    slurm.close_step = False
    slurm.scancel_fails = True
    scope = backend.ExecutionCancellationScope()
    with ThreadPoolExecutor(1) as executor:
        result = executor.submit(slurm.execute, scope)
        assert slurm.launched.wait(2)
        scope.cancel()
        with pytest.raises(ResourceContainmentFatal) as caught:
            result.result(timeout=2)
    assert caught.value.reason_code == "evaluation_cancelled"
    assert "step_cancel_error" in caught.value.diagnostics
    assert scope.cleanup_failure is not None
    assert slurm.launchers[0].killed and slurm.launchers[0].poll() == -9
    assert slurm.commands == [["scancel", "--signal=KILL", "564853.17"]]


def test_two_pipeline_declaration_only_extends_infrastructure_watchdog(slurm):
    evaluator = _evaluator(slurm)
    try:
        path = Path(evaluator.evaluation_file)
        path.write_text("ISOLATED_EVALUATION_PIPELINE_PHASES = (1, 3)\ndef evaluate(path): return {}\n")
        evaluator._load_evaluation_function()
        cfg = evaluator._isolated_backend_config
        assert evaluator.execution_watchdog_seconds == pytest.approx(
            2 * evaluator.config.timeout + 2 * (cfg.scheduling_timeout_seconds + cfg.cleanup_timeout_seconds)
            + 4 * (cfg.startup_timeout_seconds + cfg.cleanup_timeout_seconds)
        )
        assert evaluator.config.timeout == 30
    finally:
        evaluator.shutdown(wait=True)


def test_new_evaluator_has_an_independent_cancellation_and_diagnostic_scope(slurm):
    first, second = _evaluator(slurm), _evaluator(slurm)
    try:
        first.begin_shutdown()
        assert first._execution_scope.cancelled.is_set()
        assert not second._execution_scope.cancelled.is_set()
        observed = _run_async(second._run_on_executor(backend.current_execution_cancellation_scope))
        assert observed is second._execution_scope
        assert first.diagnostics_dir != second.diagnostics_dir
        assert backend.current_execution_cancellation_scope() is None
        with pytest.raises(RuntimeError, match="shut down"):
            _run_async(first._run_on_executor(lambda: None))
    finally:
        first.shutdown(wait=True)
        second.shutdown(wait=True)
