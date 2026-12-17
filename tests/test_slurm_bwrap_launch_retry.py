"""A transient launcher failure must not replay an already-started candidate."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import threading
import time
from types import SimpleNamespace

import pytest

from openevolve.config import EvaluatorConfig
from openevolve.evaluator import Evaluator
from openevolve.modular_utils import slurm_bwrap_backend as backend
from openevolve.modular_utils.resource_containment import ResourceContainmentFatal


LAUNCH_TIMEOUT = (
    "srun: error: Task launch for StepId=590946.813 failed on node dgx023: "
    "Socket timed out on send/recv operation\n"
)


class LaunchHarness:
    def __init__(self, monkeypatch, tmp_path):
        self.root = tmp_path
        self.outcomes = ["timeout", "success"]
        self.controls = []
        self.requests = []
        self.commands = []
        self.query_result = "absent"
        self.late_record = None
        self.queried = threading.Event()
        self.initial_record = None
        self.launch_log = LAUNCH_TIMEOUT
        self.launch_exit = 1
        for key in ("TT_CPU_POOL_CONFIG_JSON", "TT_CPU_POOL_STOP_FILE",
                    "TT_CPU_POOL_CLOSURE_LEDGER", "SLURM_HET_SIZE", "TT_CPU_POOL_HET_GROUP"):
            monkeypatch.delenv(key, raising=False)
        monkeypatch.setenv("SLURM_JOB_ID", "590946")
        monkeypatch.setenv("SLURMD_NODENAME", "dgx023")
        monkeypatch.setattr(backend.shutil, "which", lambda _: "/fake/srun")
        mkdtemp = backend.tempfile.mkdtemp
        monkeypatch.setattr(backend.tempfile, "mkdtemp", lambda **kw: mkdtemp(
            **{**kw, "dir": str(tmp_path)},
        ))
        monkeypatch.setattr(backend.subprocess, "Popen", self.popen)
        monkeypatch.setattr(backend.subprocess, "run", self.run)
        monkeypatch.setattr(backend, "_LAUNCH_RETRY_DELAY_SECONDS", 0)
        self.config = backend.SlurmBwrapExecutionBackendConfig(
            python_executable="/usr/bin/python3", runtime_roots=[], step_cpus=1,
            logical_cpus=2, memory_mb=0, cleanup_timeout_seconds=.3,
        )
        self.program = tmp_path / "candidate.py"
        self.program.write_text("pass\n")

    def write_record(self, control, name):
        token = json.loads((control / "request.json").read_text())["token"]
        if name == "started.json":
            step = control / "step-cgroup"
            step.mkdir(exist_ok=True)
            (step / "cgroup.events").write_text("populated 0\n")
            value = {"token": token, "step_path": str(step),
                     "step_id": "590946.813", "parent_elapsed": 0}
        elif name == "candidate_started.json":
            value = {"token": token, "phase": "candidate", "monotonic": time.monotonic()}
        else:
            value = {"token": token, "fatal": "isolation_infrastructure_error",
                     "stderr": "trusted runner reported failure"}
        (control / name).write_text(json.dumps(value))

    def popen(self, command, **kwargs):
        index = len(self.controls)
        assert index < len(self.outcomes), "launch retry exceeded its one-retry budget"
        if index:
            assert (self.controls[index - 1] / "cancel").exists()
            assert self.queried.is_set(), "retry requires an independent scheduler closure check"
        control = Path(command[-1])
        request = json.loads((control / "request.json").read_text())
        self.controls.append(control)
        self.requests.append(request)
        outcome = self.outcomes[index]
        if outcome == "success":
            self.write_record(control, "started.json")
            (control / "result.json").write_text(json.dumps({
                "token": request["token"], "fatal": None, "success": True,
                "exit_code": 0, "stdout": "candidate ran once", "stderr": "",
                "timeout_occurred": False, "runtime_seconds": .1,
                "resource_telemetry": {"resource_status": "completed"},
            }))
            code = 0
        else:
            kwargs["stdout"].write(self.launch_log.encode())
            if self.initial_record:
                self.write_record(control, self.initial_record)
            code = self.launch_exit
        return SimpleNamespace(returncode=code, poll=lambda: code)

    def run(self, command, **kwargs):
        self.commands.append(command)
        assert command[0] == "squeue", "a failed launch must not cancel the allocation"
        control = self.controls[-1]
        if self.late_record:
            self.write_record(control, self.late_record)
        token = self.requests[-1]["token"]
        self.queried.set()
        if self.query_result == "present":
            return SimpleNamespace(returncode=0, stdout=f"590946.813|tt-cpu-{token}\n")
        if self.query_result == "error":
            return SimpleNamespace(returncode=1, stdout="")
        if self.query_result == "malformed":
            return SimpleNamespace(returncode=0, stdout="unparseable scheduler response\n")
        # Other, independently named steps must not prevent verified closure.
        return SimpleNamespace(returncode=0, stdout="590946.700|tt-cpu-unrelated\n")

    def execute(self, scope=None, *, pipeline=False):
        with backend.execution_cancellation_scope(scope):
            execution = backend.SlurmBwrapExecutionBackend(self.config)
            if pipeline:
                phases = [{"name": name, "program_path": str(self.program),
                           "working_directory": str(self.root), "env_vars": {"PHASE": name}}
                          for name in ("prepare", "candidate", "score")]
                return execution.run_pipeline(phases, timeout_seconds=60)
            return execution.run_program(str(self.program), str(self.root), timeout_seconds=60)


@pytest.fixture
def launches(monkeypatch, tmp_path):
    return LaunchHarness(monkeypatch, tmp_path)


@pytest.mark.parametrize("pipeline", [False, True])
def test_transient_launch_timeout_retries_same_input_once_with_new_identity(launches, pipeline):
    scope = backend.ExecutionCancellationScope()
    result = launches.execute(scope, pipeline=pipeline)
    assert result.success and result.stdout == "candidate ran once"
    assert len(launches.requests) == 2
    first, second = launches.requests
    assert first["token"] != second["token"]
    assert launches.controls[0] != launches.controls[1]
    assert first["phases"] == second["phases"]
    assert first["timeout_seconds"] == second["timeout_seconds"] == 60
    assert first["cfg"] == second["cfg"]
    assert (launches.controls[0] / "cancel").exists()
    assert not (launches.controls[0] / "started.json").exists()
    assert not (launches.controls[0] / "candidate_started.json").exists()
    assert not (launches.controls[0] / "result.json").exists()
    assert not scope.cancelled.is_set()
    assert scope.first_failure is None and scope.cleanup_failure is None
    assert result.resource_telemetry["launch_retries"] == 1
    diagnostics = result.resource_telemetry["launch_retry_diagnostics"]
    assert len(diagnostics) == 1
    assert LAUNCH_TIMEOUT.strip() in json.dumps(diagnostics)


def test_second_launch_timeout_is_terminal(launches):
    launches.outcomes = ["timeout", "timeout"]
    with pytest.raises(ResourceContainmentFatal) as failure:
        launches.execute()
    assert failure.value.reason_code == "step_start_failed"
    assert len(launches.requests) == 2
    assert all((control / "cancel").exists() for control in launches.controls)


@pytest.mark.parametrize("record", ["started.json", "candidate_started.json", "result.json"])
def test_existing_execution_record_forbids_replaying_candidate(launches, record):
    launches.initial_record = record
    with pytest.raises(ResourceContainmentFatal):
        launches.execute()
    assert len(launches.requests) == 1


@pytest.mark.parametrize("record", ["started.json", "candidate_started.json", "result.json"])
def test_record_arriving_during_closure_check_forbids_retry(launches, record):
    launches.late_record = record
    with pytest.raises(ResourceContainmentFatal):
        launches.execute()
    assert len(launches.requests) == 1


@pytest.mark.parametrize("query_result", ["present", "error", "malformed"])
def test_unverified_scheduler_closure_forbids_retry(launches, query_result):
    launches.query_result = query_result
    scope = backend.ExecutionCancellationScope()
    with pytest.raises(ResourceContainmentFatal) as failure:
        launches.execute(scope)
    assert len(launches.requests) == 1
    assert scope.cleanup_failure is not None
    assert failure.value.diagnostics["cleanup_failure"]["reason_code"] == "closure_unverified"


@pytest.mark.parametrize("log,exit_code", [
    ("srun: fatal: Unable to create step: Invalid generic resource specification\n", 1),
    ("Socket timed out on send/recv operation\n", 1),
    ("Task launch for StepId=590946.813 failed: Permission denied\n", 1),
    (LAUNCH_TIMEOUT, 0),
])
def test_only_recognized_nonzero_launch_timeout_is_retryable(launches, log, exit_code):
    launches.launch_log = log
    launches.launch_exit = exit_code
    with pytest.raises(ResourceContainmentFatal):
        launches.execute()
    assert len(launches.requests) == 1


def test_cancellation_during_backoff_does_not_launch_again(launches, monkeypatch):
    monkeypatch.setattr(backend, "_LAUNCH_RETRY_DELAY_SECONDS", 1)
    scope = backend.ExecutionCancellationScope()
    with ThreadPoolExecutor(1) as executor:
        future = executor.submit(launches.execute, scope)
        assert launches.queried.wait(2)
        # The retry delay is intentionally real so this exercises cancellation
        # through the public API without relying on its wait implementation.
        time.sleep(.05)
        scope.cancel()
        with pytest.raises(ResourceContainmentFatal) as failure:
            future.result(timeout=2)
    assert failure.value.reason_code == "evaluation_cancelled"
    assert len(launches.requests) == 1
    assert (launches.controls[0] / "cancel").exists()


def test_retry_backoff_cannot_reset_original_scheduling_deadline(launches, monkeypatch):
    launches.config.scheduling_timeout_seconds = .01
    monkeypatch.setattr(backend, "_LAUNCH_RETRY_DELAY_SECONDS", .05)
    with pytest.raises(ResourceContainmentFatal):
        launches.execute()
    assert len(launches.requests) == 1


def test_successful_retry_never_poisoned_evaluator_scope(launches):
    evaluation_file = launches.root / "evaluator.py"
    evaluation_file.write_text("def evaluate(program_path, temp_dir=None): return {}\n")
    evaluator = Evaluator(
        EvaluatorConfig(timeout=30, max_retries=0, cascade_evaluation=False),
        str(evaluation_file), executor_workers=1,
        execution_backend_config={"type": "slurm_bwrap", "slurm_bwrap": {
            "python_executable": "/usr/bin/python3", "runtime_roots": [],
            "step_cpus": 1, "logical_cpus": 2, "memory_mb": 0,
            "cleanup_timeout_seconds": launches.config.cleanup_timeout_seconds,
        }}, diagnostics_dir=str(launches.root / "diagnostics"),
    )
    try:
        result = evaluator._run_with_execution_scope(lambda: backend.SlurmBwrapExecutionBackend(
            launches.config,
        ).run_program(str(launches.program), str(launches.root), 60))
        assert result.success and result.resource_telemetry["launch_retries"] == 1
        assert not evaluator._execution_scope.cancelled.is_set()
        assert evaluator._execution_scope.first_failure is None
        assert evaluator._accepting_evaluations
        evaluator.ensure_execution_closed()
        assert not list((launches.root / "diagnostics").glob("**/first_failure.json"))
    finally:
        evaluator.shutdown(wait=True)
