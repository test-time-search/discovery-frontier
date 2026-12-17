"""Real evaluator-process signals with the existing backend cleanup loop."""

import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import threading
import time

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "openevolve_adapted"))
from openevolve.modular_utils import cpu_pool


CHILD = r'''
import json, os, signal, sys, time
from pathlib import Path
from openevolve.modular_utils import cpu_pool, slurm_bwrap_backend as backend

root = Path(sys.argv[1])
control = root / "backend"
control.mkdir()
backend.shutil.which = lambda _: "/stub/srun"
backend.tempfile.mkdtemp = lambda **_: str(control)

class Launcher:
    returncode = None
    def __init__(self, command, **kwargs):
        request = json.loads((control / "request.json").read_text())
        (control / "started.json").write_text(json.dumps({
            "token": request["token"], "parent_elapsed": 0,
            "step_path": str(control / "step"), "step_id": "102.1"}))
        (root / "running").touch()
    def poll(self):
        return self.returncode
    def send_signal(self, signum):
        with (root / "launcher-signals").open("a") as out:
            out.write(str(signum) + "\n")
    def wait(self, timeout):
        (root / "cleanup-wait").touch()
        deadline = time.monotonic() + 5
        while not (root / "release-wait").exists():
            assert time.monotonic() < deadline, "test did not release launcher cleanup"
            time.sleep(.01)
        self.returncode = 0
        (root / "wait-completed").touch()
        return 0

def step_empty(path):
    (root / "cleanup-step").touch()
    return (root / "release-step").exists() and os.environ["TEST_CLOSED"] == "1"

backend.subprocess.Popen = Launcher
backend._step_empty = step_empty
cancel = cpu_pool.cancel_cpu_pool_execution
def reentrant_cancel():
    with (root / "cancellation-calls").open("a") as out:
        out.write("called\n")
    os.kill(os.getpid(), signal.SIGTERM)  # Interrupt the first handler itself.
    cancel()
cpu_pool.cancel_cpu_pool_execution = reentrant_cancel
if os.environ.get("TEST_PUBLICATION") == "1":
    backend.SlurmBwrapExecutionBackend.run_program = lambda *args: None
    write = cpu_pool._write
    def publish(path, value, *args):
        write(path, value, *args)
        if "result" in value:
            os.kill(os.getpid(), signal.SIGTERM)
    cpu_pool._write = publish
previous = {sig: signal.getsignal(sig) for sig in (signal.SIGINT, signal.SIGTERM)}
sys.argv = ["cpu_pool", "--execute", str(root / "control"),
            str(root / "request.json"), str(root / "result.json")]
status = cpu_pool.main()
(root / "handlers-restored.json").write_text(json.dumps({
    str(sig): signal.getsignal(sig) == previous[sig] for sig in previous}))
raise SystemExit(status)
'''


def _bundle(tmp_path):
    control = tmp_path / "control"
    control.mkdir()
    work = tmp_path / "work/candidate"
    work.mkdir(parents=True)
    program = work / "program.py"
    program.write_text("raise AssertionError('the test must not launch candidates')\n")
    task = tmp_path / "task.yaml"
    task.write_text("{}\n")
    evaluator = tmp_path / "evaluator.py"
    evaluator.write_text('''
import os
from openevolve.evaluation_result import EvaluationResult
from openevolve.modular_utils import slurm_bwrap_backend as backend
from openevolve.modular_utils.resource_containment import ResourceContainmentFatal
def evaluate(program_path, temp_dir):
    cfg = backend.SlurmBwrapExecutionBackendConfig(
        python_executable="/usr/bin/python3", runtime_roots=[], step_cpus=1,
        logical_cpus=2, memory_mb=0, cleanup_timeout_seconds=.6)
    try:
        backend.SlurmBwrapExecutionBackend(cfg).run_program(program_path, temp_dir, 30)
    except ResourceContainmentFatal:
        if os.environ["TEST_SWALLOW"] != "1":
            raise
    return EvaluationResult({"execution_telemetry_v1_closure_verified": 1},
        {"execution_telemetry_v1": {"backend": "slurm_bwrap_v1", "closure_verified": 1,
                                    "cpuset_cpus": [1, 2], "node": "test-node"}})
''')
    cpu_pool._write(control / "manifest.json", {
        "session": "signals", "work_root": str(work.parent), "task_config": str(task),
        "task_config_sha256": cpu_pool._digest(task), "evaluation_file": str(evaluator),
        "evaluation_file_sha256": cpu_pool._digest(evaluator), "python_path": list(sys.path),
        "result_limit": 1048576, "leader_job_id": "101", "extra_component_job_id": "102",
    })
    cpu_pool._write(tmp_path / "request.json", {"session": "signals", "request_id": "one",
        "program_path": str(program), "temp_dir": str(work)})
    child = tmp_path / "child.py"
    child.write_text(CHILD)
    return child


def _wait_for(path, proc):
    deadline = time.monotonic() + 5
    while not path.exists():
        if proc.poll() is not None:
            pytest.fail(f"evaluator exited before {path.name}: {proc.communicate()}")
        assert time.monotonic() < deadline, f"timed out waiting for {path.name}"
        time.sleep(.01)


@pytest.mark.parametrize("closed,swallow", [(True, False), (True, True), (False, False), (False, True)])
def test_repeated_signals_finish_backend_cleanup_without_false_success(tmp_path, closed, swallow):
    child = _bundle(tmp_path)
    env = {**os.environ, "PYTHONPATH": str(ROOT / "openevolve_adapted"),
           "SLURM_JOB_ID": "101", "SLURM_JOB_ID_HET_GROUP_1": "102",
           "SLURMD_NODENAME": "test-node", "TEST_CLOSED": str(int(closed)),
           "TEST_SWALLOW": str(int(swallow))}
    proc = subprocess.Popen([sys.executable, str(child), str(tmp_path)], env=env,
                            stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    try:
        _wait_for(tmp_path / "running", proc)
        proc.send_signal(signal.SIGINT)
        _wait_for(tmp_path / "cleanup-wait", proc)
        for signum in (signal.SIGTERM, signal.SIGINT, signal.SIGTERM):
            proc.send_signal(signum)
            time.sleep(.015)
        (tmp_path / "release-wait").touch()
        _wait_for(tmp_path / "cleanup-step", proc)
        for signum in (signal.SIGINT, signal.SIGTERM, signal.SIGINT):
            proc.send_signal(signum)
            time.sleep(.015)
        (tmp_path / "release-step").touch()
        stdout, stderr = proc.communicate(timeout=5)
        assert proc.returncode == 1, (stdout, stderr)
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.communicate(timeout=5)
    response = cpu_pool._read(tmp_path / "result.json")
    assert (tmp_path / "wait-completed").exists()
    assert response["closure_verified"] is closed
    assert response["fatal"]["reason_code"] == (
        "closure_unverified" if not closed and swallow else "cpu_pool_stopped"
    )
    if not closed and not swallow:
        assert response["fatal"]["diagnostics"]["cleanup_failure"]["reason_code"] == "closure_unverified"
    assert response["fatal"]["diagnostics"]["cancellation_signal"] == signal.SIGINT
    assert "KeyboardInterrupt" not in response["fatal"]["diagnostics"]["evaluator_traceback"]
    assert "result" not in response and "result_kind" not in response
    assert all(cpu_pool._read(tmp_path / "handlers-restored.json").values())
    assert (tmp_path / "cancellation-calls").read_text() == "called\n"


def test_signal_during_publication_replaces_success_before_child_exit(tmp_path):
    child = _bundle(tmp_path)
    env = {**os.environ, "PYTHONPATH": str(ROOT / "openevolve_adapted"),
           "SLURM_JOB_ID": "101", "SLURM_JOB_ID_HET_GROUP_1": "102",
           "SLURMD_NODENAME": "test-node", "TEST_PUBLICATION": "1"}
    completed = subprocess.run([sys.executable, str(child), str(tmp_path)], env=env,
                               capture_output=True, text=True, timeout=5)
    assert completed.returncode == 1, completed.stderr
    response = cpu_pool._read(tmp_path / "result.json")
    assert response["fatal"]["reason_code"] == "cpu_pool_stopped"
    assert response["fatal"]["diagnostics"]["cancellation_signal"] == signal.SIGTERM
    assert response["closure_verified"] is True
    assert "result" not in response and "result_kind" not in response
    assert all(cpu_pool._read(tmp_path / "handlers-restored.json").values())
    assert (tmp_path / "cancellation-calls").read_text() == "called\n"


@pytest.mark.parametrize("background", [False, True])
def test_imported_execute_never_changes_process_signal_handlers(tmp_path, monkeypatch, background):
    (tmp_path / "manifest.json").write_text(json.dumps({"session": "test", "result_limit": 1048576}))
    (tmp_path / "request.json").write_text(json.dumps({"request_id": "one"}))
    monkeypatch.setenv("TT_CPU_POOL_CLOSURE_LEDGER", "restored-after-test")
    monkeypatch.setattr(cpu_pool, "_check_manifest", lambda _: (_ for _ in ()).throw(ValueError("test stop")))
    monkeypatch.setattr(signal, "signal", lambda *args: pytest.fail("must not change global handlers"))
    statuses = []
    def execute():
        statuses.append(cpu_pool._execute(tmp_path, tmp_path / "request.json", tmp_path / "result.json",
                                          cooperative_signals=background))
    if background:
        thread = threading.Thread(target=execute)
        thread.start()
        thread.join(timeout=5)
        assert not thread.is_alive()
    else:
        execute()
    assert statuses == [1]
    fatal = cpu_pool._read(tmp_path / "result.json")["fatal"]
    assert fatal["reason_code"] == ("cpu_pool_configuration" if background else "cpu_pool_evaluator_failed")
