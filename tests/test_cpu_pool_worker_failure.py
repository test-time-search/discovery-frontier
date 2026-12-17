"""Worker supervision stays live while shared storage fails or stops responding."""
from contextlib import suppress
import json
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import time
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "openevolve_adapted"))
from openevolve.modular_utils import cpu_pool, cpu_pool_control


_EVALUATOR = '''
import json, os, signal, time
from pathlib import Path
from openevolve.evaluation_result import EvaluationResult
from openevolve.modular_utils import slurm_bwrap_backend as backend
from openevolve.modular_utils.resource_containment import ResourceContainmentFatal

def evaluate(program_path, temp_dir=None):
    work = Path(temp_dir)
    mode = Path(program_path).read_text().strip()
    with (work / "executions").open("a") as stream:
        stream.write(str(os.getpid()) + "\\n")
    previous = signal.getsignal(signal.SIGINT)
    def interrupt(signum, frame):
        with (work.parent.parent / "events.jsonl").open("a") as stream:
            stream.write(json.dumps({"event": "child_signal", "request_id": work.name}) + "\\n")
        previous(signum, frame)
    signal.signal(signal.SIGINT, interrupt)
    backend._pool_event(work.name, "opened")
    (work / "started").touch()
    try:
        if mode == "failure":
            deadline = time.monotonic() + 5
            while not (work.parent / "running" / "started").exists():
                if time.monotonic() > deadline:
                    raise AssertionError("sibling evaluator did not start")
                time.sleep(.01)
            raise ResourceContainmentFatal("isolation_start_failed", "original bwrap startup error",
                                           diagnostics={"control_dir": "/tmp/original-control", "detail": "x" * 2000})
        if mode.startswith("wait"):
            while not backend._cpu_pool_cancelled.wait(.01):
                pass
            if mode == "wait_slow_cleanup":
                time.sleep(.2)
        return EvaluationResult(
            {"execution_telemetry_v1_closure_verified": 1, "raw_score": .75},
            {"execution_telemetry_v1": {"backend": "slurm_bwrap_v1", "closure_verified": 1,
                                       "cpuset_cpus": [1, 113], "node": "worker-node"}},
        )
    finally:
        backend._pool_event(work.name, "closed")
'''


_WORKER = '''
import errno, json, os, sys, threading
from pathlib import Path
from openevolve.modular_utils import cpu_pool
control = Path(sys.argv[1])
root = control.parent
options = json.loads(sys.argv[2])
cpu_pool._POLL_SECONDS = .01
cpu_pool._LEASE_SECONDS = .5
original_write = cpu_pool._write
original_scandir = os.scandir
original_publish = cpu_pool.WorkerControl.publish
original_mkdtemp = cpu_pool.tempfile.mkdtemp
attempts = 0

def publish(channel, record):
    with (root / 'events.jsonl').open('a') as stream:
        stream.write(json.dumps(record) + '\\n')
    return original_publish(channel, record)

def mkdtemp(**kwargs):
    value = original_mkdtemp(**kwargs)
    (root / 'local_root').write_text(value)
    return value

def write(path, value, *args, **kwargs):
    global attempts
    path = Path(path)
    if path.parent == control / 'node-0/results':
        attempts += 1
        (root / 'publish_attempts').write_text(str(attempts))
        if options.get('result_eio') and attempts <= 2:
            raise OSError(errno.EIO, 'temporary shared result write failure')
    if options.get('block_diagnostics') and path.parent == control / 'node-0' and path.name in {'stop_reason.json', 'stopped.json'}:
        (root / 'diagnostics_blocked').touch()
        threading.Event().wait(10)
    return original_write(path, value, *args, **kwargs)

def scandir(path):
    if isinstance(path, int):
        return original_scandir(path)
    path = Path(path)
    if options.get('block_scan') and path == control / 'node-0/requests' and (root / 'work/running/started').exists():
        (root / 'scan_blocked').touch()
        threading.Event().wait(10)
    return original_scandir(path)

cpu_pool._write = write
cpu_pool.tempfile.mkdtemp = mkdtemp
cpu_pool.WorkerControl.publish = publish
os.scandir = scandir
raise SystemExit(cpu_pool._worker(control))
'''


def wait_for(predicate, run, timeout=5):
    deadline = time.monotonic() + timeout
    while not predicate():
        if run.proc.poll() is not None or time.monotonic() >= deadline:
            raise AssertionError(f"Worker did not reach expected state: {run.events!r}; {run.channel.log_tail}")
        time.sleep(.01)


def events(run, name):
    return [item for item in run.events if item.get("event") == name]


def stop(run, reason="test_complete", request_id=None):
    run.channel.stop({"request_id": request_id, "fatal": {
        "reason_code": reason, "message": "original manager failure", "diagnostics": {},
    }})


def finish(run):
    assert run.proc.wait(timeout=5) == 0, run.channel.log_tail
    deadline = time.monotonic() + 1
    while not events(run, "stopped") and time.monotonic() < deadline:
        time.sleep(.01)
    assert events(run, "stopped")[-1]["closure_verified"] is True


@pytest.fixture
def worker(tmp_path):
    runs = []

    def start(requests, **options):
        root = tmp_path / str(len(runs))
        control = root / "control"
        node = control / "node-0"
        (node / "requests").mkdir(parents=True)
        (node / "results").mkdir()
        task = root / "task.yaml"
        evaluator = root / "evaluator.py"
        task.write_text("{}\n")
        evaluator.write_text(_EVALUATOR)
        session = "worker-control-integration"
        manifest = {
            "session": session, "control_protocol": "slurm_stdio_v1",
            "work_root": str(root / "work"), "python": sys.executable, "python_path": list(sys.path),
            "leader_job_id": "101", "extra_component_job_id": "102",
            "config": {"schema_version": 1, "main_slots": 1, "extra_nodes": 1,
                       "extra_cpus": 2 * (len(requests) + 1), "extra_slots": len(requests),
                       "main_cpus": 2, "main_gpus": 0},
            "task_config": str(task), "task_config_sha256": cpu_pool._digest(task),
            "evaluation_file": str(evaluator), "evaluation_file_sha256": cpu_pool._digest(evaluator),
            "result_limit": 1048576, "cleanup_seconds": 2,
        }
        cpu_pool._write(control / "manifest.json", manifest)
        for request_id, behavior in requests.items():
            work = root / "work" / request_id
            work.mkdir(parents=True)
            program = work / "program.py"
            program.write_text(behavior)
            cpu_pool._write(node / "requests" / (request_id + ".json"), {
                "session": session, "request_id": request_id,
                "program_path": str(program), "temp_dir": str(work),
            })
        env = {key: value for key, value in os.environ.items()
               if not key.startswith(("SLURM_", "TT_CPU_POOL_"))}
        env.update(PYTHONPATH=str(ROOT / "openevolve_adapted"), SLURM_PROCID="0", SLURM_JOB_ID="101",
                   SLURM_HET_SIZE="2", SLURM_JOB_ID_HET_GROUP_1="102", SLURMD_NODENAME="worker-node")
        proc = subprocess.Popen([sys.executable, "-c", _WORKER, str(control), json.dumps(options)],
                                stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, env=env)
        observed, errors = [], []
        channel = cpu_pool_control.ManagerControl(proc, session, observed.append, errors.append, lease_seconds=.3)
        run = SimpleNamespace(root=root, control=control, node=node, proc=proc,
                              events=observed, errors=errors, channel=channel)
        runs.append(run)
        channel.start()
        wait_for(lambda: events(run, "ready"), run)
        return run

    yield start
    for run in runs:
        if run.proc.poll() is None:
            stop(run)
            with suppress(subprocess.TimeoutExpired):
                run.proc.wait(timeout=4)
        run.channel.close()
        if run.proc.poll() is None:
            run.proc.kill()
        run.proc.wait(timeout=3)
        for path in (run.root / "work").glob("*/executions"):
            for pid in path.read_text().splitlines():
                with suppress(ProcessLookupError):
                    os.killpg(int(pid), signal.SIGKILL)
        run.proc.stdin.close()
        run.proc.stdout.close()
        local_path = run.root / "local_root"
        if local_path.exists():
            shutil.rmtree(local_path.read_text(), ignore_errors=True)


def test_worker_reports_original_failure_before_sibling_cancellation(worker):
    run = worker({"running": "wait", "original": "failure"}, block_diagnostics=True)
    finish(run)
    first = events(run, "fatal")
    assert len(first) == 1
    assert first[0]["request_id"] == "original"
    assert first[0]["fatal"]["reason_code"] == "isolation_start_failed"
    assert first[0]["fatal"]["diagnostics"] == {
        "control_diagnostics_truncated": True, "remote_diagnostics_rank": 0,
    }
    local = Path((run.root / "local_root").read_text())
    full = cpu_pool._read(local / "stop_reason.json")
    assert full["request_id"] == "original"
    assert full["fatal"]["reason_code"] == "isolation_start_failed"
    assert full["fatal"]["diagnostics"]["control_dir"] == "/tmp/original-control"
    assert full["fatal"]["diagnostics"]["detail"] == "x" * 2000
    assert "original bwrap startup error" in full["fatal"]["diagnostics"]["evaluator_traceback"]
    assert events(run, "stopped")[0]["first_failure_request_id"] == "original"
    journal = [json.loads(line) for line in (run.root / "events.jsonl").read_text().splitlines()]
    origin = next(i for i, row in enumerate(journal) if row["event"] == "fatal")
    interrupted = next(i for i, row in enumerate(journal) if row["event"] == "child_signal")
    assert origin < interrupted
    assert (run.root / "diagnostics_blocked").exists()
    assert not (run.node / "stop_reason.json").exists()


@pytest.mark.parametrize("trigger, reason", [
    ("pool_stop", "original_pool_failure"),
    ("signal", "cpu_pool_worker_signal"),
    ("lease", "cpu_pool_heartbeat_expired"),
    ("eof", "cpu_pool_control_eof"),
])
def test_worker_closes_evaluator_for_control_or_signal_stop(worker, trigger, reason):
    run = worker({"running": "wait"}, block_diagnostics=True)
    wait_for(lambda: (run.root / "work/running/started").exists(), run)
    if trigger == "pool_stop":
        stop(run, reason, "original-request")
    elif trigger == "signal":
        run.proc.send_signal(signal.SIGINT)
        wait_for(lambda: events(run, "fatal"), run)
        run.proc.send_signal(signal.SIGTERM)
    else:
        run.channel.close()  # Stop automatic heartbeats, retain the worker's output pipe.
        if trigger == "eof":
            run.proc.stdin.close()
    if trigger in {"lease", "eof"}:
        assert run.proc.wait(timeout=5) == 0
        raw = run.proc.stdout.read()
        run.events.extend(json.loads(line[len(cpu_pool_control._PREFIX):]) for line in raw.splitlines()
                          if line.startswith(cpu_pool_control._PREFIX))
    else:
        finish(run)
    first = events(run, "fatal")
    assert len(first) == 1 and first[0]["fatal"]["reason_code"] == reason
    assert events(run, "stopped")[0]["closure_verified"] is True
    if trigger == "pool_stop":
        assert first[0]["request_id"] == "original-request"
    if trigger == "signal":
        assert first[0]["fatal"]["diagnostics"]["signal"] == signal.SIGINT


def test_transient_result_publication_retries_without_reexecuting_candidate(worker):
    run = worker({"normal": "success"}, result_eio=True)
    result_path = run.node / "results/normal.json"
    wait_for(result_path.exists, run)
    response = cpu_pool._read(result_path)
    assert response["closure_verified"] is True and "fatal" not in response
    assert cpu_pool._decode(response["result"])["metrics"]["raw_score"] == .75
    assert (run.root / "work/normal/executions").read_text().count("\n") == 1
    assert int((run.root / "publish_attempts").read_text()) == 3
    wait_for(lambda: not (run.node / "requests/normal.json").exists(), run)
    stop(run)
    finish(run)


def test_shared_request_scan_block_does_not_block_control_stop_or_closure(worker):
    run = worker({"running": "wait"}, block_scan=True, block_diagnostics=True)
    wait_for(lambda: (run.root / "scan_blocked").exists(), run)
    # Keep the shared scan blocked beyond the scaled lease. Real heartbeats
    # must keep this worker alive before the explicit stop is sent.
    time.sleep(.7)
    assert run.proc.poll() is None and not events(run, "fatal")
    started = time.monotonic()
    stop(run, "original_pool_failure", "original-request")
    finish(run)
    assert time.monotonic() - started < 3
    assert events(run, "fatal")[0]["fatal"]["reason_code"] == "original_pool_failure"
    assert events(run, "stopped")[0]["first_failure_request_id"] == "original-request"
    assert (run.root / "work/running/executions").read_text().count("\n") == 1


@pytest.mark.parametrize("behavior", ["wait", "wait_slow_cleanup"])
def test_disconnected_stdout_still_cleans_up_and_retains_full_diagnostics(worker, behavior):
    run = worker({"running": behavior})
    wait_for(lambda: (run.root / "work/running/started").exists(), run)
    run.channel.close()
    run.proc.stdout.close()  # Worker writes now fail with EPIPE.
    run.proc.stdin.write(cpu_pool_control._frame({
        "event": "stop", "session": "worker-control-integration", "request_id": "original-request",
        "fatal": {"reason_code": "original_pool_failure", "message": "preserve before output disconnect",
                  "diagnostics": {"original_detail": "retained"}},
    }))
    run.proc.stdin.flush()
    assert run.proc.wait(timeout=5) == 1  # Cleanup alone cannot prove delivery of the acknowledgement.
    local = Path((run.root / "local_root").read_text())
    full = cpu_pool._read(local / "stop_reason.json")
    assert full["request_id"] == "original-request"
    assert full["fatal"]["reason_code"] == "original_pool_failure"
    assert full["fatal"]["diagnostics"]["original_detail"] == "retained"
    stopped = cpu_pool._read(run.node / "stopped.json")
    assert stopped["closure_verified"] is True
    assert stopped["control_publish_error"]
    journal = [json.loads(line) for line in (run.root / "events.jsonl").read_text().splitlines()]
    assert any(row["event"] == "child_signal" for row in journal)
    pid = int((run.root / "work/running/executions").read_text())
    with pytest.raises(ProcessLookupError):
        os.kill(pid, 0)
