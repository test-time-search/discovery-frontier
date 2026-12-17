"""Keep originating CPU failures readable after concurrent shutdown and cleanup."""
from collections import deque
import concurrent.futures
import json
from pathlib import Path
import sys
import threading
import time

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "openevolve_adapted"))
from openevolve.modular_utils import cpu_pool, slurm_bwrap_backend as backend
from openevolve.modular_utils import cpu_pool_control
from openevolve.modular_utils.resource_containment import ResourceContainmentFatal


class FakeChannel:
    log_tail = "worker stderr retained through control"

    def __init__(self):
        self.stops = []

    def stop(self, record):
        self.stops.append(record)

    def close(self, timeout=2):
        pass


def join_diagnostics(pool):
    deadline = time.monotonic() + 2
    while pool._failure_writer is None and time.monotonic() < deadline:
        time.sleep(.005)
    assert pool._failure_writer is not None
    while pool._failure_writer.ident is None and time.monotonic() < deadline:
        time.sleep(.005)
    assert pool._failure_writer.ident is not None
    pool._failure_writer.join(timeout=2)
    assert not pool._failure_writer.is_alive()


def worker_fatal(pool, fatal, request_id=None, rank=0, node="dgx008"):
    pool._worker_event({"event": "fatal", "session": pool.session, "rank": rank,
                        "node": node, "request_id": request_id, "fatal": fatal})


@pytest.fixture
def pool(tmp_path, monkeypatch):
    pool = object.__new__(cpu_pool.CpuPool)
    pool._condition = threading.Condition(threading.RLock())
    pool._available, pool._waiters = deque([0]), deque()
    pool._pending_results = {}
    pool._active = 0
    pool._closing = pool._closed = False
    pool._poison = pool._launcher = pool._launcher_log = None
    pool._ready = True
    pool._heartbeat_stop = threading.Event()
    pool._channel = FakeChannel()
    pool._worker_ready, pool._worker_stopped, pool._worker_failures = {}, {}, {}
    pool._failure_writer = None
    pool._monitor = threading.Thread(target=lambda: None)
    pool._monitor.start()
    pool._monitor.join()
    pool.config = {"extra_nodes": 0}
    pool.cleanup_seconds = 1
    pool.session = "failure-test"
    pool.control = tmp_path / "control"
    pool.control.mkdir()
    pool.stop_path = pool.control / "stop.json"
    pool._local_root = tmp_path / "local"
    pool._local_root.mkdir()
    pool._local_stop = pool._local_root / "stop"
    pool.work_root = str(tmp_path / "work")
    Path(pool.work_root).mkdir()
    pool.manifest = {"session": pool.session, "work_root": pool.work_root}
    pool.nodes = {0: "dgx015"}
    pool.result_limit = cpu_pool._CONTROL_LIMIT
    monkeypatch.setattr(cpu_pool, "cancel_cpu_pool_execution", lambda: None)
    return pool


def test_first_fatal_reaches_waiters_in_memory_and_survives_close(pool):
    work = Path(pool.work_root) / "candidate"
    work.mkdir()
    program = work / "program.py"
    program.write_text("pass\n")
    error = ResourceContainmentFatal(
        "isolation_start_failed", "bwrap startup diagnostic", diagnostics={
            "request_token": "candidate-token", "control_dir": "/tmp/tt-slurm-control-original",
            "stderr": "bwrap startup diagnostic", "exit_code": 1,
        })
    ready = threading.Event()
    pool._pending_results["waiting-request"] = (1, ready)

    def waiter():
        assert ready.wait(2)
        with pytest.raises(ResourceContainmentFatal) as caught:
            pool._check_liveness()
        return caught.value

    def fail(program_path, temp_dir):
        raise error

    with concurrent.futures.ThreadPoolExecutor(1) as executor:
        waiting = executor.submit(waiter)
        with pytest.raises(ResourceContainmentFatal) as caught:
            pool.evaluate(fail, str(program), str(work))
        propagated = waiting.result(timeout=2)
    assert caught.value is propagated is error
    assert pool._channel.stops[0]["fatal"]["reason_code"] == error.reason_code
    join_diagnostics(pool)
    persisted = cpu_pool._read(pool.control / "first_failure.json")
    assert persisted["node"] == "dgx015"
    assert persisted["request"]["program_path"] == str(program)
    assert persisted["fatal"]["diagnostics"]["request_token"] == "candidate-token"
    assert persisted["fatal"]["message"] == "bwrap startup diagnostic"
    assert persisted["fatal"]["reason_code"] == "isolation_start_failed"
    first_bytes = (pool.control / "first_failure.json").read_bytes()
    stop_bytes = pool.stop_path.read_bytes()
    pool.abort("secondary_failure", failure=RuntimeError("cleanup failed"))
    pool.close()
    assert pool._closed and pool._active == 0
    assert (pool.control / "first_failure.json").read_bytes() == first_bytes
    assert pool.stop_path.read_bytes() == stop_bytes
    assert json.loads(stop_bytes)["reason"] == "isolation_start_failed"


def test_unavailable_diagnostic_storage_still_cancels_and_keeps_original_failure(pool, monkeypatch):
    cancelled = threading.Event()
    ready = threading.Event()
    pool._pending_results["waiting"] = (1, ready)
    monkeypatch.setattr(cpu_pool, "cancel_cpu_pool_execution", cancelled.set)

    def unavailable(*args, **kwargs):
        raise OSError("shared storage unavailable")

    monkeypatch.setattr(cpu_pool, "_write", unavailable)
    error = ResourceContainmentFatal("isolation_start_failed", "original failure")
    pool.abort(error.reason_code, failure=error)
    assert cancelled.is_set() and ready.is_set() and pool._heartbeat_stop.is_set()
    assert pool._poison is error
    assert pool._channel.stops[0]["fatal"]["reason_code"] == error.reason_code
    join_diagnostics(pool)
    assert error.diagnostics["failure_record_error"] == "shared storage unavailable"


def test_remote_fatal_keeps_worker_identity_in_shared_first_failure(pool, monkeypatch):
    pool._available = deque([1])
    pool.nodes[1] = "dgx008"
    remote = pool.control / "node-0"
    (remote / "requests").mkdir(parents=True)
    (remote / "results").mkdir()
    work = Path(pool.work_root) / "remote-candidate"
    work.mkdir()
    program = work / "program.py"
    program.write_text("pass\n")
    submitted = threading.Event()
    original_write = cpu_pool._write

    def write(path, value, *args, **kwargs):
        original_write(path, value, *args, **kwargs)
        if Path(path).parent == remote / "requests":
            submitted.set()

    monkeypatch.setattr(cpu_pool, "_write", write)
    with concurrent.futures.ThreadPoolExecutor(1) as executor:
        future = executor.submit(pool.evaluate, None, str(program), str(work))
        assert submitted.wait(2)
        request_path = next((remote / "requests").iterdir())
        request = cpu_pool._read(request_path)
        cpu_pool._write(remote / "results" / request_path.name, {
            "session": pool.session, "request_id": request["request_id"],
            "fatal": {"reason_code": "isolation_start_failed", "message": "remote bwrap error",
                      "diagnostics": {"node": "dgx008", "step_id": "550809.123", "request_token": "remote-token"}},
        })
        pool._notify_ready_results()
        with pytest.raises(ResourceContainmentFatal, match="remote bwrap error"):
            future.result(timeout=2)
    join_diagnostics(pool)
    persisted = cpu_pool._read(pool.control / "first_failure.json")
    assert persisted["node"] == "dgx008"
    assert persisted["request"]["request_id"] == request["request_id"]
    assert persisted["fatal"]["diagnostics"]["step_id"] == "550809.123"
    assert persisted["fatal"]["diagnostics"]["request_token"] == "remote-token"
    assert (remote / "results" / request_path.name).exists()


def test_normal_close_does_not_create_a_failure_record(pool):
    pool.close()
    assert cpu_pool._read(pool.stop_path)["reason"] == "pool_close"
    assert not (pool.control / "first_failure.json").exists()


def test_compact_remote_fatal_preserves_archive_locator_and_manager_reconstructs_path(pool):
    pool.config["extra_nodes"] = 1
    pool.nodes[1] = "worker-node"
    raw = cpu_pool_control._frame({
        "event": "fatal", "session": pool.session, "rank": 0, "node": "worker-node",
        "request_id": "original-request", "fatal": {
            "reason_code": "prepare_failed", "message": "original error " * 1000,
            "diagnostics": {"remote_diagnostics_rank": 0,
                            "remote_diagnostics_path": "/a/" + "very-long-path/" * 200,
                            "trusted_programs": {"prepare": "x" * 65536}},
        },
    })
    assert len(raw) <= cpu_pool_control._FRAME_LIMIT
    record = json.loads(raw[len(cpu_pool_control._PREFIX):])
    assert record["fatal"]["diagnostics"]["remote_diagnostics_rank"] == 0
    pool._worker_event(record)
    assert pool._poison.reason_code == "prepare_failed"
    assert pool._poison.diagnostics["remote_diagnostics_path"] == str(pool.control / "node-0/first_failure.json")
    assert pool._poison.diagnostics["diagnostics_origin_node"] == "worker-node"
    assert pool._poison.diagnostics["remote_diagnostics_status"] == "pending"
    # A manager stop echo must preserve the short locator through truncation too.
    echo = cpu_pool_control._frame({"event": "stop", "session": pool.session,
                                   **pool._channel.stops[0]})
    assert json.loads(echo[len(cpu_pool_control._PREFIX):])["fatal"]["diagnostics"]["remote_diagnostics_rank"] == 0
    join_diagnostics(pool)


@pytest.mark.parametrize("observe", ["worker_stop", "cancelled_response"])
def test_manager_propagates_worker_stop_cause_before_secondary_cancel(pool, monkeypatch, observe):
    pool.config["extra_nodes"] = 1
    pool.nodes[1] = "dgx008"
    pool._available = deque([1])
    remote = pool.control / "node-0"
    (remote / "requests").mkdir(parents=True)
    (remote / "results").mkdir()
    work = Path(pool.work_root) / "candidate"
    work.mkdir()
    program = work / "program.py"
    program.write_text("pass\n")
    submitted = threading.Event()
    original_write = cpu_pool._write

    def write(path, value, *args, **kwargs):
        original_write(path, value, *args, **kwargs)
        if Path(path).parent == remote / "requests":
            submitted.set()

    monkeypatch.setattr(cpu_pool, "_write", write)
    with concurrent.futures.ThreadPoolExecutor(1) as executor:
        future = executor.submit(pool.evaluate, None, str(program), str(work))
        assert submitted.wait(2)
        request_path = next((remote / "requests").iterdir())
        request = cpu_pool._read(request_path)
        worker_fatal(pool, {
            "reason_code": "cpu_pool_heartbeat_expired", "message": "CPU worker heartbeat lease expired",
            "diagnostics": {"heartbeat_unobserved_seconds": 31, "stop_source": "control"},
        })
        cpu_pool._write(remote / "results" / request_path.name, {
            "session": pool.session, "request_id": request["request_id"], "closure_verified": True,
            "fatal": {"reason_code": "cpu_pool_evaluator_failed", "message": "",
                      "diagnostics": {"exception_type": "KeyboardInterrupt"}},
        })
        assert not (remote / "stopped.json").exists()
        if observe == "worker_stop":
            pool._worker_event({
                "event": "stopped", "rank": 0, "session": pool.session,
                "first_failure_request_id": None, "closure_verified": True,
            })
        else:
            pool._notify_ready_results()
        with pytest.raises(ResourceContainmentFatal, match="heartbeat lease expired") as caught:
            future.result(timeout=2)
    assert caught.value.reason_code == "cpu_pool_heartbeat_expired"
    join_diagnostics(pool)
    persisted = cpu_pool._read(pool.control / "first_failure.json")
    assert persisted["request_id"] is None  # Cancellation victim is not the cause.
    assert persisted["node"] == "dgx008"
    assert persisted["fatal"]["diagnostics"]["heartbeat_unobserved_seconds"] == 31
    assert persisted["fatal"]["diagnostics"]["stop_source"] == "control"


def test_worker_control_keeps_first_typed_cause_and_ignores_stale_shared_records(pool):
    pool.config["extra_nodes"] = 3
    for rank, session, when, reason in (
        (0, "stale-session", 1, "stale_failure"),
        (1, pool.session, 2, "isolation_start_failed"),
        (2, pool.session, 3, "cpu_pool_stopped"),
    ):
        node = pool.control / f"node-{rank}"
        node.mkdir()
        cpu_pool._write(node / "stop_reason.json", {
            "schema_version": 1, "session": session, "node": f"worker-{rank}", "time": when,
            "request_id": "original-request" if rank == 1 else None,
            "fatal": {"reason_code": reason, "message": reason, "diagnostics": {}},
        })
    worker_fatal(pool, {"reason_code": "isolation_start_failed", "message": "original", "diagnostics": {}},
                 request_id="original-request", rank=1, node="worker-1")
    worker_fatal(pool, {"reason_code": "cpu_pool_stopped", "message": "secondary", "diagnostics": {}},
                 rank=2, node="worker-2")
    failure = pool._worker_failure("worker exited")
    assert failure.reason_code == "isolation_start_failed"
    assert failure.diagnostics["request_id"] == "original-request"
    assert failure.diagnostics["node"] == "worker-1"
    join_diagnostics(pool)


@pytest.mark.parametrize("error_type", [AssertionError, KeyboardInterrupt, ResourceContainmentFatal])
@pytest.mark.parametrize("closed", [True, False])
def test_execute_failure_diagnostics_survive_worker_loss_and_first_failure(
    pool, monkeypatch, error_type, closed,
):
    pool.config["extra_nodes"] = 1
    pool.nodes[1] = "dgx008"
    remote = pool.control / "node-0"
    (remote / "results").mkdir(parents=True)
    request = {"session": pool.session, "request_id": "original-request",
               "program_path": str(Path(pool.work_root) / "program.py"),
               "temp_dir": pool.work_root}
    request_path = pool.control / "request.json"
    output = remote / "results/original-request.json"
    cpu_pool._write(request_path, request)
    cpu_pool._write(pool.control / "manifest.json", {
        "session": pool.session, "result_limit": pool.result_limit,
    })
    error = (ResourceContainmentFatal("original_reason", "original message", diagnostics={
        "infrastructure_traceback": "original runner traceback", "stage": "score",
        "exception_type": "wrong", "request_id": "wrong", "program_path": "wrong",
        "temp_dir": "wrong", "closure_verified": not closed,
    }) if error_type is ResourceContainmentFatal else error_type())

    def trusted_evaluator_failure(_manifest):
        try:
            raise ValueError("underlying cause")
        except ValueError as cause:
            raise error from cause

    monkeypatch.setattr(cpu_pool, "_check_manifest", trusted_evaluator_failure)
    monkeypatch.setattr(cpu_pool, "_ledger_closed", lambda _: closed)
    monkeypatch.setenv("TT_CPU_POOL_CLOSURE_LEDGER", "restored-after-test")
    assert cpu_pool._execute(pool.control, request_path, output) == 1
    response = cpu_pool._read(output)
    fatal = response["fatal"]
    assert fatal["reason_code"] == getattr(error, "reason_code", "cpu_pool_evaluator_failed")
    assert fatal["message"] == str(error)
    assert response["closure_verified"] is closed
    diagnostics = fatal["diagnostics"]
    assert diagnostics["exception_type"] == error_type.__name__
    assert diagnostics["closure_verified"] is closed
    assert diagnostics["request_id"] == request["request_id"]
    assert diagnostics["program_path"] == request["program_path"]
    assert diagnostics["temp_dir"] == request["temp_dir"]
    assert "trusted_evaluator_failure" in diagnostics["evaluator_traceback"]
    assert "ValueError: underlying cause" in diagnostics["evaluator_traceback"]
    assert error_type.__name__ in diagnostics["evaluator_traceback"]
    assert not diagnostics["evaluator_traceback_truncated"]
    if error_type is ResourceContainmentFatal:
        assert diagnostics["infrastructure_traceback"] == "original runner traceback"
        assert diagnostics["stage"] == "score"

    # The worker publishes the original typed failure before its stop event.
    pool._pending_results[request["request_id"]] = (1, threading.Event())
    worker_fatal(pool, fatal, request_id=request["request_id"])
    pool._worker_event({"event": "stopped", "rank": 0,
        "session": pool.session, "first_failure_request_id": request["request_id"],
        "closure_verified": closed,
    })
    join_diagnostics(pool)
    persisted = cpu_pool._read(pool.control / "first_failure.json")
    assert persisted["node"] == "dgx008"
    assert persisted["request_id"] == request["request_id"]
    for key, value in diagnostics.items():
        assert persisted["fatal"]["diagnostics"][key] == value


def test_local_empty_exception_keeps_traceback_without_changing_pool_failure_semantics(pool):
    work = Path(pool.work_root) / "candidate"
    work.mkdir()
    program = work / "program.py"
    program.write_text("pass\n")

    def local_evaluator_failure(program_path, temp_dir):
        raise AssertionError()

    with pytest.raises(ResourceContainmentFatal) as caught:
        pool.evaluate(local_evaluator_failure, str(program), str(work))
    assert caught.value.reason_code == "cpu_pool_evaluation_failed"
    assert isinstance(caught.value.__cause__, AssertionError)
    join_diagnostics(pool)
    persisted = cpu_pool._read(pool.control / "first_failure.json")
    assert persisted["reason"] == "AssertionError"
    assert persisted["fatal"]["reason_code"] == "cpu_pool_stopped"
    diagnostics = persisted["fatal"]["diagnostics"]
    assert diagnostics["exception_type"] == "AssertionError"
    assert "local_evaluator_failure" in diagnostics["evaluator_traceback"]
    assert diagnostics["program_path"] == str(program)
    assert diagnostics["temp_dir"] == str(work)
    assert diagnostics["request_id"] == persisted["request_id"]


def test_execute_bounds_large_unicode_failure_diagnostics(tmp_path, monkeypatch):
    control = tmp_path / "control"
    control.mkdir()
    request_path, output = control / "request.json", control / "result.json"
    cpu_pool._write(control / "manifest.json", {"session": "bounded", "result_limit": 1048576})
    cpu_pool._write(request_path, {
        "request_id": "x" * 200, "program_path": "/" + "错" * 5000,
        "temp_dir": "/" + "误" * 5000,
    })

    def long_failure(_manifest):
        raise ValueError("错误" * 20000)

    monkeypatch.setattr(cpu_pool, "_check_manifest", long_failure)
    monkeypatch.setenv("TT_CPU_POOL_CLOSURE_LEDGER", "restored-after-test")
    assert cpu_pool._execute(control, request_path, output) == 1
    fatal = cpu_pool._read(output)["fatal"]
    diagnostics = fatal["diagnostics"]
    assert len(fatal["message"]) == 8000
    assert diagnostics["exception_type"] == "ValueError"
    assert len(diagnostics["evaluator_traceback"]) == 16384
    assert diagnostics["evaluator_traceback_truncated"]
    assert "long_failure" in diagnostics["evaluator_traceback"]
    assert len(diagnostics["program_path"]) == len(diagnostics["temp_dir"]) == 4096
    assert len(diagnostics["request_id"]) == 128
    assert output.stat().st_size < 1048576


@pytest.mark.parametrize("lost", ["worker", "launcher"])
def test_worker_exit_prefers_its_published_fatal_over_generic_liveness_failure(pool, lost):
    pool.config["extra_nodes"] = 1
    pool.nodes[1] = "dgx008"
    ready = threading.Event()
    pool._pending_results["earlier-cancelled-request"] = (1, threading.Event())
    pool._pending_results["original-request"] = (1, ready)
    remote = pool.control / "node-0"
    (remote / "results").mkdir(parents=True)
    cpu_pool._write(remote / "results/original-request.json", {
        "session": pool.session, "request_id": "original-request",
        "fatal": {"reason_code": "isolation_start_failed", "message": "original worker failure",
                  "diagnostics": {"request_token": "original-token", "stderr": "bwrap error"}},
    })
    cpu_pool._write(remote / "results/earlier-cancelled-request.json", {
        "session": pool.session, "request_id": "earlier-cancelled-request",
        "fatal": {"reason_code": "cpu_pool_evaluator_failed", "message": "", "diagnostics": {}},
    })
    worker_fatal(pool, {
        "reason_code": "isolation_start_failed", "message": "original worker failure",
        "diagnostics": {"request_token": "original-token", "stderr": "bwrap error"},
    }, request_id="original-request")
    pool._worker_event({"event": "stopped", "rank": 0,
        "session": pool.session, "closure_verified": True,
        "first_failure_request_id": "original-request",
    })
    if lost == "launcher":
        pool._monitor_failed(ResourceContainmentFatal("cpu_pool_control_eof", "launcher exited"))
    assert ready.is_set()
    assert pool._poison.reason_code == "isolation_start_failed"
    join_diagnostics(pool)
    persisted = cpu_pool._read(pool.control / "first_failure.json")
    assert persisted["node"] == "dgx008" and persisted["request_id"] == "original-request"
    assert persisted["fatal"]["message"] == "original worker failure"
    assert persisted["fatal"]["diagnostics"]["request_token"] == "original-token"


@pytest.mark.parametrize("stderr", ["", "bwrap: startup failed\n" + "x" * 20000])
def test_runner_fatal_preserves_node_identity_and_bounded_streams(tmp_path, monkeypatch, stderr):
    control = tmp_path / "control"
    control.mkdir()
    work = tmp_path / "work"
    work.mkdir()
    program = work / "program.py"
    program.write_text("pass\n")
    monkeypatch.setenv("SLURM_JOB_ID", "550808")
    monkeypatch.setenv("SLURMD_NODENAME", "dgx015")
    for name in ("SLURM_HET_SIZE", "TT_CPU_POOL_HET_GROUP", "TT_CPU_POOL_STOP_FILE",
                 "TT_CPU_POOL_CLOSURE_LEDGER"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr(backend.shutil, "which", lambda _: "/usr/bin/srun")
    monkeypatch.setattr(backend.tempfile, "mkdtemp", lambda **_: str(control))
    monkeypatch.setattr(backend, "_step_empty", lambda _: True)

    class FinishedStep:
        returncode = 0

        def __init__(self, command, **kwargs):
            request = json.loads((control / "request.json").read_text())
            (control / "started.json").write_text(json.dumps({
                "token": request["token"], "step_path": "/fake/step", "step_id": "550808.123",
            }))
            (control / "result.json").write_text(json.dumps({
                "token": request["token"], "fatal": "isolation_start_failed", "exit_code": 1,
                "stdout": "y" * 20000, "stderr": stderr,
                "resource_telemetry": {"resource_status": "completed", "phases": [
                    {"isolation_startup_info": "", "isolation_startup_info_bytes": 0}]},
            }))

        def poll(self):
            return self.returncode

    monkeypatch.setattr(backend.subprocess, "Popen", FinishedStep)
    cfg = backend.SlurmBwrapExecutionBackendConfig(
        python_executable="/usr/bin/python3", runtime_roots=[], step_cpus=1, logical_cpus=2, memory_mb=0)
    with pytest.raises(ResourceContainmentFatal) as caught:
        backend.SlurmBwrapExecutionBackend(cfg).run_program(str(program), str(work), 1)
    error = caught.value
    assert error.reason_code == "isolation_start_failed"
    assert "node=dgx015" in str(error) and "step_id=550808.123" in str(error)
    assert error.diagnostics["request_token"] == json.loads((control / "request.json").read_text())["token"]
    assert error.diagnostics["leader_job_id"] == error.diagnostics["component_job_id"] == "550808"
    assert error.diagnostics["exit_code"] == 1 and error.diagnostics["launcher_exit"] == 0
    assert error.diagnostics["stderr"] == stderr[:8192]
    assert error.diagnostics["stdout"] == "y" * 8192
    assert "runner reported no stderr" in str(error) if not stderr else stderr[:8192] in str(error)
    assert (control / "result.json").exists()
