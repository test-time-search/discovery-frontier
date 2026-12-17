import concurrent.futures
from collections import deque
import os
from pathlib import Path
import subprocess
import sys
import threading
import time

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "openevolve_adapted"))
from openevolve.evaluation_result import EvaluationResult
from openevolve.modular_utils import cpu_pool
from openevolve.modular_utils.resource_containment import ResourceContainmentFatal


class FakeChannel:
    log_tail = ""

    def __init__(self):
        self.stops = []
        self.closed = False

    def stop(self, record):
        self.stops.append(record)

    def close(self, timeout=2):
        self.closed = True


def join_diagnostics(pool):
    if pool._closing:
        deadline = time.monotonic() + 2
        while pool._failure_writer is None and time.monotonic() < deadline:
            time.sleep(.005)
        assert pool._failure_writer is not None
    if pool._failure_writer is not None:
        # abort intentionally wakes waiters before creating its diagnostics
        # thread; wait for start() as well as the assignment to become visible.
        deadline = time.monotonic() + 2
        while pool._failure_writer.ident is None and time.monotonic() < deadline:
            time.sleep(.005)
        assert pool._failure_writer.ident is not None
        pool._failure_writer.join(timeout=2)
        assert not pool._failure_writer.is_alive()


def result(node):
    return EvaluationResult(
        {"execution_telemetry_v1_closure_verified": 1, "raw_score": .25},
        {"execution_telemetry_v1": {"backend": "slurm_bwrap_v1", "closure_verified": 1,
                                    "cpuset_cpus": [1, 113], "node": node}},
    )


def test_codec_preserves_tags_binary_unicode_and_tuple(tmp_path):
    original = {"type": "bytes", "value": "not a transport tag", "nested": [b"\0\xff", ("\ud800", "😀\0")]}
    wire = cpu_pool._encode(original)
    path = tmp_path / "wire.json"
    cpu_pool._write(path, wire)
    assert cpu_pool._decode(cpu_pool._read(path)) == original
    deep = b"metadata"
    for _ in range(80):
        deep = {"nested": deep}
    cpu_pool._write(path, cpu_pool._encode(deep))
    assert cpu_pool._decode(cpu_pool._read(path)) == deep
    circular = []
    circular.append(circular)
    with pytest.raises(ValueError, match="circular"):
        cpu_pool._encode(circular)
    with pytest.raises(ValueError, match="nonfinite"):
        cpu_pool._encode({"score": float("nan")})
    with pytest.raises(TypeError, match="Unsupported"):
        cpu_pool._encode(object())
    with pytest.raises(ResourceContainmentFatal, match="exceeds"):
        cpu_pool._write(path, wire, limit=4)


def test_worker_file_entrypoint_runs(tmp_path):
    env = {**os.environ, "PYTHONPATH": str(ROOT / "openevolve_adapted")}
    completed = subprocess.run([sys.executable, cpu_pool.__file__, "--help"],
                               env=env, capture_output=True, text=True, timeout=10)
    assert completed.returncode == 0, completed.stderr
    assert "--worker" in completed.stdout and "--execute" in completed.stdout


@pytest.mark.parametrize("closed", [False, True])
def test_fatal_keeps_type_and_requires_all_backend_closure_tokens(tmp_path, monkeypatch, closed):
    control = tmp_path / "control"
    control.mkdir()
    work_root = tmp_path / "work"
    work = work_root / "candidate"
    work.mkdir(parents=True)
    program = work / "program.py"
    program.write_text("pass\n")
    task = tmp_path / "task.yaml"
    task.write_text("{}\n")
    evaluator = tmp_path / "evaluator.py"
    evaluator.write_text(
        "from openevolve.modular_utils.slurm_bwrap_backend import _pool_event\n"
        "from openevolve.modular_utils.resource_containment import ResourceContainmentFatal\n"
        "def evaluate(program_path, temp_dir=None):\n"
        "    _pool_event('a', 'opened')\n"
        "    _pool_event('b', 'opened')\n"
        "    _pool_event('a', 'closed')\n"
        + ("    _pool_event('b', 'closed')\n" if closed else "")
        + "    raise ResourceContainmentFatal('test_fatal', 'preserve me', diagnostics={'stage': 'score'})\n"
    )
    manifest = {"session": "test", "work_root": str(work_root), "task_config": str(task),
                "task_config_sha256": cpu_pool._digest(task), "evaluation_file": str(evaluator),
                "evaluation_file_sha256": cpu_pool._digest(evaluator), "python_path": list(sys.path),
                "result_limit": 1048576, "leader_job_id": "101", "extra_component_job_id": "102"}
    monkeypatch.setenv("SLURM_JOB_ID", "101")
    monkeypatch.setenv("SLURM_HET_SIZE", "2")
    monkeypatch.setenv("SLURM_JOB_ID_HET_GROUP_1", "102")
    request = {"session": "test", "request_id": "one", "program_path": str(program), "temp_dir": str(work)}
    cpu_pool._write(control / "manifest.json", manifest)
    cpu_pool._write(control / "request.json", request)
    monkeypatch.setattr(sys, "path", list(sys.path))
    for key in ("OPENEVOLVE_CONFIG_PATH", "TT_CPU_POOL_HET_GROUP", "TT_CPU_POOL_STOP_FILE", "TT_CPU_POOL_CLOSURE_LEDGER"):
        monkeypatch.setenv(key, "restored-after-test")
    assert cpu_pool._execute(control, control / "request.json", control / "result.json") == 1
    response = cpu_pool._read(control / "result.json")
    assert response["fatal"]["reason_code"] == "test_fatal"
    assert response["fatal"]["diagnostics"]["stage"] == "score"
    assert response["closure_verified"] is closed
    assert os.environ.get("TT_CPU_POOL_HET_GROUP") == "1"


def pool_config():
    return {"schema_version": 1, "main_slots": 100, "main_cpus": 224, "main_gpus": 8,
            "extra_nodes": 2, "extra_cpus": 126, "extra_slots": 62}


@pytest.mark.parametrize("size,worker,error", [
    ("1", "102", "two-component Slurm allocation"),
    ("2", "101", "distinct CPU component"),
    ("2", "", "distinct CPU component"),
])
def test_manager_rejects_invalid_components_before_creating_pool(tmp_path, monkeypatch, size, worker, error):
    monkeypatch.setenv("SLURM_JOB_ID", "101")
    monkeypatch.setenv("SLURM_HET_SIZE", size)
    monkeypatch.setenv("SLURM_JOB_ID_HET_GROUP_0", "101")
    monkeypatch.setenv("SLURM_JOB_ID_HET_GROUP_1", worker)
    monkeypatch.setenv("TT_CPU_POOL_HET_GROUP", "0")
    monkeypatch.setenv("TT_CPU_POOL_ROOT", str(tmp_path / "pool"))
    backend = {"slurm_bwrap": {"python_executable": sys.executable, "runtime_roots": [str(tmp_path)],
                               "step_cpus": 1, "logical_cpus": 2, "memory_mb": 0}}
    with pytest.raises(ResourceContainmentFatal, match=error):
        cpu_pool.CpuPool(str(tmp_path / "evaluator.py"), backend, pool_config())
    assert not (tmp_path / "pool").exists()


def test_manager_routes_workers_and_closes_existing_protocol(tmp_path, monkeypatch):
    config = pool_config()
    task = tmp_path / "task.yaml"
    task.write_text("{}\n")
    evaluator = tmp_path / "evaluator.py"
    evaluator.write_text("pass\n")
    monkeypatch.setenv("OPENEVOLVE_CONFIG_PATH", str(task))
    monkeypatch.setenv("TT_CPU_POOL_ROOT", str(tmp_path / "pool"))
    monkeypatch.setenv("SLURMD_NODENAME", "main")
    monkeypatch.setenv("SLURM_JOB_ID", "101")
    monkeypatch.setenv("SLURM_JOB_NODELIST", "main")
    monkeypatch.setenv("SLURM_JOB_NUM_NODES", "1")
    monkeypatch.setenv("SLURM_CPUS_PER_TASK", "224")
    monkeypatch.setenv("SLURM_MEM_PER_CPU", "999")
    monkeypatch.setenv("SLURM_GPUS_PER_NODE", "8")
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0,1,2,3,4,5,6,7")
    monkeypatch.setenv("SLURM_CONF", "/site/slurm.conf")
    monkeypatch.setenv("TT_CPU_BACKEND_PYTHON", sys.executable)
    monkeypatch.setenv("TT_CPU_POOL_STOP_FILE", "restored-after-test")
    monkeypatch.delenv("SLURM_OVERLAP", raising=False)
    monkeypatch.setenv("SLURM_HET_SIZE", "2")
    monkeypatch.setenv("SLURM_JOB_ID_HET_GROUP_0", "101")
    monkeypatch.setenv("SLURM_JOB_ID_HET_GROUP_1", "102")
    monkeypatch.setenv("TT_CPU_POOL_HET_GROUP", "0")
    captured = {}

    class WorkerLauncher:
        def __init__(self, command, **kwargs):
            captured.update(command=command, env=kwargs["env"])
            assert kwargs["stdin"] is subprocess.PIPE and kwargs["stdout"] is subprocess.PIPE
            assert kwargs["stderr"] is subprocess.STDOUT
            self.control = Path(command[-1])
            self.returncode = None

        def poll(self):
            return self.returncode

    class ReadyChannel(FakeChannel):
        def __init__(self, launcher, session, on_event, on_failure, **kwargs):
            super().__init__()
            self.launcher, self.on_event = launcher, on_event
            self.session = session

        def start(self):
            manifest = cpu_pool._read(self.launcher.control / "manifest.json")
            for rank in range(2):
                self.on_event({"event": "ready",
                    "session": manifest["session"], "rank": rank, "node": f"extra{rank + 1}",
                    "component_job_id": "102", "quota": config["extra_slots"],
                    "task_config_sha256": manifest["task_config_sha256"],
                })

        def stop(self, record):
            super().stop(record)
            for rank in range(2):
                self.on_event({"event": "stopped", "session": self.session,
                               "rank": rank, "closure_verified": True})
            self.launcher.returncode = 0

    monkeypatch.setattr(cpu_pool.subprocess, "Popen", WorkerLauncher)
    monkeypatch.setattr(cpu_pool, "ManagerControl", ReadyChannel)
    monkeypatch.setattr(cpu_pool, "cancel_cpu_pool_execution", lambda: None)
    backend = {"slurm_bwrap": {"python_executable": sys.executable, "runtime_roots": [str(tmp_path)],
                               "step_cpus": 1, "logical_cpus": 2, "memory_mb": 0}}
    pool = cpu_pool.CpuPool(str(evaluator), backend, config)
    try:
        command, env = captured["command"], captured["env"]
        assert command[command.index("--jobid") + 1] == "101"
        assert "--gres=none" in command and command[command.index("--nodes") + 1] == "2"
        assert "--input=all" in command and pool.manifest["control_protocol"] == "slurm_stdio_v1"
        assert "--het-group=1" in command
        assert len(pool._available) == 224 and pool.nodes == {0: "main", 1: "extra1", 2: "extra2"}
        assert pool.manifest["extra_component_job_id"] == "102"
        assert env["SLURM_CONF"] == "/site/slurm.conf"
        assert env["TT_CPU_BACKEND_PYTHON"] == sys.executable
        assert env["PYTHONPATH"]
    finally:
        pool.close()
    assert pool._closed and pool._channel.closed and not pool._monitor.is_alive()


@pytest.mark.parametrize("leader,component", [("101", "102"), ("999", "102"), ("101", "999")])
def test_worker_entrypoint_checks_identity_and_reports_closure(tmp_path, leader, component):
    control = tmp_path / "control"
    (control / "node-0").mkdir(parents=True)
    task = tmp_path / "task.yaml"
    task.write_text("{}\n")
    evaluator = tmp_path / "evaluate.py"
    evaluator.write_text("pass\n")
    manifest = {"control_protocol": "slurm_stdio_v1", "config": pool_config(),
                "leader_job_id": "101", "extra_component_job_id": "102",
                "session": "test", "cleanup_seconds": 2,
                "task_config": str(task), "task_config_sha256": cpu_pool._digest(task),
                "evaluation_file": str(evaluator), "evaluation_file_sha256": cpu_pool._digest(evaluator)}
    cpu_pool._write(control / "manifest.json", manifest)
    cpu_pool._write(control / "stop.json", {"session": "test"})
    env = {**os.environ, "PYTHONPATH": str(ROOT / "openevolve_adapted"), "SLURM_JOB_ID": leader,
           "SLURM_HET_SIZE": "2", "SLURM_JOB_ID_HET_GROUP_0": leader,
           "SLURM_JOB_ID_HET_GROUP_1": component, "SLURMD_NODENAME": "extra1",
           "SLURM_PROCID": "0", "TT_CPU_POOL_HET_GROUP": "0"}
    if (leader, component) == ("101", "102"):
        process = subprocess.Popen([sys.executable, cpu_pool.__file__, "--worker", str(control)],
                                   env=env, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        events, failures = [], []
        channel = cpu_pool.ManagerControl(process, "test", events.append, failures.append)
        channel.start()
        try:
            deadline = time.monotonic() + 5
            while not any(event["event"] == "ready" for event in events) and time.monotonic() < deadline:
                time.sleep(.01)
            assert next(event for event in events if event["event"] == "ready")["component_job_id"] == "102"
            channel.stop({"reason": "test_done"})
            assert process.wait(timeout=5) == 0, process.stderr.read()
        finally:
            channel.close()
            if process.poll() is None:
                process.kill()
                process.wait(timeout=5)
        assert next(event for event in events if event["event"] == "stopped")["closure_verified"] is True
    else:
        completed = subprocess.run([sys.executable, cpu_pool.__file__, "--worker", str(control)],
                                   env=env, capture_output=True, text=True, timeout=10)
        assert completed.returncode != 0
        assert "CPU worker allocation does not match pool" in completed.stderr
        assert not (control / "node-0/ready.json").exists()


def make_pool(tmp_path, extra_nodes=1, slots=(0, 1)):
    pool = object.__new__(cpu_pool.CpuPool)
    pool._condition = threading.Condition(threading.RLock())
    pool._available = deque(slots)
    pool._waiters = deque()
    pool._active = 0
    pool._pending_results = {}
    pool._heartbeat_stop = threading.Event()
    pool._closing = pool._closed = False
    pool._poison = None
    pool._launcher = None
    pool._channel = FakeChannel()
    pool._worker_ready, pool._worker_stopped, pool._worker_failures = {}, {}, {}
    pool._failure_writer = None
    pool.config = {"extra_nodes": extra_nodes}
    pool.session = "test"
    pool.control = tmp_path / "control"
    pool.control.mkdir()
    pool.stop_path = pool.control / "stop.json"
    pool._local_root = tmp_path / "local"
    pool._local_root.mkdir()
    pool._local_stop = pool._local_root / "stop"
    pool.work_root = str(tmp_path / "work")
    Path(pool.work_root).mkdir()
    pool.manifest = {"session": "test", "work_root": pool.work_root}
    pool.nodes = {0: "main", 1: "extra"}
    pool.result_limit = 1048576
    for rank in range(extra_nodes):
        remote = pool.control / f"node-{rank}"
        (remote / "requests").mkdir(parents=True)
        (remote / "results").mkdir()
    return pool


def start_monitor(pool):
    pool._monitor = threading.Thread(target=pool._monitor_loop)
    pool._monitor.start()


def stop_monitor(pool):
    pool._heartbeat_stop.set()
    pool._monitor.join(timeout=2)
    assert not pool._monitor.is_alive()
    join_diagnostics(pool)


def candidate(pool, name):
    work = Path(pool.work_root) / name
    work.mkdir()
    program = work / "program.py"
    program.write_text("pass\n")
    return str(program), str(work)


def wait_for_request(pool):
    deadline = time.monotonic() + 3
    while time.monotonic() < deadline:
        requests = list((pool.control / "node-0" / "requests").glob("*.json"))
        if requests:
            return requests[0]
        time.sleep(.005)
    pytest.fail("remote request was not published")


def test_dynamic_dispatch_reuses_free_remote_slot_while_main_still_runs(tmp_path):
    pool = make_pool(tmp_path)
    start_monitor(pool)
    remote = pool.control / "node-0"
    local_started, local_release, worker_stop = threading.Event(), threading.Event(), threading.Event()
    remote_ids = []
    errors = []

    def local(program_path, temp_dir=None):
        local_started.set()
        assert local_release.wait(5)
        return result("main")

    def worker():
        try:
            while not worker_stop.is_set():
                for path in (remote / "requests").glob("*.json"):
                    request = cpu_pool._read(path)
                    remote_ids.append(Path(request["temp_dir"]).name)
                    value = result("extra")
                    cpu_pool._write(remote / "results" / path.name,
                                    {"session": "test", "request_id": request["request_id"],
                                     "result_kind": "EvaluationResult", "closure_verified": True,
                                     "result": cpu_pool._encode({"metrics": value.metrics, "artifacts": value.artifacts})})
                    path.unlink()
                worker_stop.wait(.01)
        except BaseException as exc:
            errors.append(exc)

    paths = []
    for name in ("slow", "fast1", "fast2"):
        work = Path(pool.work_root) / name
        work.mkdir()
        program = work / "program.py"
        program.write_text("pass\n")
        paths.append((str(program), str(work)))
    thread = threading.Thread(target=worker)
    thread.start()
    try:
        with concurrent.futures.ThreadPoolExecutor(3) as executor:
            slow = executor.submit(pool.evaluate, local, *paths[0])
            assert local_started.wait(2)
            first = executor.submit(pool.evaluate, local, *paths[1])
            first.result(timeout=3)
            second = executor.submit(pool.evaluate, local, *paths[2])
            second.result(timeout=3)
            assert not slow.done()
            assert remote_ids == ["fast1", "fast2"]
            local_release.set()
            slow.result(timeout=3)
        assert pool._active == 0 and sorted(pool._available) == [0, 1]
        assert not errors
    finally:
        local_release.set()
        worker_stop.set()
        thread.join(timeout=2)
        stop_monitor(pool)


def test_330_waiters_share_six_directory_scans_and_one_health_check(tmp_path, monkeypatch):
    pool = make_pool(tmp_path, extra_nodes=6)
    for index in range(330):
        pool._pending_results[f"request-{index}"] = (index // 55 + 1, threading.Event())
    scans, checks = [], []
    original_scandir, original_exists = os.scandir, Path.exists

    def scan(path):
        scans.append(Path(path))
        return original_scandir(path)

    def exists(path):
        checks.append(path)
        return original_exists(path)

    monkeypatch.setattr(cpu_pool.os, "scandir", scan)
    monkeypatch.setattr(Path, "exists", exists)
    # Temporary publications and responses on the wrong node never wake a
    # caller; only its own atomically published result does.
    (pool.control / "node-0/results/request-0.json.pending").write_text("partial")
    (pool.control / "node-1/results/request-1.json").write_text("wrong node")
    (pool.control / "node-0/results/request-2.json").write_text("complete")
    for _ in range(10):
        pool._poll_liveness()
        pool._notify_ready_results()
    assert len(scans) == 60
    assert not checks  # Pipe lifecycle events replace shared liveness-file stats.
    assert {key for key, (_, ready) in pool._pending_results.items() if ready.is_set()} == {"request-2"}


@pytest.mark.parametrize("failure", ["abort", "worker_stopped", "scan_error", "control_error"])
def test_monitor_failure_wakes_remote_and_slot_waiters(tmp_path, monkeypatch, failure):
    pool = make_pool(tmp_path, slots=(1,))
    monkeypatch.setattr(cpu_pool, "cancel_cpu_pool_execution", lambda: None)
    armed = threading.Event()
    original_scan = os.scandir

    def scan(path):
        if armed.is_set() and failure == "scan_error" and Path(path).name == "results":
            raise OSError("shared results unavailable")
        return original_scan(path)

    monkeypatch.setattr(cpu_pool.os, "scandir", scan)
    start_monitor(pool)
    try:
        with concurrent.futures.ThreadPoolExecutor(2) as executor:
            first = executor.submit(pool.evaluate, None, *candidate(pool, "first"))
            wait_for_request(pool)
            second = executor.submit(pool.evaluate, None, *candidate(pool, "queued"))
            if failure == "abort":
                pool.abort("test_cancel")
            elif failure == "worker_stopped":
                pool._worker_event({"event": "stopped", "rank": 0, "session": pool.session,
                                    "closure_verified": True})
            elif failure == "control_error":
                pool._monitor_failed(ResourceContainmentFatal("cpu_pool_control_eof", "control disconnected"))
            else:
                armed.set()
            for future in (first, second):
                with pytest.raises(ResourceContainmentFatal) as caught:
                    future.result(timeout=4)
                assert caught.value is pool._poison
        assert pool._closing and pool._heartbeat_stop.is_set()
        assert pool._channel.stops[0]["fatal"]["reason_code"] == pool._poison.reason_code
        assert pool._active == 0
        assert not pool._pending_results and not pool._waiters
        join_diagnostics(pool)
        assert cpu_pool._read(pool.stop_path) is not None
        if failure == "worker_stopped":
            assert pool._poison.reason_code == "cpu_pool_worker_lost"
        elif failure == "scan_error":
            assert pool._poison.reason_code == "cpu_pool_liveness"
        elif failure == "control_error":
            assert pool._poison.reason_code == "cpu_pool_control_eof"
    finally:
        pool.abort("test_cleanup")
        stop_monitor(pool)


def test_result_decode_does_not_block_control_failure(tmp_path, monkeypatch):
    pool = make_pool(tmp_path, slots=(1,))
    entered, release = threading.Event(), threading.Event()
    original_read = cpu_pool._read
    monkeypatch.setattr(cpu_pool, "cancel_cpu_pool_execution", lambda: None)

    def read(path, *args, **kwargs):
        if Path(path).parent.name == "results":
            entered.set()
            assert release.wait(4)
        return original_read(path, *args, **kwargs)

    monkeypatch.setattr(cpu_pool, "_read", read)
    start_monitor(pool)
    try:
        with concurrent.futures.ThreadPoolExecutor(1) as executor:
            future = executor.submit(pool.evaluate, None, *candidate(pool, "large-result"))
            request_path = wait_for_request(pool)
            request = original_read(request_path)
            value = result("extra")
            cpu_pool._write(pool.control / "node-0/results" / request_path.name,
                            {"session": pool.session, "request_id": request["request_id"],
                             "result_kind": "EvaluationResult",
                             "result": cpu_pool._encode({"metrics": value.metrics, "artifacts": value.artifacts})})
            assert entered.wait(2)
            try:
                pool._worker_event({"event": "fatal", "rank": 0, "node": "extra",
                                    "fatal": {"reason_code": "original_worker_failure", "message": "original"}})
                assert pool._poison.reason_code == "original_worker_failure"
                assert pool._channel.stops and not future.done()
            finally:
                release.set()
            with pytest.raises(ResourceContainmentFatal) as caught:
                future.result(timeout=2)
            assert caught.value is pool._poison
    finally:
        release.set()
        stop_monitor(pool)


def test_blocked_failure_publication_does_not_delay_stop_or_waiter_wake(tmp_path, monkeypatch):
    pool = make_pool(tmp_path, slots=(1,))
    error = ResourceContainmentFatal("test_original_failure", "original monitor failure")
    entered, release = threading.Event(), threading.Event()
    original_write = cpu_pool._write
    monkeypatch.setattr(cpu_pool, "cancel_cpu_pool_execution", lambda: None)

    def write(path, value, *args, **kwargs):
        if Path(path) == pool.control / "first_failure.json":
            entered.set()
            assert release.wait(4)
        return original_write(path, value, *args, **kwargs)

    monkeypatch.setattr(cpu_pool, "_write", write)
    start_monitor(pool)
    try:
        with concurrent.futures.ThreadPoolExecutor(2) as executor:
            first = executor.submit(pool.evaluate, None, *candidate(pool, "first"))
            wait_for_request(pool)
            queued = executor.submit(pool.evaluate, None, *candidate(pool, "queued"))
            pool._monitor_failed(error)
            assert entered.wait(2)
            assert not (pool.control / "first_failure.json").exists()
            assert pool._channel.stops[0]["fatal"]["reason_code"] == error.reason_code
            for future in (first, queued):
                with pytest.raises(ResourceContainmentFatal) as caught:
                    future.result(timeout=1)
                assert caught.value is error
            assert pool._local_stop.exists()
    finally:
        release.set()
        stop_monitor(pool)
    persisted = cpu_pool._read(pool.control / "first_failure.json")
    assert persisted["fatal"]["reason_code"] == error.reason_code
    assert persisted["fatal"]["message"] == str(error)
