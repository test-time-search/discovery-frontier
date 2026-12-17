"""Control-plane regression tests use real local pipes, without shared storage."""
import json
import os
from pathlib import Path
import subprocess
import sys
import threading
import time
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "openevolve_adapted"))
from openevolve.modular_utils import cpu_pool_control as control
from openevolve.modular_utils.resource_containment import ResourceContainmentFatal


def wait_for(predicate, timeout=2):
    deadline = time.monotonic() + timeout
    while not predicate():
        if time.monotonic() >= deadline:
            raise AssertionError("control transport did not reach the expected state")
        time.sleep(.005)


@pytest.fixture
def pipes():
    to_worker_read, to_worker_write = os.pipe()
    from_worker_read, from_worker_write = os.pipe()
    streams = [os.fdopen(fd, mode, buffering=0) for fd, mode in (
        (to_worker_read, "rb"), (to_worker_write, "wb"),
        (from_worker_read, "rb"), (from_worker_write, "wb"),
    )]
    yield SimpleNamespace(
        worker_in=streams[0], worker_out=streams[3],
        manager=SimpleNamespace(stdin=streams[1], stdout=streams[2]),
    )
    for stream in streams:
        stream.close()


def worker(pipes, stops, lease=.2):
    return control.WorkerControl("session", 0, stops.append, lease_seconds=lease,
                                 input_fd=pipes.worker_in.fileno(), output_fd=pipes.worker_out.fileno())


def fill_pipe(fd):
    os.set_blocking(fd, False)
    while True:
        try:
            os.write(fd, b"x" * 4096)
        except BlockingIOError:
            return


def test_real_subprocess_heartbeat_during_blocked_work_and_stop():
    script = """
import threading, time
from openevolve.modular_utils.cpu_pool_control import WorkerControl
stopping = threading.Event()
records = []
def on_stop(record):
    records.append(record)
    stopping.set()
channel = WorkerControl('session', 2, on_stop, lease_seconds=.3)
channel.start()
channel.publish({'event':'ready', 'phase':'started'})
# Represents the worker's main thread blocked in a shared-storage operation.
time.sleep(.8)
assert not stopping.is_set(), records
channel.publish({'event':'ready', 'phase':'work_finished'})
assert stopping.wait(2)
channel.publish({'event':'fatal', 'fatal':records[0]['fatal']})
channel.publish({'event':'stopped', 'closure_verified':True})
channel.close()
"""
    proc = subprocess.Popen([sys.executable, "-c", script], stdin=subprocess.PIPE,
                            stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                            env={**os.environ, "PYTHONPATH": str(ROOT / "openevolve_adapted")})
    observed = []
    manager = control.ManagerControl(proc, "session", lambda event: observed.append(event),
                                     lambda exc: observed.append(exc), lease_seconds=.3)
    manager.start()
    try:
        wait_for(lambda: any(isinstance(x, dict) and x.get("phase") == "work_finished" for x in observed))
        manager.stop({"fatal": {"reason_code": "test_shutdown", "message": "preserve this", "diagnostics": {}}})
        assert proc.wait(timeout=3) == 0, manager.log_tail
        wait_for(lambda: any(isinstance(x, Exception) for x in observed))
        assert [x["event"] for x in observed if isinstance(x, dict)] == ["ready", "ready", "fatal", "stopped"]
        assert observed[-2]["closure_verified"] is True
        assert observed[-3]["fatal"]["reason_code"] == "test_shutdown"
        assert observed[-1].reason_code == "cpu_pool_control_eof"
        assert all(x["rank"] == 2 for x in observed if isinstance(x, dict))
    finally:
        manager.close()
        if proc.poll() is None:
            proc.kill()
        proc.wait(timeout=3)
        proc.stdin.close()
        proc.stdout.close()


@pytest.mark.parametrize("trigger", ["lease", "eof", "session", "malformed"])
def test_worker_stop_reason_and_output_remains_available(pipes, trigger):
    stops = []
    channel = worker(pipes, stops, .12)
    channel.start()
    try:
        expected = "cpu_pool_heartbeat_expired"
        if trigger == "eof":
            pipes.manager.stdin.close()
            expected = "cpu_pool_control_eof"
        elif trigger == "session":
            pipes.manager.stdin.write(control._frame({"event": "heartbeat", "session": "another"}))
            expected = "cpu_pool_control_session_mismatch"
        elif trigger == "malformed":
            pipes.manager.stdin.write(b"wrong input\n")
            expected = "cpu_pool_control_protocol"
        wait_for(lambda: stops)
        assert stops[0]["fatal"]["reason_code"] == expected
        assert stops[0]["source"] == "control"
        channel.publish({"event": "fatal", "fatal": stops[0]["fatal"]})
        channel.publish({"event": "stopped", "closure_verified": True})
        channel.close()
        os.set_blocking(pipes.manager.stdout.fileno(), False)
        raw = os.read(pipes.manager.stdout.fileno(), control._FRAME_LIMIT)
        frames = [json.loads(line[len(control._PREFIX):]) for line in raw.splitlines()]
        assert [item["event"] for item in frames] == ["fatal", "stopped"]
        assert len(stops) == 1
    finally:
        channel.close()


@pytest.mark.parametrize("bad_prefix", [b"", control._PREFIX + b"{bad-json}\n"])
def test_manager_delivers_buffered_fatal_before_eof_or_parse_error(pipes, bad_prefix):
    observed = []
    manager = control.ManagerControl(pipes.manager, "session", observed.append, observed.append)
    frame = control._frame({"event": "fatal", "session": "session", "rank": 0,
                            "fatal": {"reason_code": "storage_shutdown", "message": "original"}})
    pipes.worker_out.write(bad_prefix + frame)
    pipes.worker_out.close()
    manager.start()
    try:
        wait_for(lambda: len(observed) == 2)
        assert observed[0]["fatal"]["reason_code"] == "storage_shutdown"
        assert isinstance(observed[1], Exception)
    finally:
        manager.close()


def test_manager_handles_fragmented_frames_and_bounded_srun_logs(pipes):
    events, errors = [], []
    manager = control.ManagerControl(pipes.manager, "session", events.append, errors.append)
    manager.start()
    frame = control._frame({"event": "ready", "session": "session", "rank": 0})

    def write_chunks():
        pipes.worker_out.write(b"srun: " + b"x" * (control._LOG_LIMIT * 5) + b"\n")
        for chunk in (frame[:10], frame[10:-1], frame[-1:]):
            pipes.worker_out.write(chunk)
            time.sleep(.02)

    writer = threading.Thread(target=write_chunks)
    writer.start()
    try:
        wait_for(lambda: events)
        writer.join(timeout=2)
        assert not writer.is_alive()
        assert not errors
        assert len(manager.log_tail.encode()) <= control._LOG_LIMIT
        assert manager.log_tail.endswith("\n")
    finally:
        manager.close()


def test_manager_fails_closed_for_wrong_session(pipes):
    errors = []
    manager = control.ManagerControl(pipes.manager, "session", lambda event: None, errors.append)
    pipes.worker_out.write(control._frame({"event": "ready", "session": "wrong", "rank": 0}))
    manager.start()
    try:
        wait_for(lambda: errors)
        assert errors[0].reason_code == "cpu_pool_control_session_mismatch"
    finally:
        manager.close()


def test_manager_backpressure_is_bounded(pipes):
    fill_pipe(pipes.manager.stdin.fileno())
    errors = []
    manager = control.ManagerControl(pipes.manager, "session", lambda event: None, errors.append,
                                     lease_seconds=.12)
    manager.start()
    try:
        wait_for(lambda: errors)
        assert errors[0].reason_code == "cpu_pool_control_backpressure"
    finally:
        manager.close()


def test_worker_queue_and_close_are_bounded_when_output_is_blocked(pipes):
    fill_pipe(pipes.worker_out.fileno())
    channel = worker(pipes, [], lease=30)
    with pytest.raises(ResourceContainmentFatal, match="queue is full"):
        for _ in range(500):
            channel.publish({"event": "ready", "detail": "x" * 500})
    assert channel._queued_bytes <= control._QUEUE_LIMIT
    channel.start()
    before = time.monotonic()
    channel.close(timeout=.08)
    assert time.monotonic() - before < .5
    assert not channel._thread.is_alive()


def test_large_diagnostics_preserve_first_failure_reason():
    record = {"event": "fatal", "session": "session", "rank": 0, "fatal": {
        "reason_code": "storage_shutdown", "message": "original", "diagnostics": {"trace": "x" * 100000},
    }}
    frame = control._frame(record)
    decoded = json.loads(frame[len(control._PREFIX):])
    assert len(frame) <= control._FRAME_LIMIT
    assert decoded["fatal"]["reason_code"] == "storage_shutdown"
    assert decoded["fatal"]["diagnostics"]["control_diagnostics_truncated"]
    assert len(record["fatal"]["diagnostics"]["trace"]) == 100000
    with pytest.raises(ResourceContainmentFatal, match="exceeds"):
        control._frame({"event": "ready", "data": "x" * 100000})


def test_fatal_with_large_request_and_unicode_fits_one_slurm_packet():
    record = {"event": "stop", "session": "a" * 32, "rank": 0, "node": "dgx088",
              "request_id": "b" * 32, "time": time.time(),
              "request": {"program_path": "/scratch/" + "x" * 8000},
              "reason": "x" * 2000,
              "fatal": {"reason_code": "storage_shutdown", "message": "共享盘异常" * 1000,
                        "diagnostics": {"path": "x" * 8000}}}
    raw = control._frame(record)
    assert len(raw) <= 1000 < 1024  # SLURM_IO_MAX_MSG_LEN in Slurm 25.05.
    compact = json.loads(raw[len(control._PREFIX):])
    assert compact["fatal"]["reason_code"] == "storage_shutdown"
    assert compact["fatal"]["message"]
    assert compact["node"] == "dgx088" and compact["request_id"] == "b" * 32
    assert "request" not in compact


def test_normal_manager_close_does_not_report_failure(pipes):
    errors = []
    manager = control.ManagerControl(pipes.manager, "session", lambda event: None, errors.append)
    manager.start()
    manager.close()
    assert not errors


def test_manager_close_flushes_stop_even_when_called_immediately(pipes):
    errors = []
    manager = control.ManagerControl(pipes.manager, "session", lambda event: None, errors.append)
    manager.start()
    manager.stop({"reason": "pool_close"})
    manager.close()
    os.set_blocking(pipes.worker_in.fileno(), False)
    raw = os.read(pipes.worker_in.fileno(), control._FRAME_LIMIT)
    records = [json.loads(line[len(control._PREFIX):]) for line in raw.splitlines()]
    assert any(record["event"] == "stop" and record["reason"] == "pool_close" for record in records)
    assert not errors
