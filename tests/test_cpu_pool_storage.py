import errno
import json
from pathlib import Path
import sys
import threading

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "openevolve_adapted"))
from openevolve.modular_utils import cpu_pool_storage
from openevolve.modular_utils.resource_containment import ResourceContainmentFatal


@pytest.fixture
def clock(monkeypatch):
    state = {"now": 0.0, "sleeps": []}

    def sleep(delay):
        state["sleeps"].append(delay)
        state["now"] += delay

    monkeypatch.setattr(cpu_pool_storage.time, "monotonic", lambda: state["now"])
    monkeypatch.setattr(cpu_pool_storage.time, "sleep", sleep)
    return state


@pytest.mark.parametrize("error_number", [
    errno.EIO, errno.ESTALE, errno.ETIMEDOUT, errno.ECONNRESET,
    errno.ESHUTDOWN, errno.ENOTCONN,
])
def test_transient_errors_retry_and_return_original_value(clock, error_number):
    expected = object()
    calls = []

    def operation():
        calls.append(None)
        if len(calls) < 3:
            raise OSError(error_number, "storage temporarily unavailable")
        return expected

    assert cpu_pool_storage.retry_io(operation) is expected
    assert len(calls) == 3
    assert clock["sleeps"] == [.1, .2]


@pytest.mark.parametrize("error_number", [
    errno.ENOENT, errno.EACCES, errno.EPERM, errno.ENOSPC, errno.EINVAL, errno.EAGAIN,
])
def test_non_transient_oserror_is_not_retried(clock, error_number):
    failure = OSError(error_number, "do not retry")
    calls = []

    def operation():
        calls.append(None)
        raise failure

    with pytest.raises(OSError) as caught:
        cpu_pool_storage.retry_io(operation)
    assert caught.value is failure
    assert len(calls) == 1
    assert clock["sleeps"] == []


@pytest.mark.parametrize("failure", [
    json.JSONDecodeError("invalid protocol", "", 0),
    ResourceContainmentFatal("cpu_pool_protocol", "bad record"),
    ValueError("invalid value"),
])
def test_protocol_errors_are_not_retried(clock, failure):
    def operation():
        raise failure

    with pytest.raises(type(failure)) as caught:
        cpu_pool_storage.retry_io(operation)
    assert caught.value is failure
    assert clock["sleeps"] == []


def test_deadline_preserves_first_error_and_reports_attempts(clock):
    first = OSError(errno.ESTALE, "first storage failure", "/shared/result.json")
    first.diagnostics = {"existing_detail": "preserved"}
    calls = []

    def operation():
        calls.append(clock["now"])
        if len(calls) == 1:
            raise first
        raise OSError(errno.EIO, "still unavailable")

    with pytest.raises(OSError) as caught:
        cpu_pool_storage.retry_io(operation, timeout=2.5)
    assert caught.value is first
    assert first.errno == errno.ESTALE
    assert first.filename == "/shared/result.json"
    assert first.diagnostics == {
        "existing_detail": "preserved", "storage_attempts": len(calls),
        "storage_elapsed_seconds": 2.5, "storage_timeout_seconds": 2.5,
        "storage_last_errno": errno.EIO,
    }
    assert clock["now"] == 2.5
    assert max(clock["sleeps"]) <= 1
    assert all(at < 2.5 for at in calls)


def test_zero_timeout_attempts_once(clock):
    calls = []
    failure = OSError(errno.EIO, "unavailable")

    def operation():
        calls.append(None)
        raise failure

    with pytest.raises(OSError) as caught:
        cpu_pool_storage.retry_io(operation, timeout=0)
    assert caught.value is failure
    assert len(calls) == 1


def test_already_cancelled_does_not_start_operation(clock):
    cancelled = threading.Event()
    cancelled.set()
    calls = []
    with pytest.raises(ResourceContainmentFatal) as caught:
        cpu_pool_storage.retry_io(lambda: calls.append(None), cancelled=cancelled)
    assert caught.value.reason_code == "cpu_pool_stopped"
    assert calls == []


def test_cancellation_interrupts_backoff_and_preserves_cause(clock, monkeypatch):
    cancelled = threading.Event()
    calls = []
    waits = []
    failure = OSError(errno.ESHUTDOWN, "transport shut down")

    def operation():
        calls.append(None)
        raise failure

    def wait(delay):
        waits.append(delay)
        cancelled.set()
        return True

    monkeypatch.setattr(cancelled, "wait", wait)
    with pytest.raises(ResourceContainmentFatal) as caught:
        cpu_pool_storage.retry_io(operation, cancelled=cancelled)
    assert caught.value.reason_code == "cpu_pool_stopped"
    assert caught.value.__cause__ is failure
    assert len(calls) == 1
    assert waits == [.1]
    assert clock["sleeps"] == []


def test_success_is_not_repeated(clock):
    calls = []
    assert cpu_pool_storage.retry_io(lambda: calls.append(None)) is None
    assert len(calls) == 1
    assert clock["sleeps"] == []
