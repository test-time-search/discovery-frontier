"""Small, filesystem-independent control channel over the existing srun pipes.

Callbacks run on the transport thread and must only update memory or signal
events. In particular they must not access the shared filesystem.
"""
from __future__ import annotations

from collections import deque
import json
import os
import select
import threading
import time

from openevolve.modular_utils.resource_containment import ResourceContainmentFatal


_PREFIX = b"TT_CPU_POOL_CONTROL_V1 "
# Slurm 25.05's SLURM_IO_MAX_MSG_LEN is 1024. Even buffered srun output
# splits longer lines, so stay below that packet size when worker streams merge.
_FRAME_LIMIT = 1000
_QUEUE_LIMIT = 131072
_LOG_LIMIT = 16384
_POLL_SECONDS = .05
_MANAGER_EVENTS = frozenset(("heartbeat", "stop"))
_WORKER_EVENTS = frozenset(("ready", "fatal", "stopped"))


def _fatal(reason, message, **diagnostics):
    return ResourceContainmentFatal(reason, message, diagnostics=diagnostics)


def _frame(record):
    def encode(value):
        return _PREFIX + json.dumps(value, ensure_ascii=True, allow_nan=False,
                                    separators=(",", ":")).encode("ascii") + b"\n"

    raw = encode(record)
    if len(raw) > _FRAME_LIMIT and isinstance(record.get("fatal"), dict):
        # Keep the first cause in one Slurm I/O packet, even for a huge traceback
        # or manager request path. Full diagnostics remain in the local record.
        failure = record["fatal"]
        record = {key: record[key] for key in (
            "event", "session", "rank", "node", "request_id", "time", "source",
            "closure_verified", "first_failure_request_id",
        ) if key in record}
        record["fatal"] = {
            "reason_code": failure.get("reason_code", "cpu_pool_control_protocol"),
            "message": str(failure.get("message", ""))[:512],
            "diagnostics": {"control_diagnostics_truncated": True},
        }
        origin_rank = failure.get("diagnostics", {}).get("remote_diagnostics_rank")
        if type(origin_rank) is int and origin_rank >= 0:
            # The manager reconstructs the shared archive path from its own
            # control root. A full path/traceback may not fit one Slurm packet.
            record["fatal"]["diagnostics"]["remote_diagnostics_rank"] = origin_rank
        raw = encode(record)
        while len(raw) > _FRAME_LIMIT and record["fatal"]["message"]:
            message = record["fatal"]["message"]
            record["fatal"]["message"] = message[:len(message) // 2]
            raw = encode(record)
    if len(raw) > _FRAME_LIMIT:
        raise _fatal("cpu_pool_control_protocol", "CPU pool control frame exceeds its limit",
                     bytes=len(raw), limit=_FRAME_LIMIT)
    return raw


class _Channel:
    """One nonblocking duplex thread; bounded framing and outgoing queue."""

    def __init__(self, session, input_fd, output_fd, lease_seconds):
        if not isinstance(session, str) or not session or len(session) > 256:
            raise ValueError("CPU pool control requires a bounded nonempty session")
        if lease_seconds <= 0:
            raise ValueError("CPU pool control lease must be positive")
        self.session = session
        self.input_fd = input_fd
        self.output_fd = output_fd
        self.lease_seconds = lease_seconds
        self._interval = min(1., lease_seconds / 3.)
        self._lock = threading.Lock()
        self._outgoing = deque()
        self._queued_bytes = 0
        self._incoming = bytearray()
        self._discard_line = False
        self._input_closed = False
        self._log = b""
        self._closing = threading.Event()
        self._finished = threading.Event()
        self._close_deadline = None
        self._started = False
        self._original_blocking = {}
        self._thread = threading.Thread(target=self._run, name="cpu-pool-control", daemon=True)

    @property
    def log_tail(self):
        with self._lock:
            return self._log.decode("utf-8", errors="replace")

    def start(self):
        if self._started:
            raise RuntimeError("CPU pool control channel already started")
        self._started = True
        try:
            for fd in (self.input_fd, self.output_fd):
                self._original_blocking[fd] = os.get_blocking(fd)
                os.set_blocking(fd, False)
            self._thread.start()
        except BaseException:
            self._restore_blocking()
            raise

    def close(self, timeout=2):
        self._close_deadline = time.monotonic() + max(0., timeout)
        self._closing.set()
        if self._started and threading.current_thread() is not self._thread:
            self._thread.join(timeout=max(0., timeout) + _POLL_SECONDS * 2)

    def _restore_blocking(self):
        for fd, blocking in self._original_blocking.items():
            try:
                os.set_blocking(fd, blocking)
            except OSError:
                pass

    def _enqueue(self, frame):
        with self._lock:
            if self._closing.is_set() or self._finished.is_set():
                raise _fatal("cpu_pool_control_closed", "CPU pool control channel is closed")
            if self._queued_bytes + len(frame) > _QUEUE_LIMIT:
                raise _fatal("cpu_pool_control_backpressure", "CPU pool control output queue is full",
                             queued_bytes=self._queued_bytes, limit=_QUEUE_LIMIT)
            self._outgoing.append(frame)
            self._queued_bytes += len(frame)

    def _append_log(self, raw):
        with self._lock:
            self._log = (self._log + raw)[-_LOG_LIMIT:]

    def _feed(self, raw):
        self._incoming.extend(raw)
        first_error = None
        while b"\n" in self._incoming:
            line, _, remainder = self._incoming.partition(b"\n")
            self._incoming = bytearray(remainder)
            if self._discard_line:
                self._append_log(line + b"\n")
                self._discard_line = False
                continue
            try:
                if line.startswith(_PREFIX):
                    if len(line) + 1 > _FRAME_LIMIT:
                        raise _fatal("cpu_pool_control_protocol", "Oversized CPU pool control frame")
                    record = json.loads(line[len(_PREFIX):])
                    if not isinstance(record, dict) or record.get("session") != self.session:
                        raise _fatal("cpu_pool_control_session_mismatch", "CPU pool control session mismatch")
                    self._receive(record)
                else:
                    self._ordinary_line(line + b"\n")
            except Exception as exc:
                # A later complete fatal frame in this same read must still be
                # delivered before a parse error or subsequent EOF is reported.
                if first_error is None:
                    first_error = exc
        if len(self._incoming) > _FRAME_LIMIT:
            if self._incoming.startswith(_PREFIX):
                first_error = first_error or _fatal("cpu_pool_control_protocol", "Oversized CPU pool control frame")
            else:
                self._ordinary_line(bytes(self._incoming))
                self._discard_line = True
            self._incoming.clear()
        if first_error is not None:
            raise first_error

    def _read_available(self):
        # Bound a busy srun's output per pass so it cannot starve heartbeats.
        for _ in range(16):
            try:
                raw = os.read(self.input_fd, _FRAME_LIMIT * 2)
            except BlockingIOError:
                return
            if not raw:
                if self._incoming:
                    self._ordinary_line(bytes(self._incoming))
                    self._incoming.clear()
                raise _fatal("cpu_pool_control_eof", "CPU pool control channel disconnected")
            self._feed(raw)

    def _input_failure(self, exc):
        raise exc

    def _write_available(self):
        with self._lock:
            if not self._outgoing:
                return
            try:
                count = os.write(self.output_fd, self._outgoing[0])
            except BlockingIOError:
                return
            self._queued_bytes -= count
            if count == len(self._outgoing[0]):
                self._outgoing.popleft()
            else:
                self._outgoing[0] = self._outgoing[0][count:]

    def _run(self):
        try:
            while True:
                with self._lock:
                    pending = bool(self._outgoing)
                if self._closing.is_set():
                    if not pending or time.monotonic() >= self._close_deadline:
                        return
                else:
                    # Drain queued heartbeats before testing the local lease,
                    # including after a temporary scheduling pause.
                    if not self._input_closed:
                        try:
                            self._read_available()
                        except Exception as exc:
                            self._input_failure(exc)
                    self._tick(time.monotonic())
                with self._lock:
                    writes = [self.output_fd] if self._outgoing else []
                reads = [] if self._input_closed or self._closing.is_set() else [self.input_fd]
                readable, writable, _ = select.select(reads, writes, [], _POLL_SECONDS)
                if readable:
                    try:
                        self._read_available()
                    except Exception as exc:
                        self._input_failure(exc)
                if writable:
                    self._write_available()
        except Exception as exc:
            if not self._closing.is_set():
                self._report_failure(exc)
        finally:
            self._restore_blocking()
            self._finished.set()


class ManagerControl(_Channel):
    """Broadcast leases/stops and receive worker lifecycle events through srun."""

    def __init__(self, proc, session, on_event, on_failure, *, lease_seconds=30):
        super().__init__(session, proc.stdout.fileno(), proc.stdin.fileno(), lease_seconds)
        self._on_event = on_event
        self._on_failure = on_failure
        self._stop_frame = None
        self._next_send = 0.
        self._blocked_since = None

    def stop(self, record):
        value = {**record, "event": "stop", "session": self.session}
        frame = _frame(value)
        with self._lock:
            if self._stop_frame is None:
                self._stop_frame = frame
                # Make the first stop eligible for close()'s bounded flush;
                # later ticks repeat it until all workers acknowledge cleanup.
                if not self._closing.is_set() and not self._finished.is_set():
                    self._outgoing.append(frame)
                    self._queued_bytes += len(frame)
                self._next_send = time.monotonic() + self._interval

    def _tick(self, now):
        with self._lock:
            pending = bool(self._outgoing)
            due = now >= self._next_send
            frame = self._stop_frame
            if due and not pending:
                self._next_send = now + self._interval
        if pending:
            if self._blocked_since is None:
                self._blocked_since = now
            elif now - self._blocked_since > self.lease_seconds:
                raise _fatal("cpu_pool_control_backpressure", "CPU pool control broadcast is blocked",
                             lease_seconds=self.lease_seconds)
        else:
            self._blocked_since = None
            if due:
                self._enqueue(frame or _frame({"event": "heartbeat", "session": self.session}))

    def _receive(self, record):
        if (record.get("event") not in _WORKER_EVENTS
                or type(record.get("rank")) is not int or record["rank"] < 0):
            raise _fatal("cpu_pool_control_protocol", "Invalid CPU worker control event")
        self._on_event(record)

    def _ordinary_line(self, raw):
        self._append_log(raw)

    def _report_failure(self, exc):
        self._on_failure(exc)


class WorkerControl(_Channel):
    """Keep receiving leases/stops while the worker's file operations block."""

    def __init__(self, session, rank, on_stop, *, lease_seconds=30, input_fd=0, output_fd=1):
        super().__init__(session, input_fd, output_fd, lease_seconds)
        if type(rank) is not int or rank < 0:
            raise ValueError("CPU worker control requires a nonnegative rank")
        self.rank = rank
        self._on_stop = on_stop
        self._last_heartbeat = time.monotonic()
        self._stop_delivered = False

    def start(self):
        self._last_heartbeat = time.monotonic()
        super().start()

    def publish(self, record):
        if (record.get("session", self.session) != self.session
                or record.get("rank", self.rank) != self.rank
                or record.get("event") not in _WORKER_EVENTS):
            raise _fatal("cpu_pool_control_protocol", "Invalid CPU worker control publication")
        self._enqueue(_frame({**record, "session": self.session, "rank": self.rank}))

    def _tick(self, now):
        if not self._stop_delivered and now - self._last_heartbeat > self.lease_seconds:
            self._report_failure(_fatal(
                "cpu_pool_heartbeat_expired", "CPU worker control heartbeat lease expired",
                heartbeat_unobserved_seconds=now - self._last_heartbeat,
                lease_seconds=self.lease_seconds, stop_source="control"))

    def _receive(self, record):
        if record.get("event") not in _MANAGER_EVENTS:
            raise _fatal("cpu_pool_control_protocol", "Invalid CPU manager control event")
        if record["event"] == "heartbeat":
            self._last_heartbeat = time.monotonic()
        elif not self._stop_delivered:
            self._stop_delivered = True
            self._on_stop({**record, "source": "control"})

    def _ordinary_line(self, raw):
        raise _fatal("cpu_pool_control_protocol", "Unframed data on CPU worker control input")

    def _input_failure(self, exc):
        # Even after input disconnects, srun's output may still deliver the
        # worker's first failure and verified cleanup acknowledgement.
        self._input_closed = True
        self._report_failure(exc)

    def _report_failure(self, exc):
        if self._stop_delivered:
            return
        self._stop_delivered = True
        self._on_stop({"source": "control", "fatal": {
            "reason_code": getattr(exc, "reason_code", "cpu_pool_control_failed"),
            "message": str(exc), "diagnostics": getattr(exc, "diagnostics", {}),
        }})
