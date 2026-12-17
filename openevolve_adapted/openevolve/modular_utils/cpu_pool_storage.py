"""Bounded retries for safe CPU-pool shared-storage operations.

Use only for reads or atomic publication of an already computed record under the
same request ID. Task submission and candidate execution must not be retried.
Cancellation and the deadline cannot interrupt a syscall blocked in the kernel;
they are checked between attempts and cancellation interrupts the backoff.
"""
from __future__ import annotations

import errno
import time

from openevolve.modular_utils.resource_containment import ResourceContainmentFatal


_TRANSIENT_ERRNOS = frozenset({
    errno.EIO, errno.ESTALE, errno.ETIMEDOUT, errno.ECONNRESET,
    errno.ESHUTDOWN, errno.ENOTCONN,
})


def retry_io(operation, *, timeout=120.0, cancelled=None):
    started = time.monotonic()
    deadline = started + max(0.0, timeout)
    attempts = 0
    first_error = None
    last_errno = None
    while True:
        if cancelled is not None and cancelled.is_set():
            raise ResourceContainmentFatal(
                "cpu_pool_stopped", "CPU pool stopped during shared-storage operation",
                diagnostics={"storage_attempts": attempts,
                             "storage_elapsed_seconds": time.monotonic() - started},
            ) from first_error
        if first_error is not None and time.monotonic() >= deadline:
            diagnostics = {
                "storage_attempts": attempts,
                "storage_elapsed_seconds": time.monotonic() - started,
                "storage_timeout_seconds": timeout,
                "storage_last_errno": last_errno,
            }
            first_error.diagnostics = {**getattr(first_error, "diagnostics", {}), **diagnostics}
            if hasattr(first_error, "add_note"):
                first_error.add_note(f"CPU pool shared-storage retry deadline exceeded: {diagnostics}")
            raise first_error
        attempts += 1
        try:
            return operation()
        except OSError as exc:
            if exc.errno not in _TRANSIENT_ERRNOS:
                raise
            if first_error is None:
                first_error = exc
            last_errno = exc.errno
            delay = min(.1 * 2 ** min(attempts - 1, 4), 1.0,
                        max(0.0, deadline - time.monotonic()))
            if cancelled is None:
                time.sleep(delay)
            else:
                cancelled.wait(delay)
