"""Process-local, evaluator-scoped storage for trusted fixed Pancreas inputs.

Only a successful, closed isolated preparation may be published. The cache is
never recovered from disk and no candidate directory is admitted into it.
"""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
import math
import os
from pathlib import Path
import stat
import tempfile
import threading
import time

from openevolve.modular_utils.resource_containment import ResourceContainmentFatal
from openevolve.modular_utils.trusted_temporary_directory import TrustedTemporaryDirectory


def trusted_io_failure(exc, *, operation):
    """Trusted host filesystem failures must never become candidate penalties."""
    return ResourceContainmentFatal(
        "denoising_trusted_io_failed",
        "Trusted Pancreas filesystem operation failed: " + str(exc),
        diagnostics={**getattr(exc, "diagnostics", {}), "operation": operation, "errno": exc.errno,
                     "filename": str(exc.filename) if exc.filename is not None else None},
    )


def file_identity(path: Path):
    value = path.stat()
    return [value.st_dev, value.st_ino, value.st_size, value.st_mtime_ns, value.st_ctime_ns]


def preparation_identity(settings, cache_path: Path, program: str) -> str:
    """Invalidate on changed input files, runtime selection, or preparation code.

    H5AD stat identities avoid rereading the full dataset for every candidate.
    This cache lives only in one evaluator process; it is never a persistent
    artifact that can survive a dependency installation or another job.
    """
    inputs = [(str(path), file_identity(path)) for path in sorted(cache_path.rglob("*.h5ad")) if path.is_file()]
    if not inputs:
        raise ResourceContainmentFatal(
            "denoising_cache_empty", "Trusted Pancreas source cache contains no H5AD inputs: " + str(cache_path),
        )
    roots = [Path(os.path.expandvars(str(value))).resolve() for value in settings.get("runtime_roots", [])]
    runtime = [(str(path), file_identity(path)) for path in roots if path.exists()]
    python = Path(os.path.expandvars(str(settings.get("python_executable", "")))).resolve()
    if python.is_file():
        runtime.append((str(python), file_identity(python)))
    payload = {
        "schema": 1, "seed": 42, "settings": settings, "runtime": runtime,
        "source_cache": str(cache_path), "inputs": inputs,
        "source": hashlib.sha256(program.encode()).hexdigest(),
        "job": os.environ.get("SLURM_JOB_ID"),
        "component": os.environ.get("SLURM_HET_GROUP_0"),
    }
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()


@dataclass(frozen=True)
class PreparedInputs:
    owner: tempfile.TemporaryDirectory
    key: str
    files: dict
    headers: dict
    telemetry: dict
    runtime_seconds: float
    timings: dict

    @property
    def directory(self) -> Path:
        return Path(self.owner.name)

    def validate(self):
        for name, identity in self.files.items():
            path = self.directory / name
            if path.is_symlink() or not path.is_file() or file_identity(path) != identity:
                raise ResourceContainmentFatal(
                    "denoising_preparation_cache_changed", "Trusted prepared input changed: " + name,
                )


def publish_inputs(owner, key, result, timings, *, max_file_bytes):
    """Freeze only the producer's two regular, nonempty NPY outputs."""
    telemetry = result.resource_telemetry or {}
    phases = telemetry.get("phases", [])
    if not (
        result.success and result.exit_code == 0 and not result.timeout_occurred
        and math.isfinite(result.runtime_seconds) and result.runtime_seconds >= 0
        and telemetry.get("closure_verified") == 1 and len(phases) == 1
        and phases[0].get("name") == "prepare"
        and phases[0].get("exit_code") == 0 and phases[0].get("resource_status") == "completed"
    ):
        raise ResourceContainmentFatal(
            "denoising_preparation_unverified", "Cannot publish an unverified Pancreas preparation",
        )
    # The producer is trusted, but fail closed on missing/truncated output.
    import numpy as np
    headers, files = {}, {}
    for name in ("train.npy", "test.npy"):
        path = Path(owner.name) / name
        fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
        with os.fdopen(fd, "rb") as stream:
            info = os.fstat(stream.fileno())
            if not stat.S_ISREG(info.st_mode) or not 0 < info.st_size <= max_file_bytes:
                raise ValueError("Invalid trusted prepared input file: " + name)
            version = np.lib.format.read_magic(stream)
            reader = {(1, 0): np.lib.format.read_array_header_1_0,
                      (2, 0): np.lib.format.read_array_header_2_0}.get(version)
            if reader is None:
                raise ValueError("Unsupported trusted prepared NPY version")
            shape, order, dtype = reader(stream, max_header_size=10000)
            if len(shape) != 2 or min(shape) <= 0 or dtype.hasobject or dtype.fields or dtype.kind not in "buifc":
                raise ValueError("Invalid trusted prepared input shape/dtype")
            if stream.tell() + shape[0] * shape[1] * dtype.itemsize != info.st_size:
                raise ValueError("Truncated trusted prepared input")
            headers[name] = {"shape": shape, "descr": dtype.str, "fortran_order": order, "itemsize": dtype.itemsize}
        path.chmod(0o400)
        files[name] = file_identity(path)
    if headers["train.npy"]["shape"] != headers["test.npy"]["shape"]:
        raise ValueError("Trusted train/test shapes differ")
    return PreparedInputs(owner, key, files, headers, dict(telemetry), float(result.runtime_seconds), timings)


class _Cache:
    def __init__(self):
        self.condition = threading.Condition()
        self.entries = {}

    def preserve_for_failure(self, failure):
        # Snapshot only references under the condition. Detaching finalizers is
        # in-memory and must also cover older identities when a new lookup fails.
        with self.condition:
            prepared = [value for value in self.entries.values() if isinstance(value, PreparedInputs)]
        for value in prepared:
            value.owner.preserve_for_failure(failure)

    def get(self, key, build, check_cancelled, wait_seconds):
        deadline = time.monotonic() + wait_seconds
        producer = object()
        while True:
            check_cancelled()
            with self.condition:
                value = self.entries.get(key)
                if isinstance(value, ResourceContainmentFatal):
                    raise value
                if isinstance(value, PreparedInputs):
                    break
                if value is None:
                    self.entries[key] = producer
                    break
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise ResourceContainmentFatal(
                        "denoising_preparation_cache_wait_timeout",
                        "Timed out waiting for the trusted Pancreas preparation producer",
                    )
                self.condition.wait(min(0.1, remaining))
        if isinstance(value, PreparedInputs):
            # Filesystem calls must not hold the cache condition: a stalled
            # mount must not prevent other waiters from observing cancellation.
            try:
                value.validate()
                check_cancelled()
            except (OSError, ResourceContainmentFatal) as exc:
                failure = trusted_io_failure(exc, operation="validate_cached_inputs") if isinstance(exc, OSError) else exc
                value.owner.preserve_for_failure(failure)
                with self.condition:
                    self.entries[key] = failure
                    self.condition.notify_all()
                if failure is not exc:
                    raise failure from exc
                raise
            return value, 0.0
        owner = None
        try:
            owner = TrustedTemporaryDirectory(prefix="openevolve_pancreas_inputs_")
            check_cancelled()
            prepared = build(owner)
            check_cancelled()
            evicted = []
            with self.condition:
                self.entries[key] = prepared
                # Old inputs can outlive eviction while an active evaluation
                # holds them; its PreparedInputs owns the temporary directory.
                ready_keys = [name for name, value in self.entries.items() if isinstance(value, PreparedInputs)]
                for old_key in ready_keys[:-2]:
                    evicted.append(self.entries.pop(old_key))
                self.condition.notify_all()
            # An owner's normal finalizer may touch disk. Release evictions
            # outside the condition so waiters can still observe cancellation.
            evicted.clear()
            return prepared, prepared.runtime_seconds
        except BaseException as exc:
            failure = trusted_io_failure(exc, operation="prepare_cached_inputs") if isinstance(exc, OSError) else exc
            if owner is not None:
                owner.preserve_for_failure(failure)
            with self.condition:
                # A scoped evaluator is fail-stop. Keep its originating fatal
                # visible before waking waiters, so none starts a replacement
                # producer while the evaluator is still propagating the error.
                if isinstance(failure, ResourceContainmentFatal):
                    self.entries[key] = failure
                else:
                    self.entries.pop(key, None)
                self.condition.notify_all()
            if failure is not exc:
                raise failure from exc
            raise


_caches_lock = threading.Lock()


def get_prepared_inputs(key, build, *, scope, wait_seconds=3600):
    """Share among threads of one evaluator, release when its scope is released."""
    if scope is None:
        raise ValueError("Prepared inputs require a persistent evaluator scope")
    with _caches_lock:
        cache = getattr(scope, "_pancreas_preparation_cache", None)
        if cache is None:
            cache = scope._pancreas_preparation_cache = _Cache()
        # Scope ownership also lets fatal traceback cycles be collected. A
        # global weak-key map would retain scopes through those tracebacks.
    check_cancelled = scope.raise_if_cancelled
    return cache.get(key, build, check_cancelled, wait_seconds)
