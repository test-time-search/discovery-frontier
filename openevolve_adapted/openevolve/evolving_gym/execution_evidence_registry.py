"""Atomic run-level registry for execution-evidence v2 attempt leaves.

The v2 evidence tables intentionally remain bounded, immutable per-attempt
artifacts.  This registry is the small run-level commit record that binds those
leaves to one expected rollout grid.  It stores only relative leaf names, so a
verified run can be relocated without rewriting provenance.
"""

from __future__ import annotations

import contextlib
import dataclasses
import enum
import fcntl
import hashlib
import json
import os
import re
import tempfile
import time
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .execution_evidence import (
    DEFAULT_MAX_RECORD_BYTES,
    EvidenceContractError,
    EvidenceStatus,
    ExecutionEvidenceReader,
    RunEvidence,
    _reject_existing_symlink_components,
)


RUN_REGISTRY_SCHEMA_VERSION = "execution_evidence_run_registry_v1"
RUN_REGISTRY_ARTIFACT_KIND = "execution_evidence_run"
RUN_REGISTRY_FILENAME = "run_registry.json"

_REGISTRY_FIELDS = frozenset(
    {
        "schema_version",
        "artifact_kind",
        "status",
        "run_id",
        "task_id",
        "total_rollouts",
        "run_identity_sha256",
        "started_at_unix_s",
        "completed_at_unix_s",
        "incomplete_reason",
        "attempts",
        "rollouts",
    }
)
_ATTEMPT_FIELDS = frozenset(
    {
        "rollout_id",
        "attempt_index",
        "attempt_id",
        "invocation_id",
        "leaf_path",
        "status",
        "started_at_unix_s",
        "completed_at_unix_s",
        "manifest_sha256",
        "incomplete_reason",
    }
)
_ROLLOUT_FIELDS = frozenset(
    {
        "rollout_id",
        "status",
        "attempt_ids",
        "latest_attempt_id",
        "chosen_attempt_id",
    }
)
_ATTEMPT_FRAGMENT = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._:-]{0,255}$")
_SHA256 = re.compile(r"^sha256:[0-9a-f]{64}$")
_REGISTRY_TEMP = re.compile(r"^\.run_registry\.json\..+\.in_progress$")
_ROLLOUT_STATUSES = frozenset({"pending", "in_progress", "complete", "incomplete"})


@dataclass(frozen=True)
class RegisteredAttempt:
    rollout_id: int
    attempt_index: int
    attempt_id: str
    invocation_id: str
    leaf_path: str
    status: str
    started_at_unix_s: float
    completed_at_unix_s: float | None
    manifest_sha256: str | None
    incomplete_reason: str | None


@dataclass(frozen=True)
class RegisteredRollout:
    rollout_id: int
    status: str
    attempt_ids: tuple[str, ...]
    latest_attempt_id: str | None
    chosen_attempt_id: str | None


@dataclass(frozen=True)
class ExecutionEvidenceRunRegistry:
    root: Path
    status: str
    run_id: str
    task_id: str
    total_rollouts: int
    run_identity_sha256: str
    started_at_unix_s: float
    completed_at_unix_s: float | None
    incomplete_reason: str | None
    attempts: tuple[RegisteredAttempt, ...]
    rollouts: tuple[RegisteredRollout, ...]

    checkpoint_prefixes: tuple[tuple[int, str], ...] = ()

    def segment_at(self, rollout_id: int) -> tuple[int, str]:
        """Return the horizon and identity in force when this rollout was recorded."""
        for horizon, digest in self.checkpoint_prefixes:
            if rollout_id < horizon:
                return horizon, digest
        return self.total_rollouts, self.run_identity_sha256

    def identity_at(self, rollout_id: int) -> str:
        return self.segment_at(rollout_id)[1]

    @property
    def chosen_attempts(self) -> tuple[RegisteredAttempt, ...]:
        attempts = {attempt.attempt_id: attempt for attempt in self.attempts}
        return tuple(
            attempts[rollout.chosen_attempt_id]
            for rollout in self.rollouts
            if rollout.chosen_attempt_id is not None
        )


def _json_value(value: Any) -> Any:
    if dataclasses.is_dataclass(value) and not isinstance(value, type):
        return {
            item.name: _json_value(getattr(value, item.name))
            for item in dataclasses.fields(value)
        }
    if isinstance(value, enum.Enum):
        return value.value
    if isinstance(value, Mapping):
        return {str(key): _json_value(value[key]) for key in sorted(value)}
    if isinstance(value, (tuple, list)):
        return [_json_value(item) for item in value]
    return value


def _canonical_json_bytes(value: Any) -> bytes:
    try:
        return json.dumps(
            _json_value(value),
            ensure_ascii=True,
            allow_nan=False,
            sort_keys=True,
            separators=(",", ":"),
        ).encode("utf-8")
    except (TypeError, ValueError) as exc:
        raise EvidenceContractError(f"run registry value is not canonical JSON: {exc}") from exc


def run_identity_sha256(run: RunEvidence) -> str:
    if not isinstance(run, RunEvidence):
        raise EvidenceContractError("run registry requires RunEvidence")
    return "sha256:" + hashlib.sha256(_canonical_json_bytes(run)).hexdigest()


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    try:
        with path.open("rb") as handle:
            for block in iter(lambda: handle.read(1024 * 1024), b""):
                digest.update(block)
    except OSError as exc:
        raise EvidenceContractError(f"cannot hash registry-bound file {path}: {exc}") from exc
    return "sha256:" + digest.hexdigest()


def _reject_duplicate_keys(pairs: Sequence[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise EvidenceContractError(f"run registry contains duplicate JSON key {key!r}")
        result[key] = value
    return result


def _read_json(path: Path) -> dict[str, Any]:
    if path.is_symlink():
        raise EvidenceContractError(f"run registry must not be a symlink: {path}")
    try:
        if not path.is_file() or path.stat().st_size > DEFAULT_MAX_RECORD_BYTES:
            raise EvidenceContractError(f"run registry is missing or unexpectedly large: {path}")
        value = json.loads(
            path.read_text(encoding="utf-8"),
            object_pairs_hook=_reject_duplicate_keys,
        )
    except EvidenceContractError:
        raise
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise EvidenceContractError(f"cannot read run registry {path}: {exc}") from exc
    if not isinstance(value, dict):
        raise EvidenceContractError("run registry must be a JSON object")
    return value


def _atomic_write_json(path: Path, value: Mapping[str, Any]) -> None:
    payload = _canonical_json_bytes(value) + b"\n"
    descriptor, temporary_name = tempfile.mkstemp(
        prefix=f".{path.name}.",
        suffix=".in_progress",
        dir=str(path.parent),
    )
    temporary = Path(temporary_name)
    try:
        with os.fdopen(descriptor, "wb") as handle:
            handle.write(payload)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
        directory_fd = os.open(path.parent, os.O_RDONLY)
        try:
            os.fsync(directory_fd)
        finally:
            os.close(directory_fd)
    except BaseException:
        try:
            temporary.unlink()
        except OSError:
            pass
        raise


@contextlib.contextmanager
def _locked_root(root: Path) -> Iterator[None]:
    _reject_existing_symlink_components(root)
    if root.is_symlink():
        raise EvidenceContractError(f"execution-evidence run root must not be a symlink: {root}")
    root.parent.mkdir(parents=True, exist_ok=True)
    lock_path = root.parent / f".{root.name}.run_registry.lock"
    descriptor = os.open(lock_path, os.O_CREAT | os.O_RDWR, 0o600)
    try:
        fcntl.flock(descriptor, fcntl.LOCK_EX)
        yield
    finally:
        fcntl.flock(descriptor, fcntl.LOCK_UN)
        os.close(descriptor)


def _nonnegative_int(value: Any, field: str) -> int:
    if type(value) is not int or value < 0:
        raise EvidenceContractError(f"{field} must be a non-negative integer")
    return value


def _positive_int(value: Any, field: str) -> int:
    value = _nonnegative_int(value, field)
    if value == 0:
        raise EvidenceContractError(f"{field} must be positive")
    return value


def _finite_timestamp(value: Any, field: str, *, nullable: bool) -> float | None:
    if value is None and nullable:
        return None
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise EvidenceContractError(f"{field} must be a finite timestamp")
    resolved = float(value)
    if not (resolved == resolved and abs(resolved) != float("inf")):
        raise EvidenceContractError(f"{field} must be a finite timestamp")
    return resolved


def _nonempty(value: Any, field: str) -> str:
    if not isinstance(value, str) or not value or value != value.strip():
        raise EvidenceContractError(f"{field} must be a non-empty trimmed string")
    return value


def _leaf_name(rollout_id: int, attempt_id: str) -> str:
    if _ATTEMPT_FRAGMENT.fullmatch(attempt_id) is None:
        raise EvidenceContractError(f"attempt_id is unsafe for an evidence leaf: {attempt_id!r}")
    return f"rollout_{rollout_id:07d}_attempt_{attempt_id}"


def _attempt_payload(row: RegisteredAttempt) -> dict[str, Any]:
    return {
        "rollout_id": row.rollout_id,
        "attempt_index": row.attempt_index,
        "attempt_id": row.attempt_id,
        "invocation_id": row.invocation_id,
        "leaf_path": row.leaf_path,
        "status": row.status,
        "started_at_unix_s": row.started_at_unix_s,
        "completed_at_unix_s": row.completed_at_unix_s,
        "manifest_sha256": row.manifest_sha256,
        "incomplete_reason": row.incomplete_reason,
    }


def _rollout_payload(row: RegisteredRollout) -> dict[str, Any]:
    return {
        "rollout_id": row.rollout_id,
        "status": row.status,
        "attempt_ids": list(row.attempt_ids),
        "latest_attempt_id": row.latest_attempt_id,
        "chosen_attempt_id": row.chosen_attempt_id,
    }


def _rollouts_from_attempts(
    attempts: Sequence[RegisteredAttempt], total_rollouts: int
) -> tuple[RegisteredRollout, ...]:
    by_rollout: dict[int, list[RegisteredAttempt]] = {
        rollout_id: [] for rollout_id in range(total_rollouts)
    }
    for attempt in attempts:
        if attempt.rollout_id not in by_rollout:
            raise EvidenceContractError("registry attempt rollout_id is outside the run horizon")
        by_rollout[attempt.rollout_id].append(attempt)
    result: list[RegisteredRollout] = []
    for rollout_id in range(total_rollouts):
        rows = sorted(by_rollout[rollout_id], key=lambda item: item.attempt_index)
        if [row.attempt_index for row in rows] != list(range(len(rows))):
            raise EvidenceContractError(
                f"rollout {rollout_id} attempt_index values are not contiguous"
            )
        if not rows:
            result.append(
                RegisteredRollout(rollout_id, "pending", (), None, None)
            )
            continue
        latest = rows[-1]
        chosen = next(
            (row for row in reversed(rows) if row.status == EvidenceStatus.COMPLETE.value),
            None,
        )
        result.append(
            RegisteredRollout(
                rollout_id=rollout_id,
                status=latest.status,
                attempt_ids=tuple(row.attempt_id for row in rows),
                latest_attempt_id=latest.attempt_id,
                chosen_attempt_id=None if chosen is None else chosen.attempt_id,
            )
        )
    return tuple(result)


def _run_status(
    rollouts: Sequence[RegisteredRollout], attempts: Sequence[RegisteredAttempt]
) -> tuple[str, str | None]:
    unbound = [
        row
        for row in attempts
        if row.status == EvidenceStatus.INCOMPLETE.value
        and row.manifest_sha256 is None
    ]
    if unbound:
        return (
            EvidenceStatus.INCOMPLETE.value,
            "; ".join(
                f"rollout {row.rollout_id} attempt {row.attempt_index}: "
                f"{row.incomplete_reason} (no finalized leaf manifest)"
                for row in unbound
            ),
        )
    if (
        rollouts
        and all(row.status == EvidenceStatus.COMPLETE.value for row in rollouts)
        and all(row.status != EvidenceStatus.IN_PROGRESS.value for row in attempts)
    ):
        return EvidenceStatus.COMPLETE.value, None
    incomplete = [row for row in rollouts if row.status == EvidenceStatus.INCOMPLETE.value]
    if incomplete:
        by_id = {attempt.attempt_id: attempt for attempt in attempts}
        reasons = []
        for rollout in incomplete:
            latest = by_id[rollout.latest_attempt_id or ""]
            reasons.append(
                f"rollout {rollout.rollout_id} attempt {latest.attempt_index}: "
                f"{latest.incomplete_reason}"
            )
        return EvidenceStatus.INCOMPLETE.value, "; ".join(reasons)
    return EvidenceStatus.IN_PROGRESS.value, None


def _registry_payload(
    *,
    run: RunEvidence,
    started_at_unix_s: float,
    attempts: Sequence[RegisteredAttempt],
    completed_at_unix_s: float | None,
) -> dict[str, Any]:
    rollouts = _rollouts_from_attempts(attempts, run.total_rollouts)
    status, incomplete_reason = _run_status(rollouts, attempts)
    return {
        "schema_version": RUN_REGISTRY_SCHEMA_VERSION,
        "artifact_kind": RUN_REGISTRY_ARTIFACT_KIND,
        "status": status,
        "run_id": run.run_id,
        "task_id": run.task_id,
        "total_rollouts": run.total_rollouts,
        "run_identity_sha256": run_identity_sha256(run),
        **({"checkpoint_prefixes": run.provenance["checkpoint_prefixes"]}
           if run.provenance.get("checkpoint_prefixes") else {}),
        "started_at_unix_s": started_at_unix_s,
        "completed_at_unix_s": (
            completed_at_unix_s if status == EvidenceStatus.COMPLETE.value else None
        ),
        "incomplete_reason": incomplete_reason,
        "attempts": [_attempt_payload(row) for row in attempts],
        "rollouts": [_rollout_payload(row) for row in rollouts],
    }


def _parse_attempt(raw: Any, index: int) -> RegisteredAttempt:
    if not isinstance(raw, dict) or set(raw) != _ATTEMPT_FIELDS:
        raise EvidenceContractError(f"run registry attempts[{index}] fields mismatch")
    rollout_id = _nonnegative_int(raw["rollout_id"], f"attempts[{index}].rollout_id")
    attempt_index = _nonnegative_int(raw["attempt_index"], f"attempts[{index}].attempt_index")
    attempt_id = _nonempty(raw["attempt_id"], f"attempts[{index}].attempt_id")
    invocation_id = _nonempty(raw["invocation_id"], f"attempts[{index}].invocation_id")
    leaf_path = _nonempty(raw["leaf_path"], f"attempts[{index}].leaf_path")
    if leaf_path != _leaf_name(rollout_id, attempt_id):
        raise EvidenceContractError(f"attempts[{index}].leaf_path is not canonical")
    status = _nonempty(raw["status"], f"attempts[{index}].status")
    if status not in {item.value for item in EvidenceStatus}:
        raise EvidenceContractError(f"attempts[{index}].status is invalid")
    started = _finite_timestamp(raw["started_at_unix_s"], f"attempts[{index}].started_at_unix_s", nullable=False)
    completed = _finite_timestamp(raw["completed_at_unix_s"], f"attempts[{index}].completed_at_unix_s", nullable=True)
    digest = raw["manifest_sha256"]
    if digest is not None and (not isinstance(digest, str) or _SHA256.fullmatch(digest) is None):
        raise EvidenceContractError(f"attempts[{index}].manifest_sha256 is invalid")
    reason = raw["incomplete_reason"]
    if reason is not None:
        reason = _nonempty(reason, f"attempts[{index}].incomplete_reason")
    if status == EvidenceStatus.IN_PROGRESS.value:
        if completed is not None or digest is not None or reason is not None:
            raise EvidenceContractError("in-progress registry attempt publishes final fields")
    elif completed is None:
        raise EvidenceContractError("finalized registry attempt lacks completed_at_unix_s")
    elif completed < float(started):
        raise EvidenceContractError("registry attempt completes before it starts")
    elif status == EvidenceStatus.COMPLETE.value:
        if digest is None or reason is not None:
            raise EvidenceContractError("complete registry attempt has invalid final fields")
    elif reason is None:
        raise EvidenceContractError("incomplete registry attempt lacks incomplete_reason")
    return RegisteredAttempt(
        rollout_id,
        attempt_index,
        attempt_id,
        invocation_id,
        leaf_path,
        status,
        float(started),
        completed,
        digest,
        reason,
    )


def _parse_rollout(raw: Any, index: int) -> RegisteredRollout:
    if not isinstance(raw, dict) or set(raw) != _ROLLOUT_FIELDS:
        raise EvidenceContractError(f"run registry rollouts[{index}] fields mismatch")
    rollout_id = _nonnegative_int(raw["rollout_id"], f"rollouts[{index}].rollout_id")
    status = _nonempty(raw["status"], f"rollouts[{index}].status")
    if status not in _ROLLOUT_STATUSES:
        raise EvidenceContractError(f"rollouts[{index}].status is invalid")
    raw_ids = raw["attempt_ids"]
    if not isinstance(raw_ids, list):
        raise EvidenceContractError(f"rollouts[{index}].attempt_ids must be a list")
    attempt_ids = tuple(_nonempty(item, f"rollouts[{index}].attempt_ids") for item in raw_ids)
    latest = raw["latest_attempt_id"]
    chosen = raw["chosen_attempt_id"]
    if latest is not None:
        latest = _nonempty(latest, f"rollouts[{index}].latest_attempt_id")
    if chosen is not None:
        chosen = _nonempty(chosen, f"rollouts[{index}].chosen_attempt_id")
    return RegisteredRollout(rollout_id, status, attempt_ids, latest, chosen)


def _validate_run_root_entries(
    registry: ExecutionEvidenceRunRegistry,
    *,
    require_complete: bool,
) -> None:
    expected_entries = {
        RUN_REGISTRY_FILENAME,
        *(row.leaf_path for row in registry.attempts),
    }
    actual_by_name = {entry.name: entry for entry in registry.root.iterdir()}
    actual_entries = set(actual_by_name)
    unknown = actual_entries - expected_entries
    allowed_temporary: set[str] = set()
    if registry.status == EvidenceStatus.IN_PROGRESS.value:
        allowed_temporary = {
            name
            for name in unknown
            if _REGISTRY_TEMP.fullmatch(name) is not None
            and actual_by_name[name].is_file()
            and not actual_by_name[name].is_symlink()
        }
    unexpected = unknown - allowed_temporary
    missing = expected_entries - actual_entries
    required_missing = {
        name
        for name in missing
        if name == RUN_REGISTRY_FILENAME
        or next(
            row.manifest_sha256
            for row in registry.attempts
            if row.leaf_path == name
        )
        is not None
    }
    if unexpected or required_missing or (require_complete and missing):
        raise EvidenceContractError(
            "execution-evidence run file set mismatch: "
            f"missing={sorted(missing)!r}, "
            f"unknown={sorted(unexpected)!r}"
        )


def load_execution_evidence_run_registry(
    root: os.PathLike[str] | str,
) -> ExecutionEvidenceRunRegistry:
    raw_root = Path(root).expanduser()
    _reject_existing_symlink_components(raw_root)
    if raw_root.is_symlink():
        raise EvidenceContractError("execution-evidence run root must not be a symlink")
    try:
        resolved_root = raw_root.resolve(strict=True)
    except OSError as exc:
        raise EvidenceContractError(f"execution-evidence run root is missing: {exc}") from exc
    if not resolved_root.is_dir():
        raise EvidenceContractError("execution-evidence run root must be a directory")
    raw = _read_json(resolved_root / RUN_REGISTRY_FILENAME)
    if set(raw) not in (_REGISTRY_FIELDS, _REGISTRY_FIELDS | {"checkpoint_prefixes"}):
        raise EvidenceContractError("run registry top-level fields mismatch")
    if raw["schema_version"] != RUN_REGISTRY_SCHEMA_VERSION:
        raise EvidenceContractError(f"unsupported run registry schema: {raw['schema_version']!r}")
    if raw["artifact_kind"] != RUN_REGISTRY_ARTIFACT_KIND:
        raise EvidenceContractError("run registry artifact_kind mismatch")
    status = _nonempty(raw["status"], "status")
    if status not in {item.value for item in EvidenceStatus}:
        raise EvidenceContractError("run registry status is invalid")
    run_id = _nonempty(raw["run_id"], "run_id")
    task_id = _nonempty(raw["task_id"], "task_id")
    total_rollouts = _positive_int(raw["total_rollouts"], "total_rollouts")
    identity_digest = _nonempty(raw["run_identity_sha256"], "run_identity_sha256")
    if _SHA256.fullmatch(identity_digest) is None:
        raise EvidenceContractError("run_identity_sha256 is invalid")
    started = _finite_timestamp(raw["started_at_unix_s"], "started_at_unix_s", nullable=False)
    completed = _finite_timestamp(raw["completed_at_unix_s"], "completed_at_unix_s", nullable=True)
    reason = raw["incomplete_reason"]
    if reason is not None:
        reason = _nonempty(reason, "incomplete_reason")
    raw_attempts = raw["attempts"]
    raw_rollouts = raw["rollouts"]
    if not isinstance(raw_attempts, list) or not isinstance(raw_rollouts, list):
        raise EvidenceContractError("run registry attempts and rollouts must be lists")
    attempts = tuple(_parse_attempt(row, index) for index, row in enumerate(raw_attempts))
    rollouts = tuple(_parse_rollout(row, index) for index, row in enumerate(raw_rollouts))
    if len({row.attempt_id for row in attempts}) != len(attempts):
        raise EvidenceContractError("run registry contains duplicate attempt_id")
    if len({row.leaf_path for row in attempts}) != len(attempts):
        raise EvidenceContractError("run registry contains duplicate leaf_path")
    if tuple(row.rollout_id for row in rollouts) != tuple(range(total_rollouts)):
        raise EvidenceContractError("run registry does not publish the full rollout grid")
    expected_rollouts = _rollouts_from_attempts(attempts, total_rollouts)
    if rollouts != expected_rollouts:
        raise EvidenceContractError("run registry rollout summaries disagree with attempts")
    expected_status, expected_reason = _run_status(rollouts, attempts)
    if status != expected_status or reason != expected_reason:
        raise EvidenceContractError("run registry status disagrees with rollout summaries")
    if status == EvidenceStatus.COMPLETE.value:
        if completed is None:
            raise EvidenceContractError("complete run registry lacks completed_at_unix_s")
        if completed < float(started):
            raise EvidenceContractError("run registry completes before it starts")
        finalized_times = [
            row.completed_at_unix_s
            for row in attempts
            if row.completed_at_unix_s is not None
        ]
        if finalized_times and completed < max(finalized_times):
            raise EvidenceContractError(
                "run registry completion precedes an attempt completion"
            )
    elif completed is not None:
        raise EvidenceContractError("non-complete run registry publishes completed_at_unix_s")
    prefixes = []
    last = 0
    for item in raw.get("checkpoint_prefixes", []):
        if not isinstance(item, list) or len(item) != 2:
            raise EvidenceContractError("malformed checkpoint prefix")
        horizon, digest = item
        if (type(horizon) is not int or not last < horizon < total_rollouts
                or not isinstance(digest, str) or _SHA256.fullmatch(digest) is None):
            raise EvidenceContractError("invalid checkpoint prefix horizon or identity")
        prefixes.append((horizon, digest))
        last = horizon
    registry = ExecutionEvidenceRunRegistry(
        checkpoint_prefixes=tuple(prefixes),
        root=resolved_root,
        status=status,
        run_id=run_id,
        task_id=task_id,
        total_rollouts=total_rollouts,
        run_identity_sha256=identity_digest,
        started_at_unix_s=float(started),
        completed_at_unix_s=completed,
        incomplete_reason=reason,
        attempts=attempts,
        rollouts=rollouts,
    )
    _validate_run_root_entries(registry, require_complete=False)
    return registry


class ExecutionEvidenceRunRegistryWriter:
    """Serialize lifecycle updates for one V2 run without touching selection."""

    def __init__(self, root: os.PathLike[str] | str, run: RunEvidence) -> None:
        if not isinstance(run, RunEvidence):
            raise EvidenceContractError("run registry writer requires RunEvidence")
        self.root = Path(root)
        self.run = run

    def _initialize_locked(self, started_at_unix_s: float) -> None:
        registry_path = self.root / RUN_REGISTRY_FILENAME
        if registry_path.exists() or registry_path.is_symlink():
            registry = load_execution_evidence_run_registry(self.root)
            if registry.run_identity_sha256 != run_identity_sha256(self.run):
                prefixes = tuple(tuple(p) for p in self.run.provenance.get("checkpoint_prefixes", ()))
                if (registry.status != EvidenceStatus.COMPLETE.value
                        or self.run.run_id != registry.run_id or self.run.task_id != registry.task_id
                        or self.run.total_rollouts <= registry.total_rollouts
                        or prefixes != (*registry.checkpoint_prefixes, (registry.total_rollouts, registry.run_identity_sha256))):
                    raise EvidenceContractError("run registry identity disagrees with the current run")
                _atomic_write_json(registry_path, _registry_payload(
                    run=self.run, started_at_unix_s=registry.started_at_unix_s,
                    attempts=registry.attempts, completed_at_unix_s=None))
            return
        if self.root.exists():
            entries = list(self.root.iterdir())
            if entries:
                raise EvidenceContractError(
                    "execution-evidence root has attempt leaves but no run registry; "
                    "legacy per-leaf evidence is read-only"
                )
        else:
            self.root.mkdir(parents=True)
        payload = _registry_payload(
            run=self.run,
            started_at_unix_s=started_at_unix_s,
            attempts=(),
            completed_at_unix_s=None,
        )
        _atomic_write_json(registry_path, payload)

    def begin_attempt(
        self,
        *,
        rollout_id: int,
        attempt_id: str,
        invocation_id: str,
        started_at_unix_s: float | None = None,
    ) -> RegisteredAttempt:
        rollout_id = _nonnegative_int(rollout_id, "rollout_id")
        if rollout_id >= self.run.total_rollouts:
            raise EvidenceContractError("rollout_id is outside the run horizon")
        attempt_id = _nonempty(attempt_id, "attempt_id")
        invocation_id = _nonempty(invocation_id, "invocation_id")
        started = time.time() if started_at_unix_s is None else float(
            _finite_timestamp(started_at_unix_s, "started_at_unix_s", nullable=False)
        )
        with _locked_root(self.root):
            self._initialize_locked(started)
            registry = load_execution_evidence_run_registry(self.root)
            if any(row.attempt_id == attempt_id for row in registry.attempts):
                raise EvidenceContractError(f"duplicate run attempt_id: {attempt_id!r}")
            prior = [row for row in registry.attempts if row.rollout_id == rollout_id]
            if prior and prior[-1].status == EvidenceStatus.IN_PROGRESS.value:
                raise EvidenceContractError(
                    "cannot retry a rollout while its latest registry attempt is in progress"
                )
            entry = RegisteredAttempt(
                rollout_id=rollout_id,
                attempt_index=len(prior),
                attempt_id=attempt_id,
                invocation_id=invocation_id,
                leaf_path=_leaf_name(rollout_id, attempt_id),
                status=EvidenceStatus.IN_PROGRESS.value,
                started_at_unix_s=started,
                completed_at_unix_s=None,
                manifest_sha256=None,
                incomplete_reason=None,
            )
            payload = _registry_payload(
                run=self.run,
                started_at_unix_s=registry.started_at_unix_s,
                attempts=(*registry.attempts, entry),
                completed_at_unix_s=None,
            )
            _atomic_write_json(self.root / RUN_REGISTRY_FILENAME, payload)
            return entry

    def finalize_attempt(
        self,
        attempt_id: str,
        *,
        status: EvidenceStatus,
        incomplete_reason: str | None = None,
        completed_at_unix_s: float | None = None,
    ) -> ExecutionEvidenceRunRegistry:
        if status not in {EvidenceStatus.COMPLETE, EvidenceStatus.INCOMPLETE}:
            raise EvidenceContractError("registry attempt final status must be complete or incomplete")
        completed = time.time() if completed_at_unix_s is None else float(
            _finite_timestamp(completed_at_unix_s, "completed_at_unix_s", nullable=False)
        )
        if status is EvidenceStatus.INCOMPLETE:
            incomplete_reason = _nonempty(incomplete_reason, "incomplete_reason")
        elif incomplete_reason is not None:
            raise EvidenceContractError("complete attempt cannot have incomplete_reason")
        with _locked_root(self.root):
            registry = load_execution_evidence_run_registry(self.root)
            if registry.run_identity_sha256 != run_identity_sha256(self.run):
                raise EvidenceContractError("run registry identity changed before attempt finalize")
            matches = [row for row in registry.attempts if row.attempt_id == attempt_id]
            if len(matches) != 1:
                raise EvidenceContractError(f"run registry has no unique attempt {attempt_id!r}")
            current = matches[0]
            if current.status != EvidenceStatus.IN_PROGRESS.value:
                raise EvidenceContractError(f"run attempt is already finalized: {attempt_id!r}")
            leaf = self.root / current.leaf_path
            digest: str | None = None
            manifest_path = leaf / "manifest.json"
            if manifest_path.is_file() and not manifest_path.is_symlink():
                digest = _sha256_file(manifest_path)
                try:
                    reader = ExecutionEvidenceReader(
                        leaf,
                        require_complete=status is EvidenceStatus.COMPLETE,
                        verify_integrity=True,
                        validate_semantics=True,
                    )
                except EvidenceContractError:
                    if status is EvidenceStatus.COMPLETE:
                        raise
                    digest = None
                else:
                    if reader.manifest.status is not status:
                        raise EvidenceContractError(
                            "attempt leaf manifest status disagrees with registry final status"
                        )
            elif status is EvidenceStatus.COMPLETE:
                raise EvidenceContractError("complete run attempt lacks an evidence manifest")
            replacement = RegisteredAttempt(
                rollout_id=current.rollout_id,
                attempt_index=current.attempt_index,
                attempt_id=current.attempt_id,
                invocation_id=current.invocation_id,
                leaf_path=current.leaf_path,
                status=status.value,
                started_at_unix_s=current.started_at_unix_s,
                completed_at_unix_s=completed,
                manifest_sha256=digest,
                incomplete_reason=incomplete_reason,
            )
            attempts = tuple(
                replacement if row.attempt_id == attempt_id else row
                for row in registry.attempts
            )
            rollouts = _rollouts_from_attempts(attempts, self.run.total_rollouts)
            run_status, _reason = _run_status(rollouts, attempts)
            payload = _registry_payload(
                run=self.run,
                started_at_unix_s=registry.started_at_unix_s,
                attempts=attempts,
                completed_at_unix_s=(
                    completed if run_status == EvidenceStatus.COMPLETE.value else None
                ),
            )
            _atomic_write_json(self.root / RUN_REGISTRY_FILENAME, payload)
            return load_execution_evidence_run_registry(self.root)


def verify_execution_evidence_run(
    root: os.PathLike[str] | str,
    *,
    require_complete: bool = True,
) -> ExecutionEvidenceRunRegistry:
    """Verify the registry, every bound attempt leaf, and the chosen full grid."""

    registry = load_execution_evidence_run_registry(root)
    if require_complete and registry.status != EvidenceStatus.COMPLETE.value:
        raise EvidenceContractError(
            f"execution-evidence run is not complete: {registry.status}"
        )
    _validate_run_root_entries(registry, require_complete=require_complete)
    for attempt in registry.attempts:
        leaf = registry.root / attempt.leaf_path
        if leaf.is_symlink():
            raise EvidenceContractError(f"registry-bound attempt leaf is a symlink: {leaf}")
        if not leaf.is_dir():
            if require_complete or attempt.manifest_sha256 is not None:
                raise EvidenceContractError(f"registry-bound attempt leaf is missing: {leaf}")
            continue
        try:
            if leaf.resolve(strict=True).parent != registry.root:
                raise EvidenceContractError(
                    f"registry-bound attempt leaf escapes the run root: {leaf}"
                )
        except OSError as exc:
            raise EvidenceContractError(
                f"cannot resolve registry-bound attempt leaf: {leaf}"
            ) from exc
        if attempt.manifest_sha256 is None:
            if require_complete:
                raise EvidenceContractError("complete run has an attempt without a manifest digest")
            continue
        manifest_path = leaf / "manifest.json"
        if _sha256_file(manifest_path) != attempt.manifest_sha256:
            raise EvidenceContractError(f"registry manifest digest mismatch: {attempt.leaf_path}")
        reader = ExecutionEvidenceReader(
            leaf,
            require_complete=attempt.status == EvidenceStatus.COMPLETE.value,
            verify_integrity=True,
            validate_semantics=True,
        )
        if reader.manifest.status.value != attempt.status:
            raise EvidenceContractError("registry attempt status disagrees with leaf manifest")
        horizon, identity = registry.segment_at(attempt.rollout_id)
        run = reader.manifest.run
        if (run.run_id, run.task_id, run.total_rollouts) != (registry.run_id, registry.task_id, horizon):
            raise EvidenceContractError("registry run or segment horizon disagrees with an attempt leaf")
        if run_identity_sha256(run) != identity:
            raise EvidenceContractError("registry run identity disagrees with an attempt leaf")
        rows = list(reader.iter_attempts())
        if len(rows) != 1:
            raise EvidenceContractError("registry-bound leaf must contain exactly one attempt")
        row = rows[0]
        if (
            row.attempt_id != attempt.attempt_id
            or row.rollout_id != attempt.rollout_id
            or row.attempt_index != attempt.attempt_index
            or row.invocation_id != attempt.invocation_id
        ):
            raise EvidenceContractError("registry attempt identity disagrees with the leaf")
    if require_complete and len(registry.chosen_attempts) != registry.total_rollouts:
        raise EvidenceContractError("complete registry does not choose one attempt per rollout")
    return registry


__all__ = [
    "ExecutionEvidenceRunRegistry",
    "ExecutionEvidenceRunRegistryWriter",
    "RUN_REGISTRY_ARTIFACT_KIND",
    "RUN_REGISTRY_FILENAME",
    "RUN_REGISTRY_SCHEMA_VERSION",
    "RegisteredAttempt",
    "RegisteredRollout",
    "load_execution_evidence_run_registry",
    "run_identity_sha256",
    "verify_execution_evidence_run",
]
