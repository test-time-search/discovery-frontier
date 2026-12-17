"""Read a bounded, immutable view of V2 search-tree evidence.

Discovery binds manifests and identities without loading child/state tables.
``iter_tree_attempts`` validates each selected complete leaf through the public
adapter before yielding it. Activities and failed attempts remain metadata.
"""

from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Iterator, Mapping
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from .common import CanonicalSelectorError
from .evidence import (
    CanonicalObservedAttempt,
    PuctObservedAttempt,
    load_observed_attempt,
    read_evidence_json,
)
from .execution_evidence_adapter import ExecutionEvidenceV2Adapter
from openevolve.evolving_gym.execution_evidence_registry import (
    load_execution_evidence_run_registry,
)


class TreeSourceError(CanonicalSelectorError):
    """The selected input cannot support the requested tree view."""


class TreeSourceChanged(TreeSourceError):
    """The caller may retry discovery once against a new source snapshot."""


@dataclass(frozen=True)
class TreeSource:
    root: Path
    run_id: str
    scope: str
    status: str
    total_rollouts: int
    attempt_paths: tuple[Path, ...]
    source_metadata: dict[str, Any]


_LEAF_NAME = re.compile(r"^rollout_(\d+)_attempt_(.+)$")
_MAX_MANIFEST_BYTES = 8 * 1024 * 1024


def _safe_path(path: Path) -> Path:
    absolute = path.expanduser().absolute()
    for component in (*reversed(absolute.parents), absolute):
        if component.is_symlink():
            raise TreeSourceError(f"search-tree source must not follow symlinks: {component}")
    try:
        return absolute.resolve(strict=True)
    except OSError as exc:
        raise TreeSourceError(f"search-tree source is missing: {absolute}") from exc


def _manifest(path: Path) -> dict[str, Any]:
    _safe_path(path)
    if path.stat().st_size > _MAX_MANIFEST_BYTES:
        raise TreeSourceError(f"source manifest is unexpectedly large: {path}")
    try:
        value = read_evidence_json(path)
    except (OSError, ValueError, CanonicalSelectorError) as exc:
        raise TreeSourceError(f"invalid source manifest: {path}: {exc}") from exc
    if value.get("schema_version") != "execution_evidence_v2":
        raise TreeSourceError(f"search-tree input requires execution_evidence_v2: {path}")
    if value.get("status") not in {"complete", "incomplete", "in_progress"}:
        raise TreeSourceError(f"invalid V2 status: {path}")
    return value


def _digest(path: Path) -> str:
    _safe_path(path)
    if path.stat().st_size > _MAX_MANIFEST_BYTES:
        raise TreeSourceError(f"source metadata is unexpectedly large: {path}")
    return "sha256:" + hashlib.sha256(path.read_bytes()).hexdigest()


def _run_identity(manifest: Mapping[str, Any]) -> tuple[str, int, str]:
    run = manifest.get("run")
    if not isinstance(run, dict):
        raise TreeSourceError("V2 manifest lacks run identity")
    run_id, horizon = run.get("run_id"), run.get("total_rollouts")
    if not isinstance(run_id, str) or not run_id or type(horizon) is not int or horizon <= 0:
        raise TreeSourceError("V2 manifest has invalid run identity or horizon")
    encoded = json.dumps(run, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    return run_id, horizon, "sha256:" + hashlib.sha256(encoded).hexdigest()


def _root_snapshot(root: Path, *, single: bool) -> dict[str, Any]:
    _safe_path(root)
    entries = []
    for item in sorted(root.iterdir()):
        if item.is_symlink():
            raise TreeSourceError(f"search-tree source contains a symlink: {item}")
        kind = "directory" if item.is_dir() else "file"
        entries.append([item.name, kind])
    registry = root / "run_registry.json"
    hashes = {}
    if single:
        hashes["manifest.json"] = _digest(root / "manifest.json")
    elif registry.is_file():
        hashes["run_registry.json"] = _digest(registry)
    else:
        for name, kind in entries:
            manifest = root / name / "manifest.json"
            if kind == "directory" and _LEAF_NAME.fullmatch(name) and manifest.exists():
                hashes[f"{name}/manifest.json"] = _digest(manifest)
    return {"entries": entries, "metadata_hashes": hashes}


def _leaf_snapshot(leaf: Path) -> dict[str, Any]:
    files = []
    for item in sorted(_safe_path(leaf).iterdir()):
        if item.is_symlink():
            raise TreeSourceError(f"search-tree leaf contains a symlink: {item}")
        stat = item.stat()
        files.append([item.name, stat.st_mode, stat.st_ino, stat.st_size, stat.st_mtime_ns])
    return {"manifest_sha256": _digest(leaf / "manifest.json"), "files": files}


def _complete_leaf(leaf: Path, expected: Mapping[str, Any] | None = None) -> dict[str, Any]:
    manifest = _manifest(leaf / "manifest.json")
    digest = _digest(leaf / "manifest.json")
    if manifest["status"] != "complete":
        raise TreeSourceError(f"selected leaf is not complete: {leaf}")
    try:
        adapter = ExecutionEvidenceV2Adapter.from_path(
            leaf, verify_integrity=False, validate_semantics=False,
        )
        attempts = tuple(adapter.iter_attempt_facts())
    except (OSError, ValueError, CanonicalSelectorError) as exc:
        raise TreeSourceError(f"invalid selected V2 leaf: {leaf}: {exc}") from exc
    if len(attempts) != 1:
        raise TreeSourceError(f"selected leaf must contain exactly one attempt: {leaf}")
    attempt = attempts[0]
    run_id, horizon, identity = _run_identity(manifest)
    result = {
        "leaf_path": leaf.name, "rollout_id": attempt.rollout_id,
        "attempt_id": attempt.attempt_id, "attempt_index": attempt.attempt_index,
        "invocation_id": attempt.invocation_id, "status": "complete",
        "manifest_sha256": digest, "run_id": run_id,
        "task_id": manifest["run"].get("task_id"),
        "total_rollouts": horizon, "run_identity_sha256": identity,
    }
    if attempt.rollout_id >= horizon:
        raise TreeSourceError(f"selected attempt lies outside its run horizon: {leaf}")
    if expected is not None:
        for key in result.keys() & expected.keys():
            if result[key] != expected[key]:
                raise TreeSourceError(f"selected leaf {key} disagrees with source registry: {leaf}")
    if _digest(leaf / "manifest.json") != digest:
        raise TreeSourceChanged(f"selected manifest changed during discovery: {leaf}")
    return result


def prepare_tree_source(
    path: str | Path, through_rollout: int | None = None,
    require_complete_run: bool = False,
) -> TreeSource:
    """Choose the longest completed prefix from rollout zero, capped inclusively.

    A direct leaf is explicitly local in scope. A registry chooses the latest
    complete attempt even when its latest attempt is still active or failed.
    No-registry roots require one unambiguous attempt per rollout. Integrity
    and semantic validation of selected tables is deferred to iteration.
    """
    if through_rollout is not None and (type(through_rollout) is not int or through_rollout < 0):
        raise TreeSourceError("through_rollout must be a nonnegative integer")
    root = _safe_path(Path(path))
    if not root.is_dir():
        raise TreeSourceError("search-tree input must be a run, V2 root, or V2 leaf directory")
    if (root / "records" / "execution_evidence_v2").exists():
        root = _safe_path(root / "records" / "execution_evidence_v2")
    single = (root / "manifest.json").exists()
    if not single and root.name != "execution_evidence_v2":
        raise TreeSourceError("search-tree input has no V2 evidence root")
    before = _root_snapshot(root, single=single)
    registry_path = root / "run_registry.json"
    selected: list[dict[str, Any]] = []
    ignored: list[dict[str, Any]] = []
    registry = None
    if single:
        if require_complete_run:
            raise TreeSourceError("a single attempt cannot attest a complete run")
        manifest = _manifest(root / "manifest.json")
        run_id, horizon, identity = _run_identity(manifest)
        task_id = manifest["run"].get("task_id")
        status = manifest["status"]
        row = {"leaf_path": root.name, "status": status, "rollout_id": None,
               "attempt_id": None, "manifest_sha256": _digest(root / "manifest.json"),
               "incomplete_reason": manifest.get("incomplete_reason")}
        if status == "complete":
            row = _complete_leaf(root)
            if through_rollout is not None and row["rollout_id"] > through_rollout:
                raise TreeSourceError("selected leaf lies beyond through_rollout")
            selected.append(row)
        rows, rollouts, scope, source_kind = [row], [], "single_attempt", "single_attempt"
    elif registry_path.exists():
        try:
            registry = load_execution_evidence_run_registry(root)
        except (OSError, ValueError) as exc:
            if _root_snapshot(root, single=False) != before:
                raise TreeSourceChanged("V2 registry changed during discovery") from exc
            raise TreeSourceError(f"invalid V2 run registry: {exc}") from exc
        run_id, horizon, identity, status = (
            registry.run_id, registry.total_rollouts, registry.run_identity_sha256, registry.status,
        )
        task_id = registry.task_id
        rows = [asdict(row) for row in registry.attempts]
        rollouts = [asdict(row) for row in registry.rollouts]
        source_kind = "run_registry"
    else:
        rows, run_keys = [], set()
        for entry in sorted(root.iterdir()):
            match = _LEAF_NAME.fullmatch(entry.name)
            if not entry.is_dir() or match is None:
                ignored.append({"path": entry.name, "reason": "not_a_v2_attempt_leaf"})
                continue
            if not (entry / "manifest.json").exists():
                raise TreeSourceError(f"unregistered attempt lacks a manifest: {entry}")
            manifest = _manifest(entry / "manifest.json")
            run_keys.add(_run_identity(manifest))
            row = {"leaf_path": entry.name, "rollout_id": int(match[1]),
                   "attempt_id": match[2], "status": manifest["status"],
                   "manifest_sha256": _digest(entry / "manifest.json"),
                   "incomplete_reason": manifest.get("incomplete_reason")}
            if row["status"] == "complete":
                row = _complete_leaf(entry, row)
            rows.append(row)
        if len(run_keys) != 1:
            raise TreeSourceError("unregistered V2 root must contain one logical run identity")
        run_id, horizon, identity = next(iter(run_keys))
        task_id = manifest["run"].get("task_id")
        by_rollout = {}
        for row in rows:
            index = row["rollout_id"]
            if index >= horizon or index in by_rollout:
                raise TreeSourceError("unregistered V2 root has duplicate or out-of-range rollout attempts")
            by_rollout[index] = row
        rollouts = [
            {"rollout_id": index, "status": by_rollout.get(index, {}).get("status", "pending"),
             "attempt_ids": [by_rollout[index]["attempt_id"]] if index in by_rollout else [],
             "latest_attempt_id": by_rollout.get(index, {}).get("attempt_id"),
             "chosen_attempt_id": (by_rollout[index]["attempt_id"]
                                   if by_rollout.get(index, {}).get("status") == "complete" else None)}
            for index in range(horizon)
        ]
        status = ("complete" if all(row["status"] == "complete" for row in rollouts)
                  else "incomplete" if any(row["status"] == "incomplete" for row in rollouts)
                  else "in_progress")
        source_kind = "unregistered_v2_root"
    if through_rollout is not None and through_rollout >= horizon:
        raise TreeSourceError("through_rollout lies outside the recorded run horizon")
    if not single:
        if require_complete_run and status != "complete":
            raise TreeSourceError(f"execution-evidence run is not complete: {status}")
        limit = horizon - 1 if through_rollout is None else through_rollout
        by_id = {row["attempt_id"]: row for row in rows}
        for rollout in rollouts:
            if rollout["rollout_id"] > limit or rollout["chosen_attempt_id"] is None:
                break
            chosen = by_id[rollout["chosen_attempt_id"]]
            segment_horizon, segment_identity = (
                registry.segment_at(rollout["rollout_id"]) if registry else (horizon, identity)
            )
            selected.append(_complete_leaf(root / chosen["leaf_path"], {
                **chosen, "run_id": run_id, "total_rollouts": segment_horizon,
                "run_identity_sha256": segment_identity, "task_id": task_id,
            }))
        scope = "complete_run" if status == "complete" and len(selected) == horizon else "completed_prefix"
    selected_ids = {row["attempt_id"] for row in selected}
    for rollout in rollouts:
        rollout["selected"] = rollout["chosen_attempt_id"] in selected_ids
    paths = tuple(root if single else root / row["leaf_path"] for row in selected)
    metadata = {
        "source_kind": source_kind, "run_identity_sha256": identity, "task_id": task_id,
        "validation_scope": "selected_complete_attempts",
        "registry_path": str(registry_path) if source_kind == "run_registry" else None,
        "registry_sha256": before["metadata_hashes"].get("run_registry.json"),
        "through_rollout": through_rollout,
        "selected_rollout_ids": [row["rollout_id"] for row in selected],
        "completed_prefix_end": selected[-1]["rollout_id"] if selected and not single else None,
        "selected_attempts": selected, "attempts": rows, "rollouts": rollouts,
        "missing_rollout_ids": [row["rollout_id"] for row in rollouts if row["chosen_attempt_id"] is None],
        "omitted_attempts": [{**row, "omission_reason": (
            "not_complete" if row["status"] != "complete" else
            "superseded" if any(r["rollout_id"] == row["rollout_id"] and r["chosen_attempt_id"] != row["attempt_id"] for r in rollouts)
            else "outside_selected_prefix"
        )} for row in rows if row["attempt_id"] not in selected_ids],
        "ignored_entries": ignored,
        "selected_manifest_sha256": {str(p): row["manifest_sha256"] for p, row in zip(paths, selected)},
        "_snapshot": {"root": before, "leaves": {str(p): _leaf_snapshot(p) for p in paths}},
    }
    source = TreeSource(root, run_id, scope, status, horizon, paths, metadata)
    assert_source_unchanged(source)
    return source


def assert_source_unchanged(source: TreeSource) -> None:
    """Reject source changes; retry policy belongs to the calling command."""
    expected = source.source_metadata["_snapshot"]
    try:
        actual = {"root": _root_snapshot(source.root, single=source.scope == "single_attempt"),
                  "leaves": {str(p): _leaf_snapshot(p) for p in source.attempt_paths}}
    except (OSError, ValueError, CanonicalSelectorError) as exc:
        raise TreeSourceChanged(f"V2 source changed or disappeared: {source.root}") from exc
    if actual != expected:
        raise TreeSourceChanged(f"V2 source changed during search-tree reading: {source.root}")


def iter_tree_attempts(source: TreeSource) -> Iterator[CanonicalObservedAttempt | PuctObservedAttempt]:
    """Yield one fully verified canonical leaf at a time; never skip corruption."""
    assert_source_unchanged(source)
    for path in source.attempt_paths:
        try:
            attempt = load_observed_attempt(path, run_label="observed")
        except (OSError, ValueError, CanonicalSelectorError) as exc:
            assert_source_unchanged(source)
            raise TreeSourceError(f"invalid selected V2 attempt: {path}: {exc}") from exc
        if attempt.manifest.get("run_id") != source.run_id:
            raise TreeSourceError(f"selected V2 attempt changes run identity: {path}")
        assert_source_unchanged(source)
        yield attempt
        del attempt
    assert_source_unchanged(source)
