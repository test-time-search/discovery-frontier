"""Recover the accepted evidence/output prefix before importing the TT runtime.

Only the standard library and the stdlib checkpoint metadata helper are needed.
Rollback callers hold the per-run lock and verify the committed model bundle
first. Post-run publishers acquire that same lock for their short write phase.
"""

from __future__ import annotations

import contextlib
import os
import re
import uuid
from pathlib import Path
from typing import Any

from .tt_checkpoint import CheckpointError, _read, atomic_json, exclusive_run, file_digest, json_digest, member_path


EVIDENCE_ROOT = Path("records/execution_evidence_v2")


def _safe_member(root: Path, relative: str) -> Path:
    path = member_path(root, relative)
    component = root
    for part in Path(relative).parts:
        component = component / part
        if component.is_symlink():
            raise CheckpointError(f"resume output is a symlink: {component}")
    return path


def _checkpoint_evidence(root: Path, relative: str, rollout_id: int) -> dict[str, Any]:
    """Check frozen links without importing the evidence dataclass/runtime stack."""
    payload = _read(_safe_member(root, relative))
    if payload.get("schema_version") != "tt_resume_evidence_v1":
        raise CheckpointError("unsupported checkpoint evidence sidecar")
    if type(rollout_id) is not int or rollout_id < 0 or type(payload.get("rollout_id")) is not int or (
        payload["rollout_id"] != rollout_id
    ):
        raise CheckpointError("checkpoint evidence rollout mismatch")
    if type(payload.get("evidence_enabled")) is not bool:
        raise CheckpointError("checkpoint evidence_enabled must be boolean")
    files = payload.get("prefix_files")
    if not isinstance(files, list):
        raise CheckpointError("checkpoint evidence file inventory is missing")
    indexed = {}
    for expected in files:
        if not isinstance(expected, dict) or not isinstance(expected.get("path"), str):
            raise CheckpointError("checkpoint evidence file inventory is malformed")
        path = _safe_member(root, expected["path"])
        if expected["path"] in indexed or not path.is_file() or (
            path.stat().st_size != expected.get("size_bytes")
            or file_digest(path) != expected.get("sha256")
        ):
            raise CheckpointError(f"checkpoint evidence changed: {path}")
        indexed[expected["path"]] = expected
    if payload["evidence_enabled"]:
        registry = payload["run_registry"]
        run = payload["run_evidence"]
        if registry.get("schema_version") != "execution_evidence_run_registry_v1" or (
            registry.get("run_identity_sha256") != "sha256:" + json_digest(run)
        ):
            raise CheckpointError("checkpoint evidence run identity mismatch")
        if registry.get("run_id") != root.name or registry.get("run_id") != run.get("run_id"):
            raise CheckpointError("checkpoint evidence belongs to a different run")
        horizon = registry.get("total_rollouts")
        if type(horizon) is not int or not 0 <= rollout_id < horizon or horizon != run.get("total_rollouts"):
            raise CheckpointError("checkpoint evidence horizon mismatch")
        rows = registry["rollouts"]
        if [row["rollout_id"] for row in rows] != list(range(horizon)):
            raise CheckpointError("checkpoint evidence rollout grid is incomplete")
        attempts = registry["attempts"]
        by_id = {row["attempt_id"]: row for row in attempts}
        if len(by_id) != len(attempts):
            raise CheckpointError("checkpoint evidence repeats an attempt")
        for attempt in attempts:
            attempt_rollout = attempt["rollout_id"]
            if type(attempt_rollout) is not int or not 0 <= attempt_rollout <= rollout_id or (
                attempt["status"] not in {"complete", "incomplete"}
            ):
                raise CheckpointError("checkpoint evidence contains a suffix or active attempt")
            leaf = Path(attempt["leaf_path"])
            if leaf.name != str(leaf) or not re.fullmatch(r"rollout_\d+_attempt_[A-Za-z0-9._:-]+", leaf.name):
                raise CheckpointError("checkpoint evidence contains an unsafe attempt leaf")
            manifest = indexed.get((EVIDENCE_ROOT / leaf / "manifest.json").as_posix())
            if manifest is None or attempt["manifest_sha256"] != "sha256:" + manifest["sha256"]:
                raise CheckpointError("checkpoint evidence attempt lacks a bound manifest")
        for row in rows:
            if row["rollout_id"] <= rollout_id:
                chosen = by_id.get(row["chosen_attempt_id"])
                if row["status"] != "complete" or chosen is None or chosen["status"] != "complete" or (
                    chosen["rollout_id"] != row["rollout_id"]
                ):
                    raise CheckpointError("checkpoint evidence is not a completed prefix")
            elif row["status"] != "pending" or row["chosen_attempt_id"] is not None:
                raise CheckpointError("checkpoint evidence includes a chosen suffix")
    elif files or payload.get("run_registry") is not None:
        raise CheckpointError("disabled checkpoint evidence contains active evidence records")
    return payload


def rollback_resume_outputs(
    run_dir: str, rollout_id: int, invocation_id: str, evidence_sidecar_path: str
) -> None:
    """Quarantine abandoned files, then atomically publish the checkpoint prefix.

    Retries discover remaining suffix entries directly. A crash halfway through
    moves, or a corrupt abandoned registry, does not prevent the next invocation
    from restoring the same verified checkpoint. No files are deleted.
    """
    root = Path(run_dir).resolve(strict=True)
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]{0,127}", invocation_id):
        raise CheckpointError("unsafe resume invocation_id")
    payload = _checkpoint_evidence(root, evidence_sidecar_path, rollout_id)
    abandoned = _safe_member(root, f"resume/abandoned/{invocation_id}")
    # Take over publication rights before the first rollback mutation. If this
    # process dies during the moves, an old post-run must still be invalidated.
    # This marker identifies the writer; it is not proof of completed recovery.
    atomic_json(_safe_member(root, "resume/active_invocation.json"), {
        "invocation_id": invocation_id,
        "checkpoint_rollout_id": rollout_id,
        "evidence_sidecar": evidence_sidecar_path,
    })

    def quarantine(source: Path, *, archive_root: Path = abandoned) -> None:
        source = _safe_member(root, source.relative_to(root).as_posix())
        if not source.exists():
            return
        destination = _safe_member(root, (archive_root.relative_to(root) / source.relative_to(root)).as_posix())
        destination.parent.mkdir(parents=True, exist_ok=True)
        if destination.exists():
            destination = destination.with_name(destination.name + "." + uuid.uuid4().hex)
        os.replace(source, destination)
        for directory in {source.parent, destination.parent}:
            descriptor = os.open(directory, os.O_RDONLY)
            try:
                os.fsync(descriptor)
            finally:
                os.close(descriptor)

    # Withdraw every abandoned publication before moving any referenced file.
    # An interrupted rollback must not leave a selectable checkpoint whose
    # evidence or model files have already been quarantined.
    for candidate in sorted(root.glob("resume/checkpoints/rollout_*")):
        match = re.fullmatch(r"rollout_(\d+)", candidate.name)
        if match and int(match[1]) > rollout_id:
            quarantine(candidate, archive_root=abandoned / "checkpoint_files")

    evidence_root = _safe_member(root, EVIDENCE_ROOT.as_posix())
    if payload["evidence_enabled"]:
        allowed = {row["leaf_path"] for row in payload["run_registry"]["attempts"]}
        registry_path = _safe_member(root, (EVIDENCE_ROOT / "run_registry.json").as_posix())
        if registry_path.is_file():
            try:
                previous = _read(registry_path)
            except CheckpointError:
                previous = None
            if previous != payload["run_registry"]:
                quarantine(registry_path)
        for entry in sorted(evidence_root.iterdir()):
            if entry.name != "run_registry.json" and entry.name not in allowed:
                quarantine(entry)
        atomic_json(registry_path, payload["run_registry"])
    elif evidence_root.exists():
        raise CheckpointError("disabled checkpoint evidence has an unexpected active evidence root")
    best_root = _safe_member(root, "records/best_program")
    if best_root.is_dir():
        for entry in sorted(best_root.iterdir()):
            match = re.fullmatch(r"best_step_(\d+)", entry.name)
            if match and int(match.group(1)) > rollout_id:
                quarantine(entry)
    for relative in ("records/postrun", "records/visualizations"):
        quarantine(root / relative)


def _postrun_invocation(root: Path) -> str | None:
    marker = root / "resume/active_invocation.json"
    if not marker.exists():
        return None
    invocation = _read(marker).get("invocation_id")
    if not isinstance(invocation, str) or not invocation:
        raise CheckpointError("post-run cannot identify the active training invocation")
    return invocation


def capture_postrun_publication(
    output_path: str | Path, payload_path: str | Path | None = None,
) -> tuple[Path, str | None] | None:
    """Capture publication ownership before evaluation, without locking evaluation."""
    output = Path(output_path).resolve()
    if payload_path:
        payload = _read(Path(payload_path))
        root = Path(payload["paths"]["run_dir"]).resolve()
        if not output.is_relative_to(root / "records/postrun"):
            raise CheckpointError("automatic post-run output does not belong to its training run")
        expected = payload["launch_run_id"] if payload.get("resume") is not None else None
    else:
        # Manual standard run outputs need the same isolation; standalone
        # benchmark files outside a run retain their existing behavior.
        directory = next((p for p in output.parents if p.name == "postrun" and p.parent.name == "records"), None)
        if directory is None:
            return None
        root = directory.parent.parent
    with exclusive_run(root):
        current = _postrun_invocation(root)
        if payload_path and current != expected:
            raise CheckpointError("automatic post-run belongs to a superseded training invocation")
        return root, current


def write_postrun_result(
    output_path: str | Path, rendered: str, publication: tuple[Path, str | None] | None,
) -> None:
    """Publish under the training/rollback lock only if ownership is unchanged."""
    with exclusive_run(publication[0]) if publication is not None else contextlib.nullcontext():
        if publication is not None and _postrun_invocation(publication[0]) != publication[1]:
            raise CheckpointError("training invocation changed during post-run; refusing stale result")
        output = Path(output_path)
        output.parent.mkdir(parents=True, exist_ok=True)
        # Keep a previous valid result intact until its replacement is complete.
        # Preserve the caller's rendered JSON rather than reserializing it.
        temporary = output.with_name(f".{output.name}.{uuid.uuid4().hex}.tmp")
        try:
            with temporary.open("x", encoding="utf-8") as handle:
                handle.write(rendered + "\n")
                handle.flush()
                os.fsync(handle.fileno())
            os.replace(temporary, output)
        finally:
            temporary.unlink(missing_ok=True)


__all__ = ["rollback_resume_outputs", "capture_postrun_publication", "write_postrun_result"]
