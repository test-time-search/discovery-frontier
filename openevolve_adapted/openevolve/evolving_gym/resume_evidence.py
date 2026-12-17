"""Checkpoint the observational ledger and recover the accepted rollout prefix.

The caller serializes rollback with the run lock. Attempt leaves remain immutable;
abandoned output is moved outside active reader roots, never deleted.
"""

from __future__ import annotations

import copy
import hashlib
import os
from pathlib import Path
from typing import Any

from slime.utils.tt_checkpoint_outputs import rollback_resume_outputs

from .execution_evidence import (
    EvidenceContractError,
    RunEvidence,
    _canonical_json_bytes,
    _decode_dataclass,
    _load_json_bytes,
)
from .execution_evidence_registry import (
    _atomic_write_json,
    load_execution_evidence_run_registry,
    run_identity_sha256,
)
from .tt_execution_evidence import _strict_json


SCHEMA_VERSION = "tt_resume_evidence_v1"
EVIDENCE_ROOT = Path("records/execution_evidence_v2")


def _relative_path(root: Path, value: str) -> Path:
    relative = Path(value)
    if relative.is_absolute() or not relative.parts or any(p in {".", ".."} for p in relative.parts):
        raise EvidenceContractError(f"unsafe resume artifact path: {value!r}")
    path = root
    for part in relative.parts:
        path = path / part
        if path.is_symlink():
            raise EvidenceContractError(f"resume artifact is a symlink: {path}")
    if not path.resolve().is_relative_to(root):
        raise EvidenceContractError(f"resume artifact escapes run: {value!r}")
    return path


def _file_identity(root: Path, path: Path) -> dict[str, Any]:
    relative = path.relative_to(root).as_posix()
    path = _relative_path(root, relative)
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return {"path": relative, "size_bytes": path.stat().st_size, "sha256": digest.hexdigest()}


def _read_sidecar(root: Path, relative: str, rollout_id: int) -> dict[str, Any]:
    payload = _load_json_bytes(_relative_path(root, relative).read_bytes())
    if not isinstance(payload, dict) or payload.get("schema_version") != SCHEMA_VERSION:
        raise EvidenceContractError("unsupported resume evidence sidecar")
    if type(rollout_id) is not int or rollout_id < 0 or type(payload.get("rollout_id")) is not int or (
        payload["rollout_id"] != rollout_id
    ):
        raise EvidenceContractError("resume evidence rollout mismatch")
    if type(payload.get("evidence_enabled")) is not bool:
        raise EvidenceContractError("resume evidence_enabled must be boolean")
    for expected in payload["prefix_files"]:
        actual = _file_identity(root, _relative_path(root, expected["path"]))
        if actual != expected:
            raise EvidenceContractError(f"checkpoint evidence changed: {expected['path']}")
    if payload["evidence_enabled"]:
        run = _decode_dataclass(RunEvidence, payload["run_evidence"], "resume.run")
        registry = payload["run_registry"]
        if registry["run_identity_sha256"] != run_identity_sha256(run):
            raise EvidenceContractError("checkpoint evidence run identity mismatch")
        chosen = {row["rollout_id"] for row in registry["rollouts"]
                  if row["status"] == "complete" and row["chosen_attempt_id"]}
        if chosen != set(range(rollout_id + 1)):
            raise EvidenceContractError("checkpoint evidence is not the exact completed prefix")
        if any(row["rollout_id"] > rollout_id or row["status"] == "in_progress"
               for row in registry["attempts"]):
            raise EvidenceContractError("checkpoint evidence contains a suffix or active attempt")
        ledger = payload["state_ledger"]
        indices = payload["insertion_indices"]
        if set(ledger) != set(indices) or any(type(value) is not int for value in indices.values()) or (
            sorted(indices.values()) != list(range(len(indices)))
        ):
            raise EvidenceContractError("checkpoint evidence insertion ledger is not exact")
    return payload


def save_resume_evidence(gym: Any, run_dir: str, rollout_id: int) -> str:
    """Write an immutable sidecar; the caller commits the model bundle later."""
    root = Path(run_dir).resolve(strict=True)
    if type(rollout_id) is not int or rollout_id < 0:
        raise EvidenceContractError("resume rollout must be nonnegative")
    session = getattr(gym, "_tt_execution_evidence_v2", None)
    if getattr(getattr(gym, "_tt_execution", None), "active", False) or (
        session is not None and not session.finalized
    ):
        raise EvidenceContractError("cannot checkpoint evidence during active execution")
    enabled = bool(getattr(gym, "tt_execution_evidence_v2_enabled", False))
    payload: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "rollout_id": rollout_id,
        "evidence_enabled": enabled,
        "run_evidence": None,
        "run_registry": None,
        "state_ledger": {},
        "insertion_indices": {},
        "prefix_files": [],
    }
    if enabled:
        evidence_root = _relative_path(root, EVIDENCE_ROOT.as_posix())
        registry = load_execution_evidence_run_registry(evidence_root)
        if any(attempt.rollout_id > rollout_id or attempt.status == "in_progress"
               for attempt in registry.attempts):
            raise EvidenceContractError("checkpoint evidence contains a suffix or active attempt")
        if [row.rollout_id for row in registry.chosen_attempts] != list(range(rollout_id + 1)):
            raise EvidenceContractError("checkpoint requires every prefix rollout to be complete")
        if any(row.status != "complete" for row in registry.rollouts[:rollout_id + 1]):
            raise EvidenceContractError("checkpoint prefix has an unsuccessful latest attempt")
        raw_registry = _load_json_bytes((evidence_root / "run_registry.json").read_bytes())
        for attempt in registry.attempts:
            leaf = _relative_path(root, (EVIDENCE_ROOT / attempt.leaf_path).as_posix())
            manifest_path = leaf / "manifest.json"
            identity = _file_identity(root, manifest_path)
            if attempt.manifest_sha256 != "sha256:" + identity["sha256"]:
                raise EvidenceContractError("checkpoint prefix has an unbound or changed attempt")
            payload["prefix_files"].append(identity)
            manifest = _load_json_bytes(manifest_path.read_bytes())
            run = _decode_dataclass(RunEvidence, manifest["run"], "resume.run")
            if run_identity_sha256(run) != registry.identity_at(attempt.rollout_id):
                raise EvidenceContractError("checkpoint attempt changes run identity")
            for table in manifest["tables"]:
                identity = _file_identity(root, _relative_path(leaf, table["path"]))
                if identity["sha256"] != table["stored_sha256"].removeprefix("sha256:") or (
                    identity["size_bytes"] != table["stored_bytes"]
                ):
                    raise EvidenceContractError("checkpoint attempt table integrity mismatch")
                payload["prefix_files"].append(identity)
        payload.update(
            run_evidence=manifest["run"],
            run_registry=raw_registry,
            state_ledger=_strict_json(gym._tt_execution_evidence_v2_state_ledger),
            insertion_indices=dict(gym._tt_execution_evidence_v2_insertion_indices),
        )
        ledger = payload["state_ledger"]
        indices = payload["insertion_indices"]
        if set(ledger) != set(indices) or sorted(indices.values()) != list(range(len(indices))):
            raise EvidenceContractError("checkpoint evidence ledger has missing insertion provenance")
    relative = f"rollout/tt_evidence_state_{rollout_id}.json"
    path = _relative_path(root, relative)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        if _canonical_json_bytes(_load_json_bytes(path.read_bytes())) != _canonical_json_bytes(payload):
            raise EvidenceContractError(f"refusing to overwrite checkpoint evidence: {path}")
    else:
        _atomic_write_json(path, payload)
    return relative


def restore_resume_evidence(gym: Any, run_dir: str, rollout_id: int) -> None:
    root = Path(run_dir).resolve(strict=True)
    relative = f"rollout/tt_evidence_state_{rollout_id}.json"
    payload = _read_sidecar(root, relative, rollout_id)
    if payload["evidence_enabled"] != bool(getattr(gym, "tt_execution_evidence_v2_enabled", False)):
        raise EvidenceContractError("resume cannot change the evidence mode")
    if getattr(getattr(gym, "_tt_execution", None), "active", False):
        raise EvidenceContractError("cannot restore evidence during active execution")
    gym._tt_execution_evidence_v2_state_ledger = copy.deepcopy(payload["state_ledger"])
    gym._tt_execution_evidence_v2_insertion_indices = dict(payload["insertion_indices"])
    gym._tt_resume_run_evidence = (
        _decode_dataclass(RunEvidence, payload["run_evidence"], "resume.run")
        if payload["evidence_enabled"] else None
    )
    gym._tt_resume_evidence_provenance = {
        "checkpoint_rollout_id": rollout_id,
        "evidence_sidecar": relative,
        "evidence_sidecar_sha256": _file_identity(root, root / relative)["sha256"],
        "launch_run_id": os.environ.get("TT_LAUNCH_RUN_ID"),
        "resume_sampler_state_loaded": True,
    }


__all__ = ["save_resume_evidence", "restore_resume_evidence", "rollback_resume_outputs"]
