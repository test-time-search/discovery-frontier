"""Typed model profiles for resolved TT launches."""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping

import yaml


MODEL_PROFILE_SCHEMA = "tt_model_profile_v1"
MODEL_ID_RE = re.compile(r"^[a-z0-9][a-z0-9_]*$")


class ModelProfileError(ValueError):
    """A model profile violates the resolved-launch contract."""


@dataclass(frozen=True)
class ModelProfile:
    schema_version: str
    model_id: str
    hub_repo_id: str
    local_artifact_name: str
    model_script_path: str
    renderer_style: str
    support_tier: str

    def semantic_object(self) -> dict[str, str]:
        return {
            "schema_version": self.schema_version,
            "model_id": self.model_id,
            "hub_repo_id": self.hub_repo_id,
            "local_artifact_name": self.local_artifact_name,
            "model_script_path": self.model_script_path,
            "renderer_style": self.renderer_style,
            "support_tier": self.support_tier,
        }


def _require_mapping(value: Any, *, field: str) -> Mapping[str, Any]:
    if not isinstance(value, Mapping):
        raise ModelProfileError(f"{field} must be a mapping")
    return value


def _require_exact_keys(value: Mapping[str, Any], expected: set[str], *, field: str) -> None:
    actual = set(value)
    if actual != expected:
        raise ModelProfileError(
            f"{field} keys mismatch: missing={sorted(expected - actual)}, "
            f"unknown={sorted(actual - expected)}"
        )


def _require_string(value: Any, *, field: str) -> str:
    if not isinstance(value, str) or not value:
        raise ModelProfileError(f"{field} must be a non-empty string")
    return value


def _resolve_profile_path(path: Path, repository_root: Path) -> Path:
    root = repository_root.resolve()
    unresolved = path if path.is_absolute() else root / path
    if unresolved.is_symlink():
        raise ModelProfileError("model profile must not be a symlink")
    resolved = unresolved.resolve()
    try:
        resolved.relative_to(root)
    except ValueError as exc:
        raise ModelProfileError("model profile must be inside the validated repository") from exc
    if not resolved.is_file():
        raise ModelProfileError(f"model profile does not exist: {resolved}")
    return resolved


def load_model_profile(
    path: Path,
    *,
    repository_root: Path,
    expected_model_id: str | None = None,
) -> tuple[Path, ModelProfile]:
    resolved_path = _resolve_profile_path(path, repository_root)
    try:
        raw = yaml.safe_load(resolved_path.read_text(encoding="utf-8"))
    except (OSError, yaml.YAMLError) as exc:
        raise ModelProfileError(f"failed to read model profile: {exc}") from exc
    root = _require_mapping(raw, field="model profile")
    _require_exact_keys(
        root,
        {
            "schema_version",
            "model_id",
            "hub_repo_id",
            "local_artifact_name",
            "model_script_path",
            "renderer_style",
            "support_tier",
        },
        field="model profile",
    )
    schema_version = _require_string(root["schema_version"], field="schema_version")
    if schema_version != MODEL_PROFILE_SCHEMA:
        raise ModelProfileError(f"unsupported model profile schema: {schema_version!r}")
    model_id = _require_string(root["model_id"], field="model_id")
    if not MODEL_ID_RE.fullmatch(model_id):
        raise ModelProfileError("model_id must match [a-z0-9][a-z0-9_]*")
    if expected_model_id is not None and model_id != expected_model_id:
        raise ModelProfileError(
            f"model profile id mismatch: {model_id!r} != {expected_model_id!r}"
        )
    if resolved_path.stem != model_id:
        raise ModelProfileError("model profile filename must equal model_id")

    hub_repo_id = _require_string(root["hub_repo_id"], field="hub_repo_id")
    if hub_repo_id.count("/") != 1:
        raise ModelProfileError("hub_repo_id must have owner/name form")
    local_artifact_name = _require_string(
        root["local_artifact_name"], field="local_artifact_name"
    )
    if Path(local_artifact_name).name != local_artifact_name:
        raise ModelProfileError("local_artifact_name must be a single path component")
    script_value = _require_string(root["model_script_path"], field="model_script_path")
    script_relative = Path(script_value)
    if script_relative.is_absolute() or ".." in script_relative.parts:
        raise ModelProfileError("model_script_path must be a repository-relative path")
    script_unresolved = repository_root.resolve() / script_relative
    if script_unresolved.is_symlink() or not script_unresolved.resolve().is_file():
        raise ModelProfileError("model_script_path must identify a non-symlink file")
    try:
        script_unresolved.resolve().relative_to(repository_root.resolve())
    except ValueError as exc:
        raise ModelProfileError("model_script_path escapes the repository") from exc

    profile = ModelProfile(
        schema_version=schema_version,
        model_id=model_id,
        hub_repo_id=hub_repo_id,
        local_artifact_name=local_artifact_name,
        model_script_path=script_relative.as_posix(),
        renderer_style=_require_string(root["renderer_style"], field="renderer_style"),
        support_tier=_require_string(root["support_tier"], field="support_tier"),
    )
    return resolved_path, profile


def model_profile_hash(profile: ModelProfile) -> str:
    encoded = json.dumps(
        profile.semantic_object(),
        ensure_ascii=True,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def model_contract(path: Path, profile: ModelProfile, *, repository_root: Path) -> dict[str, Any]:
    return {
        "profile_path": str(path.resolve()),
        "profile_relative_path": path.resolve().relative_to(repository_root.resolve()).as_posix(),
        "profile_hash": model_profile_hash(profile),
        "file_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        **profile.semantic_object(),
    }
