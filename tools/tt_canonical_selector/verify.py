#!/usr/bin/env python3
"""Verify one complete canonical data-artifact or local-figure leaf."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
import sys
import xml.etree.ElementTree as ET
from collections import Counter, defaultdict
from collections.abc import Mapping
from pathlib import Path
from typing import Any


REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from tools.tt_audit_io import read_json  # noqa: E402
from tools.tt_canonical_selector import common as artifact_common  # noqa: E402
from tools.tt_canonical_selector.common import (  # noqa: E402
    ALLOCATION_TRACE_FILE,
    ALL_AUDIT_PAYLOAD_SCHEMAS,
    MANIFEST_FILE,
    ONLINE_AUDIT_SCHEMA_VERSION,
    ONLINE_CORE_PAYLOAD_SCHEMAS,
    ONLINE_ATTEMPT_FACT_SCOPES,
    ONLINE_CHILD_DISPOSITION_SCOPES,
    ONLINE_SOURCE_ATTEMPT_FACT_FIELDS,
    ONLINE_SOURCE_STATE_FACT_FIELDS,
    ONLINE_STATE_LEDGER_SCOPES,
    REPLAY_AUDIT_SCHEMA_VERSION,
    REPLAY_CORE_PAYLOAD_SCHEMAS,
    RUN_FINGERPRINT_FILE,
    RUN_REGISTRY_FILE,
    SELECTION_MEMBERS_FILE,
    SELECTION_PARITY_FILE,
    SELECTION_SETS_FILE,
    SOURCE_CANDIDATE_SNAPSHOTS_FILE,
    SOURCE_ATTEMPT_FACTS_FILE,
    SOURCE_CHILD_ATTEMPTS_FILE,
    SOURCE_PARENT_SELECTIONS_FILE,
    SOURCE_SAMPLER_EVENTS_FILE,
    SOURCE_SELECTION_BATCHES_FILE,
    SOURCE_STATE_FACTS_FILE,
    PUCT_ONLINE_AUDIT_SCHEMA_VERSION,
    PUCT_ONLINE_PAYLOAD_CONTRACT_ID,
    PUCT_ONLINE_V4_PAYLOAD_SCHEMAS,
    PUCT_SOURCE_PARENT_SELECTION_FIELDS,
    CanonicalSelectorError,
    canonical_puct_profile,
    puct_profile_id,
    pure_relative_close,
    verify_complete_artifact,
)
from tools.tt_canonical_selector.replay_contract import (  # noqa: E402
    REPLAY_SOURCE_ARTIFACT_KIND,
    REPLAY_SOURCE_CORE_PAYLOAD_SCHEMAS,
    REPLAY_SOURCE_PAYLOAD_SCHEMAS,
    REPLAY_SOURCE_SCHEMA_VERSION,
)
from tools.tt_canonical_selector.execution_evidence_adapter import (  # noqa: E402
    EXECUTION_EVIDENCE_ARTIFACT_KIND,
    EXECUTION_EVIDENCE_V2_SCHEMA_VERSION,
    ExecutionEvidenceV2Adapter,
)
from tools.tt_canonical_selector.evidence import (  # noqa: E402
    EvidenceAdapterError,
    validate_run_state_evidence,
    validate_run_subject_foreign_keys,
)
from openevolve.evolving_gym.execution_evidence_registry import (  # noqa: E402
    RUN_REGISTRY_ARTIFACT_KIND as EXECUTION_EVIDENCE_RUN_ARTIFACT_KIND,
    RUN_REGISTRY_FILENAME as EXECUTION_EVIDENCE_RUN_REGISTRY_FILE,
    RUN_REGISTRY_SCHEMA_VERSION as EXECUTION_EVIDENCE_RUN_SCHEMA_VERSION,
    verify_execution_evidence_run,
)
PLOT_MANIFEST_FILE = "plot_manifest.json"
EXECUTION_EVIDENCE_MANIFEST_FILE = "manifest.json"
_SAFE_BASENAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]{0,127}")
_SHA256_HEX = re.compile(r"[0-9a-f]{64}")
_ARTIFACT_ID = re.compile(r"sha256:[0-9a-f]{64}")
_PROFILE_ID = _ARTIFACT_ID
_FIGURE_FORMATS = frozenset({"svg", "pdf", "png"})
_FIGURE_MANIFEST_FIELDS = frozenset(
    {
        "artifact_id",
        "artifact_kind",
        "cleanup_owned_files",
        "command",
        "not_available_figures",
        "owned_files",
        "payloads",
        "phase",
        "render_config",
        "render_config_sha256",
        "requested_figures",
        "schema_version",
        "source_bindings",
        "status",
        "tool_version",
    }
)
_PAYLOAD_FIELDS = frozenset(
    {"basename", "byte_count", "record_count", "schema", "sha256"}
)
_ARTIFACT_BINDING_FIELDS = frozenset(
    {
        "artifact_id",
        "artifact_kind",
        "manifest_sha256",
        "profiles",
        "run_id",
        "schema_version",
    }
)
_RAW_BINDING_FIELDS = frozenset(
    {"label", "run_id", "series_sha256", "source_kind", "source_path"}
)
_INPUT_KIND_BY_SCHEMA = {
    PUCT_ONLINE_AUDIT_SCHEMA_VERSION: "canonical_puct_online_audit",
    ONLINE_AUDIT_SCHEMA_VERSION: "canonical_online_audit",
    REPLAY_AUDIT_SCHEMA_VERSION: "canonical_replay_audit",
    REPLAY_SOURCE_SCHEMA_VERSION: REPLAY_SOURCE_ARTIFACT_KIND,
    EXECUTION_EVIDENCE_V2_SCHEMA_VERSION: EXECUTION_EVIDENCE_ARTIFACT_KIND,
}
_RENDER_CONFIG_FIELDS = frozenset(
    {
        "display_order",
        "dpi",
        "formats",
        "height",
        "palette",
        "reference_bands",
        "reference_lines",
        "smoothing_window",
        "tail_inset_end",
        "tail_inset_start",
        "width",
    }
)

_PUCT_BASE_FIELDS = frozenset(
    {
        "dataset_scope",
        "evidence_kind",
        "run_label",
        "run_id",
        "rollout_id",
        "attempt_uuid",
        "selection_batch_id",
        "profile_id",
    }
)
_PUCT_SOURCE_BATCH_FIELDS = _PUCT_BASE_FIELDS | frozenset(
    {
        "call_index",
        "selector_family",
        "selector_schema_version",
        "allocation_type",
        "lineage_policy",
        "allocation_trace_scope",
        "requested_parent_count",
        "actual_selected_parent_count",
        "sampling_count",
        "candidate_source_count",
        "candidate_pool_count",
        "candidate_pool_policy",
        "selection_shortfall_reason",
        "puct_c",
        "total_count_T",
        "scale_scope",
        "scale_value",
        "q_formula_id",
        "prior_formula_id",
        "scale_formula_id",
        "score_formula_id",
        "sort_formula_id",
        "value_span_floor",
        "candidate_source_component_id",
        "quality_component_id",
        "pool_policy_component_id",
        "allocation_component_id",
        "runtime_update_component_id",
        "typed_extensions",
    }
)
_PUCT_SOURCE_CANDIDATE_FIELDS = _PUCT_BASE_FIELDS | frozenset(
    {
        "candidate_snapshot_id",
        "candidate_state_id",
        "candidate_program_id",
        "archive_index",
        "state_value",
        "historical_depth",
        "retained_depth",
        "historical_lineage_path",
        "retained_lineage_path",
        "historical_path_source",
        "retained_path_source",
        "lineage_truncated_by_retention",
        "historical_parent_state_id",
        "retained_parent_state_id",
        "is_initial_state",
        "state_role",
        "origin_child_attempt_id",
        "origin_child_attempt_scope",
        "insertion_ordinal",
        "selection_score",
        "puct_q",
        "q_source",
        "rank_prior",
        "puct_bonus",
        "visit_count_n",
        "puct_m",
        "selection_rank",
        "quality_tie_group_size",
        "selected_slot",
        "state_extensions",
        "typed_extensions",
    }
)
_PUCT_BATCH_EXTENSION_FIELDS = frozenset(
    {
        "snapshot_schema_version",
        "allocation_type",
        "selector_schema_version",
        "selector_method_name",
        "parent_selector",
        "formula_id",
        "resolved_k",
        "actual_selected_parent_count",
        "candidate_source_count",
        "candidate_pool_count",
        "candidate_pool_policy",
        "lineage_policy",
        "selection_shortfall_reason",
        "puct_c",
        "puct_T",
        "puct_scale_scope",
        "puct_scale_value",
        "q_formula_id",
        "prior_formula_id",
        "scale_formula_id",
        "score_formula_id",
        "sort_formula_id",
        "value_span_floor",
        "history_cutoff_policy",
    }
)
_PUCT_CANDIDATE_EXTENSION_FIELDS = frozenset(
    {"puct_q", "q_source", "puct_bonus", "puct_visit_count", "puct_m"}
)
_PUCT_PARENT_EXTENSION_FIELDS = frozenset(
    {
        "prompt_parent_value",
        "prompt_parent_raw_score",
        "prompt_parent_construction_hash",
        "prompt_parent_code_hash",
        "initial_state_refresh_applied",
        "prompt_snapshot_source",
        "quality_semantics",
        "history_cutoff_rollout_id",
    }
)


def _resolved_artifact_root(input_dir: Path) -> Path:
    raw = input_dir.expanduser()
    if raw.is_symlink():
        raise CanonicalSelectorError(f"artifact root may not be a symlink: {raw}")
    root = raw.resolve(strict=True)
    if not root.is_dir():
        raise CanonicalSelectorError(f"artifact root is not a directory: {root}")
    return root


def _authoritative_manifest(root: Path) -> tuple[str, Path]:
    candidates = {
        MANIFEST_FILE: root / MANIFEST_FILE,
        PLOT_MANIFEST_FILE: root / PLOT_MANIFEST_FILE,
        EXECUTION_EVIDENCE_MANIFEST_FILE: root / EXECUTION_EVIDENCE_MANIFEST_FILE,
    }
    run_registry_path = root / EXECUTION_EVIDENCE_RUN_REGISTRY_FILE
    if os.path.lexists(os.fspath(run_registry_path)):
        registry_is_authoritative = root.name == "execution_evidence_v2"
        if not registry_is_authoritative and run_registry_path.is_file():
            try:
                registry_header = read_json(run_registry_path)
            except Exception:
                registry_header = None
            registry_is_authoritative = bool(
                isinstance(registry_header, Mapping)
                and (
                    registry_header.get("schema_version")
                    == EXECUTION_EVIDENCE_RUN_SCHEMA_VERSION
                    or registry_header.get("artifact_kind")
                    == EXECUTION_EVIDENCE_RUN_ARTIFACT_KIND
                )
            )
        if registry_is_authoritative:
            candidates[EXECUTION_EVIDENCE_RUN_REGISTRY_FILE] = run_registry_path
    present = [
        basename
        for basename, path in candidates.items()
        if os.path.lexists(os.fspath(path))
    ]
    if not present:
        raise CanonicalSelectorError(
            "artifact leaf has no authoritative diagnostic, execution-evidence, "
            "or plot manifest"
        )
    if len(present) != 1:
        raise CanonicalSelectorError(
            "artifact leaf has ambiguous authoritative manifests: "
            f"{sorted(present)!r}"
        )
    basename = present[0]
    path = candidates[basename]
    if path.is_symlink() or not path.is_file() or path.resolve().parent != root:
        raise CanonicalSelectorError(f"artifact manifest is missing or unsafe: {path}")
    return basename, path


def _safe_basename(value: Any, *, field: str) -> str:
    if not isinstance(value, str) or not _SAFE_BASENAME.fullmatch(value):
        raise CanonicalSelectorError(f"{field} is not a safe basename")
    if Path(value).name != value or value in {".", ".."}:
        raise CanonicalSelectorError(f"{field} is not a basename")
    return value


def _nonempty_string(value: Any, *, field: str) -> str:
    if not isinstance(value, str) or not value:
        raise CanonicalSelectorError(f"{field} must be a non-empty string")
    return value


def _sorted_unique_strings(value: Any, *, field: str) -> list[str]:
    if not isinstance(value, list) or any(not isinstance(item, str) for item in value):
        raise CanonicalSelectorError(f"{field} must be a list of strings")
    if value != sorted(set(value)):
        raise CanonicalSelectorError(f"{field} must be sorted and unique")
    return value


def _finite_number(value: Any, *, field: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise CanonicalSelectorError(f"{field} must be numeric")
    number = float(value)
    if not math.isfinite(number):
        raise CanonicalSelectorError(f"{field} must be finite")
    return number


def _verify_render_config(raw: Any) -> dict[str, Any]:
    if not isinstance(raw, dict) or set(raw) != set(_RENDER_CONFIG_FIELDS):
        raise CanonicalSelectorError("render_config fields mismatch")
    formats = raw.get("formats")
    if (
        not isinstance(formats, list)
        or not formats
        or any(not isinstance(item, str) for item in formats)
        or len(formats) != len(set(formats))
        or not set(formats) <= _FIGURE_FORMATS
    ):
        raise CanonicalSelectorError(
            "render_config.formats must be unique values drawn from svg,pdf,png"
        )
    for field in ("dpi", "smoothing_window"):
        if type(raw.get(field)) is not int or raw[field] <= 0:
            raise CanonicalSelectorError(
                f"render_config.{field} must be a positive integer"
            )
    for field in ("width", "height"):
        if _finite_number(raw.get(field), field=f"render_config.{field}") <= 0:
            raise CanonicalSelectorError(f"render_config.{field} must be positive")
    palette = raw.get("palette")
    if (
        not isinstance(palette, list)
        or not palette
        or any(not isinstance(item, str) or not item for item in palette)
    ):
        raise CanonicalSelectorError(
            "render_config.palette must be a non-empty list of strings"
        )
    order = raw.get("display_order")
    if not isinstance(order, list) or any(
        not isinstance(item, str) or not item.strip() for item in order
    ):
        raise CanonicalSelectorError(
            "render_config.display_order must be a list of non-empty strings"
        )
    if len(set(order)) != len(order):
        raise CanonicalSelectorError(
            "render_config.display_order entries must be unique"
        )
    start = raw.get("tail_inset_start")
    end = raw.get("tail_inset_end")
    for field, value in (("tail_inset_start", start), ("tail_inset_end", end)):
        if value is not None and (type(value) is not int or value < 0):
            raise CanonicalSelectorError(
                f"render_config.{field} must be null or a non-negative integer"
            )
    if end is not None and start is None:
        raise CanonicalSelectorError(
            "render_config.tail_inset_end requires tail_inset_start"
        )
    if start is not None and end is not None and end < start:
        raise CanonicalSelectorError(
            "render_config.tail_inset_end must be >= tail_inset_start"
        )
    lines = raw.get("reference_lines")
    bands = raw.get("reference_bands")
    if not isinstance(lines, list) or not isinstance(bands, list):
        raise CanonicalSelectorError(
            "render_config reference_lines/reference_bands must be lists"
        )
    for index, line in enumerate(lines):
        if not isinstance(line, dict) or set(line) != {"color", "label", "value"}:
            raise CanonicalSelectorError(
                f"render_config.reference_lines[{index}] fields mismatch"
            )
        for field in ("color", "label"):
            _nonempty_string(
                line.get(field),
                field=f"render_config.reference_lines[{index}].{field}",
            )
        _finite_number(
            line.get("value"),
            field=f"render_config.reference_lines[{index}].value",
        )
    for index, band in enumerate(bands):
        if not isinstance(band, dict) or set(band) != {
            "color",
            "high",
            "label",
            "low",
        }:
            raise CanonicalSelectorError(
                f"render_config.reference_bands[{index}] fields mismatch"
            )
        for field in ("color", "label"):
            _nonempty_string(
                band.get(field),
                field=f"render_config.reference_bands[{index}].{field}",
            )
        low = _finite_number(
            band.get("low"),
            field=f"render_config.reference_bands[{index}].low",
        )
        high = _finite_number(
            band.get("high"),
            field=f"render_config.reference_bands[{index}].high",
        )
        if high < low:
            raise CanonicalSelectorError(
                f"render_config.reference_bands[{index}] is not normalized"
            )
    return raw


def _verify_artifact_binding(raw: Any, *, index: int) -> dict[str, Any]:
    if not isinstance(raw, dict):
        raise CanonicalSelectorError(f"source_bindings[{index}] must be an object")
    allowed = set(_ARTIFACT_BINDING_FIELDS) | {"label"}
    if set(raw) not in (set(_ARTIFACT_BINDING_FIELDS), allowed):
        raise CanonicalSelectorError(
            f"source_bindings[{index}] artifact fields mismatch"
        )
    artifact_id = raw.get("artifact_id")
    digest = raw.get("manifest_sha256")
    schema = raw.get("schema_version")
    kind = raw.get("artifact_kind")
    run_id = raw.get("run_id")
    if not isinstance(artifact_id, str) or not _ARTIFACT_ID.fullmatch(artifact_id):
        raise CanonicalSelectorError(
            f"source_bindings[{index}].artifact_id is invalid"
        )
    if not isinstance(digest, str) or not _SHA256_HEX.fullmatch(digest):
        raise CanonicalSelectorError(
            f"source_bindings[{index}].manifest_sha256 is invalid"
        )
    expected_kind = _INPUT_KIND_BY_SCHEMA.get(schema)
    if expected_kind is None or kind != expected_kind:
        raise CanonicalSelectorError(
            f"source_bindings[{index}] artifact schema/kind mismatch"
        )
    _nonempty_string(run_id, field=f"source_bindings[{index}].run_id")
    profiles = _sorted_unique_strings(
        raw.get("profiles"), field=f"source_bindings[{index}].profiles"
    )
    for profile_index, profile_id in enumerate(profiles):
        if not _PROFILE_ID.fullmatch(profile_id):
            raise CanonicalSelectorError(
                "source_bindings"
                f"[{index}].profiles[{profile_index}] is not a profile ID"
            )
    if "label" in raw:
        _nonempty_string(raw["label"], field=f"source_bindings[{index}].label")
    return raw


def _verify_raw_binding(raw: Any, *, index: int) -> dict[str, Any]:
    if not isinstance(raw, dict) or set(raw) != set(_RAW_BINDING_FIELDS):
        raise CanonicalSelectorError(f"source_bindings[{index}] raw fields mismatch")
    if raw.get("source_kind") != "raw_run":
        raise CanonicalSelectorError(
            f"source_bindings[{index}].source_kind must be 'raw_run'"
        )
    _nonempty_string(raw.get("label"), field=f"source_bindings[{index}].label")
    _nonempty_string(raw.get("run_id"), field=f"source_bindings[{index}].run_id")
    series_digest = raw.get("series_sha256")
    if not isinstance(series_digest, str) or not _SHA256_HEX.fullmatch(series_digest):
        raise CanonicalSelectorError(
            f"source_bindings[{index}].series_sha256 must be a SHA-256 digest"
        )
    source_path = _nonempty_string(
        raw.get("source_path"), field=f"source_bindings[{index}].source_path"
    )
    # This is nongating provenance: verify its canonical absolute shape but do
    # not require the source still to exist after the figure leaf is moved.
    if not Path(source_path).is_absolute() or ".." in Path(source_path).parts:
        raise CanonicalSelectorError(
            f"source_bindings[{index}].source_path must be absolute and normalized"
        )
    return raw


def _binding_kind(binding: Mapping[str, Any]) -> str:
    if binding.get("source_kind") == "raw_run":
        return "raw_run"
    kind = binding.get("artifact_kind")
    return kind if isinstance(kind, str) else ""


def _verify_source_bindings(command: str, raw_bindings: Any) -> list[dict[str, Any]]:
    if not isinstance(raw_bindings, list) or not raw_bindings:
        raise CanonicalSelectorError("source_bindings must be a non-empty list")
    bindings: list[dict[str, Any]] = []
    for index, raw in enumerate(raw_bindings):
        if isinstance(raw, dict) and raw.get("source_kind") == "raw_run":
            bindings.append(_verify_raw_binding(raw, index=index))
        else:
            bindings.append(_verify_artifact_binding(raw, index=index))
    canonical = [artifact_common.canonical_json_bytes(binding) for binding in bindings]
    if len(canonical) != len(set(canonical)):
        raise CanonicalSelectorError("source_bindings contains an exact duplicate")

    kinds = [_binding_kind(binding) for binding in bindings]
    run_ids = [str(binding["run_id"]) for binding in bindings]
    labels = [binding.get("label") for binding in bindings]
    if command == "online-run":
        if len(bindings) != 1 or kinds != ["canonical_online_audit"] or labels != [None]:
            raise CanonicalSelectorError("online-run requires one unlabeled online-audit binding")
    elif command == "replay-run":
        if (
            len(bindings) != 2
            or Counter(kinds)
            != Counter({"canonical_replay_source": 1, "canonical_replay_audit": 1})
            or any(label is not None for label in labels)
            or len(set(run_ids)) != 1
        ):
            raise CanonicalSelectorError(
                "replay-run requires one source and one audit binding for one run"
            )
        source = bindings[kinds.index("canonical_replay_source")]
        audit = bindings[kinds.index("canonical_replay_audit")]
        if source["profiles"] or not audit["profiles"]:
            raise CanonicalSelectorError(
                "replay-run profiles must be declared only on its audit binding"
            )
    elif command == "outcomes":
        if any(label is None for label in labels) or len(set(labels)) != len(labels):
            raise CanonicalSelectorError("outcomes requires unique labels on every binding")
        if not set(kinds) <= {"raw_run", "canonical_replay_source"}:
            raise CanonicalSelectorError(
                "outcomes accepts only raw-run or replay-source bindings"
            )
        if len(set(run_ids)) != len(run_ids):
            raise CanonicalSelectorError("outcomes source run IDs must be unique")
        for binding, kind in zip(bindings, kinds, strict=True):
            if kind == "canonical_replay_source" and binding["profiles"]:
                raise CanonicalSelectorError(
                    "outcomes replay-source bindings may not name evaluated profiles"
                )
    elif command == "online-compare":
        if (
            len(bindings) < 2
            or set(kinds) != {"canonical_online_audit"}
            or any(label is None for label in labels)
            or len(set(labels)) != len(labels)
            or len(set(run_ids)) != len(run_ids)
        ):
            raise CanonicalSelectorError(
                "online-compare requires uniquely labeled bindings for at least two runs"
            )
    elif command == "replay-compare":
        if len(bindings) < 4 or len(bindings) % 2 or any(label is None for label in labels):
            raise CanonicalSelectorError(
                "replay-compare requires source/audit binding pairs for at least two runs"
            )
        by_label: dict[str, list[dict[str, Any]]] = {}
        for binding in bindings:
            by_label.setdefault(str(binding["label"]), []).append(binding)
        if len(by_label) < 2:
            raise CanonicalSelectorError("replay-compare requires at least two labels")
        compared_runs: list[str] = []
        for label, pair in by_label.items():
            pair_kinds = [_binding_kind(binding) for binding in pair]
            if Counter(pair_kinds) != Counter(
                {"canonical_replay_source": 1, "canonical_replay_audit": 1}
            ) or len({str(binding["run_id"]) for binding in pair}) != 1:
                raise CanonicalSelectorError(
                    f"replay-compare label {label!r} lacks one matched source/audit pair"
                )
            source = pair[pair_kinds.index("canonical_replay_source")]
            audit = pair[pair_kinds.index("canonical_replay_audit")]
            if source["profiles"] or len(audit["profiles"]) != 1:
                raise CanonicalSelectorError(
                    f"replay-compare label {label!r} must name one audit profile"
                )
            compared_runs.append(str(pair[0]["run_id"]))
        if len(set(compared_runs)) != len(compared_runs):
            raise CanonicalSelectorError("replay-compare run IDs must be distinct")
    else:  # The command is checked before this helper; keep this fail-closed.
        raise CanonicalSelectorError(f"unsupported plot command: {command!r}")
    return bindings


def _verify_figure_content(path: Path, *, format_name: str) -> None:
    if format_name == "svg":
        try:
            root = ET.parse(path).getroot()
        except (ET.ParseError, OSError) as exc:
            raise CanonicalSelectorError(f"invalid SVG figure payload: {path.name}") from exc
        if root.tag.rsplit("}", 1)[-1].lower() != "svg":
            raise CanonicalSelectorError(f"invalid SVG root element: {path.name}")
    elif format_name == "pdf":
        if not path.read_bytes().startswith(b"%PDF-"):
            raise CanonicalSelectorError(f"invalid PDF figure payload: {path.name}")
    elif format_name == "png":
        if not path.read_bytes().startswith(b"\x89PNG\r\n\x1a\n"):
            raise CanonicalSelectorError(f"invalid PNG figure payload: {path.name}")
    else:  # pragma: no cover - suffix validation reaches this first
        raise CanonicalSelectorError(f"unsupported figure format: {format_name!r}")


def _verify_plot_artifact(root: Path, manifest: dict[str, Any]) -> dict[str, object]:
    # Import lazily: data-artifact verification should not depend on importing
    # the plotting command module.
    from tools.tt_canonical_selector import plot

    artifact_common.reject_nonfinite_numbers(
        manifest, location=str(root / PLOT_MANIFEST_FILE)
    )
    if set(manifest) != set(_FIGURE_MANIFEST_FIELDS):
        raise CanonicalSelectorError("complete plot manifest fields mismatch")
    if manifest.get("status") != "complete" or manifest.get("phase") != "complete":
        raise CanonicalSelectorError("plot manifest is not complete")
    command = manifest.get("command")
    if not isinstance(command, str) or command not in plot.FIGURE_SCHEMAS:
        raise CanonicalSelectorError(f"unsupported plot command: {command!r}")
    if (
        manifest.get("schema_version") != plot.FIGURE_SCHEMAS[command]
        or manifest.get("artifact_kind") != plot.FIGURE_KINDS[command]
        or manifest.get("tool_version") != plot.PLOT_TOOL_VERSION
    ):
        raise CanonicalSelectorError("plot command/schema/kind/tool contract mismatch")

    render_config = _verify_render_config(manifest.get("render_config"))
    config_digest = hashlib.sha256(
        artifact_common.canonical_json_bytes(render_config)
    ).hexdigest()
    if manifest.get("render_config_sha256") != config_digest:
        raise CanonicalSelectorError("render_config_sha256 mismatch")

    bindings = _verify_source_bindings(command, manifest.get("source_bindings"))
    if bindings != plot.canonical_source_bindings(bindings):
        raise CanonicalSelectorError(
            "source_bindings must be in canonical semantic order"
        )

    owned = _sorted_unique_strings(manifest.get("owned_files"), field="owned_files")
    cleanup = _sorted_unique_strings(
        manifest.get("cleanup_owned_files"), field="cleanup_owned_files"
    )
    if owned != cleanup:
        raise CanonicalSelectorError(
            "complete plot owned_files and cleanup_owned_files must match"
        )

    raw_payloads = manifest.get("payloads")
    if not isinstance(raw_payloads, list):
        raise CanonicalSelectorError("complete plot payloads must be a list")
    payload_names: list[str] = []
    rendered_formats: dict[str, set[str]] = {}
    allowed_figures = set(
        {
            "online-run": plot.ONLINE_RUN_FIGURES,
            "replay-run": plot.REPLAY_RUN_FIGURES,
            "outcomes": plot.OUTCOME_FIGURES,
            "online-compare": plot.ONLINE_COMPARE_FIGURES,
            "replay-compare": plot.REPLAY_COMPARE_FIGURES,
        }[command]
    )
    raw_requested = manifest.get("requested_figures")
    if not isinstance(raw_requested, list) or any(
        not isinstance(item, str) for item in raw_requested
    ):
        raise CanonicalSelectorError("requested_figures must be a list of strings")
    try:
        requested_figures = plot.normalize_requested_figure_ids(
            command, raw_requested
        )
    except plot.PlotError as exc:
        raise CanonicalSelectorError(f"invalid requested_figures: {exc}") from exc
    if list(requested_figures) != raw_requested:
        raise CanonicalSelectorError(
            "requested_figures must be non-empty, unique, and in canonical order"
        )
    configured_formats = set(render_config["formats"])
    for index, raw in enumerate(raw_payloads):
        if not isinstance(raw, dict) or set(raw) != set(_PAYLOAD_FIELDS):
            raise CanonicalSelectorError(f"payloads[{index}] fields mismatch")
        basename = _safe_basename(
            raw.get("basename"), field=f"payloads[{index}].basename"
        )
        stem, separator, format_name = basename.rpartition(".")
        if (
            separator != "."
            or stem not in allowed_figures
            or format_name not in _FIGURE_FORMATS
            or format_name not in configured_formats
        ):
            raise CanonicalSelectorError(f"unsafe or unsupported figure basename: {basename}")
        if basename in payload_names:
            raise CanonicalSelectorError(f"duplicate figure payload basename: {basename}")
        if raw.get("schema") != f"{format_name}_figure_v1":
            raise CanonicalSelectorError(f"figure payload schema mismatch: {basename}")
        if raw.get("record_count") != 1:
            raise CanonicalSelectorError(f"figure payload record_count mismatch: {basename}")
        byte_count = raw.get("byte_count")
        digest = raw.get("sha256")
        if type(byte_count) is not int or byte_count <= 0:
            raise CanonicalSelectorError(f"figure payload byte_count is invalid: {basename}")
        if not isinstance(digest, str) or not _SHA256_HEX.fullmatch(digest):
            raise CanonicalSelectorError(f"figure payload sha256 is invalid: {basename}")
        path = root / basename
        if path.is_symlink() or not path.is_file() or path.resolve().parent != root:
            raise CanonicalSelectorError(f"figure payload path is missing or unsafe: {path}")
        if path.stat().st_size != byte_count or artifact_common.sha256_file(path) != digest:
            raise CanonicalSelectorError(f"figure payload bytes/hash mismatch: {basename}")
        _verify_figure_content(path, format_name=format_name)
        payload_names.append(basename)
        rendered_formats.setdefault(stem, set()).add(format_name)
    if owned != sorted(payload_names):
        raise CanonicalSelectorError(
            "plot payload, owned_files, and cleanup_owned_files basename sets differ"
        )
    if any(formats != configured_formats for formats in rendered_formats.values()):
        raise CanonicalSelectorError(
            "each rendered figure must contain every configured output format"
        )

    unavailable = manifest.get("not_available_figures")
    if not isinstance(unavailable, list):
        raise CanonicalSelectorError("not_available_figures must be a list")
    unavailable_ids: list[str] = []
    for index, raw in enumerate(unavailable):
        if not isinstance(raw, dict) or set(raw) != {"figure_id", "reason"}:
            raise CanonicalSelectorError(
                f"not_available_figures[{index}] fields mismatch"
            )
        figure_id = raw.get("figure_id")
        if figure_id not in allowed_figures:
            raise CanonicalSelectorError(
                f"not_available_figures[{index}].figure_id is invalid"
            )
        _nonempty_string(
            raw.get("reason"), field=f"not_available_figures[{index}].reason"
        )
        unavailable_ids.append(str(figure_id))
    expected_unavailable = sorted(unavailable_ids)
    if unavailable_ids != expected_unavailable or len(set(unavailable_ids)) != len(
        unavailable_ids
    ):
        raise CanonicalSelectorError("not_available_figures must be sorted and unique")
    if set(unavailable_ids) & set(rendered_formats):
        raise CanonicalSelectorError("a figure cannot be rendered and not_available")
    result_ids = set(rendered_formats) | set(unavailable_ids)
    if result_ids != set(requested_figures):
        raise CanonicalSelectorError(
            "rendered and not_available figures must exactly cover requested_figures"
        )

    expected_artifact_id = plot.plot_artifact_id(
        command=command,
        render_config=render_config,
        source_bindings=bindings,
        requested_figures=requested_figures,
        payloads=raw_payloads,
        not_available_figures=unavailable,
    )
    if manifest.get("artifact_id") != expected_artifact_id:
        raise CanonicalSelectorError("plot artifact_id mismatch")

    return {
        "artifact_kind": manifest["artifact_kind"],
        "manifest": PLOT_MANIFEST_FILE,
        "payload_count": len(payload_names),
        "root": str(root),
        "schema_version": manifest["schema_version"],
        "status": "verified",
    }


def _verify_online_state_fact_group(
    attempt_key: tuple[str, int, str],
    rows: list[Mapping[str, Any]],
    *,
    scope: str,
) -> None:
    """Recheck portable state semantics within one sorted attempt group."""

    if not rows:
        raise CanonicalSelectorError(
            f"online state ledger {attempt_key!r} is unexpectedly empty"
        )
    if scope != "full_attempt_ledger":
        return
    by_state = {str(row["state_id"]): row for row in rows}
    if len(by_state) != len(rows):
        raise CanonicalSelectorError("online state ledger contains duplicate state_id")

    for row in by_state.values():
        parent_id = row.get("historical_parent_state_id")
        depth = int(row["historical_depth"])
        role = row.get("state_role")
        if parent_id is None:
            if role == "bootstrap" and depth != 0:
                raise CanonicalSelectorError(
                    "bootstrap state has nonzero historical depth"
                )
        else:
            parent = by_state.get(str(parent_id))
            if parent is None:
                raise CanonicalSelectorError(
                    "full state ledger references a missing historical parent"
                )
            if depth != int(parent["historical_depth"]) + 1:
                raise CanonicalSelectorError(
                    "full state ledger historical depth is inconsistent"
                )

    contract_versions = {row.get("state_contract_version") for row in rows}
    if len(contract_versions) != 1:
        raise CanonicalSelectorError("online state ledger mixes state contracts")
    if contract_versions != {"immutable_v2"}:
        raise CanonicalSelectorError("online state ledger requires immutable_v2 state facts")

    ordinals = [row.get("insertion_ordinal") for row in rows]
    if any(type(value) is not int for value in ordinals) or sorted(ordinals) != list(
        range(len(rows))
    ):
        raise CanonicalSelectorError(
            "immutable state insertion ordinals are not a unique dense run prefix"
        )
    for row in rows:
        parent_id = row.get("historical_parent_state_id")
        if parent_id is not None and int(by_state[str(parent_id)]["insertion_ordinal"]) >= int(
            row["insertion_ordinal"]
        ):
            raise CanonicalSelectorError(
                "historical parent insertion ordinal does not precede its child"
            )

    present = [row for row in rows if row.get("archive_membership_present") is True]
    indices = [row.get("archive_index_current") for row in present]
    if any(type(value) is not int for value in indices) or sorted(indices) != list(
        range(len(present))
    ):
        raise CanonicalSelectorError(
            "attempt-final archive membership indices are not unique and dense"
        )
    present_ids = {str(row["state_id"]) for row in present}
    for row in present:
        retained_parent_id = row.get("retained_parent_state_id")
        retained_depth = int(row["retained_depth"])
        historical_depth = int(row["historical_depth"])
        if row.get("retention_truncated") is not (
            retained_depth != historical_depth
        ):
            raise CanonicalSelectorError(
                "attempt-final retention_truncated marker is inconsistent"
            )
        if retained_parent_id is None:
            if retained_depth != 0:
                raise CanonicalSelectorError(
                    "attempt-final retained root has nonzero depth"
                )
            continue
        retained_parent_id = str(retained_parent_id)
        if retained_parent_id not in present_ids:
            raise CanonicalSelectorError(
                "attempt-final membership references an absent retained parent"
            )
        parent = by_state[retained_parent_id]
        if row.get("historical_parent_state_id") != retained_parent_id:
            raise CanonicalSelectorError(
                "attempt-final retained edge is not a historical edge"
            )
        if retained_depth != int(parent["retained_depth"]) + 1:
            raise CanonicalSelectorError(
                "attempt-final retained depth is inconsistent"
            )


def _verify_online_source_fact_payloads(artifact: Any) -> None:
    registry = artifact_common.read_verified_json(artifact, RUN_REGISTRY_FILE)
    raw_runs = registry.get("runs")
    if not isinstance(raw_runs, list) or not raw_runs:
        raise CanonicalSelectorError("online registry has no runs")
    runs: dict[str, Mapping[str, Any]] = {}
    for index, row in enumerate(raw_runs):
        if not isinstance(row, Mapping):
            raise CanonicalSelectorError(f"online registry run[{index}] is not an object")
        run_id = _nonempty_string(row.get("run_id"), field=f"runs[{index}].run_id")
        if run_id in runs:
            raise CanonicalSelectorError("online registry contains duplicate run_id")
        if row.get("attempt_fact_scope") not in ONLINE_ATTEMPT_FACT_SCOPES:
            raise CanonicalSelectorError("online registry attempt_fact_scope is invalid")
        if row.get("state_ledger_scope") not in ONLINE_STATE_LEDGER_SCOPES:
            raise CanonicalSelectorError("online registry state_ledger_scope is invalid")
        if (
            row.get("child_disposition_scope")
            not in ONLINE_CHILD_DISPOSITION_SCOPES
        ):
            raise CanonicalSelectorError(
                "online registry child_disposition_scope is invalid"
            )
        if type(row.get("rollout_count")) is not int or row["rollout_count"] <= 0:
            raise CanonicalSelectorError("online registry rollout_count is invalid")
        runs[run_id] = row

    attempt_keys: set[tuple[str, int, str]] = set()
    attempt_counts: Counter[str] = Counter()
    previous_attempt_key: tuple[str, int, str] | None = None
    for lineno, row in enumerate(
        artifact_common.iter_verified_jsonl(artifact, SOURCE_ATTEMPT_FACTS_FILE),
        start=1,
    ):
        if set(row) != ONLINE_SOURCE_ATTEMPT_FACT_FIELDS:
            raise CanonicalSelectorError(
                f"{SOURCE_ATTEMPT_FACTS_FILE}:{lineno} field set mismatch"
            )
        run_id = _nonempty_string(row.get("run_id"), field="attempt_fact.run_id")
        if run_id not in runs:
            raise CanonicalSelectorError("attempt fact references an unregistered run")
        rollout_id = row.get("rollout_id")
        if type(rollout_id) is not int or rollout_id < 0:
            raise CanonicalSelectorError("attempt fact rollout_id is invalid")
        attempt_uuid = _nonempty_string(
            row.get("attempt_uuid"), field="attempt_fact.attempt_uuid"
        )
        key = (run_id, rollout_id, attempt_uuid)
        if previous_attempt_key is not None and key <= previous_attempt_key:
            raise CanonicalSelectorError(
                "source attempt facts are duplicate or not in primary-key order"
            )
        previous_attempt_key = key
        scope = row.get("source_fact_scope")
        if scope != runs[run_id]["attempt_fact_scope"]:
            raise CanonicalSelectorError("attempt fact scope disagrees with registry")
        if row.get("dataset_scope") != "online_execution" or row.get(
            "evidence_kind"
        ) != "online_source_attempt_fact":
            raise CanonicalSelectorError("attempt fact ownership fields are invalid")
        if row.get("evaluated_profile_id") is not None or not isinstance(
            row.get("source_profile_id"), str
        ):
            raise CanonicalSelectorError("attempt fact profile ownership is invalid")
        if not isinstance(row.get("typed_extensions"), list):
            raise CanonicalSelectorError("attempt fact typed_extensions must be a list")
        attempt_index = row.get("attempt_index")
        invocation_id = row.get("invocation_id")
        if scope == "full_attempt_ledger":
            if type(attempt_index) is not int or attempt_index < 0:
                raise CanonicalSelectorError("full attempt fact lacks attempt_index")
            _nonempty_string(invocation_id, field="attempt_fact.invocation_id")
        elif attempt_index is not None or invocation_id is not None:
            raise CanonicalSelectorError(
                "legacy latest-attempt fact claims unavailable attempt identity"
            )
        attempt_keys.add(key)
        attempt_counts[run_id] += 1

    state_counts: Counter[tuple[str, int, str]] = Counter()
    current_state_attempt: tuple[str, int, str] | None = None
    current_state_rows: list[Mapping[str, Any]] = []
    previous_state_key: tuple[str, int, str, str] | None = None
    for lineno, row in enumerate(
        artifact_common.iter_verified_jsonl(artifact, SOURCE_STATE_FACTS_FILE),
        start=1,
    ):
        if set(row) != ONLINE_SOURCE_STATE_FACT_FIELDS:
            raise CanonicalSelectorError(
                f"{SOURCE_STATE_FACTS_FILE}:{lineno} field set mismatch"
            )
        run_id = _nonempty_string(row.get("run_id"), field="state_fact.run_id")
        rollout_id = row.get("rollout_id")
        if type(rollout_id) is not int or rollout_id < 0:
            raise CanonicalSelectorError("state fact rollout_id is invalid")
        attempt_uuid = _nonempty_string(
            row.get("attempt_uuid"), field="state_fact.attempt_uuid"
        )
        state_id = _nonempty_string(row.get("state_id"), field="state_fact.state_id")
        attempt_key = (run_id, rollout_id, attempt_uuid)
        if attempt_key not in attempt_keys:
            raise CanonicalSelectorError("state fact attempt FK mismatch")
        if current_state_attempt is not None and attempt_key != current_state_attempt:
            _verify_online_state_fact_group(
                current_state_attempt,
                current_state_rows,
                scope=str(runs[current_state_attempt[0]]["state_ledger_scope"]),
            )
            current_state_rows = []
        current_state_attempt = attempt_key
        key = (*attempt_key, state_id)
        if previous_state_key is not None and key <= previous_state_key:
            raise CanonicalSelectorError(
                "source state facts are duplicate or not in primary-key order"
            )
        previous_state_key = key
        if row.get("source_fact_scope") != runs[run_id]["state_ledger_scope"]:
            raise CanonicalSelectorError("state fact scope disagrees with registry")
        if row.get("dataset_scope") != "online_execution" or row.get(
            "evidence_kind"
        ) != "online_source_state_fact":
            raise CanonicalSelectorError("state fact ownership fields are invalid")
        if row.get("evaluated_profile_id") is not None or not isinstance(
            row.get("source_profile_id"), str
        ):
            raise CanonicalSelectorError("state fact profile ownership is invalid")
        if not isinstance(row.get("typed_extensions"), list):
            raise CanonicalSelectorError("state fact typed_extensions must be a list")
        if type(row.get("historical_depth")) is not int or row["historical_depth"] < 0:
            raise CanonicalSelectorError("state fact historical_depth is invalid")
        insertion_ordinal = row.get("insertion_ordinal")
        if insertion_ordinal is not None and (
            type(insertion_ordinal) is not int or insertion_ordinal < 0
        ):
            raise CanonicalSelectorError("state fact insertion_ordinal is invalid")
        membership_scope = row.get("archive_membership_scope")
        if membership_scope == "attempt_final_snapshot":
            if row.get("archive_membership_snapshot_phase") != "attempt_final":
                raise CanonicalSelectorError("state fact final snapshot phase is invalid")
            _nonempty_string(
                row.get("archive_membership_id"),
                field="state_fact.archive_membership_id",
            )
            _nonempty_string(
                row.get("archive_membership_snapshot_id"),
                field="state_fact.archive_membership_snapshot_id",
            )
            present = row.get("archive_membership_present")
            if not isinstance(present, bool):
                raise CanonicalSelectorError("state fact membership present is invalid")
            if present:
                if type(row.get("archive_index_current")) is not int or row["archive_index_current"] < 0:
                    raise CanonicalSelectorError("state fact current archive index is invalid")
                if type(row.get("retained_depth")) is not int or row["retained_depth"] < 0:
                    raise CanonicalSelectorError("state fact retained_depth is invalid")
                if not isinstance(row.get("retention_truncated"), bool):
                    raise CanonicalSelectorError("state fact retention_truncated is invalid")
            elif any(
                row.get(field) is not None
                for field in (
                    "archive_index_current",
                    "retained_parent_state_id",
                    "retained_depth",
                    "retained_path_source",
                    "retention_truncated",
                )
            ):
                raise CanonicalSelectorError(
                    "absent state membership claims current archive geometry"
                )
        elif membership_scope in {
            "unavailable_legacy_candidate_snapshot",
            "unavailable_legacy_last_observed_state_row",
        }:
            for field in (
                "archive_membership_id",
                "archive_membership_snapshot_id",
                "archive_membership_snapshot_phase",
                "archive_membership_present",
                "archive_index_current",
            ):
                if row.get(field) is not None:
                    raise CanonicalSelectorError(
                        "legacy state fact claims current archive membership"
                    )
        else:
            raise CanonicalSelectorError("state fact membership scope is invalid")
        current_state_rows.append(row)
        state_counts[attempt_key] += 1

    if current_state_attempt is not None:
        _verify_online_state_fact_group(
            current_state_attempt,
            current_state_rows,
            scope=str(runs[current_state_attempt[0]]["state_ledger_scope"]),
        )

    if set(state_counts) != attempt_keys or any(count <= 0 for count in state_counts.values()):
        raise CanonicalSelectorError("online state facts do not cover every attempt")
    for run_id, run in runs.items():
        if attempt_counts[run_id] != run["rollout_count"]:
            raise CanonicalSelectorError(
                f"run {run_id}: attempt-fact count disagrees with rollout_count"
            )

    disposition_scopes_seen: dict[str, set[str]] = {
        run_id: set() for run_id in runs
    }
    for row in artifact_common.iter_verified_jsonl(
        artifact, SOURCE_CHILD_ATTEMPTS_FILE
    ):
        run_id = _nonempty_string(row.get("run_id"), field="child_attempt.run_id")
        if run_id not in runs:
            raise CanonicalSelectorError(
                "child attempt references an unregistered run"
            )
        scope = row.get("disposition_evidence_scope")
        if scope != runs[run_id]["child_disposition_scope"]:
            raise CanonicalSelectorError(
                "child disposition scope disagrees with registry"
            )
        disposition_scopes_seen[run_id].add(str(scope))
    if any(
        scopes != {str(runs[run_id]["child_disposition_scope"])}
        for run_id, scopes in disposition_scopes_seen.items()
    ):
        raise CanonicalSelectorError(
            "online child disposition scope does not cover every run"
        )
    try:
        validate_run_state_evidence(
            state_facts=artifact_common.iter_verified_jsonl(
                artifact, SOURCE_STATE_FACTS_FILE
            ),
            child_attempts=artifact_common.iter_verified_jsonl(
                artifact, SOURCE_CHILD_ATTEMPTS_FILE
            ),
        )
    except EvidenceAdapterError as exc:
        raise CanonicalSelectorError(str(exc)) from exc


def _puct_attempt_key(row: Mapping[str, Any]) -> tuple[str, int, str, str]:
    run_id = _nonempty_string(row.get("run_id"), field="PUCT.run_id")
    rollout_id = row.get("rollout_id")
    if type(rollout_id) is not int or rollout_id < 0:
        raise CanonicalSelectorError("PUCT rollout_id is invalid")
    attempt_uuid = _nonempty_string(
        row.get("attempt_uuid"), field="PUCT.attempt_uuid"
    )
    batch_id = _nonempty_string(
        row.get("selection_batch_id"), field="PUCT.selection_batch_id"
    )
    return run_id, rollout_id, attempt_uuid, batch_id


def _puct_exact_extension(
    value: Any,
    *,
    extension_type: str,
    fields: frozenset[str],
    field: str,
) -> Mapping[str, Any]:
    if not isinstance(value, list) or len(value) != 1:
        raise CanonicalSelectorError(f"{field} must contain exactly one extension")
    extension = value[0]
    if not isinstance(extension, Mapping) or set(extension) != {
        "extension_type",
        "schema_version",
        "payload",
    }:
        raise CanonicalSelectorError(f"{field} extension envelope mismatch")
    payload = extension.get("payload")
    if (
        extension.get("extension_type") != extension_type
        or extension.get("schema_version") != "v1"
        or not isinstance(payload, Mapping)
        or set(payload) != set(fields)
    ):
        raise CanonicalSelectorError(f"{field} extension identity/fields mismatch")
    return payload


def _puct_attested_equal(left: Any, right: Any) -> bool:
    if isinstance(left, bool) or isinstance(right, bool):
        return left is right
    if isinstance(left, (int, float)) and isinstance(right, (int, float)):
        return pure_relative_close(left, right)
    return left == right


def _verify_puct_v4_payloads(artifact: Any) -> None:
    if set(artifact.payloads) != set(PUCT_ONLINE_V4_PAYLOAD_SCHEMAS):
        raise CanonicalSelectorError("PUCT v4 payload set is not exact")
    known_payload_names = set(ALL_AUDIT_PAYLOAD_SCHEMAS) | set(
        PUCT_ONLINE_V4_PAYLOAD_SCHEMAS
    )
    undeclared_known = sorted(
        basename
        for basename in known_payload_names - set(artifact.payloads)
        if os.path.lexists(os.fspath(artifact.root / basename))
    )
    if undeclared_known:
        raise CanonicalSelectorError(
            f"PUCT v4 artifact contains undeclared known payloads: {undeclared_known!r}"
        )
    manifest = artifact.manifest
    required_manifest = {
        "artifact_kind": "canonical_puct_online_audit",
        "dataset_scope": "online_execution",
        "evidence_kind": "puct_observed_execution",
        "payload_contract_id": PUCT_ONLINE_PAYLOAD_CONTRACT_ID,
        "selector_family": "canonical_puct",
    }
    for field, expected in required_manifest.items():
        if manifest.get(field) != expected:
            raise CanonicalSelectorError(f"PUCT v4 manifest {field} mismatch")

    registry = artifact_common.read_verified_json(artifact, RUN_REGISTRY_FILE)
    if set(registry) != {
        "schema_version",
        "payload_contract_id",
        "profiles",
        "runs",
    }:
        raise CanonicalSelectorError("PUCT run registry fields mismatch")
    if (
        registry.get("schema_version") != "canonical_selector_puct_run_registry_v1"
        or registry.get("payload_contract_id") != PUCT_ONLINE_PAYLOAD_CONTRACT_ID
    ):
        raise CanonicalSelectorError("PUCT run registry identity mismatch")
    raw_profiles = registry.get("profiles")
    raw_runs = registry.get("runs")
    if not isinstance(raw_profiles, list) or not isinstance(raw_runs, list):
        raise CanonicalSelectorError("PUCT run registry collections are invalid")
    profiles: dict[str, Mapping[str, Any]] = {}
    for row in raw_profiles:
        if not isinstance(row, Mapping) or set(row) != {
            "profile_id",
            "display_label",
            "canonical_profile",
        }:
            raise CanonicalSelectorError("PUCT registry profile fields mismatch")
        profile = canonical_puct_profile(row["canonical_profile"])
        identifier = _nonempty_string(row.get("profile_id"), field="profile_id")
        if identifier != puct_profile_id(profile) or identifier in profiles:
            raise CanonicalSelectorError("PUCT registry profile identity mismatch")
        _nonempty_string(row.get("display_label"), field="display_label")
        profiles[identifier] = profile
    runs: dict[str, Mapping[str, Any]] = {}
    for row in raw_runs:
        if not isinstance(row, Mapping) or set(row) != {
            "run_id",
            "run_label",
            "profile_id",
            "rollout_count",
            "source_fingerprint",
        }:
            raise CanonicalSelectorError("PUCT registry run fields mismatch")
        run_id = _nonempty_string(row.get("run_id"), field="run_id")
        if run_id in runs or row.get("profile_id") not in profiles:
            raise CanonicalSelectorError("PUCT registry run identity mismatch")
        if type(row.get("rollout_count")) is not int or row["rollout_count"] <= 0:
            raise CanonicalSelectorError("PUCT registry rollout count is invalid")
        if not _ARTIFACT_ID.fullmatch(str(row.get("source_fingerprint"))):
            raise CanonicalSelectorError("PUCT registry source fingerprint is invalid")
        runs[run_id] = row

    batch_rows = artifact_common.read_verified_jsonl(
        artifact, SOURCE_SELECTION_BATCHES_FILE
    )
    batches: dict[tuple[str, int, str, str], Mapping[str, Any]] = {}
    for row in batch_rows:
        if set(row) != set(_PUCT_SOURCE_BATCH_FIELDS):
            raise CanonicalSelectorError("PUCT source selection-batch fields mismatch")
        key = _puct_attempt_key(row)
        if key in batches or key[0] not in runs:
            raise CanonicalSelectorError("PUCT selection-batch identity mismatch")
        profile = profiles.get(str(row.get("profile_id")))
        if profile is None or runs[key[0]]["profile_id"] != row.get("profile_id"):
            raise CanonicalSelectorError("PUCT selection-batch profile FK mismatch")
        for field in (
            "dataset_scope",
            "selector_family",
            "selector_schema_version",
            "allocation_type",
            "lineage_policy",
            "allocation_trace_scope",
            "requested_parent_count",
            "sampling_count",
            "candidate_pool_policy",
            "puct_c",
            "q_formula_id",
            "prior_formula_id",
            "scale_formula_id",
            "score_formula_id",
            "sort_formula_id",
            "value_span_floor",
            "runtime_update_component_id",
        ):
            actual = row.get(field)
            expected = profile.get(field)
            if type(actual) is not type(expected) or actual != expected:
                raise CanonicalSelectorError(
                    f"PUCT batch/profile {field} parity mismatch"
                )
        expected_contract = {
            "selector_family": "canonical_puct",
            "candidate_pool_policy": "full_source",
            "allocation_trace_scope": "winner_only",
            "q_formula_id": "canonical_puct.parent_best_child_else_state_value_v1",
            "prior_formula_id": (
                "canonical_puct.ordinal_value_rank_prior_attested_ties_v1"
            ),
            "scale_formula_id": "canonical_puct.non_initial_value_span_floor_v1",
            "score_formula_id": "canonical_puct.q_plus_rank_prior_bonus_v1",
            "sort_formula_id": "canonical_puct.score_value_archive_order_v1",
            "value_span_floor": 1e-6,
            "candidate_source_component_id": "tt.retained_archive_snapshot@v1",
            "quality_component_id": "canonical_puct.rank_prior_visit_bonus@v1",
            "pool_policy_component_id": "canonical_puct.full_source@v1",
            "runtime_update_component_id": "tt.archive_update@v2",
        }
        for field, expected in expected_contract.items():
            if row.get(field) != expected:
                raise CanonicalSelectorError(f"PUCT batch {field} mismatch")
        allocation_type = row.get("allocation_type")
        if allocation_type == "ranked_topk":
            selector_schema = "puct_no_lineage_selector_v1"
            lineage_policy = "none"
            allocator = "canonical_puct.no_lineage_topk@v1"
            parent_selector = "puct_no_lineage"
        elif allocation_type == "ranked_greedy_hard_lineage":
            selector_schema = "puct_hard_lineage_selector_v1"
            lineage_policy = "historical_self_ancestor_descendant_exclusion_v1"
            allocator = "canonical_puct.hard_lineage_greedy@v1"
            parent_selector = "puct_hard_lineage"
        else:
            raise CanonicalSelectorError("PUCT allocation type is invalid")
        if (
            row.get("selector_schema_version") != selector_schema
            or row.get("lineage_policy") != lineage_policy
            or row.get("allocation_component_id") != allocator
        ):
            raise CanonicalSelectorError("PUCT selector/lineage contract mismatch")
        for field in (
            "requested_parent_count",
            "sampling_count",
            "candidate_source_count",
            "candidate_pool_count",
        ):
            if type(row.get(field)) is not int or row[field] <= 0:
                raise CanonicalSelectorError(f"PUCT batch {field} is invalid")
        if (
            type(row.get("actual_selected_parent_count")) is not int
            or row["actual_selected_parent_count"] < 0
            or type(row.get("total_count_T")) is not int
            or row["total_count_T"] < 0
            or not isinstance(row.get("typed_extensions"), list)
        ):
            raise CanonicalSelectorError("PUCT batch cardinality/state is invalid")
        if row["candidate_pool_count"] != row["candidate_source_count"]:
            raise CanonicalSelectorError("PUCT full-source counts disagree")
        if not pure_relative_close(row.get("puct_c"), profile["puct_c"]):
            raise CanonicalSelectorError("PUCT batch puct_c/profile mismatch")
        batch_extension = _puct_exact_extension(
            row.get("typed_extensions"),
            extension_type="canonical_puct.selection_batch",
            fields=_PUCT_BATCH_EXTENSION_FIELDS,
            field="PUCT source selection batch",
        )
        expected_extension = {
            "snapshot_schema_version": "canonical_puct_execution_snapshot_v1",
            "allocation_type": allocation_type,
            "selector_schema_version": selector_schema,
            "selector_method_name": "PUCT",
            "parent_selector": parent_selector,
            "formula_id": "canonical_puct_rank_prior_visit_bonus_v1",
            "resolved_k": row["requested_parent_count"],
            "actual_selected_parent_count": row[
                "actual_selected_parent_count"
            ],
            "candidate_source_count": row["candidate_source_count"],
            "candidate_pool_count": row["candidate_pool_count"],
            "candidate_pool_policy": row["candidate_pool_policy"],
            "lineage_policy": row["lineage_policy"],
            "selection_shortfall_reason": row["selection_shortfall_reason"],
            "puct_c": row["puct_c"],
            "puct_T": row["total_count_T"],
            "puct_scale_scope": row["scale_scope"],
            "puct_scale_value": row["scale_value"],
            "q_formula_id": row["q_formula_id"],
            "prior_formula_id": row["prior_formula_id"],
            "scale_formula_id": row["scale_formula_id"],
            "score_formula_id": row["score_formula_id"],
            "sort_formula_id": row["sort_formula_id"],
            "value_span_floor": row["value_span_floor"],
            "history_cutoff_policy": "previous_rollouts_only",
        }
        if any(
            not _puct_attested_equal(batch_extension[field], expected)
            for field, expected in expected_extension.items()
        ):
            raise CanonicalSelectorError("PUCT batch typed/flat parity mismatch")
        batches[key] = row

    candidates_by_key: dict[
        tuple[str, int, str, str], list[Mapping[str, Any]]
    ] = defaultdict(list)
    for row in artifact_common.iter_verified_jsonl(
        artifact, SOURCE_CANDIDATE_SNAPSHOTS_FILE
    ):
        if set(row) != set(_PUCT_SOURCE_CANDIDATE_FIELDS):
            raise CanonicalSelectorError("PUCT source candidate fields mismatch")
        key = _puct_attempt_key(row)
        if key not in batches:
            raise CanonicalSelectorError("PUCT candidate batch FK mismatch")
        if row.get("profile_id") != batches[key].get("profile_id"):
            raise CanonicalSelectorError("PUCT candidate profile FK mismatch")
        candidates_by_key[key].append(row)

    state_rows = list(
        artifact_common.iter_verified_jsonl(artifact, SOURCE_STATE_FACTS_FILE)
    )
    states_by_key: dict[
        tuple[str, int, str, str], dict[str, Mapping[str, Any]]
    ] = defaultdict(dict)
    for row in state_rows:
        key = _puct_attempt_key(row)
        state_id = _nonempty_string(row.get("state_id"), field="state_fact.state_id")
        if key not in batches or state_id in states_by_key[key]:
            raise CanonicalSelectorError("PUCT source-state identity mismatch")
        states_by_key[key][state_id] = row

    selection_sets: dict[tuple[str, int, str, str], Mapping[str, Any]] = {}
    selection_set_fields = _PUCT_BASE_FIELDS | {
        "requested_parent_count",
        "actual_selected_parent_count",
        "actual_selected_state_ids",
        "expected_selected_state_ids",
        "selection_shortfall_reason",
    }
    for row in artifact_common.iter_verified_jsonl(artifact, SELECTION_SETS_FILE):
        if set(row) != set(selection_set_fields):
            raise CanonicalSelectorError("PUCT selection-set fields mismatch")
        key = _puct_attempt_key(row)
        if key in selection_sets:
            raise CanonicalSelectorError("duplicate PUCT selection set")
        selection_sets[key] = row

    allocation_by_key: dict[
        tuple[str, int, str, str], list[Mapping[str, Any]]
    ] = defaultdict(list)
    allocation_fields = _PUCT_BASE_FIELDS | {
        "allocation_step_id",
        "selector_slot",
        "candidate_snapshot_id",
        "candidate_state_id",
        "allocation_type",
        "allocation_score",
        "selected_at_slot",
        "trace_scope",
        "typed_extensions",
    }
    for row in artifact_common.iter_verified_jsonl(artifact, ALLOCATION_TRACE_FILE):
        if set(row) != set(allocation_fields):
            raise CanonicalSelectorError("PUCT allocation fields mismatch")
        allocation_by_key[_puct_attempt_key(row)].append(row)

    parity_by_key: dict[tuple[str, int, str, str], Mapping[str, Any]] = {}
    parity_fields = _PUCT_BASE_FIELDS | {
        "formula_pass",
        "prior_pass",
        "rank_pass",
        "scale_pass",
        "selection_pass",
        "allocation_pass",
        "cardinality_pass",
        "status",
    }
    for row in artifact_common.iter_verified_jsonl(artifact, SELECTION_PARITY_FILE):
        if set(row) != set(parity_fields):
            raise CanonicalSelectorError("PUCT selection-parity fields mismatch")
        key = _puct_attempt_key(row)
        if key in parity_by_key:
            raise CanonicalSelectorError("duplicate PUCT selection parity row")
        parity_by_key[key] = row

    members_by_key: dict[
        tuple[str, int, str, str], dict[str, Mapping[str, Any]]
    ] = defaultdict(dict)
    member_fields = _PUCT_BASE_FIELDS | {
        "candidate_snapshot_id",
        "candidate_state_id",
        "selection_rank",
        "actual_selected",
        "actual_selected_slot",
        "expected_selected",
        "expected_selected_slot",
        "expected_selection_score",
    }
    for row in artifact_common.iter_verified_jsonl(artifact, SELECTION_MEMBERS_FILE):
        if set(row) != set(member_fields):
            raise CanonicalSelectorError("PUCT selection-member fields mismatch")
        key = _puct_attempt_key(row)
        state_id = _nonempty_string(
            row.get("candidate_state_id"), field="candidate_state_id"
        )
        if state_id in members_by_key[key]:
            raise CanonicalSelectorError("duplicate PUCT selection member")
        members_by_key[key][state_id] = row

    parent_rows_by_key: dict[
        tuple[str, int, str, str], list[Mapping[str, Any]]
    ] = defaultdict(list)
    for row in artifact_common.iter_verified_jsonl(
        artifact, SOURCE_PARENT_SELECTIONS_FILE
    ):
        if set(row) != set(PUCT_SOURCE_PARENT_SELECTION_FIELDS):
            raise CanonicalSelectorError("PUCT source parent fields mismatch")
        key = _puct_attempt_key(row)
        if key not in batches or row.get("profile_id") != batches[key].get(
            "profile_id"
        ):
            raise CanonicalSelectorError("PUCT source parent batch FK mismatch")
        parent_extension = _puct_exact_extension(
            row.get("typed_extensions"),
            extension_type="tt.parent_prompt_snapshot",
            fields=_PUCT_PARENT_EXTENSION_FIELDS,
            field="PUCT parent selection",
        )
        parent_flat = {
            "prompt_parent_value": "prompt_parent_value",
            "prompt_parent_raw_score": "prompt_parent_raw_score",
            "prompt_parent_construction_hash": "prompt_parent_construction_hash",
            "prompt_parent_code_hash": "prompt_parent_code_hash",
            "initial_state_refresh_applied": "initial_state_refresh_applied",
            "prompt_snapshot_source": "prompt_snapshot_source",
            "quality_semantics": "quality_semantics",
            "history_cutoff_rollout_id": "history_cutoff_rollout_id",
        }
        if any(
            not _puct_attested_equal(parent_extension[field], row.get(flat))
            for field, flat in parent_flat.items()
        ):
            raise CanonicalSelectorError("PUCT parent typed/flat parity mismatch")
        if (
            parent_extension["prompt_snapshot_source"]
            != "post_refresh_selected_state"
            or parent_extension["quality_semantics"]
            != "canonical_puct_rank_prior_visit_bonus_v1"
            or parent_extension["history_cutoff_rollout_id"] != key[1] - 1
            or not isinstance(
                parent_extension["initial_state_refresh_applied"], bool
            )
        ):
            raise CanonicalSelectorError("PUCT parent prompt contract mismatch")
        parent_rows_by_key[key].append(row)
    child_counts = Counter(
        _puct_attempt_key(row)
        for row in artifact_common.iter_verified_jsonl(
            artifact, SOURCE_CHILD_ATTEMPTS_FILE
        )
    )

    for key, batch in batches.items():
        candidates = candidates_by_key.get(key, [])
        if len(candidates) != batch["candidate_source_count"]:
            raise CanonicalSelectorError("PUCT source candidate count mismatch")
        by_archive = sorted(candidates, key=lambda row: int(row["archive_index"]))
        if [row["archive_index"] for row in by_archive] != list(range(len(candidates))):
            raise CanonicalSelectorError("PUCT archive indices are not contiguous")
        state_ids = [
            _nonempty_string(row.get("candidate_state_id"), field="candidate_state_id")
            for row in candidates
        ]
        if len(set(state_ids)) != len(state_ids):
            raise CanonicalSelectorError("duplicate PUCT candidate state")
        n_candidates = len(candidates)
        denominator = n_candidates * (n_candidates + 1) / 2.0
        expected_prior_multiset = sorted(
            rank / denominator for rank in range(1, n_candidates + 1)
        )
        observed_prior_multiset = sorted(
            _finite_number(row.get("rank_prior"), field="rank_prior")
            for row in candidates
        )
        if not all(
            pure_relative_close(observed, expected)
            for observed, expected in zip(
                observed_prior_multiset, expected_prior_multiset, strict=True
            )
        ):
            raise CanonicalSelectorError("PUCT ordinal prior multiset mismatch")
        priors_by_value: dict[float, list[float]] = defaultdict(list)
        for row in candidates:
            value = _finite_number(row.get("state_value"), field="state_value")
            priors_by_value[value].append(
                _finite_number(row.get("rank_prior"), field="rank_prior")
            )
        ordered_values = sorted(priors_by_value, reverse=True)
        if any(
            min(priors_by_value[higher]) <= max(priors_by_value[lower])
            for higher, lower in zip(
                ordered_values, ordered_values[1:], strict=False
            )
        ):
            raise CanonicalSelectorError("PUCT prior violates strict value order")
        scale_values = [
            _finite_number(row.get("state_value"), field="state_value")
            for row in candidates
            if row.get("is_initial_state") is False
        ]
        expected_scale_scope = "non_initial_if_available"
        if not scale_values:
            scale_values = [
                _finite_number(row.get("state_value"), field="state_value")
                for row in candidates
            ]
            expected_scale_scope = "all_states"
        expected_scale = max(max(scale_values) - min(scale_values), 1e-6)
        if (
            batch.get("scale_scope") != expected_scale_scope
            or not pure_relative_close(batch.get("scale_value"), expected_scale)
        ):
            raise CanonicalSelectorError("PUCT scale recomputation mismatch")
        expected_rows: dict[str, dict[str, Any]] = {}
        state_facts = states_by_key.get(key, {})

        def reconstructed_path(
            state_id: str,
            source_states: Mapping[str, Mapping[str, Any]],
        ) -> list[str]:
            reverse_path: list[str] = []
            seen: set[str] = set()
            current: str | None = state_id
            while current is not None:
                if current in seen:
                    raise CanonicalSelectorError("PUCT historical parent graph has a cycle")
                seen.add(current)
                state = source_states.get(current)
                if state is None:
                    raise CanonicalSelectorError(
                        "PUCT historical parent graph has a missing state"
                    )
                reverse_path.append(current)
                parent = state.get("historical_parent_state_id")
                if parent is not None:
                    parent = _nonempty_string(
                        parent, field="state_fact.historical_parent_state_id"
                    )
                current = parent
            path = list(reversed(reverse_path))
            for depth, item in enumerate(path):
                state = source_states[item]
                if state.get("historical_depth") != depth:
                    raise CanonicalSelectorError(
                        "PUCT state historical depth disagrees with parent chain"
                    )
            root = source_states[path[0]]
            if (
                root.get("historical_parent_state_id") is not None
                or root.get("historical_depth") != 0
                or root.get("state_role") != "bootstrap"
            ):
                raise CanonicalSelectorError("PUCT historical root is not bootstrap")
            return path

        for row in candidates:
            state_id = str(row["candidate_state_id"])
            state_value = _finite_number(row.get("state_value"), field="state_value")
            candidate_extension = _puct_exact_extension(
                row.get("typed_extensions"),
                extension_type="canonical_puct.candidate",
                fields=_PUCT_CANDIDATE_EXTENSION_FIELDS,
                field=f"PUCT candidate {state_id}",
            )
            if any(
                not _puct_attested_equal(candidate_extension[field], row.get(flat))
                for field, flat in {
                    "puct_q": "puct_q",
                    "q_source": "q_source",
                    "puct_bonus": "puct_bonus",
                    "puct_visit_count": "visit_count_n",
                    "puct_m": "puct_m",
                }.items()
            ):
                raise CanonicalSelectorError(
                    "PUCT candidate typed/flat parity mismatch"
                )
            visit_count = row.get("visit_count_n")
            if type(visit_count) is not int or visit_count < 0:
                raise CanonicalSelectorError("PUCT visit count is invalid")
            puct_m = row.get("puct_m")
            if puct_m is None:
                expected_q = state_value
                expected_q_source = "state_value_fallback"
            else:
                expected_q = _finite_number(puct_m, field="puct_m")
                expected_q_source = "parent_best_child"
                if visit_count <= 0:
                    raise CanonicalSelectorError("PUCT m requires a positive visit count")
            if (
                row.get("q_source") != expected_q_source
                or not pure_relative_close(row.get("puct_q"), expected_q)
            ):
                raise CanonicalSelectorError("PUCT Q recomputation mismatch")
            prior = _finite_number(row.get("rank_prior"), field="rank_prior")
            expected_bonus = (
                _finite_number(batch.get("puct_c"), field="puct_c")
                * expected_scale
                * prior
                * math.sqrt(1.0 + int(batch["total_count_T"]))
                / (1.0 + visit_count)
            )
            expected_score = expected_q + expected_bonus
            if (
                not pure_relative_close(row.get("puct_bonus"), expected_bonus)
                or not pure_relative_close(row.get("selection_score"), expected_score)
            ):
                raise CanonicalSelectorError("PUCT score recomputation mismatch")
            path = row.get("historical_lineage_path")
            if (
                not isinstance(path, list)
                or not path
                or path[-1] != state_id
                or len(path) != len(set(path))
                or row.get("historical_depth") != len(path) - 1
            ):
                raise CanonicalSelectorError("PUCT candidate lineage is invalid")
            source_state = state_facts.get(state_id)
            if (
                source_state is None
                or row.get("historical_parent_state_id")
                != source_state.get("historical_parent_state_id")
                or row.get("historical_depth")
                != source_state.get("historical_depth")
                or path != reconstructed_path(state_id, state_facts)
            ):
                raise CanonicalSelectorError(
                    "PUCT candidate lineage disagrees with source state facts"
                )
            expected_rows[state_id] = {
                "candidate_snapshot_id": row["candidate_snapshot_id"],
                "score": expected_score,
                "value": state_value,
                "archive_index": row["archive_index"],
                "path": path,
            }
        expected_order = sorted(
            expected_rows,
            key=lambda state_id: (
                -expected_rows[state_id]["score"],
                -expected_rows[state_id]["value"],
                expected_rows[state_id]["archive_index"],
            ),
        )
        expected_rank = {
            state_id: rank for rank, state_id in enumerate(expected_order, start=1)
        }
        tie_sizes = Counter(
            (expected_rows[state_id]["score"], expected_rows[state_id]["value"])
            for state_id in expected_order
        )
        for row in candidates:
            state_id = str(row["candidate_state_id"])
            if (
                row.get("selection_rank") != expected_rank[state_id]
                or row.get("quality_tie_group_size")
                != tie_sizes[
                    (expected_rows[state_id]["score"], expected_rows[state_id]["value"])
                ]
            ):
                raise CanonicalSelectorError("PUCT rank recomputation mismatch")
        requested = int(batch["requested_parent_count"])
        if batch["allocation_type"] == "ranked_topk":
            expected_selected = expected_order[:requested]
        else:
            expected_selected = []
            for state_id in expected_order:
                path = set(expected_rows[state_id]["path"])
                if any(
                    selected in path
                    or state_id in set(expected_rows[selected]["path"])
                    for selected in expected_selected
                ):
                    continue
                expected_selected.append(state_id)
                if len(expected_selected) >= requested:
                    break
        expected_slot_by_state = {
            state_id: slot for slot, state_id in enumerate(expected_selected)
        }
        for row in candidates:
            state_id = str(row["candidate_state_id"])
            expected_slot = expected_slot_by_state.get(state_id)
            actual_slot = row.get("selected_slot")
            if (
                (expected_slot is None and actual_slot is not None)
                or (
                    expected_slot is not None
                    and (type(actual_slot) is not int or actual_slot != expected_slot)
                )
            ):
                raise CanonicalSelectorError(
                    "PUCT candidate selected-slot recomputation mismatch"
                )
        expected_shortfall: str | None = None
        if len(expected_selected) < requested:
            if (
                batch["allocation_type"] == "ranked_greedy_hard_lineage"
                and len(expected_selected) < min(requested, n_candidates)
            ):
                expected_shortfall = "lineage_exhausted"
            else:
                expected_shortfall = "candidate_pool_exhausted"
        selection = selection_sets.get(key)
        if selection is None:
            raise CanonicalSelectorError("PUCT selection set is missing")
        actual_selected = selection.get("actual_selected_state_ids")
        if (
            actual_selected != expected_selected
            or selection.get("expected_selected_state_ids") != expected_selected
            or selection.get("actual_selected_parent_count") != len(expected_selected)
            or selection.get("requested_parent_count") != requested
            or selection.get("selection_shortfall_reason") != expected_shortfall
            or batch.get("actual_selected_parent_count") != len(expected_selected)
            or batch.get("selection_shortfall_reason") != expected_shortfall
        ):
            raise CanonicalSelectorError("PUCT selection recomputation mismatch")
        allocations = sorted(
            allocation_by_key.get(key, []), key=lambda row: int(row["selector_slot"])
        )
        for row in allocations:
            allocation_extension = _puct_exact_extension(
                row.get("typed_extensions"),
                extension_type="canonical_puct.allocation_step",
                fields=frozenset({"selected"}),
                field="PUCT allocation winner",
            )
            if (
                allocation_extension.get("selected") is not True
                or row.get("selected_at_slot") is not True
            ):
                raise CanonicalSelectorError(
                    "PUCT allocation typed/flat parity mismatch"
                )
        allocation_step_ids = [row.get("allocation_step_id") for row in allocations]
        if (
            any(not isinstance(value, str) or not value for value in allocation_step_ids)
            or len(allocation_step_ids) != len(set(allocation_step_ids))
        ):
            raise CanonicalSelectorError("PUCT allocation step identity mismatch")
        if (
            [row["selector_slot"] for row in allocations]
            != list(range(len(expected_selected)))
            or [row["candidate_state_id"] for row in allocations]
            != expected_selected
            or any(
                row.get("selected_at_slot") is not True
                or row.get("trace_scope") != "winner_only"
                or row.get("allocation_type") != batch["allocation_type"]
                or row.get("candidate_snapshot_id")
                != expected_rows[str(row["candidate_state_id"])][
                    "candidate_snapshot_id"
                ]
                or not pure_relative_close(
                    row.get("allocation_score"),
                    expected_rows[str(row["candidate_state_id"])]["score"],
                )
                for row in allocations
            )
        ):
            raise CanonicalSelectorError("PUCT allocation verification failed")
        parent_rows = sorted(
            parent_rows_by_key.get(key, []),
            key=lambda row: int(row["selector_slot"]),
        )
        if [row.get("selected_state_id") for row in parent_rows] != expected_selected:
            raise CanonicalSelectorError("PUCT parent-selection source mismatch")
        parent_selection_ids = [
            row.get("parent_selection_id") for row in parent_rows
        ]
        if (
            any(not isinstance(value, str) or not value for value in parent_selection_ids)
            or len(parent_selection_ids) != len(set(parent_selection_ids))
        ):
            raise CanonicalSelectorError("PUCT parent-selection identity mismatch")
        candidates_by_state = {
            str(row["candidate_state_id"]): row for row in candidates
        }
        for slot, parent in enumerate(parent_rows):
            candidate = candidates_by_state[expected_selected[slot]]
            if (
                parent.get("selector_slot") != slot
                or parent.get("candidate_snapshot_id")
                != candidate.get("candidate_snapshot_id")
                or parent.get("selected_program_id")
                != candidate.get("candidate_program_id")
                or parent.get("selected_parent_state_id")
                != candidate.get("historical_parent_state_id")
                or parent.get("selected_historical_depth")
                != candidate.get("historical_depth")
                or parent.get("selected_retained_depth")
                != candidate.get("retained_depth")
                or parent.get("historical_lineage_path")
                != candidate.get("historical_lineage_path")
                or parent.get("retained_lineage_path")
                != candidate.get("retained_lineage_path")
                or parent.get("historical_path_source")
                != candidate.get("historical_path_source")
                or parent.get("retained_path_source")
                != candidate.get("retained_path_source")
                or parent.get("lineage_path_source")
                != candidate.get("historical_path_source")
                or parent.get("lineage_truncated_by_retention")
                != candidate.get("lineage_truncated_by_retention")
                or parent.get("selection_status") != "realized"
                or parent.get("selection_status_reason") is not None
                or parent.get("selector_name") != "PUCT"
                or parent.get("parent_selector")
                != (
                    "puct_no_lineage"
                    if batch["allocation_type"] == "ranked_topk"
                    else "puct_hard_lineage"
                )
                or not pure_relative_close(
                    parent.get("selection_score"), candidate.get("selection_score")
                )
                or parent.get("selection_rank") != candidate.get("selection_rank")
                or not pure_relative_close(
                    parent.get("rank_prior"), candidate.get("rank_prior")
                )
                or not pure_relative_close(
                    parent.get("puct_q"), candidate.get("puct_q")
                )
                or not _puct_attested_equal(
                    parent.get("puct_m"), candidate.get("puct_m")
                )
                or not pure_relative_close(
                    parent.get("puct_bonus"), candidate.get("puct_bonus")
                )
                or parent.get("visit_count_n") != candidate.get("visit_count_n")
                or parent.get("total_count_T") != batch.get("total_count_T")
                or parent.get("scale_scope") != batch.get("scale_scope")
                or not pure_relative_close(
                    parent.get("scale_value"), batch.get("scale_value")
                )
                or parent.get("quality_semantics")
                != "canonical_puct_rank_prior_visit_bonus_v1"
            ):
                raise CanonicalSelectorError(
                    "PUCT parent/candidate selection parity mismatch"
                )
        if child_counts[key] != len(expected_selected) * int(batch["sampling_count"]):
            raise CanonicalSelectorError("PUCT child shortfall cardinality mismatch")
        members = members_by_key.get(key, {})
        if set(members) != set(expected_rows):
            raise CanonicalSelectorError("PUCT selection-member coverage mismatch")
        for row in candidates:
            state_id = str(row["candidate_state_id"])
            member = members[state_id]
            slot = (
                expected_selected.index(state_id)
                if state_id in expected_selected
                else None
            )
            if (
                member.get("selection_rank") != expected_rank[state_id]
                or member.get("candidate_snapshot_id")
                != expected_rows[state_id]["candidate_snapshot_id"]
                or member.get("actual_selected") is (slot is None)
                or member.get("expected_selected") is (slot is None)
                or member.get("actual_selected_slot") != slot
                or member.get("expected_selected_slot") != slot
                or not pure_relative_close(
                    member.get("expected_selection_score"),
                    expected_rows[state_id]["score"],
                )
            ):
                raise CanonicalSelectorError("PUCT selection-member verification failed")
        parity = parity_by_key.get(key)
        if parity is None or parity.get("status") != "passed" or any(
            parity.get(field) is not True
            for field in (
                "formula_pass",
                "prior_pass",
                "rank_pass",
                "scale_pass",
                "selection_pass",
                "allocation_pass",
                "cardinality_pass",
            )
        ):
            raise CanonicalSelectorError("PUCT published parity row is not passed")

    if not (
        set(candidates_by_key)
        == set(selection_sets)
        == set(allocation_by_key)
        == set(parity_by_key)
        == set(members_by_key)
        == set(parent_rows_by_key)
        == set(batches)
    ):
        raise CanonicalSelectorError("PUCT attempt coverage differs across core tables")
    if set(child_counts) - set(batches):
        raise CanonicalSelectorError("PUCT child attempt references an unknown batch")
    fingerprint_rows = list(
        artifact_common.iter_verified_jsonl(artifact, RUN_FINGERPRINT_FILE)
    )
    fingerprints_by_run: dict[str, Mapping[str, Any]] = {}
    for row in fingerprint_rows:
        if set(row) != {
            "dataset_scope",
            "evidence_kind",
            "run_label",
            "run_id",
            "profile_id",
            "source_fingerprint",
            "rollout_count",
        }:
            raise CanonicalSelectorError("PUCT run fingerprint fields mismatch")
        run_id = _nonempty_string(row.get("run_id"), field="fingerprint.run_id")
        if run_id in fingerprints_by_run:
            raise CanonicalSelectorError("duplicate PUCT run fingerprint")
        fingerprints_by_run[run_id] = row
    for run_id, run in runs.items():
        if sum(key[0] == run_id for key in batches) != run["rollout_count"]:
            raise CanonicalSelectorError("PUCT registry rollout coverage mismatch")
        run_batches = sorted(
            (dict(row) for key, row in batches.items() if key[0] == run_id),
            key=lambda row: (
                int(row["rollout_id"]),
                str(row["attempt_uuid"]),
                str(row["selection_batch_id"]),
            ),
        )
        run_candidates = sorted(
            (
                dict(row)
                for key, rows in candidates_by_key.items()
                if key[0] == run_id
                for row in rows
            ),
            key=lambda row: (
                int(row["rollout_id"]),
                str(row["attempt_uuid"]),
                str(row["selection_batch_id"]),
                int(row["selection_rank"]),
            ),
        )
        expected_fingerprint = "sha256:" + hashlib.sha256(
            artifact_common.canonical_json_bytes(
                {
                    "selection_batches": run_batches,
                    "candidate_snapshots": run_candidates,
                }
            )
        ).hexdigest()
        fingerprint = fingerprints_by_run.get(run_id)
        if (
            fingerprint is None
            or fingerprint.get("source_fingerprint") != expected_fingerprint
            or fingerprint.get("source_fingerprint") != run["source_fingerprint"]
            or fingerprint.get("profile_id") != run["profile_id"]
            or fingerprint.get("rollout_count") != run["rollout_count"]
        ):
            raise CanonicalSelectorError("PUCT run fingerprint binding mismatch")
    if set(fingerprints_by_run) != set(runs):
        raise CanonicalSelectorError("PUCT run fingerprint coverage mismatch")

    summary = artifact_common.read_verified_json(artifact, "summary.json")
    if (
        summary.get("schema_version") != PUCT_ONLINE_AUDIT_SCHEMA_VERSION
        or summary.get("payload_contract_id") != PUCT_ONLINE_PAYLOAD_CONTRACT_ID
        or summary.get("selection_parity_failure_count") != 0
    ):
        raise CanonicalSelectorError("PUCT summary contract mismatch")
    try:
        validate_run_state_evidence(
            state_facts=state_rows,
            child_attempts=artifact_common.iter_verified_jsonl(
                artifact, SOURCE_CHILD_ATTEMPTS_FILE
            ),
        )
        validate_run_subject_foreign_keys(
            parent_selections=list(
                artifact_common.iter_verified_jsonl(
                    artifact, SOURCE_PARENT_SELECTIONS_FILE
                )
            ),
            child_attempts=list(
                artifact_common.iter_verified_jsonl(
                    artifact, SOURCE_CHILD_ATTEMPTS_FILE
                )
            ),
            sampler_events=list(
                artifact_common.iter_verified_jsonl(
                    artifact, SOURCE_SAMPLER_EVENTS_FILE
                )
            ),
        )
    except EvidenceAdapterError as exc:
        raise CanonicalSelectorError(str(exc)) from exc


def _verify_diagnostic_artifact(
    root: Path, manifest: dict[str, Any]
) -> dict[str, object]:
    schema = manifest.get("schema_version")
    if schema == EXECUTION_EVIDENCE_RUN_SCHEMA_VERSION:
        registry = verify_execution_evidence_run(root, require_complete=True)
        return {
            "artifact_kind": EXECUTION_EVIDENCE_RUN_ARTIFACT_KIND,
            "attempt_count": len(registry.attempts),
            "manifest": EXECUTION_EVIDENCE_RUN_REGISTRY_FILE,
            "rollout_count": registry.total_rollouts,
            "root": str(registry.root),
            "schema_version": schema,
            "status": "verified",
        }
    if schema == EXECUTION_EVIDENCE_V2_SCHEMA_VERSION:
        adapter = ExecutionEvidenceV2Adapter.from_path(root)
        return {
            "artifact_kind": adapter.run_provenance.source_artifact_kind,
            "manifest": EXECUTION_EVIDENCE_MANIFEST_FILE,
            "payload_count": adapter.payload_count,
            "root": str(adapter.run_provenance.source_root),
            "schema_version": schema,
            "status": "verified",
        }
    if schema == PUCT_ONLINE_AUDIT_SCHEMA_VERSION:
        required = PUCT_ONLINE_V4_PAYLOAD_SCHEMAS
        optional = PUCT_ONLINE_V4_PAYLOAD_SCHEMAS
    elif schema == ONLINE_AUDIT_SCHEMA_VERSION:
        required = ONLINE_CORE_PAYLOAD_SCHEMAS
        optional = None
    elif schema == REPLAY_AUDIT_SCHEMA_VERSION:
        required = REPLAY_CORE_PAYLOAD_SCHEMAS
        optional = None
    elif schema == REPLAY_SOURCE_SCHEMA_VERSION:
        required = REPLAY_SOURCE_CORE_PAYLOAD_SCHEMAS
        optional = REPLAY_SOURCE_PAYLOAD_SCHEMAS
    else:
        raise CanonicalSelectorError(f"unsupported artifact schema: {schema!r}")
    expected_kind = _INPUT_KIND_BY_SCHEMA[str(schema)]
    if manifest.get("artifact_kind") != expected_kind:
        raise CanonicalSelectorError(
            "diagnostic artifact_kind mismatch: "
            f"expected {expected_kind!r}, got {manifest.get('artifact_kind')!r}"
        )
    artifact = verify_complete_artifact(
        root,
        expected_schema=str(schema),
        expected_payloads=required,
        optional_payloads=optional,
    )
    if schema == PUCT_ONLINE_AUDIT_SCHEMA_VERSION:
        _verify_puct_v4_payloads(artifact)
    elif schema == ONLINE_AUDIT_SCHEMA_VERSION:
        _verify_online_source_fact_payloads(artifact)
    return {
        "artifact_kind": artifact.manifest.get("artifact_kind"),
        "manifest": MANIFEST_FILE,
        "payload_count": len(artifact.payloads),
        "root": str(artifact.root),
        "schema_version": schema,
        "status": "verified",
    }


def verify_artifact(input_dir: Path) -> dict[str, object]:
    root = _resolved_artifact_root(input_dir)
    manifest_basename, manifest_path = _authoritative_manifest(root)
    manifest = read_json(manifest_path)
    if manifest_basename == PLOT_MANIFEST_FILE:
        return _verify_plot_artifact(root, manifest)
    return _verify_diagnostic_artifact(root, manifest)


def main(argv: list[str] | None = None) -> dict[str, object]:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, required=True)
    args = parser.parse_args(argv)
    try:
        result = verify_artifact(args.input_dir)
    except Exception as exc:
        parser.exit(1, f"error: {exc}\n")
    sys.stdout.write(
        json.dumps(
            result,
            ensure_ascii=True,
            allow_nan=False,
            sort_keys=True,
            separators=(",", ":"),
        )
        + "\n"
    )
    return result


if __name__ == "__main__":
    main()
