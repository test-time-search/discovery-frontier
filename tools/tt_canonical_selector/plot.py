#!/usr/bin/env python3
"""Local, publication-grade plots over canonical TT analysis views.

The five public subcommands intentionally separate one-run diagnosis from
dynamic multi-run comparisons.  Replay figures never turn a frozen-archive
allocation replay into a counterfactual outcome or tree-growth claim.  Raw
runs enter only through the versioned canonical evidence adapter.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
import sys
import tempfile
import textwrap
import uuid
from collections import Counter, defaultdict
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any


REPO_ROOT = Path(__file__).resolve().parents[2]
ADAPTED_ROOT = REPO_ROOT / "openevolve_adapted"
for _root in (REPO_ROOT, ADAPTED_ROOT):
    if str(_root) not in sys.path:
        sys.path.insert(0, str(_root))

from tools.tt_canonical_selector import common as artifact_common  # noqa: E402
from tools.tt_canonical_selector import evidence as canonical_evidence  # noqa: E402
from tools.tt_canonical_selector import replay_contract  # noqa: E402
from tools.tt_canonical_selector.plot_style import (  # noqa: E402
    PlotConfig,
    StyleError,
    integer_log_ticks,
    matplotlib_modules,
    parse_config,
    rolling_mean,
    set_integer_rank_axis,
    set_log_step_axis,
    set_precise_numeric_y_axis,
)


ONLINE_SCHEMA = artifact_common.ONLINE_AUDIT_SCHEMA_VERSION
REPLAY_AUDIT_SCHEMA = artifact_common.REPLAY_AUDIT_SCHEMA_VERSION
REPLAY_SOURCE_SCHEMA = replay_contract.REPLAY_SOURCE_SCHEMA_VERSION
FIGURE_SCHEMAS = {
    "online-run": "canonical_online_figures_v3",
    "replay-run": "canonical_replay_figures_v3",
    "outcomes": "canonical_outcome_comparison_figures_v2",
    "online-compare": "canonical_online_comparison_figures_v2",
    "replay-compare": "canonical_replay_comparison_figures_v2",
}
FIGURE_KINDS = {
    "online-run": "canonical_online_figures",
    "replay-run": "canonical_replay_figures",
    "outcomes": "canonical_outcome_comparison_figures",
    "online-compare": "canonical_online_comparison_figures",
    "replay-compare": "canonical_replay_comparison_figures",
}
PLOT_TOOL_VERSION = "tt_canonical_selector_local_plot_v3"
PLOT_MANIFEST = "plot_manifest.json"
PROBLEM_ROOT_ID = "__tt_problem_root__"
PROFILE_RE = re.compile(r"sha256:[0-9a-f]{64}")
TREE_SNAPSHOT_BACKGROUND_EDGE_LIMIT = 10_000

ONLINE_CORE = dict(artifact_common.ONLINE_CORE_PAYLOAD_SCHEMAS)
REPLAY_AUDIT_CORE = dict(artifact_common.REPLAY_CORE_PAYLOAD_SCHEMAS)
OPTIONAL_TABLES = (
    "parent_bundles.jsonl",
    "parent_outcome_pairs.jsonl",
    "parent_outcome_joint_crossing.jsonl",
    "breakthrough_events.jsonl",
    "retention_events.jsonl",
    "puct_dynamics.jsonl",
    "frontier_curves.jsonl",
    "quality_boundary.jsonl",
    "quality_outcome_calibration.jsonl",
    "quality_distribution.jsonl",
    "quality_calibration_summary.jsonl",
    "candidate_fate.jsonl",
    "first_exact_reselection.jsonl",
    "frontier_prior_sensitivity.jsonl",
    "future_best_ancestor_recall.jsonl",
    "subtree_outcome_decay.jsonl",
    "run_fingerprint.jsonl",
)
REPLAY_SOURCE_TABLES = (
    "source_batches.jsonl",
    "source_candidates.jsonl",
    "source_parent_selections.jsonl",
    "source_selector_trace.jsonl",
    "source_tree_rollout_metrics.jsonl",
    "source_tree_candidate_metrics.jsonl",
    "source_genealogy_pairs.jsonl",
    "source_child_attempts.jsonl",
    "source_sampler_events.jsonl",
    "source_generation_edges.jsonl",
    "parent_bundles.jsonl",
    "outcome_trajectory.jsonl",
    "breakthrough_events.jsonl",
    "retention_events.jsonl",
    "puct_dynamics.jsonl",
    "frontier_curves.jsonl",
)

ONLINE_RUN_FIGURES = (
    "quality_evidence_composition",
    "quality_distribution",
    "archive_tree_growth",
    "tree_depth_branch_leaf",
    "candidate_pool_selected_position",
    "archive_tree_snapshot",
    "selected_genealogy_structure",
    "max_intervention_effect",
    "parent_bundle_outcomes",
    "quality_boundary",
    "quality_outcome_calibration",
    "frontier_prior_sensitivity",
    "first_exact_reselection",
    "candidate_fate",
    "parent_outcome_redundancy",
    "subtree_outcome_decay",
    "sampler_retention",
    "puct_dynamics",
    "frontier_curves",
    "future_best_ancestor_recall",
)
REPLAY_RUN_FIGURES = (
    "historical_source_tree_structure",
    "historical_source_tree_snapshot",
    "policy_set_and_slot_changes",
    "quality_allocation_tradeoff",
    "lambda_allocation_intervention",
    "replayed_selected_tree_position",
    "replayed_genealogy_structure",
    "critical_path_retention",
)
ONLINE_COMPARE_FIGURES = (
    "quality_evidence_comparison",
    "tree_structure_comparison",
    "selector_intervention_comparison",
    "frontier_dynamics_comparison",
)
REPLAY_COMPARE_FIGURES = (
    "policy_intervention_comparison",
    "selected_tree_position_comparison",
    "genealogy_comparison",
)
OUTCOME_FIGURES = ("observed_raw_score",)
FIGURES_BY_COMMAND = {
    "online-run": ONLINE_RUN_FIGURES,
    "replay-run": REPLAY_RUN_FIGURES,
    "outcomes": OUTCOME_FIGURES,
    "online-compare": ONLINE_COMPARE_FIGURES,
    "replay-compare": REPLAY_COMPARE_FIGURES,
}


class PlotError(RuntimeError):
    """Invalid artifact, figure request, or output lifecycle."""


@dataclass(frozen=True)
class NotAvailable:
    reason: str


@dataclass(frozen=True)
class ArtifactData:
    root: Path
    schema: str
    manifest: dict[str, Any]
    registry: dict[str, Any]
    summary: dict[str, Any]
    tables: Mapping[str, Sequence[dict[str, Any]]]
    manifest_sha256: str
    verified: artifact_common.VerifiedArtifact | None = None

    def iter_rows(
        self,
        basename: str,
        *,
        run_id: str | None = None,
        profiles: set[str] | frozenset[str] | None = None,
        include_profileless: bool = True,
        evidence_kind: str | None = None,
        fields: Iterable[str] | None = None,
    ) -> Iterable[dict[str, Any]]:
        """Stream and select one table without caching decoded payload rows."""

        selected_fields = tuple(dict.fromkeys(fields)) if fields is not None else None
        if basename in self.tables:
            source: Iterable[dict[str, Any]] = iter(self.tables[basename])
        elif self.verified is not None and basename in self.verified.payloads:
            source = artifact_common.iter_verified_jsonl(self.verified, basename)
        else:
            return
        try:
            for row in source:
                if run_id is not None and row.get("run_id") != run_id:
                    continue
                if profiles is not None:
                    profile = row.get("evaluated_profile_id")
                    if profile is None:
                        if not include_profileless:
                            continue
                    elif profile not in profiles:
                        continue
                if evidence_kind is not None and row.get("evidence_kind") != evidence_kind:
                    continue
                if selected_fields is None:
                    yield row
                else:
                    yield {key: row[key] for key in selected_fields if key in row}
        except PlotError:
            raise
        except Exception as exc:
            raise PlotError(f"invalid JSONL payload {basename!r}: {exc}") from exc

    def rows(
        self,
        basename: str,
        *,
        run_id: str | None = None,
        profiles: set[str] | frozenset[str] | None = None,
        include_profileless: bool = True,
        evidence_kind: str | None = None,
        fields: Iterable[str] | None = None,
    ) -> list[dict[str, Any]]:
        return list(
            self.iter_rows(
                basename,
                run_id=run_id,
                profiles=profiles,
                include_profileless=include_profileless,
                evidence_kind=evidence_kind,
                fields=fields,
            )
        )

    @property
    def capabilities(self) -> Mapping[str, Any]:
        value = self.manifest.get("capabilities", {})
        return value if isinstance(value, Mapping) else {}


@dataclass(frozen=True)
class OutcomeSeries:
    label: str
    run_id: str
    rollout_best: tuple[tuple[int, float], ...]
    cumulative_best: tuple[tuple[int, float], ...]
    direction: str
    source_kind: str
    raw_score_signature: tuple[tuple[str, Any], ...] = ()
    display_metadata: tuple[tuple[str, str], ...] = ()
    source_root: Path | None = None


RAW_SCORE_SIGNATURE_FIELDS = (
    "family",
    "task_profile",
    "raw_score_provenance",
    "failure_raw_score_semantics",
    "raw_score_direction",
    "total_rollouts",
)


def _raw_score_signature(values: Mapping[str, Any], *, context: str) -> tuple[tuple[str, Any], ...]:
    signature: list[tuple[str, Any]] = []
    for field in RAW_SCORE_SIGNATURE_FIELDS:
        value = values.get(field)
        if field == "total_rollouts":
            if type(value) is not int or value <= 0:
                raise PlotError(f"{context} lacks a valid {field}")
        elif not isinstance(value, str) or not value:
            raise PlotError(f"{context} lacks a stable {field}")
        signature.append((field, value))
    return tuple(signature)


@dataclass(frozen=True)
class RenderRequest:
    command: str
    out_dir: Path
    figures: tuple[str, ...]
    config: PlotConfig
    artifacts: tuple[ArtifactData, ...]
    bindings: tuple[dict[str, Any], ...]
    renderers: Mapping[str, Callable[[], Any]]


def _finite(value: Any) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    result = float(value)
    return result if math.isfinite(result) else None


def _int(value: Any) -> int | None:
    return value if type(value) is int else None


def _first_number(row: Mapping[str, Any], *names: str) -> float | None:
    for name in names:
        result = _finite(row.get(name))
        if result is not None:
            return result
    return None


def _canonical_bytes(value: Any) -> bytes:
    return json.dumps(
        value,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=True,
        allow_nan=False,
    ).encode("utf-8")


def _display_key(label: str, config: PlotConfig) -> tuple[int, str]:
    """Apply one display order consistently to every labeled overlay.

    Some figures add a semantic suffix (for example ``"linear selected"`` or
    ``"linear · evaluated"``).  A config entry for the base display label
    still controls those overlays without making the user repeat each suffix.
    """

    for index, requested in enumerate(config.display_order):
        if label == requested or label.startswith(f"{requested} "):
            return index, label
    return len(config.display_order), label


def _ordered_labels(labels: Iterable[str], config: PlotConfig) -> list[str]:
    return sorted(set(labels), key=lambda label: _display_key(label, config))


def normalize_requested_figure_ids(
    command: str, figures: Iterable[str]
) -> tuple[str, ...]:
    """Return a unique command-owned figure set in canonical semantic order."""

    allowed = FIGURES_BY_COMMAND.get(command)
    if allowed is None:
        raise PlotError(f"unsupported plot command: {command!r}")
    requested = tuple(figures)
    unknown = sorted(set(requested) - set(allowed))
    if unknown:
        raise PlotError(f"unknown --figure IDs for {command}: {unknown!r}")
    if len(set(requested)) != len(requested):
        raise PlotError("--figure IDs must be unique")
    selected = set(requested or allowed)
    return tuple(figure_id for figure_id in allowed if figure_id in selected)


def identity_source_bindings(
    bindings: Iterable[Mapping[str, Any]],
) -> list[dict[str, Any]]:
    """Return the path-free, byte-container-free identity of plot inputs.

    The complete bindings remain in ``plot_manifest.json`` for provenance and
    integrity attestation.  Absolute raw paths and exact manifest byte hashes
    do not determine a rendered figure's semantic identity.
    """

    projected = [_identity_source_binding(binding) for binding in bindings]
    return sorted(projected, key=_canonical_bytes)


def _identity_source_binding(binding: Mapping[str, Any]) -> dict[str, Any]:
    omitted = (
        {"source_path"}
        if binding.get("source_kind") == "raw_run"
        else {"manifest_sha256"}
    )
    return {key: value for key, value in binding.items() if key not in omitted}


def canonical_source_bindings(
    bindings: Iterable[Mapping[str, Any]],
) -> list[dict[str, Any]]:
    """Canonicalize provenance rows independently of plot display order."""

    copied = [dict(binding) for binding in bindings]
    return sorted(
        copied,
        key=lambda binding: (
            _canonical_bytes(_identity_source_binding(binding)),
            _canonical_bytes(binding),
        ),
    )


def plot_artifact_id(
    *,
    command: str,
    render_config: Mapping[str, Any],
    source_bindings: Iterable[Mapping[str, Any]],
    requested_figures: Iterable[str],
    payloads: Iterable[Mapping[str, Any]],
    not_available_figures: Iterable[Mapping[str, Any]],
) -> str:
    """Content-address one complete figure leaf.

    The identity binds the normalized request as well as the actual rendered
    bytes (through payload metadata) and explicit N/A outcomes.  Provenance
    paths and source-manifest container hashes remain nongating so moving a
    verified input/output tree does not change semantic identity.
    """

    requested = normalize_requested_figure_ids(command, requested_figures)
    normalized_payloads = sorted(
        (dict(payload) for payload in payloads),
        key=lambda payload: str(payload.get("basename")),
    )
    normalized_unavailable = sorted(
        (dict(row) for row in not_available_figures),
        key=lambda row: str(row.get("figure_id")),
    )
    identity = {
        "artifact_kind": FIGURE_KINDS[command],
        "command": command,
        "not_available_figures": normalized_unavailable,
        "payloads": normalized_payloads,
        "render_config": dict(render_config),
        "requested_figures": list(requested),
        "schema_version": FIGURE_SCHEMAS[command],
        "source_bindings": identity_source_bindings(source_bindings),
        "tool_version": PLOT_TOOL_VERSION,
    }
    return "sha256:" + hashlib.sha256(_canonical_bytes(identity)).hexdigest()


def outcome_series_sha256(series: OutcomeSeries) -> str:
    """Bind a raw-run figure input to its path-independent observed values."""

    semantic_series = {
        "raw_score_signature": list(series.raw_score_signature),
        "rollout_best": list(series.rollout_best),
        "cumulative_best": list(series.cumulative_best),
    }
    return hashlib.sha256(_canonical_bytes(semantic_series)).hexdigest()


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _artifact_kind(manifest: Mapping[str, Any]) -> str | None:
    value = manifest.get("artifact_kind")
    return str(value) if isinstance(value, str) else None


def _load_artifact(path: Path, *, schema: str) -> ArtifactData:
    optional: Mapping[str, str] | None = None
    if schema == REPLAY_SOURCE_SCHEMA:
        expected = dict(replay_contract.REPLAY_SOURCE_CORE_PAYLOAD_SCHEMAS)
        optional = dict(replay_contract.REPLAY_SOURCE_PAYLOAD_SCHEMAS)
    else:
        try:
            declared_schema = artifact_common.read_json(
                path.expanduser() / artifact_common.MANIFEST_FILE
            ).get("schema_version")
        except Exception as exc:
            raise PlotError(f"cannot read artifact manifest at {path}: {exc}") from exc
        if declared_schema == artifact_common.PUCT_ONLINE_AUDIT_SCHEMA_VERSION:
            raise PlotError(
                "PUCT plotting deferred: canonical PUCT online audit v4 has no "
                "public plot capability; "
                "plotting remains fail-closed until a PUCT-specific figure contract exists"
            )
        expected = (
            ONLINE_CORE
            if schema == ONLINE_SCHEMA
            else REPLAY_AUDIT_CORE
            if schema == REPLAY_AUDIT_SCHEMA
            else None
        )
    try:
        verified = artifact_common.verify_complete_artifact(
            path,
            expected_schema=schema,
            expected_payloads=expected,
            optional_payloads=optional,
        )
    except Exception as exc:
        raise PlotError(f"invalid {schema} artifact at {path}: {exc}") from exc
    if "run_registry.json" not in verified.payloads or "summary.json" not in verified.payloads:
        raise PlotError("artifact lacks run_registry.json or summary.json")
    registry = artifact_common.read_verified_json(verified, "run_registry.json")
    summary = artifact_common.read_verified_json(verified, "summary.json")
    return ArtifactData(
        root=verified.root,
        schema=schema,
        manifest=verified.manifest,
        registry=registry,
        summary=summary,
        tables={},
        manifest_sha256=_sha256_file(verified.root / artifact_common.MANIFEST_FILE),
        verified=verified,
    )


def _load_source(path: Path) -> ArtifactData:
    return _load_artifact(path, schema=REPLAY_SOURCE_SCHEMA)


def _registered_runs(data: ArtifactData) -> dict[str, dict[str, Any]]:
    raw = data.registry.get("runs")
    if not isinstance(raw, list):
        raise PlotError("run_registry.runs must be a list")
    result: dict[str, dict[str, Any]] = {}
    labels: set[str] = set()
    for row in raw:
        if not isinstance(row, dict):
            raise PlotError("run registry rows must be objects")
        run_id, label = row.get("run_id"), row.get("label")
        if not isinstance(run_id, str) or not run_id or run_id in result:
            raise PlotError(f"invalid or duplicate run_id: {run_id!r}")
        if not isinstance(label, str) or not label or label in labels:
            raise PlotError(f"invalid or duplicate run label: {label!r}")
        result[run_id] = row
        labels.add(label)
    return result


def _profile_ids(data: ArtifactData) -> set[str]:
    raw = data.registry.get("profiles", [])
    if not isinstance(raw, list):
        raise PlotError("run_registry.profiles must be a list")
    return {str(row["profile_id"]) for row in raw if isinstance(row, dict) and isinstance(row.get("profile_id"), str)}


def _profile_labels(data: ArtifactData, profiles: Iterable[str] = ()) -> dict[str, str]:
    """Return stable human labels without using display labels as identity."""

    requested = set(profiles)
    labels: dict[str, str] = {}
    for row in data.registry.get("profiles", []):
        if not isinstance(row, Mapping):
            continue
        profile_id = row.get("profile_id")
        if not isinstance(profile_id, str):
            continue
        if requested and profile_id not in requested:
            continue
        display = row.get("display_label")
        label = display.strip() if isinstance(display, str) and display.strip() else profile_id[-12:]
        if label in labels.values():
            label = f"{label} [{profile_id[-8:]}]"
        labels[profile_id] = label
    for profile_id in requested:
        labels.setdefault(profile_id, profile_id[-12:])
    return labels


def _unique_run(data: ArtifactData, run_id: str) -> dict[str, Any]:
    runs = _registered_runs(data)
    if run_id not in runs:
        raise PlotError(f"unknown run_id {run_id!r}; available={sorted(runs)!r}")
    return runs[run_id]


def _validate_profiles(data: ArtifactData, requested: Sequence[str], *, run_id: str | None = None) -> set[str]:
    known = _profile_ids(data)
    result = set(requested)
    run_profiles: set[str] | None = None
    if run_id is not None:
        run = _unique_run(data, run_id)
        raw_run_profiles = run.get("evaluated_profile_ids", [])
        if not isinstance(raw_run_profiles, list) or any(not isinstance(profile, str) for profile in raw_run_profiles):
            raise PlotError(f"run {run_id!r} has invalid evaluated_profile_ids")
        run_profiles = set(raw_run_profiles)
    if not result:
        result = run_profiles if run_profiles is not None else known
    missing = sorted(result - known)
    if missing:
        raise PlotError(f"unknown evaluated profile IDs: {missing!r}")
    if run_profiles is not None and not result <= run_profiles:
        raise PlotError(f"profiles are not evaluated for run {run_id!r}: {sorted(result - run_profiles)!r}")
    return result


def _parse_label_path(value: str, *, option: str) -> tuple[str, Path]:
    if "=" not in value:
        raise PlotError(f"{option} must use LABEL=PATH")
    label, raw_path = value.rsplit("=", 1)
    if not label.strip() or not raw_path.strip():
        raise PlotError(f"{option} must use non-empty LABEL=PATH")
    return label.strip(), Path(raw_path.strip())


def _parse_binding(value: str, *, parts: int, option: str) -> tuple[str, ...]:
    if "=" not in value:
        raise PlotError(f"{option} must start with LABEL=")
    label, remainder = value.split("=", 1)
    values = (label.strip(), *(item.strip() for item in remainder.split("::")))
    if len(values) != parts or any(not item for item in values):
        raise PlotError(f"{option} has invalid binding shape")
    return values


def _raw_outcome(
    label: str,
    path: Path,
    *,
    total_rollouts: int,
    direction: str,
) -> OutcomeSeries:
    try:
        view = canonical_evidence.adapt_observed_outcome_run(
            path,
            total_rollouts=total_rollouts,
            direction=direction,
        )
    except canonical_evidence.EvidenceAdapterError as exc:
        raise PlotError(f"invalid raw run {label!r}: {exc}") from exc
    return OutcomeSeries(
        label=label,
        run_id=view.run_id,
        rollout_best=view.rollout_best,
        cumulative_best=view.cumulative_best,
        direction=view.direction,
        source_kind="raw_run",
        raw_score_signature=_raw_score_signature(
            dict(view.metric_identity), context=f"raw run {label!r}"
        ),
        display_metadata=view.display_metadata,
        source_root=view.source_root,
    )


def _artifact_outcome(
    label: str,
    source: ArtifactData,
    run_id: str,
    *,
    total_rollouts: int,
    direction: str,
) -> OutcomeSeries:
    run = _unique_run(source, run_id)
    manifest_direction = source.manifest.get("raw_score_direction")
    if manifest_direction not in {"minimize", "maximize"}:
        raise PlotError("portable source outcome lacks an authoritative raw-score direction")
    if manifest_direction != direction:
        raise PlotError(f"artifact raw-score direction {manifest_direction!r} conflicts with {direction!r}")
    rows = sorted(
        source.rows(
            "outcome_trajectory.jsonl",
            run_id=run_id,
            fields=(
                "run_id",
                "rollout_id",
                "direction_best_raw",
                "cumulative_direction_best_raw",
            ),
        ),
        key=lambda row: _int(row.get("rollout_id")) if _int(row.get("rollout_id")) is not None else 10**12,
    )
    if [_int(row.get("rollout_id")) for row in rows] != list(range(total_rollouts)):
        raise PlotError(f"artifact outcome rows for {run_id!r} must cover 0..{total_rollouts - 1}")
    rollout_best: list[tuple[int, float]] = []
    cumulative: list[tuple[int, float]] = []
    for row in rows:
        rollout = int(row["rollout_id"])
        step = _first_number(row, "direction_best_raw", "rollout_direction_best_raw")
        running = _first_number(row, "cumulative_direction_best_raw", "running_best_raw_score")
        if step is not None:
            rollout_best.append((rollout, step))
        if running is not None:
            cumulative.append((rollout, running))
    if not cumulative:
        raise PlotError(f"artifact run {run_id!r} has no enriched outcome values")
    return OutcomeSeries(
        label=label,
        run_id=run_id,
        rollout_best=tuple(rollout_best),
        cumulative_best=tuple(cumulative),
        direction=direction,
        source_kind="portable_replay_source",
        raw_score_signature=_raw_score_signature(
            {
                "family": run.get("family"),
                "task_profile": run.get("task_profile"),
                "model": run.get("model"),
                "baseline_semantics": run.get("baseline_semantics"),
                "raw_score_provenance": run.get("raw_score_provenance"),
                "failure_raw_score_semantics": run.get("failure_raw_score_semantics"),
                "raw_score_direction": direction,
                "total_rollouts": total_rollouts,
            },
            context=f"portable source run {run_id!r}",
        ),
        display_metadata=(
            ("model", str(run.get("model") or "unknown")),
            (
                "baseline_semantics",
                str(run.get("baseline_semantics") or "unknown"),
            ),
        ),
    )


def _validate_outcome_signatures(series: Sequence[OutcomeSeries]) -> None:
    signatures = {item.raw_score_signature for item in series}
    if len(signatures) != 1:
        raise PlotError("outcome series have incompatible task/raw-score semantics, direction, or horizon")


def _validate_unique_outcome_sources(series: Sequence[OutcomeSeries], raw_roots: Sequence[Path]) -> None:
    if len(raw_roots) != len(set(raw_roots)):
        raise PlotError("outcome series resolve to a duplicate raw audit root")
    logical_ids = [item.run_id for item in series]
    if len(logical_ids) != len(set(logical_ids)):
        raise PlotError("outcome series resolve to a duplicate logical run_id")


def _plot_reference_context(axis: Any, config: PlotConfig) -> None:
    for band in config.reference_bands:
        axis.axhspan(band.low, band.high, color=band.color, alpha=0.13, zorder=0)
    for line in config.reference_lines:
        axis.axhline(line.value, color=line.color, linestyle=(0, (5, 3)), linewidth=1.5)


def _render_outcomes(series: Sequence[OutcomeSeries], config: PlotConfig) -> Any:
    _matplotlib, plt = matplotlib_modules()
    figure = plt.figure(figsize=(config.width, config.height))
    grid = figure.add_gridspec(
        1,
        2,
        left=0.09,
        right=0.985,
        bottom=0.12,
        top=0.84,
        width_ratios=(3.8, 1.2),
        wspace=0.14,
    )
    axis = figure.add_subplot(grid[0, 0])
    summary_axis = figure.add_subplot(grid[0, 1])
    summary_axis.set_axis_off()
    all_steps = sorted({step for item in series for step, _ in item.cumulative_best})
    set_log_step_axis(axis, all_steps)
    _plot_reference_context(axis, config)
    ordered = sorted(
        series,
        key=lambda item: _display_key(item.label, config),
    )
    first_reached_notes: list[tuple[str, str, int | None]] = []
    best_notes: list[tuple[str, str, float, int]] = []
    plotted_values: list[float] = []
    for index, item in enumerate(ordered):
        color = config.palette[index % len(config.palette)]
        raw_x = [math.log2(step + 1.0) for step, _ in item.rollout_best]
        raw_y = [value for _, value in item.rollout_best]
        best_x = [math.log2(step + 1.0) for step, _ in item.cumulative_best]
        best_y = [value for _, value in item.cumulative_best]
        plotted_values.extend(raw_y)
        plotted_values.extend(best_y)
        axis.scatter(raw_x, raw_y, s=15, alpha=0.23, color=color, marker="o", linewidths=0)
        axis.step(best_x, best_y, where="post", color=color, linewidth=2.2, label=item.label)
        best_value = min(best_y) if item.direction == "minimize" else max(best_y)
        best_index = best_y.index(best_value)
        axis.scatter([best_x[best_index]], [best_value], s=43, facecolor="white", edgecolor=color, linewidth=1.8, zorder=4)
        best_notes.append(
            (
                item.label,
                color,
                best_value,
                item.cumulative_best[best_index][0],
            )
        )
        for reference in config.reference_lines:
            reached = next(
                ((step, value) for step, value in item.cumulative_best if (value <= reference.value if item.direction == "minimize" else value >= reference.value)),
                None,
            )
            first_reached_notes.append((item.label, reference.label, reached[0] if reached is not None else None))
    plotted_values.extend(line.value for line in config.reference_lines)
    for band in config.reference_bands:
        plotted_values.extend((band.low, band.high))
    set_precise_numeric_y_axis(axis, plotted_values)
    axis.set_ylabel("Raw score (direction-best)")
    figure.suptitle(
        "Observed raw-score trajectory",
        x=0.02,
        y=0.975,
        ha="left",
        fontsize=14,
        weight="bold",
    )
    figure.text(
        0.02,
        0.925,
        "Markers: rollout-best; solid step line: best-so-far. Source execution only.",
        fontsize=8.5,
        color="#4b5563",
    )
    summary_axis.set_title("Series summary", loc="left", fontsize=10.5, weight="bold", pad=5)
    series_count = max(1, len(best_notes))
    reference_count = len(config.reference_lines) + len(config.reference_bands)
    reach_count = len(first_reached_notes)
    line_budget = max(7, series_count * 2 + reference_count + reach_count + 3)
    line_step = min(0.085, 0.84 / line_budget)
    summary_font = max(6.4, min(8.2, 55.0 / line_budget))
    y = 0.96
    for label, color, best_value, best_step in best_notes:
        summary_axis.plot(
            [0.0, 0.08],
            [y, y],
            transform=summary_axis.transAxes,
            color=color,
            linewidth=2.4,
            clip_on=False,
        )
        summary_axis.text(
            0.11,
            y,
            label,
            transform=summary_axis.transAxes,
            va="center",
            fontsize=summary_font + 0.5,
            weight="bold",
            color=color,
        )
        y -= line_step
        summary_axis.text(
            0.11,
            y,
            f"best={best_value:.10f} @ step {best_step}",
            transform=summary_axis.transAxes,
            va="center",
            fontsize=summary_font,
            color="#374151",
        )
        y -= line_step * 1.25
    if config.reference_lines or config.reference_bands:
        summary_axis.plot(
            [0.0, 1.0],
            [y, y],
            transform=summary_axis.transAxes,
            color="#e5e7eb",
            linewidth=0.9,
        )
        y -= line_step
        summary_axis.text(
            0.0,
            y,
            "Reference",
            transform=summary_axis.transAxes,
            va="center",
            fontsize=summary_font + 0.5,
            weight="bold",
            color="#111827",
        )
        y -= line_step
    for reference in config.reference_lines:
        summary_axis.text(
            0.0,
            y,
            f"{reference.label}: {reference.value:.10f}",
            transform=summary_axis.transAxes,
            va="center",
            fontsize=summary_font,
            color=reference.color,
        )
        y -= line_step
    for band in config.reference_bands:
        summary_axis.text(
            0.0,
            y,
            f"{band.label}: {band.low:.10f}-{band.high:.10f}",
            transform=summary_axis.transAxes,
            va="center",
            fontsize=summary_font,
            color=band.color,
        )
        y -= line_step
    for label, reference_label, reached_step in first_reached_notes:
        status = f"first @ step {reached_step}" if reached_step is not None else "not reached"
        summary_axis.text(
            0.0,
            y,
            textwrap.fill(f"{label}: {reference_label} {status}", width=31),
            transform=summary_axis.transAxes,
            va="center",
            fontsize=summary_font,
            color="#374151",
        )
        y -= line_step
    if config.tail_inset_start is not None:
        start = config.tail_inset_start
        end = config.tail_inset_end if config.tail_inset_end is not None else max(all_steps)
        inset = axis.inset_axes([0.53, 0.57, 0.44, 0.37])
        inset.set_facecolor("white")
        inset.patch.set_alpha(0.96)
        inset_steps: list[int] = []
        for index, item in enumerate(ordered):
            points = [(step, value) for step, value in item.cumulative_best if start <= step <= end]
            if points:
                color = config.palette[index % len(config.palette)]
                inset_steps.extend(step for step, _ in points)
                inset.step(
                    [math.log2(step + 1.0) for step, _ in points],
                    [value for _, value in points],
                    where="post",
                    color=color,
                    linewidth=1.5,
                )
        if inset_steps:
            set_log_step_axis(inset, inset_steps)
            inset_values = [value for item in ordered for step, value in item.cumulative_best if start <= step <= end]
            set_precise_numeric_y_axis(inset, inset_values)
            inset.set_title(f"Tail: steps {start}-{end}", fontsize=8, pad=4)
            inset.tick_params(labelsize=7)
    return figure


def _series_by_rollout(
    rows: Sequence[dict[str, Any]],
    metric: str,
    *,
    run_id: str | None = None,
    profiles: set[str] | None = None,
    profile_labels: Mapping[str, str] | None = None,
) -> dict[str, list[tuple[int, float]]]:
    buckets: dict[tuple[str, int], list[float]] = defaultdict(list)
    for row in rows:
        if run_id is not None and row.get("run_id") != run_id:
            continue
        profile = row.get("evaluated_profile_id")
        if profiles is not None and profile is not None and profile not in profiles:
            continue
        rollout, value = _int(row.get("rollout_id")), _finite(row.get(metric))
        if rollout is None or value is None:
            continue
        label = (profile_labels or {}).get(profile, profile[-12:]) if isinstance(profile, str) else "source"
        buckets[(label, rollout)].append(value)
    output: dict[str, list[tuple[int, float]]] = defaultdict(list)
    for (label, rollout), values in sorted(buckets.items()):
        output[label].append((rollout, sum(values) / len(values)))
    return dict(output)


def _allocation_metric_rows(
    data: ArtifactData,
    *,
    run_id: str,
    profiles: set[str] | frozenset[str] | None = None,
) -> list[dict[str, Any]]:
    """Return allocator-specific rows with one shared diagnostic gain field."""

    rows: list[dict[str, Any]] = []
    for basename, allocation_type, gain_field in (
        (artifact_common.MAX_ROLLOUT_FILE, "max", "actual_max_gain"),
    ):
        for source in data.iter_rows(
            basename,
            run_id=run_id,
            profiles=profiles,
        ):
            row = dict(source)
            row["actual_allocator_gain"] = row.get(gain_field)
            row["actual_allocator_type"] = allocation_type
            rows.append(row)
    return rows


def _mechanism_lines(
    title: str,
    rows: Sequence[dict[str, Any]],
    metrics: Sequence[str],
    config: PlotConfig,
    *,
    run_id: str | None = None,
    profiles: set[str] | None = None,
    profile_labels: Mapping[str, str] | None = None,
    smooth: bool = True,
    subtitle: str | None = None,
) -> Any:
    _matplotlib, plt = matplotlib_modules()
    available: list[tuple[str, dict[str, list[tuple[int, float]]]]] = []
    for metric in metrics:
        series = _series_by_rollout(
            rows,
            metric,
            run_id=run_id,
            profiles=profiles,
            profile_labels=profile_labels,
        )
        if series:
            available.append((metric, series))
    if not available:
        return NotAvailable("required metric columns are absent from this complete artifact")
    figure, axes = plt.subplots(
        len(available),
        1,
        figsize=(config.width, max(config.height, 2.5 * len(available))),
        sharex=True,
        constrained_layout=True,
        squeeze=False,
    )
    for metric_index, (metric, series) in enumerate(available):
        axis = axes[metric_index][0]
        all_steps = sorted({step for values in series.values() for step, _ in values})
        for index, label in enumerate(_ordered_labels(series, config)):
            points = series[label]
            color = config.palette[index % len(config.palette)]
            steps = [step for step, _ in points]
            values = [value for _, value in points]
            x = [math.log2(step + 1.0) for step in steps]
            if smooth and config.smoothing_window > 1:
                axis.plot(x, values, color=color, linewidth=0.75, alpha=0.20)
                smooth_values = rolling_mean(values, config.smoothing_window)
                axis.plot(x, smooth_values, color=color, linewidth=2.0, label=label)
            else:
                axis.plot(x, values, color=color, linewidth=1.9, label=label)
        set_log_step_axis(axis, all_steps)
        axis.set_ylabel(metric.replace("_", " "))
        if len(series) > 1:
            axis.legend(loc="best", ncol=min(3, len(series)), fontsize=7.5)
    figure.suptitle(title, x=0.01, ha="left", fontsize=14, weight="bold")
    if subtitle:
        figure.text(0.01, 0.965, subtitle, fontsize=8.5, color="#4b5563")
    return figure


def _quality_composition(rows: Sequence[dict[str, Any]], config: PlotConfig, *, run_id: str) -> Any:
    branch_fields = (
        "source_quality_branch_fractions",
        "candidate_pool_quality_branch_fractions",
        "topm_quality_branch_fractions",
        "selected_quality_branch_fractions",
    )
    snapshots: dict[tuple[str, int], dict[str, float]] = {}
    for row in rows:
        if row.get("run_id") != run_id or _int(row.get("rollout_id")) is None:
            continue
        rollout = int(row["rollout_id"])
        for field_name in branch_fields:
            raw = row.get(field_name)
            if isinstance(raw, Mapping):
                stage = field_name.split("_quality_")[0]
                fractions: dict[str, float] = {}
                for branch, value in sorted(raw.items()):
                    number = _finite(value)
                    if number is not None:
                        if number < 0.0 or number > 1.0:
                            raise PlotError(f"{field_name} contains a fraction outside [0,1]")
                        fractions[str(branch)] = number
                if not fractions:
                    continue
                if not math.isclose(sum(fractions.values()), 1.0, rel_tol=0.0, abs_tol=1e-12):
                    raise PlotError(f"{field_name} fractions do not sum to one")
                key = (stage, rollout)
                previous = snapshots.get(key)
                if previous is not None and previous != fractions:
                    raise PlotError(f"conflicting {stage} branch fractions at rollout {rollout}; scope/profile rows cannot be pooled")
                # Exact duplicates can arise when a source/candidate-pool snapshot is
                # attested beside more than one evaluated profile.  It is one
                # observation, not another temporal replicate.
                snapshots[key] = fractions
    if not snapshots:
        return NotAvailable("selection_sets does not publish branch-fraction mappings for this run")
    _matplotlib, plt = matplotlib_modules()
    stages = [
        stage
        for stage in ("source", "candidate_pool", "topm", "selected")
        if any(key[0] == stage for key in snapshots)
    ]
    figure, axes = plt.subplots(
        len(stages),
        1,
        figsize=(config.width, max(config.height, 2.5 * len(stages))),
        sharex=True,
        constrained_layout=True,
        squeeze=False,
    )
    for stage_index, stage in enumerate(stages):
        axis = axes[stage_index][0]
        steps = sorted(rollout for snapshot_stage, rollout in snapshots if snapshot_stage == stage)
        branches = _ordered_labels(
            {branch for rollout in steps for branch in snapshots[(stage, rollout)]},
            config,
        )
        for branch_index, branch in enumerate(branches):
            values = [snapshots[(stage, step)].get(branch, 0.0) for step in steps]
            x = [math.log2(step + 1.0) for step in steps]
            color = config.palette[branch_index % len(config.palette)]
            axis.plot(x, values, color=color, linewidth=0.7, alpha=0.20)
            axis.plot(
                x,
                rolling_mean(values, config.smoothing_window),
                color=color,
                linewidth=2,
                label=branch,
            )
        set_log_step_axis(axis, steps)
        axis.set_ylim(-0.02, 1.02)
        axis.set_ylabel(f"{stage} fraction")
        axis.set_title(
            {
                "source": "Source archive",
                "candidate_pool": "Candidate pool",
                "topm": "Top-M pool",
                "selected": "Selected parents",
            }[stage]
        )
        axis.legend(loc="best", ncol=min(4, len(branches)), fontsize=7.5)
    figure.suptitle("Quality evidence composition", x=0.01, ha="left", fontsize=14, weight="bold")
    return figure


def _quality_distribution(rows: Sequence[dict[str, Any]], config: PlotConfig, *, run_id: str) -> Any:
    """Render source/candidate-pool/selected q distributions.

    The table already contains per-rollout summaries.  Each scope gets its own
    panel so quantiles and branch composition remain readable for one run.
    """

    filtered = [row for row in rows if row.get("run_id") == run_id]
    scopes = [
        scope
        for scope in ("source", "candidate_pool", "topm_pool", "selected")
        if any(row.get("scope") == scope for row in filtered)
    ]
    if not scopes:
        return NotAvailable("quality_distribution rows are unavailable for this run")
    _matplotlib, plt = matplotlib_modules()
    figure, axes = plt.subplots(
        len(scopes),
        1,
        figsize=(config.width, max(config.height, 2.6 * len(scopes))),
        sharex=True,
        constrained_layout=True,
        squeeze=False,
    )
    metrics = ("q_median", "q_p75", "q_p90", "q_max")
    for scope_index, scope in enumerate(scopes):
        axis = axes[scope_index][0]
        scope_rows = [row for row in filtered if row.get("scope") == scope and row.get("quality_branch") == "all"]
        steps = sorted(int(row["rollout_id"]) for row in scope_rows if _int(row.get("rollout_id")) is not None)
        for metric_index, metric in enumerate(metrics):
            points = [(int(row["rollout_id"]), float(row[metric])) for row in scope_rows if _int(row.get("rollout_id")) is not None and _finite(row.get(metric)) is not None]
            if not points:
                continue
            color = config.palette[metric_index % len(config.palette)]
            x = [math.log2(step + 1.0) for step, _ in points]
            values = [value for _, value in points]
            axis.plot(x, values, color=color, linewidth=0.75, alpha=0.2)
            axis.plot(
                x,
                rolling_mean(values, config.smoothing_window),
                color=color,
                linewidth=2,
                label=metric.removeprefix("q_"),
            )
        set_log_step_axis(axis, steps)
        axis.set_ylabel(f"{scope} q")
        axis.legend(loc="best", ncol=4, fontsize=7.5)
    figure.suptitle(
        "Canonical q distribution",
        x=0.01,
        ha="left",
        fontsize=14,
        weight="bold",
    )
    return figure


def _tree_growth(rows: Sequence[dict[str, Any]], config: PlotConfig, *, run_id: str, replay: bool) -> Any:
    title = "Historical source tree structure" if replay else "Archive tree growth"
    normalized = []
    for row in rows:
        item = dict(row)
        # Replay-source v3 names frozen snapshot counts directly; current
        # online audits also persist cross-rollout growth counters. Normalize
        # those distinct current contracts without inventing growth evidence.
        item.setdefault("archive_node_count", item.get("archive_candidate_count"))
        item.setdefault("archive_edge_count", item.get("tree_edge_count"))
        normalized.append(item)
    return _mechanism_lines(
        title,
        normalized,
        (
            "archive_node_count",
            "archive_edge_count",
            "new_node_count",
            "cumulative_node_count",
        ),
        config,
        run_id=run_id,
        subtitle=("Observed historical source tree; replay policies do not change tree growth." if replay else "One run only. Counts describe genealogy, not semantic coverage."),
    )


def _tree_depth_branch_leaf(rows: Sequence[dict[str, Any]], config: PlotConfig, *, run_id: str) -> Any:
    return _mechanism_lines(
        "Tree depth, branching, and leaves",
        rows,
        (
            "mean_historical_depth",
            "max_historical_depth",
            "mean_branching_factor",
            "leaf_count",
            "internal_node_count",
        ),
        config,
        run_id=run_id,
        subtitle="Virtual-root bootstrap edges are excluded from branching-factor metrics.",
    )


def _historical_tree_structure(
    rows: Sequence[dict[str, Any]], config: PlotConfig, *, run_id: str
) -> Any:
    """Show all frozen-source structural surfaces without mixing units."""

    normalized: list[dict[str, Any]] = []
    for row in rows:
        if row.get("run_id") != run_id:
            continue
        item = dict(row)
        item.setdefault("archive_node_count", item.get("archive_candidate_count"))
        item.setdefault("archive_edge_count", item.get("tree_edge_count"))
        item.setdefault(
            "mean_branching_factor",
            item.get("mean_branching_factor_excluding_bootstrap"),
        )
        item.setdefault(
            "max_branching_factor",
            item.get("max_branching_factor_excluding_bootstrap"),
        )
        item.setdefault("leaf_count", item.get("archive_snapshot_leaf_count"))
        item.setdefault(
            "internal_node_count", item.get("archive_snapshot_internal_count")
        )
        item.setdefault(
            "observed_genealogy_leaf_count", item.get("genealogy_leaf_count")
        )
        item.setdefault(
            "observed_genealogy_internal_node_count",
            item.get("genealogy_internal_count"),
        )
        normalized.append(item)
    if not normalized:
        return NotAvailable("historical source tree metrics are unavailable")

    _matplotlib, plt = matplotlib_modules()
    figure, axes = plt.subplots(
        3,
        2,
        figsize=(max(config.width, 12.0), max(config.height, 9.0)),
        constrained_layout=True,
    )
    flat = list(axes.flat)

    def panel(
        axis: Any,
        metrics: Sequence[str],
        *,
        title: str,
        ylabel: str,
    ) -> bool:
        any_values = False
        all_steps: list[int] = []
        for metric_index, metric in enumerate(metrics):
            buckets: dict[int, list[float]] = defaultdict(list)
            for row in normalized:
                rollout = _int(row.get("rollout_id"))
                value = _finite(row.get(metric))
                if rollout is not None and value is not None:
                    buckets[rollout].append(value)
            points = [
                (rollout, sum(values) / len(values))
                for rollout, values in sorted(buckets.items())
                if values
            ]
            if not points:
                continue
            any_values = True
            steps = [rollout for rollout, _value in points]
            values = [value for _rollout, value in points]
            all_steps.extend(steps)
            x = [math.log2(step + 1.0) for step in steps]
            color = config.palette[metric_index % len(config.palette)]
            axis.plot(x, values, color=color, linewidth=0.75, alpha=0.20)
            axis.plot(
                x,
                rolling_mean(values, config.smoothing_window),
                color=color,
                linewidth=1.9,
                label=metric.replace("_", " "),
            )
        if not any_values:
            axis.set_axis_off()
            axis.text(0.5, 0.5, f"{title.lower()} unavailable", ha="center")
            return False
        set_log_step_axis(axis, all_steps)
        axis.set_ylabel(ylabel)
        axis.set_title(title)
        axis.legend(loc="best", fontsize=7.5)
        return True

    panel(
        flat[0],
        ("archive_node_count", "archive_edge_count"),
        title="Observed archive size",
        ylabel="Nodes / edges",
    )
    panel(
        flat[1],
        ("new_node_count", "cumulative_node_count"),
        title="Observed tree growth",
        ylabel="Node count",
    )
    panel(
        flat[2],
        ("mean_historical_depth", "max_historical_depth"),
        title="Historical genealogy depth",
        ylabel="Depth",
    )
    panel(
        flat[3],
        ("mean_branching_factor", "max_branching_factor"),
        title="Branching factor",
        ylabel="Children per internal node",
    )
    panel(
        flat[4],
        (
            "leaf_count",
            "internal_node_count",
            "observed_genealogy_leaf_count",
            "observed_genealogy_internal_node_count",
        ),
        title="Leaf / internal composition",
        ylabel="Node count",
    )
    flat[5].set_axis_off()
    flat[5].text(
        0.03,
        0.92,
        "Frozen observed archive\n\n"
        "Depth, branching, and leaf status describe genealogy only.\n"
        "Virtual-root bootstrap edges are excluded from branching-factor aggregates.\n"
        "Replay policies do not change any panel in this figure.",
        va="top",
        fontsize=9,
        color="#374151",
    )
    figure.suptitle(
        "Historical source tree structure",
        x=0.01,
        ha="left",
        fontsize=14,
        weight="bold",
    )
    return figure


def _candidate_position(
    rows: Sequence[dict[str, Any]],
    config: PlotConfig,
    *,
    run_id: str,
    profiles: set[str] | None = None,
    profile_labels: Mapping[str, str] | None = None,
    replay: bool = False,
) -> Any:
    filtered = [row for row in rows if row.get("run_id") == run_id and (profiles is None or row.get("evaluated_profile_id") in profiles)]
    archive_percentile_by_row: dict[int, float] = {}
    rows_by_snapshot: dict[tuple[Any, Any, Any], list[dict[str, Any]]] = defaultdict(list)
    for row in filtered:
        rows_by_snapshot[
            (
                row.get("rollout_id"),
                row.get("attempt_uuid"),
                row.get("selection_batch_id"),
            )
        ].append(row)
    for snapshot_rows in rows_by_snapshot.values():
        ordered = sorted(
            ((archive_index, str(row.get("candidate_state_id")), row) for row in snapshot_rows if (archive_index := _int(row.get("archive_index"))) is not None),
            key=lambda item: (item[0], item[1]),
        )
        for ordinal, (_archive_index, _state_id, row) in enumerate(ordered):
            persisted = _finite(row.get("archive_position_percentile"))
            archive_percentile_by_row[id(row)] = persisted if persisted is not None else ordinal / (len(ordered) - 1) if len(ordered) > 1 else 0.0

    points: dict[tuple[str, str | None], list[tuple[float, float, float | None, float | None]]] = defaultdict(list)
    for row in filtered:
        depth = _first_number(row, "historical_depth", "genealogy_depth")
        rank = _first_number(row, "canonical_source_rank", "source_rank")
        if depth is None or rank is None:
            continue
        selected = row.get("selected_slot") is not None or row.get("selector_slot") is not None or row.get("is_selected") is True
        in_pool = row.get("in_candidate_pool") is True or row.get("in_canonical_candidate_pool") is True or row.get("canonical_pool_rank") is not None or row.get("pool_rank") is not None
        stages = (
            ("selected",)
            if replay
            else (
                "source",
                *(("Candidate pool",) if in_pool else ()),
                *(("selected",) if selected else ()),
            )
        )
        profile = row.get("evaluated_profile_id")
        label = (profile_labels or {}).get(profile, str(profile)[-12:]) if replay and isinstance(profile, str) else None
        archive_index = _finite(row.get("archive_index"))
        archive_percentile = archive_percentile_by_row.get(id(row))
        for stage in stages:
            points[(stage, label)].append((rank, depth, archive_index, archive_percentile))
    title = "Replayed selected-parent tree position" if replay else "Candidate-pool and selected-parent position"
    if not points:
        return NotAvailable("candidate depth/rank fields are unavailable")
    _matplotlib, plt = matplotlib_modules()
    figure, axes = plt.subplots(
        1,
        3,
        figsize=(max(config.width, 14.0), config.height),
        constrained_layout=True,
    )
    stage_order = {"source": 0, "Candidate pool": 1, "selected": 2}
    ordered_groups = sorted(
        points.items(),
        key=lambda item: (
            stage_order[item[0][0]],
            _display_key(item[0][1] or "", config),
        ),
    )
    all_ranks: list[int] = []
    any_archive_index = False
    any_archive_percentile = False
    for index, ((stage, profile_label), stage_points) in enumerate(ordered_groups):
        if not stage_points:
            continue
        stride = max(1, len(stage_points) // 3000)
        all_ranks.extend(int(rank) for rank, _depth, _archive_index, _archive_percentile in stage_points if rank > 0 and rank.is_integer())
        label_text = f"{profile_label} · {stage}" if profile_label else stage
        style = {
            "s": 10 if stage != "selected" else 24,
            "alpha": (
                0.18
                if stage == "source"
                else 0.48
                if stage == "Candidate pool"
                else 0.82
            ),
            "color": config.palette[index % len(config.palette)],
            "label": label_text,
            "linewidths": 0,
        }
        sampled = stage_points[::stride]
        axes[0].scatter(
            [point[0] for point in sampled],
            [point[1] for point in sampled],
            **style,
        )
        archive_points = [point for point in sampled if point[2] is not None]
        if archive_points:
            any_archive_index = True
            axes[1].scatter(
                [point[2] for point in archive_points],
                [point[1] for point in archive_points],
                **style,
            )
        percentile_points = [point for point in sampled if point[3] is not None]
        if percentile_points:
            any_archive_percentile = True
            axes[2].scatter(
                [point[3] for point in percentile_points],
                [point[1] for point in percentile_points],
                **style,
            )
    set_integer_rank_axis(axes[0], all_ranks)
    axes[0].set_xlabel("Canonical source rank (base-2 scale)")
    axes[0].set_ylabel("Historical genealogy depth")
    axes[0].set_title("Source rank × genealogy depth")
    if any_archive_index:
        axes[1].set_xlabel("Archived candidate index")
        axes[1].set_ylabel("Historical genealogy depth")
        axes[1].set_title("Archive index × genealogy depth")
    else:
        axes[1].set_axis_off()
        axes[1].text(0.5, 0.5, "archive index unavailable", ha="center")
    if any_archive_percentile:
        axes[2].set_xlim(-0.02, 1.02)
        axes[2].set_xlabel("Archive-position percentile\n(ordinal by archive_index within rollout)")
        axes[2].set_ylabel("Historical genealogy depth")
        axes[2].set_title("Archive percentile × genealogy depth")
    else:
        axes[2].set_axis_off()
        axes[2].text(0.5, 0.5, "archive percentile unavailable", ha="center")
    for axis in axes:
        if axis.axison:
            axis.grid(True, alpha=0.9)
            axis.legend(loc="best", fontsize=7.5)
    figure.suptitle(title, x=0.01, ha="left", fontsize=14, weight="bold")
    if replay:
        axes[0].text(
            0,
            1.01,
            "Frozen observed archive; profile overlays change selected locations only, not tree growth.",
            transform=axes[0].transAxes,
            fontsize=8.5,
            color="#4b5563",
        )
    return figure


def _canonical_path(row: Mapping[str, Any]) -> list[str] | None:
    raw = row.get("historical_lineage_path")
    if not isinstance(raw, list) or not raw or any(not isinstance(item, str) or not item for item in raw):
        return None
    if PROBLEM_ROOT_ID in raw:
        raise PlotError("historical_lineage_path must not persist the virtual problem root")
    return [PROBLEM_ROOT_ID, *raw]


def _tree_snapshot(
    rows: Sequence[dict[str, Any]],
    config: PlotConfig,
    *,
    run_id: str,
    replay: bool,
    overlay_rows: Sequence[dict[str, Any]] = (),
    profile_labels: Mapping[str, str] | None = None,
    best_lineage_rows: Sequence[dict[str, Any]] = (),
) -> Any:
    paths = [path for row in rows if row.get("run_id") == run_id if (path := _canonical_path(row))]
    title = "Historical source tree snapshot" if replay else "Archive genealogy snapshot"
    if not paths:
        return NotAvailable("complete historical_lineage_path evidence is unavailable for this run")
    # Prefer the final observed archive snapshot when rollout IDs are present.
    final_rollout = max((_int(row.get("rollout_id")) for row in rows if row.get("run_id") == run_id and _int(row.get("rollout_id")) is not None), default=None)
    if final_rollout is not None:
        final_paths = [path for row in rows if row.get("run_id") == run_id and row.get("rollout_id") == final_rollout and (path := _canonical_path(row))]
        if final_paths:
            paths = final_paths
    node_paths: dict[str, list[str]] = {}
    node_archive_index: dict[str, int] = {}
    edges: set[tuple[str, str]] = set()
    selected_groups: dict[str, set[str]] = defaultdict(set)
    pool_nodes: set[str] = set()
    initial_nodes: set[str] = set()
    for row in rows:
        if row.get("run_id") != run_id:
            continue
        path = _canonical_path(row)
        if path is None or (final_rollout is not None and row.get("rollout_id") != final_rollout):
            continue
        if len(path) >= 2:
            initial_nodes.add(path[1])
        archive_index = _int(row.get("archive_index"))
        candidate_id = row.get("candidate_state_id")
        if archive_index is not None and isinstance(candidate_id, str):
            previous_index = node_archive_index.get(candidate_id)
            node_archive_index[candidate_id] = (
                archive_index
                if previous_index is None
                else min(previous_index, archive_index)
            )
        for index, node in enumerate(path):
            prefix = path[: index + 1]
            previous_path = node_paths.get(node)
            if previous_path is not None and previous_path != prefix:
                raise PlotError(
                    "one genealogy state appears under multiple parent paths"
                )
            node_paths[node] = prefix
        edges.update(zip(path, path[1:], strict=False))
        if not replay:
            if row.get("selected_slot") is not None or row.get("selector_slot") is not None or row.get("is_selected") is True:
                selected_groups["actual selected"].add(path[-1])
            elif row.get("in_candidate_pool") is True or row.get("in_canonical_candidate_pool") is True or row.get("canonical_pool_rank") is not None:
                pool_nodes.add(path[-1])
    if replay:
        for row in overlay_rows:
            if row.get("run_id") != run_id or (final_rollout is not None and row.get("rollout_id") != final_rollout):
                continue
            state_id = row.get("candidate_state_id")
            profile = row.get("evaluated_profile_id")
            if not isinstance(state_id, str) or state_id not in node_paths:
                raise PlotError("replay snapshot overlay state is absent from frozen source tree")
            label = (profile_labels or {}).get(profile, profile[-12:]) if isinstance(profile, str) else "evaluated selection"
            selected_groups[f"{label} selected"].add(state_id)
    best_lineage_nodes = {state_id for row in best_lineage_rows if row.get("run_id") == run_id for state_id in row.get("selected_final_lineage_state_ids", []) if isinstance(state_id, str) and state_id in node_paths}
    # Lay out the actual hierarchy, not a hash cloud.  Children follow the
    # earliest archived descendant (then state ID), and internal nodes sit at
    # the mean x-coordinate of their descendant leaves.
    children: dict[str, set[str]] = defaultdict(set)
    for parent, child in edges:
        children[parent].add(child)

    subtree_archive_key: dict[str, tuple[int, str]] = {}

    def archive_key(node: str) -> tuple[int, str]:
        cached = subtree_archive_key.get(node)
        if cached is not None:
            return cached
        own = node_archive_index.get(node)
        descendants = [archive_key(child) for child in children.get(node, ())]
        candidates = [
            *(([(own, node)]) if own is not None else []),
            *descendants,
        ]
        result = min(candidates) if candidates else (2**63 - 1, node)
        subtree_archive_key[node] = result
        return result

    leaf_ordinal = 0
    x_by_node: dict[str, float] = {}

    def assign_x(node: str) -> float:
        nonlocal leaf_ordinal
        ordered_children = sorted(
            children.get(node, ()), key=lambda child: (archive_key(child), child)
        )
        if not ordered_children:
            result = float(leaf_ordinal)
            leaf_ordinal += 1
        else:
            child_positions = [assign_x(child) for child in ordered_children]
            result = sum(child_positions) / len(child_positions)
        x_by_node[node] = result
        return result

    assign_x(PROBLEM_ROOT_ID)

    focus_nodes = set(best_lineage_nodes)
    for nodes in selected_groups.values():
        focus_nodes.update(nodes)
    focus_edges: set[tuple[str, str]] = set()
    for node in list(focus_nodes):
        path = node_paths[node]
        focus_nodes.update(path)
        focus_edges.update(zip(path, path[1:], strict=False))
    bootstrap_edges = {edge for edge in edges if edge[0] == PROBLEM_ROOT_ID}
    required_edges = focus_edges | bootstrap_edges
    background_edges = sorted(edges - required_edges)
    background_limit = TREE_SNAPSHOT_BACKGROUND_EDGE_LIMIT
    stride = max(1, math.ceil(len(background_edges) / background_limit))
    sampled_background = background_edges[::stride]
    displayed_edges = sorted(required_edges | set(sampled_background))
    sampled = len(sampled_background) < len(background_edges)
    displayed_nodes = {PROBLEM_ROOT_ID, *initial_nodes, *focus_nodes}
    for parent, child in displayed_edges:
        displayed_nodes.update((parent, child))

    _matplotlib, plt = matplotlib_modules()
    figure, axis = plt.subplots(figsize=(config.width, config.height))
    figure.subplots_adjust(left=0.09, right=0.985, bottom=0.11, top=0.84)
    max_depth = max(len(path) - 1 for path in node_paths.values())

    def xy(node: str) -> tuple[float, float]:
        path = node_paths[node]
        depth = len(path) - 1
        return x_by_node[node], -float(depth)

    for parent, child in displayed_edges:
        if parent not in node_paths or child not in node_paths:
            continue
        x1, y1 = xy(parent)
        x2, y2 = xy(child)
        bootstrap = parent == PROBLEM_ROOT_ID
        axis.plot(
            [x1, x2],
            [y1, y2],
            color="#9ca3af" if bootstrap else "#cbd5e1",
            linewidth=0.8,
            linestyle="--" if bootstrap else "-",
            alpha=0.75,
            zorder=1,
        )
    all_selected = set().union(*selected_groups.values()) if selected_groups else set()
    for kind, nodes, color, size, zorder in (
        ("genealogy", displayed_nodes - initial_nodes - pool_nodes - all_selected - {PROBLEM_ROOT_ID}, "#cbd5e1", 6, 2),
        ("Candidate pool", pool_nodes - all_selected, "#60a5fa", 17, 3),
        ("bootstrap", initial_nodes - all_selected, "#64748b", 14, 4),
        ("virtual root", {PROBLEM_ROOT_ID}, "#7030a0", 70, 7),
    ):
        if not nodes:
            continue
        coordinates = [xy(node) for node in nodes if node in node_paths]
        axis.scatter(
            [point[0] for point in coordinates],
            [point[1] for point in coordinates],
            s=size,
            color=color,
            alpha=0.82,
            label=kind,
            linewidths=0,
            zorder=zorder,
        )
    for index, label in enumerate(_ordered_labels(selected_groups, config)):
        nodes = selected_groups[label]
        coordinates = [xy(node) for node in sorted(nodes)]
        axis.scatter(
            [point[0] for point in coordinates],
            [point[1] for point in coordinates],
            s=40 + index * 8,
            facecolors="none",
            edgecolors=config.palette[index % len(config.palette)],
            marker=("o", "s", "D", "^", "v")[index % 5],
            linewidths=1.7,
            label=label,
            zorder=6,
        )
    if best_lineage_nodes:
        coordinates = [xy(node) for node in sorted(best_lineage_nodes)]
        axis.scatter(
            [point[0] for point in coordinates],
            [point[1] for point in coordinates],
            s=54,
            color="#f59e0b",
            marker="*",
            linewidths=0.5,
            edgecolors="#92400e",
            label="retrospective future-best lineage selection",
            zorder=8,
        )
    axis.set_xlabel("Deterministic genealogy leaf order (archive position, then state ID)")
    axis.set_ylabel("Genealogy depth")
    axis.legend(loc="best", ncol=2)
    axis.grid(False)
    figure.suptitle(
        title,
        x=0.02,
        y=0.975,
        ha="left",
        fontsize=14,
        weight="bold",
    )
    figure.text(
        0.02,
        0.925,
        (
            (f"One virtual root; neutral bootstrap nodes; max depth={max_depth}; evaluated-policy markers only; replay policies do not change this frozen tree." if replay else f"One virtual root; neutral bootstrap nodes; max depth={max_depth}; bootstrap identities are structural only.")
            + (
                f" Background edges shown {len(sampled_background)}/{len(background_edges)}; all bootstrap and selected/retrospective paths are retained."
                if sampled
                else " All observed edges are shown."
            )
        ),
        fontsize=8,
        color="#4b5563",
    )
    return figure


def _genealogy_structure(
    rows: Sequence[dict[str, Any]],
    config: PlotConfig,
    *,
    run_id: str,
    replay: bool,
    profile_labels: Mapping[str, str] | None = None,
) -> Any:
    """Compare evaluated selections with the quality Top-K tree baseline.

    Replay persists an identical quality baseline beside every evaluated
    profile so that each profile is independently auditable.  The plot
    deliberately de-duplicates that baseline instead of treating copies as
    extra structural observations.
    """

    filtered = [row for row in rows if row.get("run_id") == run_id]
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    baseline_seen: set[tuple[Any, ...]] = set()
    for row in filtered:
        kind = row.get("evidence_kind")
        profile = row.get("evaluated_profile_id")
        if isinstance(kind, str) and "quality_topk_genealogy_baseline" in kind:
            dedup = (
                row.get("rollout_id"),
                row.get("attempt_uuid"),
                row.get("selection_batch_id"),
                row.get("left_slot"),
                row.get("right_slot"),
                row.get("left_candidate_state_id"),
                row.get("right_candidate_state_id"),
                row.get("genealogy_relation"),
                row.get("genealogy_distance"),
            )
            if dedup in baseline_seen:
                continue
            baseline_seen.add(dedup)
            label = "quality Top-K baseline"
        elif isinstance(kind, str) and "evaluated_genealogy" in kind:
            profile_label = (profile_labels or {}).get(profile, str(profile)[-12:]) if isinstance(profile, str) else "actual selector"
            label = f"{profile_label} · evaluated"
        else:
            raise PlotError("genealogy row has no supported evidence_kind")
        grouped[label].append(row)
    if not grouped:
        return NotAvailable("genealogy relation/distance rows are unavailable")

    relations_by_group: dict[str, Counter[str]] = {}
    distances_by_group: dict[str, list[float]] = {}
    distance_by_rollout: dict[str, dict[int, list[float]]] = {}
    for label, group_rows in grouped.items():
        relations: Counter[str] = Counter()
        distances: list[float] = []
        rollout_buckets: dict[int, list[float]] = defaultdict(list)
        for row in group_rows:
            relation = row.get("genealogy_relation") or row.get("relation")
            if isinstance(relation, str):
                relations[relation] += 1
            distance = _first_number(row, "genealogy_distance", "distance")
            rollout = _int(row.get("rollout_id"))
            if distance is not None:
                distances.append(distance)
                if rollout is not None:
                    rollout_buckets[rollout].append(distance)
        relations_by_group[label] = relations
        distances_by_group[label] = distances
        distance_by_rollout[label] = rollout_buckets
    if not any(relations_by_group.values()) and not any(distances_by_group.values()):
        return NotAvailable("genealogy relation/distance rows are unavailable")

    _matplotlib, plt = matplotlib_modules()
    figure, axes = plt.subplots(
        1,
        3,
        figsize=(max(config.width, 12.0), config.height),
        constrained_layout=True,
    )
    group_labels = _ordered_labels(grouped, config)
    relation_labels = sorted({relation for counts in relations_by_group.values() for relation in counts})
    if relation_labels:
        width = 0.8 / max(1, len(group_labels))
        centers = list(range(len(relation_labels)))
        for group_index, label in enumerate(group_labels):
            counts = relations_by_group[label]
            denominator = sum(counts.values())
            fractions = [counts[relation] / denominator for relation in relation_labels]
            offset = (group_index - (len(group_labels) - 1) / 2) * width
            axes[0].bar(
                [center + offset for center in centers],
                fractions,
                width=width,
                color=config.palette[group_index % len(config.palette)],
                alpha=0.84,
                label=label,
            )
        axes[0].set_xticks(centers, relation_labels, rotation=28, ha="right")
        axes[0].set_ylim(0, 1.02)
        axes[0].set_ylabel("Fraction of selected pairs")
        axes[0].set_title("Genealogy relation")
        axes[0].legend(loc="best", fontsize=7.5)
    else:
        axes[0].set_axis_off()

    has_distance = False
    for group_index, label in enumerate(group_labels):
        distances = sorted(distances_by_group[label])
        if not distances:
            continue
        has_distance = True
        axes[1].step(
            distances,
            [(index + 1) / len(distances) for index in range(len(distances))],
            where="post",
            color=config.palette[group_index % len(config.palette)],
            linewidth=2,
            label=label,
        )
    if has_distance:
        axes[1].set_xlabel("Genealogy tree distance")
        axes[1].set_ylabel("Empirical cumulative fraction")
        axes[1].set_ylim(0, 1.02)
        axes[1].set_title("Distance distribution")
        axes[1].legend(loc="best", fontsize=7.5)
        axes[1].grid(True)
    else:
        axes[1].set_axis_off()

    all_steps: list[int] = []
    for group_index, label in enumerate(group_labels):
        points = [(rollout, sum(values) / len(values)) for rollout, values in sorted(distance_by_rollout[label].items()) if values]
        if not points:
            continue
        steps = [rollout for rollout, _value in points]
        values = [value for _rollout, value in points]
        all_steps.extend(steps)
        x = [math.log2(step + 1.0) for step in steps]
        color = config.palette[group_index % len(config.palette)]
        axes[2].plot(x, values, color=color, linewidth=0.75, alpha=0.20)
        axes[2].plot(
            x,
            rolling_mean(values, config.smoothing_window),
            color=color,
            linewidth=2,
            label=label,
        )
    if all_steps:
        set_log_step_axis(axes[2], all_steps)
        axes[2].set_ylabel("Mean pairwise genealogy distance")
        axes[2].set_title("Distance over rollout")
        axes[2].legend(loc="best", fontsize=7.5)
    else:
        axes[2].set_axis_off()

    title = "Replayed selected genealogy structure" if replay else "Selected-parent genealogy structure"
    figure.suptitle(title, x=0.01, ha="left", fontsize=14, weight="bold")
    figure.text(
        0.01,
        0.965,
        ("Frozen observed archive; LCA and distance describe genealogy only. The quality Top-K baseline is de-duplicated across replay profiles." if replay else "LCA and distance describe genealogy only; they are not semantic coverage metrics."),
        fontsize=8.5,
        color="#4b5563",
    )
    return figure


def _table_scatter(
    title: str,
    rows: Sequence[dict[str, Any]],
    config: PlotConfig,
    *,
    run_id: str,
    x_names: Sequence[str],
    y_names: Sequence[str],
    x_label: str,
    y_label: str,
) -> Any:
    points: list[tuple[float, float]] = []
    for row in rows:
        if row.get("run_id") != run_id:
            continue
        x = _first_number(row, *x_names)
        y = _first_number(row, *y_names)
        if x is not None and y is not None:
            points.append((x, y))
    if not points:
        return NotAvailable("the required optional capability is not present")
    _matplotlib, plt = matplotlib_modules()
    figure, axis = plt.subplots(figsize=(config.width, config.height), constrained_layout=True)
    stride = max(1, len(points) // 4000)
    axis.scatter(
        [x for x, _ in points[::stride]],
        [y for _, y in points[::stride]],
        color=config.palette[0],
        alpha=0.35,
        s=13,
        linewidths=0,
    )
    axis.set_xlabel(x_label)
    axis.set_ylabel(y_label)
    axis.set_title(title)
    axis.grid(True)
    return figure


def _parent_bundle_outcomes_figure(
    rows: Sequence[dict[str, Any]], config: PlotConfig, *, run_id: str
) -> Any:
    """Keep reward, raw-score, and bundle-completeness semantics separate."""

    filtered = [row for row in rows if row.get("run_id") == run_id]
    if not filtered:
        return NotAvailable("parent-bundle evidence is unavailable")
    _matplotlib, plt = matplotlib_modules()
    figure, axes = plt.subplots(
        1,
        3,
        figsize=(max(config.width, 13.0), config.height),
        constrained_layout=True,
    )

    reward_rows = [
        (row, q_value, reward)
        for row in filtered
        if (q_value := _first_number(row, "q_dft", "canonical_q", "parent_q"))
        is not None
        and (reward := _finite(row.get("sampler_reward_mean"))) is not None
    ]
    raw_rows = [
        (row, q_value, raw_mean)
        for row in filtered
        if (q_value := _first_number(row, "q_dft", "canonical_q", "parent_q"))
        is not None
        and (raw_mean := _finite(row.get("raw_score_mean"))) is not None
    ]
    branches = _ordered_labels(
        {
            str(row.get("quality_branch") or "unknown")
            for row, _q_value, _outcome in (*reward_rows, *raw_rows)
        },
        config,
    )

    def scatter_ranges(
        axis: Any,
        observations: Sequence[tuple[dict[str, Any], float, float]],
        *,
        low_field: str,
        high_field: str,
        ylabel: str,
        title: str,
    ) -> None:
        for branch_index, branch in enumerate(branches):
            branch_rows = [
                item
                for item in observations
                if str(item[0].get("quality_branch") or "unknown") == branch
            ]
            if not branch_rows:
                continue
            color = config.palette[branch_index % len(config.palette)]
            for row, q_value, _center in branch_rows:
                low = _finite(row.get(low_field))
                high = _finite(row.get(high_field))
                if low is not None and high is not None:
                    axis.vlines(q_value, min(low, high), max(low, high), color=color, alpha=0.16, linewidth=0.8)
            axis.scatter(
                [q_value for _row, q_value, _center in branch_rows],
                [center for _row, _q_value, center in branch_rows],
                color=color,
                alpha=0.46,
                s=17,
                linewidths=0,
                label=branch.replace("_", " "),
            )
        if observations:
            axis.set_xlabel("Canonical parent q")
            axis.set_ylabel(ylabel)
            axis.set_title(title)
            axis.grid(True)
            axis.legend(loc="best", fontsize=7.5)
        else:
            axis.set_axis_off()
            axis.text(0.5, 0.5, f"{ylabel.lower()} unavailable", ha="center")

    scatter_ranges(
        axes[0],
        reward_rows,
        low_field="sampler_reward_min",
        high_field="sampler_reward_max",
        ylabel="Observed sampler reward",
        title="Parent q vs reward mean (range shown)",
    )
    scatter_ranges(
        axes[1],
        raw_rows,
        low_field="raw_score_min",
        high_field="raw_score_max",
        ylabel="Observed raw score",
        title="Parent q vs raw-score mean (range shown)",
    )

    by_rollout: dict[int, list[dict[str, Any]]] = defaultdict(list)
    for row in filtered:
        rollout = _int(row.get("rollout_id"))
        if rollout is not None:
            by_rollout[rollout].append(row)
    steps = sorted(by_rollout)
    completeness: list[float] = []
    finite_child_fraction: list[float] = []
    infra_fraction: list[float] = []
    for rollout in steps:
        cohort = by_rollout[rollout]
        completeness.append(
            sum(row.get("bundle_complete") is True for row in cohort) / len(cohort)
        )
        expected = sum(
            value
            for row in cohort
            if (value := _int(row.get("expected_child_count"))) is not None
        )
        finite_children = sum(
            value
            for row in cohort
            if (value := _int(row.get("finite_reward_count"))) is not None
        )
        infra_children = sum(
            value
            for row in cohort
            if (value := _int(row.get("infra_error_count"))) is not None
        )
        finite_child_fraction.append(finite_children / expected if expected else 0.0)
        infra_fraction.append(infra_children / expected if expected else 0.0)
    if steps:
        x = [math.log2(step + 1.0) for step in steps]
        for index, (label, values) in enumerate(
            (
                ("complete bundles", completeness),
                ("finite-reward children", finite_child_fraction),
                ("infra-error children", infra_fraction),
            )
        ):
            axes[2].plot(
                x,
                values,
                color=config.palette[index % len(config.palette)],
                linewidth=1.8,
                label=label,
            )
        set_log_step_axis(axes[2], steps)
        axes[2].set_ylim(-0.02, 1.02)
        axes[2].set_ylabel("Fraction per rollout")
        axes[2].set_title("Bundle evidence completeness")
        axes[2].legend(loc="best", fontsize=7.5)
    else:
        axes[2].set_axis_off()
        axes[2].text(0.5, 0.5, "rollout identity unavailable", ha="center")
    figure.suptitle("Parent bundle outcomes", x=0.01, ha="left", fontsize=14, weight="bold")
    figure.text(
        0.01,
        0.965,
        "Reward and raw score use separate axes; every point is an observed, selection-conditioned parent bundle.",
        fontsize=8.5,
        color="#4b5563",
    )
    return figure


def _frontier_prior_sensitivity_figure(
    rows: Sequence[dict[str, Any]], config: PlotConfig, *, run_id: str
) -> Any:
    """Render ranking sensitivity without implying counterfactual execution."""

    observations: list[tuple[int | None, float, float, float]] = []
    for row in rows:
        if row.get("run_id") != run_id:
            continue
        prior = _first_number(
            row, "frontier_prior_c_test", "frontier_prior_c", "prior_c"
        )
        overlap = _finite(row.get("set_overlap_count"))
        actual = row.get("actual_selected_state_ids")
        hypothetical = row.get("hypothetical_quality_topk_state_ids")
        denominator = (
            len(actual)
            if isinstance(actual, list) and actual
            else len(hypothetical)
            if isinstance(hypothetical, list) and hypothetical
            else None
        )
        if prior is None or overlap is None or denominator is None:
            continue
        observations.append(
            (_int(row.get("rollout_id")), prior, overlap, overlap / denominator)
        )
    if not observations:
        return NotAvailable("frontier-prior sensitivity evidence is unavailable")

    _matplotlib, plt = matplotlib_modules()
    figure, axes = plt.subplots(
        1,
        3,
        figsize=(max(config.width, 13.0), config.height),
        constrained_layout=True,
    )
    priors = sorted({prior for _rollout, prior, _overlap, _fraction in observations})
    for axis, value_index, ylabel, title in (
        (axes[0], 2, "Selected-set overlap count", "Overlap count by prior"),
        (axes[1], 3, "Selected-set overlap fraction", "Overlap fraction by prior"),
    ):
        for prior_index, prior in enumerate(priors):
            values = [row[value_index] for row in observations if row[1] == prior]
            axis.scatter(
                [prior] * len(values),
                values,
                color=config.palette[prior_index % len(config.palette)],
                alpha=0.22,
                s=15,
                linewidths=0,
            )
            axis.scatter(
                [prior],
                [sum(values) / len(values)],
                color=config.palette[prior_index % len(config.palette)],
                edgecolor="#111827",
                linewidth=0.6,
                s=48,
                zorder=4,
            )
        axis.set_xlabel("Tested frontier prior c")
        axis.set_ylabel(ylabel)
        axis.set_title(title)
        axis.grid(True)
    axes[1].set_ylim(-0.02, 1.02)

    all_steps: list[int] = []
    for prior_index, prior in enumerate(priors):
        points = sorted(
            (rollout, fraction)
            for rollout, candidate_prior, _overlap, fraction in observations
            if candidate_prior == prior and rollout is not None
        )
        if not points:
            continue
        all_steps.extend(rollout for rollout, _fraction in points)
        x = [math.log2(rollout + 1.0) for rollout, _fraction in points]
        values = [fraction for _rollout, fraction in points]
        color = config.palette[prior_index % len(config.palette)]
        axes[2].plot(x, values, color=color, alpha=0.20, linewidth=0.75)
        axes[2].plot(
            x,
            rolling_mean(values, config.smoothing_window),
            color=color,
            linewidth=1.8,
            label=f"c={prior:g}",
        )
    if all_steps:
        set_log_step_axis(axes[2], all_steps)
        axes[2].set_ylim(-0.02, 1.02)
        axes[2].set_ylabel("Selected-set overlap fraction")
        axes[2].set_title("Sensitivity over source rollout")
        axes[2].legend(loc="best", fontsize=7.5)
    else:
        axes[2].set_axis_off()
        axes[2].text(0.5, 0.5, "rollout identity unavailable", ha="center")
    figure.suptitle("Frontier-prior ranking sensitivity", x=0.01, ha="left", fontsize=14, weight="bold")
    figure.text(
        0.01,
        0.965,
        "Hypothetical quality ranking only; this is not a counterfactual allocation, tree-growth, or outcome estimate.",
        fontsize=8.5,
        color="#4b5563",
    )
    return figure


def _candidate_fate_figure(rows: Sequence[dict[str, Any]], config: PlotConfig, *, run_id: str) -> Any:
    filtered = [row for row in rows if row.get("run_id") == run_id]
    if not filtered:
        return NotAvailable("candidate-fate evidence is unavailable")
    _matplotlib, plt = matplotlib_modules()
    figure, axes = plt.subplots(
        2,
        3,
        figsize=(max(config.width, 14.0), max(config.height, 8.0)),
        constrained_layout=True,
    )
    flat = list(axes.flat)

    ranks = sorted({rank for row in filtered if (rank := _int(row.get("source_rank"))) is not None})
    if ranks:
        rate_rows: list[tuple[int, float, float, int]] = []
        for rank in ranks:
            cohort = [row for row in filtered if _int(row.get("source_rank")) == rank]
            rate_rows.append(
                (
                    rank,
                    sum(row.get("later_selected") is True for row in cohort) / len(cohort),
                    sum(row.get("lookahead_censored") is True for row in cohort) / len(cohort),
                    len(cohort),
                )
            )
        flat[0].plot(
            [rank for rank, _rate, _censor, _count in rate_rows],
            [rate for _rank, rate, _censor, _count in rate_rows],
            marker="o",
            linewidth=1.8,
            color=config.palette[0],
            label="later-selection rate",
        )
        flat[0].plot(
            [rank for rank, _rate, _censor, _count in rate_rows],
            [censor for _rank, _rate, censor, _count in rate_rows],
            marker="o",
            linewidth=1.8,
            color=config.palette[1],
            label="right-censoring rate",
        )
        set_integer_rank_axis(flat[0], ranks)
        flat[0].set_ylim(-0.02, 1.02)
        flat[0].set_ylabel("Candidate fraction")
        flat[0].set_title("Fate rate by source rank")
        flat[0].legend(loc="best", fontsize=7.5)
        flat[0].grid(True)
    else:
        flat[0].set_axis_off()
        flat[0].text(0.5, 0.5, "source rank unavailable", ha="center")

    rollout_ids = sorted({rollout for row in filtered if (rollout := _int(row.get("rollout_id"))) is not None})
    if rollout_ids:
        rollout_rates: list[tuple[int, float, float]] = []
        for rollout in rollout_ids:
            cohort = [row for row in filtered if _int(row.get("rollout_id")) == rollout]
            rollout_rates.append(
                (
                    rollout,
                    sum(row.get("later_selected") is True for row in cohort) / len(cohort),
                    sum(row.get("lookahead_censored") is True for row in cohort) / len(cohort),
                )
            )
        positions = set_log_step_axis(flat[1], rollout_ids)
        for metric_index, (label, color) in enumerate(
            (
                ("later-selection rate", config.palette[0]),
                ("right-censoring rate", config.palette[1]),
            ),
            start=1,
        ):
            values = [row[metric_index] for row in rollout_rates]
            flat[1].plot(
                positions,
                values,
                color=color,
                alpha=0.25,
                linewidth=0.9,
            )
            flat[1].plot(
                positions,
                rolling_mean(values, config.smoothing_window),
                color=color,
                linewidth=2,
                label=label,
            )
        flat[1].set_ylim(-0.02, 1.02)
        flat[1].set_ylabel("Candidate fraction")
        flat[1].set_title("Fate rate by source rollout")
        flat[1].legend(loc="best", fontsize=7.5)
    else:
        flat[1].set_axis_off()

    realized = [row for row in filtered if row.get("later_selected") is True]
    delay_points = [
        (rank, delay)
        for row in realized
        if (rank := _int(row.get("source_rank"))) is not None
        and (
            delay := _first_number(
                row,
                "selection_delay_rollouts",
                "selection_delay",
            )
        )
        is not None
    ]
    if delay_points:
        flat[2].scatter(
            [rank for rank, _delay in delay_points],
            [delay for _rank, delay in delay_points],
            color=config.palette[2],
            alpha=0.45,
            s=16,
            linewidths=0,
        )
        set_integer_rank_axis(flat[2], [rank for rank, _delay in delay_points])
        flat[2].set_xlabel("Canonical source rank")
        flat[2].set_ylabel("Rollouts until first later selection")
        flat[2].set_title("Selection delay (realized only)")
        flat[2].grid(True)
    else:
        flat[2].set_axis_off()
        flat[2].text(0.5, 0.5, "no realized later selections", ha="center")

    raw_points = [
        (rank, outcome)
        for row in realized
        if (rank := _int(row.get("source_rank"))) is not None
        and (outcome := _finite(row.get("later_bundle_direction_best_raw"))) is not None
    ]
    if raw_points:
        flat[3].scatter(
            [rank for rank, _outcome in raw_points],
            [outcome for _rank, outcome in raw_points],
            color=config.palette[3],
            alpha=0.45,
            s=16,
            linewidths=0,
        )
        set_integer_rank_axis(flat[3], [rank for rank, _outcome in raw_points])
        flat[3].set_xlabel("Canonical source rank")
        flat[3].set_ylabel("Later selected bundle direction-best raw")
        flat[3].set_title("Observed raw score (realized only)")
        flat[3].grid(True)
    else:
        flat[3].set_axis_off()
        flat[3].text(0.5, 0.5, "realized raw-score outcome unavailable", ha="center")

    reward_points = [
        (rank, reward)
        for row in realized
        if (rank := _int(row.get("source_rank"))) is not None
        and (reward := _finite(row.get("later_bundle_sampler_reward_max"))) is not None
    ]
    if reward_points:
        flat[4].scatter(
            [rank for rank, _reward in reward_points],
            [reward for _rank, reward in reward_points],
            color=config.palette[4 % len(config.palette)],
            alpha=0.45,
            s=16,
            linewidths=0,
        )
        set_integer_rank_axis(flat[4], [rank for rank, _reward in reward_points])
        flat[4].set_xlabel("Canonical source rank")
        flat[4].set_ylabel("Later selected bundle sampler-reward max")
        flat[4].set_title("Observed sampler reward (realized only)")
        flat[4].grid(True)
    else:
        flat[4].set_axis_off()
        flat[4].text(0.5, 0.5, "realized sampler reward unavailable", ha="center")

    false_count = sum(row.get("later_selected") is False for row in filtered)
    censored_count = sum(row.get("lookahead_censored") is True for row in filtered)
    flat[5].bar(
        ["later selected", "not later selected", "right censored"],
        [len(realized), false_count, censored_count],
        color=(config.palette[0], config.palette[1], config.palette[2]),
    )
    flat[5].set_ylabel("Candidate rows")
    flat[5].set_title("Cohort accounting")
    flat[5].tick_params(axis="x", rotation=18)
    figure.suptitle(
        "Later-selected candidate fate",
        x=0.01,
        ha="left",
        fontsize=14,
        weight="bold",
    )
    figure.text(
        0.01,
        0.965,
        (f"All {len(filtered)} K+1..M cohort rows retained: later-selected={len(realized)}, not-later-selected={false_count}, right-censored={censored_count}. Outcome panels are realized-only and selection-conditioned."),
        fontsize=8.3,
        color="#4b5563",
    )
    return figure


def _subtree_outcome_decay_figure(rows: Sequence[dict[str, Any]], config: PlotConfig, *, run_id: str) -> Any:
    filtered = [row for row in rows if row.get("run_id") == run_id]
    if not filtered:
        return NotAvailable("subtree-outcome evidence is unavailable")
    threshold_rows = [row for row in filtered if row.get("threshold_basis_available") is True and _int(row.get("threshold_index")) is not None and _finite(row.get("threshold")) is not None]
    if not threshold_rows:
        return NotAvailable("subtree crossing basis is unavailable; no crossing rates were inferred")
    threshold_index = min(int(row["threshold_index"]) for row in threshold_rows)
    primary = [row for row in threshold_rows if _int(row.get("threshold_index")) == threshold_index]
    threshold_values = {float(row["threshold"]) for row in primary}
    threshold_sources = {str(row.get("threshold_source")) for row in primary}
    if len(threshold_values) != 1 or threshold_sources != {"configured_raw_score_threshold"}:
        raise PlotError("subtree primary threshold evidence is internally inconsistent")

    depths = sorted({depth for row in primary if (depth := _int(row.get("subtree_depth"))) is not None})
    _matplotlib, plt = matplotlib_modules()
    from matplotlib.colors import Normalize

    figure, axes = plt.subplots(
        1,
        3,
        figsize=(max(config.width, 14.0), config.height),
        constrained_layout=False,
    )
    figure.subplots_adjust(left=0.075, right=0.985, bottom=0.15, top=0.80, wspace=0.28)

    def position_bin(position: int) -> int:
        # 1, 2, 3-4, 5-8, ... preserves early behavior while pooling the
        # sparse long tail that made the former per-position lines unreadable.
        return 0 if position <= 1 else int(math.ceil(math.log2(position)))

    valid_positions = [position for row in primary if (position := _int(row.get("position_in_subtree"))) is not None and position >= 1]
    if not depths or not valid_positions:
        return NotAvailable("subtree depth/position evidence is unavailable")
    bin_ids = list(range(max(position_bin(position) for position in valid_positions) + 1))
    bin_labels = ["1" if bin_id == 0 else ("2" if bin_id == 1 else f"{2 ** (bin_id - 1) + 1}-{2**bin_id}") for bin_id in bin_ids]

    def heatmap_values(field: str, *, boolean: bool) -> list[list[float]]:
        buckets: dict[tuple[int, int], list[float]] = defaultdict(list)
        for row in primary:
            depth = _int(row.get("subtree_depth"))
            position = _int(row.get("position_in_subtree"))
            if depth is None or position is None or position < 1:
                continue
            value = row.get(field)
            if boolean:
                if not isinstance(value, bool):
                    continue
                number = 1.0 if value else 0.0
            else:
                number = _finite(value)
                if number is None:
                    continue
            buckets[(depth, position_bin(position))].append(number)
        return [[(sum(values) / len(values) if (values := buckets.get((depth, bin_id))) else math.nan) for bin_id in bin_ids] for depth in depths]

    panels = (
        (
            heatmap_values("new_subtree_best", boolean=True),
            "New-subtree-best rate",
            "Blues",
            Normalize(vmin=0.0, vmax=1.0),
            "rate",
        ),
        (
            heatmap_values("new_crossing", boolean=True),
            "First threshold-crossing rate",
            "Oranges",
            Normalize(vmin=0.0, vmax=1.0),
            "rate",
        ),
        (
            heatmap_values("delta_subtree_best_improvement", boolean=False),
            "New-best improvement magnitude",
            "Greens",
            None,
            "mean positive improvement",
        ),
    )
    for axis, (matrix, title, cmap, normalizer, colorbar_label) in zip(axes, panels, strict=True):
        finite_values = [value for row_values in matrix for value in row_values if math.isfinite(value)]
        if not finite_values:
            axis.set_axis_off()
            axis.text(0.5, 0.5, "no observed values", ha="center", va="center")
            axis.set_title(title)
            continue
        if normalizer is None:
            high = max(finite_values)
            normalizer = Normalize(vmin=0.0, vmax=high if high > 0 else 1.0)
        image = axis.imshow(
            matrix,
            aspect="auto",
            origin="lower",
            interpolation="nearest",
            cmap=plt.get_cmap(cmap).with_extremes(bad="#d1d5db"),
            norm=normalizer,
        )
        axis.set_xticks(range(len(bin_labels)), bin_labels, rotation=45, ha="right")
        axis.set_yticks(range(len(depths)), [str(depth) for depth in depths])
        axis.set_xlabel("Position bin within subtree")
        axis.set_ylabel("Canonical genealogy depth")
        axis.set_title(title)
        colorbar = figure.colorbar(image, ax=axis, fraction=0.046, pad=0.035)
        colorbar.set_label(colorbar_label)
    threshold = next(iter(threshold_values))
    crossing_true = sum(row.get("new_crossing") is True for row in primary)
    crossing_known = sum(isinstance(row.get("new_crossing"), bool) for row in primary)
    if crossing_known and crossing_true == 0 and axes[1].axison:
        axes[1].text(
            0.5,
            0.5,
            f"0 observed crossings\n(0/{crossing_known})",
            transform=axes[1].transAxes,
            ha="center",
            va="center",
            fontsize=10,
            weight="bold",
            color="#7c2d12",
            bbox={
                "facecolor": "white",
                "edgecolor": "#fed7aa",
                "alpha": 0.92,
                "boxstyle": "round,pad=0.35",
            },
        )
    figure.suptitle(
        "Observed subtree outcome decay",
        x=0.01,
        y=0.975,
        ha="left",
        fontsize=14,
        weight="bold",
    )
    figure.text(
        0.01,
        0.915,
        (f"Primary configured raw-score threshold[{threshold_index}]={threshold:.10g}; observed first crossings={crossing_true}/{crossing_known}. Columns use base-2 position bins; blank cells have no observations. Selection-conditioned and descriptive, not causal."),
        fontsize=8.3,
        color="#4b5563",
    )
    return figure


def _profile_scatter(
    title: str,
    rows: Sequence[dict[str, Any]],
    config: PlotConfig,
    *,
    run_id: str,
    x_name: str,
    y_name: str,
    x_label: str,
    y_label: str,
    profile_labels: Mapping[str, str],
    subtitle: str,
) -> Any:
    points: dict[str, list[tuple[float, float]]] = defaultdict(list)
    for row in rows:
        if row.get("run_id") != run_id:
            continue
        profile = row.get("evaluated_profile_id")
        if not isinstance(profile, str):
            continue
        x, y = _finite(row.get(x_name)), _finite(row.get(y_name))
        if x is not None and y is not None:
            points[profile_labels.get(profile, profile[-12:])].append((x, y))
    if not points:
        return NotAvailable("no selected replay profile publishes both requested actual metrics")
    _matplotlib, plt = matplotlib_modules()
    figure, axis = plt.subplots(figsize=(config.width, config.height), constrained_layout=True)
    for index, label in enumerate(_ordered_labels(points, config)):
        values = points[label]
        stride = max(1, len(values) // 4000)
        axis.scatter(
            [x for x, _y in values[::stride]],
            [y for _x, y in values[::stride]],
            color=config.palette[index % len(config.palette)],
            alpha=0.46,
            s=18,
            linewidths=0,
            label=label,
        )
    axis.set_xlabel(x_label)
    axis.set_ylabel(y_label)
    axis.set_title(title)
    axis.grid(True)
    axis.legend(loc="best")
    absent = sorted(set(profile_labels.values()) - set(points))
    axis.text(
        0,
        1.01,
        subtitle + (" Ranked/non-applicable profiles: " + ", ".join(absent) + "." if absent else ""),
        transform=axis.transAxes,
        fontsize=8.5,
        color="#4b5563",
    )
    return figure


def _quality_outcome_calibration_figure(
    rows: Sequence[dict[str, Any]],
    summary_rows: Sequence[dict[str, Any]],
    config: PlotConfig,
    *,
    run_id: str,
) -> Any:
    filtered = [row for row in rows if row.get("run_id") == run_id]
    observations = [(row, q_value, outcome) for row in filtered if (q_value := _finite(row.get("q_dft"))) is not None and (outcome := _finite(row.get("sampler_reward_mean"))) is not None]
    if not observations:
        return NotAvailable("quality/outcome calibration evidence is unavailable")
    _matplotlib, plt = matplotlib_modules()
    figure, axes = plt.subplots(
        1,
        3,
        figsize=(max(config.width, 12.0), config.height),
        constrained_layout=True,
    )
    branches = _ordered_labels(
        {
            str(row.get("quality_branch") or "unknown")
            for row, _q_value, _outcome in observations
        },
        config,
    )
    by_branch: dict[str, list[tuple[dict[str, Any], float, float]]] = {branch: [item for item in observations if str(item[0].get("quality_branch") or "unknown") == branch] for branch in branches}
    for index, branch in enumerate(branches):
        values = by_branch[branch]
        axes[0].scatter(
            [q_value for _row, q_value, _outcome in values],
            [outcome for _row, _q_value, outcome in values],
            color=config.palette[index % len(config.palette)],
            alpha=0.38,
            s=16,
            linewidths=0,
            label=branch.replace("_", " "),
        )
    axes[0].set_xlabel("Selected canonical q")
    axes[0].set_ylabel("Observed sampler reward mean")
    axes[0].set_title("Selected q vs observed outcome")
    axes[0].legend(loc="best", fontsize=7.5)
    axes[0].grid(True)

    exact_points = [(count, outcome, str(row.get("quality_branch") or "unknown")) for row, _q_value, outcome in observations if (count := _int(row.get("exact_evidence_count"))) is not None and count >= 0]
    if exact_points:
        for index, branch in enumerate(branches):
            values = [point for point in exact_points if point[2] == branch]
            if not values:
                continue
            axes[1].scatter(
                [math.log2(count + 1.0) for count, _outcome, _branch in values],
                [outcome for _count, outcome, _branch in values],
                color=config.palette[index % len(config.palette)],
                alpha=0.24,
                s=13,
                linewidths=0,
            )
        exact_means: dict[int, list[float]] = defaultdict(list)
        for count, outcome, _branch in exact_points:
            exact_means[count].append(outcome)
        counts = sorted(exact_means)
        exact_summary = {int(row["group_value"]): float(row["mean_outcome"]) for row in summary_rows if row.get("run_id") == run_id and row.get("calibration_group") == "exact_count" and type(row.get("group_value")) is int and _finite(row.get("mean_outcome")) is not None}
        exact_curve = {count: exact_summary.get(count, sum(exact_means[count]) / len(exact_means[count])) for count in counts}
        axes[1].plot(
            [math.log2(count + 1.0) for count in counts],
            [exact_curve[count] for count in counts],
            color="#111827",
            marker="o",
            linewidth=2,
            label="exact-count group mean",
        )
        ticks, labels = integer_log_ticks(counts)
        axes[1].set_xticks(ticks, labels)
        axes[1].set_xlabel("Exact evidence count (log2(count+1))")
        axes[1].set_ylabel("Observed sampler reward mean")
        axes[1].set_title("Exact-count calibration")
        axes[1].legend(loc="best", fontsize=7.5)
        axes[1].grid(True)
    else:
        axes[1].set_axis_off()
        axes[1].text(0.5, 0.5, "exact-evidence count unavailable", ha="center")

    summaries = [row for row in summary_rows if row.get("run_id") == run_id and isinstance(row.get("quality_branch"), str) and _finite(row.get("mean_prediction")) is not None and _finite(row.get("mean_outcome")) is not None]
    if not summaries:
        summaries = []
        for branch, values in by_branch.items():
            summaries.append(
                {
                    "quality_branch": branch,
                    "mean_prediction": sum(q_value for _row, q_value, _outcome in values) / len(values),
                    "mean_outcome": sum(outcome for _row, _q_value, outcome in values) / len(values),
                    "record_count": len(values),
                }
            )
    branch_summaries = [row for row in summaries if row.get("calibration_group") in {None, "quality_branch"}]
    if not branch_summaries:
        branch_summaries = []
        for branch, values in by_branch.items():
            branch_summaries.append(
                {
                    "quality_branch": branch,
                    "mean_prediction": sum(q_value for _row, q_value, _outcome in values) / len(values),
                    "mean_outcome": sum(outcome for _row, _q_value, outcome in values) / len(values),
                    "record_count": len(values),
                }
            )
    summary_values = [
        (
            str(row["quality_branch"]),
            float(row["mean_prediction"]),
            float(row["mean_outcome"]),
            _int(row.get("record_count")),
        )
        for row in branch_summaries
        if row.get("quality_branch") != "all"
    ] or [
        (
            str(row["quality_branch"]),
            float(row["mean_prediction"]),
            float(row["mean_outcome"]),
            _int(row.get("record_count")),
        )
        for row in branch_summaries
    ]
    if summary_values:
        for index, (branch, prediction, outcome, count) in enumerate(summary_values):
            axes[2].scatter(
                [prediction],
                [outcome],
                color=config.palette[index % len(config.palette)],
                s=42,
                label=f"{branch.replace('_', ' ')} (n={count if count is not None else '?'})",
            )
        extent = [value for _branch, prediction, outcome, _count in summary_values for value in (prediction, outcome)]
        axes[2].plot(
            [min(extent), max(extent)],
            [min(extent), max(extent)],
            color="#6b7280",
            linestyle="--",
            linewidth=1,
        )
        axes[2].set_xlabel("Branch mean canonical q")
        axes[2].set_ylabel("Branch mean sampler reward")
        axes[2].set_title("Quality-branch calibration")
        axes[2].legend(loc="best", fontsize=7.5)
        axes[2].grid(True)
    else:
        axes[2].set_axis_off()
    figure.suptitle(
        "Quality and exact-evidence outcome calibration",
        x=0.01,
        ha="left",
        fontsize=14,
        weight="bold",
    )
    figure.text(
        0.01,
        0.965,
        "Observed after selection; calibration is selection-conditioned and is not a causal performance estimate.",
        fontsize=8.5,
        color="#4b5563",
    )
    return figure


def _first_exact_reselection_figure(rows: Sequence[dict[str, Any]], config: PlotConfig, *, run_id: str) -> Any:
    filtered = [row for row in rows if row.get("run_id") == run_id]
    if not filtered:
        return NotAvailable("first-exact/reselection evidence is unavailable")
    _matplotlib, plt = matplotlib_modules()
    figure, axes = plt.subplots(
        1,
        3,
        figsize=(max(config.width, 12.0), config.height),
        constrained_layout=True,
    )

    exact_points = [(first, following, delta) for row in filtered if (first := _finite(row.get("first_exact_tail_mean"))) is not None and (following := _finite(row.get("next_exact_tail_mean"))) is not None for delta in [_finite(row.get("first_to_next_exact_delta"))]]
    exact_censored = sum(row.get("next_exact_observation_censored") is True for row in filtered)
    if exact_points:
        axes[0].scatter(
            [first for first, _following, _delta in exact_points],
            [following for _first, following, _delta in exact_points],
            color=config.palette[0],
            alpha=0.5,
            s=19,
            linewidths=0,
        )
        extent = [value for first, following, _delta in exact_points for value in (first, following)]
        axes[0].plot(
            [min(extent), max(extent)],
            [min(extent), max(extent)],
            color="#6b7280",
            linestyle="--",
            linewidth=1,
        )
        deltas = [delta for _first, _following, delta in exact_points if delta is not None]
        axes[0].text(
            0.03,
            0.97,
            (f"mean delta={sum(deltas) / len(deltas):.6g}\n" if deltas else "delta unavailable\n") + f"next-observation censored={exact_censored}/{len(filtered)}",
            transform=axes[0].transAxes,
            va="top",
            fontsize=8,
        )
        axes[0].set_xlabel("First exact tail mean")
        axes[0].set_ylabel("Next exact tail mean")
        axes[0].set_title("Exact-evidence update")
        axes[0].grid(True)
    else:
        axes[0].set_axis_off()
        axes[0].text(0.5, 0.5, "no uncensored next-exact observation", ha="center")

    timing = [(first, following) for row in filtered if (first := _int(row.get("rollout_id"))) is not None and (following := _int(row.get("next_exact_reselection_rollout_id"))) is not None]
    reselection_censored = sum(row.get("exact_reselection_censored") is True for row in filtered)
    if timing:
        all_steps = [step for point in timing for step in point]
        axes[1].scatter(
            [math.log2(first + 1.0) for first, _following in timing],
            [math.log2(following + 1.0) for _first, following in timing],
            color=config.palette[1],
            alpha=0.55,
            s=20,
            linewidths=0,
        )
        low, high = math.log2(min(all_steps) + 1.0), math.log2(max(all_steps) + 1.0)
        axes[1].plot([low, high], [low, high], color="#6b7280", linestyle="--", linewidth=1)
        set_log_step_axis(axes[1], [first for first, _following in timing])
        y_ticks, y_labels = integer_log_ticks([following for _first, following in timing])
        axes[1].set_yticks(y_ticks, y_labels)
        axes[1].set_ylabel("Next exact reselection rollout")
        axes[1].set_title("Reselection timing")
        axes[1].text(
            0.03,
            0.97,
            f"reselection censored={reselection_censored}/{len(filtered)}",
            transform=axes[1].transAxes,
            va="top",
            fontsize=8,
        )
    else:
        axes[1].set_axis_off()
        axes[1].text(
            0.5,
            0.5,
            f"no observed exact reselection\ncensored={reselection_censored}/{len(filtered)}",
            ha="center",
        )

    outcome_points = [(first, following, delta) for row in filtered if (first := _finite(row.get("first_exact_selected_outcome"))) is not None and (following := _finite(row.get("next_exact_reselection_outcome"))) is not None for delta in [_finite(row.get("first_to_next_reselection_outcome_delta"))]]
    if outcome_points:
        axes[2].scatter(
            [first for first, _following, _delta in outcome_points],
            [following for _first, following, _delta in outcome_points],
            color=config.palette[2],
            alpha=0.55,
            s=20,
            linewidths=0,
        )
        extent = [value for first, following, _delta in outcome_points for value in (first, following)]
        axes[2].plot(
            [min(extent), max(extent)],
            [min(extent), max(extent)],
            color="#6b7280",
            linestyle="--",
            linewidth=1,
        )
        deltas = [delta for _first, _following, delta in outcome_points if delta is not None]
        axes[2].text(
            0.03,
            0.97,
            f"mean outcome delta={sum(deltas) / len(deltas):.6g}" if deltas else "outcome delta unavailable",
            transform=axes[2].transAxes,
            va="top",
            fontsize=8,
        )
        axes[2].set_xlabel("First-exact selected sampler reward mean")
        axes[2].set_ylabel("Next-exact reselection sampler reward mean")
        axes[2].set_title("Selection-conditioned winner's curse")
        axes[2].grid(True)
    else:
        axes[2].set_axis_off()
        axes[2].text(0.5, 0.5, "no paired selected outcomes", ha="center")

    figure.suptitle(
        "First exact evidence, reselection, and winner's curse",
        x=0.01,
        ha="left",
        fontsize=14,
        weight="bold",
    )
    figure.text(
        0.01,
        0.965,
        "Observed and selection-conditioned only; outcome deltas are not causal policy effects.",
        fontsize=8.5,
        color="#4b5563",
    )
    return figure


def _parent_outcome_redundancy_figure(
    pair_rows: Sequence[dict[str, Any]],
    crossing_rows: Sequence[dict[str, Any]],
    config: PlotConfig,
    *,
    run_id: str,
) -> Any:
    pairs = [row for row in pair_rows if row.get("run_id") == run_id and row.get("eligible_outcome_pair") is True]
    crossings = sorted(
        (row for row in crossing_rows if row.get("run_id") == run_id),
        key=lambda row: _int(row.get("threshold_index")) if _int(row.get("threshold_index")) is not None else 10**12,
    )
    points = [(left, right) for row in pairs if (left := _finite(row.get("left_direction_best_raw"))) is not None and (right := _finite(row.get("right_direction_best_raw"))) is not None]
    if not points and not crossings:
        return NotAvailable("parent outcome pair/crossing evidence is unavailable")
    _matplotlib, plt = matplotlib_modules()
    figure, axes = plt.subplots(
        2,
        2,
        figsize=(max(config.width, 11.0), max(config.height, 7.5)),
        constrained_layout=True,
    )
    flat = list(axes.flat)
    if points:
        stride = max(1, len(points) // 5000)
        flat[0].scatter(
            [left for left, _right in points[::stride]],
            [right for _left, right in points[::stride]],
            color=config.palette[0],
            alpha=0.30,
            s=13,
            linewidths=0,
        )
        extent = [value for point in points for value in point]
        flat[0].plot(
            [min(extent), max(extent)],
            [min(extent), max(extent)],
            color="#6b7280",
            linestyle="--",
            linewidth=1,
        )
        flat[0].set_xlabel("Left parent direction-best raw")
        flat[0].set_ylabel("Right parent direction-best raw")
        flat[0].set_title("Observed selected-parent outcomes")
        flat[0].grid(True)
    else:
        flat[0].set_axis_off()
        flat[0].text(0.5, 0.5, "no eligible pair outcomes", ha="center")

    threshold_labels = [f"{float(row['threshold']):.10g}" for row in crossings if _finite(row.get("threshold")) is not None]
    x = list(range(len(threshold_labels)))
    if crossings and len(threshold_labels) == len(crossings):
        rate_metrics = (
            ("joint_crossing_rate", "joint", config.palette[0]),
            ("independent_baseline", "independent baseline", config.palette[1]),
            ("at_least_one_crossing_rate", "at least one", config.palette[2]),
        )
        for metric, label, color in rate_metrics:
            values = [_finite(row.get(metric)) for row in crossings]
            flat[1].plot(x, values, marker="o", linewidth=1.8, color=color, label=label)
        flat[1].set_xticks(x, threshold_labels, rotation=25, ha="right")
        flat[1].set_ylim(-0.02, 1.02)
        flat[1].set_ylabel("Crossing rate")
        flat[1].set_xlabel("Raw-score threshold")
        flat[1].set_title("Joint crossing vs independence")
        flat[1].legend(loc="best", fontsize=7.5)
        flat[1].grid(True)

        lifts = [_finite(row.get("joint_crossing_lift")) for row in crossings]
        valid_lifts = [(index, value) for index, value in enumerate(lifts) if value is not None]
        if valid_lifts:
            flat[2].plot(
                [index for index, _value in valid_lifts],
                [value for _index, value in valid_lifts],
                marker="o",
                linewidth=2,
                color=config.palette[3],
            )
            flat[2].axhline(1.0, color="#6b7280", linestyle="--", linewidth=1)
            flat[2].set_xticks(x, threshold_labels, rotation=25, ha="right")
            flat[2].set_ylabel("Joint-crossing lift")
            flat[2].set_xlabel("Raw-score threshold")
            flat[2].set_title("Lift over independent baseline")
            flat[2].grid(True)
        else:
            flat[2].set_axis_off()
            reasons = sorted({str(row.get("joint_crossing_lift_skipped_reason")) for row in crossings if row.get("joint_crossing_lift_skipped_reason") is not None})
            flat[2].text(0.5, 0.5, "lift unavailable\n" + ", ".join(reasons), ha="center")

        for metric, label, color in (
            ("conditional_cross_given_one_cross", "P(both | at least one)", config.palette[4]),
            ("unique_endpoint_crossing_rate", "unique endpoint rate", config.palette[5]),
        ):
            flat[3].plot(
                x,
                [_finite(row.get(metric)) for row in crossings],
                marker="o",
                linewidth=1.8,
                color=color,
                label=label,
            )
        pearson = [_finite(row.get("pearson_corr_slot_ordered")) for row in crossings]
        pearson_text = ", ".join(f"{label}: {value:.3f}" for label, value in zip(threshold_labels, pearson, strict=True) if value is not None)
        flat[3].set_xticks(x, threshold_labels, rotation=25, ha="right")
        flat[3].set_ylim(-0.02, 1.02)
        flat[3].set_ylabel("Conditional / endpoint rate")
        flat[3].set_xlabel("Raw-score threshold")
        flat[3].set_title("Conditional crossing and endpoint rate")
        flat[3].legend(loc="best", fontsize=7.5)
        flat[3].grid(True)
        flat[3].text(
            0.02,
            0.02,
            "slot-ordered Pearson: " + (pearson_text or "not estimable"),
            transform=flat[3].transAxes,
            fontsize=7.5,
            color="#4b5563",
        )
    else:
        for axis in flat[1:]:
            axis.set_axis_off()
            axis.text(0.5, 0.5, "joint-crossing summary unavailable", ha="center")

    direction = next(
        (row.get("raw_score_direction") for row in [*crossings, *pairs] if row.get("raw_score_direction") in {"minimize", "maximize"}),
        "unknown",
    )
    figure.suptitle(
        "Parent outcome redundancy and joint crossing",
        x=0.01,
        ha="left",
        fontsize=14,
        weight="bold",
    )
    figure.text(
        0.01,
        0.965,
        f"Observed selected-parent bundles; direction={direction}; pair rows are non-IID and do not establish causal redundancy.",
        fontsize=8.5,
        color="#4b5563",
    )
    return figure


def _sampler_retention_figure(rows: Sequence[dict[str, Any]], config: PlotConfig, *, run_id: str) -> Any:
    filtered = [row for row in rows if row.get("run_id") == run_id]
    if not filtered:
        return NotAvailable("sampler retention-event evidence is unavailable")
    action_counts: dict[str, dict[int, int]] = defaultdict(lambda: defaultdict(int))
    by_rollout: dict[int, list[dict[str, Any]]] = defaultdict(list)
    for row in filtered:
        rollout = _int(row.get("rollout_id"))
        action = row.get("retention_action")
        if rollout is None or not isinstance(action, str):
            continue
        action_counts[action][rollout] += 1
        by_rollout[rollout].append(row)
    if not action_counts:
        return NotAvailable("sampler retention rows lack retention_action/rollout_id")
    _matplotlib, plt = matplotlib_modules()
    figure, axes = plt.subplots(
        2,
        1,
        figsize=(config.width, max(config.height, 7.0)),
        sharex=True,
        constrained_layout=True,
    )
    all_steps = sorted(by_rollout)
    x = [math.log2(step + 1.0) for step in all_steps]
    for index, action in enumerate(_ordered_labels(action_counts, config)):
        values = [action_counts[action].get(step, 0) for step in all_steps]
        color = config.palette[index % len(config.palette)]
        axes[0].plot(x, values, color=color, linewidth=0.75, alpha=0.20)
        axes[0].plot(
            x,
            rolling_mean(values, config.smoothing_window),
            color=color,
            linewidth=2,
            label=action.replace("_", " "),
        )
    axes[0].set_ylabel("Retention event count")
    axes[0].set_title("Retention actions by reason")
    axes[0].legend(loc="best", ncol=2, fontsize=7.5)

    buffer_points: list[tuple[int, float, float, float, float]] = []
    for rollout, event_rows in sorted(by_rollout.items()):
        ordered = sorted(
            event_rows,
            key=lambda row: _int(row.get("event_index")) if _int(row.get("event_index")) is not None else 10**12,
        )
        states = [
            value
            for row in ordered
            for value in (
                _finite(row.get("buffer_size_before")),
                _finite(row.get("buffer_size_after")),
            )
            if value is not None
        ]
        before = next(
            (value for row in ordered if (value := _finite(row.get("buffer_size_before"))) is not None),
            None,
        )
        after = next(
            (value for row in reversed(ordered) if (value := _finite(row.get("buffer_size_after"))) is not None),
            None,
        )
        if before is not None and after is not None and states:
            buffer_points.append((rollout, before, after, min(states), max(states)))
    if buffer_points:
        buffer_x = [math.log2(step + 1.0) for step, *_values in buffer_points]
        before_values = [before for _step, before, _after, _low, _high in buffer_points]
        after_values = [after for _step, _before, after, _low, _high in buffer_points]
        lows = [low for _step, _before, _after, low, _high in buffer_points]
        highs = [high for _step, _before, _after, _low, high in buffer_points]
        axes[1].fill_between(
            buffer_x,
            lows,
            highs,
            color="#cbd5e1",
            alpha=0.42,
            label="within-rollout min-max",
        )
        axes[1].plot(
            buffer_x,
            before_values,
            color=config.palette[0],
            linewidth=1.8,
            marker="o",
            markersize=3,
            label="first event: before",
        )
        axes[1].plot(
            buffer_x,
            after_values,
            color=config.palette[1],
            linewidth=1.8,
            marker="o",
            markersize=3,
            label="last event: after",
        )
        axes[1].set_ylabel("Parent-buffer size")
        axes[1].set_title("Observed buffer trajectory (no event-row averaging)")
        axes[1].legend(loc="best", fontsize=7.5)
    else:
        axes[1].set_axis_off()
        axes[1].text(0.5, 0.5, "buffer-size evidence unavailable", ha="center")
    for axis in axes:
        if axis.axison:
            set_log_step_axis(axis, all_steps)
    figure.suptitle(
        "Sampler retention",
        x=0.01,
        ha="left",
        fontsize=14,
        weight="bold",
    )
    figure.text(
        0.01,
        0.965,
        "Inserted, rejected, flushed, and trimmed events are kept distinct; counts describe runtime retention, not semantic coverage.",
        fontsize=8.5,
        color="#4b5563",
    )
    return figure


def _critical_retention(
    rows: Sequence[dict[str, Any]],
    config: PlotConfig,
    *,
    run_id: str,
    profile_labels: Mapping[str, str] | None = None,
) -> Any:
    filtered = [row for row in rows if row.get("run_id") == run_id]
    if not filtered:
        return NotAvailable("critical-path evidence is unavailable")
    by_cell: dict[tuple[str, tuple[int, float | None]], dict[str, Any]] = {}
    profiles: set[str] = set()
    threshold_keys: set[tuple[int, float | None]] = set()
    for row in filtered:
        profile = row.get("evaluated_profile_id")
        label = (
            (profile_labels or {}).get(profile, profile[-12:])
            if isinstance(profile, str)
            else "source"
        )
        threshold_index = _int(row.get("threshold_index"))
        threshold_value = _finite(row.get("threshold"))
        if threshold_index is None:
            raise PlotError("critical-path row lacks threshold_index")
        threshold_key = (threshold_index, threshold_value)
        cell_key = (label, threshold_key)
        if cell_key in by_cell:
            raise PlotError(
                "critical-path rows contain a duplicate profile/threshold cell"
            )
        retained = _first_number(
            row,
            "complete_chain_recall",
            "critical_path_recall",
            "retained_edge_fraction",
        )
        if retained is None:
            preserved = row.get("complete_generation_chain_preserved")
            if isinstance(preserved, bool):
                retained = 1.0 if preserved else 0.0
        if retained is None:
            prefix = _first_number(row, "retained_prefix_count", "prefix_retained_edge_count")
            edge_count = _first_number(row, "generation_edge_count")
            if prefix is not None and edge_count is not None and edge_count > 0:
                retained = prefix / edge_count
        if retained is not None and not (0.0 <= retained <= 1.0):
            raise PlotError("critical-path recall must be within [0,1]")
        event_found = row.get("event_found")
        if not isinstance(event_found, bool):
            raise PlotError("critical-path row requires boolean event_found")
        status = row.get("source_chain_status")
        if event_found is False:
            category = "no event"
            retained = None
        elif status not in {None, "complete_to_initial"} or retained is None:
            category = "unresolved"
            retained = None
        else:
            category = "quantified"
        by_cell[cell_key] = {
            "category": category,
            "recall": retained,
            "source_chain_status": status,
        }
        profiles.add(label)
        threshold_keys.add(threshold_key)

    _matplotlib, plt = matplotlib_modules()
    figure, axes = plt.subplots(
        1,
        2,
        figsize=(max(config.width, 12.0), config.height),
        constrained_layout=True,
        gridspec_kw={"width_ratios": (2.4, 1.2)},
    )
    profile_order = _ordered_labels(profiles, config)
    threshold_order = sorted(
        threshold_keys,
        key=lambda item: (
            item[0],
            float("inf") if item[1] is None else item[1],
        ),
    )
    matrix: list[list[float]] = []
    for label in profile_order:
        matrix.append(
            [
                float(cell["recall"])
                if (cell := by_cell.get((label, threshold))) is not None
                and cell["recall"] is not None
                else float("nan")
                for threshold in threshold_order
            ]
        )
    cmap = _matplotlib.colormaps["viridis"].with_extremes(bad="#f3f4f6")
    image = axes[0].imshow(matrix, aspect="auto", vmin=0.0, vmax=1.0, cmap=cmap)
    axes[0].set_yticks(range(len(profile_order)), profile_order)
    axes[0].set_xticks(
        range(len(threshold_order)),
        [
            f"t[{index}]={value:g}" if value is not None else f"t[{index}]"
            for index, value in threshold_order
        ],
        rotation=25,
        ha="right",
    )
    axes[0].set_title("Profile × threshold complete-chain recall")
    for row_index, label in enumerate(profile_order):
        for column_index, threshold in enumerate(threshold_order):
            cell = by_cell.get((label, threshold))
            if cell is None:
                annotation = "missing"
            elif cell["category"] == "quantified":
                annotation = f"{cell['recall']:.2f}"
            elif cell["category"] == "no event":
                annotation = "no event"
            else:
                status = cell.get("source_chain_status")
                annotation = "unresolved" if not status else str(status).replace("_", " ")
            axes[0].text(
                column_index,
                row_index,
                textwrap.fill(annotation, width=12),
                ha="center",
                va="center",
                fontsize=7.2,
                color="#111827",
            )
    figure.colorbar(image, ax=axes[0], label="Complete-chain recall")

    categories = ("quantified", "unresolved", "no event")
    bottoms = [0] * len(profile_order)
    for category_index, category in enumerate(categories):
        counts = [
            sum(
                cell["category"] == category
                for (cell_label, _threshold), cell in by_cell.items()
                if cell_label == label
            )
            for label in profile_order
        ]
        axes[1].bar(
            profile_order,
            counts,
            bottom=bottoms,
            color=config.palette[category_index % len(config.palette)],
            label=category,
        )
        bottoms = [bottom + count for bottom, count in zip(bottoms, counts, strict=True)]
    axes[1].set_ylabel("Threshold rows")
    axes[1].set_title("Event / chain auditability")
    axes[1].tick_params(axis="x", rotation=22)
    axes[1].legend(loc="best", fontsize=7.5)
    figure.suptitle("Critical-path retention", x=0.01, ha="left", fontsize=14, weight="bold")
    figure.text(
        0.01,
        0.965,
        "Thresholds are never pooled. No-event and unresolved source chains remain explicit and are excluded from recall values.",
        fontsize=8.5,
        color="#4b5563",
    )
    return figure


def _online_renderers(data: ArtifactData, run_id: str, config: PlotConfig) -> dict[str, Callable[[], Any]]:
    profile_labels = _profile_labels(data)
    return {
        "quality_evidence_composition": lambda: _quality_composition(
            _allocation_metric_rows(data, run_id=run_id),
            config,
            run_id=run_id,
        ),
        "quality_distribution": lambda: _quality_distribution(
            data.rows("quality_distribution.jsonl", run_id=run_id),
            config,
            run_id=run_id,
        ),
        "archive_tree_growth": lambda: _tree_growth(
            data.rows("source_tree_rollout_metrics.jsonl", run_id=run_id),
            config,
            run_id=run_id,
            replay=False,
        ),
        "tree_depth_branch_leaf": lambda: _tree_depth_branch_leaf(
            data.rows("source_tree_rollout_metrics.jsonl", run_id=run_id),
            config,
            run_id=run_id,
        ),
        "candidate_pool_selected_position": lambda: _candidate_position(
            data.rows(
                "source_tree_candidate_metrics.jsonl",
                run_id=run_id,
                fields=(
                    "run_id",
                    "rollout_id",
                    "attempt_uuid",
                    "selection_batch_id",
                    "candidate_state_id",
                    "historical_depth",
                    "genealogy_depth",
                    "canonical_source_rank",
                    "source_rank",
                    "canonical_pool_rank",
                    "pool_rank",
                    "archive_index",
                    "archive_position_percentile",
                    "selected_slot",
                    "selector_slot",
                    "is_selected",
                    "in_candidate_pool",
                    "in_canonical_candidate_pool",
                ),
            ),
            config,
            run_id=run_id,
        ),
        "archive_tree_snapshot": lambda: _tree_snapshot(
            data.rows("source_tree_candidate_metrics.jsonl", run_id=run_id),
            config,
            run_id=run_id,
            replay=False,
            best_lineage_rows=data.rows(
                "future_best_ancestor_recall.jsonl", run_id=run_id
            ),
        ),
        "selected_genealogy_structure": lambda: _genealogy_structure(
            data.rows("selected_genealogy_pairs.jsonl", run_id=run_id),
            config,
            run_id=run_id,
            replay=False,
            profile_labels=profile_labels,
        ),
        "max_intervention_effect": lambda: _mechanism_lines(
            "Max intervention effect",
            data.rows(artifact_common.MAX_ROLLOUT_FILE, run_id=run_id),
            (
                "actual_effective_lambda",
                "actual_max_gain",
                "actual_quality_regret",
                "actual_slot_changes",
            ),
            config,
            run_id=run_id,
            subtitle=(
                "Batch-local shared-root Max allocation; raw traces are faint and "
                "smoothing is diagnostic only."
            ),
        ),
        "parent_bundle_outcomes": lambda: _parent_bundle_outcomes_figure(
            data.rows("parent_bundles.jsonl", run_id=run_id),
            config,
            run_id=run_id,
        ),
        "quality_boundary": lambda: _table_scatter(
            "Quality Top-K boundary",
            data.rows("quality_boundary.jsonl", run_id=run_id),
            config,
            run_id=run_id,
            x_names=("q_k", "quality_q_k"),
            y_names=("q_boundary_margin", "q_k_minus_q_k_plus_1", "boundary_margin"),
            x_label="q at K",
            y_label="qK - qK+1",
        ),
        "quality_outcome_calibration": lambda: _quality_outcome_calibration_figure(
            data.rows("quality_outcome_calibration.jsonl", run_id=run_id),
            data.rows("quality_calibration_summary.jsonl", run_id=run_id),
            config,
            run_id=run_id,
        ),
        "frontier_prior_sensitivity": lambda: _frontier_prior_sensitivity_figure(
            data.rows("frontier_prior_sensitivity.jsonl", run_id=run_id),
            config,
            run_id=run_id,
        ),
        "first_exact_reselection": lambda: _first_exact_reselection_figure(
            data.rows("first_exact_reselection.jsonl", run_id=run_id),
            config,
            run_id=run_id,
        ),
        "candidate_fate": lambda: _candidate_fate_figure(
            data.rows("candidate_fate.jsonl", run_id=run_id),
            config,
            run_id=run_id,
        ),
        "parent_outcome_redundancy": lambda: _parent_outcome_redundancy_figure(
            data.rows("parent_outcome_pairs.jsonl", run_id=run_id),
            data.rows("parent_outcome_joint_crossing.jsonl", run_id=run_id),
            config,
            run_id=run_id,
        ),
        "subtree_outcome_decay": lambda: _subtree_outcome_decay_figure(
            data.rows("subtree_outcome_decay.jsonl", run_id=run_id),
            config,
            run_id=run_id,
        ),
        "sampler_retention": lambda: _sampler_retention_figure(
            data.rows("retention_events.jsonl", run_id=run_id),
            config,
            run_id=run_id,
        ),
        "puct_dynamics": lambda: _mechanism_lines(
            "PUCT dynamics",
            data.rows("puct_dynamics.jsonl", run_id=run_id),
            ("puct_T_before", "puct_T_after", "m_before", "m_after"),
            config,
            run_id=run_id,
        ),
        "frontier_curves": lambda: _mechanism_lines(
            "Frontier curves",
            data.rows("frontier_curves.jsonl", run_id=run_id),
            ("step_reward_mean", "step_reward_max", "max_reward_up_to_step"),
            config,
            run_id=run_id,
        ),
        "future_best_ancestor_recall": lambda: _mechanism_lines(
            "Future-best ancestor recall",
            data.rows("future_best_ancestor_recall.jsonl", run_id=run_id),
            ("selected_final_lineage_fraction", "selected_final_lineage_count"),
            config,
            run_id=run_id,
        ),
    }


def _replay_renderers(
    source: ArtifactData,
    audit: ArtifactData,
    run_id: str,
    profiles: set[str],
    config: PlotConfig,
) -> dict[str, Callable[[], Any]]:
    profile_labels = _profile_labels(audit, profiles)
    allocation_rows = _allocation_metric_rows(
        audit, run_id=run_id, profiles=profiles
    )
    return {
        "historical_source_tree_structure": lambda: _historical_tree_structure(
            source.rows("source_tree_rollout_metrics.jsonl", run_id=run_id),
            config,
            run_id=run_id,
        ),
        "historical_source_tree_snapshot": lambda: _tree_snapshot(
            source.rows("source_candidates.jsonl", run_id=run_id),
            config,
            run_id=run_id,
            replay=True,
            overlay_rows=audit.rows(
                "tree_selected_metrics.jsonl",
                run_id=run_id,
                profiles=profiles,
            ),
            profile_labels=profile_labels,
        ),
        "policy_set_and_slot_changes": lambda: _mechanism_lines(
            "Replay policy set and slot changes",
            allocation_rows,
            ("actual_entry_count", "actual_set_overlap", "actual_slot_changes"),
            config,
            run_id=run_id,
            profiles=profiles,
            profile_labels=profile_labels,
            subtitle=("Observed archive allocation replay; no counterfactual tree growth. Ranked profiles have null actual intervention fields."),
        ),
        "quality_allocation_tradeoff": lambda: _profile_scatter(
            "Replay quality / allocation tradeoff",
            allocation_rows,
            config,
            run_id=run_id,
            x_name="actual_quality_regret",
            y_name="actual_allocator_gain",
            x_label="Quality regret",
            y_label="Allocator set-value gain",
            profile_labels=profile_labels,
            subtitle="Frozen observed archive allocation; no raw-score or causal-performance claim.",
        ),
        "lambda_allocation_intervention": lambda: _mechanism_lines(
            "Replay lambda / allocation intervention",
            allocation_rows,
            (
                "actual_effective_lambda",
                "actual_allocator_gain",
                "actual_quality_regret",
            ),
            config,
            run_id=run_id,
            profiles=profiles,
            profile_labels=profile_labels,
            subtitle=("Observed archive Max allocation replay; set-value gain is measured on the frozen archive, not counterfactual final score."),
        ),
        "replayed_selected_tree_position": lambda: _candidate_position(
            audit.rows(
                "tree_selected_metrics.jsonl",
                run_id=run_id,
                profiles=profiles,
            ),
            config,
            run_id=run_id,
            profiles=profiles,
            profile_labels=profile_labels,
            replay=True,
        ),
        "replayed_genealogy_structure": lambda: _genealogy_structure(
            audit.rows(
                "selected_genealogy_pairs.jsonl",
                run_id=run_id,
                profiles=profiles,
            ),
            config,
            run_id=run_id,
            replay=True,
            profile_labels=profile_labels,
        ),
        "critical_path_retention": lambda: _critical_retention(
            audit.rows(
                "critical_path_recall.jsonl",
                run_id=run_id,
                profiles=profiles,
            ),
            config,
            run_id=run_id,
            profile_labels=profile_labels,
        ),
    }


@dataclass(frozen=True)
class CompareSelection:
    label: str
    data: ArtifactData
    run_id: str
    profiles: frozenset[str] = frozenset()


def _compare_signature(selection: CompareSelection) -> tuple[str, ...]:
    run = _unique_run(selection.data, selection.run_id)
    profiles_by_id = {row.get("profile_id"): row.get("canonical_profile") for row in selection.data.registry.get("profiles", []) if isinstance(row, dict)}
    profile_objects = [profiles_by_id[profile] for profile in sorted(selection.profiles) if isinstance(profiles_by_id.get(profile), Mapping)]
    fields = (
        selection.data.manifest.get("dataset_scope"),
        run.get("family"),
        run.get("task_profile"),
        run.get("model"),
        run.get("baseline_semantics"),
        [profile.get("formula_id") for profile in profile_objects],
        [profile.get("allocation_type") for profile in profile_objects],
        [profile.get("k") for profile in profile_objects],
        [profile.get("pool_multiplier") for profile in profile_objects],
        [
            profile.get("candidate_pool_policy", "quality_top_m")
            for profile in profile_objects
        ],
        [profile.get("frontier_prior_c") for profile in profile_objects],
        [profile.get("total_rollouts") for profile in profile_objects],
        [profile.get("analysis_geometry_id") for profile in profile_objects],
        selection.data.manifest.get("raw_score_direction"),
    )
    return tuple(json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=True) for value in fields)


def _comparison_lines(
    title: str,
    selections: Sequence[CompareSelection],
    table: str | Sequence[str],
    metric: str,
    config: PlotConfig,
    *,
    evidence_kind: str | None = None,
) -> Any:
    # Each selected run is reduced to one value per rollout before cross-run
    # display, so candidate/slot/node rows never become pseudo-replicates.
    run_series: dict[tuple[str, ...], dict[str, list[tuple[int, float]]]] = defaultdict(dict)
    for selection in selections:
        buckets: dict[int, list[float]] = defaultdict(list)
        metric_root = metric.split(".", 1)[0]
        tables = (table,) if isinstance(table, str) else tuple(table)
        for basename in tables:
            requested_fields = ["rollout_id", metric_root]
            if metric == "actual_allocator_gain":
                requested_fields.append("actual_max_gain")
            for row in selection.data.iter_rows(
                basename,
                run_id=selection.run_id,
                profiles=selection.profiles if selection.profiles else None,
                evidence_kind=evidence_kind,
                fields=requested_fields,
            ):
                if metric == "actual_allocator_gain":
                    raw_value = row.get("actual_max_gain")
                else:
                    raw_value = row
                    for component in metric.split("."):
                        if not isinstance(raw_value, Mapping):
                            raw_value = None
                            break
                        raw_value = raw_value.get(component)
                rollout, value = _int(row.get("rollout_id")), _finite(raw_value)
                if rollout is not None and value is not None:
                    buckets[rollout].append(value)
        if buckets:
            run_series[_compare_signature(selection)][selection.label] = [(rollout, sum(values) / len(values)) for rollout, values in sorted(buckets.items())]
    if not run_series:
        return NotAvailable(f"metric {metric!r} is unavailable for the selected runs")
    _matplotlib, plt = matplotlib_modules()
    figure, axes = plt.subplots(
        len(run_series),
        1,
        figsize=(config.width, max(config.height, 3.2 * len(run_series))),
        constrained_layout=True,
        squeeze=False,
    )
    for panel_index, (signature, panel_series) in enumerate(sorted(run_series.items())):
        axis = axes[panel_index][0]
        all_steps = sorted({step for points in panel_series.values() for step, _ in points})
        for index, label in enumerate(_ordered_labels(panel_series, config)):
            points = panel_series[label]
            values = [value for _, value in points]
            x = [math.log2(step + 1.0) for step, _ in points]
            color = config.palette[index % len(config.palette)]
            axis.plot(x, values, color=color, linewidth=0.7, alpha=0.20)
            axis.plot(
                x,
                rolling_mean(values, config.smoothing_window),
                color=color,
                linewidth=1.5,
                alpha=0.72,
                label=label,
            )
        equal_run_values: dict[int, list[float]] = defaultdict(list)
        for points in panel_series.values():
            for step, value in points:
                equal_run_values[step].append(value)
        mean_points = [(step, sum(values) / len(values)) for step, values in sorted(equal_run_values.items())]
        mean_x = [math.log2(step + 1.0) for step, _value in mean_points]
        mean_values = [value for _step, value in mean_points]
        lower = [sorted(equal_run_values[step])[int(math.floor(0.25 * (len(equal_run_values[step]) - 1)))] for step, _value in mean_points]
        upper = [sorted(equal_run_values[step])[int(math.ceil(0.75 * (len(equal_run_values[step]) - 1)))] for step, _value in mean_points]
        axis.fill_between(
            mean_x,
            lower,
            upper,
            color="#111827",
            alpha=0.10,
            label="equal-run IQR",
        )
        axis.plot(
            mean_x,
            rolling_mean(mean_values, config.smoothing_window),
            color="#111827",
            linewidth=2.6,
            label="equal-run mean",
        )
        set_log_step_axis(axis, all_steps)
        axis.set_ylabel(metric.replace("_", " "))
        signature_id = hashlib.sha256(_canonical_bytes(signature)).hexdigest()[:12]
        axis.set_title(title if len(run_series) == 1 else f"{title} — facet {signature_id}")
        axis.legend(loc="best", ncol=min(3, len(panel_series)))
        axis.text(
            0,
            1.01,
            "Each run is aggregated first; runs have equal visual/statistical weight.",
            transform=axis.transAxes,
            fontsize=8.5,
            color="#4b5563",
        )
    return figure


def _frontier_comparison(selections: Sequence[CompareSelection], config: PlotConfig) -> Any:
    """Compare observed rollout-best and best-so-far sampler reward by run."""

    panels: dict[tuple[str, ...], dict[str, tuple[list[tuple[int, float]], list[tuple[int, float]]]]] = defaultdict(dict)
    for selection in selections:
        per_rollout: dict[int, tuple[float | None, float | None]] = {}
        for row in selection.data.iter_rows(
            "frontier_curves.jsonl",
            run_id=selection.run_id,
            profiles=selection.profiles if selection.profiles else None,
            fields=(
                "rollout_id",
                "step_reward_max",
                "max_reward_up_to_step",
            ),
        ):
            rollout = _int(row.get("rollout_id"))
            if rollout is None:
                continue
            per_rollout[rollout] = (
                _finite(row.get("step_reward_max")),
                _finite(row.get("max_reward_up_to_step")),
            )
        rollout_best = [(rollout, step) for rollout, (step, _running) in sorted(per_rollout.items()) if step is not None]
        best_so_far = [(rollout, running) for rollout, (_step, running) in sorted(per_rollout.items()) if running is not None]
        if rollout_best and best_so_far:
            panels[_compare_signature(selection)][selection.label] = (
                rollout_best,
                best_so_far,
            )
    if not panels:
        return NotAvailable("frontier_curves lacks observed step_reward_max/max_reward_up_to_step")
    _matplotlib, plt = matplotlib_modules()
    figure, axes = plt.subplots(
        len(panels),
        1,
        figsize=(config.width, max(config.height, 3.4 * len(panels))),
        constrained_layout=True,
        squeeze=False,
    )
    for panel_index, (signature, panel) in enumerate(sorted(panels.items())):
        axis = axes[panel_index][0]
        all_steps: list[int] = []
        equal_run_best: dict[int, list[float]] = defaultdict(list)
        for index, label in enumerate(_ordered_labels(panel, config)):
            rollout_best, best_so_far = panel[label]
            color = config.palette[index % len(config.palette)]
            all_steps.extend(step for step, _value in best_so_far)
            axis.scatter(
                [math.log2(step + 1.0) for step, _value in rollout_best],
                [value for _step, value in rollout_best],
                color=color,
                s=14,
                alpha=0.22,
                linewidths=0,
                label=f"{label} rollout-best",
            )
            axis.step(
                [math.log2(step + 1.0) for step, _value in best_so_far],
                [value for _step, value in best_so_far],
                where="post",
                color=color,
                linewidth=1.8,
                alpha=0.72,
                label=f"{label} best-so-far",
            )
            for step, value in best_so_far:
                equal_run_best[step].append(value)
        mean_points = [(step, sum(values) / len(values)) for step, values in sorted(equal_run_best.items())]
        lower = [sorted(equal_run_best[step])[int(math.floor(0.25 * (len(equal_run_best[step]) - 1)))] for step, _value in mean_points]
        upper = [sorted(equal_run_best[step])[int(math.ceil(0.75 * (len(equal_run_best[step]) - 1)))] for step, _value in mean_points]
        mean_x = [math.log2(step + 1.0) for step, _value in mean_points]
        axis.fill_between(
            mean_x,
            lower,
            upper,
            color="#111827",
            alpha=0.10,
            label="equal-run best-so-far IQR",
        )
        axis.plot(
            mean_x,
            [value for _step, value in mean_points],
            color="#111827",
            linewidth=2.7,
            label="equal-run best-so-far mean",
        )
        set_log_step_axis(axis, all_steps)
        signature_id = hashlib.sha256(_canonical_bytes(signature)).hexdigest()[:12]
        axis.set_title("Observed sampler-reward frontier" if len(panels) == 1 else f"Observed sampler-reward frontier — facet {signature_id}")
        axis.set_ylabel("Sampler reward")
        axis.legend(loc="best", ncol=2, fontsize=7.5)
        axis.text(
            0,
            1.01,
            "Markers: rollout-best; step lines: best-so-far. Each run is reduced before the equal-run mean.",
            transform=axis.transAxes,
            fontsize=8.5,
            color="#4b5563",
        )
    return figure


def _safe_output_name(name: Any, *, command: str) -> str:
    if not isinstance(name, str):
        raise PlotError("plot cleanup journal contains a non-string entry")
    stem, separator, suffix = name.rpartition(".")
    allowed = {
        "online-run": ONLINE_RUN_FIGURES,
        "replay-run": REPLAY_RUN_FIGURES,
        "outcomes": OUTCOME_FIGURES,
        "online-compare": ONLINE_COMPARE_FIGURES,
        "replay-compare": REPLAY_COMPARE_FIGURES,
    }[command]
    if separator != "." or stem not in allowed or suffix not in {"svg", "pdf", "png"}:
        raise PlotError(f"unsafe plot cleanup journal entry: {name!r}")
    return name


def _atomic_json(path: Path, payload: Mapping[str, Any]) -> None:
    content = _canonical_bytes(payload) + b"\n"
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.parent / f".{path.name}.tmp-{os.getpid()}-{uuid.uuid4().hex}"
    try:
        with temporary.open("wb") as handle:
            handle.write(content)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    finally:
        if temporary.exists():
            temporary.unlink()


def _previous_cleanup(out_dir: Path, *, command: str) -> set[str]:
    manifest_path = out_dir / PLOT_MANIFEST
    possible = {
        f"{figure}.{format_name}"
        for figure in {
            "online-run": ONLINE_RUN_FIGURES,
            "replay-run": REPLAY_RUN_FIGURES,
            "outcomes": OUTCOME_FIGURES,
            "online-compare": ONLINE_COMPARE_FIGURES,
            "replay-compare": REPLAY_COMPARE_FIGURES,
        }[command]
        for format_name in ("svg", "pdf", "png")
    }
    existing = {path.name for path in out_dir.iterdir() if path.name in possible} if out_dir.is_dir() else set()
    if not os.path.lexists(manifest_path):
        if existing:
            raise PlotError("tool-owned figure names exist without a trustworthy plot_manifest.json: " + ", ".join(sorted(existing)))
        return set()
    if manifest_path.is_symlink() or not manifest_path.is_file():
        raise PlotError("plot_manifest.json must be a regular file")
    try:
        manifest = artifact_common.read_json(manifest_path)
    except Exception as exc:
        raise PlotError("existing plot manifest is not trustworthy JSON") from exc
    if manifest.get("schema_version") != FIGURE_SCHEMAS[command] or manifest.get("artifact_kind") != FIGURE_KINDS[command] or manifest.get("tool_version") != PLOT_TOOL_VERSION or manifest.get("status") not in {"complete", "failed", "in_progress"}:
        raise PlotError("existing plot manifest is not owned by this command/schema")
    values: list[Any] = []
    for key in ("cleanup_owned_files", "owned_files"):
        raw = manifest.get(key, [])
        if not isinstance(raw, list):
            raise PlotError(f"existing plot manifest {key} must be a list")
        values.extend(raw)
    return {_safe_output_name(value, command=command) for value in values}


def _validate_output_paths(out_dir: Path, sources: Iterable[Path]) -> Path:
    if out_dir.expanduser().exists() and out_dir.expanduser().is_symlink():
        raise PlotError("output directory may not be a symlink")
    resolved_output = out_dir.expanduser().resolve(strict=False)
    for source in sources:
        resolved_source = source.expanduser().resolve(strict=True)
        try:
            output_under_source = resolved_output.is_relative_to(resolved_source)
            source_under_output = resolved_source.is_relative_to(resolved_output)
        except AttributeError:  # pragma: no cover - Python >=3.12 in production
            output_under_source = str(resolved_output).startswith(str(resolved_source) + os.sep)
            source_under_output = str(resolved_source).startswith(str(resolved_output) + os.sep)
        if resolved_source == resolved_output or output_under_source or source_under_output:
            raise PlotError(f"source/output paths overlap: {resolved_source} vs {resolved_output}")
    return resolved_output


def _validate_disjoint_input_leaves(
    named_paths: Sequence[tuple[str, Path]],
) -> tuple[Path, ...]:
    """Resolve artifact inputs and reject equal or nested leaf directories."""

    resolved: list[tuple[str, Path]] = []
    for label, raw_path in named_paths:
        candidate = raw_path.expanduser()
        if candidate.is_symlink():
            raise PlotError(f"{label} input directory may not be a symlink")
        path = candidate.resolve(strict=True)
        if not path.is_dir():
            raise PlotError(f"{label} input is not a directory: {path}")
        resolved.append((label, path))
    for index, (left_label, left) in enumerate(resolved):
        for right_label, right in resolved[index + 1 :]:
            if (
                left == right
                or left.is_relative_to(right)
                or right.is_relative_to(left)
            ):
                raise PlotError(
                    "artifact input leaves overlap: "
                    f"{left_label}={left} vs {right_label}={right}"
                )
    return tuple(path for _label, path in resolved)


def _cleanup_files(out_dir: Path, names: Iterable[str], *, command: str) -> None:
    for name in sorted(set(names)):
        path = out_dir / _safe_output_name(name, command=command)
        if os.path.lexists(path):
            if path.is_symlink() or not path.is_file():
                raise PlotError(f"tool-owned output is not a regular file: {path}")
            path.unlink()
        for temporary in out_dir.glob(f".{name}.tmp-*"):
            if temporary.is_symlink() or not temporary.is_file():
                raise PlotError(f"tool-owned temporary is not a regular file: {temporary}")
            temporary.unlink()


def _save_figure(figure: Any, path: Path, format_name: str, config: PlotConfig) -> None:
    temporary = path.parent / f".{path.name}.tmp-{os.getpid()}-{uuid.uuid4().hex}"
    metadata = {"Date": None, "Creator": PLOT_TOOL_VERSION} if format_name == "svg" else {"CreationDate": None, "Creator": PLOT_TOOL_VERSION} if format_name == "pdf" else None
    try:
        figure.savefig(
            temporary,
            format=format_name,
            dpi=config.dpi,
            metadata=metadata,
            facecolor="white",
        )
        with temporary.open("rb") as handle:
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    finally:
        if temporary.exists():
            temporary.unlink()


def _publish_staged_file(staged: Path, destination: Path) -> None:
    """Copy a staged render through a sibling temp, then publish atomically."""

    temporary = destination.parent / (
        f".{destination.name}.tmp-{os.getpid()}-{uuid.uuid4().hex}"
    )
    try:
        with staged.open("rb") as source, temporary.open("wb") as target:
            for block in iter(lambda: source.read(1024 * 1024), b""):
                target.write(block)
            target.flush()
            os.fsync(target.fileno())
        os.replace(temporary, destination)
    finally:
        if temporary.exists():
            temporary.unlink()


def _payload(path: Path) -> dict[str, Any]:
    return {
        "basename": path.name,
        "byte_count": path.stat().st_size,
        "record_count": 1,
        "schema": f"{path.suffix.removeprefix('.')}_figure_v1",
        "sha256": _sha256_file(path),
    }


def _publish(request: RenderRequest) -> dict[str, Any]:
    # Validate the final merged object even for direct/internal callers.  This
    # prevents publishing a complete leaf that the independent verifier would
    # reject (for example, after a CLI tail-inset override invalidates config).
    validated_config = parse_config(
        json.dumps(
            request.config.semantic_object(),
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=True,
            allow_nan=False,
        )
    )
    if validated_config != request.config:
        raise PlotError(
            "RenderRequest.config must already be fully validated and normalized"
        )
    source_paths = [artifact.root for artifact in request.artifacts]
    out_dir = _validate_output_paths(request.out_dir, source_paths)
    known = set(request.renderers)
    selected = normalize_requested_figure_ids(request.command, request.figures)
    missing_renderers = sorted(set(selected) - known)
    if missing_renderers:
        raise PlotError(
            f"plot command lacks renderers for requested figures: {missing_renderers!r}"
        )
    _matplotlib, plt = matplotlib_modules()
    # Stage every requested format outside the output leaf and close each
    # Matplotlib figure immediately.  Existing complete output is untouched
    # until every requested renderer has succeeded.
    staging = tempfile.TemporaryDirectory(prefix="tt-canonical-plot-stage-")
    try:
        staging_dir = Path(staging.name)
        staged_files: dict[str, Path] = {}
        staged_payloads: dict[str, dict[str, Any]] = {}
        unavailable: list[dict[str, str]] = []
        for figure_id in selected:
            value = request.renderers[figure_id]()
            if isinstance(value, NotAvailable):
                unavailable.append(
                    {"figure_id": figure_id, "reason": value.reason}
                )
                continue
            try:
                for format_name in validated_config.formats:
                    name = f"{figure_id}.{format_name}"
                    staged_path = staging_dir / name
                    _save_figure(value, staged_path, format_name, validated_config)
                    staged_files[name] = staged_path
                    staged_payloads[name] = _payload(staged_path)
            finally:
                try:
                    plt.close(value)
                except Exception:
                    pass

        requested_files = set(staged_files)
        previous = _previous_cleanup(out_dir, command=request.command)
        cleanup = previous | requested_files
        out_dir.mkdir(parents=True, exist_ok=True)
        for name in cleanup:
            path = out_dir / _safe_output_name(name, command=request.command)
            if os.path.lexists(path) and (path.is_symlink() or not path.is_file()):
                raise PlotError(f"tool-owned output is not a regular file: {path}")
        config_object = validated_config.semantic_object()
        manifest_bindings = canonical_source_bindings(request.bindings)
        normalized_unavailable = sorted(
            unavailable, key=lambda row: row["figure_id"]
        )
        identity_payloads = [
            staged_payloads[name] for name in sorted(staged_payloads)
        ]
        artifact_id = plot_artifact_id(
            command=request.command,
            render_config=config_object,
            source_bindings=manifest_bindings,
            requested_figures=selected,
            payloads=identity_payloads,
            not_available_figures=normalized_unavailable,
        )
        manifest_base = {
            "artifact_id": artifact_id,
            "artifact_kind": FIGURE_KINDS[request.command],
            "command": request.command,
            "render_config": config_object,
            "render_config_sha256": hashlib.sha256(_canonical_bytes(config_object)).hexdigest(),
            "requested_figures": list(selected),
            "schema_version": FIGURE_SCHEMAS[request.command],
            "source_bindings": manifest_bindings,
            "tool_version": PLOT_TOOL_VERSION,
        }
        _atomic_json(
            out_dir / PLOT_MANIFEST,
            {
                **manifest_base,
                "cleanup_owned_files": sorted(cleanup),
                "owned_files": sorted(requested_files),
                "phase": "cleanup",
                "status": "in_progress",
            },
        )
        completed: list[str] = []
        phase = "cleanup"
        try:
            _cleanup_files(out_dir, cleanup, command=request.command)
            for name, staged_path in sorted(staged_files.items()):
                phase = f"writing:{name}"
                _publish_staged_file(staged_path, out_dir / name)
                completed.append(name)
            payloads = [_payload(out_dir / name) for name in sorted(completed)]
            for payload in payloads:
                staged_payload = staged_payloads[payload["basename"]]
                if (
                    payload["byte_count"] != staged_payload["byte_count"]
                    or payload["sha256"] != staged_payload["sha256"]
                    or payload["record_count"] != 1
                ):
                    raise PlotError(
                        f"published figure verification failed: {payload['basename']}"
                    )
            published_artifact_id = plot_artifact_id(
                command=request.command,
                render_config=config_object,
                source_bindings=manifest_bindings,
                requested_figures=selected,
                payloads=payloads,
                not_available_figures=normalized_unavailable,
            )
            if published_artifact_id != artifact_id:
                raise PlotError("published figure artifact identity changed after staging")
            complete = {
                **manifest_base,
                "cleanup_owned_files": sorted(completed),
                "not_available_figures": normalized_unavailable,
                "owned_files": sorted(completed),
                "payloads": payloads,
                "phase": "complete",
                "status": "complete",
            }
            _atomic_json(out_dir / PLOT_MANIFEST, complete)
            return complete
        except Exception as exc:
            try:
                _cleanup_files(out_dir, cleanup, command=request.command)
            finally:
                _atomic_json(
                    out_dir / PLOT_MANIFEST,
                    {
                        **manifest_base,
                        "cleanup_owned_files": sorted(cleanup),
                        "completed_files": sorted(completed),
                        "error_message": str(exc),
                        "error_type": type(exc).__name__,
                        "not_available_figures": sorted(unavailable, key=lambda row: row["figure_id"]),
                        "owned_files": sorted(requested_files),
                        "phase": phase,
                        "status": "failed",
                    },
                )
            raise
    finally:
        staging.cleanup()


def _binding(data: ArtifactData, *, run_id: str | None = None, profiles: Iterable[str] = ()) -> dict[str, Any]:
    artifact_id = data.manifest.get("artifact_id")
    if not isinstance(artifact_id, str) or not artifact_id:
        raise PlotError("canonical data artifact lacks semantic artifact_id")
    return {
        "artifact_id": artifact_id,
        "artifact_kind": _artifact_kind(data.manifest),
        "manifest_sha256": data.manifest_sha256,
        "profiles": sorted(profiles),
        "run_id": run_id,
        "schema_version": data.schema,
    }


def _assert_kind(data: ArtifactData, expected: str) -> None:
    actual = _artifact_kind(data.manifest)
    if actual != expected:
        raise PlotError(f"artifact_kind mismatch: expected {expected!r}, got {actual!r}")


def _assert_replay_binding(source: ArtifactData, audit: ArtifactData) -> None:
    source_hash = source.manifest_sha256
    declared = audit.manifest.get("source_manifest_sha256")
    if declared is None:
        binding = audit.manifest.get("source_binding")
        if isinstance(binding, Mapping):
            declared = binding.get("manifest_sha256")
    if declared is None:
        raise PlotError("replay audit does not declare its source manifest SHA-256")
    if declared != source_hash:
        raise PlotError("replay audit is bound to a different replay source manifest")
    source_artifact_id = source.manifest.get("artifact_id")
    if (
        not isinstance(source_artifact_id, str)
        or audit.manifest.get("source_artifact_id") != source_artifact_id
    ):
        raise PlotError("replay audit is bound to a different semantic source artifact")
    source_signature = source.manifest.get("compatibility_signature_id")
    audit_signature = audit.manifest.get("compatibility_signature_id")
    if not isinstance(source_signature, str) or not isinstance(audit_signature, str):
        raise PlotError("replay source/audit must both declare compatibility_signature_id")
    if source_signature != audit_signature:
        raise PlotError("replay source/audit compatibility signatures differ")


def _parse_reference_line_cli(value: str) -> Any:
    from tools.tt_canonical_selector.plot_style import ReferenceLine

    if "=" not in value:
        raise PlotError("--reference-line must use LABEL=VALUE or LABEL=VALUE:COLOR")
    label, rest = value.split("=", 1)
    color = "#c00000"
    raw_value = rest
    if ":" in rest:
        possible_value, possible_color = rest.rsplit(":", 1)
        if possible_color.startswith("#"):
            raw_value, color = possible_value, possible_color
    number = _finite(float(raw_value))
    if not label.strip() or number is None:
        raise PlotError("--reference-line requires non-empty label and finite value")
    return ReferenceLine(label.strip(), number, color)


def _parse_reference_band_cli(value: str) -> Any:
    from tools.tt_canonical_selector.plot_style import ReferenceBand

    if "=" not in value:
        raise PlotError("--reference-band must use LABEL=LOW..HIGH or LABEL=LOW..HIGH:COLOR")
    label, rest = value.split("=", 1)
    color = "#c00000"
    raw_range = rest
    if ":" in rest:
        possible_range, possible_color = rest.rsplit(":", 1)
        if possible_color.startswith("#"):
            raw_range, color = possible_range, possible_color
    separator = ".." if ".." in raw_range else "," if "," in raw_range else None
    if separator is None:
        raise PlotError("--reference-band range must use LOW..HIGH")
    raw_low, raw_high = raw_range.split(separator, 1)
    low, high = float(raw_low), float(raw_high)
    if not label.strip() or _finite(low) is None or _finite(high) is None:
        raise PlotError("--reference-band requires non-empty label and finite bounds")
    if high < low:
        low, high = high, low
    return ReferenceBand(label.strip(), low, high, color)


def _config_for(args: argparse.Namespace) -> PlotConfig:
    config = parse_config(args.config)
    lines = tuple(_parse_reference_line_cli(value) for value in getattr(args, "reference_line", []))
    bands = tuple(_parse_reference_band_cli(value) for value in getattr(args, "reference_band", []))
    start = getattr(args, "tail_inset_start", None)
    end = getattr(args, "tail_inset_end", None)
    if end is not None and start is None:
        raise PlotError("--tail-inset-end requires --tail-inset-start")
    if start is not None and end is not None and end < start:
        raise PlotError("--tail-inset-end must be >= --tail-inset-start")
    merged = replace(
        config,
        reference_lines=(*config.reference_lines, *lines),
        reference_bands=(*config.reference_bands, *bands),
        tail_inset_start=start if start is not None else config.tail_inset_start,
        tail_inset_end=end if end is not None else config.tail_inset_end,
    )
    # Re-parse the fully merged object so CLI overrides cannot create an
    # invalid combination that the original JSON config did not contain.
    return parse_config(
        json.dumps(
            merged.semantic_object(),
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=True,
            allow_nan=False,
        )
    )


def _execute_online_run(args: argparse.Namespace) -> dict[str, Any]:
    config = _config_for(args)
    data = _load_artifact(args.audit_dir, schema=ONLINE_SCHEMA)
    _assert_kind(data, "canonical_online_audit")
    _unique_run(data, args.run_id)
    renderers = _online_renderers(data, args.run_id, config)
    return _publish(
        RenderRequest(
            command="online-run",
            out_dir=args.out_dir,
            figures=tuple(args.figure),
            config=config,
            artifacts=(data,),
            bindings=(_binding(data, run_id=args.run_id),),
            renderers=renderers,
        )
    )


def _execute_replay_run(args: argparse.Namespace) -> dict[str, Any]:
    config = _config_for(args)
    source_path, audit_path = _validate_disjoint_input_leaves(
        (("source", args.source_dir), ("audit", args.audit_dir))
    )
    source = _load_source(source_path)
    audit = _load_artifact(audit_path, schema=REPLAY_AUDIT_SCHEMA)
    _assert_kind(source, "canonical_replay_source")
    _assert_kind(audit, "canonical_replay_audit")
    _assert_replay_binding(source, audit)
    _unique_run(source, args.run_id)
    _unique_run(audit, args.run_id)
    profiles = _validate_profiles(audit, args.profile_id, run_id=args.run_id)
    renderers = _replay_renderers(source, audit, args.run_id, profiles, config)
    return _publish(
        RenderRequest(
            command="replay-run",
            out_dir=args.out_dir,
            figures=tuple(args.figure),
            config=config,
            artifacts=(source, audit),
            bindings=(
                _binding(source, run_id=args.run_id),
                _binding(audit, run_id=args.run_id, profiles=profiles),
            ),
            renderers=renderers,
        )
    )


def _execute_outcomes(args: argparse.Namespace) -> dict[str, Any]:
    config = _config_for(args)
    raw_specs = [_parse_label_path(value, option="--run") for value in args.run]
    artifact_specs = [_parse_binding(value, parts=3, option="--artifact-run") for value in args.artifact_run]
    if not raw_specs and not artifact_specs:
        raise PlotError("outcomes requires at least one --run or --artifact-run")
    labels = [label for label, _path in raw_specs] + [spec[0] for spec in artifact_specs]
    if len(labels) != len(set(labels)):
        raise PlotError("outcome series labels must be unique")
    series: list[OutcomeSeries] = []
    artifacts: list[ArtifactData] = []
    bindings: list[dict[str, Any]] = []
    raw_roots: list[Path] = []
    for label, path in raw_specs:
        item = _raw_outcome(
            label,
            path,
            total_rollouts=args.total_rollouts,
            direction=args.raw_score_direction,
        )
        series.append(item)
        resolved = item.source_root
        if resolved is None:  # defensive: raw adapters must expose provenance.
            raise PlotError(f"raw run {label!r} lacks a resolved source root")
        raw_roots.append(resolved)
        bindings.append(
            {
                "label": label,
                "run_id": item.run_id,
                "series_sha256": outcome_series_sha256(item),
                "source_kind": "raw_run",
                "source_path": str(resolved),
            }
        )
    cache: dict[Path, ArtifactData] = {}
    for label, source_raw, run_id in artifact_specs:
        source_path = Path(source_raw).expanduser().resolve(strict=True)
        source = cache.get(source_path)
        if source is None:
            source = _load_source(source_path)
            cache[source_path] = source
        _assert_kind(source, "canonical_replay_source")
        series.append(
            _artifact_outcome(
                label,
                source,
                run_id,
                total_rollouts=args.total_rollouts,
                direction=args.raw_score_direction,
            )
        )
        if source not in artifacts:
            artifacts.append(source)
        bindings.append({**_binding(source, run_id=run_id), "label": label})
    raw_root_set = set(raw_roots)
    artifact_roots = {artifact.root for artifact in artifacts}
    if raw_root_set & artifact_roots:
        raise PlotError("outcome series reuse one path as both raw and portable source")
    _validate_unique_outcome_sources(series, raw_roots)
    _validate_outcome_signatures(series)
    out_dir = _validate_output_paths(args.out_dir, [*raw_roots, *(artifact.root for artifact in artifacts)])
    return _publish(
        RenderRequest(
            command="outcomes",
            out_dir=out_dir,
            figures=tuple(args.figure),
            config=config,
            artifacts=tuple(artifacts),
            bindings=tuple(bindings),
            renderers={"observed_raw_score": lambda: _render_outcomes(series, config)},
        )
    )


def _execute_online_compare(args: argparse.Namespace) -> dict[str, Any]:
    config = _config_for(args)
    specs = [_parse_binding(value, parts=3, option="--series") for value in args.series]
    if len(specs) < 2:
        raise PlotError("online-compare requires at least two --series")
    if len({spec[0] for spec in specs}) != len(specs):
        raise PlotError("comparison labels must be unique")
    selections: list[CompareSelection] = []
    cache: dict[Path, ArtifactData] = {}
    for label, raw_path, run_id in specs:
        path = Path(raw_path).expanduser().resolve(strict=True)
        data = cache.get(path)
        if data is None:
            data = _load_artifact(path, schema=ONLINE_SCHEMA)
            cache[path] = data
        _assert_kind(data, "canonical_online_audit")
        _unique_run(data, run_id)
        profiles = frozenset(profile for row in data.registry.get("runs", []) if isinstance(row, dict) and row.get("run_id") == run_id for profile in row.get("evaluated_profile_ids", []) if isinstance(profile, str))
        selections.append(CompareSelection(label, data, run_id, profiles))
    if len({selection.run_id for selection in selections}) < 2:
        raise PlotError("online-compare requires at least two distinct run IDs")
    renderers = {
        "quality_evidence_comparison": lambda: _comparison_lines(
            "Selected exact-evidence fraction",
            selections,
            (
                artifact_common.MAX_ROLLOUT_FILE,
            ),
            "selected_quality_branch_fractions.observed_reuse",
            config,
        ),
        "tree_structure_comparison": lambda: _comparison_lines("Tree maximum depth", selections, "source_tree_rollout_metrics.jsonl", "max_historical_depth", config),
        "selector_intervention_comparison": lambda: _comparison_lines(
            "Allocator set-value gain",
            selections,
            (
                artifact_common.MAX_ROLLOUT_FILE,
            ),
            "actual_allocator_gain",
            config,
        ),
        "frontier_dynamics_comparison": lambda: _frontier_comparison(selections, config),
    }
    unique_artifacts: dict[Path, ArtifactData] = {}
    for selection in selections:
        unique_artifacts.setdefault(selection.data.root, selection.data)
    artifacts = tuple(unique_artifacts.values())
    return _publish(
        RenderRequest(
            command="online-compare",
            out_dir=args.out_dir,
            figures=tuple(args.figure),
            config=config,
            artifacts=artifacts,
            bindings=tuple({**_binding(selection.data, run_id=selection.run_id, profiles=selection.profiles), "label": selection.label} for selection in selections),
            renderers=renderers,
        )
    )


def _execute_replay_compare(args: argparse.Namespace) -> dict[str, Any]:
    config = _config_for(args)
    specs = [_parse_binding(value, parts=5, option="--series") for value in args.series]
    if len(specs) < 2:
        raise PlotError("replay-compare requires at least two --series")
    if len({spec[0] for spec in specs}) != len(specs):
        raise PlotError("comparison labels must be unique")
    resolved_specs: list[tuple[str, Path, Path, str, str]] = []
    for label, raw_source, raw_audit, run_id, profile_id in specs:
        source_path, audit_path = _validate_disjoint_input_leaves(
            (
                (f"source for series {label!r}", Path(raw_source)),
                (f"audit for series {label!r}", Path(raw_audit)),
            )
        )
        resolved_specs.append(
            (label, source_path, audit_path, run_id, profile_id)
        )
    # A source or audit may be intentionally reused for multiple run series,
    # but no leaf assigned to one role may contain a leaf assigned to the
    # other.  Check the complete dynamic cohort before opening any artifact.
    for source_path in sorted({row[1] for row in resolved_specs}):
        for audit_path in sorted({row[2] for row in resolved_specs}):
            _validate_disjoint_input_leaves(
                (("replay source", source_path), ("replay audit", audit_path))
            )
    selections: list[CompareSelection] = []
    sources: list[ArtifactData] = []
    audits: list[ArtifactData] = []
    cache: dict[tuple[str, Path], ArtifactData] = {}
    bindings: list[dict[str, Any]] = []
    for label, source_path, audit_path, run_id, profile_id in resolved_specs:
        source_key = (REPLAY_SOURCE_SCHEMA, source_path)
        source = cache.get(source_key)
        if source is None:
            source = _load_source(source_path)
            cache[source_key] = source
        audit_key = (REPLAY_AUDIT_SCHEMA, audit_path)
        audit = cache.get(audit_key)
        if audit is None:
            audit = _load_artifact(audit_path, schema=REPLAY_AUDIT_SCHEMA)
            cache[audit_key] = audit
        _assert_kind(source, "canonical_replay_source")
        _assert_kind(audit, "canonical_replay_audit")
        _assert_replay_binding(source, audit)
        _unique_run(source, run_id)
        _unique_run(audit, run_id)
        _validate_profiles(audit, [profile_id], run_id=run_id)
        selections.append(CompareSelection(label, audit, run_id, frozenset({profile_id})))
        if source not in sources:
            sources.append(source)
        if audit not in audits:
            audits.append(audit)
        bindings.extend(
            (
                {**_binding(source, run_id=run_id), "label": label},
                {**_binding(audit, run_id=run_id, profiles=[profile_id]), "label": label},
            )
        )
    if len({selection.run_id for selection in selections}) < 2:
        raise PlotError("replay-compare requires at least two distinct run IDs")
    renderers = {
        "policy_intervention_comparison": lambda: _comparison_lines(
            "Replay allocator set-value gain",
            selections,
            (
                artifact_common.MAX_ROLLOUT_FILE,
            ),
            "actual_allocator_gain",
            config,
        ),
        "selected_tree_position_comparison": lambda: _comparison_lines("Replayed selected genealogy depth", selections, "tree_selected_metrics.jsonl", "historical_depth", config),
        "genealogy_comparison": lambda: _comparison_lines(
            "Replayed selected genealogy distance",
            selections,
            "selected_genealogy_pairs.jsonl",
            "genealogy_distance",
            config,
            evidence_kind="replay_evaluated_genealogy",
        ),
    }
    return _publish(
        RenderRequest(
            command="replay-compare",
            out_dir=args.out_dir,
            figures=tuple(args.figure),
            config=config,
            artifacts=tuple([*sources, *audits]),
            bindings=tuple(bindings),
            renderers=renderers,
        )
    )


def _add_render_options(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--figure", action="append", default=[])
    parser.add_argument(
        "--config",
        help="Inline render-only JSON object or path to a JSON file.",
    )


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Render canonical TT audit, replay, and outcome figures locally.")
    subparsers = parser.add_subparsers(dest="command", required=True)

    online_run = subparsers.add_parser("online-run", help="Render one online run's structure and mechanisms.")
    online_run.add_argument("--audit-dir", type=Path, required=True)
    online_run.add_argument("--run-id", required=True)
    _add_render_options(online_run)

    replay_run = subparsers.add_parser("replay-run", help="Render one run's frozen-archive replay mechanisms.")
    replay_run.add_argument("--source-dir", type=Path, required=True)
    replay_run.add_argument("--audit-dir", type=Path, required=True)
    replay_run.add_argument("--run-id", required=True)
    replay_run.add_argument("--profile-id", action="append", default=[])
    _add_render_options(replay_run)

    outcomes = subparsers.add_parser("outcomes", help="Dynamically compare observed source raw-score trajectories.")
    outcomes.add_argument("--run", action="append", default=[])
    outcomes.add_argument("--artifact-run", action="append", default=[])
    outcomes.add_argument("--raw-score-direction", choices=("minimize", "maximize"), required=True)
    outcomes.add_argument("--total-rollouts", type=int, required=True)
    outcomes.add_argument("--reference-line", action="append", default=[])
    outcomes.add_argument("--reference-band", action="append", default=[])
    outcomes.add_argument("--tail-inset-start", type=int)
    outcomes.add_argument("--tail-inset-end", type=int)
    _add_render_options(outcomes)

    online_compare = subparsers.add_parser("online-compare", help="Compare mechanisms across dynamically selected online runs.")
    online_compare.add_argument("--series", action="append", default=[], help="LABEL=ONLINE_AUDIT_DIR::RUN_ID")
    _add_render_options(online_compare)

    replay_compare = subparsers.add_parser("replay-compare", help="Compare replay mechanisms across runs/policies.")
    replay_compare.add_argument(
        "--series",
        action="append",
        default=[],
        help="LABEL=REPLAY_SOURCE_DIR::REPLAY_AUDIT_DIR::RUN_ID::PROFILE_ID",
    )
    _add_render_options(replay_compare)
    return parser


def _execute(args: argparse.Namespace) -> dict[str, Any]:
    dispatch = {
        "online-run": _execute_online_run,
        "replay-run": _execute_replay_run,
        "outcomes": _execute_outcomes,
        "online-compare": _execute_online_compare,
        "replay-compare": _execute_replay_compare,
    }
    return dispatch[args.command](args)


def main(argv: Sequence[str] | None = None) -> None:
    parser = _build_parser()
    args = parser.parse_args(argv)
    if getattr(args, "total_rollouts", 1) <= 0:
        parser.error("--total-rollouts must be positive")
    for field_name in ("tail_inset_start", "tail_inset_end"):
        value = getattr(args, field_name, None)
        if value is not None and value < 0:
            parser.error(f"--{field_name.replace('_', '-')} must be non-negative")
    try:
        _execute(args)
    except (PlotError, StyleError, OSError, ValueError) as exc:
        parser.exit(1, f"error: {exc}\n")


if __name__ == "__main__":
    main()
