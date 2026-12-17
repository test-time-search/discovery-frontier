"""Static views of verified V2 search-tree statistics, without selector replay."""

from __future__ import annotations

import hashlib
import math
import os
import re
import tempfile
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from .plot_style import DEFAULT_PALETTE, matplotlib_modules


PLOT_SCHEMA_VERSION = "search_tree_plot_manifest_v1"
NODE_COLORS = {
    "bootstrap": "#00a2a5",
    "virtual_root": "#475569",
    "retained": "#94a3b8",
    "historical": "#e2e8f0",
    "pool": "#2563eb",
    "selected": "#ea580c",
    "best_lineage": "#7c3aed",
    "unknown": "#d1d5db",
}


def _finite(value: Any) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    number = float(value)
    return number if math.isfinite(number) else None


def _value(row: Mapping[str, Any], path: str) -> float | None:
    value: Any = row
    for field in path.split("."):
        if not isinstance(value, Mapping):
            return None
        value = value.get(field)
    return _finite(value)


def _ordered_rows(run: Mapping[str, Any]) -> list[Mapping[str, Any]]:
    return sorted(
        (row for row in run.get("rollouts", ()) if type(row.get("rollout_id")) is int),
        key=lambda row: row["rollout_id"],
    )


def _name(index: int, run: Mapping[str, Any]) -> str:
    slug = re.sub(r"[^a-zA-Z0-9_-]+", "-", str(run.get("label") or "run")).strip("-")
    digest = hashlib.sha256(str(run["run_id"]).encode()).hexdigest()[:8]
    return f"run_{index:02d}_{slug[:48] or 'run'}_{digest}"


def _save(figure: Any, out_dir: Path, name: str, formats: Sequence[str]) -> list[str]:
    files = []
    for extension in formats:
        destination = out_dir / f"{name}.{extension}"
        if destination.is_symlink():
            raise ValueError(f"plot destination cannot be a symlink: {destination}")
        fd, temporary = tempfile.mkstemp(prefix=f".{name}.", dir=out_dir)
        os.close(fd)
        metadata = (
            {"Date": None, "Creator": PLOT_SCHEMA_VERSION}
            if extension == "svg" else
            {"CreationDate": None, "ModDate": None, "Creator": PLOT_SCHEMA_VERSION}
        )
        try:
            figure.savefig(temporary, format=extension, dpi=180, metadata=metadata, facecolor="white")
            os.replace(temporary, destination)
        finally:
            if os.path.exists(temporary):
                os.unlink(temporary)
        files.append(destination.name)
    return files


def _unavailable(name: str, run_id: str | None, reason: str) -> dict[str, Any]:
    return {"name": name, "run_id": run_id, "status": "not_available", "reason": reason, "files": []}


def _series_panel(axis: Any, rows: Sequence[Mapping[str, Any]], fields: Sequence[tuple[str, str]]) -> dict[str, Any]:
    """Draw supplied values; missing fields remain gaps, never zero counts."""
    available = []
    unavailable = []
    steps = [row["rollout_id"] for row in rows]
    for index, (field, label) in enumerate(fields):
        values = [_value(row, field) for row in rows]
        if not any(value is not None for value in values):
            unavailable.append({"field": field, "reason": "no_finite_observed_values"})
            continue
        axis.plot(
            steps, [float("nan") if value is None else value for value in values],
            label=label, color=DEFAULT_PALETTE[index % len(DEFAULT_PALETTE)],
            marker="o", markersize=3, linewidth=1.5,
        )
        available.append(field)
    axis.set_xlabel("Rollout")
    axis.grid(True, alpha=0.6)
    if available:
        axis.legend(fontsize=8)
    else:
        axis.set_axis_off()
        axis.text(0.5, 0.5, "Not available: no observed values", ha="center", va="center", transform=axis.transAxes)
    return {"status": "available" if available else "not_available", "fields": available, "unavailable_fields": unavailable}


def _line_figure(
    plt: Any, run: Mapping[str, Any], rows: Sequence[Mapping[str, Any]], name: str,
    panels: Sequence[tuple[str, Sequence[tuple[str, str]]]], out_dir: Path, formats: Sequence[str],
) -> dict[str, Any]:
    figure, axes = plt.subplots(len(panels), 1, figsize=(9.2, 3.1 * len(panels)), squeeze=False, constrained_layout=True)
    reports = []
    try:
        for axis, (title, fields) in zip(axes.flat, panels):
            axis.set_title(title)
            reports.append({"title": title, **_series_panel(axis, rows, fields)})
        if not any(row["status"] == "available" for row in reports):
            return {**_unavailable(name, str(run["run_id"]), "no_observed_values_for_panel"), "panels": reports}
        figure.suptitle(f"{run.get('label', run['run_id'])} · {run.get('method', 'Unknown method')}", x=0.02, ha="left")
        return {
            "name": name, "run_id": str(run["run_id"]), "status": "available",
            "reason": None, "panels": reports, "files": _save(figure, out_dir, name, formats),
        }
    finally:
        plt.close(figure)


def _bundle_figure(plt: Any, run: Mapping[str, Any], rows: Sequence[Mapping[str, Any]], name: str, out_dir: Path, formats: Sequence[str]) -> dict[str, Any]:
    bundles = [(row["rollout_id"], bundle) for row in rows for bundle in row.get("bundles", ())]
    if not bundles:
        return _unavailable(name, str(run["run_id"]), "bundle_evidence_unavailable")
    figure, axes = plt.subplots(2, 1, figsize=(9.2, 6.2), constrained_layout=True)
    reports = []
    try:
        for axis, fields in zip(axes, (
            (("expected_rollouts_per_parent", "Nominal offspring budget"), ("observed_child_count", "Observed outcomes"), ("completed_child_count", "Completed non-infra")),
            (("infra_error_count", "Infrastructure outcomes"),),
        )):
            available = []
            for index, (field, label) in enumerate(fields):
                points = [(rollout, _finite(bundle.get(field))) for rollout, bundle in bundles]
                points = [(rollout, value) for rollout, value in points if value is not None]
                if not points:
                    continue
                axis.scatter([point[0] for point in points], [point[1] for point in points], label=label, marker=("o", "x", "+")[index % 3], s=25, alpha=0.75, color=DEFAULT_PALETTE[index])
                available.append(field)
            axis.set_xlabel("Rollout")
            axis.set_ylabel("Offspring per parent bundle")
            axis.grid(True, alpha=0.6)
            if available:
                axis.legend(fontsize=8)
            else:
                axis.set_axis_off()
                axis.text(0.5, 0.5, "Not available: bundle counts missing", ha="center", transform=axis.transAxes)
            reports.append({"status": "available" if available else "not_available", "fields": available})
        if not any(report["fields"] for report in reports):
            return _unavailable(name, str(run["run_id"]), "bundle_count_fields_unavailable")
        figure.suptitle(f"{run.get('label', run['run_id'])} · Bundle observations\nPolicy: {run.get('history_observation_policy') or 'not attested'}", x=0.02, ha="left")
        return {"name": name, "run_id": str(run["run_id"]), "status": "available", "reason": None, "panels": reports, "files": _save(figure, out_dir, name, formats)}
    finally:
        plt.close(figure)


def _snapshot_rollouts(run: Mapping[str, Any], requested: Sequence[int] | None) -> list[int]:
    if requested is not None:
        return sorted(set(requested))
    rows = _ordered_rows(run)
    if not rows:
        return []
    chosen = {rows[-1]["rollout_id"]}
    improvements = [row for row in rows if (_finite(row.get("breakthrough_gain")) or 0) > 0]
    if improvements:
        chosen.add(max(improvements, key=lambda row: float(row["breakthrough_gain"]))["rollout_id"])
    return sorted(chosen)


def _snapshot_figure(plt: Any, run: Mapping[str, Any], rollout: int, name: str, out_dir: Path, formats: Sequence[str]) -> dict[str, Any]:
    snapshots = [row for row in run.get("snapshots", ()) if row.get("rollout_id") == rollout and row.get("phase") == "attempt_final"]
    if len(snapshots) != 1:
        return _unavailable(name, str(run["run_id"]), "attempt_final_snapshot_missing_or_ambiguous")
    snapshot = snapshots[0]
    archive_ids = set(snapshot.get("node_ids", ()))
    visible_ids = archive_ids | set(snapshot.get("historical_node_ids", ()))
    nodes = {node["state_id"]: node for node in run.get("nodes", ()) if node.get("state_id") in visible_ids}
    missing_nodes = sorted(visible_ids - nodes.keys())
    missing_positions = sorted(state_id for state_id, node in nodes.items() if _finite(node.get("x")) is None or _finite(node.get("y")) is None)
    if not nodes or missing_nodes or missing_positions:
        return {**_unavailable(name, str(run["run_id"]), "snapshot_nodes_or_layout_unavailable"), "missing_node_ids": missing_nodes, "missing_position_ids": missing_positions}
    figure, axis = plt.subplots(figsize=(11, 7), constrained_layout=True)
    try:
        selected = set(snapshot.get("selected_ids", ()))
        pool = set(snapshot.get("pool_ids", ()))
        rollout_row = next((row for row in run.get("rollouts", ()) if row.get("rollout_id") == rollout), {})
        best_ids = set(rollout_row.get("best_child_ids", ()))
        best_children = [child for child in run.get("offspring", ()) if child.get("child_attempt_id") in best_ids]
        best_state_ids = set(rollout_row.get("best_state_ids", [])) | {child.get("child_state_id") for child in best_children}
        # Unretained evaluated offspring need not have archive state nodes.
        # Preserve their observed parent lineage without inventing child nodes.
        parent_fallback_ids = {
            child.get("parent_state_id") for child in best_children
            if child.get("child_state_id") not in nodes and child.get("parent_state_id") in nodes
        }
        best_state_ids.update(child.get("parent_state_id") for child in best_children
                              if child.get("parent_state_id") in nodes)
        best_paths = {
            ancestor
            for state_id in best_state_ids if state_id in nodes
            for ancestor in (nodes[state_id].get("historical_lineage_path") or ())
        }
        best_paths.update(state_id for state_id in best_state_ids if state_id in nodes)
        for edge in run.get("edges", ()):
            parent, child = edge.get("parent_state_id"), edge.get("child_state_id")
            edge_rollout = edge.get("rollout_id")
            if parent in nodes and child in nodes and (type(edge_rollout) is not int or edge_rollout <= rollout):
                axis.plot([nodes[parent]["x"], nodes[child]["x"]], [nodes[parent]["y"], nodes[child]["y"]], color="#cbd5e1", linewidth=0.8, zorder=1)
        groups: dict[str, list[Mapping[str, Any]]] = {}
        for state_id, node in nodes.items():
            role = str(node.get("role") or "")
            kind = "virtual_root" if role == "virtual_problem_root" else "selected" if state_id in selected else "pool" if state_id in pool else "bootstrap" if role in {"initial", "bootstrap", "initial_state"} else "retained" if state_id in archive_ids else "historical" if node.get("historical_lineage_path") else "unknown"
            groups.setdefault(kind, []).append(node)
        for kind in ("virtual_root", "bootstrap", "historical", "retained", "pool", "selected", "unknown"):
            points = groups.get(kind, ())
            if not points:
                continue
            axis.scatter([node["x"] for node in points], [node["y"] for node in points], s=38 if kind == "selected" else 19, color=NODE_COLORS[kind], edgecolors="#475569", marker="D" if kind == "virtual_root" else "o", linewidths=0.45, label=kind.replace("_", " "), zorder=3)
        if best_paths:
            highlighted = [nodes[state_id] for state_id in sorted(best_paths) if state_id in nodes]
            label = "Best observed child lineage" + (" (known parent)" if parent_fallback_ids else "")
            axis.scatter([node["x"] for node in highlighted], [node["y"] for node in highlighted], s=70, facecolors="none", edgecolors=NODE_COLORS["best_lineage"], linewidths=1.3, label=label, zorder=4)
        unmapped_best_ids = [child.get("child_attempt_id") for child in best_children if child.get("child_state_id") not in nodes]
        if unmapped_best_ids:
            axis.text(0.01, 0.01, f"{len(unmapped_best_ids)} best offspring absent from this archive view", transform=axis.transAxes, fontsize=8)
        axis.invert_yaxis()
        membership_available = snapshot.get("status") != "unavailable"
        scope_label = "Observed genealogy at attempt final" if membership_available else "Observed genealogy · archive membership unavailable"
        axis.set_title(f"{run.get('label', run['run_id'])} · {run.get('method')} · Rollout {rollout}\n{scope_label}")
        axis.set_xlabel("Stable genealogy layout")
        axis.set_ylabel("Genealogy depth / layout y")
        axis.legend(loc="best", fontsize=8)
        axis.grid(False)
        return {"name": name, "run_id": str(run["run_id"]), "rollout_id": rollout, "phase": "attempt_final", "status": "available", "reason": None, "archive_membership_status": "available" if membership_available else "not_available", "archive_membership_reason": snapshot.get("reason") if not membership_available else None, "node_count": len(nodes), "best_offspring_outside_snapshot": unmapped_best_ids, "best_lineage_node_ids": sorted(best_paths & nodes.keys()), "best_parent_fallback_ids": sorted(parent_fallback_ids), "files": _save(figure, out_dir, name, formats)}
    finally:
        plt.close(figure)


def _method_figure(plt: Any, run: Mapping[str, Any], rows: Sequence[Mapping[str, Any]], name: str, out_dir: Path, formats: Sequence[str]) -> dict[str, Any]:
    composition_keys = sorted({key for row in rows for key, value in (row.get("quality_composition") or {}).items() if _finite(value) is not None})
    is_puct = str(run.get("method") or "").startswith("puct_")
    detail_fields = (
        (("puct_q", "Q"), ("puct_bonus", "PUCT bonus"), ("puct_score", "PUCT score")),
        (("puct_visit_count", "Parent visits"),),
    ) if is_puct else (
        (("quality_score", "DFT quality"), ("parent_prior", "Parent prior")),
        (("exact_evidence_count", "Exact parent bundles"),),
    )
    figure, axes = plt.subplots(4, 1, figsize=(9.2, 11.5), constrained_layout=True)
    reports = []
    try:
        axes[0].set_title("Producer quality branches")
        reports.append(_series_panel(axes[0], rows, tuple((f"quality_composition.{key}", key.replace("_", " ")) for key in composition_keys)))
        axes[1].set_title("Selection versus recorded baseline")
        reports.append(_series_panel(axes[1], rows, (("selection_comparison.overlap_count", "Overlap count"), ("selection_comparison.selected_count", "Selected count"))))
        details = [(row["rollout_id"], detail) for row in rows for detail in (row.get("method_details") or ())]
        for axis, fields in zip(axes[2:], detail_fields):
            available = []
            for index, (field, label) in enumerate(fields):
                points = [(step, _finite(detail.get(field))) for step, detail in details]
                points = [(step, value) for step, value in points if value is not None]
                if not points:
                    continue
                axis.scatter([step for step, _ in points], [value for _, value in points], label=label, alpha=0.7, s=16, color=DEFAULT_PALETTE[index])
                available.append(field)
            axis.set_title("Selected parent attestations")
            axis.set_xlabel("Rollout")
            axis.grid(True, alpha=0.6)
            if available:
                axis.legend(fontsize=8)
            else:
                axis.set_axis_off()
                axis.text(0.5, 0.5, "Not available: selected-parent fields missing", ha="center", transform=axis.transAxes)
            reports.append({"status": "available" if available else "not_available", "fields": available})
        if not any(report["status"] == "available" for report in reports):
            return {**_unavailable(name, str(run["run_id"]), "method_attestations_unavailable"), "panels": reports}
        figure.suptitle(f"{run.get('label', run['run_id'])} · {run.get('method')} · Recorded method behavior", x=0.02, ha="left")
        return {"name": name, "run_id": str(run["run_id"]), "status": "available", "reason": None, "panels": reports, "files": _save(figure, out_dir, name, formats)}
    finally:
        plt.close(figure)


def _comparison_figure(plt: Any, bundle: Mapping[str, Any], out_dir: Path, formats: Sequence[str], *,
                       comparison: Mapping[str, Any] | None = None,
                       name: str = "comparable_best_so_far") -> dict[str, Any]:
    if comparison is None:
        comparison = bundle.get("comparison") or {}
    if comparison.get("eligible") is not True:
        return _unavailable(name, None, str(comparison.get("reason") or "run_comparison_not_attested"))
    start, end = comparison.get("common_start"), comparison.get("common_end")
    if type(start) is not int or type(end) is not int or end < start:
        return _unavailable(name, None, "common_observed_horizon_unavailable")
    included = set(comparison.get("run_ids") or ())
    runs = [run for run in bundle.get("runs", ()) if run["run_id"] in included]
    if len(runs) < 2:
        return _unavailable(name, None, "comparison_requires_two_runs")
    figure, axis = plt.subplots(figsize=(9.2, 5.5), constrained_layout=True)
    plotted = []
    try:
        for index, run in enumerate(runs):
            rows = [row for row in _ordered_rows(run) if start <= row["rollout_id"] <= end]
            values = [_finite(row.get("best_so_far")) for row in rows]
            if not any(value is not None for value in values):
                continue
            axis.plot([row["rollout_id"] for row in rows], [float("nan") if value is None else value for value in values], label=f"{run.get('label', run['run_id'])} · {run.get('method')}", color=DEFAULT_PALETTE[index % len(DEFAULT_PALETTE)], marker="o", markersize=3)
            plotted.append(run["run_id"])
        if len(plotted) < 2:
            return _unavailable(name, None, "fewer_than_two_runs_have_observed_scores")
        task_label = runs[0].get("task", {}).get("task_id")
        task_title = f" · {task_label}" if task_label else ""
        axis.set_title(f"Best so far{task_title} · common observed rollouts {start}–{end}")
        axis.set_xlabel("Rollout")
        axis.set_ylabel(f"Raw score ({runs[0].get('task', {}).get('direction', 'direction unavailable')})")
        axis.legend(fontsize=8)
        axis.grid(True, alpha=0.6)
        return {"name": name, "run_id": None, "run_ids": plotted, "status": "available", "reason": None, "common_start": start, "common_end": end, "files": _save(figure, out_dir, name, formats)}
    finally:
        plt.close(figure)


def _comparison_figures(plt: Any, bundle: Mapping[str, Any], out_dir: Path,
                        formats: Sequence[str]) -> list[dict[str, Any]]:
    comparison = bundle.get("comparison") or {}
    groups = comparison.get("groups")
    if not isinstance(groups, list) or not groups:
        return [_comparison_figure(plt, bundle, out_dir, formats)]
    reports = []
    for index, group in enumerate(groups, start=1):
        name = "comparable_best_so_far"
        if len(groups) > 1:
            name += f"_group_{index:02d}"
        report = _comparison_figure(plt, bundle, out_dir, formats, comparison=group, name=name)
        reports.append({**report, "comparison_group_index": index,
                        "comparison_group_run_ids": list(group.get("run_ids") or ())})
    return reports


def _allocation_figure(plt: Any, run: Mapping[str, Any], rows: Sequence[Mapping[str, Any]], name: str, out_dir: Path, formats: Sequence[str]) -> dict[str, Any]:
    traces = [
        (row["rollout_id"], trace)
        for row in rows for detail in (row.get("method_details") or ())
        for trace in (detail.get("allocation_trace") or ())
        if trace.get("selected_at_slot") is True
    ]
    if not traces:
        return _unavailable(name, str(run["run_id"]), "selected_allocation_trace_unavailable_or_not_applicable")
    panels = [
        ("Selected allocation steps", (("allocation_score", "Allocation score"), ("marginal_gain", "Marginal gain"))),
        ("Recorded allocation coefficient", (("effective_lambda", "Effective lambda"),)),
    ]
    feature_fields = (
        ("covered_best_before", "covered_best", "Covered best before"),
        ("covered_best_after", "covered_best", "Covered best after"),
    )
    figure, axes = plt.subplots(3, 1, figsize=(9.2, 8.8), constrained_layout=True)
    reports = []
    try:
        for axis, (title, fields) in zip(axes, panels):
            available = []
            for index, (field, label) in enumerate(fields):
                points = [(step, _finite(trace.get(field))) for step, trace in traces]
                points = [(step, value) for step, value in points if value is not None]
                if points:
                    axis.scatter([step for step, _ in points], [value for _, value in points], label=label, alpha=0.7, s=17, color=DEFAULT_PALETTE[index])
                    available.append(field)
            reports.append({"title": title, "status": "available" if available else "not_available", "fields": available})
            axis.set_title(title)
        available = []
        for index, (field, value_key, label) in enumerate(feature_fields):
            points = [(step, _finite(feature.get(value_key))) for step, trace in traces for feature in (trace.get(field) or ())]
            points = [(step, value) for step, value in points if value is not None]
            if points:
                axes[2].scatter([step for step, _ in points], [value for _, value in points], label=label, alpha=0.55, s=15, marker=("o", "x")[index], color=DEFAULT_PALETTE[index])
                available.append(field)
        axes[2].set_title("Recorded feature values at selected slots · each point is one feature")
        reports.append({"status": "available" if available else "not_available", "fields": available})
        for axis, report in zip(axes, reports):
            axis.set_xlabel("Rollout")
            axis.grid(True, alpha=0.6)
            if report["fields"]:
                axis.legend(fontsize=8)
            else:
                axis.set_axis_off()
                axis.text(0.5, 0.5, "Not available: allocation fields missing", ha="center", transform=axis.transAxes)
                report["reason"] = "recorded_allocation_fields_unavailable"
        if not any(report["fields"] for report in reports):
            return {**_unavailable(name, str(run["run_id"]), "recorded_allocation_fields_unavailable"), "panels": reports}
        figure.suptitle(f"{run.get('label', run['run_id'])} · {run.get('method')} · Recorded allocation", x=0.02, ha="left")
        return {"name": name, "run_id": str(run["run_id"]), "status": "available", "reason": None, "trace_count": len(traces), "panels": reports, "files": _save(figure, out_dir, name, formats)}
    finally:
        plt.close(figure)


def render_plots(bundle: dict, out_dir: Path, rollouts: Sequence[int] | None = None, formats: Sequence[str] = ("svg", "pdf")) -> dict:
    """Render only supplied statistics and node coordinates; return file provenance."""
    if bundle.get("schema_version") != "search_tree_view_v1":
        raise ValueError("search-tree plots require a search_tree_view_v1 bundle")
    formats = tuple(dict.fromkeys(formats))
    if not formats or any(value not in {"svg", "pdf"} for value in formats):
        raise ValueError("search-tree plot formats must be svg and/or pdf")
    if rollouts is not None and any(type(value) is not int or value < 0 for value in rollouts):
        raise ValueError("snapshot rollouts must be non-negative integers")
    runs = bundle.get("runs")
    if not isinstance(runs, list) or any(not isinstance(run, Mapping) or not isinstance(run.get("run_id"), str) for run in runs):
        raise ValueError("search-tree view requires runs with explicit run_id")
    if len({run["run_id"] for run in runs}) != len(runs):
        raise ValueError("search-tree view contains duplicate run_id")
    out_dir = Path(out_dir)
    if out_dir.is_symlink():
        raise ValueError("search-tree plot directory cannot be a symlink")
    out_dir.mkdir(parents=True, exist_ok=True)
    _, plt = matplotlib_modules()
    reports = []
    chosen_rollouts = {}
    panel_specs = (
        ("best", (("Task score", (("best_so_far", "Best so far"), ("raw_best", "Rollout best"))),)),
        ("growth", (("Archive and observed genealogy", (("counts.retained", "Current retained archive"), ("tree.archive_node_count", "Historical archive states"), ("tree.genealogy_node_count", "Observed genealogy nodes"))),)),
        ("depth_branch_leaf", (
            ("Genealogy depth", (("tree.max_depth", "Maximum depth"), ("tree.mean_depth", "Mean depth"))),
            ("Mean branching", (("tree.mean_branching", "Mean branching"),)),
            ("Leaf fraction", (("tree.leaf_fraction", "Leaf fraction"),)),
        )),
        ("source_pool_selected", (("Parent selection sets", (("counts.candidate", "Candidate source"), ("counts.pool", "Candidate pool"), ("counts.selected", "Selected parents"))),)),
        ("pairs", (
            ("Pair evidence", (("pairs.known_pair_count", "Known pairs"), ("pairs.unknown_pair_count", "Unknown pairs"))),
            ("Known pair geometry", (("pairs.mean_distance", "Mean distance"),)),
            ("Known pair relationships", (("pairs.sibling_fraction", "Sibling fraction"), ("pairs.ancestor_fraction", "Ancestor fraction"))),
        )),
        ("outcomes", (("Offspring outcomes", (("counts.offspring", "Offspring"), ("counts.completed", "Completed non-infra"), ("counts.infra", "Infrastructure failure"), ("counts.finite_reward", "Finite task observations"))),)),
    )
    for index, run in enumerate(runs, start=1):
        prefix = _name(index, run)
        rows = _ordered_rows(run)
        for suffix, panels in panel_specs:
            reports.append(_line_figure(plt, run, rows, f"{prefix}_{suffix}", panels, out_dir, formats))
        reports.append(_bundle_figure(plt, run, rows, f"{prefix}_bundles", out_dir, formats))
        retention_keys = sorted({key for row in rows for key, value in (row.get("retention_counts") or {}).items() if _finite(value) is not None})
        reports.append(_line_figure(plt, run, rows, f"{prefix}_retention", (("Recorded retention events", tuple((f"retention_counts.{key}", key.replace("_", " ")) for key in retention_keys)),), out_dir, formats))
        reports.append(_method_figure(plt, run, rows, f"{prefix}_method", out_dir, formats))
        reports.append(_allocation_figure(plt, run, rows, f"{prefix}_allocation", out_dir, formats))
        selected_rollouts = _snapshot_rollouts(run, rollouts)
        chosen_rollouts[str(run["run_id"])] = selected_rollouts
        for rollout in selected_rollouts:
            reports.append(_snapshot_figure(plt, run, rollout, f"{prefix}_snapshot_{rollout:04d}", out_dir, formats))
    reports.extend(_comparison_figures(plt, bundle, out_dir, formats))
    return {
        "schema_version": PLOT_SCHEMA_VERSION,
        "source_schema_version": bundle["schema_version"],
        "formats": list(formats), "snapshot_rollouts": chosen_rollouts,
        "plots": reports,
        "files": [filename for report in reports for filename in report["files"]],
    }
