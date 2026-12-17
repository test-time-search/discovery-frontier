"""Evidence-scoped structural statistics for normalized Search Tree V2 runs.

This module consumes facts, not the viewer's sampled geometry.  It neither
loads files nor evaluates programs.  Child attempts are indexed once; pairs
of selected ancestors are reduced online rather than materialized.
"""
from __future__ import annotations

from collections import Counter, defaultdict, deque
from copy import deepcopy
import math

from .genealogy import PROBLEM_ROOT_ID


SCHEMA_VERSION = "search_tree_structure_v2"


def _finite(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def _ratio(numerator, denominator):
    return numerator / denominator if denominator else None


def _quantile(values, fraction):
    """Linear interpolation at (n - 1) * fraction, including singleton samples."""
    if not values:
        return None
    ordered = sorted(values)
    position = (len(ordered) - 1) * fraction
    lower = int(position)
    upper = min(lower + 1, len(ordered) - 1)
    return ordered[lower] + (ordered[upper] - ordered[lower]) * (position - lower)


def _effective(counter):
    total = sum(counter.values())
    return total * total / sum(value * value for value in counter.values()) if total else None


def _valid(child):
    return (child.get("evaluation_completed") is True and not child.get("infra_excluded")
            and child.get("correctness") is True and _finite(child.get("raw_score")))


def _outcome_counts(children):
    """Mutually exclusive raw-evaluation categories; buffer disposition is orthogonal."""
    counts = dict.fromkeys(("valid_count", "invalid_count", "unknown_correctness_count", "infra_count",
                           "incomplete_count", "nonfinite_score_count", "inserted_count",
                           "noninserted_count", "insertion_unknown_count", "completed_count"), 0)
    for child in children:
        if child.get("infra_excluded"):
            category = "infra_count"
        elif child.get("correctness") is False:
            category = "invalid_count"
        elif child.get("correctness") is not True:
            category = "unknown_correctness_count"
        elif child.get("evaluation_completed") is not True:
            category = "incomplete_count"
        elif not _finite(child.get("raw_score")):
            category = "nonfinite_score_count"
        else:
            category = "valid_count"
        counts[category] += 1
        if child.get("evaluation_completed") is True and not child.get("infra_excluded"):
            counts["completed_count"] += 1
        insertion = child.get("inserted")
        counts["inserted_count" if insertion is True else "noninserted_count" if insertion is False
               else "insertion_unknown_count"] += 1
    return counts


def _path_info(node, nodes, *, ancestors=True):
    if not node:
        return None, None
    sid = node["state_id"]
    path = node.get("historical_lineage_path")
    if (not isinstance(path, list) or not path or path[-1] != sid
            or len(set(path)) != len(path) or nodes.get(path[0], {}).get("role") != "bootstrap"):
        return None, None
    if any(ancestor not in nodes for ancestor in path):
        return None, None
    depth = len(path) - 1
    if not ancestors:
        return depth, None
    ancestors = set()
    for ancestor in path[:-1]:
        fact = nodes[ancestor]
        if ancestor == PROBLEM_ROOT_ID or fact.get("role") == "bootstrap":
            continue
        # A lineage-only identifier is a real path attestation, but its role
        # cannot be silently assumed to be an evidenced generated state.
        if fact.get("state_evidenced") is not True:
            return depth, None
        ancestors.add(ancestor)
    return depth, ancestors


def _depth_fields(prefix, ids, depths):
    values = [depths[sid] for sid in ids if depths.get(sid) is not None]
    return {f"{prefix}p50": _quantile(values, .5), f"{prefix}p90": _quantile(values, .9),
            f"{prefix}max": max(values) if values else None,
            f"{prefix}known_count": len(values), f"{prefix}unknown_count": len(ids) - len(values)}


def _ancestor_overlap(selected, ancestor_sets):
    known = unknown = empty = 0
    total = 0.0
    for i, left in enumerate(selected):
        for right in selected[i + 1:]:
            a, b = ancestor_sets.get(left), ancestor_sets.get(right)
            if a is None or b is None:
                unknown += 1
                continue
            union_size = len(a | b)
            if not union_size:
                empty += 1
                continue
            known += 1
            total += len(a & b) / union_size
    return {"selected_ancestor_overlap": _ratio(total, known),
            "selected_ancestor_overlap_known_count": known,
            "selected_ancestor_overlap_unknown_count": unknown,
            "selected_ancestor_overlap_empty_count": empty,
            "selected_ancestor_overlap_sum": total}


def _summarize_rows(output_rows, selections, window):
    final = output_rows[-1] if output_rows else {}
    complete = all(row["selection_evidence_complete"] for row in output_rows)
    total_reused = sum(selection["reused_from_previous_rollout"] is True for selection in selections)
    duplicate = sum(row["same_batch_duplicate_count"] or 0 for row in output_rows)
    all_counts = Counter(selection["parent_state_id"] for selection in selections)
    overlap_known = sum(row["selected_ancestor_overlap_known_count"] or 0 for row in output_rows)
    overlap_sum = sum(row["selected_ancestor_overlap_sum"] or 0 for row in output_rows)
    pair_known = sum(row["selected_pair_known_count"] or 0 for row in output_rows)
    distance_sum = sum((row["selected_pair_distance"] or 0) * (row["selected_pair_known_count"] or 0) for row in output_rows)
    by_k = defaultdict(lambda: {"selection_count": 0, "attempt_count": 0, "valid_count": 0,
        "parent_improvement_known_count": 0, "parent_improvement_count": 0, "frontier_selection_count": 0,
        "parent_gain_sum": 0.0})
    for selection in selections:
        group = by_k[selection["selection_index"]]
        for key in ("attempt_count", "valid_count"):
            group[key] += selection[key]
        group["selection_count"] += 1
        group["parent_improvement_known_count"] += selection["parent_improvement_known"]
        group["parent_improvement_count"] += selection["improved_parent"] is True
        group["frontier_selection_count"] += selection["new_frontier"]
        if selection["parent_improvement_known"]:
            group["parent_gain_sum"] += selection["parent_gain"]
    kth = []
    for k, group in sorted(by_k.items()):
        kth.append({"selection_index": k, "selection_number": k, **group,
                    "valid_rate": _ratio(group["valid_count"], group["attempt_count"]),
                    "valid_child_rate": _ratio(group["valid_count"], group["attempt_count"]),
                    "parent_improvement_rate": _ratio(group["parent_improvement_count"], group["parent_improvement_known_count"]),
                    "mean_parent_improvement": _ratio(group["parent_gain_sum"], group["parent_improvement_known_count"]),
                    "frontier_selection_rate": _ratio(group["frontier_selection_count"], group["selection_count"])})
    return {"final_best_raw": final.get("best_so_far"),
            "final_admitted_best_raw": final.get("admitted_best_so_far"),
            "representative_state_id": final.get("representative_state_id"),
            "representative_status": final.get("representative_status"),
            "final_budget": final.get("evaluations_cumulative", 0),
            "parent_reuse_rate": _ratio(total_reused, len(selections)) if complete else None,
            "parent_reuse_count": total_reused, "parent_reuse_denominator": len(selections),
            "same_batch_duplicate_count": duplicate,
            "same_batch_duplicate_rate": _ratio(duplicate, len(selections)) if complete else None,
            "parent_effective_count": final.get("parent_effective_count"),
            "parent_effective_count_all": _effective(all_counts) if complete else None,
            "parent_effective_window_slots": final.get("parent_effective_window_slots"),
            "parent_effective_window": window, "depth_p90": final.get("depth_p90"),
            "depth_max": final.get("depth_max"), "archive_count": final.get("archive_count"),
            "pool_count": final.get("pool_count"),
            "selected_ancestor_overlap": _ratio(overlap_sum, overlap_known),
            "selected_ancestor_overlap_known_count": overlap_known,
            "selected_ancestor_overlap_unknown_count": sum(row["selected_ancestor_overlap_unknown_count"] or 0 for row in output_rows),
            "selected_ancestor_overlap_empty_count": sum(row["selected_ancestor_overlap_empty_count"] or 0 for row in output_rows),
            "selected_pair_distance": _ratio(distance_sum, pair_known),
            "selected_pair_known_count": pair_known,
            "selected_pair_unknown_count": sum(row["selected_pair_unknown_count"] or 0 for row in output_rows),
            "selection_coverage_complete": complete, "selection_yield_by_index": kth,
            **{key: final.get(key, 0) for key in ("strict_improvement_count", "performance_strict_improvement_count",
                "branch_switch_count", "branch_transition_known_count", "branch_transition_unavailable_count")},
            "branch_switch_rate": _ratio(final.get("branch_switch_count", 0), final.get("branch_transition_known_count", 0))}


def summarize_prefix(analysis, rollout_id):
    """Same summary estimands as analyze_run, restricted to an observed prefix."""
    if not isinstance(rollout_id, int) or isinstance(rollout_id, bool):
        raise ValueError("rollout_id must be an observed integer rollout ID")
    rows = [row for row in analysis["rollouts"] if row["rollout_id"] <= rollout_id]
    if not rows or rows[-1]["rollout_id"] != rollout_id:
        raise ValueError("rollout_id must be an observed integer rollout ID")
    selections = [row for row in analysis["selections"] if row["rollout_id"] <= rollout_id]
    return _summarize_rows(rows, selections, analysis["summary"]["parent_effective_window"])


def analyze_run(run, *, record=None, window=5):
    """Return structural analysis without mutating a normalized, validated run.

    Missing facts produce null values and explicit observation denominators.
    ``window`` is a number of rollout IDs, not child attempts or chosen nodes.
    """
    if not isinstance(window, int) or isinstance(window, bool) or window < 1:
        raise ValueError("window must be a positive integer")
    if not isinstance(run.get("offspring"), list) or "_detail_chunks" in run:
        raise ValueError("analyze_run requires the complete normalized run, not HTML core")
    from .search_tree_frontier import derive_frontier_events

    warnings = set()
    if run.get("scope") == "single_attempt":
        warnings.add("Single-attempt scope: reuse and history describe only the observed leaf, not the full run.")
    rows = sorted(run.get("rollouts", []), key=lambda row: row["rollout_id"])
    snapshots = {(row["rollout_id"], row["phase"]): row for row in run.get("snapshots", [])}
    nodes = {node["state_id"]: node for node in run.get("nodes", [])}
    evidenced = {sid for sid, node in nodes.items()
                 if node.get("state_evidenced") is True and sid != PROBLEM_ROOT_ID}
    generated = {sid for sid in evidenced if nodes[sid].get("role") not in
                 {"bootstrap", "virtual_problem_root", "lineage_only_ancestor"}}
    depths, ancestor_sets = {}, {}
    for sid, node in nodes.items():
        depths[sid], _ = _path_info(node, nodes, ancestors=False)
    children_by_rollout, children_by_selection = defaultdict(list), defaultdict(list)
    for child in run["offspring"]:
        children_by_rollout[child["rollout_id"]].append(child)
        children_by_selection[child.get("parent_selection_id")].append(child)
    generated_by_rollout = defaultdict(set)
    for edge in run.get("edges", []):
        if edge.get("kind") == "generation" and edge.get("child_state_id") in generated:
            generated_by_rollout[edge["rollout_id"]].add(edge["child_state_id"])
    frontier = derive_frontier_events(run)
    frontier_rows = {row["rollout_id"]: row for row in frontier["rollouts"]}
    # Allocation yield continues to count all valid discoveries, independently
    # of admission or which tied node represents the structural best path.
    frontier_children = {child_id for event in frontier["performance_events"] if event.get("kind") == "improvement"
                         for child_id in event.get("child_ids", [])}
    direction = run.get("task", {}).get("direction")
    optimize = min if direction == "minimize" else max if direction == "maximize" else None
    if optimize is None:
        warnings.add("Raw-score direction is unavailable; child improvement observations are unavailable.")
    parents = {}
    selections, output_rows = [], []
    seen_selection_ids = set()
    seen_parents = set()
    rolling = deque()
    rolling_counts = Counter()
    budget = 0
    selection_coverage_complete = True

    for source_row in rows:
        rid = source_row["rollout_id"]
        before = snapshots.get((rid, "selection_input"))
        after = snapshots.get((rid, "attempt_final"))
        details = before.get("selection_details") if before else None
        selection_available = isinstance(details, list)
        selected_events = []
        selection_unknown = 0
        if selection_available:
            for detail in details:
                selection = detail.get("selection") or {}
                selection_id = selection.get("parent_selection_id")
                sid = selection.get("selected_state_id") or detail.get("state_id")
                if not selection_id or not sid:
                    selection_unknown += 1
                    continue
                if selection_id in seen_selection_ids:
                    continue
                seen_selection_ids.add(selection_id)
                selected_events.append((detail, selection, selection_id, sid))
            selected_events.sort(key=lambda item: (item[1].get("selector_slot")
                                                  if _finite(item[1].get("selector_slot")) else math.inf,
                                                  item[2]))
        else:
            warnings.add("Some selection-input details are unavailable; selection statistics carry partial coverage.")
        complete_selection = selection_available and not selection_unknown
        selection_coverage_complete &= complete_selection
        selected = [item[3] for item in selected_events]
        for sid in selected:
            if sid not in ancestor_sets:
                _, ancestor_sets[sid] = _path_info(nodes.get(sid), nodes)
        counts = Counter(selected)
        reused = sum(count for sid, count in counts.items() if sid in seen_parents)
        duplicate = len(selected) - len(counts)
        rolling.append((rid, counts, complete_selection))
        rolling_counts.update(counts)
        while rolling and rolling[0][0] < rid - window + 1:
            _, removed, _ = rolling.popleft()
            rolling_counts.subtract(removed)
            rolling_counts += Counter()  # discard zero counts
        window_complete = all(item[2] for item in rolling)

        children = children_by_rollout[rid]
        budget += len(children)
        outcomes = _outcome_counts(children)
        archive_known = after is not None and after.get("status") == "available"
        input_archive_known = before is not None and before.get("status") == "available"
        archive = set(after.get("node_ids", [])) if archive_known else set()
        input_archive = set(before.get("node_ids", [])) if input_archive_known else set()
        history_known = after is not None and isinstance(after.get("historical_node_ids"), list)
        historical = set(after["historical_node_ids"]) if history_known else set()
        historical_evidenced = historical & evidenced
        historical_generated = historical & generated
        pool_known = before is not None and isinstance(before.get("pool_ids"), list)
        pool = set(before["pool_ids"]) if pool_known else set()
        overlap = _ancestor_overlap(selected, ancestor_sets)
        pairs = source_row.get("pairs") or {}
        known_pairs = pairs.get("known_pair_count")
        distance = pairs.get("mean_distance")
        row = {"rollout_id": rid, "evaluations_cumulative": budget, "attempt_count": len(children),
               "selected_count": len(selected) if selection_available else None,
               "selection_unknown_count": selection_unknown if selection_available else None,
               "selection_evidence_complete": complete_selection,
               "selected_unique_count": len(counts) if selection_available else None,
               "parent_reuse_count": reused if selection_coverage_complete else None,
               "parent_reuse_denominator": len(selected),
               "parent_reuse_rate": _ratio(reused, len(selected)) if selection_coverage_complete else None,
               "same_batch_duplicate_count": duplicate if complete_selection else None,
               "same_batch_duplicate_rate": _ratio(duplicate, len(selected)) if complete_selection else None,
               "parent_effective_count": _effective(rolling_counts) if window_complete else None,
               "parent_effective_window": window, "parent_effective_window_start": max(rid - window + 1, rows[0]["rollout_id"]),
               "parent_effective_window_rollouts": len(rolling),
               "parent_effective_window_slots": sum(rolling_counts.values()),
               "parent_effective_window_known_rollouts": sum(item[2] for item in rolling),
               "archive_count": len(archive) if archive_known else None,
               "archive_evidenced_count": len(archive & evidenced) if archive_known else None,
               "archive_generated_count": len(archive & generated) if archive_known else None,
               "pool_count": len(pool) if pool_known else None,
               "pool_evidenced_count": len(pool & evidenced) if pool_known else None,
               "historical_state_count": len(historical_evidenced) if history_known else None,
               "historical_generated_count": len(historical_generated) if history_known else None,
               "historical_lineage_only_count": len(historical - evidenced - {PROBLEM_ROOT_ID}) if history_known else None,
               "new_state_count": len(generated_by_rollout[rid]),
               "archive_members_added_count": len(archive - input_archive) if archive_known and input_archive_known else None,
               "archive_members_exited_count": len(input_archive - archive) if archive_known and input_archive_known else None,
               "inserted_retained_count": sum(child.get("inserted") is True and child.get("child_state_id") in archive
                                               for child in children) if archive_known else None,
               "selected_pair_distance": distance if _finite(distance) else None,
               "selected_pair_known_count": known_pairs if _finite(known_pairs) else None,
               "selected_pair_unknown_count": pairs.get("unknown_pair_count"),
               **outcomes, **overlap,
               **_depth_fields("depth_", historical_generated, depths),
               **_depth_fields("archive_depth_", archive & generated, depths),
               **_depth_fields("selected_depth_", selected, depths)}
        if not history_known:
            for key in list(row):
                if key.startswith("depth_"):
                    row[key] = None
        if not archive_known:
            for key in list(row):
                if key.startswith("archive_depth_"):
                    row[key] = None
        if not selection_available:
            for key in list(row):
                if key.startswith("selected_depth_") or key.startswith("selected_ancestor_overlap"):
                    row[key] = None
        # Auxiliary topology comes from the evidenced, uncollapsed genealogy.
        tree = source_row.get("tree") or {}
        for source, target in (("mean_branching", "mean_branching"), ("leaf_fraction", "leaf_fraction")):
            row[target] = tree.get(source) if tree.get("status") == "available" and _finite(tree.get(source)) else None
        child_counts = Counter(nodes[sid].get("parent_state_id") for sid in historical_generated)
        row.update({"historical_chain_node_count": sum(child_counts[sid] == 1 for sid in historical_generated) if history_known else None,
                    "historical_branch_node_count": sum(child_counts[sid] > 1 for sid in historical_generated) if history_known else None,
                    "historical_leaf_node_count": sum(child_counts[sid] == 0 for sid in historical_generated) if history_known else None})
        row.update({key: value for key, value in frontier_rows.get(rid, {}).items()
                    if key in {"best_so_far", "frontier_gain", "strict_improvement", "strict_improvement_count",
                               "performance_strict_improvement", "performance_strict_improvement_count",
                               "admitted_best_so_far", "admitted_raw_best", "admitted_frontier_gain",
                               "representative_state_id", "representative_child_id", "representative_status",
                               "branch_switch_count", "branch_transition_known_count", "branch_transition_unavailable_count"}})
        for key in ("best_so_far", "frontier_gain", "admitted_best_so_far", "admitted_raw_best", "admitted_frontier_gain",
                    "representative_state_id", "representative_child_id", "representative_status",
                    "branch_switch_count", "branch_transition_known_count", "branch_transition_unavailable_count"):
            row.setdefault(key, None)

        for detail, selection, selection_id, sid in selected_events:
            parent = parents.setdefault(sid, {"state_id": sid, "selection_count": 0,
                "selection_rollouts": [], "selection_intervals": [], "first_selected_rollout": rid,
                "last_selected_rollout": None, "attempt_count": 0, "valid_count": 0,
                "parent_improvement_known_count": 0, "parent_improvement_count": 0,
                "frontier_selection_count": 0, "cross_round_reuse_count": 0})
            previous_rollout = parent["last_selected_rollout"]
            interval = None if previous_rollout is None else rid - previous_rollout
            if interval is not None:
                parent["selection_intervals"].append(interval)
            if not parent["selection_rollouts"] or parent["selection_rollouts"][-1] != rid:
                parent["selection_rollouts"].append(rid)
            parent["selection_count"] += 1
            parent["last_selected_rollout"] = rid
            group = children_by_selection[selection_id]
            valid = [child for child in group if _valid(child)]
            child_best = optimize(child["raw_score"] for child in valid) if valid and optimize else None
            prompt_score = selection.get("prompt_parent_raw_score")
            parent_known = _finite(prompt_score) and optimize is not None and bool(valid)
            improvement = optimize(prompt_score, child_best) != prompt_score if parent_known else None
            frontier_hit = any(child["child_attempt_id"] in frontier_children for child in group)
            selection_row = {"rollout_id": rid, "parent_selection_id": selection_id, "parent_state_id": sid,
                "selector_slot": selection.get("selector_slot", detail.get("slot")),
                "selection_index": parent["selection_count"], "selection_number": parent["selection_count"],
                "previous_selection_interval": interval,
                "reused_from_previous_rollout": sid in seen_parents if selection_coverage_complete else None,
                "attempt_count": len(group),
                "valid_count": len(valid), "child_best_raw": child_best,
                "prompt_parent_raw_score": prompt_score if _finite(prompt_score) else None,
                "parent_improvement_known": parent_known, "improved_parent": improvement,
                "parent_gain": ((prompt_score - child_best) if direction == "minimize" else (child_best - prompt_score)) if parent_known else None,
                "new_frontier": frontier_hit, "depth": depths.get(sid)}
            selections.append(selection_row)
            parent["attempt_count"] += len(group)
            parent["valid_count"] += len(valid)
            parent["parent_improvement_known_count"] += parent_known
            parent["parent_improvement_count"] += improvement is True
            parent["frontier_selection_count"] += frontier_hit
            parent["cross_round_reuse_count"] += sid in seen_parents
        seen_parents.update(counts)
        output_rows.append(row)

    for parent in parents.values():
        parent["selected_rollout_count"] = len(parent["selection_rollouts"])
        parent["mean_selection_interval"] = _ratio(sum(parent["selection_intervals"]), len(parent["selection_intervals"]))
        parent["valid_rate"] = _ratio(parent["valid_count"], parent["attempt_count"])
        parent["parent_improvement_rate"] = _ratio(parent["parent_improvement_count"], parent["parent_improvement_known_count"])
    summary = _summarize_rows(output_rows, selections, window)
    kth = summary["selection_yield_by_index"]
    if not selection_coverage_complete:
        warnings.add("Parent reuse and rolling effective counts require all selected slots in their reported scope.")
    if any(row["archive_count"] is None for row in output_rows):
        warnings.add("Archive membership is unavailable for some rollouts; absence is not zero occupancy.")
    if any(row["unknown_correctness_count"] for row in output_rows):
        warnings.add("Unknown correctness is excluded from valid-child and frontier observations.")
    return {"schema_version": SCHEMA_VERSION, "run_id": run.get("run_id"), "method": run.get("method"),
            "task": deepcopy(run.get("task", {})), "record": deepcopy(record),
            "coverage": {**deepcopy(run.get("coverage", {})), "scope": run.get("scope"),
                         "analyzed_rollouts": len(output_rows), "selection_events": len(selections),
                         "selection_complete": selection_coverage_complete},
            "rollouts": output_rows, "parents": [parents[sid] for sid in sorted(parents)],
            "selections": selections, "best_events": deepcopy(frontier["events"]),
            "performance_events": deepcopy(frontier["performance_events"]),
            "selection_order_summary": kth,
            "summary": summary, "definitions": {
                "evaluations_cumulative": "Recorded child attempts, including invalid, unknown, incomplete and infrastructure outcomes; not successful evaluations.",
                "depth": "Bootstrap depth is zero. Main and archive depth summaries use evidenced generated states only; selected depth includes selected bootstrap states. Percentiles use linear interpolation at (n-1)*p.",
                "archive": "Attempt-final membership; pool is the selection-input pool. Counts include real bootstrap states. Member exits are a snapshot set difference, not eviction-event counts.",
                "historical_state_count": "All evidenced state identities known by the phase, including bootstrap; excludes virtual roots and lineage-only placeholders.",
                "new_state_count": "Distinct evidenced generated states with an observed generation edge in this rollout, not first-seen placeholders.",
                "parent_reuse_rate": "Selected slots whose state was selected in an earlier observed rollout divided by all recorded selected slots; same-batch repetitions are reported separately.",
                "parent_effective_count": "1/sum(p_parent^2) over actual selection slots in the last window rollout IDs. Summary reports the final window; parent_effective_count_all covers the observed run.",
                "selected_ancestor_overlap": "Mean pairwise Jaccard over generated ancestors of selected slots, excluding self, bootstrap and virtual root. Unknown paths and empty unions are excluded and counted separately.",
                "selected_pair_distance": "Existing canonical selected-pair genealogy distance, reduced with its known-pair denominator; no new candidate-pair table is materialized.",
                "outcomes": "Exclusive priority: infra, correctness false, unknown correctness, incomplete correct, nonfinite correct score, valid. Insertion disposition is a separate orthogonal partition.",
                "parent_yield": "Each parent_selection_id links its actual child attempts; valid-child best is compared with that selection's recorded prompt_parent_raw_score. Missing baseline or no valid child gives unknown, not failure. Selection index counts slots, including same-batch repetitions.",
                "mean_parent_improvement": "Signed gain in the task's improvement direction, averaged over selections with a finite prompt score and at least one valid child; worse children contribute negative gain.",
                "frontier": "Strict raw-score changes only, using verified-correct completed children and the evidenced initial baseline. Ties are not improvements. First observation without baseline is not an improvement; subsequent bootstrap refreshes are excluded.",
                "best_path": "One representative of the historically admitted best. Equal scores keep the incumbent; strict improvements choose the earliest recorded insertion among tied winners, without preferring a branch. Later pruning does not erase admission history. Ancestry-chain continuation and branch switch compare successive representatives. Missing ordering or lineage remains unavailable; displayed score curves and allocation yield still use all valid attempts.",
                "scope": "All statistics describe recorded selected attempts. They do not measure PUCT visits, causal method effects, semantic program uniqueness, or sampled viewer geometry."},
            "warnings": sorted(warnings)}
