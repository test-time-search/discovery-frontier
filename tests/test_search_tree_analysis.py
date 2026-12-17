from __future__ import annotations

from copy import deepcopy
import json

import pytest

from tools.tt_canonical_selector.genealogy import PROBLEM_ROOT_ID
from tools.tt_canonical_selector.search_tree_analysis import analyze_run, summarize_prefix


def _node(sid, parent, path, rid, *, bootstrap=False, evidenced=True):
    return {"state_id": sid, "parent_state_id": parent, "historical_lineage_path": path,
            "role": "bootstrap" if bootstrap else "generated" if evidenced else "lineage_only_ancestor",
            "state_evidenced": evidenced, "first_seen_rollout": rid, "inserted": not bootstrap and evidenced}


def _selection(rid, slot, sid, score):
    selection = {"rollout_id": rid, "selector_slot": slot, "selection_batch_id": f"batch-{rid}",
                 "parent_selection_id": f"sel-{rid}-{slot}", "selected_state_id": sid,
                 "prompt_parent_raw_score": score}
    return {"state_id": sid, "slot": slot, "selection": selection}


def _child(rid, slot, name, sid, score, *, parent, correctness=True, completed=True, infra=False, inserted=True):
    return {"rollout_id": rid, "parent_selection_id": f"sel-{rid}-{slot}", "child_attempt_id": name,
            "child_state_id": sid, "parent_state_id": parent, "raw_score": score,
            "correctness": correctness, "evaluation_completed": completed,
            "infra_excluded": infra, "inserted": inserted}


def _run():
    nodes = [_node("i", None, ["i"], 0, bootstrap=True),
             _node("a", "i", ["i", "a"], 0),
             _node("b", "a", ["i", "a", "b"], 1),
             _node("c", "a", ["i", "a", "c"], 1),
             _node("d", "b", ["i", "a", "b", "d"], 2),
             _node("placeholder", "i", ["i", "placeholder"], 0, evidenced=False),
             {"state_id": PROBLEM_ROOT_ID, "role": "virtual_problem_root", "first_seen_rollout": -1}]
    selections = [[_selection(0, 0, "i", 0), _selection(0, 1, "i", 0)],
                  [_selection(1, 0, "a", 3)],
                  [_selection(2, 0, "i", None), _selection(2, 1, "b", 4)]]
    children = [_child(0, 0, "ca", "a", 3, parent="i"),
                _child(0, 1, "wrong", None, 100, parent="i", correctness=False, inserted=False),
                _child(1, 0, "cb", "b", 4, parent="a"),
                _child(1, 0, "cc", "c", 2, parent="a"),
                _child(2, 0, "infra", None, 999, parent="i", correctness=None, infra=True, inserted=False),
                _child(2, 1, "cd", "d", 5, parent="b"),
                _child(2, 1, "unknown", None, 999, parent="b", correctness=None, inserted=False),
                _child(2, 1, "boolean", None, True, parent="b", inserted=False),
                _child(2, 1, "incomplete", None, 100, parent="b", completed=False, inserted=False)]
    before_ids = [["i"], ["i", "a"], ["i", "b", "c"]]
    after_ids = [["i", "a"], ["i", "b", "c"], ["i", "b", "d"]]
    history = [["i", "a"], ["i", "a", "b", "c"], ["i", "a", "b", "c", "d"]]
    snapshots = []
    for rid in range(3):
        for phase, members in (("selection_input", before_ids[rid]), ("attempt_final", after_ids[rid])):
            snapshots.append({"rollout_id": rid, "phase": phase, "status": "available", "node_ids": members,
                "pool_ids": before_ids[rid], "selected_ids": [d["state_id"] for d in selections[rid]],
                "selection_details": deepcopy(selections[rid]),
                "historical_node_ids": history[rid] + [PROBLEM_ROOT_ID, "placeholder"]})
    return {"run_id": "test-run", "method": "DFT", "scope": "complete_run",
            "task": {"task_id": "fixture", "direction": "maximize"},
            "coverage": {"start": 0, "end": 2, "count": 3},
            "nodes": nodes, "snapshots": snapshots, "offspring": children,
            "edges": [{"kind": "generation", "rollout_id": c["rollout_id"],
                       "parent_state_id": c["parent_state_id"], "child_state_id": c["child_state_id"]}
                      for c in children if c["inserted"]],
            "initial_baseline": {"status": "available", "value": 0, "state_ids": ["i"]},
            "rollouts": [{"rollout_id": rid, "pairs": {"known_pair_count": 0,
                          "unknown_pair_count": 0, "mean_distance": None}} for rid in range(3)]}


def test_selection_identity_time_and_rolling_effective_population():
    run = _run()
    # A repeated evidence row is not an extra slot; the final phase duplicates
    # selections too, and must never add observations.
    run["snapshots"][0]["selection_details"].append(deepcopy(run["snapshots"][0]["selection_details"][0]))
    result = analyze_run(run, window=2)
    first, second, third = result["rollouts"]
    assert [r["selected_count"] for r in result["rollouts"]] == [2, 1, 2]
    assert first["same_batch_duplicate_rate"] == .5
    assert first["parent_reuse_rate"] == 0
    assert first["parent_effective_count"] == 1
    assert second["parent_effective_count"] == pytest.approx(9 / 5)
    assert third["parent_reuse_rate"] == .5
    assert third["parent_effective_count"] == 3
    assert third["parent_effective_window_slots"] == 3
    assert third["parent_effective_window_start"] == 1
    assert result["summary"]["parent_reuse_rate"] == .2
    assert result["summary"]["parent_effective_count_all"] == pytest.approx(25 / 11)
    i = next(p for p in result["parents"] if p["state_id"] == "i")
    assert i["selection_count"] == 3
    assert i["selected_rollout_count"] == 2
    assert i["selection_intervals"] == [0, 2]
    assert len(result["selections"]) == 5


def test_depth_and_counts_use_evidence_not_layout_or_placeholders():
    run = _run()
    for node in run["nodes"]:
        node.update(x=10000, y=999)
    result = analyze_run(run)
    first, _, final = result["rollouts"]
    assert first["selected_depth_p90"] == 0
    assert final["depth_p50"] == 2
    assert final["depth_p90"] == pytest.approx(2.7)
    assert final["depth_max"] == 3
    assert final["archive_depth_p50"] == 2.5
    assert final["archive_depth_known_count"] == 2
    assert final["historical_state_count"] == 5
    assert final["historical_generated_count"] == 4
    assert final["historical_lineage_only_count"] == 1
    assert final["archive_count"] == 3
    assert final["pool_count"] == 3
    assert final["new_state_count"] == 1
    assert final["archive_members_exited_count"] == 1
    assert final["archive_members_added_count"] == 1
    assert final["historical_branch_node_count"] == 1
    assert final["historical_chain_node_count"] == 1
    assert final["historical_leaf_node_count"] == 2
    assert "eviction_count" not in final


def test_raw_outcome_partition_and_frontier_are_independent_of_insertion():
    run = _run()
    # A valid frontier discovery may be rejected before insertion and have no
    # state node. It still contributes to budget and raw frontier, not depth.
    run["offspring"].append(_child(2, 1, "unretained", None, 6, parent="b", inserted=False))
    result = analyze_run(run)
    final = result["rollouts"][-1]
    assert final["valid_count"] == 2
    assert final["infra_count"] == 1
    assert final["unknown_correctness_count"] == 1
    assert final["nonfinite_score_count"] == 1  # bool is not a score
    assert final["incomplete_count"] == 1
    assert final["invalid_count"] == 0
    assert sum(final[k] for k in ("valid_count", "invalid_count", "unknown_correctness_count",
                                 "nonfinite_score_count", "incomplete_count", "infra_count")) == final["attempt_count"]
    assert final["inserted_count"] == 1
    assert final["noninserted_count"] == 5
    assert final["evaluations_cumulative"] == 10
    assert result["summary"]["final_best_raw"] == 6
    assert result["summary"]["strict_improvement_count"] == 3
    assert final["strict_improvement_count"] == 3
    assert result["summary"]["final_admitted_best_raw"] == 5
    assert final["admitted_best_so_far"] == 5
    assert result["best_events"][-1]["locations_complete"] is True
    assert result["best_events"][-1]["state_ids"] == ["d"]
    assert result["summary"]["branch_transition_unavailable_count"] == 0
    assert result["performance_events"][-1]["child_ids"] == ["unretained"]
    assert next(s for s in result["selections"] if s["parent_selection_id"] == "sel-2-1")["new_frontier"]


def test_unknown_baseline_and_exact_ties_do_not_create_improvements():
    run = _run()
    run["initial_baseline"] = {"status": "unavailable", "value": None, "state_ids": []}
    next(child for child in run["offspring"] if child["child_attempt_id"] == "cb")["raw_score"] = 3
    result = analyze_run(run)
    assert [e["kind"] for e in result["best_events"]] == ["first_observed", "improvement"]
    assert [r["strict_improvement_count"] for r in result["rollouts"]] == [0, 0, 1]
    assert not result["selections"][0]["new_frontier"]


def test_admitted_path_updates_do_not_rewrite_performance_or_allocation_yield():
    run = _run()
    run["offspring"].append(_child(0, 1, "valid-rejected-best", None, 100, parent="i", inserted=False))
    result = analyze_run(run)
    assert [row["best_so_far"] for row in result["rollouts"]] == [100, 100, 100]
    assert [row["admitted_best_so_far"] for row in result["rollouts"]] == [3, 4, 5]
    assert result["summary"]["strict_improvement_count"] == 3
    assert result["summary"]["performance_strict_improvement_count"] == 1
    assert result["summary"]["final_best_raw"] == 100
    assert result["summary"]["final_admitted_best_raw"] == 5
    assert [event["value"] for event in result["best_events"]] == [0, 3, 4, 5]
    assert [event["value"] for event in result["performance_events"]] == [0, 100]
    yielding = [s["parent_selection_id"] for s in result["selections"] if s["new_frontier"]]
    assert yielding == ["sel-0-1"]
    prefix = summarize_prefix(result, 1)
    assert prefix["final_admitted_best_raw"] == 4
    assert prefix["representative_state_id"] == "b"
    assert prefix["strict_improvement_count"] == 2
    assert prefix["performance_strict_improvement_count"] == 1


@pytest.mark.parametrize("direction,baseline,score,gain", [("maximize", 4, 2, -2), ("minimize", 4, 2, 2),
                                                          ("maximize", 0, 0, 0)])
def test_parent_yield_uses_per_selection_prompt_score_and_signed_gain(direction, baseline, score, gain):
    run = _run()
    run["task"]["direction"] = direction
    detail = run["snapshots"][2]["selection_details"][0]
    detail["selection"]["prompt_parent_raw_score"] = baseline
    for child in run["offspring"]:
        if child["parent_selection_id"] == "sel-1-0":
            child["raw_score"] = score
    # Node's earlier raw score must not override the recorded prompt score.
    next(node for node in run["nodes"] if node["state_id"] == "a")["raw_score"] = -999
    result = analyze_run(run)
    selection = next(s for s in result["selections"] if s["parent_selection_id"] == "sel-1-0")
    assert selection["parent_improvement_known"] is True
    assert selection["parent_gain"] == gain
    assert selection["improved_parent"] is (gain > 0)
    assert selection["child_best_raw"] == score
    unknown = next(s for s in result["selections"] if s["parent_selection_id"] == "sel-2-0")
    assert unknown["improved_parent"] is None
    assert unknown["parent_gain"] is None
    # i's second selection had no valid child: it does not count as a known
    # failed improvement in the kth-selection denominator.
    second = next(row for row in result["selection_order_summary"] if row["selection_number"] == 2)
    assert second["parent_improvement_known_count"] == 0
    assert second["parent_improvement_rate"] is None
    assert second["valid_child_rate"] == 0


def test_overlap_excludes_bootstrap_self_and_empty_union_and_weights_known_pairs():
    run = _run()
    # r0: i/i has empty generated ancestry. r2: b/c share only a => 1.
    before = run["snapshots"][4]
    before["selection_details"] = [_selection(2, 0, "b", 4), _selection(2, 1, "c", 2),
                                    _selection(2, 2, "i", 0)]
    before["selected_ids"] = ["b", "c", "i"]
    for child in run["offspring"]:
        if child["rollout_id"] == 2:
            child["parent_selection_id"] = "sel-2-0" if child["parent_state_id"] == "b" else "sel-2-2"
    run["rollouts"][2]["pairs"] = {"known_pair_count": 3, "unknown_pair_count": 0, "mean_distance": 2}
    result = analyze_run(run)
    assert result["rollouts"][0]["selected_ancestor_overlap"] is None
    assert result["rollouts"][0]["selected_ancestor_overlap_empty_count"] == 1
    assert result["rollouts"][2]["selected_ancestor_overlap"] == pytest.approx(1 / 3)
    assert result["rollouts"][2]["selected_ancestor_overlap_known_count"] == 3
    assert result["summary"]["selected_ancestor_overlap"] == pytest.approx(1 / 3)
    assert result["summary"]["selected_pair_distance"] == 2
    assert result["summary"]["selected_pair_known_count"] == 3


def test_missing_lineage_or_membership_stays_unknown_not_zero():
    run = _run()
    next(node for node in run["nodes"] if node["state_id"] == "b")["historical_lineage_path"] = None
    run["snapshots"][5]["status"] = "unavailable"
    result = analyze_run(run)
    final = result["rollouts"][-1]
    assert final["archive_count"] is None
    assert final["archive_depth_p90"] is None
    assert final["archive_members_exited_count"] is None
    assert final["depth_known_count"] == 3
    assert final["depth_unknown_count"] == 1
    assert final["selected_ancestor_overlap_unknown_count"] == 1
    assert final["selected_ancestor_overlap"] is None
    assert result["warnings"]


def test_missing_selection_details_does_not_report_zero_or_full_reuse_coverage():
    run = _run()
    del run["snapshots"][0]["selection_details"]
    result = analyze_run(run, window=1)
    assert result["rollouts"][0]["selected_count"] is None
    assert result["rollouts"][0]["parent_effective_count"] is None
    assert result["rollouts"][2]["parent_effective_count"] == 2
    assert result["rollouts"][2]["parent_reuse_rate"] is None
    assert result["summary"]["parent_reuse_rate"] is None
    assert result["coverage"]["selection_complete"] is False


def test_output_is_json_safe_flat_by_rollout_and_input_is_not_mutated():
    run = _run()
    original = deepcopy(run)
    record = {"model_id": "model", "nested": {"replicate": "A"}}
    result = analyze_run(run, record=record)
    assert run == original
    json.dumps(result, allow_nan=False)
    assert all(not isinstance(value, (list, dict, set)) for row in result["rollouts"] for value in row.values())
    result["record"]["nested"]["replicate"] = "changed"
    assert record["nested"]["replicate"] == "A"
    result["task"]["direction"] = "changed"
    assert run == original


def test_prefix_summary_matches_independently_truncated_run_estimands():
    run = _run()
    full = analyze_run(run, window=2)
    assert summarize_prefix(full, 2) == full["summary"]
    assert summarize_prefix(full, 2)["parent_reuse_rate"] == .2
    assert full["rollouts"][-1]["parent_reuse_rate"] == .5
    truncated = deepcopy(run)
    for table in ("rollouts", "offspring", "snapshots", "edges"):
        truncated[table] = [row for row in truncated[table] if row["rollout_id"] <= 1]
    assert summarize_prefix(full, 1) == analyze_run(truncated, window=2)["summary"]
    assert summarize_prefix(full, 1)["final_budget"] == 4
    assert summarize_prefix(full, 1)["final_best_raw"] == 4
    assert summarize_prefix(full, 1)["parent_effective_window_slots"] == 3
    for rid in (-1, 5, True):
        with pytest.raises(ValueError, match="observed integer"):
            summarize_prefix(full, rid)


def test_rejects_html_core_and_noninteger_window():
    run = _run()
    for window in (0, -1, True, 1.5):
        with pytest.raises(ValueError, match="positive integer"):
            analyze_run(run, window=window)
    run["_detail_chunks"] = {"0": "chunk"}
    with pytest.raises(ValueError, match="complete normalized"):
        analyze_run(run)


def test_production_writer_projection_integrates_without_viewer_or_raw_repair(tmp_path):
    from test_search_tree_v2_semantics import _record_run
    from tools.tt_canonical_selector.search_tree import build_bundle

    root, _, attempts = _record_run(tmp_path, "partial_mixed")
    bundle, _ = build_bundle([("recorded", root)])
    run = bundle["runs"][0]
    result = analyze_run(run)
    assert result["summary"]["final_budget"] == sum(len(attempt.children) for attempt in attempts)
    assert len(result["selections"]) == sum(len(attempt.selectors) for attempt in attempts)
    assert [row["valid_count"] for row in result["rollouts"]] == [4, 4]
    assert [row["invalid_count"] for row in result["rollouts"]] == [2, 2]
    assert [row["infra_count"] for row in result["rollouts"]] == [2, 2]
    assert result["summary"]["final_best_raw"] == run["rollouts"][-1]["best_so_far"]
    assert result["summary"]["selection_coverage_complete"] is True
    json.dumps(result, allow_nan=False)
