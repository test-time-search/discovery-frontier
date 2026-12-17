from copy import deepcopy

import pytest

from tools.tt_canonical_selector.search_tree_frontier import derive_frontier_events


def fixture():
    paths = {"root": ["root"], "a": ["root", "a"], "b": ["root", "b"],
             "aa": ["root", "a", "aa"], "ab": ["root", "a", "ab"]}
    return {"task": {"direction": "minimize"},
            "nodes": [{"state_id": sid, "historical_lineage_path": path,
                       "role": "bootstrap" if sid == "root" else "generated", "state_evidenced": True}
                      for sid, path in paths.items()],
            "initial_baseline": {"status": "available", "value": 10, "state_ids": ["root"]},
            "rollouts": [{"rollout_id": i} for i in range(4)], "offspring": []}


def child(rid, sid, value, **extra):
    return {"rollout_id": rid, "child_attempt_id": f"{rid}-{sid}", "child_state_id": sid,
            "parent_state_id": "root", "raw_score": value, "evaluation_completed": True,
            "correctness": True, "infra_excluded": False, "inserted": True, **extra}


def test_strict_frontier_ignores_unknown_invalid_infra_and_keeps_zero():
    run = fixture()
    run["offspring"] = [child(0, "a", 9), child(0, "b", 1, correctness=None),
                        child(1, "b", 0, correctness=False), child(1, "aa", -2, infra_excluded=True),
                        child(2, "aa", 0), child(3, "ab", False)]
    result = derive_frontier_events(run)
    assert [r["best_so_far"] for r in result["rollouts"]] == [9, 9, 0, 0]
    assert result["summary"]["strict_improvement_count"] == 2


def test_later_ties_keep_the_representative_and_all_admitted_stars():
    run = fixture()
    run["offspring"] = [child(0, "a", 9), child(1, "b", 9), child(2, "aa", 8)]
    original = deepcopy(run)
    result = derive_frontier_events(run)
    assert [e["rollout_id"] for e in result["events"]] == [-1, 0, 2]
    assert result["events"][-1]["transition"] == "continuation"
    assert result["events"][-1]["previous_state_ids"] == ["a"]
    assert result["rollouts"][1]["best_state_ids"] == ["a", "b"]
    assert result["rollouts"][1]["representative_state_id"] == "a"
    assert result["summary"]["branch_switch_count"] == 0
    assert result["summary"]["branch_transition_known_count"] == 2
    assert "branch_transition_ambiguous_count" not in result["summary"]
    assert run == original


def test_rejected_best_changes_performance_without_changing_the_tree_path():
    run = fixture()
    run["offspring"] = [child(0, "a", 9), child(1, "aa", 8), child(2, "b", 7),
                        child(3, "not-inserted", 6, inserted=False, classification="duplicate")]
    result = derive_frontier_events(run)
    assert [e["transition"] for e in result["events"]] == [
        "not_applicable", "continuation", "continuation", "branch_switch"]
    assert result["summary"]["final_best_raw"] == 6
    assert result["summary"]["final_admitted_best_raw"] == 7
    assert result["summary"]["strict_improvement_count"] == 3
    assert result["summary"]["performance_strict_improvement_count"] == 4
    assert result["performance_events"][-1]["child_ids"] == ["3-not-inserted"]
    assert result["rollouts"][-1]["frontier_gain"] == 1
    assert result["rollouts"][-1]["admitted_frontier_gain"] is None
    assert result["rollouts"][-1]["representative_state_id"] == "b"


def test_unknown_baseline_and_maximize_are_supported():
    run = fixture()
    run["initial_baseline"] = {"status": "unavailable"}
    run["task"]["direction"] = "maximize"
    run["offspring"] = [child(0, "a", 0), child(1, "aa", 1), child(2, "b", -2)]
    result = derive_frontier_events(run)
    assert result["events"][0]["kind"] == "first_observed"
    assert result["events"][0]["gain"] is None
    assert result["summary"]["strict_improvement_count"] == 1
    assert result["summary"]["final_best_raw"] == 1


@pytest.mark.parametrize("direction, observed, next_best", [("maximize", 3, 4), ("minimize", 0, -1)])
def test_saved_available_baseline_with_missing_states_cannot_seed_frontier(direction, observed, next_best):
    run = fixture()
    run["task"]["direction"] = direction
    run["initial_baseline"].update(value=2, missing_state_ids=["missing_initial"])
    run["offspring"] = [child(0, "a", observed), child(1, "aa", next_best)]
    original = deepcopy(run)
    result = derive_frontier_events(run)
    assert [event["kind"] for event in result["events"]] == ["first_observed", "improvement"]
    first = result["events"][0]
    assert first["value"] == observed and first["gain"] is None
    assert first["previous_state_ids"] == []
    assert result["rollouts"][0]["strict_improvement"] is False
    assert result["rollouts"][0]["frontier_gain"] is None
    assert result["summary"]["strict_improvement_count"] == 1
    assert run == original


def generation_edge(rid, sid, event_index, **extra):
    return {"kind": "generation", "rollout_id": rid, "child_attempt_id": f"{rid}-{sid}",
            "child_state_id": sid, "parent_state_id": "root", "evidence_refs": [
                {"table": "runtime_events", "rollout_id": rid, "event_index": event_index}], **extra}


@pytest.mark.parametrize("ordering", ["node", "state_fact", "runtime_event"])
def test_same_round_tie_uses_evidenced_insertion_not_ids_or_input_order(ordering):
    run = fixture()
    run["offspring"] = [child(0, "a", 9), child(0, "b", 9), child(1, "aa", 8)]
    # b was admitted before a, despite the identifiers and input list order.
    if ordering == "runtime_event":
        run["edges"] = [generation_edge(0, "a", 8), generation_edge(0, "b", 2)]
    else:
        for node in run["nodes"]:
            if node["state_id"] in {"a", "b"}:
                values = {"insertion_ordinal": 1 if node["state_id"] == "b" else 2,
                          "state_contract_version": "immutable_v2"}
                if ordering == "node":
                    node.update(values)
                else:
                    node["state_fact"] = values
    original = deepcopy(run)
    result = derive_frontier_events(run)
    assert result["events"][1]["state_ids"] == ["b"]
    assert result["events"][1]["tied_state_ids"] == ["a", "b"]
    assert result["performance_events"][1]["child_ids"] == ["0-a", "0-b"]
    assert result["events"][-1]["transition"] == "branch_switch"
    assert run == original
    for key in ("nodes", "offspring", "edges", "rollouts"):
        run.get(key, []).reverse()
    assert derive_frontier_events(run) == result


def test_later_tie_does_not_move_path_to_make_next_improvement_a_continuation():
    run = fixture()
    run["offspring"] = [child(0, "b", 9), child(1, "a", 9), child(2, "aa", 8)]
    result = derive_frontier_events(run)
    assert result["rollouts"][1]["representative_state_id"] == "b"
    assert result["events"][-1]["transition"] == "branch_switch"


def test_duplicate_tied_winner_without_any_node_or_order_cannot_poison_path():
    run = fixture()
    run["offspring"] = [child(0, "a", 9), child(0, "unknown-duplicate", 9, inserted=False),
                        child(1, "aa", 8)]
    result = derive_frontier_events(run)
    assert result["events"][1]["child_ids"] == ["0-a"]
    assert result["performance_events"][1]["child_ids"] == ["0-a", "0-unknown-duplicate"]
    assert result["rollouts"][0]["best_child_ids"] == ["0-a"]
    assert result["events"][-1]["transition"] == "continuation"
    assert result["summary"]["branch_transition_unavailable_count"] == 0


def test_later_pruning_does_not_remove_a_historically_admitted_best():
    run = fixture()
    run["offspring"] = [child(0, "a", 9, classification="inserted_then_pruned"), child(2, "aa", 8)]
    run["snapshots"] = [{"rollout_id": i, "phase": "attempt_final", "node_ids": ["root"]}
                        for i in range(4)]
    result = derive_frontier_events(run)
    assert result["rollouts"][1]["representative_state_id"] == "a"
    assert result["events"][-1]["transition"] == "continuation"


def test_generation_event_establishes_admission_but_known_node_alone_does_not():
    run = fixture()
    run["offspring"] = [child(0, "a", 9), child(1, "b", 8)]
    for row in run["offspring"]:
        row.pop("inserted")
    run["edges"] = [generation_edge(0, "a", 3)]
    result = derive_frontier_events(run)
    assert result["summary"]["final_admitted_best_raw"] == 9
    assert result["summary"]["final_best_raw"] == 8


def test_missing_tie_order_is_explicit_and_not_repaired_by_a_later_same_score():
    run = fixture()
    run["offspring"] = [child(0, "a", 9), child(0, "b", 9), child(1, "ab", 9), child(2, "aa", 8)]
    result = derive_frontier_events(run)
    assert result["events"][1]["state_ids"] == []
    assert result["events"][1]["child_ids"] == []
    assert result["events"][1]["tied_state_ids"] == ["a", "b"]
    assert result["events"][1]["transition_reason"] == "ordering_missing"
    assert result["rollouts"][1]["representative_status"] == "ordering_missing"
    assert result["rollouts"][1]["representative_state_id"] is None
    assert result["events"][-1]["transition_reason"] == "ordering_missing"
    assert result["events"][-1]["representative_state_id"] == "aa"
    assert result["events"][-1]["representative_status"] == "available"


def test_selected_representative_missing_lineage_is_distinct_from_missing_order():
    run = fixture()
    run["offspring"] = [child(0, "a", 9), child(1, "aa", 8)]
    next(node for node in run["nodes"] if node["state_id"] == "a")["historical_lineage_path"] = None
    result = derive_frontier_events(run)
    assert result["events"][1]["state_ids"] == ["a"]
    assert result["events"][1]["representative_status"] == "lineage_missing"
    assert result["events"][1]["transition_reason"] == "lineage_missing"
    assert result["events"][-1]["transition_reason"] == "lineage_missing"


def test_only_the_chosen_tied_node_needs_a_locatable_lineage():
    run = fixture()
    run["offspring"] = [child(0, "a", 9), child(0, "b", 9), child(1, "aa", 8)]
    run["edges"] = [generation_edge(0, "a", 1), generation_edge(0, "b", 3)]
    next(node for node in run["nodes"] if node["state_id"] == "b")["historical_lineage_path"] = None
    result = derive_frontier_events(run)
    assert result["events"][1]["representative_state_id"] == "a"
    assert result["events"][-1]["transition"] == "continuation"
    assert result["summary"]["branch_transition_unavailable_count"] == 0


@pytest.mark.parametrize("contract", ["immutable_v2", "unsupported_contract", None])
def test_tied_bootstrap_requires_attested_immutable_insertion_order(contract):
    run = fixture()
    run["initial_baseline"]["state_ids"] = ["a", "b"]
    for node in run["nodes"]:
        if node["state_id"] in {"a", "b"}:
            node.update(role="bootstrap", insertion_ordinal=0 if node["state_id"] == "b" else 1,
                        state_contract_version=contract)
    run["offspring"] = [child(0, "aa", 9)]
    result = derive_frontier_events(run)
    baseline = result["events"][0]
    assert baseline["tied_state_ids"] == ["a", "b"]
    if contract == "immutable_v2":
        assert baseline["state_ids"] == ["b"]
        assert result["events"][-1]["transition"] == "branch_switch"
    else:
        assert baseline["representative_status"] == "ordering_missing"
        assert baseline["state_ids"] == []
        assert result["events"][-1]["transition_reason"] == "ordering_missing"


def test_incomplete_ordinals_use_a_common_event_order_without_mixing_units():
    run = fixture()
    run["offspring"] = [child(0, "a", 9), child(0, "b", 9)]
    next(node for node in run["nodes"] if node["state_id"] == "a").update(
        insertion_ordinal=0, state_contract_version="immutable_v2")
    run["edges"] = [generation_edge(0, "a", 5), generation_edge(0, "b", 2)]
    result = derive_frontier_events(run)
    assert result["events"][-1]["representative_state_id"] == "b"
    assert result["events"][-1]["representative_ordering_evidence"] == "generation_runtime_event"


@pytest.mark.parametrize("indexes", [(None, 2), (2, 2)])
def test_missing_or_colliding_runtime_order_never_falls_back_to_id_order(indexes):
    run = fixture()
    run["offspring"] = [child(0, "a", 9), child(0, "b", 9)]
    run["edges"] = [generation_edge(0, "a", indexes[0]), generation_edge(0, "b", indexes[1])]
    result = derive_frontier_events(run)
    assert result["events"][-1]["representative_state_id"] is None
    assert result["events"][-1]["representative_status"] == "ordering_missing"


def test_missing_first_admitted_score_does_not_create_a_false_structural_gain():
    run = fixture()
    run["initial_baseline"] = {"status": "unavailable"}
    run["offspring"] = [child(0, "duplicate", 6, inserted=False), child(1, "a", 9), child(2, "aa", 8)]
    result = derive_frontier_events(run)
    assert result["events"][0]["kind"] == "first_observed"
    assert result["events"][0]["value"] == 9 and result["events"][0]["gain"] is None
    assert result["rollouts"][1]["best_so_far"] == 6
    assert result["rollouts"][1]["admitted_best_so_far"] == 9
    assert result["summary"]["strict_improvement_count"] == 1
    assert result["summary"]["performance_strict_improvement_count"] == 0
