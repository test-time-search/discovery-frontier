from __future__ import annotations

from copy import deepcopy

import pytest

from tools.tt_canonical_selector.search_tree_html import _partition_bundle


@pytest.mark.parametrize("unretained_state_id", [None, "not-in-state-history"])
def test_best_child_refs_preserve_tied_and_unretained_results_without_duplicates(unretained_state_id):
    children = [
        {"child_attempt_id": "winner-a", "child_state_id": "state-a", "parent_state_id": "initial", "rollout_id": 0},
        {"child_attempt_id": "winner-b", "child_state_id": "state-b", "parent_state_id": "other-parent", "rollout_id": 1},
        {"child_attempt_id": "ordinary", "child_state_id": "ordinary-state", "parent_state_id": "initial", "rollout_id": 1},
        {"child_attempt_id": "unretained", "child_state_id": unretained_state_id, "parent_state_id": "state-a", "rollout_id": 2},
    ]
    bundle = {"schema_version": "search_tree_view_v1", "runs": [{
        "run_id": "fixture",
        "nodes": [{"state_id": sid} for sid in ("initial", "state-a", "state-b", "other-parent", "ordinary-state")],
        "offspring": children,
        "rollouts": [
            {"rollout_id": 0, "best_so_far": 4, "best_child_ids": ["winner-a"]},
            {"rollout_id": 1, "best_so_far": 4, "best_child_ids": ["winner-a", "winner-b"]},
            {"rollout_id": 2, "best_so_far": 5, "best_child_ids": ["unretained"]},
            {"rollout_id": 3, "best_so_far": 5, "best_child_ids": ["unretained"]},
        ],
    }]}
    before = deepcopy(bundle)
    core, chunks = _partition_bundle(bundle)
    refs = core["runs"][0]["_best_child_refs"]

    assert refs == {
        child["child_attempt_id"]: {key: child[key] for key in ("child_state_id", "parent_state_id", "rollout_id")}
        for child in children if child["child_attempt_id"] != "ordinary"
    }
    assert len(refs) == 3
    assert refs["winner-a"]["rollout_id"] == 0
    assert refs["winner-b"]["parent_state_id"] == "other-parent"
    assert refs["unretained"]["child_state_id"] == unretained_state_id
    assert refs["unretained"]["parent_state_id"] == "state-a"
    assert core["runs"][0]["rollouts"][-1]["_best_parent_fallback"] is True
    assert "offspring" not in core["runs"][0]
    assert sum(len(chunk["offspring"]) for _, chunk in chunks) == len(children)
    assert bundle == before


def test_best_child_refs_only_index_referenced_existing_children():
    bundle = {"runs": [{
        "run_id": "fixture", "nodes": [],
        "offspring": [{"child_attempt_id": "ordinary", "child_state_id": None,
                       "parent_state_id": "initial", "rollout_id": 0}],
        "rollouts": [{"rollout_id": 0, "best_child_ids": ["missing-child"]}],
    }]}
    before = deepcopy(bundle)
    core, _ = _partition_bundle(bundle)
    assert core["runs"][0]["_best_child_refs"] == {}
    assert bundle == before
