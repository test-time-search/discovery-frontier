from __future__ import annotations

from copy import deepcopy

import pytest

from tools.tt_canonical_selector import search_tree_html as renderer


@pytest.mark.parametrize("profile,evidence_id,scale", [
    ("ahc058_scheduling", "ahc058", 150),
    ("ahc039_geometry", "ahc039", 150),
    ("mla_decode", "mla_decode_nvidia", 1),
    ("circle_packing_n26", "circle_packing_n26", 1),
])
def test_display_metadata_for_task_and_evidence_names(profile, evidence_id, scale):
    for task_id in (profile, evidence_id):
        bundle = {"runs": [{"run_id": "fixture", "task": {"task_id": task_id}}]}
        before = deepcopy(bundle)
        core, _ = renderer._partition_bundle(bundle)
        assert core["runs"][0]["_score_display"]["scale"] == scale
        assert bundle == before


@pytest.mark.parametrize("task", [{}, {"task_id": "unknown"}, {"task_id": None}])
def test_unknown_task_has_no_invented_display_format(task):
    core, _ = renderer._partition_bundle({"runs": [{"run_id": "fixture", "task": task}]})
    assert "_score_display" not in core["runs"][0]


def test_display_metadata_does_not_scale_round_or_mutate_scientific_values():
    raw = 5076886.484444444
    bundle = {"runs": [{
        "run_id": "fixture", "task": {"task_id": "ahc058"},
        "initial_baseline": {"value": raw},
        "nodes": [{"state_id": "initial", "raw_score": raw}],
        "rollouts": [{"rollout_id": 0, "best_so_far": raw, "raw_best": raw,
                      "breakthrough_gain": 0.123456789}],
    }]}
    before = deepcopy(bundle)
    core, _ = renderer._partition_bundle(bundle)
    run = core["runs"][0]
    assert run["_score_display"]["scale"] == 150
    assert run["initial_baseline"]["value"] == raw
    assert run["nodes"][0]["raw_score"] == raw
    assert run["rollouts"][0]["best_so_far"] == raw
    assert run["rollouts"][0]["breakthrough_gain"] == 0.123456789
    assert bundle == before
