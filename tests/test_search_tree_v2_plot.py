from __future__ import annotations

import copy
from pathlib import Path

import pytest

from tools.tt_canonical_selector.search_tree_plot import render_plots
from tools.tt_canonical_selector import search_tree_plot


COVERAGE_METHODS = ("LC-DFT", "Max")  # Older saved bundles use the allocator name.
METHODS = ("DFT", *COVERAGE_METHODS, "puct_hard_lineage", "puct_no_lineage")


def _run(method="DFT", run_id="run-a"):
    nodes = [
        {"state_id": "seed", "parent_state_id": None, "role": "initial", "first_seen_rollout": 0, "historical_lineage_path": ["seed"], "raw_score": 0.0, "state_value": 0.0, "inserted": True, "x": 0.0, "y": 0.0},
        {"state_id": "child", "parent_state_id": "seed", "role": "generated", "first_seen_rollout": 0, "historical_lineage_path": ["seed", "child"], "raw_score": -1.0, "state_value": 1.0, "inserted": True, "x": 0.0, "y": 1.0},
    ]
    return {
        "run_id": run_id, "label": f"Fixture {method}", "method": method,
        "task": {"family": "test", "profile": "case", "task_id": "case", "model": "fixture", "direction": "minimize", "metric": "raw_score", "metric_source": "observed"},
        "history_observation_policy": "retain_completed_observations_v1",
        "nodes": nodes,
        "edges": [{"parent_state_id": "seed", "child_state_id": "child", "rollout_id": 0, "child_attempt_id": "child-attempt"}],
        "offspring": [{"child_attempt_id": "child-attempt", "child_state_id": "child"}],
        "snapshots": [
            {"rollout_id": step, "phase": "attempt_final", "node_ids": ["child"], "historical_node_ids": ["seed", "child"], "candidate_ids": ["child"], "pool_ids": ["child"], "selected_ids": ["child"], "metrics": {}}
            for step in range(3)
        ],
        "rollouts": [
            {
                "rollout_id": step, "raw_best": -float(step), "best_so_far": -float(step), "breakthrough_gain": 2.0 if step == 1 else 0.0,
                "best_child_ids": ["child-attempt"], "breakthrough_child_ids": [],
                "counts": {"candidate": 2, "pool": 2, "selected": 1, "offspring": 3, "completed": 2, "infra": 1, "finite_reward": 1, "inserted": 1, "retained": 1, "rejected": 2},
                "tree": {"archive_node_count": 1, "genealogy_node_count": 2, "max_depth": 1, "mean_depth": 0.5, "mean_branching": 0.5, "leaf_fraction": 0.5},
                "pairs": {"known_pair_count": 0, "unknown_pair_count": 1, "mean_distance": None, "sibling_fraction": None, "ancestor_fraction": None},
                "quality_composition": {"observed_reuse": 1, "frontier_prior": 0} if not method.startswith("puct_") else {},
                "bundles": [{"parent_state_id": "seed", "expected_rollouts_per_parent": 3, "observed_child_count": 3, "completed_child_count": 2, "infra_error_count": 1, "infra_excluded": False, "finite_child_rewards": [1.0]}],
                "retention_counts": {"inserted": 1, "rejected": 2},
                "selection_comparison": {"overlap_count": 1, "selected_count": 1, "baseline_ids": ["child"]},
                "method_details": [{"state_id": "child", "slot": 0, **(
                    {"puct_q": 0.5, "puct_bonus": 0.25, "puct_score": 0.75, "puct_visit_count": 3}
                    if method.startswith("puct_") else
                    {"quality_score": 0.2, "parent_prior": 0.5, "exact_evidence_count": 1, "exact_tail_mean": 0.2,
                     "allocation_trace": [{"selected_at_slot": True, "allocation_score": 0.2, "marginal_gain": 0.1, "effective_lambda": 0.0,
                                           **({"covered_best_before": [{"feature_id": "seed", "covered_best": 0.0}], "covered_best_after": [{"feature_id": "seed", "covered_best": 0.2}]} if method in COVERAGE_METHODS else
                                              {})}]}
                )}],
            }
            for step in range(3)
        ],
    }


def _bundle(runs):
    return {
        "schema_version": "search_tree_view_v1", "tool_version": "1", "runs": runs,
        "comparison": {"eligible": False, "reason": "fixture_not_comparable", "common_start": None, "common_end": None, "run_ids": []},
    }


@pytest.fixture(scope="module")
def rendered_methods(tmp_path_factory):
    out = tmp_path_factory.mktemp("search-tree-method-plots")
    runs = [_run(method, f"run-{index}") for index, method in enumerate(METHODS)]
    manifest = render_plots(_bundle(runs), out, formats=("svg",))
    return runs, manifest, out


def test_supported_methods_render_actual_fields_and_separate_snapshots(rendered_methods):
    runs, manifest, out = rendered_methods
    assert len({name for name in manifest["files"]}) == len(manifest["files"])
    for run in runs:
        reports = [row for row in manifest["plots"] if row["run_id"] == run["run_id"]]
        method = next(row for row in reports if row["name"].endswith("_method"))
        assert method["status"] == "available"
        text = (out / method["files"][0]).read_text()
        assert run["method"] in text
        assert ("puct_q" in str(method["panels"])) is run["method"].startswith("puct_")
        allocation = next(row for row in reports if row["name"].endswith("_allocation"))
        if run["method"].startswith("puct_"):
            assert allocation["status"] == "not_available"
        else:
            assert allocation["trace_count"] == 3
            assert allocation["panels"][2]["fields"] == (["covered_best_before", "covered_best_after"] if run["method"] in COVERAGE_METHODS else [])
        assert manifest["snapshot_rollouts"][run["run_id"]] == [1, 2]
        snapshots = [row for row in reports if "phase" in row]
        assert len(snapshots) == 2
        assert all(row["node_count"] == 2 for row in snapshots)
        assert all("Best observed child lineage" in (out / row["files"][0]).read_text() for row in snapshots)
    comparison = next(row for row in manifest["plots"] if row["name"] == "comparable_best_so_far")
    assert comparison["status"] == "not_available"
    assert comparison["reason"] == "fixture_not_comparable"


def test_unknown_pairs_are_not_plotted_as_zero_distance(rendered_methods):
    _, manifest, _ = rendered_methods
    pairs = next(row for row in manifest["plots"] if row["name"].endswith("_pairs"))
    assert pairs["panels"][0]["status"] == "available"  # Explicit zero known pairs.
    assert pairs["panels"][1]["status"] == "not_available"
    assert pairs["panels"][1]["fields"] == []
    assert pairs["panels"][1]["unavailable_fields"][0]["field"] == "pairs.mean_distance"


def test_empty_statistics_and_missing_layout_emit_reasons_without_fake_figures(tmp_path):
    run = _run()
    run["rollouts"] = [{"rollout_id": 0}]
    run["nodes"][0]["x"] = None
    manifest = render_plots(_bundle([run]), tmp_path, formats=("svg",), rollouts=[0, 7])
    assert manifest["files"] == []
    assert all(row["status"] == "not_available" for row in manifest["plots"])
    snapshot = next(row for row in manifest["plots"] if row["name"].endswith("_snapshot_0000"))
    assert snapshot["missing_position_ids"] == ["seed"]
    missing = next(row for row in manifest["plots"] if row["name"].endswith("_snapshot_0007"))
    assert missing["reason"] == "attempt_final_snapshot_missing_or_ambiguous"


def test_svg_pdf_snapshot_is_deterministic_and_does_not_mutate_input(tmp_path):
    run = _run()
    run["rollouts"] = [{"rollout_id": 0}]
    source = _bundle([run])
    before = copy.deepcopy(source)
    first = render_plots(source, tmp_path / "first", formats=("svg", "pdf"))
    second = render_plots(source, tmp_path / "second", formats=("svg", "pdf"))
    assert source == before
    assert first == second
    assert {Path(name).suffix for name in first["files"]} == {".svg", ".pdf"}
    for name in first["files"]:
        assert (tmp_path / "first" / name).read_bytes() == (tmp_path / "second" / name).read_bytes()


def test_known_genealogy_survives_unavailable_archive_membership(tmp_path):
    run = _run()
    run["rollouts"] = [{"rollout_id": 0}]
    run["snapshots"][0].update(status="unavailable", reason="no membership evidence", node_ids=[])
    manifest = render_plots(_bundle([run]), tmp_path, formats=("svg",))
    snapshot = next(row for row in manifest["plots"] if "phase" in row)
    assert snapshot["node_count"] == 2
    assert snapshot["archive_membership_status"] == "not_available"
    assert snapshot["archive_membership_reason"] == "no membership evidence"
    assert "archive membership unavailable" in (tmp_path / snapshot["files"][0]).read_text()


def test_comparison_uses_only_attested_common_horizon_and_keeps_missing_gaps(tmp_path, monkeypatch):
    first, second = _run(run_id="first"), _run(run_id="second")
    first["rollouts"][0]["best_so_far"] = 1000.0
    second["rollouts"][1]["best_so_far"] = None
    source = _bundle([first, second])
    source["comparison"] = {"eligible": True, "common_start": 1, "common_end": 2, "run_ids": ["first", "second"]}
    captured = []
    original_save = search_tree_plot._save

    def inspect_save(figure, *args):
        captured.extend((list(line.get_xdata()), list(line.get_ydata())) for line in figure.axes[0].lines)
        return original_save(figure, *args)

    monkeypatch.setattr(search_tree_plot, "_save", inspect_save)
    _, plt = search_tree_plot.matplotlib_modules()
    report = search_tree_plot._comparison_figure(plt, source, tmp_path, ("svg",))
    assert report["status"] == "available"
    assert (report["common_start"], report["common_end"]) == (1, 2)
    assert captured[0] == ([1, 2], [-1.0, -2.0])
    assert captured[1][0] == [1, 2]
    assert captured[1][1][0] != captured[1][1][0]  # Missing observation is a NaN gap.
    assert captured[1][1][1] == -2.0


def test_multitask_comparisons_render_each_eligible_group_when_bundle_is_ineligible(tmp_path, monkeypatch):
    runs = [_run(run_id=name) for name in ("a1", "a2", "b1", "b2")]
    for run in runs:
        run["snapshots"] = []
        if run["run_id"].startswith("b"):
            run["task"]["task_id"] = "second_task"
            for row in run["rollouts"]:
                row["best_so_far"] += 100
    source = _bundle(runs)
    source["comparison"] = {
        "eligible": False, "reason": "select a compatible task group",
        "groups": [
            {"eligible": True, "run_ids": ["a1", "a2"], "common_start": 1, "common_end": 2},
            {"eligible": True, "run_ids": ["b1", "b2"], "common_start": 0, "common_end": 1},
        ],
    }
    before = copy.deepcopy(source)
    captured = {}

    def capture(figure, out_dir, name, formats):
        if name.startswith("comparable_best_so_far"):
            captured[name] = [(list(line.get_xdata()), list(line.get_ydata())) for line in figure.axes[0].lines]
        return [name + ".svg"]

    monkeypatch.setattr(search_tree_plot, "_save", capture)
    manifest = render_plots(source, tmp_path, formats=("svg",))
    reports = [r for r in manifest["plots"] if r["name"].startswith("comparable_best_so_far")]
    assert source == before
    assert len(reports) == 2
    assert all(r["status"] == "available" for r in reports)
    assert [r["run_ids"] for r in reports] == [["a1", "a2"], ["b1", "b2"]]
    assert len({r["files"][0] for r in reports}) == 2
    assert captured[reports[0]["name"]] == [([1, 2], [-1.0, -2.0])] * 2
    assert captured[reports[1]["name"]] == [([0, 1], [100.0, 99.0])] * 2


def test_comparison_group_eligibility_controls_export_even_if_top_level_is_true(tmp_path):
    source = _bundle([_run(run_id="a"), _run(run_id="b")])
    source["comparison"] = {"eligible": True, "groups": [{
        "eligible": False, "reason": "direction unavailable", "run_ids": ["a", "b"],
    }]}
    _, plt = search_tree_plot.matplotlib_modules()
    reports = search_tree_plot._comparison_figures(plt, source, tmp_path, ("svg",))
    assert reports[0]["status"] == "not_available"
    assert reports[0]["reason"] == "direction unavailable"
    assert reports[0]["files"] == []


def test_static_snapshot_highlights_known_parent_lineage_of_unretained_best_offspring(tmp_path, monkeypatch):
    run = _run()
    run["offspring"] = [{"child_attempt_id": "unretained-best", "child_state_id": None,
                         "parent_state_id": "child", "rollout_id": 0}]
    run["rollouts"][0]["best_child_ids"] = ["unretained-best"]
    before = copy.deepcopy(run)
    highlighted = []

    def capture(figure, out_dir, name, formats):
        highlighted.extend(tuple(point) for collection in figure.axes[0].collections
                           if collection.get_label().startswith("Best observed child lineage")
                           for point in collection.get_offsets())
        return []

    monkeypatch.setattr(search_tree_plot, "_save", capture)
    _, plt = search_tree_plot.matplotlib_modules()
    report = search_tree_plot._snapshot_figure(plt, run, 0, "snapshot", tmp_path, ("svg",))
    assert run == before
    assert report["node_count"] == 2
    assert report["best_parent_fallback_ids"] == ["child"]
    assert report["best_lineage_node_ids"] == ["child", "seed"]
    assert report["best_offspring_outside_snapshot"] == ["unretained-best"]
    assert set(highlighted) == {(0, 0), (0, 1)}


@pytest.mark.parametrize("change,match", [
    ({"schema_version": "batch_audit_v1.19"}, "search_tree_view_v1"),
    ({"runs": [{"run_id": "same"}, {"run_id": "same"}]}, "duplicate run_id"),
])
def test_render_rejects_invalid_contract(tmp_path, change, match):
    with pytest.raises(ValueError, match=match):
        render_plots({**_bundle([]), **change}, tmp_path)
