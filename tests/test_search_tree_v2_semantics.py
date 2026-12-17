from __future__ import annotations

from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pytest

import test_tt_execution_evidence_v2_runtime as runtime
from test_tt_canonical_puct_v4 import _build_raw_puct
from tools.tt_canonical_selector import derive, replay
from tools.tt_canonical_selector.evidence import load_observed_attempt
from tools.tt_canonical_selector.search_tree import build_bundle
from tools.tt_canonical_selector.search_tree_model import selected_relations, tree_metrics


def _record_run(
    tmp_path: Path,
    scenario: str,
    *,
    allocation_type: str = "max",
    parent_selector: str = "dft",
    initial_count: int = 3,
    run_id: str | None = None,
    task_id: str = "erdos_min_overlap",
    refresh_bootstrap: bool = False,
):
    """Exercise the production sampler, Gym outcome path and V2 writer."""
    if parent_selector == "dft":
        gym = runtime._make_gym(
            tmp_path, label=scenario,
            allocation_type="ranked_topk" if allocation_type == "max" else allocation_type,
            evidence_enabled=True,
        )
        if allocation_type == "max":
            policy = '{"type":"constant","value":0.5}'
            sampler = runtime.TTStateSampler(replace(
                gym._tt_sampler.cfg, allocation_type="max", lc_lambda=None,
                allocation_lambda_policy=policy,
            ))
            sampler.add_initial_states(gym._tt_sampler._initial_states, save=False)
            gym._tt_sampler = sampler
            gym.tt_allocation_type = "max"
            gym.tt_lc_lambda = None
            gym.tt_allocation_lambda_policy_json = policy
    else:
        gym = runtime._make_puct_gym(
            tmp_path, label=scenario, parent_selector=parent_selector,
        )
    gym.tt_total_rollouts = gym._tt_sampler.cfg.total_rollouts = 2
    gym._tt_sampler.cfg.max_buffer_size = 3 if scenario == "pruned" else 5 if scenario == "prior_event" else 100
    gym._tt_sampler.cfg.topk_children = 0
    gym.config.template_variables["PROBLEM_TYPE"] = task_id
    if refresh_bootstrap:
        def refresh(state):
            state.value += 100.0
            state.raw_score += 100.0
            state.construction = [*state.construction, "refreshed"]
        gym._tt_sampler.cfg.refresh_initial_hook = refresh
    if initial_count > 3:
        gym._tt_sampler.add_initial_states(
            [runtime._initial_state(f"initial_extra_{i}", float(i + 4))
             for i in range(initial_count - 3)],
            save=False,
        )
    count = 4 if scenario == "partial_mixed" else 2
    gym.tt_dft_r_target = gym._tt_sampler.cfg.dft_r_target = count
    root = tmp_path / "recorded"
    attempts = []
    for rollout_id in range(2):
        gym.begin_tt_execution_rollout(
            rollout_id=rollout_id, run_id=run_id or f"tree-{scenario}",
            expected_rollouts_per_parent=count, requested_parent_batch_size=2,
            evidence_output_root=str(root),
            execution_attempt_uuid=f"tree-{scenario}-{rollout_id}",
        )
        parents = gym._sample_tt_states(
            2, lineage_blocking=parent_selector == "puct_hard_lineage",
        )
        groups = []
        for slot, parent in enumerate(parents):
            base = runtime._selected_context(gym, parent)
            group = []
            for index in range(count):
                context = {**base, **gym._tt_execution.build_sample_metadata(base, index)}
                wrong = scenario == "all_wrong" or (
                    scenario == "partial_mixed" and index == 2
                )
                zero = scenario == "valid_zero" or (
                    scenario == "partial_mixed" and index == 1
                )
                reward = 0.0 if wrong or zero else float(slot + index + 1)
                if scenario == "prior_event":
                    reward += 10 * (rollout_id + 1)
                metrics = {
                    "correctness": 0.0 if wrong else 1.0,
                    "validity": 0.0 if wrong else 1.0,
                    "reward": reward, "raw_score": None if wrong else reward,
                }
                construction = (
                    list(parent.construction) if scenario == "duplicate" else
                    [0.0] * 1001 if scenario == "filtered" else
                    [rollout_id, slot, index, reward]
                )
                artifacts = {"current_solution": {"data": [construction]}}
                if scenario == "infra" or (scenario == "partial_mixed" and index == 3):
                    artifacts.update(
                        infrastructure_status="failed", error_type="worker_unavailable",
                    )
                gym._tt_update_from_result(
                    context,
                    runtime.Program(id=f"program-{rollout_id}-{slot}-{index}", code="candidate"),
                    metrics, artifacts, sampler_save=False,
                )
                group.append(SimpleNamespace(
                    metadata={"tt_context": context}, response="candidate", response_length=1,
                    reward={"reward": metrics["reward"], "metrics": metrics, "artifacts": artifacts},
                ))
            groups.append(group)
        leaf = gym._tt_execution_evidence_v2.artifact_root
        gym.flush_tt_sampler_execution(rollout_id, defer_evidence_completion=True)
        assert gym.write_tt_execution_evidence_v2_rollout(all_data=groups, train_data=groups) == str(leaf)
        attempts.append(load_observed_attempt(leaf))
    return root, gym, attempts


@pytest.mark.parametrize(
    "scenario", ["partial_mixed", "infra", "all_wrong", "valid_zero", "duplicate", "filtered", "pruned"],
)
def test_tree_projection_preserves_live_and_canonical_bundle_semantics(tmp_path, scenario):
    root, gym, attempts = _record_run(tmp_path, scenario)
    bundle, _ = build_bundle([(scenario, root)])
    run = bundle["runs"][0]
    assert run["method"] == "LC-DFT"
    assert run["history_observation_policy"] == "retain_completed_observations_v1"
    assert run["coverage"] == {"start": 0, "end": 1, "count": 2}
    live = {
        (row["rollout_id"], row["parent_state_id"]): row
        for row in gym._tt_sampler._ftba_bundle_records
    }
    canonical = {
        (row.rollout_id, row.parent_state_id): row
        for row in derive._bundle_history(attempts)
    }
    for row, attempt in zip(run["rollouts"], attempts, strict=True):
        parent_ids = {
            child["parent_selection_id"]: child["parent_state_id"]
            for child in attempt.children
        }
        replay_rows = {
            value["parent_state_id"]: value
            for value in replay._canonical_parent_bundles(
                attempt, run_label=scenario,
                contract=SimpleNamespace(r_target=attempt.manifest["r_target"]),
                parent_by_selection=parent_ids,
            )
        }
        for observed in row["bundles"]:
            key = (row["rollout_id"], observed["parent_state_id"])
            expected = live[key]
            assert observed["finite_child_rewards"] == expected["finite_child_rewards"]
            assert tuple(observed["finite_child_rewards"]) == canonical[key].finite_child_rewards
            assert observed["finite_child_rewards"] == replay_rows[key[1]]["finite_child_rewards"]
            assert observed["infra_excluded"] is expected["infra_excluded"]
            assert observed["infra_excluded"] is canonical[key].infra_excluded
            assert observed["infra_excluded"] is replay_rows[key[1]]["infra_excluded"]
            assert observed["expected_rollouts_per_parent"] == attempt.manifest["r_target"]
        if scenario == "partial_mixed":
            assert row["counts"]["infra"] == 2
            assert row["counts"]["completed"] == 6
            assert row["counts"]["finite_reward"] == 4
            assert all(not b["infra_excluded"] and b["completed_child_count"] == 3 for b in row["bundles"])
        elif scenario == "infra":
            assert row["counts"]["completed"] == row["counts"]["finite_reward"] == 0
            assert all(b["history_utility_status"] == "excluded" for b in row["bundles"])
        elif scenario == "all_wrong":
            assert row["counts"]["completed"] == 4
            assert row["raw_best"] is None
            assert all(b["history_utility_status"] == "zero_no_finite_reward" for b in row["bundles"])
        elif scenario == "valid_zero":
            assert row["raw_best"] == 0.0
            assert all(b["finite_child_rewards"] == [0.0, 0.0] for b in row["bundles"])
        elif scenario in {"duplicate", "filtered"}:
            assert row["counts"]["inserted"] == 0
            assert row["counts"]["rejected"] == 4
            assert row["counts"]["finite_reward"] == 4
            assert row["outcomes"][scenario] == 4
        elif scenario == "pruned":
            assert row["counts"]["inserted"] == 4
            assert row["counts"]["retained"] == 3
    children = {child["child_attempt_id"]: child for child in run["offspring"]}
    for child_id, child in children.items():
        assert child["sampler_reward"] == gym._tt_sampler._ftba_child_outcome_by_id[child_id]["sampler_reward"]
        assert child["evidence_refs"][0]["record_id"] == child_id
        if scenario in {"all_wrong", "infra"}:
            assert child["sampler_reward"] is None
            assert child["train_reward_observation"]["value"] == 0.0


def test_variable_initial_count_and_identical_state_names_are_run_scoped(tmp_path):
    roots = []
    for label, initial_count in [("three", 3), ("five", 5)]:
        root, _, _ = _record_run(tmp_path / label, "valid_zero", initial_count=initial_count, run_id=label)
        roots.append((label, root))
    bundle, _ = build_bundle(roots)
    assert [sum(node["role"] == "bootstrap" for node in run["nodes"]) for run in bundle["runs"]] == [3, 5]
    shared = [{node["state_id"] for node in run["nodes"]} for run in bundle["runs"]]
    assert {"initial_a", "initial_b", "initial_c"}.issubset(shared[0] & shared[1])
    assert [run["run_id"] for run in bundle["runs"]] == ["three", "five"]
    assert [run["rollouts"][0]["baseline_value"] for run in bundle["runs"]] == [3.0, 5.0]


def test_unknown_lineage_stays_out_of_known_pair_denominator():
    rows = [
        {"candidate_state_id": "a", "historical_lineage_path": ["root", "a"]},
        {"candidate_state_id": "b", "historical_lineage_path": ["root", "b"]},
        {"candidate_state_id": "missing", "historical_lineage_path": None},
    ]
    result = selected_relations(rows)
    assert result["known_pair_count"] == 1
    assert result["unknown_pair_count"] == 2
    assert result["sibling_fraction"] == 1.0
    assert result["mean_distance"] == 2
    missing = tree_metrics({"missing": {"state_id": "missing", "historical_lineage_path": None}}, ["missing"])
    assert missing["status"] == "unavailable"
    assert missing["archive_node_count"] == 1
    assert "mean_depth" not in missing


def test_dft_hard_lineage_tree_preserves_the_recorded_parents(tmp_path):
    root, _, attempts = _record_run(tmp_path, "hard-lineage", allocation_type="ranked_greedy_hard_lineage")
    bundle, _ = build_bundle([("hard-lineage", root)])
    run = bundle["runs"][0]
    assert run["method"] == "DFT (hard lineage)"
    snapshots = [row for row in run["snapshots"] if row["phase"] == "selection_input"]
    for snapshot, attempt in zip(snapshots, attempts, strict=True):
        assert snapshot["selected_ids"] == list(attempt.canonical.actual.selected_state_ids)


@pytest.mark.parametrize("hard_lineage", [False, True])
def test_real_puct_writer_projects_both_lineage_policies(tmp_path, hard_lineage):
    root = _build_raw_puct(tmp_path, hard_lineage=hard_lineage)
    bundle, _ = build_bundle([("PUCT", root)])
    run = bundle["runs"][0]
    assert run["method"] == ("puct_hard_lineage" if hard_lineage else "puct_no_lineage")
    assert run["history_observation_policy"] == "not_applicable"
    row = run["rollouts"][0]
    assert row["method_parameters"]["puct_c"] == 1.0
    assert row["puct_decisions"]
    snapshots = run["snapshots"]
    assert {s["phase"] for s in snapshots} == {"selection_input", "attempt_final"}
    for snapshot in snapshots:
        assert all(detail["puct_score"] is not None for detail in snapshot["candidate_details"])
        assert [d["candidate_state_id"] for d in row["puct_decisions"] if d["decision"] == "selected"] == snapshot["selected_ids"]
    assert all(b["history_utility_status"] == "not_applicable" for b in row["bundles"])
