from __future__ import annotations

import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from tools.tt_canonical_selector import replay
from tools.tt_canonical_selector.derive import main as derive_main
from tests.test_tt_execution_evidence_v2_runtime import (
    Program,
    _begin,
    _make_gym,
    _selected_context,
)


POLICY = "retain_completed_observations_v1"


@pytest.mark.parametrize(
    ("allocation", "selector_schema"),
    [
        ("ranked_topk", "canonical_dft.ranked_topk"),
        ("max", "max_selector_v1"),
    ],
)
def test_replay_source_policy_changes_identity_only_for_new_history(
    allocation, selector_schema,
):
    contract = replay.AdapterContract(
        adapter_id="execution_evidence_v2_canonical_dft", source_schema="execution_evidence_v2",
        selector_schema=selector_schema, source_allocation_type=allocation,
        k=2, pool_multiplier=8, candidate_pool_policy="quality_top_m",
        r_target=4, frontier_prior_c=0.5,
    )
    manifest = {"lambda_policy_attestation": {"type": "constant", "value": 0.5}, "lambda_total_rollouts": 2}
    old_profile = replay._source_execution_profile(
        SimpleNamespace(manifest=manifest, path=Path("source")), contract=contract, total_rollouts=2,
    )
    explicit_old_profile = replay._source_execution_profile(
        SimpleNamespace(
            manifest={**manifest, "history_observation_policy": "exclude_any_infra_v1"},
            path=Path("source"),
        ), contract=contract, total_rollouts=2,
    )
    new_profile = replay._source_execution_profile(
        SimpleNamespace(
            manifest={**manifest, "history_observation_policy": POLICY},
            path=Path("source"),
        ), contract=contract, total_rollouts=2,
    )
    assert old_profile == explicit_old_profile
    assert "history_observation_policy" not in old_profile
    assert new_profile == {**old_profile, "history_observation_policy": POLICY}

    # Spell out the previous source contract: adding even a default policy key
    # would change the canonical bytes and break existing portable identities.
    old_contract = {
        "run_id": "fixture-run", "family": "ac_inequalities", "task_profile": "ac1",
        "model": "fixture-model", "baseline_semantics": "canonical_dft",
        "raw_score_provenance": "task_raw_score",
        "failure_raw_score_semantics": "unknown_is_null",
        "adapter_id": contract.adapter_id, "source_schema_version": contract.source_schema,
        "source_selector_schema_version": contract.selector_schema,
        "source_candidate_pool_policy": contract.candidate_pool_policy,
        **old_profile,
        "source_quality_formula_id": "canonical_dft.two_branch_exact_mean",
        "source_historical_formula_id": None,
        "source_quality_semantics": "canonical_dft",
        "canonical_replay_formula_id": "canonical_dft.two_branch_exact_mean",
        "rollout_count": 2,
    }
    summary = {"observed_child_count": 16}
    old_payload = {
        "schema_version": "canonical_replay_source_run_fingerprint_v3",
        "source_contract": old_contract, "source_evidence_summary": summary,
    }
    expected_hash = "sha256:" + hashlib.sha256(json.dumps(
        old_payload, sort_keys=True, separators=(",", ":"),
        ensure_ascii=True, allow_nan=False,
    ).encode()).hexdigest()
    old = replay._source_run_fingerprint(run=old_contract, run_summary=summary)
    assert old["source_contract"] == old_contract
    assert old["fingerprint"] == expected_hash
    explicit_old = replay._source_run_fingerprint(
        run={**old_contract, "history_observation_policy": "exclude_any_infra_v1"},
        run_summary=summary,
    )
    assert explicit_old == old
    new = replay._source_run_fingerprint(
        run={**old_contract, **new_profile}, run_summary=summary,
    )
    assert new["source_contract"] == {**old_contract, "history_observation_policy": POLICY}
    assert new["fingerprint"] != old["fingerprint"]


def test_partial_dft_history_survives_portable_pack_and_replay(tmp_path):
    gym = _make_gym(
        tmp_path, label="partial-portable", allocation_type="max", evidence_enabled=True,
    )
    gym.tt_total_rollouts = gym._tt_sampler.cfg.total_rollouts = 2
    gym.tt_dft_r_target = gym._tt_sampler.cfg.dft_r_target = 4
    gym._tt_sampler.cfg.max_buffer_size = 100
    gym._tt_sampler.cfg.topk_children = 0
    gym.config.template_variables["PROBLEM_TYPE"] = "erdos_min_overlap"
    output_root = tmp_path / "recorded"

    for rollout_id in range(2):
        _begin(gym, output_root, rollout_id, f"partial-{rollout_id}", expected_rollouts_per_parent=4)
        parents = gym._sample_tt_states(2, lineage_blocking=False)
        groups = []
        for slot, parent in enumerate(parents):
            base = _selected_context(gym, parent)
            group = []
            # One positive score, valid zero, completed invalid, and infra
            # outcome in each nominal R=4 bundle. Synthetic evaluator outputs
            # enter the actual gym/sampler/writer; no real verifier is run.
            for index in range(4):
                context = {**base, **gym._tt_execution.build_sample_metadata(base, index)}
                reward = float(slot + 1) if index == 0 else 0.0
                metrics = {
                    "reward": reward, "raw_score": None if index >= 2 else reward,
                    "correctness": float(index < 2), "validity": float(index < 2),
                }
                artifacts = {"current_solution": {"data": [[rollout_id, slot, index]]}}
                if index == 3:
                    artifacts.update(infrastructure_status="failed", error_type="worker_unavailable")
                gym._tt_update_from_result(
                    context, Program(id=f"child-{rollout_id}-{slot}-{index}", code="candidate"),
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

    source = tmp_path / "portable-source"
    replay.main([
        "pack", "--run", f"partial={output_root / 'records' / 'execution_evidence_v2'}",
        "--total-rollouts", "2", "--out-dir", str(source),
    ])
    registry = json.loads((source / "run_registry.json").read_text())
    assert registry["runs"][0]["history_observation_policy"] == POLICY
    fingerprints = [json.loads(line) for line in (source / "run_fingerprint.jsonl").read_text().splitlines()]
    assert fingerprints[0]["source_contract"]["history_observation_policy"] == POLICY
    bundles = [json.loads(line) for line in (source / "parent_bundles.jsonl").read_text().splitlines()]
    assert len(bundles) == 4
    assert all(row["expected_rollouts_per_parent"] == 4 for row in bundles)
    assert all(row["infra_error_count"] == 1 and not row["infra_excluded"] for row in bundles)
    assert all(row["finite_child_reward_count"] == 2 for row in bundles)
    packed_history = {
        (row["rollout_id"], row["parent_state_id"]): (row["finite_child_rewards"], row["infra_excluded"])
        for row in bundles
    }
    live_history = {
        (row["rollout_id"], row["parent_state_id"]): (row["finite_child_rewards"], row["infra_excluded"])
        for row in gym._tt_sampler._ftba_bundle_records
    }
    assert packed_history == live_history
    batches = [json.loads(line) for line in (source / "source_batches.jsonl").read_text().splitlines()]
    assert batches[1]["production_history_quality_attested"] is True
    frontier = [json.loads(line) for line in (source / "frontier_curves.jsonl").read_text().splitlines()]
    assert frontier[1]["reference_child_reward_count"] == 4

    audit = tmp_path / "replay-audit"
    derive_main([
        "replay", "--source-dir", str(source),
        "--max-lambda-policy", 'fixed={"type":"constant","value":0.5}',
        "--out-dir", str(audit),
    ])
    derived_registry = json.loads((audit / "run_registry.json").read_text())
    assert all(
        row["canonical_profile"]["history_observation_policy"] == POLICY
        for row in derived_registry["profiles"]
    )
