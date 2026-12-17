"""Live sampler evidence for partially observed canonical DFT bundles."""

import json
from dataclasses import replace
from types import SimpleNamespace

import pytest

from openevolve.evolving_gym.tt_sampler import TTSamplerConfig, TTStateSampler
from openevolve.evolving_gym.tt_state import TTState
from openevolve.database import Program
from tests.test_tt_execution_evidence_v2_runtime import _begin, _make_gym, _selected_context
from tools.tt_canonical_selector.evidence import load_observed_attempt
from tools.tt_canonical_selector.derive import _bundle_history


def _state(state_id, value, parent=None):
    return TTState(
        id=state_id, program_id=state_id, parent_state_id=parent, timestep=0,
        value=value, raw_score=value, code=state_id, construction=[state_id],
        metadata={"sampler_reward": value},
    )


def _sampler(tmp_path, allocation="ranked_topk", r=3, selector="dft"):
    coverage = allocation == "max"
    config = TTSamplerConfig(
        file_path=str(tmp_path / "sampler.json"), parent_selector=selector,
        allocation_type=allocation if selector == "dft" else None,
        allocation_lambda_policy=(
            {"type": "constant", "value": 0.5} if coverage else None
        ),
        total_rollouts=4 if coverage else None,
        lc_lambda=0.5 if selector.startswith("lc_") else None,
        dft_r_target=r, batch_size=1, topk_children=0,
    )
    sampler = TTStateSampler(config)
    sampler.add_initial_states([_state("root", 0.1)], save=False)
    return sampler


def _context(rollout, r):
    return {
        "run_id": "partial-bundle-test", "rollout_id": rollout,
        "audit_attempt_uuid": f"attempt-{rollout}",
        "selection_batch_id": f"selection-{rollout}",
        "requested_parent_batch_size": 1, "expected_rollouts_per_parent": r,
    }


def _child(sampler, bundle, index, *, reward=None, infra=False, rollout=0):
    context = {
        **_context(rollout, sampler.cfg.dft_r_target),
        "parent_selection_id": bundle, "child_attempt_id": f"{bundle}:{index}",
        "parent_state_id": "root", "ftba_evaluation_completed": not infra,
        "ftba_infra_error_phase": "evaluation" if infra else None,
        # Deliberately supply an infrastructure zero: it must not become a
        # finite task observation even if an upstream caller supplies one.
        "ftba_child_sampler_reward": 0.0 if infra else None,
    }
    if reward is not None and not infra:
        sampler.update_with_context(
            _state(context["child_attempt_id"], reward, "root"), "root",
            execution_context=context, save=False,
        )
    else:
        sampler.record_failed_rollout_with_context("root", execution_context=context)


def _snapshot(sampler, rollout=1):
    _, snapshot = sampler.sample_batch_with_context(
        1, lineage_blocking=False, parent_selector="dft",
        execution_context=_context(rollout, sampler.cfg.dft_r_target),
    )
    return snapshot


@pytest.mark.parametrize("allocation", ["ranked_topk", "max"])
def test_partial_64_bundle_keeps_63_observations_and_nominal_budget(tmp_path, allocation):
    sampler = _sampler(tmp_path, allocation=allocation, r=64)
    for index in range(63):
        _child(sampler, "partial", index, reward=-2.0)
    assert sampler._ftba_bundle_records == []
    _child(sampler, "partial", 63, infra=True)

    record = sampler._ftba_bundle_records[0]
    assert record["observed_child_attempt_count"] == 64
    assert record["expected_rollouts_per_parent"] == 64
    assert record["completed_child_count"] == 63
    assert record["infra_child_count"] == 1
    assert record["partial_observed_bundle"] is True
    assert record["include_in_qhat_evidence"] is True
    assert record["infra_excluded"] is False
    assert record["finite_child_rewards"] == [-2.0] * 63
    assert record["Y_bundle_max"] == -2.0  # Infrastructure zero is absent.
    snapshot = _snapshot(sampler)
    attestation = snapshot["strategy_attestation"]
    assert attestation["resolved_r_target"] == 64
    assert attestation["reference_child_reward_count"] == 63
    assert attestation["reference_ready"] is False
    assert sampler._T == sampler._n["root"] == 64


@pytest.mark.parametrize("allocation", ["ranked_topk", "max"])
def test_partial_exact_quality_uses_observed_max_and_fixed_exponent(tmp_path, allocation):
    sampler = _sampler(tmp_path, allocation=allocation)
    _child(sampler, "partial", 0, reward=1.0)
    _child(sampler, "partial", 1, reward=2.0)
    _child(sampler, "partial", 2, infra=True)
    for index in range(3):
        _child(sampler, "support", index, reward=-1.0)

    snapshot = _snapshot(sampler)
    root = next(row for row in snapshot["candidate_snapshots"] if row["state_id"] == "root")
    # Independent calculation: reference [-1,-1,-1,1,2]; the two bundle
    # maxima have corrected CDF 4.5/6 and 1.5/6. Each is one r=3 trial.
    expected = ((4.5 / 6) ** 3 + (1.5 / 6) ** 3) / 2
    assert root["quality_score"] == pytest.approx(expected, rel=0, abs=1e-15)
    assert root["exact_evidence_count"] == 2
    assert snapshot["strategy_attestation"]["reference_child_reward_count"] == 5


@pytest.mark.parametrize("infra_count", [0, 1, 3])
def test_completed_invalid_remains_zero_utility_but_all_infra_is_excluded(tmp_path, infra_count):
    sampler = _sampler(tmp_path)
    for index in range(3):
        _child(sampler, "support", index, reward=1.0)
    for index in range(3):
        _child(sampler, "no_finite", index, infra=index < infra_count)
    record = sampler._ftba_bundle_records[-1]
    assert record["finite_child_rewards"] == []
    assert record["completed_child_count"] == 3 - infra_count
    assert record["infra_child_count"] == infra_count
    assert record["partial_observed_bundle"] is (infra_count == 1)
    assert record["infra_excluded"] is (infra_count == 3)
    assert record["include_in_qhat_evidence"] is (infra_count != 3)
    root = next(row for row in _snapshot(sampler)["candidate_snapshots"] if row["state_id"] == "root")
    assert root["exact_evidence_count"] == (1 if infra_count == 3 else 2)
    assert root["quality_score"] == pytest.approx(
        (1.5 / 4) ** 3 / (1 if infra_count == 3 else 2), rel=0, abs=1e-15,
    )


@pytest.mark.parametrize("selector", ["puct_hard_lineage", "puct_no_lineage"])
def test_puct_bundle_exclusion_and_visit_updates_are_unchanged(tmp_path, selector):
    sampler = _sampler(tmp_path, selector=selector)
    _child(sampler, "partial", 0, reward=-2.0)
    _child(sampler, "partial", 1, reward=-1.0)
    _child(sampler, "partial", 2, infra=True)
    record = sampler._ftba_bundle_records[0]
    assert record["infra_excluded"] is True
    assert record["include_in_qhat_evidence"] is False
    assert "partial_observed_bundle" not in record
    assert sampler._T == sampler._n["root"] == 3


def test_native_resume_preserves_partial_evidence_and_next_selection(tmp_path):
    sampler = _sampler(tmp_path)
    _snapshot(sampler, rollout=0)
    _child(sampler, "partial", 0, reward=1.0)
    _child(sampler, "partial", 1, reward=2.0)
    _child(sampler, "partial", 2, infra=True)
    path = tmp_path / "resume.json"
    sampler.save_resume_snapshot(str(path))
    restored = TTStateSampler(
        replace(sampler.cfg, file_path=str(tmp_path / "restored.json")),
        resume_snapshot_path=str(path),
    )
    assert restored.resume_state_sha256() == sampler.resume_state_sha256()
    assert restored._ftba_bundle_records == sampler._ftba_bundle_records
    assert _snapshot(restored) == _snapshot(sampler)


def test_native_resume_rejects_old_unversioned_history_policy(tmp_path):
    sampler = _sampler(tmp_path)
    path = tmp_path / "resume.json"
    sampler.save_resume_snapshot(str(path))
    payload = json.loads(path.read_text())
    assert payload["configuration"].pop("history_observation_policy") == (
        "retain_completed_observations_v1"
    )
    path.write_text(json.dumps(payload))
    with pytest.raises(ValueError, match="selector configuration does not match"):
        TTStateSampler(
            replace(sampler.cfg, file_path=str(tmp_path / "restored.json")),
            resume_snapshot_path=str(path),
        )


@pytest.mark.parametrize("allocation", ["ranked_topk", "max"])
def test_actual_v2_writer_preserves_partial_history_observation_policy(tmp_path, allocation):
    gym = _make_gym(tmp_path, label="partial-history", allocation_type=allocation, evidence_enabled=True)
    gym._tt_sampler = _sampler(tmp_path, allocation=allocation)
    gym.tt_total_rollouts = gym._tt_sampler.cfg.total_rollouts = 4
    gym.tt_dft_r_target = 3
    output_root = tmp_path / "evidence"
    _begin(gym, output_root, 0, "partial-policy-attempt", expected_rollouts_per_parent=3, requested_parent_batch_size=1)
    parent, = gym._sample_tt_states(1, lineage_blocking=False)
    parent_context = _selected_context(gym, parent)
    samples = []
    for index, kind in enumerate(("valid", "wrong", "infra")):
        context = {**parent_context, **gym._tt_execution.build_sample_metadata(parent_context, index)}
        reward = 1.0 if kind == "valid" else 0.0
        metrics = {
            "reward": reward, "raw_score": reward if kind == "valid" else None,
            "correctness": 1.0 if kind == "valid" else 0.0,
            "validity": 1.0 if kind == "valid" else 0.0,
        }
        artifacts = {"current_solution": {"data": [[index, reward]]}}
        if kind == "infra":
            artifacts.update(infrastructure_status="failed", error_type="worker_unavailable")
        gym._tt_update_from_result(
            context, Program(id=f"child-{index}", code="candidate"),
            metrics, artifacts, sampler_save=False,
        )
        samples.append(SimpleNamespace(
            metadata={"tt_context": context}, response="candidate", response_length=9,
            reward={"reward": reward, "metrics": metrics, "artifacts": artifacts},
        ))
    leaf = gym._tt_execution_evidence_v2.artifact_root
    gym.flush_tt_sampler_execution(0, defer_evidence_completion=True)
    assert gym.write_tt_execution_evidence_v2_rollout(all_data=[samples], train_data=[samples]) == str(leaf)
    observed = load_observed_attempt(leaf)
    assert observed.manifest["history_observation_policy"] == "retain_completed_observations_v1"
    assert observed.manifest["allocation_type"] == allocation
    children = sorted(observed.children, key=lambda row: row["rollout_idx_within_parent"])
    assert [row["sampler_reward"] for row in children] == [1.0, None, None]
    assert [row["evaluation_completed"] for row in children] == [True, True, False]
    assert [row["infra_excluded"] for row in children] == [False, False, True]
    assert [row["train_reward_observation"]["value"] for row in children] == [1.0, 0.0, 0.0]
    assert all(row["entered_train_batch"] for row in children)
    bundle, = _bundle_history((observed,))
    assert bundle.expected_rollouts_per_parent == 3
    assert bundle.infra_excluded is False
    assert bundle.finite_child_rewards == tuple(gym._tt_sampler._ftba_bundle_records[0]["finite_child_rewards"]) == (1.0,)
