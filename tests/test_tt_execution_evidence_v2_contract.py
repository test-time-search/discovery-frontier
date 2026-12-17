"""Current V2 replacements for runtime semantics formerly exercised via V1."""

from __future__ import annotations

import copy
import json
from dataclasses import replace
from types import SimpleNamespace

import pytest

from openevolve.evolving_gym.parent_selection.lambda_policy import parse_lambda_policy
from openevolve.evolving_gym.single_task_gym import SingleTaskEvolvingGym
from openevolve.evolving_gym.tt_sampler import TTStateSampler
from tests.test_tt_execution_evidence_v2_runtime import (
    _begin,
    _make_gym,
    _record_children,
)
from tools.tt_canonical_selector.common import CanonicalSelectorError
from tools.tt_canonical_selector.derive import _online_attempt_rows, _online_profile
from tools.tt_canonical_selector.evidence import load_observed_attempt


def _record_current_selection(tmp_path, *, allocation="max", policy=None, horizon=2, rollout=0, corrupt=None):
    gym = _make_gym(tmp_path, label="current", allocation_type=allocation, evidence_enabled=True)
    gym.tt_total_rollouts = gym._tt_sampler.cfg.total_rollouts = horizon
    if allocation == "max":
        policy = policy or {"type": "constant", "value": 0.5}
        gym.tt_allocation_lambda_policy_json = json.dumps(policy)
        gym._tt_sampler.cfg.allocation_lambda_policy = policy
        gym._tt_sampler._allocation_lambda_policy = parse_lambda_policy(policy)
    _begin(gym, tmp_path / "evidence", rollout, "current-attempt")
    session = gym._tt_execution_evidence_v2
    assert session is not None
    if corrupt is not None:
        original_record = session.record_selection

        def record_corrupted(**kwargs):
            snapshot = copy.deepcopy(kwargs["snapshot"])
            corrupt(snapshot)
            original_record(**{**kwargs, "snapshot": snapshot})

        session.record_selection = record_corrupted
    selected = gym._sample_tt_states(2, lineage_blocking=False)
    assert len(selected) == 2
    if gym.tt_evidence_status()["state"] == "incomplete":
        return gym, session.artifact_root, None
    _record_children(gym, selected, rollout_id=rollout, children_per_parent=2)
    children = sorted(session._child_attempt_ids)
    samples = [
        SimpleNamespace(
            metadata={"tt_context": {"child_attempt_id": child}},
            response="candidate", response_length=1,
            reward={"reward": 0.0, "metrics": {}, "artifacts": {}},
        )
        for child in children
    ]
    gym.flush_tt_sampler_execution(rollout, defer_evidence_completion=True)
    result = gym.write_tt_execution_evidence_v2_rollout(all_data=[samples], train_data=[samples])
    return gym, session.artifact_root, result


def _audit_selection(leaf, horizon):
    attempt = load_observed_attempt(leaf)
    profile = _online_profile(attempt, total_rollouts=horizon)
    parity, _, _, _ = _online_attempt_rows(
        attempt=attempt, profile=profile, source_profile_id="current-profile",
        history=(), total_rollouts=horizon, raw_score_direction="maximize",
    )
    assert parity["status"] == "passed"
    return attempt


@pytest.mark.parametrize(
    ("policy", "horizon", "rollout", "expected"),
    [
        ({"type": "linear_progress", "start": 0.0, "end": 1.0}, 2, 0, 0.0),
        ({"type": "linear_progress", "start": 0.0, "end": 1.0}, 2, 1, 1.0),
        ({"type": "linear_progress", "start": 1.0, "end": 0.0}, 2, 0, 1.0),
        ({"type": "linear_progress", "start": 1.0, "end": 0.0}, 2, 1, 0.0),
        ({"type": "centered_sigmoid_v1"}, 50, 24, 0.4692739995672883),
        ({"type": "reverse_centered_sigmoid_v1"}, 50, 24, 1.0 - 0.4692739995672883),
    ],
)
def test_v2_schedule_is_attested_and_independently_reconstructed(tmp_path, policy, horizon, rollout, expected):
    gym, leaf, result = _record_current_selection(tmp_path, policy=policy, horizon=horizon, rollout=rollout)
    assert result == str(leaf)
    attempt = _audit_selection(leaf, horizon)
    assert attempt.manifest["lambda_policy_attestation"] == policy
    assert attempt.manifest["effective_lambda"] == pytest.approx(expected)
    assert gym.last_execution_snapshot["strategy_attestation"]["lambda_progress"] == pytest.approx(rollout / (horizon - 1))


@pytest.mark.parametrize("policy_type", ["linear_progress", "constant", "centered_sigmoid_v1", "reverse_centered_sigmoid_v1"])
@pytest.mark.parametrize("corruption", ["policy", "horizon", "progress", "effective"])
def test_v2_rejects_lambda_schedule_tampering(tmp_path, policy_type, corruption):
    policy = (
        {"type": "linear_progress", "start": 0.0, "end": 1.0}
        if policy_type == "linear_progress" else
        {"type": "constant", "value": 0.5} if policy_type == "constant" else
        {"type": policy_type}
    )

    def corrupt(snapshot):
        metadata = snapshot["strategy_attestation"]
        if corruption == "policy":
            metadata["lambda_policy"]["unexpected"] = 1
        elif corruption == "horizon":
            metadata["lambda_total_rollouts"] = 51
        elif corruption == "progress":
            metadata["lambda_progress"] = 0.75
        else:
            metadata["effective_lambda"] = 0.123

    gym, leaf, result = _record_current_selection(tmp_path, policy=policy, horizon=50, rollout=24, corrupt=corrupt)
    if result is None:
        assert gym.tt_evidence_status()["state"] == "incomplete"
        assert set(gym.tt_evidence_status()["reasons"]) <= {"selection_recording_failed", "evidence_sink_write_failed"}
    else:
        with pytest.raises(CanonicalSelectorError, match="lambda|policy|horizon|progress"):
            _audit_selection(leaf, 50)


@pytest.mark.parametrize("corruption", ["quality", "prior", "rank", "rank_key", "pool", "branch", "selected_topk", "trace_score", "trace_rank"])
def test_v2_rejects_selector_evidence_tampering(tmp_path, corruption):
    def corrupt(snapshot):
        row = snapshot["candidate_snapshots"][0]
        if corruption == "quality":
            row["quality_score"] += 0.1
        elif corruption == "prior":
            row["prior_score"] *= 0.9
        elif corruption == "rank":
            row["quality_rank"] = 99
        elif corruption == "rank_key":
            other = snapshot["candidate_snapshots"][1]
            row["quality_rank"], other["quality_rank"] = other["quality_rank"], row["quality_rank"]
        elif corruption == "pool":
            row["pool_rank"] = None
        elif corruption == "branch":
            row["frontier_prior_reason"] = "no_exact_history"
        elif corruption == "selected_topk":
            snapshot["parent_selections"][0]["state_id"] = snapshot["candidate_snapshots"][-1]["state_id"]
        elif corruption == "trace_score":
            snapshot["allocation_steps"][0]["allocation_score"] += 0.1
        else:
            snapshot["allocation_steps"][0]["slot_rank"] = 99

    gym, leaf, result = _record_current_selection(tmp_path, allocation="ranked_topk", corrupt=corrupt)
    if result is None:
        # Invalid typed joins fail during publication; arithmetic parity is
        # checked independently when the complete evidence is read below.
        assert gym.tt_evidence_status()["state"] == "incomplete"
        assert set(gym.tt_evidence_status()["reasons"]) <= {"selection_recording_failed", "evidence_sink_write_failed"}
    else:
        with pytest.raises(CanonicalSelectorError, match="parity|rank|pool|candidate"):
            _audit_selection(leaf, 2)


def test_v2_begin_failure_preserves_runtime_attempt_and_selection(tmp_path, monkeypatch):
    sink_on = _make_gym(tmp_path, label="broken", allocation_type="ranked_topk", evidence_enabled=True)
    sink_off = _make_gym(tmp_path, label="off", allocation_type="ranked_topk", evidence_enabled=False)

    def fail_begin(*args, **kwargs):
        raise OSError("synthetic begin failure")

    monkeypatch.setattr(SingleTaskEvolvingGym, "_begin_tt_execution_evidence_v2", fail_begin)
    for gym in (sink_on, sink_off):
        _begin(gym, tmp_path / "evidence", 0, "runtime-owned-attempt")
    assert sink_on.tt_evidence_status() == {
        "state": "incomplete", "attempt_uuid": "runtime-owned-attempt",
        "reasons": ["evidence_sink_begin_failed"],
    }
    selected_on = sink_on._sample_tt_states(2, lineage_blocking=False)
    selected_off = sink_off._sample_tt_states(2, lineage_blocking=False)
    assert [state.id for state in selected_on] == [state.id for state in selected_off]
    assert sink_on.last_execution_snapshot == sink_off.last_execution_snapshot
    parent = selected_on[0].id
    assert sink_on._tt_execution.selected_context_for_state(parent) == sink_off._tt_execution.selected_context_for_state(parent)


def test_v2_resumed_sampler_and_child_identity_are_independent_of_sink(tmp_path):
    original = _make_gym(tmp_path, label="original", allocation_type="ranked_topk", evidence_enabled=False)
    resume = tmp_path / "resume.json"
    original._tt_sampler.save_resume_snapshot(str(resume))
    gyms = []
    for enabled in (False, True):
        gym = _make_gym(tmp_path, label=f"resumed-{enabled}", allocation_type="ranked_topk", evidence_enabled=enabled)
        gym._tt_sampler = TTStateSampler(
            replace(original._tt_sampler.cfg, file_path=str(tmp_path / f"resumed-{enabled}.json")),
            resume_snapshot_path=str(resume),
        )
        sample = gym._tt_sampler.sample_batch_with_context

        def capture(*args, _sample=sample, _gym=gym, **kwargs):
            picked, snapshot = _sample(*args, **kwargs)
            _gym.last_execution_snapshot = snapshot
            return picked, snapshot

        gym._tt_sampler.sample_batch_with_context = capture
        _begin(gym, tmp_path / "evidence", 0, "fixed-attempt")
        gym._sample_tt_states(2, lineage_blocking=False)
        gyms.append(gym)
    off, on = gyms
    assert on._tt_execution_evidence_v2.attempt_id == "fixed-attempt"
    assert on.last_execution_snapshot == off.last_execution_snapshot
    for parent in on.last_execution_snapshot["parent_selections"]:
        on_context = on._tt_execution.selected_context_for_state(parent["state_id"])
        off_context = off._tt_execution.selected_context_for_state(parent["state_id"])
        assert on_context == off_context
        assert on._tt_execution.build_sample_metadata(on_context, 1) == off._tt_execution.build_sample_metadata(off_context, 1)


@pytest.mark.parametrize("failure_stage", ["complete", "abort"])
def test_v2_completion_and_abort_sink_failures_are_noncausal(tmp_path, monkeypatch, failure_stage):
    gym = _make_gym(tmp_path, label=failure_stage, allocation_type="max", evidence_enabled=True)
    _begin(gym, tmp_path / "evidence", 0, "failure-attempt")
    selected = gym._sample_tt_states(2, lineage_blocking=False)
    _record_children(gym, selected, rollout_id=0, children_per_parent=2)
    before = gym._tt_sampler.resume_state_sha256()
    session = gym._tt_execution_evidence_v2

    def fail(*args, **kwargs):
        raise OSError("synthetic sink failure")

    if failure_stage == "complete":
        monkeypatch.setattr(session, "complete", fail)
        assert gym._complete_tt_execution_evidence_v2() is None
        expected = "evidence_sink_write_failed"
    else:
        monkeypatch.setattr(session, "mark_incomplete", fail)
        assert gym.abort_tt_execution_rollout(rollout_id=0, reason="runtime_abort") is None
        expected = "runtime_abort"
    assert gym._tt_sampler.resume_state_sha256() == before
    status = gym.tt_evidence_status()
    assert status["state"] == "incomplete"
    assert status["attempt_uuid"] == "failure-attempt"
    assert expected in status["reasons"]


def test_v2_preserves_ahc_executed_score_for_rejected_candidate(tmp_path):
    from openevolve.database import Program
    from openevolve.evolving_gym.execution_evidence import ExecutionEvidenceReader
    from tests.test_tt_execution_evidence_v2_runtime import _selected_context

    gym = _make_gym(tmp_path, label="rejected-ahc", allocation_type="ranked_topk", evidence_enabled=True)
    gym.config.template_variables["PROBLEM_TYPE"] = "ahc039"
    _begin(gym, tmp_path / "evidence", 0, "rejected-ahc-attempt", expected_rollouts_per_parent=2, requested_parent_batch_size=1)
    parent, = gym._sample_tt_states(1, lineage_blocking=False)
    parent_context = _selected_context(gym, parent)
    samples = []
    for index in range(2):
        context = {**parent_context, **gym._tt_execution.build_sample_metadata(parent_context, index)}
        metrics = {
            "reward": 4000.0 / 1500.0, "raw_score": None,
            "ahc_executed_raw_score": 4000.0, "correctness": 0.0,
            "validity": 0.0, "ahc_ale_bench_executed": True,
        }
        artifacts = {}
        assert gym._tt_update_from_result(
            context, Program(id=f"rejected-{index}", code="candidate"),
            metrics, artifacts, sampler_save=False,
        ) == "rejected_recorded"
        samples.append(SimpleNamespace(
            metadata={"tt_context": context}, response="candidate", response_length=1,
            reward={"reward": metrics["reward"], "metrics": metrics, "artifacts": artifacts},
        ))
    leaf = gym._tt_execution_evidence_v2.artifact_root
    gym.flush_tt_sampler_execution(0, defer_evidence_completion=True)
    assert gym.write_tt_execution_evidence_v2_rollout(all_data=[samples], train_data=[samples]) == str(leaf)
    for child in ExecutionEvidenceReader(leaf).iter_child_attempts():
        payload = child.extensions[0].payload
        assert payload["evaluation_metrics"]["raw_score"] == {"state": "null", "value": None}
        assert payload["evaluation_metrics"]["ahc_executed_raw_score"] == {"state": "finite", "value": 4000.0}
        assert payload["sampler_update"]["entered_parent_buffer"] is False
    observed = load_observed_attempt(leaf)
    for child in observed.children:
        assert child["sampler_reward"] is None
        assert child["train_reward_observation"]["value"] == pytest.approx(4000.0 / 1500.0)
        assert child["evaluation_completed"] is True
        assert child["infra_excluded"] is False
