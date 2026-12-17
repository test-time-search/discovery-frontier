"""Delta child evidence preserves the full-snapshot trace and failure contract."""

from __future__ import annotations

import threading
import json
from types import SimpleNamespace

import pytest

import test_tt_execution_evidence_v2_runtime as runtime
from openevolve.evolving_gym.tt_execution_evidence import TTExecutionEvidenceV2Attempt
from openevolve.evolving_gym.resume_evidence import save_resume_evidence


def test_sync_states_orders_only_unemitted_facts_and_keeps_ledger_updates():
    session = object.__new__(TTExecutionEvidenceV2Attempt)
    session._lock = threading.RLock()
    session.resume_provenance = {}
    session.state_ledger = {"old": {"state_id": "old", "value": 0}}
    session._emitted_state_ids = {"old"}
    session._pending_state_ids = set()
    sorted_ids = []

    class InsertionIndices(dict):
        def get(self, key, default=None):
            sorted_ids.append(key)
            return super().get(key, default)

    session.insertion_indices = InsertionIndices(old=0, early=1, late=2)
    written = []
    session.writer = SimpleNamespace(write=written.append)
    session._state_record = dict
    session.sync_states([
        {"state_id": "late"}, {"state_id": "old", "value": 1},
        {"state_id": "early"}, {"state_id": "unindexed_z"},
        {"state_id": "unindexed_a"},
    ])
    assert [row["state_id"] for row in written] == [
        "early", "late", "unindexed_a", "unindexed_z",
    ]
    assert "old" not in sorted_ids
    assert session.state_ledger["old"]["value"] == 1
    session.sync_states([])
    assert len(written) == len(sorted_ids) == 4


def test_sync_states_retries_pending_facts_without_rescanning_history():
    session = object.__new__(TTExecutionEvidenceV2Attempt)
    session._lock = threading.RLock()
    session.resume_provenance = {}

    class Ledger(dict):
        def items(self):
            pytest.fail("child sync must not scan historical state rows")

    session.state_ledger = Ledger(
        prior={"state_id": "prior"}, later={"state_id": "later", "value": 0},
    )
    session.insertion_indices = {"prior": 2, "later": 7, "new": 8}
    session._emitted_state_ids = set()
    session._pending_state_ids = set(session.state_ledger)
    session._state_record = dict
    written = []

    def fail_second_write(row):
        if row["state_id"] == "later":
            raise OSError("temporary write failure")
        written.append(row)

    session.writer = SimpleNamespace(write=fail_second_write)
    with pytest.raises(OSError, match="temporary write failure"):
        session.sync_states([])
    assert [row["state_id"] for row in written] == ["prior"]
    session.writer.write = written.append
    session.sync_states([{"state_id": "later", "value": 1}, {"state_id": "new"}])
    session.sync_states([])
    assert [row["state_id"] for row in written] == ["prior", "later", "new"]
    assert written[1]["value"] == 1
    assert session._pending_state_ids == set()


def test_insert_ordinals_scan_history_once_per_attempt(tmp_path):
    gym = runtime._make_gym(
        tmp_path, label="ordinals", allocation_type="ranked_topk", evidence_enabled=True,
    )

    class InsertionIndices(dict):
        scans = 0

        def values(self):
            self.scans += 1
            return super().values()

    indices = InsertionIndices()
    gym._tt_execution_evidence_v2_insertion_indices = indices
    for rollout in range(2):
        runtime._begin(
            gym, tmp_path / "evidence", rollout, f"ordinal-attempt-{rollout}",
            expected_rollouts_per_parent=2, requested_parent_batch_size=1,
        )
        parents = gym._sample_tt_states(1, lineage_blocking=False)
        runtime._record_children(gym, parents, rollout_id=rollout, children_per_parent=2)
        gym.flush_tt_sampler_execution(rollout)
        assert gym.tt_evidence_status()["state"] == "complete"
        assert indices.scans == rollout + 1
    ordinals = list(dict.values(indices))
    assert sorted(ordinals) == list(range(len(ordinals)))


def _mixed_round(tmp_path, *, full_snapshots: bool, allocation_type: str):
    label = "full" if full_snapshots else "delta"
    gym = runtime._make_gym(
        tmp_path, label=label, allocation_type=allocation_type, evidence_enabled=True,
    )
    gym.tt_dft_r_target = gym._tt_sampler.cfg.dft_r_target = 5
    for state in gym._tt_sampler._states:
        state.created_at = 0.0
    runtime._begin(
        gym, tmp_path / f"evidence-{label}", 0, "fixed-attempt",
        expected_rollouts_per_parent=5, requested_parent_batch_size=1,
    )
    parent = gym._sample_tt_states(1, lineage_blocking=False)[0]
    base = runtime._selected_context(gym, parent)
    session = gym._tt_execution_evidence_v2
    artifact_root = session.artifact_root
    snapshot = gym._tt_sampler.execution_state_snapshot
    snapshot_calls = []

    def counted_snapshot():
        snapshot_calls.append(True)
        return snapshot()

    gym._tt_sampler.execution_state_snapshot = counted_snapshot
    if full_snapshots:
        record_child = session.record_child

        def legacy_child(**kwargs):
            kwargs["state_rows"] = counted_snapshot()
            return record_child(**kwargs)

        session.record_child = legacy_child

    outcomes = []
    for index, kind in enumerate(("low", "high", "duplicate", "filter", "timeout")):
        context = {**base, **gym._tt_execution.build_sample_metadata(base, index)}
        if kind == "timeout":
            gym._tt_record_failure(context, error_type="timeout", evaluation_completed=True)
            gym._record_tt_execution_evidence_v2_child(
                tt_context=context, child_program_id="program_timeout",
                child_metrics={"correctness": 0.0, "reward": 0.0},
                outcome="rejected_recorded", generated_state_id=None,
                evaluation_status="completed", infrastructure_status="ok",
                error_type="timeout", timeout=True, rejection_reason="timeout",
            )
            continue
        child = runtime.TTState(
            id=f"child_{kind}", program_id=f"program_{kind}",
            parent_state_id=parent.id, timestep=parent.timestep + 1,
            value=float(10 + index), raw_score=float(10 + index),
            code=f"code_{kind}", construction=["low" if kind == "duplicate" else kind],
            parent_values=[parent.value], created_at=0.0,
            metadata={
                "problem_type": "first_autocorrelation_inequality" if kind == "filter" else "synthetic_canary",
                "sampler_reward": float(10 + index),
                **{key: context[key] for key in ("selection_batch_id", "parent_selection_id", "child_attempt_id")},
            },
        )
        update = gym._tt_sampler.update_with_context(
            child, parent.id, save=False, parent_snapshot=context,
            execution_context={
                **gym._tt_execution_context(context),
                "child_state_id": child.id, "child_program_id": child.program_id,
            },
        )
        gym._record_tt_sampler_events(list(update["events"]))
        outcome = update["outcome"]
        outcomes.append(outcome)
        gym._record_tt_execution_evidence_v2_child(
            tt_context=context, child_program_id=child.program_id,
            child_metrics={"correctness": 1.0, "raw_score": child.raw_score, "reward": child.value},
            outcome=outcome, generated_state_id=child.id if outcome == "added" else None,
            generated_state=child if outcome == "added" else None,
            proposed_state=child, evaluation_status="completed",
            infrastructure_status="ok", error_type=None,
            update_status=f"update_attempted:{outcome}",
            entered_parent_buffer=outcome == "added",
        )
    assert outcomes == ["added", "added", "not_added_filter", "not_added_filter"]
    assert len(snapshot_calls) == (5 if full_snapshots else 0)
    gym.flush_tt_sampler_execution(0)
    assert len(snapshot_calls) == (6 if full_snapshots else 1)
    assert gym.tt_evidence_status()["state"] == "complete"
    root = tmp_path / f"evidence-{label}"
    sidecar = save_resume_evidence(gym, str(root), 0)
    saved = json.loads((root / sidecar).read_text())
    assert saved["state_ledger"] == gym._tt_execution_evidence_v2_state_ledger
    assert saved["insertion_indices"] == gym._tt_execution_evidence_v2_insertion_indices
    return gym, runtime.ExecutionEvidenceReader(artifact_root)


@pytest.mark.parametrize("allocation_type", ["ranked_topk", "max"])
def test_delta_children_preserve_full_snapshot_trace_and_final_boundary(tmp_path, allocation_type):
    legacy, old = _mixed_round(tmp_path, full_snapshots=True, allocation_type=allocation_type)
    delta, new = _mixed_round(tmp_path, full_snapshots=False, allocation_type=allocation_type)
    for reader_method in (
        "iter_states", "iter_child_attempts", "iter_runtime_events", "iter_archive_memberships",
    ):
        assert list(getattr(old, reader_method)()) == list(getattr(new, reader_method)())
    assert len(list(new.iter_child_attempts())) == 5
    assert {state.state_id for state in new.iter_states()} >= {"child_low", "child_high"}
    memberships = {row.state_id: row.present for row in new.iter_archive_memberships() if row.snapshot_phase == "attempt_final"}
    assert memberships["child_low"] is False
    assert memberships["child_high"] is True
    assert delta._tt_sampler._n == legacy._tt_sampler._n
    assert delta._tt_sampler._m == legacy._tt_sampler._m
    assert delta._tt_sampler._T == legacy._tt_sampler._T
    assert delta._tt_execution_evidence_v2_state_ledger == legacy._tt_execution_evidence_v2_state_ledger


def test_partial_sampler_update_still_takes_full_snapshot_and_fails_closed(tmp_path, monkeypatch):
    gym = runtime._make_gym(
        tmp_path, label="partial", allocation_type="ranked_topk", evidence_enabled=True,
    )
    gym.tt_dft_r_target = gym._tt_sampler.cfg.dft_r_target = 1
    runtime._begin(
        gym, tmp_path / "evidence-partial", 0, "partial-attempt",
        expected_rollouts_per_parent=1, requested_parent_batch_size=1,
    )
    parent = gym._sample_tt_states(1, lineage_blocking=False)[0]
    base = runtime._selected_context(gym, parent)
    context = {**base, **gym._tt_execution.build_sample_metadata(base, 0)}
    sampler = gym._tt_sampler
    original_update = sampler.update_with_context
    original_snapshot = sampler.execution_state_snapshot
    snapshots = []

    def partial_update(*args, **kwargs):
        original_update(*args, **kwargs)
        raise RuntimeError("insert succeeded but event handoff failed")

    def snapshot():
        snapshots.append(True)
        return original_snapshot()

    monkeypatch.setattr(sampler, "update_with_context", partial_update)
    monkeypatch.setattr(sampler, "execution_state_snapshot", snapshot)
    result = gym._tt_update_from_result(
        context, runtime.Program(id="partial-child", code="candidate"),
        {"correctness": 1.0, "raw_score": 10.0, "reward": 10.0},
        {"current_solution": {"data": [1.0, 2.0]}}, sampler_save=False,
    )
    assert result == "update_failed_after_attempt"
    assert len(snapshots) == 1
    assert any(state.program_id == "partial-child" for state in sampler._states)
    assert gym.tt_evidence_status()["state"] == "incomplete"
    assert "child_recording_failed" in gym.tt_evidence_status()["reasons"]
