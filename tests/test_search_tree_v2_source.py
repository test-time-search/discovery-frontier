from __future__ import annotations

import json
from dataclasses import replace

import pytest

from openevolve.evolving_gym.execution_evidence import (
    AttemptEvidence, EvidenceStatus, ExecutionEvidenceWriter,
)
from openevolve.evolving_gym.execution_evidence_registry import ExecutionEvidenceRunRegistryWriter
from tests.test_tt_execution_evidence_adapter import _canonical_dft_v2_fixture
from tests.test_tt_execution_evidence_run_registry import _write_attempt
from tests.test_tt_execution_evidence_v2 import _run
from tools.tt_canonical_selector import search_tree_source as source_module
from tools.tt_canonical_selector.search_tree_source import (
    TreeSourceChanged, TreeSourceError, assert_source_unchanged,
    iter_tree_attempts, prepare_tree_source,
)
from tools.tt_canonical_selector.search_tree import build_bundle


def _bare_leaf(root, run, index=0, attempt_id="a0", status=EvidenceStatus.COMPLETE):
    leaf = root / f"rollout_{index:07d}_attempt_{attempt_id}"
    writer = ExecutionEvidenceWriter(leaf, run)
    writer.write(AttemptEvidence(attempt_id, index, 0, f"invocation:{attempt_id}"))
    if status is EvidenceStatus.COMPLETE:
        writer.complete()
    else:
        writer.mark_incomplete("fixture_failure")
    return leaf


def test_registry_prefix_stops_at_gap_then_accepts_completed_retry(tmp_path):
    root = tmp_path / "records" / "execution_evidence_v2"
    run = replace(_run(), total_rollouts=3)
    for index, status in [(0, EvidenceStatus.COMPLETE), (1, EvidenceStatus.INCOMPLETE),
                          (2, EvidenceStatus.COMPLETE)]:
        _write_attempt(root, run, rollout_id=index, attempt_id=f"a{index}", status=status)
    source = prepare_tree_source(tmp_path)
    assert source.root == root
    assert source.scope == "completed_prefix"
    assert source.status == "incomplete"
    assert source.source_metadata["selected_rollout_ids"] == [0]
    assert source.source_metadata["missing_rollout_ids"] == [1]
    assert {row["attempt_id"]: row["omission_reason"] for row in source.source_metadata["omitted_attempts"]} == {
        "a1": "not_complete", "a2": "outside_selected_prefix",
    }
    with pytest.raises(TreeSourceError, match="not complete"):
        prepare_tree_source(root, require_complete_run=True)
    _write_attempt(root, run, rollout_id=1, attempt_id="a1-retry", status=EvidenceStatus.COMPLETE)
    with pytest.raises(TreeSourceChanged):
        assert_source_unchanged(source)
    completed = prepare_tree_source(root, require_complete_run=True)
    assert completed.scope == "complete_run"
    assert [row["attempt_id"] for row in completed.source_metadata["selected_attempts"]] == ["a0", "a1-retry", "a2"]
    limited = prepare_tree_source(root, through_rollout=0, require_complete_run=True)
    assert limited.scope == "completed_prefix"
    assert limited.source_metadata["selected_rollout_ids"] == [0]


def test_registry_latest_active_attempt_does_not_hide_chosen_complete_leaf(tmp_path):
    root = tmp_path / "execution_evidence_v2"
    run = replace(_run(), total_rollouts=1)
    _, chosen = _write_attempt(root, run, rollout_id=0, attempt_id="done", status=EvidenceStatus.COMPLETE)
    active = ExecutionEvidenceRunRegistryWriter(root, run).begin_attempt(
        rollout_id=0, attempt_id="retry-active", invocation_id="retry-invocation",
    )
    # A begun registry entry can precede creation of its leaf directory.
    assert not (root / active.leaf_path).exists()
    source = prepare_tree_source(root)
    assert source.status == "in_progress"
    assert source.attempt_paths == (chosen,)
    rollout = source.source_metadata["rollouts"][0]
    assert rollout["chosen_attempt_id"] == "done"
    assert rollout["latest_attempt_id"] == "retry-active"
    assert source.source_metadata["omitted_attempts"][0]["status"] == "in_progress"


def test_registry_without_any_completed_prefix_remains_metadata_only(tmp_path):
    root = tmp_path / "execution_evidence_v2"
    run = replace(_run(), total_rollouts=2)
    ExecutionEvidenceRunRegistryWriter(root, run).begin_attempt(
        rollout_id=0, attempt_id="active", invocation_id="invocation",
    )
    source = prepare_tree_source(root)
    assert source.attempt_paths == ()
    assert source.source_metadata["completed_prefix_end"] is None
    assert source.source_metadata["missing_rollout_ids"] == [0, 1]
    assert list(iter_tree_attempts(source)) == []
    bundle, _ = build_bundle([("active", root)])
    run = bundle["runs"][0]
    assert run["coverage"] == {"start": None, "end": None, "count": 0}
    for name in ("raw_score_aggregation", "archive_membership", "state_identity", "history", "subject_origin_foreign_keys"):
        assert run["capabilities"][name] == {"status": "unavailable", "reasons": ["no selected completed attempts"]}


def test_selected_registry_manifest_must_match_bound_hash(tmp_path):
    root = tmp_path / "execution_evidence_v2"
    _, leaf = _write_attempt(root, replace(_run(), total_rollouts=1), rollout_id=0,
                             attempt_id="a0", status=EvidenceStatus.COMPLETE)
    manifest = leaf / "manifest.json"
    manifest.write_bytes(manifest.read_bytes() + b"\n")
    with pytest.raises(TreeSourceError, match="manifest_sha256"):
        prepare_tree_source(root)


def test_registry_task_identity_must_match_selected_leaf(tmp_path):
    root = tmp_path / "execution_evidence_v2"
    _write_attempt(root, replace(_run(), total_rollouts=1), rollout_id=0,
                   attempt_id="a0", status=EvidenceStatus.COMPLETE)
    registry_path = root / "run_registry.json"
    registry = json.loads(registry_path.read_text())
    registry["task_id"] = "another-task"
    registry_path.write_text(json.dumps(registry))
    with pytest.raises(TreeSourceError, match="task_id"):
        prepare_tree_source(root)


def test_unregistered_root_uses_unique_prefix_and_ignores_abandoned_subtree(tmp_path):
    root = tmp_path / "execution_evidence_v2"
    run = replace(_run(), total_rollouts=3)
    first = _bare_leaf(root, run)
    _bare_leaf(root, run, index=2, attempt_id="a2")
    _bare_leaf(root / "abandoned", replace(run, run_id="abandoned-run"))
    source = prepare_tree_source(root)
    assert source.attempt_paths == (first,)
    assert source.source_metadata["source_kind"] == "unregistered_v2_root"
    assert source.source_metadata["missing_rollout_ids"] == [1]
    assert source.source_metadata["registry_sha256"] is None
    assert source.source_metadata["ignored_entries"] == [{"path": "abandoned", "reason": "not_a_v2_attempt_leaf"}]
    _bare_leaf(root, run, index=1, attempt_id="a1")
    with pytest.raises(TreeSourceChanged):
        assert_source_unchanged(source)
    assert prepare_tree_source(root).scope == "complete_run"


@pytest.mark.parametrize("failure", ["duplicate", "mixed_run", "mixed_contract"])
def test_unregistered_root_rejects_ambiguous_or_mixed_attempts(tmp_path, failure):
    root = tmp_path / "execution_evidence_v2"
    run = replace(_run(), total_rollouts=2)
    _bare_leaf(root, run)
    second = (replace(run, run_id="other") if failure == "mixed_run" else
              replace(run, configuration={"sampling_count": 2}) if failure == "mixed_contract" else run)
    _bare_leaf(root, second, index=0 if failure == "duplicate" else 1, attempt_id="other")
    with pytest.raises(TreeSourceError, match="duplicate|one logical run"):
        prepare_tree_source(root)


def test_explicit_leaf_is_local_and_failed_leaf_is_only_metadata(tmp_path):
    run = replace(_run(), total_rollouts=8)
    leaf = _bare_leaf(tmp_path, run, index=5)
    source = prepare_tree_source(leaf)
    assert source.scope == "single_attempt"
    assert source.source_metadata["selected_rollout_ids"] == [5]
    assert source.total_rollouts == 8
    with pytest.raises(TreeSourceError, match="single attempt"):
        prepare_tree_source(leaf, require_complete_run=True)
    with pytest.raises(TreeSourceError, match="beyond"):
        prepare_tree_source(leaf, through_rollout=4)
    failed = _bare_leaf(tmp_path, run, index=6, attempt_id="failed", status=EvidenceStatus.INCOMPLETE)
    failed_source = prepare_tree_source(failed)
    assert failed_source.status == "incomplete"
    assert failed_source.attempt_paths == ()
    assert list(iter_tree_attempts(failed_source)) == []


def test_in_progress_leaf_is_not_opened_as_a_table_contract(tmp_path):
    leaf = tmp_path / "active"
    writer = ExecutionEvidenceWriter(leaf, replace(_run(), total_rollouts=1))
    source = prepare_tree_source(leaf)
    assert source.status == "in_progress" and source.attempt_paths == ()
    assert list(iter_tree_attempts(source)) == []
    writer.mark_incomplete("fixture_end")
    with pytest.raises(TreeSourceChanged):
        assert_source_unchanged(source)


@pytest.mark.parametrize("kind", ["root", "ancestor", "leaf"])
def test_source_never_follows_symlinks(tmp_path, kind):
    root = tmp_path / "actual" / "execution_evidence_v2"
    leaf = _bare_leaf(root, replace(_run(), total_rollouts=1))
    if kind == "root":
        source = tmp_path / "execution_evidence_v2"
        source.symlink_to(root, target_is_directory=True)
    elif kind == "ancestor":
        link = tmp_path / "alias"
        link.symlink_to(root.parent, target_is_directory=True)
        source = link / "execution_evidence_v2"
    else:
        (root / "rollout_0000001_attempt_link").symlink_to(leaf, target_is_directory=True)
        source = root
    with pytest.raises(TreeSourceError, match="symlink"):
        prepare_tree_source(source)


def test_legacy_manifest_is_not_implicitly_adapted(tmp_path):
    (tmp_path / "manifest.json").write_text(json.dumps({"schema_version": "batch_audit_v1.21"}))
    with pytest.raises(TreeSourceError, match="requires execution_evidence_v2"):
        prepare_tree_source(tmp_path)


@pytest.mark.parametrize("through", [-1, True, 1.5, 2])
def test_rollout_limit_is_bounded_by_recorded_horizon(tmp_path, through):
    leaf = _bare_leaf(tmp_path, replace(_run(), total_rollouts=2))
    with pytest.raises(TreeSourceError, match="through_rollout"):
        prepare_tree_source(leaf, through_rollout=through)


def test_iteration_calls_actual_public_canonical_adapter_lazily(tmp_path, monkeypatch):
    leaf = _canonical_dft_v2_fixture(tmp_path / "leaf")
    source = prepare_tree_source(leaf)
    calls = []
    original = source_module.load_observed_attempt

    def observed(path, **kwargs):
        calls.append(path)
        return original(path, **kwargs)

    monkeypatch.setattr(source_module, "load_observed_attempt", observed)
    iterator = iter_tree_attempts(source)
    assert calls == []
    attempt = next(iterator)
    assert calls == [leaf]
    assert attempt.source_kind == "execution_evidence_v2"
    assert len(attempt.children) == 4
    with pytest.raises(StopIteration):
        next(iterator)


def test_corrupt_selected_table_is_not_skipped(tmp_path):
    leaf = _canonical_dft_v2_fixture(tmp_path / "leaf")
    table = leaf / "child_attempts.jsonl.gz"
    table.write_bytes(table.read_bytes() + b"corrupt")
    source = prepare_tree_source(leaf)
    with pytest.raises(TreeSourceError, match="invalid selected V2"):
        list(iter_tree_attempts(source))


def test_selected_table_change_after_iteration_invalidates_source(tmp_path):
    leaf = _canonical_dft_v2_fixture(tmp_path / "leaf")
    source = prepare_tree_source(leaf)
    assert len(list(iter_tree_attempts(source))) == 1
    table = leaf / "child_attempts.jsonl.gz"
    table.write_bytes(table.read_bytes() + b"changed")
    with pytest.raises(TreeSourceChanged):
        assert_source_unchanged(source)
