from dataclasses import replace
from pathlib import Path
import os
import pytest

from test_tt_canonical_dft import _candidate, _request, _audit_context, select_dft_parents
from test_tt_execution_evidence_v2_runtime import (
    _make_gym,
    _begin,
    _record_children,
    _initial_state,
    SingleTaskEvolvingGym,
    TTState,
    ExecutionEvidenceReader,
    EvidenceContractError,
)
from tools.tt_launch import core

ROOT = Path(__file__).resolve().parents[1]


def test_hard_lineage_scans_full_quality_order_and_allows_siblings():
    # Sixty-five high-ranked ancestors cannot hide an independent branch.
    chain = [replace(_candidate(f"n{i}", i, 1000 - i, depth=i), lineage_path_ids_root_to_self=tuple(f"n{j}" for j in range(i + 1))) for i in range(65)]
    siblings = [replace(_candidate(s, 65 + i, 1.0, depth=1), lineage_path_ids_root_to_self=("other_root", s)) for i, s in enumerate(("left", "right"))]
    request = replace(_request(candidates=chain + siblings, k=3), allocation_type="ranked_greedy_hard_lineage")
    result = select_dft_parents(request)
    assert result.selected_state_ids == ("n0", "left", "right")
    assert result.diagnostics.candidate_pool_count == 67
    assert len(result.allocation_trace_rows) == 3
    assert all(row.selected and row.slot_rank == 1 for row in result.allocation_trace_rows)


def test_hard_lineage_uses_pruned_ancestors_and_allows_underfill():
    candidates = [replace(_candidate("a", 0, 3), lineage_path_ids_root_to_self=("r", "a")), replace(_candidate("c", 1, 2), lineage_path_ids_root_to_self=("r", "a", "pruned", "c"))]
    result = select_dft_parents(replace(_request(candidates=candidates, k=2), allocation_type="ranked_greedy_hard_lineage"))
    assert result.selected_state_ids == ("a",)
    assert result.diagnostics.selected_parent_count == 1


def test_formal_hard_method_changes_only_allocation(monkeypatch):
    monkeypatch.setattr(core, "repository_revision", lambda _: "a" * 40)
    args = dict(config=ROOT / "configs/erdos_min_overlap/qwen3_8b/erdos.yaml", purpose="full", run_label="repA", source_env={"USER": "tester", "PATH": os.environ["PATH"]})
    _, normal = core.build_launch_artifacts(method=ROOT / "configs/methods/dft.yaml", **args)
    _, hard = core.build_launch_artifacts(method=ROOT / "configs/methods/dft_hard_lineage.yaml", **args)
    assert normal["sampling"] == hard["sampling"]
    assert normal["method"]["quality"] == hard["method"]["quality"]
    assert hard["method"]["allocation"] == dict(normal["method"]["allocation"], type="ranked_greedy_hard_lineage")
    assert "candidate-pool" not in str(hard["train_argv"])


@pytest.mark.parametrize("independent_root", [False, True])
@pytest.mark.parametrize("allocation_type", ["ranked_topk", "ranked_greedy_hard_lineage"])
def test_ranked_runtime_checkpoint_and_typed_evidence(tmp_path, monkeypatch, independent_root, allocation_type):
    gym = _make_gym(tmp_path, label="ranked", allocation_type=allocation_type, evidence_enabled=True)
    gym.tt_total_rollouts = 1
    gym._active_tt_discover_family = lambda: "synthetic"
    sampler = gym._tt_sampler
    sampler.cfg.topk_children = 0
    sampler._states = []
    sampler._initial_states = []
    root = _initial_state("root", 1.0)
    sampler.add_initial_state(root, save=False)
    child = TTState(id="child", program_id="child_program", parent_state_id="root", timestep=1, value=4.0, raw_score=4.0, code="child", construction=["child"])
    sampler.update(child, "root", save=False)
    if independent_root:
        sampler.add_initial_state(_initial_state("other", 0.5), save=False)
    sampler.cfg.batch_size = len(sampler._initial_states)
    sampler.cfg.max_buffer_size = 20
    sampler._save()
    from openevolve.evolving_gym.tt_sampler import TTStateSampler

    restored = TTStateSampler(sampler.cfg)
    before, _ = restored.sample_batch_with_context(2, lineage_blocking=False, parent_selector="dft", execution_context=_audit_context(0, r=2, k=2))
    gym._tt_execution_evidence_v2_insertion_indices.update({"root": 0, "child": 1})
    if independent_root:
        gym._tt_execution_evidence_v2_insertion_indices["other"] = 2
    _begin(gym, tmp_path / "evidence", 0, "hard-attempt")
    selected = SingleTaskEvolvingGym._sample_tt_states(gym, 2, lineage_blocking=False)
    assert [s.id for s in selected] == [s.id for s in before]
    expected = (
        (["child", "other"] if independent_root else ["child"])
        if allocation_type == "ranked_greedy_hard_lineage"
        else ["child", "root"]
    )
    assert [s.id for s in selected] == expected
    artifact = gym._tt_execution_evidence_v2.artifact_root
    _record_children(gym, selected, rollout_id=0, children_per_parent=2)
    from types import SimpleNamespace

    children = sorted(gym._tt_execution_evidence_v2._child_attempt_ids)
    SingleTaskEvolvingGym.flush_tt_sampler_execution(gym, 0, defer_evidence_completion=True)
    samples = [SimpleNamespace(metadata={"tt_context": {"child_attempt_id": c}}, response="", response_length=0, reward={"reward": 0.0, "metrics": {}, "artifacts": {}}) for c in children]
    SingleTaskEvolvingGym.write_tt_execution_evidence_v2_rollout(gym, all_data=[samples], train_data=[samples])
    reader = ExecutionEvidenceReader(artifact)
    reader.verify()
    reader.validate_semantics()
    from tools.tt_canonical_selector.evidence import load_observed_attempt

    observed = load_observed_attempt(artifact)
    assert observed.canonical.actual.selected_state_ids == tuple(s.id for s in selected)
    from tools.tt_canonical_selector.derive import _online_profile, _online_attempt_rows

    profile = _online_profile(observed, total_rollouts=3)
    parity, rollout, slots, _ = _online_attempt_rows(
        attempt=observed, profile=profile, source_profile_id="hard",
        history=(), total_rollouts=3, raw_score_direction="maximize",
    )
    assert parity["status"] == "passed"
    assert rollout["geometry_selected_state_ids"] == [s.id for s in selected]
    assert [row["candidate_state_id"] for row in slots if row["selected_at_slot"]] == [s.id for s in selected]
    if independent_root:
        # Both selected candidates have only the shared problem-root feature.
        # The first (higher-quality) parent already attains its Max coverage.
        assert slots[1]["geometry_allocation_type"] == "max"
        assert slots[1]["geometry_marginal"] == pytest.approx(0.0)
        assert "geometry_novelty" not in slots[1]
    from tools.tt_canonical_selector.derive import main

    main([
        "online", "--run", f"hard={tmp_path / 'evidence'}",
        "--total-rollouts", "1", "--raw-score-direction", "maximize",
        "--raw-score-thresholds", "1",
        "--out-dir", str(tmp_path / "analysis"),
    ])
    rows = list(reader.iter_allocation_steps())
    assert len(rows) == len(selected)
    # Reject a recorded winner that conflicts with the full quality ordering.
    candidates = list(reader.iter_candidate_snapshots())
    other = next(c.candidate_snapshot_id for c in candidates if c.candidate_snapshot_id != rows[0].candidate_snapshot_id)
    monkeypatch.setattr(reader, "iter_allocation_steps", lambda: iter([replace(rows[0], candidate_snapshot_id=other)]))
    with pytest.raises(EvidenceContractError):
        reader.validate_semantics()
