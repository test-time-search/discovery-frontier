import math
import sys
from pathlib import Path

import pytest


ROOT = Path(__file__).resolve().parents[1]
OPENEVOLVE_ROOT = ROOT / "openevolve_adapted"
if str(OPENEVOLVE_ROOT) not in sys.path:
    sys.path.insert(0, str(OPENEVOLVE_ROOT))

from openevolve.evolving_gym.parent_selection import (
    BundleEvidence,
    CandidateSnapshot,
    DFTSelectionRequest,
    select_dft_parents,
)
from openevolve.evolving_gym.tt_sampler import (
    TTSamplerConfig,
    TTStateSampler,
)
from openevolve.evolving_gym.tt_state import TTState


def _candidate(state_id: str, index: int, value: float | None, depth: int = 0) -> CandidateSnapshot:
    initial_id = state_id if depth == 0 else f"initial_{state_id}"
    path = (
        (state_id,)
        if depth == 0
        else (
            initial_id,
            *(f"{state_id}_ancestor_{offset}" for offset in range(1, depth)),
            state_id,
        )
    )
    return CandidateSnapshot(
        state_id=state_id,
        archive_index=index,
        state_value=value,
        ranking_depth=depth,
        lineage_path_ids_root_to_self=tuple(path),
    )


def _request(
    *,
    candidates,
    history=(),
    rollout=1,
    r=2,
    k=1,
    c=0.5,
    allocation_type="ranked_topk",
    lc_lambda=None,
    initial_state_ids=None,
):
    candidate_tuple = tuple(candidates)
    return DFTSelectionRequest(
        candidates=candidate_tuple,
        history=tuple(history),
        current_rollout_id=rollout,
        r_target=r,
        k=k,
        frontier_prior_c=c,

        allocation_type=allocation_type,
        lc_lambda=lc_lambda,
        initial_state_ids=(
            tuple(initial_state_ids)
            if initial_state_ids is not None
            else tuple(
                dict.fromkeys(
                    candidate.lineage_path_ids_root_to_self[0]
                    for candidate in candidate_tuple
                )
            )
        ),
    )


def _state(state_id: str, value: float, parent: str | None = None) -> TTState:
    return TTState(
        id=state_id,
        program_id=f"p_{state_id}",
        parent_state_id=parent,
        timestep=0,
        value=value,
        raw_score=-value,
        code=f"code_{state_id}",
        construction=[state_id],
        metadata={"state_id": state_id},
    )


def _audit_context(rollout_id: int, *, r: int = 2, k: int = 1):
    return {
        "run_id": "run",
        "rollout_id": rollout_id,
        "audit_attempt_uuid": f"attempt-{rollout_id}",
        "selection_batch_id": f"{rollout_id}:attempt-{rollout_id}:0",
        "requested_parent_batch_size": k,
        "expected_rollouts_per_parent": r,
    }


def test_frontier_prior_uses_finite_midrank_and_nonfinite_floor():
    result = select_dft_parents(
        _request(
            candidates=[
                _candidate("top", 0, 3.0),
                _candidate("tie_a", 1, 2.0),
                _candidate("tie_b", 2, 2.0),
                _candidate("low", 3, 1.0),
                _candidate("nan", 4, math.nan),
            ],
            k=5,
        )
    )
    rows = {row.state_id: row for row in result.ranked_candidates}
    assert rows["top"].parent_prior == pytest.approx(1.0)
    assert rows["tie_a"].parent_prior == rows["tie_b"].parent_prior == pytest.approx(0.625)
    assert rows["low"].parent_prior == pytest.approx(0.25)
    assert rows["nan"].parent_prior == 0.0
    assert rows["nan"].parent_prior_source == "nonfinite_floor"
    assert rows["nan"].parent_prior_fallback_used is True
    assert all(row.quality_branch == "frontier_prior" for row in rows.values())
    assert all(row.frontier_prior_reason == "reference_unavailable" for row in rows.values())


def test_reference_ready_exact_history_overrides_frontier_prior_and_matches_state_id_only():
    history = [
        BundleEvidence("exact", 0, 2, (0.1, 0.8)),
        BundleEvidence("other", 0, 2, (0.2, 0.4)),
    ]
    result = select_dft_parents(
        _request(
            candidates=[_candidate("exact", 0, 0.1), _candidate("other", 1, 0.9)],
            history=history,
            rollout=1,
            r=2,
            k=2,
        )
    )
    rows = {row.state_id: row for row in result.ranked_candidates}
    assert rows["exact"].quality_branch == "observed_reuse"
    assert rows["exact"].exact_evidence_count == 1
    assert rows["exact"].q_dft == rows["exact"].exact_tail_mean
    assert rows["other"].quality_branch == "observed_reuse"
    assert rows["exact"].q_dft != pytest.approx(0.5 * rows["exact"].parent_prior)


def test_strict_history_cutoff_and_bundle_exclusions():
    history = [
        BundleEvidence("s0", 0, 2, (0.1, 0.2)),
        BundleEvidence("s0", 1, 2, (0.9, 1.0)),
        BundleEvidence("s0", 0, 3, (0.3,)),
        BundleEvidence("s0", 0, 2, (0.4,), infra_excluded=True),
        BundleEvidence("s0", 0, 2, ()),
    ]
    result = select_dft_parents(
        _request(candidates=[_candidate("s0", 0, 1.0)], history=history, rollout=1, r=2)
    )
    row = result.ranked_candidates[0]
    assert row.exact_evidence_count == 2
    assert result.diagnostics.history_bundle_count == 2
    assert result.diagnostics.reference_child_reward_count == 2
    assert result.diagnostics.r_target_mismatch_bundle_count == 1
    assert result.diagnostics.infra_excluded_bundle_count == 1
    assert result.diagnostics.negative_no_finite_bundle_count == 1


def test_ranked_topk_uses_depth_then_archive_index_for_ties():
    candidates = [
        _candidate("shallow", 0, 1.0, depth=1),
        _candidate("deep_late", 2, 1.0, depth=3),
        _candidate("deep_early", 1, 1.0, depth=3),
    ]
    result = select_dft_parents(
        _request(candidates=candidates, k=2)
    )
    assert result.selected_state_ids == ("deep_early", "deep_late")
    assert result.diagnostics.candidate_pool_count == 3
    assert [row.q_tie_group_size for row in result.ranked_candidates] == [3, 3, 3]


def test_max_requires_complete_problem_root_lineage():
    candidates = [
        CandidateSnapshot(
            "malformed_best",
            0,
            3.0,
            1,
            ("dropped_parent", "malformed_best"),
        ),
        CandidateSnapshot(
            "valid_second",
            1,
            2.0,
            2,
            ("initial_a", "parent_a", "valid_second"),
        ),
        CandidateSnapshot(
            "valid_low",
            2,
            1.0,
            2,
            ("initial_b", "parent_b", "valid_low"),
        ),
    ]
    ranked = select_dft_parents(
        _request(
            candidates=candidates,
            k=2,
            initial_state_ids=("initial_a", "initial_b"),
        )
    )

    assert ranked.selected_state_ids == ("malformed_best", "valid_second")
    assert all(row.allocation_feature_path == () for row in ranked.ranked_candidates)
    assert all(row.allocation_phi == () for row in ranked.ranked_candidates)
    selected_trace = [row for row in ranked.allocation_trace_rows if row.selected]
    assert all(row.covered_best_before == () and row.covered_best_after == () for row in selected_trace)

    with pytest.raises(ValueError, match="does not start at an initial state"):
        select_dft_parents(
            _request(
                candidates=candidates,
                k=2,
                allocation_type="max",
                lc_lambda=0.5,
                initial_state_ids=("initial_a", "initial_b"),
            )
        )


def test_canonical_sampler_requires_explicit_allocation_and_max_policy(tmp_path):
    with pytest.raises(ValueError, match="requires allocation_type"):
        TTStateSampler(
            TTSamplerConfig(
                file_path=str(tmp_path / "missing_allocation.json"),
                parent_selector="dft",
                dft_r_target=2,
            )
        )
    with pytest.raises(ValueError, match="requires --tt-allocation-lambda-policy-json"):
        TTStateSampler(
            TTSamplerConfig(
                file_path=str(tmp_path / "missing_lambda.json"),
                parent_selector="dft",
                allocation_type="max",
                dft_r_target=2,
            )
        )


@pytest.mark.parametrize("parent_selector", [None, "dft", "puct_no_lineage", "lc_puct"])
def test_sampler_rejects_retired_noisy_or_allocation(tmp_path, parent_selector):
    with pytest.raises(ValueError, match="unsupported canonical DFT allocation type"):
        TTStateSampler(
            TTSamplerConfig(
                file_path=str(tmp_path / "retired.json"),
                parent_selector=parent_selector,
                allocation_type="noisy_or",
                allocation_lambda_policy={"type": "constant", "value": 0.5},
                total_rollouts=2,
                dft_r_target=2,
            )
        )
    assert not (tmp_path / "retired.json").exists()


def test_selector_rejects_retired_noisy_or_allocation():
    with pytest.raises(ValueError, match="unsupported canonical DFT allocation type"):
        select_dft_parents(
            _request(
                candidates=[_candidate("root", 0, 1.0)],
                allocation_type="noisy_or",
                lc_lambda=0.5,
            )
        )


def test_full_source_larger_than_eight_k_preserves_topk():
    candidates = [
        _candidate(f"s{index:02d}", index, 1.0, depth=index % 4)
        for index in range(66)
    ]
    result = select_dft_parents(
        _request(candidates=candidates, rollout=0, r=64, k=8)
    )
    assert result.diagnostics.reference_ready is False
    assert result.diagnostics.candidate_source_count == 66
    assert result.diagnostics.candidate_pool_count == 66
    assert result.diagnostics.selected_parent_count == 8
    assert result.selected_state_ids == tuple(f"s{index:02d}" for index in range(3, 32, 4))
    assert all(row.quality_branch == "frontier_prior" for row in result.ranked_candidates)
    assert all(row.q_tie_group_size == 66 for row in result.ranked_candidates)


def test_underflow_is_counted_without_aborting_selection():
    history = [
        BundleEvidence("cold", 0, 2000, (0.0,)),
        BundleEvidence("hot", 0, 2000, tuple(float(value) for value in range(1, 2001))),
    ]
    result = select_dft_parents(
        _request(
            candidates=[_candidate("cold", 0, 1.0)],
            history=history,
            rollout=1,
            r=2000,
        )
    )
    assert result.ranked_candidates[0].q_dft == 0.0
    assert result.diagnostics.utility_underflow_count == 1
    assert result.diagnostics.warning_codes == ("utility_underflow",)


def test_sampler_canonical_dispatch_bypasses_puct_and_k1_shortcut(tmp_path, monkeypatch):
    sampler = TTStateSampler(
        TTSamplerConfig(
            file_path=str(tmp_path / "sampler.json"),
            parent_selector="dft",
            allocation_type="ranked_topk",
            dft_r_target=2,
            dft_frontier_prior_c=0.5,

        )
    )
    sampler.add_initial_states([_state("low", 1.0), _state("high", 2.0)], save=False)

    def fail_puct(*_args, **_kwargs):
        raise AssertionError("PUCT scoring must not run for canonical DFT")

    monkeypatch.setattr(sampler, "_score_candidate_details_locked", fail_puct)
    picked, snapshot = sampler.sample_batch_with_context(
        1,
        lineage_blocking=True,
        parent_selector="dft",
        execution_context=_audit_context(0),
    )
    assert [state.id for state in picked] == ["high"]
    metadata = snapshot["strategy_attestation"]
    assert metadata["formula_id"] == "dft_two_branch_exact_mean_v1"
    assert metadata["allocation_type"] == "ranked_topk"
    assert {row["quality_branch"] for row in snapshot["candidate_snapshots"]} == {"frontier_prior"}
    selected = snapshot["parent_selections"][0]
    candidate = next(row for row in snapshot["candidate_snapshots"] if row["state_id"] == selected["state_id"])
    assert candidate["ranking_depth"] == 0
    assert candidate["archive_index"] == 1
    assert candidate["prior_source"] == "finite_value_midrank"
    assert candidate["prior_fallback_used"] is False


def test_sampler_canonical_requires_execution_context_and_stable_profile(tmp_path):
    sampler = TTStateSampler(
        TTSamplerConfig(
            file_path=str(tmp_path / "sampler.json"),
            parent_selector="dft",
            allocation_type="ranked_topk",
            dft_r_target=2,
        )
    )
    sampler.add_initial_states([_state("s0", 1.0)], save=False)
    with pytest.raises(RuntimeError, match="requires rollout execution context"):
        sampler.sample_batch(1, lineage_blocking=False, parent_selector="dft")
    sampler.sample_batch_with_context(
        1,
        lineage_blocking=False,
        parent_selector="dft",
        execution_context=_audit_context(0, r=2),
    )
    with pytest.raises(RuntimeError, match="sampling count must equal"):
        sampler.sample_batch_with_context(
            1,
            lineage_blocking=False,
            parent_selector="dft",
            execution_context=_audit_context(1, r=3),
        )
    sampler.cfg.dft_frontier_prior_c = 0.75
    with pytest.raises(RuntimeError, match="changed within one sampler run"):
        sampler.sample_batch_with_context(
            1,
            lineage_blocking=False,
            parent_selector="dft",
            execution_context=_audit_context(1, r=2),
        )


def test_sampler_canonical_requires_explicit_method_r_target(tmp_path):
    with pytest.raises(ValueError, match="requires --tt-dft-r-target"):
        TTStateSampler(
            TTSamplerConfig(
                file_path=str(tmp_path / "sampler.json"),
                parent_selector="dft",
                allocation_type="ranked_topk",
            )
        )


def test_sampler_canonical_exact_history_and_depth_contract(tmp_path):
    sampler = TTStateSampler(
        TTSamplerConfig(
            file_path=str(tmp_path / "sampler.json"),
            parent_selector="dft",
            allocation_type="ranked_topk",
            dft_r_target=2,
        )
    )
    sampler.add_initial_states([_state("a", 1.0), _state("b", 2.0)], save=False)
    sampler._ftba_bundle_records.extend(
        [
            {
                "parent_state_id": "a",
                "rollout_id": 0,
                "expected_rollouts_per_parent": 2,
                "finite_child_rewards": [0.1, 0.9],
                "infra_excluded": False,
            },
            {
                "parent_state_id": "other",
                "rollout_id": 0,
                "expected_rollouts_per_parent": 2,
                "finite_child_rewards": [0.2, 0.3],
                "infra_excluded": False,
            },
        ]
    )
    _picked, snapshot = sampler.sample_batch_with_context(
        2,
        lineage_blocking=False,
        parent_selector="dft",
        execution_context=_audit_context(1, k=2),
    )
    rows = {row["state_id"]: row for row in snapshot["candidate_snapshots"]}
    assert rows["a"]["quality_branch"] == "observed_reuse"
    assert rows["a"]["exact_evidence_count"] == 1
    assert rows["b"]["quality_branch"] == "frontier_prior"
    for row in rows.values():
        assert row["ranking_depth"] == 0


def test_sampler_canonical_ranking_uses_historical_not_retained_depth(tmp_path):
    sampler = TTStateSampler(
        TTSamplerConfig(
            file_path=str(tmp_path / "sampler.json"),
            parent_selector="dft",
            allocation_type="ranked_topk",
            dft_r_target=2,
        )
    )
    state = _state("child", 1.0, parent="dropped_parent")
    state.historical_lineage_path_ids_root_to_self = ["root", "dropped_parent", "child"]
    state.lineage_path_source = "historical_snapshot"
    root = _state("root", 0.0)
    sampler.add_initial_states([root], save=False)
    sampler._states.append(state)

    _picked, snapshot = sampler.sample_batch_with_context(
        1,
        lineage_blocking=False,
        parent_selector="dft",
        execution_context=_audit_context(0),
    )
    row = snapshot["candidate_snapshots"][0]
    assert row["state_id"] == "child"
    assert row["ranking_depth"] == 2
    assert "dropped_parent" not in {state.id for state in sampler._states}
    assert snapshot["parent_selections"][0]["state_id"] == "child"


def test_canonical_fixed_profile_rollout_zero_smoke(tmp_path):
    sampler = TTStateSampler(
        TTSamplerConfig(
            file_path=str(tmp_path / "sampler.json"),
            parent_selector="dft",
            allocation_type="ranked_topk",
            dft_r_target=64,
            dft_frontier_prior_c=0.5,

        )
    )
    sampler.add_initial_states(
        [_state(f"s{index}", float(index)) for index in range(8)],
        save=False,
    )
    picked, snapshot = sampler.sample_batch_with_context(
        8,
        lineage_blocking=False,
        parent_selector="dft",
        execution_context=_audit_context(0, r=64, k=8),
    )
    metadata = snapshot["strategy_attestation"]
    assert len(picked) == 8
    assert metadata["resolved_r_target"] == 64
    assert metadata["resolved_k"] == 8
    assert metadata["frontier_prior_c"] == 0.5
    assert len(snapshot["candidate_snapshots"]) == 8
    assert all(row["pool_rank"] is not None for row in snapshot["candidate_snapshots"])
    assert len(snapshot["parent_selections"]) == 8
    assert metadata["reference_ready"] is False
    assert {row["quality_branch"] for row in snapshot["candidate_snapshots"]} == {
        "frontier_prior"
    }


def test_sampler_canonical_nonfinite_value_records_diagnostic_and_prior_floor(tmp_path):
    sampler = TTStateSampler(
        TTSamplerConfig(
            file_path=str(tmp_path / "sampler.json"),
            parent_selector="dft",
            allocation_type="ranked_topk",
            dft_r_target=2,
        )
    )
    sampler.add_initial_states([_state("finite", 1.0), _state("nan", math.nan)], save=False)
    _picked, snapshot = sampler.sample_batch_with_context(
        1,
        lineage_blocking=False,
        parent_selector="dft",
        execution_context=_audit_context(0),
    )
    metadata = snapshot["strategy_attestation"]
    assert metadata["nonfinite_candidate_count"] == 1
    row = next(row for row in snapshot["candidate_snapshots"] if row["state_id"] == "nan")
    assert row["value_is_finite"] is False
    assert row["prior_score"] == 0.0
    assert row["prior_fallback_used"] is True


def test_sampler_canonical_underflow_records_warning_and_zero_quality(tmp_path):
    sampler = TTStateSampler(
        TTSamplerConfig(
            file_path=str(tmp_path / "sampler.json"),
            parent_selector="dft",
            allocation_type="ranked_topk",
            dft_r_target=2000,
        )
    )
    sampler.add_initial_states([_state("cold", 1.0)], save=False)
    sampler._ftba_bundle_records.extend(
        [
            {
                "parent_state_id": "cold",
                "rollout_id": 0,
                "expected_rollouts_per_parent": 2000,
                "finite_child_rewards": [0.0],
                "infra_excluded": False,
            },
            {
                "parent_state_id": "hot",
                "rollout_id": 0,
                "expected_rollouts_per_parent": 2000,
                "finite_child_rewards": [float(value) for value in range(1, 2001)],
                "infra_excluded": False,
            },
        ]
    )
    _picked, snapshot = sampler.sample_batch_with_context(
        1,
        lineage_blocking=False,
        parent_selector="dft",
        execution_context=_audit_context(1, r=2000),
    )
    metadata = snapshot["strategy_attestation"]
    assert metadata["utility_underflow_count"] == 1
    assert metadata["warning_codes"] == ["utility_underflow"]
    assert snapshot["candidate_snapshots"][0]["quality_score"] == 0.0


@pytest.mark.parametrize(
    "kwargs",
    [
        {"r": 0},
        {"k": 0},
        {"c": 0.0},
        {"c": 1.1},
        {"c": math.nan},
    ],
)
def test_invalid_configuration_is_rejected(kwargs):
    with pytest.raises(ValueError):
        select_dft_parents(_request(candidates=[_candidate("s0", 0, 1.0)], **kwargs))
