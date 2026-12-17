from __future__ import annotations

import math
import sys
from pathlib import Path

import pytest


ROOT = Path(__file__).resolve().parents[1]
OPENEVOLVE_ROOT = ROOT / "openevolve_adapted"
if str(OPENEVOLVE_ROOT) not in sys.path:
    sys.path.insert(0, str(OPENEVOLVE_ROOT))

from openevolve.evolving_gym.parent_selection import (  # noqa: E402
    PROBLEM_ROOT_ID,
    PROBLEM_ROOT_TOPOLOGY_POLICY,
    CandidateSnapshot,
    DFTSelectionRequest,
    select_dft_parents,
)
from openevolve.evolving_gym.parent_selection.allocation import (  # noqa: E402
    AllocationCandidate,
    allocate_top_k,
)
from openevolve.evolving_gym.parent_selection.quality.dft import (  # noqa: E402
    QualityCandidate,
)
from openevolve.evolving_gym.tt_sampler import (  # noqa: E402
    TTSamplerConfig,
    TTStateSampler,
)
from openevolve.evolving_gym.tt_state import TTState  # noqa: E402


def _allocation_candidate(
    state_id: str,
    archive_index: int,
    q_dft: float,
    phi: tuple[tuple[str, float], ...],
) -> AllocationCandidate:
    snapshot = CandidateSnapshot(
        state_id=state_id,
        archive_index=archive_index,
        state_value=q_dft,
        ranking_depth=1,
        lineage_path_ids_root_to_self=("initial", state_id),
    )
    quality = QualityCandidate(
        candidate=snapshot,
        value_is_finite=True,
        finite_value=q_dft,
        value_sort_key=q_dft,
        parent_prior=q_dft,
        parent_prior_source="test",
        parent_prior_fallback_used=False,
        q_dft=q_dft,
        quality_branch="test",
        frontier_prior_reason=None,
        exact_evidence_count=0,
        exact_tail_mean=None,
    )
    return AllocationCandidate(
        quality=quality,
        feature_path=tuple(feature_id for feature_id, _weight in phi),
        phi=phi,
    )


def _request(
    candidates: tuple[CandidateSnapshot, ...],
    *,
    allocation_type: str,
    lc_lambda: float | None,
    k: int,
) -> DFTSelectionRequest:
    return DFTSelectionRequest(
        candidates=candidates,
        history=(),
        current_rollout_id=0,
        r_target=2,
        k=k,
        frontier_prior_c=0.5,

        allocation_type=allocation_type,
        lc_lambda=lc_lambda,
        initial_state_ids=("initial_a", "initial_b"),
    )


def _state(state_id: str, value: float) -> TTState:
    return TTState(
        id=state_id,
        program_id=f"program-{state_id}",
        parent_state_id=None,
        timestep=0,
        value=value,
        raw_score=-value,
        code=f"code-{state_id}",
        construction=[state_id],
        metadata={"state_id": state_id},
    )


def test_max_partial_overlap_formula_and_winner_only_covered_best_trace() -> None:
    candidates = (
        _allocation_candidate("a", 0, 0.9, (("root", 0.4), ("branch-a", 0.6))),
        _allocation_candidate("b", 1, 0.8, (("root", 0.4), ("branch-a", 0.6))),
        _allocation_candidate("c", 2, 0.7, (("root", 0.4), ("branch-c", 0.6))),
    )

    selected, trace = allocate_top_k(
        candidates,
        k=2,
        allocation_type="max",
        lc_lambda=1.0,
    )

    assert selected == ("a", "c")
    assert len(trace) == 3 + 2
    slot_zero = {row.state_id: row for row in trace if row.slot == 0}
    assert slot_zero["a"].marginal == 0.9
    assert slot_zero["a"].allocation_score == 0.9
    assert dict(slot_zero["a"].covered_best_before) == {
        "root": 0.0,
        "branch-a": 0.0,
    }
    assert dict(slot_zero["a"].covered_best_after) == pytest.approx(
        {"root": 0.36, "branch-a": 0.54}
    )

    slot_one = {row.state_id: row for row in trace if row.slot == 1}
    assert slot_one["b"].marginal == pytest.approx(0.0)
    assert slot_one["c"].marginal == pytest.approx(0.42)
    assert dict(slot_one["c"].covered_best_before) == pytest.approx(
        {"root": 0.36, "branch-c": 0.0}
    )
    assert dict(slot_one["c"].covered_best_after) == pytest.approx(
        {"root": 0.36, "branch-c": 0.42}
    )
    assert all(
        row.covered_best_before == () and row.covered_best_after == ()
        for row in trace
        if not row.selected
    )


def test_max_slot_zero_is_exact_dft_quality_despite_inexact_phi_mass() -> None:
    higher_q = 0.9
    lower_q = math.nextafter(higher_q, 0.0)
    candidates = (
        _allocation_candidate("higher", 0, higher_q, (("a", 0.9999999999999998),)),
        _allocation_candidate("lower", 1, lower_q, (("b", 1.0),)),
    )

    selected, trace = allocate_top_k(
        candidates,
        k=1,
        allocation_type="max",
        lc_lambda=1.0,
    )

    assert selected == ("higher",)
    by_id = {row.state_id: row for row in trace}
    assert by_id["higher"].marginal == higher_q
    assert by_id["higher"].allocation_score == higher_q
    assert by_id["lower"].marginal == lower_q
    assert by_id["lower"].allocation_score == lower_q


def test_max_lambda_zero_matches_ranked_topk_for_all_slots() -> None:
    candidates = (
        _allocation_candidate("a", 0, 0.9, (("shared", 1.0),)),
        _allocation_candidate("b", 1, 0.8, (("shared", 1.0),)),
        _allocation_candidate("c", 2, 0.7, (("other", 1.0),)),
    )

    ranked, ranked_trace = allocate_top_k(
        candidates,
        k=3,
        allocation_type="ranked_topk",
        lc_lambda=None,
    )
    selected, max_trace = allocate_top_k(
        candidates,
        k=3,
        allocation_type="max",
        lc_lambda=0.0,
    )

    assert selected == ranked
    assert [row.state_id for row in max_trace if row.selected] == [
        row.state_id for row in ranked_trace if row.selected
    ]
    assert all(
        row.covered_best_before == () and row.covered_best_after == ()
        for row in ranked_trace
    )


def test_max_reuses_canonical_shared_root_features_and_fails_closed() -> None:
    candidates = (
        CandidateSnapshot("a", 0, 3.0, 2, ("initial_a", "parent-a", "a")),
        CandidateSnapshot("b", 1, 2.0, 2, ("initial_b", "parent-b", "b")),
    )
    result = select_dft_parents(
        _request(candidates, allocation_type="max", lc_lambda=1.0, k=1)
    )
    first = result.ranked_candidates[0]
    assert first.allocation_feature_path == (PROBLEM_ROOT_ID, "parent-a")
    assert dict(first.allocation_phi) == pytest.approx(
        {PROBLEM_ROOT_ID: 0.4, "parent-a": 0.6}
    )

    with pytest.raises(ValueError, match="unsupported canonical DFT allocation type"):
        select_dft_parents(
            _request(candidates, allocation_type="continuous_lineage_max", lc_lambda=1.0, k=1)
        )

    malformed = (
        CandidateSnapshot("bad", 0, 3.0, 1, ("not-initial", "bad")),
        candidates[1],
    )
    with pytest.raises(ValueError, match="does not start at an initial state"):
        select_dft_parents(
            _request(malformed, allocation_type="max", lc_lambda=1.0, k=1)
        )


def test_max_runtime_is_policy_only_and_emits_v2_snapshot(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="requires --tt-allocation-lambda-policy-json"):
        TTStateSampler(
            TTSamplerConfig(
                file_path=str(tmp_path / "missing-policy.json"),
                parent_selector="dft",
                allocation_type="max",
                dft_r_target=2,
            )
        )
    with pytest.raises(ValueError, match="rejects scalar --tt-lc-lambda"):
        TTStateSampler(
            TTSamplerConfig(
                file_path=str(tmp_path / "scalar.json"),
                parent_selector="dft",
                allocation_type="max",
                lc_lambda=0.5,
                dft_r_target=2,
            )
        )

    sampler = TTStateSampler(
        TTSamplerConfig(
            file_path=str(tmp_path / "max.json"),
            parent_selector="dft",
            allocation_type="max",
            allocation_lambda_policy={"type": "linear_progress", "start": 0.0, "end": 1.0},
            total_rollouts=2,
            dft_r_target=2,
        )
    )
    sampler.add_initial_states(
        [_state("initial-a", 2.0), _state("initial-b", 1.0)],
        save=False,
    )
    _picked, snapshot = sampler.sample_batch_with_context(
        1,
        lineage_blocking=False,
        execution_context={
            "run_id": "run",
            "rollout_id": 0,
            "audit_attempt_uuid": "attempt",
            "selection_batch_id": "0:attempt:0",
            "requested_parent_batch_size": 1,
            "expected_rollouts_per_parent": 2,
        },
        parent_selector="dft",
    )

    assert snapshot["snapshot_schema_version"] == "canonical_dft_execution_snapshot_v2"
    metadata = snapshot["strategy_attestation"]
    assert metadata["snapshot_schema_version"] == "canonical_dft_execution_snapshot_v2"
    assert metadata["allocation_type"] == "max"
    assert metadata["selector_schema_version"] == "max_selector_v1"
    assert metadata["selector_method_name"] == "Max"
    assert metadata["dft_selected_slot_policy"] == "max_greedy"
    assert metadata["effective_lambda"] == 0.0
    assert metadata["problem_root_id"] == PROBLEM_ROOT_ID
    assert metadata["topology_policy"] == PROBLEM_ROOT_TOPOLOGY_POLICY

    selected_steps = [row for row in snapshot["allocation_steps"] if row["selected"]]
    assert len(selected_steps) == 1
    assert "residual_before" not in selected_steps[0]
    assert "residual_after" not in selected_steps[0]
    assert selected_steps[0]["covered_best_before"]
    assert selected_steps[0]["covered_best_after"]
