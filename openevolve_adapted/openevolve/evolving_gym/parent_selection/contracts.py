from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Tuple


# A terminal infrastructure failure is not an observed reward.  Canonical DFT
# retains other completed observations from its bundle at the original r_target.
DFT_HISTORY_OBSERVATION_POLICY = "retain_completed_observations_v1"


@dataclass(frozen=True)
class CandidateSnapshot:
    """Immutable selector input detached from runtime-owned state objects."""

    state_id: str
    archive_index: int
    state_value: Optional[float]
    ranking_depth: int
    lineage_path_ids_root_to_self: Tuple[str, ...]


@dataclass(frozen=True)
class BundleEvidence:
    """One finalized historical parent bundle."""

    parent_state_id: str
    rollout_id: int
    expected_rollouts_per_parent: int
    finite_child_rewards: Tuple[float, ...]
    infra_excluded: bool = False


@dataclass(frozen=True)
class DFTSelectionRequest:
    candidates: Tuple[CandidateSnapshot, ...]
    history: Tuple[BundleEvidence, ...]
    current_rollout_id: int
    r_target: int
    k: int
    frontier_prior_c: float
    allocation_type: str
    lc_lambda: Optional[float]
    initial_state_ids: Tuple[str, ...]
    lineage_weighting: str = "inverse_depth"


@dataclass(frozen=True)
class ScoredCandidate:
    state_id: str
    archive_index: int
    ranking_depth: int
    value_is_finite: bool
    finite_value: Optional[float]
    value_sort_key: float
    parent_prior: float
    parent_prior_source: str
    parent_prior_fallback_used: bool
    q_dft: float
    quality_branch: str
    frontier_prior_reason: Optional[str]
    exact_evidence_count: int
    exact_tail_mean: Optional[float]
    source_rank: int
    pool_rank: Optional[int]
    in_candidate_pool: bool
    selected_slot: Optional[int]
    q_tie_group_size: int
    allocation_feature_path: Tuple[str, ...]
    allocation_phi: Tuple[Tuple[str, float], ...]
    selected_marginal: Optional[float]
    selected_allocation_score: Optional[float]
    selected_slot_rank: Optional[int]


@dataclass(frozen=True)
class AllocationTraceRow:
    slot: int
    state_id: str
    marginal: float
    allocation_score: float
    slot_rank: int
    selected: bool
    covered_best_before: Tuple[Tuple[str, float], ...]
    covered_best_after: Tuple[Tuple[str, float], ...]


@dataclass(frozen=True)
class SelectionDiagnostics:
    formula_id: str
    history_cutoff_policy: str
    exact_match_key: str
    candidate_source_count: int
    candidate_pool_count: int
    requested_parent_count: int
    selected_parent_count: int
    history_bundle_count: int
    reference_child_reward_count: int
    reference_ready: bool
    r_target_mismatch_bundle_count: int
    infra_excluded_bundle_count: int
    negative_no_finite_bundle_count: int
    utility_underflow_count: int
    warning_codes: Tuple[str, ...]
    allocation_type: str
    candidate_pool_policy: str


@dataclass(frozen=True)
class DFTSelectionResult:
    ranked_candidates: Tuple[ScoredCandidate, ...]
    selected_state_ids: Tuple[str, ...]
    diagnostics: SelectionDiagnostics
    allocation_trace_rows: Tuple[AllocationTraceRow, ...]
