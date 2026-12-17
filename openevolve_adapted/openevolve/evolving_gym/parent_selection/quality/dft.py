from __future__ import annotations

import math
from bisect import bisect_left, bisect_right
from dataclasses import dataclass
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

from ..contracts import BundleEvidence, CandidateSnapshot, DFTSelectionRequest

DFT_FORMULA_ID = "dft_two_branch_exact_mean_v1"
OBSERVED_REUSE = "observed_reuse"
FRONTIER_PRIOR = "frontier_prior"
REFERENCE_UNAVAILABLE = "reference_unavailable"
NO_EXACT_HISTORY = "no_exact_history"


@dataclass(frozen=True)
class QualityCandidate:
    candidate: CandidateSnapshot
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

    @property
    def quality_score(self) -> float:
        return self.q_dft


@dataclass(frozen=True)
class QualityDiagnostics:
    history_bundle_count: int
    reference_child_reward_count: int
    reference_ready: bool
    r_target_mismatch_bundle_count: int
    infra_excluded_bundle_count: int
    negative_no_finite_bundle_count: int
    utility_underflow_count: int
    warning_codes: Tuple[str, ...]


def _validate_request(request: DFTSelectionRequest) -> None:
    if request.current_rollout_id < 0:
        raise ValueError("current_rollout_id must be >= 0")
    if request.r_target <= 0:
        raise ValueError("r_target must be > 0")
    if request.k <= 0:
        raise ValueError("k must be > 0")
    if not math.isfinite(request.frontier_prior_c) or not (0.0 < request.frontier_prior_c <= 1.0):
        raise ValueError("frontier_prior_c must be finite and in (0, 1]")
    if len(request.candidates) < request.k:
        raise ValueError(
            f"canonical DFT candidate source has {len(request.candidates)} states, fewer than requested K={request.k}"
        )

    state_ids = [candidate.state_id for candidate in request.candidates]
    archive_indices = [candidate.archive_index for candidate in request.candidates]
    if len(set(state_ids)) != len(state_ids):
        raise ValueError("candidate state_id values must be unique")
    if len(set(archive_indices)) != len(archive_indices):
        raise ValueError("candidate archive_index values must be unique")
    if any(candidate.archive_index < 0 for candidate in request.candidates):
        raise ValueError("candidate archive_index must be >= 0")
    if any(candidate.ranking_depth < 0 for candidate in request.candidates):
        raise ValueError("candidate ranking_depth must be >= 0")


def _finite_value(value: Optional[float]) -> Optional[float]:
    if isinstance(value, (int, float)) and math.isfinite(float(value)):
        return float(value)
    return None


def _parent_priors(candidates: Sequence[CandidateSnapshot]) -> Dict[str, float]:
    finite = [
        (candidate.state_id, float(candidate.state_value))
        for candidate in candidates
        if _finite_value(candidate.state_value) is not None
    ]
    result = {candidate.state_id: 0.0 for candidate in candidates}
    if not finite:
        return result

    ordered = sorted(finite, key=lambda item: (-item[1], item[0]))
    n = len(ordered)
    position = 1
    index = 0
    while index < n:
        start = index
        tied_value = ordered[index][1]
        index += 1
        while index < n and ordered[index][1] == tied_value:
            index += 1
        rank_start = position
        rank_end = position + (index - start) - 1
        midrank = (rank_start + rank_end) / 2.0
        percentile = float((n - midrank + 1.0) / n)
        for state_id, _value in ordered[start:index]:
            result[state_id] = percentile
        position += index - start
    return result


def _corrected_cdf(sorted_values: Sequence[float], value: float) -> float:
    left = bisect_left(sorted_values, value)
    right = bisect_right(sorted_values, value)
    return float((left + 0.5 * (right - left)) / (len(sorted_values) + 1.0))


def _eligible_history(
    history: Iterable[BundleEvidence],
    *,
    current_rollout_id: int,
    r_target: int,
) -> tuple[List[BundleEvidence], int, int]:
    records: List[BundleEvidence] = []
    mismatch_count = 0
    infra_count = 0
    for record in history:
        if record.rollout_id >= current_rollout_id:
            continue
        if record.infra_excluded:
            infra_count += 1
            continue
        if record.expected_rollouts_per_parent != r_target:
            mismatch_count += 1
            continue
        for reward in record.finite_child_rewards:
            if not math.isfinite(float(reward)):
                raise ValueError("finite_child_rewards contains a non-finite value")
        records.append(record)
    return records, mismatch_count, infra_count


def compute_dft_quality(
    request: DFTSelectionRequest,
) -> tuple[Tuple[QualityCandidate, ...], QualityDiagnostics]:
    """Compute canonical two-branch DFT quality without runtime dependencies."""

    _validate_request(request)
    records, mismatch_count, infra_count = _eligible_history(
        request.history,
        current_rollout_id=request.current_rollout_id,
        r_target=request.r_target,
    )
    reference_rewards = sorted(
        float(reward)
        for record in records
        for reward in record.finite_child_rewards
    )
    reference_ready = len(reference_rewards) >= request.r_target
    parent_priors = _parent_priors(request.candidates)

    utility_by_parent: Dict[str, List[float]] = {}
    underflow_count = 0
    no_finite_count = 0
    if reference_ready:
        for record in records:
            if record.finite_child_rewards:
                y_bundle_max = max(record.finite_child_rewards)
                phi = _corrected_cdf(reference_rewards, y_bundle_max)
                utility = float(phi ** request.r_target)
                if phi > 0.0 and utility == 0.0:
                    underflow_count += 1
            else:
                utility = 0.0
                no_finite_count += 1
            utility_by_parent.setdefault(record.parent_state_id, []).append(utility)
    else:
        no_finite_count = sum(1 for record in records if not record.finite_child_rewards)

    scored: List[QualityCandidate] = []
    for candidate in request.candidates:
        finite_value = _finite_value(candidate.state_value)
        value_is_finite = finite_value is not None
        parent_prior = float(parent_priors[candidate.state_id])
        exact_utilities = utility_by_parent.get(candidate.state_id, []) if reference_ready else []
        if exact_utilities:
            exact_tail_mean = float(sum(exact_utilities) / len(exact_utilities))
            q_dft = exact_tail_mean
            branch = OBSERVED_REUSE
            frontier_reason = None
        else:
            exact_tail_mean = None
            q_dft = float(request.frontier_prior_c * parent_prior)
            branch = FRONTIER_PRIOR
            frontier_reason = NO_EXACT_HISTORY if reference_ready else REFERENCE_UNAVAILABLE
        scored.append(
            QualityCandidate(
                candidate=candidate,
                value_is_finite=value_is_finite,
                finite_value=finite_value,
                value_sort_key=finite_value if finite_value is not None else float("-inf"),
                parent_prior=parent_prior,
                parent_prior_source="finite_value_midrank" if value_is_finite else "nonfinite_floor",
                parent_prior_fallback_used=not value_is_finite,
                q_dft=q_dft,
                quality_branch=branch,
                frontier_prior_reason=frontier_reason,
                exact_evidence_count=len(exact_utilities),
                exact_tail_mean=exact_tail_mean,
            )
        )

    warning_codes = ("utility_underflow",) if underflow_count else ()
    diagnostics = QualityDiagnostics(
        history_bundle_count=len(records),
        reference_child_reward_count=len(reference_rewards),
        reference_ready=reference_ready,
        r_target_mismatch_bundle_count=mismatch_count,
        infra_excluded_bundle_count=infra_count,
        negative_no_finite_bundle_count=no_finite_count,
        utility_underflow_count=underflow_count,
        warning_codes=warning_codes,
    )
    return tuple(scored), diagnostics
