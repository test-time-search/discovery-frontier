from __future__ import annotations

from collections import Counter

from .allocation import (
    COVERAGE_ALLOCATION_TYPES,
    AllocationCandidate,
    allocate_top_k,
    build_allocation_candidates,
    lineage_weighting_fields,
)
from .contracts import DFTSelectionRequest, DFTSelectionResult, ScoredCandidate, SelectionDiagnostics
from .quality.dft import DFT_FORMULA_ID, QualityCandidate, compute_dft_quality


CANDIDATE_POOL_POLICY_FULL_SOURCE = "full_source"


def dft_quality_ranking_key(
    item: QualityCandidate,
) -> tuple[float, float, float, int, int, str]:
    """Public deterministic ordering contract for canonical DFT quality rows."""

    return (
        -item.q_dft,
        -item.parent_prior,
        -item.value_sort_key,
        -item.candidate.ranking_depth,
        item.candidate.archive_index,
        item.candidate.state_id,
    )


def select_dft_parents(request: DFTSelectionRequest) -> DFTSelectionResult:
    weighting_fields = lineage_weighting_fields(request.lineage_weighting)
    if weighting_fields and request.allocation_type not in COVERAGE_ALLOCATION_TYPES:
        raise ValueError("lineage weighting requires a coverage allocator")
    quality_candidates, quality_diagnostics = compute_dft_quality(request)
    ranked = tuple(sorted(quality_candidates, key=dft_quality_ranking_key))
    pool_count = len(ranked)
    if request.allocation_type in COVERAGE_ALLOCATION_TYPES:
        allocation_candidates = build_allocation_candidates(
            ranked[:pool_count],
            initial_state_ids=request.initial_state_ids,
            lineage_weighting=request.lineage_weighting,
        )
    else:
        allocation_candidates = tuple(
            AllocationCandidate(item, (), ()) for item in ranked[:pool_count]
        )
    selected_state_ids, allocation_trace = allocate_top_k(
        allocation_candidates,
        k=request.k,
        allocation_type=request.allocation_type,
        lc_lambda=request.lc_lambda,
    )
    allocation_by_id = {
        item.quality.candidate.state_id: item for item in allocation_candidates
    }
    selected_slot_by_id = {
        state_id: slot for slot, state_id in enumerate(selected_state_ids)
    }
    selected_trace_by_id = {
        row.state_id: row for row in allocation_trace if row.selected
    }
    tie_sizes = Counter(item.q_dft for item in ranked)

    result_rows: list[ScoredCandidate] = []
    for index, item in enumerate(ranked):
        source_rank = index + 1
        in_pool = index < pool_count
        selected_slot = selected_slot_by_id.get(item.candidate.state_id)
        allocation = allocation_by_id.get(item.candidate.state_id)
        selected_trace = selected_trace_by_id.get(item.candidate.state_id)
        result_rows.append(
            ScoredCandidate(
                state_id=item.candidate.state_id,
                archive_index=item.candidate.archive_index,
                ranking_depth=item.candidate.ranking_depth,
                value_is_finite=item.value_is_finite,
                finite_value=item.finite_value,
                value_sort_key=item.value_sort_key,
                parent_prior=item.parent_prior,
                parent_prior_source=item.parent_prior_source,
                parent_prior_fallback_used=item.parent_prior_fallback_used,
                q_dft=item.q_dft,
                quality_branch=item.quality_branch,
                frontier_prior_reason=item.frontier_prior_reason,
                exact_evidence_count=item.exact_evidence_count,
                exact_tail_mean=item.exact_tail_mean,
                source_rank=source_rank,
                pool_rank=source_rank if in_pool else None,
                in_candidate_pool=in_pool,
                selected_slot=selected_slot,
                q_tie_group_size=tie_sizes[item.q_dft],
                allocation_feature_path=(allocation.feature_path if allocation is not None else ()),
                allocation_phi=(allocation.phi if allocation is not None else ()),
                selected_marginal=(
                    selected_trace.marginal if selected_trace is not None else None
                ),
                selected_allocation_score=(
                    selected_trace.allocation_score if selected_trace is not None else None
                ),
                selected_slot_rank=(
                    selected_trace.slot_rank if selected_trace is not None else None
                ),
            )
        )

    diagnostics = SelectionDiagnostics(
        formula_id=DFT_FORMULA_ID,
        history_cutoff_policy="strict_record_rollout_lt_current_rollout",
        exact_match_key="parent_state_id_equals_candidate_state_id",
        candidate_source_count=len(result_rows),
        candidate_pool_count=pool_count,
        requested_parent_count=request.k,
        selected_parent_count=len(selected_state_ids),
        history_bundle_count=quality_diagnostics.history_bundle_count,
        reference_child_reward_count=quality_diagnostics.reference_child_reward_count,
        reference_ready=quality_diagnostics.reference_ready,
        r_target_mismatch_bundle_count=quality_diagnostics.r_target_mismatch_bundle_count,
        infra_excluded_bundle_count=quality_diagnostics.infra_excluded_bundle_count,
        negative_no_finite_bundle_count=quality_diagnostics.negative_no_finite_bundle_count,
        utility_underflow_count=quality_diagnostics.utility_underflow_count,
        warning_codes=quality_diagnostics.warning_codes,
        allocation_type=request.allocation_type,
        candidate_pool_policy=CANDIDATE_POOL_POLICY_FULL_SOURCE,
    )
    return DFTSelectionResult(
        ranked_candidates=tuple(result_rows),
        selected_state_ids=selected_state_ids,
        diagnostics=diagnostics,
        allocation_trace_rows=allocation_trace,
    )
