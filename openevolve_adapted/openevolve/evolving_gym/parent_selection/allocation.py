from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, Iterable, Mapping, Protocol, Sequence, Tuple

from .contracts import AllocationTraceRow, CandidateSnapshot


class AllocationQuality(Protocol):
    candidate: CandidateSnapshot
    parent_prior: float
    value_sort_key: float

    @property
    def quality_score(self) -> float: ...


PROBLEM_ROOT_ID = "__tt_problem_root__"
PROBLEM_ROOT_TOPOLOGY_POLICY = "shared_problem_root_generated_ancestors"
COVERAGE_ALLOCATION_TYPES = frozenset({"max"})
RANKED_ALLOCATION_TYPES = frozenset({"ranked_topk", "ranked_greedy_hard_lineage"})
CANONICAL_ALLOCATION_TYPES = RANKED_ALLOCATION_TYPES | COVERAGE_ALLOCATION_TYPES


def ranked_greedy_hard_lineage(
    candidates: Sequence[CandidateSnapshot], *, k: int,
) -> Tuple[str, ...]:
    """Select in the supplied quality order, excluding comparable lineage paths."""
    if k <= 0:
        raise ValueError("k must be > 0")
    selected: list[CandidateSnapshot] = []
    for candidate in candidates:
        path = candidate.lineage_path_ids_root_to_self
        if not path or path[-1] != candidate.state_id or len(path) != len(set(path)):
            raise ValueError(f"invalid historical lineage path for {candidate.state_id}")
        if any(
            parent.state_id in path
            or candidate.state_id in parent.lineage_path_ids_root_to_self
            for parent in selected
        ):
            continue
        selected.append(candidate)
        if len(selected) == k:
            break
    return tuple(parent.state_id for parent in selected)


def lineage_weighting_fields(weighting: str) -> dict[str, str]:
    """Serialize the optional weighting without changing existing run identities."""
    if weighting not in {"inverse_depth", "uniform"}:
        raise ValueError(f"unsupported lineage weighting: {weighting!r}")
    return {} if weighting == "inverse_depth" else {"lineage_weighting": weighting}


@dataclass(frozen=True)
class AllocationCandidate:
    quality: AllocationQuality
    feature_path: Tuple[str, ...]
    phi: Tuple[Tuple[str, float], ...]


def problem_root_features(
    candidate: AllocationQuality,
    *,
    initial_state_ids: Iterable[str],
    lineage_weighting: str = "inverse_depth",
) -> tuple[Tuple[str, ...], Tuple[Tuple[str, float], ...]]:
    lineage_weighting_fields(lineage_weighting)
    initial_ids = frozenset(initial_state_ids)
    path = candidate.candidate.lineage_path_ids_root_to_self
    state_id = candidate.candidate.state_id
    if not path:
        raise ValueError(f"canonical DFT lineage path is empty for {state_id}")
    if path[-1] != state_id:
        raise ValueError(f"canonical DFT lineage path does not end at candidate {state_id}")
    if path[0] not in initial_ids:
        raise ValueError(f"canonical DFT lineage path does not start at an initial state: {state_id}")
    if PROBLEM_ROOT_ID in path or PROBLEM_ROOT_ID in initial_ids:
        raise ValueError("reserved problem root id collides with a real state id")
    if len(set(path)) != len(path):
        raise ValueError(f"canonical DFT lineage path contains a cycle for {state_id}")
    generation_depth = len(path) - 1
    if generation_depth != candidate.candidate.ranking_depth:
        raise ValueError(f"canonical DFT generation depth mismatch for {state_id}")

    feature_path = (PROBLEM_ROOT_ID, *path[1:-1])
    raw_weights: list[tuple[str, float]] = []
    for feature_index, feature_id in enumerate(feature_path):
        feature_depth = feature_index
        weight = (
            1.0 if lineage_weighting == "uniform"
            else 1.0 / (1.0 + generation_depth - feature_depth)
        )
        raw_weights.append((feature_id, weight))
    total = sum(weight for _feature_id, weight in raw_weights)
    if not math.isfinite(total) or total <= 0.0:
        raise ValueError(f"canonical DFT allocation features are invalid for {state_id}")
    phi = tuple((feature_id, weight / total) for feature_id, weight in raw_weights)
    return tuple(feature_path), phi


def build_allocation_candidates(
    candidates: Sequence[AllocationQuality],
    *,
    initial_state_ids: Iterable[str],
    lineage_weighting: str = "inverse_depth",
) -> Tuple[AllocationCandidate, ...]:
    lineage_weighting_fields(lineage_weighting)
    initial_ids = tuple(initial_state_ids)
    if not initial_ids or len(set(initial_ids)) != len(initial_ids):
        raise ValueError("canonical DFT initial state ids must be non-empty and unique")
    result = []
    for candidate in candidates:
        feature_path, phi = problem_root_features(
            candidate, initial_state_ids=initial_ids, lineage_weighting=lineage_weighting,
        )
        result.append(AllocationCandidate(candidate, feature_path, phi))
    return tuple(result)


def _allocation_tie_key(
    candidate: AllocationCandidate,
    *,
    score: float,
) -> tuple[float, float, float, float, int, int, str]:
    item = candidate.quality
    return (
        -score,
        -item.quality_score,
        -item.parent_prior,
        -item.value_sort_key,
        -item.candidate.ranking_depth,
        item.candidate.archive_index,
        item.candidate.state_id,
    )


def allocate_top_k(
    candidates: Sequence[AllocationCandidate],
    *,
    k: int,
    allocation_type: str,
    lc_lambda: float | None,
) -> tuple[Tuple[str, ...], Tuple[AllocationTraceRow, ...]]:
    if len(candidates) < k:
        raise ValueError("allocation candidate pool is smaller than K")
    if allocation_type not in CANONICAL_ALLOCATION_TYPES:
        raise ValueError(f"unsupported canonical DFT allocation type: {allocation_type!r}")
    if allocation_type in RANKED_ALLOCATION_TYPES:
        if lc_lambda is not None:
            raise ValueError("ranked allocation cannot use lambda")
        ranked = sorted(candidates, key=lambda row: _allocation_tie_key(
            row, score=row.quality.quality_score,
        ))
        selected_ids = (
            ranked_greedy_hard_lineage([row.quality.candidate for row in ranked], k=k)
            if allocation_type == "ranked_greedy_hard_lineage"
            else tuple(row.quality.candidate.state_id for row in ranked[:k])
        )
        by_id = {row.quality.candidate.state_id: row for row in ranked}
        trace = tuple(
            AllocationTraceRow(
                slot=slot, state_id=state_id,
                marginal=by_id[state_id].quality.quality_score,
                allocation_score=by_id[state_id].quality.quality_score,
                slot_rank=1, selected=True,
                covered_best_before=(), covered_best_after=(),
            ) for slot, state_id in enumerate(selected_ids)
        )
        return selected_ids, trace
    if allocation_type in COVERAGE_ALLOCATION_TYPES:
        if lc_lambda is None or not math.isfinite(lc_lambda) or not (0.0 <= lc_lambda <= 1.0):
            raise ValueError(
                f"{allocation_type} allocation requires lc_lambda in [0, 1]"
            )

    remaining: Dict[str, AllocationCandidate] = {
        item.quality.candidate.state_id: item for item in candidates
    }
    covered_best: Dict[str, float] = {
        feature_id: 0.0
        for item in candidates
        for feature_id, _weight in item.phi
    }
    selected: list[str] = []
    trace: list[AllocationTraceRow] = []
    for slot in range(k):
        scored: list[tuple[AllocationCandidate, float, float]] = []
        for item in remaining.values():
            quality = item.quality.quality_score
            if slot == 0:
                # A normalized singleton Max objective is exactly quality. Preserve
                # that identity explicitly so floating-point phi summation cannot
                # change the top-1 winner.
                marginal = quality
                score = quality
            else:
                marginal = sum(
                    max(
                        0.0,
                        quality * weight - covered_best[feature_id],
                    )
                    for feature_id, weight in item.phi
                )
                score = (
                    quality
                    if lc_lambda == 0.0
                    else (1.0 - lc_lambda) * quality + lc_lambda * marginal
                )
            scored.append((item, marginal, score))
        scored.sort(key=lambda row: _allocation_tie_key(row[0], score=row[2]))
        winner = scored[0][0]
        winner_id = winner.quality.candidate.state_id
        covered_best_before = tuple(
            (feature_id, covered_best[feature_id])
            for feature_id, _weight in winner.phi
        )
        updated = []
        for feature_id, weight in winner.phi:
            covered_best[feature_id] = max(
                covered_best[feature_id],
                winner.quality.quality_score * weight,
            )
            updated.append((feature_id, covered_best[feature_id]))
        covered_best_after = tuple(updated)
        for slot_rank, (item, marginal, score) in enumerate(scored, start=1):
            state_id = item.quality.candidate.state_id
            trace.append(
                AllocationTraceRow(
                    slot=slot,
                    state_id=state_id,
                    marginal=marginal,
                    allocation_score=score,
                    slot_rank=slot_rank,
                    selected=state_id == winner_id,
                    covered_best_before=(
                        covered_best_before if state_id == winner_id else ()
                    ),
                    covered_best_after=(
                        covered_best_after if state_id == winner_id else ()
                    ),
                )
            )
        selected.append(winner_id)
        del remaining[winner_id]
    return tuple(selected), tuple(trace)
