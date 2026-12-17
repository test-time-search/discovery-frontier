"""Configurable quality normalization of canonical PUCT's complete source."""

import math
from dataclasses import dataclass
from typing import Mapping, Sequence

from ..contracts import CandidateSnapshot
from .dft import _parent_priors


PUCT_QUALITY_TRANSFORMS = {
    "rank": "ordinal_rank_full_source_positive_floor",
    "minmax": "minmax_full_source",
}


def puct_normalization_from_transform(transform: str) -> str:
    for normalization, value in PUCT_QUALITY_TRANSFORMS.items():
        if transform == value:
            return normalization
    raise ValueError(f"unsupported LC-PUCT quality transform: {transform!r}")


@dataclass(frozen=True)
class PUCTQualityCandidate:
    candidate: CandidateSnapshot
    quality_score: float
    parent_prior: float
    value_sort_key: float


def normalize_puct_scores(
    scores: Sequence[float], normalization: str = "minmax",
) -> tuple[float, ...]:
    """Normalize the full source; rank ties retain the canonical PUCT order."""
    if normalization not in PUCT_QUALITY_TRANSFORMS:
        raise ValueError("LC-PUCT normalization must be rank or minmax")
    values = tuple(float(score) for score in scores)
    if not values:
        return ()
    if not all(math.isfinite(value) for value in values):
        raise ValueError("PUCT scores must be finite")
    if normalization == "rank":
        order = sorted(range(len(values)), key=lambda index: values[index], reverse=True)
        qualities = [0.0] * len(values)
        for rank, index in enumerate(order):
            qualities[index] = (len(values) - rank) / len(values)
        return tuple(qualities)
    lower, upper = min(values), max(values)
    if lower == upper:
        return (1.0,) * len(values)
    span = upper - lower
    if not math.isfinite(span):
        # Finite scores of opposite signs can overflow when subtracting extrema.
        scale = max(abs(lower), abs(upper))
        values = tuple(value / scale for value in values)
        lower, upper = min(values), max(values)
        span = upper - lower
    return tuple((value - lower) / span for value in values)


def puct_quality(
    candidates: Sequence[CandidateSnapshot],
    puct_scores: Mapping[str, float],
    normalization: str = "minmax",
) -> tuple[PUCTQualityCandidate, ...]:
    """Use complete PUCT scores while retaining the shared LC tie-breaking inputs."""
    if (
        len(candidates) != len(puct_scores)
        or {item.state_id for item in candidates} != set(puct_scores)
    ):
        raise ValueError("PUCT scores must match the complete candidate source")
    qualities = normalize_puct_scores(
        [puct_scores[item.state_id] for item in candidates], normalization,
    )
    priors = _parent_priors(candidates)
    return tuple(
        PUCTQualityCandidate(
            candidate=candidate,
            quality_score=quality,
            parent_prior=priors[candidate.state_id],
            value_sort_key=float(candidate.state_value),
        )
        for candidate, quality in zip(candidates, qualities)
    )
