"""Shared event-fused DFT observations for audits, replay and tree views.

This is a projection of the recorded history policy, not a training rule.
"""
from __future__ import annotations
import math
from collections.abc import Mapping, Sequence
from typing import Any
from .common import CanonicalSelectorError
from .evidence import CanonicalObservedAttempt
from openevolve.evolving_gym.parent_selection.contracts import DFT_HISTORY_OBSERVATION_POLICY

def _strict_finite(value: Any, *, field: str, nullable: bool = False) -> float | None:
    if value is None and nullable:
        return None
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise CanonicalSelectorError(f"{field} must be finite numeric")
    result = float(value)
    if not math.isfinite(result):
        raise CanonicalSelectorError(f"{field} must be finite numeric")
    return result


def _fused_child_reward(
    attempt: CanonicalObservedAttempt,
    child: Mapping[str, Any],
) -> tuple[float | None, bool]:
    """Read event-fused outcome truth from the canonical child ledger."""

    reward = _strict_finite(
        child.get("sampler_reward"), field="sampler_reward", nullable=True
    )
    if child.get("sampler_reward_is_finite") is not (reward is not None):
        raise CanonicalSelectorError(f"{attempt.path}: sampler reward finite flag mismatch")
    infra_excluded = child.get("infra_excluded")
    if type(infra_excluded) is not bool:
        raise CanonicalSelectorError(
            f"{attempt.path}: canonical child infra_excluded must be boolean"
        )
    return reward, infra_excluded


def _history_observation_policy(attempt: CanonicalObservedAttempt) -> str:
    policy = attempt.manifest.get("history_observation_policy")
    if policy in (None, "", "exclude_any_infra_v1"):
        return "exclude_any_infra_v1"
    if policy == DFT_HISTORY_OBSERVATION_POLICY:
        return policy
    raise CanonicalSelectorError(
        f"{attempt.path}: unsupported history observation policy {policy!r}"
    )


def _bundle_reward_observations(
    attempt: CanonicalObservedAttempt,
    children: Sequence[Mapping[str, Any]],
) -> tuple[list[float], bool]:
    """Apply the recorded policy without changing the nominal bundle budget."""
    partial_observations = (
        _history_observation_policy(attempt) == DFT_HISTORY_OBSERVATION_POLICY
    )
    rewards: list[float] = []
    infra_count = 0
    completed_count = 0
    for child in children:
        reward, infra = _fused_child_reward(attempt, child)
        infra_count += infra
        if partial_observations:
            completed = child.get("evaluation_completed")
            if type(completed) is not bool:
                raise CanonicalSelectorError(
                    f"{attempt.path}: partial-observation child lacks evaluation completion evidence"
                )
            if infra or not completed:
                continue
            completed_count += 1
        if reward is not None:
            rewards.append(reward)
    excluded = completed_count == 0 if partial_observations else infra_count > 0
    return rewards, excluded
