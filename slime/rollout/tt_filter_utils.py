from __future__ import annotations

import logging
from collections import Counter
from typing import Any

from slime.rollout.filter_hub.base_types import MetricGatherer


logger = logging.getLogger(__name__)


def iter_group_samples(group):
    for item in group:
        if isinstance(item, list):
            yield from item
        else:
            yield item


def sample_reward_value(sample: Any, reward_key: str) -> float | None:
    reward = sample.reward
    if isinstance(reward, dict):
        reward = reward.get(reward_key)
    if isinstance(reward, (int, float)):
        return float(reward)
    return None


def numeric_group_rewards(group, reward_key: str) -> list[float]:
    rewards = []
    for sample_item in iter_group_samples(group):
        reward = sample_reward_value(sample_item, reward_key)
        if reward is not None:
            rewards.append(reward)
    return rewards


def is_constant_reward_group(group, reward_key: str, *, group_idx: int | None = None) -> bool:
    rewards = numeric_group_rewards(group, reward_key)
    reward_min = min(rewards) if rewards else None
    reward_max = max(rewards) if rewards else None
    reward_unique = len(set(rewards)) if rewards else 0
    is_constant = bool(rewards) and reward_max - reward_min <= 1e-12
    logger.info(
        "[tt_filter_group] group_idx=%s reward_min=%s reward_max=%s reward_unique=%d dropped=%s reason=%s",
        group_idx if group_idx is not None else "unknown",
        reward_min,
        reward_max,
        reward_unique,
        str(is_constant).lower(),
        "constant" if is_constant else "kept",
    )
    return is_constant


def filter_tt_constant_reward_groups(candidate_groups, reward_key: str, metric_gatherer: MetricGatherer):
    filtered_groups = []
    dropped_constant = 0
    for group_idx, group in enumerate(candidate_groups):
        if is_constant_reward_group(group, reward_key, group_idx=group_idx):
            metric_gatherer.on_dynamic_filter_drop(reason="tt_constant_reward_group")
            dropped_constant += 1
            continue
        filtered_groups.append(group)

    if not filtered_groups and candidate_groups:
        logger.warning(
            "All TT groups had constant rewards after filtering; keeping the first group to avoid an empty train batch."
        )
        filtered_groups = candidate_groups[:1]

    logger.info(
        "[tt_filter] groups_total=%d groups_dropped_constant=%d groups_kept=%d",
        len(candidate_groups),
        dropped_constant,
        len(filtered_groups),
    )
    return filtered_groups


def _safe_float(value: Any) -> float | None:
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def log_evolving_gym_rollout_diag(task: str, groups) -> None:
    validity_zero = 0
    validity_one_raw_zero = 0
    exit_nonzero = 0
    correctness_zero = 0
    timeout = 0
    exception_classes = Counter()
    collected = 0

    for group in groups:
        for sample in iter_group_samples(group):
            collected += 1
            reward = sample.reward if isinstance(sample.reward, dict) else {}
            metrics = reward.get("metrics") if isinstance(reward.get("metrics"), dict) else {}
            artifacts = reward.get("artifacts") if isinstance(reward.get("artifacts"), dict) else {}

            validity = _safe_float(metrics.get("validity"))
            raw_score = _safe_float(metrics.get("raw_score", metrics.get("objective_value")))
            correctness = _safe_float(metrics.get("correctness"))
            program_exit_code = _safe_float(metrics.get("program_exit_code"))
            program_timeout = _safe_float(metrics.get("program_timeout"))

            if validity == 0.0:
                validity_zero += 1
            if validity == 1.0 and raw_score == 0.0:
                validity_one_raw_zero += 1
            if program_exit_code is not None and program_exit_code != 0.0:
                exit_nonzero += 1
            if correctness == 0.0:
                correctness_zero += 1
            if metrics.get("timeout") or program_timeout not in (None, 0.0) or artifacts.get("timeout"):
                timeout += 1

            exception_class = (
                metrics.get("exception_class")
                or artifacts.get("exception_class")
                or artifacts.get("error_type")
                or reward.get("error")
            )
            if exception_class:
                exception_classes[str(exception_class)[:120]] += 1

    logger.info(
        "[rollout_diag] task=%s collected=%d validity_zero=%d validity_one_raw_zero=%d "
        "exit_nonzero=%d correctness_zero=%d timeout=%d exception_class_counts=%s",
        task,
        collected,
        validity_zero,
        validity_one_raw_zero,
        exit_nonzero,
        correctness_zero,
        timeout,
        dict(exception_classes),
    )
