from __future__ import annotations

import logging
from types import SimpleNamespace

from slime.rollout.filter_hub.base_types import MetricGatherer
from slime.rollout.tt_filter_utils import filter_tt_constant_reward_groups, log_evolving_gym_rollout_diag


def _sample(reward: float):
    return SimpleNamespace(reward={"reward": reward})


def test_constant_reward_filter_keeps_singleton_fallback_and_logs(caplog):
    groups = [
        [_sample(-0.4), _sample(-0.4)],
        [_sample(-0.2), _sample(-0.2)],
    ]
    metrics = MetricGatherer()

    with caplog.at_level(logging.INFO):
        filtered = filter_tt_constant_reward_groups(groups, "reward", metrics)

    assert filtered == [groups[0]]
    assert metrics.collect() == {"rollout/dynamic_filter/drop_tt_constant_reward_group": 2}
    assert "[tt_filter] groups_total=2 groups_dropped_constant=2 groups_kept=1" in caplog.text
    assert "[tt_filter_group] group_idx=0 reward_min=-0.4 reward_max=-0.4 reward_unique=1 dropped=true reason=constant" in caplog.text


def test_constant_reward_filter_preserves_nonconstant_group(caplog):
    groups = [
        [_sample(-0.4), _sample(-0.4)],
        [_sample(-0.4), _sample(-0.2)],
    ]
    metrics = MetricGatherer()

    with caplog.at_level(logging.INFO):
        filtered = filter_tt_constant_reward_groups(groups, "reward", metrics)

    assert filtered == [groups[1]]
    assert metrics.collect() == {"rollout/dynamic_filter/drop_tt_constant_reward_group": 1}
    assert "[tt_filter] groups_total=2 groups_dropped_constant=1 groups_kept=1" in caplog.text
    assert "[tt_filter_group] group_idx=1 reward_min=-0.4 reward_max=-0.2 reward_unique=2 dropped=false reason=kept" in caplog.text


def test_rollout_diag_buckets_evolving_gym_metrics(caplog):
    groups = [
        [
            SimpleNamespace(
                reward={
                    "reward": -0.2,
                    "metrics": {
                        "validity": 0.0,
                        "correctness": 0.0,
                        "program_exit_code": 1,
                        "program_timeout": 0,
                    },
                    "artifacts": {"error_type": "execution_error"},
                }
            ),
            SimpleNamespace(
                reward={
                    "reward": 0.0,
                    "metrics": {
                        "validity": 1.0,
                        "raw_score": 0.0,
                        "correctness": 0.0,
                        "program_exit_code": 0,
                        "timeout": True,
                    },
                }
            ),
        ]
    ]

    with caplog.at_level(logging.INFO):
        log_evolving_gym_rollout_diag("ac1", groups)

    assert "[rollout_diag] task=ac1 collected=2" in caplog.text
    assert "validity_zero=1" in caplog.text
    assert "validity_one_raw_zero=1" in caplog.text
    assert "exit_nonzero=1" in caplog.text
    assert "correctness_zero=2" in caplog.text
    assert "timeout=1" in caplog.text
    assert "'execution_error': 1" in caplog.text
