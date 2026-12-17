from __future__ import annotations

import sys
from itertools import pairwise
from pathlib import Path

import pytest


ROOT = Path(__file__).resolve().parents[1]
OPENEVOLVE_ROOT = ROOT / "openevolve_adapted"
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(OPENEVOLVE_ROOT) not in sys.path:
    sys.path.insert(0, str(OPENEVOLVE_ROOT))

from openevolve.evolving_gym.parent_selection.lambda_policy import (
    LambdaContext,
    parse_lambda_policy,
    parse_lambda_policy_json,
    resolve_lambda,
)


def test_constant_policy_has_no_progress_and_is_retry_stable():
    policy = parse_lambda_policy({"type": "constant", "value": 0.5})
    first = resolve_lambda(policy, LambdaContext(rollout_id=17, total_rollouts=50))
    retry = resolve_lambda(policy, LambdaContext(rollout_id=17, total_rollouts=50))
    assert first == retry
    assert first.progress is None
    assert first.value == 0.5


def test_constant_policy_can_repeat_a_single_rollout():
    policy = parse_lambda_policy({"type": "constant", "value": 0.3, "period": 1})
    assert policy.period == 1
    for rollout in range(4):
        result = resolve_lambda(policy, LambdaContext(rollout, 4))
        assert result.value == 0.3
        assert result.progress is None


@pytest.mark.parametrize(
    ("rollout_id", "expected"),
    ((0, 0.0), (24, 24 / 49), (49, 1.0)),
)
def test_linear_policy_uses_inclusive_fifty_rollout_horizon(
    rollout_id: int,
    expected: float,
):
    policy = parse_lambda_policy_json(
        '{"type":"linear_progress","start":0.0,"end":1.0}'
    )
    resolution = resolve_lambda(
        policy,
        LambdaContext(rollout_id=rollout_id, total_rollouts=50),
    )
    assert resolution.progress == pytest.approx(expected)
    assert resolution.value == pytest.approx(expected)


def test_two_rollout_linear_smoke_resolves_zero_then_one():
    policy = parse_lambda_policy(
        {"type": "linear_progress", "start": 0.0, "end": 1.0}
    )
    assert resolve_lambda(policy, LambdaContext(0, 2)).value == 0.0
    assert resolve_lambda(policy, LambdaContext(1, 2)).value == 1.0


def test_linear_policy_supports_explicit_reverse_endpoints():
    policy = parse_lambda_policy(
        {"type": "linear_progress", "start": 1.0, "end": 0.0}
    )
    values = [
        resolve_lambda(policy, LambdaContext(rollout_id, 50)).value
        for rollout_id in range(50)
    ]
    assert values[0] == 1.0
    assert values[24] == pytest.approx(1.0 - 24 / 49)
    assert values[-1] == 0.0
    assert all(left > right for left, right in pairwise(values))


def test_centered_sigmoid_policy_has_parameter_free_semantic_object():
    policy = parse_lambda_policy_json('{"type":"centered_sigmoid_v1"}')
    assert policy.semantic_object() == {"type": "centered_sigmoid_v1"}
    assert parse_lambda_policy(policy) == policy


def test_reverse_centered_sigmoid_policy_has_parameter_free_semantic_object():
    policy = parse_lambda_policy_json('{"type":"reverse_centered_sigmoid_v1"}')
    assert policy.semantic_object() == {"type": "reverse_centered_sigmoid_v1"}
    assert parse_lambda_policy(policy) == policy


@pytest.mark.parametrize(
    ("rollout_id", "expected"),
    (
        (0, 0.0),
        (11, 0.03305257944822025),
        (24, 0.4692739995672883),
        (25, 0.5307260004327116),
        (49, 1.0),
    ),
)
def test_centered_sigmoid_policy_uses_fixed_fifty_rollout_curve(
    rollout_id: int,
    expected: float,
):
    policy = parse_lambda_policy({"type": "centered_sigmoid_v1"})
    resolution = resolve_lambda(
        policy,
        LambdaContext(rollout_id=rollout_id, total_rollouts=50),
    )
    assert resolution.progress == pytest.approx(rollout_id / 49)
    assert resolution.value == pytest.approx(expected, rel=1e-15, abs=0.0)


def test_centered_sigmoid_policy_is_strictly_increasing_and_symmetric():
    policy = parse_lambda_policy({"type": "centered_sigmoid_v1"})
    values = [
        resolve_lambda(policy, LambdaContext(rollout_id, 50)).value
        for rollout_id in range(50)
    ]
    assert values[0] == 0.0
    assert values[-1] == 1.0
    assert all(left < right for left, right in pairwise(values))
    for rollout_id, value in enumerate(values):
        assert value + values[49 - rollout_id] == pytest.approx(
            1.0, rel=1e-15, abs=0.0
        )


@pytest.mark.parametrize(
    ("rollout_id", "expected"),
    (
        (0, 1.0),
        (11, 1.0 - 0.03305257944822025),
        (24, 1.0 - 0.4692739995672883),
        (25, 1.0 - 0.5307260004327116),
        (49, 0.0),
    ),
)
def test_reverse_centered_sigmoid_policy_uses_fixed_fifty_rollout_curve(
    rollout_id: int,
    expected: float,
):
    policy = parse_lambda_policy({"type": "reverse_centered_sigmoid_v1"})
    resolution = resolve_lambda(
        policy,
        LambdaContext(rollout_id=rollout_id, total_rollouts=50),
    )
    assert resolution.progress == pytest.approx(rollout_id / 49)
    assert resolution.value == pytest.approx(expected, rel=1e-15, abs=0.0)


def test_reverse_centered_sigmoid_is_decreasing_and_complements_forward_curve():
    forward = parse_lambda_policy({"type": "centered_sigmoid_v1"})
    reverse = parse_lambda_policy({"type": "reverse_centered_sigmoid_v1"})
    forward_values = [
        resolve_lambda(forward, LambdaContext(rollout_id, 50)).value
        for rollout_id in range(50)
    ]
    reverse_values = [
        resolve_lambda(reverse, LambdaContext(rollout_id, 50)).value
        for rollout_id in range(50)
    ]
    assert reverse_values[0] == 1.0
    assert reverse_values[-1] == 0.0
    assert all(left > right for left, right in pairwise(reverse_values))
    for forward_value, reverse_value in zip(
        forward_values, reverse_values, strict=True
    ):
        assert forward_value + reverse_value == pytest.approx(
            1.0, rel=1e-15, abs=0.0
        )


def test_two_rollout_centered_sigmoid_resolves_exact_endpoints():
    policy = parse_lambda_policy({"type": "centered_sigmoid_v1"})
    assert resolve_lambda(policy, LambdaContext(0, 2)).value == 0.0
    assert resolve_lambda(policy, LambdaContext(1, 2)).value == 1.0


def test_two_rollout_reverse_centered_sigmoid_resolves_exact_endpoints():
    policy = parse_lambda_policy({"type": "reverse_centered_sigmoid_v1"})
    assert resolve_lambda(policy, LambdaContext(0, 2)).value == 1.0
    assert resolve_lambda(policy, LambdaContext(1, 2)).value == 0.0


@pytest.mark.parametrize(
    "policy",
    (
        {"type": "constant", "value": -0.1},
        {"type": "constant", "value": 0.5, "period": 0},
        {"type": "constant", "value": 0.5, "period": True},
        {"type": "constant", "value": 0.5, "period": 1.0},
        {"type": "linear_progress", "start": 0.0, "end": 1.0, "period": 1},
        {"type": "centered_sigmoid_v1", "period": 1},
        {"type": "reverse_centered_sigmoid_v1", "period": 1},
        {"type": "linear_progress", "start": -0.1, "end": 0.2},
        {"type": "linear_progress", "start": 0.0, "end": 1.0, "extra": 1},
        {"type": "centered_sigmoid_v1", "steepness": 12},
        {"type": "centered_sigmoid_v1", "midpoint": 0.5},
        {"type": "reverse_centered_sigmoid_v1", "steepness": 12},
        {"type": "reverse_centered_sigmoid_v1", "midpoint": 0.5},
        {"type": "unknown", "value": 0.5},
    ),
)
def test_invalid_policy_fails_closed(policy):
    with pytest.raises(ValueError):
        parse_lambda_policy(policy)


def test_linear_policy_rejects_short_or_out_of_range_horizon():
    policy = parse_lambda_policy(
        {"type": "linear_progress", "start": 0.0, "end": 1.0}
    )
    with pytest.raises(ValueError, match="at least two"):
        resolve_lambda(policy, LambdaContext(0, 1))
    with pytest.raises(ValueError, match="outside"):
        resolve_lambda(policy, LambdaContext(2, 2))


def test_centered_sigmoid_policy_rejects_short_horizon():
    policy = parse_lambda_policy({"type": "centered_sigmoid_v1"})
    with pytest.raises(ValueError, match="at least two"):
        resolve_lambda(policy, LambdaContext(0, 1))


def test_reverse_centered_sigmoid_policy_rejects_short_horizon():
    policy = parse_lambda_policy({"type": "reverse_centered_sigmoid_v1"})
    with pytest.raises(ValueError, match="at least two"):
        resolve_lambda(policy, LambdaContext(0, 1))


def test_repeated_reverse_sigmoid_matches_all_original_rounds():
    original = parse_lambda_policy({"type": "reverse_centered_sigmoid_v1"})
    repeated = parse_lambda_policy({"type": original.type, "period": 50})
    assert parse_lambda_policy(repeated.semantic_object()) == repeated
    for r in range(100):
        assert resolve_lambda(repeated, LambdaContext(r, 100)) == resolve_lambda(original, LambdaContext(r % 50, 50))
    with pytest.raises(ValueError, match="outside"):
        resolve_lambda(repeated, LambdaContext(100, 100))
