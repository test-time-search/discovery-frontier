from __future__ import annotations

import json
import math
from dataclasses import dataclass, replace
from typing import Any, Mapping


CONSTANT_POLICY = "constant"
LINEAR_PROGRESS_POLICY = "linear_progress"
CENTERED_SIGMOID_V1_POLICY = "centered_sigmoid_v1"
REVERSE_CENTERED_SIGMOID_V1_POLICY = "reverse_centered_sigmoid_v1"
SUPPORTED_LAMBDA_POLICIES = frozenset(
    {
        CONSTANT_POLICY,
        LINEAR_PROGRESS_POLICY,
        CENTERED_SIGMOID_V1_POLICY,
        REVERSE_CENTERED_SIGMOID_V1_POLICY,
    }
)


@dataclass(frozen=True)
class LambdaPolicySpec:
    type: str
    value: float | None = None
    start: float | None = None
    end: float | None = None

    period: int | None = None

    def semantic_object(self) -> dict[str, Any]:
        result = self._curve_parameters()
        if self.period is not None:
            result["period"] = self.period
        return result

    def _curve_parameters(self) -> dict[str, Any]:
        if self.type == CONSTANT_POLICY:
            return {"type": self.type, "value": self.value}
        if self.type == LINEAR_PROGRESS_POLICY:
            return {"type": self.type, "start": self.start, "end": self.end}
        if self.type in {
            CENTERED_SIGMOID_V1_POLICY,
            REVERSE_CENTERED_SIGMOID_V1_POLICY,
        }:
            return {"type": self.type}
        raise ValueError(f"unsupported lambda policy type: {self.type!r}")


@dataclass(frozen=True)
class LambdaContext:
    rollout_id: int
    total_rollouts: int


@dataclass(frozen=True)
class LambdaResolution:
    policy_type: str
    progress: float | None
    value: float


def _unit_interval(value: Any, *, field: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{field} must be numeric")
    resolved = float(value)
    if not math.isfinite(resolved) or not 0.0 <= resolved <= 1.0:
        raise ValueError(f"{field} must be finite and in [0, 1]")
    return resolved


def parse_lambda_policy(value: Any) -> LambdaPolicySpec:
    if isinstance(value, LambdaPolicySpec):
        value = value.semantic_object()
    if not isinstance(value, Mapping):
        raise ValueError("lambda policy must be a mapping")
    if "period" in value:
        parameters = dict(value)
        period = parameters.pop("period")
        if type(period) is not int or period < 1:
            raise ValueError("lambda period must be a positive integer")
        policy = parse_lambda_policy(parameters)
        if period == 1 and policy.type != CONSTANT_POLICY:
            raise ValueError("a varying lambda policy requires a period of at least two rollouts")
        return replace(policy, period=period)
    policy_type = value.get("type")
    if policy_type == CONSTANT_POLICY:
        expected = {"type", "value"}
        if set(value) != expected:
            raise ValueError(
                "constant lambda policy keys mismatch: "
                f"expected={sorted(expected)}, actual={sorted(value)}"
            )
        return LambdaPolicySpec(
            type=CONSTANT_POLICY,
            value=_unit_interval(value["value"], field="lambda_policy.value"),
        )
    if policy_type == LINEAR_PROGRESS_POLICY:
        expected = {"type", "start", "end"}
        if set(value) != expected:
            raise ValueError(
                "linear_progress lambda policy keys mismatch: "
                f"expected={sorted(expected)}, actual={sorted(value)}"
            )
        start = _unit_interval(value["start"], field="lambda_policy.start")
        end = _unit_interval(value["end"], field="lambda_policy.end")
        return LambdaPolicySpec(
            type=LINEAR_PROGRESS_POLICY,
            start=start,
            end=end,
        )
    if policy_type in (
        CENTERED_SIGMOID_V1_POLICY,
        REVERSE_CENTERED_SIGMOID_V1_POLICY,
    ):
        expected = {"type"}
        if set(value) != expected:
            raise ValueError(
                f"{policy_type} lambda policy keys mismatch: "
                f"expected={sorted(expected)}, actual={sorted(value)}"
            )
        return LambdaPolicySpec(type=policy_type)
    raise ValueError(f"unsupported lambda policy type: {policy_type!r}")


def parse_lambda_policy_json(value: str) -> LambdaPolicySpec:
    if not isinstance(value, str) or not value:
        raise ValueError("lambda policy JSON must be a non-empty string")
    try:
        raw = json.loads(value)
    except json.JSONDecodeError as exc:
        raise ValueError(f"lambda policy JSON is invalid: {exc}") from exc
    return parse_lambda_policy(raw)


def resolve_lambda(
    policy: LambdaPolicySpec,
    context: LambdaContext,
) -> LambdaResolution:
    policy = parse_lambda_policy(policy)
    if type(context.total_rollouts) is not int or context.total_rollouts <= 0:
        raise ValueError("total_rollouts must be a positive integer")
    if (
        type(context.rollout_id) is not int
        or context.rollout_id < 0
        or context.rollout_id >= context.total_rollouts
    ):
        raise ValueError("rollout_id is outside the configured run horizon")

    if policy.period is not None:
        context = LambdaContext(context.rollout_id % policy.period, policy.period)
    if policy.type == CONSTANT_POLICY:
        assert policy.value is not None
        return LambdaResolution(
            policy_type=policy.type,
            progress=None,
            value=policy.value,
        )
    if policy.type == LINEAR_PROGRESS_POLICY:
        if context.total_rollouts < 2:
            raise ValueError("linear_progress lambda policy requires at least two rollouts")
        assert policy.start is not None and policy.end is not None
        progress = context.rollout_id / (context.total_rollouts - 1)
        value = policy.start + progress * (policy.end - policy.start)
        return LambdaResolution(
            policy_type=policy.type,
            progress=progress,
            value=value,
        )
    if policy.type == CENTERED_SIGMOID_V1_POLICY:
        if context.total_rollouts < 2:
            raise ValueError(
                "centered_sigmoid_v1 lambda policy requires at least two rollouts"
            )
        progress = context.rollout_id / (context.total_rollouts - 1)
        if context.rollout_id == 0:
            value = 0.0
        elif context.rollout_id == context.total_rollouts - 1:
            value = 1.0
        else:
            lower = 1.0 / (1.0 + math.exp(6.0))
            upper = 1.0 / (1.0 + math.exp(-6.0))
            sigmoid = 1.0 / (1.0 + math.exp(-(12.0 * progress - 6.0)))
            value = (sigmoid - lower) / (upper - lower)
        return LambdaResolution(
            policy_type=policy.type,
            progress=progress,
            value=value,
        )
    if policy.type == REVERSE_CENTERED_SIGMOID_V1_POLICY:
        if context.total_rollouts < 2:
            raise ValueError(
                "reverse_centered_sigmoid_v1 lambda policy requires at least two "
                "rollouts"
            )
        progress = context.rollout_id / (context.total_rollouts - 1)
        if context.rollout_id == 0:
            value = 1.0
        elif context.rollout_id == context.total_rollouts - 1:
            value = 0.0
        else:
            lower = 1.0 / (1.0 + math.exp(6.0))
            upper = 1.0 / (1.0 + math.exp(-6.0))
            sigmoid = 1.0 / (1.0 + math.exp(-(12.0 * progress - 6.0)))
            value = 1.0 - (sigmoid - lower) / (upper - lower)
        return LambdaResolution(
            policy_type=policy.type,
            progress=progress,
            value=value,
        )
    raise ValueError(f"unsupported lambda policy type: {policy.type!r}")
