"""Typed method profiles for resolved TT parent selection."""

from __future__ import annotations

import hashlib
import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping

import yaml


METHOD_PROFILE_SCHEMA_V4 = "tt_method_profile_v4"
METHOD_PROFILE_SCHEMA_V5 = "tt_method_profile_v5"
METHOD_PROFILE_SCHEMAS = frozenset(
    {
        METHOD_PROFILE_SCHEMA_V4,
        METHOD_PROFILE_SCHEMA_V5,
    }
)
FULL_SOURCE_POOL_POLICY = "full_source"


class MethodProfileError(ValueError):
    """A method profile violates the resolved-launch contract."""


@dataclass(frozen=True)
class DFTQualityProfile:
    type: str
    r_target: int
    frontier_prior_c: float


@dataclass(frozen=True)
class PUCTQualityProfile:
    type: str
    puct_c: float
    normalization: str | None = None


@dataclass(frozen=True)
class AllocationProfile:
    type: str
    candidate_pool_policy: str | None = None
    lambda_policy: Mapping[str, Any] | None = None
    lineage_weighting: str = "inverse_depth"


@dataclass(frozen=True)
class PUCTAllocationProfile:
    type: str
    candidate_pool_policy: str
    lineage_policy: str


@dataclass(frozen=True)
class MethodProfile:
    schema_version: str
    method_id: str
    quality: DFTQualityProfile | PUCTQualityProfile
    allocation: AllocationProfile | PUCTAllocationProfile
    runtime_parent_selector: str
    selector_family: str
    selector_schema_version: str
    formula_id: str

    @property
    def is_puct(self) -> bool:
        return isinstance(self.quality, PUCTQualityProfile)

    def semantic_object(self) -> dict[str, Any]:
        if self.is_puct:
            assert isinstance(self.quality, PUCTQualityProfile)
            if isinstance(self.allocation, AllocationProfile):
                return {
                    "schema_version": self.schema_version,
                    "method_id": self.method_id,
                    "quality": {
                        "type": self.quality.type,
                        "puct_c": self.quality.puct_c,
                        "normalization": self.quality.normalization,
                    },
                    "allocation": {
                        "type": self.allocation.type,
                        "candidate_pool_policy": self.allocation.candidate_pool_policy,
                        "lambda_policy": dict(self.allocation.lambda_policy),
                        **({"lineage_weighting": self.allocation.lineage_weighting}
                           if self.allocation.lineage_weighting != "inverse_depth" else {}),
                    },
                }
            assert isinstance(self.allocation, PUCTAllocationProfile)
            return {
                "schema_version": self.schema_version,
                "method_id": self.method_id,
                "quality": {
                    "type": self.quality.type,
                    "puct_c": self.quality.puct_c,
                },
                "allocation": {
                    "type": self.allocation.type,
                    "candidate_pool_policy": self.allocation.candidate_pool_policy,
                    "lineage_policy": self.allocation.lineage_policy,
                },
            }
        assert isinstance(self.quality, DFTQualityProfile)
        assert isinstance(self.allocation, AllocationProfile)
        return {
            "schema_version": self.schema_version,
            "method_id": self.method_id,
            "quality": {
                "type": self.quality.type,
                "r_target": self.quality.r_target,
                "frontier_prior_c": self.quality.frontier_prior_c,
            },
            "allocation": {
                "type": self.allocation.type,
                **({"lineage_weighting": self.allocation.lineage_weighting}
                   if self.allocation.lineage_weighting != "inverse_depth" else {}),
                **(
                    {"candidate_pool_policy": self.allocation.candidate_pool_policy}
                    if self.allocation.candidate_pool_policy is not None
                    else {}
                ),
                **(
                    {"lambda_policy": dict(self.allocation.lambda_policy)}
                    if self.allocation.lambda_policy is not None
                    else {}
                ),
            },
        }


_METHOD_REGISTRY = {
    (
        METHOD_PROFILE_SCHEMA_V5,
        "lc_puct_max_reverse_centered_sigmoid_v1_full_source",
        "puct",
        "max",
    ): {
        "runtime_parent_selector": "lc_puct",
        "selector_family": "canonical_puct",
        "selector_schema_version": "lc_puct_selector_v1",
        "formula_id": "canonical_puct_rank_prior_visit_bonus_v1",
        "puct_c": 1.0,
        "candidate_pool_policy": FULL_SOURCE_POOL_POLICY,
        "lambda_policy_type": "reverse_centered_sigmoid_v1",
    },
    (METHOD_PROFILE_SCHEMA_V4, "dft", "dft", "ranked_topk"): {
        "runtime_parent_selector": "dft",
        "selector_family": "canonical_dft",
        "selector_schema_version": "dft_selector_v1",
        "formula_id": "dft_two_branch_exact_mean_v1",
        "candidate_pool_policy": FULL_SOURCE_POOL_POLICY,
    },
    (METHOD_PROFILE_SCHEMA_V4, "dft_hard_lineage", "dft", "ranked_greedy_hard_lineage"): {
        "runtime_parent_selector": "dft",
        "selector_family": "canonical_dft",
        "selector_schema_version": "dft_hard_lineage_selector_v1",
        "formula_id": "dft_two_branch_exact_mean_v1",
        "candidate_pool_policy": FULL_SOURCE_POOL_POLICY,
    },
    (
        METHOD_PROFILE_SCHEMA_V4,
        "max_constant_full_source",
        "dft",
        "max",
    ): {
        "runtime_parent_selector": "dft",
        "selector_family": "canonical_dft",
        "selector_schema_version": "max_selector_v1",
        "formula_id": "dft_two_branch_exact_mean_v1",
        "lambda_policy_type": "constant",
        "candidate_pool_policy": FULL_SOURCE_POOL_POLICY,
    },
    (
        METHOD_PROFILE_SCHEMA_V4,
        "max_linear_full_source",
        "dft",
        "max",
    ): {
        "runtime_parent_selector": "dft",
        "selector_family": "canonical_dft",
        "selector_schema_version": "max_selector_v1",
        "formula_id": "dft_two_branch_exact_mean_v1",
        "lambda_policy_type": "linear_progress",
        "candidate_pool_policy": FULL_SOURCE_POOL_POLICY,
    },
    (
        METHOD_PROFILE_SCHEMA_V4,
        "max_centered_sigmoid_v1_full_source",
        "dft",
        "max",
    ): {
        "runtime_parent_selector": "dft",
        "selector_family": "canonical_dft",
        "selector_schema_version": "max_selector_v1",
        "formula_id": "dft_two_branch_exact_mean_v1",
        "lambda_policy_type": "centered_sigmoid_v1",
        "candidate_pool_policy": FULL_SOURCE_POOL_POLICY,
    },
    (
        METHOD_PROFILE_SCHEMA_V4,
        "max_reverse_linear_full_source",
        "dft",
        "max",
    ): {
        "runtime_parent_selector": "dft",
        "selector_family": "canonical_dft",
        "selector_schema_version": "max_selector_v1",
        "formula_id": "dft_two_branch_exact_mean_v1",
        "lambda_policy_type": "linear_progress",
        "candidate_pool_policy": FULL_SOURCE_POOL_POLICY,
    },
    (
        METHOD_PROFILE_SCHEMA_V4,
        "max_reverse_centered_sigmoid_v1_full_source",
        "dft",
        "max",
    ): {
        "runtime_parent_selector": "dft",
        "selector_family": "canonical_dft",
        "selector_schema_version": "max_selector_v1",
        "formula_id": "dft_two_branch_exact_mean_v1",
        "lambda_policy_type": "reverse_centered_sigmoid_v1",
        "candidate_pool_policy": FULL_SOURCE_POOL_POLICY,
    },
    (
        METHOD_PROFILE_SCHEMA_V4,
        "max_reverse_centered_sigmoid_v1_full_source_uniform_lineage",
        "dft",
        "max",
    ): {
        "runtime_parent_selector": "dft",
        "selector_family": "canonical_dft",
        "selector_schema_version": "max_selector_v1",
        "formula_id": "dft_two_branch_exact_mean_v1",
        "lambda_policy_type": "reverse_centered_sigmoid_v1",
        "candidate_pool_policy": FULL_SOURCE_POOL_POLICY,
        "lineage_weighting": "uniform",
    },
    (
        METHOD_PROFILE_SCHEMA_V5,
        "puct_no_lineage",
        "puct",
        "ranked_topk",
    ): {
        "runtime_parent_selector": "puct_no_lineage",
        "selector_family": "canonical_puct",
        "selector_schema_version": "puct_no_lineage_selector_v1",
        "formula_id": "canonical_puct_rank_prior_visit_bonus_v1",
        "puct_c": 1.0,
        "candidate_pool_policy": FULL_SOURCE_POOL_POLICY,
        "lineage_policy": "none",
    },
    (
        METHOD_PROFILE_SCHEMA_V5,
        "puct_hard_lineage",
        "puct",
        "ranked_greedy_hard_lineage",
    ): {
        "runtime_parent_selector": "puct_hard_lineage",
        "selector_family": "canonical_puct",
        "selector_schema_version": "puct_hard_lineage_selector_v1",
        "formula_id": "canonical_puct_rank_prior_visit_bonus_v1",
        "puct_c": 1.0,
        "candidate_pool_policy": FULL_SOURCE_POOL_POLICY,
        "lineage_policy": "historical_self_ancestor_descendant_exclusion_v1",
    },
}


_METHOD_REGISTRY[(
    METHOD_PROFILE_SCHEMA_V5, "lc_puct_rank_max_reverse_centered_sigmoid_v1_full_source", "puct", "max",
)] = _METHOD_REGISTRY[(
    METHOD_PROFILE_SCHEMA_V5, "lc_puct_max_reverse_centered_sigmoid_v1_full_source", "puct", "max",
)]


def _require_mapping(value: Any, *, field: str) -> Mapping[str, Any]:
    if not isinstance(value, Mapping):
        raise MethodProfileError(f"{field} must be a mapping")
    return value


def _require_exact_keys(value: Mapping[str, Any], expected: set[str], *, field: str) -> None:
    actual = set(value)
    if actual != expected:
        missing = sorted(expected - actual)
        unknown = sorted(actual - expected)
        raise MethodProfileError(f"{field} keys mismatch: missing={missing}, unknown={unknown}")


def _require_string(value: Any, *, field: str) -> str:
    if not isinstance(value, str) or not value:
        raise MethodProfileError(f"{field} must be a non-empty string")
    return value


def _require_positive_int(value: Any, *, field: str) -> int:
    if type(value) is not int or value <= 0:
        raise MethodProfileError(f"{field} must be a positive integer")
    return value


def _require_probability_scale(value: Any, *, field: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise MethodProfileError(f"{field} must be numeric")
    resolved = float(value)
    if not math.isfinite(resolved) or not (0.0 < resolved <= 1.0):
        raise MethodProfileError(f"{field} must be finite and in (0, 1]")
    return resolved


def _require_unit_interval(value: Any, *, field: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise MethodProfileError(f"{field} must be numeric")
    resolved = float(value)
    if not math.isfinite(resolved) or not (0.0 <= resolved <= 1.0):
        raise MethodProfileError(f"{field} must be finite and in [0, 1]")
    return resolved


def _require_nonnegative_finite(value: Any, *, field: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise MethodProfileError(f"{field} must be numeric")
    resolved = float(value)
    if not math.isfinite(resolved) or resolved < 0.0:
        raise MethodProfileError(f"{field} must be finite and >= 0")
    return resolved


def _lambda_policy(value: Any) -> dict[str, Any]:
    raw = _require_mapping(value, field="allocation.lambda_policy")
    policy_type = _require_string(raw.get("type"), field="allocation.lambda_policy.type")
    if policy_type == "constant":
        _require_exact_keys(raw, {"type", "value"}, field="allocation.lambda_policy")
        return {
            "type": policy_type,
            "value": _require_unit_interval(
                raw["value"], field="allocation.lambda_policy.value"
            ),
        }
    if policy_type == "linear_progress":
        _require_exact_keys(
            raw,
            {"type", "start", "end"},
            field="allocation.lambda_policy",
        )
        start = _require_unit_interval(
            raw["start"], field="allocation.lambda_policy.start"
        )
        end = _require_unit_interval(
            raw["end"], field="allocation.lambda_policy.end"
        )
        return {"type": policy_type, "start": start, "end": end}
    if policy_type in {
        "centered_sigmoid_v1",
        "reverse_centered_sigmoid_v1",
    }:
        _require_exact_keys(raw, {"type"}, field="allocation.lambda_policy")
        return {"type": policy_type}
    raise MethodProfileError(
        f"unsupported allocation.lambda_policy type: {policy_type!r}"
    )


def _resolve_profile_path(path: Path, repository_root: Path) -> Path:
    root = repository_root.resolve()
    resolved = path.resolve() if path.is_absolute() else (root / path).resolve()
    try:
        resolved.relative_to(root)
    except ValueError as exc:
        raise MethodProfileError("method profile must be inside the validated repository") from exc
    if not resolved.is_file():
        raise MethodProfileError(f"method profile does not exist: {resolved}")
    return resolved


def load_method_profile(path: Path, *, repository_root: Path) -> tuple[Path, MethodProfile]:
    resolved_path = _resolve_profile_path(path, repository_root)
    try:
        raw = yaml.safe_load(resolved_path.read_text(encoding="utf-8"))
    except (OSError, yaml.YAMLError) as exc:
        raise MethodProfileError(f"failed to read method profile: {exc}") from exc
    root = _require_mapping(raw, field="method profile")
    _require_exact_keys(
        root,
        {"schema_version", "method_id", "quality", "allocation"},
        field="method profile",
    )
    schema_version = _require_string(root["schema_version"], field="schema_version")
    if schema_version not in METHOD_PROFILE_SCHEMAS:
        raise MethodProfileError(f"unsupported method profile schema: {schema_version!r}")
    method_id = _require_string(root["method_id"], field="method_id")

    quality_raw = _require_mapping(root["quality"], field="quality")
    allocation_raw = dict(_require_mapping(root["allocation"], field="allocation"))
    allocation_type = _require_string(allocation_raw.get("type"), field="allocation.type")
    if allocation_type not in {"ranked_topk", "ranked_greedy_hard_lineage", "max"}:
        raise MethodProfileError(f"unsupported allocation.type: {allocation_type!r}")
    lineage_weighting = allocation_raw.pop("lineage_weighting", "inverse_depth")
    if lineage_weighting not in ("inverse_depth", "uniform"):
        raise MethodProfileError("allocation.lineage_weighting must be inverse_depth or uniform")
    if lineage_weighting != "inverse_depth" and allocation_type != "max":
        raise MethodProfileError("lineage weighting requires a coverage allocator")
    if schema_version == METHOD_PROFILE_SCHEMA_V5:
        coverage = allocation_raw.get("type") == "max"
        _require_exact_keys(
            quality_raw, {"type", "puct_c"} | ({"normalization"} if coverage else set()),
            field="quality",
        )
        normalization = quality_raw.get("normalization")
        if coverage and normalization not in ("rank", "minmax"):
            raise MethodProfileError("quality.normalization must be rank or minmax")
        quality = PUCTQualityProfile(
            type=_require_string(quality_raw["type"], field="quality.type"),
            puct_c=_require_nonnegative_finite(
                quality_raw["puct_c"], field="quality.puct_c"
            ),
            normalization=normalization,
        )
        if allocation_raw.get("type") == "max":
            _require_exact_keys(
                allocation_raw,
                {"type", "candidate_pool_policy", "lambda_policy"},
                field="allocation",
            )
            allocation = AllocationProfile(
                type="max",
                candidate_pool_policy=_require_string(
                    allocation_raw["candidate_pool_policy"], field="allocation.candidate_pool_policy"
                ),
                lambda_policy=_lambda_policy(allocation_raw["lambda_policy"]),
                lineage_weighting=lineage_weighting,
            )
        else:
            _require_exact_keys(
                allocation_raw,
                {"type", "candidate_pool_policy", "lineage_policy"},
                field="allocation",
            )
            allocation = PUCTAllocationProfile(
                type=_require_string(allocation_raw["type"], field="allocation.type"),
                candidate_pool_policy=_require_string(
                    allocation_raw["candidate_pool_policy"],
                    field="allocation.candidate_pool_policy",
                ),
                lineage_policy=_require_string(
                    allocation_raw["lineage_policy"],
                    field="allocation.lineage_policy",
                ),
            )
        registry_key = (schema_version, method_id, quality.type, allocation.type)
        runtime = _METHOD_REGISTRY.get(registry_key)
        if runtime is None:
            raise MethodProfileError(
                f"unsupported method composition: {registry_key!r}"
            )
        if quality.puct_c != runtime["puct_c"]:
            raise MethodProfileError(
                f"method {method_id!r} requires quality.puct_c="
                f"{runtime['puct_c']!r}"
            )
        if allocation.candidate_pool_policy != runtime["candidate_pool_policy"]:
            raise MethodProfileError(
                f"method {method_id!r} requires candidate pool policy "
                f"{runtime['candidate_pool_policy']!r}"
            )
        if isinstance(allocation, AllocationProfile):
            if allocation.lambda_policy["type"] != runtime["lambda_policy_type"]:
                raise MethodProfileError("LC-PUCT requires reverse_centered_sigmoid_v1")
        else:
            if allocation.lineage_policy != runtime["lineage_policy"]:
                raise MethodProfileError(
                    f"method {method_id!r} requires lineage policy "
                    f"{runtime['lineage_policy']!r}"
                )
        return resolved_path, MethodProfile(
            schema_version=schema_version,
            method_id=method_id,
            quality=quality,
            allocation=allocation,
            runtime_parent_selector=runtime["runtime_parent_selector"],
            selector_family=runtime["selector_family"],
            selector_schema_version=runtime["selector_schema_version"],
            formula_id=runtime["formula_id"],
        )

    _require_exact_keys(
        quality_raw,
        {"type", "r_target", "frontier_prior_c"},
        field="quality",
    )
    quality = DFTQualityProfile(
        type=_require_string(quality_raw["type"], field="quality.type"),
        r_target=_require_positive_int(quality_raw["r_target"], field="quality.r_target"),
        frontier_prior_c=_require_probability_scale(
            quality_raw["frontier_prior_c"], field="quality.frontier_prior_c"
        ),
    )

    expected_allocation_keys = {"type"}
    if schema_version == METHOD_PROFILE_SCHEMA_V4:
        expected_allocation_keys.add("candidate_pool_policy")
    if allocation_type == "max":
        expected_allocation_keys.add("lambda_policy")
    _require_exact_keys(allocation_raw, expected_allocation_keys, field="allocation")
    candidate_pool_policy = None
    if schema_version == METHOD_PROFILE_SCHEMA_V4:
        candidate_pool_policy = _require_string(
            allocation_raw["candidate_pool_policy"],
            field="allocation.candidate_pool_policy",
        )
        if candidate_pool_policy != FULL_SOURCE_POOL_POLICY:
            raise MethodProfileError(
                "tt_method_profile_v4 requires "
                "allocation.candidate_pool_policy='full_source'"
            )
    lambda_policy = (
        _lambda_policy(allocation_raw["lambda_policy"])
        if schema_version == METHOD_PROFILE_SCHEMA_V4
        and allocation_type == "max"
        else None
    )
    allocation = AllocationProfile(
        type=allocation_type,
        candidate_pool_policy=candidate_pool_policy,
        lambda_policy=lambda_policy,
        lineage_weighting=lineage_weighting,
    )

    registry_key = (schema_version, method_id, quality.type, allocation.type)
    runtime = _METHOD_REGISTRY.get(registry_key)
    if runtime is None:
        raise MethodProfileError(f"unsupported method composition: {registry_key!r}")
    expected_policy_type = runtime.get("lambda_policy_type")
    if runtime.get("lineage_weighting", lineage_weighting) != lineage_weighting:
        raise MethodProfileError(f"method {method_id!r} requires uniform lineage weighting")
    if expected_policy_type is not None and (
        lambda_policy is None
        or lambda_policy.get("type") != expected_policy_type
    ):
        raise MethodProfileError(
            f"method {method_id!r} requires lambda policy {expected_policy_type!r}"
        )
    expected_pool_policy = runtime.get("candidate_pool_policy")
    if expected_pool_policy != candidate_pool_policy:
        raise MethodProfileError(
            f"method {method_id!r} requires candidate pool policy "
            f"{expected_pool_policy!r}"
        )
    return resolved_path, MethodProfile(
        schema_version=schema_version,
        method_id=method_id,
        quality=quality,
        allocation=allocation,
        runtime_parent_selector=runtime["runtime_parent_selector"],
        selector_family=runtime["selector_family"],
        selector_schema_version=runtime["selector_schema_version"],
        formula_id=runtime["formula_id"],
    )


def method_profile_hash(profile: MethodProfile) -> str:
    encoded = json.dumps(
        profile.semantic_object(),
        ensure_ascii=True,
        allow_nan=False,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def method_contract(path: Path, profile: MethodProfile) -> dict[str, Any]:
    semantic = profile.semantic_object()
    return {
        "profile_path": str(path.resolve()),
        "profile_hash": method_profile_hash(profile),
        "method_id": profile.method_id,
        "runtime": {
            "parent_selector": profile.runtime_parent_selector,
            "selector_family": profile.selector_family,
            "selector_schema_version": profile.selector_schema_version,
            "formula_id": profile.formula_id,
        },
        "quality": semantic["quality"],
        "allocation": semantic["allocation"],
    }
