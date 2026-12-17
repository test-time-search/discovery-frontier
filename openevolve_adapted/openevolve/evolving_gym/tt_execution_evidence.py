"""Canonical TT runtime adapter for execution-evidence v2.

The canary writer owns one bounded artifact per rollout attempt at::

    <run>/records/execution_evidence_v2/
      rollout_0000000_attempt_<execution-uuid>/

It consumes the neutral runtime snapshot/outcome/event stream directly.  It
never reads legacy batch-audit tables and exposes no values back to selection.
"""

from __future__ import annotations

import math
import threading
import time
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, MutableMapping, Optional, Sequence, Set, Tuple

from .execution_evidence import (
    AllocationStepEvidence,
    ArchiveMembershipEvidence,
    AttemptEvidence,
    CandidateSnapshotEvidence,
    ChildAttemptEvidence,
    ComponentKind,
    EvidenceContractError,
    EvidenceManifest,
    EvidenceReference,
    EvidenceStatus,
    ExecutionEvidenceWriter,
    FeatureValue,
    ImmutableStateEvidence,
    ParentSelectionEvidence,
    RecordKind,
    RunEvidence,
    RuntimeEventEvidence,
    SelectionBatchEvidence,
    StateRole,
    StrategyComponent,
    TypedExtension,
)
from .execution_evidence_registry import ExecutionEvidenceRunRegistryWriter
from .parent_selection.contracts import DFT_HISTORY_OBSERVATION_POLICY
from .parent_selection.lambda_policy import (
    REVERSE_CENTERED_SIGMOID_V1_POLICY,
    LambdaContext,
    parse_lambda_policy_json,
    resolve_lambda,
)
from .parent_selection.allocation import PROBLEM_ROOT_ID, PROBLEM_ROOT_TOPOLOGY_POLICY, lineage_weighting_fields
from .parent_selection.quality.puct import (
    PUCT_QUALITY_TRANSFORMS, normalize_puct_scores, puct_normalization_from_transform,
)


def _strict_json(value: Any, *, path: str = "payload") -> Any:
    """Normalize common scalar containers without silently dropping fields."""

    if value is None or isinstance(value, (str, bool, int)):
        return value
    if isinstance(value, float):
        if math.isfinite(value):
            return value
        if math.isnan(value):
            return "nonfinite:nan"
        return "nonfinite:positive_infinity" if value > 0 else "nonfinite:negative_infinity"
    if isinstance(value, Mapping):
        if any(not isinstance(key, str) for key in value):
            raise EvidenceContractError(f"{path} contains a non-string key")
        return {
            key: _strict_json(item, path=f"{path}.{key}")
            for key, item in value.items()
        }
    if isinstance(value, (list, tuple)):
        return [_strict_json(item, path=f"{path}[]") for item in value]
    item = getattr(value, "item", None)
    if callable(item):
        return _strict_json(item(), path=path)
    raise EvidenceContractError(f"{path} contains unsupported value {type(value).__name__}")


def _optional_float(value: Any) -> Optional[float]:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    value = float(value)
    return value if math.isfinite(value) else None


def _required_float(value: Any, label: str) -> float:
    resolved = _optional_float(value)
    if resolved is None:
        raise EvidenceContractError(f"{label} must be finite")
    return resolved


def _float_matches(left: Any, right: Any) -> bool:
    left_value = _optional_float(left)
    right_value = _optional_float(right)
    return (
        left_value is not None
        and right_value is not None
        and math.isclose(left_value, right_value, rel_tol=1e-12, abs_tol=1e-12)
    )


def _feature_values(
    rows: Iterable[Mapping[str, Any]],
    *,
    value_key: str,
) -> Tuple[FeatureValue, ...]:
    return tuple(
        FeatureValue(
            feature_id=str(row["feature_id"]),
            value=_required_float(row.get(value_key), f"feature {row.get('feature_id')}"),
        )
        for row in rows
    )


def _covered_best_feature_values(
    rows: Iterable[Mapping[str, Any]],
    *,
    field: str,
) -> Tuple[FeatureValue, ...]:
    values: list[FeatureValue] = []
    for row in rows:
        if not isinstance(row, Mapping) or set(row) != {
            "feature_id",
            "covered_best",
        }:
            raise EvidenceContractError(f"{field} row is invalid")
        feature_id = row.get("feature_id")
        if not isinstance(feature_id, str) or not feature_id:
            raise EvidenceContractError(f"{field} feature_id is invalid")
        values.append(
            FeatureValue(
                feature_id=feature_id,
                value=_required_float(
                    row.get("covered_best"),
                    f"{field} feature {feature_id}",
                ),
            )
        )
    feature_ids = [value.feature_id for value in values]
    if len(feature_ids) != len(set(feature_ids)):
        raise EvidenceContractError(f"{field} contains duplicate feature ids")
    return tuple(values)


_SELECTION_ATTESTATION_KEYS = (
    "snapshot_schema_version",
    "allocation_type",
    "selector_schema_version",
    "selector_method_name",
    "dft_selected_slot_policy",
    "effective_lambda",
    "lambda_policy",
    "lambda_total_rollouts",
    "lambda_progress",
    "problem_root_id",
    "topology_policy",
    "formula_id",
    "resolved_r_target",
    "resolved_k",
    "frontier_prior_c",
    "history_cutoff_policy",
    "exact_match_key",
    "history_bundle_count",
    "history_observation_policy",
    "reference_child_reward_count",
    "reference_ready",
    "r_target_mismatch_bundle_count",
    "infra_excluded_bundle_count",
    "negative_no_finite_bundle_count",
    "utility_underflow_count",
    "warning_codes",
    "nonfinite_candidate_count",
)

_CANDIDATE_ATTESTATION_KEYS = (
    "value_sort_key",
    "prior_source",
    "prior_fallback_used",
    "quality_branch",
    "frontier_prior_reason",
    "exact_evidence_count",
    "exact_tail_mean",
    "allocation_feature_path",
)

_ALLOCATION_ATTESTATION_KEYS = ("selected",)

_PUCT_SELECTION_ATTESTATION_KEYS = (
    "snapshot_schema_version",
    "allocation_type",
    "selector_schema_version",
    "selector_method_name",
    "parent_selector",
    "formula_id",
    "resolved_k",
    "actual_selected_parent_count",
    "candidate_source_count",
    "candidate_pool_count",
    "candidate_pool_policy",
    "lineage_policy",
    "selection_shortfall_reason",
    "puct_c",
    "puct_T",
    "puct_scale_scope",
    "puct_scale_value",
    "q_formula_id",
    "prior_formula_id",
    "scale_formula_id",
    "score_formula_id",
    "sort_formula_id",
    "value_span_floor",
    "history_cutoff_policy",
)

_PUCT_CANDIDATE_ATTESTATION_KEYS = (
    "puct_q",
    "q_source",
    "puct_bonus",
    "puct_visit_count",
    "puct_m",
)

_PUCT_COVERAGE_ATTESTATION_KEYS = (
    "quality_transform", "effective_lambda", "lambda_policy", "lambda_total_rollouts",
    "lambda_progress", "problem_root_id", "topology_policy",
)

_CANONICAL_ALLOCATOR_IDS = {
    "ranked_topk": "canonical_dft.ranked_topk",
    "ranked_greedy_hard_lineage": "canonical_dft.hard_lineage_greedy",
    "max": "canonical_dft.shared_root_max",
}
_CANONICAL_SNAPSHOT_SCHEMAS = {
    "ranked_topk": "canonical_dft_execution_snapshot_v1",
    "ranked_greedy_hard_lineage": "canonical_dft_execution_snapshot_v1",
    "max": "canonical_dft_execution_snapshot_v2",
}

_CANONICAL_PUCT_ALLOCATORS = {
    "lc_puct": ("canonical_dft.shared_root_max", "max", "none"),
    "puct_no_lineage": (
        "canonical_puct.no_lineage_topk",
        "ranked_topk",
        "none",
    ),
    "puct_hard_lineage": (
        "canonical_puct.hard_lineage_greedy",
        "ranked_greedy_hard_lineage",
        "historical_self_ancestor_descendant_exclusion_v1",
    ),
}

_CANONICAL_PUCT_QUALITY_CONFIGURATION = {
    "q_formula_id": "canonical_puct.parent_best_child_else_state_value_v1",
    "prior_formula_id": "canonical_puct.ordinal_value_rank_prior_attested_ties_v1",
    "scale_formula_id": "canonical_puct.non_initial_value_span_floor_v1",
    "score_formula_id": "canonical_puct.q_plus_rank_prior_bonus_v1",
    "sort_formula_id": "canonical_puct.score_value_archive_order_v1",
    "value_span_floor": 1e-6,
    "m_update_semantics_id": (
        "tt.direct_parent_max_successful_child_value_failure_unchanged_v1"
    ),
    "visit_update_semantics_id": (
        "tt.parent_and_historical_ancestors_increment_on_success_or_failure_v1"
    ),
    "total_update_semantics_id": (
        "tt.total_count_increment_on_success_or_failure_v1"
    ),
}


def _canonical_allocator_type(run: RunEvidence) -> str:
    allocator = next(
        component
        for component in run.components
        if component.kind is ComponentKind.ALLOCATOR
    )
    allocation_type = allocator.configuration.get("allocation_type")
    if allocation_type not in _CANONICAL_ALLOCATOR_IDS:
        raise EvidenceContractError("canonical DFT allocation type is invalid")
    if (
        allocator.component_id != _CANONICAL_ALLOCATOR_IDS[allocation_type]
        or allocator.version not in ({"v1", "v2"} if allocation_type == "ranked_topk" else {"v1"})
        or run.configuration.get("allocation_type") != allocation_type
    ):
        raise EvidenceContractError(
            "canonical DFT allocator identity disagrees with allocation_type"
        )
    return str(allocation_type)


def _canonical_selector_family(run: RunEvidence) -> tuple[str, str]:
    """Return the method family and allocation type bound by run components."""

    quality = next(
        component
        for component in run.components
        if component.kind is ComponentKind.QUALITY_MODEL
    )
    if quality.component_id != "canonical_puct.rank_prior_visit_bonus":
        return "canonical_dft", _canonical_allocator_type(run)
    if quality.version != "v1":
        raise EvidenceContractError("canonical PUCT quality component version is invalid")
    parent_selector = run.configuration.get("parent_selector")
    expected = _CANONICAL_PUCT_ALLOCATORS.get(str(parent_selector))
    if expected is None:
        raise EvidenceContractError("canonical PUCT parent selector is invalid")
    allocator_id, allocation_type, lineage_policy = expected
    allocator = next(
        component
        for component in run.components
        if component.kind is ComponentKind.ALLOCATOR
    )
    if (
        allocator.component_id != allocator_id
        or allocator.version != "v1"
        or (parent_selector != "lc_puct" and dict(allocator.configuration)
        != {
            "allocation_type": allocation_type,
            "lineage_policy": lineage_policy,
            "trace_scope": "winner_only",
        })
        or run.configuration.get("selector_family") != "canonical_puct"
        or run.configuration.get("allocation_type") != allocation_type
    ):
        raise EvidenceContractError(
            "canonical PUCT allocator identity disagrees with its selector"
        )
    if parent_selector == "lc_puct":
        policy = parse_lambda_policy_json(allocator.configuration.get("lambda_policy_json"))
        # Extensions repeat the first segment's schedule across all later segments.
        prefixes = run.provenance.get("checkpoint_prefixes", ())
        expected_period = prefixes[0][0] if prefixes else None
        if policy.period != expected_period:
            raise EvidenceContractError("LC-PUCT lambda period disagrees with the checkpoint history")
        if (
            policy.type != REVERSE_CENTERED_SIGMOID_V1_POLICY
            or dict(allocator.configuration) != {
                "allocation_type": "max", "lc_lambda": None,
                "lambda_policy_json": allocator.configuration["lambda_policy_json"],
                **lineage_weighting_fields(allocator.configuration.get("lineage_weighting", "inverse_depth")),
            }
            or quality.configuration.get("quality_transform") not in PUCT_QUALITY_TRANSFORMS.values()
        ):
            raise EvidenceContractError("LC-PUCT coverage/quality configuration is invalid")
    return "canonical_puct", allocation_type

_PARENT_SELECTION_EXTENSION_KEYS = (
    "prompt_parent_value",
    "prompt_parent_raw_score",
    "prompt_parent_construction_hash",
    "prompt_parent_code_hash",
    "initial_state_refresh_applied",
    "prompt_snapshot_source",
    "quality_semantics",
    "history_cutoff_rollout_id",
)

_EVENT_PAYLOAD_KEYS = (
    "event_category",
    "event_reason",
    "event_stage",
    "buffer_entry_phase",
    "topk_update_semantics",
    "stats_update_source",
    "stats_update_applies_before_buffer_filter",
    "trigger_child_state_id",
    "buffer_size_before",
    "buffer_size_after",
    "max_buffer_size",
    "puct_T_before",
    "puct_T_after",
    "affected_visit_state_ids",
    "affected_visit_n_before_after",
    "affected_m_state_id",
    "m_before",
    "m_after",
    "subject_state_id",
    "subject_program_id",
    "subject_parent_state_id",
    "subject_root_state_id",
    "subject_depth",
    "subject_historical_depth",
    "subject_retained_depth",
    "subject_timestep",
    "subject_value",
    "subject_raw_score",
    "subject_construction_hash",
    "subject_construction_length",
    "subject_code_hash",
    "subject_dedup_key_type",
    "subject_dedup_key_hash",
    "subject_lineage_path_ids_root_to_self",
    "subject_retained_lineage_path_ids_root_to_self",
    "subject_lineage_path_source",
    "subject_lineage_truncated_by_retention",
)

_RESOURCE_CONTAINMENT_EVENT_KEYS = (
    "reason_code",
    "rollout_id",
    "outer_tasks_drained",
    "pending_group_count",
    "execution_scope_drained",
    "evaluation_executor_drained",
    "sglang_abort_succeeded",
    "sglang_abort_error",
    "drain_failure_reason",
    "scope_snapshot",
)


def _allowlisted_payload(
    row: Mapping[str, Any],
    keys: Sequence[str],
    *,
    path: str,
) -> Dict[str, Any]:
    return _strict_json({key: row.get(key) for key in keys}, path=path)


def _typed_observation(values: Mapping[str, Any], key: str) -> Dict[str, Any]:
    """Preserve missing, null, finite, non-finite, and typed-value states."""

    if key not in values:
        return {"state": "missing"}
    value = values[key]
    if value is None:
        return {"state": "null", "value": None}
    if not isinstance(value, (str, bool, int, float, Mapping, list, tuple)):
        item = getattr(value, "item", None)
        if callable(item):
            try:
                scalar = item()
            except (TypeError, ValueError):
                scalar = value
            if scalar is not value:
                return _typed_observation({key: scalar}, key)
    if isinstance(value, bool):
        return {"state": "boolean", "value": value}
    if isinstance(value, (int, float)):
        numeric = float(value)
        if math.isfinite(numeric):
            return {"state": "finite", "value": value}
        return {
            "state": "nonfinite",
            "value": _strict_json(numeric, path=f"metric.{key}"),
        }
    return {
        "state": "value",
        "value": _strict_json(value, path=f"metric.{key}"),
    }


_INVALID_ANALYSIS_METRIC_KEYS = frozenset(
    {
        "legacy_coverage_ratio",
        "paper_analysis_eligibility",
    }
)


def _typed_metric_payload(metrics: Mapping[str, Any]) -> Dict[str, Dict[str, Any]]:
    """Encode evaluator-owned metrics without producer-side analysis fields."""

    if any(not isinstance(key, str) for key in metrics):
        raise EvidenceContractError("evaluator metrics contain a non-string key")
    return {
        key: _typed_observation(metrics, key)
        for key in sorted(metrics)
        if key not in _INVALID_ANALYSIS_METRIC_KEYS
    }


def _failure_raw_score_semantics(family: Optional[str], profile: Optional[str]) -> str:
    text = f"{family or ''} {profile or ''}".lower()
    if "ahc" in text:
        return (
            "correctness_nonpositive_raw_score_null__"
            "ahc_executed_score_in_ahc_executed_raw_score"
        )
    return "correctness_nonpositive_raw_score_null"


def _state_code_storage_semantics(family: Optional[str], profile: Optional[str]) -> str:
    profile_key = str(profile or "")
    if profile_key in {
        "first_autocorrelation_inequality",
        "second_autocorrelation_inequality",
    }:
        return "ac_fenced_tt_state_code_executable_program_code"
    text = f"{family or ''} {profile or ''}".lower()
    for task in ("erdos", "circle", "denoising"):
        if task in text:
            return f"{task}_fenced_tt_state_code_executable_program_code"
    return "unfenced_tt_state_code_executable_program_code"


def build_canonical_dft_run_evidence(
    *,
    run_id: str,
    task_id: str,
    total_rollouts: int,
    allocation_type: str,
    dft_r_target: int,
    parent_batch_size: int,
    frontier_prior_c: float,
    lineage_weighting: str = "inverse_depth",
    lc_lambda: Optional[float],
    lambda_policy_json: Optional[str],
    family: Optional[str],
    profile: Optional[str],
    target_metric: Optional[str],
    raw_score_source: str,
    optimize_direction: str,
    baseline_semantics: str,
    model: Optional[str],
    provenance: Mapping[str, Any],
    topk_children: Optional[int] = None,
    max_buffer_size: Optional[int] = None,
    lineage_blocking: Optional[bool] = None,
    resume_sampler_state_loaded: Optional[bool] = None,
    load_time_topk_drop_count: Optional[int] = None,
    load_time_global_trim_drop_count: Optional[int] = None,
    database_migration_enabled: Optional[bool] = None,
    database_migration_rate: Optional[float] = None,
    database_migration_interval: Optional[int] = None,
    database_num_islands: Optional[int] = None,
) -> RunEvidence:
    """Build the stable five-component identity for the canonical DFT canary."""

    if lineage_weighting_fields(lineage_weighting) and allocation_type not in {"max"}:
        raise EvidenceContractError("lineage weighting requires a coverage allocator")

    try:
        allocator_id = _CANONICAL_ALLOCATOR_IDS[allocation_type]
    except KeyError as exc:
        raise EvidenceContractError(
            f"unsupported canonical DFT allocation type: {allocation_type!r}"
        ) from exc
    if allocation_type == "max" and (
        lc_lambda is not None
        or not isinstance(lambda_policy_json, str)
        or not lambda_policy_json.strip()
    ):
        raise EvidenceContractError(
            "canonical Max requires a lambda policy and rejects scalar lambda"
        )
    runtime_update_configuration = {
        "parent_batch_size": parent_batch_size,
        "topk_children": topk_children,
        "max_buffer_size": max_buffer_size,
        "lineage_blocking": lineage_blocking,
        "lineage_semantics_id": "tt.historical_and_retained_lineage_v1",
        "resume_sampler_state_loaded": resume_sampler_state_loaded,
        "load_time_topk_drop_count": load_time_topk_drop_count,
        "load_time_global_trim_drop_count": load_time_global_trim_drop_count,
        "database_migration_enabled": database_migration_enabled,
        "database_migration_rate": database_migration_rate,
        "database_migration_interval": database_migration_interval,
        "database_num_islands": database_num_islands,
        "dedup_semantics_id": (
            "tt.construction_json_else_code_sha256_attestation_v1"
        ),
        "topk_semantics_id": "tt.per_parent_value_desc_keep_k_on_flush_v1",
        "trim_semantics_id": (
            "tt.global_argsort_value_desc_keep_initials_preserve_order_v1"
        ),
        "metric_semantics_id": "tt.evaluator_metrics_typed_observation_v2",
        "state_semantics_id": "tt.archive_state_hash_attestation_v1",
        "timestep_semantics_id": "tt.parent_timestep_plus_one_depth_counter_v1",
        "value_semantics_id": "tt.raw_score_direction_normalized_internal_value_v1",
        "failure_raw_score_semantics": _failure_raw_score_semantics(
            family,
            profile,
        ),
        "state_code_storage_semantics": _state_code_storage_semantics(
            family,
            profile,
        ),
        "timestep_semantics": "parent_timestep_plus_one_depth_counter",
        "sampler_value_semantics": (
            "raw_score_if_maximize_else_negated_raw_score"
        ),
    }
    return RunEvidence(
        run_id=run_id,
        task_id=task_id or "unknown_task",
        total_rollouts=total_rollouts,
        components=(
            StrategyComponent(
                ComponentKind.CANDIDATE_SOURCE,
                "tt.retained_archive_snapshot",
                "v1",
                {"source_scope": "all_retained_archive_states"},
            ),
            StrategyComponent(
                ComponentKind.QUALITY_MODEL,
                "canonical_dft.two_branch_exact_mean",
                "v2",
                {
                    "r_target": dft_r_target,
                    "frontier_prior_c": frontier_prior_c,
                    "history_observation_policy": DFT_HISTORY_OBSERVATION_POLICY,
                },
            ),
            StrategyComponent(
                ComponentKind.POOL_POLICY,
                "canonical_dft.full_source",
                "v2",
                {"candidate_pool_policy": "full_source"},
            ),
            StrategyComponent(
                ComponentKind.ALLOCATOR,
                allocator_id,
                "v2" if allocation_type == "ranked_topk" else "v1",
                {
                    "allocation_type": allocation_type,
                    "lc_lambda": lc_lambda,
                    "lambda_policy_json": lambda_policy_json,
                    **lineage_weighting_fields(lineage_weighting),
                },
            ),
            StrategyComponent(
                ComponentKind.RUNTIME_UPDATE_POLICY,
                "tt.archive_update",
                "v2",
                runtime_update_configuration,
            ),
        ),
        configuration={
            "parent_selector": "dft",
            "allocation_type": allocation_type,
            "dft_r_target": dft_r_target,
            "parent_batch_size": parent_batch_size,
            "topk_children": topk_children,
            "max_buffer_size": max_buffer_size,
            "lineage_blocking": lineage_blocking,
            "resume_sampler_state_loaded": resume_sampler_state_loaded,
        },
        provenance=_strict_json(
            {
                "task": task_id,
                "family": family,
                "profile": profile,
                "target_metric": target_metric,
                "raw_score_source": raw_score_source,
                "optimize_direction": optimize_direction,
                "baseline_semantics": baseline_semantics,
                "model": model,
                **dict(provenance),
            },
            path="provenance",
        ),
        # A per-rollout canary artifact cannot truthfully infer the run start.
        started_at_unix_s=None,
        extensions=(
            TypedExtension(
                "tt.state_evidence_contract",
                "v2",
                {
                    "state_fact": "immutable_v2",
                    "archive_membership": "snapshot_scoped_v1",
                },
            ),
        ),
    )


def build_canonical_puct_run_evidence(
    *,
    run_id: str,
    task_id: str,
    total_rollouts: int,
    parent_selector: str,
    puct_c: float,
    parent_batch_size: int,
    family: Optional[str],
    profile: Optional[str],
    target_metric: Optional[str],
    raw_score_source: str,
    optimize_direction: str,
    baseline_semantics: str,
    model: Optional[str],
    provenance: Mapping[str, Any],
    lambda_policy_json: Optional[str] = None,
    lineage_weighting: str = "inverse_depth",
    puct_normalization: str = "minmax",
    topk_children: Optional[int] = None,
    max_buffer_size: Optional[int] = None,
    resume_sampler_state_loaded: Optional[bool] = None,
    load_time_topk_drop_count: Optional[int] = None,
    load_time_global_trim_drop_count: Optional[int] = None,
    database_migration_enabled: Optional[bool] = None,
    database_migration_rate: Optional[float] = None,
    database_migration_interval: Optional[int] = None,
    database_num_islands: Optional[int] = None,
) -> RunEvidence:
    """Build the stable five-component identity for baseline canonical PUCT."""

    if lineage_weighting_fields(lineage_weighting) and parent_selector != "lc_puct":
        raise EvidenceContractError("lineage weighting requires a coverage allocator")

    try:
        allocator_id, allocation_type, lineage_policy = (
            _CANONICAL_PUCT_ALLOCATORS[parent_selector]
        )
    except KeyError as exc:
        raise EvidenceContractError(
            f"unsupported canonical PUCT selector: {parent_selector!r}"
        ) from exc
    if (
        isinstance(puct_c, bool)
        or not isinstance(puct_c, (int, float))
        or not math.isfinite(float(puct_c))
        or float(puct_c) < 0.0
    ):
        raise EvidenceContractError("canonical PUCT puct_c must be finite and non-negative")
    puct_c = float(puct_c)
    lineage_blocking = parent_selector == "puct_hard_lineage"
    runtime_update_configuration = {
        "parent_batch_size": parent_batch_size,
        "topk_children": topk_children,
        "max_buffer_size": max_buffer_size,
        "lineage_blocking": lineage_blocking,
        "lineage_semantics_id": "tt.historical_and_retained_lineage_v1",
        "resume_sampler_state_loaded": resume_sampler_state_loaded,
        "load_time_topk_drop_count": load_time_topk_drop_count,
        "load_time_global_trim_drop_count": load_time_global_trim_drop_count,
        "database_migration_enabled": database_migration_enabled,
        "database_migration_rate": database_migration_rate,
        "database_migration_interval": database_migration_interval,
        "database_num_islands": database_num_islands,
        "dedup_semantics_id": (
            "tt.construction_json_else_code_sha256_attestation_v1"
        ),
        "topk_semantics_id": "tt.per_parent_value_desc_keep_k_on_flush_v1",
        "trim_semantics_id": (
            "tt.global_argsort_value_desc_keep_initials_preserve_order_v1"
        ),
        "metric_semantics_id": "tt.evaluator_metrics_typed_observation_v2",
        "state_semantics_id": "tt.archive_state_hash_attestation_v1",
        "timestep_semantics_id": "tt.parent_timestep_plus_one_depth_counter_v1",
        "value_semantics_id": "tt.raw_score_direction_normalized_internal_value_v1",
        "failure_raw_score_semantics": _failure_raw_score_semantics(
            family,
            profile,
        ),
        "state_code_storage_semantics": _state_code_storage_semantics(
            family,
            profile,
        ),
        "timestep_semantics": "parent_timestep_plus_one_depth_counter",
        "sampler_value_semantics": "raw_score_if_maximize_else_negated_raw_score",
    }
    quality_configuration = {
        "puct_c": puct_c,
        **_CANONICAL_PUCT_QUALITY_CONFIGURATION,
    }
    allocator_configuration = {
        "allocation_type": allocation_type,
        "lineage_policy": lineage_policy,
        "trace_scope": "winner_only",
    }
    if parent_selector == "lc_puct":
        policy = parse_lambda_policy_json(lambda_policy_json)
        if policy.type != REVERSE_CENTERED_SIGMOID_V1_POLICY:
            raise EvidenceContractError("LC-PUCT requires reverse_centered_sigmoid_v1")
        resolve_lambda(policy, LambdaContext(0, total_rollouts))
        if puct_normalization not in PUCT_QUALITY_TRANSFORMS:
            raise EvidenceContractError("LC-PUCT normalization must be rank or minmax")
        quality_configuration["quality_transform"] = PUCT_QUALITY_TRANSFORMS[puct_normalization]
        allocator_configuration = {
            "allocation_type": "max", "lc_lambda": None,
            "lambda_policy_json": lambda_policy_json,
            **lineage_weighting_fields(lineage_weighting),
        }
    elif lambda_policy_json is not None:
        raise EvidenceContractError("baseline PUCT cannot define a lambda policy")
    return RunEvidence(
        run_id=run_id,
        task_id=task_id or "unknown_task",
        total_rollouts=total_rollouts,
        components=(
            StrategyComponent(
                ComponentKind.CANDIDATE_SOURCE,
                "tt.retained_archive_snapshot",
                "v1",
                {"source_scope": "all_retained_archive_states"},
            ),
            StrategyComponent(
                ComponentKind.QUALITY_MODEL,
                "canonical_puct.rank_prior_visit_bonus",
                "v1",
                quality_configuration,
            ),
            StrategyComponent(
                ComponentKind.POOL_POLICY,
                "canonical_puct.full_source",
                "v1",
                {"candidate_pool_policy": "full_source"},
            ),
            StrategyComponent(
                ComponentKind.ALLOCATOR,
                allocator_id,
                "v1",
                allocator_configuration,
            ),
            StrategyComponent(
                ComponentKind.RUNTIME_UPDATE_POLICY,
                "tt.archive_update",
                "v2",
                runtime_update_configuration,
            ),
        ),
        configuration={
            "parent_selector": parent_selector,
            "selector_family": "canonical_puct",
            "allocation_type": allocation_type,
            "puct_c": puct_c,
            "parent_batch_size": parent_batch_size,
            "topk_children": topk_children,
            "max_buffer_size": max_buffer_size,
            "lineage_blocking": lineage_blocking,
            "resume_sampler_state_loaded": resume_sampler_state_loaded,
        },
        provenance=_strict_json(
            {
                "task": task_id,
                "family": family,
                "profile": profile,
                "target_metric": target_metric,
                "raw_score_source": raw_score_source,
                "optimize_direction": optimize_direction,
                "baseline_semantics": baseline_semantics,
                "model": model,
                **dict(provenance),
            },
            path="provenance",
        ),
        started_at_unix_s=None,
        extensions=(
            TypedExtension(
                "tt.state_evidence_contract",
                "v2",
                {
                    "state_fact": "immutable_v2",
                    "archive_membership": "snapshot_scoped_v1",
                },
            ),
        ),
    )


class TTExecutionEvidenceV2Attempt:
    """Translate one canonical TT rollout into a v2 artifact.

    ``state_ledger`` and ``insertion_indices`` are run-scoped dictionaries
    owned by the gym.  They preserve ancestry facts across per-rollout files
    without making the selector depend on evidence persistence.
    """

    def __init__(
        self,
        *,
        artifact_root: Path,
        run: RunEvidence,
        attempt_id: str,
        rollout_id: int,
        invocation_id: str,
        expected_rollouts_per_parent: int,
        requested_parent_batch_size: int,
        state_ledger: MutableMapping[str, Dict[str, Any]],
        insertion_indices: MutableMapping[str, int],
        resume_provenance: Optional[Mapping[str, Any]] = None,
    ) -> None:
        self.artifact_root = artifact_root
        self.attempt_id = attempt_id
        self.rollout_id = rollout_id
        self.expected_rollouts_per_parent = expected_rollouts_per_parent
        self.requested_parent_batch_size = requested_parent_batch_size
        self.state_ledger = state_ledger
        self.insertion_indices = insertion_indices
        # Each attempt emits its own history once. Subsequent child records only
        # need their new facts, including any facts whose write must be retried.
        self._pending_state_ids: Set[str] = set(state_ledger)
        self._next_insertion_ordinal = max(insertion_indices.values(), default=-1) + 1
        self.resume_provenance = dict(resume_provenance or {})
        self.selector_family, self.allocation_type = _canonical_selector_family(run)
        self.parent_selector = str(run.configuration.get("parent_selector") or "")
        quality_component = next(
            component for component in run.components
            if component.kind is ComponentKind.QUALITY_MODEL
        )
        self.history_observation_policy = quality_component.configuration.get(
            "history_observation_policy"
        )
        self.run_registry = ExecutionEvidenceRunRegistryWriter(
            artifact_root.parent,
            run,
        )
        attempt_started_at = time.time()
        registered_attempt = self.run_registry.begin_attempt(
            rollout_id=rollout_id,
            attempt_id=attempt_id,
            invocation_id=invocation_id,
            started_at_unix_s=attempt_started_at,
        )
        try:
            self.writer = ExecutionEvidenceWriter(artifact_root, run)
        except BaseException as exc:
            try:
                self.run_registry.finalize_attempt(
                    attempt_id,
                    status=EvidenceStatus.INCOMPLETE,
                    incomplete_reason=(
                        "attempt_leaf_initialization_failed: "
                        f"{type(exc).__name__}: {exc}"
                    ),
                )
            except Exception:
                pass
            raise
        self._lock = threading.RLock()
        self._emitted_state_ids: Set[str] = set()
        self._selection_batch_ids: Set[str] = set()
        self._candidate_ids: Dict[Tuple[str, str], str] = {}
        self._pending_selections: Dict[str, Dict[str, Any]] = {}
        self._emitted_selection_ids: Set[str] = set()
        self._child_attempt_ids: Set[str] = set()
        self._child_disposition_ids: Set[str] = set()
        self._event_index = 0
        self._finalized = False
        self.writer.write(
            AttemptEvidence(
                attempt_id=attempt_id,
                rollout_id=rollout_id,
                attempt_index=registered_attempt.attempt_index,
                invocation_id=invocation_id,
                extensions=(
                    TypedExtension(
                        "tt.attempt",
                        "v1",
                        {
                            "expected_rollouts_per_parent": expected_rollouts_per_parent,
                            "requested_parent_batch_size": requested_parent_batch_size,
                            "started_at_unix_s": attempt_started_at,
                        },
                    ),
                ) + (
                    (TypedExtension("tt.resume", "v1", _strict_json(self.resume_provenance)),)
                    if self.resume_provenance else ()
                ),
            )
        )

    @property
    def finalized(self) -> bool:
        return self._finalized

    @staticmethod
    def artifact_path(output_root: str, rollout_id: int, attempt_id: str) -> Path:
        return (
            Path(output_root)
            / "records"
            / "execution_evidence_v2"
            / f"rollout_{rollout_id:07d}_attempt_{attempt_id}"
        )

    def _state_record(self, row: Mapping[str, Any]) -> ImmutableStateEvidence:
        state_id = str(row["state_id"])
        is_initial = bool(row.get("is_initial_state"))
        restored = bool(row.get("restored_from_checkpoint"))
        if state_id not in self.insertion_indices:
            if is_initial and not restored:
                self.insertion_indices[state_id] = int(row["archive_index_current"])
                self._next_insertion_ordinal = max(
                    self._next_insertion_ordinal, self.insertion_indices[state_id] + 1
                )
            else:
                raise EvidenceContractError(
                    "fresh-only execution-evidence v2 lacks exact insertion provenance for "
                    f"state {state_id!r}; resumed/mid-run activation is unsupported"
                )
        origin_id = row.get("origin_child_attempt_id")
        if isinstance(origin_id, str) and origin_id:
            origin_scope = (
                "local_attempt"
                if origin_id in self._child_attempt_ids
                else "prior_attempt"
            )
        else:
            origin_id = None
            origin_scope = "unavailable"
        role = (
            StateRole.BOOTSTRAP
            if is_initial
            else StateRole.RESTORED
            if restored
            else StateRole.GENERATED
        )
        extension_payload = {
            key: row.get(key)
            for key in (
                "program_id",
                "timestep",
                "state_value",
                "raw_score",
                "parent_values",
                "construction_hash",
                "construction_length",
                "code_hash",
                "dedup_key_type",
                "dedup_key_hash",
                "created_at_unix_s",
                "restored_from_checkpoint",
            )
        }
        return ImmutableStateEvidence(
            state_id=state_id,
            role=role,
            historical_parent_state_id=row.get("historical_parent_state_id"),
            historical_depth=int(row["historical_depth"]),
            historical_path_source=str(row.get("historical_path_source") or "runtime.unknown"),
            origin_child_attempt_id=origin_id,
            origin_child_attempt_scope=origin_scope,
            insertion_ordinal=self.insertion_indices[state_id],
            extensions=(
                TypedExtension(
                    "tt.state",
                    "v2",
                    _strict_json(extension_payload, path="tt.state"),
                ),
            ),
        )

    def _record_archive_memberships(
        self,
        *,
        snapshot_id: str,
        snapshot_phase: str,
        current_rows: Sequence[Mapping[str, Any]],
        include_absent_ledger_states: bool,
    ) -> None:
        current = {str(row["state_id"]): dict(row) for row in current_rows}
        state_ids = (
            sorted(
                self.state_ledger,
                key=lambda state_id: (self.insertion_indices[state_id], state_id),
            )
            if include_absent_ledger_states
            else [str(row["state_id"]) for row in current_rows]
        )
        for state_id in state_ids:
            row = current.get(state_id)
            present = row is not None
            self.writer.write(
                ArchiveMembershipEvidence(
                    archive_membership_id=(
                        f"{snapshot_id}:archive_membership:{state_id}"
                    ),
                    attempt_id=self.attempt_id,
                    snapshot_id=snapshot_id,
                    snapshot_phase=snapshot_phase,
                    state_id=state_id,
                    present=present,
                    archive_index_current=(
                        int(row["archive_index_current"])
                        if row is not None
                        else None
                    ),
                    retained_parent_state_id=(
                        row.get("retained_parent_state_id")
                        if row is not None
                        else None
                    ),
                    retained_depth=(
                        int(row["retained_depth"])
                        if row is not None
                        else None
                    ),
                    retained_path_source=(
                        str(
                            row.get("retained_path_source")
                            or "runtime.archive_snapshot"
                        )
                        if row is not None
                        else None
                    ),
                    retention_truncated=(
                        bool(row.get("retention_truncated"))
                        if row is not None
                        else None
                    ),
                    extensions=(
                        TypedExtension(
                            "tt.archive_membership",
                            "v1",
                            {"membership_semantics": "snapshot_exact"},
                        ),
                    ),
                )
            )

    def sync_states(self, rows: Sequence[Mapping[str, Any]]) -> None:
        with self._lock:
            for raw_row in rows:
                state_id = str(raw_row["state_id"])
                row = dict(raw_row)
                if self.resume_provenance:
                    # Loading a sampler is an invocation fact. It must not turn
                    # an existing generated state into a different immutable role.
                    prior = self.state_ledger.get(state_id, {})
                    row["restored_from_checkpoint"] = prior.get("restored_from_checkpoint", False)
                self.state_ledger[state_id] = row
                if state_id not in self._emitted_state_ids:
                    self._pending_state_ids.add(state_id)
            ordered = sorted(
                (self.state_ledger[state_id] for state_id in self._pending_state_ids),
                key=lambda row: (
                    self.insertion_indices.get(str(row["state_id"]), 1 << 62),
                    str(row["state_id"]),
                ),
            )
            for row in ordered:
                state_id = str(row["state_id"])
                self.writer.write(self._state_record(row))
                self._emitted_state_ids.add(state_id)
                self._pending_state_ids.remove(state_id)

    def _record_canonical_puct_selection(
        self,
        *,
        execution_context: Mapping[str, Any],
        snapshot: Mapping[str, Any],
        state_rows: Sequence[Mapping[str, Any]],
    ) -> None:
        metadata = snapshot.get("strategy_attestation")
        if not isinstance(metadata, Mapping):
            raise EvidenceContractError("compact PUCT snapshot lacks strategy_attestation")
        coverage = self.parent_selector == "lc_puct"
        attestation_keys = _PUCT_SELECTION_ATTESTATION_KEYS + (
            _PUCT_COVERAGE_ATTESTATION_KEYS if coverage else ()
        )
        if set(metadata) != set(attestation_keys):
            raise EvidenceContractError("canonical PUCT selection attestation fields are invalid")
        expected_selector = self.parent_selector
        expected_allocator = _CANONICAL_PUCT_ALLOCATORS.get(expected_selector)
        if expected_allocator is None:
            raise EvidenceContractError("canonical PUCT run has an invalid parent selector")
        _allocator_id, expected_allocation_type, expected_lineage_policy = (
            expected_allocator
        )
        expected_selector_schema = (
            "lc_puct_selector_v1" if coverage else "puct_hard_lineage_selector_v1"
            if expected_selector == "puct_hard_lineage"
            else "puct_no_lineage_selector_v1"
        )
        if (
            snapshot.get("snapshot_schema_version")
            != "canonical_puct_execution_snapshot_v1"
            or metadata.get("snapshot_schema_version")
            != "canonical_puct_execution_snapshot_v1"
            or metadata.get("allocation_type") != expected_allocation_type
            or metadata.get("selector_schema_version") != expected_selector_schema
            or metadata.get("selector_method_name") != ("LC-PUCT" if coverage else "PUCT")
            or metadata.get("parent_selector") != expected_selector
            or metadata.get("formula_id")
            != "canonical_puct_rank_prior_visit_bonus_v1"
            or metadata.get("candidate_pool_policy") != "full_source"
            or metadata.get("lineage_policy") != expected_lineage_policy
            or metadata.get("history_cutoff_policy") != "previous_rollouts_only"
            or metadata.get("q_formula_id")
            != "canonical_puct.parent_best_child_else_state_value_v1"
            or metadata.get("prior_formula_id")
            != "canonical_puct.ordinal_value_rank_prior_attested_ties_v1"
            or metadata.get("scale_formula_id")
            != "canonical_puct.non_initial_value_span_floor_v1"
            or metadata.get("score_formula_id")
            != "canonical_puct.q_plus_rank_prior_bonus_v1"
            or metadata.get("sort_formula_id")
            != "canonical_puct.score_value_archive_order_v1"
            or not _float_matches(metadata.get("value_span_floor"), 1e-6)
        ):
            raise EvidenceContractError(
                "canonical PUCT snapshot identity disagrees with its run"
            )
        run_puct_c = self.writer.run.configuration.get("puct_c")
        if not _float_matches(metadata.get("puct_c"), run_puct_c):
            raise EvidenceContractError("canonical PUCT snapshot puct_c disagrees with run")
        if coverage:
            allocator = next(c for c in self.writer.run.components if c.kind is ComponentKind.ALLOCATOR)
            quality = next(c for c in self.writer.run.components if c.kind is ComponentKind.QUALITY_MODEL)
            quality_transform = quality.configuration["quality_transform"]
            normalization = puct_normalization_from_transform(quality_transform)
            policy = parse_lambda_policy_json(allocator.configuration["lambda_policy_json"])
            resolution = resolve_lambda(policy, LambdaContext(self.rollout_id, self.writer.run.total_rollouts))
            if (
                metadata.get("lambda_policy") != policy.semantic_object()
                or metadata.get("lambda_total_rollouts") != self.writer.run.total_rollouts
                or not _float_matches(metadata.get("effective_lambda"), resolution.value)
                or not _float_matches(metadata.get("lambda_progress"), resolution.progress)
                or metadata.get("quality_transform") != quality_transform
                or metadata.get("problem_root_id") != PROBLEM_ROOT_ID
                or metadata.get("topology_policy") != PROBLEM_ROOT_TOPOLOGY_POLICY
            ):
                raise EvidenceContractError("LC-PUCT snapshot coverage policy disagrees with run")

        batch_id = str(execution_context["selection_batch_id"])
        candidate_snapshots = list(snapshot.get("candidate_snapshots") or [])
        parent_selections = list(snapshot.get("parent_selections") or [])
        allocation_steps = list(snapshot.get("allocation_steps") or [])
        if (
            metadata.get("resolved_k")
            != int(execution_context["requested_parent_batch_size"])
            or metadata.get("candidate_source_count") != len(candidate_snapshots)
            or metadata.get("candidate_pool_count") != len(candidate_snapshots)
            or metadata.get("actual_selected_parent_count")
            != len(parent_selections)
            or len(allocation_steps) != (
                sum(len(candidate_snapshots) - slot for slot in range(len(parent_selections)))
                if coverage else len(parent_selections)
            )
        ):
            raise EvidenceContractError("canonical PUCT snapshot counts are inconsistent")
        selected_count = len(parent_selections)
        candidate_count = len(candidate_snapshots)
        requested_count = int(execution_context["requested_parent_batch_size"])
        expected_shortfall_reason = (
            None
            if selected_count >= requested_count
            else "lineage_exhausted"
            if expected_selector == "puct_hard_lineage"
            and selected_count < min(requested_count, candidate_count)
            else "candidate_pool_exhausted"
        )
        if metadata.get("selection_shortfall_reason") != expected_shortfall_reason:
            raise EvidenceContractError(
                "canonical PUCT selection shortfall reason is inconsistent"
            )

        self._selection_batch_ids.add(batch_id)
        self.sync_states(state_rows)
        self._record_archive_memberships(
            snapshot_id=batch_id,
            snapshot_phase="selection_input",
            current_rows=state_rows,
            include_absent_ledger_states=False,
        )
        self.writer.write(
            SelectionBatchEvidence(
                selection_batch_id=batch_id,
                attempt_id=self.attempt_id,
                call_index=int(execution_context["selection_call_index"]),
                requested_parent_count=int(
                    execution_context["requested_parent_batch_size"]
                ),
                sampling_count=int(execution_context["expected_rollouts_per_parent"]),
                attestations=(
                    TypedExtension(
                        "canonical_puct.selection_batch",
                        "v1",
                        _allowlisted_payload(
                            metadata,
                            attestation_keys,
                            path="canonical_puct.selection_batch",
                        ),
                    ),
                ),
            )
        )

        expected_qualities = (
            normalize_puct_scores([row["puct_score"] for row in candidate_snapshots], normalization)
            if coverage else ()
        )
        for index, row in enumerate(candidate_snapshots):
            if coverage and (
                not _float_matches(row.get("quality_score"), expected_qualities[index])
                or row.get("pool_rank") != row.get("quality_rank")
                or not _float_matches(row.get("puct_score"), row["puct_q"] + row["puct_bonus"])
            ):
                raise EvidenceContractError(f"LC-PUCT full-source {normalization} quality is invalid")
            state_id = str(row["state_id"])
            candidate_id = f"{batch_id}:candidate:{state_id}"
            self._candidate_ids[(batch_id, state_id)] = candidate_id
            self.writer.write(
                CandidateSnapshotEvidence(
                    candidate_snapshot_id=candidate_id,
                    selection_batch_id=batch_id,
                    state_id=state_id,
                    archive_index=int(row["archive_index"]),
                    state_value=_required_float(row.get("state_value"), "state_value"),
                    ranking_depth=int(row["ranking_depth"]),
                    quality_score=_required_float(
                        row.get("quality_score"),
                        "quality_score",
                    ),
                    quality_rank=int(row["quality_rank"]),
                    pool_rank=int(row["pool_rank"]),
                    quality_tie_group_size=int(row["quality_tie_group_size"]),
                    prior_score=_required_float(row.get("prior_score"), "prior_score"),
                    allocation_features=_feature_values(row.get("allocation_features") or [], value_key="weight"),
                    attestations=(
                        TypedExtension(
                            "canonical_puct.candidate",
                            "v1",
                            _allowlisted_payload(
                                row,
                                _PUCT_CANDIDATE_ATTESTATION_KEYS + (("puct_score",) if coverage else ()),
                                path="canonical_puct.candidate",
                            ),
                        ),
                    ),
                )
            )

        if coverage:
            self._record_allocation_steps(batch_id, allocation_steps)
        for row in ([] if coverage else allocation_steps):
            state_id = str(row["state_id"])
            slot = int(row["slot"])
            if (
                row.get("selected") is not True
                or row.get("marginal_gain") is not None
                or row.get("residual_before", ()) not in ([], ())
                or row.get("residual_after", ()) not in ([], ())
                or int(row.get("slot_rank", 0)) != 1
            ):
                raise EvidenceContractError(
                    "canonical PUCT winner-only allocation step is invalid"
                )
            candidate_id = self._candidate_ids[(batch_id, state_id)]
            self.writer.write(
                AllocationStepEvidence(
                    allocation_step_id=f"{batch_id}:slot_{slot}:winner:{state_id}",
                    selection_batch_id=batch_id,
                    slot=slot,
                    candidate_snapshot_id=candidate_id,
                    marginal_gain=None,
                    allocation_score=_required_float(
                        row.get("allocation_score"),
                        "allocation_score",
                    ),
                    slot_rank=1,
                    residual_before=(),
                    residual_after=(),
                    attestations=(
                        TypedExtension(
                            "canonical_puct.allocation_step",
                            "v1",
                            {"selected": True},
                        ),
                    ),
                )
            )
        for row in parent_selections:
            parent_selection_id = str(row["parent_selection_id"])
            self._pending_selections[parent_selection_id] = dict(row)

    def record_selection(
        self,
        *,
        execution_context: Mapping[str, Any],
        snapshot: Mapping[str, Any],
        state_rows: Sequence[Mapping[str, Any]],
    ) -> None:
        with self._lock:
            if self.selector_family == "canonical_puct":
                self._record_canonical_puct_selection(
                    execution_context=execution_context,
                    snapshot=snapshot,
                    state_rows=state_rows,
                )
                return
            metadata = snapshot.get("strategy_attestation")
            if not isinstance(metadata, Mapping):
                raise EvidenceContractError("compact snapshot lacks strategy_attestation")
            if metadata.get("history_observation_policy") != self.history_observation_policy:
                raise EvidenceContractError(
                    "canonical DFT snapshot history observation policy disagrees with its run"
                )
            expected_snapshot_schema = _CANONICAL_SNAPSHOT_SCHEMAS[
                self.allocation_type
            ]
            if (
                snapshot.get("snapshot_schema_version") != expected_snapshot_schema
                or metadata.get("snapshot_schema_version")
                != expected_snapshot_schema
                or metadata.get("allocation_type") != self.allocation_type
            ):
                raise EvidenceContractError(
                    "canonical DFT snapshot schema/allocation pairing is invalid"
                )
            batch_id = str(execution_context["selection_batch_id"])
            self._selection_batch_ids.add(batch_id)
            self.sync_states(state_rows)
            self._record_archive_memberships(
                snapshot_id=batch_id,
                snapshot_phase="selection_input",
                current_rows=state_rows,
                include_absent_ledger_states=False,
            )
            self.writer.write(
                SelectionBatchEvidence(
                    selection_batch_id=batch_id,
                    attempt_id=self.attempt_id,
                    call_index=int(execution_context["selection_call_index"]),
                    requested_parent_count=int(execution_context["requested_parent_batch_size"]),
                    sampling_count=int(execution_context["expected_rollouts_per_parent"]),
                    attestations=(
                        TypedExtension(
                            "canonical_dft.selection_batch",
                            "v1",
                            _allowlisted_payload(
                                metadata,
                                _SELECTION_ATTESTATION_KEYS,
                                path="canonical_dft.selection_batch",
                            ),
                        ),
                    ),
                )
            )
            candidate_snapshots = list(snapshot.get("candidate_snapshots") or [])
            for row in candidate_snapshots:
                state_id = str(row["state_id"])
                candidate_id = f"{batch_id}:candidate:{state_id}"
                self._candidate_ids[(batch_id, state_id)] = candidate_id
                phi_rows = list(row.get("allocation_features") or [])
                self.writer.write(
                    CandidateSnapshotEvidence(
                        candidate_snapshot_id=candidate_id,
                        selection_batch_id=batch_id,
                        state_id=state_id,
                        archive_index=int(row["archive_index"]),
                        state_value=_optional_float(row.get("state_value")),
                        ranking_depth=int(row["ranking_depth"]),
                        quality_score=_required_float(
                            row.get("quality_score"),
                            "quality_score",
                        ),
                        quality_rank=int(row["quality_rank"]),
                        pool_rank=(
                            int(row["pool_rank"])
                            if row.get("pool_rank") is not None
                            else None
                        ),
                        quality_tie_group_size=int(row["quality_tie_group_size"]),
                        prior_score=_optional_float(row.get("prior_score")),
                        allocation_features=_feature_values(phi_rows, value_key="weight"),
                        attestations=(
                            TypedExtension(
                                "canonical_dft.candidate",
                                "v2",
                                _allowlisted_payload(
                                    row,
                                    _CANDIDATE_ATTESTATION_KEYS,
                                    path="canonical_dft.candidate",
                                ),
                            ),
                        ),
                    )
                )
            self._record_allocation_steps(batch_id, snapshot.get("allocation_steps") or [])
            for row in list(snapshot.get("parent_selections") or []):
                parent_selection_id = str(row["parent_selection_id"])
                self._pending_selections[parent_selection_id] = dict(row)

    def _record_allocation_steps(self, batch_id: str, rows: Sequence[Mapping[str, Any]]) -> None:
        for row in rows:
            state_id = str(row["state_id"])
            candidate_id = self._candidate_ids[(batch_id, state_id)]
            slot = int(row["slot"])
            slot_rank = int(row["slot_rank"])
            selected = row.get("selected")
            if not isinstance(selected, bool):
                raise EvidenceContractError(
                    "allocation-step selected attestation must be boolean"
                )
            if any(
                row.get(field, ()) not in ([], ())
                for field in ("residual_before", "residual_after")
            ):
                raise EvidenceContractError(
                    "allocation steps cannot contain residual state"
                )
            covered_best_before_rows = list(
                row.get("covered_best_before") or []
            )
            covered_best_after_rows = list(
                row.get("covered_best_after") or []
            )
            extra_attestations: Tuple[TypedExtension, ...] = ()
            if self.allocation_type == "max":
                if selected:
                    if not covered_best_before_rows or not covered_best_after_rows:
                        raise EvidenceContractError(
                            "selected canonical Max step requires covered-best state"
                        )
                elif covered_best_before_rows or covered_best_after_rows:
                    raise EvidenceContractError(
                        "non-winning canonical Max step cannot contain covered-best state"
                    )
                before_values = _covered_best_feature_values(
                    covered_best_before_rows,
                    field="covered_best_before",
                )
                after_values = _covered_best_feature_values(
                    covered_best_after_rows,
                    field="covered_best_after",
                )
                if tuple(value.feature_id for value in before_values) != tuple(
                    value.feature_id for value in after_values
                ):
                    raise EvidenceContractError(
                        "canonical Max covered-best feature order changed across update"
                    )
                if any(
                    after.value < before.value
                    for before, after in zip(before_values, after_values)
                ):
                    raise EvidenceContractError(
                        "canonical Max covered-best state decreased"
                    )
                extra_attestations = (
                    TypedExtension(
                        "canonical_dft.max_allocation_step",
                        "v1",
                        {
                            "state_semantics": "covered_best",
                            "covered_best_before": [
                                {
                                    "feature_id": value.feature_id,
                                    "covered_best": value.value,
                                }
                                for value in before_values
                            ],
                            "covered_best_after": [
                                {
                                    "feature_id": value.feature_id,
                                    "covered_best": value.value,
                                }
                                for value in after_values
                            ],
                        },
                    ),
                )
            elif covered_best_before_rows or covered_best_after_rows:
                raise EvidenceContractError(
                    "non-Max allocation steps cannot contain covered-best state"
                )
            self.writer.write(
                AllocationStepEvidence(
                    allocation_step_id=(
                        f"{batch_id}:slot_{slot}:rank_{slot_rank}:{state_id}"
                    ),
                    selection_batch_id=batch_id,
                    slot=slot,
                    candidate_snapshot_id=candidate_id,
                    marginal_gain=_optional_float(row.get("marginal_gain")),
                    allocation_score=_required_float(
                        row.get("allocation_score"),
                        "allocation_score",
                    ),
                    slot_rank=slot_rank,
                    # V2 stores these fields even though current allocators
                    # have no residual state in their internal trace.
                    residual_before=(),
                    residual_after=(),
                    attestations=(
                        TypedExtension(
                            f"{self.selector_family}.allocation_step",
                            "v1",
                            _allowlisted_payload(
                                row,
                                _ALLOCATION_ATTESTATION_KEYS,
                                path=f"{self.selector_family}.allocation_step",
                            ),
                        ),
                        *extra_attestations,
                    ),
                )
            )

    def record_parent_selection_status(
        self,
        parent_selection_id: Optional[str],
        status: str,
        reason: Optional[str] = None,
    ) -> None:
        if not parent_selection_id:
            return
        with self._lock:
            if parent_selection_id in self._emitted_selection_ids:
                return
            row = self._pending_selections.get(parent_selection_id)
            if row is None:
                raise EvidenceContractError(
                    f"unknown parent selection {parent_selection_id!r}"
                )
            row = dict(row)
            row["selection_status"] = status
            row["selection_status_reason"] = reason
            batch_id = str(row["selection_batch_id"])
            state_id = str(row["state_id"])
            self.writer.write(
                ParentSelectionEvidence(
                    parent_selection_id=parent_selection_id,
                    selection_batch_id=batch_id,
                    slot=int(row["slot"]),
                    candidate_snapshot_id=self._candidate_ids[(batch_id, state_id)],
                    selection_status=status,
                    selection_status_reason=reason,
                    extensions=(
                        TypedExtension(
                            (
                                "tt.parent_prompt_snapshot"
                                if self.selector_family == "canonical_puct"
                                else "canonical_dft.parent_selection"
                            ),
                            "v1",
                            _allowlisted_payload(
                                row,
                                _PARENT_SELECTION_EXTENSION_KEYS,
                                path=(
                                    "tt.parent_prompt_snapshot"
                                    if self.selector_family == "canonical_puct"
                                    else "canonical_dft.parent_selection"
                                ),
                            ),
                        ),
                    ),
                )
            )
            self._emitted_selection_ids.add(parent_selection_id)

    def record_events(self, events: Iterable[Mapping[str, Any]]) -> None:
        with self._lock:
            for event in events:
                state_id = event.get("subject_state_id")
                if (
                    event.get("event_category") == "inserted"
                    and isinstance(state_id, str)
                ):
                    if state_id not in self.insertion_indices:
                        self.insertion_indices[state_id] = self._next_insertion_ordinal
                        self._next_insertion_ordinal += 1
                causal: List[EvidenceReference] = []
                selection_batch_id = event.get("selection_batch_id")
                parent_selection_id = event.get("parent_selection_id")
                child_attempt_id = event.get("child_attempt_id")
                if (
                    isinstance(selection_batch_id, str)
                    and selection_batch_id in self._selection_batch_ids
                ):
                    causal.append(
                        EvidenceReference(
                            RecordKind.SELECTION_BATCH,
                            selection_batch_id,
                        )
                    )
                if isinstance(parent_selection_id, str) and (
                    parent_selection_id in self._pending_selections
                    or parent_selection_id in self._emitted_selection_ids
                ):
                    causal.append(
                        EvidenceReference(
                            RecordKind.PARENT_SELECTION,
                            parent_selection_id,
                        )
                    )
                if isinstance(child_attempt_id, str) and child_attempt_id:
                    causal.append(
                        EvidenceReference(RecordKind.CHILD_ATTEMPT, child_attempt_id)
                    )
                subject: List[EvidenceReference] = []
                if isinstance(state_id, str) and (
                    state_id in self.state_ledger
                    or state_id in self.insertion_indices
                ):
                    subject.append(EvidenceReference(RecordKind.STATE, state_id))
                subject_batch_id = event.get("subject_selection_batch_id")
                subject_parent_id = event.get("subject_parent_selection_id")
                subject_child_id = event.get("subject_child_attempt_id")
                subject_batch_local = (
                    isinstance(subject_batch_id, str)
                    and subject_batch_id in self._selection_batch_ids
                )
                subject_parent_local = (
                    isinstance(subject_parent_id, str)
                    and (
                        subject_parent_id in self._pending_selections
                        or subject_parent_id in self._emitted_selection_ids
                    )
                )
                subject_child_local = (
                    isinstance(subject_child_id, str)
                    and (
                        subject_child_id in self._child_attempt_ids
                        or subject_child_id == child_attempt_id
                    )
                )
                if subject_batch_local:
                    subject.append(
                        EvidenceReference(
                            RecordKind.SELECTION_BATCH,
                            str(subject_batch_id),
                        )
                    )
                if subject_parent_local:
                    subject.append(
                        EvidenceReference(
                            RecordKind.PARENT_SELECTION,
                            str(subject_parent_id),
                        )
                    )
                if subject_child_local:
                    subject.append(
                        EvidenceReference(
                            RecordKind.CHILD_ATTEMPT,
                            str(subject_child_id),
                        )
                    )
                causal = list(dict.fromkeys(causal))
                subject = list(dict.fromkeys(subject))
                event_index = self._event_index
                self._event_index += 1
                event_type = str(event.get("event_category") or "runtime_event").lower()
                payload = _allowlisted_payload(
                    event,
                    _EVENT_PAYLOAD_KEYS,
                    path="tt.runtime_event",
                )
                payload.update(
                    {
                        "subject_origin_selection_batch_id": subject_batch_id,
                        "subject_origin_selection_batch_scope": (
                            "local_attempt"
                            if subject_batch_local
                            else "prior_attempt"
                            if isinstance(subject_batch_id, str) and subject_batch_id
                            else "unavailable"
                        ),
                        "subject_origin_parent_selection_id": subject_parent_id,
                        "subject_origin_parent_selection_scope": (
                            "local_attempt"
                            if subject_parent_local
                            else "prior_attempt"
                            if isinstance(subject_parent_id, str) and subject_parent_id
                            else "unavailable"
                        ),
                        "subject_origin_child_attempt_id": subject_child_id,
                        "subject_origin_child_attempt_scope": (
                            "local_attempt"
                            if subject_child_local
                            else "prior_attempt"
                            if isinstance(subject_child_id, str) and subject_child_id
                            else "unavailable"
                        ),
                    }
                )
                extensions = [
                    TypedExtension(
                        "tt.runtime_event",
                        "v1",
                        _strict_json(payload, path="tt.runtime_event"),
                    )
                ]
                if event_type == "resource_containment_terminal":
                    extensions.append(
                        TypedExtension(
                            "tt.resource_containment",
                            "v1",
                            _allowlisted_payload(
                                event,
                                _RESOURCE_CONTAINMENT_EVENT_KEYS,
                                path="tt.resource_containment",
                            ),
                        )
                    )
                self.writer.write(
                    RuntimeEventEvidence(
                        runtime_event_id=f"{self.attempt_id}:event:{event_index}",
                        attempt_id=self.attempt_id,
                        event_index=event_index,
                        event_type=event_type,
                        event_version="v1",
                        occurred_at_unix_s=None,
                        causal_references=tuple(causal),
                        subject_references=tuple(subject),
                        payload={},
                        extensions=tuple(extensions),
                    )
                )

    def record_child(
        self,
        *,
        tt_context: Mapping[str, Any],
        child_program_id: Optional[str],
        child_metrics: Mapping[str, Any],
        outcome: Optional[str],
        generated_state_id: Optional[str],
        evaluation_status: str,
        infrastructure_status: str,
        error_type: Optional[str],
        state_rows: Sequence[Mapping[str, Any]],
        generated_state_row: Optional[Mapping[str, Any]] = None,
        proposed_state_row: Optional[Mapping[str, Any]] = None,
        infra_error_phase: Optional[str] = None,
        timeout: Optional[bool] = None,
        update_status: Optional[str] = None,
        rejection_reason: Optional[str] = None,
        entered_parent_buffer: Optional[bool] = None,
    ) -> None:
        with self._lock:
            child_attempt_id = tt_context.get("child_attempt_id")
            if not isinstance(child_attempt_id, str) or not child_attempt_id:
                raise EvidenceContractError("child outcome is missing child_attempt_id")
            if child_attempt_id in self._child_attempt_ids:
                raise EvidenceContractError(f"duplicate child outcome {child_attempt_id!r}")
            self._child_attempt_ids.add(child_attempt_id)
            parent_selection_id = tt_context.get("parent_selection_id")
            if isinstance(parent_selection_id, str) and parent_selection_id:
                self.record_parent_selection_status(parent_selection_id, "realized")
            merged_state_rows = {
                str(row["state_id"]): row for row in state_rows
            }
            if generated_state_row is not None:
                merged_state_rows[str(generated_state_row["state_id"])] = (
                    generated_state_row
                )
            self.sync_states(list(merged_state_rows.values()))
            correctness = child_metrics.get("correctness")
            if correctness is not None and not isinstance(correctness, bool):
                numeric = _optional_float(correctness)
                correctness = None if numeric is None else numeric > 0.0
            proposal_payload = {
                key: proposed_state_row.get(key)
                for key in (
                    "state_id",
                    "program_id",
                    "historical_parent_state_id",
                    "historical_depth",
                    "historical_path_source",
                    "timestep",
                    "state_value",
                    "raw_score",
                    "construction_hash",
                    "construction_length",
                    "code_hash",
                    "dedup_key_type",
                    "dedup_key_hash",
                )
            } if proposed_state_row is not None else None
            typed_extension_payload = {
                "child_program_id": child_program_id,
                "evaluation_metrics": _typed_metric_payload(child_metrics),
                "numeric_correctness": _typed_observation(
                    child_metrics,
                    "correctness",
                ),
                "operational": {
                    "evaluation_status": evaluation_status,
                    "infrastructure_status": infrastructure_status,
                    "infra_error_phase": _typed_observation(
                        {"infra_error_phase": infra_error_phase},
                        "infra_error_phase",
                    ),
                    "error_type": _typed_observation(
                        {"error_type": error_type},
                        "error_type",
                    ),
                    "timeout": _typed_observation(
                        {} if timeout is None else {"timeout": timeout},
                        "timeout",
                    ),
                    "exit_code": _typed_observation(
                        child_metrics,
                        "program_exit_code",
                    ),
                    "response_attestation_availability": (
                        "pending_rollout_finalization"
                    ),
                },
                "sampler_update": {
                    "outcome": outcome,
                    "update_status": update_status,
                    "rejection_reason": rejection_reason,
                    "entered_parent_buffer": entered_parent_buffer,
                    "archived_state_id": generated_state_id,
                    "proposed_state": proposal_payload,
                },
                "training_disposition_availability": "pending_rollout_finalization",
            }
            self.writer.write(
                ChildAttemptEvidence(
                    child_attempt_id=child_attempt_id,
                    attempt_id=self.attempt_id,
                    parent_selection_id=(
                        parent_selection_id
                        if isinstance(parent_selection_id, str) and parent_selection_id
                        else None
                    ),
                    parent_state_id=tt_context.get("state_id"),
                    expected_bundle_index=(
                        int(tt_context["rollout_idx_within_parent"])
                        if tt_context.get("rollout_idx_within_parent") is not None
                        else None
                    ),
                    generated_state_id=generated_state_id,
                    reward=_optional_float(child_metrics.get("reward")),
                    objective_value=_optional_float(child_metrics.get("objective_value")),
                    correctness=correctness,
                    evaluation_status=evaluation_status,
                    infrastructure_status=infrastructure_status,
                    extensions=(
                        TypedExtension(
                            "tt.child_outcome",
                            "v3",
                            _strict_json(
                                typed_extension_payload,
                                path="tt.child_outcome.v3",
                            ),
                        ),
                    ),
                )
            )

    def record_child_disposition(
        self,
        *,
        child_attempt_id: str,
        entered_train_batch: bool,
        train_reward_values: Mapping[str, Any],
        train_reward_source_key: str,
        response: str,
        response_length: Optional[int],
        response_cap_truncated: bool,
        operational: Mapping[str, Any],
        sampler_update: Mapping[str, Any],
    ) -> None:
        """Append facts that only become known after rollout filtering."""

        with self._lock:
            # Immediate sampler-update facts are already recorded by the
            # child-outcome extension.  Keep accepting the runtime value at
            # this boundary so evidence recording does not alter orchestration,
            # but do not persist a second copy in the disposition record.
            del sampler_update
            if child_attempt_id not in self._child_attempt_ids:
                raise EvidenceContractError(
                    f"child disposition references unknown child {child_attempt_id!r}"
                )
            if child_attempt_id in self._child_disposition_ids:
                raise EvidenceContractError(
                    f"duplicate child disposition {child_attempt_id!r}"
                )
            self._child_disposition_ids.add(child_attempt_id)
            payload = {
                "entered_train_batch": entered_train_batch,
                "train_reward": _typed_observation(
                    train_reward_values,
                    "train_reward",
                ),
                "train_reward_source_key": train_reward_source_key,
                "response": {
                    "character_length": len(response),
                    "reported_token_length": response_length,
                    "cap_truncated": response_cap_truncated,
                },
                "operational": {
                    key: _typed_observation(operational, key)
                    for key in (
                        "infra_error_phase",
                        "error_type",
                        "timeout",
                        "exit_code",
                    )
                },
            }
            event_index = self._event_index
            self._event_index += 1
            child_reference = EvidenceReference(
                RecordKind.CHILD_ATTEMPT,
                child_attempt_id,
            )
            self.writer.write(
                RuntimeEventEvidence(
                    runtime_event_id=f"{self.attempt_id}:event:{event_index}",
                    attempt_id=self.attempt_id,
                    event_index=event_index,
                    event_type="child_disposition",
                    event_version="v1",
                    occurred_at_unix_s=None,
                    causal_references=(child_reference,),
                    subject_references=(),
                    payload={},
                    extensions=(
                        TypedExtension(
                            "tt.child_disposition",
                            "v2",
                            _strict_json(payload, path="tt.child_disposition"),
                        ),
                    ),
                )
            )

    def complete(self, state_rows: Sequence[Mapping[str, Any]]) -> EvidenceManifest:
        with self._lock:
            self.sync_states(state_rows)
            self._record_archive_memberships(
                snapshot_id=f"{self.attempt_id}:archive:attempt_final",
                snapshot_phase="attempt_final",
                current_rows=state_rows,
                include_absent_ledger_states=True,
            )
            for parent_selection_id, row in list(self._pending_selections.items()):
                if parent_selection_id not in self._emitted_selection_ids:
                    self.record_parent_selection_status(
                        parent_selection_id,
                        str(row.get("selection_status") or "unresolved_selection"),
                        row.get("selection_status_reason"),
                    )
            self.writer.flush()
            try:
                manifest = self.writer.complete()
            except BaseException as exc:
                self._finalized = True
                try:
                    self.run_registry.finalize_attempt(
                        self.attempt_id,
                        status=EvidenceStatus.INCOMPLETE,
                        incomplete_reason=(
                            "attempt_leaf_completion_failed: "
                            f"{type(exc).__name__}: {exc}"
                        ),
                    )
                except Exception:
                    pass
                raise
            try:
                self.run_registry.finalize_attempt(
                    self.attempt_id,
                    status=EvidenceStatus.COMPLETE,
                )
            finally:
                self._finalized = True
            return manifest

    def mark_incomplete(self, reason: str) -> Optional[EvidenceManifest]:
        with self._lock:
            if self._finalized:
                return None
            manifest: Optional[EvidenceManifest] = None
            try:
                manifest = self.writer.mark_incomplete(reason)
            finally:
                try:
                    self.run_registry.finalize_attempt(
                        self.attempt_id,
                        status=EvidenceStatus.INCOMPLETE,
                        incomplete_reason=reason,
                    )
                finally:
                    self._finalized = True
            return manifest


__all__ = [
    "TTExecutionEvidenceV2Attempt",
    "build_canonical_dft_run_evidence",
    "build_canonical_puct_run_evidence",
]
