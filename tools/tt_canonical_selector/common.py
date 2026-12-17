"""Strict contracts shared by canonical selector diagnostic producers.

The helpers in this module intentionally use deterministic compact JSON.  They
are separate from :mod:`tools.tt_audit_io`, whose generic writers are useful
for raw audits but are not a byte-stable, hash-protected artifact format.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
import uuid
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from tools.tt_audit_io import read_json, read_jsonl


ONLINE_AUDIT_SCHEMA_VERSION = "canonical_online_audit_v3"
PUCT_ONLINE_AUDIT_SCHEMA_VERSION = "canonical_online_audit_v4"
PUCT_ONLINE_PAYLOAD_CONTRACT_ID = "puct_observed_v1"
REPLAY_AUDIT_SCHEMA_VERSION = "canonical_replay_audit_v3"
# Compatibility name for callers which only ever consume online artifacts.
DERIVED_SCHEMA_VERSION = ONLINE_AUDIT_SCHEMA_VERSION
PROFILE_ID_PREFIX = "sha256:"
PROFILE_FIELDS = (
    "dataset_scope",
    "profile_kind",
    "formula_id",
    "selector_schema_version",
    "allocation_type",
    "k",
    "pool_multiplier",
    "candidate_pool_policy",
    "frontier_prior_c",
    "total_rollouts",
    "actual_topology",
    "normalized_lambda_policy",
    "analysis_geometry_id",
)
PUCT_PROFILE_FIELDS = (
    "dataset_scope",
    "profile_kind",
    "selector_family",
    "selector_schema_version",
    "allocation_type",
    "lineage_policy",
    "allocation_trace_scope",
    "requested_parent_count",
    "sampling_count",
    "candidate_pool_policy",
    "puct_c",
    "q_formula_id",
    "prior_formula_id",
    "scale_formula_id",
    "score_formula_id",
    "sort_formula_id",
    "value_span_floor",
    "runtime_update_component_id",
    "total_rollouts",
)

QUALITY_TOP_M_POOL_POLICY = "quality_top_m"
FULL_SOURCE_POOL_POLICY = "full_source"
CANDIDATE_POOL_POLICIES = frozenset(
    {QUALITY_TOP_M_POOL_POLICY, FULL_SOURCE_POOL_POLICY}
)
PROFILE_KINDS = frozenset(
    {
        "source_and_evaluated",
        "evaluated_allocation",
        "portable_source_archive",
    }
)

MANIFEST_FILE = "diagnostic_manifest.json"
RUN_REGISTRY_FILE = "run_registry.json"
QUALITY_PARITY_FILE = "quality_parity.jsonl"
SELECTION_PARITY_FILE = "selection_parity.jsonl"
SELECTION_SETS_FILE = "selection_sets.jsonl"
SELECTION_MEMBERS_FILE = "selection_members.jsonl"
SEMANTIC_FEATURE_VECTORS_FILE = "semantic_feature_vectors.jsonl"
ALLOCATION_TRACE_FILE = "allocation_trace.jsonl"
MAX_ROLLOUT_FILE = "max_rollout_metrics.jsonl"
SOURCE_TREE_ROLLOUT_FILE = "source_tree_rollout_metrics.jsonl"
SOURCE_TREE_CANDIDATE_FILE = "source_tree_candidate_metrics.jsonl"
SOURCE_GENEALOGY_PAIRS_FILE = "source_genealogy_pairs.jsonl"
SOURCE_ATTEMPT_FACTS_FILE = "source_attempt_facts.jsonl"
SOURCE_SELECTION_BATCHES_FILE = "source_selection_batches.jsonl"
SOURCE_CANDIDATE_SNAPSHOTS_FILE = "source_candidate_snapshots.jsonl"
SOURCE_STATE_FACTS_FILE = "source_state_facts.jsonl"
SOURCE_PARENT_SELECTIONS_FILE = "source_parent_selections.jsonl"
SOURCE_CHILD_ATTEMPTS_FILE = "source_child_attempts.jsonl"
SOURCE_SAMPLER_EVENTS_FILE = "source_sampler_events.jsonl"
SOURCE_GENERATION_EDGES_FILE = "source_generation_edges.jsonl"
TREE_SELECTED_FILE = "tree_selected_metrics.jsonl"
SELECTED_GENEALOGY_PAIRS_FILE = "selected_genealogy_pairs.jsonl"
OUTCOME_FILE = "outcome_trajectory.jsonl"
CRITICAL_FILE = "critical_path_recall.jsonl"
SUMMARY_FILE = "summary.json"
ONLINE_RUN_SUMMARY_FILE = "online_run_summary.jsonl"
ONLINE_ROLLOUT_SUMMARY_FILE = "online_rollout_summary.jsonl"
PARENT_BUNDLES_FILE = "parent_bundles.jsonl"
PARENT_OUTCOME_PAIRS_FILE = "parent_outcome_pairs.jsonl"
PARENT_OUTCOME_CROSSING_FILE = "parent_outcome_joint_crossing.jsonl"
BREAKTHROUGH_EVENTS_FILE = "breakthrough_events.jsonl"
RETENTION_EVENTS_FILE = "retention_events.jsonl"
PUCT_DYNAMICS_FILE = "puct_dynamics.jsonl"
FRONTIER_CURVES_FILE = "frontier_curves.jsonl"
QUALITY_BOUNDARY_FILE = "quality_boundary.jsonl"
QUALITY_CALIBRATION_FILE = "quality_outcome_calibration.jsonl"
QUALITY_DISTRIBUTION_FILE = "quality_distribution.jsonl"
QUALITY_CALIBRATION_SUMMARY_FILE = "quality_calibration_summary.jsonl"
QUALITY_SAMPLER_REWARD_ASSOCIATION_FILE = (
    "quality_sampler_reward_mean_association.jsonl"
)
QUALITY_SAMPLER_REWARD_ASSOCIATION_SUMMARY_FILE = (
    "quality_sampler_reward_mean_association_summary.jsonl"
)
CANDIDATE_FATE_FILE = "candidate_fate.jsonl"
FIRST_EXACT_RESELECTION_FILE = "first_exact_reselection.jsonl"
CANDIDATE_EXACT_EVIDENCE_TRAJECTORY_FILE = (
    "candidate_exact_evidence_trajectory.jsonl"
)
FRONTIER_PRIOR_SENSITIVITY_FILE = "frontier_prior_sensitivity.jsonl"
FRONTIER_PRIOR_CANDIDATE_SENSITIVITY_FILE = (
    "frontier_prior_candidate_sensitivity.jsonl"
)
FUTURE_BEST_ANCESTOR_FILE = "future_best_ancestor_recall.jsonl"
SELECTED_LINEAGE_CREDIT_FILE = "selected_lineage_credit.jsonl"
SUBTREE_OUTCOME_DECAY_FILE = "subtree_outcome_decay.jsonl"
SUBTREE_RAW_SCORE_DECAY_FILE = "subtree_raw_score_decay.jsonl"
PARENT_RAW_SCORE_CROSSING_FILE = "parent_raw_score_joint_crossing.jsonl"
RUN_FINGERPRINT_FILE = "run_fingerprint.jsonl"

# Internal shorthand for the descriptive canonical payload names above.
PARITY_FILE = QUALITY_PARITY_FILE
SLOT_FILE = ALLOCATION_TRACE_FILE
PAIR_FILE = PARENT_OUTCOME_PAIRS_FILE

ONLINE_CORE_PAYLOAD_FILES = (
    RUN_REGISTRY_FILE,
    QUALITY_PARITY_FILE,
    SELECTION_SETS_FILE,
    SELECTION_MEMBERS_FILE,
    SEMANTIC_FEATURE_VECTORS_FILE,
    ALLOCATION_TRACE_FILE,
    SOURCE_TREE_ROLLOUT_FILE,
    SOURCE_TREE_CANDIDATE_FILE,
    SOURCE_GENEALOGY_PAIRS_FILE,
    SOURCE_PARENT_SELECTIONS_FILE,
    TREE_SELECTED_FILE,
    SELECTED_GENEALOGY_PAIRS_FILE,
    OUTCOME_FILE,
    CRITICAL_FILE,
    SUMMARY_FILE,
    MAX_ROLLOUT_FILE,
    SOURCE_ATTEMPT_FACTS_FILE,
    SOURCE_STATE_FACTS_FILE,
    ONLINE_RUN_SUMMARY_FILE,
    ONLINE_ROLLOUT_SUMMARY_FILE,
)
REPLAY_CORE_PAYLOAD_FILES = (
    RUN_REGISTRY_FILE,
    QUALITY_PARITY_FILE,
    SELECTION_SETS_FILE,
    SELECTION_MEMBERS_FILE,
    SEMANTIC_FEATURE_VECTORS_FILE,
    ALLOCATION_TRACE_FILE,
    TREE_SELECTED_FILE,
    SELECTED_GENEALOGY_PAIRS_FILE,
    CRITICAL_FILE,
    SUMMARY_FILE,
    MAX_ROLLOUT_FILE,
)
OPTIONAL_AUDIT_PAYLOAD_FILES = (
    SOURCE_CHILD_ATTEMPTS_FILE,
    SOURCE_SAMPLER_EVENTS_FILE,
    SOURCE_GENERATION_EDGES_FILE,
    PARENT_BUNDLES_FILE,
    PARENT_OUTCOME_PAIRS_FILE,
    PARENT_OUTCOME_CROSSING_FILE,
    BREAKTHROUGH_EVENTS_FILE,
    RETENTION_EVENTS_FILE,
    PUCT_DYNAMICS_FILE,
    FRONTIER_CURVES_FILE,
    QUALITY_BOUNDARY_FILE,
    QUALITY_CALIBRATION_FILE,
    QUALITY_DISTRIBUTION_FILE,
    QUALITY_CALIBRATION_SUMMARY_FILE,
    QUALITY_SAMPLER_REWARD_ASSOCIATION_FILE,
    QUALITY_SAMPLER_REWARD_ASSOCIATION_SUMMARY_FILE,
    CANDIDATE_FATE_FILE,
    FIRST_EXACT_RESELECTION_FILE,
    CANDIDATE_EXACT_EVIDENCE_TRAJECTORY_FILE,
    FRONTIER_PRIOR_SENSITIVITY_FILE,
    FRONTIER_PRIOR_CANDIDATE_SENSITIVITY_FILE,
    FUTURE_BEST_ANCESTOR_FILE,
    SELECTED_LINEAGE_CREDIT_FILE,
    SUBTREE_OUTCOME_DECAY_FILE,
    SUBTREE_RAW_SCORE_DECAY_FILE,
    PARENT_RAW_SCORE_CROSSING_FILE,
    RUN_FINGERPRINT_FILE,
)
ALL_AUDIT_PAYLOAD_SCHEMAS = {
    RUN_REGISTRY_FILE: "canonical_selector_run_registry_v1",
    QUALITY_PARITY_FILE: "canonical_selector_quality_parity_v2",
    SELECTION_SETS_FILE: "canonical_selector_selection_sets_v2",
    SELECTION_MEMBERS_FILE: "canonical_selector_selection_members_v3",
    SEMANTIC_FEATURE_VECTORS_FILE: "canonical_selector_semantic_features_v2",
    ALLOCATION_TRACE_FILE: "canonical_selector_allocation_trace_v4",
    MAX_ROLLOUT_FILE: "canonical_selector_max_rollout_v1",
    SOURCE_TREE_ROLLOUT_FILE: "canonical_selector_source_tree_rollout_v2",
    SOURCE_TREE_CANDIDATE_FILE: "canonical_selector_source_tree_candidate_v2",
    SOURCE_GENEALOGY_PAIRS_FILE: "canonical_selector_source_genealogy_pairs_v3",
    SOURCE_ATTEMPT_FACTS_FILE: "canonical_selector_source_attempt_facts_v1",
    SOURCE_STATE_FACTS_FILE: "canonical_selector_source_state_facts_v1",
    SOURCE_PARENT_SELECTIONS_FILE: "canonical_selector_source_parent_selections_v2",
    SOURCE_CHILD_ATTEMPTS_FILE: "canonical_selector_source_child_attempts_v3",
    SOURCE_SAMPLER_EVENTS_FILE: "canonical_selector_source_sampler_events_v2",
    SOURCE_GENERATION_EDGES_FILE: "canonical_selector_source_generation_edges_v3",
    TREE_SELECTED_FILE: "canonical_selector_tree_selected_v2",
    SELECTED_GENEALOGY_PAIRS_FILE: "canonical_selector_selected_genealogy_pairs_v3",
    OUTCOME_FILE: "canonical_selector_outcome_trajectory_v2",
    CRITICAL_FILE: "canonical_selector_critical_path_recall_v2",
    SUMMARY_FILE: "canonical_selector_summary_v3",
    ONLINE_RUN_SUMMARY_FILE: "canonical_selector_online_run_summary_v2",
    ONLINE_ROLLOUT_SUMMARY_FILE: "canonical_selector_online_rollout_summary_v2",
    PARENT_BUNDLES_FILE: "canonical_selector_parent_bundles_v2",
    PARENT_OUTCOME_PAIRS_FILE: "canonical_selector_parent_outcome_pairs_v3",
    PARENT_OUTCOME_CROSSING_FILE: "canonical_selector_parent_outcome_crossing_v3",
    BREAKTHROUGH_EVENTS_FILE: "canonical_selector_breakthrough_events_v3",
    RETENTION_EVENTS_FILE: "canonical_selector_retention_events_v3",
    PUCT_DYNAMICS_FILE: "canonical_selector_puct_dynamics_v3",
    FRONTIER_CURVES_FILE: "canonical_selector_frontier_curves_v2",
    QUALITY_BOUNDARY_FILE: "canonical_selector_quality_boundary_v3",
    QUALITY_CALIBRATION_FILE: "canonical_selector_quality_calibration_v3",
    QUALITY_DISTRIBUTION_FILE: "canonical_selector_quality_distribution_v3",
    QUALITY_CALIBRATION_SUMMARY_FILE: "canonical_selector_quality_calibration_summary_v3",
    QUALITY_SAMPLER_REWARD_ASSOCIATION_FILE: (
        "canonical_selector_quality_sampler_reward_mean_association_v1"
    ),
    QUALITY_SAMPLER_REWARD_ASSOCIATION_SUMMARY_FILE: (
        "canonical_selector_quality_sampler_reward_mean_association_summary_v1"
    ),
    CANDIDATE_FATE_FILE: "canonical_selector_candidate_fate_v3",
    FIRST_EXACT_RESELECTION_FILE: "canonical_selector_first_exact_reselection_v3",
    CANDIDATE_EXACT_EVIDENCE_TRAJECTORY_FILE: (
        "canonical_selector_candidate_exact_evidence_trajectory_v1"
    ),
    FRONTIER_PRIOR_SENSITIVITY_FILE: "canonical_selector_frontier_prior_sensitivity_v2",
    FRONTIER_PRIOR_CANDIDATE_SENSITIVITY_FILE: (
        "canonical_selector_frontier_prior_candidate_sensitivity_v2"
    ),
    FUTURE_BEST_ANCESTOR_FILE: "canonical_selector_future_best_ancestor_v3",
    SELECTED_LINEAGE_CREDIT_FILE: "canonical_selector_selected_lineage_credit_v2",
    SUBTREE_OUTCOME_DECAY_FILE: "canonical_selector_subtree_outcome_decay_v4",
    SUBTREE_RAW_SCORE_DECAY_FILE: "canonical_selector_subtree_raw_score_decay_v1",
    PARENT_RAW_SCORE_CROSSING_FILE: "canonical_selector_parent_raw_score_crossing_v1",
    RUN_FINGERPRINT_FILE: "canonical_selector_run_fingerprint_v2",
}

# PUCT observed execution is deliberately a separate artifact contract.  Some
# basenames are shared with online audit v3, but their row meaning is not: the
# v3 tables are DFT formula/allocator diagnostics.  Keep this map independent
# rather than changing ``ALL_AUDIT_PAYLOAD_SCHEMAS`` and retrospectively
# reinterpreting published v3 artifacts.
PUCT_ONLINE_V4_PAYLOAD_SCHEMAS = {
    RUN_REGISTRY_FILE: "canonical_selector_puct_run_registry_v1",
    SELECTION_PARITY_FILE: "canonical_selector_puct_selection_parity_v1",
    SELECTION_SETS_FILE: "canonical_selector_puct_selection_sets_v1",
    SELECTION_MEMBERS_FILE: "canonical_selector_puct_selection_members_v1",
    ALLOCATION_TRACE_FILE: "canonical_selector_puct_allocation_trace_v1",
    SOURCE_SELECTION_BATCHES_FILE: (
        "canonical_selector_puct_source_selection_batches_v1"
    ),
    SOURCE_CANDIDATE_SNAPSHOTS_FILE: (
        "canonical_selector_puct_source_candidate_snapshots_v1"
    ),
    SOURCE_ATTEMPT_FACTS_FILE: "canonical_selector_puct_source_attempt_facts_v1",
    SOURCE_STATE_FACTS_FILE: "canonical_selector_puct_source_state_facts_v1",
    SOURCE_PARENT_SELECTIONS_FILE: (
        "canonical_selector_puct_source_parent_selections_v1"
    ),
    SOURCE_CHILD_ATTEMPTS_FILE: "canonical_selector_puct_source_child_attempts_v1",
    SOURCE_SAMPLER_EVENTS_FILE: "canonical_selector_puct_source_sampler_events_v1",
    SOURCE_GENERATION_EDGES_FILE: "canonical_selector_puct_source_generation_edges_v1",
    SOURCE_TREE_ROLLOUT_FILE: "canonical_selector_puct_source_tree_rollout_v1",
    SOURCE_TREE_CANDIDATE_FILE: "canonical_selector_puct_source_tree_candidate_v1",
    SOURCE_GENEALOGY_PAIRS_FILE: "canonical_selector_puct_source_genealogy_pairs_v1",
    TREE_SELECTED_FILE: "canonical_selector_puct_tree_selected_v1",
    SELECTED_GENEALOGY_PAIRS_FILE: (
        "canonical_selector_puct_selected_genealogy_pairs_v1"
    ),
    OUTCOME_FILE: "canonical_selector_puct_outcome_trajectory_v1",
    PARENT_BUNDLES_FILE: "canonical_selector_puct_parent_bundles_v1",
    RETENTION_EVENTS_FILE: "canonical_selector_puct_retention_events_v1",
    PUCT_DYNAMICS_FILE: "canonical_selector_puct_dynamics_v1",
    FRONTIER_CURVES_FILE: "canonical_selector_puct_frontier_curves_v1",
    RUN_FINGERPRINT_FILE: "canonical_selector_puct_run_fingerprint_v1",
    ONLINE_RUN_SUMMARY_FILE: "canonical_selector_puct_online_run_summary_v1",
    ONLINE_ROLLOUT_SUMMARY_FILE: (
        "canonical_selector_puct_online_rollout_summary_v1"
    ),
    SUMMARY_FILE: "canonical_selector_puct_summary_v1",
}
PUCT_ONLINE_V4_CORE_PAYLOAD_SCHEMAS = dict(PUCT_ONLINE_V4_PAYLOAD_SCHEMAS)
PUCT_ONLINE_V4_PAYLOAD_FILES = tuple(PUCT_ONLINE_V4_PAYLOAD_SCHEMAS)
PUCT_SOURCE_PARENT_SELECTION_FIELDS = frozenset(
    {
        "dataset_scope",
        "evidence_kind",
        "run_label",
        "run_id",
        "rollout_id",
        "attempt_uuid",
        "selection_batch_id",
        "profile_id",
        "selector_slot",
        "parent_selection_id",
        "candidate_snapshot_id",
        "selected_state_id",
        "selection_status",
        "selection_status_reason",
        "selector_name",
        "parent_selector",
        "selected_program_id",
        "selected_parent_state_id",
        "selected_historical_depth",
        "selected_retained_depth",
        "historical_lineage_path",
        "retained_lineage_path",
        "historical_path_source",
        "retained_path_source",
        "lineage_path_source",
        "lineage_truncated_by_retention",
        "history_cutoff_rollout_id",
        "initial_state_refresh_applied",
        "prompt_parent_code_hash",
        "prompt_parent_construction_hash",
        "prompt_parent_raw_score",
        "prompt_parent_value",
        "prompt_snapshot_source",
        "selection_score",
        "selection_rank",
        "rank_prior",
        "puct_q",
        "puct_m",
        "puct_bonus",
        "visit_count_n",
        "total_count_T",
        "scale_scope",
        "scale_value",
        "quality_semantics",
        "typed_extensions",
    }
)
ONLINE_CORE_PAYLOAD_SCHEMAS = {
    name: ALL_AUDIT_PAYLOAD_SCHEMAS[name] for name in ONLINE_CORE_PAYLOAD_FILES
}
REPLAY_CORE_PAYLOAD_SCHEMAS = {
    name: ALL_AUDIT_PAYLOAD_SCHEMAS[name] for name in REPLAY_CORE_PAYLOAD_FILES
}
# Compatibility alias. Consumers should prefer the manifest-declared payload
# set because capability tables are intentionally optional.
DERIVED_PAYLOAD_SCHEMAS = ONLINE_CORE_PAYLOAD_SCHEMAS
DERIVED_PAYLOAD_FILES = ONLINE_CORE_PAYLOAD_FILES
DERIVED_FILES = (MANIFEST_FILE, *DERIVED_PAYLOAD_FILES)
JSON_OBJECT_PAYLOADS = frozenset({RUN_REGISTRY_FILE, SUMMARY_FILE})
JSONL_PAYLOADS = frozenset(
    (set(ALL_AUDIT_PAYLOAD_SCHEMAS) | set(PUCT_ONLINE_V4_PAYLOAD_SCHEMAS))
    - JSON_OBJECT_PAYLOADS
)

ONLINE_SOURCE_ATTEMPT_FACT_FIELDS = frozenset(
    {
        "dataset_scope",
        "evidence_kind",
        "run_id",
        "rollout_id",
        "attempt_uuid",
        "attempt_index",
        "invocation_id",
        "source_fact_scope",
        "typed_extensions",
        "source_profile_id",
        "evaluated_profile_id",
    }
)
ONLINE_SOURCE_STATE_FACT_FIELDS = frozenset(
    {
        "dataset_scope",
        "evidence_kind",
        "run_id",
        "rollout_id",
        "attempt_uuid",
        "state_id",
        "state_role",
        "historical_parent_state_id",
        "historical_depth",
        "historical_path_source",
        "retained_parent_state_id",
        "retained_depth",
        "retained_path_source",
        "retention_truncated",
        "origin_child_attempt_id",
        "origin_child_attempt_scope",
        "insertion_ordinal",
        "state_contract_version",
        "archive_membership_id",
        "archive_membership_snapshot_id",
        "archive_membership_snapshot_phase",
        "archive_membership_present",
        "archive_index_current",
        "archive_membership_scope",
        "source_fact_scope",
        "typed_extensions",
        "source_profile_id",
        "evaluated_profile_id",
    }
)
ONLINE_ATTEMPT_FACT_SCOPES = frozenset(
    {"legacy_latest_attempt", "full_attempt_ledger"}
)
ONLINE_STATE_LEDGER_SCOPES = frozenset(
    {"candidate_snapshot", "full_attempt_ledger"}
)
ONLINE_CHILD_DISPOSITION_SCOPES = frozenset(
    {
        "legacy_child_table",
        "unavailable_runtime_update_v1",
        "full_attempt_ledger",
    }
)
ONLINE_SAMPLER_EVENT_SCOPES = frozenset(
    {
        "legacy_sampler_event_log",
        "full_attempt_ledger",
        "unavailable",
    }
)

_SAFE_BASENAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]{0,127}")
_SHA256_HEX = re.compile(r"[0-9a-f]{64}")
_ARTIFACT_ID = re.compile(r"sha256:[0-9a-f]{64}")

# These fields remain in the authoritative manifest for provenance or exact
# byte-level source binding, but they are deliberately not semantic identity.
# Keep this mapping schema-owned: a manifest must never choose which of its own
# fields are omitted from its identity hash.
ARTIFACT_ID_EXCLUDED_FIELDS_BY_SCHEMA = {
    "canonical_replay_source_v3": frozenset({"optional_source_paths"}),
    REPLAY_AUDIT_SCHEMA_VERSION: frozenset({"source_manifest_sha256"}),
    ONLINE_AUDIT_SCHEMA_VERSION: frozenset(),
    PUCT_ONLINE_AUDIT_SCHEMA_VERSION: frozenset(),
}
ARTIFACT_ID_TRANSIENT_FIELDS = frozenset(
    {
        "cleanup_owned_files",
        "owned_files",
        "phase",
        "status",
    }
)


class CanonicalSelectorError(RuntimeError):
    """Input, parity, or artifact contract violation."""


def canonical_json_bytes(value: Any) -> bytes:
    """Return the one canonical JSON encoding used for IDs and payloads."""

    try:
        rendered = json.dumps(
            value,
            ensure_ascii=True,
            allow_nan=False,
            sort_keys=True,
            separators=(",", ":"),
        )
    except (TypeError, ValueError) as exc:
        raise CanonicalSelectorError(
            f"value is not canonical-JSON serializable: {exc}"
        ) from exc
    return rendered.encode("utf-8")


def semantic_artifact_id(
    manifest: Mapping[str, Any], *, excluded_fields: Iterable[str] = ()
) -> str:
    """Hash a complete manifest while omitting fixed nongating provenance.

    Payload metadata (including every payload SHA-256) remains in the hash.
    ``artifact_id`` itself is always excluded to avoid a circular definition.
    """

    excluded = {
        "artifact_id",
        *ARTIFACT_ID_TRANSIENT_FIELDS,
        *excluded_fields,
    }
    identity = {key: value for key, value in manifest.items() if key not in excluded}
    return PROFILE_ID_PREFIX + hashlib.sha256(canonical_json_bytes(identity)).hexdigest()


def _finite_number(value: Any, *, field: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise CanonicalSelectorError(f"{field} must be numeric")
    result = float(value)
    if not math.isfinite(result):
        raise CanonicalSelectorError(f"{field} must be finite")
    return result


def canonical_profile(value: Mapping[str, Any]) -> dict[str, Any]:
    """Validate and normalize the current exact profile contract."""

    if not isinstance(value, Mapping):
        raise CanonicalSelectorError("canonical profile must be an object")
    profile_fields = set(PROFILE_FIELDS)
    if "lineage_weighting" in value:
        # Quality-only replay also measures coverage in the source geometry.
        coverage_geometry = value.get("allocation_type") in {"max"} or (
            value.get("allocation_type") == "ranked_topk"
            and value.get("profile_kind") == "evaluated_allocation"
            and value.get("analysis_geometry_id") is not None
        )
        if value["lineage_weighting"] != "uniform" or not coverage_geometry:
            raise CanonicalSelectorError("profile.lineage_weighting is unsupported")
        profile_fields.add("lineage_weighting")
    if "history_observation_policy" in value:
        profile_fields.add("history_observation_policy")
        if value["history_observation_policy"] != "retain_completed_observations_v1":
            raise CanonicalSelectorError("profile.history_observation_policy is unsupported")
    if set(value) != profile_fields:
        raise CanonicalSelectorError(
            "canonical profile fields mismatch: "
            f"expected={list(PROFILE_FIELDS)!r}, actual={sorted(value)!r}"
        )
    result = {field: value[field] for field in PROFILE_FIELDS}
    if "lineage_weighting" in value:
        result["lineage_weighting"] = value["lineage_weighting"]
    if "history_observation_policy" in value:
        result["history_observation_policy"] = value["history_observation_policy"]
    if result["dataset_scope"] not in {"online_execution", "observed_archive_replay"}:
        raise CanonicalSelectorError("profile.dataset_scope is not a canonical scope")
    for field in (
        "dataset_scope",
        "profile_kind",
        "formula_id",
        "allocation_type",
    ):
        if not isinstance(result[field], str) or not result[field]:
            raise CanonicalSelectorError(f"profile.{field} must be non-empty")
    selector_schema = result["selector_schema_version"]
    if selector_schema is not None and (
        not isinstance(selector_schema, str) or not selector_schema
    ):
        raise CanonicalSelectorError(
            "profile.selector_schema_version must be null or non-empty"
        )
    if result["profile_kind"] not in PROFILE_KINDS:
        raise CanonicalSelectorError("profile.profile_kind is not canonical")
    for field in ("k", "total_rollouts"):
        if type(result[field]) is not int or result[field] <= 0:
            raise CanonicalSelectorError(f"profile.{field} must be a positive integer")
    pool_policy = result["candidate_pool_policy"]
    multiplier = result["pool_multiplier"]
    if (multiplier is not None and (type(multiplier) is not int or multiplier <= 0)) or (
        pool_policy == QUALITY_TOP_M_POOL_POLICY and multiplier is None
    ):
        raise CanonicalSelectorError("recorded Top-M pool requires a positive pool_multiplier")
    if pool_policy not in CANDIDATE_POOL_POLICIES:
        raise CanonicalSelectorError(
            "profile.candidate_pool_policy is not canonical"
        )
    frontier = _finite_number(result["frontier_prior_c"], field="profile.frontier_prior_c")
    if not 0.0 < frontier <= 1.0:
        raise CanonicalSelectorError("profile.frontier_prior_c must be in (0, 1]")
    result["frontier_prior_c"] = frontier
    for field in ("actual_topology", "analysis_geometry_id"):
        if result[field] is not None and (
            not isinstance(result[field], str) or not result[field]
        ):
            raise CanonicalSelectorError(f"profile.{field} must be null or non-empty")
    policy = result["normalized_lambda_policy"]
    if policy is not None and not isinstance(policy, Mapping):
        raise CanonicalSelectorError(
            "profile.normalized_lambda_policy must be null or an object"
        )
    result["normalized_lambda_policy"] = dict(policy) if policy is not None else None
    if result["allocation_type"] in {"ranked_topk", "ranked_greedy_hard_lineage"}:
        if result["actual_topology"] is not None or policy is not None:
            raise CanonicalSelectorError(
                "ranked_topk profile must not claim topology or lambda policy"
            )
    elif result["allocation_type"] in {"max"}:
        if result["actual_topology"] is None or policy is None:
            raise CanonicalSelectorError(
                "coverage allocation profile requires topology and normalized lambda policy"
            )
    else:
        raise CanonicalSelectorError("profile.allocation_type is unsupported")
    if result["dataset_scope"] == "online_execution" and selector_schema is None:
        raise CanonicalSelectorError("online profile requires selector_schema_version")
    if (
        result["dataset_scope"] == "observed_archive_replay"
        and result["profile_kind"] == "evaluated_allocation"
        and selector_schema is not None
    ):
        raise CanonicalSelectorError(
            "replay evaluated profile must not claim an online selector schema"
        )
    if (
        result["profile_kind"]
        in {
            "source_and_evaluated",
            "portable_source_archive",
        }
        and selector_schema is None
    ):
        raise CanonicalSelectorError(
            "source profile requires selector_schema_version"
        )
    canonical_json_bytes(result)
    return result


def profile_id(profile: Mapping[str, Any]) -> str:
    normalized = canonical_profile(profile)
    return PROFILE_ID_PREFIX + hashlib.sha256(canonical_json_bytes(normalized)).hexdigest()


def canonical_puct_profile(value: Mapping[str, Any]) -> dict[str, Any]:
    """Validate the exact PUCT observed-execution profile used by audit v4."""

    if not isinstance(value, Mapping):
        raise CanonicalSelectorError("canonical PUCT profile must be an object")
    if set(value) != set(PUCT_PROFILE_FIELDS):
        raise CanonicalSelectorError(
            "canonical PUCT profile fields mismatch: "
            f"expected={list(PUCT_PROFILE_FIELDS)!r}, actual={sorted(value)!r}"
        )
    result = {field: value[field] for field in PUCT_PROFILE_FIELDS}
    expected_tokens = {
        "dataset_scope": {"online_execution"},
        "profile_kind": {"puct_observed_source_and_evaluated"},
        "selector_family": {"canonical_puct"},
        "allocation_type": {"ranked_topk", "ranked_greedy_hard_lineage"},
        "lineage_policy": {
            "none",
            "historical_self_ancestor_descendant_exclusion_v1",
        },
        "candidate_pool_policy": {"full_source"},
        "allocation_trace_scope": {"winner_only"},
        "runtime_update_component_id": {"tt.archive_update@v2"},
    }
    for field, allowed in expected_tokens.items():
        if result[field] not in allowed:
            raise CanonicalSelectorError(
                f"PUCT profile.{field} is not canonical: {result[field]!r}"
            )
    for field in (
        "selector_schema_version",
        "q_formula_id",
        "prior_formula_id",
        "scale_formula_id",
        "score_formula_id",
        "sort_formula_id",
    ):
        if not isinstance(result[field], str) or not result[field]:
            raise CanonicalSelectorError(f"PUCT profile.{field} must be non-empty")
    if result["allocation_type"] == "ranked_topk":
        expected_selector = "puct_no_lineage_selector_v1"
        expected_lineage = "none"
    else:
        expected_selector = "puct_hard_lineage_selector_v1"
        expected_lineage = "historical_self_ancestor_descendant_exclusion_v1"
    if (
        result["selector_schema_version"] != expected_selector
        or result["lineage_policy"] != expected_lineage
    ):
        raise CanonicalSelectorError(
            "PUCT profile selector schema, allocation type, and lineage policy disagree"
        )
    formula_values = {
        "q_formula_id": "canonical_puct.parent_best_child_else_state_value_v1",
        "prior_formula_id": "canonical_puct.ordinal_value_rank_prior_attested_ties_v1",
        "scale_formula_id": "canonical_puct.non_initial_value_span_floor_v1",
        "score_formula_id": "canonical_puct.q_plus_rank_prior_bonus_v1",
        "sort_formula_id": "canonical_puct.score_value_archive_order_v1",
    }
    for field, expected in formula_values.items():
        if result[field] != expected:
            raise CanonicalSelectorError(
                f"PUCT profile.{field} mismatch: expected {expected!r}"
            )
    for field in ("requested_parent_count", "sampling_count", "total_rollouts"):
        if type(result[field]) is not int or result[field] <= 0:
            raise CanonicalSelectorError(
                f"PUCT profile.{field} must be a positive integer"
            )
    result["puct_c"] = _finite_number(result["puct_c"], field="PUCT profile.puct_c")
    if result["puct_c"] < 0.0:
        raise CanonicalSelectorError("PUCT profile.puct_c must be nonnegative")
    result["value_span_floor"] = _finite_number(
        result["value_span_floor"], field="PUCT profile.value_span_floor"
    )
    if result["value_span_floor"] != 1e-6:
        raise CanonicalSelectorError("PUCT profile.value_span_floor must equal 1e-6")
    canonical_json_bytes(result)
    return result


def puct_profile_id(profile: Mapping[str, Any]) -> str:
    normalized = canonical_puct_profile(profile)
    return PROFILE_ID_PREFIX + hashlib.sha256(canonical_json_bytes(normalized)).hexdigest()


def pure_relative_close(left: Any, right: Any, *, tolerance: float = 1e-12) -> bool:
    """Pure relative comparison; deliberately has no absolute tolerance floor."""

    try:
        a = float(left)
        b = float(right)
    except (TypeError, ValueError):
        return False
    if not math.isfinite(a) or not math.isfinite(b):
        return False
    if a == 0.0 and b == 0.0:
        return True
    return abs(a - b) <= tolerance * max(abs(a), abs(b))


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _atomic_write_bytes(path: Path, content: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.parent / f".{path.name}.tmp-{os.getpid()}-{uuid.uuid4().hex}"
    try:
        with temporary.open("wb") as handle:
            handle.write(content)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    finally:
        if temporary.exists():
            temporary.unlink()


def atomic_write_json(path: Path, payload: Mapping[str, Any]) -> None:
    _atomic_write_bytes(path, canonical_json_bytes(payload) + b"\n")


def atomic_write_jsonl(path: Path, rows: Iterable[Mapping[str, Any]]) -> int:
    """Atomically publish canonical JSONL while consuming ``rows`` once.

    Audit tables can contain hundreds of thousands of records whose decoded
    Python representation is already substantially larger than the JSONL on
    disk.  Materialising an arbitrary iterable and then joining a second full
    byte copy made publication itself an avoidable OOM peak.  Stream each
    canonical record to the sibling temporary instead; the final fsync and
    replace retain the same lifecycle guarantees as ``_atomic_write_bytes``.
    """

    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.parent / f".{path.name}.tmp-{os.getpid()}-{uuid.uuid4().hex}"
    count = 0
    try:
        with temporary.open("wb") as handle:
            for row in rows:
                handle.write(canonical_json_bytes(row))
                handle.write(b"\n")
                count += 1
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    finally:
        if temporary.exists():
            temporary.unlink()
    return count


def _safe_basename(value: Any, *, field: str) -> str:
    if not isinstance(value, str) or not _SAFE_BASENAME.fullmatch(value):
        raise CanonicalSelectorError(f"{field} is not a safe basename")
    if Path(value).name != value or value in {".", ".."}:
        raise CanonicalSelectorError(f"{field} is not a basename")
    return value


def _path_is_relative_to(path: Path, parent: Path) -> bool:
    try:
        path.relative_to(parent)
    except ValueError:
        return False
    return True


def validate_disjoint_paths(output_dir: Path, sources: Sequence[Path]) -> Path:
    """Reject equal, ancestor, descendant, and symlink-aliased I/O roots."""

    output_dir = output_dir.expanduser()
    output_resolved = output_dir.resolve(strict=False)
    for source in sources:
        source_resolved = source.expanduser().resolve(strict=True)
        if (
            output_resolved == source_resolved
            or _path_is_relative_to(output_resolved, source_resolved)
            or _path_is_relative_to(source_resolved, output_resolved)
        ):
            raise CanonicalSelectorError(
                f"output and source paths overlap: {output_resolved} vs {source_resolved}"
            )
    if output_dir.exists() and output_dir.is_symlink():
        raise CanonicalSelectorError(f"output directory may not be a symlink: {output_dir}")
    return output_resolved


@dataclass(frozen=True)
class PayloadMetadata:
    basename: str
    schema: str
    record_count: int
    byte_count: int
    sha256: str
    path: Path


@dataclass(frozen=True)
class VerifiedArtifact:
    root: Path
    manifest: dict[str, Any]
    payloads: dict[str, PayloadMetadata]


def _physical_jsonl_count(path: Path) -> int:
    count = 0
    with path.open("rb") as handle:
        for line in handle:
            if line.strip():
                count += 1
    return count


def reject_nonfinite_numbers(value: Any, *, location: str = "value") -> None:
    """Reject NaN/Inf recursively after generic JSON decoding."""

    if isinstance(value, float) and not math.isfinite(value):
        raise CanonicalSelectorError(f"non-finite number at {location}")
    if isinstance(value, Mapping):
        for key, item in value.items():
            reject_nonfinite_numbers(item, location=f"{location}.{key}")
    elif isinstance(value, list):
        for index, item in enumerate(value):
            reject_nonfinite_numbers(item, location=f"{location}[{index}]")


def verify_complete_artifact(
    root: Path,
    *,
    expected_schema: str,
    expected_payloads: Mapping[str, str] | None = None,
    optional_payloads: Mapping[str, str] | None = None,
) -> VerifiedArtifact:
    """Verify a complete manifest and every payload before returning paths."""

    raw_root = root.expanduser()
    if raw_root.is_symlink():
        raise CanonicalSelectorError(f"artifact root may not be a symlink: {raw_root}")
    root = raw_root.resolve(strict=True)
    if not root.is_dir():
        raise CanonicalSelectorError(f"artifact root is not a directory: {root}")
    manifest_path = root / MANIFEST_FILE
    if manifest_path.is_symlink():
        raise CanonicalSelectorError(f"artifact manifest may not be a symlink: {manifest_path}")
    manifest = read_json(manifest_path)
    reject_nonfinite_numbers(manifest, location=str(manifest_path))
    if manifest.get("schema_version") != expected_schema:
        raise CanonicalSelectorError(
            f"artifact schema mismatch: expected {expected_schema!r}, "
            f"got {manifest.get('schema_version')!r}"
        )
    if manifest.get("status") != "complete":
        raise CanonicalSelectorError("artifact manifest is not complete")
    raw_payloads = manifest.get("payloads")
    if not isinstance(raw_payloads, list):
        raise CanonicalSelectorError("complete artifact payloads must be a list")
    payloads: dict[str, PayloadMetadata] = {}
    for index, raw in enumerate(raw_payloads):
        if not isinstance(raw, dict):
            raise CanonicalSelectorError(f"payloads[{index}] must be an object")
        required = {"basename", "schema", "record_count", "byte_count", "sha256"}
        if not required.issubset(raw):
            raise CanonicalSelectorError(f"payloads[{index}] lacks required metadata")
        basename = _safe_basename(raw.get("basename"), field=f"payloads[{index}].basename")
        if basename == MANIFEST_FILE or basename in payloads:
            raise CanonicalSelectorError(f"duplicate or invalid payload basename: {basename}")
        schema = raw.get("schema")
        record_count = raw.get("record_count")
        byte_count = raw.get("byte_count")
        digest = raw.get("sha256")
        if not isinstance(schema, str) or not schema:
            raise CanonicalSelectorError(f"payload {basename} has invalid schema")
        if type(record_count) is not int or record_count < 0:
            raise CanonicalSelectorError(f"payload {basename} has invalid record_count")
        if type(byte_count) is not int or byte_count < 0:
            raise CanonicalSelectorError(f"payload {basename} has invalid byte_count")
        if not isinstance(digest, str) or not _SHA256_HEX.fullmatch(digest):
            raise CanonicalSelectorError(f"payload {basename} has invalid sha256")
        path = root / basename
        if path.is_symlink() or not path.is_file() or path.resolve() .parent != root:
            raise CanonicalSelectorError(f"payload path is missing or unsafe: {path}")
        if path.stat().st_size != byte_count or sha256_file(path) != digest:
            raise CanonicalSelectorError(f"payload bytes/hash mismatch: {basename}")
        observed_count = 1 if basename.endswith(".json") else _physical_jsonl_count(path)
        if observed_count != record_count:
            raise CanonicalSelectorError(f"payload record_count mismatch: {basename}")
        payloads[basename] = PayloadMetadata(
            basename=basename,
            schema=schema,
            record_count=record_count,
            byte_count=byte_count,
            sha256=digest,
            path=path,
        )
    declared_owned: dict[str, list[str]] = {}
    for field in ("owned_files", "cleanup_owned_files"):
        raw_names = manifest.get(field)
        if not isinstance(raw_names, list):
            raise CanonicalSelectorError(
                f"complete artifact {field} must be a list"
            )
        names = [
            _safe_basename(value, field=f"complete artifact {field}")
            for value in raw_names
        ]
        if names != sorted(set(names)):
            raise CanonicalSelectorError(
                f"complete artifact {field} must be sorted and unique"
            )
        declared_owned[field] = names
    payload_names = sorted(payloads)
    if (
        declared_owned["owned_files"] != payload_names
        or declared_owned["cleanup_owned_files"] != payload_names
    ):
        raise CanonicalSelectorError(
            "complete artifact payloads, owned_files, and cleanup_owned_files "
            "must have identical basename sets"
        )
    if expected_payloads is not None:
        # Capability-driven audit artifacts may add manifest-declared optional
        # payloads. The requested contract is therefore a required subset;
        # every additional payload must still have a known canonical schema.
        if not set(expected_payloads).issubset(payloads):
            raise CanonicalSelectorError(
                "artifact payload set mismatch: "
                f"expected={sorted(expected_payloads)!r}, actual={sorted(payloads)!r}"
            )
        for basename, schema in expected_payloads.items():
            if payloads[basename].schema != schema:
                raise CanonicalSelectorError(f"payload schema mismatch: {basename}")
        optional_schemas = (
            dict(optional_payloads)
            if optional_payloads is not None
            else ALL_AUDIT_PAYLOAD_SCHEMAS
        )
        for basename, metadata in payloads.items():
            known_schema = optional_schemas.get(basename)
            if (
                basename not in expected_payloads
                and known_schema != metadata.schema
            ):
                raise CanonicalSelectorError(
                    f"unknown or mismatched optional payload: {basename}"
                )
    identity_exclusions = ARTIFACT_ID_EXCLUDED_FIELDS_BY_SCHEMA.get(expected_schema)
    if identity_exclusions is not None:
        artifact_id = manifest.get("artifact_id")
        if not isinstance(artifact_id, str) or not _ARTIFACT_ID.fullmatch(artifact_id):
            raise CanonicalSelectorError("canonical artifact_id is missing or invalid")
        expected_artifact_id = semantic_artifact_id(
            manifest, excluded_fields=identity_exclusions
        )
        if artifact_id != expected_artifact_id:
            raise CanonicalSelectorError("canonical artifact_id mismatch")
    return VerifiedArtifact(root=root, manifest=manifest, payloads=payloads)


def read_verified_json(artifact: VerifiedArtifact, basename: str) -> dict[str, Any]:
    if basename not in artifact.payloads or not basename.endswith(".json"):
        raise CanonicalSelectorError(f"not a verified JSON payload: {basename}")
    payload = read_json(artifact.payloads[basename].path)
    reject_nonfinite_numbers(payload, location=basename)
    return payload


def read_verified_jsonl(
    artifact: VerifiedArtifact, basename: str
) -> list[dict[str, Any]]:
    if basename not in artifact.payloads or not basename.endswith(".jsonl"):
        raise CanonicalSelectorError(f"not a verified JSONL payload: {basename}")
    rows = read_jsonl(artifact.payloads[basename].path)
    reject_nonfinite_numbers(rows, location=basename)
    return rows


def iter_verified_jsonl(
    artifact: VerifiedArtifact, basename: str
) -> Iterable[dict[str, Any]]:
    """Decode one verified JSONL payload a row at a time.

    ``verify_complete_artifact`` has already authenticated the complete byte
    stream.  Consumers such as plotting still need strict JSON semantics, but
    should not have to retain every decoded row merely to select one run or
    profile.  Validation therefore remains per-row and fail-closed while the
    iterator keeps decoded memory bounded by the consumer's own selection.
    """

    if basename not in artifact.payloads or not basename.endswith(".jsonl"):
        raise CanonicalSelectorError(f"not a verified JSONL payload: {basename}")

    def reject_duplicate_keys(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
        result: dict[str, Any] = {}
        for key, value in pairs:
            if key in result:
                raise CanonicalSelectorError(
                    f"duplicate JSON key {key!r} in {basename}"
                )
            result[key] = value
        return result

    path = artifact.payloads[basename].path
    with path.open("r", encoding="utf-8") as handle:
        for lineno, line in enumerate(handle, start=1):
            text = line.strip()
            if not text:
                continue
            location = f"{basename}:{lineno}"
            try:
                row = json.loads(text, object_pairs_hook=reject_duplicate_keys)
            except CanonicalSelectorError:
                raise
            except (TypeError, ValueError, json.JSONDecodeError) as exc:
                raise CanonicalSelectorError(
                    f"invalid JSON object at {location}: {exc}"
                ) from exc
            if not isinstance(row, dict):
                raise CanonicalSelectorError(
                    f"expected JSON object at {location}"
                )
            reject_nonfinite_numbers(row, location=location)
            yield row


def _trusted_cleanup_names(
    manifest_path: Path,
    *,
    schema_version: str,
    tool_version: str,
    allowed: frozenset[str],
) -> tuple[bool, set[str]]:
    if not manifest_path.is_file() or manifest_path.is_symlink():
        return False, set()
    try:
        manifest = read_json(manifest_path)
    except (OSError, ValueError):
        return False, set()
    if (
        manifest.get("schema_version") != schema_version
        or manifest.get("tool_version") != tool_version
        or manifest.get("status") not in {"complete", "failed", "in_progress"}
        or not any(field in manifest for field in ("cleanup_owned_files", "owned_files"))
    ):
        return False, set()
    values: list[Any] = []
    for field in ("cleanup_owned_files", "owned_files"):
        raw = manifest.get(field, [])
        if not isinstance(raw, list):
            return False, set()
        values.extend(raw)
    result: set[str] = set()
    for value in values:
        try:
            basename = _safe_basename(value, field="cleanup journal")
        except CanonicalSelectorError:
            return False, set()
        if basename in allowed:
            result.add(basename)
        else:
            return False, set()
    if not result:
        # A same-version manifest with no declared owned files cannot prove
        # which stale payloads are safe to remove.  Treat it as untrusted
        # instead of silently upgrading it into a cleanup authority.
        return False, set()
    return True, result


class ArtifactPublisher:
    """Atomic in-progress/failed/complete lifecycle for a fixed payload set.

    Instantiate only after CLI, input, hash, profile, and path validation.  A
    normal :class:`Exception` publishes ``failed`` after removing all trusted
    owned payloads.  Base exceptions intentionally leave ``in_progress`` and
    any fully replaced payloads for interruption forensics.
    """

    def __init__(
        self,
        out_dir: Path,
        *,
        schema_version: str,
        tool_version: str,
        payload_schemas: Mapping[str, str],
        cleanup_payload_schemas: Mapping[str, str] | None = None,
        manifest_fields: Mapping[str, Any],
    ) -> None:
        self.out_dir = out_dir.expanduser()
        self.schema_version = schema_version
        self.tool_version = tool_version
        self.payload_schemas = dict(payload_schemas)
        self.cleanup_payload_schemas = dict(
            cleanup_payload_schemas or payload_schemas
        )
        self.manifest_fields = dict(manifest_fields)
        if MANIFEST_FILE in self.payload_schemas:
            raise CanonicalSelectorError("manifest may not self-hash")
        if not set(self.payload_schemas).issubset(self.cleanup_payload_schemas):
            raise CanonicalSelectorError(
                "current payloads must be contained in the cleanup payload universe"
            )
        for basename, schema in self.payload_schemas.items():
            if self.cleanup_payload_schemas.get(basename) != schema:
                raise CanonicalSelectorError(
                    f"cleanup schema differs for current payload: {basename}"
                )
        for basename in self.cleanup_payload_schemas:
            _safe_basename(basename, field="payload basename")
        # ``payload_schemas`` is the exact payload set published by this run.
        # ``allowed`` is the stable schema-owned cleanup universe.  Keeping the
        # two separate is essential for capability-driven tables: a rerun may
        # legitimately stop producing an optional table, while the previous
        # trusted manifest must still authorize removing that stale file.
        self.allowed = frozenset(self.cleanup_payload_schemas)
        self.cleanup: set[str] = set()
        self.completed: list[str] = []
        self.entries: list[dict[str, Any]] = []
        self.phase = "initializing"
        self._started = False

    @property
    def manifest_path(self) -> Path:
        return self.out_dir / MANIFEST_FILE

    def start(self) -> None:
        if self.out_dir.is_symlink():
            raise CanonicalSelectorError(
                f"output directory may not be a symlink: {self.out_dir}"
            )
        self.out_dir.mkdir(parents=True, exist_ok=True)
        manifest_exists = os.path.lexists(os.fspath(self.manifest_path))
        trusted, previous = _trusted_cleanup_names(
            self.manifest_path,
            schema_version=self.schema_version,
            tool_version=self.tool_version,
            allowed=self.allowed,
        )
        if manifest_exists and not trusted:
            raise CanonicalSelectorError(
                f"refusing to replace untrusted manifest: {self.manifest_path}"
            )
        existing_owned = {
            basename
            for basename in self.allowed
            if os.path.lexists(os.fspath(self.out_dir / basename))
        }
        existing_temps = {
            temporary.name
            for basename in self.allowed
            for temporary in self.out_dir.glob(f".{basename}.tmp-*")
            if os.path.lexists(os.fspath(temporary))
        }
        if existing_owned and not trusted:
            raise CanonicalSelectorError(
                "refusing to replace owned payload names without a trusted manifest: "
                f"{sorted(existing_owned)!r}"
            )
        if existing_temps and not trusted:
            raise CanonicalSelectorError(
                "refusing to replace owned temporary names without a trusted manifest: "
                f"{sorted(existing_temps)!r}"
            )
        temp_basenames = {
            basename
            for basename in self.allowed
            if any(
                os.path.lexists(os.fspath(temporary))
                for temporary in self.out_dir.glob(f".{basename}.tmp-*")
            )
        }
        cleanup_targets = existing_owned | previous | temp_basenames
        for basename in sorted(cleanup_targets):
            path = self.out_dir / basename
            if os.path.lexists(os.fspath(path)) and (
                path.is_symlink() or not path.is_file()
            ):
                raise CanonicalSelectorError(
                    f"owned output is not a regular nonsymlink file: {path}"
                )
            for temporary in self.out_dir.glob(f".{basename}.tmp-*"):
                if temporary.is_symlink() or not temporary.is_file():
                    raise CanonicalSelectorError(
                        f"owned temporary is not a regular nonsymlink file: {temporary}"
                    )
        self.cleanup = set(self.allowed if trusted else ()) | previous
        # The first run journals the fixed names before publishing any payload;
        # later interrupted runs can therefore clean them safely.
        journal = set(self.allowed)
        atomic_write_json(
            self.manifest_path,
            {
                **self.manifest_fields,
                "schema_version": self.schema_version,
                "tool_version": self.tool_version,
                "status": "in_progress",
                "phase": self.phase,
                "cleanup_owned_files": sorted(journal),
                "completed_before_failure": [],
            },
        )
        self._started = True
        self.cleanup = journal
        for basename in sorted(cleanup_targets):
            path = self.out_dir / basename
            if os.path.lexists(os.fspath(path)):
                path.unlink()
            for temporary in self.out_dir.glob(f".{basename}.tmp-*"):
                if temporary.is_file() and not temporary.is_symlink():
                    temporary.unlink()

    def _entry(self, basename: str, record_count: int) -> dict[str, Any]:
        path = self.out_dir / basename
        content_size = path.stat().st_size
        return {
            "basename": basename,
            "schema": self.payload_schemas[basename],
            "record_count": record_count,
            "byte_count": content_size,
            "sha256": sha256_file(path),
        }

    def write_json(self, basename: str, payload: Mapping[str, Any]) -> None:
        self._require_pending(basename)
        self.phase = f"writing:{basename}"
        atomic_write_json(self.out_dir / basename, payload)
        self.completed.append(basename)
        self.entries.append(self._entry(basename, 1))

    def write_jsonl(self, basename: str, rows: Iterable[Mapping[str, Any]]) -> None:
        self._require_pending(basename)
        self.phase = f"writing:{basename}"
        count = atomic_write_jsonl(self.out_dir / basename, rows)
        self.completed.append(basename)
        self.entries.append(self._entry(basename, count))

    def _require_pending(self, basename: str) -> None:
        if not self._started:
            raise CanonicalSelectorError("artifact publisher has not started")
        if basename not in self.payload_schemas or basename in self.completed:
            raise CanonicalSelectorError(f"unexpected or duplicate payload: {basename}")

    def complete(
        self,
        *,
        extra_manifest_fields: Mapping[str, Any] | None = None,
        artifact_id_excluded_fields: Iterable[str] | None = None,
    ) -> dict[str, Any]:
        if set(self.completed) != set(self.payload_schemas):
            missing = sorted(set(self.payload_schemas) - set(self.completed))
            raise CanonicalSelectorError(f"cannot complete artifact; missing {missing!r}")
        entries = sorted(self.entries, key=lambda row: str(row["basename"]))
        manifest = {
            **self.manifest_fields,
            **dict(extra_manifest_fields or {}),
            "schema_version": self.schema_version,
            "tool_version": self.tool_version,
            "status": "complete",
            "phase": "complete",
            "cleanup_owned_files": sorted(self.payload_schemas),
            "owned_files": sorted(self.payload_schemas),
            "payloads": entries,
        }
        if artifact_id_excluded_fields is not None:
            manifest["artifact_id"] = semantic_artifact_id(
                manifest, excluded_fields=artifact_id_excluded_fields
            )
        atomic_write_json(self.manifest_path, manifest)
        return manifest

    def fail(self, exc: Exception) -> None:
        if not self._started:
            return
        for basename in sorted(self.cleanup | set(self.completed)):
            path = self.out_dir / basename
            if path.is_symlink() or path.is_file():
                path.unlink()
        atomic_write_json(
            self.manifest_path,
            {
                **self.manifest_fields,
                "schema_version": self.schema_version,
                "tool_version": self.tool_version,
                "status": "failed",
                "phase": self.phase,
                "error_type": type(exc).__name__,
                "error_message": str(exc),
                "completed_before_failure": list(self.completed),
                "cleanup_owned_files": sorted(self.cleanup),
            },
        )


def ranked_top_m_top_k(
    items: Sequence[Any],
    *,
    rank_key: Any,
    k: int,
    pool_multiplier: int,
    candidate_pool_policy: str = QUALITY_TOP_M_POOL_POLICY,
) -> tuple[tuple[Any, ...], int, tuple[Any, ...]]:
    """Reconstruct a recorded pool when reading historical selector evidence."""

    if k <= 0:
        raise ValueError("k must be > 0")
    if candidate_pool_policy == QUALITY_TOP_M_POOL_POLICY and (pool_multiplier is None or pool_multiplier <= 0):
        raise ValueError("pool_multiplier must be > 0")
    if candidate_pool_policy not in CANDIDATE_POOL_POLICIES:
        raise ValueError(
            f"unsupported canonical DFT candidate pool policy: {candidate_pool_policy!r}"
        )
    if len(items) < k:
        raise ValueError(f"candidate source has {len(items)} items, fewer than requested K={k}")
    ranked = tuple(sorted(items, key=rank_key))
    pool_count = (
        len(ranked)
        if candidate_pool_policy == FULL_SOURCE_POOL_POLICY
        else min(len(ranked), pool_multiplier * k)
    )
    return ranked, pool_count, ranked[:k]


def select_recorded_dft_parents(request, *, candidate_pool_policy, pool_multiplier, dense_ranked_trace=False):
    """Replay the pool and trace format recorded by an archived selector."""
    from dataclasses import replace
    from openevolve.evolving_gym.parent_selection.ranking import select_dft_parents, dft_quality_ranking_key
    from openevolve.evolving_gym.parent_selection.quality.dft import compute_dft_quality
    from openevolve.evolving_gym.parent_selection.allocation import (
        AllocationCandidate, COVERAGE_ALLOCATION_TYPES, allocate_top_k, build_allocation_candidates,
    )
    from openevolve.evolving_gym.parent_selection.contracts import AllocationTraceRow

    result = select_dft_parents(request)
    if candidate_pool_policy == FULL_SOURCE_POOL_POLICY and not dense_ranked_trace:
        return result
    quality, _ = compute_dft_quality(request)
    ranked, count, _ = ranked_top_m_top_k(quality, rank_key=dft_quality_ranking_key, k=request.k,
                                        pool_multiplier=pool_multiplier, candidate_pool_policy=candidate_pool_policy)
    pool = (build_allocation_candidates(ranked[:count], initial_state_ids=request.initial_state_ids,
                                       lineage_weighting=request.lineage_weighting)
            if request.allocation_type in COVERAGE_ALLOCATION_TYPES
            else tuple(AllocationCandidate(row, (), ()) for row in ranked[:count]))
    selected, trace = allocate_top_k(pool, k=request.k, allocation_type=request.allocation_type, lc_lambda=request.lc_lambda)
    if dense_ranked_trace and request.allocation_type == "ranked_topk":
        trace = tuple(AllocationTraceRow(slot=slot, state_id=row.candidate.state_id,
                                        marginal=row.q_dft, allocation_score=row.q_dft,
                                        slot_rank=rank, selected=rank == 1,
                                        covered_best_before=(), covered_best_after=())
                      for slot in range(request.k) for rank, row in enumerate(ranked[slot:count], 1))
    allocations = {row.quality.candidate.state_id: row for row in pool}
    slots = {state_id: slot for slot, state_id in enumerate(selected)}
    winners = {row.state_id: row for row in trace if row.selected}
    rows = tuple(replace(row, pool_rank=row.source_rank if row.state_id in allocations else None,
                         in_candidate_pool=row.state_id in allocations, selected_slot=slots.get(row.state_id),
                         allocation_feature_path=allocations[row.state_id].feature_path if row.state_id in allocations else (),
                         allocation_phi=allocations[row.state_id].phi if row.state_id in allocations else (),
                         selected_marginal=winners[row.state_id].marginal if row.state_id in winners else None,
                         selected_allocation_score=winners[row.state_id].allocation_score if row.state_id in winners else None,
                         selected_slot_rank=1 if row.state_id in winners else None)
                 for row in result.ranked_candidates)
    return replace(result, ranked_candidates=rows, selected_state_ids=selected, allocation_trace_rows=trace,
                   diagnostics=replace(result.diagnostics, candidate_pool_count=count, candidate_pool_policy=candidate_pool_policy))
