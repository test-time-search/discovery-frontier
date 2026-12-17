"""Canonical analysis views of Execution Evidence V2.

The adapter validates identities, types, primary keys and lineage shape while
preserving producer-attested values. Formula parity and selector analysis
belong to the observed-execution audit and replay evaluators.

The canonical view separates source facts from actual execution attestation:

* source facts are the candidate/archive inputs on which a decision operated;
* actual attestation is what the producer says it scored, ranked, and selected.

Keeping those objects separate lets an offline audit independently recompute an
expected decision without mutating or relabelling the archived evidence.
"""

from __future__ import annotations

import json
import math
from collections import defaultdict
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, fields
from enum import Enum
from pathlib import Path
from typing import Any

from tools.tt_audit_io import finite_float, read_json
from tools.tt_canonical_selector.execution_evidence_adapter import ExecutionEvidenceV2Adapter
from tools.tt_canonical_selector.common import (
    FULL_SOURCE_POOL_POLICY,
    QUALITY_TOP_M_POOL_POLICY,
    CanonicalSelectorError,
)
from tools.tt_canonical_selector.genealogy import (
    GenealogyError,
    validate_lineage_evidence,
)


class EvidenceAdapterError(CanonicalSelectorError):
    """A raw attempt cannot be mapped to canonical execution evidence."""


class FieldOwner(str, Enum):
    """Ownership classes for canonical evidence and its derived analyses."""

    SOURCE_FACT = "source_fact"
    EXECUTION_ATTESTATION = "execution_attestation"
    HISTORICAL_PROVENANCE = "historical_provenance"
    DERIVED_ANALYSIS = "derived_analysis"


FIELD_OWNERSHIP_CONTRACT_VERSION = "canonical_evidence_field_ownership_v1"
RAW_ADAPTER_REGISTRY_VERSION = "canonical_raw_adapter_registry_v1"


@dataclass(frozen=True)
class FieldOwnership:
    """Top-level persistence rule for a canonical evidence field family."""

    owner: FieldOwner
    producer_persisted: bool
    canonical_source_persisted: bool
    description: str


FIELD_OWNERSHIP_CONTRACT: Mapping[str, FieldOwnership] = {
    "identity": FieldOwnership(
        FieldOwner.SOURCE_FACT,
        True,
        True,
        "run, rollout, attempt, selection-batch, and record identities",
    ),
    "execution_configuration": FieldOwnership(
        FieldOwner.SOURCE_FACT,
        True,
        True,
        "component IDs, versions, horizon, K, R, pool size, and runtime context",
    ),
    "candidate_snapshot": FieldOwnership(
        FieldOwner.SOURCE_FACT,
        True,
        True,
        "archive position, value, genealogy, and quality sufficient statistics",
    ),
    "child_attempt": FieldOwnership(
        FieldOwner.SOURCE_FACT,
        True,
        True,
        "observed child identity, outcome, evaluation, and infrastructure facts",
    ),
    "runtime_event": FieldOwnership(
        FieldOwner.SOURCE_FACT,
        True,
        True,
        "ordered sampler/runtime event facts and causal or subject-origin FKs",
    ),
    "parent_snapshot": FieldOwnership(
        FieldOwner.SOURCE_FACT,
        True,
        True,
        "prompt-time selected-parent value, score, hashes, and refresh provenance",
    ),
    "candidate_scoring": FieldOwnership(
        FieldOwner.EXECUTION_ATTESTATION,
        True,
        True,
        "actual q, prior, branch, rank, tie, and pool values used by execution",
    ),
    "parent_selection": FieldOwnership(
        FieldOwner.EXECUTION_ATTESTATION,
        True,
        True,
        "actual selected parent and slot order",
    ),
    "allocation_step": FieldOwnership(
        FieldOwner.EXECUTION_ATTESTATION,
        True,
        True,
        "actual per-slot candidate marginal, score, residual, and winner",
    ),
    "historical_method_identity": FieldOwnership(
        FieldOwner.HISTORICAL_PROVENANCE,
        True,
        True,
        "original schema, component, and historical formula identity without relabelling",
    ),
    "tree_or_genealogy_aggregate": FieldOwnership(
        FieldOwner.DERIVED_ANALYSIS,
        False,
        False,
        "depth distributions, branching, leaf counts, LCA, and tree distance",
    ),
    "selector_analysis": FieldOwnership(
        FieldOwner.DERIVED_ANALYSIS,
        False,
        False,
        "recomputed parity, coverage geometry, regret, calibration, and sensitivity",
    ),
    "outcome_analysis": FieldOwnership(
        FieldOwner.DERIVED_ANALYSIS,
        False,
        False,
        "best trajectories, candidate fate, redundancy, decay, and critical recall",
    ),
    "analysis_eligibility": FieldOwnership(
        FieldOwner.DERIVED_ANALYSIS,
        False,
        False,
        "paper or analysis eligibility and capability publication decisions",
    ),
}

DERIVED_ONLY_FIELD_FAMILIES = frozenset(
    name
    for name, rule in FIELD_OWNERSHIP_CONTRACT.items()
    if rule.owner is FieldOwner.DERIVED_ANALYSIS
)


def field_ownership_contract() -> dict[str, Any]:
    """Return a canonical-JSON-ready copy for manifests and contract tests."""

    return {
        "schema_version": FIELD_OWNERSHIP_CONTRACT_VERSION,
        "field_families": {
            name: {
                "owner": rule.owner.value,
                "producer_persisted": rule.producer_persisted,
                "canonical_source_persisted": rule.canonical_source_persisted,
                "description": rule.description,
            }
            for name, rule in sorted(FIELD_OWNERSHIP_CONTRACT.items())
        },
    }


EXECUTION_EVIDENCE_V2_ONLINE_ADAPTERS = frozenset(
    {
        ("execution_evidence_v2", "canonical_dft.ranked_topk"),
        ("execution_evidence_v2", "canonical_dft.hard_lineage_greedy"),
        ("execution_evidence_v2", "max_selector_v1"),
    }
)
# Analysis-facing rows have one version-neutral schema per record family.  A
# source adapter must represent unavailable evidence as null (or an empty
# extension/reference list), rather than silently changing the public key set.
# Consumers need not know the layout of the underlying V2 typed records.
CANONICAL_ATTEMPT_FACT_FIELDS = frozenset(
    {
        "run_id",
        "rollout_id",
        "attempt_uuid",
        "attempt_index",
        "invocation_id",
        "source_fact_scope",
        "typed_extensions",
    }
)
CANONICAL_MANIFEST_FIELDS = frozenset(
    {
        "source_schema_version", "source_selector_schema_version", "adapter_id",
        "run_id", "rollout_id", "attempt_uuid", "selection_batch_id",
        "attempt_index", "invocation_id", "allocation_type", "k", "r_target",
        "pool_multiplier", "frontier_prior_c", "quality_component_id",
        "quality_formula_id", "allocation_component_id",
        "runtime_update_component_id", "source_quality_formula_id",
        "source_historical_formula_id", "source_quality_semantics",
        "effective_lambda", "lambda_policy_attestation", "lambda_total_rollouts",
        "lambda_progress", "problem_root_id", "allocation_topology_policy", "lineage_weighting",
        "candidate_pool_policy", "candidate_source_policy",
        "write_completion_status", "pending_state", "selection_batch_count",
        "selection_call_indices_seen", "target_selected_parent_count",
        "expected_parent_slots", "selected_parent_count", "realized_parent_count",
        "family", "task_profile", "task_id", "model", "baseline_semantics",
        "raw_score_provenance", "raw_score_direction",
        "failure_raw_score_semantics", "history_bundle_count",
        "history_observation_policy",
        "history_cutoff_policy", "reference_child_reward_count",
        "reference_ready", "current_frontier_value", "row_counts",
        "typed_batch_attestations", "attempt_extensions", "run_provenance",
    }
)
PUCT_CANONICAL_MANIFEST_FIELDS = frozenset(
    {
        "source_schema_version",
        "source_selector_schema_version",
        "selector_family",
        "adapter_id",
        "run_id",
        "rollout_id",
        "attempt_uuid",
        "selection_batch_id",
        "attempt_index",
        "invocation_id",
        "allocation_type",
        "lineage_policy",
        "allocation_trace_scope",
        "selection_shortfall_reason",
        "requested_parent_count",
        "actual_selected_parent_count",
        "sampling_count",
        "candidate_source_count",
        "candidate_pool_count",
        "candidate_pool_policy",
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
        "candidate_source_component_id",
        "quality_component_id",
        "pool_policy_component_id",
        "allocation_component_id",
        "runtime_update_component_id",
        "write_completion_status",
        "pending_state",
        "selection_batch_count",
        "selection_call_indices_seen",
        "family",
        "task_profile",
        "task_id",
        "model",
        "baseline_semantics",
        "raw_score_provenance",
        "raw_score_direction",
        "failure_raw_score_semantics",
        "row_counts",
        "typed_batch_attestations",
        "attempt_extensions",
        "run_provenance",
    }
)
CANONICAL_STATE_FACT_FIELDS = frozenset(
    {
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
    }
)
CANONICAL_CANDIDATE_FIELDS = frozenset(
    {
        "run_id", "rollout_id", "attempt_uuid", "selection_batch_id",
        "candidate_snapshot_id", "candidate_state_id", "candidate_program_id",
        "archive_index", "rank_state_value", "value_is_finite",
        "historical_depth", "retained_depth", "historical_lineage_path",
        "retained_lineage_path", "historical_path_source",
        "retained_path_source", "lineage_path_source",
        "lineage_truncated_by_retention", "root_state_id", "parent_state_id",
        "retained_parent_state_id", "is_initial_state", "state_role",
        "origin_child_attempt_id", "origin_child_attempt_scope",
        "insertion_ordinal", "state_extensions",
        "exact_evidence_count", "exact_tail_mean", "quality_score",
        "parent_prior", "parent_prior_source", "parent_prior_fallback_used",
        "quality_branch", "frontier_prior_reason", "source_rank", "pool_rank",
        "quality_tie_group_size", "in_candidate_pool", "selected_slot",
        "allocation_feature_path", "allocation_phi", "reference_ready",
        "lineage_evidence_mass_sum", "lineage_evidence_mass_l2",
        "lineage_evidence_max_overlap", "lineage_evidence_record_count",
        "puct_score", "puct_q", "puct_bonus", "puct_visit_count",
        "typed_extensions",
    }
)
CANONICAL_PARENT_SELECTION_FIELDS = frozenset(
    {
        "run_label", "run_id", "rollout_id", "attempt_uuid",
        "selection_batch_id", "selector_slot", "parent_selection_id",
        "candidate_snapshot_id", "selected_state_id", "selection_status",
        "selection_status_reason", "selector_name", "parent_selector",
        "candidate_count_total", "candidate_pool_size_before_slot",
        "history_cutoff_rollout_id", "initial_state_refresh_applied",
        "current_frontier_value", "ftba_quality_semantics",
        "ftba_threshold_policy", "ftba_threshold_value_current",
        "prompt_parent_code_hash", "prompt_parent_construction_hash",
        "prompt_parent_raw_score", "prompt_parent_value",
        "prompt_snapshot_source", "rank_code_hash", "rank_construction_hash",
        "rank_raw_score", "rank_state_value", "selected_program_id",
        "selected_parent_state_id", "selected_historical_depth",
        "selected_retained_depth", "historical_lineage_path",
        "retained_lineage_path", "historical_path_source",
        "retained_path_source", "lineage_path_source",
        "lineage_truncated_by_retention", "source_rank_state_value",
        "source_selected_q", "source_selected_rank",
        "source_selected_pool_rank", "selected_parent_prior",
        "selected_quality_branch", "selected_frontier_prior_reason",
        "selected_exact_evidence_count", "selected_exact_tail_mean",
        "selected_puct_score", "selected_puct_Q", "selected_puct_bonus",
        "selected_puct_n", "typed_extensions",
    }
)
CANONICAL_ALLOCATION_STEP_FIELDS = frozenset(
    {
        "run_id", "rollout_id", "attempt_uuid", "selection_batch_id",
        "allocation_step_id", "slot", "candidate_snapshot_id",
        "candidate_state_id", "allocation_type", "marginal_gain",
        "allocation_score", "slot_rank", "selected_at_slot",
        "residual_before", "residual_after", "effective_lambda",
        "covered_best_before", "covered_best_after",
        "typed_extensions",
    }
)
CANONICAL_CHILD_ATTEMPT_FIELDS = frozenset(
    {
        "run_label", "run_id", "rollout_id", "attempt_uuid",
        "selection_batch_id", "parent_selection_id", "parent_state_id",
        "child_attempt_id", "rollout_idx_within_parent",
        "source_child_row_index", "child_state_id", "child_program_id",
        "raw_score", "raw_score_is_finite", "sampler_reward",
        "sampler_reward_is_finite", "archived_sampler_reward",
        "objective_value", "correctness", "evaluation_status",
        "infrastructure_status", "child_outcome_evidence_version",
        "evaluation_metrics", "numeric_correctness_observation",
        "child_outcome_operational", "child_outcome_sampler_update",
        "evaluation_completed", "infra_error_phase",
        "infra_excluded", "evidence_source", "entered_parent_buffer_immediate",
        "entered_train_batch", "sampler_outcome_immediate",
        "tt_update_status", "rejection_reason", "disposition_event_id",
        "disposition_event_version", "disposition_occurred_at_unix_s",
        "disposition_evidence_scope", "train_reward_observation",
        "train_reward_source_key", "response_attestation",
        "operational_disposition", "sampler_update_disposition",
        "disposition_typed_extensions", "typed_extensions",
    }
)
CANONICAL_RUNTIME_EVENT_FIELDS = frozenset(
    {
        "run_label", "run_id", "rollout_id", "attempt_uuid", "event_index",
        "sampler_event_id", "event_version", "occurred_at_unix_s",
        "selection_batch_id", "event_category", "event_stage", "event_reason",
        "event_time_order", "buffer_entry_phase", "stats_update_source",
        "stats_update_applies_before_buffer_filter", "topk_update_semantics",
        "buffer_size_before", "buffer_size_after", "max_buffer_size",
        "trigger_child_state_id", "child_attempt_id", "parent_selection_id",
        "parent_state_id", "causal_references", "subject_references",
        "subject_child_attempt_id", "subject_child_attempt_scope",
        "subject_parent_selection_id", "subject_parent_selection_scope",
        "subject_parent_state_id", "subject_state_id",
        "subject_selection_batch_id", "subject_selection_batch_scope",
        "subject_raw_score", "subject_value", "subject_program_id",
        "subject_code_hash", "subject_construction_hash",
        "subject_historical_lineage_path", "subject_retained_lineage_path",
        "subject_historical_depth", "subject_retained_depth",
        "subject_lineage_truncated_by_retention", "ftba_child_sampler_reward",
        "ftba_evaluation_completed", "ftba_infra_error_phase", "puct_T_before",
        "puct_T_after", "m_before", "m_after", "affected_visit_n_before_after",
        "affected_visit_state_ids", "affected_m_state_id", "typed_extensions",
    }
)
CANONICAL_GENERATION_EDGE_FIELDS = frozenset(
    {
        "run_label",
        "run_id",
        "generation_rollout_id",
        "attempt_uuid",
        "event_index",
        "child_state_id",
        "parent_state_id",
        "child_attempt_id",
        "parent_selection_id",
        "edge_evidence_source",
    }
)


def _fixed_schema_row(
    row: Mapping[str, Any],
    *,
    fields: frozenset[str],
    field: str,
) -> dict[str, Any]:
    """Return one fixed-schema row and fail if an adapter forgot ownership."""

    unknown = set(row) - fields
    if unknown:
        raise EvidenceAdapterError(
            f"{field} has unowned canonical fields {sorted(unknown)!r}"
        )
    result = {name: row.get(name) for name in sorted(fields)}
    for name in ("typed_extensions", "causal_references", "subject_references"):
        if name in fields and result[name] is None:
            result[name] = []
    return result


def raw_adapter_registry() -> dict[str, Any]:
    """Return the supported raw adapter registry in canonical JSON shape."""

    adapters = [
        {
            "adapter_id": "execution_evidence_v2_canonical_dft",
            "raw_schema_version": "execution_evidence_v2",
            "selector_schema_version": selector_schema,
            "allocation_type": allocation_type,
            "field_mapping": {
                "k": "selection_batch.requested_parent_count",
                "r_target": "selection_batch.sampling_count",
                "pool_multiplier": (
                    "selection_batch.attestation[canonical_dft.selection_batch]."
                    "candidate_pool_multiplier"
                ),
                "frontier_prior_c": (
                    "selection_batch.attestation[canonical_dft.selection_batch]."
                    "frontier_prior_c"
                ),
                "archive_index": "candidate_snapshot.archive_index",
            },
        }
        for selector_schema, allocation_type in (
            ("canonical_dft.ranked_topk", "ranked_topk"),
            ("canonical_dft.hard_lineage_greedy", "ranked_greedy_hard_lineage"),
            ("max_selector_v1", "max"),
        )
    ]
    return {
        "schema_version": RAW_ADAPTER_REGISTRY_VERSION,
        "adapters": adapters,
    }


@dataclass(frozen=True)
class SourceContract:
    """Canonical execution configuration copied from a raw manifest."""

    adapter_id: str
    raw_schema_version: str
    selector_schema_version: str
    allocation_type: str
    k: int
    r_target: int
    pool_multiplier: int | None
    frontier_prior_c: float
    quality_component_id: str | None
    allocation_component_id: str
    runtime_update_component_id: str | None
    candidate_pool_policy: str = QUALITY_TOP_M_POOL_POLICY
    lineage_weighting: str = "inverse_depth"


@dataclass(frozen=True)
class AttemptIdentity:
    run_id: str
    rollout_id: int
    attempt_uuid: str
    selection_batch_id: str


@dataclass(frozen=True)
class ObservedAttemptHeader:
    """Attempt identity read during cohort preflight."""

    run_id: str
    total_rollouts: int
    rollout_id: int
    attempt_uuid: str


@dataclass(frozen=True)
class CandidateSourceFact:
    """Irreducible candidate/archive input, independent of selector output."""

    state_id: str
    program_id: str | None
    archive_index: int
    rank_state_value: float | None
    historical_depth: int
    retained_depth: int
    historical_lineage_path: tuple[str, ...]
    retained_lineage_path: tuple[str, ...]
    lineage_path_source: str | None
    lineage_truncated_by_retention: bool
    parent_state_id: str | None
    is_initial_state: bool
    exact_evidence_count: int
    exact_tail_mean: float | None
    historical_path_source: str | None = None
    retained_path_source: str | None = None
    state_role: str | None = None
    retained_parent_state_id: str | None = None
    origin_child_attempt_id: str | None = None
    origin_child_attempt_scope: str | None = None
    insertion_ordinal: int | None = None
    state_extensions: tuple[Mapping[str, Any], ...] = ()


@dataclass(frozen=True)
class CandidateExecutionAttestation:
    """Producer-recorded score/rank/pool result for one candidate."""

    state_id: str
    q: float | None
    parent_prior: float | None
    parent_prior_source: str | None
    parent_prior_fallback_used: bool | None
    quality_branch: str | None
    frontier_prior_reason: str | None
    source_rank: int | None
    pool_rank: int | None
    q_tie_group_size: int | None
    in_candidate_pool: bool | None
    selected_slot: int | None
    allocation_feature_path: tuple[str, ...]
    allocation_phi: tuple[tuple[str, float], ...]
    candidate_snapshot_id: str | None = None


@dataclass(frozen=True)
class ParentSelectionAttestation:
    selector_slot: int
    parent_selection_id: str
    selected_state_id: str
    selection_status: str
    selection_status_reason: str | None
    candidate_snapshot_id: str | None = None


@dataclass(frozen=True)
class AllocationStepAttestation:
    selector_slot: int
    candidate_state_id: str
    allocation_type: str
    marginal: float
    allocation_score: float
    slot_rank: int
    selected_at_slot: bool
    residual_before: tuple[tuple[str, float], ...]
    residual_after: tuple[tuple[str, float], ...]
    covered_best_before: tuple[tuple[str, float], ...]
    covered_best_after: tuple[tuple[str, float], ...]
    effective_lambda: float | None
    allocation_step_id: str | None = None
    candidate_snapshot_id: str | None = None


@dataclass(frozen=True)
class CanonicalSourceFacts:
    identity: AttemptIdentity
    contract: SourceContract
    candidates: tuple[CandidateSourceFact, ...]


@dataclass(frozen=True)
class ActualExecutionAttestation:
    identity: AttemptIdentity
    candidates: tuple[CandidateExecutionAttestation, ...]
    parent_selections: tuple[ParentSelectionAttestation, ...]
    allocation_steps: tuple[AllocationStepAttestation, ...]

    @property
    def selected_state_ids(self) -> tuple[str, ...]:
        return tuple(row.selected_state_id for row in self.parent_selections)


@dataclass(frozen=True)
class CanonicalAttemptEvidence:
    source: CanonicalSourceFacts
    actual: ActualExecutionAttestation


def _archive_membership_rows(rows):
    """Keep both V2 membership phases without rereading or deep-copying proxies."""
    return tuple(
        {**{field.name: getattr(row, field.name) for field in fields(row)
            if field.name != "extensions"},
         "extensions": _typed_extensions_json(row.extensions)}
        for row in rows
    )


@dataclass(frozen=True)
class CanonicalRuntimeLedgers:
    """Source child/event facts normalized without producing analysis tables."""

    identity: AttemptIdentity
    parent_selections: tuple[dict[str, Any], ...]
    child_attempts: tuple[dict[str, Any], ...]
    sampler_events: tuple[dict[str, Any], ...]
    generation_edges: tuple[dict[str, Any], ...]
    attempt_facts: tuple[dict[str, Any], ...] = ()
    state_facts: tuple[dict[str, Any], ...] = ()
    sampler_event_scope: str = "unavailable"
    archive_memberships: tuple[dict[str, Any], ...] = ()


@dataclass(frozen=True)
class CanonicalObservedAttempt:
    """Analysis-facing projection of one observed execution attempt."""

    path: Path
    manifest: Mapping[str, Any]
    candidates: tuple[Mapping[str, Any], ...]
    selectors: tuple[Mapping[str, Any], ...]
    children: tuple[Mapping[str, Any], ...]
    events: tuple[Mapping[str, Any], ...]
    allocation_slot_trace: tuple[Mapping[str, Any], ...]
    canonical: CanonicalAttemptEvidence
    runtime: CanonicalRuntimeLedgers
    source_kind: str


@dataclass(frozen=True)
class PuctSourceContract:
    """Exact strategy contract for canonical PUCT execution evidence."""

    adapter_id: str
    raw_schema_version: str
    selector_family: str
    selector_schema_version: str
    allocation_type: str
    lineage_policy: str
    allocation_trace_scope: str
    requested_parent_count: int
    sampling_count: int
    candidate_pool_policy: str
    puct_c: float
    q_formula_id: str
    prior_formula_id: str
    scale_formula_id: str
    score_formula_id: str
    sort_formula_id: str
    value_span_floor: float
    candidate_source_component_id: str
    quality_component_id: str
    pool_policy_component_id: str
    allocation_component_id: str
    runtime_update_component_id: str


@dataclass(frozen=True)
class PuctSelectionBatchAttestation:
    selection_batch_id: str
    call_index: int
    requested_parent_count: int
    actual_selected_parent_count: int
    sampling_count: int
    candidate_source_count: int
    candidate_pool_count: int
    selection_shortfall_reason: str | None
    puct_total_count: int
    puct_scale_scope: str
    puct_scale_value: float
    typed_extensions: tuple[Mapping[str, Any], ...]


@dataclass(frozen=True)
class PuctCandidateAttestation:
    candidate_snapshot_id: str
    state_id: str
    program_id: str | None
    archive_index: int
    state_value: float
    historical_depth: int
    retained_depth: int
    historical_lineage_path: tuple[str, ...]
    retained_lineage_path: tuple[str, ...]
    historical_path_source: str
    retained_path_source: str
    lineage_truncated_by_retention: bool
    historical_parent_state_id: str | None
    retained_parent_state_id: str | None
    is_initial_state: bool
    state_role: str
    origin_child_attempt_id: str | None
    origin_child_attempt_scope: str
    insertion_ordinal: int
    selection_score: float
    puct_q: float
    q_source: str
    rank_prior: float
    puct_bonus: float
    visit_count: int
    puct_m: float | None
    source_rank: int
    tie_group_size: int
    selected_slot: int | None
    state_extensions: tuple[Mapping[str, Any], ...]
    typed_extensions: tuple[Mapping[str, Any], ...]


@dataclass(frozen=True)
class PuctAllocationStepAttestation:
    allocation_step_id: str
    selector_slot: int
    candidate_snapshot_id: str
    candidate_state_id: str
    allocation_score: float
    selected_at_slot: bool
    typed_extensions: tuple[Mapping[str, Any], ...]


@dataclass(frozen=True)
class PuctCanonicalAttemptEvidence:
    identity: AttemptIdentity
    contract: PuctSourceContract
    batch: PuctSelectionBatchAttestation
    candidates: tuple[PuctCandidateAttestation, ...]
    parent_selections: tuple[ParentSelectionAttestation, ...]
    allocation_steps: tuple[PuctAllocationStepAttestation, ...]

    @property
    def selected_state_ids(self) -> tuple[str, ...]:
        return tuple(row.selected_state_id for row in self.parent_selections)


@dataclass(frozen=True)
class PuctObservedAttempt:
    """Discriminated observed facade; never masquerades as canonical DFT."""

    path: Path
    manifest: Mapping[str, Any]
    candidates: tuple[Mapping[str, Any], ...]
    selectors: tuple[Mapping[str, Any], ...]
    children: tuple[Mapping[str, Any], ...]
    events: tuple[Mapping[str, Any], ...]
    allocation_slot_trace: tuple[Mapping[str, Any], ...]
    canonical: PuctCanonicalAttemptEvidence
    runtime: CanonicalRuntimeLedgers
    source_kind: str = "execution_evidence_v2"
    selector_family: str = "canonical_puct"


@dataclass(frozen=True)
class ObservedOutcomeView:
    """Canonical observed raw-score series from one authoritative raw run.

    ``rollout_best`` and ``cumulative_best`` are projections of observed child
    outcomes only.  They are never attached to a replay-evaluated policy.  The
    path is provenance; ``metric_identity`` is the path-independent comparison
    contract used by presentation consumers.
    """

    source_root: Path
    run_id: str
    rollout_best: tuple[tuple[int, float], ...]
    cumulative_best: tuple[tuple[int, float], ...]
    direction: str
    metric_identity: tuple[tuple[str, Any], ...]
    display_metadata: tuple[tuple[str, str], ...]
    historical_provenance: tuple[tuple[str, str], ...]


_OUTCOME_METRIC_IDENTITY_FIELDS = (
    "family",
    "task_profile",
    "raw_score_provenance",
    "failure_raw_score_semantics",
    "raw_score_direction",
    "total_rollouts",
)


def adapt_observed_outcome_run(
    path: Path,
    total_rollouts: int,
    direction: str,
) -> ObservedOutcomeView:
    """Project observed V2 child scores using the run's attested direction."""

    if type(total_rollouts) is not int or total_rollouts <= 0:
        raise EvidenceAdapterError("total_rollouts must be a positive integer")
    if direction not in {"minimize", "maximize"}:
        raise EvidenceAdapterError("direction must be 'minimize' or 'maximize'")
    attempt_paths = find_observed_attempt_dirs(path, total_rollouts=total_rollouts)
    source_root = resolve_observed_root(path).resolve(strict=True)

    rollout_best: list[tuple[int, float]] = []
    cumulative_best: list[tuple[int, float]] = []
    running_best: float | None = None
    stable_metadata: dict[str, Any] | None = None
    stable_provenance: dict[str, str] | None = None
    stable_run_id: str | None = None

    for expected_rollout, attempt_path in enumerate(attempt_paths):
        observed = load_observed_attempt(attempt_path)
        manifest = observed.manifest
        run_id = manifest["run_id"]
        if manifest["rollout_id"] != expected_rollout:
            raise EvidenceAdapterError(
                f"expected rollout {expected_rollout}, observed {manifest['rollout_id']!r}"
            )
        if manifest["raw_score_direction"] != direction:
            raise EvidenceAdapterError(
                f"run direction {manifest['raw_score_direction']!r} conflicts with {direction!r}"
            )
        metadata = {
            field: manifest[field]
            for field in (
                "family", "task_profile", "raw_score_provenance",
                "failure_raw_score_semantics", "raw_score_direction", "model",
                "baseline_semantics",
            )
        }
        metadata["total_rollouts"] = total_rollouts
        provenance = {
            "adapter_id": manifest["adapter_id"],
            "raw_schema_version": manifest["source_schema_version"],
            "selector_schema_version": manifest["source_selector_schema_version"],
        }
        if stable_metadata is None:
            stable_metadata = metadata
            stable_provenance = provenance
            stable_run_id = run_id
        elif (
            metadata != stable_metadata
            or provenance != stable_provenance
            or run_id != stable_run_id
        ):
            raise EvidenceAdapterError("raw run changes metric or schema identity across rollouts")

        values = [row["raw_score"] for row in observed.children if row["raw_score_is_finite"]]
        if values:
            step_best = min(values) if direction == "minimize" else max(values)
            running_best = (
                step_best
                if running_best is None
                else min(running_best, step_best)
                if direction == "minimize"
                else max(running_best, step_best)
            )
            rollout_best.append((expected_rollout, step_best))
        if running_best is not None:
            cumulative_best.append((expected_rollout, running_best))

    if not cumulative_best:
        raise EvidenceAdapterError("raw run contains no finite raw score")
    assert stable_metadata is not None
    assert stable_provenance is not None
    assert stable_run_id is not None
    for field in _OUTCOME_METRIC_IDENTITY_FIELDS:
        value = stable_metadata[field]
        if field == "total_rollouts":
            continue
        if not isinstance(value, str) or not value:
            raise EvidenceAdapterError(f"raw run lacks stable {field}")
    return ObservedOutcomeView(
        source_root=source_root,
        run_id=stable_run_id,
        rollout_best=tuple(rollout_best),
        cumulative_best=tuple(cumulative_best),
        direction=direction,
        metric_identity=tuple(
            (field, stable_metadata[field]) for field in _OUTCOME_METRIC_IDENTITY_FIELDS
        ),
        display_metadata=(
            ("model", str(stable_metadata.get("model") or "unknown")),
            (
                "baseline_semantics",
                str(stable_metadata.get("baseline_semantics") or "unknown"),
            ),
        ),
        historical_provenance=tuple(sorted(stable_provenance.items())),
    )


def _nonempty(value: Any, *, field: str) -> str:
    if not isinstance(value, str) or not value:
        raise EvidenceAdapterError(f"{field} must be a non-empty string")
    return value


def _integer(value: Any, *, field: str, minimum: int = 0) -> int:
    if type(value) is not int or value < minimum:
        raise EvidenceAdapterError(f"{field} must be an integer >= {minimum}")
    return value


def _finite(value: Any, *, field: str, nullable: bool = False) -> float | None:
    result = finite_float(value)
    if result is None:
        if nullable and value is None:
            return None
        raise EvidenceAdapterError(f"{field} must be finite")
    return result


def _optional_integer(value: Any, *, field: str, minimum: int = 0) -> int | None:
    if value is None:
        return None
    return _integer(value, field=field, minimum=minimum)


def _optional_text(value: Any, *, field: str) -> str | None:
    if value is None:
        return None
    if not isinstance(value, str) or not value:
        raise EvidenceAdapterError(f"{field} must be a non-empty string or null")
    return value


def _string_path(value: Any, *, field: str) -> tuple[str, ...]:
    if value in (None, []):
        return ()
    if not isinstance(value, (list, tuple)) or any(
        not isinstance(item, str) or not item for item in value
    ):
        raise EvidenceAdapterError(f"{field} must be a list of non-empty strings")
    if len(value) != len(set(value)):
        raise EvidenceAdapterError(f"{field} must not contain duplicate IDs")
    return tuple(value)


def _residuals(value: Any, *, field: str) -> tuple[tuple[str, float], ...]:
    if not isinstance(value, list):
        raise EvidenceAdapterError(f"{field} must be a list")
    result: list[tuple[str, float]] = []
    seen: set[str] = set()
    for index, item in enumerate(value):
        if not isinstance(item, dict):
            raise EvidenceAdapterError(f"{field}[{index}] must be an object")
        feature_id = _nonempty(item.get("feature_id"), field=f"{field}[{index}].feature_id")
        if feature_id in seen:
            raise EvidenceAdapterError(f"{field} contains duplicate feature IDs")
        seen.add(feature_id)
        residual = _finite(item.get("residual"), field=f"{field}[{index}].residual")
        assert residual is not None
        result.append((feature_id, residual))
    return tuple(result)


def _covered_best(value: Any, *, field: str) -> tuple[tuple[str, float], ...]:
    if not isinstance(value, (list, tuple)):
        raise EvidenceAdapterError(f"{field} must be a list")
    result: list[tuple[str, float]] = []
    seen: set[str] = set()
    for index, item in enumerate(value):
        if not isinstance(item, Mapping):
            raise EvidenceAdapterError(f"{field}[{index}] must be an object")
        feature_id = _nonempty(
            item.get("feature_id"), field=f"{field}[{index}].feature_id"
        )
        if feature_id in seen:
            raise EvidenceAdapterError(f"{field} contains duplicate feature IDs")
        seen.add(feature_id)
        covered = _finite(
            item.get("covered_best"), field=f"{field}[{index}].covered_best"
        )
        assert covered is not None
        result.append((feature_id, covered))
    return tuple(result)


def _phi(value: Any, *, field: str) -> tuple[tuple[str, float], ...]:
    if value in (None, []):
        return ()
    if not isinstance(value, list):
        raise EvidenceAdapterError(f"{field} must be a list")
    result: list[tuple[str, float]] = []
    seen: set[str] = set()
    for index, item in enumerate(value):
        if not isinstance(item, dict):
            raise EvidenceAdapterError(f"{field}[{index}] must be an object")
        feature_id = _nonempty(item.get("feature_id"), field=f"{field}[{index}].feature_id")
        if feature_id in seen:
            raise EvidenceAdapterError(f"{field} contains duplicate feature IDs")
        seen.add(feature_id)
        weight = _finite(item.get("weight"), field=f"{field}[{index}].weight")
        assert weight is not None
        result.append((feature_id, weight))
    return tuple(result)


def validate_attempt_runtime_ledger_identities(
    *,
    identity: AttemptIdentity,
    parent_selections: Sequence[Mapping[str, Any]],
    child_attempts: Sequence[Mapping[str, Any]],
    sampler_events: Sequence[Mapping[str, Any]],
    generation_edges: Sequence[Mapping[str, Any]],
) -> None:
    """Bind source ledgers without conflating child, event, and edge identity.

    A child can have an identified transient state without being inserted.  A
    generation edge therefore exists if and only if an ``inserted`` event
    attests it, and the edge must resolve through that event to the same child
    attempt and parent selection.
    """

    def require_attempt_identity(
        row: Mapping[str, Any], *, field: str, rollout_field: str = "rollout_id"
    ) -> None:
        expected = {
            "run_id": identity.run_id,
            rollout_field: identity.rollout_id,
            "attempt_uuid": identity.attempt_uuid,
        }
        for key, value in expected.items():
            if row.get(key) != value:
                raise EvidenceAdapterError(
                    f"{field} {key} disagrees with canonical attempt identity"
                )

    def reference_map(
        event: Mapping[str, Any], *, field: str
    ) -> dict[str, str]:
        raw = event.get(field)
        if not isinstance(raw, list):
            raise EvidenceAdapterError(f"runtime event {field} must be a list")
        result: dict[str, str] = {}
        for reference in raw:
            if not isinstance(reference, Mapping):
                raise EvidenceAdapterError(
                    f"runtime event {field} contains a non-object"
                )
            kind = _nonempty(
                reference.get("record_kind"),
                field=f"runtime_event.{field}.record_kind",
            )
            record_id = _nonempty(
                reference.get("record_id"),
                field=f"runtime_event.{field}.record_id",
            )
            if kind in result:
                raise EvidenceAdapterError(
                    f"runtime event {field} repeats {kind!r}"
                )
            result[kind] = record_id
        return result

    parent_by_id: dict[str, Mapping[str, Any]] = {}
    for row in parent_selections:
        require_attempt_identity(row, field="parent selection")
        if row.get("selection_batch_id") != identity.selection_batch_id:
            raise EvidenceAdapterError(
                "parent selection batch disagrees with canonical attempt identity"
            )
        parent_id = _nonempty(
            row.get("parent_selection_id"), field="parent_selection_id"
        )
        if parent_id in parent_by_id:
            raise EvidenceAdapterError("duplicate parent selection identity")
        _nonempty(row.get("selected_state_id"), field="selected_state_id")
        parent_by_id[parent_id] = row

    child_by_id: dict[str, Mapping[str, Any]] = {}
    for row in child_attempts:
        require_attempt_identity(row, field="child attempt")
        if row.get("selection_batch_id") != identity.selection_batch_id:
            raise EvidenceAdapterError(
                "child selection batch disagrees with canonical attempt identity"
            )
        child_id = _nonempty(row.get("child_attempt_id"), field="child_attempt_id")
        if child_id in child_by_id:
            raise EvidenceAdapterError("duplicate child attempt identity")
        parent_id = _nonempty(
            row.get("parent_selection_id"), field="child.parent_selection_id"
        )
        parent = parent_by_id.get(parent_id)
        if parent is None:
            raise EvidenceAdapterError("child parent-selection FK mismatch")
        parent_state_id = _nonempty(
            row.get("parent_state_id"), field="child.parent_state_id"
        )
        if parent.get("selected_state_id") != parent_state_id:
            raise EvidenceAdapterError("child parent-state FK mismatch")
        child_state_id = row.get("child_state_id")
        if child_state_id is not None:
            _nonempty(child_state_id, field="child.child_state_id")
        child_by_id[child_id] = row

    event_by_index: dict[int, Mapping[str, Any]] = {}
    event_ids: set[str] = set()
    inserted_indices: set[int] = set()
    for event in sampler_events:
        require_attempt_identity(event, field="runtime event")
        event_index = _integer(event.get("event_index"), field="event_index")
        if event_index in event_by_index:
            raise EvidenceAdapterError("duplicate runtime event index")
        event_id = _nonempty(
            event.get("sampler_event_id"), field="sampler_event_id"
        )
        if event_id in event_ids:
            raise EvidenceAdapterError("duplicate runtime event identity")
        event_by_index[event_index] = event
        event_ids.add(event_id)

        causal = reference_map(event, field="causal_references")
        for kind, flattened in (
            ("selection_batch", event.get("selection_batch_id")),
            ("parent_selection", event.get("parent_selection_id")),
            ("child_attempt", event.get("child_attempt_id")),
        ):
            reference = causal.get(kind)
            if reference != flattened and (reference is not None or flattened is not None):
                raise EvidenceAdapterError(
                    f"runtime event causal {kind} reference mismatch"
                )
        batch_id = event.get("selection_batch_id")
        if batch_id is not None and batch_id != identity.selection_batch_id:
            raise EvidenceAdapterError("runtime event causal selection-batch FK mismatch")
        parent_id = event.get("parent_selection_id")
        child_id = event.get("child_attempt_id")
        parent = parent_by_id.get(str(parent_id)) if parent_id is not None else None
        child = child_by_id.get(str(child_id)) if child_id is not None else None
        if parent_id is not None and parent is None:
            raise EvidenceAdapterError("runtime event causal parent-selection FK mismatch")
        if child_id is not None and child is None:
            raise EvidenceAdapterError("runtime event causal child-attempt FK mismatch")
        if parent is not None and child is not None and (
            child.get("parent_selection_id") != parent.get("parent_selection_id")
        ):
            raise EvidenceAdapterError("runtime event causal child/parent chain mismatch")

        if event.get("event_reason") == "inserted":
            if (
                event.get("event_category") != "inserted"
                or event.get("event_stage") != "update"
            ):
                raise EvidenceAdapterError("inserted runtime event triple mismatch")
            inserted_indices.add(event_index)

    edge_by_event_index: dict[int, Mapping[str, Any]] = {}
    for edge in generation_edges:
        require_attempt_identity(
            edge, field="generation edge", rollout_field="generation_rollout_id"
        )
        event_index = _integer(edge.get("event_index"), field="edge.event_index")
        if event_index in edge_by_event_index:
            raise EvidenceAdapterError("duplicate generation edge event identity")
        event = event_by_index.get(event_index)
        if event is None or event.get("event_reason") != "inserted":
            raise EvidenceAdapterError(
                "generation edge does not resolve to an inserted runtime event"
            )
        child_id = _nonempty(
            edge.get("child_attempt_id"), field="edge.child_attempt_id"
        )
        parent_id = _nonempty(
            edge.get("parent_selection_id"), field="edge.parent_selection_id"
        )
        child_state_id = _nonempty(
            edge.get("child_state_id"), field="edge.child_state_id"
        )
        parent_state_id = _nonempty(
            edge.get("parent_state_id"), field="edge.parent_state_id"
        )
        child = child_by_id.get(child_id)
        parent = parent_by_id.get(parent_id)
        if child is None or parent is None:
            raise EvidenceAdapterError("generation edge child/parent FK mismatch")
        if (
            child.get("parent_selection_id") != parent_id
            or child.get("parent_state_id") != parent_state_id
            or child.get("child_state_id") != child_state_id
            or parent.get("selected_state_id") != parent_state_id
        ):
            raise EvidenceAdapterError("generation edge child/parent identity mismatch")
        for event_field, expected in (
            ("child_attempt_id", child_id),
            ("subject_child_attempt_id", child_id),
            ("parent_selection_id", parent_id),
            ("subject_parent_selection_id", parent_id),
            ("subject_state_id", child_state_id),
            ("parent_state_id", parent_state_id),
            ("subject_parent_state_id", parent_state_id),
        ):
            observed = event.get(event_field)
            if observed is not None and observed != expected:
                raise EvidenceAdapterError(
                    f"generation edge disagrees with inserted event {event_field}"
                )
        edge_by_event_index[event_index] = edge

    if set(edge_by_event_index) != inserted_indices:
        raise EvidenceAdapterError(
            "inserted runtime events and generation edges are not one-to-one"
        )


def _required_typed_extension(
    extensions: Sequence[Any],
    extension_type: str,
    schema_version: str = "v1",
) -> Mapping[str, Any]:
    matches = [
        row.payload
        for row in extensions
        if row.extension_type == extension_type and row.schema_version == schema_version
    ]
    if len(matches) != 1:
        raise EvidenceAdapterError(
            f"required typed extension {(extension_type, schema_version)!r} "
            f"has {len(matches)} matches"
        )
    return matches[0]


def _required_typed_extension_one_of(
    extensions: Sequence[Any],
    extension_type: str,
    schema_versions: Sequence[str],
) -> tuple[str, Mapping[str, Any]]:
    """Read one versioned extension without accepting ambiguous dual writes."""

    allowed = set(schema_versions)
    matches = [
        (row.schema_version, row.payload)
        for row in extensions
        if row.extension_type == extension_type
        and row.schema_version in allowed
    ]
    if len(matches) != 1:
        raise EvidenceAdapterError(
            f"required typed extension {extension_type!r} in versions "
            f"{sorted(allowed)!r} has {len(matches)} matches"
        )
    return matches[0]


_V2_CANONICAL_COMPONENT_IDENTITY: Mapping[str, tuple[str, frozenset[str]]] = {
    "candidate_source": (
        "tt.retained_archive_snapshot",
        frozenset({"v1"}),
    ),
    "quality_model": (
        "canonical_dft.two_branch_exact_mean",
        frozenset({"v1", "v2"}),
    ),
    "runtime_update_policy": (
        "tt.archive_update",
        frozenset({"v1", "v2"}),
    ),
}
_V2_ALLOCATOR_ID_BY_TYPE = {
    "ranked_topk": "canonical_dft.ranked_topk",
    "ranked_greedy_hard_lineage": "canonical_dft.hard_lineage_greedy",
    "max": "canonical_dft.shared_root_max",
}
_V2_RUNTIME_V2_CONFIGURATION_FIELDS = frozenset(
    {
        "parent_batch_size",
        "topk_children",
        "max_buffer_size",
        "lineage_blocking",
        "lineage_semantics_id",
        "resume_sampler_state_loaded",
        "load_time_topk_drop_count",
        "load_time_global_trim_drop_count",
        "database_migration_enabled",
        "database_migration_rate",
        "database_migration_interval",
        "database_num_islands",
        "dedup_semantics_id",
        "topk_semantics_id",
        "trim_semantics_id",
        "metric_semantics_id",
        "state_semantics_id",
        "timestep_semantics_id",
        "value_semantics_id",
        "failure_raw_score_semantics",
        "state_code_storage_semantics",
        "timestep_semantics",
        "sampler_value_semantics",
    }
)
_V2_RUNTIME_SEMANTIC_IDENTITIES = {
    "lineage_semantics_id": "tt.historical_and_retained_lineage_v1",
    "dedup_semantics_id": "tt.construction_json_else_code_sha256_attestation_v1",
    "topk_semantics_id": "tt.per_parent_value_desc_keep_k_on_flush_v1",
    "trim_semantics_id": "tt.global_argsort_value_desc_keep_initials_preserve_order_v1",
    "metric_semantics_id": "tt.evaluator_metrics_typed_observation_v2",
    "state_semantics_id": "tt.archive_state_hash_attestation_v1",
    "timestep_semantics_id": "tt.parent_timestep_plus_one_depth_counter_v1",
    "value_semantics_id": "tt.raw_score_direction_normalized_internal_value_v1",
    "timestep_semantics": "parent_timestep_plus_one_depth_counter",
    "sampler_value_semantics": "raw_score_if_maximize_else_negated_raw_score",
}

_V2_PUCT_BATCH_FIELDS = frozenset(
    {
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
    }
)
_V2_PUCT_CANDIDATE_FIELDS = frozenset(
    {
        "puct_q",
        "q_source",
        "puct_bonus",
        "puct_visit_count",
        "puct_m",
    }
)
_V2_PUCT_PARENT_FIELDS = frozenset(
    {
        "prompt_parent_value",
        "prompt_parent_raw_score",
        "prompt_parent_construction_hash",
        "prompt_parent_code_hash",
        "initial_state_refresh_applied",
        "prompt_snapshot_source",
        "quality_semantics",
        "history_cutoff_rollout_id",
    }
)
_V2_PUCT_ALLOCATION_FIELDS = frozenset({"selected"})
_V2_PUCT_QUALITY_FIELDS = frozenset(
    {
        "puct_c",
        "q_formula_id",
        "prior_formula_id",
        "scale_formula_id",
        "score_formula_id",
        "sort_formula_id",
        "value_span_floor",
        "m_update_semantics_id",
        "visit_update_semantics_id",
        "total_update_semantics_id",
    }
)
_V2_PUCT_RUN_CONFIGURATION_FIELDS = frozenset(
    {
        "parent_selector",
        "selector_family",
        "allocation_type",
        "puct_c",
        "parent_batch_size",
        "topk_children",
        "max_buffer_size",
        "lineage_blocking",
        "resume_sampler_state_loaded",
    }
)
_V2_PUCT_FORMULA_IDENTITIES = {
    "q_formula_id": "canonical_puct.parent_best_child_else_state_value_v1",
    "prior_formula_id": "canonical_puct.ordinal_value_rank_prior_attested_ties_v1",
    "scale_formula_id": "canonical_puct.non_initial_value_span_floor_v1",
    "score_formula_id": "canonical_puct.q_plus_rank_prior_bonus_v1",
    "sort_formula_id": "canonical_puct.score_value_archive_order_v1",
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
_V2_PUCT_COVERAGE_FIELDS = frozenset({
    "quality_transform", "effective_lambda", "lambda_policy", "lambda_total_rollouts",
    "lambda_progress", "problem_root_id", "topology_policy",
})

_V2_PUCT_SELECTOR_BY_PARENT = {
    "lc_puct": ("lc_puct_selector_v1", "max", "none", "canonical_dft.shared_root_max", False),
    "puct_no_lineage": (
        "puct_no_lineage_selector_v1",
        "ranked_topk",
        "none",
        "canonical_puct.no_lineage_topk",
        False,
    ),
    "puct_hard_lineage": (
        "puct_hard_lineage_selector_v1",
        "ranked_greedy_hard_lineage",
        "historical_self_ancestor_descendant_exclusion_v1",
        "canonical_puct.hard_lineage_greedy",
        True,
    ),
}


def _validate_v2_canonical_puct_run_contract(
    provenance: Any,
    *,
    attempt: Any,
    batch: Any,
    batch_payload: Mapping[str, Any],
) -> tuple[Mapping[str, Any], str]:
    """Validate the complete PUCT component/batch discriminator."""

    coverage = batch_payload.get("parent_selector") == "lc_puct"
    _v2_exact_configuration(
        batch_payload,
        expected_fields=_V2_PUCT_BATCH_FIELDS | (_V2_PUCT_COVERAGE_FIELDS if coverage else frozenset()),
        field="v2.PUCT.selection_batch",
    )
    components = {row.kind: row for row in provenance.components}
    if set(components) != {
        "candidate_source",
        "quality_model",
        "pool_policy",
        "allocator",
        "runtime_update_policy",
    }:
        raise EvidenceAdapterError(
            "v2 canonical PUCT run must define exactly five strategy components"
        )
    parent_selector = _nonempty(
        batch_payload.get("parent_selector"), field="v2.PUCT.parent_selector"
    )
    selector_contract = _V2_PUCT_SELECTOR_BY_PARENT.get(parent_selector)
    if selector_contract is None:
        raise EvidenceAdapterError("v2 canonical PUCT parent_selector is unsupported")
    selector_schema, allocation_type, lineage_policy, allocator_id, lineage_blocking = (
        selector_contract
    )
    expected_batch = {
        "snapshot_schema_version": "canonical_puct_execution_snapshot_v1",
        "allocation_type": allocation_type,
        "selector_schema_version": selector_schema,
        "selector_method_name": "LC-PUCT" if coverage else "PUCT",
        "parent_selector": parent_selector,
        "formula_id": "canonical_puct_rank_prior_visit_bonus_v1",
        "candidate_pool_policy": "full_source",
        "lineage_policy": lineage_policy,
        "q_formula_id": _V2_PUCT_FORMULA_IDENTITIES["q_formula_id"],
        "prior_formula_id": _V2_PUCT_FORMULA_IDENTITIES["prior_formula_id"],
        "scale_formula_id": _V2_PUCT_FORMULA_IDENTITIES["scale_formula_id"],
        "score_formula_id": _V2_PUCT_FORMULA_IDENTITIES["score_formula_id"],
        "sort_formula_id": _V2_PUCT_FORMULA_IDENTITIES["sort_formula_id"],
        "value_span_floor": 1e-6,
        "history_cutoff_policy": "previous_rollouts_only",
    }
    for field, expected in expected_batch.items():
        if batch_payload.get(field) != expected:
            raise EvidenceAdapterError(
                f"v2 PUCT batch {field} mismatch: expected {expected!r}, "
                f"got {batch_payload.get(field)!r}"
            )
    resolved_k = _integer(
        batch_payload.get("resolved_k"), field="v2.PUCT.resolved_k", minimum=1
    )
    actual_count = _integer(
        batch_payload.get("actual_selected_parent_count"),
        field="v2.PUCT.actual_selected_parent_count",
        minimum=0,
    )
    candidate_source_count = _integer(
        batch_payload.get("candidate_source_count"),
        field="v2.PUCT.candidate_source_count",
        minimum=1,
    )
    candidate_pool_count = _integer(
        batch_payload.get("candidate_pool_count"),
        field="v2.PUCT.candidate_pool_count",
        minimum=1,
    )
    maximum_selected = min(resolved_k, candidate_source_count)
    if (
        resolved_k != batch.requested_parent_count
        or actual_count > maximum_selected
        or candidate_pool_count != candidate_source_count
    ):
        raise EvidenceAdapterError("v2 PUCT batch cardinalities are inconsistent")
    shortfall_reason = batch_payload.get("selection_shortfall_reason")
    expected_shortfall_reason: str | None = None
    if actual_count < resolved_k:
        if allocation_type == "ranked_greedy_hard_lineage" and actual_count < min(
            resolved_k, candidate_source_count
        ):
            expected_shortfall_reason = "lineage_exhausted"
        elif candidate_source_count < resolved_k:
            expected_shortfall_reason = "candidate_pool_exhausted"
    if shortfall_reason != expected_shortfall_reason:
        raise EvidenceAdapterError(
            "v2 PUCT selection shortfall reason disagrees with its cardinalities"
        )
    if allocation_type == "ranked_topk" and actual_count != maximum_selected:
        raise EvidenceAdapterError(
            "v2 PUCT no-lineage selection cardinality is not top-k"
        )
    puct_c = _finite(batch_payload.get("puct_c"), field="v2.PUCT.puct_c")
    scale = _finite(
        batch_payload.get("puct_scale_value"), field="v2.PUCT.puct_scale_value"
    )
    if puct_c < 0.0 or scale < 1e-6:
        raise EvidenceAdapterError("v2 PUCT puct_c/scale is outside its contract")
    _integer(batch_payload.get("puct_T"), field="v2.PUCT.puct_T", minimum=0)
    if batch_payload.get("puct_scale_scope") not in {
        "non_initial_if_available",
        "all_states",
    }:
        raise EvidenceAdapterError("v2 PUCT scale scope is invalid")

    source = components["candidate_source"]
    if source.component_id != "tt.retained_archive_snapshot" or source.version != "v1":
        raise EvidenceAdapterError("v2 PUCT candidate-source component is invalid")
    source_config = _v2_exact_configuration(
        source.configuration,
        expected_fields=frozenset({"source_scope"}),
        field="v2.PUCT.candidate_source.configuration",
    )
    if source_config["source_scope"] != "all_retained_archive_states":
        raise EvidenceAdapterError("v2 PUCT candidate-source scope is invalid")

    quality = components["quality_model"]
    if quality.component_id != "canonical_puct.rank_prior_visit_bonus" or quality.version != "v1":
        raise EvidenceAdapterError("v2 PUCT quality component is invalid")
    quality_config = _v2_exact_configuration(
        quality.configuration,
        expected_fields=_V2_PUCT_QUALITY_FIELDS | ({"quality_transform"} if coverage else set()),
        field="v2.PUCT.quality_model.configuration",
    )
    if _finite(quality_config["puct_c"], field="v2.PUCT.quality.puct_c") != puct_c:
        raise EvidenceAdapterError("v2 PUCT puct_c component/batch mismatch")
    if _finite(
        quality_config["value_span_floor"], field="v2.PUCT.value_span_floor"
    ) != 1e-6:
        raise EvidenceAdapterError("v2 PUCT value-span floor is invalid")
    for field, expected in _V2_PUCT_FORMULA_IDENTITIES.items():
        if quality_config[field] != expected:
            raise EvidenceAdapterError(f"v2 PUCT quality identity {field!r} is invalid")

    pool = components["pool_policy"]
    if pool.component_id != "canonical_puct.full_source" or pool.version != "v1":
        raise EvidenceAdapterError("v2 PUCT pool component is invalid")
    pool_config = _v2_exact_configuration(
        pool.configuration,
        expected_fields=frozenset({"candidate_pool_policy"}),
        field="v2.PUCT.pool_policy.configuration",
    )
    if pool_config["candidate_pool_policy"] != "full_source":
        raise EvidenceAdapterError("v2 PUCT pool policy is invalid")

    allocator = components["allocator"]
    if allocator.component_id != allocator_id or allocator.version != "v1":
        raise EvidenceAdapterError("v2 PUCT allocator component is invalid")
    if coverage:
        from openevolve.evolving_gym.parent_selection.lambda_policy import LambdaContext, parse_lambda_policy, resolve_lambda
        from openevolve.evolving_gym.parent_selection.allocation import PROBLEM_ROOT_ID, PROBLEM_ROOT_TOPOLOGY_POLICY, lineage_weighting_fields
        from openevolve.evolving_gym.parent_selection.quality.puct import PUCT_QUALITY_TRANSFORMS
        policy = parse_lambda_policy(json.loads(allocator.configuration.get("lambda_policy_json")))
        resolution = resolve_lambda(policy, LambdaContext(attempt.rollout_id, provenance.total_rollouts))
        if (policy.type != "reverse_centered_sigmoid_v1"
                or dict(allocator.configuration) != {"allocation_type": "max", "lc_lambda": None,
                    "lambda_policy_json": allocator.configuration.get("lambda_policy_json"),
                    **lineage_weighting_fields(allocator.configuration.get("lineage_weighting", "inverse_depth"))}
                or quality_config["quality_transform"] not in PUCT_QUALITY_TRANSFORMS.values()):
            raise EvidenceAdapterError("v2 LC-PUCT allocator/quality configuration is invalid")
        expected = {"quality_transform": quality_config["quality_transform"],
                    "effective_lambda": resolution.value, "lambda_policy": policy.semantic_object(),
                    "lambda_total_rollouts": provenance.total_rollouts, "lambda_progress": resolution.progress,
                    "problem_root_id": PROBLEM_ROOT_ID, "topology_policy": PROBLEM_ROOT_TOPOLOGY_POLICY}
        if any(batch_payload.get(key) != value for key, value in expected.items()):
            raise EvidenceAdapterError("v2 LC-PUCT coverage or global lambda attestation mismatch")
    elif dict(allocator.configuration) != {
        "allocation_type": allocation_type, "lineage_policy": lineage_policy,
        "trace_scope": "winner_only",
    }:
        raise EvidenceAdapterError("v2 PUCT allocator configuration is invalid")

    runtime = components["runtime_update_policy"]
    if runtime.component_id != "tt.archive_update" or runtime.version != "v2":
        raise EvidenceAdapterError("v2 PUCT runtime component is invalid")
    runtime_config = _v2_exact_configuration(
        runtime.configuration,
        expected_fields=_V2_RUNTIME_V2_CONFIGURATION_FIELDS,
        field="v2.PUCT.runtime_update_policy.configuration",
    )
    for field, expected in _V2_RUNTIME_SEMANTIC_IDENTITIES.items():
        if runtime_config[field] != expected:
            raise EvidenceAdapterError(
                f"v2 PUCT runtime semantic identity {field!r} is invalid"
            )
    if _integer(
        runtime_config["parent_batch_size"],
        field="v2.PUCT.runtime.parent_batch_size",
        minimum=1,
    ) != resolved_k:
        raise EvidenceAdapterError("v2 PUCT runtime parent batch size mismatch")

    run_config = _v2_exact_configuration(
        provenance.configuration,
        expected_fields=_V2_PUCT_RUN_CONFIGURATION_FIELDS,
        field="v2.PUCT.run.configuration",
    )
    expected_run = {
        "parent_selector": parent_selector,
        "selector_family": "canonical_puct",
        "allocation_type": allocation_type,
        "puct_c": puct_c,
        "parent_batch_size": resolved_k,
        "topk_children": runtime_config["topk_children"],
        "max_buffer_size": runtime_config["max_buffer_size"],
        "lineage_blocking": lineage_blocking,
        "resume_sampler_state_loaded": runtime_config[
            "resume_sampler_state_loaded"
        ],
    }
    if dict(run_config) != expected_run:
        raise EvidenceAdapterError("v2 PUCT run configuration is inconsistent")
    if attempt.rollout_id >= provenance.total_rollouts:
        raise EvidenceAdapterError("v2 PUCT rollout is outside the run horizon")
    return components, _nonempty(
        runtime_config["failure_raw_score_semantics"],
        field="v2.PUCT.failure_raw_score_semantics",
    )


def _v2_exact_configuration(
    value: Any,
    *,
    expected_fields: frozenset[str],
    field: str,
) -> Mapping[str, Any]:
    if not isinstance(value, Mapping):
        raise EvidenceAdapterError(f"{field} must be an object")
    actual_fields = set(value)
    if actual_fields != expected_fields:
        raise EvidenceAdapterError(
            f"{field} fields mismatch: expected={sorted(expected_fields)!r}, "
            f"actual={sorted(actual_fields)!r}"
        )
    return value


def _v2_optional_positive_integer(value: Any, *, field: str) -> int | None:
    if value is None:
        return None
    return _integer(value, field=field, minimum=1)


def _v2_optional_nonnegative_integer(value: Any, *, field: str) -> int | None:
    if value is None:
        return None
    return _integer(value, field=field, minimum=0)


def _v2_optional_boolean(value: Any, *, field: str) -> bool | None:
    if value is not None and type(value) is not bool:
        raise EvidenceAdapterError(f"{field} must be boolean or null")
    return value


def _v2_policy_json(value: Any, *, field: str) -> Mapping[str, Any]:
    if not isinstance(value, str) or not value:
        raise EvidenceAdapterError(f"{field} must be a non-empty JSON string")
    try:
        decoded = json.loads(value)
    except json.JSONDecodeError as exc:
        raise EvidenceAdapterError(f"{field} is invalid JSON: {exc}") from exc
    if not isinstance(decoded, dict):
        raise EvidenceAdapterError(f"{field} must decode to an object")
    return decoded


def _validate_v2_canonical_dft_run_contract(
    provenance: Any,
    *,
    attempt: Any,
    batch: Any,
    batch_payload: Mapping[str, Any],
) -> tuple[Mapping[str, Any], str, str]:
    """Bind the recorded run profile to the recorded batch attestation.

    This is deliberately a structural comparison.  In particular, policy JSON
    is decoded only so its recorded semantic object can be compared with the
    batch payload; no lambda value, rank, quality, or allocation is recomputed.
    """

    component_by_kind = {row.kind: row for row in provenance.components}
    required_kinds = frozenset(
        {
            "candidate_source",
            "quality_model",
            "pool_policy",
            "allocator",
            "runtime_update_policy",
        }
    )
    if set(component_by_kind) != required_kinds:
        raise EvidenceAdapterError(
            "v2 canonical DFT run must define exactly the five strategy components"
        )
    for kind, (component_id, versions) in _V2_CANONICAL_COMPONENT_IDENTITY.items():
        component = component_by_kind[kind]
        if component.component_id != component_id or component.version not in versions:
            raise EvidenceAdapterError(
                f"v2 {kind} component identity mismatch: "
                f"expected={component_id!r}/{sorted(versions)!r}, "
                f"actual={component.component_id!r}/{component.version!r}"
            )

    source = component_by_kind["candidate_source"]
    source_configuration = _v2_exact_configuration(
        source.configuration,
        expected_fields=frozenset({"source_scope"}),
        field="v2.candidate_source.configuration",
    )
    if source_configuration["source_scope"] != "all_retained_archive_states":
        raise EvidenceAdapterError("v2 candidate-source scope is not canonical")

    allocation_type = _nonempty(
        batch_payload.get("allocation_type"), field="v2.allocation_type"
    )
    expected_allocator_id = _V2_ALLOCATOR_ID_BY_TYPE.get(allocation_type)
    allocator = component_by_kind["allocator"]
    if (
        expected_allocator_id is None
        or allocator.component_id != expected_allocator_id
        or allocator.version not in ({"v1", "v2"} if allocation_type == "ranked_topk" else {"v1"})
    ):
        raise EvidenceAdapterError(
            "v2 allocator component identity disagrees with allocation_type"
        )
    from openevolve.evolving_gym.parent_selection.allocation import lineage_weighting_fields

    weighting = allocator.configuration.get("lineage_weighting", "inverse_depth")
    weighting_fields = lineage_weighting_fields(weighting)
    if weighting_fields and allocation_type not in {"max"}:
        raise EvidenceAdapterError("lineage weighting requires coverage allocation")
    allocator_configuration = _v2_exact_configuration(
        allocator.configuration,
        expected_fields=frozenset(
            {"allocation_type", "lc_lambda", "lambda_policy_json", *weighting_fields}
        ),
        field="v2.allocator.configuration",
    )
    if allocator_configuration["allocation_type"] != allocation_type:
        raise EvidenceAdapterError(
            "v2 allocator configuration disagrees with batch allocation_type"
        )

    resolved_k = _integer(
        batch_payload.get("resolved_k"), field="v2.resolved_k", minimum=1
    )
    resolved_r_target = _integer(
        batch_payload.get("resolved_r_target"),
        field="v2.resolved_r_target",
        minimum=1,
    )
    if (
        resolved_k != batch.requested_parent_count
        or resolved_r_target != batch.sampling_count
    ):
        raise EvidenceAdapterError(
            "v2 selection batch dimensions disagree with typed attestation"
        )
    expected_snapshot_schema = (
        "canonical_dft_execution_snapshot_v2"
        if allocation_type == "max"
        else "canonical_dft_execution_snapshot_v1"
    )
    if batch_payload.get("snapshot_schema_version") != expected_snapshot_schema:
        raise EvidenceAdapterError("v2 selection snapshot schema identity is invalid")
    selector_identity = (
        batch_payload.get("selector_schema_version"),
        batch_payload.get("selector_method_name"),
        batch_payload.get("dft_selected_slot_policy"),
    )
    expected_selector_identity = (
        ("max_selector_v1", "Max", "max_greedy")
        if allocation_type == "max"
        else (None, None, None)
    )
    if selector_identity != expected_selector_identity:
        raise EvidenceAdapterError(
            "v2 selector identity disagrees with allocation_type"
        )
    if (
        batch_payload.get("history_cutoff_policy")
        != "strict_record_rollout_lt_current_rollout"
    ):
        raise EvidenceAdapterError("v2 history cutoff policy identity is invalid")
    if (
        batch_payload.get("exact_match_key")
        != "parent_state_id_equals_candidate_state_id"
    ):
        raise EvidenceAdapterError("v2 exact-match identity is invalid")

    quality = component_by_kind["quality_model"]
    quality_configuration = _v2_exact_configuration(
        quality.configuration,
        expected_fields=frozenset({"r_target", "frontier_prior_c"})
        | (
            frozenset({"history_observation_policy"})
            if quality.version == "v2"
            else frozenset()
        ),
        field="v2.quality_model.configuration",
    )
    if quality.version == "v2":
        if (
            quality_configuration["history_observation_policy"]
            != "retain_completed_observations_v1"
            or batch_payload.get("history_observation_policy")
            != quality_configuration["history_observation_policy"]
        ):
            raise EvidenceAdapterError(
                "v2 history observation policy disagrees with quality component/batch"
            )
    elif batch_payload.get("history_observation_policy") not in (
        None, "exclude_any_infra_v1"
    ):
        raise EvidenceAdapterError("v1 quality component cannot attest a new history policy")
    quality_r_target = _integer(
        quality_configuration["r_target"],
        field="v2.quality_model.configuration.r_target",
        minimum=1,
    )
    frontier_prior = _finite(
        batch_payload.get("frontier_prior_c"), field="v2.frontier_prior_c"
    )
    configured_frontier_prior = _finite(
        quality_configuration["frontier_prior_c"],
        field="v2.quality_model.configuration.frontier_prior_c",
    )
    if batch_payload.get("formula_id") != "dft_two_branch_exact_mean_v1":
        raise EvidenceAdapterError("v2 quality formula identity is not canonical")
    if quality_r_target != resolved_r_target or configured_frontier_prior != frontier_prior:
        raise EvidenceAdapterError(
            "v2 quality component configuration disagrees with batch attestation"
        )

    pool = component_by_kind["pool_policy"]
    if pool.version not in {"v1", "v2"}:
        raise EvidenceAdapterError("v2 pool component version is not supported")
    if pool.version == "v2":
        if pool.component_id != "canonical_dft.full_source" or dict(pool.configuration) != {"candidate_pool_policy": "full_source"}:
            raise EvidenceAdapterError("full-source pool identity is invalid")
        if "candidate_pool_multiplier" in batch_payload:
            raise EvidenceAdapterError("full-source batch cannot attest a pool multiplier")
        candidate_pool_policy = FULL_SOURCE_POOL_POLICY
    elif pool.component_id == "canonical_dft.quality_ranked_top_m":
        candidate_pool_policy = QUALITY_TOP_M_POOL_POLICY
        expected_pool_fields = frozenset({"candidate_pool_multiplier"})
    elif pool.component_id == "canonical_dft.full_source":
        candidate_pool_policy = FULL_SOURCE_POOL_POLICY
        expected_pool_fields = frozenset(
            {
                "candidate_pool_policy",
                "candidate_pool_multiplier",
                "candidate_pool_multiplier_active",
            }
        )
    else:
        raise EvidenceAdapterError("v2 pool component identity is not canonical")
    if pool.version == "v1":
        pool_configuration = _v2_exact_configuration(
            pool.configuration,
            expected_fields=expected_pool_fields,
            field="v2.pool_policy.configuration",
        )
        if candidate_pool_policy == FULL_SOURCE_POOL_POLICY and (
            pool_configuration["candidate_pool_policy"] != FULL_SOURCE_POOL_POLICY
            or pool_configuration["candidate_pool_multiplier_active"] is not False
        ):
            raise EvidenceAdapterError("v2 full-source pool component is inconsistent")
        configured_pool_multiplier = _integer(
            pool_configuration["candidate_pool_multiplier"],
            field="v2.pool_policy.configuration.candidate_pool_multiplier",
            minimum=1,
        )
        attested_pool_multiplier = _integer(
            batch_payload.get("candidate_pool_multiplier"),
            field="v2.candidate_pool_multiplier",
            minimum=1,
        )
        if configured_pool_multiplier != attested_pool_multiplier:
            raise EvidenceAdapterError(
                "v2 pool component configuration disagrees with batch attestation"
            )

    policy_attestation = batch_payload.get("lambda_policy")
    policy_json = allocator_configuration["lambda_policy_json"]
    configured_scalar = allocator_configuration["lc_lambda"]
    if policy_attestation is not None:
        if allocation_type not in {"max"} or not isinstance(
            policy_attestation, Mapping
        ):
            raise EvidenceAdapterError("v2 lambda policy attestation is invalid")
        if configured_scalar is not None:
            raise EvidenceAdapterError(
                "v2 allocator cannot attest both scalar and policy lambda"
            )
        configured_policy = _v2_policy_json(
            policy_json, field="v2.allocator.configuration.lambda_policy_json"
        )
        if configured_policy != policy_attestation:
            raise EvidenceAdapterError(
                "v2 allocator policy JSON disagrees with batch attestation"
            )
        lambda_horizon = _integer(
            batch_payload.get("lambda_total_rollouts"),
            field="v2.lambda_total_rollouts",
            minimum=1,
        )
        if lambda_horizon != provenance.total_rollouts:
            raise EvidenceAdapterError(
                "v2 lambda policy horizon disagrees with RunEvidence.total_rollouts"
            )
        effective_lambda = _finite(
            batch_payload.get("effective_lambda"), field="v2.effective_lambda"
        )
        if not 0.0 <= effective_lambda <= 1.0:
            raise EvidenceAdapterError("v2 effective lambda must be in [0, 1]")
        raw_progress = batch_payload.get("lambda_progress")
        if configured_policy.get("type") == "constant":
            if raw_progress is not None:
                raise EvidenceAdapterError(
                    "v2 constant lambda policy cannot attest lambda progress"
                )
        else:
            lambda_progress = _finite(raw_progress, field="v2.lambda_progress")
            if not 0.0 <= lambda_progress <= 1.0:
                raise EvidenceAdapterError("v2 lambda progress must be in [0, 1]")
    else:
        if policy_json is not None:
            raise EvidenceAdapterError(
                "v2 allocator policy JSON lacks a batch policy attestation"
            )
        if batch_payload.get("lambda_total_rollouts") is not None:
            raise EvidenceAdapterError(
                "v2 non-policy allocation cannot attest a lambda horizon"
            )
        if batch_payload.get("lambda_progress") is not None:
            raise EvidenceAdapterError(
                "v2 non-policy allocation cannot attest lambda progress"
            )
        if allocation_type == "max":
            raise EvidenceAdapterError(
                "v2 max allocation requires a lambda policy attestation"
            )
        elif configured_scalar is not None or batch_payload.get("effective_lambda") is not None:
            raise EvidenceAdapterError("v2 ranked_topk allocation cannot attest lambda")

    if allocation_type in {"max"}:
        if (
            batch_payload.get("problem_root_id") != "__tt_problem_root__"
            or batch_payload.get("topology_policy")
            != "shared_problem_root_generated_ancestors"
        ):
            raise EvidenceAdapterError("v2 coverage topology identity is invalid")
    elif (
        batch_payload.get("problem_root_id") is not None
        or batch_payload.get("topology_policy") is not None
    ):
        raise EvidenceAdapterError("v2 ranked_topk cannot attest coverage topology")

    runtime = component_by_kind["runtime_update_policy"]
    runtime_fields = (
        frozenset({"parent_batch_size"})
        if runtime.version == "v1"
        else _V2_RUNTIME_V2_CONFIGURATION_FIELDS
    )
    runtime_configuration = _v2_exact_configuration(
        runtime.configuration,
        expected_fields=runtime_fields,
        field="v2.runtime_update_policy.configuration",
    )
    runtime_parent_batch_size = _integer(
        runtime_configuration["parent_batch_size"],
        field="v2.runtime_update_policy.configuration.parent_batch_size",
        minimum=1,
    )
    if runtime_parent_batch_size != resolved_k:
        raise EvidenceAdapterError(
            "v2 runtime parent batch size disagrees with selection batch"
        )
    failure_raw_score_semantics = "not_attested"
    if runtime.version == "v2":
        for name, expected in _V2_RUNTIME_SEMANTIC_IDENTITIES.items():
            if runtime_configuration[name] != expected:
                raise EvidenceAdapterError(
                    f"v2 runtime semantic identity {name!r} is invalid"
                )
        _v2_optional_nonnegative_integer(
            runtime_configuration["topk_children"],
            field="v2.runtime_update_policy.configuration.topk_children",
        )
        _v2_optional_positive_integer(
            runtime_configuration["max_buffer_size"],
            field="v2.runtime_update_policy.configuration.max_buffer_size",
        )
        _v2_optional_boolean(
            runtime_configuration["lineage_blocking"],
            field="v2.runtime_update_policy.configuration.lineage_blocking",
        )
        _v2_optional_boolean(
            runtime_configuration["resume_sampler_state_loaded"],
            field="v2.runtime_update_policy.configuration.resume_sampler_state_loaded",
        )
        _v2_optional_nonnegative_integer(
            runtime_configuration["load_time_topk_drop_count"],
            field="v2.runtime_update_policy.configuration.load_time_topk_drop_count",
        )
        _v2_optional_nonnegative_integer(
            runtime_configuration["load_time_global_trim_drop_count"],
            field=(
                "v2.runtime_update_policy.configuration."
                "load_time_global_trim_drop_count"
            ),
        )
        _v2_optional_boolean(
            runtime_configuration["database_migration_enabled"],
            field="v2.runtime_update_policy.configuration.database_migration_enabled",
        )
        if runtime_configuration["database_migration_rate"] is not None:
            _finite(
                runtime_configuration["database_migration_rate"],
                field="v2.runtime_update_policy.configuration.database_migration_rate",
            )
        _v2_optional_nonnegative_integer(
            runtime_configuration["database_migration_interval"],
            field="v2.runtime_update_policy.configuration.database_migration_interval",
        )
        _v2_optional_nonnegative_integer(
            runtime_configuration["database_num_islands"],
            field="v2.runtime_update_policy.configuration.database_num_islands",
        )
        failure_raw_score_semantics = _nonempty(
            runtime_configuration["failure_raw_score_semantics"],
            field=(
                "v2.runtime_update_policy.configuration."
                "failure_raw_score_semantics"
            ),
        )
        _nonempty(
            runtime_configuration["state_code_storage_semantics"],
            field=(
                "v2.runtime_update_policy.configuration."
                "state_code_storage_semantics"
            ),
        )

    run_configuration_fields = (
        frozenset(
            {
                "parent_selector",
                "allocation_type",
                "dft_r_target",
                "parent_batch_size",
            }
        )
        if runtime.version == "v1"
        else frozenset(
            {
                "parent_selector",
                "allocation_type",
                "dft_r_target",
                "parent_batch_size",
                "topk_children",
                "max_buffer_size",
                "lineage_blocking",
                "resume_sampler_state_loaded",
            }
        )
    )
    run_configuration = _v2_exact_configuration(
        provenance.configuration,
        expected_fields=run_configuration_fields,
        field="v2.run.configuration",
    )
    expected_run_configuration = {
        "parent_selector": "dft",
        "allocation_type": allocation_type,
        "dft_r_target": resolved_r_target,
        "parent_batch_size": resolved_k,
    }
    if runtime.version == "v2":
        expected_run_configuration.update(
            {
                name: runtime_configuration[name]
                for name in (
                    "topk_children",
                    "max_buffer_size",
                    "lineage_blocking",
                    "resume_sampler_state_loaded",
                )
            }
        )
    if dict(run_configuration) != expected_run_configuration:
        raise EvidenceAdapterError(
            "v2 top-level run configuration disagrees with component/batch evidence"
        )
    if attempt.rollout_id >= provenance.total_rollouts:
        raise EvidenceAdapterError(
            "v2 attempt rollout_id is outside RunEvidence.total_rollouts"
        )
    provenance_task = provenance.provenance.get("task")
    if provenance_task is not None and provenance_task != provenance.task_id:
        raise EvidenceAdapterError("v2 task provenance disagrees with RunEvidence.task_id")
    _nonempty(
        provenance.provenance.get("raw_score_source"),
        field="v2.run.provenance.raw_score_source",
    )
    if provenance.provenance.get("optimize_direction") not in {"minimize", "maximize"}:
        raise EvidenceAdapterError(
            "v2 run provenance optimize_direction must be minimize or maximize"
        )
    return component_by_kind, failure_raw_score_semantics, candidate_pool_policy


def _json_ready_evidence_value(value: Any, *, field: str) -> Any:
    """Project frozen reader values to deterministic JSON-compatible values."""

    if value is None or isinstance(value, (str, bool, int, float)):
        return value
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, Mapping):
        return {
            str(key): _json_ready_evidence_value(item, field=f"{field}.{key}")
            for key, item in value.items()
        }
    if isinstance(value, (tuple, list)):
        return [
            _json_ready_evidence_value(item, field=f"{field}[]") for item in value
        ]
    raise EvidenceAdapterError(
        f"{field} contains non-JSON evidence value {type(value).__name__}"
    )


def _typed_extensions_json(extensions: Sequence[Any]) -> list[dict[str, Any]]:
    return [
        {
            "extension_type": row.extension_type,
            "schema_version": row.schema_version,
            "payload": _json_ready_evidence_value(
                row.payload, field=f"typed_extension.{row.extension_type}.payload"
            ),
        }
        for row in extensions
    ]


def _typed_observation_value(value: Any, *, field: str) -> Any:
    if not isinstance(value, Mapping):
        raise EvidenceAdapterError(f"{field} must be a typed observation")
    state = value.get("state")
    if not isinstance(state, str) or not state:
        raise EvidenceAdapterError(f"{field}.state is invalid")
    if set(value) - {"state", "value"}:
        raise EvidenceAdapterError(f"{field} has unknown typed-observation fields")
    return value.get("value") if "value" in value else None


def _json_ready_rows(
    rows: Sequence[Mapping[str, Any]], *, field: str
) -> list[dict[str, Any]]:
    result: list[dict[str, Any]] = []
    for index, row in enumerate(rows):
        converted = _json_ready_evidence_value(row, field=f"{field}[{index}]")
        if not isinstance(converted, dict):
            raise EvidenceAdapterError(f"{field}[{index}] is not an object")
        result.append(converted)
    return result


def _run_provenance_json(provenance: Any) -> dict[str, Any]:
    return {
        "source_root": str(provenance.source_root),
        "source_schema_version": provenance.source_schema_version,
        "source_artifact_kind": provenance.source_artifact_kind,
        "evidence_status": provenance.evidence_status,
        "incomplete_reason": provenance.incomplete_reason,
        "run_id": provenance.run_id,
        "task_id": provenance.task_id,
        "total_rollouts": provenance.total_rollouts,
        "components": [
            {
                "kind": component.kind,
                "component_id": component.component_id,
                "version": component.version,
                "configuration": _json_ready_evidence_value(
                    component.configuration,
                    field=f"component.{component.kind}.configuration",
                ),
                "extensions": _typed_extensions_json(component.extensions),
            }
            for component in provenance.components
        ],
        "configuration": _json_ready_evidence_value(
            provenance.configuration, field="run.configuration"
        ),
        "provenance": _json_ready_evidence_value(
            provenance.provenance, field="run.provenance"
        ),
        "started_at_unix_s": provenance.started_at_unix_s,
        "extensions": _typed_extensions_json(provenance.extensions),
    }


def _v2_lineage_paths(
    states: Mapping[str, Any],
    *,
    state_id: str,
) -> tuple[str, ...]:
    path: list[str] = []
    seen: set[str] = set()
    current: str | None = state_id
    while current is not None:
        if current in seen:
            raise EvidenceAdapterError(f"v2 state lineage cycle at {current!r}")
        seen.add(current)
        state = states.get(current)
        if state is None:
            raise EvidenceAdapterError(f"v2 state lineage references missing {current!r}")
        path.append(current)
        current = state.historical_parent_state_id
    path.reverse()
    expected_depth = states[state_id].historical_depth
    if len(path) - 1 != expected_depth:
        raise EvidenceAdapterError(
            f"v2 state {state_id!r} historical_depth disagrees with parent chain"
        )
    return tuple(path)


def _v2_membership_lineage_path(
    memberships: Mapping[str, Any],
    *,
    state_id: str,
) -> tuple[str, ...]:
    path: list[str] = []
    seen: set[str] = set()
    current: str | None = state_id
    while current is not None:
        if current in seen:
            raise EvidenceAdapterError(
                f"v2 archive-membership lineage cycle at {current!r}"
            )
        seen.add(current)
        membership = memberships.get(current)
        if membership is None or not membership.present:
            raise EvidenceAdapterError(
                f"v2 archive-membership lineage references absent {current!r}"
            )
        path.append(current)
        current = membership.retained_parent_state_id
    path.reverse()
    expected_depth = memberships[state_id].retained_depth
    if expected_depth is None or len(path) - 1 != expected_depth:
        raise EvidenceAdapterError(
            f"v2 state {state_id!r} membership retained_depth disagrees with parent chain"
        )
    return tuple(path)


def _v2_child_sampler_reward(
    *,
    reward: float | None,
    evaluation_completed: bool,
    infra_excluded: bool,
    outcome: Any,
    update_status: Any,
) -> float | None:
    """Project the reward supplied to sampler history, not the training reward.

    Gym records failed evaluations without a sampler reward.  Successful
    sampler updates record it even when deduplication or filtering prevents
    archive insertion.  The outcome/status facts distinguish these cases;
    raw-score validity and archive membership do not.
    """
    if not evaluation_completed or infra_excluded:
        return None
    completed_updates = {"added", "not_added_duplicate", "not_added_filter"}
    if update_status is not None:
        if update_status == "rejected_recorded" and outcome == "rejected_recorded":
            return None
        if (
            isinstance(outcome, str)
            and outcome in completed_updates
            and update_status == f"update_attempted:{outcome}"
        ):
            return reward
        raise EvidenceAdapterError(
            "v2 child cannot reconstruct sampler reward from conflicting or "
            f"unsupported sampler-update facts: {update_status!r}, {outcome!r}"
        )
    # The writer accepts an optional update_status. An explicit outcome
    # still attests whether the sampler recorded a valued update.
    if isinstance(outcome, str) and outcome in completed_updates:
        return reward
    if outcome == "rejected_recorded":
        return None
    raise EvidenceAdapterError(
        "v2 child sampler reward is unknown: missing or unsupported "
        f"sampler-update outcome {outcome!r}"
    )


def adapt_execution_evidence_v2_attempt(
    adapter: Any,
    *,
    run_label: str = "observed",
) -> CanonicalObservedAttempt | PuctObservedAttempt:
    """Build the canonical observed-audit facade for one v2 rollout artifact.

    The streaming adapter remains formula-neutral.  This observed-audit layer
    dispatches only after the exact run-level strategy discriminator is known.
    DFT and PUCT remain separate typed facades; neither receives fabricated
    fields from the other family.
    """

    provenance = adapter.run_provenance
    if provenance.evidence_status != "complete":
        raise EvidenceAdapterError(
            f"execution evidence is not complete: {provenance.evidence_status!r}"
        )
    attempts = tuple(adapter.iter_attempt_facts())
    batches = tuple(adapter.iter_selection_batch_facts())
    if len(attempts) != 1 or len(batches) != 1:
        raise EvidenceAdapterError(
            "v2 per-rollout observed audit requires exactly one attempt and selection batch"
        )
    attempt = attempts[0]
    batch = batches[0]
    if batch.attempt_id != attempt.attempt_id:
        raise EvidenceAdapterError("v2 selection batch references a different attempt")
    is_puct = provenance.configuration.get("selector_family") == "canonical_puct"
    coverage = provenance.configuration.get("parent_selector") == "lc_puct"
    if is_puct:
        batch_payload = _required_typed_extension(
            batch.attestations, "canonical_puct.selection_batch"
        )
        component_by_kind, failure_raw_score_semantics = (
            _validate_v2_canonical_puct_run_contract(
                provenance,
                attempt=attempt,
                batch=batch,
                batch_payload=batch_payload,
            )
        )
        candidate_pool_policy = "full_source"
    else:
        batch_payload = _required_typed_extension(
            batch.attestations, "canonical_dft.selection_batch"
        )
        component_by_kind, failure_raw_score_semantics, candidate_pool_policy = (
            _validate_v2_canonical_dft_run_contract(
                provenance,
                attempt=attempt,
                batch=batch,
                batch_payload=batch_payload,
            )
        )
    runtime_requires_dispositions = (
        component_by_kind["runtime_update_policy"].version == "v2"
    )
    raw_event_facts = tuple(adapter.iter_event_facts())
    disposition_by_child: dict[str, tuple[Any, Mapping[str, Any], str]] = {}
    sampler_event_facts: list[Any] = []
    for event in raw_event_facts:
        if event.event_type != "child_disposition":
            sampler_event_facts.append(event)
            continue
        if event.attempt_id != attempt.attempt_id:
            raise EvidenceAdapterError("v2 child disposition references another attempt")
        if event.event_version != "v1" or event.payload:
            raise EvidenceAdapterError("v2 child disposition envelope is invalid")
        if event.subject_references or len(event.causal_references) != 1:
            raise EvidenceAdapterError("v2 child disposition references are invalid")
        reference = event.causal_references[0]
        if reference.record_kind != "child_attempt":
            raise EvidenceAdapterError("v2 child disposition lacks a causal child")
        if len(event.extensions) != 1:
            raise EvidenceAdapterError("v2 child disposition extension is not unique")
        disposition_version, payload = _required_typed_extension_one_of(
            event.extensions,
            "tt.child_disposition",
            ("v1", "v2"),
        )
        child_id = reference.record_id
        if disposition_version == "v1":
            payload_child_id = _nonempty(
                payload.get("child_attempt_id"),
                field="v2.child_disposition.child_attempt_id",
            )
            if payload_child_id != child_id:
                raise EvidenceAdapterError(
                    "v2 child disposition payload/causal child mismatch"
                )
        elif "child_attempt_id" in payload:
            raise EvidenceAdapterError(
                "compact child disposition duplicates its causal child identity"
            )
        if child_id in disposition_by_child:
            raise EvidenceAdapterError("v2 child has duplicate dispositions")
        disposition_by_child[child_id] = (
            event,
            payload,
            disposition_version,
        )

    state_rows = tuple(adapter.iter_state_facts())
    states = {row.state_id: row for row in state_rows}
    if len(states) != len(state_rows):
        raise EvidenceAdapterError("v2 state IDs are not unique")
    candidate_attestations = tuple(adapter.iter_candidate_attestations())
    if not candidate_attestations:
        raise EvidenceAdapterError("v2 observed attempt has no candidate attestations")
    candidate_by_snapshot = {
        row.candidate_snapshot_id: row for row in candidate_attestations
    }
    if len(candidate_by_snapshot) != len(candidate_attestations):
        raise EvidenceAdapterError("v2 candidate snapshot IDs are not unique")
    contract_versions = {state.state_contract_version for state in state_rows}
    if contract_versions != {"immutable_v2"}:
        raise EvidenceAdapterError("v2 requires the immutable state-evidence contract")
    membership_rows = tuple(adapter.iter_archive_membership_facts())
    selection_memberships = {
        row.state_id: row
        for row in membership_rows
        if row.snapshot_id == batch.selection_batch_id
    }
    final_memberships = {
        row.state_id: row
        for row in membership_rows
        if row.snapshot_phase == "attempt_final"
    }
    if len(final_memberships) != len(states) or set(final_memberships) != set(states):
        raise EvidenceAdapterError(
            "v2 immutable state ledger lacks one final membership per state"
        )

    def canonical_state_fact_row(state: Any) -> dict[str, Any]:
        membership = final_memberships[state.state_id]
        retained_parent_state_id = membership.retained_parent_state_id
        retained_depth = membership.retained_depth
        retained_path_source = membership.retained_path_source
        retention_truncated = membership.retention_truncated
        membership_scope = "attempt_final_snapshot"
        return _fixed_schema_row(
            {
                "run_id": provenance.run_id,
                "rollout_id": attempt.rollout_id,
                "attempt_uuid": attempt.attempt_id,
                "state_id": state.state_id,
                "state_role": state.role,
                "historical_parent_state_id": state.historical_parent_state_id,
                "historical_depth": state.historical_depth,
                "historical_path_source": state.historical_path_source,
                "retained_parent_state_id": retained_parent_state_id,
                "retained_depth": retained_depth,
                "retained_path_source": retained_path_source,
                "retention_truncated": retention_truncated,
                "origin_child_attempt_id": state.origin_child_attempt_id,
                "origin_child_attempt_scope": state.origin_child_attempt_scope,
                "insertion_ordinal": state.insertion_ordinal,
                "state_contract_version": state.state_contract_version,
                "archive_membership_id": membership.archive_membership_id,
                "archive_membership_snapshot_id": membership.snapshot_id,
                "archive_membership_snapshot_phase": membership.snapshot_phase,
                "archive_membership_present": membership.present,
                "archive_index_current": membership.archive_index_current,
                "archive_membership_scope": membership_scope,
                "source_fact_scope": "full_attempt_ledger",
                "typed_extensions": _typed_extensions_json(state.extensions),
            },
            fields=CANONICAL_STATE_FACT_FIELDS,
            field="v2.state_fact",
        )

    candidate_state_ids = {row.state_id for row in candidate_attestations}
    if set(selection_memberships) != candidate_state_ids:
        raise EvidenceAdapterError(
            "v2 selection-input memberships disagree with candidate states"
        )
    lineage_by_state: dict[str, Any] = {}
    for state_id in {row.state_id for row in candidate_attestations}:
        state = states[state_id]
        historical_path = _v2_lineage_paths(
            states, state_id=state_id
        )
        membership = selection_memberships[state_id]
        retained_path = _v2_membership_lineage_path(
            selection_memberships,
            state_id=state_id,
        )
        retained_depth = membership.retained_depth
        retained_source = membership.retained_path_source
        retention_truncated = membership.retention_truncated
        _nonempty(
            retained_source,
            field=f"v2.{state_id}.retained_path_source",
        )
        try:
            lineage_by_state[state_id] = validate_lineage_evidence(
                state_id=state_id,
                historical_path=historical_path,
                retained_path=retained_path,
                historical_depth=state.historical_depth,
                retained_depth=retained_depth,
                path_source=state.historical_path_source,
                retention_truncated=retention_truncated,
            )
        except GenealogyError as exc:
            raise EvidenceAdapterError(
                f"v2 state {state_id!r} has invalid lineage: {exc}"
            ) from exc
    state_extensions = {
        state_id: _required_typed_extension(
            row.extensions,
            "tt.state",
            "v2",
        )
        for state_id, row in states.items()
    }
    parent_attestations = tuple(adapter.iter_parent_selection_attestations())
    selected_slot_by_snapshot: dict[str, int] = {}
    for selected in parent_attestations:
        if selected.selection_batch_id != batch.selection_batch_id:
            raise EvidenceAdapterError("v2 parent selection references another batch")
        if selected.candidate_snapshot_id in selected_slot_by_snapshot:
            raise EvidenceAdapterError("v2 candidate is selected in more than one slot")
        selected_slot_by_snapshot[selected.candidate_snapshot_id] = selected.slot
    candidates: list[Mapping[str, Any]] = []
    for row in candidate_attestations:
        if row.selection_batch_id != batch.selection_batch_id:
            raise EvidenceAdapterError("v2 candidate references another selection batch")
        state = states.get(row.state_id)
        if state is None:
            raise EvidenceAdapterError("v2 candidate references a missing state")
        if is_puct:
            payload = _v2_exact_configuration(
                _required_typed_extension(
                    row.attestations,
                    "canonical_puct.candidate",
                ),
                expected_fields=_V2_PUCT_CANDIDATE_FIELDS | ({"puct_score"} if coverage else set()),
                field=f"v2.PUCT.candidate[{row.candidate_snapshot_id}]",
            )
            if row.state_value is None or row.prior_score is None:
                raise EvidenceAdapterError(
                    "v2 PUCT candidate requires finite state value and rank prior"
                )
            if row.pool_rank is None or row.pool_rank != row.quality_rank:
                raise EvidenceAdapterError(
                    "v2 PUCT full-source candidate rank/pool rank mismatch"
                )
            if row.allocation_features and not coverage:
                raise EvidenceAdapterError(
                    "v2 PUCT candidate cannot contain allocation features"
                )
            if row.ranking_depth != state.historical_depth:
                raise EvidenceAdapterError(
                    "v2 PUCT candidate ranking depth disagrees with state lineage"
                )
            puct_q = _finite(payload.get("puct_q"), field="v2.PUCT.puct_q")
            puct_bonus = _finite(
                payload.get("puct_bonus"), field="v2.PUCT.puct_bonus"
            )
            visit_count = _integer(
                payload.get("puct_visit_count"),
                field="v2.PUCT.puct_visit_count",
                minimum=0,
            )
            q_source = _nonempty(
                payload.get("q_source"), field="v2.PUCT.q_source"
            )
            puct_m = _finite(
                payload.get("puct_m"),
                field="v2.PUCT.puct_m",
                nullable=payload.get("puct_m") is None,
            )
            if puct_m is not None:
                if (
                    visit_count <= 0
                    or q_source != "parent_best_child"
                    or puct_q != puct_m
                ):
                    raise EvidenceAdapterError(
                        "v2 PUCT visited candidate Q/m source is inconsistent"
                    )
            elif (
                q_source != "state_value_fallback"
                or puct_q != row.state_value
            ):
                raise EvidenceAdapterError(
                    "v2 PUCT candidate Q fallback is inconsistent"
                )
        else:
            _candidate_extension_version, payload = (
                _required_typed_extension_one_of(
                    row.attestations,
                    "canonical_dft.candidate",
                    ("v1", "v2"),
                )
            )
        lineage = lineage_by_state[row.state_id]
        historical_path = lineage.historical_path
        retained_path = lineage.retained_path
        state_payload = state_extensions[row.state_id]
        membership = selection_memberships[row.state_id]
        retained_depth = membership.retained_depth
        retained_parent_state_id = membership.retained_parent_state_id
        retained_path_source = membership.retained_path_source
        retention_truncated = membership.retention_truncated
        candidates.append(
            {
                "run_id": provenance.run_id,
                "rollout_id": attempt.rollout_id,
                "attempt_uuid": attempt.attempt_id,
                "selection_batch_id": batch.selection_batch_id,
                "candidate_snapshot_id": row.candidate_snapshot_id,
                "candidate_state_id": row.state_id,
                "candidate_program_id": state_payload.get("program_id"),
                "archive_index": row.archive_index,
                "rank_state_value": row.state_value,
                "value_is_finite": row.state_value is not None,
                "historical_depth": state.historical_depth,
                "retained_depth": retained_depth,
                "historical_lineage_path": list(historical_path),
                "retained_lineage_path": list(retained_path),
                "lineage_path_source": state.historical_path_source,
                "historical_path_source": state.historical_path_source,
                "retained_path_source": retained_path_source,
                "lineage_truncated_by_retention": retention_truncated,
                "root_state_id": historical_path[0],
                "parent_state_id": state.historical_parent_state_id,
                "is_initial_state": state.role == "bootstrap",
                "state_role": state.role,
                "retained_parent_state_id": retained_parent_state_id,
                "origin_child_attempt_id": state.origin_child_attempt_id,
                "origin_child_attempt_scope": state.origin_child_attempt_scope,
                "insertion_ordinal": state.insertion_ordinal,
                "state_extensions": _typed_extensions_json(state.extensions),
                "exact_evidence_count": (
                    None if is_puct else payload.get("exact_evidence_count")
                ),
                "exact_tail_mean": (
                    None
                    if is_puct
                    else finite_float(payload.get("exact_tail_mean"))
                ),
                "quality_score": row.quality_score,
                "parent_prior": row.prior_score,
                "parent_prior_source": (
                    "ordinal_value_rank_prior" if is_puct else payload.get("prior_source")
                ),
                "parent_prior_fallback_used": (
                    False if is_puct else payload.get("prior_fallback_used")
                ),
                "quality_branch": None if is_puct else payload.get("quality_branch"),
                "frontier_prior_reason": (
                    None if is_puct else payload.get("frontier_prior_reason")
                ),
                "source_rank": row.quality_rank,
                "pool_rank": row.pool_rank,
                "quality_tie_group_size": row.quality_tie_group_size,
                "in_candidate_pool": row.pool_rank is not None,
                "selected_slot": selected_slot_by_snapshot.get(
                    row.candidate_snapshot_id
                ),
                "allocation_feature_path": (
                    [] if is_puct else payload.get("allocation_feature_path") or []
                ),
                "allocation_phi": [
                    {"feature_id": feature.feature_id, "weight": feature.value}
                    for feature in row.allocation_features
                ],
                "reference_ready": None,
                "lineage_evidence_mass_sum": None,
                "lineage_evidence_mass_l2": None,
                "lineage_evidence_max_overlap": None,
                "lineage_evidence_record_count": None,
                "puct_score": payload.get("puct_score", row.quality_score) if is_puct else None,
                "puct_q": puct_q if is_puct else None,
                "puct_bonus": puct_bonus if is_puct else None,
                "puct_visit_count": visit_count if is_puct else None,
                "typed_extensions": _typed_extensions_json(row.attestations),
            }
        )

    selectors: list[Mapping[str, Any]] = []
    for row in parent_attestations:
        candidate = candidate_by_snapshot.get(row.candidate_snapshot_id)
        if candidate is None or row.selection_batch_id != batch.selection_batch_id:
            raise EvidenceAdapterError("v2 parent selection references invalid candidate/batch")
        if is_puct:
            payload = _v2_exact_configuration(
                _required_typed_extension(
                    row.extensions,
                    "tt.parent_prompt_snapshot",
                ),
                expected_fields=_V2_PUCT_PARENT_FIELDS,
                field=f"v2.PUCT.parent[{row.parent_selection_id}]",
            )
            candidate_payload = _v2_exact_configuration(
                _required_typed_extension(
                    candidate.attestations,
                    "canonical_puct.candidate",
                ),
                expected_fields=_V2_PUCT_CANDIDATE_FIELDS | ({"puct_score"} if coverage else set()),
                field=f"v2.PUCT.candidate[{candidate.candidate_snapshot_id}]",
            )
            if payload.get("quality_semantics") != batch_payload.get("formula_id"):
                raise EvidenceAdapterError(
                    "v2 PUCT parent quality semantics disagrees with its batch"
                )
            if payload.get("prompt_snapshot_source") != "post_refresh_selected_state":
                raise EvidenceAdapterError("v2 PUCT prompt snapshot source is invalid")
            if payload.get("history_cutoff_rollout_id") != attempt.rollout_id - 1:
                raise EvidenceAdapterError("v2 PUCT parent history cutoff is invalid")
            if not isinstance(payload.get("initial_state_refresh_applied"), bool):
                raise EvidenceAdapterError(
                    "v2 PUCT initial-state refresh attestation must be boolean"
                )
        else:
            payload = _required_typed_extension(
                row.extensions, "canonical_dft.parent_selection"
            )
            _candidate_extension_version, candidate_payload = (
                _required_typed_extension_one_of(
                    candidate.attestations,
                    "canonical_dft.candidate",
                    ("v1", "v2"),
                )
            )
        state = states[candidate.state_id]
        lineage = lineage_by_state[candidate.state_id]
        historical_path = lineage.historical_path
        retained_path = lineage.retained_path
        membership = selection_memberships[candidate.state_id]
        selected_retained_depth = membership.retained_depth
        retained_path_source = membership.retained_path_source
        retention_truncated = membership.retention_truncated
        selectors.append(
            {
                "run_label": run_label,
                "run_id": provenance.run_id,
                "rollout_id": attempt.rollout_id,
                "attempt_uuid": attempt.attempt_id,
                "selection_batch_id": batch.selection_batch_id,
                "selector_slot": row.slot,
                "parent_selection_id": row.parent_selection_id,
                "candidate_snapshot_id": row.candidate_snapshot_id,
                "selected_state_id": candidate.state_id,
                "selection_status": row.selection_status,
                "selection_status_reason": row.selection_status_reason,
                "selector_name": (
                    batch_payload.get("selector_method_name") if is_puct else None
                ),
                "parent_selector": (
                    batch_payload.get("parent_selector") if is_puct else None
                ),
                "candidate_count_total": (
                    batch_payload.get("candidate_source_count") if is_puct else None
                ),
                "candidate_pool_size_before_slot": (
                    batch_payload.get("candidate_pool_count") if is_puct else None
                ),
                "history_cutoff_rollout_id": (
                    payload.get("history_cutoff_rollout_id") if is_puct else None
                ),
                "initial_state_refresh_applied": (
                    payload.get("initial_state_refresh_applied") if is_puct else None
                ),
                "current_frontier_value": None,
                "ftba_quality_semantics": None,
                "ftba_threshold_policy": None,
                "ftba_threshold_value_current": None,
                "prompt_parent_code_hash": (
                    payload.get("prompt_parent_code_hash") if is_puct else None
                ),
                "prompt_parent_construction_hash": (
                    payload.get("prompt_parent_construction_hash") if is_puct else None
                ),
                "prompt_snapshot_source": (
                    payload.get("prompt_snapshot_source") if is_puct else None
                ),
                "rank_code_hash": None,
                "rank_construction_hash": None,
                "rank_raw_score": None,
                "rank_state_value": candidate.state_value if is_puct else None,
                "selected_program_id": state_extensions[candidate.state_id].get(
                    "program_id"
                ),
                "selected_parent_state_id": state.historical_parent_state_id,
                "selected_historical_depth": state.historical_depth,
                "selected_retained_depth": selected_retained_depth,
                "historical_lineage_path": list(historical_path),
                "retained_lineage_path": list(retained_path),
                "lineage_path_source": state.historical_path_source,
                "historical_path_source": state.historical_path_source,
                "retained_path_source": retained_path_source,
                "lineage_truncated_by_retention": retention_truncated,
                "source_rank_state_value": candidate.state_value,
                "source_selected_q": None if is_puct else candidate.quality_score,
                "source_selected_rank": candidate.quality_rank,
                "source_selected_pool_rank": candidate.pool_rank,
                "selected_parent_prior": candidate.prior_score,
                "selected_quality_branch": (
                    None if is_puct else candidate_payload.get("quality_branch")
                ),
                "selected_frontier_prior_reason": candidate_payload.get(
                    "frontier_prior_reason"
                ) if not is_puct else None,
                "selected_exact_evidence_count": (
                    None if is_puct else candidate_payload.get("exact_evidence_count")
                ),
                "selected_exact_tail_mean": (
                    None
                    if is_puct
                    else finite_float(candidate_payload.get("exact_tail_mean"))
                ),
                "selected_puct_score": candidate_payload.get("puct_score", candidate.quality_score) if is_puct else None,
                "selected_puct_Q": (
                    candidate_payload.get("puct_q") if is_puct else None
                ),
                "selected_puct_bonus": (
                    candidate_payload.get("puct_bonus") if is_puct else None
                ),
                "selected_puct_n": (
                    candidate_payload.get("puct_visit_count") if is_puct else None
                ),
                "prompt_parent_value": payload.get("prompt_parent_value"),
                "prompt_parent_raw_score": payload.get("prompt_parent_raw_score"),
                "typed_extensions": _typed_extensions_json(row.extensions),
            }
        )
    selectors.sort(key=lambda row: int(row["selector_slot"]))

    selected_by_slot = {
        int(row["selector_slot"]): str(row["selected_state_id"]) for row in selectors
    }
    allocation_steps: list[Mapping[str, Any]] = []
    for row in adapter.iter_allocation_attestations():
        candidate = candidate_by_snapshot.get(row.candidate_snapshot_id)
        if candidate is None or row.selection_batch_id != batch.selection_batch_id:
            raise EvidenceAdapterError("v2 allocation references invalid candidate/batch")
        if is_puct:
            payload = _v2_exact_configuration(
                _required_typed_extension(
                    row.attestations,
                    "canonical_puct.allocation_step",
                ),
                expected_fields=_V2_PUCT_ALLOCATION_FIELDS,
                field=f"v2.PUCT.allocation[{row.allocation_step_id}]",
            )
        else:
            payload = _required_typed_extension(
                row.attestations, "canonical_dft.allocation_step"
            )
        selected = payload.get("selected")
        if not isinstance(selected, bool):
            raise EvidenceAdapterError("v2 allocation selected attestation must be boolean")
        expected_selected = selected_by_slot.get(row.slot) == candidate.state_id
        if selected != expected_selected:
            raise EvidenceAdapterError(
                "v2 allocation selected attestation disagrees with parent selection"
            )
        max_extensions = [
            extension.payload
            for extension in row.attestations
            if extension.extension_type == "canonical_dft.max_allocation_step"
            and extension.schema_version == "v1"
        ]
        if is_puct and not coverage:
            if max_extensions:
                raise EvidenceAdapterError(
                    "v2 PUCT allocation cannot contain DFT Max attestations"
                )
            covered_best_before = ()
            covered_best_after = ()
        elif batch_payload.get("allocation_type") == "max":
            if len(max_extensions) != 1:
                raise EvidenceAdapterError(
                    "v2 Max allocation requires one covered-best attestation"
                )
            max_payload = max_extensions[0]
            if set(max_payload) != {
                "state_semantics",
                "covered_best_before",
                "covered_best_after",
            } or max_payload.get("state_semantics") != "covered_best":
                raise EvidenceAdapterError(
                    "v2 Max covered-best attestation is invalid"
                )
            covered_best_before = _covered_best(
                max_payload.get("covered_best_before"),
                field="v2.covered_best_before",
            )
            covered_best_after = _covered_best(
                max_payload.get("covered_best_after"),
                field="v2.covered_best_after",
            )
        else:
            if max_extensions:
                raise EvidenceAdapterError(
                    "non-Max v2 allocation contains a Max attestation"
                )
            covered_best_before = ()
            covered_best_after = ()
        residual_before = tuple(
            (item.feature_id, item.value) for item in row.residual_before
        )
        residual_after = tuple(
            (item.feature_id, item.value) for item in row.residual_after
        )
        allocation_type = batch_payload.get("allocation_type")
        if is_puct and not coverage:
            if (
                not selected
                or row.marginal_gain is not None
                or row.slot_rank != 1
                or residual_before
                or residual_after
                or covered_best_before
                or covered_best_after
                or row.allocation_score != candidate.quality_score
            ):
                raise EvidenceAdapterError(
                    "v2 PUCT winner-only allocation row violates its contract"
                )
        elif allocation_type == "max":
            if residual_before or residual_after:
                raise EvidenceAdapterError(
                    "v2 Max allocation cannot attest residual state"
                )
        elif allocation_type in {"ranked_topk", "ranked_greedy_hard_lineage"}:
            if (
                residual_before
                or residual_after
                or covered_best_before
                or covered_best_after
            ):
                raise EvidenceAdapterError(
                    "v2 ranked allocation cannot attest feature state"
                )
        else:
            raise EvidenceAdapterError(
                f"unsupported v2 allocation type {allocation_type!r}"
            )
        if not selected and (
            residual_before
            or residual_after
            or covered_best_before
            or covered_best_after
        ):
            raise EvidenceAdapterError(
                "v2 non-winner allocation cannot attest feature state"
            )
        allocation_steps.append(
            {
                "run_id": provenance.run_id,
                "rollout_id": attempt.rollout_id,
                "attempt_uuid": attempt.attempt_id,
                "selection_batch_id": batch.selection_batch_id,
                "allocation_step_id": row.allocation_step_id,
                "slot": row.slot,
                "candidate_snapshot_id": row.candidate_snapshot_id,
                "candidate_state_id": candidate.state_id,
                "allocation_type": allocation_type,
                "marginal_gain": row.marginal_gain,
                "allocation_score": row.allocation_score,
                "slot_rank": row.slot_rank,
                "selected_at_slot": selected,
                "residual_before": [
                    {"feature_id": feature_id, "residual": residual}
                    for feature_id, residual in residual_before
                ],
                "residual_after": [
                    {"feature_id": feature_id, "residual": residual}
                    for feature_id, residual in residual_after
                ],
                "covered_best_before": [
                    {"feature_id": feature_id, "covered_best": covered}
                    for feature_id, covered in covered_best_before
                ],
                "covered_best_after": [
                    {"feature_id": feature_id, "covered_best": covered}
                    for feature_id, covered in covered_best_after
                ],
                "effective_lambda": finite_float(
                    batch_payload.get("effective_lambda")
                ),
                "typed_extensions": _typed_extensions_json(row.attestations),
            }
        )

    if is_puct and not coverage:
        actual_count = _integer(
            batch_payload.get("actual_selected_parent_count"),
            field="v2.PUCT.actual_selected_parent_count",
            minimum=0,
        )
        if (
            len(candidates) != batch_payload.get("candidate_source_count")
            or len(selectors) != actual_count
            or len(allocation_steps) != actual_count
            or [int(row["selector_slot"]) for row in selectors]
            != list(range(actual_count))
            or [int(row["slot"]) for row in allocation_steps]
            != list(range(actual_count))
        ):
            raise EvidenceAdapterError(
                "v2 PUCT candidate/selection/allocation cardinality mismatch"
            )

    children: list[Mapping[str, Any]] = []
    for ordinal, row in enumerate(adapter.iter_child_facts()):
        if row.attempt_id != attempt.attempt_id:
            raise EvidenceAdapterError("v2 child references another attempt")

        outcomes = [
            extension for extension in row.extensions
            if extension.extension_type == "tt.child_outcome"
        ]
        if len(outcomes) != 1 or outcomes[0].schema_version != "v3":
            raise EvidenceAdapterError("expected exactly one tt.child_outcome/v3 extension")
        outcome = outcomes[0].payload
        if not isinstance(outcome, Mapping):
            raise EvidenceAdapterError("tt.child_outcome/v3 payload must be an object")
        child_program_id = outcome.get("child_program_id")
        evaluation_metrics = outcome.get("evaluation_metrics")
        numeric_correctness = outcome.get("numeric_correctness")
        outcome_operational = outcome.get("operational")
        outcome_sampler_update = outcome.get("sampler_update")
        if not isinstance(evaluation_metrics, Mapping):
            raise EvidenceAdapterError("tt.child_outcome/v3 evaluation_metrics must be an object")
        raw_score = None
        for metric_name, observation in evaluation_metrics.items():
            if not isinstance(metric_name, str) or not metric_name:
                raise EvidenceAdapterError("tt.child_outcome/v3 has an invalid metric name")
            value = _typed_observation_value(
                observation,
                field=f"tt.child_outcome/v3.evaluation_metrics.{metric_name}",
            )
            if metric_name == "raw_score":
                raw_score = finite_float(value)
        _typed_observation_value(
            numeric_correctness,
            field="tt.child_outcome/v3.numeric_correctness",
        )
        if not isinstance(outcome_operational, Mapping):
            raise EvidenceAdapterError("tt.child_outcome/v3 operational must be an object")
        if not isinstance(outcome_sampler_update, Mapping):
            raise EvidenceAdapterError("tt.child_outcome/v3 sampler_update must be an object")
        if outcome_operational.get("evaluation_status") != row.evaluation_status:
            raise EvidenceAdapterError("tt.child_outcome/v3 evaluation_status conflicts with child record")
        if outcome_operational.get("infrastructure_status") != row.infrastructure_status:
            raise EvidenceAdapterError("tt.child_outcome/v3 infrastructure_status conflicts with child record")

        proposed_state_id = None
        if outcome_sampler_update.get("archived_state_id") != row.generated_state_id:
            raise EvidenceAdapterError("tt.child_outcome/v3 archived-state identity conflict")
        proposed_state = outcome_sampler_update.get("proposed_state")
        if proposed_state is not None:
            if not isinstance(proposed_state, Mapping):
                raise EvidenceAdapterError("tt.child_outcome/v3 proposed_state must be an object or null")
            proposed_state_id = _nonempty(
                proposed_state.get("state_id"),
                field="tt.child_outcome/v3.proposed_state.state_id",
            )
            proposed_parent_id = proposed_state.get("historical_parent_state_id")
            if proposed_parent_id is not None and proposed_parent_id != row.parent_state_id:
                raise EvidenceAdapterError("tt.child_outcome/v3 proposed-state parent conflict")

        evaluation_completed = row.evaluation_status == "completed"
        infra_excluded = row.infrastructure_status != "ok"
        disposition = disposition_by_child.get(row.child_attempt_id)
        disposition_event = None
        disposition_payload: Mapping[str, Any] | None = None
        disposition_version: str | None = None
        disposition_scope = "unavailable_runtime_update_v1"
        train_reward_observation = None
        train_reward_source_key = None
        response_attestation = None
        operational_disposition = None
        sampler_update_disposition = None
        entered_train_batch = None
        disposition_extensions: list[dict[str, Any]] = []
        if disposition is not None:
            disposition_event, disposition_payload, disposition_version = disposition
            if disposition_version == "v2":
                expected_payload_fields = {
                    "entered_train_batch",
                    "train_reward",
                    "train_reward_source_key",
                    "response",
                    "operational",
                }
                if set(disposition_payload) != expected_payload_fields:
                    raise EvidenceAdapterError(
                        "compact child disposition has unexpected fields"
                    )
            entered_train_batch = disposition_payload.get("entered_train_batch")
            if not isinstance(entered_train_batch, bool):
                raise EvidenceAdapterError(
                    "v2 child disposition entered_train_batch must be boolean"
                )
            train_reward_observation = disposition_payload.get("train_reward")
            _typed_observation_value(
                train_reward_observation,
                field="v2.child_disposition.train_reward",
            )
            train_reward_source_key = disposition_payload.get(
                "train_reward_source_key"
            )
            if not isinstance(train_reward_source_key, str):
                raise EvidenceAdapterError(
                    "v2 child disposition train_reward_source_key must be a string"
                )
            response_attestation = disposition_payload.get("response")
            operational_disposition = disposition_payload.get("operational")
            sampler_update_disposition = disposition_payload.get("sampler_update")
            if not isinstance(response_attestation, Mapping):
                raise EvidenceAdapterError(
                    "v2 child disposition response must be an object"
                )
            if not isinstance(operational_disposition, Mapping):
                raise EvidenceAdapterError(
                    "v2 child disposition operational must be an object"
                )
            if disposition_version == "v1":
                if not isinstance(sampler_update_disposition, Mapping):
                    raise EvidenceAdapterError(
                        "v2 child disposition sampler_update must be an object"
                    )
            else:
                if sampler_update_disposition is not None:
                    raise EvidenceAdapterError(
                        "compact child disposition duplicates sampler-update facts"
                    )
                if set(response_attestation) != {
                    "character_length",
                    "reported_token_length",
                    "cap_truncated",
                }:
                    raise EvidenceAdapterError(
                        "compact child disposition response has unexpected fields"
                    )
                if set(operational_disposition) != {
                    "infra_error_phase",
                    "error_type",
                    "timeout",
                    "exit_code",
                }:
                    raise EvidenceAdapterError(
                        "compact child disposition operational facts are not minimal"
                    )
            for field_name, observation in operational_disposition.items():
                _typed_observation_value(
                    observation,
                    field=f"v2.child_disposition.operational.{field_name}",
                )
            if sampler_update_disposition is not None:
                for field_name, observation in sampler_update_disposition.items():
                    _typed_observation_value(
                        observation,
                        field=f"v2.child_disposition.sampler_update.{field_name}",
                    )
            disposition_scope = "full_attempt_ledger"
            disposition_extensions = _typed_extensions_json(
                disposition_event.extensions
            )

        immediate_entered_parent_buffer = outcome_sampler_update.get("entered_parent_buffer")
        immediate_outcome = outcome_sampler_update.get("outcome")
        update_status = (
            _typed_observation_value(
                sampler_update_disposition.get("update_status"),
                field="v2.child_disposition.sampler_update.update_status",
            )
            if sampler_update_disposition is not None
            and "update_status" in sampler_update_disposition
            else outcome_sampler_update.get("update_status")
        )
        evidence_reward = _v2_child_sampler_reward(
            reward=row.reward,
            evaluation_completed=evaluation_completed,
            infra_excluded=infra_excluded,
            outcome=immediate_outcome,
            update_status=update_status,
        )
        rejection_reason = (
            _typed_observation_value(
                sampler_update_disposition.get("rejection_reason"),
                field="v2.child_disposition.sampler_update.rejection_reason",
            )
            if sampler_update_disposition is not None
            and "rejection_reason" in sampler_update_disposition
            else outcome_sampler_update.get("rejection_reason")
        )
        infra_error_phase = (
            _typed_observation_value(
                outcome_operational["infra_error_phase"],
                field="tt.child_outcome/v3.operational.infra_error_phase",
            )
            if "infra_error_phase" in outcome_operational
            else None
        )
        children.append(
            {
                "run_label": run_label,
                "run_id": provenance.run_id,
                "rollout_id": attempt.rollout_id,
                "attempt_uuid": attempt.attempt_id,
                "selection_batch_id": batch.selection_batch_id,
                "parent_selection_id": row.parent_selection_id,
                "parent_state_id": row.parent_state_id,
                "child_attempt_id": row.child_attempt_id,
                "rollout_idx_within_parent": row.expected_bundle_index,
                "source_child_row_index": ordinal,
                # Archive insertion is attested separately by an inserted
                # runtime event and a generation edge.
                "child_state_id": proposed_state_id or row.generated_state_id,
                "child_program_id": child_program_id,
                "raw_score": raw_score,
                "raw_score_is_finite": raw_score is not None,
                "sampler_reward": evidence_reward,
                "sampler_reward_is_finite": evidence_reward is not None,
                "archived_sampler_reward": row.reward,
                "objective_value": row.objective_value,
                "correctness": row.correctness,
                "evaluation_status": row.evaluation_status,
                "infrastructure_status": row.infrastructure_status,
                "child_outcome_evidence_version": outcomes[0].schema_version,
                "evaluation_metrics": evaluation_metrics,
                "numeric_correctness_observation": numeric_correctness,
                "child_outcome_operational": outcome_operational,
                "child_outcome_sampler_update": outcome_sampler_update,
                "evaluation_completed": evaluation_completed,
                "infra_error_phase": infra_error_phase,
                "infra_excluded": infra_excluded,
                "evidence_source": "execution_evidence_v2",
                "entered_parent_buffer_immediate": immediate_entered_parent_buffer,
                "entered_train_batch": entered_train_batch,
                "sampler_outcome_immediate": immediate_outcome,
                "tt_update_status": update_status,
                "rejection_reason": rejection_reason,
                "disposition_event_id": (
                    disposition_event.runtime_event_id
                    if disposition_event is not None
                    else None
                ),
                "disposition_event_version": (
                    disposition_event.event_version
                    if disposition_event is not None
                    else None
                ),
                "disposition_occurred_at_unix_s": (
                    disposition_event.occurred_at_unix_s
                    if disposition_event is not None
                    else None
                ),
                "disposition_evidence_scope": disposition_scope,
                "train_reward_observation": train_reward_observation,
                "train_reward_source_key": train_reward_source_key,
                "response_attestation": response_attestation,
                "operational_disposition": operational_disposition,
                "sampler_update_disposition": sampler_update_disposition,
                "disposition_typed_extensions": disposition_extensions,
                "typed_extensions": _typed_extensions_json(row.extensions),
            }
        )
    child_ids = {str(row["child_attempt_id"]) for row in children}
    disposition_ids = set(disposition_by_child)
    extra_dispositions = disposition_ids - child_ids
    if extra_dispositions:
        raise EvidenceAdapterError(
            "v2 child disposition references an unknown canonical child"
        )
    if runtime_requires_dispositions and disposition_ids != child_ids:
        missing_count = len(child_ids - disposition_ids)
        raise EvidenceAdapterError(
            "runtime-update v2 requires exactly one disposition per child; "
            f"missing {missing_count}"
        )
    child_by_id = {str(row["child_attempt_id"]): row for row in children}

    def _single_event_reference(
        references: Sequence[Any], record_kind: str, *, field: str
    ) -> str | None:
        matches = [row.record_id for row in references if row.record_kind == record_kind]
        if len(matches) > 1:
            raise EvidenceAdapterError(f"v2 event has multiple {field} references")
        return matches[0] if matches else None

    events: list[Mapping[str, Any]] = []
    for row in sampler_event_facts:
        if row.attempt_id != attempt.attempt_id:
            raise EvidenceAdapterError("v2 event references another attempt")
        payload = _required_typed_extension(row.extensions, "tt.runtime_event")
        event_category = _nonempty(
            payload.get("event_category"), field="v2.event_category"
        )
        if row.event_type != event_category:
            raise EvidenceAdapterError(
                "v2 runtime event type disagrees with its typed attestation"
            )
        causal_batch_id = _single_event_reference(
            row.causal_references, "selection_batch", field="selection batch"
        )
        causal_parent_id = _single_event_reference(
            row.causal_references, "parent_selection", field="parent selection"
        )
        causal_child_id = _single_event_reference(
            row.causal_references, "child_attempt", field="child attempt"
        )
        subject_state_ref = _single_event_reference(
            row.subject_references, "state", field="subject state"
        )
        subject_ids: dict[str, str | None] = {}
        subject_scopes: dict[str, str] = {}
        for family, record_kind in (
            ("selection_batch", "selection_batch"),
            ("parent_selection", "parent_selection"),
            ("child_attempt", "child_attempt"),
        ):
            origin_id = payload.get(f"subject_origin_{family}_id")
            scope = payload.get(f"subject_origin_{family}_scope")
            if scope not in {"local_attempt", "prior_attempt", "unavailable"}:
                raise EvidenceAdapterError(
                    f"v2 event subject {family} scope is invalid"
                )
            subject_scopes[family] = scope
            if scope == "unavailable":
                if origin_id is not None:
                    raise EvidenceAdapterError(
                        f"v2 event unavailable subject {family} has an identity"
                    )
                subject_ids[family] = None
                continue
            origin_id = _nonempty(
                origin_id, field=f"v2.event.subject_origin_{family}_id"
            )
            if scope == "local_attempt":
                subject_ref = _single_event_reference(
                    row.subject_references,
                    record_kind,
                    field=f"subject {family}",
                )
                if subject_ref != origin_id:
                    raise EvidenceAdapterError(
                        f"v2 event local subject {family} reference mismatch"
                    )
            subject_ids[family] = origin_id
        subject_state_id = payload.get("subject_state_id")
        if subject_state_id is not None:
            subject_state_id = _nonempty(
                subject_state_id, field="v2.event.subject_state_id"
            )
        event_stage = payload.get("event_stage")
        event_reason = payload.get("event_reason")
        transient_rejected_state = (
            subject_state_ref is None
            and subject_state_id is not None
            and subject_state_id not in states
            and event_category == "rejected"
            and event_stage == "update"
            and event_reason in {"duplicate_reject", "task_filter_reject"}
            and payload.get("buffer_entry_phase") == "pre_insert"
            and causal_batch_id is not None
            and causal_parent_id is not None
            and causal_child_id is not None
            and subject_ids["selection_batch"] == causal_batch_id
            and subject_ids["parent_selection"] == causal_parent_id
            and subject_ids["child_attempt"] == causal_child_id
            and causal_child_id in child_by_id
            and child_by_id[causal_child_id].get("child_state_id")
            in {None, subject_state_id}
        )
        if subject_state_ref != subject_state_id and not transient_rejected_state:
            raise EvidenceAdapterError("v2 event subject state reference mismatch")
        normalized = {
            "run_label": run_label,
            "run_id": provenance.run_id,
            "rollout_id": attempt.rollout_id,
            "attempt_uuid": attempt.attempt_id,
            "event_index": row.event_index,
            "sampler_event_id": row.runtime_event_id,
            "event_version": row.event_version,
            "occurred_at_unix_s": row.occurred_at_unix_s,
            "selection_batch_id": causal_batch_id,
            "event_category": event_category,
            "event_stage": event_stage,
            "event_reason": event_reason,
            "event_time_order": None,
            "buffer_entry_phase": payload.get("buffer_entry_phase"),
            "stats_update_source": payload.get("stats_update_source"),
            "stats_update_applies_before_buffer_filter": payload.get(
                "stats_update_applies_before_buffer_filter"
            ),
            "topk_update_semantics": payload.get("topk_update_semantics"),
            "buffer_size_before": payload.get("buffer_size_before"),
            "buffer_size_after": payload.get("buffer_size_after"),
            "max_buffer_size": payload.get("max_buffer_size"),
            "trigger_child_state_id": payload.get("trigger_child_state_id"),
            "child_attempt_id": causal_child_id,
            "parent_selection_id": causal_parent_id,
            "parent_state_id": payload.get("subject_parent_state_id"),
            "causal_references": [
                {"record_kind": item.record_kind, "record_id": item.record_id}
                for item in row.causal_references
            ],
            "subject_references": [
                {"record_kind": item.record_kind, "record_id": item.record_id}
                for item in row.subject_references
            ],
            "subject_child_attempt_id": subject_ids["child_attempt"],
            "subject_child_attempt_scope": subject_scopes["child_attempt"],
            "subject_parent_selection_id": subject_ids["parent_selection"],
            "subject_parent_selection_scope": subject_scopes["parent_selection"],
            "subject_parent_state_id": payload.get("subject_parent_state_id"),
            "subject_state_id": subject_state_id,
            "subject_selection_batch_id": subject_ids["selection_batch"],
            "subject_selection_batch_scope": subject_scopes["selection_batch"],
            "subject_raw_score": finite_float(payload.get("subject_raw_score")),
            "subject_value": finite_float(payload.get("subject_value")),
            "subject_program_id": payload.get("subject_program_id"),
            "subject_code_hash": payload.get("subject_code_hash"),
            "subject_construction_hash": payload.get("subject_construction_hash"),
            "subject_historical_lineage_path": payload.get(
                "subject_lineage_path_ids_root_to_self"
            ),
            "subject_retained_lineage_path": payload.get(
                "subject_retained_lineage_path_ids_root_to_self"
            ),
            "subject_historical_depth": payload.get("subject_historical_depth"),
            "subject_retained_depth": payload.get("subject_retained_depth"),
            "subject_lineage_truncated_by_retention": payload.get(
                "subject_lineage_truncated_by_retention"
            ),
            "ftba_child_sampler_reward": None,
            "ftba_evaluation_completed": None,
            "ftba_infra_error_phase": None,
            "puct_T_before": payload.get("puct_T_before"),
            "puct_T_after": payload.get("puct_T_after"),
            "m_before": finite_float(payload.get("m_before")),
            "m_after": finite_float(payload.get("m_after")),
            "affected_visit_n_before_after": payload.get(
                "affected_visit_n_before_after"
            ),
            "affected_visit_state_ids": payload.get("affected_visit_state_ids"),
            "affected_m_state_id": payload.get("affected_m_state_id"),
            "typed_extensions": _typed_extensions_json(row.extensions),
        }
        events.append(normalized)

    for event in events:
        if event.get("event_reason") not in {
            "inserted",
            "duplicate_reject",
            "task_filter_reject",
        }:
            continue
        child_id = event.get("child_attempt_id")
        proposed_state_id = event.get("subject_state_id")
        if not (
            isinstance(child_id, str)
            and child_id
            and isinstance(proposed_state_id, str)
            and proposed_state_id
        ):
            continue
        child = child_by_id.get(child_id)
        if child is None:
            raise EvidenceAdapterError(
                "v2 proposed-state event references a missing child"
            )
        recorded_state_id = child.get("child_state_id")
        if recorded_state_id is not None and recorded_state_id != proposed_state_id:
            raise EvidenceAdapterError(
                "v2 child and runtime event proposed-state identities disagree"
            )
        child["child_state_id"] = proposed_state_id

    selector_by_id = {str(row["parent_selection_id"]): row for row in selectors}
    generation_edges: list[Mapping[str, Any]] = []
    for event in events:
        if event.get("event_category") != "inserted":
            if event.get("event_reason") == "inserted":
                raise EvidenceAdapterError(
                    "v2 inserted event reason has a non-inserted event type"
                )
            continue
        if event.get("event_reason") != "inserted":
            raise EvidenceAdapterError(
                "v2 inserted event type has a non-inserted reason"
            )
        child_id = event.get("subject_child_attempt_id") or event.get(
            "child_attempt_id"
        )
        selection_id = event.get("subject_parent_selection_id") or event.get(
            "parent_selection_id"
        )
        child_state_id = event.get("subject_state_id") or event.get(
            "child_state_id"
        )
        parent_state_id = event.get("subject_parent_state_id") or event.get(
            "parent_state_id"
        )
        if not all(
            isinstance(value, str) and value
            for value in (child_id, selection_id, child_state_id, parent_state_id)
        ):
            raise EvidenceAdapterError("v2 inserted event lacks complete edge identity")
        child = child_by_id.get(str(child_id))
        selection = selector_by_id.get(str(selection_id))
        if child is None or selection is None:
            raise EvidenceAdapterError("v2 inserted event references missing child/selection")
        if (
            child.get("child_state_id") != child_state_id
            or child.get("parent_state_id") != parent_state_id
            or child.get("parent_selection_id") != selection_id
            or selection.get("selected_state_id") != parent_state_id
            or child_state_id not in states
        ):
            raise EvidenceAdapterError("v2 inserted event edge identity mismatch")
        generated_state = states[str(child_state_id)]
        if (
            generated_state.origin_child_attempt_scope != "local_attempt"
            or generated_state.origin_child_attempt_id != child_id
            or generated_state.historical_parent_state_id != parent_state_id
        ):
            raise EvidenceAdapterError(
                "v2 inserted event disagrees with generated-state provenance"
            )
        generation_edges.append(
            {
                "run_label": run_label,
                "run_id": provenance.run_id,
                "generation_rollout_id": attempt.rollout_id,
                "attempt_uuid": attempt.attempt_id,
                "event_index": event.get("event_index"),
                "child_state_id": child_state_id,
                "parent_state_id": parent_state_id,
                "child_attempt_id": child_id,
                "parent_selection_id": selection_id,
                "edge_evidence_source": "inserted_runtime_event",
            }
        )

    quality_component = component_by_kind["quality_model"]
    allocation_component = component_by_kind["allocator"]
    runtime_component = component_by_kind["runtime_update_policy"]
    run_metadata = provenance.provenance
    manifest = {
        "source_schema_version": provenance.source_schema_version,
        "source_selector_schema_version": (
            batch_payload.get("selector_schema_version")
            if batch_payload.get("allocation_type") == "max"
            else allocation_component.component_id
        ),
        "adapter_id": "execution_evidence_v2_canonical_dft",
        "run_id": provenance.run_id,
        "rollout_id": attempt.rollout_id,
        "attempt_uuid": attempt.attempt_id,
        "selection_batch_id": batch.selection_batch_id,
        "attempt_index": attempt.attempt_index,
        "invocation_id": attempt.invocation_id,
        "allocation_type": batch_payload.get("allocation_type"),
        "lineage_weighting": allocation_component.configuration.get("lineage_weighting", "inverse_depth"),
        "k": batch.requested_parent_count,
        "r_target": batch.sampling_count,
        "pool_multiplier": batch_payload.get("candidate_pool_multiplier"),
        "frontier_prior_c": batch_payload.get("frontier_prior_c"),
        "quality_component_id": quality_component.component_id,
        "allocation_component_id": (
            allocation_component.component_id
            if allocation_component is not None
            else None
        ),
        "runtime_update_component_id": (
            runtime_component.component_id if runtime_component is not None else None
        ),
        "effective_lambda": finite_float(batch_payload.get("effective_lambda")),
        "lambda_policy_attestation": batch_payload.get("lambda_policy"),
        "lambda_total_rollouts": batch_payload.get("lambda_total_rollouts"),
        "lambda_progress": finite_float(batch_payload.get("lambda_progress")),
        "problem_root_id": batch_payload.get("problem_root_id"),
        "allocation_topology_policy": batch_payload.get("topology_policy"),
        "candidate_pool_policy": candidate_pool_policy,
        "candidate_source_policy": "all_retained_archive_states",
        "quality_formula_id": batch_payload.get("formula_id"),
        "source_quality_formula_id": batch_payload.get("formula_id"),
        "source_historical_formula_id": None,
        "source_quality_semantics": batch_payload.get("formula_id"),
        "write_completion_status": "complete",
        "pending_state": "drained_clean",
        "selection_batch_count": 1,
        "selection_call_indices_seen": [batch.call_index],
        "target_selected_parent_count": batch.requested_parent_count,
        "expected_parent_slots": batch.requested_parent_count,
        "selected_parent_count": len(selectors),
        "realized_parent_count": sum(
            row["selection_status"] == "realized" for row in selectors
        ),
        "family": run_metadata.get("family"),
        "task_profile": run_metadata.get("profile"),
        "task_id": provenance.task_id,
        "model": run_metadata.get("model"),
        "baseline_semantics": run_metadata.get("baseline_semantics"),
        "raw_score_provenance": run_metadata.get("raw_score_source"),
        "raw_score_direction": run_metadata.get("optimize_direction"),
        "failure_raw_score_semantics": failure_raw_score_semantics,
        "history_bundle_count": batch_payload.get("history_bundle_count"),
        "history_cutoff_policy": batch_payload.get("history_cutoff_policy"),
        "history_observation_policy": (
            quality_component.configuration["history_observation_policy"]
            if not is_puct and quality_component.version == "v2"
            else "exclude_any_infra_v1"
        ),
        "reference_child_reward_count": batch_payload.get(
            "reference_child_reward_count"
        ),
        "reference_ready": batch_payload.get("reference_ready"),
        "current_frontier_value": None,
        "row_counts": {
            "candidates": len(candidates),
            "parent_selections": len(selectors),
            "child_attempts": len(children),
            "sampler_events": len(events),
            "allocation_steps": len(allocation_steps),
        },
        "typed_batch_attestations": _typed_extensions_json(batch.attestations),
        "attempt_extensions": _typed_extensions_json(attempt.extensions),
        "run_provenance": _run_provenance_json(provenance),
    }
    if is_puct:
        source_component = component_by_kind["candidate_source"]
        pool_component = component_by_kind["pool_policy"]
        manifest = {
            "source_schema_version": provenance.source_schema_version,
            "source_selector_schema_version": batch_payload.get(
                "selector_schema_version"
            ),
            "selector_family": "canonical_puct",
            "adapter_id": "execution_evidence_v2_canonical_puct",
            "run_id": provenance.run_id,
            "rollout_id": attempt.rollout_id,
            "attempt_uuid": attempt.attempt_id,
            "selection_batch_id": batch.selection_batch_id,
            "attempt_index": attempt.attempt_index,
            "invocation_id": attempt.invocation_id,
            "allocation_type": batch_payload.get("allocation_type"),
            "lineage_policy": batch_payload.get("lineage_policy"),
            "allocation_trace_scope": "winner_only",
            "selection_shortfall_reason": batch_payload.get(
                "selection_shortfall_reason"
            ),
            "requested_parent_count": batch.requested_parent_count,
            "actual_selected_parent_count": batch_payload.get(
                "actual_selected_parent_count"
            ),
            "sampling_count": batch.sampling_count,
            "candidate_source_count": batch_payload.get("candidate_source_count"),
            "candidate_pool_count": batch_payload.get("candidate_pool_count"),
            "candidate_pool_policy": candidate_pool_policy,
            "puct_c": batch_payload.get("puct_c"),
            "puct_T": batch_payload.get("puct_T"),
            "puct_scale_scope": batch_payload.get("puct_scale_scope"),
            "puct_scale_value": batch_payload.get("puct_scale_value"),
            "q_formula_id": batch_payload.get("q_formula_id"),
            "prior_formula_id": batch_payload.get("prior_formula_id"),
            "scale_formula_id": batch_payload.get("scale_formula_id"),
            "score_formula_id": batch_payload.get("score_formula_id"),
            "sort_formula_id": batch_payload.get("sort_formula_id"),
            "value_span_floor": batch_payload.get("value_span_floor"),
            "history_cutoff_policy": batch_payload.get("history_cutoff_policy"),
            "candidate_source_component_id": (
                f"{source_component.component_id}@{source_component.version}"
            ),
            "quality_component_id": (
                f"{quality_component.component_id}@{quality_component.version}"
            ),
            "pool_policy_component_id": (
                f"{pool_component.component_id}@{pool_component.version}"
            ),
            "allocation_component_id": (
                f"{allocation_component.component_id}@{allocation_component.version}"
            ),
            "runtime_update_component_id": (
                f"{runtime_component.component_id}@{runtime_component.version}"
            ),
            "write_completion_status": "complete",
            "pending_state": "drained_clean",
            "selection_batch_count": 1,
            "selection_call_indices_seen": [batch.call_index],
            "family": run_metadata.get("family"),
            "task_profile": run_metadata.get("profile"),
            "task_id": provenance.task_id,
            "model": run_metadata.get("model"),
            "baseline_semantics": run_metadata.get("baseline_semantics"),
            "raw_score_provenance": run_metadata.get("raw_score_source"),
            "raw_score_direction": run_metadata.get("optimize_direction"),
            "failure_raw_score_semantics": failure_raw_score_semantics,
            "row_counts": {
                "candidates": len(candidates),
                "parent_selections": len(selectors),
                "child_attempts": len(children),
                "sampler_events": len(events),
                "allocation_steps": len(allocation_steps),
            },
            "typed_batch_attestations": _typed_extensions_json(batch.attestations),
            "attempt_extensions": _typed_extensions_json(attempt.extensions),
            "run_provenance": _run_provenance_json(provenance),
        }
    if coverage:
        manifest.update({
            "parent_selector": "lc_puct", "allocation_trace_scope": "full_pool_per_slot",
            "lineage_weighting": allocation_component.configuration.get("lineage_weighting", "inverse_depth"),
            "effective_lambda": batch_payload["effective_lambda"],
            "lambda_policy_attestation": batch_payload["lambda_policy"],
            "lambda_total_rollouts": batch_payload["lambda_total_rollouts"],
            "lambda_progress": batch_payload["lambda_progress"],
            "problem_root_id": batch_payload["problem_root_id"],
            "allocation_topology_policy": batch_payload["topology_policy"],
            "quality_transform": batch_payload["quality_transform"],
        })
    manifest = _json_ready_evidence_value(manifest, field="v2.manifest")
    if not isinstance(manifest, dict):
        raise EvidenceAdapterError("v2 canonical manifest projection is not an object")
    manifest = _fixed_schema_row(
        manifest,
        fields=(
            PUCT_CANONICAL_MANIFEST_FIELDS | (frozenset({
                "parent_selector", "effective_lambda", "lambda_policy_attestation", "lambda_total_rollouts",
                "lambda_progress", "problem_root_id", "allocation_topology_policy", "lineage_weighting", "quality_transform",
            }) if coverage else frozenset())
            if is_puct
            else CANONICAL_MANIFEST_FIELDS
        ),
        field="v2.manifest",
    )
    candidates = [
        _fixed_schema_row(
            row,
            fields=CANONICAL_CANDIDATE_FIELDS,
            field="v2.candidate_snapshot",
        )
        for row in _json_ready_rows(candidates, field="v2.candidates")
    ]
    selectors = [
        _fixed_schema_row(
            row,
            fields=CANONICAL_PARENT_SELECTION_FIELDS,
            field="v2.parent_selection",
        )
        for row in _json_ready_rows(selectors, field="v2.parent_selections")
    ]
    allocation_steps = [
        _fixed_schema_row(
            row,
            fields=CANONICAL_ALLOCATION_STEP_FIELDS,
            field="v2.allocation_step",
        )
        for row in _json_ready_rows(allocation_steps, field="v2.allocation_steps")
    ]
    children = [
        _fixed_schema_row(
            row,
            fields=CANONICAL_CHILD_ATTEMPT_FIELDS,
            field="v2.child_attempt",
        )
        for row in _json_ready_rows(children, field="v2.child_attempts")
    ]
    events = [
        _fixed_schema_row(
            row,
            fields=CANONICAL_RUNTIME_EVENT_FIELDS,
            field="v2.runtime_event",
        )
        for row in _json_ready_rows(events, field="v2.runtime_events")
    ]
    generation_edges = [
        _fixed_schema_row(
            row,
            fields=CANONICAL_GENERATION_EDGE_FIELDS,
            field="v2.generation_edge",
        )
        for row in _json_ready_rows(
            generation_edges, field="v2.generation_edges"
        )
    ]
    identity = AttemptIdentity(
        provenance.run_id,
        attempt.rollout_id,
        attempt.attempt_id,
        batch.selection_batch_id,
    )

    def build_runtime_ledgers() -> CanonicalRuntimeLedgers:
        attempt_fact_rows = (
            _fixed_schema_row(
                {
                    "run_id": provenance.run_id,
                    "rollout_id": attempt.rollout_id,
                    "attempt_uuid": attempt.attempt_id,
                    "attempt_index": attempt.attempt_index,
                    "invocation_id": attempt.invocation_id,
                    "source_fact_scope": "full_attempt_ledger",
                    "typed_extensions": _typed_extensions_json(attempt.extensions),
                },
                fields=CANONICAL_ATTEMPT_FACT_FIELDS,
                field="v2.attempt_fact",
            ),
        )


        state_fact_rows = tuple(
            canonical_state_fact_row(state) for state in state_rows
        )
        validate_attempt_runtime_ledger_identities(
            identity=identity,
            parent_selections=selectors,
            child_attempts=children,
            sampler_events=events,
            generation_edges=generation_edges,
        )
        return CanonicalRuntimeLedgers(
            identity=identity,
            parent_selections=tuple(selectors),
            child_attempts=tuple(children),
            sampler_events=tuple(events),
            generation_edges=tuple(generation_edges),
            attempt_facts=attempt_fact_rows,
            state_facts=state_fact_rows,
            sampler_event_scope="full_attempt_ledger",
            archive_memberships=_archive_membership_rows(membership_rows),
        )

    if is_puct:
        puct_contract = PuctSourceContract(
            adapter_id="execution_evidence_v2_canonical_puct",
            raw_schema_version="execution_evidence_v2",
            selector_family="canonical_puct",
            selector_schema_version=_nonempty(
                manifest.get("source_selector_schema_version"),
                field="v2.PUCT.selector_schema_version",
            ),
            allocation_type=_nonempty(
                manifest.get("allocation_type"), field="v2.PUCT.allocation_type"
            ),
            lineage_policy=_nonempty(
                manifest.get("lineage_policy"), field="v2.PUCT.lineage_policy"
            ),
            allocation_trace_scope=_nonempty(
                manifest.get("allocation_trace_scope"),
                field="v2.PUCT.allocation_trace_scope",
            ),
            requested_parent_count=_integer(
                manifest.get("requested_parent_count"),
                field="v2.PUCT.requested_parent_count",
                minimum=1,
            ),
            sampling_count=_integer(
                manifest.get("sampling_count"),
                field="v2.PUCT.sampling_count",
                minimum=1,
            ),
            candidate_pool_policy=_nonempty(
                manifest.get("candidate_pool_policy"),
                field="v2.PUCT.candidate_pool_policy",
            ),
            puct_c=_finite(manifest.get("puct_c"), field="v2.PUCT.puct_c"),
            q_formula_id=_nonempty(
                manifest.get("q_formula_id"), field="v2.PUCT.q_formula_id"
            ),
            prior_formula_id=_nonempty(
                manifest.get("prior_formula_id"), field="v2.PUCT.prior_formula_id"
            ),
            scale_formula_id=_nonempty(
                manifest.get("scale_formula_id"), field="v2.PUCT.scale_formula_id"
            ),
            score_formula_id=_nonempty(
                manifest.get("score_formula_id"), field="v2.PUCT.score_formula_id"
            ),
            sort_formula_id=_nonempty(
                manifest.get("sort_formula_id"), field="v2.PUCT.sort_formula_id"
            ),
            value_span_floor=_finite(
                manifest.get("value_span_floor"), field="v2.PUCT.value_span_floor"
            ),
            candidate_source_component_id=_nonempty(
                manifest.get("candidate_source_component_id"),
                field="v2.PUCT.candidate_source_component_id",
            ),
            quality_component_id=_nonempty(
                manifest.get("quality_component_id"),
                field="v2.PUCT.quality_component_id",
            ),
            pool_policy_component_id=_nonempty(
                manifest.get("pool_policy_component_id"),
                field="v2.PUCT.pool_policy_component_id",
            ),
            allocation_component_id=_nonempty(
                manifest.get("allocation_component_id"),
                field="v2.PUCT.allocation_component_id",
            ),
            runtime_update_component_id=_nonempty(
                manifest.get("runtime_update_component_id"),
                field="v2.PUCT.runtime_update_component_id",
            ),
        )
        puct_batch = PuctSelectionBatchAttestation(
            selection_batch_id=batch.selection_batch_id,
            call_index=batch.call_index,
            requested_parent_count=batch.requested_parent_count,
            actual_selected_parent_count=_integer(
                batch_payload.get("actual_selected_parent_count"),
                field="v2.PUCT.actual_selected_parent_count",
                minimum=0,
            ),
            sampling_count=batch.sampling_count,
            candidate_source_count=_integer(
                batch_payload.get("candidate_source_count"),
                field="v2.PUCT.candidate_source_count",
                minimum=1,
            ),
            candidate_pool_count=_integer(
                batch_payload.get("candidate_pool_count"),
                field="v2.PUCT.candidate_pool_count",
                minimum=1,
            ),
            selection_shortfall_reason=_optional_text(
                batch_payload.get("selection_shortfall_reason"),
                field="v2.PUCT.selection_shortfall_reason",
            ),
            puct_total_count=_integer(
                batch_payload.get("puct_T"), field="v2.PUCT.puct_T", minimum=0
            ),
            puct_scale_scope=_nonempty(
                batch_payload.get("puct_scale_scope"),
                field="v2.PUCT.puct_scale_scope",
            ),
            puct_scale_value=_finite(
                batch_payload.get("puct_scale_value"),
                field="v2.PUCT.puct_scale_value",
            ),
            typed_extensions=tuple(_typed_extensions_json(batch.attestations)),
        )
        puct_candidates: list[PuctCandidateAttestation] = []
        for row in candidates:
            snapshot_id = _nonempty(
                row.get("candidate_snapshot_id"),
                field="v2.PUCT.candidate_snapshot_id",
            )
            raw_candidate = candidate_by_snapshot[snapshot_id]
            payload = _v2_exact_configuration(
                _required_typed_extension(
                    raw_candidate.attestations, "canonical_puct.candidate"
                ),
                expected_fields=_V2_PUCT_CANDIDATE_FIELDS | ({"puct_score"} if coverage else set()),
                field=f"v2.PUCT.candidate[{snapshot_id}]",
            )
            state_id = _nonempty(
                row.get("candidate_state_id"), field="v2.PUCT.candidate_state_id"
            )
            puct_candidates.append(
                PuctCandidateAttestation(
                    candidate_snapshot_id=snapshot_id,
                    state_id=state_id,
                    program_id=_optional_text(
                        row.get("candidate_program_id"),
                        field=f"v2.PUCT.{state_id}.program_id",
                    ),
                    archive_index=_integer(
                        row.get("archive_index"),
                        field=f"v2.PUCT.{state_id}.archive_index",
                    ),
                    state_value=_finite(
                        row.get("rank_state_value"),
                        field=f"v2.PUCT.{state_id}.state_value",
                    ),
                    historical_depth=_integer(
                        row.get("historical_depth"),
                        field=f"v2.PUCT.{state_id}.historical_depth",
                    ),
                    retained_depth=_integer(
                        row.get("retained_depth"),
                        field=f"v2.PUCT.{state_id}.retained_depth",
                    ),
                    historical_lineage_path=_string_path(
                        row.get("historical_lineage_path"),
                        field=f"v2.PUCT.{state_id}.historical_lineage_path",
                    ),
                    retained_lineage_path=_string_path(
                        row.get("retained_lineage_path"),
                        field=f"v2.PUCT.{state_id}.retained_lineage_path",
                    ),
                    historical_path_source=_nonempty(
                        row.get("historical_path_source"),
                        field=f"v2.PUCT.{state_id}.historical_path_source",
                    ),
                    retained_path_source=_nonempty(
                        row.get("retained_path_source"),
                        field=f"v2.PUCT.{state_id}.retained_path_source",
                    ),
                    lineage_truncated_by_retention=bool(
                        row.get("lineage_truncated_by_retention")
                    ),
                    historical_parent_state_id=_optional_text(
                        row.get("parent_state_id"),
                        field=f"v2.PUCT.{state_id}.historical_parent_state_id",
                    ),
                    retained_parent_state_id=_optional_text(
                        row.get("retained_parent_state_id"),
                        field=f"v2.PUCT.{state_id}.retained_parent_state_id",
                    ),
                    is_initial_state=bool(row.get("is_initial_state")),
                    state_role=_nonempty(
                        row.get("state_role"),
                        field=f"v2.PUCT.{state_id}.state_role",
                    ),
                    origin_child_attempt_id=_optional_text(
                        row.get("origin_child_attempt_id"),
                        field=f"v2.PUCT.{state_id}.origin_child_attempt_id",
                    ),
                    origin_child_attempt_scope=_nonempty(
                        row.get("origin_child_attempt_scope"),
                        field=f"v2.PUCT.{state_id}.origin_child_attempt_scope",
                    ),
                    insertion_ordinal=_integer(
                        row.get("insertion_ordinal"),
                        field=f"v2.PUCT.{state_id}.insertion_ordinal",
                    ),
                    selection_score=_finite(
                        row.get("puct_score"),
                        field=f"v2.PUCT.{state_id}.selection_score",
                    ),
                    puct_q=_finite(
                        payload.get("puct_q"),
                        field=f"v2.PUCT.{state_id}.puct_q",
                    ),
                    q_source=_nonempty(
                        payload.get("q_source"),
                        field=f"v2.PUCT.{state_id}.q_source",
                    ),
                    rank_prior=_finite(
                        row.get("parent_prior"),
                        field=f"v2.PUCT.{state_id}.rank_prior",
                    ),
                    puct_bonus=_finite(
                        payload.get("puct_bonus"),
                        field=f"v2.PUCT.{state_id}.puct_bonus",
                    ),
                    visit_count=_integer(
                        payload.get("puct_visit_count"),
                        field=f"v2.PUCT.{state_id}.visit_count",
                        minimum=0,
                    ),
                    puct_m=_finite(
                        payload.get("puct_m"),
                        field=f"v2.PUCT.{state_id}.puct_m",
                        nullable=payload.get("puct_m") is None,
                    ),
                    source_rank=_integer(
                        row.get("source_rank"),
                        field=f"v2.PUCT.{state_id}.source_rank",
                        minimum=1,
                    ),
                    tie_group_size=_integer(
                        row.get("quality_tie_group_size"),
                        field=f"v2.PUCT.{state_id}.tie_group_size",
                        minimum=1,
                    ),
                    selected_slot=_optional_integer(
                        row.get("selected_slot"),
                        field=f"v2.PUCT.{state_id}.selected_slot",
                    ),
                    state_extensions=tuple(row.get("state_extensions") or ()),
                    typed_extensions=tuple(row.get("typed_extensions") or ()),
                )
            )
        puct_selections = tuple(
            ParentSelectionAttestation(
                selector_slot=_integer(
                    row.get("selector_slot"), field="v2.PUCT.selector_slot"
                ),
                parent_selection_id=_nonempty(
                    row.get("parent_selection_id"),
                    field="v2.PUCT.parent_selection_id",
                ),
                selected_state_id=_nonempty(
                    row.get("selected_state_id"),
                    field="v2.PUCT.selected_state_id",
                ),
                selection_status=_nonempty(
                    row.get("selection_status"),
                    field="v2.PUCT.selection_status",
                ),
                selection_status_reason=_optional_text(
                    row.get("selection_status_reason"),
                    field="v2.PUCT.selection_status_reason",
                ),
                candidate_snapshot_id=_nonempty(
                    row.get("candidate_snapshot_id"),
                    field="v2.PUCT.selected_candidate_snapshot_id",
                ),
            )
            for row in selectors
        )
        puct_steps = tuple(
            PuctAllocationStepAttestation(
                allocation_step_id=_nonempty(
                    row.get("allocation_step_id"),
                    field="v2.PUCT.allocation_step_id",
                ),
                selector_slot=_integer(
                    row.get("slot"), field="v2.PUCT.allocation.slot"
                ),
                candidate_snapshot_id=_nonempty(
                    row.get("candidate_snapshot_id"),
                    field="v2.PUCT.allocation.candidate_snapshot_id",
                ),
                candidate_state_id=_nonempty(
                    row.get("candidate_state_id"),
                    field="v2.PUCT.allocation.candidate_state_id",
                ),
                allocation_score=_finite(
                    row.get("allocation_score"),
                    field="v2.PUCT.allocation.score",
                ),
                selected_at_slot=bool(row.get("selected_at_slot")),
                typed_extensions=tuple(row.get("typed_extensions") or ()),
            )
            for row in allocation_steps
        )
        puct_canonical = PuctCanonicalAttemptEvidence(
            identity=identity,
            contract=puct_contract,
            batch=puct_batch,
            candidates=tuple(puct_candidates),
            parent_selections=puct_selections,
            allocation_steps=puct_steps,
        )
        return PuctObservedAttempt(
            path=provenance.source_root,
            manifest=manifest,
            candidates=tuple(candidates),
            selectors=tuple(selectors),
            children=tuple(children),
            events=tuple(events),
            allocation_slot_trace=tuple(allocation_steps),
            canonical=puct_canonical,
            runtime=build_runtime_ledgers(),
        )

    selector_schema = _nonempty(
        manifest.get("source_selector_schema_version"),
        field="v2.source_selector_schema_version",
    )
    allocation_type = _nonempty(
        manifest.get("allocation_type"), field="v2.allocation_type"
    )
    k = _integer(manifest.get("k"), field="v2.k", minimum=1)
    r_target = _integer(manifest.get("r_target"), field="v2.r_target", minimum=1)
    pool_multiplier = (
        _integer(manifest["pool_multiplier"], field="v2.pool_multiplier", minimum=1)
        if manifest.get("pool_multiplier") is not None else None
    )
    frontier_prior = _finite(
        manifest.get("frontier_prior_c"), field="v2.frontier_prior_c"
    )
    assert frontier_prior is not None
    source_contract = SourceContract(
        adapter_id="execution_evidence_v2_canonical_dft",
        raw_schema_version="execution_evidence_v2",
        selector_schema_version=selector_schema,
        allocation_type=allocation_type,
        k=k,
        r_target=r_target,
        pool_multiplier=pool_multiplier,
        frontier_prior_c=frontier_prior,
        quality_component_id=(
            quality_component.component_id if quality_component is not None else None
        ),
        allocation_component_id=(
            allocation_component.component_id
            if allocation_component is not None
            else allocation_type
        ),
        runtime_update_component_id=(
            runtime_component.component_id if runtime_component is not None else None
        ),
        candidate_pool_policy=candidate_pool_policy,
        lineage_weighting=manifest["lineage_weighting"],
    )
    source_facts: list[CandidateSourceFact] = []
    actual_candidates: list[CandidateExecutionAttestation] = []
    for row in candidates:
        state_id = _nonempty(row.get("candidate_state_id"), field="v2.candidate_state_id")
        exact_count = _integer(
            row.get("exact_evidence_count"),
            field=f"v2.{state_id}.exact_evidence_count",
        )
        exact_tail = _finite(
            row.get("exact_tail_mean"),
            field=f"v2.{state_id}.exact_tail_mean",
            nullable=row.get("exact_tail_mean") is None,
        )
        if (exact_count > 0) != (exact_tail is not None):
            raise EvidenceAdapterError(
                f"v2 candidate {state_id!r} exact count/tail attestation mismatch"
            )
        source_facts.append(
            CandidateSourceFact(
                state_id=state_id,
                program_id=_optional_text(
                    row.get("candidate_program_id"), field=f"v2.{state_id}.program_id"
                ),
                archive_index=_integer(
                    row.get("archive_index"), field=f"v2.{state_id}.archive_index"
                ),
                rank_state_value=_finite(
                    row.get("rank_state_value"),
                    field=f"v2.{state_id}.rank_state_value",
                    nullable=row.get("rank_state_value") is None,
                ),
                historical_depth=_integer(
                    row.get("historical_depth"), field=f"v2.{state_id}.historical_depth"
                ),
                retained_depth=_integer(
                    row.get("retained_depth"), field=f"v2.{state_id}.retained_depth"
                ),
                historical_lineage_path=_string_path(
                    row.get("historical_lineage_path"),
                    field=f"v2.{state_id}.historical_lineage_path",
                ),
                retained_lineage_path=_string_path(
                    row.get("retained_lineage_path"),
                    field=f"v2.{state_id}.retained_lineage_path",
                ),
                lineage_path_source=_optional_text(
                    row.get("lineage_path_source"),
                    field=f"v2.{state_id}.lineage_path_source",
                ),
                lineage_truncated_by_retention=bool(
                    row.get("lineage_truncated_by_retention")
                ),
                parent_state_id=_optional_text(
                    row.get("parent_state_id"), field=f"v2.{state_id}.parent_state_id"
                ),
                is_initial_state=bool(row.get("is_initial_state")),
                exact_evidence_count=exact_count,
                exact_tail_mean=exact_tail,
                historical_path_source=_optional_text(
                    row.get("historical_path_source"),
                    field=f"v2.{state_id}.historical_path_source",
                ),
                retained_path_source=_optional_text(
                    row.get("retained_path_source"),
                    field=f"v2.{state_id}.retained_path_source",
                ),
                state_role=_optional_text(
                    row.get("state_role"), field=f"v2.{state_id}.state_role"
                ),
                retained_parent_state_id=_optional_text(
                    row.get("retained_parent_state_id"),
                    field=f"v2.{state_id}.retained_parent_state_id",
                ),
                origin_child_attempt_id=_optional_text(
                    row.get("origin_child_attempt_id"),
                    field=f"v2.{state_id}.origin_child_attempt_id",
                ),
                origin_child_attempt_scope=_optional_text(
                    row.get("origin_child_attempt_scope"),
                    field=f"v2.{state_id}.origin_child_attempt_scope",
                ),
                insertion_ordinal=_optional_integer(
                    row.get("insertion_ordinal"),
                    field=f"v2.{state_id}.insertion_ordinal",
                ),
                state_extensions=tuple(row.get("state_extensions") or ()),
            )
        )
        phi_rows = row.get("allocation_phi")
        if not isinstance(phi_rows, list):
            raise EvidenceAdapterError(f"v2.{state_id}.allocation_phi must be a list")
        actual_candidates.append(
            CandidateExecutionAttestation(
                state_id=state_id,
                q=_finite(row.get("quality_score"), field=f"v2.{state_id}.quality_score"),
                parent_prior=_finite(
                    row.get("parent_prior"),
                    field=f"v2.{state_id}.parent_prior",
                    nullable=row.get("parent_prior") is None,
                ),
                parent_prior_source=_optional_text(
                    row.get("parent_prior_source"),
                    field=f"v2.{state_id}.parent_prior_source",
                ),
                parent_prior_fallback_used=row.get("parent_prior_fallback_used"),
                quality_branch=_optional_text(
                    row.get("quality_branch"), field=f"v2.{state_id}.quality_branch"
                ),
                frontier_prior_reason=_optional_text(
                    row.get("frontier_prior_reason"),
                    field=f"v2.{state_id}.frontier_prior_reason",
                ),
                source_rank=_optional_integer(
                    row.get("source_rank"), field=f"v2.{state_id}.source_rank", minimum=1
                ),
                pool_rank=_optional_integer(
                    row.get("pool_rank"), field=f"v2.{state_id}.pool_rank", minimum=1
                ),
                q_tie_group_size=_optional_integer(
                    row.get("quality_tie_group_size"),
                    field=f"v2.{state_id}.quality_tie_group_size",
                    minimum=1,
                ),
                in_candidate_pool=row.get("in_candidate_pool"),
                selected_slot=_optional_integer(
                    row.get("selected_slot"), field=f"v2.{state_id}.selected_slot"
                ),
                allocation_feature_path=_string_path(
                    row.get("allocation_feature_path"),
                    field=f"v2.{state_id}.allocation_feature_path",
                ),
                allocation_phi=_phi(phi_rows, field=f"v2.{state_id}.allocation_phi"),
                candidate_snapshot_id=_nonempty(
                    row.get("candidate_snapshot_id"),
                    field=f"v2.{state_id}.candidate_snapshot_id",
                ),
            )
        )
    actual_selections = tuple(
        ParentSelectionAttestation(
            selector_slot=_integer(row.get("selector_slot"), field="v2.selector_slot"),
            parent_selection_id=_nonempty(
                row.get("parent_selection_id"), field="v2.parent_selection_id"
            ),
            selected_state_id=_nonempty(
                row.get("selected_state_id"), field="v2.selected_state_id"
            ),
            selection_status=_nonempty(
                row.get("selection_status"), field="v2.selection_status"
            ),
            selection_status_reason=_optional_text(
                row.get("selection_status_reason"), field="v2.selection_status_reason"
            ),
            candidate_snapshot_id=_nonempty(
                row.get("candidate_snapshot_id"), field="v2.candidate_snapshot_id"
            ),
        )
        for row in selectors
    )
    actual_steps: list[AllocationStepAttestation] = []
    for row in allocation_steps:
        marginal = _finite(row.get("marginal_gain"), field="v2.marginal_gain")
        score = _finite(row.get("allocation_score"), field="v2.allocation_score")
        assert marginal is not None and score is not None
        actual_steps.append(
            AllocationStepAttestation(
                selector_slot=_integer(row.get("slot"), field="v2.allocation.slot"),
                candidate_state_id=_nonempty(
                    row.get("candidate_state_id"), field="v2.allocation.candidate_state_id"
                ),
                allocation_type=allocation_type,
                marginal=marginal,
                allocation_score=score,
                slot_rank=_integer(
                    row.get("slot_rank"), field="v2.allocation.slot_rank", minimum=1
                ),
                selected_at_slot=bool(row.get("selected_at_slot")),
                residual_before=_residuals(
                    row.get("residual_before"), field="v2.residual_before"
                ),
                residual_after=_residuals(
                    row.get("residual_after"), field="v2.residual_after"
                ),
                covered_best_before=_covered_best(
                    row.get("covered_best_before", []),
                    field="v2.covered_best_before",
                ),
                covered_best_after=_covered_best(
                    row.get("covered_best_after", []),
                    field="v2.covered_best_after",
                ),
                effective_lambda=_finite(
                    row.get("effective_lambda"),
                    field="v2.effective_lambda",
                    nullable=row.get("effective_lambda") is None,
                ),
                allocation_step_id=_nonempty(
                    row.get("allocation_step_id"), field="v2.allocation_step_id"
                ),
                candidate_snapshot_id=_nonempty(
                    row.get("candidate_snapshot_id"),
                    field="v2.allocation.candidate_snapshot_id",
                ),
            )
        )
    canonical_attempt = CanonicalAttemptEvidence(
        source=CanonicalSourceFacts(
            identity=identity,
            contract=source_contract,
            candidates=tuple(source_facts),
        ),
        actual=ActualExecutionAttestation(
            identity=identity,
            candidates=tuple(actual_candidates),
            parent_selections=actual_selections,
            allocation_steps=tuple(actual_steps),
        ),
    )
    attempt_fact_rows = (
        _fixed_schema_row(
            {
                "run_id": provenance.run_id,
                "rollout_id": attempt.rollout_id,
                "attempt_uuid": attempt.attempt_id,
                "attempt_index": attempt.attempt_index,
                "invocation_id": attempt.invocation_id,
                "source_fact_scope": "full_attempt_ledger",
                "typed_extensions": _typed_extensions_json(attempt.extensions),
            },
            fields=CANONICAL_ATTEMPT_FACT_FIELDS,
            field="v2.attempt_fact",
        ),
    )
    state_fact_rows = tuple(canonical_state_fact_row(state) for state in state_rows)
    validate_attempt_runtime_ledger_identities(
        identity=identity,
        parent_selections=selectors,
        child_attempts=children,
        sampler_events=events,
        generation_edges=generation_edges,
    )
    runtime = CanonicalRuntimeLedgers(
        identity=identity,
        parent_selections=tuple(selectors),
        child_attempts=tuple(children),
        sampler_events=tuple(events),
        generation_edges=tuple(generation_edges),
        attempt_facts=attempt_fact_rows,
        state_facts=state_fact_rows,
        sampler_event_scope="full_attempt_ledger",
        archive_memberships=_archive_membership_rows(membership_rows),
    )
    return CanonicalObservedAttempt(
        path=provenance.source_root,
        manifest=manifest,
        candidates=tuple(candidates),
        selectors=tuple(selectors),
        children=tuple(children),
        events=tuple(events),
        allocation_slot_trace=tuple(allocation_steps),
        canonical=canonical_attempt,
        runtime=runtime,
        source_kind="execution_evidence_v2",
    )


def run_lambda_policy(
    policy: dict[str, Any], *, segment_rollouts: int, total_rollouts: int
) -> dict[str, Any]:
    """Give the original implicit schedule the same identity as its continuation."""
    if segment_rollouts < total_rollouts and "period" not in policy:
        return {**policy, "period": segment_rollouts}
    return policy


def load_observed_attempt(
    path: Path,
    *,
    run_label: str = "observed",
) -> CanonicalObservedAttempt | PuctObservedAttempt:
    """Load and validate one observed V2 attempt."""

    try:
        adapter = ExecutionEvidenceV2Adapter.from_path(path.expanduser())
    except Exception as exc:
        raise EvidenceAdapterError(f"cannot load v2 observed attempt {path}: {exc}") from exc
    return adapt_execution_evidence_v2_attempt(adapter, run_label=run_label)


def resolve_observed_root(path: Path) -> Path:
    """Resolve a run directory, V2 evidence root or single V2 attempt."""

    expanded = path.expanduser()
    if (expanded / "records" / "execution_evidence_v2").is_dir():
        return expanded / "records" / "execution_evidence_v2"
    if expanded.name == "execution_evidence_v2" and expanded.is_dir():
        return expanded
    try:
        manifest = read_json(expanded / "manifest.json")
    except (OSError, ValueError):
        manifest = {}
    if manifest.get("schema_version") == "execution_evidence_v2":
        return expanded
    raise EvidenceAdapterError(f"expected an execution_evidence_v2 root or attempt at {expanded}")


def find_observed_attempt_dirs(
    path: Path,
    *,
    total_rollouts: int | None = None,
) -> list[Path]:
    """Resolve complete V2 registry choices or unique per-rollout attempts."""

    root = resolve_observed_root(path).expanduser()
    try:
        direct_manifest = read_json(root / "manifest.json")
    except (OSError, ValueError):
        direct_manifest = {}
    if direct_manifest.get("schema_version") == "execution_evidence_v2":
        candidates = [root.resolve(strict=True)]
    else:
        registry_path = root / "run_registry.json"
        if registry_path.exists() or registry_path.is_symlink():
            from openevolve_adapted.openevolve.evolving_gym.execution_evidence_registry import (
                verify_execution_evidence_run,
            )

            try:
                registry = verify_execution_evidence_run(root, require_complete=True)
            except Exception as exc:
                raise EvidenceAdapterError(
                    f"invalid v2 execution-evidence run registry {root}: {exc}"
                ) from exc
            if (
                total_rollouts is not None
                and registry.total_rollouts != total_rollouts
            ):
                raise EvidenceAdapterError(
                    "v2 rollout grid mismatch: "
                    f"expected 0..{total_rollouts - 1}, "
                    f"registry declares 0..{registry.total_rollouts - 1}"
                )
            return [
                (registry.root / attempt.leaf_path).resolve(strict=True)
                for attempt in registry.chosen_attempts
            ]
        candidates = []
        try:
            children = list(root.iterdir())
        except OSError as exc:
            raise EvidenceAdapterError(f"cannot scan v2 evidence root {root}: {exc}") from exc
        for child in children:
            if child.is_symlink() or not child.is_dir():
                continue
            try:
                manifest = read_json(child / "manifest.json")
            except (OSError, ValueError):
                continue
            if manifest.get("schema_version") == "execution_evidence_v2":
                candidates.append(child.resolve(strict=True))

    by_rollout: dict[int, Path] = {}
    run_ids: set[str] = set()
    horizons: set[int] = set()
    for candidate in candidates:
        try:
            header = read_observed_attempt_header(candidate)
        except Exception as exc:
            raise EvidenceAdapterError(f"invalid v2 evidence artifact {candidate}: {exc}") from exc
        horizons.add(header.total_rollouts)
        rollout_id = header.rollout_id
        if rollout_id in by_rollout:
            raise EvidenceAdapterError(
                f"multiple v2 attempts exist for rollout {rollout_id}; no latest pointer exists"
            )
        by_rollout[rollout_id] = candidate
        run_ids.add(header.run_id)
    if len(run_ids) != 1:
        raise EvidenceAdapterError("v2 evidence root does not contain one logical run")
    # A partial grid can be inspected, but only a registry can bind multiple horizons.
    if len(horizons) != 1:
        raise EvidenceAdapterError("unregistered v2 attempts declare different rollout horizons")
    rollout_ids = sorted(by_rollout)
    if total_rollouts is not None and rollout_ids != list(range(total_rollouts)):
        raise EvidenceAdapterError(
            f"v2 rollout grid mismatch: expected 0..{total_rollouts - 1}, got {rollout_ids!r}"
        )
    return [by_rollout[rollout_id] for rollout_id in rollout_ids]


def read_evidence_json(path: Path) -> dict[str, Any]:
    """Read one evidence metadata object with duplicate-key protection."""

    return read_json(path)


def read_observed_attempt_identity(path: Path) -> AttemptIdentity:
    """Read one V2 attempt's run, rollout, attempt and selection-batch identities."""

    try:
        adapter = ExecutionEvidenceV2Adapter.from_path(path.expanduser())
        attempts = tuple(adapter.iter_attempt_facts())
        batches = tuple(adapter.iter_selection_batch_facts())
    except Exception as exc:
        raise EvidenceAdapterError(f"cannot read v2 observed identity at {path}: {exc}") from exc
    if len(attempts) != 1 or len(batches) != 1:
        raise EvidenceAdapterError("v2 attempt identity is not one attempt/one batch")
    return AttemptIdentity(
        adapter.run_provenance.run_id,
        attempts[0].rollout_id,
        attempts[0].attempt_id,
        batches[0].selection_batch_id,
    )


def read_observed_attempt_header(path: Path) -> ObservedAttemptHeader:
    """Read run/rollout/attempt identity without decoding analysis ledgers."""

    try:
        adapter = ExecutionEvidenceV2Adapter.from_path(
            path.expanduser(),
            require_complete=True,
            verify_integrity=False,
            validate_semantics=False,
        )
        attempts = tuple(adapter.iter_attempt_facts())
    except Exception as exc:
        raise EvidenceAdapterError(
            f"cannot read v2 observed header at {path}: {exc}"
        ) from exc
    if len(attempts) != 1:
        raise EvidenceAdapterError(f"v2 artifact {path} must contain one attempt")
    attempt = attempts[0]
    return ObservedAttemptHeader(
        run_id=adapter.run_provenance.run_id,
        total_rollouts=adapter.run_provenance.total_rollouts,
        rollout_id=attempt.rollout_id,
        attempt_uuid=attempt.attempt_id,
    )


_RUN_IMMUTABLE_STATE_FIELDS = (
    "state_role",
    "historical_parent_state_id",
    "historical_depth",
    "historical_path_source",
    "origin_child_attempt_id",
    "insertion_ordinal",
    "state_contract_version",
    "typed_extensions",
)


def validate_run_state_evidence(
    *,
    state_facts: Iterable[Mapping[str, Any]],
    child_attempts: Iterable[Mapping[str, Any]],
) -> None:
    """Validate immutable state identity and origin FKs across one or more runs.

    Archive membership and retained-lineage fields are intentionally excluded
    from the immutable projection because they describe an attempt-local
    snapshot.  ``origin_child_attempt_scope`` is likewise contextual: the same
    generated state is ``local_attempt`` in its creation attempt and
    ``prior_attempt`` in later snapshots.  Its origin child identity must stay
    fixed, resolve within the same run, generate that state, and agree with the
    declared attempt/rollout scope.

    Legacy candidate-snapshot rows may lack both origin fields.  A full state
    ledger must always publish an explicit supported scope.
    """

    child_by_run_id: dict[tuple[str, str], Mapping[str, Any]] = {}
    for row in child_attempts:
        run_id = _nonempty(row.get("run_id"), field="child_attempt.run_id")
        child_id = _nonempty(
            row.get("child_attempt_id"), field="child_attempt.child_attempt_id"
        )
        rollout_id = _integer(
            row.get("rollout_id"), field="child_attempt.rollout_id"
        )
        attempt_uuid = _nonempty(
            row.get("attempt_uuid"), field="child_attempt.attempt_uuid"
        )
        key = (run_id, child_id)
        if key in child_by_run_id:
            raise EvidenceAdapterError(
                f"run {run_id}: duplicate child_attempt_id across rollouts"
            )
        # Force identity validation before retaining the source mapping.
        _ = rollout_id, attempt_uuid
        child_by_run_id[key] = row

    immutable_by_run_state: dict[
        tuple[str, str], tuple[tuple[str, Any], ...]
    ] = {}
    seen_attempt_states: set[tuple[str, int, str, str]] = set()
    for row in state_facts:
        run_id = _nonempty(row.get("run_id"), field="state_fact.run_id")
        rollout_id = _integer(
            row.get("rollout_id"), field="state_fact.rollout_id"
        )
        attempt_uuid = _nonempty(
            row.get("attempt_uuid"), field="state_fact.attempt_uuid"
        )
        state_id = _nonempty(row.get("state_id"), field="state_fact.state_id")
        attempt_key = (run_id, rollout_id, attempt_uuid, state_id)
        if attempt_key in seen_attempt_states:
            raise EvidenceAdapterError(
                f"run {run_id}: duplicate state_id within one attempt"
            )
        seen_attempt_states.add(attempt_key)

        immutable = tuple((field, row.get(field)) for field in _RUN_IMMUTABLE_STATE_FIELDS)
        state_key = (run_id, state_id)
        previous = immutable_by_run_state.get(state_key)
        if previous is None:
            immutable_by_run_state[state_key] = immutable
        elif previous != immutable:
            previous_by_field = dict(previous)
            changed = [
                field
                for field, value in immutable
                if previous_by_field[field] != value
            ]
            raise EvidenceAdapterError(
                f"run {run_id}: state {state_id!r} changes immutable fields "
                f"across attempts: {changed!r}"
            )

        scope = row.get("origin_child_attempt_scope")
        origin_id = row.get("origin_child_attempt_id")
        source_scope = row.get("source_fact_scope")
        if scope is None:
            if origin_id is not None:
                raise EvidenceAdapterError(
                    f"run {run_id}: state {state_id!r} has an origin ID without a scope"
                )
            if source_scope == "full_attempt_ledger":
                raise EvidenceAdapterError(
                    f"run {run_id}: full-ledger state {state_id!r} lacks an origin scope"
                )
            continue
        if scope not in {"local_attempt", "prior_attempt", "unavailable"}:
            raise EvidenceAdapterError(
                f"run {run_id}: state {state_id!r} has an invalid origin scope"
            )
        if scope == "unavailable":
            if origin_id is not None:
                raise EvidenceAdapterError(
                    f"run {run_id}: unavailable state origin has an ID"
                )
            continue
        origin_id = _nonempty(
            origin_id, field=f"state_fact[{state_id}].origin_child_attempt_id"
        )
        child = child_by_run_id.get((run_id, origin_id))
        if child is None:
            raise EvidenceAdapterError(
                f"run {run_id}: state {state_id!r} origin child FK does not resolve"
            )
        if child.get("child_state_id") != state_id:
            raise EvidenceAdapterError(
                f"run {run_id}: state {state_id!r} origin child generated-state FK disagrees"
            )
        child_rollout = _integer(
            child.get("rollout_id"), field="origin_child.rollout_id"
        )
        child_attempt = _nonempty(
            child.get("attempt_uuid"), field="origin_child.attempt_uuid"
        )
        if scope == "local_attempt" and (
            child_rollout != rollout_id or child_attempt != attempt_uuid
        ):
            raise EvidenceAdapterError(
                f"run {run_id}: state {state_id!r} local origin child is not local"
            )
        if scope == "prior_attempt" and child_rollout >= rollout_id:
            raise EvidenceAdapterError(
                f"run {run_id}: state {state_id!r} prior origin child is not prior"
            )


def _event_reference_map(
    event: Mapping[str, Any], *, run_id: str, field: str
) -> dict[str, str]:
    value = event.get(field)
    if not isinstance(value, list):
        raise EvidenceAdapterError(f"run {run_id}: event {field} must be a list")
    result: dict[str, str] = {}
    for reference in value:
        if not isinstance(reference, Mapping):
            raise EvidenceAdapterError(
                f"run {run_id}: event {field} contains a non-object"
            )
        kind = _nonempty(
            reference.get("record_kind"), field=f"event.{field}.record_kind"
        )
        record_id = _nonempty(
            reference.get("record_id"), field=f"event.{field}.record_id"
        )
        if kind in result:
            raise EvidenceAdapterError(
                f"run {run_id}: event {field} repeats {kind!r}"
            )
        result[kind] = record_id
    return result


def validate_run_subject_foreign_keys(
    *,
    parent_selections: Sequence[Mapping[str, Any]],
    child_attempts: Sequence[Mapping[str, Any]],
    sampler_events: Sequence[Mapping[str, Any]],
) -> None:
    """Resolve subject-origin FKs against a complete canonical source run."""

    parent_by_run: dict[str, dict[str, Mapping[str, Any]]] = defaultdict(dict)
    child_by_run: dict[str, dict[str, Mapping[str, Any]]] = defaultdict(dict)
    batch_by_run: dict[str, dict[str, Mapping[str, Any]]] = defaultdict(dict)
    for row in parent_selections:
        run_id = str(row["run_id"])
        parent_id = str(row["parent_selection_id"])
        if parent_id in parent_by_run[run_id]:
            raise EvidenceAdapterError(
                f"run {run_id}: duplicate parent_selection_id across rollouts"
            )
        parent_by_run[run_id][parent_id] = row
        batch_id = str(row["selection_batch_id"])
        previous_batch = batch_by_run[run_id].get(batch_id)
        if previous_batch is not None and (
            previous_batch.get("rollout_id") != row.get("rollout_id")
            or previous_batch.get("attempt_uuid") != row.get("attempt_uuid")
        ):
            raise EvidenceAdapterError(
                f"run {run_id}: selection_batch_id spans multiple attempts"
            )
        batch_by_run[run_id][batch_id] = row
    for row in child_attempts:
        run_id = str(row["run_id"])
        child_id = str(row["child_attempt_id"])
        if child_id in child_by_run[run_id]:
            raise EvidenceAdapterError(
                f"run {run_id}: duplicate child_attempt_id across rollouts"
            )
        child_by_run[run_id][child_id] = row
    for event in sampler_events:
        run_id = str(event["run_id"])
        causal_refs = _event_reference_map(
            event, run_id=run_id, field="causal_references"
        )
        subject_refs = _event_reference_map(
            event, run_id=run_id, field="subject_references"
        )
        for kind, flattened in (
            ("selection_batch", event.get("selection_batch_id")),
            ("parent_selection", event.get("parent_selection_id")),
            ("child_attempt", event.get("child_attempt_id")),
        ):
            reference = causal_refs.get(kind)
            if reference != flattened and (reference is not None or flattened is not None):
                raise EvidenceAdapterError(
                    f"run {run_id}: event causal {kind} reference disagrees with canonical FK"
                )

        causal_batch_id = event.get("selection_batch_id")
        causal_parent_id = event.get("parent_selection_id")
        causal_child_id = event.get("child_attempt_id")
        causal_batch = (
            batch_by_run[run_id].get(str(causal_batch_id))
            if causal_batch_id is not None
            else None
        )
        causal_parent = (
            parent_by_run[run_id].get(str(causal_parent_id))
            if causal_parent_id is not None
            else None
        )
        causal_child = (
            child_by_run[run_id].get(str(causal_child_id))
            if causal_child_id is not None
            else None
        )
        if causal_batch_id is not None and causal_batch is None:
            raise EvidenceAdapterError(
                f"run {run_id}: causal event selection_batch_id FK mismatch"
            )
        if causal_parent_id is not None and causal_parent is None:
            raise EvidenceAdapterError(
                f"run {run_id}: causal event parent_selection_id FK mismatch"
            )
        if causal_child_id is not None and causal_child is None:
            raise EvidenceAdapterError(
                f"run {run_id}: causal event child_attempt_id FK mismatch"
            )
        if causal_parent is not None and causal_child is not None and (
            causal_child.get("parent_selection_id")
            != causal_parent.get("parent_selection_id")
        ):
            raise EvidenceAdapterError(
                f"run {run_id}: event causal child/parent chain disagrees"
            )
        causal_batches = {
            str(row["selection_batch_id"])
            for row in (causal_parent, causal_child)
            if row is not None
        }
        if causal_batch_id is not None and causal_batches and causal_batches != {
            str(causal_batch_id)
        }:
            raise EvidenceAdapterError(
                f"run {run_id}: event causal selection-batch chain disagrees"
            )
        for row in (causal_batch, causal_parent, causal_child):
            if row is not None and (
                row.get("rollout_id") != event.get("rollout_id")
                or row.get("attempt_uuid") != event.get("attempt_uuid")
            ):
                raise EvidenceAdapterError(
                    f"run {run_id}: event causal reference is not local to its attempt"
                )

        parent_id = event.get("subject_parent_selection_id")
        child_id = event.get("subject_child_attempt_id")
        parent = (
            parent_by_run[run_id].get(str(parent_id))
            if parent_id is not None
            else None
        )
        child = (
            child_by_run[run_id].get(str(child_id))
            if child_id is not None
            else None
        )
        if parent_id is not None and parent is None:
            raise EvidenceAdapterError(
                f"run {run_id}: subject-origin event subject_parent_selection_id FK mismatch"
            )
        if child_id is not None and child is None:
            raise EvidenceAdapterError(
                f"run {run_id}: subject-origin event subject_child_attempt_id FK mismatch"
            )
        if parent is not None and child is not None and (
            child.get("parent_selection_id") != parent.get("parent_selection_id")
        ):
            raise EvidenceAdapterError(
                f"run {run_id}: event subject child/parent origins disagree"
            )
        for family, kind, origin in (
            ("selection_batch", "selection_batch", event.get("subject_selection_batch_id")),
            ("parent_selection", "parent_selection", parent_id),
            ("child_attempt", "child_attempt", child_id),
        ):
            scope = event.get(f"subject_{family}_scope")
            if scope is None:  # Some normalized artifacts omit origin scope.
                continue
            if scope not in {"local_attempt", "prior_attempt", "unavailable"}:
                raise EvidenceAdapterError(
                    f"run {run_id}: event subject {family} scope is invalid"
                )
            if scope == "unavailable":
                if origin is not None:
                    raise EvidenceAdapterError(
                        f"run {run_id}: unavailable event subject {family} has an ID"
                    )
                continue
            if origin is None:
                raise EvidenceAdapterError(
                    f"run {run_id}: event subject {family} scope lacks an ID"
                )
            if scope == "local_attempt" and subject_refs.get(kind) != str(origin):
                raise EvidenceAdapterError(
                    f"run {run_id}: local event subject {family} reference mismatch"
                )
            origin_row = (
                batch_by_run[run_id].get(str(origin))
                if family == "selection_batch"
                else parent_by_run[run_id].get(str(origin))
                if family == "parent_selection"
                else child_by_run[run_id].get(str(origin))
            )
            if origin_row is None:
                raise EvidenceAdapterError(
                    f"run {run_id}: event subject {family} FK mismatch"
                )
            origin_rollout = int(origin_row["rollout_id"])
            event_rollout = int(event["rollout_id"])
            if scope == "local_attempt" and (
                origin_rollout != event_rollout
                or origin_row.get("attempt_uuid") != event.get("attempt_uuid")
            ):
                raise EvidenceAdapterError(
                    f"run {run_id}: local event subject {family} is not local"
                )
            if scope == "prior_attempt" and origin_rollout >= event_rollout:
                raise EvidenceAdapterError(
                    f"run {run_id}: prior event subject {family} is not prior"
                )
        subject_batch = event.get("subject_selection_batch_id")
        origin_batches = {
            str(row["selection_batch_id"])
            for row in (parent, child)
            if row is not None
        }
        if subject_batch is not None and (
            not origin_batches or origin_batches != {str(subject_batch)}
        ):
            raise EvidenceAdapterError(
                f"run {run_id}: event subject selection-batch origin mismatch"
            )
        subject_parent_state = event.get("subject_parent_state_id")
        if subject_parent_state is not None:
            expected_parent_states = {
                str(value)
                for value in (
                    parent.get("selected_state_id") if parent is not None else None,
                    child.get("parent_state_id") if child is not None else None,
                )
                if value is not None
            }
            if expected_parent_states != {str(subject_parent_state)}:
                raise EvidenceAdapterError(
                    f"run {run_id}: event subject parent-state origin mismatch"
                )
        if event.get("event_reason") == "inserted":
            if child is None:
                raise EvidenceAdapterError(
                    f"run {run_id}: inserted event lacks resolvable child origin"
                )
            if (
                event.get("subject_state_id") != child.get("child_state_id")
                or event.get("subject_parent_state_id")
                != child.get("parent_state_id")
            ):
                raise EvidenceAdapterError(
                    f"run {run_id}: inserted event child/parent identity mismatch"
                )


def candidate_snapshots(evidence: CanonicalAttemptEvidence) -> tuple[dict[str, Any], ...]:
    """Return analysis-neutral snapshot objects without exposing raw field names."""

    return tuple(
        {
            "state_id": row.state_id,
            "archive_index": row.archive_index,
            "rank_state_value": row.rank_state_value,
            "ranking_depth": row.historical_depth,
            "historical_lineage_path": row.historical_lineage_path,
        }
        for row in evidence.source.candidates
    )


def assert_online_adapter(evidence: CanonicalAttemptEvidence) -> None:
    """Validate the typed selector contract for the online DFT and Max analyses."""

    key = (
        evidence.source.contract.raw_schema_version,
        evidence.source.contract.selector_schema_version,
    )
    if key not in EXECUTION_EVIDENCE_V2_ONLINE_ADAPTERS:
        raise EvidenceAdapterError(f"unsupported online execution adapter {key!r}")


def finite_or_none(value: Any) -> float | None:
    """Compatibility helper for downstream typed-extension adapters."""

    result = finite_float(value)
    return result if result is None or math.isfinite(result) else None
