"""Versioned, method-neutral execution evidence.

This module is deliberately independent from the TT runtime and from offline
analysis.  A runtime may emit these immutable source records to an
``ExecutionEvidenceSink``; disabling or losing the sink must never change the
runtime's selection state.

The v2 storage implementation writes one deterministic gzip JSONL stream per
record kind.  Rows are encoded and discarded one at a time, so memory use is
bounded by ``max_record_bytes`` rather than by the number of rollouts.  The
manifest contains storage counts and integrity hashes only--never derived
analysis or eligibility judgements.

The record families follow the offline canonical ownership contract: run,
attempt, state, child, and event data are source facts; candidate scoring,
allocation steps, and parent selections are actual execution attestation.
Finalized artifacts publish nine fixed streams under
``tt.state_evidence_contract/v2``, including snapshot-scoped archive membership
and immutable state rows.  A present stream with
``row_count == 0`` is a legitimate empty channel; a contract-required absent
stream is always corruption.
"""

from __future__ import annotations

import dataclasses
import enum
import gzip
import hashlib
import json
import math
import os
import re
import sqlite3
import stat
import tempfile
from collections import Counter
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from types import MappingProxyType
from typing import (
    Any,
    BinaryIO,
    Dict,
    Iterator,
    Mapping,
    Optional,
    Protocol,
    Tuple,
    Type,
    TypeVar,
    Union,
    cast,
    get_args,
    get_origin,
    get_type_hints,
)


SCHEMA_VERSION = "execution_evidence_v2"
ARTIFACT_KIND = "execution_evidence"
DEFAULT_MAX_RECORD_BYTES = 8 * 1024 * 1024
DEFAULT_COMPRESSION_LEVEL = 6

_TOKEN_RE = re.compile(r"^[a-z0-9][a-z0-9_.:-]*$")
_SHA256_RE = re.compile(r"^sha256:[0-9a-f]{64}$")


class EvidenceContractError(ValueError):
    """A record or artifact violates the execution-evidence contract."""


class ComponentKind(str, enum.Enum):
    CANDIDATE_SOURCE = "candidate_source"
    QUALITY_MODEL = "quality_model"
    POOL_POLICY = "pool_policy"
    ALLOCATOR = "allocator"
    RUNTIME_UPDATE_POLICY = "runtime_update_policy"


class StateRole(str, enum.Enum):
    BOOTSTRAP = "bootstrap"
    GENERATED = "generated"
    RESTORED = "restored"


class RecordKind(str, enum.Enum):
    ATTEMPT = "attempt"
    SELECTION_BATCH = "selection_batch"
    STATE = "state"
    ARCHIVE_MEMBERSHIP = "archive_membership"
    CANDIDATE_SNAPSHOT = "candidate_snapshot"
    ALLOCATION_STEP = "allocation_step"
    PARENT_SELECTION = "parent_selection"
    CHILD_ATTEMPT = "child_attempt"
    RUNTIME_EVENT = "runtime_event"


class EvidenceStatus(str, enum.Enum):
    IN_PROGRESS = "in_progress"
    COMPLETE = "complete"
    INCOMPLETE = "incomplete"


def _require_identifier(value: str, label: str) -> None:
    if not isinstance(value, str) or not value or value != value.strip():
        raise EvidenceContractError(f"{label} must be a non-empty, trimmed string")


def _require_token(value: str, label: str) -> None:
    _require_identifier(value, label)
    if _TOKEN_RE.fullmatch(value) is None:
        raise EvidenceContractError(f"{label} is not a stable lowercase token: {value!r}")


def _require_nonnegative(value: int, label: str) -> None:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise EvidenceContractError(f"{label} must be a non-negative integer")


def _require_positive(value: int, label: str) -> None:
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise EvidenceContractError(f"{label} must be a positive integer")


def _require_optional_finite(value: Optional[float], label: str) -> None:
    if value is None:
        return
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(float(value)):
        raise EvidenceContractError(f"{label} must be finite or null")


def _freeze_json(value: Any, *, path: str = "payload") -> Any:
    """Validate JSON data and recursively freeze containers."""

    if value is None or isinstance(value, (str, bool, int)):
        return value
    if isinstance(value, float):
        if not math.isfinite(value):
            raise EvidenceContractError(f"{path} contains a non-finite number")
        return value
    if isinstance(value, Mapping):
        frozen: Dict[str, Any] = {}
        if any(not isinstance(key, str) for key in value):
            raise EvidenceContractError(f"{path} contains a non-string object key")
        for key in sorted(value):
            frozen[key] = _freeze_json(value[key], path=f"{path}.{key}")
        return MappingProxyType(frozen)
    if isinstance(value, (list, tuple)):
        return tuple(_freeze_json(item, path=f"{path}[]") for item in value)
    raise EvidenceContractError(f"{path} contains unsupported JSON value {type(value).__name__}")


def _freeze_extensions(extensions: Tuple["TypedExtension", ...], label: str) -> None:
    if not isinstance(extensions, tuple) or any(not isinstance(item, TypedExtension) for item in extensions):
        raise EvidenceContractError(f"{label} must be a tuple of TypedExtension values")
    keys = [(item.extension_type, item.schema_version) for item in extensions]
    if len(keys) != len(set(keys)):
        raise EvidenceContractError(f"{label} contains duplicate type/version pairs")


@dataclass(frozen=True)
class TypedExtension:
    """A versioned strategy- or event-specific payload.

    Method-specific fields live behind this envelope rather than expanding the
    top-level schema with family aliases such as ``lc_*`` or ``cnoc_*``.
    """

    extension_type: str
    schema_version: str
    payload: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        _require_token(self.extension_type, "extension_type")
        _require_token(self.schema_version, "extension schema_version")
        object.__setattr__(self, "payload", _freeze_json(self.payload))


@dataclass(frozen=True)
class StrategyComponent:
    kind: ComponentKind
    component_id: str
    version: str
    configuration: Mapping[str, Any] = field(default_factory=dict)
    extensions: Tuple[TypedExtension, ...] = ()

    def __post_init__(self) -> None:
        if not isinstance(self.kind, ComponentKind):
            raise EvidenceContractError("component kind is invalid")
        _require_token(self.component_id, "component_id")
        _require_token(self.version, "component version")
        object.__setattr__(self, "configuration", _freeze_json(self.configuration, path="configuration"))
        _freeze_extensions(self.extensions, "component extensions")


@dataclass(frozen=True)
class RunEvidence:
    run_id: str
    task_id: str
    total_rollouts: int
    components: Tuple[StrategyComponent, ...]
    configuration: Mapping[str, Any] = field(default_factory=dict)
    provenance: Mapping[str, Any] = field(default_factory=dict)
    started_at_unix_s: Optional[float] = None
    extensions: Tuple[TypedExtension, ...] = ()

    def __post_init__(self) -> None:
        _require_identifier(self.run_id, "run_id")
        _require_identifier(self.task_id, "task_id")
        _require_positive(self.total_rollouts, "total_rollouts")
        if not isinstance(self.components, tuple) or any(
            not isinstance(component, StrategyComponent) for component in self.components
        ):
            raise EvidenceContractError("components must be a tuple of StrategyComponent values")
        expected = set(ComponentKind)
        observed = [component.kind for component in self.components]
        if set(observed) != expected or len(observed) != len(expected):
            raise EvidenceContractError("a run must define exactly one component for every component kind")
        component_order = {kind: index for index, kind in enumerate(ComponentKind)}
        object.__setattr__(self, "components", tuple(sorted(self.components, key=lambda item: component_order[item.kind])))
        object.__setattr__(self, "configuration", _freeze_json(self.configuration, path="run.configuration"))
        object.__setattr__(self, "provenance", _freeze_json(self.provenance, path="run.provenance"))
        _require_optional_finite(self.started_at_unix_s, "started_at_unix_s")
        _freeze_extensions(self.extensions, "run extensions")


@dataclass(frozen=True)
class FeatureValue:
    feature_id: str
    value: float

    def __post_init__(self) -> None:
        _require_identifier(self.feature_id, "feature_id")
        _require_optional_finite(self.value, "feature value")


@dataclass(frozen=True)
class AttemptEvidence:
    attempt_id: str
    rollout_id: int
    attempt_index: int
    invocation_id: str
    extensions: Tuple[TypedExtension, ...] = ()

    def __post_init__(self) -> None:
        _require_identifier(self.attempt_id, "attempt_id")
        _require_nonnegative(self.rollout_id, "rollout_id")
        _require_nonnegative(self.attempt_index, "attempt_index")
        _require_identifier(self.invocation_id, "invocation_id")
        _freeze_extensions(self.extensions, "attempt extensions")


@dataclass(frozen=True)
class SelectionBatchEvidence:
    selection_batch_id: str
    attempt_id: str
    call_index: int
    requested_parent_count: int
    sampling_count: int
    attestations: Tuple[TypedExtension, ...] = ()

    def __post_init__(self) -> None:
        _require_identifier(self.selection_batch_id, "selection_batch_id")
        _require_identifier(self.attempt_id, "attempt_id")
        _require_nonnegative(self.call_index, "call_index")
        _require_positive(self.requested_parent_count, "requested_parent_count")
        _require_positive(self.sampling_count, "sampling_count")
        _freeze_extensions(self.attestations, "selection batch attestations")


@dataclass(frozen=True)
class ImmutableStateEvidence:
    """Immutable state identity and historical provenance for the v2 contract.

    Archive membership and retained-lineage geometry are deliberately absent:
    both vary from snapshot to snapshot and are recorded by
    :class:`ArchiveMembershipEvidence`.  ``insertion_ordinal`` is a run-local
    monotone ordinal, not an archive position.
    """

    state_id: str
    role: StateRole
    historical_parent_state_id: Optional[str]
    historical_depth: int
    historical_path_source: str
    origin_child_attempt_id: Optional[str]
    origin_child_attempt_scope: str
    insertion_ordinal: int
    extensions: Tuple[TypedExtension, ...] = ()

    def __post_init__(self) -> None:
        _require_identifier(self.state_id, "state_id")
        if not isinstance(self.role, StateRole):
            raise EvidenceContractError("state role is invalid")
        if self.historical_parent_state_id is not None:
            _require_identifier(
                self.historical_parent_state_id,
                "historical_parent_state_id",
            )
        _require_nonnegative(self.historical_depth, "historical_depth")
        _require_token(self.historical_path_source, "historical_path_source")
        if self.origin_child_attempt_id is not None:
            _require_identifier(
                self.origin_child_attempt_id,
                "origin_child_attempt_id",
            )
        _require_token(self.origin_child_attempt_scope, "origin_child_attempt_scope")
        if self.origin_child_attempt_scope not in {
            "local_attempt",
            "prior_attempt",
            "unavailable",
        }:
            raise EvidenceContractError("origin_child_attempt_scope is invalid")
        if self.origin_child_attempt_scope == "unavailable":
            if self.origin_child_attempt_id is not None:
                raise EvidenceContractError(
                    "unavailable origin_child_attempt_scope requires a null origin id"
                )
        elif self.origin_child_attempt_id is None:
            raise EvidenceContractError(
                "a local or prior origin_child_attempt_scope requires an origin id"
            )
        _require_nonnegative(self.insertion_ordinal, "insertion_ordinal")
        if self.role is StateRole.BOOTSTRAP:
            if self.historical_parent_state_id is not None or self.historical_depth != 0:
                raise EvidenceContractError(
                    "bootstrap states must have historical depth zero without a parent"
                )
        elif self.role is StateRole.GENERATED:
            if self.historical_parent_state_id is None or self.historical_depth == 0:
                raise EvidenceContractError(
                    "generated states require a historical parent"
                )
        _freeze_extensions(self.extensions, "state extensions")


@dataclass(frozen=True)
class ArchiveMembershipEvidence:
    """One state's membership in one explicitly identified archive snapshot."""

    archive_membership_id: str
    attempt_id: str
    snapshot_id: str
    snapshot_phase: str
    state_id: str
    present: bool
    archive_index_current: Optional[int]
    retained_parent_state_id: Optional[str]
    retained_depth: Optional[int]
    retained_path_source: Optional[str]
    retention_truncated: Optional[bool]
    extensions: Tuple[TypedExtension, ...] = ()

    def __post_init__(self) -> None:
        _require_identifier(self.archive_membership_id, "archive_membership_id")
        _require_identifier(self.attempt_id, "attempt_id")
        _require_identifier(self.snapshot_id, "snapshot_id")
        _require_token(self.snapshot_phase, "snapshot_phase")
        _require_identifier(self.state_id, "state_id")
        if not isinstance(self.present, bool):
            raise EvidenceContractError("archive membership present must be boolean")
        if self.present:
            if self.archive_index_current is None:
                raise EvidenceContractError(
                    "present archive membership requires archive_index_current"
                )
            _require_nonnegative(self.archive_index_current, "archive_index_current")
            if self.retained_depth is None:
                raise EvidenceContractError(
                    "present archive membership requires retained_depth"
                )
            _require_nonnegative(self.retained_depth, "retained_depth")
            if self.retained_path_source is None:
                raise EvidenceContractError(
                    "present archive membership requires retained_path_source"
                )
            _require_token(self.retained_path_source, "retained_path_source")
            if not isinstance(self.retention_truncated, bool):
                raise EvidenceContractError(
                    "present archive membership requires boolean retention_truncated"
                )
            if self.retained_parent_state_id is None:
                if self.retained_depth != 0:
                    raise EvidenceContractError(
                        "a retained root must have retained depth zero"
                    )
            else:
                _require_identifier(
                    self.retained_parent_state_id,
                    "retained_parent_state_id",
                )
                if self.retained_depth == 0:
                    raise EvidenceContractError(
                        "a retained child must have positive retained depth"
                    )
        elif any(
            value is not None
            for value in (
                self.archive_index_current,
                self.retained_parent_state_id,
                self.retained_depth,
                self.retained_path_source,
                self.retention_truncated,
            )
        ):
            raise EvidenceContractError(
                "absent archive membership cannot attest current archive geometry"
            )
        _freeze_extensions(self.extensions, "archive membership extensions")


@dataclass(frozen=True)
class CandidateSnapshotEvidence:
    candidate_snapshot_id: str
    selection_batch_id: str
    state_id: str
    archive_index: int
    state_value: Optional[float]
    ranking_depth: int
    quality_score: float
    quality_rank: int
    pool_rank: Optional[int]
    quality_tie_group_size: int
    prior_score: Optional[float]
    allocation_features: Tuple[FeatureValue, ...] = ()
    attestations: Tuple[TypedExtension, ...] = ()

    def __post_init__(self) -> None:
        _require_identifier(self.candidate_snapshot_id, "candidate_snapshot_id")
        _require_identifier(self.selection_batch_id, "selection_batch_id")
        _require_identifier(self.state_id, "state_id")
        _require_nonnegative(self.archive_index, "archive_index")
        _require_optional_finite(self.state_value, "state_value")
        _require_nonnegative(self.ranking_depth, "ranking_depth")
        _require_optional_finite(self.quality_score, "quality_score")
        _require_positive(self.quality_rank, "quality_rank")
        if self.pool_rank is not None:
            _require_positive(self.pool_rank, "pool_rank")
        _require_positive(self.quality_tie_group_size, "quality_tie_group_size")
        _require_optional_finite(self.prior_score, "prior_score")
        if not isinstance(self.allocation_features, tuple) or any(
            not isinstance(feature, FeatureValue) for feature in self.allocation_features
        ):
            raise EvidenceContractError("allocation_features must be a tuple of FeatureValue values")
        feature_ids = [feature.feature_id for feature in self.allocation_features]
        if len(feature_ids) != len(set(feature_ids)):
            raise EvidenceContractError("allocation_features contains duplicate feature ids")
        _freeze_extensions(self.attestations, "candidate attestations")


@dataclass(frozen=True)
class AllocationStepEvidence:
    allocation_step_id: str
    selection_batch_id: str
    slot: int
    candidate_snapshot_id: str
    marginal_gain: Optional[float]
    allocation_score: float
    slot_rank: int
    residual_before: Tuple[FeatureValue, ...] = ()
    residual_after: Tuple[FeatureValue, ...] = ()
    attestations: Tuple[TypedExtension, ...] = ()

    def __post_init__(self) -> None:
        _require_identifier(self.allocation_step_id, "allocation_step_id")
        _require_identifier(self.selection_batch_id, "selection_batch_id")
        _require_nonnegative(self.slot, "slot")
        _require_identifier(self.candidate_snapshot_id, "candidate_snapshot_id")
        _require_optional_finite(self.marginal_gain, "marginal_gain")
        _require_optional_finite(self.allocation_score, "allocation_score")
        _require_positive(self.slot_rank, "slot_rank")
        for label, values in (
            ("residual_before", self.residual_before),
            ("residual_after", self.residual_after),
        ):
            if not isinstance(values, tuple) or any(not isinstance(value, FeatureValue) for value in values):
                raise EvidenceContractError(f"{label} must be a tuple of FeatureValue values")
            ids = [value.feature_id for value in values]
            if len(ids) != len(set(ids)):
                raise EvidenceContractError(f"{label} contains duplicate feature ids")
        _freeze_extensions(self.attestations, "allocation attestations")


@dataclass(frozen=True)
class ParentSelectionEvidence:
    parent_selection_id: str
    selection_batch_id: str
    slot: int
    candidate_snapshot_id: str
    selection_status: str
    selection_status_reason: Optional[str]
    extensions: Tuple[TypedExtension, ...] = ()

    def __post_init__(self) -> None:
        _require_identifier(self.parent_selection_id, "parent_selection_id")
        _require_identifier(self.selection_batch_id, "selection_batch_id")
        _require_nonnegative(self.slot, "slot")
        _require_identifier(self.candidate_snapshot_id, "candidate_snapshot_id")
        _require_token(self.selection_status, "selection_status")
        if self.selection_status_reason is not None:
            _require_identifier(self.selection_status_reason, "selection_status_reason")
        _freeze_extensions(self.extensions, "parent selection extensions")


@dataclass(frozen=True)
class ChildAttemptEvidence:
    child_attempt_id: str
    attempt_id: str
    parent_selection_id: Optional[str]
    parent_state_id: Optional[str]
    expected_bundle_index: Optional[int]
    generated_state_id: Optional[str]
    reward: Optional[float]
    objective_value: Optional[float]
    correctness: Optional[bool]
    evaluation_status: str
    infrastructure_status: str
    extensions: Tuple[TypedExtension, ...] = ()

    def __post_init__(self) -> None:
        _require_identifier(self.child_attempt_id, "child_attempt_id")
        _require_identifier(self.attempt_id, "attempt_id")
        if self.parent_selection_id is not None:
            _require_identifier(self.parent_selection_id, "parent_selection_id")
        if self.parent_state_id is not None:
            _require_identifier(self.parent_state_id, "parent_state_id")
        if self.expected_bundle_index is not None:
            _require_nonnegative(self.expected_bundle_index, "expected_bundle_index")
        if self.generated_state_id is not None:
            _require_identifier(self.generated_state_id, "generated_state_id")
        _require_optional_finite(self.reward, "reward")
        _require_optional_finite(self.objective_value, "objective_value")
        if self.correctness is not None and not isinstance(self.correctness, bool):
            raise EvidenceContractError("correctness must be boolean or null")
        _require_token(self.evaluation_status, "evaluation_status")
        _require_token(self.infrastructure_status, "infrastructure_status")
        _freeze_extensions(self.extensions, "child attempt extensions")


@dataclass(frozen=True)
class EvidenceReference:
    record_kind: RecordKind
    record_id: str

    def __post_init__(self) -> None:
        if not isinstance(self.record_kind, RecordKind):
            raise EvidenceContractError("reference record_kind is invalid")
        _require_identifier(self.record_id, "reference record_id")


@dataclass(frozen=True)
class RuntimeEventEvidence:
    runtime_event_id: str
    attempt_id: str
    event_index: int
    event_type: str
    event_version: str
    occurred_at_unix_s: Optional[float]
    causal_references: Tuple[EvidenceReference, ...] = ()
    subject_references: Tuple[EvidenceReference, ...] = ()
    payload: Mapping[str, Any] = field(default_factory=dict)
    extensions: Tuple[TypedExtension, ...] = ()

    def __post_init__(self) -> None:
        _require_identifier(self.runtime_event_id, "runtime_event_id")
        _require_identifier(self.attempt_id, "attempt_id")
        _require_nonnegative(self.event_index, "event_index")
        _require_token(self.event_type, "event_type")
        _require_token(self.event_version, "event_version")
        _require_optional_finite(self.occurred_at_unix_s, "occurred_at_unix_s")
        for label, references in (
            ("causal_references", self.causal_references),
            ("subject_references", self.subject_references),
        ):
            if not isinstance(references, tuple) or any(
                not isinstance(reference, EvidenceReference) for reference in references
            ):
                raise EvidenceContractError(f"{label} must be a tuple of EvidenceReference values")
            keys = [(reference.record_kind, reference.record_id) for reference in references]
            if len(keys) != len(set(keys)):
                raise EvidenceContractError(f"{label} contains duplicate references")
        object.__setattr__(self, "payload", _freeze_json(self.payload, path="event.payload"))
        _freeze_extensions(self.extensions, "runtime event extensions")


EvidenceRecord = Union[
    AttemptEvidence,
    SelectionBatchEvidence,
    ImmutableStateEvidence,
    ArchiveMembershipEvidence,
    CandidateSnapshotEvidence,
    AllocationStepEvidence,
    ParentSelectionEvidence,
    ChildAttemptEvidence,
    RuntimeEventEvidence,
]


STATE_EVIDENCE_CONTRACT_EXTENSION_TYPE = "tt.state_evidence_contract"
STATE_EVIDENCE_CONTRACT_VERSION = "v2"


def _record_kinds_for_run(run: RunEvidence) -> Tuple[RecordKind, ...]:
    matches = [
        extension
        for extension in run.extensions
        if extension.extension_type == STATE_EVIDENCE_CONTRACT_EXTENSION_TYPE
    ]
    if not matches:
        raise EvidenceContractError("run requires the immutable state-evidence v2 contract")
    if len(matches) != 1 or matches[0].schema_version != STATE_EVIDENCE_CONTRACT_VERSION:
        raise EvidenceContractError("unsupported state-evidence contract extension")
    expected_payload = {
        "archive_membership": "snapshot_scoped_v1",
        "state_fact": "immutable_v2",
    }
    if dict(matches[0].payload) != expected_payload:
        raise EvidenceContractError("invalid state-evidence contract payload")
    return tuple(RecordKind)


@dataclass(frozen=True)
class TableIntegrity:
    record_kind: RecordKind
    path: str
    compression: str
    row_count: int
    uncompressed_bytes: int
    stored_bytes: int
    content_sha256: str
    stored_sha256: str

    def __post_init__(self) -> None:
        if not isinstance(self.record_kind, RecordKind):
            raise EvidenceContractError("table record_kind is invalid")
        _require_identifier(self.path, "table path")
        if self.compression != "gzip":
            raise EvidenceContractError("v2 table compression must be gzip")
        _require_nonnegative(self.row_count, "row_count")
        _require_nonnegative(self.uncompressed_bytes, "uncompressed_bytes")
        _require_nonnegative(self.stored_bytes, "stored_bytes")
        if _SHA256_RE.fullmatch(self.content_sha256) is None:
            raise EvidenceContractError("content_sha256 is invalid")
        if _SHA256_RE.fullmatch(self.stored_sha256) is None:
            raise EvidenceContractError("stored_sha256 is invalid")


@dataclass(frozen=True)
class EvidenceManifest:
    schema_version: str
    artifact_kind: str
    status: EvidenceStatus
    run: RunEvidence
    max_record_bytes: int
    tables: Tuple[TableIntegrity, ...]
    incomplete_reason: Optional[str] = None

    def __post_init__(self) -> None:
        if self.schema_version != SCHEMA_VERSION:
            raise EvidenceContractError(f"unsupported evidence schema: {self.schema_version!r}")
        if self.artifact_kind != ARTIFACT_KIND:
            raise EvidenceContractError(f"unsupported artifact kind: {self.artifact_kind!r}")
        if not isinstance(self.status, EvidenceStatus):
            raise EvidenceContractError("manifest status is invalid")
        _require_positive(self.max_record_bytes, "max_record_bytes")
        if self.max_record_bytes > DEFAULT_MAX_RECORD_BYTES:
            raise EvidenceContractError("manifest max_record_bytes exceeds the v2 contract bound")
        if not isinstance(self.tables, tuple) or any(not isinstance(table, TableIntegrity) for table in self.tables):
            raise EvidenceContractError("tables must be a tuple of TableIntegrity values")
        kinds = [table.record_kind for table in self.tables]
        if len(kinds) != len(set(kinds)):
            raise EvidenceContractError("manifest contains duplicate record kinds")
        if self.status is EvidenceStatus.IN_PROGRESS:
            if self.tables or self.incomplete_reason is not None:
                raise EvidenceContractError("in-progress manifest cannot publish tables or a failure reason")
        else:
            if set(kinds) != set(_record_kinds_for_run(self.run)):
                raise EvidenceContractError("finalized manifest must publish every record kind")
            if self.status is EvidenceStatus.COMPLETE and self.incomplete_reason is not None:
                raise EvidenceContractError("complete manifest cannot include incomplete_reason")
            if self.status is EvidenceStatus.INCOMPLETE:
                _require_identifier(cast(str, self.incomplete_reason), "incomplete_reason")


_RECORD_TYPE_BY_KIND: Dict[RecordKind, Type[EvidenceRecord]] = {
    RecordKind.ATTEMPT: AttemptEvidence,
    RecordKind.SELECTION_BATCH: SelectionBatchEvidence,
    RecordKind.STATE: ImmutableStateEvidence,
    RecordKind.ARCHIVE_MEMBERSHIP: ArchiveMembershipEvidence,
    RecordKind.CANDIDATE_SNAPSHOT: CandidateSnapshotEvidence,
    RecordKind.ALLOCATION_STEP: AllocationStepEvidence,
    RecordKind.PARENT_SELECTION: ParentSelectionEvidence,
    RecordKind.CHILD_ATTEMPT: ChildAttemptEvidence,
    RecordKind.RUNTIME_EVENT: RuntimeEventEvidence,
}
_KIND_BY_RECORD_TYPE: Dict[Type[Any], RecordKind] = {
    record_type: record_kind for record_kind, record_type in _RECORD_TYPE_BY_KIND.items()
}
_TABLE_FILENAME: Dict[RecordKind, str] = {
    RecordKind.ATTEMPT: "attempts.jsonl.gz",
    RecordKind.SELECTION_BATCH: "selection_batches.jsonl.gz",
    RecordKind.STATE: "states.jsonl.gz",
    RecordKind.ARCHIVE_MEMBERSHIP: "archive_memberships.jsonl.gz",
    RecordKind.CANDIDATE_SNAPSHOT: "candidate_snapshots.jsonl.gz",
    RecordKind.ALLOCATION_STEP: "allocation_steps.jsonl.gz",
    RecordKind.PARENT_SELECTION: "parent_selections.jsonl.gz",
    RecordKind.CHILD_ATTEMPT: "child_attempts.jsonl.gz",
    RecordKind.RUNTIME_EVENT: "runtime_events.jsonl.gz",
}


def _encode_json_value(value: Any) -> Any:
    if dataclasses.is_dataclass(value) and not isinstance(value, type):
        return {item.name: _encode_json_value(getattr(value, item.name)) for item in dataclasses.fields(value)}
    if isinstance(value, enum.Enum):
        return value.value
    if isinstance(value, Mapping):
        return {key: _encode_json_value(value[key]) for key in sorted(value)}
    if isinstance(value, tuple):
        return [_encode_json_value(item) for item in value]
    return value


def _canonical_json_bytes(value: Any) -> bytes:
    try:
        text = json.dumps(
            _encode_json_value(value),
            ensure_ascii=True,
            sort_keys=True,
            separators=(",", ":"),
            allow_nan=False,
        )
    except (TypeError, ValueError) as exc:
        raise EvidenceContractError(f"value is not canonical JSON: {exc}") from exc
    return text.encode("utf-8")


def _reject_constant(value: str) -> None:
    raise EvidenceContractError(f"non-finite JSON constant is forbidden: {value}")


def _object_without_duplicates(pairs: Any) -> Dict[str, Any]:
    result: Dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise EvidenceContractError(f"duplicate JSON key: {key}")
        result[key] = value
    return result


def _load_json_bytes(data: bytes) -> Any:
    try:
        return json.loads(
            data.decode("utf-8"),
            object_pairs_hook=_object_without_duplicates,
            parse_constant=_reject_constant,
        )
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise EvidenceContractError(f"invalid UTF-8 JSON: {exc}") from exc


T = TypeVar("T")


def _decode_value(expected: Any, value: Any, path: str) -> Any:
    if expected is Any:
        return _freeze_json(value, path=path)
    origin = get_origin(expected)
    args = get_args(expected)
    if origin is Union:
        if value is None and type(None) in args:
            return None
        failures = []
        for option in args:
            if option is type(None):
                continue
            try:
                return _decode_value(option, value, path)
            except EvidenceContractError as exc:
                failures.append(str(exc))
        raise EvidenceContractError(f"{path} does not match its union type: {'; '.join(failures)}")
    if origin in (tuple, Tuple):
        if not isinstance(value, list):
            raise EvidenceContractError(f"{path} must be an array")
        if len(args) == 2 and args[1] is Ellipsis:
            return tuple(_decode_value(args[0], item, f"{path}[]") for item in value)
        if len(args) != len(value):
            raise EvidenceContractError(f"{path} has the wrong tuple length")
        return tuple(
            _decode_value(args[index], value[index], f"{path}[]")
            for index in range(len(args))
        )
    if origin in (dict, Dict, Mapping) or (origin is not None and isinstance(origin, type) and issubclass(origin, Mapping)):
        if not isinstance(value, dict):
            raise EvidenceContractError(f"{path} must be an object")
        if args and args[0] is not str:
            raise EvidenceContractError(f"{path} uses an unsupported mapping key type")
        value_type = args[1] if len(args) == 2 else Any
        return MappingProxyType(
            {key: _decode_value(value_type, item, f"{path}.{key}") for key, item in sorted(value.items())}
        )
    if isinstance(expected, type) and issubclass(expected, enum.Enum):
        try:
            return expected(value)
        except (TypeError, ValueError) as exc:
            raise EvidenceContractError(f"{path} has invalid enum value {value!r}") from exc
    if isinstance(expected, type) and dataclasses.is_dataclass(expected):
        return _decode_dataclass(expected, value, path)
    if expected is str:
        if not isinstance(value, str):
            raise EvidenceContractError(f"{path} must be a string")
        return value
    if expected is bool:
        if not isinstance(value, bool):
            raise EvidenceContractError(f"{path} must be boolean")
        return value
    if expected is int:
        if isinstance(value, bool) or not isinstance(value, int):
            raise EvidenceContractError(f"{path} must be an integer")
        return value
    if expected is float:
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise EvidenceContractError(f"{path} must be numeric")
        result = float(value)
        if not math.isfinite(result):
            raise EvidenceContractError(f"{path} must be finite")
        return result
    if expected is type(None):
        if value is not None:
            raise EvidenceContractError(f"{path} must be null")
        return None
    raise EvidenceContractError(f"{path} has unsupported contract type {expected!r}")


@lru_cache(maxsize=None)
def _contract_field_names(cls: Type[Any]) -> tuple[str, ...]:
    """Schema metadata is fixed for each evidence dataclass, unlike row values."""
    return tuple(item.name for item in dataclasses.fields(cls))


@lru_cache(maxsize=None)
def _contract_type_hints(cls: Type[Any]) -> Mapping[str, Any]:
    return MappingProxyType(get_type_hints(cls))


def _decode_dataclass(cls: Type[T], value: Any, path: str = "record") -> T:
    if not isinstance(value, dict):
        raise EvidenceContractError(f"{path} must be an object")
    contract_fields = _contract_field_names(cls)
    if set(value) != set(contract_fields):
        missing = sorted(set(contract_fields) - set(value))
        unknown = sorted(set(value) - set(contract_fields))
        raise EvidenceContractError(f"{path} field mismatch; missing={missing}, unknown={unknown}")
    hints = _contract_type_hints(cls)
    decoded = {
        name: _decode_value(hints[name], value[name], f"{path}.{name}")
        for name in contract_fields
    }
    return cls(**decoded)


def _atomic_write_json(path: Path, value: Any) -> None:
    payload = _canonical_json_bytes(value) + b"\n"
    temporary = path.with_name(f".{path.name}.tmp")
    with temporary.open("xb") as handle:
        handle.write(payload)
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temporary, path)


def _reject_existing_symlink_components(path: Path) -> None:
    """Reject symlink traversal before an evidence producer touches storage."""

    absolute = Path(os.path.abspath(os.fspath(path)))
    current = Path(absolute.anchor)
    for part in absolute.parts[1:]:
        current = current / part
        try:
            mode = current.lstat().st_mode
        except FileNotFoundError:
            # Descendants cannot exist once an ancestor is absent.
            break
        except OSError as exc:
            raise EvidenceContractError(
                f"cannot inspect evidence path component {current}: {exc}"
            ) from exc
        if stat.S_ISLNK(mode):
            raise EvidenceContractError(
                f"evidence path must not traverse a symlink: {current}"
            )


def _sha256_file(path: Path, chunk_bytes: int = 1024 * 1024) -> Tuple[str, int]:
    digest = hashlib.sha256()
    size = 0
    with path.open("rb") as handle:
        while True:
            chunk = handle.read(chunk_bytes)
            if not chunk:
                break
            digest.update(chunk)
            size += len(chunk)
    return f"sha256:{digest.hexdigest()}", size


@dataclass
class _OpenStream:
    kind: RecordKind
    temporary_path: Path
    raw: BinaryIO
    compressed: gzip.GzipFile
    content_hash: Any = field(default_factory=hashlib.sha256)
    row_count: int = 0
    uncompressed_bytes: int = 0


class ExecutionEvidenceSink(Protocol):
    """Runtime-facing sink boundary; consumers must not read from this object."""

    def write(self, record: EvidenceRecord) -> None:
        ...

    def flush(self) -> None:
        ...

    def complete(self) -> Optional[EvidenceManifest]:
        ...

    def mark_incomplete(self, reason: str) -> Optional[EvidenceManifest]:
        ...


class NullExecutionEvidenceSink:
    """No-op sink used to keep runtime execution independent from recording."""

    def write(self, record: EvidenceRecord) -> None:
        del record

    def flush(self) -> None:
        return None

    def complete(self) -> Optional[EvidenceManifest]:
        return None

    def mark_incomplete(self, reason: str) -> Optional[EvidenceManifest]:
        del reason
        return None


class ExecutionEvidenceWriter:
    """Bounded-memory gzip JSONL writer for one execution-evidence artifact."""

    def __init__(
        self,
        root: Union[str, os.PathLike[str]],
        run: RunEvidence,
        *,
        max_record_bytes: int = DEFAULT_MAX_RECORD_BYTES,
        compression_level: int = DEFAULT_COMPRESSION_LEVEL,
    ) -> None:
        if not isinstance(run, RunEvidence):
            raise EvidenceContractError("run must be RunEvidence")
        _require_positive(max_record_bytes, "max_record_bytes")
        if max_record_bytes > DEFAULT_MAX_RECORD_BYTES:
            raise EvidenceContractError(
                f"max_record_bytes cannot exceed the contract bound of {DEFAULT_MAX_RECORD_BYTES}"
            )
        if isinstance(compression_level, bool) or not isinstance(compression_level, int) or not 0 <= compression_level <= 9:
            raise EvidenceContractError("compression_level must be an integer from 0 through 9")
        self.root = Path(root)
        self.run = run
        self.max_record_bytes = max_record_bytes
        self.compression_level = compression_level
        self._record_kinds = _record_kinds_for_run(run)
        self._streams: Dict[RecordKind, _OpenStream] = {}
        self._finalized = False
        _reject_existing_symlink_components(self.root)
        if self.root.exists():
            if not self.root.is_dir():
                raise EvidenceContractError(f"evidence root is not a directory: {self.root}")
            if any(self.root.iterdir()):
                raise EvidenceContractError(f"evidence root must be empty: {self.root}")
        else:
            self.root.mkdir(parents=True)
        _reject_existing_symlink_components(self.root)
        _atomic_write_json(
            self.root / "manifest.json",
            EvidenceManifest(
                schema_version=SCHEMA_VERSION,
                artifact_kind=ARTIFACT_KIND,
                status=EvidenceStatus.IN_PROGRESS,
                run=self.run,
                max_record_bytes=self.max_record_bytes,
                tables=(),
            ),
        )

    def _stream(self, kind: RecordKind) -> _OpenStream:
        stream = self._streams.get(kind)
        if stream is not None:
            return stream
        final_name = _TABLE_FILENAME[kind]
        temporary_path = self.root / f".{final_name}.in_progress"
        raw = temporary_path.open("xb")
        compressed = gzip.GzipFile(
            filename="",
            mode="wb",
            compresslevel=self.compression_level,
            fileobj=raw,
            mtime=0,
        )
        stream = _OpenStream(kind=kind, temporary_path=temporary_path, raw=raw, compressed=compressed)
        self._streams[kind] = stream
        return stream

    def write(self, record: EvidenceRecord) -> None:
        if self._finalized:
            raise EvidenceContractError("cannot write to a finalized evidence artifact")
        kind = _KIND_BY_RECORD_TYPE.get(type(record))
        if kind is None:
            raise EvidenceContractError(f"unsupported evidence record type: {type(record).__name__}")
        if kind not in self._record_kinds:
            raise EvidenceContractError(
                f"{kind.value} is not part of this artifact's evidence contract"
            )
        stream = self._stream(kind)
        envelope = {"sequence": stream.row_count, "record": record}
        line = _canonical_json_bytes(envelope) + b"\n"
        if len(line) > self.max_record_bytes:
            raise EvidenceContractError(
                f"encoded {kind.value} row is {len(line)} bytes; limit is {self.max_record_bytes}"
            )
        stream.compressed.write(line)
        stream.content_hash.update(line)
        stream.row_count += 1
        stream.uncompressed_bytes += len(line)

    def flush(self) -> None:
        if self._finalized:
            return
        for stream in self._streams.values():
            stream.compressed.flush()
            stream.raw.flush()
            os.fsync(stream.raw.fileno())

    def _close_stream(self, kind: RecordKind) -> TableIntegrity:
        stream = self._stream(kind)
        stream.compressed.close()
        stream.raw.flush()
        os.fsync(stream.raw.fileno())
        stream.raw.close()
        final_path = self.root / _TABLE_FILENAME[kind]
        os.replace(stream.temporary_path, final_path)
        stored_sha256, stored_bytes = _sha256_file(final_path)
        return TableIntegrity(
            record_kind=kind,
            path=final_path.name,
            compression="gzip",
            row_count=stream.row_count,
            uncompressed_bytes=stream.uncompressed_bytes,
            stored_bytes=stored_bytes,
            content_sha256=f"sha256:{stream.content_hash.hexdigest()}",
            stored_sha256=stored_sha256,
        )

    def _close_tables(self) -> Tuple[TableIntegrity, ...]:
        if self._finalized:
            raise EvidenceContractError("evidence artifact is already finalized")
        return tuple(self._close_stream(kind) for kind in self._record_kinds)

    def _publish_manifest(
        self,
        *,
        status: EvidenceStatus,
        tables: Tuple[TableIntegrity, ...],
        reason: Optional[str],
    ) -> EvidenceManifest:
        manifest = EvidenceManifest(
            schema_version=SCHEMA_VERSION,
            artifact_kind=ARTIFACT_KIND,
            status=status,
            run=self.run,
            max_record_bytes=self.max_record_bytes,
            tables=tables,
            incomplete_reason=reason,
        )
        _atomic_write_json(self.root / "manifest.json", manifest)
        return manifest

    def complete(self) -> EvidenceManifest:
        tables = self._close_tables()
        self._publish_manifest(
            status=EvidenceStatus.INCOMPLETE,
            tables=tables,
            reason="semantic validation pending",
        )
        try:
            reader = ExecutionEvidenceReader(
                self.root,
                require_complete=False,
                verify_integrity=False,
                validate_semantics=False,
            )
            reader.validate_semantics(spool_dir=self.root)
        except Exception as exc:
            self._publish_manifest(
                status=EvidenceStatus.INCOMPLETE,
                tables=tables,
                reason=f"semantic validation failed: {type(exc).__name__}: {exc}",
            )
            self._finalized = True
            if isinstance(exc, EvidenceContractError):
                raise
            raise EvidenceContractError(f"semantic validation failed: {exc}") from exc
        manifest = self._publish_manifest(
            status=EvidenceStatus.COMPLETE,
            tables=tables,
            reason=None,
        )
        self._finalized = True
        return manifest

    def mark_incomplete(self, reason: str) -> EvidenceManifest:
        _require_identifier(reason, "incomplete reason")
        tables = self._close_tables()
        manifest = self._publish_manifest(
            status=EvidenceStatus.INCOMPLETE,
            tables=tables,
            reason=reason,
        )
        self._finalized = True
        return manifest

    def __enter__(self) -> "ExecutionEvidenceWriter":
        return self

    def __exit__(self, exc_type: Any, exc: Any, traceback: Any) -> bool:
        del traceback
        if self._finalized:
            return False
        if exc is None:
            self.complete()
        else:
            try:
                self.mark_incomplete(f"{exc_type.__name__}: {exc}")
            except Exception:
                # Preserve the runtime exception; the in-progress manifest is
                # itself evidence that the sink did not finalize cleanly.
                pass
        return False


class ExecutionEvidenceReader:
    """Streaming, typed adapter-facing reader for execution evidence v2."""

    def __init__(
        self,
        root: Union[str, os.PathLike[str]],
        *,
        require_complete: bool = True,
        verify_integrity: bool = True,
        validate_semantics: bool = True,
        semantic_validation_spool_dir: Optional[Union[str, os.PathLike[str]]] = None,
    ) -> None:
        raw_root = Path(root).expanduser()
        if raw_root.is_symlink():
            raise EvidenceContractError(
                f"evidence root must not be a symlink: {raw_root}"
            )
        try:
            self.root = raw_root.resolve(strict=True)
        except OSError as exc:
            raise EvidenceContractError(f"cannot resolve evidence root: {exc}") from exc
        if not self.root.is_dir():
            raise EvidenceContractError(
                f"evidence root is not a directory: {self.root}"
            )
        manifest_path = self.root / "manifest.json"
        if manifest_path.is_symlink():
            raise EvidenceContractError(
                f"evidence manifest must not be a symlink: {manifest_path}"
            )
        try:
            if (
                not manifest_path.is_file()
                or manifest_path.resolve(strict=True).parent != self.root
            ):
                raise EvidenceContractError(
                    f"evidence manifest is missing or unsafe: {manifest_path}"
                )
            if manifest_path.stat().st_size > DEFAULT_MAX_RECORD_BYTES:
                raise EvidenceContractError("evidence manifest is unexpectedly large")
            manifest_bytes = manifest_path.read_bytes()
        except EvidenceContractError:
            raise
        except OSError as exc:
            raise EvidenceContractError(f"cannot read evidence manifest: {exc}") from exc
        self.manifest = _decode_dataclass(EvidenceManifest, _load_json_bytes(manifest_bytes), "manifest")
        self._record_kinds = _record_kinds_for_run(self.manifest.run)
        if self.manifest.status is EvidenceStatus.IN_PROGRESS:
            raise EvidenceContractError("in-progress evidence artifact has no readable table contract")
        self._tables = {table.record_kind: table for table in self.manifest.tables}
        for kind, table in self._tables.items():
            expected_name = _TABLE_FILENAME[kind]
            if table.path != expected_name or Path(table.path).name != table.path:
                raise EvidenceContractError(f"unsafe or noncanonical table path for {kind.value}: {table.path!r}")
            self._resolved_table_path(kind)
        if self.manifest.status is EvidenceStatus.COMPLETE:
            self._validate_complete_leaf_file_set()
        # Incomplete artifacts intentionally tolerate additional crash/debug
        # files so operators can preserve a failure scene.  Their nine
        # manifest-declared streams are still subject to the same path and
        # integrity checks as complete evidence.
        if require_complete and self.manifest.status is not EvidenceStatus.COMPLETE:
            raise EvidenceContractError(f"evidence artifact is not complete: {self.manifest.status.value}")
        if verify_integrity:
            self.verify()
        if validate_semantics and self.manifest.status is EvidenceStatus.COMPLETE:
            self.validate_semantics(spool_dir=semantic_validation_spool_dir)

    def _resolved_table_path(self, kind: RecordKind) -> Path:
        table = self._tables[kind]
        path = self.root / table.path
        if path.is_symlink():
            raise EvidenceContractError(
                f"evidence table must not be a symlink: {table.path}"
            )
        try:
            resolved = path.resolve(strict=True)
        except OSError as exc:
            raise EvidenceContractError(
                f"missing evidence table: {table.path}"
            ) from exc
        if not resolved.is_file() or resolved.parent != self.root:
            raise EvidenceContractError(
                f"evidence table is missing or outside the artifact root: {table.path}"
            )
        return resolved

    def _validate_complete_leaf_file_set(self) -> None:
        expected = {"manifest.json", *(table.path for table in self.manifest.tables)}
        try:
            actual = {entry.name for entry in self.root.iterdir()}
        except OSError as exc:
            raise EvidenceContractError(
                f"cannot enumerate complete evidence artifact: {exc}"
            ) from exc
        if actual != expected:
            raise EvidenceContractError(
                "complete evidence leaf file set mismatch: "
                f"missing={sorted(expected - actual)!r}, "
                f"unknown={sorted(actual - expected)!r}"
            )

    def _iter_table(self, kind: RecordKind) -> Iterator[EvidenceRecord]:
        table = self._tables[kind]
        path = self._resolved_table_path(kind)
        content_hash = hashlib.sha256()
        row_count = 0
        uncompressed_bytes = 0
        try:
            with gzip.open(path, "rb") as handle:
                while True:
                    line = handle.readline(self.manifest.max_record_bytes + 1)
                    if not line:
                        break
                    if len(line) > self.manifest.max_record_bytes:
                        raise EvidenceContractError(f"{table.path} contains an oversized row")
                    if not line.endswith(b"\n"):
                        raise EvidenceContractError(f"{table.path} contains an unterminated row")
                    content_hash.update(line)
                    uncompressed_bytes += len(line)
                    envelope = _load_json_bytes(line)
                    if not isinstance(envelope, dict) or set(envelope) != {"sequence", "record"}:
                        raise EvidenceContractError(f"{table.path} row envelope is invalid")
                    if envelope["sequence"] != row_count:
                        raise EvidenceContractError(f"{table.path} sequence is not contiguous at row {row_count}")
                    record_type = _RECORD_TYPE_BY_KIND[kind]
                    record = _decode_dataclass(record_type, envelope["record"], f"{kind.value}[{row_count}]")
                    row_count += 1
                    yield record
        except (OSError, EOFError) as exc:
            raise EvidenceContractError(f"cannot decode {table.path}: {exc}") from exc
        if row_count != table.row_count:
            raise EvidenceContractError(
                f"{table.path} row count mismatch: expected {table.row_count}, observed {row_count}"
            )
        if uncompressed_bytes != table.uncompressed_bytes:
            raise EvidenceContractError(
                f"{table.path} byte count mismatch: expected {table.uncompressed_bytes}, observed {uncompressed_bytes}"
            )
        observed_content_hash = f"sha256:{content_hash.hexdigest()}"
        if observed_content_hash != table.content_sha256:
            raise EvidenceContractError(f"{table.path} content hash mismatch")

    def iter_records(self, kind: RecordKind) -> Iterator[EvidenceRecord]:
        if not isinstance(kind, RecordKind):
            raise EvidenceContractError("kind must be RecordKind")
        return self._iter_table(kind)

    def iter_attempts(self) -> Iterator[AttemptEvidence]:
        return cast(Iterator[AttemptEvidence], self._iter_table(RecordKind.ATTEMPT))

    def iter_selection_batches(self) -> Iterator[SelectionBatchEvidence]:
        return cast(Iterator[SelectionBatchEvidence], self._iter_table(RecordKind.SELECTION_BATCH))

    def iter_states(self) -> Iterator[ImmutableStateEvidence]:
        return cast(
            Iterator[ImmutableStateEvidence],
            self._iter_table(RecordKind.STATE),
        )

    def iter_archive_memberships(self) -> Iterator[ArchiveMembershipEvidence]:
        return cast(
            Iterator[ArchiveMembershipEvidence],
            self._iter_table(RecordKind.ARCHIVE_MEMBERSHIP),
        )

    def iter_candidate_snapshots(self) -> Iterator[CandidateSnapshotEvidence]:
        return cast(Iterator[CandidateSnapshotEvidence], self._iter_table(RecordKind.CANDIDATE_SNAPSHOT))

    def iter_allocation_steps(self) -> Iterator[AllocationStepEvidence]:
        return cast(Iterator[AllocationStepEvidence], self._iter_table(RecordKind.ALLOCATION_STEP))

    def iter_parent_selections(self) -> Iterator[ParentSelectionEvidence]:
        return cast(Iterator[ParentSelectionEvidence], self._iter_table(RecordKind.PARENT_SELECTION))

    def iter_child_attempts(self) -> Iterator[ChildAttemptEvidence]:
        return cast(Iterator[ChildAttemptEvidence], self._iter_table(RecordKind.CHILD_ATTEMPT))

    def iter_runtime_events(self) -> Iterator[RuntimeEventEvidence]:
        return cast(Iterator[RuntimeEventEvidence], self._iter_table(RecordKind.RUNTIME_EVENT))

    def verify(self) -> None:
        """Fail closed on stored hashes, decoded rows, counts, and ordering."""

        for kind in self._record_kinds:
            table = self._tables[kind]
            path = self._resolved_table_path(kind)
            observed_hash, observed_size = _sha256_file(path)
            if observed_size != table.stored_bytes:
                raise EvidenceContractError(
                    f"{table.path} stored byte count mismatch: expected {table.stored_bytes}, observed {observed_size}"
                )
            if observed_hash != table.stored_sha256:
                raise EvidenceContractError(f"{table.path} stored hash mismatch")
            for _record in self._iter_table(kind):
                pass

    def validate_semantics(
        self,
        *,
        spool_dir: Optional[Union[str, os.PathLike[str]]] = None,
    ) -> None:
        """Validate IDs, foreign keys, lineage, and actual allocation winners.

        The index is SQLite-backed and each evidence stream is consumed one
        row at a time.  ``spool_dir`` lets large-run callers place the bounded
        working database on persistent local storage instead of a RAM-backed
        temporary filesystem.
        """

        _validate_artifact_semantics(self, spool_dir=spool_dir)


def _insert_semantic_row(
    connection: sqlite3.Connection,
    sql: str,
    values: Tuple[Any, ...],
    description: str,
) -> None:
    try:
        connection.execute(sql, values)
    except sqlite3.IntegrityError as exc:
        raise EvidenceContractError(f"duplicate or conflicting {description}: {exc}") from exc


def _require_empty_query(
    connection: sqlite3.Connection,
    sql: str,
    message: str,
) -> None:
    row = connection.execute(sql).fetchone()
    if row is not None:
        raise EvidenceContractError(f"{message}: {row!r}")


def _require_typed_extension(
    extensions: Tuple[TypedExtension, ...],
    *,
    extension_type: str,
    schema_version: str,
    exact_keys: set[str],
) -> Mapping[str, Any]:
    matches = [
        extension
        for extension in extensions
        if extension.extension_type == extension_type
        and extension.schema_version == schema_version
    ]
    if len(matches) != 1 or len(extensions) != 1:
        raise EvidenceContractError(
            f"{extension_type}/{schema_version} must be the only typed extension"
        )
    payload = matches[0].payload
    if set(payload) != exact_keys:
        raise EvidenceContractError(
            f"{extension_type}/{schema_version} payload fields are invalid"
        )
    return payload


def _finite_float(value: Any, field: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise EvidenceContractError(f"{field} must be finite")
    resolved = float(value)
    if not math.isfinite(resolved):
        raise EvidenceContractError(f"{field} must be finite")
    return resolved


def _close_float(left: Any, right: Any) -> bool:
    try:
        left_value = _finite_float(left, "left value")
        right_value = _finite_float(right, "right value")
    except EvidenceContractError:
        return False
    return math.isclose(left_value, right_value, rel_tol=1e-12, abs_tol=1e-12)


def _validate_canonical_puct_semantics(
    reader: ExecutionEvidenceReader,
    *,
    parent_selector: str,
) -> None:
    """Recompute baseline PUCT ranking and winners from generic evidence rows."""

    coverage = parent_selector == "lc_puct"
    allocator_contracts = {
        "lc_puct": ("canonical_dft.shared_root_max", "max", "none", "lc_puct_selector_v1"),
        "puct_no_lineage": (
            "canonical_puct.no_lineage_topk",
            "ranked_topk",
            "none",
            "puct_no_lineage_selector_v1",
        ),
        "puct_hard_lineage": (
            "canonical_puct.hard_lineage_greedy",
            "ranked_greedy_hard_lineage",
            "historical_self_ancestor_descendant_exclusion_v1",
            "puct_hard_lineage_selector_v1",
        ),
    }
    try:
        (
            allocator_id,
            allocation_type,
            lineage_policy,
            selector_schema_version,
        ) = allocator_contracts[parent_selector]
    except KeyError as exc:
        raise EvidenceContractError("canonical PUCT parent selector is invalid") from exc

    run = reader.manifest.run
    expected_run_keys = {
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
    if set(run.configuration) != expected_run_keys:
        raise EvidenceContractError("canonical PUCT run configuration fields are invalid")
    puct_c = _finite_float(run.configuration.get("puct_c"), "run puct_c")
    if puct_c < 0.0 or (
        run.configuration.get("selector_family") != "canonical_puct"
        or run.configuration.get("allocation_type") != allocation_type
        or run.configuration.get("lineage_blocking")
        is not (parent_selector == "puct_hard_lineage")
    ):
        raise EvidenceContractError("canonical PUCT run configuration is inconsistent")

    components = {component.kind: component for component in run.components}
    if set(components) != set(ComponentKind):
        raise EvidenceContractError("canonical PUCT run must define exactly five components")
    source = components[ComponentKind.CANDIDATE_SOURCE]
    quality = components[ComponentKind.QUALITY_MODEL]
    pool = components[ComponentKind.POOL_POLICY]
    allocator = components[ComponentKind.ALLOCATOR]
    runtime = components[ComponentKind.RUNTIME_UPDATE_POLICY]
    if (
        source.component_id != "tt.retained_archive_snapshot"
        or source.version != "v1"
        or dict(source.configuration)
        != {"source_scope": "all_retained_archive_states"}
        or pool.component_id != "canonical_puct.full_source"
        or pool.version != "v1"
        or dict(pool.configuration)
        != {"candidate_pool_policy": "full_source"}
        or allocator.component_id != allocator_id
        or allocator.version != "v1"
        or (not coverage and dict(allocator.configuration)
        != {
            "allocation_type": allocation_type,
            "lineage_policy": lineage_policy,
            "trace_scope": "winner_only",
        })
        or runtime.component_id != "tt.archive_update"
        or runtime.version != "v2"
    ):
        raise EvidenceContractError("canonical PUCT component identity is invalid")
    expected_runtime_keys = {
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
    runtime_configuration = dict(runtime.configuration)
    if set(runtime_configuration) != expected_runtime_keys or any(
        runtime_configuration.get(key) != value
        for key, value in {
            "parent_batch_size": run.configuration.get("parent_batch_size"),
            "topk_children": run.configuration.get("topk_children"),
            "max_buffer_size": run.configuration.get("max_buffer_size"),
            "lineage_blocking": run.configuration.get("lineage_blocking"),
            "resume_sampler_state_loaded": run.configuration.get(
                "resume_sampler_state_loaded"
            ),
            "lineage_semantics_id": "tt.historical_and_retained_lineage_v1",
            "dedup_semantics_id": (
                "tt.construction_json_else_code_sha256_attestation_v1"
            ),
            "topk_semantics_id": "tt.per_parent_value_desc_keep_k_on_flush_v1",
            "trim_semantics_id": (
                "tt.global_argsort_value_desc_keep_initials_preserve_order_v1"
            ),
            "metric_semantics_id": "tt.evaluator_metrics_typed_observation_v2",
            "state_semantics_id": "tt.archive_state_hash_attestation_v1",
            "timestep_semantics_id": (
                "tt.parent_timestep_plus_one_depth_counter_v1"
            ),
            "value_semantics_id": (
                "tt.raw_score_direction_normalized_internal_value_v1"
            ),
            "timestep_semantics": "parent_timestep_plus_one_depth_counter",
            "sampler_value_semantics": (
                "raw_score_if_maximize_else_negated_raw_score"
            ),
        }.items()
    ):
        raise EvidenceContractError("canonical PUCT runtime component is invalid")
    expected_quality = {
        "puct_c": puct_c,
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
    if coverage:
        from .parent_selection.quality.puct import puct_normalization_from_transform
        quality_transform = quality.configuration.get("quality_transform")
        try:
            normalization = puct_normalization_from_transform(quality_transform)
        except ValueError as exc:
            raise EvidenceContractError(str(exc)) from exc
        expected_quality["quality_transform"] = quality_transform
    if (
        quality.component_id != "canonical_puct.rank_prior_visit_bonus"
        or quality.version != "v1"
        or dict(quality.configuration) != expected_quality
    ):
        raise EvidenceContractError("canonical PUCT quality component is invalid")

    attempts = {record.attempt_id: record for record in reader.iter_attempts()}
    states = {record.state_id: record for record in reader.iter_states()}
    ancestry_cache: Dict[str, frozenset[str]] = {}

    def ancestors(state_id: str) -> frozenset[str]:
        cached = ancestry_cache.get(state_id)
        if cached is not None:
            return cached
        path: list[str] = []
        seen: set[str] = set()
        current_id: Optional[str] = state_id
        while current_id is not None:
            if current_id in seen:
                raise EvidenceContractError("canonical PUCT historical ancestry contains a cycle")
            seen.add(current_id)
            path.append(current_id)
            state = states.get(current_id)
            if state is None:
                raise EvidenceContractError(
                    "canonical PUCT historical ancestry is not closed"
                )
            current_id = state.historical_parent_state_id
        root = states[path[-1]]
        if root.historical_depth != 0 or root.role is not StateRole.BOOTSTRAP:
            raise EvidenceContractError(
                "canonical PUCT ancestry does not close at a bootstrap root"
            )
        result = frozenset(path)
        ancestry_cache[state_id] = result
        return result

    memberships_by_batch: Dict[str, Dict[str, ArchiveMembershipEvidence]] = {}
    for membership in reader.iter_archive_memberships():
        if membership.snapshot_phase == "selection_input" and not membership.present:
            raise EvidenceContractError(
                "canonical PUCT selection-input membership cannot be absent"
            )
        if membership.snapshot_phase == "selection_input":
            memberships_by_batch.setdefault(membership.snapshot_id, {})[
                membership.state_id
            ] = membership

    candidates_by_batch: Dict[str, list[CandidateSnapshotEvidence]] = {}
    for candidate in reader.iter_candidate_snapshots():
        candidates_by_batch.setdefault(candidate.selection_batch_id, []).append(candidate)
    allocations_by_batch: Dict[str, list[AllocationStepEvidence]] = {}
    for allocation in reader.iter_allocation_steps():
        allocations_by_batch.setdefault(allocation.selection_batch_id, []).append(allocation)
    selections_by_batch: Dict[str, list[ParentSelectionEvidence]] = {}
    for selection in reader.iter_parent_selections():
        selections_by_batch.setdefault(selection.selection_batch_id, []).append(selection)

    batch_keys = {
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
    candidate_keys = {
        "puct_q",
        "q_source",
        "puct_bonus",
        "puct_visit_count",
        "puct_m",
    }
    parent_keys = {
        "prompt_parent_value",
        "prompt_parent_raw_score",
        "prompt_parent_construction_hash",
        "prompt_parent_code_hash",
        "initial_state_refresh_applied",
        "prompt_snapshot_source",
        "quality_semantics",
        "history_cutoff_rollout_id",
    }
    if coverage:
        batch_keys.update({"quality_transform", "effective_lambda", "lambda_policy", "lambda_total_rollouts",
                           "lambda_progress", "problem_root_id", "topology_policy"})
        candidate_keys.add("puct_score")
    for batch in reader.iter_selection_batches():
        metadata = _require_typed_extension(
            batch.attestations,
            extension_type="canonical_puct.selection_batch",
            schema_version="v1",
            exact_keys=batch_keys,
        )
        for count_field in (
            "resolved_k",
            "candidate_source_count",
            "candidate_pool_count",
        ):
            if (
                type(metadata.get(count_field)) is not int
                or metadata[count_field] <= 0
            ):
                raise EvidenceContractError(
                    "canonical PUCT selection batch "
                    f"{count_field} must be a positive integer"
                )
        if (
            type(metadata.get("actual_selected_parent_count")) is not int
            or metadata["actual_selected_parent_count"] < 0
        ):
            raise EvidenceContractError(
                "canonical PUCT selection batch actual_selected_parent_count "
                "must be a non-negative integer"
            )
        if (
            metadata.get("snapshot_schema_version")
            != "canonical_puct_execution_snapshot_v1"
            or metadata.get("allocation_type") != allocation_type
            or metadata.get("selector_schema_version") != selector_schema_version
            or metadata.get("selector_method_name") != ("LC-PUCT" if coverage else "PUCT")
            or metadata.get("parent_selector") != parent_selector
            or metadata.get("formula_id")
            != "canonical_puct_rank_prior_visit_bonus_v1"
            or metadata.get("lineage_policy") != lineage_policy
            or metadata.get("candidate_pool_policy") != "full_source"
            or metadata.get("history_cutoff_policy") != "previous_rollouts_only"
            or metadata.get("resolved_k") != batch.requested_parent_count
            or batch.requested_parent_count
            != run.configuration.get("parent_batch_size")
            or not _close_float(metadata.get("puct_c"), puct_c)
            or not _close_float(metadata.get("value_span_floor"), 1e-6)
            or metadata.get("q_formula_id") != expected_quality["q_formula_id"]
            or metadata.get("prior_formula_id")
            != expected_quality["prior_formula_id"]
            or metadata.get("scale_formula_id")
            != expected_quality["scale_formula_id"]
            or metadata.get("score_formula_id")
            != expected_quality["score_formula_id"]
            or metadata.get("sort_formula_id")
            != expected_quality["sort_formula_id"]
        ):
            raise EvidenceContractError("canonical PUCT selection batch is invalid")

        candidates = candidates_by_batch.get(batch.selection_batch_id, [])
        memberships = memberships_by_batch.get(batch.selection_batch_id, {})
        if (
            len(candidates) != metadata.get("candidate_source_count")
            or len(candidates) != metadata.get("candidate_pool_count")
            or {candidate.state_id for candidate in candidates} != set(memberships)
            or len(candidates) != len({candidate.state_id for candidate in candidates})
            or sorted(candidate.archive_index for candidate in candidates)
            != list(range(len(candidates)))
            or any(
                memberships[candidate.state_id].archive_index_current
                != candidate.archive_index
                for candidate in candidates
            )
        ):
            raise EvidenceContractError(
                "canonical PUCT candidates do not equal the selection-input archive"
            )
        n_candidates = len(candidates)
        if sorted(candidate.quality_rank for candidate in candidates) != list(
            range(1, n_candidates + 1)
        ) or any(candidate.pool_rank != candidate.quality_rank for candidate in candidates):
            raise EvidenceContractError("canonical PUCT candidate ranks are not dense")

        non_initial_values = [
            _finite_float(candidate.state_value, "candidate state_value")
            for candidate in candidates
            if states[candidate.state_id].role is not StateRole.BOOTSTRAP
        ]
        all_values = [
            _finite_float(candidate.state_value, "candidate state_value")
            for candidate in candidates
        ]
        scale_values = non_initial_values or all_values
        if not scale_values:
            raise EvidenceContractError("canonical PUCT selection has no candidates")
        expected_scale = max(max(scale_values) - min(scale_values), 1e-6)
        expected_scope = (
            "non_initial_if_available" if non_initial_values else "all_states"
        )
        puct_t = metadata.get("puct_T")
        if type(puct_t) is not int or puct_t < 0 or (
            metadata.get("puct_scale_scope") != expected_scope
            or not _close_float(metadata.get("puct_scale_value"), expected_scale)
        ):
            raise EvidenceContractError("canonical PUCT shared scale/T state is invalid")

        prior_rows: list[tuple[float, float]] = []
        ranked: list[tuple[float, float, int, CandidateSnapshotEvidence]] = []
        candidate_by_id: Dict[str, CandidateSnapshotEvidence] = {}
        for candidate in candidates:
            payload = _require_typed_extension(
                candidate.attestations,
                extension_type="canonical_puct.candidate",
                schema_version="v1",
                exact_keys=candidate_keys,
            )
            state_value = _finite_float(candidate.state_value, "candidate state_value")
            prior = _finite_float(candidate.prior_score, "candidate P")
            q = _finite_float(payload.get("puct_q"), "candidate Q")
            bonus = _finite_float(payload.get("puct_bonus"), "candidate bonus")
            visit_count = payload.get("puct_visit_count")
            if type(visit_count) is not int or visit_count < 0:
                raise EvidenceContractError("canonical PUCT visit count is invalid")
            m_value = payload.get("puct_m")
            q_source = payload.get("q_source")
            if m_value is not None:
                if visit_count <= 0:
                    raise EvidenceContractError(
                        "canonical PUCT m requires a positive visit count"
                    )
                expected_q = _finite_float(m_value, "candidate m")
                expected_q_source = "parent_best_child"
            else:
                expected_q = state_value
                expected_q_source = "state_value_fallback"
            expected_bonus = (
                puct_c
                * expected_scale
                * prior
                * math.sqrt(1.0 + puct_t)
                / (1.0 + visit_count)
            )
            expected_score = expected_q + expected_bonus
            if (
                q_source != expected_q_source
                or not _close_float(q, expected_q)
                or not _close_float(bonus, expected_bonus)
                or not _close_float(payload.get("puct_score") if coverage else candidate.quality_score, expected_score)
            ):
                raise EvidenceContractError("canonical PUCT score decomposition is invalid")
            prior_rows.append((state_value, prior))
            ranked.append(
                (
                    expected_score,
                    state_value,
                    candidate.archive_index,
                    candidate,
                )
            )
            candidate_by_id[candidate.candidate_snapshot_id] = candidate
            ancestors(candidate.state_id)

        denominator = n_candidates * (n_candidates + 1) / 2.0
        expected_priors = sorted(
            (weight / denominator for weight in range(1, n_candidates + 1))
        )
        if not all(
            _close_float(observed, expected)
            for observed, expected in zip(
                sorted(prior for _value, prior in prior_rows),
                expected_priors,
            )
        ):
            raise EvidenceContractError("canonical PUCT prior weights are invalid")
        for left_value, left_prior in prior_rows:
            for right_value, right_prior in prior_rows:
                if left_value > right_value and not left_prior > right_prior:
                    raise EvidenceContractError(
                        "canonical PUCT ordinal prior contradicts state values"
                    )

        ranked.sort(key=lambda row: (-row[0], -row[1], row[2]))
        if [row[3].quality_rank for row in ranked] != list(
            range(1, n_candidates + 1)
        ):
            raise EvidenceContractError("canonical PUCT quality rank disagrees with sort keys")
        for score, value, _archive_index, candidate in ranked:
            tie_size = sum(
                1
                for other_score, other_value, _other_index, _candidate in ranked
                if other_score == score and other_value == value
            )
            if not coverage and candidate.quality_tie_group_size != tie_size:
                raise EvidenceContractError(
                    "canonical PUCT quality tie-group size is invalid"
                )

        expected_winners: list[CandidateSnapshotEvidence] = []
        for _score, _value, _archive_index, candidate in ranked:
            if parent_selector == "puct_hard_lineage" and any(
                selected.state_id in ancestors(candidate.state_id)
                or candidate.state_id in ancestors(selected.state_id)
                for selected in expected_winners
            ):
                continue
            expected_winners.append(candidate)
            if len(expected_winners) >= batch.requested_parent_count:
                break

        if coverage:
            from .parent_selection.allocation import (
                PROBLEM_ROOT_ID, PROBLEM_ROOT_TOPOLOGY_POLICY, build_allocation_candidates, allocate_top_k, lineage_weighting_fields,
            )
            from .parent_selection.contracts import CandidateSnapshot
            from .parent_selection.quality.puct import puct_quality
            from .parent_selection.lambda_policy import parse_lambda_policy_json, resolve_lambda, LambdaContext
            policy = parse_lambda_policy_json(allocator.configuration.get("lambda_policy_json"))
            resolution = resolve_lambda(policy, LambdaContext(attempts[batch.attempt_id].rollout_id, run.total_rollouts))
            expected_metadata = {
                "quality_transform": quality_transform,
                "lambda_policy": policy.semantic_object(), "lambda_total_rollouts": run.total_rollouts,
                "lambda_progress": resolution.progress, "effective_lambda": resolution.value,
                "problem_root_id": PROBLEM_ROOT_ID, "topology_policy": PROBLEM_ROOT_TOPOLOGY_POLICY,
            }
            if (policy.type != "reverse_centered_sigmoid_v1"
                    or dict(allocator.configuration) != {"allocation_type": "max", "lc_lambda": None,
                        "lambda_policy_json": allocator.configuration.get("lambda_policy_json"),
                        **lineage_weighting_fields(allocator.configuration.get("lineage_weighting", "inverse_depth"))}
                    or any(metadata.get(key) != value for key, value in expected_metadata.items())):
                raise EvidenceContractError("LC-PUCT global lambda or coverage identity is invalid")
            snapshots = []
            for _, _, _, candidate in ranked:
                path, cursor = [], candidate.state_id
                while cursor is not None:
                    path.append(cursor)
                    cursor = states[cursor].historical_parent_state_id
                snapshots.append(CandidateSnapshot(candidate.state_id, candidate.archive_index,
                    candidate.state_value, candidate.ranking_depth, tuple(reversed(path))))
            inputs = build_allocation_candidates(puct_quality(snapshots,
                {candidate.state_id: score for score, _, _, candidate in ranked}, normalization),
                initial_state_ids=(sid for sid, state in states.items() if state.role is StateRole.BOOTSTRAP),
                lineage_weighting=allocator.configuration.get("lineage_weighting", "inverse_depth"))
            quality_counts = Counter(item.quality.quality_score for item in inputs)
            for item, (_, _, _, candidate) in zip(inputs, ranked):
                if (not _close_float(item.quality.quality_score, candidate.quality_score)
                        or candidate.quality_tie_group_size != quality_counts[item.quality.quality_score]
                        or tuple((feature.feature_id, feature.value) for feature in candidate.allocation_features) != item.phi):
                    raise EvidenceContractError(f"LC-PUCT {normalization} quality or shared coverage features are invalid")
            winner_ids, trace = allocate_top_k(inputs, k=batch.requested_parent_count,
                allocation_type="max", lc_lambda=resolution.value)
            by_state = {candidate.state_id: candidate for _, _, _, candidate in ranked}
            expected_winners = [by_state[sid] for sid in winner_ids]
            actual_trace = sorted(allocations_by_batch.get(batch.selection_batch_id, []),
                key=lambda row: (row.slot, row.slot_rank))
            if len(actual_trace) != len(trace):
                raise EvidenceContractError("LC-PUCT requires every remaining candidate at every allocation slot")
            for observed, expected in zip(actual_trace, trace):
                if len(observed.attestations) != 2:
                    raise EvidenceContractError("LC-PUCT allocation requires selection and Max-state attestations")
                base = _require_typed_extension(tuple(ext for ext in observed.attestations if ext.extension_type == "canonical_puct.allocation_step"), extension_type="canonical_puct.allocation_step",
                    schema_version="v1", exact_keys={"selected"})
                max_state = _require_typed_extension(tuple(ext for ext in observed.attestations if ext.extension_type == "canonical_dft.max_allocation_step"), extension_type="canonical_dft.max_allocation_step",
                    schema_version="v1", exact_keys={"state_semantics", "covered_best_before", "covered_best_after"})
                if (candidate_by_id[observed.candidate_snapshot_id].state_id != expected.state_id
                        or observed.slot != expected.slot or observed.slot_rank != expected.slot_rank
                        or base["selected"] is not expected.selected
                        or not _close_float(observed.marginal_gain, expected.marginal)
                        or not _close_float(observed.allocation_score, expected.allocation_score)
                        or observed.residual_before or observed.residual_after
                        or _encode_json_value(max_state) != {"state_semantics": "covered_best",
                            "covered_best_before": [{"feature_id": key, "covered_best": value} for key, value in expected.covered_best_before],
                            "covered_best_after": [{"feature_id": key, "covered_best": value} for key, value in expected.covered_best_after]}):
                    raise EvidenceContractError("LC-PUCT allocation differs from shared Max allocation")

        selections = sorted(
            selections_by_batch.get(batch.selection_batch_id, []),
            key=lambda selection: selection.slot,
        )
        actual_ids = [selection.candidate_snapshot_id for selection in selections]
        expected_ids = [candidate.candidate_snapshot_id for candidate in expected_winners]
        if actual_ids != expected_ids or [selection.slot for selection in selections] != list(
            range(len(selections))
        ):
            raise EvidenceContractError(
                "canonical PUCT parent selections disagree with recomputed winners"
            )
        selected_count = len(selections)
        expected_shortfall = (
            None
            if selected_count >= batch.requested_parent_count
            else "lineage_exhausted"
            if parent_selector == "puct_hard_lineage"
            and selected_count < min(batch.requested_parent_count, n_candidates)
            else "candidate_pool_exhausted"
        )
        if (
            metadata.get("actual_selected_parent_count") != selected_count
            or metadata.get("selection_shortfall_reason") != expected_shortfall
        ):
            raise EvidenceContractError("canonical PUCT shortfall attestation is invalid")

        allocations = sorted(
            allocations_by_batch.get(batch.selection_batch_id, []),
            key=lambda allocation: allocation.slot,
        )
        if not coverage and len(allocations) != selected_count:
            raise EvidenceContractError(
                "canonical PUCT winner-only allocation count is invalid"
            )
        winning_allocations = (
            [row for row in allocations if any(ext.extension_type == "canonical_puct.allocation_step"
                and ext.payload.get("selected") for ext in row.attestations)]
            if coverage else allocations
        )
        for allocation, selection in zip(winning_allocations, selections):
            payload = _require_typed_extension(
                (tuple(ext for ext in allocation.attestations if ext.extension_type == "canonical_puct.allocation_step")
                 if coverage else allocation.attestations),
                extension_type="canonical_puct.allocation_step",
                schema_version="v1",
                exact_keys={"selected"},
            )
            candidate = candidate_by_id[selection.candidate_snapshot_id]
            if not coverage and (
                allocation.slot != selection.slot
                or allocation.candidate_snapshot_id
                != selection.candidate_snapshot_id
                or allocation.slot_rank != 1
                or allocation.marginal_gain is not None
                or allocation.residual_before
                or allocation.residual_after
                or payload.get("selected") is not True
                or not _close_float(allocation.allocation_score, candidate.quality_score)
            ):
                raise EvidenceContractError(
                    "canonical PUCT winner-only allocation step is invalid"
                )
            parent_payload = _require_typed_extension(
                selection.extensions,
                extension_type="tt.parent_prompt_snapshot",
                schema_version="v1",
                exact_keys=parent_keys,
            )
            attempt = attempts.get(batch.attempt_id)
            if attempt is None or (
                parent_payload.get("quality_semantics")
                != "canonical_puct_rank_prior_visit_bonus_v1"
                or parent_payload.get("prompt_snapshot_source")
                != "post_refresh_selected_state"
                or parent_payload.get("history_cutoff_rollout_id")
                != attempt.rollout_id - 1
                or type(parent_payload.get("initial_state_refresh_applied"))
                is not bool
            ):
                raise EvidenceContractError(
                    "canonical PUCT parent prompt snapshot identity is invalid"
                )
            _finite_float(
                parent_payload.get("prompt_parent_value"),
                "prompt parent value",
            )


def _validate_compact_ranked_allocations(connection, allocation_type: str) -> None:
    from .parent_selection.allocation import ranked_greedy_hard_lineage
    from .parent_selection.contracts import CandidateSnapshot

    parents = dict(connection.execute("SELECT record_id, historical_parent_id FROM states"))
    for batch_id, k in connection.execute("SELECT record_id, requested_parent_count FROM batches"):
        candidates = list(connection.execute(
            "SELECT record_id, state_id FROM candidates WHERE batch_id = ? ORDER BY quality_rank",
            (batch_id,),
        ))
        if allocation_type == "ranked_topk":
            expected = [row[0] for row in candidates[:k]]
        else:
            snapshots = []
            for index, (_, state_id) in enumerate(candidates):
                path, seen, node = [], set(), state_id
                while node is not None:
                    if node in seen or node not in parents:
                        raise EvidenceContractError("hard lineage has incomplete or cyclic ancestry")
                    seen.add(node)
                    path.append(node)
                    node = parents[node]
                snapshots.append(CandidateSnapshot(state_id, index, None, len(path) - 1, tuple(reversed(path))))
            winners = ranked_greedy_hard_lineage(snapshots, k=k)
            candidate_ids = {state_id: record_id for record_id, state_id in candidates}
            expected = [candidate_ids[state_id] for state_id in winners]
        actual = list(connection.execute(
            "SELECT candidate_id, slot, slot_rank FROM allocations WHERE batch_id = ? ORDER BY slot",
            (batch_id,),
        ))
        if actual != [(record_id, slot, 1) for slot, record_id in enumerate(expected)]:
            raise EvidenceContractError("canonical ranked allocation winners disagree with quality order or hard lineage")


def _validate_artifact_semantics(
    reader: ExecutionEvidenceReader,
    *,
    spool_dir: Optional[Union[str, os.PathLike[str]]],
) -> None:
    allocator_component = next(
        component
        for component in reader.manifest.run.components
        if component.kind is ComponentKind.ALLOCATOR
    )
    canonical_puct_allocators = {
        "canonical_puct.no_lineage_topk": "puct_no_lineage",
        "canonical_puct.hard_lineage_greedy": "puct_hard_lineage",
    }
    canonical_puct_parent_selector = canonical_puct_allocators.get(
        allocator_component.component_id
    )
    coverage = reader.manifest.run.configuration.get("parent_selector") == "lc_puct"
    if coverage:
        canonical_puct_parent_selector = "lc_puct"
    if canonical_puct_parent_selector is not None:
        _validate_canonical_puct_semantics(
            reader,
            parent_selector=canonical_puct_parent_selector,
        )
    canonical_allocator_types = {
        "canonical_dft.ranked_topk": "ranked_topk",
        "canonical_dft.hard_lineage_greedy": "ranked_greedy_hard_lineage",
        "canonical_dft.shared_root_max": "max",
    }
    canonical_allocation_type = None if coverage else canonical_allocator_types.get(
        allocator_component.component_id
    )
    configured_allocation_type = allocator_component.configuration.get(
        "allocation_type"
    )
    if (configured_allocation_type == "noisy_or"
            or allocator_component.component_id == "canonical_dft.shared_root_noisy_or"):
        raise EvidenceContractError("Noisy-OR allocation has been retired")
    if canonical_allocation_type is not None and (
        allocator_component.version not in ({"v1", "v2"} if canonical_allocation_type == "ranked_topk" else {"v1"})
        or configured_allocation_type != canonical_allocation_type
        or reader.manifest.run.configuration.get("allocation_type")
        != canonical_allocation_type
    ):
        raise EvidenceContractError(
            "canonical allocator identity disagrees with its allocation type"
        )
    if (
        configured_allocation_type == "max"
        and not coverage and canonical_allocation_type != "max"
    ):
        raise EvidenceContractError(
            "canonical Max must use canonical_dft.shared_root_max/v1"
        )
    compact_ranked = (canonical_allocation_type == "ranked_greedy_hard_lineage"
                      or canonical_allocation_type == "ranked_topk" and allocator_component.version == "v2")
    canonical_pool_policy: Optional[str] = None
    canonical_pool_multiplier: Optional[int] = None
    if canonical_allocation_type is not None:
        pool_component = next(
            component
            for component in reader.manifest.run.components
            if component.kind is ComponentKind.POOL_POLICY
        )
        canonical_pool_policies = {
            "canonical_dft.quality_ranked_top_m": "quality_top_m",
            "canonical_dft.full_source": "full_source",
        }
        canonical_pool_policy = canonical_pool_policies.get(
            pool_component.component_id
        )
        if canonical_pool_policy is None or pool_component.version not in (
            {"v1", "v2"} if canonical_pool_policy == "full_source" else {"v1"}
        ):
            raise EvidenceContractError(
                "canonical DFT candidate pool component is invalid"
            )
        pool_configuration = pool_component.configuration
        if canonical_pool_policy == "quality_top_m":
            if set(pool_configuration) != {"candidate_pool_multiplier"}:
                raise EvidenceContractError(
                    "canonical quality Top-M pool configuration is invalid"
                )
        elif pool_component.version == "v2":
            if dict(pool_configuration) != {"candidate_pool_policy": "full_source"}:
                raise EvidenceContractError("canonical full-source pool configuration is invalid")
        else:
            if (
                set(pool_configuration)
                != {
                    "candidate_pool_policy",
                    "candidate_pool_multiplier",
                    "candidate_pool_multiplier_active",
                }
                or pool_configuration.get("candidate_pool_policy")
                != "full_source"
                or pool_configuration.get("candidate_pool_multiplier_active")
                is not False
            ):
                raise EvidenceContractError(
                    "canonical full-source pool configuration is invalid"
                )
        if pool_component.version == "v1":
            candidate_pool_multiplier = pool_configuration.get(
                "candidate_pool_multiplier"
            )
            if (
                type(candidate_pool_multiplier) is not int
                or candidate_pool_multiplier <= 0
            ):
                raise EvidenceContractError(
                    "canonical DFT candidate pool multiplier is invalid"
                )
            canonical_pool_multiplier = candidate_pool_multiplier
    spool_path: Optional[Path] = None
    if spool_dir is not None:
        spool_path = Path(spool_dir)
        if not spool_path.is_dir():
            raise EvidenceContractError(f"semantic validation spool directory is missing: {spool_path}")
    descriptor, database_name = tempfile.mkstemp(
        prefix=".execution-evidence-validation-",
        suffix=".sqlite3",
        dir=None if spool_path is None else str(spool_path),
    )
    os.close(descriptor)
    database_path = Path(database_name)
    connection: Optional[sqlite3.Connection] = None
    try:
        connection = sqlite3.connect(str(database_path))
        connection.executescript(
            """
            PRAGMA journal_mode = OFF;
            PRAGMA synchronous = OFF;
            PRAGMA temp_store = FILE;
            PRAGMA cache_size = -8192;

            CREATE TABLE ids (
                kind TEXT NOT NULL,
                record_id TEXT NOT NULL,
                PRIMARY KEY (kind, record_id)
            );
            CREATE TABLE attempts (
                record_id TEXT PRIMARY KEY,
                rollout_id INTEGER NOT NULL,
                attempt_index INTEGER NOT NULL,
                UNIQUE (rollout_id, attempt_index)
            );
            CREATE TABLE batches (
                record_id TEXT PRIMARY KEY,
                attempt_id TEXT NOT NULL,
                call_index INTEGER NOT NULL,
                requested_parent_count INTEGER NOT NULL,
                sampling_count INTEGER NOT NULL,
                UNIQUE (attempt_id, call_index)
            );
            CREATE TABLE states (
                record_id TEXT PRIMARY KEY,
                historical_parent_id TEXT,
                historical_depth INTEGER NOT NULL,
                origin_child_id TEXT,
                origin_child_scope TEXT NOT NULL,
                insertion_ordinal INTEGER NOT NULL
            );
            CREATE TABLE archive_memberships (
                record_id TEXT PRIMARY KEY,
                attempt_id TEXT NOT NULL,
                snapshot_id TEXT NOT NULL,
                snapshot_phase TEXT NOT NULL,
                state_id TEXT NOT NULL,
                present INTEGER NOT NULL,
                archive_index_current INTEGER,
                retained_parent_id TEXT,
                retained_depth INTEGER,
                retention_truncated INTEGER,
                UNIQUE (snapshot_id, state_id),
                UNIQUE (snapshot_id, archive_index_current)
            );
            CREATE TABLE candidates (
                record_id TEXT PRIMARY KEY,
                batch_id TEXT NOT NULL,
                state_id TEXT NOT NULL,
                archive_index INTEGER NOT NULL,
                quality_rank INTEGER NOT NULL,
                pool_rank INTEGER,
                UNIQUE (batch_id, state_id),
                UNIQUE (batch_id, quality_rank),
                UNIQUE (batch_id, pool_rank)
            );
            CREATE TABLE allocations (
                record_id TEXT PRIMARY KEY,
                batch_id TEXT NOT NULL,
                slot INTEGER NOT NULL,
                candidate_id TEXT NOT NULL,
                slot_rank INTEGER NOT NULL,
                UNIQUE (batch_id, slot, candidate_id),
                UNIQUE (batch_id, slot, slot_rank)
            );
            CREATE TABLE selections (
                record_id TEXT PRIMARY KEY,
                batch_id TEXT NOT NULL,
                slot INTEGER NOT NULL,
                candidate_id TEXT NOT NULL,
                UNIQUE (batch_id, slot)
            );
            CREATE TABLE children (
                record_id TEXT PRIMARY KEY,
                attempt_id TEXT NOT NULL,
                selection_id TEXT,
                parent_state_id TEXT,
                generated_state_id TEXT,
                expected_bundle_index INTEGER,
                UNIQUE (selection_id, expected_bundle_index)
            );
            CREATE TABLE events (
                record_id TEXT PRIMARY KEY,
                attempt_id TEXT NOT NULL,
                event_index INTEGER NOT NULL,
                UNIQUE (attempt_id, event_index)
            );
            CREATE TABLE event_references (
                event_id TEXT NOT NULL,
                reference_role TEXT NOT NULL,
                reference_kind TEXT NOT NULL,
                reference_id TEXT NOT NULL,
                UNIQUE (event_id, reference_role, reference_kind, reference_id)
            );
            """
        )

        def register(kind: RecordKind, record_id: str) -> None:
            _insert_semantic_row(
                connection,
                "INSERT INTO ids(kind, record_id) VALUES (?, ?)",
                (kind.value, record_id),
                f"{kind.value} id {record_id!r}",
            )

        for record in reader.iter_attempts():
            register(RecordKind.ATTEMPT, record.attempt_id)
            if record.rollout_id >= reader.manifest.run.total_rollouts:
                raise EvidenceContractError(
                    f"attempt rollout_id is outside run horizon: {record.attempt_id!r}"
                )
            _insert_semantic_row(
                connection,
                "INSERT INTO attempts VALUES (?, ?, ?)",
                (record.attempt_id, record.rollout_id, record.attempt_index),
                f"attempt position for {record.attempt_id!r}",
            )
        for record in reader.iter_selection_batches():
            register(RecordKind.SELECTION_BATCH, record.selection_batch_id)
            if canonical_allocation_type is not None:
                selection_extensions = {
                    (extension.extension_type, extension.schema_version): extension
                    for extension in record.attestations
                }
                selection_extension = selection_extensions.get(
                    ("canonical_dft.selection_batch", "v1")
                )
                expected_snapshot_schema = (
                    "canonical_dft_execution_snapshot_v2"
                    if canonical_allocation_type == "max"
                    else "canonical_dft_execution_snapshot_v1"
                )
                if (
                    selection_extension is None
                    or selection_extension.payload.get("snapshot_schema_version")
                    != expected_snapshot_schema
                    or selection_extension.payload.get("allocation_type")
                    != canonical_allocation_type
                ):
                    raise EvidenceContractError(
                        "canonical selection snapshot schema/allocation pairing is invalid"
                    )
                if canonical_allocation_type == "max" and (
                    selection_extension.payload.get("selector_schema_version")
                    != "max_selector_v1"
                    or selection_extension.payload.get("selector_method_name") != "Max"
                    or selection_extension.payload.get("dft_selected_slot_policy")
                    != "max_greedy"
                ):
                    raise EvidenceContractError(
                        "canonical Max selection identity is invalid"
                    )
            _insert_semantic_row(
                connection,
                "INSERT INTO batches VALUES (?, ?, ?, ?, ?)",
                (
                    record.selection_batch_id,
                    record.attempt_id,
                    record.call_index,
                    record.requested_parent_count,
                    record.sampling_count,
                ),
                f"selection batch position for {record.selection_batch_id!r}",
            )
        for record in reader.iter_states():
            register(RecordKind.STATE, record.state_id)
            _insert_semantic_row(
                connection,
                "INSERT INTO states VALUES (?, ?, ?, ?, ?, ?)",
                (
                    record.state_id,
                    record.historical_parent_state_id,
                    record.historical_depth,
                    record.origin_child_attempt_id,
                    record.origin_child_attempt_scope,
                    record.insertion_ordinal,
                ),
                f"state {record.state_id!r}",
            )
        for record in reader.iter_archive_memberships():
            register(RecordKind.ARCHIVE_MEMBERSHIP, record.archive_membership_id)
            _insert_semantic_row(
                connection,
                "INSERT INTO archive_memberships VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (
                    record.archive_membership_id,
                    record.attempt_id,
                    record.snapshot_id,
                    record.snapshot_phase,
                    record.state_id,
                    int(record.present),
                    record.archive_index_current,
                    record.retained_parent_state_id,
                    record.retained_depth,
                    (
                        int(record.retention_truncated)
                        if record.retention_truncated is not None
                        else None
                    ),
                ),
                f"archive membership {record.archive_membership_id!r}",
            )
        for record in reader.iter_candidate_snapshots():
            register(RecordKind.CANDIDATE_SNAPSHOT, record.candidate_snapshot_id)
            _insert_semantic_row(
                connection,
                "INSERT INTO candidates VALUES (?, ?, ?, ?, ?, ?)",
                (
                    record.candidate_snapshot_id,
                    record.selection_batch_id,
                    record.state_id,
                    record.archive_index,
                    record.quality_rank,
                    record.pool_rank,
                ),
                f"candidate snapshot position for {record.candidate_snapshot_id!r}",
            )
        for record in reader.iter_allocation_steps():
            register(RecordKind.ALLOCATION_STEP, record.allocation_step_id)
            extension_by_key = {
                (extension.extension_type, extension.schema_version): extension
                for extension in record.attestations
            }
            generic_extension = extension_by_key.get(
                ("canonical_dft.allocation_step", "v1")
            )
            max_extension = extension_by_key.get(
                ("canonical_dft.max_allocation_step", "v1")
            )
            if canonical_allocation_type == "max":
                if set(extension_by_key) != {
                    ("canonical_dft.allocation_step", "v1"),
                    ("canonical_dft.max_allocation_step", "v1"),
                }:
                    raise EvidenceContractError(
                        "canonical Max allocation-step extensions are invalid"
                    )
                if record.residual_before or record.residual_after:
                    raise EvidenceContractError(
                        "canonical Max cannot store covered state in residual fields"
                    )
                if generic_extension is None or set(generic_extension.payload) != {
                    "selected"
                } or not isinstance(generic_extension.payload["selected"], bool):
                    raise EvidenceContractError(
                        "canonical Max generic allocation attestation is invalid"
                    )
                if max_extension is None or set(max_extension.payload) != {
                    "state_semantics",
                    "covered_best_before",
                    "covered_best_after",
                } or max_extension.payload["state_semantics"] != "covered_best":
                    raise EvidenceContractError(
                        "canonical Max covered-best attestation is invalid"
                    )

                def parse_covered_best(field: str) -> Tuple[FeatureValue, ...]:
                    payload = max_extension.payload[field]
                    if not isinstance(payload, tuple):
                        raise EvidenceContractError(
                            f"canonical Max {field} must be an array"
                        )
                    parsed: list[FeatureValue] = []
                    for item in payload:
                        if not isinstance(item, Mapping) or set(item) != {
                            "feature_id",
                            "covered_best",
                        }:
                            raise EvidenceContractError(
                                f"canonical Max {field} row is invalid"
                            )
                        parsed.append(
                            FeatureValue(
                                item["feature_id"],
                                item["covered_best"],
                            )
                        )
                    feature_ids = [value.feature_id for value in parsed]
                    if len(feature_ids) != len(set(feature_ids)):
                        raise EvidenceContractError(
                            f"canonical Max {field} contains duplicate features"
                        )
                    return tuple(parsed)

                covered_before = parse_covered_best("covered_best_before")
                covered_after = parse_covered_best("covered_best_after")
                selected = generic_extension.payload["selected"]
                if selected != (record.slot_rank == 1):
                    raise EvidenceContractError(
                        "canonical Max selected attestation disagrees with slot rank"
                    )
                if selected:
                    if not covered_before or not covered_after:
                        raise EvidenceContractError(
                            "canonical Max winner lacks covered-best state"
                        )
                    if tuple(value.feature_id for value in covered_before) != tuple(
                        value.feature_id for value in covered_after
                    ) or any(
                        after.value < before.value
                        for before, after in zip(covered_before, covered_after)
                    ):
                        raise EvidenceContractError(
                            "canonical Max covered-best update is invalid"
                        )
                elif covered_before or covered_after:
                    raise EvidenceContractError(
                        "canonical Max non-winner contains covered-best state"
                    )
            elif max_extension is not None and not coverage:
                raise EvidenceContractError(
                    "non-Max allocator contains a canonical Max attestation"
                )
            _insert_semantic_row(
                connection,
                "INSERT INTO allocations VALUES (?, ?, ?, ?, ?)",
                (
                    record.allocation_step_id,
                    record.selection_batch_id,
                    record.slot,
                    record.candidate_snapshot_id,
                    record.slot_rank,
                ),
                f"allocation position for {record.allocation_step_id!r}",
            )
        for record in reader.iter_parent_selections():
            register(RecordKind.PARENT_SELECTION, record.parent_selection_id)
            _insert_semantic_row(
                connection,
                "INSERT INTO selections VALUES (?, ?, ?, ?)",
                (
                    record.parent_selection_id,
                    record.selection_batch_id,
                    record.slot,
                    record.candidate_snapshot_id,
                ),
                f"parent selection position for {record.parent_selection_id!r}",
            )
        for record in reader.iter_child_attempts():
            register(RecordKind.CHILD_ATTEMPT, record.child_attempt_id)
            _insert_semantic_row(
                connection,
                "INSERT INTO children VALUES (?, ?, ?, ?, ?, ?)",
                (
                    record.child_attempt_id,
                    record.attempt_id,
                    record.parent_selection_id,
                    record.parent_state_id,
                    record.generated_state_id,
                    record.expected_bundle_index,
                ),
                f"child attempt {record.child_attempt_id!r}",
            )
        for record in reader.iter_runtime_events():
            register(RecordKind.RUNTIME_EVENT, record.runtime_event_id)
            _insert_semantic_row(
                connection,
                "INSERT INTO events VALUES (?, ?, ?)",
                (record.runtime_event_id, record.attempt_id, record.event_index),
                f"runtime event position for {record.runtime_event_id!r}",
            )
            for role, references in (
                ("causal", record.causal_references),
                ("subject", record.subject_references),
            ):
                for reference in references:
                    _insert_semantic_row(
                        connection,
                        "INSERT INTO event_references VALUES (?, ?, ?, ?)",
                        (
                            record.runtime_event_id,
                            role,
                            reference.record_kind.value,
                            reference.record_id,
                        ),
                        f"runtime event reference for {record.runtime_event_id!r}",
                    )
        connection.commit()

        _require_empty_query(
            connection,
            "SELECT b.record_id, b.attempt_id FROM batches b "
            "LEFT JOIN attempts a ON a.record_id = b.attempt_id WHERE a.record_id IS NULL LIMIT 1",
            "selection batch references a missing attempt",
        )
        _require_empty_query(
            connection,
            "SELECT s.record_id, s.historical_parent_id FROM states s "
            "LEFT JOIN states p ON p.record_id = s.historical_parent_id "
            "WHERE s.historical_parent_id IS NOT NULL AND p.record_id IS NULL LIMIT 1",
            "state references a missing historical parent",
        )
        _require_empty_query(
            connection,
            "SELECT s.record_id, s.historical_depth, p.historical_depth FROM states s "
            "JOIN states p ON p.record_id = s.historical_parent_id "
            "WHERE s.historical_depth != p.historical_depth + 1 LIMIT 1",
            "historical lineage depth is inconsistent",
        )
        _require_empty_query(
            connection,
            "SELECT insertion_ordinal, COUNT(*) FROM states "
            "GROUP BY insertion_ordinal HAVING COUNT(*) != 1 LIMIT 1",
            "state insertion ordinals are not unique",
        )
        _require_empty_query(
            connection,
            "SELECT COUNT(*), MIN(insertion_ordinal), MAX(insertion_ordinal) "
            "FROM states HAVING COUNT(*) > 0 AND "
            "(MIN(insertion_ordinal) != 0 OR MAX(insertion_ordinal) != COUNT(*) - 1)",
            "state insertion ordinals are not dense",
        )
        _require_empty_query(
            connection,
            "SELECT s.record_id, s.insertion_ordinal, p.insertion_ordinal "
            "FROM states s JOIN states p ON p.record_id = s.historical_parent_id "
            "WHERE p.insertion_ordinal >= s.insertion_ordinal LIMIT 1",
            "historical parent insertion ordinal is not earlier than child",
        )
        _require_empty_query(
            connection,
            "SELECT record_id, snapshot_phase FROM archive_memberships "
            "WHERE snapshot_phase NOT IN ('selection_input', 'attempt_final') LIMIT 1",
            "archive membership has an unsupported snapshot phase",
        )
        _require_empty_query(
            connection,
            "SELECT m.record_id, m.attempt_id FROM archive_memberships m "
            "LEFT JOIN attempts a ON a.record_id = m.attempt_id "
            "WHERE a.record_id IS NULL LIMIT 1",
            "archive membership references a missing attempt",
        )
        _require_empty_query(
            connection,
            "SELECT m.record_id, m.state_id FROM archive_memberships m "
            "LEFT JOIN states s ON s.record_id = m.state_id "
            "WHERE s.record_id IS NULL LIMIT 1",
            "archive membership references a missing state",
        )
        _require_empty_query(
            connection,
            "SELECT snapshot_id FROM archive_memberships "
            "WHERE snapshot_phase = 'attempt_final' "
            "GROUP BY snapshot_phase HAVING COUNT(DISTINCT snapshot_id) != 1",
            "archive membership has multiple attempt-final snapshots",
        )
        _require_empty_query(
            connection,
            "SELECT state_id, COUNT(*) FROM archive_memberships "
            "WHERE snapshot_phase = 'attempt_final' GROUP BY state_id "
            "HAVING COUNT(*) != 1 LIMIT 1",
            "state has multiple attempt-final memberships",
        )
        _require_empty_query(
            connection,
            "SELECT m.record_id, m.snapshot_id FROM archive_memberships m "
            "LEFT JOIN batches b ON b.record_id = m.snapshot_id "
            "WHERE m.snapshot_phase = 'selection_input' "
            "AND (b.record_id IS NULL OR b.attempt_id != m.attempt_id) LIMIT 1",
            "selection-input membership references a missing selection batch",
        )
        _require_empty_query(
            connection,
            "SELECT record_id FROM archive_memberships "
            "WHERE snapshot_phase = 'selection_input' AND present != 1 LIMIT 1",
            "selection-input archive membership is absent",
        )
        _require_empty_query(
            connection,
            "SELECT m.record_id, m.snapshot_id, m.state_id "
            "FROM archive_memberships m LEFT JOIN candidates c "
            "ON c.batch_id = m.snapshot_id AND c.state_id = m.state_id "
            "WHERE m.snapshot_phase = 'selection_input' "
            "AND c.record_id IS NULL LIMIT 1",
            "selection-input archive membership lacks a candidate",
        )
        _require_empty_query(
            connection,
            "SELECT s.record_id FROM states s LEFT JOIN archive_memberships m "
            "ON m.state_id = s.record_id AND m.snapshot_phase = 'attempt_final' "
            "WHERE m.record_id IS NULL LIMIT 1",
            "state lacks an attempt-final archive membership",
        )
        _require_empty_query(
            connection,
            "SELECT m.record_id, m.retained_parent_id FROM archive_memberships m "
            "LEFT JOIN archive_memberships p ON p.snapshot_id = m.snapshot_id "
            "AND p.state_id = m.retained_parent_id "
            "WHERE m.present = 1 AND m.retained_parent_id IS NOT NULL "
            "AND (p.record_id IS NULL OR p.present != 1) LIMIT 1",
            "archive membership references an absent retained parent",
        )
        _require_empty_query(
            connection,
            "SELECT m.record_id, m.retained_depth, p.retained_depth "
            "FROM archive_memberships m JOIN archive_memberships p "
            "ON p.snapshot_id = m.snapshot_id "
            "AND p.state_id = m.retained_parent_id "
            "WHERE m.present = 1 AND m.retained_depth != p.retained_depth + 1 LIMIT 1",
            "archive membership retained depth is inconsistent",
        )
        _require_empty_query(
            connection,
            "SELECT m.record_id, m.retained_parent_id, s.historical_parent_id "
            "FROM archive_memberships m JOIN states s ON s.record_id = m.state_id "
            "WHERE m.present = 1 AND m.retained_parent_id IS NOT NULL "
            "AND m.retained_parent_id != s.historical_parent_id LIMIT 1",
            "archive membership retained lineage is not a historical suffix",
        )
        _require_empty_query(
            connection,
            "SELECT m.record_id, m.retention_truncated, "
            "m.retained_depth, s.historical_depth "
            "FROM archive_memberships m JOIN states s ON s.record_id = m.state_id "
            "WHERE m.present = 1 AND m.retention_truncated != "
            "CASE WHEN m.retained_depth != s.historical_depth THEN 1 ELSE 0 END "
            "LIMIT 1",
            "archive membership retention_truncated is inconsistent",
        )
        _require_empty_query(
            connection,
            "SELECT snapshot_id, COUNT(*), MIN(archive_index_current), "
            "MAX(archive_index_current) FROM archive_memberships "
            "WHERE present = 1 GROUP BY snapshot_id HAVING "
            "MIN(archive_index_current) != 0 OR "
            "MAX(archive_index_current) != COUNT(*) - 1 LIMIT 1",
            "archive membership indices are not dense",
        )
        _require_empty_query(
            connection,
            "SELECT s.record_id, s.origin_child_id FROM states s "
            "LEFT JOIN children c ON c.record_id = s.origin_child_id "
            "WHERE s.origin_child_scope = 'local_attempt' "
            "AND (s.origin_child_id IS NULL OR c.record_id IS NULL) LIMIT 1",
            "state references a missing origin child attempt",
        )
        _require_empty_query(
            connection,
            "SELECT c.record_id, c.batch_id FROM candidates c "
            "LEFT JOIN batches b ON b.record_id = c.batch_id WHERE b.record_id IS NULL LIMIT 1",
            "candidate snapshot references a missing selection batch",
        )
        _require_empty_query(
            connection,
            "SELECT c.record_id, c.state_id FROM candidates c "
            "LEFT JOIN states s ON s.record_id = c.state_id WHERE s.record_id IS NULL LIMIT 1",
            "candidate snapshot references a missing state",
        )
        _require_empty_query(
            connection,
            "SELECT c.record_id, c.state_id, c.batch_id FROM candidates c "
            "LEFT JOIN archive_memberships m ON m.state_id = c.state_id "
            "AND m.snapshot_id = c.batch_id "
            "WHERE m.record_id IS NULL OR m.present != 1 LIMIT 1",
            "candidate snapshot lacks selection-input archive membership",
        )
        _require_empty_query(
            connection,
            "SELECT c.record_id, c.archive_index, m.archive_index_current "
            "FROM candidates c JOIN archive_memberships m "
            "ON m.state_id = c.state_id AND m.snapshot_id = c.batch_id "
            "WHERE c.archive_index != m.archive_index_current LIMIT 1",
            "candidate archive index disagrees with selection-input membership",
        )
        if canonical_allocation_type is not None:
            _require_empty_query(
                connection,
                "SELECT b.record_id, b.requested_parent_count, COUNT(c.record_id), "
                "MIN(c.quality_rank), MAX(c.quality_rank) FROM batches b "
                "LEFT JOIN candidates c ON c.batch_id = b.record_id "
                "GROUP BY b.record_id HAVING COUNT(c.record_id) < b.requested_parent_count "
                "OR MIN(c.quality_rank) != 1 "
                "OR MAX(c.quality_rank) != COUNT(c.record_id) LIMIT 1",
                "canonical candidate source ranks are not dense or source is below K",
            )
            if canonical_pool_policy == "full_source":
                _require_empty_query(
                    connection,
                    "SELECT record_id, quality_rank, pool_rank FROM candidates "
                    "WHERE pool_rank IS NULL OR pool_rank != quality_rank LIMIT 1",
                    "canonical full-source pool does not contain every source candidate",
                )
            else:
                if canonical_pool_multiplier is None:
                    raise EvidenceContractError(
                        "canonical quality Top-M pool multiplier is missing"
                    )
                _require_empty_query(
                    connection,
                    "WITH source_counts AS ("
                    "SELECT b.record_id AS batch_id, "
                    "MIN(COUNT(c.record_id), "
                    f"b.requested_parent_count * {canonical_pool_multiplier}) AS pool_count "
                    "FROM batches b LEFT JOIN candidates c ON c.batch_id = b.record_id "
                    "GROUP BY b.record_id) "
                    "SELECT c.record_id, c.quality_rank, c.pool_rank, s.pool_count "
                    "FROM candidates c JOIN source_counts s ON s.batch_id = c.batch_id "
                    "WHERE (c.quality_rank <= s.pool_count "
                    "AND (c.pool_rank IS NULL OR c.pool_rank != c.quality_rank)) "
                    "OR (c.quality_rank > s.pool_count AND c.pool_rank IS NOT NULL) "
                    "LIMIT 1",
                    "canonical quality Top-M pool membership or rank is invalid",
                )
        _require_empty_query(
            connection,
            "SELECT a.record_id, a.batch_id FROM allocations a "
            "LEFT JOIN batches b ON b.record_id = a.batch_id WHERE b.record_id IS NULL LIMIT 1",
            "allocation step references a missing selection batch",
        )
        _require_empty_query(
            connection,
            "SELECT a.record_id, a.candidate_id FROM allocations a "
            "LEFT JOIN candidates c ON c.record_id = a.candidate_id "
            "WHERE c.record_id IS NULL OR c.batch_id != a.batch_id LIMIT 1",
            "allocation step references a missing or cross-batch candidate",
        )
        if canonical_allocation_type is not None:
            _require_empty_query(
                connection,
                "SELECT a.record_id, a.slot, b.requested_parent_count FROM allocations a "
                "JOIN batches b ON b.record_id = a.batch_id "
                "WHERE a.slot < 0 OR a.slot >= b.requested_parent_count LIMIT 1",
                "canonical allocation trace contains a slot outside K",
            )
            _require_empty_query(
                connection,
                "SELECT a.record_id, a.candidate_id FROM allocations a "
                "JOIN candidates c ON c.record_id = a.candidate_id "
                "WHERE c.pool_rank IS NULL LIMIT 1",
                "canonical allocation trace contains a candidate outside the pool",
            )
            if not compact_ranked:
                _require_empty_query(
                    connection,
                    "WITH pool_sizes AS ("
                    "SELECT batch_id, COUNT(*) AS pool_count FROM candidates "
                    "WHERE pool_rank IS NOT NULL GROUP BY batch_id) "
                    "SELECT a.batch_id, a.slot, COUNT(*), MIN(a.slot_rank), "
                    "MAX(a.slot_rank), p.pool_count FROM allocations a "
                    "JOIN pool_sizes p ON p.batch_id = a.batch_id "
                    "GROUP BY a.batch_id, a.slot "
                    "HAVING COUNT(*) != p.pool_count - a.slot "
                    "OR MIN(a.slot_rank) != 1 "
                    "OR MAX(a.slot_rank) != p.pool_count - a.slot LIMIT 1",
                    "canonical allocation slot trace is not the dense remaining pool",
                )
                _require_empty_query(
                    connection,
                    "WITH pool_sizes AS ("
                    "SELECT batch_id, COUNT(*) AS pool_count FROM candidates "
                    "WHERE pool_rank IS NOT NULL GROUP BY batch_id) "
                    "SELECT b.record_id, COUNT(a.record_id), b.requested_parent_count, "
                    "p.pool_count FROM batches b "
                    "JOIN pool_sizes p ON p.batch_id = b.record_id "
                    "LEFT JOIN allocations a ON a.batch_id = b.record_id "
                    "GROUP BY b.record_id "
                    "HAVING COUNT(a.record_id) != "
                    "b.requested_parent_count * p.pool_count "
                    "- b.requested_parent_count * (b.requested_parent_count - 1) / 2 "
                    "LIMIT 1",
                    "canonical allocation trace row count disagrees with K and pool size",
                )
            else:
                _validate_compact_ranked_allocations(connection, canonical_allocation_type)
            _require_empty_query(
                connection,
                "SELECT winner.batch_id, winner.candidate_id, winner.slot, later.slot "
                "FROM allocations winner JOIN allocations later "
                "ON later.batch_id = winner.batch_id "
                "AND later.candidate_id = winner.candidate_id "
                "WHERE winner.slot_rank = 1 AND later.slot > winner.slot LIMIT 1",
                "canonical allocation winner reappears in a later slot",
            )
        _require_empty_query(
            connection,
            "SELECT s.record_id, s.batch_id FROM selections s "
            "LEFT JOIN batches b ON b.record_id = s.batch_id WHERE b.record_id IS NULL LIMIT 1",
            "parent selection references a missing selection batch",
        )
        _require_empty_query(
            connection,
            "SELECT s.record_id, s.candidate_id FROM selections s "
            "LEFT JOIN candidates c ON c.record_id = s.candidate_id "
            "WHERE c.record_id IS NULL OR c.batch_id != s.batch_id LIMIT 1",
            "parent selection references a missing or cross-batch candidate",
        )
        _require_empty_query(
            connection,
            "SELECT s.record_id, s.candidate_id FROM selections s "
            "LEFT JOIN allocations a ON a.batch_id = s.batch_id "
            "AND a.slot = s.slot AND a.candidate_id = s.candidate_id "
            "WHERE a.record_id IS NULL OR a.slot_rank != 1 LIMIT 1",
            "parent selection is not attested as the slot winner",
        )
        _require_empty_query(
            connection,
            "SELECT c.record_id, c.attempt_id FROM children c "
            "LEFT JOIN attempts a ON a.record_id = c.attempt_id WHERE a.record_id IS NULL LIMIT 1",
            "child attempt references a missing attempt",
        )
        _require_empty_query(
            connection,
            "SELECT c.record_id, c.selection_id FROM children c "
            "LEFT JOIN selections s ON s.record_id = c.selection_id "
            "WHERE c.selection_id IS NOT NULL AND s.record_id IS NULL LIMIT 1",
            "child attempt references a missing parent selection",
        )
        _require_empty_query(
            connection,
            "SELECT c.record_id, c.parent_state_id FROM children c "
            "LEFT JOIN states s ON s.record_id = c.parent_state_id "
            "WHERE c.parent_state_id IS NOT NULL AND s.record_id IS NULL LIMIT 1",
            "child attempt references a missing parent state",
        )
        _require_empty_query(
            connection,
            "SELECT c.record_id, c.generated_state_id FROM children c "
            "LEFT JOIN states s ON s.record_id = c.generated_state_id "
            "WHERE c.generated_state_id IS NOT NULL AND s.record_id IS NULL LIMIT 1",
            "child attempt references a missing generated state",
        )
        _require_empty_query(
            connection,
            "SELECT ch.record_id, ch.parent_state_id, candidate.state_id FROM children ch "
            "JOIN selections selected ON selected.record_id = ch.selection_id "
            "JOIN candidates candidate ON candidate.record_id = selected.candidate_id "
            "WHERE ch.parent_state_id IS NOT NULL AND ch.parent_state_id != candidate.state_id LIMIT 1",
            "child parent state disagrees with its parent selection",
        )
        _require_empty_query(
            connection,
            "SELECT ch.record_id, ch.attempt_id, b.attempt_id FROM children ch "
            "JOIN selections selected ON selected.record_id = ch.selection_id "
            "JOIN batches b ON b.record_id = selected.batch_id "
            "WHERE ch.attempt_id != b.attempt_id LIMIT 1",
            "child attempt disagrees with its selection batch attempt",
        )
        if canonical_puct_parent_selector is None and canonical_allocation_type != "ranked_greedy_hard_lineage":
            _require_empty_query(
                connection,
                "SELECT b.record_id, b.requested_parent_count, COUNT(selected.record_id), "
                "MIN(selected.slot), MAX(selected.slot) FROM batches b "
                "LEFT JOIN selections selected ON selected.batch_id = b.record_id "
                "GROUP BY b.record_id "
                "HAVING COUNT(selected.record_id) != b.requested_parent_count "
                "OR MIN(selected.slot) != 0 "
                "OR MAX(selected.slot) != b.requested_parent_count - 1 LIMIT 1",
                "selection batch does not contain the requested dense parent slots",
            )
        else:
            _require_empty_query(
                connection,
                "SELECT b.record_id, COUNT(selected.record_id), MIN(selected.slot), "
                "MAX(selected.slot) FROM batches b "
                "LEFT JOIN selections selected ON selected.batch_id = b.record_id "
                "GROUP BY b.record_id HAVING COUNT(selected.record_id) > 0 AND "
                "(MIN(selected.slot) != 0 OR "
                "MAX(selected.slot) != COUNT(selected.record_id) - 1) LIMIT 1",
                "canonical PUCT selection slots are not dense actual winners",
            )
        _require_empty_query(
            connection,
            "SELECT ch.record_id, ch.expected_bundle_index, b.sampling_count "
            "FROM children ch "
            "JOIN selections selected ON selected.record_id = ch.selection_id "
            "JOIN batches b ON b.record_id = selected.batch_id "
            "WHERE ch.expected_bundle_index IS NULL "
            "OR ch.expected_bundle_index < 0 "
            "OR ch.expected_bundle_index >= b.sampling_count LIMIT 1",
            "selection-linked child has an invalid expected bundle index",
        )
        if canonical_puct_parent_selector is not None:
            _require_empty_query(
                connection,
                "SELECT record_id FROM children WHERE selection_id IS NULL LIMIT 1",
                "canonical PUCT child attempt is not linked to an actual winner",
            )
        _require_empty_query(
            connection,
            "SELECT selected.record_id, b.sampling_count, COUNT(ch.record_id), "
            "MIN(ch.expected_bundle_index), MAX(ch.expected_bundle_index) "
            "FROM selections selected "
            "JOIN batches b ON b.record_id = selected.batch_id "
            "LEFT JOIN children ch ON ch.selection_id = selected.record_id "
            "GROUP BY selected.record_id "
            "HAVING COUNT(ch.record_id) != b.sampling_count "
            "OR MIN(ch.expected_bundle_index) != 0 "
            "OR MAX(ch.expected_bundle_index) != b.sampling_count - 1 LIMIT 1",
            "parent selection does not contain a dense complete child bundle",
        )
        _require_empty_query(
            connection,
            "SELECT e.record_id, e.attempt_id FROM events e "
            "LEFT JOIN attempts a ON a.record_id = e.attempt_id WHERE a.record_id IS NULL LIMIT 1",
            "runtime event references a missing attempt",
        )
        _require_empty_query(
            connection,
            "SELECT r.event_id, r.reference_kind, r.reference_id FROM event_references r "
            "LEFT JOIN ids i ON i.kind = r.reference_kind AND i.record_id = r.reference_id "
            "WHERE i.record_id IS NULL LIMIT 1",
            "runtime event contains an orphan reference",
        )
    finally:
        if connection is not None:
            connection.close()
        try:
            database_path.unlink()
        except FileNotFoundError:
            pass


__all__ = [
    "ARTIFACT_KIND",
    "DEFAULT_COMPRESSION_LEVEL",
    "DEFAULT_MAX_RECORD_BYTES",
    "SCHEMA_VERSION",
    "AllocationStepEvidence",
    "ArchiveMembershipEvidence",
    "AttemptEvidence",
    "CandidateSnapshotEvidence",
    "ChildAttemptEvidence",
    "ComponentKind",
    "EvidenceContractError",
    "EvidenceManifest",
    "EvidenceRecord",
    "EvidenceReference",
    "EvidenceStatus",
    "ExecutionEvidenceReader",
    "ExecutionEvidenceSink",
    "ExecutionEvidenceWriter",
    "FeatureValue",
    "ImmutableStateEvidence",
    "NullExecutionEvidenceSink",
    "ParentSelectionEvidence",
    "RecordKind",
    "RunEvidence",
    "RuntimeEventEvidence",
    "SelectionBatchEvidence",
    "STATE_EVIDENCE_CONTRACT_EXTENSION_TYPE",
    "STATE_EVIDENCE_CONTRACT_VERSION",
    "StateRole",
    "StrategyComponent",
    "TableIntegrity",
    "TypedExtension",
]
