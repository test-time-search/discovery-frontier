"""Streaming canonical adapter for ``execution_evidence_v2`` artifacts.

The producer contract deliberately stores method-neutral facts and actual
execution attestation in separate record families.  This module mirrors that
boundary without interpreting DFT formulas or typed extension payloads.  Each
``iter_*`` method maps one reader row at a time and therefore never loads a
whole run (or even a whole per-rollout artifact) into Python memory.
"""

from __future__ import annotations

from collections.abc import Iterator, Mapping
from dataclasses import dataclass
from pathlib import Path
import sys
from typing import Any


REPO_ROOT = Path(__file__).resolve().parents[2]
ADAPTED_ROOT = REPO_ROOT / "openevolve_adapted"
if str(ADAPTED_ROOT) not in sys.path:
    sys.path.insert(0, str(ADAPTED_ROOT))

from tools.tt_canonical_selector.common import CanonicalSelectorError


EXECUTION_EVIDENCE_V2_SCHEMA_VERSION = "execution_evidence_v2"
EXECUTION_EVIDENCE_ARTIFACT_KIND = "execution_evidence"


class ExecutionEvidenceAdapterError(CanonicalSelectorError):
    """A typed v2 reader cannot be exposed as canonical evidence."""


@dataclass(frozen=True)
class CanonicalTypedExtension:
    extension_type: str
    schema_version: str
    payload: Mapping[str, Any]


@dataclass(frozen=True)
class CanonicalStrategyComponent:
    kind: str
    component_id: str
    version: str
    configuration: Mapping[str, Any]
    extensions: tuple[CanonicalTypedExtension, ...]


@dataclass(frozen=True)
class CanonicalRunProvenance:
    source_root: Path
    source_schema_version: str
    source_artifact_kind: str
    evidence_status: str
    incomplete_reason: str | None
    run_id: str
    task_id: str
    total_rollouts: int
    components: tuple[CanonicalStrategyComponent, ...]
    configuration: Mapping[str, Any]
    provenance: Mapping[str, Any]
    started_at_unix_s: float | None
    extensions: tuple[CanonicalTypedExtension, ...]


@dataclass(frozen=True)
class CanonicalFeatureValue:
    feature_id: str
    value: float


@dataclass(frozen=True)
class CanonicalEvidenceReference:
    record_kind: str
    record_id: str


@dataclass(frozen=True)
class CanonicalAttemptFact:
    attempt_id: str
    rollout_id: int
    attempt_index: int
    invocation_id: str
    extensions: tuple[CanonicalTypedExtension, ...]


@dataclass(frozen=True)
class CanonicalSelectionBatchFact:
    selection_batch_id: str
    attempt_id: str
    call_index: int
    requested_parent_count: int
    sampling_count: int
    attestations: tuple[CanonicalTypedExtension, ...]


@dataclass(frozen=True)
class CanonicalStateFact:
    state_id: str
    role: str
    historical_parent_state_id: str | None
    historical_depth: int
    historical_path_source: str
    origin_child_attempt_id: str | None
    origin_child_attempt_scope: str
    insertion_ordinal: int
    state_contract_version: str
    extensions: tuple[CanonicalTypedExtension, ...]


@dataclass(frozen=True)
class CanonicalArchiveMembershipFact:
    archive_membership_id: str
    attempt_id: str
    snapshot_id: str
    snapshot_phase: str
    state_id: str
    present: bool
    archive_index_current: int | None
    retained_parent_state_id: str | None
    retained_depth: int | None
    retained_path_source: str | None
    retention_truncated: bool | None
    extensions: tuple[CanonicalTypedExtension, ...]


@dataclass(frozen=True)
class CanonicalChildAttemptFact:
    child_attempt_id: str
    attempt_id: str
    parent_selection_id: str | None
    parent_state_id: str | None
    expected_bundle_index: int | None
    generated_state_id: str | None
    reward: float | None
    objective_value: float | None
    correctness: bool | None
    evaluation_status: str
    infrastructure_status: str
    extensions: tuple[CanonicalTypedExtension, ...]


@dataclass(frozen=True)
class CanonicalRuntimeEventFact:
    runtime_event_id: str
    attempt_id: str
    event_index: int
    event_type: str
    event_version: str
    occurred_at_unix_s: float | None
    causal_references: tuple[CanonicalEvidenceReference, ...]
    subject_references: tuple[CanonicalEvidenceReference, ...]
    payload: Mapping[str, Any]
    extensions: tuple[CanonicalTypedExtension, ...]


@dataclass(frozen=True)
class CanonicalCandidateAttestation:
    candidate_snapshot_id: str
    selection_batch_id: str
    state_id: str
    archive_index: int
    state_value: float | None
    ranking_depth: int
    quality_score: float
    quality_rank: int
    pool_rank: int | None
    quality_tie_group_size: int
    prior_score: float | None
    allocation_features: tuple[CanonicalFeatureValue, ...]
    attestations: tuple[CanonicalTypedExtension, ...]


@dataclass(frozen=True)
class CanonicalAllocationAttestation:
    allocation_step_id: str
    selection_batch_id: str
    slot: int
    candidate_snapshot_id: str
    marginal_gain: float | None
    allocation_score: float
    slot_rank: int
    residual_before: tuple[CanonicalFeatureValue, ...]
    residual_after: tuple[CanonicalFeatureValue, ...]
    attestations: tuple[CanonicalTypedExtension, ...]


@dataclass(frozen=True)
class CanonicalParentSelectionAttestation:
    parent_selection_id: str
    selection_batch_id: str
    slot: int
    candidate_snapshot_id: str
    selection_status: str
    selection_status_reason: str | None
    extensions: tuple[CanonicalTypedExtension, ...]


def _enum_value(value: Any, *, field: str) -> str:
    result = getattr(value, "value", value)
    if not isinstance(result, str) or not result:
        raise ExecutionEvidenceAdapterError(f"{field} is not a stable string")
    return result


def _extensions(values: Any) -> tuple[CanonicalTypedExtension, ...]:
    return tuple(
        CanonicalTypedExtension(
            extension_type=item.extension_type,
            schema_version=item.schema_version,
            # The producer reader has already recursively frozen and validated
            # this JSON value.  Keeping the same object preserves it verbatim.
            payload=item.payload,
        )
        for item in values
    )


def _features(values: Any) -> tuple[CanonicalFeatureValue, ...]:
    return tuple(CanonicalFeatureValue(item.feature_id, float(item.value)) for item in values)


def _references(values: Any) -> tuple[CanonicalEvidenceReference, ...]:
    return tuple(
        CanonicalEvidenceReference(
            record_kind=_enum_value(item.record_kind, field="reference.record_kind"),
            record_id=item.record_id,
        )
        for item in values
    )


class ExecutionEvidenceV2Adapter:
    """Streaming canonical view over a validated ``ExecutionEvidenceReader``."""

    def __init__(self, reader: Any) -> None:
        manifest = getattr(reader, "manifest", None)
        if manifest is None:
            raise ExecutionEvidenceAdapterError("reader has no evidence manifest")
        schema = getattr(manifest, "schema_version", None)
        kind = getattr(manifest, "artifact_kind", None)
        if schema != EXECUTION_EVIDENCE_V2_SCHEMA_VERSION or kind != EXECUTION_EVIDENCE_ARTIFACT_KIND:
            raise ExecutionEvidenceAdapterError(
                f"unsupported execution evidence contract {(schema, kind)!r}"
            )
        self._reader = reader
        self.payload_count = len(manifest.tables)
        run = manifest.run
        self.run_provenance = CanonicalRunProvenance(
            source_root=Path(reader.root).resolve(),
            source_schema_version=schema,
            source_artifact_kind=kind,
            evidence_status=_enum_value(manifest.status, field="manifest.status"),
            incomplete_reason=manifest.incomplete_reason,
            run_id=run.run_id,
            task_id=run.task_id,
            total_rollouts=run.total_rollouts,
            components=tuple(
                CanonicalStrategyComponent(
                    kind=_enum_value(component.kind, field="component.kind"),
                    component_id=component.component_id,
                    version=component.version,
                    configuration=component.configuration,
                    extensions=_extensions(component.extensions),
                )
                for component in run.components
            ),
            configuration=run.configuration,
            provenance=run.provenance,
            started_at_unix_s=run.started_at_unix_s,
            extensions=_extensions(run.extensions),
        )

    @classmethod
    def from_path(
        cls,
        root: Path,
        *,
        require_complete: bool = True,
        verify_integrity: bool = True,
        validate_semantics: bool = True,
        semantic_validation_spool_dir: Path | None = None,
    ) -> ExecutionEvidenceV2Adapter:
        # Lazy import keeps legacy raw adapters usable in environments that do
        # not import the producer package until a v2 artifact is requested.
        from openevolve.evolving_gym.execution_evidence import ExecutionEvidenceReader

        return cls(
            ExecutionEvidenceReader(
                root,
                require_complete=require_complete,
                verify_integrity=verify_integrity,
                validate_semantics=validate_semantics,
                semantic_validation_spool_dir=semantic_validation_spool_dir,
            )
        )

    def iter_attempt_facts(self) -> Iterator[CanonicalAttemptFact]:
        for row in self._reader.iter_attempts():
            yield CanonicalAttemptFact(
                row.attempt_id,
                row.rollout_id,
                row.attempt_index,
                row.invocation_id,
                _extensions(row.extensions),
            )

    def iter_selection_batch_facts(self) -> Iterator[CanonicalSelectionBatchFact]:
        for row in self._reader.iter_selection_batches():
            yield CanonicalSelectionBatchFact(
                row.selection_batch_id,
                row.attempt_id,
                row.call_index,
                row.requested_parent_count,
                row.sampling_count,
                _extensions(row.attestations),
            )

    def iter_state_facts(self) -> Iterator[CanonicalStateFact]:
        for row in self._reader.iter_states():
            yield CanonicalStateFact(
                state_id=row.state_id,
                role=_enum_value(row.role, field="state.role"),
                historical_parent_state_id=row.historical_parent_state_id,
                historical_depth=row.historical_depth,
                historical_path_source=row.historical_path_source,
                origin_child_attempt_id=row.origin_child_attempt_id,
                origin_child_attempt_scope=row.origin_child_attempt_scope,
                insertion_ordinal=row.insertion_ordinal,
                state_contract_version="immutable_v2",
                extensions=_extensions(row.extensions),
            )

    def iter_archive_membership_facts(
        self,
    ) -> Iterator[CanonicalArchiveMembershipFact]:
        for row in self._reader.iter_archive_memberships():
            yield CanonicalArchiveMembershipFact(
                archive_membership_id=row.archive_membership_id,
                attempt_id=row.attempt_id,
                snapshot_id=row.snapshot_id,
                snapshot_phase=row.snapshot_phase,
                state_id=row.state_id,
                present=row.present,
                archive_index_current=row.archive_index_current,
                retained_parent_state_id=row.retained_parent_state_id,
                retained_depth=row.retained_depth,
                retained_path_source=row.retained_path_source,
                retention_truncated=row.retention_truncated,
                extensions=_extensions(row.extensions),
            )

    def iter_child_facts(self) -> Iterator[CanonicalChildAttemptFact]:
        for row in self._reader.iter_child_attempts():
            yield CanonicalChildAttemptFact(
                child_attempt_id=row.child_attempt_id,
                attempt_id=row.attempt_id,
                parent_selection_id=row.parent_selection_id,
                parent_state_id=row.parent_state_id,
                expected_bundle_index=row.expected_bundle_index,
                generated_state_id=row.generated_state_id,
                reward=row.reward,
                objective_value=row.objective_value,
                correctness=row.correctness,
                evaluation_status=row.evaluation_status,
                infrastructure_status=row.infrastructure_status,
                extensions=_extensions(row.extensions),
            )

    def iter_event_facts(self) -> Iterator[CanonicalRuntimeEventFact]:
        for row in self._reader.iter_runtime_events():
            yield CanonicalRuntimeEventFact(
                runtime_event_id=row.runtime_event_id,
                attempt_id=row.attempt_id,
                event_index=row.event_index,
                event_type=row.event_type,
                event_version=row.event_version,
                occurred_at_unix_s=row.occurred_at_unix_s,
                causal_references=_references(row.causal_references),
                subject_references=_references(row.subject_references),
                payload=row.payload,
                extensions=_extensions(row.extensions),
            )

    def iter_candidate_attestations(self) -> Iterator[CanonicalCandidateAttestation]:
        for row in self._reader.iter_candidate_snapshots():
            yield CanonicalCandidateAttestation(
                candidate_snapshot_id=row.candidate_snapshot_id,
                selection_batch_id=row.selection_batch_id,
                state_id=row.state_id,
                archive_index=row.archive_index,
                state_value=row.state_value,
                ranking_depth=row.ranking_depth,
                quality_score=row.quality_score,
                quality_rank=row.quality_rank,
                pool_rank=row.pool_rank,
                quality_tie_group_size=row.quality_tie_group_size,
                prior_score=row.prior_score,
                allocation_features=_features(row.allocation_features),
                attestations=_extensions(row.attestations),
            )

    def iter_allocation_attestations(self) -> Iterator[CanonicalAllocationAttestation]:
        for row in self._reader.iter_allocation_steps():
            yield CanonicalAllocationAttestation(
                allocation_step_id=row.allocation_step_id,
                selection_batch_id=row.selection_batch_id,
                slot=row.slot,
                candidate_snapshot_id=row.candidate_snapshot_id,
                marginal_gain=row.marginal_gain,
                allocation_score=row.allocation_score,
                slot_rank=row.slot_rank,
                residual_before=_features(row.residual_before),
                residual_after=_features(row.residual_after),
                attestations=_extensions(row.attestations),
            )

    def iter_parent_selection_attestations(
        self,
    ) -> Iterator[CanonicalParentSelectionAttestation]:
        for row in self._reader.iter_parent_selections():
            yield CanonicalParentSelectionAttestation(
                parent_selection_id=row.parent_selection_id,
                selection_batch_id=row.selection_batch_id,
                slot=row.slot,
                candidate_snapshot_id=row.candidate_snapshot_id,
                selection_status=row.selection_status,
                selection_status_reason=row.selection_status_reason,
                extensions=_extensions(row.extensions),
            )


__all__ = [
    "EXECUTION_EVIDENCE_ARTIFACT_KIND",
    "EXECUTION_EVIDENCE_V2_SCHEMA_VERSION",
    "CanonicalAllocationAttestation",
    "CanonicalArchiveMembershipFact",
    "CanonicalAttemptFact",
    "CanonicalCandidateAttestation",
    "CanonicalChildAttemptFact",
    "CanonicalEvidenceReference",
    "CanonicalFeatureValue",
    "CanonicalParentSelectionAttestation",
    "CanonicalRunProvenance",
    "CanonicalRuntimeEventFact",
    "CanonicalSelectionBatchFact",
    "CanonicalStateFact",
    "CanonicalStrategyComponent",
    "CanonicalTypedExtension",
    "ExecutionEvidenceAdapterError",
    "ExecutionEvidenceV2Adapter",
]
