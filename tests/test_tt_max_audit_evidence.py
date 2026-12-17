from __future__ import annotations

import sys
import threading
from pathlib import Path

import pytest


REPO_ROOT = Path(__file__).resolve().parents[1]
ADAPTED_ROOT = REPO_ROOT / "openevolve_adapted"
if str(ADAPTED_ROOT) not in sys.path:
    sys.path.insert(0, str(ADAPTED_ROOT))

from openevolve.evolving_gym.execution_evidence import (  # noqa: E402
    AllocationStepEvidence,
    ArchiveMembershipEvidence,
    AttemptEvidence,
    CandidateSnapshotEvidence,
    ChildAttemptEvidence,
    ComponentKind,
    EvidenceContractError,
    ExecutionEvidenceReader,
    ExecutionEvidenceWriter,
    FeatureValue,
    ImmutableStateEvidence,
    ParentSelectionEvidence,
    SelectionBatchEvidence,
    StateRole,
    TypedExtension,
)
from openevolve.evolving_gym.tt_execution_evidence import (  # noqa: E402
    TTExecutionEvidenceV2Attempt,
    build_canonical_dft_run_evidence,
)


def _build_max_run(**overrides: object):
    arguments = {
        "run_id": "run-max",
        "task_id": "task",
        "total_rollouts": 50,
        "allocation_type": "max",
        "dft_r_target": 64,
        "parent_batch_size": 1,
        "frontier_prior_c": 0.5,
        "lc_lambda": None,
        "lambda_policy_json": '{"type":"centered_sigmoid_v1"}',
        "family": "erdos",
        "profile": "erdos_min_overlap",
        "target_metric": "raw_score",
        "raw_score_source": "evaluator.raw_score",
        "optimize_direction": "minimize",
        "baseline_semantics": "tt_discover_sampler_equivalent",
        "model": "model",
        "provenance": {},
    }
    arguments.update(overrides)
    return build_canonical_dft_run_evidence(**arguments)


def test_max_run_identity_is_explicit_and_scalar_lambda_is_rejected() -> None:
    run = _build_max_run()
    allocator = next(
        component
        for component in run.components
        if component.kind is ComponentKind.ALLOCATOR
    )
    assert allocator.component_id == "canonical_dft.shared_root_max"
    assert allocator.version == "v1"
    pool = next(
        component
        for component in run.components
        if component.kind is ComponentKind.POOL_POLICY
    )
    assert pool.component_id == "canonical_dft.full_source"
    assert dict(pool.configuration) == {"candidate_pool_policy": "full_source"}

    with pytest.raises(EvidenceContractError, match="rejects scalar lambda"):
        _build_max_run(lc_lambda=0.5)
    with pytest.raises(EvidenceContractError, match="unsupported canonical DFT"):
        _build_max_run(allocation_type="continuous_lineage_max")


def test_full_source_run_identity_is_explicit_and_pool_controls_are_rejected() -> None:
    run = _build_max_run()
    pool = next(
        component
        for component in run.components
        if component.kind is ComponentKind.POOL_POLICY
    )

    assert pool.component_id == "canonical_dft.full_source"
    assert pool.version == "v2"
    assert dict(pool.configuration) == {"candidate_pool_policy": "full_source"}
    assert "candidate_pool_policy" not in run.configuration

    with pytest.raises(TypeError, match="candidate_pool_policy"):
        _build_max_run(candidate_pool_policy="quality_ranked_topM")
    with pytest.raises(TypeError, match="candidate_pool_multiplier"):
        _build_max_run(candidate_pool_multiplier=8)


def test_complete_max_execution_evidence_verifies_snapshot_and_extension(
    tmp_path: Path,
) -> None:
    root = tmp_path / "max-evidence"
    run = _build_max_run(total_rollouts=2)
    writer = ExecutionEvidenceWriter(root, run)
    writer.write(AttemptEvidence("attempt", 0, 0, "invocation"))
    writer.write(
        SelectionBatchEvidence(
            "batch",
            "attempt",
            0,
            1,
            1,
            (
                TypedExtension(
                    "canonical_dft.selection_batch",
                    "v1",
                    {
                        "snapshot_schema_version": "canonical_dft_execution_snapshot_v2",
                        "allocation_type": "max",
                        "selector_schema_version": "max_selector_v1",
                        "selector_method_name": "Max",
                        "dft_selected_slot_policy": "max_greedy",
                    },
                ),
            ),
        )
    )
    writer.write(
        ImmutableStateEvidence(
            state_id="seed",
            role=StateRole.BOOTSTRAP,
            historical_parent_state_id=None,
            historical_depth=0,
            historical_path_source="runtime.initial",
            origin_child_attempt_id=None,
            origin_child_attempt_scope="unavailable",
            insertion_ordinal=0,
        )
    )
    for membership_id, snapshot_id, phase in (
        ("membership-input", "batch", "selection_input"),
        ("membership-final", "attempt-final", "attempt_final"),
    ):
        writer.write(
            ArchiveMembershipEvidence(
                archive_membership_id=membership_id,
                attempt_id="attempt",
                snapshot_id=snapshot_id,
                snapshot_phase=phase,
                state_id="seed",
                present=True,
                archive_index_current=0,
                retained_parent_state_id=None,
                retained_depth=0,
                retained_path_source="runtime.archive_snapshot",
                retention_truncated=False,
            )
        )
    writer.write(
        CandidateSnapshotEvidence(
            candidate_snapshot_id="candidate",
            selection_batch_id="batch",
            state_id="seed",
            archive_index=0,
            state_value=1.0,
            ranking_depth=0,
            quality_score=0.8,
            quality_rank=1,
            pool_rank=1,
            quality_tie_group_size=1,
            prior_score=1.0,
            allocation_features=(FeatureValue("__tt_problem_root__", 1.0),),
        )
    )
    writer.write(
        AllocationStepEvidence(
            allocation_step_id="allocation",
            selection_batch_id="batch",
            slot=0,
            candidate_snapshot_id="candidate",
            marginal_gain=0.8,
            allocation_score=0.8,
            slot_rank=1,
            attestations=(
                TypedExtension(
                    "canonical_dft.allocation_step",
                    "v1",
                    {"selected": True},
                ),
                TypedExtension(
                    "canonical_dft.max_allocation_step",
                    "v1",
                    {
                        "state_semantics": "covered_best",
                        "covered_best_before": [
                            {
                                "feature_id": "__tt_problem_root__",
                                "covered_best": 0.0,
                            }
                        ],
                        "covered_best_after": [
                            {
                                "feature_id": "__tt_problem_root__",
                                "covered_best": 0.8,
                            }
                        ],
                    },
                ),
            ),
        )
    )
    writer.write(
        ParentSelectionEvidence(
            parent_selection_id="selection",
            selection_batch_id="batch",
            slot=0,
            candidate_snapshot_id="candidate",
            selection_status="realized",
            selection_status_reason=None,
        )
    )
    writer.write(
        ChildAttemptEvidence(
            child_attempt_id="child",
            attempt_id="attempt",
            parent_selection_id="selection",
            parent_state_id="seed",
            expected_bundle_index=0,
            generated_state_id=None,
            reward=None,
            objective_value=None,
            correctness=None,
            evaluation_status="failed",
            infrastructure_status="complete",
        )
    )
    writer.complete()

    reader = ExecutionEvidenceReader(root)
    reader.verify()
    reader.validate_semantics()
    step = next(reader.iter_allocation_steps())
    assert step.residual_before == ()
    assert step.attestations[1].payload["state_semantics"] == "covered_best"


class _CollectingWriter:
    def __init__(self) -> None:
        self.records: list[object] = []

    def write(self, record: object) -> None:
        self.records.append(record)


def _adapter_shell() -> TTExecutionEvidenceV2Attempt:
    attempt = object.__new__(TTExecutionEvidenceV2Attempt)
    attempt._lock = threading.RLock()
    attempt.allocation_type = "max"
    attempt.attempt_id = "attempt"
    attempt.expected_rollouts_per_parent = 1
    attempt.requested_parent_batch_size = 1
    attempt._selection_batch_ids = set()
    attempt.selector_family = "canonical_dft"
    attempt.history_observation_policy = "retain_completed_observations_v1"
    attempt._candidate_ids = {}
    attempt._pending_selections = {}
    attempt.writer = _CollectingWriter()
    attempt.sync_states = lambda _rows: None
    attempt._record_archive_memberships = lambda **_kwargs: None
    return attempt


def _compact_max_snapshot(schema: str = "canonical_dft_execution_snapshot_v2") -> dict[str, object]:
    return {
        "snapshot_schema_version": schema,
        "strategy_attestation": {
            "snapshot_schema_version": schema,
            "allocation_type": "max",
            "selector_schema_version": "max_selector_v1",
            "selector_method_name": "Max",
            "dft_selected_slot_policy": "max_greedy",
            "history_observation_policy": "retain_completed_observations_v1",
        },
        "candidate_snapshots": [
            {
                "state_id": "candidate",
                "archive_index": 0,
                "state_value": 1.0,
                "ranking_depth": 1,
                "quality_score": 0.8,
                "quality_rank": 1,
                "pool_rank": 1,
                "quality_tie_group_size": 1,
                "prior_score": 1.0,
                "allocation_features": [
                    {"feature_id": "__tt_problem_root__", "weight": 1.0}
                ],
            }
        ],
        "allocation_steps": [
            {
                "state_id": "candidate",
                "slot": 0,
                "slot_rank": 1,
                "selected": True,
                "marginal_gain": 0.8,
                "allocation_score": 0.8,
                "covered_best_before": [
                    {"feature_id": "__tt_problem_root__", "covered_best": 0.0}
                ],
                "covered_best_after": [
                    {"feature_id": "__tt_problem_root__", "covered_best": 0.8}
                ],
            }
        ],
        "parent_selections": [],
    }


def test_max_snapshot_v2_emits_typed_covered_best_and_empty_core_residual() -> None:
    attempt = _adapter_shell()
    attempt.record_selection(
        execution_context={
            "selection_batch_id": "batch",
            "selection_call_index": 0,
            "requested_parent_batch_size": 1,
            "expected_rollouts_per_parent": 1,
        },
        snapshot=_compact_max_snapshot(),
        state_rows=[],
    )

    step = next(
        record
        for record in attempt.writer.records
        if isinstance(record, AllocationStepEvidence)
    )
    assert step.residual_before == ()
    assert step.residual_after == ()
    assert [
        (extension.extension_type, extension.schema_version)
        for extension in step.attestations
    ] == [
        ("canonical_dft.allocation_step", "v1"),
        ("canonical_dft.max_allocation_step", "v1"),
    ]
    max_payload = step.attestations[1].payload
    assert max_payload["state_semantics"] == "covered_best"
    assert max_payload["covered_best_before"][0]["covered_best"] == 0.0
    assert max_payload["covered_best_after"][0]["covered_best"] == 0.8
    batch = next(
        record
        for record in attempt.writer.records
        if isinstance(record, SelectionBatchEvidence)
    )
    assert batch.attestations[0].payload["selector_schema_version"] == (
        "max_selector_v1"
    )


def test_max_snapshot_rejects_v1_and_nonwinner_state() -> None:
    attempt = _adapter_shell()
    with pytest.raises(EvidenceContractError, match="schema/allocation pairing"):
        attempt.record_selection(
            execution_context={
                "selection_batch_id": "batch",
                "selection_call_index": 0,
                "requested_parent_batch_size": 1,
                "expected_rollouts_per_parent": 1,
            },
            snapshot=_compact_max_snapshot("canonical_dft_execution_snapshot_v1"),
            state_rows=[],
        )

    attempt = _adapter_shell()
    snapshot = _compact_max_snapshot()
    snapshot["allocation_steps"][0]["selected"] = False
    with pytest.raises(EvidenceContractError, match="non-winning"):
        attempt.record_selection(
            execution_context={
                "selection_batch_id": "batch",
                "selection_call_index": 0,
                "requested_parent_batch_size": 1,
                "expected_rollouts_per_parent": 1,
            },
            snapshot=snapshot,
            state_rows=[],
        )


@pytest.mark.parametrize("allocation_type", ["max", "ranked_topk", "ranked_greedy_hard_lineage"])
@pytest.mark.parametrize("field", ["residual_before", "residual_after"])
def test_current_allocation_writer_rejects_compact_residual_state(allocation_type, field):
    attempt = _adapter_shell()
    attempt.allocation_type = allocation_type
    attempt._candidate_ids[("batch", "candidate")] = "candidate"
    row = _compact_max_snapshot()["allocation_steps"][0]
    row[field] = [{"feature_id": "__tt_problem_root__", "residual": 0.5}]
    with pytest.raises(EvidenceContractError, match="cannot contain residual state"):
        attempt._record_allocation_steps("batch", [row])
    assert attempt.writer.records == []
