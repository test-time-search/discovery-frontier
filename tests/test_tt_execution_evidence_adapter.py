from __future__ import annotations

import json
import os
import subprocess
import sys
from dataclasses import replace
from pathlib import Path

import pytest


ROOT = Path(__file__).resolve().parents[1]
ADAPTED_ROOT = ROOT / "openevolve_adapted"
for import_root in (ROOT, ADAPTED_ROOT):
    if str(import_root) not in sys.path:
        sys.path.insert(0, str(import_root))

from openevolve.evolving_gym.execution_evidence import (  # noqa: E402
    AllocationStepEvidence,
    ImmutableStateEvidence,
    AttemptEvidence,
    CandidateSnapshotEvidence,
    ChildAttemptEvidence,
    ComponentKind,
    EvidenceReference,
    ExecutionEvidenceReader,
    ExecutionEvidenceWriter,
    FeatureValue,
    ParentSelectionEvidence,
    RecordKind,
    RunEvidence,
    RuntimeEventEvidence,
    SelectionBatchEvidence,
    StateRole,
    StrategyComponent,
    TypedExtension,
)
from tests.test_tt_execution_evidence_v2 import _records, _run, _membership  # noqa: E402
from tools.tt_canonical_selector.evidence import (  # noqa: E402
    CANONICAL_ALLOCATION_STEP_FIELDS,
    CANONICAL_ATTEMPT_FACT_FIELDS,
    CANONICAL_CANDIDATE_FIELDS,
    CANONICAL_CHILD_ATTEMPT_FIELDS,
    CANONICAL_MANIFEST_FIELDS,
    CANONICAL_PARENT_SELECTION_FIELDS,
    CANONICAL_RUNTIME_EVENT_FIELDS,
    CANONICAL_STATE_FACT_FIELDS,
    EvidenceAdapterError,
    _v2_child_sampler_reward,
    adapt_execution_evidence_v2_attempt,
    assert_online_adapter,
    find_observed_attempt_dirs,
    load_observed_attempt,
    read_observed_attempt_header,
    validate_run_subject_foreign_keys,
)
from tools.tt_canonical_selector.execution_evidence_adapter import (  # noqa: E402
    ExecutionEvidenceV2Adapter,
)
from tools.tt_canonical_selector.replay import main as replay_main  # noqa: E402
from tools.tt_canonical_selector.verify import (  # noqa: E402
    verify_artifact,
)


@pytest.mark.parametrize(
    "outcome,status",
    [
        (None, None),
        ("rejected", None),
        ("added", "rejected_recorded"),
        ("rejected_recorded", "update_attempted:added"),
    ],
)
def test_v2_sampler_reward_requires_unambiguous_update_facts(outcome, status):
    with pytest.raises(EvidenceAdapterError, match="sampler reward"):
        _v2_child_sampler_reward(
            reward=0.0,
            evaluation_completed=True,
            infra_excluded=False,
            outcome=outcome,
            update_status=status,
        )


@pytest.mark.parametrize(
    "outcome", ["added", "not_added_duplicate", "not_added_filter"]
)
@pytest.mark.parametrize("with_status", [False, True])
def test_v2_sampler_reward_keeps_valid_zero_without_archive_insertion(outcome, with_status):
    assert _v2_child_sampler_reward(
        reward=0.0,
        evaluation_completed=True,
        infra_excluded=False,
        outcome=outcome,
        update_status=f"update_attempted:{outcome}" if with_status else None,
    ) == 0.0


def _write_generic_v2(root: Path) -> Path:
    writer = ExecutionEvidenceWriter(root, _run())
    for record in _records():
        writer.write(record)
    writer.complete()
    return root


def test_v2_adapter_streams_each_family_and_preserves_extensions_verbatim(
    tmp_path: Path,
) -> None:
    root = _write_generic_v2(tmp_path / "evidence")
    reader = ExecutionEvidenceReader(root)
    adapter = ExecutionEvidenceV2Adapter(reader)

    assert adapter.run_provenance.run_id == "run-a"
    assert adapter.run_provenance.provenance is reader.manifest.run.provenance
    assert [row.kind for row in adapter.run_provenance.components] == [
        kind.value for kind in ComponentKind
    ]
    assert len(tuple(adapter.iter_attempt_facts())) == 1
    batches = tuple(adapter.iter_selection_batch_facts())
    states = tuple(adapter.iter_state_facts())
    candidates = tuple(adapter.iter_candidate_attestations())
    allocations = tuple(adapter.iter_allocation_attestations())
    selections = tuple(adapter.iter_parent_selection_attestations())
    assert len(tuple(adapter.iter_child_facts())) == 1
    assert len(tuple(adapter.iter_event_facts())) == 1
    assert batches[0].attestations[0].payload == next(
        reader.iter_selection_batches()
    ).attestations[0].payload
    assert candidates[0].attestations[0].payload == next(
        reader.iter_candidate_snapshots()
    ).attestations[0].payload
    assert states[0].origin_child_attempt_scope == "unavailable"
    assert allocations[0].candidate_snapshot_id == candidates[0].candidate_snapshot_id
    assert selections[0].selection_status == "realized"


def test_v2_verify_entrypoint_is_strict_and_rejects_incomplete_or_ambiguous_leaf(
    tmp_path: Path,
) -> None:
    root = _write_generic_v2(tmp_path / "complete")
    result = verify_artifact(root)
    assert result == {
        "artifact_kind": "execution_evidence",
        "manifest": "manifest.json",
        "payload_count": 9,
        "root": str(root.resolve()),
        "schema_version": "execution_evidence_v2",
        "status": "verified",
    }

    incomplete = tmp_path / "incomplete"
    writer = ExecutionEvidenceWriter(incomplete, _run())
    writer.write(_records()[0])
    writer.mark_incomplete("synthetic sink failure")
    with pytest.raises(Exception, match="not complete"):
        verify_artifact(incomplete)

    (root / "plot_manifest.json").write_text("{}\n", encoding="utf-8")
    with pytest.raises(Exception, match="ambiguous authoritative manifests"):
        verify_artifact(root)


def test_v2_public_verify_rejects_unknown_files_and_symlinked_tables(
    tmp_path: Path,
) -> None:
    unknown = _write_generic_v2(tmp_path / "unknown")
    (unknown / "unexpected.txt").write_text("unexpected\n", encoding="utf-8")
    with pytest.raises(Exception, match="leaf file set mismatch"):
        verify_artifact(unknown)

    linked = _write_generic_v2(tmp_path / "linked")
    table = linked / "attempts.jsonl.gz"
    external = tmp_path / "external-attempts.jsonl.gz"
    table.replace(external)
    table.symlink_to(external)
    with pytest.raises(Exception, match="table must not be a symlink"):
        verify_artifact(linked)


def test_v2_verify_module_cli_needs_no_external_pythonpath(tmp_path: Path) -> None:
    root = _write_generic_v2(tmp_path / "v2")
    environment = dict(os.environ)
    environment.pop("PYTHONPATH", None)
    completed = subprocess.run(
        [
            sys.executable,
            "-m",
            "tools.tt_canonical_selector.verify",
            "--input-dir",
            str(root),
        ],
        cwd=ROOT,
        env=environment,
        check=False,
        capture_output=True,
        text=True,
    )
    assert completed.returncode == 0, completed.stderr


def _canonical_dft_v2_fixture(
    root: Path,
    *,
    run_id: str = "parity-run",
    first_allocation_score: float = 0.5,
    rejected_subject_state_id: str = "transient-duplicate-state",
    rejected_event_reason: str = "duplicate_reject",
    rejected_buffer_entry_phase: str = "pre_insert",
    rejected_child_attempt_id: str = "child-1",
    runtime_update_version: str = "v1",
    quality_version: str = "v1",
    disposition_child_ids: tuple[str, ...] = (),
    candidate_pool_policy: str = "quality_top_m",
) -> Path:
    runtime_configuration = {"parent_batch_size": 2}
    run_configuration = {
        "parent_selector": "dft",
        "allocation_type": "max",
        "dft_r_target": 2,
        "parent_batch_size": 2,
    }
    if runtime_update_version == "v2":
        runtime_configuration.update(
            {
                "topk_children": 0,
                "max_buffer_size": None,
                "lineage_blocking": True,
                "lineage_semantics_id": (
                    "tt.historical_and_retained_lineage_v1"
                ),
                "resume_sampler_state_loaded": False,
                "load_time_topk_drop_count": 0,
                "load_time_global_trim_drop_count": 0,
                "database_migration_enabled": False,
                "database_migration_rate": None,
                "database_migration_interval": 0,
                "database_num_islands": 0,
                "dedup_semantics_id": (
                    "tt.construction_json_else_code_sha256_attestation_v1"
                ),
                "topk_semantics_id": (
                    "tt.per_parent_value_desc_keep_k_on_flush_v1"
                ),
                "trim_semantics_id": (
                    "tt.global_argsort_value_desc_keep_initials_preserve_order_v1"
                ),
                "metric_semantics_id": (
                    "tt.evaluator_metrics_typed_observation_v2"
                ),
                "state_semantics_id": "tt.archive_state_hash_attestation_v1",
                "timestep_semantics_id": (
                    "tt.parent_timestep_plus_one_depth_counter_v1"
                ),
                "value_semantics_id": (
                    "tt.raw_score_direction_normalized_internal_value_v1"
                ),
                "failure_raw_score_semantics": (
                    "correctness_nonpositive_raw_score_null"
                ),
                "state_code_storage_semantics": (
                    "unfenced_tt_state_code_executable_program_code"
                ),
                "timestep_semantics": (
                    "parent_timestep_plus_one_depth_counter"
                ),
                "sampler_value_semantics": (
                    "raw_score_if_maximize_else_negated_raw_score"
                ),
            }
        )
        run_configuration.update(
            {
                "topk_children": 0,
                "max_buffer_size": None,
                "lineage_blocking": True,
                "resume_sampler_state_loaded": False,
            }
        )
    configurations = {
        ComponentKind.CANDIDATE_SOURCE: {
            "source_scope": "all_retained_archive_states"
        },
        ComponentKind.QUALITY_MODEL: {
            "r_target": 2,
            "frontier_prior_c": 0.5,
        },
        ComponentKind.POOL_POLICY: (
            {"candidate_pool_multiplier": 1}
            if candidate_pool_policy == "quality_top_m"
            else {
                "candidate_pool_policy": "full_source",
                "candidate_pool_multiplier": 1,
                "candidate_pool_multiplier_active": False,
            }
        ),
        ComponentKind.ALLOCATOR: {
            "allocation_type": "max",
            "lc_lambda": None,
            "lambda_policy_json": '{"type":"constant","value":0.5}',
        },
        ComponentKind.RUNTIME_UPDATE_POLICY: runtime_configuration,
    }
    components = tuple(
        StrategyComponent(
            kind=kind,
            component_id={
                ComponentKind.CANDIDATE_SOURCE: "tt.retained_archive_snapshot",
                ComponentKind.QUALITY_MODEL: "canonical_dft.two_branch_exact_mean",
                ComponentKind.POOL_POLICY: (
                    "canonical_dft.quality_ranked_top_m"
                    if candidate_pool_policy == "quality_top_m"
                    else "canonical_dft.full_source"
                ),
                ComponentKind.ALLOCATOR: "canonical_dft.shared_root_max",
                ComponentKind.RUNTIME_UPDATE_POLICY: "tt.archive_update",
            }[kind],
            version=(
                runtime_update_version
                if kind == ComponentKind.RUNTIME_UPDATE_POLICY
                else quality_version if kind == ComponentKind.QUALITY_MODEL else "v1"
            ),
            configuration={
                **configurations[kind],
                **(
                    {"history_observation_policy": "retain_completed_observations_v1"}
                    if kind == ComponentKind.QUALITY_MODEL and quality_version == "v2"
                    else {}
                ),
            },
        )
        for kind in ComponentKind
    )
    run = RunEvidence(
        run_id=run_id,
        extensions=_run().extensions,
        task_id="task",
        total_rollouts=1,
        components=components,
        configuration=run_configuration,
        provenance={
            "task": "task",
            "family": "synthetic",
            "profile": "profile",
            "model": "model",
            "baseline_semantics": "baseline",
            "raw_score_source": "objective-v1",
            "optimize_direction": "minimize",
        },
    )
    writer = ExecutionEvidenceWriter(root, run)
    writer.write(AttemptEvidence("attempt-0", 0, 0, "invocation-0"))
    batch_payload = {
        "snapshot_schema_version": "canonical_dft_execution_snapshot_v2",
        "selector_schema_version": "max_selector_v1",
        "selector_method_name": "Max",
        "dft_selected_slot_policy": "max_greedy",
        "allocation_type": "max",
        "effective_lambda": 0.5,
        "lambda_policy": {"type": "constant", "value": 0.5},
        "lambda_total_rollouts": 1,
        "lambda_progress": None,
        "problem_root_id": "__tt_problem_root__",
        "topology_policy": "shared_problem_root_generated_ancestors",
        "formula_id": "dft_two_branch_exact_mean_v1",
        "resolved_r_target": 2,
        "resolved_k": 2,
        "frontier_prior_c": 0.5,
        "candidate_pool_multiplier": 1,
        "history_cutoff_policy": "strict_record_rollout_lt_current_rollout",
        "exact_match_key": "parent_state_id_equals_candidate_state_id",
        "history_bundle_count": 0,
        "reference_child_reward_count": 0,
        "reference_ready": False,
    }
    if quality_version == "v2":
        batch_payload["history_observation_policy"] = "retain_completed_observations_v1"
    writer.write(
        SelectionBatchEvidence(
            "batch-0",
            "attempt-0",
            0,
            2,
            2,
            (TypedExtension("canonical_dft.selection_batch", "v1", batch_payload),),
        )
    )
    candidate_payloads = (
        {
            "raw_score": 2.0,
            "value_is_finite": True,
            "value_sort_key": 1.0,
            "prior_source": "finite_value_midrank",
            "prior_fallback_used": False,
            "quality_branch": "frontier_prior",
            "frontier_prior_reason": "reference_unavailable",
            "exact_evidence_count": 0,
            "exact_tail_mean": None,
            "allocation_feature_path": ["__tt_problem_root__"],
        },
        {
            "raw_score": "nonfinite:positive_infinity",
            "value_is_finite": False,
            "value_sort_key": "nonfinite:positive_infinity",
            "prior_source": "nonfinite_floor",
            "prior_fallback_used": True,
            "quality_branch": "frontier_prior",
            "frontier_prior_reason": "reference_unavailable",
            "exact_evidence_count": 0,
            "exact_tail_mean": None,
            "allocation_feature_path": ["__tt_problem_root__"],
        },
    )
    scores = ((0.5, 2.0, 1.0), (0.0, None, 0.0))
    for index, (state_id, payload) in enumerate(
        zip(("seed-a", "seed-b"), candidate_payloads, strict=True)
    ):
        writer.write(
            ImmutableStateEvidence(
                state_id=state_id,
                role=StateRole.BOOTSTRAP,
                historical_parent_state_id=None,
                historical_depth=0,
                historical_path_source="runtime.state",
                origin_child_attempt_id=None,
                origin_child_attempt_scope="unavailable",
                insertion_ordinal=index,
                extensions=(
                    TypedExtension("tt.state", "v2", {"program_id": f"program-{index}"}),
                ),
            )
        )
        for phase, snapshot_id in (("selection_input", "batch-0"), ("attempt_final", "attempt-0:final")):
            writer.write(_membership(
                state_id, snapshot_id=snapshot_id, snapshot_phase=phase,
                present=True, archive_index=index, retained_parent_state_id=None,
                retained_depth=0, retention_truncated=False,
            ))
        q, state_value, prior = scores[index]
        writer.write(
            CandidateSnapshotEvidence(
                candidate_snapshot_id=f"candidate-{index}",
                selection_batch_id="batch-0",
                state_id=state_id,
                archive_index=index,
                state_value=state_value,
                ranking_depth=0,
                quality_score=q,
                quality_rank=index + 1,
                pool_rank=index + 1,
                quality_tie_group_size=1,
                prior_score=prior,
                allocation_features=(FeatureValue("__tt_problem_root__", 1.0),),
                attestations=(
                    TypedExtension("canonical_dft.candidate", "v1", payload),
                ),
            )
        )
    allocation_rows = (
        (0, "candidate-0", "seed-a", 0.5, first_allocation_score, 1, 0.0, 0.5),
        (0, "candidate-1", "seed-b", 0.0, 0.0, 2, None, None),
        (1, "candidate-1", "seed-b", 0.0, 0.0, 1, 0.5, 0.5),
    )
    for ordinal, (
        slot,
        candidate_id,
        _state_id,
        marginal,
        score,
        rank,
        covered_best_before,
        covered_best_after,
    ) in enumerate(allocation_rows):
        payload = {"selected": rank == 1}
        writer.write(
            AllocationStepEvidence(
                f"allocation-{ordinal}",
                "batch-0",
                slot,
                candidate_id,
                marginal,
                score,
                rank,
                residual_before=(),
                residual_after=(),
                attestations=(
                    TypedExtension("canonical_dft.allocation_step", "v1", payload),
                    TypedExtension(
                        "canonical_dft.max_allocation_step", "v1",
                        {
                            "state_semantics": "covered_best",
                            "covered_best_before": (
                                [{"feature_id": "__tt_problem_root__", "covered_best": covered_best_before}]
                                if covered_best_before is not None else []
                            ),
                            "covered_best_after": (
                                [{"feature_id": "__tt_problem_root__", "covered_best": covered_best_after}]
                                if covered_best_after is not None else []
                            ),
                        },
                    ),
                ),
            )
        )
    for slot, (candidate_id, _state_id) in enumerate(
        (("candidate-0", "seed-a"), ("candidate-1", "seed-b"))
    ):
        payload = {
            "prompt_parent_value": scores[slot][1],
            "prompt_parent_raw_score": candidate_payloads[slot]["raw_score"],
            "initial_state_refresh_applied": False,
            "prompt_snapshot_source": "selection_snapshot",
            "quality_semantics": "canonical_dft",
            "history_cutoff_rollout_id": 0,
        }
        writer.write(
            ParentSelectionEvidence(
                f"selection-{slot}",
                "batch-0",
                slot,
                candidate_id,
                "realized",
                None,
                (TypedExtension("canonical_dft.parent_selection", "v1", payload),),
            )
        )
    child_rows = (
        ("child-0", "selection-0", "seed-a", 0, "child-state", 1.0, 0.125, True),
        ("child-1", "selection-0", "seed-a", 1, None, 0.0, 0.25, True),
        ("child-2", "selection-1", "seed-b", 0, None, 0.0, None, False),
        ("child-3", "selection-1", "seed-b", 1, None, 0.0, 1.0, True),
    )
    for (
        child_attempt_id,
        parent_selection_id,
        parent_state_id,
        bundle_index,
        generated_state_id,
        reward,
        raw_score,
        correctness,
    ) in child_rows:
        child_program_id = "child-program" if generated_state_id else None
        outcome = (
            "added" if generated_state_id else
            "rejected_recorded" if raw_score is None else
            "not_added_duplicate" if child_attempt_id == "child-1" else
            "not_added_filter"
        )
        update_status = (
            outcome if outcome == "rejected_recorded" else f"update_attempted:{outcome}"
        )
        error_type = None if raw_score is not None else "correctness_nonpositive"
        child_outcome = TypedExtension(
            "tt.child_outcome",
            "v3",
            {
                "child_program_id": child_program_id,
                "evaluation_metrics": {
                    "raw_score": {
                        "state": "finite" if raw_score is not None else "null",
                        "value": raw_score,
                    }
                },
                "numeric_correctness": {
                    "state": "boolean",
                    "value": correctness,
                },
                "operational": {
                    "evaluation_status": "completed",
                    "infrastructure_status": "ok",
                    "infra_error_phase": {"state": "null", "value": None},
                    "error_type": {
                        "state": "null" if error_type is None else "value",
                        "value": error_type,
                    },
                    "timeout": {"state": "missing"},
                    "exit_code": {"state": "missing"},
                    "response_attestation_availability": (
                        "pending_rollout_finalization"
                    ),
                },
                "sampler_update": {
                    "outcome": outcome,
                    "update_status": update_status,
                    "rejection_reason": error_type,
                    "entered_parent_buffer": generated_state_id is not None,
                    "archived_state_id": generated_state_id,
                    "proposed_state": None,
                },
                "training_disposition_availability": (
                    "pending_rollout_finalization"
                ),
            },
        )
        writer.write(
            ChildAttemptEvidence(
                child_attempt_id=child_attempt_id,
                attempt_id="attempt-0",
                parent_selection_id=parent_selection_id,
                parent_state_id=parent_state_id,
                expected_bundle_index=bundle_index,
                generated_state_id=generated_state_id,
                reward=reward,
                objective_value=raw_score,
                correctness=correctness,
                evaluation_status="completed",
                infrastructure_status="ok",
                extensions=(child_outcome,),
            )
        )
    writer.write(
        ImmutableStateEvidence(
            state_id="child-state",
            role=StateRole.GENERATED,
            historical_parent_state_id="seed-a",
            historical_depth=1,
            historical_path_source="runtime.state",
            origin_child_attempt_id="child-0",
            origin_child_attempt_scope="local_attempt",
            insertion_ordinal=2,
            extensions=(TypedExtension("tt.state", "v2", {"program_id": "child-program"}),),
        )
    )
    writer.write(_membership(
        "child-state", snapshot_id="attempt-0:final", snapshot_phase="attempt_final",
        present=True, archive_index=2, retained_parent_state_id="seed-a",
        retained_depth=1, retention_truncated=False,
    ))
    inserted_payload = {
        "event_reason": "inserted",
        "event_category": "inserted",
        "event_stage": "update",
        "subject_origin_selection_batch_id": "batch-0",
        "subject_origin_selection_batch_scope": "local_attempt",
        "subject_origin_child_attempt_id": "child-0",
        "subject_origin_child_attempt_scope": "local_attempt",
        "subject_origin_parent_selection_id": "selection-0",
        "subject_origin_parent_selection_scope": "local_attempt",
        "subject_state_id": "child-state",
        "subject_parent_state_id": "seed-a",
    }
    writer.write(
        RuntimeEventEvidence(
            runtime_event_id="event-inserted",
            attempt_id="attempt-0",
            event_index=0,
            event_type="inserted",
            event_version="v1",
            occurred_at_unix_s=None,
            causal_references=(
                EvidenceReference(RecordKind.SELECTION_BATCH, "batch-0"),
                EvidenceReference(RecordKind.CHILD_ATTEMPT, "child-0"),
                EvidenceReference(RecordKind.PARENT_SELECTION, "selection-0"),
            ),
            subject_references=(
                EvidenceReference(RecordKind.SELECTION_BATCH, "batch-0"),
                EvidenceReference(RecordKind.CHILD_ATTEMPT, "child-0"),
                EvidenceReference(RecordKind.PARENT_SELECTION, "selection-0"),
                EvidenceReference(RecordKind.STATE, "child-state"),
            ),
            extensions=(TypedExtension("tt.runtime_event", "v1", inserted_payload),),
        )
    )
    writer.write(
        RuntimeEventEvidence(
            runtime_event_id="event-rejected",
            attempt_id="attempt-0",
            event_index=1,
            event_type="rejected",
            event_version="v1",
            occurred_at_unix_s=None,
            causal_references=(
                EvidenceReference(RecordKind.SELECTION_BATCH, "batch-0"),
                EvidenceReference(
                    RecordKind.CHILD_ATTEMPT, rejected_child_attempt_id
                ),
                EvidenceReference(RecordKind.PARENT_SELECTION, "selection-0"),
            ),
            subject_references=(
                EvidenceReference(RecordKind.SELECTION_BATCH, "batch-0"),
                EvidenceReference(
                    RecordKind.CHILD_ATTEMPT, rejected_child_attempt_id
                ),
                EvidenceReference(RecordKind.PARENT_SELECTION, "selection-0"),
            ),
            extensions=(
                TypedExtension(
                    "tt.runtime_event",
                    "v1",
                    {
                        "event_reason": rejected_event_reason,
                        "event_category": "rejected",
                        "event_stage": "update",
                        "buffer_entry_phase": rejected_buffer_entry_phase,
                        "subject_state_id": rejected_subject_state_id,
                        "subject_parent_state_id": "seed-a",
                        "subject_origin_selection_batch_id": "batch-0",
                        "subject_origin_selection_batch_scope": "local_attempt",
                        "subject_origin_parent_selection_id": "selection-0",
                        "subject_origin_parent_selection_scope": "local_attempt",
                        "subject_origin_child_attempt_id": rejected_child_attempt_id,
                        "subject_origin_child_attempt_scope": "local_attempt",
                    },
                ),
            ),
        )
    )
    child_by_id = {row[0]: row for row in child_rows}
    for event_offset, child_attempt_id in enumerate(disposition_child_ids, start=2):
        child = child_by_id[child_attempt_id]
        generated_state_id = child[4]
        raw_score = child[6]
        outcome = (
            "added" if generated_state_id else
            "rejected_recorded" if raw_score is None else
            "not_added_duplicate" if child_attempt_id == "child-1" else
            "not_added_filter"
        )
        update_status = (
            outcome if outcome == "rejected_recorded" else f"update_attempted:{outcome}"
        )
        error_type = None if raw_score is not None else "correctness_nonpositive"
        writer.write(
            RuntimeEventEvidence(
                runtime_event_id=f"event-disposition-{child_attempt_id}",
                attempt_id="attempt-0",
                event_index=event_offset,
                event_type="child_disposition",
                event_version="v1",
                occurred_at_unix_s=None,
                causal_references=(
                    EvidenceReference(RecordKind.CHILD_ATTEMPT, child_attempt_id),
                ),
                subject_references=(),
                payload={},
                extensions=(
                    TypedExtension(
                        "tt.child_disposition",
                        "v1",
                        {
                            "child_attempt_id": child_attempt_id,
                            "entered_train_batch": child_attempt_id == "child-0",
                            "train_reward": {
                                "state": "finite",
                                "value": float(child[5]),
                            },
                            "train_reward_source_key": "reward",
                            "response": {
                                "hash": f"sha256:{'0' * 64}",
                                "character_length": 10,
                                "reported_token_length": 3,
                                "cap_truncated": False,
                            },
                            "operational": {
                                "infra_error_phase": {
                                    "state": "null",
                                    "value": None,
                                },
                                "error_type": {
                                    "state": (
                                        "null" if error_type is None else "value"
                                    ),
                                    "value": error_type,
                                },
                                "timeout": {"state": "missing"},
                                "exit_code": {"state": "missing"},
                            },
                            "sampler_update": {
                                "update_status": {
                                    "state": "value",
                                    "value": update_status,
                                },
                                "outcome": {"state": "value", "value": outcome},
                                "rejection_reason": {
                                    "state": (
                                        "null" if error_type is None else "value"
                                    ),
                                    "value": error_type,
                                },
                                "entered_parent_buffer": {
                                    "state": "boolean",
                                    "value": generated_state_id is not None,
                                },
                                "child_state_id": {
                                    "state": (
                                        "null" if generated_state_id is None else "value"
                                    ),
                                    "value": generated_state_id,
                                },
                                "construction_hash": {"state": "missing"},
                                "construction_length": {"state": "missing"},
                                "dedup_key_type": {"state": "missing"},
                                "dedup_key_hash": {"state": "missing"},
                            },
                        },
                    ),
                ),
            )
        )
    writer.complete()
    return root


@pytest.mark.parametrize(
    "versions",
    [(), ("v1",), ("v2",), ("v1", "v2"), ("v1", "v3"), ("v3", "v3"), ("v4",)],
)
def test_child_outcome_requires_a_single_v3_record(tmp_path, monkeypatch, versions):
    adapter = ExecutionEvidenceV2Adapter.from_path(_canonical_dft_v2_fixture(tmp_path / "v2"))
    child = next(adapter.iter_child_facts())
    (outcome,) = child.extensions
    extensions = tuple(replace(outcome, schema_version=v) for v in versions)
    bad_child = replace(child, extensions=extensions)
    monkeypatch.setattr(adapter, "iter_child_facts", lambda: iter((bad_child,)))
    with pytest.raises(EvidenceAdapterError, match="exactly one tt.child_outcome/v3"):
        adapt_execution_evidence_v2_attempt(adapter)


def test_observed_audit_facade_consumes_v2_and_fails_closed_without_profile(
    tmp_path: Path,
) -> None:
    root = _canonical_dft_v2_fixture(tmp_path / "v2")
    observed = adapt_execution_evidence_v2_attempt(
        ExecutionEvidenceV2Adapter.from_path(root), run_label="A"
    )
    assert observed.source_kind == "execution_evidence_v2"
    assert [
        (row["candidate_state_id"], row["quality_score"], row["source_rank"],
         row["pool_rank"], row["selected_slot"])
        for row in observed.candidates
    ] == [("seed-a", 0.5, 1, 1, 0), ("seed-b", 0.0, 2, 2, 1)]
    assert [row["selected_state_id"] for row in observed.selectors] == [
        "seed-a",
        "seed-b",
    ]
    assert [
        (row["slot"], row["candidate_state_id"], row["marginal_gain"],
         row["allocation_score"], row["slot_rank"], row["selected_at_slot"],
         row["effective_lambda"])
        for row in observed.allocation_slot_trace
    ] == [
        (0, "seed-a", 0.5, 0.5, 1, True, 0.5),
        (0, "seed-b", 0.0, 0.0, 2, False, 0.5),
        (1, "seed-b", 0.0, 0.0, 1, True, 0.5),
    ]
    assert len(observed.runtime.generation_edges) == 1
    assert observed.runtime.generation_edges[0]["child_state_id"] == "child-state"
    assert all(
        row["edge_evidence_source"] == "inserted_runtime_event"
        for row in observed.runtime.generation_edges
    )
    rejected = next(
        row for row in observed.events if row["event_reason"] == "duplicate_reject"
    )
    assert rejected["subject_state_id"] == "transient-duplicate-state"
    assert rejected["child_attempt_id"] == "child-1"
    assert rejected["subject_child_attempt_id"] == "child-1"
    assert observed.children[0]["sampler_reward"] == 1.0
    # The frozen runtime-update/v1 writer did not attest this semantic ID.
    assert observed.manifest["failure_raw_score_semantics"] == "not_attested"
    assert observed.children[0]["archived_sampler_reward"] == 1.0
    child_without_quality_evidence = next(
        row for row in observed.children if row["child_attempt_id"] == "child-2"
    )
    assert child_without_quality_evidence["raw_score"] is None
    assert child_without_quality_evidence["sampler_reward"] is None
    assert child_without_quality_evidence["sampler_reward_is_finite"] is False
    assert child_without_quality_evidence["archived_sampler_reward"] == 0.0
    assert child_without_quality_evidence["infra_error_phase"] is None
    assert child_without_quality_evidence["rejection_reason"] == (
        "correctness_nonpositive"
    )

    assert set(observed.manifest) == CANONICAL_MANIFEST_FIELDS
    assert set(observed.candidates[0]) == CANONICAL_CANDIDATE_FIELDS
    assert set(observed.selectors[0]) == CANONICAL_PARENT_SELECTION_FIELDS
    assert set(observed.allocation_slot_trace[0]) == CANONICAL_ALLOCATION_STEP_FIELDS
    assert set(observed.children[0]) == CANONICAL_CHILD_ATTEMPT_FIELDS
    assert set(observed.events[0]) == CANONICAL_RUNTIME_EVENT_FIELDS
    assert set(observed.runtime.attempt_facts[0]) == CANONICAL_ATTEMPT_FACT_FIELDS
    assert set(observed.runtime.state_facts[0]) == CANONICAL_STATE_FACT_FIELDS
    assert observed.runtime.attempt_facts[0]["attempt_index"] == 0
    assert observed.runtime.attempt_facts[0]["invocation_id"]
    assert observed.runtime.state_facts[0]["source_fact_scope"] == "full_attempt_ledger"
    assert observed.runtime.state_facts[0]["state_contract_version"] == (
        "immutable_v2"
    )
    assert observed.runtime.state_facts[0]["archive_membership_scope"] == (
        "attempt_final_snapshot"
    )
    assert observed.runtime.state_facts[0]["archive_index_current"] == 0
    assert observed.candidates[0]["candidate_snapshot_id"]
    assert observed.allocation_slot_trace[0]["allocation_step_id"]
    assert observed.selectors[0]["candidate_snapshot_id"]
    assert observed.children[0]["evaluation_status"] == "completed"
    assert observed.children[0]["infrastructure_status"] == "ok"
    assert observed.events[0]["event_version"] == "v1"
    assert observed.events[0]["causal_references"]
    assert observed.canonical.actual.selected_state_ids == ("seed-a", "seed-b")
    json.dumps(observed.manifest, sort_keys=True)
    for table in (
        observed.candidates,
        observed.selectors,
        observed.children,
        observed.events,
        observed.allocation_slot_trace,
        observed.runtime.generation_edges,
    ):
        for row in table:
            json.dumps(row, sort_keys=True)

    generic = _write_generic_v2(tmp_path / "generic")
    with pytest.raises(EvidenceAdapterError, match="canonical_dft.selection_batch"):
        adapt_execution_evidence_v2_attempt(ExecutionEvidenceV2Adapter.from_path(generic))


def _tamper_v2_component(adapter, kind: str, **changes: object) -> None:
    provenance = adapter.run_provenance
    components = tuple(
        replace(component, **changes) if component.kind == kind else component
        for component in provenance.components
    )
    adapter.run_provenance = replace(provenance, components=components)


@pytest.mark.parametrize("quality_version", ["v1", "v2"])
def test_v2_history_policy_is_bound_to_recorded_quality_version(
    tmp_path: Path, quality_version: str,
) -> None:
    root = _canonical_dft_v2_fixture(tmp_path / "v2", quality_version=quality_version)
    observed = adapt_execution_evidence_v2_attempt(ExecutionEvidenceV2Adapter.from_path(root))
    assert observed.manifest["history_observation_policy"] == (
        "retain_completed_observations_v1" if quality_version == "v2"
        else "exclude_any_infra_v1"
    )


@pytest.mark.parametrize(
    ("quality_version", "batch_policy"),
    [
        ("v2", None),
        ("v2", "exclude_any_infra_v1"),
        ("v2", "unknown_policy"),
        ("v1", "retain_completed_observations_v1"),
    ],
)
def test_v2_rejects_missing_or_conflicting_history_policy(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
    quality_version: str, batch_policy: str | None,
) -> None:
    root = _canonical_dft_v2_fixture(tmp_path / "v2", quality_version=quality_version)
    adapter = ExecutionEvidenceV2Adapter.from_path(root)
    batch = next(adapter.iter_selection_batch_facts())
    attestation = batch.attestations[0]
    payload = dict(attestation.payload)
    payload["history_observation_policy"] = batch_policy
    broken_batch = replace(batch, attestations=(replace(attestation, payload=payload),))
    monkeypatch.setattr(adapter, "iter_selection_batch_facts", lambda: iter((broken_batch,)))
    with pytest.raises(EvidenceAdapterError, match="history.*policy"):
        adapt_execution_evidence_v2_attempt(adapter)


@pytest.mark.parametrize(
    ("kind", "changes", "message"),
    (
        (
            "candidate_source",
            {"component_id": "tt.other_source"},
            "candidate_source component identity mismatch",
        ),
        (
            "candidate_source",
            {"configuration": {"source_scope": "selected_only"}},
            "candidate-source scope is not canonical",
        ),
        (
            "quality_model",
            {"version": "v99"},
            "quality_model component identity mismatch",
        ),
        (
            "quality_model",
            {"configuration": {"r_target": 3, "frontier_prior_c": 0.5}},
            "quality component configuration disagrees",
        ),
        (
            "pool_policy",
            {"configuration": {"candidate_pool_multiplier": 2}},
            "pool component configuration disagrees",
        ),
        (
            "allocator",
            {"component_id": "canonical_dft.ranked_topk"},
            "allocator component identity disagrees",
        ),
        (
            "allocator",
            {
                "configuration": {
                    "allocation_type": "max",
                    "lc_lambda": None,
                    "lambda_policy_json": '{"type":"constant","value":0.25}',
                }
            },
            "allocator policy JSON disagrees",
        ),
        (
            "runtime_update_policy",
            {"configuration": {"parent_batch_size": 3}},
            "runtime parent batch size disagrees",
        ),
    ),
)
def test_v2_component_contract_rejects_component_drift(
    tmp_path: Path,
    kind: str,
    changes: dict[str, object],
    message: str,
) -> None:
    root = _canonical_dft_v2_fixture(tmp_path / "v2")
    adapter = ExecutionEvidenceV2Adapter.from_path(root)
    _tamper_v2_component(adapter, kind, **changes)

    with pytest.raises(EvidenceAdapterError, match=message):
        adapt_execution_evidence_v2_attempt(adapter, run_label="A")


def test_v2_component_contract_rejects_formula_horizon_and_run_config_drift(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    root = _canonical_dft_v2_fixture(tmp_path / "v2")

    formula_adapter = ExecutionEvidenceV2Adapter.from_path(root)
    batch = next(formula_adapter.iter_selection_batch_facts())
    attestation = batch.attestations[0]
    broken_payload = dict(attestation.payload)
    broken_payload["formula_id"] = "other_formula"
    broken_batch = replace(
        batch,
        attestations=(replace(attestation, payload=broken_payload),),
    )
    monkeypatch.setattr(
        formula_adapter,
        "iter_selection_batch_facts",
        lambda: iter((broken_batch,)),
    )
    with pytest.raises(EvidenceAdapterError, match="quality formula identity"):
        adapt_execution_evidence_v2_attempt(formula_adapter, run_label="A")

    horizon_adapter = ExecutionEvidenceV2Adapter.from_path(root)
    horizon_adapter.run_provenance = replace(
        horizon_adapter.run_provenance,
        total_rollouts=2,
    )
    with pytest.raises(EvidenceAdapterError, match="policy horizon disagrees"):
        adapt_execution_evidence_v2_attempt(horizon_adapter, run_label="A")

    progress_adapter = ExecutionEvidenceV2Adapter.from_path(root)
    progress_batch = next(progress_adapter.iter_selection_batch_facts())
    progress_attestation = progress_batch.attestations[0]
    progress_payload = dict(progress_attestation.payload)
    progress_payload["lambda_progress"] = 1.5
    broken_progress_batch = replace(
        progress_batch,
        attestations=(replace(progress_attestation, payload=progress_payload),),
    )
    monkeypatch.setattr(
        progress_adapter,
        "iter_selection_batch_facts",
        lambda: iter((broken_progress_batch,)),
    )
    with pytest.raises(EvidenceAdapterError, match="lambda progress"):
        adapt_execution_evidence_v2_attempt(progress_adapter, run_label="A")

    for field, value, message in (
        ("snapshot_schema_version", "other_snapshot", "snapshot schema identity"),
        (
            "selector_schema_version",
            "dft_selector_v1",
            "selector identity disagrees",
        ),
        ("selector_method_name", "DFT", "selector identity disagrees"),
        (
            "dft_selected_slot_policy",
            "ranked_topk",
            "selector identity disagrees",
        ),
        ("history_cutoff_policy", "inclusive", "history cutoff policy identity"),
        ("exact_match_key", "program_id", "exact-match identity"),
    ):
        identity_adapter = ExecutionEvidenceV2Adapter.from_path(root)
        identity_batch = next(identity_adapter.iter_selection_batch_facts())
        identity_attestation = identity_batch.attestations[0]
        identity_payload = dict(identity_attestation.payload)
        identity_payload[field] = value
        broken_identity_batch = replace(
            identity_batch,
            attestations=(replace(identity_attestation, payload=identity_payload),),
        )
        monkeypatch.setattr(
            identity_adapter,
            "iter_selection_batch_facts",
            lambda batch=broken_identity_batch: iter((batch,)),
        )
        with pytest.raises(EvidenceAdapterError, match=message):
            adapt_execution_evidence_v2_attempt(identity_adapter, run_label="A")

    configuration_adapter = ExecutionEvidenceV2Adapter.from_path(root)
    broken_configuration = dict(configuration_adapter.run_provenance.configuration)
    broken_configuration["parent_batch_size"] = 3
    configuration_adapter.run_provenance = replace(
        configuration_adapter.run_provenance,
        configuration=broken_configuration,
    )
    with pytest.raises(EvidenceAdapterError, match="top-level run configuration"):
        adapt_execution_evidence_v2_attempt(configuration_adapter, run_label="A")


@pytest.mark.parametrize(
    ("field", "value"),
    (
        ("selector_schema_version", "other_selector"),
        ("selector_method_name", "Other"),
        ("dft_selected_slot_policy", "other_policy"),
    ),
)
def test_v2_max_component_contract_rejects_selector_identity_drift(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    field: str,
    value: str,
) -> None:
    root = _canonical_dft_v2_fixture(tmp_path / "v2")
    adapter = ExecutionEvidenceV2Adapter.from_path(root)
    batch = next(adapter.iter_selection_batch_facts())
    attestation = batch.attestations[0]
    payload = {
        **dict(attestation.payload),
        "snapshot_schema_version": "canonical_dft_execution_snapshot_v2",
        "allocation_type": "max",
        "selector_schema_version": "max_selector_v1",
        "selector_method_name": "Max",
        "dft_selected_slot_policy": "max_greedy",
        field: value,
    }
    broken_batch = replace(
        batch,
        attestations=(replace(attestation, payload=payload),),
    )
    monkeypatch.setattr(
        adapter,
        "iter_selection_batch_facts",
        lambda: iter((broken_batch,)),
    )

    with pytest.raises(EvidenceAdapterError, match="selector identity disagrees"):
        adapt_execution_evidence_v2_attempt(adapter, run_label="A")


def test_v2_max_profile_projects_selector_schema_without_changing_allocator(tmp_path: Path) -> None:
    root = _canonical_dft_v2_fixture(tmp_path / "v2")
    observed = adapt_execution_evidence_v2_attempt(
        ExecutionEvidenceV2Adapter.from_path(root), run_label="A",
    )

    assert observed.manifest["source_selector_schema_version"] == "max_selector_v1"
    assert observed.canonical.source.contract.selector_schema_version == "max_selector_v1"
    assert observed.canonical.source.contract.allocation_component_id == (
        "canonical_dft.shared_root_max"
    )
    assert_online_adapter(observed.canonical)


def test_runtime_update_v2_fuses_one_disposition_per_child(
    tmp_path: Path,
) -> None:
    child_ids = ("child-0", "child-1", "child-2", "child-3")
    root = _canonical_dft_v2_fixture(
        tmp_path / "v2",
        runtime_update_version="v2",
        disposition_child_ids=child_ids,
    )
    observed = adapt_execution_evidence_v2_attempt(
        ExecutionEvidenceV2Adapter.from_path(root), run_label="A"
    )

    assert len(observed.events) == 2
    assert {row["disposition_evidence_scope"] for row in observed.children} == {
        "full_attempt_ledger"
    }
    child = next(
        row for row in observed.children if row["child_attempt_id"] == "child-0"
    )
    assert child["child_outcome_evidence_version"] == "v3"
    assert child["entered_train_batch"] is True
    assert child["tt_update_status"] == "update_attempted:added"
    assert child["disposition_event_id"] == "event-disposition-child-0"
    assert child["train_reward_observation"] == {
        "state": "finite",
        "value": 1.0,
    }
    assert child["response_attestation"]["character_length"] == 10
    assert child["numeric_correctness_observation"] == {
        "state": "boolean",
        "value": True,
    }
    failed_child = next(
        row for row in observed.children if row["child_attempt_id"] == "child-2"
    )
    assert failed_child["raw_score"] is None
    assert failed_child["sampler_reward"] is None
    assert failed_child["sampler_reward_is_finite"] is False
    assert failed_child["infra_excluded"] is False
    assert observed.manifest["failure_raw_score_semantics"] == (
        "correctness_nonpositive_raw_score_null"
    )


def test_runtime_update_v2_rejects_missing_child_disposition(
    tmp_path: Path,
) -> None:
    root = _canonical_dft_v2_fixture(
        tmp_path / "v2",
        runtime_update_version="v2",
        disposition_child_ids=("child-0", "child-1", "child-2"),
    )
    with pytest.raises(
        EvidenceAdapterError,
        match="requires exactly one disposition per child",
    ):
        adapt_execution_evidence_v2_attempt(
            ExecutionEvidenceV2Adapter.from_path(root), run_label="A"
        )


def test_v2_observed_adapter_rejects_missing_reference_for_persisted_state(
    tmp_path: Path,
) -> None:
    root = _canonical_dft_v2_fixture(
        tmp_path / "v2", rejected_subject_state_id="seed-a"
    )
    with pytest.raises(
        EvidenceAdapterError, match="subject state reference mismatch"
    ):
        adapt_execution_evidence_v2_attempt(
            ExecutionEvidenceV2Adapter.from_path(root), run_label="A"
        )


def test_v2_observed_adapter_revalidates_state_lineage(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = _canonical_dft_v2_fixture(tmp_path / "v2")
    adapter = ExecutionEvidenceV2Adapter.from_path(root)
    memberships = tuple(adapter.iter_archive_membership_facts())
    broken = replace(memberships[0], retention_truncated=True)
    monkeypatch.setattr(
        adapter, "iter_archive_membership_facts", lambda: iter((broken, *memberships[1:]))
    )
    with pytest.raises(EvidenceAdapterError, match="invalid lineage"):
        adapt_execution_evidence_v2_attempt(adapter, run_label="A")


def test_canonical_event_causal_chain_fk_rejects_cross_parent_child(
    tmp_path: Path,
) -> None:
    root = _canonical_dft_v2_fixture(tmp_path / "v2")
    observed = adapt_execution_evidence_v2_attempt(
        ExecutionEvidenceV2Adapter.from_path(root), run_label="A"
    )
    parents = list(observed.runtime.parent_selections)
    children = list(observed.runtime.child_attempts)
    events = list(observed.runtime.sampler_events)
    validate_run_subject_foreign_keys(
        parent_selections=parents,
        child_attempts=children,
        sampler_events=events,
    )
    index = next(
        index
        for index, event in enumerate(events)
        if event["parent_selection_id"] is not None
        and event["child_attempt_id"] is not None
    )
    broken = dict(events[index])
    replacement = next(
        child
        for child in children
        if child["parent_selection_id"] != broken["parent_selection_id"]
    )
    broken["child_attempt_id"] = replacement["child_attempt_id"]
    broken["causal_references"] = [
        {
            **reference,
            "record_id": replacement["child_attempt_id"],
        }
        if reference["record_kind"] == "child_attempt"
        else reference
        for reference in broken["causal_references"]
    ]
    events[index] = broken
    with pytest.raises(EvidenceAdapterError, match="causal child/parent chain"):
        validate_run_subject_foreign_keys(
            parent_selections=parents,
            child_attempts=children,
            sampler_events=events,
        )


def test_v2_observed_adapter_accepts_transient_task_filter_reject(
    tmp_path: Path,
) -> None:
    root = _canonical_dft_v2_fixture(
        tmp_path / "v2", rejected_event_reason="task_filter_reject"
    )
    observed = adapt_execution_evidence_v2_attempt(
        ExecutionEvidenceV2Adapter.from_path(root), run_label="A"
    )
    rejected = next(
        row for row in observed.events if row["event_reason"] == "task_filter_reject"
    )
    assert rejected["subject_state_id"] == "transient-duplicate-state"
    assert len(observed.runtime.generation_edges) == 1


@pytest.mark.parametrize(
    "fixture_overrides",
    [
        {"rejected_buffer_entry_phase": "post_insert"},
        {"rejected_child_attempt_id": "child-0"},
    ],
)
def test_v2_observed_adapter_rejects_invalid_transient_state_exception(
    tmp_path: Path, fixture_overrides: dict[str, str]
) -> None:
    root = _canonical_dft_v2_fixture(tmp_path / "v2", **fixture_overrides)
    with pytest.raises(
        EvidenceAdapterError, match="subject state reference mismatch"
    ):
        adapt_execution_evidence_v2_attempt(
            ExecutionEvidenceV2Adapter.from_path(root), run_label="A"
        )


def test_v2_locator_and_header_do_not_repeat_full_validation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = _canonical_dft_v2_fixture(tmp_path / "v2")
    actual = ExecutionEvidenceV2Adapter.from_path
    calls: list[tuple[bool, bool]] = []

    def tracked(path: Path, **kwargs: object) -> ExecutionEvidenceV2Adapter:
        calls.append(
            (
                bool(kwargs.get("verify_integrity", True)),
                bool(kwargs.get("validate_semantics", True)),
            )
        )
        return actual(path, **kwargs)

    monkeypatch.setattr(
        ExecutionEvidenceV2Adapter, "from_path", staticmethod(tracked)
    )
    assert find_observed_attempt_dirs(root, total_rollouts=1) == [root.resolve()]
    assert read_observed_attempt_header(root).attempt_uuid == "attempt-0"
    assert load_observed_attempt(root).canonical.source.identity.attempt_uuid == "attempt-0"
    assert calls.count((True, True)) == 1
    assert calls.count((False, False)) == 2


def test_v2_canonical_facade_packs_portable_replay_source(tmp_path: Path) -> None:
    root = _canonical_dft_v2_fixture(tmp_path / "v2")
    output = tmp_path / "source"
    manifest = replay_main(
        [
            "pack",
            "--run",
            f"v2={root}",
            "--total-rollouts",
            "1",
            "--out-dir",
            str(output),
        ]
    )
    assert manifest["status"] == "complete"
    registry = json.loads((output / "run_registry.json").read_text(encoding="utf-8"))
    assert registry["runs"][0]["adapter_id"] == "execution_evidence_v2_canonical_dft"
    assert registry["runs"][0]["source_quality_formula_id"] == (
        "dft_two_branch_exact_mean_v1"
    )


def test_v2_full_source_identity_survives_canonical_adapter_and_portable_pack(
    tmp_path: Path,
) -> None:
    root = _canonical_dft_v2_fixture(
        tmp_path / "v2-full-source",
        candidate_pool_policy="full_source",
    )
    observed = adapt_execution_evidence_v2_attempt(
        ExecutionEvidenceV2Adapter.from_path(root), run_label="A"
    )
    assert observed.manifest["candidate_pool_policy"] == "full_source"
    assert observed.canonical.source.contract.candidate_pool_policy == "full_source"

    output = tmp_path / "source"
    replay_main(
        [
            "pack",
            "--run",
            f"v2={root}",
            "--total-rollouts",
            "1",
            "--out-dir",
            str(output),
        ]
    )
    registry = json.loads((output / "run_registry.json").read_text(encoding="utf-8"))
    assert registry["runs"][0]["source_candidate_pool_policy"] == "full_source"
    manifest = json.loads(
        (output / "diagnostic_manifest.json").read_text(encoding="utf-8")
    )
    assert manifest["compatibility_signature"]["candidate_pool_policy"] == (
        "full_source"
    )

    from tools.tt_canonical_selector.derive import main as derive_main

    audit = tmp_path / "audit"
    derive_main(
        [
            "replay",
            "--source-dir",
            str(output),
            "--max-lambda-policy",
            'fixed={"type":"constant","value":0.5}',
            "--out-dir",
            str(audit),
        ]
    )
    audit_registry = json.loads(
        (audit / "run_registry.json").read_text(encoding="utf-8")
    )
    evaluated = [
        row["canonical_profile"]
        for row in audit_registry["profiles"]
        if row["canonical_profile"]["allocation_type"] == "max"
    ]
    assert evaluated and all(
        row["candidate_pool_policy"] == "full_source" for row in evaluated
    )
