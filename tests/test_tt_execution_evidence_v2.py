from __future__ import annotations

import gzip
import json
import sys
from dataclasses import replace
from pathlib import Path

import pytest


ROOT = Path(__file__).resolve().parents[1]
OPENEVOLVE_ROOT = ROOT / "openevolve_adapted"
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(OPENEVOLVE_ROOT) not in sys.path:
    sys.path.insert(0, str(OPENEVOLVE_ROOT))

from openevolve.evolving_gym.execution_evidence import (  # noqa: E402
    AllocationStepEvidence,
    ArchiveMembershipEvidence,
    AttemptEvidence,
    CandidateSnapshotEvidence,
    ChildAttemptEvidence,
    ComponentKind,
    DEFAULT_COMPRESSION_LEVEL,
    EvidenceContractError,
    EvidenceReference,
    EvidenceStatus,
    ExecutionEvidenceReader,
    ExecutionEvidenceWriter,
    FeatureValue,
    ImmutableStateEvidence,
    NullExecutionEvidenceSink,
    ParentSelectionEvidence,
    RecordKind,
    RunEvidence,
    RuntimeEventEvidence,
    SelectionBatchEvidence,
    StateRole,
    StrategyComponent,
    TypedExtension,
)


def _run() -> RunEvidence:
    component_ids = {
        ComponentKind.CANDIDATE_SOURCE: "archive.snapshot",
        ComponentKind.QUALITY_MODEL: "dft.two_branch",
        ComponentKind.POOL_POLICY: "quality.top_m",
        ComponentKind.ALLOCATOR: "coverage.max",
        ComponentKind.RUNTIME_UPDATE_POLICY: "archive.standard",
    }
    return RunEvidence(
        run_id="run-a",
        task_id="erdos",
        total_rollouts=50,
        components=tuple(
            StrategyComponent(
                kind=kind,
                component_id=component_ids[kind],
                version="v1",
                configuration={"enabled": True},
            )
            for kind in ComponentKind
        ),
        configuration={"sampling_count": 1},
        provenance={"revision": "abc123"},
        started_at_unix_s=1_700_000_000.0,
        extensions=(
            TypedExtension(
                "tt.state_evidence_contract", "v2",
                {"archive_membership": "snapshot_scoped_v1", "state_fact": "immutable_v2"},
            ),
        ),
    )


def _records():
    attempt = AttemptEvidence(
        attempt_id="attempt-0",
        rollout_id=0,
        attempt_index=0,
        invocation_id="invocation-0",
    )
    batch = SelectionBatchEvidence(
        selection_batch_id="batch-0",
        attempt_id=attempt.attempt_id,
        call_index=0,
        requested_parent_count=1,
        sampling_count=1,
        attestations=(
            TypedExtension(
                extension_type="allocator.policy_resolution",
                schema_version="v1",
                payload={"effective_weight": 0.5, "progress": 0.0},
            ),
        ),
    )
    state = ImmutableStateEvidence(
        state_id="initial-0",
        role=StateRole.BOOTSTRAP,
        historical_parent_state_id=None,
        historical_depth=0,
        historical_path_source="runtime.state",
        origin_child_attempt_id=None,
        origin_child_attempt_scope="unavailable",
        insertion_ordinal=0,
    )
    candidate = CandidateSnapshotEvidence(
        candidate_snapshot_id="candidate-0",
        selection_batch_id=batch.selection_batch_id,
        state_id=state.state_id,
        archive_index=0,
        state_value=0.25,
        ranking_depth=0,
        quality_score=0.75,
        quality_rank=1,
        pool_rank=1,
        quality_tie_group_size=1,
        prior_score=0.25,
        allocation_features=(FeatureValue("__tt_problem_root__", 1.0),),
        attestations=(
            TypedExtension(
                extension_type="quality.evidence",
                schema_version="v1",
                payload={"branch": "frontier_prior", "exact_count": 0},
            ),
        ),
    )
    allocation = AllocationStepEvidence(
        allocation_step_id="allocation-0-0",
        selection_batch_id=batch.selection_batch_id,
        slot=0,
        candidate_snapshot_id=candidate.candidate_snapshot_id,
        marginal_gain=1.0,
        allocation_score=0.875,
        slot_rank=1,
        residual_before=(FeatureValue("__tt_problem_root__", 1.0),),
        residual_after=(FeatureValue("__tt_problem_root__", 0.5),),
    )
    selection = ParentSelectionEvidence(
        parent_selection_id="selection-0",
        selection_batch_id=batch.selection_batch_id,
        slot=0,
        candidate_snapshot_id=candidate.candidate_snapshot_id,
        selection_status="realized",
        selection_status_reason=None,
    )
    child = ChildAttemptEvidence(
        child_attempt_id="child-0",
        attempt_id=attempt.attempt_id,
        parent_selection_id=selection.parent_selection_id,
        parent_state_id=state.state_id,
        expected_bundle_index=0,
        generated_state_id=None,
        reward=1.0,
        objective_value=0.125,
        correctness=True,
        evaluation_status="completed",
        infrastructure_status="ok",
    )
    event = RuntimeEventEvidence(
        runtime_event_id="event-0",
        attempt_id=attempt.attempt_id,
        event_index=0,
        event_type="parent.selected",
        event_version="v1",
        occurred_at_unix_s=1_700_000_001.0,
        causal_references=(EvidenceReference(RecordKind.CHILD_ATTEMPT, child.child_attempt_id),),
        subject_references=(EvidenceReference(RecordKind.STATE, state.state_id),),
        payload={"accepted": True},
    )
    selection_membership = _membership(
        state.state_id, snapshot_id=batch.selection_batch_id,
        snapshot_phase="selection_input", present=True, archive_index=0,
        retained_parent_state_id=None, retained_depth=0, retention_truncated=False,
    )
    final_membership = replace(
        selection_membership,
        archive_membership_id="attempt-0:final:initial-0",
        snapshot_id="attempt-0:final", snapshot_phase="attempt_final",
    )
    return (attempt, batch, state, candidate, allocation, selection, child, event,
            selection_membership, final_membership)


def _immutable_state(
    state_id: str,
    *,
    parent_state_id: str | None,
    depth: int,
    insertion_ordinal: int,
) -> ImmutableStateEvidence:
    return ImmutableStateEvidence(
        state_id=state_id,
        role=(
            StateRole.BOOTSTRAP
            if parent_state_id is None
            else StateRole.GENERATED
        ),
        historical_parent_state_id=parent_state_id,
        historical_depth=depth,
        historical_path_source="runtime.state",
        origin_child_attempt_id=None,
        origin_child_attempt_scope="unavailable",
        insertion_ordinal=insertion_ordinal,
        extensions=(TypedExtension("tt.state", "v2", {"program_id": state_id}),),
    )


def _membership(
    state_id: str,
    *,
    snapshot_id: str,
    snapshot_phase: str,
    present: bool,
    archive_index: int | None,
    retained_parent_state_id: str | None,
    retained_depth: int | None,
    retention_truncated: bool | None,
) -> ArchiveMembershipEvidence:
    return ArchiveMembershipEvidence(
        archive_membership_id=f"{snapshot_id}:archive_membership:{state_id}",
        attempt_id="attempt-0",
        snapshot_id=snapshot_id,
        snapshot_phase=snapshot_phase,
        state_id=state_id,
        present=present,
        archive_index_current=archive_index,
        retained_parent_state_id=retained_parent_state_id,
        retained_depth=retained_depth,
        retained_path_source="runtime.archive" if present else None,
        retention_truncated=retention_truncated,
        extensions=(
            TypedExtension(
                "tt.archive_membership",
                "v1",
                {"membership_semantics": "snapshot_exact"},
            ),
        ),
    )


def _write_state_contract_v2(
    root: Path,
    *,
    states: tuple[ImmutableStateEvidence, ...],
    selection_memberships: tuple[ArchiveMembershipEvidence, ...],
    final_memberships: tuple[ArchiveMembershipEvidence, ...],
) -> ExecutionEvidenceWriter:
    records = _records()
    writer = ExecutionEvidenceWriter(root, _run())
    writer.write(records[0])
    writer.write(records[1])
    for state in states:
        writer.write(state)
    for membership in (*selection_memberships, *final_memberships):
        writer.write(membership)
    for record in records[3:8]:
        writer.write(record)
    return writer


def test_writer_and_reader_round_trip_every_source_and_attestation_kind(tmp_path):
    evidence_dir = tmp_path / "evidence"
    records = _records()
    writer = ExecutionEvidenceWriter(evidence_dir, _run())
    assert writer.compression_level == DEFAULT_COMPRESSION_LEVEL == 6
    for record in records:
        writer.write(record)
    manifest = writer.complete()

    assert manifest.status is EvidenceStatus.COMPLETE
    assert {table.record_kind: table.row_count for table in manifest.tables} == {
        kind: 2 if kind is RecordKind.ARCHIVE_MEMBERSHIP else 1
        for kind in RecordKind
    }
    assert all(table.path.endswith(".jsonl.gz") for table in manifest.tables)
    assert all(table.stored_bytes > 0 for table in manifest.tables)

    reader = ExecutionEvidenceReader(evidence_dir)
    observed = tuple(
        record for kind in RecordKind for record in reader.iter_records(kind)
    )
    assert observed == (records[0], records[1], records[2], *records[8:], *records[3:8])
    assert reader.manifest.run.components[3].kind is ComponentKind.ALLOCATOR
    assert reader.manifest.run.configuration["sampling_count"] == 1


@pytest.mark.parametrize(
    ("root_ordinal", "child_ordinal", "expected_error"),
    (
        (0, 0, "state insertion ordinals are not unique"),
        (1, 0, "historical parent insertion ordinal is not earlier than child"),
    ),
)
def test_state_contract_v2_rejects_duplicate_or_out_of_order_insertions(
    tmp_path,
    root_ordinal,
    child_ordinal,
    expected_error,
):
    states = (
        _immutable_state(
            "initial-0",
            parent_state_id=None,
            depth=0,
            insertion_ordinal=root_ordinal,
        ),
        _immutable_state(
            "child-1",
            parent_state_id="initial-0",
            depth=1,
            insertion_ordinal=child_ordinal,
        ),
    )
    selection = (
        _membership(
            "initial-0",
            snapshot_id="batch-0",
            snapshot_phase="selection_input",
            present=True,
            archive_index=0,
            retained_parent_state_id=None,
            retained_depth=0,
            retention_truncated=False,
        ),
    )
    final = tuple(
        _membership(
            state.state_id,
            snapshot_id="attempt-0:archive:attempt_final",
            snapshot_phase="attempt_final",
            present=False,
            archive_index=None,
            retained_parent_state_id=None,
            retained_depth=None,
            retention_truncated=None,
        )
        for state in states
    )
    writer = _write_state_contract_v2(
        tmp_path / "evidence",
        states=states,
        selection_memberships=selection,
        final_memberships=final,
    )
    with pytest.raises(EvidenceContractError, match=expected_error):
        writer.complete()


@pytest.mark.parametrize("mismatch", ("missing", "extra"))
def test_state_contract_v2_selection_membership_equals_candidate_set(
    tmp_path, mismatch
):
    states = (
        _immutable_state(
            "initial-0", parent_state_id=None, depth=0, insertion_ordinal=0
        ),
        _immutable_state(
            "child-1",
            parent_state_id="initial-0",
            depth=1,
            insertion_ordinal=1,
        ),
    )
    selection_all = tuple(
        _membership(
            state.state_id,
            snapshot_id="batch-0",
            snapshot_phase="selection_input",
            present=True,
            archive_index=index,
            retained_parent_state_id=state.historical_parent_state_id,
            retained_depth=index,
            retention_truncated=False,
        )
        for index, state in enumerate(states)
    )
    selection = () if mismatch == "missing" else selection_all
    final = tuple(
        _membership(
            state.state_id,
            snapshot_id="attempt-0:archive:attempt_final",
            snapshot_phase="attempt_final",
            present=False,
            archive_index=None,
            retained_parent_state_id=None,
            retained_depth=None,
            retention_truncated=None,
        )
        for state in states
    )
    writer = _write_state_contract_v2(
        tmp_path / "evidence",
        states=states,
        selection_memberships=selection,
        final_memberships=final,
    )
    expected = (
        "candidate snapshot lacks selection-input archive membership"
        if mismatch == "missing"
        else "selection-input archive membership lacks a candidate"
    )
    with pytest.raises(EvidenceContractError, match=expected):
        writer.complete()


@pytest.mark.parametrize("violation", ("missing", "duplicate"))
def test_state_contract_v2_requires_exactly_one_final_membership_per_state(
    tmp_path, violation
):
    state = _immutable_state(
        "initial-0", parent_state_id=None, depth=0, insertion_ordinal=0
    )
    selection = (
        _membership(
            state.state_id,
            snapshot_id="batch-0",
            snapshot_phase="selection_input",
            present=True,
            archive_index=0,
            retained_parent_state_id=None,
            retained_depth=0,
            retention_truncated=False,
        ),
    )
    final = _membership(
        state.state_id,
        snapshot_id="attempt-0:archive:attempt_final",
        snapshot_phase="attempt_final",
        present=True,
        archive_index=0,
        retained_parent_state_id=None,
        retained_depth=0,
        retention_truncated=False,
    )
    final_rows = (
        ()
        if violation == "missing"
        else (
            final,
            replace(final, archive_membership_id="duplicate-final-membership"),
        )
    )
    writer = _write_state_contract_v2(
        tmp_path / "evidence",
        states=(state,),
        selection_memberships=selection,
        final_memberships=final_rows,
    )
    expected = (
        "state lacks an attempt-final archive membership"
        if violation == "missing"
        else "duplicate or conflicting archive membership"
    )
    with pytest.raises(EvidenceContractError, match=expected):
        writer.complete()


@pytest.mark.parametrize("invalid_kind", ("non_suffix", "truncation_flag"))
def test_state_contract_v2_rejects_invalid_retained_lineage(tmp_path, invalid_kind):
    states = (
        _immutable_state(
            "initial-0", parent_state_id=None, depth=0, insertion_ordinal=0
        ),
        _immutable_state(
            "middle",
            parent_state_id="initial-0",
            depth=1,
            insertion_ordinal=1,
        ),
        _immutable_state(
            "leaf", parent_state_id="middle", depth=2, insertion_ordinal=2
        ),
    )
    selection = (
        _membership(
            "initial-0",
            snapshot_id="batch-0",
            snapshot_phase="selection_input",
            present=True,
            archive_index=0,
            retained_parent_state_id=None,
            retained_depth=0,
            retention_truncated=False,
        ),
    )
    leaf_parent = "initial-0" if invalid_kind == "non_suffix" else "middle"
    leaf_depth = 1 if invalid_kind == "non_suffix" else 2
    final = (
        _membership(
            "initial-0",
            snapshot_id="attempt-0:archive:attempt_final",
            snapshot_phase="attempt_final",
            present=True,
            archive_index=0,
            retained_parent_state_id=None,
            retained_depth=0,
            retention_truncated=False,
        ),
        _membership(
            "middle",
            snapshot_id="attempt-0:archive:attempt_final",
            snapshot_phase="attempt_final",
            present=True,
            archive_index=1,
            retained_parent_state_id="initial-0",
            retained_depth=1,
            retention_truncated=False,
        ),
        _membership(
            "leaf",
            snapshot_id="attempt-0:archive:attempt_final",
            snapshot_phase="attempt_final",
            present=True,
            archive_index=2,
            retained_parent_state_id=leaf_parent,
            retained_depth=leaf_depth,
            retention_truncated=True,
        ),
    )
    writer = _write_state_contract_v2(
        tmp_path / "evidence",
        states=states,
        selection_memberships=selection,
        final_memberships=final,
    )
    expected = (
        "archive membership retained lineage is not a historical suffix"
        if invalid_kind == "non_suffix"
        else "archive membership retention_truncated is inconsistent"
    )
    with pytest.raises(EvidenceContractError, match=expected):
        writer.complete()


def test_jsonl_schema_has_one_neutral_field_for_each_fact(tmp_path):
    evidence_dir = tmp_path / "evidence"
    writer = ExecutionEvidenceWriter(evidence_dir, _run())
    for record in _records():
        writer.write(record)
    writer.complete()

    with gzip.open(evidence_dir / "candidate_snapshots.jsonl.gz", "rt", encoding="utf-8") as handle:
        payload = json.loads(handle.readline())["record"]

    assert set(payload) == {
        "allocation_features",
        "archive_index",
        "attestations",
        "candidate_snapshot_id",
        "pool_rank",
        "prior_score",
        "quality_rank",
        "quality_score",
        "quality_tie_group_size",
        "ranking_depth",
        "selection_batch_id",
        "state_id",
        "state_value",
    }
    forbidden_fragments = ("lc_", "cnoc", "coverage_ratio", "paper_analysis", "selected_slot")
    assert not any(fragment in key for key in payload for fragment in forbidden_fragments)


def test_streaming_writer_keeps_counts_and_hashes_instead_of_rows(tmp_path):
    evidence_dir = tmp_path / "evidence"
    writer = ExecutionEvidenceWriter(evidence_dir, _run())
    for index in range(2_000):
        writer.write(
            AttemptEvidence(
                attempt_id=f"attempt-{index}",
                rollout_id=index % 50,
                attempt_index=index,
                invocation_id=f"invocation-{index}",
            )
        )
    manifest = writer.complete()
    attempt_table = next(table for table in manifest.tables if table.record_kind is RecordKind.ATTEMPT)

    assert attempt_table.row_count == 2_000
    assert attempt_table.stored_bytes < attempt_table.uncompressed_bytes
    assert list(ExecutionEvidenceReader(evidence_dir).iter_attempts())[-1].attempt_index == 1_999


def test_same_evidence_has_path_independent_bytes_and_hashes(tmp_path):
    roots = (tmp_path / "left" / "evidence", tmp_path / "right" / "moved" / "evidence")
    for root in roots:
        writer = ExecutionEvidenceWriter(root, _run())
        for record in _records():
            writer.write(record)
        writer.complete()

    left_files = {path.name: path.read_bytes() for path in roots[0].iterdir()}
    right_files = {path.name: path.read_bytes() for path in roots[1].iterdir()}
    assert left_files == right_files


def test_historical_and_retained_lineage_are_normalized_independently(tmp_path):
    evidence_dir = tmp_path / "evidence"
    root = _records()[2]
    middle = _immutable_state("middle", parent_state_id=root.state_id, depth=1, insertion_ordinal=1)
    leaf = _immutable_state("leaf", parent_state_id="middle", depth=2, insertion_ordinal=2)
    memberships = (
        _membership(root.state_id, snapshot_id="attempt-0:final", snapshot_phase="attempt_final",
                    present=True, archive_index=0, retained_parent_state_id=None,
                    retained_depth=0, retention_truncated=False),
        _membership("middle", snapshot_id="attempt-0:final", snapshot_phase="attempt_final",
                    present=False, archive_index=None, retained_parent_state_id=None,
                    retained_depth=None, retention_truncated=None),
        _membership("leaf", snapshot_id="attempt-0:final", snapshot_phase="attempt_final",
                    present=True, archive_index=1, retained_parent_state_id=None,
                    retained_depth=0, retention_truncated=True),
    )
    writer = ExecutionEvidenceWriter(evidence_dir, _run())
    for record in (_records()[0], root, middle, leaf, *memberships):
        writer.write(record)
    writer.complete()

    reader = ExecutionEvidenceReader(evidence_dir)
    observed_leaf = list(reader.iter_states())[-1]
    observed_membership = list(reader.iter_archive_memberships())[-1]
    assert observed_leaf.historical_parent_state_id == "middle"
    assert observed_leaf.historical_depth == 2
    assert observed_membership.retained_parent_state_id is None
    assert observed_membership.retained_depth == 0
    assert observed_membership.retention_truncated is True
    with gzip.open(evidence_dir / "states.jsonl.gz", "rt", encoding="utf-8") as handle:
        serialized = [json.loads(line)["record"] for line in handle]
    assert all("historical_lineage_path" not in row for row in serialized)
    assert all("retained_parent_state_id" not in row for row in serialized)
    assert all("retained_depth" not in row for row in serialized)


@pytest.mark.parametrize("extension_version", [None, "v1"])
def test_storage_requires_immutable_state_contract(tmp_path, extension_version):
    run = _run()
    extensions = (() if extension_version is None else
                  (replace(run.extensions[0], schema_version=extension_version),))
    with pytest.raises(EvidenceContractError, match="state-evidence.*contract"):
        ExecutionEvidenceWriter(tmp_path / "rejected", replace(run, extensions=extensions))
    assert not (tmp_path / "rejected").exists()

    writer = ExecutionEvidenceWriter(tmp_path / "evidence", run)
    writer.complete()
    manifest_path = tmp_path / "evidence" / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    manifest["run"]["extensions"] = ([] if extension_version is None else
        [{**manifest["run"]["extensions"][0], "schema_version": extension_version}])
    manifest_path.write_text(json.dumps(manifest))
    with pytest.raises(EvidenceContractError, match="state-evidence.*contract"):
        ExecutionEvidenceReader(tmp_path / "evidence")


def test_reader_rejects_combined_state_fields(tmp_path):
    writer = ExecutionEvidenceWriter(tmp_path / "evidence", _run())
    for record in _records():
        writer.write(record)
    writer.complete()
    state_path = tmp_path / "evidence" / "states.jsonl.gz"
    with gzip.open(state_path, "rt") as stream:
        row = json.loads(stream.readline())
    row["record"]["archive_index_at_insertion"] = 0
    with gzip.open(state_path, "wt") as stream:
        stream.write(json.dumps(row) + "\n")
    reader = ExecutionEvidenceReader(
        tmp_path / "evidence", verify_integrity=False, validate_semantics=False,
    )
    with pytest.raises(EvidenceContractError, match="field mismatch.*archive_index_at_insertion"):
        next(reader.iter_states())


def test_complete_rejects_duplicate_core_identity(tmp_path):
    evidence_dir = tmp_path / "evidence"
    writer = ExecutionEvidenceWriter(evidence_dir, _run())
    attempt = _records()[0]
    writer.write(attempt)
    writer.write(attempt)
    with pytest.raises(EvidenceContractError, match="duplicate or conflicting attempt id"):
        writer.complete()

    reader = ExecutionEvidenceReader(evidence_dir, require_complete=False)
    assert reader.manifest.status is EvidenceStatus.INCOMPLETE
    assert reader.manifest.incomplete_reason.startswith("semantic validation failed:")


@pytest.mark.parametrize(
    ("mutate_records", "expected_error"),
    (
        (
            lambda records: (records[0], replace(records[3], selection_batch_id="missing-batch")),
            "candidate snapshot references a missing selection batch",
        ),
        (
            lambda records: (
                records[0],
                records[1],
                replace(records[5], candidate_snapshot_id="missing-candidate"),
            ),
            "parent selection references a missing or cross-batch candidate",
        ),
        (
            lambda records: (
                records[0],
                replace(
                    records[6],
                    parent_selection_id="missing-selection",
                    parent_state_id=None,
                ),
            ),
            "child attempt references a missing parent selection",
        ),
            (
                lambda records: (
                    records[0],
                    records[9],
                    replace(
                        records[2],
                        origin_child_attempt_id="missing-child",
                        origin_child_attempt_scope="local_attempt",
                    ),
                ),
                "state references a missing origin child attempt",
            ),
    ),
)
def test_complete_rejects_orphan_core_references(tmp_path, mutate_records, expected_error):
    writer = ExecutionEvidenceWriter(tmp_path / "evidence", _run())
    for record in mutate_records(_records()):
        writer.write(record)
    with pytest.raises(EvidenceContractError, match=expected_error):
        writer.complete()


def test_parent_selection_requires_matching_rank_one_allocation_attestation(tmp_path):
    writer = ExecutionEvidenceWriter(tmp_path / "evidence", _run())
    records = _records()
    for index in (0, 1, 2, 3, 5, 8, 9):
        writer.write(records[index])
    with pytest.raises(EvidenceContractError, match="not attested as the slot winner"):
        writer.complete()


def test_complete_requires_dense_child_bundle_for_every_parent_selection(tmp_path):
    writer = ExecutionEvidenceWriter(tmp_path / "evidence", _run())
    records = list(_records())
    records[1] = replace(records[1], sampling_count=2)
    for record in records:
        writer.write(record)

    with pytest.raises(EvidenceContractError, match="dense complete child bundle"):
        writer.complete()


def test_complete_rejects_duplicate_selection_bundle_index(tmp_path):
    writer = ExecutionEvidenceWriter(tmp_path / "evidence", _run())
    records = _records()
    for record in records:
        writer.write(record)
    writer.write(replace(records[6], child_attempt_id="child-duplicate"))

    with pytest.raises(
        EvidenceContractError,
        match="children.selection_id, children.expected_bundle_index",
    ):
        writer.complete()


def test_complete_requires_child_and_selection_batch_attempt_to_match(tmp_path):
    writer = ExecutionEvidenceWriter(tmp_path / "evidence", _run())
    records = list(_records())
    other_attempt = AttemptEvidence(
        attempt_id="attempt-1",
        rollout_id=1,
        attempt_index=1,
        invocation_id="invocation-1",
    )
    records[6] = replace(records[6], attempt_id=other_attempt.attempt_id)
    writer.write(other_attempt)
    for record in records:
        writer.write(record)

    with pytest.raises(EvidenceContractError, match="selection batch attempt"):
        writer.complete()


def test_finalized_manifest_distinguishes_present_zero_channels_from_missing(tmp_path):
    evidence_dir = tmp_path / "evidence"
    writer = ExecutionEvidenceWriter(evidence_dir, _run())
    writer.write(_records()[0])
    manifest = writer.complete()
    rows = {table.record_kind: table.row_count for table in manifest.tables}
    assert set(rows) == set(RecordKind)
    assert rows[RecordKind.ATTEMPT] == 1
    assert all(
        rows[kind] == 0
        for kind in RecordKind
        if kind is not RecordKind.ATTEMPT
    )

    (evidence_dir / "states.jsonl.gz").unlink()
    with pytest.raises(EvidenceContractError, match="missing evidence table: states.jsonl.gz"):
        ExecutionEvidenceReader(evidence_dir)


def test_reader_fails_closed_after_stored_payload_tampering(tmp_path):
    evidence_dir = tmp_path / "evidence"
    writer = ExecutionEvidenceWriter(evidence_dir, _run())
    writer.write(_records()[0])
    writer.complete()
    table_path = evidence_dir / "attempts.jsonl.gz"
    damaged = bytearray(table_path.read_bytes())
    damaged[len(damaged) // 2] ^= 1
    table_path.write_bytes(damaged)

    with pytest.raises(EvidenceContractError, match="stored hash mismatch"):
        ExecutionEvidenceReader(evidence_dir)


def test_reader_rejects_root_manifest_and_declared_table_symlinks(tmp_path):
    evidence_dir = tmp_path / "evidence"
    writer = ExecutionEvidenceWriter(evidence_dir, _run())
    for record in _records():
        writer.write(record)
    writer.complete()

    root_link = tmp_path / "evidence-link"
    root_link.symlink_to(evidence_dir, target_is_directory=True)
    with pytest.raises(EvidenceContractError, match="root must not be a symlink"):
        ExecutionEvidenceReader(root_link)

    manifest = evidence_dir / "manifest.json"
    real_manifest = tmp_path / "real-manifest.json"
    manifest.replace(real_manifest)
    manifest.symlink_to(real_manifest)
    with pytest.raises(EvidenceContractError, match="manifest must not be a symlink"):
        ExecutionEvidenceReader(evidence_dir)
    manifest.unlink()
    real_manifest.replace(manifest)

    table = evidence_dir / "attempts.jsonl.gz"
    real_table = tmp_path / "real-attempts.jsonl.gz"
    table.replace(real_table)
    table.symlink_to(real_table)
    with pytest.raises(EvidenceContractError, match="table must not be a symlink"):
        ExecutionEvidenceReader(evidence_dir)


def test_complete_leaf_rejects_unknown_files_but_incomplete_preserves_them(tmp_path):
    complete = tmp_path / "complete"
    writer = ExecutionEvidenceWriter(complete, _run())
    for record in _records():
        writer.write(record)
    writer.complete()
    (complete / "unexpected.debug").write_text("preserve me\n", encoding="utf-8")
    with pytest.raises(EvidenceContractError, match="leaf file set mismatch"):
        ExecutionEvidenceReader(complete)

    incomplete = tmp_path / "incomplete"
    writer = ExecutionEvidenceWriter(incomplete, _run())
    writer.write(_records()[0])
    writer.mark_incomplete("synthetic sink failure")
    (incomplete / "failure.debug").write_text("preserve me\n", encoding="utf-8")
    reader = ExecutionEvidenceReader(incomplete, require_complete=False)
    assert reader.manifest.status is EvidenceStatus.INCOMPLETE


def test_context_exception_finalizes_partial_artifact_as_incomplete(tmp_path):
    evidence_dir = tmp_path / "evidence"
    with pytest.raises(RuntimeError, match="synthetic runtime failure"):
        with ExecutionEvidenceWriter(evidence_dir, _run()) as writer:
            writer.write(_records()[0])
            raise RuntimeError("synthetic runtime failure")

    with pytest.raises(EvidenceContractError, match="not complete"):
        ExecutionEvidenceReader(evidence_dir)
    reader = ExecutionEvidenceReader(evidence_dir, require_complete=False)
    assert reader.manifest.status is EvidenceStatus.INCOMPLETE
    assert reader.manifest.incomplete_reason == "RuntimeError: synthetic runtime failure"
    assert len(list(reader.iter_attempts())) == 1


def test_contract_rejects_nonfinite_and_oversized_evidence(tmp_path):
    with pytest.raises(EvidenceContractError, match="non-finite"):
        TypedExtension("debug.values", "v1", {"bad": float("nan")})

    evidence_dir = tmp_path / "evidence"
    writer = ExecutionEvidenceWriter(evidence_dir, _run(), max_record_bytes=256)
    oversized = AttemptEvidence(
        attempt_id="attempt-0",
        rollout_id=0,
        attempt_index=0,
        invocation_id="x" * 1_000,
    )
    with pytest.raises(EvidenceContractError, match="limit is 256"):
        writer.write(oversized)
    manifest = writer.mark_incomplete("oversized source record")
    assert manifest.status is EvidenceStatus.INCOMPLETE


def test_null_sink_is_behaviorally_empty():
    sink = NullExecutionEvidenceSink()
    sink.write(_records()[0])
    sink.flush()
    assert sink.complete() is None
    assert sink.mark_incomplete("ignored") is None


def test_writer_rejects_symlink_leaf_without_touching_target(tmp_path):
    outside = tmp_path / "outside"
    outside.mkdir()
    linked_root = tmp_path / "linked-evidence"
    linked_root.symlink_to(outside, target_is_directory=True)

    with pytest.raises(EvidenceContractError, match="must not traverse a symlink"):
        ExecutionEvidenceWriter(linked_root, _run())

    assert list(outside.iterdir()) == []
