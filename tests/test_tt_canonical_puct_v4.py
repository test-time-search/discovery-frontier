from __future__ import annotations

import hashlib
import json
import shutil
from pathlib import Path
from types import SimpleNamespace

import pytest

import test_tt_execution_evidence_v2_runtime as runtime_fixture
from tools.tt_canonical_selector import derive, inspect, plot, replay
from tools.tt_canonical_selector.common import (
    ALL_AUDIT_PAYLOAD_SCHEMAS,
    MANIFEST_FILE,
    ONLINE_AUDIT_SCHEMA_VERSION,
    ONLINE_CORE_PAYLOAD_SCHEMAS,
    PUCT_ONLINE_AUDIT_SCHEMA_VERSION,
    PUCT_ONLINE_PAYLOAD_CONTRACT_ID,
    PUCT_ONLINE_V4_PAYLOAD_SCHEMAS,
    QUALITY_PARITY_FILE,
    SOURCE_CANDIDATE_SNAPSHOTS_FILE,
    SOURCE_PARENT_SELECTIONS_FILE,
    atomic_write_json,
    canonical_json_bytes,
    semantic_artifact_id,
    sha256_file,
)
from tools.tt_canonical_selector.evidence import (
    PuctObservedAttempt,
    load_observed_attempt,
)
from tools.tt_canonical_selector.verify import verify_artifact


def _build_raw_puct(
    tmp_path: Path,
    *,
    hard_lineage: bool,
    run_id: str = "synthetic-run",
) -> Path:
    parent_selector = "puct_hard_lineage" if hard_lineage else "puct_no_lineage"
    gym = runtime_fixture._make_puct_gym(
        tmp_path,
        label=parent_selector,
        parent_selector=parent_selector,
    )
    if hard_lineage:
        sampler = gym._tt_sampler
        sampler._states = []
        sampler._initial_states = []
        sampler._n = {}
        sampler._m = {}
        sampler._T = 0
        root = runtime_fixture._initial_state("lineage_root", 1.0)
        sampler.add_initial_state(root, save=False)
        child = runtime_fixture.TTState(
            id="lineage_child",
            program_id="program_lineage_child",
            parent_state_id=root.id,
            timestep=1,
            value=5.0,
            raw_score=5.0,
            code="code_lineage_child",
            construction=["lineage_child"],
        )
        sampler.update(child, root.id, save=False)
        grandchild = runtime_fixture.TTState(
            id="lineage_grandchild",
            program_id="program_lineage_grandchild",
            parent_state_id=child.id,
            timestep=2,
            value=4.0,
            raw_score=4.0,
            code="code_lineage_grandchild",
            construction=["lineage_grandchild"],
        )
        sampler.update(grandchild, child.id, save=False)
        sampler._n = {}
        sampler._m = {}
        sampler._T = 0
        sampler.cfg.topk_children = 100
        gym._tt_execution_evidence_v2_insertion_indices.update(
            {root.id: 0, child.id: 1, grandchild.id: 2}
        )
        requested = 2
    else:
        initial_b = next(
            state for state in gym._tt_sampler._states if state.id == "initial_b"
        )
        initial_b.value = 3.0
        initial_b.raw_score = 3.0
        gym._tt_sampler._n["initial_a"] = 2
        gym._tt_sampler._T = 2
        requested = 4
    raw_root = tmp_path / f"raw-{parent_selector}"
    runtime_fixture.SingleTaskEvolvingGym.begin_tt_execution_rollout(
        gym,
        rollout_id=0,
        run_id=run_id,
        expected_rollouts_per_parent=1,
        requested_parent_batch_size=requested,
        evidence_output_root=str(raw_root),
        execution_attempt_uuid=f"{parent_selector}-attempt",
    )
    selected = runtime_fixture.SingleTaskEvolvingGym._sample_tt_states(
        gym,
        requested,
        lineage_blocking=hard_lineage,
    )
    runtime_fixture._record_children(
        gym,
        selected,
        rollout_id=0,
        children_per_parent=1,
    )
    session = gym._tt_execution_evidence_v2
    artifact_root = Path(session.artifact_root)
    for child_attempt_id in sorted(session._child_attempt_ids):
        session.record_child_disposition(
            child_attempt_id=child_attempt_id,
            entered_train_batch=True,
            train_reward_values={"train_reward": 1.0},
            train_reward_source_key="reward",
            response="",
            response_length=0,
            response_cap_truncated=False,
            operational={},
            sampler_update={},
        )
    runtime_fixture.SingleTaskEvolvingGym.flush_tt_sampler_execution(gym, 0)
    return artifact_root


def _derive_v4(raw_root: Path, out_dir: Path) -> dict:
    result = derive.main(
        [
            "online",
            "--run",
            f"puct={raw_root}",
            "--total-rollouts",
            "1",
            "--raw-score-direction",
            "maximize",
            "--raw-score-thresholds",
            "0",
            "--out-dir",
            str(out_dir),
        ]
    )
    assert isinstance(result, dict)
    return result


def _rewrite_jsonl(
    artifact_dir: Path,
    basename: str,
    mutate,
) -> None:
    path = artifact_dir / basename
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
    mutate(rows)
    path.write_bytes(b"".join(canonical_json_bytes(row) + b"\n" for row in rows))
    manifest_path = artifact_dir / MANIFEST_FILE
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    payload = next(row for row in manifest["payloads"] if row["basename"] == basename)
    payload["record_count"] = len(rows)
    payload["byte_count"] = path.stat().st_size
    payload["sha256"] = sha256_file(path)
    manifest["artifact_id"] = semantic_artifact_id(manifest, excluded_fields=set())
    atomic_write_json(manifest_path, manifest)


def _rebind_source_fingerprints(artifact_dir: Path) -> None:
    def read_rows(basename: str) -> list[dict]:
        return [
            json.loads(line)
            for line in (artifact_dir / basename)
            .read_text(encoding="utf-8")
            .splitlines()
        ]

    batches = read_rows("source_selection_batches.jsonl")
    candidates = read_rows(SOURCE_CANDIDATE_SNAPSHOTS_FILE)
    fingerprints = read_rows("run_fingerprint.jsonl")
    registry_path = artifact_dir / "run_registry.json"
    registry = json.loads(registry_path.read_text(encoding="utf-8"))
    for run in registry["runs"]:
        run_id = run["run_id"]
        run_batches = sorted(
            (row for row in batches if row["run_id"] == run_id),
            key=lambda row: (
                int(row["rollout_id"]),
                str(row["attempt_uuid"]),
                str(row["selection_batch_id"]),
            ),
        )
        run_candidates = sorted(
            (row for row in candidates if row["run_id"] == run_id),
            key=lambda row: (
                int(row["rollout_id"]),
                str(row["attempt_uuid"]),
                str(row["selection_batch_id"]),
                int(row["selection_rank"]),
            ),
        )
        fingerprint = "sha256:" + hashlib.sha256(
            canonical_json_bytes(
                {
                    "selection_batches": run_batches,
                    "candidate_snapshots": run_candidates,
                }
            )
        ).hexdigest()
        run["source_fingerprint"] = fingerprint
        fingerprint_row = next(
            row for row in fingerprints if row["run_id"] == run_id
        )
        fingerprint_row["source_fingerprint"] = fingerprint

    fingerprint_path = artifact_dir / "run_fingerprint.jsonl"
    fingerprint_path.write_bytes(
        b"".join(canonical_json_bytes(row) + b"\n" for row in fingerprints)
    )
    atomic_write_json(registry_path, registry)
    manifest_path = artifact_dir / MANIFEST_FILE
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    for basename in ("run_fingerprint.jsonl", "run_registry.json"):
        path = artifact_dir / basename
        payload = next(
            row for row in manifest["payloads"] if row["basename"] == basename
        )
        payload["record_count"] = (
            len(fingerprints) if basename.endswith(".jsonl") else 1
        )
        payload["byte_count"] = path.stat().st_size
        payload["sha256"] = sha256_file(path)
    manifest["artifact_id"] = semantic_artifact_id(
        manifest, excluded_fields=set()
    )
    atomic_write_json(manifest_path, manifest)


def _inspection_args(artifact_dir: Path) -> SimpleNamespace:
    registry = json.loads((artifact_dir / "run_registry.json").read_text())
    run = registry["runs"][0]
    profile = registry["profiles"][0]
    batch = json.loads(
        (artifact_dir / "source_selection_batches.jsonl")
        .read_text(encoding="utf-8")
        .splitlines()[0]
    )
    return SimpleNamespace(
        input_dir=artifact_dir,
        source_dir=None,
        run_id=run["run_id"],
        rollout_id=batch["rollout_id"],
        attempt_uuid=batch["attempt_uuid"],
        selection_batch_id=batch["selection_batch_id"],
        evaluated_profile_id=profile["profile_id"],
        selector_slot=None,
        preview_limit=1,
    )


def test_puct_v4_no_lineage_end_to_end_and_capability_boundaries(tmp_path) -> None:
    raw_root = _build_raw_puct(tmp_path, hard_lineage=False)
    observed = load_observed_attempt(raw_root)
    assert isinstance(observed, PuctObservedAttempt)
    fallback = next(
        row for row in observed.canonical.candidates if row.state_id == "initial_a"
    )
    assert fallback.visit_count == 2
    assert fallback.puct_m is None
    assert fallback.q_source == "state_value_fallback"

    artifact_dir = tmp_path / "audit-v4"
    manifest = _derive_v4(raw_root, artifact_dir)
    assert manifest["schema_version"] == PUCT_ONLINE_AUDIT_SCHEMA_VERSION
    assert manifest["payload_contract_id"] == PUCT_ONLINE_PAYLOAD_CONTRACT_ID
    assert {row["basename"] for row in manifest["payloads"]} == set(
        PUCT_ONLINE_V4_PAYLOAD_SCHEMAS
    )
    assert manifest["artifact_id"] == semantic_artifact_id(
        manifest, excluded_fields=set()
    )
    verified = verify_artifact(artifact_dir)
    assert verified["status"] == "verified"

    inspected = inspect.inspect_location(_inspection_args(artifact_dir))
    assert inspected["schema_version"] == "canonical_selector_puct_inspection_v1"
    assert inspected["selection_reconstruction"]["decision_match"] is True
    assert len(inspected["winner_details"]) == 3
    assert all(
            {
                "selection_rank",
                "selection_score",
                "puct_q",
                "rank_prior",
                "puct_bonus",
                "visit_count_n",
            }
        <= set(row)
        for row in inspected["winner_details"]
    )

    with pytest.raises(replay.ReplaySourceError, match="PUCT replay unsupported"):
        replay._adapter_contract(observed)
    with pytest.raises(plot.PlotError, match="PUCT plotting deferred"):
        plot._load_artifact(artifact_dir, schema=plot.ONLINE_SCHEMA)

    assert ONLINE_AUDIT_SCHEMA_VERSION == "canonical_online_audit_v3"
    assert SOURCE_CANDIDATE_SNAPSHOTS_FILE not in ONLINE_CORE_PAYLOAD_SCHEMAS


def test_puct_v4_hard_lineage_inspection_reconstructs_blockers(tmp_path) -> None:
    raw_root = _build_raw_puct(tmp_path, hard_lineage=True)
    artifact_dir = tmp_path / "hard-audit-v4"
    _derive_v4(raw_root, artifact_dir)
    verify_artifact(artifact_dir)

    inspected = inspect.inspect_location(_inspection_args(artifact_dir))
    reconstruction = inspected["selection_reconstruction"]
    assert reconstruction["reconstructed_selected_state_ids"] == ["lineage_child"]
    decisions = {
        row["candidate_state_id"]: row
        for row in reconstruction["candidate_decisions"]
    }
    assert decisions["lineage_grandchild"] == {
        "candidate_state_id": "lineage_grandchild",
        "selection_rank": decisions["lineage_grandchild"]["selection_rank"],
        "decision": "hard_lineage_blocked",
        "selected_slot": None,
        "blocking_selected_state_id": "lineage_child",
        "lineage_relation": "descendant",
    }
    assert decisions["lineage_root"]["decision"] == "hard_lineage_blocked"
    assert decisions["lineage_root"]["lineage_relation"] == "ancestor"


@pytest.mark.parametrize(
    "tamper",
    (
        "typed",
        "batch_typed",
        "allocation_typed",
        "parent_flat",
        "lineage",
        "snapshot_fk",
    ),
)
def test_puct_v4_public_verify_rejects_semantic_tamper(tmp_path, tamper) -> None:
    raw_root = _build_raw_puct(tmp_path, hard_lineage=True)
    original = tmp_path / "original-v4"
    _derive_v4(raw_root, original)
    artifact_dir = tmp_path / f"tampered-{tamper}"
    shutil.copytree(original, artifact_dir)

    if tamper == "typed":
        def mutate(rows):
            rows[0]["typed_extensions"][0]["payload"]["puct_bonus"] += 1.0

        _rewrite_jsonl(artifact_dir, SOURCE_CANDIDATE_SNAPSHOTS_FILE, mutate)
        match = "typed/flat parity"
    elif tamper == "batch_typed":
        def mutate(rows):
            rows[0]["typed_extensions"][0]["payload"]["puct_T"] += 1

        _rewrite_jsonl(artifact_dir, "source_selection_batches.jsonl", mutate)
        match = "batch typed/flat parity"
    elif tamper == "allocation_typed":
        def mutate(rows):
            rows[0]["typed_extensions"][0]["payload"]["selected"] = False

        _rewrite_jsonl(artifact_dir, "allocation_trace.jsonl", mutate)
        match = "allocation typed/flat parity"
    elif tamper == "parent_flat":
        def mutate(rows):
            rows[0]["puct_bonus"] += 1.0

        _rewrite_jsonl(artifact_dir, SOURCE_PARENT_SELECTIONS_FILE, mutate)
        match = "parent/candidate selection parity"
    elif tamper == "lineage":
        def mutate(rows):
            row = next(
                item for item in rows if item["candidate_state_id"] == "lineage_grandchild"
            )
            row["historical_lineage_path"] = ["lineage_root", "lineage_grandchild"]
            row["historical_depth"] = 1
            row["historical_parent_state_id"] = "lineage_root"

        _rewrite_jsonl(artifact_dir, SOURCE_CANDIDATE_SNAPSHOTS_FILE, mutate)
        match = "source state facts"
    else:
        def mutate(rows):
            rows[0]["candidate_snapshot_id"] = "wrong-snapshot"

        _rewrite_jsonl(artifact_dir, "allocation_trace.jsonl", mutate)
        match = "allocation verification"

    with pytest.raises(Exception, match=match):
        verify_artifact(artifact_dir)


@pytest.mark.parametrize(
    "tamper", ("candidate_slot", "parent_lineage_source", "batch_profile_k")
)
def test_puct_v4_public_verify_rejects_rehashed_cross_table_tamper(
    tmp_path, tamper
) -> None:
    raw_root = _build_raw_puct(tmp_path, hard_lineage=False)
    artifact_dir = tmp_path / f"rehashed-{tamper}"
    _derive_v4(raw_root, artifact_dir)

    if tamper == "candidate_slot":
        def mutate(rows):
            rows[0]["selected_slot"] = 99

        _rewrite_jsonl(artifact_dir, SOURCE_CANDIDATE_SNAPSHOTS_FILE, mutate)
        _rebind_source_fingerprints(artifact_dir)
        match = "candidate selected-slot recomputation"
    elif tamper == "parent_lineage_source":
        def mutate(rows):
            rows[0]["lineage_path_source"] = "tampered_source"

        _rewrite_jsonl(artifact_dir, SOURCE_PARENT_SELECTIONS_FILE, mutate)
        match = "parent/candidate selection parity"
    else:
        def mutate_batch(rows):
            rows[0]["requested_parent_count"] = 5
            rows[0]["typed_extensions"][0]["payload"]["resolved_k"] = 5

        def mutate_selection(rows):
            rows[0]["requested_parent_count"] = 5

        _rewrite_jsonl(
            artifact_dir, "source_selection_batches.jsonl", mutate_batch
        )
        _rewrite_jsonl(artifact_dir, "selection_sets.jsonl", mutate_selection)
        _rebind_source_fingerprints(artifact_dir)
        match = "batch/profile requested_parent_count parity"

    with pytest.raises(Exception, match=match):
        verify_artifact(artifact_dir)


def test_puct_v4_rejects_undeclared_known_payload(tmp_path) -> None:
    raw_root = _build_raw_puct(tmp_path, hard_lineage=False)
    artifact_dir = tmp_path / "audit-v4-extra"
    _derive_v4(raw_root, artifact_dir)
    extra_path = artifact_dir / QUALITY_PARITY_FILE
    extra_path.write_text("", encoding="utf-8")
    manifest_path = artifact_dir / MANIFEST_FILE
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["payloads"].append(
        {
            "basename": QUALITY_PARITY_FILE,
            "byte_count": 0,
            "record_count": 0,
            "schema": ALL_AUDIT_PAYLOAD_SCHEMAS[QUALITY_PARITY_FILE],
            "sha256": sha256_file(extra_path),
        }
    )
    manifest["payloads"].sort(key=lambda row: row["basename"])
    for field in ("owned_files", "cleanup_owned_files"):
        manifest[field].append(QUALITY_PARITY_FILE)
        manifest[field].sort()
    manifest["artifact_id"] = semantic_artifact_id(
        manifest, excluded_fields=set()
    )
    atomic_write_json(manifest_path, manifest)

    with pytest.raises(
        Exception,
        match="payload set mismatch|undeclared known payload|unknown or mismatched optional payload",
    ):
        verify_artifact(artifact_dir)


def test_puct_v4_rejects_contract_and_artifact_identity_tamper(tmp_path) -> None:
    raw_root = _build_raw_puct(tmp_path, hard_lineage=False)
    original = tmp_path / "identity-original-v4"
    _derive_v4(raw_root, original)

    wrong_contract = tmp_path / "wrong-contract-v4"
    shutil.copytree(original, wrong_contract)
    manifest_path = wrong_contract / MANIFEST_FILE
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["payload_contract_id"] = "unknown_puct_contract"
    manifest["artifact_id"] = semantic_artifact_id(
        manifest, excluded_fields=set()
    )
    atomic_write_json(manifest_path, manifest)
    with pytest.raises(Exception, match="payload_contract_id"):
        verify_artifact(wrong_contract)

    wrong_artifact_id = tmp_path / "wrong-artifact-id-v4"
    shutil.copytree(original, wrong_artifact_id)
    manifest_path = wrong_artifact_id / MANIFEST_FILE
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["artifact_id"] = "sha256:" + "0" * 64
    atomic_write_json(manifest_path, manifest)
    with pytest.raises(Exception, match="artifact_id"):
        verify_artifact(wrong_artifact_id)


def test_puct_v4_combines_no_lineage_and_hard_lineage_runs(tmp_path) -> None:
    no_lineage = _build_raw_puct(
        tmp_path,
        hard_lineage=False,
        run_id="synthetic-puct-no-lineage",
    )
    hard_lineage = _build_raw_puct(
        tmp_path,
        hard_lineage=True,
        run_id="synthetic-puct-hard-lineage",
    )
    artifact_dir = tmp_path / "combined-puct-v4"
    manifest = derive.main(
        [
            "online",
            "--run",
            f"no={no_lineage}",
            "--run",
            f"hard={hard_lineage}",
            "--total-rollouts",
            "1",
            "--raw-score-direction",
            "maximize",
            "--raw-score-thresholds",
            "0",
            "--out-dir",
            str(artifact_dir),
        ]
    )
    assert manifest["schema_version"] == PUCT_ONLINE_AUDIT_SCHEMA_VERSION
    registry = json.loads((artifact_dir / "run_registry.json").read_text())
    assert len(registry["runs"]) == 2
    assert len(registry["profiles"]) == 2
    assert verify_artifact(artifact_dir)["status"] == "verified"
