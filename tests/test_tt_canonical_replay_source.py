from __future__ import annotations

import gc
import json
import shutil
import tempfile
import weakref
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pytest

from tests.test_tt_execution_evidence_adapter import _canonical_dft_v2_fixture
from tools.tt_audit_io import read_json, read_jsonl, write_json
from tools.tt_canonical_selector.common import (
    CanonicalSelectorError,
    sha256_file,
    verify_complete_artifact,
)
from tools.tt_canonical_selector.genealogy import (
    PROBLEM_ROOT_ID,
    build_tree_snapshot,
    canonical_genealogy_path,
    genealogy_pair,
)
from tools.tt_canonical_selector.replay import (
    REPLAY_SOURCE_CORE_PAYLOAD_SCHEMAS,
    REPLAY_SOURCE_PAYLOAD_SCHEMAS,
    REPLAY_SOURCE_SCHEMA_VERSION,
    _ReplayRowSpool,
    ReplaySourceError,
    normalize_run_subject_foreign_keys,
    main,
)
import tools.tt_canonical_selector.replay as replay_module


def _record_rollouts(
    root: Path, total: int, allocation_type: str = "max", *, run_id: str = "synthetic-run",
) -> Path:
    """Write a complete registry and its chosen V2 attempts with the runtime writer."""
    from tests.test_tt_execution_evidence_v2_runtime import (
        _begin, _make_gym, _record_children,
    )

    gym = _make_gym(root, label="recorded", allocation_type=allocation_type, evidence_enabled=True)
    gym.tt_total_rollouts = gym._tt_sampler.cfg.total_rollouts = total
    gym.config.template_variables["PROBLEM_TYPE"] = "erdos_min_overlap"
    for rollout_id in range(total):
        _begin(gym, root, rollout_id, f"attempt-{rollout_id}", run_id=run_id)
        selected = gym._sample_tt_states(2, lineage_blocking=False)
        _record_children(gym, selected, rollout_id=rollout_id, children_per_parent=2)
        session = gym._tt_execution_evidence_v2
        samples = [
            SimpleNamespace(
                metadata={"tt_context": {"child_attempt_id": child_id}},
                response="candidate", response_length=1,
                reward={"reward": 0.0, "metrics": {}, "artifacts": {}},
            )
            for child_id in sorted(session._child_attempt_ids)
        ]
        gym.flush_tt_sampler_execution(rollout_id, defer_evidence_completion=True)
        gym.write_tt_execution_evidence_v2_rollout(all_data=[samples], train_data=[samples])
    return root


def test_genealogy_union_keeps_lineage_only_ancestors_and_excludes_bootstrap():
    candidates = [
        {
            "candidate_state_id": "seed-a",
            "historical_lineage_path": ["seed-a"],
            "retained_lineage_path": ["seed-a"],
            "historical_depth": 0,
            "retained_depth": 0,
            "lineage_path_source": "historical_snapshot",
            "lineage_truncated_by_retention": False,
            "is_initial_state": True,
        },
        {
            "candidate_state_id": "leaf",
            "historical_lineage_path": ["seed-a", "dropped", "leaf"],
            "retained_lineage_path": ["leaf"],
            "historical_depth": 2,
            "retained_depth": 0,
            "lineage_path_source": "historical_snapshot",
            "lineage_truncated_by_retention": True,
            "is_initial_state": False,
        },
    ]
    tree = build_tree_snapshot(candidates)
    kinds = {row["state_id"]: row["node_kind"] for row in tree.nodes}
    assert kinds["dropped"] == "lineage_only_ancestor"
    assert tree.rollout_metrics["bootstrap_edge_count"] == 1
    assert tree.rollout_metrics["mean_branching_factor_excluding_bootstrap"] == 1.0
    assert canonical_genealogy_path(["seed-a", "leaf"]) == (
        PROBLEM_ROOT_ID,
        "seed-a",
        "leaf",
    )


def test_genealogy_pair_virtual_root_has_no_initial_grouping_field():
    pair = genealogy_pair(["seed-a"], ["seed-b"])
    assert pair["genealogy_relation"] == "cross_virtual_root"
    assert pair["genealogy_lca_state_id"] == PROBLEM_ROOT_ID
    assert "same_initial_state" not in pair


def test_dynamic_pack_is_portable_and_policy_free(tmp_path: Path):
    run = _canonical_dft_v2_fixture(tmp_path / "arbitrary-run-name")
    out = tmp_path / "source"
    main(
        [
            "pack",
            "--run",
            f"custom-label={run}",
            "--total-rollouts",
            "1",
            "--raw-score-direction",
            "minimize",
            "--raw-score-thresholds",
            "1,0",
            "--out-dir",
            str(out),
        ]
    )
    artifact = verify_complete_artifact(
        out,
        expected_schema=REPLAY_SOURCE_SCHEMA_VERSION,
        expected_payloads=REPLAY_SOURCE_CORE_PAYLOAD_SCHEMAS,
        optional_payloads=REPLAY_SOURCE_PAYLOAD_SCHEMAS,
    )
    assert artifact.manifest["status"] == "complete"
    assert artifact.manifest["resolved_runs"] == [
        {"label": "custom-label", "run_id": "parity-run"}
    ]
    assert artifact.manifest["capabilities"]["source_allocation_trace"] is True
    assert artifact.manifest["capabilities"]["generation_edge_completeness"] == (
        "inserted_event_only"
    )
    assert artifact.manifest["capabilities"]["identified_child_identity_count"] == 2
    assert artifact.manifest["capabilities"]["identified_not_inserted_count"] == 1
    assert "lambda" not in json.dumps(artifact.manifest).lower()
    source_run = json.loads((out / "run_registry.json").read_text())["runs"][0]
    assert source_run["source_allocation_type"] == "max"
    assert source_run["source_normalized_lambda_policy"] == {"type": "constant", "value": 0.5}
    assert source_run["source_quality_formula_id"] == source_run["canonical_replay_formula_id"] == (
        "dft_two_branch_exact_mean_v1"
    )
    fingerprints = [
        json.loads(line)
        for line in (out / "run_fingerprint.jsonl").read_text().splitlines()
    ]
    assert len(fingerprints) == 1
    assert fingerprints[0]["fingerprint"].startswith("sha256:")
    assert "label" not in fingerprints[0]["source_contract"]
    summary = json.loads((out / "summary.json").read_text())
    assert summary["run_summaries"] == [
        {
            **fingerprints[0]["source_evidence_summary"],
            "source_fingerprint": fingerprints[0]["fingerprint"],
        }
    ]
    candidates = [
        json.loads(line)
        for line in (out / "source_candidates.jsonl").read_text().splitlines()
    ]
    assert len(candidates) == 2
    assert all("historical_lineage_path" in row for row in candidates)
    assert all("canonical_genealogy_path" not in row for row in candidates)
    assert all("root_state_id" not in row for row in candidates)
    assert all("same_initial_state" not in row for row in candidates)
    tree = json.loads((out / "source_tree_rollout_metrics.jsonl").read_text())
    assert tree["archive_node_count"] == 2
    assert tree["archive_edge_count"] == 0
    assert tree["new_node_count"] == 2
    assert tree["cumulative_node_count"] == 2
    assert len(read_jsonl(out / "source_generation_edges.jsonl")) == 1


def test_replay_source_and_audit_identity_are_stable_across_raw_path_moves(
    tmp_path: Path,
) -> None:
    first_raw = _canonical_dft_v2_fixture(tmp_path / "first-location" / "raw")
    second_raw = tmp_path / "second-location" / "same-raw"
    shutil.copytree(first_raw, second_raw)
    sources: list[Path] = []
    audits: list[Path] = []
    for ordinal, raw in enumerate((first_raw, second_raw)):
        source = tmp_path / f"source-{ordinal}"
        main(
            [
                "pack",
                "--run",
                f"same-label={raw}",
                "--total-rollouts",
                "1",
                "--out-dir",
                str(source),
            ]
        )
        sources.append(source)

        from tools.tt_canonical_selector.derive import main as derive_main

        audit = tmp_path / f"audit-{ordinal}"
        derive_main(
            [
                "replay",
                "--source-dir",
                str(source),
                "--max-lambda-policy",
                'fixed={"type":"constant","value":0.5}',
                "--out-dir",
                str(audit),
            ]
        )
        audits.append(audit)

    source_manifests = [read_json(path / "diagnostic_manifest.json") for path in sources]
    assert source_manifests[0]["optional_source_paths"] != source_manifests[1][
        "optional_source_paths"
    ]
    assert source_manifests[0]["artifact_id"] == source_manifests[1]["artifact_id"]
    assert sha256_file(sources[0] / "diagnostic_manifest.json") != sha256_file(
        sources[1] / "diagnostic_manifest.json"
    )

    audit_manifests = [read_json(path / "diagnostic_manifest.json") for path in audits]
    assert audit_manifests[0]["source_artifact_id"] == audit_manifests[1][
        "source_artifact_id"
    ]
    assert audit_manifests[0]["source_manifest_sha256"] != audit_manifests[1][
        "source_manifest_sha256"
    ]
    assert audit_manifests[0]["artifact_id"] == audit_manifests[1]["artifact_id"]
    assert (audits[0] / "run_fingerprint.jsonl").read_bytes() == (
        audits[1] / "run_fingerprint.jsonl"
    ).read_bytes()


def test_replay_source_nongating_provenance_and_exact_audit_binding(
    tmp_path: Path,
) -> None:
    run = _canonical_dft_v2_fixture(tmp_path / "raw")
    source = tmp_path / "source"
    main(
        [
            "pack",
            "--run",
            f"portable={run}",
            "--total-rollouts",
            "1",
            "--out-dir",
            str(source),
        ]
    )
    from tools.tt_canonical_selector.derive import main as derive_main

    audit = tmp_path / "audit"
    derive_main(
        [
            "replay",
            "--source-dir",
            str(source),
            "--out-dir",
            str(audit),
        ]
    )
    manifest_path = source / "diagnostic_manifest.json"
    original = read_json(manifest_path)
    artifact_id = original["artifact_id"]
    original["optional_source_paths"] = ["/nongating/moved/raw"]
    write_json(manifest_path, original)
    moved = verify_complete_artifact(
        source,
        expected_schema=REPLAY_SOURCE_SCHEMA_VERSION,
        expected_payloads=REPLAY_SOURCE_CORE_PAYLOAD_SCHEMAS,
        optional_payloads=REPLAY_SOURCE_PAYLOAD_SCHEMAS,
    )
    assert moved.manifest["artifact_id"] == artifact_id

    semantically_tampered = read_json(manifest_path)
    semantically_tampered["evidence_basis"] = "tampered"
    write_json(manifest_path, semantically_tampered)
    with pytest.raises(CanonicalSelectorError, match="artifact_id mismatch"):
        verify_complete_artifact(
            source,
            expected_schema=REPLAY_SOURCE_SCHEMA_VERSION,
            expected_payloads=REPLAY_SOURCE_CORE_PAYLOAD_SCHEMAS,
            optional_payloads=REPLAY_SOURCE_PAYLOAD_SCHEMAS,
        )


def test_pack_rejects_duplicate_labels_before_output(tmp_path: Path):
    run = _canonical_dft_v2_fixture(tmp_path / "run")
    out = tmp_path / "source"
    with pytest.raises(ReplaySourceError, match="labels must be unique"):
        main(
            [
                "pack",
                "--run",
                f"same={run}",
                "--run",
                f"same={run}",
                "--total-rollouts",
                "1",
                "--out-dir",
                str(out),
            ]
        )
    assert not out.exists()


def test_dynamic_multi_run_pack_is_input_order_independent(tmp_path: Path) -> None:
    run_a = _canonical_dft_v2_fixture(tmp_path / "run-a", run_id="run-a-id")
    run_b = _canonical_dft_v2_fixture(tmp_path / "run-b", run_id="run-b-id")
    outputs = []
    for name, specs in (
        ("ab", [("A", run_a), ("B", run_b)]),
        ("ba", [("B", run_b), ("A", run_a)]),
    ):
        out = tmp_path / name
        argv = ["pack"]
        for label, path in specs:
            argv.extend(("--run", f"{label}={path}"))
        argv.extend(("--total-rollouts", "1", "--out-dir", str(out)))
        main(argv)
        outputs.append(out)
    for basename in (
        "run_registry.json",
        "source_batches.jsonl",
        "source_candidates.jsonl",
        "source_parent_selections.jsonl",
        "source_tree_rollout_metrics.jsonl",
        "run_fingerprint.jsonl",
        "summary.json",
    ):
        assert (outputs[0] / basename).read_bytes() == (
            outputs[1] / basename
        ).read_bytes()


def test_pack_rejects_dynamic_run_with_incompatible_signature(tmp_path: Path) -> None:
    run_a = _canonical_dft_v2_fixture(tmp_path / "run-a", run_id="run-a-id")
    run_b = _canonical_dft_v2_fixture(tmp_path / "run-b", run_id="run-b-id", candidate_pool_policy="full_source")
    out = tmp_path / "incompatible"
    with pytest.raises(ReplaySourceError, match="incompatible"):
        main(
            [
                "pack",
                "--run",
                f"A={run_a}",
                "--run",
                f"B={run_b}",
                "--total-rollouts",
                "1",
                "--out-dir",
                str(out),
            ]
        )
    assert not out.exists()


def test_pack_accepts_v2_and_attests_recomputed_quality(tmp_path: Path):
    run = _canonical_dft_v2_fixture(tmp_path / "run")
    out = tmp_path / "source"
    manifest = main(
        [
            "pack",
            "--run",
            f"policy-run={run}",
            "--total-rollouts",
            "1",
            "--out-dir",
            str(out),
        ]
    )
    assert manifest["status"] == "complete"
    assert manifest["adapter_ids"] == ["execution_evidence_v2_canonical_dft"]
    batch = json.loads((out / "source_batches.jsonl").read_text())
    assert batch["source_lambda_policy"] == {"type": "constant", "value": 0.5}
    registry = json.loads((out / "run_registry.json").read_text())
    assert registry["runs"][0]["source_allocation_type"] == "max"
    assert registry["runs"][0]["source_actual_topology"] == (
        "shared_problem_root_generated_ancestors"
    )
    assert registry["runs"][0]["source_normalized_lambda_policy"] == {
        "type": "constant",
        "value": 0.5,
    }
    candidates = read_jsonl(out / "source_candidates.jsonl")
    assert [row["q_dft"] for row in candidates] == [0.5, 0.0]


def test_pack_rejects_v2_source_quality_drift(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
):
    from openevolve.evolving_gym.execution_evidence import (
        CandidateSnapshotEvidence,
        ExecutionEvidenceWriter,
    )

    write = ExecutionEvidenceWriter.write

    def write_with_drift(writer, record):
        if isinstance(record, CandidateSnapshotEvidence) and record.state_id == "seed-a":
            record = replace(record, quality_score=0.4)
        return write(writer, record)

    monkeypatch.setattr(ExecutionEvidenceWriter, "write", write_with_drift)
    run = _canonical_dft_v2_fixture(tmp_path / "drifted")
    with pytest.raises(ReplaySourceError, match="canonical q parity failed"):
        main(
            [
                "pack",
                "--run",
                f"policy-run={run}",
                "--total-rollouts",
                "1",
                "--out-dir",
                str(tmp_path / "tampered"),
            ]
        )


def test_moved_replay_source_derives_without_original_raw_run(tmp_path: Path):
    run = _canonical_dft_v2_fixture(tmp_path / "raw")
    source = tmp_path / "source"
    main(
        [
            "pack",
            "--run",
            f"portable={run}",
            "--total-rollouts",
            "1",
            "--raw-score-direction",
            "minimize",
            "--raw-score-thresholds",
            "3",
            "--out-dir",
            str(source),
        ]
    )
    moved = tmp_path / "pulled" / "renamed-source"
    moved.parent.mkdir()
    source.rename(moved)
    shutil.rmtree(run)

    artifact = verify_complete_artifact(
        moved,
        expected_schema=REPLAY_SOURCE_SCHEMA_VERSION,
        expected_payloads=REPLAY_SOURCE_CORE_PAYLOAD_SCHEMAS,
        optional_payloads=REPLAY_SOURCE_PAYLOAD_SCHEMAS,
    )
    assert artifact.manifest["status"] == "complete"

    from tools.tt_canonical_selector.derive import main as derive_main

    audit = tmp_path / "audit"
    manifest = derive_main(
        [
            "replay",
            "--source-dir",
            str(moved),
            "--max-lambda-policy",
            'fixed={"type":"constant","value":0.5}',
            "--out-dir",
            str(audit),
        ]
    )
    assert manifest["status"] == "complete"


def test_run_subject_foreign_keys_validate_identity_not_only_id_membership() -> None:
    parent = {
        "run_id": "run",
        "selection_batch_id": "batch-0",
        "parent_selection_id": "selection-0",
        "selected_state_id": "parent-0",
    }
    child = {
        "run_id": "run",
        "selection_batch_id": "batch-0",
        "parent_selection_id": "selection-0",
        "parent_state_id": "parent-0",
        "child_attempt_id": "child-0",
        "child_state_id": "generated-0",
    }
    inserted = {
        "run_id": "run",
        "event_reason": "inserted",
        "causal_references": [],
        "subject_references": [],
        "structural_references": [],
        "subject_selection_batch_id": "batch-0",
        "subject_parent_selection_id": "selection-0",
        "subject_parent_state_id": "parent-0",
        "subject_child_attempt_id": "child-0",
        "subject_state_id": "generated-0",
    }
    normalize_run_subject_foreign_keys(
        parent_selections=[parent],
        child_attempts=[child],
        sampler_events=[inserted],
    )
    with pytest.raises(ReplaySourceError, match="child/parent identity mismatch"):
        normalize_run_subject_foreign_keys(
            parent_selections=[parent],
            child_attempts=[child],
            sampler_events=[{**inserted, "subject_state_id": "wrong-child"}],
        )


def test_canonical_nonfinite_candidate_survives_portable_pack_and_replay(
    tmp_path: Path,
):
    run = _canonical_dft_v2_fixture(tmp_path / "run")
    source = tmp_path / "source"
    packed = main(
        [
            "pack",
            "--run",
            f"nonfinite={run}",
            "--total-rollouts",
            "1",
            "--out-dir",
            str(source),
        ]
    )
    assert packed["status"] == "complete"
    rows = read_jsonl(source / "source_candidates.jsonl")
    nonfinite = next(row for row in rows if row["value_is_finite"] is False)
    assert nonfinite["rank_state_value"] is None
    assert nonfinite["finite_value"] is None
    assert nonfinite["parent_prior"] == 0.0
    assert nonfinite["parent_prior_source"] == "nonfinite_floor"

    from tools.tt_canonical_selector.derive import main as derive_main

    audit = tmp_path / "audit"
    manifest = derive_main(
        ["replay", "--source-dir", str(source), "--out-dir", str(audit)]
    )
    assert manifest["status"] == "complete"


def test_replay_row_spool_is_disk_scoped_sorted_one_shot_and_cleaned(
    tmp_path: Path,
) -> None:
    scratch = tmp_path / "persistent-scratch"
    spool = _ReplayRowSpool(parent=scratch)
    with spool:
        assert spool.path is not None
        spool_root = spool.path.parent
        assert spool_root.parent == scratch.resolve()
        assert spool_root != Path(tempfile.gettempdir()).resolve()
        spool.add_rows(
            "outcomes",
            [
                {"run_id": "run", "rollout_id": 2, "attempt_uuid": "attempt-2"},
                {"run_id": "run", "rollout_id": 1, "attempt_uuid": "attempt-1"},
            ],
        )
        spool.commit()
        rows = spool.iter_rows("outcomes")
        assert iter(rows) is rows
        assert [row["rollout_id"] for row in rows] == [1, 2]
        assert spool_root.exists()
    assert not spool_root.exists()

    failed = _ReplayRowSpool(parent=scratch)
    with pytest.raises(RuntimeError, match="synthetic spool failure"):
        with failed:
            assert failed.path is not None
            failed_root = failed.path.parent
            raise RuntimeError("synthetic spool failure")
    assert not failed_root.exists()


@pytest.mark.parametrize("protected_name", ["source", "output"])
def test_replay_row_spool_rejects_protected_parent_before_touch(
    tmp_path: Path, protected_name: str
) -> None:
    source = tmp_path / "source"
    output = tmp_path / "output"
    source.mkdir()
    output.mkdir()
    protected = source if protected_name == "source" else output
    sentinel = protected / "owned.txt"
    sentinel.write_text("unchanged", encoding="utf-8")
    entries_before = sorted(path.name for path in protected.iterdir())
    mtime_before = protected.stat().st_mtime_ns

    with pytest.raises(ReplaySourceError, match="scratch parent overlaps"):
        with _ReplayRowSpool(
            parent=protected, forbidden_paths=(source, output)
        ):
            pytest.fail("protected spool unexpectedly opened")

    assert sorted(path.name for path in protected.iterdir()) == entries_before
    assert protected.stat().st_mtime_ns == mtime_before
    assert sentinel.read_text(encoding="utf-8") == "unchanged"


def test_pack_releases_each_attempt_and_streams_publisher_rows(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    run = _record_rollouts(tmp_path / "run", 3)

    actual_load_attempt = replay_module.load_observed_attempt
    prior_attempts: list[weakref.ReferenceType[object]] = []
    load_count = 0

    def tracked_load_attempt(*args: object, **kwargs: object):
        nonlocal load_count
        gc.collect()
        assert all(reference() is None for reference in prior_attempts)
        attempt = actual_load_attempt(*args, **kwargs)
        prior_attempts.append(weakref.ref(attempt))
        load_count += 1
        return attempt

    actual_write_jsonl = replay_module.ArtifactPublisher.write_jsonl
    published_jsonl: list[str] = []

    def tracked_write_jsonl(self: object, basename: str, rows: object) -> None:
        assert not isinstance(rows, (list, tuple))
        published_jsonl.append(basename)
        actual_write_jsonl(self, basename, rows)

    monkeypatch.setattr(
        replay_module, "load_observed_attempt", tracked_load_attempt
    )
    monkeypatch.setattr(
        replay_module.ArtifactPublisher, "write_jsonl", tracked_write_jsonl
    )
    manifest = main(
        [
            "pack",
            "--run",
            f"streamed={run}",
            "--total-rollouts",
            "3",
            "--scratch-dir",
            str(tmp_path / "scratch"),
            "--out-dir",
            str(tmp_path / "source"),
        ]
    )
    assert manifest["status"] == "complete"
    assert load_count == 3
    assert published_jsonl
