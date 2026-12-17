"""Trust-boundary regressions using production-written V2 records."""
from __future__ import annotations

import hashlib
import json
import shutil
from dataclasses import replace

import pytest

from openevolve.evolving_gym.execution_evidence import (
    ChildAttemptEvidence, ExecutionEvidenceReader, ExecutionEvidenceWriter,
    RuntimeEventEvidence, TypedExtension,
)
from tests.test_search_tree_v2_semantics import _record_run
from tools.tt_canonical_selector.common import CanonicalSelectorError
from tools.tt_canonical_selector.evidence import load_observed_attempt
from tools.tt_canonical_selector.search_tree import build_bundle


def _rewrite_leaf(leaf, transform):
    """Re-emit typed records and rebind the registry to valid new checksums."""
    reader = ExecutionEvidenceReader(leaf)
    run = reader.manifest.run
    records = [record for table in reader.manifest.tables
               for record in reader.iter_records(table.record_kind)]
    shutil.rmtree(leaf)
    writer = ExecutionEvidenceWriter(leaf, run)
    for record in records:
        writer.write(transform(record))
    writer.complete()
    registry_path = leaf.parent / "run_registry.json"
    if registry_path.is_file():
        registry = json.loads(registry_path.read_text())
        for row in registry["attempts"]:
            if row["leaf_path"] == leaf.name:
                row["manifest_sha256"] = "sha256:" + hashlib.sha256((leaf / "manifest.json").read_bytes()).hexdigest()
        registry_path.write_text(json.dumps(registry))
    # The counterexample passes the normal per-leaf integrity and adapter checks.
    return load_observed_attempt(leaf)


@pytest.mark.parametrize("family", ["parent_selection", "child_attempt", "selection_batch"])
def test_selected_prefix_rejects_orphan_historical_subject_after_valid_leaf_rewrite(tmp_path, family):
    root, _, attempts = _record_run(tmp_path, "prior_event")
    good, _ = build_bundle([("valid history", root)])
    assert good["runs"][0]["capabilities"]["subject_origin_foreign_keys"]["status"] == "verified_prefix"
    changed = []

    def corrupt(record):
        if not isinstance(record, RuntimeEventEvidence) or changed:
            return record
        extensions = []
        for extension in record.extensions:
            data = dict(extension.payload)
            if extension.extension_type == "tt.runtime_event" and data.get(f"subject_origin_{family}_scope") == "prior_attempt":
                data[f"subject_origin_{family}_id"] = "does-not-exist-in-selected-history"
                changed.append(record.runtime_event_id)
                extension = TypedExtension(extension.extension_type, extension.schema_version, data)
            extensions.append(extension)
        return replace(record, extensions=tuple(extensions))

    rewritten = _rewrite_leaf(attempts[1].path, corrupt)
    assert changed and rewritten.manifest["rollout_id"] == 1
    with pytest.raises(CanonicalSelectorError, match="subject.*(FK|origin)"):
        build_bundle([("orphan history", root)])
    # A selected prefix never consumes the corrupted future attempt.
    prefix, _ = build_bundle([("round zero", root)], through_rollout=0)
    assert prefix["runs"][0]["coverage"]["count"] == 1
    # A single leaf retains local facts without claiming closure of prior history.
    local, _ = build_bundle([("local snapshot", attempts[1].path)])
    assert local["runs"][0]["capabilities"]["history"]["status"] == "local_snapshot"
    assert local["runs"][0]["capabilities"]["subject_origin_foreign_keys"]["status"] == "local_snapshot"


def test_unknown_correctness_cannot_establish_best_or_breakthrough(tmp_path):
    root, _, attempts = _record_run(tmp_path, "prior_event")
    good, _ = build_bundle([("known correct", root)])
    assert good["runs"][0]["rollouts"][0]["breakthrough_gain"] > 0

    def unknown(record):
        if not isinstance(record, ChildAttemptEvidence):
            return record
        extensions = []
        for extension in record.extensions:
            data = dict(extension.payload)
            if extension.extension_type == "tt.child_outcome" and extension.schema_version == "v3":
                data["numeric_correctness"] = {"state": "null", "value": None}
                metrics = dict(data["evaluation_metrics"])
                for key in ("correctness", "validity"):
                    if key in metrics:
                        metrics[key] = {"state": "null", "value": None}
                data["evaluation_metrics"] = metrics
                extension = TypedExtension(extension.extension_type, extension.schema_version, data)
            extensions.append(extension)
        return replace(record, correctness=None, extensions=tuple(extensions))

    for attempt in attempts:
        rewritten = _rewrite_leaf(attempt.path, unknown)
        assert all(child["correctness"] is None and child["raw_score"] > 3 for child in rewritten.children)
    bundle, _ = build_bundle([("unknown correctness", root)])
    for row in bundle["runs"][0]["rollouts"]:
        assert row["raw_best"] is None
        assert row["best_so_far"] == row["baseline_value"] == 3.0
        assert row["raw_best_child_ids"] == row["best_child_ids"] == row["breakthrough_child_ids"] == []
        assert row["breakthrough_gain"] is None
        assert row["counts"]["completed"] == 4
    assert all(child["correctness"] is None for child in bundle["runs"][0]["offspring"])


@pytest.mark.parametrize("selector", ["puct_no_lineage", "puct_hard_lineage"])
def test_puct_selection_input_preserves_known_immutable_state_observations(tmp_path, selector):
    root, _, _ = _record_run(tmp_path, "valid_zero", parent_selector=selector)
    bundle, _ = build_bundle([("PUCT", root)])
    run = bundle["runs"][0]
    node = next(node for node in run["nodes"] if node["state_id"] == "initial_c")
    snapshot = next(row for row in run["snapshots"] if row["rollout_id"] == 0 and row["phase"] == "selection_input")
    observation = next(row for row in snapshot["state_observations"] if row["state_id"] == node["state_id"])
    assert observation["raw_score"] == 3.0
    assert observation["construction_length"] == 1
    for key in ("raw_score", "code_hash", "construction_hash", "construction_length"):
        assert observation[key] is not None
        assert observation[key] == node[key]


@pytest.mark.parametrize("selector", ["dft", "puct_no_lineage"])
def test_ac_bootstrap_snapshot_does_not_leak_post_refresh_values(tmp_path, selector):
    root, _, _ = _record_run(
        tmp_path, "valid_zero", parent_selector=selector,
        task_id="first_autocorrelation_inequality", refresh_bootstrap=True,
    )
    bundle, _ = build_bundle([("AC refresh", root)])
    run = bundle["runs"][0]
    selection = next(row for row in run["snapshots"] if row["rollout_id"] == 0 and row["phase"] == "selection_input")
    final = next(row for row in run["snapshots"] if row["rollout_id"] == 0 and row["phase"] == "attempt_final")
    selected = selection["selected_ids"][0]
    before = next(row for row in selection["state_observations"] if row["state_id"] == selected)
    after = next(row for row in final["state_observations"] if row["state_id"] == selected)
    assert after["state_value"] == before["state_value"] + 100
    # Compact DFT and PUCT both omit mutable pre-refresh raw observations.
    assert before["raw_score"] is None
    assert before["construction_hash"] is None
    assert before["construction_length"] is None
    assert "unavailable before refresh" in before["observation_scope"]
    assert before["code_hash"] == after["code_hash"]
    assert after["raw_score"] >= 100 and after["construction_length"] == 2
