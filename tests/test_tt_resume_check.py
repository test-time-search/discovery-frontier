"""Regression cases for the stdlib-only HPC resume checker (not runtime replay)."""

from copy import deepcopy
import json
from pathlib import Path

import pytest

from tools import tt_resume_check as checker


def _database():
    metadata = {
        "feature_map": {}, "islands": [["b", "a"]], "archive": ["b", "a"],
        "program_order": ["b", "a"], "best_program_id": "a", "island_best_programs": ["a"],
        "last_iteration": 7, "current_island": 0, "island_generations": [2],
        "last_migration_generation": 0, "historical_best_programs": [], "reinit_count": 0,
        "smallest_restart_step": 0, "largest_restart_step": float("inf"), "last_reinit_step": 0,
        "use_bulk_io": True, "island_program_counter": 2, "programs_per_island": 10,
    }
    programs = {pid: {
        "id": pid, "code": f"# {pid}\n", "language": "python", "parent_id": None,
        "generation": 0, "timestamp": 1.0, "iteration_found": 0, "metrics": {"raw_score": 0.1},
        "complexity": 0.0, "diversity": 0.0, "metadata": {"island": 0},
        "artifacts_json": None, "artifact_dir": f"/copied/artifacts/{pid}", "code_hash": pid * 64,
        "prompts": {"export_only": "ignored by Program.from_dict"},
    } for pid in ("a", "b")}
    return metadata, programs


def test_database_digest_preserves_order_and_normalizes_export_only_data():
    metadata, programs = _database()
    before = deepcopy((metadata, programs))
    normalized = deepcopy(metadata)
    normalized.update(islands=[["a", "b"]], archive=["a", "b"])
    ordered = []
    for pid in ("b", "a"):
        value = {key: item for key, item in programs[pid].items() if key != "prompts"}
        value["artifact_dir"] = {"program_id": pid}
        ordered.append([pid, value])
    expected = checker.digest_json({
        "schema_version": "tt_database_state_v1", "programs": ordered, "metadata": normalized,
        "code_hashes": ["a" * 64, "b" * 64], "tt_objective_mode": "minimize",
    })
    assert checker.database_state_digest(metadata, programs, "minimize") == expected
    assert (metadata, programs) == before
    programs["a"]["code"] = "# different actual code, same program count\n"
    assert checker.database_state_digest(metadata, programs, "minimize") != expected


@pytest.mark.parametrize("changed", [None, "database_state_sha256", "database_last_iteration"])
def test_search_check_compares_actual_database_proof(monkeypatch, changed):
    metadata, programs = _database()
    sampler = {
        "schema_version": "tt_sampler_resume_v1", "states": [{"id": "s", "program_id": "a"}],
        "initial_state_ids": ["s"], "ftba_bundle_records": [], "T": 0,
        "configuration": {}, "canonical_dft_profile": None,
    }
    proof = {
        "schema_version": "tt_resume_search_state_v1", "status": "matched", "rollout_id": 0,
        "next_rollout_id": 1, "sampler_state_sha256": checker.digest_json(sampler),
        "sampler_state_count": 1, "sampler_bundle_count": 0, "sampler_total_visits": 0,
        "ledger_count": 1, "sampler_profile": {"configuration": {}, "canonical_dft_profile": None},
        "initial_program_id": "a", "program_count": 2,
        "sample_counters": {key: 0 for key in ("sample_offset", "epoch_id", "sample_group_index", "sample_index")},
        "database_state_sha256": checker.database_state_digest(metadata, programs, "minimize"),
        "database_last_iteration": 7,
    }
    if changed is not None:
        proof[changed] = "0" * 64 if changed == "database_state_sha256" else 0
    monkeypatch.setattr(checker, "_read", lambda path: {
        "sampler.json": sampler, "search_state.json": proof, "metadata.json": metadata,
    }[path.name])
    monkeypatch.setattr(checker, "read_programs", lambda *_: programs)
    args = (
        Path("/run"), {"rollout_id": 0, "search_paths": {"sampler": "sampler.json", "database": "database"}},
        {"state_ledger": {"s": {}}, "run_evidence": {"provenance": {"optimize_direction": "minimize"}}},
        Path("/run/resume/invocations/current"),
    )
    if changed is None:
        assert checker.check_search(*args) == proof["sampler_state_sha256"]
    else:
        with pytest.raises(checker.CheckpointError, match="actual restored database"):
            checker.check_search(*args)


@pytest.mark.parametrize("version", ["v1", "v2", "v3"])
def test_resume_checks_child_outcome_version(tmp_path, monkeypatch, version):
    entry = {"attempt_id": "a", "attempt_index": 0, "rollout_id": 0, "invocation_id": "i", "leaf_path": "leaf"}
    source = {"rollout_id": 0, "run_evidence": {}, "insertion_indices": {}}
    child = {
        "attempt_id": "a", "child_attempt_id": "c",
        "extensions": [{"extension_type": "tt.child_outcome", "schema_version": version,
                        "payload": {"child_program_id": "p"}}],
    }
    tables = {"attempt": [entry], "child_attempt": [child], "state": []}
    monkeypatch.setattr(checker, "read_leaf", lambda *_: ({"run": {}}, tables))
    args = (tmp_path, source, {"attempts": [entry]}, [entry], "i")
    if version == "v3":
        assert checker.check_evidence(*args) == ({"c"}, {"p": 0})
    else:
        with pytest.raises(checker.CheckpointError, match="tt.child_outcome/v3"):
            checker.check_evidence(*args)


def _run(horizon, prefixes):
    policy = {"type": "reverse_centered_sigmoid_v1"}
    if prefixes:
        policy["period"] = prefixes[0][0]
    return {
        "total_rollouts": horizon, "configuration": {"parent_selector": "dft"},
        "components": [{"configuration": {"lambda_policy_json": json.dumps(policy)}}],
        "provenance": {"checkpoint_prefixes": prefixes, "launch_run_id": f"launch-{horizon}"},
    }


def _identity(run):
    return "sha256:" + checker.json_digest(run)


def test_extension_requires_exact_run_identity_for_each_segment():
    first = _run(2, [])
    source = _run(4, [[2, _identity(first)]])
    prefixes = [[2, _identity(first)], [4, _identity(source)]]
    latest = _run(6, prefixes)
    registry = {"total_rollouts": 6, "checkpoint_prefixes": prefixes, "run_identity_sha256": _identity(latest)}
    for rollout, run in enumerate((first, first, source, source, latest, latest)):
        checker._check_run_evidence(run, source, registry, rollout)
    with pytest.raises(checker.CheckpointError, match="checkpoint segment"):
        checker._check_run_evidence(source, source, registry, 1)
    with pytest.raises(checker.CheckpointError, match="checkpoint segment"):
        checker._check_run_evidence(source, source, registry, 4)
    latest["provenance"]["launch_run_id"] = "different-launch"
    with pytest.raises(checker.CheckpointError, match="checkpoint segment"):
        checker._check_run_evidence(latest, source, registry, 5)


@pytest.mark.parametrize("change", ["selector", "policy", "period", "missing_period"])
def test_extension_rejects_rehashed_method_and_schedule_drift(change):
    source = _run(2, [])
    prefixes = [[2, _identity(source)]]
    latest = _run(4, prefixes)
    if change == "selector":
        latest["configuration"]["parent_selector"] = "puct_no_lineage"
    else:
        policy = {"type": "reverse_centered_sigmoid_v1", "period": 2}
        if change == "policy":
            policy["type"] = "centered_sigmoid_v1"
        elif change == "period":
            policy["period"] = 3
        else:
            del policy["period"]
        latest["components"][0]["configuration"]["lambda_policy_json"] = json.dumps(policy)
    registry = {"total_rollouts": 4, "checkpoint_prefixes": prefixes, "run_identity_sha256": _identity(latest)}
    with pytest.raises(checker.CheckpointError, match="RunEvidence semantics|lambda period"):
        checker._check_run_evidence(latest, source, registry, 2)


@pytest.mark.parametrize("change", ["unfinished", "missing", "wrong_hash", "changed_boundary"])
def test_registry_extension_requires_completed_and_bound_source(tmp_path, monkeypatch, change):
    run = _run(2, [])
    original = {"schema_version": "v1", "artifact_kind": "run", "run_id": "r", "task_id": "t",
                "total_rollouts": 2, "run_identity_sha256": _identity(run)}
    source = {"run_evidence": run, "run_registry": original, "rollout_id": 0 if change == "unfinished" else 1}
    prefixes = [[2, _identity(run)]]
    if change == "missing":
        prefixes.clear()
    elif change == "wrong_hash":
        prefixes[0][1] = "sha256:" + "0" * 64
    elif change == "changed_boundary":
        prefixes[0][0] = 1
    monkeypatch.setattr(checker, "_read", lambda _: dict(original, total_rollouts=4, checkpoint_prefixes=prefixes))
    with pytest.raises(checker.CheckpointError, match="completed source checkpoint|changed checkpoint prefixes"):
        checker.check_registry(tmp_path, source, "resumed")


def _bootstrap_state(role="bootstrap"):
    return {
        "state_id": "initial-state", "role": role, "historical_parent_state_id": None,
        "historical_depth": 0, "historical_path_source": "runtime.initial", "insertion_ordinal": 0,
        "origin_child_attempt_id": None, "origin_child_attempt_scope": "unavailable",
        "extensions": [{"extension_type": "tt.state", "schema_version": "v2", "payload": {
            "program_id": "initial-program", "timestep": 0, "state_value": 0.1, "raw_score": 0.1,
            "parent_values": [], "construction_hash": "old-construction", "construction_length": 50,
            "code_hash": "initial-code", "dedup_key_type": "construction", "dedup_key_hash": "old-key",
            "created_at_unix_s": 1.0, "restored_from_checkpoint": False,
        }}],
    }


@pytest.mark.parametrize("task", ["first_autocorrelation_inequality", "second_autocorrelation_inequality"])
def test_ac_bootstrap_refresh_preserves_historical_identity(task):
    original = _bootstrap_state()
    before = deepcopy(original)
    refreshed = deepcopy(original)
    refreshed["extensions"][0]["payload"].update(
        state_value=0.2, raw_score=0.2, construction_hash="new-construction",
        construction_length=75, dedup_key_hash="new-key",
    )
    assert checker._historical_state_identity(original, task) == checker._historical_state_identity(refreshed, task)
    assert original == before
    assert refreshed["extensions"][0]["payload"]["raw_score"] == 0.2


@pytest.mark.parametrize("task,role", [
    ("first_autocorrelation_inequality", "generated"),
    ("pancreas", "bootstrap"),
])
def test_refresh_exception_does_not_relax_other_states(task, role):
    original = _bootstrap_state(role)
    changed = deepcopy(original)
    changed["extensions"][0]["payload"]["raw_score"] = 0.9
    assert checker._historical_state_identity(original, task) != checker._historical_state_identity(changed, task)


@pytest.mark.parametrize("field", ["program_id", "timestep", "code_hash", "dedup_key_type"])
def test_ac_bootstrap_identity_fields_remain_strict(field):
    original = _bootstrap_state()
    changed = deepcopy(original)
    changed["extensions"][0]["payload"][field] = "changed"
    task = "first_autocorrelation_inequality"
    assert checker._historical_state_identity(original, task) != checker._historical_state_identity(changed, task)
    changed = deepcopy(original)
    changed["historical_parent_state_id"] = "different-parent"
    assert checker._historical_state_identity(original, task) != checker._historical_state_identity(changed, task)
