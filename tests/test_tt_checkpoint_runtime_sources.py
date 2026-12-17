"""Resume admission checks on files; no model or optimizer deserialization."""

import json
import logging
from pathlib import Path

import pytest

from slime.utils import tt_checkpoint as checkpoint
from slime.utils import tt_checkpoint_outputs as outputs


@pytest.fixture
def resume_bundle(tmp_path, monkeypatch):
    root = tmp_path / "run"
    source_paths = {}
    for key in ("INITIAL_PROGRAM", "EVALUATOR_FILE", "CONFIG_YAML", "MODEL_SCRIPT_PATH"):
        path = tmp_path / key
        path.write_text(f"original {key}\n")
        source_paths[key] = path
    search_paths = {
        "database": "rollout/evolving_gym_database_0",
        "sampler": "rollout/tt_state_sampler_0.json",
        "datasource": "rollout/global_dataset_state_dict_0.pt",
        "evidence": "rollout/tt_evidence_state_0.json",
    }
    files = []
    for relative in ("iter_0000000/model.pt", search_paths["database"] + "/metadata.json",
                     search_paths["sampler"], search_paths["datasource"], search_paths["evidence"]):
        path = root / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"original state")
        files.append({"path": relative, "size_bytes": path.stat().st_size,
                      "sha256": checkpoint.file_digest(path)})
    manifest_path = root / "resume/checkpoints/rollout_0000000/manifest.json"
    model_load = manifest_path.parent / "load"
    model_load.mkdir(parents=True)
    (model_load / "latest_checkpointed_iteration.txt").write_text("0\n")
    (model_load / "iter_0000000").symlink_to(root / "iter_0000000", target_is_directory=True)
    manifest = {
        "schema_version": checkpoint.CHECKPOINT_SCHEMA, "status": "complete",
        "run_dir": str(root), "run_name": root.name, "rollout_id": 0, "total_rollouts": 2,
        "model_path": "iter_0000000", "model_load_path": str(model_load.relative_to(root)),
        "search_paths": search_paths, "files": files,
        "runtime_sources": checkpoint._runtime_sources({
            "base_job_env": {key: str(path) for key, path in source_paths.items()},
        }),
    }
    manifest["manifest_sha256"] = checkpoint.json_digest(manifest)
    manifest_path.write_text(json.dumps(manifest))
    original_bytes = manifest_path.read_bytes()
    rollbacks = []
    monkeypatch.setattr(outputs, "rollback_resume_outputs", lambda *args: rollbacks.append(args))
    return manifest_path, source_paths, original_bytes, rollbacks


@pytest.mark.parametrize("key", ["EVALUATOR_FILE", "MODEL_SCRIPT_PATH"])
def test_updated_runtime_code_warns_without_rewriting_checkpoint(resume_bundle, caplog, key):
    manifest_path, sources, original_bytes, rollbacks = resume_bundle
    original = json.loads(original_bytes)
    source = next(row for row in original["runtime_sources"] if row["key"] == key)
    sources[key].write_text("updated implementation\n")
    with caplog.at_level(logging.WARNING, logger=checkpoint.__name__):
        assert checkpoint.prepare_resume(manifest_path, "resume-test") == original
    assert len(rollbacks) == 1
    assert manifest_path.read_bytes() == original_bytes
    assert len(caplog.records) == 1
    assert key in caplog.text
    assert source["sha256"] in caplog.text
    assert checkpoint.file_digest(sources[key]) in caplog.text


def test_unchanged_runtime_sources_resume_without_warning(resume_bundle, caplog):
    manifest_path, _sources, original_bytes, rollbacks = resume_bundle
    with caplog.at_level(logging.WARNING, logger=checkpoint.__name__):
        checkpoint.prepare_resume(manifest_path, "resume-test")
    assert len(rollbacks) == 1
    assert not caplog.records
    assert manifest_path.read_bytes() == original_bytes


@pytest.mark.parametrize("key", ["INITIAL_PROGRAM", "CONFIG_YAML"])
def test_changed_experiment_inputs_still_fail_before_rollback(resume_bundle, key):
    manifest_path, sources, original_bytes, rollbacks = resume_bundle
    sources[key].write_text("changed experiment input\n")
    with pytest.raises(checkpoint.CheckpointError, match="resume task/model input changed"):
        checkpoint.prepare_resume(manifest_path, "resume-test")
    assert not rollbacks
    assert manifest_path.read_bytes() == original_bytes


@pytest.mark.parametrize("key", ["INITIAL_PROGRAM", "CONFIG_YAML", "EVALUATOR_FILE", "MODEL_SCRIPT_PATH"])
def test_missing_runtime_source_still_fails_before_rollback(resume_bundle, key):
    manifest_path, sources, original_bytes, rollbacks = resume_bundle
    sources[key].unlink()
    with pytest.raises(checkpoint.CheckpointError, match="resume runtime source missing"):
        checkpoint.prepare_resume(manifest_path, "resume-test")
    assert not rollbacks
    assert manifest_path.read_bytes() == original_bytes


@pytest.mark.parametrize("relative", ["iter_0000000/model.pt", "rollout/tt_state_sampler_0.json"])
def test_corrupt_checkpoint_state_still_fails_before_runtime_code_check(resume_bundle, caplog, relative):
    manifest_path, sources, original_bytes, rollbacks = resume_bundle
    root = Path(json.loads(original_bytes)["run_dir"])
    (root / relative).write_bytes(b"modified state")  # Same size; exercise the content digest.
    sources["EVALUATOR_FILE"].write_text("updated implementation\n")
    with pytest.raises(checkpoint.CheckpointError, match="checkpoint member checksum mismatch"):
        checkpoint.prepare_resume(manifest_path, "resume-test")
    assert not rollbacks
    assert not caplog.records
    assert manifest_path.read_bytes() == original_bytes


@pytest.mark.parametrize("changed", [None, "EVALUATOR_FILE", "INITIAL_PROGRAM", "CONFIG_YAML"])
def test_checkout_override_checks_actual_sources_and_keeps_input_hashes(resume_bundle, caplog, changed):
    manifest_path, sources, original_bytes, rollbacks = resume_bundle
    current_sources = {}
    for key, old in sources.items():
        current = old.with_name(old.name + "-current")
        current.write_bytes(old.read_bytes() if key != changed else b"updated contents")
        current_sources[key] = str(current)
        old.unlink()  # Admission must inspect the executing checkout, not the old path.
    if changed in {"INITIAL_PROGRAM", "CONFIG_YAML"}:
        with pytest.raises(checkpoint.CheckpointError, match="resume task/model input changed"):
            checkpoint.prepare_resume(manifest_path, "moved", runtime_source_paths=current_sources)
        assert not rollbacks
    else:
        with caplog.at_level(logging.WARNING, logger=checkpoint.__name__):
            checkpoint.prepare_resume(manifest_path, "moved", runtime_source_paths=current_sources)
        assert len(rollbacks) == 1
        assert bool(caplog.records) == (changed == "EVALUATOR_FILE")
    assert manifest_path.read_bytes() == original_bytes
