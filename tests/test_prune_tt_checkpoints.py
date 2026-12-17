"""Destructive behavior is tested only against tiny temporary run directories."""

import fcntl
import json
from pathlib import Path
import shutil
import subprocess

import pytest

from slime.utils.tt_checkpoint import CheckpointError, file_digest, json_digest, load_checkpoint_manifest
from tools import prune_tt_checkpoints as cleaner


def write_checkpoint(root, rid):
    search = {
        "database": f"rollout/evolving_gym_database_{rid}",
        "sampler": f"rollout/tt_state_sampler_{rid}.json",
        "datasource": f"rollout/global_dataset_state_dict_{rid}.pt",
        "evidence": f"rollout/tt_evidence_state_{rid}.json",
    }
    files = []
    # Historical evidence is shared by later checkpoints, not disposable state.
    names = [f"iter_{rid:07d}/model.pt", search["database"] + "/state.json",
             search["sampler"], search["datasource"], search["evidence"], "records/history.json"]
    for relative in names:
        path = root / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"tiny test checkpoint")
        files.append({"path": relative, "size_bytes": path.stat().st_size, "sha256": file_digest(path)})
    directory = root / f"resume/checkpoints/rollout_{rid:07d}"
    load = directory / "load"
    load.mkdir(parents=True)
    (load / "latest_checkpointed_iteration.txt").write_text(str(rid))
    (load / f"iter_{rid:07d}").symlink_to(root / f"iter_{rid:07d}", target_is_directory=True)
    manifest = {
        "schema_version": "tt_checkpoint_v1", "status": "complete",
        "run_dir": str(root), "run_name": root.name, "rollout_id": rid, "total_rollouts": 50,
        "model_path": f"iter_{rid:07d}", "model_load_path": str(load.relative_to(root)),
        "search_paths": search, "files": files,
    }
    manifest["manifest_sha256"] = json_digest(manifest)
    path = directory / "manifest.json"
    path.write_text(json.dumps(manifest))
    (root / "latest_checkpointed_iteration.txt").write_text(str(rid))
    return path


@pytest.fixture
def run(tmp_path):
    root = tmp_path / "run"
    for rid in (4, 9, 14):
        write_checkpoint(root, rid)
    (root / "train_log.txt").write_text("keep all logs")
    (root / "records/best_program").mkdir()
    (root / "records/best_program/code.py").write_text("keep best")
    return root


def seal(path, change):
    data = json.loads(path.read_text())
    change(data)
    data.pop("manifest_sha256")
    data["manifest_sha256"] = json_digest(data)
    path.write_text(json.dumps(data))


def assert_complete(root, *ids):
    for rid in ids:
        load_checkpoint_manifest(root / f"resume/checkpoints/rollout_{rid:07d}/manifest.json")


def test_persistent_pin_survives_a_new_resume_origin(run):
    (run / "resume/keep_rollouts.json").write_text("[4]")
    (run / "resume/active_invocation.json").write_text('{"checkpoint_rollout_id": 9}')
    assert cleaner.prune(run, apply=True) == []
    (run / "resume/active_invocation.json").write_text('{"checkpoint_rollout_id": 14}')
    assert cleaner.prune(run, apply=True) == [9]
    assert_complete(run, 4, 14)


def test_default_is_read_only(run):
    original = {str(p): p.read_bytes() for p in run.rglob("*") if p.is_file()}
    assert cleaner.main(["--run-dir", str(run)]) == 0
    assert {str(p): p.read_bytes() for p in run.rglob("*") if p.is_file()} == original
    assert not (run / "resume/checkpoint_prune.lock").exists()


def test_apply_only_old_exclusive_files_and_second_call_does_not_rehash(run, monkeypatch):
    assert cleaner.prune(run, apply=True) == [4, 9]
    assert_complete(run, 14)
    for rid in (4, 9):
        assert not (run / f"iter_{rid:07d}").exists()
        assert not (run / f"resume/checkpoints/rollout_{rid:07d}").exists()
        assert not (run / f"rollout/tt_state_sampler_{rid}.json").exists()
    assert (run / "records/history.json").exists()
    assert (run / "train_log.txt").read_text() == "keep all logs"
    assert (run / "records/best_program/code.py").read_text() == "keep best"
    assert (run / "latest_checkpointed_iteration.txt").read_text() == "14"
    original = cleaner.load_checkpoint_manifest

    def no_hash(path, verify_files=True):
        assert not verify_files
        return original(path, verify_files=False)

    monkeypatch.setattr(cleaner, "load_checkpoint_manifest", no_hash)
    assert cleaner.prune(run, apply=True) == []


def test_active_origin_and_queued_resume_are_protected(run):
    (run / "resume/active_invocation.json").write_text(json.dumps({"checkpoint_rollout_id": 4}))
    assert cleaner.prune(run, keep_rollouts=[9, 24], apply=True) == []
    assert_complete(run, 4, 9, 14)
    assert cleaner.prune(run, apply=True) == [9]
    assert_complete(run, 4, 14)


@pytest.mark.parametrize("rid", [0, 19])
def test_uncommitted_and_writing_checkpoints_never_deleted(run, rid):
    directory = run / f"iter_{rid:07d}"
    directory.mkdir()
    (directory / "partial.pt").write_bytes(b"still writing")
    marker_dir = run / f"resume/checkpoints/rollout_{rid:07d}"
    marker_dir.mkdir()
    (marker_dir / "manifest.json").write_text('{"status": "incomplete"}')
    if rid > 14:
        (run / "latest_checkpointed_iteration.txt").write_text(str(rid))
    cleaner.prune(run, apply=True)
    assert (directory / "partial.pt").read_bytes() == b"still writing"
    assert (marker_dir / "manifest.json").exists()
    assert_complete(run, 14)


def test_no_manifest_partial_save_is_untouched(run):
    partial = run / "iter_0000019"
    partial.mkdir()
    (partial / "writing.pt").write_bytes(b"in progress")
    (run / "resume/checkpoints/rollout_0000019").mkdir()
    cleaner.prune(run, apply=True)
    assert (partial / "writing.pt").exists()


@pytest.mark.parametrize("corruption", ["same_size", "missing", "manifest_hash", "invalid_json"])
def test_bad_latest_cannot_cause_fallback_and_deletion(run, corruption):
    path = run / "resume/checkpoints/rollout_0000014/manifest.json"
    model = run / "iter_0000014/model.pt"
    if corruption == "same_size":
        model.write_bytes(b"x" * model.stat().st_size)
    elif corruption == "missing":
        model.unlink()
    elif corruption == "manifest_hash":
        path.write_text(path.read_text().replace('"total_rollouts": 50', '"total_rollouts": 51'))
    else:
        path.write_text("{")
    assert cleaner.main(["--run-dir", str(run), "--apply"]) == 1
    assert_complete(run, 4, 9)


def test_shared_file_reference_prevents_deletion(run):
    path = run / "resume/checkpoints/rollout_0000014/manifest.json"
    old = json.loads((run / "resume/checkpoints/rollout_0000004/manifest.json").read_text())
    seal(path, lambda m: m["files"].append(next(f for f in old["files"] if f["path"] == "iter_0000004/model.pt")))
    with pytest.raises(CheckpointError, match="still references"):
        cleaner.prune(run, apply=True)
    assert_complete(run, 4, 9, 14)


@pytest.mark.parametrize("relative", ["iter_0000004", "rollout", "resume/checkpoints/rollout_0000004"])
def test_symlink_paths_refused_even_if_pointing_inside_run(run, relative):
    target = run / relative
    moved = target.with_name(target.name + "-original")
    target.rename(moved)
    target.symlink_to(moved, target_is_directory=True)
    with pytest.raises(CheckpointError, match="symlink"):
        cleaner.prune(run, apply=True)
    assert moved.is_dir()
    assert (run / "iter_0000009/model.pt").exists()


def test_rollback_tracker_refuses_cleanup(run):
    (run / "latest_checkpointed_iteration.txt").write_text("9")
    with pytest.raises(CheckpointError, match="rollback"):
        cleaner.prune(run, apply=True)
    assert_complete(run, 4, 9, 14)


@pytest.mark.parametrize("change", ["publish", "active", "writing", "tracker", "latest_corrupted"])
def test_state_change_during_validation_aborts_without_deletion(run, monkeypatch, change):
    original = cleaner.load_checkpoint_manifest

    def altered(path, verify_files=True):
        value = original(path, verify_files=verify_files)
        if verify_files:
            if change == "publish":
                write_checkpoint(run, 19)
            elif change == "active":
                (run / "resume/active_invocation.json").write_text('{"checkpoint_rollout_id": 9}')
            elif change == "writing":
                (run / "iter_0000004/model.pt").write_bytes(b"being overwritten")
            elif change == "latest_corrupted":
                model = run / "iter_0000014/model.pt"
                model.write_bytes(b"x" * model.stat().st_size)
            else:
                (run / "latest_checkpointed_iteration.txt").write_text("19")
        return value

    monkeypatch.setattr(cleaner, "load_checkpoint_manifest", altered)
    with pytest.raises(CheckpointError, match="changed"):
        cleaner.prune(run, apply=True)
    assert (run / "resume/checkpoints/rollout_0000004/manifest.json").exists()
    assert (run / "iter_0000009/model.pt").exists()


def test_second_cleaner_cannot_run_concurrently(run):
    with cleaner.cleanup_lock(run):
        with pytest.raises(BlockingIOError):
            cleaner.prune(run, apply=True)
    assert_complete(run, 4, 9, 14)


def test_cleaner_never_blocks_new_launch_by_taking_run_lock(run):
    with cleaner.cleanup_lock(run):
        assert not (run.parent / ".tt_run_locks").exists()


def test_active_training_lock_does_not_prevent_safe_old_checkpoint_cleanup(run):
    locks = run.parent / ".tt_run_locks"
    locks.mkdir()
    with (locks / "run.lock").open("w") as handle:
        fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        cleaner.prune(run, apply=True)
        with (locks / "run.lock").open() as second:
            with pytest.raises(BlockingIOError):
                fcntl.flock(second, fcntl.LOCK_EX | fcntl.LOCK_NB)
    assert_complete(run, 14)


def test_bad_pin_or_broad_root_refused(run):
    with pytest.raises(CheckpointError):
        cleaner.prune(run, keep_rollouts=[-1], apply=True)
    with pytest.raises(CheckpointError, match="not a checkpointed"):
        cleaner.prune(run.parent, apply=True)


def test_deletion_failure_withdraws_only_old_marker(run, monkeypatch):
    def fail(*_args, **_kwargs):
        raise OSError("simulated I/O failure")

    fail.avoids_symlink_attacks = True
    monkeypatch.setattr(cleaner.shutil, "rmtree", fail)
    assert cleaner.main(["--run-dir", str(run), "--apply"]) == 1
    assert not (run / "resume/checkpoints/rollout_0000004/manifest.json").exists()
    assert_complete(run, 9, 14)


def test_new_resume_pin_between_deletions_stops_before_second_checkpoint(run, monkeypatch):
    original = cleaner.shutil.rmtree

    def changed(path):
        original(path)
        if str(path).endswith("resume/checkpoints/rollout_0000004"):
            (run / "resume/active_invocation.json").write_text('{"checkpoint_rollout_id": 9}')

    changed.avoids_symlink_attacks = True
    monkeypatch.setattr(cleaner.shutil, "rmtree", changed)
    with pytest.raises(CheckpointError, match="changed"):
        cleaner.prune(run, apply=True)
    assert_complete(run, 9, 14)


def test_cron_entrypoint_continues_after_one_bad_run_and_records_exit(run, tmp_path):
    # A tiny standalone copy keeps the test's cron logs outside the real repo.
    repo = tmp_path / "cleaner"
    source = Path(__file__).resolve().parents[1]
    for relative in ("hpc_bash/prune_tt_checkpoints.sh", "tools/prune_tt_checkpoints.py",
                     "slime/utils/tt_checkpoint.py"):
        target = repo / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source / relative, target)
    bad = tmp_path / "invalid_run"
    bad.mkdir()
    run_list = tmp_path / "runs.txt"
    run_list.write_text(f"# reviewed runs\n{bad}\n{run}\n{tmp_path / 'already-migrated'}\n")
    result = subprocess.run(["bash", str(repo / "hpc_bash/prune_tt_checkpoints.sh"), str(run_list)],
                            capture_output=True, text=True)
    assert result.returncode == 1
    assert "not a checkpointed" in result.stderr
    assert "checked=2 failures=1" in (repo / "logs/checkpoint_cleanup/last-check.txt").read_text()
    assert_complete(run, 14)
    assert not (run / "iter_0000004").exists()
    run_list.write_text(f"{run}\n")
    result = subprocess.run(["bash", str(repo / "hpc_bash/prune_tt_checkpoints.sh"), str(run_list)],
                            capture_output=True, text=True)
    assert result.returncode == 0
    assert "checked=1 failures=0" in result.stdout
