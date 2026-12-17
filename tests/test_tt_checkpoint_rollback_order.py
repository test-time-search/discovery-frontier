"""Filesystem rollback ordering; native checkpoint deserialization is out of scope."""

import json
from pathlib import Path

import pytest

from slime.utils import tt_checkpoint as checkpoint
from slime.utils import tt_checkpoint_outputs as outputs


def test_prepare_resume_withdraws_suffix_markers_before_failed_evidence_move_and_retries(tmp_path, monkeypatch):
    root = tmp_path / "run"
    invocation = "resume-r0"
    archive = root / "resume/abandoned" / invocation
    evidence_root = root / outputs.EVIDENCE_ROOT
    markers, snapshots, leaves = {}, {}, {}

    def write(relative, value):
        path = root / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(value), encoding="utf-8")
        return path

    for rollout_id in range(3):
        markers[rollout_id] = write(
            f"resume/checkpoints/rollout_{rollout_id:07d}/manifest.json", {"rollout_id": rollout_id},
        )
        snapshots[rollout_id] = [write(relative, {"rollout_id": rollout_id}) for relative in (
            f"iter_{rollout_id:07d}/model.pt",
            f"rollout/evolving_gym_database_{rollout_id}/metadata.json",
            f"rollout/tt_state_sampler_{rollout_id}.json",
            f"rollout/tt_evidence_state_{rollout_id}.json",
            f"rollout/global_dataset_state_dict_{rollout_id}.pt",
        )]
        leaves[rollout_id] = write(
            outputs.EVIDENCE_ROOT / f"rollout_{rollout_id:07d}_attempt_original/manifest.json",
            {"rollout_id": rollout_id},
        )

    run_evidence = {"run_id": root.name, "total_rollouts": 3}
    prefix_registry = {
        "schema_version": "execution_evidence_run_registry_v1",
        "run_id": root.name,
        "run_identity_sha256": "sha256:" + checkpoint.json_digest(run_evidence),
        "total_rollouts": 3,
        "rollouts": [{"rollout_id": i, "status": "complete" if i == 0 else "pending",
                      "chosen_attempt_id": "original-r0" if i == 0 else None} for i in range(3)],
        "attempts": [{"attempt_id": "original-r0", "rollout_id": 0, "status": "complete",
                      "leaf_path": leaves[0].parent.name,
                      "manifest_sha256": "sha256:" + checkpoint.file_digest(leaves[0])}],
    }
    sidecar = "rollout/tt_evidence_state_0.json"
    write(sidecar, {
        "schema_version": "tt_resume_evidence_v1", "rollout_id": 0, "evidence_enabled": True,
        "prefix_files": [{"path": leaves[0].relative_to(root).as_posix(),
                          "size_bytes": leaves[0].stat().st_size,
                          "sha256": checkpoint.file_digest(leaves[0])}],
        "run_registry": prefix_registry, "run_evidence": run_evidence,
    })
    registry_path = write(outputs.EVIDENCE_ROOT / "run_registry.json", {"old_suffix": [1, 2]})
    manifest = {"run_dir": str(root), "rollout_id": 0, "runtime_sources": [],
                "search_paths": {"evidence": sidecar}}
    manifest_loads = []

    def load_manifest(path, *, verify_files):
        # Stub only native bundle metadata; evidence validation and all moves are real.
        assert Path(path) == markers[0]
        assert verify_files is True
        manifest_loads.append(path)
        return manifest

    monkeypatch.setattr(checkpoint, "load_checkpoint_manifest", load_manifest)
    preserved = {path: path.read_bytes() for path in [markers[0], leaves[0], *snapshots[0]]}
    suffix = {path: path.read_bytes() for i in (1, 2) for path in [markers[i], leaves[i], *snapshots[i]]}
    original_registry = registry_path.read_bytes()
    real_replace = outputs.os.replace
    evidence_move_failed = False

    def fail_first_evidence_move(source, destination):
        nonlocal evidence_move_failed
        if Path(source) == registry_path and not evidence_move_failed:
            evidence_move_failed = True
            raise OSError("injected first evidence move failure")
        return real_replace(source, destination)

    monkeypatch.setattr(outputs.os, "replace", fail_first_evidence_move)
    with checkpoint.exclusive_run(root):
        with pytest.raises(OSError, match="injected first evidence move failure"):
            checkpoint.prepare_resume(markers[0], invocation)

    assert evidence_move_failed
    assert registry_path.read_bytes() == original_registry
    for i in (1, 2):
        assert not markers[i].parent.exists()
        assert (archive / "checkpoint_files" / markers[i].relative_to(root)).read_bytes() == suffix[markers[i]]
        assert leaves[i].read_bytes() == suffix[leaves[i]]
        for path in snapshots[i]:
            assert path.read_bytes() == suffix[path]
    assert all(path.read_bytes() == content for path, content in preserved.items())

    # A later invocation of the same preparation can finish without overwriting archives.
    with checkpoint.exclusive_run(root):
        assert checkpoint.prepare_resume(markers[0], invocation) == manifest

    assert len(manifest_loads) == 2
    assert json.loads(registry_path.read_text()) == prefix_registry
    assert {path.name for path in evidence_root.iterdir()} == {leaves[0].parent.name, "run_registry.json"}
    assert all(path.read_bytes() == content for path, content in preserved.items())
    for i in (1, 2):
        for path in [markers[i], *snapshots[i]]:
            assert not path.exists()
            assert (archive / "checkpoint_files" / path.relative_to(root)).read_bytes() == suffix[path]
        assert not leaves[i].parent.exists()
        assert (archive / leaves[i].relative_to(root)).read_bytes() == suffix[leaves[i]]
    assert (archive / registry_path.relative_to(root)).read_bytes() == original_registry
