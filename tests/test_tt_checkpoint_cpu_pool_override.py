"""Explicit resume resource changes; CPU-only launch proofs, without model IO."""
from __future__ import annotations

import copy
import json
import os
from pathlib import Path
from types import SimpleNamespace

import pytest

from tools.tt_launch import core, cpu_pool
import tools.tt_launch.__main__ as cli


ROOT = Path(__file__).resolve().parents[1]
PROFILE_430 = "configs/execution_backends/cpu_pools/ac2.yaml"
PROFILE_480 = "configs/execution_backends/cpu_pools/ac2_480.yaml"
CHECKPOINT_CONTROLS = {"TT_RESUME_CHECKPOINT", "TT_CHECKPOINT_STOP_AFTER", "TT_CHECKPOINT_ENABLED"}
POOL_ENV = {cpu_pool.PROFILE_KEY, cpu_pool.CONFIG_ENV, "TT_MAX_CONCURRENT_EVALS"}


def _replace_flag(argv, flag, value):
    result = list(argv)
    result[result.index(flag) + 1] = value
    return result


def _write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, sort_keys=True))


def _seal_payload(payload, spec):
    """Keep hashes valid so mutation tests reach semantic resume validation."""
    spec["resolved_values"] = {k: v for k, v in payload["base_job_env"].items() if k != "TT_RESOLVED_LAUNCH"}
    spec["cpu_pool"] = copy.deepcopy(payload["cpu_pool"])
    spec["spec_hash"] = core.hash_object(spec, "spec_hash")
    payload["spec_hash"] = spec["spec_hash"]
    payload["train_argv_hash"] = core.hash_train_argv(payload["train_argv"])
    payload["payload_hash"] = core.hash_object(payload, "payload_hash")
    _write_json(Path(payload["spec_path"]), spec)
    _write_json(Path(payload["paths"]["payload_path"]), payload)


@pytest.fixture
def checkpoint(tmp_path, monkeypatch):
    """Use real frozen launch compilation; replace only checkpoint tensor IO."""
    monkeypatch.setattr(core, "repository_revision", lambda _: "a" * 40)
    render = core.render_config_values

    def render_legacy_430(*args, **kwargs):
        return {**render(*args, **kwargs), cpu_pool.PROFILE_KEY: PROFILE_430,
                "TT_MAX_CONCURRENT_EVALS": "430"}

    with monkeypatch.context() as legacy:
        legacy.setattr(core, "render_config_values", render_legacy_430)
        spec, original = core.build_launch_artifacts(
            config=ROOT / "configs/ac_inequalities/qwen3_8b/ac2.yaml",
            method=ROOT / "configs/methods/dft.yaml", purpose="full", run_label="repCPU",
            launch_run_id="00000000-0000-4000-8000-000000000001",
            source_env={"USER": "tester", "PATH": os.environ["PATH"]},
            overrides={"SAVE_INTERVAL": "25"},
            checkpoint_stop_after=25,
        )
    for relative in (PROFILE_430, PROFILE_480):
        destination = tmp_path / relative
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_bytes((ROOT / relative).read_bytes())
    # Relocate the resource binding into the isolated repository fixture.
    contract = cpu_pool.bind_cpu_pool(tmp_path, original["base_job_env"])
    for target in (original, spec):
        target["repo_root_realpath"] = str(tmp_path)
        target["cpu_pool"] = copy.deepcopy(contract)
        target["paths"]["run_dir"] = str(tmp_path / "run")
    original["base_job_env"][cpu_pool.CONFIG_ENV] = cpu_pool.config_json(contract)
    spec["resolved_values"][cpu_pool.CONFIG_ENV] = cpu_pool.config_json(contract)
    spec["spec_hash"] = core.hash_object(spec, "spec_hash")
    original["spec_hash"] = spec["spec_hash"]
    original["payload_hash"] = core.hash_object(original, "payload_hash")
    manifest = {
        "rollout_id": 24, "total_rollouts": 50, "origin_spec": spec, "origin_payload": original,
        "manifest_sha256": "b" * 64, "launch_run_id": original["launch_run_id"],
        "run_dir": original["paths"]["run_dir"],
    }
    path = tmp_path / "run/resume/checkpoints/rollout_0000024/manifest.json"
    _write_json(path, manifest)
    (path.parent / "model-proof.bin").write_bytes(b"opaque model/checkpoint fixture; never loaded")
    selected = {"path": path}
    monkeypatch.setattr(core, "repository_root", lambda: tmp_path)
    monkeypatch.setattr(core, "select_checkpoint", lambda *_: selected["path"])
    monkeypatch.setattr(core, "load_checkpoint_manifest", lambda path, **_: json.loads(Path(path).read_text()))
    return tmp_path, original, selected


class _AllocationReached(Exception):
    """Success boundary: resume checks passed, before any scheduler/model work."""


@pytest.fixture
def execute_to_allocation(monkeypatch):
    # Preserve payload/spec hashes, resource binding, and actual resume validation.
    # Checkout, source-file and model-asset checks are unrelated to this CPU test.
    for name in ("_validate_checkout_binding", "_validate_method_binding", "_validate_task_binding",
                 "_validate_model_binding", "_validate_gpu_phased_runtime_allocation"):
        monkeypatch.setattr(core, name, lambda *args, **kwargs: None)

    def stop(*args, **kwargs):
        raise _AllocationReached

    monkeypatch.setattr(core, "validate_cpu_pool_allocation", stop)
    return lambda path: core._execute_payload_locked(path, source_env={}, lock_fd=-1)


def _resolve(checkpoint, **kwargs):
    root, _, _ = checkpoint
    path = core.resolve_resume_to_disk(run_dir=root / "run", checkpoint=24, **kwargs)
    return path, core.load_payload(path)


def test_default_resume_preserves_all_430_resource_parameters(checkpoint, execute_to_allocation):
    _, original, _ = checkpoint
    path, resumed = _resolve(checkpoint)
    assert resumed["cpu_pool"] == original["cpu_pool"]
    assert "cpu_pool_override" not in resumed["resume"]
    assert resumed["base_job_env"]["TT_MAX_CONCURRENT_EVALS"] == "430"
    assert core._training_argv_without_checkpoint_controls(resumed["train_argv"]) == core._training_argv_without_checkpoint_controls(original["train_argv"])
    with pytest.raises(_AllocationReached):
        execute_to_allocation(path)
    assert not (path.parent / "submission.json").exists()


@pytest.mark.parametrize("pool", [None, PROFILE_480])
@pytest.mark.parametrize("equals", [False, True])
def test_pending_resume_can_save_every_five_without_rewriting_checkpoint(
    checkpoint, execute_to_allocation, pool, equals,
):
    _, original, selected = checkpoint
    before = selected["path"].read_bytes()
    path, resumed = _resolve(checkpoint, cpu_pool_config=pool)
    spec = json.loads(Path(resumed["spec_path"]).read_text())
    assert original["base_job_env"]["SAVE_INTERVAL"] == "25"
    resumed["base_job_env"]["SAVE_INTERVAL"] = "5"
    argv = resumed["train_argv"]
    pos = argv.index("--save-interval")
    argv[pos:pos + 2] = ["--save-interval=5"] if equals else ["--save-interval", "5"]
    _seal_payload(resumed, spec)
    with pytest.raises(_AllocationReached):
        execute_to_allocation(path)
    assert selected["path"].read_bytes() == before
    assert resumed["resume"]["rollout_id"] == 24
    assert resumed["invariants"]["num_rollout"] == 50


@pytest.mark.parametrize("value,argv_value", [("0", "0"), ("none", "none"), ("bad", "bad"), ("5", "25")])
def test_resume_save_cadence_must_be_positive_and_match_argv(checkpoint, execute_to_allocation, value, argv_value):
    path, resumed = _resolve(checkpoint)
    spec = json.loads(Path(resumed["spec_path"]).read_text())
    resumed["base_job_env"]["SAVE_INTERVAL"] = value
    resumed["train_argv"] = _replace_flag(resumed["train_argv"], "--save-interval", argv_value)
    _seal_payload(resumed, spec)
    with pytest.raises(core.LaunchError, match="SAVE_INTERVAL|save-interval"):
        execute_to_allocation(path)


def test_explicit_430_to_480_preserves_science_and_checkpoint_bytes(checkpoint, execute_to_allocation):
    _, original, selected = checkpoint
    checkpoint_dir = selected["path"].parent
    before = {p.relative_to(checkpoint_dir): p.read_bytes() for p in checkpoint_dir.rglob("*") if p.is_file()}
    path, resumed = _resolve(checkpoint, cpu_pool_config=PROFILE_480)
    contract = resumed["cpu_pool"]
    assert resumed["resume"]["cpu_pool_override"] == {"source": original["cpu_pool"], "target": contract}
    assert (contract["extra_nodes"], contract["extra_cpus"], contract["extra_slots"]) == (4, 192, 95)
    assert resumed["base_job_env"]["TT_MAX_CONCURRENT_EVALS"] == "480"
    expected_argv = _replace_flag(core._training_argv_without_checkpoint_controls(original["train_argv"]),
                                  "--evolving-gym-max-concurrent-evals", "480")
    assert core._training_argv_without_checkpoint_controls(resumed["train_argv"]) == expected_argv
    for key in ("method", "model", "task", "sampling", "run_identity"):
        assert resumed[key] == original[key]
    assert resumed["paths"]["run_dir"] == original["paths"]["run_dir"]
    assert resumed["invariants"] == {**original["invariants"], "fresh_only": False}
    ignored = CHECKPOINT_CONTROLS | POOL_ENV
    assert {k: v for k, v in resumed["base_job_env"].items() if k not in ignored} == {
        k: v for k, v in original["base_job_env"].items() if k not in ignored
    }
    with pytest.raises(_AllocationReached):
        execute_to_allocation(path)
    assert {p.relative_to(checkpoint_dir): p.read_bytes() for p in checkpoint_dir.rglob("*") if p.is_file()} == before
    assert not (path.parent / "submission.json").exists()


@pytest.mark.parametrize("entrypoint", ["execute", "submit"])
def test_undeclared_resource_drift_is_rejected_even_with_valid_hashes(
    checkpoint, execute_to_allocation, entrypoint,
):
    root, _, _ = checkpoint
    path, resumed = _resolve(checkpoint)
    spec = json.loads(Path(resumed["spec_path"]).read_text())
    values = resumed["base_job_env"]
    values[cpu_pool.PROFILE_KEY] = PROFILE_480
    values["TT_MAX_CONCURRENT_EVALS"] = "480"
    resumed["cpu_pool"] = cpu_pool.bind_cpu_pool(root, values)
    values[cpu_pool.CONFIG_ENV] = cpu_pool.config_json(resumed["cpu_pool"])
    resumed["train_argv"] = _replace_flag(resumed["train_argv"], "--evolving-gym-max-concurrent-evals", "480")
    _seal_payload(resumed, spec)
    with pytest.raises(core.LaunchError, match="resume changed|override"):
        if entrypoint == "execute":
            execute_to_allocation(path)
        else:
            core.submit_payload(path, dry_run=True)
    assert not (path.parent / "submission.json").exists()
    assert not (path.parent / "scheduler_submission.json").exists()


@pytest.mark.parametrize("mutation", ["other-env", "science-argv"])
@pytest.mark.parametrize("entrypoint", ["execute", "submit"])
def test_explicit_pool_override_cannot_change_other_experiment_parameters(
    checkpoint, execute_to_allocation, mutation, entrypoint,
):
    path, resumed = _resolve(checkpoint, cpu_pool_config=PROFILE_480)
    spec = json.loads(Path(resumed["spec_path"]).read_text())
    if mutation == "other-env":
        resumed["base_job_env"]["EVAL_CPUS_PER_TASK"] = "4"
    else:
        resumed["train_argv"] = _replace_flag(resumed["train_argv"], "--lr", "5e-5")
    _seal_payload(resumed, spec)
    with pytest.raises(core.LaunchError, match="resume changed|override"):
        if entrypoint == "execute":
            execute_to_allocation(path)
        else:
            core.submit_payload(path, dry_run=True)
    assert not (path.parent / "submission.json").exists()
    assert not (path.parent / "scheduler_submission.json").exists()


def test_next_checkpoint_resumes_480_without_another_override(checkpoint, execute_to_allocation):
    root, _, selected = checkpoint
    _, first = _resolve(checkpoint, cpu_pool_config=PROFILE_480)
    first_spec = json.loads(Path(first["spec_path"]).read_text())
    next_manifest = {
        "rollout_id": 29, "total_rollouts": 50, "origin_spec": first_spec, "origin_payload": first,
        "manifest_sha256": "c" * 64, "launch_run_id": first["launch_run_id"],
        "run_dir": first["paths"]["run_dir"],
    }
    selected["path"] = root / "run/resume/checkpoints/rollout_0000029/manifest.json"
    _write_json(selected["path"], next_manifest)
    before = selected["path"].read_bytes()
    path = core.resolve_resume_to_disk(run_dir=root / "run", checkpoint=29)
    resumed = core.load_payload(path)
    assert resumed["cpu_pool"] == first["cpu_pool"]
    assert resumed["base_job_env"]["TT_MAX_CONCURRENT_EVALS"] == "480"
    assert resumed["resume"]["source_launch_run_id"] == first["launch_run_id"]
    assert resumed["resume"]["rollout_id"] == 29
    assert "cpu_pool_override" not in resumed["resume"]
    assert core._training_argv_without_checkpoint_controls(resumed["train_argv"]) == core._training_argv_without_checkpoint_controls(first["train_argv"])
    with pytest.raises(_AllocationReached):
        execute_to_allocation(path)
    assert selected["path"].read_bytes() == before


def test_resume_cli_exposes_only_the_specific_cpu_pool_override(monkeypatch, capsys):
    captured = {}

    def resolve(**kwargs):
        captured.update(kwargs)
        return Path("/tmp/resume-test-payload.json")

    monkeypatch.setattr(cli, "resolve_resume_to_disk", resolve)
    monkeypatch.setattr(cli, "_handoff_launch", lambda *args: None)
    args = ["resume", "--run-dir", "/run", "--checkpoint", "24", "--cpu-pool-config", PROFILE_480]
    assert cli.main(args) == 0
    assert str(captured["cpu_pool_config"]) == PROFILE_480
    assert captured["checkpoint"] == 24
    assert capsys.readouterr().out.strip() == "/tmp/resume-test-payload.json"
    with pytest.raises(SystemExit):
        cli.build_parser().parse_args([*args, "--set", "TT_MAX_CONCURRENT_EVALS=512"])


@pytest.mark.parametrize("side", ["source", "target"])
def test_override_audit_must_bind_exact_checkpoint_and_target_contract(checkpoint, execute_to_allocation, side):
    path, resumed = _resolve(checkpoint, cpu_pool_config=PROFILE_480)
    resumed["resume"]["cpu_pool_override"][side]["extra_slots"] += 1
    spec = json.loads(Path(resumed["spec_path"]).read_text())
    spec["resume"] = copy.deepcopy(resumed["resume"])
    _seal_payload(resumed, spec)
    with pytest.raises(core.LaunchError, match="override"):
        execute_to_allocation(path)
    assert not (path.parent / "submission.json").exists()


def test_hold_only_changes_scheduler_argv_and_is_retained_in_receipt(
    checkpoint, execute_to_allocation, monkeypatch,
):
    path, resumed = _resolve(checkpoint, cpu_pool_config=PROFILE_480)
    payload_bytes = path.read_bytes()
    spec_path = Path(resumed["spec_path"])
    spec_bytes = spec_path.read_bytes()
    calls = []

    def sbatch(argv, **kwargs):
        calls.append((argv, kwargs))
        return SimpleNamespace(returncode=0, stdout="98765\n", stderr="")

    monkeypatch.setattr(core.subprocess, "run", sbatch)
    monkeypatch.setattr(core, "_preflight_cpu_pool_runtime", lambda *_: {"test": "no runtime or Slurm work"})
    normal = core.submit_payload(path, dry_run=True, qos="scavenger")
    held = core.submit_payload(path, dry_run=True, qos="scavenger", hold=True)
    assert "--hold" not in normal["argv"]
    assert held["argv"].count("--hold") == 1
    assert [arg for arg in held["argv"] if arg != "--hold"] == normal["argv"]
    assert calls == []
    result = core.submit_payload(path, hold=True, qos="scavenger", source_env={"PATH": "/usr/bin"})
    assert result["slurm_job_id"] == "98765"
    assert len(calls) == 1 and calls[0][0] == held["argv"]
    receipt = json.loads(Path(result["receipt_path"]).read_text())
    assert receipt["argv"] == held["argv"]
    assert receipt["status"] == "accepted"
    assert path.read_bytes() == payload_bytes
    assert spec_path.read_bytes() == spec_bytes


def test_submit_cli_forwards_explicit_hold(monkeypatch, capsys):
    calls = []
    monkeypatch.setattr(cli, "submit_payload", lambda *args, **kwargs: calls.append((args, kwargs)) or {})
    assert cli.main(["submit", "--payload", "/tmp/p.json", "--dry-run", "--hold", "--qos", "scavenger"]) == 0
    assert calls == [((Path("/tmp/p.json"),), {"dry_run": True, "qos": "scavenger", "hold": True, "partition": None, "cpu_partition": None})]
    assert json.loads(capsys.readouterr().out) == {}


def test_resume_rejects_retired_execution_backend_overlay(checkpoint):
    _, _, selected = checkpoint
    manifest = json.loads(selected["path"].read_text())
    spec, payload = manifest["origin_spec"], manifest["origin_payload"]
    for artifact in (spec, payload):
        artifact["task"]["execution_backend_overlay"] = {}
    spec["spec_hash"] = core.hash_object(spec, "spec_hash")
    payload["spec_hash"] = spec["spec_hash"]
    payload["payload_hash"] = core.hash_object(payload, "payload_hash")
    _write_json(selected["path"], manifest)
    before = selected["path"].read_bytes()
    with pytest.raises(core.LaunchError, match="task|backend"):
        _resolve(checkpoint)
    assert selected["path"].read_bytes() == before
