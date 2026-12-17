"""Source relocation of frozen launches; no Slurm or model deserialization."""

import copy
import json
import os
from pathlib import Path
import shutil
from types import SimpleNamespace

import pytest

from tools.tt_launch import core
import tools.tt_launch.__main__ as cli


ROOT = Path(__file__).resolve().parents[1]


def seal(spec, payload):
    spec["resolved_values"] = {k: v for k, v in payload["base_job_env"].items() if k != "TT_RESOLVED_LAUNCH"}
    for key in ("paths", "task", "cpu_pool", "invariants", "resume"):
        if key in payload:
            spec[key] = copy.deepcopy(payload[key])
    spec["spec_hash"] = core.hash_object(spec, "spec_hash")
    payload["spec_hash"] = spec["spec_hash"]
    payload["train_argv_hash"] = core.hash_train_argv(payload["train_argv"])
    payload["payload_hash"] = core.hash_object(payload, "payload_hash")


@pytest.fixture
def frozen(tmp_path, monkeypatch):
    monkeypatch.setattr(core, "repository_revision", lambda root: ("a" if root == ROOT else "b") * 40)
    spec, payload = core.build_launch_artifacts(
        config=ROOT / "configs/ac_inequalities/qwen3_8b/ac2.yaml",
        method=ROOT / "configs/methods/dft.yaml", purpose="full", run_label="repMove",
        source_env={"USER": "tester", "PATH": os.environ["PATH"]},
        overrides={"SAVE_PATH": str(tmp_path / "data"), "SAVE_INTERVAL": "25"},
    )
    target = tmp_path / "new-checkout"
    for name in ("INITIAL_PROGRAM", "EVALUATOR_FILE", "MODEL_SCRIPT_PATH", "CONFIG_YAML", "EXPERIMENT_CONFIG"):
        source = Path(payload["base_job_env"][name])
        destination = target / source.relative_to(ROOT)
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, destination)
    pool = payload["cpu_pool"]
    destination = target / pool["profile_relative_path"]
    destination.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(pool["profile_path"], destination)
    (target / "train.py").write_text("# selected source entrypoint\n")
    (tmp_path / "artifacts").mkdir()
    for key, name in (("spec_path", "spec.json"), ("payload_path", "execution_payload.json"), ("readback_path", "readback.json")):
        payload["paths"][key] = str(tmp_path / "artifacts" / name)
    payload["spec_path"] = payload["paths"]["spec_path"]
    seal(spec, payload)
    return spec, payload, target


def resume_pair(frozen, monkeypatch):
    spec, original, target = frozen
    manifest = {"manifest_sha256": "c" * 64, "rollout_id": 24, "total_rollouts": 50,
                "launch_run_id": original["launch_run_id"], "run_dir": original["paths"]["run_dir"],
                "origin_payload": copy.deepcopy(original), "origin_spec": copy.deepcopy(spec)}
    monkeypatch.setattr(core, "load_checkpoint_manifest", lambda *a, **kw: copy.deepcopy(manifest))
    payload = copy.deepcopy(original)
    payload["invariants"]["fresh_only"] = False
    checkpoint = str(Path(payload["paths"]["run_dir"]) / "resume/checkpoints/rollout_0000024/manifest.json")
    payload["base_job_env"]["TT_RESUME_CHECKPOINT"] = checkpoint
    payload["train_argv"] += ["--tt-resume-checkpoint", checkpoint]
    payload["resume"] = {"schema_version": "tt_resume_invocation_v1", "checkpoint_path": checkpoint,
                         "checkpoint_sha256": manifest["manifest_sha256"], "rollout_id": 24,
                         "source_launch_run_id": original["launch_run_id"]}
    seal(spec, payload)
    return spec, payload, target, manifest


def _assert_relocated_task(payload, target):
    path = str(target / payload["task"]["config_relative_path"])
    assert payload["task"]["config_path"] == payload["base_job_env"]["CONFIG_YAML"] == path
    assert core._arg_values(payload["train_argv"], "--evolving-gym-config-path") == [path]


def test_fresh_rebind_preserves_outputs_and_relocates_task(frozen, monkeypatch):
    spec, original, target = frozen
    before = copy.deepcopy((spec, original))
    updated_spec, payload = core.rebind_checkout(spec, original, target)
    assert (spec, original) == before
    assert payload["paths"] == original["paths"]
    _assert_relocated_task(payload, target)
    assert payload["task"]["config_sha256"] == original["task"]["config_sha256"]
    assert payload["cpu_pool"]["profile_sha256"] == original["cpu_pool"]["profile_sha256"]
    for key in ("sampling", "invariants", "run_identity", "launch_run_id"):
        assert payload[key] == original[key]
    assert updated_spec["repo_revision"] == payload["repo_revision"] == "b" * 40
    assert payload["base_job_env"].get("TT_CPU_SCIENTIFIC_DEPS") == original["base_job_env"].get("TT_CPU_SCIENTIFIC_DEPS")
    Path(payload["spec_path"]).write_text(json.dumps(updated_spec))
    Path(payload["paths"]["payload_path"]).write_text(json.dumps(payload))
    monkeypatch.setattr(core, "repository_root", lambda: target)
    core.load_payload(Path(payload["paths"]["payload_path"]))
    core._validate_spec(payload)
    core._validate_checkout_binding(payload)
    core._validate_task_binding(payload, verify_files=True)
    core._validate_model_binding(payload)
    core._validate_cpu_pool_binding(payload, verify_files=True)
    core._validate_payload_evidence(payload)
    assert core.rebind_checkout(updated_spec, payload, target) == (updated_spec, payload)


def test_rebind_rejects_different_initial_program(frozen):
    spec, payload, target = frozen
    (target / Path(payload["base_job_env"]["INITIAL_PROGRAM"]).relative_to(ROOT)).write_text("different seed")
    with pytest.raises(core.LaunchError, match="INITIAL_PROGRAM contents"):
        core.rebind_checkout(spec, payload, target)


@pytest.mark.parametrize("pool_override", [False, True])
def test_relocated_resume_keeps_origin_and_accepts_only_source_changes(frozen, monkeypatch, pool_override):
    spec, original, target, manifest = resume_pair(frozen, monkeypatch)
    if pool_override:
        original["resume"]["cpu_pool_override"] = {
            "source": copy.deepcopy(manifest["origin_payload"]["cpu_pool"]),
            "target": copy.deepcopy(original["cpu_pool"]),
        }
        seal(spec, original)
    before = copy.deepcopy(manifest)
    _, payload = core.rebind_checkout(spec, original, target)
    core._validate_resume_contract(payload)
    assert manifest == before
    assert payload["resume"]["checkpoint_path"] == original["resume"]["checkpoint_path"]
    if pool_override:
        assert payload["resume"]["cpu_pool_override"]["source"] == manifest["origin_payload"]["cpu_pool"]
        assert payload["resume"]["cpu_pool_override"]["target"] == payload["cpu_pool"]
    payload["base_job_env"]["SEED"] = "7"
    with pytest.raises(core.LaunchError, match="frozen experiment parameters"):
        core._validate_resume_contract(payload)


@pytest.mark.parametrize("field", ["task", "sampling", "train_argv", "checkpoint_sha256", "override"])
def test_relocated_resume_rejects_scientific_or_identity_changes(frozen, monkeypatch, field):
    spec, original, target, _ = resume_pair(frozen, monkeypatch)
    _, payload = core.rebind_checkout(spec, original, target)
    if field == "train_argv":
        payload[field] += ["--lr", "7"]
    elif field == "checkpoint_sha256":
        payload["resume"][field] = "f" * 64
    elif field == "override":
        payload["resume"]["source_checkout_override"]["source"] = "/incorrect"
    else:
        payload[field]["scientific_change"] = True
    with pytest.raises(core.LaunchError):
        core._validate_resume_contract(payload)


def test_resolve_resume_with_explicit_checkout_keeps_checkpoint_and_science(frozen, monkeypatch, tmp_path):
    _spec, _payload, target, manifest = resume_pair(frozen, monkeypatch)
    before = copy.deepcopy(manifest)
    selected = tmp_path / "committed-checkpoint.json"
    selected.write_text(json.dumps(manifest))
    checkpoint_bytes = selected.read_bytes()
    monkeypatch.setattr(core, "select_checkpoint", lambda *args: selected)
    monkeypatch.setattr(core, "repository_root", lambda: target)
    monkeypatch.setattr(core, "build_launch_artifacts", lambda **kwargs: pytest.fail("resume must not recompile"))
    with pytest.raises(core.LaunchError, match="original repository"):
        core.resolve_resume_to_disk(run_dir=Path(manifest["run_dir"]), checkpoint=24)
    override = {"source": str(ROOT), "target": str(target)}
    path = core.resolve_resume_to_disk(run_dir=Path(manifest["run_dir"]), checkpoint=24,
                                       source_checkout_override=override)
    payload = core.load_payload(path)
    core._validate_spec(payload)
    core._validate_resume_contract(payload)
    assert payload["resume"]["source_checkout_override"] == override
    _assert_relocated_task(payload, target)
    assert payload["paths"]["run_dir"] == before["run_dir"]
    assert payload["sampling"] == before["origin_payload"]["sampling"]
    assert payload["launch_run_id"] != before["origin_payload"]["launch_run_id"]
    assert manifest == before
    assert selected.read_bytes() == checkpoint_bytes


class Handoff(Exception):
    pass


@pytest.mark.parametrize("command,pointer,origin", [
    ("resolve", "target", None), ("dry-run", "target", None),
    ("resume", "current", "target"), ("resume", "", "target"),
])
@pytest.mark.parametrize("equals", [False, True])
def test_cli_handoff_uses_deployment_pointer_or_checkpoint_origin(tmp_path, monkeypatch, command, pointer, origin, equals):
    current, target = tmp_path / "old", tmp_path / "new"
    for root in (current, target):
        entry = root / "tools/tt_launch/__main__.py"
        entry.parent.mkdir(parents=True)
        entry.write_text("")
    monkeypatch.setattr(cli, "__file__", str(current / "tools/tt_launch/__main__.py"))
    monkeypatch.setattr(cli.subprocess, "run", lambda *a, **kw: SimpleNamespace(
        returncode=0 if pointer else 1, stdout=str(current if pointer == "current" else target) if pointer else ""))
    monkeypatch.setattr(cli, "load_checkpoint_manifest", lambda *a, **kw: {
        "origin_payload": {"repo_root_realpath": str(current if origin == "current" else target)}})
    changes = []
    monkeypatch.setattr(cli.os, "chdir", lambda path: changes.append(path))

    def execute(binary, argv, env):
        assert changes == [target]
        assert env["PYTHONPATH"] == f"{target}:{target / 'openevolve_adapted'}"
        assert argv[1:4] == ["-m", "tools.tt_launch", command]
        assert str(current / "configs/task.yaml") not in " ".join(argv)
        assert str(target / "configs/task.yaml") in " ".join(argv)
        assert str(Path("relative-run").resolve()) in " ".join(argv)
        assert str(tmp_path / "external-method.yaml") in " ".join(argv)
        raise Handoff

    monkeypatch.setattr(cli.os, "execve", execute)
    args = SimpleNamespace(command=command, run_dir=tmp_path / "run", checkpoint=24)
    pairs = [("--config", str(current / "configs/task.yaml")), ("--run-dir", "relative-run"),
             ("--method", str(tmp_path / "external-method.yaml"))]
    argv = [command] + ([f"{key}={value}" for key, value in pairs] if equals else
                        [part for pair in pairs for part in pair])
    with pytest.raises(Handoff):
        cli._handoff_launch(args, argv)
    monkeypatch.setattr(cli, "__file__", str(target / "tools/tt_launch/__main__.py"))
    result = cli._handoff_launch(args, [command])
    assert result is None


def test_resume_retains_current_checkpoint_root_despite_new_launch_pointer(tmp_path, monkeypatch):
    monkeypatch.setattr(cli, "__file__", str(ROOT / "tools/tt_launch/__main__.py"))
    monkeypatch.setattr(cli.subprocess, "run", lambda *a, **kw: SimpleNamespace(returncode=0, stdout=str(tmp_path)))
    monkeypatch.setattr(cli, "load_checkpoint_manifest", lambda *a, **kw: {
        "origin_payload": {"repo_root_realpath": str(ROOT)}})
    monkeypatch.setattr(cli.os, "execve", lambda *args: pytest.fail("resume must retain its checkpoint source"))
    args = SimpleNamespace(command="resume", run_dir=tmp_path / "run", checkpoint=24)
    assert cli._handoff_launch(args, ["resume"]) is None


def test_execute_does_not_follow_runtime_pointer(monkeypatch):
    monkeypatch.setattr(cli, "_handoff_launch", lambda *args: pytest.fail("execute must use frozen payload"))
    monkeypatch.setattr(cli, "execute_payload", lambda path: 17)
    assert cli.main(["execute", "--payload", "/frozen-payload.json"]) == 17
