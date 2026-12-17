"""One YAML boolean controls Evidence V2 on fresh runs and resume."""

import ast
import copy
import inspect
import os
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace

import pytest

from scripts.config.yaml_to_shell_exports import load_config_mapping, render_config_values
from tools.tt_launch import core
from tools.tt_launch.__main__ import build_parser

ROOT = Path(__file__).resolve().parents[1]
KEY = "TT_EVIDENCE_ENABLED"
FLAG = "--tt-execution-evidence-v2-enabled"
RETIRED_KEYS = {"TT_BATCH_AUDIT_ENABLED", "TT_EXECUTION_EVIDENCE_V2_ENABLED"}


def build(monkeypatch, tmp_path, *, enabled="true", model="qwen3_8b", purpose="full",
          method="dft", training=True, stop=None):
    config = ROOT / f"configs/erdos_min_overlap/{model}/erdos.yaml"
    lines = [line for line in config.read_text().splitlines()
             if not line.startswith((KEY + ":", "IS_TRAINING:"))]
    if enabled is not None:
        lines.append(f"{KEY}: {enabled}")
    lines.append(f"IS_TRAINING: {str(training).lower()}")
    yaml = tmp_path / "experiment.yaml"
    yaml.write_text("\n".join(lines) + "\n")
    monkeypatch.setattr(core, "render_config_values", lambda path, **kw: render_config_values(yaml, **kw))
    monkeypatch.setattr(core, "repository_revision", lambda root: "a" * 40)
    return core.build_launch_artifacts(
        config=config, method=ROOT / f"configs/methods/{method}.yaml", purpose=purpose, run_label="repEvid",
        launch_run_id="00000000-0000-4000-8000-000000000001", run_timestamp_utc="20260912T1200Z",
        checkpoint_stop_after=stop,
        source_env={"USER": "tester", "PATH": os.environ["PATH"], KEY: "False",
                    "TT_BATCH_AUDIT_ENABLED": "True", "TT_EXECUTION_EVIDENCE_V2_ENABLED": "True"},
    )


@pytest.mark.parametrize("model", ["qwen3_8b", "qwen38_27b"])
@pytest.mark.parametrize("purpose", ["smoke", "full"])
@pytest.mark.parametrize("method", ["dft", "puct_hard_lineage"])
@pytest.mark.parametrize("enabled", [True, False])
def test_yaml_boolean_owns_real_runtime_flag(monkeypatch, tmp_path, model, purpose, method, enabled):
    warning = pytest.warns(UserWarning, match="complete TT checkpoint/resume") if not enabled else nullcontext()
    with warning:
        spec, payload = build(monkeypatch, tmp_path, enabled=str(enabled).lower(), model=model, purpose=purpose, method=method)
    env, argv = payload["base_job_env"], payload["train_argv"]
    assert env[KEY] == str(enabled)
    assert not RETIRED_KEYS.intersection(env)
    assert spec["winning_sources"][KEY].startswith("task_profile:")
    assert argv.count(FLAG) == int(enabled)
    assert "--tt-batch-audit-enabled" not in argv
    assert payload["invariants"]["evidence_enabled"] is enabled
    assert not {"audit_enabled", "execution_evidence_v2_enabled", "evidence_mode"}.intersection(payload["invariants"])
    assert ("--tt-checkpoint-enabled" in argv) is enabled
    assert core._arg_values(argv, "--save-interval") == ["5"]
    assert core._arg_values(argv, "--save")  # Ordinary saving is not removed.
    assert core._validate_payload_evidence(payload) is enabled


@pytest.mark.parametrize("model", ["qwen3_8b", "qwen38_27b"])
def test_missing_key_rejected_despite_ambient_false(monkeypatch, tmp_path, model):
    with pytest.raises(core.LaunchError, match="TT_EVIDENCE_ENABLED"):
        build(monkeypatch, tmp_path, model=model, enabled=None)


@pytest.mark.parametrize("model", ["qwen3_8b", "qwen38_27b"])
@pytest.mark.parametrize("enabled", [True, False])
def test_rollout_only_search_checkpoint_follows_evidence_setting(monkeypatch, tmp_path, model, enabled):
    with pytest.warns(UserWarning) if not enabled else nullcontext():
        _, payload = build(monkeypatch, tmp_path, model=model, enabled=str(enabled).lower(), training=False)
    assert "--debug-rollout-only" in payload["train_argv"]
    assert (FLAG in payload["train_argv"]) is enabled
    assert ("--tt-checkpoint-enabled" in payload["train_argv"]) is enabled
    assert core._validate_payload_evidence(payload) is enabled


@pytest.mark.parametrize("value", ['"true"', "0", "1", "null", "Ture", "[]", "{}"])
def test_nonboolean_yaml_rejected_before_shell(monkeypatch, tmp_path, value):
    monkeypatch.setattr(core.subprocess, "run", lambda *a, **kw: pytest.fail("invalid YAML reached compiler"))
    with pytest.raises(core.LaunchError, match="TT_EVIDENCE_ENABLED must be a YAML boolean"):
        build(monkeypatch, tmp_path, enabled=value)


@pytest.mark.parametrize("key", sorted(RETIRED_KEYS))
@pytest.mark.parametrize("value", ["true", "false"])
def test_retired_yaml_keys_rejected(tmp_path, key, value):
    path = tmp_path / "old.yaml"
    path.write_text(f"{key}: {value}\n")
    with pytest.raises(ValueError, match="Unknown keys.*" + key):
        load_config_mapping(path)


@pytest.mark.parametrize("mode", ["v2", "off", "legacy"])
def test_cli_and_builder_have_no_mode_selector(mode):
    assert "evidence_mode" not in inspect.signature(core.build_launch_artifacts).parameters
    args = ["dry-run", "--config", "x.yaml", "--method", "dft.yaml", "--purpose", "full", "--replicate", "repA"]
    assert not hasattr(build_parser().parse_args(args), "evidence_mode")
    with pytest.raises(SystemExit):
        build_parser().parse_args([*args, "--evidence-mode", mode])


def test_evidence_cannot_be_overridden_by_cli_set(monkeypatch):
    monkeypatch.setattr(core, "repository_revision", lambda root: "a" * 40)
    with pytest.raises(core.LaunchError, match="TT_EVIDENCE_ENABLED"):
        core.build_launch_artifacts(
            config=ROOT / "configs/erdos_min_overlap/qwen3_8b/erdos.yaml",
            method=ROOT / "configs/methods/dft.yaml", purpose="full", run_label="repEvid",
            overrides={KEY: "False"}, source_env={"USER": "tester", "PATH": os.environ["PATH"]},
        )


@pytest.mark.parametrize("enabled", [True, False])
@pytest.mark.parametrize("mutation", ["argv", "metadata", "legacy", "checkpoint"])
def test_frozen_boolean_and_writer_cannot_drift(monkeypatch, tmp_path, enabled, mutation):
    with pytest.warns(UserWarning) if not enabled else nullcontext():
        _, original = build(monkeypatch, tmp_path, enabled=str(enabled).lower())
    payload = copy.deepcopy(original)
    if mutation == "argv":
        if enabled:
            payload["train_argv"].remove(FLAG)
        else:
            payload["train_argv"].append(FLAG)
    elif mutation == "metadata":
        payload["invariants"]["evidence_enabled"] = not enabled
    elif mutation == "legacy":
        payload["train_argv"].append("--tt-batch-audit-enabled")
    elif enabled:
        payload["train_argv"].remove("--tt-checkpoint-enabled")
    else:
        payload["base_job_env"]["TT_CHECKPOINT_ENABLED"] = "1"
        payload["train_argv"].append("--tt-checkpoint-enabled")
    with pytest.raises(core.LaunchError):
        core._validate_payload_evidence(payload)


def test_checkpoint_stop_with_evidence_off_is_explicit_error(monkeypatch, tmp_path):
    with pytest.warns(UserWarning, match="checkpoint/resume"), pytest.raises(core.LaunchError, match="evidence-enabled saving"):
        build(monkeypatch, tmp_path, enabled="false", stop=25)


def test_v2_resume_preserves_frozen_argv_and_evidence_setting(monkeypatch, tmp_path):
    spec, payload = build(monkeypatch, tmp_path)
    original = copy.deepcopy((spec, payload))
    manifest = {"origin_spec": spec, "origin_payload": payload, "rollout_id": 0, "total_rollouts": 50,
                "manifest_sha256": "b" * 64, "launch_run_id": payload["launch_run_id"]}
    monkeypatch.setattr(core, "select_checkpoint", lambda *a: tmp_path / "manifest.json")
    monkeypatch.setattr(core, "load_checkpoint_manifest", lambda *a, **kw: manifest)
    monkeypatch.setattr(core, "compile_train_argv", lambda *a, **kw: pytest.fail("resume recompiled frozen argv"))
    # Capture the real resume resolver's writes; never create run directories.
    writes = {}
    monkeypatch.setattr(Path, "mkdir", lambda *a, **kw: None)
    monkeypatch.setattr(core, "_write_json", lambda path, data: writes.update({path.name: data}))
    core.resolve_resume_to_disk(run_dir=tmp_path)
    resumed = writes["execution_payload.json"]
    assert core._validate_payload_evidence(resumed) is True
    assert core._training_argv_without_checkpoint_controls(resumed["train_argv"]) == core._training_argv_without_checkpoint_controls(payload["train_argv"])
    assert resumed["base_job_env"][KEY] == "True"
    assert (spec, payload) == original


@pytest.mark.parametrize("mode", ["old_snapshot", "mixed_switches", "mixed_invariants"])
def test_frozen_payload_rejects_retired_evidence_settings(monkeypatch, tmp_path, mode):
    _, payload = build(monkeypatch, tmp_path)
    env = payload["base_job_env"]
    if mode in {"old_snapshot", "mixed_switches"}:
        env.update(TT_BATCH_AUDIT_ENABLED="False", TT_EXECUTION_EVIDENCE_V2_ENABLED="True")
    if mode in {"old_snapshot", "mixed_invariants"}:
        payload["invariants"].update(audit_enabled=False, execution_evidence_v2_enabled=True, evidence_mode="v2")
    if mode == "old_snapshot":
        env.pop(KEY)
        payload["invariants"].pop("evidence_enabled")
    original = copy.deepcopy(payload)
    with pytest.raises(core.LaunchError):
        core._validate_payload_evidence(payload)
    assert payload == original


def test_all_experiment_yamls_enable_one_evidence_setting():
    paths = [p for p in (ROOT / "configs").glob("*/*/*.yaml") if p.parent.name in {"qwen3_8b", "qwen38_27b"}]
    assert len(paths) == 20
    for path in paths:
        values = load_config_mapping(path)
        assert values[KEY] is True
        assert not RETIRED_KEYS.intersection(values)


def test_native_legacy_writer_entry_is_removed_and_programmatic_optin_rejected():
    source = (ROOT / "slime/utils/arguments.py").read_text()
    assert '"--tt-batch-audit-enabled",' not in source
    node = next(n for n in ast.parse(source).body if isinstance(n, ast.FunctionDef)
                and n.name == "_validate_tt_execution_evidence_v2_args")
    namespace = {}
    exec(compile(ast.Module(body=[node], type_ignores=[]), "arguments.py", "exec"), namespace)
    validate = namespace[node.name]
    validate(SimpleNamespace(tt_execution_evidence_v2_enabled=False))
    with pytest.raises(ValueError, match="Legacy evidence writing is retired"):
        validate(SimpleNamespace(tt_execution_evidence_v2_enabled=False, tt_batch_audit_enabled=True))
