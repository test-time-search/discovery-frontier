"""Frozen per-run memory and generation diagnostics controls, without GPUs."""

from __future__ import annotations

import copy
import os
from pathlib import Path

import pytest

from scripts.config.yaml_to_shell_exports import load_config_mapping
from tools.tt_launch import core
from tools.tt_launch.registry import inherited_environment


ROOT = Path(__file__).resolve().parents[1]
TRIAL = {"TT_SGLANG_MEM_FRACTION_STATIC": "0.85", "TT_GENERATION_DIAGNOSTICS": "1"}


def build(monkeypatch, model="qwen3_8b", overrides=None, ambient=None, **kwargs):
    monkeypatch.setattr(core, "repository_revision", lambda root: "a" * 40)
    return core.build_launch_artifacts(
        config=ROOT / f"configs/ahc/{model}/ahc058.yaml",
        method=ROOT / "configs/methods/dft.yaml", purpose="full", run_label="repDiag",
        launch_run_id="00000000-0000-4000-8000-000000000001",
        run_timestamp_utc="20260908T1200Z",
        source_env={"USER": "tester", "PATH": os.environ["PATH"], **(ambient or {})},
        overrides={"SAVE_INTERVAL": "1", **(overrides or {})}, checkpoint_stop_after=1,
        **kwargs,
    )


@pytest.mark.parametrize("model", ["qwen3_8b", "qwen38_27b"])
@pytest.mark.parametrize("value", ["0", "1", "-0.1", "1.1", "nan", "inf", "", "invalid"])
def test_invalid_fraction_is_rejected_before_compilation(monkeypatch, model, value):
    with pytest.raises(core.LaunchError, match="TT_SGLANG_MEM_FRACTION_STATIC"):
        build(monkeypatch, model, {"TT_SGLANG_MEM_FRACTION_STATIC": value},
              compiler=lambda *a, **kw: pytest.fail("invalid fraction reached compiler"))


@pytest.mark.parametrize("value", ["True", "2", "", "invalid"])
def test_diagnostics_switch_is_explicit_and_canonical(monkeypatch, value):
    with pytest.raises(core.LaunchError, match="TT_GENERATION_DIAGNOSTICS"):
        build(monkeypatch, overrides={"TT_GENERATION_DIAGNOSTICS": value},
              compiler=lambda *a, **kw: pytest.fail("invalid switch reached compiler"))


@pytest.mark.parametrize("model", ["qwen3_8b", "qwen38_27b"])
@pytest.mark.parametrize("drift", [
    "fraction_value", "fraction_duplicate", "fraction_duplicate_equals",
    "diagnostic_value", "diagnostic_duplicate", "diagnostic_missing", "directory_env",
])
def test_frozen_trial_rejects_compiled_argument_drift(monkeypatch, model, drift):
    _, payload = build(monkeypatch, model, TRIAL)
    argv, env = list(payload["train_argv"]), dict(payload["base_job_env"])
    fraction_flag, diagnostic_flag = "--sglang-mem-fraction-static", "--tt-generation-diagnostics-dir"
    if drift == "fraction_value":
        argv[argv.index(fraction_flag) + 1] = "0.9"
    elif drift == "fraction_duplicate":
        argv.extend([fraction_flag, "0.85"])
    elif drift == "fraction_duplicate_equals":
        argv.append(f"{fraction_flag}=0.85")
    elif drift == "diagnostic_value":
        argv[argv.index(diagnostic_flag) + 1] = "/tmp/unrelated-generation"
    elif drift == "diagnostic_duplicate":
        argv.extend([diagnostic_flag, env["TT_GENERATION_DIAGNOSTICS_DIR"]])
    elif drift == "diagnostic_missing":
        index = argv.index(diagnostic_flag)
        del argv[index:index + 2]
    else:
        env["TT_GENERATION_DIAGNOSTICS_DIR"] = "/tmp/unrelated-generation"
    with pytest.raises(core.LaunchError, match="mem-fraction-static|generation-diagnostics-dir"):
        core._assert_canonical_argv(argv, values=env)


@pytest.mark.parametrize("model", ["qwen3_8b", "qwen38_27b"])
def test_defaults_ignore_ambient_trial_controls(monkeypatch, model):
    config_path = ROOT / f"configs/ahc/{model}/ahc058.yaml"
    configured = load_config_mapping(config_path)
    fraction = str(configured["TT_SGLANG_MEM_FRACTION_STATIC"])
    ambient = {**TRIAL, "TT_SGLANG_MEM_FRACTION_STATIC": "0.99",
               "TT_GENERATION_DIAGNOSTICS_DIR": "/tmp/ambient-generation",
               "ROLLOUT_NUM_GPUS_PER_ENGINE": "2"}
    clean = build(monkeypatch, model)
    assert build(monkeypatch, model, ambient=ambient) == clean
    spec, payload = clean
    assert core._arg_values(payload["train_argv"], "--sglang-mem-fraction-static") == [fraction]
    assert "--tt-generation-diagnostics-dir" not in payload["train_argv"]
    assert not {"TT_GENERATION_DIAGNOSTICS", "TT_GENERATION_DIAGNOSTICS_DIR"}.intersection(payload["base_job_env"])
    assert payload["base_job_env"]["TT_SGLANG_MEM_FRACTION_STATIC"] == fraction
    assert spec["winning_sources"]["TT_SGLANG_MEM_FRACTION_STATIC"] == (
        f"task_profile:{config_path.relative_to(ROOT)}"
    )
    assert not (set(TRIAL) | {"TT_GENERATION_DIAGNOSTICS_DIR"}).intersection(inherited_environment(ambient))


@pytest.mark.parametrize("override", [
    {"TT_SGLANG_MEM_FRACTION_STATIC": "0.85"}, {"TT_GENERATION_DIAGNOSTICS": "1"},
    {"ROLLOUT_NUM_GPUS_PER_ENGINE": "2"},
])
def test_trial_overrides_do_not_restore_retired_model(monkeypatch, override):
    with pytest.raises(core.LaunchError, match="not registered|does not exist"):
        build(monkeypatch, "gpt_oss_120b", override)


def test_diagnostic_directory_cannot_be_overridden_independently(monkeypatch):
    with pytest.raises(core.LaunchError, match="CLI override is not allowed"):
        build(monkeypatch, overrides={"TT_GENERATION_DIAGNOSTICS_DIR": "/tmp/arbitrary"})


@pytest.mark.parametrize("overrides", [{}, {"TT_GENERATION_DIAGNOSTICS": "0"}])
def test_disabled_diagnostics_reject_added_flag_or_directory(monkeypatch, overrides):
    _, payload = build(monkeypatch, overrides=overrides)
    argv, env = payload["train_argv"], payload["base_job_env"]
    assert "TT_GENERATION_DIAGNOSTICS_DIR" not in env
    with pytest.raises(core.LaunchError, match="generation-diagnostics-dir"):
        core._assert_canonical_argv([*argv, "--tt-generation-diagnostics-dir", "/tmp/injected"], values=env)
    with pytest.raises(core.LaunchError, match="TT_GENERATION_DIAGNOSTICS_DIR"):
        core._assert_canonical_argv(argv, values={**env, "TT_GENERATION_DIAGNOSTICS_DIR": "/tmp/injected"})


@pytest.mark.parametrize("model", ["qwen3_8b", "qwen38_27b"])
@pytest.mark.parametrize("historical", [False, True])
def test_resume_preserves_new_trial_or_historical_fraction_without_recompile(tmp_path, monkeypatch, model, historical):
    spec, payload = build(monkeypatch, model, {} if historical else TRIAL)
    # Exercise snapshot preservation only; GPU tensors are not fabricated.
    for artifact in (spec, payload):
        artifact["repo_root_realpath"] = str(tmp_path)
        artifact["train_entrypoint_realpath"] = str(tmp_path / "train.py")
    payload["train_argv"][0] = str(tmp_path / "train.py")
    if historical:
        # Model the earlier snapshot before task YAML bound this field, even if
        # the current task profile now supplies it for fresh launches.
        key = "TT_SGLANG_MEM_FRACTION_STATIC"
        for values in (payload["base_job_env"], spec["resolved_values"], spec["winning_sources"]):
            values.pop(key, None)
        spec["ownership_registry"]["spec_owned"] = [
            value for value in spec["ownership_registry"]["spec_owned"] if value != key
        ]
        assert "TT_SGLANG_MEM_FRACTION_STATIC" not in payload["base_job_env"]
        payload["train_argv"][payload["train_argv"].index("--sglang-mem-fraction-static") + 1] = "0.7"
    payload["train_argv_hash"] = core.hash_train_argv(payload["train_argv"])
    spec["spec_hash"] = core.hash_object(spec, "spec_hash")
    payload["spec_hash"] = spec["spec_hash"]
    payload["payload_hash"] = core.hash_object(payload, "payload_hash")
    manifest_path = tmp_path / "r0" / "manifest.json"
    manifest = {"rollout_id": 0, "total_rollouts": int(payload["base_job_env"]["NUM_ROLLOUT"]),
                "origin_payload": copy.deepcopy(payload), "origin_spec": copy.deepcopy(spec),
                "manifest_sha256": "b" * 64, "launch_run_id": payload["launch_run_id"]}
    monkeypatch.setattr(core, "repository_root", lambda: tmp_path)
    monkeypatch.setattr(core, "select_checkpoint", lambda *a: manifest_path)
    monkeypatch.setattr(core, "load_checkpoint_manifest", lambda *a, **kw: manifest)
    monkeypatch.setattr(core, "compile_train_argv", lambda *a, **kw: pytest.fail("resume recompiled"))
    resumed = core.load_payload(core.resolve_resume_to_disk(run_dir=tmp_path, checkpoint=0))
    assert core._training_argv_without_checkpoint_controls(resumed["train_argv"]) == (
        core._training_argv_without_checkpoint_controls(payload["train_argv"])
    )
    for key in (*TRIAL, "TT_GENERATION_DIAGNOSTICS_DIR"):
        assert resumed["base_job_env"].get(key) == payload["base_job_env"].get(key)
    assert core._arg_values(resumed["train_argv"], "--sglang-mem-fraction-static") == ["0.7" if historical else "0.85"]
    core._validate_spec(resumed)
    core._validate_payload_evidence(resumed)


@pytest.mark.parametrize("tp", ["1", "2", "4", "8"])
@pytest.mark.parametrize("rollout_width", ["1", "2", "4", "8"])
def test_qwen3_training_and_rollout_topologies_are_independent(monkeypatch, tp, rollout_width):
    _, payload = build(monkeypatch, overrides={"TENSOR_MODEL_PARALLEL_SIZE": tp,
                                               "ROLLOUT_NUM_GPUS_PER_ENGINE": rollout_width})
    argv, env = payload["train_argv"], payload["base_job_env"]
    assert core._arg_values(argv, "--tensor-model-parallel-size") == [tp]
    assert core._arg_values(argv, "--rollout-num-gpus-per-engine") == [rollout_width]
    # Changing TP does not silently replace the profile's explicit SP choice.
    assert payload["base_job_env"]["SEQUENCE_PARALLEL_ENABLED"] == "False"
    assert argv.count("--sequence-parallel") == 0
    core._assert_canonical_argv(argv, values=env)


@pytest.mark.parametrize("width", ["0", "-1", "1.5", "invalid", ""])
def test_qwen3_invalid_rollout_width_is_rejected_before_compile(monkeypatch, width):
    with pytest.raises(core.LaunchError, match="ROLLOUT_NUM_GPUS_PER_ENGINE"):
        build(monkeypatch, overrides={"ROLLOUT_NUM_GPUS_PER_ENGINE": width},
              compiler=lambda *a, **kw: pytest.fail("invalid width reached compiler"))


@pytest.mark.parametrize("width", ["4", "8"])
def test_qwen3_yaml_rollout_width_reaches_final_argv(monkeypatch, width):
    render = core.render_config_values

    def configured(*args, **kwargs):
        return {**render(*args, **kwargs), "ROLLOUT_NUM_GPUS_PER_ENGINE": width}

    monkeypatch.setattr(core, "render_config_values", configured)
    _, payload = build(monkeypatch)
    assert payload["base_job_env"]["ROLLOUT_NUM_GPUS_PER_ENGINE"] == width
    assert core._arg_values(payload["train_argv"], "--rollout-num-gpus-per-engine") == [width]
    argv = list(payload["train_argv"])
    argv[argv.index("--rollout-num-gpus-per-engine") + 1] = "2"
    with pytest.raises(core.LaunchError, match="rollout-num-gpus-per-engine"):
        core._assert_canonical_argv(argv, values=payload["base_job_env"])


@pytest.mark.parametrize("tp", ["2", "4"])
def test_qwen3_tp2_rollout_keeps_training_sequence_parallel(monkeypatch, tp):
    _, payload = build(monkeypatch, overrides={"TENSOR_MODEL_PARALLEL_SIZE": tp,
                                               "SEQUENCE_PARALLEL_ENABLED": "True",
                                               "ROLLOUT_NUM_GPUS_PER_ENGINE": "2"})
    argv = list(payload["train_argv"])
    argv.remove("--sequence-parallel")
    with pytest.raises(core.LaunchError, match="sequence-parallel"):
        core._assert_canonical_argv(argv, values=payload["base_job_env"])
