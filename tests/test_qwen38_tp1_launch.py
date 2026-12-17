"""CPU-only formal compiler/resume contracts, not TP1 GPU memory acceptance."""

from __future__ import annotations

import copy
import json
import os
from pathlib import Path
import subprocess
import sys

import pytest

from tools.tt_launch import core, cpu_pool


ROOT = Path(__file__).resolve().parents[1]
TRIAL = {
    "TT_CONTEXT_WINDOW": "65536",
    "TT_PHASE1_MAX_TOKENS": "40000",
    "ROLLOUT_MAX_RESPONSE_LEN": "65536",
    "TT_REASONING_EFFORT": "medium",
    "TENSOR_MODEL_PARALLEL_SIZE": "1",
    "SEQUENCE_PARALLEL_ENABLED": "False",
    "ROLLOUT_NUM_GPUS_PER_ENGINE": "1",
    "LORA_TARGET_MODULES": "linear_qkv linear_proj linear_fc1 linear_fc2 in_proj out_proj",
}


def build(monkeypatch, overrides=None, *, model="qwen38_27b", config=None, ambient=None):
    monkeypatch.setattr(core, "repository_revision", lambda root: "a" * 40)
    return core.build_launch_artifacts(
        config=config or ROOT / f"configs/erdos_min_overlap/{model}/erdos.yaml",
        method=ROOT / "configs/methods/dft.yaml", purpose="full", run_label="repTP1",
        launch_run_id="00000000-0000-4000-8000-000000000001",
        run_timestamp_utc="20260907T1200Z",
        source_env={"USER": "tester", "PATH": os.environ["PATH"], **(ambient or {})},
        overrides={"SAVE_INTERVAL": "1", **(overrides or {})}, checkpoint_stop_after=1,
    )


@pytest.mark.parametrize("tp", ["1", "2", "4"])
@pytest.mark.parametrize("rollout_gpus", ["1", "2", "4"])
def test_actual_shell_compiles_independent_training_and_rollout_topologies(monkeypatch, tp, rollout_gpus):
    overrides = {**TRIAL, "TENSOR_MODEL_PARALLEL_SIZE": tp,
                 "ROLLOUT_NUM_GPUS_PER_ENGINE": rollout_gpus,
                 "SEQUENCE_PARALLEL_ENABLED": "False" if tp == "1" else "True"}
    spec, payload = build(monkeypatch, overrides)
    argv, env = payload["train_argv"], payload["base_job_env"]
    for key, value in overrides.items():
        assert env[key] == value
        assert spec["winning_sources"][key] == "cli_override"
        assert key in spec["ownership_registry"]["spec_owned"]
    assert env["SEQUENCE_PARALLEL_ENABLED"] == ("False" if tp == "1" else "True")
    assert argv.count("--sequence-parallel") == (0 if tp == "1" else 1)
    if tp == "1":
        assert spec["winning_sources"]["SEQUENCE_PARALLEL_ENABLED"] == (
            "cli_override"
        )
    for flag, value in {
        "--tensor-model-parallel-size": tp, "--rollout-num-gpus-per-engine": rollout_gpus,
        "--actor-num-gpus-per-node": "8", "--tt-renderer-style": "qwen38_medium",
        "--seq-length": "65536", "--sglang-context-length": "65536",
        "--tt-context-window": "65536", "--rollout-max-response-len": "65536",
        "--tt-phase1-max-tokens": "40000", "--rollout-batch-size": "8",
        "--n-samples-per-prompt": "64", "--num-rollout": "50",
        "--save-interval": "1", "--tt-checkpoint-stop-after": "1",
        "--lora-dim": "32", "--lora-alpha": "16",
        "--sglang-mem-fraction-static": "0.85", "--sglang-server-concurrency": "128",
    }.items():
        assert core._arg_values(argv, flag) == [value], flag
    assert "--tt-checkpoint-enabled" in argv
    assert "--bf16" in argv
    assert "--use-lora" in argv
    start = argv.index("--lora-target-modules") + 1
    assert argv[start:start + 6] == TRIAL["LORA_TARGET_MODULES"].split()
    core._validate_payload_evidence(payload)
    core._validate_model_binding(payload)


@pytest.mark.parametrize("key,value", [
    ("TENSOR_MODEL_PARALLEL_SIZE", "0"), ("TENSOR_MODEL_PARALLEL_SIZE", "3"),
    ("TENSOR_MODEL_PARALLEL_SIZE", "6"), ("ROLLOUT_NUM_GPUS_PER_ENGINE", "0"),
    ("ROLLOUT_NUM_GPUS_PER_ENGINE", "3"), ("ROLLOUT_NUM_GPUS_PER_ENGINE", "6"),
    ("ROLLOUT_NUM_GPUS_PER_ENGINE", "invalid"), ("SEQUENCE_PARALLEL_ENABLED", "True"),
])
def test_invalid_topology_or_incompatible_sequence_parallel_fails_before_compilation(monkeypatch, key, value):
    def unexpected_compile(*args, **kwargs):
        pytest.fail("invalid topology reached the shell compiler")

    monkeypatch.setattr(core.subprocess, "run", unexpected_compile)
    with pytest.raises(core.LaunchError, match=key):
        build(monkeypatch, {**TRIAL, key: value})


@pytest.mark.parametrize("tp,rollout_gpus", [
    ("1", "2"), ("4", "1"), ("2", "1"), ("1", "1"), ("1", "4"),
])
def test_gpu_phased_profiles_reject_unsupported_training_or_rollout_topologies(monkeypatch, tp, rollout_gpus):
    with pytest.raises(core.LaunchError, match="gpu phased verifier"):
        build(monkeypatch, {"TENSOR_MODEL_PARALLEL_SIZE": tp,
                            "ROLLOUT_NUM_GPUS_PER_ENGINE": rollout_gpus},
              config=ROOT / "configs/gpu_mode/qwen38_27b/trimul.yaml")


@pytest.mark.parametrize("tp", ["1", "2", "4"])
def test_frozen_environment_and_argv_reject_stale_sequence_parallel(monkeypatch, tp):
    _, payload = build(monkeypatch, {**TRIAL, "TENSOR_MODEL_PARALLEL_SIZE": tp,
                                            "SEQUENCE_PARALLEL_ENABLED": "False" if tp == "1" else "True"})
    stale_env = {**payload["base_job_env"], "SEQUENCE_PARALLEL_ENABLED": "True" if tp == "1" else "False"}
    with pytest.raises(core.LaunchError, match="SEQUENCE_PARALLEL_ENABLED"):
        core._assert_qwen38_model_argv(payload["train_argv"], values=stale_env)
    stale_argv = list(payload["train_argv"])
    if tp == "1":
        stale_argv.append("--sequence-parallel")
    else:
        stale_argv.remove("--sequence-parallel")
    with pytest.raises(core.LaunchError, match="--sequence-parallel"):
        core._assert_qwen38_model_argv(stale_argv, values=payload["base_job_env"])


@pytest.mark.parametrize("flag,value", [
    ("--tensor-model-parallel-size", "2"), ("--rollout-num-gpus-per-engine", "2"),
])
def test_frozen_topology_argv_cannot_drift_from_payload(monkeypatch, flag, value):
    _, payload = build(monkeypatch, TRIAL)
    argv = list(payload["train_argv"])
    argv[argv.index(flag) + 1] = value
    with pytest.raises(core.LaunchError, match=flag):
        core._assert_qwen38_model_argv(argv, values=payload["base_job_env"])


@pytest.mark.parametrize("model,tp,rollout_gpus", [("qwen38_27b", "2", "4"), ("qwen3_8b", "1", "2")])
def test_defaults_and_ambient_environment_are_isolated(monkeypatch, model, tp, rollout_gpus):
    clean_spec, clean_payload = build(monkeypatch, model=model)
    spec, payload = build(monkeypatch, model=model, ambient={**TRIAL, "SEQUENCE_PARALLEL_ENABLED": "False"})
    assert (spec, payload) == (clean_spec, clean_payload)
    env, argv = payload["base_job_env"], payload["train_argv"]
    assert env["SEQUENCE_PARALLEL_ENABLED"] == ("False" if tp == "1" else "True")
    assert spec["winning_sources"]["SEQUENCE_PARALLEL_ENABLED"].startswith("task_profile:")
    assert core._arg_values(argv, "--tensor-model-parallel-size") == [tp]
    assert core._arg_values(argv, "--rollout-num-gpus-per-engine") == [rollout_gpus]
    assert ("--sequence-parallel" in argv) == (tp != "1")


@pytest.mark.parametrize("model,fraction", [
    ("qwen3_8b", "0.85"), ("qwen38_27b", "0.85"),
])
def test_static_memory_fraction_is_model_scoped_and_not_ambient(monkeypatch, model, fraction):
    spec, payload = build(monkeypatch, model=model)
    ambient_spec, ambient_payload = build(monkeypatch, model=model, ambient={
        "TT_SGLANG_MEM_FRACTION_STATIC": "0.99",
        "SGLANG_MEM_FRACTION_STATIC": "0.99",
    })
    assert (spec, payload) == (ambient_spec, ambient_payload)
    assert core._arg_values(payload["train_argv"], "--sglang-mem-fraction-static") == [fraction]
    concurrency = "128"
    assert core._arg_values(payload["train_argv"], "--sglang-server-concurrency") == [concurrency]


@pytest.mark.parametrize("model,key", [
    ("gpt_oss_120b", "TENSOR_MODEL_PARALLEL_SIZE"),
    ("gpt_oss_120b", "ROLLOUT_NUM_GPUS_PER_ENGINE"),
])
def test_opt_in_topologies_do_not_restore_retired_model(monkeypatch, model, key):
    with pytest.raises(core.LaunchError, match="not registered|does not exist"):
        build(monkeypatch, {key: "1"}, model=model)


@pytest.mark.parametrize("fraction", ["0.7", "0.85", "0.9"])
def test_tp1_resume_freezes_complete_trial_profile_without_recompilation(tmp_path, monkeypatch, fraction):
    spec, payload = build(monkeypatch, {**TRIAL, "TT_SGLANG_MEM_FRACTION_STATIC": fraction})
    # Keep this pure launch-snapshot test's output under pytest's temporary root.
    # No checkpoint tensor files or GPU state are fabricated or validated here.
    for artifact in (spec, payload):
        artifact["repo_root_realpath"] = str(tmp_path)
        artifact["train_entrypoint_realpath"] = str(tmp_path / "train.py")
    # Relocate the current Erdos pool's source binding with the fixture root.
    contract = copy.deepcopy(payload["cpu_pool"])
    contract["profile_path"] = str(tmp_path / contract["profile_relative_path"])
    for artifact in (spec, payload):
        artifact["cpu_pool"] = copy.deepcopy(contract)
    payload["base_job_env"][cpu_pool.CONFIG_ENV] = cpu_pool.config_json(contract)
    spec["resolved_values"][cpu_pool.CONFIG_ENV] = cpu_pool.config_json(contract)
    payload["train_argv"][0] = str(tmp_path / "train.py")
    # An explicitly frozen fraction must not be replaced by current YAML defaults.
    payload["train_argv_hash"] = core.hash_train_argv(payload["train_argv"])
    spec["spec_hash"] = core.hash_object(spec, "spec_hash")
    payload["spec_hash"] = spec["spec_hash"]
    payload["payload_hash"] = core.hash_object(payload, "payload_hash")
    manifest_path = tmp_path / "r0" / "manifest.json"
    manifest = {"rollout_id": 0, "total_rollouts": 50,
                "origin_payload": copy.deepcopy(payload), "origin_spec": copy.deepcopy(spec),
                "manifest_sha256": "b" * 64, "launch_run_id": payload["launch_run_id"]}
    monkeypatch.setattr(core, "repository_root", lambda: tmp_path)
    monkeypatch.setattr(core, "select_checkpoint", lambda *args: manifest_path)
    monkeypatch.setattr(core, "load_checkpoint_manifest", lambda *args, **kwargs: manifest)
    monkeypatch.setattr(core, "compile_train_argv", lambda *args, **kwargs: pytest.fail("resume recompiled"))
    resumed = core.load_payload(core.resolve_resume_to_disk(run_dir=tmp_path, checkpoint=0))
    assert core._training_argv_without_checkpoint_controls(resumed["train_argv"]) == (
        core._training_argv_without_checkpoint_controls(payload["train_argv"])
    )
    for key in (*TRIAL, "SEQUENCE_PARALLEL_ENABLED", "NUM_ROLLOUT", "SAVE_INTERVAL"):
        assert resumed["base_job_env"][key] == payload["base_job_env"][key]
    assert resumed["base_job_env"]["SEQUENCE_PARALLEL_ENABLED"] == "False"
    assert "--sequence-parallel" not in resumed["train_argv"]
    assert core._arg_values(resumed["train_argv"], "--sglang-mem-fraction-static") == [fraction]
    assert "--tt-checkpoint-stop-after" not in resumed["train_argv"]
    assert core._arg_values(resumed["train_argv"], "--tt-resume-checkpoint") == [str(manifest_path)]
    core._validate_spec(resumed)
    core._validate_payload_evidence(resumed)


def test_tp1_cli_dry_run_preserves_explicit_trial_overrides():
    command = [
        sys.executable, "-m", "tools.tt_launch", "dry-run",
        "--config", "configs/erdos_min_overlap/qwen38_27b/erdos.yaml",
        "--method", "configs/methods/dft.yaml",
        "--purpose", "full", "--replicate", "repMGT190",
        "--set", "TT_SGLANG_MEM_FRACTION_STATIC=0.9",
        "--set", "TT_SGLANG_SERVER_CONCURRENCY=64",
        "--save-interval", "1", "--checkpoint-stop-after", "1",
    ]
    for key, value in TRIAL.items():
        command.extend(["--set", f"{key}={value}"])
    result = subprocess.run(command, cwd=ROOT, capture_output=True, text=True, timeout=30)
    assert result.returncode == 0, result.stderr
    payload = json.loads(result.stdout)["payload"]
    for key, value in {**TRIAL, "SEQUENCE_PARALLEL_ENABLED": "False",
                       "SAVE_INTERVAL": "1", "TT_CHECKPOINT_STOP_AFTER": "1",
                       "NUM_ROLLOUT": "50", "TT_GROUPS_PER_BATCH": "8", "TT_GROUP_SIZE": "64"}.items():
        assert payload["base_job_env"][key] == value
    assert "--sequence-parallel" not in payload["train_argv"]
    assert core._arg_values(payload["train_argv"], "--sglang-mem-fraction-static") == ["0.9"]
    assert core._arg_values(payload["train_argv"], "--sglang-server-concurrency") == ["64"]
    core._validate_payload_evidence(payload)
