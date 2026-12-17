"""Exercise the real formal compiler, without an HPC/GPU allocation."""

from __future__ import annotations

import copy
import json
import os
from pathlib import Path
import subprocess
import sys

import pytest

from tools.tt_launch import core

ROOT = Path(__file__).resolve().parents[1]
OVERRIDES = {
    "TT_CONTEXT_WINDOW": "65536",
    "TT_PHASE1_MAX_TOKENS": "40000",
    "ROLLOUT_MAX_RESPONSE_LEN": "65536",
    "TT_REASONING_EFFORT": "medium",
    "TENSOR_MODEL_PARALLEL_SIZE": "2",
    "ROLLOUT_NUM_GPUS_PER_ENGINE": "2",
    "LORA_TARGET_MODULES": "linear_qkv linear_proj linear_fc1 linear_fc2 in_proj out_proj",
}


def build(monkeypatch, overrides=None, model="qwen38_27b"):
    monkeypatch.setattr(core, "repository_revision", lambda root: "a" * 40)
    return core.build_launch_artifacts(
        config=ROOT / f"configs/erdos_min_overlap/{model}/erdos.yaml",
        method=ROOT / "configs/methods/dft.yaml", purpose="full", run_label="repMGT2",
        launch_run_id="00000000-0000-4000-8000-000000000001",
        run_timestamp_utc="20260907T1200Z",
        source_env={"USER": "tester", "PATH": os.environ["PATH"]},
        overrides={"SAVE_INTERVAL": "1", **(overrides or {})}, checkpoint_stop_after=1,
    )


def assert_trial(payload):
    argv = payload["train_argv"]
    for flag, value in {
        "--seq-length": "65536", "--sglang-context-length": "65536",
        "--tt-context-window": "65536", "--rollout-max-response-len": "65536",
        "--tt-phase1-max-tokens": "40000", "--tt-renderer-style": "qwen38_medium",
        "--tensor-model-parallel-size": "2", "--actor-num-gpus-per-node": "8",
        "--rollout-num-gpus-per-engine": "2", "--rollout-batch-size": "8",
        "--n-samples-per-prompt": "64", "--num-rollout": "50",
        "--save-interval": "1", "--tt-checkpoint-stop-after": "1",
        "--lora-dim": "32", "--lora-alpha": "16",
    }.items():
        assert core._arg_values(argv, flag) == [value], flag
    assert "--use-lora" in argv
    index = argv.index("--lora-target-modules") + 1
    assert argv[index:index + 6] == OVERRIDES["LORA_TARGET_MODULES"].split()
    core._validate_model_binding(payload)
    core._assert_qwen38_model_argv(argv, values=payload["base_job_env"])


def test_formal_single_round_trial_and_explicit_provenance(monkeypatch):
    spec, payload = build(monkeypatch, OVERRIDES)
    assert_trial(payload)
    for key, value in OVERRIDES.items():
        assert payload["base_job_env"][key] == value
        assert spec["winning_sources"][key] == "cli_override"
        assert key in spec["ownership_registry"]["spec_owned"]
    # Profile content/hash remain truthful; the resolved renderer is an override.
    assert payload["model"]["renderer_style"] == "qwen38_xhigh"
    assert spec["winning_sources"]["MODEL_RENDERER_STYLE"] == "resolved_derivation:TT_REASONING_EFFORT"
    stale = copy.deepcopy(payload)
    stale["base_job_env"]["MODEL_RENDERER_STYLE"] = "qwen38_xhigh"
    with pytest.raises(core.LaunchError, match="MODEL_RENDERER_STYLE"):
        core._validate_model_binding(stale)


@pytest.mark.parametrize("flag,value", [
    ("--tensor-model-parallel-size", "4"), ("--tt-renderer-style", "qwen38_xhigh"),
    ("--lora-target-modules", "linear_fc1"),
])
def test_stale_compiler_options_rejected_before_gpu(monkeypatch, flag, value):
    _, payload = build(monkeypatch, OVERRIDES)
    argv = payload["train_argv"][:]
    argv[argv.index(flag) + 1] = value
    with pytest.raises(core.LaunchError, match=flag):
        core._assert_qwen38_model_argv(argv, values=payload["base_job_env"])


def test_default_tp2_experiment_keeps_reasoning_budget_and_lora(monkeypatch):
    _, payload = build(monkeypatch)
    argv = payload["train_argv"]
    assert core._arg_values(argv, "--tensor-model-parallel-size") == ["2"]
    assert core._arg_values(argv, "--tt-renderer-style") == ["qwen38_xhigh"]
    assert core._arg_values(argv, "--seq-length") == ["65536"]
    assert payload["base_job_env"]["LORA_TARGET_MODULES"] == " ".join(core.QWEN38_GDN_LORA_TARGETS)
    assert "TT_REASONING_EFFORT" not in payload["base_job_env"]
    core._validate_model_binding(payload)


@pytest.mark.parametrize("key,value", [
    ("TENSOR_MODEL_PARALLEL_SIZE", "0"), ("TENSOR_MODEL_PARALLEL_SIZE", "3"),
    ("TT_REASONING_EFFORT", "high"), ("TT_REASONING_EFFORT", ""),
    ("LORA_TARGET_MODULES", "in_proj out_proj"),
    ("LORA_TARGET_MODULES", "linear_qkv linear_proj linear_fc1 linear_fc2 in_proj"),
])
def test_invalid_trial_option_is_rejected(monkeypatch, key, value):
    with pytest.raises(core.LaunchError, match=key):
        build(monkeypatch, {**OVERRIDES, key: value})


@pytest.mark.parametrize("model,key", [
    (model, key)
    for model in ("qwen3_8b",)
    for key in sorted(core.QWEN38_TRAINING_OVERRIDE_KEYS)
    # Qwen3 shares training/rollout TP controls; reasoning/GDN stay Qwen3.8-only.
    if not (model == "qwen3_8b" and key in core.QWEN3_TRAINING_OVERRIDE_KEYS)
])
def test_new_options_do_not_expand_other_models(monkeypatch, key, model):
    values = {
        **OVERRIDES, "TT_SAMPLING_PROFILE": "qwen38_thinking", "TT_TRAINING_ACCEPTANCE": "1",
        "TT_SGLANG_MAMBA_FULL_MEMORY_RATIO": "0.3",
    }
    with pytest.raises(core.LaunchError, match="CLI override is not allowed"):
        build(monkeypatch, {key: values[key]}, model)


@pytest.mark.parametrize("tp", ["2", "4"])
@pytest.mark.parametrize("rollout_tp", ["2", "4"])
def test_phased_gpu_verifier_accepts_tp2_or_tp4_training_and_rollout(tp, rollout_tp):
    core._validate_qwen38_training_options({
        **OVERRIDES, "MODEL_ID": "qwen38_27b", "LORA_ENABLED": "True",
        "ACTOR_NUM_NODES": "1", "ACTOR_NUM_GPUS_PER_NODE": "8",
        "PIPELINE_MODEL_PARALLEL_SIZE": "1", "CONTEXT_PARALLEL_SIZE": "1",
        "SEQUENCE_PARALLEL_ENABLED": "True",
        "TENSOR_MODEL_PARALLEL_SIZE": tp, "TT_GPU_PHASED_VERIFIER": "True",
        "ROLLOUT_NUM_GPUS_PER_ENGINE": rollout_tp,
    })


@pytest.mark.parametrize("profile", ["mla_decode_nvidia", "trimul"])
@pytest.mark.parametrize("rollout_tp", ["2", "4"])
def test_formal_phased_launcher_compiles_tp2_training_with_tp2_or_tp4_rollout(
    monkeypatch, profile, rollout_tp,
):
    monkeypatch.setattr(core, "repository_revision", lambda root: "a" * 40)
    _, payload = core.build_launch_artifacts(
        config=ROOT / f"configs/gpu_mode/qwen38_27b/{profile}.yaml",
        method=ROOT / "configs/methods/dft.yaml", purpose="full", run_label="repTP4",
        launch_run_id="00000000-0000-4000-8000-000000000001",
        run_timestamp_utc="20260911T1200Z",
        source_env={"USER": "tester", "PATH": os.environ["PATH"]},
        overrides={"TENSOR_MODEL_PARALLEL_SIZE": "2", "ROLLOUT_NUM_GPUS_PER_ENGINE": rollout_tp},
    )
    env, argv = payload["base_job_env"], payload["train_argv"]
    assert env["TT_GPU_PHASED_VERIFIER"] == "True"
    assert payload["gpu_phased_verifier"]["pool_size"] == 8
    assert core._arg_values(argv, "--tensor-model-parallel-size") == ["2"]
    assert core._arg_values(argv, "--rollout-num-gpus-per-engine") == [rollout_tp]
    core._validate_model_binding(payload)
    core._assert_canonical_argv(argv, values=env)


def test_gdn_target_contract_matches_runtime():
    from slime.utils.qwen38_gdn_lora import GDN_LORA_TARGET_MODULES
    assert core.QWEN38_GDN_LORA_TARGETS == GDN_LORA_TARGET_MODULES


def test_medium_gdn_tp2_cli_compiles_explicit_trial():
    argv = [
        sys.executable, "-m", "tools.tt_launch", "dry-run",
        "--config", "configs/erdos_min_overlap/qwen38_27b/erdos.yaml",
        "--method", "configs/methods/dft.yaml",
        "--purpose", "full", "--replicate", "repMGT2",
        "--set", "TT_SGLANG_SERVER_CONCURRENCY=64",
        "--save-interval", "1", "--checkpoint-stop-after", "1",
    ]
    for key, value in OVERRIDES.items():
        argv.extend(["--set", f"{key}={value}"])
    result = subprocess.run(argv, cwd=ROOT, capture_output=True, text=True, timeout=30)
    assert result.returncode == 0, result.stderr
    assert_trial(json.loads(result.stdout)["payload"])
