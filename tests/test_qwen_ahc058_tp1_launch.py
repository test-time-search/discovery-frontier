"""Real shell compilation of the two AHC058 single-round diagnostic trials.

These CPU checks prove frozen launch contracts, not GPU memory acceptance.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess
import sys

import pytest

from scripts.config.yaml_to_shell_exports import load_config_mapping
from tools.tt_launch import core


ROOT = Path(__file__).resolve().parents[1]
QWEN3_TRIAL = {
    "TENSOR_MODEL_PARALLEL_SIZE": "1",
    "SEQUENCE_PARALLEL_ENABLED": "False",
    "ROLLOUT_NUM_GPUS_PER_ENGINE": "2",
    "TT_SGLANG_MEM_FRACTION_STATIC": "0.85",
    "TT_GENERATION_DIAGNOSTICS": "1",
}
QWEN38_TRIAL = {
    "TT_CONTEXT_WINDOW": "65536",
    "TT_PHASE1_MAX_TOKENS": "40000",
    "ROLLOUT_MAX_RESPONSE_LEN": "65536",
    "TT_REASONING_EFFORT": "medium",
    "TENSOR_MODEL_PARALLEL_SIZE": "2",
    "ROLLOUT_NUM_GPUS_PER_ENGINE": "2",
    "TT_SGLANG_MEM_FRACTION_STATIC": "0.85",
    "TT_GENERATION_DIAGNOSTICS": "1",
    "LORA_TARGET_MODULES": "linear_qkv linear_proj linear_fc1 linear_fc2 in_proj out_proj",
}


def build(monkeypatch, *, model="qwen3_8b", overrides=None, config=None, ambient=None):
    monkeypatch.setattr(core, "repository_revision", lambda root: "a" * 40)
    return core.build_launch_artifacts(
        config=config or ROOT / f"configs/ahc/{model}/ahc058.yaml",
        method=ROOT / "configs/methods/dft.yaml", purpose="full", run_label="repTP1",
        launch_run_id="00000000-0000-4000-8000-000000000001",
        run_timestamp_utc="20260907T1200Z",
        source_env={"USER": "tester", "PATH": os.environ["PATH"], **(ambient or {})},
        overrides={"SAVE_INTERVAL": "1", **(overrides or {})}, checkpoint_stop_after=1,
    )


@pytest.mark.parametrize("model,overrides,context,phase1", [
    ("qwen3_8b", QWEN3_TRIAL, "32768", "25000"),
    ("qwen38_27b", QWEN38_TRIAL, "65536", "40000"),
])
def test_actual_shell_compiles_full_horizon_single_round_trials(monkeypatch, model, overrides, context, phase1):
    spec, payload = build(monkeypatch, model=model, overrides=overrides)
    argv, env = payload["train_argv"], payload["base_job_env"]
    config_path = ROOT / f"configs/ahc/{model}/ahc058.yaml"
    concurrency = str(load_config_mapping(config_path)["TT_SGLANG_SERVER_CONCURRENCY"])
    assert spec["winning_sources"]["TT_SGLANG_SERVER_CONCURRENCY"] == (
        f"task_profile:{config_path.relative_to(ROOT)}"
    )
    for flag, value in {
        "--tensor-model-parallel-size": overrides["TENSOR_MODEL_PARALLEL_SIZE"],
        "--rollout-num-gpus-per-engine": "2",
        "--actor-num-gpus-per-node": "8", "--pipeline-model-parallel-size": "1",
        "--context-parallel-size": "1", "--tt-context-window": context,
        "--tt-phase1-max-tokens": phase1, "--rollout-max-response-len": context,
        "--num-rollout": "50", "--rollout-batch-size": "8", "--n-samples-per-prompt": "64",
        "--num-steps-per-rollout": "1", "--save-interval": "1", "--tt-checkpoint-stop-after": "1",
        "--sglang-mem-fraction-static": "0.85", "--sglang-server-concurrency": concurrency,
        "--recompute-granularity": "full", "--recompute-method": "uniform", "--recompute-num-layers": "1",
        "--log-probs-chunk-size": "2048", "--lora-dim": "32", "--lora-alpha": "16",
    }.items():
        assert core._arg_values(argv, flag) == [value], flag
    assert argv.count("--sequence-parallel") == (0 if model == "qwen3_8b" else 1)
    assert "--tt-checkpoint-enabled" in argv
    assert "--use-lora" in argv
    assert env["SEQUENCE_PARALLEL_ENABLED"] == ("False" if model == "qwen3_8b" else "True")
    if model == "qwen3_8b":
        assert spec["winning_sources"]["SEQUENCE_PARALLEL_ENABLED"] == "cli_override"
    diagnostics = str(Path(env["RUN_DIR"]) / "diagnostics/generation")
    assert env["TT_GENERATION_DIAGNOSTICS_DIR"] == diagnostics
    assert core._arg_values(argv, "--tt-generation-diagnostics-dir") == [diagnostics]
    for key, value in overrides.items():
        assert env[key] == value
        assert spec["winning_sources"][key] == "cli_override"
    if model == "qwen38_27b":
        assert core._arg_values(argv, "--tt-renderer-style") == ["qwen38_medium"]
        assert core._arg_values(argv, "--seq-length") == [context]
        assert core._arg_values(argv, "--sglang-context-length") == [context]
        start = argv.index("--lora-target-modules") + 1
        assert argv[start:start + 6] == QWEN38_TRIAL["LORA_TARGET_MODULES"].split()
    core._assert_canonical_argv(argv, values=env)
    core._validate_payload_evidence(payload)
    core._validate_model_binding(payload)


def test_qwen3_ahc058_profile_receives_budget_without_changing_default_tp():
    values = load_config_mapping(ROOT / "configs/ahc/qwen3_8b/ahc058.yaml")
    assert values["TT_CONTEXT_WINDOW"] == 32768
    assert values["TT_PHASE1_MAX_TOKENS"] == 25000
    assert values["ROLLOUT_MAX_RESPONSE_LEN"] == 32768
    assert values["TENSOR_MODEL_PARALLEL_SIZE"] == 1


@pytest.mark.parametrize("tp", ["1", "2", "4"])
def test_qwen3_accepts_explicit_training_tp_and_sequence_parallel(monkeypatch, tp):
    _, payload = build(monkeypatch, overrides={"TENSOR_MODEL_PARALLEL_SIZE": tp, "SEQUENCE_PARALLEL_ENABLED": "False" if tp == "1" else "True"})
    env, argv = payload["base_job_env"], payload["train_argv"]
    assert core._arg_values(argv, "--tensor-model-parallel-size") == [tp]
    assert env["SEQUENCE_PARALLEL_ENABLED"] == ("False" if tp == "1" else "True")
    assert argv.count("--sequence-parallel") == (0 if tp == "1" else 1)


@pytest.mark.parametrize("tp", ["0", "3", "6", "invalid"])
def test_qwen3_invalid_tp_is_rejected_before_shell_compilation(monkeypatch, tp):
    monkeypatch.setattr(core.subprocess, "run", lambda *a, **kw: pytest.fail("invalid TP reached shell compiler"))
    with pytest.raises(core.LaunchError, match="TENSOR_MODEL_PARALLEL_SIZE"):
        build(monkeypatch, overrides={"TENSOR_MODEL_PARALLEL_SIZE": tp, "SEQUENCE_PARALLEL_ENABLED": "False" if tp == "1" else "True"})


def test_qwen3_gpu_phased_profile_accepts_explicit_tp1_without_sequence_parallel(monkeypatch):
    _, payload = build(monkeypatch, overrides=QWEN3_TRIAL, config=ROOT / "configs/gpu_mode/qwen3_8b/trimul.yaml")
    assert payload["base_job_env"]["TENSOR_MODEL_PARALLEL_SIZE"] == "1"
    assert "--sequence-parallel" not in payload["train_argv"]


@pytest.mark.parametrize("drift", ["sequence_parallel_flag", "tp_value", "rollout_width", "sequence_parallel_env"])
def test_frozen_qwen3_tp1_argv_rejects_topology_drift(monkeypatch, drift):
    _, payload = build(monkeypatch, overrides=QWEN3_TRIAL)
    argv, env = list(payload["train_argv"]), dict(payload["base_job_env"])
    if drift == "sequence_parallel_flag":
        argv.append("--sequence-parallel")
        match = "--sequence-parallel"
    elif drift == "tp_value":
        argv[argv.index("--tensor-model-parallel-size") + 1] = "2"
        match = "--tensor-model-parallel-size"
    elif drift == "rollout_width":
        argv[argv.index("--rollout-num-gpus-per-engine") + 1] = "1"
        match = "--rollout-num-gpus-per-engine"
    else:
        env["SEQUENCE_PARALLEL_ENABLED"] = "True"
        match = "SEQUENCE_PARALLEL_ENABLED"
    with pytest.raises(core.LaunchError, match=match):
        core._assert_canonical_argv(argv, values=env)


@pytest.mark.parametrize("config,tp", [
    ("configs/ahc/qwen3_8b/ahc058.yaml", "1"),
    ("configs/ahc/qwen3_8b/ahc039.yaml", "1"),
    ("configs/erdos_min_overlap/qwen3_8b/erdos.yaml", "1"),
])
def test_other_qwen3_profiles_keep_default_topology_and_ignore_ambient_trial(monkeypatch, config, tp):
    clean = build(monkeypatch, config=ROOT / config)
    observed = build(monkeypatch, config=ROOT / config, ambient={**QWEN38_TRIAL, "SEQUENCE_PARALLEL_ENABLED": "False"})
    assert observed == clean
    _, payload = observed
    argv, env = payload["train_argv"], payload["base_job_env"]
    assert core._arg_values(argv, "--tensor-model-parallel-size") == [tp]
    assert env["SEQUENCE_PARALLEL_ENABLED"] == "False"
    assert "--sequence-parallel" not in argv
    if config.endswith("ahc039.yaml"):
        phase1 = "22000" if "/qwen3_8b/" in config else "26000"
        assert core._arg_values(argv, "--tt-phase1-max-tokens") == [phase1]
        assert core._arg_values(argv, "--rollout-max-response-len") == ["32768"]


@pytest.mark.parametrize("overrides", [{}, QWEN3_TRIAL])
def test_retired_gpt_oss_profile_is_not_launchable(monkeypatch, overrides):
    with pytest.raises(core.LaunchError, match="not registered|does not exist"):
        build(monkeypatch, model="gpt_oss_120b", overrides=overrides)


@pytest.mark.parametrize("model,overrides,context,phase1", [
    ("qwen3_8b", QWEN3_TRIAL, "32768", "25000"),
    ("qwen38_27b", QWEN38_TRIAL, "65536", "40000"),
])
def test_cli_dry_run_matches_single_round_contract(model, overrides, context, phase1):
    command = [
        sys.executable, "-m", "tools.tt_launch", "dry-run",
        "--config", f"configs/ahc/{model}/ahc058.yaml",
        "--method", "configs/methods/dft.yaml",
        "--purpose", "full", "--replicate", "repTP1",
        "--save-interval", "1", "--checkpoint-stop-after", "1",
    ]
    for key, value in overrides.items():
        command.extend(["--set", f"{key}={value}"])
    result = subprocess.run(command, cwd=ROOT, capture_output=True, text=True, timeout=30)
    assert result.returncode == 0, result.stderr
    payload = json.loads(result.stdout)["payload"]
    env, argv = payload["base_job_env"], payload["train_argv"]
    for key, value in {
        **overrides, "MODEL_ID": model, "TT_CONTEXT_WINDOW": context,
        "TT_PHASE1_MAX_TOKENS": phase1, "ROLLOUT_MAX_RESPONSE_LEN": context,
        "SEQUENCE_PARALLEL_ENABLED": "False" if model == "qwen3_8b" else "True",
        "NUM_ROLLOUT": "50", "SAVE_INTERVAL": "1",
        "TT_CHECKPOINT_STOP_AFTER": "1", "TT_GROUPS_PER_BATCH": "8", "TT_GROUP_SIZE": "64",
    }.items():
        assert env[key] == value, key
    assert argv.count("--sequence-parallel") == (0 if model == "qwen3_8b" else 1)
    assert core._arg_values(argv, "--sglang-mem-fraction-static") == ["0.85"]
    assert core._arg_values(argv, "--tt-generation-diagnostics-dir") == [
        str(Path(env["RUN_DIR"]) / "diagnostics/generation")
    ]
    assert core._arg_values(argv, "--log-probs-chunk-size") == ["2048"]
    core._validate_payload_evidence(payload)
