"""Compile an explicit fresh AC2 r0 trial without submitting GPU work."""

from __future__ import annotations

import json
from pathlib import Path
import subprocess
import sys

import pytest
import yaml

from tools.tt_launch import core


ROOT = Path(__file__).resolve().parents[1]
LORA_TARGETS = [
    "linear_qkv", "linear_proj", "linear_fc1", "linear_fc2", "in_proj", "out_proj",
]


@pytest.fixture(scope="module")
def compiled():
    # Exercise the historical TP2 rollout trial as explicit CLI overrides;
    # current formal topology defaults are covered separately.
    command = [
        sys.executable, "-m", "tools.tt_launch", "dry-run",
        "--config", "configs/ac_inequalities/qwen38_27b/ac2.yaml",
        "--method", "configs/methods/dft.yaml",
        "--purpose", "full", "--replicate", "repQ38AC2",
        "--set", "TT_CONTEXT_WINDOW=65536",
        "--set", "TT_PHASE1_MAX_TOKENS=40000",
        "--set", "ROLLOUT_MAX_RESPONSE_LEN=65536",
        "--set", "TT_REASONING_EFFORT=xhigh",
        "--set", "TT_SAMPLING_PROFILE=qwen38_thinking",
        "--set", "TENSOR_MODEL_PARALLEL_SIZE=2",
        "--set", "ROLLOUT_NUM_GPUS_PER_ENGINE=2",
        "--set", f"LORA_TARGET_MODULES={' '.join(LORA_TARGETS)}",
        "--set", "TT_SGLANG_MEM_FRACTION_STATIC=0.85",
        "--set", "TT_SGLANG_ROUTER_POLICY=round_robin",
        "--set", "TT_GENERATION_DIAGNOSTICS=1",
        "--set", "TT_TRAINING_ACCEPTANCE=1",
        "--save-interval", "1", "--checkpoint-stop-after", "1",
    ]
    result = subprocess.run(command, cwd=ROOT, capture_output=True, text=True, timeout=30)
    assert result.returncode == 0, result.stderr
    return json.loads(result.stdout)


def test_ac2_cli_freezes_every_requested_runtime_setting(compiled):
    payload = compiled["payload"]
    env, argv = payload["base_job_env"], payload["train_argv"]
    config_path = ROOT / "configs/ac_inequalities/qwen38_27b/ac2.yaml"
    concurrency = str(yaml.safe_load(config_path.read_text())["TT_SGLANG_SERVER_CONCURRENCY"])
    assert compiled["spec"]["winning_sources"]["TT_SGLANG_SERVER_CONCURRENCY"] == (
        f"task_profile:{config_path.relative_to(ROOT)}"
    )
    assert env["MODEL_ID"] == "qwen38_27b"
    assert env["TT_REASONING_EFFORT"] == "xhigh"
    assert env["TT_SAMPLING_PROFILE"] == "qwen38_thinking"
    assert env["LORA_TARGET_MODULES"] == " ".join(LORA_TARGETS)
    for flag, value in {
        "--tt-renderer-style": "qwen38_xhigh",
        "--seq-length": "65536", "--sglang-context-length": "65536",
        "--tt-context-window": "65536", "--rollout-max-response-len": "65536",
        "--tt-phase1-max-tokens": "40000", "--tt-context-buffer": "50",
        "--actor-num-nodes": "1", "--actor-num-gpus-per-node": "8",
        "--tensor-model-parallel-size": "2", "--pipeline-model-parallel-size": "1",
        "--context-parallel-size": "1", "--rollout-num-gpus-per-engine": "2",
        "--sglang-mem-fraction-static": "0.85", "--sglang-router-policy": "round_robin",
        "--sglang-server-concurrency": concurrency,
        "--rollout-batch-size": "8", "--n-samples-per-prompt": "64",
        "--over-sampling-batch-size": "8", "--rollout-temperature": "1.0",
        "--rollout-top-p": "0.95", "--rollout-top-k": "20",
        "--num-rollout": "50", "--num-steps-per-rollout": "1",
        "--save-interval": "1", "--tt-checkpoint-stop-after": "1",
        "--lora-dim": "32", "--lora-alpha": "16", "--lora-dropout": "0.0",
        "--recompute-granularity": "full", "--recompute-method": "uniform",
        "--recompute-num-layers": "1", "--log-probs-chunk-size": "2048",
        "--max-tokens-per-gpu": "2048", "--evolving-gym-max-concurrent-evals": "224",
        "--lr": "4e-5", "--weight-decay": "0.0", "--adam-beta1": "0.9",
        "--adam-beta2": "0.95", "--adam-eps": "1e-8", "--kl-coef": "0.1",
    }.items():
        assert core._arg_values(argv, flag) == [value], flag
    for flag in (
        "--use-lora", "--tt-enable-two-phase", "--tt-checkpoint-enabled",
        "--use-dynamic-batch-size", "--use-dynamic-global-batch-size", "--sequence-parallel",
        "--sglang-enable-metrics",
    ):
        assert argv.count(flag) == 1, flag
    for flag in ("--micro-batch-size", "--global-batch-size", "--tt-resume-checkpoint"):
        assert flag not in argv, flag
    assert argv.count("--lora-target-modules") == 1
    start = argv.index("--lora-target-modules") + 1
    stop = next((index for index in range(start, len(argv)) if argv[index].startswith("--")), len(argv))
    assert argv[start:stop] == LORA_TARGETS
    gpu_count, train_tp, engine_tp, server_concurrency = (
        int(core._arg_values(argv, flag)[0]) for flag in (
            "--actor-num-gpus-per-node", "--tensor-model-parallel-size",
            "--rollout-num-gpus-per-engine", "--sglang-server-concurrency",
        )
    )
    assert gpu_count // train_tp == 4
    assert gpu_count // engine_tp == 4
    assert server_concurrency * gpu_count // engine_tp == int(concurrency) * 4
    assert env["TT_GENERATION_DIAGNOSTICS"] == "1"
    assert env["TT_TRAINING_ACCEPTANCE"] == "1"
    assert "TT_BRIDGE060_RUNTIME" not in env
    actor_env = core._arg_values(argv, "--train-env-vars")
    assert len(actor_env) == 1
    assert json.loads(actor_env[0]) == {
        **json.loads(core.QWEN38_TRAIN_ENV_VARS_JSON), "TT_TRAINING_ACCEPTANCE": "1",
    }
    assert core._arg_values(argv, "--tt-generation-diagnostics-dir") == [
        str(Path(env["RUN_DIR"]) / "diagnostics/generation"),
    ]
    core._validate_model_binding(payload)
    core._validate_payload_evidence(payload)


def test_ac2_preserves_full_horizon_task_binding_and_evaluation_limits(compiled):
    spec, payload = compiled["spec"], compiled["payload"]
    env, argv = payload["base_job_env"], payload["train_argv"]
    assert spec["purpose"] == payload["purpose"] == "full"
    assert spec["invariants"]["num_rollout"] == payload["invariants"]["num_rollout"] == 50
    assert env["NUM_ROLLOUT"] == "50"
    assert env["EVAL_CPUS_PER_TASK"] == "2"
    assert env["TT_MAX_CONCURRENT_EVALS"] == "224"
    task_path = ROOT / "openevolve_adapted/examples/ac_inequalities/configs/ac2.yaml"
    assert Path(payload["task"]["config_path"]) == task_path
    assert core._arg_values(argv, "--evolving-gym-config-path") == [str(task_path)]
    task = yaml.safe_load(task_path.read_text())
    assert task["execution_backend"]["type"] == "slurm_bwrap"
    assert task["execution_backend"]["slurm_bwrap"]["memory_mb"] == 0
    assert task["execution_backend"]["slurm_bwrap"]["max_tree_rss_mb"] == 8192
    assert task["variables"]["score_transform"]["optimize_mode"] == "maximize"
    assert core._arg_values(argv, "--tt-optimize-mode") == ["maximize"]
