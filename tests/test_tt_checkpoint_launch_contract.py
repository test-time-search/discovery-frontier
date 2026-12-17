"""Pure launch contracts only; real checkpoint save/load acceptance belongs on HPC."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import patch

import pytest

import tools.tt_launch.__main__ as launch_cli
import tools.tt_launch.core as launch_core
from tools.tt_launch.core import LaunchError


ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "configs/erdos_min_overlap/qwen3_8b/erdos.yaml"
METHOD = ROOT / "configs/methods/dft.yaml"


def _pure_compiler(root, values, derived, *, source_env):
    del source_env
    argv = [str((root / "train.py").resolve())]
    if values.get("TT_BRIDGE060_RUNTIME") == "1":
        argv.extend([
            "--train-env-vars", launch_core.BRIDGE060_TRAIN_ENV_JSON,
            "--seq-length", values["TT_CONTEXT_WINDOW"],
            "--sglang-enable-metrics", "--sglang-disable-prefill-cuda-graph",
        ])
    for flag, key in (
        ("--tt-parent-selector", "TT_PARENT_SELECTOR"),
        ("--tt-allocation-type", "TT_ALLOCATION_TYPE"),
        ("--num-rollout", "NUM_ROLLOUT"),
        ("--num-steps-per-rollout", "NUM_STEPS_PER_ROLLOUT"),
        ("--rollout-batch-size", "TT_GROUPS_PER_BATCH"),
        ("--n-samples-per-prompt", "TT_GROUP_SIZE"),
        ("--over-sampling-batch-size", "TT_OVER_SAMPLING_BATCH_SIZE"),
        ("--tt-dft-r-target", "TT_DFT_R_TARGET"),
        ("--tt-dft-frontier-prior-c", "TT_DFT_FRONTIER_PRIOR_C"),
        ("--save-interval", "SAVE_INTERVAL"),
        ("--tt-resume-checkpoint", "TT_RESUME_CHECKPOINT"),
        ("--tt-checkpoint-stop-after", "TT_CHECKPOINT_STOP_AFTER"),
        ("--sglang-router-policy", "TT_SGLANG_ROUTER_POLICY"),
        ("--sglang-server-concurrency", "TT_SGLANG_SERVER_CONCURRENCY"),
        ("--sglang-mem-fraction-static", "TT_SGLANG_MEM_FRACTION_STATIC"),
        ("--tensor-model-parallel-size", "TENSOR_MODEL_PARALLEL_SIZE"),
        ("--rollout-num-gpus-per-engine", "ROLLOUT_NUM_GPUS_PER_ENGINE"),
        ("--log-probs-chunk-size", "TT_LOG_PROBS_CHUNK_SIZE"),
        ("--max-tokens-per-gpu", "TT_TRAIN_MAX_TOKENS_PER_GPU"),
        ("--log-probs-max-tokens-per-gpu", "TT_LOG_PROBS_MAX_TOKENS_PER_GPU"),
        ("--recompute-granularity", "TT_RECOMPUTE_GRANULARITY"),
        ("--recompute-method", "TT_RECOMPUTE_METHOD"),
        ("--recompute-num-layers", "TT_RECOMPUTE_NUM_LAYERS"),
        ("--wandb-team", "WANDB_ENTITY"),
        ("--wandb-project", "WANDB_PROJECT"),
    ):
        if key in values:
            argv.extend([flag, values[key]])
    for flag, key, enabled in (
        ("--tt-execution-evidence-v2-enabled", "TT_EVIDENCE_ENABLED", "True"),
        ("--tt-checkpoint-enabled", "TT_CHECKPOINT_ENABLED", "1"),
        ("--debug-rollout-only", "IS_TRAINING", "False"),
    ):
        if values.get(key) == enabled:
            argv.append(flag)
    if values.get("SEQUENCE_PARALLEL_ENABLED") == "True":
        argv.append("--sequence-parallel")
    return [*argv, "--wandb-group", derived["WANDB_GROUP_NAME"]]


def _build(monkeypatch, *, interval=10, stop=None, evidence_enabled=True, training=True):
    monkeypatch.setattr(launch_core, "repository_revision", lambda _root: "a" * 40)
    render = launch_core.render_config_values
    with patch.object(launch_core, "render_config_values", side_effect=lambda *a, **kw: {
        **render(*a, **kw), "TT_EVIDENCE_ENABLED": str(evidence_enabled),
    }):
        return launch_core.build_launch_artifacts(
            config=CONFIG, method=METHOD, purpose="full", run_label="repA",
            launch_run_id="00000000-0000-4000-8000-000000000001",
            run_timestamp_utc="20260906T1200Z", source_env={"USER": "tester", "PATH": ""},
            compiler=_pure_compiler,
            overrides={"SAVE_INTERVAL": str(interval), "IS_TRAINING": str(training)}, checkpoint_stop_after=stop,
        )


@pytest.mark.parametrize("equals", [False, True])
def test_normalize_removes_only_invocation_controls_and_keeps_training_horizon(equals):
    training = ["train.py", "--num-rollout", "50", "--save-interval", "10", "--seed", "42"]
    controls = ["--tt-checkpoint-enabled"]
    for flag, value in (("--tt-resume-checkpoint", "/run/manifest.json"), ("--tt-checkpoint-stop-after", "20")):
        controls.extend([f"{flag}={value}"] if equals else [flag, value])
    original = [*training, *controls]
    assert launch_core._training_argv_without_checkpoint_controls(original) == training
    assert original == [*training, *controls]


@pytest.mark.parametrize("flag", ["--tt-resume-checkpoint", "--tt-checkpoint-stop-after"])
def test_normalize_rejects_a_missing_control_value(flag):
    with pytest.raises(LaunchError, match="missing value"):
        launch_core._training_argv_without_checkpoint_controls(["train.py", flag])


def test_cli_save_interval_and_stop_are_controls_not_horizon_overrides(monkeypatch):
    captured = {}

    def build(**kwargs):
        captured.update(kwargs)
        return {}, {}

    monkeypatch.setattr(launch_cli, "build_launch_artifacts", build)
    argv = ["dry-run", "--config", str(CONFIG), "--method", str(METHOD),
            "--purpose", "full", "--replicate", "repA", "--save-interval", "10",
            "--checkpoint-stop-after", "20"]
    assert launch_cli.main(argv) == 0
    assert captured["overrides"] == {"SAVE_INTERVAL": "10"}
    assert captured["checkpoint_stop_after"] == 20
    assert captured["purpose"] == "full"
    assert launch_cli.main([*argv, "--set", "SAVE_INTERVAL=5"]) == 2
    resume = launch_cli.build_parser().parse_args(
        ["resume", "--run-dir", "/run", "--checkpoint", "9", "--checkpoint-stop-after", "20"]
    )
    assert (resume.checkpoint, resume.checkpoint_stop_after) == (9, 20)
    assert resume.num_rollout is None
    extended = launch_cli.build_parser().parse_args(
        ["resume", "--run-dir", "/run", "--checkpoint", "49", "--num-rollout", "100"]
    )
    assert extended.num_rollout == 100


@pytest.mark.parametrize("enabled", [True, False])
@pytest.mark.parametrize("training", [True, False])
def test_checkpoint_enabled_env_and_flag_follow_evidence_setting(monkeypatch, enabled, training):
    _spec, payload = _build(monkeypatch, evidence_enabled=enabled, training=training)
    assert (payload["base_job_env"].get("TT_CHECKPOINT_ENABLED") == "1") is enabled
    assert ("--tt-checkpoint-enabled" in payload["train_argv"]) is enabled
    assert launch_core._arg_values(payload["train_argv"], "--save-interval") == ["10"]
    assert ("--debug-rollout-only" in payload["train_argv"]) is not training


@pytest.mark.parametrize("training", [True, False])
def test_stop_preserves_original_horizon_and_resume_control_matches_env(monkeypatch, training):
    spec, payload = _build(monkeypatch, stop=20, training=training)
    values = payload["base_job_env"]
    argv = payload["train_argv"]
    assert spec["invariants"]["num_rollout"] == payload["invariants"]["num_rollout"] == 50
    assert values["NUM_ROLLOUT"] == "50"
    assert launch_core._arg_values(argv, "--num-rollout") == ["50"]
    assert values["TT_CHECKPOINT_STOP_AFTER"] == "20"
    assert launch_core._arg_values(argv, "--tt-checkpoint-stop-after") == ["20"]
    resumed_values = {**values, "TT_RESUME_CHECKPOINT": "/run/manifest.json"}
    resumed_argv = [*argv, "--tt-resume-checkpoint", resumed_values["TT_RESUME_CHECKPOINT"]]
    launch_core._assert_canonical_argv(resumed_argv, values=resumed_values)
    with pytest.raises(LaunchError, match="checkpoint argv/environment mismatch"):
        launch_core._assert_canonical_argv([*argv, "--tt-resume-checkpoint", "/other/manifest.json"], values=resumed_values)
    with pytest.raises(LaunchError, match="SAVE_INTERVAL"):
        launch_core._assert_canonical_argv(argv, values={**values, "SAVE_INTERVAL": "5"})


@pytest.mark.parametrize(
    ("interval", "stop", "evidence_enabled", "message"),
    [(0, None, True, "SAVE_INTERVAL must be positive"),
     (-1, None, True, "SAVE_INTERVAL must be positive"),
     (10, 0, True, "below the original horizon"),
     (10, 50, True, "below the original horizon"),
     (10, 15, True, "SAVE_INTERVAL boundary"),
     (10, 20, False, "requires evidence-enabled saving")],
)
def test_invalid_checkpoint_controls_are_rejected_before_compilation(monkeypatch, interval, stop, evidence_enabled, message):
    with pytest.raises(LaunchError, match=message):
        _build(monkeypatch, interval=interval, stop=stop, evidence_enabled=evidence_enabled)


@pytest.mark.parametrize("flag", ["--tt-dft-candidate-pool-policy", "--tt-dft-candidate-pool-multiplier"])
def test_continuation_rejects_retired_pool_flags(monkeypatch, flag):
    _, payload = _build(monkeypatch)
    payload["train_argv"].extend([flag, "full_source" if flag.endswith("policy") else "2"])
    extended = launch_core._continuation_inputs(payload, 100, None)
    with pytest.raises(LaunchError, match="legacy selector flag"):
        launch_core._assert_canonical_argv(extended["train_argv"], values=extended["base_job_env"])
