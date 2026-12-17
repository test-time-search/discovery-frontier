from __future__ import annotations

import copy
import json
import os
import shlex
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

import pytest

import tools.tt_launch.core as launch_core
from scripts.config.yaml_to_shell_exports import load_config_mapping, load_unique_yaml
from tools.tt_launch.core import LaunchError, build_launch_artifacts, compile_train_argv
from tools.tt_launch.experiment_profiles import (
    EXPERIMENT_PROFILE_SPECS,
    OFFICIAL_MODEL_IDS,
    REGISTERED_EXPERIMENT_PROFILES,
    configured_full_num_rollout,
    registered_config_relative_paths,
)


ROOT = Path(__file__).resolve().parents[1]
TRAIN_SCRIPT = ROOT / "scripts" / "tt_train.sh"
METHOD = ROOT / "configs/methods/dft.yaml"
PUCT_METHOD = ROOT / "configs/methods/puct_hard_lineage.yaml"
FIXED_ID = "00000000-0000-4000-8000-000000000001"
FIXED_TIMESTAMP = "20260816T1200Z"
REGISTERED_PATHS = registered_config_relative_paths()


@pytest.fixture(autouse=True)
def _fast_repository_revision(monkeypatch):
    monkeypatch.setattr(
        launch_core,
        "repository_revision",
        lambda _root: "a" * 40,
    )


def _fake_compiler(root, values, derived, *, source_env):
    del source_env
    argv = [
        str((root / "train.py").resolve()),
        *(token for key, flag in (
            ("TT_TRAIN_MAX_TOKENS_PER_GPU", "--max-tokens-per-gpu"),
            ("TT_LOG_PROBS_MAX_TOKENS_PER_GPU", "--log-probs-max-tokens-per-gpu"),
            ("TT_RECOMPUTE_GRANULARITY", "--recompute-granularity"),
            ("TT_RECOMPUTE_METHOD", "--recompute-method"),
            ("TT_RECOMPUTE_NUM_LAYERS", "--recompute-num-layers"),
        ) if key in values for token in (flag, values[key])),
        *(
            ["--log-probs-chunk-size", values["TT_LOG_PROBS_CHUNK_SIZE"]]
            if "TT_LOG_PROBS_CHUNK_SIZE" in values else []
        ),
        "--tt-parent-selector",
        values["TT_PARENT_SELECTOR"],
        "--num-rollout",
        values["NUM_ROLLOUT"],
        "--num-steps-per-rollout",
        values["NUM_STEPS_PER_ROLLOUT"],
        "--rollout-batch-size",
        values["TT_GROUPS_PER_BATCH"],
        "--n-samples-per-prompt",
        values["TT_GROUP_SIZE"],
        "--over-sampling-batch-size",
        values["TT_OVER_SAMPLING_BATCH_SIZE"],
        "--wandb-team",
        values["WANDB_ENTITY"],
        "--wandb-project",
        values["WANDB_PROJECT"],
        "--wandb-group",
        derived["RUN_NAME"],
        "--save-interval",
        values.get("SAVE_INTERVAL", "5"),
    ]
    if "TT_SGLANG_ROUTER_POLICY" in values:
        argv.extend(["--sglang-router-policy", values["TT_SGLANG_ROUTER_POLICY"]])
    for key, flag in (
        ("TT_SGLANG_SERVER_CONCURRENCY", "--sglang-server-concurrency"),
        ("TT_SGLANG_MEM_FRACTION_STATIC", "--sglang-mem-fraction-static"),
        ("TT_SGLANG_MAMBA_FULL_MEMORY_RATIO", "--sglang-mamba-full-memory-ratio"),
    ):
        if key in values:
            argv.extend([flag, values[key]])
    if values.get("TT_BRIDGE060_RUNTIME") == "1":
        argv.extend([
            "--train-env-vars", launch_core.BRIDGE060_TRAIN_ENV_JSON,
            "--seq-length", values["TT_CONTEXT_WINDOW"],
            "--sglang-enable-metrics", "--sglang-disable-prefill-cuda-graph",
        ])
    if values.get("TT_SAMPLING_PROFILE") == "qwen38_thinking":
        argv.extend(["--rollout-temperature", "1.0", "--rollout-top-p", "0.95", "--rollout-top-k", "20"])
    if values.get("LORA_ENABLED", "").lower() == "true":
        argv.append("--use-lora")
        if values.get("LORA_TARGET_MODULES"):
            argv.extend(["--lora-target-modules", *values["LORA_TARGET_MODULES"].split()])
    if values.get("TT_CHECKPOINT_ENABLED") == "1":
        argv.append("--tt-checkpoint-enabled")
    for env_key, flag in (
        ("TT_RESUME_CHECKPOINT", "--tt-resume-checkpoint"),
        ("TT_CHECKPOINT_STOP_AFTER", "--tt-checkpoint-stop-after"),
    ):
        if values.get(env_key):
            argv.extend([flag, values[env_key]])
    if values["TT_PARENT_SELECTOR"].startswith("puct_"):
        argv.extend(["--tt-puct-c", values["TT_PUCT_C"]])
    else:
        argv.extend(
            [
                "--tt-allocation-type",
                values["TT_ALLOCATION_TYPE"],
                "--tt-dft-r-target",
                values["TT_DFT_R_TARGET"],
                "--tt-dft-frontier-prior-c",
                values["TT_DFT_FRONTIER_PRIOR_C"],
            ]
        )
    if values["TT_EVIDENCE_ENABLED"] == "True":
        argv.append("--tt-execution-evidence-v2-enabled")
    if values["MODEL_ID"] == "qwen3_8b":
        for key, flag, default in (
            ("TENSOR_MODEL_PARALLEL_SIZE", "--tensor-model-parallel-size", "2"),
            ("PIPELINE_MODEL_PARALLEL_SIZE", "--pipeline-model-parallel-size", "1"),
            ("CONTEXT_PARALLEL_SIZE", "--context-parallel-size", "1"),
            ("ROLLOUT_NUM_GPUS_PER_ENGINE", "--rollout-num-gpus-per-engine", "1"),
        ):
            argv.extend([flag, values.get(key, default)])
        if values.get("SEQUENCE_PARALLEL_ENABLED", "True") == "True":
            argv.append("--sequence-parallel")
    if values.get("TT_GPU_PHASED_VERIFIER") == "True":
        argv.extend(
            [
                "--actor-num-nodes",
                values.get("ACTOR_NUM_NODES", "1"),
                "--actor-num-gpus-per-node",
                values["ACTOR_NUM_GPUS_PER_NODE"],
                "--num-gpus-per-node",
                values["NUM_GPUS_PER_NODE"],
                "--rollout-num-gpus",
                values["ROLLOUT_NUM_GPUS"],
                "--colocate",
                "--disable-rollout-global-dataset",
                "--rm-type",
                "evolving-gym",
                "--data-source-path",
                "slime.rollout.data_source.RolloutDataSourceWithBuffer",
                "--tt-gpu-phased-verifier",
            ]
        )
    if values["MODEL_ID"] == "qwen38_27b":
        argv.extend(
            ["--train-env-vars", launch_core.QWEN38_TRAIN_ENV_VARS_JSON]
        )
        for flag, value in (
            ("--actor-num-nodes", "1"),
            ("--actor-num-gpus-per-node", "8"),
            ("--rollout-num-gpus-per-engine", values["ROLLOUT_NUM_GPUS_PER_ENGINE"]),
            ("--tensor-model-parallel-size", values["TENSOR_MODEL_PARALLEL_SIZE"]),
            ("--pipeline-model-parallel-size", "1"),
            ("--context-parallel-size", "1"),
            ("--expert-model-parallel-size", "1"),
            ("--expert-tensor-parallel-size", "1"),
            ("--seq-length", values["TT_CONTEXT_WINDOW"]),
            ("--sglang-context-length", values["TT_CONTEXT_WINDOW"]),
            ("--tt-context-window", values["TT_CONTEXT_WINDOW"]),
            ("--rollout-max-response-len", values["ROLLOUT_MAX_RESPONSE_LEN"]),
            ("--tt-phase1-max-tokens", values["TT_PHASE1_MAX_TOKENS"]),
            ("--mtp-num-layers", "0"),
            ("--log-probs-chunk-size", "2048"),
            (
                "--custom-model-provider-path",
                launch_core.QWEN38_27B_PROVIDER_PATH,
            ),
        ):
            if flag not in argv:
                argv.extend([flag, value])
        for flag in ("--bf16", "--sequence-parallel"):
            if flag not in argv:
                argv.append(flag)
    return argv


def _build(
    relative: str,
    *,
    purpose: str,
    compiler=_fake_compiler,
    method=METHOD,
    gpu_phased_verifier="auto",
    evidence_enabled=True,
    save_path: Path | None = None,
    overrides=None,
):
    qwen_gpu = relative.startswith(
        ("configs/gpu_mode/qwen3_8b/", "configs/gpu_mode/qwen38_27b/")
    )
    phased_enabled = qwen_gpu and gpu_phased_verifier in {"auto", "on"}
    overrides = {**(
        {"TT_GPU_VERIFIER_ALLOW_SHARED_CUDA": "1"}
        if relative.startswith("configs/gpu_mode/") and not phased_enabled
        else {}
    ), **(overrides or {})}
    if save_path is not None:
        overrides["SAVE_PATH"] = str(save_path)
    render = launch_core.render_config_values
    with patch.object(launch_core, "render_config_values", side_effect=lambda *a, **kw: {
        **render(*a, **kw), "TT_EVIDENCE_ENABLED": str(evidence_enabled),
    }):
        return build_launch_artifacts(
            config=ROOT / relative, method=method, purpose=purpose, run_label="repA",
            launch_run_id=FIXED_ID, run_timestamp_utc=FIXED_TIMESTAMP, overrides=overrides,
            source_env={"USER": "tester", "PATH": os.environ.get("PATH", "")},
            compiler=compiler, gpu_phased_verifier=gpu_phased_verifier,
        )


def _configured_full_rollouts(relative: str) -> int:
    values = launch_core.render_config_values(
        ROOT / relative,
        expansion_env={"USER": "tester", "DISCOVERY_DATA_ROOT": "/data/test"},
        allowed_variables=frozenset({"USER", "DISCOVERY_DATA_ROOT"}),
    )
    return configured_full_num_rollout(values)


@pytest.mark.parametrize(
    ("evidence_enabled", "stop_after", "resume_checkpoint"),
    (
        (False, None, None),
        (True, None, None),
        (True, "10", None),
        (True, None, "/run/resume/checkpoints/rollout_0000000/manifest.json"),
        (True, "10", "/run/resume/checkpoints/rollout_0000000/manifest.json"),
    ),
)
def test_fake_compiler_checkpoint_controls_match_real_shell_compiler(
    evidence_enabled: bool,
    stop_after: str | None,
    resume_checkpoint: str | None,
):
    _spec, payload = _build(
        "configs/erdos_min_overlap/qwen3_8b/erdos.yaml",
        purpose="full",
        evidence_enabled=evidence_enabled,
        compiler=compile_train_argv,
    )
    values = dict(payload["base_job_env"], SAVE_INTERVAL="1")
    for key, value in (
        ("TT_CHECKPOINT_STOP_AFTER", stop_after),
        ("TT_RESUME_CHECKPOINT", resume_checkpoint),
    ):
        if value is not None:
            values[key] = value
    source_env = {"USER": "tester", "PATH": os.environ.get("PATH", "")}
    real = compile_train_argv(ROOT, values, values, source_env=source_env)
    fake = _fake_compiler(ROOT, values, values, source_env=source_env)
    launch_core._assert_canonical_argv(fake, values=values)

    enabled = int(evidence_enabled)
    assert fake.count("--tt-checkpoint-enabled") == real.count("--tt-checkpoint-enabled") == enabled
    for flag, expected in (
        ("--tt-allocation-type", [values["TT_ALLOCATION_TYPE"]]),
        ("--tt-dft-r-target", [values["TT_DFT_R_TARGET"]]),
        ("--tt-dft-frontier-prior-c", [values["TT_DFT_FRONTIER_PRIOR_C"]]),
        ("--tt-dft-candidate-pool-multiplier", []),
        ("--tt-dft-candidate-pool-policy", []),
        ("--save-interval", ["1"]),
        ("--tt-checkpoint-stop-after", [stop_after] if stop_after else []),
        ("--tt-resume-checkpoint", [resume_checkpoint] if resume_checkpoint else []),
    ):
        assert launch_core._arg_values(fake, flag) == launch_core._arg_values(real, flag) == expected


def _write_artifacts(tmp_path: Path, spec: dict, payload: dict) -> Path:
    spec = copy.deepcopy(spec)
    payload = copy.deepcopy(payload)
    spec_path = tmp_path / "spec.json"
    payload_path = tmp_path / "execution_payload.json"
    readback_path = tmp_path / "launch_readback.json"
    spec["paths"].update(
        {
            "spec_path": str(spec_path),
            "payload_path": str(payload_path),
            "readback_path": str(readback_path),
        }
    )
    spec["spec_hash"] = launch_core.hash_object(spec, "spec_hash")
    payload["spec_path"] = str(spec_path)
    payload["spec_hash"] = spec["spec_hash"]
    payload["paths"] = copy.deepcopy(spec["paths"])
    payload["payload_hash"] = launch_core.hash_object(payload, "payload_hash")
    spec_path.write_text(json.dumps(spec), encoding="utf-8")
    payload_path.write_text(json.dumps(payload), encoding="utf-8")
    return payload_path


def test_registry_is_exactly_the_official_twenty_full_profiles():
    assert OFFICIAL_MODEL_IDS == ("qwen3_8b", "qwen38_27b")
    published_profiles = {
        path.relative_to(ROOT).as_posix()
        for model_id in OFFICIAL_MODEL_IDS
        for path in (ROOT / "configs").glob(f"*/{model_id}/*.yaml")
        if not path.stem.endswith("_smoke")
    }
    assert set(REGISTERED_PATHS) == published_profiles
    assert len(EXPERIMENT_PROFILE_SPECS) == 10
    assert len(REGISTERED_PATHS) == 20


@pytest.mark.parametrize("relative", REGISTERED_PATHS)
def test_published_profile_objective_and_training_settings(relative):
    spec, model = REGISTERED_EXPERIMENT_PROFILES[relative]
    config = load_config_mapping(ROOT / relative)
    args = shlex.split(config["EXTRA_SLIME_ARGS"])
    assert config["MODEL_ID"] == model
    assert launch_core._arg_values(args, "--tt-optimize-mode") == [spec.optimize_mode]
    assert launch_core._arg_values(args, "--tt-target-metric") == [spec.target_metric]
    assert spec.final_metric_key == {
        "minimize": "env/all/raw_score/min", "maximize": "env/all/raw_score/max",
    }[spec.optimize_mode]

    assert config["REWARD_PROCESS_TYPE"] == "task_reward"
    assert not config.get("TT_PARENT_SELECTOR")
    assert config["ACTOR_NUM_GPUS_PER_NODE"] == 8
    assert config["TT_MAX_CONCURRENT_EVALS"] > 0
    assert config["EVAL_CPUS_PER_TASK"] == (2 if spec.family in {"ac_inequalities", "ahc", "gpu_mode"} else 1)
    assert float(config["TRAIN_LR"]) == (2e-5 if spec.profile == "ahc058" else 4e-5)
    assert float(config["KL_COEF"]) == (0.01 if spec.family == "ahc" else 0.1)
    assert float(config["TRAIN_WEIGHT_DECAY"]) == 0.0
    assert float(config["TRAIN_ADAM_BETA1"]) == 0.9
    assert float(config["TRAIN_ADAM_BETA2"]) == 0.95
    assert float(config["TRAIN_ADAM_EPS"]) == 1e-8
    assert float(config["ROLLOUT_TEMPERATURE"]) == 1.0
    extra_flags = {
        token.split("=", 1)[0]
        for key in ("EXTRA_SLIME_ARGS", "ROLLOUT_SLIME_ARGS")
        for token in shlex.split(config.get(key) or "")
    }
    assert extra_flags.isdisjoint({
        "--use-kl-loss", "--kl-loss-coef", "--rollout-temperature",
        "--tt-lineage-blocking", "--no-tt-lineage-blocking",
    })


@pytest.mark.parametrize("spec", EXPERIMENT_PROFILE_SPECS, ids=lambda spec: spec.profile)
def test_published_task_evaluator_and_database_settings(spec):
    task = load_unique_yaml((ROOT / spec.task_config_relative_path).read_text(encoding="utf-8"))
    database = task["database"]
    assert database["disable_population_pruning"] is True
    assert database["quality_filter_enabled"] is False
    assert database["population_size"] == 50_000
    assert database["archive_size"] == 1_000
    assert task["llm"]["temperature"] == 0.7
    assert task["prompt"]["builder_ref"]

    long_evaluation = spec.family in {"ac_inequalities", "erdos_min_overlap"}
    assert (task["variables"]["MAX_RUNTIME"], task["evaluator"]["timeout"]) == (
        (1000, 1205) if long_evaluation else (530, 580)
    )
    initial_states = {
        "circle_packing": "empty", "gpu_mode": "upstream_gpu",
        "ahc": "upstream_ahc", "erdos_min_overlap": "upstream_erdos",
    }
    if spec.family in initial_states:
        assert task["variables"]["tt_discover_initial_state"] == initial_states[spec.family]


@pytest.mark.parametrize("relative", REGISTERED_PATHS)
@pytest.mark.parametrize("purpose", ("smoke", "full"))
def test_every_registered_profile_resolves_with_its_task_and_model_identity(
    relative: str,
    purpose: str,
):
    spec, payload = _build(relative, purpose=purpose)
    registered_spec, model_id = REGISTERED_EXPERIMENT_PROFILES[relative]
    expected_rollouts = (
        1
        if purpose == "smoke"
        else _configured_full_rollouts(relative)
    )

    assert spec["config_path"] == str((ROOT / relative).resolve())
    assert payload["base_job_env"]["EXPERIMENT_CONFIG"] == spec["config_path"]
    assert payload["invariants"]["num_rollout"] == expected_rollouts
    assert payload["base_job_env"]["NUM_ROLLOUT"] == str(expected_rollouts)
    expected_rollout_source = (
        "purpose_profile:configs/purposes/smoke.yaml"
        if purpose == "smoke"
        else f"task_profile:{relative}"
    )
    assert spec["winning_sources"]["NUM_ROLLOUT"] == expected_rollout_source
    assert payload["task"] == spec["task"]
    assert payload["task"]["task"] == registered_spec.task
    assert payload["task"]["experiment_short_name"] == registered_spec.experiment_short_name
    assert payload["task"]["config_relative_path"] == registered_spec.task_config_relative_path
    assert payload["model"]["model_id"] == model_id
    expected_sampling = (
        {
            "parent_count": 1,
            "samples_per_parent": 64,
            "over_sampling_batch_size": 1,
        }
        if relative.startswith(
            ("configs/gpu_mode/qwen3_8b/", "configs/gpu_mode/qwen38_27b/")
        )
        and purpose == "smoke"
        else {
            "parent_count": 8,
            "samples_per_parent": 64,
            "over_sampling_batch_size": 8,
        }
    )
    assert payload["sampling"] == expected_sampling
    assert registered_spec.experiment_short_name in payload["run_identity"]["run_name"]


def test_registered_full_horizon_is_read_directly_from_each_full_yaml():
    for relative in REGISTERED_PATHS:
        assert _configured_full_rollouts(relative) == 50


def test_qwen38_profiles_differ_only_in_model_topology_budgets_lora_sampling_and_cpu_pools():
    common_allowed_differences = {
        "MODEL_ID",
        "ROLLOUT_NUM_GPUS_PER_ENGINE",
        "TT_SGLANG_MAMBA_FULL_MEMORY_RATIO",
        "TT_SAMPLING_PROFILE",
        "TT_CONTEXT_WINDOW",
        "TT_PHASE1_MAX_TOKENS",
        "ROLLOUT_MAX_RESPONSE_LEN",
        "LORA_TARGET_MODULES",
        "TENSOR_MODEL_PARALLEL_SIZE",
        "SEQUENCE_PARALLEL_ENABLED",
        "TT_TRAIN_MAX_TOKENS_PER_GPU",
        "TT_LOG_PROBS_MAX_TOKENS_PER_GPU",
    }
    qwen38_paths = sorted((ROOT / "configs").glob("*/qwen38_27b/*.yaml"))
    assert len(qwen38_paths) == 10
    for qwen38_path in qwen38_paths:
        qwen3_path = qwen38_path.parents[1] / "qwen3_8b" / qwen38_path.name
        qwen3 = load_config_mapping(qwen3_path)
        qwen38 = load_config_mapping(qwen38_path)
        differing = {
            key
            for key in qwen3.keys() | qwen38.keys()
            if qwen3.get(key) != qwen38.get(key)
        }
        allowed_differences = set(common_allowed_differences)
        if qwen38_path.stem in {"ac1", "ac2", "erdos", "n26", "n32"}:
            allowed_differences.update({
                "TT_CPU_POOL_CONFIG_PATH", "TT_MAX_CONCURRENT_EVALS",
            })
        assert differing == allowed_differences, qwen38_path
        assert qwen38["ATTENTION_BACKEND"] == qwen3["ATTENTION_BACKEND"] == "auto"
        assert qwen38["SAVE_INTERVAL"] == qwen3["SAVE_INTERVAL"] == 5
        assert qwen38["MODEL_ID"] == "qwen38_27b"
        assert qwen38["ROLLOUT_NUM_GPUS_PER_ENGINE"] == 4
        assert qwen38["TENSOR_MODEL_PARALLEL_SIZE"] == 2
        assert qwen38["TT_SAMPLING_PROFILE"] == "qwen38_thinking"
        assert "TT_SAMPLING_PROFILE" not in qwen3


@pytest.mark.parametrize("relative", [path for path in REGISTERED_PATHS if "/qwen38_27b/" in path])
@pytest.mark.parametrize("purpose", ("full", "smoke"))
def test_all_qwen38_profiles_resolve_full_context_two_phase_budget(relative, purpose):
    _spec, payload = _build(relative, purpose=purpose, compiler=compile_train_argv)
    env = payload["base_job_env"]
    argv = payload["train_argv"]
    # A response ceiling equal to context lets the remaining context govern
    # phase 2, after deducting the prompt, phase 1, prefill and safety buffer.
    for key, flag, expected in (
        ("TT_CONTEXT_WINDOW", "--tt-context-window", "65536"),
        ("TT_CONTEXT_BUFFER", "--tt-context-buffer", "50"),
        ("TT_PHASE1_MAX_TOKENS", "--tt-phase1-max-tokens", "40000"),
        ("ROLLOUT_MAX_RESPONSE_LEN", "--rollout-max-response-len", "65536"),
    ):
        assert env[key] == expected
        assert argv.count(flag) == 1
        assert argv[argv.index(flag) + 1] == expected
    assert "--tt-enable-two-phase" in argv
    assert launch_core._arg_values(argv, "--seq-length") == ["65536"]
    assert launch_core._arg_values(argv, "--sglang-context-length") == ["65536"]


@pytest.mark.parametrize("relative", REGISTERED_PATHS)
@pytest.mark.parametrize("purpose", ("full", "smoke"))
def test_edited_yaml_budgets_reach_training_and_serving(monkeypatch, relative, purpose):
    configured = {
        "TT_CONTEXT_WINDOW": "49152",
        "TT_CONTEXT_BUFFER": "96",
        "TT_PHASE1_MAX_TOKENS": "30000",
        "ROLLOUT_MAX_RESPONSE_LEN": "42000",
    }
    original_render = launch_core.render_config_values

    def edited_yaml(path, **kwargs):
        values = original_render(path, **kwargs)
        return {**values, **configured} if path == ROOT / relative else values

    monkeypatch.setattr(launch_core, "render_config_values", edited_yaml)
    spec, payload = _build(relative, purpose=purpose, compiler=compile_train_argv)
    for key, value in configured.items():
        assert payload["base_job_env"][key] == value
        assert spec["winning_sources"][key] == f"task_profile:{relative}"
    for flag, key in (
        ("--seq-length", "TT_CONTEXT_WINDOW"),
        ("--sglang-context-length", "TT_CONTEXT_WINDOW"),
        ("--tt-context-window", "TT_CONTEXT_WINDOW"),
        ("--tt-context-buffer", "TT_CONTEXT_BUFFER"),
        ("--tt-phase1-max-tokens", "TT_PHASE1_MAX_TOKENS"),
        ("--rollout-max-response-len", "ROLLOUT_MAX_RESPONSE_LEN"),
    ):
        assert launch_core._arg_values(payload["train_argv"], flag) == [configured[key]]


@pytest.mark.parametrize("model", OFFICIAL_MODEL_IDS)
@pytest.mark.parametrize("changed,match", (
    ({"TT_CONTEXT_WINDOW": "bad"}, "integers"),
    ({"TT_CONTEXT_WINDOW": "0"}, "positive"),
    ({"TT_PHASE1_MAX_TOKENS": "-1"}, "positive"),
    ({"ROLLOUT_MAX_RESPONSE_LEN": "0"}, "positive"),
    ({"TT_CONTEXT_BUFFER": "-1"}, "nonnegative"),
    ({"TT_PHASE1_MAX_TOKENS": "49100"}, "leave room"),
    ({"ROLLOUT_MAX_RESPONSE_LEN": "20000"}, ">= TT_PHASE1_MAX_TOKENS"),
))
def test_configured_budgets_keep_validity_checks(model, changed, match):
    values = {
        "MODEL_ID": model,
        "TT_CONTEXT_WINDOW": "49152",
        "TT_CONTEXT_BUFFER": "96",
        "TT_PHASE1_MAX_TOKENS": "30000",
        "ROLLOUT_MAX_RESPONSE_LEN": "42000",
        **changed,
    }
    with pytest.raises(LaunchError, match=match):
        launch_core._validate_qwen_budget(values)


def test_qwen3_mla_full_uses_upstream_token_caps():
    _spec, payload = _build(
        "configs/gpu_mode/qwen3_8b/mla_decode_nvidia.yaml",
        purpose="full",
        compiler=compile_train_argv,
    )
    env = payload["base_job_env"]
    assert env["TT_CONTEXT_WINDOW"] == "32768"
    assert env["TT_CONTEXT_BUFFER"] == "50"
    assert env["TT_PHASE1_MAX_TOKENS"] == "26000"
    assert env["ROLLOUT_MAX_RESPONSE_LEN"] == "32768"
    assert env["NUM_ROLLOUT"] == "50"
    assert env["SAVE_INTERVAL"] == "5"
    assert payload["invariants"]["num_rollout"] == 50
    assert payload["train_argv"][payload["train_argv"].index("--num-rollout") + 1] == "50"

    for flag, expected in (
        ("--tt-context-window", "32768"),
        ("--tt-context-buffer", "50"),
        ("--tt-phase1-max-tokens", "26000"),
        ("--rollout-max-response-len", "32768"),
    ):
        assert payload["train_argv"].count(flag) == 1
        assert payload["train_argv"][payload["train_argv"].index(flag) + 1] == expected


def test_qwen3_ahc058_profiles_restore_upstream_two_phase_budget():
    for relative in (
        "configs/ahc/qwen3_8b/ahc058.yaml",
    ):
        values = load_config_mapping(ROOT / relative)
        assert values["TT_CONTEXT_WINDOW"] == 32768
        assert values["TT_CONTEXT_BUFFER"] == 50
        assert values["TT_PHASE1_MAX_TOKENS"] == 25000
        assert values["ROLLOUT_MAX_RESPONSE_LEN"] == 32768

    _spec, payload = _build(
        "configs/ahc/qwen3_8b/ahc058.yaml",
        purpose="full",
        compiler=compile_train_argv,
    )
    env = payload["base_job_env"]
    for key, expected in (
        ("TT_CONTEXT_WINDOW", "32768"),
        ("TT_CONTEXT_BUFFER", "50"),
        ("TT_PHASE1_MAX_TOKENS", "25000"),
        ("ROLLOUT_MAX_RESPONSE_LEN", "32768"),
        ("TENSOR_MODEL_PARALLEL_SIZE", "1"),
    ):
        assert env[key] == expected

    for flag, expected in (
        ("--tt-context-window", "32768"),
        ("--tt-context-buffer", "50"),
        ("--tt-phase1-max-tokens", "25000"),
        ("--rollout-max-response-len", "32768"),
        ("--tensor-model-parallel-size", "1"),
    ):
        assert payload["train_argv"].count(flag) == 1
        assert payload["train_argv"][payload["train_argv"].index(flag) + 1] == expected


def test_qwen3_ahc039_full_uses_tp1_long_context_and_50_rollouts():
    _spec, payload = _build(
        "configs/ahc/qwen3_8b/ahc039.yaml",
        purpose="full",
        compiler=compile_train_argv,
    )
    env = payload["base_job_env"]
    for key, expected in (
        ("TT_CONTEXT_WINDOW", "32768"),
        ("TT_CONTEXT_BUFFER", "50"),
        ("TT_PHASE1_MAX_TOKENS", "22000"),
        ("ROLLOUT_MAX_RESPONSE_LEN", "32768"),
        ("TENSOR_MODEL_PARALLEL_SIZE", "1"),
        ("NUM_ROLLOUT", "50"),
        ("SAVE_INTERVAL", "5"),
    ):
        assert env[key] == expected

    for flag, expected in (
        ("--tt-context-window", "32768"),
        ("--tt-context-buffer", "50"),
        ("--tt-phase1-max-tokens", "22000"),
        ("--rollout-max-response-len", "32768"),
        ("--tensor-model-parallel-size", "1"),
        ("--num-rollout", "50"),
        ("--save-interval", "5"),
    ):
        assert payload["train_argv"].count(flag) == 1
        assert payload["train_argv"][payload["train_argv"].index(flag) + 1] == expected


@pytest.mark.parametrize("relative", REGISTERED_PATHS)
def test_full_real_argv_uses_50_steps_and_expected_checkpoint_interval(relative: str):
    expected_rollouts = 50
    expected_interval = "5"
    spec, payload = _build(relative, purpose="full", compiler=compile_train_argv)
    expected = str(expected_rollouts)
    assert spec["invariants"]["num_rollout"] == expected_rollouts
    assert payload["invariants"]["num_rollout"] == expected_rollouts
    assert payload["base_job_env"]["NUM_ROLLOUT"] == expected
    assert payload["base_job_env"]["SAVE_INTERVAL"] == expected_interval
    assert payload["train_argv"].count("--num-rollout") == 1
    index = payload["train_argv"].index("--num-rollout")
    assert payload["train_argv"][index + 1] == expected
    assert payload["train_argv"].count("--save-interval") == 1
    index = payload["train_argv"].index("--save-interval")
    assert payload["train_argv"][index + 1] == expected_interval
    assert payload["base_job_env"]["NUM_STEPS_PER_ROLLOUT"] == "1"


def test_ac_full_frozen_purpose_binding_rejects_spec_payload_horizon_mismatch():
    relative = "configs/ac_inequalities/qwen3_8b/ac1.yaml"
    spec, payload = _build(relative, purpose="full")
    tampered_payload = {
        **payload,
        "invariants": {**payload["invariants"], "num_rollout": 30},
        "base_job_env": {**payload["base_job_env"], "NUM_ROLLOUT": "30"},
    }
    with pytest.raises(LaunchError, match="rollout invariant"):
        launch_core._validate_purpose_binding(spec, tampered_payload)


def test_ac_coverage_method_uses_the_same_registered_full_horizon():
    _spec, payload = _build(
        "configs/ac_inequalities/qwen3_8b/ac1.yaml",
        purpose="full",
        compiler=compile_train_argv,
        method=ROOT / "configs/methods/lc_dft_sigmoid_increasing.yaml",
    )
    assert payload["invariants"]["num_rollout"] == 50
    assert payload["base_job_env"]["NUM_ROLLOUT"] == "50"
    assert payload["base_job_env"]["SAVE_INTERVAL"] == "5"
    assert payload["train_argv"][payload["train_argv"].index("--num-rollout") + 1] == "50"


@pytest.mark.parametrize("relative", REGISTERED_PATHS)
def test_every_registered_profile_compiles_real_smoke_argv(relative: str):
    spec, payload = _build(relative, purpose="smoke", compiler=compile_train_argv)
    model_id = payload["model"]["model_id"]
    expected_topology = {
        "qwen3_8b": ("2", "1", "qwen3", "scripts/models/qwen3-8B.sh"),
        "qwen38_27b": (
            "4",
            "2",
            "qwen38_xhigh",
            "scripts/models/qwen38-27B.sh",
        ),
    }[model_id]
    rollout_gpus, tensor_parallel, renderer, model_script = expected_topology
    assert payload["base_job_env"]["ROLLOUT_NUM_GPUS_PER_ENGINE"] == rollout_gpus
    assert payload["base_job_env"]["TENSOR_MODEL_PARALLEL_SIZE"] == tensor_parallel
    assert payload["model"]["renderer_style"] == renderer
    assert payload["model"]["model_script_path"] == model_script
    assert payload["base_job_env"]["MODEL_SCRIPT_PATH"] == str(
        (ROOT / model_script).resolve()
    )
    assert payload["train_argv"].count("--num-rollout") == 1
    assert payload["train_argv"][payload["train_argv"].index("--num-rollout") + 1] == "1"
    assert payload["train_argv"].count("--tt-renderer-style") == 1
    assert payload["train_argv"][
        payload["train_argv"].index("--tt-renderer-style") + 1
    ] == renderer
    expected_prefill_disable_count = 1
    assert (
        payload["train_argv"].count("--sglang-disable-prefill-cuda-graph")
        == expected_prefill_disable_count
    )
    assert payload["train_argv"].count("--sglang-disable-cuda-graph") == 0
    assert payload["train_argv"].count("--no-gradient-accumulation-fusion") == 0
    for flag, expected in (
        ("--rollout-num-gpus-per-engine", rollout_gpus),
        ("--tensor-model-parallel-size", tensor_parallel),
    ):
        assert payload["train_argv"].count(flag) == 1
        assert payload["train_argv"][payload["train_argv"].index(flag) + 1] == expected

    if model_id == "qwen38_27b":
        assert payload["train_argv"].count("--bf16") == 1
        assert payload["train_argv"].count("--sequence-parallel") == 1
        assert "--fp16" not in payload["train_argv"]
        for flag, expected in (
            ("--seq-length", "65536"),
            ("--mtp-num-layers", "0"),
            ("--log-probs-chunk-size", "2048"),
            ("--custom-model-provider-path", launch_core.QWEN38_27B_PROVIDER_PATH),
        ):
            assert payload["train_argv"].count(flag) == 1
            assert payload["train_argv"][payload["train_argv"].index(flag) + 1] == expected
        assert payload["train_argv"].count("--train-env-vars") == 1
        assert payload["train_argv"][
            payload["train_argv"].index("--train-env-vars") + 1
        ] == launch_core.QWEN38_TRAIN_ENV_VARS_JSON
        actor_env = json.loads(payload["train_argv"][
            payload["train_argv"].index("--train-env-vars") + 1
        ])
        assert actor_env["CUDA_DEVICE_MAX_CONNECTIONS"] == "1"
        assert actor_env["GOMAXPROCS"] == "2"
        assert payload["train_argv"].count("--use-wandb") == 1
        assert payload["base_job_env"]["TT_EVIDENCE_ENABLED"] == "True"
        assert payload["train_argv"].count("--tt-execution-evidence-v2-enabled") == 1
    else:
        assert payload["base_job_env"]["TT_BRIDGE060_RUNTIME"] == "1"
        assert launch_core._arg_values(payload["train_argv"], "--train-env-vars") == [
            launch_core.BRIDGE060_TRAIN_ENV_JSON,
        ]

    expected_phased = relative.startswith(
        ("configs/gpu_mode/qwen3_8b/", "configs/gpu_mode/qwen38_27b/")
    )
    assert ("--tt-gpu-phased-verifier" in payload["train_argv"]) is expected_phased
    assert payload["base_job_env"]["SLIME_PG_CPU_PER_BUNDLE"] == (
        "3.0" if expected_phased else "1.0"
    )
    if expected_phased:
        assert spec["schema_version"] == "tt_launch_spec_v4"
        assert payload["schema_version"] == "execution_payload_v4"
        assert payload["gpu_phased_verifier"]["enabled"] is True
    else:
        assert spec["schema_version"] == "tt_launch_spec_v3"
        assert payload["schema_version"] == "execution_payload_v3"
        assert "gpu_phased_verifier" not in spec
        assert "gpu_phased_verifier" not in payload
        assert "TT_GPU_PHASED_VERIFIER" not in payload["base_job_env"]


@pytest.mark.parametrize(
    ("relative", "expected_prefill_disable_count"),
    (
        ("configs/erdos_min_overlap/qwen38_27b/erdos.yaml", 1),
        ("configs/erdos_min_overlap/qwen3_8b/erdos.yaml", 1),
    ),
)
def test_qwen_bridge_full_argv_disables_only_prefill_cuda_graph(
    relative: str,
    expected_prefill_disable_count: int,
):
    _spec, payload = _build(relative, purpose="full", compiler=compile_train_argv)
    argv = payload["train_argv"]

    assert (
        argv.count("--sglang-disable-prefill-cuda-graph")
        == expected_prefill_disable_count
    )
    assert argv.count("--sglang-disable-cuda-graph") == 0


def test_qwen38_runtime_relocates_caches_and_disables_prestart_before_ray_start():
    source = TRAIN_SCRIPT.read_text(encoding="utf-8")
    compile_marker = r"printf '\0TT_LAUNCH_ARGV_V1\0'"
    cache_root_export = (
        'export SGLANG_CACHE_DIR="${SCRATCH_BASE}/.cache/sglang/'
        '${SLIME_ENV_NAME}/jobs/${SLURM_JOB_ID}"'
    )
    cache_export = (
        'export SGLANG_JIT_CACHE_DIR="${SCRATCH_BASE}/.cache/sglang/'
        '${SLIME_ENV_NAME}/jit"'
    )
    runtime_qwen38_if = (
        'if [ "${MODEL_ID:-}" = "qwen38_27b" ] || '
        '[ "${TT_BRIDGE060_RUNTIME:-0}" = "1" ]; then'
    )
    runtime_prestart_if = (
        'if [ "${MODEL_ID:-}" = "qwen3_8b" ] || '
        '[ "${MODEL_ID:-}" = "qwen38_27b" ]; then'
    )
    ray_prestart_export = "export RAY_prestart_worker_first_driver=0"
    ray_start = "ray start --head"

    compile_marker_index = source.index(compile_marker)
    compile_exit_index = source.index("  exit 0\nfi", compile_marker_index)
    qwen38_if_index = source.index(runtime_qwen38_if, compile_exit_index)
    qwen38_else_index = source.index("\nelse\n", qwen38_if_index)
    cache_root_index = source.index(cache_root_export)
    cache_index = source.index(cache_export)
    prestart_if_index = source.index(runtime_prestart_if)
    ray_prestart_index = source.index(ray_prestart_export)
    prestart_end_index = source.index("\nfi", prestart_if_index)
    mkdir_index = source.index(
        'mkdir -p "${SGLANG_CACHE_DIR}" "${SGLANG_JIT_CACHE_DIR}"'
    )
    ray_start_index = source.index(ray_start, qwen38_else_index)

    assert source.count(cache_root_export) == 1
    assert source.count(cache_export) == 1
    assert source.count(runtime_prestart_if) == 1
    assert source.count(ray_prestart_export) == 1
    assert compile_exit_index < qwen38_if_index
    assert qwen38_if_index < cache_root_index < qwen38_else_index
    assert cache_root_index < cache_index < qwen38_else_index
    assert cache_index < mkdir_index < qwen38_else_index
    assert qwen38_else_index < prestart_if_index < ray_prestart_index
    assert ray_prestart_index < prestart_end_index < ray_start_index


@pytest.mark.parametrize(
    ("method", "expected_samples"),
    ((METHOD, 64), (PUCT_METHOD, 8)),
)
def test_gpu_smoke_uses_method_specific_sampling_and_frozen_phased_contract(
    method: Path,
    expected_samples: int,
):
    spec, payload = _build(
        "configs/gpu_mode/qwen3_8b/trimul.yaml",
        purpose="smoke",
        method=method,
        compiler=compile_train_argv,
    )
    expected_sampling = {
        "parent_count": 1,
        "samples_per_parent": expected_samples,
        "over_sampling_batch_size": 1,
    }
    assert payload["sampling"] == expected_sampling
    assert spec["schema_version"] == "tt_launch_spec_v4"
    assert payload["schema_version"] == "execution_payload_v4"
    assert payload["base_job_env"]["TT_GROUPS_PER_BATCH"] == "1"
    assert payload["base_job_env"]["TT_GROUP_SIZE"] == str(expected_samples)
    assert payload["base_job_env"]["TT_OVER_SAMPLING_BATCH_SIZE"] == "1"
    assert payload["train_argv"][
        payload["train_argv"].index("--rollout-batch-size") + 1
    ] == "1"
    assert payload["train_argv"][
        payload["train_argv"].index("--n-samples-per-prompt") + 1
    ] == str(expected_samples)
    phased = payload["gpu_phased_verifier"]
    assert phased == {
        "schema_version": "gpu_phased_verifier_v2",
        "enabled": True,
        "source": "auto:registered_qwen_gpu_smoke",
        "pool_size": 4,
        "resources": {
            "node_count": 1,
            "gpus_per_node": 4,
            "gpu_type": "H200",
            "cpus_per_task": 104,
            "colocate": True,
            "offload_train": True,
            "offload_rollout": True,
            "actor_gpu_fraction": 0.4,
            "actor_cpus": 2.0,
            "pg_cpu_per_bundle": 3.0,
        },
        "timeouts_seconds": {
            "local_worker": 540,
            "attempt_watchdog": 610,
            "generation_request": 3600,
            "generation_sample": 7200,
            "generation_abort": 30,
            "rollout_release": 180,
            "engine_resume": 900,
            "manager_resume": 915,
            "driver_resume": 930,
            "engine_weight_sync": 900,
            "driver_weight_sync": 3600,
            "engine_prepare": 30,
            "engine_activate": 900,
            "manager_activate": 945,
            "driver_prepare": 120,
            "driver_activate": 990,
            "driver_initial_offload": 195,
            "engine_cleanup": 30,
            "driver_cancellation_barrier": 7200,
            "driver_dispose": 75,
            "driver_tracking_close": 75,
        },
        "sampling": expected_sampling,
        "canary_payload_sha256": (
            "97ad29cd8db86e5ab08ae299f9654b4e5314b981e0212c46ff7fa95759397c51"
        ),
    }
    validated_method = launch_core._validate_method_binding(payload)
    assert validated_method == payload["method"]
    assert (validated_method["runtime"]["selector_family"] == "canonical_puct") is (
        method.samefile(PUCT_METHOD)
    )
    for key in (
        "ACTOR_NUM_GPUS_PER_NODE",
        "NUM_GPUS_PER_NODE",
        "ROLLOUT_NUM_GPUS",
    ):
        assert payload["base_job_env"][key] == "4"
    for flag in (
        "--actor-num-gpus-per-node",
        "--num-gpus-per-node",
        "--rollout-num-gpus",
    ):
        assert payload["train_argv"][payload["train_argv"].index(flag) + 1] == "4"
    assert payload["base_job_env"]["SLIME_SCRIPT_EXTERNAL_RAY"] == "0"
    assert spec["winning_sources"]["SLIME_SCRIPT_EXTERNAL_RAY"] == (
        "resolved_derivation:gpu_phased_topology"
    )
    compile_env = launch_core._compiler_environment(
        payload["base_job_env"],
        {},
        {"SLIME_SCRIPT_EXTERNAL_RAY": "ambient-must-not-win"},
    )
    assert compile_env["SLIME_SCRIPT_EXTERNAL_RAY"] == "1"


@pytest.mark.parametrize("purpose", ["full", "smoke"])
@pytest.mark.parametrize("relative", [p for p in REGISTERED_PATHS if "/qwen3_8b/" in p])
def test_qwen3_profiles_compile_rollout_tp2(relative, purpose):
    _spec, payload = _build(relative, purpose=purpose, compiler=compile_train_argv)
    env = payload["base_job_env"]
    assert env["ROLLOUT_NUM_GPUS_PER_ENGINE"] == "2"
    assert launch_core._arg_values(payload["train_argv"], "--rollout-num-gpus-per-engine") == ["2"]
    launch_core._validate_payload_evidence(payload)
    if purpose == "full":
        assert int(env["ACTOR_NUM_GPUS_PER_NODE"]) // 2 * int(env["TT_SGLANG_SERVER_CONCURRENCY"]) == 512
        assert env["TT_SGLANG_MEM_FRACTION_STATIC"] == "0.85"


def test_qwen3_full_and_smoke_yaml_rollout_tp2():
    paths = sorted((ROOT / "configs").glob("*/qwen3_8b/*.yaml"))
    assert len(paths) == 10
    for path in paths:
        assert load_config_mapping(path)["ROLLOUT_NUM_GPUS_PER_ENGINE"] == 2, path


@pytest.mark.parametrize("purpose", ["full", "smoke"])
@pytest.mark.parametrize("relative", [p for p in REGISTERED_PATHS if "/qwen3_8b/" in p])
def test_qwen3_recommended_training_settings_reach_real_argv(relative, purpose):
    _spec, payload = _build(relative, purpose=purpose, compiler=compile_train_argv)
    env, argv = payload["base_job_env"], payload["train_argv"]
    lp_budget = "65536" if relative.startswith("configs/ahc/") else "32768"
    for key, flag, expected in (
        ("TENSOR_MODEL_PARALLEL_SIZE", "--tensor-model-parallel-size", "1"),
        ("TT_TRAIN_MAX_TOKENS_PER_GPU", "--max-tokens-per-gpu", "40960"),
        ("TT_LOG_PROBS_MAX_TOKENS_PER_GPU", "--log-probs-max-tokens-per-gpu", lp_budget),
        ("TT_RECOMPUTE_GRANULARITY", "--recompute-granularity", "full"),
        ("TT_RECOMPUTE_METHOD", "--recompute-method", "uniform"),
        ("TT_RECOMPUTE_NUM_LAYERS", "--recompute-num-layers", "1"),
        ("ATTENTION_BACKEND", "--attention-backend", "auto"),
        ("CONTEXT_PARALLEL_SIZE", "--context-parallel-size", "1"),
    ):
        assert env[key] == expected
        assert launch_core._arg_values(argv, flag) == [expected]
    assert env["SEQUENCE_PARALLEL_ENABLED"] == "False"
    assert "--sequence-parallel" not in argv
    launch_core._validate_payload_evidence(payload)


@pytest.mark.parametrize("purpose", ["full", "smoke"])
@pytest.mark.parametrize("relative", [p for p in REGISTERED_PATHS if "/qwen38_27b/" in p])
def test_qwen38_validated_attention_backend_reaches_real_argv(relative, purpose):
    config = load_config_mapping(ROOT / relative)
    assert config["ATTENTION_BACKEND"] == "auto"
    spec, payload = _build(relative, purpose=purpose, compiler=compile_train_argv)
    env = payload["base_job_env"]
    assert env["ATTENTION_BACKEND"] == "auto"
    assert spec["winning_sources"]["ATTENTION_BACKEND"].startswith("task_profile:")
    assert launch_core._arg_values(payload["train_argv"], "--attention-backend") == ["auto"]
    launch_core._validate_payload_evidence(payload)


def test_qwen3_full_and_smoke_yaml_recommended_training_defaults():
    paths = sorted((ROOT / "configs").glob("*/qwen3_8b/*.yaml"))
    assert len(paths) == 10
    for path in paths:
        config = load_config_mapping(path)
        assert config["TENSOR_MODEL_PARALLEL_SIZE"] == 1, path
        assert config["TT_TRAIN_MAX_TOKENS_PER_GPU"] == 40960, path
        assert config["TT_LOG_PROBS_MAX_TOKENS_PER_GPU"] == (
            65536 if config["TASK"] == "ahc" else 32768
        ), path
        assert config["ATTENTION_BACKEND"] == "auto", path
        assert config["TT_RECOMPUTE_GRANULARITY"] == "full", path
        assert config["TT_RECOMPUTE_METHOD"] == "uniform", path
        assert config["TT_RECOMPUTE_NUM_LAYERS"] == 1, path
        if path.name.endswith("_smoke.yaml"):
            assert "--n-samples-per-prompt 8" in config["ROLLOUT_SLIME_ARGS"], path


@pytest.mark.parametrize("tp", ["1", "2", "4", "8"])
def test_qwen3_gpu_training_tp_uses_resource_compatibility_not_default_whitelist(tp):
    _spec, payload = _build(
        "configs/gpu_mode/qwen3_8b/trimul.yaml", purpose="full",
        overrides={"TENSOR_MODEL_PARALLEL_SIZE": tp}, compiler=compile_train_argv,
    )
    assert payload["base_job_env"]["TENSOR_MODEL_PARALLEL_SIZE"] == tp
    launch_core._validate_payload_evidence(payload)


@pytest.mark.parametrize("tp", ["0", "3", "16"])
def test_qwen3_gpu_training_tp_rejects_invalid_resource_shapes(tp):
    with pytest.raises(LaunchError, match="positive integer|must be divisible"):
        _build(
            "configs/gpu_mode/qwen3_8b/trimul.yaml", purpose="full",
            overrides={"TENSOR_MODEL_PARALLEL_SIZE": tp}, compiler=compile_train_argv,
        )
    _spec, payload = _build("configs/gpu_mode/qwen3_8b/trimul.yaml", purpose="full")
    payload["base_job_env"]["TENSOR_MODEL_PARALLEL_SIZE"] = tp
    with pytest.raises(LaunchError, match="positive integer|must be divisible"):
        launch_core._validate_payload_evidence(payload)


@pytest.mark.parametrize("gpu_count,width", [(4, "2"), (8, "2"), (4, "4"), (8, "8")])
def test_qwen3_phased_rollout_width_follows_gpu_resources(gpu_count, width):
    launch_core._validate_gpu_phased_rollout_width(
        {"MODEL_ID": "qwen3_8b", "ROLLOUT_NUM_GPUS_PER_ENGINE": width},
        gpu_count=gpu_count,
    )


@pytest.mark.parametrize("width", ["", "0", "-2", "1.5", "3", "16"])
def test_qwen3_phased_rejects_invalid_engine_width(width):
    with pytest.raises(LaunchError, match="ROLLOUT_NUM_GPUS_PER_ENGINE"):
        launch_core._validate_gpu_phased_rollout_width(
            {"MODEL_ID": "qwen3_8b", "ROLLOUT_NUM_GPUS_PER_ENGINE": width},
            gpu_count=8,
        )


def test_gpu_full_uses_eight_gpu_phased_path():
    _automatic_spec, automatic = _build(
        "configs/gpu_mode/qwen3_8b/trimul.yaml",
        purpose="full",
        compiler=compile_train_argv,
    )
    _disabled_spec, disabled = _build(
        "configs/gpu_mode/qwen3_8b/trimul.yaml",
        purpose="full",
        compiler=compile_train_argv,
        gpu_phased_verifier="off",
    )
    assert automatic["sampling"] == {
        "parent_count": 8,
        "samples_per_parent": 64,
        "over_sampling_batch_size": 8,
    }
    assert automatic["invariants"]["num_rollout"] == 50
    phased = automatic["gpu_phased_verifier"]
    assert phased["pool_size"] == 8
    assert phased["resources"]["gpus_per_node"] == 8
    assert phased["resources"]["cpus_per_task"] == 224
    for key in (
        "ACTOR_NUM_GPUS_PER_NODE",
        "NUM_GPUS_PER_NODE",
        "ROLLOUT_NUM_GPUS",
    ):
        assert automatic["base_job_env"][key] == "8"
    for flag in (
        "--actor-num-gpus-per-node",
        "--num-gpus-per-node",
        "--rollout-num-gpus",
    ):
        assert automatic["train_argv"][automatic["train_argv"].index(flag) + 1] == "8"
    assert automatic["base_job_env"]["SLIME_SCRIPT_EXTERNAL_RAY"] == "0"
    assert "--tt-gpu-phased-verifier" in automatic["train_argv"]
    assert "gpu_phased_verifier" not in disabled
    assert "TT_GPU_PHASED_VERIFIER" not in disabled["base_job_env"]
    assert "--tt-gpu-phased-verifier" not in disabled["train_argv"]


def test_gpu_phased_on_rejects_non_gpu_profile():
    with pytest.raises(LaunchError, match="only valid for registered gpu_mode"):
        _build(
            "configs/ac_inequalities/qwen3_8b/ac1.yaml",
            purpose="smoke",
            gpu_phased_verifier="on",
        )


def test_gpu_phased_has_no_legacy_writer():
    _, payload = _build("configs/gpu_mode/qwen3_8b/trimul.yaml", purpose="smoke")
    assert "TT_BATCH_AUDIT_ENABLED" not in payload["base_job_env"]
    assert "--tt-batch-audit-enabled" not in payload["train_argv"]


def test_gpu_phased_on_rejects_incompatible_runtime_hook():
    def compiler(root, values, derived, *, source_env):
        return _fake_compiler(root, values, derived, source_env=source_env) + [
            "--group-rm"
        ]

    with pytest.raises(LaunchError, match="--group-rm must appear 0"):
        _build(
            "configs/gpu_mode/qwen3_8b/trimul.yaml",
            purpose="smoke",
            compiler=compiler,
        )


def test_gpu_phased_on_rejects_eval_interval():
    def compiler(root, values, derived, *, source_env):
        return _fake_compiler(root, values, derived, source_env=source_env) + [
            "--eval-interval",
            "1",
        ]

    with pytest.raises(LaunchError, match="--eval-interval must appear 0"):
        _build(
            "configs/gpu_mode/qwen3_8b/trimul.yaml",
            purpose="smoke",
            compiler=compiler,
        )


def test_gpu_phased_on_rejects_check_weight_update_equal():
    def compiler(root, values, derived, *, source_env):
        return _fake_compiler(root, values, derived, source_env=source_env) + [
            "--check-weight-update-equal"
        ]

    with pytest.raises(
        LaunchError,
        match="--check-weight-update-equal must appear 0",
    ):
        _build(
            "configs/gpu_mode/qwen3_8b/trimul.yaml",
            purpose="smoke",
            compiler=compiler,
        )


def test_gpu_phased_on_rejects_rollout_global_dataset():
    def compiler(root, values, derived, *, source_env):
        return _fake_compiler(root, values, derived, source_env=source_env) + [
            "--rollout-global-dataset"
        ]

    with pytest.raises(
        LaunchError,
        match="--rollout-global-dataset must appear 0",
    ):
        _build(
            "configs/gpu_mode/qwen3_8b/trimul.yaml",
            purpose="smoke",
            compiler=compiler,
        )


@pytest.mark.parametrize("mode", ("missing", "duplicate"))
def test_gpu_phased_requires_exactly_one_disable_rollout_global_dataset(mode: str):
    def compiler(root, values, derived, *, source_env):
        argv = _fake_compiler(root, values, derived, source_env=source_env)
        if mode == "missing":
            argv.remove("--disable-rollout-global-dataset")
        else:
            argv.append("--disable-rollout-global-dataset")
        return argv

    with pytest.raises(
        LaunchError,
        match="--disable-rollout-global-dataset must appear 1",
    ):
        _build(
            "configs/gpu_mode/qwen3_8b/trimul.yaml",
            purpose="smoke",
            compiler=compiler,
        )


@pytest.mark.parametrize(
    "field",
    ("sampling", "canary", "external_ray"),
)
def test_gpu_payload_binding_recomputes_contract_fields(field: str):
    _spec, payload = _build(
        "configs/gpu_mode/qwen3_8b/trimul.yaml",
        purpose="smoke",
        method=PUCT_METHOD,
    )
    tampered = copy.deepcopy(payload)
    if field == "sampling":
        tampered["sampling"]["samples_per_parent"] = 64
        expected = "sampling does not match base_job_env"
    elif field == "canary":
        tampered["gpu_phased_verifier"]["canary_payload_sha256"] = "0" * 64
        expected = "canary payload SHA"
    elif field == "external_ray":
        tampered["base_job_env"]["SLIME_SCRIPT_EXTERNAL_RAY"] = "1"
        expected = "topology mismatch for SLIME_SCRIPT_EXTERNAL_RAY"
    with pytest.raises(LaunchError, match=expected):
        launch_core._validate_method_binding(tampered)


@pytest.mark.parametrize(
    ("purpose", "mode", "tampered_source"),
    (
        ("smoke", "on", "auto:registered_gpu_non_qwen_or_full_default_off"),
    ),
)
def test_gpu_payload_binding_rejects_source_mode_purpose_drift(
    purpose: str,
    mode: str,
    tampered_source: str,
):
    _spec, payload = _build(
        "configs/gpu_mode/qwen3_8b/trimul.yaml",
        purpose=purpose,
        gpu_phased_verifier=mode,
    )
    tampered = copy.deepcopy(payload)
    tampered["gpu_phased_verifier"]["source"] = tampered_source

    with pytest.raises(LaunchError, match="source is invalid"):
        launch_core._validate_method_binding(tampered)


def test_retired_gpt_oss_profile_is_rejected():
    with pytest.raises(LaunchError, match="not registered|does not exist"):
        _build(
            "configs/gpu_mode/gpt_oss_120b/trimul.yaml",
            purpose="smoke",
            gpu_phased_verifier="on",
        )


@pytest.mark.parametrize(
    "raw",
    ("4", "gpu:H200:4", "H200:4", "4(S:0-3)"),
)
def test_gpu_phased_slurm_gpu_count_parses_the_allocation_not_h200(raw: str):
    assert launch_core._parse_slurm_gpu_count(raw) == 4


@pytest.mark.parametrize(
    "raw",
    ("4", "H200:4", "gpu:H200:4", "gpu:H200:8"),
)
def test_gpu_phased_slurm_requested_gpu_count_accepts_site_formats(raw: str):
    assert (
        launch_core._parse_slurm_gpu_count(
            raw,
            env_key="SLURM_GPUS_PER_NODE",
        )
        == (8 if raw.endswith("8") else 4)
    )


@pytest.mark.parametrize(
    ("changed", "expected"),
    (
        ({"SLURM_JOB_NUM_NODES": "2", "SLURM_NNODES": "2"}, "1 Slurm node"),
        ({"SLURM_GPUS_ON_NODE": "gpu:H200:8"}, "requires 4 GPUs"),
        ({"SLURM_GPUS_PER_NODE": "8"}, "count disagrees"),
        ({"CUDA_VISIBLE_DEVICES": ""}, "is required"),
        ({"CUDA_VISIBLE_DEVICES": "0,1,2"}, "count disagrees"),
        ({"CUDA_VISIBLE_DEVICES": "0,00,1,2"}, "duplicate GPU identities"),
        ({"CUDA_VISIBLE_DEVICES": "0,1,2,MIG-abc"}, "unsupported GPU identity"),
        (
            {"CUDA_VISIBLE_DEVICES": "0,1,GPU-a,GPU-b"},
            "cannot mix numeric GPU ids and GPU UUIDs",
        ),
        ({"SLURM_CPUS_PER_TASK": "208"}, "requires 104 CPUs"),
        ({"SLURM_JOB_ID": ""}, "requires a Slurm job"),
    ),
)
def test_gpu_phased_execute_rejects_resource_drift_before_claim(
    tmp_path: Path,
    changed: dict[str, str],
    expected: str,
    monkeypatch: pytest.MonkeyPatch,
):
    spec, payload = _build(
        "configs/gpu_mode/qwen3_8b/trimul.yaml",
        purpose="smoke",
        save_path=tmp_path / "runs",
    )
    payload_path = _write_artifacts(tmp_path, spec, payload)
    source_env = {
        "PATH": os.environ.get("PATH", ""),
        "SLURM_JOB_ID": "12345",
        "SLURM_JOB_NUM_NODES": "1",
        "SLURM_NNODES": "1",
        "SLURM_GPUS_ON_NODE": "gpu:H200:4",
        "SLURM_GPUS_PER_NODE": "4",
        "CUDA_VISIBLE_DEVICES": "0,1,2,3",
        "SLURM_CPUS_PER_TASK": "104",
    }
    source_env.update(changed)
    monkeypatch.setattr(
        launch_core,
        "_probe_nvidia_gpu_names",
        lambda _source_env: ("NVIDIA H200",) * 8,
    )

    with pytest.raises(LaunchError, match=expected):
        launch_core.execute_payload(payload_path, source_env=source_env)
    assert not (tmp_path / "submission.json").exists()


@pytest.mark.parametrize(
    "cuda_visible_devices",
    (
        "0,2,4,6",
        "GPU-a,GPU-b,GPU-c,GPU-d",
    ),
)
def test_gpu_phased_runtime_allocation_accepts_four_unique_gpu_identities(
    cuda_visible_devices: str,
    monkeypatch: pytest.MonkeyPatch,
):
    _spec, payload = _build(
        "configs/gpu_mode/qwen3_8b/trimul.yaml",
        purpose="smoke",
    )
    monkeypatch.setattr(
        launch_core,
        "_probe_nvidia_gpu_names",
        lambda _source_env: ("NVIDIA H200",) * 8,
    )
    launch_core._validate_gpu_phased_runtime_allocation(
        payload,
        {
            "SLURM_JOB_ID": "12345",
            "SLURM_JOB_NUM_NODES": "1",
            "SLURM_NNODES": "1",
            "SLURM_GPUS_ON_NODE": "4",
            "SLURM_GPUS_PER_NODE": "4",
            "CUDA_VISIBLE_DEVICES": cuda_visible_devices,
            "SLURM_CPUS_PER_TASK": "104",
        },
    )


@pytest.mark.parametrize("model_id", ["qwen3_8b", "qwen38_27b"])
def test_gpu_phased_full_runtime_allocation_requires_eight_h200_and_224_cpus(
    monkeypatch: pytest.MonkeyPatch,
    model_id: str,
):
    _spec, payload = _build(
        f"configs/gpu_mode/{model_id}/trimul.yaml",
        purpose="full",
    )
    monkeypatch.setattr(
        launch_core,
        "_probe_nvidia_gpu_names",
        lambda _source_env: ("NVIDIA H200",) * 8,
    )
    source_env = {
        "SLURM_JOB_ID": "12345",
        "SLURM_JOB_NUM_NODES": "1",
        "SLURM_NNODES": "1",
        "SLURM_GPUS_ON_NODE": "gpu:H200:8",
        "SLURM_GPUS_PER_NODE": "H200:8",
        "CUDA_VISIBLE_DEVICES": "0,1,2,3,4,5,6,7",
        "SLURM_CPUS_PER_TASK": "224",
    }
    launch_core._validate_gpu_phased_runtime_allocation(payload, source_env)

    with pytest.raises(LaunchError, match="requires 224 CPUs"):
        launch_core._validate_gpu_phased_runtime_allocation(
            payload,
            {**source_env, "SLURM_CPUS_PER_TASK": "104"},
        )


def test_gpu_phased_runtime_allocation_rejects_non_h200_hardware(
    monkeypatch: pytest.MonkeyPatch,
):
    _spec, payload = _build(
        "configs/gpu_mode/qwen3_8b/trimul.yaml",
        purpose="smoke",
    )
    monkeypatch.setattr(
        launch_core,
        "_probe_nvidia_gpu_names",
        lambda _source_env: ("NVIDIA A100-SXM4-80GB",) * 8,
    )
    with pytest.raises(LaunchError, match="requires H200 hardware"):
        launch_core._validate_gpu_phased_runtime_allocation(
            payload,
            {
                "SLURM_JOB_ID": "12345",
                "SLURM_JOB_NUM_NODES": "1",
                "SLURM_NNODES": "1",
                "SLURM_GPUS_ON_NODE": "4",
                "SLURM_GPUS_PER_NODE": "4",
                "CUDA_VISIBLE_DEVICES": "0,1,2,3",
                "SLURM_CPUS_PER_TASK": "104",
            },
        )


def test_gpu_phased_rejects_v1_resource_contract():
    _, payload = _build("configs/gpu_mode/qwen3_8b/trimul.yaml", purpose="full", gpu_phased_verifier="on")
    launch_core._validate_method_binding(payload)
    contract = payload["gpu_phased_verifier"]
    contract["schema_version"] = "gpu_phased_verifier_v1"
    contract["resources"].pop("cpus_per_task")
    with pytest.raises(LaunchError, match="schema"):
        launch_core._validate_method_binding(payload)


@pytest.mark.parametrize(
    ("relative", "response_cap"),
    (
        ("configs/ac_inequalities/qwen3_8b/ac1.yaml", "32768"),
        ("configs/ac_inequalities/qwen3_8b/ac2.yaml", "32768"),
    ),
)
def test_qwen_ac_full_profiles_preserve_new_token_caps(relative: str, response_cap: str):
    _spec, payload = _build(relative, purpose="full", compiler=compile_train_argv)
    env = payload["base_job_env"]
    assert env["TT_CONTEXT_WINDOW"] == "32768"
    assert env["TT_PHASE1_MAX_TOKENS"] == "26000"
    assert env["ROLLOUT_MAX_RESPONSE_LEN"] == response_cap
    assert env["TENSOR_MODEL_PARALLEL_SIZE"] == "1"

    for flag, expected in (
        ("--tt-context-window", "32768"),
        ("--tt-phase1-max-tokens", "26000"),
        ("--rollout-max-response-len", response_cap),
        ("--tensor-model-parallel-size", "1"),
    ):
        assert payload["train_argv"].count(flag) == 1
        assert payload["train_argv"][payload["train_argv"].index(flag) + 1] == expected


def test_registered_sampling_can_change_with_matching_method_r_target(monkeypatch):
    real_render = launch_core.render_config_values
    real_load_method = launch_core.load_method_profile

    def drifted_render(*args, **kwargs):
        values = dict(real_render(*args, **kwargs))
        values["TT_GROUP_SIZE"] = "63"
        return values

    def drifted_method(*args, **kwargs):
        path, profile = real_load_method(*args, **kwargs)
        return path, replace(
            profile,
            quality=replace(profile.quality, r_target=63),
        )

    monkeypatch.setattr(launch_core, "render_config_values", drifted_render)
    monkeypatch.setattr(launch_core, "load_method_profile", drifted_method)
    _spec, payload = _build(
        "configs/ac_inequalities/qwen3_8b/ac1.yaml",
        purpose="smoke",
    )
    assert payload["sampling"]["samples_per_parent"] == 63
    assert payload["base_job_env"]["TT_DFT_R_TARGET"] == "63"


@pytest.mark.parametrize(
    "relative",
    sorted(str(Path(spec.config_relative_path("qwen3_8b")).with_stem(f"{spec.profile}_smoke"))
           for spec in EXPERIMENT_PROFILE_SPECS),
)
def test_catalog_smoke_profiles_are_not_resolved_launch_authority(relative: str):
    with pytest.raises(LaunchError, match="not registered for resolved launch"):
        _build(relative, purpose="smoke")


def test_gpu_phased_auto_smoke_does_not_require_legacy_device_policy():
    relative = "configs/gpu_mode/qwen3_8b/trimul.yaml"
    _spec, payload = build_launch_artifacts(
        config=ROOT / relative,
        method=METHOD,
        purpose="smoke",
        run_label="repA",
        launch_run_id=FIXED_ID,
        run_timestamp_utc=FIXED_TIMESTAMP,
        source_env={"USER": "tester", "PATH": os.environ.get("PATH", "")},
        compiler=_fake_compiler,
    )
    assert payload["gpu_phased_verifier"]["enabled"] is True
    assert "TT_GPU_VERIFIER_ALLOW_SHARED_CUDA" not in payload["base_job_env"]
    assert "TT_GPU_VERIFIER_CUDA_VISIBLE_DEVICES" not in payload["base_job_env"]


def test_gpu_phased_off_requires_an_explicit_frozen_verifier_device_policy():
    relative = "configs/gpu_mode/qwen3_8b/trimul.yaml"
    with pytest.raises(LaunchError, match="requires exactly one"):
        build_launch_artifacts(
            config=ROOT / relative,
            method=METHOD,
            purpose="smoke",
            run_label="repA",
            launch_run_id=FIXED_ID,
            run_timestamp_utc=FIXED_TIMESTAMP,
            gpu_phased_verifier="off",
            source_env={"USER": "tester", "PATH": os.environ.get("PATH", "")},
            compiler=_fake_compiler,
        )


def test_gpu_registration_accepts_explicit_device_pin_and_rejects_ambiguous_policy():
    relative = "configs/gpu_mode/qwen3_8b/trimul.yaml"
    common = {
        "config": ROOT / relative,
        "method": METHOD,
        "purpose": "smoke",
        "run_label": "repA",
        "launch_run_id": FIXED_ID,
        "run_timestamp_utc": FIXED_TIMESTAMP,
        "source_env": {"USER": "tester", "PATH": os.environ.get("PATH", "")},
        "compiler": _fake_compiler,
        "gpu_phased_verifier": "off",
    }
    spec, payload = build_launch_artifacts(
        **common,
        overrides={"TT_GPU_VERIFIER_CUDA_VISIBLE_DEVICES": "7"},
    )
    assert spec["schema_version"] == "tt_launch_spec_v3"
    assert payload["schema_version"] == "execution_payload_v3"
    assert "gpu_phased_verifier" not in spec
    assert "gpu_phased_verifier" not in payload
    assert "TT_GPU_PHASED_VERIFIER" not in spec["resolved_values"]
    assert "TT_GPU_PHASED_VERIFIER" not in payload["base_job_env"]
    assert spec["spec_hash"] == launch_core.hash_object(spec, "spec_hash")
    assert payload["payload_hash"] == launch_core.hash_object(
        payload,
        "payload_hash",
    )
    assert payload["base_job_env"]["TT_GPU_VERIFIER_CUDA_VISIBLE_DEVICES"] == "7"
    assert payload["sampling"] == {
        "parent_count": 8,
        "samples_per_parent": 64,
        "over_sampling_batch_size": 8,
    }
    assert launch_core._validate_method_binding(payload)["method_id"] == "dft"

    with pytest.raises(LaunchError, match="requires exactly one"):
        build_launch_artifacts(
            **common,
            overrides={
                "TT_GPU_VERIFIER_CUDA_VISIBLE_DEVICES": "7",
                "TT_GPU_VERIFIER_ALLOW_SHARED_CUDA": "1",
            },
        )


@pytest.mark.parametrize(
    "legacy_override",
    (
        {"TT_GPU_VERIFIER_CUDA_VISIBLE_DEVICES": "7"},
        {"TT_GPU_VERIFIER_ALLOW_SHARED_CUDA": "1"},
    ),
)
def test_gpu_phased_on_rejects_legacy_cuda_policy(legacy_override):
    with pytest.raises(LaunchError, match="forbids legacy GPU verifier CUDA"):
        build_launch_artifacts(
            config=ROOT / "configs/gpu_mode/qwen3_8b/trimul.yaml",
            method=METHOD,
            purpose="smoke",
            run_label="repA",
            launch_run_id=FIXED_ID,
            run_timestamp_utc=FIXED_TIMESTAMP,
            overrides=legacy_override,
            gpu_phased_verifier="on",
            source_env={"USER": "tester", "PATH": os.environ.get("PATH", "")},
            compiler=_fake_compiler,
        )


def test_gpu_runtime_override_is_rejected_for_non_gpu_profile():
    with pytest.raises(LaunchError, match="only valid for gpu_mode"):
        build_launch_artifacts(
            config=ROOT / "configs/ac_inequalities/qwen3_8b/ac1.yaml",
            method=METHOD,
            purpose="smoke",
            run_label="repA",
            launch_run_id=FIXED_ID,
            run_timestamp_utc=FIXED_TIMESTAMP,
            overrides={"TT_GPU_VERIFIER_ALLOW_SHARED_CUDA": "1"},
            source_env={"USER": "tester", "PATH": os.environ.get("PATH", "")},
            compiler=_fake_compiler,
        )


def test_ahc_registration_freezes_isolated_runtime_paths():
    _spec, payload = _build(
        "configs/ahc/qwen3_8b/ahc039.yaml",
        purpose="smoke",
    )
    save_path = Path(payload["base_job_env"]["SAVE_PATH"])
    assert payload["base_job_env"]["AHC_ENV_DIR"] == str(save_path / "ahc_py311")
    assert payload["base_job_env"]["AHC_PYTHON"] == str(
        save_path / "ahc_py311/bin/python"
    )
    assert payload["base_job_env"]["AHC_CACHE_DIR"] == str(save_path / "ahc_cache")
    assert payload["base_job_env"]["ALE_BENCH_CACHE"] == str(save_path / "ahc_cache")
    assert payload["base_job_env"]["AHC_GXX12_SHIM_DIR"] == str(
        save_path / "ahc_bin"
    )
    assert payload["base_job_env"]["AHC_WORKER_TIMEOUT"] == "540"


@pytest.mark.parametrize("model", OFFICIAL_MODEL_IDS)
def test_denoising_registration_keeps_the_site_evaluator_with_a_separate_save_path(tmp_path, model):
    site_data = tmp_path / "site-data"
    output = tmp_path / "run-data"
    _spec, payload = build_launch_artifacts(
        config=ROOT / "configs" / "denoising" / model / "pancreas.yaml",
        method=METHOD,
        purpose="smoke",
        run_label="repA",
        overrides={"SAVE_PATH": str(output)},
        source_env={"USER": "tester", "PATH": os.environ["PATH"], "DISCOVERY_DATA_ROOT": str(site_data)},
    )
    env = payload["base_job_env"]
    assert env["DENOISING_ENV_DIR"] == str(site_data / "denoising_py311")
    assert env["DENOISING_PYTHON"] == str(site_data / "denoising_py311/bin/python")
    assert env["SAVE_PATH"] == str(output)
    assert env["OPENPROBLEMS_CACHE_DIR"] == str(output / "openproblems_cache")


@pytest.mark.parametrize(
    ("relative", "method"),
    (
        (
            "configs/ac_inequalities/qwen3_8b/ac1.yaml",
            ROOT / "configs/methods/lc_dft_sigmoid_increasing.yaml",
        ),
        (
            "configs/circle_packing/qwen3_8b/n32.yaml",
            ROOT / "configs/methods/lc_dft_linear_increasing.yaml",
        ),
    ),
)
def test_task_model_registry_composes_with_coverage_methods(relative: str, method: Path):
    _spec, payload = _build(
        relative,
        purpose="full",
        compiler=compile_train_argv,
        method=method,
    )
    assert payload["method"]["allocation"]["candidate_pool_policy"] == "full_source"
    assert launch_core._arg_values(payload["train_argv"], "--tt-allocation-type") == ["max"]
    for flag in ("--tt-dft-candidate-pool-policy", "--tt-dft-candidate-pool-multiplier"):
        assert not launch_core._arg_values(payload["train_argv"], flag)
