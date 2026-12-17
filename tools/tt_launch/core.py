"""Resolved launch artifacts and execution for canonical TT methods."""

from __future__ import annotations

import copy
import getpass
import hashlib
import json
import math
import os
import re
import subprocess
import time
import uuid
import warnings
from pathlib import Path

from slime.utils.discovery_site import site_paths
from typing import Any, Mapping, Sequence

import yaml

from openevolve_adapted.openevolve.evolving_gym.parent_selection.lambda_policy import (
    LambdaContext,
    parse_lambda_policy_json,
    resolve_lambda,
)
from scripts.config.yaml_to_shell_exports import load_unique_yaml, render_config_values
from slime.utils.bridge060_runtime import TRAIN_ENV_JSON as BRIDGE060_TRAIN_ENV_JSON
from slime.ray.gpu_phased_verifier import (
    DEFAULT_ACTOR_CPUS,
    DEFAULT_ACTOR_GPU_FRACTION,
    canonical_preflight_payload_sha256,
)
from slime.utils.gpu_phased_contract import gpu_phased_timeout_contract
from slime.utils.tt_checkpoint import (
    exclusive_run,
    load_checkpoint_manifest,
    prepare_resume,
    resume_lambda_period,
    select_checkpoint,
)

from .experiment_profiles import (
    ExperimentProfileError,
    RegisteredExperimentProfile,
    configured_full_num_rollout,
    resolve_registered_experiment_profile,
    validate_registered_profile_values,
)
from .purpose_profiles import PURPOSE_KEYS, SMOKE_PROFILE_PATH, load_smoke_profile
from .execution_backends import (
    BACKEND_PROFILE_KEY,
    CPU_TASK_FAMILIES,
    validate_task_backend,
)
from .cpu_pool import (
    CONFIG_ENV as CPU_POOL_CONFIG_ENV,
    PROFILE_KEY as CPU_POOL_PROFILE_KEY,
    bind_cpu_pool,
    config_json as cpu_pool_config_json,
    primary_runtime_env as cpu_pool_primary_runtime_env,
    submission_argv as cpu_pool_submission_argv,
    validate_cpu_pool_binding,
    validate_runtime_allocation as validate_cpu_pool_allocation,
)
from .checkout import rebind_source_paths
from .method_profiles import (
    MethodProfile,
    MethodProfileError,
    load_method_profile,
    method_contract,
)
from .model_profiles import (
    ModelProfile,
    ModelProfileError,
    load_model_profile,
    model_contract,
)
from .registry import (
    INHERITED_SECRET,
    LEGACY_SELECTOR_ENV,
    assert_no_forbidden_selector_environment,
    inherited_environment,
    ownership_manifest,
)


LAUNCH_SPEC_SCHEMA = "tt_launch_spec_v3"
EXECUTION_PAYLOAD_SCHEMA = "execution_payload_v3"
GPU_PHASED_LAUNCH_SPEC_SCHEMA = "tt_launch_spec_v4"
GPU_PHASED_EXECUTION_PAYLOAD_SCHEMA = "execution_payload_v4"
SUPPORTED_LAUNCH_SCHEMA_PAIRS = {
    EXECUTION_PAYLOAD_SCHEMA: LAUNCH_SPEC_SCHEMA,
    GPU_PHASED_EXECUTION_PAYLOAD_SCHEMA: GPU_PHASED_LAUNCH_SPEC_SCHEMA,
}
LAUNCH_READBACK_SCHEMA = "launch_readback_v1"
SUBMISSION_SCHEMA = "tt_launch_submission_v1"
LAUNCH_FAMILY = "tt_launch_v1"

SHELL_ASSERTED_SPEC_KEYS = (
    "RUN_NAME",
    "RUN_EXPERIMENT_NAME",
    "INITIAL_PROGRAM",
    "EVALUATOR_FILE",
    "CONFIG_YAML",
    "SAVE_SHM_DIR",
    "MODEL_LOCAL_ARTIFACT_NAME",
    "MODEL_SCRIPT_PATH",
    "CKPT_DIR",
    "RECORD_PATH",
)

RUN_NAME_SCHEMA = "tt_run_name_v2"
WANDB_GROUP_MAX_BASE_LENGTH = 119
WANDB_GROUP_HASH_LENGTH = 8
WANDB_GROUP_PREFIX_LENGTH = (
    WANDB_GROUP_MAX_BASE_LENGTH - WANDB_GROUP_HASH_LENGTH - 1
)
REPLICATE_RE = re.compile(r"^rep[A-Z][A-Za-z0-9]{0,7}$")
RUN_TIMESTAMP_RE = re.compile(r"^[0-9]{8}T[0-9]{4}Z$")
RAW_UNSUPPORTED_RE = re.compile(r"['\"\\*?\[\]]")
GPU_RUNTIME_OVERRIDE_KEYS = frozenset(
    {
        "TT_GPU_VERIFIER_CUDA_VISIBLE_DEVICES",
        "TT_GPU_VERIFIER_ALLOW_SHARED_CUDA",
    }
)
GPU_PHASED_VERIFIER_MODES = frozenset({"auto", "on", "off"})
GPU_PHASED_VERIFIER_SCHEMA_V2 = "gpu_phased_verifier_v2"
QWEN38_27B_PROVIDER_PATH = (
    "tools.qwen38_27b_bridge.qwen38_27b_bridge_model_provider"
)
QWEN38_TRAIN_ENV_VARS_JSON = (
    '{"BRIDGE060_QWEN38_IPC_PRIVATE_POOL":"1","CUDA_DEVICE_MAX_CONNECTIONS":"1",'
    '"GOMAXPROCS":"2","TORCHINDUCTOR_COMPILE_THREADS":"1"}'
)
QWEN38_ACCEPTANCE_TRAIN_ENV_VARS_JSON = json.dumps(
    {**json.loads(QWEN38_TRAIN_ENV_VARS_JSON), "TT_TRAINING_ACCEPTANCE": "1"},
    sort_keys=True, separators=(",", ":"),
)
GPU_PHASED_VERIFIER_TIMEOUTS_SECONDS = {
    "local_worker": 540,
    "attempt_watchdog": 610,
    **gpu_phased_timeout_contract(),
}
GPU_PHASED_VERIFIER_DEFAULT_ROLLOUT_FUNCTION = (
    "slime.rollout.sglang_rollout.generate_rollout"
)
GPU_PHASED_VERIFIER_FORBIDDEN_ARGV_FLAGS = frozenset(
    {
        "--partial-rollout",
        "--mask-offpolicy-in-partial-rollout",
        "--group-rm",
        "--dynamic-sampling-filter-path",
        "--buffer-filter-path",
        "--rollout-sample-filter-path",
        "--rollout-all-samples-process-path",
        "--custom-generate-function-path",
        "--custom-rm-path",
        "--custom-reward-post-process-path",
        "--custom-convert-samples-to-train-data-path",
        "--custom-rollout-log-function-path",
        "--custom-eval-rollout-log-function-path",
        "--eval-function-path",
        "--eval-interval",
        "--rollout-external",
        "--use-distributed-post",
        "--use-fault-tolerance",
        "--load-debug-rollout-data",
        "--load-debug-rollout-data-subsample",
        "--debug-train-only",
        "--check-weight-update-equal",
        "--start-rollout-id",
        "--rollout-global-dataset",
        "--no-offload-train",
        "--no-offload-rollout",
    }
)
PROFILING_OVERRIDE_KEYS = frozenset({
    "USE_PYTORCH_PROFILER", "PROFILE_STEP_START", "PROFILE_STEP_END", "PROFILE_RANKS",
    "TENSORBOARD_DIR", "PYTORCH_PROFILER_COLLECT_SHAPES", "PYTORCH_PROFILER_COLLECT_CALLSTACK",
})
CLI_OVERRIDE_ALLOWLIST = frozenset(
    {"SAVE_PATH", "SAVE_INTERVAL", "IS_TRAINING", "WANDB_ENTITY", "WANDB_PROJECT", *GPU_RUNTIME_OVERRIDE_KEYS,
     "LOAD_DEBUG_ROLLOUT_DATA", "SAVE_DEBUG_ROLLOUT_DATA", "SAVE_DEBUG_TRAIN_DATA",
     "REPORT_DEBUG_MEMORY_SNAPSHOTS", *PROFILING_OVERRIDE_KEYS}
)
QWEN_BUDGET_OVERRIDE_KEYS = frozenset(
    {"TT_CONTEXT_WINDOW", "TT_CONTEXT_BUFFER", "TT_PHASE1_MAX_TOKENS", "ROLLOUT_MAX_RESPONSE_LEN"}
)
QWEN_PACKING_RECOMPUTE_KEYS = frozenset({
    "TT_TRAIN_MAX_TOKENS_PER_GPU", "TT_LOG_PROBS_MAX_TOKENS_PER_GPU",
    "TT_RECOMPUTE_GRANULARITY", "TT_RECOMPUTE_METHOD", "TT_RECOMPUTE_NUM_LAYERS",
})
QWEN38_TRAINING_OVERRIDE_KEYS = frozenset(
    {
        "TT_REASONING_EFFORT",
        "TT_SAMPLING_PROFILE",
        "TT_TRAINING_ACCEPTANCE",
        "TENSOR_MODEL_PARALLEL_SIZE",
        "SEQUENCE_PARALLEL_ENABLED",
        "ROLLOUT_NUM_GPUS_PER_ENGINE",
        "TT_SGLANG_SERVER_CONCURRENCY",
        "TT_SGLANG_MAMBA_FULL_MEMORY_RATIO",
        *QWEN_PACKING_RECOMPUTE_KEYS,
        "LORA_TARGET_MODULES",
    }
)
QWEN3_TRAINING_OVERRIDE_KEYS = frozenset(
    {"TENSOR_MODEL_PARALLEL_SIZE", "SEQUENCE_PARALLEL_ENABLED", "ROLLOUT_NUM_GPUS_PER_ENGINE", "TT_BRIDGE060_RUNTIME",
     "TT_SGLANG_SERVER_CONCURRENCY", *QWEN_PACKING_RECOMPUTE_KEYS}
)
QWEN_TRIAL_OVERRIDE_KEYS = frozenset(
    {"TT_SGLANG_MEM_FRACTION_STATIC", "TT_GENERATION_DIAGNOSTICS", "TT_SGLANG_ROUTER_POLICY",
     "ATTENTION_BACKEND", "ACTOR_NUM_GPUS_PER_NODE", "ROLLOUT_SLIME_ARGS",
     "TT_GROUPS_PER_BATCH", "TT_GROUP_SIZE", "TT_OVER_SAMPLING_BATCH_SIZE"}
)
QWEN38_BASE_LORA_TARGETS = ("linear_qkv", "linear_proj", "linear_fc1", "linear_fc2")
QWEN38_GDN_LORA_TARGETS = (*QWEN38_BASE_LORA_TARGETS, "in_proj", "out_proj")
PUCT_PARENT_SELECTORS = frozenset({"puct_hard_lineage", "puct_no_lineage"})

REQUIRED_TASK_PROFILE_KEYS = frozenset(
    {
        "ACTOR_NUM_GPUS_PER_NODE",
        "ACTOR_NUM_NODES",
        "ATTENTION_BACKEND",
        "COLOCATE",
        "CONTEXT_PARALLEL_SIZE",
        "EVAL_CPUS_PER_TASK",
        "EXPERT_MODEL_PARALLEL_SIZE",
        "EXPERT_TENSOR_PARALLEL_SIZE",
        "KL_COEF",
        "LORA_ALPHA",
        "LORA_DIM",
        "LORA_DROPOUT",
        "LORA_ENABLED",
        "LORA_TARGET_MODULES",
        "PIPELINE_MODEL_PARALLEL_SIZE",
        "ROLLOUT_MAX_RESPONSE_LEN",
        "ROLLOUT_NUM_GPUS_PER_ENGINE",
        "ROLLOUT_TEMPERATURE",
        "SAVE_INTERVAL",
        "SEQUENCE_PARALLEL_ENABLED",
        "SLIME_PG_CPU_PER_BUNDLE",
        "TENSOR_MODEL_PARALLEL_SIZE",
        "TRAIN_ADAM_BETA1",
        "TRAIN_ADAM_BETA2",
        "TRAIN_ADAM_EPS",
        "TRAIN_ADVANTAGE_ESTIMATOR",
        "TRAIN_ATTENTION_DROPOUT",
        "TRAIN_ENTROPY_COEF",
        "TRAIN_EPS_CLIP",
        "TRAIN_EPS_CLIP_HIGH",
        "TRAIN_HIDDEN_DROPOUT",
        "TRAIN_LR",
        "TRAIN_LR_DECAY_STYLE",
        "TRAIN_OPTIMIZER",
        "TRAIN_WEIGHT_DECAY",
        "TT_EVIDENCE_ENABLED",
        "TT_CONTEXT_BUFFER",
        "TT_CONTEXT_WINDOW",
        "TT_GROUPS_PER_BATCH",
        "TT_GROUP_SIZE",
        "TT_LOG_PROBS_CHUNK_SIZE",
        "TT_MAX_CONCURRENT_EVALS",
        "TT_OVER_SAMPLING_BATCH_SIZE",
        "TT_PHASE1_MAX_TOKENS",
        "TT_RECOMPUTE_GRANULARITY",
        "TT_SGLANG_MEM_FRACTION_STATIC",
        "TT_SGLANG_ROUTER_POLICY",
        "TT_SGLANG_SERVER_CONCURRENCY",
        "TT_TRAIN_MAX_TOKENS_PER_GPU",
        "EXPERIMENT_SHORT_NAME",
        "IS_TRAINING",
        "MODEL_ID",
        "NUM_STEPS_PER_ROLLOUT",
        "REWARD_PROCESS_TYPE",
        "SAVE_PATH",
        "SEED",
        "TASK",
        "TASK_CONFIG_PATH",
        "WANDB_ENTITY",
        "WANDB_PROJECT",
    }
)

CONTROLLED_FLAG_TO_ENV = {
    # A structured field owns its flag even when false/null omits that flag.
    # Otherwise raw flags can silently re-enable it without making a duplicate.
    "--use-lora": "LORA_ENABLED",
    "--lora-dim": "LORA_DIM",
    "--lora-alpha": "LORA_ALPHA",
    "--lora-dropout": "LORA_DROPOUT",
    "--lora-target-modules": "LORA_TARGET_MODULES",
    "--colocate": "COLOCATE",
    "--debug-rollout-only": "IS_TRAINING",
    "--sequence-parallel": "SEQUENCE_PARALLEL_ENABLED",
    "--save-hf": "SAVE_HF_PATH",
    "--save-interval": "SAVE_INTERVAL",
    "--sglang-mamba-full-memory-ratio": "TT_SGLANG_MAMBA_FULL_MEMORY_RATIO",
    "--recompute-granularity": "TT_RECOMPUTE_GRANULARITY",
    "--recompute-method": "TT_RECOMPUTE_METHOD",
    "--recompute-num-layers": "TT_RECOMPUTE_NUM_LAYERS",
    "--log-probs-max-tokens-per-gpu": "TT_LOG_PROBS_MAX_TOKENS_PER_GPU",
    "--kl-coef": "KL_COEF",
    "--rollout-temperature": "ROLLOUT_TEMPERATURE",
    "--entropy-coef": "TRAIN_ENTROPY_COEF",
    "--eps-clip": "TRAIN_EPS_CLIP",
    "--eps-clip-high": "TRAIN_EPS_CLIP_HIGH",
    "--attention-dropout": "TRAIN_ATTENTION_DROPOUT",
    "--hidden-dropout": "TRAIN_HIDDEN_DROPOUT",
    "--advantage-estimator": "TRAIN_ADVANTAGE_ESTIMATOR",
    "--optimizer": "TRAIN_OPTIMIZER",
    "--lr-decay-style": "TRAIN_LR_DECAY_STYLE",
    "--rollout-batch-size": "TT_GROUPS_PER_BATCH",
    "--n-samples-per-prompt": "TT_GROUP_SIZE",
    "--over-sampling-batch-size": "TT_OVER_SAMPLING_BATCH_SIZE",
    "--lr": "TRAIN_LR",
    "--weight-decay": "TRAIN_WEIGHT_DECAY",
    "--adam-beta1": "TRAIN_ADAM_BETA1",
    "--adam-beta2": "TRAIN_ADAM_BETA2",
    "--adam-eps": "TRAIN_ADAM_EPS",
}

FORBIDDEN_RAW_PREFIXES = (
    "--tt-lc-",
    "--tt-ftba-",
    "--tt-clc-",
)
FORBIDDEN_RAW_FLAGS = frozenset(
    {
        "--tt-dft-c",
        "--tt-dft-candidate-pool-multiplier",
        "--tt-dft-candidate-pool-policy",
        "--tt-dft-quality-transform",
        "--tt-dft-expected-rollouts",
        "--tt-dft-min-depth",
        "--tt-dft-min-ref-rewards",
        "--tt-dft-parent-prior-transform",
        "--tt-dft-no-lineage-prior-c",
        "--tt-lineage-blocking",
        "--no-tt-lineage-blocking",
    }
)

METHOD_OWNED_RAW_FLAGS = frozenset(
    {
        "--tt-parent-selector",
        "--tt-puct-c",
        "--tt-puct-normalization",
        "--tt-dft-r-target",
        "--tt-dft-frontier-prior-c",
        "--tt-allocation-type",
        "--tt-lineage-weighting",
        "--tt-lc-lambda",
        "--tt-allocation-lambda-policy-json",
    }
)

METHOD_OWNED_ENV_KEYS = frozenset(
    {
        "TT_PARENT_SELECTOR",
        "TT_PUCT_C",
        "TT_PUCT_NORMALIZATION",
        "TT_DFT_R_TARGET",
        "TT_DFT_FRONTIER_PRIOR_C",
        "TT_ALLOCATION_TYPE",
        "TT_LINEAGE_WEIGHTING",
        "TT_LC_LAMBDA",
        "TT_ALLOCATION_LAMBDA_POLICY_JSON",
    }
)

COMPILER_DEFAULTS = {
    # The legacy shell treated a YAML null as an unset optional path. Make the
    # resulting empty value explicit so the resolved compiler owns that choice.
    "SAVE_HF_PATH": "",
    "ROLLOUT_NUM_GPUS": "",
    "DUMP_DETAILS_DIR": "",
    "SAVE_DEBUG_ROLLOUT_DATA": "",
    "LOAD_DEBUG_ROLLOUT_DATA": "",
    "LOAD_DEBUG_ROLLOUT_DATA_SUBSAMPLE": "",
    "SAVE_DEBUG_TRAIN_DATA": "",
    "REPORT_DEBUG_MEMORY_SNAPSHOTS": "False",
    "USE_PYTORCH_PROFILER": "False",
    "PROFILE_STEP_START": "",
    "PROFILE_STEP_END": "",
    "PROFILE_RANKS": "",
    "TENSORBOARD_DIR": "",
    "PYTORCH_PROFILER_COLLECT_SHAPES": "False",
    "PYTORCH_PROFILER_COLLECT_CALLSTACK": "False",
}


class LaunchError(RuntimeError):
    """A deterministic launch-contract violation."""


def _gpu_phased_resources(values: Mapping[str, str]) -> tuple[int, dict[str, object]]:
    gpu_count = _positive_parallel_int(values.get("ACTOR_NUM_GPUS_PER_NODE", ""), "ACTOR_NUM_GPUS_PER_NODE")
    cpu_count = _positive_parallel_int(values.get("TT_GPU_PHASED_CPUS_PER_TASK", ""), "TT_GPU_PHASED_CPUS_PER_TASK")
    return gpu_count, {
        "node_count": 1,
        "gpus_per_node": gpu_count,
        "gpu_type": "H200",
        "cpus_per_task": cpu_count,
        "colocate": True,
        "offload_train": True,
        "offload_rollout": True,
        "actor_gpu_fraction": DEFAULT_ACTOR_GPU_FRACTION,
        "actor_cpus": DEFAULT_ACTOR_CPUS,
        "pg_cpu_per_bundle": 3.0,
    }


def repository_root() -> Path:
    return Path(__file__).resolve().parents[2]


def canonical_json_bytes(value: Any) -> bytes:
    try:
        text = json.dumps(
            value,
            ensure_ascii=True,
            allow_nan=False,
            sort_keys=True,
            separators=(",", ":"),
        )
    except (TypeError, ValueError) as exc:
        raise LaunchError(f"value is not canonical-JSON serializable: {exc}") from exc
    return text.encode("utf-8")


def hash_object(value: Mapping[str, Any], self_field: str) -> str:
    payload = copy.deepcopy(dict(value))
    payload.pop(self_field, None)
    return hashlib.sha256(canonical_json_bytes(payload)).hexdigest()


def hash_train_argv(argv: Sequence[str]) -> str:
    if not argv or any("\0" in token for token in argv):
        raise LaunchError("train argv must be a non-empty NUL-free token array")
    return hashlib.sha256(b"\0".join(token.encode("utf-8") for token in argv)).hexdigest()


def _canonical_wandb_group_name(group_raw: str) -> str:
    """Mirror the launcher's deterministic W&B group-name shortening."""
    if len(group_raw) <= WANDB_GROUP_MAX_BASE_LENGTH:
        return group_raw
    suffix = hashlib.sha256(group_raw.encode("utf-8")).hexdigest()[
        :WANDB_GROUP_HASH_LENGTH
    ]
    return f"{group_raw[:WANDB_GROUP_PREFIX_LENGTH]}_{suffix}"


def _run_git(root: Path, *args: str) -> str:
    result = subprocess.run(
        ["git", "-C", str(root), *args],
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        check=False,
    )
    if result.returncode != 0:
        raise LaunchError(result.stderr.strip() or f"git {' '.join(args)} failed")
    return result.stdout.strip()


def repository_revision(root: Path) -> str:
    revision = _run_git(root, "rev-parse", "HEAD")
    if not re.fullmatch(r"[0-9a-f]{40}", revision):
        raise LaunchError(f"repository revision is not a full commit SHA: {revision!r}")
    return revision


def _parse_uuid4(value: str | None) -> str:
    if value is None:
        return str(uuid.uuid4())
    try:
        parsed = uuid.UUID(value)
    except ValueError as exc:
        raise LaunchError(f"invalid launch_run_id: {value!r}") from exc
    if parsed.version != 4 or str(parsed) != value.lower():
        raise LaunchError("launch_run_id must be a canonical UUIDv4")
    return str(parsed)


def _resolve_run_timestamp(value: str | None) -> str:
    resolved = value or time.strftime("%Y%m%dT%H%MZ", time.gmtime())
    if not RUN_TIMESTAMP_RE.fullmatch(resolved):
        raise LaunchError("run_timestamp_utc must match YYYYMMDDTHHMMZ")
    return resolved


def _tokenize_raw(raw: str, *, bucket: str) -> list[str]:
    normalized = raw.replace("\r", " ").replace("\n", " ")
    if RAW_UNSUPPORTED_RE.search(normalized):
        raise LaunchError(f"{bucket} contains quotes, escapes, or glob syntax")
    return normalized.split()


def _reject_secondary_config_flags(tokens: Sequence[str], *, source: str) -> None:
    for token in tokens:
        flag = token.split("=", 1)[0]
        if flag in {"--custom-config-path", "--yaml-cfg"}:
            raise LaunchError(
                f"{source} cannot define {flag}; secondary configuration files "
                "can override frozen parameters; use the experiment YAML fields"
            )


def _validate_raw_flags(tokens: Sequence[str], *, bucket: str) -> list[str]:
    _reject_secondary_config_flags(tokens, source=bucket)
    for token in tokens:
        flag = token.split("=", 1)[0]
        if flag == "--wandb-key":
            raise LaunchError("--wandb-key is forbidden in canonical argv")
        if flag in METHOD_OWNED_RAW_FLAGS:
            raise LaunchError(f"method-owned flag is forbidden in {bucket}: {token}")
        if _is_forbidden_selector_token(token):
            raise LaunchError(f"legacy selector flag is forbidden in {bucket}: {token}")
        if flag in CONTROLLED_FLAG_TO_ENV:
            raise LaunchError(
                f"{bucket} cannot define {flag}; set {CONTROLLED_FLAG_TO_ENV[flag]} "
                "in the experiment YAML as its single configuration source"
            )
    return list(tokens)


def _assert_unique_fresh_argv(argv: Sequence[str]) -> None:
    # Structured lists can also introduce option tokens after shell expansion.
    # Enforce this at the final fresh boundary, regardless of their source.
    _reject_secondary_config_flags(argv, source="fresh argv")
    seen: set[str] = set()
    for token in argv:
        if not token.startswith("--") or token == "--":
            continue
        flag = token.split("=", 1)[0]
        if flag in seen:
            raise LaunchError(f"fresh launch contains duplicate argument {flag}; configure it in one place")
        seen.add(flag)


def _arg_values(argv: Sequence[str], flag: str) -> list[str]:
    values: list[str] = []
    for index, token in enumerate(argv):
        if token == flag:
            if index + 1 >= len(argv):
                raise LaunchError(f"missing value after {flag}")
            values.append(argv[index + 1])
        elif token.startswith(flag + "="):
            values.append(token.split("=", 1)[1])
    return values


def _is_forbidden_selector_token(token: str) -> bool:
    if any(token.startswith(prefix) for prefix in FORBIDDEN_RAW_PREFIXES):
        return True
    flag = token.split("=", 1)[0]
    return flag in FORBIDDEN_RAW_FLAGS


def _assert_flag_count(argv: Sequence[str], flag: str, expected: int) -> None:
    count = sum(1 for token in argv if token == flag or token.startswith(flag + "="))
    if count != expected:
        raise LaunchError(f"{flag} must appear {expected} time(s); got {count}")


def _evidence_enabled_from_values(values: Mapping[str, str]) -> bool:
    if {"TT_BATCH_AUDIT_ENABLED", "TT_EXECUTION_EVIDENCE_V2_ENABLED"}.intersection(values):
        raise LaunchError("Retired evidence settings are unsupported. Use TT_EVIDENCE_ENABLED.")
    return _canonical_bool_value(values, "TT_EVIDENCE_ENABLED")


def _canonical_bool_value(values: Mapping[str, str], key: str) -> bool:
    raw = values.get(key)
    if raw not in {"True", "False"}:
        raise LaunchError(f"{key} must be the canonical string True or False")
    return raw == "True"


def _validate_gpu_phased_rollout_width(
    values: Mapping[str, str], *, gpu_count: int,
) -> None:
    width = _positive_parallel_int(
        values.get("ROLLOUT_NUM_GPUS_PER_ENGINE", ""),
        "ROLLOUT_NUM_GPUS_PER_ENGINE",
    )
    if gpu_count <= 0 or gpu_count % width:
        raise LaunchError(
            f"gpu phased verifier GPU count={gpu_count} must be divisible by "
            f"ROLLOUT_NUM_GPUS_PER_ENGINE={width}"
        )
    # Preserve the separate 27B provider contract. For 8B, engine cardinality
    # follows the configured GPU resources, not a TP1-only model whitelist.
    if values.get("MODEL_ID") == "qwen38_27b" and width not in {2, 4}:
        raise LaunchError(
            "gpu phased verifier v2 requires ROLLOUT_NUM_GPUS_PER_ENGINE in ['2', '4']"
        )


def _resolve_gpu_phased_verifier(
    registered: RegisteredExperimentProfile,
    values: Mapping[str, str],
    *,
    purpose: str,
    requested_mode: str,
) -> tuple[bool, str]:
    """Resolve Qwen phased execution for smoke or full launches."""

    if requested_mode not in GPU_PHASED_VERIFIER_MODES:
        raise LaunchError("gpu_phased_verifier must be auto, on, or off")
    is_registered_gpu = (
        registered.spec.family == "gpu_mode"
        and registered.spec.runtime_contract_id == "gpu_h200_local_v1"
    )
    is_qwen_gpu = (
        is_registered_gpu
        and registered.model_id in {"qwen3_8b", "qwen38_27b"}
        and purpose in {"smoke", "full"}
    )
    if requested_mode == "auto":
        enabled = is_qwen_gpu
        source = (
            f"auto:registered_qwen_gpu_{purpose}"
            if enabled
            else (
                "auto:registered_gpu_non_qwen_default_off"
                if is_registered_gpu
                else "auto:default_off"
            )
        )
    else:
        enabled = requested_mode == "on"
        source = f"cli:{requested_mode}"

    if not enabled:
        return False, source
    if not is_registered_gpu:
        raise LaunchError(
            "gpu phased verifier is only valid for registered gpu_mode profiles"
        )
    if not is_qwen_gpu:
        raise LaunchError(
            "gpu phased verifier v2 is limited to registered Qwen gpu_mode launches"
        )
    is_qwen38 = registered.model_id == "qwen38_27b"
    expected = {
        "TT_GPU_VERIFIER_BACKEND": "local_hpc",
        "ACTOR_NUM_NODES": "1",
        "COLOCATE": "True",
        "TT_GPU_LOCAL_WORKER_TIMEOUT_SECONDS": "540",
    }
    for key, expected_value in expected.items():
        observed = values.get(key, COMPILER_DEFAULTS.get(key))
        if observed != expected_value:
            raise LaunchError(
                "gpu phased verifier v2 requires "
                f"{key}={expected_value}; got {observed!r}"
            )
    _validate_gpu_phased_rollout_width(
        values,
        gpu_count=_positive_parallel_int(
            values.get("ACTOR_NUM_GPUS_PER_NODE", ""),
            "ACTOR_NUM_GPUS_PER_NODE",
        ),
    )
    _validate_qwen_parallel_resources(values)
    if is_qwen38 and values.get("TENSOR_MODEL_PARALLEL_SIZE", "2") not in {"2", "4"}:
        raise LaunchError(
            "Qwen3.8 gpu phased verifier v2 requires TENSOR_MODEL_PARALLEL_SIZE in ['2', '4']"
        )
    target = values.get("TT_GPU_VERIFIER_TARGET", "")
    if not target.startswith("h200_") or target != registered.spec.gpu_verifier_target:
        raise LaunchError("gpu phased verifier requires the registered H200 target")
    return True, source


def _assert_gpu_phased_verifier_argv(
    argv: Sequence[str],
    *,
    values: Mapping[str, str],
) -> None:
    # Non-phased payloads omit the verifier flag.
    enabled = "TT_GPU_PHASED_VERIFIER" in values and _canonical_bool_value(values, "TT_GPU_PHASED_VERIFIER")
    _assert_flag_count(argv, "--tt-gpu-phased-verifier", 1 if enabled else 0)
    if not enabled:
        return
    _assert_flag_count(argv, "--colocate", 1)
    _assert_flag_count(argv, "--disable-rollout-global-dataset", 1)
    if values.get("SLIME_SCRIPT_EXTERNAL_RAY") != "0":
        raise LaunchError("gpu phased verifier requires job-scoped Ray")
    gpu_count = values.get("ACTOR_NUM_GPUS_PER_NODE")
    if gpu_count not in {"4", "8"}:
        raise LaunchError("gpu phased verifier requires 4 or 8 actor GPUs")
    required_topology = {
        "--actor-num-nodes": "1",
        "--actor-num-gpus-per-node": gpu_count,
        "--num-gpus-per-node": gpu_count,
        "--rollout-num-gpus": gpu_count,
    }
    for flag, expected in required_topology.items():
        if _arg_values(argv, flag) != [expected]:
            raise LaunchError(f"gpu phased verifier requires {flag}={expected}")
    for flag in GPU_PHASED_VERIFIER_FORBIDDEN_ARGV_FLAGS:
        _assert_flag_count(argv, flag, 0)
    if _arg_values(argv, "--rm-type") != ["evolving-gym"]:
        raise LaunchError("gpu phased verifier requires --rm-type=evolving-gym")
    rollout_function = _arg_values(argv, "--rollout-function-path")
    if rollout_function not in ([], [GPU_PHASED_VERIFIER_DEFAULT_ROLLOUT_FUNCTION]):
        raise LaunchError(
            "gpu phased verifier requires the default SGLang rollout function"
        )
    if _arg_values(argv, "--data-source-path") != [
        "slime.rollout.data_source.RolloutDataSourceWithBuffer"
    ]:
        raise LaunchError(
            "gpu phased verifier requires RolloutDataSourceWithBuffer"
        )


def _validate_qwen_budget(values: Mapping[str, str]) -> None:
    if values.get("MODEL_ID") not in {"qwen3_8b", "qwen38_27b"}:
        return
    try:
        context = int(values["TT_CONTEXT_WINDOW"])
        phase1 = int(values["TT_PHASE1_MAX_TOKENS"])
        response = int(values["ROLLOUT_MAX_RESPONSE_LEN"])
        buffer = int(values.get("TT_CONTEXT_BUFFER", "50"))
    except (KeyError, ValueError) as exc:
        raise LaunchError("Qwen context/phase1/response budgets and buffer must be integers") from exc
    if min(context, phase1, response) <= 0 or buffer < 0:
        raise LaunchError("Qwen token budgets must be positive and context buffer nonnegative")
    if phase1 >= context - buffer:
        raise LaunchError("Qwen phase1 must leave room for the final response")
    if response < phase1:
        raise LaunchError(
            "ROLLOUT_MAX_RESPONSE_LEN must be >= TT_PHASE1_MAX_TOKENS"
        )


def _qwen38_renderer_style(values: Mapping[str, str], default: str) -> str:
    effort = values.get("TT_REASONING_EFFORT")
    if effort is None:
        return default
    if values.get("MODEL_ID") != "qwen38_27b" or effort not in {"medium", "xhigh"}:
        raise LaunchError("TT_REASONING_EFFORT requires Qwen3.8-27B and medium or xhigh")
    return f"qwen38_{effort}"


def _positive_parallel_int(value: str, name: str) -> int:
    if re.fullmatch(r"[1-9][0-9]*", value) is None:
        raise LaunchError(f"{name} must be a positive integer")
    return int(value)


def _validate_qwen_parallel_resources(values: Mapping[str, str]) -> None:
    sizes = {
        key: _positive_parallel_int(values.get(key, ""), key)
        for key in (
            "ACTOR_NUM_NODES", "ACTOR_NUM_GPUS_PER_NODE",
            "TENSOR_MODEL_PARALLEL_SIZE", "PIPELINE_MODEL_PARALLEL_SIZE",
            "CONTEXT_PARALLEL_SIZE", "ROLLOUT_NUM_GPUS_PER_ENGINE",
        )
    }
    world = sizes["ACTOR_NUM_NODES"] * sizes["ACTOR_NUM_GPUS_PER_NODE"]
    model_parallel = (
        sizes["TENSOR_MODEL_PARALLEL_SIZE"]
        * sizes["PIPELINE_MODEL_PARALLEL_SIZE"] * sizes["CONTEXT_PARALLEL_SIZE"]
    )
    if world % model_parallel:
        raise LaunchError(
            f"actor world_size={world} must be divisible by "
            f"TENSOR_MODEL_PARALLEL_SIZE*PP*CP={model_parallel}"
        )
    width = sizes["ROLLOUT_NUM_GPUS_PER_ENGINE"]
    colocate = values.get("COLOCATE", "True").lower() == "true"
    rollout_world = world if colocate else _positive_parallel_int(
        values.get("ROLLOUT_NUM_GPUS") or str(width), "ROLLOUT_NUM_GPUS"
    )
    if rollout_world % width:
        raise LaunchError(
            f"rollout GPUs={rollout_world} must be divisible by "
            f"ROLLOUT_NUM_GPUS_PER_ENGINE={width}"
        )


def _assert_qwen_parallel_dimensions(argv: Sequence[str], *, values: Mapping[str, str]) -> None:
    """Check the actual compiled model dimensions, never a second model-size table.

    HF/provider validation remains authoritative at runtime, including hybrid
    attention dimensions absent from the parser shim.
    """
    if values.get("MODEL_ID") not in {"qwen3_8b", "qwen38_27b"}:
        return

    def size(flag: str, default: str | None = None) -> int:
        found = _arg_values(argv, flag)
        if not found and default is not None:
            return _positive_parallel_int(default, flag)
        if len(found) != 1:
            raise LaunchError(f"parallel compatibility requires one {flag}")
        return _positive_parallel_int(found[0], flag)

    training_tp = size("--tensor-model-parallel-size")
    engine_width = size("--rollout-num-gpus-per-engine")
    serving_pp = size("--sglang-pp-size", "1")
    serving_dp = size("--sglang-dp-size", "1")
    if engine_width % serving_pp:
        raise LaunchError("rollout engine GPUs must be divisible by --sglang-pp-size")
    serving_tp = engine_width // serving_pp
    attention_tp = serving_tp
    if "--sglang-enable-dp-attention" in argv:
        if serving_tp % serving_dp:
            raise LaunchError("rollout TP must be divisible by --sglang-dp-size")
        attention_tp //= serving_dp
    heads = size("--num-attention-heads")
    groups = size("--num-query-groups")
    ffn = size("--ffn-hidden-size")
    for stage, tp, attn_tp in (
        ("training", training_tp, training_tp), ("rollout", serving_tp, attention_tp),
    ):
        if heads % attn_tp:
            raise LaunchError(f"{stage} attention TP={attn_tp} must divide --num-attention-heads={heads}")
        if ffn % tp:
            raise LaunchError(f"{stage} TP={tp} must divide --ffn-hidden-size={ffn}")
        # Both pinned MCore and SGLang replicate KV heads when TP > KV heads.
        if groups % attn_tp and attn_tp % groups:
            raise LaunchError(
                f"{stage} attention TP={attn_tp} and --num-query-groups={groups} "
                "must divide one another (KV sharding or replication)"
            )


def _validate_qwen3_training_options(values: Mapping[str, str]) -> None:
    if values.get("MODEL_ID") != "qwen3_8b":
        return
    tp = values.get("TENSOR_MODEL_PARALLEL_SIZE", "2")
    _validate_qwen_parallel_resources(values)
    if tp == "1" and values.get("SEQUENCE_PARALLEL_ENABLED", "True") != "False":
        raise LaunchError("Qwen3-8B TP1 requires SEQUENCE_PARALLEL_ENABLED=False")


def _recompute_argv_values(values: Mapping[str, str]) -> dict[str, str]:
    """Map the configured checkpoint strategy to native Megatron arguments."""
    granularity = values.get("TT_RECOMPUTE_GRANULARITY", "full")
    if granularity not in {"full", "selective", "none"}:
        raise LaunchError("TT_RECOMPUTE_GRANULARITY must be full, selective or none")
    if granularity != "full":
        # A CLI trial can explicitly clear inherited full-only settings with
        # an empty value, matching the shell's unset/YAML-null behavior. Do
        # not silently discard a nonempty (possibly mistaken) full policy.
        if any(values.get(key) not in (None, "") for key in (
            "TT_RECOMPUTE_METHOD", "TT_RECOMPUTE_NUM_LAYERS"
        )):
            raise LaunchError("TT_RECOMPUTE_METHOD/NUM_LAYERS apply only to full; set both to YAML null")
        return {} if granularity == "none" else {"--recompute-granularity": "selective"}
    method = values.get("TT_RECOMPUTE_METHOD", "uniform")
    layers = values.get("TT_RECOMPUTE_NUM_LAYERS", "1")
    if method not in {"uniform", "block"}:
        raise LaunchError("TT_RECOMPUTE_METHOD must be uniform or block for full recompute")
    if re.fullmatch(r"[1-9][0-9]*", layers) is None:
        raise LaunchError("TT_RECOMPUTE_NUM_LAYERS must be a positive integer")
    return {"--recompute-granularity": granularity,
            "--recompute-method": method, "--recompute-num-layers": layers}


def _validate_qwen_trial_options(values: Mapping[str, str]) -> None:
    is_qwen = values.get("MODEL_ID") in {"qwen3_8b", "qwen38_27b"}
    if any(key.startswith("TT_RECOMPUTE_") for key in values):
        _recompute_argv_values(values)
    chunk = values.get("TT_LOG_PROBS_CHUNK_SIZE")
    if chunk is not None and (
        not is_qwen or re.fullmatch(r"-?(0|[1-9][0-9]*)", chunk) is None
    ):
        raise LaunchError("TT_LOG_PROBS_CHUNK_SIZE requires Qwen and an integer; <=0 disables chunking")
    acceptance = values.get("TT_TRAINING_ACCEPTANCE")
    if acceptance is not None and (
        values.get("MODEL_ID") != "qwen38_27b" or acceptance != "1"
    ):
        raise LaunchError("TT_TRAINING_ACCEPTANCE requires Qwen3.8-27B and value 1")
    sampling = values.get("TT_SAMPLING_PROFILE")
    if sampling is not None and (
        values.get("MODEL_ID") != "qwen38_27b" or sampling != "qwen38_thinking"
    ):
        raise LaunchError("TT_SAMPLING_PROFILE requires Qwen3.8-27B and qwen38_thinking")
    runtime = values.get("TT_BRIDGE060_RUNTIME")
    if runtime is not None and (values.get("MODEL_ID") != "qwen3_8b" or runtime != "1"):
        raise LaunchError("TT_BRIDGE060_RUNTIME currently requires qwen3_8b and value 1")
    if runtime == "1" and values.get("MEGATRON_TO_HF_MODE") != "bridge":
        raise LaunchError("TT_BRIDGE060_RUNTIME requires MEGATRON_TO_HF_MODE=bridge")
    policy = values.get("TT_SGLANG_ROUTER_POLICY")
    if policy is not None and (
        policy not in {"cache_aware", "round_robin", "power_of_two"}
        or (not is_qwen and policy != "round_robin")
    ):
        raise LaunchError("TT_SGLANG_ROUTER_POLICY must be round_robin; Qwen trials also allow cache_aware or power_of_two")
    for key in ("TT_SGLANG_SERVER_CONCURRENCY", "TT_TRAIN_MAX_TOKENS_PER_GPU",
                "TT_LOG_PROBS_MAX_TOKENS_PER_GPU"):
        value = values.get(key)
        if value is not None and (
            not is_qwen
            or re.fullmatch(r"[1-9][0-9]*", value) is None
        ):
            raise LaunchError(f"{key} requires Qwen3-8B or Qwen3.8-27B and a positive integer")
    fraction = values.get("TT_SGLANG_MEM_FRACTION_STATIC")
    if fraction is not None:
        try:
            valid_fraction = 0.0 < float(fraction) < 1.0
        except ValueError:
            valid_fraction = False
        if not valid_fraction or (not is_qwen and fraction != "0.7"):
            raise LaunchError(
                "TT_SGLANG_MEM_FRACTION_STATIC must be finite and between 0 and 1; "
                "only Qwen trials may override the default"
            )
    mamba_ratio = values.get("TT_SGLANG_MAMBA_FULL_MEMORY_RATIO")
    if mamba_ratio is not None:
        try:
            ratio = float(mamba_ratio)
            valid_ratio = math.isfinite(ratio) and ratio > 0
        except ValueError:
            valid_ratio = False
        # This is state-cache / full-attention-cache, not a fraction of VRAM.
        # Ratios above one are valid; do not constrain it like the static pool.
        if not valid_ratio or values.get("MODEL_ID") != "qwen38_27b":
            raise LaunchError(
                "TT_SGLANG_MAMBA_FULL_MEMORY_RATIO requires Qwen3.8-27B "
                "and a finite positive ratio"
            )
    diagnostics = values.get("TT_GENERATION_DIAGNOSTICS")
    if diagnostics is not None and (not is_qwen or diagnostics not in {"0", "1"}):
        raise LaunchError("TT_GENERATION_DIAGNOSTICS requires Qwen and 0 or 1")


def _assert_qwen_trial_argv(argv: Sequence[str], *, values: Mapping[str, str]) -> None:
    _validate_qwen_trial_options(values)
    if values.get("MODEL_ID") == "qwen3_8b" and values.get("TT_BRIDGE060_RUNTIME") != "1":
        raise LaunchError(
            "legacy Qwen3-8B runtime is retired; resolve a new Bridge 0.6 payload "
            "or use the original code version for historical runs"
        )
    for key, flag in (
        ("TT_SGLANG_SERVER_CONCURRENCY", "--sglang-server-concurrency"),
        ("TT_SGLANG_MAMBA_FULL_MEMORY_RATIO", "--sglang-mamba-full-memory-ratio"),
        ("TT_TRAIN_MAX_TOKENS_PER_GPU", "--max-tokens-per-gpu"),
        ("TT_LOG_PROBS_MAX_TOKENS_PER_GPU", "--log-probs-max-tokens-per-gpu"),
        ("TT_LOG_PROBS_CHUNK_SIZE", "--log-probs-chunk-size"),
    ):
        if key in values and _arg_values(argv, flag) != [values[key]]:
            raise LaunchError(f"{flag} must match the frozen {key}")
    if "TT_TRAIN_MAX_TOKENS_PER_GPU" in values and "TT_LOG_PROBS_MAX_TOKENS_PER_GPU" not in values:
        # An omitted/null independent budget means native fallback to training,
        # not an invitation for EXTRA_SLIME_ARGS to override it invisibly.
        _assert_flag_count(argv, "--log-probs-max-tokens-per-gpu", 0)
    if any(key.startswith("TT_RECOMPUTE_") for key in values):
        expected = _recompute_argv_values(values)
        for flag in ("--recompute-granularity", "--recompute-method", "--recompute-num-layers"):
            if _arg_values(argv, flag) != ([expected[flag]] if flag in expected else []):
                raise LaunchError(f"{flag} must match the frozen recompute strategy")
    if "TT_SGLANG_ROUTER_POLICY" in values:
        if _arg_values(argv, "--sglang-router-policy") != [values["TT_SGLANG_ROUTER_POLICY"]]:
            raise LaunchError("--sglang-router-policy must match the frozen routing policy")
    if values.get("TT_BRIDGE060_RUNTIME") == "1":
        if _arg_values(argv, "--train-env-vars") != [BRIDGE060_TRAIN_ENV_JSON]:
            raise LaunchError("Bridge 0.6 requires its frozen actor runtime environment")
        if _arg_values(argv, "--seq-length") != [values["TT_CONTEXT_WINDOW"]]:
            raise LaunchError("Bridge 0.6 seq-length must match the frozen context window")
        _assert_flag_count(argv, "--sglang-enable-metrics", 1)
        _assert_flag_count(argv, "--sglang-disable-prefill-cuda-graph", 1)
        _assert_flag_count(argv, "--sglang-disable-decode-cuda-graph", 0)
        _assert_flag_count(argv, "--sglang-disable-cuda-graph", 0)
        _assert_flag_count(argv, "--custom-model-provider-path", 0)
    # Old frozen payloads did not bind the memory fraction in base_job_env.
    # Preserve their original argv (including the earlier 0.7 setting).
    if "TT_SGLANG_MEM_FRACTION_STATIC" in values:
        flag = "--sglang-mem-fraction-static"
        _assert_flag_count(argv, flag, 1)
        if _arg_values(argv, flag) != [values["TT_SGLANG_MEM_FRACTION_STATIC"]]:
            raise LaunchError(f"canonical argv requires {flag} to match the frozen memory fraction")
    flag = "--tt-generation-diagnostics-dir"
    enabled = values.get("TT_GENERATION_DIAGNOSTICS") == "1"
    _assert_flag_count(argv, flag, int(enabled))
    if enabled:
        expected = str(Path(values["RUN_DIR"]) / "diagnostics" / "generation")
        if (values.get("TT_GENERATION_DIAGNOSTICS_DIR") != expected
                or _arg_values(argv, flag) != [expected]):
            raise LaunchError(f"canonical argv requires {flag}={expected}")
    elif "TT_GENERATION_DIAGNOSTICS_DIR" in values:
        raise LaunchError("TT_GENERATION_DIAGNOSTICS_DIR requires the enabled diagnostic trial")


def _validate_qwen38_training_options(values: Mapping[str, str]) -> None:
    if values.get("MODEL_ID") != "qwen38_27b":
        return
    _qwen38_renderer_style(values, "qwen38_xhigh")
    _validate_qwen_parallel_resources(values)
    tp = values.get("TENSOR_MODEL_PARALLEL_SIZE", "2")
    rollout_gpus = values.get("ROLLOUT_NUM_GPUS_PER_ENGINE", "2")
    sequence_parallel = "False" if tp == "1" else "True"
    if values.get("SEQUENCE_PARALLEL_ENABLED", "True") != sequence_parallel:
        raise LaunchError(
            "Qwen3.8-27B SEQUENCE_PARALLEL_ENABLED must be "
            f"{sequence_parallel} for TENSOR_MODEL_PARALLEL_SIZE={tp}"
        )
    targets = tuple(values.get("LORA_TARGET_MODULES", " ".join(QWEN38_BASE_LORA_TARGETS)).split())
    if targets not in {QWEN38_BASE_LORA_TARGETS, QWEN38_GDN_LORA_TARGETS}:
        raise LaunchError("Qwen3.8-27B LORA_TARGET_MODULES must be the four base targets, optionally followed by in_proj out_proj")
    if targets == QWEN38_GDN_LORA_TARGETS and values.get("LORA_ENABLED", "").lower() != "true":
        raise LaunchError("Qwen3.8-27B GDN targets require LORA_ENABLED=True")
    if (values.get("TT_GPU_PHASED_VERIFIER", "").lower() == "true"
            and (tp not in {"2", "4"} or rollout_gpus not in {"2", "4"})):
        raise LaunchError("Qwen3.8-27B GPU phased verifier requires training TP2 or TP4 and two or four GPUs per rollout engine")


def _assert_qwen38_model_argv(
    argv: Sequence[str], *, values: Mapping[str, str]
) -> None:
    if values.get("MODEL_ID") != "qwen38_27b":
        return
    _validate_qwen38_training_options(values)
    context = values.get("TT_CONTEXT_WINDOW", "32768")
    # Older frozen 32k payloads lack an explicit serving window. New launches
    # bind both backends to the configured context, without a length whitelist.
    explicit_context = context != "32768" or bool(_arg_values(argv, "--sglang-context-length"))
    if explicit_context:
        _validate_qwen_budget(values)
    expected = {
        "--actor-num-nodes": "1",
        "--actor-num-gpus-per-node": values.get("ACTOR_NUM_GPUS_PER_NODE", "8"),
        "--rollout-num-gpus-per-engine": values.get("ROLLOUT_NUM_GPUS_PER_ENGINE", "2"),
        "--tensor-model-parallel-size": values.get("TENSOR_MODEL_PARALLEL_SIZE", "2"),
        "--pipeline-model-parallel-size": "1",
        "--context-parallel-size": "1",
        "--expert-model-parallel-size": "1",
        "--expert-tensor-parallel-size": "1",
        "--seq-length": context,
        "--mtp-num-layers": "0",
        "--log-probs-chunk-size": values.get("TT_LOG_PROBS_CHUNK_SIZE", "2048"),
        "--custom-model-provider-path": QWEN38_27B_PROVIDER_PATH,
    }
    if explicit_context:
        expected.update({
            "--sglang-context-length": context,
            "--tt-context-window": context,
            "--rollout-max-response-len": values["ROLLOUT_MAX_RESPONSE_LEN"],
            "--tt-phase1-max-tokens": values["TT_PHASE1_MAX_TOKENS"],
        })
    if "TT_REASONING_EFFORT" in values:
        expected["--tt-renderer-style"] = _qwen38_renderer_style(values, "qwen38_xhigh")
    if tuple(values.get("LORA_TARGET_MODULES", "").split()) == QWEN38_GDN_LORA_TARGETS:
        _assert_flag_count(argv, "--lora-target-modules", 1)
        _assert_flag_count(argv, "--use-lora", 1)
        start = argv.index("--lora-target-modules") + 1
        end = next((i for i in range(start, len(argv)) if argv[i].startswith("--")), len(argv))
        if tuple(argv[start:end]) != QWEN38_GDN_LORA_TARGETS:
            raise LaunchError("Qwen3.8-27B --lora-target-modules does not match the GDN target contract")
    for flag, expected_value in expected.items():
        if _arg_values(argv, flag) != [expected_value]:
            raise LaunchError(f"Qwen3.8-27B requires {flag}={expected_value}")
    _assert_flag_count(argv, "--bf16", 1)
    _assert_flag_count(argv, "--fp16", 0)
    _assert_flag_count(
        argv, "--sequence-parallel",
        0 if values.get("TENSOR_MODEL_PARALLEL_SIZE", "2") == "1" else 1,
    )
    expected_actor_env = (
        QWEN38_ACCEPTANCE_TRAIN_ENV_VARS_JSON
        if values.get("TT_TRAINING_ACCEPTANCE") == "1"
        else QWEN38_TRAIN_ENV_VARS_JSON
    )
    if _arg_values(argv, "--train-env-vars") != [expected_actor_env]:
        raise LaunchError(
            "Qwen3.8-27B requires its isolated IPC private-pool actor environment"
        )
    if values.get("TT_TRAINING_ACCEPTANCE") == "1":
        _assert_flag_count(argv, "--sglang-enable-metrics", 1)
    # Opt in only for new trials. Payloads without this setting retain their
    # original parser defaults; never silently change sampling during resume.
    sampling = values.get("TT_SAMPLING_PROFILE")
    if sampling is not None:
        if sampling != "qwen38_thinking":
            raise LaunchError("unsupported Qwen3.8-27B TT_SAMPLING_PROFILE")
        for flag, value in (
            ("--rollout-temperature", "1.0"),
            ("--rollout-top-p", "0.95"),
            ("--rollout-top-k", "20"),
        ):
            if _arg_values(argv, flag) != [value]:
                raise LaunchError(f"TT_SAMPLING_PROFILE=qwen38_thinking requires {flag}={value}")
    elif _arg_values(argv, "--rollout-top-p") or _arg_values(argv, "--rollout-top-k"):
        raise LaunchError("Qwen3.8-27B must preserve the canonical sampling contract")


def _profiling_argv_values(values: Mapping[str, str]) -> dict[str, list[str]]:
    """Native profiling controls; inactive defaults add no training arguments."""
    result = {}
    for key in ("USE_PYTORCH_PROFILER", "PYTORCH_PROFILER_COLLECT_SHAPES",
                "PYTORCH_PROFILER_COLLECT_CALLSTACK"):
        if key in values and _canonical_bool_value(values, key):
            result["--" + key.lower().replace("_", "-")] = []
    steps = {}
    for key, native_default in (("PROFILE_STEP_START", 10), ("PROFILE_STEP_END", 12)):
        value = values.get(key, "")
        if value:
            if re.fullmatch(r"0|[1-9][0-9]*", value) is None:
                raise LaunchError(f"{key} must be a non-negative integer")
            result["--" + key.lower().replace("_", "-")] = [value]
        steps[key] = int(value) if value else native_default
    if steps["PROFILE_STEP_END"] <= steps["PROFILE_STEP_START"]:
        raise LaunchError("PROFILE_STEP_END must be greater than PROFILE_STEP_START")
    ranks = values.get("PROFILE_RANKS", "").split()
    if ranks:
        if any(re.fullmatch(r"0|[1-9][0-9]*", r) is None for r in ranks) or len(set(ranks)) != len(ranks):
            raise LaunchError("PROFILE_RANKS must contain distinct non-negative integers")
        result["--profile-ranks"] = ranks
    directory = values.get("TENSORBOARD_DIR", "")
    if directory:
        result["--tensorboard-dir"] = [directory]
    if values.get("USE_PYTORCH_PROFILER") == "True" and not directory:
        raise LaunchError("USE_PYTORCH_PROFILER requires TENSORBOARD_DIR for native trace output")
    return result


def _assert_canonical_argv(argv: Sequence[str], *, values: Mapping[str, str]) -> None:
    # Old frozen payloads did not bind these controls; do not rewrite them.
    if "USE_PYTORCH_PROFILER" in values:
        expected_profile = _profiling_argv_values(values)
        for key in PROFILING_OVERRIDE_KEYS:
            flag = "--" + key.lower().replace("_", "-")
            _assert_flag_count(argv, flag, int(flag in expected_profile))
            if flag in expected_profile:
                index = next(i for i, token in enumerate(argv) if token.split("=", 1)[0] == flag)
                actual = argv[index].split("=", 1)[1:] if "=" in argv[index] else []
                for token in argv[index + 1:]:
                    if token.startswith("--"):
                        break
                    actual.append(token)
                if actual != expected_profile[flag]:
                    raise LaunchError(f"{flag} must match frozen {key}")
    for key, flag in (
        ("LOAD_DEBUG_ROLLOUT_DATA", "--load-debug-rollout-data"),
        ("SAVE_DEBUG_ROLLOUT_DATA", "--save-debug-rollout-data"),
        ("SAVE_DEBUG_TRAIN_DATA", "--save-debug-train-data"),
    ):
        if key in values:
            _assert_flag_count(argv, flag, int(bool(values[key])))
            if values[key] and _arg_values(argv, flag) != [values[key]]:
                raise LaunchError(f"{flag} does not match {key}")
    if "REPORT_DEBUG_MEMORY_SNAPSHOTS" in values:
        _assert_flag_count(argv, "--report-debug-memory-snapshots",
                           int(_canonical_bool_value(values, "REPORT_DEBUG_MEMORY_SNAPSHOTS")))
    if values.get("SAVE_INTERVAL") == "none":
        _assert_flag_count(argv, "--save-interval", 0)
        if values.get("TT_CHECKPOINT_ENABLED") == "1":
            raise LaunchError("SAVE_INTERVAL=none cannot enable TT checkpoints")
    for flag in (
        "--tt-parent-selector",
        "--num-rollout",
        "--num-steps-per-rollout",
        "--rollout-batch-size",
        "--n-samples-per-prompt",
        "--over-sampling-batch-size",
    ):
        _assert_flag_count(argv, flag, 1)
    parent_selector = values.get("TT_PARENT_SELECTOR")
    normalization = values.get("TT_PUCT_NORMALIZATION")
    _assert_flag_count(argv, "--tt-puct-normalization", int(normalization is not None))
    if normalization is not None and (
        parent_selector != "lc_puct" or normalization not in {"rank", "minmax"}
        or _arg_values(argv, "--tt-puct-normalization") != [normalization]
    ):
        raise LaunchError("LC-PUCT normalization does not match the method profile")
    if "TT_ALLOCATION_LAMBDA_POLICY_JSON" in values:
        try:
            policy = parse_lambda_policy_json(values["TT_ALLOCATION_LAMBDA_POLICY_JSON"])
            context = LambdaContext(rollout_id=0, total_rollouts=int(values["NUM_ROLLOUT"]))
            resolve_lambda(policy, context)
        except ValueError as exc:
            message = str(exc)
            if values["NUM_ROLLOUT"] == "1":
                message += (
                    ". To check one step with the full schedule, use "
                    "--purpose full --save-interval 1 --checkpoint-stop-after 1"
                )
            raise LaunchError(message) from exc
    if parent_selector == "lc_puct":
        for flag in ("--tt-puct-c", "--tt-allocation-type", "--tt-allocation-lambda-policy-json"):
            _assert_flag_count(argv, flag, 1)
        for flag in ("--tt-dft-r-target", "--tt-dft-frontier-prior-c",
                     "--tt-lc-lambda"):
            _assert_flag_count(argv, flag, 0)
    elif parent_selector in PUCT_PARENT_SELECTORS:
        _assert_flag_count(argv, "--tt-puct-c", 1)
        for flag in (
            "--tt-dft-r-target",
            "--tt-dft-frontier-prior-c",
            "--tt-allocation-type",
            "--tt-lc-lambda",
            "--tt-allocation-lambda-policy-json",
        ):
            _assert_flag_count(argv, flag, 0)
    elif parent_selector == "dft":
        _assert_flag_count(argv, "--tt-puct-c", 0)
        for flag in (
            "--tt-dft-r-target",
            "--tt-dft-frontier-prior-c",
            "--tt-allocation-type",
        ):
            _assert_flag_count(argv, flag, 1)
        _assert_flag_count(
            argv,
            "--tt-lc-lambda",
            1 if "TT_LC_LAMBDA" in values else 0,
        )
        _assert_flag_count(
            argv,
            "--tt-allocation-lambda-policy-json",
            1 if "TT_ALLOCATION_LAMBDA_POLICY_JSON" in values else 0,
        )
    else:
        raise LaunchError(
            f"unsupported resolved parent selector: {parent_selector!r}"
        )
    evidence_enabled = _evidence_enabled_from_values(values)
    checkpoint_enabled = values.get("TT_CHECKPOINT_ENABLED") == "1"
    if "TT_CHECKPOINT_ENABLED" in values and not checkpoint_enabled:
        raise LaunchError("TT_CHECKPOINT_ENABLED must be 1 when present")
    if checkpoint_enabled and not evidence_enabled:
        raise LaunchError("TT checkpoints require execution evidence v2")
    _assert_flag_count(argv, "--tt-checkpoint-enabled", int(checkpoint_enabled))
    for env_key, flag in (
        ("TT_RESUME_CHECKPOINT", "--tt-resume-checkpoint"),
        ("TT_CHECKPOINT_STOP_AFTER", "--tt-checkpoint-stop-after"),
    ):
        _assert_flag_count(argv, flag, int(env_key in values))
        if env_key in values and (
            not checkpoint_enabled or not values[env_key] or _arg_values(argv, flag) != [values[env_key]]
        ):
            raise LaunchError(f"checkpoint argv/environment mismatch: {env_key}")
    if checkpoint_enabled:
        _assert_flag_count(argv, "--save-interval", 1)
        if _arg_values(argv, "--save-interval") != [values["SAVE_INTERVAL"]]:
            raise LaunchError("checkpoint SAVE_INTERVAL does not match argv")
    _assert_flag_count(argv, "--tt-batch-audit-enabled", 0)
    _assert_flag_count(
        argv,
        "--tt-execution-evidence-v2-enabled",
        int(evidence_enabled),
    )
    _assert_flag_count(argv, "--partial-rollout", 0)
    _assert_flag_count(argv, "--wandb-key", 0)
    if _arg_values(argv, "--tt-parent-selector") != [values["TT_PARENT_SELECTOR"]]:
        raise LaunchError("canonical argv parent selector does not match the method profile")
    expected_values = {
        "--num-rollout": values["NUM_ROLLOUT"],
        "--num-steps-per-rollout": values["NUM_STEPS_PER_ROLLOUT"],
        "--rollout-batch-size": values["TT_GROUPS_PER_BATCH"],
        "--n-samples-per-prompt": values["TT_GROUP_SIZE"],
        "--over-sampling-batch-size": values["TT_OVER_SAMPLING_BATCH_SIZE"],
    }
    if parent_selector == "lc_puct":
        expected_values.update({
            "--tt-puct-c": values["TT_PUCT_C"],
            "--tt-allocation-type": values["TT_ALLOCATION_TYPE"],
            "--tt-allocation-lambda-policy-json": values["TT_ALLOCATION_LAMBDA_POLICY_JSON"],
        })
    elif parent_selector in PUCT_PARENT_SELECTORS:
        expected_values["--tt-puct-c"] = values["TT_PUCT_C"]
    else:
        expected_values.update(
            {
                "--tt-dft-r-target": values["TT_DFT_R_TARGET"],
                "--tt-dft-frontier-prior-c": values[
                    "TT_DFT_FRONTIER_PRIOR_C"
                ],
                "--tt-allocation-type": values["TT_ALLOCATION_TYPE"],
            }
        )
        if "TT_LC_LAMBDA" in values:
            expected_values["--tt-lc-lambda"] = values["TT_LC_LAMBDA"]
        if "TT_ALLOCATION_LAMBDA_POLICY_JSON" in values:
            expected_values["--tt-allocation-lambda-policy-json"] = values[
                "TT_ALLOCATION_LAMBDA_POLICY_JSON"
            ]
    _assert_flag_count(argv, "--tt-lineage-weighting", int("TT_LINEAGE_WEIGHTING" in values))
    if "TT_LINEAGE_WEIGHTING" in values:
        expected_values["--tt-lineage-weighting"] = values["TT_LINEAGE_WEIGHTING"]
    for flag, expected in expected_values.items():
        if _arg_values(argv, flag) != [expected]:
            raise LaunchError(f"canonical argv requires {flag}={expected}")
    if any(
        _is_forbidden_selector_token(token)
        and token.split("=", 1)[0] not in METHOD_OWNED_RAW_FLAGS
        for token in argv
    ):
        raise LaunchError("canonical argv contains a legacy selector flag")
    _assert_gpu_phased_verifier_argv(argv, values=values)
    _assert_qwen38_model_argv(argv, values=values)
    _assert_qwen_trial_argv(argv, values=values)
    # Bind all concrete model argv, including newly configured TP sizes.
    # Sparse historical contract-only compilers have no model/TP arguments.
    if (values.get("MODEL_ID") == "qwen3_8b"
            and (_arg_values(argv, "--tensor-model-parallel-size")
                 or values.get("TENSOR_MODEL_PARALLEL_SIZE") == "1"
                 or values.get("ROLLOUT_NUM_GPUS_PER_ENGINE", "1") != "1")):
        _validate_qwen3_training_options(values)
        for flag, key, default in (
            ("--tensor-model-parallel-size", "TENSOR_MODEL_PARALLEL_SIZE", "2"),
            ("--rollout-num-gpus-per-engine", "ROLLOUT_NUM_GPUS_PER_ENGINE", "1"),
        ):
            if _arg_values(argv, flag) != [values.get(key, default)]:
                raise LaunchError(f"Qwen3-8B requires {flag} to match {key}")
        _assert_flag_count(
            argv, "--sequence-parallel",
            int(values.get("SEQUENCE_PARALLEL_ENABLED", "False" if values.get("TENSOR_MODEL_PARALLEL_SIZE") == "1" else "True") == "True"),
        )


def _validate_required_task_values(values: Mapping[str, str]) -> None:
    missing = sorted(
        key for key in REQUIRED_TASK_PROFILE_KEYS if key not in values or (not values[key] and key != "WANDB_ENTITY")
    )
    if missing:
        raise LaunchError(
            "canonical task profile missing required key(s): " + ", ".join(missing)
        )

    for token in values.get("LORA_TARGET_MODULES", "").split():
        if token.startswith("--"):
            raise LaunchError(
                f"LORA_TARGET_MODULES accepts module names, not command options: {token}"
            )

    if values["TT_RECOMPUTE_GRANULARITY"] == "full":
        missing_recompute = {key for key in ("TT_RECOMPUTE_METHOD", "TT_RECOMPUTE_NUM_LAYERS") if not values.get(key)}
        if missing_recompute:
            raise LaunchError("full recompute requires explicit task profile fields: "
                              + ", ".join(sorted(missing_recompute)))
    try:
        num_steps_per_rollout = int(values["NUM_STEPS_PER_ROLLOUT"])
    except ValueError as exc:
        raise LaunchError(
            "task value NUM_STEPS_PER_ROLLOUT must be an integer"
        ) from exc
    if num_steps_per_rollout <= 0:
        raise LaunchError("task value NUM_STEPS_PER_ROLLOUT must be > 0")


def _resolve_task_config_path(root: Path, values: Mapping[str, str]) -> Path:
    raw_path = Path(values["TASK_CONFIG_PATH"])
    if raw_path.is_absolute() or ".." in raw_path.parts:
        raise LaunchError("TASK_CONFIG_PATH must be a repository-relative path without '..'")
    unresolved = root / raw_path
    if unresolved.is_symlink():
        raise LaunchError("TASK_CONFIG_PATH must not be a symlink")
    resolved = unresolved.resolve()
    expected_parent = (root / "openevolve_adapted/examples" / values["TASK"] / "configs").resolve()
    if resolved.parent != expected_parent:
        raise LaunchError(
            "TASK_CONFIG_PATH must be inside "
            f"openevolve_adapted/examples/{values['TASK']}/configs"
        )
    if not resolved.is_file():
        raise LaunchError(f"TASK_CONFIG_PATH does not exist: {resolved}")
    return resolved


def _task_contract(root: Path, values: Mapping[str, str]) -> dict[str, str]:
    path = _resolve_task_config_path(root, values)
    config = load_unique_yaml(path.read_text())
    if not isinstance(config, dict):
        raise LaunchError("task YAML must be a mapping")
    duplicates = [key for key, section in (
        ("random_seed", config),
        ("database.random_seed", config.get("database", {})),
        ("evaluator.parallel_evaluations", config.get("evaluator", {})),
    ) if isinstance(section, dict) and key.rsplit(".", 1)[-1] in section]
    if duplicates:
        raise LaunchError("task YAML duplicates experiment-owned settings: " + ", ".join(duplicates)
                          + "; configure SEED and TT_MAX_CONCURRENT_EVALS in the experiment YAML")
    return {
        "task": values["TASK"],
        "experiment_short_name": values["EXPERIMENT_SHORT_NAME"],
        "config_path": str(path),
        "config_relative_path": path.relative_to(root.resolve()).as_posix(),
        "config_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
    }


def _load_bound_model_profile(
    root: Path,
    model_id: str,
) -> tuple[Path, ModelProfile, dict[str, Any]]:
    profile_path = root / "configs/models" / f"{model_id}.yaml"
    try:
        resolved_path, profile = load_model_profile(
            profile_path,
            repository_root=root,
            expected_model_id=model_id,
        )
    except ModelProfileError as exc:
        raise LaunchError(str(exc)) from exc
    return resolved_path, profile, model_contract(resolved_path, profile, repository_root=root)


def _resolve_config(
    root: Path,
    config: Path,
    *,
    purpose: str,
    run_label: str,
    run_timestamp_utc: str,
    launch_run_id: str,
    overrides: Mapping[str, str],
    source_env: Mapping[str, str],
    expansion_env: Mapping[str, str],
    method_profile: MethodProfile,
    method_profile_path: Path,
    gpu_phased_verifier_mode: str,
) -> tuple[
    dict[str, str],
    dict[str, str],
    dict[str, int],
    RegisteredExperimentProfile,
    dict[str, Any] | None,
]:
    try:
        registered = resolve_registered_experiment_profile(
            config,
            repository_root=root,
        )
    except ExperimentProfileError as exc:
        raise LaunchError(str(exc)) from exc
    actual = registered.config_path
    try:
        rendered = render_config_values(
            actual,
            expansion_env=expansion_env,
            allowed_variables=frozenset(expansion_env),
        )
    except (OSError, RuntimeError, ValueError) as exc:
        raise LaunchError(f"failed to resolve canonical task profile: {exc}") from exc
    values = dict(rendered)
    _validate_required_task_values(values)
    try:
        validate_registered_profile_values(registered, values)
    except ExperimentProfileError as exc:
        raise LaunchError(str(exc)) from exc
    configured_rollouts = configured_full_num_rollout(values)
    sources = {
        key: f"task_profile:{actual.relative_to(root).as_posix()}" for key in values
    }
    task_owned_method_keys = sorted(METHOD_OWNED_ENV_KEYS.intersection(values))
    if task_owned_method_keys:
        raise LaunchError(
            "task profile cannot define method-owned key(s): "
            + ", ".join(task_owned_method_keys)
        )

    if method_profile.is_puct:
        method_values = {
            "TT_PARENT_SELECTOR": method_profile.runtime_parent_selector,
            "TT_PUCT_C": str(method_profile.quality.puct_c),
        }
        if method_profile.allocation.type == "max":
            method_values.update({
                "TT_PUCT_NORMALIZATION": method_profile.quality.normalization,
                "TT_ALLOCATION_TYPE": "max",
                "TT_ALLOCATION_LAMBDA_POLICY_JSON": json.dumps(
                    dict(method_profile.allocation.lambda_policy),
                    sort_keys=True, separators=(",", ":"),
                ),
            })
    else:
        method_values = {
            "TT_PARENT_SELECTOR": method_profile.runtime_parent_selector,
            "TT_DFT_R_TARGET": str(method_profile.quality.r_target),
            "TT_DFT_FRONTIER_PRIOR_C": str(
                method_profile.quality.frontier_prior_c
            ),
            "TT_ALLOCATION_TYPE": method_profile.allocation.type,
        }
        if method_profile.allocation.lambda_policy is not None:
            method_values["TT_ALLOCATION_LAMBDA_POLICY_JSON"] = json.dumps(
                dict(method_profile.allocation.lambda_policy),
                ensure_ascii=True,
                allow_nan=False,
                sort_keys=True,
                separators=(",", ":"),
            )
    if method_profile.allocation.type == "max" and method_profile.allocation.lineage_weighting != "inverse_depth":
        method_values["TT_LINEAGE_WEIGHTING"] = method_profile.allocation.lineage_weighting
    for key, value in method_values.items():
        if key in values:
            raise LaunchError(f"task profile cannot define method-owned key {key}")
        values[key] = value
        sources[key] = f"method_profile:{method_profile_path.relative_to(root).as_posix()}"

    _canonical_bool_value(values, "TT_EVIDENCE_ENABLED")
    purpose_profile = None
    if purpose == "smoke":
        try:
            purpose_profile = load_smoke_profile(
                root, model_id=registered.model_id,
                gpu_phased=(registered.spec.family == "gpu_mode" and gpu_phased_verifier_mode != "off"),
                is_puct=(method_profile.is_puct and method_profile.allocation.type != "max"),
            )
        except (OSError, TypeError, ValueError) as exc:
            raise LaunchError(f"invalid smoke purpose YAML: {exc}") from exc
        for key, value in purpose_profile["values"].items():
            values[key] = value
            sources[key] = f"purpose_profile:{SMOKE_PROFILE_PATH}"
    else:
        values["NUM_ROLLOUT"] = str(configured_rollouts)
    values["RUN_SUFFIX"] = (
        f"_{purpose}_{method_profile.method_id}_{run_label}_"
        f"{run_timestamp_utc}_{launch_run_id[:8]}"
    )
    sources["RUN_SUFFIX"] = "resolved_run_identity"

    # Runtime retirement applies to fresh resolves, not an ambient environment
    # toggle or a silent rewrite of a checkpoint's frozen origin payload.
    if values.get("MODEL_ID") == "qwen3_8b":
        values["TT_BRIDGE060_RUNTIME"] = "1"
        sources["TT_BRIDGE060_RUNTIME"] = "canonical_runtime:bridge060"

    ahc_path_overrides = ()
    if registered.spec.runtime_contract_id == "ahc_ale_v1":
        ahc_path_overrides = ("AHC_ENV_DIR", "AHC_PYTHON", "AHC_CACHE_DIR", "AHC_GXX12_COMPILER")
        for key in ahc_path_overrides:
            if source_env.get(key):
                values[key] = source_env[key]
                sources[key] = f"environment:{key}"
        if "AHC_CACHE_DIR" not in values and source_env.get("ALE_BENCH_CACHE"):
            values["AHC_CACHE_DIR"] = source_env["ALE_BENCH_CACHE"]
            sources["AHC_CACHE_DIR"] = "environment:ALE_BENCH_CACHE"

    for key, value in overrides.items():
        qwen38_override = (
            values.get("MODEL_ID") == "qwen38_27b"
            and key in (QWEN_BUDGET_OVERRIDE_KEYS | QWEN38_TRAINING_OVERRIDE_KEYS
                        | QWEN_TRIAL_OVERRIDE_KEYS)
        )
        qwen3_override = (
            values.get("MODEL_ID") == "qwen3_8b"
            and key in QWEN_BUDGET_OVERRIDE_KEYS | QWEN3_TRAINING_OVERRIDE_KEYS | QWEN_TRIAL_OVERRIDE_KEYS
        )
        # A replay or inference-only run can select a finite horizon without
        # editing the formal YAML. Ordinary training/smoke defaults are unchanged.
        replay_horizon_override = (
            key == "NUM_ROLLOUT" and purpose == "full"
            and (
                bool(overrides.get("LOAD_DEBUG_ROLLOUT_DATA", values.get("LOAD_DEBUG_ROLLOUT_DATA")))
                or overrides.get("IS_TRAINING", values.get("IS_TRAINING")) == "False"
            )
        )
        if key not in CLI_OVERRIDE_ALLOWLIST and not (
            qwen38_override or qwen3_override or replay_horizon_override or key in ahc_path_overrides
        ):
            raise LaunchError(f"CLI override is not allowed for {key}")
        values[key] = value
        sources[key] = "cli_override"
    _canonical_bool_value(values, "IS_TRAINING")
    _canonical_bool_value(values, "SEQUENCE_PARALLEL_ENABLED")
    _positive_parallel_int(values["NUM_ROLLOUT"], "NUM_ROLLOUT")
    _validate_qwen_trial_options(values)
    _validate_qwen_budget(values)
    phased_enabled, phased_source = _resolve_gpu_phased_verifier(
        registered,
        values,
        purpose=purpose,
        requested_mode=gpu_phased_verifier_mode,
    )
    # Keep the explicit False value while compiling so launch-script consumers
    # can remain strict.  Disabled launches remove it before serialization to
    # preserve the execution_payload_v3/spec-v3 object and hashes.
    values["TT_GPU_PHASED_VERIFIER"] = "True" if phased_enabled else "False"
    sources["TT_GPU_PHASED_VERIFIER"] = phased_source
    _validate_qwen3_training_options(values)
    _validate_qwen38_training_options(values)
    if phased_enabled:
        gpu_count = values["ACTOR_NUM_GPUS_PER_NODE"]
        # Mirror the existing Qwen3.8 runtime limit before allocating a job.
        # This is fresh resolution only; frozen checkpoint argv stay untouched.
        if registered.model_id == "qwen38_27b" and gpu_count != "8":
            raise LaunchError(
                "Qwen3.8-27B GPU phased verifier requires "
                f"ACTOR_NUM_GPUS_PER_NODE=8; got {gpu_count!r}"
            )
        _gpu_phased_resources(values)
        # These are aliases and backend implementation requirements, not a
        # second allocation policy. Never overwrite an explicitly different value.
        for key, value in {"NUM_GPUS_PER_NODE": gpu_count, "ROLLOUT_NUM_GPUS": gpu_count,
                           "SLIME_SCRIPT_EXTERNAL_RAY": "0"}.items():
            if key in values and values[key] != value:
                raise LaunchError(f"gpu phased verifier requires {key}={value}; got {values[key]!r}")
            values[key] = value
            sources[key] = "resolved_derivation:gpu_phased_topology"
        if values["SLIME_PG_CPU_PER_BUNDLE"] != "3.0":
            raise LaunchError("gpu phased verifier requires SLIME_PG_CPU_PER_BUNDLE=3.0")
    _validate_registered_runtime_values(
        registered,
        values,
        phased_enabled=phased_enabled,
    )

    raw_buckets = ("ROLLOUT_SLIME_ARGS", "OPTIMIZER_SLIME_ARGS", "EXTRA_SLIME_ARGS")
    validated_raw = {}
    for bucket in raw_buckets:
        tokens = _validate_raw_flags(_tokenize_raw(values.get(bucket, ""), bucket=bucket), bucket=bucket)
        validated_raw[bucket] = tokens
        values[bucket] = " ".join(tokens)
    extra_tokens = validated_raw["EXTRA_SLIME_ARGS"]

    optimize_modes = _arg_values(extra_tokens, "--tt-optimize-mode")
    if optimize_modes != [registered.spec.optimize_mode]:
        raise LaunchError(
            "registered experiment optimize mode mismatch: "
            f"{optimize_modes!r} != {[registered.spec.optimize_mode]!r}"
        )
    target_metrics = _arg_values(extra_tokens, "--tt-target-metric")
    if target_metrics != [registered.spec.target_metric]:
        raise LaunchError(
            "registered experiment target metric mismatch: "
            f"{target_metrics!r} != {[registered.spec.target_metric]!r}"
        )

    sampling_keys = {
        "parent_count": "TT_GROUPS_PER_BATCH",
        "samples_per_parent": "TT_GROUP_SIZE",
        "over_sampling_batch_size": "TT_OVER_SAMPLING_BATCH_SIZE",
    }
    sampling: dict[str, int] = {}
    for field, key in sampling_keys.items():
        raw_value = values.get(key)
        try:
            parsed = int(raw_value) if raw_value is not None else 0
        except ValueError as exc:
            raise LaunchError(f"task sampling value {key} must be an integer") from exc
        if parsed <= 0:
            raise LaunchError(f"task sampling value {key} must be > 0")
        sampling[field] = parsed
    _validate_required_task_values(values)
    try:
        profile_relative = actual.relative_to((root / "configs").resolve())
    except ValueError as exc:
        raise LaunchError("experiment profile must be inside configs/") from exc
    if len(profile_relative.parts) != 3:
        raise LaunchError("experiment profile must have configs/<family>/<model_id>/<profile>.yaml shape")
    if profile_relative.parts[1] != values["MODEL_ID"]:
        raise LaunchError(
            "MODEL_ID must equal the experiment profile model directory: "
            f"{values['MODEL_ID']!r} != {profile_relative.parts[1]!r}"
        )
    _resolve_task_config_path(root, values)
    if (
        not method_profile.is_puct
        and sampling["samples_per_parent"] != method_profile.quality.r_target
    ):
        raise LaunchError(
            "canonical DFT requires independently configured sampling samples_per_parent "
            "to equal method quality.r_target"
        )
    return values, sources, sampling, registered, purpose_profile


def _validate_registered_runtime_values(
    registered: RegisteredExperimentProfile,
    values: Mapping[str, str],
    *,
    phased_enabled: bool,
) -> None:
    configured_gpu_keys = GPU_RUNTIME_OVERRIDE_KEYS.intersection(values)
    if registered.spec.runtime_contract_id != "gpu_h200_local_v1":
        if configured_gpu_keys:
            raise LaunchError(
                "GPU verifier runtime overrides are only valid for gpu_mode profiles"
            )
        return

    if phased_enabled:
        if configured_gpu_keys:
            raise LaunchError(
                "gpu phased verifier forbids legacy GPU verifier CUDA overrides"
            )
        return

    cuda_devices = values.get("TT_GPU_VERIFIER_CUDA_VISIBLE_DEVICES", "").strip()
    shared_raw = values.get("TT_GPU_VERIFIER_ALLOW_SHARED_CUDA", "").strip().lower()
    if shared_raw not in {"", "0", "1", "false", "true"}:
        raise LaunchError(
            "TT_GPU_VERIFIER_ALLOW_SHARED_CUDA must be one of 1/0/true/false"
        )
    shared = shared_raw in {"1", "true"}
    if bool(cuda_devices) == shared:
        raise LaunchError(
            "gpu_mode local verifier requires exactly one of "
            "TT_GPU_VERIFIER_CUDA_VISIBLE_DEVICES or "
            "TT_GPU_VERIFIER_ALLOW_SHARED_CUDA=1"
        )


def _derived_values(
    root: Path,
    values: dict[str, str],
    *,
    task: Mapping[str, str],
    model: ModelProfile,
    experiment: RegisteredExperimentProfile,
    site_data_root: Path,
) -> dict[str, str]:
    model_id = values.get("MODEL_ID")
    experiment_short_name = values.get("EXPERIMENT_SHORT_NAME")
    is_training = values.get("IS_TRAINING")
    reward_suffix = ""
    initial_program_postfix = values.get("INITIAL_PROGRAM_POSTFIX", "")
    postfix = (
        f"_seed{values['SEED']}{initial_program_postfix}"
        f"{values.get('NOTE', '')}{values['RUN_SUFFIX']}"
    )
    run_name = f"{model_id}_tr{is_training}_{experiment_short_name}{reward_suffix}{postfix}"
    save_path = Path(values["SAVE_PATH"])
    run_dir = save_path / run_name
    model_script = (root / model.model_script_path).resolve()
    task_root = root / "openevolve_adapted/examples" / values["TASK"]
    initial_program_dir = (task_root / "initial_programs").resolve()
    initial_program_suffix = ".cpp" if experiment.spec.family == "ahc" else ".py"
    initial_program = (
        initial_program_dir / f"initial_program{initial_program_postfix}{initial_program_suffix}"
    ).resolve()
    if initial_program.parent != initial_program_dir:
        raise LaunchError(
            "INITIAL_PROGRAM_POSTFIX must stay inside the task initial_programs directory"
        )
    evaluator_file = (task_root / "evaluators" / "evaluator_modular.py").resolve()
    for label, path in (("initial program", initial_program), ("evaluator", evaluator_file)):
        if not path.is_file():
            raise LaunchError(f"canonical {label} does not exist: {path}")
    result = {
        "EXPERIMENT_CONFIG": str(experiment.config_path),
        "RUN_NAME": run_name,
        "RUN_EXPERIMENT_NAME": experiment_short_name,
        "INITIAL_PROGRAM": str(initial_program),
        "EVALUATOR_FILE": str(evaluator_file),
        "CONFIG_YAML": task["config_path"],
        "MODEL_HUB_REPO_ID": model.hub_repo_id,
        "MODEL_LOCAL_ARTIFACT_NAME": model.local_artifact_name,
        "MODEL_SCRIPT_PATH": str(model_script),
        "MODEL_RENDERER_STYLE": _qwen38_renderer_style(values, model.renderer_style),
        "MODEL_SUPPORT_TIER": model.support_tier,
        "SAVE_SHM_DIR": str(save_path / "shm"),
        "CKPT_DIR": str(run_dir),
        "RECORD_PATH": str(run_dir / "records"),
        "RUN_DIR": str(run_dir),
        "WANDB_GROUP_NAME": _canonical_wandb_group_name(run_name),
    }
    if values.get("TT_GENERATION_DIAGNOSTICS") == "1":
        result["TT_GENERATION_DIAGNOSTICS_DIR"] = str(run_dir / "diagnostics" / "generation")
    if experiment.spec.runtime_contract_id == "ahc_ale_v1":
        ahc_env_dir = Path(values.get("AHC_ENV_DIR", save_path / "ahc_py311"))
        ahc_paths = {
            "AHC_ENV_DIR": ahc_env_dir,
            "AHC_PYTHON": Path(values.get("AHC_PYTHON", ahc_env_dir / "bin/python")),
            "AHC_CACHE_DIR": Path(values.get("AHC_CACHE_DIR", save_path / "ahc_cache")),
        }
        if "AHC_GXX12_COMPILER" in values:
            ahc_paths["AHC_GXX12_COMPILER"] = Path(values["AHC_GXX12_COMPILER"])
        for key, path in ahc_paths.items():
            if not path.is_absolute():
                raise LaunchError(f"{key} must be an absolute path")
            result[key] = str(path)
        result.update(
            {
                "ALE_BENCH_CACHE": result["AHC_CACHE_DIR"],
                "AHC_GXX12_SHIM_DIR": str(save_path / "ahc_bin"),
                "AHC_WORKER_TIMEOUT": "540",
            }
        )
        if model.model_id == "qwen38_27b" or values.get("TT_BRIDGE060_RUNTIME") == "1":
            result["AHC_EXECUTION_MODE"] = "local"
    elif experiment.spec.runtime_contract_id == "denoising_openproblems_v1":
        denoising_env_dir = site_data_root / "denoising_py311"
        result.update(
            {
                "DENOISING_ENV_DIR": str(denoising_env_dir),
                "DENOISING_PYTHON": str(denoising_env_dir / "bin/python"),
                "OPENPROBLEMS_CACHE_DIR": str(save_path / "openproblems_cache"),
            }
        )
    return result


def _apply_compiler_defaults(values: dict[str, str], sources: dict[str, str]) -> None:
    for key, value in COMPILER_DEFAULTS.items():
        if key not in values:
            values[key] = value
            sources[key] = "canonical_default"


def _gpu_phased_verifier_contract(
    registered: RegisteredExperimentProfile,
    values: Mapping[str, str],
    *,
    source: str,
    sampling: Mapping[str, int],
) -> dict[str, Any]:
    enabled = _canonical_bool_value(values, "TT_GPU_PHASED_VERIFIER")
    canary_payload_sha256 = (
        canonical_preflight_payload_sha256(
            problem_id=registered.spec.profile,
            target_id=values["TT_GPU_VERIFIER_TARGET"],
        )
        if registered.spec.family == "gpu_mode"
        else None
    )
    pool_size, resources = _gpu_phased_resources(values)
    return {
        "schema_version": GPU_PHASED_VERIFIER_SCHEMA_V2,
        "enabled": enabled,
        "source": source,
        "pool_size": pool_size,
        "resources": dict(resources),
        "timeouts_seconds": dict(GPU_PHASED_VERIFIER_TIMEOUTS_SECONDS),
        "sampling": dict(sampling),
        "canary_payload_sha256": canary_payload_sha256,
    }


def _compiler_environment(
    values: Mapping[str, str],
    derived: Mapping[str, str],
    source_env: Mapping[str, str],
) -> dict[str, str]:
    env = {
        key: source_env[key]
        for key in ("PATH", "HOME", "USER", "LANG", "LC_ALL", "SYSTEMROOT",
                    "SLIME_ENV_NAME", "SCRATCH_BASE", "MAMBA_ROOT_PREFIX", "DEPS_ROOT", "DISCOVERY_DATA_ROOT")
        if key in source_env
    }
    env.update(values)
    env.update(
        {
            "TT_LAUNCH_COMPILE_ONLY": "1",
            "SLIME_SCRIPT_EXTERNAL_RAY": "1",
        }
    )
    for key in LEGACY_SELECTOR_ENV:
        env.pop(key, None)
    env.pop("MODEL_ARGS_ROTARY_BASE", None)
    for secret in INHERITED_SECRET:
        env.pop(secret, None)
    return env


def compile_train_argv(
    root: Path,
    values: Mapping[str, str],
    derived: Mapping[str, str],
    *,
    source_env: Mapping[str, str],
) -> list[str]:
    launcher = root / "scripts/tt_train.sh"
    env = _compiler_environment(values, derived, source_env)
    command = [
        "bash",
        str(launcher),
        values["WANDB_PROJECT"],
        derived["RUN_NAME"],
        derived["INITIAL_PROGRAM"],
        derived["EVALUATOR_FILE"],
        derived["CONFIG_YAML"],
        values["SAVE_PATH"],
        values["IS_TRAINING"],
        values["REWARD_PROCESS_TYPE"],
        values["SEED"],
    ]
    try:
        result = subprocess.run(
            command,
            cwd=root,
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            check=False,
        )
    except FileNotFoundError as exc:
        raise LaunchError("bash is required to compile canonical train argv") from exc
    if result.returncode != 0:
        raise LaunchError(
            "canonical argv compiler failed:\n" + result.stderr.decode("utf-8", errors="replace")
        )
    raw_tokens = result.stdout.split(b"\0")
    try:
        marker_index = raw_tokens.index(b"TT_LAUNCH_ARGV_V1")
    except ValueError as exc:
        raise LaunchError("compiler output is missing the canonical argv marker") from exc
    raw_tokens = raw_tokens[marker_index + 1 :]
    if raw_tokens and raw_tokens[-1] == b"":
        raw_tokens.pop()
    argv = [token.decode("utf-8") for token in raw_tokens]
    expected_entrypoint = str((root / "train.py").resolve())
    if not argv or str(Path(argv[0]).resolve()) != expected_entrypoint:
        raise LaunchError("compiler did not return the frozen train.py entrypoint first")
    _assert_canonical_argv(argv, values=values)
    _assert_qwen_parallel_dimensions(argv, values=values)
    return argv


def _wandb_aliases(values: Mapping[str, str], argv: Sequence[str]) -> dict[str, str]:
    mapping = {
        "WANDB_ENTITY": "--wandb-team",
        "WANDB_PROJECT": "--wandb-project",
        "WANDB_GROUP": "--wandb-group",
    }
    result: dict[str, str] = {}
    for env_key, flag in mapping.items():
        flag_values = _arg_values(argv, flag)
        expected = values[env_key]
        if env_key == "WANDB_ENTITY" and not expected and not flag_values:
            result[env_key] = ""
            continue
        if len(flag_values) != 1:
            raise LaunchError(f"{flag} must appear exactly once")
        if flag_values[0] != expected:
            raise LaunchError(f"{env_key} must equal {flag}")
        result[env_key] = expected
    return result


def build_launch_artifacts(
    *,
    config: Path,
    method: Path,
    purpose: str,
    run_label: str,
    overrides: Mapping[str, str] | None = None,
    launch_run_id: str | None = None,
    run_timestamp_utc: str | None = None,
    source_env: Mapping[str, str] | None = None,
    compiler: Any = compile_train_argv,
    gpu_phased_verifier: str = "auto",
    checkpoint_stop_after: int | None = None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    if purpose not in {"smoke", "full"}:
        raise LaunchError("purpose must be smoke or full")
    if gpu_phased_verifier not in GPU_PHASED_VERIFIER_MODES:
        raise LaunchError("gpu_phased_verifier must be auto, on, or off")
    if not REPLICATE_RE.fullmatch(run_label):
        raise LaunchError("replicate must match rep[A-Z][A-Za-z0-9]{0,7}")
    source_env = dict(os.environ if source_env is None else source_env)
    try:
        assert_no_forbidden_selector_environment(source_env)
        expansion_env = {
            "USER": source_env.get("USER") or getpass.getuser(),
            "DISCOVERY_DATA_ROOT": site_paths(source_env)["DISCOVERY_DATA_ROOT"],
        }
    except (OSError, RuntimeError, ValueError) as exc:
        raise LaunchError(str(exc)) from exc
    root = repository_root().resolve()
    revision = repository_revision(root)
    try:
        method_profile_path, method_profile = load_method_profile(method, repository_root=root)
    except MethodProfileError as exc:
        raise LaunchError(str(exc)) from exc
    resolved_method = method_contract(method_profile_path, method_profile)
    resolved_launch_id = _parse_uuid4(launch_run_id)
    resolved_run_timestamp = _resolve_run_timestamp(run_timestamp_utc)
    values, sources, sampling, registered_experiment, purpose_profile = _resolve_config(
        root,
        config,
        purpose=purpose,
        run_label=run_label,
        run_timestamp_utc=resolved_run_timestamp,
        launch_run_id=resolved_launch_id,
        overrides=overrides or {},
        source_env=source_env,
        expansion_env=expansion_env,
        method_profile=method_profile,
        method_profile_path=method_profile_path,
        gpu_phased_verifier_mode=gpu_phased_verifier,
    )
    _apply_compiler_defaults(values, sources)
    _canonical_bool_value(values, "REPORT_DEBUG_MEMORY_SNAPSHOTS")
    _profiling_argv_values(values)
    if values["LOAD_DEBUG_ROLLOUT_DATA"]:
        _positive_parallel_int(values["NUM_ROLLOUT"], "NUM_ROLLOUT")
        if values["IS_TRAINING"] != "True":
            raise LaunchError("LOAD_DEBUG_ROLLOUT_DATA requires IS_TRAINING=True")
        if values.get("SAVE_INTERVAL", "5") != "none":
            raise LaunchError(
                "LOAD_DEBUG_ROLLOUT_DATA requires SAVE_INTERVAL=none: "
                "train-only replay has no generated search state to checkpoint"
            )
    resolved_task = _task_contract(root, values)
    try:
        validate_task_backend(Path(resolved_task["config_path"]),
                              require_cpu=resolved_task["task"] in CPU_TASK_FAMILIES)
    except (OSError, TypeError, ValueError) as exc:
        raise LaunchError(f"invalid task execution backend: {exc}") from exc
    try:
        cpu_pool_contract = bind_cpu_pool(root, values)
    except (OSError, TypeError, ValueError) as exc:
        raise LaunchError(f"invalid CPU pool profile: {exc}") from exc
    if cpu_pool_contract is not None:
        values[CPU_POOL_CONFIG_ENV] = cpu_pool_config_json(cpu_pool_contract)
        sources[CPU_POOL_CONFIG_ENV] = "resolved_cpu_pool_contract"
    model_profile_path, model_profile, resolved_model = _load_bound_model_profile(
        root, values["MODEL_ID"]
    )
    derived = _derived_values(
        root,
        values,
        task=resolved_task,
        model=model_profile,
        experiment=registered_experiment,
        site_data_root=Path(expansion_env["DISCOVERY_DATA_ROOT"]),
    )
    values.update(derived)
    model_source = f"model_profile:{model_profile_path.relative_to(root).as_posix()}"
    model_owned_keys = {
        "MODEL_HUB_REPO_ID",
        "MODEL_LOCAL_ARTIFACT_NAME",
        "MODEL_SCRIPT_PATH",
        "MODEL_RENDERER_STYLE",
        "MODEL_SUPPORT_TIER",
    }
    for key in derived:
        if key not in sources:
            sources[key] = model_source if key in model_owned_keys else "resolved_derivation"
    if "TT_REASONING_EFFORT" in values:
        sources["MODEL_RENDERER_STYLE"] = "resolved_derivation:TT_REASONING_EFFORT"
    values["WANDB_GROUP"] = derived["WANDB_GROUP_NAME"]
    sources["WANDB_GROUP"] = "resolved_run_identity"

    raw_interval = values["SAVE_INTERVAL"]
    if raw_interval != "none" and re.fullmatch(r"[1-9][0-9]*", raw_interval) is None:
        raise LaunchError("SAVE_INTERVAL must be positive (integer), or 'none' to disable saving")
    interval = (None if raw_interval == "none"
                else _positive_parallel_int(raw_interval, "SAVE_INTERVAL"))
    evidence_enabled = _canonical_bool_value(values, "TT_EVIDENCE_ENABLED")
    if evidence_enabled and interval is not None:
        values["TT_CHECKPOINT_ENABLED"] = "1"
        sources["TT_CHECKPOINT_ENABLED"] = "canonical_checkpoint_policy"
    elif not evidence_enabled:
        warnings.warn(
            "TT_EVIDENCE_ENABLED=False: v2 evidence and complete TT checkpoint/resume are disabled; "
            "ordinary model saving and SAVE_INTERVAL are unchanged.",
            UserWarning, stacklevel=2,
        )
    if checkpoint_stop_after is not None:
        horizon = int(values["NUM_ROLLOUT"])
        if (values.get("TT_CHECKPOINT_ENABLED") != "1" or type(checkpoint_stop_after) is not int
                or not 0 < checkpoint_stop_after < horizon):
            raise LaunchError("checkpoint-stop-after requires evidence-enabled saving and a positive count below the original horizon")
        if checkpoint_stop_after % interval:
            raise LaunchError("checkpoint-stop-after must be on a SAVE_INTERVAL boundary")
        values["TT_CHECKPOINT_STOP_AFTER"] = str(checkpoint_stop_after)
        sources["TT_CHECKPOINT_STOP_AFTER"] = "cli_checkpoint_validation_stop"

    train_argv = compiler(root, values, derived, source_env=source_env)
    train_entrypoint = str((root / "train.py").resolve())
    if not train_argv or any(not isinstance(token, str) for token in train_argv):
        raise LaunchError("compiler must return a non-empty string token array")
    _assert_canonical_argv(train_argv, values=values)
    _assert_unique_fresh_argv(train_argv)
    if train_argv[0] != train_entrypoint:
        raise LaunchError("train entrypoint must be frozen exactly as the canonical realpath")
    _wandb_aliases(values, train_argv)
    train_argv_hash = hash_train_argv(train_argv)
    phased_enabled = _canonical_bool_value(values, "TT_GPU_PHASED_VERIFIER")
    gpu_phased_verifier_contract = (
        _gpu_phased_verifier_contract(
            registered_experiment,
            values,
            source=sources["TT_GPU_PHASED_VERIFIER"],
            sampling=sampling,
        )
        if phased_enabled
        else None
    )
    if not phased_enabled:
        values.pop("TT_GPU_PHASED_VERIFIER")
        sources.pop("TT_GPU_PHASED_VERIFIER")
    spec_schema = (
        GPU_PHASED_LAUNCH_SPEC_SCHEMA if phased_enabled else LAUNCH_SPEC_SCHEMA
    )
    payload_schema = (
        GPU_PHASED_EXECUTION_PAYLOAD_SCHEMA
        if phased_enabled
        else EXECUTION_PAYLOAD_SCHEMA
    )
    artifact_dir = root / "evidence/tt_launch_v1" / resolved_launch_id
    spec_path = artifact_dir / "spec.json"
    payload_path = artifact_dir / "execution_payload.json"
    readback_path = artifact_dir / "launch_readback.json"

    invariant = {
        "fresh_only": True,
        "num_rollout": int(values["NUM_ROLLOUT"]),
        "num_steps_per_rollout": int(values["NUM_STEPS_PER_ROLLOUT"]),
        "evidence_enabled": evidence_enabled,
        "partial_rollout": False,
    }
    spec: dict[str, Any] = {
        "schema_version": spec_schema,
        "launch_family": LAUNCH_FAMILY,
        "launch_run_id": resolved_launch_id,
        "purpose": purpose,
        "run_label": run_label,
        "config_path": str(registered_experiment.config_path),
        "repo_root_realpath": str(root),
        "train_entrypoint_realpath": train_entrypoint,
        "repo_revision": revision,
        "precedence": [
            "canonical_defaults",
            "selector_neutral_task_profile",
            "method_profile",
            "purpose_and_run_identity",
            "explicit_cli_override",
        ],
        "allowed_expansions": expansion_env,
        "resolved_values": dict(sorted(values.items())),
        "winning_sources": dict(sorted(sources.items())),
        "ownership_registry": ownership_manifest(
            set(values)
            | {
                "TT_RESOLVED_LAUNCH",
            },
            include_lambda_policy=(method_profile.schema_version == "tt_method_profile_v4"),
        ),
        "method": resolved_method,
        "model": resolved_model,
        "task": resolved_task,
        "sampling": sampling,
        "invariants": invariant,
        "run_identity": {
            "name_schema_version": RUN_NAME_SCHEMA,
            "replicate": run_label,
            "resolved_at_utc": resolved_run_timestamp,
            "run_name": derived["RUN_NAME"],
            "run_suffix": values["RUN_SUFFIX"],
        },
        "paths": {
            "run_dir": derived["RUN_DIR"],
            "record_dir": derived["RECORD_PATH"],
            "checkpoint_dir": derived["CKPT_DIR"],
            "spec_path": str(spec_path),
            "payload_path": str(payload_path),
            "readback_path": str(readback_path),
        },
    }
    if purpose_profile is not None:
        spec["purpose_profile"] = purpose_profile
    if gpu_phased_verifier_contract is not None:
        spec["gpu_phased_verifier"] = gpu_phased_verifier_contract
    if cpu_pool_contract is not None:
        spec["cpu_pool"] = cpu_pool_contract
    spec["spec_hash"] = hash_object(spec, "spec_hash")

    base_job_env = dict(values)
    base_job_env["TT_RESOLVED_LAUNCH"] = "1"
    for key in list(base_job_env):
        if key.startswith("TT_LAUNCH_"):
            raise LaunchError(f"derived provenance leaked into base_job_env: {key}")
    for key in INHERITED_SECRET:
        base_job_env.pop(key, None)

    payload: dict[str, Any] = {
        "schema_version": payload_schema,
        "launch_family": LAUNCH_FAMILY,
        "launch_run_id": resolved_launch_id,
        "purpose": purpose,
        "spec_path": str(spec_path),
        "spec_hash": spec["spec_hash"],
        "repo_root_realpath": str(root),
        "train_entrypoint_realpath": train_entrypoint,
        "repo_revision": revision,
        "train_argv": train_argv,
        "train_argv_hash": train_argv_hash,
        "base_job_env": dict(sorted(base_job_env.items())),
        "method": resolved_method,
        "model": resolved_model,
        "task": resolved_task,
        "sampling": sampling,
        "run_identity": spec["run_identity"],
        "paths": spec["paths"],
        "invariants": invariant,
    }
    if purpose_profile is not None:
        payload["purpose_profile"] = purpose_profile
    if gpu_phased_verifier_contract is not None:
        payload["gpu_phased_verifier"] = gpu_phased_verifier_contract
    if cpu_pool_contract is not None:
        payload["cpu_pool"] = cpu_pool_contract
    payload["payload_hash"] = hash_object(payload, "payload_hash")
    return spec, payload


def _write_json(path: Path, value: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=True, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def resolve_to_disk(**kwargs: Any) -> Path:
    spec, payload = build_launch_artifacts(**kwargs)
    spec_path = Path(payload["spec_path"])
    payload_path = Path(payload["paths"]["payload_path"])
    if spec_path.parent != payload_path.parent:
        raise LaunchError("spec and payload must share one immutable artifact directory")
    try:
        spec_path.parent.mkdir(parents=True, exist_ok=False)
    except FileExistsError as exc:
        raise LaunchError("resolved launch artifact already exists") from exc
    _write_json(spec_path, spec)
    _write_json(payload_path, payload)
    return payload_path


def _training_argv_without_checkpoint_controls(
    argv: Sequence[str], *, ignore_save_interval: bool = False,
) -> list[str]:
    controls = {"--tt-checkpoint-enabled": 0, "--tt-resume-checkpoint": 1,
                "--tt-checkpoint-stop-after": 1}
    if ignore_save_interval:
        controls["--save-interval"] = 1
    result = []
    index = 0
    while index < len(argv):
        token = argv[index]
        name = token.split("=", 1)[0]
        if name not in controls:
            result.append(token)
        elif controls[name] and "=" not in token:
            index += 1
            if index >= len(argv):
                raise LaunchError(f"missing value for {name}")
        index += 1
    return result


def _replace_resume_eval_concurrency(
    argv: Sequence[str], *, old: str, new: str,
) -> list[str]:
    flag = "--evolving-gym-max-concurrent-evals"
    if _arg_values(argv, flag) != [old]:
        raise LaunchError("resume requires one CPU evaluation concurrency argument matching the checkpoint")
    result = list(argv)
    for index, token in enumerate(result):
        if token == flag:
            result[index + 1] = new
            break
        if token.startswith(flag + "="):
            result[index] = flag + "=" + new
            break
    return result


def rebind_checkout(spec: Mapping[str, Any], payload: Mapping[str, Any], target: Path):
    """Return a source-only relocation; the caller publishes the pending payload."""
    if (spec.get("spec_hash") != hash_object(spec, "spec_hash")
            or payload.get("payload_hash") != hash_object(payload, "payload_hash")
            or payload.get("spec_hash") != spec.get("spec_hash")
            or payload.get("train_argv_hash") != hash_train_argv(payload["train_argv"])):
        raise LaunchError("checkout relocation requires intact frozen launch hashes")
    source, target = payload["repo_root_realpath"], str(Path(target).resolve())
    if source == target:
        return copy.deepcopy(spec), copy.deepcopy(payload)
    if payload.get("resume", {}).get("source_checkout_override"):
        raise LaunchError("checkout relocation already has a source override")
    try:
        rebound = rebind_source_paths(payload, target, verify_sources=True)
    except (OSError, ValueError) as exc:
        raise LaunchError(str(exc)) from exc
    rebound["repo_revision"] = repository_revision(Path(target))
    if rebound.get("resume") is not None:
        rebound["resume"]["source_checkout_override"] = {"source": source, "target": target}
        if "cpu_pool_override" in rebound["resume"]:
            rebound["resume"]["cpu_pool_override"]["target"] = copy.deepcopy(rebound["cpu_pool"])
    updated_spec = copy.deepcopy(spec)
    for key in ("repo_root_realpath", "repo_revision", "train_entrypoint_realpath", "task", "method", "model", "cpu_pool", "resume"):
        if key in rebound:
            updated_spec[key] = copy.deepcopy(rebound[key])
    updated_spec["resolved_values"] = {k: v for k, v in rebound["base_job_env"].items() if k != "TT_RESOLVED_LAUNCH"}
    updated_spec["config_path"] = rebound["base_job_env"]["EXPERIMENT_CONFIG"]
    updated_spec["spec_hash"] = hash_object(updated_spec, "spec_hash")
    rebound["spec_hash"] = updated_spec["spec_hash"]
    rebound["train_argv_hash"] = hash_train_argv(rebound["train_argv"])
    rebound["payload_hash"] = hash_object(rebound, "payload_hash")
    return updated_spec, rebound


def _validate_resume_contract(payload: Mapping[str, Any]) -> None:
    """Preserve the checkpoint experiment, with an explicit CPU-only exception."""
    resume = payload.get("resume")
    if resume is None:
        if payload["invariants"].get("fresh_only") is not True or payload["base_job_env"].get("TT_RESUME_CHECKPOINT"):
            raise LaunchError("fresh launch has an inconsistent resume contract")
        return
    if not isinstance(resume, Mapping) or resume.get("schema_version") != "tt_resume_invocation_v1":
        raise LaunchError("resume invocation contract is invalid")
    if payload["invariants"].get("fresh_only") is not False:
        raise LaunchError("resume launch must declare fresh_only=false")
    if payload["base_job_env"].get("TT_CHECKPOINT_ENABLED") != "1":
        raise LaunchError("resume requires checkpoint-enabled saving")
    checkpoint_path = payload["base_job_env"].get("TT_RESUME_CHECKPOINT")
    if checkpoint_path != resume.get("checkpoint_path"):
        raise LaunchError("resume path disagrees with frozen environment")
    manifest = load_checkpoint_manifest(checkpoint_path, verify_files=False)
    if manifest["manifest_sha256"] != resume.get("checkpoint_sha256"):
        raise LaunchError("resolved checkpoint changed")
    if manifest["rollout_id"] != resume.get("rollout_id") or manifest["launch_run_id"] != resume.get("source_launch_run_id"):
        raise LaunchError("resume checkpoint identity mismatch")
    target = payload["invariants"]["num_rollout"]
    if manifest["run_dir"] != payload["paths"]["run_dir"] or resume.get("lambda_period") != resume_lambda_period(manifest, target):
        raise LaunchError("resume run/horizon mismatch")
    origin_snapshot = manifest["origin_payload"]
    original = origin_snapshot
    checkout_override = resume.get("source_checkout_override")
    if checkout_override is not None:
        if (checkout_override != {"source": original["repo_root_realpath"], "target": payload["repo_root_realpath"]}
                or checkout_override["source"] == checkout_override["target"]):
            raise LaunchError("resume source checkout override disagrees with checkpoint and target")
        try:
            original = rebind_source_paths(original, checkout_override["target"], verify_sources=True)
        except (OSError, ValueError) as exc:
            raise LaunchError(str(exc)) from exc
    if target != manifest["total_rollouts"]:
        task_input = None
        if "task_input" in resume:
            task_input = Path(payload["paths"]["payload_path"]).parent / "task.yaml"
            source = next(item for item in manifest["runtime_sources"] if item["key"] == "CONFIG_YAML")
            if str(task_input) != resume["task_input"] or hashlib.sha256(task_input.read_bytes()).hexdigest() != source["sha256"]:
                raise LaunchError("continuation task YAML does not match its checkpoint")
        original = _continuation_inputs(original, target, task_input)
    # Save cadence is operational, not a model/search hyperparameter. Keep it
    # in resolved argv, but allow changing it without rewriting old checkpoints.
    interval = _positive_parallel_int(payload["base_job_env"].get("SAVE_INTERVAL", ""), "SAVE_INTERVAL")
    if _arg_values(payload["train_argv"], "--save-interval") != [str(interval)]:
        raise LaunchError("resume SAVE_INTERVAL does not match argv")
    stop = payload["base_job_env"].get("TT_CHECKPOINT_STOP_AFTER")
    if stop and int(stop) % interval:
        raise LaunchError("checkpoint-stop-after must be on a SAVE_INTERVAL boundary")
    expected_argv = _training_argv_without_checkpoint_controls(
        original["train_argv"], ignore_save_interval=True,
    )
    control_keys = {"TT_RESUME_CHECKPOINT", "TT_CHECKPOINT_STOP_AFTER", "TT_CHECKPOINT_ENABLED", "SAVE_INTERVAL"}
    if "cpu_pool_override" in resume:
        original_pool = origin_snapshot.get("cpu_pool")
        current_pool = payload.get("cpu_pool")
        if original_pool is None or current_pool is None:
            raise LaunchError("resume CPU override requires an existing and a target CPU pool")
        if resume["cpu_pool_override"] != {"source": original_pool, "target": current_pool}:
            raise LaunchError("resume CPU override does not match the checkpoint and target contracts")
        _validate_cpu_pool_binding(origin_snapshot)
        _validate_cpu_pool_binding(payload)
        expected_argv = _replace_resume_eval_concurrency(
            expected_argv, old=original["base_job_env"]["TT_MAX_CONCURRENT_EVALS"],
            new=payload["base_job_env"]["TT_MAX_CONCURRENT_EVALS"],
        )
        control_keys.update({"TT_MAX_CONCURRENT_EVALS", CPU_POOL_PROFILE_KEY, CPU_POOL_CONFIG_ENV})
    elif payload.get("cpu_pool") != original.get("cpu_pool"):
        raise LaunchError("resume changed the frozen CPU pool")
    if _training_argv_without_checkpoint_controls(payload["train_argv"], ignore_save_interval=True) != expected_argv:
        raise LaunchError("resume changed the frozen training arguments")
    if payload.get("purpose_profile") != original.get("purpose_profile"):
        raise LaunchError("resume changed the frozen purpose profile")
    for key in ("method", "model", "task", "sampling", "run_identity"):
        if payload[key] != original[key]:
            raise LaunchError(f"resume changed the experiment {key}")
    if {k: v for k, v in payload["base_job_env"].items() if k not in control_keys} != {
        k: v for k, v in original["base_job_env"].items() if k not in control_keys
    }:
        raise LaunchError("resume changed the frozen experiment parameters")


def _continuation_inputs(payload, target, task_input):
    """Adapt operational arguments while preserving the checkpoint's method and task."""
    source = copy.deepcopy(payload)
    env = source["base_job_env"]
    env["NUM_ROLLOUT"] = str(target)
    argv = source["train_argv"]
    argv[argv.index("--num-rollout") + 1] = str(target)
    if task_input is not None:
        root = Path(source["repo_root_realpath"])
        relative = task_input.relative_to(root).as_posix()
        source["task"].update(config_path=str(task_input), config_relative_path=relative)
        env.update(CONFIG_YAML=str(task_input), TASK_CONFIG_PATH=relative)
        argv[argv.index("--evolving-gym-config-path") + 1] = str(task_input)
    return source


def resolve_resume_to_disk(
    *, run_dir: Path, checkpoint: int | None = None, num_rollout: int | None = None,
    save_interval: int | None = None,
    checkpoint_stop_after: int | None = None,
    cpu_pool_config: str | Path | None = None,
    source_checkout_override: Mapping[str, str] | None = None,
) -> Path:
    """Freeze a new invocation of the same experiment at a committed checkpoint."""
    manifest_path = select_checkpoint(run_dir, checkpoint)
    manifest = load_checkpoint_manifest(manifest_path, verify_files=False)
    target = manifest["total_rollouts"] if num_rollout is None else num_rollout
    period = resume_lambda_period(manifest, target)
    if manifest["rollout_id"] + 1 >= target:
        raise LaunchError("the checkpoint already completed the experiment horizon")
    payload = copy.deepcopy(manifest["origin_payload"])
    spec = copy.deepcopy(manifest["origin_spec"])
    if payload.get("payload_hash") != hash_object(payload, "payload_hash") or spec.get("spec_hash") != hash_object(spec, "spec_hash"):
        raise LaunchError("checkpoint launch snapshot hash mismatch")
    _validate_task_binding(payload)
    _validate_purpose_binding(spec, payload)
    _validate_method_binding(payload)
    if not _validate_payload_evidence(payload):
        raise LaunchError("checkpoint resume requires execution evidence v2")
    root = repository_root().resolve()
    if source_checkout_override is not None:
        if source_checkout_override != {"source": payload["repo_root_realpath"], "target": str(root)}:
            raise LaunchError("explicit resume source checkout override is invalid")
        spec, payload = rebind_checkout(spec, payload, root)
    elif str(root) != payload["repo_root_realpath"]:
        raise LaunchError("resume must be resolved in the experiment's original repository")
    invocation = str(uuid.uuid4())
    artifacts = root / "evidence/tt_launch_v1" / invocation
    paths = dict(payload["paths"])
    paths.update(spec_path=str(artifacts / "spec.json"),
                 payload_path=str(artifacts / "execution_payload.json"),
                 readback_path=str(artifacts / "launch_readback.json"))
    snapshot = None
    materialized = None
    if target != manifest["total_rollouts"]:
        source = next(item for item in manifest["runtime_sources"] if item["key"] == "CONFIG_YAML")
        if hashlib.sha256(Path(source["path"]).read_bytes()).hexdigest() != source["sha256"]:
            task = payload["task"]
            revision = payload["repo_revision"]
            if not re.fullmatch("[a-f0-9]{40}", revision):
                raise LaunchError("checkpoint task source has no Git revision")
            snapshot = subprocess.check_output(
                ["git", "show", f"{revision}:{task['config_relative_path']}"], cwd=root)
            if hashlib.sha256(snapshot).hexdigest() != source["sha256"]:
                raise LaunchError("archived task YAML differs from the checkpoint runtime input")
            materialized = artifacts / "task.yaml"
        payload = _continuation_inputs(payload, target, materialized)
        spec["task"] = payload["task"]
    values = dict(payload["base_job_env"])
    values.pop("TT_RESOLVED_LAUNCH", None)
    sources = {key: value for key, value in spec["winning_sources"].items() if key in values}
    if target != manifest["total_rollouts"]:
        sources["NUM_ROLLOUT"] = "cli_override"
    if save_interval is not None:
        if type(save_interval) is not int or save_interval <= 0:
            raise LaunchError("resume save interval must be positive")
        values["SAVE_INTERVAL"] = str(save_interval)
        sources["SAVE_INTERVAL"] = "cli_override"
    cpu_pool_override = None
    if cpu_pool_config is not None:
        if payload.get("cpu_pool") is None:
            raise LaunchError("resume CPU override requires an existing frozen CPU pool")
        _validate_cpu_pool_binding(payload)
        relative = Path(cpu_pool_config)
        source = root / relative
        if (not str(cpu_pool_config) or relative.is_absolute() or ".." in relative.parts
                or source.is_symlink() or not source.resolve().is_relative_to(root)):
            raise LaunchError("resume CPU pool profile must be a nonsymlink repository-relative file")
        try:
            raw = yaml.safe_load(source.read_bytes())
            if not isinstance(raw, dict) or any(type(raw.get(key)) is not int for key in ("main_slots", "extra_nodes", "extra_slots")):
                raise ValueError("CPU pool slot fields must be integers")
            values["TT_MAX_CONCURRENT_EVALS"] = str(raw["main_slots"] + raw["extra_nodes"] * raw["extra_slots"])
            values[CPU_POOL_PROFILE_KEY] = relative.as_posix()
            contract = bind_cpu_pool(root, values)
        except (OSError, ValueError, yaml.YAMLError) as exc:
            raise LaunchError(f"invalid resume CPU pool profile: {exc}") from exc
        values[CPU_POOL_CONFIG_ENV] = cpu_pool_config_json(contract)
        for key in ("TT_MAX_CONCURRENT_EVALS", CPU_POOL_PROFILE_KEY, CPU_POOL_CONFIG_ENV):
            sources[key] = "explicit_resume_cpu_pool_override"
        cpu_pool_override = {"source": copy.deepcopy(manifest["origin_payload"]["cpu_pool"]), "target": contract}
        spec["cpu_pool"] = contract
        payload["cpu_pool"] = contract
    values["TT_CHECKPOINT_ENABLED"] = "1"
    values["TT_RESUME_CHECKPOINT"] = str(manifest_path)
    values.pop("TT_CHECKPOINT_STOP_AFTER", None)
    sources.pop("TT_CHECKPOINT_STOP_AFTER", None)
    sources["TT_RESUME_CHECKPOINT"] = "committed_checkpoint"
    sources["TT_CHECKPOINT_ENABLED"] = "canonical_checkpoint_policy"
    if checkpoint_stop_after is not None:
        if type(checkpoint_stop_after) is not int or not manifest["rollout_id"] + 1 < checkpoint_stop_after < manifest["total_rollouts"]:
            raise LaunchError("checkpoint-stop-after must follow the restored step and precede the original horizon")
        if checkpoint_stop_after % int(values["SAVE_INTERVAL"]):
            raise LaunchError("checkpoint-stop-after must be on a SAVE_INTERVAL boundary")
        values["TT_CHECKPOINT_STOP_AFTER"] = str(checkpoint_stop_after)
        sources["TT_CHECKPOINT_STOP_AFTER"] = "cli_checkpoint_validation_stop"
    # Freeze every training argument, not just the canonical selector subset.
    # A code fix between submissions must not introduce new training defaults.
    argv = _training_argv_without_checkpoint_controls(payload["train_argv"])
    if save_interval is not None:
        argv[argv.index("--save-interval") + 1] = str(save_interval)
    if cpu_pool_override is not None:
        argv = _replace_resume_eval_concurrency(
            argv, old=payload["base_job_env"]["TT_MAX_CONCURRENT_EVALS"],
            new=values["TT_MAX_CONCURRENT_EVALS"],
        )
    argv.extend(["--tt-checkpoint-enabled", "--tt-resume-checkpoint", str(manifest_path)])
    if checkpoint_stop_after is not None:
        argv.extend(["--tt-checkpoint-stop-after", str(checkpoint_stop_after)])
    _assert_canonical_argv(argv, values=values)
    if not argv or argv[0] != payload["train_entrypoint_realpath"]:
        raise LaunchError("resume argv changed the bound training entrypoint")
    invariants = dict(payload["invariants"], fresh_only=False, num_rollout=target)
    resume = {"schema_version": "tt_resume_invocation_v1",
              "checkpoint_path": str(manifest_path),
              "checkpoint_sha256": manifest["manifest_sha256"],
              "rollout_id": manifest["rollout_id"],
              "source_launch_run_id": manifest["launch_run_id"]}
    if period is not None:
        resume["lambda_period"] = period
    if materialized is not None:
        resume["task_input"] = str(materialized)
    if cpu_pool_override is not None:
        resume["cpu_pool_override"] = cpu_pool_override
    if source_checkout_override is not None:
        resume["source_checkout_override"] = dict(source_checkout_override)
    revision = repository_revision(root)
    spec.update(launch_run_id=invocation, repo_revision=revision, paths=paths,
                resolved_values=values, winning_sources=sources, invariants=invariants,
                resume=resume)
    spec["ownership_registry"] = ownership_manifest(set(values) | {"TT_RESOLVED_LAUNCH"}, include_lambda_policy=True)
    spec["spec_hash"] = hash_object(spec, "spec_hash")
    payload.update(launch_run_id=invocation, repo_revision=revision, paths=paths,
                   spec_path=paths["spec_path"], spec_hash=spec["spec_hash"],
                   base_job_env={**values, "TT_RESOLVED_LAUNCH": "1"},
                   train_argv=argv, train_argv_hash=hash_train_argv(argv),
                   invariants=invariants, resume=resume)
    payload["payload_hash"] = hash_object(payload, "payload_hash")
    artifacts.mkdir(parents=True, exist_ok=False)
    if materialized is not None:
        materialized.write_bytes(snapshot)
    _write_json(Path(paths["spec_path"]), spec)
    _write_json(Path(paths["payload_path"]), payload)
    return Path(paths["payload_path"])


def load_payload(path: Path) -> dict[str, Any]:
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise LaunchError(f"failed to read payload {path}: {exc}") from exc
    if payload.get("schema_version") not in SUPPORTED_LAUNCH_SCHEMA_PAIRS:
        raise LaunchError(f"unsupported payload schema: {payload.get('schema_version')!r}")
    if payload.get("launch_family") != LAUNCH_FAMILY:
        raise LaunchError(f"unsupported launch family: {payload.get('launch_family')!r}")
    paths = payload.get("paths")
    if not isinstance(paths, dict) or payload.get("spec_path") != paths.get("spec_path"):
        raise LaunchError("payload spec path fields are inconsistent")
    if payload.get("payload_hash") != hash_object(payload, "payload_hash"):
        raise LaunchError("payload hash mismatch")
    if payload.get("train_argv_hash") != hash_train_argv(payload.get("train_argv") or []):
        raise LaunchError("train argv hash mismatch")
    return payload


def _validate_payload_location(path: Path, payload: Mapping[str, Any]) -> None:
    expected = Path(str(payload["paths"]["payload_path"])).resolve()
    if path.resolve() != expected:
        raise LaunchError(
            f"payload was moved from its resolved location: {path.resolve()} != {expected}"
        )


def _validate_spec(payload: Mapping[str, Any]) -> dict[str, Any]:
    spec_path = Path(str(payload["spec_path"]))
    try:
        spec = json.loads(spec_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise LaunchError(f"failed to read spec {spec_path}: {exc}") from exc
    payload_schema = payload.get("schema_version")
    expected_spec_schema = SUPPORTED_LAUNCH_SCHEMA_PAIRS.get(payload_schema)
    if expected_spec_schema is None:
        raise LaunchError(f"unsupported payload schema: {payload_schema!r}")
    if spec.get("schema_version") != expected_spec_schema:
        raise LaunchError("unsupported launch spec schema")
    if spec.get("spec_hash") != hash_object(spec, "spec_hash"):
        raise LaunchError("spec hash mismatch")
    if spec.get("spec_hash") != payload.get("spec_hash"):
        raise LaunchError("spec/payload hash mismatch")
    shared_fields = [
        "launch_family",
        "launch_run_id",
        "purpose",
        "repo_root_realpath",
        "train_entrypoint_realpath",
        "repo_revision",
        "run_identity",
        "paths",
        "method",
        "model",
        "task",
        "sampling",
        "invariants",
    ]
    if "purpose_profile" in payload or "purpose_profile" in spec:
        shared_fields.append("purpose_profile")
    if "resume" in payload or "resume" in spec:
        shared_fields.append("resume")
    if "cpu_pool" in payload or "cpu_pool" in spec:
        shared_fields.append("cpu_pool")
    if payload_schema == GPU_PHASED_EXECUTION_PAYLOAD_SCHEMA:
        if "gpu_phased_verifier" not in payload or "gpu_phased_verifier" not in spec:
            raise LaunchError("gpu phased launch contract is missing")
        shared_fields.append("gpu_phased_verifier")
    else:
        if "gpu_phased_verifier" in payload or "gpu_phased_verifier" in spec:
            raise LaunchError("execution_payload_v3 cannot contain gpu phased verifier")
        payload_env = payload.get("base_job_env")
        resolved_values = spec.get("resolved_values")
        winning_sources = spec.get("winning_sources")
        if any(
            isinstance(values, Mapping) and "TT_GPU_PHASED_VERIFIER" in values
            for values in (payload_env, resolved_values, winning_sources)
        ):
            raise LaunchError(
                "execution_payload_v3 cannot contain gpu phased verifier environment"
            )
    for field in shared_fields:
        if spec.get(field) != payload.get(field):
            raise LaunchError(f"spec/payload field mismatch: {field}")
    resolved_values = spec.get("resolved_values")
    env = payload.get("base_job_env")
    if not isinstance(resolved_values, Mapping) or not isinstance(env, Mapping):
        raise LaunchError("launch spec resolved environment is missing")
    expected_env = dict(resolved_values)
    expected_env["TT_RESOLVED_LAUNCH"] = "1"
    if dict(env) != expected_env:
        raise LaunchError("payload base_job_env does not match launch spec")
    config_path = spec.get("config_path")
    if not isinstance(config_path, str) or env.get("EXPERIMENT_CONFIG") != config_path:
        raise LaunchError("payload experiment config path does not match launch spec")
    _validate_purpose_binding(spec, payload)
    _validate_cpu_pool_binding(payload)
    return spec


def _validate_cpu_pool_binding(payload: Mapping[str, Any], *, verify_files: bool = False) -> None:
    try:
        validate_cpu_pool_binding(
            Path(payload["repo_root_realpath"]), payload.get("base_job_env") or {},
            payload.get("cpu_pool"), verify_files=verify_files,
        )
    except (OSError, TypeError, ValueError) as exc:
        raise LaunchError(f"invalid CPU pool binding: {exc}") from exc


def _validate_purpose_binding(
    spec: Mapping[str, Any],
    payload: Mapping[str, Any],
) -> None:
    purpose = payload.get("purpose")
    if purpose not in {"smoke", "full"}:
        raise LaunchError("payload purpose must be smoke or full")
    invariants = payload.get("invariants")
    env = payload.get("base_job_env")
    run_identity = payload.get("run_identity")
    if not isinstance(invariants, Mapping) or not isinstance(env, Mapping):
        raise LaunchError("payload purpose contract is missing")
    expected_rollouts = invariants.get("num_rollout")
    if type(expected_rollouts) is not int or expected_rollouts <= 0:
        raise LaunchError("payload rollout invariant must be a positive integer")
    binding = payload.get("purpose_profile")
    if binding is not None:
        if purpose != "smoke" or not isinstance(binding, dict) or set(binding) != {"profile_path", "profile_sha256", "values"}:
            raise LaunchError("payload smoke purpose profile is invalid")
        if (not isinstance(binding["profile_path"], str) or not Path(binding["profile_path"]).is_absolute()
                or re.fullmatch(r"[a-f0-9]{64}", str(binding["profile_sha256"])) is None):
            raise LaunchError("payload smoke purpose profile source is invalid")
        selected = binding["values"]
        if not isinstance(selected, dict) or set(selected) - PURPOSE_KEYS or "NUM_ROLLOUT" not in selected:
            raise LaunchError("payload smoke purpose values are invalid")
        for key, value in selected.items():
            if not isinstance(value, str) or re.fullmatch(r"[1-9][0-9]*", value) is None:
                raise LaunchError(f"payload smoke purpose {key} is invalid")
            if spec.get("winning_sources", {}).get(key) != "cli_override" and env.get(key) != value:
                raise LaunchError(f"payload does not match frozen smoke purpose {key}")
    elif purpose == "smoke":
        raise LaunchError("missing smoke purpose profile")
    if env.get("NUM_ROLLOUT") != str(expected_rollouts):
        raise LaunchError("payload purpose does not match NUM_ROLLOUT")
    if not isinstance(run_identity, Mapping) or not str(
        run_identity.get("run_suffix", "")
    ).startswith(f"_{purpose}_"):
        raise LaunchError("payload purpose does not match run identity")
    spec_invariants = spec.get("invariants")
    if (
        not isinstance(spec_invariants, Mapping)
        or spec_invariants.get("num_rollout") != expected_rollouts
    ):
        raise LaunchError("launch spec purpose does not match rollout invariant")


def _validate_payload_evidence(payload: Mapping[str, Any]) -> bool:
    env = payload.get("base_job_env")
    invariants = payload.get("invariants")
    if not isinstance(env, dict) or not isinstance(invariants, dict):
        raise LaunchError("payload evidence contract is missing")
    enabled = _evidence_enabled_from_values(env)
    if invariants.get("evidence_enabled") is not enabled:
        raise LaunchError("payload evidence_enabled disagrees with its resolved YAML setting")
    if {"audit_enabled", "execution_evidence_v2_enabled", "evidence_mode"}.intersection(invariants):
        raise LaunchError("payload cannot contain retired evidence invariants")
    _assert_canonical_argv(payload.get("train_argv") or [], values=env)
    return enabled


def _validate_gpu_phased_verifier_contract(
    payload: Mapping[str, Any],
    *,
    sampling: Mapping[str, int],
) -> None:
    contract = payload.get("gpu_phased_verifier")
    required = {
        "schema_version",
        "enabled",
        "source",
        "pool_size",
        "resources",
        "timeouts_seconds",
        "sampling",
        "canary_payload_sha256",
    }
    if not isinstance(contract, Mapping) or set(contract) != required:
        raise LaunchError("payload gpu phased verifier contract is invalid")
    if contract["schema_version"] != GPU_PHASED_VERIFIER_SCHEMA_V2:
        raise LaunchError("payload gpu phased verifier schema is invalid")
    env = payload.get("base_job_env")
    if not isinstance(env, Mapping):
        raise LaunchError("payload base_job_env is missing")
    expected_pool_size, expected_resources = _gpu_phased_resources(env)
    expected_sources = {"cli:on", f"auto:registered_qwen_gpu_{payload.get('purpose')}"}
    if contract["enabled"] is not True:
        raise LaunchError("gpu phased payload schema requires an enabled verifier")
    if contract.get("pool_size") != expected_pool_size:
        raise LaunchError("payload gpu phased verifier pool size is invalid")
    if contract.get("resources") != expected_resources:
        raise LaunchError("payload gpu phased verifier resources are invalid")
    if contract.get("timeouts_seconds") != GPU_PHASED_VERIFIER_TIMEOUTS_SECONDS:
        raise LaunchError("payload gpu phased verifier timeouts are invalid")
    if contract.get("sampling") != sampling:
        raise LaunchError("payload gpu phased verifier sampling is invalid")

    if not _canonical_bool_value(env, "TT_GPU_PHASED_VERIFIER"):
        raise LaunchError(
            "payload gpu phased verifier enabled value does not match the environment"
        )
    source = contract.get("source")
    if source not in expected_sources:
        raise LaunchError("payload gpu phased verifier source is invalid")
    expected_runtime = {
        "TT_GPU_VERIFIER_BACKEND": "local_hpc",
        "TT_GPU_LOCAL_WORKER_TIMEOUT_SECONDS": "540",
        "ACTOR_NUM_NODES": "1",
        "ACTOR_NUM_GPUS_PER_NODE": str(expected_pool_size),
        "COLOCATE": "True",
        "SLIME_PG_CPU_PER_BUNDLE": "3.0",
    }
    for key, expected_value in expected_runtime.items():
        if env.get(key) != expected_value:
            raise LaunchError(
                "gpu phased verifier runtime mismatch for "
                f"{key}: expected {expected_value}"
            )
    gpu_count = str(expected_pool_size)
    is_qwen38 = env.get("MODEL_ID") == "qwen38_27b"
    expected_topology = {
        "NUM_GPUS_PER_NODE": gpu_count,
        "ROLLOUT_NUM_GPUS": gpu_count,
        "SLIME_SCRIPT_EXTERNAL_RAY": "0",
    }
    for key, expected_value in expected_topology.items():
        if env.get(key) != expected_value:
            raise LaunchError(
                "gpu phased verifier v2 topology mismatch for "
                f"{key}: expected {expected_value}"
            )
    _validate_gpu_phased_rollout_width(env, gpu_count=expected_pool_size)
    _validate_qwen_parallel_resources(env)
    if is_qwen38 and env.get("TENSOR_MODEL_PARALLEL_SIZE") not in {"2", "4"}:
        raise LaunchError(
            "gpu phased verifier v2 topology mismatch for TENSOR_MODEL_PARALLEL_SIZE: "
            "expected one of ['2', '4'] for Qwen3.8"
        )

    task = payload.get("task")
    problem_id = (
        task.get("experiment_short_name") if isinstance(task, Mapping) else None
    )
    target_id = env.get("TT_GPU_VERIFIER_TARGET")
    if not isinstance(problem_id, str) or not problem_id:
        raise LaunchError("gpu phased verifier task identity is missing")
    if not isinstance(target_id, str) or not target_id.startswith("h200_"):
        raise LaunchError("gpu phased verifier canary target is missing")
    expected_canary_payload_sha256 = canonical_preflight_payload_sha256(
        problem_id=problem_id,
        target_id=target_id,
    )
    if contract.get("canary_payload_sha256") != expected_canary_payload_sha256:
        raise LaunchError("payload gpu phased verifier canary payload SHA mismatch")


def _validate_method_binding(payload: Mapping[str, Any]) -> dict[str, Any]:
    stored = payload.get("method")
    if not isinstance(stored, dict):
        raise LaunchError("payload method contract is missing")
    required_method_keys = {
        "profile_path",
        "profile_hash",
        "method_id",
        "runtime",
        "quality",
        "allocation",
    }
    if set(stored) != required_method_keys:
        raise LaunchError("payload method contract keys are invalid")
    profile_path = stored.get("profile_path")
    if not isinstance(profile_path, str) or not profile_path:
        raise LaunchError("payload method profile path is invalid")
    profile_hash = stored.get("profile_hash")
    if (
        not isinstance(profile_hash, str)
        or re.fullmatch(r"[0-9a-f]{64}", profile_hash) is None
    ):
        raise LaunchError("payload method profile hash is invalid")
    runtime = stored.get("runtime")
    quality = stored.get("quality")
    allocation = stored.get("allocation")
    if not all(
        isinstance(value, Mapping) for value in (runtime, quality, allocation)
    ):
        raise LaunchError("payload method semantic contract is invalid")
    if allocation.get("type") not in {"ranked_topk", "ranked_greedy_hard_lineage", "max"}:
        raise LaunchError(f"unsupported payload allocation type: {allocation.get('type')!r}")
    if set(runtime) != {
        "parent_selector",
        "selector_family",
        "selector_schema_version",
        "formula_id",
    }:
        raise LaunchError("payload method runtime contract keys are invalid")
    selector_family = runtime.get("selector_family")
    if selector_family not in {"canonical_dft", "canonical_puct"}:
        raise LaunchError("payload method selector family is invalid")

    sampling = payload.get("sampling")
    if not isinstance(sampling, dict) or set(sampling) != {
        "parent_count",
        "samples_per_parent",
        "over_sampling_batch_size",
    }:
        raise LaunchError("payload sampling contract is invalid")
    for key, value in sampling.items():
        if type(value) is not int or value <= 0:
            raise LaunchError(
                f"payload sampling value {key} must be a positive integer"
            )
    env = payload.get("base_job_env")
    if not isinstance(env, Mapping):
        raise LaunchError("payload base_job_env is missing")
    if env.get("TT_LINEAGE_WEIGHTING", "inverse_depth") != allocation.get("lineage_weighting", "inverse_depth"):
        raise LaunchError("payload lineage weighting does not match base_job_env")
    if env.get("TT_PARENT_SELECTOR") != runtime.get("parent_selector"):
        raise LaunchError("payload method parent selector does not match base_job_env")
    normalization = quality.get("normalization")
    if env.get("TT_PUCT_NORMALIZATION") != normalization or (
        normalization is not None and (
            runtime.get("parent_selector") != "lc_puct" or normalization not in {"rank", "minmax"}
        )
    ):
        raise LaunchError("payload quality normalization does not match base_job_env")
    if (
        selector_family == "canonical_dft"
        and env.get("TT_ALLOCATION_TYPE") != allocation.get("type")
    ):
        raise LaunchError("payload method allocation type does not match base_job_env")
    payload_schema = payload.get("schema_version")
    if payload_schema == EXECUTION_PAYLOAD_SCHEMA:
        if (
            "gpu_phased_verifier" in payload
            or "TT_GPU_PHASED_VERIFIER" in env
        ):
            raise LaunchError(
                "execution_payload_v3 cannot contain gpu phased verifier state"
            )
        phased_enabled = False
    elif payload_schema == GPU_PHASED_EXECUTION_PAYLOAD_SCHEMA:
        phased_enabled = _canonical_bool_value(env, "TT_GPU_PHASED_VERIFIER")
        if not phased_enabled:
            raise LaunchError("gpu phased payload schema requires an enabled verifier")
    else:
        raise LaunchError(f"unsupported payload schema: {payload_schema!r}")
    if selector_family == "canonical_dft" and (
        type(quality.get("r_target")) is not int
        or sampling["samples_per_parent"] != quality.get("r_target")
    ):
        raise LaunchError(
            "sampling samples_per_parent does not match method quality.r_target"
        )
    sampling_env = {
        "parent_count": "TT_GROUPS_PER_BATCH",
        "samples_per_parent": "TT_GROUP_SIZE",
        "over_sampling_batch_size": "TT_OVER_SAMPLING_BATCH_SIZE",
    }
    for field, key in sampling_env.items():
        if env.get(key) != str(sampling[field]):
            raise LaunchError(f"payload sampling does not match base_job_env for {key}")
    if phased_enabled:
        _validate_gpu_phased_verifier_contract(
            payload,
            sampling=sampling,
        )
    return dict(stored)


def _validate_task_binding(payload: Mapping[str, Any], *, verify_files: bool = False) -> dict[str, Any]:
    stored = payload.get("task")
    if not isinstance(stored, dict):
        raise LaunchError("payload task contract is missing")
    required = {
        "task",
        "experiment_short_name",
        "config_path",
        "config_relative_path",
        "config_sha256",
    }
    if set(stored) != required:
        raise LaunchError("payload task contract keys are invalid")
    for key in ("task", "experiment_short_name", "config_path", "config_relative_path"):
        if not isinstance(stored.get(key), str) or not stored[key]:
            raise LaunchError(f"payload task contract {key} is invalid")
    config_sha256 = stored.get("config_sha256")
    if not isinstance(config_sha256, str) or re.fullmatch(r"[0-9a-f]{64}", config_sha256) is None:
        raise LaunchError("payload task config hash is invalid")
    env = payload.get("base_job_env") or {}
    expected_env = {
        "TASK": stored["task"],
        "EXPERIMENT_SHORT_NAME": stored["experiment_short_name"],
        "TASK_CONFIG_PATH": stored["config_relative_path"],
        "CONFIG_YAML": stored["config_path"],
    }
    for key, value in expected_env.items():
        if env.get(key) != value:
            raise LaunchError(f"task contract does not match base_job_env for {key}")
    if BACKEND_PROFILE_KEY in env:
        raise LaunchError(f"{BACKEND_PROFILE_KEY} is retired. Set execution_backend in the task YAML.")
    if verify_files:
        # Check the deployed policy without pinning queued jobs to the source file bytes.
        try:
            validate_task_backend(Path(stored["config_path"]), require_cpu=stored["task"] in CPU_TASK_FAMILIES)
        except (OSError, TypeError, ValueError) as exc:
            raise LaunchError(f"invalid execution backend binding: {exc}") from exc
    return dict(stored)


def _validate_model_binding(payload: Mapping[str, Any]) -> dict[str, Any]:
    stored = payload.get("model")
    if not isinstance(stored, dict):
        raise LaunchError("payload model contract is missing")
    required = {
        "profile_path",
        "profile_relative_path",
        "profile_hash",
        "file_sha256",
        "schema_version",
        "model_id",
        "hub_repo_id",
        "local_artifact_name",
        "model_script_path",
        "renderer_style",
        "support_tier",
    }
    if set(stored) != required:
        raise LaunchError("payload model contract keys are invalid")
    for key in required - {"profile_hash", "file_sha256"}:
        if not isinstance(stored.get(key), str) or not stored[key]:
            raise LaunchError(f"payload model contract {key} is invalid")
    for key in ("profile_hash", "file_sha256"):
        value = stored.get(key)
        if not isinstance(value, str) or re.fullmatch(r"[0-9a-f]{64}", value) is None:
            raise LaunchError(f"payload model contract {key} is invalid")
    root = Path(str(payload["repo_root_realpath"])).resolve()
    env = payload.get("base_job_env") or {}
    expected_env = {
        "MODEL_ID": stored["model_id"],
        "MODEL_HUB_REPO_ID": stored["hub_repo_id"],
        "MODEL_LOCAL_ARTIFACT_NAME": stored["local_artifact_name"],
        "MODEL_SCRIPT_PATH": str((root / stored["model_script_path"]).resolve()),
        # The profile contract/hash records its default; the immutable resolved
        # environment separately records an explicit experiment effort override.
        "MODEL_RENDERER_STYLE": _qwen38_renderer_style(env, stored["renderer_style"]),
        "MODEL_SUPPORT_TIER": stored["support_tier"],
    }
    for key, value in expected_env.items():
        if env.get(key) != value:
            raise LaunchError(f"model contract does not match base_job_env for {key}")
    return dict(stored)


def _validate_checkout_binding(payload: Mapping[str, Any]) -> dict[str, Any]:
    root = Path(str(payload["repo_root_realpath"])).resolve()
    launcher_root = repository_root().resolve()
    entrypoint = Path(str(payload["train_entrypoint_realpath"])).resolve()
    expected_entrypoint = (root / "train.py").resolve()
    if launcher_root != root:
        raise LaunchError("canonical launcher and payload refer to different checkouts")
    if entrypoint != expected_entrypoint:
        raise LaunchError("train.py entrypoint is not bound to the validated checkout")
    argv = payload.get("train_argv") or []
    if not argv or Path(str(argv[0])).resolve() != entrypoint:
        raise LaunchError("payload argv does not use the frozen train.py entrypoint")
    return {
        "repo_root_realpath": str(root),
        "launcher_repo_root_realpath": str(launcher_root),
        "train_entrypoint_realpath": str(entrypoint),
        "checkout_binding": True,
        "repo_revision": payload["repo_revision"],
    }


def _write_argv_nul(path: Path, argv: Sequence[str]) -> None:
    path.write_bytes(b"".join(token.encode("utf-8") + b"\0" for token in argv))


def _fresh_only_preflight(payload: Mapping[str, Any]) -> None:
    paths = payload.get("paths") or {}
    for key in ("run_dir", "record_dir", "checkpoint_dir"):
        target = Path(str(paths[key]))
        if target.exists():
            raise LaunchError(f"fresh-only target already exists ({key}): {target}")


def _parse_slurm_gpu_count(
    raw: str,
    *,
    env_key: str = "SLURM_GPUS_ON_NODE",
) -> int:
    value = raw.strip()
    if not value:
        raise LaunchError(f"{env_key} is empty")
    without_binding = re.sub(r"\([^)]*\)\s*$", "", value).strip()
    if without_binding.isdigit():
        parsed = int(without_binding)
    else:
        # Slurm commonly exports ``gpu:H200:4`` or ``H200:4``.  Parse the
        # terminal allocation count, never the model number in ``H200``.
        components = without_binding.split(":")
        if len(components) < 2 or not components[-1].isdigit():
            raise LaunchError(
                f"cannot resolve GPU count from {env_key}={raw!r}"
            )
        parsed = int(components[-1])
    if parsed <= 0:
        raise LaunchError(f"{env_key} must resolve to a positive count")
    return parsed


def _parse_required_slurm_int(source_env: Mapping[str, str], key: str) -> int:
    raw = str(source_env.get(key, "")).strip()
    if not raw or not raw.isdigit() or int(raw) <= 0:
        raise LaunchError(f"{key} must be a positive integer for phased execution")
    return int(raw)


def _probe_nvidia_gpu_names(source_env: Mapping[str, str]) -> tuple[str, ...]:
    """Read hardware model names without importing Torch or opening CUDA."""

    try:
        result = subprocess.run(
            [
                "nvidia-smi",
                "--query-gpu=name",
                "--format=csv,noheader",
            ],
            env={str(key): str(value) for key, value in source_env.items()},
            text=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            timeout=15,
            check=False,
        )
    except (OSError, subprocess.SubprocessError) as exc:
        raise LaunchError(
            "phased execution could not inspect the allocated GPU model"
        ) from exc
    if result.returncode != 0:
        raise LaunchError(
            "phased execution could not inspect the allocated GPU model"
        )
    names = tuple(line.strip() for line in result.stdout.splitlines() if line.strip())
    if not names:
        raise LaunchError("phased execution found no NVIDIA GPU model names")
    return names


def _validate_gpu_phased_runtime_allocation(
    payload: Mapping[str, Any],
    source_env: Mapping[str, str],
) -> None:
    contract = payload.get("gpu_phased_verifier")
    if not isinstance(contract, Mapping):
        return
    if contract.get("schema_version") != GPU_PHASED_VERIFIER_SCHEMA_V2:
        raise LaunchError("payload gpu phased verifier schema is invalid")
    if not str(source_env.get("SLURM_JOB_ID", "")).strip():
        raise LaunchError("gpu phased verifier v2 execution requires a Slurm job")

    resources = contract["resources"]
    expected_nodes = int(resources["node_count"])
    expected_gpus = int(resources["gpus_per_node"])
    expected_gpu_type = str(resources["gpu_type"])
    expected_cpus = int(resources["cpus_per_task"])

    node_values = {
        key: _parse_required_slurm_int(source_env, key)
        for key in ("SLURM_JOB_NUM_NODES", "SLURM_NNODES")
        if str(source_env.get(key, "")).strip()
    }
    if not node_values:
        raise LaunchError("phased execution cannot resolve the Slurm node count")
    if len(set(node_values.values())) != 1:
        raise LaunchError("Slurm node-count environment values disagree")
    observed_nodes = next(iter(node_values.values()))
    if observed_nodes != expected_nodes:
        raise LaunchError(
            f"phased execution requires {expected_nodes} Slurm node; got {observed_nodes}"
        )

    slurm_gpu_raw = str(source_env.get("SLURM_GPUS_ON_NODE", ""))
    observed_gpus = _parse_slurm_gpu_count(slurm_gpu_raw)
    if observed_gpus != expected_gpus:
        raise LaunchError(
            f"phased execution requires {expected_gpus} GPUs; got {observed_gpus}"
        )

    requested_gpus = _parse_slurm_gpu_count(
        str(source_env.get("SLURM_GPUS_PER_NODE", "")),
        env_key="SLURM_GPUS_PER_NODE",
    )
    if requested_gpus != expected_gpus:
        raise LaunchError(
            "SLURM_GPUS_PER_NODE count disagrees with the phased GPU contract"
        )

    cuda_visible = str(source_env.get("CUDA_VISIBLE_DEVICES", "")).strip()
    if not cuda_visible:
        raise LaunchError(
            "CUDA_VISIBLE_DEVICES is required for phased execution"
        )
    cuda_tokens = [token.strip() for token in cuda_visible.split(",")]
    if any(not token for token in cuda_tokens):
        raise LaunchError("CUDA_VISIBLE_DEVICES is malformed")
    if len(cuda_tokens) != observed_gpus:
        raise LaunchError(
            "CUDA_VISIBLE_DEVICES count disagrees with SLURM_GPUS_ON_NODE"
        )
    normalized_cuda_tokens: list[tuple[str, str | int]] = []
    for token in cuda_tokens:
        if token.isdigit():
            normalized_cuda_tokens.append(("index", int(token)))
        elif token.startswith("GPU-") and len(token) > len("GPU-"):
            normalized_cuda_tokens.append(("uuid", token))
        else:
            raise LaunchError(
                "CUDA_VISIBLE_DEVICES contains an unsupported GPU identity"
            )
    if len(set(normalized_cuda_tokens)) != len(normalized_cuda_tokens):
        raise LaunchError("CUDA_VISIBLE_DEVICES contains duplicate GPU identities")
    if len({kind for kind, _value in normalized_cuda_tokens}) != 1:
        raise LaunchError(
            "CUDA_VISIBLE_DEVICES cannot mix numeric GPU ids and GPU UUIDs"
        )

    gpu_names = _probe_nvidia_gpu_names(source_env)
    expected_model = re.compile(
        rf"(?<![A-Za-z0-9]){re.escape(expected_gpu_type)}(?![A-Za-z0-9])",
        flags=re.IGNORECASE,
    )
    if len(gpu_names) < expected_gpus or any(
        expected_model.search(name) is None for name in gpu_names
    ):
        raise LaunchError(
            "phased execution requires H200 hardware; observed "
            + ", ".join(gpu_names)
        )

    observed_cpus = _parse_required_slurm_int(source_env, "SLURM_CPUS_PER_TASK")
    if observed_cpus != expected_cpus:
        raise LaunchError(
            f"phased execution requires {expected_cpus} CPUs per task; got {observed_cpus}"
        )


def _provenance_env(payload: Mapping[str, Any]) -> dict[str, str]:
    return {
        "TT_RUN_GIT_HASH": str(payload["repo_revision"]),
        "TT_LAUNCH_FAMILY": LAUNCH_FAMILY,
        "TT_LAUNCH_RUN_ID": str(payload["launch_run_id"]),
        "TT_LAUNCH_SPEC_HASH": str(payload["spec_hash"]),
        "TT_LAUNCH_PAYLOAD_HASH": str(payload["payload_hash"]),
        "TT_LAUNCH_TRAIN_ARGV_HASH": str(payload["train_argv_hash"]),
        "TT_LAUNCH_REPO_REVISION": str(payload["repo_revision"]),
        "TT_LAUNCH_PAYLOAD_PATH": str(payload["paths"]["payload_path"]),
    }


def _resolved_environment_readback(
    spec: Mapping[str, Any],
    payload: Mapping[str, Any],
    actual_env: Mapping[str, str] | None = None,
) -> dict[str, dict[str, str]]:
    sources = spec.get("winning_sources") or {}
    result: dict[str, dict[str, str]] = {}
    for key, frozen_value in sorted((payload.get("base_job_env") or {}).items()):
        actual_value = str((actual_env or {}).get(key, frozen_value))
        if actual_value != str(frozen_value):
            raise LaunchError(f"resolved runtime changed spec-owned environment key {key}")
        result[key] = {
            "value": actual_value,
            "owner": "spec_owned",
            "source": str(sources.get(key, "resolved_derivation")),
            "verification": "executor_injected",
        }
    return result


def execute_payload(path: Path, *, source_env: Mapping[str, str] | None = None) -> int:
    payload = load_payload(path)
    with exclusive_run(payload["paths"]["run_dir"]) as lock_fd:
        return _execute_payload_locked(path, source_env=source_env, lock_fd=lock_fd)


def _preflight_cpu_pool_runtime(root: Path, env: Mapping[str, str]) -> dict[str, Any]:
    """Check the fixed Bridge shim's actual interpreter before asking Slurm for resources."""
    paths = site_paths(env)
    target = Path(paths["MAMBA_ROOT_PREFIX"]) / "envs" / paths["SLIME_ENV_NAME"] / "bin/python"
    if not target.is_absolute() or not target.is_file():
        raise LaunchError(f"CPU runtime preflight: target Bridge interpreter is unavailable: {target}")
    probe_env = dict(env)
    probe_env["PYTHONNOUSERSITE"] = "1"
    probe_env["PYTHONPATH"] = os.pathsep.join((str(root), str(root / "openevolve_adapted")))
    try:
        probe = subprocess.run(
            [str(target), str(root / "scripts/config/cpu_backend_runtime.py"),
             "--repo-root", str(root), "--json"],
            cwd=root, env=probe_env, capture_output=True, text=True, timeout=30, check=False,
        )
    except (OSError, subprocess.TimeoutExpired) as exc:
        raise LaunchError(f"CPU runtime preflight could not inspect {target}: {exc}") from exc
    if probe.returncode:
        raise LaunchError(f"CPU runtime preflight failed before submission ({target}): "
                          + probe.stderr[-8192:])
    try:
        paths = json.loads(probe.stdout)
        if not isinstance(paths, dict) or not paths.get("TT_CPU_BACKEND_SCIENTIFIC_DEPS"):
            raise ValueError("missing discovered scientific dependency root")
    except (ValueError, TypeError) as exc:
        raise LaunchError(f"CPU runtime preflight returned invalid paths from {target}") from exc
    explicit = env.get("TT_CPU_SCIENTIFIC_DEPS", "")
    return {"target_python": str(target), "dependency_source": "explicit_directory" if explicit else "interpreter",
            "explicit_dependency_directory": explicit or None, "runtime_paths": paths}


def submit_payload(
    path: Path, *, dry_run: bool = False, source_env: Mapping[str, str] | None = None,
    qos: str | None = None, hold: bool = False, account: str | None = None,
    partition: str | None = None, cpu_partition: str | None = None,
) -> dict[str, Any]:
    """Submit the frozen two-component resource request through the existing shim."""
    payload = load_payload(path)
    _validate_payload_location(path, payload)
    _validate_spec(payload)
    _validate_payload_evidence(payload)
    _validate_checkout_binding(payload)
    _validate_method_binding(payload)
    _validate_task_binding(payload, verify_files=True)
    _validate_model_binding(payload)
    _validate_cpu_pool_binding(payload, verify_files=True)
    _validate_resume_contract(payload)
    try:
        argv = cpu_pool_submission_argv(payload, qos=qos, account=account,
                                        partition=partition, cpu_partition=cpu_partition)
    except ValueError as exc:
        raise LaunchError(str(exc)) from exc
    if hold:
        argv.insert(1, "--hold")
    root = Path(payload["repo_root_realpath"])
    result: dict[str, Any] = {"argv": argv, "cwd": str(root), "dry_run": dry_run,
                              "environment_policy": "remove inherited SBATCH_* defaults"}
    if dry_run:
        return result
    if (path.parent / "submission.json").exists():
        raise LaunchError("payload has already been claimed for execution")
    receipt_path = path.parent / "scheduler_submission.json"
    if receipt_path.exists():
        raise LaunchError("payload already has a scheduler submission; inspect its receipt before retrying")
    env = dict(os.environ if source_env is None else source_env)
    env = {key: value for key, value in env.items() if not key.startswith("SBATCH_")}
    runtime_preflight = _preflight_cpu_pool_runtime(root, env)
    receipt = {"schema_version": 1, "payload_hash": payload["payload_hash"],
               "argv": argv, "status": "submitting", "started_at": time.time(),
               "cpu_runtime_preflight": runtime_preflight}
    try:
        with receipt_path.open("x", encoding="utf-8") as handle:
            json.dump(receipt, handle, indent=2)
            handle.write("\n")
    except FileExistsError as exc:
        raise LaunchError("payload already has a scheduler submission; inspect its receipt before retrying") from exc
    (root / "logs").mkdir(exist_ok=True)
    try:
        submitted = subprocess.run(argv, cwd=root, env=env, capture_output=True,
                                   text=True, timeout=60, check=False)
    except (OSError, subprocess.TimeoutExpired) as exc:
        receipt.update(status="unknown", finished_at=time.time(), error=type(exc).__name__)
        _write_json(receipt_path, receipt)
        raise LaunchError("scheduler submission outcome is unknown; inspect the receipt and scheduler before retrying") from exc
    receipt.update(finished_at=time.time(), returncode=submitted.returncode,
                   stdout=submitted.stdout.strip(), stderr=submitted.stderr.strip())
    if submitted.returncode:
        receipt["status"] = "rejected"
        _write_json(receipt_path, receipt)
        raise LaunchError(f"sbatch rejected the CPU pool request: {submitted.stderr.strip()}")
    job_id = submitted.stdout.strip().split(";", 1)[0]
    if re.fullmatch(r"[1-9][0-9]*", job_id) is None:
        receipt["status"] = "unknown"
        _write_json(receipt_path, receipt)
        raise LaunchError("sbatch returned an unexpected job ID; inspect the scheduler before retrying")
    receipt.update(status="accepted", slurm_job_id=job_id)
    _write_json(receipt_path, receipt)
    result.update(slurm_job_id=job_id, receipt_path=str(receipt_path))
    return result


def _execute_payload_locked(path: Path, *, source_env: Mapping[str, str] | None = None, lock_fd: int) -> int:
    source_env = dict(os.environ if source_env is None else source_env)
    if str(source_env.get("SLURM_RESTART_COUNT", "0")) not in {"", "0"}:
        raise LaunchError("requeue_not_supported_fresh_only")
    payload = load_payload(path)
    _validate_payload_location(path, payload)
    spec = _validate_spec(payload)
    _validate_payload_evidence(payload)
    binding = _validate_checkout_binding(payload)
    _validate_method_binding(payload)
    _validate_task_binding(payload, verify_files=True)
    _validate_model_binding(payload)
    _validate_cpu_pool_binding(payload, verify_files=True)
    _validate_resume_contract(payload)
    resume = payload.get("resume")
    if resume is None:
        _fresh_only_preflight(payload)
    _validate_gpu_phased_runtime_allocation(payload, source_env)
    cpu_pool_allocation = None
    if payload.get("cpu_pool") is not None:
        try:
            cpu_pool_allocation = validate_cpu_pool_allocation(payload["cpu_pool"], source_env)
        except (OSError, TypeError, ValueError, subprocess.TimeoutExpired) as exc:
            raise LaunchError(f"CPU pool allocation validation failed: {exc}") from exc

    claim_path = path.parent / "submission.json"
    claim = {
        "schema_version": SUBMISSION_SCHEMA,
        "launch_run_id": payload["launch_run_id"],
        "payload_hash": payload["payload_hash"],
        "slurm_job_id": source_env.get("SLURM_JOB_ID") or None,
        "claimed_at": time.time(),
    }
    try:
        with claim_path.open("x", encoding="utf-8") as handle:
            json.dump(claim, handle, ensure_ascii=True, indent=2, sort_keys=True)
            handle.write("\n")
    except FileExistsError as exc:
        raise LaunchError("payload has already been claimed for execution") from exc

    if resume is not None:
        source_paths = ({key: payload["base_job_env"][key] for key in
                         ("INITIAL_PROGRAM", "EVALUATOR_FILE", "CONFIG_YAML", "MODEL_SCRIPT_PATH")}
                        if resume.get("source_checkout_override") or resume.get("task_input") else None)
        prepare_resume(resume["checkpoint_path"], payload["launch_run_id"],
                       **({"runtime_source_paths": source_paths} if source_paths is not None else {}))

    readback_path = Path(str(payload["paths"]["readback_path"]))
    argv_path = readback_path.parent / "train_argv.nul"
    _write_argv_nul(argv_path, payload["train_argv"])
    env = inherited_environment(source_env)
    env.update({str(key): str(value) for key, value in payload["base_job_env"].items()})
    for key in list(env):
        if key in LEGACY_SELECTOR_ENV or key.startswith("TT_LAUNCH_"):
            env.pop(key, None)
    env.update(_provenance_env(payload))
    env["TT_RESOLVED_LAUNCH"] = "1"
    env["TT_RESOLVED_ARGV_FILE"] = str(argv_path)
    env.pop("SLIME_BACKEND", None)
    if cpu_pool_allocation is not None:
        env.update(cpu_pool_primary_runtime_env(payload["cpu_pool"], cpu_pool_allocation))
        env["TT_CPU_POOL_ROOT"] = str(Path(payload["paths"]["run_dir"]) / "cpu_pool")
        env["TT_CPU_POOL_VALIDATED"] = "1"

    aliases = _wandb_aliases(
        {
            "WANDB_ENTITY": env["WANDB_ENTITY"],
            "WANDB_PROJECT": env["WANDB_PROJECT"],
            "WANDB_GROUP": env["WANDB_GROUP"],
        },
        payload["train_argv"],
    )
    readback: dict[str, Any] = {
        "schema_version": LAUNCH_READBACK_SCHEMA,
        "launch_family": LAUNCH_FAMILY,
        "launch_run_id": payload["launch_run_id"],
        "spec_hash": payload["spec_hash"],
        "payload_hash": payload["payload_hash"],
        "train_argv_hash": payload["train_argv_hash"],
        **binding,
        "run_name": payload["run_identity"]["run_name"],
        "payload_path": str(path.resolve()),
        "slurm_job_id": claim["slurm_job_id"],
        "wandb_aliases": aliases,
        "resolved_environment": _resolved_environment_readback(spec, payload, env),
        "shell_asserted_spec_keys": list(SHELL_ASSERTED_SPEC_KEYS),
        "secret_presence": {key: bool(env.get(key)) for key in sorted(INHERITED_SECRET)},
        "status": "running",
        "started_at": time.time(),
    }
    if cpu_pool_allocation is not None:
        readback["cpu_pool_allocation"] = cpu_pool_allocation
    _write_json(readback_path, readback)
    root = Path(str(payload["repo_root_realpath"]))
    try:
        result = subprocess.run(["bash", str(root / "run.sh")], cwd=root, env=env,
                                pass_fds=(lock_fd,), check=False)
    except OSError as exc:
        readback["finished_at"] = time.time()
        readback["exit_code"] = None
        readback["status"] = "failed"
        readback["failure_kind"] = type(exc).__name__
        _write_json(readback_path, readback)
        raise LaunchError(f"resolved runtime could not start: {exc}") from exc
    readback["finished_at"] = time.time()
    readback["exit_code"] = int(result.returncode)
    paused = Path(payload["paths"]["run_dir"]) / "resume/invocations" / payload["launch_run_id"] / "paused.json"
    readback["status"] = ("paused" if paused.is_file() else "complete") if result.returncode == 0 else "failed"
    _write_json(readback_path, readback)
    return int(result.returncode)
