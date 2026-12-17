#!/usr/bin/env python3
"""Render experiment YAML to authoritative shell exports.

Each top-level YAML key must be in ALLOWED_KEYS. The generated shell snippet
sets the configured values explicitly; ambient environment variables cannot
override YAML. A configured null clears that variable.
"""

from __future__ import annotations

import os
import re
import shlex
import sys
from pathlib import Path
from typing import Mapping

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from slime.utils.discovery_site import site_paths


ALLOWED_KEYS = {
    "SAVE_PATH",
    "MODEL_ID",
    "TASK",
    "TASK_CONFIG_PATH",
    "TT_CPU_POOL_CONFIG_PATH",
    "TT_CPU_SCIENTIFIC_DEPS",
    "EXPERIMENT_SHORT_NAME",
    "IS_TRAINING",
    "REWARD_PROCESS_TYPE",
    "SEED",
    "INITIAL_PROGRAM_POSTFIX",
    "NOTE",
    "WANDB_ENTITY",
    "WANDB_PROJECT",
    "MEGATRON_TO_HF_MODE",
    "EXTRA_SLIME_ARGS",
    "OPTIMIZER_SLIME_ARGS",
    "ROLLOUT_SLIME_ARGS",
    "FORCE_DOWNLOAD",
    "ACTOR_NUM_GPUS_PER_NODE",
    "ACTOR_NUM_NODES",
    "PIPELINE_MODEL_PARALLEL_SIZE",
    "EXPERT_MODEL_PARALLEL_SIZE",
    "EXPERT_TENSOR_PARALLEL_SIZE",
    "COLOCATE",
    "SLIME_PG_CPU_PER_BUNDLE",
    "TT_GPU_PHASED_CPUS_PER_TASK",
    "ROLLOUT_NUM_GPUS_PER_ENGINE",
    "TT_SGLANG_SERVER_CONCURRENCY",
    "TT_SGLANG_MEM_FRACTION_STATIC",
    "TT_SGLANG_MAMBA_FULL_MEMORY_RATIO",
    "TT_LOG_PROBS_CHUNK_SIZE",
    "TT_TRAIN_MAX_TOKENS_PER_GPU",
    "TT_LOG_PROBS_MAX_TOKENS_PER_GPU",
    "TT_RECOMPUTE_GRANULARITY",
    "TT_RECOMPUTE_METHOD",
    "TT_RECOMPUTE_NUM_LAYERS",
    "TT_SGLANG_ROUTER_POLICY",
    "TT_SAMPLING_PROFILE",
    "TENSOR_MODEL_PARALLEL_SIZE",
    "CONTEXT_PARALLEL_SIZE",
    "NUM_ROLLOUT",
    "NUM_STEPS_PER_ROLLOUT",
    "TRAIN_LR",
    "TRAIN_WEIGHT_DECAY",
    "TRAIN_ADAM_BETA1",
    "TRAIN_ADAM_BETA2",
    "TRAIN_ADAM_EPS",
    "ROLLOUT_TEMPERATURE",
    "TRAIN_ENTROPY_COEF",
    "TRAIN_EPS_CLIP",
    "TRAIN_EPS_CLIP_HIGH",
    "TRAIN_ATTENTION_DROPOUT",
    "TRAIN_HIDDEN_DROPOUT",
    "TRAIN_ADVANTAGE_ESTIMATOR",
    "TRAIN_OPTIMIZER",
    "TRAIN_LR_DECAY_STYLE",
    "SAVE_INTERVAL",
    "SAVE_HF_PATH",
    "TT_GROUPS_PER_BATCH",
    "TT_GROUP_SIZE",
    "TT_PHASE1_MAX_TOKENS",
    "ROLLOUT_MAX_RESPONSE_LEN",
    "TT_CONTEXT_WINDOW",
    "TT_CONTEXT_BUFFER",
    "TT_OVER_SAMPLING_BATCH_SIZE",
    "TT_EVIDENCE_ENABLED",
    "TT_PARENT_SELECTOR",
    "TT_ALLOCATION_TYPE",
    "TT_LINEAGE_WEIGHTING",
    "TT_LC_LAMBDA",
    "TT_ALLOCATION_LAMBDA_POLICY_JSON",
    "TT_DFT_FRONTIER_PRIOR_C",
    "TT_GPU_MODAL_PREFLIGHT",
    "TT_GPU_MODAL_APP_NAME",
    "TT_GPU_MODAL_APP_NAME_TRIMUL",
    "TT_GPU_MODAL_APP_NAME_MLA_DECODE_NVIDIA",
    "TT_GPU_VERIFIER_BACKEND",
    "TT_GPU_VERIFIER_TARGET",
    "TT_GPU_VERIFIER_CUDA_VISIBLE_DEVICES",
    "TT_GPU_VERIFIER_ALLOW_SHARED_CUDA",
    "TT_GPU_LOCAL_WORKER_TIMEOUT_SECONDS",
    "TT_MAX_CONCURRENT_EVALS",
    "EVAL_CPUS_PER_TASK",
    "ATTENTION_BACKEND",
    "KL_COEF",
    "LORA_ENABLED",
    "LORA_DIM",
    "LORA_ALPHA",
    "LORA_DROPOUT",
    "LORA_TARGET_MODULES",
    "SEQUENCE_PARALLEL_ENABLED",
}


_ENV_REFERENCE_RE = re.compile(r"\$(?:\{([A-Za-z_][A-Za-z0-9_]*)\}|([A-Za-z_][A-Za-z0-9_]*))")


def _expand_registered_variables(
    value: str,
    *,
    expansion_env: Mapping[str, str],
    allowed_variables: frozenset[str],
) -> str:
    def replace(match: re.Match[str]) -> str:
        name = match.group(1) or match.group(2)
        if name not in allowed_variables:
            raise ValueError(f"Environment expansion for {name!r} is not allowed")
        if name not in expansion_env or not expansion_env[name]:
            raise ValueError(f"Environment expansion variable {name!r} is missing")
        return str(expansion_env[name])

    return _ENV_REFERENCE_RE.sub(replace, value)


def _to_shell_value(
    value: object,
    key: str,
    *,
    expansion_env: Mapping[str, str] | None = None,
    allowed_variables: frozenset[str] | None = None,
) -> str:
    if isinstance(value, bool):
        return "True" if value else "False"
    if value is None:
        return ""
    if isinstance(value, str):
        if allowed_variables is not None:
            return _expand_registered_variables(
                value,
                expansion_env=expansion_env or {},
                allowed_variables=allowed_variables,
            )
        return os.path.expandvars(value)
    if isinstance(value, list):
        rendered = []
        for item in value:
            if not isinstance(item, str):
                raise TypeError(
                    f"Unsupported list item type for key '{key}': {type(item).__name__}. "
                    "Only list[str] values are supported."
                )
            rendered.append(
                _to_shell_value(
                    item,
                    key,
                    expansion_env=expansion_env,
                    allowed_variables=allowed_variables,
                )
            )
        return " ".join(rendered)
    if isinstance(value, (int, float)):
        return str(value)
    raise TypeError(
        f"Unsupported value type for key '{key}': {type(value).__name__}. "
        "Only scalar values and list[str] are supported."
    )


def load_unique_yaml(text: str) -> object:
    """Load safe YAML while rejecting ambiguous duplicate mapping keys."""
    try:
        import yaml  # type: ignore
    except ImportError as exc:  # pragma: no cover - dependency failure is environment-specific
        raise RuntimeError("PyYAML is required to parse experiment configs") from exc

    class UniqueKeyLoader(yaml.SafeLoader):
        def construct_mapping(self, node, deep=False):
            self.flatten_mapping(node)
            seen = set()
            for key_node, _ in node.value:
                key = self.construct_object(key_node, deep=deep)
                if key in seen:
                    raise ValueError(
                        f"Duplicate YAML key {key!r} at line {key_node.start_mark.line + 1}"
                    )
                seen.add(key)
            return super().construct_mapping(node, deep=deep)

    return yaml.load(text, Loader=UniqueKeyLoader)


def load_config_mapping(config_path: Path) -> dict[str, object]:
    """Load one experiment YAML using the launcher allowlist."""

    data = load_unique_yaml(config_path.read_text(encoding="utf-8"))
    if data is None:
        return {}
    if not isinstance(data, dict):
        raise ValueError("Experiment config must be a top-level mapping")
    unknown_keys = [str(key) for key in data if key not in ALLOWED_KEYS]
    if unknown_keys:
        raise ValueError("Unknown keys in experiment config: " + ", ".join(sorted(unknown_keys)))
    if "TT_EVIDENCE_ENABLED" in data and type(data["TT_EVIDENCE_ENABLED"]) is not bool:
        raise ValueError("TT_EVIDENCE_ENABLED must be a YAML boolean (true or false)")
    return {str(key): value for key, value in data.items()}


def render_config_values(
    config_path: Path,
    *,
    expansion_env: Mapping[str, str] | None = None,
    allowed_variables: frozenset[str] | None = None,
) -> dict[str, str]:
    """Render YAML values with the same scalar/list/null semantics as the shell codec."""

    rendered: dict[str, str] = {}
    for key, raw_value in load_config_mapping(config_path).items():
        if raw_value is None:
            continue
        rendered[key] = _to_shell_value(
            raw_value,
            key,
            expansion_env=expansion_env,
            allowed_variables=allowed_variables,
        )
    return rendered


def main() -> int:
    if len(sys.argv) != 2:
        print("Usage: yaml_to_shell_exports.py <experiment.yaml>", file=sys.stderr)
        return 2

    config_path = Path(sys.argv[1])
    if not config_path.exists():
        print(f"ERROR: Config file not found: {config_path}", file=sys.stderr)
        return 1

    try:
        data = load_config_mapping(config_path)
        os.environ["DISCOVERY_DATA_ROOT"] = site_paths(os.environ)["DISCOVERY_DATA_ROOT"]
    except Exception as exc:
        print(f"ERROR: Failed to parse YAML '{config_path}': {exc}", file=sys.stderr)
        return 1

    print(f"# Generated from {shlex.quote(str(config_path))}")
    for key, raw_value in data.items():
        if raw_value is None:
            # Match render_config_values: null means absent, including when an
            # unrelated parent environment supplied a previous value.
            print(f"unset {key}")
            continue
        value = _to_shell_value(raw_value, key)
        quoted_value = shlex.quote(value)
        print(f"export {key}={quoted_value}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
