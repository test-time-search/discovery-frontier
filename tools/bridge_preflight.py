#!/usr/bin/env python3
from __future__ import annotations

import argparse
import importlib.util
import os
import shlex
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any

import torch
import torch.distributed as dist
from transformers import AutoConfig, AutoTokenizer

from slime.utils.megatron_bridge_lora import (
    DEFAULT_BRIDGE_LORA_TARGET_MODULES,
    ensure_lora_target_modules_exist,
    import_autobridge,
)
from slime.utils.tt_prompting import (
    build_tt_generation_prompt,
    build_tt_phase2_prefill,
    resolve_tt_stop_token_ids,
)


REPO_ROOT = Path(__file__).resolve().parents[1]
CONVERT_HF_TO_TORCH_DIST_PATH = REPO_ROOT / "tools" / "convert_hf_to_torch_dist.py"
DEFAULT_BUILD_PORT = "12395"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Bridge/provider/tokenizer preflight for official TT models.")
    parser.add_argument("--hf-checkpoint", required=True, help="Path to the HF checkpoint directory.")
    parser.add_argument("--model-script", required=True, help="Path to the model script exposing MODEL_ARGS.")
    parser.add_argument("--renderer-style", required=True, help="TT renderer style.")
    parser.add_argument("--tensor-model-parallel-size", type=int, default=1)
    parser.add_argument("--pipeline-model-parallel-size", type=int, default=1)
    parser.add_argument("--context-parallel-size", type=int, default=1)
    parser.add_argument("--expert-model-parallel-size", type=int, default=1)
    parser.add_argument("--expert-tensor-parallel-size", type=int, default=1)
    parser.add_argument("--actor-num-gpus-per-node", type=int, default=1)
    parser.add_argument("--rollout-num-gpus-per-engine", type=int, default=1)
    parser.add_argument("--bridge060-runtime", action="store_true",
                        help="Use the explicitly selected Bridge 0.6 process-group adapter for model construction.")
    parser.add_argument("--use-lora", action="store_true")
    parser.add_argument("--lora-target-modules", nargs="*", default=None)
    return parser.parse_args()


def _run_bash(command: str) -> bytes:
    completed = subprocess.run(
        ["bash", "-lc", command],
        check=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    return completed.stdout


def _prepend_local_pythonpaths() -> None:
    repo_root_str = str(REPO_ROOT)
    if repo_root_str not in sys.path:
        sys.path.insert(0, repo_root_str)

    megatron_dir = os.environ.get("MEGATRON_DIR")
    if megatron_dir:
        megatron_dir = str(Path(megatron_dir).resolve())
        if Path(megatron_dir).is_dir() and megatron_dir not in sys.path:
            sys.path.insert(0, megatron_dir)
        return

    default_megatron_dir = REPO_ROOT / "Megatron-LM"
    if default_megatron_dir.is_dir():
        default_megatron_dir_str = str(default_megatron_dir)
        if default_megatron_dir_str not in sys.path:
            sys.path.insert(0, default_megatron_dir_str)


def load_model_args_from_script(model_script: Path) -> list[str]:
    command = (
        "set -euo pipefail\n"
        f"source {shlex.quote(str(model_script))}\n"
        'printf "%s\\0" "${MODEL_ARGS[@]}"\n'
    )
    raw = _run_bash(command)
    return [token for token in raw.decode("utf-8").split("\0") if token]


def parse_model_arg_tokens(tokens: list[str]) -> dict[str, Any]:
    parsed: dict[str, Any] = {}
    idx = 0
    while idx < len(tokens):
        token = tokens[idx]
        if not token.startswith("--"):
            idx += 1
            continue
        key = token[2:].replace("-", "_")
        next_token = tokens[idx + 1] if idx + 1 < len(tokens) else None
        if next_token is not None and not next_token.startswith("--"):
            parsed[key] = _coerce_value(next_token)
            idx += 2
        else:
            parsed[key] = True
            idx += 1
    return parsed


def _coerce_value(value: str) -> Any:
    lowered = value.lower()
    if lowered in {"true", "false"}:
        return lowered == "true"
    try:
        return int(value)
    except ValueError:
        try:
            return float(value)
        except ValueError:
            return value


def _text_config(hf_config: Any) -> Any:
    return getattr(hf_config, "text_config", hf_config)


def _provider_attr(provider: Any, *names: str) -> Any:
    for name in names:
        if hasattr(provider, name):
            return getattr(provider, name)
    return None


def _expected_fields(hf_config: Any, provider: Any) -> dict[str, Any]:
    config = _text_config(hf_config)
    return {
        "num_layers": _provider_attr(provider, "num_layers") or getattr(config, "num_hidden_layers", None),
        "hidden_size": _provider_attr(provider, "hidden_size") or getattr(config, "hidden_size", None),
        "num_attention_heads": _provider_attr(provider, "num_attention_heads")
        or getattr(config, "num_attention_heads", None),
        "num_query_groups": _provider_attr(provider, "num_query_groups", "num_key_value_heads")
        or getattr(config, "num_key_value_heads", None),
        "ffn_hidden_size": _provider_attr(provider, "ffn_hidden_size") or getattr(config, "intermediate_size", None),
        "kv_channels": _provider_attr(provider, "kv_channels") or getattr(config, "head_dim", None),
        "vocab_size": _provider_attr(provider, "vocab_size") or getattr(config, "vocab_size", None),
        "rotary_base": _provider_attr(provider, "rotary_base") or getattr(config, "rope_theta", None),
        "num_experts": _provider_attr(provider, "num_moe_experts", "num_experts", "num_local_experts")
        or getattr(config, "num_local_experts", None),
        "moe_router_topk": _provider_attr(provider, "moe_router_topk", "num_experts_per_tok", "experts_per_token")
        or getattr(config, "num_experts_per_tok", None)
        or getattr(config, "experts_per_token", None),
        "untie_embeddings_and_output_weights": _provider_attr(provider, "untie_embeddings_and_output_weights"),
    }


def validate_parser_against_provider(parser_args: dict[str, Any], expected: dict[str, Any], hf_config: Any) -> None:
    errors: list[str] = []
    config = _text_config(hf_config)
    checks = {
        "num_layers": parser_args.get("num_layers"),
        "hidden_size": parser_args.get("hidden_size"),
        "num_attention_heads": parser_args.get("num_attention_heads"),
        "num_query_groups": parser_args.get("num_query_groups"),
        "ffn_hidden_size": parser_args.get("ffn_hidden_size"),
        "kv_channels": parser_args.get("kv_channels"),
        "vocab_size": parser_args.get("vocab_size"),
        "rotary_base": parser_args.get("rotary_base"),
        "num_experts": parser_args.get("num_experts"),
        "moe_router_topk": parser_args.get("moe_router_topk"),
    }
    for field, parser_value in checks.items():
        expected_value = expected.get(field)
        if parser_value is None or expected_value is None:
            continue
        if parser_value != expected_value:
            errors.append(f"{field}: parser={parser_value} expected={expected_value}")

    parser_untied = bool(parser_args.get("untie_embeddings_and_output_weights", False))
    hf_untied = not bool(getattr(config, "tie_word_embeddings", True))
    if parser_untied != hf_untied:
        errors.append(
            "untie_embeddings_and_output_weights: "
            f"parser={parser_untied} expected={hf_untied}"
        )

    if errors:
        raise ValueError("Bridge/model-script mismatch detected: " + "; ".join(errors))


def print_provider_summary(hf_config: Any, provider: Any) -> None:
    config = _text_config(hf_config)
    rope_scaling = getattr(config, "rope_scaling", None)
    provider_summary = {
        "provider_type": type(provider).__name__,
        "tensor_model_parallel_size": _provider_attr(provider, "tensor_model_parallel_size"),
        "sequence_parallel": _provider_attr(provider, "sequence_parallel"),
        "num_layers": _provider_attr(provider, "num_layers"),
        "hidden_size": _provider_attr(provider, "hidden_size"),
        "num_attention_heads": _provider_attr(provider, "num_attention_heads"),
        "num_query_groups": _provider_attr(provider, "num_query_groups", "num_key_value_heads"),
        "ffn_hidden_size": _provider_attr(provider, "ffn_hidden_size"),
        "kv_channels": _provider_attr(provider, "kv_channels"),
        "vocab_size": _provider_attr(provider, "vocab_size"),
        "rotary_base": _provider_attr(provider, "rotary_base"),
        "num_experts": _provider_attr(provider, "num_moe_experts", "num_experts", "num_local_experts"),
        "moe_router_topk": _provider_attr(provider, "moe_router_topk", "num_experts_per_tok", "experts_per_token"),
        "hf_max_position_embeddings": getattr(config, "max_position_embeddings", None),
        "hf_initial_context_length": getattr(config, "initial_context_length", None),
        "hf_rope_scaling": rope_scaling,
        "provider_seq_len_interpolation_factor": _provider_attr(provider, "seq_len_interpolation_factor"),
    }
    print("[bridge_preflight] provider_summary")
    for key, value in provider_summary.items():
        print(f"  - {key}: {value}")


def validate_tokenizer_and_renderer(hf_checkpoint: str, renderer_style: str) -> None:
    tokenizer = AutoTokenizer.from_pretrained(hf_checkpoint, trust_remote_code=True)
    prompt = build_tt_generation_prompt(
        [{"role": "user", "content": "Find a better AC1 construction."}],
        renderer_style,
        tokenizer,
    )
    stop_token_ids = resolve_tt_stop_token_ids(tokenizer, renderer_style)
    phase2_prefill = build_tt_phase2_prefill(tokenizer, renderer_style, [])
    if not prompt:
        raise ValueError("Renderer generated an empty prompt.")
    if stop_token_ids is None or not stop_token_ids:
        raise ValueError("Renderer stop token resolution returned no token ids.")
    print("[bridge_preflight] tokenizer_renderer_ok")
    print(f"  - renderer_style: {renderer_style}")
    print(f"  - stop_token_ids: {stop_token_ids}")
    print(f"  - phase2_prefill_present: {phase2_prefill is not None}")


def _load_convert_module():
    _prepend_local_pythonpaths()
    spec = importlib.util.spec_from_file_location("convert_hf_to_torch_dist_bridge_preflight", CONVERT_HF_TO_TORCH_DIST_PATH)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Failed to load conversion helper from {CONVERT_HF_TO_TORCH_DIST_PATH}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _maybe_destroy_distributed() -> None:
    if dist.is_initialized():
        try:
            from megatron.core import mpu

            if hasattr(mpu, "destroy_model_parallel"):
                mpu.destroy_model_parallel()
        except Exception:
            pass
        dist.destroy_process_group()


def _can_attempt_single_rank_model_build(args: argparse.Namespace, parser_args: dict[str, Any]) -> tuple[bool, str]:
    if not args.use_lora:
        return False, "LoRA is disabled; runtime target-module validation is not needed."
    if not torch.cuda.is_available():
        return False, "CUDA is unavailable; single-rank model build is skipped."
    if int(parser_args.get("num_experts", 0) or 0) > 1:
        return False, "MoE model detected; defer LoRA target-module validation to the runtime gate."
    if any(
        value != 1
        for value in (
            args.tensor_model_parallel_size,
            args.pipeline_model_parallel_size,
            args.context_parallel_size,
            args.expert_model_parallel_size,
            args.expert_tensor_parallel_size,
        )
    ):
        return False, "Requested topology is >1; defer LoRA target-module validation to the runtime gate."
    return True, "single-rank build enabled"


def maybe_run_lora_model_check(args: argparse.Namespace, model_arg_tokens: list[str], parser_args: dict[str, Any]) -> None:
    can_build, reason = _can_attempt_single_rank_model_build(args, parser_args)
    print(f"[bridge_preflight] lora_model_check: {reason}")
    if not can_build:
        return

    try:
        convert_module = _load_convert_module()
    except (ImportError, ModuleNotFoundError) as exc:
        print(f"[bridge_preflight] lora_model_check: skipped (Megatron-LM unavailable: {exc})")
        return
    # MODEL_ARGS also carries Slime runtime options. The conversion helper uses
    # Megatron's parser and builds a model only; it does not compute log-probs.
    # Strip only the known runtime option, retaining every model-build argument.
    runtime_parser = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    runtime_parser.add_argument("--log-probs-chunk-size", type=int)
    _, model_build_tokens = runtime_parser.parse_known_args(model_arg_tokens)
    target_modules = args.lora_target_modules or list(DEFAULT_BRIDGE_LORA_TARGET_MODULES)
    temp_save_dir = tempfile.mkdtemp(prefix="bridge_preflight_save_")
    build_args = [
        "bridge_preflight.py",
        *model_build_tokens,
        "--hf-checkpoint",
        args.hf_checkpoint,
        "--save",
        temp_save_dir,
        "--tensor-model-parallel-size",
        "1",
        "--pipeline-model-parallel-size",
        "1",
        "--context-parallel-size",
        "1",
        "--expert-model-parallel-size",
        "1",
        "--expert-tensor-parallel-size",
        "1",
    ]

    argv_backup = sys.argv[:]
    env_backup = {key: os.environ.get(key) for key in ("WORLD_SIZE", "RANK", "MASTER_ADDR", "MASTER_PORT")}
    try:
        os.environ["WORLD_SIZE"] = "1"
        os.environ["RANK"] = "0"
        os.environ.setdefault("MASTER_ADDR", "127.0.0.1")
        os.environ.setdefault("MASTER_PORT", DEFAULT_BUILD_PORT)
        if not dist.is_initialized():
            dist.init_process_group(backend="nccl")
        torch.cuda.set_device(dist.get_rank() % torch.cuda.device_count())

        sys.argv = build_args
        build_namespace = convert_module.get_args()
        build_namespace.megatron_to_hf_mode = "bridge"
        build_namespace.use_lora = False
        if getattr(args, "bridge060_runtime", False):
            # The conversion parser does not know Slime's frozen actor env.
            # Preserve the explicit runtime selection for the same provider
            # factory used in training; MCore 0.19 supplies config/pg_collection.
            from slime.utils.bridge060_runtime import TRAIN_ENV

            build_namespace.train_env_vars = dict(TRAIN_ENV)

        from megatron.core.enums import ModelType
        from megatron.training.training import get_model

        from slime.backends.megatron_utils.initialize import init
        from slime.backends.megatron_utils.model_provider import get_model_provider_func

        init(build_namespace)
        model = get_model(get_model_provider_func(build_namespace), ModelType.encoder_or_decoder, wrap_with_ddp=False)
        model_chunks = model if isinstance(model, list) else [model]
        for chunk in model_chunks:
            ensure_lora_target_modules_exist(chunk, target_modules)
        print("[bridge_preflight] lora_target_modules_ok")
    finally:
        sys.argv = argv_backup
        _maybe_destroy_distributed()
        shutil.rmtree(temp_save_dir, ignore_errors=True)
        for key, value in env_backup.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value


def main() -> int:
    try:
        args = parse_args()
        model_script = Path(args.model_script).resolve()
        hf_checkpoint = Path(args.hf_checkpoint).resolve()
        if not model_script.exists():
            raise FileNotFoundError(f"Model script not found: {model_script}")
        if not hf_checkpoint.exists():
            raise FileNotFoundError(f"HF checkpoint path not found: {hf_checkpoint}")

        model_arg_tokens = load_model_args_from_script(model_script)
        parser_args = parse_model_arg_tokens(model_arg_tokens)
        print(f"[bridge_preflight] model_script={model_script}")
        print(f"[bridge_preflight] hf_checkpoint={hf_checkpoint}")
        print(f"[bridge_preflight] parser_args={parser_args}")

        hf_config = AutoConfig.from_pretrained(str(hf_checkpoint), trust_remote_code=True)
        AutoBridge = import_autobridge()
        bridge = AutoBridge.from_hf_pretrained(str(hf_checkpoint), trust_remote_code=True)
        provider = bridge.to_megatron_provider(load_weights=False)
        provider.tensor_model_parallel_size = args.tensor_model_parallel_size
        provider.pipeline_model_parallel_size = args.pipeline_model_parallel_size
        if hasattr(provider, "context_parallel_size"):
            provider.context_parallel_size = args.context_parallel_size
        provider.expert_model_parallel_size = args.expert_model_parallel_size
        provider.expert_tensor_parallel_size = args.expert_tensor_parallel_size
        # TP1 has no tensor-parallel group to partition a sequence across.
        # Match the launcher's TP1 policy while preserving TP2/TP4 behavior.
        provider.sequence_parallel = args.tensor_model_parallel_size > 1
        provider.finalize()

        expected = _expected_fields(hf_config, provider)
        validate_parser_against_provider(parser_args, expected, hf_config)
        print_provider_summary(hf_config, provider)
        validate_tokenizer_and_renderer(str(hf_checkpoint), args.renderer_style)
        maybe_run_lora_model_check(args, model_arg_tokens, parser_args)

        print("[bridge_preflight] success")
        return 0
    except subprocess.CalledProcessError as exc:
        detail = ""
        if exc.stderr:
            detail = exc.stderr.decode(errors="replace").strip()
        if detail:
            print(f"[bridge_preflight] FAILED: {exc} - {detail}", file=sys.stderr)
        else:
            print(f"[bridge_preflight] FAILED: {exc}", file=sys.stderr)
        return 1
    except (FileNotFoundError, ImportError, ModuleNotFoundError, RuntimeError, ValueError) as exc:
        print(f"[bridge_preflight] FAILED: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
