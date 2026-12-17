#!/usr/bin/env python3
"""Production Megatron-Bridge provider for the pinned Qwen3.8-27B text artifact."""

from __future__ import annotations

import logging
import os
from pathlib import Path
from typing import Any

from slime.utils.bridge060_runtime import ATTENTION_PROVIDER_FIELDS, copy_provider_attention


QWEN38_27B_PROVIDER_PATH = (
    "tools.qwen38_27b_bridge.qwen38_27b_bridge_model_provider"
)
EXPECTED_RUNTIME = {
    "tensor_model_parallel_size": 4,
    "pipeline_model_parallel_size": 1,
    "context_parallel_size": 1,
    "expert_model_parallel_size": 1,
    "expert_tensor_parallel_size": 1,
    "seq_length": 32768,
    "mtp_num_layers": 0,
    "fp16": False,
    "bf16": True,
    "sequence_parallel": True,
}

_PROVIDER: Any | None = None
_PROVIDER_KEY: tuple[Any, ...] | None = None

_RUNTIME_PROVIDER_FIELDS = (
    "tensor_model_parallel_size",
    "pipeline_model_parallel_size",
    "context_parallel_size",
    "expert_model_parallel_size",
    "expert_tensor_parallel_size",
    "sequence_parallel",
    "seq_length",
    "params_dtype",
    "pipeline_dtype",
    "fp16",
    "bf16",
    "gradient_accumulation_fusion",
    "recompute_granularity",
    "recompute_method",
    "recompute_num_layers",
)


def _require_runtime(args: Any) -> None:
    mismatches = {
        key: {"expected": expected, "observed": getattr(args, key, None)}
        for key, expected in EXPECTED_RUNTIME.items()
        if key not in ("tensor_model_parallel_size", "sequence_parallel", "seq_length")
        and getattr(args, key, None) != expected
    }
    tp_size = getattr(args, "tensor_model_parallel_size", None)
    if type(tp_size) is not int or tp_size <= 0:
        mismatches["tensor_model_parallel_size"] = {
            "expected": "positive integer", "observed": tp_size
        }
    expected_sequence_parallel = tp_size != 1
    if getattr(args, "sequence_parallel", None) != expected_sequence_parallel:
        mismatches["sequence_parallel"] = {
            "expected": expected_sequence_parallel,
            "observed": getattr(args, "sequence_parallel", None),
        }
    seq_length = getattr(args, "seq_length", None)
    if type(seq_length) is not int or seq_length <= 0:
        mismatches["seq_length"] = {
            "expected": "positive integer", "observed": seq_length
        }
    world_text = os.environ.get("WORLD_SIZE", "")
    world_size = int(world_text) if world_text.isdecimal() else 0
    if world_size <= 0:
        mismatches["WORLD_SIZE"] = {"expected": "positive integer", "observed": world_text}
    if not mismatches:
        model_parallel_size = tp_size * args.pipeline_model_parallel_size * args.context_parallel_size
        if world_size % model_parallel_size:
            mismatches["tensor_model_parallel_size"] = {
                "expected": "WORLD_SIZE divisible by TP*PP*CP",
                "WORLD_SIZE": world_size, "TP*PP*CP": model_parallel_size,
            }
        nodes = getattr(args, "actor_num_nodes", None)
        gpus = getattr(args, "actor_num_gpus_per_node", None)
        if nodes is not None and gpus is not None and world_size != nodes * gpus:
            mismatches["WORLD_SIZE"] = {"expected": nodes * gpus, "observed": world_size}
    if mismatches:
        raise RuntimeError(f"Qwen3.8-27B production runtime mismatch: {mismatches}")


def _copy_runtime_provider_fields(provider: Any, args: Any) -> None:
    for field in _RUNTIME_PROVIDER_FIELDS:
        value = getattr(args, field, None)
        if value is not None or (field.startswith("recompute_") and hasattr(args, field)):
            setattr(provider, field, value)
    copy_provider_attention(provider, args)
    provider.mtp_num_layers = 0
    for source, target in (
        ("decoder_first_pipeline_num_layers", "num_layers_in_first_pipeline_stage"),
        ("decoder_last_pipeline_num_layers", "num_layers_in_last_pipeline_stage"),
    ):
        value = getattr(args, source, None)
        if value is not None:
            setattr(provider, target, value)


def _provider_key(checkpoint: Path, args: Any) -> tuple[Any, ...]:
    """A worker must not reuse a provider across checkpoints or runtime layouts."""

    fields = _RUNTIME_PROVIDER_FIELDS + ATTENTION_PROVIDER_FIELDS + (
        "decoder_first_pipeline_num_layers",
        "decoder_last_pipeline_num_layers",
    )
    return (str(checkpoint), *(getattr(args, field, None) for field in fields))


def _require_finalized_runtime(provider: Any, args: Any) -> None:
    expected_runtime = {
        **EXPECTED_RUNTIME,
        "tensor_model_parallel_size": args.tensor_model_parallel_size,
        "sequence_parallel": args.tensor_model_parallel_size != 1,
        "seq_length": args.seq_length,
    }
    mismatches = {
        key: {"expected": expected, "observed": getattr(provider, key, None)}
        for key, expected in expected_runtime.items()
        if key != "mtp_num_layers" and getattr(provider, key, None) != expected
    }
    if getattr(provider, "mtp_num_layers", 0) != 0:
        mismatches["mtp_num_layers"] = {
            "expected": 0,
            "observed": getattr(provider, "mtp_num_layers", None),
        }
    if mismatches:
        raise RuntimeError(
            f"Qwen3.8-27B finalized provider mismatch: {mismatches}"
        )


def _bind_provider_process_groups(provider: Any, pg_collection: Any) -> None:
    """Bind the process groups supplied by pinned MCore to Bridge 0.6."""

    if pg_collection is None:
        raise RuntimeError(
            "Qwen3.8-27B Bridge provider requires the ProcessGroupCollection "
            "supplied by Megatron-Core get_model"
        )
    provider._pg_collection = pg_collection


def qwen38_27b_bridge_model_provider(
    pre_process: bool = True,
    post_process: bool = True,
    vp_stage: int | None = None,
    config: Any | None = None,
    pg_collection: Any | None = None,
) -> Any:
    """Construct Qwen3.8-27B with configured TP and compatible allocated resources.

    provider.finalize() validates actual HF-derived attention/GDN dimensions.
    """

    global _PROVIDER, _PROVIDER_KEY

    import torch
    from megatron.bridge import AutoBridge
    from megatron.training import get_args

    from slime.utils.qwen38_artifact import validate_shared_artifact

    args = get_args()
    _require_runtime(args)
    checkpoint = Path(args.hf_checkpoint).resolve()
    provider_key = _provider_key(checkpoint, args)
    if _PROVIDER is not None and _PROVIDER_KEY != provider_key:
        raise RuntimeError(
            "Qwen3.8-27B cached provider runtime/checkpoint mismatch; "
            "start a fresh training worker for a different configuration"
        )
    validate_shared_artifact(checkpoint)

    if _PROVIDER is None:
        provider = AutoBridge.from_hf_pretrained(
            checkpoint,
            torch_dtype=torch.bfloat16,
        ).to_megatron_provider(load_weights=False)
        _copy_runtime_provider_fields(provider, args)
        provider.finalize()
        _require_finalized_runtime(provider, args)
        _PROVIDER = provider
        _PROVIDER_KEY = provider_key
        logging.getLogger(__name__).info(
            "QWEN38_27B_PRODUCTION_PROVIDER_READY checkpoint=%s tp=%s pp=1 cp=1 dp=%s seq=%s",
            checkpoint,
            args.tensor_model_parallel_size,
            int(os.environ["WORLD_SIZE"]) // args.tensor_model_parallel_size,
            args.seq_length,
        )
    else:
        _require_finalized_runtime(_PROVIDER, args)

    _bind_provider_process_groups(_PROVIDER, pg_collection)
    kwargs: dict[str, Any] = {
        "pre_process": pre_process,
        "post_process": post_process,
    }
    if vp_stage is not None:
        kwargs["vp_stage"] = vp_stage
    return _PROVIDER.provide(**kwargs)


__all__ = ["QWEN38_27B_PROVIDER_PATH", "qwen38_27b_bridge_model_provider"]
