#!/usr/bin/env python3
"""Distributed-safe Qwen3.8-27B Bridge-LoRA capacity and artifact gate.

The Slurm wrapper runs this program twice: a single-process extraction stage
followed by a four-rank TP4 capacity stage.  This gate deliberately excludes
Ray, SGLang, online weight updates, long-context training, and HF merge export.
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import os
from pathlib import Path
import shutil
import sys
import time
import traceback
from typing import Any

# The capacity wrapper invokes this file directly with PYTHONPATH unset.
if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

# Compatibility exports; the production runtime owns artifact validation.
from slime.utils.qwen38_artifact import (
    ARTIFACT_MARKER_NAME,
    ARTIFACT_MARKER_SCHEMA,
    EXPECTED_TEXT_PARAMETER_COUNT,
    EXPECTED_TEXT_TENSOR_COUNT,
    SOURCE_CONFIG_SHA256,
    SOURCE_INDEX_SHA256,
    SOURCE_MODEL,
    SOURCE_MTP_TENSOR_COUNT,
    SOURCE_REVISION,
    SOURCE_TENSOR_COUNT,
    SOURCE_TEXT_TENSOR_COUNT,
    SOURCE_VISION_TENSOR_COUNT,
    _json_sha256,
    _safetensors_header as _safetensors_header,
    _sha256_file,
    _string_set_sha256,
    _text_artifact_identity,
    validate_shared_artifact,
)

try:
    from tools import bridge060_preflight as common
except ImportError:  # direct ``python tools/...`` execution
    import bridge060_preflight as common


SCHEMA = "bridge060_qwen38_27b_capacity_v1"
SCOPE = "tp4_short_sequence_bridge_lora_parameter_fit_v1"
EXPLICIT_EXCLUSIONS = [
    "long_context_training",
    "production_tt_training",
    "ray",
    "sglang_generation",
    "online_weight_update",
    "hf_merge_export",
]
TP_SIZE = 4
SEQUENCE_LENGTH = 16
LORA_DIM = 32
LORA_ALPHA = 16
LEARNING_RATE = 0.01
MINIMUM_FREE_SCRATCH_BYTES = 150 * 1024**3
# 3 global + 64*4 common + 16*4 full-attention + 48*6 GDN tasks.
# Fused QKV, gated-MLP, and GDN input mappings expand these 611 tasks to
# exact coverage of the 851 canonical HF tensors.
EXPECTED_CONVERSION_TASK_COUNT = 611
EXPECTED_WRAPPER_COUNTS = {
    "linear_qkv": 16,
    "linear_proj": 16,
    "linear_fc1": 64,
    "linear_fc2": 64,
}


def _validate_source_contract(source_model: str, source_revision: str) -> dict[str, Any]:
    from huggingface_hub import hf_hub_download

    config_path = Path(
        hf_hub_download(source_model, "config.json", revision=source_revision)
    )
    index_path = Path(
        hf_hub_download(
            source_model,
            "model.safetensors.index.json",
            revision=source_revision,
        )
    )
    if _sha256_file(config_path) != SOURCE_CONFIG_SHA256:
        raise ValueError("pinned Qwen3.8 source config hash does not match the reviewed checkpoint")
    if _sha256_file(index_path) != SOURCE_INDEX_SHA256:
        raise ValueError("pinned Qwen3.8 source weight index hash does not match the reviewed checkpoint")
    source_config = json.loads(config_path.read_text(encoding="utf-8"))
    weight_map = json.loads(index_path.read_text(encoding="utf-8")).get("weight_map")
    if not isinstance(weight_map, dict) or len(weight_map) != SOURCE_TENSOR_COUNT:
        raise ValueError("pinned Qwen3.8 source index has an unexpected tensor count")
    categories = {
        "text": sum(
            key.startswith("model.language_model.") or key == "lm_head.weight"
            for key in weight_map
        ),
        "vision": sum(key.startswith("model.visual.") for key in weight_map),
        "mtp": sum(key.startswith("mtp.") for key in weight_map),
    }
    if categories != {
        "text": SOURCE_TEXT_TENSOR_COUNT,
        "vision": SOURCE_VISION_TENSOR_COUNT,
        "mtp": SOURCE_MTP_TENSOR_COUNT,
    } or sum(categories.values()) != len(weight_map):
        raise ValueError(f"pinned Qwen3.8 source tensor partition changed: {categories}")
    if source_config.get("architectures") != ["Qwen3_5ForConditionalGeneration"]:
        raise ValueError("pinned Qwen3.8 source architecture changed")
    if source_config.get("model_type") != "qwen3_5":
        raise ValueError("pinned Qwen3.8 source model_type changed")
    return {
        "config_sha256": SOURCE_CONFIG_SHA256,
        "weight_index_sha256": SOURCE_INDEX_SHA256,
        "tensor_count": len(weight_map),
        "tensor_categories": categories,
    }


def _validate_text_loader_diagnostics(
    loading_info: dict[str, Any],
    source_contract: dict[str, Any],
) -> dict[str, Any]:
    """Validate the text load without relying on filtered unexpected keys.

    Transformers filters model-class ignore patterns before returning
    ``unexpected_keys``.  Qwen3.5's causal-LM class ignores the VLM visual and
    MTP prefixes, so the pinned source index is the authority for the excluded
    333 visual and 15 MTP tensors.
    """

    missing_text = [
        key
        for key in loading_info.get("missing_keys", [])
        if not any(token in key.lower() for token in ("vision", "visual", "mtp"))
    ]
    unexpected_non_text = [
        key
        for key in loading_info.get("unexpected_keys", [])
        if not any(token in key.lower() for token in ("vision", "visual", "mtp"))
    ]
    if loading_info.get("error_msgs"):
        raise ValueError(f"HF loader reported errors: {loading_info['error_msgs']}")
    if missing_text:
        raise ValueError(
            f"text extraction left parameters uninitialized: {missing_text[:10]}"
        )
    if unexpected_non_text:
        raise ValueError(
            "text extraction rejected non-vision/non-MTP source tensors: "
            f"{unexpected_non_text[:10]}"
        )

    source_categories = source_contract.get("tensor_categories", {})
    excluded_categories = {
        "vision": source_categories.get("vision"),
        "mtp": source_categories.get("mtp"),
    }
    expected_excluded = {
        "vision": SOURCE_VISION_TENSOR_COUNT,
        "mtp": SOURCE_MTP_TENSOR_COUNT,
    }
    if excluded_categories != expected_excluded:
        raise ValueError(
            "Qwen3.8 source index does not prove the reviewed exclusion set: "
            f"{excluded_categories}"
        )
    return {
        "ignored_source_tensor_count": sum(expected_excluded.values()),
        "ignored_source_tensor_categories": excluded_categories,
    }


def _flatten_hf_param_names(value: Any) -> set[str]:
    if isinstance(value, str):
        return {value}
    if isinstance(value, dict):
        flattened: set[str] = set()
        for nested in value.values():
            flattened.update(_flatten_hf_param_names(nested))
        return flattened
    raise TypeError(f"unsupported Bridge hf_param mapping type: {type(value).__name__}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--stage", required=True, choices=("extract", "capacity", "publish", "validate")
    )
    parser.add_argument("--artifact-root", type=Path, required=True)
    parser.add_argument("--ready-marker", type=Path)
    parser.add_argument("--source-model", default=SOURCE_MODEL)
    parser.add_argument("--source-revision", default=SOURCE_REVISION)
    parser.add_argument("--tensor-model-parallel-size", type=int, default=TP_SIZE)
    parser.add_argument("--sequence-length", type=int, default=SEQUENCE_LENGTH)
    parser.add_argument("--lora-dim", type=int, default=LORA_DIM)
    parser.add_argument("--lora-alpha", type=int, default=LORA_ALPHA)
    parser.add_argument("--learning-rate", type=float, default=LEARNING_RATE)
    parser.add_argument("--shared-artifact", type=Path)
    return parser.parse_args()


def _validate_args(args: argparse.Namespace) -> None:
    if args.source_model != SOURCE_MODEL:
        raise ValueError(f"source model is fixed to {SOURCE_MODEL}, got {args.source_model!r}")
    if args.source_revision != SOURCE_REVISION:
        raise ValueError(
            "source revision is fixed to the reviewed checkpoint: "
            f"expected={SOURCE_REVISION} got={args.source_revision}"
        )
    if args.tensor_model_parallel_size != TP_SIZE:
        raise ValueError(f"capacity gate is fixed to TP={TP_SIZE}")
    if args.sequence_length != SEQUENCE_LENGTH:
        raise ValueError(f"capacity gate is fixed to sequence length {SEQUENCE_LENGTH}")
    if args.lora_dim != LORA_DIM or args.lora_alpha != LORA_ALPHA:
        raise ValueError(f"capacity gate is fixed to LoRA dim/alpha={LORA_DIM}/{LORA_ALPHA}")
    if args.learning_rate != LEARNING_RATE:
        raise ValueError(f"capacity gate is fixed to learning rate {LEARNING_RATE}")
    if args.stage in {"publish", "validate"} and args.shared_artifact is None:
        raise ValueError(f"--shared-artifact is required for stage {args.stage}")
    if args.stage in {"extract", "capacity"} and args.ready_marker is None:
        raise ValueError(f"--ready-marker is required for stage {args.stage}")


def _visible_h200s(expected_count: int) -> list[dict[str, Any]]:
    import torch

    observed_count = torch.cuda.device_count()
    if observed_count != expected_count:
        raise RuntimeError(
            f"expected exactly {expected_count} visible GPUs, got {observed_count}"
        )
    devices = []
    for index in range(observed_count):
        name = torch.cuda.get_device_name(index)
        capability = torch.cuda.get_device_capability(index)
        total_memory = torch.cuda.get_device_properties(index).total_memory
        if "H200" not in name.upper():
            raise RuntimeError(f"GPU {index} is not an H200: {name!r}")
        if capability != (9, 0):
            raise RuntimeError(f"GPU {index} capability is not (9, 0): {capability}")
        if total_memory < 130 * 1024**3:
            raise RuntimeError(f"GPU {index} is not a full-memory H200: {total_memory}")
        devices.append(
            {
                "index": index,
                "name": name,
                "capability": list(capability),
                "total_memory_bytes": total_memory,
            }
        )
    return devices


def _extract_text_artifact(
    source_model: str,
    source_revision: str,
    output_dir: Path,
) -> dict[str, Any]:
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    source_contract = _validate_source_contract(source_model, source_revision)
    output_dir.mkdir(parents=True, exist_ok=False)
    model, loading_info = AutoModelForCausalLM.from_pretrained(
        source_model,
        revision=source_revision,
        dtype=torch.bfloat16,
        low_cpu_mem_usage=True,
        output_loading_info=True,
    )
    config = model.config
    expected_config = {
        "model_type": "qwen3_5_text",
        "num_hidden_layers": 64,
        "hidden_size": 5120,
        "intermediate_size": 17408,
        "vocab_size": 248320,
        "num_attention_heads": 24,
        "num_key_value_heads": 4,
    }
    if type(model).__name__ != "Qwen3_5ForCausalLM":
        raise TypeError(f"expected Qwen3_5ForCausalLM, got {type(model).__name__}")
    if type(config).__name__ != "Qwen3_5TextConfig":
        raise TypeError(f"expected Qwen3_5TextConfig, got {type(config).__name__}")
    mismatched_config = {
        key: {"expected": expected, "observed": getattr(config, key, None)}
        for key, expected in expected_config.items()
        if getattr(config, key, None) != expected
    }
    if mismatched_config:
        raise ValueError(f"unexpected Qwen3.8-27B text config: {mismatched_config}")
    expected_layer_types = [
        layer_type
        for _ in range(16)
        for layer_type in (
            "linear_attention",
            "linear_attention",
            "linear_attention",
            "full_attention",
        )
    ]
    layer_types = list(getattr(config, "layer_types", []))
    if layer_types != expected_layer_types:
        raise ValueError("unexpected Qwen3.8-27B hybrid layer order")
    if bool(getattr(config, "tie_word_embeddings", True)):
        raise ValueError("Qwen3.8-27B unexpectedly ties input and output embeddings")

    exclusion_evidence = _validate_text_loader_diagnostics(
        loading_info,
        source_contract,
    )

    config.mtp_num_hidden_layers = 0
    if hasattr(config, "num_nextn_predict_layers"):
        config.num_nextn_predict_layers = 0
    if hasattr(config, "mtp_num_layers"):
        config.mtp_num_layers = 0

    state_dict = model.state_dict()
    state_keys = sorted(state_dict)
    parameter_count = sum(tensor.numel() for tensor in state_dict.values())
    if len(state_keys) != EXPECTED_TEXT_TENSOR_COUNT:
        raise ValueError(
            "unexpected in-memory 27B text tensor count: "
            f"expected={EXPECTED_TEXT_TENSOR_COUNT} observed={len(state_keys)}"
        )
    if parameter_count != EXPECTED_TEXT_PARAMETER_COUNT:
        raise ValueError(
            "unexpected in-memory 27B text parameter count: "
            f"expected={EXPECTED_TEXT_PARAMETER_COUNT} observed={parameter_count}"
        )
    common._validate_canonical_text_keys(state_keys, "extracted 27B HF model")
    if "lm_head.weight" not in state_keys:
        raise ValueError("untied Qwen3.8-27B model is missing lm_head.weight")
    model.save_pretrained(
        output_dir,
        max_shard_size="2GB",
        save_original_format=False,
    )
    tokenizer = AutoTokenizer.from_pretrained(source_model, revision=source_revision)
    tokenizer.save_pretrained(output_dir)
    del tokenizer, loading_info, state_dict, model
    gc.collect()

    saved_keys = common._saved_tensor_keys(output_dir)
    if len(saved_keys) != EXPECTED_TEXT_TENSOR_COUNT:
        raise ValueError(
            "unexpected saved 27B text tensor count: "
            f"expected={EXPECTED_TEXT_TENSOR_COUNT} observed={len(saved_keys)}"
        )
    common._validate_canonical_text_keys(saved_keys, "saved 27B text artifact")
    if "lm_head.weight" not in saved_keys:
        raise ValueError("saved untied Qwen3.8-27B artifact is missing lm_head.weight")

    reloaded, reload_info = AutoModelForCausalLM.from_pretrained(
        output_dir,
        local_files_only=True,
        dtype=torch.bfloat16,
        low_cpu_mem_usage=True,
        output_loading_info=True,
    )
    reload_errors = {
        key: reload_info.get(key, [])
        for key in ("missing_keys", "unexpected_keys", "mismatched_keys", "error_msgs")
        if reload_info.get(key)
    }
    if reload_errors:
        raise ValueError(f"saved 27B text artifact is not strictly reloadable: {reload_errors}")
    if type(reloaded).__name__ != "Qwen3_5ForCausalLM":
        raise TypeError(f"unexpected text reload class: {type(reloaded).__name__}")
    if getattr(reloaded.config, "mtp_num_hidden_layers", None) != 0:
        raise ValueError("saved 27B text artifact still advertises MTP layers")
    if bool(getattr(reloaded.config, "tie_word_embeddings", True)):
        raise ValueError("saved 27B text artifact unexpectedly tied its embeddings")
    if (
        reloaded.get_input_embeddings().weight.data_ptr()
        == reloaded.get_output_embeddings().weight.data_ptr()
    ):
        raise ValueError("saved 27B text artifact aliased its untied embeddings")
    del reloaded, reload_info
    gc.collect()

    return {
        "model_class": "Qwen3_5ForCausalLM",
        "config_class": "Qwen3_5TextConfig",
        "model_type": "qwen3_5_text",
        "num_hidden_layers": 64,
        "layer_type_counts": {"linear_attention": 48, "full_attention": 16},
        "tie_word_embeddings": False,
        "mtp_num_hidden_layers": 0,
        "in_memory_state_key_count": len(state_keys),
        "parameter_count": parameter_count,
        "tensor_count": len(saved_keys),
        **exclusion_evidence,
        "source_contract": source_contract,
        "artifact": str(output_dir),
    }


def _memory_snapshot(label: str) -> dict[str, Any]:
    import torch

    free_bytes, total_bytes = torch.cuda.mem_get_info()
    return {
        "label": label,
        "allocated_bytes": torch.cuda.memory_allocated(),
        "reserved_bytes": torch.cuda.memory_reserved(),
        "peak_allocated_bytes": torch.cuda.max_memory_allocated(),
        "peak_reserved_bytes": torch.cuda.max_memory_reserved(),
        "driver_free_bytes": free_bytes,
        "driver_total_bytes": total_bytes,
    }


def _run_capacity_gate(
    args: argparse.Namespace,
    text_dir: Path,
    expected_hf_keys: set[str],
) -> dict[str, Any] | None:
    import torch
    import torch.distributed as dist
    from megatron.bridge import AutoBridge
    from megatron.bridge.peft.lora import LoRA
    from megatron.core import parallel_state

    local_rank = int(os.environ.get("LOCAL_RANK", "-1"))
    expected_world_size = args.tensor_model_parallel_size
    if local_rank not in range(expected_world_size):
        raise RuntimeError(f"invalid LOCAL_RANK={local_rank}")
    if int(os.environ.get("WORLD_SIZE", "-1")) != expected_world_size:
        raise RuntimeError(
            f"capacity gate requires WORLD_SIZE={expected_world_size}, "
            f"got {os.environ.get('WORLD_SIZE')!r}"
        )
    torch.cuda.set_device(local_rank)
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()

    bridge = AutoBridge.from_hf_pretrained(text_dir, torch_dtype=torch.bfloat16)
    provider = bridge.to_megatron_provider(load_weights=False)
    provider.tensor_model_parallel_size = expected_world_size
    provider.pipeline_model_parallel_size = 1
    provider.context_parallel_size = 1
    provider.expert_model_parallel_size = 1
    provider.expert_tensor_parallel_size = 1
    provider.sequence_parallel = True
    provider.seq_length = args.sequence_length
    provider.mtp_num_layers = 0
    provider.params_dtype = torch.bfloat16
    provider.pipeline_dtype = torch.bfloat16
    provider.fp16 = False
    provider.bf16 = True
    provider.gradient_accumulation_fusion = False
    provider.finalize()
    model = provider.provide_distributed_model(
        wrap_with_ddp=False,
        mixed_precision_wrapper=None,
    )
    if not dist.is_initialized() or dist.get_world_size() != expected_world_size:
        raise RuntimeError("Bridge did not initialize the expected distributed world")
    rank = dist.get_rank()
    if not parallel_state.model_parallel_is_initialized():
        raise RuntimeError("Bridge did not initialize Megatron model-parallel groups")
    tp_group = parallel_state.get_tensor_model_parallel_group()
    effective_topology = {
        "world_size": dist.get_world_size(),
        "global_rank": rank,
        "tp_world_size": parallel_state.get_tensor_model_parallel_world_size(),
        "tp_rank": parallel_state.get_tensor_model_parallel_rank(),
        "tp_group_world_size": dist.get_world_size(group=tp_group),
        "tp_group_rank": dist.get_rank(group=tp_group),
        "pp_world_size": parallel_state.get_pipeline_model_parallel_world_size(),
        "pp_rank": parallel_state.get_pipeline_model_parallel_rank(),
        "cp_world_size": parallel_state.get_context_parallel_world_size(),
        "cp_rank": parallel_state.get_context_parallel_rank(),
        "dp_world_size": parallel_state.get_data_parallel_world_size(
            with_context_parallel=False
        ),
        "dp_rank": parallel_state.get_data_parallel_rank(with_context_parallel=False),
        "dp_cp_world_size": parallel_state.get_data_parallel_world_size(
            with_context_parallel=True
        ),
        "dp_cp_rank": parallel_state.get_data_parallel_rank(with_context_parallel=True),
    }
    expected_topology = {
        "world_size": TP_SIZE,
        "tp_world_size": TP_SIZE,
        "tp_group_world_size": TP_SIZE,
        "pp_world_size": 1,
        "pp_rank": 0,
        "cp_world_size": 1,
        "cp_rank": 0,
        "dp_world_size": 1,
        "dp_rank": 0,
        "dp_cp_world_size": 1,
        "dp_cp_rank": 0,
    }
    topology_mismatches = {
        key: {"expected": expected, "observed": effective_topology.get(key)}
        for key, expected in expected_topology.items()
        if effective_topology.get(key) != expected
    }
    if topology_mismatches:
        raise RuntimeError(f"effective Megatron topology mismatch: {topology_mismatches}")
    if effective_topology["tp_rank"] != rank or effective_topology["tp_group_rank"] != rank:
        raise RuntimeError(f"unexpected TP/global rank mapping: {effective_topology}")
    snapshots = [_memory_snapshot("model_constructed")]

    lora = LoRA(
        target_modules=common.LORA_TARGETS,
        dim=args.lora_dim,
        alpha=args.lora_alpha,
        dropout=0.0,
    )
    model = lora(model, training=True)
    counts, wrappers = common._wrapper_counts(model)
    if counts != EXPECTED_WRAPPER_COUNTS:
        raise ValueError(
            f"LoRA wrapper contract mismatch: expected={EXPECTED_WRAPPER_COUNTS} got={counts}"
        )
    if len(wrappers) != sum(EXPECTED_WRAPPER_COUNTS.values()):
        raise ValueError(f"unexpected LoRA wrapper total: {len(wrappers)}")
    snapshots.append(_memory_snapshot("lora_attached"))

    conversion_tasks = bridge.get_conversion_tasks(model)
    if not conversion_tasks:
        raise ValueError("Bridge produced no HF/Megatron conversion tasks")
    incomplete_tasks = [
        task
        for task in conversion_tasks
        if task is None
        or task.mapping is None
        or task.megatron_module is None
        or task.param_weight is None
    ]
    if incomplete_tasks:
        raise ValueError(
            "Bridge produced incomplete HF/Megatron conversion tasks: "
            f"{len(incomplete_tasks)} of {len(conversion_tasks)}"
        )
    if len(conversion_tasks) != EXPECTED_CONVERSION_TASK_COUNT:
        raise ValueError(
            "unexpected Bridge conversion task count: "
            f"expected={EXPECTED_CONVERSION_TASK_COUNT} observed={len(conversion_tasks)}"
        )
    mapped_hf_keys: set[str] = set()
    for task in conversion_tasks:
        mapped_hf_keys.update(_flatten_hf_param_names(task.mapping.hf_param))
    if mapped_hf_keys != expected_hf_keys:
        missing = sorted(expected_hf_keys - mapped_hf_keys)
        extra = sorted(mapped_hf_keys - expected_hf_keys)
        raise ValueError(
            "Bridge conversion tasks do not exactly cover the canonical HF artifact: "
            f"missing={missing[:10]} extra={extra[:10]}"
        )
    mapped_hf_key_set_sha256 = _string_set_sha256(mapped_hf_keys)
    bridge.load_hf_weights(model)
    snapshots.append(_memory_snapshot("weights_loaded"))

    named_parameters = [
        (f"chunk{chunk_index}.{name}", parameter)
        for chunk_index, chunk in enumerate(model)
        for name, parameter in chunk.named_parameters()
    ]
    trainable = [(name, parameter) for name, parameter in named_parameters if parameter.requires_grad]
    frozen = [(name, parameter) for name, parameter in named_parameters if not parameter.requires_grad]
    if not trainable:
        raise ValueError("LoRA produced no trainable parameters")
    bad_trainable = [name for name, _ in trainable if "adapter" not in name]
    if bad_trainable:
        raise ValueError(f"non-adapter parameters remain trainable: {bad_trainable[:10]}")
    if any(
        token in name.lower()
        for name, _ in named_parameters
        for token in ("vision", "visual", "mtp")
    ):
        raise ValueError("Megatron model unexpectedly contains vision/MTP parameters")

    device = torch.device("cuda", local_rank)
    vocab_size = int(provider.vocab_size)
    tokens = (torch.arange(args.sequence_length, device=device, dtype=torch.long) + 17).unsqueeze(0)
    tokens.remainder_(vocab_size)
    positions = torch.arange(args.sequence_length, device=device, dtype=torch.long).unsqueeze(0)
    labels = torch.roll(tokens, shifts=-1, dims=1)

    optimizer = torch.optim.AdamW(
        [parameter for _, parameter in trainable],
        lr=args.learning_rate,
        weight_decay=0.0,
    )
    optimizer.zero_grad(set_to_none=True)
    token_losses = model[0](
        input_ids=tokens,
        position_ids=positions,
        attention_mask=None,
        labels=labels,
    )
    loss = token_losses.float().mean()
    loss_is_finite = bool(torch.isfinite(loss).item())
    loss.backward()
    frozen_with_grad = [name for name, parameter in frozen if parameter.grad is not None]
    adapter_grad_norm_sq = sum(
        float(parameter.grad.detach().float().pow(2).sum().item())
        for _, parameter in trainable
        if parameter.grad is not None
    )
    adapter_grad_norm = math.sqrt(adapter_grad_norm_sq)
    wrappers_by_name = {name: wrapper for name, wrapper in wrappers}
    if len(wrappers_by_name) != len(wrappers):
        raise ValueError("LoRA wrapper names are not unique")
    local_target_gradients: dict[str, dict[str, Any]] = {}
    local_active_wrapper_names: set[str] = set()
    for target in EXPECTED_WRAPPER_COUNTS:
        target_wrappers = [
            (name, wrapper) for name, wrapper in wrappers if name.endswith(target)
        ]
        active_names = []
        target_grad_norm_sq = 0.0
        for name, wrapper in target_wrappers:
            wrapper_grad_norm_sq = sum(
                float(parameter.grad.detach().float().pow(2).sum().item())
                for parameter in wrapper.adapter.parameters()
                if parameter.grad is not None
            )
            target_grad_norm_sq += wrapper_grad_norm_sq
            if wrapper_grad_norm_sq > 0.0:
                active_names.append(name)
                local_active_wrapper_names.add(name)
        local_target_gradients[target] = {
            "wrapper_count": len(target_wrappers),
            "active_wrapper_count": len(active_names),
            "adapter_grad_norm": math.sqrt(target_grad_norm_sq),
        }

    local_gradient_attestation = {
        "rank": rank,
        "loss_is_finite": loss_is_finite,
        "frozen_with_grad": frozen_with_grad[:10],
        "adapter_grad_norm": adapter_grad_norm,
        "active_wrapper_names": sorted(local_active_wrapper_names),
        "target_gradients": local_target_gradients,
    }
    gradient_attestations: list[dict[str, Any] | None] = [None] * expected_world_size
    dist.all_gather_object(gradient_attestations, local_gradient_attestation)
    if any(attestation is None for attestation in gradient_attestations):
        raise RuntimeError("gradient attestation all-gather returned an empty rank")
    gathered_gradients = [
        attestation for attestation in gradient_attestations if attestation is not None
    ]
    if sorted(attestation["rank"] for attestation in gathered_gradients) != list(
        range(expected_world_size)
    ):
        raise RuntimeError(f"unexpected gradient attestation ranks: {gathered_gradients}")
    if any(not attestation["loss_is_finite"] for attestation in gathered_gradients):
        raise ValueError("at least one TP rank produced a non-finite training loss")
    if any(attestation["frozen_with_grad"] for attestation in gathered_gradients):
        raise ValueError("a frozen base parameter received a gradient on at least one TP rank")
    if any(not attestation["adapter_grad_norm"] > 0.0 for attestation in gathered_gradients):
        raise ValueError("LoRA adapters received no nonzero gradient on at least one TP rank")

    common_active_names = set(gathered_gradients[0]["active_wrapper_names"])
    for attestation in gathered_gradients[1:]:
        common_active_names.intersection_update(attestation["active_wrapper_names"])
    representative_names: dict[str, str] = {}
    for target in EXPECTED_WRAPPER_COUNTS:
        candidates = sorted(name for name in common_active_names if name.endswith(target))
        if not candidates:
            raise ValueError(
                f"LoRA target {target!r} has no common nonzero-gradient wrapper across TP ranks"
            )
        representative_names[target] = candidates[0]

    adapter_before: dict[str, dict[str, Any]] = {}
    for target in EXPECTED_WRAPPER_COUNTS:
        wrapper = wrappers_by_name[representative_names[target]]
        adapter_before[target] = {
            name: parameter.detach().clone()
            for name, parameter in wrapper.adapter.named_parameters()
        }
    optimizer.step()
    torch.cuda.synchronize()
    target_training_metrics: dict[str, dict[str, Any]] = {}
    for target in EXPECTED_WRAPPER_COUNTS:
        representative_name = representative_names[target]
        wrapper = wrappers_by_name[representative_name]
        adapter_delta = max(
            float(
                (parameter.detach() - adapter_before[target][name])
                .abs()
                .max()
                .item()
            )
            for name, parameter in wrapper.adapter.named_parameters()
        )
        target_training_metrics[target] = {
            **local_target_gradients[target],
            "representative_wrapper": representative_name,
            "representative_adapter_max_delta": adapter_delta,
        }
    snapshots.append(_memory_snapshot("optimizer_step_complete"))

    rank_summary = {
        "rank": rank,
        "local_rank": local_rank,
        "loss": float(loss.item()),
        "adapter_grad_norm": adapter_grad_norm,
        "target_training_metrics": target_training_metrics,
        "local_trainable_parameter_count": sum(parameter.numel() for _, parameter in trainable),
        "local_frozen_parameter_count": sum(parameter.numel() for _, parameter in frozen),
        "conversion_task_count": len(conversion_tasks),
        "mapped_hf_key_count": len(mapped_hf_keys),
        "mapped_hf_key_set_sha256": mapped_hf_key_set_sha256,
        "effective_topology": effective_topology,
        "memory": snapshots,
    }
    rank_summaries: list[dict[str, Any] | None] = [None] * expected_world_size
    dist.all_gather_object(rank_summaries, rank_summary)
    if any(summary is None for summary in rank_summaries):
        raise RuntimeError("capacity summary all-gather returned an empty rank")
    gathered_summaries = [summary for summary in rank_summaries if summary is not None]
    if sorted(summary["rank"] for summary in gathered_summaries) != list(
        range(expected_world_size)
    ):
        raise RuntimeError(f"unexpected capacity summary ranks: {gathered_summaries}")
    expected_key_digest = _string_set_sha256(expected_hf_keys)
    if any(
        summary["conversion_task_count"] != EXPECTED_CONVERSION_TASK_COUNT
        or summary["mapped_hf_key_count"] != EXPECTED_TEXT_TENSOR_COUNT
        or summary["mapped_hf_key_set_sha256"] != expected_key_digest
        for summary in gathered_summaries
    ):
        raise ValueError("conversion coverage differs across TP ranks")
    losses = [summary["loss"] for summary in gathered_summaries]
    loss_tolerance = 1.0e-5 * max(1.0, max(abs(value) for value in losses))
    if max(losses) - min(losses) > loss_tolerance:
        raise ValueError(f"TP rank losses disagree: losses={losses} tolerance={loss_tolerance}")
    for target in EXPECTED_WRAPPER_COUNTS:
        target_rows = [summary["target_training_metrics"][target] for summary in gathered_summaries]
        if len({row["representative_wrapper"] for row in target_rows}) != 1:
            raise ValueError(f"TP ranks selected different {target} representatives: {target_rows}")
        if any(
            row["active_wrapper_count"] < 1
            or not row["adapter_grad_norm"] > 0.0
            or not row["representative_adapter_max_delta"] > 0.0
            for row in target_rows
        ):
            raise ValueError(f"LoRA target {target!r} did not train on every TP rank")
    dist.barrier()
    if rank != 0:
        return None
    return {
        "parallelism": {
            "world_size": expected_world_size,
            "tp": TP_SIZE,
            "pp": 1,
            "cp": 1,
            "dp": 1,
            "validated_from_megatron_process_groups": True,
        },
        "sequence_length": args.sequence_length,
        "lora_dim": args.lora_dim,
        "lora_alpha": args.lora_alpha,
        "wrapper_counts": counts,
        "conversion_task_count": EXPECTED_CONVERSION_TASK_COUNT,
        "mapped_hf_key_count": EXPECTED_TEXT_TENSOR_COUNT,
        "mapped_hf_key_set_sha256": expected_key_digest,
        "rank_loss_tolerance": loss_tolerance,
        "rank_summaries": gathered_summaries,
    }


def _run_extract(args: argparse.Namespace) -> int:
    result_path = args.artifact_root / "extract-result.json"
    text_dir = args.artifact_root / "qwen38-27b-text"
    if text_dir.exists():
        raise FileExistsError(f"text artifact already exists: {text_dir}")
    hf_hub_cache_value = os.environ.get("HF_HUB_CACHE")
    if not hf_hub_cache_value:
        raise ValueError("HF_HUB_CACHE must be pinned by the Slurm wrapper")
    hf_hub_cache = Path(hf_hub_cache_value).resolve()
    if not hf_hub_cache.is_dir():
        raise FileNotFoundError(f"HF Hub cache directory is missing: {hf_hub_cache}")
    if args.artifact_root.stat().st_dev != hf_hub_cache.stat().st_dev:
        raise ValueError(
            "HF cache and 27B artifact root must share the checked scratch filesystem: "
            f"cache={hf_hub_cache} artifact_root={args.artifact_root}"
        )
    disk_before = shutil.disk_usage(args.artifact_root)
    if disk_before.free < MINIMUM_FREE_SCRATCH_BYTES:
        raise RuntimeError(
            "insufficient scratch for cold-cache 27B extraction: "
            f"required={MINIMUM_FREE_SCRATCH_BYTES} free={disk_before.free}"
        )
    marker = common._load_and_validate_ready_marker(args.ready_marker)
    ready_marker_sha256 = _sha256_file(args.ready_marker)
    result = {
        "schema": SCHEMA,
        "stage": "extract",
        "status": "running",
        "scope": SCOPE,
        "explicit_exclusions": EXPLICIT_EXCLUSIONS,
        "source_model": args.source_model,
        "source_revision": args.source_revision,
        "artifact_root": str(args.artifact_root),
    }
    common._write_json_atomic(result_path, result)
    try:
        result["environment_marker"] = marker
        result["installed_environment"] = common._validate_installed_environment(marker)
        result["ready_marker_sha256"] = ready_marker_sha256
        result["visible_gpus"] = _visible_h200s(TP_SIZE)
        result["hf_hub_cache"] = str(hf_hub_cache)
        result["scratch_free_bytes_before"] = disk_before.free
        result["text_extraction"] = _extract_text_artifact(
            args.source_model,
            args.source_revision,
            text_dir,
        )
        result["text_artifact_identity"] = _text_artifact_identity(text_dir)
        result["scratch_free_bytes_after"] = shutil.disk_usage(args.artifact_root).free
        result["status"] = "artifact_prepared"
        common._write_json_atomic(result_path, result)
        print(f"[bridge060-qwen38-27b] ARTIFACT_PREPARED result={result_path}")
        return 0
    except BaseException as exc:
        result.update(
            status="failed",
            error_type=type(exc).__name__,
            error=str(exc),
            traceback=traceback.format_exc(),
        )
        common._write_json_atomic(result_path, result)
        raise


def _run_capacity(args: argparse.Namespace) -> int:
    result_path = args.artifact_root / "preflight-result.json"
    extract_result_path = args.artifact_root / "extract-result.json"
    text_dir = args.artifact_root / "qwen38-27b-text"
    extract_result_sha256 = _sha256_file(extract_result_path)
    extract_result = json.loads(extract_result_path.read_text())
    if extract_result.get("schema") != SCHEMA or extract_result.get("status") != "artifact_prepared":
        raise ValueError("27B extraction stage did not complete successfully")
    if (
        extract_result.get("source_model") != args.source_model
        or extract_result.get("source_revision") != args.source_revision
        or extract_result.get("artifact_root") != str(args.artifact_root)
    ):
        raise ValueError("27B extraction identity does not match the capacity stage")
    if extract_result.get("scope") != SCOPE:
        raise ValueError("27B extraction scope does not match the capacity stage")
    marker = common._load_and_validate_ready_marker(args.ready_marker)
    installed_environment = common._validate_installed_environment(marker)
    ready_marker_sha256 = _sha256_file(args.ready_marker)
    if extract_result.get("ready_marker_sha256") != ready_marker_sha256:
        raise ValueError("environment ready marker changed after 27B extraction")
    if extract_result.get("environment_marker") != marker:
        raise ValueError("capacity stage environment marker differs from extraction")
    if extract_result.get("installed_environment") != installed_environment:
        raise ValueError("capacity stage installed environment differs from extraction")
    text_keys = common._saved_tensor_keys(text_dir)
    if len(text_keys) != EXPECTED_TEXT_TENSOR_COUNT or "lm_head.weight" not in text_keys:
        raise ValueError("27B text artifact no longer matches its tensor contract")
    common._validate_canonical_text_keys(text_keys, "capacity-stage 27B text artifact")
    text_artifact_identity = _text_artifact_identity(text_dir)
    if extract_result.get("text_artifact_identity") != text_artifact_identity:
        raise ValueError("27B text artifact identity changed after extraction")
    started = time.time()
    rank = int(os.environ.get("RANK", "-1"))
    distributed_cleanup_complete = False
    try:
        gate = _run_capacity_gate(args, text_dir, set(text_keys))
        if _sha256_file(extract_result_path) != extract_result_sha256:
            raise ValueError("27B extraction result changed during the capacity gate")
        if _text_artifact_identity(text_dir) != text_artifact_identity:
            raise ValueError("27B text artifact changed during the capacity gate")
        common._cleanup_distributed(strict=True)
        distributed_cleanup_complete = True
        if rank == 0:
            result = {
                "schema": SCHEMA,
                "stage": "capacity",
                "status": "gate_computation_passed_pending_torchrun",
                "scope": SCOPE,
                "explicit_exclusions": EXPLICIT_EXCLUSIONS,
                "source_model": args.source_model,
                "source_revision": args.source_revision,
                "artifact_root": str(args.artifact_root),
                "text_artifact": str(text_dir),
                "elapsed_seconds": time.time() - started,
                "provenance": {
                    "ready_marker_sha256": ready_marker_sha256,
                    "installed_environment_sha256": _json_sha256(installed_environment),
                    "extract_result_sha256": extract_result_sha256,
                    "text_artifact_identity": text_artifact_identity,
                },
                "capacity_gate": gate,
            }
            common._write_json_atomic(result_path, result)
            print(f"[bridge060-qwen38-27b] GATE_PASS result={result_path}")
        return 0
    except BaseException as exc:
        if rank in (-1, 0):
            common._write_json_atomic(
                result_path,
                {
                    "schema": SCHEMA,
                    "stage": "capacity",
                    "status": "failed",
                    "scope": SCOPE,
                    "explicit_exclusions": EXPLICIT_EXCLUSIONS,
                    "source_model": args.source_model,
                    "source_revision": args.source_revision,
                    "artifact_root": str(args.artifact_root),
                    "elapsed_seconds": time.time() - started,
                    "error_type": type(exc).__name__,
                    "error": str(exc),
                    "traceback": traceback.format_exc(),
                },
            )
        raise
    finally:
        if not distributed_cleanup_complete:
            common._cleanup_distributed(strict=False)


def _run_publish(args: argparse.Namespace) -> int:
    assert args.shared_artifact is not None
    source_dir = args.artifact_root / "qwen38-27b-text"
    result_path = args.artifact_root / "preflight-result.json"
    extract_result_path = args.artifact_root / "extract-result.json"
    capacity_result = json.loads(result_path.read_text(encoding="utf-8"))
    if (
        capacity_result.get("schema") != SCHEMA
        or capacity_result.get("status") != "gate_passed_pending_slurm_completion"
    ):
        raise ValueError("Qwen3.8 capacity gate has not passed; refusing artifact publication")
    extract_result = json.loads(extract_result_path.read_text(encoding="utf-8"))
    source_contract = extract_result.get("text_extraction", {}).get("source_contract")
    if source_contract is None:
        raise ValueError("Qwen3.8 extract result lacks the pinned source contract")
    if capacity_result.get("provenance", {}).get("text_artifact_identity") != _text_artifact_identity(source_dir):
        raise ValueError("Qwen3.8 text artifact changed after the capacity gate")

    target = args.shared_artifact.resolve()
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.exists():
        validated = validate_shared_artifact(target)
        print(
            "[bridge060-qwen38-27b] ARTIFACT_REUSED "
            f"artifact={target} tensors={validated['artifact_identity']['tensor_count']}"
        )
        return 0
    if source_dir.stat().st_dev != target.parent.stat().st_dev:
        raise ValueError("Qwen3.8 job artifact and shared artifact must use one filesystem")

    temporary = target.parent / f".{target.name}.tmp.{os.getpid()}"
    if temporary.exists():
        raise FileExistsError(f"Qwen3.8 publication temporary path already exists: {temporary}")
    os.replace(source_dir, temporary)
    try:
        identity = _text_artifact_identity(temporary)
        marker = {
            "schema": ARTIFACT_MARKER_SCHEMA,
            "source_model": SOURCE_MODEL,
            "source_revision": SOURCE_REVISION,
            "source_contract": source_contract,
            "artifact_identity": identity,
            "capacity_result_sha256": _sha256_file(result_path),
            "published_at_unix_s": time.time(),
        }
        common._write_json_atomic(temporary / ARTIFACT_MARKER_NAME, marker)
        if _text_artifact_identity(temporary) != identity:
            raise ValueError("Qwen3.8 artifact changed while its marker was written")
        os.replace(temporary, target)
    except BaseException:
        if temporary.exists() and not source_dir.exists():
            os.replace(temporary, source_dir)
        raise
    validate_shared_artifact(target)
    print(f"[bridge060-qwen38-27b] ARTIFACT_PUBLISHED artifact={target}")
    return 0


def _run_validate(args: argparse.Namespace) -> int:
    assert args.shared_artifact is not None
    validated = validate_shared_artifact(args.shared_artifact)
    print(
        "[bridge060-qwen38-27b] ARTIFACT_VALID "
        f"artifact={args.shared_artifact.resolve()} "
        f"tensors={validated['artifact_identity']['tensor_count']}"
    )
    return 0


def main() -> int:
    args = parse_args()
    _validate_args(args)
    args.artifact_root.mkdir(parents=True, exist_ok=True)
    args.artifact_root = args.artifact_root.resolve()
    if args.ready_marker is not None:
        args.ready_marker = args.ready_marker.resolve()
    if args.stage == "extract":
        return _run_extract(args)
    if args.stage == "capacity":
        return _run_capacity(args)
    if args.stage == "publish":
        return _run_publish(args)
    return _run_validate(args)


if __name__ == "__main__":
    raise SystemExit(main())
