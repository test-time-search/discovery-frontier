#!/usr/bin/env python3
"""End-to-end Qwen3.5 dense LoRA preflight for Megatron Bridge 0.6.0.

This is deliberately a phase-1 gate. It validates a single-GPU, short-sequence
HF -> Megatron -> LoRA train step -> merged HF round trip. It does not claim
that SGLang/Ray online weight updates, TP>1, checkpoint resume, long context,
MTP, or Qwen3.8-27B are ready.
"""

from __future__ import annotations

import argparse
from contextlib import ExitStack
import fcntl
import gc
import hashlib
import inspect
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import time
import traceback
from typing import Any


DEFAULT_SOURCE_MODEL = "Qwen/Qwen3.5-0.8B"
DEFAULT_SOURCE_REVISION = "2fc06364715b967f1860aea9cf38778875588b17"
# Keep direct script/file-loader use working without an installed Slime package.
if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

# Compatibility exports: validation is owned by the production runtime.
from slime.utils.bridge060_environment import (
    EXPECTED_ENV_NAME as EXPECTED_ENV_NAME,
    EXPECTED_COMMITS as EXPECTED_COMMITS,
    EXPECTED_OVERLAY as EXPECTED_OVERLAY,
    EXPECTED_CUDA_RUNTIME_VERSIONS as EXPECTED_CUDA_RUNTIME_VERSIONS,
    EXPECTED_SGLANG_OVERLAY as EXPECTED_SGLANG_OVERLAY,
    EXPECTED_CU129_CONSTRAINTS as EXPECTED_CU129_CONSTRAINTS,
    EXPECTED_CUDA_CONTRACT as EXPECTED_CUDA_CONTRACT,
    EXPECTED_TRANSFORMER_ENGINE_BUILD as EXPECTED_TRANSFORMER_ENGINE_BUILD,
    _resolve_nccl_header_contract as _resolve_nccl_header_contract,
    _resolve_cudnn_header_contract as _resolve_cudnn_header_contract,
    _resolve_cuda_header_contract as _resolve_cuda_header_contract,
    _load_and_validate_ready_marker as _load_and_validate_ready_marker,
    _optional_distribution_version as _optional_distribution_version,
    _validate_tms_environment as _validate_tms_environment,
    _validate_apex_environment as _validate_apex_environment,
    _validate_installed_environment as _validate_installed_environment,
)
from slime.utils.qwen38_artifact import _saved_tensor_keys as _saved_tensor_keys


LORA_TARGETS = ["linear_qkv", "linear_proj", "linear_fc1", "linear_fc2"]
EXPECTED_WRAPPER_COUNTS = {
    "linear_qkv": 6,
    "linear_proj": 6,
    "linear_fc1": 24,
    "linear_fc2": 24,
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run the Bridge 0.6.0 Qwen3.5-0.8B LoRA round-trip gate."
    )
    parser.add_argument("--artifact-root", type=Path, required=True)
    parser.add_argument("--ready-marker", type=Path, required=True)
    parser.add_argument("--source-model", default=DEFAULT_SOURCE_MODEL)
    parser.add_argument("--source-revision", default=DEFAULT_SOURCE_REVISION)
    parser.add_argument("--sequence-length", type=int, default=16)
    parser.add_argument("--lora-dim", type=int, default=32)
    parser.add_argument("--lora-alpha", type=int, default=16)
    parser.add_argument("--learning-rate", type=float, default=1.0e-2)
    return parser.parse_args()


def _reject_non_text_keys(keys: list[str], label: str) -> None:
    rejected = [
        key
        for key in keys
        if any(token in key.lower() for token in ("vision", "visual", "mtp"))
    ]
    if rejected:
        raise ValueError(f"{label} contains vision/MTP tensors: {rejected[:10]}")


def _validate_canonical_text_keys(keys: list[str], label: str) -> None:
    _reject_non_text_keys(keys, label)
    legacy_prefix_keys = [key for key in keys if key.startswith("model.language_model.")]
    if legacy_prefix_keys:
        raise ValueError(
            f"{label} uses the unified-checkpoint model.language_model prefix: "
            f"{legacy_prefix_keys[:10]}"
        )
    required_keys = {"model.embed_tokens.weight", "model.norm.weight"}
    missing_keys = sorted(required_keys.difference(keys))
    if missing_keys:
        raise ValueError(f"{label} is missing canonical text tensors: {missing_keys}")


def _lora_target_group(key: str) -> str | None:
    suffix_groups = {
        ".self_attn.q_proj.weight": "linear_qkv",
        ".self_attn.k_proj.weight": "linear_qkv",
        ".self_attn.v_proj.weight": "linear_qkv",
        ".self_attn.o_proj.weight": "linear_proj",
        ".mlp.gate_proj.weight": "linear_fc1",
        ".mlp.up_proj.weight": "linear_fc1",
        ".mlp.down_proj.weight": "linear_fc2",
    }
    return next(
        (group for suffix, group in suffix_groups.items() if key.endswith(suffix)),
        None,
    )
def _artifact_weight_delta(base_dir: Path, candidate_dir: Path) -> dict[str, Any]:
    """Compare two safetensors artifacts without materializing both state dicts."""
    import torch
    from safetensors import safe_open

    with ExitStack() as stack:
        base_handles = [
            stack.enter_context(safe_open(path, framework="pt", device="cpu"))
            for path in sorted(base_dir.glob("*.safetensors"))
        ]
        candidate_handles = [
            stack.enter_context(safe_open(path, framework="pt", device="cpu"))
            for path in sorted(candidate_dir.glob("*.safetensors"))
        ]
        base_index = {key: handle for handle in base_handles for key in handle.keys()}
        candidate_index = {
            key: handle for handle in candidate_handles for key in handle.keys()
        }
        if set(base_index) != set(candidate_index):
            raise ValueError("cannot compare artifacts with different tensor keys")

        maximum = 0.0
        changed = 0
        target_maximum = 0.0
        target_changed = 0
        target_count = 0
        target_groups = {
            target: {"maximum": 0.0, "changed": 0, "tensor_count": 0}
            for target in LORA_TARGETS
        }
        for key in sorted(base_index):
            base = base_index[key].get_tensor(key)
            candidate = candidate_index[key].get_tensor(key)
            if base.shape != candidate.shape:
                raise ValueError(
                    f"artifact tensor shape mismatch for {key}: {base.shape} vs {candidate.shape}"
                )
            delta = float((base.float() - candidate.float()).abs().max().item())
            if not torch.isfinite(torch.tensor(delta)):
                raise ValueError(f"non-finite artifact delta for {key}")
            maximum = max(maximum, delta)
            changed += int(delta > 0.0)
            target_group = _lora_target_group(key)
            if target_group is not None:
                target_count += 1
                target_maximum = max(target_maximum, delta)
                target_changed += int(delta > 0.0)
                group_metrics = target_groups[target_group]
                group_metrics["tensor_count"] += 1
                group_metrics["maximum"] = max(group_metrics["maximum"], delta)
                group_metrics["changed"] += int(delta > 0.0)
        return {
            "maximum": maximum,
            "changed": changed,
            "tensor_count": len(base_index),
            "target_maximum": target_maximum,
            "target_changed": target_changed,
            "target_count": target_count,
            "target_groups": target_groups,
        }


def _extract_text_artifact(
    source_model: str,
    source_revision: str,
    output_dir: Path,
) -> dict[str, Any]:
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    output_dir.mkdir(parents=True, exist_ok=True)
    model, loading_info = AutoModelForCausalLM.from_pretrained(
        source_model,
        revision=source_revision,
        dtype=torch.bfloat16,
        low_cpu_mem_usage=True,
        output_loading_info=True,
    )
    config = model.config
    if type(model).__name__ != "Qwen3_5ForCausalLM":
        raise TypeError(f"expected Qwen3_5ForCausalLM, got {type(model).__name__}")
    if type(config).__name__ != "Qwen3_5TextConfig":
        raise TypeError(f"expected Qwen3_5TextConfig, got {type(config).__name__}")
    if getattr(config, "model_type", None) != "qwen3_5_text":
        raise ValueError(f"expected model_type=qwen3_5_text, got {config.model_type!r}")
    if getattr(config, "num_hidden_layers", None) != 24:
        raise ValueError(f"expected 24 text layers, got {config.num_hidden_layers!r}")
    # Transformers >=5.5 consumes full_attention_interval during config
    # construction, so the persisted contract is the exact layer_types order.
    layer_types = list(getattr(config, "layer_types", []))
    expected_layer_types = [
        layer_type
        for _ in range(6)
        for layer_type in (
            "linear_attention",
            "linear_attention",
            "linear_attention",
            "full_attention",
        )
    ]
    if layer_types != expected_layer_types:
        raise ValueError(
            "unexpected Qwen3.5 hybrid layer order: "
            f"expected={expected_layer_types} got={layer_types}"
        )
    layer_type_counts = {
        "linear_attention": layer_types.count("linear_attention"),
        "full_attention": layer_types.count("full_attention"),
    }
    if layer_type_counts != {"linear_attention": 18, "full_attention": 6}:
        raise ValueError(f"unexpected Qwen3.5 hybrid layer pattern: {layer_type_counts}")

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
        raise ValueError(f"causal extraction left text parameters uninitialized: {missing_text[:10]}")
    if unexpected_non_text:
        raise ValueError(
            "causal extraction rejected non-vision/non-MTP source tensors: "
            f"{unexpected_non_text[:10]}"
        )

    # The causal loader already drops the visual tower. Disable the unified
    # checkpoint's optional MTP head before creating the reusable text artifact.
    config.mtp_num_hidden_layers = 0
    if hasattr(config, "num_nextn_predict_layers"):
        config.num_nextn_predict_layers = 0
    if hasattr(config, "mtp_num_layers"):
        config.mtp_num_layers = 0

    state_keys = sorted(model.state_dict().keys())
    _validate_canonical_text_keys(state_keys, "extracted HF model")
    # Transformers defaults to preserving the source checkpoint namespace.
    # Qwen3.5's source is a unified VLM checkpoint whose text weights live
    # under model.language_model.*, while Bridge's text mapping consumes the
    # canonical Qwen3_5ForCausalLM model.* namespace.
    model.save_pretrained(
        output_dir,
        max_shard_size="2GB",
        save_original_format=False,
    )
    tokenizer = AutoTokenizer.from_pretrained(source_model, revision=source_revision)
    tokenizer.save_pretrained(output_dir)

    saved_keys = _saved_tensor_keys(output_dir)
    _validate_canonical_text_keys(saved_keys, "saved text artifact")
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
        raise ValueError(f"saved text artifact is not strictly reloadable: {reload_errors}")
    if type(reloaded).__name__ != "Qwen3_5ForCausalLM":
        raise TypeError(f"unexpected text reload class: {type(reloaded).__name__}")
    if getattr(reloaded.config, "mtp_num_hidden_layers", None) != 0:
        raise ValueError(
            "saved text artifact still advertises MTP layers: "
            f"{getattr(reloaded.config, 'mtp_num_hidden_layers', None)!r}"
        )
    if not bool(getattr(reloaded.config, "tie_word_embeddings", False)):
        raise ValueError("Qwen3.5-0.8B text artifact unexpectedly untied its embeddings")
    if (
        reloaded.get_input_embeddings().weight.data_ptr()
        != reloaded.get_output_embeddings().weight.data_ptr()
    ):
        raise ValueError("saved text artifact did not restore the tied embedding alias")

    summary = {
        "model_class": type(model).__name__,
        "config_class": type(config).__name__,
        "model_type": config.model_type,
        "num_hidden_layers": config.num_hidden_layers,
        "full_attention_interval": 4,
        "mtp_num_hidden_layers": 0,
        "layer_type_counts": layer_type_counts,
        "in_memory_state_key_count": len(state_keys),
        "tensor_count": len(saved_keys),
        "ignored_source_tensor_count": len(loading_info.get("unexpected_keys", [])),
        "artifact": str(output_dir),
    }
    del reloaded, tokenizer, model
    gc.collect()
    return summary


def _validate_runtime() -> dict[str, Any]:
    import torch
    import transformers

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable")
    if torch.cuda.device_count() != 1:
        raise RuntimeError(f"preflight requires exactly one visible GPU, got {torch.cuda.device_count()}")
    capability = torch.cuda.get_device_capability(0)
    gpu_name = torch.cuda.get_device_name(0)
    gpu_properties = torch.cuda.get_device_properties(0)
    if "H200" not in gpu_name.upper():
        raise RuntimeError(f"preflight requires an H200 GPU, got {gpu_name!r}")
    if capability != (9, 0):
        raise RuntimeError(f"expected H200 capability (9, 0), got {capability}")
    minimum_full_h200_memory = 130 * 1024**3
    if gpu_properties.total_memory < minimum_full_h200_memory:
        raise RuntimeError(
            "preflight requires a full-memory H200 rather than a MIG/vGPU slice: "
            f"observed={gpu_properties.total_memory} "
            f"minimum={minimum_full_h200_memory}"
        )
    visible_devices = os.environ.get("CUDA_VISIBLE_DEVICES", "")
    if any(
        token.strip().upper().startswith("MIG-")
        for token in visible_devices.split(",")
        if token.strip()
    ):
        raise RuntimeError(
            f"preflight does not accept MIG CUDA devices: {visible_devices!r}"
        )
    try:
        mig_modes = [
            line.strip()
            for line in subprocess.check_output(
                [
                    "nvidia-smi",
                    "--query-gpu=mig.mode.current",
                    "--format=csv,noheader",
                ],
                text=True,
            ).splitlines()
            if line.strip()
        ]
    except (OSError, subprocess.CalledProcessError) as exc:
        raise RuntimeError("unable to attest H200 MIG mode with nvidia-smi") from exc
    if not mig_modes or any(mode.lower() != "disabled" for mode in mig_modes):
        raise RuntimeError(
            f"preflight requires MIG disabled on the H200 node, got {mig_modes}"
        )
    if torch.__version__ != "2.13.0+cu129":
        raise RuntimeError(f"expected torch 2.13.0+cu129, got {torch.__version__}")
    if torch.version.cuda != "12.9":
        raise RuntimeError(f"expected CUDA 12.9 torch build, got {torch.version.cuda}")
    if transformers.__version__ != "5.12.1":
        raise RuntimeError(f"expected transformers 5.12.1, got {transformers.__version__}")
    try:
        nvcc_command = shutil.which("nvcc")
        if nvcc_command is None:
            raise FileNotFoundError("nvcc is not on PATH")
        nvcc_path = Path(nvcc_command).resolve()
        nvcc_output = subprocess.check_output([str(nvcc_path), "--version"], text=True)
    except (OSError, subprocess.CalledProcessError) as exc:
        raise RuntimeError("unable to attest the CUDA 12.9 toolkit with nvcc") from exc
    nvcc_match = re.search(r"release\s+([0-9]+\.[0-9]+)", nvcc_output)
    nvcc_release = nvcc_match.group(1) if nvcc_match else None
    if nvcc_release != "12.9":
        raise RuntimeError(f"expected nvcc release 12.9, got {nvcc_release!r}")
    cuda_home = Path(os.environ.get("CUDA_HOME", "")).resolve()
    expected_cuda_home = nvcc_path.parent.parent
    if cuda_home != expected_cuda_home:
        raise RuntimeError(
            f"CUDA_HOME does not match nvcc: CUDA_HOME={cuda_home} "
            f"nvcc_root={expected_cuda_home}"
        )
    cuda_header_contract = _resolve_cuda_header_contract()
    return {
        "python": sys.version.split()[0],
        "torch": torch.__version__,
        "torch_cuda": torch.version.cuda,
        "nvcc": str(nvcc_path),
        "nvcc_release": nvcc_release,
        "cuda_home": str(cuda_home),
        "cuda_header_contract": cuda_header_contract,
        "transformers": transformers.__version__,
        "gpu_name": gpu_name,
        "gpu_capability": list(capability),
        "gpu_total_memory_bytes": gpu_properties.total_memory,
        "minimum_full_h200_memory_bytes": minimum_full_h200_memory,
        "cuda_visible_devices": visible_devices,
        "nvidia_smi_mig_modes": mig_modes,
        "driver_version": torch.cuda.driver_version() if hasattr(torch.cuda, "driver_version") else None,
    }


def _wrapper_counts(model: list[Any]) -> tuple[dict[str, int], list[tuple[str, Any]]]:
    from megatron.bridge.peft.lora_layers import LoRALinear

    wrappers: list[tuple[str, Any]] = []
    for chunk_index, chunk in enumerate(model):
        for name, module in chunk.named_modules():
            if isinstance(module, LoRALinear):
                wrappers.append((f"chunk{chunk_index}.{name}", module))
    counts = {
        target: sum(name.endswith(target) for name, _ in wrappers)
        for target in LORA_TARGETS
    }
    return counts, wrappers


def _validate_logit_equivalence(
    reference: Any,
    candidate: Any,
    label: str,
) -> dict[str, Any]:
    import torch

    if reference.shape != candidate.shape:
        raise ValueError(
            f"{label} logit shape mismatch: "
            f"reference={tuple(reference.shape)} candidate={tuple(candidate.shape)}"
        )
    if not bool(torch.isfinite(reference).all()) or not bool(torch.isfinite(candidate).all()):
        raise ValueError(f"{label} produced non-finite logits")
    delta = (candidate - reference).abs()
    cosine = float(
        torch.nn.functional.cosine_similarity(
            candidate.unsqueeze(0), reference.unsqueeze(0)
        ).item()
    )
    relative_l2 = float(
        torch.linalg.vector_norm(candidate - reference).item()
        / max(
            torch.linalg.vector_norm(candidate).item(),
            torch.linalg.vector_norm(reference).item(),
            1.0e-12,
        )
    )
    if not (cosine >= 0.99):
        raise ValueError(f"{label} logit cosine is too low: {cosine}")
    if not (relative_l2 <= 0.10):
        raise ValueError(f"{label} relative L2 error is too high: {relative_l2}")
    top_token_match = bool(candidate.argmax().item() == reference.argmax().item())
    if not top_token_match:
        raise ValueError(f"{label} changed the top next-token prediction")
    return {
        "cosine": cosine,
        "relative_l2": relative_l2,
        "max_delta": float(delta.max().item()),
        "mean_delta": float(delta.mean().item()),
        "top_token_match": top_token_match,
    }


def _run_bridge_lora_gate(
    text_dir: Path,
    baseline_dir: Path,
    merged_dir: Path,
    sequence_length: int,
    lora_dim: int,
    lora_alpha: int,
    learning_rate: float,
) -> dict[str, Any]:
    import torch
    from megatron.bridge import AutoBridge
    from megatron.bridge.peft.lora import LoRA
    from transformers import AutoModelForCausalLM

    bridge = AutoBridge.from_hf_pretrained(
        text_dir,
        torch_dtype=torch.bfloat16,
    )
    provider = bridge.to_megatron_provider(load_weights=False)
    provider.tensor_model_parallel_size = 1
    provider.pipeline_model_parallel_size = 1
    provider.context_parallel_size = 1
    provider.expert_model_parallel_size = 1
    provider.expert_tensor_parallel_size = 1
    provider.sequence_parallel = False
    provider.seq_length = sequence_length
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
    lora = LoRA(
        target_modules=LORA_TARGETS,
        dim=lora_dim,
        alpha=lora_alpha,
        dropout=0.0,
    )
    model = lora(model, training=True)
    bridge.load_hf_weights(model)

    counts, wrappers = _wrapper_counts(model)
    if counts != EXPECTED_WRAPPER_COUNTS:
        raise ValueError(
            f"LoRA wrapper contract mismatch: expected={EXPECTED_WRAPPER_COUNTS} got={counts}"
        )
    if len(wrappers) != sum(EXPECTED_WRAPPER_COUNTS.values()):
        raise ValueError(f"unexpected LoRA wrapper total: {len(wrappers)}")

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
    if any(token in name.lower() for name, _ in named_parameters for token in ("vision", "visual", "mtp")):
        raise ValueError("Megatron model unexpectedly contains vision/MTP parameters")

    # Export the zero-initialized adapter model before training. Comparing the
    # trained export against this same Megatron round-trip isolates the LoRA
    # merge from ordinary HF<->Megatron BF16 conversion differences.
    baseline_dir.mkdir(parents=True, exist_ok=True)
    bridge.save_hf_pretrained(
        model,
        baseline_dir,
        source_path=text_dir,
        merge_adapter_weights=True,
        show_progress=False,
        weight_dtype=torch.bfloat16,
    )
    baseline_keys = _saved_tensor_keys(baseline_dir)
    _reject_non_text_keys(baseline_keys, "zero-adapter Megatron baseline")
    base_keys = _saved_tensor_keys(text_dir)
    if baseline_keys != base_keys:
        raise ValueError("zero-adapter Megatron baseline changed the text tensor contract")

    device = torch.device("cuda", 0)
    vocab_size = int(provider.vocab_size)
    tokens = (torch.arange(sequence_length, device=device, dtype=torch.long) + 17).unsqueeze(0)
    tokens.remainder_(vocab_size)
    positions = torch.arange(sequence_length, device=device, dtype=torch.long).unsqueeze(0)
    labels = torch.roll(tokens, shifts=-1, dims=1)

    source_hf_model = AutoModelForCausalLM.from_pretrained(
        text_dir,
        local_files_only=True,
        dtype=torch.bfloat16,
        low_cpu_mem_usage=True,
    )
    source_hf_model.to(device)
    source_hf_model.eval()
    for chunk in model:
        chunk.eval()
    with torch.no_grad():
        source_hf_logits = source_hf_model(
            input_ids=tokens,
            position_ids=positions,
            use_cache=False,
        ).logits[0, -1, :].float()
        zero_adapter_megatron_logits = model[0](
            input_ids=tokens,
            position_ids=positions,
            attention_mask=None,
            labels=None,
            runtime_gather_output=True,
        )[0, -1, :vocab_size].float()
    source_import_metrics = _validate_logit_equivalence(
        source_hf_logits,
        zero_adapter_megatron_logits,
        "source HF/zero-adapter Megatron",
    )
    del source_hf_model, source_hf_logits, zero_adapter_megatron_logits
    gc.collect()
    torch.cuda.empty_cache()
    for chunk in model:
        chunk.train()

    optimizer = torch.optim.AdamW(
        [parameter for _, parameter in trainable],
        lr=learning_rate,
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
    if not torch.isfinite(loss):
        raise ValueError(f"non-finite training loss: {loss.item()}")
    loss.backward()

    if any(parameter.grad is not None for _, parameter in frozen):
        raise ValueError("a frozen base parameter received a gradient")
    adapter_grad_norm_sq = 0.0
    for _, parameter in trainable:
        if parameter.grad is not None:
            adapter_grad_norm_sq += float(parameter.grad.detach().float().pow(2).sum().item())
    adapter_grad_norm = adapter_grad_norm_sq**0.5
    if not (adapter_grad_norm > 0.0):
        raise ValueError("LoRA adapters received no nonzero gradient")

    changed_wrapper_name = None
    changed_wrapper = None
    for wrapper_name, wrapper in wrappers:
        if any(
            parameter.grad is not None and bool(torch.count_nonzero(parameter.grad).item())
            for parameter in wrapper.adapter.parameters()
        ):
            changed_wrapper_name = wrapper_name
            changed_wrapper = wrapper
            break
    if changed_wrapper is None:
        raise ValueError("no LoRA wrapper received a nonzero adapter gradient")
    effective_before = changed_wrapper.weight.detach().clone()
    adapter_before = {
        name: parameter.detach().clone()
        for name, parameter in changed_wrapper.adapter.named_parameters()
    }
    optimizer.step()
    torch.cuda.synchronize()

    adapter_delta = max(
        float((parameter.detach() - adapter_before[name]).abs().max().item())
        for name, parameter in changed_wrapper.adapter.named_parameters()
    )
    effective_delta = float(
        (changed_wrapper.weight.detach() - effective_before).abs().max().item()
    )
    if not (adapter_delta > 0.0):
        raise ValueError("optimizer step did not change the selected LoRA adapter")
    if not (effective_delta > 0.0):
        raise ValueError("optimizer step did not change the selected effective LoRA weight")

    for chunk in model:
        chunk.eval()
    with torch.no_grad():
        megatron_last_logits = model[0](
            input_ids=tokens,
            position_ids=positions,
            attention_mask=None,
            labels=None,
            runtime_gather_output=True,
        )[0, -1, :vocab_size].float()

    merged_dir.mkdir(parents=True, exist_ok=True)
    bridge.save_hf_pretrained(
        model,
        merged_dir,
        source_path=text_dir,
        merge_adapter_weights=True,
        show_progress=False,
        weight_dtype=torch.bfloat16,
    )
    merged_keys = _saved_tensor_keys(merged_dir)
    _reject_non_text_keys(merged_keys, "merged HF artifact")
    if merged_keys != base_keys:
        missing = sorted(set(base_keys) - set(merged_keys))
        extra = sorted(set(merged_keys) - set(base_keys))
        raise ValueError(
            "merged HF artifact changed the text tensor contract: "
            f"missing={missing[:10]} extra={extra[:10]}"
        )
    merged_deltas = _artifact_weight_delta(baseline_dir, merged_dir)
    if merged_deltas["target_count"] == 0:
        raise ValueError("merged HF artifact exposes no recognized LoRA target tensors")
    missing_target_groups = [
        target
        for target, metrics in merged_deltas["target_groups"].items()
        if metrics["tensor_count"] == 0
    ]
    if missing_target_groups:
        raise ValueError(
            f"merged HF artifact is missing LoRA target groups: {missing_target_groups}"
        )
    unchanged_target_groups = [
        target
        for target, metrics in merged_deltas["target_groups"].items()
        if metrics["changed"] == 0 or not (metrics["maximum"] > 0.0)
    ]
    if unchanged_target_groups:
        raise ValueError(
            "merged HF artifact contains no update for LoRA target groups relative "
            f"to the zero-adapter Megatron baseline: {unchanged_target_groups}"
        )
    merged_model = AutoModelForCausalLM.from_pretrained(
        merged_dir,
        local_files_only=True,
        dtype=torch.bfloat16,
        low_cpu_mem_usage=True,
    )
    if type(merged_model).__name__ != "Qwen3_5ForCausalLM":
        raise TypeError(f"unexpected merged model class: {type(merged_model).__name__}")
    if getattr(merged_model.config, "model_type", None) != "qwen3_5_text":
        raise ValueError(f"unexpected merged model type: {merged_model.config.model_type!r}")
    if getattr(merged_model.config, "mtp_num_hidden_layers", None) != 0:
        raise ValueError(
            "merged HF artifact reintroduced MTP layers: "
            f"{getattr(merged_model.config, 'mtp_num_hidden_layers', None)!r}"
        )
    merged_model.to(device)
    merged_model.eval()
    with torch.no_grad():
        hf_last_logits = merged_model(
            input_ids=tokens,
            position_ids=positions,
            use_cache=False,
        ).logits[0, -1, :].float()
    merged_export_metrics = _validate_logit_equivalence(
        megatron_last_logits,
        hf_last_logits,
        "trained Megatron/merged HF",
    )

    summary = {
        "provider_class": type(provider).__name__,
        "parallelism": {"tp": 1, "pp": 1, "cp": 1, "ep": 1, "etp": 1},
        "mtp_num_layers": provider.mtp_num_layers,
        "lora_targets": LORA_TARGETS,
        "lora_dim": lora_dim,
        "lora_alpha": lora_alpha,
        "wrapper_counts": counts,
        "trainable_parameter_tensors": len(trainable),
        "trainable_parameter_count": sum(parameter.numel() for _, parameter in trainable),
        "frozen_parameter_count": sum(parameter.numel() for _, parameter in frozen),
        "loss": float(loss.detach().item()),
        "adapter_grad_norm": adapter_grad_norm,
        "changed_wrapper": changed_wrapper_name,
        "adapter_max_delta": adapter_delta,
        "effective_weight_max_delta": effective_delta,
        "source_hf_zero_adapter_megatron_logits": source_import_metrics,
        "zero_adapter_baseline_artifact": str(baseline_dir),
        "merged_weight_max_delta": merged_deltas["maximum"],
        "merged_changed_tensor_count": merged_deltas["changed"],
        "merged_target_weight_max_delta": merged_deltas["target_maximum"],
        "merged_changed_target_tensor_count": merged_deltas["target_changed"],
        "merged_target_tensor_count": merged_deltas["target_count"],
        "merged_target_group_deltas": merged_deltas["target_groups"],
        "merged_tensor_count": len(merged_keys),
        "merged_artifact": str(merged_dir),
        "merged_model_class": type(merged_model).__name__,
        "trained_megatron_merged_hf_logits": merged_export_metrics,
    }
    del merged_model, optimizer, model, bridge
    gc.collect()
    torch.cuda.empty_cache()
    return summary


def _cleanup_distributed(*, strict: bool) -> None:
    errors: list[str] = []
    try:
        from megatron.core import parallel_state

        if parallel_state.is_initialized():
            parallel_state.destroy_model_parallel()
    except Exception as exc:
        errors.append(f"model-parallel cleanup failed: {type(exc).__name__}: {exc}")
        traceback.print_exc()
    try:
        import torch.distributed as dist

        if dist.is_available() and dist.is_initialized():
            dist.destroy_process_group()
    except Exception as exc:
        errors.append(f"process-group cleanup failed: {type(exc).__name__}: {exc}")
        traceback.print_exc()
    if strict and errors:
        raise RuntimeError("; ".join(errors))


def _write_json_atomic(path: Path, payload: dict[str, Any]) -> None:
    temporary = path.with_name(f".{path.name}.tmp.{os.getpid()}")
    try:
        temporary.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def main() -> int:
    args = parse_args()
    args.artifact_root.mkdir(parents=True, exist_ok=True)
    result_path = args.artifact_root / "preflight-result.json"
    started = time.time()
    result: dict[str, Any] = {
        "schema": "bridge060_qwen35_08b_preflight_v9",
        "status": "running",
        "source_model": args.source_model,
        "source_revision": args.source_revision,
        "artifact_root": str(args.artifact_root),
        "sequence_length": args.sequence_length,
        "lora_dim": args.lora_dim,
        "lora_alpha": args.lora_alpha,
        "learning_rate": args.learning_rate,
    }
    _write_json_atomic(result_path, result)
    environment_lock = None
    distributed_cleanup_complete = False

    try:
        if args.sequence_length < 2:
            raise ValueError("--sequence-length must be at least 2")
        if args.source_model != DEFAULT_SOURCE_MODEL:
            raise ValueError(
                f"source model is fixed to {DEFAULT_SOURCE_MODEL}, got {args.source_model!r}"
            )
        if args.source_revision != DEFAULT_SOURCE_REVISION:
            raise ValueError(
                "source revision is fixed to the reviewed checkpoint: "
                f"expected={DEFAULT_SOURCE_REVISION} got={args.source_revision}"
            )

        environment_lock_path = args.ready_marker.resolve().parent / "environment.lock"
        environment_lock = environment_lock_path.open("a+")
        try:
            fcntl.flock(
                environment_lock.fileno(),
                fcntl.LOCK_SH | fcntl.LOCK_NB,
            )
        except BlockingIOError as exc:
            raise RuntimeError(
                f"Bridge 0.6.0 environment setup is active: {environment_lock_path}"
            ) from exc

        text_dir = args.artifact_root / "qwen35-08b-text"
        baseline_dir = args.artifact_root / "qwen35-08b-megatron-baseline"
        merged_dir = args.artifact_root / "qwen35-08b-lora-merged"
        existing_outputs = [
            str(path)
            for path in (text_dir, baseline_dir, merged_dir)
            if path.exists()
        ]
        if existing_outputs:
            raise FileExistsError(
                "artifact root contains output from an earlier attempt; use a new root: "
                f"{existing_outputs}"
            )

        marker = _load_and_validate_ready_marker(args.ready_marker.resolve())
        result["environment_marker"] = marker
        result["installed_environment"] = _validate_installed_environment(marker)
        result["runtime"] = _validate_runtime()
        result["text_extraction"] = _extract_text_artifact(
            args.source_model,
            args.source_revision,
            text_dir,
        )
        result["bridge_lora_gate"] = _run_bridge_lora_gate(
            text_dir,
            baseline_dir,
            merged_dir,
            args.sequence_length,
            args.lora_dim,
            args.lora_alpha,
            args.learning_rate,
        )
        # A successful gate includes clean model-parallel/process-group teardown.
        # The outer Slurm wrapper separately records that torchrun itself returned
        # zero; sacct COMPLETED/0:0 remains the final scheduler-level attestation.
        _cleanup_distributed(strict=True)
        distributed_cleanup_complete = True
        result["status"] = "gate_passed"
        result["elapsed_seconds"] = time.time() - started
        _write_json_atomic(result_path, result)
        print(json.dumps(result, indent=2, sort_keys=True))
        print(f"[bridge060-preflight] GATE_PASS result={result_path}")
        return 0
    except BaseException as exc:
        result["status"] = "failed"
        result["elapsed_seconds"] = time.time() - started
        result["error_type"] = type(exc).__name__
        result["error"] = str(exc)
        result["traceback"] = traceback.format_exc()
        _write_json_atomic(result_path, result)
        print(f"[bridge060-preflight] FAIL result={result_path}", file=sys.stderr)
        raise
    finally:
        if not distributed_cleanup_complete:
            _cleanup_distributed(strict=False)
        if environment_lock is not None:
            environment_lock.close()


if __name__ == "__main__":
    raise SystemExit(main())
