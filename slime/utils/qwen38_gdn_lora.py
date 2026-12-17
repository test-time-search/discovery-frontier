"""Qwen3.8 opt-in GDN LoRA checks and Bridge 0.6 checkpoint layout.

Forward and HF export use the pinned official Bridge implementation. Its GDN
export already splits the fused input projection into QKV, z, b and a. The
adapter checkpoint needs the same six-way TP layout as MCore's base in_proj;
Bridge 0.6 currently only supplies a Mamba-specific adapter checkpoint split.
"""

from __future__ import annotations

import logging
from collections import Counter
from types import MethodType

from slime.utils.megatron_bridge_lora import DEFAULT_BRIDGE_LORA_TARGET_MODULES, is_lora_param_name

logger = logging.getLogger(__name__)

GDN_LORA_TARGET_MODULES = (*DEFAULT_BRIDGE_LORA_TARGET_MODULES, "in_proj", "out_proj")
GDN_SPLIT_NAMES = ("query", "key", "value", "z", "beta", "alpha")
EXPECTED_GDN_WRAPPER_COUNTS = {
    "linear_qkv": 16,
    "linear_proj": 16,
    "linear_fc1": 64,
    "linear_fc2": 64,
    "in_proj": 48,
    "out_proj": 48,
}


def _split_gdn_adapter_state(adapter, prefix="", sharded_offsets=(), metadata=None, **kwargs):
    from megatron.core.ssm.utils import _split_tensor_factory

    state = adapter._qwen38_original_sharded_state_dict(prefix, sharded_offsets, metadata, **kwargs)
    key = f"{prefix}linear_out.weight"
    if key not in state:
        raise RuntimeError(f"GDN LoRA checkpoint is missing {key}")
    tensor = state[key]
    sections = adapter._qwen38_gdn_split_sections
    if tensor.data.size(0) != sum(sections):
        raise RuntimeError(
            f"GDN LoRA checkpoint output layout mismatch: shape={tuple(tensor.data.shape)}, sections={sections}"
        )
    state[key] = _split_tensor_factory(tensor, list(sections), list(GDN_SPLIT_NAMES), 0)
    return state


def configure_gdn_lora(model, target_modules):
    """Validate the complete opt-in profile and scope the checkpoint fix to GDN.

    The supported production provider is PP1 with all 64 layers on every TP/DP
    rank. Original tensors (including GDN conv/decay/norm) must remain frozen.
    No class-global patch or non-GDN forward/serialization behavior is changed.
    """
    if len(target_modules) != len(GDN_LORA_TARGET_MODULES) or set(target_modules) != set(GDN_LORA_TARGET_MODULES):
        raise ValueError(f"Qwen3.8 GDN LoRA requires exactly these targets: {GDN_LORA_TARGET_MODULES}")

    wrappers = {
        name: module
        for name, module in model.named_modules()
        if hasattr(module, "adapter") and hasattr(module, "to_wrap")
    }
    counts = Counter(name.rsplit(".", 1)[-1] for name in wrappers)
    if dict(counts) != EXPECTED_GDN_WRAPPER_COUNTS:
        raise RuntimeError(
            f"Qwen3.8 GDN LoRA coverage mismatch: expected={EXPECTED_GDN_WRAPPER_COUNTS}, got={dict(counts)}"
        )

    unexpected_trainable = [
        name for name, param in model.named_parameters() if param.requires_grad and not is_lora_param_name(name)
    ]
    if unexpected_trainable:
        raise RuntimeError(f"Qwen3.8 GDN LoRA must keep original weights frozen: {unexpected_trainable[:8]}")

    gdn_parameter_count = 0
    for name, wrapper in wrappers.items():
        target = name.rsplit(".", 1)[-1]
        if target not in {"in_proj", "out_proj"}:
            continue
        mixer = model.get_submodule(name.rsplit(".", 1)[0])
        if not all(
            hasattr(mixer, attr) for attr in ("qk_dim_local_tp", "v_dim_local_tp", "num_value_heads", "tp_size")
        ):
            raise RuntimeError(f"GDN LoRA target is not a GatedDeltaNet projection: {name}")
        adapter = wrapper.adapter
        for matrix in (adapter.linear_in.weight, adapter.linear_out.weight):
            if not matrix.requires_grad:
                raise RuntimeError(f"GDN LoRA adapter is frozen: {name}")
            gdn_parameter_count += matrix.numel()
        if target == "in_proj" and not hasattr(adapter, "_qwen38_gdn_split_sections"):
            sections = (
                mixer.qk_dim_local_tp,
                mixer.qk_dim_local_tp,
                mixer.v_dim_local_tp,
                mixer.v_dim_local_tp,
                mixer.num_value_heads // mixer.tp_size,
                mixer.num_value_heads // mixer.tp_size,
            )
            if adapter.linear_out.weight.size(0) != sum(sections):
                raise RuntimeError(
                    f"GDN LoRA adapter output shape does not match the fused base projection: {name}"
                )
            adapter._qwen38_gdn_split_sections = sections
            adapter._qwen38_original_sharded_state_dict = adapter.sharded_state_dict
            adapter.sharded_state_dict = MethodType(_split_gdn_adapter_state, adapter)

    logger.info(
        "QWEN38_GDN_LORA_READY wrappers=%s gdn_wrappers=96 local_gdn_adapter_parameters=%s checkpoint_split=%s",
        dict(counts),
        gdn_parameter_count,
        ",".join(GDN_SPLIT_NAMES),
    )
    return dict(counts)
