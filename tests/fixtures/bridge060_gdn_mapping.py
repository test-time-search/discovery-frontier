# Copyright (c) 2025, NVIDIA CORPORATION. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# Unmodified function snapshots from Megatron-Bridge commit
# 0f113aba4bf625ab31c3a99f771ee24aa97d6dfd, param_mapping.py.
# Used to check the real pinned HF export layout without importing CUDA packages.
from __future__ import annotations

from typing import Any, Optional, Tuple

import torch

TransformerConfig = Any


def split_gdn_linear_weights(
    provider: TransformerConfig,
    in_proj: torch.Tensor,
    tp_size: int = 1,
    feature_dim: Optional[int] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Split GDN linear weights into QKVZ and BA.

    Args:
        provider: Transformer config with GDN dimensions.
        in_proj: Packed in-proj tensor.
        tp_size: Tensor-parallel world size used for packing layout.
        feature_dim: Trailing tensor dimension used for reshape/split.
            Defaults to ``provider.hidden_size`` for base weights, but LoRA
            paths can pass the adapter rank here.
    """

    assert tp_size >= 1, f"tp_size must be greater than 0, but got {tp_size=}"

    feature_dim = provider.hidden_size if feature_dim is None else feature_dim
    qk_head_dim = provider.linear_key_head_dim
    v_head_dim = provider.linear_value_head_dim
    num_qk_heads = provider.linear_num_key_heads
    num_qk_heads_local_tp = provider.linear_num_key_heads // tp_size
    num_v_heads_local_tp = provider.linear_num_value_heads // tp_size
    qk_dim_local_tp = qk_head_dim * num_qk_heads_local_tp
    v_dim_local_tp = v_head_dim * num_v_heads_local_tp

    in_proj = in_proj.reshape(tp_size, -1, feature_dim)
    q, k, v, z, b, a = torch.split(
        in_proj,
        [
            qk_dim_local_tp,
            qk_dim_local_tp,
            v_dim_local_tp,
            v_dim_local_tp,
            num_v_heads_local_tp,
            num_v_heads_local_tp,
        ],
        dim=1,
    )

    q, k, v, z, b, a = [weight.reshape(num_qk_heads, -1, feature_dim) for weight in [q, k, v, z, b, a]]
    qkvz = torch.cat([q, k, v, z], dim=1)
    ba = torch.cat([b, a], dim=1)

    qkvz = qkvz.reshape(-1, feature_dim)
    ba = ba.reshape(-1, feature_dim)

    assert qkvz.numel() + ba.numel() == in_proj.numel(), (
        f"QKVZBA weights are not correctly split, {qkvz.numel()=}, {ba.numel()=}, {in_proj.numel()=}"
    )

    return qkvz, ba


def _split_gdn_grouped_to_separate(
    config: TransformerConfig,
    qkvz: torch.Tensor,
    ba: torch.Tensor,
    feature_dim: Optional[int] = None,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Convert head-grouped ``qkvz`` and ``ba`` tensors (as produced by
    :func:`split_gdn_linear_weights`) back into four flat tensors.

    Returns:
        Tuple of (qkv, z, b, a) where each tensor has a flat per-component layout.
    """
    feature_dim = config.hidden_size if feature_dim is None else feature_dim
    qk_head_dim = config.linear_key_head_dim
    v_head_dim = config.linear_value_head_dim
    num_qk_heads = config.linear_num_key_heads
    num_v_heads = config.linear_num_value_heads
    v_per_group = num_v_heads // num_qk_heads

    expected_qkvz_dim0 = num_qk_heads * (qk_head_dim * 2 + v_per_group * v_head_dim * 2)
    expected_ba_dim0 = num_qk_heads * v_per_group * 2
    if qkvz.ndim != 2 or qkvz.shape[0] != expected_qkvz_dim0 or qkvz.shape[1] != feature_dim:
        raise ValueError(
            f"qkvz shape mismatch: expected ({expected_qkvz_dim0}, {feature_dim}), got {tuple(qkvz.shape)}"
        )
    if ba.ndim != 2 or ba.shape[0] != expected_ba_dim0 or ba.shape[1] != feature_dim:
        raise ValueError(f"ba shape mismatch: expected ({expected_ba_dim0}, {feature_dim}), got {tuple(ba.shape)}")

    # --- Split grouped QKVZ ---
    qkvz_g = qkvz.reshape(num_qk_heads, -1, feature_dim)
    q_g, k_g, v_g, z_g = torch.split(
        qkvz_g,
        [qk_head_dim, qk_head_dim, v_per_group * v_head_dim, v_per_group * v_head_dim],
        dim=1,
    )
    q_flat = q_g.reshape(-1, feature_dim)
    k_flat = k_g.reshape(-1, feature_dim)
    v_flat = v_g.reshape(-1, feature_dim)
    z_flat = z_g.reshape(-1, feature_dim)
    qkv = torch.cat([q_flat, k_flat, v_flat], dim=0)

    # --- Split grouped BA ---
    ba_g = ba.reshape(num_qk_heads, -1, feature_dim)
    b_g, a_g = torch.split(ba_g, [v_per_group, v_per_group], dim=1)
    b_flat = b_g.reshape(-1, feature_dim)
    a_flat = a_g.reshape(-1, feature_dim)

    return qkv, z_flat, b_flat, a_flat
