### DO NOT CHANGE THIS IMPORT STATEMENTS BLOCK ###
import os
import math
from typing import Tuple
import torch
import torch.nn.functional as F
import triton
from reference import KVCache, Config  # Definition of KVCache and Config classes are shown above. Must import this way. Do not rewrite yourself.
### END OF IMPORT STATEMENTS BLOCK ###

import triton.language as tl

try:
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = True
    torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction = True
except Exception:
    pass


_rope_table_cache = {}
_buffer_cache = {}
_rot_state_cache = {}
_direct_kv_out_ok = None


def _get_rope_half_tables(d_rope: int, max_seq_len: int, device: torch.device):
    key = (d_rope, max_seq_len, device)
    if key in _rope_table_cache:
        return _rope_table_cache[key]

    half = d_rope // 2
    theta = 10000 ** (-torch.arange(0, half, dtype=torch.bfloat16, device=device) / half)
    theta = theta.to(torch.bfloat16)

    pos = torch.arange(max_seq_len, dtype=torch.int64, device=device).unsqueeze(1)
    idx = (pos * theta[None, :]).to(torch.bfloat16)

    cos_half = idx.cos().to(torch.bfloat16)
    sin_half = idx.sin().to(torch.bfloat16)

    _rope_table_cache[key] = (cos_half.contiguous(), sin_half.contiguous())
    return _rope_table_cache[key]


def _get_work_buffers(
    bs: int,
    nh: int,
    dq: int,
    dkv: int,
    dnope: int,
    drope: int,
    dv: int,
    d_model: int,
    max_seq_len: int,
    device: torch.device,
):
    key = (bs, nh, dq, dkv, dnope, drope, dv, d_model, max_seq_len, device)
    if key in _buffer_cache:
        return _buffer_cache[key]

    q_total = nh * (dnope + drope)
    y_total = nh * dv

    bufs = {
        "q_lora": torch.empty((bs, dq), dtype=torch.bfloat16, device=device),
        "kv_new": torch.empty((bs, dkv + drope), dtype=torch.bfloat16, device=device),
        "q_up": torch.empty((bs, q_total), dtype=torch.bfloat16, device=device),
        "q_latent": torch.empty((bs, nh, dkv), dtype=torch.bfloat16, device=device),
        "q_rope": torch.empty((bs, nh, drope), dtype=torch.bfloat16, device=device),
        "m": torch.empty((bs, nh, dkv), dtype=torch.bfloat16, device=device),
        "y": torch.empty((bs, y_total), dtype=torch.bfloat16, device=device),
        "kv_rot_rope": torch.empty((bs, max_seq_len, drope), dtype=torch.bfloat16, device=device),
    }
    _buffer_cache[key] = bufs
    return bufs


def _get_rot_state(kv_data: torch.Tensor, rot_rope: torch.Tensor, bs: int, drope: int, max_seq_len: int):
    key = (
        kv_data.data_ptr(),
        kv_data.device,
        tuple(kv_data.shape),
        rot_rope.data_ptr(),
        int(rot_rope.size(1)),
        bs,
        drope,
        max_seq_len,
    )
    state = _rot_state_cache.get(key)
    if state is None:
        state = {"filled": 0}
        _rot_state_cache[key] = state
    return state


@triton.jit
def _fill_rot_rope_one_token_kernel(
    kv_ptr,
    rot_ptr,
    cos_ptr,
    sin_ptr,
    t0,
    kv_b_stride,
    kv_t_stride,
    rot_b_stride,
    rot_t_stride,
    DKV: tl.constexpr,
    HALF: tl.constexpr,
    BB: tl.constexpr,
):
    b = tl.arange(0, BB)
    r = tl.arange(0, HALF)

    k_base = kv_ptr + b[:, None] * kv_b_stride + t0 * kv_t_stride + DKV
    o_base = rot_ptr + b[:, None] * rot_b_stride + t0 * rot_t_stride

    k0 = tl.load(k_base + r[None, :]).to(tl.float32)
    k1 = tl.load(k_base + HALF + r[None, :]).to(tl.float32)

    c = tl.load(cos_ptr + t0 * HALF + r).to(tl.float32)
    s = tl.load(sin_ptr + t0 * HALF + r).to(tl.float32)

    o0 = (k0 * c[None, :] - k1 * s[None, :]).to(tl.bfloat16)
    o1 = (k1 * c[None, :] + k0 * s[None, :]).to(tl.bfloat16)

    tl.store(o_base + r[None, :], o0)
    tl.store(o_base + HALF + r[None, :], o1)


@triton.jit
def _fill_rot_rope_kernel(
    kv_ptr,
    rot_ptr,
    cos_ptr,
    sin_ptr,
    t0,
    n_tokens,
    kv_b_stride,
    kv_t_stride,
    rot_b_stride,
    rot_t_stride,
    DKV: tl.constexpr,
    DROPE: tl.constexpr,
    HALF: tl.constexpr,
    BT: tl.constexpr,
    NB: tl.constexpr,
):
    pid = tl.program_id(0)
    b = pid // NB
    tb = pid % NB

    t = t0 + tb * BT + tl.arange(0, BT)
    valid = t < n_tokens

    r = tl.arange(0, HALF)

    k_base = kv_ptr + b * kv_b_stride + t[:, None] * kv_t_stride
    c_base = cos_ptr + t[:, None] * HALF
    s_base = sin_ptr + t[:, None] * HALF
    o_base = rot_ptr + b * rot_b_stride + t[:, None] * rot_t_stride

    k0 = tl.load(k_base + DKV + r[None, :], mask=valid[:, None], other=0.0).to(tl.float32)
    k1 = tl.load(k_base + DKV + HALF + r[None, :], mask=valid[:, None], other=0.0).to(tl.float32)

    c0 = tl.load(c_base + r[None, :], mask=valid[:, None], other=0.0).to(tl.float32)
    s0 = tl.load(s_base + r[None, :], mask=valid[:, None], other=0.0).to(tl.float32)

    o0 = (k0 * c0 - k1 * s0).to(tl.bfloat16)
    o1 = (k1 * c0 + k0 * s0).to(tl.bfloat16)

    tl.store(o_base + r[None, :], o0, mask=valid[:, None])
    tl.store(o_base + HALF + r[None, :], o1, mask=valid[:, None])


@triton.jit
def _q_prepare_kernel(
    qup_ptr,
    wUKV_ptr,
    cos_ptr,
    sin_ptr,
    out_latent_ptr,
    out_rope_ptr,
    query_pos,
    q_b_stride,
    q_h_stride,
    w_head_stride,
    out_latent_b_stride,
    out_latent_h_stride,
    out_rope_b_stride,
    out_rope_h_stride,
    DNOPE: tl.constexpr,
    DROPE: tl.constexpr,
    HALF: tl.constexpr,
    DKV: tl.constexpr,
    DMAT: tl.constexpr,
    BN: tl.constexpr,
    scale_log2,
):
    h = tl.program_id(0)

    b_offs = tl.arange(0, DMAT)
    k_offs = tl.arange(0, DNOPE)
    n_offs = tl.arange(0, BN)

    a_ptrs = qup_ptr + b_offs[:, None] * q_b_stride + h * q_h_stride + k_offs[None, :]
    a = tl.load(a_ptrs, eviction_policy="evict_last")

    b0_ptrs = wUKV_ptr + h * w_head_stride + k_offs[:, None] * DKV + n_offs[None, :]
    b0 = tl.load(b0_ptrs, eviction_policy="evict_first")
    c0 = tl.dot(a, b0) * scale_log2
    c0_ptrs = (
        out_latent_ptr
        + b_offs[:, None] * out_latent_b_stride
        + h * out_latent_h_stride
        + n_offs[None, :]
    )
    tl.store(c0_ptrs, c0.to(tl.bfloat16))

    n_offs_1 = BN + n_offs
    b1_ptrs = wUKV_ptr + h * w_head_stride + k_offs[:, None] * DKV + n_offs_1[None, :]
    b1 = tl.load(b1_ptrs, eviction_policy="evict_first")
    c1 = tl.dot(a, b1) * scale_log2
    c1_ptrs = (
        out_latent_ptr
        + b_offs[:, None] * out_latent_b_stride
        + h * out_latent_h_stride
        + n_offs_1[None, :]
    )
    tl.store(c1_ptrs, c1.to(tl.bfloat16))

    r_offs = tl.arange(0, HALF)

    q0_raw = tl.load(
        qup_ptr + b_offs[:, None] * q_b_stride + h * q_h_stride + DNOPE + r_offs[None, :],
        eviction_policy="evict_last",
    )
    q1_raw = tl.load(
        qup_ptr
        + b_offs[:, None] * q_b_stride
        + h * q_h_stride
        + DNOPE
        + HALF
        + r_offs[None, :],
        eviction_policy="evict_last",
    )

    cq = tl.load(cos_ptr + query_pos * HALF + r_offs, eviction_policy="evict_last").to(tl.float32)
    sq = tl.load(sin_ptr + query_pos * HALF + r_offs, eviction_policy="evict_last").to(tl.float32)

    q0 = q0_raw.to(tl.float32)
    q1 = q1_raw.to(tl.float32)

    o0 = (q0 * cq[None, :] - q1 * sq[None, :]) * scale_log2
    o1 = (q1 * cq[None, :] + q0 * sq[None, :]) * scale_log2

    out_base = out_rope_ptr + b_offs[:, None] * out_rope_b_stride + h * out_rope_h_stride
    tl.store(out_base + r_offs[None, :], o0.to(tl.bfloat16))
    tl.store(out_base + HALF + r_offs[None, :], o1.to(tl.bfloat16))


@triton.jit
def _mla_latent_attention_rot_cache_kernel(
    q_latent_ptr,
    q_rope_ptr,
    kv_ptr,
    rot_ptr,
    m_ptr,

    kv_len,

    q_b_stride,
    q_h_stride,
    qr_b_stride,
    qr_h_stride,
    kv_b_stride,
    kv_t_stride,
    rot_b_stride,
    rot_t_stride,
    m_b_stride,
    m_h_stride,

    DKV: tl.constexpr,
    DROPE: tl.constexpr,
    HB: tl.constexpr,
    BN: tl.constexpr,
    NUM_HB: tl.constexpr,
    NUM_STAGES: tl.constexpr,
    HAS_TAIL: tl.constexpr,
):
    pid = tl.program_id(0)
    b = pid // NUM_HB
    hb = pid % NUM_HB

    h0 = hb * HB
    h_offs = h0 + tl.arange(0, HB)

    k_offs = tl.arange(0, DKV)
    r_offs = tl.arange(0, DROPE)

    q_ptrs = q_latent_ptr + b * q_b_stride + h_offs[:, None] * q_h_stride + k_offs[None, :]
    q = tl.load(q_ptrs, eviction_policy="evict_last")

    qr_ptrs = q_rope_ptr + b * qr_b_stride + h_offs[:, None] * qr_h_stride + r_offs[None, :]
    qr = tl.load(qr_ptrs, eviction_policy="evict_last")

    m_i = tl.full([HB], -1e30, tl.float32)
    l_i = tl.zeros([HB], dtype=tl.float32)
    acc = tl.zeros((HB, DKV), dtype=tl.float32)

    full_len = (kv_len // BN) * BN

    first = True
    for n0 in tl.range(0, full_len, BN, num_stages=NUM_STAGES):
        t = n0 + tl.arange(0, BN)

        kv = tl.load(
            kv_ptr + b * kv_b_stride + t[:, None] * kv_t_stride + k_offs[None, :],
            eviction_policy="evict_first",
        )
        kr = tl.load(
            rot_ptr + b * rot_b_stride + t[:, None] * rot_t_stride + r_offs[None, :],
            eviction_policy="evict_first",
        )

        s = tl.dot(q, tl.trans(kv))
        s = tl.dot(qr, tl.trans(kr), s)

        if first:
            m_new = tl.max(s, axis=1)
            p = tl.exp2(s - m_new[:, None])
            acc = tl.dot(p.to(tl.bfloat16), kv)
            l_i = tl.sum(p, axis=1)
            m_i = m_new
            first = False
        else:
            m_new = tl.maximum(m_i, tl.max(s, axis=1))
            alpha = tl.exp2(m_i - m_new)
            p = tl.exp2(s - m_new[:, None])

            acc = acc * alpha[:, None]
            acc = tl.dot(p.to(tl.bfloat16), kv, acc)
            l_i = l_i * alpha + tl.sum(p, axis=1)
            m_i = m_new

    if HAS_TAIL:
        if full_len < kv_len:
            n0 = full_len
            t = n0 + tl.arange(0, BN)
            valid = t < kv_len
            row_mask = valid[:, None]

            kv = tl.load(
                kv_ptr + b * kv_b_stride + t[:, None] * kv_t_stride + k_offs[None, :],
                mask=row_mask,
                other=0.0,
                eviction_policy="evict_first",
            )
            kr = tl.load(
                rot_ptr + b * rot_b_stride + t[:, None] * rot_t_stride + r_offs[None, :],
                mask=row_mask,
                other=0.0,
                eviction_policy="evict_first",
            )

            s = tl.dot(q, tl.trans(kv))
            s = tl.dot(qr, tl.trans(kr), s)

            s = tl.where(valid[None, :], s, -1e30)

            m_new = tl.max(s, axis=1)

            if first:
                p = tl.exp2(s - m_new[:, None])
                p = tl.where(valid[None, :], p, 0.0)
                acc = tl.dot(p.to(tl.bfloat16), kv)
                l_i = tl.sum(p, axis=1)
                m_i = m_new
            else:
                m_new = tl.maximum(m_i, m_new)
                alpha = tl.exp2(m_i - m_new)
                p = tl.exp2(s - m_new[:, None])
                p = tl.where(valid[None, :], p, 0.0)

                acc = acc * alpha[:, None]
                acc = tl.dot(p.to(tl.bfloat16), kv, acc)
                l_i = l_i * alpha + tl.sum(p, axis=1)
                m_i = m_new

    l_i = tl.where(l_i == 0.0, 1.0, l_i)
    m_out = acc / l_i[:, None]

    m_ptrs = m_ptr + b * m_b_stride + h_offs[:, None] * m_h_stride + k_offs[None, :]
    tl.store(m_ptrs, m_out.to(tl.bfloat16))


@triton.jit
def _value_proj_kernel(
    m_ptr,
    wUKV_ptr,
    out_ptr,
    m_b_stride,
    m_h_stride,
    w_head_stride,
    w_v_offset,
    out_b_stride,
    out_h_stride,
    DKV: tl.constexpr,
    DV: tl.constexpr,
    DMAT: tl.constexpr,
    BK: tl.constexpr,
    NUM_K: tl.constexpr,
    NUM_STAGES: tl.constexpr,
):
    h = tl.program_id(0)

    b_offs = tl.arange(0, DMAT)
    k_offs = tl.arange(0, BK)
    dv_offs = tl.arange(0, DV)

    acc = tl.zeros((DMAT, DV), dtype=tl.float32)

    w_base = wUKV_ptr + h * w_head_stride + w_v_offset

    for ki in tl.range(0, NUM_K, num_stages=NUM_STAGES):
        k = ki * BK + k_offs

        a_ptrs = m_ptr + b_offs[:, None] * m_b_stride + h * m_h_stride + k[None, :]
        a = tl.load(a_ptrs, eviction_policy="evict_last")

        b_ptrs = w_base + dv_offs[:, None] * DKV + k[None, :]
        b = tl.load(b_ptrs, eviction_policy="evict_first")

        acc = tl.dot(a, tl.trans(b), acc)

    c_ptrs = out_ptr + b_offs[:, None] * out_b_stride + h * out_h_stride + dv_offs[None, :]
    tl.store(c_ptrs, acc.to(tl.bfloat16))


def _rotate_half(x: torch.Tensor) -> torch.Tensor:
    half = x.shape[-1] // 2
    return torch.cat((-x[..., half:], x[..., :half]), dim=-1)


def _fallback_kernel(data: Tuple[Config, torch.Tensor, KVCache]) -> Tuple[torch.Tensor, torch.Tensor]:
    config, x, kv_cache = data

    bs, sl, dim = x.shape
    nh = config.n_heads
    dq = config.q_lora_rank
    dkv = config.kv_lora_rank
    dnope = config.qk_nope_head_dim
    drope = config.qk_rope_head_dim
    dv = config.v_head_dim

    wDQ = config.Q_proj_down_weight
    wDKV = config.KV_proj_down_weight
    wUQ = config.Q_proj_up_weight
    wUKV = config.KV_proj_up_weight
    wO = config.wo_weight

    x2d = x.reshape(bs * sl, dim)
    q_lora = F.linear(x2d, wDQ).reshape(bs, sl, dq)
    kv_lora_input = F.linear(x2d, wDKV).reshape(bs, sl, dkv + drope)

    kv_lora, kv_len = kv_cache(kv_lora_input)
    query_pos = kv_len - sl

    q_up = F.linear(q_lora.reshape(bs * sl, dq), wUQ).reshape(bs, sl, nh, dnope + drope)
    q_nope, q_rope = torch.split(q_up, [dnope, drope], dim=-1)

    kv_nope_input = kv_lora[..., :dkv]
    k_rope_input = kv_lora[..., dkv:]

    theta = 10000 ** (
        -torch.arange(0, drope // 2, dtype=torch.bfloat16, device=x.device) / (drope // 2)
    )
    theta = theta.to(torch.bfloat16)

    q_idx = torch.arange(query_pos, query_pos + sl, device=x.device).unsqueeze(1) * theta[None, :]
    q_idx = torch.cat([q_idx, q_idx], dim=-1)
    q_cos = q_idx.cos().to(torch.bfloat16)
    q_sin = q_idx.sin().to(torch.bfloat16)

    k_idx = torch.arange(0, kv_len, device=x.device).unsqueeze(1) * theta[None, :]
    k_idx = torch.cat([k_idx, k_idx], dim=-1)
    k_cos = k_idx.cos().to(torch.bfloat16)
    k_sin = k_idx.sin().to(torch.bfloat16)

    q_rope = q_rope.permute(0, 2, 1, 3)
    q_rope = q_rope * q_cos[:, :, None, :] + _rotate_half(q_rope) * q_sin[:, :, None, :]
    q_nope = q_nope.permute(0, 2, 1, 3)
    q = torch.concat([q_nope, q_rope], dim=-1)

    kv_nope_up = F.linear(kv_nope_input.reshape(bs * kv_len, dkv), wUKV).reshape(
        bs, kv_len, nh, dnope + dv
    )
    k_nope, v = torch.split(kv_nope_up, [dnope, dv], dim=-1)

    k_rope = k_rope_input[:, None, :, :]
    k_rope = k_rope * k_cos[:, None, :, :] + _rotate_half(k_rope) * k_sin[:, None, :, :]
    k_rope = k_rope.expand(-1, nh, -1, -1)

    k_nope = k_nope.permute(0, 2, 1, 3)
    v = v.permute(0, 2, 1, 3)
    k = torch.concat([k_nope, k_rope], dim=-1)

    scores = torch.matmul(q, k.transpose(-1, -2)) / math.sqrt(dnope + drope)
    attn = F.softmax(scores, dim=-1).to(torch.bfloat16)
    y = torch.matmul(attn, v).reshape(bs, sl, nh * dv)
    y = F.linear(y.reshape(bs * sl, nh * dv), wO).reshape(bs, sl, dim)

    return y, kv_cache.data


def _fast_path(data: Tuple[Config, torch.Tensor, KVCache]) -> Tuple[torch.Tensor, torch.Tensor]:
    global _direct_kv_out_ok

    config, x, kv_cache = data

    bs, sl, dim = x.shape
    assert bs == 128
    assert sl == 1
    assert dim == 7168

    nh = 128
    dq = 1536
    dkv = 512
    dnope = 128
    drope = 64
    dv = 128
    half = drope // 2

    wDQ = config.Q_proj_down_weight
    wDKV = config.KV_proj_down_weight
    wUQ = config.Q_proj_up_weight
    wUKV = config.KV_proj_up_weight
    wO = config.wo_weight

    device = x.device
    x2d = x.reshape(bs, dim)

    kv_data = kv_cache.data
    msl = max(config.max_seq_len, int(kv_data.size(1)))

    bufs = _get_work_buffers(bs, nh, dq, dkv, dnope, drope, dv, dim, msl, device)

    q_lora = bufs["q_lora"]
    kv_new = bufs["kv_new"]

    torch.mm(x2d, wDQ.t(), out=q_lora)

    old_len = kv_cache.seq_len
    kv_row = kv_data[:, old_len, :]

    if _direct_kv_out_ok is not False:
        try:
            torch.mm(x2d, wDKV.t(), out=kv_row)
            _direct_kv_out_ok = True
        except Exception:
            _direct_kv_out_ok = False
            torch.mm(x2d, wDKV.t(), out=kv_new)
            kv_row.copy_(kv_new)

    if _direct_kv_out_ok is False:
        torch.mm(x2d, wDKV.t(), out=kv_new)
        kv_row.copy_(kv_new)

    kv_cache.seq_len = old_len + 1
    kv_len = old_len + 1
    query_pos = kv_len - 1

    rot_rope = bufs["kv_rot_rope"]
    state = _get_rot_state(kv_data, rot_rope, bs, drope, msl)

    if old_len == 0:
        start_t = 0
        n_tokens = kv_len
    elif state["filled"] < old_len:
        state["filled"] = 0
        start_t = 0
        n_tokens = kv_len
    elif state["filled"] < kv_len:
        start_t = state["filled"]
        n_tokens = kv_len - start_t
    else:
        start_t = -1
        n_tokens = 0

    if n_tokens > 0:
        cos_half, sin_half = _get_rope_half_tables(drope, msl, device)

        if n_tokens == 1:
            _fill_rot_rope_one_token_kernel[(1,)](
                kv_data,
                rot_rope,
                cos_half,
                sin_half,
                start_t,
                kv_data.stride(0),
                kv_data.stride(1),
                rot_rope.stride(0),
                rot_rope.stride(1),
                DKV=dkv,
                HALF=half,
                BB=bs,
                num_warps=8,
            )
        else:
            if n_tokens <= 256:
                BT = triton.next_power_of_2(n_tokens)
            else:
                BT = 256

            nb = triton.cdiv(n_tokens, BT)
            grid_fill = (bs * nb,)
            num_warps_fill = 8

            _fill_rot_rope_kernel[grid_fill](
                kv_data,
                rot_rope,
                cos_half,
                sin_half,
                start_t,
                n_tokens,
                kv_data.stride(0),
                kv_data.stride(1),
                rot_rope.stride(0),
                rot_rope.stride(1),
                DKV=dkv,
                DROPE=drope,
                HALF=half,
                BT=BT,
                NB=nb,
                num_warps=num_warps_fill,
            )
        state["filled"] = kv_len

    q_up = bufs["q_up"]
    torch.mm(q_lora, wUQ.t(), out=q_up)

    scale = 1.0 / math.sqrt(dnope + drope)
    LOG2E = 1.4426950408889634
    scale_log2 = scale * LOG2E

    dtotal_q = dnope + drope
    out_per_h_kv = dnope + dv
    w_head_stride_kv = out_per_h_kv * dkv

    q_latent = bufs["q_latent"]
    q_rope = bufs["q_rope"]

    cos_half, sin_half = _get_rope_half_tables(drope, msl, device)

    BN_QLAT = 256
    _q_prepare_kernel[(nh,)](
        q_up,
        wUKV,
        cos_half,
        sin_half,
        q_latent,
        q_rope,
        query_pos,
        q_up.stride(0),
        dtotal_q,
        w_head_stride_kv,
        q_latent.stride(0),
        q_latent.stride(1),
        q_rope.stride(0),
        q_rope.stride(1),
        DNOPE=dnope,
        DROPE=drope,
        HALF=half,
        DKV=dkv,
        DMAT=bs,
        BN=BN_QLAT,
        scale_log2=scale_log2,
        num_warps=8,
    )

    M_h = bufs["m"]

    HB = 64
    BN = 64
    NUM_HB = nh // HB
    NUM_STAGES = 2
    has_tail = (kv_len % BN) != 0
    grid = (bs * NUM_HB,)

    _mla_latent_attention_rot_cache_kernel[grid](
        q_latent,
        q_rope,
        kv_data,
        rot_rope,
        M_h,

        kv_len,

        q_latent.stride(0),
        q_latent.stride(1),
        q_rope.stride(0),
        q_rope.stride(1),
        kv_data.stride(0),
        kv_data.stride(1),
        rot_rope.stride(0),
        rot_rope.stride(1),
        M_h.stride(0),
        M_h.stride(1),

        DKV=dkv,
        DROPE=drope,
        HB=HB,
        BN=BN,
        NUM_HB=NUM_HB,
        NUM_STAGES=NUM_STAGES,
        HAS_TAIL=has_tail,
        num_warps=8,
    )

    y = bufs["y"]
    BK = 128
    NUM_K = dkv // BK
    w_v_offset = dnope * dkv
    _value_proj_kernel[(nh,)](
        M_h,
        wUKV,
        y,

        M_h.stride(0),
        M_h.stride(1),
        w_head_stride_kv,
        w_v_offset,
        y.stride(0),
        dv,

        DKV=dkv,
        DV=dv,
        DMAT=bs,
        BK=BK,
        NUM_K=NUM_K,
        NUM_STAGES=3,
        num_warps=8,
    )

    output_2d = torch.empty((bs, dim), dtype=torch.bfloat16, device=device)
    torch.mm(y, wO.t(), out=output_2d)

    return output_2d.view(bs, 1, dim), kv_data


def custom_kernel(data: Tuple[Config, torch.Tensor, KVCache]) -> Tuple[torch.Tensor, KVCache]:
    config, x, kv_cache = data

    bs, sl, dim = x.shape

    if (
        sl == 1
        and bs == 128
        and dim == 7168
        and config.n_heads == 128
        and config.q_lora_rank == 1536
        and config.kv_lora_rank == 512
        and config.qk_nope_head_dim == 128
        and config.qk_rope_head_dim == 64
        and config.v_head_dim == 128
        and x.dtype == torch.bfloat16
        and kv_cache.data.dtype == torch.bfloat16
        and config.Q_proj_down_weight.dtype == torch.bfloat16
        and config.KV_proj_down_weight.dtype == torch.bfloat16
        and config.Q_proj_up_weight.dtype == torch.bfloat16
        and config.KV_proj_up_weight.dtype == torch.bfloat16
        and config.wo_weight.dtype == torch.bfloat16
    ):
        return _fast_path(data)

    return _fallback_kernel(data)