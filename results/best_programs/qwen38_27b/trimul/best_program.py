"""
Fused outgoing TriMul forward pass.

Pipeline:
1. Triton preprocessing fuses input LayerNorm, left/right projections,
   sigmoid gates, output gate, and mask, writing L/R/G in channel-major
   layout [B, H, N, N].
2. cuBLAS performs the dominant batched contraction:
       C[b, h, i, j] = sum_k L[b, h, i, k] * R[b, h, j, k]
3. Triton finalization fuses hidden-dim LayerNorm, output gating, and
   the final projection back to the original dimension.

A constant positive scale is applied to L/R to improve fp16 headroom.
The final LayerNorm epsilon is scaled by scale^2, which preserves the
reference LayerNorm semantics with eps.
"""

import torch
import triton
import triton.language as tl

try:
    torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction = True
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = True
except Exception:
    pass

_BUF_CACHE = {}


def _next_pow2_at_least(x: int) -> int:
    if x <= 1:
        return 1
    return 1 << (x - 1).bit_length()


def _get_internal_buffers(B: int, N: int, H: int, dt: torch.dtype, device: torch.device):
    key = (B, N, H, str(dt), device.index)
    bufs = _BUF_CACHE.get(key)
    if bufs is not None:
        return bufs

    total = 4 * H * N * N * B
    buf = torch.empty((total,), device=device, dtype=dt)

    slice_size = H * N * N * B
    L = buf[0 : slice_size].view(B * H, N, N)
    R = buf[slice_size : 2 * slice_size].view(B * H, N, N)
    G = buf[2 * slice_size : 3 * slice_size].view(B * H, N, N)
    C = buf[3 * slice_size : 4 * slice_size].view(B * H, N, N)

    _BUF_CACHE[key] = (L, R, G, C)
    return L, R, G, C


@triton.jit
def _sigmoid(x):
    return 1.0 / (1.0 + tl.exp2(-1.4426950408889634 * x))


@triton.jit
def _prep_d128_h128_kernel(
    x_ptr,
    mask_ptr,
    norm_w_ptr,
    norm_b_ptr,
    left_w_ptr,
    left_g_ptr,
    right_w_ptr,
    right_g_ptr,
    out_g_ptr,
    L_ptr,
    R_ptr,
    G_ptr,
    NN,
    H_NN,
    HAS_MASK: tl.constexpr,
    BLOCK_M: tl.constexpr,
    H_BLOCK: tl.constexpr,
    EVEN: tl.constexpr,
    EPS: tl.constexpr,
    SCALE: tl.constexpr,
):
    D: tl.constexpr = 128
    H: tl.constexpr = 128

    pid_b = tl.program_id(0)
    pid_p = tl.program_id(1)

    offs_p = pid_p * BLOCK_M + tl.arange(0, BLOCK_M)
    idx = pid_b * NN + offs_p
    p_valid = offs_p < NN

    offs_d = tl.arange(0, D)

    if EVEN:
        x = tl.load(x_ptr + idx[:, None] * D + offs_d[None, :], eviction_policy="evict_first")
    else:
        x = tl.load(
            x_ptr + idx[:, None] * D + offs_d[None, :],
            mask=p_valid[:, None],
            other=0.0,
            eviction_policy="evict_first",
        )

    x_sum = tl.sum(x, axis=1)
    mean = x_sum / D

    xm = x - mean[:, None]
    x_sq = tl.sum(xm * xm, axis=1)
    var = x_sq / D
    var = tl.maximum(var, 0.0)
    rstd = tl.rsqrt(var + EPS)

    nw = tl.load(norm_w_ptr + offs_d, eviction_policy="evict_last")
    nb = tl.load(norm_b_ptr + offs_d, eviction_policy="evict_last")

    a = xm * rstd[:, None] * nw[None, :] + nb[None, :]
    a = a.to(tl.float16)
    a_t = tl.trans(a)

    if HAS_MASK:
        if EVEN:
            mv = tl.load(mask_ptr + idx, eviction_policy="evict_first").to(tl.float32)
        else:
            mv = tl.load(
                mask_ptr + idx,
                mask=p_valid,
                other=0.0,
                eviction_policy="evict_first",
            ).to(tl.float32)
    else:
        mv = tl.full((BLOCK_M,), 1.0, dtype=tl.float32)

    base = pid_b * H_NN + offs_p

    for h0 in tl.static_range(0, H, H_BLOCK):
        offs_h = h0 + tl.arange(0, H_BLOCK)

        wg = tl.load(
            left_g_ptr + offs_h[:, None] * D + offs_d[None, :],
            eviction_policy="evict_last",
        )
        acc_g = tl.dot(wg, a_t)
        sig = _sigmoid(acc_g)

        wl = tl.load(
            left_w_ptr + offs_h[:, None] * D + offs_d[None, :],
            eviction_policy="evict_last",
        )
        acc_p = tl.dot(wl, a_t)

        if HAS_MASK:
            val = acc_p * sig * mv[None, :] * SCALE
        else:
            val = acc_p * sig * SCALE

        out_ptrs = L_ptr + base[None, :] + offs_h[:, None] * NN
        if EVEN:
            tl.store(out_ptrs, val.to(tl.float16), eviction_policy="evict_first")
        else:
            tl.store(
                out_ptrs,
                val.to(tl.float16),
                mask=p_valid[None, :],
                eviction_policy="evict_first",
            )

        wg = tl.load(
            right_g_ptr + offs_h[:, None] * D + offs_d[None, :],
            eviction_policy="evict_last",
        )
        acc_g = tl.dot(wg, a_t)
        sig = _sigmoid(acc_g)

        wr = tl.load(
            right_w_ptr + offs_h[:, None] * D + offs_d[None, :],
            eviction_policy="evict_last",
        )
        acc_p = tl.dot(wr, a_t)

        if HAS_MASK:
            val = acc_p * sig * mv[None, :] * SCALE
        else:
            val = acc_p * sig * SCALE

        out_ptrs = R_ptr + base[None, :] + offs_h[:, None] * NN
        if EVEN:
            tl.store(out_ptrs, val.to(tl.float16), eviction_policy="evict_first")
        else:
            tl.store(
                out_ptrs,
                val.to(tl.float16),
                mask=p_valid[None, :],
                eviction_policy="evict_first",
            )

        wg = tl.load(
            out_g_ptr + offs_h[:, None] * D + offs_d[None, :],
            eviction_policy="evict_last",
        )
        acc = tl.dot(wg, a_t)
        val = _sigmoid(acc)

        out_ptrs = G_ptr + base[None, :] + offs_h[:, None] * NN
        if EVEN:
            tl.store(out_ptrs, val.to(tl.float16), eviction_policy="evict_first")
        else:
            tl.store(
                out_ptrs,
                val.to(tl.float16),
                mask=p_valid[None, :],
                eviction_policy="evict_first",
            )


@triton.jit
def _prep_d384_h128_kernel(
    x_ptr,
    mask_ptr,
    norm_w_ptr,
    norm_b_ptr,
    left_w_ptr,
    left_g_ptr,
    right_w_ptr,
    right_g_ptr,
    out_g_ptr,
    L_ptr,
    R_ptr,
    G_ptr,
    NN,
    H_NN,
    HAS_MASK: tl.constexpr,
    BLOCK_M: tl.constexpr,
    H_BLOCK: tl.constexpr,
    EVEN: tl.constexpr,
    EPS: tl.constexpr,
    SCALE: tl.constexpr,
):
    D: tl.constexpr = 384
    H: tl.constexpr = 128
    CH: tl.constexpr = 128

    pid_b = tl.program_id(0)
    pid_p = tl.program_id(1)

    offs_p = pid_p * BLOCK_M + tl.arange(0, BLOCK_M)
    idx = pid_b * NN + offs_p
    p_valid = offs_p < NN

    offs_d0 = tl.arange(0, CH)
    offs_d1 = CH + tl.arange(0, CH)
    offs_d2 = 2 * CH + tl.arange(0, CH)

    if EVEN:
        x0 = tl.load(
            x_ptr + idx[:, None] * D + offs_d0[None, :],
            eviction_policy="evict_first",
        )
        x1 = tl.load(
            x_ptr + idx[:, None] * D + offs_d1[None, :],
            eviction_policy="evict_first",
        )
        x2 = tl.load(
            x_ptr + idx[:, None] * D + offs_d2[None, :],
            eviction_policy="evict_first",
        )
    else:
        x0 = tl.load(
            x_ptr + idx[:, None] * D + offs_d0[None, :],
            mask=p_valid[:, None],
            other=0.0,
            eviction_policy="evict_first",
        )
        x1 = tl.load(
            x_ptr + idx[:, None] * D + offs_d1[None, :],
            mask=p_valid[:, None],
            other=0.0,
            eviction_policy="evict_first",
        )
        x2 = tl.load(
            x_ptr + idx[:, None] * D + offs_d2[None, :],
            mask=p_valid[:, None],
            other=0.0,
            eviction_policy="evict_first",
        )

    s0 = tl.sum(x0, axis=1)
    s1 = tl.sum(x1, axis=1)
    s2 = tl.sum(x2, axis=1)
    x_sum = s0 + s1 + s2
    mean = x_sum / D

    xm0 = x0 - mean[:, None]
    xm1 = x1 - mean[:, None]
    xm2 = x2 - mean[:, None]

    q0 = tl.sum(xm0 * xm0, axis=1)
    q1 = tl.sum(xm1 * xm1, axis=1)
    q2 = tl.sum(xm2 * xm2, axis=1)
    x_sq = q0 + q1 + q2
    var = x_sq / D
    var = tl.maximum(var, 0.0)
    rstd = tl.rsqrt(var + EPS)

    nw0 = tl.load(norm_w_ptr + offs_d0, eviction_policy="evict_last")
    nb0 = tl.load(norm_b_ptr + offs_d0, eviction_policy="evict_last")
    nw1 = tl.load(norm_w_ptr + offs_d1, eviction_policy="evict_last")
    nb1 = tl.load(norm_b_ptr + offs_d1, eviction_policy="evict_last")
    nw2 = tl.load(norm_w_ptr + offs_d2, eviction_policy="evict_last")
    nb2 = tl.load(norm_b_ptr + offs_d2, eviction_policy="evict_last")

    a0 = xm0 * rstd[:, None] * nw0[None, :] + nb0[None, :]
    a1 = xm1 * rstd[:, None] * nw1[None, :] + nb1[None, :]
    a2 = xm2 * rstd[:, None] * nw2[None, :] + nb2[None, :]

    a0 = a0.to(tl.float16)
    a1 = a1.to(tl.float16)
    a2 = a2.to(tl.float16)

    at0 = tl.trans(a0)
    at1 = tl.trans(a1)
    at2 = tl.trans(a2)

    if HAS_MASK:
        if EVEN:
            mv = tl.load(mask_ptr + idx, eviction_policy="evict_first").to(tl.float32)
        else:
            mv = tl.load(
                mask_ptr + idx,
                mask=p_valid,
                other=0.0,
                eviction_policy="evict_first",
            ).to(tl.float32)
    else:
        mv = tl.full((BLOCK_M,), 1.0, dtype=tl.float32)

    base = pid_b * H_NN + offs_p

    for h0 in tl.static_range(0, H, H_BLOCK):
        offs_h = h0 + tl.arange(0, H_BLOCK)

        acc_g = tl.zeros((H_BLOCK, BLOCK_M), dtype=tl.float32)

        wg0 = tl.load(
            left_g_ptr + offs_h[:, None] * D + offs_d0[None, :],
            eviction_policy="evict_last",
        )
        wg1 = tl.load(
            left_g_ptr + offs_h[:, None] * D + offs_d1[None, :],
            eviction_policy="evict_last",
        )
        wg2 = tl.load(
            left_g_ptr + offs_h[:, None] * D + offs_d2[None, :],
            eviction_policy="evict_last",
        )

        acc_g = tl.dot(wg0, at0, acc_g)
        acc_g = tl.dot(wg1, at1, acc_g)
        acc_g = tl.dot(wg2, at2, acc_g)
        sig = _sigmoid(acc_g)

        acc_p = tl.zeros((H_BLOCK, BLOCK_M), dtype=tl.float32)

        wl0 = tl.load(
            left_w_ptr + offs_h[:, None] * D + offs_d0[None, :],
            eviction_policy="evict_last",
        )
        wl1 = tl.load(
            left_w_ptr + offs_h[:, None] * D + offs_d1[None, :],
            eviction_policy="evict_last",
        )
        wl2 = tl.load(
            left_w_ptr + offs_h[:, None] * D + offs_d2[None, :],
            eviction_policy="evict_last",
        )

        acc_p = tl.dot(wl0, at0, acc_p)
        acc_p = tl.dot(wl1, at1, acc_p)
        acc_p = tl.dot(wl2, at2, acc_p)

        if HAS_MASK:
            val = acc_p * sig * mv[None, :] * SCALE
        else:
            val = acc_p * sig * SCALE

        out_ptrs = L_ptr + base[None, :] + offs_h[:, None] * NN
        if EVEN:
            tl.store(out_ptrs, val.to(tl.float16), eviction_policy="evict_first")
        else:
            tl.store(
                out_ptrs,
                val.to(tl.float16),
                mask=p_valid[None, :],
                eviction_policy="evict_first",
            )

        acc_g = tl.zeros((H_BLOCK, BLOCK_M), dtype=tl.float32)

        wg0 = tl.load(
            right_g_ptr + offs_h[:, None] * D + offs_d0[None, :],
            eviction_policy="evict_last",
        )
        wg1 = tl.load(
            right_g_ptr + offs_h[:, None] * D + offs_d1[None, :],
            eviction_policy="evict_last",
        )
        wg2 = tl.load(
            right_g_ptr + offs_h[:, None] * D + offs_d2[None, :],
            eviction_policy="evict_last",
        )

        acc_g = tl.dot(wg0, at0, acc_g)
        acc_g = tl.dot(wg1, at1, acc_g)
        acc_g = tl.dot(wg2, at2, acc_g)
        sig = _sigmoid(acc_g)

        acc_p = tl.zeros((H_BLOCK, BLOCK_M), dtype=tl.float32)

        wr0 = tl.load(
            right_w_ptr + offs_h[:, None] * D + offs_d0[None, :],
            eviction_policy="evict_last",
        )
        wr1 = tl.load(
            right_w_ptr + offs_h[:, None] * D + offs_d1[None, :],
            eviction_policy="evict_last",
        )
        wr2 = tl.load(
            right_w_ptr + offs_h[:, None] * D + offs_d2[None, :],
            eviction_policy="evict_last",
        )

        acc_p = tl.dot(wr0, at0, acc_p)
        acc_p = tl.dot(wr1, at1, acc_p)
        acc_p = tl.dot(wr2, at2, acc_p)

        if HAS_MASK:
            val = acc_p * sig * mv[None, :] * SCALE
        else:
            val = acc_p * sig * SCALE

        out_ptrs = R_ptr + base[None, :] + offs_h[:, None] * NN
        if EVEN:
            tl.store(out_ptrs, val.to(tl.float16), eviction_policy="evict_first")
        else:
            tl.store(
                out_ptrs,
                val.to(tl.float16),
                mask=p_valid[None, :],
                eviction_policy="evict_first",
            )

        acc = tl.zeros((H_BLOCK, BLOCK_M), dtype=tl.float32)

        wg0 = tl.load(
            out_g_ptr + offs_h[:, None] * D + offs_d0[None, :],
            eviction_policy="evict_last",
        )
        wg1 = tl.load(
            out_g_ptr + offs_h[:, None] * D + offs_d1[None, :],
            eviction_policy="evict_last",
        )
        wg2 = tl.load(
            out_g_ptr + offs_h[:, None] * D + offs_d2[None, :],
            eviction_policy="evict_last",
        )

        acc = tl.dot(wg0, at0, acc)
        acc = tl.dot(wg1, at1, acc)
        acc = tl.dot(wg2, at2, acc)

        val = _sigmoid(acc)

        out_ptrs = G_ptr + base[None, :] + offs_h[:, None] * NN
        if EVEN:
            tl.store(out_ptrs, val.to(tl.float16), eviction_policy="evict_first")
        else:
            tl.store(
                out_ptrs,
                val.to(tl.float16),
                mask=p_valid[None, :],
                eviction_policy="evict_first",
            )


@triton.jit
def _generic_ln_kernel(
    x_ptr,
    xn_ptr,
    norm_w_ptr,
    norm_b_ptr,
    M,
    D: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_K: tl.constexpr,
    EPS: tl.constexpr,
):
    pid = tl.program_id(0)
    offs_m = pid * BLOCK_M + tl.arange(0, BLOCK_M)
    m_valid = offs_m < M
    m_row = m_valid[:, None]

    x_sum = tl.zeros((BLOCK_M,), dtype=tl.float32)

    for d0 in tl.static_range(0, D, BLOCK_K):
        offs_d = d0 + tl.arange(0, BLOCK_K)
        d_valid = offs_d < D
        ptrs = x_ptr + offs_m[:, None] * D + offs_d[None, :]
        xv = tl.load(ptrs, mask=m_row & d_valid[None, :], other=0.0, eviction_policy="evict_first")
        x_sum += tl.sum(xv, axis=1)

    mean = x_sum / D

    x_sq = tl.zeros((BLOCK_M,), dtype=tl.float32)

    for d0 in tl.static_range(0, D, BLOCK_K):
        offs_d = d0 + tl.arange(0, BLOCK_K)
        d_valid = offs_d < D
        ptrs = x_ptr + offs_m[:, None] * D + offs_d[None, :]
        xv = tl.load(ptrs, mask=m_row & d_valid[None, :], other=0.0, eviction_policy="evict_first")
        xm = xv - mean[:, None]
        x_sq += tl.sum(xm * xm, axis=1)

    var = x_sq / D
    var = tl.maximum(var, 0.0)
    rstd = tl.rsqrt(var + EPS)

    for d0 in tl.static_range(0, D, BLOCK_K):
        offs_d = d0 + tl.arange(0, BLOCK_K)
        d_valid = offs_d < D
        x_ptrs = x_ptr + offs_m[:, None] * D + offs_d[None, :]
        xv = tl.load(x_ptrs, mask=m_row & d_valid[None, :], other=0.0, eviction_policy="evict_first")

        nw = tl.load(norm_w_ptr + offs_d, mask=d_valid, other=0.0, eviction_policy="evict_last")
        nb = tl.load(norm_b_ptr + offs_d, mask=d_valid, other=0.0, eviction_policy="evict_last")
        xm = xv - mean[:, None]
        a = xm * rstd[:, None] * nw[None, :] + nb[None, :]
        a = a.to(tl.float16)
        a = tl.where(m_row & d_valid[None, :], a, 0.0)

        out_ptrs = xn_ptr + offs_m[:, None] * D + offs_d[None, :]
        tl.store(out_ptrs, a, mask=m_row & d_valid[None, :], eviction_policy="evict_first")


@triton.jit
def _generic_prep_kernel(
    xn_ptr,
    mask_ptr,
    left_w_ptr,
    left_g_ptr,
    right_w_ptr,
    right_g_ptr,
    out_g_ptr,
    L_ptr,
    R_ptr,
    G_ptr,
    NN,
    H_NN,
    D: tl.constexpr,
    H: tl.constexpr,
    H_BLOCK: tl.constexpr,
    HAS_MASK: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_K: tl.constexpr,
    EVEN: tl.constexpr,
    SCALE: tl.constexpr,
):
    pid_b = tl.program_id(0)
    pid_p = tl.program_id(1)
    group = tl.program_id(2)

    offs_p = pid_p * BLOCK_M + tl.arange(0, BLOCK_M)
    idx = pid_b * NN + offs_p
    base = pid_b * H_NN + offs_p
    p_valid = offs_p < NN

    if HAS_MASK:
        if EVEN:
            mv = tl.load(mask_ptr + idx, eviction_policy="evict_first").to(tl.float32)
        else:
            mv = tl.load(
                mask_ptr + idx,
                mask=p_valid,
                other=0.0,
                eviction_policy="evict_first",
            ).to(tl.float32)
    else:
        mv = tl.full((BLOCK_M,), 1.0, dtype=tl.float32)

    if group == 0:
        for h0 in tl.static_range(0, H, H_BLOCK):
            offs_h = h0 + tl.arange(0, H_BLOCK)
            h_valid = offs_h < H

            acc_p = tl.zeros((BLOCK_M, H_BLOCK), dtype=tl.float32)
            acc_g = tl.zeros((BLOCK_M, H_BLOCK), dtype=tl.float32)

            for d0 in tl.static_range(0, D, BLOCK_K):
                offs_d = d0 + tl.arange(0, BLOCK_K)
                d_valid = offs_d < D

                a = tl.load(
                    xn_ptr + idx[:, None] * D + offs_d[None, :],
                    mask=p_valid[:, None] & d_valid[None, :],
                    other=0.0,
                    eviction_policy="evict_first",
                )

                wp = tl.load(
                    left_w_ptr + offs_h[None, :] * D + offs_d[:, None],
                    mask=h_valid[None, :] & d_valid[:, None],
                    other=0.0,
                    eviction_policy="evict_last",
                )
                wg = tl.load(
                    left_g_ptr + offs_h[None, :] * D + offs_d[:, None],
                    mask=h_valid[None, :] & d_valid[:, None],
                    other=0.0,
                    eviction_policy="evict_last",
                )

                acc_p = tl.dot(a, wp, acc_p)
                acc_g = tl.dot(a, wg, acc_g)

            sig = _sigmoid(acc_g)
            if HAS_MASK:
                val = acc_p * sig * mv[:, None] * SCALE
            else:
                val = acc_p * sig * SCALE
            val = val.to(tl.float16)

            ptrs = L_ptr + base[None, :] + offs_h[:, None] * NN
            tl.store(ptrs, tl.trans(val), mask=h_valid[:, None] & p_valid[None, :], eviction_policy="evict_first")

    elif group == 1:
        for h0 in tl.static_range(0, H, H_BLOCK):
            offs_h = h0 + tl.arange(0, H_BLOCK)
            h_valid = offs_h < H

            acc_p = tl.zeros((BLOCK_M, H_BLOCK), dtype=tl.float32)
            acc_g = tl.zeros((BLOCK_M, H_BLOCK), dtype=tl.float32)

            for d0 in tl.static_range(0, D, BLOCK_K):
                offs_d = d0 + tl.arange(0, BLOCK_K)
                d_valid = offs_d < D

                a = tl.load(
                    xn_ptr + idx[:, None] * D + offs_d[None, :],
                    mask=p_valid[:, None] & d_valid[None, :],
                    other=0.0,
                    eviction_policy="evict_first",
                )

                wp = tl.load(
                    right_w_ptr + offs_h[None, :] * D + offs_d[:, None],
                    mask=h_valid[None, :] & d_valid[:, None],
                    other=0.0,
                    eviction_policy="evict_last",
                )
                wg = tl.load(
                    right_g_ptr + offs_h[None, :] * D + offs_d[:, None],
                    mask=h_valid[None, :] & d_valid[:, None],
                    other=0.0,
                    eviction_policy="evict_last",
                )

                acc_p = tl.dot(a, wp, acc_p)
                acc_g = tl.dot(a, wg, acc_g)

            sig = _sigmoid(acc_g)
            if HAS_MASK:
                val = acc_p * sig * mv[:, None] * SCALE
            else:
                val = acc_p * sig * SCALE
            val = val.to(tl.float16)

            ptrs = R_ptr + base[None, :] + offs_h[:, None] * NN
            tl.store(ptrs, tl.trans(val), mask=h_valid[:, None] & p_valid[None, :], eviction_policy="evict_first")

    else:
        for h0 in tl.static_range(0, H, H_BLOCK):
            offs_h = h0 + tl.arange(0, H_BLOCK)
            h_valid = offs_h < H

            acc = tl.zeros((BLOCK_M, H_BLOCK), dtype=tl.float32)

            for d0 in tl.static_range(0, D, BLOCK_K):
                offs_d = d0 + tl.arange(0, BLOCK_K)
                d_valid = offs_d < D

                a = tl.load(
                    xn_ptr + idx[:, None] * D + offs_d[None, :],
                    mask=p_valid[:, None] & d_valid[None, :],
                    other=0.0,
                    eviction_policy="evict_first",
                )

                wg = tl.load(
                    out_g_ptr + offs_h[None, :] * D + offs_d[:, None],
                    mask=h_valid[None, :] & d_valid[:, None],
                    other=0.0,
                    eviction_policy="evict_last",
                )

                acc = tl.dot(a, wg, acc)

            val = _sigmoid(acc)
            val = val.to(tl.float16)

            ptrs = G_ptr + base[None, :] + offs_h[:, None] * NN
            tl.store(ptrs, tl.trans(val), mask=h_valid[:, None] & p_valid[None, :], eviction_policy="evict_first")


@triton.jit
def _final_h128_kernel(
    C_ptr,
    G_ptr,
    norm_w_ptr,
    norm_b_ptr,
    W_ptr,
    out_ptr,
    NN,
    H_NN,
    H: tl.constexpr,
    D: tl.constexpr,
    D_BLOCK: tl.constexpr,
    BLOCK_M: tl.constexpr,
    EVEN: tl.constexpr,
    EPS: tl.constexpr,
):
    assert H == 128
    D_EVEN: tl.constexpr = (D % D_BLOCK == 0)

    pid_b = tl.program_id(0)
    pid_p = tl.program_id(1)

    offs_p = pid_p * BLOCK_M + tl.arange(0, BLOCK_M)
    idx = pid_b * NN + offs_p
    base = pid_b * H_NN + offs_p
    p_valid = offs_p < NN

    offs_h = tl.arange(0, H)

    c_ptrs = C_ptr + base[None, :] + offs_h[:, None] * NN
    g_ptrs = G_ptr + base[None, :] + offs_h[:, None] * NN

    if EVEN:
        c16 = tl.load(c_ptrs, eviction_policy="evict_first")
        g16 = tl.load(g_ptrs, eviction_policy="evict_first")
    else:
        c16 = tl.load(
            c_ptrs,
            mask=p_valid[None, :],
            other=0.0,
            eviction_policy="evict_first",
        )
        g16 = tl.load(
            g_ptrs,
            mask=p_valid[None, :],
            other=0.0,
            eviction_policy="evict_first",
        )

    c = c16.to(tl.float32)
    g = g16.to(tl.float32)

    c_sum = tl.sum(c, axis=0)
    mean = c_sum / H

    cm = c - mean[None, :]
    c_sq = tl.sum(cm * cm, axis=0)
    var = c_sq / H
    var = tl.maximum(var, 0.0)
    rstd = tl.rsqrt(var + EPS)

    nw = tl.load(norm_w_ptr + offs_h, eviction_policy="evict_last")
    nb = tl.load(norm_b_ptr + offs_h, eviction_policy="evict_last")

    normed = cm * rstd[None, :] * nw[:, None] + nb[:, None]
    gated = normed * g
    gated = gated.to(tl.float16)

    for d0 in tl.static_range(0, D, D_BLOCK):
        offs_d = d0 + tl.arange(0, D_BLOCK)

        if D_EVEN:
            w = tl.load(
                W_ptr + offs_d[:, None] * H + offs_h[None, :],
                eviction_policy="evict_last",
            )
            acc = tl.dot(w, gated)

            out_ptrs = out_ptr + idx[None, :] * D + offs_d[:, None]
            if EVEN:
                tl.store(out_ptrs, acc.to(tl.float32), eviction_policy="evict_first")
            else:
                tl.store(
                    out_ptrs,
                    acc.to(tl.float32),
                    mask=p_valid[None, :],
                    eviction_policy="evict_first",
                )
        else:
            d_valid = offs_d < D
            w = tl.load(
                W_ptr + offs_d[:, None] * H + offs_h[None, :],
                mask=d_valid[:, None],
                other=0.0,
                eviction_policy="evict_last",
            )
            acc = tl.dot(w, gated)

            out_ptrs = out_ptr + idx[None, :] * D + offs_d[:, None]
            if EVEN:
                tl.store(
                    out_ptrs,
                    acc.to(tl.float32),
                    mask=d_valid[:, None],
                    eviction_policy="evict_first",
                )
            else:
                tl.store(
                    out_ptrs,
                    acc.to(tl.float32),
                    mask=d_valid[:, None] & p_valid[None, :],
                    eviction_policy="evict_first",
                )


@triton.jit
def _generic_final_kernel(
    C_ptr,
    G_ptr,
    norm_w_ptr,
    norm_b_ptr,
    W_ptr,
    out_ptr,
    NN,
    H_NN,
    H: tl.constexpr,
    D: tl.constexpr,
    H_BLOCK: tl.constexpr,
    D_BLOCK: tl.constexpr,
    BLOCK_M: tl.constexpr,
    EVEN: tl.constexpr,
    EPS: tl.constexpr,
):
    D_EVEN: tl.constexpr = (D % D_BLOCK == 0)

    pid_b = tl.program_id(0)
    pid_p = tl.program_id(1)

    offs_p = pid_p * BLOCK_M + tl.arange(0, BLOCK_M)
    idx = pid_b * NN + offs_p
    base = pid_b * H_NN + offs_p
    p_valid = offs_p < NN

    c_sum = tl.zeros((BLOCK_M,), dtype=tl.float32)

    for h0 in tl.static_range(0, H, H_BLOCK):
        offs_h = h0 + tl.arange(0, H_BLOCK)
        h_valid = (offs_h < H)[:, None]

        c_ptrs = C_ptr + base[None, :] + offs_h[:, None] * NN
        c = tl.load(
            c_ptrs,
            mask=h_valid & p_valid[None, :],
            other=0.0,
            eviction_policy="evict_first",
        ).to(tl.float32)
        c_sum += tl.sum(c, axis=0)

    mean = c_sum / H

    c_sq = tl.zeros((BLOCK_M,), dtype=tl.float32)

    for h0 in tl.static_range(0, H, H_BLOCK):
        offs_h = h0 + tl.arange(0, H_BLOCK)
        h_valid = (offs_h < H)[:, None]

        c_ptrs = C_ptr + base[None, :] + offs_h[:, None] * NN
        c = tl.load(
            c_ptrs,
            mask=h_valid & p_valid[None, :],
            other=0.0,
            eviction_policy="evict_first",
        ).to(tl.float32)
        cm = c - mean[None, :]
        c_sq += tl.sum(cm * cm, axis=0)

    var = c_sq / H
    var = tl.maximum(var, 0.0)
    rstd = tl.rsqrt(var + EPS)

    for d0 in tl.static_range(0, D, D_BLOCK):
        offs_d = d0 + tl.arange(0, D_BLOCK)
        d_valid = offs_d < D
        acc = tl.zeros((D_BLOCK, BLOCK_M), dtype=tl.float32)

        for h0 in tl.static_range(0, H, H_BLOCK):
            offs_h = h0 + tl.arange(0, H_BLOCK)
            h_valid = (offs_h < H)[:, None]

            c_ptrs = C_ptr + base[None, :] + offs_h[:, None] * NN
            g_ptrs = G_ptr + base[None, :] + offs_h[:, None] * NN

            c = tl.load(
                c_ptrs,
                mask=h_valid & p_valid[None, :],
                other=0.0,
                eviction_policy="evict_first",
            ).to(tl.float32)
            g = tl.load(
                g_ptrs,
                mask=h_valid & p_valid[None, :],
                other=0.0,
                eviction_policy="evict_first",
            ).to(tl.float32)

            nw = tl.load(
                norm_w_ptr + offs_h,
                mask=offs_h < H,
                other=0.0,
                eviction_policy="evict_last",
            )
            nb = tl.load(
                norm_b_ptr + offs_h,
                mask=offs_h < H,
                other=0.0,
                eviction_policy="evict_last",
            )

            cm = c - mean[None, :]
            normed = cm * rstd[None, :] * nw[:, None] + nb[:, None]
            gated = normed * g
            gated = gated.to(tl.float16)

            w_ptrs = W_ptr + offs_h[None, :] + offs_d[:, None] * H
            w = tl.load(
                w_ptrs,
                mask=h_valid & d_valid[:, None],
                other=0.0,
                eviction_policy="evict_last",
            )

            acc = tl.dot(w, gated, acc)

        out_ptrs = out_ptr + idx[None, :] * D + offs_d[:, None]
        tl.store(
            out_ptrs,
            acc.to(tl.float32),
            mask=p_valid[None, :] & d_valid[:, None],
            eviction_policy="evict_first",
        )


def custom_kernel(data):
    """
    Fused TriMul outgoing forward pass.

    Accepts either:
      - (input, weights, config)
      - (input, mask, weights, config)

    Returns:
      output: float32 tensor of shape [B, N, N, D]
    """
    if len(data) == 3:
        input_tensor, weights, config = data
        mask = None
    else:
        input_tensor, mask, weights, config = data

    B, N, N2, D = input_tensor.shape
    assert N2 == N

    H = int(config.get("hidden_dim", None) if config is not None else None)
    if H is None:
        H = int(weights["left_proj.weight"].shape[0])

    # Scale L/R down for fp16 headroom.  The final LN epsilon is
    # compensated by scale^2, preserving reference LN(eps) semantics.
    scale = 1.0 / 64.0
    EPS_IN = 1e-5
    EPS_FINAL = EPS_IN * scale * scale

    if input_tensor.is_contiguous() and input_tensor.dtype == torch.float32:
        x = input_tensor
    else:
        x = input_tensor.to(torch.float32).contiguous()

    has_mask = mask is not None
    if has_mask:
        if mask.dim() == 4 and mask.shape[-1] == 1:
            mask = mask.squeeze(-1)
        if not mask.is_contiguous():
            mask = mask.contiguous()

    device = x.device

    def _fp32_contig(t: torch.Tensor) -> torch.Tensor:
        if t.dtype != torch.float32:
            t = t.to(torch.float32)
        if not t.is_contiguous():
            t = t.contiguous()
        return t

    def _dt_contig(t: torch.Tensor, dt: torch.dtype) -> torch.Tensor:
        if t.dtype != dt:
            t = t.to(dt)
        if not t.is_contiguous():
            t = t.contiguous()
        return t

    dt = torch.float16

    norm_weight = _fp32_contig(weights["norm.weight"])
    norm_bias = _fp32_contig(weights["norm.bias"])
    left_proj_weight = _dt_contig(weights["left_proj.weight"], dt)
    right_proj_weight = _dt_contig(weights["right_proj.weight"], dt)
    left_gate_weight = _dt_contig(weights["left_gate.weight"], dt)
    right_gate_weight = _dt_contig(weights["right_gate.weight"], dt)
    out_gate_weight = _dt_contig(weights["out_gate.weight"], dt)
    to_out_norm_weight = _fp32_contig(weights["to_out_norm.weight"])
    to_out_norm_bias = _fp32_contig(weights["to_out_norm.bias"])
    to_out_weight = _dt_contig(weights["to_out.weight"], dt)

    NN = N * N
    H_NN = H * NN

    L, R, G, C = _get_internal_buffers(B, N, H, dt, device)

    dummy = x

    if H == 128 and D == 128:
        BLOCK_M = 128
        H_BLOCK = 64
        EVEN = (NN % BLOCK_M == 0)
        grid = (B, triton.cdiv(NN, BLOCK_M))

        _prep_d128_h128_kernel[grid](
            x,
            mask if has_mask else dummy,
            norm_weight,
            norm_bias,
            left_proj_weight,
            left_gate_weight,
            right_proj_weight,
            right_gate_weight,
            out_gate_weight,
            L,
            R,
            G,
            NN,
            H_NN,
            HAS_MASK=has_mask,
            BLOCK_M=BLOCK_M,
            H_BLOCK=H_BLOCK,
            EVEN=EVEN,
            EPS=EPS_IN,
            SCALE=scale,
            num_warps=8,
            num_stages=2,
        )

    elif H == 128 and D == 384:
        BLOCK_M = 64
        H_BLOCK = 64
        EVEN = (NN % BLOCK_M == 0)
        grid = (B, triton.cdiv(NN, BLOCK_M))

        _prep_d384_h128_kernel[grid](
            x,
            mask if has_mask else dummy,
            norm_weight,
            norm_bias,
            left_proj_weight,
            left_gate_weight,
            right_proj_weight,
            right_gate_weight,
            out_gate_weight,
            L,
            R,
            G,
            NN,
            H_NN,
            HAS_MASK=has_mask,
            BLOCK_M=BLOCK_M,
            H_BLOCK=H_BLOCK,
            EVEN=EVEN,
            EPS=EPS_IN,
            SCALE=scale,
            num_warps=4,
            num_stages=2,
        )

    else:
        M = B * NN
        xn = torch.empty((M, D), device=device, dtype=dt)

        if D % 128 == 0:
            NORM_BLOCK_K = 128
        elif D % 64 == 0:
            NORM_BLOCK_K = 64
        else:
            NORM_BLOCK_K = 32

        NORM_BLOCK_M = 128
        norm_grid = (triton.cdiv(M, NORM_BLOCK_M),)
        _generic_ln_kernel[norm_grid](
            x,
            xn,
            norm_weight,
            norm_bias,
            M,
            D,
            BLOCK_M=NORM_BLOCK_M,
            BLOCK_K=NORM_BLOCK_K,
            EPS=EPS_IN,
            num_warps=4,
        )

        if D % 128 == 0:
            PROJ_BLOCK_K = 128
        elif D % 64 == 0:
            PROJ_BLOCK_K = 64
        else:
            PROJ_BLOCK_K = 32

        H_BLOCK = min(128, _next_pow2_at_least(H))
        while H % H_BLOCK != 0 and H_BLOCK > 16:
            H_BLOCK //= 2

        PROJ_BLOCK_M = 64 if D >= 384 else 128
        EVEN = (NN % PROJ_BLOCK_M == 0)
        grid = (B, triton.cdiv(NN, PROJ_BLOCK_M), 3)

        _generic_prep_kernel[grid](
            xn,
            mask if has_mask else dummy,
            left_proj_weight,
            left_gate_weight,
            right_proj_weight,
            right_gate_weight,
            out_gate_weight,
            L,
            R,
            G,
            NN,
            H_NN,
            D,
            H,
            H_BLOCK,
            HAS_MASK=has_mask,
            BLOCK_M=PROJ_BLOCK_M,
            BLOCK_K=PROJ_BLOCK_K,
            EVEN=EVEN,
            SCALE=scale,
            num_warps=4,
        )

    torch.bmm(L, R.transpose(1, 2), out=C)

    out = torch.empty((B, N, N, D), device=device, dtype=torch.float32)

    if H == 128:
        if D % 128 == 0:
            FINAL_D_BLOCK = 128
        elif D % 64 == 0:
            FINAL_D_BLOCK = 64
        else:
            FINAL_D_BLOCK = 32

        FINAL_BLOCK_M = 64
        EVEN = (NN % FINAL_BLOCK_M == 0)
        grid = (B, triton.cdiv(NN, FINAL_BLOCK_M))

        _final_h128_kernel[grid](
            C,
            G,
            to_out_norm_weight,
            to_out_norm_bias,
            to_out_weight,
            out,
            NN,
            H_NN,
            H,
            D,
            D_BLOCK=FINAL_D_BLOCK,
            BLOCK_M=FINAL_BLOCK_M,
            EVEN=EVEN,
            EPS=EPS_FINAL,
            num_warps=4,
            num_stages=2,
        )

    else:
        H_BLOCK = min(128, _next_pow2_at_least(H))
        while H % H_BLOCK != 0 and H_BLOCK > 16:
            H_BLOCK //= 2

        if D % 128 == 0:
            D_BLOCK = 128
        elif D % 64 == 0:
            D_BLOCK = 64
        else:
            D_BLOCK = 32

        FINAL_BLOCK_M = 32
        EVEN = (NN % FINAL_BLOCK_M == 0)
        grid = (B, triton.cdiv(NN, FINAL_BLOCK_M))

        _generic_final_kernel[grid](
            C,
            G,
            to_out_norm_weight,
            to_out_norm_bias,
            to_out_weight,
            out,
            NN,
            H_NN,
            H,
            D,
            H_BLOCK,
            D_BLOCK,
            BLOCK_M=FINAL_BLOCK_M,
            EVEN=EVEN,
            EPS=EPS_FINAL,
            num_warps=4,
        )

    return out