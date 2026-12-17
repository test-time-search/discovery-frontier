"""
Search for non-negative step-function heights maximizing

    ||f*f||_2^2 / (||f*f||_1 * ||f*f||_inf)

under the official evaluator.

This program changes strategy from the previous coarse-to-fine target search:

1. It uses a much more targeted family of analytic seeds, especially
   symmetric endpoint-singular "product power" sequences.  These sequences are
   designed to make the autocorrelation flatter over a larger central interval,
   which is the main way to raise the lower bound.

2. It uses a fast FFT-based score surrogate that matches the official linear
   interpolation formula for the 2-norm and the normalized 1-norm.

3. It performs:
   - a broad seed sweep at moderate length;
   - multiplicative target-matching moves toward boxes, half-boxes, central
     boxes, cosine boxes, and analytic "flat-core" targets;
   - Adam polish with a smooth max approximation;
   - repeated upscaling and refinement;
   - randomized low-dimensional shape warps;
   - periodic re-seeding from the best global basin and from the previous
     submitted sequence.

All helpers are top-level and use no lambdas or nested closures.
"""

import math
import time

import numpy as np


# ---------------------------------------------------------------------------
# Basic utilities
# ---------------------------------------------------------------------------

def _next_pow2(n: int) -> int:
    n = int(n)
    if n <= 1:
        return 1
    p = 1
    while p < n:
        p <<= 1
    return p


def _safe_clip(h: np.ndarray, max_val: float = 1000.0) -> np.ndarray:
    h = np.asarray(h, dtype=np.float64)
    h = np.where(np.isfinite(h), h, 0.0)
    h = np.maximum(h, 0.0)
    h = np.minimum(h, float(max_val))
    return h


def _trim_trailing_zeros(h: np.ndarray, max_keep: int = 0) -> np.ndarray:
    h = _safe_clip(h)
    n = int(h.size)
    if n == 0:
        return h
    mx = float(np.max(h)) if n else 0.0
    tol = 1e-13 * max(1.0, mx)
    last = n - 1
    while last > 0 and h[last] <= tol:
        last -= 1
    if max_keep > 0:
        last = min(last, int(max_keep) - 1)
    return h[:last + 1].copy()


def _resample_nonneg(a: np.ndarray, n: int) -> np.ndarray:
    a = _safe_clip(a)
    n = int(n)
    if n <= 0:
        return np.zeros(0, dtype=np.float64)
    if a.size == 0:
        return np.ones(n, dtype=np.float64)
    if a.size == n:
        return a.copy()
    x0 = np.linspace(0.0, 1.0, int(a.size))
    x1 = np.linspace(0.0, 1.0, n)
    return np.maximum(np.interp(x1, x0, a), 0.0)


def _unit_l2(h: np.ndarray) -> np.ndarray:
    h = _safe_clip(h)
    if h.size == 0:
        return h
    s = float(np.linalg.norm(h))
    if s <= 1e-300:
        return h
    return h / s


def _final_output(h: np.ndarray, max_len: int = 196608) -> list:
    h = _safe_clip(h, 1000.0)
    h = _trim_trailing_zeros(h, max_keep=int(max_len))
    if h.size > int(max_len):
        h = _resample_nonneg(h, int(max_len))
    if h.size == 0 or float(np.sum(h)) < 0.01:
        h = np.ones(4096, dtype=np.float64)
    out = []
    for x in h:
        try:
            y = float(x)
        except Exception:
            y = 0.0
        if not np.isfinite(y):
            y = 0.0
        out.append(max(0.0, y))
    return out


# ---------------------------------------------------------------------------
# Fast exact evaluator surrogate
# ---------------------------------------------------------------------------

def _fft_conv_full_nonneg(a: np.ndarray) -> np.ndarray:
    a = np.asarray(a, dtype=np.float64)
    n = int(a.size)
    if n <= 0:
        return np.zeros(0, dtype=np.float64)
    if n == 1:
        return np.array([float(a[0]) * float(a[0])], dtype=np.float64)

    out_len = 2 * n - 1
    L = _next_pow2(out_len)
    A = np.zeros(L, dtype=np.float64)
    A[:n] = a
    F = np.fft.rfft(A)
    out = np.fft.irfft(F * F, n=L)[:out_len]
    return np.maximum(out, 0.0)


def _score_from_conv(c: np.ndarray) -> float:
    c = np.asarray(c, dtype=np.float64)
    m = int(c.size)
    if m == 0:
        return 0.0
    c = np.maximum(c, 0.0)
    s1 = float(np.sum(c))
    if s1 <= 0.0:
        return 0.0
    mx = float(np.max(c))
    if mx <= 0.0:
        return 0.0
    s2 = float(np.sum(c * c))
    if m > 1:
        sadj = float(np.sum(c[:-1] * c[1:]))
    else:
        sadj = 0.0
    return float((2.0 * s2 + sadj) / (3.0 * s1 * mx))


def _fast_score(h: np.ndarray) -> float:
    h = np.asarray(h, dtype=np.float64)
    if h.size == 0:
        return 0.0
    h = np.maximum(h, 0.0)
    if float(np.sum(h)) <= 0.0:
        return 0.0
    c = _fft_conv_full_nonneg(h)
    return _score_from_conv(c)


# ---------------------------------------------------------------------------
# Seed families
# ---------------------------------------------------------------------------

def _abel_base(n: int) -> np.ndarray:
    n = int(n)
    if n <= 0:
        return np.zeros(0, dtype=np.float64)
    h = np.empty(n, dtype=np.float64)
    h[0] = 1.0
    for k in range(1, n):
        h[k] = h[k - 1] * (2.0 * k - 1.0) / (2.0 * k)
    return h


def _two_sided_power_sum(n: int, alpha: float, eps: float) -> np.ndarray:
    n = int(n)
    if n <= 0:
        return np.zeros(0, dtype=np.float64)
    i = np.arange(n, dtype=np.float64)
    x = (i + eps) / float(n)
    y = (1.0 - i / float(max(1, n - 1)))
    y = np.maximum(y, eps / float(n))
    h = np.power(x, -float(alpha)) + np.power(y, -float(alpha))
    return _safe_clip(h)


def _two_sided_power_product(n: int, alpha: float, eps: float) -> np.ndarray:
    """
    New high-priority seed family:
        h_i = (i+eps)^(-alpha) * (n-i+eps)^(-alpha)

    This is a symmetric sequence with strong endpoint singularities.  It is
    intended to produce a flatter central autocorrelation than the additive
    two-sided power seed.
    """
    n = int(n)
    if n <= 0:
        return np.zeros(0, dtype=np.float64)
    i = np.arange(n, dtype=np.float64)
    a = (i + eps) / float(n)
    b = (float(n) - i + eps) / float(n)
    h = np.power(a, -float(alpha)) * np.power(b, -float(alpha))
    return _safe_clip(h)


def _flat_core_window(n: int, core_half: float, edge_power: float, edge_eps: float) -> np.ndarray:
    """
    Symmetric window with a flat high core and gentle edge roll-off.
    Used as a shape multiplier to suppress tail area in the convolution.
    """
    n = int(n)
    if n <= 0:
        return np.zeros(0, dtype=np.float64)
    x = np.linspace(0.0, 1.0, n)
    core = float(np.clip(core_half, 0.02, 0.48))
    left = (x < 0.5 - core)
    right = (x > 0.5 + core)
    w = np.ones(n, dtype=np.float64)
    if np.any(left):
        u = (0.5 - core - x[left]) / max(1e-12, 0.5 - core)
        u = np.clip(u, 0.0, 1.0)
        w[left] = np.power(np.clip(1.0 - u, edge_eps, 1.0), float(edge_power))
    if np.any(right):
        u = (x[right] - (0.5 + core)) / max(1e-12, 0.5 - core)
        u = np.clip(u, 0.0, 1.0)
        w[right] = np.power(np.clip(1.0 - u, edge_eps, 1.0), float(edge_power))
    return np.clip(w, 0.0, 1.0)


def _smooth_box_root_coeffs(m: int) -> np.ndarray:
    """
    Coefficients of the positive root of 1 + z + ... + z^(m-1).

    Uses the classic nonlinear recurrence:
        c[0] = 1
        c[k] = 0.5 * (delta_k - sum_{i=1}^{k-1} c[i] c[k-i])
    where delta_k = 1 if k < m else 0.
    """
    m = int(m)
    if m <= 0:
        return np.zeros(0, dtype=np.float64)
    c = np.zeros(m, dtype=np.float64)
    c[0] = 1.0
    for k in range(1, m):
        s = 0.0
        half = 0.5
        lo = 1
        hi = k
        while lo < hi:
            s += c[lo] * c[k - lo]
            lo += 1
            hi -= 1
            s += c[lo] * c[k - lo]
        if lo == hi:
            s += c[lo] * c[k - lo]
        c[k] = half * (1.0 - s)
        if c[k] < 0.0:
            c[k] = 0.0
    return c


def _box_root_seed(n: int, mode: str, alpha: float) -> np.ndarray:
    """
    Build a length-n seed from the root of a box polynomial.
    """
    n = int(n)
    if n <= 0:
        return np.zeros(0, dtype=np.float64)

    if mode == "left":
        m = 2 * n - 1
        if m > 4096:
            h = _abel_base(n)
        else:
            q = _smooth_box_root_coeffs(m)
            h = q[:n].copy()
    elif mode == "middle":
        m = 3 * n - 1
        if m > 8192:
            h = _two_sided_power_sum(n, 0.42, 0.35)
        else:
            q = _smooth_box_root_coeffs(m)
            start = (m - n) // 2
            h = q[start:start + n].copy()
    elif mode == "ends":
        m = 2 * n - 1
        if m > 4096:
            h = _two_sided_power_sum(n, 0.42, 0.35)
        else:
            q = _smooth_box_root_coeffs(m)
            h = q[:n].copy()
            rev = q[m - 1:m - n - 1:-1].copy()
            h = 0.55 * h + 0.45 * rev
    else:
        h = _abel_base(n)

    if alpha > 0.0:
        x = np.linspace(0.0, 1.0, n)
        w = np.cos(0.5 * math.pi * x * float(alpha)) ** 2
        h = h * w

    h = _safe_clip(h)
    if float(np.sum(h)) <= 0.0:
        h = np.ones(n, dtype=np.float64)
    return _unit_l2(h)


def _cosine_bump_seed(n: int, left_a: float, right_b: float, power: float) -> np.ndarray:
    n = int(n)
    if n <= 0:
        return np.zeros(0, dtype=np.float64)
    x = np.linspace(0.0, 1.0, n)
    a = float(np.clip(left_a, 0.0, 0.9))
    b = float(np.clip(right_b, a + 1e-4, 1.0))
    h = np.zeros(n, dtype=np.float64)
    m = (x >= a) & (x <= b)
    if np.any(m):
        u = (x[m] - a) / max(1e-12, b - a)
        h[m] = np.cos(0.5 * math.pi * (u - 0.5)) ** float(power)
    h = np.maximum(h, 0.0)
    if float(np.sum(h)) <= 0.0:
        h = np.ones(n, dtype=np.float64)
    return _unit_l2(h)


def _previous_sequence() -> np.ndarray:
    try:
        prev = np.asarray(height_sequence_1, dtype=np.float64)
    except Exception:
        return np.zeros(0, dtype=np.float64)
    prev = _safe_clip(prev)
    prev = _trim_trailing_zeros(prev)
    if prev.size == 0 or float(np.sum(prev)) <= 0.01:
        return np.zeros(0, dtype=np.float64)
    return prev


# ---------------------------------------------------------------------------
# Target shapes
# ---------------------------------------------------------------------------

def _box_target(m: int, a: float, b: float, corner: float) -> np.ndarray:
    m = int(m)
    if m <= 0:
        return np.zeros(0, dtype=np.float64)
    x = np.linspace(0.0, 1.0, m)
    a = float(np.clip(a, 0.02, 0.98))
    b = float(np.clip(b, a + 1e-3, 0.98))
    c = float(np.clip(corner, 0.0, 0.35))
    t = np.zeros(m, dtype=np.float64)

    ml = (x >= a) & (x <= b)
    t[ml] = 1.0

    if c > 1e-4:
        ml = (x >= a - c) & (x < a)
        if np.any(ml):
            u = 0.5 * (1.0 + np.cos(math.pi * (x[ml] - (a - c)) / max(1e-12, c)))
            t[ml] = np.minimum(t[ml], u * u)
        mr = (x > b) & (x <= b + c)
        if np.any(mr):
            u = 0.5 * (1.0 + np.cos(math.pi * ((x[mr] - b) / max(1e-12, c))))
            t[mr] = np.minimum(t[mr], u * u)

    return np.clip(t, 0.0, 1.0)


def _half_box_target(m: int, a: float, b: float) -> np.ndarray:
    m = int(m)
    if m <= 0:
        return np.zeros(0, dtype=np.float64)
    x = np.linspace(0.0, 1.0, m)
    a = float(np.clip(a, 0.0, 0.9))
    b = float(np.clip(b, a + 1e-3, 0.98))
    t = np.zeros(m, dtype=np.float64)
    mt = x >= a
    t[mt] = 1.0
    mr = x > b
    if np.any(mr):
        u = (x[mr] - b) / max(1e-12, 1.0 - b)
        t[mr] = np.cos(0.5 * math.pi * np.clip(u, 0.0, 1.0)) ** 2
    return np.clip(t, 0.0, 1.0)


def _cosine_target(m: int, a: float, b: float) -> np.ndarray:
    m = int(m)
    if m <= 0:
        return np.zeros(0, dtype=np.float64)
    x = np.linspace(0.0, 1.0, m)
    a = float(np.clip(a, 0.02, 0.98))
    b = float(np.clip(b, a + 1e-3, 0.98))
    t = np.zeros(m, dtype=np.float64)
    mt = (x >= a) & (x <= b)
    if np.any(mt):
        u = (x[mt] - a) / max(1e-12, b - a)
        t[mt] = 0.5 * (1.0 + np.cos(math.pi * (u - 0.5)))
    return np.clip(t, 0.0, 1.0)


def _random_target(m: int, rng: np.random.Generator, kind: str) -> np.ndarray:
    m = int(m)
    if kind == "box":
        a = float(rng.uniform(0.08, 0.40))
        b = float(rng.uniform(a + 0.22, 0.94))
        c = float(rng.uniform(0.0, 0.12))
        return _box_target(m, a, b, c)
    if kind == "half":
        a = float(rng.uniform(0.0, 0.12))
        b = float(rng.uniform(0.72, 0.97))
        return _half_box_target(m, a, b)
    if kind == "cos":
        a = float(rng.uniform(0.10, 0.36))
        b = float(rng.uniform(a + 0.28, 0.90))
        return _cosine_target(m, a, b)

    # central box, biased to a wider central core
    mid = 0.5
    half = float(rng.uniform(0.28, 0.48))
    a = max(0.02, mid - half)
    b = min(0.98, mid + half)
    c = float(rng.uniform(0.0, 0.10))
    return _box_target(m, a, b, c)


# ---------------------------------------------------------------------------
# Multiplicative target moves
# ---------------------------------------------------------------------------

def _plus_cross(h: np.ndarray, t: np.ndarray) -> np.ndarray:
    h = _safe_clip(h)
    t = _safe_clip(t)
    n = int(h.size)
    if n <= 0:
        return np.zeros(0, dtype=np.float64)
    need = 2 * n - 1
    if t.size < need:
        t = np.concatenate([t, np.zeros(need - t.size, dtype=np.float64)])
    t = t[:need]
    tr = t[::-1].copy()
    L = _next_pow2(n + need - 1)
    H = np.zeros(L, dtype=np.float64)
    T = np.zeros(L, dtype=np.float64)
    H[:n] = h
    T[:need] = tr
    conv = np.fft.irfft(np.fft.rfft(H) * np.fft.rfft(T), n=L)
    idx = np.arange(need - 1, need - 1 - n, -1, dtype=int)
    return np.maximum(conv[idx], 0.0)


def _multiplicative_target_step(h: np.ndarray, target: np.ndarray, beta: float,
                                clip_low: float, clip_high: float) -> np.ndarray:
    h = _safe_clip(h)
    n = int(h.size)
    if n <= 0:
        return h
    if float(np.sum(h)) <= 0.0:
        return h

    c = _fft_conv_full_nonneg(h)
    if c.size == 0 or float(np.max(c)) <= 0.0:
        return h

    t = _safe_clip(target)
    if t.size != c.size:
        x0 = np.linspace(0.0, 1.0, int(t.size))
        x1 = np.linspace(0.0, 1.0, int(c.size))
        t = np.interp(x1, x0, t)

    tn = t / max(1e-300, float(np.max(t)) if t.size else 1.0)
    cn = c / max(1e-300, float(np.max(c)))

    N = _plus_cross(h, tn)
    D = _plus_cross(h, cn)
    ratio = N / (D + 1e-14)
    ratio = np.clip(ratio, float(clip_low), float(clip_high))
    h2 = h * np.power(ratio, float(beta))
    h2 = np.maximum(h2, 0.0)
    if float(np.sum(h2)) <= 0.0:
        return h
    return _unit_l2(h2)


def _target_polish(h0: np.ndarray, budget: float, rng: np.random.Generator):
    h = _safe_clip(h0)
    n = int(h.size)
    if n <= 0:
        return h, 0.0

    m = 2 * n - 1
    best_h = h.copy()
    best_val = _fast_score(h)
    t0 = time.time()

    def time_left():
        return max(0.0, float(budget) - (time.time() - t0))

    kinds = ["box", "central", "half", "cos"]

    # Larger steps early, smaller steps later.
    for phase in range(3):
        it = 0
        while time_left() > 1.2 and it < 260:
            it += 1
            kind = kinds[int(rng.integers(0, len(kinds)))]
            target = _random_target(m, rng, kind)

            if phase == 0:
                betas = (0.08, 0.14, 0.22, 0.32)
                low = float(np.clip(0.68 + 0.22 * rng.random(), 0.42, 0.95))
            elif phase == 1:
                betas = (0.05, 0.09, 0.15, 0.24)
                low = float(np.clip(0.80 + 0.14 * rng.random(), 0.55, 0.95))
            else:
                betas = (0.025, 0.05, 0.09, 0.14)
                low = float(np.clip(0.90 + 0.08 * rng.random(), 0.70, 0.98))

            hi = 1.0 / max(1e-12, low)
            for beta in betas:
                if time_left() < 0.4:
                    break
                h2 = _multiplicative_target_step(h, target, beta, low, hi)
                v2 = _fast_score(h2)
                if v2 > best_val + 1e-14:
                    best_val = float(v2)
                    best_h = h2.copy()
                    h = h2
                    if it < 80 or v2 > 0.965:
                        print(f"      target it={it} phase={phase} kind={kind} beta={beta:.2f}: {v2:.10f}",
                              flush=True)
    return best_h, float(best_val)


# ---------------------------------------------------------------------------
# Gradient polish
# ---------------------------------------------------------------------------

def _l2_grad_from_conv(c: np.ndarray) -> np.ndarray:
    c = np.asarray(c, dtype=np.float64)
    m = int(c.size)
    g = np.zeros(m, dtype=np.float64)
    if m == 0:
        return g
    if m == 1:
        g[0] = 4.0 * c[0]
        return g
    g[0] = 4.0 * c[0] + c[1]
    g[-1] = 4.0 * c[-1] + c[-2]
    if m > 2:
        g[1:-1] = 4.0 * c[1:-1] + c[:-2] + c[2:]
    return g


def _backprop_conv_grad_to_h(g: np.ndarray, h: np.ndarray) -> np.ndarray:
    h = np.asarray(h, dtype=np.float64)
    g = np.asarray(g, dtype=np.float64)
    n = int(h.size)
    m = int(g.size)
    if n <= 0 or m <= 0:
        return np.zeros(n, dtype=np.float64)

    need = 2 * n - 1
    if m < need:
        g = np.concatenate([g, np.zeros(need - m, dtype=np.float64)])
    elif m > need:
        g = g[:need]

    gr = g[::-1].copy()
    L = _next_pow2(n + need - 1)
    G = np.zeros(L, dtype=np.float64)
    H = np.zeros(L, dtype=np.float64)
    G[:need] = gr
    H[:n] = h
    conv = np.fft.irfft(np.fft.rfft(G) * np.fft.rfft(H), n=L)
    idx = np.arange(need - 1, need - 1 - n, -1, dtype=int)
    return 2.0 * conv[idx]


def _score_grad_softmax(h: np.ndarray, temp: float):
    h = np.asarray(h, dtype=np.float64)
    n = int(h.size)
    if n <= 0:
        return 0.0, np.zeros(0, dtype=np.float64)

    h = np.maximum(h, 0.0)
    if float(np.sum(h)) <= 0.0:
        return 0.0, np.zeros(n, dtype=np.float64)

    c = _fft_conv_full_nonneg(h)
    m = int(c.size)
    if m == 0:
        return 0.0, np.zeros(n, dtype=np.float64)

    s = float(np.sum(c))
    if s <= 0.0:
        return 0.0, np.zeros(n, dtype=np.float64)

    mx = float(np.max(c))
    t = max(1e-10, float(temp))
    z = np.exp(np.clip((c - mx) / t, -80.0, 80.0))
    zsum = float(np.sum(z))
    if zsum <= 0.0:
        zsum = 1.0
    p = z / zsum
    msoft = mx + t * math.log(zsum / float(m))

    if m == 1:
        B = 2.0 * c[0] * c[0]
    else:
        B = 2.0 * float(np.sum(c * c)) + float(np.sum(c[:-1] * c[1:]))

    val = B / (3.0 * s * msoft)

    dB = _l2_grad_from_conv(c)
    dS = np.ones(m, dtype=np.float64)
    dM = p
    denom = s * msoft
    if denom <= 0.0:
        return float(val), np.zeros(n, dtype=np.float64)

    gc = (dB * msoft - (B / s) * dS * msoft - (B / s) * s * dM) / (s * msoft)
    return float(val), _backprop_conv_grad_to_h(gc, h)


class _Adam:
    def __init__(self, n: int, lr: float):
        self.m = np.zeros(int(n), dtype=np.float64)
        self.v = np.zeros(int(n), dtype=np.float64)
        self.t = 0
        self.lr = float(lr)

    def step(self, x: np.ndarray, g: np.ndarray) -> np.ndarray:
        self.t += 1
        b1 = 0.90
        b2 = 0.999
        eps = 1e-8
        self.m = b1 * self.m + (1.0 - b1) * g
        self.v = b2 * self.v + (1.0 - b2) * (g * g)
        mh = self.m / (1.0 - b1 ** self.t)
        vh = self.v / (1.0 - b2 ** self.t)
        return x + self.lr * mh / (np.sqrt(vh) + eps)


def _adam_polish(h0: np.ndarray, max_steps: int, lr0: float, temp0: float,
                 rng: np.random.Generator, time_limit: float):
    h = _unit_l2(h0)
    n = int(h.size)
    if n <= 0:
        return h, 0.0

    best_h = h.copy()
    best_val = _fast_score(h)
    opt = _Adam(n, lr0)
    t0 = time.time()
    max_steps = int(max_steps)
    max_steps = max(1, max_steps)

    for st in range(max_steps):
        if time.time() - t0 > float(time_limit):
            break

        frac = float(st + 1) / float(max_steps)
        lr = lr0 * ((0.0012 * lr0) ** frac)
        opt.lr = max(1e-9, lr)
        temp = max(1e-9, temp0 * ((0.010 * temp0) ** frac))

        _, grad = _score_grad_softmax(h, temp)
        gn = float(np.linalg.norm(grad))
        if gn > 1e-14:
            g = grad / gn
        else:
            g = rng.normal(size=n)

        # Periodically nudge toward a good target to avoid pure gradient stagnation.
        if (st + 1) % 120 == 0 and time_limit - (time.time() - t0) > 5.0:
            m = 2 * n - 1
            target = _random_target(m, rng, "central")
            h2 = _multiplicative_target_step(h, target, 0.07, 0.90, 1.10)
            v2 = _fast_score(h2)
            if v2 > best_val + 1e-14:
                best_val = v2
                best_h = h2.copy()
                h = h2

        h2 = opt.step(h, g)
        h2 = np.maximum(h2, 0.0)
        if float(np.sum(h2)) <= 0.0:
            h2 = best_h.copy()
        h = _unit_l2(h2)

        if (st + 1) % 20 == 0:
            v = _fast_score(h)
            if v > best_val:
                best_val = v
                best_h = h.copy()

    v = _fast_score(best_h)
    if v > best_val:
        best_val = v
    return best_h, float(best_val)


# ---------------------------------------------------------------------------
# Low-dimensional shape search
# ---------------------------------------------------------------------------

def _seed_candidate_list(n: int, rng: np.random.Generator):
    cands = []

    # Previous solution.
    try:
        prev = np.asarray(height_sequence_1, dtype=np.float64)
    except Exception:
        prev = np.zeros(0, dtype=np.float64)
    prev = _safe_clip(prev)
    prev = _trim_trailing_zeros(prev)
    if prev.size > 0:
        p = _resample_nonneg(prev, n)
        if float(np.sum(p)) > 0.01:
            cands.append(("prev", p))

    # Pure Abel, still useful as a one-sided flat-half baseline.
    cands.append(("abel", _abel_base(n)))

    # Additive two-sided powers.
    for alpha in (0.25, 0.32, 0.38, 0.42, 0.45, 0.47, 0.485):
        for eps in (0.35, 0.6, 1.0):
            cands.append((f"tpsum-{alpha:.3f}-{eps:.1f}", _two_sided_power_sum(n, alpha, eps)))

    # New: multiplicative endpoint-power seeds.
    for alpha in (0.18, 0.25, 0.32, 0.38, 0.42, 0.45, 0.47, 0.482, 0.488, 0.492):
        for eps in (0.35, 0.7, 1.2):
            cands.append((f"tpprod-{alpha:.3f}-{eps:.1f}", _two_sided_power_product(n, alpha, eps)))

    # Box-root seeds.
    for mode in ("left", "middle", "ends"):
        for alpha in (0.0, 0.35, 0.70):
            cands.append((f"boxroot-{mode}-{alpha:.1f}", _box_root_seed(n, mode, alpha)))

    # Cosine bumps.
    for a, b, p in (
        (0.05, 0.95, 1.0),
        (0.10, 0.90, 1.5),
        (0.15, 0.85, 2.0),
        (0.00, 1.00, 0.7),
        (0.20, 0.80, 1.2),
    ):
        cands.append((f"cos-{a:.2f}-{b:.2f}-{p:.1f}", _cosine_bump_seed(n, a, b, p)))

    # Explicit flat-core windows, both alone and multiplied onto endpoint-power seeds.
    base_names = [name for name, _ in cands]
    for core_half in (0.22, 0.30, 0.38):
        for edge_power in (1.2, 2.0, 3.0):
            w = _flat_core_window(n, core_half, edge_power, 0.05)
            cands.append((f"flatcore-{core_half:.2f}-{edge_power:.1f}", w))

            # Multiply window onto several strong bases.
            for base_name in ("abel", "tpprod-0.450-0.7", "tpprod-0.482-1.2", "tpsum-0.450-1.0"):
                if base_name in base_names:
                    arr = None
                    for nm, aa in cands:
                        if nm == base_name:
                            arr = aa
                            break
                    if arr is not None:
                        h = arr * w
                        if float(np.sum(h)) > 0.0:
                            cands.append((f"flatcore-{core_half:.2f}-{edge_power:.1f}-{base_name}", h))

    # Random smoothed variants.
    pool = []
    for name, arr in cands:
        if name.startswith("flatcore"):
            continue
        pool.append((name, arr))
    for _ in range(22):
        base = pool[int(rng.integers(0, len(pool)))]
        name, arr = base
        arr = _resample_nonneg(arr, n)
        x = np.linspace(0.0, 1.0, n)
        center = float(rng.uniform(0.35, 0.65))
        width = float(rng.uniform(0.10, 0.45))
        amp = float(rng.uniform(0.60, 1.40))
        w = amp * np.exp(-((x - center) / width) ** 2)
        w = 0.55 + 0.45 * w
        arr2 = arr * w
        if float(np.sum(arr2)) > 0.0:
            cands.append((f"smooth-{name}", arr2))

    return cands


def _seed_sweep(n: int, budget: float, rng: np.random.Generator):
    t0 = time.time()
    best_h = None
    best_val = -1.0

    def time_left():
        return max(0.0, float(budget) - (time.time() - t0))

    cands = _seed_candidate_list(n, rng)
    print(f"  seed sweep n={n}: {len(cands)} candidates", flush=True)

    for name, h in cands:
        if time_left() <= 1.0:
            break
        h = _unit_l2(h)
        try:
            v = float(_fast_score(h))
        except Exception:
            continue
        if v > best_val:
            best_val = v
            best_h = h.copy()
            if best_val > 0.955:
                print(f"    seed {name}: {v:.10f}", flush=True)

    if best_h is None:
        best_h = _abel_base(n)
        best_val = _fast_score(best_h)
    return best_h, float(best_val)


# ---------------------------------------------------------------------------
# Upscale-and-refine pipeline
# ---------------------------------------------------------------------------

def _upscale_and_refine(h_best: np.ndarray, target_len: int, budget: float,
                        rng: np.random.Generator):
    h = _resample_nonneg(h_best, target_len)
    best_h = h.copy()
    best_val = _fast_score(h)
    t0 = time.time()

    def time_left():
        return max(0.0, float(budget) - (time.time() - t0))

    print(f"  upscale/refine to {target_len}: initial={best_val:.10f}", flush=True)

    if time_left() > 35.0:
        h1, v1 = _target_polish(h, min(32.0, time_left() * 0.62), rng)
        if v1 > best_val:
            best_val = v1
            best_h = h1
            print(f"    after target polish: {best_val:.10f}", flush=True)

    if time_left() > 45.0:
        # Quick low-dim shape perturbations around current vector.
        h2 = best_h
        v_try = best_val
        for _ in range(14):
            if time_left() < 4.0:
                break
            x = np.linspace(0.0, 1.0, target_len)

            # Random central-core boost / side suppression.
            center = float(rng.uniform(0.42, 0.58))
            width = float(rng.uniform(0.10, 0.38))
            amp = float(rng.uniform(-0.22, 0.38))
            w = 1.0 + amp * np.exp(-((x - center) / width) ** 2)
            w = np.clip(w, 0.12, 1.9)
            h_try = h2 * w
            v_try = _fast_score(h_try)
            if v_try > best_val + 1e-14:
                best_val = v_try
                best_h = _unit_l2(h_try)
                print(f"      shape bump: {best_val:.10f}", flush=True)

            # Random flat-core multiplier.
            core_half = float(rng.uniform(0.20, 0.42))
            edge_power = float(rng.uniform(1.2, 3.2))
            w2 = _flat_core_window(target_len, core_half, edge_power, 0.05)
            w2 = 0.85 + 0.15 * w2
            h_try = best_h * w2
            v_try = _fast_score(h_try)
            if v_try > best_val + 1e-14:
                best_val = v_try
                best_h = _unit_l2(h_try)
                print(f"      flat-core bump: {best_val:.10f}", flush=True)

    if time_left() > 40.0:
        n = target_len
        lr = 0.00010 if n >= 131072 else (0.00016 if n >= 65536 else 0.00026)
        max_steps = int(min(25000, max(1200, (time_left() - 8.0) * 55)))
        h3, v3 = _adam_polish(best_h, max_steps, lr, 0.00032, rng,
                              time_limit=max(10.0, time_left() - 6.0))
        if v3 > best_val:
            best_val = v3
            best_h = h3
            print(f"    after adam: {best_val:.10f}", flush=True)

    if time_left() > 15.0:
        h4, v4 = _target_polish(best_h, min(16.0, time_left() * 0.9), rng)
        if v4 > best_val:
            best_val = v4
            best_h = h4
            print(f"    final target polish: {best_val:.10f}", flush=True)

    return best_h, float(best_val)


# ---------------------------------------------------------------------------
# Main search
# ---------------------------------------------------------------------------

def construct_function():
    """
    Returns a list of nonnegative heights intended to maximize the official
    lower-bound objective.  The function returns when its internal time budget
    is exhausted.
    """
    t_start = time.time()
    BUDGET = 945.0
    rng = np.random.default_rng(20261201)

    best_h = None
    best_val = -1.0

    def time_left():
        return max(0.0, BUDGET - (time.time() - t_start))

    def update(h, tag):
        nonlocal best_h, best_val
        if h is None:
            return
        h = np.asarray(h, dtype=np.float64)
        if h.size == 0:
            return
        h = _safe_clip(h, 1000.0)
        h = _trim_trailing_zeros(h, max_keep=196608)
        if h.size == 0 or float(np.sum(h)) <= 0.01:
            return
        try:
            v = float(_fast_score(h))
        except Exception:
            return
        if v > best_val + 1e-15:
            best_val = float(v)
            best_h = h.copy()
            print(f"NEW BEST {tag}: {v:.10f}, len={len(h)}, t={time.time()-t_start:.1f}s",
                  flush=True)

    # -------------------------------------------------------------------------
    # Start from several moderate resolutions and find a strong seed.
    # -------------------------------------------------------------------------

    n0 = 8192
    if time_left() > 70.0:
        h0, v0 = _seed_sweep(n0, min(32.0, time_left() * 0.55), rng)
        update(h0, "seed-8192")

    n1 = 16384
    if time_left() > 105.0:
        h1, v1 = _seed_sweep(n1, min(52.0, time_left() * 0.55), rng)
        update(h1, "seed-16384")

    n2 = 32768
    if time_left() > 140.0:
        h2, v2 = _seed_sweep(n2, min(80.0, time_left() * 0.60), rng)
        update(h2, "seed-32768")

    # If we have a prior sequence, polish it at 32768 as well.
    try:
        prev = np.asarray(height_sequence_1, dtype=np.float64)
    except Exception:
        prev = np.zeros(0, dtype=np.float64)
    prev = _safe_clip(prev)
    prev = _trim_trailing_zeros(prev)
    if prev.size > 0 and time_left() > 105.0:
        hp = _resample_nonneg(prev, 32768)
        hp1, vp1 = _target_polish(hp, min(50.0, time_left() * 0.55), rng)
        update(hp1, "prior-target-32768")

    # -------------------------------------------------------------------------
    # Upscale to 65536 and refine.
    # -------------------------------------------------------------------------

    if best_h is None:
        best_h = _abel_base(32768)
        update(best_h, "fallback-abel-32768")

    if time_left() > 230.0:
        h6, v6 = _upscale_and_refine(best_h, 65536, min(185.0, time_left() * 0.74), rng)
        update(h6, "main-65536")

        # A separate independent 65536 seed sweep can escape from the first basin.
        if time_left() > 95.0:
            h6b, v6b = _seed_sweep(65536, min(72.0, time_left() * 0.62), rng)
            update(h6b, "main-65536-altseed")
            if v6b > best_val - 0.001 and time_left() > 58.0:
                h6c, v6c = _upscale_and_refine(h6b, 65536, min(52.0, time_left() * 0.65), rng)
                update(h6c, "main-65536-altrefine")

    # -------------------------------------------------------------------------
    # Try longer length if enough time remains.
    # -------------------------------------------------------------------------

    if best_h is not None and time_left() > 210.0:
        h8, v8 = _upscale_and_refine(best_h, 131072, min(165.0, time_left() * 0.72), rng)
        update(h8, "long-131072")

    # -------------------------------------------------------------------------
    # Final robust polish at a safe length.
    # -------------------------------------------------------------------------

    if best_h is not None and time_left() > 75.0:
        n = int(best_h.size)
        if n > 131072:
            final_len = 98304
        elif n < 65536:
            final_len = 65536
        else:
            final_len = n

        hfin = _resample_nonneg(best_h, final_len)
        update(hfin, "final-length")

        if time_left() > 38.0:
            hf1, vf1 = _target_polish(hfin, min(30.0, time_left() * 0.65), rng)
            update(hf1, "final-target")

        if time_left() > 30.0:
            lr = 0.00008 if final_len >= 131072 else (0.00014 if final_len >= 65536 else 0.00025)
            max_steps = int(min(32000, max(1800, (time_left() - 6.0) * 72)))
            hf2, vf2 = _adam_polish(hf1, max_steps, lr, 0.00028, rng,
                                    time_limit=max(8.0, time_left() - 5.0))
            update(hf2, "final-adam")

    # -------------------------------------------------------------------------
    # Output and optional official validation.
    # -------------------------------------------------------------------------

    if best_h is None:
        best_h = _abel_base(32768)

    candidate = _final_output(best_h, max_len=196608)
    fallback = candidate

    try:
        official = float(evaluate_sequence(candidate))
        print(f"Official validation: {official:.10f}, len={len(candidate)}, "
              f"elapsed={time.time()-t_start:.1f}s", flush=True)
        if official > best_val:
            best_val = float(official)
    except Exception as exc:
        print(f"Official validation failed: {exc}", flush=True)
        try:
            fb = _final_output(_resample_nonneg(best_h, 65536), max_len=65536)
            official2 = float(evaluate_sequence(fb))
            print(f"Fallback official validation: {official2:.10f}, len={len(fb)}, "
                  f"elapsed={time.time()-t_start:.1f}s", flush=True)
            if official2 > best_val:
                candidate = fb
                best_val = float(official2)
        except Exception:
            candidate = fallback

    out = []
    for x in candidate:
        try:
            y = float(x)
        except Exception:
            y = 0.0
        if not np.isfinite(y):
            y = 0.0
        out.append(max(0.0, y))

    return out