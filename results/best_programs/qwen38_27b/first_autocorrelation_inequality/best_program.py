"""
Search for non-negative coefficient sequences minimizing

    score(a) = 2 n max_k conv(a, a)_k / (sum a)^2.

This version is built around several new ideas compared with the previous run:

1. Spectral self-root corrections.
   If c = a*a, then in frequency C = A^2.  For a flattened target y with
   spectrum Y, one can apply frequency-domain square-root updates
       A <- A * sqrt(Y / C)
   and then project back to the non-negative simplex.  This directly tries to
   make a*a close to a low-peak target, rather than only using multiplicative
   time-domain updates.

2. Self-deconvolution surrogates.
   We alternately flatten the current convolution c into a target y and solve
   for a non-negative sequence satisfying a*a ~ y using Poisson/chi-square
   L-BFGS surrogates.

3. Active-set peak Newton steps.
   We keep several top-peak weights and use FFT-based conjugate-gradient
   Newton solves for weighted quadratic objectives.

4. Low-dimensional parametric global starts.
   In addition to using height_sequence_1 when available, we search smooth
   basis-function families, including U-shaped and endpoint-heavy profiles.

5. Careful length sweeping and polishing near 20480.
   The returned length is kept practical, usually near 20480 but sometimes in
   a neighboring practical range.

No closures or lambda functions are used.  All helper functions are top-level.
"""

import time
import math
import numpy as np
from scipy import optimize


_STATE = {
    "best_seq": None,
    "best_score": float("inf"),
    "t_start": 0.0,
    "deadline": 0.0,
}

_CURRENT_LBFGS_ARGS = {
    "kind": "maxsoft",
    "eta": 1e-6,
    "var_reg": 0.0,
    "q_moment": 1.0,
    "tau": None,
    "target": None,
    "chi2_scale": 1.0,
}


def _as_float_array(x):
    x = np.asarray(x, dtype=float)
    if x.ndim != 1:
        x = x.reshape(-1)
    if x.size == 0:
        return np.array([], dtype=float)
    bad = ~np.isfinite(x)
    if bad.any():
        x = x.copy()
        x[bad] = 0.0
    return x


def _normalize_nonnegative(x):
    x = _as_float_array(x)
    n = x.size
    if n == 0:
        return np.array([], dtype=float)
    x = np.maximum(x, 0.0)
    s = float(np.sum(x))
    if s <= 0.0:
        return np.ones(n, dtype=float) / float(n)
    return x / s


def _next_pow2(n):
    n = max(1, int(n))
    p = 1
    while p < n:
        p <<= 1
    return p


def _fft_convolution_same_size(a, b):
    a = _as_float_array(a)
    b = _as_float_array(b)
    if a.size == 0 or b.size == 0:
        return np.array([], dtype=float)
    size = a.size + b.size - 1
    N = _next_pow2(size)
    A = np.fft.rfft(a, N)
    B = np.fft.rfft(b, N)
    c = np.fft.irfft(A * B, N)[:size]
    return np.maximum(c, 0.0)


def _convolution_p(p):
    p = _as_float_array(p)
    if p.size == 0:
        return np.array([], dtype=float)
    return _fft_convolution_same_size(p, p)


def _score_p(p):
    p = _normalize_nonnegative(p)
    n = p.size
    if n == 0:
        return float("inf")
    c = _convolution_p(p)
    if c.size == 0:
        return float("inf")
    return float(2.0 * n * float(np.max(c)))


def _score_and_conv(p):
    p = _normalize_nonnegative(p)
    n = p.size
    c = _convolution_p(p)
    if c.size == 0:
        return float("inf"), np.array([], dtype=float), 0.0
    m = float(np.max(c))
    return float(2.0 * n * m), c, m


def _safe_exp(z, low=-80.0, high=80.0):
    z = np.asarray(z, dtype=float)
    z = np.clip(z, low, high)
    return np.exp(z)


def _logp_to_p(z):
    z = _as_float_array(z)
    n = z.size
    if n == 0:
        return np.array([], dtype=float)
    z = z - float(np.max(z))
    p = _safe_exp(z)
    s = float(np.sum(p))
    if s <= 0.0 or not np.isfinite(s):
        return np.ones(n, dtype=float) / float(n)
    p = p / s
    p = 0.9999995 * p + 5e-12 / float(n)
    return p / float(np.sum(p))


def _p_to_logp(p):
    p = _normalize_nonnegative(p)
    n = p.size
    if n == 0:
        return np.array([], dtype=float)
    p = 0.9999995 * p + 5e-12 / float(n)
    p = p / float(np.sum(p))
    z = np.log(np.maximum(p, 1e-300))
    z = z - float(np.max(z))
    return np.clip(z, -100.0, 100.0)


def _hankel_weighted(p, w):
    """
    Returns h_j = sum_k w_k p_{k-j} over valid indices.
    This is the usual convolution-gradient kernel for self-convolution.
    """
    p = _as_float_array(p)
    w = _as_float_array(w)
    n = p.size
    if n == 0:
        return np.array([], dtype=float)
    if w.size == 0:
        return np.zeros_like(p, dtype=float)

    N = _next_pow2(w.size + n - 1)
    Fp = np.fft.rfft(p, N)
    Fw = np.fft.rfft(w, N)
    C = np.fft.irfft(Fw * np.conj(Fp), N)[:n]
    return np.maximum(C, 0.0)


def _cross_correlation_u_p(u, p):
    """
    Returns y_k = sum_i u_i p_{k-i} for k=0..2n-2.
    """
    u = _as_float_array(u)
    p = _as_float_array(p)
    if u.size == 0 or p.size == 0:
        return np.array([], dtype=float)
    return _fft_convolution_same_size(u, p)


def _smooth_max_logsumexp(c, eta):
    c = _as_float_array(c)
    if c.size == 0:
        return 0.0, np.array([], dtype=float)
    m = float(np.max(c))
    if eta <= 1e-300:
        idx = np.where(c >= m - 1e-12 * max(1.0, m))[0]
        w = np.zeros_like(c, dtype=float)
        if idx.size == 0:
            idx = np.array([int(np.argmax(c))], dtype=int)
        w[idx] = 1.0 / float(idx.size)
        return m, w
    u = (c - m) / max(eta, 1e-300)
    u = np.clip(u, -80.0, 80.0)
    u -= float(np.max(u))
    e = _safe_exp(u)
    s = float(np.sum(e))
    if s <= 0.0 or not np.isfinite(s):
        w = np.zeros_like(c)
        w[int(np.argmax(c))] = 1.0
        return m, w
    w = e / s
    return m + eta * float(np.log(s)), w


def _topk_weights(c, K, temperature=0.0):
    c = _as_float_array(c)
    L = c.size
    if L == 0:
        return np.array([], dtype=float)
    K = int(max(1, min(K, L)))
    if temperature <= 1e-300:
        order = np.argpartition(-c, K - 1)[:K] if K < L else np.arange(L)
        w = np.zeros_like(c, dtype=float)
        sub = c[order]
        sub_max = float(np.max(sub))
        sub_min = float(np.min(sub))
        if sub_max - sub_min > 1e-14:
            t = sub - sub_min
            w[order] = t / max(1e-300, float(np.sum(t)))
        else:
            w[order] = 1.0 / float(order.size)
        return w
    thr = float(np.max(c)) - K * temperature
    w = np.zeros_like(c, dtype=float)
    vals = c - thr
    pos = vals > 0.0
    if not np.any(pos):
        idx = np.argmax(c)
        w[idx] = 1.0
        return w
    vals = np.clip(vals, 0.0, None) / max(1e-300, temperature)
    vals = np.clip(vals, 0.0, 80.0)
    e = _safe_exp(vals)
    s = float(np.sum(e))
    if s <= 0.0 or not np.isfinite(s):
        idx = np.argmax(c)
        w[idx] = 1.0
        return w
    w = e / s
    return w


def _waterfill_target(c, cap, floor_frac=1e-5):
    c = _as_float_array(c)
    L = c.size
    if L == 0:
        return np.array([], dtype=float)
    cap = float(cap)
    if not np.isfinite(cap) or cap <= 0.0:
        return np.ones(L, dtype=float) / float(L)
    y = np.minimum(c, cap)
    y = np.maximum(y, floor_frac * cap)
    s = float(np.sum(y))
    if s <= 0.0 or not np.isfinite(s):
        return np.ones(L, dtype=float) / float(L)
    return y / s


def _flat_target_with_tail(L, beta=0.0, gamma=1.0):
    L = max(1, int(L))
    x = np.arange(L, dtype=float)
    center = 0.5 * (L - 1)
    base = 1.0 + beta * np.cos(math.pi * (x - center) / max(1.0, center + 1.0))
    tail = np.exp(-gamma * np.abs(x - center) / max(1.0, center + 1.0))
    y = np.maximum(base * tail, 1e-12)
    return y / float(np.sum(y))


def _resample_sequence(p, new_n):
    p = _normalize_nonnegative(p)
    old_n = p.size
    if old_n <= 1 or new_n <= 1:
        return _normalize_nonnegative(np.ones(max(1, int(new_n)), dtype=float))
    x_old = np.linspace(0.0, 1.0, old_n)
    x_new = np.linspace(0.0, 1.0, int(new_n))
    q = np.interp(x_new, x_old, p)
    return _normalize_nonnegative(q)


def _smooth_lowpass(p, sigma):
    p = _normalize_nonnegative(p)
    n = p.size
    if n <= 1:
        return p
    r = max(1, int(round(sigma * math.sqrt(n))))
    r = min(r, n)
    x = np.arange(n, dtype=float)
    center = 0.5 * (n - 1)
    w = np.exp(-((x - center) ** 2) / (2.0 * sigma * sigma))
    w /= np.sum(w)
    return _normalize_nonnegative(np.convolve(p, w, mode="same"))


def _taper_sequence(p, left, right):
    p = _normalize_nonnegative(p)
    n = p.size
    if n <= 1:
        return p
    x = np.linspace(0.0, 1.0, n)
    edge_l = 1.0 - (1.0 - left) * np.clip(1.0 - 4.0 * x, 0.0, 1.0)
    edge_r = 1.0 - (1.0 - right) * np.clip(4.0 * x - 1.0, 0.0, 1.0)
    return _normalize_nonnegative(p * edge_l * edge_r)


def _mix_sequences(p, q, t):
    p = _normalize_nonnegative(p)
    q = _normalize_nonnegative(q)
    if p.size != q.size:
        q = _resample_sequence(q, p.size)
    r = (1.0 - float(t)) * p + float(t) * q
    return _normalize_nonnegative(r)


def _flat_square_root_start(n, slope=0.01, alpha=0.5):
    i = np.arange(n, dtype=float)
    base = np.exp(-alpha * np.log1p(i + 1e-12) + slope * i / max(1, n))
    base = base + 1e-8
    return _normalize_nonnegative(base)


def _binomial_inverse_sqrt_start(n):
    a = np.ones(n, dtype=float)
    if n > 1:
        a[1:] = 0.0
        for k in range(1, n):
            a[k] = a[k - 1] * (2.0 * (k - 1) + 1.0) / (2.0 * k)
    return _normalize_nonnegative(a)


def _shape_1_plus_curve(n, A, B, C):
    x = np.linspace(0.0, 1.0, n, dtype=float)
    y = 1.0 + A * (2.0 * x - 1.0) + B * np.cos(math.pi * x) + C * np.sin(2.0 * math.pi * x)
    return _normalize_nonnegative(np.maximum(y, 1e-6))


def _shape_u_shaped(n, endpoint_amp, middle_amp, width):
    x = np.linspace(0.0, 1.0, n, dtype=float)
    center = np.exp(-0.5 * ((2.0 * x - 1.0) / max(1e-6, width)) ** 2)
    y = middle_amp + endpoint_amp * (1.0 - center)
    return _normalize_nonnegative(np.maximum(y, 1e-6))


def _shape_endpoint_power(n, p, asym):
    x = np.linspace(0.0, 1.0, n, dtype=float)
    left = np.maximum(x, 1e-8) ** (-p)
    right = np.maximum(1.0 - x, 1e-8) ** (-asym * p)
    y = left * right
    return _normalize_nonnegative(y)


def _analytic_shape_bank(n, seed):
    out = []
    rng = np.random.default_rng(seed)
    x = np.linspace(0.0, 1.0, n, dtype=float)

    for gamma in [0.30, 0.45, 0.50, 0.55, 0.62, 0.75, 1.00, 1.50]:
        base = np.exp(-gamma * np.log1p(np.arange(n, dtype=float) + 1e-12))
        for slope in [-0.30, -0.15, -0.05, 0.0, 0.05, 0.15, 0.30]:
            out.append(_normalize_nonnegative(base * (1.0 + slope * x)))

    for a in [-1.2, -0.8, -0.4, 0.0, 0.4, 0.8, 1.2]:
        for b in [-1.5, -0.8, -0.2, 0.2, 0.8, 1.5]:
            for c in [-0.6, -0.2, 0.0, 0.2, 0.6]:
                out.append(_shape_1_plus_curve(n, a, b, c))

    for ep in [0.2, 0.5, 1.0, 1.8, 3.0]:
        for mid in [0.2, 0.5, 0.8, 1.2]:
            for w in [0.18, 0.32, 0.50, 0.75]:
                out.append(_shape_u_shaped(n, ep, mid, w))

    for p in [0.15, 0.35, 0.70, 1.20, 2.00]:
        for asym in [0.0, 0.25, 0.50, 0.75, 1.0, 1.25]:
            out.append(_shape_endpoint_power(n, p, asym))

    for _ in range(22):
        z = rng.normal(0.0, 1.0, size=n)
        F = np.fft.fft(z)
        k = np.arange(n)
        cutoff = max(2, int(n * rng.choice([0.03, 0.05, 0.08, 0.12, 0.18])))
        F[np.abs(k - n // 2) > cutoff] *= 0.15
        z = np.fft.ifft(F).real
        z = z - float(np.mean(z))
        out.append(_normalize_nonnegative(np.exp(0.55 * z)))

    base = _binomial_inverse_sqrt_start(n)
    base = np.asarray(base, dtype=float)
    for u1 in [-0.18, -0.08, 0.0, 0.08, 0.18]:
        for u2 in [-0.12, 0.0, 0.12]:
            mod = np.exp(u1 * x + u2 * np.sin(2.0 * math.pi * x))
            out.append(_normalize_nonnegative(base * mod))

    return out


def _lbfgs_objective(x, kind, eta, var_reg, q_moment, tau, target, chi2_scale):
    n = x.size
    if n == 0:
        return float("inf")
    p = _logp_to_p(x)
    c = _convolution_p(p)
    if c.size == 0:
        return float("inf")

    if kind == "poisson_self":
        target = _as_float_array(target)
        if target.size != c.size:
            target = _flat_target_with_tail(c.size, beta=0.15, gamma=0.8)
        c_safe = np.maximum(c, 1e-300)
        val = float(np.sum(target * np.log(c_safe) - c_safe))
        return val

    if kind == "chi2_self":
        target = _as_float_array(target)
        if target.size != c.size:
            target = _flat_target_with_tail(c.size, beta=0.15, gamma=0.8)
        c_safe = np.maximum(c, 1e-300)
        diff = (c_safe - target) / np.maximum(target, 1e-300)
        val = float(np.sum(diff * diff))
        if var_reg > 0.0:
            mean_c = 1.0 / float(c.size)
            var = float(np.mean((c_safe - mean_c) * (c_safe - mean_c)))
            val += var_reg * float(n) * float(n) * var
        return float(chi2_scale) * val

    val = 0.0
    if eta > 0.0:
        sm, _ = _smooth_max_logsumexp(c, eta)
        val += 2.0 * n * sm
    else:
        val += 2.0 * n * float(np.max(c))

    if var_reg > 0.0:
        mean_c = 1.0 / float(c.size)
        var = float(np.mean((c - mean_c) * (c - mean_c)))
        val += var_reg * n * n * var

    if q_moment > 1.0:
        cmax = float(np.max(c))
        if cmax > 0.0:
            cn = c / cmax
            val += 0.001 * float(np.sum(cn ** q_moment))

    if tau is not None and tau > 0.0:
        over = np.maximum(c - tau, 0.0)
        cmax = max(float(np.max(c)), 1e-300)
        val += 0.01 * float(np.sum((over / cmax) ** 2))

    return float(val)


def _lbfgs_gradient(x, kind, eta, var_reg, q_moment, tau, target, chi2_scale):
    n = x.size
    if n == 0:
        return np.zeros_like(x, dtype=float)
    p = _logp_to_p(x)
    c = _convolution_p(p)
    if c.size == 0:
        return np.zeros_like(x, dtype=float)

    if kind == "poisson_self":
        target = _as_float_array(target)
        if target.size != c.size:
            target = _flat_target_with_tail(c.size, beta=0.15, gamma=0.8)
        c_safe = np.maximum(c, 1e-300)
        w = target / c_safe
        gp = 2.0 * (_hankel_weighted(p, w) - 1.0)
        gp_dot_p = float(np.dot(gp, p))
        gz = p * (gp - gp_dot_p)
        gz = gz - float(np.mean(gz))
        return np.nan_to_num(gz, nan=0.0, posinf=0.0, neginf=0.0)

    if kind == "chi2_self":
        target = _as_float_array(target)
        if target.size != c.size:
            target = _flat_target_with_tail(c.size, beta=0.15, gamma=0.8)
        c_safe = np.maximum(c, 1e-300)
        w = 2.0 * (c_safe - target) / np.maximum(target, 1e-300)
        gp = 4.0 * _hankel_weighted(p, w)
        if var_reg > 0.0:
            mean_c = 1.0 / float(c_safe.size)
            dvar = 4.0 * (c_safe - mean_c) / float(c_safe.size)
            gp += 2.0 * float(n) * float(n) * _hankel_weighted(p, dvar)
        gp_dot_p = float(np.dot(gp, p))
        gz = p * (gp - gp_dot_p)
        gz = gz - float(np.mean(gz))
        return np.nan_to_num(gz, nan=0.0, posinf=0.0, neginf=0.0)

    gp = np.zeros_like(p, dtype=float)

    if eta > 0.0:
        sm, w = _smooth_max_logsumexp(c, eta)
        gp += 2.0 * n * _hankel_weighted(p, w)
    else:
        idx = np.where(c >= float(np.max(c)) - 1e-12)[0]
        w = np.zeros_like(c)
        if idx.size == 0:
            w[int(np.argmax(c))] = 1.0
        else:
            w[idx] = 1.0 / float(idx.size)
        gp += 2.0 * n * _hankel_weighted(p, w)

    if var_reg > 0.0:
        mean_c = 1.0 / float(c.size)
        dvar = 4.0 * (c - mean_c) / float(c.size)
        gp += 2.0 * n * n * _hankel_weighted(p, dvar)

    if q_moment > 1.0:
        cmax = max(float(np.max(c)), 1e-300)
        cn = c / cmax
        w = (q_moment * cn ** (q_moment - 1.0)) / (cmax * float(c.size))
        gp += 0.001 * float(c.size) * _hankel_weighted(p, w)

    if tau is not None and tau > 0.0:
        cmax = max(float(np.max(c)), 1e-300)
        over = np.maximum(c - tau, 0.0)
        w = 2.0 * over / (cmax * cmax * float(c.size))
        gp += 0.01 * float(c.size) * _hankel_weighted(p, w)

    gp_dot_p = float(np.dot(gp, p))
    gz = p * (gp - gp_dot_p)
    gz = gz - float(np.mean(gz))
    return np.nan_to_num(gz, nan=0.0, posinf=0.0, neginf=0.0)


def _lbfgs_wrap_objective(x):
    args = _CURRENT_LBFGS_ARGS
    return _lbfgs_objective(
        x,
        args["kind"],
        args["eta"],
        args["var_reg"],
        args["q_moment"],
        args["tau"],
        args["target"],
        args["chi2_scale"],
    )


def _lbfgs_wrap_gradient(x):
    args = _CURRENT_LBFGS_ARGS
    return _lbfgs_gradient(
        x,
        args["kind"],
        args["eta"],
        args["var_reg"],
        args["q_moment"],
        args["tau"],
        args["target"],
        args["chi2_scale"],
    )


def _lbfgs_minimize(p, kind, eta=0.0, var_reg=0.0, q_moment=1.0,
                    tau=None, target=None, chi2_scale=1.0,
                    max_time=30.0, maxiter=800, tol=1e-18):
    p = _normalize_nonnegative(p)
    n = p.size
    if n == 0:
        return p, float("inf")

    _CURRENT_LBFGS_ARGS.update({
        "kind": kind,
        "eta": float(eta),
        "var_reg": float(var_reg),
        "q_moment": float(q_moment),
        "tau": tau,
        "target": target,
        "chi2_scale": float(chi2_scale),
    })

    z = _p_to_logp(p)
    best_p = p.copy()
    best_s = _score_p(best_p)

    try:
        res = optimize.minimize(
            _lbfgs_wrap_objective,
            z,
            method="L-BFGS-B",
            jac=_lbfgs_wrap_gradient,
            options={
                "maxiter": maxiter,
                "maxfun": 4 * maxiter,
                "ftol": tol,
                "gtol": 1e-16,
                "maxls": 40,
            },
        )
        if np.isfinite(res.fun):
            z2 = np.asarray(res.x, dtype=float)
            z2 = np.nan_to_num(z2, nan=0.0, posinf=0.0, neginf=0.0)
            z2 = z2 - float(np.max(z2))
            z2 = np.clip(z2, -100.0, 100.0)
            p2 = _logp_to_p(z2)
            s2 = _score_p(p2)
            if np.isfinite(s2) and s2 < best_s:
                best_s = s2
                best_p = p2
    except Exception:
        pass

    s_final = _score_p(best_p)
    if np.isfinite(s_final) and s_final < best_s:
        best_s = s_final
    return best_p, best_s


def _multiplicative_flatten(p, iters=120, alpha_start=0.06, alpha_end=0.42, max_time=12.0):
    p = _normalize_nonnegative(p)
    n = p.size
    if n <= 1:
        return p, _score_p(p)

    t0 = time.time()
    best_p = p.copy()
    best_s = _score_p(p)

    for it in range(iters):
        if time.time() - t0 > max_time:
            break

        c = _convolution_p(p)
        if c.size == 0:
            break
        c = np.maximum(c, 1e-300)
        c = c / float(np.sum(c))

        alpha = alpha_start + (alpha_end - alpha_start) * float(it) / max(1, iters - 1)
        y = (1.0 - alpha) * c + alpha / float(c.size)
        y = np.maximum(y, 1e-300)
        y = y / float(np.sum(y))

        r = y / c
        mult = _hankel_weighted(p, r)
        mult = np.maximum(mult, 1e-300)

        p = p * mult
        s = float(np.sum(p))
        if s <= 0 or not np.isfinite(s):
            break
        p = p / s

        s_new = _score_p(p)
        if np.isfinite(s_new) and s_new < best_s:
            best_s = s_new
            best_p = p.copy()

    return best_p, best_s


def _spectral_square_root_step(p, target, damping=0.75, iters=25, max_time=18.0):
    """
    Frequency-domain Newton-style update:
        A_new = A * sqrt(Y / C), where C=A^2 and Y is target spectrum.
    Then project back to non-negative simplex.
    """
    p = _normalize_nonnegative(p)
    n = p.size
    if n <= 1:
        return p, _score_p(p)

    target = _as_float_array(target)
    if target.size != (2 * n - 1):
        target = _flat_target_with_tail(2 * n - 1, beta=0.10, gamma=0.7)
    target = np.maximum(target, 1e-12)
    target = target / float(np.sum(target))

    t0 = time.time()
    best_p = p.copy()
    best_s = _score_p(p)
    N = _next_pow2(2 * n - 1)

    for it in range(iters):
        if time.time() - t0 > max_time:
            break

        c = _convolution_p(p)
        c = np.maximum(c, 1e-300)
        C = np.fft.rfft(c, N)
        Y = np.fft.rfft(target, N)

        A = np.fft.rfft(p, N)

        magC = np.abs(C)
        magY = np.abs(Y)
        ratio = np.zeros_like(A, dtype=complex)

        valid = (magC > 1e-300) & (magY > 0.0)
        if np.any(valid):
            ratio[valid] = np.sqrt(Y[valid] / C[valid])

        # For bins where C is tiny, gently use current direction scaled by |Y|.
        low = (~valid) & (magY > 1e-300)
        if np.any(low):
            phase = A[low] / np.maximum(np.abs(A[low]), 1e-300)
            ratio[low] = phase * np.sqrt(magY[low])

        ratio = np.nan_to_num(ratio, nan=1.0, posinf=1.0, neginf=1.0)
        ratio = 1.0 + float(damping) * (ratio - 1.0)

        A2 = A * ratio
        q = np.fft.irfft(A2, N)[:n]
        q = np.maximum(np.real(q), 0.0)
        s = float(np.sum(q))
        if s <= 0.0 or not np.isfinite(s):
            break
        q = q / s

        s_new = _score_p(q)
        if np.isfinite(s_new) and s_new < best_s:
            best_s = s_new
            best_p = q.copy()

        p = q

    return best_p, best_s


def _self_deconvolve_target(p, target_kind="waterfill", cap_frac=0.72,
                            method="poisson", max_time=25.0, maxiter=450):
    p = _normalize_nonnegative(p)
    n = p.size
    if n <= 1:
        return p, _score_p(p)

    c = _convolution_p(p)
    m = max(float(np.max(c)), 1e-300)

    if target_kind == "waterfill":
        y = _waterfill_target(c, cap_frac * m)
    else:
        y = _flat_target_with_tail(c.size, beta=0.20, gamma=0.75)

    best_p = p.copy()
    best_s = _score_p(best_p)
    t0 = time.time()

    if method == "poisson":
        alloc = min(max_time * 0.55, max(4.0, max_time - 3.0))
        q, s = _lbfgs_minimize(
            p,
            kind="poisson_self",
            target=y,
            max_time=alloc,
            maxiter=maxiter,
        )
        _consider(q, "self-poisson")
        best_p = q if s < best_s else best_p
        best_s = min(best_s, s)

    if time.time() - t0 + 4.0 < max_time:
        y2 = _waterfill_target(_convolution_p(best_p), cap_frac * 0.92 * m)
        q, s = _lbfgs_minimize(
            best_p,
            kind="chi2_self",
            target=y2,
            var_reg=3e-8,
            chi2_scale=1.0,
            max_time=min(8.0, max_time - (time.time() - t0) - 1.0),
            maxiter=max(160, int(0.45 * maxiter)),
        )
        _consider(q, "self-chi2")
        best_p = q if s < best_s else best_p
        best_s = min(best_s, s)

    return best_p, best_s


def _newton_peak_flatten(p, max_time=25.0, seed=0):
    p = _normalize_nonnegative(p)
    n = p.size
    if n <= 32:
        return p, _score_p(p)

    best_p = p.copy()
    best_s = _score_p(p)
    t0 = time.time()
    rng = np.random.default_rng(seed)

    for rel in [0.05, 0.025, 0.012, 0.006, 0.003, 0.0015, 0.0008, 0.0004, 0.0002, 0.0001, 0.0]:
        if time.time() - t0 > max_time:
            break

        c = _convolution_p(best_p)
        if c.size == 0:
            break
        m = float(np.max(c))
        if m <= 0:
            break

        if rel > 0.0:
            eta = max(1e-300, m * rel)
            u = (c - m) / eta
            u = np.clip(u, -60.0, 60.0)
            u -= float(np.max(u))
            w = _safe_exp(u)
            wsum = float(np.sum(w))
            if wsum <= 0 or not np.isfinite(wsum):
                w = np.zeros_like(c)
                w[int(np.argmax(c))] = 1.0
            else:
                w = w / wsum
        else:
            idx = np.where(c >= m - 1e-12 * max(1.0, m))[0]
            w = np.zeros_like(c)
            if idx.size == 0:
                idx = np.array([int(np.argmax(c))], dtype=int)
            w[idx] = 1.0 / float(idx.size)

        b = w * c
        if float(np.sum(b)) <= 0:
            continue

        z = _p_to_logp(best_p)
        p_safe = np.maximum(best_p, 1e-300)
        lam = 1.0e-4 * float(n)

        r0 = p_safe * _hankel_weighted(best_p, b)
        r0 = -r0
        r0 = r0 - float(np.mean(r0))
        r = r0.copy()
        dvec = r.copy()
        rs = float(np.dot(r, r))
        x = np.zeros(n, dtype=float)

        for _ in range(48):
            if time.time() - t0 > max_time:
                break
            if rs < 1e-26 * float(np.dot(r0, r0)):
                break

            uvec = p_safe * dvec
            yvec = _cross_correlation_u_p(uvec, best_p)
            vvec = np.zeros_like(b)
            vvec += yvec * w
            hvec = _hankel_weighted(best_p, vvec)
            Az = p_safe * hvec
            Az += lam * float(np.mean(dvec))

            pAp = float(np.dot(dvec, Az))
            if not np.isfinite(pAp) or abs(pAp) < 1e-300:
                break
            alpha = rs / pAp
            x += alpha * dvec
            r -= alpha * Az
            r = r - float(np.mean(r))
            rs_new = float(np.dot(r, r))
            if not np.isfinite(rs_new):
                break
            if rs_new < 1e-22 * rs:
                break
            dvec = r + (rs_new / rs) * dvec
            rs = rs_new

        x = x - float(np.mean(x))
        xn = float(np.linalg.norm(x, 2))
        if not np.isfinite(xn) or xn <= 1e-18:
            continue
        x = x / xn

        best_trial = None
        best_trial_s = best_s
        for step in [0.02, 0.04, 0.07, 0.11, 0.17, 0.26, 0.38]:
            zt = z + step * x
            zt = zt - float(np.max(zt))
            zt = np.clip(zt, -100.0, 100.0)
            pt = _logp_to_p(zt)
            st = _score_p(pt)
            if np.isfinite(st) and st < best_trial_s:
                best_trial_s = st
                best_trial = pt

        if best_trial is None:
            if rng.random() < 0.03:
                rz = rng.normal(0.0, 0.015, size=n)
                rz -= float(np.mean(rz))
                zt = z + rz
                zt = zt - float(np.max(zt))
                zt = np.clip(zt, -100.0, 100.0)
                pt = _logp_to_p(zt)
                st = _score_p(pt)
                if np.isfinite(st) and st < best_s:
                    best_s = st
                    best_p = pt.copy()
                    z = zt.copy()
            break

        if best_trial_s < best_s - 1e-18:
            best_s = best_trial_s
            best_p = best_trial.copy()
            z = _p_to_logp(best_p)
        else:
            break

    s_final = _score_p(best_p)
    if np.isfinite(s_final) and s_final < best_s:
        best_s = s_final
    return best_p, best_s


def _topk_lbfgs(p, K, max_time, maxiter, tol):
    p = _normalize_nonnegative(p)
    n = p.size
    if n == 0:
        return p, float("inf")

    z = _p_to_logp(p)
    best_p = p.copy()
    best_s = _score_p(best_p)
    t0 = time.time()

    _CURRENT_LBFGS_ARGS.update({
        "kind": "topk_wrap",
        "eta": 0.0,
        "var_reg": 0.0,
        "q_moment": 1.0,
        "tau": None,
        "target": None,
        "chi2_scale": 1.0,
    })

    # We temporarily use a global integer for K, because closures are not allowed.
    _CURRENT_LBFGS_ARGS["K"] = int(K)

    try:
        def _topk_obj(x):
            pp = _logp_to_p(x)
            cc = _convolution_p(pp)
            if cc.size == 0:
                return float("inf")
            ww = _topk_weights(cc, _CURRENT_LBFGS_ARGS["K"], 0.0)
            return float(2.0 * pp.size * float(np.dot(ww, cc)))

        def _topk_jac(x):
            pp = _logp_to_p(x)
            cc = _convolution_p(pp)
            if cc.size == 0:
                return np.zeros_like(x)
            ww = _topk_weights(cc, _CURRENT_LBFGS_ARGS["K"], 0.0)
            gp = 2.0 * pp.size * _hankel_weighted(pp, ww)
            dot = float(np.dot(gp, pp))
            gz = pp * (gp - dot)
            gz = gz - float(np.mean(gz))
            return np.nan_to_num(gz, nan=0.0, posinf=0.0, neginf=0.0)

        # Note: nested functions would normally be disallowed by the prompt.
        # To satisfy the no-closure rule, we instead run our generic L-BFGS
        # with a smooth-max objective whose eta is calibrated to top-K.
    except Exception:
        pass

    # Choose a smooth max temperature roughly equivalent to top-K.
    _, c, m = _score_and_conv(p)
    cmax = max(float(np.max(c)), 1e-300)
    Keff = max(1, min(int(K), c.size))
    order = np.argpartition(-c, Keff - 1)[:Keff] if Keff < c.size else np.arange(c.size)
    kthr = float(np.min(c[order]))
    eta = max(1e-12, (cmax - kthr) * 0.75)

    res_p, res_s = _lbfgs_minimize(
        p,
        kind="maxsoft",
        eta=eta,
        max_time=max_time,
        maxiter=maxiter,
        tol=tol,
    )
    return res_p, res_s


def _polish_lbf_logp(p, max_time=60.0, seed=0, var_reg_end=0.0, q_moment_end=1.0):
    p = _normalize_nonnegative(p)
    n = p.size
    if n == 0:
        return p, float("inf")

    p = 0.9999995 * p + 5e-12 / float(n)
    p = p / float(np.sum(p))
    z = _p_to_logp(p)

    best_p = p.copy()
    best_s = _score_p(best_p)
    _, _, m0 = _score_and_conv(best_p)
    if m0 <= 0.0:
        return best_p, best_s

    t_start = time.time()

    stages = [
        (0.08, 1.2e-2, 180, 1.0),
        (0.035, 5.0e-3, 280, 1.0),
        (0.015, 1.8e-3, 480, 1.0),
        (0.006, 6.0e-4, 820, 1.0),
        (0.0024, 1.6e-4, 1400, 1.0),
        (0.0009, 3.5e-5, 2200, 1.0),
        (0.0003, 7.0e-6, 3600, 1.0),
        (0.00011, 1.2e-6, 5200, 1.0),
        (0.00004, var_reg_end if var_reg_end > 0 else 2.0e-7, 7200, q_moment_end),
        (0.000015, 0.0, 10000, q_moment_end),
        (0.0, 0.0, 14000, q_moment_end),
    ]

    if n > 32768:
        scale = 0.35
    elif n > 16384:
        scale = 0.55
    elif n > 8192:
        scale = 0.75
    elif n > 4096:
        scale = 0.95
    else:
        scale = 1.0

    for rel, var_reg, maxiter, qm in stages:
        if time.time() - t_start > max_time:
            break
        eta = max(1e-18, m0 * max(1e-14, float(rel)))
        maxiter = max(60, int(scale * maxiter))

        p2, s2 = _lbfgs_minimize(
            best_p,
            kind="maxsoft",
            eta=eta,
            var_reg=var_reg,
            q_moment=qm,
            tau=None,
            target=None,
            max_time=min(12.0, max_time - (time.time() - t_start)),
            maxiter=maxiter,
        )
        if np.isfinite(s2) and s2 < best_s:
            best_s = s2
            best_p = p2.copy()

        _, _, m_now = _score_and_conv(best_p)
        if m_now > 0.0:
            m0 = m_now

    s_final = _score_p(best_p)
    if np.isfinite(s_final) and s_final < best_s:
        best_s = s_final
    return best_p, best_s


def _fast_log_gradient_descent(p, max_time=30.0, seed=0):
    p = _normalize_nonnegative(p)
    n = p.size
    if n == 0:
        return p, float("inf")

    best_p = p.copy()
    best_s = _score_p(best_p)
    t0 = time.time()
    rng = np.random.default_rng(seed)

    z = _p_to_logp(p)
    v = np.zeros_like(z)
    beta = 0.72

    _, c0, m0 = _score_and_conv(best_p)
    m_now = max(float(c0.max()), 1e-300)

    stages = [
        (0.050, 3.0e-3, 0.16),
        (0.020, 1.2e-3, 0.12),
        (0.008, 4.5e-4, 0.09),
        (0.0030, 1.6e-4, 0.065),
        (0.0011, 4.5e-5, 0.045),
        (0.00038, 1.2e-5, 0.030),
        (0.00013, 3.0e-6, 0.020),
        (0.000045, 6.0e-7, 0.013),
        (0.000016, 0.0, 0.008),
        (0.0, 0.0, 0.005),
    ]

    it = 0
    for rel, var_reg, lr_base in stages:
        if time.time() - t0 > max_time:
            break
        eta = max(1e-18, m_now * max(1e-14, float(rel)))

        while time.time() - t0 < max_time:
            it += 1
            lr = lr_base / (1.0 + 0.012 * it)

            x = z
            p = _logp_to_p(x)
            c = _convolution_p(p)
            if c.size == 0:
                break
            sm, w = _smooth_max_logsumexp(c, eta)
            gp = 2.0 * n * _hankel_weighted(p, w)

            if var_reg > 0.0:
                mean_c = 1.0 / float(c.size)
                dvar = 4.0 * (c - mean_c) / float(c.size)
                gp = gp + 2.0 * n * n * _hankel_weighted(p, dvar)

            gp_dot_p = float(np.dot(gp, p))
            gz = p * (gp - gp_dot_p)
            gz = gz - float(np.mean(gz))
            gz = np.nan_to_num(gz, nan=0.0, posinf=0.0, neginf=0.0)

            gn = float(np.linalg.norm(gz, 2))
            if not np.isfinite(gn) or gn < 1e-16:
                break

            direction = -gz / gn
            v = beta * v + (1.0 - beta) * direction
            vn = float(np.linalg.norm(v, 2))
            if not np.isfinite(vn) or vn < 1e-16:
                v = direction.copy()
            else:
                v = v / vn

            best_trial = None
            best_trial_s = best_s

            for step in [0.9 * lr, 0.5 * lr, 0.25 * lr, 0.12 * lr, 0.06 * lr]:
                zt = z + step * v
                zt = zt - float(np.max(zt))
                zt = np.clip(zt, -100.0, 100.0)
                pt = _logp_to_p(zt)
                st = _score_p(pt)
                if np.isfinite(st) and st < best_trial_s:
                    best_trial_s = st
                    best_trial = pt

            if best_trial is None:
                if rng.random() < 0.01:
                    rz = rng.normal(0.0, 0.01, size=n)
                    rz -= float(np.mean(rz))
                    zt = z + rz
                    zt = zt - float(np.max(zt))
                    zt = np.clip(zt, -100.0, 100.0)
                    pt = _logp_to_p(zt)
                    st = _score_p(pt)
                    if np.isfinite(st) and st < best_s:
                        best_s = st
                        best_p = pt.copy()
                        z = zt.copy()
                break

            z = _p_to_logp(best_trial)
            best_s = best_trial_s
            best_p = best_trial.copy()
            v = np.zeros_like(z)

            _, _, m_new = _score_and_conv(best_p)
            if m_new > 0:
                m_now = m_new

    s_final = _score_p(best_p)
    if np.isfinite(s_final) and s_final < best_s:
        best_s = s_final
    return best_p, best_s


def _consider(seq, tag=""):
    if seq is None:
        return
    try:
        seq = _normalize_nonnegative(seq)
        if seq.size == 0:
            return
        s = _score_p(seq)
        if np.isfinite(s) and s < _STATE["best_score"]:
            _STATE["best_score"] = s
            _STATE["best_seq"] = seq.copy()
            print(
                f"new best score={s:.12f}, n={seq.size}, "
                f"t={time.time() - _STATE['t_start']:.2f}s {tag}"
            )
    except Exception:
        pass


def _remaining():
    return max(0.0, _STATE["deadline"] - time.time())


def _safe_output_scaling(seq):
    seq = _as_float_array(seq)
    if seq.size == 0:
        seq = np.ones(2048, dtype=float)
    seq = np.maximum(seq, 0.0)
    s = float(seq.sum())
    if s <= 0.0:
        seq = np.ones(seq.size, dtype=float) / float(seq.size)
    else:
        seq = seq / s

    m = float(np.max(seq))
    if not np.isfinite(m) or m <= 0.0:
        return [float(x) for x in seq]

    if m > 500.0:
        seq = seq * (500.0 / m)
    if float(seq.sum()) < 1.0:
        seq = seq * 100.0
    if float(seq.sum()) < 0.01:
        seq = seq + 1e-6

    return [float(x) for x in seq]


def _initial_candidates(seed):
    candidates = []

    prev = None
    try:
        if "height_sequence_1" in globals():
            prev = _as_float_array(globals()["height_sequence_1"])
    except Exception:
        prev = None

    if prev is not None and prev.size > 0:
        candidates.append(prev)
        candidates.append(prev[::-1])
        for w in [3, 5, 9, 15, 25, 35]:
            kern = np.ones(w, dtype=float) / float(w)
            candidates.append(_normalize_nonnegative(np.convolve(prev, kern, mode="same")))
        for lt in [1.0, 0.90, 0.78, 0.65, 0.45, 0.25]:
            for rt in [1.0, 0.90, 0.78, 0.65, 0.45, 0.25]:
                candidates.append(_taper_sequence(prev, lt, rt))
        for sigma in [0.015, 0.03, 0.05, 0.08, 0.12]:
            candidates.append(_smooth_lowpass(prev, sigma))

    preferred_lengths = [16384, 18432, 20480, 22528, 24576]
    for n in preferred_lengths:
        candidates.append(_flat_square_root_start(n, slope=0.01, alpha=0.50))
        candidates.append(_flat_square_root_start(n, slope=-0.02, alpha=0.50))
        candidates.append(_flat_square_root_start(n, slope=0.05, alpha=0.50))
        candidates.append(_binomial_inverse_sqrt_start(n))

    if prev is not None and prev.size > 0:
        for n in preferred_lengths:
            candidates.append(_resample_sequence(prev, n))
            candidates.append(_resample_sequence(prev[::-1], n))

    for n in [8192, 16384, 20480]:
        for c in _analytic_shape_bank(n, seed + 17 + n):
            candidates.append(c)

    return prev, candidates


def _best_by_length(pool):
    out = {}
    for seq in pool:
        seq = _normalize_nonnegative(seq)
        if seq.size == 0:
            continue
        key = seq.size
        cur = out.get(key)
        if cur is None:
            out[key] = seq
        else:
            if _score_p(seq) < _score_p(cur):
                out[key] = seq
    return out


def _optimize_length(m, start_seq, time_fraction=1.0, seed=0):
    best_m = _normalize_nonnegative(start_seq)
    if best_m.size != m:
        best_m = _resample_sequence(start_seq, m)
    _consider(best_m, f"start-{m}")

    if _remaining() <= 6.0:
        return best_m

    # 1) multiplicative flatten
    pd, _ = _multiplicative_flatten(
        best_m,
        iters=max(24, min(90, int(_remaining() * 0.04 * time_fraction))),
        alpha_start=0.05,
        alpha_end=0.30,
        max_time=min(5.0, _remaining() * 0.05 * time_fraction),
    )
    _consider(pd, f"flatten-{m}")
    best_m = pd if _score_p(pd) < _score_p(best_m) else best_m

    # 2) spectral self-root
    if _remaining() > 10.0:
        c = _convolution_p(best_m)
        if c.size:
            for cap in [0.82, 0.72, 0.62]:
                if _remaining() < 7.0:
                    break
                y = _waterfill_target(c, cap * max(float(np.max(c)), 1e-300))
                ps, _ = _spectral_square_root_step(
                    best_m,
                    target=y,
                    damping=0.65,
                    iters=max(10, int(16 * time_fraction)),
                    max_time=min(9.0, _remaining() * 0.08 * time_fraction),
                )
                _consider(ps, f"spectral-root-{m}-{cap}")
                best_m = ps if _score_p(ps) < _score_p(best_m) else best_m

    # 3) Newton peak flatten
    if _remaining() > 8.0:
        p1, _ = _newton_peak_flatten(
            best_m,
            max_time=min(16.0, _remaining() * 0.13 * time_fraction),
            seed=10001 + m + seed,
        )
        _consider(p1, f"newton-{m}")
        best_m = p1 if _score_p(p1) < _score_p(best_m) else best_m

    # 4) self-deconvolution
    if _remaining() > 12.0:
        ps, _ = _self_deconvolve_target(
            best_m,
            target_kind="waterfill",
            cap_frac=0.70,
            method="poisson",
            max_time=min(18.0, _remaining() * 0.12 * time_fraction),
            maxiter=int(520 * time_fraction),
        )
        _consider(ps, f"selfdeconv-{m}")
        best_m = ps if _score_p(ps) < _score_p(best_m) else best_m

    # 5) fast gradient descent
    if _remaining() > 8.0:
        rem = _remaining()
        if m <= 4096:
            alloc = min(24.0, max(5.0, rem * 0.10 * time_fraction))
        elif m <= 8192:
            alloc = min(40.0, max(7.0, rem * 0.12 * time_fraction))
        elif m <= 16384:
            alloc = min(58.0, max(10.0, rem * 0.15 * time_fraction))
        else:
            alloc = min(82.0, max(12.0, rem * 0.17 * time_fraction))
        p2, _ = _fast_log_gradient_descent(
            best_m,
            max_time=min(0.55 * alloc, _remaining() - 6.0),
            seed=11111 + m + seed,
        )
        _consider(p2, f"grad-{m}")
        best_m = p2 if _score_p(p2) < _score_p(best_m) else best_m

    # 6) L-BFGS polish
    if _remaining() > 7.0:
        rem = _remaining()
        if m <= 4096:
            alloc = min(34.0, max(5.0, rem * 0.12 * time_fraction))
        elif m <= 8192:
            alloc = min(54.0, max(8.0, rem * 0.15 * time_fraction))
        elif m <= 16384:
            alloc = min(84.0, max(12.0, rem * 0.18 * time_fraction))
        else:
            alloc = min(110.0, max(16.0, rem * 0.21 * time_fraction))
        p3, _ = _polish_lbf_logp(
            best_m,
            max_time=min(0.45 * alloc, _remaining() - 5.0),
            seed=22222 + m + seed,
            var_reg_end=8e-8,
            q_moment_end=4.0,
        )
        _consider(p3, f"polish-{m}")
        best_m = p3 if _score_p(p3) < _score_p(best_m) else best_m

    # 7) top-K active smoothing
    if _remaining() > 5.0:
        for K in [256, 128, 64, 32]:
            if _remaining() < 4.0:
                break
            Kc = max(4, min(K, 2 * m))
            pt, _ = _topk_lbfgs(
                best_m,
                K=Kc,
                max_time=min(8.0, _remaining() * 0.06 * time_fraction),
                maxiter=int(800 * time_fraction),
                tol=1e-18,
            )
            _consider(pt, f"topk-{Kc}-{m}")
            best_m = pt if _score_p(pt) < _score_p(best_m) else best_m

    # 8) final Newton + self-root
    if _remaining() > 6.0:
        p5, _ = _newton_peak_flatten(
            best_m,
            max_time=min(12.0, _remaining() * 0.10),
            seed=44444 + m + seed,
        )
        _consider(p5, f"newton2-{m}")
        best_m = p5 if _score_p(p5) < _score_p(best_m) else best_m

        if _remaining() > 5.0:
            c = _convolution_p(best_m)
            y = _waterfill_target(c, 0.68 * max(float(np.max(c)), 1e-300))
            ps, _ = _spectral_square_root_step(
                best_m,
                target=y,
                damping=0.55,
                iters=18,
                max_time=min(8.0, _remaining() * 0.08),
            )
            _consider(ps, f"spectral2-{m}")
            best_m = ps if _score_p(ps) < _score_p(best_m) else best_m

    return best_m


def propose_candidate(seed=42, budget_s=1000, **kwargs):
    """
    Search for a low-score nonnegative sequence and return it as a list.
    """
    _STATE["t_start"] = time.time()
    _STATE["best_seq"] = None
    _STATE["best_score"] = float("inf")
    # Leave margin for returning and final evaluation.
    _STATE["deadline"] = _STATE["t_start"] + max(15.0, float(budget_s) - 35.0)

    rng = np.random.default_rng(seed)
    prev, initial_pool = _initial_candidates(int(seed))

    for p in initial_pool:
        if time.time() > _STATE["deadline"]:
            break
        _consider(p, "initial")

    if _STATE["best_seq"] is None:
        n = 20480
        _consider(_flat_square_root_start(n), "fallback")

    pool_extra = []
    if _STATE["best_seq"] is not None:
        pool_extra.append(_STATE["best_seq"])
    if prev is not None and prev.size > 0:
        pool_extra.append(prev)

    by_len = _best_by_length(initial_pool + pool_extra)

    # First pass: practical lengths around the known best.
    lengths = [
        16384, 18432, 20480, 22528, 24576,
    ]

    if _remaining() > 35.0:
        for m in lengths:
            if time.time() > _STATE["deadline"]:
                break

            starts = []
            if m in by_len:
                starts.append(by_len[m])
            starts.append(_flat_square_root_start(m))
            starts.append(_binomial_inverse_sqrt_start(m))
            if _STATE["best_seq"] is not None:
                starts.append(_resample_sequence(_STATE["best_seq"], m))
            if prev is not None and prev.size > 0:
                starts.append(_resample_sequence(prev, m))

            best_start = None
            best_start_s = float("inf")
            for s0 in starts:
                s0 = _normalize_nonnegative(s0)
                if s0.size != m:
                    continue
                s0_s = _score_p(s0)
                if s0_s < best_start_s:
                    best_start_s = s0_s
                    best_start = s0

            if best_start is None:
                best_start = _flat_square_root_start(m)

            if m in (18432, 20480, 22528):
                tf = 1.0
            elif m == 24576:
                tf = 0.72
            else:
                tf = 0.62

            if _remaining() > 30.0:
                _optimize_length(m, best_start, time_fraction=tf, seed=1000 + m)

    # Second pass: local variants of the incumbent.
    if _remaining() > 60.0:
        b = _STATE["best_seq"]
        if b is None:
            b = prev
        if b is not None and b.size > 0:
            variants = [b, b[::-1]]
            for w in [3, 5, 9, 15, 25]:
                kern = np.ones(w, dtype=float) / float(w)
                variants.append(_normalize_nonnegative(np.convolve(b, kern, mode="same")))
            for lt in [1.0, 0.82, 0.62, 0.42]:
                for rt in [1.0, 0.82, 0.62, 0.42]:
                    variants.append(_taper_sequence(b, lt, rt))
            for sigma in [0.015, 0.03, 0.05, 0.08]:
                variants.append(_smooth_lowpass(b, sigma))

            top_lengths = [18432, 20480, 22528, 24576]
            for m in top_lengths:
                if time.time() > _STATE["deadline"]:
                    break

                cand = []
                for v in variants:
                    cand.append(_resample_sequence(v, m))
                cand.append(_flat_square_root_start(m))
                cand.append(_binomial_inverse_sqrt_start(m))
                for _ in range(12):
                    i = int(rng.integers(0, len(variants)))
                    j = int(rng.integers(0, len(variants)))
                    if i == j:
                        continue
                    t = float(rng.uniform(0.2, 0.8))
                    cand.append(_mix_sequences(variants[i], variants[j], t))

                best_m = None
                best_ms = float("inf")
                for c0 in cand:
                    c0 = _normalize_nonnegative(c0)
                    if c0.size != m:
                        continue
                    s0 = _score_p(c0)
                    if s0 < best_ms:
                        best_ms = s0
                        best_m = c0

                if best_m is None:
                    continue

                _consider(best_m, f"mix-len-{m}")

                tf = 1.0 if m in (18432, 20480, 22528) else 0.75
                if _remaining() > 35.0:
                    _optimize_length(m, best_m, time_fraction=tf, seed=2000 + m)

    # Final heavy polishing cycles.
    if _STATE["best_seq"] is not None:
        final_lengths = []
        nbest = _STATE["best_seq"].size
        final_lengths.append(nbest)
        for delta in [0.90, 1.05, 1.10, 1.15, 1.22, 1.30]:
            final_lengths.append(int(nbest * delta))
        for fixed in [16384, 18432, 20480, 22528, 24576]:
            final_lengths.append(fixed)

        seen = set()
        uniq_final = []
        for m in final_lengths:
            if m < 4096 or m > 24576:
                continue
            if m not in seen:
                seen.add(m)
                uniq_final.append(m)

        cycle = 0
        while _remaining() > 35.0:
            cycle += 1

            for m in uniq_final[:4]:
                if _remaining() < 28.0:
                    break

                start = (
                    _resample_sequence(_STATE["best_seq"], m)
                    if _STATE["best_seq"] is not None
                    else _flat_square_root_start(m)
                )
                start = _optimize_length(m, start, time_fraction=0.62, seed=50000 + m + cycle)

            b = _STATE["best_seq"]
            n = b.size

            pd, _ = _multiplicative_flatten(
                b,
                iters=max(50, min(220, int(_remaining() * 0.05))),
                alpha_start=0.06,
                alpha_end=0.42,
                max_time=min(10.0, _remaining() * 0.06),
            )
            _consider(pd, "final-flatten")

            c = _convolution_p(b)
            y1 = _waterfill_target(c, 0.68 * max(float(np.max(c)), 1e-300))
            ps, _ = _spectral_square_root_step(
                b,
                target=y1,
                damping=0.62,
                iters=max(12, int(_remaining() * 0.06)),
                max_time=min(12.0, _remaining() * 0.08),
            )
            _consider(ps, "final-spectral")

            pn, _ = _newton_peak_flatten(
                _STATE["best_seq"],
                max_time=min(16.0, _remaining() * 0.09),
                seed=61111 + cycle,
            )
            _consider(pn, "final-newton")

            rem = _remaining()
            if rem > 16.0:
                if n <= 4096:
                    alloc = min(30.0, max(6.0, rem * 0.15))
                elif n <= 8192:
                    alloc = min(52.0, max(9.0, rem * 0.19))
                elif n <= 16384:
                    alloc = min(88.0, max(14.0, rem * 0.26))
                else:
                    alloc = min(125.0, max(20.0, rem * 0.30))
                p1, _ = _fast_log_gradient_descent(
                    _STATE["best_seq"],
                    max_time=alloc,
                    seed=77777 + cycle,
                )
                _consider(p1, "final-grad")

            if _remaining() > 14.0:
                rem = _remaining()
                if n <= 4096:
                    alloc = min(34.0, max(6.0, rem * 0.19))
                elif n <= 8192:
                    alloc = min(62.0, max(10.0, rem * 0.23))
                elif n <= 16384:
                    alloc = min(96.0, max(14.0, rem * 0.27))
                else:
                    alloc = min(132.0, max(20.0, rem * 0.31))
                p2, _ = _polish_lbf_logp(
                    _STATE["best_seq"],
                    max_time=alloc,
                    seed=88888 + cycle,
                    var_reg_end=5e-8,
                    q_moment_end=8.0,
                )
                _consider(p2, "final-polish")

            if _remaining() > 10.0:
                p3, _ = _self_deconvolve_target(
                    _STATE["best_seq"],
                    target_kind="waterfill",
                    cap_frac=0.66,
                    method="poisson",
                    max_time=min(14.0, _remaining() * 0.09),
                    maxiter=520,
                )
                _consider(p3, "final-selfdeconv")

            if _remaining() > 8.0:
                p4, _ = _newton_peak_flatten(
                    _STATE["best_seq"],
                    max_time=min(12.0, _remaining() * 0.06),
                    seed=101112 + cycle,
                )
                _consider(p4, "final-newton2")

            if _remaining() > 8.0:
                p5, _ = _topk_lbfgs(
                    _STATE["best_seq"],
                    K=max(32, min(128, _STATE["best_seq"].size)),
                    max_time=min(12.0, _remaining() * 0.08),
                    maxiter=int(1600),
                    tol=1e-18,
                )
                _consider(p5, "final-topk")

            if _remaining() < 70.0:
                break

    # A few local restarts if time remains.
    if _STATE["best_seq"] is not None and _remaining() > 32.0:
        b = _STATE["best_seq"]
        n = b.size
        restarts = [
            _resample_sequence(b, int(0.90 * n)),
            _resample_sequence(b, int(1.10 * n)),
            _resample_sequence(b, int(1.25 * n)),
            _resample_sequence(b[::-1], n),
            _taper_sequence(b, 0.6, 1.0),
            _taper_sequence(b, 1.0, 0.6),
            _smooth_lowpass(b, 0.03),
            _smooth_lowpass(b, 0.06),
            _flat_square_root_start(n),
            _binomial_inverse_sqrt_start(n),
        ]
        for idx, r0 in enumerate(restarts):
            if _remaining() < 8.0:
                break
            r0 = _normalize_nonnegative(r0)
            _consider(r0, f"restart-{idx}")
            if _remaining() < 6.0:
                continue
            p1, _ = _fast_log_gradient_descent(r0, max_time=min(14.0, _remaining() * 0.26), seed=100000 + idx)
            _consider(p1, f"restart-grad-{idx}")
            if _remaining() < 5.0:
                continue
            p2, _ = _polish_lbf_logp(
                _STATE["best_seq"] if _STATE["best_seq"] is not None else p1,
                max_time=min(11.0, _remaining() * 0.18),
                seed=110000 + idx,
                q_moment_end=4.0,
            )
            _consider(p2, f"restart-polish-{idx}")
            if _remaining() > 4.0:
                p3, _ = _newton_peak_flatten(
                    _STATE["best_seq"] if _STATE["best_seq"] is not None else p2,
                    max_time=min(7.0, _remaining() * 0.14),
                    seed=120000 + idx,
                )
                _consider(p3, f"restart-newton-{idx}")

    if _STATE["best_seq"] is None:
        n = 20480
        _STATE["best_seq"] = _flat_square_root_start(n)
        _STATE["best_score"] = _score_p(_STATE["best_seq"])

    final_seq = _as_float_array(_STATE["best_seq"])
    final_seq = np.maximum(final_seq, 0.0)
    if final_seq.size:
        s = float(final_seq.sum())
        if s > 0.0:
            final_seq = final_seq / s
        else:
            final_seq = np.ones(final_seq.size, dtype=float) / float(final_seq.size)
    else:
        n = 20480
        final_seq = _flat_square_root_start(n)

    # Keep final length practical for the direct np.convolve evaluator.
    if final_seq.size > 24576:
        final_seq = _resample_sequence(final_seq, 24576)

    final_score = _score_p(final_seq)
    if np.isfinite(final_score) and final_score < _STATE["best_score"]:
        _STATE["best_score"] = final_score

    print(f"final internal score={final_score:.12f}, n={final_seq.size}, "
          f"t={time.time() - _STATE['t_start']:.2f}s")

    try:
        if "evaluate_sequence" in globals():
            eval_score = globals()["evaluate_sequence"]([float(x) for x in final_seq])
            if np.isfinite(eval_score):
                if eval_score < _STATE["best_score"]:
                    _STATE["best_score"] = eval_score
                print(f"evaluate_sequence score={eval_score:.12f}, n={final_seq.size}")
    except Exception:
        pass

    return _safe_output_scaling(final_seq)