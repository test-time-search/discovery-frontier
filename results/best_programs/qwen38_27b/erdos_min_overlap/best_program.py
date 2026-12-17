import time
import math
import numpy as np
from scipy.optimize import minimize, linprog
from scipy.integrate import quad

# ============================================================================
# Shared projection / evaluation utilities
# ============================================================================

def _project_box_sum(z, target):
    """Projection onto {0 <= x <= 1, sum(x) = target}."""
    z = np.asarray(z, dtype=float).ravel()
    n = z.size
    if n == 0:
        return z.copy()

    target = float(max(0.0, min(float(n), float(target))))
    lo = float(np.min(z)) - 1.0
    hi = float(np.max(z)) + 1.0

    for _ in range(180):
        if hi < lo:
            lo, hi = hi, lo
        mid = 0.5 * (lo + hi)
        s = float(np.sum(np.clip(z - mid, 0.0, 1.0)))
        if s > target:
            lo = mid
        else:
            hi = mid

    x = np.clip(z - 0.5 * (lo + hi), 0.0, 1.0)

    diff = target - float(x.sum())
    if abs(diff) > 1e-14:
        if diff > 0:
            order = np.argsort(1.0 - x)[::-1]
        else:
            order = np.argsort(x)[::-1]

        for idx in order:
            if diff > 0:
                room = 1.0 - x[idx]
                add = min(diff, room)
            else:
                room = x[idx]
                add = max(diff, -room)

            if add != 0.0:
                x[idx] += add
                diff -= add
            if abs(diff) <= 1e-15:
                break

    diff = target - float(x.sum())
    if abs(diff) > 1e-16:
        if diff > 0:
            for idx in np.argsort(1.0 - x)[::-1]:
                add = min(diff, max(0.0, 1.0 - x[idx]))
                if add > 0.0:
                    x[idx] += add
                    diff -= add
                    if abs(diff) <= 1e-16:
                        break
        else:
            for idx in np.argsort(x)[::-1]:
                add = max(diff, -max(0.0, x[idx]))
                if add < 0.0:
                    x[idx] += add
                    diff -= add
                    if abs(diff) <= 1e-16:
                        break

    return x


def _next_fft_len(n):
    n = int(n)
    N = 1
    while N < max(1, 2 * n - 1):
        N <<= 1
    return N


def _fft_autocorr(h):
    h = np.asarray(h, dtype=float).ravel()
    n = h.size
    if n == 0:
        return np.zeros(0, dtype=float)

    N = _next_fft_len(n)
    H = np.fft.rfft(h, N)
    ac = np.fft.irfft(H * H.conj(), N)[:n]
    ac = np.where(ac > 0.0, ac, 0.0)
    return ac


def _qab_counts(h):
    """
    A_d = sum_{i=0}^{n-d-1} h_i (1 - h_{i+d})
    B_d = sum_{i=d}^{n-1}   h_i (1 - h_{i-d})
    """
    h = np.asarray(h, dtype=float).ravel()
    n = h.size
    if n == 0:
        return np.zeros(0, dtype=float), np.zeros(0, dtype=float)

    ac = _fft_autocorr(h)
    pref = np.zeros(n + 1, dtype=float)
    np.cumsum(h, out=pref[1:])
    total = pref[n]
    d = np.arange(n)

    A = pref[n - d] - ac
    B = total - pref[d] - ac

    A = np.where(A > 0.0, A, 0.0)
    B = np.where(B > 0.0, B, 0.0)
    return A, B


def _c5_count(h):
    A, B = _qab_counts(h)
    return float(max(np.max(A), np.max(B)))


def _c5(h):
    h = np.asarray(h, dtype=float).ravel()
    n = h.size
    if n == 0:
        return float("inf")
    return _c5_count(h) * (2.0 / float(n))


def _ensure_length(h, n_target):
    """Resample while preserving mass."""
    h = np.asarray(h, dtype=float).ravel()
    n_target = int(n_target)

    if h.size == 0:
        return np.full(n_target, 0.5, dtype=float)

    if h.size == n_target:
        return _project_box_sum(h, 0.5 * n_target)

    old = h
    if old.size % 2 == 1:
        old = old[:-1]

    m = old.size
    x_old = (np.arange(m) + 0.5) * (2.0 / float(m))
    x_new = (np.arange(n_target) + 0.5) * (2.0 / float(n_target))
    h_new = np.interp(x_new, x_old, old, left=old[0], right=old[-1])
    return _project_box_sum(h_new, 0.5 * n_target)


# ============================================================================
# Initial constructions
# ============================================================================

def _simple_parametric_start(n, seed=0):
    rng = np.random.default_rng(seed)
    best_h = None
    bestC = float("inf")

    fixed = [
        (0.42, 0.18, -0.05, 2.30),
        (0.39, 0.24, 0.03, 1.95),
        (0.35, -0.22, 0.07, 2.10),
        (0.48, 0.12, 0.00, 2.60),
        (0.36, 0.10, 0.11, 1.70),
        (0.44, -0.16, 0.05, 2.05),
    ]

    for a0, b1, c2, lam in fixed:
        x = (np.arange(n) + 0.5) * (2.0 / float(n))
        y = a0 + b1 * np.sin(math.pi * x) + c2 * np.sin(2.0 * math.pi * x)
        lam = max(0.8, float(lam))
        hh = 0.5 + 0.5 * np.tanh(lam * y)
        hh = _project_box_sum(np.clip(hh, 0.0, 1.0), 0.5 * n)
        C = _c5(hh)
        if C < bestC:
            bestC = C
            best_h = hh.copy()

    for _ in range(24):
        a0 = float(rng.uniform(0.20, 0.60))
        b1 = float(rng.uniform(-0.35, 0.38))
        c2 = float(rng.uniform(-0.10, 0.10))
        lam = float(rng.uniform(1.30, 3.20))
        x = (np.arange(n) + 0.5) * (2.0 / float(n))
        y = a0 + b1 * np.sin(math.pi * x) + c2 * np.sin(2.0 * math.pi * x)
        hh = 0.5 + 0.5 * np.tanh(lam * y)
        hh = _project_box_sum(np.clip(hh, 0.0, 1.0), 0.5 * n)
        C = _c5(hh)
        if C < bestC:
            bestC = C
            best_h = hh.copy()

    if best_h is None:
        x = (np.arange(n) + 0.5) * (2.0 / float(n))
        y = 0.42 + 0.18 * np.sin(math.pi * x) - 0.05 * np.sin(2.0 * math.pi * x)
        best_h = _project_box_sum(0.5 + 0.5 * np.tanh(2.3 * y), 0.5 * n)
        bestC = _c5(best_h)

    return best_h, bestC


def _mirror_symmetrize_full(h):
    h = np.asarray(h, dtype=float).ravel()
    return _project_box_sum(0.5 * (h + h[::-1]), 0.5 * h.size)


def _period_symmetrize_full(h):
    h = np.asarray(h, dtype=float).ravel()
    n = h.size
    if n == 0:
        return h.copy()
    m = n // 2
    left = h[:m].copy()
    right = h[n - m:].copy()
    out = 0.5 * (left + right)
    full = np.concatenate((out, out))
    return _project_box_sum(full, 0.5 * full.size)


# ============================================================================
# Coordinate descent, kept as a robust fallback / local finisher.
# It is used only after the new LP-direction attempts.
# ============================================================================

def _coordinate_descent(h0, budget_s, seed=0, rho=0.12, sweeps_max=260,
                        project_every=6, restarts=10, noise_max=0.030):
    h0 = np.asarray(h0, dtype=float).ravel()
    n = h0.size
    target = 0.5 * float(n)

    if n < 2:
        return h0, _c5(h0)

    h = _project_box_sum(h0, target).copy()
    best_h = h.copy()
    bestC = _c5_count(best_h)

    A, B = _qab_counts(h)
    S = float(h.sum())

    rng = np.random.default_rng(seed)
    t0 = time.time()
    sweep = 0
    no_improve = 0

    def _remaining():
        return max(0.0, float(budget_s) - (time.time() - t0))

    while _remaining() > 2.0 and sweep < int(sweeps_max) and no_improve < 14:
        if no_improve > 6 and restarts > 0:
            rr = rng.random()
            if rr < 0.25:
                eps = noise_max * (0.25 + 0.75 * min(1.0, no_improve / 12.0))
                hn = h + eps * rng.normal(0.0, 1.0, size=n)
            elif rr < 0.5:
                hn = (h + 0.18 * rng.normal(0.0, 1.0, size=n) >= 0.5).astype(float)
            else:
                k = 5
                ker = np.ones(k, dtype=float) / float(k)
                hn = np.convolve(h, ker, mode="same")

            hn = _project_box_sum(hn, target)
            An, Bn = _qab_counts(hn)
            Cn = float(max(np.max(An), np.max(Bn)))

            if Cn < _c5_count(h) - 1e-13:
                h = hn
                A, B = An, Bn
                S = float(h.sum())
                no_improve = 0
                restarts -= 1
            elif Cn < bestC - 1e-13:
                h = hn
                A, B = An, Bn
                S = float(h.sum())
                bestC = Cn
                best_h = h.copy()
                no_improve = 0
                restarts -= 1
            else:
                restarts -= 1

            if time.time() - t0 >= budget_s:
                break

        sweep += 1
        order = np.arange(n)
        rng.shuffle(order)

        for i in order:
            if time.time() - t0 >= budget_s:
                break

            i = int(i)
            x0 = float(h[i])

            left_rev = h[:i][::-1].copy() if i > 0 else None
            right = h[i + 1:].copy() if i + 1 < n else None

            n1 = n - i - 1
            slopes = []
            values = []

            m0 = 1.0 - 2.0 * x0
            slopes.append(m0)
            values.append(float(A[0]))

            if n1 > 0:
                slopes.append(1.0 - right)
                values.append(A[1:n1 + 1].copy())
            if i > 0:
                slopes.append(-left_rev)
                values.append(A[1:i + 1].copy())
            if i > 0:
                slopes.append(1.0 - left_rev)
                values.append(B[1:i + 1].copy())
            if n1 > 0:
                slopes.append(-right)
                values.append(B[1:n1 + 1].copy())

            slopes = np.concatenate(slopes)
            values = np.concatenate(values)

            base = values - slopes * x0
            qterm0 = S - target - x0

            lo = 0.0
            hi = 1.0
            best_x = x0
            best_f = float("inf")

            for gg in (0.0, 1.0, x0, 0.25, 0.5, 0.75):
                gg = min(1.0, max(0.0, float(gg)))
                vals = base + slopes * gg
                pv = rho * (qterm0 + gg) * (qterm0 + gg)
                ff = float(np.max(vals)) + pv
                if ff < best_f:
                    best_f = ff
                    best_x = gg

            slope_min = float(np.min(slopes))
            slope_max = float(np.max(slopes))

            if slope_min + 4.0 * rho < 0.0 or slope_max - 4.0 * rho > 0.0:
                lo = 0.0
                hi = 1.0
                for _ in range(42):
                    mid = 0.5 * (lo + hi)
                    vals = base + slopes * mid
                    mv = float(np.max(vals))
                    active = vals >= mv - 1e-13
                    if not np.any(active):
                        active = np.zeros(vals.shape, dtype=bool)
                        active[int(np.argmax(vals))] = True

                    smin = float(np.min(slopes[active]))
                    smax = float(np.max(slopes[active]))

                    dtmin = smin + 2.0 * rho * (qterm0 + mid)
                    dtmax = smax + 2.0 * rho * (qterm0 + mid)

                    if dtmin > 0.0:
                        hi = mid
                    elif dtmax < 0.0:
                        lo = mid
                    else:
                        span = max(1e-4, 0.12 * max(1.0 - lo, hi - 1.0, hi - lo))
                        cand = (lo, hi, mid, mid - span, mid + span,
                                x0, 0.0, 1.0)
                        for cc in cand:
                            cc = min(1.0, max(0.0, float(cc)))
                            vals = base + slopes * cc
                            pv = rho * (qterm0 + cc) * (qterm0 + cc)
                            ff = float(np.max(vals)) + pv
                            if ff < best_f:
                                best_f = ff
                                best_x = cc
                        break

            span = 0.18
            for cc in (best_x, best_x - span, best_x + span,
                       best_x - 0.03, best_x + 0.03,
                       max(0.0, best_x - 0.01), min(1.0, best_x + 0.01)):
                cc = min(1.0, max(0.0, float(cc)))
                vals = base + slopes * cc
                pv = rho * (qterm0 + cc) * (qterm0 + cc)
                ff = float(np.max(vals)) + pv
                if ff < best_f - 1e-15:
                    best_f = ff
                    best_x = cc

            newx = float(best_x)
            dx = newx - x0
            if abs(dx) <= 1e-15:
                continue

            h[i] = newx
            S += dx

            A[0] += dx - (newx * newx - x0 * x0)
            B[0] = A[0]

            if n1 > 0 and right is not None:
                A[1:n1 + 1] += dx * (1.0 - right)
                B[1:n1 + 1] += (-dx) * right

            if i > 0 and left_rev is not None:
                A[1:i + 1] += (-dx) * left_rev
                B[1:i + 1] += dx * (1.0 - left_rev)

            if sweep % 12 == 0:
                np.maximum(A, 0.0, out=A)
                np.maximum(B, 0.0, out=B)

        hp = _project_box_sum(h, target)
        Ap, Bp = _qab_counts(hp)
        Cp = float(max(np.max(Ap), np.max(Bp)))

        if Cp < _c5_count(h) - 1e-13 or sweep % project_every == 0:
            h = hp
            A, B = Ap, Bp
            S = float(h.sum())

        if Cp < bestC - 1e-13:
            bestC = Cp
            best_h = h.copy()
            no_improve = 0
        else:
            no_improve += 1

    h = _project_box_sum(h, target)
    C = _c5_count(h)
    if C < bestC:
        bestC = C
        best_h = h.copy()

    return best_h, bestC * (2.0 / float(n))


# ============================================================================
# New primary method: trust-region linearized minimax direction by LP.
#
# For the current h, each lag quantity A_d(h) / B_d(h) is linearized:
#
#   F_r(h + delta) ~= F_r(h) + g_r . delta
#
# and we solve
#
#   min t
#   s.t. g_r . delta - t <= -F_r(h),   all r
#        sum(delta) = 0
#        |delta_i| <= rho
#        0 <= h_i + delta_i <= 1
#
# Then an exact line search is performed on the true objective.
# This is intentionally different from previous coordinate-only methods:
# it proposes coordinated multi-coordinate moves that lower many active
# lag constraints simultaneously.
# ============================================================================

def _grad_A_d(h, d):
    h = np.asarray(h, dtype=float).ravel()
    n = h.size
    G = np.zeros(n, dtype=float)
    d = int(d)

    if d <= 0:
        G[:] = 1.0 - 2.0 * h
        return G

    if d >= n:
        return G

    m = n - d
    G[0:m] += 1.0 - h[d:n]
    G[d:n] += -h[0:m]
    return G


def _grad_B_d(h, d):
    h = np.asarray(h, dtype=float).ravel()
    n = h.size
    G = np.zeros(n, dtype=float)
    d = int(d)

    if d <= 0:
        G[:] = 1.0 - 2.0 * h
        return G

    if d >= n:
        return G

    m = n - d
    G[d:n] += 1.0 - h[0:m]
    G[0:m] += -h[d:n]
    return G


def _lp_trust_direction(h, rho, margin=0.0, lp_time_limit=None):
    """
    Return (delta, predicted_t).  If LP fails, delta is zero.
    """
    h = np.asarray(h, dtype=float).ravel()
    n = h.size
    target = 0.5 * n

    if n < 2:
        return np.zeros(n, dtype=float), 0.0

    h = _project_box_sum(h, target)
    A, B = _qab_counts(h)
    Ccur = float(max(np.max(A), np.max(B)))

    # Use a reduced but comprehensive active set.  It is cheap for n<=1024
    # and usually contains every lag that can be active near optimum.
    use_all = n <= 1024
    if use_all:
        ds = np.arange(n)
    else:
        band = max(1.0, 0.35 * Ccur)
        ia = np.where(A >= Ccur - band)[0]
        ib = np.where(B >= Ccur - band)[0]
        ia = np.concatenate((ia, np.argsort(A)[::-1][:120]))
        ib = np.concatenate((ib, np.argsort(B)[::-1][:120]))
        ds = np.unique(np.concatenate((ia, ib, np.arange(0, n, 4))))
        ds = np.unique(np.concatenate((ds, np.argsort(A)[::-1][:80],
                                       np.argsort(B)[::-1][:80])))
        ds = np.array(sorted(ds), dtype=int)

    rowsA = []
    valsA = []
    rowsB = []
    valsB = []

    for d in ds:
        d = int(d)
        rowsA.append(_grad_A_d(h, d))
        valsA.append(float(A[d]))

        if d != 0:
            rowsB.append(_grad_B_d(h, d))
            valsB.append(float(B[d]))

    if not rowsA:
        return np.zeros(n, dtype=float), Ccur

    rA = np.stack(rowsA, axis=0)
    vA = np.array(valsA, dtype=float)
    if rowsB:
        rB = np.stack(rowsB, axis=0)
        vB = np.array(valsB, dtype=float)
        R = np.concatenate((rA, rB), axis=0)
        V = np.concatenate((vA, vB), axis=0)
    else:
        R = rA
        V = vA

    n_rows = R.shape[0]
    A_ub = np.zeros((n_rows, n + 1), dtype=float)
    A_ub[:, :n] = R
    A_ub[:, n] = -1.0
    b_ub = -V + margin

    bounds = []
    for i in range(n):
        hi_i = float(h[i])
        lo_i = max(-float(rho), -hi_i + 1e-15)
        hi_b = min(float(rho), 1.0 - hi_i - 1e-15)
        if lo_i > hi_b:
            lo_i = hi_i - hi_i  # zero interval
            hi_b = 0.0
        bounds.append((float(lo_i), float(hi_b)))

    t_lo = max(0.0, Ccur - 2.0 * Ccur)
    t_hi = max(1.0, Ccur + 2.0)
    bounds.append((t_lo, t_hi))

    c = np.zeros(n + 1, dtype=float)
    c[n] = 1.0

    A_eq = np.zeros((1, n + 1), dtype=float)
    A_eq[0, :n] = 1.0
    b_eq = np.array([0.0], dtype=float)

    options = {
        "presolve": True,
        "dual_feasibility_tolerance": 1e-12,
        "primal_feasibility_tolerance": 1e-12,
        "ipm_optimality_tolerance": 1e-12,
        "time_limit": 0,
    }
    if lp_time_limit is not None:
        options["time_limit"] = max(0.1, float(lp_time_limit))

    try:
        res = linprog(
            c,
            A_ub=A_ub,
            b_ub=b_ub,
            A_eq=A_eq,
            b_eq=b_eq,
            bounds=bounds,
            method="highs",
            options=options,
        )
    except Exception:
        try:
            res = linprog(
                c,
                A_ub=A_ub,
                b_ub=b_ub,
                A_eq=A_eq,
                b_eq=b_eq,
                bounds=bounds,
                method="highs",
            )
        except Exception:
            return np.zeros(n, dtype=float), Ccur

    if res is None or not getattr(res, "success", False):
        # HiGHS may sometimes be stopped while still having a good iterate.
        x = getattr(res, "x", None)
        if x is None or not np.all(np.isfinite(x)):
            return np.zeros(n, dtype=float), Ccur

    x = np.asarray(res.x, dtype=float)
    delta = x[:n].copy()

    # Make the mass-preserving constraint exact to within high precision.
    s = float(delta.sum())
    if abs(s) > 1e-12:
        # A tiny global correction is almost always inside the LP bounds.
        delta -= (s / float(n))

    # Re-clamp to the intended box after tiny numerical corrections.
    for i in range(n):
        lo_i = max(-float(rho), -float(h[i]) + 1e-14)
        hi_i = min(float(rho), 1.0 - float(h[i]) - 1e-14)
        if delta[i] < lo_i:
            delta[i] = lo_i
        elif delta[i] > hi_i:
            delta[i] = hi_i

    pred_t = float(x[n]) if len(x) > n else Ccur
    if not np.isfinite(pred_t):
        pred_t = Ccur

    return delta, pred_t


def _line_search_fun(alpha, h, delta, target):
    ht = h + float(alpha) * delta
    ht = _project_box_sum(ht, target)
    return _c5_count(ht)


def _line_search_lp_move(h, delta, target, f0, max_eval=48):
    """
    Minimize true f(alpha)=C5_count(h+alpha*delta) on [0,1].
    Returns (best_h, bestC, alpha).
    """
    h = np.asarray(h, dtype=float).ravel()
    delta = np.asarray(delta, dtype=float).ravel()
    target = float(target)

    # Exact mass correction for the full step, then shrink direction if needed.
    h1 = _project_box_sum(h + delta, target)
    delta = h1 - h

    # If the full projected step accidentally has much larger displacement,
    # normalize it to max(|delta|) <= 1 (it should already be bounded).
    m = float(np.max(np.abs(delta)))
    if m > 1.0 + 1e-12:
        delta /= (m * (1.0 + 1e-12))

    best_h = h.copy()
    bestC = float(f0)
    best_a = 0.0

    # Very cheap coarse screen first.
    grid = (0.05, 0.10, 0.20, 0.33, 0.50, 0.70, 0.85, 1.00)
    vals = []
    for a in grid:
        v = _line_search_fun(a, h, delta, target)
        vals.append((float(a), float(v)))
        if np.isfinite(v) and v < bestC - 1e-14:
            bestC = v
            best_a = a
            best_h = _project_box_sum(h + a * delta, target).copy()

    if bestC <= f0 + 1e-13:
        return best_h, bestC, best_a

    # Refine around the best coarse point.
    candidates = [best_a]
    if best_a > 0.15:
        candidates.extend([best_a - 0.12, best_a - 0.05, best_a + 0.05])
    elif best_a < 0.85:
        candidates.extend([best_a + 0.12, best_a + 0.05, best_a - 0.05])

    # Deterministic golden-ish scan around a center.
    center = max(0.05, min(0.95, best_a))
    radius = 0.35
    for a in np.linspace(center - radius, center + radius, 21):
        a = float(np.clip(a, 0.0, 1.0))
        candidates.append(a)

    best_local = bestC
    best_local_a = best_a
    for a in candidates:
        a = float(np.clip(a, 0.0, 1.0))
        v = _line_search_fun(a, h, delta, target)
        if np.isfinite(v) and v < best_local - 1e-15:
            best_local = v
            best_local_a = a

    # A few local parabola-like iterations.
    if best_local_a > 0.0 and best_local_a < 1.0:
        for _ in range(3):
            c1 = max(0.0, best_local_a - 0.05)
            c2 = min(1.0, best_local_a + 0.05)
            scan = np.linspace(c1, c2, 11)
            for a in scan:
                a = float(a)
                v = _line_search_fun(a, h, delta, target)
                if np.isfinite(v) and v < best_local - 1e-15:
                    best_local = v
                    best_local_a = a
            if c2 - c1 < 1e-3:
                break

    if best_local < bestC - 1e-14:
        bestC = best_local
        best_a = best_local_a
        best_h = _project_box_sum(h + best_a * delta, target).copy()

    # Final exact projection / evaluation.
    best_h = _project_box_sum(best_h, target)
    bestC = _c5_count(best_h)
    return best_h, bestC, float(best_a)


def _lp_refine(h0, budget_s, seed=0):
    """
    Main new local refinement:
      - trust-region LP directions
      - occasional noise/restarts
      - periodic coordinate descent polish
    """
    h0 = np.asarray(h0, dtype=float).ravel()
    n = h0.size
    target = 0.5 * float(n)

    if n < 2:
        return h0, _c5(h0)

    h = _project_box_sum(h0, target).copy()
    best_h = h.copy()
    bestC = _c5_count(best_h)

    rng = np.random.default_rng(seed)
    t0 = time.time()
    no_improve = 0
    it = 0
    lp_fail = 0

    def _remaining():
        return max(0.0, float(budget_s) - (time.time() - t0))

    # Rho cycles.  Start moderate; shrink when close; enlarge after stalls.
    rho_cycle = [0.25, 0.15, 0.10, 0.07, 0.045, 0.03, 0.018, 0.010, 0.006, 0.0035, 0.002]
    rho_idx = 0

    max_iters = 180
    while _remaining() > 6.0 and it < max_iters:
        it += 1

        # Periodic short coordinate-descent polish from current point.
        if it % 8 == 0 and _remaining() > 20:
            try:
                hh, CC = _coordinate_descent(h, min(8.0, _remaining() * 0.10),
                                             seed=seed + 900000 + it,
                                             rho=0.16,
                                             sweeps_max=25,
                                             project_every=5,
                                             restarts=2,
                                             noise_max=0.012)
                if CC < bestC - 1e-13:
                    bestC = CC
                    best_h = _project_box_sum(hh, target).copy()
                h = _project_box_sum(best_h, target)
            except Exception:
                pass

        # Restart / escape.
        if no_improve > 4 and _remaining() > 18:
            r = rng.random()
            if r < 0.35:
                eps = 0.012 + 0.020 * min(1.0, no_improve / 8.0)
                hn = h + eps * rng.normal(0.0, 1.0, size=n)
            elif r < 0.60:
                # Binary-ish push followed by continuous projection.
                hb = (h + 0.22 * rng.normal(0.0, 1.0, size=n) >= 0.5).astype(float)
                hn = hb * 0.35 + h * 0.65
            elif r < 0.80:
                # Mirror symmetrization is often useful.
                hn = 0.5 * (h + h[::-1])
            else:
                # Local smoothing
                k = 7
                ker = np.ones(k, dtype=float) / float(k)
                hn = np.convolve(h, ker, mode="same")

            hn = _project_box_sum(hn, target)
            Cn = _c5_count(hn)
            if Cn < bestC - 1e-13:
                bestC = Cn
                best_h = hn.copy()
                h = hn.copy()
                no_improve = 0
                lp_fail = 0
            elif Cn < _c5_count(h) - 1e-12:
                h = hn.copy()
            else:
                # Revert but keep trying.
                pass

        if _remaining() < 6.0:
            break

        rho = float(rho_cycle[rho_idx % len(rho_cycle)])
        # If very close to a local optimum, use smaller rho by default.
        if bestC < 98.0:
            rho = min(rho, 0.08)

        try:
            delta, pred_t = _lp_trust_direction(
                h,
                rho,
                margin=0.0,
                lp_time_limit=min(4.0, max(0.5, _remaining() * 0.08)),
            )
        except Exception:
            delta = np.zeros(n, dtype=float)
            pred_t = _c5_count(h)

        Ccur = _c5_count(h)
        if pred_t < Ccur - 1e-6 and np.max(np.abs(delta)) > 1e-8:
            try:
                hh, CC, a = _line_search_lp_move(h, delta, target, Ccur,
                                                 max_eval=32)
                if CC < Ccur - 1e-11:
                    h = hh.copy()
                    if CC < bestC - 1e-14:
                        bestC = CC
                        best_h = hh.copy()
                    no_improve = 0
                    lp_fail = 0

                    # Successful step: take a slightly smaller rho next.
                    if rho_idx < len(rho_cycle) - 1:
                        rho_idx += 1
                    else:
                        rho_idx = max(0, rho_idx - 2)

                    # Occasionally exploit by doing one more LP immediately.
                    if rng.random() < 0.25 and _remaining() > 30:
                        continue
                else:
                    lp_fail += 1
                    no_improve += 1
                    # If the linear direction failed, shrink rho.
                    if rho_idx < len(rho_cycle) - 1:
                        rho_idx += 1
                    if lp_fail > 3:
                        rho_idx = len(rho_cycle) - 1
                        lp_fail = 0
            except Exception:
                no_improve += 1
                lp_fail += 1
        else:
            no_improve += 1
            lp_fail += 1
            # No LP descent: expand rho a little after persistent stalls.
            if lp_fail > 2 and rho_idx > 3:
                rho_idx = max(3, rho_idx - 3)
                lp_fail = 0

        # Symmetries can be beneficial after a sequence of moves.
        if it % 12 == 0:
            for sh in (_mirror_symmetrize_full(h), _period_symmetrize_full(h)):
                Cs = _c5_count(sh)
                if Cs < bestC - 1e-13:
                    bestC = Cs
                    best_h = sh.copy()
                    h = sh.copy()
                    no_improve = 0

        # If many LP attempts fail, use a short coordinate descent from best.
        if no_improve >= 7 and _remaining() > 25:
            try:
                hh, CC = _coordinate_descent(
                    best_h,
                    min(12.0, _remaining() * 0.15),
                    seed=seed + 730000 + it,
                    rho=0.18,
                    sweeps_max=40,
                    project_every=4,
                    restarts=4,
                    noise_max=0.022,
                )
                if CC < bestC - 1e-13:
                    bestC = CC
                    best_h = _project_box_sum(hh, target).copy()
                h = _project_box_sum(best_h, target)
                no_improve = 0
                lp_fail = 0
            except Exception:
                pass

    # Final coordinate polish from best.
    if _remaining() > 12:
        try:
            hh, CC = _coordinate_descent(
                best_h,
                min(30.0, _remaining() * 0.80),
                seed=seed + 880001,
                rho=0.22,
                sweeps_max=90,
                project_every=4,
                restarts=6,
                noise_max=0.014,
            )
            if CC < bestC - 1e-13:
                bestC = CC
                best_h = _project_box_sum(hh, target).copy()
        except Exception:
            pass

    for sh in (_mirror_symmetrize_full(best_h), _period_symmetrize_full(best_h)):
        Cs = _c5_count(sh)
        if Cs < bestC - 1e-13:
            bestC = Cs
            best_h = sh.copy()

    best_h = _project_box_sum(best_h, target)
    C = _c5_count(best_h)
    if C < bestC:
        bestC = C
        best_h = best_h.copy()

    return best_h, bestC * (2.0 / float(n))


# ============================================================================
# Optional Fourier-style low-dimensional polish.
# This explores a different basin by optimizing a small set of sine modes.
# It is not used to replace the main method, only to provide diverse starts
# and occasional refinements.
# ============================================================================

def _fourier_h(n, a1, a2, a3, shift, steep):
    x = np.arange(n)
    h = 0.5
    if abs(a1) > 0:
        h += a1 * np.sin(np.pi * x / float(n) * 2.0)
    if abs(a2) > 0:
        h += a2 * np.sin(2.0 * np.pi * x / float(n) * 2.0)
    if abs(a3) > 0:
        h += a3 * np.sin(3.0 * np.pi * x / float(n) * 2.0)
    h += shift
    h = 0.5 + 0.5 * np.tanh(steep * (h - 0.5))
    return _project_box_sum(h, 0.5 * n)


def _fourier_random_starts(n, seed, budget_s):
    rng = np.random.default_rng(seed)
    best_h = None
    bestC = float("inf")
    t0 = time.time()

    # Some handcrafted good-shaped starts.
    candidates = [
        (0.38, 0.14, -0.05, 0.00, 2.60),
        (0.45, -0.10, 0.06, 0.00, 2.30),
        (0.33, 0.18, 0.02, 0.00, 2.10),
        (0.50, 0.05, -0.07, 0.00, 2.90),
        (0.36, -0.16, 0.05, 0.00, 2.40),
    ]

    for a1, a2, a3, sh, st in candidates:
        hh = _fourier_h(n, a1, a2, a3, sh, st)
        C = _c5(hh)
        if C < bestC:
            bestC = C
            best_h = hh.copy()

    while time.time() - t0 < budget_s:
        a1 = float(rng.uniform(0.20, 0.60))
        a2 = float(rng.uniform(-0.25, 0.25))
        a3 = float(rng.uniform(-0.12, 0.12))
        sh = float(rng.uniform(-0.04, 0.04))
        st = float(rng.uniform(1.6, 3.8))
        hh = _fourier_h(n, a1, a2, a3, sh, st)
        C = _c5(hh)
        if C < bestC:
            bestC = C
            best_h = hh.copy()

    if best_h is None:
        best_h = _simple_parametric_start(n, seed)[0]
        bestC = _c5(best_h)

    return best_h, bestC


# ============================================================================
# Refinement pipeline for one resolution, now LP-first.
# ============================================================================

def _refine_at_n(h0, n, budget_s, seed):
    h0 = _ensure_length(h0, n)
    target = 0.5 * n
    h = _project_box_sum(h0, target)
    best_h = h.copy()
    bestC = _c5(h)

    t0 = time.time()

    def _remaining():
        return max(0.0, float(budget_s) - (time.time() - t0))

    def _accept(hh, CC):
        nonlocal best_h, bestC
        if hh is None or not np.isfinite(CC):
            return
        hh = np.asarray(hh, dtype=float).ravel()
        if hh.size != n:
            return
        hh = _project_box_sum(hh, 0.5 * n)
        try:
            C2 = _c5(hh)
        except Exception:
            C2 = CC
        if C2 < bestC - 1e-15:
            bestC = C2
            best_h = hh.copy()

    # 1) LP trust-region direction.  This gets the largest budget.
    if _remaining() > 35:
        try:
            hh, CC = _lp_refine(best_h, min(0.62 * _remaining(), 520.0),
                                seed=seed + 101)
            _accept(hh, CC)
        except Exception:
            pass

    # 2) A second LP pass from the improved point, with a different seed.
    if _remaining() > 30:
        try:
            hh, CC = _lp_refine(best_h, min(0.30 * _remaining(), 220.0),
                                seed=seed + 202)
            _accept(hh, CC)
        except Exception:
            pass

    # 3) Coordinate descent can clean residual half-count imbalances.
    if _remaining() > 18:
        try:
            hh, CC = _coordinate_descent(
                best_h,
                min(0.18 * _remaining(), 90.0),
                seed=seed + 303,
                rho=0.16,
                sweeps_max=90,
                project_every=4,
                restarts=6,
                noise_max=0.016,
            )
            _accept(hh, CC)
        except Exception:
            pass

    # 4) Another LP after coordinate polish, because coordinate moves can
    #    create better LP basins.
    if _remaining() > 25:
        try:
            hh, CC = _lp_refine(best_h, min(0.30 * _remaining(), 220.0),
                                seed=seed + 404)
            _accept(hh, CC)
        except Exception:
            pass

    # Symmetries.
    for sh in (_mirror_symmetrize_full(best_h), _period_symmetrize_full(best_h)):
        Cs = _c5(sh)
        if Cs < bestC - 1e-15:
            bestC = Cs
            best_h = sh.copy()

    best_h = _project_box_sum(best_h, 0.5 * best_h.size)
    C = _c5(best_h)
    if C < bestC:
        bestC = C
        best_h = best_h.copy()

    return best_h, bestC


# ============================================================================
# Main entry point
# ============================================================================

def run(seed=42, budget_s=1000, **kwargs):
    t_start = time.time()
    deadline = t_start + max(1.0, float(budget_s))

    def remaining():
        return max(0.0, deadline - time.time())

    best_h = None
    bestC = float("inf")

    def accept(hh, CC):
        nonlocal best_h, bestC
        try:
            CC = float(CC)
        except Exception:
            return
        if hh is None or not np.isfinite(CC):
            return
        hh = np.asarray(hh, dtype=float).ravel()
        if hh.size == 0:
            return
        hh = _project_box_sum(hh, 0.5 * hh.size)
        try:
            C2 = _c5(hh)
        except Exception:
            C2 = CC
        if C2 < bestC - 1e-15:
            bestC = C2
            best_h = hh.copy()

    # Start from supplied construction if available.
    initial = None
    try:
        hv = globals().get("initial_h_values", None)
        if hv is not None:
            hv = np.asarray(hv, dtype=float).ravel()
            if hv.size > 0:
                initial = _project_box_sum(hv, 0.5 * hv.size)
                accept(initial, _c5(initial))
    except Exception:
        initial = None

    # If no initial construction, generate several starts at useful sizes.
    if best_h is None:
        for nn in (512, 768, 1024):
            if remaining() < 40:
                break
            try:
                h0, C0 = _simple_parametric_start(nn, seed=seed + 700000 + nn)
                accept(h0, C0)
                h1, C1 = _fourier_random_starts(nn, seed + 800000 + nn,
                                                budget_s=min(6.0, remaining() * 0.02))
                accept(h1, C1)
            except Exception:
                pass

    if best_h is None:
        best_h = _simple_parametric_start(512, seed=seed + 5)[0]
        bestC = _c5(best_h)

    current_n = int(best_h.size)
    if current_n % 2 == 1:
        current_n += 1

    # Work first at native / record resolution and nearby good resolutions.
    if initial is not None:
        nn0 = int(initial.size)
        if nn0 % 2 == 1:
            nn0 += 1

        primary_ns = []
        if 128 <= nn0 <= 2048:
            primary_ns.append(nn0)

        # Smaller n is often preferred, but 768/1024 sometimes provide a
        # slightly better continuous discretization that can be resampled back.
        for nn in (512, 768, 1024, 896, 640):
            nn = int(nn)
            if nn % 2 == 1:
                nn += 1
            if 128 <= nn <= 2048 and nn not in primary_ns:
                primary_ns.append(nn)

        weight_map = {}
        for nn in primary_ns:
            if nn == 512:
                weight_map[nn] = 0.34
            elif nn == 768:
                weight_map[nn] = 0.28
            elif nn == nn0:
                weight_map[nn] = max(weight_map.get(nn, 0.0), 0.36)
            elif nn == 1024:
                weight_map[nn] = 0.15
            else:
                weight_map[nn] = 0.08

        total_w = float(sum(weight_map.values()))
        used = 0.0
        ordered = sorted(primary_ns, key=lambda x: (-weight_map.get(x, 0.08),
                                                    -(x == nn0), x))
        for nn in ordered:
            if remaining() < 55:
                break
            w = float(weight_map.get(nn, 0.08)) / total_w
            budget = float(budget_s) * w
            budget = min(budget, max(0.0, float(budget_s) - used - 80.0))
            if budget <= 20.0:
                continue

            try:
                h0 = _ensure_length(initial, nn)
                hh, CC = _refine_at_n(h0, nn, min(budget, remaining() * 0.90),
                                      seed + 7100000 + nn)
                accept(hh, CC)
            except Exception:
                pass
            used += budget

    # Independent basins.
    if remaining() > 110:
        for nn, budget_frac, seed_off in [(512, 0.28, 3000000),
                                          (768, 0.22, 4000000),
                                          (1024, 0.12, 5000000)]:
            if remaining() < 45:
                break
            try:
                h0, C0 = _simple_parametric_start(nn, seed=seed + seed_off + nn)
                accept(h0, C0)

                # Also try Fourier random starts for diversity.
                if remaining() > 25:
                    h1, C1 = _fourier_random_starts(nn,
                                                    seed + seed_off + 900000 + nn,
                                                    budget_s=min(10.0,
                                                                 remaining() * 0.04))
                    accept(h1, C1)

                h0 = best_h if best_h is not None else h0
                hh, CC = _refine_at_n(_ensure_length(h0, nn), nn,
                                      min(budget_frac * float(budget_s),
                                          remaining() * 0.45),
                                      seed + seed_off + 500000 + nn)
                accept(hh, CC)
            except Exception:
                pass

    # Final multi-resolution polishing around current best.
    if remaining() > 80:
        current_n = int(best_h.size)
        if current_n % 2 == 1:
            current_n += 1

        final_ns = [current_n, 512, 768, 1024]
        uniq = []
        seen = set()
        for nn in final_ns:
            nn = int(nn)
            if nn % 2 == 1:
                nn += 1
            if 128 <= nn <= 2048 and nn not in seen:
                seen.add(nn)
                uniq.append(nn)

        weights = {512: 0.36, 768: 0.30, 1024: 0.16, current_n: 0.46}
        total_w = float(sum(max(0.18, weights.get(nn, 0.10)) for nn in uniq))
        used = 0.0

        for nn in sorted(uniq, key=lambda x: (-max(0.18, weights.get(x, 0.10)),
                                              -(x == current_n), x)):
            if remaining() < 55:
                break
            w = float(max(0.18, weights.get(nn, 0.10))) / total_w
            budget = float(budget_s) * w
            budget = min(budget, max(0.0, float(budget_s) - used - 50.0))
            if budget <= 20.0:
                continue

            try:
                h0 = _ensure_length(best_h, nn)
                hh, CC = _refine_at_n(h0, nn, min(budget, remaining() * 0.88),
                                      seed + 9100000 + nn)
                accept(hh, CC)
            except Exception:
                pass
            used += budget

    # Dedicated final LP pass at the current best resolution.
    nbest = int(best_h.size)
    if nbest % 2 == 1:
        nbest += 1
    hbest = _ensure_length(best_h, nbest)

    if remaining() > 60:
        try:
            hh, CC = _lp_refine(hbest, min(70.0, remaining() * 0.45),
                                seed=seed + 990001)
            accept(hh, CC)
        except Exception:
            pass

    if remaining() > 35:
        try:
            hh, CC = _coordinate_descent(
                best_h,
                min(35.0, remaining() * 0.30),
                seed=seed + 990002,
                rho=0.20,
                sweeps_max=110,
                project_every=3,
                restarts=6,
                noise_max=0.012,
            )
            accept(hh, CC)
        except Exception:
            pass

    if remaining() > 20:
        try:
            hh, CC = _lp_refine(best_h, min(20.0, remaining() * 0.45),
                                seed=seed + 990003)
            accept(hh, CC)
        except Exception:
            pass

    # Final symmetrizations.
    for sh in (_mirror_symmetrize_full(best_h), _period_symmetrize_full(best_h)):
        Cs = _c5(sh)
        if Cs < bestC - 1e-15:
            bestC = Cs
            best_h = sh.copy()

    # If a larger resolution is only marginally better, resample to 512 if
    # possible because smaller sequences are preferred and faster.
    try:
        if best_h.size != 512 and bestC < 0.38095:
            h512 = _ensure_length(best_h, 512)
            c512 = _c5(h512)
            if c512 <= bestC + 4e-7:
                # Accept if loss is very small; otherwise keep larger n.
                if c512 < bestC + 2e-7:
                    best_h = h512
                    bestC = c512
    except Exception:
        pass

    # Final exact projection and evaluation.
    best_h = _project_box_sum(best_h, 0.5 * best_h.size)
    finalC = _c5(best_h)
    if finalC < bestC:
        bestC = finalC

    # If the external evaluator is available, use it for the returned bound.
    try:
        ev = globals().get("evaluate_erdos_solution", None)
        if ev is not None:
            evC = ev(best_h)
            if evC is not None and np.isfinite(evC):
                evC = float(evC)
                if evC < bestC + 1e-12:
                    bestC = evC
    except Exception:
        pass

    return np.asarray(best_h, dtype=float), float(bestC), int(best_h.size)