import numpy as np
from scipy.optimize import linprog, minimize
from math import sqrt

N = 26
PAIRS = [(i, j) for i in range(N) for j in range(i + 1, N)]
PAIR_I = np.array([p[0] for p in PAIRS], dtype=int)
PAIR_J = np.array([p[1] for p in PAIRS], dtype=int)
M_PAIR = len(PAIRS)
M_BOUND = 4 * N
M_CONST = M_PAIR + M_BOUND
NV = 3 * N

VALID_TOL = 1e-14
FEAS_TOL = 1e-12
HINGE_EPS = 1e-10
FINE_EPS = 1e-13

OBJ_RAD = -np.ones(N, dtype=float)

# Primal radii LP matrix.
A_RAD = np.zeros((M_CONST, N), dtype=float)
for _k in range(M_PAIR):
    A_RAD[_k, PAIR_I[_k]] += 1.0
    A_RAD[_k, PAIR_J[_k]] += 1.0
for _i in range(N):
    A_RAD[M_PAIR + 4 * _i, _i] = 1.0
    A_RAD[M_PAIR + 4 * _i + 1, _i] = 1.0
    A_RAD[M_PAIR + 4 * _i + 2, _i] = 1.0
    A_RAD[M_PAIR + 4 * _i + 3, _i] = 1.0

DUAL_A = np.zeros((N, M_CONST), dtype=float)
for _k in range(M_PAIR):
    DUAL_A[PAIR_I[_k], _k] = -1.0
    DUAL_A[PAIR_J[_k], _k] = -1.0
for _i in range(N):
    DUAL_A[_i, M_PAIR + 4 * _i] = -1.0
    DUAL_A[_i, M_PAIR + 4 * _i + 1] = -1.0
    DUAL_A[_i, M_PAIR + 4 * _i + 2] = -1.0
    DUAL_A[_i, M_PAIR + 4 * _i + 3] = -1.0
DUAL_B = -np.ones(N, dtype=float)


def _pair_dist(centers):
    centers = np.asarray(centers, dtype=float)
    diff = centers[PAIR_I] - centers[PAIR_J]
    return np.hypot(diff[:, 0], diff[:, 1])


def _full_dist(centers):
    centers = np.asarray(centers, dtype=float)
    diff = centers[:, None, :] - centers[None, :, :]
    return np.hypot(diff[:, :, 0], diff[:, :, 1])


def _side_dist(centers):
    centers = np.asarray(centers, dtype=float)
    sd = np.empty(M_BOUND, dtype=float)
    sd[0::4] = centers[:, 0]
    sd[1::4] = 1.0 - centers[:, 0]
    sd[2::4] = centers[:, 1]
    sd[3::4] = 1.0 - centers[:, 1]
    return np.maximum(sd, 0.0)


def _max_violation(centers, radii):
    centers = np.asarray(centers, dtype=float)
    radii = np.asarray(radii, dtype=float)
    pd = _pair_dist(centers)
    sd = _side_dist(centers)

    pair_viol = radii[PAIR_I] + radii[PAIR_J] - pd
    bound_viol = radii.reshape(N, 1) - sd.reshape(N, 4)

    viol = float(np.max(pair_viol))
    viol = max(viol, float(np.max(bound_viol)))
    viol = max(viol, float(np.max(-radii)))
    return viol


def _make_feasible(centers, radii, allow=FEAS_TOL):
    centers = np.clip(np.asarray(centers, dtype=float), 0.0, 1.0)
    radii = np.clip(np.asarray(radii, dtype=float), 0.0, 0.5)

    for _ in range(48):
        if _max_violation(centers, radii) <= allow:
            break

        pd = _pair_dist(centers)
        sd = _side_dist(centers)
        scale = 1.0

        s = radii[PAIR_I] + radii[PAIR_J]
        good = s > 1e-15
        if np.any(good):
            ratios = (pd[good] + allow) / s[good]
            ratios = ratios[np.isfinite(ratios)]
            if ratios.size > 0:
                scale = min(scale, float(np.min(ratios)))

        min_sd = np.min(sd.reshape(N, 4), axis=1)
        good_r = radii > 1e-15
        if np.any(good_r):
            ratios = (min_sd[good_r] + allow) / radii[good_r]
            ratios = ratios[np.isfinite(ratios)]
            if ratios.size > 0:
                scale = min(scale, float(np.min(ratios)))

        if not np.isfinite(scale) or scale < 0.0:
            scale = 0.9
        scale = min(scale, 1.0 + 1e-12)
        radii = np.clip(radii * scale, 0.0, 0.5)

    return centers, radii


def _hiGHS_options():
    return {
        "presolve": True,
        "primal_feasibility_tolerance": 1e-12,
        "dual_feasibility_tolerance": 1e-12,
    }


def _lp_radii(centers, slack=0.0):
    centers = np.clip(np.asarray(centers, dtype=float), 0.0, 1.0)
    pd = _pair_dist(centers)
    sd = _side_dist(centers)

    b = np.empty(M_CONST, dtype=float)
    b[:M_PAIR] = np.maximum(pd - slack + VALID_TOL, 0.0)
    b[M_PAIR:] = np.maximum(sd - slack + VALID_TOL, 0.0)

    bounds = [(0.0, 0.5)] * N

    try:
        res = linprog(
            OBJ_RAD,
            A_ub=A_RAD,
            b_ub=b,
            bounds=bounds,
            method="highs",
            options=_hiGHS_options(),
        )
        if res.success and res.x is not None:
            return np.clip(res.x, 0.0, 0.5)
    except Exception:
        pass

    d = _full_dist(centers)
    radii = np.zeros(N, dtype=float)
    min_sd = np.min(sd.reshape(N, 4), axis=1)
    for _ in range(20):
        for i in range(N):
            cap = min_sd[i]
            for j in range(N):
                if i != j:
                    cap = min(cap, max(0.0, d[i, j] - radii[j]))
            radii[i] = max(0.0, cap)
    return radii


def _valid_lp_sum(centers, radii=None, allow=VALID_TOL):
    centers = np.clip(np.asarray(centers, dtype=float), 0.0, 1.0)
    if radii is None:
        radii = _lp_radii(centers, slack=0.0)
    else:
        centers, radii = _make_feasible(centers, radii, allow)
        radii = _lp_radii(centers, slack=0.0)
    centers, radii = _make_feasible(centers, radii, allow)
    return centers, radii, float(np.sum(radii))


def _dual_data(centers):
    centers = np.asarray(centers, dtype=float)
    pd = _pair_dist(centers)
    sd = _side_dist(centers)
    obj = np.empty(M_CONST, dtype=float)
    obj[:M_PAIR] = pd
    obj[M_PAIR:] = sd
    return pd, sd, obj


def _dual_weights_solve(obj):
    try:
        res = linprog(
            obj,
            A_ub=DUAL_A,
            b_ub=DUAL_B,
            bounds=[(0.0, None)] * M_CONST,
            method="highs",
            options=_hiGHS_options(),
        )
        if res.success and res.x is not None:
            return np.clip(res.x, 0.0, None)
    except Exception:
        pass
    return np.zeros(M_CONST, dtype=float)


def _dual_weights(centers):
    _, _, obj = _dual_data(centers)
    return _dual_weights_solve(obj)


def _gradient_from_weights(centers, weights, pd=None):
    centers = np.asarray(centers, dtype=float)
    weights = np.asarray(weights, dtype=float)
    if pd is None:
        pd = _pair_dist(centers)

    G = np.zeros((N, 2), dtype=float)

    for k in range(M_PAIR):
        w = weights[k]
        if w <= 1e-12:
            continue
        i = int(PAIR_I[k])
        j = int(PAIR_J[k])
        dval = pd[k]
        if dval <= 1e-12:
            continue
        ux = (centers[i, 0] - centers[j, 0]) / dval
        uy = (centers[i, 1] - centers[j, 1]) / dval
        G[i, 0] += w * ux
        G[i, 1] += w * uy
        G[j, 0] -= w * ux
        G[j, 1] -= w * uy

    for i in range(N):
        base = M_PAIR + 4 * i
        w0 = weights[base]
        w1 = weights[base + 1]
        w2 = weights[base + 2]
        w3 = weights[base + 3]

        if w0 > 1e-12:
            G[i, 0] += w0
        if w1 > 1e-12:
            G[i, 0] -= w1
        if w2 > 1e-12:
            G[i, 1] += w2
        if w3 > 1e-12:
            G[i, 1] -= w3

    return G


def _dual_gradient(centers):
    centers = np.asarray(centers, dtype=float)
    pd, _, _ = _dual_data(centers)
    w = _dual_weights(centers)
    return _gradient_from_weights(centers, w, pd)


def _slsqp_objective(x):
    return -float(np.sum(x[2 * N:]))


def _slsqp_objective_grad(x):
    g = np.zeros(NV, dtype=float)
    g[2 * N:] = -1.0
    return g


def _slsqp_cons_fun(x):
    c = x[:2 * N].reshape(N, 2)
    r = x[2 * N:]
    d = _full_dist(c)
    pair = d[PAIR_I, PAIR_J] - r[PAIR_I] - r[PAIR_J]

    bound = np.empty(M_BOUND, dtype=float)
    bound[0::4] = c[:, 0] - r
    bound[1::4] = 1.0 - c[:, 0] - r
    bound[2::4] = c[:, 1] - r
    bound[3::4] = 1.0 - c[:, 1] - r

    return np.concatenate((pair + VALID_TOL, bound + VALID_TOL))


def _slsqp_cons_jac(x):
    c = x[:2 * N].reshape(N, 2)
    d = _full_dist(c)
    jac = np.zeros((M_CONST, NV), dtype=float)

    for k in range(M_PAIR):
        i = int(PAIR_I[k])
        j = int(PAIR_J[k])
        dval = d[i, j]
        if dval > 1e-12:
            ux = (c[i, 0] - c[j, 0]) / dval
            uy = (c[i, 1] - c[j, 1]) / dval
            jac[k, i * 2] = ux
            jac[k, i * 2 + 1] = uy
            jac[k, j * 2] = -ux
            jac[k, j * 2 + 1] = -uy
        jac[k, 2 * N + i] = -1.0
        jac[k, 2 * N + j] = -1.0

    idx = np.arange(N, dtype=int)
    cols_x = idx * 2
    cols_y = idx * 2 + 1

    rows = M_PAIR + 4 * idx
    jac[rows, cols_x] = 1.0
    jac[rows, 2 * N + idx] = -1.0

    rows = M_PAIR + 4 * idx + 1
    jac[rows, cols_x] = -1.0
    jac[rows, 2 * N + idx] = -1.0

    rows = M_PAIR + 4 * idx + 2
    jac[rows, cols_y] = 1.0
    jac[rows, 2 * N + idx] = -1.0

    rows = M_PAIR + 4 * idx + 3
    jac[rows, cols_y] = -1.0
    jac[rows, 2 * N + idx] = -1.0

    return jac


def _slsqp_polish(centers, radii, maxiter=220, jitter=0.0, seed=0):
    c0, r0, s0 = _valid_lp_sum(centers, radii)
    x0 = np.concatenate((c0.ravel(), r0))

    if jitter > 0.0:
        rng = np.random.default_rng(seed)
        x0[:2 * N] = x0[:2 * N] + rng.normal(0.0, jitter, size=(N, 2)).ravel()
        x0[:2 * N] = np.clip(x0[:2 * N], 0.0, 1.0)
        c0 = x0[:2 * N].reshape(N, 2)
        r0 = x0[2 * N:]
        c0, r0, s0 = _valid_lp_sum(c0, r0)
        x0 = np.concatenate((c0.ravel(), r0))

    bounds = [(0.0, 1.0)] * (2 * N) + [(0.0, 0.5)] * N
    constraints = [
        {
            "type": "ineq",
            "fun": _slsqp_cons_fun,
            "jac": _slsqp_cons_jac,
        }
    ]

    try:
        res = minimize(
            _slsqp_objective,
            x0,
            jac=_slsqp_objective_grad,
            method="SLSQP",
            bounds=bounds,
            constraints=constraints,
            options={"maxiter": maxiter, "ftol": 1e-13},
        )
        if res.x is None:
            raise RuntimeError("SLSQP returned None")
        c = res.x[:2 * N].reshape(N, 2)
        r = res.x[2 * N:]
        c, r, s = _valid_lp_sum(c, r)
        return c, r, s
    except Exception:
        return c0, r0, s0


def _hinge(v):
    return 0.5 * (v + np.sqrt(v * v + HINGE_EPS))


def _hinge_grad(v):
    return 0.5 * (1.0 + v / np.sqrt(v * v + HINGE_EPS))


def _penalty_objective(x, beta):
    c = x[:2 * N].reshape(N, 2)
    r = x[2 * N:]
    d = _full_dist(c)

    vp = r[PAIR_I] + r[PAIR_J] - d[PAIR_I, PAIR_J] - VALID_TOL
    hp = _hinge(vp)

    vb = np.empty(M_BOUND, dtype=float)
    vb[0::4] = r - c[:, 0] - VALID_TOL
    vb[1::4] = r - (1.0 - c[:, 0]) - VALID_TOL
    vb[2::4] = r - c[:, 1] - VALID_TOL
    vb[3::4] = r - (1.0 - c[:, 1]) - VALID_TOL
    hb = _hinge(vb)

    return float(-np.sum(r) + beta * (np.sum(hp * hp) + np.sum(hb * hb)))


def _penalty_gradient(x, beta):
    c = x[:2 * N].reshape(N, 2)
    r = x[2 * N:]
    d = _full_dist(c)
    g = np.zeros(NV, dtype=float)
    g[2 * N:] = -1.0

    vp = r[PAIR_I] + r[PAIR_J] - d[PAIR_I, PAIR_J] - VALID_TOL
    hp = _hinge(vp)
    hgp = _hinge_grad(vp)
    coeff = 2.0 * beta * hp * hgp

    for k in range(M_PAIR):
        i = int(PAIR_I[k])
        j = int(PAIR_J[k])
        dval = d[i, j]
        if dval > 1e-12:
            ux = (c[i, 0] - c[j, 0]) / dval
            uy = (c[i, 1] - c[j, 1]) / dval
            g[i * 2] += -coeff[k] * ux
            g[i * 2 + 1] += -coeff[k] * uy
            g[j * 2] += coeff[k] * ux
            g[j * 2 + 1] += coeff[k] * uy
        g[2 * N + i] += coeff[k]
        g[2 * N + j] += coeff[k]

    vb = np.empty(M_BOUND, dtype=float)
    vb[0::4] = r - c[:, 0] - VALID_TOL
    vb[1::4] = r - (1.0 - c[:, 0]) - VALID_TOL
    vb[2::4] = r - c[:, 1] - VALID_TOL
    vb[3::4] = r - (1.0 - c[:, 1]) - VALID_TOL
    hb = _hinge(vb)
    hgb = _hinge_grad(vb)
    cb = 2.0 * beta * hb * hgb

    idx = np.arange(N, dtype=int)
    cols_x = idx * 2
    cols_y = idx * 2 + 1
    g[cols_x] += -cb[0::4] + cb[1::4]
    g[cols_y] += -cb[2::4] + cb[3::4]
    g[2 * N:2 * N + N] += cb.reshape(N, 4).sum(axis=1)

    return g


def _penalty_objective_wrapper(x, beta):
    return _penalty_objective(x, beta)


def _penalty_gradient_wrapper(x, beta):
    return _penalty_gradient(x, beta)


def _penalty_polish(centers, radii, betas=None, maxiter=180):
    if betas is None:
        betas = [50.0, 300.0, 1500.0, 8000.0]

    c0, r0, s0 = _valid_lp_sum(centers, radii)
    x = np.concatenate((c0.ravel(), r0))
    best_c, best_r, best_s = c0, r0, s0
    bounds = [(0.0, 1.0)] * (2 * N) + [(0.0, 0.5)] * N

    for beta in betas:
        try:
            res = minimize(
                _penalty_objective_wrapper,
                x,
                args=(beta,),
                jac=_penalty_gradient_wrapper,
                method="L-BFGS-B",
                bounds=bounds,
                options={"maxiter": maxiter, "ftol": 1e-13, "gtol": 1e-11},
            )
            if res.x is None or not np.isfinite(res.fun):
                raise RuntimeError("penalty fail")
            x = res.x
            c = x[:2 * N].reshape(N, 2)
            r = x[2 * N:]
            c, r, s = _valid_lp_sum(c, r)
            if s > best_s:
                best_c, best_r, best_s = c, r, s
        except Exception:
            pass

    return best_c, best_r, best_s


def _center_obj(x):
    c = np.asarray(x, dtype=float).reshape(N, 2)
    c = np.clip(c, 0.0, 1.0)
    return -_valid_lp_sum(c)[2]


def _center_grad(x):
    c = np.asarray(x, dtype=float).reshape(N, 2)
    c = np.clip(c, 0.0, 1.0)
    g = _dual_gradient(c)
    return -g.ravel()


def _center_lbfgs(centers, radii, maxiter=80, jitter=0.0, seed=0):
    c0, r0, s0 = _valid_lp_sum(centers, radii)
    x = c0.ravel()

    if jitter > 0.0:
        rng = np.random.default_rng(seed)
        x = x + rng.normal(0.0, jitter, size=x.size)
        x = np.clip(x, 0.0, 1.0)
        c0 = x.reshape(N, 2)
        c0, r0, s0 = _valid_lp_sum(c0)

    best_c, best_r, best_s = c0, r0, s0
    bounds = [(0.0, 1.0)] * (2 * N)

    try:
        res = minimize(
            _center_obj,
            x,
            jac=_center_grad,
            method="L-BFGS-B",
            bounds=bounds,
            options={"maxiter": maxiter, "ftol": 1e-13, "gtol": 1e-10},
        )
        if res.x is not None:
            c = np.clip(res.x.reshape(N, 2), 0.0, 1.0)
            c, r, s = _valid_lp_sum(c, r0)
            if s > best_s:
                best_c, best_r, best_s = c, r, s
    except Exception:
        pass

    return best_c, best_r, best_s


def _micro_hill_climb(centers, radii, iters=900, seed=1):
    cur_c, cur_r, s_cur = _valid_lp_sum(centers, radii)
    best_c, best_r, s_best = cur_c, cur_r, s_cur
    rng = np.random.default_rng(seed)

    for it in range(iters):
        frac = float(it) / max(1, iters)
        step = 0.009 * (1.0 - 0.70 * frac) + 0.0008
        i = int(rng.integers(0, N))
        improved = False

        for _attempt in range(4):
            cand = cur_c.copy()
            cand[i, 0] += rng.normal(0.0, step)
            cand[i, 1] += rng.normal(0.0, step)
            cand = np.clip(cand, 0.0, 1.0)
            c2, r2, s2 = _valid_lp_sum(cand)
            if s2 > s_cur + 1e-12:
                cur_c, cur_r, s_cur = c2, r2, s2
                improved = True
                break

        if not improved and rng.random() < 0.18:
            j = int(rng.integers(0, N))
            cand = cur_c.copy()
            cand[i, 0] += rng.normal(0.0, step)
            cand[i, 1] += rng.normal(0.0, step)
            cand[j, 0] += rng.normal(0.0, step)
            cand[j, 1] += rng.normal(0.0, step)
            cand = np.clip(cand, 0.0, 1.0)
            c2, r2, s2 = _valid_lp_sum(cand)
            if s2 > s_cur + 1e-12:
                cur_c, cur_r, s_cur = c2, r2, s2
                improved = True

        if s_cur > s_best:
            best_c, best_r, s_best = cur_c, cur_r, s_cur

        if not improved and it % 100 == 99 and s_best - s_cur > 1e-6:
            cur_c, cur_r, s_cur = best_c, best_r, s_best

    return best_c, best_r, s_best


def _force_sweep(centers, radii, sweeps=10, seed=1):
    cur_c, cur_r, s_cur = _valid_lp_sum(centers, radii)
    best_c, best_r, s_best = cur_c, cur_r, s_cur
    rng = np.random.default_rng(seed)

    for _sweep in range(sweeps):
        G = _dual_gradient(cur_c)
        changed = False

        order = np.arange(N)
        rng.shuffle(order)

        for i in order:
            gnorm = float(np.linalg.norm(G[i]))
            if gnorm < 1e-10:
                continue
            direction = G[i] / gnorm

            for alpha in (0.012, 0.006, 0.02, 0.003, 0.0015):
                cand = cur_c.copy()
                cand[i, 0] = float(np.clip(cand[i, 0] + alpha * direction[0], 0.0, 1.0))
                cand[i, 1] = float(np.clip(cand[i, 1] + alpha * direction[1], 0.0, 1.0))
                c2, r2, s2 = _valid_lp_sum(cand)
                if s2 > s_cur + 1e-12:
                    cur_c, cur_r, s_cur = c2, r2, s2
                    changed = True
                    break

        if s_cur > s_best:
            best_c, best_r, s_best = cur_c, cur_r, s_cur

        if not changed:
            break

    return best_c, best_r, s_best


def _active_pair_fine(centers, radii, sweeps=3, w_tol=1e-10,
                       alphas=(0.0015, 0.0008, 0.0004, 0.0002, 0.0001, 5e-5)):
    cur_c, cur_r, s_cur = _valid_lp_sum(centers, radii)
    best_c, best_r, s_best = cur_c, cur_r, s_cur

    for _sweep in range(sweeps):
        w = _dual_weights(cur_c)
        pd = _pair_dist(cur_c)
        changed = False

        order = np.argsort(-w[:M_PAIR])
        for kk in order:
            k = int(kk)
            if w[k] <= w_tol:
                continue
            i = int(PAIR_I[k])
            j = int(PAIR_J[k])
            dval = float(pd[k])
            if dval <= 1e-12:
                continue
            ux = (cur_c[i, 0] - cur_c[j, 0]) / dval
            uy = (cur_c[i, 1] - cur_c[j, 1]) / dval

            for alpha in alphas:
                cand = cur_c.copy()
                cand[i, 0] = float(np.clip(cand[i, 0] + alpha * ux, 0.0, 1.0))
                cand[i, 1] = float(np.clip(cand[i, 1] + alpha * uy, 0.0, 1.0))
                cand[j, 0] = float(np.clip(cand[j, 0] - alpha * ux, 0.0, 1.0))
                cand[j, 1] = float(np.clip(cand[j, 1] - alpha * uy, 0.0, 1.0))
                c2, r2, s2 = _valid_lp_sum(cand)
                if s2 > s_cur + FINE_EPS:
                    cur_c, cur_r, s_cur = c2, r2, s2
                    changed = True
                    break

        if s_cur > s_best:
            best_c, best_r, s_best = cur_c, cur_r, s_cur

        if not changed:
            break

    return best_c, best_r, s_best


def _active_boundary_fine(centers, radii, sweeps=2, w_tol=1e-10,
                          alphas=(0.0015, 0.0008, 0.0004, 0.0002, 0.0001, 5e-5)):
    cur_c, cur_r, s_cur = _valid_lp_sum(centers, radii)
    best_c, best_r, s_best = cur_c, cur_r, s_cur

    for _sweep in range(sweeps):
        w = _dual_weights(cur_c)
        changed = False

        for i in range(N):
            base = M_PAIR + 4 * i
            dirs = []
            if w[base] > w_tol:
                dirs.append((1.0, 0.0))
            if w[base + 1] > w_tol:
                dirs.append((-1.0, 0.0))
            if w[base + 2] > w_tol:
                dirs.append((0.0, 1.0))
            if w[base + 3] > w_tol:
                dirs.append((0.0, -1.0))

            for dx, dy in dirs:
                for alpha in alphas:
                    cand = cur_c.copy()
                    cand[i, 0] = float(np.clip(cand[i, 0] + alpha * dx, 0.0, 1.0))
                    cand[i, 1] = float(np.clip(cand[i, 1] + alpha * dy, 0.0, 1.0))
                    c2, r2, s2 = _valid_lp_sum(cand)
                    if s2 > s_cur + FINE_EPS:
                        cur_c, cur_r, s_cur = c2, r2, s2
                        changed = True
                        break

        if s_cur > s_best:
            best_c, best_r, s_best = cur_c, cur_r, s_cur

        if not changed:
            break

    return best_c, best_r, s_best


def _tangency_snap(centers, radii):
    cur_c, cur_r, s_cur = _valid_lp_sum(centers, radii)
    best_c, best_r, s_best = cur_c, cur_r, s_cur

    for i in range(N):
        r = float(cur_r[i])
        if r <= 1e-15:
            continue

        candidates = [
            (r, cur_c[i, 1]),
            (1.0 - r, cur_c[i, 1]),
            (cur_c[i, 0], r),
            (cur_c[i, 0], 1.0 - r),
            (r, r),
            (1.0 - r, r),
            (r, 1.0 - r),
            (1.0 - r, 1.0 - r),
        ]

        for x, y in candidates:
            cand = cur_c.copy()
            cand[i, 0] = float(np.clip(x, 0.0, 1.0))
            cand[i, 1] = float(np.clip(y, 0.0, 1.0))
            c2, r2, s2 = _valid_lp_sum(cand)
            if s2 > s_cur + FINE_EPS:
                cur_c, cur_r, s_cur = c2, r2, s2
            if s2 > s_best + FINE_EPS:
                best_c, best_r, s_best = c2, r2, s2

    return best_c, best_r, s_best


def _fine_grid_search(centers, radii, steps=(1e-3, 5e-4, 1e-4, 5e-5, 1e-5), max_rounds=2):
    cur_c, cur_r, s_cur = _valid_lp_sum(centers, radii)
    best_c, best_r, s_best = cur_c, cur_r, s_cur

    offsets = [
        (1, 0), (-1, 0), (0, 1), (0, -1),
        (1, 1), (-1, 1), (1, -1), (-1, -1),
    ]

    for step in steps:
        for _round in range(max_rounds):
            improved = False
            for i in range(N):
                best_local_c = cur_c
                best_local_r = cur_r
                best_local_s = s_cur

                for dx, dy in offsets:
                    cand = cur_c.copy()
                    cand[i, 0] = float(np.clip(cur_c[i, 0] + dx * step, 0.0, 1.0))
                    cand[i, 1] = float(np.clip(cur_c[i, 1] + dy * step, 0.0, 1.0))
                    c2, r2, s2 = _valid_lp_sum(cand)
                    if s2 > best_local_s + FINE_EPS:
                        best_local_c = cand
                        best_local_r = r2
                        best_local_s = s2

                if best_local_s > s_cur + FINE_EPS:
                    cur_c, cur_r, s_cur = best_local_c, best_local_r, best_local_s
                    improved = True

            if s_cur > s_best:
                best_c, best_r, s_best = cur_c, cur_r, s_cur

            if not improved:
                break

    return best_c, best_r, s_best


def _micro_random_fine(centers, radii, iters=1600, seed=1):
    cur_c, cur_r, s_cur = _valid_lp_sum(centers, radii)
    best_c, best_r, s_best = cur_c, cur_r, s_cur
    rng = np.random.default_rng(seed)

    for it in range(iters):
        frac = float(it) / max(1, iters)
        step = 8.0e-5 * (1.0 - 0.55 * frac) + 1.5e-5
        i = int(rng.integers(0, N))
        improved = False

        for _ in range(3):
            cand = cur_c.copy()
            cand[i, 0] += rng.normal(0.0, step)
            cand[i, 1] += rng.normal(0.0, step)
            cand = np.clip(cand, 0.0, 1.0)
            c2, r2, s2 = _valid_lp_sum(cand)
            if s2 > s_cur + FINE_EPS:
                cur_c, cur_r, s_cur = c2, r2, s2
                improved = True
                break

        if not improved and rng.random() < 0.32:
            j = int(rng.integers(0, N))
            cand = cur_c.copy()
            cand[i, 0] += rng.normal(0.0, step)
            cand[i, 1] += rng.normal(0.0, step)
            cand[j, 0] += rng.normal(0.0, step)
            cand[j, 1] += rng.normal(0.0, step)
            cand = np.clip(cand, 0.0, 1.0)
            c2, r2, s2 = _valid_lp_sum(cand)
            if s2 > s_cur + FINE_EPS:
                cur_c, cur_r, s_cur = c2, r2, s2
                improved = True

        if s_cur > s_best:
            best_c, best_r, s_best = cur_c, cur_r, s_cur

        if not improved and it % 120 == 119 and s_best - s_cur > 1e-7:
            cur_c, cur_r, s_cur = best_c, best_r, s_best

    return best_c, best_r, s_best


def _separate_points(centers, min_dist=0.032, iters=22):
    c = np.asarray(centers, dtype=float).copy()
    for _ in range(iters):
        moved = False
        for i in range(N):
            for j in range(i):
                dx = c[i, 0] - c[j, 0]
                dy = c[i, 1] - c[j, 1]
                dist = sqrt(dx * dx + dy * dy)
                if dist < min_dist:
                    if dist < 1e-12:
                        dx = 0.01 * ((i % 3) + 1.0)
                        dy = 0.01 * ((j % 2) + 1.0)
                        dist = sqrt(dx * dx + dy * dy)
                    push = 0.5 * (min_dist - dist)
                    ux = dx / dist
                    uy = dy / dist
                    c[i, 0] += ux * push
                    c[i, 1] += uy * push
                    c[j, 0] -= ux * push
                    c[j, 1] -= uy * push
                    moved = True
        c = np.clip(c, 0.02, 0.98)
        if not moved:
            break
    return c


def _make_grid_start(seed=0):
    rng = np.random.default_rng(seed)
    base = [0.1, 0.3, 0.5, 0.7, 0.9]
    pts = []
    for y in base:
        for x in base:
            if abs(x - 0.5) < 1e-12 and abs(y - 0.5) < 1e-12:
                continue
            pts.append([x, y])
    pts.append([0.44, 0.52])
    pts.append([0.56, 0.48])
    c = np.array(pts, dtype=float)
    c = c + rng.normal(0.0, 0.004, size=c.shape)
    return np.clip(c, 0.02, 0.98)


def _make_hex_like(seed, rows):
    rng = np.random.default_rng(seed)
    pts = []
    y0, y1 = 0.08, 0.92
    m = len(rows)
    for k, cnt in enumerate(rows):
        y = y0 + (y1 - y0) * k / max(1, m - 1)
        if cnt == 5:
            xs = np.array([0.10, 0.30, 0.50, 0.70, 0.90], dtype=float)
        elif cnt == 4:
            xs = np.array([0.20, 0.40, 0.60, 0.80], dtype=float)
        elif cnt == 3:
            xs = np.array([0.20, 0.50, 0.80], dtype=float)
        elif cnt == 6:
            xs = np.linspace(0.07, 0.93, 6)
        elif cnt == 2:
            xs = np.array([0.30, 0.70], dtype=float)
        elif cnt == 1:
            xs = np.array([0.5], dtype=float)
        else:
            xs = np.linspace(0.1, 0.9, max(1, cnt))
        for x in xs:
            pts.append([x, y])
    c = np.array(pts[:N], dtype=float)
    c = c + rng.normal(0.0, 0.0035, size=c.shape)
    return np.clip(c, 0.02, 0.98)


def _make_staggered_row_start(seed, counts, row_radii=None, jitter=0.004):
    rng = np.random.default_rng(seed)
    counts = [int(max(1, int(cnt))) for cnt in counts]
    total = sum(counts)
    if total != N:
        # Remove from the end until N, but if this happens, use a generic fallback.
        pts = []
        m = len(counts)
        for k, cnt in enumerate(counts):
            y = 0.1 + 0.8 * k / max(1, m - 1)
            xs = np.linspace(0.1, 0.9, cnt)
            for x in xs:
                pts.append([x, y])
        c = np.array(pts[:N], dtype=float)
        c = c + rng.normal(0.0, jitter, size=c.shape)
        return np.clip(c, 0.02, 0.98)

    if row_radii is None:
        row_radii = [0.5 / float(cnt) if cnt > 0 else 0.0 for cnt in counts]

    a = row_radii[0]
    y = [0.0] * len(counts)
    gap = []
    m = len(counts)
    if m == 6:
        y[0] = a
        for idx in range(5):
            r1 = row_radii[idx]
            r2 = row_radii[idx + 1]
            g = 1.45 * sqrt(max(r1 * r2, 1e-12)) + 0.35 * max(abs(r1 - r2), 0.0)
            gap.append(g)
        total_gap = 2 * gap[0] + 2 * gap[1] + gap[2]
        available = max(1e-12, 1.0 - 2.0 * a)
        scale = available / max(1e-12, total_gap)
        for idx in range(5):
            gap[idx] *= scale
        y[1] = y[0] + gap[0]
        y[2] = y[1] + gap[1]
        y[3] = y[2] + gap[2]
        y[4] = 1.0 - y[2]
        y[5] = 1.0 - y[1]
    else:
        for k in range(m):
            y[k] = 0.08 + 0.84 * k / max(1, m - 1)

    pts = []
    for row_idx, cnt in enumerate(counts):
        r = row_radii[row_idx]
        if cnt == 1:
            xs = [0.5]
        else:
            xs = [r + i * 2.0 * r for i in range(cnt)]
            if xs[-1] > 1.0 - r:
                span = max(1e-12, (1.0 - 2.0 * r) / max(1, cnt - 1))
                xs = [r + i * span for i in range(cnt)]
        for x in xs:
            pts.append([x, y[row_idx]])

    c = np.array(pts[:N], dtype=float)
    c = c + rng.normal(0.0, jitter, size=c.shape)
    return np.clip(c, 0.02, 0.98)


def _make_random_start(seed, boundary_bias=0.30):
    rng = np.random.default_rng(seed)
    c = np.empty((N, 2), dtype=float)
    for i in range(N):
        if rng.random() < boundary_bias:
            side = int(rng.integers(0, 4))
            t = rng.uniform(0.08, 0.92)
            off = rng.uniform(0.04, 0.22)
            if side == 0:
                c[i, 0] = t
                c[i, 1] = off
            elif side == 1:
                c[i, 0] = 1.0 - off
                c[i, 1] = t
            elif side == 2:
                c[i, 0] = t
                c[i, 1] = 1.0 - off
            else:
                c[i, 0] = off
                c[i, 1] = t
        else:
            c[i, 0] = rng.uniform(0.05, 0.95)
            c[i, 1] = rng.uniform(0.05, 0.95)
    c = c + rng.normal(0.0, 0.004, size=c.shape)
    return np.clip(c, 0.02, 0.98)


def _inner_lp_step(centers, delta=0.01, current_r=None):
    c0 = np.clip(np.asarray(centers, dtype=float), 0.0, 1.0)
    pd = _pair_dist(c0)

    nvar = 3 * N
    obj = np.zeros(nvar, dtype=float)
    obj[2 * N:] = -1.0

    A = np.zeros((M_CONST, nvar), dtype=float)
    b = np.empty(M_CONST, dtype=float)

    for k in range(M_PAIR):
        i = int(PAIR_I[k])
        j = int(PAIR_J[k])
        dval = float(pd[k])

        if dval > 1e-12:
            dx = c0[i, 0] - c0[j, 0]
            dy = c0[i, 1] - c0[j, 1]
            ux = dx / dval
            uy = dy / dval
        else:
            ux = 1.0 if (i < j) else -1.0
            uy = 0.0

        A[k, i * 2] = -ux
        A[k, i * 2 + 1] = -uy
        A[k, j * 2] = ux
        A[k, j * 2 + 1] = uy
        A[k, 2 * N + i] = 1.0
        A[k, 2 * N + j] = 1.0
        b[k] = dval + VALID_TOL

    idx = np.arange(N, dtype=int)
    cols_x = idx * 2
    cols_y = idx * 2 + 1

    rows = M_PAIR + 4 * idx
    A[rows, cols_x] = -1.0
    A[rows, 2 * N + idx] = 1.0
    b[rows] = c0[:, 0] + VALID_TOL

    rows = M_PAIR + 4 * idx + 1
    A[rows, cols_x] = 1.0
    A[rows, 2 * N + idx] = 1.0
    b[rows] = 1.0 - c0[:, 0] + VALID_TOL

    rows = M_PAIR + 4 * idx + 2
    A[rows, cols_y] = -1.0
    A[rows, 2 * N + idx] = 1.0
    b[rows] = c0[:, 1] + VALID_TOL

    rows = M_PAIR + 4 * idx + 3
    A[rows, cols_y] = 1.0
    A[rows, 2 * N + idx] = 1.0
    b[rows] = 1.0 - c0[:, 1] + VALID_TOL

    bounds = []
    for i in range(N):
        lx = max(-c0[i, 0], -delta)
        ux = min(1.0 - c0[i, 0], delta)
        if lx > ux:
            lx = ux = 0.0

        ly = max(-c0[i, 1], -delta)
        uy = min(1.0 - c0[i, 1], delta)
        if ly > uy:
            ly = uy = 0.0

        bounds.append((lx, ux))
        bounds.append((ly, uy))

    for _i in range(N):
        bounds.append((0.0, 0.5))

    try:
        res = linprog(
            obj,
            A_ub=A,
            b_ub=b,
            bounds=bounds,
            method="highs",
            options=_hiGHS_options(),
        )
        if res.success and res.x is not None:
            dc = res.x[:2 * N].reshape(N, 2)
            r = res.x[2 * N:]
            c = c0 + dc
            c = np.clip(c, 0.0, 1.0)
            r = np.clip(r, 0.0, 0.5)
            return _valid_lp_sum(c, r)
    except Exception:
        pass

    if current_r is None:
        return _valid_lp_sum(c0)
    return c0, np.asarray(current_r, dtype=float), float(np.sum(current_r))


def _inner_lp_polish(centers, radii=None,
                     deltas=(0.10, 0.05, 0.02, 0.01, 0.005, 0.002, 0.001,
                             5e-4, 2e-4, 1e-4, 5e-5, 2e-5),
                     max_rounds=5, fine_rounds=8):
    cur_c, cur_r, s_cur = _valid_lp_sum(centers, radii)
    best_c, best_r, best_s = cur_c, cur_r, s_cur

    for delta in deltas:
        for _round in range(max_rounds):
            c2, r2, s2 = _inner_lp_step(cur_c, delta=delta, current_r=cur_r)
            if s2 > s_cur + 1e-14:
                cur_c, cur_r, s_cur = c2, r2, s2
                if s_cur > best_s + 1e-15:
                    best_c, best_r, best_s = c2, r2, s2
            else:
                break

    for delta in (1e-4, 5e-5, 2e-5, 1e-5, 5e-6, 2e-6, 1e-6, 5e-7):
        for _round in range(fine_rounds):
            c2, r2, s2 = _inner_lp_step(best_c, delta=delta, current_r=best_r)
            if s2 > best_s + 1e-15:
                best_c, best_r, best_s = c2, r2, s2
            else:
                break

    return best_c, best_r, best_s


def _local_linear_step(centers, radii, eps):
    c = np.clip(np.asarray(centers, dtype=float), 0.0, 1.0)
    r = _lp_radii(c, slack=0.0)
    c, r = _make_feasible(c, r, allow=VALID_TOL)
    s0 = float(np.sum(r))

    pd = _pair_dist(c)
    sd = _side_dist(c)

    slacks = np.empty(M_CONST, dtype=float)
    slacks[:M_PAIR] = pd - r[PAIR_I] - r[PAIR_J]
    slacks[M_PAIR:] = sd - np.repeat(r, 4)
    slacks = np.maximum(slacks, 0.0) + VALID_TOL

    A = np.zeros((M_CONST, NV), dtype=float)

    for k in range(M_PAIR):
        i = int(PAIR_I[k])
        j = int(PAIR_J[k])
        dval = float(pd[k])
        if dval > 1e-12:
            dx = c[i, 0] - c[j, 0]
            dy = c[i, 1] - c[j, 1]
            ux = dx / dval
            uy = dy / dval
        else:
            ux = 1.0
            uy = 0.0

        A[k, i * 2] += -ux
        A[k, i * 2 + 1] += -uy
        A[k, j * 2] += ux
        A[k, j * 2 + 1] += uy
        A[k, 2 * N + i] += 1.0
        A[k, 2 * N + j] += 1.0

    idx = np.arange(N, dtype=int)
    cols_x = idx * 2
    cols_y = idx * 2 + 1
    cols_r = 2 * N + idx

    rows = M_PAIR + 4 * idx
    A[rows, cols_x] += -1.0
    A[rows, cols_r] += 1.0

    rows = M_PAIR + 4 * idx + 1
    A[rows, cols_x] += 1.0
    A[rows, cols_r] += 1.0

    rows = M_PAIR + 4 * idx + 2
    A[rows, cols_y] += -1.0
    A[rows, cols_r] += 1.0

    rows = M_PAIR + 4 * idx + 3
    A[rows, cols_y] += 1.0
    A[rows, cols_r] += 1.0

    obj = np.zeros(NV, dtype=float)
    obj[2 * N:] = -1.0

    bounds = []
    for i in range(N):
        bounds.append((max(-eps, -c[i, 0]), min(eps, 1.0 - c[i, 0])))
        bounds.append((max(-eps, -c[i, 1]), min(eps, 1.0 - c[i, 1])))
    for _i in range(N):
        bounds.append((-eps, eps))

    try:
        res = linprog(
            obj,
            A_ub=A,
            b_ub=slacks,
            bounds=bounds,
            method="highs",
            options=_hiGHS_options(),
        )
        if res.success and res.x is not None:
            dc = res.x[:2 * N].reshape(N, 2)

            best_c, best_r, best_s = c, r, s0
            for alpha in (1.0, 0.75, 0.5, 0.25, 0.1, 0.05, 0.01, 0.005):
                cand = c + alpha * dc
                cand = np.clip(cand, 0.0, 1.0)
                c2, r2, s2 = _valid_lp_sum(cand)
                if s2 > best_s + 1e-15:
                    best_c, best_r, best_s = c2, r2, s2
            return best_c, best_r, best_s
    except Exception:
        pass

    return c, r, s0


def _local_linear_polish(centers, radii=None,
                         epsilons=(2e-3, 1e-3, 5e-4, 2e-4, 1e-4, 5e-5,
                                   2e-5, 1e-5, 5e-6, 2e-6, 1e-6, 5e-7),
                         max_rounds=6):
    cur_c, cur_r, s_cur = _valid_lp_sum(centers, radii)
    best_c, best_r, best_s = cur_c, cur_r, s_cur

    for eps in epsilons:
        for _round in range(max_rounds):
            c2, r2, s2 = _local_linear_step(cur_c, cur_r, eps)
            if s2 > s_cur + 1e-15:
                cur_c, cur_r, s_cur = c2, r2, s2
                if s_cur > best_s + 1e-16:
                    best_c, best_r, best_s = c2, r2, s2
            else:
                break

    for eps in (1e-5, 5e-6, 2e-6, 1e-6, 5e-7, 2e-7, 1e-7, 5e-8):
        for _round in range(8):
            c2, r2, s2 = _local_linear_step(best_c, best_r, eps)
            if s2 > best_s + 1e-16:
                best_c, best_r, best_s = c2, r2, s2
            else:
                break

    return best_c, best_r, best_s


def _gradient_line_polish(centers, radii, rounds=3, alphas=None):
    if alphas is None:
        alphas = (0.020, 0.014, 0.010, 0.007, 0.0045, 0.003, 0.0018, 0.0010, 5e-4, 2.5e-4)

    cur_c, cur_r, s_cur = _valid_lp_sum(centers, radii)
    best_c, best_r, s_best = cur_c, cur_r, s_cur

    for _ in range(rounds):
        G = _dual_gradient(cur_c)
        gnorm = float(np.linalg.norm(G))
        if not np.isfinite(gnorm) or gnorm <= 1e-12:
            break

        direction = G / gnorm
        changed = False

        for alpha in alphas:
            cand = cur_c + alpha * direction
            cand = np.clip(cand, 0.0, 1.0)
            c2, r2, s2 = _valid_lp_sum(cand)
            if s2 > s_cur + FINE_EPS:
                cur_c, cur_r, s_cur = c2, r2, s2
                changed = True
                break

        if s_cur > s_best:
            best_c, best_r, s_best = cur_c, cur_r, s_cur

        if not changed:
            break

    return best_c, best_r, s_best


def _active_constraint_micro_polish(centers, radii, max_sweeps=6):
    cur_c, cur_r, s_cur = _valid_lp_sum(centers, radii)
    best_c, best_r, s_best = cur_c, cur_r, s_cur

    for _ in range(max_sweeps):
        pd = _pair_dist(cur_c)
        sd = _side_dist(cur_c)
        pair_slack = pd - cur_r[PAIR_I] - cur_r[PAIR_J]
        bound_slack = sd.reshape(N, 4) - cur_r[:, None]

        changed = False

        # Try pushing apart near-active pairs.
        for k in range(M_PAIR):
            if pair_slack[k] > 2e-4:
                continue
            i = int(PAIR_I[k])
            j = int(PAIR_J[k])
            dx = cur_c[i, 0] - cur_c[j, 0]
            dy = cur_c[i, 1] - cur_c[j, 1]
            dval = float(pd[k])
            if dval <= 1e-12:
                dx, dy, dval = 1.0, 0.0, 1.0
            ux = dx / dval
            uy = dy / dval

            for alpha in (2e-4, 1e-4, 5e-5, 2e-5, 1e-5):
                cand = cur_c.copy()
                cand[i, 0] = float(np.clip(cand[i, 0] + alpha * ux, 0.0, 1.0))
                cand[i, 1] = float(np.clip(cand[i, 1] + alpha * uy, 0.0, 1.0))
                cand[j, 0] = float(np.clip(cand[j, 0] - alpha * ux, 0.0, 1.0))
                cand[j, 1] = float(np.clip(cand[j, 1] - alpha * uy, 0.0, 1.0))
                c2, r2, s2 = _valid_lp_sum(cand)
                if s2 > s_cur + FINE_EPS:
                    cur_c, cur_r, s_cur = c2, r2, s2
                    changed = True
                    break

        # Try pushing away near-active boundaries.
        for i in range(N):
            base = np.array([cur_c[i, 0], 1.0 - cur_c[i, 0], cur_c[i, 1], 1.0 - cur_c[i, 1]])
            sl = base - cur_r[i]
            for side, slack in enumerate(sl):
                if slack > 2e-4:
                    continue
                dx = 0.0
                dy = 0.0
                if side == 0:
                    dx = 1.0
                elif side == 1:
                    dx = -1.0
                elif side == 2:
                    dy = 1.0
                else:
                    dy = -1.0
                for alpha in (2e-4, 1e-4, 5e-5, 2e-5, 1e-5):
                    cand = cur_c.copy()
                    cand[i, 0] = float(np.clip(cand[i, 0] + alpha * dx, 0.0, 1.0))
                    cand[i, 1] = float(np.clip(cand[i, 1] + alpha * dy, 0.0, 1.0))
                    c2, r2, s2 = _valid_lp_sum(cand)
                    if s2 > s_cur + FINE_EPS:
                        cur_c, cur_r, s_cur = c2, r2, s2
                        changed = True
                        break

        if s_cur > s_best:
            best_c, best_r, s_best = cur_c, cur_r, s_cur
        if not changed:
            break

    return best_c, best_r, s_best


def _improve_candidate(centers, seed, heavy=False):
    c = _separate_points(centers, min_dist=0.032, iters=18)
    c, r, s = _valid_lp_sum(c)
    best_c, best_r, best_s = c, r, s

    c, r, s = _inner_lp_polish(
        c, r,
        deltas=(0.08, 0.03, 0.012, 0.005, 0.002, 0.001, 5e-4, 2e-4),
        max_rounds=4,
        fine_rounds=6,
    )
    if s > best_s:
        best_c, best_r, best_s = c, r, s

    c, r, s = _slsqp_polish(c, r, maxiter=220 if not heavy else 310)
    if s > best_s:
        best_c, best_r, best_s = c, r, s

    c, r, s = _inner_lp_polish(
        c, r,
        deltas=(0.04, 0.015, 0.006, 0.002, 0.001),
        max_rounds=3,
        fine_rounds=5,
    )
    if s > best_s:
        best_c, best_r, best_s = c, r, s

    c, r, s = _penalty_polish(
        c, r,
        betas=[40.0, 250.0, 1200.0, 6000.0],
        maxiter=170 if not heavy else 230,
    )
    if s > best_s:
        best_c, best_r, best_s = c, r, s

    c, r, s = _inner_lp_polish(
        c, r,
        deltas=(0.02, 0.008, 0.003, 0.001, 5e-4, 2e-4),
        max_rounds=4,
        fine_rounds=6,
    )
    if s > best_s:
        best_c, best_r, best_s = c, r, s

    c, r, s = _slsqp_polish(c, r, maxiter=280 if not heavy else 400)
    if s > best_s:
        best_c, best_r, best_s = c, r, s

    c, r, s = _force_sweep(c, r, sweeps=8 if not heavy else 16, seed=seed)
    if s > best_s:
        best_c, best_r, best_s = c, r, s

    c, r, s = _slsqp_polish(c, r, maxiter=280 if not heavy else 410)
    if s > best_s:
        best_c, best_r, best_s = c, r, s

    c, r, s = _active_constraint_micro_polish(c, r, max_sweeps=4)
    if s > best_s:
        best_c, best_r, best_s = c, r, s

    if heavy:
        c, r, s = _center_lbfgs(c, r, maxiter=80, jitter=0.0035, seed=seed + 21)
        if s > best_s:
            best_c, best_r, best_s = c, r, s

        c, r, s = _micro_hill_climb(c, r, iters=750, seed=seed + 7)
        if s > best_s:
            best_c, best_r, best_s = c, r, s

        c, r, s = _active_pair_fine(c, r, sweeps=3)
        if s > best_s:
            best_c, best_r, best_s = c, r, s

        c, r, s = _active_boundary_fine(c, r, sweeps=2)
        if s > best_s:
            best_c, best_r, best_s = c, r, s

        c, r, s = _tangency_snap(c, r)
        if s > best_s:
            best_c, best_r, best_s = c, r, s

        c, r, s = _penalty_polish(
            c, r,
            betas=[150.0, 800.0, 4000.0, 18000.0],
            maxiter=230,
        )
        if s > best_s:
            best_c, best_r, best_s = c, r, s

        c, r, s = _slsqp_polish(c, r, maxiter=430)
        if s > best_s:
            best_c, best_r, best_s = c, r, s

        c, r, s = _inner_lp_polish(
            c, r,
            deltas=(0.01, 0.004, 0.0015, 0.0006, 0.00025, 0.0001),
            max_rounds=5,
            fine_rounds=8,
        )
        if s > best_s:
            best_c, best_r, best_s = c, r, s

    return best_c, best_r, best_s


def _basin_hop(centers, radii, sigmas=(0.004, 0.008, 0.014), seed=1):
    best_c, best_r, best_s = _valid_lp_sum(centers, radii)
    rng = np.random.default_rng(seed)

    for idx, sig in enumerate(sigmas):
        for rep in range(2):
            c = best_c + rng.normal(0.0, sig, size=best_c.shape)
            c = np.clip(c, 0.0, 1.0)
            c, r, s = _valid_lp_sum(c, best_r)
            if s > best_s:
                best_c, best_r, best_s = c, r, s

            c, r, s = _inner_lp_polish(
                c, r,
                deltas=(0.03, 0.012, 0.004, 0.0015),
                max_rounds=3,
                fine_rounds=5,
            )
            if s > best_s:
                best_c, best_r, best_s = c, r, s

            c, r, s = _slsqp_polish(c, r, maxiter=120, jitter=0.0, seed=seed + 10 * idx + rep)
            if s > best_s:
                best_c, best_r, best_s = c, r, s

            c, r, s = _penalty_polish(c, r, betas=[100.0, 700.0, 4000.0], maxiter=140)
            if s > best_s:
                best_c, best_r, best_s = c, r, s

            c, r, s = _slsqp_polish(c, r, maxiter=140, jitter=0.0, seed=seed + 20 * idx + rep)
            if s > best_s:
                best_c, best_r, best_s = c, r, s

            c, r, s = _force_sweep(c, r, sweeps=7, seed=seed + 30 * idx + rep)
            if s > best_s:
                best_c, best_r, best_s = c, r, s

    return best_c, best_r, best_s


def _final_directed_grind(centers, radii, seed=0):
    best_c, best_r, best_s = _valid_lp_sum(centers, radii)

    c, r, s = _inner_lp_polish(
        best_c, best_r,
        deltas=(0.02, 0.008, 0.003, 0.0012, 0.0005, 0.0002, 0.0001),
        max_rounds=5,
        fine_rounds=8,
    )
    if s > best_s:
        best_c, best_r, best_s = c, r, s

    c, r, s = _slsqp_polish(best_c, best_r, maxiter=420, jitter=0.004, seed=seed + 1)
    if s > best_s:
        best_c, best_r, best_s = c, r, s

    c, r, s = _penalty_polish(
        best_c, best_r,
        betas=[100.0, 700.0, 4000.0, 20000.0],
        maxiter=220,
    )
    if s > best_s:
        best_c, best_r, best_s = c, r, s

    c, r, s = _inner_lp_polish(
        best_c, best_r,
        deltas=(0.008, 0.003, 0.001, 0.0004, 0.00015),
        max_rounds=5,
        fine_rounds=8,
    )
    if s > best_s:
        best_c, best_r, best_s = c, r, s

    c, r, s = _slsqp_polish(best_c, best_r, maxiter=450, jitter=0.003, seed=seed + 3)
    if s > best_s:
        best_c, best_r, best_s = c, r, s

    c, r, s = _micro_random_fine(best_c, best_r, iters=1700, seed=seed + 5)
    if s > best_s:
        best_c, best_r, best_s = c, r, s

    c, r, s = _active_pair_fine(best_c, best_r, sweeps=4)
    if s > best_s:
        best_c, best_r, best_s = c, r, s

    c, r, s = _active_boundary_fine(best_c, best_r, sweeps=3)
    if s > best_s:
        best_c, best_r, best_s = c, r, s

    c, r, s = _tangency_snap(best_c, best_r)
    if s > best_s:
        best_c, best_r, best_s = c, r, s

    c, r, s = _fine_grid_search(
        best_c, best_r,
        steps=(5e-4, 1e-4, 5e-5, 1e-5),
        max_rounds=2,
    )
    if s > best_s:
        best_c, best_r, best_s = c, r, s

    c, r, s = _active_constraint_micro_polish(best_c, best_r, max_sweeps=5)
    if s > best_s:
        best_c, best_r, best_s = c, r, s

    c, r, s = _inner_lp_polish(
        best_c, best_r,
        deltas=(0.004, 0.0015, 0.0005, 0.00018, 0.00008),
        max_rounds=6,
        fine_rounds=10,
    )
    if s > best_s:
        best_c, best_r, best_s = c, r, s

    c, r, s = _slsqp_polish(best_c, best_r, maxiter=390, jitter=0.0025, seed=seed + 7)
    if s > best_s:
        best_c, best_r, best_s = c, r, s

    c, r, s = _micro_random_fine(best_c, best_r, iters=1300, seed=seed + 9)
    if s > best_s:
        best_c, best_r, best_s = c, r, s

    c, r, s = _force_sweep(best_c, best_r, sweeps=14, seed=seed + 11)
    if s > best_s:
        best_c, best_r, best_s = c, r, s

    c, r, s = _active_pair_fine(best_c, best_r, sweeps=3)
    if s > best_s:
        best_c, best_r, best_s = c, r, s

    c, r, s = _tangency_snap(best_c, best_r)
    if s > best_s:
        best_c, best_r, best_s = c, r, s

    c, r, s = _fine_grid_search(
        best_c, best_r,
        steps=(1e-4, 5e-5, 1e-5),
        max_rounds=2,
    )
    if s > best_s:
        best_c, best_r, best_s = c, r, s

    c, r, s = _inner_lp_polish(
        best_c, best_r,
        deltas=(0.0012, 0.0004, 0.00012, 5e-5, 2e-5, 8e-6),
        max_rounds=8,
        fine_rounds=12,
    )
    if s > best_s:
        best_c, best_r, best_s = c, r, s

    c, r, s = _local_linear_polish(
        best_c, best_r,
        epsilons=(2e-3, 1e-3, 5e-4, 2e-4, 1e-4, 5e-5,
                  2e-5, 1e-5, 5e-6, 2e-6, 1e-6, 5e-7),
        max_rounds=7,
    )
    if s > best_s:
        best_c, best_r, best_s = c, r, s

    c, r, s = _slsqp_polish(best_c, best_r, maxiter=450, jitter=0.002, seed=seed + 13)
    if s > best_s:
        best_c, best_r, best_s = c, r, s

    c, r, s = _local_linear_polish(
        best_c, best_r,
        epsilons=(5e-4, 2e-4, 1e-4, 5e-5, 2e-5, 1e-5,
                  5e-6, 2e-6, 1e-6, 5e-7, 2e-7, 1e-7),
        max_rounds=8,
    )
    if s > best_s:
        best_c, best_r, best_s = c, r, s

    return best_c, best_r, best_s


def _final_radii_polish(centers, radii=None):
    centers = np.clip(np.asarray(centers, dtype=float), 0.0, 1.0)
    if radii is None:
        radii = _lp_radii(centers, slack=0.0)
    else:
        centers, radii = _make_feasible(centers, radii, allow=VALID_TOL)
        radii = _lp_radii(centers, slack=0.0)

    centers, radii = _make_feasible(centers, radii, allow=VALID_TOL)

    deltas = (
        1e-4, 5e-5, 2e-5, 1e-5, 5e-6,
        2e-6, 1e-6, 5e-7, 2e-7, 1e-7,
        5e-8, 2e-8, 1e-8, 5e-9, 1e-9,
        5e-10, 1e-10, 5e-11, 1e-11, 5e-12,
        1e-12, 5e-13, 1e-13, 5e-14, 1e-14,
        5e-15, 1e-15, 5e-16, 1e-16, 5e-17, 1e-17
    )

    for _ in range(6):
        for i in range(N):
            for delta in deltas:
                if delta <= 0.0:
                    continue
                cand = radii.copy()
                cand[i] = min(0.5, cand[i] + delta)
                if _max_violation(centers, cand) <= VALID_TOL:
                    radii = cand
                    break

    centers, radii = _make_feasible(centers, radii, allow=VALID_TOL)
    return centers, radii


def run_packing():
    starts = []

    # Correct 26-circle symmetric 6-row basins.
    starts.append(_make_staggered_row_start(211, [5, 5, 4, 4, 5, 5], jitter=0.0032))
    starts.append(_make_staggered_row_start(212, [4, 5, 4, 4, 5, 4], jitter=0.0032))
    starts.append(_make_staggered_row_start(213, [5, 4, 4, 4, 4, 5], jitter=0.0032))
    starts.append(_make_staggered_row_start(214, [5, 3, 5, 5, 3, 5], jitter=0.0032))
    starts.append(_make_staggered_row_start(215, [3, 5, 5, 5, 5, 3], jitter=0.0032))
    starts.append(_make_staggered_row_start(216, [5, 5, 3, 3, 5, 5], jitter=0.0032))
    starts.append(_make_staggered_row_start(217, [4, 4, 5, 5, 4, 4], jitter=0.0032))
    starts.append(_make_staggered_row_start(218, [3, 4, 6, 6, 4, 3], jitter=0.0032))
    starts.append(_make_staggered_row_start(219, [4, 3, 6, 6, 3, 4], jitter=0.0032))
    starts.append(_make_staggered_row_start(220, [5, 5, 5, 5, 5, 1], jitter=0.0032))
    starts.append(_make_staggered_row_start(221, [5, 5, 5, 5, 4, 2], jitter=0.0032))
    starts.append(_make_staggered_row_start(222, [5, 5, 5, 5, 3, 3], jitter=0.0032))
    starts.append(_make_staggered_row_start(223, [6, 4, 5, 5, 4, 6], jitter=0.0032))
    starts.append(_make_staggered_row_start(224, [5, 5, 5, 4, 4, 3], jitter=0.0032))
    starts.append(_make_staggered_row_start(225, [4, 4, 5, 5, 4, 4],
                                            row_radii=[0.112, 0.112, 0.096, 0.096, 0.112, 0.112],
                                            jitter=0.0028))
    starts.append(_make_staggered_row_start(226, [5, 5, 4, 4, 5, 5],
                                            row_radii=[0.096, 0.096, 0.116, 0.116, 0.096, 0.096],
                                            jitter=0.0028))

    # Old useful hex/grid starts.
    starts.append(_make_hex_like(311, [5, 4, 5, 5, 4, 3]))
    starts.append(_make_hex_like(312, [5, 5, 4, 4, 5, 5]))
    starts.append(_make_hex_like(313, [4, 5, 4, 4, 5, 4]))
    starts.append(_make_grid_start(314))

    best = None

    for idx, centers in enumerate(starts):
        c, r, s = _improve_candidate(centers, seed=200 + idx, heavy=(idx < 8))
        if best is None or s > best[2]:
            best = (c, r, s)

    # A few random/boundary starts to catch non-row basins.
    for seed in (401, 402, 403, 404, 405):
        start = _make_random_start(seed, boundary_bias=0.30 + 0.02 * (seed % 5))
        c = _separate_points(start, min_dist=0.032, iters=20)
        c, r, s = _valid_lp_sum(c)
        c, r, s = _inner_lp_polish(
            c, r,
            deltas=(0.05, 0.02, 0.008, 0.003, 0.0012, 0.0005),
            max_rounds=4,
            fine_rounds=6,
        )
        c, r, s = _slsqp_polish(c, r, maxiter=210, jitter=0.003, seed=seed + 11)
        c, r, s = _inner_lp_polish(
            c, r,
            deltas=(0.02, 0.007, 0.0025, 0.001, 0.0004, 0.00015),
            max_rounds=4,
            fine_rounds=6,
        )
        c, r, s = _local_linear_polish(
            c, r,
            epsilons=(5e-4, 2e-4, 1e-4, 5e-5, 2e-5, 1e-5),
            max_rounds=5,
        )
        if best is None or s > best[2]:
            best = (c, r, s)

    c, r, s = _basin_hop(best[0], best[1], sigmas=(0.004, 0.008, 0.014), seed=2500)
    if s > best[2]:
        best = (c, r, s)

    for rnd in range(3):
        c, r, s = _slsqp_polish(
            best[0], best[1], maxiter=390, jitter=0.005 + 0.003 * rnd, seed=600 + rnd
        )
        if s > best[2]:
            best = (c, r, s)

        c, r, s = _inner_lp_polish(
            best[0], best[1],
            deltas=(0.012, 0.004, 0.0015, 0.0006, 0.0002, 0.00008),
            max_rounds=5,
            fine_rounds=8,
        )
        if s > best[2]:
            best = (c, r, s)

        c, r, s = _local_linear_polish(
            best[0], best[1],
            epsilons=(5e-4, 2e-4, 1e-4, 5e-5, 2e-5, 1e-5, 5e-6, 2e-6),
            max_rounds=6,
        )
        if s > best[2]:
            best = (c, r, s)

        c, r, s = _penalty_polish(
            best[0], best[1],
            betas=[80.0, 500.0, 3000.0, 15000.0],
            maxiter=220,
        )
        if s > best[2]:
            best = (c, r, s)

        c, r, s = _slsqp_polish(
            best[0], best[1], maxiter=430, jitter=0.008 + 0.003 * rnd, seed=1200 + rnd
        )
        if s > best[2]:
            best = (c, r, s)

        c, r, s = _force_sweep(best[0], best[1], sweeps=16, seed=850 + rnd)
        if s > best[2]:
            best = (c, r, s)

        c, r, s = _micro_hill_climb(best[0], best[1], iters=900, seed=950 + rnd)
        if s > best[2]:
            best = (c, r, s)

        c, r, s = _active_constraint_micro_polish(best[0], best[1], max_sweeps=4)
        if s > best[2]:
            best = (c, r, s)

        if rnd == 1:
            c, r, s = _basin_hop(
                best[0], best[1], sigmas=(0.003, 0.007, 0.012), seed=3500 + rnd
            )
            if s > best[2]:
                best = (c, r, s)

    # Final directed grind, but with moderate iteration counts.
    c, r, s = _final_directed_grind(best[0], best[1], seed=5200)
    if s > best[2]:
        best = (c, r, s)

    c, r, s = _inner_lp_polish(
        best[0], best[1],
        deltas=(0.002, 0.0008, 0.00025, 0.0001, 4e-5, 1.5e-5, 6e-6),
        max_rounds=10,
        fine_rounds=14,
    )
    if s > best[2]:
        best = (c, r, s)

    c, r, s = _slsqp_polish(best[0], best[1], maxiter=450, jitter=0.0018, seed=10300)
    if s > best[2]:
        best = (c, r, s)

    c, r, s = _penalty_polish(
        best[0], best[1],
        betas=[250.0, 1500.0, 8000.0, 35000.0],
        maxiter=260,
    )
    if s > best[2]:
        best = (c, r, s)

    c, r, s = _inner_lp_polish(
        best[0], best[1],
        deltas=(0.0008, 0.00025, 0.00008, 3e-5, 1e-5, 4e-6),
        max_rounds=12,
        fine_rounds=16,
    )
    if s > best[2]:
        best = (c, r, s)

    c, r, s = _local_linear_polish(
        best[0], best[1],
        epsilons=(2e-3, 1e-3, 5e-4, 2e-4, 1e-4, 5e-5,
                  2e-5, 1e-5, 5e-6, 2e-6, 1e-6, 5e-7,
                  2e-7, 1e-7, 5e-8, 2e-8),
        max_rounds=10,
    )
    if s > best[2]:
        best = (c, r, s)

    c, r, s = _force_sweep(best[0], best[1], sweeps=16, seed=10500)
    if s > best[2]:
        best = (c, r, s)

    c, r, s = _active_pair_fine(best[0], best[1], sweeps=4)
    if s > best[2]:
        best = (c, r, s)

    c, r, s = _active_boundary_fine(best[0], best[1], sweeps=3)
    if s > best[2]:
        best = (c, r, s)

    c, r, s = _active_constraint_micro_polish(best[0], best[1], max_sweeps=6)
    if s > best[2]:
        best = (c, r, s)

    c, r, s = _inner_lp_polish(
        best[0], best[1],
        deltas=(0.0004, 0.00012, 4e-5, 1.2e-5, 4e-6, 1.2e-6),
        max_rounds=14,
        fine_rounds=18,
    )
    if s > best[2]:
        best = (c, r, s)

    c, r, s = _local_linear_polish(
        best[0], best[1],
        epsilons=(1e-4, 5e-5, 2e-5, 1e-5, 5e-6, 2e-6,
                  1e-6, 5e-7, 2e-7, 1e-7, 5e-8, 2e-8,
                  1e-8, 5e-9, 2e-9, 1e-9),
        max_rounds=14,
    )
    if s > best[2]:
        best = (c, r, s)

    c, r, s = _gradient_line_polish(best[0], best[1], rounds=5)
    if s > best[2]:
        best = (c, r, s)

    c, r, s = _local_linear_polish(
        best[0], best[1],
        epsilons=(1e-4, 5e-5, 2e-5, 1e-5, 5e-6, 2e-6, 1e-6, 5e-7),
        max_rounds=8,
    )
    if s > best[2]:
        best = (c, r, s)

    c, r, s = _slsqp_polish(best[0], best[1], maxiter=430, jitter=0.0012, seed=10900)
    if s > best[2]:
        best = (c, r, s)

    c, r, s = _gradient_line_polish(best[0], best[1], rounds=3)
    if s > best[2]:
        best = (c, r, s)

    c, r, s = _force_sweep(best[0], best[1], sweeps=10, seed=10920)
    if s > best[2]:
        best = (c, r, s)

    c, r, s = _active_pair_fine(best[0], best[1], sweeps=3)
    if s > best[2]:
        best = (c, r, s)

    c, r, s = _active_boundary_fine(best[0], best[1], sweeps=3)
    if s > best[2]:
        best = (c, r, s)

    c, r, s = _tangency_snap(best[0], best[1])
    if s > best[2]:
        best = (c, r, s)

    c, r, s = _fine_grid_search(
        best[0], best[1],
        steps=(5e-5, 2e-5, 1e-5),
        max_rounds=2,
    )
    if s > best[2]:
        best = (c, r, s)

    c, r, s = _local_linear_polish(
        best[0], best[1],
        epsilons=(5e-5, 2e-5, 1e-5, 5e-6, 2e-6, 1e-6),
        max_rounds=10,
    )
    if s > best[2]:
        best = (c, r, s)

    centers, radii, total = best

    centers, radii = _make_feasible(centers, radii, allow=VALID_TOL)
    radii = _lp_radii(centers, slack=0.0)
    centers, radii = _make_feasible(centers, radii, allow=VALID_TOL)
    total = float(np.sum(radii))

    centers, radii = _final_radii_polish(centers, radii)
    total = float(np.sum(radii))

    viol = _max_violation(centers, radii)
    if viol > VALID_TOL:
        scale = 1.0
        pd = _pair_dist(centers)
        sd = _side_dist(centers)
        s = radii[PAIR_I] + radii[PAIR_J]
        good = s > 1e-15
        if np.any(good):
            scale = min(scale, float(np.min((pd[good] + VALID_TOL) / s[good])))
        good_r = radii > 1e-15
        if np.any(good_r):
            min_sd = np.min(sd.reshape(N, 4), axis=1)
            scale = min(scale, float(np.min((min_sd[good_r] + VALID_TOL) / radii[good_r])))
        scale = max(0.0, min(scale, 1.0))
        radii = np.clip(radii * scale, 0.0, 0.5)
        total = float(np.sum(radii))

    centers = np.asarray(centers, dtype=float).reshape(N, 2)
    radii = np.asarray(radii, dtype=float).reshape(N)
    total = float(np.sum(radii))
    return centers, radii, total