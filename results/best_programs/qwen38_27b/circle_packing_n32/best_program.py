import numpy as np
from scipy.optimize import linprog, minimize, least_squares

N_CIRCLES = 32

def _pair_indices(n):
    i = []
    j = []
    for a in range(n):
        for b in range(a + 1, n):
            i.append(a)
            j.append(b)
    return np.asarray(i, dtype=int), np.asarray(j, dtype=int)

PAIR_I, PAIR_J = _pair_indices(N_CIRCLES)
N_PAIRS = len(PAIR_I)

LP_C = -np.ones(N_CIRCLES, dtype=float)

def _build_lp_matrices():
    m = 4 * N_CIRCLES + N_PAIRS
    A = np.zeros((m, N_CIRCLES), dtype=float)
    row = 0
    for i in range(N_CIRCLES):
        A[row, i] = 1.0
        row += 1
        A[row, i] = 1.0
        row += 1
        A[row, i] = 1.0
        row += 1
        A[row, i] = 1.0
        row += 1

    for k in range(N_PAIRS):
        A[row, PAIR_I[k]] = 1.0
        A[row, PAIR_J[k]] = 1.0
        row += 1

    return A, A.T.copy()

LP_A, LP_AT = _build_lp_matrices()
LP_BOUNDS = [(0.0, 0.5)] * N_CIRCLES
DUAL_BOUNDS = [(0.0, None)] * LP_A.shape[0]
DUAL_BUB = -np.ones(N_CIRCLES, dtype=float)

PENALTY_BOUNDS = [(0.0, 1.0)] * (2 * N_CIRCLES) + [(0.0, 0.5)] * N_CIRCLES
CONSTR_BOUNDS = [(0.0, 1.0)] * (2 * N_CIRCLES) + [(0.0, 0.5)] * N_CIRCLES

def _lp_bvector(centers):
    centers = np.asarray(centers, dtype=float)
    b = np.empty(4 * N_CIRCLES + N_PAIRS, dtype=float)
    x = centers[:, 0]
    y = centers[:, 1]

    b[0:N_CIRCLES] = x
    b[N_CIRCLES:2 * N_CIRCLES] = 1.0 - x
    b[2 * N_CIRCLES:3 * N_CIRCLES] = y
    b[3 * N_CIRCLES:4 * N_CIRCLES] = 1.0 - y

    diff = centers[PAIR_I] - centers[PAIR_J]
    d = np.sqrt(np.sum(diff * diff, axis=1))
    b[4 * N_CIRCLES:] = d
    return b

def _lp_primal(b):
    res = linprog(
        c=LP_C,
        A_ub=LP_A,
        b_ub=b,
        bounds=LP_BOUNDS,
        method="highs",
        options={"disp": False}
    )
    if res.success:
        r = np.asarray(res.x, dtype=float)
        r = np.clip(r, 0.0, 0.5)
        return r, float(np.sum(r))
    return None, None

def _lp_dual(b):
    res = linprog(
        c=b,
        A_ub=-LP_AT,
        b_ub=DUAL_BUB,
        bounds=DUAL_BOUNDS,
        method="highs",
        options={"disp": False}
    )
    if res.success:
        return np.asarray(res.x, dtype=float)
    return None

def _lp_value(centers):
    centers = np.asarray(centers, dtype=float)
    b = _lp_bvector(centers)
    _, val = _lp_primal(b)
    return val

def _repair_scale(centers, radii, eps=1e-10):
    centers = np.asarray(centers, dtype=float)
    radii = np.asarray(radii, dtype=float).copy()
    n = centers.shape[0]

    margins = np.min(np.stack([
        centers[:, 0],
        1.0 - centers[:, 0],
        centers[:, 1],
        1.0 - centers[:, 1]
    ], axis=1), axis=1)

    lam = 1.0
    nz = radii > 1e-12
    if np.any(nz):
        lam = min(lam, float(np.min(margins[nz] / radii[nz])))

    diff = centers[:, None, :] - centers[None, :, :]
    d = np.sqrt(np.sum(diff * diff, axis=2))
    iu, ju = np.triu_indices(n, k=1)
    s = radii[iu] + radii[ju]
    good = s > 1e-12
    if np.any(good):
        lam = min(lam, float(np.min(d[iu[good], ju[good]] / s[good])))

    lam = max(0.0, min(lam, 1.0)) * (1.0 - eps)
    return radii * lam

def _validate_local(centers, radii, tol=1e-8):
    centers = np.asarray(centers, dtype=float)
    radii = np.asarray(radii, dtype=float)

    if np.any(np.isnan(centers)) or np.any(np.isnan(radii)):
        return False
    if np.any(radii < -tol):
        return False

    if np.any(centers[:, 0] - radii < -tol) or np.any(centers[:, 0] + radii > 1.0 + tol):
        return False
    if np.any(centers[:, 1] - radii < -tol) or np.any(centers[:, 1] + radii > 1.0 + tol):
        return False

    diff = centers[:, None, :] - centers[None, :, :]
    d = np.sqrt(np.sum(diff * diff, axis=2))
    iu, ju = np.triu_indices(len(centers), k=1)
    if np.any(d[iu, ju] < radii[iu] + radii[ju] - tol):
        return False

    return True

def _finalize_radii(centers, radii):
    centers = np.asarray(centers, dtype=float)
    radii = np.asarray(radii, dtype=float)
    if radii.size == 0:
        return radii
    for f in (1.0,
              1.0 - 1e-13,
              1.0 - 1e-12,
              1.0 - 1e-11,
              1.0 - 1e-10,
              1.0 - 1e-9,
              0.9999999,
              0.999999,
              0.99999,
              0.9999,
              0.999,
              0.998,
              0.995,
              0.99,
              0.98,
              0.96,
              0.93,
              0.90):
        rr = radii * f
        if _validate_local(centers, rr, tol=1e-14):
            return rr
    rr = radii * 0.75
    if _validate_local(centers, rr, tol=1e-14):
        return rr
    return radii * 0.5

def _lp_radii_for_centers(centers, fallback=None):
    centers = np.asarray(centers, dtype=float)
    centers = np.clip(centers, 0.0, 1.0)
    r, _ = _lp_primal(_lp_bvector(centers))
    if r is not None:
        r = _finalize_radii(centers, r)
        if _validate_local(centers, r, tol=1e-14):
            return r
    if fallback is None:
        fallback = np.full(N_CIRCLES, 0.04, dtype=float)
    fallback = np.asarray(fallback, dtype=float)
    rr = _repair_scale(centers, fallback, eps=1e-10)
    if _validate_local(centers, rr, tol=1e-14):
        return rr
    rr = _repair_scale(centers, fallback * 0.9, eps=1e-10)
    if _validate_local(centers, rr, tol=1e-14):
        return rr
    return np.zeros(N_CIRCLES, dtype=float)

def _try_lp_improve(centers, radii, val):
    centers = np.asarray(centers, dtype=float)
    radii = np.asarray(radii, dtype=float)
    r_lp = _lp_radii_for_centers(centers, radii)
    if r_lp is not None:
        v = float(np.sum(r_lp))
        if v > val:
            return centers, r_lp, v
    return centers, radii, val

def _penalty_obj_grad(z, penalty):
    n = z.shape[0] // 3
    centers = z[:2 * n].reshape(n, 2)
    radii = z[2 * n:]

    obj = -np.sum(radii)
    grad_x = np.zeros_like(centers)
    grad_r = np.full(n, -1.0)

    left_v = np.maximum(0.0, radii - centers[:, 0])
    right_v = np.maximum(0.0, centers[:, 0] + radii - 1.0)
    bottom_v = np.maximum(0.0, radii - centers[:, 1])
    top_v = np.maximum(0.0, centers[:, 1] + radii - 1.0)

    obj += penalty * (
        np.sum(left_v * left_v) +
        np.sum(right_v * right_v) +
        np.sum(bottom_v * bottom_v) +
        np.sum(top_v * top_v)
    )

    mask = left_v > 0.0
    grad_x[mask, 0] += -2.0 * penalty * left_v[mask]
    grad_r[mask] += 2.0 * penalty * left_v[mask]

    mask = right_v > 0.0
    grad_x[mask, 0] += 2.0 * penalty * right_v[mask]
    grad_r[mask] += 2.0 * penalty * right_v[mask]

    mask = bottom_v > 0.0
    grad_x[mask, 1] += -2.0 * penalty * bottom_v[mask]
    grad_r[mask] += 2.0 * penalty * bottom_v[mask]

    mask = top_v > 0.0
    grad_x[mask, 1] += 2.0 * penalty * top_v[mask]
    grad_r[mask] += 2.0 * penalty * top_v[mask]

    ci = centers[PAIR_I]
    cj = centers[PAIR_J]
    ri = radii[PAIR_I]
    rj = radii[PAIR_J]
    dvec = ci - cj
    d = np.linalg.norm(dvec, axis=1)
    d_safe = np.where(d > 1e-12, d, 1.0)
    overlap = np.maximum(0.0, ri + rj - d)

    obj += penalty * np.sum(overlap * overlap)

    f = 2.0 * penalty * overlap / d_safe
    gf = f[:, None] * dvec
    np.add.at(grad_x, PAIR_I, -gf)
    np.add.at(grad_x, PAIR_J, gf)
    np.add.at(grad_r, PAIR_I, 2.0 * penalty * overlap)
    np.add.at(grad_r, PAIR_J, 2.0 * penalty * overlap)

    grad = np.empty_like(z)
    grad[:2 * n] = grad_x.reshape(-1)
    grad[2 * n:] = grad_r
    return obj, grad

def _penalty_objective(z, penalty):
    obj, _ = _penalty_obj_grad(z, penalty)
    return obj

def _penalty_jacobian(z, penalty):
    _, grad = _penalty_obj_grad(z, penalty)
    return grad

def _penalty_refine(centers, radii=None, seed=0, p_schedule=None, maxiter=180, inflate=False):
    centers = np.asarray(centers, dtype=float).copy()
    centers = np.clip(centers, 0.0, 1.0)

    if radii is None:
        radii = _lp_radii_for_centers(centers)
    radii = np.asarray(radii, dtype=float).copy()
    radii = _repair_scale(centers, radii, eps=1e-10)

    z = np.empty(3 * N_CIRCLES, dtype=float)
    z[:2 * N_CIRCLES] = centers.reshape(-1)
    z[2 * N_CIRCLES:] = radii

    best_c = centers.copy()
    best_r = radii.copy()
    best_val = float(np.sum(radii))
    current = z.copy()

    if p_schedule is None:
        p_schedule = (80.0, 400.0, 1600.0, 6000.0, 20000.0)
    else:
        p_schedule = tuple(float(p) for p in p_schedule)

    rng = np.random.default_rng(seed)

    for p in p_schedule:
        try:
            res = minimize(
                _penalty_objective,
                current,
                jac=_penalty_jacobian,
                args=(p,),
                method="L-BFGS-B",
                bounds=PENALTY_BOUNDS,
                options={"maxiter": maxiter, "ftol": 1e-14, "gtol": 1e-9, "maxls": 40}
            )
            if np.all(np.isfinite(res.x)) and float(res.fun) < float(_penalty_objective(current, p)):
                current = np.asarray(res.x, dtype=float)
        except Exception:
            pass

        c = current[:2 * N_CIRCLES].reshape(N_CIRCLES, 2)
        r = current[2 * N_CIRCLES:]
        r = _repair_scale(c, r, eps=1e-10)
        val = -np.inf
        if _validate_local(c, r):
            val = float(np.sum(r))
            if val > best_val:
                best_val = val
                best_c = c.copy()
                best_r = r.copy()
                current = np.empty(3 * N_CIRCLES, dtype=float)
                current[:2 * N_CIRCLES] = best_c.reshape(-1)
                current[2 * N_CIRCLES:] = best_r

        c_lp, r_lp, v_lp = _try_lp_improve(c, r, val if _validate_local(c, r) else -np.inf)
        if v_lp > best_val:
            best_val = v_lp
            best_c = c_lp.copy()
            best_r = r_lp.copy()
            current = np.empty(3 * N_CIRCLES, dtype=float)
            current[:2 * N_CIRCLES] = best_c.reshape(-1)
            current[2 * N_CIRCLES:] = best_r

    last_p = p_schedule[-1]
    for _ in range(4):
        z_try = best_c.reshape(-1).copy()
        z_try = np.concatenate((z_try, best_r))
        dx = rng.normal(0.0, 0.0030, size=(2 * N_CIRCLES,))
        dr = rng.normal(0.0, 0.0012, size=(N_CIRCLES,))
        z_try[:2 * N_CIRCLES] = np.clip(z_try[:2 * N_CIRCLES] + dx, 0.0, 1.0)
        z_try[2 * N_CIRCLES:] = np.clip(z_try[2 * N_CIRCLES:] + dr, 0.0, 0.5)

        try:
            res = minimize(
                _penalty_objective,
                z_try,
                jac=_penalty_jacobian,
                args=(last_p,),
                method="L-BFGS-B",
                bounds=PENALTY_BOUNDS,
                options={"maxiter": 180, "ftol": 1e-14, "gtol": 1e-9}
            )
            if np.all(np.isfinite(res.x)) and float(res.fun) < float(_penalty_objective(z_try, last_p)):
                z_try = np.asarray(res.x, dtype=float)
        except Exception:
            pass

        c = z_try[:2 * N_CIRCLES].reshape(N_CIRCLES, 2)
        r = z_try[2 * N_CIRCLES:]
        r = _repair_scale(c, r, eps=1e-10)
        if _validate_local(c, r):
            val = float(np.sum(r))
            if val > best_val:
                best_val = val
                best_c = c.copy()
                best_r = r.copy()
        c_lp, r_lp, v_lp = _try_lp_improve(c, r, -np.inf)
        if v_lp > best_val:
            best_val = v_lp
            best_c = c_lp.copy()
            best_r = r_lp.copy()

    if inflate:
        for scale in (1.0021, 1.0013, 1.0007):
            c_try = best_c.copy()
            r_try = _repair_scale(best_c, best_r * scale, eps=1e-10)
            z_try = np.empty(3 * N_CIRCLES, dtype=float)
            z_try[:2 * N_CIRCLES] = c_try.reshape(-1)
            z_try[2 * N_CIRCLES:] = r_try

            try:
                res = minimize(
                    _penalty_objective,
                    z_try,
                    jac=_penalty_jacobian,
                    args=(last_p,),
                    method="L-BFGS-B",
                    bounds=PENALTY_BOUNDS,
                    options={"maxiter": 240, "ftol": 1e-14, "gtol": 1e-10}
                )
                if np.all(np.isfinite(res.x)) and float(res.fun) < float(_penalty_objective(z_try, last_p)):
                    z_try = np.asarray(res.x, dtype=float)
            except Exception:
                pass

            c = z_try[:2 * N_CIRCLES].reshape(N_CIRCLES, 2)
            r = z_try[2 * N_CIRCLES:]
            r = _repair_scale(c, r, eps=1e-10)
            if _validate_local(c, r):
                val = float(np.sum(r))
                if val > best_val:
                    best_val = val
                    best_c = c.copy()
                    best_r = r.copy()
            c_lp, r_lp, v_lp = _try_lp_improve(c, r, -np.inf)
            if v_lp > best_val:
                best_val = v_lp
                best_c = c_lp.copy()
                best_r = r_lp.copy()

    return best_c, best_r, best_val

def _constraint_values(z):
    n = z.shape[0] // 3
    centers = z[:2 * n].reshape(n, 2)
    radii = z[2 * n:]

    c = np.empty(4 * n + N_PAIRS, dtype=float)
    c[0:n] = centers[:, 0] - radii
    c[n:2 * n] = 1.0 - centers[:, 0] - radii
    c[2 * n:3 * n] = centers[:, 1] - radii
    c[3 * n:4 * n] = 1.0 - centers[:, 1] - radii

    diff = centers[PAIR_I] - centers[PAIR_J]
    d = np.sqrt(np.sum(diff * diff, axis=1))
    c[4 * n:] = d - radii[PAIR_I] - radii[PAIR_J]
    return c

def _constraint_jac(z):
    n = z.shape[0] // 3
    centers = z[:2 * n].reshape(n, 2)

    j = np.zeros((4 * n + N_PAIRS, z.shape[0]), dtype=float)

    for i in range(n):
        j[i, 2 * i] = 1.0
        j[i, 2 * i + 1] = 0.0
        j[i, 2 * n + i] = -1.0

        j[n + i, 2 * i] = -1.0
        j[n + i, 2 * n + i] = -1.0

        j[2 * n + i, 2 * i + 1] = 1.0
        j[2 * n + i, 2 * n + i] = -1.0

        j[3 * n + i, 2 * i + 1] = -1.0
        j[3 * n + i, 2 * n + i] = -1.0

    diff = centers[PAIR_I] - centers[PAIR_J]
    d = np.sqrt(np.sum(diff * diff, axis=1))
    d_safe = np.where(d > 1e-14, d, 1.0)
    ux = diff[:, 0] / d_safe
    uy = diff[:, 1] / d_safe

    base = 4 * n
    for k in range(N_PAIRS):
        i = PAIR_I[k]
        jidx = PAIR_J[k]
        row = base + k
        j[row, 2 * i] = ux[k]
        j[row, 2 * i + 1] = uy[k]
        j[row, 2 * jidx] = -ux[k]
        j[row, 2 * jidx + 1] = -uy[k]
        j[row, 2 * n + i] = -1.0
        j[row, 2 * n + jidx] = -1.0

    return j

def _objective_sum(z):
    n = z.shape[0] // 3
    return -float(np.sum(z[2 * n:]))

def _objective_jac(z):
    grad = np.zeros_like(z)
    n = z.shape[0] // 3
    grad[2 * n:] = -1.0
    return grad

def _target_push_obj(z, target, weight):
    n = z.shape[0] // 3
    s = float(np.sum(z[2 * n:]))
    deficit = max(0.0, float(target) - s)
    return -s + float(weight) * deficit * deficit

def _target_push_jac(z, target, weight):
    n = z.shape[0] // 3
    s = float(np.sum(z[2 * n:]))
    grad = np.zeros_like(z)
    grad[2 * n:] = -1.0
    if s < float(target):
        grad[2 * n:] += 2.0 * float(weight) * (s - float(target))
    return grad

def _selected_constraint_values(z, row_idx):
    return _constraint_values(z)[np.asarray(row_idx, dtype=int)]

def _selected_constraint_jac(z, row_idx):
    return _constraint_jac(z)[np.asarray(row_idx, dtype=int)]

def _select_active_constraint_rows(centers, radii, max_rows=460, margin_threshold=1e-4):
    centers = np.asarray(centers, dtype=float)
    radii = np.asarray(radii, dtype=float)
    z = np.concatenate((centers.reshape(-1), radii))
    vals = _constraint_values(z)

    n = N_CIRCLES
    boundary = np.where(vals[:4 * n] < 1e-5)[0]
    order = np.argsort(vals)
    small = order[:max_rows]

    idx = np.unique(np.concatenate((boundary, small)))
    return idx

def _active_slsqp_polish(centers, radii, maxiter=800, max_rows=460, margin_threshold=1e-4, seed=0):
    centers = np.asarray(centers, dtype=float).copy()
    centers = np.clip(centers, 0.0, 1.0)
    radii = np.asarray(radii, dtype=float).copy()
    radii = _repair_scale(centers, radii, eps=1e-10)

    best_c = centers.copy()
    best_r = radii.copy()
    best_val = float(np.sum(radii))
    c0, r0, v0 = _try_lp_improve(best_c, best_r, best_val)
    if v0 > best_val:
        best_c = c0.copy()
        best_r = r0.copy()
        best_val = v0

    rng = np.random.default_rng(seed)
    starts = [(best_c.copy(), best_r.copy())]

    for _ in range(2):
        cj = np.clip(best_c + rng.normal(0.0, 0.0010, size=best_c.shape), 0.0, 1.0)
        rj = _lp_radii_for_centers(cj, best_r)
        starts.append((cj, rj))

    if best_val > 1e-12:
        ri = _repair_scale(best_c, best_r * 1.0012, eps=1e-10)
        starts.append((best_c.copy(), ri))

    for c0, r0 in starts:
        z0 = np.empty(3 * N_CIRCLES, dtype=float)
        z0[:2 * N_CIRCLES] = np.asarray(c0, dtype=float).reshape(-1)
        z0[2 * N_CIRCLES:] = np.asarray(r0, dtype=float)

        if not _validate_local(z0[:2 * N_CIRCLES].reshape(N_CIRCLES, 2), z0[2 * N_CIRCLES:], tol=1e-8):
            r0s = _repair_scale(z0[:2 * N_CIRCLES].reshape(N_CIRCLES, 2), z0[2 * N_CIRCLES:], eps=1e-9)
            z0[2 * N_CIRCLES:] = r0s

        idx = _select_active_constraint_rows(
            z0[:2 * N_CIRCLES].reshape(N_CIRCLES, 2),
            z0[2 * N_CIRCLES:],
            max_rows=max_rows,
            margin_threshold=margin_threshold
        )

        constraints = ({
            "type": "ineq",
            "fun": _selected_constraint_values,
            "jac": _selected_constraint_jac,
            "args": (idx,)
        },)

        try:
            res = minimize(
                _objective_sum,
                z0,
                jac=_objective_jac,
                method="SLSQP",
                bounds=CONSTR_BOUNDS,
                constraints=constraints,
                options={"maxiter": maxiter, "ftol": 1e-15, "disp": False}
            )
            if np.all(np.isfinite(res.x)):
                c = np.asarray(res.x[:2 * N_CIRCLES].reshape(N_CIRCLES, 2), dtype=float)
                r = np.asarray(res.x[2 * N_CIRCLES:], dtype=float)
                r = _finalize_radii(c, r)
                if _validate_local(c, r, tol=1e-14):
                    v = float(np.sum(r))
                    if v > best_val:
                        best_val = v
                        best_c = c.copy()
                        best_r = r.copy()

                c2, r2, v2 = _try_lp_improve(c, r, float(np.sum(r)))
                if v2 > best_val:
                    best_val = v2
                    best_c = c2.copy()
                    best_r = r2.copy()
        except Exception:
            pass

    c, r, v = _try_lp_improve(best_c, best_r, best_val)
    return c, r, v

def _equality_constraint_values(z, rows):
    return _constraint_values(z)[np.asarray(rows, dtype=int)]

def _equality_constraint_jac(z, rows):
    return _constraint_jac(z)[np.asarray(rows, dtype=int)]

def _active_equality_polish(centers, radii, maxiter=900, seed=0):
    centers = np.asarray(centers, dtype=float).copy()
    centers = np.clip(centers, 0.0, 1.0)
    radii = np.asarray(radii, dtype=float).copy()
    radii = _repair_scale(centers, radii, eps=1e-10)

    best_c = centers.copy()
    best_r = radii.copy()
    best_val = float(np.sum(radii))
    c0, r0, v0 = _try_lp_improve(best_c, best_r, best_val)
    if v0 > best_val:
        best_c = c0.copy()
        best_r = r0.copy()
        best_val = v0

    rng = np.random.default_rng(seed)
    starts = [(best_c.copy(), best_r.copy())]

    for _ in range(2):
        cj = np.clip(best_c + rng.normal(0.0, 0.0008, size=best_c.shape), 0.0, 1.0)
        rj = _lp_radii_for_centers(cj, best_r)
        starts.append((cj, rj))

    for c0, r0 in starts:
        z0 = np.empty(3 * N_CIRCLES, dtype=float)
        z0[:2 * N_CIRCLES] = np.asarray(c0, dtype=float).reshape(-1)
        z0[2 * N_CIRCLES:] = np.asarray(r0, dtype=float)

        if not _validate_local(z0[:2 * N_CIRCLES].reshape(N_CIRCLES, 2), z0[2 * N_CIRCLES:], tol=1e-8):
            r0s = _repair_scale(z0[:2 * N_CIRCLES].reshape(N_CIRCLES, 2), z0[2 * N_CIRCLES:], eps=1e-9)
            z0[2 * N_CIRCLES:] = r0s

        vals = _constraint_values(z0)
        n = N_CIRCLES
        boundary = np.where(vals[:4 * n] < 1e-5)[0]
        order = np.argsort(vals)

        row_sets = []
        for topk in (96, 105, 115, 125, 140, 160):
            rows = np.unique(np.concatenate((boundary, order[:topk])))
            if len(rows) <= 170:
                row_sets.append(rows)

        for rows in row_sets:
            if len(rows) < 60:
                continue

            constraints = ({
                "type": "eq",
                "fun": _equality_constraint_values,
                "jac": _equality_constraint_jac,
                "args": (rows,)
            },)

            try:
                res = minimize(
                    _objective_sum,
                    z0,
                    jac=_objective_jac,
                    method="SLSQP",
                    bounds=CONSTR_BOUNDS,
                    constraints=constraints,
                    options={"maxiter": maxiter, "ftol": 1e-16, "disp": False}
                )
                if np.all(np.isfinite(res.x)):
                    c = np.asarray(res.x[:2 * N_CIRCLES].reshape(N_CIRCLES, 2), dtype=float)
                    r = np.asarray(res.x[2 * N_CIRCLES:], dtype=float)
                    r = _finalize_radii(c, r)
                    if _validate_local(c, r, tol=1e-14):
                        v = float(np.sum(r))
                        if v > best_val:
                            best_val = v
                            best_c = c.copy()
                            best_r = r.copy()

                    c2, r2, v2 = _try_lp_improve(c, r, float(np.sum(r)))
                    if v2 > best_val:
                        best_val = v2
                        best_c = c2.copy()
                        best_r = r2.copy()
            except Exception:
                pass

    c, r, v = _try_lp_improve(best_c, best_r, best_val)
    return c, r, v

def _dual_force(centers, lam):
    force = np.zeros((N_CIRCLES, 2), dtype=float)
    if lam is None:
        return force

    n = N_CIRCLES
    left = lam[0:n]
    right = lam[n:2 * n]
    bottom = lam[2 * n:3 * n]
    top = lam[3 * n:4 * n]

    force[:, 0] += left - right
    force[:, 1] += bottom - top

    q = lam[4 * n:]
    if np.any(q > 1e-12):
        diff = centers[PAIR_I] - centers[PAIR_J]
        d = np.sqrt(np.sum(diff * diff, axis=1))
        mask = (d > 1e-12) & (q > 1e-12)
        if np.any(mask):
            unit = diff[mask] / d[mask, None] * q[mask, None]
            np.add.at(force, PAIR_I[mask], unit)
            np.add.at(force, PAIR_J[mask], -unit)

    return force

def _lp_hillclimb(centers, max_iter=140, step0=0.02, seed=0):
    centers = np.asarray(centers, dtype=float).copy()
    centers = np.clip(centers, 0.0, 1.0)
    rng = np.random.default_rng(seed)

    val = _lp_value(centers)
    if val is None:
        r = _lp_radii_for_centers(centers)
        return centers, r, float(np.sum(r))

    best_c = centers.copy()
    best_val = float(val)
    current_val = float(val)
    step = step0
    no_improve = 0

    force_avg = np.zeros((N_CIRCLES, 2), dtype=float)
    force_norm = 0.0

    for it in range(max_iter):
        if force_norm < 1e-12 or it % 2 == 0:
            lam = _lp_dual(_lp_bvector(centers))
            if lam is not None:
                f = _dual_force(centers, lam)
                f = f + rng.normal(0.0, 0.01, size=f.shape)
                fmax = float(np.max(np.abs(f)))
                if fmax > 1e-10:
                    force_avg = 0.55 * force_avg + 0.45 * (f / fmax)
                    fn = float(np.linalg.norm(force_avg))
                    if fn > 1e-12:
                        force_avg /= fn
                        force_norm = 1.0
                    else:
                        force_norm = 0.0

        if force_norm < 1e-12:
            direction = rng.normal(size=centers.shape)
            dn = float(np.linalg.norm(direction))
            if dn > 1e-12:
                direction /= dn
            else:
                direction = np.zeros_like(centers)
        else:
            direction = force_avg

        accepted = False
        dirs = []
        if force_norm > 1e-12:
            dirs.append(direction)
            dirs.append(-direction)
        dirs.append(rng.normal(size=centers.shape))

        for d in dirs:
            dn = float(np.linalg.norm(d))
            if dn < 1e-12:
                continue
            d = d / dn
            for mult in (1.0, 0.5, 0.25, 0.125, 0.0625, 0.03125, 0.015625):
                cand = centers + step * mult * d
                cand = np.clip(cand, 0.0, 1.0)
                val2 = _lp_value(cand)
                if val2 is None:
                    continue
                val2 = float(val2)

                if val2 > current_val + 1e-10:
                    centers = cand
                    current_val = val2
                    step = min(0.08, step * 1.08)
                    accepted = True
                    break

                if val2 > best_val + 1e-8:
                    centers = cand
                    current_val = val2
                    best_val = val2
                    best_c = cand.copy()
                    step = min(0.08, step * 1.03)
                    accepted = True
                    break

            if accepted:
                break

        if accepted:
            no_improve = 0
        else:
            no_improve += 1
            step *= 0.7
            if step < 1e-5:
                cand = centers + rng.normal(0.0, 0.002, size=centers.shape)
                cand = np.clip(cand, 0.0, 1.0)
                val2 = _lp_value(cand)
                if val2 is not None and val2 > best_val - 0.00035:
                    centers = cand
                    current_val = float(val2)
                    step = step0
                else:
                    if no_improve > 30:
                        break
                continue

        if it % 40 == 0 and it > 0:
            cand = centers + rng.normal(0.0, 0.003, size=centers.shape)
            cand = np.clip(cand, 0.0, 1.0)
            val2 = _lp_value(cand)
            if val2 is not None and val2 > best_val - 0.00015:
                centers = cand
                current_val = float(val2)
                step = max(step, step0)

    r, val = _lp_primal(_lp_bvector(best_c))
    if r is None:
        r = _lp_radii_for_centers(best_c)
        val = float(np.sum(r))
    else:
        r = _finalize_radii(best_c, r)
        val = float(np.sum(r))
        if val > best_val:
            best_val = val
    return best_c, r, best_val

def _gradient_lp_polish(centers, radii, max_iter=420, step0=0.012, seed=0):
    centers = np.asarray(centers, dtype=float).copy()
    centers = np.clip(centers, 0.0, 1.0)
    radii = _lp_radii_for_centers(centers, radii)

    best_c = centers.copy()
    best_r = radii.copy()
    best_val = float(np.sum(radii))

    rng = np.random.default_rng(seed)
    current_val = best_val
    step = step0
    no_improve = 0
    force_dir = np.zeros_like(centers)
    force_ok = False

    for it in range(max_iter):
        if not force_ok or it % 3 == 0:
            lam = _lp_dual(_lp_bvector(centers))
            if lam is not None:
                f = _dual_force(centers, lam)
                f = f - np.mean(f, axis=0, keepdims=True)
                f += rng.normal(0.0, 0.004, size=f.shape)
                fn = float(np.linalg.norm(f))
                if fn > 1e-12:
                    force_dir = f / fn
                    force_ok = True
                else:
                    force_dir = rng.normal(size=centers.shape)
                    fn = float(np.linalg.norm(force_dir))
                    if fn > 1e-12:
                        force_dir /= fn
                    else:
                        force_dir[0, 0] = 1.0

        if not force_ok:
            force_dir = rng.normal(size=centers.shape)
            fn = float(np.linalg.norm(force_dir))
            if fn > 1e-12:
                force_dir /= fn
            else:
                force_dir[0, 0] = 1.0

        dirs = [force_dir, -force_dir, rng.normal(size=centers.shape)]
        accepted = False

        for d in dirs:
            dn = float(np.linalg.norm(d))
            if dn < 1e-12:
                continue
            d = d / dn
            for mult in (1.0, 0.6, 0.35, 0.2, 0.1, 0.05):
                cand = centers + step * mult * d
                cand = np.clip(cand, 0.0, 1.0)
                val2 = _lp_value(cand)
                if val2 is None:
                    continue
                val2 = float(val2)
                if val2 > best_val + 1e-11:
                    centers = cand
                    current_val = val2
                    step = min(0.035, step * 1.10)
                    accepted = True
                    break
            if accepted:
                break

        if accepted:
            no_improve = 0
            r = _lp_radii_for_centers(centers, best_r)
            v = float(np.sum(r))
            if v > best_val:
                best_val = v
                best_c = centers.copy()
                best_r = r.copy()
        else:
            no_improve += 1
            step *= 0.72
            if step < 1e-5:
                cand = centers + rng.normal(0.0, 0.0016, size=centers.shape)
                cand = np.clip(cand, 0.0, 1.0)
                val2 = _lp_value(cand)
                if val2 is not None and val2 > best_val - 0.00025:
                    centers = cand
                    current_val = float(val2)
                    step = step0
                else:
                    if no_improve > 35:
                        break
                continue

    c, r, v = _try_lp_improve(best_c, best_r, best_val)
    return c, r, v

def _scp_polish(centers, radii, max_iter=70, seed=0):
    centers = np.asarray(centers, dtype=float).copy()
    centers = np.clip(centers, 0.0, 1.0)
    radii = np.asarray(radii, dtype=float).copy()
    radii = _repair_scale(centers, radii, eps=1e-10)

    best_c = centers.copy()
    best_r = radii.copy()
    best_val = float(np.sum(radii))

    rng = np.random.default_rng(seed)
    n = N_CIRCLES

    for it in range(max_iter):
        r_lp = _lp_radii_for_centers(centers, radii)
        if r_lp is not None:
            val_lp = float(np.sum(r_lp))
            if val_lp > best_val + 1e-12:
                best_val = val_lp
                best_c = centers.copy()
                best_r = r_lp.copy()
            radii = r_lp

        diff = centers[PAIR_I] - centers[PAIR_J]
        d = np.sqrt(np.sum(diff * diff, axis=1))
        bad = d < 1e-12
        if np.any(bad):
            centers += rng.normal(0.0, 1e-4, size=centers.shape)
            centers = np.clip(centers, 0.0, 1.0)
            continue

        u = diff / d[:, None]

        m = 4 * n + N_PAIRS
        cvar = 3 * n
        A = np.zeros((m, cvar), dtype=float)
        b = np.zeros(m, dtype=float)
        row = 0

        for i in range(n):
            A[row, 2 * i] = -1.0
            A[row, 2 * n + i] = 1.0
            b[row] = 0.0
            row += 1

            A[row, 2 * i] = 1.0
            A[row, 2 * n + i] = 1.0
            b[row] = 1.0
            row += 1

            A[row, 2 * i + 1] = -1.0
            A[row, 2 * n + i] = 1.0
            b[row] = 0.0
            row += 1

            A[row, 2 * i + 1] = 1.0
            A[row, 2 * n + i] = 1.0
            b[row] = 1.0
            row += 1

        for k in range(N_PAIRS):
            i = PAIR_I[k]
            j = PAIR_J[k]
            A[row, 2 * i] = -u[k, 0]
            A[row, 2 * i + 1] = -u[k, 1]
            A[row, 2 * j] = u[k, 0]
            A[row, 2 * j + 1] = u[k, 1]
            A[row, 2 * n + i] = 1.0
            A[row, 2 * n + j] = 1.0
            b[row] = 0.0
            row += 1

        cobj = np.zeros(cvar, dtype=float)
        cobj[2 * n:] = -1.0

        bounds = [(0.0, 1.0)] * (2 * n) + [(0.0, 0.5)] * n

        try:
            res = linprog(
                c=cobj,
                A_ub=A,
                b_ub=b,
                bounds=bounds,
                method="highs",
                options={"disp": False}
            )
        except Exception:
            break

        if not res.success or not np.all(np.isfinite(res.x)):
            break

        c_new = np.asarray(res.x[:2 * n].reshape(n, 2), dtype=float)
        c_new = np.clip(c_new, 0.0, 1.0)

        accepted = False
        for alpha in (1.0, 0.8, 0.6, 0.4, 0.25, 0.125, 0.0625, 0.03125):
            c_try = centers + alpha * (c_new - centers)
            c_try = np.clip(c_try, 0.0, 1.0)
            r_try = _lp_radii_for_centers(c_try, radii)
            if _validate_local(c_try, r_try, tol=1e-14):
                val_try = float(np.sum(r_try))
                c_try2, r_try2, val_try2 = _try_lp_improve(c_try, r_try, val_try)
                if val_try2 > val_try:
                    c_try, r_try, val_try = c_try2, r_try2, val_try2
                if val_try > best_val + 1e-12:
                    best_c = c_try.copy()
                    best_r = r_try.copy()
                    best_val = val_try
                    centers = c_try.copy()
                    radii = r_try.copy()
                    accepted = True
                    break

        if not accepted:
            break

    c, r, v = _try_lp_improve(best_c, best_r, best_val)
    return c, r, v

def _grid_centers(remove_pattern=0, seed=0):
    rng = np.random.default_rng(seed)
    xs = (np.arange(6, dtype=float) + 0.5) / 6.0
    ys = (np.arange(6, dtype=float) + 0.5) / 6.0
    centers = np.array([[x, y] for y in ys for x in xs], dtype=float)

    idx = np.arange(36)
    if remove_pattern == 0:
        remove = [0, 5, 30, 35]
    elif remove_pattern == 1:
        remove = [5, 10, 25, 30]
    elif remove_pattern == 2:
        remove = list(rng.choice(36, size=4, replace=False))
    elif remove_pattern == 3:
        remove = [0, 16, 19, 35]
    elif remove_pattern == 4:
        remove = [14, 15, 20, 21]
    elif remove_pattern == 5:
        remove = [8, 9, 26, 27]
    elif remove_pattern == 6:
        remove = [1, 6, 29, 34]
    elif remove_pattern == 7:
        remove = [4, 11, 24, 31]
    elif remove_pattern == 8:
        remove = [2, 7, 28, 33]
    elif remove_pattern == 9:
        remove = [3, 12, 23, 32]
    elif remove_pattern == 10:
        remove = [0, 4, 31, 35]
    else:
        remove = list(rng.choice(36, size=4, replace=False))

    keep = np.array([i for i in idx if i not in remove], dtype=int)
    centers = centers[keep]
    centers += rng.normal(0.0, 0.0030, size=centers.shape)
    centers = np.clip(centers, 0.0, 1.0)
    return centers

def _row_centers(counts, seed=0, jitter=0.0020):
    rng = np.random.default_rng(seed)
    centers = []
    m = len(counts)
    y = (np.arange(m, dtype=float) + 0.5) / float(m)

    for k, count in enumerate(counts):
        x = (np.arange(count, dtype=float) + 0.5) / float(count)
        for xx in x:
            centers.append([xx, y[k]])

    centers = np.asarray(centers, dtype=float)
    centers += rng.normal(0.0, jitter, size=centers.shape)
    centers = np.clip(centers, 0.0, 1.0)
    return centers

def _interleaved_row_centers(start_with_six=True, seed=0, jitter=0.0014):
    rng = np.random.default_rng(seed)
    counts = []
    for k in range(6):
        if start_with_six:
            counts.append(6 if k % 2 == 0 else 5)
        else:
            counts.append(5 if k % 2 == 0 else 6)

    y = (np.arange(6, dtype=float) + 0.5) / 6.0
    centers = []

    for k, count in enumerate(counts):
        if count == 6:
            x = (np.arange(6, dtype=float) + 0.5) / 6.0
        else:
            x = (np.arange(5, dtype=float) + 1.0) / 6.0
        for xx in x:
            centers.append([xx, y[k]])

    centers = np.asarray(centers, dtype=float)
    centers += rng.normal(0.0, jitter, size=centers.shape)
    centers = np.clip(centers, 0.0, 1.0)
    return centers[:N_CIRCLES]

def _hex_centers(seed=0, spacing=0.186, jitter=0.0022):
    rng = np.random.default_rng(seed)
    h = spacing * np.sqrt(3.0) / 2.0
    pts = []
    row = 0
    y = -0.35
    while y <= 1.35:
        offset = 0.0 if row % 2 == 0 else spacing / 2.0
        x = -0.35 + offset
        while x <= 1.35:
            if -0.02 <= x <= 1.02 and -0.02 <= y <= 1.02:
                pts.append([x, y])
            x += spacing
        y += h
        row += 1

    pts = np.asarray(pts, dtype=float)
    if len(pts) == 0:
        pts = rng.uniform(0.08, 0.92, size=(N_CIRCLES, 2))
    elif len(pts) < N_CIRCLES:
        extra = rng.uniform(0.08, 0.92, size=(N_CIRCLES - len(pts), 2))
        pts = np.vstack((pts, extra))

    if len(pts) > N_CIRCLES:
        selected = []
        start_idx = int(np.argmin(np.linalg.norm(pts - np.array([0.5, 0.5]), axis=1)))
        selected.append(start_idx)

        for _ in range(N_CIRCLES - 1):
            best_idx = -1
            best_score = -1.0
            for idx in range(len(pts)):
                if idx in selected:
                    continue
                dmin = 1e100
                for sel in selected:
                    d = float(np.linalg.norm(pts[idx] - pts[sel]))
                    if d < dmin:
                        dmin = d
                score = dmin
                if score > best_score:
                    best_score = score
                    best_idx = idx
                elif score == best_score and idx > best_idx:
                    best_idx = idx
            if best_idx >= 0:
                selected.append(best_idx)

        pts = pts[selected[:N_CIRCLES]]

    pts += rng.normal(0.0, jitter, size=pts.shape)
    pts = np.clip(pts, 0.0, 1.0)
    return pts[:N_CIRCLES]

def _repel_centers(seed=0, target=0.186, iters=520):
    rng = np.random.default_rng(seed)
    centers = _grid_centers(remove_pattern=0, seed=seed + 999)
    centers += rng.normal(0.0, 0.0055, size=centers.shape)
    centers = np.clip(centers, 0.0, 1.0)

    margin = 0.5 * target
    for it in range(iters):
        force = np.zeros_like(centers)

        for i in range(N_CIRCLES):
            for j in range(i + 1, N_CIRCLES):
                diff = centers[i] - centers[j]
                d = float(np.linalg.norm(diff))
                if d < 1e-8:
                    diff = rng.normal(size=2)
                    d = float(np.linalg.norm(diff))
                if d < target:
                    push = 0.55 * (target - d) / d
                    force[i] += push * diff
                    force[j] -= push * diff

        for i in range(N_CIRCLES):
            if centers[i, 0] < margin:
                force[i, 0] += 0.55 * (margin - centers[i, 0])
            elif centers[i, 0] > 1.0 - margin:
                force[i, 0] -= 0.55 * (centers[i, 0] - (1.0 - margin))

            if centers[i, 1] < margin:
                force[i, 1] += 0.55 * (margin - centers[i, 1])
            elif centers[i, 1] > 1.0 - margin:
                force[i, 1] -= 0.55 * (centers[i, 1] - (1.0 - margin))

        force += rng.normal(0.0, 0.0006, size=centers.shape)
        lr = 0.10 / (1.0 + it / 120.0)
        centers += lr * force
        centers = np.clip(centers, 0.0, 1.0)

    centers += rng.normal(0.0, 0.0016, size=centers.shape)
    centers = np.clip(centers, 0.0, 1.0)
    return centers

def _corner_filled_centers(seed=0):
    rng = np.random.default_rng(seed)
    centers = []
    a = 0.105
    centers.append([a, a])
    centers.append([1.0 - a, a])
    centers.append([a, 1.0 - a])
    centers.append([1.0 - a, 1.0 - a])

    b = 0.082
    centers.append([0.5, b])
    centers.append([0.5, 1.0 - b])
    centers.append([b, 0.5])
    centers.append([1.0 - b, 0.5])

    xs = np.linspace(0.18, 0.82, 6)
    ys = np.linspace(0.18, 0.82, 4)
    for y in ys:
        for x in xs:
            centers.append([x, y])

    centers = np.asarray(centers[:32], dtype=float)
    centers += rng.normal(0.0, 0.0014, size=centers.shape)
    return np.clip(centers, 0.0, 1.0)

def _fallback_packing():
    centers = _interleaved_row_centers(start_with_six=True, seed=7)
    radii = np.full(N_CIRCLES, 0.088, dtype=float)
    radii = _repair_scale(centers, radii, eps=1e-10)
    return centers, radii, float(np.sum(radii))

def _candidate_value(item):
    return item[2]

def _is_better(val, best_val):
    return val > best_val + 1e-15

def _update_best(c, r, v, best_c, best_r, best_val):
    if _is_better(v, best_val):
        return c.copy(), r.copy(), float(v)
    return best_c, best_r, best_val

def _target_residual(z, target, target_weight):
    n = z.shape[0] // 3
    slacks = _constraint_values(z)
    viol = np.where(slacks < 0.0, -slacks, 0.0)
    extra = target_weight * (float(np.sum(z[2 * n:])) - target)
    return np.concatenate((viol, np.array([extra], dtype=float)))

def _target_jacobian(z, target, target_weight):
    n = z.shape[0] // 3
    slacks = _constraint_values(z)
    mask = slacks < 0.0
    jac = np.zeros((slacks.size + 1, z.shape[0]), dtype=float)
    if np.any(mask):
        full_jac = _constraint_jac(z)
        jac[mask, :] = -full_jac[mask, :]
    jac[-1, 2 * n:] = target_weight
    return jac

def _weighted_target_least_squares(centers, radii, target, seed=0, max_starts=8, target_weight=50.0):
    centers = np.asarray(centers, dtype=float).copy()
    centers = np.clip(centers, 0.0, 1.0)
    radii = _finalize_radii(centers, np.asarray(radii, dtype=float))
    if not _validate_local(centers, radii, tol=1e-12):
        radii = _repair_scale(centers, radii, eps=1e-9)
    if not _validate_local(centers, radii, tol=1e-12):
        return None, None, float(np.sum(radii))

    best_c = centers.copy()
    best_r = radii.copy()
    best_val = float(np.sum(radii))

    cur_sum = float(np.sum(radii))
    scale = target / cur_sum if cur_sum > 1e-12 else 1.0
    r_start = np.clip(radii * scale, 0.0, 0.5)

    z0 = np.empty(3 * N_CIRCLES, dtype=float)
    z0[:2 * N_CIRCLES] = centers.reshape(-1)
    z0[2 * N_CIRCLES:] = r_start

    lb = np.concatenate((np.zeros(2 * N_CIRCLES), np.zeros(N_CIRCLES)))
    ub = np.concatenate((np.ones(2 * N_CIRCLES), np.full(N_CIRCLES, 0.5)))

    rng = np.random.default_rng(seed)
    starts = [z0.copy()]
    for _ in range(max_starts - 1):
        zz = z0.copy()
        zz[:2 * N_CIRCLES] += rng.normal(0.0, 0.0016, size=(2 * N_CIRCLES,))
        zz[2 * N_CIRCLES:] += rng.normal(0.0, 0.0006, size=(N_CIRCLES,))
        zz[:2 * N_CIRCLES] = np.clip(zz[:2 * N_CIRCLES], 0.0, 1.0)
        zz[2 * N_CIRCLES:] = np.clip(zz[2 * N_CIRCLES:], 0.0, 0.5)
        starts.append(zz)

    for st in starts:
        try:
            res = least_squares(
                _target_residual,
                st,
                jac=_target_jacobian,
                args=(float(target), float(target_weight)),
                method="trf",
                bounds=(lb, ub),
                max_nfev=12000,
                ftol=1e-14,
                xtol=1e-14,
                gtol=1e-12
            )
        except Exception:
            continue

        if not np.all(np.isfinite(res.x)):
            continue

        c = np.asarray(res.x[:2 * N_CIRCLES].reshape(N_CIRCLES, 2), dtype=float)
        r = np.asarray(res.x[2 * N_CIRCLES:], dtype=float)
        r = _finalize_radii(c, r)
        if _validate_local(c, r, tol=1e-14):
            v = float(np.sum(r))
            if v > best_val:
                best_val = v
                best_c = c.copy()
                best_r = r.copy()

        c2, r2, v2 = _try_lp_improve(c, r, float(np.sum(r)))
        if v2 > best_val:
            best_val = v2
            best_c = c2.copy()
            best_r = r2.copy()

    return best_c, best_r, best_val

def _target_slsqp_polish(centers, radii, target, maxiter=700, seed=0, weight=120.0, max_rows=520):
    centers = np.asarray(centers, dtype=float).copy()
    centers = np.clip(centers, 0.0, 1.0)
    radii = _finalize_radii(centers, np.asarray(radii, dtype=float))
    if not _validate_local(centers, radii, tol=1e-12):
        radii = _repair_scale(centers, radii, eps=1e-9)
    if not _validate_local(centers, radii, tol=1e-12):
        return None, None, float(np.sum(radii))

    best_c = centers.copy()
    best_r = radii.copy()
    best_val = float(np.sum(radii))

    rng = np.random.default_rng(seed)
    starts = [(centers.copy(), radii.copy())]
    for _ in range(3):
        cj = np.clip(centers + rng.normal(0.0, 0.0012, size=centers.shape), 0.0, 1.0)
        rj = _lp_radii_for_centers(cj, radii)
        starts.append((cj, rj))

    for c0, r0 in starts:
        z0 = np.empty(3 * N_CIRCLES, dtype=float)
        z0[:2 * N_CIRCLES] = c0.reshape(-1)
        z0[2 * N_CIRCLES:] = r0

        if not _validate_local(c0, r0, tol=1e-8):
            rr = _repair_scale(c0, r0, eps=1e-9)
            z0[2 * N_CIRCLES:] = rr
            r0 = rr

        idx = _select_active_constraint_rows(c0, r0, max_rows=max_rows)

        constraints = ({
            "type": "ineq",
            "fun": _selected_constraint_values,
            "jac": _selected_constraint_jac,
            "args": (idx,)
        },)

        try:
            res = minimize(
                _target_push_obj,
                z0,
                jac=_target_push_jac,
                args=(float(target), float(weight)),
                method="SLSQP",
                bounds=CONSTR_BOUNDS,
                constraints=constraints,
                options={"maxiter": maxiter, "ftol": 1e-15, "disp": False}
            )
        except Exception:
            continue

        if not np.all(np.isfinite(res.x)):
            continue

        c = np.asarray(res.x[:2 * N_CIRCLES].reshape(N_CIRCLES, 2), dtype=float)
        r = np.asarray(res.x[2 * N_CIRCLES:], dtype=float)
        r = _finalize_radii(c, r)
        if _validate_local(c, r, tol=1e-14):
            v = float(np.sum(r))
            if v > best_val:
                best_val = v
                best_c = c.copy()
                best_r = r.copy()

        c2, r2, v2 = _try_lp_improve(c, r, float(np.sum(r)))
        if v2 > best_val:
            best_val = v2
            best_c = c2.copy()
            best_r = r2.copy()

    return best_c, best_r, best_val

def _dynamic_full_slsqp(centers, radii, maxiter=900, seed=0, max_add=3):
    centers = np.asarray(centers, dtype=float).copy()
    centers = np.clip(centers, 0.0, 1.0)
    radii = _finalize_radii(centers, np.asarray(radii, dtype=float))
    if not _validate_local(centers, radii, tol=1e-12):
        radii = _repair_scale(centers, radii, eps=1e-9)
    if not _validate_local(centers, radii, tol=1e-12):
        return centers, radii, float(np.sum(radii))

    best_c = centers.copy()
    best_r = radii.copy()
    best_val = float(np.sum(radii))

    z = np.concatenate((best_c.reshape(-1), best_r))

    for _ in range(max_add + 1):
        vals = _constraint_values(z)
        rows = np.unique(_select_active_constraint_rows(
            z[:2 * N_CIRCLES].reshape(N_CIRCLES, 2),
            z[2 * N_CIRCLES:],
            max_rows=420,
            margin_threshold=1e-4
        ))

        constraints = ({
            "type": "ineq",
            "fun": _selected_constraint_values,
            "jac": _selected_constraint_jac,
            "args": (rows,)
        },)

        try:
            res = minimize(
                _objective_sum,
                z,
                jac=_objective_jac,
                method="SLSQP",
                bounds=CONSTR_BOUNDS,
                constraints=constraints,
                options={"maxiter": maxiter, "ftol": 1e-15, "disp": False}
            )
        except Exception:
            break

        if not np.all(np.isfinite(res.x)):
            break

        z2 = np.asarray(res.x, dtype=float)
        c2 = z2[:2 * N_CIRCLES].reshape(N_CIRCLES, 2)
        r2 = _finalize_radii(c2, z2[2 * N_CIRCLES:])
        if _validate_local(c2, r2, tol=1e-12):
            v2 = float(np.sum(r2))
            best_c, best_r, best_val = _update_best(c2, r2, v2, best_c, best_r, best_val)

        c3, r3, v3 = _try_lp_improve(c2, r2, float(np.sum(r2)))
        if _is_better(v3, best_val):
            best_c, best_r, best_val = c3.copy(), r3.copy(), float(v3)
            z = np.concatenate((best_c.reshape(-1), best_r))
            continue

        vals2 = _constraint_values(z2)
        violated = np.where(vals2 < -1e-9)[0]
        if violated.size == 0:
            break

        rows = np.unique(np.concatenate((rows, violated[:220])))
        if rows.size > 624:
            rows = np.arange(vals2.size)

    c, r, v = _try_lp_improve(best_c, best_r, best_val)
    return c, r, v

def run_packing() -> tuple[np.ndarray, np.ndarray, float]:
    candidates = []

    row_sets = [
        [5, 6, 5, 5, 6, 5],
        [5, 6, 5, 6, 5, 5],
        [6, 5, 6, 5, 6, 4],
        [6, 5, 6, 5, 5, 5],
        [5, 5, 6, 5, 6, 5],
        [6, 6, 5, 5, 5, 5],
        [6, 6, 6, 5, 5, 4],
        [5, 6, 6, 5, 5, 5],
        [6, 5, 5, 6, 5, 5],
        [5, 6, 5, 5, 6, 5],
        [6, 5, 5, 5, 6, 5],
        [5, 5, 6, 6, 5, 5],
        [6, 5, 5, 5, 5, 6],
    ]
    for a, counts in enumerate(row_sets):
        if sum(counts) == N_CIRCLES:
            candidates.append((_row_centers(counts, seed=70 + a), 70 + a))

    for pat in range(11):
        candidates.append((_grid_centers(remove_pattern=pat, seed=10 + pat), 10 + pat))

    candidates.append((_interleaved_row_centers(start_with_six=True, seed=90), 90))
    candidates.append((_interleaved_row_centers(start_with_six=False, seed=91), 91))
    candidates.append((_hex_centers(seed=100, spacing=0.186), 100))
    candidates.append((_hex_centers(seed=101, spacing=0.189), 101))
    candidates.append((_hex_centers(seed=102, spacing=0.184), 102))
    candidates.append((_hex_centers(seed=103, spacing=0.187), 103))
    candidates.append((_repel_centers(seed=200, target=0.186), 200))
    candidates.append((_repel_centers(seed=201, target=0.187), 201))
    candidates.append((_repel_centers(seed=202, target=0.184), 202))
    candidates.append((_repel_centers(seed=204, target=0.188), 204))
    candidates.append((_corner_filled_centers(seed=203), 203))

    best_centers = None
    best_radii = None
    best_val = -np.inf
    top_candidates = []

    for centers0, seed in candidates:
        try:
            c1, r1, v1 = _lp_hillclimb(centers0, max_iter=160, step0=0.021, seed=seed)
            if _validate_local(c1, r1):
                r1 = _repair_scale(c1, r1, eps=1e-10)
                v1 = float(np.sum(r1))
                c1, r1, v1 = _try_lp_improve(c1, r1, v1)
                best_centers, best_radii, best_val = _update_best(c1, r1, v1, best_centers, best_radii, best_val)
                top_candidates.append((c1, r1, v1, seed))
        except Exception:
            pass

    top_candidates.sort(key=_candidate_value, reverse=True)
    for centers0, seed in candidates:
        try:
            c2, r2, v2 = _penalty_refine(
                centers0,
                radii=None,
                seed=seed,
                p_schedule=(60.0, 320.0, 1400.0, 5200.0),
                maxiter=170,
                inflate=False
            )
            if _validate_local(c2, r2):
                r2 = _repair_scale(c2, r2, eps=1e-10)
                v2 = float(np.sum(r2))
                c2, r2, v2 = _try_lp_improve(c2, r2, v2)
                best_centers, best_radii, best_val = _update_best(c2, r2, v2, best_centers, best_radii, best_val)
                top_candidates.append((c2, r2, v2, seed + 1000))
        except Exception:
            pass

    top_candidates.sort(key=_candidate_value, reverse=True)

    seen = []
    polish_count = 0
    for centers0, radii0, val0, seed in top_candidates:
        key = tuple(np.round(centers0, 5).reshape(-1))
        if key in seen:
            continue
        seen.append(key)
        if polish_count >= 10:
            break
        polish_count += 1

        try:
            c3, r3, v3 = _lp_hillclimb(centers0, max_iter=240, step0=0.011, seed=seed + 777)
            if _validate_local(c3, r3):
                r3 = _repair_scale(c3, r3, eps=1e-10)
                v3 = float(np.sum(r3))
                c3, r3, v3 = _try_lp_improve(c3, r3, v3)
                best_centers, best_radii, best_val = _update_best(c3, r3, v3, best_centers, best_radii, best_val)
        except Exception:
            pass

        try:
            c4, r4, v4 = _penalty_refine(
                centers0,
                radii0,
                seed=seed + 999,
                p_schedule=(1200.0, 5000.0, 18000.0, 60000.0),
                maxiter=250,
                inflate=True
            )
            if _validate_local(c4, r4):
                r4 = _repair_scale(c4, r4, eps=1e-10)
                v4 = float(np.sum(r4))
                c4, r4, v4 = _try_lp_improve(c4, r4, v4)
                best_centers, best_radii, best_val = _update_best(c4, r4, v4, best_centers, best_radii, best_val)
        except Exception:
            pass

        try:
            cscp, rscp, vscp = _scp_polish(centers0, radii0, max_iter=90, seed=seed + 12345)
            if vscp > best_val:
                best_val = vscp
                best_centers = cscp.copy()
                best_radii = rscp.copy()
                top_candidates.append((cscp, rscp, vscp, seed + 2000))
                top_candidates.sort(key=_candidate_value, reverse=True)
        except Exception:
            pass

        try:
            cact, ract, vact = _active_slsqp_polish(
                centers0, radii0,
                maxiter=820,
                max_rows=470,
                margin_threshold=1e-4,
                seed=seed + 15000
            )
            if vact > best_val:
                best_val = vact
                best_centers = cact.copy()
                best_radii = ract.copy()
                top_candidates.append((cact, ract, vact, seed + 2100))
                top_candidates.sort(key=_candidate_value, reverse=True)
        except Exception:
            pass

        if polish_count <= 5:
            try:
                ceq, req, veq = _active_equality_polish(
                    centers0, radii0,
                    maxiter=900,
                    seed=seed + 18000
                )
                if veq > best_val:
                    best_val = veq
                    best_centers = ceq.copy()
                    best_radii = req.copy()
                    top_candidates.append((ceq, req, veq, seed + 2400))
                    top_candidates.sort(key=_candidate_value, reverse=True)
            except Exception:
                pass

    if best_centers is None:
        best_centers, best_radii, best_val = _fallback_packing()

    top_candidates.sort(key=_candidate_value, reverse=True)

    final_starts = []
    for centers0, radii0, val0, seed in top_candidates[:4]:
        final_starts.append((centers0, radii0))

    if best_centers is not None:
        final_starts.append((best_centers, best_radii))

    for idx, (c0, r0) in enumerate(final_starts):
        try:
            c5, r5, v5 = _scp_polish(c0, r0, max_iter=150, seed=8800 + idx)
            best_centers, best_radii, best_val = _update_best(c5, r5, v5, best_centers, best_radii, best_val)
        except Exception:
            pass

        try:
            c6, r6, v6 = _active_slsqp_polish(
                c0, r0,
                maxiter=1000,
                max_rows=500,
                margin_threshold=1e-4,
                seed=9500 + idx
            )
            best_centers, best_radii, best_val = _update_best(c6, r6, v6, best_centers, best_radii, best_val)
        except Exception:
            pass

        try:
            c7, r7, v7 = _active_equality_polish(c0, r0, maxiter=1000, seed=11100 + idx)
            best_centers, best_radii, best_val = _update_best(c7, r7, v7, best_centers, best_radii, best_val)
        except Exception:
            pass

    if best_centers is not None:
        start_val = float(np.sum(best_radii))
        goals = [2.93995, 2.94000, 2.94010, 2.94020, 2.94035, 2.94050]
        for t in goals:
            if t <= best_val + 1e-8:
                continue

            tw = 35.0
            for _ in range(4):
                try:
                    ct, rt, vt = _weighted_target_least_squares(
                        best_centers, best_radii,
                        target=t,
                        seed=int(90000 + t * 100000),
                        max_starts=6,
                        target_weight=tw
                    )
                    if vt is not None:
                        best_centers, best_radii, best_val = _update_best(ct, rt, vt, best_centers, best_radii, best_val)
                    if best_val >= t + 5e-6:
                        break
                    tw = min(220.0, tw * 1.45)
                except Exception:
                    pass

            try:
                ct, rt, vt = _target_slsqp_polish(
                    best_centers, best_radii,
                    target=t,
                    maxiter=820,
                    seed=int(91500 + t * 100000),
                    weight=140.0,
                    max_rows=560
                )
                if vt is not None:
                    best_centers, best_radii, best_val = _update_best(ct, rt, vt, best_centers, best_radii, best_val)
            except Exception:
                pass

            try:
                ct, rt, vt = _gradient_lp_polish(
                    best_centers, best_radii,
                    max_iter=420,
                    step0=0.010,
                    seed=int(92000 + t * 100000)
                )
                best_centers, best_radii, best_val = _update_best(ct, rt, vt, best_centers, best_radii, best_val)
            except Exception:
                pass

            try:
                ct, rt, vt = _active_slsqp_polish(
                    best_centers, best_radii,
                    maxiter=900,
                    max_rows=480,
                    margin_threshold=1e-4,
                    seed=int(93000 + t * 100000)
                )
                best_centers, best_radii, best_val = _update_best(ct, rt, vt, best_centers, best_radii, best_val)
            except Exception:
                pass

            try:
                ct, rt, vt = _scp_polish(best_centers, best_radii, max_iter=120, seed=int(94000 + t * 100000))
                best_centers, best_radii, best_val = _update_best(ct, rt, vt, best_centers, best_radii, best_val)
            except Exception:
                pass

            if best_val >= 2.94035:
                break

    for idx in range(3):
        try:
            cfull, rfull, vfull = _dynamic_full_slsqp(
                best_centers,
                best_radii,
                maxiter=1100,
                seed=80000 + 17 * idx
            )
            best_centers, best_radii, best_val = _update_best(cfull, rfull, vfull, best_centers, best_radii, best_val)
        except Exception:
            pass

    for idx in range(4):
        try:
            rng = np.random.default_rng(123000 + 31 * idx)
            c_jump = np.clip(best_centers + rng.normal(0.0, 0.0045, size=best_centers.shape), 0.0, 1.0)
            r_jump = _lp_radii_for_centers(c_jump, best_radii)
            cj, rj, vj = _scp_polish(c_jump, r_jump, max_iter=110, seed=140000 + 17 * idx)
            best_centers, best_radii, best_val = _update_best(cj, rj, vj, best_centers, best_radii, best_val)
        except Exception:
            pass

        try:
            cj, rj, vj = _active_slsqp_polish(
                best_centers, best_radii,
                maxiter=950,
                max_rows=540,
                margin_threshold=1e-4,
                seed=150000 + 19 * idx
            )
            best_centers, best_radii, best_val = _update_best(cj, rj, vj, best_centers, best_radii, best_val)
        except Exception:
            pass

        try:
            cj, rj, vj = _gradient_lp_polish(best_centers, best_radii, max_iter=360, step0=0.008, seed=160000 + 23 * idx)
            best_centers, best_radii, best_val = _update_best(cj, rj, vj, best_centers, best_radii, best_val)
        except Exception:
            pass

    for scale in (1.00045, 1.00030, 1.00018, 1.00010):
        try:
            c_try = best_centers.copy()
            r_try = _repair_scale(best_centers, best_radii * scale, eps=1e-10)
            if _validate_local(c_try, r_try, tol=1e-14):
                c8, r8, v8 = _penalty_refine(
                    c_try,
                    r_try,
                    seed=4242 + int(scale * 100000),
                    p_schedule=(8000.0, 25000.0, 80000.0),
                    maxiter=230,
                    inflate=False
                )
                if _validate_local(c8, r8, tol=1e-14):
                    r8 = _repair_scale(c8, r8, eps=1e-10)
                    v8 = float(np.sum(r8))
                    c8, r8, v8 = _try_lp_improve(c8, r8, v8)
                    best_centers, best_radii, best_val = _update_best(c8, r8, v8, best_centers, best_radii, best_val)
        except Exception:
            pass

    try:
        c9, r9, v9 = _active_equality_polish(
            best_centers, best_radii,
            maxiter=1100,
            seed=31415
        )
        best_centers, best_radii, best_val = _update_best(c9, r9, v9, best_centers, best_radii, best_val)
    except Exception:
        pass

    try:
        c10, r10, v10 = _scp_polish(best_centers, best_radii, max_iter=150, seed=27182)
        best_centers, best_radii, best_val = _update_best(c10, r10, v10, best_centers, best_radii, best_val)
    except Exception:
        pass

    try:
        c11, r11, v11 = _active_slsqp_polish(
            best_centers, best_radii,
            maxiter=1100,
            max_rows=520,
            margin_threshold=1e-4,
            seed=55555
        )
        best_centers, best_radii, best_val = _update_best(c11, r11, v11, best_centers, best_radii, best_val)
    except Exception:
        pass

    try:
        c12, r12, v12 = _gradient_lp_polish(best_centers, best_radii, max_iter=300, step0=0.006, seed=777001)
        best_centers, best_radii, best_val = _update_best(c12, r12, v12, best_centers, best_radii, best_val)
    except Exception:
        pass

    try:
        best_centers, best_radii, best_val = _try_lp_improve(best_centers, best_radii, best_val)
    except Exception:
        pass

    best_radii = _finalize_radii(best_centers, best_radii)
    if not _validate_local(best_centers, best_radii, tol=1e-14):
        for shrink in (0.999, 0.998, 0.995, 0.99, 0.98, 0.96, 0.93, 0.90, 0.80):
            r2 = best_radii * shrink
            if _validate_local(best_centers, r2, tol=1e-14):
                best_radii = r2
                break
        else:
            r2 = _lp_radii_for_centers(best_centers)
            if _validate_local(best_centers, r2, tol=1e-14):
                best_radii = r2
            else:
                best_centers, best_radii, best_val = _fallback_packing()

    best_val = float(np.sum(best_radii))
    return best_centers, best_radii, best_val