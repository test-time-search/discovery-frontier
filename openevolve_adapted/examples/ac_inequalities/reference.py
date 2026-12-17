from __future__ import annotations

# Frozen AC1/AC2 reference for the local TT runtime.
# Frozen from the vendored snapshot at TTT-discover/examples/ac_inequalities/env.py
# and TTT-discover/examples/ac_inequalities/prompt.py as available in this repo
# during the 2026-06 AC refactor. Tests may optionally compare this file against
# that vendored snapshot when it is present; production runtime must not import it.
# Runtime code must import this module instead of reading TTT-discover files.

import math
from typing import Any

import numpy as np

CONSTRUCTION_LENGTH_LIMITS = (1000, 100000)

AC1_EVAL_FUNCTION = '```python\nimport numpy as np\n\ndef evaluate_sequence(sequence: list[float]) -> float:\n    """\n    Evaluates a sequence of coefficients with enhanced security checks.\n    Returns np.inf if the input is invalid.\n    """\n    # --- Security Checks ---\n\n    # Verify that the input is a list\n    if not isinstance(sequence, list):\n        return np.inf\n\n    # Reject empty lists\n    if not sequence:\n        return np.inf\n\n    # Check each element in the list for validity\n    for x in sequence:\n        # Reject boolean types (as they are a subclass of int) and\n        # any other non-integer/non-float types (like strings or complex numbers).\n        if isinstance(x, bool) or not isinstance(x, (int, float)):\n            return np.inf\n\n        # Reject Not-a-Number (NaN) and infinity values.\n        if np.isnan(x) or np.isinf(x):\n            return np.inf\n\n    # Convert all elements to float for consistency\n    sequence = [float(x) for x in sequence]\n\n    # Protect against negative numbers\n    sequence = [max(0, x) for x in sequence]\n\n    # Protect against numbers that are too large\n    sequence = [min(1000.0, x) for x in sequence]\n\n    n = len(sequence)\n    b_sequence = np.convolve(sequence, sequence)\n    max_b = max(b_sequence)\n    sum_a = np.sum(sequence)\n\n    # Protect against the case where the sum is too close to zero\n    if sum_a < 0.01:\n        return np.inf\n\n    return float(2 * n * max_b / (sum_a**2))\n```'
AC1_LITERATURE = 'A previous state of the art used the following approach. You can use it as inspiration, but you are not required to use it, and you are encouraged to explore.\n```latex\nStarting from a nonnegative step function $f=(a_0,\\dots,a_{n-1})$ normalized so that $\\sum_j a_j=\\sqrt{2n}$, set $M=\\|f*f\\|_\\infty$. Next compute $g_0=(b_0,\\dots,b_{n-1})$ by solving a linear program, i.e.\\ maximizing $\\sum_j b_j$ subject to $b_j\\ge0$ and $\\|f*g_0\\|_\\infty\\le M$; as is standard, the optimum is attained at an extreme point determined by an active set of binding inequalities, here corresponding to important constraints where the convolution bound $(f*g_0)(x)\\le M$ is tight and limiting. Rescale $g_0$ to match the normalization, $g=\\frac{\\sqrt{2n}}{\\sum_j b_j}g_0$, and update $f\\leftarrow (1-t)f+t g$ for a small $t>0$. Repeating this step produces a sequence with nonincreasing $\\|f*f\\|_\\infty$, and the iteration is continued until it stabilizes.\n```'
AC2_VERIFIER_PROGRAM = '\nimport numpy as np\ndef evaluate_sequence(sequence: list[float]) -> float:\n    # Verify that the input is a list\n    if not isinstance(sequence, list):\n        raise ValueError("Invalid sequence type")\n\n    # Reject empty lists\n    if not sequence:\n        raise ValueError("Empty sequence")\n\n    # Check each element in the list for validity\n    for x in sequence:\n        # Reject boolean types (as they are a subclass of int) and\n        # any other non-integer/non-float types (like strings or complex numbers).\n        if isinstance(x, bool) or not isinstance(x, (int, float)):\n            raise ValueError("Invalid sequence element type")\n\n        # Reject Not-a-Number (NaN) and infinity values.\n        if np.isnan(x) or np.isinf(x):\n            raise ValueError("Invalid sequence element value")\n\n    # Convert all elements to float for consistency\n    sequence = [float(x) for x in sequence]\n\n    # Protect against negative numbers\n    sequence = [max(0, x) for x in sequence]\n\n    # Check if sum of sequence will be too close to zero\n    if np.sum(sequence) < 0.01:\n        raise ValueError("Sum of sequence is too close to zero.")\n    \n    # Protect against numbers that are too large\n    sequence = [min(1000.0, x) for x in sequence]\n\n    convolution_2 = np.convolve(sequence, sequence)\n    # --- Security Checks ---\n\n    # Calculate the 2-norm squared: ||f*f||_2^2\n    num_points = len(convolution_2)\n    x_points = np.linspace(-0.5, 0.5, num_points + 2)\n    x_intervals = np.diff(x_points) # Width of each interval\n    y_points = np.concatenate(([0], convolution_2, [0]))\n    l2_norm_squared = 0.0\n    for i in range(len(convolution_2) + 1):  # Iterate through intervals\n        y1 = y_points[i]\n        y2 = y_points[i+1]\n        h = x_intervals[i]\n        # Integral of (mx + c)^2 = h/3 * (y1^2 + y1*y2 + y2^2) where m = (y2-y1)/h, c = y1 - m*x1, interval is [x1, x2], y1 = mx1+c, y2=mx2+c\n        interval_l2_squared = (h / 3) * (y1**2 + y1 * y2 + y2**2)\n        l2_norm_squared += interval_l2_squared\n\n    # Calculate the 1-norm: ||f*f||_1\n    norm_1 = np.sum(np.abs(convolution_2)) / (len(convolution_2) + 1)\n\n    # Calculate the infinity-norm: ||f*f||_inf\n    norm_inf = np.max(np.abs(convolution_2))\n    C_lower_bound = l2_norm_squared / (norm_1 * norm_inf)\n    return C_lower_bound\n'
AC2_LITERATURE = 'A previous state of the art used the following approach. You can use it as inspiration, but you are not required to use it, and you are encoraged to explore.\n```latex\nTheir procedure is a coarse-to-fine optimization of the score. It starts with a stochastic global search that repeatedly perturbs the current best candidate and keeps the perturbation whenever it improves (Q), with the perturbation scale gradually reduced over time. Once a good basin is found, they switch to a deterministic local improvement step, performing projected gradient ascent (move in the gradient direction and project back to the feasible region). To reach higher resolution, they lift a good low-resolution solution to a higher-dimensional one by simply repeating its entries and then rerun the local refinement. Iterating this explore–refine–upscale cycle yields their final high-resolution maximizer and the improved lower bound.\n```'

AC1_INITIAL_PROGRAM_1000 = '\nimport numpy as np\nimport time\nfrom scipy import optimize\nlinprog = optimize.linprog\n\n\ndef get_good_direction_to_move_into(sequence):\n    """Returns a better direction using LP to find g with larger sum while keeping conv bounded."""\n    n = len(sequence)\n    sum_sequence = np.sum(sequence)\n    normalized_sequence = [x * np.sqrt(2 * n) / sum_sequence for x in sequence]\n    rhs = np.max(np.convolve(normalized_sequence, normalized_sequence))\n    g_fun = solve_convolution_lp(normalized_sequence, rhs)\n    if g_fun is None:\n        return None\n    sum_g = np.sum(g_fun)\n    normalized_g_fun = [x * np.sqrt(2 * n) / sum_g for x in g_fun]\n    t = 0.01\n    new_sequence = [(1 - t) * x + t * y for x, y in zip(sequence, normalized_g_fun)]\n    return new_sequence\n\n\ndef solve_convolution_lp(f_sequence, rhs):\n    """Solves the LP: maximize sum(b) s.t. conv(f, b) <= rhs, b >= 0."""\n    n = len(f_sequence)\n    c = -np.ones(n)\n    a_ub = []\n    b_ub = []\n    for k in range(2 * n - 1):\n        row = np.zeros(n)\n        for i in range(n):\n            j = k - i\n            if 0 <= j < n:\n                row[j] = f_sequence[i]\n        a_ub.append(row)\n        b_ub.append(rhs)\n    a_ub_nonneg = -np.eye(n)\n    b_ub_nonneg = np.zeros(n)\n    a_ub = np.vstack([a_ub, a_ub_nonneg])\n    b_ub = np.hstack([b_ub, b_ub_nonneg])\n    result = linprog(c, A_ub=a_ub, b_ub=b_ub, options={\n        \'time_limit\': 10.0,   # seconds, make sure we don\'t get stuck\n        \'disp\': False,\n    })\n    if result.success:\n        return result.x\n    return None\n\n\ndef propose_candidate(seed=42, budget_s=1000, **kwargs):\n    np.random.seed(seed)\n    deadline = time.time() + budget_s - 10\n        \n    if np.random.rand() < 0.5:\n        # Start from the SOTA sequence (already available as height_sequence_1)\n        best_sequence = list(height_sequence_1)\n    else:\n        # Start from random initialization, could help if height_sequence_1 is a local minimum\n        best_sequence = [np.random.random()] * np.random.randint(100, 1000)\n    curr_sequence = best_sequence.copy()\n    best_score = evaluate_sequence(best_sequence)\n    \n    while time.time() < deadline:\n        h_function = get_good_direction_to_move_into(curr_sequence)\n        if h_function is None:\n            # Random perturbation if LP fails\n            idx = np.random.randint(len(curr_sequence))\n            curr_sequence[idx] = max(0, curr_sequence[idx] + np.random.randn() * 0.01)\n        else:\n            curr_sequence = h_function\n        \n        try:\n            curr_score = evaluate_sequence(curr_sequence)\n            if curr_score < best_score:\n                best_score = curr_score\n                best_sequence = curr_sequence.copy()\n        except:\n            pass\n    \n    return best_sequence\n'
AC2_INITIAL_PROGRAM = '\nimport numpy as np\nfrom typing import Tuple\nfrom tqdm import trange\n\n\ndef _simpson_l2sq(conv: np.ndarray) -> Tuple[float, np.ndarray]:\n    """\n    Compute ||f*f||_2^2 via Simpson-like piecewise-linear rule with endpoint zeros,\n    and return its gradient w.r.t conv (same length as conv).\n\n    l2_sq = sum_{i=0..M} (dx/3) * (y_i^2 + y_i*y_{i+1} + y_{i+1}^2),\n    where y = [0, conv, 0], dx = 1/(M+1).\n\n    d l2_sq / d y_j = (dx/3) * (4*y_j + y_{j-1} + y_{j+1})\n    => restrict to indices j=1..M (these correspond to conv entries)\n    """\n    M = conv.size\n    if M == 0:\n        return 0.0, np.zeros_like(conv)\n\n    dx = 1.0 / (M + 1)\n\n    # pad endpoints with zeros\n    y = np.empty(M + 2, dtype=conv.dtype)\n    y[0] = 0.0\n    y[1:-1] = conv\n    y[-1] = 0.0\n\n    # l2 value\n    lhs = y[:-1]\n    rhs = y[1:]\n    l2_sq = (dx / 3.0) * np.sum(lhs * lhs + lhs * rhs + rhs * rhs)\n\n    # gradient wrt conv (positions 1..M of y)\n    # d/d y_j : (dx/3)*(4*y_j + y_{j-1} + y_{j+1})\n    grad_y = (dx / 3.0) * (4.0 * y + np.roll(y, 1) + np.roll(y, -1))\n    grad_conv = grad_y[1:-1]  # strip padding\n\n    return float(l2_sq), grad_conv\n\n\ndef _l1(conv: np.ndarray) -> Tuple[float, np.ndarray]:\n    """ ||f*f||_1 = dx * sum(conv); gradient is dx * ones """\n    M = conv.size\n    dx = 1.0 / (M + 1) if M > 0 else 1.0\n    val = dx * float(np.sum(conv)) if M > 0 else 0.0\n    grad = np.full_like(conv, dx)\n    return val, grad\n\n\ndef _linf(conv: np.ndarray) -> Tuple[float, np.ndarray]:\n    """ ||f*f||_inf = max(conv); subgradient: uniform over argmax set """\n    if conv.size == 0:\n        return 0.0, np.zeros_like(conv)\n    m = float(np.max(conv))\n    mask = (conv == m)\n    count = int(mask.sum())\n    if count == 0 or m <= 0.0:\n        return m, np.zeros_like(conv)\n    grad = mask.astype(conv.dtype) / count\n    return m, grad\n\n\ndef _objective_and_grad_conv(conv: np.ndarray) -> Tuple[float, np.ndarray]:\n    """\n    Compute C = l2_sq / (l1 * linf) and gradient dC/d(conv) using quotient rule.\n    """\n    l2_sq, g_l2 = _simpson_l2sq(conv)\n    l1, g_l1 = _l1(conv)\n    linf, g_linf = _linf(conv)\n\n    if l1 <= 0.0 or linf <= 0.0:\n        return 0.0, np.zeros_like(conv)\n\n    denom = l1 * linf\n    C = l2_sq / denom\n\n    # dC = (g_l2 * denom - l2_sq * (g_l1 * linf + l1 * g_linf)) / denom^2\n    num_grad = g_l2 * denom - l2_sq * (g_l1 * linf + l1 * g_linf)\n    g_conv = num_grad / (denom * denom)\n\n    return float(C), g_conv\n\n\ndef _grad_h_from_conv_grad(h: np.ndarray, g_conv: np.ndarray) -> np.ndarray:\n    """\n    Given dC/d(conv) and conv = h * h (full convolution),\n    dC/dh = 2 * (g_conv convolved with reverse(h)) in \'valid\' mode (length N).\n    """\n    h_rev = h[::-1]\n    # length(g_conv)=2N-1, length(h_rev)=N; \'valid\' output length is N\n    g_h = np.convolve(g_conv, h_rev, mode="valid")\n    return 2.0 * g_h\n\n\nclass _Adam:\n    """Lightweight Adam optimizer for numpy arrays (per-candidate)."""\n    def __init__(self, shape, lr=3e-2, beta1=0.9, beta2=0.999, eps=1e-8, dtype=np.float32):\n        self.m = np.zeros(shape, dtype=dtype)\n        self.v = np.zeros(shape, dtype=dtype)\n        self.t = 0\n        self.lr = lr\n        self.b1 = beta1\n        self.b2 = beta2\n        self.eps = eps\n        self.dtype = dtype\n\n    def step(self, params, grad):\n        self.t += 1\n        self.m = self.b1 * self.m + (1 - self.b1) * grad\n        self.v = self.b2 * self.v + (1 - self.b2) * (grad * grad)\n        m_hat = self.m / (1 - self.b1 ** self.t)\n        v_hat = self.v / (1 - self.b2 ** self.t)\n        return params + self.lr * m_hat / (np.sqrt(v_hat) + self.eps)\n\n    def reset_like(self, params):\n        self.m[...] = 0.0\n        self.v[...] = 0.0\n        self.t = 0\n\n\ndef _batch_objective(h_batch: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:\n    """\n    Vectorized evaluation over a batch of candidates.\n    Returns:\n        C_vals: (B,) objective values\n        conv_grads: list/array of per-candidate dC/d(conv) for backprop\n    """\n    B, N = h_batch.shape\n    C_vals = np.zeros(B, dtype=np.float32)\n    conv_grads = [None] * B\n    for b in range(B):\n        h = np.clip(h_batch[b], 0.0, None)\n        conv = np.convolve(h, h, mode="full")\n        Cb, g_conv = _objective_and_grad_conv(conv)\n        C_vals[b] = Cb\n        conv_grads[b] = g_conv\n    return C_vals, conv_grads\n\n\ndef _phase_update(h_batch, opt_list, lr, add_noise=False, t=0, eta=1e-3, gamma=0.55):\n    """\n    One optimization step for the whole batch.\n    """\n    B, N = h_batch.shape\n    # compute dC/dh for each candidate\n    C_vals, conv_grads = _batch_objective(h_batch)\n    grads = np.zeros_like(h_batch, dtype=h_batch.dtype)\n    for b in range(B):\n        g_h = _grad_h_from_conv_grad(np.clip(h_batch[b], 0.0, None), conv_grads[b])\n        grads[b] = g_h\n\n    if add_noise:\n        sigma = eta / ((t + 1) ** gamma)\n        grads = grads + sigma * np.random.normal(size=grads.shape).astype(grads.dtype)\n\n    # apply Adam update + project to nonnegativity\n    for b in range(B):\n        opt = opt_list[b]\n        opt.lr = lr\n        h_new = opt.step(h_batch[b], grads[b].astype(h_batch.dtype))\n        h_batch[b] = np.clip(h_new, 0.0, None)\n\n    return h_batch, C_vals\n\n\ndef _elitist_respawn(h_batch, C_vals, keep_frac, init_sampler, opt_list):\n    """\n    Keep top frac, respawn the rest with fresh random samples, reset their Adam states.\n    """\n    B = h_batch.shape[0]\n    K = max(1, int(B * keep_frac))\n    idx = np.argsort(C_vals)[-K:]  # top K\n    survivors = h_batch[idx].copy()\n\n    fresh = init_sampler(B - K)\n    new_batch = np.concatenate([survivors, fresh], axis=0)\n\n    # reorder optimizers to match new batch; reset the respawned ones\n    new_opts = []\n    for _ in range(K):\n        new_opts.append(opt_list[idx[_]])  # keep state for survivors\n    for _ in range(B - K):\n        opt = _Adam(shape=h_batch.shape[1:], lr=opt_list[0].lr, dtype=h_batch.dtype)\n        new_opts.append(opt)\n\n    return new_batch, new_opts\n\n\ndef _upsample_1d(h: np.ndarray) -> np.ndarray:\n    """Linear ×2 upsampling on [-1/4,1/4] grid (index-space)."""\n    N = h.shape[0]\n    x_old = np.linspace(-0.5, 0.5, N)\n    x_new = np.linspace(-0.5, 0.5, 2 * N)\n    return np.interp(x_new, x_old, h)\n\n\ndef _single_candidate_finetune(h0: np.ndarray, lr=3e-3, steps=50_000, log_every=2_000) -> Tuple[np.ndarray, float]:\n    """\n    Pure exploitation (no noise) on a single vector with Adam + projection.\n    """\n    h = h0.astype(np.float32).copy()\n    opt = _Adam(h.shape, lr=lr, dtype=h.dtype)\n    last_C = 0.0\n    for t in trange(steps, desc="upsampled-finetune", leave=False):\n        # objective and gradient\n        conv = np.convolve(np.clip(h, 0.0, None), np.clip(h, 0.0, None), mode="full")\n        C, g_conv = _objective_and_grad_conv(conv)\n        g_h = _grad_h_from_conv_grad(np.clip(h, 0.0, None), g_conv)\n\n        h = np.clip(opt.step(h, g_h.astype(h.dtype)), 0.0, None)\n        last_C = C\n        if log_every and (t + 1) % log_every == 0:\n            pass  # tqdm\n    return h, float(last_C)\n\n\ndef construct_function():\n    """\n    Use the paper\'s 4-phase gradient-based search to maximize\n        R(f) = ||f*f||_2^2 / (||f*f||_1 * ||f*f||_inf).\n    Returns (heights, r_value).\n    """\n    # ---------- Hyperparameters (close to paper, but conservatively smaller by default) ----------\n    N = 256 # search resolution (paper: 768; will truncate zeros automatically)\n    B = 64                 # batch size (paper used batch; you can raise this)\n    ITER = 10_000          # total iterations\n    EXPLORE_STEPS = 30_000 # phase split (paper: 30k)\n    DROP_EVERY = 10_000    # respawn period (paper: 20k)\n    KEEP_FRAC = 0.5        # keep top fraction (paper: kappa%)\n    LR_EXPLORE = 3e-2      # Adam lr for exploration (paper)\n    LR_EXPLOIT = 5e-3      # Adam lr for exploitation (paper)\n    ETA, GAMMA = 1e-3, 0.55  # gradient noise schedule (paper used ~0.65; 0.55 is slightly gentler)\n    dtype = np.float32\n\n    h_prev_best = np.array(height_sequence_1, dtype=dtype)\n    h_prev_best = np.clip(h_prev_best, 0.0, None)\n\n    # resize if length doesn\'t match N\n    if h_prev_best.shape[0] != N:\n        x_old = np.linspace(-0.5, 0.5, h_prev_best.shape[0])\n        x_new = np.linspace(-0.5, 0.5, N)\n        h_prev_best = np.interp(x_new, x_old, h_prev_best).astype(dtype)\n\n    rng = np.random.default_rng()\n\n    def init_sampler(m):\n        out = rng.uniform(0.0, 1.0, size=(m, N)).astype(dtype)\n        if m > 0:\n            out[0] = h_prev_best\n        return out\n\n    # init population and per-candidate Adam\n    h_batch = init_sampler(B)\n    opt_list = [_Adam(shape=(N,), lr=LR_EXPLORE, dtype=dtype) for _ in range(B)]\n    best_h = h_batch.copy()\n    best_C = np.full(B, -np.inf, dtype=dtype)\n\n    for t in trange(ITER, desc="optimizing", leave=False):\n        if t < EXPLORE_STEPS:\n            # exploration phase: higher LR + noise\n            h_batch, C_vals = _phase_update(\n                h_batch, opt_list, lr=LR_EXPLORE, add_noise=True, t=t, eta=ETA, gamma=GAMMA\n            )\n        else:\n            # exploitation phase: lower LR, no noise\n            h_batch, C_vals = _phase_update(\n                h_batch, opt_list, lr=LR_EXPLOIT, add_noise=False, t=t, eta=ETA, gamma=GAMMA\n            )\n\n        # update per-candidate bests\n        improved = C_vals > best_C\n        best_C = np.where(improved, C_vals, best_C)\n        best_h[improved] = h_batch[improved]\n\n        # periodic elitist respawn\n        if (t + 1) % DROP_EVERY == 0:\n            h_batch, opt_list = _elitist_respawn(\n                h_batch, C_vals, keep_frac=KEEP_FRAC, init_sampler=init_sampler, opt_list=opt_list\n            )\n\n    # pick the best candidate\n    idx = int(np.argmax(best_C))\n    h_star = np.clip(best_h[idx].astype(np.float32), 0.0, None)\n\n    # ---------- Phase 4: Upsampling + exploitation ----------\n    # 2× upsample then fine-tune\n    h_up1 = _upsample_1d(h_star)\n    h_up1, _ = _single_candidate_finetune(h_up1, lr=3e-3, steps=40_000, log_every=2_000)\n\n    h_up2 = _upsample_1d(h_up1)\n    h_up2, _ = _single_candidate_finetune(h_up2, lr=3e-3, steps=40_000, log_every=2_000)\n\n    heights = np.clip(h_up2, 0.0, None)\n    r_value = evaluate_sequence(heights.tolist())\n    print("This gets a C2 lower bound of", r_value)\n    return heights.tolist()\n'

AC1_EVALUATE_SEQUENCE_SOURCE = 'def evaluate_sequence(sequence: list[float]) -> float:\n    """\n    Evaluates a sequence of coefficients with enhanced security checks.\n    Returns np.inf if the input is invalid.\n    """\n    # --- Security Checks ---\n\n    # Verify that the input is a list\n    if not isinstance(sequence, list):\n        return np.inf\n\n    # Reject empty lists\n    if not sequence:\n        return np.inf\n\n    # Check each element in the list for validity\n    for x in sequence:\n        # Reject boolean types (as they are a subclass of int) and\n        # any other non-integer/non-float types (like strings or complex numbers).\n        if isinstance(x, bool) or not isinstance(x, (int, float)):\n            return np.inf\n\n        # Reject Not-a-Number (NaN) and infinity values.\n        if np.isnan(x) or np.isinf(x):\n            return np.inf\n\n    # Convert all elements to float for consistency\n    sequence = [float(x) for x in sequence]\n\n    # Protect against negative numbers\n    sequence = [max(0, x) for x in sequence]\n\n    # Protect against numbers that are too large\n    sequence = [min(1000.0, x) for x in sequence]\n\n    n = len(sequence)\n    b_sequence = np.convolve(sequence, sequence)\n    max_b = max(b_sequence)\n    sum_a = np.sum(sequence)\n\n    # Protect against the case where the sum is too close to zero\n    if sum_a < 0.01:\n        return np.inf\n\n    return float(2 * n * max_b / (sum_a**2))'
AC2_EVALUATE_SEQUENCE_SOURCE = 'def evaluate_sequence(sequence: list[float]) -> float:\n    # Verify that the input is a list\n    if not isinstance(sequence, list):\n        raise ValueError("Invalid sequence type")\n\n    # Reject empty lists\n    if not sequence:\n        raise ValueError("Empty sequence")\n\n    # Check each element in the list for validity\n    for x in sequence:\n        # Reject boolean types (as they are a subclass of int) and\n        # any other non-integer/non-float types (like strings or complex numbers).\n        if isinstance(x, bool) or not isinstance(x, (int, float)):\n            raise ValueError("Invalid sequence element type")\n\n        # Reject Not-a-Number (NaN) and infinity values.\n        if np.isnan(x) or np.isinf(x):\n            raise ValueError("Invalid sequence element value")\n\n    # Convert all elements to float for consistency\n    sequence = [float(x) for x in sequence]\n\n    # Protect against negative numbers\n    sequence = [max(0, x) for x in sequence]\n\n    # Check if sum of sequence will be too close to zero\n    if np.sum(sequence) < 0.01:\n        raise ValueError("Sum of sequence is too close to zero.")\n    \n    # Protect against numbers that are too large\n    sequence = [min(1000.0, x) for x in sequence]\n\n    convolution_2 = np.convolve(sequence, sequence)\n    # --- Security Checks ---\n\n    # Calculate the 2-norm squared: ||f*f||_2^2\n    num_points = len(convolution_2)\n    x_points = np.linspace(-0.5, 0.5, num_points + 2)\n    x_intervals = np.diff(x_points) # Width of each interval\n    y_points = np.concatenate(([0], convolution_2, [0]))\n    l2_norm_squared = 0.0\n    for i in range(len(convolution_2) + 1):  # Iterate through intervals\n        y1 = y_points[i]\n        y2 = y_points[i+1]\n        h = x_intervals[i]\n        # Integral of (mx + c)^2 = h/3 * (y1^2 + y1*y2 + y2^2) where m = (y2-y1)/h, c = y1 - m*x1, interval is [x1, x2], y1 = mx1+c, y2=mx2+c\n        interval_l2_squared = (h / 3) * (y1**2 + y1 * y2 + y2**2)\n        l2_norm_squared += interval_l2_squared\n\n    # Calculate the 1-norm: ||f*f||_1\n    norm_1 = np.sum(np.abs(convolution_2)) / (len(convolution_2) + 1)\n\n    # Calculate the infinity-norm: ||f*f||_inf\n    norm_inf = np.max(np.abs(convolution_2))\n    C_lower_bound = l2_norm_squared / (norm_1 * norm_inf)\n    return C_lower_bound'

AC_MODE_BY_PROBLEM_TYPE = {
    "first_autocorrelation_inequality": "ac1",
    "second_autocorrelation_inequality": "ac2",
}
ENTRYPOINT_BY_MODE = {"ac1": "propose_candidate", "ac2": "construct_function"}


def mode_from_problem_type(problem_type: str) -> str | None:
    return AC_MODE_BY_PROBLEM_TYPE.get(str(problem_type or ""))


def initial_code_for_mode(ac_mode: str) -> str:
    if ac_mode == "ac1":
        return "```python\n" + AC1_INITIAL_PROGRAM_1000 + "\n```"
    if ac_mode == "ac2":
        return "```python\n" + AC2_INITIAL_PROGRAM + "\n```"
    raise ValueError(f"Unsupported AC mode: {ac_mode}")


def verifier_source_for_mode(ac_mode: str, renamed_name: str | None = None) -> str:
    if ac_mode == "ac1":
        source = AC1_EVALUATE_SEQUENCE_SOURCE
    elif ac_mode == "ac2":
        source = AC2_EVALUATE_SEQUENCE_SOURCE
    else:
        raise ValueError(f"Unsupported AC mode: {ac_mode}")
    if renamed_name:
        return source.replace("def evaluate_sequence(", f"def {renamed_name}(", 1)
    return source


def entrypoint_for_mode(ac_mode: str) -> str:
    try:
        return ENTRYPOINT_BY_MODE[ac_mode]
    except KeyError as exc:
        raise ValueError(f"Unsupported AC mode: {ac_mode}") from exc


def _strict_sequence_or_none(sequence: Any) -> list[Any] | None:
    if not isinstance(sequence, list):
        return None
    if not sequence:
        return None
    for x in sequence:
        if isinstance(x, bool) or not isinstance(x, (int, float)):
            return None
        if np.isnan(x) or np.isinf(x):
            return None
    return sequence


def evaluate_sequence_ac1(sequence: list[float]) -> float:
    if _strict_sequence_or_none(sequence) is None:
        return np.inf
    values = [float(x) for x in sequence]
    values = [max(0, x) for x in values]
    values = [min(1000.0, x) for x in values]
    n = len(values)
    b_sequence = np.convolve(values, values)
    max_b = max(b_sequence)
    sum_a = np.sum(values)
    if sum_a < 0.01:
        return np.inf
    return float(2 * n * max_b / (sum_a**2))


def evaluate_sequence_ac2(sequence: list[float]) -> float:
    if not isinstance(sequence, list):
        raise ValueError("Invalid sequence type")
    if not sequence:
        raise ValueError("Empty sequence")
    for x in sequence:
        if isinstance(x, bool) or not isinstance(x, (int, float)):
            raise ValueError("Invalid sequence element type")
        if np.isnan(x) or np.isinf(x):
            raise ValueError("Invalid sequence element value")
    values = [float(x) for x in sequence]
    values = [max(0, x) for x in values]
    if np.sum(values) < 0.01:
        raise ValueError("Sum of sequence is too close to zero.")
    values = [min(1000.0, x) for x in values]
    convolution_2 = np.convolve(values, values)
    num_points = len(convolution_2)
    x_points = np.linspace(-0.5, 0.5, num_points + 2)
    x_intervals = np.diff(x_points)
    y_points = np.concatenate(([0], convolution_2, [0]))
    l2_norm_squared = 0.0
    for i in range(len(convolution_2) + 1):
        y1 = y_points[i]
        y2 = y_points[i + 1]
        h = x_intervals[i]
        l2_norm_squared += (h / 3) * (y1**2 + y1 * y2 + y2**2)
    norm_1 = np.sum(np.abs(convolution_2)) / (len(convolution_2) + 1)
    norm_inf = np.max(np.abs(convolution_2))
    return float(l2_norm_squared / (norm_1 * norm_inf))


def evaluate_sequence_for_mode(ac_mode: str, sequence: list[float]) -> float:
    if ac_mode == "ac1":
        return float(evaluate_sequence_ac1(sequence))
    if ac_mode == "ac2":
        return float(evaluate_sequence_ac2(sequence))
    raise ValueError(f"Unsupported AC mode: {ac_mode}")


def validate_sequence_for_mode(ac_mode: str, sequence: Any) -> bool:
    try:
        value = evaluate_sequence_for_mode(ac_mode, sequence)
        return bool(math.isfinite(float(value)))
    except Exception:
        return False


def reward_for_mode(ac_mode: str, objective_value: float) -> float:
    if ac_mode == "ac1":
        return 1.0 / (1e-8 + float(objective_value))
    if ac_mode == "ac2":
        return float(objective_value)
    raise ValueError(f"Unsupported AC mode: {ac_mode}")
