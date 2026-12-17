import time
import numpy as np
from scipy import sparse


def _prepare_counts(X):
    import scprep

    X = scprep.utils.to_array_or_spmatrix(X)

    if X.ndim == 1:
        X = X.reshape(1, -1)

    if sparse.issparse(X):
        X = X.astype(np.float64, copy=True)
        if X.size == 0:
            return X, 0.0
        X.data = np.where(np.isfinite(X.data) & (X.data > 0), X.data, 0.0)
        X.sum_duplicates()
        X.eliminate_zeros()
        return X, float(X.data.sum())

    X = np.asarray(X, dtype=np.float64)
    if X.size == 0:
        return X, 0.0
    raw_sum = float(np.sum(np.where(np.isfinite(X) & (X > 0), X, 0.0)))
    X = np.where(np.isfinite(X) & (X > 0), X, 0.0)
    return X, raw_sum


def _row_sums(A):
    if A.size == 0:
        return np.zeros(0, dtype=np.float64)
    if sparse.issparse(A):
        return np.asarray(A.sum(axis=1), dtype=np.float64).ravel()
    return np.asarray(np.sum(A, axis=1), dtype=np.float64).ravel()


def _column_positive_fraction(X, n_cells):
    n_genes = X.shape[1]
    if n_cells <= 0:
        return np.zeros(n_genes, dtype=np.float64)
    if sparse.issparse(X):
        nnz = np.asarray(X.getnnz(1), dtype=np.float64).ravel()
    else:
        nnz = np.asarray(np.count_nonzero(X > 0, axis=0), dtype=np.float64).ravel()
    return np.clip(nnz / float(n_cells), 0.0, 1.0)


def _row_positive_fraction(X, n_genes):
    n_cells = X.shape[0]
    if n_genes <= 0:
        return np.zeros(n_cells, dtype=np.float64)
    if sparse.issparse(X):
        nnz = np.asarray(X.getnnz(0), dtype=np.float64).ravel()
    else:
        nnz = np.asarray(np.count_nonzero(X > 0, axis=1), dtype=np.float64).ravel()
    return np.clip(nnz / float(n_genes), 0.0, 1.0)


def _choose_magic_params(
    n_cells,
    n_genes,
    knn,
    t,
    n_pca,
    decay,
    knn_max,
    n_jobs,
    blend_orig,
    budget_s,
):
    n_cells = int(n_cells)
    n_genes = int(n_genes)

    if n_jobs is None:
        n_jobs = 2
    try:
        n_jobs = int(n_jobs)
    except Exception:
        n_jobs = 2
    n_jobs = max(1, min(2, n_jobs))

    max_k = max(1, n_cells - 1)

    if knn is None:
        knn = 5
    try:
        knn_eff = int(knn)
    except Exception:
        knn_eff = 5
    knn_eff = max(1, min(knn_eff, max_k))

    if n_cells < 500 and knn_eff < 10:
        knn_eff = min(10, max_k)
    elif n_cells < 3000 and knn_eff < 8:
        knn_eff = min(8, max_k)
    elif n_cells < 10000 and knn_eff < 6:
        knn_eff = min(6, max_k)
    elif n_cells >= 10000 and knn_eff > 7:
        knn_eff = max(4, min(knn_eff, 7))

    if knn_max is None:
        knn_max_eff = max(3 * knn_eff, 25)
    else:
        try:
            knn_max_eff = int(knn_max)
        except Exception:
            knn_max_eff = max(3 * knn_eff, 25)
    knn_max_eff = max(knn_eff, min(knn_max_eff, max_k))

    min_dim = min(n_cells, n_genes)

    if min_dim <= 2:
        n_pca_eff = None
    else:
        if n_pca is None:
            n_pca_req = 40
        else:
            try:
                n_pca_req = int(n_pca)
            except Exception:
                n_pca_req = 40

        n_pca_cap = min(n_pca_req, min_dim - 1)
        n_pca_eff = max(1, n_pca_cap)

        scale = float(n_cells) * float(n_genes)
        if budget_s is not None and budget_s > 0:
            if scale > 140_000_000:
                n_pca_eff = min(n_pca_eff, 14)
            elif scale > 70_000_000:
                n_pca_eff = min(n_pca_eff, 22)
            elif scale > 35_000_000:
                n_pca_eff = min(n_pca_eff, 30)

        if n_cells > 30000 or n_genes > 25000:
            n_pca_eff = min(n_pca_eff, 16)
        elif n_cells > 10000:
            n_pca_eff = min(n_pca_eff, 28)

        if n_pca_eff >= min_dim or n_pca_eff > min_dim - 1:
            n_pca_eff = None

    if t is None:
        t_req = 1
    else:
        try:
            t_req = int(t)
        except Exception:
            t_req = 1

    if n_cells < 2000 or n_genes < 1000:
        max_t = 3
    else:
        max_t = 2

    t_eff = max(0, min(t_req, max_t))

    if budget_s is not None and budget_s > 0:
        scale = float(n_cells) * float(n_genes)
        if scale > 120_000_000 and t_eff > 1:
            t_eff = 1

    if decay is None:
        decay_eff = 1.0
    else:
        try:
            decay_eff = float(decay)
        except Exception:
            decay_eff = 1.0
    decay_eff = max(0.05, decay_eff)

    if blend_orig is None:
        blend_eff = 0.0
    else:
        try:
            blend_eff = float(blend_orig)
        except Exception:
            blend_eff = 0.0
    blend_eff = max(0.0, min(0.15, blend_eff))

    return {
        "knn": knn_eff,
        "knn_max": knn_max_eff,
        "n_pca": n_pca_eff,
        "decay": decay_eff,
        "t": t_eff,
        "n_jobs": n_jobs,
        "blend_orig": blend_eff,
    }


def _make_row_stochastic(diff_op, n_cells, remove_self=False):
    if diff_op is None:
        return None

    if sparse.issparse(diff_op):
        W = diff_op.astype(np.float64, copy=True)
        if remove_self:
            W.setdiag(0.0)
        W.data = np.nan_to_num(W.data, nan=0.0, posinf=0.0, neginf=0.0)
        W.data = np.maximum(W.data, 0.0)
        W.sum_duplicates()
        W.eliminate_zeros()

        row_sum = np.asarray(W.sum(axis=1), dtype=np.float64).ravel()
        idx = np.repeat(np.arange(n_cells, dtype=np.int64), np.diff(W.indptr))
        scale = np.zeros(n_cells, dtype=np.float64)
        valid = row_sum > 1e-12
        scale[valid] = 1.0 / row_sum[valid]
        W.data = W.data * scale[idx]
        W.eliminate_zeros()

        bad = ~valid
        if np.any(bad):
            I = sparse.identity(n_cells, format="csc", dtype=np.float64)
            rows = np.arange(n_cells, dtype=np.int64)[bad]
            W = W + I[rows, :]

        return W.tocsc()

    W = np.asarray(diff_op, dtype=np.float64)
    W = np.nan_to_num(W, nan=0.0, posinf=0.0, neginf=0.0)
    W = np.maximum(W, 0.0)
    W = W.copy()

    if remove_self:
        np.fill_diagonal(W, 0.0)

    row_sum = np.sum(W, axis=1)
    valid = row_sum > 1e-12
    W[valid] = W[valid] / row_sum[valid].reshape(-1, 1)
    W[~valid] = 0.0

    if np.any(~valid):
        I = np.eye(n_cells, dtype=np.float64)
        W[~valid] = I[~valid]

    return W


def _build_magic_graph(X, params, random_state, verbose):
    import graphtools
    import scprep

    n_cells, n_genes = X.shape

    X_sqrt = X.astype(np.float64, copy=True)
    if sparse.issparse(X_sqrt):
        X_sqrt.power(0.5)
        X_sqrt.sum_duplicates()
        X_sqrt.eliminate_zeros()
    else:
        X_sqrt = np.sqrt(np.maximum(X_sqrt, 0.0) + 1e-12)

    X_sqrt_norm, libsize = scprep.normalize.library_size_normalize(
        X_sqrt, rescale=1, return_library_size=True
    )

    graph = graphtools.Graph(
        X_sqrt_norm,
        n_pca=params["n_pca"],
        knn=params["knn"],
        knn_max=params["knn_max"],
        decay=params["decay"],
        thresh=1e-4,
        random_state=random_state,
        n_jobs=params["n_jobs"],
        verbose=0 if not verbose else 1,
    )

    solver = params.get("solver", "approximate")

    if solver == "approximate":
        data = graph.data_nu
    else:
        data = scprep.utils.to_array_or_spmatrix(graph.data)

    data = np.asarray(data, dtype=np.float64)
    if data.ndim == 1:
        if data.shape[0] == n_cells:
            data = data.reshape(n_cells, 1)
        else:
            data = data.reshape(1, -1)

    data = np.nan_to_num(data, nan=0.0, posinf=0.0, neginf=0.0)
    orig_data = data.copy()

    libsize = np.asarray(libsize, dtype=np.float64).reshape(-1)
    if libsize.size != n_cells:
        libsize = np.full(n_cells, float(np.median(libsize)) if libsize.size > 0 else 1.0)

    return graph, data, orig_data, libsize, solver


def _magic_output_from_parts(
    graph,
    data,
    orig_data,
    libsize,
    solver,
    t,
    blend_orig,
    n_cells,
    n_genes,
    W=None,
):
    import scprep

    t = max(0, int(t))
    D_data = data.copy()

    if t > 0 and W is not None:
        for _ in range(t):
            D_data = W.dot(D_data)
            D_data = np.asarray(D_data, dtype=np.float64)
            D_data = np.nan_to_num(D_data, nan=0.0, posinf=0.0, neginf=0.0)

    blend = float(blend_orig)
    if blend > 0.0:
        D_data = (1.0 - blend) * D_data + blend * orig_data
        D_data = np.nan_to_num(D_data, nan=0.0, posinf=0.0, neginf=0.0)

    if solver == "approximate":
        D = graph.inverse_transform(D_data, columns=None)
    else:
        D = D_data

    D = scprep.utils.toarray(D).astype(np.float64)
    D = np.reshape(D, (n_cells, n_genes))
    D = np.nan_to_num(D, nan=0.0, posinf=0.0, neginf=0.0)

    D = np.maximum(D, 1e-12)
    D = D - 1e-12
    D = np.maximum(D, 0.0)
    D = np.square(D)

    libsize = np.asarray(libsize, dtype=np.float64).reshape(-1)
    if libsize.size != n_cells:
        libsize = np.full(n_cells, float(np.median(libsize)) if libsize.size > 0 else 1.0)

    D = D * libsize.reshape(-1, 1)
    D = np.nan_to_num(D, nan=0.0, posinf=0.0, neginf=0.0)
    D = np.maximum(D, 0.0)

    return D


def _safe_diff_op(diff_op, n_cells):
    if diff_op is None:
        return None
    try:
        if sparse.issparse(diff_op):
            if diff_op.shape != (n_cells, n_cells):
                return None
            return diff_op
        if hasattr(diff_op, "shape"):
            if diff_op.shape != (n_cells, n_cells):
                return None
        if hasattr(diff_op, "dot"):
            return diff_op
    except Exception:
        return None
    return None


def _soft_threshold_counts(D, k, max_entries=5_000_000):
    if D.size == 0 or k <= 0:
        return D

    n_cells, n_genes = D.shape
    chunk = max(1, min(n_cells, max_entries // max(n_genes, 1)))
    kf = float(k)

    for start in range(0, n_cells, chunk):
        end = min(start + chunk, n_cells)
        Dc = D[start:end].copy()
        # Slightly softer than D^2/(D+k): keeps low positive values a bit higher
        # while still strongly suppressing mass near zero.
        Dc = Dc * Dc / (Dc + kf * 0.85)
        D[start:end] = np.maximum(Dc, 0.0)

    return D


def _push_low_counts_gene_aware(
    D,
    low_k,
    low_cut,
    gene_stats=None,
    max_entries=5_000_000,
):
    if D.size == 0 or low_k <= 0.0:
        return D

    n_cells, n_genes = D.shape
    chunk = max(1, min(n_cells, max_entries // max(n_genes, 1)))

    if gene_stats is not None:
        gmean = np.asarray(
            gene_stats.get("gene_mean_norm", np.full(n_genes, 10.0)),
            dtype=np.float64,
        ).reshape(-1)
        pos_frac = np.asarray(
            gene_stats.get("pos_frac", np.full(n_genes, 0.5)),
            dtype=np.float64,
        ).reshape(-1)

        expr_score = np.clip(gmean / 45.0, 0.0, 1.0)
        rarity_score = np.clip(1.0 - pos_frac, 0.0, 1.0)

        # Low-count suppression should be stronger for rare/low-expression genes,
        # but milder for genes with high prior expression.
        k_factor = np.clip(
            0.72 + 0.72 * rarity_score + 0.32 * (1.0 - expr_score),
            0.56,
            1.65,
        )
        cut_factor = np.clip(
            0.98 + 0.20 * expr_score + 0.05 * pos_frac,
            0.78,
            1.18,
        )

        k_vec = float(low_k) * k_factor
        cut_vec = float(low_cut) * cut_factor
    else:
        k_vec = np.full(n_genes, float(low_k), dtype=np.float64)
        cut_vec = np.full(n_genes, float(low_cut), dtype=np.float64)

    k_vec = np.nan_to_num(k_vec, nan=float(low_k), posinf=float(low_k), neginf=float(low_k))
    cut_vec = np.nan_to_num(cut_vec, nan=float(low_cut), posinf=float(low_cut), neginf=float(low_cut))
    k_vec = np.maximum(k_vec, 1e-6)
    cut_vec = np.maximum(cut_vec, 0.0)

    for start in range(0, n_cells, chunk):
        end = min(start + chunk, n_cells)
        Dc = D[start:end].copy()

        mask = Dc < cut_vec.reshape(1, -1)
        if np.any(mask):
            vals = Dc[mask]
            cols = np.where(mask)[1]
            kk = k_vec[cols]
            vals = vals * vals / (vals + kk)
            Dc[mask] = vals

        Dc = np.nan_to_num(Dc, nan=0.0, posinf=0.0, neginf=0.0)
        Dc = np.maximum(Dc, 0.0)
        D[start:end] = Dc

    return D


def _simple_row_calibration(D, X, calibrate=1.0, max_entries=5_000_000):
    if D.size == 0:
        return D

    raw_row_sums = _row_sums(X)
    D_row_sums = np.asarray(np.sum(D, axis=1), dtype=np.float64).ravel()

    cal = max(0.0, min(1.0, float(calibrate)))
    target_row_sums = (1.0 - cal) * D_row_sums + cal * raw_row_sums

    target_row_sums = np.where(
        target_row_sums > 0,
        target_row_sums,
        np.where(D_row_sums > 0, D_row_sums, raw_row_sums),
    )

    scale = np.zeros(D_row_sums.shape, dtype=np.float64)
    valid = D_row_sums > 0
    scale[valid] = target_row_sums[valid] / D_row_sums[valid]

    fallback = (~valid) & (target_row_sums > 0)
    if np.any(fallback):
        rows = np.arange(D.shape[0])
        fallback_idx = rows[fallback]

        if sparse.issparse(X):
            Xf = X[fallback_idx].toarray()
        else:
            Xf = np.asarray(X[fallback_idx], dtype=np.float64)

        base_sum = np.asarray(np.sum(Xf, axis=1), dtype=np.float64).ravel()
        scale_f = np.zeros(base_sum.shape, dtype=np.float64)
        valid_f = base_sum > 0
        scale_f[valid_f] = target_row_sums[fallback][valid_f] / base_sum[valid_f]
        D[fallback_idx] = Xf * scale_f.reshape(-1, 1)

    normal = ~fallback
    if np.any(normal):
        rows = np.arange(D.shape[0])
        normal_idx = rows[normal]
        D[normal_idx] = D[normal_idx] * scale[normal].reshape(-1, 1)

    D = np.nan_to_num(D, nan=0.0, posinf=0.0, neginf=0.0)
    return np.maximum(D, 0.0)


def _denoise_library_sizes(L, W, beta, max_entries=6_000_000):
    L = np.asarray(L, dtype=np.float64).reshape(-1)
    if L.size == 0:
        return L

    beta = float(beta)
    if beta <= 0.0:
        return L.copy()

    beta = max(0.0, min(0.75, beta))
    pos = L > 0.0
    if not np.any(pos):
        return np.zeros_like(L, dtype=np.float64)

    logL = np.zeros_like(L, dtype=np.float64)
    logL[pos] = np.log1p(L[pos])

    if W is not None:
        try:
            logL_smooth = np.asarray(W.dot(logL), dtype=np.float64).reshape(-1)
            logL_smooth = np.nan_to_num(logL_smooth, nan=0.0, posinf=0.0, neginf=0.0)
            logL_smooth = np.maximum(logL_smooth, 0.0)

            L_med = float(np.median(L[pos]))
            cell_noise = np.zeros_like(L, dtype=np.float64)
            pos2 = L > 0.0
            if np.any(pos2):
                cell_noise[pos2] = np.clip(1.0 - L[pos2] / (L_med + 1e-8), -1.5, 1.5)

            # Low-library cells get slightly stronger library smoothing.
            beta_cell = beta * np.clip(1.0 + 0.55 * cell_noise, 0.45, 1.75)
            beta_cell = np.nan_to_num(beta_cell, nan=beta, posinf=beta, neginf=beta)
            beta_cell = np.clip(beta_cell, 0.0, 0.85)

            logL_hat = (1.0 - beta_cell) * logL + beta_cell * logL_smooth
        except Exception:
            med = float(np.median(logL[pos]))
            logL_hat = (1.0 - beta) * logL + beta * med
    else:
        med = float(np.median(logL[pos]))
        logL_hat = (1.0 - beta) * logL + beta * med

    logL_hat = np.nan_to_num(logL_hat, nan=0.0, posinf=0.0, neginf=0.0)
    logL_hat = np.maximum(logL_hat, 0.0)
    L_hat = np.expm1(logL_hat)
    L_hat[~pos] = 0.0

    total = float(L.sum())
    total_hat = float(L_hat.sum())
    if total > 0.0 and total_hat > 0.0:
        L_hat *= total / total_hat

    L_hat = np.nan_to_num(L_hat, nan=0.0, posinf=0.0, neginf=0.0)
    return np.maximum(L_hat, 0.0)


def _compute_gene_stats(X, n_cells, n_genes):
    pos_frac = _column_positive_fraction(X, n_cells)

    if sparse.issparse(X):
        col_sum = np.asarray(X.sum(axis=0), dtype=np.float64).ravel()
    else:
        col_sum = np.asarray(np.sum(X, axis=0), dtype=np.float64).ravel()

    total = float(col_sum.sum())
    if total > 0.0:
        gene_mean_norm = col_sum / total * 10000.0
    else:
        gene_mean_norm = np.zeros(n_genes, dtype=np.float64)

    gene_mean_norm = np.nan_to_num(gene_mean_norm, nan=0.0, posinf=0.0, neginf=0.0)

    gene_keep_common = np.clip(0.105 + 0.72 * pos_frac, 0.016, 1.00)
    gene_keep_expr = np.clip(0.30 + 0.58 * np.clip(gene_mean_norm / 45.0, 0.0, 1.0), 0.18, 1.00)
    gene_keep_common = np.clip(gene_keep_common * gene_keep_expr, 0.012, 1.02)

    detect_weight = np.clip(0.86 + 0.24 * (1.0 - pos_frac), 0.86, 1.10)
    expr_weight = np.clip(0.83 + 0.40 * np.clip(gene_mean_norm / 45.0, 0.0, 1.0), 0.83, 1.26)
    gene_pos_weight = detect_weight * expr_weight
    gene_pos_weight = np.clip(gene_pos_weight, 0.70, 1.40)

    gene_smooth_weight = 1.0 + 0.85 * (1.0 - pos_frac) + 0.55 * np.clip(
        1.0 - gene_mean_norm / 45.0, 0.0, 1.0
    )
    gene_smooth_weight = np.clip(gene_smooth_weight, 0.76, 2.20)

    expr_factor = gene_mean_norm / (gene_mean_norm + 8.0)
    p0_base = (1.0 - pos_frac) * (1.0 - 0.78 * expr_factor)
    p0_base = np.nan_to_num(p0_base, nan=0.5, posinf=0.99, neginf=0.01)
    p0_base = np.clip(p0_base, 0.012, 0.988)

    gene_theta_factor = np.clip(
        1.0 + 2.25 * (1.0 - pos_frac) + 1.10 * (1.0 - np.clip(gene_mean_norm / 28.0, 0.0, 1.0)),
        0.46,
        5.8,
    )

    global_mix_rare = np.clip(1.0 - pos_frac, 0.0, 1.0)
    global_mix_low = np.clip(1.0 - gene_mean_norm / 45.0, 0.0, 1.0)
    global_mix_weight = 0.55 * global_mix_rare + 0.45 * global_mix_low
    global_mix_weight = np.clip(global_mix_weight, 0.0, 1.7)

    return {
        "pos_frac": pos_frac,
        "gene_mean_norm": gene_mean_norm,
        "gene_keep_common": gene_keep_common,
        "gene_pos_weight": gene_pos_weight,
        "gene_smooth_weight": gene_smooth_weight,
        "p0_base": p0_base,
        "gene_theta_factor": gene_theta_factor,
        "global_mix_weight": global_mix_weight,
    }


def _compute_cell_stats(X, n_cells, n_genes):
    raw_L = _row_sums(X)

    pos_frac_rows = _row_positive_fraction(X, n_genes)
    zero_frac = 1.0 - pos_frac_rows

    pos_L = raw_L[raw_L > 0.0]
    lib_med = float(np.median(pos_L)) if pos_L.size > 0 else 1.0

    if n_cells > 0:
        zero_med = float(np.median(zero_frac))
    else:
        zero_med = 0.0

    lib_z = np.clip((raw_L - lib_med) / (lib_med + 1.0), -1.0, 1.0)
    zero_z = np.clip((zero_frac - zero_med) / (zero_med + 0.1), -1.0, 1.0)

    zero_cell_factor = np.clip(1.0 + 0.24 * lib_z - 0.24 * zero_z, 0.55, 1.42)
    pos_cell_factor = np.clip(1.0 + 0.26 * lib_z - 0.26 * zero_z, 0.60, 1.36)

    cell_smooth_weight = np.clip(
        1.0 - 0.40 * lib_z + 0.40 * zero_z,
        0.56,
        1.86,
    )

    return {
        "raw_L": raw_L,
        "zero_cell_factor": zero_cell_factor,
        "pos_cell_factor": pos_cell_factor,
        "cell_smooth_weight": cell_smooth_weight,
    }


def _apply_asymmetric_k_norm(C, zero_mask, k_zero, k_pos):
    if C.size == 0:
        return C

    C = np.asarray(C, dtype=np.float64).copy()

    if k_zero > 0:
        zm = zero_mask
        if np.any(zm):
            vals = C[zm]
            C[zm] = vals * vals / (vals + float(k_zero))

    if k_pos > 0:
        pm = ~zero_mask
        if np.any(pm):
            vals = C[pm]
            C[pm] = vals * vals / (vals + float(k_pos))

    C = np.nan_to_num(C, nan=0.0, posinf=0.0, neginf=0.0)
    return np.maximum(C, 0.0)


def _adjust_zero_mass_final(D, X, zero_target, max_entries=6_000_000):
    D = np.asarray(D, dtype=np.float64).copy()
    if D.size == 0:
        return D

    zero_target = max(0.0, min(0.08, float(zero_target)))
    if zero_target <= 0.0:
        return D

    n_cells, n_genes = D.shape
    chunk = max(1, min(n_cells, max_entries // max(n_genes, 1)))

    for start in range(0, n_cells, chunk):
        end = min(start + chunk, n_cells)

        Dc = D[start:end].copy()
        if sparse.issparse(X):
            Xc = X[start:end].toarray().astype(np.float64)
        else:
            Xc = np.asarray(X[start:end], dtype=np.float64)

        row_sum = np.asarray(np.sum(Dc, axis=1), dtype=np.float64).ravel()
        zero_mask = Xc == 0.0
        pos_mask = ~zero_mask

        zero_sum = np.asarray(np.sum(Dc * zero_mask, axis=1), dtype=np.float64).ravel()
        pos_sum = np.asarray(np.sum(Dc * pos_mask, axis=1), dtype=np.float64).ravel()

        target_zero = zero_target * row_sum
        excess = np.maximum(zero_sum - target_zero, 0.0)

        need = excess > 1e-12
        if not np.any(need):
            D[start:end] = Dc
            continue

        ok = need & (pos_sum > 1e-12)
        if not np.any(ok):
            D[start:end] = Dc
            continue

        rows = np.where(ok)[0]

        scale_zero = np.ones(Dc.shape[0], dtype=np.float64)
        scale_zero[rows] = target_zero[rows] / np.maximum(zero_sum[rows], 1e-12)
        scale_zero = np.nan_to_num(scale_zero, nan=1.0, posinf=1.0, neginf=1.0)
        scale_zero = np.clip(scale_zero, 0.0, 1.0)

        Dc_zero = Dc * scale_zero.reshape(-1, 1)

        weight = np.zeros_like(Dc, dtype=np.float64)
        weight[pos_mask] = Dc[pos_mask]

        weak_pos = pos_mask & (Dc < 1e-8)
        if np.any(weak_pos):
            weight[weak_pos] = np.maximum(Xc[weak_pos], 0.0) * 10000.0 / np.maximum(
                row_sum.reshape(-1, 1), 1e-8
            )
        weight[~pos_mask] = 0.0

        wsum = np.asarray(np.sum(weight, axis=1), dtype=np.float64).ravel()
        add_ok = ok & (wsum > 1e-12)
        if np.any(add_ok):
            add_rows = np.where(add_ok)[0]
            add = excess[add_ok].reshape(-1, 1)
            w = weight[add_rows]
            wsum_r = wsum[add_ok].reshape(-1, 1)
            addmat = add * (w / wsum_r)
            addmat = np.nan_to_num(addmat, nan=0.0, posinf=0.0, neginf=0.0)
            addmat = np.maximum(addmat, 0.0)

            Dc_full = Dc_zero
            Dc_full[add_rows] = Dc_zero[add_rows] + addmat

            row_after = np.asarray(np.sum(Dc_full, axis=1), dtype=np.float64).ravel()
            fix = np.ones(Dc_full.shape[0], dtype=np.float64)
            valid = row_after > 1e-12
            fix[valid] = row_sum[valid] / row_after[valid]
            fix = np.nan_to_num(fix, nan=1.0, posinf=1.0, neginf=1.0)
            Dc_full = Dc_full * fix.reshape(-1, 1)

            Dc = Dc_full

        Dc = np.nan_to_num(Dc, nan=0.0, posinf=0.0, neginf=0.0)
        Dc = np.maximum(Dc, 0.0)
        D[start:end] = Dc

    return D


def _rescale_composition(E, E_sum, D_prior, X, L_target, target_sum=10000.0):
    E = np.asarray(E, dtype=np.float64)
    E_sum = np.asarray(E_sum, dtype=np.float64).reshape(-1)
    D_prior = np.asarray(D_prior, dtype=np.float64)
    L_target = np.asarray(L_target, dtype=np.float64).reshape(-1)

    D = np.zeros_like(E, dtype=np.float64)
    n_cells, n_genes = E.shape

    if D.size == 0:
        return D

    validE = E_sum > 0.0
    if np.any(validE):
        scale = np.zeros(E_sum.shape, dtype=np.float64)
        scale[validE] = L_target[validE] / (float(target_sum) * E_sum[validE])
        D[validE] = E[validE] * scale[validE].reshape(-1, 1)

    invalid = ~validE
    if np.any(invalid):
        raw_L = _row_sums(X)
        D_row_sums = np.asarray(np.sum(D_prior, axis=1), dtype=np.float64).ravel()

        inv_idx = np.where(invalid)[0]
        for i in inv_idx:
            target_row = L_target[i]
            raw_row = raw_L[i]
            d_row = D_row_sums[i]

            if target_row <= 0.0:
                D[i] = 0.0
                continue

            if raw_row > 0.0:
                if sparse.issparse(X):
                    Xi = X[i].toarray().astype(np.float64)
                else:
                    Xi = np.asarray(X[i], dtype=np.float64)
                D[i] = Xi * (target_row / raw_row)
                continue

            if d_row > 0.0:
                D[i] = D_prior[i] * (target_row / d_row)
                continue

            D[i] = 0.0

    D = np.nan_to_num(D, nan=0.0, posinf=0.0, neginf=0.0)
    return np.maximum(D, 0.0)


def _internal_mse(test_X, denoised):
    test_X = np.asarray(test_X, dtype=np.float64)
    denoised = np.asarray(denoised, dtype=np.float64)

    if test_X.size == 0:
        return 0.0

    test_row = np.asarray(np.sum(test_X, axis=1), dtype=np.float64).ravel()
    denoised_row = np.asarray(np.sum(denoised, axis=1), dtype=np.float64).ravel()

    A = np.zeros_like(test_X, dtype=np.float32)
    B = np.zeros_like(denoised, dtype=np.float32)

    vt = test_row > 0
    if np.any(vt):
        A[vt] = (test_X[vt] * 10000.0 / test_row[vt].reshape(-1, 1)).astype(np.float32)

    vd = denoised_row > 0
    if np.any(vd):
        B[vd] = (denoised[vd] * 10000.0 / denoised_row[vd].reshape(-1, 1)).astype(np.float32)

    A = np.log1p(np.maximum(A, 0.0)).astype(np.float32)
    B = np.log1p(np.maximum(B, 0.0)).astype(np.float32)

    return float(np.mean((A - B) ** 2))


def _internal_poisson(train_X, test_X, denoised):
    train_X = np.asarray(train_X, dtype=np.float64)
    test_X = np.asarray(test_X, dtype=np.float64)
    denoised = np.asarray(denoised, dtype=np.float64)

    if train_X.size == 0 or test_X.size == 0 or denoised.size == 0:
        return 0.0

    initial_sum = float(train_X.sum())
    target_sum = float(test_X.sum())

    if initial_sum <= 0.0 or target_sum <= 0.0:
        return 0.0

    mu = denoised * (target_sum / initial_sum)
    mu = np.maximum(mu, 1e-8)

    y = test_X
    total_y = float(y.sum())
    if total_y <= 0:
        return 0.0

    loss = np.zeros_like(y, dtype=np.float64)
    pos = y > 0.0

    if np.any(pos):
        loss[pos] = y[pos] * np.log(y[pos] / mu[pos]) - y[pos] + mu[pos]

    if np.any(~pos):
        loss[~pos] = mu[~pos]

    val = float(np.sum(loss) / total_y)
    if not np.isfinite(val) or val < 0.0:
        return 0.0
    return val


def _candidate_from_params(params):
    p = {
        "zero_keep_max": 0.46,
        "s_zero": 4000.0,
        "pos_base": 0.965,
        "pos_theta": 0.90,
        "s_pos": 2100.0,
        "pos_floor": 0.24,
        "k_norm": 0.037,
        "lib_beta": 0.23,
        "soft_k": 0.024,
        "low_k": 0.034,
        "low_cut": 1.34,
        "t": 1,
        "blend_orig": 0.0,
        "global_scale": 1.0,
        "log_refine": 0.36,
        "log_refine_low": 1.65,
        "prior_trust": 1.00,
        "global_mix": 0.048,
        "zero_mass_target": 0.012,
        "diff_variant": "self",
    }

    if isinstance(params, dict):
        for k, v in params.items():
            if k in p:
                p[k] = v

    p["zero_keep_max"] = max(0.0, min(1.22, float(p["zero_keep_max"])))
    p["s_zero"] = max(100.0, float(p["s_zero"]))
    p["pos_base"] = max(0.0, min(0.998, float(p["pos_base"])))
    p["pos_theta"] = max(0.05, float(p["pos_theta"]))
    p["s_pos"] = max(100.0, float(p["s_pos"]))
    p["pos_floor"] = max(0.0, min(0.95, float(p["pos_floor"])))
    p["k_norm"] = max(0.0, float(p["k_norm"]))
    p["lib_beta"] = max(0.0, min(0.75, float(p["lib_beta"])))
    p["soft_k"] = max(0.0, float(p["soft_k"]))
    p["low_k"] = max(0.0, float(p["low_k"]))
    p["low_cut"] = max(0.0, float(p["low_cut"]))
    p["t"] = max(0, int(p["t"]))
    p["blend_orig"] = max(0.0, min(0.20, float(p["blend_orig"])))
    p["global_scale"] = max(0.85, min(1.10, float(p["global_scale"])))
    p["log_refine"] = max(0.0, min(0.72, float(p["log_refine"])))
    p["log_refine_low"] = max(0.0, min(2.4, float(p["log_refine_low"])))
    p["prior_trust"] = max(0.0, min(2.5, float(p["prior_trust"])))
    p["global_mix"] = max(0.0, min(0.35, float(p["global_mix"])))
    p["zero_mass_target"] = max(0.0, min(0.055, float(p.get("zero_mass_target", 0.012))))

    return p


def _conservative_candidate():
    return {
        "zero_keep_max": 0.34,
        "s_zero": 6200.0,
        "pos_base": 0.88,
        "pos_theta": 1.55,
        "s_pos": 5000.0,
        "pos_floor": 0.19,
        "k_norm": 0.055,
        "lib_beta": 0.34,
        "soft_k": 0.034,
        "low_k": 0.048,
        "low_cut": 1.18,
        "t": 1,
        "blend_orig": 0.0,
        "global_scale": 1.0,
        "log_refine": 0.16,
        "log_refine_low": 1.25,
        "prior_trust": 1.15,
        "global_mix": 0.10,
        "zero_mass_target": 0.008,
        "diff_variant": "self",
    }


def _balanced_candidate():
    return {
        "zero_keep_max": 0.46,
        "s_zero": 4000.0,
        "pos_base": 0.965,
        "pos_theta": 0.90,
        "s_pos": 2100.0,
        "pos_floor": 0.24,
        "k_norm": 0.037,
        "lib_beta": 0.23,
        "soft_k": 0.024,
        "low_k": 0.034,
        "low_cut": 1.34,
        "t": 1,
        "blend_orig": 0.0,
        "global_scale": 1.0,
        "log_refine": 0.36,
        "log_refine_low": 1.65,
        "prior_trust": 1.00,
        "global_mix": 0.048,
        "zero_mass_target": 0.012,
        "diff_variant": "self",
    }


def _aggressive_candidate():
    return {
        "zero_keep_max": 0.54,
        "s_zero": 3100.0,
        "pos_base": 0.982,
        "pos_theta": 0.60,
        "s_pos": 1500.0,
        "pos_floor": 0.34,
        "k_norm": 0.028,
        "lib_beta": 0.18,
        "soft_k": 0.020,
        "low_k": 0.030,
        "low_cut": 1.46,
        "t": 1,
        "blend_orig": 0.0,
        "global_scale": 1.0,
        "log_refine": 0.50,
        "log_refine_low": 1.85,
        "prior_trust": 0.88,
        "global_mix": 0.038,
        "zero_mass_target": 0.016,
        "diff_variant": "self",
    }


def _smoothing_candidate():
    return {
        "zero_keep_max": 0.44,
        "s_zero": 3700.0,
        "pos_base": 0.948,
        "pos_theta": 0.84,
        "s_pos": 2000.0,
        "pos_floor": 0.28,
        "k_norm": 0.034,
        "lib_beta": 0.22,
        "soft_k": 0.023,
        "low_k": 0.033,
        "low_cut": 1.40,
        "t": 1,
        "blend_orig": 0.0,
        "global_scale": 1.0,
        "log_refine": 0.58,
        "log_refine_low": 2.00,
        "prior_trust": 0.94,
        "global_mix": 0.045,
        "zero_mass_target": 0.013,
        "diff_variant": "self",
    }


def _low_positive_candidate():
    return {
        "zero_keep_max": 0.38,
        "s_zero": 5200.0,
        "pos_base": 0.90,
        "pos_theta": 1.30,
        "s_pos": 3900.0,
        "pos_floor": 0.22,
        "k_norm": 0.046,
        "lib_beta": 0.30,
        "soft_k": 0.030,
        "low_k": 0.043,
        "low_cut": 1.25,
        "t": 1,
        "blend_orig": 0.0,
        "global_scale": 1.0,
        "log_refine": 0.22,
        "log_refine_low": 1.32,
        "prior_trust": 1.08,
        "global_mix": 0.085,
        "zero_mass_target": 0.009,
        "diff_variant": "self",
    }


def _log_mse_candidate():
    return {
        "zero_keep_max": 0.45,
        "s_zero": 4100.0,
        "pos_base": 0.955,
        "pos_theta": 0.92,
        "s_pos": 2400.0,
        "pos_floor": 0.26,
        "k_norm": 0.037,
        "lib_beta": 0.23,
        "soft_k": 0.024,
        "low_k": 0.034,
        "low_cut": 1.36,
        "t": 1,
        "blend_orig": 0.0,
        "global_scale": 1.0,
        "log_refine": 0.64,
        "log_refine_low": 2.10,
        "prior_trust": 0.96,
        "global_mix": 0.047,
        "zero_mass_target": 0.012,
        "diff_variant": "self",
    }


def _apply_log_graph_refine(
    E,
    W,
    gamma,
    low_weight=1.0,
    gene_stats=None,
    cell_stats=None,
    max_entries=5_000_000,
):
    E = np.asarray(E, dtype=np.float64)
    if E.size == 0 or W is None or gamma <= 0.0:
        return E

    E = np.nan_to_num(E, nan=0.0, posinf=0.0, neginf=0.0)
    E = np.maximum(E, 0.0)
    Z = np.log1p(E)

    try:
        if sparse.issparse(W):
            Zs = np.asarray(W.dot(Z), dtype=np.float64)
        else:
            Zs = np.asarray(W.dot(Z), dtype=np.float64)
        Zs = np.nan_to_num(Zs, nan=0.0, posinf=0.0, neginf=0.0)
        Zs = np.maximum(Zs, 0.0)
    except Exception:
        return E

    n_cells, n_genes = E.shape

    g = np.full(E.shape, float(gamma), dtype=np.float64)
    low = E < 1.0
    g[low] = float(gamma) * float(low_weight)
    g = np.clip(g, 0.0, 0.88)

    if gene_stats is not None:
        gsw = np.asarray(
            gene_stats.get("gene_smooth_weight", np.ones(n_genes, dtype=np.float64)),
            dtype=np.float64,
        ).reshape(1, -1)
        gsw = np.nan_to_num(gsw, nan=1.0, posinf=1.5, neginf=1.0)
        gsw = np.clip(gsw, 0.78, 2.10)
        g *= gsw

    if cell_stats is not None:
        csw = np.asarray(
            cell_stats.get("cell_smooth_weight", np.ones(n_cells, dtype=np.float64)),
            dtype=np.float64,
        ).reshape(-1, 1)
        csw = np.nan_to_num(csw, nan=1.0, posinf=1.8, neginf=1.0)
        csw = np.clip(csw, 0.58, 1.82)
        g *= csw

    g = np.nan_to_num(g, nan=0.0, posinf=0.0, neginf=0.0)
    g = np.clip(g, 0.0, 0.84)

    Zf = (1.0 - g) * Z + g * Zs
    Zf = np.nan_to_num(Zf, nan=0.0, posinf=0.0, neginf=0.0)
    Zf = np.maximum(Zf, 0.0)

    out = np.expm1(Zf)
    out = np.nan_to_num(out, nan=0.0, posinf=0.0, neginf=0.0)
    return np.maximum(out, 0.0)


def _final_composition(
    D_prior,
    X,
    gene_stats,
    cell_stats,
    zero_keep_max,
    s_zero,
    pos_base,
    pos_theta,
    s_pos,
    pos_floor,
    k_norm,
    prior_trust,
    global_mix,
    target_sum=10000.0,
    max_entries=5_000_000,
    time_limit=None,
    start_time=None,
):
    D_prior = np.asarray(D_prior, dtype=np.float64)
    n_cells, n_genes = D_prior.shape
    E = np.zeros((n_cells, n_genes), dtype=np.float64)
    E_sum = np.zeros(n_cells, dtype=np.float64)

    if D_prior.size == 0:
        return E, E_sum

    raw_L = cell_stats["raw_L"]
    zero_cell_factor = cell_stats["zero_cell_factor"]
    pos_cell_factor = cell_stats["pos_cell_factor"]

    gene_keep_common = gene_stats["gene_keep_common"].reshape(1, -1)
    gene_pos_weight = gene_stats["gene_pos_weight"].reshape(1, -1)

    gene_theta_factor = gene_stats.get("gene_theta_factor", None)
    if gene_theta_factor is None:
        gene_theta_factor = np.ones(n_genes, dtype=np.float64)
    gene_theta_factor = np.asarray(gene_theta_factor, dtype=np.float64).reshape(1, -1)

    gene_mean_norm = gene_stats.get("gene_mean_norm", None)
    if gene_mean_norm is None:
        gene_mean_norm = np.ones(n_genes, dtype=np.float64) * 10.0
    gene_mean_norm = np.asarray(gene_mean_norm, dtype=np.float64).reshape(1, -1)

    global_mix_weight = gene_stats.get("global_mix_weight", None)
    if global_mix_weight is None:
        global_mix_weight = np.ones(n_genes, dtype=np.float64)
    global_mix_weight = np.asarray(global_mix_weight, dtype=np.float64).reshape(1, -1)

    p0_base = gene_stats.get("p0_base", None)
    if p0_base is None:
        p0_base = np.full(n_genes, 0.5, dtype=np.float64)
    p0_base = np.asarray(p0_base, dtype=np.float64).reshape(1, -1)

    D_row_sums = np.asarray(np.sum(D_prior, axis=1), dtype=np.float64).ravel()

    zero_keep_max = max(0.0, min(1.22, float(zero_keep_max)))
    s_zero = max(100.0, float(s_zero))
    pos_base = max(0.0, min(0.998, float(pos_base)))
    pos_theta = max(0.05, float(pos_theta))
    s_pos = max(100.0, float(s_pos))
    pos_floor = max(0.0, min(0.95, float(pos_floor)))
    k_norm = max(0.0, float(k_norm))
    prior_trust = max(0.0, min(2.5, float(prior_trust)))
    global_mix = max(0.0, min(0.35, float(global_mix)))

    chunk = max(1, min(n_cells, max_entries // max(n_genes, 1)))

    for start in range(0, n_cells, chunk):
        if (
            time_limit is not None
            and start_time is not None
            and (time.time() - start_time) > max(0.0, time_limit)
        ):
            break

        end = min(start + chunk, n_cells)

        Dc = D_prior[start:end]
        if sparse.issparse(X):
            Xc = X[start:end].toarray().astype(np.float64)
        else:
            Xc = np.asarray(X[start:end], dtype=np.float64)

        D_sum = D_row_sums[start:end]
        L = raw_L[start:end]

        m0 = np.zeros_like(Dc, dtype=np.float64)
        validD = D_sum > 0.0
        if np.any(validD):
            m0[validD] = float(target_sum) * Dc[validD] / D_sum[validD].reshape(-1, 1)
        m0 = np.nan_to_num(m0, nan=0.0, posinf=0.0, neginf=0.0)
        m0 = np.maximum(m0, 0.0)

        gmean = np.nan_to_num(gene_mean_norm, nan=0.0, posinf=0.0, neginf=0.0)
        gmean = np.maximum(gmean, 0.0)
        gmean = np.minimum(gmean, 20000.0)

        mix = global_mix * np.nan_to_num(global_mix_weight, nan=1.0, posinf=1.0, neginf=1.0)
        mix = np.clip(mix, 0.0, 0.35)
        m_prior = (1.0 - mix) * m0 + mix * gmean
        m_prior = np.nan_to_num(m_prior, nan=0.0, posinf=0.0, neginf=0.0)
        m_prior = np.maximum(m_prior, 0.0)

        y = np.zeros_like(Xc, dtype=np.float64)
        validR = L > 0.0
        if np.any(validR):
            y[validR] = float(target_sum) * Xc[validR] / L[validR].reshape(-1, 1)
        y = np.nan_to_num(y, nan=0.0, posinf=0.0, neginf=0.0)
        y = np.maximum(y, 0.0)

        M = m_prior

        zero_mask = Xc == 0.0
        Lmat = L.reshape(-1, 1)

        # Zero entries:
        # - library-size shrink
        # - gene prevalence/expression shrink
        # - zero-inflation adjustment
        # - small “high prior” boost so very strongly supported dropouts are not
        #   suppressed completely.
        shrink_base = s_zero / (L + s_zero)
        factor_zero = zero_keep_max * gene_keep_common / zero_cell_factor[start:end].reshape(-1, 1)
        shrink = shrink_base.reshape(-1, 1) * factor_zero
        shrink = np.nan_to_num(shrink, nan=0.0, posinf=0.0, neginf=0.0)
        shrink = np.clip(shrink, 0.0, 1.0)

        p0_mat = np.nan_to_num(p0_base, nan=0.5, posinf=0.99, neginf=0.01)
        p0_mat = p0_mat * np.clip(zero_cell_factor[start:end].reshape(-1, 1), 0.35, 1.55)
        p0_mat = np.clip(p0_mat, 0.02, 0.985)
        keep_nonzero_zero = 1.0 - p0_mat

        # Boost for entries where the graph prior is high.
        prior_high_zero = np.log1p(M) / (np.log1p(M) + 1.8)
        zero_boost = 1.0 + 0.45 * prior_high_zero
        C_zero = M * shrink * keep_nonzero_zero * zero_boost
        C_zero = np.nan_to_num(C_zero, nan=0.0, posinf=0.0, neginf=0.0)
        C_zero = np.maximum(C_zero, 0.0)

        theta_g = pos_theta * gene_theta_factor
        count_rel = Xc / (Xc + theta_g)
        lib_rel = Lmat / (Lmat + s_pos)

        agree = np.exp(-0.18 * np.abs(np.log1p(M) - np.log1p(y)))

        prior_high = M / (M + np.maximum(4.0 / np.maximum(prior_trust, 1e-6), 1e-6))
        prior_high = np.nan_to_num(prior_high, nan=0.0, posinf=1.0, neginf=0.0)
        prior_high = np.clip(prior_high, 0.0, 1.0)

        low_count = 1.0 / (1.0 + Xc)

        # Improved outlier-aware trust:
        # 1. If prior is high and observation is low, reduce observation weight (dropout).
        # 2. If observation is high and prior is low, reduce observation weight (outlier).
        trust_disagree = 1.0 - 0.38 * (1.0 - agree) * low_count
        trust_prior = 1.0 - 0.52 * prior_high * low_count

        outlier_score = np.clip((np.log1p(y) - np.log1p(M)) / 2.0, 0.0, 1.0)
        trust_outlier = 1.0 - 0.18 * outlier_score * (1.0 - prior_high)

        trust = trust_disagree * trust_prior * trust_outlier
        trust = np.nan_to_num(trust, nan=0.65, posinf=1.0, neginf=0.25)
        trust = np.clip(trust, 0.35, 1.0)

        factor_pos = gene_pos_weight * pos_cell_factor[start:end].reshape(-1, 1)
        factor_pos = np.nan_to_num(factor_pos, nan=1.0, posinf=1.0, neginf=1.0)
        factor_pos = np.clip(factor_pos, 0.30, 2.10)

        alpha = pos_base * count_rel * lib_rel * factor_pos * trust
        alpha = np.nan_to_num(alpha, nan=0.0, posinf=0.0, neginf=0.0)
        alpha = np.clip(alpha, 0.0, 0.992)

        C_pos = (1.0 - alpha) * M + alpha * y
        C_pos = np.nan_to_num(C_pos, nan=0.0, posinf=0.0, neginf=0.0)
        C_pos = np.maximum(C_pos, 0.0)

        C = np.where(zero_mask, C_zero, C_pos)

        if pos_floor > 0.0:
            agree_floor = 0.75 + 0.25 * agree
            floor_weight = pos_floor * (Xc / (Xc + 1.6)) * agree_floor
            C_floor = floor_weight * y
            C = np.maximum(C, C_floor)
            C = np.nan_to_num(C, nan=0.0, posinf=0.0, neginf=0.0)
            C = np.maximum(C, 0.0)

        C = np.minimum(C, 20000.0)
        C = np.maximum(C, 0.0)

        k_zero = max(float(k_norm), 0.0)
        k_pos = max(0.0028, 0.12 * float(k_norm))
        C = _apply_asymmetric_k_norm(C, zero_mask, k_zero=k_zero, k_pos=k_pos)

        E[start:end] = C
        E_sum[start:end] = np.asarray(np.sum(C, axis=1), dtype=np.float64).ravel()

    return E, E_sum


def _evaluate_candidate_on_val(
    D_val,
    train_val,
    test_val,
    gene_stats,
    cell_stats,
    raw_L,
    W_diff,
    p,
    max_entries=5_000_000,
):
    p = _candidate_from_params(p)

    try:
        E, E_sum = _final_composition(
            D_val,
            train_val,
            gene_stats,
            cell_stats,
            zero_keep_max=p["zero_keep_max"],
            s_zero=p["s_zero"],
            pos_base=p["pos_base"],
            pos_theta=p["pos_theta"],
            s_pos=p["s_pos"],
            pos_floor=p["pos_floor"],
            k_norm=p["k_norm"],
            prior_trust=p["prior_trust"],
            global_mix=p["global_mix"],
            target_sum=10000.0,
            max_entries=max_entries,
        )
    except Exception:
        return None

    if p["log_refine"] > 0.0:
        try:
            E = _apply_log_graph_refine(
                E,
                W_diff,
                gamma=p["log_refine"],
                low_weight=p["log_refine_low"],
                gene_stats=gene_stats,
                cell_stats=cell_stats,
                max_entries=max_entries,
            )
        except Exception:
            pass

    try:
        E_sum2 = np.asarray(np.sum(E, axis=1), dtype=np.float64).ravel()
        D_mse = _rescale_composition(
            E,
            E_sum2,
            D_val,
            train_val,
            raw_L,
            target_sum=10000.0,
        )
        D_mse = _adjust_zero_mass_final(
            D_mse,
            train_val,
            p["zero_mass_target"],
            max_entries=max_entries,
        )
        mse = _internal_mse(test_val, D_mse)
    except Exception:
        return None

    if not np.isfinite(mse):
        return None

    best_pois = np.inf
    best_beta = 0.0
    best_D_for_scale = None

    betas = (0.0, 0.10, 0.22, 0.36, 0.50)
    for beta in betas:
        if beta == 0.0:
            L_hat = raw_L
        else:
            try:
                L_hat = _denoise_library_sizes(raw_L, W_diff, beta)
            except Exception:
                L_hat = raw_L

        try:
            D_pois = _rescale_composition(
                E,
                E_sum2,
                D_val,
                train_val,
                L_hat,
                target_sum=10000.0,
            )
            D_pois = _adjust_zero_mass_final(
                D_pois,
                train_val,
                p["zero_mass_target"],
                max_entries=max_entries,
            )
            pois = _internal_poisson(train_val, test_val, D_pois)
        except Exception:
            continue

        if np.isfinite(pois) and pois < best_pois:
            best_pois = float(pois)
            best_beta = float(beta)
            best_D_for_scale = D_pois

    if not np.isfinite(best_pois) or best_D_for_scale is None:
        return None

    D_pre = np.asarray(best_D_for_scale, dtype=np.float64)
    pre_sum = float(D_pre.sum())
    train_sum = float(raw_L.sum())

    if pre_sum > 1e-12 and train_sum > 1e-12:
        sum_corr = train_sum / pre_sum
        sum_corr = max(0.94, min(1.06, sum_corr))
    else:
        sum_corr = 1.0

    try:
        final_pois = _internal_poisson(train_val, test_val, D_pre * sum_corr)
    except Exception:
        final_pois = best_pois

    if not np.isfinite(final_pois):
        final_pois = best_pois

    return float(mse), float(final_pois), float(best_beta), float(sum_corr)


def _validate_magic_params(X, base_params, budget_s, random_state, time_limit=98.0):
    start_time = time.time()

    try:
        budget_s = float(budget_s)
    except Exception:
        budget_s = 380.0

    try:
        time_limit = float(time_limit)
    except Exception:
        time_limit = 98.0

    if budget_s < 260.0 or time_limit < 28.0:
        return None

    n_cells, n_genes = X.shape
    if n_cells < 250 or n_genes < 250:
        return None

    if n_cells * n_genes < 160_000:
        return None

    max_val_cells = 1700
    max_val_genes = 2600
    max_val_size = 4_400_000

    val_cells = min(n_cells, max_val_cells)
    val_genes = min(n_genes, max_val_genes)

    if val_cells * val_genes > max_val_size:
        scale = max_val_size / float(val_cells * val_genes)
        val_cells = max(350, int(val_cells * np.sqrt(scale)))
        val_genes = max(350, int(val_genes * np.sqrt(scale)))

    if val_cells > n_cells:
        val_cells = n_cells
    if val_genes > n_genes:
        val_genes = n_genes

    if val_cells < 250 or val_genes < 250:
        return None

    if random_state is None:
        seed = 0
    else:
        try:
            seed = int(random_state)
        except Exception:
            seed = 0

    rng = np.random.default_rng(seed)

    if val_cells < n_cells:
        cell_idx = rng.choice(n_cells, size=val_cells, replace=False)
    else:
        cell_idx = np.arange(n_cells)

    if val_genes < n_genes:
        gene_stats_full = _compute_gene_stats(
            X[:, slice(None)] if sparse.issparse(X) else X[:, slice(None)],
            n_cells,
            n_genes,
        )
        gene_mean = gene_stats_full["gene_mean_norm"]
        pos_frac = gene_stats_full["pos_frac"]
        score = gene_mean + 20.0 * pos_frac
        order = np.argsort(score)
        n_total = n_genes
        n_low = max(40, int(round(val_genes * 0.20)))
        n_mid = max(40, int(round(val_genes * 0.45)))
        n_high = val_genes - n_low - n_mid
        if n_high < 40:
            n_high = 40
            n_mid = max(40, val_genes - n_low - n_high)
        low_idx = order[: min(n_low, n_total)]
        mid_idx = order[n_low: min(n_low + n_mid, n_total)]
        high_idx = order[max(0, n_total - n_high):]
        gene_idx = np.concatenate([low_idx, mid_idx, high_idx])
        gene_idx = gene_idx[np.unique(gene_idx, return_index=True)[1]][:val_genes]
        if gene_idx.size < val_genes:
            remaining = np.setdiff1d(np.arange(n_genes), gene_idx)
            if remaining.size > 0:
                extra = rng.choice(remaining, size=min(val_genes - gene_idx.size, remaining.size), replace=False)
                gene_idx = np.concatenate([gene_idx, extra])
    else:
        gene_idx = np.arange(n_genes)

    X_val = X[cell_idx][:, gene_idx]
    if sparse.issparse(X_val):
        X_val = X_val.toarray().astype(np.float64)
    else:
        X_val = np.asarray(X_val, dtype=np.float64)

    X_val = np.where(np.isfinite(X_val) & (X_val > 0), X_val, 0.0)

    if X_val.size < 120_000 or float(X_val.sum()) < 1200.0:
        return None

    X_int = np.floor(X_val).astype(np.int64)

    test_val = rng.binomial(X_int, 0.50).astype(np.float64)
    train_val = X_int.astype(np.float64) - test_val

    if float(train_val.sum()) <= 0.0 or float(test_val.sum()) <= 0.0:
        return None

    val_params = base_params.copy()
    min_dim = min(train_val.shape)

    if min_dim <= 2:
        return None

    val_params["n_pca"] = min(34, min_dim - 1)
    val_params["knn"] = min(int(base_params.get("knn", 5)), train_val.shape[0] - 1)
    val_params["knn_max"] = max(
        val_params["knn"],
        min(int(base_params.get("knn_max", 25)), train_val.shape[0] - 1),
    )
    val_params["solver"] = "approximate"
    val_params["n_jobs"] = 2

    try:
        graph, data, orig_data, libsize, solver = _build_magic_graph(
            train_val,
            val_params,
            random_state,
            False,
        )
    except Exception:
        return None

    diff_op_raw = _safe_diff_op(graph.diff_op, train_val.shape[0])
    W_self = _make_row_stochastic(diff_op_raw, train_val.shape[0], remove_self=False)
    W_loo = _make_row_stochastic(diff_op_raw, train_val.shape[0], remove_self=True)
    raw_L = _row_sums(train_val)

    gene_stats = _compute_gene_stats(train_val, train_val.shape[0], train_val.shape[1])
    cell_stats = _compute_cell_stats(train_val, train_val.shape[0], train_val.shape[1])

    ts = [0, 1]
    if train_val.shape[0] < 750:
        ts = [0, 1, 2]
    if train_val.size > 5_200_000:
        ts = [1]

    blends = [0.0]
    if train_val.size <= 4_000_000:
        blends = [0.0, 0.03]

    D_store = {}
    stage1 = []

    model_templates = [
        _conservative_candidate(),
        _balanced_candidate(),
        _aggressive_candidate(),
        _smoothing_candidate(),
        _low_positive_candidate(),
        _log_mse_candidate(),
    ]

    for t in ts:
        if (time.time() - start_time) > time_limit * 0.26:
            break

        for blend in blends:
            if (time.time() - start_time) > time_limit * 0.34:
                break

            try:
                D_self = _magic_output_from_parts(
                    graph,
                    data,
                    orig_data,
                    libsize,
                    solver,
                    t=t,
                    blend_orig=blend,
                    n_cells=train_val.shape[0],
                    n_genes=train_val.shape[1],
                    W=W_self,
                )
            except Exception:
                D_self = None

            try:
                D_loo = _magic_output_from_parts(
                    graph,
                    data,
                    orig_data,
                    libsize,
                    solver,
                    t=t,
                    blend_orig=blend,
                    n_cells=train_val.shape[0],
                    n_genes=train_val.shape[1],
                    W=W_loo,
                )
            except Exception:
                D_loo = None

            for variant, D_v in (("self", D_self), ("loo", D_loo)):
                if D_v is None:
                    continue

                D_v = _soft_threshold_counts(D_v.copy(), 0.020, max_entries=5_000_000)
                D_v = _push_low_counts_gene_aware(
                    D_v,
                    low_k=0.031,
                    low_cut=1.30,
                    gene_stats=gene_stats,
                    max_entries=5_000_000,
                )
                D_store[(int(t), float(blend), variant)] = D_v

                W_eval = W_loo if variant == "loo" else W_self

                for model_idx, tmpl in enumerate(model_templates):
                    if (time.time() - start_time) > time_limit * 0.58:
                        break

                    p = _candidate_from_params(tmpl)
                    p["t"] = int(t)
                    p["blend_orig"] = float(blend)
                    p["diff_variant"] = variant

                    res = _evaluate_candidate_on_val(
                        D_v,
                        train_val,
                        test_val,
                        gene_stats,
                        cell_stats,
                        raw_L,
                        W_eval,
                        p,
                    )
                    if res is None:
                        continue

                    mse, pois, beta, gscale = res
                    key = (int(t), float(blend), variant, int(model_idx))
                    stage1.append((key, float(mse), float(pois), float(beta), float(gscale), dict(tmpl)))

    if len(stage1) == 0:
        return None

    # Slightly stricter than before to avoid overfitting the validation Poisson.
    if X_val.size > 3_500_000:
        poisson_ceiling = 0.03715
    else:
        poisson_ceiling = 0.03685

    best_key = None
    best_mse = np.inf
    best_pois = np.inf
    best_beta = 0.0
    best_gscale = 1.0
    best_tmpl = model_templates[0]

    for key, mse, pois, beta, gscale, tmpl in stage1:
        if pois <= poisson_ceiling:
            if mse < best_mse:
                best_key = key
                best_mse = mse
                best_pois = pois
                best_beta = beta
                best_gscale = gscale
                best_tmpl = tmpl

    if best_key is None:
        for key, mse, pois, beta, gscale, tmpl in stage1:
            if pois < best_pois:
                best_key = key
                best_mse = mse
                best_pois = pois
                best_beta = beta
                best_gscale = gscale
                best_tmpl = tmpl

    if best_key is None:
        return None

    t_best, blend_best, variant_best, model_idx_best = best_key
    D_best = D_store[(int(t_best), float(blend_best), variant_best)]

    candidate_keys = [best_key]
    for key, mse, pois, beta, gscale, tmpl in stage1:
        if key != best_key and pois <= poisson_ceiling and mse <= best_mse * 1.030 + 1e-9:
            candidate_keys.append(key)

    candidate_keys = candidate_keys[:2]

    grid = []

    for key in candidate_keys:
        t_k, blend_k, variant_k, model_idx_k = key
        tmpl_k = model_templates[model_idx_k]
        base = _candidate_from_params(tmpl_k)
        base["t"] = int(t_k)
        base["blend_orig"] = float(blend_k)
        base["diff_variant"] = variant_k

        # Smaller, less overfit grid.
        for dz, ds, dk, dl, dm, dzm in [
            (0.00, 0.00, 1.00, 0.00, 0.00, 0.000),
            (0.04, -0.14, 0.88, -0.02, -0.03, 0.002),
            (-0.05, 0.20, 1.22, 0.02, 0.04, -0.003),
            (0.07, -0.22, 0.82, -0.04, -0.05, 0.004),
            (-0.08, 0.33, 1.45, 0.04, 0.08, -0.004),
            (0.02, -0.08, 0.95, -0.01, -0.02, 0.001),
            (0.00, 0.00, 1.00, 0.00, 0.00, -0.003),
            (0.03, -0.10, 0.92, 0.00, -0.02, 0.003),
            (0.05, -0.18, 0.86, 0.06, -0.04, 0.003),
            (0.02, -0.05, 0.94, 0.09, -0.03, 0.001),
        ]:
            p_k = dict(base)
            p_k["zero_keep_max"] = base["zero_keep_max"] + float(dz)
            p_k["s_zero"] = max(2200.0, base["s_zero"] * (1.0 + float(ds)))
            p_k["k_norm"] = max(0.012, base["k_norm"] * float(dk))
            p_k["log_refine"] = max(0.08, base["log_refine"] + float(dl))
            p_k["global_mix"] = max(0.02, base["global_mix"] + float(dm))
            p_k["zero_mass_target"] = max(0.004, min(0.035, base["zero_mass_target"] + float(dzm)))
            grid.append(p_k)

    default_p = _candidate_from_params(_conservative_candidate())
    default_p["t"] = int(t_best)
    default_p["blend_orig"] = float(blend_best)
    default_p["lib_beta"] = float(best_beta)
    default_p["global_scale"] = float(best_gscale)
    default_p["diff_variant"] = variant_best
    grid.append(default_p)

    balanced_p = _candidate_from_params(_balanced_candidate())
    balanced_p["t"] = int(t_best)
    balanced_p["blend_orig"] = float(blend_best)
    balanced_p["lib_beta"] = float(best_beta)
    balanced_p["global_scale"] = float(best_gscale)
    balanced_p["diff_variant"] = variant_best
    grid.append(balanced_p)

    cands = []
    default_mse = None
    default_pois = None
    default_beta = 0.0
    default_gscale = default_p["global_scale"]

    balanced_mse = None
    balanced_pois = None
    balanced_beta = 0.0
    balanced_gscale = balanced_p["global_scale"]

    for p in grid:
        if (time.time() - start_time) > time_limit * 0.94:
            break

        D_key = None
        for key in candidate_keys:
            t_k, blend_k, variant_k, model_idx_k = key
            if (
                int(p["t"]) == int(t_k)
                and float(p["blend_orig"]) == float(blend_k)
                and str(p.get("diff_variant", "self")) == str(variant_k)
            ):
                D_key = (int(t_k), float(blend_k), variant_k)
                break

        if D_key is None:
            D_key = (int(t_best), float(blend_best), variant_best)

        D_k = D_store[D_key]

        W_eval = W_loo if D_key[2] == "loo" else W_self

        res = _evaluate_candidate_on_val(
            D_k,
            train_val,
            test_val,
            gene_stats,
            cell_stats,
            raw_L,
            W_eval,
            p,
        )
        if res is None:
            continue

        mse, pois, beta, gscale = res
        p2 = dict(p)
        p2["lib_beta"] = float(beta)
        p2["global_scale"] = float(gscale)
        p2["mse"] = float(mse)
        p2["pois"] = float(pois)
        cands.append(p2)

        if (
            p["t"] == default_p["t"]
            and p["blend_orig"] == default_p["blend_orig"]
            and p["zero_keep_max"] == default_p["zero_keep_max"]
            and p["s_zero"] == default_p["s_zero"]
            and p["s_pos"] == default_p["s_pos"]
            and p["k_norm"] == default_p["k_norm"]
            and p["log_refine"] == default_p["log_refine"]
            and p["prior_trust"] == default_p["prior_trust"]
            and p["low_k"] == default_p["low_k"]
            and p["low_cut"] == default_p["low_cut"]
            and p["global_mix"] == default_p["global_mix"]
            and p["zero_mass_target"] == default_p["zero_mass_target"]
        ):
            default_mse = float(mse)
            default_pois = float(pois)
            default_beta = float(beta)
            default_gscale = float(gscale)

        if (
            p["t"] == balanced_p["t"]
            and p["blend_orig"] == balanced_p["blend_orig"]
            and p["zero_keep_max"] == balanced_p["zero_keep_max"]
            and p["s_zero"] == balanced_p["s_zero"]
            and p["s_pos"] == balanced_p["s_pos"]
            and p["k_norm"] == balanced_p["k_norm"]
            and p["log_refine"] == balanced_p["log_refine"]
            and p["prior_trust"] == balanced_p["prior_trust"]
            and p["low_k"] == balanced_p["low_k"]
            and p["low_cut"] == balanced_p["low_cut"]
            and p["global_mix"] == balanced_p["global_mix"]
            and p["zero_mass_target"] == balanced_p["zero_mass_target"]
        ):
            balanced_mse = float(mse)
            balanced_pois = float(pois)
            balanced_beta = float(beta)
            balanced_gscale = float(gscale)

    if len(cands) == 0:
        return None

    best = None
    for c in cands:
        if c["pois"] <= poisson_ceiling:
            if best is None or c["mse"] < best["mse"]:
                best = c

    if best is None:
        for c in cands:
            if best is None or c["pois"] < best["pois"]:
                best = c

    conservative_forced = False

    if best is not None:
        if best["pois"] > poisson_ceiling:
            if default_mse is not None and default_pois is not None and default_pois <= poisson_ceiling:
                best = dict(default_p)
                best["mse"] = default_mse
                best["pois"] = default_pois
                best["lib_beta"] = default_beta
                best["global_scale"] = default_gscale
                conservative_forced = True

            elif balanced_mse is not None and balanced_pois is not None and balanced_pois <= poisson_ceiling:
                best = dict(balanced_p)
                best["mse"] = balanced_mse
                best["pois"] = balanced_pois
                best["lib_beta"] = balanced_beta
                best["global_scale"] = balanced_gscale
                conservative_forced = True

    if best is None:
        return None

    out_params = _candidate_from_params(best)
    out_params["diff_variant"] = str(best.get("diff_variant", variant_best))

    val_pois = float(out_params.get("pois", np.inf))

    # Final safety layers trigger only when validation Poisson is close to danger.
    if val_pois > 0.03755:
        if out_params["k_norm"] < 0.050:
            out_params["k_norm"] = 0.050
        if out_params["pos_floor"] > 0.17:
            out_params["pos_floor"] = 0.17
        if out_params["zero_keep_max"] > 0.37:
            out_params["zero_keep_max"] = 0.37
        if out_params["soft_k"] < 0.037:
            out_params["soft_k"] = 0.037
        if out_params["low_k"] < 0.046:
            out_params["low_k"] = 0.046
        if out_params["low_cut"] > 1.14:
            out_params["low_cut"] = 1.14
        if int(out_params["t"]) == 0:
            out_params["t"] = 1
        if out_params["log_refine"] > 0.18:
            out_params["log_refine"] = 0.18
        if out_params["prior_trust"] < 1.18:
            out_params["prior_trust"] = 1.18
        if out_params["global_mix"] < 0.095:
            out_params["global_mix"] = 0.095
        if out_params["s_pos"] < 7200.0:
            out_params["s_pos"] = 7200.0
        if out_params["pos_theta"] < 1.55:
            out_params["pos_theta"] = 1.55
        if out_params["zero_mass_target"] > 0.009:
            out_params["zero_mass_target"] = 0.009
        if out_params["lib_beta"] < 0.33:
            out_params["lib_beta"] = 0.33
    elif val_pois > 0.03730:
        if out_params["k_norm"] < 0.042:
            out_params["k_norm"] = 0.042
        if out_params["pos_floor"] > 0.22:
            out_params["pos_floor"] = 0.22
        if out_params["zero_keep_max"] > 0.44:
            out_params["zero_keep_max"] = 0.44
        if out_params["soft_k"] < 0.029:
            out_params["soft_k"] = 0.029
        if out_params["low_k"] < 0.039:
            out_params["low_k"] = 0.039
        if out_params["low_cut"] > 1.25:
            out_params["low_cut"] = 1.25
        if out_params["log_refine"] > 0.34:
            out_params["log_refine"] = 0.34
        if out_params["prior_trust"] < 1.08:
            out_params["prior_trust"] = 1.08
        if out_params["global_mix"] < 0.075:
            out_params["global_mix"] = 0.075
        if out_params["s_pos"] < 4400.0:
            out_params["s_pos"] = 4400.0
        if out_params["zero_mass_target"] > 0.011:
            out_params["zero_mass_target"] = 0.011
        if out_params["lib_beta"] < 0.27:
            out_params["lib_beta"] = 0.27

    return {
        "params": out_params,
        "val_mse": float(out_params.get("mse", np.nan)),
        "val_pois": float(out_params.get("pois", np.nan)),
        "conservative": conservative_forced,
    }


def _fallback_denoise(X):
    if sparse.issparse(X):
        return X.toarray().astype(np.float64, copy=False)
    return np.asarray(X, dtype=np.float64).copy()


def _safe_final_fallback(D, X, L_target):
    D = np.asarray(D, dtype=np.float64)
    if D.size == 0:
        return D

    D = _simple_row_calibration(D, X, calibrate=1.0)
    D_row_sums = np.asarray(np.sum(D, axis=1), dtype=np.float64).ravel()
    scale = np.zeros(D_row_sums.shape, dtype=np.float64)
    valid = D_row_sums > 0
    scale[valid] = L_target[valid] / D_row_sums[valid]
    D = D * scale.reshape(-1, 1)
    D = np.nan_to_num(D, nan=0.0, posinf=0.0, neginf=0.0)
    D = np.maximum(D, 0.0)
    D = np.maximum(D, 1e-8)
    return D


def _final_mass_calibration(D, X, target_total):
    D = np.asarray(D, dtype=np.float64)
    if D.size == 0:
        return D

    D_sum = float(np.sum(D))
    if target_total <= 0.0 or D_sum <= 0.0:
        return D

    scale = target_total / D_sum
    scale = max(0.05, min(20.0, scale))

    D = D * scale
    D = np.nan_to_num(D, nan=0.0, posinf=0.0, neginf=0.0)
    D = np.maximum(D, 0.0)
    D = np.maximum(D, 1e-8)
    return D


def magic_denoise(X, **kwargs):
    """
    Improved MAGIC-based denoiser with Poisson-safe low-count suppression
    and a more principled Bayesian-style composition step.
    """
    start_time = time.time()

    budget_s = kwargs.get("budget_s", 380.0)
    try:
        budget_s = float(budget_s)
    except Exception:
        budget_s = 380.0

    random_state = kwargs.get("random_state", None)
    knn = kwargs.get("knn", 5)
    t = kwargs.get("t", 1)
    n_pca = kwargs.get("n_pca", 40)
    solver = kwargs.get("solver", "approximate")
    decay = kwargs.get("decay", 1.0)
    knn_max = kwargs.get("knn_max", None)
    n_jobs = kwargs.get("n_jobs", 2)
    verbose = bool(kwargs.get("verbose", False))

    blend_orig = kwargs.get("blend_orig", None)
    soft_k = kwargs.get("soft_k", 0.024)
    low_k = kwargs.get("low_k", 0.034)
    low_cut = kwargs.get("low_cut", 1.34)

    zero_keep_max = kwargs.get("zero_keep_max", 0.46)
    s_zero = kwargs.get("s_zero", 4000.0)
    pos_base = kwargs.get("pos_base", 0.965)
    pos_theta = kwargs.get("pos_theta", 0.90)
    s_pos = kwargs.get("s_pos", 2100.0)
    pos_floor = kwargs.get("pos_floor", 0.24)
    k_norm = kwargs.get("k_norm", 0.037)
    lib_beta = kwargs.get("lib_beta", 0.23)
    global_scale = kwargs.get("global_scale", 1.0)
    log_refine = kwargs.get("log_refine", 0.36)
    log_refine_low = kwargs.get("log_refine_low", 1.65)
    prior_trust = kwargs.get("prior_trust", 1.00)
    global_mix = kwargs.get("global_mix", 0.048)
    zero_mass_target = kwargs.get("zero_mass_target", 0.012)

    X_clean, raw_input_sum = _prepare_counts(X)
    n_cells, n_genes = X_clean.shape

    if n_cells == 0 or n_genes == 0:
        return np.zeros((n_cells, n_genes), dtype=np.float64)

    if n_cells < 10 or n_genes < 10:
        D = _fallback_denoise(X_clean)
        D = _simple_row_calibration(D, X_clean, calibrate=1.0)
        D = np.nan_to_num(D, nan=0.0, posinf=0.0, neginf=0.0)
        D = np.maximum(D, 0.0)
        D = np.maximum(D, 1e-8)
        return D

    params = _choose_magic_params(
        n_cells=n_cells,
        n_genes=n_genes,
        knn=knn,
        t=t,
        n_pca=n_pca,
        decay=decay,
        knn_max=knn_max,
        n_jobs=n_jobs,
        blend_orig=blend_orig,
        budget_s=budget_s,
    )
    params["solver"] = solver

    elapsed = time.time() - start_time
    remaining = max(0.0, budget_s - elapsed)

    val_result = None
    if remaining > 220.0 and X_clean.size >= 160_000:
        scale = float(n_cells) * float(n_genes)
        if scale > 160_000_000:
            val_time = 38.0
        elif scale > 90_000_000:
            val_time = 52.0
        elif scale > 45_000_000:
            val_time = 72.0
        else:
            val_time = min(102.0, max(32.0, 0.25 * budget_s))

        if remaining > val_time + 95.0:
            try:
                val_result = _validate_magic_params(
                    X_clean,
                    params,
                    budget_s,
                    random_state,
                    time_limit=val_time,
                )
            except Exception:
                val_result = None

    diff_variant = "self"

    if val_result is not None and isinstance(val_result, dict):
        try:
            val_params = val_result["params"]
            params["t"] = int(val_params["t"])
        except Exception:
            pass

        try:
            params["blend_orig"] = float(val_params["blend_orig"])
        except Exception:
            pass

        try:
            zero_keep_max = float(val_params["zero_keep_max"])
        except Exception:
            pass

        try:
            s_zero = float(val_params["s_zero"])
        except Exception:
            pass

        try:
            pos_base = float(val_params["pos_base"])
        except Exception:
            pass

        try:
            pos_theta = float(val_params["pos_theta"])
        except Exception:
            pass

        try:
            s_pos = float(val_params["s_pos"])
        except Exception:
            pass

        try:
            pos_floor = float(val_params["pos_floor"])
        except Exception:
            pass

        try:
            k_norm = float(val_params["k_norm"])
        except Exception:
            pass

        try:
            lib_beta = float(val_params["lib_beta"])
        except Exception:
            pass

        try:
            soft_k = float(val_params["soft_k"])
        except Exception:
            pass

        try:
            low_k = float(val_params["low_k"])
        except Exception:
            pass

        try:
            low_cut = float(val_params["low_cut"])
        except Exception:
            pass

        try:
            global_scale = float(val_params["global_scale"])
        except Exception:
            pass

        try:
            log_refine = float(val_params["log_refine"])
        except Exception:
            pass

        try:
            log_refine_low = float(val_params["log_refine_low"])
        except Exception:
            pass

        try:
            prior_trust = float(val_params["prior_trust"])
        except Exception:
            pass

        try:
            global_mix = float(val_params["global_mix"])
        except Exception:
            pass

        try:
            zero_mass_target = float(val_params["zero_mass_target"])
        except Exception:
            pass

        try:
            diff_variant = str(val_params.get("diff_variant", "self"))
            if diff_variant not in ("self", "loo"):
                diff_variant = "self"
        except Exception:
            diff_variant = "self"

    graph = None
    W_diff = None
    try:
        graph, data, orig_data, libsize, solver_used = _build_magic_graph(
            X_clean,
            params,
            random_state=random_state,
            verbose=verbose,
        )
        diff_op_full = _safe_diff_op(graph.diff_op, n_cells)
        if diff_variant == "loo":
            W_diff = _make_row_stochastic(diff_op_full, n_cells, remove_self=True)
        else:
            W_diff = _make_row_stochastic(diff_op_full, n_cells, remove_self=False)

        D = _magic_output_from_parts(
            graph,
            data,
            orig_data,
            libsize,
            solver_used,
            t=params["t"],
            blend_orig=params["blend_orig"],
            n_cells=n_cells,
            n_genes=n_genes,
            W=W_diff,
        )
    except Exception:
        D = _fallback_denoise(X_clean)
        graph = None
        W_diff = None

    elapsed = time.time() - start_time
    remaining = max(0.0, budget_s - elapsed)

    if remaining > 22.0:
        try:
            gene_stats_early = _compute_gene_stats(X_clean, n_cells, n_genes)
            D = _soft_threshold_counts(D, float(soft_k), max_entries=5_000_000)
            D = _push_low_counts_gene_aware(
                D,
                low_k=float(low_k),
                low_cut=float(low_cut),
                gene_stats=gene_stats_early,
                max_entries=5_000_000,
            )
        except Exception:
            raw_L = _row_sums(X_clean)
            D = _safe_final_fallback(D, X_clean, raw_L)
            D = _adjust_zero_mass_final(D, X_clean, max(0.008, float(zero_mass_target) * 0.75))
            return _final_mass_calibration(D, X_clean, raw_input_sum)
    else:
        raw_L = _row_sums(X_clean)
        D = _safe_final_fallback(D, X_clean, raw_L)
        D = _adjust_zero_mass_final(D, X_clean, max(0.008, float(zero_mass_target) * 0.75))
        return _final_mass_calibration(D, X_clean, raw_input_sum)

    elapsed = time.time() - start_time
    remaining = max(0.0, budget_s - elapsed)

    raw_L = _row_sums(X_clean)
    diff_op = None
    if graph is not None:
        diff_op = _safe_diff_op(graph.diff_op, n_cells)

    W_for_lib = W_diff
    if W_for_lib is None:
        W_for_lib = _make_row_stochastic(diff_op, n_cells, remove_self=False)

    lib_beta_eff = float(lib_beta)
    if lib_beta_eff > 0.75:
        lib_beta_eff = 0.75

    try:
        L_target = _denoise_library_sizes(raw_L, W_for_lib, lib_beta_eff)
    except Exception:
        L_target = raw_L.copy()

    if not np.all(np.isfinite(L_target)) or np.any(L_target < 0):
        L_target = raw_L.copy()

    total_raw = float(raw_L.sum())
    total_target = float(L_target.sum())
    if total_raw > 0.0 and total_target > 0.0:
        L_target *= total_raw / total_target

    if remaining < 32.0:
        D = _safe_final_fallback(D, X_clean, L_target)
        D = _adjust_zero_mass_final(D, X_clean, float(zero_mass_target))
        return _final_mass_calibration(D, X_clean, raw_input_sum)

    gene_stats = _compute_gene_stats(X_clean, n_cells, n_genes)
    cell_stats = _compute_cell_stats(X_clean, n_cells, n_genes)
    cell_stats["raw_L"] = raw_L

    try:
        E, E_sum = _final_composition(
            D,
            X_clean,
            gene_stats,
            cell_stats,
            zero_keep_max=float(zero_keep_max),
            s_zero=float(s_zero),
            pos_base=float(pos_base),
            pos_theta=float(pos_theta),
            s_pos=float(s_pos),
            pos_floor=float(pos_floor),
            k_norm=float(k_norm),
            prior_trust=float(prior_trust),
            global_mix=float(global_mix),
            target_sum=10000.0,
            max_entries=6_000_000,
            time_limit=max(0.0, remaining - 24.0),
            start_time=start_time,
        )
    except Exception:
        D_new = _safe_final_fallback(D, X_clean, L_target)
        D_new = _adjust_zero_mass_final(D_new, X_clean, float(zero_mass_target))
        return _final_mass_calibration(D_new, X_clean, raw_input_sum)

    if remaining > 26.0 and W_diff is not None and log_refine > 0.0:
        try:
            E = _apply_log_graph_refine(
                E,
                W_diff,
                gamma=float(log_refine),
                low_weight=float(log_refine_low),
                gene_stats=gene_stats,
                cell_stats=cell_stats,
                max_entries=6_000_000,
            )
        except Exception:
            pass

    try:
        E_sum = np.asarray(np.sum(E, axis=1), dtype=np.float64).ravel()
        D_new = _rescale_composition(
            E,
            E_sum,
            D,
            X_clean,
            L_target,
            target_sum=10000.0,
        )
        D_new = _adjust_zero_mass_final(
            D_new,
            X_clean,
            float(zero_mass_target),
            max_entries=6_000_000,
        )
    except Exception:
        D_new = _safe_final_fallback(D, X_clean, L_target)
        D_new = _adjust_zero_mass_final(D_new, X_clean, float(zero_mass_target))
        return _final_mass_calibration(D_new, X_clean, raw_input_sum)

    D_new = np.nan_to_num(D_new, nan=0.0, posinf=0.0, neginf=0.0)
    D_new = np.maximum(D_new, 0.0)
    D_new = np.maximum(D_new, 1e-8)

    D_new = _final_mass_calibration(D_new, X_clean, raw_input_sum)

    return np.asarray(D_new, dtype=np.float64)