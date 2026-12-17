# EVOLVE-BLOCK-START
"""Adaptive MAGIC-style baseline for the pancreas denoising benchmark."""

import numpy as np

DATASET_NAME = "pancreas"
TARGET_VALUE = 0.2316
PROBLEM_TYPE = "denoising_pancreas"


def _inverse_anscombe_refined(Y: np.ndarray, n_iter: int = 12) -> np.ndarray:
    """Newton-iteration inverse of the Anscombe variance-stabilizing transform."""
    Y = np.asarray(Y, dtype=np.float64)
    x = (Y / 2.0) ** 2 - 3.0 / 8.0
    for _ in range(n_iter):
        sqrt_term = np.sqrt(np.maximum(x + 3.0 / 8.0, 0.0))
        x -= (2.0 * sqrt_term - Y) * sqrt_term
    np.maximum(x, 0.0, out=x)
    return x


def _inverse_ft_refined(Y: np.ndarray, n_iter: int = 12) -> np.ndarray:
    """Newton-iteration inverse of the Freeman-Tukey transform."""
    Y = np.asarray(Y, dtype=np.float64)
    out = np.zeros_like(Y)
    mask = Y > 0
    y = Y[mask]
    s = np.maximum((y * y - 1.0) / (2.0 * y), 0.0)
    x = s * s
    for _ in range(n_iter):
        sqrtx = np.sqrt(np.maximum(x, 0.0))
        sqrtx1 = np.sqrt(np.maximum(x + 1.0, 0.0))
        f = sqrtx + sqrtx1 - y
        fprime = 0.5 / np.maximum(sqrtx, 1e-12) + 0.5 / np.maximum(sqrtx1, 1e-12)
        x -= f / fprime
        x = np.maximum(x, 0.0)
    out[mask] = x
    return out


def _calc_dropout(counts: np.ndarray) -> np.ndarray:
    """Fraction of zero entries per gene."""
    return np.mean(counts == 0, axis=0)


def _blend_with_raw_counts(
    denoised: np.ndarray,
    raw_counts: np.ndarray,
    dropout_frac: np.ndarray,
    raw_mix_weight: float,
) -> np.ndarray:
    """Gene-wise raw-count blending keeps Poisson loss under control."""
    gene_weights = np.clip(raw_mix_weight * dropout_frac, 0.0, raw_mix_weight)
    return denoised * (1.0 - gene_weights[None, :]) + raw_counts * gene_weights[None, :]


def magic_denoise(
    X,
    knn=8,
    t=4,
    n_pca=80,
    solver="approximate",
    decay=1,
    knn_max=None,
    random_state=None,
    n_jobs=1,
    verbose=False,
    transform="anscombe",
    raw_mix_weight=0.15,
):
    import graphtools
    import scprep

    if knn_max is None:
        knn_max = knn * 3

    X_raw = scprep.utils.toarray(X).astype(np.float64)
    dropout_frac = _calc_dropout(X_raw)
    transform = transform.lower()

    if transform == "anscombe":
        X_work = 2.0 * np.sqrt(X_raw + 3.0 / 8.0)
    elif transform == "ft":
        X_work = np.sqrt(X_raw) + np.sqrt(X_raw + 1.0)
    else:
        X_work = np.sqrt(X_raw)

    X_work, libsize = scprep.normalize.library_size_normalize(
        X_work,
        rescale=1,
        return_library_size=True,
    )

    graph = graphtools.Graph(
        X_work,
        n_pca=n_pca if X_work.shape[1] > n_pca else None,
        knn=knn,
        knn_max=knn_max,
        decay=decay,
        thresh=1e-4,
        random_state=random_state,
        n_jobs=n_jobs,
        verbose=0,
    )

    diff_op = graph.diff_op
    data = graph.data_nu if solver == "approximate" else scprep.utils.to_array_or_spmatrix(graph.data)
    data_imputed = scprep.utils.toarray(data)

    for _ in range(max(1, int(t))):
        data_imputed = diff_op.dot(data_imputed)

    if solver == "approximate":
        data_imputed = graph.inverse_transform(data_imputed, columns=None)

    if transform == "anscombe":
        data_imputed = _inverse_anscombe_refined(data_imputed)
    elif transform == "ft":
        data_imputed = _inverse_ft_refined(data_imputed)
    else:
        data_imputed = np.square(np.maximum(data_imputed, 0.0))

    data_imputed = scprep.utils.matrix_vector_elementwise_multiply(data_imputed, libsize, axis=0)
    data_imputed = np.maximum(data_imputed, 0.0)
    data_imputed = _blend_with_raw_counts(data_imputed, X_raw, dropout_frac, raw_mix_weight)
    return data_imputed


# EVOLVE-BLOCK-END


def evaluate_mse(test_data, denoised):
    import anndata
    import scanpy as sc
    import scprep
    import sklearn.metrics
    import numpy as np

    test_X = scprep.utils.toarray(test_data).copy()
    denoised_X = np.asarray(denoised).copy()

    test_adata = anndata.AnnData(X=test_X)
    denoised_adata = anndata.AnnData(X=denoised_X)

    sc.pp.normalize_total(test_adata, target_sum=10000)
    sc.pp.log1p(test_adata)
    sc.pp.normalize_total(denoised_adata, target_sum=10000)
    sc.pp.log1p(denoised_adata)

    return sklearn.metrics.mean_squared_error(test_adata.X, denoised_adata.X)


def evaluate_poisson(train_data, test_data, denoised):
    import numpy as np
    import scprep
    from molecular_cross_validation.mcv_sweep import poisson_nll_loss

    test_X = scprep.utils.toarray(test_data)
    denoised_X = np.asarray(denoised).copy()
    initial_sum = train_data.sum()
    target_sum = test_X.sum()
    denoised_scaled = denoised_X * target_sum / initial_sum
    return poisson_nll_loss(test_X, denoised_scaled)


def run_denoising_eval(magic_denoise_fn, dataset_name="pancreas", seed=42):
    import numpy as np
    import openproblems.data
    import scprep
    from openproblems.tasks.denoising.datasets.utils import split_data

    openproblems.data.no_cleanup()

    if dataset_name != "pancreas":
        raise ValueError(f"Unsupported canonical dataset: {dataset_name}")

    from openproblems.data.pancreas import load_pancreas

    adata = load_pancreas(test=False, keep_techs=["inDrop1"])
    adata = split_data(adata, seed=seed)
    X_train = scprep.utils.toarray(adata.obsm["train"])
    X_test = scprep.utils.toarray(adata.obsm["test"])

    Y_denoised = magic_denoise_fn(X_train, random_state=seed)
    if not np.isfinite(Y_denoised).all():
        return (float("inf"), float("inf"))
    if np.any(Y_denoised < 0):
        return (float("inf"), float("inf"))
    if Y_denoised.max() > X_train.sum():
        return (float("inf"), float("inf"))

    mse = evaluate_mse(X_test, Y_denoised)
    poisson = evaluate_poisson(X_train, X_test, Y_denoised)
    return (mse, poisson)


def run_denoising():
    return run_denoising_eval(magic_denoise, dataset_name=DATASET_NAME, seed=42)


if __name__ == "__main__":
    from openevolve.modular_utils.evaluation_controller import get_current_problem_config
    from openevolve.modular_utils.file_io_controller import save_search_results

    PROBLEM_CONFIG = get_current_problem_config()
    DATASET_NAME = PROBLEM_CONFIG["core_parameters"].get("dataset", "pancreas")
    TARGET_VALUE = PROBLEM_CONFIG["target_value"]
    PROBLEM_TYPE = PROBLEM_CONFIG["problem_type"]

    mse, poisson = run_denoising()
    save_search_results(
        best_perfect_solution=None,
        current_solution={"data": (float(mse), float(poisson))},
        dataset_name=DATASET_NAME,
        target_value=TARGET_VALUE,
    )
    print(f"Generated {PROBLEM_TYPE} result on {DATASET_NAME}")
    print(f"MSE: {mse:.6f}")
    print(f"Poisson: {poisson:.6f}")
