from __future__ import annotations

import ast
from functools import lru_cache
from pathlib import Path


DENOISING_UTILS_PATH = Path(__file__).resolve().parent / "reference" / "utils.py"


DENOISING_IMPORTS = """import numpy as np
import scipy
import scipy.sparse
from scipy import linalg
from scipy.spatial.distance import cdist, pdist, squareform
from scipy.sparse import csr_matrix, issparse
from sklearn.neighbors import NearestNeighbors
from sklearn.decomposition import PCA, TruncatedSVD
from sklearn.cluster import KMeans
import graphtools
import scprep
import anndata
import scanpy as sc
import sklearn.metrics
import math
import random
from molecular_cross_validation.mcv_sweep import poisson_nll_loss

_SEED = 42
"""


@lru_cache(maxsize=1)
def _denoising_utils_source_and_ast() -> tuple[str, ast.Module]:
    source = DENOISING_UTILS_PATH.read_text(encoding="utf-8")
    return source, ast.parse(source)


def extract_upstream_function_source(name: str) -> str:
    """Extract one function from the local source snapshot without importing it."""
    source, tree = _denoising_utils_source_and_ast()
    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and node.name == name:
            segment = ast.get_source_segment(source, node)
            if segment is None:
                raise RuntimeError(f"Cannot extract source for upstream denoising function {name!r}")
            return segment
    raise RuntimeError(f"Upstream denoising function {name!r} not found")


MAGIC_FUNC = extract_upstream_function_source("magic_denoise")
EVALUATE_MSE_FUNC = extract_upstream_function_source("evaluate_mse")
EVALUATE_POISSON_FUNC = extract_upstream_function_source("evaluate_poisson")
RUN_DENOISING_EVAL_FUNC = extract_upstream_function_source("run_denoising_eval")
