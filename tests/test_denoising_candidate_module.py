"""Exercise candidate import semantics without the scientific dataset/runtime."""

from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
for path in (ROOT, ROOT / "openevolve_adapted"):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from openevolve_adapted.examples.denoising.isolated_evaluation import build_candidate_wrapper


@pytest.fixture
def scientific_import_stubs(tmp_path):
    """Only imports are stubbed; candidate loading, spawn and NPY I/O are real."""
    root = tmp_path / "scientific_imports"
    files = {
        "scipy/__init__.py": "",
        "scipy/linalg.py": "",
        "scipy/sparse.py": "csr_matrix = object\nissparse = object\n",
        "scipy/spatial/__init__.py": "",
        "scipy/spatial/distance.py": "cdist = pdist = squareform = object\n",
        "sklearn/__init__.py": "",
        "sklearn/neighbors.py": "NearestNeighbors = object\n",
        "sklearn/decomposition.py": "PCA = TruncatedSVD = object\n",
        "sklearn/cluster.py": "KMeans = object\n",
        "sklearn/metrics.py": "",
        "graphtools.py": "",
        "scprep.py": "",
        "anndata.py": "",
        "scanpy.py": "",
        "molecular_cross_validation/__init__.py": "",
        "molecular_cross_validation/mcv_sweep.py": "poisson_nll_loss = object\n",
    }
    for relative, source in files.items():
        path = root / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(source, encoding="utf-8")
    return root


def _run_wrapper(tmp_path, scientific_import_stubs, candidate):
    original = np.array([[1.0, 2.0], [3.0, 4.0]])
    train_path = tmp_path / "train.npy"
    np.save(train_path, original, allow_pickle=False)
    wrapper_path = tmp_path / "wrapper.py"
    wrapper_path.write_text(build_candidate_wrapper(candidate), encoding="utf-8")
    env = {
        **os.environ,
        "PYTHONPATH": str(scientific_import_stubs),
        "PYTHONDONTWRITEBYTECODE": "1",
        "DENOISING_TRAIN_PATH": str(train_path),
        "OMP_NUM_THREADS": "1",
        "OPENBLAS_NUM_THREADS": "1",
    }
    result = subprocess.run(
        [sys.executable, str(wrapper_path)],
        cwd=tmp_path,
        env=env,
        text=True,
        capture_output=True,
        timeout=20,
    )
    assert result.returncode == 0, result.stderr
    np.testing.assert_array_equal(np.load(train_path, allow_pickle=False), original)
    return original, result


def test_denoising_imports_candidate_once_without_running_main(
    tmp_path, scientific_import_stubs,
):
    candidate = '''assert __name__ == "program"
assert callable(evaluate_mse) and callable(evaluate_poisson)
calls = 0

def evaluate_mse(*args):
    return 7

def magic_denoise(X, random_state):
    global calls
    import program
    calls += 1
    assert calls == 1
    assert random_state == 42
    assert program.magic_denoise is magic_denoise
    assert magic_denoise.__module__ == "program"
    print("candidate_entry_called")
    prediction = X + evaluate_mse()
    X *= 2
    return prediction

if __name__ == "__main__":
    raise AssertionError("candidate main guard must not run")
'''
    original, result = _run_wrapper(tmp_path, scientific_import_stubs, candidate)
    assert result.stdout.count("candidate_entry_called") == 1
    np.testing.assert_array_equal(np.load(tmp_path / "denoised.npy"), original + 7)
    np.testing.assert_array_equal(np.load(tmp_path / "post_train.npy"), original * 2)
    layout = json.loads((tmp_path / "post_train_layout.json").read_text())
    assert layout["strides"] == list(original.strides)
    assert layout["alignment_mod"] == 0


def test_denoising_spawn_worker_imports_candidate_module(
    tmp_path, scientific_import_stubs,
):
    candidate = '''import multiprocessing
from concurrent.futures import ProcessPoolExecutor

assert __name__ == "program"

def worker(X):
    assert __name__ == "program"
    return X + 13

def magic_denoise(X, **kwargs):
    print("candidate_entry_called")
    with ProcessPoolExecutor(max_workers=1, mp_context=multiprocessing.get_context("spawn")) as pool:
        return pool.submit(worker, X).result(timeout=10)

if __name__ == "__main__":
    raise AssertionError("candidate main guard must not run")
'''
    original, result = _run_wrapper(tmp_path, scientific_import_stubs, candidate)
    assert result.stdout.count("candidate_entry_called") == 1
    np.testing.assert_array_equal(np.load(tmp_path / "denoised.npy"), original + 13)
    np.testing.assert_array_equal(np.load(tmp_path / "post_train.npy"), original)
