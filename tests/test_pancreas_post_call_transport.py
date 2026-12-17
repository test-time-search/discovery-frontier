"""Post-call ndarray compatibility; real data replay is a separate HPC check."""

import json
import os
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "openevolve_adapted"))
from openevolve_adapted.examples.denoising import isolated_evaluation as module


def _export(directory, values):
    np.save(directory / "post_train.npy", values, allow_pickle=False)
    (directory / "post_train_layout.json").write_text(json.dumps({
        "strides": list(values.strides),
        "alignment_mod": int(values.ctypes.data % max(1, values.dtype.alignment)),
    }))


def _load(directory, **kwargs):
    return module.load_post_call_train(
        str(directory), str(directory / "verified.npy"),
        max_file_bytes=kwargs.pop("max_file_bytes", 1024 * 1024),
        max_memory_bytes=kwargs.pop("max_memory_bytes", 1024 * 1024), **kwargs,
    )


@pytest.mark.parametrize("kind", ["inplace", "reshape", "fortran", "scalar", "empty", "complex", "wide_complex", "endian"])
def test_post_call_contiguous_state_preserves_shape_dtype_and_sum_without_reconstruction(tmp_path, monkeypatch, kind):
    values = np.arange(24, dtype=np.float64).reshape(4, 6)
    if kind == "inplace":
        values *= 2
    elif kind == "reshape":
        values.shape = (2, 3, 4)
    elif kind == "fortran":
        values = np.asfortranarray(values)
    elif kind == "scalar":
        values = np.array(7, dtype=np.int16)
    elif kind == "empty":
        values = np.empty((0, 6))
    elif kind == "complex":
        values.dtype = np.complex128
    elif kind == "wide_complex":
        values = values.astype(np.clongdouble)
    elif kind == "endian":
        values = values.astype(">f8")
    _export(tmp_path, values)
    monkeypatch.setattr(np, "zeros", lambda *args, **kwargs: pytest.fail("contiguous input was reconstructed"))
    restored = _load(tmp_path)
    assert restored.shape == values.shape
    assert restored.dtype == values.dtype
    assert type(restored.sum()) is type(values.sum())
    assert restored.sum() == values.sum()


@pytest.mark.parametrize("kind", ["negative", "zero", "overlap", "unaligned", "wide_float", "wide_complex"])
def test_post_call_noncontiguous_state_preserves_reduction_layout(tmp_path, kind):
    values = np.arange(30, dtype=np.float64)[::-2]
    if kind == "zero":
        values = np.broadcast_to(np.array([3.0]), (17,))
    elif kind == "overlap":
        rng = np.random.default_rng(991)
        rng.choice([1e16, -1e16, 1.0, -1.0, 1e-12], 256)
        backing = rng.choice([1e16, -1e16, 1.0, -1.0, 1e-12], 256)
        values = np.ndarray((16, 16), dtype=np.float64, buffer=backing, strides=(8, 16))
        # On NumPy 2.5.2 this view sums to 0; canonical NPY storage sums to 32.
    elif kind == "unaligned":
        backing = np.zeros(200, dtype=np.uint8)
        values = np.ndarray((8,), dtype=np.float64, buffer=backing, offset=1, strides=(17,))
        values[...] = np.arange(8)
    elif kind == "wide_float":
        values = np.arange(30, dtype=np.longdouble)[::2]
    elif kind == "wide_complex":
        values = np.arange(30, dtype=np.float64).astype(np.clongdouble)[::2]
    _export(tmp_path, values)
    restored = _load(tmp_path)
    assert restored.strides == values.strides
    assert restored.dtype == values.dtype
    assert restored.ctypes.data % max(1, restored.dtype.alignment) == values.ctypes.data % max(1, values.dtype.alignment)
    np.testing.assert_array_equal(restored, values)
    assert restored.sum() == values.sum()


@pytest.mark.parametrize("kind", ["contradiction", "boolean_stride", "huge_stride", "alignment", "oversize", "symlink", "fifo"])
def test_post_call_layout_rejects_invalid_or_unbounded_metadata(tmp_path, monkeypatch, kind):
    values = np.array([1.0, 2.0])
    _export(tmp_path, values)
    path = tmp_path / "post_train_layout.json"
    layout = json.loads(path.read_text())
    if kind == "contradiction":
        layout["strides"] = [0]
    elif kind == "boolean_stride":
        layout["strides"] = [True]
    elif kind == "huge_stride":
        layout["strides"] = [2**50]
        monkeypatch.setattr(np, "zeros", lambda *args, **kwargs: pytest.fail("out-of-bound layout allocation"))
    elif kind == "alignment":
        layout["alignment_mod"] = values.dtype.alignment
    if kind in {"oversize", "symlink", "fifo"}:
        path.unlink()
        if kind == "oversize":
            path.write_text(" " * 10001)
        elif kind == "symlink":
            path.symlink_to("/etc/passwd")
        else:
            os.mkfifo(path)
    else:
        path.write_text(json.dumps(layout))
    with pytest.raises((ValueError, OSError)):
        _load(tmp_path)


def test_post_call_array_uses_configured_file_bound_before_numpy_load(tmp_path, monkeypatch):
    _export(tmp_path, np.arange(20))
    monkeypatch.setattr(np, "load", lambda *args, **kwargs: pytest.fail("oversized array loaded"))
    with pytest.raises(ValueError):
        _load(tmp_path, max_file_bytes=16)


@pytest.mark.parametrize("mutation", ["X *= 2", "X.shape = (X.size,)", "X.dtype = np.complex128"])
def test_candidate_wrapper_exports_actual_post_call_object(tmp_path, monkeypatch, mutation):
    # Lightweight imports exercise the transport wrapper without claiming that
    # the local environment contains the scientific Pancreas dependencies.
    monkeypatch.setattr(module, "DENOISING_IMPORTS", "import numpy as np")
    train = np.arange(1, 25, dtype=np.float64).reshape(4, 6)
    expected = train.copy()
    exec(mutation, {"X": expected, "np": np})
    np.save(tmp_path / "train.npy", train, allow_pickle=False)
    program = tmp_path / "candidate.py"
    program.write_text(module.build_candidate_wrapper(
        "def magic_denoise(X, random_state=42):\n"
        "    prediction = X.copy()\n"
        f"    {mutation}\n"
        "    return prediction\n"
    ))
    result = subprocess.run([sys.executable, str(program)], cwd=tmp_path,
                            env={**os.environ, "DENOISING_TRAIN_PATH": str(tmp_path / "train.npy")},
                            capture_output=True, text=True, timeout=10)
    assert result.returncode == 0, result.stderr
    restored = _load(tmp_path)
    assert restored.dtype == expected.dtype
    assert restored.shape == expected.shape
    assert restored.sum() == expected.sum()
    np.testing.assert_array_equal(np.load(tmp_path / "denoised.npy"), train)


def test_original_poisson_uses_trusted_post_call_sum_and_original_functions_are_embedded(tmp_path):
    from types import SimpleNamespace
    namespace = {"np": np, "scprep": SimpleNamespace(utils=SimpleNamespace(toarray=np.asarray)),
                 "poisson_nll_loss": lambda predicted, true: (predicted - true * np.log(predicted + 1e-6)).mean()}
    exec(module.EVALUATE_POISSON_FUNC, namespace)
    train = np.array([[1.0, 2.0], [3.0, 4.0]])
    prediction = train.copy()
    heldout = np.array([[4.0, 2.0], [1.0, 3.0]])
    original = namespace["evaluate_poisson"](train, heldout, prediction)
    train *= 2
    _export(tmp_path, train)
    restored = _load(tmp_path)
    assert namespace["evaluate_poisson"](restored, heldout, prediction) == namespace["evaluate_poisson"](train, heldout, prediction)
    assert namespace["evaluate_poisson"](restored, heldout, prediction) != original
    score = module._scoring_program("/prepare", "/candidate", auxiliary_max_bytes=123456, auxiliary_memory_bytes=987654)
    assert module.EVALUATE_MSE_FUNC in score
    assert module.EVALUATE_POISSON_FUNC in score
    assert "max_file_bytes=123456, max_memory_bytes=987654" in score
    assert 'X_train = load_post_call_train(' in score


@pytest.mark.parametrize("shared_memory", [False, True])
@pytest.mark.parametrize("state", ["inplace", "complex", "invalid_layout", "negative_stride", "over_memory"])
def test_generated_trusted_score_reads_post_call_state_in_a_fresh_process(tmp_path, monkeypatch, state, shared_memory):
    # The tiny MSE/import substitutes avoid installing the scientific stack in
    # this unit test; the original Poisson function and full transport run.
    monkeypatch.setattr(module, "DENOISING_IMPORTS", '''import numpy as np
from types import SimpleNamespace
scprep = SimpleNamespace(utils=SimpleNamespace(toarray=np.asarray))
def poisson_nll_loss(predicted, true):
    return (predicted - true * np.log(predicted + 1e-6)).mean()
''')
    monkeypatch.setattr(module, "EVALUATE_MSE_FUNC", "def evaluate_mse(test_data, denoised):\n    return float(np.square(test_data - denoised).mean())")
    prepare, candidate, scorer = [tmp_path / name for name in ("prepare", "candidate", "scorer")]
    for path in (prepare, candidate, scorer):
        path.mkdir()
    train = np.array([[1.0, 2.0], [3.0, 4.0]])
    test = np.array([[4.0, 2.0], [1.0, 3.0]])
    np.save(prepare / "train.npy", train)
    np.save(prepare / "test.npy", test)
    prediction = train.copy()
    np.save(candidate / "denoised.npy", prediction)
    post = train * 2
    if state == "complex":
        post = post.astype(np.complex128)
    elif state in {"negative_stride", "over_memory"}:
        post = post[:, ::-1]
    _export(candidate, post)
    if state == "invalid_layout":
        (candidate / "post_train_layout.json").write_text('{"strides":[0,0],"alignment_mod":0}')
    program = scorer / "score.py"
    effective_memory = 1 if state == "over_memory" else 1024 * 1024
    program.write_text(module._scoring_program(str(prepare), str(candidate),
                                               auxiliary_max_bytes=1024 * 1024,
                                               auxiliary_memory_bytes=0 if shared_memory else effective_memory))
    environment = dict(os.environ)
    environment.pop("OPENEVOLVE_CGROUP_MEMORY_MAX_BYTES", None)
    if shared_memory:
        environment["OPENEVOLVE_CGROUP_MEMORY_MAX_BYTES"] = str(effective_memory)
    result = subprocess.run([sys.executable, str(program)], cwd=scorer, env=environment,
                            capture_output=True, text=True, timeout=10)
    assert result.returncode == 0, result.stderr
    payload = json.loads((scorer / "denoising_pancreas_search_data/search_info.json").read_text())
    mse, poisson = payload["current_solution"]["data"]
    if state in {"invalid_layout", "over_memory"}:
        assert not np.isfinite(mse) and not np.isfinite(poisson)
        assert ("contradict" if state == "invalid_layout" else "memory bound") in payload["invalid_matrix_reason"]
    else:
        assert mse == np.square(test - prediction).mean()
        expected = (test - prediction * test.sum() / post.sum() * np.log(test + 1e-6)).mean()
        assert poisson == float(expected.real)
        assert payload["invalid_matrix_reason"] is None


@pytest.mark.parametrize("kernel_limit", [None, "max", "0", "-1"])
def test_shared_memory_missing_or_invalid_trusted_limit_is_infrastructure_failure(tmp_path, monkeypatch, kernel_limit):
    monkeypatch.setattr(module, "DENOISING_IMPORTS", "import numpy as np")
    program = tmp_path / "score.py"
    program.write_text(module._scoring_program("/missing/prepare", "/missing/candidate",
                                               auxiliary_max_bytes=1024 * 1024, auxiliary_memory_bytes=0))
    environment = dict(os.environ)
    environment.pop("OPENEVOLVE_CGROUP_MEMORY_MAX_BYTES", None)
    if kernel_limit is not None:
        environment["OPENEVOLVE_CGROUP_MEMORY_MAX_BYTES"] = kernel_limit
    result = subprocess.run([sys.executable, str(program)], cwd=tmp_path, env=environment,
                            capture_output=True, text=True, timeout=10)
    assert result.returncode != 0
    assert not (tmp_path / "denoising_pancreas_search_data/search_info.json").exists()
    assert "OPENEVOLVE_CGROUP_MEMORY_MAX_BYTES" in result.stderr or "finite positive memory limit" in result.stderr
