"""Fixed-input cache integration; sandbox mounts are checked, not emulated.

The scientific dependency substitutes expose real NumPy arrays and deterministic
binomial splitting. Real generated programs run in fresh child processes; these
tests do not claim installed OpenProblems or Slurm performance coverage.
"""
from concurrent.futures import ThreadPoolExecutor
import asyncio
import copy
import errno
import gc
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import threading
import time

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "openevolve_adapted"))
from openevolve.modular_utils.execution_result import ExecutionResult
from openevolve.modular_utils.resource_containment import ResourceContainmentFatal
from openevolve.modular_utils.slurm_bwrap_backend import ExecutionCancellationScope
from openevolve.config import EvaluatorConfig
from openevolve.evaluator import Evaluator
from openevolve_adapted.examples.denoising import isolated_evaluation as module
from openevolve_adapted.examples.denoising import preparation_cache as cache


def _scoped_evaluator(tmp_path):
    evaluation_file = tmp_path / "evaluation.py"
    evaluation_file.write_text("def evaluate(program_path, temp_dir=None): return {}\n")
    return Evaluator(
        EvaluatorConfig(timeout=530, max_retries=0, cascade_evaluation=False), str(evaluation_file),
        executor_workers=2, diagnostics_dir=str(tmp_path / "diagnostics"),
        execution_backend_config={"type": "slurm_bwrap", "slurm_bwrap": {
            "python_executable": sys.executable, "runtime_roots": [], "memory_mb": 0,
            "step_cpus": 1, "logical_cpus": 2,
        }},
    )


IMPORTS = '''import numpy as np
import os
import sys
from types import SimpleNamespace, ModuleType
scprep = SimpleNamespace(utils=SimpleNamespace(toarray=np.asarray))
def poisson_nll_loss(predicted, true):
    return (predicted - true * np.log(predicted + 1e-6)).mean()
def _load_pancreas(test=False, keep_techs=None):
    assert test is False and keep_techs == ["inDrop1"]
    return SimpleNamespace(X=np.load(os.path.join(os.environ["OPENPROBLEMS_CACHE_DIR"], "fixture.h5ad")), obsm={})
def _split_data(adata, seed=0):
    state = np.random.RandomState(seed)
    train = state.binomial(adata.X.astype(int), 0.9)
    test = adata.X - train
    dtype = adata.X.dtype
    adata.obsm = {"train": train.astype(dtype), "test": test.astype(dtype)}
    return adata
for name in ("openproblems", "openproblems.data", "openproblems.data.pancreas",
             "openproblems.tasks", "openproblems.tasks.denoising",
             "openproblems.tasks.denoising.datasets", "openproblems.tasks.denoising.datasets.utils"):
    mod = sys.modules[name] = ModuleType(name)
    mod.__path__ = []
    if "." in name:
        parent, attr = name.rsplit(".", 1)
        setattr(sys.modules[parent], attr, mod)
sys.modules["openproblems.data"].no_cleanup = lambda: None
sys.modules["openproblems.data.pancreas"].load_pancreas = _load_pancreas
sys.modules["openproblems.tasks.denoising.datasets.utils"].split_data = _split_data
'''


def _result(*, success=True, runtime=10, phases=None, status="completed", closure=1):
    telemetry = {"closure_verified": closure, "resource_status": status, "terminal_status": status,
                 "phases": phases or [{"name": "prepare", "exit_code": 0 if success else -9,
                                        "resource_status": status, "execution_seconds": runtime}]}
    if not success:
        telemetry["failed_phase"] = "prepare"
    return ExecutionResult(success=success, exit_code=0 if success else -9,
                           timeout_occurred=status == "timeout", runtime_seconds=runtime,
                           stdout="", stderr="", resource_telemetry=telemetry)


class ProgramBackend:
    """Execute generated scripts; retain asserted mount/timeout contracts."""
    def __init__(self):
        self.execution_scope = ExecutionCancellationScope()
        self.calls = []
        self.cold_runtime = 10.0
        self.fail_cold = False
        self.raise_warm = False
        self.closure = 1
        self.lock = threading.Lock()

    def run_pipeline(self, phases, timeout_seconds):
        with self.lock:
            self.calls.append((copy.deepcopy(phases), timeout_seconds))
        cold = len(phases) == 1
        if cold and self.fail_cold:
            return _result(success=False, runtime=530, status="timeout")
        if not cold and self.raise_warm:
            raise ResourceContainmentFatal("test_backend_failure", "backend fatal")
        details, output = [], None
        for phase in phases:
            environment = {**os.environ, **phase["env_vars"]}
            completed = subprocess.run([sys.executable, phase["program_path"]],
                                       cwd=phase["working_directory"], env=environment,
                                       capture_output=True, text=True, timeout=10)
            assert completed.returncode == 0, completed.stderr
            details.append({"name": phase["name"], "exit_code": 0, "resource_status": "completed",
                            "execution_seconds": self.cold_runtime if cold else 0.1})
            output = completed
        result = _result(runtime=self.cold_runtime if cold else 0.3, phases=details, closure=self.closure)
        result.stdout, result.stderr = output.stdout, output.stderr
        return result


@pytest.fixture
def setup(tmp_path, monkeypatch):
    monkeypatch.setattr(module, "DENOISING_IMPORTS", IMPORTS)
    monkeypatch.setattr(module, "EVALUATE_MSE_FUNC", "def evaluate_mse(test_data, denoised):\n    return float(np.square(test_data - denoised).mean())")
    source = tmp_path / "source"
    source.mkdir()
    counts = np.array([[14, 22, 35], [41, 53, 67]], dtype=np.int64)
    with (source / "fixture.h5ad").open("wb") as stream:
        np.save(stream, counts)
    backend = ProgramBackend()
    config = {"time_limit": 530, "execution_backend": {"slurm_bwrap": {
        "runtime_roots": ["/usr"], "memory_mb": 128, "readonly_paths": [str(source)],
        "env_vars": {"OPENPROBLEMS_CACHE_DIR": str(source)},
    }}}

    def controller():
        value = object.__new__(module.IsolatedDenoisingEvaluationController)
        value.config = copy.deepcopy(config)
        value.execution_backend = backend
        value.base_problem_evaluator = None
        return value

    return source, counts, backend, controller


def _candidate(path):
    path.mkdir()
    program = path / "candidate.py"
    program.write_text(module.build_candidate_wrapper('''def magic_denoise(X, random_state=42):
    result = X.copy()
    X *= 2
    return result
'''))
    return program


@pytest.mark.parametrize("dtype", ["int64", "float64"])
def test_real_generated_cold_and_warm_programs_preserve_arrays_and_total_budget(setup, tmp_path, dtype):
    source, counts, backend, make_controller = setup
    counts = counts.astype(dtype)
    with (source / "fixture.h5ad").open("wb") as stream:
        np.save(stream, counts)
    expected_train = np.random.RandomState(42).binomial(counts.astype(int), 0.9).astype(dtype)
    expected_test = counts - expected_train
    cached_directory = None
    for index in range(2):
        program = _candidate(tmp_path / f"candidate-{index}")
        controller = make_controller()
        result = controller._run_program(str(program), str(program.parent))
        assert result.success
        assert result.runtime_seconds == pytest.approx(10.3 if index == 0 else 0.3)
        assert result.resource_telemetry["preparation_cache_hit"] is (index == 1)
        phases, timeout = backend.calls[-1]
        assert timeout == (520 if index == 0 else 530)
        assert [phase["name"] for phase in phases] == ["prepare", "candidate", "score"]
        train_path = Path(phases[1]["env_vars"]["DENOISING_TRAIN_PATH"])
        assert phases[1]["readonly_paths"] == [str(train_path)]
        assert "test.npy" not in repr(phases[1])
        assert str(train_path.parent) not in phases[1]["readonly_paths"]
        assert str(source) not in phases[1]["readonly_paths"]
        assert str(program.parent) not in str(train_path.parent)
        if cached_directory is not None:
            assert train_path.parent == cached_directory
        cached_directory = train_path.parent
        actual_train, actual_test = np.load(train_path), np.load(train_path.with_name("test.npy"))
        np.testing.assert_array_equal(actual_train, expected_train, strict=True)
        np.testing.assert_array_equal(actual_test, expected_test, strict=True)
        np.testing.assert_array_equal(np.load(program.parent / "post_train.npy"), expected_train * 2, strict=True)
        mse, poisson = controller._extract_solution_data("")["current_solution"]["data"]
        assert mse == np.square(expected_test - expected_train).mean()
        scaled = expected_train * expected_test.sum() / (expected_train * 2).sum()
        assert poisson == pytest.approx((expected_test - scaled * np.log(expected_test + 1e-6)).mean())
    assert [len(phases) for phases, _ in backend.calls] == [1, 3, 3]
    assert backend.calls[0][1] == 530
    assert backend.calls[0][0][0]["working_directory"] == str(cached_directory)


def test_hundred_concurrent_requests_have_one_full_preparation(setup):
    source, counts, backend, make_controller = setup
    barrier = threading.Barrier(100)

    def request(_):
        controller = make_controller()
        settings = controller.config["execution_backend"]["slurm_bwrap"]
        barrier.wait(timeout=10)
        return controller._prepare_inputs(settings, settings["env_vars"], source, module._preparation_program())

    with ThreadPoolExecutor(max_workers=100) as executor:
        prepared = list(executor.map(request, range(100)))
    assert len(backend.calls) == 1
    assert len({str(value.directory) for value, _ in prepared}) == 1
    assert sum(cold for _, cold in prepared) == 10
    np.testing.assert_array_equal(np.load(prepared[0][0].directory / "train.npy"), np.random.RandomState(42).binomial(counts, 0.9))
    assert prepared[0][0].timings["stage"] == "complete"
    assert set(prepared[0][0].timings["completed_seconds"]) == {"imports", "load", "split", "dense", "save"}


def test_failed_or_unclosed_preparation_is_shared_until_a_new_scope(setup):
    source, _, backend, make_controller = setup
    controller = make_controller()
    settings = controller.config["execution_backend"]["slurm_bwrap"]
    get = lambda: controller._prepare_inputs(settings, settings["env_vars"], source, module._preparation_program())
    backend.fail_cold = True
    with pytest.raises(ResourceContainmentFatal) as failure:
        get()
    assert failure.value.diagnostics["failed_phase"] == "prepare"
    assert failure.value.diagnostics["timeout_occurred"] is True
    assert "phase=prepare" in str(failure.value) and "runtime_seconds=530" in str(failure.value)
    assert "_prepare(seed=42)" in failure.value.diagnostics["trusted_programs"]["prepare"]
    with pytest.raises(ResourceContainmentFatal) as repeated:
        get()
    assert repeated.value is failure.value and len(backend.calls) == 1
    backend.execution_scope = ExecutionCancellationScope()
    backend.fail_cold, backend.closure = False, 0
    with pytest.raises(ResourceContainmentFatal, match="Trusted Pancreas"):
        get()
    backend.execution_scope = ExecutionCancellationScope()
    backend.closure = 1
    prepared, cold = get()
    assert cold == 10
    assert get()[0] is prepared and len(backend.calls) == 3


@pytest.mark.parametrize("runtime", [530, 531])
def test_cold_preparation_cannot_start_candidate_after_exhausting_budget(setup, tmp_path, runtime):
    _, _, backend, make_controller = setup
    backend.cold_runtime = runtime
    program = _candidate(tmp_path / "candidate")
    with pytest.raises(ResourceContainmentFatal, match="timeout=True") as failure:
        make_controller()._run_program(str(program), str(program.parent))
    assert len(backend.calls) == 1
    assert failure.value.diagnostics["runtime_seconds"] == runtime
    assert failure.value.diagnostics["preparation_progress"]["stage"] == "complete"


def test_identity_changes_and_scope_changes_cannot_reuse_inputs(setup):
    source, counts, backend, make_controller = setup
    controller = make_controller()
    settings = controller.config["execution_backend"]["slurm_bwrap"]
    get = lambda: controller._prepare_inputs(settings, settings["env_vars"], source, module._preparation_program())[0]
    first = get()
    with (source / "fixture.h5ad").open("wb") as stream:
        np.save(stream, counts + 10)
    second = get()
    assert second.key != first.key
    assert not np.array_equal(np.load(first.directory / "train.npy"), np.load(second.directory / "train.npy"))
    settings["env_vars"]["OMP_NUM_THREADS"] = "1"
    third = get()
    assert third.key not in {first.key, second.key}
    backend.execution_scope = ExecutionCancellationScope()
    fourth = get()
    assert fourth.key == third.key and fourth.directory != third.directory
    assert len(backend.calls) == 4


def test_cache_wait_is_bounded_and_cancellable_without_poisoning_another_scope():
    scope, other_scope = ExecutionCancellationScope(), ExecutionCancellationScope()
    started, release = threading.Event(), threading.Event()

    def build(owner):
        started.set()
        assert release.wait(5)
        for name in ("train.npy", "test.npy"):
            np.save(Path(owner.name) / name, np.ones((2, 3)))
        return cache.publish_inputs(owner, "one", _result(), {}, max_file_bytes=10000)

    with ThreadPoolExecutor(max_workers=2) as executor:
        producer = executor.submit(cache.get_prepared_inputs, "one", build, scope=scope)
        assert started.wait(2)
        with pytest.raises(ResourceContainmentFatal, match="Timed out waiting"):
            cache.get_prepared_inputs("one", build, scope=scope, wait_seconds=0.05)
        waiter = executor.submit(cache.get_prepared_inputs, "one", build, scope=scope)
        scope.cancel()
        with pytest.raises(ResourceContainmentFatal, match="Evaluator stopped"):
            waiter.result(timeout=2)
        release.set()
        with pytest.raises(ResourceContainmentFatal, match="Evaluator stopped"):
            producer.result(timeout=2)
    assert cache.get_prepared_inputs("one", build, scope=other_scope)[1] == 10


def test_cache_changed_output_and_empty_source_fail_closed(setup):
    source, _, backend, make_controller = setup
    controller = make_controller()
    settings = controller.config["execution_backend"]["slurm_bwrap"]
    get = lambda: controller._prepare_inputs(settings, settings["env_vars"], source, module._preparation_program())
    prepared, _ = get()
    target = prepared.directory / "train.npy"
    target.chmod(0o600)
    target.write_bytes(b"changed")
    with pytest.raises(ResourceContainmentFatal, match="Trusted prepared input changed"):
        get()
    (source / "fixture.h5ad").unlink()
    with pytest.raises(ResourceContainmentFatal, match="contains no H5AD"):
        get()
    assert len(backend.calls) == 1


def test_backend_fatal_preserves_programs_staging_and_cached_inputs(setup, tmp_path):
    _, _, backend, make_controller = setup
    backend.raise_warm = True
    program = _candidate(tmp_path / "candidate")
    with pytest.raises(ResourceContainmentFatal) as failure:
        make_controller()._run_program(str(program), str(program.parent))
    programs = failure.value.diagnostics["trusted_programs"]
    assert "cached_inputs" in programs["prepare"]
    assert "evaluate_mse" in programs["score"]
    assert "magic_denoise" not in programs["score"]
    assert failure.value.diagnostics["cold_preparation_seconds"] == 10
    staging = Path(backend.calls[-1][0][0]["working_directory"]).parent
    cached = Path(backend.calls[0][0][0]["working_directory"])
    assert staging.exists() and cached.exists()
    assert set(failure.value.diagnostics["retained_trusted_directories"]) == {str(staging), str(cached)}


def test_worker_without_persistent_scope_keeps_one_step_and_original_budget(setup, tmp_path, monkeypatch):
    source, counts, backend, make_controller = setup
    backend.execution_scope = None
    monkeypatch.setattr(module, "preparation_identity", lambda *args: pytest.fail("one-shot worker must not use the cache"))
    expected_train = np.random.RandomState(42).binomial(counts, 0.9)
    for index in range(2):
        program = _candidate(tmp_path / f"worker-candidate-{index}")
        controller = make_controller()
        result = controller._run_program(str(program), str(program.parent))
        assert result.success and result.resource_telemetry["preparation_cache_enabled"] is False
        phases, timeout = backend.calls[-1]
        assert timeout == 530
        assert [phase["name"] for phase in phases] == ["prepare", "candidate", "score"]
        assert phases[0]["readonly_paths"] == [str(source)]
        train_path = Path(phases[0]["working_directory"]) / "train.npy"
        assert phases[1]["readonly_paths"] == [str(train_path)]
        assert phases[1]["env_vars"]["DENOISING_TRAIN_PATH"] == str(train_path)
        assert "test.npy" not in repr(phases[1]) and str(source) not in phases[1]["readonly_paths"]
        np.testing.assert_array_equal(np.load(program.parent / "post_train.npy"), expected_train * 2)
        mse, _ = controller._extract_solution_data("")["current_solution"]["data"]
        assert mse == np.square(counts - expected_train * 2).mean()
    assert [len(phases) for phases, _ in backend.calls] == [3, 3]


@pytest.mark.parametrize("failure_site", ["identity", "identity_after_cache", "warm_validate", "cache_directory",
                                          "cache_directory_after_cache", "prepare_write", "staging_directory", "score_write"])
def test_trusted_io_failure_through_evaluate_cancels_scope_instead_of_penalizing_candidate(
        setup, tmp_path, monkeypatch, failure_site):
    source, _, backend, make_controller = setup
    evaluator = _scoped_evaluator(tmp_path)
    backend.execution_scope = evaluator._execution_scope
    controller = make_controller()
    program = _candidate(tmp_path / "io-candidate")
    original_error = OSError(errno.EIO, "injected trusted filesystem failure", str(source))

    def fail(*args, **kwargs):
        raise original_error

    prior_inputs = None
    if failure_site.endswith("_after_cache"):
        settings = controller.config["execution_backend"]["slurm_bwrap"]
        prior_inputs, _ = controller._prepare_inputs(settings, settings["env_vars"], source, module._preparation_program())
        if failure_site == "cache_directory_after_cache":
            settings["env_vars"]["OMP_NUM_THREADS"] = "1"
    if failure_site in {"identity", "identity_after_cache"}:
        monkeypatch.setattr(module, "preparation_identity", fail)
    elif failure_site == "warm_validate":
        settings = controller.config["execution_backend"]["slurm_bwrap"]
        controller._prepare_inputs(settings, settings["env_vars"], source, module._preparation_program())
        monkeypatch.setattr(cache.PreparedInputs, "validate", fail)
    elif failure_site in {"cache_directory", "cache_directory_after_cache", "staging_directory"}:
        temporary_directory = module.TrustedTemporaryDirectory
        failed_prefix = "openevolve_pancreas_inputs_" if failure_site.startswith("cache_directory") else "openevolve_denoising_trusted_"

        def directory(*args, **kwargs):
            if kwargs.get("prefix") == failed_prefix:
                fail()
            return temporary_directory(*args, **kwargs)

        monkeypatch.setattr(module, "TrustedTemporaryDirectory", directory)
        monkeypatch.setattr(cache, "TrustedTemporaryDirectory", directory)
    else:
        write_text = Path.write_text
        failed_name = "prepare.py" if failure_site == "prepare_write" else "score.py"

        def write(path, *args, **kwargs):
            if path.name == failed_name:
                fail()
            return write_text(path, *args, **kwargs)

        monkeypatch.setattr(Path, "write_text", write)

    try:
        async def evaluate_on_executor():
            task = asyncio.create_task(evaluator._run_on_executor(controller.evaluate, str(program), str(program.parent)))
            # Keep this sandbox's event loop ticking, as in the cancellation
            # integration tests (its cross-thread wakeup socket may be denied).
            while not task.done():
                await asyncio.sleep(.005)
            return await task

        with pytest.raises(ResourceContainmentFatal) as caught:
            asyncio.run(evaluate_on_executor())
        assert caught.value.reason_code == "denoising_trusted_io_failed"
        assert caught.value.__cause__ is original_error
        assert caught.value.diagnostics["errno"] == errno.EIO
        assert evaluator._execution_scope.first_failure is caught.value
        assert evaluator._execution_scope.cancelled.is_set()
        assert not evaluator._accepting_evaluations
        assert not any(len(phases) == 3 for phases, _ in backend.calls)
        if prior_inputs is not None:
            assert not prior_inputs.owner._finalizer.alive
            assert str(prior_inputs.directory) in caught.value.diagnostics["retained_trusted_directories"]
    finally:
        evaluator.shutdown(wait=True)


def test_producer_io_failure_wakes_all_waiters_without_starting_replacement():
    scope = ExecutionCancellationScope()
    started, release = threading.Event(), threading.Event()
    calls = []

    def build(owner):
        calls.append(owner.name)
        started.set()
        assert release.wait(5)
        raise OSError(errno.EIO, "producer cache write failed")

    with ThreadPoolExecutor(20) as executor:
        producer = executor.submit(cache.get_prepared_inputs, "one", build, scope=scope)
        assert started.wait(2)
        waiters = [executor.submit(cache.get_prepared_inputs, "one", build, scope=scope) for _ in range(19)]
        release.set()
        failures = []
        for future in [producer, *waiters]:
            with pytest.raises(ResourceContainmentFatal) as caught:
                future.result(timeout=2)
            failures.append(caught.value)
    assert len(calls) == 1
    assert len({id(failure) for failure in failures}) == 1
    assert failures[0].reason_code == "denoising_trusted_io_failed"


def test_producer_fatal_reaches_evaluator_without_waiting_for_cleanup(tmp_path, monkeypatch):
    evaluator = _scoped_evaluator(tmp_path)
    original = ResourceContainmentFatal("prepare_original", "original prepare fatal")
    entered, release = threading.Event(), threading.Event()
    owners = []
    cleanup = tempfile.TemporaryDirectory.cleanup

    def blocked_cleanup(owner):
        if "openevolve_pancreas_inputs_" in owner.name:
            entered.set()
            release.wait(5)
        return cleanup(owner)

    def build(owner):
        owners.append(owner)
        raise original

    monkeypatch.setattr(tempfile.TemporaryDirectory, "cleanup", blocked_cleanup)
    try:
        with ThreadPoolExecutor(1) as executor:
            future = executor.submit(evaluator._run_with_execution_scope, lambda: cache.get_prepared_inputs(
                "failed", build, scope=evaluator._execution_scope,
            ))
            try:
                with pytest.raises(ResourceContainmentFatal) as caught:
                    future.result(timeout=.5)
                assert caught.value is original
                assert evaluator._execution_scope.first_failure is original
                assert evaluator._execution_scope.cancelled.is_set()
                assert not entered.is_set()
                assert not owners[0]._finalizer.alive
                assert original.diagnostics["retained_trusted_directories"] == [owners[0].name]
            finally:
                release.set()
    finally:
        evaluator.shutdown(wait=True)


def test_warm_backend_fatal_is_not_replaced_by_cleanup_eio(setup, tmp_path, monkeypatch):
    _, _, backend, make_controller = setup
    program = _candidate(tmp_path / "warm-fatal")
    original = ResourceContainmentFatal("backend_original", "original backend fatal")
    run_pipeline = backend.run_pipeline
    cleanup_calls = []

    def fail_warm(phases, timeout_seconds):
        if len(phases) == 3:
            raise original
        return run_pipeline(phases, timeout_seconds)

    def cleanup(owner):
        cleanup_calls.append(owner.name)
        raise OSError(errno.EIO, "secondary cleanup EIO")

    progress_reads = []
    read_progress = module.IsolatedDenoisingEvaluationController._read_preparation_progress

    def progress(directory):
        progress_reads.append(str(directory))
        assert Path(directory).name != "prepare", "fatal handling must defer the progress read"
        return read_progress(directory)

    monkeypatch.setattr(backend, "run_pipeline", fail_warm)
    monkeypatch.setattr(tempfile.TemporaryDirectory, "cleanup", cleanup)
    monkeypatch.setattr(module.IsolatedDenoisingEvaluationController, "_read_preparation_progress", staticmethod(progress))
    with pytest.raises(ResourceContainmentFatal) as caught:
        make_controller().evaluate(str(program), str(program.parent))
    assert caught.value is original and cleanup_calls == []
    assert len(progress_reads) == 1  # Only the completed cold preparation.
    prepared = next(value for value in backend.execution_scope._pancreas_preparation_cache.entries.values()
                    if isinstance(value, cache.PreparedInputs))
    assert not prepared.owner._finalizer.alive
    retained = original.diagnostics["retained_trusted_directories"]
    assert len(retained) == 2 and str(prepared.directory) in retained
    gc.collect()
    assert all(Path(directory).is_dir() for directory in retained)
    assert original.diagnostics["preparation_progress_path"].endswith("prepare/preparation_progress.json")


def test_failed_cold_result_defers_progress_reads_and_keeps_the_directory(setup, tmp_path, monkeypatch):
    _, _, backend, make_controller = setup
    backend.fail_cold = True
    program = _candidate(tmp_path / "cold-fatal")
    monkeypatch.setattr(module.IsolatedDenoisingEvaluationController, "_read_preparation_progress",
                        staticmethod(lambda _: pytest.fail("failed preparation must not synchronously read progress")))
    with pytest.raises(ResourceContainmentFatal) as caught:
        make_controller().evaluate(str(program), str(program.parent))
    directory = Path(backend.calls[0][0][0]["working_directory"])
    assert caught.value.reason_code == "denoising_trusted_phase_failed"
    assert caught.value.diagnostics["preparation_progress_path"] == str(directory / "preparation_progress.json")
    assert caught.value.diagnostics["retained_trusted_directories"] == [str(directory)]
    assert directory.is_dir()
