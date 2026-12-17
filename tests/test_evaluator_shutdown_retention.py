"""Only a clean, completed evaluator may synchronously remove runtime evidence."""
from __future__ import annotations

import asyncio
import os
from pathlib import Path
import subprocess
import sys
import textwrap
import threading

import pytest

from openevolve.config import EvaluatorConfig
from openevolve.evaluator import Evaluator


@pytest.fixture
def evaluator(tmp_path, monkeypatch):
    monkeypatch.delenv("TT_CPU_POOL_CONFIG_JSON", raising=False)
    evaluation_file = tmp_path / "evaluate.py"
    evaluation_file.write_text("def evaluate(path, temp_dir=None): return {}\n")
    instance = Evaluator(
        EvaluatorConfig(timeout=30, max_retries=0, cascade_evaluation=False), str(evaluation_file),
        execution_backend_config={"type": "slurm_bwrap", "slurm_bwrap": {
            "python_executable": sys.executable, "runtime_roots": [], "step_cpus": 1,
            "logical_cpus": 2, "memory_mb": 0, "cleanup_timeout_seconds": .1,
        }},
    )
    runtime = tmp_path / "runtime"
    runtime.mkdir()
    instance._pending_runtime_environments["earlier"] = str(runtime)
    yield instance, runtime
    instance.shutdown(wait=True)


@pytest.mark.parametrize("begin_first", [False, True])
def test_completed_idle_shutdown_still_cleans_runtime(evaluator, begin_first):
    instance, runtime = evaluator
    if begin_first:
        instance.begin_shutdown()
    instance.shutdown(wait=True)
    assert not runtime.exists()
    assert instance.list_pending_runtime_environments() == {}
    assert not instance._preserve_runtime_evidence


def test_clean_shutdown_destructor_does_not_retain_successful_cache(evaluator, monkeypatch):
    instance, runtime = evaluator
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "openevolve_adapted/examples/denoising"))
    from preparation_cache import _Cache, PreparedInputs
    from openevolve.modular_utils.trusted_temporary_directory import TrustedTemporaryDirectory

    owner = TrustedTemporaryDirectory(prefix="ready-", dir=runtime.parent)
    directory = Path(owner.name)
    finalizer = owner._finalizer
    cache = instance._execution_scope._pancreas_preparation_cache = _Cache()
    cache.entries["ready"] = PreparedInputs(owner, "ready", {}, {}, {}, 0.0, {})
    instance.shutdown(wait=True)
    instance.__del__()
    assert finalizer.alive
    del owner
    cache.entries.clear()
    assert not finalizer.alive
    assert not directory.exists()


@pytest.mark.parametrize("wait", [False, True])
@pytest.mark.parametrize("cancellation", ["external_scope", "evaluation_cancelled"])
def test_cancelled_shutdown_without_fatal_retains_runtime(evaluator, wait, cancellation):
    instance, runtime = evaluator
    if cancellation == "external_scope":
        instance._execution_scope.cancel()
    else:
        instance._abort_cpu_pool("evaluation_cancelled")
    instance.shutdown(wait=wait)
    assert instance._execution_scope.first_failure is None
    assert runtime.exists()
    assert instance.list_pending_runtime_environments() == {"earlier": str(runtime)}


def test_shutdown_requested_during_active_work_retains_runtime_after_drain(evaluator):
    instance, runtime = evaluator
    entered, release = threading.Event(), threading.Event()

    def work():
        entered.set()
        assert release.wait(2)

    async def exercise():
        task = asyncio.create_task(instance._run_on_executor(work))
        while not entered.is_set():
            await asyncio.sleep(.005)
        try:
            instance.begin_shutdown()
        finally:
            release.set()
        assert instance.wait_for_executor_idle(1)
        await task

    asyncio.run(exercise())
    instance.shutdown(wait=True)
    assert instance._execution_scope.first_failure is None
    assert runtime.exists()


@pytest.mark.parametrize("mode", ["idle_nonblocking", "cancelled_waiting"])
@pytest.mark.parametrize("collection", ["gc", "atexit"])
def test_interrupted_disposal_never_enters_runtime_or_cache_filesystem_at_exit(
    tmp_path, mode, collection,
):
    script = textwrap.dedent('''
        import gc
        import logging
        import os
        from pathlib import Path
        import shutil
        import sys
        import threading

        repo, directory, mode, collection = sys.argv[1:]
        sys.path.insert(0, str(Path(repo) / "openevolve_adapted"))
        sys.path.insert(0, str(Path(repo) / "openevolve_adapted/examples/denoising"))
        from openevolve.config import EvaluatorConfig
        from openevolve.evaluator import Evaluator
        from openevolve.modular_utils.trusted_temporary_directory import TrustedTemporaryDirectory
        from preparation_cache import _Cache, PreparedInputs

        root = Path(directory)
        source = root / "evaluate.py"
        source.write_text("def evaluate(path, temp_dir=None): return {}\\n")
        evaluator = Evaluator(EvaluatorConfig(timeout=30, max_retries=0, cascade_evaluation=False), str(source),
            execution_backend_config={"type":"slurm_bwrap","slurm_bwrap":{
                "python_executable":sys.executable,"runtime_roots":[],"step_cpus":1,
                "logical_cpus":2,"memory_mb":0,"cleanup_timeout_seconds":.1}})
        runtime = root / "runtime"
        runtime.mkdir()
        evaluator._pending_runtime_environments["earlier"] = str(runtime)
        owner = TrustedTemporaryDirectory(prefix="cache-", dir=root)
        cache_directory = owner.name
        cache = evaluator._execution_scope._pancreas_preparation_cache = _Cache()
        cache.entries["ready"] = PreparedInputs(owner, "ready", {}, {}, {}, 0.0, {})
        never = threading.Event()
        exists, rmtree = os.path.exists, shutil.rmtree

        def blocked_exists(path):
            if str(path) == str(runtime):
                never.wait()
            return exists(path)

        def blocked_rmtree(path, *args, **kwargs):
            if str(path) in {str(runtime), cache_directory}:
                never.wait()
            return rmtree(path, *args, **kwargs)

        class BlockingHandler(logging.Handler):
            def emit(self, record):
                never.wait()

        os.path.exists = blocked_exists
        shutil.rmtree = blocked_rmtree
        log = logging.getLogger("openevolve.evaluator")
        log.addHandler(BlockingHandler())
        log.setLevel(logging.INFO)
        log.propagate = False
        if mode == "cancelled_waiting":
            evaluator._execution_scope.cancel()
        evaluator.shutdown(wait=mode == "cancelled_waiting")
        assert evaluator._execution_scope.first_failure is None
        assert evaluator._execution_failure_writer is None
        assert not owner._finalizer.alive
        assert exists(runtime) and exists(cache_directory)
        if collection == "gc":
            del owner, cache, evaluator
            gc.collect()
        print("NATURAL_EXIT", flush=True)
        # No unblock, handler removal, finalizer override or forced exit.
    ''')
    environment = dict(os.environ)
    environment.pop("TT_CPU_POOL_CONFIG_JSON", None)
    child = subprocess.run(
        [sys.executable, "-c", script, str(Path(__file__).resolve().parents[1]), str(tmp_path), mode, collection],
        env=environment, text=True, capture_output=True, timeout=5,
    )
    assert child.returncode == 0, child.stderr
    assert child.stdout.strip() == "NATURAL_EXIT"
