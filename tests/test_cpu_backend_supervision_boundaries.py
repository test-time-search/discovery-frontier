"""Small proofs for parent-side boundaries; real Slurm evidence is separate."""
from __future__ import annotations

import asyncio
import os
from pathlib import Path
from types import SimpleNamespace

import pytest

from openevolve.config import EvaluatorConfig
from openevolve.evaluator import Evaluator
from openevolve.evolving_gym.single_task_gym import SingleTaskEvolvingGym
from openevolve.modular_utils import slurm_bwrap_runner as runner
from openevolve.modular_utils.slurm_bwrap_backend import _bounded_log
from openevolve.modular_utils.resource_containment import ResourceContainmentFatal


def settings():
    return {"type": "slurm_bwrap", "slurm_bwrap": {
        "python_executable": "/usr/bin/python3", "runtime_roots": [],
        "step_cpus": 1, "logical_cpus": 2, "memory_mb": 512,
        "scheduling_timeout_seconds": 0.3, "startup_timeout_seconds": 0.1,
        "cleanup_timeout_seconds": 0.1,
    }}


def test_work_scan_does_not_follow_directory_replaced_by_symlink(monkeypatch, tmp_path):
    work = tmp_path / "work"
    work.mkdir()
    nested = work / "nested"
    nested.mkdir()
    private = tmp_path / "private"
    private.mkdir()
    (private / "large-secret").write_bytes(b"x" * 100000)
    original_open = os.open

    def racing_open(path, flags, *args, **kwargs):
        if path == "nested" and kwargs.get("dir_fd") is not None:
            nested.rename(work / "old-nested")
            nested.symlink_to(private, target_is_directory=True)
        return original_open(path, flags, *args, **kwargs)

    monkeypatch.setattr(runner.os, "open", racing_open)
    size, entries = runner.work_usage(work, 1000, 100)
    assert size == 0
    assert entries > 0


def test_work_scan_closes_descriptors_on_early_limit(tmp_path):
    work = tmp_path / "work"
    work.mkdir()
    (work / "nested").mkdir()
    (work / "nested" / "large").write_bytes(b"x" * 100)
    before = len(list(Path("/proc/self/fd").iterdir()))
    for _ in range(5):
        assert runner.work_usage(work, 1, 100)[0] > 1
    assert len(list(Path("/proc/self/fd").iterdir())) == before


def test_launcher_diagnostic_read_is_bounded(tmp_path):
    path = tmp_path / "launcher.log"
    with path.open("wb") as stream:
        stream.write(b"diagnostic" + b"x" * 100000)
    assert _bounded_log(path, 10) == "diagnostic"


def test_cpu_infrastructure_wait_is_outside_unchanged_evaluator_budget(tmp_path):
    # Load the real module boundary: it also supplies the pipeline declaration
    # used to calculate infrastructure allowances.
    evaluation_file = tmp_path / "evaluate.py"
    evaluation_file.write_text(
        "import time\n"
        "def evaluate(program_path):\n"
        "    time.sleep(0.08)\n"
        "    return {'raw_score': 1.0}\n"
    )
    cfg = EvaluatorConfig(timeout=0.02, max_retries=0, cascade_evaluation=False)
    evaluator = Evaluator(cfg, str(evaluation_file), execution_backend_config=settings())
    try:
        assert evaluator.config.timeout == 0.02
        assert evaluator.execution_watchdog_seconds == pytest.approx(1.02)
        async def exercise():
            # The local restricted tool runtime does not reliably wake an idle
            # asyncio selector from another thread (also reproducible with a
            # bare stdlib ThreadPoolExecutor). Keep a bounded loop timer active.
            async def timer():
                for _ in range(20):
                    await asyncio.sleep(0.01)
            result, _ = await asyncio.gather(evaluator._direct_evaluate("/tmp/program.py"), timer())
            return result
        result = asyncio.run(exercise())
        assert result["raw_score"] == 1.0
        gym = SimpleNamespace(evaluator=evaluator)
        assert SingleTaskEvolvingGym._outer_evaluation_timeout_seconds(gym) == pytest.approx(31.02)
    finally:
        evaluator.shutdown(wait=True)


def test_cpu_watchdog_failure_is_infrastructure_error(monkeypatch):
    monkeypatch.setattr(Evaluator, "_load_evaluation_function", lambda self: None)
    monkeypatch.setattr(Evaluator, "_copy_evaluation_files", lambda *args: None)

    async def expired(*_args):
        raise asyncio.TimeoutError

    monkeypatch.setattr(Evaluator, "_direct_evaluate", expired)
    evaluator = Evaluator(EvaluatorConfig(timeout=0.02, max_retries=0, cascade_evaluation=False), "unused.py",
                          execution_backend_config=settings())
    try:
        with pytest.raises(ResourceContainmentFatal, match="infrastructure watchdog"):
            asyncio.run(evaluator.evaluate_program("pass", "watchdog-probe"))
    finally:
        evaluator.shutdown(wait=True)


def test_legacy_watchdog_does_not_gain_infrastructure_allowance(monkeypatch):
    monkeypatch.setattr(Evaluator, "_load_evaluation_function", lambda self: None)
    evaluator = Evaluator(EvaluatorConfig(timeout=0.02), "unused.py")
    try:
        assert evaluator.execution_watchdog_seconds == 0.02
        assert not evaluator.isolated_cpu_execution
    finally:
        evaluator.shutdown(wait=True)
