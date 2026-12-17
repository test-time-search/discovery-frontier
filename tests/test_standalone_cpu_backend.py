"""Standalone entry wiring and process-boundary failures; no Slurm or LLM calls."""
from __future__ import annotations

import asyncio
from concurrent.futures import ProcessPoolExecutor
from functools import partial
import json
import multiprocessing as mp
from pathlib import Path
import sys
import time
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "openevolve_adapted"))

from openevolve.config import Config, EvaluatorConfig, LLMConfig
from openevolve.controller import OpenEvolve
from openevolve.database import Program
from openevolve.modular_utils.resource_containment import ResourceContainmentFatal
from openevolve import process_parallel as parallel


def _config(isolated=True):
    return Config(
        llm=LLMConfig(models=[], evaluator_models=[]),
        evaluator=EvaluatorConfig(timeout=0.02, max_retries=0, cascade_evaluation=False),
        execution_backend={"type": "slurm_bwrap", "slurm_bwrap": {
            "python_executable": sys.executable, "runtime_roots": [],
            "step_cpus": 1, "logical_cpus": 2, "memory_mb": 0,
            "scheduling_timeout_seconds": 0.03, "startup_timeout_seconds": 0.01,
            "cleanup_timeout_seconds": 0.01,
        }} if isolated else None,
        language="python", diff_based_evolution=False,
    )


async def _with_loop_ticks(awaitable):
    # Keep a bounded loop timer active: this tool runtime can delay an idle
    # selector's thread wakeup, independently of the evaluator implementation.
    task = asyncio.create_task(awaitable)
    while not task.done():
        await asyncio.sleep(0.002)
    return await task


def _controller(tmp_path, monkeypatch, *, isolated=True, delay=0.06):
    initial = tmp_path / "initial.py"
    initial.write_text("pass\n")
    evaluator = tmp_path / "evaluator.py"
    evaluator.write_text(
        "import time\ndef evaluate(program_path, temp_dir=None):\n"
        f"    time.sleep({delay!r})\n    return {{'combined_score': 1.0}}\n"
    )
    monkeypatch.setattr(OpenEvolve, "_setup_logging", lambda self: None)
    return OpenEvolve(str(initial), str(evaluator), config=_config(isolated),
                      output_dir=str(tmp_path / "output"))


@pytest.mark.parametrize("isolated", [False, True])
def test_standalone_controller_preserves_isolated_allowance_and_non_cpu_timeout(
    tmp_path, monkeypatch, isolated,
):
    controller = _controller(tmp_path, monkeypatch, isolated=isolated)
    evaluator = controller.evaluator
    try:
        assert evaluator.isolated_cpu_execution is isolated
        assert evaluator.execution_watchdog_seconds == pytest.approx(0.12 if isolated else 0.02)
        result = asyncio.run(_with_loop_ticks(evaluator.evaluate_program("pass")))
        assert result == ({"combined_score": 1.0} if isolated else {"error": 0.0, "timeout": True})
    finally:
        evaluator.shutdown(wait=True)


def test_standalone_isolated_watchdog_raises_typed_fatal(tmp_path, monkeypatch):
    controller = _controller(tmp_path, monkeypatch, delay=0.2)
    try:
        with pytest.raises(ResourceContainmentFatal) as caught:
            asyncio.run(_with_loop_ticks(controller.evaluator.evaluate_program("pass")))
        assert caught.value.reason_code == "evaluator_watchdog_timeout"
        assert caught.value.diagnostics["infrastructure_watchdog_seconds"] == pytest.approx(0.12)
    finally:
        # Timeout is not thread termination; wait for the bounded test task.
        controller.evaluator.shutdown(wait=True)


def _worker_probe(serialized, evaluator_path, mode):
    """Spawned process uses the production initializer and lazy Evaluator."""
    parallel._worker_init(serialized, evaluator_path)
    parallel._lazy_init_worker_components()
    evaluator = parallel._worker_evaluator
    try:
        if mode == "wiring":
            return {
                "backend": parallel._worker_config.execution_backend,
                "isolated": evaluator.isolated_cpu_execution,
                "watchdog": evaluator.execution_watchdog_seconds,
            }

        async def fixed_rewrite(**kwargs):
            if mode == "ordinary":
                raise ValueError("ordinary generation failure")
            return "```python\nvalue = 1\n```"

        parallel._worker_llm_ensemble.generate_with_context = fixed_rewrite
        parallel._worker_prompt_sampler.build_prompt = lambda **kwargs: {"system": "", "user": ""}
        parent = Program(id="parent", code="pass", language="python", metrics={"combined_score": 1.0})
        return parallel._run_iteration_worker(0, {
            "programs": {parent.id: parent.to_dict()}, "artifacts": {},
            "islands": [[parent.id]], "current_island": 0,
        }, parent.id, [])
    finally:
        evaluator.shutdown(wait=True)


def test_worker_round_trip_preserves_fatal_and_ordinary_errors(tmp_path):
    evaluator_file = tmp_path / "fatal_evaluator.py"
    evaluator_file.write_text(
        "from openevolve.modular_utils.resource_containment import ResourceContainmentFatal\n"
        "def evaluate(program_path, temp_dir=None):\n"
        "    raise ResourceContainmentFatal('closure_unverified', 'synthetic closure failure', "
        "diagnostics={'closure_verified': False})\n"
    )
    config = _config()
    serialized = parallel.ProcessParallelController._serialize_config(None, config)
    assert serialized["execution_backend"] == config.execution_backend
    assert serialized["execution_backend"] is not config.execution_backend
    # A real process future exercises exception pickling, not an error string.
    with ProcessPoolExecutor(max_workers=1, mp_context=mp.get_context("spawn")) as pool:
        wiring = pool.submit(_worker_probe, serialized, str(evaluator_file), "wiring").result(timeout=10)
        assert wiring == {"backend": config.execution_backend, "isolated": True, "watchdog": pytest.approx(0.12)}
        fatal_future = pool.submit(_worker_probe, serialized, str(evaluator_file), "fatal")
        with pytest.raises(ResourceContainmentFatal) as caught:
            fatal_future.result(timeout=10)
        assert caught.value.reason_code == "closure_unverified"
        # Background first-failure persistence may publish metadata before or
        # after evaluation returns. Graceful worker shutdown gives healthy
        # storage a bounded chance to publish before exception pickling.
        assert caught.value.diagnostics["closure_verified"] is False
        record = json.loads(Path(caught.value.diagnostics["failure_record_path"]).read_text())
        assert record["reason_code"] == "closure_unverified"
        assert record["diagnostics"]["closure_verified"] is False
        ordinary = pool.submit(_worker_probe, serialized, str(evaluator_file), "ordinary").result(timeout=10)
        assert isinstance(ordinary, parallel.SerializableResult)
        assert ordinary.error == "ordinary generation failure"
        assert ordinary.child_program_dict is None

def test_submission_does_not_swallow_fatal():
    def fail(*args):
        raise ResourceContainmentFatal("closure_unverified", "synthetic submission failure")

    controller = parallel.ProcessParallelController(_config(), "unused.py", SimpleNamespace(sample=fail))
    with pytest.raises(ResourceContainmentFatal, match="synthetic submission failure"):
        controller._submit_iteration(0)


_REAL_WORKER_INIT = parallel._worker_init


def _gated_worker_init(config, evaluator_path, shutdown_event, fatal_event, *, entered, release, log,
                       stop_during=None, gate_evaluation=False):
    _REAL_WORKER_INIT(config, evaluator_path, shutdown_event, fatal_event)

    def record(stage):
        with open(log, "a") as stream:
            stream.write(stage + "\n")

    async def generate(**kwargs):
        record("generation")
        if not gate_evaluation:
            entered.set()
            if not release.wait(5):
                raise RuntimeError("test generation gate expired")
        return "```python\nvalue = 1\n```"

    async def evaluate(*args):
        record("candidate")
        if gate_evaluation:
            entered.set()
            if not release.wait(5):
                raise RuntimeError("test evaluation gate expired")
        raise ResourceContainmentFatal("closure_unverified", "synthetic queued-call failure")

    def build_prompt(**kwargs):
        if stop_during == "prompt":
            record("prompt")
            shutdown_event.set()
        return {"system": "", "user": ""}

    if stop_during == "parse":
        from openevolve.utils import code_utils
        original_parse = code_utils.parse_full_rewrite

        def parse(*args, **kwargs):
            result = original_parse(*args, **kwargs)
            record("parse")
            shutdown_event.set()
            return result

        code_utils.parse_full_rewrite = parse

    parallel._worker_llm_ensemble = SimpleNamespace(generate_with_context=generate)
    parallel._worker_prompt_sampler = SimpleNamespace(build_prompt=build_prompt)
    parallel._worker_evaluator = SimpleNamespace(evaluate_program=evaluate)


def _gated_pool(tmp_path, monkeypatch, context, *, stop_during=None, gate_evaluation=False):
    config = _config()
    config.evaluator.parallel_evaluations = 1
    parent = Program(id="parent", code="pass", language="python", metrics={"combined_score": 1.0})
    database = SimpleNamespace(
        programs={parent.id: parent}, islands=[{parent.id}], current_island=0,
        sample=lambda count: (parent, []), get_artifacts=lambda program_id: None,
        add=lambda *args, **kwargs: pytest.fail("admitted a result after fatal"),
        get_best_program=lambda: pytest.fail("returned success after fatal"),
    )
    controller = parallel.ProcessParallelController(config, "unused.py", database, mp_context=context)
    entered, release = context.Event(), context.Event()
    log = tmp_path / "calls.txt"
    monkeypatch.setattr(parallel, "_worker_init", partial(
        _gated_worker_init, entered=entered, release=release, log=str(log), stop_during=stop_during,
        gate_evaluation=gate_evaluation,
    ))
    controller.start()
    return controller, entered, release, log


@pytest.mark.parametrize("context_name", ["spawn", "fork"])
def test_queued_running_future_skips_generation_and_parent_still_raises_fatal(
    tmp_path, monkeypatch, context_name,
):
    controller, entered, release, log = _gated_pool(tmp_path, monkeypatch, mp.get_context(context_name))
    futures = {}
    submit = controller._submit_iteration

    def record_submit(iteration):
        futures[iteration] = submit(iteration)
        return futures[iteration]

    controller._submit_iteration = record_submit

    async def exercise():
        evolution = asyncio.create_task(controller.run_evolution(0, 2))
        deadline = time.monotonic() + 10
        try:
            while not (entered.is_set() and 1 in futures and futures[1].running()):
                assert time.monotonic() < deadline
                await asyncio.sleep(0.002)
            # It is queued behind the blocked first call, but cancel cannot stop it.
            assert not futures[1].done()
            assert futures[1].cancel() is False
            release.set()
            with pytest.raises(ResourceContainmentFatal, match="synthetic queued-call failure"):
                await asyncio.wait_for(evolution, 10)
        finally:
            release.set()
            if not evolution.done():
                evolution.cancel()
                await asyncio.gather(evolution, return_exceptions=True)

    try:
        asyncio.run(exercise())
        skipped = futures[1].result(timeout=10)
        assert skipped.error == "Evolution stopped before worker iteration"
        assert skipped.child_program_dict is None
        assert controller.shutdown_event.is_set()
        assert controller._worker_fatal_event.is_set()
        assert log.read_text().splitlines() == ["generation", "candidate"]
    finally:
        release.set()
        with pytest.raises(ResourceContainmentFatal, match="during process pool shutdown") as caught:
            controller.stop()
        assert caught.value.reason_code == "worker_containment_failed"
        assert controller.executor is None


@pytest.mark.parametrize("context_name", ["spawn", "fork"])
def test_stop_reports_late_fatal_after_evolution_already_returned(
    tmp_path, monkeypatch, context_name,
):
    controller, entered, release, log = _gated_pool(
        tmp_path, monkeypatch, mp.get_context(context_name), gate_evaluation=True,
    )
    parent = controller.database.programs["parent"]
    controller.database.get_best_program = lambda: parent
    futures = {}
    submit = controller._submit_iteration

    def record_submit(iteration):
        futures[iteration] = submit(iteration)
        return futures[iteration]

    controller._submit_iteration = record_submit

    async def exercise():
        evolution = asyncio.create_task(controller.run_evolution(0, 2))
        deadline = time.monotonic() + 10
        try:
            while not (entered.is_set() and 1 in futures and futures[1].running()):
                assert time.monotonic() < deadline
                await asyncio.sleep(0.002)
            assert not futures[1].done()
            assert futures[1].cancel() is False
            controller.request_shutdown()
            assert await asyncio.wait_for(evolution, 10) is parent
            # The first worker is still inside evaluation; its fatal has not
            # happened yet, so only the later shutdown/drain can report it.
            assert not controller._worker_fatal_event.is_set()
            assert not futures[0].done()
        finally:
            if not evolution.done():
                evolution.cancel()
                await asyncio.gather(evolution, return_exceptions=True)

    try:
        asyncio.run(exercise())
        release.set()
        with pytest.raises(ResourceContainmentFatal, match="during process pool shutdown") as caught:
            controller.stop()
        assert caught.value.reason_code == "worker_containment_failed"
        assert controller.executor is None
        assert controller._worker_fatal_event.is_set()
        with pytest.raises(ResourceContainmentFatal, match="synthetic queued-call failure"):
            futures[0].result(timeout=1)
        assert futures[1].result(timeout=1).error == "Evolution stopped before worker iteration"
        assert log.read_text().splitlines() == ["generation", "candidate"]
        controller.stop()  # Drained pool: a second stop must not repeat the fatal.
    finally:
        release.set()
        controller.stop()


def test_stop_during_generation_skips_candidate_evaluation(tmp_path, monkeypatch):
    controller, entered, release, log = _gated_pool(tmp_path, monkeypatch, mp.get_context("spawn"))
    try:
        future = controller._submit_iteration(0)
        assert entered.wait(10)
        controller.request_shutdown()
        release.set()
        skipped = future.result(timeout=10)
        assert skipped.error == "Evolution stopped before candidate evaluation"
        assert skipped.child_program_dict is None
        assert not controller._worker_fatal_event.is_set()
        assert controller._submit_iteration(1) is None
        assert log.read_text().splitlines() == ["generation"]
    finally:
        release.set()
        controller.stop()


@pytest.mark.parametrize("stage,message,calls", [
    ("prompt", "Evolution stopped before generation", ["prompt"]),
    ("parse", "Evolution stopped before candidate evaluation", ["generation", "parse"]),
])
def test_stop_after_prompt_or_parse_does_not_cross_next_execution_boundary(
    tmp_path, monkeypatch, stage, message, calls,
):
    controller, entered, release, log = _gated_pool(
        tmp_path, monkeypatch, mp.get_context("spawn"), stop_during=stage,
    )
    try:
        release.set()
        future = controller._submit_iteration(0)
        skipped = future.result(timeout=10)
        assert skipped.error == message
        assert skipped.child_program_dict is None
        assert log.read_text().splitlines() == calls
    finally:
        release.set()
        controller.stop()
