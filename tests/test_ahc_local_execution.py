"""Exercise real local scheduling bodies without optional AHC packages/Ray."""

import ast
from concurrent.futures import ThreadPoolExecutor, as_completed
import logging
import os
from pathlib import Path
import shutil
import tempfile
import threading
import time
from types import ModuleType, SimpleNamespace
import uuid

import pytest

from test_ahc_ray_initialization import ahc_utils


ROOT = Path(__file__).resolve().parents[1]
CASE_SOURCE = ROOT / "openevolve_adapted/examples/ahc/lib/tool_wrappers/case_runner.py"


def _function(path, name, namespace):
    node = next(n for n in ast.parse(path.read_text()).body if isinstance(n, ast.FunctionDef) and n.name == name)
    tree = ast.Module(body=[ast.ImportFrom(module="__future__", names=[ast.alias(name="annotations")], level=0), node], type_ignores=[])
    exec(compile(ast.fix_missing_locations(tree), str(path), "exec"), namespace)
    return namespace[name]


def _local_cases(monkeypatch, tmp_path, *, fail=False):
    monkeypatch.setenv("AHC_EXECUTION_MODE", "local")
    counters = {"active": 0, "peak": 0, "calls": []}
    lock = threading.Lock()
    accepted = SimpleNamespace(value="ACCEPTED")
    internal = SimpleNamespace(value="INTERNAL_ERROR")

    def ray_forbidden(*args, **kwargs):
        pytest.fail("local evaluator contacted Ray")

    def case(*args, **kwargs):
        with lock:
            counters["active"] += 1
            counters["peak"] = max(counters["peak"], counters["active"])
            counters["calls"].append(args)
        try:
            if fail:
                raise BlockingIOError(11, "could not spawn threads")
            time.sleep(0.001)
            return SimpleNamespace(judge_result=accepted, absolute_score=float(args[8]), message="")
        finally:
            with lock:
                counters["active"] -= 1

    # The real function's cleanup performs a local relative import only.
    package = ModuleType("ahc_local_case_test")
    package.__path__ = []
    monkeypatch.setitem(__import__("sys").modules, package.__name__, package)
    utils = ModuleType("ahc_local_case_test.utils")
    utils.get_cache_dir = lambda: tmp_path / "cache"
    monkeypatch.setitem(__import__("sys").modules, utils.__name__, utils)
    namespace = {
        "__package__": "ahc_local_case_test.tool_wrappers",
        "os": os, "Path": Path, "time": time, "uuid": uuid,
        "tempfile": tempfile, "shutil": shutil, "ThreadPoolExecutor": ThreadPoolExecutor,
        "as_completed": as_completed, "CaseResult": SimpleNamespace,
        "JudgeResult": SimpleNamespace(ACCEPTED=accepted, INTERNAL_ERROR=internal),
        "logger": logging.getLogger(__name__), "constants": SimpleNamespace(REJECTED_ABSOLUTE_SCORE=0),
        "ray": SimpleNamespace(remote=ray_forbidden, get=ray_forbidden),
        "run_single_case_remote": case,
        "setup_paths_compile": lambda path, *args: SimpleNamespace(code_file=path / "code.cpp", object_file=path / "code"),
        "run_compile_container": lambda *args: None,
    }
    for name in ("get_compile_volumes", "build_compile_command", "build_batch_run_command", "build_batch_judge_command", "build_reactive_judge_command", "build_vis_command"):
        namespace[name] = lambda *args: "unchanged-test-command"
    run = _function(CASE_SOURCE, "run_cases", namespace)
    kind = SimpleNamespace(value="BATCH")
    options = dict(inputs=[str(i) for i in range(150)], code="int main(){}", code_language=kind,
                   judge_version=kind, time_limit=2.0, memory_limit=1024, problem_id="ahc058",
                   problem_type=kind, tool_dir=tmp_path / "cache", return_details=False,
                   skip_local_visualization=True, num_workers=2, base_dir=tmp_path / "work")
    return run, options, counters


def test_all_150_cases_keep_order_and_scoring_with_two_local_workers(monkeypatch, tmp_path):
    run, options, counters = _local_cases(monkeypatch, tmp_path)
    results = run(**options)
    assert len(results) == 150
    assert [r.absolute_score for r in results] == list(range(150))
    assert len(counters["calls"]) == 150 and counters["peak"] == 2
    assert all(args[4:8] == ("ahc058", 2.0, 1024, "BATCH") for args in counters["calls"])
    assert not list((tmp_path / "work").glob("ahc_cases_*"))


def test_thread_spawn_failure_propagates_instead_of_zero_score(monkeypatch, tmp_path):
    run, options, counters = _local_cases(monkeypatch, tmp_path, fail=True)
    with pytest.raises(BlockingIOError, match="could not spawn threads"):
        run(**options)
    assert counters["peak"] <= 2


def test_direct_subprocess_spawn_failure_is_not_candidate_exit(ahc_utils, monkeypatch, tmp_path):
    module, calls, _ = ahc_utils
    monkeypatch.setenv("AHC_EXECUTION_MODE", "local")

    def fail(*args, **kwargs):
        raise BlockingIOError(11, "Resource temporarily unavailable")

    monkeypatch.setattr(module.subprocess, "Popen", fail)
    with pytest.raises(BlockingIOError):
        module.run_command_direct("true", {}, str(tmp_path), timeout=1)
    assert calls == []


def test_worker_internal_error_is_not_successful_ahc_evaluation():
    from openevolve_adapted.examples.ahc.evaluators import _evaluator_worker as worker

    with pytest.raises(RuntimeError, match="infrastructure"):
        worker._success_payload("ahc058", {"case_results": [SimpleNamespace(
            judge_result="INTERNAL_ERROR", message="worker failed", absolute_score=0,
        )]})
