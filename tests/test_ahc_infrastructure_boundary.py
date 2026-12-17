"""Actual AHC boundary functions with lightweight dependency/fault injection."""

import json
import os
from pathlib import Path
import pickle
import sys
import tempfile
import time
from types import ModuleType, SimpleNamespace

import pytest

from test_ahc_local_execution import CASE_SOURCE, _function
from test_ahc_ray_initialization import ahc_utils


ROOT = Path(__file__).resolve().parents[1]
TASK_SOURCE = ROOT / "openevolve_adapted/examples/ahc/lib/eval_task.py"


@pytest.fixture(params=["local", "ray-default"])
def execution_mode(request, monkeypatch):
    if request.param == "local":
        monkeypatch.setenv("AHC_EXECUTION_MODE", "local")
    else:
        monkeypatch.delenv("AHC_EXECUTION_MODE", raising=False)
    return request.param


def _task(monkeypatch, tmp_path, *, error=None, error_phase="load", verdict="ACCEPTED"):
    cache = tmp_path / "cache"
    tester_dir = cache / "tester_binaries"
    tester_dir.mkdir(parents=True)

    def load(*args):
        if error is not None and error_phase == "load":
            raise error
        problem = SimpleNamespace(
            constraints=SimpleNamespace(time_limit=2.0, memory_limit=1024),
            metadata=SimpleNamespace(problem_type="BATCH"),
        )
        return problem, None, None, None, None

    def execute(*args, **kwargs):
        if error is not None and error_phase == "execute":
            raise error
        # Only the optional evaluator workload is replaced. File transfer,
        # dispatch, cleanup, and the worker's verdict conversion are real.
        results = [SimpleNamespace(
            judge_result=verdict, absolute_score=0.0,
            message="could not spawn threads" if verdict == "RUNTIME_ERROR" else "",
        )]
        with open(args[5], "wb") as output:
            pickle.dump(results, output)
        return args[5]

    remote = SimpleNamespace(remote=execute)
    remote.options = lambda **kwargs: remote
    namespace = {
        "os": os, "Path": Path, "pickle": pickle, "tempfile": tempfile,
        "get_cache_dir": lambda: cache,
        "load_local_problem": load,
        "setup_cached_tester_dir": lambda *args: tester_dir,
        "CodeLanguage": SimpleNamespace(CPP20=SimpleNamespace(value="cpp20")),
        "JudgeVersion": SimpleNamespace(V202301=SimpleNamespace(value="202301")),
        "run_cases_remote": execute, "_get_exec_fn": lambda *args: remote,
        "ray": SimpleNamespace(get=lambda value: value),
    }
    _function(TASK_SOURCE, "get_ale_bench_error", namespace)
    run = _function(TASK_SOURCE, "run_ale_bench_task", namespace)
    module = ModuleType("openevolve_adapted.examples.ahc.lib.eval_task")
    module.run_ale_bench_task = run
    monkeypatch.setitem(sys.modules, module.__name__, module)
    return run


def _run_worker(monkeypatch, tmp_path):
    from openevolve_adapted.examples.ahc.evaluators import _evaluator_worker as worker

    program = tmp_path / "candidate.cpp"
    program.write_text("int main() {}")
    output = tmp_path / "result.json"
    monkeypatch.setattr(sys, "argv", [
        "worker", "--program-path", str(program), "--problem-id", "ahc058",
        "--temp-dir", str(tmp_path / "work"), "--output-json", str(output),
    ])
    exit_code = worker.main()
    return exit_code, json.loads(output.read_text())


@pytest.mark.parametrize("error,phase", [
    (FileNotFoundError("official standings CSV is absent"), "load"),
    (BlockingIOError(11, "could not spawn threads"), "load"),
    (RuntimeError("Ray worker unavailable during compile"), "execute"),
])
def test_evaluator_exceptions_reach_worker_infrastructure_handler(
    execution_mode, monkeypatch, tmp_path, error, phase,
):
    _task(monkeypatch, tmp_path, error=error, error_phase=phase)
    exit_code, payload = _run_worker(monkeypatch, tmp_path)
    assert exit_code == 1
    assert payload["ok"] is False
    assert payload["artifacts"]["infrastructure_status"] == "failed"
    assert payload["artifacts"]["exception_class"] == type(error).__name__
    assert str(error) in payload["error"]
    assert payload["metrics"]["raw_score"] is None
    assert not list((tmp_path / "work/tmp").iterdir())


@pytest.mark.parametrize("verdict", [
    "ACCEPTED", "COMPILATION_ERROR", "WRONG_ANSWER", "RUNTIME_ERROR", "TIME_LIMIT_EXCEEDED",
])
def test_candidate_verdicts_and_valid_zero_are_evaluated_results(
    execution_mode, monkeypatch, tmp_path, verdict,
):
    _task(monkeypatch, tmp_path, verdict=verdict)
    exit_code, payload = _run_worker(monkeypatch, tmp_path)
    assert exit_code == 0 and payload["ok"] is True
    assert "infrastructure_status" not in payload["artifacts"]
    assert payload["metrics"]["correctness"] == float(verdict == "ACCEPTED")
    assert payload["metrics"]["raw_score"] == 0.0
    assert payload["metrics"]["ahc_ale_bench_executed"] is True


def _compiler(tmp_path, command):
    object_file = tmp_path / "candidate"
    object_file.touch()
    namespace = {
        "run_command_direct": command,
        "CodeLanguage": SimpleNamespace(PYTHON="python"),
        "JudgeResult": SimpleNamespace(COMPILATION_ERROR="COMPILATION_ERROR"),
        "CaseResult": SimpleNamespace,
        "constants": SimpleNamespace(
            WORK_DIR=str(tmp_path), COMPILE_TIMEOUT=1,
            MAX_MEMORY_LIMIT=None, REJECTED_ABSOLUTE_SCORE=0.0,
        ),
    }
    compile_program = _function(CASE_SOURCE, "run_compile_container", namespace)
    return lambda: compile_program("cpp20", "202301", SimpleNamespace(object_file=object_file), {}, "true")


def test_compiler_spawn_failure_propagates_in_both_modes(
    execution_mode, ahc_utils, monkeypatch, tmp_path,
):
    module, calls, _ = ahc_utils

    def fail(*args, **kwargs):
        raise BlockingIOError(11, "Resource temporarily unavailable")

    monkeypatch.setattr(module.subprocess, "Popen", fail)
    with pytest.raises(BlockingIOError):
        _compiler(tmp_path, module.run_command_direct)()
    assert calls == []


@pytest.mark.parametrize("exit_code", [1, 124])
def test_compiler_nonzero_exit_and_timeout_remain_candidate_failures(tmp_path, exit_code):
    result = _compiler(tmp_path, lambda **kwargs: (exit_code, "", "candidate compile failure"))()
    assert result.judge_result == "COMPILATION_ERROR"
    assert result.absolute_score == 0


def test_candidate_subprocess_thread_error_remains_runtime_error(
    execution_mode, ahc_utils, tmp_path,
):
    module, _, _ = ahc_utils
    namespace = {
        "run_command_direct": module.run_command_direct, "time": time,
        "TIME_LIMIT_TOLERANCE": 0.5,
        "CaseResult": SimpleNamespace,
        "JudgeResult": SimpleNamespace(RUNTIME_ERROR="RUNTIME_ERROR", TIME_LIMIT_EXCEEDED="TIME_LIMIT_EXCEEDED"),
        "constants": SimpleNamespace(WORK_DIR=str(tmp_path), MAX_MEMORY_LIMIT=None, REJECTED_ABSOLUTE_SCORE=0.0),
    }
    run = _function(CASE_SOURCE, "run_batch_run_container", namespace)
    # Execute a real child process: its own stderr is not an evaluator exception.
    result = run("cpp20", "202301", 10, {}, "printf 'could not spawn threads' >&2; exit 1", "input")
    assert result.judge_result == "RUNTIME_ERROR"
    assert result.error_str == "could not spawn threads"


@pytest.mark.parametrize("used", [False, True])
def test_only_required_missing_official_tool_is_infrastructure_failure(
    execution_mode, ahc_utils, tmp_path, used,
):
    module, _, _ = ahc_utils
    volumes = {str(tmp_path / "missing_tester"): {"bind": "/judge/target/release/tester"}}
    command = "/judge/target/release/tester" if used else "true"
    if used:
        with pytest.raises(FileNotFoundError, match="Binary not found"):
            module.run_command_direct(command, volumes, str(tmp_path), timeout=1)
    else:
        assert module.run_command_direct(command, volumes, str(tmp_path), timeout=1) == (0, "", "")
