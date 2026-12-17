from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path
from uuid import uuid4

from openevolve.evaluation_result import EvaluationResult
from openevolve.modular_utils.evaluation_controller import get_current_problem_config
from openevolve.utils.metrics_utils import create_evaluation_metrics


TASK_DIR = Path(__file__).resolve().parent.parent
OPENEVOLVE_ROOT = TASK_DIR.parent.parent
REPO_ROOT = OPENEVOLVE_ROOT.parent
for path in (REPO_ROOT, OPENEVOLVE_ROOT, TASK_DIR):
    path_str = str(path)
    if path_str not in sys.path:
        sys.path.insert(0, path_str)

from openevolve_adapted.examples.ahc.compiler_shim import CompilerSelectionError, ensure_gpp12_shim


PROBLEM_CONFIG = get_current_problem_config()


def _cache_error(problem_id: str) -> str | None:
    cache_dir = Path(
        os.environ.get("AHC_CACHE_DIR")
        or os.environ.get("ALE_BENCH_CACHE")
        or (TASK_DIR / "lib" / "cache")
    )
    tester_dir = cache_dir / "tester_binaries"
    public_inputs_dir = cache_dir / "public_inputs_150"
    tester_file = tester_dir / f"{problem_id}_tester"

    if not cache_dir.exists():
        return (
            f"AHC cache directory not found: {cache_dir}. "
            f"Run openevolve_adapted/examples/ahc/get_cache.sh first."
        )
    if not tester_file.exists():
        return (
            f"Missing cached tester binary for {problem_id}: {tester_file}. "
            f"Run openevolve_adapted/examples/ahc/get_cache.sh first."
        )
    if not public_inputs_dir.exists():
        return (
            f"Missing cached public inputs: {public_inputs_dir}. "
            f"Run openevolve_adapted/examples/ahc/get_cache.sh first."
        )
    return None


def _program_diagnostics(program_path: str) -> dict[str, str]:
    try:
        text = Path(program_path).read_text(encoding="utf-8", errors="replace")
    except Exception as exc:
        return {"program_read_error": str(exc)}

    lines = text.splitlines()
    return {
        "program_sha256": hashlib.sha256(text.encode("utf-8")).hexdigest(),
        "program_length": str(len(text)),
        "contains_main": str("int main" in text),
        "first_line": lines[0][:300] if lines else "",
        "last_line": lines[-1][:300] if lines else "",
        "program_preview": "\n".join(lines[:20])[:2000],
    }


def _error_result(
    message: str,
    raw_score: float | None = None,
    artifacts: dict[str, str] | None = None,
) -> EvaluationResult:
    metrics = create_evaluation_metrics(
        combined_score=-1_000_000.0,
        validity=0.0,
        raw_score=raw_score,
        correctness=0.0,
        reward=0.0,
    )
    result_artifacts = {"error": message}
    if artifacts:
        result_artifacts.update({str(key): str(value) for key, value in artifacts.items()})
    return EvaluationResult(metrics=metrics, artifacts=result_artifacts)


def _run_ale_bench_task(*args, **kwargs):
    from openevolve_adapted.examples.ahc.lib.eval_task import run_ale_bench_task

    return run_ale_bench_task(*args, **kwargs)


def _count_accepted(case_results) -> int:
    # TTT-discover alignment: only exact ACCEPTED verdicts count.
    #
    # Avoid importing examples.ahc.lib here: that package __init__ pulls in
    # heavy/problem-specific dependencies (modal, data loaders, etc.) that are
    # unrelated to verdict counting and can fail in lightweight evaluation
    # environments. The vendored JudgeResult is a str Enum, so exact string
    # comparison on `.value` preserves upstream semantics without side effects.
    accepted = 0
    for case_result in case_results:
        judge_result = getattr(case_result, "judge_result", None)
        judge_value = getattr(judge_result, "value", judge_result)
        if judge_value == "ACCEPTED":
            accepted += 1
    return accepted


# TTT-discover AHC reward normalization constants (examples/ahc/env.py).
# ahc039: reward = raw_score / 1500. ahc058: raw_score / 1500 / 2000.
_AHC_REWARD_DIVISORS = {
    "ahc039": 1500.0,
    "ahc058": 1500.0 * 2000.0,
}


def _ahc_reward(problem_id: str, raw_score: float) -> float:
    divisor = _AHC_REWARD_DIVISORS.get(problem_id, 1500.0)
    return float(raw_score) / divisor


def _worker_env() -> dict[str, str]:
    env = os.environ.copy()
    # Each candidate has its own worker. Polars' native pool is independent of
    # OpenMP/BLAS and must be bounded before that process imports Polars.
    env["POLARS_MAX_THREADS"] = "1"
    if env.get("AHC_EXECUTION_MODE") == "local":
        # The isolated py311 process must never join the py312 training Ray.
        env.pop("RAY_ADDRESS", None)
        for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
            env[key] = "1"
    pythonpath_parts = [str(REPO_ROOT), str(OPENEVOLVE_ROOT), str(TASK_DIR)]
    if env.get("PYTHONPATH"):
        pythonpath_parts.append(env["PYTHONPATH"])
    env["PYTHONPATH"] = os.pathsep.join(pythonpath_parts)
    shim_dir = ensure_gpp12_shim()
    env["PATH"] = os.pathsep.join([str(shim_dir), env.get("PATH", "")])
    return env


def _worker_error_result(
    message: str,
    program_path: str,
    error_type: str,
    *,
    stderr: str | bytes = "",
    stdout: str | bytes = "",
    exit_code: int | None = None,
    artifacts: dict[str, str] | None = None,
) -> EvaluationResult:
    stderr = stderr.decode("utf-8", errors="replace") if isinstance(stderr, bytes) else stderr
    stdout = stdout.decode("utf-8", errors="replace") if isinstance(stdout, bytes) else stdout
    details = _program_diagnostics(program_path)
    details.update(artifacts or {})
    if any(marker in message + stderr for marker in (
        "ThreadPoolBuildError", "could not spawn threads", "can't start new thread",
    )):
        error_type = "ahc_worker_thread_resource_exhausted"
    details.update({
        "infrastructure_status": "failed",
        "error_type": error_type,
        "worker_stderr": stderr[-4000:],
        "worker_stdout": stdout[-2000:],
    })
    if exit_code is not None:
        # This is the evaluator process, not the candidate's exit code.
        details["worker_exit_code"] = str(exit_code)
    return _error_result(message, artifacts=details)


def _coerce_worker_metrics(payload) -> dict[str, float]:
    metrics = payload.get("metrics")
    if not isinstance(metrics, dict):
        raise ValueError("AHC worker JSON is missing metrics dict")
    coerced: dict[str, float] = {}
    for key, value in metrics.items():
        if isinstance(value, (int, float)):
            coerced[str(key)] = float(value)
    return coerced


def _coerce_worker_artifacts(payload) -> dict[str, str]:
    artifacts = payload.get("artifacts", {})
    if not isinstance(artifacts, dict):
        return {}
    return {str(key): str(value) for key, value in artifacts.items()}


def _cleanup_worker_output(output_json: Path) -> None:
    if os.environ.get("AHC_KEEP_WORKER_OUTPUT") == "1":
        return
    try:
        output_json.unlink(missing_ok=True)
    except OSError:
        pass


def _run_worker_evaluation(program_path: str, problem_id: str, log_dir: str, num_cpus_per_task: int) -> EvaluationResult:
    ahc_python = os.environ.get("AHC_PYTHON")
    if not ahc_python:
        return _worker_error_result(
            "AHC_PYTHON is not set; cannot run isolated AHC evaluator worker",
            program_path, "ahc_worker_unavailable",
        )

    python_path = Path(ahc_python)
    if not python_path.exists():
        return _worker_error_result(
            f"AHC_PYTHON does not exist: {python_path}", program_path, "ahc_worker_unavailable",
        )

    worker_path = TASK_DIR / "evaluators" / "_evaluator_worker.py"
    output_dir = Path(log_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    output_json = output_dir / f"ahc_worker_result_{os.getpid()}_{uuid4().hex}.json"

    cmd = [
        str(python_path),
        str(worker_path),
        "--program-path",
        str(program_path),
        "--problem-id",
        problem_id,
        "--temp-dir",
        str(log_dir),
        "--num-cpus-per-task",
        str(num_cpus_per_task),
        "--output-json",
        str(output_json),
    ]
    timeout_s = int(os.environ.get("AHC_WORKER_TIMEOUT", "540"))
    try:
        try:
            completed = subprocess.run(
                cmd,
                capture_output=True,
                env=_worker_env(),
                text=True,
                timeout=timeout_s,
                check=False,
            )
        except subprocess.TimeoutExpired as exc:
            return _worker_error_result(
                f"AHC worker timed out after {timeout_s}s.",
                program_path, "ahc_worker_timeout",
                stderr=exc.stderr or "", stdout=exc.stdout or "",
            )
        except CompilerSelectionError as exc:
            return _worker_error_result(
                f"Failed to select AHC compiler: {exc}", program_path, "ahc_compiler_unavailable",
            )
        except Exception as exc:
            return _worker_error_result(
                f"Failed to launch AHC worker: {exc}", program_path, "ahc_worker_launch_failed",
            )

        stderr = (completed.stderr or "").strip()
        stdout = (completed.stdout or "").strip()
        if not output_json.exists():
            return _worker_error_result(
                "AHC worker did not produce output JSON. "
                f"exit_code={completed.returncode} stderr={stderr[:2000]} stdout={stdout[:2000]}",
                program_path, "ahc_worker_missing_output",
                stderr=stderr, stdout=stdout, exit_code=completed.returncode,
            )

        try:
            payload = json.loads(output_json.read_text(encoding="utf-8"))
            if not isinstance(payload, dict):
                raise ValueError("AHC worker JSON must be an object")
        except Exception as exc:
            return _worker_error_result(
                f"AHC worker produced invalid output JSON: {exc}. "
                f"exit_code={completed.returncode} stderr={stderr[:2000]}",
                program_path, "ahc_worker_invalid_output",
                stderr=stderr, stdout=stdout, exit_code=completed.returncode,
            )

        artifacts = _coerce_worker_artifacts(payload)
        if stderr:
            artifacts["worker_stderr"] = stderr[-4000:]
        artifacts.update(_program_diagnostics(program_path))

        if completed.returncode != 0:
            error = str(payload.get("error") or stderr or "AHC worker failed")
            return _worker_error_result(
                f"{error}. exit_code={completed.returncode}", program_path, "ahc_worker_failed",
                stderr=stderr, stdout=stdout, exit_code=completed.returncode, artifacts=artifacts,
            )

        if not payload.get("ok"):
            error = str(payload.get("error") or "AHC worker reported evaluation failure")
            if artifacts.get("infrastructure_status") == "failed":
                return _worker_error_result(
                    error, program_path, "ahc_worker_failed",
                    stderr=stderr, stdout=stdout, exit_code=completed.returncode, artifacts=artifacts,
                )
            return _error_result(error, artifacts=artifacts)

        try:
            metrics = _coerce_worker_metrics(payload)
        except Exception as exc:
            return _worker_error_result(
                str(exc), program_path, "ahc_worker_invalid_output",
                stderr=stderr, stdout=stdout, exit_code=completed.returncode, artifacts=artifacts,
            )

        return EvaluationResult(metrics=metrics, artifacts=artifacts)
    finally:
        _cleanup_worker_output(output_json)


def evaluate(program_path, temp_dir=None):
    problem_id = PROBLEM_CONFIG["core_parameters"]["problem_id"]
    cache_error = _cache_error(problem_id)
    if cache_error is not None:
        return _worker_error_result(cache_error, program_path, "ahc_cache_unavailable")

    log_dir = temp_dir or str(TASK_DIR)
    num_cpus_per_task = int(os.environ.get("EVAL_CPUS_PER_TASK", "2"))
    if os.environ.get("AHC_PYTHON"):
        return _run_worker_evaluation(str(program_path), problem_id, log_dir, num_cpus_per_task)

    with open(program_path, "r", encoding="utf-8") as handle:
        code = handle.read()

    result = _run_ale_bench_task(
        code,
        problem_id=problem_id,
        lite_version=False,
        log_dir=log_dir,
        num_cpus_per_task=num_cpus_per_task,
    )
    if "case_results" not in result:
        return _error_result(
            result.get("msg", "ALE-Bench evaluation failed"),
            artifacts=_program_diagnostics(str(program_path)),
        )

    case_results = result["case_results"]
    num_public_cases = len(case_results)
    accepted = _count_accepted(case_results)
    raw_score = (
        sum(float(getattr(case_result, "absolute_score", 0.0)) for case_result in case_results) / num_public_cases
        if num_public_cases
        else 0.0
    )

    reward = _ahc_reward(problem_id, raw_score)
    metrics = create_evaluation_metrics(
        combined_score=raw_score,
        validity=1.0,
        raw_score=raw_score,
        correctness=1.0 if accepted == num_public_cases else 0.0,
        accepted_fraction=(accepted / num_public_cases) if num_public_cases else 0.0,
        reward=reward,
        ahc_ale_bench_executed=True,
    )
    return EvaluationResult(
        metrics=metrics,
        artifacts={
            "problem_id": problem_id,
            "num_public_cases": str(num_public_cases),
            "accepted": str(accepted),
        },
    )
