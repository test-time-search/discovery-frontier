from __future__ import annotations

import json
import math
import os
import signal
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any

from openevolve_adapted.examples.gpu_mode.backend_config import GPU_TARGET_SOURCE_DEFAULT
from openevolve_adapted.examples.gpu_mode.problem_metadata import get_gpu_problem_target


INVALID_COMBINED_SCORE = -1e15
DEFAULT_LOCAL_WORKER_TIMEOUT_SECONDS = 1200
LOCAL_BACKEND_NAME = "local_hpc"


def _repo_root() -> Path:
    return Path(__file__).resolve().parents[3]


def _openevolve_root() -> Path:
    return _repo_root() / "openevolve_adapted"


def _gpu_lib_root() -> Path:
    return Path(__file__).resolve().parent / "lib"


def _python_version() -> str:
    return f"{sys.version_info.major}.{sys.version_info.minor}.{sys.version_info.micro}"


def static_code_gate(code: str, problem_id: str) -> str | None:
    if "@triton.jit" not in code:
        return "Code must contain @triton.jit."
    if problem_id == "trimul" and "identity" in code:
        return "Identity kernel is not allowed for trimul."
    return None


def _normalized_gpu_name(name: object) -> str:
    return str(name or "").upper().replace("_", " ").replace("-", " ")


def gpu_type_matches(actual_gpu_name: object, expected_gpu_type: str) -> bool:
    expected = _normalized_gpu_name(expected_gpu_type).strip()
    if not expected:
        return False
    return expected in _normalized_gpu_name(actual_gpu_name)


def _target_payload_fields(problem_id: str, target_id: str | None, gpu_target_source: str) -> dict[str, Any]:
    target = get_gpu_problem_target(problem_id, target_id)
    return {
        "problem_id": target.problem_id,
        "task_yaml": str(target.task_yaml),
        "expected_gpu_type": target.gpu_type,
        "score_scale": target.score_scale,
        "gpu_target_id": target.target_id,
        "formal_closure_target": target.formal_closure,
        "gpu_target_source": gpu_target_source,
    }


def _target_environment(problem_id: str, target_id: str | None, gpu_target_source: str) -> dict[str, Any]:
    target = get_gpu_problem_target(problem_id, target_id)
    return {
        "verifier_backend": LOCAL_BACKEND_NAME,
        "problem_id": target.problem_id,
        "profile": target.profile,
        "gpu_type": target.gpu_type,
        "expected_gpu_type": target.gpu_type,
        "gpu_target_id": target.target_id,
        "formal_closure_target": target.formal_closure,
        "gpu_target_source": gpu_target_source,
        "score_scale": target.score_scale,
        "task_yaml": str(target.task_yaml),
    }


def local_failure_payload(
    *,
    status: str,
    message: str,
    details: dict[str, Any] | None = None,
    environment: dict[str, Any] | None = None,
) -> dict[str, Any]:
    return {
        "status": status,
        "message": message,
        "details": details or {},
        "environment": environment or {},
        "normalized_metrics": {
            "correctness": 0.0,
            "validity": 0.0,
            "raw_score": None,
            "reward": 0.0,
            "combined_score": INVALID_COMBINED_SCORE,
        },
    }


def local_success_payload(
    *,
    score_seconds: float,
    score_scale: float,
    environment: dict[str, Any],
    details: dict[str, Any] | None = None,
) -> dict[str, Any]:
    raw_score = float(score_seconds) * 1_000_000.0
    reward = float(score_scale) / raw_score if raw_score > 0 else 0.0
    return {
        "status": "success",
        "message": "GPU local HPC verifier completed successfully.",
        "details": {
            "score_seconds": float(score_seconds),
            "score_scale": float(score_scale),
            **(details or {}),
        },
        "environment": environment,
        "normalized_metrics": {
            "correctness": 1.0,
            "validity": 1.0,
            "raw_score": raw_score,
            "reward": reward,
            "combined_score": -raw_score,
        },
    }


def compute_score_seconds_from_leaderboard(result: Any, task: Any) -> float:
    leaderboard = result.runs["leaderboard"].run.result
    num_benchmarks = int(leaderboard["benchmark-count"])
    ranking_by = getattr(getattr(task, "ranking_by", None), "value", getattr(task, "ranking_by", "last"))
    if ranking_by == "last":
        if num_benchmarks != 1:
            raise ValueError(
                "Expected submission to have exactly one benchmark, "
                f"got {num_benchmarks}."
            )
        return float(leaderboard["benchmark.0.mean"]) / 1e9
    scores = [float(leaderboard[f"benchmark.{i}.mean"]) / 1e9 for i in range(num_benchmarks)]
    if ranking_by == "mean":
        return sum(scores) / len(scores)
    if ranking_by == "geom":
        return math.pow(math.prod(scores), 1.0 / num_benchmarks)
    raise ValueError(f"Invalid ranking criterion {ranking_by}")


def _run_execution_failure(run: Any, *, stage: str, environment: dict[str, Any]) -> dict[str, Any] | None:
    exit_code = getattr(run, "exit_code", None)
    # Exit 112 is the evaluator's ordinary correctness rejection, not a crash.
    if run is not None and getattr(run, "success", True) and exit_code in (None, 0, 112):
        return None
    verdict = getattr(run, "result", None) or {}
    stderr = str(getattr(run, "stderr", ""))
    verifier_oom = verdict.get("verifier.error_type") == "gpu_verifier_out_of_memory"
    verifier_phase = verdict.get("verifier.error_phase")
    payload = local_failure_payload(
        status="verifier_out_of_memory" if verifier_oom else f"{stage}_execution_failed",
        message=(f"GPU verifier ran out of memory during {stage}/{verifier_phase}: {stderr}"
                 if verifier_oom else f"{stage.capitalize()} execution failed: {stderr}"),
        details={
            "stage": stage,
            "stderr": stderr,
            "exit_code": exit_code,
            "run_success": bool(getattr(run, "success", False)),
            "run_result": verdict,
            "verifier_error_phase": verifier_phase,
        },
        environment=environment,
    )
    if verifier_oom:
        # Only the trusted verifier boundary emits this verdict. A generic OOM
        # in candidate code must not be promoted to an infrastructure failure.
        payload.update(infrastructure_status="failed", error_type="gpu_verifier_out_of_memory")
    return payload


def evaluate_full_result(
    *,
    result: Any,
    task: Any,
    score_scale: float,
    environment: dict[str, Any],
) -> dict[str, Any]:
    if not getattr(result, "success", False):
        return local_failure_payload(
            status="execution_failed",
            message=str(getattr(result, "error", "") or "Local GPU evaluation failed."),
            details={"result_success": bool(getattr(result, "success", False))},
            environment=environment,
        )
    if "test" not in getattr(result, "runs", {}):
        return local_failure_payload(
            status="missing_test_results",
            message="Local GPU evaluation did not return test results.",
            details={"run_keys": sorted(str(key) for key in result.runs)},
            environment=environment,
        )
    test_run = result.runs["test"].run
    test_failure = _run_execution_failure(test_run, stage="test", environment=environment)
    if test_failure is not None:
        return test_failure
    if not getattr(test_run, "passed", False):
        return local_failure_payload(
            status="correctness_failed",
            message="Submission failed correctness tests.",
            details={"test_passed": False},
            environment=environment,
        )
    if "leaderboard" not in result.runs:
        return local_failure_payload(
            status="missing_leaderboard",
            message="Local GPU evaluation did not return leaderboard results.",
            details={"run_keys": sorted(str(key) for key in result.runs)},
            environment=environment,
        )
    leaderboard_run = result.runs["leaderboard"].run
    leaderboard_failure = _run_execution_failure(leaderboard_run, stage="leaderboard", environment=environment)
    if leaderboard_failure is not None:
        return leaderboard_failure
    if not getattr(leaderboard_run, "passed", True):
        return local_failure_payload(
            status="correctness_failed",
            message="Submission failed leaderboard correctness tests.",
            details={"stage": "leaderboard", "exit_code": getattr(leaderboard_run, "exit_code", None),
                     "stderr": str(getattr(leaderboard_run, "stderr", "")),
                     "run_result": getattr(leaderboard_run, "result", None) or {}},
            environment=environment,
        )
    try:
        score_seconds = compute_score_seconds_from_leaderboard(result, task)
    except Exception as exc:
        return local_failure_payload(
            status="score_compute_failed",
            message=f"Could not compute leaderboard score: {exc}",
            details={"exception_type": type(exc).__name__},
            environment=environment,
        )
    return local_success_payload(
        score_seconds=score_seconds,
        score_scale=score_scale,
        environment=environment,
        details={"test_passed": bool(test_run.passed), "leaderboard_count": 1},
    )


def _subprocess_env(cuda_visible_devices: str | None) -> dict[str, str]:
    env = os.environ.copy()
    path_parts = [str(_repo_root()), str(_openevolve_root()), str(_gpu_lib_root())]
    existing = env.get("PYTHONPATH")
    if existing:
        path_parts.append(existing)
    env["PYTHONPATH"] = os.pathsep.join(path_parts)
    if cuda_visible_devices is not None:
        env["CUDA_VISIBLE_DEVICES"] = str(cuda_visible_devices)
    return env


def _terminate_worker_process(process: subprocess.Popen, sig: signal.Signals) -> None:
    if os.name != "nt" and hasattr(os, "killpg"):
        try:
            os.killpg(process.pid, sig)
        except OSError:
            pass
        return
    process.kill()


def _invoke_worker(
    *,
    mode: str,
    payload: dict[str, Any],
    cuda_visible_devices: str | None,
    timeout_seconds: int,
) -> dict[str, Any]:
    with tempfile.TemporaryDirectory(prefix="gpu_local_backend_") as temp_dir:
        temp_path = Path(temp_dir)
        input_path = temp_path / "input.json"
        output_path = temp_path / "output.json"
        input_path.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
        command = [
            sys.executable,
            "-m",
            "openevolve_adapted.examples.gpu_mode.local_worker",
            f"--{mode}",
            "--input",
            str(input_path),
            "--output",
            str(output_path),
        ]
        popen_kwargs = {
            "cwd": _repo_root(),
            "env": _subprocess_env(cuda_visible_devices),
            "text": True,
            "stdout": subprocess.PIPE,
            "stderr": subprocess.PIPE,
        }
        if os.name != "nt":
            popen_kwargs["start_new_session"] = True
        process = subprocess.Popen(command, **popen_kwargs)
        try:
            stdout, stderr = process.communicate(timeout=timeout_seconds)
        except subprocess.TimeoutExpired:
            _terminate_worker_process(process, signal.SIGTERM)
            try:
                stdout, stderr = process.communicate(timeout=5)
            except subprocess.TimeoutExpired:
                _terminate_worker_process(process, signal.SIGKILL)
                stdout, stderr = process.communicate()
            return local_failure_payload(
                status="worker_timeout",
                message=f"GPU local worker timed out after {timeout_seconds}s.",
                details={"mode": mode, "stdout": stdout, "stderr": stderr},
            )
        if process.returncode != 0:
            return local_failure_payload(
                status="worker_exception",
                message="GPU local worker subprocess failed.",
                details={
                    "mode": mode,
                    "exit_code": process.returncode,
                    "stdout": stdout,
                    "stderr": stderr,
                },
            )
        try:
            return json.loads(output_path.read_text(encoding="utf-8"))
        except Exception as exc:
            return local_failure_payload(
                status="worker_exception",
                message=f"GPU local worker did not write valid JSON: {exc}",
                details={"mode": mode, "stdout": stdout, "stderr": stderr},
            )


def preflight_local_environment(
    problem_id: str,
    cuda_visible_devices: str | None = None,
    timeout_seconds: int = DEFAULT_LOCAL_WORKER_TIMEOUT_SECONDS,
    target_id: str | None = None,
    gpu_target_source: str = GPU_TARGET_SOURCE_DEFAULT,
) -> dict[str, Any]:
    payload = _target_payload_fields(problem_id, target_id, gpu_target_source)
    return _invoke_worker(
        mode="preflight",
        payload=payload,
        cuda_visible_devices=cuda_visible_devices,
        timeout_seconds=timeout_seconds,
    )


def run_local_hpc_verifier(
    code: str,
    problem_id: str,
    *,
    cuda_visible_devices: str | None = None,
    timeout_seconds: int = DEFAULT_LOCAL_WORKER_TIMEOUT_SECONDS,
    cache_root: Path | None = None,
    target_id: str | None = None,
    gpu_target_source: str = GPU_TARGET_SOURCE_DEFAULT,
) -> dict[str, Any]:
    static_error = static_code_gate(code, problem_id)
    if static_error:
        return local_failure_payload(
            status="static_gate_failed",
            message=static_error,
            details={"preflight_skipped_reason": "static_gate_failed"},
            environment=_target_environment(problem_id, target_id, gpu_target_source),
        )
    payload = {
        **_target_payload_fields(problem_id, target_id, gpu_target_source),
        "code": code,
        "cache_root": str(cache_root) if cache_root is not None else None,
    }
    return _invoke_worker(
        mode="run",
        payload=payload,
        cuda_visible_devices=cuda_visible_devices,
        timeout_seconds=timeout_seconds,
    )
