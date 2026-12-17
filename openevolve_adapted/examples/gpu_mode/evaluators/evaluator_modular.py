from __future__ import annotations

import asyncio
import hashlib
import sys
from pathlib import Path

from openevolve.evaluation_result import EvaluationResult
from openevolve.modular_utils.evaluation_controller import get_current_problem_config
from openevolve.utils.metrics_utils import create_evaluation_metrics
from openevolve_adapted.examples.gpu_mode.backend_config import (
    LOCAL_BACKEND,
    reject_modal_preflight_for_local,
    resolve_gpu_verifier_backend,
    resolve_training_cuda_visible_devices,
    resolve_training_gpu_target_id,
    resolve_training_worker_timeout_seconds,
)
from openevolve_adapted.examples.gpu_mode.local_backend import (
    compute_score_seconds_from_leaderboard,
    local_failure_payload,
    run_local_hpc_verifier,
)
from openevolve_adapted.examples.gpu_mode.problem_metadata import get_effective_gpu_problem_metadata


TASK_DIR = Path(__file__).resolve().parent.parent
LIB_ROOT = TASK_DIR / "lib"
for path in (TASK_DIR, LIB_ROOT):
    path_str = str(path)
    if path_str not in sys.path:
        sys.path.insert(0, path_str)


PROBLEM_CONFIG = get_current_problem_config()
INVALID_COMBINED_SCORE = -1e15


def _code_diagnostics(code: str) -> dict[str, str]:
    stripped_lines = [line for line in code.splitlines() if line.strip()]
    return {
        "program_length": str(len(code)),
        "program_sha256": hashlib.sha256(code.encode("utf-8")).hexdigest(),
        "code_has_triton_jit": str("@triton.jit" in code),
        "code_first_line": stripped_lines[0][:200] if stripped_lines else "",
        "code_last_line": stripped_lines[-1][:200] if stripped_lines else "",
        "code_snippet": code[:500],
    }


def _error_result(
    message: str,
    artifacts: dict | None = None,
) -> EvaluationResult:
    # This local MAP-Elites sentinel must remain far below any slow-but-valid kernel score.
    metrics = create_evaluation_metrics(
        combined_score=INVALID_COMBINED_SCORE,
        validity=0.0,
        raw_score=None,
        correctness=0.0,
        reward=0.0,
    )
    result_artifacts = {"error": message}
    if artifacts:
        result_artifacts.update(artifacts)
    return EvaluationResult(metrics=metrics, artifacts=result_artifacts)


class _SimpleReporter:
    def __init__(self, title: str):
        self.title = title
        self.lines = []

    async def push(self, content: str | list[str]):
        if isinstance(content, str):
            self.lines.append(f"> {content}")
        else:
            for line in content:
                self.lines.append(f"> {line}")
        await self._update_message()

    async def update(self, new_content: str):
        if self.lines:
            self.lines[-1] = f"> {new_content}"
        else:
            self.lines.append(f"> {new_content}")
        await self._update_message()

    async def update_title(self, new_title: str):
        self.title = new_title
        await self._update_message()

    def get_message(self):
        return "\n".join([f"**{self.title}**"] + self.lines)

    async def _update_message(self):
        return None

    async def display_report(self, title: str, report):
        return None


def _run_in_private_loop(coro):
    loop = asyncio.new_event_loop()
    try:
        asyncio.set_event_loop(loop)
        return loop.run_until_complete(coro)
    finally:
        try:
            loop.run_until_complete(loop.shutdown_asyncgens())
        except Exception:
            pass
        asyncio.set_event_loop(None)
        loop.close()


async def _run_on_modal(submission_code: str, problem_type: str):
    from libkernelbot.consts import ModalGPU, SubmissionMode
    from libkernelbot.launchers import ModalLauncher
    from libkernelbot.task import build_task_config, make_task_definition

    metadata = get_effective_gpu_problem_metadata(problem_type)
    definition = make_task_definition(metadata.task_yaml)
    task = definition.task
    config = build_task_config(
        task=task,
        submission_content=submission_code,
        arch=None,
        mode=SubmissionMode("leaderboard"),
    )
    launcher = ModalLauncher(add_include_dirs=[], app_name=metadata.app_name)
    reporter = _SimpleReporter(f"{problem_type} on {metadata.gpu_type}")
    result = await launcher.run_submission(config, ModalGPU[metadata.gpu_type.upper()], reporter)
    return result, task, metadata.score_scale


def _compute_score(result, task) -> float:
    return compute_score_seconds_from_leaderboard(result, task)


def _evaluation_result_from_local_payload(payload: dict, code: str) -> EvaluationResult:
    if payload.get("status") == "success" and not bool((payload.get("environment") or {}).get("gpu_type_match")):
        payload = local_failure_payload(
            status="gpu_type_mismatch",
            message="GPU local verifier ran on a GPU that does not match the expected metadata.",
            details={"local_status": "success", "local_environment": payload.get("environment") or {}},
            environment=payload.get("environment") or {},
        )
    metrics_payload = payload.get("normalized_metrics") or {}
    metrics = create_evaluation_metrics(
        combined_score=float(metrics_payload.get("combined_score", INVALID_COMBINED_SCORE)),
        validity=float(metrics_payload.get("validity", 0.0)),
        raw_score=metrics_payload.get("raw_score"),
        correctness=float(metrics_payload.get("correctness", 0.0)),
        reward=float(metrics_payload.get("reward", 0.0)),
    )
    artifacts = {
        "verifier_backend": LOCAL_BACKEND,
        "verifier_status": str(payload.get("status") or "unknown"),
        "verifier_message": str(payload.get("message") or ""),
        "verifier_details": payload.get("details") or {},
        "verifier_environment": payload.get("environment") or {},
        **_code_diagnostics(code),
    }
    if payload.get("infrastructure_status") == "failed":
        artifacts.update(
            infrastructure_status="failed",
            error_type=str(payload.get("error_type") or "gpu_verifier_infrastructure_error"),
        )
    if metrics["correctness"] <= 0:
        artifacts["error"] = artifacts["verifier_message"]
    return EvaluationResult(metrics=metrics, artifacts=artifacts)


def evaluate_static_code_gate(code: str, problem_type: str) -> EvaluationResult | None:
    """Return the existing evaluator rejection without starting a GPU worker."""

    if "@triton.jit" not in code:
        return _error_result(
            "Code must contain @triton.jit.",
            artifacts=_code_diagnostics(code),
        )
    if problem_type == "trimul" and "identity" in code:
        return _error_result(
            "Identity kernel is not allowed.",
            artifacts=_code_diagnostics(code),
        )
    return None


def evaluate(program_path, temp_dir=None):
    del temp_dir
    problem_type = PROBLEM_CONFIG["core_parameters"]["problem_id"]

    with open(program_path, "r", encoding="utf-8") as handle:
        code = handle.read()

    static_rejection = evaluate_static_code_gate(code, problem_type)
    if static_rejection is not None:
        return static_rejection

    backend = resolve_gpu_verifier_backend()
    reject_modal_preflight_for_local(backend)
    target_id, gpu_target_source = resolve_training_gpu_target_id(
        problem_type,
        PROBLEM_CONFIG,
        backend=backend,
    )
    if backend == LOCAL_BACKEND:
        cuda_visible_devices = resolve_training_cuda_visible_devices()
        timeout_seconds = resolve_training_worker_timeout_seconds()
        payload = run_local_hpc_verifier(
            code,
            problem_type,
            cuda_visible_devices=cuda_visible_devices,
            timeout_seconds=timeout_seconds,
            target_id=target_id,
            gpu_target_source=gpu_target_source,
        )
        return _evaluation_result_from_local_payload(payload, code)

    try:
        result, task, score_scale = _run_in_private_loop(_run_on_modal(code, problem_type))
    except Exception as exc:
        return _error_result(f"Modal evaluation failed: {exc}")

    if not result.success:
        return _error_result(f"Error: Failed to run test: {result.error}.")
    if "test" not in result.runs:
        return _error_result("Unexpected result: Failed to find test results.")
    test_results = result.runs["test"]
    if not test_results.run.success:
        return _error_result(f"Failed to run tests: {test_results.run.stderr}")
    if not test_results.run.passed:
        return _error_result("Failed to pass test cases.")
    if "leaderboard" not in result.runs:
        return _error_result("No leaderboard run in result.")

    try:
        score_seconds = _compute_score(result, task)
    except Exception as exc:
        return _error_result(f"Could not compute leaderboard score: {exc}")

    score_us = float(score_seconds) * 1_000_000.0
    # TTT-discover gpu_mode training reward: score_scale / score_us (higher is
    # better; matches upstream kernel_bot/env.py). combined_score is kept as
    # -score_us so OpenEvolve's MAP-Elites selection (which maximizes
    # combined_score) still treats faster kernels as "better" — the two
    # metrics serve different consumers and must not be conflated.
    reward = score_scale / score_us if score_us > 0 else 0.0
    metrics = create_evaluation_metrics(
        combined_score=-score_us,
        validity=1.0,
        raw_score=score_us,
        correctness=1.0,
        reward=reward,
    )
    return EvaluationResult(metrics=metrics)
