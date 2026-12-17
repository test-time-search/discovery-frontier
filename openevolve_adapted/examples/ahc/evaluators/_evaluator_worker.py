from __future__ import annotations

import argparse
import hashlib
import json
import traceback
from pathlib import Path
from typing import Any


_AHC_REWARD_DIVISORS = {
    "ahc039": 1500.0,
    "ahc058": 1500.0 * 2000.0,
}


def _ahc_reward(problem_id: str, raw_score: float) -> float:
    return float(raw_score) / _AHC_REWARD_DIVISORS.get(problem_id, 1500.0)


def _count_accepted(case_results) -> int:
    accepted = 0
    for case_result in case_results:
        judge_result = getattr(case_result, "judge_result", None)
        judge_value = getattr(judge_result, "value", judge_result)
        if judge_value == "ACCEPTED":
            accepted += 1
    return accepted


def _metrics(
    *,
    combined_score: float,
    validity: float,
    raw_score: float | None = None,
    correctness: float = 0.0,
    accepted_fraction: float = 0.0,
    reward: float = 0.0,
    ahc_ale_bench_executed: bool = False,
) -> dict[str, Any]:
    metrics = {
        "combined_score": float(combined_score),
        "validity": float(validity),
        "eval_time": 0.0,
        "program_runtime": 0.0,
        "program_timeout": 0.0,
        "program_exit_code": 0.0,
        "raw_score": float(raw_score) if raw_score is not None else None,
        "correctness": float(correctness),
        "accepted_fraction": float(accepted_fraction),
        "reward": float(reward),
    }
    if ahc_ale_bench_executed:
        metrics["ahc_ale_bench_executed"] = True
    return metrics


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


def _error_payload(
    message: str,
    raw_score: float | None = None,
    artifacts: dict[str, str] | None = None,
) -> dict[str, Any]:
    result_artifacts = {"error": str(message)}
    if artifacts:
        result_artifacts.update({str(key): str(value) for key, value in artifacts.items()})
    return {
        "ok": False,
        "error": str(message),
        "metrics": _metrics(
            combined_score=-1_000_000.0,
            validity=0.0,
            raw_score=raw_score,
            correctness=0.0,
        ),
        "artifacts": result_artifacts,
    }


def _success_payload(problem_id: str, result: dict[str, Any]) -> dict[str, Any]:
    case_results = result["case_results"]
    for case in case_results:
        verdict = getattr(case, "judge_result", None)
        if getattr(verdict, "value", verdict) == "INTERNAL_ERROR" and getattr(case, "message", "") != "Internal Error: Case not executed (early stop).":
            raise RuntimeError(f"AHC case infrastructure error: {getattr(case, 'message', '')}")
    num_public_cases = len(case_results)
    accepted = _count_accepted(case_results)
    raw_score = (
        sum(float(getattr(case_result, "absolute_score", 0.0)) for case_result in case_results) / num_public_cases
        if num_public_cases
        else 0.0
    )
    reward = _ahc_reward(problem_id, raw_score)
    return {
        "ok": True,
        "error": None,
        "metrics": _metrics(
            combined_score=raw_score,
            validity=1.0,
            raw_score=raw_score,
            correctness=1.0 if accepted == num_public_cases else 0.0,
            accepted_fraction=(accepted / num_public_cases) if num_public_cases else 0.0,
            reward=reward,
            ahc_ale_bench_executed=True,
        ),
        "artifacts": {
            "problem_id": problem_id,
            "num_public_cases": str(num_public_cases),
            "accepted": str(accepted),
            "raw_score": str(raw_score),
        },
    }


def _write_payload(output_json: Path, payload: dict[str, Any]) -> None:
    output_json.parent.mkdir(parents=True, exist_ok=True)
    output_json.write_text(json.dumps(payload, ensure_ascii=True), encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser(description="Run AHC evaluation in an isolated Python environment.")
    parser.add_argument("--program-path", required=True)
    parser.add_argument("--problem-id", required=True)
    parser.add_argument("--temp-dir", required=True)
    parser.add_argument("--num-cpus-per-task", type=int, default=2)
    parser.add_argument("--output-json", required=True)
    args = parser.parse_args()

    output_json = Path(args.output_json)
    try:
        from openevolve_adapted.examples.ahc.lib.eval_task import run_ale_bench_task

        code = Path(args.program_path).read_text(encoding="utf-8")
        result = run_ale_bench_task(
            code,
            problem_id=args.problem_id,
            lite_version=False,
            log_dir=args.temp_dir,
            num_cpus_per_task=args.num_cpus_per_task,
        )
        if "case_results" not in result:
            _write_payload(
                output_json,
                _error_payload(
                    result.get("msg", "ALE-Bench evaluation failed"),
                    artifacts=_program_diagnostics(args.program_path),
                ),
            )
            return 0
        _write_payload(output_json, _success_payload(args.problem_id, result))
        return 0
    except BaseException as exc:
        # PyO3 Rust panics (including Polars native thread-pool failures) are
        # PanicException rather than Exception. Preserve interrupts/exits.
        if not isinstance(exc, Exception) and type(exc).__name__ != "PanicException":
            raise
        artifacts = _program_diagnostics(args.program_path)
        artifacts.update({
            "infrastructure_status": "failed",
            "error_type": "ahc_worker_exception",
            "exception_class": type(exc).__name__,
        })
        payload = _error_payload(
            f"{exc}\n{traceback.format_exc()}",
            artifacts=artifacts,
        )
        _write_payload(output_json, payload)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
