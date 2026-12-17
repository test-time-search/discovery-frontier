from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Sequence

import yaml

from openevolve_adapted.examples.gpu_mode.backend_config import (
    GPU_VERIFIER_CUDA_ENV,
    GPU_TARGET_SOURCE_CLI_OVERRIDE,
    GPU_TARGET_SOURCE_CONFIG,
    GPU_TARGET_SOURCE_DEFAULT,
    GPU_TARGET_SOURCE_MODAL_AUTO,
    GPU_VERIFIER_TARGET_VARIABLE,
    LOCAL_BACKEND,
    MODAL_BACKEND,
    reject_modal_preflight_for_local,
    resolve_gpu_verifier_backend,
)
from openevolve_adapted.examples.gpu_mode.local_backend import (
    DEFAULT_LOCAL_WORKER_TIMEOUT_SECONDS,
    INVALID_COMBINED_SCORE,
    compute_score_seconds_from_leaderboard,
    preflight_local_environment,
    run_local_hpc_verifier,
)
from openevolve_adapted.examples.gpu_mode.problem_metadata import (
    GPUProblemMetadata,
    get_effective_gpu_problem_metadata,
    get_formal_gpu_target,
    get_gpu_modal_target,
    get_gpu_problem_target,
    gpu_modal_function_name,
)
from openevolve_adapted.examples.gpu_mode.modal_preflight import (
    preflight_gpu_environment as _modal_preflight_gpu_environment,
)


GPU_EVIDENCE_SCHEMA_VERSION = "gpu_mode_real_verifier_v2"
GPU_DRY_RUN_SCHEMA_VERSION = "gpu_mode_real_verifier_dry_run_v2"


def _repo_root() -> Path:
    return Path(__file__).resolve().parents[3]


def _read_yaml(path: Path) -> dict[str, Any]:
    return yaml.safe_load(path.read_text(encoding="utf-8"))


def resolve_task_config_path(config_path: Path) -> tuple[Path, dict[str, Any]]:
    payload = _read_yaml(config_path)
    variables = payload.get("variables")
    if isinstance(variables, dict):
        core_parameters = variables.get("core_parameters")
        if isinstance(core_parameters, dict) and core_parameters.get("problem_id"):
            return config_path, payload

    task = payload.get("TASK")
    task_config_value = payload.get("TASK_CONFIG_PATH")
    if task and task_config_value:
        relative = Path(str(task_config_value))
        if relative.is_absolute() or ".." in relative.parts:
            raise ValueError("TASK_CONFIG_PATH must be repository-relative without '..'.")
        task_config_path = (_repo_root() / relative).resolve()
        expected_parent = (
            _repo_root() / "openevolve_adapted" / "examples" / str(task) / "configs"
        ).resolve()
        if task_config_path.parent != expected_parent:
            raise ValueError(
                f"TASK_CONFIG_PATH does not match TASK={task!r}: {task_config_path}"
            )
        if not task_config_path.exists():
            raise ValueError(
                f"Catalog config {config_path} resolves to missing task config {task_config_path}."
            )
        return task_config_path, _read_yaml(task_config_path)

    raise ValueError(
        f"{config_path} is not a supported config shape. Expected a catalog config or a task config."
    )


def load_problem_id(config_path: Path) -> tuple[str, Path]:
    resolved_task_config, payload = resolve_task_config_path(config_path)
    return str(payload["variables"]["core_parameters"]["problem_id"]), resolved_task_config


def _target_from_task_payload(payload: dict[str, Any]) -> str | None:
    variables = payload.get("variables")
    if not isinstance(variables, dict):
        return None
    target = variables.get(GPU_VERIFIER_TARGET_VARIABLE)
    if target is None or str(target).strip() == "":
        return None
    return str(target).strip()


def _target_from_canonical_payload(payload: dict[str, Any]) -> str | None:
    target = payload.get("TT_GPU_VERIFIER_TARGET")
    if target is None or str(target).strip() == "":
        return None
    return str(target).strip()


def _config_target_id(input_config: Path, resolved_task_payload: dict[str, Any]) -> str | None:
    input_payload = _read_yaml(input_config)
    targets = []
    canonical_target = _target_from_canonical_payload(input_payload)
    if canonical_target:
        targets.append(("canonical", canonical_target))
    task_target = _target_from_task_payload(resolved_task_payload)
    if task_target:
        targets.append(("task", task_target))
    if not targets:
        return None
    first = targets[0][1]
    mismatches = [f"{label}={value!r}" for label, value in targets if value != first]
    if mismatches:
        joined = ", ".join([f"{targets[0][0]}={first!r}", *mismatches])
        raise ValueError(f"GPU verifier target config mismatch for {input_config}: {joined}")
    return first


def resolve_cli_gpu_target(
    *,
    problem_id: str,
    backend: str,
    explicit_target_id: str | None,
    input_config: Path,
    resolved_task_payload: dict[str, Any],
) -> tuple[GPUProblemMetadata, str]:
    config_target_id = _config_target_id(input_config, resolved_task_payload)
    modal_target = get_gpu_modal_target(problem_id)

    if backend == MODAL_BACKEND:
        if explicit_target_id and explicit_target_id != modal_target.target_id:
            raise ValueError(
                f"{MODAL_BACKEND} GPU verifier for {problem_id} requires "
                f"--gpu-target {modal_target.target_id}; got {explicit_target_id!r}."
            )
        if explicit_target_id is None and config_target_id and config_target_id != modal_target.target_id:
            raise ValueError(
                f"{MODAL_BACKEND} GPU verifier for {problem_id} requires target "
                f"{modal_target.target_id!r}; config declares {config_target_id!r}."
            )
        return get_effective_gpu_problem_metadata(problem_id), GPU_TARGET_SOURCE_MODAL_AUTO

    if explicit_target_id:
        return get_gpu_problem_target(problem_id, explicit_target_id), GPU_TARGET_SOURCE_CLI_OVERRIDE
    if config_target_id:
        return get_gpu_problem_target(problem_id, config_target_id), GPU_TARGET_SOURCE_CONFIG
    return get_formal_gpu_target(problem_id), GPU_TARGET_SOURCE_DEFAULT


def _python_version() -> str:
    return f"{sys.version_info.major}.{sys.version_info.minor}.{sys.version_info.micro}"


def _load_evaluator_modular():
    from openevolve_adapted.examples.gpu_mode.evaluators import evaluator_modular

    return evaluator_modular


class _LazyEvaluatorModularProxy:
    def __getattr__(self, name: str) -> Any:
        return getattr(_load_evaluator_modular(), name)

    def __setattr__(self, name: str, value: Any) -> None:
        setattr(_load_evaluator_modular(), name, value)


evaluator_modular = _LazyEvaluatorModularProxy()


def _environment_payload(
    metadata: GPUProblemMetadata,
    *,
    backend: str,
    gpu_target_source: str,
    local_environment: dict[str, Any] | None = None,
) -> dict[str, Any]:
    local_environment = local_environment or {}
    if backend == LOCAL_BACKEND:
        payload = {
            "python_version": str(local_environment.get("python_version") or _python_version()),
            "problem_id": metadata.problem_id,
            "profile": metadata.profile,
            "app_name": None,
            "function_name": None,
            "gpu_type": metadata.gpu_type,
            "expected_gpu_type": metadata.gpu_type,
            "score_scale": metadata.score_scale,
            "task_yaml": str(metadata.task_yaml),
            "verifier_backend": LOCAL_BACKEND,
            "gpu_target_id": metadata.target_id,
            "formal_closure_target": metadata.formal_closure,
            "gpu_target_source": gpu_target_source,
        }
        payload.update(local_environment)
        return payload
    return {
        "python_version": _python_version(),
        "problem_id": metadata.problem_id,
        "profile": metadata.profile,
        "app_name": metadata.app_name,
        "function_name": gpu_modal_function_name(metadata),
        "gpu_type": metadata.gpu_type,
        "expected_gpu_type": metadata.gpu_type,
        "score_scale": metadata.score_scale,
        "task_yaml": str(metadata.task_yaml),
        "verifier_backend": MODAL_BACKEND,
        "gpu_target_id": metadata.target_id,
        "formal_closure_target": metadata.formal_closure,
        "gpu_target_source": gpu_target_source,
    }


def _sha256_file(path: Path, warnings: list[str], label: str) -> str | None:
    try:
        digest = hashlib.sha256()
        with path.open("rb") as handle:
            for chunk in iter(lambda: handle.read(1024 * 1024), b""):
                digest.update(chunk)
        return digest.hexdigest()
    except Exception as exc:
        warnings.append(f"{label}_sha256_unavailable: {exc}")
        return None


def _repo_git_hash(warnings: list[str]) -> str:
    try:
        result = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=_repo_root(),
            text=True,
            capture_output=True,
            check=False,
            timeout=5,
        )
        if result.returncode == 0 and result.stdout.strip():
            return result.stdout.strip()
        warnings.append(f"git_hash_unavailable: {result.stderr.strip() or result.returncode}")
    except Exception as exc:
        warnings.append(f"git_hash_unavailable: {exc}")
    return "unknown"


def _provenance_payload(
    *,
    program_path: Path | None,
    config_path: Path | None,
    metadata: GPUProblemMetadata,
) -> dict[str, Any]:
    warnings: list[str] = []
    payload = {
        "repo_git_hash": _repo_git_hash(warnings),
        "runner_path": str(Path(__file__).resolve()),
        "program_sha256": _sha256_file(program_path, warnings, "program") if program_path is not None else None,
        "task_yaml_sha256": _sha256_file(metadata.task_yaml, warnings, "task_yaml"),
        "config_path": str(config_path) if config_path is not None else None,
        "generated_at": datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
        "warnings": warnings,
    }
    return payload


def _normalized_metrics(
    *,
    correctness: float,
    raw_score: float | None,
    reward: float,
    combined_score: float,
    validity: float,
) -> dict[str, Any]:
    return {
        "validity": validity,
        "correctness": correctness,
        "reward": reward,
        "raw_score": raw_score,
        "combined_score": combined_score,
    }


def _case_type_matches_metrics(payload: dict[str, Any]) -> bool:
    try:
        correctness = float(payload["normalized_metrics"]["correctness"])
    except Exception:
        return False
    case_type = payload.get("case_type")
    if case_type == "success":
        return correctness > 0.0
    if case_type == "invalid":
        return correctness <= 0.0
    return False


def _envelope(
    *,
    metadata: GPUProblemMetadata,
    backend: str,
    case_type: str,
    fixture_key: str | None,
    command_argv: Sequence[str] | None,
    program_path: Path,
    config_path: Path | None,
    raw_verifier_output: dict[str, Any],
    normalized_metrics: dict[str, Any],
    local_environment: dict[str, Any] | None = None,
    gpu_target_source: str = GPU_TARGET_SOURCE_DEFAULT,
) -> dict[str, Any]:
    return {
        "schema_version": GPU_EVIDENCE_SCHEMA_VERSION,
        "profile": metadata.profile,
        "case_type": case_type,
        "fixture_key": fixture_key,
        "command": [str(item) for item in (command_argv or [])],
        "environment": _environment_payload(
            metadata,
            backend=backend,
            gpu_target_source=gpu_target_source,
            local_environment=local_environment,
        ),
        "raw_verifier_output": raw_verifier_output,
        "normalized_metrics": normalized_metrics,
        "provenance": _provenance_payload(
            program_path=program_path,
            config_path=config_path,
            metadata=metadata,
        ),
    }


def _error_payload(
    *,
    metadata: GPUProblemMetadata,
    backend: str,
    case_type: str,
    fixture_key: str | None,
    command_argv: Sequence[str] | None,
    program_path: Path,
    config_path: Path | None,
    status: str,
    message: str,
    details: dict[str, Any] | None = None,
    local_environment: dict[str, Any] | None = None,
    gpu_target_source: str = GPU_TARGET_SOURCE_DEFAULT,
) -> dict[str, Any]:
    return _envelope(
        metadata=metadata,
        backend=backend,
        gpu_target_source=gpu_target_source,
        local_environment=local_environment,
        case_type=case_type,
        fixture_key=fixture_key,
        command_argv=command_argv,
        program_path=program_path,
        config_path=config_path,
        raw_verifier_output={
            "status": status,
            "message": message,
            "details": details or {},
        },
        normalized_metrics=_normalized_metrics(
            correctness=0.0,
            raw_score=None,
            reward=0.0,
            combined_score=INVALID_COMBINED_SCORE,
            validity=0.0,
        ),
    )


def preflight_gpu_environment(problem_id: str) -> dict[str, Any]:
    return _modal_preflight_gpu_environment(problem_id, strict_python=True)


def _standalone_cuda_visible_devices() -> str | None:
    configured = os.environ.get(GPU_VERIFIER_CUDA_ENV)
    if configured is None or configured.strip() == "":
        return None
    return configured


def _local_preflight_ok(payload: dict[str, Any]) -> bool:
    environment = payload.get("environment") or {}
    return payload.get("status") == "preflight_ok" and bool(environment.get("gpu_type_match"))


def _local_success_ok(payload: dict[str, Any]) -> bool:
    environment = payload.get("environment") or {}
    return payload.get("status") == "success" and bool(environment.get("gpu_type_match"))


def _static_code_gate(code: str, problem_id: str) -> str | None:
    if "@triton.jit" not in code:
        return "Code must contain @triton.jit."
    if problem_id == "trimul" and "identity" in code:
        return "Identity kernel is not allowed for trimul."
    return None


def run_gpu_verifier(
    program_path: Path,
    problem_id: str,
    *,
    case_type: str,
    backend: str = LOCAL_BACKEND,
    gpu_target_id: str | None = None,
    gpu_target_source: str = GPU_TARGET_SOURCE_DEFAULT,
    fixture_key: str | None = None,
    command_argv: Sequence[str] | None = None,
    config_path: Path | None = None,
    worker_timeout_seconds: int = DEFAULT_LOCAL_WORKER_TIMEOUT_SECONDS,
) -> dict[str, Any]:
    backend = resolve_gpu_verifier_backend(backend)
    reject_modal_preflight_for_local(backend)
    if backend == MODAL_BACKEND and gpu_target_id and gpu_target_id != get_gpu_modal_target(problem_id).target_id:
        raise ValueError(
            f"{MODAL_BACKEND} GPU verifier for {problem_id} requires target "
            f"{get_gpu_modal_target(problem_id).target_id!r}; got {gpu_target_id!r}."
        )
    metadata = (
        get_effective_gpu_problem_metadata(problem_id)
        if backend == MODAL_BACKEND
        else get_gpu_problem_target(problem_id, gpu_target_id)
    )
    if backend == MODAL_BACKEND:
        gpu_target_source = GPU_TARGET_SOURCE_MODAL_AUTO
    code = program_path.read_text(encoding="utf-8")
    static_error = _static_code_gate(code, problem_id)
    if static_error:
        return _error_payload(
            metadata=metadata,
            backend=backend,
            gpu_target_source=gpu_target_source,
            case_type=case_type,
            fixture_key=fixture_key,
            command_argv=command_argv,
            program_path=program_path,
            config_path=config_path,
            status="static_gate_failed",
            message=static_error,
            details={"preflight_skipped_reason": "static_gate_failed"},
        )

    if backend == LOCAL_BACKEND:
        local_payload = run_local_hpc_verifier(
            code,
            problem_id,
            cuda_visible_devices=_standalone_cuda_visible_devices(),
            timeout_seconds=worker_timeout_seconds,
            target_id=metadata.target_id,
            gpu_target_source=gpu_target_source,
        )
        local_environment = local_payload.get("environment") or {}
        if local_payload.get("status") == "success" and not _local_success_ok(local_payload):
            return _error_payload(
                metadata=metadata,
                backend=LOCAL_BACKEND,
                gpu_target_source=gpu_target_source,
                case_type=case_type,
                fixture_key=fixture_key,
                command_argv=command_argv,
                program_path=program_path,
                config_path=config_path,
                status="gpu_type_mismatch",
                message="GPU local verifier ran on a GPU that does not match the expected metadata.",
                details={
                    "local_status": local_payload.get("status"),
                    "local_details": local_payload.get("details") or {},
                    "local_environment": local_environment,
                },
                local_environment=local_environment,
            )
        metrics = local_payload.get("normalized_metrics") or _normalized_metrics(
            correctness=0.0,
            raw_score=None,
            reward=0.0,
            combined_score=INVALID_COMBINED_SCORE,
            validity=0.0,
        )
        return _envelope(
            metadata=metadata,
            backend=LOCAL_BACKEND,
            gpu_target_source=gpu_target_source,
            case_type=case_type,
            fixture_key=fixture_key,
            command_argv=command_argv,
            program_path=program_path,
            config_path=config_path,
            raw_verifier_output={
                "status": str(local_payload.get("status") or "worker_exception"),
                "message": str(local_payload.get("message") or "GPU local verifier failed."),
                "details": local_payload.get("details") or {},
            },
            normalized_metrics=metrics,
            local_environment=local_environment,
        )

    evaluator_modular = _load_evaluator_modular()
    preflight = preflight_gpu_environment(problem_id)
    if not preflight["ok"]:
        return _error_payload(
            metadata=metadata,
            backend=MODAL_BACKEND,
            gpu_target_source=gpu_target_source,
            case_type=case_type,
            fixture_key=fixture_key,
            command_argv=command_argv,
            program_path=program_path,
            config_path=config_path,
            status="preflight_failed",
            message=str(preflight["error"]),
            details={"preflight": preflight},
        )

    modal_coro = evaluator_modular._run_on_modal(code, problem_id)
    try:
        result, task, _score_scale = evaluator_modular._run_in_private_loop(modal_coro)
    except Exception as exc:
        return _error_payload(
            metadata=metadata,
            backend=MODAL_BACKEND,
            gpu_target_source=gpu_target_source,
            case_type=case_type,
            fixture_key=fixture_key,
            command_argv=command_argv,
            program_path=program_path,
            config_path=config_path,
            status="modal_exception",
            message=f"Modal evaluation failed: {exc}",
            details={"exception_type": type(exc).__name__},
        )
    finally:
        close = getattr(modal_coro, "close", None)
        if callable(close):
            try:
                close()
            except RuntimeError:
                pass
    if not result.success:
        return _error_payload(
            metadata=metadata,
            backend=MODAL_BACKEND,
            gpu_target_source=gpu_target_source,
            case_type=case_type,
            fixture_key=fixture_key,
            command_argv=command_argv,
            program_path=program_path,
            config_path=config_path,
            status="modal_failed",
            message=str(result.error or "Modal evaluation failed"),
            details={"result_success": bool(result.success)},
        )
    if "test" not in result.runs:
        return _error_payload(
            metadata=metadata,
            backend=MODAL_BACKEND,
            gpu_target_source=gpu_target_source,
            case_type=case_type,
            fixture_key=fixture_key,
            command_argv=command_argv,
            program_path=program_path,
            config_path=config_path,
            status="missing_test_results",
            message="Modal evaluation did not return test results.",
            details={"run_keys": sorted(str(key) for key in result.runs)},
        )
    test_run = result.runs["test"].run
    if not getattr(test_run, "success", True):
        return _error_payload(
            metadata=metadata,
            backend=MODAL_BACKEND,
            gpu_target_source=gpu_target_source,
            case_type=case_type,
            fixture_key=fixture_key,
            command_argv=command_argv,
            program_path=program_path,
            config_path=config_path,
            status="test_execution_failed",
            message=f"Test execution failed: {getattr(test_run, 'stderr', '')}",
            details={"stderr": str(getattr(test_run, "stderr", ""))},
        )
    if not getattr(test_run, "passed", False):
        return _error_payload(
            metadata=metadata,
            backend=MODAL_BACKEND,
            gpu_target_source=gpu_target_source,
            case_type=case_type,
            fixture_key=fixture_key,
            command_argv=command_argv,
            program_path=program_path,
            config_path=config_path,
            status="correctness_failed",
            message="Submission failed correctness tests.",
            details={"test_passed": False},
        )
    if "leaderboard" not in result.runs:
        return _error_payload(
            metadata=metadata,
            backend=MODAL_BACKEND,
            gpu_target_source=gpu_target_source,
            case_type=case_type,
            fixture_key=fixture_key,
            command_argv=command_argv,
            program_path=program_path,
            config_path=config_path,
            status="missing_leaderboard",
            message="Modal evaluation did not return leaderboard results.",
            details={"run_keys": sorted(str(key) for key in result.runs)},
        )

    try:
        score_seconds = compute_score_seconds_from_leaderboard(result, task)
    except Exception as exc:
        return _error_payload(
            metadata=metadata,
            backend=MODAL_BACKEND,
            gpu_target_source=gpu_target_source,
            case_type=case_type,
            fixture_key=fixture_key,
            command_argv=command_argv,
            program_path=program_path,
            config_path=config_path,
            status="score_compute_failed",
            message=f"Could not compute leaderboard score: {exc}",
            details={"exception_type": type(exc).__name__},
        )

    raw_score = float(score_seconds) * 1_000_000.0
    reward = _score_scale / raw_score if raw_score > 0 else 0.0
    return _envelope(
        metadata=metadata,
        backend=MODAL_BACKEND,
        gpu_target_source=gpu_target_source,
        case_type=case_type,
        fixture_key=fixture_key,
        command_argv=command_argv,
        program_path=program_path,
        config_path=config_path,
        raw_verifier_output={
            "status": "success",
            "message": "GPU Modal verifier completed successfully.",
            "details": {
                "score_seconds": float(score_seconds),
                "test_passed": bool(test_run.passed),
                "leaderboard_count": int(1 if "leaderboard" in result.runs else 0),
                "gpu_type": metadata.gpu_type,
                "profile": metadata.profile,
                "score_scale": _score_scale,
            },
        },
        normalized_metrics=_normalized_metrics(
            correctness=1.0,
            raw_score=raw_score,
            reward=reward,
            combined_score=-raw_score,
            validity=1.0,
        ),
    )


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run gpu_mode real verifier.")
    parser.add_argument("--config", required=True)
    parser.add_argument("--program-path", type=Path, help="Python source file to evaluate. Optional for --dry-run.")
    parser.add_argument("--output")
    parser.add_argument("--backend", choices=(LOCAL_BACKEND, MODAL_BACKEND))
    parser.add_argument("--gpu-target", help="GPU verifier target id, such as h200_local or h100_compat.")
    parser.add_argument(
        "--worker-timeout-seconds",
        type=int,
        default=DEFAULT_LOCAL_WORKER_TIMEOUT_SECONDS,
        help="Local HPC worker timeout. Used only with --backend local_hpc.",
    )
    parser.add_argument("--case-type", choices=("success", "invalid"))
    parser.add_argument("--fixture-key")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(argv)
    if not args.dry_run and not args.case_type:
        parser.error("--case-type is required unless --dry-run is set")
    if not args.dry_run and args.program_path is None:
        parser.error("--program-path is required unless --dry-run is set")
    if args.program_path is not None and not args.program_path.is_file():
        parser.error(f"--program-path must point to a file: {args.program_path}")
    return args


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    command_argv = list(sys.argv if argv is None else ["run_real_verifier.py", *argv])
    input_config = Path(args.config)
    resolved_task_config, task_payload = resolve_task_config_path(input_config)
    problem_id = str(task_payload["variables"]["core_parameters"]["problem_id"])
    backend = resolve_gpu_verifier_backend(args.backend)
    reject_modal_preflight_for_local(backend)
    metadata, gpu_target_source = resolve_cli_gpu_target(
        problem_id=problem_id,
        backend=backend,
        explicit_target_id=args.gpu_target,
        input_config=input_config,
        resolved_task_payload=task_payload,
    )
    if args.dry_run:
        if backend == LOCAL_BACKEND:
            preflight = preflight_local_environment(
                problem_id,
                cuda_visible_devices=_standalone_cuda_visible_devices(),
                timeout_seconds=args.worker_timeout_seconds,
                target_id=metadata.target_id,
                gpu_target_source=gpu_target_source,
            )
        else:
            preflight = preflight_gpu_environment(problem_id)
        local_environment = preflight.get("environment") if backend == LOCAL_BACKEND else None
        payload = {
            "schema_version": GPU_DRY_RUN_SCHEMA_VERSION,
            "verifier_backend": backend,
            "resolved_task_config": str(resolved_task_config),
            "problem_id": problem_id,
            "profile": metadata.profile,
            "program_path": str(args.program_path) if args.program_path is not None else None,
            "environment": _environment_payload(
                metadata,
                backend=backend,
                gpu_target_source=gpu_target_source,
                local_environment=local_environment,
            ),
            "preflight": preflight,
            "provenance": _provenance_payload(
                program_path=args.program_path,
                config_path=resolved_task_config,
                metadata=metadata,
            ),
        }
    else:
        payload = run_gpu_verifier(
            args.program_path,
            problem_id,
            case_type=args.case_type,
            backend=backend,
            gpu_target_id=metadata.target_id,
            gpu_target_source=gpu_target_source,
            fixture_key=args.fixture_key,
            command_argv=command_argv,
            config_path=resolved_task_config,
            worker_timeout_seconds=args.worker_timeout_seconds,
        )
    rendered = json.dumps(payload, indent=2, ensure_ascii=False)
    if args.output:
        Path(args.output).write_text(rendered + "\n", encoding="utf-8")
    print(rendered)
    if args.dry_run:
        preflight = payload.get("preflight", {})
        if backend == LOCAL_BACKEND:
            return 0 if _local_preflight_ok(preflight) else 1
        return 0 if bool(preflight.get("ok")) else 1
    return 0 if _case_type_matches_metrics(payload) else 1


if __name__ == "__main__":
    raise SystemExit(main())
