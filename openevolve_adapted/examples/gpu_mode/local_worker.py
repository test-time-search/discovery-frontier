"""Local HPC worker for gpu_mode verification.

The real local_hpc execution target is Linux HPC. The python3 shim is meant to
intercept vendored run_eval.py's literal ``python3`` subprocess calls on POSIX;
Windows only gets a .bat shim for static/test visibility.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import tempfile
import traceback
from pathlib import Path
from typing import Any

from openevolve_adapted.examples.gpu_mode.local_backend import (
    LOCAL_BACKEND_NAME,
    evaluate_full_result,
    gpu_type_matches,
    local_failure_payload,
)


def _python_version() -> str:
    return f"{sys.version_info.major}.{sys.version_info.minor}.{sys.version_info.micro}"


def _ensure_gpu_lib_path() -> None:
    lib_root = Path(__file__).resolve().parent / "lib"
    lib_root_str = str(lib_root)
    if lib_root_str not in sys.path:
        sys.path.insert(0, lib_root_str)


def _import_version(module_name: str) -> str | None:
    module = __import__(module_name)
    return str(getattr(module, "__version__", "unknown"))


def _collect_environment(payload: dict[str, Any]) -> dict[str, Any]:
    expected_gpu_type = str(payload["expected_gpu_type"])
    environment: dict[str, Any] = {
        "verifier_backend": LOCAL_BACKEND_NAME,
        "python_executable": sys.executable,
        "python_version": _python_version(),
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
        "triton_cache_dir": os.environ.get("TRITON_CACHE_DIR"),
        "torch_extensions_dir": os.environ.get("TORCH_EXTENSIONS_DIR"),
        "cuda_cache_path": os.environ.get("CUDA_CACHE_PATH"),
        "expected_gpu_type": expected_gpu_type,
        "gpu_type": expected_gpu_type,
        "gpu_target_id": str(payload.get("gpu_target_id") or ""),
        "formal_closure_target": bool(payload.get("formal_closure_target")),
        "gpu_target_source": str(payload.get("gpu_target_source") or ""),
        "task_yaml": str(payload["task_yaml"]),
    }
    try:
        import torch

        environment["torch_version"] = str(getattr(torch, "__version__", "unknown"))
        environment["torch_cuda_version"] = str(getattr(getattr(torch, "version", None), "cuda", None))
        cuda_available = bool(torch.cuda.is_available())
        environment["cuda_available"] = cuda_available
        device_count = int(torch.cuda.device_count()) if cuda_available else 0
        visible_devices = []
        for index in range(device_count):
            visible_devices.append(str(torch.cuda.get_device_name(index)))
        environment["visible_devices"] = visible_devices
        primary = visible_devices[0] if visible_devices else ""
        environment["primary_gpu_name"] = primary
        environment["actual_gpu_type"] = primary
        environment["gpu_type_match"] = gpu_type_matches(primary, expected_gpu_type)
    except Exception as exc:
        environment["cuda_available"] = False
        environment["visible_devices"] = []
        environment["primary_gpu_name"] = ""
        environment["actual_gpu_type"] = ""
        environment["gpu_type_match"] = False
        environment["torch_error"] = str(exc)
    try:
        environment["triton_version"] = _import_version("triton")
    except Exception as exc:
        environment["triton_error"] = str(exc)
    return environment


def run_preflight(payload: dict[str, Any]) -> dict[str, Any]:
    task_yaml = Path(payload["task_yaml"])
    environment = _collect_environment(payload)
    missing = []
    if not task_yaml.exists():
        missing.append(f"task yaml missing: {task_yaml}")
    if environment.get("torch_error"):
        missing.append(f"torch import/check failed: {environment['torch_error']}")
    if environment.get("triton_error"):
        missing.append(f"triton import failed: {environment['triton_error']}")
    if not environment.get("cuda_available"):
        missing.append("CUDA is not available")
    if missing:
        return local_failure_payload(
            status="preflight_failed",
            message="GPU local preflight failed.",
            details={"errors": missing},
            environment=environment,
        )
    return {
        "status": "preflight_ok",
        "message": "GPU local preflight completed successfully.",
        "details": {},
        "environment": environment,
        "normalized_metrics": {},
    }


def _create_python3_shim(bin_dir: Path) -> Path:
    bin_dir.mkdir(parents=True, exist_ok=True)
    if os.name == "nt":
        shim = bin_dir / "python3.bat"
        shim.write_text(f'@echo off\r\n"{sys.executable}" %*\r\n', encoding="utf-8")
    else:
        shim = bin_dir / "python3"
        try:
            shim.symlink_to(sys.executable)
        except OSError:
            shim.write_text(f'#!/usr/bin/env sh\nexec "{sys.executable}" "$@"\n', encoding="utf-8")
            shim.chmod(0o755)
    return shim


def _set_worker_environment(work_dir: Path, cache_root: str | None) -> None:
    shim_bin = work_dir / "bin"
    _create_python3_shim(shim_bin)
    os.environ["PATH"] = str(shim_bin) + os.pathsep + os.environ.get("PATH", "")
    if cache_root:
        cache_base = Path(cache_root)
        cache_base.mkdir(parents=True, exist_ok=True)
    else:
        cache_base = work_dir / "cache"
    cache_paths = {
        "TRITON_CACHE_DIR": cache_base / "triton",
        "TORCH_EXTENSIONS_DIR": cache_base / "torch_extensions",
        "CUDA_CACHE_PATH": cache_base / "cuda",
    }
    for key, path in cache_paths.items():
        path.mkdir(parents=True, exist_ok=True)
        os.environ[key] = str(path)


def run_worker(payload: dict[str, Any], *, run_config_fn=None) -> dict[str, Any]:
    previous_cwd = Path.cwd()
    env_keys = ["PATH", "TRITON_CACHE_DIR", "TORCH_EXTENSIONS_DIR", "CUDA_CACHE_PATH"]
    previous_env = {key: os.environ.get(key) for key in env_keys}
    environment: dict[str, Any] = {}
    with tempfile.TemporaryDirectory(prefix="gpu_local_worker_") as temp_dir:
        work_dir = Path(temp_dir)
        try:
            _set_worker_environment(work_dir, payload.get("cache_root"))
            os.chdir(work_dir)
            environment = _collect_environment(payload)
            _ensure_gpu_lib_path()
            from libkernelbot.consts import SubmissionMode
            from libkernelbot.task import build_task_config, make_task_definition
            from libkernelbot.run_eval import run_config as vendored_run_config

            run_config = run_config_fn or vendored_run_config
            definition = make_task_definition(payload["task_yaml"])
            task = definition.task
            config = build_task_config(
                task=task,
                submission_content=str(payload["code"]),
                arch=None,
                mode=SubmissionMode("leaderboard"),
            )
            result = run_config(config)
            return evaluate_full_result(
                result=result,
                task=task,
                score_scale=float(payload["score_scale"]),
                environment=environment,
            )
        except Exception as exc:
            return local_failure_payload(
                status="worker_exception",
                message=f"GPU local worker failed: {exc}",
                details={"exception_type": type(exc).__name__, "traceback": traceback.format_exc()},
                environment=environment,
            )
        finally:
            os.chdir(previous_cwd)
            for key, value in previous_env.items():
                if value is None:
                    os.environ.pop(key, None)
                else:
                    os.environ[key] = value


def parse_args(argv=None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="gpu_mode local HPC verifier worker")
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--preflight", action="store_true")
    mode.add_argument("--run", action="store_true")
    parser.add_argument("--input", required=True)
    parser.add_argument("--output", required=True)
    return parser.parse_args(argv)


def main(argv=None) -> int:
    args = parse_args(argv)
    payload = json.loads(Path(args.input).read_text(encoding="utf-8"))
    if args.preflight:
        result = run_preflight(payload)
    else:
        result = run_worker(payload)
    Path(args.output).write_text(json.dumps(result, ensure_ascii=False), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
