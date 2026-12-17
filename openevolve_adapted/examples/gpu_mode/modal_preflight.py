from __future__ import annotations

import importlib
import inspect
import os
import sys
from collections.abc import Mapping
from typing import Any

from openevolve_adapted.examples.gpu_mode.problem_metadata import (
    get_effective_gpu_problem_metadata,
    gpu_modal_function_name,
)


TRUE_VALUES = {"1", "true", "yes", "on"}
FALSE_VALUES = {"", "0", "false", "no", "off"}


def parse_gpu_modal_preflight_flag(value: object | None) -> bool:
    if isinstance(value, bool):
        return value
    if value is None:
        return False
    text = str(value).strip().lower()
    if text in TRUE_VALUES:
        return True
    if text in FALSE_VALUES:
        return False
    raise ValueError(
        "TT_GPU_MODAL_PREFLIGHT must be one of 1/0, true/false, yes/no, on/off"
    )


def _python_version() -> str:
    return f"{sys.version_info.major}.{sys.version_info.minor}.{sys.version_info.micro}"


def _failure(
    *,
    problem_id: str,
    profile: str | None,
    app_name: str,
    function_name: str | None,
    gpu_type: str | None,
    score_scale: float | None,
    task_yaml: str | None,
    error_kind: str,
    error: str,
    lookup_status: str = "not_attempted",
) -> dict[str, Any]:
    return {
        "ok": False,
        "error": error,
        "error_kind": error_kind,
        "python_version": _python_version(),
        "problem_id": problem_id,
        "profile": profile,
        "app_name": app_name,
        "function_name": function_name,
        "gpu_type": gpu_type,
        "score_scale": score_scale,
        "task_yaml": task_yaml,
        "lookup_status": lookup_status,
    }


def _success(
    *,
    problem_id: str,
    profile: str,
    app_name: str,
    function_name: str,
    gpu_type: str,
    score_scale: float,
    task_yaml: str,
    lookup_status: str = "verified",
) -> dict[str, Any]:
    return {
        "ok": True,
        "error": None,
        "error_kind": None,
        "python_version": _python_version(),
        "problem_id": problem_id,
        "profile": profile,
        "app_name": app_name,
        "function_name": function_name,
        "gpu_type": gpu_type,
        "score_scale": score_scale,
        "task_yaml": task_yaml,
        "lookup_status": lookup_status,
    }


def _import_modal_module() -> Any:
    return importlib.import_module("modal")


def _verify_modal_function(modal_module: Any, app_name: str, function_name: str) -> tuple[bool, str, str | None]:
    function_cls = getattr(modal_module, "Function", None)
    from_name = getattr(function_cls, "from_name", None)
    if not callable(from_name):
        return False, "not_verified", "Modal SDK does not expose Function.from_name"
    try:
        function_ref = from_name(app_name, function_name)
    except Exception as exc:
        return False, "missing", f"Modal function lookup failed: {exc}"

    verifier = getattr(function_ref, "hydrate", None) or getattr(function_ref, "resolve", None)
    if not callable(verifier):
        return False, "not_verified", "Modal SDK returned a function reference without hydrate/resolve"
    try:
        result = verifier()
    except Exception as exc:
        return False, "missing", f"Modal function verification failed: {exc}"
    if inspect.isawaitable(result):
        close = getattr(result, "close", None)
        if callable(close):
            close()
        return False, "not_verified", "Modal function verification is async in this SDK"
    return True, "verified", None


def preflight_gpu_environment(
    problem_id: str,
    *,
    strict_python: bool,
    require_lookup: bool = True,
    environ: Mapping[str, str] | None = None,
    modal_module: Any | None = None,
) -> dict[str, Any]:
    env = environ
    try:
        metadata = get_effective_gpu_problem_metadata(problem_id, environ=dict(env) if env is not None else None)
        function_name = gpu_modal_function_name(metadata)
    except KeyError:
        return _failure(
            problem_id=problem_id,
            profile=None,
            app_name="",
            function_name=None,
            gpu_type=None,
            score_scale=None,
            task_yaml=None,
            error_kind="metadata",
            error=f"Unknown GPU problem_id={problem_id}",
        )

    if strict_python and sys.version_info[:3] != (3, 13, 11):
        return _failure(
            problem_id=problem_id,
            profile=metadata.profile,
            app_name=metadata.app_name,
            function_name=function_name,
            gpu_type=metadata.gpu_type,
            score_scale=metadata.score_scale,
            task_yaml=str(metadata.task_yaml),
            error_kind="python_version",
            error=f"Python 3.13.11 required, got {_python_version()}",
        )

    env_map = env if env is not None else os.environ
    if not (env_map.get("MODAL_TOKEN_ID") and env_map.get("MODAL_TOKEN_SECRET")):
        return _failure(
            problem_id=problem_id,
            profile=metadata.profile,
            app_name=metadata.app_name,
            function_name=function_name,
            gpu_type=metadata.gpu_type,
            score_scale=metadata.score_scale,
            task_yaml=str(metadata.task_yaml),
            error_kind="credentials",
            error="Missing Modal credentials (MODAL_TOKEN_ID / MODAL_TOKEN_SECRET).",
        )

    if require_lookup:
        try:
            modal_ref = modal_module if modal_module is not None else _import_modal_module()
        except Exception as exc:
            return _failure(
                problem_id=problem_id,
                profile=metadata.profile,
                app_name=metadata.app_name,
                function_name=function_name,
                gpu_type=metadata.gpu_type,
                score_scale=metadata.score_scale,
                task_yaml=str(metadata.task_yaml),
                error_kind="sdk_missing",
                error=f"Could not import Modal SDK: {exc}",
            )

        ok, lookup_status, lookup_error = _verify_modal_function(modal_ref, metadata.app_name, function_name)
        if not ok:
            return _failure(
                problem_id=problem_id,
                profile=metadata.profile,
                app_name=metadata.app_name,
                function_name=function_name,
                gpu_type=metadata.gpu_type,
                score_scale=metadata.score_scale,
                task_yaml=str(metadata.task_yaml),
                error_kind="lookup_missing" if lookup_status == "missing" else "lookup_not_verified",
                error=str(lookup_error),
                lookup_status=lookup_status,
            )

    return _success(
        problem_id=problem_id,
        profile=metadata.profile,
        app_name=metadata.app_name,
        function_name=function_name,
        gpu_type=metadata.gpu_type,
        score_scale=metadata.score_scale,
        task_yaml=str(metadata.task_yaml),
        lookup_status="verified" if require_lookup else "skipped",
    )
