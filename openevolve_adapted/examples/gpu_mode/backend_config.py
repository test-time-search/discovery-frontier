from __future__ import annotations

import os
from collections.abc import Mapping

from openevolve_adapted.examples.gpu_mode.problem_metadata import (
    get_default_gpu_target_id,
    get_gpu_modal_target,
)


LOCAL_BACKEND = "local_hpc"
MODAL_BACKEND = "modal"
GPU_VERIFIER_BACKENDS = {LOCAL_BACKEND, MODAL_BACKEND}
GPU_VERIFIER_BACKEND_ENV = "TT_GPU_VERIFIER_BACKEND"
GPU_VERIFIER_TARGET_ENV = "TT_GPU_VERIFIER_TARGET"
GPU_VERIFIER_TARGET_VARIABLE = "GPU_VERIFIER_TARGET"
GPU_MODAL_PREFLIGHT_ENV = "TT_GPU_MODAL_PREFLIGHT"
GPU_VERIFIER_CUDA_ENV = "TT_GPU_VERIFIER_CUDA_VISIBLE_DEVICES"
GPU_VERIFIER_ALLOW_SHARED_CUDA_ENV = "TT_GPU_VERIFIER_ALLOW_SHARED_CUDA"
GPU_LOCAL_WORKER_TIMEOUT_ENV = "TT_GPU_LOCAL_WORKER_TIMEOUT_SECONDS"
GPU_TARGET_SOURCE_DEFAULT = "default"
GPU_TARGET_SOURCE_CONFIG = "config"
GPU_TARGET_SOURCE_CLI_OVERRIDE = "cli_override"
GPU_TARGET_SOURCE_MODAL_AUTO = "modal_auto"
GPU_TARGET_SOURCES = {
    GPU_TARGET_SOURCE_DEFAULT,
    GPU_TARGET_SOURCE_CONFIG,
    GPU_TARGET_SOURCE_CLI_OVERRIDE,
    GPU_TARGET_SOURCE_MODAL_AUTO,
}

TRAINING_LOCAL_WORKER_TIMEOUT_SECONDS = 540
# Coupled to gpu_mode task config evaluator timeout: 580s in both active task
# configs. Keep the local worker below that value so the worker can clean up
# its process group before the outer evaluator timeout fires.
TRAINING_EVALUATOR_TIMEOUT_SECONDS = 580

_TRUE_VALUES = {"1", "true", "yes", "on"}
_FALSE_VALUES = {"", "0", "false", "no", "off"}


def _env(environ: Mapping[str, str] | None = None) -> Mapping[str, str]:
    return os.environ if environ is None else environ


def _get_mapping_value(values: object, key: str) -> object | None:
    if values is None:
        return None
    if isinstance(values, Mapping):
        return values.get(key)
    get = getattr(values, "get", None)
    if callable(get):
        return get(key)
    return None


def _training_target_variable(template_variables: object) -> str:
    direct = _get_mapping_value(template_variables, GPU_VERIFIER_TARGET_VARIABLE)
    if direct is not None:
        return str(direct).strip()
    nested = _get_mapping_value(template_variables, "variables")
    nested_value = _get_mapping_value(nested, GPU_VERIFIER_TARGET_VARIABLE)
    return "" if nested_value is None else str(nested_value).strip()


def parse_bool_env(value: object | None, *, name: str) -> bool:
    if isinstance(value, bool):
        return value
    if value is None:
        return False
    text = str(value).strip().lower()
    if text in _TRUE_VALUES:
        return True
    if text in _FALSE_VALUES:
        return False
    raise ValueError(f"{name} must be one of 1/0, true/false, yes/no, on/off")


def resolve_gpu_verifier_backend(
    explicit: str | None = None,
    *,
    environ: Mapping[str, str] | None = None,
) -> str:
    raw = explicit or _env(environ).get(GPU_VERIFIER_BACKEND_ENV) or LOCAL_BACKEND
    backend = str(raw).strip()
    if backend not in GPU_VERIFIER_BACKENDS:
        raise ValueError(
            f"GPU verifier backend must be one of {sorted(GPU_VERIFIER_BACKENDS)}, got {backend!r}"
        )
    return backend


def reject_modal_preflight_for_local(
    backend: str,
    *,
    environ: Mapping[str, str] | None = None,
) -> None:
    env = _env(environ)
    if backend == LOCAL_BACKEND and GPU_MODAL_PREFLIGHT_ENV in env:
        raise ValueError(
            f"{GPU_MODAL_PREFLIGHT_ENV} is only valid with {GPU_VERIFIER_BACKEND_ENV}=modal; "
            f"unset it for {LOCAL_BACKEND}."
        )


def resolve_training_cuda_visible_devices(
    *,
    environ: Mapping[str, str] | None = None,
) -> str | None:
    env = _env(environ)
    configured = env.get(GPU_VERIFIER_CUDA_ENV)
    if configured is not None and str(configured).strip() != "":
        return str(configured)
    if parse_bool_env(env.get(GPU_VERIFIER_ALLOW_SHARED_CUDA_ENV), name=GPU_VERIFIER_ALLOW_SHARED_CUDA_ENV):
        return None
    raise ValueError(
        f"{LOCAL_BACKEND} training requires {GPU_VERIFIER_CUDA_ENV}, or "
        f"{GPU_VERIFIER_ALLOW_SHARED_CUDA_ENV}=1 to explicitly share the training CUDA context."
    )


def resolve_training_worker_timeout_seconds(
    *,
    environ: Mapping[str, str] | None = None,
) -> int:
    raw = _env(environ).get(GPU_LOCAL_WORKER_TIMEOUT_ENV)
    if raw is None or str(raw).strip() == "":
        timeout = TRAINING_LOCAL_WORKER_TIMEOUT_SECONDS
    else:
        try:
            timeout = int(str(raw).strip())
        except ValueError as exc:
            raise ValueError(f"{GPU_LOCAL_WORKER_TIMEOUT_ENV} must be an integer number of seconds") from exc
    if timeout <= 0:
        raise ValueError(f"{GPU_LOCAL_WORKER_TIMEOUT_ENV} must be positive")
    if timeout >= TRAINING_EVALUATOR_TIMEOUT_SECONDS:
        raise ValueError(
            f"{GPU_LOCAL_WORKER_TIMEOUT_ENV}={timeout} must be less than "
            f"the gpu_mode evaluator timeout {TRAINING_EVALUATOR_TIMEOUT_SECONDS}s"
        )
    return timeout


def resolve_training_gpu_target_id(
    problem_id: str,
    template_variables: Mapping[str, object] | None = None,
    *,
    backend: str,
    environ: Mapping[str, str] | None = None,
) -> tuple[str, str]:
    """Resolve the target used by training-side preflight and evaluation.

    The exported env and template variable are two views of the same config.
    If either side is present, both must be present and equal; if both are
    absent we fall back to the formal local target.
    """
    env = _env(environ)
    env_target = str(env.get(GPU_VERIFIER_TARGET_ENV, "")).strip()
    variable_target = _training_target_variable(template_variables)

    if backend == MODAL_BACKEND:
        modal_target = get_gpu_modal_target(problem_id).target_id
        for label, value in ((GPU_VERIFIER_TARGET_ENV, env_target), (GPU_VERIFIER_TARGET_VARIABLE, variable_target)):
            if value and value != modal_target:
                raise ValueError(
                    f"{MODAL_BACKEND} GPU verifier requires {label}={modal_target!r} for {problem_id}; "
                    f"got {value!r}."
                )
        return modal_target, GPU_TARGET_SOURCE_MODAL_AUTO

    if bool(env_target) != bool(variable_target):
        raise ValueError(
            f"{GPU_VERIFIER_TARGET_ENV} and {GPU_VERIFIER_TARGET_VARIABLE} must both be set or both be absent "
            f"for gpu_mode training; got env={env_target!r}, variable={variable_target!r}."
        )
    if env_target and env_target != variable_target:
        raise ValueError(
            f"{GPU_VERIFIER_TARGET_ENV}={env_target!r} does not match "
            f"{GPU_VERIFIER_TARGET_VARIABLE}={variable_target!r}."
        )
    if env_target:
        return env_target, GPU_TARGET_SOURCE_CONFIG
    return get_default_gpu_target_id(problem_id), GPU_TARGET_SOURCE_DEFAULT
