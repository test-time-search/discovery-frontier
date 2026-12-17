"""Validate the execution backend declared in each task YAML."""
from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml


BACKEND_PROFILE_KEY = "TT_EXECUTION_BACKEND_CONFIG_PATH"  # Rejected in task profiles and checkpoints.
CPU_TASK_FAMILIES = {"ac_inequalities", "circle_packing", "erdos_min_overlap", "denoising"}


def validate_task_backend(path: Path, *, require_cpu: bool = False) -> str | None:
    """Validate without expanding paths, filling defaults, or rewriting YAML."""
    task = yaml.safe_load(path.read_bytes())
    if not isinstance(task, dict):
        raise ValueError("task config must be a mapping")
    backend = task.get("execution_backend")
    kind = backend.get("type") if isinstance(backend, dict) else None
    if require_cpu or kind == "slurm_bwrap":
        _validate_cpu_backend(backend)
    return kind


def _validate_cpu_backend(backend: Any) -> None:
    if (not isinstance(backend, dict) or set(backend) != {"type", "slurm_bwrap"}
            or backend.get("type") != "slurm_bwrap"):
        raise ValueError("CPU task YAML must explicitly select type=slurm_bwrap and its configuration section")
    from openevolve_adapted.openevolve.modular_utils.slurm_bwrap_backend import SlurmBwrapExecutionBackendConfig
    SlurmBwrapExecutionBackendConfig.from_dict(backend["slurm_bwrap"], resolve_paths=False)
