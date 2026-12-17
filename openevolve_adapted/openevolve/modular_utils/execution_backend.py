"""Explicit selection of the supported isolated CPU execution backend."""

from __future__ import annotations

from typing import Any

from openevolve.modular_utils.slurm_bwrap_backend import (
    SlurmBwrapExecutionBackend,
    SlurmBwrapExecutionBackendConfig,
)


def create_execution_backend(config: dict[str, Any] | None) -> SlurmBwrapExecutionBackend:
    """Construct an explicitly configured backend without an execution fallback."""
    if config is None:
        raise ValueError("execution_backend must explicitly configure type='slurm_bwrap'")
    if not isinstance(config, dict):
        raise TypeError("execution_backend must be a mapping")
    if "type" not in config:
        raise ValueError("execution_backend must explicitly configure type='slurm_bwrap'")
    backend_type = str(config["type"]).lower()
    if backend_type != "slurm_bwrap":
        raise ValueError(
            f"Unsupported execution backend type: {backend_type!r}; "
            "only 'slurm_bwrap' is supported"
        )
    unknown = sorted(set(config) - {"type", "slurm_bwrap"})
    if unknown:
        raise ValueError("Unknown slurm_bwrap execution_backend sections: " + ", ".join(unknown))
    return SlurmBwrapExecutionBackend(
        SlurmBwrapExecutionBackendConfig.from_dict(config.get("slurm_bwrap"))
    )
