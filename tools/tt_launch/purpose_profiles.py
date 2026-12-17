"""Read the explicit smoke YAML preset without changing full-run settings."""
from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any

from scripts.config.yaml_to_shell_exports import load_unique_yaml


SMOKE_PROFILE_PATH = "configs/purposes/smoke.yaml"
PURPOSE_KEYS = frozenset({
    "NUM_ROLLOUT", "TT_GROUPS_PER_BATCH", "TT_GROUP_SIZE",
    "TT_OVER_SAMPLING_BATCH_SIZE", "ACTOR_NUM_GPUS_PER_NODE",
    "TT_GPU_PHASED_CPUS_PER_TASK",
})


def load_smoke_profile(root: Path, *, model_id: str, gpu_phased: bool, is_puct: bool) -> dict[str, Any]:
    path = root / SMOKE_PROFILE_PATH
    raw = path.read_bytes()
    data = load_unique_yaml(raw.decode("utf-8"))
    if not isinstance(data, dict) or set(data) != {"schema_version", "values", "gpu_mode"}:
        raise ValueError("smoke preset must contain schema_version, values, and gpu_mode")
    if type(data["schema_version"]) is not int or data["schema_version"] != 1:
        raise ValueError("unsupported smoke preset schema_version")
    gpu = data["gpu_mode"]
    if not isinstance(gpu, dict) or set(gpu) != {"values", "models", "methods"}:
        raise ValueError("smoke gpu_mode must contain values, models, and methods")
    if (not isinstance(gpu["models"], dict) or set(gpu["models"]) - {"qwen3_8b", "qwen38_27b"}
            or not isinstance(gpu["methods"], dict) or set(gpu["methods"]) - {"dft", "puct"}):
        raise ValueError("unsupported smoke model or method selector")
    sections = [data["values"]]
    if gpu_phased:
        sections.extend([gpu["values"], gpu["models"].get(model_id, {}),
                         gpu["methods"].get("puct" if is_puct else "dft", {})])
    selected: dict[str, str] = {}
    for section in sections:
        if not isinstance(section, dict) or set(section) - PURPOSE_KEYS:
            raise ValueError("smoke preset contains unsupported experiment keys")
        for key, value in section.items():
            if key in selected:
                raise ValueError(f"smoke preset defines {key} more than once")
            if type(value) is not int or value <= 0:
                raise ValueError(f"smoke preset {key} must be a positive integer")
            selected[key] = str(value)
    if "NUM_ROLLOUT" not in selected:
        raise ValueError("smoke preset must explicitly set NUM_ROLLOUT")
    return {"profile_path": str(path.resolve()), "profile_sha256": hashlib.sha256(raw).hexdigest(),
            "values": selected}
