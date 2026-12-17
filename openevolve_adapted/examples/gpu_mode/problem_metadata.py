from __future__ import annotations

import os
from collections.abc import Mapping
from dataclasses import dataclass, replace
from pathlib import Path

import yaml


TASK_DIR = Path(__file__).resolve().parent


@dataclass(frozen=True)
class GPUProblemMetadata:
    problem_id: str
    profile: str
    target_id: str
    task_yaml: Path
    gpu_type: str
    score_scale: float
    formal_closure: bool
    modal_app_name: str | None = None

    @property
    def app_name(self) -> str:
        return self.modal_app_name or ""


_GPU_TARGETS = {
    "trimul": {
        "h200_local": GPUProblemMetadata(
            problem_id="trimul",
            profile="gpu_mode/trimul",
            target_id="h200_local",
            task_yaml=TASK_DIR / "lib" / "bioml" / "trimul" / "task.yml",
            gpu_type="H200",
            score_scale=1500.0,
            formal_closure=True,
        ),
        "h100_compat": GPUProblemMetadata(
            problem_id="trimul",
            profile="gpu_mode/trimul",
            target_id="h100_compat",
            task_yaml=TASK_DIR / "lib" / "bioml" / "trimul" / "task.yml",
            gpu_type="H100",
            score_scale=1500.0,
            formal_closure=False,
            modal_app_name="discord-bot-runner",
        ),
    },
    "mla_decode_nvidia": {
        "h200_native": GPUProblemMetadata(
            problem_id="mla_decode_nvidia",
            profile="gpu_mode/mla_decode_nvidia",
            target_id="h200_native",
            task_yaml=TASK_DIR / "lib" / "mla-decode" / "task.yml",
            gpu_type="H200",
            score_scale=5000.0,
            formal_closure=True,
            modal_app_name="discord-bot-runner-mla-decode-nvidia",
        ),
    },
}


def _targets_for(problem_id: str) -> dict[str, GPUProblemMetadata]:
    try:
        return _GPU_TARGETS[problem_id]
    except KeyError as exc:
        raise ValueError(f"Unknown GPU problem id: {problem_id!r}") from exc


def get_formal_gpu_target(problem_id: str) -> GPUProblemMetadata:
    formal = [target for target in _targets_for(problem_id).values() if target.formal_closure]
    if len(formal) != 1:
        raise ValueError(f"Expected exactly one formal GPU target for {problem_id!r}, got {len(formal)}")
    return formal[0]


def get_default_gpu_target_id(problem_id: str) -> str:
    return get_formal_gpu_target(problem_id).target_id


def get_gpu_problem_target(problem_id: str, target_id: str | None = None) -> GPUProblemMetadata:
    targets = _targets_for(problem_id)
    effective_target_id = target_id or get_default_gpu_target_id(problem_id)
    try:
        return targets[effective_target_id]
    except KeyError as exc:
        raise ValueError(
            f"Unknown GPU target id {effective_target_id!r} for problem {problem_id!r}; "
            f"known targets are {sorted(targets)}"
        ) from exc


def get_gpu_modal_target(problem_id: str) -> GPUProblemMetadata:
    if problem_id == "trimul":
        return get_gpu_problem_target(problem_id, "h100_compat")
    return get_formal_gpu_target(problem_id)


def get_gpu_problem_metadata(problem_id: str) -> GPUProblemMetadata:
    # Compatibility API for legacy Modal/upstream callers. Formal local-HPC
    # code should use get_gpu_problem_target/get_formal_gpu_target explicitly.
    return get_gpu_modal_target(problem_id)


def get_effective_gpu_problem_metadata(
    problem_id: str,
    *,
    environ: Mapping[str, str] | None = None,
) -> GPUProblemMetadata:
    metadata = get_gpu_modal_target(problem_id)
    env = os.environ if environ is None else environ
    per_problem_key = f"TT_GPU_MODAL_APP_NAME_{problem_id.upper()}"
    app_name = (env.get(per_problem_key) or env.get("TT_GPU_MODAL_APP_NAME") or "").strip()
    if not app_name:
        return metadata
    return replace(metadata, modal_app_name=app_name)


def gpu_task_language(metadata: GPUProblemMetadata) -> str:
    payload = yaml.safe_load(metadata.task_yaml.read_text(encoding="utf-8"))
    return str(payload["lang"])


def gpu_modal_function_name(metadata: GPUProblemMetadata) -> str:
    language = gpu_task_language(metadata)
    func_type = "pytorch" if language == "py" else "cuda"
    return f"run_{func_type}_script_{metadata.gpu_type.lower()}"


def gpu_problem_ids() -> set[str]:
    return set(_GPU_TARGETS)


def gpu_profiles() -> set[str]:
    return {get_formal_gpu_target(problem_id).profile for problem_id in _GPU_TARGETS}
