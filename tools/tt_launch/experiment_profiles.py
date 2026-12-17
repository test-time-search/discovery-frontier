"""Strict registry for supported resolved-launch experiment profiles."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

from .execution_backends import BACKEND_PROFILE_KEY


OFFICIAL_MODEL_IDS = ("qwen3_8b", "qwen38_27b")


class ExperimentProfileError(ValueError):
    """A registered experiment-profile contract violation."""


@dataclass(frozen=True)
class ExperimentProfileSpec:
    family: str
    profile: str
    task: str
    experiment_short_name: str
    task_config_relative_path: str
    initial_program_postfix: str
    optimize_mode: str
    target_metric: str
    final_metric_key: str
    runtime_contract_id: str
    postrun_contract_id: str | None = None
    gpu_verifier_target: str | None = None

    def config_relative_path(self, model_id: str) -> str:
        if model_id not in OFFICIAL_MODEL_IDS:
            raise ExperimentProfileError(f"unsupported official model id: {model_id!r}")
        return f"configs/{self.family}/{model_id}/{self.profile}.yaml"


@dataclass(frozen=True)
class RegisteredExperimentProfile:
    spec: ExperimentProfileSpec
    model_id: str
    config_path: Path
    config_relative_path: str


EXPERIMENT_PROFILE_SPECS = (
    ExperimentProfileSpec(
        family="ac_inequalities",
        profile="ac1",
        task="ac_inequalities",
        experiment_short_name="ac1",
        task_config_relative_path="openevolve_adapted/examples/ac_inequalities/configs/ac1.yaml",
        initial_program_postfix="_ac1",
        optimize_mode="minimize",
        target_metric="1.5030",
        final_metric_key="env/all/raw_score/min",
        runtime_contract_id="plain_numpy_v1",
    ),
    ExperimentProfileSpec(
        family="ac_inequalities",
        profile="ac2",
        task="ac_inequalities",
        experiment_short_name="ac2",
        task_config_relative_path="openevolve_adapted/examples/ac_inequalities/configs/ac2.yaml",
        initial_program_postfix="_ac2",
        optimize_mode="maximize",
        target_metric="0.9700",
        final_metric_key="env/all/raw_score/max",
        runtime_contract_id="plain_numpy_v1",
    ),
    ExperimentProfileSpec(
        family="circle_packing",
        profile="n26",
        task="circle_packing",
        experiment_short_name="n26",
        task_config_relative_path="openevolve_adapted/examples/circle_packing/configs/n26.yaml",
        initial_program_postfix="_n26",
        optimize_mode="maximize",
        target_metric="2.6360",
        final_metric_key="env/all/raw_score/max",
        runtime_contract_id="numpy_scipy_v1",
    ),
    ExperimentProfileSpec(
        family="circle_packing",
        profile="n32",
        task="circle_packing",
        experiment_short_name="n32",
        task_config_relative_path="openevolve_adapted/examples/circle_packing/configs/n32.yaml",
        initial_program_postfix="_n32",
        optimize_mode="maximize",
        target_metric="2.9400",
        final_metric_key="env/all/raw_score/max",
        runtime_contract_id="numpy_scipy_v1",
    ),
    ExperimentProfileSpec(
        family="erdos_min_overlap",
        profile="erdos",
        task="erdos_min_overlap",
        experiment_short_name="erdos",
        task_config_relative_path="openevolve_adapted/examples/erdos_min_overlap/configs/erdos.yaml",
        initial_program_postfix="",
        optimize_mode="minimize",
        target_metric="0.3808",
        final_metric_key="env/all/raw_score/min",
        runtime_contract_id="plain_numpy_v1",
    ),
    ExperimentProfileSpec(
        family="denoising",
        profile="pancreas",
        task="denoising",
        experiment_short_name="pancreas",
        task_config_relative_path="openevolve_adapted/examples/denoising/configs/pancreas.yaml",
        initial_program_postfix="",
        optimize_mode="minimize",
        target_metric="0.2316",
        final_metric_key="env/all/raw_score/min",
        runtime_contract_id="denoising_openproblems_v1",
        postrun_contract_id="denoising_pbmc_tabula_v1",
    ),
    ExperimentProfileSpec(
        family="ahc",
        profile="ahc039",
        task="ahc",
        experiment_short_name="ahc039",
        task_config_relative_path="openevolve_adapted/examples/ahc/configs/ahc039.yaml",
        initial_program_postfix="_ahc039",
        optimize_mode="maximize",
        target_metric="5000",
        final_metric_key="env/all/raw_score/max",
        runtime_contract_id="ahc_ale_v1",
    ),
    ExperimentProfileSpec(
        family="ahc",
        profile="ahc058",
        task="ahc",
        experiment_short_name="ahc058",
        task_config_relative_path="openevolve_adapted/examples/ahc/configs/ahc058.yaml",
        initial_program_postfix="_ahc058",
        optimize_mode="maximize",
        target_metric="6500000",
        final_metric_key="env/all/raw_score/max",
        runtime_contract_id="ahc_ale_v1",
    ),
    ExperimentProfileSpec(
        family="gpu_mode",
        profile="trimul",
        task="gpu_mode",
        experiment_short_name="trimul",
        task_config_relative_path="openevolve_adapted/examples/gpu_mode/configs/trimul.yaml",
        initial_program_postfix="_trimul",
        optimize_mode="minimize",
        target_metric="1000",
        final_metric_key="env/all/raw_score/min",
        runtime_contract_id="gpu_h200_local_v1",
        gpu_verifier_target="h200_local",
    ),
    ExperimentProfileSpec(
        family="gpu_mode",
        profile="mla_decode_nvidia",
        task="gpu_mode",
        experiment_short_name="mla_decode_nvidia",
        task_config_relative_path="openevolve_adapted/examples/gpu_mode/configs/mla_decode_nvidia.yaml",
        initial_program_postfix="_mla_decode_nvidia",
        optimize_mode="minimize",
        target_metric="1700",
        final_metric_key="env/all/raw_score/min",
        runtime_contract_id="gpu_h200_local_v1",
        gpu_verifier_target="h200_native",
    ),
)


def _registry() -> dict[str, tuple[ExperimentProfileSpec, str]]:
    registry: dict[str, tuple[ExperimentProfileSpec, str]] = {}
    for spec in EXPERIMENT_PROFILE_SPECS:
        for model_id in OFFICIAL_MODEL_IDS:
            relative = spec.config_relative_path(model_id)
            if relative in registry:
                raise RuntimeError(f"duplicate experiment profile path: {relative}")
            registry[relative] = (spec, model_id)
    return registry


REGISTERED_EXPERIMENT_PROFILES = _registry()

# Reference budgets for the upstream comparison tests.
# TTT-discover/ttt_discover/discovery.py defaults to 26000; AHC overrides
# this in examples/ahc/env.py. These budgets include the prompt.
UPSTREAM_PHASE1_MAX_TOKENS_BY_PROFILE = {
    spec.profile: {"ahc039": 22000, "ahc058": 25000}.get(spec.profile, 26000)
    for spec in EXPERIMENT_PROFILE_SPECS
}


def registered_config_relative_paths() -> tuple[str, ...]:
    return tuple(sorted(REGISTERED_EXPERIMENT_PROFILES))


def configured_full_num_rollout(values: Mapping[str, str]) -> int:
    raw = values.get("NUM_ROLLOUT")
    try:
        parsed = int(raw) if raw is not None else 0
    except ValueError as exc:
        raise ExperimentProfileError(
            "registered experiment NUM_ROLLOUT must be an integer"
        ) from exc
    if parsed < 2:
        raise ExperimentProfileError(
            "registered experiment NUM_ROLLOUT must be >= 2"
        )
    return parsed


def resolve_registered_experiment_profile(
    path: Path,
    *,
    repository_root: Path,
) -> RegisteredExperimentProfile:
    root = repository_root.resolve()
    unresolved = path if path.is_absolute() else root / path
    if unresolved.is_symlink():
        raise ExperimentProfileError("experiment profile must not be a symlink")
    resolved = unresolved.resolve()
    try:
        relative = resolved.relative_to(root).as_posix()
    except ValueError as exc:
        raise ExperimentProfileError(
            "experiment profile must be inside the validated repository"
        ) from exc
    registered = REGISTERED_EXPERIMENT_PROFILES.get(relative)
    if registered is None:
        raise ExperimentProfileError(
            f"experiment profile is not registered for resolved launch: {relative}"
        )
    if not resolved.is_file():
        raise ExperimentProfileError(f"experiment profile does not exist: {resolved}")
    spec, model_id = registered
    return RegisteredExperimentProfile(
        spec=spec,
        model_id=model_id,
        config_path=resolved,
        config_relative_path=relative,
    )


def validate_registered_profile_values(
    registered: RegisteredExperimentProfile,
    values: Mapping[str, str],
) -> None:
    """Validate task/model identity, not tunable experiment defaults."""

    spec = registered.spec
    if BACKEND_PROFILE_KEY in values:
        raise ExperimentProfileError(
            f"{BACKEND_PROFILE_KEY} is retired for new launches; "
            "configure execution_backend directly in TASK_CONFIG_PATH"
        )
    configured_full_num_rollout(values)
    expected = {
        "MODEL_ID": registered.model_id,
        "TASK": spec.task,
        "TASK_CONFIG_PATH": spec.task_config_relative_path,
        "EXPERIMENT_SHORT_NAME": spec.experiment_short_name,
        "INITIAL_PROGRAM_POSTFIX": spec.initial_program_postfix,
    }
    for key, expected_value in expected.items():
        observed = values.get(key)
        if observed != expected_value:
            raise ExperimentProfileError(
                f"registered experiment value {key} mismatch: "
                f"{observed!r} != {expected_value!r}"
            )
    if spec.gpu_verifier_target is not None:
        gpu_expected = {
            "TT_GPU_VERIFIER_BACKEND": "local_hpc",
            "TT_GPU_VERIFIER_TARGET": spec.gpu_verifier_target,
        }
        for key, expected_value in gpu_expected.items():
            observed = values.get(key)
            if observed != expected_value:
                raise ExperimentProfileError(
                    f"registered experiment value {key} mismatch: "
                    f"{observed!r} != {expected_value!r}"
                )
