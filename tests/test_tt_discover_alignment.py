import importlib.util
import asyncio
import ast
import hashlib
import inspect
import json
import os
import shlex
import sys
import textwrap
from contextlib import contextmanager
from enum import Enum
from pathlib import Path
from types import ModuleType
from types import SimpleNamespace

import numpy as np
import pytest

from upstream_reference_support import reference_root
import yaml


ROOT = Path(__file__).resolve().parents[1]
OPENEVOLVE_ROOT = ROOT / "openevolve_adapted"
PARITY_CASES = ROOT / "tests" / "fixtures" / "tt_parity_cases" / "reward_gate_artifact_cases.json"
if str(OPENEVOLVE_ROOT) not in sys.path:
    sys.path.insert(0, str(OPENEVOLVE_ROOT))

from openevolve.config import Config, DatabaseConfig
from openevolve.database import Program, ProgramDatabase
from openevolve.evolving_gym.tt_state import TTState
from openevolve.prompt.builder_context import PromptBuilderContext
from openevolve.utils.metrics_utils import create_evaluation_metrics
from openevolve_adapted.examples.ac_inequalities import reference as ac_reference
from openevolve_adapted.examples.ac_inequalities.prompt_builder import build_ac1_prompt, build_ac2_prompt


OFFICIAL_MODELS = {"qwen3_8b", "qwen38_27b"}
EXPECTED_TT_PARENT_SELECTORS = {
    "puct_hard_lineage",
    "puct_no_lineage",
    "lc_puct",
    "dft",
}
EXPECTED_OFFICIAL_MATRIX = {
    "ac_inequalities": {"ac1", "ac2"},
    "circle_packing": {"n26", "n32"},
    "erdos_min_overlap": {"erdos"},
    "denoising": {"pancreas"},
    "ahc": {"ahc039", "ahc058"},
    "gpu_mode": {"trimul", "mla_decode_nvidia"},
}
EXPECTED_OPTIMIZE_MODE = {
    ("ac_inequalities", "ac1"): "minimize",
    ("ac_inequalities", "ac2"): "maximize",
    ("circle_packing", "n26"): "maximize",
    ("circle_packing", "n32"): "maximize",
    ("erdos_min_overlap", "erdos"): "minimize",
    ("denoising", "pancreas"): "minimize",
    ("ahc", "ahc039"): "maximize",
    ("ahc", "ahc058"): "maximize",
    ("gpu_mode", "trimul"): "minimize",
    ("gpu_mode", "mla_decode_nvidia"): "minimize",
}
EXPECTED_TARGET_METRICS = {
    ("ac_inequalities", "ac1"): "1.5030",
    ("ac_inequalities", "ac2"): "0.9700",
    ("circle_packing", "n26"): "2.6360",
    ("circle_packing", "n32"): "2.9400",
    ("erdos_min_overlap", "erdos"): "0.3808",
    ("denoising", "pancreas"): "0.2316",
    ("ahc", "ahc039"): "5000",
    ("ahc", "ahc058"): "6500000",
    ("gpu_mode", "trimul"): "1000",
    ("gpu_mode", "mla_decode_nvidia"): "1700",
}


@pytest.fixture
def controller_backend(monkeypatch):
    """Reward-contract tests supply execution results without launching Slurm."""
    from openevolve.modular_utils import evaluation_controller

    def unavailable(**kwargs):
        raise OSError("test execution failed")

    backend = SimpleNamespace(run_program=unavailable)
    monkeypatch.setattr(evaluation_controller, "create_execution_backend", lambda config: backend)
    return backend


def _load_module(module_name: str, path: Path):
    spec = importlib.util.spec_from_file_location(module_name, path)
    module = importlib.util.module_from_spec(spec)
    assert spec is not None and spec.loader is not None
    spec.loader.exec_module(module)
    return module


def _module(name: str, **attrs):
    module = ModuleType(name)
    for key, value in attrs.items():
        setattr(module, key, value)
    return module


def _package(name: str, path: Path | None = None):
    module = _module(name)
    module.__path__ = [] if path is None else [str(path)]
    return module


class _UpstreamState:
    def __init__(
        self,
        timestep=-1,
        construction=None,
        code="",
        value=None,
        parent_values=None,
        parents=None,
        id=None,
        observation="",
    ):
        self.timestep = timestep
        self.construction = construction
        self.code = code
        self.value = value
        self.parent_values = parent_values or []
        self.parents = parents or []
        self.id = id
        self.observation = observation

    def to_prompt(self, target, metric_name="score", maximize=True):
        direction = "higher" if maximize else "lower"
        return f"Target: {target}; metric: {metric_name}; {direction} is better."


class _UpstreamEnvironment:
    pass


class _UpstreamDiscoverConfig:
    def __init__(self, **kwargs):
        self.__dict__.update(kwargs)


class _UpstreamSandboxRewardEvaluator:
    def __init__(
        self,
        *args,
        problem_type=None,
        fail_score=0.0,
        worst_perf_log=0.0,
        log_dir="",
        **kwargs,
    ):
        del args, kwargs
        self.problem_type = problem_type
        self.fail_score = fail_score
        self.worst_perf_log = worst_perf_log
        self.log_dir = log_dir
        self._mock_output = None
        self._mock_error = ""
        self._last_stdout = ""

    def execute_code(self, code, state):
        del code, state
        return self._mock_output, self._mock_error

    def _get_failure_entry(self, msg):
        return {
            "reward": self.fail_score,
            "msg": msg,
            "correctness": 0.0,
            "raw_score": self.worst_perf_log,
            "stdout": self._last_stdout,
        }


class _UpstreamBaseRewardEvaluator(_UpstreamSandboxRewardEvaluator):
    pass


def _discover_stub(config):
    return config


def _install_tt_discover_stubs():
    tt_pkg = _module(
        "ttt_discover",
        Environment=_UpstreamEnvironment,
        SandboxRewardEvaluator=_UpstreamSandboxRewardEvaluator,
        BaseRewardEvaluator=_UpstreamBaseRewardEvaluator,
        State=_UpstreamState,
        DiscoverConfig=_UpstreamDiscoverConfig,
        discover=_discover_stub,
    )
    tinker_utils_pkg = _module("ttt_discover.tinker_utils")
    dataset_builder_mod = _module("ttt_discover.tinker_utils.dataset_builder", VerifyResult=dict)
    state_mod = _module(
        "ttt_discover.tinker_utils.state",
        to_json_serializable=lambda value: value,
    )
    sys.modules["ttt_discover"] = tt_pkg
    sys.modules["ttt_discover.tinker_utils"] = tinker_utils_pkg
    sys.modules["ttt_discover.tinker_utils.dataset_builder"] = dataset_builder_mod
    sys.modules["ttt_discover.tinker_utils.state"] = state_mod


def _install_example_packages():
    sys.modules["examples"] = _package("examples", reference_root() / "examples")
    for name in (
        "ac_inequalities",
        "ahc",
        "ahc.lib",
        "gpu_mode",
        "gpu_mode.lib",
        "gpu_mode.lib.libkernelbot",
        "denoising",
        "circle_packing",
        "erdos_min_overlap",
    ):
        package_name = f"examples.{name}"
        sys.modules[package_name] = _package(package_name, reference_root() / "examples" / Path(*name.split(".")))


def _install_upstream_prompt_stubs():
    sys.modules["examples.ac_inequalities.prompt"] = _module(
        "examples.ac_inequalities.prompt",
        AC1_EVAL_FUNCTION="",
        AC1_LITERATURE="",
        AC2_LITERATURE="",
        ae_verifier_program="",
        example_ae_program_random_init=lambda n: f"def propose_candidate():\n    return [1.0] * {n}",
        thetaevolve_initial_program_prev_init="def construct_function():\n    return [1.0]",
    )
    sys.modules["examples.ahc.prompt"] = _module(
        "examples.ahc.prompt",
        AHC039_PROMPT="",
        AHC058_PROMPT="",
        AHC039_BEST_CODE="int main() { return 0; }",
    )
    sys.modules["examples.gpu_mode.prompt"] = _module(
        "examples.gpu_mode.prompt",
        TRIMUL_PROMPT="",
        MLA_DECODE_PROMPT="",
        MLA_DECODE_PROMPT_END="",
        MLA_DECODE_INITIAL_STATE="@triton.jit\ndef kernel():\n    pass",
        MLA_DECODE_INITIAL_VALUE=-1700.0,
    )
    sys.modules["examples.denoising.prompt"] = _module("examples.denoising.prompt", SYSTEM_PROMPT="")


class _JudgeResult(Enum):
    ACCEPTED = "ACCEPTED"
    WRONG_ANSWER = "WRONG_ANSWER"


def _install_external_runner_stubs():
    sys.modules["examples.ahc.lib.eval_task"] = _module(
        "examples.ahc.lib.eval_task",
        run_ale_bench_task=lambda *args, **kwargs: {"case_results": []},
    )
    sys.modules["examples.ahc.lib.result"] = _module(
        "examples.ahc.lib.result",
        JudgeResult=_JudgeResult,
    )
    sys.modules["examples.denoising.utils"] = _module(
        "examples.denoising.utils",
        EVALUATE_MSE_FUNC="",
        EVALUATE_POISSON_FUNC="",
        MAGIC_FUNC="def magic_denoise(X, **kwargs):\n    return X\n",
        BASELINES={},
        evaluate_mse=lambda *args, **kwargs: 0.0,
        evaluate_poisson=lambda *args, **kwargs: 0.0,
        run_denoising_eval=lambda *args, **kwargs: (0.0, 0.0),
    )
    sys.modules["examples.gpu_mode.lib.libkernelbot.consts"] = _module(
        "examples.gpu_mode.lib.libkernelbot.consts",
        ModalGPU={"H100": "H100", "H200": "H200"},
        SubmissionMode=lambda value: SimpleNamespace(value=value),
    )
    sys.modules["examples.gpu_mode.lib.libkernelbot.launchers"] = _module(
        "examples.gpu_mode.lib.libkernelbot.launchers",
        ModalLauncher=object,
    )
    sys.modules["examples.gpu_mode.lib.libkernelbot.report"] = _module(
        "examples.gpu_mode.lib.libkernelbot.report",
        RunProgressReporter=object,
    )
    sys.modules["examples.gpu_mode.lib.libkernelbot.run_eval"] = _module(
        "examples.gpu_mode.lib.libkernelbot.run_eval",
        FullResult=object,
    )
    sys.modules["examples.gpu_mode.lib.libkernelbot.task"] = _module(
        "examples.gpu_mode.lib.libkernelbot.task",
        LeaderboardTask=object,
        build_task_config=lambda **kwargs: kwargs,
        make_task_definition=lambda path: SimpleNamespace(task=SimpleNamespace(ranking_by=SimpleNamespace(value="mean"))),
    )
    sys.modules["examples.gpu_mode.lib.libkernelbot.submission"] = _module(
        "examples.gpu_mode.lib.libkernelbot.submission",
        compute_score=lambda result, task, submission_id=-1: 0.0,
    )


@contextmanager
def _upstream_env_module(module_name: str, rel_path: str):
    upstream_path = reference_root() / rel_path
    prefixes = ("ttt_discover", "examples")
    saved = {
        name: module
        for name, module in sys.modules.items()
        if name in prefixes or any(name.startswith(f"{prefix}.") for prefix in prefixes)
    }
    old_path = list(sys.path)
    try:
        for name in list(sys.modules):
            if name in prefixes or any(name.startswith(f"{prefix}.") for prefix in prefixes):
                del sys.modules[name]
        sys.path.insert(0, str(reference_root()))
        _install_tt_discover_stubs()
        _install_example_packages()
        _install_upstream_prompt_stubs()
        _install_external_runner_stubs()

        spec = importlib.util.spec_from_file_location(module_name, upstream_path)
        module = importlib.util.module_from_spec(spec)
        assert spec is not None and spec.loader is not None
        sys.modules[module_name] = module
        spec.loader.exec_module(module)
        yield module
    finally:
        for name in list(sys.modules):
            if name in prefixes or any(name.startswith(f"{prefix}.") for prefix in prefixes):
                del sys.modules[name]
        sys.modules.update(saved)
        sys.path[:] = old_path


def _parity_cases():
    return json.loads(PARITY_CASES.read_text(encoding="utf-8"))


def _load_module_with_config(module_name: str, path: Path, config_path: Path):
    previous = os.environ.get("OPENEVOLVE_CONFIG_PATH")
    os.environ["OPENEVOLVE_CONFIG_PATH"] = str(config_path)
    try:
        return _load_module(module_name, path)
    finally:
        if previous is None:
            os.environ.pop("OPENEVOLVE_CONFIG_PATH", None)
        else:
            os.environ["OPENEVOLVE_CONFIG_PATH"] = previous


def _load_upstream_state_class():
    state_path = reference_root() / "ttt_discover" / "tinker_utils" / "state.py"

    saved_rl = {
        name: module
        for name, module in sys.modules.items()
        if name == "ttt_discover.rl" or name.startswith("ttt_discover.rl.")
    }
    try:
        sys.modules["ttt_discover.rl"] = _package("ttt_discover.rl")
        sys.modules["ttt_discover.rl.types"] = _module(
            "ttt_discover.rl.types",
            Action=object,
            StepResult=object,
        )
        return _load_module("optional_upstream_state_for_ac_prompt", state_path).State
    finally:
        for name in list(sys.modules):
            if name == "ttt_discover.rl" or name.startswith("ttt_discover.rl."):
                del sys.modules[name]
        sys.modules.update(saved_rl)


def _official_configs():
    patterns = [
        ROOT / "configs" / "ac_inequalities" / "qwen3_8b" / "ac1.yaml",
        ROOT / "configs" / "ac_inequalities" / "qwen3_8b" / "ac2.yaml",
        ROOT / "configs" / "ac_inequalities" / "qwen38_27b" / "ac1.yaml",
        ROOT / "configs" / "ac_inequalities" / "qwen38_27b" / "ac2.yaml",
        ROOT / "configs" / "circle_packing" / "qwen3_8b" / "n26.yaml",
        ROOT / "configs" / "circle_packing" / "qwen3_8b" / "n32.yaml",
        ROOT / "configs" / "circle_packing" / "qwen38_27b" / "n26.yaml",
        ROOT / "configs" / "circle_packing" / "qwen38_27b" / "n32.yaml",
        ROOT / "configs" / "erdos_min_overlap" / "qwen3_8b" / "erdos.yaml",
        ROOT / "configs" / "erdos_min_overlap" / "qwen38_27b" / "erdos.yaml",
        ROOT / "configs" / "denoising" / "qwen3_8b" / "pancreas.yaml",
        ROOT / "configs" / "denoising" / "qwen38_27b" / "pancreas.yaml",
        ROOT / "configs" / "ahc" / "qwen3_8b" / "ahc039.yaml",
        ROOT / "configs" / "ahc" / "qwen3_8b" / "ahc058.yaml",
        ROOT / "configs" / "ahc" / "qwen38_27b" / "ahc039.yaml",
        ROOT / "configs" / "ahc" / "qwen38_27b" / "ahc058.yaml",
        ROOT / "configs" / "gpu_mode" / "qwen3_8b" / "trimul.yaml",
        ROOT / "configs" / "gpu_mode" / "qwen3_8b" / "mla_decode_nvidia.yaml",
        ROOT / "configs" / "gpu_mode" / "qwen38_27b" / "trimul.yaml",
        ROOT / "configs" / "gpu_mode" / "qwen38_27b" / "mla_decode_nvidia.yaml",
    ]
    return patterns


def _active_non_archive_tt_configs():
    configs = []
    for config_path in sorted((ROOT / "configs").rglob("*.yaml")):
        if "archive" in config_path.relative_to(ROOT).parts:
            continue
        data = yaml.safe_load(config_path.read_text(encoding="utf-8")) or {}
        extra_args = data.get("EXTRA_SLIME_ARGS", "")
        tokens = shlex.split(str(extra_args))
        is_tt = False
        for idx, token in enumerate(tokens):
            if token == "--evolving-gym-mode" and idx + 1 < len(tokens) and tokens[idx + 1] == "tt_discover":
                is_tt = True
            elif token == "--evolving-gym-mode=tt_discover":
                is_tt = True
        if is_tt:
            configs.append(config_path)
    return configs


def _config_identity(config_path: Path):
    return config_path.parts[-3], config_path.parts[-2], config_path.stem


def _expected_response_cap(config_path: Path) -> int:
    if _config_identity(config_path)[1] == "qwen38_27b":
        return 65536
    return 32768


def _expected_phase1_cap(config_path: Path) -> int:
    if _config_identity(config_path)[1] == "qwen38_27b":
        return 40000
    return {
        ("ahc", "qwen3_8b", "ahc039"): 22000,
        ("ahc", "qwen3_8b", "ahc039_smoke"): 22000,
        ("ahc", "qwen3_8b", "ahc058"): 25000,
        ("ahc", "qwen3_8b", "ahc058_smoke"): 25000,
    }.get(_config_identity(config_path), 26000)


def _official_matrix_from_configs():
    matrix = {}
    for config_path in _official_configs():
        family, model, profile = _config_identity(config_path)
        matrix.setdefault(family, {}).setdefault(profile, set()).add(model)
    return matrix


def _extract_extra_slime_arg(config_path: Path, flag: str) -> str:
    data = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    tokens = data["EXTRA_SLIME_ARGS"].split()
    for idx, token in enumerate(tokens):
        if token == flag and idx + 1 < len(tokens):
            return tokens[idx + 1]
    raise AssertionError(f"{config_path}: missing {flag} in EXTRA_SLIME_ARGS")


def _reference_ac2(sequence):
    seq = []
    for value in sequence:
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ValueError("invalid element type")
        if np.isnan(value) or np.isinf(value):
            raise ValueError("invalid element value")
        seq.append(float(value))
    seq = [max(0.0, x) for x in seq]
    if np.sum(seq) < 0.01:
        raise ValueError("sum too small")
    seq = [min(1000.0, x) for x in seq]
    convolution_2 = np.convolve(seq, seq)
    num_points = len(convolution_2)
    x_points = np.linspace(-0.5, 0.5, num_points + 2)
    x_intervals = np.diff(x_points)
    y_points = np.concatenate(([0.0], convolution_2, [0.0]))
    l2_norm_squared = 0.0
    for idx in range(num_points + 1):
        y1 = y_points[idx]
        y2 = y_points[idx + 1]
        h = x_intervals[idx]
        l2_norm_squared += (h / 3.0) * (y1**2 + y1 * y2 + y2**2)
    norm_1 = np.sum(np.abs(convolution_2)) / (len(convolution_2) + 1)
    norm_inf = np.max(np.abs(convolution_2))
    return l2_norm_squared / (norm_1 * norm_inf)


def test_canonical_configs_resolve_to_real_task_files():
    for config_path in _official_configs():
        data = yaml.safe_load(config_path.read_text(encoding="utf-8"))
        task = data["TASK"]
        initial_program_postfix = data["INITIAL_PROGRAM_POSTFIX"]

        task_dir = ROOT / "openevolve_adapted" / "examples" / task
        evaluator_file = task_dir / "evaluators" / "evaluator_modular.py"
        config_file = ROOT / data["TASK_CONFIG_PATH"]
        suffix = ".cpp" if task == "ahc" else ".py"
        initial_program_file = task_dir / "initial_programs" / f"initial_program{initial_program_postfix}{suffix}"

        assert task_dir.exists(), config_path
        assert evaluator_file.exists(), config_path
        assert config_file.exists(), config_path
        assert config_file.parent == task_dir / "configs", config_path
        assert initial_program_file.exists(), config_path


def test_canonical_configs_include_required_tt_control_keys():
    for config_path in _official_configs():
        data = yaml.safe_load(config_path.read_text(encoding="utf-8"))
        assert data.get("TT_PHASE1_MAX_TOKENS") == _expected_phase1_cap(config_path), config_path
        assert data.get("ROLLOUT_MAX_RESPONSE_LEN") == _expected_response_cap(config_path), config_path
        assert "TT_MAX_CONCURRENT_EVALS" in data, config_path
        assert "TT_PARTIAL_ROLLOUT" not in data, config_path
        extra_args = data.get("EXTRA_SLIME_ARGS", "")
        assert "--tt-enable-two-phase" in extra_args, config_path
        assert "--tt-phase1-ignore-rollout-max-response-len" not in extra_args, config_path
        malformed_concurrency_keys = [
            key
            for key in data.keys()
            if key.endswith("TT_MAX_CONCURRENT_EVALS") and key != "TT_MAX_CONCURRENT_EVALS"
        ]
        assert not malformed_concurrency_keys, f"{config_path}: malformed keys {malformed_concurrency_keys}"


def test_active_non_archive_tt_configs_use_response_cap_policy():
    configs = _active_non_archive_tt_configs()
    assert configs
    for config_path in configs:
        data = yaml.safe_load(config_path.read_text(encoding="utf-8"))
        assert data.get("TT_PHASE1_MAX_TOKENS") == _expected_phase1_cap(config_path), config_path
        assert data.get("ROLLOUT_MAX_RESPONSE_LEN") == _expected_response_cap(config_path), config_path
        combined_args = " ".join(
            str(data.get(field_name, "")) for field_name in ("EXTRA_SLIME_ARGS", "ROLLOUT_SLIME_ARGS")
        )
        assert "--tt-phase1-ignore-rollout-max-response-len" not in combined_args, config_path
        assert "--rollout-max-response-len" not in combined_args, config_path


def test_active_non_archive_tt_configs_defer_to_shared_training_clip_policy():
    configs = _active_non_archive_tt_configs()
    assert len(configs) == 20
    config_level_training_flags = {
        "--clip-grad",
        "--use-tis",
        "--tis-clip",
        "--tis-clip-low",
        "--eps-clip",
        "--eps-clip-high",
    }
    for config_path in configs:
        data = yaml.safe_load(config_path.read_text(encoding="utf-8"))
        tokens = shlex.split(str(data.get("EXTRA_SLIME_ARGS", "")))
        assert not (set(tokens) & config_level_training_flags), config_path


def test_full_profile_catalog_matches_tt_discover_scope():
    matrix = _official_matrix_from_configs()
    assert len(_official_configs()) == 20
    assert set(matrix) == set(EXPECTED_OFFICIAL_MATRIX)
    for family, profiles in EXPECTED_OFFICIAL_MATRIX.items():
        assert set(matrix[family]) == profiles
        for profile in profiles:
            assert matrix[family][profile] == OFFICIAL_MODELS
def test_official_configs_match_upstream_optimize_direction_and_targets():
    for config_path in _official_configs():
        family, _, profile = _config_identity(config_path)
        key = (family, profile)
        assert _extract_extra_slime_arg(config_path, "--tt-optimize-mode") == EXPECTED_OPTIMIZE_MODE[key]
        assert _extract_extra_slime_arg(config_path, "--tt-target-metric") == EXPECTED_TARGET_METRICS[key]


def test_upstream_sandbox_import_restores_sys_modules():
    marker = _module("examples.marker")
    sys.modules["examples.marker"] = marker
    try:
        with _upstream_env_module("examples.ac_inequalities.env", "examples/ac_inequalities/env.py") as upstream:
            assert upstream.AutoCorrInequalityEnv.reward_function is upstream.ACInequalitiesRewardEvaluator
        assert sys.modules["examples.marker"] is marker
        assert "ttt_discover.tinker_utils.dataset_builder" not in sys.modules
    finally:
        sys.modules.pop("examples.marker", None)


def test_ac_reward_gate_and_artifact_parity_against_upstream_env():
    cases = _parity_cases()
    with _upstream_env_module("examples.ac_inequalities.env", "examples/ac_inequalities/env.py") as upstream:
        for case_name, verify_path, config_path in [
            (
                "ac1",
                ROOT / "openevolve_adapted" / "examples" / "ac_inequalities" / "evaluators" / "verify.py",
                ROOT / "openevolve_adapted" / "examples" / "ac_inequalities" / "configs" / "ac1.yaml",
            ),
            (
                "ac2",
                ROOT / "openevolve_adapted" / "examples" / "ac_inequalities" / "evaluators" / "verify.py",
                ROOT / "openevolve_adapted" / "examples" / "ac_inequalities" / "configs" / "ac2.yaml",
            ),
        ]:
            case = cases[case_name]
            evaluator = upstream.ACInequalitiesRewardEvaluator(problem_type=case["problem_type"])
            evaluator._mock_output = case["success_output"]
            upstream_result = evaluator.get_reward("", upstream.State())

            verify = _load_module_with_config(f"{case_name}_verify_parity", verify_path, config_path)
            assert verify.validate_solution(case["success_output"])[0] is True
            raw_score = verify.compute_objective_value(case["success_output"])
            assert upstream_result["correctness"] == 1.0
            assert upstream_result["raw_score"] == pytest.approx(raw_score)
            assert upstream_result["reward"] == pytest.approx(verify.upstream_reward(raw_score))
            assert upstream_result["result_construction"] == case["success_output"]

            evaluator._mock_output = case["invalid_output"]
            invalid_upstream = evaluator.get_reward("", upstream.State())
            assert invalid_upstream["correctness"] <= 0.0
            assert verify.validate_solution(case["invalid_output"])[0] is False


@pytest.mark.parametrize("ac_mode", ["ac1", "ac2"])
@pytest.mark.parametrize("replace_helper,replace_state", [(False, False), (True, False), (False, True), (True, True)])
def test_ac_wrapper_preinjection_and_external_score_match_upstream(
    ac_mode, replace_helper, replace_state, tmp_path, monkeypatch
):
    from openevolve.evolving_gym.single_task_gym import SingleTaskEvolvingGym
    from openevolve.modular_utils.evaluation_controller import ObjectiveBasedProblemEvaluator

    sandbox_path = reference_root() / "ttt_discover" / "environments" / "sandbox_reward_evaluator.py"
    sandbox_class = next(
        node for node in ast.parse(sandbox_path.read_text()).body
        if isinstance(node, ast.ClassDef) and node.name == "SandboxRewardEvaluator"
    )
    preprocess_node = next(
        node for node in sandbox_class.body
        if isinstance(node, ast.FunctionDef) and node.name == "preprocess_generation"
    )
    # Execute the actual upstream method without importing Ray/Tinker services.
    namespace = {}
    exec(compile(ast.Module(body=[preprocess_node], type_ignores=[]), str(sandbox_path), "exec"), namespace)

    gym = SingleTaskEvolvingGym.__new__(SingleTaskEvolvingGym)
    gym.config = SimpleNamespace(
        prompt=SimpleNamespace(
            builder_ref=f"openevolve_adapted.examples.ac_inequalities.prompt_builder:build_{ac_mode}_prompt"
        ),
        template_variables={
            "PROBLEM_TYPE": "first_autocorrelation_inequality" if ac_mode == "ac1" else "second_autocorrelation_inequality"
        },
    )
    construction = [2.0, 2.0]
    with _upstream_env_module("examples.ac_inequalities.env", "examples/ac_inequalities/env.py") as upstream:
        evaluator = upstream.ACInequalitiesRewardEvaluator(problem_type=ac_mode)
        entrypoint = evaluator.get_program_entrypoint()
        child_code = ""
        if replace_helper:
            child_code += "def evaluate_sequence(sequence):\n    return 3.0\n\n"
        if replace_state:
            child_code += "height_sequence_1 = [9.0]\n\n"
        child_code += (
            "_entry_calls = 0\n"
            f"def {entrypoint}():\n"
            "    global _entry_calls\n"
            "    _entry_calls += 1\n"
            "    assert _entry_calls == 1\n"
            "    assert __name__ == 'program'\n"
            "    return [float(height_sequence_1[0]), float(evaluate_sequence([1.0]))]\n"
            "\nif __name__ == '__main__':\n"
            f"    {entrypoint}()\n"
            "    raise AssertionError('candidate main guard must not run')\n"
        )
        state = upstream.State(construction=construction)
        upstream_code = namespace["preprocess_generation"](evaluator, child_code, state)
        upstream_globals = {"__name__": "program"}
        exec(compile(upstream_code, "upstream_ac_wrapper.py", "exec"), upstream_globals)
        upstream_output = upstream_globals[entrypoint]()

        monkeypatch.chdir(tmp_path)
        monkeypatch.delenv("OPENEVOLVE_CONFIG_PATH", raising=False)
        wrapper = gym._build_ac_evaluation_code(child_code, {"construction": construction})
        exec(compile(wrapper, "local_ac_wrapper.py", "exec"), {"__name__": "__main__"})
        payload = json.loads((tmp_path / "unknown_search_data" / "search_info.json").read_text())
        local_output = payload["current_solution"]["data"]
        assert local_output == upstream_output
        assert local_output[0] == (9.0 if replace_state else 2.0)
        if replace_helper:
            assert local_output[1] == 3.0

        evaluator._mock_output = upstream_output
        upstream_result = evaluator.get_reward("", state)

    verify = _load_module_with_config(
        f"{ac_mode}_wrapper_verify_parity",
        OPENEVOLVE_ROOT / "examples" / "ac_inequalities" / "evaluators" / "verify.py",
        OPENEVOLVE_ROOT / "examples" / "ac_inequalities" / "configs" / f"{ac_mode}.yaml",
    )
    local_evaluator = ObjectiveBasedProblemEvaluator(
        verify.validate_solution, verify.compute_objective_value,
        maximize=ac_mode == "ac2", reward_func=verify.upstream_reward,
    )
    combined_score, metrics = local_evaluator.compute_objective_score(payload)
    assert metrics["correctness"] == upstream_result["correctness"] == 1.0
    assert metrics["raw_score"] == pytest.approx(upstream_result["raw_score"], rel=1e-12, abs=1e-12)
    assert metrics["reward"] == pytest.approx(upstream_result["reward"], rel=1e-12, abs=1e-12)
    assert combined_score == pytest.approx(upstream_result["reward"], rel=1e-12, abs=1e-12)
    if replace_helper:
        assert metrics["raw_score"] != 3.0  # The candidate helper is not the final verifier.


def test_ac_frozen_initial_templates_match_optional_upstream_prompt_module():
    with _upstream_env_module("examples.ac_inequalities.env", "examples/ac_inequalities/env.py"):
        upstream_prompt = _load_module(
            "optional_upstream_ac_prompt_for_initial_templates",
            reference_root() / "examples" / "ac_inequalities" / "prompt.py",
        )

    assert ac_reference.AC1_INITIAL_PROGRAM_1000 == upstream_prompt.example_ae_program_random_init(1000)
    assert ac_reference.AC2_INITIAL_PROGRAM == upstream_prompt.thetaevolve_initial_program_prev_init


def _source_text(function) -> str:
    return textwrap.dedent(inspect.getsource(function)).strip()


def _trim_trailing_source_whitespace(source: str) -> str:
    return "\n".join(line.rstrip() for line in source.splitlines()).strip()


def _source_ast(source: str) -> str:
    return ast.dump(ast.parse(source), include_attributes=False)


def test_ac_frozen_evaluate_sources_match_optional_upstream_env():
    with _upstream_env_module("examples.ac_inequalities.env", "examples/ac_inequalities/env.py") as upstream:
        upstream_ac1 = _source_text(upstream.evaluate_sequence_ac1)
        upstream_ac2 = _source_text(upstream.evaluate_sequence_ac2)

    assert _trim_trailing_source_whitespace(ac_reference.AC1_EVALUATE_SEQUENCE_SOURCE) == _trim_trailing_source_whitespace(upstream_ac1)
    assert _trim_trailing_source_whitespace(ac_reference.AC2_EVALUATE_SEQUENCE_SOURCE) == _trim_trailing_source_whitespace(upstream_ac2)
    assert _source_ast(ac_reference.AC1_EVALUATE_SEQUENCE_SOURCE) == _source_ast(upstream_ac1)
    assert _source_ast(ac_reference.AC2_EVALUATE_SEQUENCE_SOURCE) == _source_ast(upstream_ac2)


def test_ac_frozen_construction_length_limits_match_optional_upstream_env():
    with _upstream_env_module("examples.ac_inequalities.env", "examples/ac_inequalities/env.py") as upstream:
        assert ac_reference.CONSTRUCTION_LENGTH_LIMITS == upstream.AutoCorrInequalityEnv.construction_length_limits


@pytest.mark.parametrize(
    (
        "case_name",
        "problem_type",
        "builder",
        "target_value",
        "state_value",
        "parent_value",
    ),
    [
        (
            "ac1",
            "first_autocorrelation_inequality",
            build_ac1_prompt,
            1.5030,
            -1.45,
            -1.50,
        ),
        (
            "ac2",
            "second_autocorrelation_inequality",
            build_ac2_prompt,
            0.97,
            0.91,
            0.88,
        ),
    ],
)
def test_ac_child_like_prompt_scaffold_matches_optional_upstream_get_question(
    case_name: str,
    problem_type: str,
    builder,
    target_value: float,
    state_value: float,
    parent_value: float,
):
    fenced_code = "```python\ndef propose_candidate():\n    return [0.1, 0.2, 0.3]\n```"
    construction = [0.1, 0.2, 0.3]
    observation = "child rollout observation"

    with _upstream_env_module("examples.ac_inequalities.env", "examples/ac_inequalities/env.py") as upstream:
        upstream_prompt_module = _load_module(
            "optional_upstream_ac_prompt_for_scaffold",
            reference_root() / "examples" / "ac_inequalities" / "prompt.py",
        )
        upstream.AC1_EVAL_FUNCTION = upstream_prompt_module.AC1_EVAL_FUNCTION
        upstream.AC1_LITERATURE = upstream_prompt_module.AC1_LITERATURE
        upstream.AC2_LITERATURE = upstream_prompt_module.AC2_LITERATURE
        upstream.ae_verifier_program = upstream_prompt_module.ae_verifier_program

        UpstreamState = _load_upstream_state_class()
        upstream_state = UpstreamState(
            timestep=1,
            construction=construction,
            code=fenced_code,
            value=state_value,
            parent_values=[parent_value],
            observation=observation,
        )
        upstream_env = object.__new__(upstream.AutoCorrInequalityEnv)
        upstream_env.problem_type = case_name
        upstream_env.initial_state = upstream_state
        upstream_prompt = upstream_env.get_question()

    local_state = TTState(
        timestep=1,
        construction=construction,
        code=fenced_code,
        value=state_value,
        raw_score=abs(state_value),
        parent_values=[parent_value],
        observation=observation,
    )
    local_ctx = PromptBuilderContext(
        task="ac_inequalities",
        problem_type=problem_type,
        core_parameters={"target_value": target_value},
        language="python",
        tt_state=local_state,
        template_variables={"MAX_RUNTIME": 1000},
    )
    assert builder(local_ctx) == upstream_prompt


@pytest.mark.parametrize(
    "problem_type,target,builder_name",
    [
        ("trimul", 1000, "build_trimul_prompt"),
        ("mla_decode_nvidia", 1700, "build_mla_decode_prompt"),
    ],
)
def test_gpu_child_like_prompt_scaffold_matches_optional_upstream_get_question_except_direction_wording(
    problem_type: str, target: int, builder_name: str
):
    # Use a child-like state so this test exercises the GPU scaffold instead of
    # the documented no-parent/empty-code prompt branches.
    code = (
        "import triton\n"
        "import triton.language as tl\n"
        "@triton.jit\n"
        "def custom_kernel(x_ptr, y_ptr, n, BLOCK: tl.constexpr):\n"
        "    return\n"
    )
    parent_value = -1500.0
    state_value = -1400.0
    observation = "gpu child rollout observation"

    with _upstream_env_module("examples.gpu_mode.env", "examples/gpu_mode/env.py") as upstream:
        upstream_prompt_module = _load_module(
            "optional_upstream_gpu_prompt_for_scaffold",
            reference_root() / "examples" / "gpu_mode" / "prompt.py",
        )
        upstream.TRIMUL_PROMPT = upstream_prompt_module.TRIMUL_PROMPT
        upstream.MLA_DECODE_PROMPT = upstream_prompt_module.MLA_DECODE_PROMPT
        upstream.MLA_DECODE_PROMPT_END = upstream_prompt_module.MLA_DECODE_PROMPT_END

        UpstreamState = _load_upstream_state_class()
        upstream_state = UpstreamState(
            timestep=1,
            construction=None,
            code=code,
            value=state_value,
            parent_values=[parent_value],
            observation=observation,
        )
        upstream_env = object.__new__(upstream.GpuModeEnv)
        upstream_env.problem_type = problem_type
        upstream_env.initial_state = upstream_state
        upstream_prompt = upstream_env.get_question()

    from openevolve_adapted.examples.gpu_mode.prompt_builder import (
        build_mla_decode_prompt,
        build_trimul_prompt,
    )

    local_state = TTState(
        timestep=1,
        construction=None,
        code=code,
        value=state_value,
        raw_score=abs(state_value),
        parent_values=[parent_value],
        observation=observation,
    )
    local_ctx = PromptBuilderContext(
        task="gpu_mode",
        problem_type=problem_type,
        core_parameters={"target_value": target},
        language="python",
        tt_state=local_state,
        template_variables={
            "PROBLEM_TYPE": problem_type,
            "GPU_VERIFIER_TARGET": "h100_compat" if problem_type == "trimul" else "h200_native",
        },
    )
    builders = {
        "build_trimul_prompt": build_trimul_prompt,
        "build_mla_decode_prompt": build_mla_decode_prompt,
    }
    expected_prompt = upstream_prompt.replace("(higher is better)", "(lower is better)")
    assert builders[builder_name](local_ctx) == expected_prompt


def _circle_case(n_circles: int, radius: float):
    grid = int(np.ceil(np.sqrt(n_circles)))
    xs = np.linspace(0.05, 0.95, grid)
    ys = np.linspace(0.05, 0.95, grid)
    centers = [[x, y] for y in ys for x in xs][:n_circles]
    radii = [radius] * n_circles
    return centers, radii, sum(radii)


@pytest.mark.parametrize("case_name", ["circle_n26", "circle_n32"])
def test_circle_reward_gate_and_artifact_parity_against_upstream_env(case_name: str):
    case = _parity_cases()[case_name]
    with _upstream_env_module("examples.circle_packing.env", "examples/circle_packing/env.py") as upstream:
        evaluator = upstream.CirclePackingReward(problem_type=case["problem_type"])
        evaluator._mock_output = _circle_case(case["n_circles"], case["success_radius"])
        upstream_result = evaluator.get_reward("", upstream.State())

        config_path = (
            ROOT
            / "openevolve_adapted"
            / "examples"
            / "circle_packing"
            / "configs"
            / f"n{case['problem_type']}.yaml"
        )
        verify = _load_module_with_config(
            f"circle_verify_parity_{case_name}",
            ROOT / "openevolve_adapted" / "examples" / "circle_packing" / "evaluators" / "verify.py",
            config_path,
        )
        centers, radii, expected_sum = evaluator._mock_output
        assert verify.validate_solution((centers, radii))[0] is True
        assert upstream_result["correctness"] == 1.0
        assert upstream_result["raw_score"] == pytest.approx(expected_sum)
        assert upstream_result["reward"] == pytest.approx(verify.compute_objective_value((centers, radii)))
        assert upstream_result["result_construction"] == []

        evaluator._mock_output = _circle_case(case["n_circles"], case["invalid_radius"])
        invalid_upstream = evaluator.get_reward("", upstream.State())
        assert invalid_upstream["correctness"] <= 0.0
        invalid_centers, invalid_radii, _ = evaluator._mock_output
        assert verify.validate_solution((invalid_centers, invalid_radii))[0] is False


def test_circle_verifier_rejects_negative_radii_and_large_geometry_violations():
    verify = _load_module_with_config(
        "circle_verify_strict_tolerance",
        ROOT / "openevolve_adapted" / "examples" / "circle_packing" / "evaluators" / "verify.py",
        ROOT / "openevolve_adapted" / "examples" / "circle_packing" / "configs" / "n26.yaml",
    )

    centers, radii, _ = _circle_case(26, 0.01)
    negative_radii = list(radii)
    negative_radii[0] = -0.01
    assert verify.validate_solution((centers, negative_radii))[0] is False
    assert verify.compute_objective_value((centers, negative_radii)) == 0.0
    with _upstream_env_module("examples.circle_packing.env", "examples/circle_packing/env.py") as upstream:
        assert upstream.validate_packing(np.array(centers), np.array(negative_radii)) is False

    boundary_centers = [list(center) for center in centers]
    boundary_centers[0][0] = 0.01 - 5e-7
    assert verify.validate_solution((boundary_centers, radii))[0] is False
    assert verify.compute_objective_value((boundary_centers, radii)) == 0.0

    overlap_centers = [list(center) for center in centers]
    overlap_centers[0] = [0.1, 0.1]
    overlap_centers[1] = [0.12 - 5e-7, 0.1]
    assert verify.validate_solution((overlap_centers, radii))[0] is False
    assert verify.compute_objective_value((overlap_centers, radii)) == 0.0


@pytest.mark.parametrize("n_circles", [26, 32])
@pytest.mark.parametrize("constraint", ["x_lower", "x_upper", "y_lower", "y_upper", "overlap"])
@pytest.mark.parametrize("violation,accepted", [(5e-15, True), (5e-14, False)])
def test_circle_local_tolerance_is_stricter_than_upstream_and_matches_prompt(
    n_circles, constraint, violation, accepted,
):
    from openevolve_adapted.examples.circle_packing.prompt_builder import validate_packing

    verify = _load_module_with_config(
        f"circle_verify_local_tolerance_n{n_circles}",
        ROOT / "openevolve_adapted" / "examples" / "circle_packing" / "evaluators" / "verify.py",
        ROOT / "openevolve_adapted" / "examples" / "circle_packing" / "configs" / f"n{n_circles}.yaml",
    )
    assert verify.GEOMETRY_TOLERANCE == 1e-14
    centers, radii, _ = _circle_case(n_circles, 0.01)
    if constraint == "overlap":
        centers[0] = [0.1, 0.1]
        centers[1] = [0.12 - violation, 0.1]
    else:
        axis, side = constraint.split("_")
        coordinate = 0 if axis == "x" else 1
        centers[0][coordinate] = 0.01 - violation if side == "lower" else 0.99 + violation

    assert verify.validate_solution((centers, radii))[0] is accepted
    assert validate_packing(np.array(centers), np.array(radii)) is accepted
    objective = verify.compute_objective_value((centers, radii))
    if accepted:
        assert objective == pytest.approx(sum(radii))
    else:
        assert objective == 0.0

    # The released upstream protocol still permits violations up to 1e-12.
    with _upstream_env_module("examples.circle_packing.env", "examples/circle_packing/env.py") as upstream:
        assert upstream.validate_packing(np.array(centers), np.array(radii)) is True


def test_erdos_reward_gate_and_artifact_parity_against_upstream_env():
    case = _parity_cases()["erdos"]
    h_values = [0.5] * case["n_points"]
    success_output = (h_values, case["success_value"], case["n_points"])
    invalid_output = (h_values, case["invalid_value"], case["n_points"])

    with _upstream_env_module("examples.erdos_min_overlap.env", "examples/erdos_min_overlap/env.py") as upstream:
        evaluator = upstream.ErdosMinOverlapRewardEvaluator(problem_type=case["problem_type"])
        evaluator._mock_output = success_output
        upstream_result = evaluator.get_reward("", upstream.State(construction=h_values))

        verify = _load_module_with_config(
            "erdos_verify_parity",
            ROOT / "openevolve_adapted" / "examples" / "erdos_min_overlap" / "evaluators" / "verify.py",
            ROOT / "openevolve_adapted" / "examples" / "erdos_min_overlap" / "configs" / "erdos.yaml",
        )
        assert verify.validate_solution(success_output)[0] is True
        raw_score = verify.compute_objective_value(success_output)
        assert upstream_result["correctness"] == 1.0
        assert upstream_result["raw_score"] == pytest.approx(raw_score)
        assert upstream_result["reward"] == pytest.approx(verify.upstream_reward(raw_score))
        assert upstream_result["result_construction"] == h_values

        evaluator._mock_output = invalid_output
        invalid_upstream = evaluator.get_reward("", upstream.State(construction=h_values))
        assert invalid_upstream["correctness"] <= 0.0
        assert verify.validate_solution(invalid_output)[0] is False


def test_denoising_reward_gate_and_artifact_parity_against_upstream_env():
    case = _parity_cases()["denoising_pancreas"]
    with _upstream_env_module("examples.denoising.env", "examples/denoising/env.py") as upstream:
        evaluator = upstream.DenoisingRewardEvaluator(problem_type=case["problem_type"])
        evaluator._mock_output = case["success_output"]
        upstream_result = evaluator.get_reward("", upstream.State())

        verify = _load_module_with_config(
            "denoising_verify_parity",
            ROOT / "openevolve_adapted" / "examples" / "denoising" / "evaluators" / "verify.py",
            ROOT / "openevolve_adapted" / "examples" / "denoising" / "configs" / "pancreas.yaml",
        )
        assert verify.validate_solution(case["success_output"])[0] is True
        raw_score = verify.compute_objective_value(case["success_output"])
        assert upstream_result["correctness"] == 1.0
        assert upstream_result["raw_score"] == pytest.approx(raw_score)
        assert upstream_result["reward"] == pytest.approx(verify.upstream_reward(raw_score))
        assert upstream_result["result_construction"] == []

        evaluator._mock_output = case["invalid_output"]
        invalid_upstream = evaluator.get_reward("", upstream.State())
        assert invalid_upstream["correctness"] <= 0.0
        assert verify.validate_solution(case["invalid_output"])[0] is False


def test_denoising_objective_evaluator_emits_upstream_success_metrics():
    from openevolve.modular_utils.evaluation_controller import ObjectiveBasedProblemEvaluator

    case = _parity_cases()["denoising_pancreas"]
    verify = _load_module_with_config(
        "denoising_verify_success_schema",
        ROOT / "openevolve_adapted" / "examples" / "denoising" / "evaluators" / "verify.py",
        ROOT / "openevolve_adapted" / "examples" / "denoising" / "configs" / "pancreas.yaml",
    )
    evaluator = ObjectiveBasedProblemEvaluator(
        validate_func=verify.validate_solution,
        compute_objective_func=verify.compute_objective_value,
        maximize=False,
        reward_func=verify.upstream_reward,
        success_metric_func=verify.denoising_success_metrics,
    )

    combined_score, kwargs = evaluator.compute_objective_score(
        {"current_solution": {"data": case["success_output"]}}
    )

    mse, poisson = case["success_output"]
    baseline = verify.BASELINES["pancreas"]
    expected_mse_norm = (baseline["baseline_mse"] - mse) / (
        baseline["baseline_mse"] - baseline["perfect_mse"]
    )
    expected_poisson_norm = (baseline["baseline_poisson"] - poisson) / (
        baseline["baseline_poisson"] - baseline["perfect_poisson"]
    )
    # combined_score is a local ledger/ranking adapter; denoising currently
    # keeps it aligned with the upstream reward-facing reciprocal-MSE signal.
    assert combined_score == pytest.approx(verify.upstream_reward(mse))
    assert kwargs["raw_score"] == pytest.approx(mse)
    assert kwargs["reward"] == pytest.approx(1.0 / mse)
    assert kwargs["correctness"] == pytest.approx(1.0)
    assert kwargs["mse"] == pytest.approx(mse)
    assert kwargs["poisson"] == pytest.approx(poisson)
    assert kwargs["mse_normalized"] == pytest.approx(expected_mse_norm)
    assert kwargs["poisson_normalized"] == pytest.approx(expected_poisson_norm)


@pytest.mark.usefixtures("controller_backend")
def test_denoising_objective_error_schema_matches_upstream_failure_reward():
    from openevolve.modular_utils.evaluation_controller import (
        ObjectiveBasedProblemEvaluator,
        UniversalEvaluationController,
    )

    verify = _load_module_with_config(
        "denoising_verify_error_schema",
        ROOT / "openevolve_adapted" / "examples" / "denoising" / "evaluators" / "verify.py",
        ROOT / "openevolve_adapted" / "examples" / "denoising" / "configs" / "pancreas.yaml",
    )
    evaluator = ObjectiveBasedProblemEvaluator(
        validate_func=verify.validate_solution,
        compute_objective_func=verify.compute_objective_value,
        maximize=False,
        reward_func=verify.upstream_reward,
        error_metric_kwargs=verify.UPSTREAM_ERROR_METRIC_KWARGS,
    )
    controller = UniversalEvaluationController(evaluator, {"time_limit": 1})

    result = controller.create_error_result("validation_failed", "bad denoising output")

    assert result.metrics["reward"] == pytest.approx(0.0)
    assert result.metrics["raw_score"] is None
    assert result.metrics["correctness"] == pytest.approx(0.0)
    assert result.metrics["validity"] == pytest.approx(0.0)
    assert result.metrics["combined_score"] != 0.0


@pytest.mark.parametrize(
    "name,verify_path,config_path,solution,maximize",
    [
        (
            "circle_packing",
            ROOT / "openevolve_adapted" / "examples" / "circle_packing" / "evaluators" / "verify.py",
            ROOT / "openevolve_adapted" / "examples" / "circle_packing" / "configs" / "n26.yaml",
            lambda: _circle_case(26, 0.02)[:2],
            True,
        ),
        (
            "ac1",
            ROOT / "openevolve_adapted" / "examples" / "ac_inequalities" / "evaluators" / "verify.py",
            ROOT / "openevolve_adapted" / "examples" / "ac_inequalities" / "configs" / "ac1.yaml",
            lambda: _parity_cases()["ac1"]["success_output"],
            False,
        ),
        (
            "ac2",
            ROOT / "openevolve_adapted" / "examples" / "ac_inequalities" / "evaluators" / "verify.py",
            ROOT / "openevolve_adapted" / "examples" / "ac_inequalities" / "configs" / "ac2.yaml",
            lambda: _parity_cases()["ac2"]["success_output"],
            True,
        ),
        (
            "erdos",
            ROOT / "openevolve_adapted" / "examples" / "erdos_min_overlap" / "evaluators" / "verify.py",
            ROOT / "openevolve_adapted" / "examples" / "erdos_min_overlap" / "configs" / "erdos.yaml",
            lambda: ([0.5] * _parity_cases()["erdos"]["n_points"], _parity_cases()["erdos"]["success_value"], _parity_cases()["erdos"]["n_points"]),
            False,
        ),
        (
            "denoising",
            ROOT / "openevolve_adapted" / "examples" / "denoising" / "evaluators" / "verify.py",
            ROOT / "openevolve_adapted" / "examples" / "denoising" / "configs" / "pancreas.yaml",
            lambda: _parity_cases()["denoising_pancreas"]["success_output"],
            False,
        ),
    ],
)
def test_objective_based_evaluators_emit_success_correctness(name, verify_path, config_path, solution, maximize):
    from openevolve.modular_utils.evaluation_controller import ObjectiveBasedProblemEvaluator

    verify = _load_module_with_config(f"{name}_verify_objective_correctness", verify_path, config_path)
    evaluator = ObjectiveBasedProblemEvaluator(
        validate_func=verify.validate_solution,
        compute_objective_func=verify.compute_objective_value,
        maximize=maximize,
        reward_func=getattr(verify, "upstream_reward", None),
    )
    combined_score, kwargs = evaluator.compute_objective_score(
        {"current_solution": {"data": solution()}}
    )

    assert isinstance(combined_score, float)
    assert kwargs["correctness"] == 1.0
    assert kwargs["raw_score"] == pytest.approx(kwargs["objective_value"])


@pytest.mark.parametrize(
    "name,verify_path,config_path,solution,maximize",
    [
        (
            "circle_packing",
            ROOT / "openevolve_adapted" / "examples" / "circle_packing" / "evaluators" / "verify.py",
            ROOT / "openevolve_adapted" / "examples" / "circle_packing" / "configs" / "n26.yaml",
            lambda: _circle_case(26, 0.2)[:2],
            True,
        ),
        (
            "ac1",
            ROOT / "openevolve_adapted" / "examples" / "ac_inequalities" / "evaluators" / "verify.py",
            ROOT / "openevolve_adapted" / "examples" / "ac_inequalities" / "configs" / "ac1.yaml",
            lambda: _parity_cases()["ac1"]["invalid_output"],
            False,
        ),
        (
            "ac2",
            ROOT / "openevolve_adapted" / "examples" / "ac_inequalities" / "evaluators" / "verify.py",
            ROOT / "openevolve_adapted" / "examples" / "ac_inequalities" / "configs" / "ac2.yaml",
            lambda: _parity_cases()["ac2"]["invalid_output"],
            True,
        ),
        (
            "erdos",
            ROOT / "openevolve_adapted" / "examples" / "erdos_min_overlap" / "evaluators" / "verify.py",
            ROOT / "openevolve_adapted" / "examples" / "erdos_min_overlap" / "configs" / "erdos.yaml",
            lambda: ([0.5] * _parity_cases()["erdos"]["n_points"], _parity_cases()["erdos"]["invalid_value"], _parity_cases()["erdos"]["n_points"]),
            False,
        ),
        (
            "denoising",
            ROOT / "openevolve_adapted" / "examples" / "denoising" / "evaluators" / "verify.py",
            ROOT / "openevolve_adapted" / "examples" / "denoising" / "configs" / "pancreas.yaml",
            lambda: _parity_cases()["denoising_pancreas"]["invalid_output"],
            False,
        ),
    ],
)
@pytest.mark.usefixtures("controller_backend")
def test_objective_based_evaluators_emit_error_correctness(name, verify_path, config_path, solution, maximize):
    from openevolve.modular_utils.evaluation_controller import (
        ObjectiveBasedProblemEvaluator,
        UniversalEvaluationController,
    )

    verify = _load_module_with_config(f"{name}_verify_objective_error_correctness", verify_path, config_path)
    evaluator = ObjectiveBasedProblemEvaluator(
        validate_func=verify.validate_solution,
        compute_objective_func=verify.compute_objective_value,
        maximize=maximize,
        reward_func=getattr(verify, "upstream_reward", None),
        error_metric_kwargs={"correctness": 0.0, "reward": 0.0, "raw_score": 0.0},
    )
    controller = UniversalEvaluationController(evaluator, {"time_limit": 1})

    with pytest.raises(ValueError):
        evaluator.compute_objective_score({"current_solution": {"data": solution()}})
    result = controller.create_error_result("validation_failed", "bad")

    assert result.metrics["correctness"] == 0.0
    assert result.metrics["reward"] == pytest.approx(0.0)
    assert result.metrics["raw_score"] == pytest.approx(0.0)


@pytest.mark.usefixtures("controller_backend")
def test_objective_based_controller_evaluate_invalid_path_emits_correctness(monkeypatch, tmp_path):
    from openevolve.modular_utils.evaluation_controller import (
        ObjectiveBasedProblemEvaluator,
        UniversalEvaluationController,
    )
    from openevolve.modular_utils.execution_result import ExecutionResult

    verify = _load_module_with_config(
        "circle_verify_controller_evaluate_error_correctness",
        ROOT / "openevolve_adapted" / "examples" / "circle_packing" / "evaluators" / "verify.py",
        ROOT / "openevolve_adapted" / "examples" / "circle_packing" / "configs" / "n26.yaml",
    )
    evaluator = ObjectiveBasedProblemEvaluator(
        validate_func=verify.validate_solution,
        compute_objective_func=verify.compute_objective_value,
        maximize=True,
        reward_func=getattr(verify, "upstream_reward", None),
        error_metric_kwargs={"correctness": 0.0, "reward": 0.0, "raw_score": 0.0},
    )
    controller = UniversalEvaluationController(evaluator, {"time_limit": 1})
    controller.execution_backend = SimpleNamespace(
        run_program=lambda **_kwargs: ExecutionResult(
            success=True,
            exit_code=0,
            stdout="ok",
            stderr="",
            runtime_seconds=0.01,
            timeout_occurred=False,
        )
    )
    config_path = ROOT / "openevolve_adapted" / "examples" / "circle_packing" / "configs" / "n26.yaml"
    problem_type = verify.PROBLEM_CONFIG["problem_type"]
    sanitized_type = problem_type.lower().replace("(", "").replace(")", "").replace(",", "_").replace(" ", "_")
    search_dir = tmp_path / f"{sanitized_type}_search_data"
    search_dir.mkdir()
    (search_dir / "search_info.json").write_text(
        json.dumps({"current_solution": {"data": _circle_case(26, 0.2)[:2]}}),
        encoding="utf-8",
    )
    monkeypatch.setenv("OPENEVOLVE_CONFIG_PATH", str(config_path))

    result = controller.evaluate(str(tmp_path / "program.py"), temp_dir=str(tmp_path))

    assert result.metrics["validity"] == 0.0
    assert result.metrics["correctness"] == 0.0
    assert result.metrics["reward"] == pytest.approx(0.0)
    assert result.metrics["raw_score"] == pytest.approx(0.0)


@pytest.mark.usefixtures("controller_backend")
def test_objective_based_controller_catch_all_preserves_canonical_error_schema(tmp_path):
    from openevolve.modular_utils.evaluation_controller import (
        ObjectiveBasedProblemEvaluator,
        UniversalEvaluationController,
    )

    evaluator = ObjectiveBasedProblemEvaluator(
        validate_func=lambda data: (True, ""),
        compute_objective_func=lambda data: 1.0,
        error_metric_kwargs={"correctness": 0.0, "reward": 0.0, "raw_score": 0.0},
    )
    controller = UniversalEvaluationController(evaluator, {})

    result = controller.evaluate(str(tmp_path / "missing_program.py"), temp_dir=str(tmp_path))

    assert result.metrics["correctness"] == pytest.approx(0.0)
    assert result.metrics["reward"] == pytest.approx(0.0)
    assert result.metrics["raw_score"] == pytest.approx(0.0)
    assert result.artifacts["error_type"] == "execution_failed"


@pytest.mark.usefixtures("controller_backend")
def test_objective_based_error_result_defaults_correctness_but_preserves_override():
    from openevolve.modular_utils.evaluation_controller import (
        ObjectiveBasedProblemEvaluator,
        UniversalEvaluationController,
    )

    evaluator = ObjectiveBasedProblemEvaluator(
        validate_func=lambda data: (True, ""),
        compute_objective_func=lambda data: 1.0,
    )
    controller = UniversalEvaluationController(evaluator, {"time_limit": 1})

    default_result = controller.create_error_result("validation_failed", "bad")
    assert default_result.metrics["correctness"] == 0.0
    assert "reward" not in default_result.metrics
    assert "raw_score" not in default_result.metrics

    override_result = controller.create_error_result(
        "validation_failed",
        "partial",
        correctness=0.5,
    )
    assert override_result.metrics["correctness"] == 0.5

    configured = ObjectiveBasedProblemEvaluator(
        validate_func=lambda data: (True, ""),
        compute_objective_func=lambda data: 1.0,
        error_metric_kwargs={"reward": 0.0, "raw_score": 0.0, "correctness": 0.0},
    )
    configured_controller = UniversalEvaluationController(configured, {"time_limit": 1})
    configured_result = configured_controller.create_error_result(
        "validation_failed",
        "explicit override",
        reward=2.5,
    )
    assert configured_result.metrics["reward"] == pytest.approx(2.5)
    assert configured_result.metrics["raw_score"] == pytest.approx(0.0)
    assert configured_result.metrics["correctness"] == pytest.approx(0.0)


def test_ahc_reward_gate_and_artifact_parity_against_upstream_env(monkeypatch, tmp_path):
    case = _parity_cases()["ahc039"]
    program_path = tmp_path / "program.cpp"
    program_path.write_text("int main() { return 0; }\n", encoding="utf-8")

    with _upstream_env_module("examples.ahc.env", "examples/ahc/env.py") as upstream:
        evaluator = upstream.AhcRewardEvaluator(problem_type=case["problem_type"], log_dir=str(tmp_path))

        def _case_result(verdict, score):
            return SimpleNamespace(judge_result=verdict, absolute_score=score)

        upstream.run_ale_bench_task = lambda *args, **kwargs: {
            "case_results": [_case_result(_JudgeResult.ACCEPTED, score) for score in case["success_scores"]]
        }
        upstream_result = evaluator.get_reward("int main() { return 0; }", upstream.State())

        local = _load_module_with_config(
            "ahc_evaluator_parity",
            ROOT / "openevolve_adapted" / "examples" / "ahc" / "evaluators" / "evaluator_modular.py",
            ROOT / "openevolve_adapted" / "examples" / "ahc" / "configs" / "ahc039.yaml",
        )
        monkeypatch.delenv("AHC_PYTHON", raising=False)
        monkeypatch.setattr(local, "_cache_error", lambda problem_id: None)
        monkeypatch.setattr(
            local,
            "_run_ale_bench_task",
            lambda *args, **kwargs: {
                "case_results": [
                    _case_result(SimpleNamespace(value="ACCEPTED"), score) for score in case["success_scores"]
                ]
            },
        )
        local_result = local.evaluate(str(program_path), str(tmp_path))

        assert upstream_result["correctness"] == local_result.metrics["correctness"] == 1.0
        assert upstream_result["raw_score"] == pytest.approx(local_result.metrics["raw_score"])
        assert upstream_result["reward"] == pytest.approx(local_result.metrics["reward"])
        assert upstream_result["result_construction"] == []

        upstream.run_ale_bench_task = lambda *args, **kwargs: {
            "case_results": [
                _case_result(_JudgeResult.ACCEPTED, case["invalid_scores"][0]),
                _case_result(_JudgeResult.WRONG_ANSWER, case["invalid_scores"][1]),
            ]
        }
        invalid_upstream = evaluator.get_reward("int main() { return 0; }", upstream.State())
        monkeypatch.setattr(
            local,
            "_run_ale_bench_task",
            lambda *args, **kwargs: {
                "case_results": [
                    _case_result(SimpleNamespace(value="ACCEPTED"), case["invalid_scores"][0]),
                    _case_result(SimpleNamespace(value="WRONG_ANSWER"), case["invalid_scores"][1]),
                ]
            },
        )
        invalid_local = local.evaluate(str(program_path), str(tmp_path))
        assert invalid_upstream["correctness"] == invalid_local.metrics["correctness"] == 0.0
        assert invalid_upstream["raw_score"] == pytest.approx(invalid_local.metrics["raw_score"])
        assert invalid_upstream["reward"] == pytest.approx(invalid_local.metrics["reward"])


def test_gpu_reward_gate_and_artifact_parity_against_upstream_env(monkeypatch, tmp_path):
    monkeypatch.setenv("TT_GPU_VERIFIER_BACKEND", "modal")
    case = _parity_cases()["gpu_trimul"]
    valid_code = "import triton\n@triton.jit\ndef kernel(x):\n    return x\n"
    program_path = tmp_path / "program.py"
    program_path.write_text(valid_code, encoding="utf-8")
    dummy_result = SimpleNamespace(
        success=True,
        error="",
        runs={
            "test": SimpleNamespace(run=SimpleNamespace(success=True, passed=True, stderr="")),
            "leaderboard": SimpleNamespace(run=SimpleNamespace(result={"benchmark-count": 1})),
        },
    )
    dummy_task = SimpleNamespace(ranking_by=SimpleNamespace(value="mean"))

    with _upstream_env_module("examples.gpu_mode.env", "examples/gpu_mode/env.py") as upstream:
        evaluator = upstream.GpuModeRewardEvaluator(problem_type=case["problem_type"])

        async def _fake_run_on_modal(**kwargs):
            return dummy_result, dummy_task

        upstream.run_on_modal = _fake_run_on_modal
        upstream.compute_score = lambda result, task, submission_id=-1: case["score_seconds"]
        upstream_result = evaluator.get_reward(valid_code, upstream.State())

        local = _load_module_with_config(
            "gpu_evaluator_parity",
            ROOT / "openevolve_adapted" / "examples" / "gpu_mode" / "evaluators" / "evaluator_modular.py",
            ROOT / "openevolve_adapted" / "examples" / "gpu_mode" / "configs" / "trimul.yaml",
        )
        local.PROBLEM_CONFIG["variables"]["GPU_VERIFIER_TARGET"] = "h100_compat"

        def _fake_private_loop(coro):
            coro.close()
            return dummy_result, dummy_task, case["score_scale"]

        monkeypatch.setattr(local, "_run_in_private_loop", _fake_private_loop)
        monkeypatch.setattr(local, "_compute_score", lambda result, task: case["score_seconds"])
        local_result = local.evaluate(str(program_path), str(tmp_path))

        assert upstream_result["correctness"] == local_result.metrics["correctness"] == 1.0
        assert upstream_result["raw_score"] == pytest.approx(local_result.metrics["raw_score"])
        assert upstream_result["reward"] == pytest.approx(local_result.metrics["reward"])
        assert upstream_result["result_construction"] == []

        invalid_upstream = evaluator.get_reward(case["invalid_program"], upstream.State())
        invalid_program = tmp_path / "invalid.py"
        invalid_program.write_text(case["invalid_program"], encoding="utf-8")
        invalid_local = local.evaluate(str(invalid_program), str(tmp_path))
        assert invalid_upstream["correctness"] <= 0.0
        assert invalid_local.metrics["correctness"] <= 0.0
        # Upstream gpu_mode env entries carry a failure sentinel, while the
        # training/audit metrics layer maps correctness<=0 raw_score to None.
        assert invalid_upstream["raw_score"] == pytest.approx(-1_000_000.0)
        assert invalid_local.metrics["raw_score"] is None
        assert invalid_local.metrics["reward"] == pytest.approx(0.0)


def test_ac2_verify_matches_reference_formula_on_valid_inputs():
    verify = _load_module_with_config(
        "second_autocorr_verify",
        ROOT / "openevolve_adapted" / "examples" / "ac_inequalities" / "evaluators" / "verify.py",
        ROOT / "openevolve_adapted" / "examples" / "ac_inequalities" / "configs" / "ac2.yaml",
    )

    samples = [
        [0.1, 0.2, 0.3, 0.4],
        [0.5, 0.1, 0.8, 0.6, 0.2],
        [0.25] * 12,
    ]
    for sample in samples:
        assert verify.validate_solution(sample)[0] is True
        assert verify.compute_objective_value(sample) == pytest.approx(_reference_ac2(sample), rel=1e-9)


def test_ac2_boundary_cases_are_compatible():
    verify = _load_module_with_config(
        "second_autocorr_verify_boundary",
        ROOT / "openevolve_adapted" / "examples" / "ac_inequalities" / "evaluators" / "verify.py",
        ROOT / "openevolve_adapted" / "examples" / "ac_inequalities" / "configs" / "ac2.yaml",
    )

    # Upstream AC2 soft-clip: negatives become 0, large values clipped to 1000.
    # These inputs now pass validation (their sanitized sum exceeds the 0.01 floor).
    assert verify.validate_solution([-0.1, 0.2, 0.3])[0] is True
    assert verify.validate_solution([1e11, 0.2, 0.3])[0] is True
    # Near-zero sum after max(0, .) now raises upstream-compatible ValueError.
    with pytest.raises(ValueError):
        verify.compute_objective_value([1e-12, 1e-12, 1e-12])


def test_circle_packing_configs_have_expected_targets():
    for filename, n_circles, target in [("n26.yaml", 26, 2.636), ("n32.yaml", 32, 2.940)]:
        cfg_path = ROOT / "openevolve_adapted" / "examples" / "circle_packing" / "configs" / filename
        data = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
        assert data["variables"]["core_parameters"]["n_circles"] == n_circles
        assert data["variables"]["core_parameters"]["target_value"] == pytest.approx(target)


def test_database_config_round_trips_disable_population_pruning():
    cfg = Config.from_dict({"database": {"disable_population_pruning": True, "migration_enabled": False}})
    assert cfg.database.disable_population_pruning is True
    assert cfg.database.migration_enabled is False
    assert cfg.to_dict()["database"]["disable_population_pruning"] is True
    assert cfg.to_dict()["database"]["migration_enabled"] is False


def test_erdos_config_disables_database_migration():
    cfg_path = ROOT / "openevolve_adapted" / "examples" / "erdos_min_overlap" / "configs" / "erdos.yaml"
    cfg = Config.from_yaml(cfg_path)
    assert cfg.database.migration_enabled is False
    assert cfg.database.num_islands == 10


def test_official_canonical_configs_resolve_to_migration_disabled_task_configs():
    for canonical_path in _official_configs():
        canonical = yaml.safe_load(canonical_path.read_text(encoding="utf-8"))
        task_config_path = ROOT / canonical["TASK_CONFIG_PATH"]

        cfg = Config.from_yaml(task_config_path)
        assert cfg.database.migration_enabled is False, canonical_path


def test_circle_packing_configs_enable_ledger_only_database():
    for filename in ["n26.yaml", "n32.yaml"]:
        cfg_path = ROOT / "openevolve_adapted" / "examples" / "circle_packing" / "configs" / filename
        cfg = Config.from_yaml(cfg_path)
        assert cfg.database.disable_population_pruning is True
        assert cfg.database.population_size >= 50000
        assert cfg.database.quality_filter_enabled is False
        # Archive bookkeeping is not the missing-parent source; do not expand its cap.
        assert cfg.database.archive_size == 1000


def _db_program(program_id: str, score: float) -> Program:
    return Program(
        id=program_id,
        code=f"def candidate():\n    return {score}\n",
        language="python",
        metrics={"combined_score": score},
    )


def test_program_database_pruning_default_behavior_is_unchanged():
    db = ProgramDatabase(DatabaseConfig(population_size=2, archive_size=2, num_islands=1))
    for idx in range(3):
        db.add(_db_program(f"p{idx}", float(idx)), iteration=idx)

    assert len(db.programs) == 2
    assert "p0" not in db.programs


def test_program_database_ledger_only_keeps_all_programs_over_capacity():
    db = ProgramDatabase(
        DatabaseConfig(
            population_size=2,
            archive_size=1,
            num_islands=1,
            disable_population_pruning=True,
            quality_filter_enabled=True,
        )
    )
    for idx in range(5):
        db.add(_db_program(f"p{idx}", -float(idx)), iteration=idx)

    assert len(db.programs) == 5
    assert set(db.programs) == {f"p{idx}" for idx in range(5)}
    # Archive may evict archive entries, but must not delete ledger programs.
    assert len(db.archive) <= db.config.archive_size


def test_program_database_ledger_only_temp_update_bypasses_quality_filter():
    db = ProgramDatabase(
        DatabaseConfig(
            population_size=1,
            archive_size=1,
            num_islands=1,
            disable_population_pruning=True,
            quality_filter_enabled=True,
        )
    )
    db.add(_db_program("seed", 100.0), iteration=0)
    db.add_temp(_db_program("low-score-child", -100.0), iteration=1)

    stats = db.update_database_from_temp(verbose=False)

    assert stats["added"] == 1
    assert stats["filtered_quality"] == 0
    assert "low-score-child" in db.programs


def test_program_database_migration_can_be_disabled():
    db = ProgramDatabase(
        DatabaseConfig(
            population_size=20,
            archive_size=5,
            num_islands=3,
            migration_enabled=False,
            migration_interval=1,
            migration_rate=1.0,
        )
    )
    db.add(_db_program("source", 1.0), iteration=0, target_island=0)
    db.island_generations = [1, 0, 0]

    assert db.should_migrate() is False
    db.migrate_programs()
    assert sorted(pid for pid in db.programs if "_migrant_" in pid) == []


def test_program_database_zero_migration_rate_disables_max_one_fallback():
    db = ProgramDatabase(
        DatabaseConfig(
            population_size=20,
            archive_size=5,
            num_islands=3,
            migration_interval=1,
            migration_rate=0.0,
        )
    )
    db.add(_db_program("source", 1.0), iteration=0, target_island=0)
    db.island_generations = [1, 0, 0]

    assert db.should_migrate() is False
    db.migrate_programs()
    assert sorted(pid for pid in db.programs if "_migrant_" in pid) == []


def test_program_database_migration_skips_migrant_sources():
    db = ProgramDatabase(
        DatabaseConfig(
            population_size=20,
            archive_size=5,
            num_islands=3,
            migration_interval=1,
            migration_rate=1.0,
        )
    )
    migrant = _db_program("already_migrant", 1.0)
    migrant.metadata["migrant"] = True
    db.add(migrant, iteration=0, target_island=0)
    db.island_generations = [1, 0, 0]

    assert db.should_migrate() is True
    db.migrate_programs()
    assert sorted(pid for pid in db.programs if "_migrant_" in pid) == []
    assert db.last_migration_generation == 1


def test_program_database_ledger_only_reinit_is_forbidden():
    db = ProgramDatabase(
        DatabaseConfig(
            population_size=10,
            archive_size=2,
            num_islands=1,
            disable_population_pruning=True,
        )
    )
    db.add(_db_program("best", 10.0), iteration=0)
    db.add(_db_program("near-best", 9.5), iteration=1)
    db.reinit_ratio = 0.9

    async def _unused_initialize():
        raise AssertionError("ledger-only reinit must fail before initialize_func is called")

    with pytest.raises(RuntimeError, match="ledger-only mode forbids database reinitialization"):
        asyncio.run(db.database_reinit_async(_unused_initialize, "unused.py", current_step=10, verbose=False))


def test_program_database_ledger_only_watchdog_detects_deleted_program_ids():
    db = ProgramDatabase(
        DatabaseConfig(
            population_size=10,
            archive_size=2,
            num_islands=1,
            disable_population_pruning=True,
        )
    )
    db.add(_db_program("p0", 0.0), iteration=0)
    db.add(_db_program("p1", 1.0), iteration=1)

    del db.programs["p0"]

    with pytest.raises(RuntimeError, match="missing program ids"):
        db._assert_ledger_only_programs_monotonic("test")


def test_program_database_program_deletion_paths_are_audited():
    source_path = ROOT / "openevolve_adapted" / "openevolve" / "database.py"
    tree = ast.parse(source_path.read_text(encoding="utf-8"))
    stack: list[str] = []
    delete_paths: list[tuple[str, str]] = []
    quality_callers: list[str] = []

    class _Visitor(ast.NodeVisitor):
        def visit_FunctionDef(self, node: ast.FunctionDef):
            stack.append(node.name)
            self.generic_visit(node)
            stack.pop()

        def visit_AsyncFunctionDef(self, node: ast.AsyncFunctionDef):
            stack.append(node.name)
            self.generic_visit(node)
            stack.pop()

        def visit_Delete(self, node: ast.Delete):
            for target in node.targets:
                if (
                    isinstance(target, ast.Subscript)
                    and isinstance(target.value, ast.Attribute)
                    and target.value.attr == "programs"
                    and isinstance(target.value.value, ast.Name)
                    and target.value.value.id == "self"
                ):
                    delete_paths.append((stack[-1], "del self.programs[...]"))
            self.generic_visit(node)

        def visit_Call(self, node: ast.Call):
            func = node.func
            if (
                isinstance(func, ast.Attribute)
                and isinstance(func.value, ast.Attribute)
                and isinstance(func.value.value, ast.Name)
                and func.value.value.id == "self"
                and func.value.attr == "programs"
                and func.attr in {"clear", "pop"}
            ):
                delete_paths.append((stack[-1], f"self.programs.{func.attr}"))
            if isinstance(func, ast.Attribute) and func.attr == "_should_filter_by_quality":
                quality_callers.append(stack[-1])
            self.generic_visit(node)

    _Visitor().visit(tree)

    assert delete_paths == [
        ("_enforce_population_limit", "del self.programs[...]"),
        ("_clear_database", "self.programs.clear"),
    ]
    assert quality_callers == ["update_database_from_temp"]


def test_erdos_baseline_is_valid():
    initial_program = _load_module(
        "erdos_initial_program",
        ROOT / "openevolve_adapted" / "examples" / "erdos_min_overlap" / "initial_programs" / "initial_program.py",
    )
    verify = _load_module(
        "erdos_verify",
        ROOT / "openevolve_adapted" / "examples" / "erdos_min_overlap" / "evaluators" / "verify.py",
    )

    result = initial_program.run(seed=42)
    is_valid, _ = verify.validate_solution(result)
    assert is_valid is True
    assert np.isfinite(verify.compute_objective_value(result))


def test_denoising_verify_enforces_poisson_constraint():
    verify = _load_module(
        "denoising_verify",
        ROOT / "openevolve_adapted" / "examples" / "denoising" / "evaluators" / "verify.py",
    )

    assert verify.validate_solution((0.2316, 0.0370))[0] is True
    assert verify.validate_solution((0.2316, 0.257575))[0] is False


def test_ahc_evaluator_reports_cache_error(tmp_path):
    evaluator = _load_module_with_config(
        "ahc_evaluator",
        ROOT / "openevolve_adapted" / "examples" / "ahc" / "evaluators" / "evaluator_modular.py",
        ROOT / "openevolve_adapted" / "examples" / "ahc" / "configs" / "ahc039.yaml",
    )
    program_path = tmp_path / "program.py"
    program_path.write_text("int main() { return 0; }\n", encoding="utf-8")

    old_cache = os.environ.get("ALE_BENCH_CACHE")
    os.environ["ALE_BENCH_CACHE"] = str(tmp_path / "missing_cache")
    try:
        result = evaluator.evaluate(str(program_path), str(tmp_path))
    finally:
        if old_cache is None:
            os.environ.pop("ALE_BENCH_CACHE", None)
        else:
            os.environ["ALE_BENCH_CACHE"] = old_cache

    assert result.metrics["validity"] == 0.0
    assert "get_cache.sh" in result.artifacts["error"]


def test_ahc_evaluator_uses_mocked_external_runner(monkeypatch, tmp_path):
    evaluator = _load_module_with_config(
        "ahc_evaluator_mock",
        ROOT / "openevolve_adapted" / "examples" / "ahc" / "evaluators" / "evaluator_modular.py",
        ROOT / "openevolve_adapted" / "examples" / "ahc" / "configs" / "ahc039.yaml",
    )
    program_path = tmp_path / "program.py"
    program_path.write_text("int main() { return 0; }\n", encoding="utf-8")

    monkeypatch.delenv("AHC_PYTHON", raising=False)
    monkeypatch.setattr(evaluator, "_cache_error", lambda problem_id: None)
    monkeypatch.setattr(
        evaluator,
        "_run_ale_bench_task",
        lambda *args, **kwargs: {
            "case_results": [
                SimpleNamespace(judge_result=SimpleNamespace(value="ACCEPTED"), absolute_score=3000.0),
                SimpleNamespace(judge_result=SimpleNamespace(value="PARTIALLY_ACCEPTED"), absolute_score=5000.0),
            ]
        },
    )

    result = evaluator.evaluate(str(program_path), str(tmp_path))

    assert result.metrics["validity"] == 1.0
    assert result.metrics["raw_score"] == pytest.approx(4000.0)
    assert result.metrics["combined_score"] == pytest.approx(4000.0)
    assert result.metrics["accepted_fraction"] == pytest.approx(0.5)
    assert result.metrics["correctness"] == 0.0
    assert result.metrics["reward"] == pytest.approx(4000.0 / 1500.0)
    assert result.metrics["ahc_ale_bench_executed"] is True


def test_ahc_evaluator_worker_failure_maps_to_error(monkeypatch, tmp_path):
    evaluator = _load_module_with_config(
        "ahc_evaluator_worker_failure",
        ROOT / "openevolve_adapted" / "examples" / "ahc" / "evaluators" / "evaluator_modular.py",
        ROOT / "openevolve_adapted" / "examples" / "ahc" / "configs" / "ahc039.yaml",
    )
    program_path = tmp_path / "program.cpp"
    program_path.write_text("int main() { return 0; }\n", encoding="utf-8")

    monkeypatch.setenv("AHC_PYTHON", sys.executable)
    monkeypatch.setenv("AHC_GXX12_SHIM_DIR", str(tmp_path / "shim"))
    monkeypatch.setattr(evaluator, "_cache_error", lambda problem_id: None)

    def fake_ensure_gpp12_shim():
        shim_dir = tmp_path / "shim"
        shim_dir.mkdir(parents=True, exist_ok=True)
        shim = shim_dir / "g++-12"
        shim.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
        shim.chmod(0o755)
        return shim_dir

    monkeypatch.setattr(evaluator, "ensure_gpp12_shim", fake_ensure_gpp12_shim)

    class Completed:
        returncode = 1
        stderr = "worker stderr"
        stdout = ""

    def fake_run(cmd, *, capture_output, env, text, timeout, check):
        assert capture_output is True
        assert text is True
        assert check is False
        assert str(ROOT) in env["PYTHONPATH"]
        assert env["PATH"].split(os.pathsep)[0] == str(tmp_path / "shim")
        output_json = Path(cmd[cmd.index("--output-json") + 1])
        output_json.write_text(
            json.dumps({"ok": False, "error": "worker failed", "metrics": {}, "artifacts": {}}),
            encoding="utf-8",
        )
        return Completed()

    monkeypatch.setattr(evaluator.subprocess, "run", fake_run)

    result = evaluator.evaluate(str(program_path), str(tmp_path))

    assert result.metrics["validity"] == 0.0
    assert result.metrics["reward"] == pytest.approx(0.0)
    assert "ahc_ale_bench_executed" not in result.metrics
    assert "worker failed" in result.artifacts["error"]
    assert result.artifacts["program_length"] == str(len("int main() { return 0; }\n"))
    assert result.artifacts["contains_main"] == "True"
    assert result.artifacts["first_line"] == "int main() { return 0; }"
    assert result.artifacts["last_line"] == "int main() { return 0; }"
    assert "program_sha256" in result.artifacts
    assert list(tmp_path.glob("ahc_worker_result_*.json")) == []
    assert (tmp_path / "shim" / "g++-12").exists()


def test_gpu_mode_evaluator_uses_mocked_modal_runner(monkeypatch, tmp_path):
    monkeypatch.setenv("TT_GPU_VERIFIER_BACKEND", "modal")
    evaluator = _load_module_with_config(
        "gpu_evaluator_mock",
        ROOT / "openevolve_adapted" / "examples" / "gpu_mode" / "evaluators" / "evaluator_modular.py",
        ROOT / "openevolve_adapted" / "examples" / "gpu_mode" / "configs" / "trimul.yaml",
    )
    evaluator.PROBLEM_CONFIG["variables"]["GPU_VERIFIER_TARGET"] = "h100_compat"
    program_path = tmp_path / "program.py"
    program_path.write_text(
        "import triton\nimport triton.language as tl\n@triton.jit\ndef k(x_ptr, y_ptr, n, BLOCK: tl.constexpr):\n    pass\n",
        encoding="utf-8",
    )

    dummy_result = SimpleNamespace(
        success=True,
        error="",
        runs={
            "test": SimpleNamespace(run=SimpleNamespace(success=True, passed=True, stderr="")),
            "leaderboard": SimpleNamespace(run=SimpleNamespace(result={"benchmark-count": 1, "benchmark.0.mean": 1_230_000.0})),
        },
    )
    dummy_task = SimpleNamespace(ranking_by=SimpleNamespace(value="mean"))
    def _fake_private_loop(coro):
        coro.close()
        return dummy_result, dummy_task, 1500.0

    monkeypatch.setattr(evaluator, "_run_in_private_loop", _fake_private_loop)

    result = evaluator.evaluate(str(program_path), str(tmp_path))

    assert result.metrics["validity"] == 1.0
    assert result.metrics["raw_score"] == pytest.approx(1230.0)
    assert result.metrics["combined_score"] == pytest.approx(-1230.0)


def test_gpu_mode_evaluator_rejects_missing_triton_kernel(tmp_path):
    evaluator = _load_module_with_config(
        "gpu_evaluator_missing_kernel",
        ROOT / "openevolve_adapted" / "examples" / "gpu_mode" / "evaluators" / "evaluator_modular.py",
        ROOT / "openevolve_adapted" / "examples" / "gpu_mode" / "configs" / "trimul.yaml",
    )
    program_path = tmp_path / "program.py"
    program_path.write_text("def custom_kernel(data):\n    return data\n", encoding="utf-8")

    result = evaluator.evaluate(str(program_path), str(tmp_path))
    assert result.metrics["validity"] == 0.0
    assert result.metrics["reward"] == 0.0
    assert result.metrics["raw_score"] is None
    assert result.metrics["correctness"] == 0.0
    assert result.metrics["combined_score"] < -1e10
    assert "@triton.jit" in result.artifacts["error"]
    expected_code = "def custom_kernel(data):\n    return data\n"
    assert result.artifacts["program_length"] == str(len(expected_code))
    assert result.artifacts["program_sha256"] == hashlib.sha256(expected_code.encode("utf-8")).hexdigest()
    assert result.artifacts["code_has_triton_jit"] == "False"
    assert "def custom_kernel" in result.artifacts["code_snippet"]


def test_gpu_mode_evaluator_local_backend_requires_declared_cuda(monkeypatch, tmp_path):
    monkeypatch.delenv("TT_GPU_VERIFIER_BACKEND", raising=False)
    monkeypatch.setenv("TT_GPU_VERIFIER_TARGET", "h200_local")
    monkeypatch.delenv("TT_GPU_VERIFIER_CUDA_VISIBLE_DEVICES", raising=False)
    monkeypatch.delenv("TT_GPU_VERIFIER_ALLOW_SHARED_CUDA", raising=False)
    monkeypatch.delenv("TT_GPU_MODAL_PREFLIGHT", raising=False)
    evaluator = _load_module_with_config(
        "gpu_evaluator_local_requires_cuda",
        ROOT / "openevolve_adapted" / "examples" / "gpu_mode" / "evaluators" / "evaluator_modular.py",
        ROOT / "openevolve_adapted" / "examples" / "gpu_mode" / "configs" / "trimul.yaml",
    )
    program_path = tmp_path / "program.py"
    program_path.write_text("@triton.jit\ndef k():\n    pass\n", encoding="utf-8")

    with pytest.raises(ValueError, match="TT_GPU_VERIFIER_CUDA_VISIBLE_DEVICES"):
        evaluator.evaluate(str(program_path), str(tmp_path))


def test_gpu_mode_evaluator_local_backend_passes_declared_cuda_to_worker(monkeypatch, tmp_path):
    monkeypatch.setenv("TT_GPU_VERIFIER_BACKEND", "local_hpc")
    monkeypatch.setenv("TT_GPU_VERIFIER_TARGET", "h200_local")
    monkeypatch.setenv("TT_GPU_VERIFIER_CUDA_VISIBLE_DEVICES", "2")
    monkeypatch.setenv("TT_GPU_LOCAL_WORKER_TIMEOUT_SECONDS", "540")
    monkeypatch.delenv("TT_GPU_MODAL_PREFLIGHT", raising=False)
    evaluator = _load_module_with_config(
        "gpu_evaluator_local_worker",
        ROOT / "openevolve_adapted" / "examples" / "gpu_mode" / "evaluators" / "evaluator_modular.py",
        ROOT / "openevolve_adapted" / "examples" / "gpu_mode" / "configs" / "trimul.yaml",
    )
    program_path = tmp_path / "program.py"
    code = "@triton.jit\ndef k():\n    pass\n"
    program_path.write_text(code, encoding="utf-8")
    calls = []

    def _fake_local(
        code_arg,
        problem_type,
        *,
        cuda_visible_devices=None,
        timeout_seconds=1200,
        target_id=None,
        gpu_target_source=None,
        **kwargs,
    ):
        calls.append((code_arg, problem_type, cuda_visible_devices, timeout_seconds, target_id, gpu_target_source))
        return {
            "status": "success",
            "message": "ok",
            "details": {},
            "environment": {
                "verifier_backend": "local_hpc",
                "actual_gpu_type": "NVIDIA H200",
                "expected_gpu_type": "H200",
                "gpu_type_match": True,
                "gpu_target_id": "h200_local",
                "formal_closure_target": True,
                "gpu_target_source": gpu_target_source,
            },
            "normalized_metrics": {
                "combined_score": -1250.0,
                "validity": 1.0,
                "raw_score": 1250.0,
                "correctness": 1.0,
                "reward": 1.2,
            },
        }

    monkeypatch.setattr(evaluator, "run_local_hpc_verifier", _fake_local)

    result = evaluator.evaluate(str(program_path), str(tmp_path))

    assert calls == [(code, "trimul", "2", 540, "h200_local", "config")]
    assert result.metrics["correctness"] == pytest.approx(1.0)
    assert result.metrics["raw_score"] == pytest.approx(1250.0)
    assert result.artifacts["verifier_backend"] == "local_hpc"


def test_gpu_mode_identity_gate_is_case_sensitive(monkeypatch, tmp_path):
    monkeypatch.setenv("TT_GPU_VERIFIER_BACKEND", "local_hpc")
    monkeypatch.setenv("TT_GPU_VERIFIER_TARGET", "h200_local")
    monkeypatch.setenv("TT_GPU_VERIFIER_CUDA_VISIBLE_DEVICES", "2")
    monkeypatch.setenv("TT_GPU_LOCAL_WORKER_TIMEOUT_SECONDS", "540")
    evaluator = _load_module_with_config(
        "gpu_evaluator_identity_case",
        ROOT / "openevolve_adapted" / "examples" / "gpu_mode" / "evaluators" / "evaluator_modular.py",
        ROOT / "openevolve_adapted" / "examples" / "gpu_mode" / "configs" / "trimul.yaml",
    )
    program_path = tmp_path / "program.py"
    program_path.write_text(
        "import triton\n"
        "import triton.language as tl\n"
        "# IdentityMatrix marker should not trip the upstream case-sensitive gate.\n"
        "@triton.jit\n"
        "def IDENTITY_OP(x_ptr, y_ptr, n, BLOCK: tl.constexpr):\n"
        "    pass\n",
        encoding="utf-8",
    )

    def _fake_local(*args, **kwargs):
        return {
            "status": "success",
            "message": "ok",
            "details": {},
            "environment": {
                "verifier_backend": "local_hpc",
                "actual_gpu_type": "NVIDIA H200",
                "expected_gpu_type": "H200",
                "gpu_type_match": True,
                "gpu_target_id": "h200_local",
                "formal_closure_target": True,
                "gpu_target_source": "config",
            },
            "normalized_metrics": {
                "combined_score": -2000.0,
                "validity": 1.0,
                "raw_score": 2000.0,
                "correctness": 1.0,
                "reward": 0.75,
            },
        }

    monkeypatch.setattr(evaluator, "run_local_hpc_verifier", _fake_local)

    result = evaluator.evaluate(str(program_path), str(tmp_path))

    assert result.metrics["validity"] == 1.0
    assert result.metrics["raw_score"] == pytest.approx(2000.0)
    assert result.metrics["combined_score"] == pytest.approx(-2000.0)


def test_gpu_mode_static_gate_helper_covers_both_rejections():
    evaluator = _load_module_with_config(
        "gpu_evaluator_static_gate_helper",
        ROOT / "openevolve_adapted" / "examples" / "gpu_mode" / "evaluators" / "evaluator_modular.py",
        ROOT / "openevolve_adapted" / "examples" / "gpu_mode" / "configs" / "trimul.yaml",
    )

    missing_jit = evaluator.evaluate_static_code_gate("def k():\n    pass\n", "trimul")
    assert missing_jit is not None
    assert missing_jit.artifacts["error"] == "Code must contain @triton.jit."

    identity = evaluator.evaluate_static_code_gate(
        "@triton.jit\ndef identity_kernel():\n    pass\n",
        "trimul",
    )
    assert identity is not None
    assert identity.artifacts["error"] == "Identity kernel is not allowed."

    accepted = evaluator.evaluate_static_code_gate(
        "@triton.jit\ndef kernel():\n    pass\n",
        "trimul",
    )
    assert accepted is None


@pytest.mark.parametrize(
    "body_line",
    [
        "# identity in a comment",
        '"""identity in a docstring"""',
        'marker = "identity"',
    ],
)
def test_gpu_mode_identity_gate_rejects_lowercase_text(body_line, tmp_path):
    evaluator = _load_module_with_config(
        "gpu_evaluator_identity_lowercase",
        ROOT / "openevolve_adapted" / "examples" / "gpu_mode" / "evaluators" / "evaluator_modular.py",
        ROOT / "openevolve_adapted" / "examples" / "gpu_mode" / "configs" / "trimul.yaml",
    )
    program_path = tmp_path / "program.py"
    program_path.write_text(
        "import triton\n"
        "import triton.language as tl\n"
        "@triton.jit\n"
        "def k(x_ptr, y_ptr, n, BLOCK: tl.constexpr):\n"
        f"    {body_line}\n",
        encoding="utf-8",
    )

    result = evaluator.evaluate(str(program_path), str(tmp_path))

    assert result.metrics["validity"] == 0.0
    assert result.metrics["reward"] == 0.0
    assert result.metrics["raw_score"] is None
    assert result.artifacts["error"] == "Identity kernel is not allowed."
    assert result.artifacts["code_has_triton_jit"] == "True"
    assert "identity" in result.artifacts["code_snippet"]


def test_submit_template_is_resolved_and_legacy_specialized_templates_are_removed():
    generic = (ROOT / "hpc_bash" / "submit_tt.slurm").read_text(encoding="utf-8")

    assert 'if [ "$#" -ne 2 ] || [ "$1" != "--payload" ]' in generic
    assert 'python3 -m tools.tt_launch execute --payload "${PAYLOAD_PATH}"' in generic
    assert "PROFILE_LABEL" not in generic
    assert "scontrol update" not in generic
    assert not (ROOT / "hpc_bash" / "submit_tt_ahc.slurm").exists()
    assert not (ROOT / "hpc_bash" / "submit_tt_multinode.slurm").exists()


def test_legacy_run_tt_entrypoint_is_removed_and_run_sh_is_resolved_only():
    assert not (ROOT / "run_tt.sh").exists()
    run_sh = (ROOT / "run.sh").read_text(encoding="utf-8")
    assert "run.sh only accepts a validated resolved-launch payload" in run_sh
    assert "load_experiment_config" not in run_sh
    resolved_train_block = run_sh.split('TRAIN_LAUNCHER="$SCRIPT_DIR/scripts/tt_train.sh"', maxsplit=1)[1]
    assert "--config" not in resolved_train_block


def test_tt_parent_selector_allowlist_is_synchronized():
    tt_train = (ROOT / "scripts" / "tt_train.sh").read_text(encoding="utf-8")
    arguments = (ROOT / "slime" / "utils" / "arguments.py").read_text(encoding="utf-8")
    sampler = (ROOT / "openevolve_adapted" / "openevolve" / "evolving_gym" / "tt_sampler.py").read_text(
        encoding="utf-8"
    )

    valid_line = next(
        line.strip()
        for line in tt_train.splitlines()
        if line.strip().startswith("VALID_TT_PARENT_SELECTORS=")
    )
    shell_selectors = set(valid_line.split('"')[1].split())
    assert shell_selectors == EXPECTED_TT_PARENT_SELECTORS
    assert "TTT-discover runs must set TT_PARENT_SELECTOR explicitly" in tt_train
    assert "Unsupported TT_PARENT_SELECTOR" in tt_train
    assert "not --tt-lineage-blocking flags" in tt_train

    for selector in EXPECTED_TT_PARENT_SELECTORS:
        assert f'"{selector}"' in arguments
        assert f'"{selector}"' in sampler


def test_rollout_data_source_delegates_selector_lineage_mapping_to_gym():
    data_source = (ROOT / "slime" / "rollout" / "data_source.py").read_text(encoding="utf-8")
    assert "self.gym.problem_generator_batch(num_samples)" in data_source
    assert 'parent_selector in {"lc_puct"' not in data_source
    assert 'parent_selector == "puct_hard_lineage"' not in data_source


def test_current_docs_do_not_describe_non_gpu_failure_raw_score_zero():
    text = (ROOT / "docs" / "tt_integration.md").read_text(encoding="utf-8")
    assert "non-GPU failure raw_score=0.0" not in text
    assert "non-GPU failure raw score 0.0" not in text


def test_current_docs_do_not_describe_active_denoising_as_asset_ref():
    text = (ROOT / "docs" / "tt_integration.md").read_text(encoding="utf-8")
    assert "`denoising/pancreas` | `asset_ref`" not in text
    assert "denoising/pancreas` intentionally uses `asset_ref`" not in text
    assert "Required route: `prompt.asset_ref" not in text


def test_upstream_comparison_guide_documents_reproduction_checks():
    guide = (ROOT / "docs/upstream-comparison.md").read_text(encoding="utf-8")
    assert "TT_DISCOVER_REFERENCE" in guide
    for module in ("test_tt_discover_alignment", "test_tt_discover_prompt_assets",
                   "test_tt_reproduction_tools", "test_tt_prompting"):
        assert f"tests/{module}.py" in guide


def test_launch_guides_point_to_the_scoring_rules_and_current_catalog():
    configs_readme = (ROOT / "configs" / "README.md").read_text(encoding="utf-8")
    hpc_readme = (ROOT / "hpc_bash" / "README.md").read_text(encoding="utf-8")

    for text in (configs_readme, hpc_readme):
        assert "](../docs/reproduction.md#comparing-scores)" in text
        assert "run_tt.sh" not in text
        assert "configuration catalog" in text.lower()
        assert "bash run.sh --config configs/experiments/default.yaml" not in text

    scoring_guide = (ROOT / "docs" / "reproduction.md").read_text(encoding="utf-8")
    assert "## Comparing scores" in scoring_guide.splitlines()


def test_controller_prefers_cpp_extension_for_cpp_language():
    controller_module = _load_module(
        "controller_module",
        ROOT / "openevolve_adapted" / "openevolve" / "controller.py",
    )
    assert controller_module._preferred_file_extension("initial_program.py", "cpp") == ".cpp"
    assert controller_module._preferred_file_extension("initial_program.py", "python") == ".py"


def test_task_reward_missing_reward_suppresses_large_external_sentinels():
    # A malformed evaluator result must not leak a ranking sentinel or invent
    # an RL reward. Ordinary task failures must explicitly provide reward=0.
    rm_path = ROOT / "slime" / "rollout" / "rm_hub" / "evolving_gym_rm.py"
    if not rm_path.exists():
        pytest.skip("slime module not present in this checkout")
    rm = _load_module("evolving_gym_rm", rm_path)
    metrics = {"combined_score": -1_000_000.0, "validity": 0.0}
    with pytest.raises(rm.TaskRewardContractError, match="metrics.reward"):
        rm._process_reward(metrics, None, "task_reward", default_low_score=-1.0)
    metrics_ok = {"combined_score": -1.0, "reward": 3.5}
    out2 = rm._process_reward(metrics_ok, None, "task_reward", default_low_score=-1.0)
    assert out2 == 3.5


def test_task_reward_does_not_reinterpret_small_modular_error_codes():
    rm_path = ROOT / "slime" / "rollout" / "rm_hub" / "evolving_gym_rm.py"
    if not rm_path.exists():
        pytest.skip("slime module not present in this checkout")
    rm = _load_module("evolving_gym_rm_error_codes", rm_path)

    metrics_small_error = {"combined_score": -0.2, "validity": 0.0, "reward": 0.0}
    out = rm._process_reward(metrics_small_error, None, "task_reward", default_low_score=-1.0)

    assert out == 0.0


def test_canonical_configs_use_task_reward_process_type():
    for config_path in _official_configs():
        data = yaml.safe_load(config_path.read_text(encoding="utf-8"))
        assert data.get("REWARD_PROCESS_TYPE") == "task_reward", config_path


def test_ac1_task_config_runtime_and_target():
    cfg = yaml.safe_load(
        (ROOT / "openevolve_adapted" / "examples" / "ac_inequalities"
         / "configs" / "ac1.yaml").read_text(encoding="utf-8")
    )
    assert cfg["variables"]["MAX_RUNTIME"] == 1000
    assert cfg["variables"]["EXECUTION_TIMEOUT"] == 1105
    assert cfg["variables"]["core_parameters"]["target_value"] == pytest.approx(1.5030)
    assert cfg["evaluator"]["timeout"] == 1205


def test_ac2_task_config_runtime_bumped():
    cfg = yaml.safe_load(
        (ROOT / "openevolve_adapted" / "examples" / "ac_inequalities"
         / "configs" / "ac2.yaml").read_text(encoding="utf-8")
    )
    assert cfg["variables"]["MAX_RUNTIME"] == 1000


@pytest.mark.parametrize(
    "task,profile,expected_budget",
    [
        ("circle_packing", "n26", 530),
        ("circle_packing", "n32", 530),
        ("erdos_min_overlap", "erdos", 1000),
        ("denoising", "pancreas", 530),
    ],
)
def test_long_horizon_task_configs_have_declared_budget(task, profile, expected_budget):
    config_path = OPENEVOLVE_ROOT / "examples" / task / "configs" / f"{profile}.yaml"
    cfg = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    assert cfg["variables"]["MAX_RUNTIME"] == expected_budget


def test_denoising_canonical_configs_single_eval_cpu():
    for p in [
        ROOT / "configs" / "denoising" / "qwen3_8b" / "pancreas.yaml",
        ROOT / "configs" / "denoising" / "qwen38_27b" / "pancreas.yaml",
    ]:
        assert yaml.safe_load(p.read_text(encoding="utf-8"))["EVAL_CPUS_PER_TASK"] == 1, p


def test_ac1_verify_returns_inf_on_degenerate_inputs():
    verify = _load_module_with_config(
        "ac1_verify_inf",
        ROOT / "openevolve_adapted" / "examples" / "ac_inequalities" / "evaluators" / "verify.py",
        ROOT / "openevolve_adapted" / "examples" / "ac_inequalities" / "configs" / "ac1.yaml",
    )
    assert verify.compute_objective_value([float("nan"), 0.1]) == float("inf")
    assert verify.compute_objective_value([0.0, 0.0, 0.0]) == float("inf")
    # Upstream soft-clip: negatives get clipped to 0, not rejected with an exception.
    clipped_val = verify.compute_objective_value([-1.0, 0.5, 0.5, 0.5])
    assert np.isfinite(clipped_val)
    assert verify.upstream_reward(2.0) == pytest.approx(1.0 / (1e-8 + 2.0))


def test_ac2_verify_raises_valueerror_on_degenerate_inputs():
    verify = _load_module_with_config(
        "ac2_verify_raise",
        ROOT / "openevolve_adapted" / "examples" / "ac_inequalities" / "evaluators" / "verify.py",
        ROOT / "openevolve_adapted" / "examples" / "ac_inequalities" / "configs" / "ac2.yaml",
    )
    with pytest.raises(ValueError):
        verify.compute_objective_value([float("nan"), 0.1])
    with pytest.raises(ValueError):
        verify.compute_objective_value([0.0, 0.0, 0.0])
    # soft-clip: negatives become 0 via np.maximum.
    assert verify.compute_objective_value([-0.1, 0.5, 0.5]) > 0.0
    assert verify.upstream_reward(0.42) == pytest.approx(0.42)


def test_erdos_verify_rejects_nonpositive_c5_bound():
    verify = _load_module(
        "erdos_verify_nonpos",
        ROOT / "openevolve_adapted" / "examples" / "erdos_min_overlap" / "evaluators" / "verify.py",
    )
    n = 8
    h_values = [0.5] * n
    c5 = float(np.max(np.correlate(np.asarray(h_values), 1 - np.asarray(h_values), mode="full") * (2.0 / n)))
    assert verify.evaluate_erdos_solution(h_values, c5, n) == pytest.approx(c5)
    with pytest.raises(TypeError):
        verify.evaluate_erdos_solution(h_values, n)
    assert verify.validate_solution((h_values, 0.0, n))[0] is False
    assert verify.validate_solution((h_values, -0.1, n))[0] is False
    assert verify.upstream_reward(0.5) == pytest.approx(1.0 / (1e-8 + 0.5))


def test_erdos_objective_uses_computed_c5_after_reported_tolerance_check():
    verify = _load_module(
        "erdos_verify_reported_c5",
        ROOT / "openevolve_adapted" / "examples" / "erdos_min_overlap" / "evaluators" / "verify.py",
    )
    n = 8
    h_values = [0.5] * n
    computed = float(np.max(np.correlate(np.asarray(h_values), 1 - np.asarray(h_values), mode="full") * (2.0 / n)))
    reported = computed + 5e-5

    assert verify.validate_solution((h_values, reported, n))[0] is True
    assert verify.compute_objective_value((h_values, reported, n)) == pytest.approx(computed)


def test_erdos_verify_rejects_reported_c5_outside_tolerance():
    verify = _load_module(
        "erdos_verify_reported_c5_tolerance",
        ROOT / "openevolve_adapted" / "examples" / "erdos_min_overlap" / "evaluators" / "verify.py",
    )
    n = 8
    h_values = [0.5] * n
    computed = float(np.max(np.correlate(np.asarray(h_values), 1 - np.asarray(h_values), mode="full") * (2.0 / n)))

    assert verify.validate_solution((h_values, computed + 2e-4, n))[0] is False
    assert verify.compute_objective_value((h_values, computed + 2e-4, n)) == pytest.approx(1e8)


def test_erdos_verify_sum_zero_is_invalid_without_error_message_assertion():
    verify = _load_module(
        "erdos_verify_sum_zero_invalid",
        ROOT / "openevolve_adapted" / "examples" / "erdos_min_overlap" / "evaluators" / "verify.py",
    )
    output = ([0.0] * 8, 0.1, 8)

    assert verify.validate_solution(output)[0] is False
    assert verify.compute_objective_value(output) == pytest.approx(1e8)


def test_erdos_verify_rejects_post_normalization_range_without_slack():
    verify = _load_module(
        "erdos_verify_no_slack",
        ROOT / "openevolve_adapted" / "examples" / "erdos_min_overlap" / "evaluators" / "verify.py",
    )
    n = 4
    h_values = [1.0, 0.999999, 0.0, 0.0]
    assert verify.validate_solution((h_values, 1.0, n))[0] is False


def test_create_evaluation_metrics_preserves_raw_score_none():
    metrics = create_evaluation_metrics(
        combined_score=-1.0,
        validity=0.0,
        raw_score=None,
        reward=0.0,
        correctness=0.0,
    )

    assert "raw_score" in metrics
    assert metrics["raw_score"] is None


def test_denoising_upstream_reward_is_reciprocal_mse():
    verify = _load_module(
        "denoising_verify_reward",
        ROOT / "openevolve_adapted" / "examples" / "denoising" / "evaluators" / "verify.py",
    )
    assert verify.upstream_reward(0.25) == pytest.approx(4.0)
    with pytest.raises(ZeroDivisionError):
        verify.upstream_reward(0.0)


def test_denoising_verify_matches_upstream_negative_mse_edge():
    verify = _load_module(
        "denoising_verify_negative_mse",
        ROOT / "openevolve_adapted" / "examples" / "denoising" / "evaluators" / "verify.py",
    )
    sample = (-0.1, 0.0370)

    assert verify.validate_solution(sample)[0] is True
    assert verify.compute_objective_value(sample) == pytest.approx(-0.1)
    assert verify.upstream_reward(-0.1) == pytest.approx(-10.0)


def test_ahc_reward_normalization_constants():
    evaluator = _load_module_with_config(
        "ahc_reward_normalization",
        ROOT / "openevolve_adapted" / "examples" / "ahc" / "evaluators" / "evaluator_modular.py",
        ROOT / "openevolve_adapted" / "examples" / "ahc" / "configs" / "ahc039.yaml",
    )
    worker = _load_module(
        "ahc_worker_reward_normalization",
        ROOT / "openevolve_adapted" / "examples" / "ahc" / "evaluators" / "_evaluator_worker.py",
    )
    assert evaluator._ahc_reward("ahc039", 1500.0) == pytest.approx(1.0)
    assert evaluator._ahc_reward("ahc058", 1500.0 * 2000.0) == pytest.approx(1.0)
    assert worker._ahc_reward("ahc039", 1500.0) == pytest.approx(1.0)
    assert worker._ahc_reward("ahc058", 1500.0 * 2000.0) == pytest.approx(1.0)


def test_gym_recorder_uses_cpp_extension_for_cpp_program(tmp_path):
    recorder_module = _load_module(
        "gym_recorder_module",
        ROOT / "openevolve_adapted" / "openevolve" / "evolving_gym" / "gym_recorder.py",
    )

    best_program = SimpleNamespace(
        id="prog",
        generation=1,
        metrics={"combined_score": 1.0},
        iteration_found=1,
        code="#include <iostream>\nint main() { return 0; }\n",
        language="cpp",
    )
    gym = SimpleNamespace(database=SimpleNamespace(get_best_program=lambda: best_program), config=None, evaluator=None)
    recorder = recorder_module.GymRecorder(gym, output_dir=str(tmp_path))

    recorder._save_best_program_adapted(recorder._create_controller_adapter(), training_step=3, save_runtime_env=False)

    assert (tmp_path / "best_program" / "best_step_3" / "best_program_step_3.cpp").exists()
