"""Explicit CPU backend selection and unchanged task budgets."""
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "openevolve_adapted"))

from openevolve.modular_utils.execution_backend import create_execution_backend
from openevolve.modular_utils.execution_result import ExecutionResult
from openevolve.modular_utils.slurm_bwrap_backend import SlurmBwrapExecutionBackend
from openevolve.modular_utils.yaml_config_service import create_problem_config_from_yaml, load_yaml_config

ROOT = Path(__file__).resolve().parents[1]
TASK_CONFIGS = [
    "ac_inequalities/configs/ac1.yaml",
    "ac_inequalities/configs/ac2.yaml",
    "erdos_min_overlap/configs/erdos.yaml",
    "circle_packing/configs/n26.yaml",
    "circle_packing/configs/n32.yaml",
    "denoising/configs/pancreas.yaml",
]


def _settings():
    return {"python_executable": sys.executable, "runtime_roots": [],
            "step_cpus": 1, "logical_cpus": 2, "memory_mb": 0}


@pytest.mark.parametrize("config", [None, {}, {"slurm_bwrap": _settings()}])
def test_backend_selection_must_be_explicit(config):
    with pytest.raises(ValueError, match="explicitly configure"):
        create_execution_backend(config)


@pytest.mark.parametrize("backend", ["local", "slurm", "mystery", None, ""])
def test_retired_or_unknown_backends_are_rejected(backend):
    with pytest.raises(ValueError, match="only 'slurm_bwrap' is supported"):
        create_execution_backend({"type": backend})


@pytest.mark.parametrize("config", [[], "slurm_bwrap", 0, False])
def test_backend_config_must_be_a_mapping(config):
    with pytest.raises(TypeError, match="must be a mapping"):
        create_execution_backend(config)


def test_factory_constructs_current_backend_and_rejects_old_sections():
    config = {"type": "slurm_bwrap", "slurm_bwrap": _settings()}
    backend = create_execution_backend(config)
    assert isinstance(backend, SlurmBwrapExecutionBackend)
    assert backend.cfg.memory_mb == 0
    with pytest.raises(ValueError, match="Unknown slurm_bwrap execution_backend sections"):
        create_execution_backend({**config, "local": {}})


def test_current_backend_expands_scientific_environment(monkeypatch):
    monkeypatch.setenv("DENOISING_PYTHON", "/tmp/denoising/bin/python")
    monkeypatch.setenv("OPENPROBLEMS_CACHE_DIR", "/tmp/openproblems-cache")
    settings = {**_settings(), "python_executable": "$DENOISING_PYTHON",
                "env_vars": {"OPENPROBLEMS_CACHE_DIR": "$OPENPROBLEMS_CACHE_DIR"}}
    backend = create_execution_backend({"type": "slurm_bwrap", "slurm_bwrap": settings})
    assert backend.cfg.python_executable == "/tmp/denoising/bin/python"
    assert backend.cfg.env_vars == {"OPENPROBLEMS_CACHE_DIR": "/tmp/openproblems-cache"}
    monkeypatch.delenv("DENOISING_PYTHON")
    with pytest.raises(ValueError, match="DENOISING_PYTHON"):
        create_execution_backend({"type": "slurm_bwrap", "slurm_bwrap": settings})


@pytest.mark.parametrize("relative_path", TASK_CONFIGS)
def test_task_yaml_preserves_explicit_execution_backend(relative_path):
    path = ROOT / "openevolve_adapted/examples" / relative_path
    raw = load_yaml_config(path)
    cfg = create_problem_config_from_yaml(path)
    assert raw["execution_backend"]["type"] == "slurm_bwrap"
    assert cfg.to_dict()["execution_backend"] == raw["execution_backend"]


@pytest.mark.parametrize("relative_path", TASK_CONFIGS[:3])
def test_math_execution_timeout_keeps_search_budget_and_watchdog_separate(relative_path):
    path = ROOT / "openevolve_adapted/examples" / relative_path
    raw = load_yaml_config(path)
    cfg = create_problem_config_from_yaml(path)
    assert cfg["variables"]["MAX_RUNTIME"] == 1000
    assert cfg["time_limit"] == 1105
    assert raw["evaluator"]["timeout"] == cfg["time_limit"] + 100
    if relative_path.endswith("ac2.yaml"):
        assert cfg["execution_backend"]["slurm_bwrap"]["max_tree_rss_mb"] == 8192


def test_erdos_execution_deadline_reaches_backend(monkeypatch, tmp_path):
    from openevolve.modular_utils.evaluation_controller import BaseProblemEvaluator, UniversalEvaluationController

    class ProblemEvaluator(BaseProblemEvaluator):
        def validate_solution(self, solution):
            return True, ""
        def compute_objective_score(self, full_data):
            return 1.0, {}

    cfg = create_problem_config_from_yaml(
        ROOT / "openevolve_adapted/examples/erdos_min_overlap/configs/erdos.yaml"
    ).to_dict()
    # Construct the real backend without resolving remote runtime paths, then
    # record the execution request without trying to run Slurm on a test host.
    cfg["execution_backend"] = {"type": "slurm_bwrap", "slurm_bwrap": _settings()}
    controller = UniversalEvaluationController(ProblemEvaluator(), cfg)
    observed = []

    def capture_run(**kwargs):
        observed.append(kwargs["timeout_seconds"])
        return ExecutionResult(False, 1, "", "candidate failed", 0.01, False)

    monkeypatch.setattr(controller.execution_backend, "run_program", capture_run)
    controller.evaluate(str(tmp_path / "candidate.py"), str(tmp_path))
    assert observed == [1105]


@pytest.mark.parametrize("relative_path", [*TASK_CONFIGS[3:], "ahc/configs/ahc058.yaml"])
def test_other_tasks_keep_original_execution_timeout(relative_path):
    cfg = create_problem_config_from_yaml(ROOT / "openevolve_adapted/examples" / relative_path)
    assert "EXECUTION_TIMEOUT" not in cfg["variables"]
    assert cfg["time_limit"] == cfg["variables"]["MAX_RUNTIME"]


def test_execution_result_keeps_serialization_contract_and_independent_defaults():
    result = ExecutionResult(True, 0, "output", "", 1.0, False,
                             resource_telemetry={"closure_verified": 1})
    assert ExecutionResult.from_dict(result.to_dict()) == result
    first = ExecutionResult(False, 1, "", "failed", 0.1, False)
    second = ExecutionResult(False, 1, "", "failed", 0.1, False)
    first.resource_telemetry["failed_phase"] = "candidate"
    first.environment_vars["probe"] = "one"
    first.command_executed.append("one")
    assert second.resource_telemetry == {}
    assert second.environment_vars == {}
    assert second.command_executed == []
