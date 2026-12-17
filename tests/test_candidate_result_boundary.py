"""Trust-boundary regressions; these do not claim real Slurm isolation coverage."""

from __future__ import annotations

import json
import importlib.util
import os
from pathlib import Path
import sys
import subprocess
import tempfile
import yaml
from types import SimpleNamespace

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "openevolve_adapted"))

from openevolve.modular_utils import evaluation_controller as controller_module
from openevolve.modular_utils.evaluation_controller import (
    ObjectiveBasedProblemEvaluator,
    UniversalEvaluationController,
)
from openevolve.modular_utils.file_io_controller import extract_solution_data_universal
from openevolve_adapted.examples.denoising.isolated_evaluation import (
    IsolatedDenoisingEvaluationController,
    _preparation_program,
    _scoring_program,
    copy_candidate_matrix,
)
from openevolve.modular_utils.resource_containment import ResourceContainmentFatal
from openevolve.modular_utils.isolated_objective_evaluation import build_trusted_objective_program
from openevolve.modular_utils import isolated_objective_evaluation as isolated_objective_module
from openevolve.modular_utils.yaml_config_service import create_problem_config_from_yaml
from openevolve.modular_utils.execution_result import ExecutionResult
from openevolve.modular_utils.trusted_temporary_directory import TrustedTemporaryDirectory
from openevolve_adapted.examples.denoising.preparation_cache import publish_inputs


@pytest.fixture(autouse=True)
def verified_pancreas_inputs(tmp_path, monkeypatch):
    """These tests isolate result classification; cache integration is separate."""
    owner = TrustedTemporaryDirectory(dir=tmp_path, prefix="prepared-")
    for name in ("train.npy", "test.npy"):
        np.save(Path(owner.name) / name, np.ones((2, 3)))
    result = ExecutionResult(
        success=True, exit_code=0, timeout_occurred=False, runtime_seconds=1,
        stdout="", stderr="", resource_telemetry={"closure_verified": 1, "phases": [
            {"name": "prepare", "exit_code": 0, "resource_status": "completed"},
        ]},
    )
    prepared = publish_inputs(owner, "boundary-fixture", result, {}, max_file_bytes=1024 * 1024)
    monkeypatch.setattr(IsolatedDenoisingEvaluationController, "_prepare_inputs", lambda *args: (prepared, 0.0))
    monkeypatch.setattr(IsolatedDenoisingEvaluationController, "_execution_scope", lambda self: object())
    yield prepared
    owner.cleanup()


@pytest.fixture
def controller_backend(monkeypatch):
    """Boundary tests inject outcomes; they do not execute a candidate locally."""
    backend = SimpleNamespace()
    monkeypatch.setattr(controller_module, "create_execution_backend", lambda config: backend)
    return backend


def _result_dir(tmp_path):
    output = tmp_path / "example_search_data"
    output.mkdir()
    return output


def _extract(tmp_path, **kwargs):
    return extract_solution_data_universal(str(tmp_path), problem_type="example", **kwargs)


def test_json_result_uses_inline_data_and_ignores_external_data_file(tmp_path):
    payload = {"current_solution": {"data": [1, 2], "data_file": "/etc/passwd"}}
    (_result_dir(tmp_path) / "search_info.json").write_text(json.dumps(payload))
    assert _extract(tmp_path) == payload


@pytest.mark.parametrize("kind", ["file_link", "directory_link", "fifo", "hardlink", "large", "deep", "list"])
def test_untrusted_result_files_are_bounded_and_do_not_follow_links(tmp_path, kind):
    output = _result_dir(tmp_path)
    target = output / "search_info.json"
    external = tmp_path / "external.json"
    external.write_text('{"current_solution":{"data":[1]}}')
    if kind == "file_link":
        target.symlink_to(external)
    elif kind == "directory_link":
        output.rmdir()
        output.symlink_to(tmp_path, target_is_directory=True)
        (tmp_path / "search_info.json").write_text(external.read_text())
    elif kind == "fifo":
        os.mkfifo(target)
    elif kind == "hardlink":
        os.link(external, target)
    elif kind == "large":
        target.write_bytes(b" " * 1025)
    elif kind == "deep":
        target.write_text("[" * 2000 + "0" + "]" * 2000)
    else:
        target.write_text("[1,2,3]")
    assert _extract(tmp_path, max_bytes=1024 if kind == "large" else 8192) == {}


@pytest.mark.parametrize("timeout,exit_code,success", [(True, 0, True), (False, 1, True), (False, 1, False)])
@pytest.mark.usefixtures("controller_backend")
def test_execution_failure_flags_reject_even_a_published_valid_solution(tmp_path, monkeypatch, timeout, exit_code, success):
    evaluator = ObjectiveBasedProblemEvaluator(lambda data: (True, ""), sum, reward_func=float)
    controller = UniversalEvaluationController(evaluator, {"time_limit": 1, "problem_type": "example"})
    controller.execution_backend = SimpleNamespace(run_program=lambda **kwargs: SimpleNamespace(
        success=success, timeout_occurred=timeout, exit_code=exit_code,
        stdout="partial output", stderr="", runtime_seconds=0.01, resource_telemetry={},
    ))
    monkeypatch.setattr(controller_module, "extract_solution_data_universal", lambda *args, **kwargs: pytest.fail("read failed output"))
    result = controller.evaluate("unused.py", str(tmp_path))
    assert result.metrics["validity"] == 0
    assert result.metrics["correctness"] == 0
    assert "reward" not in result.metrics


@pytest.mark.usefixtures("controller_backend")
def test_slurm_memory_failure_preserves_phase_and_queue_evidence(tmp_path):
    evaluator = ObjectiveBasedProblemEvaluator(lambda data: (True, ""), sum, reward_func=float)
    controller = UniversalEvaluationController(evaluator, {"time_limit": 1, "problem_type": "example"})
    telemetry = {"resource_status": "memory_limit_exceeded", "scheduling_seconds": 0.5,
                 "closure_verified": True, "phases": [{"name": "candidate", "execution_seconds": 0.1,
                                                          "startup_seconds": 0.2, "cleanup_seconds": 0.03}]}
    controller.execution_backend = SimpleNamespace(run_program=lambda **kwargs: SimpleNamespace(
        success=False, timeout_occurred=False, exit_code=-9,
        stdout="", stderr="memory", runtime_seconds=0.1, resource_telemetry=telemetry,
    ))
    result = controller.evaluate("unused.py", str(tmp_path))
    assert result.artifacts["error_type"] == "memory_limit_exceeded"
    assert result.artifacts["execution_telemetry_v1"] == telemetry
    assert result.metrics["execution_telemetry_v1_scheduling_seconds"] == 0.5
    assert result.metrics["execution_telemetry_v1_candidate_execution_seconds"] == 0.1


@pytest.mark.usefixtures("controller_backend")
def test_scores_are_computed_from_construction_not_claimed_fields(tmp_path):
    payload = {"current_solution": {"data": [1, 2], "objective_value": 9000}, "reward": 9000, "raw_score": 9000}
    (_result_dir(tmp_path) / "search_info.json").write_text(json.dumps(payload))
    evaluator = ObjectiveBasedProblemEvaluator(lambda data: (True, ""), sum, reward_func=float)
    controller = UniversalEvaluationController(evaluator, {"time_limit": 1, "problem_type": "example"})
    controller.execution_backend = SimpleNamespace(run_program=lambda **kwargs: SimpleNamespace(
        success=True, timeout_occurred=False, exit_code=0,
        stdout="", stderr="", runtime_seconds=0.01, resource_telemetry={},
    ))
    result = controller.evaluate("unused.py", str(tmp_path))
    assert result.metrics["raw_score"] == result.metrics["reward"] == 3


def test_numpy_copy_preserves_real_numeric_construction(tmp_path):
    values = np.asfortranarray(np.arange(6, dtype=np.float32).reshape(2, 3))
    np.save(tmp_path / "denoised.npy", values, allow_pickle=False)
    destination = tmp_path / "trusted.npy"
    copy_candidate_matrix(str(tmp_path), str(destination), (2, 3))
    np.testing.assert_array_equal(np.load(destination, allow_pickle=False), values)


@pytest.mark.parametrize("kind", ["object", "shape", "huge_header_shape", "huge_header_length", "trailing", "truncated", "symlink", "fifo"])
def test_numpy_transport_rejects_payloads_before_array_allocation(tmp_path, kind, monkeypatch):
    candidate = tmp_path / "denoised.npy"
    if kind == "object":
        np.save(candidate, np.array([[{}, {}]], dtype=object))
    elif kind == "shape":
        np.save(candidate, np.zeros((2, 3)))
    elif kind == "huge_header_shape":
        with candidate.open("wb") as stream:
            np.lib.format.write_array_header_1_0(stream, {"shape": (2**60, 2**60), "fortran_order": False, "descr": "<f8"})
    elif kind == "huge_header_length":
        candidate.write_bytes(b"\x93NUMPY\x02\x00\xff\xff\xff\x7f")
        monkeypatch.setattr(np.lib.format, "read_array_header_2_0", lambda *args, **kwargs: pytest.fail("unbounded numpy header read"))
    elif kind == "symlink":
        candidate.symlink_to("/etc/passwd")
    elif kind == "fifo":
        os.mkfifo(candidate)
    else:
        np.save(candidate, np.zeros((1, 2)))
        payload = candidate.read_bytes()
        candidate.write_bytes(payload + b"junk" if kind == "trailing" else payload[:-1])
    monkeypatch.setattr(np, "load", lambda *args, **kwargs: pytest.fail("unvalidated np.load"))
    with pytest.raises((ValueError, OSError)):
        copy_candidate_matrix(str(tmp_path), str(tmp_path / "trusted.npy"), (1, 2))


def test_trusted_generated_programs_compile_without_candidate_source():
    prepare = _preparation_program()
    score = _scoring_program("/trusted/prepare", "/candidate",
                             auxiliary_max_bytes=1024 * 1024, auxiliary_memory_bytes=1024 * 1024)
    compile(prepare, "prepare.py", "exec")
    compile(score, "score.py", "exec")
    assert 'split_data(adata, seed=seed)' in prepare
    assert 'magic_denoise(' not in prepare
    assert 'magic_denoise(' not in score
    assert 'allow_pickle=False' in score


def test_pancreas_pipeline_hides_targets_and_reads_only_trusted_score(tmp_path, verified_pancreas_inputs):
    cache = tmp_path / "cache"
    cache.mkdir()
    work = tmp_path / "candidate"
    work.mkdir()
    forged = work / "denoising_pancreas_search_data"
    forged.mkdir()
    (forged / "search_info.json").write_text('{"current_solution":{"data":[0.000001,0.04]}}')
    controller = object.__new__(IsolatedDenoisingEvaluationController)
    controller.config = {"time_limit": 530, "execution_backend": {"slurm_bwrap": {
        "runtime_roots": ["/usr"], "readonly_paths": [str(cache)], "memory_mb": 128,
        "env_vars": {"OPENPROBLEMS_CACHE_DIR": str(cache)},
    }}}

    def run_pipeline(phases, *, timeout_seconds):
        assert timeout_seconds == 530
        assert [phase["name"] for phase in phases] == ["prepare", "candidate", "score"]
        assert phases[0]["readonly_paths"] == [str(verified_pancreas_inputs.directory / name) for name in ("train.npy", "test.npy")]
        assert str(cache) not in phases[1]["readonly_paths"]
        assert phases[1]["readonly_paths"] == [str(verified_pancreas_inputs.directory / "train.npy")]
        assert "test.npy" not in repr(phases[1])
        assert phases[1]["env_vars"]["OPENPROBLEMS_CACHE_DIR"] != str(cache)
        output = Path(phases[2]["working_directory"]) / "denoising_pancreas_search_data"
        output.mkdir()
        (output / "search_info.json").write_text('{"current_solution":{"data":[0.2,0.04]}}')
        return SimpleNamespace(success=True, exit_code=0, timeout_occurred=False, resource_telemetry={})

    controller.execution_backend = SimpleNamespace(run_pipeline=run_pipeline)
    controller._run_program(str(work / "program.py"), str(work))
    assert controller._extract_solution_data(str(work))["current_solution"]["data"] == [0.2, 0.04]


@pytest.mark.parametrize("failed_phase,is_fatal", [("prepare", True), ("score", True), ("candidate", False)])
def test_pancreas_infrastructure_phase_failure_is_not_candidate_low_score(tmp_path, failed_phase, is_fatal):
    controller = object.__new__(IsolatedDenoisingEvaluationController)
    controller.config = {"time_limit": 530, "execution_backend": {"slurm_bwrap": {
        "runtime_roots": ["/usr"], "memory_mb": 128, "env_vars": {"OPENPROBLEMS_CACHE_DIR": str(tmp_path / "cache")},
    }}}
    result = SimpleNamespace(success=False, exit_code=1, timeout_occurred=False,
                             stderr="error", resource_telemetry={"failed_phase": failed_phase})
    controller.execution_backend = SimpleNamespace(run_pipeline=lambda *args, **kwargs: result)
    if is_fatal:
        with pytest.raises(ResourceContainmentFatal, match="Trusted Pancreas"):
            controller._run_program(str(tmp_path / "program.py"), str(tmp_path))
    else:
        assert controller._run_program(str(tmp_path / "program.py"), str(tmp_path)) is result


def test_pancreas_rejects_runtime_root_that_exposes_target_cache(tmp_path):
    controller = object.__new__(IsolatedDenoisingEvaluationController)
    controller.config = {"time_limit": 530, "execution_backend": {"slurm_bwrap": {
        "runtime_roots": [str(tmp_path)], "env_vars": {"OPENPROBLEMS_CACHE_DIR": str(tmp_path / "cache")},
    }}}
    with pytest.raises(ResourceContainmentFatal, match="held-out data"):
        controller._run_program(str(tmp_path / "program.py"), str(tmp_path))


def _score_failure_controller(tmp_path, monkeypatch, task):
    controller_class = (
        IsolatedDenoisingEvaluationController if task == "pancreas"
        else isolated_objective_module.IsolatedObjectiveEvaluationController
    )
    controller = object.__new__(controller_class)
    controller.config = {
        "time_limit": 530, "evaluator_timeout": 580, "problem_type": "example", "variables": {},
        "execution_backend": {"slurm_bwrap": {
            "runtime_roots": ["/usr"], "memory_mb": 128,
            "env_vars": {"OPENPROBLEMS_CACHE_DIR": str(tmp_path / "cache")},
        }},
    }
    controller.base_problem_evaluator = ObjectiveBasedProblemEvaluator(
        lambda data: (True, ""), sum, reward_func=float,
    )
    monkeypatch.setattr(isolated_objective_module, "build_trusted_objective_program", lambda *args: "pass\n")
    return controller


@pytest.mark.parametrize("task", ["math", "pancreas"])
@pytest.mark.parametrize("status", ["timeout", "memory_limit_exceeded", "task_limit_exceeded", "workdir_limit_exceeded"])
@pytest.mark.parametrize("status_field", ["resource_status", "terminal_status"])
def test_verified_score_resource_failure_is_candidate_local_without_partial_reward(tmp_path, monkeypatch, task, status, status_field):
    controller = _score_failure_controller(tmp_path, monkeypatch, task)
    telemetry = {"failed_phase": "score", "closure_verified": 1, status_field: status,
                 "phases": [{"name": "score", "resource_status": status, "execution_seconds": 2.0}]}
    result = ExecutionResult(success=False, exit_code=-9, timeout_occurred=status == "timeout",
                             runtime_seconds=2.0, stdout="partial valid output", stderr="resource termination",
                             resource_telemetry=telemetry)
    controller.execution_backend = SimpleNamespace(run_pipeline=lambda *args, **kwargs: result)
    monkeypatch.setattr(controller, "_extract_solution_data", lambda *args: pytest.fail("partial score was read"))
    evaluated = controller.evaluate(str(tmp_path / "program.py"), str(tmp_path))
    assert evaluated.metrics["correctness"] == evaluated.metrics["validity"] == 0
    assert "reward" not in evaluated.metrics and "raw_score" not in evaluated.metrics
    assert telemetry.items() <= evaluated.artifacts["execution_telemetry_v1"].items()
    assert evaluated.artifacts["execution_telemetry_v1"]["failed_phase"] == "score"
    assert evaluated.artifacts.get("infrastructure_status") != "failed"
    assert evaluated.artifacts["error_type"] == ("memory_limit_exceeded" if status == "memory_limit_exceeded" else "execution_failed")


@pytest.mark.parametrize("task", ["math", "pancreas"])
@pytest.mark.parametrize("status,closure", [
    ("timeout", None), ("memory_limit_exceeded", 0), ("timeout", "1"),
    ("completed", 1), ("step_failed", 1), ("workdir_inspection_failed", 1),
])
def test_score_unknown_failure_or_unverified_closure_remains_fatal(tmp_path, monkeypatch, task, status, closure):
    controller = _score_failure_controller(tmp_path, monkeypatch, task)
    telemetry = {"failed_phase": "score", "closure_verified": closure, "resource_status": status}
    result = ExecutionResult(success=False, exit_code=1, timeout_occurred=status == "timeout",
                             runtime_seconds=2.0, stdout="", stderr="unknown or unclosed failure",
                             resource_telemetry=telemetry)
    controller.execution_backend = SimpleNamespace(run_pipeline=lambda *args, **kwargs: result)
    with pytest.raises(ResourceContainmentFatal):
        controller.evaluate(str(tmp_path / "program.py"), str(tmp_path))


@pytest.mark.parametrize("status", ["timeout", "memory_limit_exceeded", "task_limit_exceeded", "workdir_limit_exceeded"])
def test_preparation_resource_failure_is_fatal_even_after_closure(tmp_path, monkeypatch, status):
    controller = _score_failure_controller(tmp_path, monkeypatch, "pancreas")
    result = ExecutionResult(success=False, exit_code=-9, timeout_occurred=status == "timeout",
                             runtime_seconds=2.0, stdout="", stderr="fixed data preparation failed",
                             resource_telemetry={"failed_phase": "prepare", "closure_verified": 1, "resource_status": status})
    controller.execution_backend = SimpleNamespace(run_pipeline=lambda *args, **kwargs: result)
    with pytest.raises(ResourceContainmentFatal):
        controller.evaluate(str(tmp_path / "program.py"), str(tmp_path))


@pytest.mark.parametrize("task", ["math", "pancreas"])
def test_missing_successful_trusted_score_remains_fatal(tmp_path, monkeypatch, task):
    controller = _score_failure_controller(tmp_path, monkeypatch, task)
    result = ExecutionResult(success=True, exit_code=0, timeout_occurred=False,
                             runtime_seconds=2.0, stdout="", stderr="",
                             resource_telemetry={"closure_verified": 1, "resource_status": "completed"})
    controller.execution_backend = SimpleNamespace(run_pipeline=lambda *args, **kwargs: result)
    with pytest.raises(ResourceContainmentFatal):
        controller.evaluate(str(tmp_path / "program.py"), str(tmp_path))


@pytest.mark.parametrize("task", ["math", "pancreas"])
def test_controller_accepts_next_candidate_after_verified_score_resource_failure(tmp_path, monkeypatch, task):
    controller = _score_failure_controller(tmp_path, monkeypatch, task)
    count = 0

    def run_pipeline(phases, *, timeout_seconds):
        nonlocal count
        count += 1
        success = count == 2
        telemetry = {"closure_verified": 1, "resource_status": "completed" if success else "timeout"}
        if success:
            full_data = {"current_solution": {"data": [1, 2]}}
            score_dir = Path(phases[-1]["working_directory"])
            if task == "pancreas":
                output = score_dir / "denoising_pancreas_search_data"
                output.mkdir()
                (output / "search_info.json").write_text(json.dumps(full_data))
            else:
                (score_dir / "trusted_objective.json").write_text(json.dumps({
                    "valid": True, "objective_value": 3.0, "has_solution_data": True,
                }))
                (score_dir / "trusted_solution.json").write_text(json.dumps(full_data))
        else:
            telemetry["failed_phase"] = "score"
        return ExecutionResult(success=success, exit_code=0 if success else -9,
                               timeout_occurred=not success, runtime_seconds=2.0,
                               stdout="", stderr="", resource_telemetry=telemetry)

    controller.execution_backend = SimpleNamespace(run_pipeline=run_pipeline)
    first = controller.evaluate(str(tmp_path / "first.py"), str(tmp_path))
    second = controller.evaluate(str(tmp_path / "second.py"), str(tmp_path))
    assert first.metrics["validity"] == 0 and "reward" not in first.metrics
    assert second.metrics["validity"] == 1 and second.metrics["reward"] == 3


@pytest.mark.parametrize("task", ["ac1", "ac2", "erdos", "n26", "n32"])
def test_real_mathematical_verifier_runs_independently_and_ignores_claimed_score(tmp_path, monkeypatch, task):
    if task.startswith("n"):
        count = int(task[1:])
        problem_type = f"circle_packing_{task}"
        path = ROOT / "openevolve_adapted/examples/circle_packing/evaluators/verify.py"
        construction = [[[0.1 + (i % 6) * 0.15, 0.1 + (i // 6) * 0.15] for i in range(count)], [0.06] * count]
        parameters = {"n_circles": count}
    elif task == "erdos":
        problem_type = "erdos_min_overlap"
        path = ROOT / "openevolve_adapted/examples/erdos_min_overlap/evaluators/verify.py"
        construction = [[0.5] * 8, 0.5, 8]
        parameters = {}
    else:
        label = "first" if task == "ac1" else "second"
        problem_type = f"{label}_autocorrelation_inequality"
        path = ROOT / "openevolve_adapted/examples/ac_inequalities/evaluators/verify.py"
        construction = [0.5] * 8
        parameters = {}
    config = {"time_limit": 1105, "problem_type": problem_type, "core_parameters": parameters}
    monkeypatch.setattr(controller_module, "get_current_problem_config", lambda: config)
    spec = importlib.util.spec_from_file_location(f"isolated_test_{task}_verify", path)
    verifier = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(verifier)
    evaluator = ObjectiveBasedProblemEvaluator(verifier.validate_solution, verifier.compute_objective_value)
    original = {"current_solution": {"data": construction}, "raw_score": 99999, "reward": 99999}
    candidate = tmp_path / "candidate"
    output = candidate / (problem_type + "_search_data")
    output.mkdir(parents=True)
    (output / "search_info.json").write_text(json.dumps(original))
    score = tmp_path / "score"
    score.mkdir()
    program = score / "score.py"
    program.write_text(build_trusted_objective_program(evaluator, config, str(candidate), 1024 * 1024))
    # A real separate interpreter executes unchanged mathematical functions.
    completed = subprocess.run([sys.executable, str(program)], cwd=score,
                               capture_output=True, text=True, timeout=10)
    assert completed.returncode == 0, completed.stderr
    record = json.loads((score / "trusted_objective.json").read_text())
    assert record["valid"] is True
    assert record["objective_value"] == pytest.approx(verifier.compute_objective_value(construction))
    assert record["objective_value"] != 99999
    assert record["has_solution_data"] is True and "full_data" not in record
    assert json.loads((score / "trusted_solution.json").read_bytes()) == original
    assert (score / "trusted_solution.json").read_bytes() == (output / "search_info.json").read_bytes()


@pytest.mark.parametrize("relative,margin", [
    ("openevolve_adapted/examples/ac_inequalities/configs/ac1.yaml", 100),
    ("openevolve_adapted/examples/ac_inequalities/configs/ac2.yaml", 100),
    ("openevolve_adapted/examples/erdos_min_overlap/configs/erdos.yaml", 100),
    ("openevolve_adapted/examples/circle_packing/configs/n26.yaml", 50),
    ("openevolve_adapted/examples/circle_packing/configs/n32.yaml", 50),
])
def test_trusted_score_reuses_each_yaml_outer_margin(tmp_path, monkeypatch, relative, margin):
    config = create_problem_config_from_yaml(str(ROOT / relative)).to_dict()
    config["execution_backend"] = {"type": "slurm_bwrap", "slurm_bwrap": {}}
    controller = object.__new__(isolated_objective_module.IsolatedObjectiveEvaluationController)
    controller.config = config
    controller.base_problem_evaluator = object()
    monkeypatch.setattr(isolated_objective_module, "build_trusted_objective_program", lambda *args: "pass\n")

    def run_pipeline(phases, *, timeout_seconds):
        assert timeout_seconds == config["time_limit"]
        assert phases[1]["timeout_seconds"] == margin
        scientific_input = Path(phases[0]["env_vars"]["OPENEVOLVE_CONFIG_PATH"])
        assert str(scientific_input) in phases[0]["readonly_paths"]
        scientific = yaml.safe_load(scientific_input.read_text())
        assert scientific == {"variables": config["variables"], "evaluator": {"timeout": config["evaluator_timeout"]}}
        assert "llm" not in scientific and "execution_backend" not in scientific
        return SimpleNamespace(success=False, timeout_occurred=False, exit_code=1,
                               resource_telemetry={"failed_phase": "candidate"})

    controller.execution_backend = SimpleNamespace(run_pipeline=run_pipeline)
    controller._run_program(str(tmp_path / "program.py"), str(tmp_path))


@pytest.mark.parametrize("task", ["ac1", "n26"])
def test_full_current_wrapper_and_trusted_scorer_with_only_scientific_yaml(tmp_path, monkeypatch, task):
    from openevolve.evolving_gym.single_task_gym import SingleTaskEvolvingGym

    ac = task == "ac1"
    subdir = "ac_inequalities" if ac else "circle_packing"
    config_path = ROOT / f"openevolve_adapted/examples/{subdir}/configs/{task}.yaml"
    config = create_problem_config_from_yaml(config_path).to_dict()
    config["execution_backend"] = {"type": "slurm_bwrap", "slurm_bwrap": {}}
    config["llm"] = {"api_key": "must-not-reach-candidate"}
    monkeypatch.setattr(controller_module, "get_current_problem_config", lambda: config)
    spec = importlib.util.spec_from_file_location(
        f"full_wrapper_{task}_verify", ROOT / f"openevolve_adapted/examples/{subdir}/evaluators/verify.py",
    )
    verifier = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(verifier)
    evaluator = ObjectiveBasedProblemEvaluator(
        verifier.validate_solution, verifier.compute_objective_value,
        maximize=not ac, reward_func=getattr(verifier, "upstream_reward", float),
    )
    gym = SingleTaskEvolvingGym.__new__(SingleTaskEvolvingGym)
    gym.config = SimpleNamespace(
        template_variables={"PROBLEM_TYPE": config["problem_type"]},
        prompt=SimpleNamespace(builder_ref="openevolve_adapted.examples.ac_inequalities.prompt_builder:build_ac1_prompt"),
    )
    if ac:
        raw = "def propose_candidate(**kwargs):\n    return [0.5] * 8\n"
        wrapper = gym._build_ac_evaluation_code(raw, {"construction": [0.5] * 8})
    else:
        raw = "def run_packing():\n    return [[0.5, 0.5]] * 26, [0.0] * 26, 999999\n"
        wrapper = gym._build_circle_packing_evaluation_code(raw)
    work = tmp_path / "candidate"
    work.mkdir()
    program = work / "program.py"
    program.write_text(wrapper)
    controller = object.__new__(isolated_objective_module.IsolatedObjectiveEvaluationController)
    controller.config = config
    controller.base_problem_evaluator = evaluator

    def pipeline(phases, *, timeout_seconds):
        candidate_output = ""
        for phase in phases:
            # Deliberately do not inherit a parent's OPENEVOLVE_CONFIG_PATH.
            environment = {"PATH": os.environ["PATH"], "PYTHONPATH": str(ROOT / "openevolve_adapted") + ":" + str(ROOT),
                           **phase["env_vars"]}
            if phase["name"] == "candidate":
                assert "must-not-reach-candidate" not in Path(environment["OPENEVOLVE_CONFIG_PATH"]).read_text()
            completed = subprocess.run([sys.executable, phase["program_path"]], cwd=phase["working_directory"],
                                       env=environment, capture_output=True, text=True, timeout=5)
            assert completed.returncode == 0, completed.stderr
            if phase["name"] == "candidate":
                candidate_output = completed.stdout
        return ExecutionResult(True, 0, candidate_output, "", 0.01, False)

    controller.execution_backend = SimpleNamespace(run_pipeline=pipeline)
    result = controller.evaluate(str(program), str(work))
    assert result.metrics["validity"] == result.metrics["correctness"] == 1
    assert result.metrics["raw_score"] == pytest.approx(2.0 if ac else 0.0)
    assert result.metrics["reward"] == pytest.approx(1 / (2 + 1e-8) if ac else 0.0)
