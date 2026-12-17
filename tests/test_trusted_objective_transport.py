"""Exercise mathematical result transport with actual generated score processes.

The local pipeline adapter supplies completed-phase telemetry; this tests data
transport and classification, not Slurm containment or candidate execution.
"""

import importlib.util
import errno
import json
from pathlib import Path
import subprocess
import sys
import threading
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "openevolve_adapted"))

from openevolve.modular_utils import evaluation_controller as controller_module
from openevolve.modular_utils import isolated_objective_evaluation as module
from openevolve.modular_utils.evaluation_controller import ObjectiveBasedProblemEvaluator
from openevolve.modular_utils.resource_containment import ResourceContainmentFatal
from openevolve.modular_utils.execution_result import ExecutionResult
from openevolve.modular_utils.yaml_config_service import create_problem_config_from_yaml


def _controller(tmp_path, monkeypatch, payload, *, maximum=16 * 1024 * 1024,
                remove_artifact=None, replace_candidate_after_score=False):
    config = create_problem_config_from_yaml(
        str(ROOT / "openevolve_adapted/examples/ac_inequalities/configs/ac1.yaml")
    ).to_dict()
    config["execution_backend"] = {
        "type": "slurm_bwrap", "slurm_bwrap": {"max_result_bytes": maximum},
    }
    monkeypatch.setattr(controller_module, "get_current_problem_config", lambda: config)
    spec = importlib.util.spec_from_file_location(
        "transport_ac1_verifier",
        ROOT / "openevolve_adapted/examples/ac_inequalities/evaluators/verify.py",
    )
    verifier = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(verifier)
    controller = object.__new__(module.IsolatedObjectiveEvaluationController)
    controller.config = config
    controller.base_problem_evaluator = ObjectiveBasedProblemEvaluator(
        verifier.validate_solution, verifier.compute_objective_value,
        maximize=False, reward_func=verifier.upstream_reward,
    )
    candidate_directory = tmp_path / "candidate"
    output = candidate_directory / "first_autocorrelation_inequality_search_data"
    output.mkdir(parents=True)
    candidate_file = output / "search_info.json"
    candidate_file.write_bytes(payload)
    observations = {}

    def run_pipeline(phases, *, timeout_seconds):
        score = phases[-1]
        completed = subprocess.run(
            [sys.executable, score["program_path"]], cwd=score["working_directory"],
            capture_output=True, text=True, timeout=10,
        )
        assert completed.returncode == 0, completed.stderr
        score_directory = Path(score["working_directory"])
        record = (score_directory / "trusted_objective.json").read_bytes()
        snapshot = score_directory / "trusted_solution.json"
        observations.update(
            verdict_bytes=record, verdict=json.loads(record),
            snapshot_bytes=snapshot.read_bytes() if snapshot.exists() else None,
        )
        if remove_artifact:
            (score_directory / remove_artifact).unlink()
        if replace_candidate_after_score:
            candidate_file.write_bytes(b'{"current_solution":{"data":[999]}}')
        return ExecutionResult(
            success=True, exit_code=0, timeout_occurred=False, runtime_seconds=0.1,
            stdout=completed.stdout, stderr=completed.stderr,
            resource_telemetry={"closure_verified": 1, "resource_status": "completed"},
        )

    controller.execution_backend = SimpleNamespace(run_pipeline=run_pipeline)
    return controller, candidate_directory, observations, verifier


@pytest.mark.parametrize("kind", ["exponent_metadata", "surrogate_metadata"])
def test_valid_ac1_preserves_original_json_bytes_and_metadata(tmp_path, monkeypatch, kind):
    construction = [1.0] * 32
    if kind == "exponent_metadata":
        # 5.6 MB fits the existing 16 MiB limit; canonical re-encoding was 18.2 MB.
        payload = ('{"current_solution":{"data":' + json.dumps(construction)
                   + '},"extra":[' + ','.join(['1e9'] * 1_400_000) + ']}').encode()
    else:
        payload = json.dumps({
            "current_solution": {"data": construction}, "extra": "\ud800",
        }).encode()
    controller, directory, observed, verifier = _controller(
        tmp_path, monkeypatch, payload, replace_candidate_after_score=True,
    )
    result = controller.evaluate(str(directory / "unused.py"), str(directory))
    assert result.metrics["validity"] == result.metrics["correctness"] == 1
    assert result.metrics["raw_score"] == result.metrics["objective_value"] == 2.0
    assert result.metrics["reward"] == verifier.upstream_reward(2.0)
    assert result.artifacts["search_info"] == json.loads(payload)
    assert result.artifacts["current_solution"]["data"] == construction
    assert observed["snapshot_bytes"] == payload
    assert observed["verdict"]["has_solution_data"] is True
    assert "full_data" not in observed["verdict"]
    assert len(observed["verdict_bytes"]) < 1024


@pytest.mark.parametrize("kind", ["malformed", "oversize", "invalid_utf8", "invalid_construction"])
def test_candidate_input_errors_remain_ordinary_failures(tmp_path, monkeypatch, kind):
    payload = b'{"current_solution":{"data":[-1,-1]},"extra":"kept"}'
    if kind == "malformed":
        payload = b'{"current_solution":'
    elif kind == "oversize":
        payload = b'{"current_solution":{"data":[1]},"extra":"' + b'x' * 256 + b'"}'
    elif kind == "invalid_utf8":
        payload = b'{"extra":"\xff"}'
    controller, directory, observed, _ = _controller(tmp_path, monkeypatch, payload, maximum=128)
    result = controller.evaluate(str(directory / "unused.py"), str(directory))
    assert result.metrics["validity"] == result.metrics["correctness"] == 0
    assert "reward" not in result.metrics and "raw_score" not in result.metrics
    assert observed["verdict"]["valid"] is False
    if kind == "invalid_construction":
        assert observed["snapshot_bytes"] == payload
        assert controller._extract_solution_data(str(directory)) == json.loads(payload)
        assert result.artifacts["error_type"] == "validation_failed"
    else:
        assert observed["snapshot_bytes"] is None
        assert controller._extract_solution_data(str(directory)) == {}


@pytest.mark.parametrize("artifact", ["trusted_objective.json", "trusted_solution.json"])
def test_missing_trusted_artifact_still_raises_infrastructure_failure(tmp_path, monkeypatch, artifact):
    payload = json.dumps({"current_solution": {"data": [1.0] * 32}}).encode()
    controller, directory, _, _ = _controller(tmp_path, monkeypatch, payload, remove_artifact=artifact)
    with pytest.raises(ResourceContainmentFatal, match="Trusted mathematical scorer result is unavailable"):
        controller.evaluate(str(directory / "unused.py"), str(directory))


def test_bounded_unicode_validation_error_does_not_use_candidate_byte_limit(tmp_path, monkeypatch):
    # A synthetic trusted verifier exercises the maximum error encoding width;
    # the success cases above execute the actual AC1 verifier and reward mapping.
    monkeypatch.setattr(module, "_verifier_source", lambda evaluator: (
        'def validate_solution(data):\n    return False, "\\U0001f4a1" * 2000\n'
        'def compute_objective_value(data):\n    raise AssertionError("invalid data scored")\n'
    ))
    payload = b'{"current_solution":{"data":[1]}}'
    controller, directory, observed, _ = _controller(tmp_path, monkeypatch, payload, maximum=64)
    result = controller.evaluate(str(directory / "unused.py"), str(directory))
    assert result.metrics["validity"] == 0 and "reward" not in result.metrics
    assert result.artifacts["error_type"] == "validation_failed"
    assert 20_000 < len(observed["verdict_bytes"]) < module.TRUSTED_OBJECTIVE_RECORD_MAX_BYTES
    assert len(observed["verdict"]["error"]) == 2000


@pytest.mark.parametrize("cleanup_failure", ["eio", "blocked"])
def test_original_fatal_bypasses_both_score_and_candidate_cleanup(tmp_path, monkeypatch, cleanup_failure):
    controller, directory, _, _ = _controller(tmp_path, monkeypatch, b'{}')
    fatal = ResourceContainmentFatal("isolation_start_failed", "original failure")
    staged = []

    def fail(phases, **kwargs):
        staged.append(Path(phases[-1]["working_directory"]))
        raise fatal

    controller.execution_backend.run_pipeline = fail
    # Exercise the universal controller's owned candidate directory as well as
    # the nested trusted score directory. Neither may delay first-fatal delivery.
    original_mkdtemp = controller_module.tempfile.mkdtemp
    def make_directory(*args, **kwargs):
        if kwargs.get("prefix") == "openevolve_exec_":
            return str(directory)
        return original_mkdtemp(*args, **kwargs)
    monkeypatch.setattr(controller_module.tempfile, "mkdtemp", make_directory)
    cleanup_entered, release = threading.Event(), threading.Event()
    def bad_cleanup(*args, **kwargs):
        cleanup_entered.set()
        if cleanup_failure == "blocked":
            release.wait(3)
        raise OSError(errno.EIO, "cleanup unavailable")

    monkeypatch.setattr(module.TrustedTemporaryDirectory, "cleanup", bad_cleanup)
    monkeypatch.setattr(controller_module.shutil, "rmtree", bad_cleanup)
    caught, done = [], threading.Event()
    def evaluate():
        try:
            controller.evaluate(str(directory / "unused.py"))
        except BaseException as exc:
            caught.append(exc)
        finally:
            done.set()

    worker = threading.Thread(target=evaluate, daemon=True)
    worker.start()
    try:
        assert done.wait(1), "temporary cleanup blocked fatal propagation"
        assert caught == [fatal]
        assert not cleanup_entered.is_set()
        assert str(staged[0]) in fatal.diagnostics["retained_trusted_directories"]
        assert fatal.diagnostics["retained_candidate_directory"] == str(directory)
    finally:
        release.set()
        worker.join(4)


def test_trusted_staging_io_failure_does_not_become_a_candidate_penalty(tmp_path, monkeypatch):
    controller, directory, _, _ = _controller(tmp_path, monkeypatch, b'{}')
    original_write = Path.write_text
    def fail_scientific_input(path, *args, **kwargs):
        if path.name == "task-input.yaml":
            raise OSError(errno.EIO, "trusted staging unavailable", str(path))
        return original_write(path, *args, **kwargs)
    monkeypatch.setattr(Path, "write_text", fail_scientific_input)
    with pytest.raises(ResourceContainmentFatal) as caught:
        controller.evaluate(str(directory / "unused.py"), str(directory))
    assert caught.value.reason_code == "trusted_objective_io_failed"
    assert caught.value.diagnostics["errno"] == errno.EIO
    retained = caught.value.diagnostics["retained_trusted_directories"]
    assert len(retained) == 1 and Path(retained[0]).is_dir()
