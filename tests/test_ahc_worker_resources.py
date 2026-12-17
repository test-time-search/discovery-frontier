from __future__ import annotations

import importlib.util
import json
import os
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace

import pytest


ROOT = Path(__file__).resolve().parents[1]
AHC = ROOT / "openevolve_adapted/examples/ahc"


def _load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def evaluator(monkeypatch, tmp_path):
    monkeypatch.syspath_prepend(str(ROOT / "openevolve_adapted"))
    monkeypatch.setenv("OPENEVOLVE_CONFIG_PATH", str(AHC / "configs/ahc058.yaml"))
    module = _load_module("ahc_worker_resources", AHC / "evaluators/evaluator_modular.py")
    monkeypatch.setenv("AHC_PYTHON", sys.executable)
    monkeypatch.setattr(module, "ensure_gpp12_shim", lambda: tmp_path)
    monkeypatch.setattr(module, "TASK_DIR", tmp_path)
    (tmp_path / "evaluators").mkdir()
    return module


def _run_script(evaluator, tmp_path, source):
    (tmp_path / "evaluators/_evaluator_worker.py").write_text(source)
    program = tmp_path / "program.cpp"
    program.write_text("int main() { return 0; }\n")
    result = evaluator._run_worker_evaluation(str(program), "ahc058", str(tmp_path), 2)
    assert not list(tmp_path.glob("ahc_worker_result_*.json"))
    return result


def test_real_worker_subprocess_gets_polars_cap_without_changing_parent(evaluator, monkeypatch, tmp_path):
    monkeypatch.setenv("POLARS_MAX_THREADS", "200")
    result = _run_script(evaluator, tmp_path, """
import json, os, sys
from pathlib import Path
payload = {
    'ok': True,
    'metrics': {'validity': 1, 'correctness': 1, 'raw_score': 3000000, 'reward': 1},
    'artifacts': {'polars_threads': os.environ.get('POLARS_MAX_THREADS'),
                  'ray_imported': str('ray' in sys.modules),
                  'torch_imported': str('torch' in sys.modules)},
}
Path(sys.argv[sys.argv.index('--output-json') + 1]).write_text(json.dumps(payload))
""")
    assert result.metrics["raw_score"] == 3000000
    assert result.artifacts["polars_threads"] == "1"
    assert result.artifacts["ray_imported"] == "False"
    assert result.artifacts["torch_imported"] == "False"
    assert os.environ["POLARS_MAX_THREADS"] == "200"


def test_local_worker_drops_training_ray_and_bounds_native_pools(evaluator, monkeypatch):
    monkeypatch.setenv("AHC_EXECUTION_MODE", "local")
    monkeypatch.setenv("RAY_ADDRESS", "training-cluster:12345")
    monkeypatch.setenv("OPENBLAS_NUM_THREADS", "224")
    env = evaluator._worker_env()
    assert "RAY_ADDRESS" not in env
    assert env["OPENBLAS_NUM_THREADS"] == "1"
    assert os.environ["RAY_ADDRESS"] == "training-cluster:12345"


def test_missing_json_thread_failure_is_infrastructure_failure(evaluator, tmp_path):
    result = _run_script(evaluator, tmp_path, """
import sys
print('could not spawn threads: ThreadPoolBuildError Os 11 Resource temporarily unavailable', file=sys.stderr)
raise SystemExit(1)
""")
    assert result.artifacts["infrastructure_status"] == "failed"
    assert result.artifacts["error_type"] == "ahc_worker_thread_resource_exhausted"
    assert result.artifacts["worker_exit_code"] == "1"
    assert "ThreadPoolBuildError" in result.artifacts["worker_stderr"]
    assert result.metrics["program_exit_code"] == 0
    assert result.metrics["raw_score"] is None
    assert "ahc_ale_bench_executed" not in result.metrics


def test_normal_invalid_candidate_is_not_infrastructure_failure(evaluator, tmp_path):
    result = _run_script(evaluator, tmp_path, """
import json, sys
from pathlib import Path
payload = {'ok': False, 'error': 'Invalid code: missing main function', 'artifacts': {}}
Path(sys.argv[sys.argv.index('--output-json') + 1]).write_text(json.dumps(payload))
""")
    assert result.metrics["correctness"] == 0
    assert result.metrics["reward"] == 0
    assert "infrastructure_status" not in result.artifacts


def test_malformed_worker_json_is_infrastructure_failure(evaluator, tmp_path):
    result = _run_script(evaluator, tmp_path, """
import sys
from pathlib import Path
Path(sys.argv[sys.argv.index('--output-json') + 1]).write_text('[]')
""")
    assert result.artifacts["infrastructure_status"] == "failed"
    assert result.artifacts["error_type"] == "ahc_worker_invalid_output"
    assert result.artifacts["worker_exit_code"] == "0"


def test_timeout_bytes_preserve_worker_diagnostics(evaluator, monkeypatch, tmp_path):
    def timeout(*args, **kwargs):
        raise evaluator.subprocess.TimeoutExpired(args[0], 540, output=b"worker output", stderr=b"worker stderr")

    monkeypatch.setattr(evaluator.subprocess, "run", timeout)
    result = _run_script(evaluator, tmp_path, "")
    assert result.artifacts["error_type"] == "ahc_worker_timeout"
    assert result.artifacts["worker_stderr"] == "worker stderr"
    assert result.artifacts["worker_stdout"] == "worker output"
    assert result.metrics["program_timeout"] == 0


@pytest.mark.parametrize("exception_cls", [RuntimeError, type("PanicException", (BaseException,), {}), KeyboardInterrupt])
def test_worker_emits_json_for_python_errors_and_rust_panics(exception_cls, monkeypatch, tmp_path):
    worker = _load_module("ahc_actual_worker_resources", AHC / "evaluators/_evaluator_worker.py")
    task_module = ModuleType("openevolve_adapted.examples.ahc.lib.eval_task")

    def fail(*args, **kwargs):
        raise exception_cls("ThreadPoolBuildError: Resource temporarily unavailable")

    task_module.run_ale_bench_task = fail
    monkeypatch.setitem(sys.modules, task_module.__name__, task_module)
    program = tmp_path / "program.cpp"
    program.write_text("int main() {}")
    output = tmp_path / "result.json"
    monkeypatch.setattr(sys, "argv", ["worker", "--program-path", str(program), "--problem-id", "ahc058",
                                    "--temp-dir", str(tmp_path), "--output-json", str(output)])
    if exception_cls is KeyboardInterrupt:
        with pytest.raises(KeyboardInterrupt):
            worker.main()
        assert not output.exists()
        return
    assert worker.main() == 1
    payload = json.loads(output.read_text())
    assert payload["ok"] is False
    assert payload["artifacts"]["infrastructure_status"] == "failed"
    assert payload["artifacts"]["exception_class"] == exception_cls.__name__
    assert "ThreadPoolBuildError" in payload["error"]


@pytest.mark.parametrize("infrastructure_failed", [False, True])
def test_ahc_failure_record_distinguishes_candidate_and_worker(infrastructure_failed, monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT / "openevolve_adapted"))
    from openevolve.evolving_gym.single_task_gym import SingleTaskEvolvingGym

    failures, evidence = [], []
    gym = SimpleNamespace(
        _tt_sampler=SimpleNamespace(get_state=lambda _: object()),
        _active_tt_discover_family=lambda: None,
        _tt_record_failure=lambda context, **kw: failures.append(kw) or [],
        tt_execution_evidence_v2_enabled=True,
    )
    monkeypatch.setattr(SingleTaskEvolvingGym, "_record_tt_execution_evidence_v2_child",
                        lambda self, **kw: evidence.append(kw))
    artifacts = ({"infrastructure_status": "failed", "error_type": "ahc_worker_thread_resource_exhausted"}
                 if infrastructure_failed else {"error": "Invalid code: missing main function"})
    status = SingleTaskEvolvingGym._tt_update_from_result(
        gym, {"state_id": "parent"}, SimpleNamespace(id="child"), {"correctness": 0.0}, artifacts,
    )
    assert status == "rejected_recorded"
    assert failures[0]["evaluation_completed"] is not infrastructure_failed
    assert bool(failures[0]["infra_error_phase"]) is infrastructure_failed
    assert evidence[0]["evaluation_status"] == ("not_completed" if infrastructure_failed else "completed")
    assert evidence[0]["infrastructure_status"] == ("failed" if infrastructure_failed else "ok")
    expected_error = "ahc_worker_thread_resource_exhausted" if infrastructure_failed else "correctness_nonpositive"
    assert evidence[0]["error_type"] == expected_error
    assert artifacts["tt_batch_audit"]["error_type"] == expected_error
