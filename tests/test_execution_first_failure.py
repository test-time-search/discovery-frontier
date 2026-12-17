"""The originating trusted failure must survive cleanup and competing errors."""

from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import shutil
import subprocess
import sys
import textwrap
from types import SimpleNamespace

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "openevolve_adapted"))
from openevolve.modular_utils import execution_diagnostics as diagnostics
from openevolve.modular_utils.resource_containment import ResourceContainmentFatal


@pytest.mark.parametrize("blocked_operation", ["logging_handler", "diagnostic_storage"])
def test_fatal_diagnostic_daemon_does_not_block_interpreter_exit(tmp_path, blocked_operation):
    """Natural exit includes logging.shutdown; a returned shutdown is insufficient."""
    script = textwrap.dedent('''
        from pathlib import Path
        import json
        import logging
        import sys
        import threading

        sys.path.insert(0, sys.argv[1])
        from openevolve.config import EvaluatorConfig
        from openevolve.evaluator import Evaluator
        from openevolve.modular_utils import execution_diagnostics
        from openevolve.modular_utils.resource_containment import ResourceContainmentFatal

        root = Path(sys.argv[2])
        operation = sys.argv[3]
        evaluation_file = root / "evaluate.py"
        evaluation_file.write_text("def evaluate(path, temp_dir=None): return {}\\n")
        evaluator = Evaluator(
            EvaluatorConfig(timeout=30, max_retries=0, cascade_evaluation=False),
            str(evaluation_file), diagnostics_dir=str(root / "diagnostics"),
            execution_backend_config={"type": "slurm_bwrap", "slurm_bwrap": {
                "python_executable": sys.executable, "runtime_roots": [],
                "step_cpus": 1, "logical_cpus": 2, "memory_mb": 0,
                "cleanup_timeout_seconds": .1,
            }},
        )
        entered_handler, entered_storage = threading.Event(), threading.Event()
        never_released = threading.Event()

        class BlockingHandler(logging.Handler):
            def emit(self, record):
                entered_handler.set()
                # Handler.handle owns its lock here. Do not release it before
                # natural interpreter exit: that masked the original bug.
                never_released.wait()

        log = logging.getLogger("openevolve.evaluator")
        log.addHandler(BlockingHandler())
        log.setLevel(logging.INFO)
        log.propagate = False

        if operation == "diagnostic_storage":
            def blocked_fsync(fd):
                entered_storage.set()
                never_released.wait()
            execution_diagnostics.os.fsync = blocked_fsync

        failure = ResourceContainmentFatal("prepare_failed", "original failure")
        evaluator._abort_cpu_pool("prepare_failed", failure=failure)
        assert evaluator._execution_scope.cancelled.is_set()
        if operation == "diagnostic_storage":
            assert entered_storage.wait(1)
        evaluator.shutdown(wait=True)
        assert not entered_handler.is_set(), "diagnostics must not acquire logging handler locks"
        if operation == "diagnostic_storage":
            assert evaluator._execution_failure_writer.is_alive()
            assert failure.diagnostics["failure_record_status"] == "pending"
        else:
            assert not evaluator._execution_failure_writer.is_alive()
            record = json.loads(Path(failure.diagnostics["failure_record_path"]).read_text())
            assert record["reason_code"] == "prepare_failed"
            assert failure.diagnostics["failure_record_status"] == "written"
        print("CHILD_MAIN_FINISHED", flush=True)
        # Deliberately no os._exit, handler removal, logging.shutdown override,
        # event release or daemon join: subprocess completion proves real exit.
    ''')
    completed = subprocess.run(
        [sys.executable, "-c", script, str(Path(__file__).resolve().parents[1] / "openevolve_adapted"),
         str(tmp_path), blocked_operation],
        capture_output=True, text=True, timeout=7,
    )
    assert completed.returncode == 0, completed.stderr
    assert completed.stdout.strip() == "CHILD_MAIN_FINISHED"


def test_failure_snapshot_survives_supervisor_and_staging_cleanup(tmp_path):
    control = tmp_path / "control"
    control.mkdir()
    (control / "request.json").write_text(json.dumps({"token": "request-1", "timeout_seconds": 530}))
    (control / "started.json").write_text(json.dumps({"step_id": "123.4"}))
    (control / "result.json").write_text(json.dumps({"success": False, "exit_code": -9}))
    (control / "launcher.log").write_text("trusted launcher output")
    result = SimpleNamespace(
        success=False, exit_code=-9, timeout_occurred=True, runtime_seconds=530.01,
        stdout="", stderr="Fontconfig warning", resource_telemetry={
            "failed_phase": "prepare", "resource_status": "timeout", "control_dir": str(control),
            "phases": [{"name": "prepare", "execution_seconds": 530.01, "exit_code": -9}],
        },
    )
    source = "# trusted source\n" * 1000
    snapshot = diagnostics.execution_failure_diagnostics(result, trusted_programs={
        "prepare": source, "score": "# scorer", "candidate": "must not be archived",
    })
    exc = ResourceContainmentFatal("denoising_trusted_phase_failed", "prepare timed out", diagnostics=snapshot)
    path = diagnostics.persist_first_failure(exc, tmp_path / "durable")
    shutil.rmtree(control)
    record = json.loads(path.read_text())
    saved = record["diagnostics"]
    assert saved["failed_phase"] == "prepare"
    assert saved["exit_code"] == -9 and saved["timeout_occurred"] is True
    assert saved["control_records"]["request.json"]["timeout_seconds"] == 530
    assert saved["control_records"]["launcher.log"] == "trusted launcher output"
    assert saved["trusted_programs"]["prepare"] == source
    assert "candidate" not in saved["trusted_programs"]
    assert exc.diagnostics["failure_record_path"] == str(path)


def test_cleanup_and_sibling_failures_cannot_overwrite_first_failure(tmp_path):
    first = ResourceContainmentFatal("prepare_failed", "original", diagnostics={"step_id": "123.4"})
    path = diagnostics.persist_first_failure(first, tmp_path)
    original = path.read_bytes()
    with ThreadPoolExecutor(8) as executor:
        results = list(executor.map(lambda i: diagnostics.persist_first_failure(
            ResourceContainmentFatal("cleanup_failed", str(i)), tmp_path), range(32)))
    assert all(result == path for result in results)
    assert path.read_bytes() == original
    assert list(tmp_path.iterdir()) == [path]


def test_racing_first_writers_publish_one_complete_record(tmp_path):
    with ThreadPoolExecutor(8) as executor:
        list(executor.map(lambda i: diagnostics.persist_first_failure(
            ResourceContainmentFatal("prepare_failed", f"failure-{i}", diagnostics={"request": i}), tmp_path), range(24)))
    record = json.loads((tmp_path / "first_failure.json").read_text())
    assert record["message"] == f"failure-{record['diagnostics']['request']}"
    assert len(list(tmp_path.iterdir())) == 1


def test_diagnostic_storage_failure_preserves_exception(tmp_path, monkeypatch):
    exc = ResourceContainmentFatal("prepare_failed", "original")
    def fail(*args, **kwargs):
        raise OSError("diagnostic filesystem unavailable")
    monkeypatch.setattr(diagnostics.os, "link", fail)
    assert diagnostics.persist_first_failure(exc, tmp_path) is None
    assert str(exc) == "original" and exc.reason_code == "prepare_failed"
    assert "filesystem unavailable" in exc.diagnostics["failure_record_error"]
    assert list(tmp_path.iterdir()) == []


def test_nonfinite_and_large_telemetry_is_bounded_without_losing_identity(tmp_path):
    exc = ResourceContainmentFatal("prepare_failed", "original", diagnostics={
        "failed_phase": "prepare", "runtime_seconds": float("inf"),
        "resource_status": "timeout", "exit_code": -9,
        "large": {str(i): "界" * 100000 for i in range(200)},
    })
    path = diagnostics.persist_first_failure(exc, tmp_path)
    assert path.stat().st_size <= diagnostics._RECORD_LIMIT
    record = json.loads(path.read_text())
    assert record["diagnostics"]["failed_phase"] == "prepare"
    assert record["diagnostics"]["exit_code"] == -9
    assert record["diagnostics"]["runtime_seconds"] == "inf"
    assert record["diagnostics_truncated"] is True


def test_missing_control_records_do_not_prevent_failure_snapshot(tmp_path):
    result = SimpleNamespace(resource_telemetry={"control_dir": str(tmp_path / "deleted")})
    snapshot = diagnostics.execution_failure_diagnostics(result)
    assert "control_records" not in snapshot
    exc = ResourceContainmentFatal("prepare_failed", "original", diagnostics=snapshot)
    record = json.loads(diagnostics.persist_first_failure(exc, tmp_path / "durable").read_text())
    assert all("read_error" in value for value in record["diagnostics"]["control_records"].values())


def test_failure_snapshot_defers_diagnostic_reads_until_persistence(tmp_path, monkeypatch):
    progress_path = tmp_path / "preparation_progress.json"
    progress_path.write_text(json.dumps({"stage": "load", "completed_seconds": {"imports": 12}}))
    result = SimpleNamespace(resource_telemetry={
        "control_dir": str(tmp_path), "preparation_progress_path": str(progress_path),
    })
    with monkeypatch.context() as guard:
        def unexpected_read(*args, **kwargs):
            pytest.fail("fatal propagation attempted filesystem I/O")
        guard.setattr(Path, "open", unexpected_read)
        snapshot = diagnostics.execution_failure_diagnostics(result)
    exc = ResourceContainmentFatal("prepare_failed", "original", diagnostics=snapshot)
    record = json.loads(diagnostics.persist_first_failure(exc, tmp_path / "durable").read_text())
    assert record["reason_code"] == "prepare_failed"
    assert record["diagnostics"]["preparation_progress"] == {
        "stage": "load", "completed_seconds": {"imports": 12},
    }


def test_bounded_stderr_keeps_the_last_error_after_many_warnings():
    result = SimpleNamespace(stderr="first warning\n" + "warning\n" * 10000 + "last traceback")
    snapshot = diagnostics.execution_failure_diagnostics(result)
    assert len(snapshot["stderr"]) <= diagnostics._TEXT_LIMIT
    assert snapshot["stderr"].startswith("first warning")
    assert snapshot["stderr"].endswith("last traceback")


def test_manager_keeps_remote_archive_reference_without_opening_worker_paths(tmp_path, monkeypatch):
    worker = tmp_path / "worker-local"
    worker.mkdir()
    (worker / "launcher.log").write_text("original worker launcher log")
    (worker / "preparation_progress.json").write_text('{"stage":"load"}')
    shared = tmp_path / "shared" / "node-0"
    failure = ResourceContainmentFatal("prepare_failed", "original", diagnostics={
        "control_dir": str(worker),
        "preparation_progress_path": str(worker / "preparation_progress.json"),
        "remote_diagnostics_rank": 0,
        "remote_diagnostics_path": str(shared / "first_failure.json"),
        "diagnostics_origin_node": "worker-node",
    })
    original_open = Path.open
    def manager_open(path, *args, **kwargs):
        assert not path.is_relative_to(worker), "manager tried to read another node's local paths"
        return original_open(path, *args, **kwargs)
    with monkeypatch.context() as guard:
        guard.setattr(Path, "open", manager_open)
        manager_path = diagnostics.persist_first_failure(failure, tmp_path / "manager")
    record = json.loads(manager_path.read_text())
    assert record["diagnostics"]["remote_diagnostics_path"] == str(shared / "first_failure.json")
    assert "control_records" not in record["diagnostics"]
    assert "preparation_progress" not in record["diagnostics"]
    source_path = diagnostics.persist_first_failure(failure, shared, read_local_files=True)
    source = json.loads(source_path.read_text())
    assert source["reason_code"] == "prepare_failed"
    assert source["diagnostics"]["control_records"]["launcher.log"] == "original worker launcher log"
    assert source["diagnostics"]["preparation_progress"] == {"stage": "load"}
