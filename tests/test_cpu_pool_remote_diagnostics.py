"""Remote evidence is archived on its originating worker, outside control flow."""
import json
from pathlib import Path
import time

import pytest

import test_cpu_pool_worker_failure as base
from test_cpu_pool_worker_failure import worker
from openevolve.modular_utils import cpu_pool, execution_diagnostics
from openevolve.modular_utils.resource_containment import ResourceContainmentFatal


_EVALUATOR = '''
import json, os
from pathlib import Path
from openevolve.evaluation_result import EvaluationResult
from openevolve.modular_utils import slurm_bwrap_backend as backend
from openevolve.modular_utils.resource_containment import ResourceContainmentFatal

def evaluate(program_path, temp_dir=None):
    work = Path(temp_dir)
    mode = Path(program_path).read_text().strip()
    backend._pool_event(work.name, "opened")
    (work / "started").touch()
    try:
        if mode == "remote_failure":
            local = Path(os.environ["TT_CPU_POOL_STOP_FILE"]).parent
            control, prepare = local / "origin-control", local / "origin-prepare"
            control.mkdir()
            prepare.mkdir()
            records = {
                "request.json": {"token": "source-token", "source_only": "original request"},
                "started.json": {"step_id": "102.7", "source_only": "original startup"},
                "result.json": {"failed_phase": "prepare", "source_only": "original result"},
            }
            for name, record in records.items():
                (control / name).write_text(json.dumps(record))
            (control / "launcher.log").write_text("original worker launcher log\\n")
            progress = prepare / "preparation_progress.json"
            progress.write_text(json.dumps({"stage": "load", "completed_seconds": {"imports": 2.5}}))
            raise ResourceContainmentFatal(
                "denoising_trusted_phase_failed", "original remote prepare failure",
                diagnostics={"control_dir": str(control), "preparation_progress_path": str(progress),
                             "failed_phase": "prepare", "detail": "x" * 3000},
            )
        while not backend._cpu_pool_cancelled.wait(.01):
            pass
        return EvaluationResult(
            {"execution_telemetry_v1_closure_verified": 1, "raw_score": .75},
            {"execution_telemetry_v1": {"backend": "slurm_bwrap_v1", "closure_verified": 1,
                                       "cpuset_cpus": [1, 113], "node": "worker-node"}},
        )
    finally:
        backend._pool_event(work.name, "closed")
'''


_WORKER_INSTRUMENTATION = '''
original_path_open = Path.open
original_mkstemp = cpu_pool.tempfile.mkstemp

def source_open(path, *args, **kwargs):
    mode = args[0] if args else kwargs.get("mode", "r")
    source = path.parent.name in {"origin-control", "origin-prepare"}
    if source and "r" in mode:
        with original_path_open(root / "source_read_attempts", "a") as stream:
            stream.write(str(path) + "\\n")
        if options.get("block_source_read") == path.name:
            (root / "source_read_blocked").touch()
            threading.Event().wait()
    return original_path_open(path, *args, **kwargs)

def archive_mkstemp(*args, **kwargs):
    if options.get("block_archive_write") and Path(kwargs.get("dir", "/")) == control / "node-0":
        (root / "archive_write_blocked").touch()
        threading.Event().wait()
    return original_mkstemp(*args, **kwargs)

Path.open = source_open
cpu_pool.tempfile.mkstemp = archive_mkstemp
'''


@pytest.fixture
def remote_worker(worker, monkeypatch):
    monkeypatch.setattr(base, "_EVALUATOR", _EVALUATOR)
    entrypoint = "raise SystemExit(cpu_pool._worker(control))"
    assert base._WORKER.count(entrypoint) == 1
    monkeypatch.setattr(base, "_WORKER", base._WORKER.replace(entrypoint, _WORKER_INSTRUMENTATION + "\n" + entrypoint))
    return worker


def _fatal(run):
    fatal = base.events(run, "fatal")
    assert len(fatal) == 1
    assert fatal[0]["fatal"]["reason_code"] == "denoising_trusted_phase_failed"
    return fatal[0]["fatal"]


def _manager_failure(run):
    """Exercise the real manager's compact-locator reconstruction."""
    pool = object.__new__(cpu_pool.CpuPool)
    pool.config = {"extra_nodes": 1}
    pool.nodes = {0: "manager-node", 1: "worker-node"}
    pool.control = run.control
    pool._worker_failures = {}
    captured = []
    pool.abort = lambda reason, *, failure: captured.append(failure)
    pool._worker_event(base.events(run, "fatal")[0])
    assert len(captured) == 1
    return captured[0]


def test_origin_worker_archives_control_and_progress_when_manager_cannot_read_worker_tmp(remote_worker, tmp_path, monkeypatch):
    run = remote_worker({"original": "remote_failure"})
    base.finish(run)
    fatal = _fatal(run)
    archive = run.node / "first_failure.json"
    assert fatal["diagnostics"]["remote_diagnostics_rank"] == 0
    propagated = _manager_failure(run)
    diagnostics = propagated.diagnostics
    assert diagnostics["remote_diagnostics_path"] == str(archive)
    assert diagnostics["diagnostics_origin_node"] == "worker-node"
    record = json.loads(archive.read_text())
    assert record["reason_code"] == "denoising_trusted_phase_failed"
    evidence = record["diagnostics"]
    assert evidence["control_records"]["request.json"]["source_only"] == "original request"
    assert evidence["control_records"]["started.json"]["step_id"] == "102.7"
    assert evidence["control_records"]["result.json"]["failed_phase"] == "prepare"
    assert evidence["control_records"]["launcher.log"] == "original worker launcher log\n"
    assert evidence["preparation_progress"] == {"stage": "load", "completed_seconds": {"imports": 2.5}}
    assert evidence["detail"] == "x" * 3000

    # A real manager receives only a compact control frame. Even if the full
    # failure later supplies local paths, it must never interpret them locally.
    local_root = Path((run.root / "local_root").read_text())
    open_path = Path.open

    def manager_open(path, *args, **kwargs):
        assert not path.is_relative_to(local_root), "manager tried to read a worker-local path"
        return open_path(path, *args, **kwargs)

    monkeypatch.setattr(Path, "open", manager_open)
    failure = ResourceContainmentFatal(fatal["reason_code"], fatal["message"], diagnostics={
        **diagnostics, "control_dir": str(local_root / "origin-control"),
        "preparation_progress_path": str(local_root / "origin-prepare/preparation_progress.json"),
    })
    manager_record = execution_diagnostics.persist_first_failure(failure, tmp_path / "manager-diagnostics")
    assert manager_record is not None
    retained = json.loads(manager_record.read_text())["diagnostics"]
    assert retained["remote_diagnostics_path"] == str(archive)
    assert retained["diagnostics_origin_node"] == "worker-node"
    assert "control_records" not in retained and "preparation_progress" not in retained


@pytest.mark.parametrize("options, marker", [
    ({"block_source_read": "request.json"}, "source_read_blocked"),
    ({"block_source_read": "preparation_progress.json"}, "source_read_blocked"),
    ({"block_archive_write": True}, "archive_write_blocked"),
])
def test_permanent_diagnostic_io_block_does_not_delay_fatal_stopped_or_worker_exit(remote_worker, options, marker):
    start = time.monotonic()
    run = remote_worker({"original": "remote_failure"}, **options)
    base.finish(run)
    assert time.monotonic() - start < 4
    fatal = _fatal(run)
    assert fatal["diagnostics"]["remote_diagnostics_rank"] == 0
    propagated = _manager_failure(run)
    assert propagated.diagnostics["remote_diagnostics_path"] == str(run.node / "first_failure.json")
    assert propagated.diagnostics["diagnostics_origin_node"] == "worker-node"
    assert (run.root / marker).is_file()
    assert not (run.node / "first_failure.json").exists()
    assert base.events(run, "stopped")[-1]["closure_verified"] is True


def test_echoed_manager_stop_keeps_origin_pointer_without_reading_other_nodes_tmp(remote_worker):
    run = remote_worker({"running": "wait"})
    base.wait_for(lambda: (run.root / "work/running/started").exists(), run)
    source_archive = "/shared/source-node/first_failure.json"
    run.channel.stop({"request_id": "original-request", "fatal": {
        "reason_code": "denoising_trusted_phase_failed", "message": "original remote prepare failure",
        "diagnostics": {"diagnostics_origin_node": "source-node", "remote_diagnostics_path": source_archive,
                        "remote_diagnostics_rank": 1,
                        "control_dir": "/tmp/origin-control",
                        "preparation_progress_path": "/tmp/origin-prepare/preparation_progress.json"},
    }})
    base.finish(run)
    fatal = _fatal(run)
    assert fatal["diagnostics"]["diagnostics_origin_node"] == "source-node"
    assert fatal["diagnostics"]["remote_diagnostics_path"] == source_archive
    assert not (run.root / "source_read_attempts").exists()
    assert not (run.node / "first_failure.json").exists()
