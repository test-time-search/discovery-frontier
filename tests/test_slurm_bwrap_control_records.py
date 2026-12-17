"""Round-trip actual captured logs through the trusted control-file boundary."""
import json
from types import SimpleNamespace

import pytest

from openevolve.modular_utils import slurm_bwrap_backend as backend
from openevolve.modular_utils import slurm_bwrap_runner as runner
from openevolve.modular_utils.resource_containment import ResourceContainmentFatal
from openevolve.modular_utils.slurm_bwrap_backend import (
    _read_control,
    _result_control_limit,
)


@pytest.mark.parametrize("limit", [65536, 262144])
@pytest.mark.parametrize("byte", [b"\x00", b"\xff"])
@pytest.mark.parametrize("extra", [0, 8192])
def test_control_record_accepts_both_escaped_streams(tmp_path, limit, byte, extra):
    capture = runner.Capture(limit)
    raw = byte * (limit + extra)
    for offset in range(0, len(raw), 4096):
        capture.add(raw[offset:offset + 4096])
    expected = (byte * (limit // 2)
                + (b"\n... output truncated ...\n" if extra else b"")
                + byte * (limit // 2)).decode("utf-8", errors="replace")
    path = tmp_path / "result.json"
    runner.write_json(path, {
        "status": "completed", "returncode": 0,
        "stdout": capture.text(), "stderr": capture.text(),
        "stdout_bytes": capture.total, "stderr_bytes": capture.total,
        "telemetry": {"resource_containment_verified": 1},
    })

    record = _read_control(path, _result_control_limit(limit))

    assert record["stdout"] == record["stderr"] == expected
    assert record["stdout_bytes"] == record["stderr_bytes"] == len(raw)
    assert record["telemetry"]["resource_containment_verified"] == 1
    if limit == 262144:
        # This actual control record exceeded the previous reader allowance.
        assert path.stat().st_size > max(1048576, limit * 8)


def test_control_record_still_rejects_oversized_input(tmp_path):
    path = tmp_path / "result.json"
    path.write_bytes(b" " * 101)
    with pytest.raises(RuntimeError, match="oversized sandbox control record"):
        _read_control(path, 100)


def _failed_start(monkeypatch, tmp_path, *, log, runner_result=None, matching_token=True):
    control = tmp_path / "control"
    control.mkdir()
    program = tmp_path / "program.py"
    program.write_text("raise AssertionError('candidate must not run')")
    monkeypatch.setenv("SLURM_JOB_ID", "545699")
    monkeypatch.setenv("SLURMD_NODENAME", "dgx079")
    for key in ("SLURM_HET_SIZE", "TT_CPU_POOL_HET_GROUP", "TT_CPU_POOL_STOP_FILE",
                "TT_CPU_POOL_CLOSURE_LEDGER"):
        monkeypatch.delenv(key, raising=False)
    monkeypatch.setattr(backend.shutil, "which", lambda name: "/usr/bin/srun")
    monkeypatch.setattr(backend.tempfile, "mkdtemp", lambda **kwargs: str(control))

    class ExitedLauncher:
        returncode = 1 if runner_result is None else 0

        def __init__(self, command, **kwargs):
            assert command[-1] == str(control)
            kwargs["stdout"].write(log.encode())
            if runner_result is not None:
                request = json.loads((control / "request.json").read_text())
                runner.write_json(control / "result.json", {
                    **runner_result,
                    "token": request["token"] if matching_token else "unrelated-request-token",
                })

        def poll(self):
            return self.returncode

    monkeypatch.setattr(backend.subprocess, "Popen", ExitedLauncher)
    monkeypatch.setattr(backend.subprocess, "run", lambda *a, **k: SimpleNamespace(returncode=0, stdout=""))
    config = backend.SlurmBwrapExecutionBackendConfig(
        python_executable="/usr/bin/python3", runtime_roots=[],
        step_cpus=1, logical_cpus=2, memory_mb=0,
    )
    with pytest.raises(ResourceContainmentFatal) as failure:
        backend.SlurmBwrapExecutionBackend(config).run_program(str(program), str(tmp_path), 1)
    assert failure.value.reason_code == "step_start_failed"
    assert control.exists()  # Failure evidence must survive the backend's finally.
    assert not (control / "started.json").exists()
    return failure.value, control


def test_failed_srun_exposes_bounded_launch_error_in_exception_message(monkeypatch, tmp_path):
    error = "srun: fatal: _start_msg_tree_internal: pthread_create error Resource temporarily unavailable"
    failure, control = _failed_start(monkeypatch, tmp_path, log=error + "\n" + "x" * 20000 + "UNREAD_TAIL")
    assert error in str(failure)
    assert "node=dgx079" in str(failure) and "launcher_exit=1" in str(failure)
    assert str(control) in str(failure)
    token = json.loads((control / "request.json").read_text())["token"]
    assert token in str(failure) and failure.diagnostics["request_token"] == token
    assert len(failure.diagnostics["launcher_log"].encode()) == 8192
    assert len(str(failure)) < 5000 and "UNREAD_TAIL" not in str(failure)
    assert failure.diagnostics["component_job_id"] == "545699"


@pytest.mark.parametrize("matching_token", [True, False])
def test_pre_ready_runner_fatal_is_diagnostic_only_for_matching_request(monkeypatch, tmp_path, matching_token):
    error = "step has no finite memory.max; isolation unavailable"
    failure, _ = _failed_start(
        monkeypatch, tmp_path, log="", matching_token=matching_token,
        runner_result={"fatal": "isolation_infrastructure_error", "stderr": error},
    )
    assert "launcher_exit=0" in str(failure)
    assert (error in str(failure)) is matching_token
    assert ("runner_fatal" in failure.diagnostics) is matching_token
    assert failure.diagnostics["closure_verified"] == 1
    assert not failure.diagnostics.get("launch_retry_safe")
