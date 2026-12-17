"""Exercise startup/exit ordering through real pipes and the actual phase loop."""
import json
import os
from pathlib import Path

import pytest

from openevolve.modular_utils import slurm_bwrap_runner as runner


VALID_INFO = b'{"child-pid": 424242}'


def run_phase(monkeypatch, tmp_path, *, info=VALID_INFO, late=True,
              exit_code=0, parent_alive=True, hold_iterations=0,
              remaining=60, cfg_overrides=None, split_info=False):
    clock = [100.0]
    children = []
    kills = []
    iterations = 0
    cfg = dict(output_limit_bytes=4096, startup_timeout_seconds=5,
               cleanup_timeout_seconds=1, max_tree_rss_mb=None, max_tasks=None,
               workdir_limit_mb=10, workdir_max_entries=100,
               file_size_limit_mb=10)
    cfg.update(cfg_overrides or {})

    class Process:
        def __init__(self, command, **kwargs):
            self.pid = 424242
            self.returncode = None
            self.writers = {"info": os.dup(kwargs["pass_fds"][0])}
            for name in ("stdout", "stderr"):
                read_fd, self.writers[name] = os.pipe()
                setattr(self, name, os.fdopen(read_fd, "rb"))
            children.append(self)
            if not late:
                os.write(self.writers["info"], info[:5] if split_info else info)
                if not split_info:
                    os.close(self.writers.pop("info"))

        def finish(self, code):
            if self.returncode is not None:
                return
            if "info" in self.writers:
                os.write(self.writers["info"], info[5:] if split_info else info)
            os.write(self.writers["stdout"], b"candidate output\n")
            for fd in self.writers.values():
                os.close(fd)
            self.writers.clear()
            self.returncode = code

        def poll(self):
            return self.returncode

        def kill(self):
            self.finish(-9)

    def counts(_):
        nonlocal iterations
        # This runs after select() and startup parsing, but before child.poll().
        # Publishing here deterministically puts info into the final drain.
        iterations += 1
        clock[0] += 1
        if iterations > hold_iterations:
            children[0].finish(exit_code)
        return 0, 0, 0

    def killpg(pid, sig):
        kills.append((pid, sig))
        children[0].finish(-9)

    monkeypatch.setattr(runner, "bwrap_command", lambda *args: ["not-executed"])
    monkeypatch.setattr(runner.subprocess, "Popen", Process)
    monkeypatch.setattr(runner, "counts", counts)
    # These cases exercise cancellation after launch, during supervision.
    monkeypatch.setattr(runner, "parent_alive", lambda *args: not children or parent_alive)
    monkeypatch.setattr(runner, "work_usage", lambda *args: (0, 0))
    monkeypatch.setattr(runner, "descendants_in_step", lambda *args: set())
    monkeypatch.setattr(runner.os, "killpg", killpg)
    monkeypatch.setattr(runner.time, "monotonic", lambda: clock[0])
    request = {"token": "test-startup-order", "cfg": cfg}
    phase = {"name": "candidate", "working_directory": str(tmp_path)}
    result = runner.run_phase(request, phase, remaining, tmp_path, tmp_path)
    path = tmp_path / "candidate_started.json"
    started = json.loads(path.read_text()) if path.exists() else None
    return result, started, kills


@pytest.mark.parametrize("late,split_info", [(False, False), (True, False), (False, True)])
def test_valid_startup_record_survives_final_drain(monkeypatch, tmp_path, late, split_info):
    result, started, kills = run_phase(monkeypatch, tmp_path, late=late, split_info=split_info)
    assert result["success"] is True
    assert result["fatal"] is None and result["exit_code"] == 0
    assert result["stdout"] == "candidate output\n" and result["stderr"] == ""
    assert started["token"] == "test-startup-order" and started["phase"] == "candidate"
    assert result["detail"]["isolation_startup_info"] == VALID_INFO.decode()
    assert result["detail"]["isolation_startup_info_bytes"] == len(VALID_INFO)
    assert result["detail"]["isolation_startup_observed_after_exit"] is (late or split_info)
    assert result["runtime_seconds"] == (0 if late or split_info else 1)
    assert not kills


def test_missing_record_remains_start_failure(monkeypatch, tmp_path):
    result, started, _ = run_phase(monkeypatch, tmp_path, info=b"", exit_code=1)
    assert result["success"] is False and result["exit_code"] == 1
    assert result["fatal"] == "isolation_start_failed"
    assert result["detail"]["isolation_startup_info_bytes"] == 0
    assert started is None


@pytest.mark.parametrize("info", [b'{"child-pid":', b"[]", b"{}", b'{"child-pid": true}',
                                  b'{"child-pid": 0}', b'{"child-pid": -1}', b'{"child-pid": "2"}'])
def test_invalid_final_record_cannot_prove_startup(monkeypatch, tmp_path, info):
    result, started, _ = run_phase(monkeypatch, tmp_path, info=info)
    assert result["success"] is False
    assert result["fatal"] == "invalid_isolation_startup"
    assert started is None


def test_startup_diagnostic_is_bounded(monkeypatch, tmp_path):
    result, started, _ = run_phase(monkeypatch, tmp_path, info=b"x" * 10000)
    assert result["fatal"] == "invalid_isolation_startup" and started is None
    assert result["detail"]["isolation_startup_info_bytes"] == 10000
    assert len(result["detail"]["isolation_startup_info"]) == 2048


def test_valid_late_record_preserves_candidate_failure(monkeypatch, tmp_path):
    result, started, _ = run_phase(monkeypatch, tmp_path, exit_code=1)
    assert result["success"] is False and result["exit_code"] == 1
    assert result["fatal"] is None and started is not None


@pytest.mark.parametrize("info", [VALID_INFO, b'{"child-pid":'])
def test_final_parse_preserves_parent_cancellation(monkeypatch, tmp_path, info):
    result, _, kills = run_phase(monkeypatch, tmp_path, info=info, parent_alive=False)
    assert result["success"] is False
    assert result["fatal"] == "evaluation_parent_exited"
    assert kills


@pytest.mark.parametrize("phase_name", ["prepare", "candidate", "score"])
@pytest.mark.parametrize("cause", ["cancel", "parent_gone", "pool_stopped"])
def test_cancelled_attempt_cannot_launch_a_late_phase(monkeypatch, tmp_path, phase_name, cause):
    request = {
        "parent_pid": os.getpid(),
        "parent_start": Path("/proc/self/stat").read_text().rsplit(")", 1)[1].split()[19],
    }
    if cause == "cancel":
        (tmp_path / "cancel").touch()
    elif cause == "parent_gone":
        request["parent_pid"] = 99999999
    else:
        stop = tmp_path / "pool-stop"
        stop.touch()
        request["pool_stop_path"] = str(stop)

    def forbidden_launch(*args, **kwargs):
        pytest.fail("A cancelled attempt started a child process")

    monkeypatch.setattr(runner.subprocess, "Popen", forbidden_launch)
    with pytest.raises(RuntimeError, match="cancelled before phase launch"):
        runner.run_phase(request, {"name": phase_name}, 60, tmp_path, tmp_path)


def test_final_parse_preserves_startup_timeout(monkeypatch, tmp_path):
    result, started, kills = run_phase(monkeypatch, tmp_path, hold_iterations=1,
                                       cfg_overrides={"startup_timeout_seconds": 0.5})
    assert result["success"] is False and started is not None
    assert result["fatal"] == "isolation_startup_timeout"
    assert kills


def test_live_deadline_and_ready_timestamp_are_not_reset(monkeypatch, tmp_path):
    result, started, kills = run_phase(monkeypatch, tmp_path, late=False,
                                       hold_iterations=2, remaining=0.5)
    assert result["success"] is False and result["exit_code"] == -9
    assert result["fatal"] is None and result["timeout_occurred"] is True
    assert result["detail"]["resource_status"] == "timeout"
    assert started["monotonic"] == 100.0
    assert result["runtime_seconds"] == 2.0
    assert result["detail"]["isolation_startup_observed_after_exit"] is False
    assert kills
