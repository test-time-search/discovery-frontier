import json
import os
from pathlib import Path
import subprocess
import sys

import pytest

from slime.utils import host_resources as resources
from slime.utils import qwen38_resource_probe as probe


ROOT = Path(__file__).resolve().parents[1]


def test_disabled_snapshot_does_no_work(monkeypatch):
    monkeypatch.delenv(resources.RESOURCE_DIR_ENV, raising=False)
    monkeypatch.setattr(resources, "_snapshot", lambda *_: pytest.fail("disabled snapshot read proc"))
    resources.record_host_resources("disabled")


def test_shared_cgroup_and_snapshot_implementation_is_reused():
    assert probe._cgroup_snapshot is resources._cgroup_snapshot
    assert probe._snapshot is resources._snapshot
    assert probe.THREAD_ENV is resources.THREAD_ENV


def test_record_creates_directory_and_appends_cpu_snapshot(monkeypatch, tmp_path):
    destination = tmp_path / "nested" / "diagnostics"
    monkeypatch.setenv(resources.RESOURCE_DIR_ENV, str(destination))
    monkeypatch.setenv("WANDB_API_KEY", "test-secret-must-not-appear")
    monkeypatch.setenv("RAY_UNKNOWN_SECRET", "ray-secret-must-not-appear")
    monkeypatch.setenv("RAY_num_server_call_thread", "2")
    for stage in ("before_ray", "before_training_actors"):
        resources.record_host_resources(stage)
    text = (destination / f"resources.{os.getpid()}.jsonl").read_text()
    rows = [json.loads(line) for line in text.splitlines()]
    assert [row["stage"] for row in rows] == ["before_ray", "before_training_actors"]
    assert rows[0]["same_uid_visible_threads"] >= 1
    assert len(rows[0]["same_uid_top_processes_by_threads"]) <= 20
    assert "limits" in rows[0] and "cgroups" in rows[0] and "meminfo" in rows[0]
    assert rows[0]["ray_thread_env"]["RAY_num_server_call_thread"] == "2"
    assert set(rows[0]["ray_thread_env"]) == set(resources.RAY_THREAD_ENV)
    assert "test-secret-must-not-appear" not in text
    assert "ray-secret-must-not-appear" not in text


@pytest.mark.parametrize("failure", ["snapshot", "output"])
def test_record_failure_is_non_fatal(monkeypatch, tmp_path, failure):
    destination = tmp_path / "diagnostics"
    monkeypatch.setenv(resources.RESOURCE_DIR_ENV, str(destination))
    if failure == "snapshot":
        def fail(_):
            raise PermissionError("unreadable proc")
        monkeypatch.setattr(resources, "_snapshot", fail)
    else:
        destination.write_text("not a directory")
    resources.record_host_resources("failure")


def test_process_scan_is_bounded_and_handles_exits_and_other_users(tmp_path):
    proc = tmp_path / "proc"
    proc.mkdir()
    uid = os.getuid()
    for pid in range(1, 31):
        directory = proc / str(pid)
        directory.mkdir()
        (directory / "status").write_text(f"Name:\tworker-{pid}\nUid:\t{uid}\t{uid}\t{uid}\t{uid}\nThreads:\t{pid}\n")
    for pid, contents in ((31, ""), (32, f"Uid:\t{uid}\nThreads:\tinvalid\n"),
                          (33, f"Uid:\t{uid + 1}\nThreads:\t10000\n")):
        directory = proc / str(pid)
        directory.mkdir()
        (directory / "status").write_text(contents)
    (proc / "34").mkdir()
    (proc / "34/status").symlink_to(proc / "exited-status")
    result = resources._process_snapshot(proc)
    assert result["same_uid_visible_processes"] == 30
    assert result["same_uid_visible_threads"] == sum(range(1, 31))
    assert [row["threads"] for row in result["same_uid_top_processes_by_threads"]] == list(range(30, 10, -1))


def test_import_and_snapshot_never_load_torch_ray_or_sglang(tmp_path):
    code = (
        "from slime.utils.host_resources import record_host_resources; "
        "record_host_resources('cpu-only'); import sys; "
        "assert not {'torch', 'ray', 'sglang'} & sys.modules.keys()"
    )
    subprocess.run([sys.executable, "-c", code], cwd=ROOT, check=True,
                   env={**os.environ, resources.RESOURCE_DIR_ENV: str(tmp_path)})
    assert list(tmp_path.glob("resources.*.jsonl"))


@pytest.mark.parametrize("bad_destination", [False, True])
@pytest.mark.parametrize("entrypoint", [["-m", "slime.utils.host_resources"], [str(ROOT / "slime/utils/host_resources.py")]])
def test_cli_snapshot_is_best_effort(tmp_path, bad_destination, entrypoint):
    destination = tmp_path / "diagnostics"
    if bad_destination:
        destination.write_text("file")
    result = subprocess.run(
        [sys.executable, *entrypoint, "--output-dir", str(destination), "--stage", "shell_start"],
        cwd=ROOT, capture_output=True, text=True,
    )
    assert result.returncode == 0
    if not bad_destination:
        row = json.loads(next(destination.glob("resources.*.jsonl")).read_text())
        assert row["stage"] == "shell_start"
