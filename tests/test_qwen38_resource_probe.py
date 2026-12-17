import json
import os
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

import pytest

from slime.utils import qwen38_resource_probe as probe


ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def enabled(monkeypatch, tmp_path):
    monkeypatch.setenv(probe.RESOURCE_DIR_ENV, str(tmp_path))
    for key in probe.THREAD_ENV:
        monkeypatch.setenv(key, "1")
    monkeypatch.setitem(sys.modules, "torch", SimpleNamespace(
        get_num_threads=lambda: 1, get_num_interop_threads=lambda: 16))
    return tmp_path


def test_disabled_probe_does_not_import_backend_or_read_proc(monkeypatch):
    monkeypatch.delenv(probe.RESOURCE_DIR_ENV, raising=False)
    monkeypatch.setattr(probe, "_snapshot", lambda *_: pytest.fail("disabled probe read proc"))
    assert probe.child_environment() == {}
    probe.check_thread_environment("disabled")
    subprocess.run([sys.executable, "-c", "from slime.utils import qwen38_resource_probe; "
                    "import sys; assert not {'torch', 'ray', 'sglang'} & sys.modules.keys()"],
                   cwd=ROOT, check=True)


def test_child_environment_and_real_cpu_snapshot(enabled):
    env = probe.child_environment()
    assert all(env[key] == "1" for key in probe.THREAD_ENV)
    assert env["NCCL_DEBUG_FILE"] == str(enabled / "nccl.%h.%p.log")
    probe.check_thread_environment("start")
    data = json.loads((enabled / f"resources.{os.getpid()}.jsonl").read_text())
    assert data["stage"] == "start"
    assert data["torch_intra_threads"] == 1
    assert data["torch_interop_threads"] == 16  # recorded, not silently changed
    assert "Threads:" in data["status"]
    assert data["same_uid_visible_threads"] >= 1
    assert data["same_uid_visible_processes"] >= 1
    assert len(data["rlimit_nproc"]) == 2


@pytest.mark.parametrize("name", probe.THREAD_ENV + ("torch_intra_threads",))
def test_effective_thread_mismatch_is_explicit(enabled, monkeypatch, name):
    if name == "torch_intra_threads":
        monkeypatch.setattr(sys.modules["torch"], "get_num_threads", lambda: 32)
    else:
        monkeypatch.setenv(name, "32")
    with pytest.raises(RuntimeError, match=name):
        probe.check_thread_environment("train")


def _fake_cgroup(tmp_path, filesystem, root, member, controllers):
    proc = tmp_path / "proc"
    (proc / "self").mkdir(parents=True)
    mount = tmp_path / "cgroup"
    mount.mkdir()
    (proc / "self/mountinfo").write_text(f"1 0 0:1 {root} {mount} rw - {filesystem} cgroup rw,{controllers}\n")
    (proc / "self/cgroup").write_text(f"0:{controllers}:{member}\n")
    return proc, mount


def test_cgroup_v2_includes_job_parent_limits(tmp_path):
    proc, mount = _fake_cgroup(tmp_path, "cgroup2", "/", "/job/step", "")
    step = mount / "job/step"
    step.mkdir(parents=True)
    (step / "pids.current").write_text("47")
    (step.parent / "pids.max").write_text("64")
    (step.parent / "pids.events").write_text("max 3")
    entries = probe._cgroup_snapshot(proc)
    assert [row["path"] for row in entries] == [str(step), str(step.parent), str(mount)]
    assert entries[0]["pids.current"] == "47"
    assert entries[1]["pids.max"] == "64"
    assert entries[1]["pids.events"] == "max 3"
    assert entries[0]["memory.max"].startswith("unavailable:")


@pytest.mark.parametrize("member", ["/job", "/"])
def test_cgroup_v1_mount_root_and_namespace(tmp_path, member):
    proc, mount = _fake_cgroup(tmp_path, "cgroup", "/job", member, "pids")
    (mount / "pids.current").write_text("9")
    entries = probe._cgroup_snapshot(proc)
    assert len(entries) == 1
    assert entries[0]["path"] == str(mount)
    assert entries[0]["pids.current"] == "9"
