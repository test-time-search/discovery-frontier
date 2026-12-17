from __future__ import annotations

import json
import os
import signal
import subprocess
import sys
from argparse import Namespace

from openevolve_adapted.examples.gpu_mode import local_worker_supervisor as supervisor


def test_read_proc_stat_exposes_stable_current_process_identity():
    stat = supervisor.read_proc_stat(os.getpid())

    assert stat is not None
    assert stat.pid == os.getpid()
    assert stat.ppid == os.getppid()
    assert stat.start_time_ticks > 0
    assert supervisor.process_identity_matches(stat.pid, stat.start_time_ticks)
    assert not supervisor.process_identity_matches(stat.pid, stat.start_time_ticks + 1)


def test_stop_descendants_freezes_until_two_stable_scans(monkeypatch):
    scans = iter(((10,), (10, 11), (10, 11), (10, 11)))
    signalled = []
    monkeypatch.setattr(supervisor, "descendant_pids", lambda _root: next(scans))
    monkeypatch.setattr(
        supervisor,
        "_signal_pids",
        lambda pids, sig: signalled.append((pids, sig)),
    )
    monkeypatch.setattr(supervisor.time, "sleep", lambda _seconds: None)

    result = supervisor.stop_descendants_until_stable(1)

    assert result == (10, 11)
    assert [item[0] for item in signalled] == [(10,), (10, 11), (10, 11), (10, 11)]
    assert all(item[1] == signal.SIGSTOP for item in signalled)


def test_external_cleanup_refuses_reused_pid(monkeypatch, tmp_path):
    signals = []
    monkeypatch.setattr(supervisor, "process_identity_matches", lambda _pid, _start: False)
    monkeypatch.setattr(supervisor.os, "kill", lambda pid, sig: signals.append((pid, sig)))

    result = supervisor.request_external_cleanup(
        supervisor_pid=12345,
        supervisor_start_time_ticks=678,
        ledger_path=tmp_path / "missing.json",
        token="attempt-token",
    )

    assert result["phase"] == "identity_gone"
    assert signals == []


def test_external_process_tree_cleanup_kills_exact_root_identity():
    process = subprocess.Popen(
        [sys.executable, "-c", "import time; time.sleep(60)"],
        stdin=subprocess.DEVNULL,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    try:
        stat = supervisor.read_proc_stat(process.pid)
        assert stat is not None

        remaining = supervisor.cleanup_external_process_tree(
            process.pid,
            stat.start_time_ticks,
            term_grace_seconds=0.2,
            kill_grace_seconds=0.2,
        )

        process.wait(timeout=2)
        assert remaining == ()
    finally:
        if process.poll() is None:
            process.kill()
            process.wait(timeout=2)


def test_external_closure_cleans_reparented_member_after_root_is_gone(
    monkeypatch,
):
    root = (101, 1001)
    survivor = (202, 2002)
    live = {survivor}
    calls = []

    def read_stat(pid):
        match = next((item for item in live if item[0] == pid), None)
        if match is None:
            return None
        return supervisor.ProcStat(
            pid=pid,
            ppid=1,
            pgrp=pid,
            state="S",
            start_time_ticks=match[1],
        )

    def cleanup_tree(pid, start_time_ticks, **_kwargs):
        calls.append((pid, start_time_ticks))
        live.discard((pid, start_time_ticks))
        return ()

    monkeypatch.setattr(supervisor, "read_proc_stat", read_stat)
    monkeypatch.setattr(
        supervisor,
        "cleanup_external_process_tree",
        cleanup_tree,
    )

    remaining = supervisor.cleanup_external_process_closure([root, survivor])

    assert remaining == ()
    assert calls == [survivor]


def test_external_closure_returns_exact_late_survivor_identity(monkeypatch):
    root = (303, 3003)
    late = (404, 4004)
    live = {root, late}

    def read_stat(pid):
        match = next((item for item in live if item[0] == pid), None)
        if match is None:
            return None
        return supervisor.ProcStat(
            pid=pid,
            ppid=1,
            pgrp=pid,
            state="S",
            start_time_ticks=match[1],
        )

    def cleanup_tree(pid, start_time_ticks, **_kwargs):
        assert (pid, start_time_ticks) == root
        live.discard(root)
        return (late,)

    monkeypatch.setattr(supervisor, "read_proc_stat", read_stat)
    monkeypatch.setattr(
        supervisor,
        "cleanup_external_process_tree",
        cleanup_tree,
    )

    remaining = supervisor.cleanup_external_process_closure([root])

    assert remaining == (late,)


def test_supervisor_installs_handlers_before_prctl_and_closes_parent_race(monkeypatch, tmp_path):
    events = []
    monkeypatch.setattr(
        supervisor.signal,
        "signal",
        lambda signum, _handler: events.append(("handler", signum)),
    )
    monkeypatch.setattr(
        supervisor,
        "_prctl",
        lambda option, argument: events.append(("prctl", option, argument)),
    )
    args = Namespace(
        mode="preflight",
        input=str(tmp_path / "input.json"),
        output=str(tmp_path / "output.json"),
        ledger=str(tmp_path / "ledger.json"),
        worker_stdout=str(tmp_path / "stdout.log"),
        worker_stderr=str(tmp_path / "stderr.log"),
        cwd=str(tmp_path),
        token="parent-race",
        expected_parent_pid=os.getppid() + 10_000,
        timeout_seconds=1.0,
        term_grace_seconds=0.0,
        kill_grace_seconds=0.0,
        not_before_epoch_ns=None,
        start_gate_path=None,
    )

    exit_code = supervisor._run_supervisor(args)

    assert exit_code == 71
    assert [item[0] for item in events[:2]] == ["handler", "handler"]
    assert events[2:4] == [
        ("prctl", supervisor.PR_SET_PDEATHSIG, int(supervisor._CLEANUP_SIGNAL)),
        ("prctl", supervisor.PR_SET_CHILD_SUBREAPER, 1),
    ]
    ledger = json.loads((tmp_path / "ledger.json").read_text(encoding="utf-8"))
    assert ledger["phase"] == "exited"
    assert ledger["closure_status"] == "closed"
    assert ledger["cleanup_reason"] == "parent_changed_before_arm"
    assert [item["phase"] for item in ledger["events"]] == ["spawned", "armed", "exited"]
