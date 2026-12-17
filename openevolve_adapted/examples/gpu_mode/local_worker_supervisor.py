"""Process supervisor for phased local GPU verifier attempts.

The supervisor is deliberately stdlib-only.  A Ray verifier actor starts one
supervisor per attempt in a new session; the supervisor then starts the existing
``local_worker`` module without creating another session.  This keeps the
normal worker tree in one process group while ``PR_SET_CHILD_SUBREAPER`` also
adopts double-forked descendants that leave that group.

This is lifecycle containment for the repository's local verifier, not a
security sandbox for hostile Python code.
"""

from __future__ import annotations

import argparse
import ctypes
import json
import os
import signal
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any


SUPERVISOR_LEDGER_SCHEMA = "gpu_local_worker_supervisor_ledger_v1"
PR_SET_PDEATHSIG = 1
PR_SET_CHILD_SUBREAPER = 36
_CLEANUP_SIGNAL = signal.SIGUSR1


@dataclass(frozen=True)
class ProcStat:
    pid: int
    ppid: int
    pgrp: int
    state: str
    start_time_ticks: int


def read_proc_stat(pid: int) -> ProcStat | None:
    """Read the stable identity and ancestry fields from ``/proc/<pid>/stat``."""

    try:
        text = Path(f"/proc/{int(pid)}/stat").read_text(encoding="utf-8")
    except (FileNotFoundError, ProcessLookupError, PermissionError, ValueError):
        return None
    right_paren = text.rfind(")")
    if right_paren < 0:
        return None
    fields = text[right_paren + 2 :].split()
    # fields starts at proc field 3 (state); starttime is proc field 22.
    if len(fields) <= 19:
        return None
    try:
        return ProcStat(
            pid=int(pid),
            state=fields[0],
            ppid=int(fields[1]),
            pgrp=int(fields[2]),
            start_time_ticks=int(fields[19]),
        )
    except (TypeError, ValueError):
        return None


def process_identity_matches(pid: int, start_time_ticks: int) -> bool:
    stat = read_proc_stat(pid)
    return stat is not None and stat.start_time_ticks == int(start_time_ticks)


def _all_proc_stats() -> dict[int, ProcStat]:
    stats: dict[int, ProcStat] = {}
    try:
        entries = tuple(Path("/proc").iterdir())
    except OSError:
        return stats
    for entry in entries:
        if not entry.name.isdigit():
            continue
        stat = read_proc_stat(int(entry.name))
        if stat is not None:
            stats[stat.pid] = stat
    return stats


def descendant_pids(root_pid: int) -> tuple[int, ...]:
    """Return all current descendants, including adopted orphan descendants."""

    stats = _all_proc_stats()
    children: dict[int, list[int]] = {}
    for stat in stats.values():
        children.setdefault(stat.ppid, []).append(stat.pid)
    found: set[int] = set()
    pending = list(children.get(int(root_pid), ()))
    while pending:
        pid = pending.pop()
        if pid in found:
            continue
        found.add(pid)
        pending.extend(children.get(pid, ()))
    return tuple(sorted(found))


def _signal_pids(pids: tuple[int, ...], sig: signal.Signals) -> None:
    for pid in pids:
        try:
            os.kill(pid, sig)
        except ProcessLookupError:
            continue
        except PermissionError:
            continue


def stop_descendants_until_stable(
    root_pid: int,
    *,
    stable_passes: int = 2,
    max_passes: int = 20,
    poll_seconds: float = 0.02,
) -> tuple[int, ...]:
    """Freeze descendants and rescan until no new process is observed."""

    previous: tuple[int, ...] | None = None
    stable = 0
    current: tuple[int, ...] = ()
    for _ in range(max_passes):
        current = descendant_pids(root_pid)
        _signal_pids(current, signal.SIGSTOP)
        if current == previous:
            stable += 1
            if stable >= stable_passes:
                return current
        else:
            stable = 0
        previous = current
        time.sleep(poll_seconds)
    return descendant_pids(root_pid)


def _reap_children_nonblocking() -> int:
    reaped = 0
    while True:
        try:
            pid, _status = os.waitpid(-1, os.WNOHANG)
        except ChildProcessError:
            return reaped
        except InterruptedError:
            continue
        if pid <= 0:
            return reaped
        reaped += 1


def cleanup_descendants(
    root_pid: int,
    *,
    term_grace_seconds: float = 2.0,
    kill_grace_seconds: float = 2.0,
    reap: bool,
) -> tuple[int, ...]:
    """Stop, terminate, and finally kill the complete descendant tree."""

    frozen = stop_descendants_until_stable(root_pid)
    if frozen:
        _signal_pids(frozen, signal.SIGTERM)
        # SIGTERM is pending while stopped, so explicitly continue the tree.
        _signal_pids(frozen, signal.SIGCONT)
    deadline = time.monotonic() + max(0.0, term_grace_seconds)
    while time.monotonic() < deadline:
        if reap:
            _reap_children_nonblocking()
        remaining = descendant_pids(root_pid)
        if not remaining:
            return ()
        time.sleep(0.05)

    remaining = stop_descendants_until_stable(root_pid)
    _signal_pids(remaining, signal.SIGKILL)
    deadline = time.monotonic() + max(0.0, kill_grace_seconds)
    while time.monotonic() < deadline:
        if reap:
            _reap_children_nonblocking()
        remaining = descendant_pids(root_pid)
        if not remaining:
            return ()
        time.sleep(0.05)
    if reap:
        _reap_children_nonblocking()
    return descendant_pids(root_pid)


def cleanup_external_process_tree(
    root_pid: int,
    root_start_time_ticks: int,
    *,
    term_grace_seconds: float = 2.0,
    kill_grace_seconds: float = 2.0,
) -> tuple[tuple[int, int], ...]:
    """Kill an exact external root identity and every current descendant.

    This manager-side variant is for the colocated SGLang server process.  PID
    reuse is guarded by ``start_time_ticks`` and zombies count as closed.
    """

    root_stat = read_proc_stat(root_pid)
    if (
        root_stat is None
        or root_stat.start_time_ticks != int(root_start_time_ticks)
        or root_stat.state == "Z"
    ):
        return ()
    try:
        os.kill(root_pid, signal.SIGSTOP)
    except ProcessLookupError:
        return ()
    stopped_root = read_proc_stat(root_pid)
    if (
        stopped_root is None
        or stopped_root.start_time_ticks != int(root_start_time_ticks)
        or stopped_root.state == "Z"
    ):
        # The PID changed between the identity read and SIGSTOP.  Resume the
        # process we may just have stopped, but never target it for cleanup.
        try:
            os.kill(root_pid, signal.SIGCONT)
        except ProcessLookupError:
            pass
        return ()
    frozen = stop_descendants_until_stable(root_pid)
    target_starts: dict[int, int] = {}
    for pid in (*frozen, int(root_pid)):
        stat = read_proc_stat(pid)
        if stat is not None and stat.state != "Z":
            target_starts[pid] = stat.start_time_ticks
    if target_starts.get(int(root_pid)) != int(root_start_time_ticks):
        _signal_pids((*frozen, int(root_pid)), signal.SIGCONT)
        return ()

    # This is the terminal fallback after bounded graceful abort/release has
    # already failed.  Keep the exact tree stopped and use SIGKILL so the root
    # cannot fork a late orphan between a graceful-resume window and cleanup.
    for pid, start_time_ticks in target_starts.items():
        stat = read_proc_stat(pid)
        if stat is None or stat.start_time_ticks != start_time_ticks:
            continue
        try:
            os.kill(pid, signal.SIGKILL)
        except ProcessLookupError:
            pass

    def _remaining() -> tuple[tuple[int, int], ...]:
        live = []
        for pid, start_time_ticks in target_starts.items():
            stat = read_proc_stat(pid)
            if stat is None or stat.state == "Z":
                continue
            if stat.start_time_ticks != start_time_ticks:
                continue
            live.append((pid, start_time_ticks))
        return tuple(sorted(live))

    deadline = time.monotonic() + max(
        0.0,
        term_grace_seconds + kill_grace_seconds,
    )
    while time.monotonic() < deadline:
        remaining = _remaining()
        if not remaining:
            return ()
        time.sleep(0.05)
    return _remaining()


def cleanup_external_process_closure(
    identities: tuple[tuple[int, int], ...] | list[tuple[int, int]],
    *,
    term_grace_seconds: float = 2.0,
    kill_grace_seconds: float = 2.0,
    deadline_monotonic: float | None = None,
) -> tuple[tuple[int, int], ...]:
    """Fail-stop every still-live member of a frozen external closure.

    A server root may exit before cleanup while a scheduler/TP descendant is
    reparented and continues to hold CUDA state.  Therefore root disappearance
    alone is not closure proof: each source-owned ``(pid, starttime)`` identity
    is checked, and every matching survivor is treated as a cleanup root for
    any descendants it spawned after the snapshot.
    """

    normalized: list[tuple[int, int]] = []
    seen: set[tuple[int, int]] = set()
    for raw_pid, raw_start_time_ticks in identities:
        identity = (int(raw_pid), int(raw_start_time_ticks))
        if identity in seen:
            continue
        seen.add(identity)
        normalized.append(identity)

    deadline = (
        time.monotonic()
        + max(0.0, term_grace_seconds + kill_grace_seconds)
        if deadline_monotonic is None
        else float(deadline_monotonic)
    )
    late_survivors: set[tuple[int, int]] = set()
    for position, (pid, start_time_ticks) in enumerate(normalized):
        stat = read_proc_stat(pid)
        if (
            stat is None
            or stat.state == "Z"
            or stat.start_time_ticks != start_time_ticks
        ):
            continue
        remaining_budget = deadline - time.monotonic()
        if remaining_budget <= 0:
            late_survivors.add((pid, start_time_ticks))
            continue
        per_identity_budget = remaining_budget / max(
            1,
            len(normalized) - position,
        )
        late_survivors.update(
            cleanup_external_process_tree(
                pid,
                start_time_ticks,
                # The external-tree fallback sends SIGKILL immediately; its
                # grace values are only the bounded observation window.
                term_grace_seconds=0.0,
                kill_grace_seconds=per_identity_budget,
            )
        )

    remaining: set[tuple[int, int]] = set()
    for pid, start_time_ticks in [*normalized, *late_survivors]:
        stat = read_proc_stat(pid)
        if (
            stat is not None
            and stat.state != "Z"
            and stat.start_time_ticks == start_time_ticks
        ):
            remaining.add((pid, start_time_ticks))
    return tuple(sorted(remaining))


def _atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    temporary.write_text(
        json.dumps(payload, sort_keys=True, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    os.replace(temporary, path)


def _read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _failure_payload(status: str, message: str, *, details: dict[str, Any] | None = None) -> dict[str, Any]:
    return {
        "status": status,
        "message": message,
        "details": details or {},
        "environment": {},
        "normalized_metrics": {
            "correctness": 0.0,
            "validity": 0.0,
            "raw_score": None,
            "reward": 0.0,
            "combined_score": -1e15,
        },
    }


def _prctl(option: int, argument: int) -> None:
    libc = ctypes.CDLL(None, use_errno=True)
    result = libc.prctl(ctypes.c_int(option), ctypes.c_ulong(argument), 0, 0, 0)
    if result != 0:
        error_number = ctypes.get_errno()
        raise OSError(error_number, os.strerror(error_number))


def arm_subreaper_parent_death_guardian(
    *,
    expected_parent_pid: int,
    cleanup_signal: signal.Signals,
    cleanup_handler: Any,
) -> bool:
    """Arm the shared Linux containment contract before any worker spawn.

    The handler order and parent re-check close the fork-to-``prctl`` race.
    Callers must not launch their GPU-bearing child until this returns ``True``.
    A ``False`` result means the parent changed while the guardian was arming.
    """

    signal.signal(cleanup_signal, cleanup_handler)
    signal.signal(signal.SIGTERM, cleanup_handler)
    _prctl(PR_SET_PDEATHSIG, int(cleanup_signal))
    _prctl(PR_SET_CHILD_SUBREAPER, 1)
    return os.getppid() == int(expected_parent_pid)


class _SupervisorRuntime:
    def __init__(self, *, token: str, expected_parent_pid: int, ledger_path: Path) -> None:
        self.token = token
        self.expected_parent_pid = int(expected_parent_pid)
        self.ledger_path = ledger_path
        self.cleanup_reason: str | None = None
        self.started_at_ns = time.time_ns()
        self.supervisor_pid = os.getpid()
        stat = read_proc_stat(self.supervisor_pid)
        if stat is None:
            raise RuntimeError("could not read supervisor /proc identity")
        self.supervisor_start_time_ticks = stat.start_time_ticks
        self.pgid = os.getpgrp()
        self.cuda_visible_devices = os.environ.get("CUDA_VISIBLE_DEVICES")
        self.worker_pid: int | None = None
        self.events: list[dict[str, Any]] = []

    def event(self, phase: str, **details: Any) -> None:
        event = {"phase": phase, "time_ns": time.time_ns(), **details}
        self.events.append(event)
        self.write(phase=phase, **details)

    def write(self, *, phase: str, **extra: Any) -> None:
        payload: dict[str, Any] = {
            "schema_version": SUPERVISOR_LEDGER_SCHEMA,
            "token": self.token,
            "phase": phase,
            "supervisor_pid": self.supervisor_pid,
            "supervisor_pgid": self.pgid,
            "supervisor_start_time_ticks": self.supervisor_start_time_ticks,
            "cuda_visible_devices": self.cuda_visible_devices,
            "expected_parent_pid": self.expected_parent_pid,
            "worker_pid": self.worker_pid,
            "spawned_at_ns": self.started_at_ns,
            "armed_at_ns": next(
                (event["time_ns"] for event in self.events if event["phase"] == "armed"),
                None,
            ),
            "exited_at_ns": next(
                (event["time_ns"] for event in self.events if event["phase"] == "exited"),
                None,
            ),
            "cleanup_reason": self.cleanup_reason,
            "events": list(self.events),
            **extra,
        }
        _atomic_write_json(self.ledger_path, payload)

    def request_cleanup(self, reason: str) -> None:
        if self.cleanup_reason is None:
            self.cleanup_reason = reason


def _wait_until_epoch_ns(epoch_ns: int | None, runtime: _SupervisorRuntime) -> None:
    if epoch_ns is None:
        return
    while time.time_ns() < epoch_ns and runtime.cleanup_reason is None:
        remaining = max(0.0, (epoch_ns - time.time_ns()) / 1_000_000_000)
        time.sleep(min(0.05, remaining))


def _wait_for_start_gate(gate_path: str | None, runtime: _SupervisorRuntime) -> None:
    if gate_path is None:
        return
    gate = Path(gate_path)
    while not gate.exists() and runtime.cleanup_reason is None:
        time.sleep(0.02)
    if gate.exists():
        runtime.event("start_gate_released")


def _run_supervisor(args: argparse.Namespace) -> int:
    ledger_path = Path(args.ledger)
    output_path = Path(args.output)
    stdout_path = Path(args.worker_stdout)
    stderr_path = Path(args.worker_stderr)
    runtime = _SupervisorRuntime(
        token=args.token,
        expected_parent_pid=args.expected_parent_pid,
        ledger_path=ledger_path,
    )
    runtime.event("spawned")

    def _handle_cleanup(signum, _frame) -> None:
        runtime.request_cleanup(f"signal:{int(signum)}")

    # Install handlers before arming PDEATHSIG; then double-check the parent to
    # close the fork-to-prctl race.
    try:
        parent_unchanged = arm_subreaper_parent_death_guardian(
            expected_parent_pid=runtime.expected_parent_pid,
            cleanup_signal=_CLEANUP_SIGNAL,
            cleanup_handler=_handle_cleanup,
        )
    except Exception as exc:
        runtime.event("arm_failed", error=f"{type(exc).__name__}: {exc}")
        _atomic_write_json(
            output_path,
            _failure_payload("supervisor_arm_failed", f"Could not arm process supervisor: {exc}"),
        )
        return 70
    if not parent_unchanged:
        runtime.request_cleanup("parent_changed_before_arm")
    runtime.event("armed", observed_parent_pid=os.getppid())

    _wait_until_epoch_ns(args.not_before_epoch_ns, runtime)
    _wait_for_start_gate(args.start_gate_path, runtime)
    if runtime.cleanup_reason is not None:
        _atomic_write_json(
            output_path,
            _failure_payload("supervisor_cancelled", "Verifier attempt cancelled before worker spawn."),
        )
        runtime.event("exited", closure_status="closed", worker_exit_code=None, remaining_descendants=[])
        return 71

    command = [
        sys.executable,
        "-m",
        "openevolve_adapted.examples.gpu_mode.local_worker",
        f"--{args.mode}",
        "--input",
        args.input,
        "--output",
        args.output,
    ]
    worker: subprocess.Popen[Any] | None = None
    worker_exit_code: int | None = None
    timed_out = False
    try:
        stdout_path.parent.mkdir(parents=True, exist_ok=True)
        with stdout_path.open("w", encoding="utf-8") as stdout_handle, stderr_path.open(
            "w", encoding="utf-8"
        ) as stderr_handle:
            worker = subprocess.Popen(
                command,
                cwd=args.cwd,
                env=os.environ.copy(),
                stdin=subprocess.DEVNULL,
                stdout=stdout_handle,
                stderr=stderr_handle,
                # The outer actor already started this supervisor in a new
                # session.  Do not create a second session here.
                start_new_session=False,
            )
            runtime.worker_pid = worker.pid
            runtime.event("worker_spawned", worker_pid=worker.pid)
            deadline = time.monotonic() + float(args.timeout_seconds)
            while True:
                worker_exit_code = worker.poll()
                if worker_exit_code is not None:
                    break
                if runtime.cleanup_reason is not None:
                    break
                if time.monotonic() >= deadline:
                    timed_out = True
                    runtime.request_cleanup("worker_timeout")
                    break
                time.sleep(0.05)
    except BaseException as exc:
        runtime.request_cleanup(f"supervisor_exception:{type(exc).__name__}")
        if not output_path.exists():
            _atomic_write_json(
                output_path,
                _failure_payload(
                    "supervisor_exception",
                    f"Verifier supervisor failed: {exc}",
                    details={"exception_type": type(exc).__name__},
                ),
            )

    remaining = cleanup_descendants(
        runtime.supervisor_pid,
        term_grace_seconds=args.term_grace_seconds,
        kill_grace_seconds=args.kill_grace_seconds,
        reap=True,
    )
    if worker is not None:
        try:
            worker_exit_code = worker.wait(timeout=0)
        except (subprocess.TimeoutExpired, ChildProcessError):
            pass
    _reap_children_nonblocking()

    if timed_out:
        _atomic_write_json(
            output_path,
            _failure_payload(
                "worker_timeout",
                f"GPU local worker timed out after {args.timeout_seconds}s.",
                details={"mode": args.mode},
            ),
        )
    elif runtime.cleanup_reason is not None and not output_path.exists():
        _atomic_write_json(
            output_path,
            _failure_payload(
                "supervisor_cancelled",
                "Verifier supervisor was asked to clean up the attempt.",
                details={"reason": runtime.cleanup_reason},
            ),
        )
    elif worker_exit_code not in (0, None) and not output_path.exists():
        _atomic_write_json(
            output_path,
            _failure_payload(
                "worker_exception",
                "GPU local worker subprocess failed.",
                details={"exit_code": worker_exit_code},
            ),
        )

    closure_status = "closed" if not remaining else "descendants_remaining"
    runtime.event(
        "exited",
        closure_status=closure_status,
        worker_exit_code=worker_exit_code,
        remaining_descendants=list(remaining),
    )
    return 0 if closure_status == "closed" else 72


def request_external_cleanup(
    *,
    supervisor_pid: int,
    supervisor_start_time_ticks: int,
    ledger_path: str | Path,
    token: str,
    grace_seconds: float = 5.0,
) -> dict[str, Any]:
    """Manager-side watchdog cleanup using PID plus ``/proc`` start time."""

    ledger_file = Path(ledger_path)
    if not process_identity_matches(supervisor_pid, supervisor_start_time_ticks):
        if ledger_file.exists():
            ledger = _read_json(ledger_file)
            if ledger.get("token") == token:
                return ledger
        return {
            "schema_version": SUPERVISOR_LEDGER_SCHEMA,
            "token": token,
            "phase": "identity_gone",
            "supervisor_pid": supervisor_pid,
            "supervisor_start_time_ticks": supervisor_start_time_ticks,
        }
    try:
        os.kill(supervisor_pid, _CLEANUP_SIGNAL)
    except ProcessLookupError:
        pass
    deadline = time.monotonic() + max(0.0, grace_seconds)
    while time.monotonic() < deadline:
        if ledger_file.exists():
            ledger = _read_json(ledger_file)
            if ledger.get("token") == token and ledger.get("phase") == "exited":
                return ledger
        time.sleep(0.05)

    if process_identity_matches(supervisor_pid, supervisor_start_time_ticks):
        cleanup_descendants(
            supervisor_pid,
            term_grace_seconds=1.0,
            kill_grace_seconds=1.0,
            reap=False,
        )
        if process_identity_matches(supervisor_pid, supervisor_start_time_ticks):
            try:
                os.kill(supervisor_pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
    if ledger_file.exists():
        ledger = _read_json(ledger_file)
        if ledger.get("token") == token:
            return ledger
    return {
        "schema_version": SUPERVISOR_LEDGER_SCHEMA,
        "token": token,
        "phase": "watchdog_forced",
        "supervisor_pid": supervisor_pid,
        "supervisor_start_time_ticks": supervisor_start_time_ticks,
        "remaining_descendants": list(descendant_pids(supervisor_pid)),
    }


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Supervise one gpu_mode local worker attempt")
    parser.add_argument("--mode", choices=("preflight", "run"), required=True)
    parser.add_argument("--input", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--ledger", required=True)
    parser.add_argument("--worker-stdout", required=True)
    parser.add_argument("--worker-stderr", required=True)
    parser.add_argument("--cwd", required=True)
    parser.add_argument("--token", required=True)
    parser.add_argument("--expected-parent-pid", type=int, required=True)
    parser.add_argument("--timeout-seconds", type=float, required=True)
    parser.add_argument("--term-grace-seconds", type=float, default=2.0)
    parser.add_argument("--kill-grace-seconds", type=float, default=2.0)
    parser.add_argument("--not-before-epoch-ns", type=int)
    parser.add_argument("--start-gate-path")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    try:
        return _run_supervisor(args)
    except BaseException as exc:
        try:
            _atomic_write_json(
                Path(args.output),
                _failure_payload(
                    "supervisor_exception",
                    f"Verifier supervisor crashed: {exc}",
                    details={"exception_type": type(exc).__name__},
                ),
            )
        except Exception:
            pass
        return 70


if __name__ == "__main__":
    raise SystemExit(main())
