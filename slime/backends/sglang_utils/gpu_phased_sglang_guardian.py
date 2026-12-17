"""GPU-cold process guardian for phased SGLang startup.

This module is deliberately limited to the Python standard library and the
repository's stdlib-only process-containment helpers.  It is executed with a
fresh ``python -m`` subprocess so a Ray worker's ``__main__`` module is not
replayed.  The outer guardian then uses an explicit multiprocessing ``spawn``
context for a sentinel that remains GPU-cold until the activation gate opens.
"""

from __future__ import annotations

import argparse
import json
import multiprocessing
import os
import sys
import time
from pathlib import Path
from typing import Any


GPU_PHASED_SGLANG_GUARDIAN_LEDGER_SCHEMA = (
    "gpu_phased_sglang_guardian_ledger_v1"
)
GPU_PHASED_SGLANG_PLAN_SCHEMA = "gpu_phased_sglang_server_plan_v1"
GPU_PHASED_SGLANG_ACTIVATE_GATE_SCHEMA = (
    "gpu_phased_sglang_activate_gate_v1"
)
_FORBIDDEN_PRE_GATE_MODULE_ROOTS = frozenset(("ray", "sglang", "torch"))


def _forbidden_pre_gate_modules() -> list[str]:
    return sorted(
        name
        for name in sys.modules
        if name.split(".", 1)[0] in _FORBIDDEN_PRE_GATE_MODULE_ROOTS
    )


def _atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    temporary.write_text(
        json.dumps(payload, sort_keys=True, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    os.replace(temporary, path)


def _read_json(path: Path) -> dict[str, Any]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError(f"expected a JSON object in {path}")
    return payload


def _run_gpu_phased_sglang_server_sentinel(
    *,
    plan_path: str,
    token: str,
    expected_parent_pid: int,
    gate_path: str,
    ledger_path: str,
    prepare_deadline_monotonic: float,
) -> None:
    """Stay GPU-cold until gated, then contain the real SGLang process."""

    from openevolve_adapted.examples.gpu_mode.local_worker_supervisor import (
        _CLEANUP_SIGNAL,
        arm_subreaper_parent_death_guardian,
        cleanup_descendants,
        read_proc_stat,
    )

    plan_file = Path(plan_path)
    gate_file = Path(gate_path)
    ledger_file = Path(ledger_path)
    sentinel_pid = os.getpid()
    sentinel_start_time_ticks: int | None = None
    server_pid: int | None = None
    server_start_time_ticks: int | None = None
    cleanup_reason: str | None = None
    events: list[dict[str, Any]] = []

    def write(phase: str, **extra: Any) -> None:
        events.append({"phase": phase, "time_ns": time.time_ns(), **extra})
        _atomic_write_json(
            ledger_file,
            {
                "schema_version": GPU_PHASED_SGLANG_GUARDIAN_LEDGER_SCHEMA,
                "token": token,
                "phase": phase,
                "sentinel_pid": sentinel_pid,
                "sentinel_start_time_ticks": sentinel_start_time_ticks,
                "expected_parent_pid": int(expected_parent_pid),
                "server_pid": server_pid,
                "server_start_time_ticks": server_start_time_ticks,
                "prepare_deadline_monotonic": float(
                    prepare_deadline_monotonic
                ),
                "pre_gate_forbidden_modules": (
                    _forbidden_pre_gate_modules()
                    if server_pid is None
                    else []
                ),
                "cleanup_reason": cleanup_reason,
                "events": list(events),
                **extra,
            },
        )

    def request_cleanup(reason: str) -> None:
        nonlocal cleanup_reason
        if cleanup_reason is None:
            cleanup_reason = reason

    def handle_cleanup(signum, _frame) -> None:
        request_cleanup(f"signal:{int(signum)}")

    try:
        if time.monotonic() >= float(prepare_deadline_monotonic):
            raise TimeoutError(
                "SGLang sentinel started after the shared prepare deadline"
            )
        stat = read_proc_stat(sentinel_pid)
        if stat is None or stat.state == "Z":
            raise RuntimeError("could not freeze SGLang sentinel identity")
        sentinel_start_time_ticks = stat.start_time_ticks
        parent_unchanged = arm_subreaper_parent_death_guardian(
            expected_parent_pid=expected_parent_pid,
            cleanup_signal=_CLEANUP_SIGNAL,
            cleanup_handler=handle_cleanup,
        )
        if not parent_unchanged:
            request_cleanup("parent_changed_before_arm")
            write("parent_changed", observed_parent_pid=os.getppid())
        else:
            plan = _read_json(plan_file)
            if (
                plan.get("schema_version") != GPU_PHASED_SGLANG_PLAN_SCHEMA
                or plan.get("token") != token
                or not isinstance(plan.get("server_args"), dict)
            ):
                raise RuntimeError("phased SGLang server plan is invalid")
            forbidden = _forbidden_pre_gate_modules()
            if forbidden:
                raise RuntimeError(
                    "GPU-cold sentinel imported forbidden modules before gate: "
                    f"{forbidden}"
                )
            write("armed", observed_parent_pid=os.getppid())

        gate_payload: dict[str, Any] | None = None
        while cleanup_reason is None:
            if gate_file.exists():
                try:
                    candidate = _read_json(gate_file)
                except (OSError, ValueError, json.JSONDecodeError):
                    candidate = None
                if candidate is not None:
                    gate_payload = candidate
                    break
            time.sleep(0.02)

        if cleanup_reason is None:
            if (
                gate_payload is None
                or gate_payload.get("schema_version")
                != GPU_PHASED_SGLANG_ACTIVATE_GATE_SCHEMA
                or gate_payload.get("token") != token
            ):
                raise RuntimeError("phased SGLang activation gate is invalid")
            write("gate_released")

            # These are the first non-stdlib/heavy imports in this interpreter.
            from sglang.srt.entrypoints.http_server import launch_server
            from sglang.srt.server_args import ServerArgs

            # The pinned SGLang ServerArgs materializes a read-only resolved
            # configuration during __post_init__.  Normalize the URI-only IPv6
            # brackets before construction instead of mutating the resolved
            # object afterward.
            server_args_payload = dict(plan["server_args"])
            server_host = server_args_payload.get("host")
            if isinstance(server_host, str):
                server_args_payload["host"] = server_host.strip("[]")
            server_args = ServerArgs(**server_args_payload)
            if server_args.enable_memory_saver and (
                os.environ.get("SLIME_QWEN38_TMS_PRELOAD") == "1"
                or os.environ.get("SLIME_BRIDGE060_TMS_PRELOAD") == "1"
            ):
                from slime.backends.sglang_utils.qwen38_tms import launch_server
            spawn_context = multiprocessing.get_context("spawn")
            server_process = spawn_context.Process(
                target=launch_server,
                args=(server_args,),
                daemon=False,
            )
            server_process.start()
            server_pid = int(server_process.pid)
            server_stat = read_proc_stat(server_pid)
            if server_stat is None or server_stat.state == "Z":
                raise RuntimeError(
                    "could not freeze guarded SGLang server identity"
                )
            server_start_time_ticks = server_stat.start_time_ticks
            write("server_spawned")
            while cleanup_reason is None and server_process.is_alive():
                time.sleep(0.05)
            if cleanup_reason is None:
                request_cleanup(
                    f"server_exited:{server_process.exitcode}"
                )
    except BaseException as exc:
        request_cleanup(f"sentinel_exception:{type(exc).__name__}")
        try:
            write(
                "sentinel_exception",
                error=f"{type(exc).__name__}: {exc}",
            )
        except Exception:
            pass
    finally:
        remaining = cleanup_descendants(
            sentinel_pid,
            term_grace_seconds=2.0,
            kill_grace_seconds=2.0,
            reap=True,
        )
        try:
            write(
                "exited",
                closure_status=(
                    "closed" if not remaining else "descendants_remaining"
                ),
                remaining_descendants=list(remaining),
            )
        except Exception:
            pass


def _run_gpu_phased_sglang_guardian(args: argparse.Namespace) -> int:
    """Own one gated SGLang tree as its session leader and subreaper."""

    from openevolve_adapted.examples.gpu_mode.local_worker_supervisor import (
        _CLEANUP_SIGNAL,
        arm_subreaper_parent_death_guardian,
        cleanup_descendants,
        read_proc_stat,
    )

    ledger_file = Path(args.ledger)
    sentinel_ledger_file = Path(args.sentinel_ledger)
    events: list[dict[str, Any]] = []
    cleanup_reason: str | None = None
    guardian_pid = os.getpid()
    guardian_start_time_ticks: int | None = None
    sentinel_pid: int | None = None
    sentinel_start_time_ticks: int | None = None
    exit_code = 0

    def write(phase: str, **extra: Any) -> None:
        events.append({"phase": phase, "time_ns": time.time_ns(), **extra})
        _atomic_write_json(
            ledger_file,
            {
                "schema_version": GPU_PHASED_SGLANG_GUARDIAN_LEDGER_SCHEMA,
                "token": args.token,
                "phase": phase,
                "guardian_pid": guardian_pid,
                "guardian_pgid": os.getpgrp(),
                "guardian_start_time_ticks": guardian_start_time_ticks,
                "expected_parent_pid": int(args.expected_parent_pid),
                "sentinel_pid": sentinel_pid,
                "sentinel_start_time_ticks": sentinel_start_time_ticks,
                "sentinel_ledger_path": str(sentinel_ledger_file),
                "prepare_deadline_monotonic": float(
                    args.prepare_deadline_monotonic
                ),
                "pre_gate_forbidden_modules": (
                    _forbidden_pre_gate_modules()
                ),
                "cleanup_reason": cleanup_reason,
                "events": list(events),
                **extra,
            },
        )

    def request_cleanup(reason: str) -> None:
        nonlocal cleanup_reason
        if cleanup_reason is None:
            cleanup_reason = reason

    def handle_cleanup(signum, _frame) -> None:
        request_cleanup(f"signal:{int(signum)}")

    try:
        # Popen(start_new_session=True) already made this process a session
        # leader. Calling setsid() again would fail with EPERM.
        stat = read_proc_stat(guardian_pid)
        if stat is None or stat.state == "Z":
            raise RuntimeError("could not freeze SGLang guardian identity")
        guardian_start_time_ticks = stat.start_time_ticks
        write("spawned", observed_parent_pid=os.getppid())
        parent_unchanged = arm_subreaper_parent_death_guardian(
            expected_parent_pid=args.expected_parent_pid,
            cleanup_signal=_CLEANUP_SIGNAL,
            cleanup_handler=handle_cleanup,
        )
        if not parent_unchanged:
            request_cleanup("parent_changed_before_arm")
            write("parent_changed", observed_parent_pid=os.getppid())
        else:
            if time.monotonic() >= float(
                args.prepare_deadline_monotonic
            ):
                raise TimeoutError(
                    "SGLang guardian reached the shared prepare deadline"
                )
            spawn_context = multiprocessing.get_context("spawn")
            sentinel_process = spawn_context.Process(
                target=_run_gpu_phased_sglang_server_sentinel,
                kwargs={
                    "plan_path": args.plan,
                    "token": args.token,
                    "expected_parent_pid": guardian_pid,
                    "gate_path": args.gate,
                    "ledger_path": str(sentinel_ledger_file),
                    "prepare_deadline_monotonic": (
                        args.prepare_deadline_monotonic
                    ),
                },
                daemon=False,
            )
            sentinel_process.start()
            sentinel_pid = int(sentinel_process.pid)
            sentinel_stat = read_proc_stat(sentinel_pid)
            if sentinel_stat is None or sentinel_stat.state == "Z":
                raise RuntimeError(
                    "could not freeze SGLang sentinel identity"
                )
            sentinel_start_time_ticks = sentinel_stat.start_time_ticks
            write("sentinel_spawned")

            sentinel_ledger: dict[str, Any] | None = None
            while (
                cleanup_reason is None
                and time.monotonic()
                < float(args.prepare_deadline_monotonic)
            ):
                if sentinel_ledger_file.exists():
                    try:
                        candidate = _read_json(sentinel_ledger_file)
                    except (OSError, ValueError, json.JSONDecodeError):
                        candidate = None
                    if (
                        candidate is not None
                        and candidate.get("token") == args.token
                        and candidate.get("phase") == "armed"
                    ):
                        sentinel_ledger = candidate
                        break
                if not sentinel_process.is_alive():
                    break
                time.sleep(0.02)
            if sentinel_ledger is None:
                raise TimeoutError(
                    "phased SGLang server sentinel did not arm before its "
                    "prepare deadline"
                )
            if (
                sentinel_ledger.get("schema_version")
                != GPU_PHASED_SGLANG_GUARDIAN_LEDGER_SCHEMA
                or int(sentinel_ledger.get("sentinel_pid", -1))
                != sentinel_pid
                or int(
                    sentinel_ledger.get(
                        "sentinel_start_time_ticks",
                        -1,
                    )
                )
                != sentinel_start_time_ticks
            ):
                raise RuntimeError(
                    "phased SGLang sentinel ledger identity mismatch"
                )
            if sentinel_ledger.get("pre_gate_forbidden_modules"):
                raise RuntimeError(
                    "phased SGLang sentinel was not GPU-cold when armed"
                )
            write("armed", observed_parent_pid=os.getppid())
            while cleanup_reason is None and sentinel_process.is_alive():
                time.sleep(0.05)
            if cleanup_reason is None:
                request_cleanup(
                    f"sentinel_exited:{sentinel_process.exitcode}"
                )
                exit_code = 71
    except BaseException as exc:
        exit_code = 70
        request_cleanup(f"guardian_exception:{type(exc).__name__}")
        try:
            write(
                "guardian_exception",
                error=f"{type(exc).__name__}: {exc}",
            )
        except Exception:
            pass
    finally:
        remaining = cleanup_descendants(
            guardian_pid,
            term_grace_seconds=2.0,
            kill_grace_seconds=2.0,
            reap=True,
        )
        if remaining:
            exit_code = 72
        try:
            write(
                "exited",
                closure_status=(
                    "closed" if not remaining else "descendants_remaining"
                ),
                remaining_descendants=list(remaining),
            )
        except Exception:
            pass
    return exit_code


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Own one GPU-cold phased SGLang process tree"
    )
    parser.add_argument("--plan", required=True)
    parser.add_argument("--gate", required=True)
    parser.add_argument("--ledger", required=True)
    parser.add_argument("--sentinel-ledger", required=True)
    parser.add_argument("--token", required=True)
    parser.add_argument("--expected-parent-pid", type=int, required=True)
    parser.add_argument(
        "--prepare-deadline-monotonic",
        type=float,
        required=True,
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    return _run_gpu_phased_sglang_guardian(parse_args(argv))


if __name__ == "__main__":
    raise SystemExit(main())
