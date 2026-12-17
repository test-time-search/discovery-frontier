"""Opt-in, same-allocation CPU execution. No sbatch and no local fallback.

The step supervisor lives outside the candidate's mount/PID namespaces. Control
files never enter those namespaces; a successful candidate result is useful only
after both namespace and Slurm step closure have been established.
"""
from __future__ import annotations

import dataclasses
from contextlib import contextmanager
import errno
import json
import logging
import math
import os
from pathlib import Path
import re
import shutil
import signal
import socket
import stat
import subprocess
import tempfile
import threading
import time
from typing import Any
import uuid

from .execution_result import ExecutionResult
from .resource_containment import ResourceContainmentFatal


_cpu_pool_cancelled = threading.Event()
_execution_context = threading.local()
_LAUNCH_RETRY_DELAY_SECONDS = 3.0
logger = logging.getLogger(__name__)


class ExecutionCancellationScope:
    """One evaluator's terminal cancellation, shared by its executor threads."""

    def __init__(self):
        self.cancelled = threading.Event()
        self.cancelled_at = None
        self.first_failure = None
        self.cleanup_failure = None
        self._lock = threading.RLock()

    def cancel(self):
        with self._lock:
            if self.cancelled_at is None:
                self.cancelled_at = time.monotonic()
            self.cancelled.set()

    def record_cleanup_failure(self, failure):
        with self._lock:
            if self.cleanup_failure is None:
                self.cleanup_failure = failure

    def raise_if_cancelled(self):
        if self.cancelled.is_set():
            raise ResourceContainmentFatal(
                "evaluation_cancelled", "Evaluator stopped isolated execution",
            ) from self.first_failure


@contextmanager
def execution_cancellation_scope(scope):
    previous = getattr(_execution_context, "scope", None)
    _execution_context.scope = scope
    try:
        yield
    finally:
        _execution_context.scope = previous


def current_execution_cancellation_scope():
    return getattr(_execution_context, "scope", None)


def cancel_cpu_pool_execution():
    """Process-local fail-stop fallback when shared cancellation cannot be written."""
    _cpu_pool_cancelled.set()


def _positive(value, key, *, integer=False):
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value <= 0:
        raise ValueError(f"slurm_bwrap.{key} must be a positive {'integer' if integer else 'number'}")
    if integer and not isinstance(value, int):
        raise ValueError(f"slurm_bwrap.{key} must be a positive integer")


def _expand(value):
    result = os.path.expandvars(str(value))
    if re.search(r"\$(?:\{\w+\}|\w+)", result):
        raise ValueError(f"Unresolved environment variable in slurm_bwrap: {value!r}")
    return result


@dataclasses.dataclass
class SlurmBwrapExecutionBackendConfig:
    python_executable: str
    runtime_roots: list[str]
    step_cpus: int
    logical_cpus: int
    memory_mb: int
    readonly_paths: list[str] = dataclasses.field(default_factory=list)
    env_vars: dict[str, str] = dataclasses.field(default_factory=dict)
    max_tree_rss_mb: int | None = None
    max_tasks: int | None = None
    scheduling_timeout_seconds: float = 3600
    startup_timeout_seconds: float = 120
    cleanup_timeout_seconds: float = 60
    output_limit_bytes: int = 65536
    max_result_bytes: int = 16777216
    file_size_limit_mb: int = 1024
    workdir_limit_mb: int = 4096
    workdir_max_entries: int = 10000

    @classmethod
    def from_dict(cls, data, *, resolve_paths=True):
        if not isinstance(data, dict):
            raise TypeError("slurm_bwrap config must be a mapping")
        unknown = set(data) - {field.name for field in dataclasses.fields(cls)}
        if unknown:
            raise ValueError(f"Unknown slurm_bwrap fields: {sorted(unknown)}")
        required = ("python_executable", "runtime_roots", "step_cpus", "logical_cpus", "memory_mb")
        for key in required:
            if key not in data or data[key] is None:
                raise ValueError(f"slurm_bwrap.{key} must be explicitly configured")
        cfg = cls(**data)
        for key in ("step_cpus", "logical_cpus", "output_limit_bytes", "max_result_bytes", "file_size_limit_mb", "workdir_limit_mb", "workdir_max_entries"):
            _positive(getattr(cfg, key), key, integer=True)
        # Slurm step --mem=0 shares the existing allocation's memory without
        # deducting a per-step reservation. It retains the job's kernel limit.
        if isinstance(cfg.memory_mb, bool) or not isinstance(cfg.memory_mb, int) or cfg.memory_mb < 0:
            raise ValueError("slurm_bwrap.memory_mb must be a nonnegative integer (0 shares allocation memory)")
        for key in ("max_tree_rss_mb", "max_tasks"):
            if getattr(cfg, key) is not None:
                _positive(getattr(cfg, key), key, integer=True)
        for key in ("scheduling_timeout_seconds", "startup_timeout_seconds", "cleanup_timeout_seconds"):
            _positive(getattr(cfg, key), key)
        if not isinstance(cfg.python_executable, str) or not cfg.python_executable:
            raise ValueError("slurm_bwrap.python_executable must be a nonempty string")
        for key in ("runtime_roots", "readonly_paths"):
            value = getattr(cfg, key)
            if not isinstance(value, list) or not all(isinstance(p, str) and p for p in value):
                raise ValueError(f"slurm_bwrap.{key} must be a list of paths")
        if not isinstance(cfg.env_vars, dict) or not all(isinstance(k, str) and isinstance(v, (str, int, float)) and not isinstance(v, bool) for k, v in cfg.env_vars.items()):
            raise ValueError("slurm_bwrap.env_vars must map strings to scalar values")
        if resolve_paths:
            cfg.python_executable = _expand(cfg.python_executable)
            cfg.runtime_roots = [_expand(p) for p in cfg.runtime_roots]
            cfg.readonly_paths = [_expand(p) for p in cfg.readonly_paths]
            cfg.env_vars = {k: _expand(v) for k, v in cfg.env_vars.items()}
        return cfg


def _result_control_limit(output_limit_bytes: int) -> int:
    # Both streams can expand to six ASCII JSON bytes per captured byte.
    # Keep a fixed allowance for trusted metadata and truncation markers.
    return 1048576 + 12 * output_limit_bytes


def _read_control(path: Path, limit=1048576):
    # This directory is never mounted in the candidate. Still bound parser size.
    try:
        with path.open("rb") as handle:
            raw = handle.read(limit + 1)
    except FileNotFoundError:
        return None
    if len(raw) > limit:
        raise RuntimeError("oversized sandbox control record")
    return json.loads(raw)


def _bounded_log(path: Path, limit: int) -> str:
    with path.open("rb") as handle:
        return handle.read(limit).decode("utf-8", errors="replace")


def _step_empty(step_path: str):
    # Kernel populated covers this cgroup AND all descendants. Directory walks
    # race Slurm's removal of child cgroups and can silently skip unreadable dirs.
    try:
        with (Path(step_path) / "cgroup.events").open() as handle:
            events = dict(line.split() for line in handle.read(4096).splitlines())
        if events.get("populated") not in ("0", "1"):
            raise RuntimeError("Slurm step lacks a readable populated cgroup event")
        return events["populated"] == "0"
    except FileNotFoundError:
        # Linux only removes a cgroup after its processes/descendants are gone.
        if Path(step_path).exists():
            raise RuntimeError("Slurm step exists without cgroup.events; cannot prove closure")
        return True
    except OSError as exc:
        if exc.errno == errno.ENODEV:
            # kernfs may be deactivating after open but before read. Recheck at
            # the existing cleanup deadline; this transient is not closure proof.
            return False
        raise


def _parent_start():
    return Path("/proc/self/stat").read_text().rsplit(")", 1)[1].split()[19]


def allocation_identity():
    """Separate Slurm's heterogeneous leader from the local cgroup owner."""
    leader = os.environ.get("SLURM_JOB_ID", "")
    group = os.environ.get("TT_CPU_POOL_HET_GROUP")
    if group is None and os.environ.get("SLURM_HET_SIZE"):
        group = "0"
    if not leader.isdigit() or (group is not None and not group.isdigit()):
        raise ResourceContainmentFatal("isolation_unavailable", "Invalid or missing Slurm allocation identity; no fallback")
    component = os.environ.get("SLURM_JOB_ID_HET_GROUP_" + group, "") if group is not None else leader
    if not component.isdigit():
        raise ResourceContainmentFatal("isolation_unavailable", "Missing heterogeneous component job identity")
    return leader, component, group


def _pool_event(token, event):
    path = os.environ.get("TT_CPU_POOL_CLOSURE_LEDGER")
    if path:
        with open(path, "a", encoding="utf-8") as stream:
            stream.write(json.dumps({"token": token, "event": event}) + "\n")


def _check_cancelled(scope, pool_stop):
    if scope is not None:
        scope.raise_if_cancelled()
    if pool_stop and (_cpu_pool_cancelled.is_set() or Path(pool_stop).exists()):
        raise ResourceContainmentFatal("cpu_pool_stopped", "CPU evaluation pool has stopped")


class SlurmBwrapExecutionBackend:
    def __init__(self, cfg: SlurmBwrapExecutionBackendConfig, capture_output=True):
        self.cfg = cfg
        self.capture_output = capture_output
        self.execution_scope = current_execution_cancellation_scope()

    def run_program(self, program_path, working_directory, timeout_seconds):
        return self.run_pipeline([
            {"name": "candidate", "program_path": program_path, "working_directory": working_directory}
        ], timeout_seconds)

    def run_pipeline(self, phases, timeout_seconds):
        """Run isolated phases sequentially in ONE step, with a shared deadline.

        Per-phase mounts/env replace the defaults. Every phase is fully closed
        before the next is created. Used for Pancreas prepare/candidate/score.
        """
        _positive(timeout_seconds, "timeout_seconds")
        if not phases or len(phases) > 3:
            raise ValueError("one to three execution phases required")
        cfg = dataclasses.asdict(self.cfg)
        pool_stop = os.environ.get("TT_CPU_POOL_STOP_FILE")
        scope = current_execution_cancellation_scope() or self.execution_scope
        _check_cancelled(scope, pool_stop)
        allocation_identity()
        if not shutil.which("srun"):
            raise ResourceContainmentFatal("isolation_unavailable", "slurm_bwrap requires srun inside an existing Slurm allocation; no fallback")
        resolved = []
        for phase in phases:
            p = dict(phase)
            p["working_directory"] = str(Path(p["working_directory"]).resolve(strict=True))
            p["program_path"] = os.path.abspath(p["program_path"])
            if not Path(p["program_path"]).is_relative_to(p["working_directory"]):
                # Existing evaluate(program_path) callers may supply a source
                # outside the fresh workdir. Copy that one regular bounded
                # file; never mount its directory or follow a source symlink.
                fd = os.open(p["program_path"], os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
                with os.fdopen(fd, "rb") as source:
                    info = os.fstat(source.fileno())
                    if not stat.S_ISREG(info.st_mode) or info.st_size > self.cfg.max_result_bytes:
                        raise ResourceContainmentFatal("invalid_candidate_source", "Candidate source must be a bounded regular file")
                    data = source.read(self.cfg.max_result_bytes + 1)
                    if len(data) > self.cfg.max_result_bytes:
                        raise ResourceContainmentFatal("invalid_candidate_source", "Candidate source grew beyond the transfer limit")
                destination = Path(p["working_directory"]) / ("candidate-source-" + str(uuid.uuid4()) + ".py")
                with destination.open("xb") as target:
                    target.write(data)
                p["program_path"] = str(destination)
            p["readonly_paths"] = [_expand(value) for value in p.get("readonly_paths", cfg["readonly_paths"])]
            p["env_vars"] = {key: _expand(value) for key, value in p.get("env_vars", cfg["env_vars"]).items()}
            if "timeout_seconds" in p:
                _positive(p["timeout_seconds"], "phase.timeout_seconds")
            resolved.append(p)
        start = time.monotonic()
        first_failure = None
        try:
            for attempt in range(2):
                _check_cancelled(scope, pool_stop)
                try:
                    result = self._run_pipeline_once(resolved, timeout_seconds, start)
                except ResourceContainmentFatal as exc:
                    if attempt or not exc.diagnostics.get("launch_retry_safe", False):
                        raise
                    first_failure = exc
                    logger.warning("Retrying Slurm launch once after verified cleanup: %s", exc)
                    retry_at = time.monotonic() + _LAUNCH_RETRY_DELAY_SECONDS
                    while True:
                        _check_cancelled(scope, pool_stop)
                        now = time.monotonic()
                        remaining = start + self.cfg.scheduling_timeout_seconds - now
                        if remaining <= 0:
                            raise ResourceContainmentFatal(
                                "step_watchdog_timeout", "Slurm launch retry exceeded the scheduling deadline",
                            ) from exc
                        if now >= retry_at:
                            break
                        time.sleep(min(.1, retry_at - now, remaining))
                    continue
                if first_failure is not None:
                    result.resource_telemetry["launch_retries"] = 1
                    result.resource_telemetry["launch_retry_diagnostics"] = [dict(first_failure.diagnostics)]
                return result
        except ResourceContainmentFatal as exc:
            if first_failure is not None:
                exc.diagnostics["launch_retry_diagnostics"] = [dict(first_failure.diagnostics)]
            raise

    def _run_pipeline_once(self, resolved, timeout_seconds, start):
        """One launch; cleanup must finish before a caller can consider retrying."""
        cfg = dataclasses.asdict(self.cfg)
        leader, job, het_group = allocation_identity()
        node = os.environ.get("SLURMD_NODENAME", socket.gethostname().split(".")[0])
        pool_stop = os.environ.get("TT_CPU_POOL_STOP_FILE")
        scope = current_execution_cancellation_scope() or self.execution_scope
        _check_cancelled(scope, pool_stop)
        # Must be outside every candidate work dir and every read-only root.
        control = Path(tempfile.mkdtemp(prefix="tt-slurm-control-", dir="/tmp"))
        token = str(uuid.uuid4())
        request = {"schema": 1, "token": token, "job_id": job,
                   "leader_job_id": leader, "het_group": het_group, "pool_stop_path": pool_stop,
                   "parent_pid": os.getpid(), "parent_start": _parent_start(), "submitted_monotonic": start,
                   "cfg": cfg, "phases": resolved, "timeout_seconds": float(timeout_seconds)}
        (control / "request.json").write_text(json.dumps(request))
        runner = str(Path(__file__).with_name("slurm_bwrap_runner.py"))
        command = ["srun", "--jobid", leader, "--nodes=1", "--ntasks=1", "--nodelist", node,
                   "--exclusive", "--exact", "--gres=none", "--cpu-bind=cores",
                   "--cpus-per-task", str(self.cfg.step_cpus), "--mem", str(self.cfg.memory_mb),
                   "--kill-on-bad-exit=1", "--oom-kill-step=1", "--job-name", "tt-cpu-" + token,
                   "/usr/bin/python3", "-I", runner, str(control)]
        if het_group is not None:
            command[1:1] = ["--het-group", het_group]
        proc = None
        started = None
        closed = False
        discard_control = False
        cleanup_deadline = None
        primary_failure = None
        _pool_event(token, "opened")
        # srun's output contains trusted supervisor/Slurm diagnostics only. The
        # candidate streams are consumed and bounded by the step supervisor.
        try:
            with (control / "launcher.log").open("wb") as log:
                proc = subprocess.Popen(command, stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT,
                                        start_new_session=True, cwd="/")
                while proc.poll() is None:
                    if scope is not None and scope.cancelled.is_set():
                        cleanup_deadline = scope.cancelled_at + self.cfg.cleanup_timeout_seconds
                        raise ResourceContainmentFatal(
                            "evaluation_cancelled", "Evaluator cancelled isolated execution",
                            diagnostics={"control_dir": str(control), "request_token": token},
                        ) from scope.first_failure
                    if pool_stop and (_cpu_pool_cancelled.is_set() or Path(pool_stop).exists()):
                        (control / "cancel").touch()
                        proc.send_signal(signal.SIGINT)
                        raise ResourceContainmentFatal("cpu_pool_stopped", "CPU evaluation pool cancelled execution")
                    if started is None:
                        started = _read_control(control / "started.json")
                    elapsed = time.monotonic() - start
                    allowed = self.cfg.scheduling_timeout_seconds if started is None else (
                        started["parent_elapsed"] + timeout_seconds + sum(p.get("timeout_seconds", 0) for p in resolved) + len(resolved) * (
                            self.cfg.startup_timeout_seconds + self.cfg.cleanup_timeout_seconds) + self.cfg.cleanup_timeout_seconds)
                    if elapsed > allowed:
                        (control / "cancel").touch()
                        proc.send_signal(signal.SIGINT)
                        raise ResourceContainmentFatal("step_watchdog_timeout", "Slurm scheduling/startup/cleanup watchdog expired", diagnostics={"control_dir": str(control)})
                    time.sleep(0.1)
            started = started or _read_control(control / "started.json")
            result = _read_control(control / "result.json", _result_control_limit(self.cfg.output_limit_bytes))
            if started is None or started.get("token") != token:
                launcher_log = _bounded_log(control / "launcher.log", 8192)
                diagnostics = {"control_dir": str(control), "launcher_log": launcher_log,
                               "launcher_exit": proc.returncode, "node": node,
                               "leader_job_id": leader, "component_job_id": job,
                               "het_group": het_group, "request_token": token}
                message = ("Slurm step did not establish trusted containment "
                           f"(node={node}, component_job_id={job}, het_group={het_group}, "
                           f"request_token={token}, launcher_exit={proc.returncode}, control_dir={control})")
                # A runner can report a containment assertion before writing
                # started.json. Expose its explanation without treating that
                # result as proof of startup or relaxing the fatal outcome.
                if isinstance(result, dict) and result.get("token") == token and result.get("fatal"):
                    diagnostics["runner_fatal"] = str(result["fatal"])[:256]
                    diagnostics["runner_stderr"] = str(result.get("stderr", ""))[:2048]
                    message += (f"; runner_fatal={diagnostics['runner_fatal']}: "
                                + diagnostics["runner_stderr"])
                # Ray commonly renders only the exception message. Keep the
                # trusted launch error there as well as in structured details.
                message += "; launcher_log (first 4096 chars): " + launcher_log[:4096]
                raise ResourceContainmentFatal("step_start_failed", message, diagnostics=diagnostics)
            deadline = time.monotonic() + self.cfg.cleanup_timeout_seconds
            if scope is not None and scope.cancelled_at is not None:
                deadline = min(deadline, scope.cancelled_at + self.cfg.cleanup_timeout_seconds)
            cleanup_deadline = deadline
            while not _step_empty(started["step_path"]):
                if time.monotonic() >= deadline:
                    raise ResourceContainmentFatal("closure_unverified", "Slurm step still contains processes", diagnostics={"control_dir": str(control), "step_id": started["step_id"]})
                time.sleep(0.1)
            closed = True
            if result is None:
                # The trusted supervisor can itself be killed by a step OOM.
                # Only a Slurm diagnostic plus a previously established sandbox
                # and verified empty step licenses an ordinary resource failure.
                log_text = _bounded_log(control / "launcher.log", 65536)
                ready = _read_control(control / "candidate_started.json")
                if ready and ready.get("token") == token and "oom" in log_text.lower():
                    result = {"token": token, "fatal": None, "success": False, "exit_code": proc.returncode or 1,
                              "stdout": "", "stderr": log_text, "timeout_occurred": False,
                              "runtime_seconds": max(0, time.monotonic() - ready["monotonic"]),
                              "resource_telemetry": {"resource_status": "memory_limit_exceeded", "terminal_status": "memory_limit_exceeded", "failed_phase": ready["phase"], "oom_killed_supervisor": True}}
                else:
                    raise ResourceContainmentFatal("step_result_missing", "Trusted step result missing", diagnostics={"control_dir": str(control), "launcher_exit": proc.returncode})
            if result.get("token") != token:
                raise ResourceContainmentFatal("step_result_invalid", "Unrecognized step result token")
            runner_telemetry = result.get("resource_telemetry", {})
            # The runner's cleanup deadline may expire before Slurm finishes
            # removing descendants. Only the independently verified empty step
            # above permits treating this candidate timeout as an ordinary failure.
            recovered_timeout = (
                result.get("fatal") == "closure_unverified"
                and proc.returncode == 0
                and result.get("success") is False
                and result.get("timeout_occurred") is True
                and runner_telemetry.get("resource_status") == "timeout"
                and runner_telemetry.get("failed_phase") == "candidate"
            )
            if recovered_timeout:
                _check_cancelled(scope, pool_stop)
            if result.get("fatal") and not recovered_timeout:
                stderr = str(result.get("stderr", ""))[:8192]
                diagnostics = {**result.get("resource_telemetry", {}),
                               "control_dir": str(control), "node": node,
                               "leader_job_id": leader, "component_job_id": job,
                               "het_group": het_group, "step_id": started["step_id"],
                               "request_token": token, "launcher_exit": proc.returncode,
                               "exit_code": result.get("exit_code"),
                               "stdout": str(result.get("stdout", ""))[:8192], "stderr": stderr,
                               "infrastructure_traceback": result.get("infrastructure_traceback")}
                message = (f"{result['fatal']} (node={node}, step_id={started['step_id']}, "
                           f"request_token={token}, control_dir={control}): "
                           + (stderr or "runner reported no stderr"))
                raise ResourceContainmentFatal(result["fatal"], message, diagnostics=diagnostics)
            telemetry = dict(result["resource_telemetry"])
            if recovered_timeout:
                telemetry["runner_cleanup_timed_out"] = True
            telemetry.update({"backend": "slurm_bwrap_v1", "closure_verified": 1,
                              "node": node, "leader_job_id": leader, "component_job_id": job,
                              "het_group": het_group,
                              "control_dir": str(control), "request_token": token,
                              "step_id": started["step_id"], "scheduling_seconds": started["parent_elapsed"],
                              "total_wall_seconds": time.monotonic() - start,
                              "step_cleanup_seconds": max(0, time.monotonic() - result.get("finished_monotonic", time.monotonic()))})
            if proc.returncode and result["success"]:
                result.update(success=False, exit_code=proc.returncode)
                telemetry["resource_status"] = "step_failed"
            telemetry["terminal_status"] = telemetry.get("resource_status", "completed")
            trusted_failure = (
                not (result["success"] and not result["timeout_occurred"] and result["exit_code"] == 0)
                and telemetry.get("failed_phase") in {"prepare", "score"}
            )
            discard_control = not trusted_failure
            return ExecutionResult(success=result["success"], exit_code=result["exit_code"],
                                   stdout=result["stdout"], stderr=result["stderr"], runtime_seconds=result["runtime_seconds"],
                                   timeout_occurred=result["timeout_occurred"], resource_telemetry=telemetry,
                                   command_executed=command, working_directory=resolved[-1]["working_directory"])
        except ResourceContainmentFatal as exc:
            primary_failure = exc
            raise
        except Exception as exc:
            primary_failure = ResourceContainmentFatal(
                "isolation_control_failure", "Trusted Slurm execution control failed: " + str(exc),
                diagnostics={"control_dir": str(control), "error_type": type(exc).__name__},
            )
            raise primary_failure from exc
        except BaseException as exc:
            primary_failure = exc
            raise
        finally:
            # A single deadline covers cooperative interruption, escalation,
            # launcher reaping and the independent proof that the step is empty.
            # Its budget is also used by the owning evaluator's drain boundary.
            cleanup_deadline = cleanup_deadline or (time.monotonic() + self.cfg.cleanup_timeout_seconds)
            if scope is not None and scope.cancelled_at is not None:
                cleanup_deadline = min(cleanup_deadline, scope.cancelled_at + self.cfg.cleanup_timeout_seconds)

            def remaining():
                return max(0.001, cleanup_deadline - time.monotonic())

            try:
                if isinstance(primary_failure, ResourceContainmentFatal) and primary_failure.reason_code == "step_start_failed":
                    # Keep this marker even after closure: a delayed old runner
                    # must not execute phases after a new attempt is launched.
                    (control / "cancel").touch()
                if proc is not None and proc.poll() is None:
                    (control / "cancel").touch()
                    try:
                        proc.send_signal(signal.SIGINT)
                        proc.wait(timeout=min(self.cfg.cleanup_timeout_seconds / 2, remaining()))
                    except subprocess.TimeoutExpired:
                        started = started or _read_control(control / "started.json")
                        # Cancel only this invocation's step, never its allocation.
                        try:
                            if started is not None and started.get("token") == token:
                                step_id = str(started["step_id"])
                                if not re.fullmatch(r"[0-9]+\.[0-9]+", step_id) or step_id.split(".")[0] not in {leader, job}:
                                    raise ValueError("Refusing to cancel an invalid or foreign Slurm step identity")
                                subprocess.run(
                                    ["scancel", "--signal=KILL", step_id],
                                    timeout=min(10, remaining()), check=False,
                                    stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                                )
                        except Exception as cancel_exc:
                            # Scheduler-control errors do not excuse leaving the
                            # local launcher alive. Closure is still independently
                            # verified below after reaping it.
                            if isinstance(primary_failure, ResourceContainmentFatal):
                                primary_failure.diagnostics["step_cancel_error"] = str(cancel_exc)
                        finally:
                            proc.kill()
                            proc.wait(timeout=remaining())
                    except ProcessLookupError:
                        pass
                if not closed:
                    started = started or _read_control(control / "started.json")
                    if started is not None and started.get("token") == token:
                        while not _step_empty(started["step_path"]):
                            if time.monotonic() >= cleanup_deadline:
                                raise ResourceContainmentFatal("closure_unverified", "Cancelled Slurm step did not empty")
                            time.sleep(min(.1, remaining()))
                        closed = True
                    elif proc is None:
                        closed = True
                    elif proc.poll() is not None:
                        # Cancellation can precede started.json. Reaping srun
                        # alone is insufficient: check the scheduler for this
                        # invocation's unique step name before claiming closure.
                        response = subprocess.run(
                            ["squeue", "--steps", "--jobs", leader, "--noheader", "--format=%i|%.128j"],
                            timeout=remaining(), check=False, capture_output=True, text=True,
                        )
                        if response.returncode != 0 or any(
                            line.strip() and "|" not in line for line in response.stdout.splitlines()
                        ) or any(
                            line.partition("|")[2].strip() == "tt-cpu-" + token
                            for line in response.stdout.splitlines()
                        ):
                            raise ResourceContainmentFatal("closure_unverified", "Cancelled Slurm launch has no verified empty step")
                        closed = True
                    if not closed:
                        raise ResourceContainmentFatal("closure_unverified", "Cancelled Slurm launch did not establish closure")
                if closed:
                    _pool_event(token, "closed")
                    if isinstance(primary_failure, ResourceContainmentFatal):
                        primary_failure.diagnostics["closure_verified"] = 1
                        launch_log = primary_failure.diagnostics.get("launcher_log", "")
                        if (primary_failure.reason_code == "step_start_failed"
                                and proc is not None and proc.returncode
                                and "Socket timed out on send/recv operation" in launch_log
                                and re.search(r"Task launch for StepId=[0-9]+\.[0-9]+ failed", launch_log)
                                and not any((control / name).exists() for name in
                                            ("started.json", "candidate_started.json", "result.json"))):
                            primary_failure.diagnostics["launch_retry_safe"] = True
            except Exception as exc:
                failure = ResourceContainmentFatal(
                    "closure_unverified", "Cannot confirm Slurm execution cleanup: " + str(exc),
                    diagnostics={"control_dir": str(control), "request_token": token,
                                 "step_id": started.get("step_id") if started else None},
                )
                if scope is not None:
                    scope.record_cleanup_failure(failure)
                if primary_failure is None:
                    raise failure from exc
                if isinstance(primary_failure, ResourceContainmentFatal):
                    primary_failure.diagnostics["cleanup_failure"] = {
                        "reason_code": failure.reason_code, "message": str(failure),
                        "diagnostics": failure.diagnostics,
                    }
                    primary_failure.diagnostics["closure_verified"] = 0
                # Let the pending original exception reach its evaluator owner.
                # The separate cleanup failure still prevents evidence sealing.
            if discard_control and closed and (control / "result.json").exists():
                try:
                    shutil.rmtree(control)
                except OSError:
                    # Step closure is already proved; preserve a removable
                    # diagnostic directory rather than relabeling the score.
                    pass
