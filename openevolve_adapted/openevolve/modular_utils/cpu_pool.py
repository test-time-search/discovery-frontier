"""Dynamic CPU evaluation dispatch over validated Slurm allocations.

Only trusted evaluator calls cross this boundary. Candidate workspaces are sibling
directories of the protocol, and the existing backend still owns local /tmp,
process identity, CPU containment, scoring, and step closure on each node.
"""
from __future__ import annotations

import argparse
import base64
from collections import deque
import hashlib
import importlib.util
import inspect
import json
import math
import os
from pathlib import Path
import queue
import shutil
import signal
import socket
import subprocess
import sys
import tempfile
import threading
import time
import traceback
import uuid

from openevolve.evaluation_result import EvaluationResult
from openevolve.modular_utils.resource_containment import ResourceContainmentFatal
from openevolve.modular_utils.cpu_pool_control import ManagerControl, WorkerControl
from openevolve.modular_utils.cpu_pool_storage import retry_io
from openevolve.modular_utils.slurm_bwrap_backend import (
    SlurmBwrapExecutionBackendConfig, allocation_identity, cancel_cpu_pool_execution,
)


_singleton = None
_singleton_lock = threading.Lock()
_CONTROL_LIMIT = 1048576
_LEASE_SECONDS = 30
_POLL_SECONDS = .1


def _fatal(reason, message, **diagnostics):
    return ResourceContainmentFatal(reason, message, diagnostics=diagnostics)


def _exception_diagnostics(exc, request=None):
    trace = "".join(traceback.format_exception(exc, limit=-20))
    diagnostics = {**getattr(exc, "diagnostics", {}),
                   "exception_type": type(exc).__name__[:256],
                   "evaluator_traceback": trace[:16384],
                   "evaluator_traceback_truncated": len(trace) > 16384}
    if request is not None:
        diagnostics.update({key: str(request[key])[:limit] for key, limit in (
            ("request_id", 128), ("program_path", 4096), ("temp_dir", 4096),
        ) if key in request})
    return diagnostics


def _digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _read(path, limit=_CONTROL_LIMIT):
    try:
        with Path(path).open("rb") as stream:
            raw = stream.read(limit + 1)
    except FileNotFoundError:
        return None
    if len(raw) > limit:
        raise _fatal("cpu_pool_protocol", "CPU pool control record exceeds its limit", path=str(path))
    return json.loads(raw)


def _write(path, value, limit=_CONTROL_LIMIT):
    raw = json.dumps(value, ensure_ascii=True, allow_nan=False, separators=(",", ":")).encode()
    if len(raw) > limit:
        raise _fatal("cpu_pool_protocol", "CPU pool output exceeds its limit", bytes=len(raw))
    path = Path(path)
    tmp = path.with_name(path.name + "." + uuid.uuid4().hex + ".pending")
    try:
        with tmp.open("xb") as stream:
            stream.write(raw)
        os.replace(tmp, path)
    except BaseException as exc:
        try:
            tmp.unlink(missing_ok=True)
        except OSError as cleanup_exc:
            exc.add_note("Temporary control-file cleanup failed: " + str(cleanup_exc))
        raise


def _encode(value):
    """Keep JSON tree depth unchanged; binary/tuple types use a side table."""
    holder = [None]
    conversions = []
    pending = [(value, holder, 0, [], frozenset())]
    while pending:
        item, parent, key, path, ancestors = pending.pop()
        if isinstance(item, (dict, list, tuple)) and id(item) in ancestors:
            raise ValueError("CPU pool result contains a circular reference")
        if item is None or isinstance(item, (str, bool, int)):
            parent[key] = item
        elif isinstance(item, float):
            if not math.isfinite(item):
                raise ValueError("CPU pool result contains a nonfinite number")
            parent[key] = item
        elif isinstance(item, bytes):
            parent[key] = base64.b64encode(item).decode("ascii")
            conversions.append({"path": path, "type": "bytes"})
        elif isinstance(item, dict):
            if not all(isinstance(k, str) for k in item):
                raise TypeError("CPU pool mappings require string keys")
            target = {}
            parent[key] = target
            pending.extend((v, target, k, path + [k], ancestors | {id(item)}) for k, v in item.items())
        elif isinstance(item, (list, tuple)):
            target = [None] * len(item)
            parent[key] = target
            if isinstance(item, tuple):
                conversions.append({"path": path, "type": "tuple"})
            pending.extend((v, target, i, path + [i], ancestors | {id(item)}) for i, v in enumerate(item))
        elif type(item).__module__.startswith("numpy") and getattr(item, "ndim", None) == 0:
            pending.append((item.item(), parent, key, path, ancestors))
        else:
            raise TypeError("Unsupported CPU pool result type: " + type(item).__name__)
    return {"value": holder[0], "conversions": conversions}


def _decode(value):
    if not isinstance(value, dict) or set(value) != {"value", "conversions"}:
        raise ValueError("Invalid CPU pool result envelope")
    root = value["value"]
    pending = [root]
    while pending:
        item = pending.pop()
        if isinstance(item, dict):
            pending.extend(item.values())
        elif isinstance(item, list):
            pending.extend(item)
        elif item is None or isinstance(item, (str, bool, int)):
            pass
        elif isinstance(item, float) and math.isfinite(item):
            pass
        else:
            raise ValueError("Invalid CPU pool scalar")
    conversions = value["conversions"]
    if not isinstance(conversions, list):
        raise ValueError("Invalid CPU pool conversions")
    for conversion in sorted(conversions, key=lambda c: len(c["path"]), reverse=True):
        if not isinstance(conversion, dict) or set(conversion) != {"path", "type"} or not isinstance(conversion["path"], list):
            raise ValueError("Invalid CPU pool conversion")
        path = conversion["path"]
        parent, key = [root], 0
        for component in path:
            parent = parent[key]
            if not ((isinstance(parent, dict) and isinstance(component, str))
                    or (isinstance(parent, list) and type(component) is int and 0 <= component < len(parent))):
                raise ValueError("Invalid CPU pool conversion path")
            key = component
        data = parent[key]
        if conversion["type"] == "bytes" and isinstance(data, str):
            parent[key] = base64.b64decode(data, validate=True)
        elif conversion["type"] == "tuple" and isinstance(data, list):
            parent[key] = tuple(data)
        else:
            raise ValueError("Invalid CPU pool conversion type")
        if not path:
            root = parent[key]
    return root


def _result_parts(result):
    if isinstance(result, EvaluationResult):
        return result.metrics, result.artifacts
    if isinstance(result, dict):
        return result, {}
    raise _fatal("cpu_pool_result_invalid", "Evaluator returned an unsupported result type")


def _verify_result(result, node=None):
    metrics, artifacts = _result_parts(result)
    if metrics.get("execution_telemetry_v1_closure_verified") != 1:
        raise _fatal("closure_unverified", "CPU pool result lacks verified step closure")
    telemetry = artifacts.get("execution_telemetry_v1")
    if not isinstance(telemetry, dict) or telemetry.get("backend") != "slurm_bwrap_v1" or telemetry.get("closure_verified") != 1:
        raise _fatal("closure_unverified", "CPU pool result lacks trusted backend telemetry")
    if len(telemetry.get("cpuset_cpus", [])) != 2:
        raise _fatal("cpu_pool_result_invalid", "CPU pool result does not report two logical CPUs")
    if node is not None and telemetry.get("node") != node:
        raise _fatal("cpu_pool_result_invalid", "CPU pool result belongs to another node")
    return telemetry


def _validate_config(value):
    fields = {"schema_version", "main_slots", "extra_nodes", "extra_cpus", "extra_slots", "main_cpus", "main_gpus"}
    optional = {"main_memory_mb", "extra_memory_mb", "profile_relative_path", "profile_path", "profile_sha256"}
    if not isinstance(value, dict) or not fields <= set(value) or set(value) - fields - optional or value["schema_version"] != 1:
        raise _fatal("cpu_pool_configuration", "Invalid CPU pool configuration schema")
    for key in fields - {"schema_version"}:
        if type(value[key]) is not int or value[key] < (0 if key == "main_gpus" else 1):
            raise _fatal("cpu_pool_configuration", "Invalid CPU pool integer: " + key)
    if value["extra_cpus"] % 2 or value["extra_slots"] != value["extra_cpus"] // 2 - 1:
        raise _fatal("cpu_pool_configuration", "Extra nodes must reserve one physical controller core")
    if value["main_cpus"] % 2 or 2 * value["main_slots"] > value["main_cpus"]:
        raise _fatal("cpu_pool_configuration", "Main CPU allocation cannot hold its candidate slots")
    for key in ("main_memory_mb", "extra_memory_mb"):
        if key in value and (type(value[key]) is not int or value[key] < 0):
            raise _fatal("cpu_pool_configuration", "Invalid CPU pool memory request")
    source_keys = {"profile_relative_path", "profile_path", "profile_sha256"}
    if source_keys & set(value):
        if not source_keys <= set(value) or not all(isinstance(value[k], str) and value[k] for k in source_keys):
            raise _fatal("cpu_pool_configuration", "Incomplete CPU pool profile identity")
        if _digest(value["profile_path"]) != value["profile_sha256"]:
            raise _fatal("cpu_pool_configuration", "CPU pool profile hash changed after launch validation")
    return value


def _node():
    return os.environ.get("SLURMD_NODENAME", socket.gethostname().split(".")[0])


def _worker_allocation_identity(manifest):
    os.environ["TT_CPU_POOL_HET_GROUP"] = "1"
    identity = allocation_identity()
    if identity != (manifest["leader_job_id"], manifest["extra_component_job_id"], "1"):
        raise _fatal("cpu_pool_configuration", "CPU worker allocation does not match pool")
    return identity


def _check_manifest(manifest):
    for key in ("evaluation_file", "task_config"):
        if _digest(manifest[key]) != manifest[key + "_sha256"]:
            raise _fatal("cpu_pool_configuration", "Frozen CPU pool input changed: " + key)


def _request_paths(manifest, request):
    if request.get("session") != manifest["session"]:
        raise _fatal("cpu_pool_protocol", "CPU pool request session mismatch")
    root = Path(manifest["work_root"]).resolve(strict=True)
    work = Path(request["temp_dir"]).resolve(strict=True)
    program = Path(request["program_path"]).resolve(strict=True)
    if work == root or not work.is_relative_to(root) or not program.is_relative_to(work):
        raise _fatal("cpu_pool_protocol", "CPU pool candidate path is outside its private workspace")
    return str(program), str(work)


def _ledger_closed(path):
    """Every backend opened by this trusted evaluator must prove local closure."""
    if not path.exists():
        return False
    opened, closed = set(), set()
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            event = json.loads(line)
            if event.get("event") == "opened":
                opened.add(event["token"])
            elif event.get("event") == "closed":
                closed.add(event["token"])
            else:
                return False
    return opened == closed


class CpuPool:
    def __init__(self, evaluation_file, execution_backend_config, config):
        self.config = _validate_config(config)
        backend = SlurmBwrapExecutionBackendConfig.from_dict(execution_backend_config["slurm_bwrap"])
        if backend.step_cpus != 1 or backend.logical_cpus != 2:
            raise _fatal("cpu_pool_configuration", "CPU pool requires the one-core/two-logical-CPU backend")
        self.cleanup_seconds = 2 * backend.cleanup_timeout_seconds + 20
        # Existing artifacts can repeat the full solution and ASCII JSON can
        # expand Unicode. This bounds transport without tightening task data.
        self.result_limit = 12 * backend.max_result_bytes + 12 * backend.output_limit_bytes + _CONTROL_LIMIT
        self._condition = threading.Condition(threading.RLock())
        self._available = deque([0] * config["main_slots"])
        self._waiters = deque()
        self._pending_results = {}
        self._active = 0
        self._poison = None
        self._closing = False
        self._closed = False
        self._ready = False
        self._heartbeat_stop = threading.Event()
        self._channel = None
        self._worker_ready = {}
        self._worker_stopped = {}
        self._worker_failures = {}
        self._failure_writer = None
        self._launcher = None
        leader, component, group = allocation_identity()
        if os.environ.get("SLURM_HET_SIZE") != "2" or group != "0":
            raise _fatal("cpu_pool_configuration", "CPU pool manager requires component zero of a two-component Slurm allocation")
        extra_component = os.environ.get("SLURM_JOB_ID_HET_GROUP_1", "")
        if not extra_component.isdigit() or extra_component == component:
            raise _fatal("cpu_pool_configuration", "CPU pool requires a distinct CPU component")
        configured_root = Path(os.environ["TT_CPU_POOL_ROOT"])
        if not configured_root.is_absolute():
            raise _fatal("cpu_pool_configuration", "TT_CPU_POOL_ROOT must be an absolute shared path")
        configured_root.mkdir(parents=True, exist_ok=True)
        self.session = uuid.uuid4().hex
        self.root = configured_root.resolve() / self.session
        self.root.mkdir(mode=0o700)
        self.control = self.root / "control"
        self.control.mkdir(mode=0o700)
        work = self.root / "work"
        work.mkdir(mode=0o700)
        self.work_root = str(work)
        self.stop_path = self.control / "stop.json"
        self._local_root = Path(tempfile.mkdtemp(prefix="tt-cpu-pool-manager-", dir="/tmp"))
        self._local_stop = self._local_root / "stop"
        task_config = str(Path(os.environ["OPENEVOLVE_CONFIG_PATH"]).resolve(strict=True))
        evaluation_file = str(Path(evaluation_file).resolve(strict=True))
        self.manifest = {"schema_version": 1, "control_protocol": "slurm_stdio_v1", "session": self.session, "config": config,
                         "leader_job_id": leader, "main_component_job_id": component,
                         "extra_component_job_id": extra_component,
                         "main_node": _node(), "work_root": self.work_root,
                         "evaluation_file": evaluation_file, "evaluation_file_sha256": _digest(evaluation_file),
                         "task_config": task_config, "task_config_sha256": _digest(task_config),
                         "backend_config": execution_backend_config, "python": sys.executable,
                         "python_path": list(sys.path), "cleanup_seconds": self.cleanup_seconds,
                         "result_limit": self.result_limit}
        self.nodes = {0: _node()}
        for rank in range(config["extra_nodes"]):
            directory = self.control / ("node-" + str(rank))
            directory.mkdir()
            (directory / "requests").mkdir()
            (directory / "results").mkdir()
        _write(self.control / "manifest.json", self.manifest)
        os.environ["TT_CPU_POOL_STOP_FILE"] = str(self._local_stop)
        os.environ["TT_CPU_POOL_HET_GROUP"] = "0"
        os.environ.pop("SLURM_OVERLAP", None)
        self._monitor = threading.Thread(target=self._monitor_loop, name="cpu-pool-liveness", daemon=True)
        try:
            command = ["srun", "--jobid", leader, "--het-group=1", "--nodes", str(config["extra_nodes"]),
                       "--ntasks", str(config["extra_nodes"]), "--ntasks-per-node=1", "--cpus-per-task=1",
                       "--exclusive", "--exact", "--mem=0", "--gres=none", "--cpu-bind=cores",
                       "--kill-on-bad-exit=1", "--input=all", sys.executable, str(Path(__file__).resolve()),
                       "--worker", str(self.control)]
            env = dict(os.environ)
            env.pop("SLURM_OVERLAP", None)
            env["PYTHONPATH"] = os.pathsep.join(p for p in sys.path if p)
            self._launcher = subprocess.Popen(command, env=env, stdin=subprocess.PIPE,
                                               stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                               start_new_session=True)
            self._channel = ManagerControl(self._launcher, self.session, self._worker_event,
                                           self._monitor_failed, lease_seconds=_LEASE_SECONDS)
            self._channel.start()
            self._monitor.start()
            deadline = time.monotonic() + 120
            ready = {}
            while len(ready) != config["extra_nodes"]:
                self._check_liveness()
                for rank in range(config["extra_nodes"]):
                    row = self._worker_ready.get(rank)
                    if row is None:
                        continue
                    if (row.get("session") != self.session or row.get("rank") != rank
                            or row.get("component_job_id") != self.manifest["extra_component_job_id"]
                            or row.get("quota") != config["extra_slots"]
                            or row.get("task_config_sha256") != self.manifest["task_config_sha256"]):
                        raise _fatal("cpu_pool_configuration", "CPU worker readiness does not match its allocation")
                    ready[rank] = row
                if time.monotonic() > deadline:
                    raise _fatal("cpu_pool_startup_timeout", "CPU workers did not become ready within 120 seconds")
                time.sleep(.1)
            hosts = [r["node"] for r in ready.values()]
            if len(set(hosts)) != len(hosts) or self.nodes[0] in hosts:
                raise _fatal("cpu_pool_configuration", "CPU workers are not on distinct extra nodes")
            for rank, row in ready.items():
                self.nodes[rank + 1] = row["node"]
                self._available.extend([rank + 1] * config["extra_slots"])
            _write(self.control / "ready.json", {"session": self.session, "nodes": self.nodes, "config": config})
            self._ready = True
        except BaseException as exc:
            self.abort("worker_startup_failed", failure=exc)
            try:
                self.close()
            except BaseException as cleanup_exc:
                if isinstance(exc, ResourceContainmentFatal):
                    exc.diagnostics["startup_cleanup_error"] = str(cleanup_exc)
                    exc.diagnostics["closure_verified"] = False
            raise

    def _worker_event(self, record):
        rank = record.get("rank")
        if type(rank) is not int or not 0 <= rank < self.config["extra_nodes"]:
            raise _fatal("cpu_pool_protocol", "CPU control event has an invalid worker rank")
        event = record.get("event")
        if event == "ready":
            self._worker_ready[rank] = record
        elif event == "fatal":
            self._worker_failures.setdefault(rank, record)
            detail = record["fatal"]
            diagnostics = dict(detail.get("diagnostics", {}))
            origin_rank = diagnostics.get("remote_diagnostics_rank")
            if origin_rank is not None:
                if type(origin_rank) is not int or not 0 <= origin_rank < self.config["extra_nodes"]:
                    raise _fatal("cpu_pool_protocol", "Remote diagnostic source rank is invalid")
                diagnostics.update(
                    remote_diagnostics_path=str(self.control / ("node-" + str(origin_rank)) / "first_failure.json"),
                    diagnostics_origin_node=self.nodes.get(origin_rank + 1),
                    remote_diagnostics_status="pending",
                )
            failure = ResourceContainmentFatal(detail["reason_code"], detail["message"], diagnostics={
                **diagnostics, "node": record.get("node"),
                "request_id": record.get("request_id"), "worker_rank": rank,
            })
            self.abort(failure.reason_code, failure=failure)
        elif event == "stopped":
            self._worker_stopped[rank] = record
            if not self._closing:
                self.abort("cpu_pool_worker_lost", failure=_fatal(
                    "cpu_pool_worker_lost", "CPU worker stopped before pool shutdown", rank=rank))
        else:
            raise _fatal("cpu_pool_protocol", "Unexpected CPU control event", event=event)

    def _monitor_failed(self, exc):
        self._heartbeat_stop.set()
        failure = exc if isinstance(exc, ResourceContainmentFatal) else _fatal(
            "cpu_pool_liveness", "CPU pool monitor failed", error=str(exc))
        if self._channel is not None and self._channel.log_tail:
            failure.diagnostics["worker_log_tail"] = self._channel.log_tail
        self.abort(failure.reason_code, failure=failure)

    def _monitor_loop(self):
        # One filesystem observer for the whole pool. Waiting evaluator threads
        # never poll the same stop files or open absent result files themselves.
        while not self._heartbeat_stop.is_set():
            try:
                if not self._closing:
                    self._poll_liveness()
                    retry_io(self._notify_ready_results, cancelled=self._heartbeat_stop)
            except Exception as exc:
                self._monitor_failed(exc)
                return
            self._heartbeat_stop.wait(_POLL_SECONDS)

    def _check_liveness(self):
        if self._poison is not None:
            raise self._poison
        if self._closing:
            raise _fatal("cpu_pool_stopped", "CPU pool is stopping")

    def _poll_liveness(self):
        self._check_liveness()
        # The pipe reader drains original failures before reporting launcher
        # loss. Filesystem status and launcher.poll() here could race that reader.

    def _worker_stop_failure(self):
        # The control reader establishes the original cause before waking any
        # result waiter. Do not consult shared storage on the failure path.
        return self._poison

    def _worker_failure(self, message, **diagnostics):
        return self._poison or _fatal("cpu_pool_worker_lost", message, **diagnostics)

    def _notify_ready_results(self):
        with self._condition:
            pending_by_node = {}
            for request_id, (node_index, ready) in self._pending_results.items():
                if not ready.is_set():
                    pending_by_node.setdefault(node_index, {})[request_id + ".json"] = ready
        for node_index, pending in pending_by_node.items():
            result_directory = self.control / ("node-" + str(node_index - 1)) / "results"
            # Workers atomically rename complete responses into this directory.
            # Directory entry names suffice; stat/read/decode remain with the
            # one evaluator that owns the response, outside the lease thread.
            with os.scandir(result_directory) as entries:
                ready = [pending[entry.name] for entry in entries if entry.name in pending]
            for event in ready:
                event.set()

    def abort(self, reason="cpu_pool_aborted", *, failure=None, request=None, node=None):
        with self._condition:
            if self._closed or self._closing:
                return
            if self._poison is None:
                self._poison = failure if isinstance(failure, ResourceContainmentFatal) else _fatal(
                    "cpu_pool_stopped", "CPU pool stopped: " + str(reason)
                    + (": " + str(failure)[:8000] if failure is not None else ""),
                    **(_exception_diagnostics(failure, request) if failure is not None else {}))
            self._closing = True
            self._heartbeat_stop.set()
            cancel_cpu_pool_execution()
            failure_path = self.control / "first_failure.json"
            self._poison.diagnostics["first_failure_path"] = str(failure_path)
            record = {"schema_version": 1, "session": self.session, "time": time.time(),
                      "reason": str(reason)[:2000],
                      "node": node if node is not None else self._poison.diagnostics.get("node"),
                      "request_id": (request or {}).get("request_id", self._poison.diagnostics.get("request_id")),
                      "request": request,
                      "fatal": {"reason_code": self._poison.reason_code,
                                "message": str(self._poison)[:8000],
                                "diagnostics": dict(self._poison.diagnostics)}}
            if self._channel is not None:
                try:
                    self._channel.stop(record)
                except Exception as exc:
                    self._poison.diagnostics["control_stop_error"] = str(exc)[:2000]
            # All waiters see this same in-memory exception. Recording it must
            # not delay cancellation when the shared filesystem is unavailable.
            for _, ready in self._pending_results.values():
                ready.set()
            self._condition.notify_all()
        self._local_stop.touch(exist_ok=True)

        def persist():
            try:
                _write(self._local_root / "first_failure.json", record)
                if reason != "pool_close" or failure is not None:
                    retry_io(lambda: _write(failure_path, record))
                retry_io(lambda: _write(self.stop_path, {"session": self.session, "reason": str(reason)[:2000]}))
                if self._channel is not None:
                    tail = self._channel.log_tail
                    retry_io(lambda: (self.control / "workers.log").write_text(tail))
            except Exception as exc:
                self._poison.diagnostics["failure_record_error"] = str(exc)[:2000]
        self._failure_writer = threading.Thread(target=persist, name="cpu-pool-diagnostics", daemon=True)
        self._failure_writer.start()

    def evaluate(self, local_evaluate_function, program_path, temp_dir):
        ticket = object()
        node_index = None
        normal = False
        request = {"session": self.session, "request_id": uuid.uuid4().hex,
                   "program_path": str(program_path), "temp_dir": str(temp_dir)}
        try:
            retry_io(lambda: _request_paths(self.manifest, request), cancelled=self._heartbeat_stop)
            with self._condition:
                self._waiters.append(ticket)
                while True:
                    self._check_liveness()
                    if self._waiters[0] is ticket and self._available:
                        self._waiters.popleft()
                        node_index = self._available.popleft()
                        self._active += 1
                        self._condition.notify_all()
                        break
                    self._condition.wait()
            if node_index == 0:
                if "temp_dir" in inspect.signature(local_evaluate_function).parameters:
                    result = local_evaluate_function(program_path, temp_dir)
                else:
                    result = local_evaluate_function(program_path)
            else:
                node_root = self.control / ("node-" + str(node_index - 1))
                result_path = node_root / "results" / (request["request_id"] + ".json")
                ready = threading.Event()
                with self._condition:
                    self._check_liveness()
                    self._pending_results[request["request_id"]] = (node_index, ready)
                _write(node_root / "requests" / (request["request_id"] + ".json"), request)
                ready.wait()
                with self._condition:
                    self._check_liveness()
                response = retry_io(lambda: _read(result_path, self.result_limit), cancelled=self._heartbeat_stop)
                if response is None:
                    raise _fatal("cpu_pool_protocol", "Published CPU pool result disappeared")
                if response.get("session") != self.session or response.get("request_id") != request["request_id"]:
                    raise _fatal("cpu_pool_protocol", "CPU worker returned another request's result")
                if response.get("fatal"):
                    failure = response["fatal"]
                    worker_failure = self._worker_stop_failure()
                    if worker_failure is not None:
                        worker_failure.diagnostics["worker_response"] = {
                            "request_id": request["request_id"], "fatal": failure,
                            "closure_verified": response.get("closure_verified"),
                        }
                        raise worker_failure
                    raise ResourceContainmentFatal(failure["reason_code"], failure["message"], diagnostics=failure.get("diagnostics"))
                decoded = _decode(response["result"])
                result = EvaluationResult(decoded["metrics"], decoded["artifacts"]) if response["result_kind"] == "EvaluationResult" else decoded
                retry_io(lambda: result_path.unlink(missing_ok=True), cancelled=self._heartbeat_stop)
            _verify_result(result, self.nodes[node_index])
            with self._condition:
                self._check_liveness()
            normal = True
            return result
        except BaseException as exc:
            original_failure = self._poison
            worker_stop = getattr(exc, "diagnostics", {}).get("worker_stop_path")
            self.abort(getattr(exc, "reason_code", type(exc).__name__), failure=exc,
                       request=None if worker_stop else request,
                       node=exc.diagnostics.get("node") if worker_stop else self.nodes.get(node_index))
            if original_failure is not None:
                raise original_failure
            if isinstance(exc, ResourceContainmentFatal):
                raise
            raise _fatal("cpu_pool_evaluation_failed", "CPU pool evaluator failed", error=str(exc), node=node_index) from exc
        finally:
            with self._condition:
                self._pending_results.pop(request["request_id"], None)
                if ticket in self._waiters:
                    self._waiters.remove(ticket)
                if node_index is not None:
                    self._active -= 1
                    if normal and not self._closing:
                        self._available.append(node_index)
                self._condition.notify_all()

    def close(self):
        with self._condition:
            if self._closed:
                return
        self.abort("pool_close")
        if not self._ready and self._launcher is not None and self._launcher.poll() is None:
            self._launcher.send_signal(signal.SIGINT)
        deadline = time.monotonic() + self.cleanup_seconds
        failure = None
        try:
            while True:
                states = [self._worker_stopped.get(rank) for rank in range(self.config["extra_nodes"])]
                with self._condition:
                    local_drained = self._active == 0
                launcher_done = self._launcher is None or self._launcher.poll() is not None
                workers_drained = all(s and s.get("session") == self.session and s.get("closure_verified") is True for s in states)
                # No request can be issued before the constructor's ready
                # barrier. A reaped startup launcher therefore has no candidate
                # work whose closure could be hidden by a missing ready file.
                if launcher_done and local_drained and (workers_drained or not self._ready or self._launcher is None):
                    break
                if time.monotonic() > deadline:
                    failure = _fatal("closure_unverified", "CPU pool shutdown did not prove worker and candidate closure",
                                     control=str(self.control), local_active=self._active)
                    if self._launcher is not None and self._launcher.poll() is None:
                        self._launcher.send_signal(signal.SIGINT)
                        try:
                            self._launcher.wait(timeout=10)
                        except subprocess.TimeoutExpired:
                            self._launcher.kill()
                            self._launcher.wait(timeout=10)
                    break
                time.sleep(.1)
        finally:
            self._heartbeat_stop.set()
            if self._channel is not None:
                self._channel.close(timeout=2)
            if self._monitor.ident is not None:
                self._monitor.join(timeout=2)
            if self._failure_writer is not None:
                self._failure_writer.join(timeout=2)
                if (not self._failure_writer.is_alive() and failure is None
                        and "failure_record_error" not in self._poison.diagnostics):
                    shutil.rmtree(self._local_root, ignore_errors=True)
            if self._launcher is not None:
                for stream in (getattr(self._launcher, "stdin", None), getattr(self._launcher, "stdout", None)):
                    if stream is not None:
                        stream.close()
            with self._condition:
                self._closed = True
                self._condition.notify_all()
        if failure:
            raise failure


def get_cpu_pool(evaluation_file, execution_backend_config):
    global _singleton
    raw = os.environ.get("TT_CPU_POOL_CONFIG_JSON")
    if raw is None:
        return None
    if os.environ.get("TT_CPU_POOL_VALIDATED") != "1":
        raise _fatal("cpu_pool_configuration", "CPU pool allocation has not passed launch validation")
    if not isinstance(execution_backend_config, dict) or execution_backend_config.get("type") != "slurm_bwrap":
        raise _fatal("cpu_pool_configuration", "CPU pool requires the slurm_bwrap backend")
    try:
        config = _validate_config(json.loads(raw))
        identity = (str(Path(evaluation_file).resolve(strict=True)),
                    str(Path(os.environ["OPENEVOLVE_CONFIG_PATH"]).resolve(strict=True)),
                    _digest(os.environ["OPENEVOLVE_CONFIG_PATH"]), json.dumps(execution_backend_config, sort_keys=True), raw)
        with _singleton_lock:
            if _singleton is None:
                instance = CpuPool(evaluation_file, execution_backend_config, config)
                instance.identity = identity
                _singleton = instance
            elif _singleton.identity != identity:
                raise _fatal("cpu_pool_configuration", "One process cannot share its CPU pool across different frozen task configurations")
            return _singleton
    except ResourceContainmentFatal:
        raise
    except Exception as exc:
        raise _fatal("cpu_pool_configuration", "Cannot initialize CPU pool", error=str(exc)) from exc


def _execute(control, request_path, output, *, cooperative_signals=False):
    manifest = _read(control / "manifest.json")
    request = _read(request_path)
    response = {"session": manifest["session"], "request_id": request["request_id"]}
    ledger = output.with_suffix(".closure.jsonl")
    ledger.touch(exist_ok=False)
    os.environ["TT_CPU_POOL_CLOSURE_LEDGER"] = str(ledger)
    previous_handlers = {}
    cancellation_signal = None

    def request_cancellation(signum, _frame):
        nonlocal cancellation_signal
        if cancellation_signal is None:
            # Record first: another signal must not reenter Event.set's lock.
            cancellation_signal = signum
            cancel_cpu_pool_execution()

    try:
        if cooperative_signals:
            if threading.current_thread() is not threading.main_thread():
                raise _fatal("cpu_pool_configuration", "Evaluator signal handling requires the main thread")
            for signum in (signal.SIGINT, signal.SIGTERM):
                previous_handlers[signum] = signal.signal(signum, request_cancellation)
        _check_manifest(manifest)
        program, work = _request_paths(manifest, request)
        sys.path[:] = manifest["python_path"]
        os.environ["OPENEVOLVE_CONFIG_PATH"] = manifest["task_config"]
        _worker_allocation_identity(manifest)
        os.environ.setdefault("TT_CPU_POOL_STOP_FILE", str(control / "stop.json"))
        evaluation_file = manifest["evaluation_file"]
        sys.path.insert(0, str(Path(evaluation_file).parent))
        spec = importlib.util.spec_from_file_location("evaluation_module", evaluation_file)
        module = importlib.util.module_from_spec(spec)
        sys.modules["evaluation_module"] = module
        spec.loader.exec_module(module)
        function = module.evaluate
        result = function(program, work) if "temp_dir" in inspect.signature(function).parameters else function(program)
        _verify_result(result, _node())
        response["closure_verified"] = _ledger_closed(ledger)
        if not response["closure_verified"]:
            raise _fatal("closure_unverified", "Trusted evaluator did not close every CPU backend invocation")
        if cancellation_signal is not None:
            raise _fatal("cpu_pool_stopped", "CPU evaluation pool cancelled execution")
        response["result_kind"] = "EvaluationResult" if isinstance(result, EvaluationResult) else "dict"
        response["result"] = _encode({"metrics": result.metrics, "artifacts": result.artifacts} if isinstance(result, EvaluationResult) else result)
        _write(output, response, manifest["result_limit"])
        # A cancellation during encoding/publication is still fatal. The worker
        # reads this response only after the evaluator process has exited.
        if cancellation_signal is not None:
            raise _fatal("cpu_pool_stopped", "CPU evaluation pool cancelled execution")
        return 0
    except BaseException as exc:
        response["closure_verified"] = _ledger_closed(ledger)
        response["fatal"] = {"reason_code": getattr(exc, "reason_code", "cpu_pool_evaluator_failed"),
                             "message": str(exc)[:8000], "diagnostics": {**_exception_diagnostics(exc, request),
                                                                         **({"cancellation_signal": cancellation_signal}
                                                                            if cancellation_signal is not None else {}),
                                                                         "closure_verified": response["closure_verified"]}}
        response.pop("result", None)
        response.pop("result_kind", None)
        _write(output, response, manifest["result_limit"])
        return 1
    finally:
        for signum, previous in previous_handlers.items():
            signal.signal(signum, previous)


def _worker(control):
    manifest = retry_io(lambda: _read(control / "manifest.json"))
    config = _validate_config(manifest["config"])
    if manifest.get("control_protocol") != "slurm_stdio_v1":
        raise _fatal("cpu_pool_protocol", "CPU worker requires its Slurm control channel")
    rank = int(os.environ["SLURM_PROCID"])
    if not 0 <= rank < config["extra_nodes"]:
        raise ValueError("CPU worker rank is outside allocation")
    node_root = control / ("node-" + str(rank))
    local = Path(tempfile.mkdtemp(prefix="tt-cpu-pool-worker-", dir="/tmp"))
    local_stop = local / "stop"
    os.environ["TT_CPU_POOL_STOP_FILE"] = str(local_stop)
    os.environ.pop("SLURM_OVERLAP", None)
    _, component, _ = _worker_allocation_identity(manifest)
    _write(local / "manifest.json", manifest)
    stopping = threading.Event()
    incoming, outgoing, published = queue.Queue(config["extra_slots"]), queue.Queue(), queue.Queue()
    active = {}
    active_lock = threading.RLock()
    stop_record = None
    stop_signal = None
    stop_at = None
    unverified = False
    channel = None

    def record_stop(failure, source, request_id=None):
        nonlocal stop_record, stop_at
        with active_lock:
            if stop_record is not None:
                return
            diagnostics = {**failure.get("diagnostics", {}), "stop_source": source}
            if source == "evaluator":
                # Only the node that received this child's failure can read
                # its local control/progress files. Stop echoes retain the
                # original reference and never archive another node's /tmp.
                diagnostics.update(
                    remote_diagnostics_rank=rank,
                    remote_diagnostics_path=str(node_root / "first_failure.json"),
                    diagnostics_origin_node=_node(),
                    remote_diagnostics_status="pending",
                )
            stop_record = {"schema_version": 1, "session": manifest["session"], "node": _node(),
                           "time": time.time(), "request_id": request_id, "fatal": {
                               **failure, "diagnostics": diagnostics,
                           }}
            stopping.set()
            stop_at = time.monotonic()
            processes = [item["proc"] for item in active.values() if item.get("proc") is not None]
        # No shared I/O before reporting the cause or interrupting evaluators.
        # The node-local stop flag also reaches the trusted Slurm supervisors.
        try:
            if channel is not None:
                channel.publish({"event": "fatal", **stop_record})
        except Exception as exc:
            stop_record["fatal"]["diagnostics"]["control_publish_error"] = str(exc)[:2000]
        finally:
            local_stop.touch(exist_ok=True)
            for proc in processes:
                if proc.poll() is None:
                    proc.send_signal(signal.SIGINT)

    def control_stop(record):
        failure = record.get("fatal") or {
            "reason_code": "cpu_pool_stopped", "message": "CPU pool requested worker shutdown",
            "diagnostics": {"pool_stop_reason": record.get("reason")},
        }
        record_stop(failure, record.get("source", "pool_stop"), record.get("request_id"))

    def request_signal_stop(signum, _frame):
        nonlocal stop_signal
        if stop_signal is None:
            stop_signal = signum

    for sig in (signal.SIGINT, signal.SIGTERM):
        signal.signal(sig, request_signal_stop)
    channel = WorkerControl(manifest["session"], rank, control_stop, lease_seconds=_LEASE_SECONDS)
    channel.start()

    def storage_loop():
        # Only this daemon touches the shared request/result directories. The
        # supervising main/control threads retain access to local child outputs
        # and closure ledgers even while a Lustre syscall has not returned.
        seen = set()
        try:
            retry_io(lambda: _check_manifest(manifest), cancelled=stopping)
            ready = {"session": manifest["session"], "rank": rank, "node": _node(),
                     "component_job_id": component, "quota": config["extra_slots"],
                     "task_config_sha256": manifest["task_config_sha256"]}
            channel.publish({"event": "ready", **ready})
            retry_io(lambda: _write(node_root / "ready.json", ready), cancelled=stopping)
            while not stopping.is_set():
                while not outgoing.empty():
                    request_id, response = outgoing.get_nowait()
                    # Re-publish only the same completed response. Requests and
                    # candidate execution are never retried or re-created.
                    retry_io(lambda: _write(node_root / "results" / (request_id + ".json"),
                                             response, manifest["result_limit"]), cancelled=stopping)
                    retry_io(lambda: (node_root / "requests" / (request_id + ".json")).unlink(missing_ok=True),
                             cancelled=stopping)
                    published.put(request_id)
                if not incoming.full():
                    def scan_requests():
                        # pathlib.glob may suppress directory I/O errors.
                        with os.scandir(node_root / "requests") as entries:
                            return sorted(Path(e.path) for e in entries if e.name.endswith(".json"))
                    paths = retry_io(scan_requests, cancelled=stopping)
                    for path in paths:
                        if incoming.full() or stopping.is_set():
                            break
                        if path.stem in seen:
                            continue
                        request = retry_io(lambda: _read(path), cancelled=stopping)
                        retry_io(lambda: _request_paths(manifest, request), cancelled=stopping)
                        if request["request_id"] != path.stem:
                            raise ValueError("CPU pool request filename mismatch")
                        # A local immutable copy lets child startup/cleanup use
                        # the same request without another shared control read.
                        request_path = local / (path.stem + ".request.json")
                        _write(request_path, request)
                        seen.add(path.stem)
                        incoming.put((path.stem, request_path))
                stopping.wait(_POLL_SECONDS)
        except BaseException as exc:
            record_stop({"reason_code": getattr(exc, "reason_code", "cpu_pool_storage_failed"),
                         "message": str(exc)[:8000] or type(exc).__name__,
                         "diagnostics": _exception_diagnostics(exc)}, "worker_storage")

    storage = threading.Thread(target=storage_loop, name="cpu-worker-storage", daemon=True)
    storage.start()
    try:
        while True:
            if stop_signal is not None:
                record_stop({"reason_code": "cpu_pool_worker_signal",
                             "message": "CPU worker received " + signal.Signals(stop_signal).name,
                             "diagnostics": {"signal": stop_signal}}, "signal")
            while not published.empty():
                request_id = published.get_nowait()
                with active_lock:
                    item = active.pop(request_id, None)
                if item is not None:
                    item["output"].unlink(missing_ok=True)
                    item["request"].unlink(missing_ok=True)
                    item["output"].with_suffix(".closure.jsonl").unlink(missing_ok=True)
            with active_lock:
                items = list(active.items())
            for request_id, item in items:
                proc = item["proc"]
                if proc is None or proc.poll() is None or item.get("response") is not None:
                    continue
                response = _read(item["output"], manifest["result_limit"])
                if response is None:
                    response = {"session": manifest["session"], "request_id": request_id,
                                "closure_verified": False,
                                "fatal": {"reason_code": "closure_unverified", "message": "Trusted evaluator exited without a result",
                                          "diagnostics": {"returncode": proc.returncode}}}
                item["response"] = response
                if response.get("closure_verified") is not True:
                    unverified = True
                if response.get("fatal"):
                    record_stop(response["fatal"], "evaluator", request_id)
                elif response.get("closure_verified") is not True:
                    record_stop({"reason_code": "closure_unverified", "message": "CPU worker result did not verify closure",
                                 "diagnostics": {"closure_verified": response.get("closure_verified")}}, "evaluator", request_id)
                if not stopping.is_set():
                    outgoing.put((request_id, response))
            if stopping.is_set():
                # Completed responses awaiting shared publication do not delay
                # shutdown; the manager is already poisoned via the pipe.
                if all(item.get("response") is not None for _, item in items):
                    break
                if time.monotonic() - stop_at > manifest["cleanup_seconds"]:
                    unverified = True
                    break
            else:
                while not incoming.empty():
                    with active_lock:
                        if stopping.is_set() or len(active) >= config["extra_slots"]:
                            break
                        request_id, request_path = incoming.get_nowait()
                        output = local / (request_id + ".child.json")
                        item = {"proc": None, "request": request_path, "output": output}
                        active[request_id] = item
                    command = [manifest["python"], str(Path(__file__).resolve()), "--execute",
                               str(local), str(request_path), str(output)]
                    proc = subprocess.Popen(command, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
                                            stderr=subprocess.DEVNULL, start_new_session=True)
                    with active_lock:
                        item["proc"] = proc
                        cancel = stopping.is_set()
                    if cancel and proc.poll() is None:
                        proc.send_signal(signal.SIGINT)
            time.sleep(_POLL_SECONDS)
    except BaseException as exc:
        record_stop({"reason_code": getattr(exc, "reason_code", "cpu_pool_worker_failed"),
                     "message": str(exc)[:8000] or type(exc).__name__,
                     "diagnostics": _exception_diagnostics(exc)}, "worker_exception")
        raise
    finally:
        stopping.set()
        with active_lock:
            items = list(active.values())
        for item in items:
            proc = item.get("proc")
            if proc is not None and proc.poll() is None:
                proc.send_signal(signal.SIGINT)
        deadline = time.monotonic() + manifest["cleanup_seconds"]
        for item in items:
            proc = item.get("proc")
            if proc is None:
                unverified = True
                continue
            try:
                proc.wait(timeout=max(.1, deadline - time.monotonic()))
                response = item.get("response") or _read(item["output"], manifest["result_limit"])
                if not response or response.get("closure_verified") is not True:
                    unverified = True
            except subprocess.TimeoutExpired:
                unverified = True
                proc.kill()
                proc.wait(timeout=10)
        stopped = {"session": manifest["session"], "node": _node(), "closure_verified": not unverified,
                   "first_failure_request_id": stop_record.get("request_id") if stop_record else None}
        try:
            channel.publish({"event": "stopped", **stopped})
        except Exception as exc:
            # A broken pipe must not skip local evidence or channel teardown.
            # The manager still requires its acknowledgement to verify closure.
            stopped["control_publish_error"] = str(exc)[:2000]
            unverified = True

        persisted = threading.Event()

        def persist():
            try:
                if stop_record is not None:
                    _write(local / "stop_reason.json", stop_record)
                    retry_io(lambda: _write(node_root / "stop_reason.json", stop_record))
                retry_io(lambda: _write(node_root / "stopped.json", stopped))
                if stop_record is not None and stop_record["fatal"]["diagnostics"].get("stop_source") == "evaluator":
                    from openevolve.modular_utils.execution_diagnostics import persist_first_failure

                    detail = stop_record["fatal"]
                    failure = ResourceContainmentFatal(detail["reason_code"], detail["message"], diagnostics={
                        **detail["diagnostics"], "remote_diagnostics_status": "written",
                    })
                    # Already reported fatal/stopped over Slurm stdout. Archive
                    # on this source node without delaying cancellation/closure.
                    if persist_first_failure(failure, node_root, read_local_files=True, context={
                        "session": manifest["session"], "node": _node(), "rank": rank,
                        "request_id": stop_record.get("request_id"),
                    }) is None:
                        return
                persisted.set()
            except Exception:
                # The manager already has these records through Slurm stdout.
                pass
        writer = threading.Thread(target=persist, name="cpu-worker-diagnostics", daemon=True)
        writer.start()
        channel.close(timeout=2)
        writer.join(timeout=1)
        if not unverified and persisted.is_set() and not writer.is_alive():
            shutil.rmtree(local, ignore_errors=True)
    return 1 if unverified else 0

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--worker", type=Path)
    parser.add_argument("--execute", nargs=3)
    args = parser.parse_args()
    if args.worker is not None:
        return _worker(args.worker)
    if args.execute is not None:
        return _execute(*(Path(p) for p in args.execute), cooperative_signals=True)
    parser.error("worker or execute mode required")


if __name__ == "__main__":
    raise SystemExit(main())
