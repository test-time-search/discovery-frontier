"""Opt-in, CPU-only host resource snapshots for Ray startup diagnostics."""

import argparse
from functools import lru_cache
import importlib.metadata
import json
import logging
import os
from pathlib import Path
import resource
import socket
import sys
import time


RESOURCE_DIR_ENV = "TT_RAY_DIAGNOSTICS_DIR"
THREAD_ENV = ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS")
RAY_THREAD_ENV = (
    "RAY_num_server_call_thread",
    "RAY_gcs_server_rpc_server_thread_num",
    "RAY_gcs_server_rpc_client_thread_num",
    "RAY_object_manager_rpc_threads_num",
    "RAY_num_grpc_internal_threads",
    "RAY_worker_num_grpc_internal_threads",
    "RAY_prestart_worker_first_driver",
)


def _read(path):
    try:
        return Path(path).read_text(encoding="utf-8", errors="replace").strip()
    except OSError as exc:
        return f"unavailable: {exc}"


def _cgroup_snapshot(proc=Path("/proc")):
    """Read v1/v2 limits including parent limits, using this process's mounts."""
    result = []
    mounts = _read(proc / "self/mountinfo").splitlines()
    for entry in _read(proc / "self/cgroup").splitlines():
        fields = entry.split(":", 2)
        if len(fields) != 3:
            continue
        _, controllers, membership = fields
        for mount in mounts:
            before, sep, after = mount.partition(" - ")
            left, right = before.split(), after.split()
            if not sep or len(left) < 5 or len(right) < 3:
                continue
            if controllers == "" and right[0] == "cgroup2":
                names = ("pids.current", "pids.max", "pids.events", "memory.current", "memory.max", "memory.events")
            elif right[0] == "cgroup" and "pids" in controllers.split(",") and "pids" in right[2].split(","):
                names = ("pids.current", "pids.max", "pids.events")
            elif right[0] == "cgroup" and "memory" in controllers.split(",") and "memory" in right[2].split(","):
                names = ("memory.usage_in_bytes", "memory.limit_in_bytes", "memory.failcnt")
            else:
                continue
            mount_root, mount_point = (Path(x.replace("\\040", " ")) for x in left[3:5])
            member = Path(membership)
            if ".." in member.parts:
                continue
            if member.is_relative_to(mount_root):
                current = mount_point / member.relative_to(mount_root)
            elif member == Path("/"):
                current = mount_point  # cgroup namespace rooted at this mount
            else:
                continue
            while current.is_relative_to(mount_point):
                result.append({"path": str(current), **{name: _read(current / name) for name in names}})
                if current == mount_point:
                    break
                current = current.parent
    return result


def _process_snapshot(proc=Path("/proc")):
    """Count visible same-UID threads; never read command lines or environments."""
    processes = []
    thread_count = 0
    process_count = 0
    uid = str(os.getuid())
    for path in proc.glob("[0-9]*/status"):
        fields = dict(line.split(":", 1) for line in _read(path).splitlines() if ":" in line)
        if fields.get("Uid", "").split()[:1] != [uid]:
            continue
        try:
            threads = int(fields.get("Threads", "0").strip())
            pid = int(path.parent.name)
        except ValueError:
            continue  # Process exited or its status became unreadable during the scan.
        process_count += 1
        thread_count += threads
        processes.append({"pid": pid, "name": fields.get("Name", "").strip(), "threads": threads})
        # Bound retained process details, even on hosts with many other jobs.
        processes.sort(key=lambda row: (-row["threads"], row["pid"]))
        del processes[20:]
    return {
        "same_uid_visible_processes": process_count,
        "same_uid_visible_threads": thread_count,
        "same_uid_top_processes_by_threads": processes,
    }


@lru_cache(maxsize=1)
def _ray_version():
    try:
        return importlib.metadata.version("ray")
    except importlib.metadata.PackageNotFoundError:
        return None


def _snapshot(stage):
    proc = Path("/proc")
    torch = sys.modules.get("torch")  # Never import Torch or initialize CUDA here.
    try:
        fd_count = len(list((proc / "self/fd").iterdir()))
    except OSError:
        fd_count = None
    try:
        affinity_count = len(os.sched_getaffinity(0))
    except OSError:
        affinity_count = None
    return {
        "stage": stage, "pid": os.getpid(), "time": time.time(), "host": socket.gethostname(),
        "thread_env": {key: os.environ.get(key) for key in THREAD_ENV},
        "ray_thread_env": {key: os.environ.get(key) for key in RAY_THREAD_ENV},
        "ray_version": _ray_version(),
        "torch_intra_threads": torch.get_num_threads() if torch else None,
        "torch_interop_threads": torch.get_num_interop_threads() if torch else None,
        "status": _read(proc / "self/status"), "limits": _read(proc / "self/limits"),
        "rlimit_nproc": resource.getrlimit(resource.RLIMIT_NPROC),
        "rlimit_nofile": resource.getrlimit(resource.RLIMIT_NOFILE),
        "rlimit_stack": resource.getrlimit(resource.RLIMIT_STACK),
        "fd_count": fd_count, "cpu_affinity_count": affinity_count,
        **_process_snapshot(proc),
        "threads_max": _read(proc / "sys/kernel/threads-max"),
        "pid_max": _read(proc / "sys/kernel/pid_max"),
        "file_nr": _read(proc / "sys/fs/file-nr"),
        "meminfo": _read(proc / "meminfo"),
        "cgroup_membership": _read(proc / "self/cgroup"),
        "cgroups": _cgroup_snapshot(proc),
    }


def record_host_resources(stage):
    """Best effort and opt-in: a failed diagnostic must never stop training."""
    root = os.environ.get(RESOURCE_DIR_ENV)
    if not root:
        return
    try:
        data = _snapshot(stage)
        directory = Path(root)
        directory.mkdir(parents=True, exist_ok=True)
        path = directory / f"resources.{os.getpid()}.jsonl"
        with path.open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(data, sort_keys=True) + "\n")
        logging.getLogger(__name__).info("[host-resources] stage=%s path=%s", stage, path)
    except Exception as exc:
        logging.getLogger(__name__).warning("[host-resources] snapshot unavailable at %s: %s", stage, exc)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--stage", required=True)
    args = parser.parse_args()
    os.environ[RESOURCE_DIR_ENV] = args.output_dir
    record_host_resources(args.stage)


if __name__ == "__main__":
    main()
