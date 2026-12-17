"""Trusted, stdlib-only supervisor, executed by srun outside Bubblewrap.

Do not import candidate modules here. This file can also run with system Python
when the scientific interpreter has a different Python minor version.
"""
import ctypes
import errno
import json
import os
from pathlib import Path
import resource
import selectors
import signal
import stat
import subprocess
import sys
import time
import traceback


def write_json(path, obj):
    temporary = path.with_suffix(".pending")
    temporary.write_text(json.dumps(obj))
    os.replace(temporary, path)


def preparation_progress(phase):
    """Read the last flushed trusted preparation stage, even after a timeout."""
    if phase.get("name") != "prepare":
        return None
    try:
        path = Path(phase["working_directory"]) / "preparation_progress.json"
        fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
        with os.fdopen(fd, "rb") as stream:
            info = os.fstat(stream.fileno())
            if not stat.S_ISREG(info.st_mode) or info.st_size > 16384:
                return {"read_error": "invalid preparation progress record"}
            raw = stream.read(16385)
        if len(raw) > 16384:
            return {"read_error": "oversized preparation progress record"}
        value = json.loads(raw)
        if not isinstance(value, dict):
            return {"read_error": "preparation progress must be an object"}
        return value
    except FileNotFoundError:
        return None
    except (OSError, ValueError, RecursionError) as exc:
        return {"read_error": str(exc)[:1024]}


class Capture:
    def __init__(self, limit):
        self.limit = limit
        self.head = bytearray()
        self.tail = bytearray()
        self.total = 0

    def add(self, chunk):
        self.total += len(chunk)
        remaining = self.limit // 2 - len(self.head)
        self.head.extend(chunk[:max(0, remaining)])
        self.tail.extend(chunk)
        del self.tail[:max(0, len(self.tail) - self.limit // 2)]

    def text(self):
        if self.total <= len(self.head):
            raw = self.head
        elif self.total <= len(self.head) + len(self.tail):
            raw = self.head + self.tail[len(self.head) + len(self.tail) - self.total:]
        else:
            raw = self.head + b"\n... output truncated ...\n" + self.tail
        return raw.decode("utf-8", errors="replace")


def descendants_in_step(step):
    found = set()
    for entry in step.rglob("cgroup.procs"):
        try:
            found.update(int(x) for x in entry.read_text().split())
        except FileNotFoundError:
            pass
    found.discard(os.getpid())
    return found


def counts(step):
    rss = 0
    tasks = 0
    processes = 0
    for pid in descendants_in_step(step):
        try:
            status = Path("/proc/{}/status".format(pid)).read_text()
        except (FileNotFoundError, ProcessLookupError):
            continue
        processes += 1
        for line in status.splitlines():
            if line.startswith("VmRSS:"):
                rss += int(line.split()[1]) * 1024
            if line.startswith("Threads:"):
                tasks += int(line.split()[1])
    return rss, tasks, processes


def work_usage(root, max_bytes, max_entries):
    """Bound traversal using directory descriptors, even during rename races."""
    size, entries = 0, 0
    flags = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW | os.O_CLOEXEC
    # Keep only one open descriptor per depth. Holding one fd per discovered
    # directory would let a wide tree exhaust the trusted supervisor's fd limit.
    stack = []
    directory_fd = os.open(root, flags)
    try:
        stack.append((directory_fd, os.scandir(directory_fd)))
        while stack:
            directory_fd, children = stack[-1]
            try:
                child = next(children)
            except StopIteration:
                children.close()
                os.close(directory_fd)
                stack.pop()
                continue
            entries += 1
            if entries > max_entries:
                return size, entries
            try:
                info = child.stat(follow_symlinks=False)
                if stat.S_ISREG(info.st_mode):
                    size += info.st_size
                elif stat.S_ISDIR(info.st_mode):
                    child_fd = os.open(child.name, flags, dir_fd=directory_fd)
                    try:
                        child_scan = os.scandir(child_fd)
                    except BaseException:
                        os.close(child_fd)
                        raise
                    stack.append((child_fd, child_scan))
            except OSError as exc:
                if exc.errno not in (errno.ENOENT, errno.ENOTDIR, errno.ELOOP):
                    raise
            if size > max_bytes:
                return size, entries
        return size, entries
    finally:
        for directory_fd, children in reversed(stack):
            children.close()
            os.close(directory_fd)


def parse_cpuset(raw):
    found = set()
    for part in raw.strip().split(","):
        if not part:
            continue
        bounds = part.split("-")
        if len(bounds) == 1:
            found.add(int(bounds[0]))
        else:
            found.update(range(int(bounds[0]), int(bounds[1]) + 1))
    return sorted(found)


def memory_peak(user):
    """Read the kernel's cumulative step/user peak, excluding Slurm daemons."""
    try:
        with (user / "memory.peak").open() as stream:
            raw = stream.read(64).strip()
        if not raw.isdigit():
            raise ValueError("invalid memory.peak counter")
        return {"memory_peak_bytes": int(raw)}
    except (OSError, ValueError) as exc:
        # Optional measurement: unavailable is not zero and does not change
        # containment, which is separately established from memory.max.
        return {"memory_peak_bytes": None, "memory_peak_unavailable": str(exc)}


def containment(request):
    job = request["job_id"]
    step_id = os.environ.get("SLURM_STEP_ID", "")
    leader = request.get("leader_job_id", job)
    if not step_id.isdigit() or os.environ.get("SLURM_JOB_ID") != leader:
        raise RuntimeError("not an identified same-allocation Slurm step")
    group = request.get("het_group")
    if group is not None and os.environ.get("SLURM_JOB_ID_HET_GROUP_" + str(group)) != job:
        raise RuntimeError("heterogeneous component identity does not match request")
    rel = Path("/proc/self/cgroup").read_text().strip().split("0::", 1)[1]
    cg = Path("/sys/fs/cgroup" + rel)
    expected = "step_" + step_id
    step = next((p for p in [cg] + list(cg.parents) if p.name == expected), None)
    if step is None or step.parent.name != "job_" + job:
        raise RuntimeError("process is outside the expected Slurm step cgroup")
    user = next((p for p in [cg] + list(cg.parents) if p.name == "user" and p.parent == step), None)
    if user is None or not cg.is_relative_to(user):
        raise RuntimeError("process is outside the expected Slurm step user subtree")
    if os.getpid() not in {int(pid) for pid in (cg / "cgroup.procs").read_text().split()}:
        raise RuntimeError("supervisor cgroup membership cannot be confirmed")
    memory = []
    for p in [cg] + list(cg.parents):
        if p == step.parent:
            break
        try:
            value = (p / "memory.max").read_text().strip()
        except FileNotFoundError:
            continue
        if value != "max":
            memory.append(int(value))
    if not memory:
        raise RuntimeError("step has no finite memory.max; isolation unavailable")
    cpus = parse_cpuset((cg / "cpuset.cpus.effective").read_text())
    if len(cpus) != request["cfg"]["logical_cpus"]:
        raise RuntimeError("actual Slurm cpuset {} does not match configured logical_cpus={}; check SMT/step_cpus".format(cpus, request["cfg"]["logical_cpus"]))
    # Slurm's AllowedRamSpace can make the actual memory limit differ from the request.
    telemetry = {"cpuset_cpus": cpus, "memory_requested_mb": request["cfg"]["memory_mb"],
                 "memory_allocation_mode": "shared_allocation" if request["cfg"]["memory_mb"] == 0 else "reserved_per_step",
                 "memory_max_bytes": min(memory), "pids_controller": (cg / "pids.max").exists(),
                 "max_tasks": request["cfg"]["max_tasks"], "task_limit_is_polling": True,
                 "max_tree_rss_mb": request["cfg"]["max_tree_rss_mb"],
                 "resource_status": "completed", "phases": []}
    telemetry["user_cgroup_path"] = str(user)
    return step, user, telemetry, job + "." + step_id


def bwrap_command(request, phase, control, info_fd):
    cfg = request["cfg"]
    work = Path(phase["working_directory"])
    roots = cfg["runtime_roots"] + phase.get("readonly_paths", cfg["readonly_paths"])
    # Phase work directories come from the trusted pipeline. Their contents are
    # candidate data, so names such as .git or resume do not identify host state.
    private_data_roots = {Path(p["working_directory"]).resolve() for p in request.get("phases", [])}
    configured_roots = {Path(p).resolve() for p in cfg["runtime_roots"] + cfg["readonly_paths"]}
    real_work, real_control = work.resolve(), control.resolve()
    # Never expose broad account/repository roots or any control directory.
    mounts = []
    forbidden = {"/", "/home", "/scratch", "/tmp", "/run", "/proc", "/sys", "/dev", "/etc", "/root"}
    for raw in roots:
        source = Path(raw)
        if not source.is_absolute() or not source.exists():
            raise RuntimeError("missing/nonabsolute readonly mount: " + str(source))
        real = source.resolve()
        if str(real) in forbidden or real_control.is_relative_to(real) or real_work.is_relative_to(real):
            raise RuntimeError("unsafe broad readonly mount: " + str(source))
        # A mounted code/runtime tree must not also expose account credentials,
        # a source checkout's .git, training checkpoints, or sibling candidates.
        # Static configured roots stay protected even if a phase aliases them.
        private_data = real in private_data_roots and real not in configured_roots
        if not private_data and source.is_dir() and any(os.path.lexists(source / name) for name in (".ssh", ".aws", ".git", "checkpoint_files", "resume")):
            raise RuntimeError("runtime mount includes control/credential/checkpoint tree: " + str(source))
        mounts.append((str(real), str(source)))
    command = ["/usr/bin/bwrap", "--unshare-user", "--unshare-pid", "--unshare-net", "--unshare-ipc", "--unshare-uts", "--unshare-cgroup",
               "--disable-userns", "--assert-userns-disabled", "--die-with-parent", "--new-session", "--cap-drop", "ALL",
               "--ro-bind", "/usr", "/usr"]
    for root in ("/bin", "/sbin", "/lib", "/lib64"):
        p = Path(root)
        if p.is_symlink():
            command += ["--symlink", os.readlink(root), root]
        elif p.exists():
            command += ["--ro-bind", root, root]
    for path in ("/etc/ld.so.cache", "/etc/ld.so.conf", "/etc/localtime"):
        if Path(path).exists():
            command += ["--ro-bind", str(Path(path).resolve()), path]
    command += ["--proc", "/proc", "--dev", "/dev", "--tmpfs", "/dev/shm", "--tmpfs", "/tmp",
                ]
    # Populate the private /tmp before mounting phase inputs below it. A later
    # tmpfs would hide /tmp-based prepared data and candidate work directories.
    for source, dest in mounts:
        command += ["--ro-bind", source, dest]
    command += ["--bind", str(work), str(work), "--chdir", str(work), "--clearenv"]
    env = {"PATH": os.path.dirname(cfg["python_executable"]) + ":/usr/bin:/bin", "HOME": str(work / ".home"),
           "TMPDIR": str(work / ".tmp"), "LANG": "C.UTF-8", "PYTHONDONTWRITEBYTECODE": "1"}
    env.update({k: str(v) for k, v in phase.get("env_vars", cfg["env_vars"]).items()})
    # The trusted scorer can bound array reconstruction without mounting /sys.
    # This value is measured by containment, never taken from candidate data.
    env["OPENEVOLVE_CGROUP_MEMORY_MAX_BYTES"] = str(request["verified_memory_max_bytes"])
    (work / ".home").mkdir(exist_ok=True)
    (work / ".tmp").mkdir(exist_ok=True)
    for k, v in env.items():
        command += ["--setenv", k, v]
    command += ["--info-fd", str(info_fd), "--", cfg["python_executable"], phase["program_path"]]
    return command


def parent_alive(request, control):
    if (control / "cancel").exists():
        return False
    if request.get("pool_stop_path") and Path(request["pool_stop_path"]).exists():
        return False
    try:
        fields = Path("/proc/{}/stat".format(request["parent_pid"])).read_text().rsplit(")", 1)[1].split()
        return fields[0] != "Z" and fields[19] == request["parent_start"]
    except (FileNotFoundError, ProcessLookupError):
        return False


def run_phase(request, phase, remaining, control, step):
    # An earlier launch attempt can arrive after its caller has cancelled it.
    # Check before Popen, not only while supervising an already running child.
    if not parent_alive(request, control):
        raise RuntimeError("Execution cancelled before phase launch")
    cfg = request["cfg"]
    start = time.monotonic()
    info_read, info_write = os.pipe()
    streams = {"stdout": Capture(cfg["output_limit_bytes"]), "stderr": Capture(cfg["output_limit_bytes"]), "info": Capture(8192)}
    command = bwrap_command(request, phase, control, info_write)
    # This supervisor is a fresh, single-threaded process: preexec is safe here.
    def limits():
        resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
        resource.setrlimit(resource.RLIMIT_FSIZE, (cfg["file_size_limit_mb"] * 1048576,) * 2)
        # Do not apply account-wide RLIMIT_NPROC or rewrite Python/native pools.
    child = subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.PIPE, stdin=subprocess.DEVNULL,
                             pass_fds=(info_write,), start_new_session=True, preexec_fn=limits, cwd="/")
    os.close(info_write)
    poller = selectors.DefaultSelector()
    for fd, name in ((child.stdout.fileno(), "stdout"), (child.stderr.fileno(), "stderr"), (info_read, "info")):
        os.set_blocking(fd, False)
        poller.register(fd, selectors.EVENT_READ, name)
    ready = None
    status = "completed"
    fatal = None
    peak_rss = peak_tasks = peak_processes = 0
    next_disk = start
    termination_at = None
    finish = None
    startup_observed_after_exit = False

    def observe_startup(drained=False):
        nonlocal ready, fatal, startup_observed_after_exit
        if ready is not None or not streams["info"].total:
            return
        try:
            info = json.loads(streams["info"].text())
        except json.JSONDecodeError:
            if drained or streams["info"].total >= 8192:
                fatal = fatal or "invalid_isolation_startup"
            return
        if not isinstance(info, dict) or type(info.get("child-pid")) is not int or info["child-pid"] <= 0:
            fatal = fatal or "invalid_isolation_startup"
            return
        # A short-lived child can publish its startup record after select() but
        # exit before poll(). Its final drain still proves startup. Only an
        # already exited child uses finish here; a live phase keeps its original
        # readiness timestamp and execution deadline.
        startup_observed_after_exit = finish is not None
        ready = finish if finish is not None else time.monotonic()
        write_json(control / "candidate_started.json", {"token": request["token"], "monotonic": ready, "phase": phase["name"]})

    try:
        while True:
            now = time.monotonic()
            for key, _ in poller.select(timeout=0.025):
                try:
                    chunk = os.read(key.fd, 65536)
                except BlockingIOError:
                    continue
                if chunk:
                    streams[key.data].add(chunk)
                else:
                    poller.unregister(key.fd)
            observe_startup()
            rss, tasks, processes = counts(step)
            peak_rss, peak_tasks, peak_processes = max(peak_rss, rss), max(peak_tasks, tasks), max(peak_processes, processes)
            if termination_at is None:
                if not parent_alive(request, control):
                    fatal = "evaluation_parent_exited"
                elif ready is None and now - start > cfg["startup_timeout_seconds"]:
                    fatal = "isolation_startup_timeout"
                elif ready is not None and now - ready > remaining:
                    status = "timeout"
                elif cfg["max_tree_rss_mb"] is not None and rss > cfg["max_tree_rss_mb"] * 1048576:
                    status = "memory_limit_exceeded"
                elif cfg["max_tasks"] is not None and tasks > cfg["max_tasks"]:
                    status = "task_limit_exceeded"
                if now >= next_disk:
                    try:
                        size, entries = work_usage(phase["working_directory"], cfg["workdir_limit_mb"] * 1048576, cfg["workdir_max_entries"])
                        if size > cfg["workdir_limit_mb"] * 1048576 or entries > cfg["workdir_max_entries"]:
                            status = "workdir_limit_exceeded"
                    except OSError as exc:
                        # Candidate-created unreadable/deep directories are a
                        # failure of that candidate, not a poisoned evaluator.
                        if exc.errno not in (errno.EACCES, errno.EPERM, errno.EMFILE, errno.ENAMETOOLONG):
                            raise
                        status = "workdir_inspection_failed"
                    next_disk = now + 0.5
            if termination_at is None and (fatal or status != "completed"):
                termination_at = now
                try:
                    os.killpg(child.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
            exited = child.poll() is not None
            if exited and finish is None:
                finish = time.monotonic()
            if exited:
                survivors = descendants_in_step(step)
                for pid in survivors:
                    try:
                        os.kill(pid, signal.SIGKILL)
                    except ProcessLookupError:
                        pass
                if not survivors:
                    # No candidate stream writer remains. Drain buffered output.
                    for key in list(poller.get_map().values()):
                        while True:
                            try:
                                chunk = os.read(key.fd, 65536)
                            except BlockingIOError:
                                break
                            if not chunk:
                                break
                            streams[key.data].add(chunk)
                    observe_startup(drained=True)
                    break
            if (termination_at or finish) is not None and now - (termination_at or finish) > cfg["cleanup_timeout_seconds"]:
                fatal = "closure_unverified"
                break
    finally:
        poller.close()
        os.close(info_read)
        child.stdout.close()
        child.stderr.close()
        if child.poll() is None:
            child.kill()
    if ready is None:
        fatal = fatal or "isolation_start_failed"
    runtime = max(0, (finish or time.monotonic()) - ready) if ready else 0
    detail = {"name": phase["name"], "startup_seconds": (ready or time.monotonic()) - start,
              "execution_seconds": runtime, "cleanup_seconds": max(0, time.monotonic() - (finish or time.monotonic())),
              "peak_tree_rss_bytes": peak_rss, "peak_tasks": peak_tasks, "peak_processes": peak_processes,
              "stdout_bytes": streams["stdout"].total, "stderr_bytes": streams["stderr"].total,
              "isolation_startup_info_bytes": streams["info"].total,
              "isolation_startup_info": streams["info"].text()[:2048],
              "isolation_startup_observed_after_exit": startup_observed_after_exit,
              "resource_status": status, "exit_code": child.returncode}
    progress = preparation_progress(phase)
    if progress is not None:
        detail["preparation_progress"] = progress
    return {"success": child.returncode == 0 and status == "completed" and fatal is None,
            "exit_code": child.returncode if child.returncode is not None else -9, "runtime_seconds": runtime,
            "timeout_occurred": status == "timeout", "fatal": fatal,
            "stdout": streams["stdout"].text(), "stderr": streams["stderr"].text(), "detail": detail}


def main():
    control = Path(sys.argv[1]).resolve()
    request = json.loads((control / "request.json").read_text())
    result = {"token": request["token"], "success": False, "fatal": "step_initialization_failed", "stderr": "", "resource_telemetry": {}}
    try:
        step, user, telemetry, step_id = containment(request)
        request["verified_memory_max_bytes"] = telemetry["memory_max_bytes"]
        write_json(control / "started.json", {"token": request["token"], "step_path": str(step), "step_id": step_id,
                                              "parent_elapsed": time.monotonic() - request["submitted_monotonic"]})
        total_runtime = 0
        candidate_stdout = None
        for phase in request["phases"]:
            # Only the user subtree contains candidate processes. step/slurm
            # can contain the root-owned slurmstepd; never count or signal it.
            current = run_phase(request, phase, phase.get("timeout_seconds", max(0, request["timeout_seconds"] - total_runtime)), control, user)
            measurement = memory_peak(user)
            telemetry.update(measurement)
            telemetry["memory_peak_scope"] = "step/user cumulative since cgroup creation"
            current["detail"]["cgroup_memory_peak_bytes_after_phase"] = measurement["memory_peak_bytes"]
            telemetry["phases"].append(current.pop("detail"))
            total_runtime += current["runtime_seconds"]
            if phase["name"] == "candidate":
                candidate_stdout = current["stdout"]
            result.update(current)
            if not current["success"]:
                telemetry["failed_phase"] = phase["name"]
                break
        telemetry["resource_status"] = telemetry["phases"][-1]["resource_status"]
        result["resource_telemetry"] = telemetry
        result["runtime_seconds"] = total_runtime
        if candidate_stdout is not None:
            result["stdout"] = candidate_stdout
        result["finished_monotonic"] = time.monotonic()
    except BaseException as exc:
        result["fatal"] = "isolation_infrastructure_error"
        result["stderr"] = "{}: {}".format(type(exc).__name__, exc)
        result["infrastructure_traceback"] = traceback.format_exc(limit=20)
    write_json(control / "result.json", result)
    return 0


if __name__ == "__main__":
    sys.exit(main())
