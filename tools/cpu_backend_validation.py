#!/usr/bin/env python3
"""Bounded real CPU-backend probes and immutable historical-candidate replay.

Run probes only in a dedicated Slurm CPU test allocation. This tool does not
submit jobs, alter task budgets, replace algorithms, or infer production
compatibility from probe success. Replay invokes the existing task evaluator
with the original archived wrapper, changing only execution_backend.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import copy
import ctypes
import hashlib
import importlib
import json
import os
from pathlib import Path
import shutil
import signal
import socket
import subprocess
import sys
import time
import traceback
import uuid

import yaml

REPO = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(REPO), str(REPO / "openevolve_adapted")]

TASK_MODULES = {
    "ac1": "ac_inequalities",
    "ac2": "ac_inequalities",
    "erdos": "erdos_min_overlap",
    "n26": "circle_packing",
    "n32": "circle_packing",
    "pancreas": "denoising",
}
PROBE_CASES = (
    "normal", "dependencies", "exception", "timeout", "detached_timeout",
    "descendants_outlive_root", "memory", "processes", "threads", "output",
    "filesystem",
)


def dump(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, sort_keys=True, default=str) + "\n")


def digest(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def load_backend(path: str) -> dict:
    data = yaml.safe_load(Path(path).read_text())
    if not isinstance(data, dict):
        raise ValueError("CPU validation requires a task YAML or backend mapping")
    backend = data.get("execution_backend", data)
    if not isinstance(backend, dict) or backend.get("type") != "slurm_bwrap":
        raise ValueError(
            "Only slurm_bwrap is supported; run retired-backend comparisons "
            "from their frozen historical checkout, or compare existing results"
        )
    return backend


def require_test_allocation() -> None:
    if not os.environ.get("SLURM_JOB_ID"):
        raise RuntimeError("Run inside an explicitly allocated Slurm CPU test job")


def environment_evidence() -> dict:
    return {
        "hostname": socket.gethostname(), "python": sys.executable,
        "python_version": sys.version, "job_id": os.environ.get("SLURM_JOB_ID"),
        "driver_step_id": os.environ.get("SLURM_STEP_ID"),
        "driver_affinity": sorted(os.sched_getaffinity(0)),
        "eval_cpus_per_task": os.environ.get("EVAL_CPUS_PER_TASK"),
        "thread_environment": {
            k: os.environ.get(k) for k in (
                "OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
                "NUMEXPR_NUM_THREADS", "POLARS_MAX_THREADS",
            )
        },
    }


def probe_source(args: argparse.Namespace, identity: str) -> str:
    """All fanout, output, and memory attempts have finite explicit bounds."""
    preamble = f"""import os, sys, json, time, pathlib
started = time.time()
identity = {identity!r}
info = {{'identity': identity, 'pid': os.getpid(), 'started': started,
        'affinity': sorted(os.sched_getaffinity(0)),
        'namespaces': {{n: os.readlink('/proc/self/ns/' + n) for n in
                        ('mnt', 'pid', 'net', 'ipc', 'uts', 'user')}},
        'python': sys.executable}}
"""
    tail = f"""time.sleep({args.hold_seconds!r})
info['ended'] = time.time()
print('CPU_BACKEND_PROBE=' + json.dumps(info, sort_keys=True), flush=True)
"""
    if args.case == "normal":
        body = "info['value'] = sum(i*i for i in range(1000))\n"
    elif args.case == "dependencies":
        body = f"""import importlib
info['modules'] = {{}}
for name in {args.imports!r}:
    module = importlib.import_module(name)
    info['modules'][name] = {{'version': getattr(module, '__version__', None),
                            'file': getattr(module, '__file__', None)}}
import numpy as np
import scipy.optimize
solution = scipy.optimize.linprog([1., 2.], A_ub=[[-1., -1.]], b_ub=[-1.],
                                 bounds=[(0., None), (0., None)], method='highs')
assert solution.success and abs(solution.fun - 1.) < 1e-8
info['scipy_linprog'] = float(solution.fun)
if 'cvxpy' in info['modules']:
    import cvxpy as cp
    x = cp.Variable(2)
    problem = cp.Problem(cp.Minimize(cp.sum_squares(x)), [cp.sum(x) == 1])
    problem.solve()
    assert problem.status in ('optimal', 'optimal_inaccurate')
    assert abs(float(problem.value) - .5) < 1e-5
    info['cvxpy_objective'] = float(problem.value)
"""
    elif args.case == "exception":
        body = "pathlib.Path('partial.json').write_text('{\"claimed_score\":999}')\nraise RuntimeError('intentional candidate exception')\n"
    elif args.case == "timeout":
        body = "pathlib.Path('partial.json').write_text('{\"claimed_score\":999}')\ntime.sleep(60)\n"
    elif args.case in ("detached_timeout", "descendants_outlive_root"):
        child = (
            "import os,time,pathlib\n"
            "p=pathlib.Path('descendant-heartbeat')\n"
            "for i in range(600):\n p.write_text(str(i));time.sleep(.1)\n"
        )
        body = (
            "import subprocess\n"
            f"child = subprocess.Popen([sys.executable, '-c', {child!r}], "
            "start_new_session=True, stdin=subprocess.DEVNULL, "
            "stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)\n"
            "info['descendant_pid'] = child.pid\ntime.sleep(.2)\n"
        )
        if args.case == "detached_timeout":
            body += "time.sleep(60)\n"
    elif args.case == "memory":
        body = f"""blocks = []
for _ in range({args.memory_mib}):
    blocks.append(bytearray(1024 * 1024))
    for offset in range(0, len(blocks[-1]), 4096): blocks[-1][offset] = 1
info['allocated_mib'] = len(blocks)
time.sleep(.5)
"""
    elif args.case == "processes":
        body = f"""import subprocess
children = []
try:
    for _ in range({args.fanout}):
        children.append(subprocess.Popen([sys.executable, '-c', 'import time;time.sleep(.5)']))
    info['created_processes'] = len(children)
finally:
    for child in children: child.wait(timeout=5)
"""
    elif args.case == "threads":
        body = f"""import threading
threads = []
try:
    for _ in range({args.fanout}):
        thread = threading.Thread(target=lambda: time.sleep(.5))
        thread.start()
        threads.append(thread)
    info['created_threads'] = len(threads)
finally:
    for thread in threads: thread.join(timeout=5)
"""
    elif args.case == "output":
        body = f"""for _ in range({args.output_mib}):
    os.write(1, b'x' * (1024 * 1024))
    os.write(2, b'y' * (1024 * 1024))
print()
"""
    elif args.case == "filesystem":
        body = f"""import socket
info['forbidden_paths_visible'] = {{p: os.path.exists(p) for p in {args.forbidden_paths!r}}}
assert not any(info['forbidden_paths_visible'].values()), info
info['network_interfaces'] = sorted(os.listdir('/sys/class/net')) if os.path.isdir('/sys/class/net') else None
pathlib.Path('private-workspace.txt').write_text(identity)
info['workspace_write'] = pathlib.Path('private-workspace.txt').read_text() == identity
try:
    s = socket.socket(); s.settimeout(.2); s.connect(('1.1.1.1', 443))
except OSError as exc:
    info['outbound_connection'] = type(exc).__name__
else:
    raise AssertionError('Outbound network unexpectedly available')
finally:
    s.close()
"""
    else:
        raise ValueError(args.case)
    return preamble + body + tail


def probe(args: argparse.Namespace) -> int:
    require_test_allocation()
    from openevolve.modular_utils.execution_backend import create_execution_backend

    cfg = load_backend(args.backend_config)
    if cfg.get("type") != "slurm_bwrap":
        raise ValueError("Containment probes require the slurm_bwrap backend")
    output = Path(args.output).resolve()
    output.mkdir(parents=True, exist_ok=True)
    dump(output / "request.json", {"arguments": vars(args), "backend": cfg,
                                   "environment": environment_evidence()})

    def one(index: int) -> dict:
        identity = f"{args.case}-{index}-{uuid.uuid4().hex[:8]}"
        work = output / identity
        work.mkdir()
        program = work / "program.py"
        program.write_text(probe_source(args, identity))
        started = time.time()
        try:
            result = create_execution_backend(cfg).run_program(str(program), str(work), args.timeout)
            row = {"id": identity, "result": result.to_dict()}
            marker = work / "descendant-heartbeat"
            if marker.exists():
                before = marker.read_text()
                time.sleep(.5)
                row["heartbeat_stopped_after_return"] = marker.read_text() == before
            observations = []
            for line in result.stdout.splitlines():
                if line.startswith("CPU_BACKEND_PROBE="):
                    observations.append(json.loads(line.split("=", 1)[1]))
            row["observations"] = observations
            failures = []
            if args.case in ("normal", "dependencies", "filesystem", "output") and not result.success:
                failures.append("expected_success")
            if args.case in ("exception", "timeout", "detached_timeout") and result.success:
                failures.append("failed_candidate_was_accepted")
            if args.case in ("timeout", "detached_timeout") and not result.timeout_occurred:
                failures.append("expected_timeout")
            if result.resource_telemetry.get("closure_verified") != 1:
                failures.append("closure_not_verified")
            if row.get("heartbeat_stopped_after_return") is False:
                failures.append("descendant_alive_after_return")
            row["expectation_failures"] = failures
        except BaseException as exc:
            row = {"id": identity, "infrastructure_exception": type(exc).__name__,
                   "error": str(exc), "traceback": traceback.format_exc()}
        row.update({"submitted_at": started, "returned_at": time.time(),
                    "wrapper_sha256": digest(program)})
        dump(work / "execution.json", row)
        print(json.dumps({k: row[k] for k in ("id", "returned_at")}) , flush=True)
        return row

    started = time.time()
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.concurrency) as pool:
        rows = list(pool.map(one, range(args.count)))
    intervals = [(o["started"], o["ended"]) for row in rows for o in row.get("observations", [])]
    events = sorted([(s, 1) for s, _ in intervals] + [(e, -1) for _, e in intervals])
    peak = active = 0
    for _, delta in events:
        active += delta
        peak = max(peak, active)
    summary = {"schema": "cpu-backend-validation-v1", "case": args.case,
               "wall_seconds": time.time() - started, "requested_concurrency": args.concurrency,
               "observed_candidate_overlap": peak, "completed_rows": len(rows),
               "infrastructure_failures": sum("infrastructure_exception" in r for r in rows),
               "unexpected_results": sum(bool(r.get("expectation_failures")) for r in rows),
               "candidate_successes": sum(r.get("result", {}).get("success", False) for r in rows),
               "rows": rows}
    dump(output / "summary.json", summary)
    print(json.dumps({k: v for k, v in summary.items() if k != "rows"}), flush=True)
    return 1 if summary["infrastructure_failures"] or summary["unexpected_results"] else 0


def checked_path(spec: dict, manifest_dir: Path) -> Path:
    path = Path(os.path.expandvars(spec["path"]))
    if not path.is_absolute():
        path = manifest_dir / path
    if path.is_symlink() or not path.is_file():
        raise ValueError(f"Expected frozen regular file: {path}")
    actual = digest(path)
    if actual != spec["sha256"]:
        raise ValueError(f"Frozen file changed: {path}: {actual}")
    return path


def replay(args: argparse.Namespace) -> int:
    require_test_allocation()
    import yaml

    manifest_path = Path(args.manifest).resolve()
    manifest = json.loads(manifest_path.read_text())
    sample = next(s for s in manifest["samples"] if s["id"] == args.sample)
    task = sample["task"]
    output = Path(args.output).resolve()
    output.mkdir(parents=True, exist_ok=False)
    runtime = output / "runtime"
    runtime.mkdir()
    source = checked_path(sample["wrapped_program"], manifest_path.parent)
    original_yaml = checked_path(sample["task_config"], manifest_path.parent)
    config = yaml.safe_load(original_yaml.read_text())
    original_variables = json.dumps(config.get("variables", {}), sort_keys=True)
    config["execution_backend"] = load_backend(args.backend_config)
    variables = config.get("variables", {})
    timeout = variables.get("EXECUTION_TIMEOUT", variables.get("MAX_RUNTIME", 300))
    if timeout != sample["execution_timeout_seconds"]:
        raise ValueError("Manifest deadline differs from original task YAML")
    if variables.get("MAX_RUNTIME") != sample["search_budget_seconds"]:
        raise ValueError("Manifest search budget differs from original task YAML")
    if original_variables != json.dumps(config.get("variables", {}), sort_keys=True):
        raise AssertionError("Replay changed scientific task variables")
    for item in sample.get("input_files", []):
        src = checked_path(item, manifest_path.parent)
        relative = Path(item["relative_path"])
        if relative.is_absolute() or ".." in relative.parts:
            raise ValueError("Input must stay inside the candidate workspace")
        target = runtime / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(src, target)
    shutil.copyfile(source, runtime / "program.py")
    candidate_source = checked_path(sample["candidate_source"], manifest_path.parent)
    runtime_yaml = output / "task.yaml"
    runtime_yaml.write_text(yaml.safe_dump(config, sort_keys=False))
    os.environ["OPENEVOLVE_CONFIG_PATH"] = str(runtime_yaml)
    for key, value in sample.get("environment", {}).items():
        os.environ[str(key)] = os.path.expandvars(str(value))
    wrapper_adaptation = None
    if task == "pancreas" and config["execution_backend"].get("type") == "slurm_bwrap":
        from openevolve_adapted.examples.denoising.isolated_evaluation import build_candidate_wrapper

        (runtime / "program.py").write_text(build_candidate_wrapper(candidate_source.read_text()))
        wrapper_adaptation = "unchanged_raw_candidate_with_new_trusted_pancreas_preparation_and_scoring"
    executed_wrapper_sha256 = digest(runtime / "program.py")
    dump(output / "request.json", {"sample": sample, "label": args.label,
                                   "backend": config["execution_backend"],
                                   "environment": environment_evidence()})
    executions = []
    diagnostic_returns = []
    started = time.time()
    try:
        from openevolve.modular_utils import evaluation_controller as controller_api
        from openevolve.modular_utils.file_io_controller import extract_solution_data_universal

        original_backend_factory = controller_api.create_execution_backend

        def record_completed_output(result, directory):
            # Preserve returned MSE/Poisson even if the task verifier rejects
            # them. This diagnostic never awards reward or rescues failed runs.
            if result.success and not result.timeout_occurred and result.exit_code == 0:
                try:
                    full = extract_solution_data_universal(
                        directory, problem_type=variables.get('PROBLEM_TYPE'),
                        max_bytes=(config['execution_backend'].get('slurm_bwrap') or {}).get('max_result_bytes', 16777216),
                    )
                    data = (full.get('current_solution') or {}).get('data') if full else None
                    if data is not None:
                        diagnostic_returns.append({'data': data, 'accepted_for_reward': False,
                                                   'note': 'Diagnostic pre-validation result only; metrics determine actual acceptance.'})
                except Exception as exc:
                    diagnostic_returns.append({'diagnostic_read_error': str(exc)})

        def recording_backend_factory(*call_args, **call_kwargs):
            backend = original_backend_factory(*call_args, **call_kwargs)

            class Recorder:
                def __getattr__(self, name):
                    return getattr(backend, name)

                def run_program(self, *run_args, **run_kwargs):
                    result = backend.run_program(*run_args, **run_kwargs)
                    executions.append(result.to_dict())
                    directory = run_kwargs.get('working_directory') or run_args[1]
                    record_completed_output(result, directory)
                    return result

                def run_pipeline(self, *run_args, **run_kwargs):
                    result = backend.run_pipeline(*run_args, **run_kwargs)
                    executions.append(result.to_dict())
                    phases = run_kwargs.get('phases') or run_args[0]
                    record_completed_output(result, phases[-1]['working_directory'])
                    return result

            return Recorder()

        controller_api.create_execution_backend = recording_backend_factory
        module = importlib.import_module(
            f"openevolve_adapted.examples.{TASK_MODULES[task]}.evaluators.evaluator_modular"
        )
        result = module.evaluate(str(runtime / "program.py"), str(runtime))
        row = {"metrics": result.metrics, "artifacts": result.artifacts}
    except BaseException as exc:
        row = {"infrastructure_exception": type(exc).__name__, "error": str(exc),
               "traceback": traceback.format_exc()}
    row.update({"schema": "cpu-backend-replay-v1", "sample_id": args.sample,
                "task": task, "label": args.label, "wall_seconds": time.time() - started,
                "wrapped_program_sha256": digest(source), "executions": executions,
                "candidate_source_sha256": digest(candidate_source),
                "executed_wrapper_sha256": executed_wrapper_sha256,
                "wrapper_adaptation": wrapper_adaptation,
                "diagnostic_returns": diagnostic_returns,
                "external_inputs": sample.get('external_inputs', []),
                "search_budget_seconds": sample["search_budget_seconds"],
                "execution_timeout_seconds": timeout})
    dump(output / "replay.json", row)
    print(json.dumps({k: v for k, v in row.items() if k not in ("artifacts", "executions")}), flush=True)
    return 1 if "infrastructure_exception" in row else 0


def compare(args: argparse.Namespace) -> int:
    import math

    old = json.loads(Path(args.old).read_text())
    new = json.loads(Path(args.new).read_text())
    for key in ("sample_id", "task", "wrapped_program_sha256", "candidate_source_sha256", "search_budget_seconds", "execution_timeout_seconds"):
        if old.get(key) != new.get(key):
            raise ValueError(f"Comparison inputs differ in {key}")
    metric_keys = ("correctness", "raw_score", "reward", "program_timeout", "program_exit_code")
    om, nm = old.get("metrics", {}), new.get("metrics", {})
    old_score, new_score = om.get("raw_score"), nm.get("raw_score")
    score_difference = None
    score_close = None
    if isinstance(old_score, (float, int)) and isinstance(new_score, (float, int)):
        if math.isfinite(old_score) and math.isfinite(new_score):
            score_difference = new_score - old_score
            score_close = math.isclose(new_score, old_score, rel_tol=args.rtol, abs_tol=args.atol)
    old_solution = (old.get("artifacts", {}).get("current_solution") or {}).get("data")
    new_solution = (new.get("artifacts", {}).get("current_solution") or {}).get("data")
    report = {
        "sample_id": old["sample_id"], "task": old["task"],
        "old": {k: om.get(k) for k in metric_keys}, "new": {k: nm.get(k) for k in metric_keys},
        "error_types": {"old": old.get("artifacts", {}).get("error_type"),
                        "new": new.get("artifacts", {}).get("error_type")},
        "old_infrastructure_exception": old.get("infrastructure_exception"),
        "new_infrastructure_exception": new.get("infrastructure_exception"),
        "raw_score_difference": score_difference, "raw_score_close": score_close,
        "tolerances": {"rtol": args.rtol, "atol": args.atol},
        "returned_construction_exact": old_solution == new_solution if old_solution is not None else None,
        "execution_wrappers_identical": old.get("executed_wrapper_sha256") == new.get("executed_wrapper_sha256"),
        "wrapper_adaptations": {"old": old.get("wrapper_adaptation"), "new": new.get("wrapper_adaptation")},
        "diagnostic_returns": {"old": old.get('diagnostic_returns', []), "new": new.get('diagnostic_returns', [])},
        "wall_seconds": {"old": old["wall_seconds"], "new": new["wall_seconds"]},
        "interpretation": "A fixed-sample comparison; neither exact training-trajectory equivalence nor a population success-rate estimate.",
    }
    dump(Path(args.output), report)
    print(json.dumps(report), flush=True)
    return 0


def lifecycle(args: argparse.Namespace) -> int:
    """Kill only a test evaluator parent, then exercise isolated sibling failure."""
    require_test_allocation()
    cfg = load_backend(args.backend_config)
    if cfg.get("type") != "slurm_bwrap":
        raise ValueError("Lifecycle probes require slurm_bwrap")
    output = Path(args.output).resolve()
    output.mkdir(parents=True, exist_ok=False)
    dump(output / "request.json", {"backend": cfg, "environment": environment_evidence(),
                                   "case": args.case})
    if args.case == "parent_exit":
        # Adopt the known srun grandchild after killing its test parent so the
        # harness can prove it was reaped, not mistake a zombie for a survivor.
        libc = ctypes.CDLL(None, use_errno=True)
        if libc.prctl(36, 1, 0, 0, 0) != 0:  # PR_SET_CHILD_SUBREAPER
            raise OSError(ctypes.get_errno(), "Unable to become test subreaper")
        work = output / "candidate"
        work.mkdir()
        program = work / "program.py"
        program.write_text("import pathlib,time\np=pathlib.Path('heartbeat')\n"
                           "for i in range(1200):\n p.write_text(str(i));time.sleep(.1)\n")
        worker_code = (
            f"import sys;sys.path[:0]={[str(REPO), str(REPO / 'openevolve_adapted')]!r};"
            "from openevolve.modular_utils.execution_backend import create_execution_backend;"
            "import json;from pathlib import Path;"
            "cfg=json.loads(Path(sys.argv[1]).read_text());"
            "create_execution_backend(cfg.get('execution_backend',cfg)).run_program(sys.argv[2],sys.argv[3],120)"
        )
        parent_log = (output / "test-parent.log").open("wb")
        parent = subprocess.Popen([sys.executable, "-c", worker_code,
                                   str(Path(args.backend_config).resolve()), str(program), str(work)],
                                  stdout=parent_log, stderr=subprocess.STDOUT)
        control = None
        launcher_pid = None
        ready = None
        started = time.monotonic()
        report = {"test_parent_pid": parent.pid, "passed": False}
        try:
            deadline = started + args.watchdog_seconds
            while time.monotonic() < deadline:
                if parent.poll() is not None:
                    raise RuntimeError("Test parent exited before candidate startup")
                if control is None:
                    for path in Path('/tmp').glob('tt-slurm-control-*'):
                        try:
                            request = json.loads((path / 'request.json').read_text())
                        except (FileNotFoundError, json.JSONDecodeError, PermissionError):
                            continue
                        if request.get('parent_pid') == parent.pid:
                            control = path
                            break
                if control is not None and (control / 'candidate_started.json').is_file() and (work / 'heartbeat').is_file():
                    ready = json.loads((control / 'started.json').read_text())
                    children = Path(f'/proc/{parent.pid}/task/{parent.pid}/children').read_text().split()
                    for child_pid in children:
                        if Path(f'/proc/{child_pid}/comm').read_text().strip() == 'srun':
                            launcher_pid = int(child_pid)
                            break
                    if launcher_pid is None:
                        raise RuntimeError('Cannot identify the test parent srun child')
                    break
                time.sleep(.1)
            if ready is None:
                raise RuntimeError('Candidate startup exceeded test watchdog')
            report.update({'control_directory': str(control), 'step_id': ready['step_id'],
                           'launcher_pid': launcher_pid, 'startup_wall_seconds': time.monotonic() - started})
            killed_at = time.monotonic()
            parent.kill()
            parent.wait(timeout=5)
            report['parent_exit_code'] = parent.returncode
            user_subtree = Path(ready['step_path']) / 'user'
            launcher_reaped = False
            user_empty = False
            deadline = time.monotonic() + args.watchdog_seconds
            while time.monotonic() < deadline:
                try:
                    child, status = os.waitpid(launcher_pid, os.WNOHANG)
                    if child == launcher_pid:
                        launcher_reaped = True
                        report['launcher_wait_status'] = status
                except ChildProcessError:
                    launcher_reaped = not Path(f'/proc/{launcher_pid}').exists()
                try:
                    user_empty = all(not p.read_text().strip() for p in user_subtree.rglob('cgroup.procs'))
                except FileNotFoundError:
                    user_empty = True
                if launcher_reaped and user_empty:
                    break
                time.sleep(.1)
            before = (work / 'heartbeat').read_text()
            time.sleep(.5)
            stopped = (work / 'heartbeat').read_text() == before
            report.update({'launcher_reaped': launcher_reaped, 'step_user_empty': user_empty,
                           'heartbeat_stopped': stopped,
                           'cleanup_after_parent_death_seconds': time.monotonic() - killed_at,
                           'passed': launcher_reaped and user_empty and stopped})
        except BaseException as exc:
            report.update({'error': str(exc), 'traceback': traceback.format_exc()})
        finally:
            if parent.poll() is None:
                parent.kill()
                parent.wait(timeout=5)
            # Bounded emergency cleanup targets only the positively identified
            # launcher belonging to this synthetic test, never the allocation.
            if launcher_pid and not report.get('launcher_reaped'):
                try:
                    if Path(f'/proc/{launcher_pid}/comm').read_text().strip() == 'srun':
                        os.kill(launcher_pid, signal.SIGINT)
                except (FileNotFoundError, ProcessLookupError):
                    pass
            parent_log.close()
        dump(output / 'summary.json', report)
        print(json.dumps(report), flush=True)
        return int(not report['passed'])

    def subprobe(name, case, *, settings=None, timeout=20, fanout=16, hold=0, count=1):
        config = copy.deepcopy(cfg)
        if settings:
            config['slurm_bwrap'].update(settings)
        config_path = output / (name + '-backend.json')
        dump(config_path, config)
        call_args = argparse.Namespace(
            backend_config=str(config_path), output=str(output / name), case=case,
            count=count, concurrency=count, timeout=timeout, hold_seconds=hold,
            memory_mib=512, fanout=fanout, output_mib=4, imports=['numpy', 'scipy', 'cvxpy'],
            forbidden_paths=[str(Path.home() / '.ssh')],
        )
        exit_code = probe(call_args)
        summary = json.loads((output / name / 'summary.json').read_text())
        return {'name': name, 'exit_code': exit_code, 'summary': summary}

    with concurrent.futures.ThreadPoolExecutor(max_workers=3) as pool:
        futures = [
            pool.submit(subprobe, 'healthy-sibling', 'normal', hold=3),
            pool.submit(subprobe, 'timed-out-sibling', 'timeout', timeout=2),
            pool.submit(subprobe, 'oom-sibling', 'memory', settings={'memory_mb': 128}),
        ]
        first = [f.result() for f in futures]
    tasks = subprobe('task-count-polling', 'threads', settings={'max_tasks': 32}, fanout=64)
    parallel = subprobe('legitimate-16-processes', 'processes', settings={'max_tasks': None}, fanout=16)
    reused = subprobe('reused-slots', 'normal', count=2)
    results = first + [tasks, parallel, reused]
    failures = [r['name'] for r in results if r['exit_code']]
    oom = first[2]['summary']['rows'][0].get('result', {})
    if oom.get('success') or oom.get('resource_telemetry', {}).get('resource_status') != 'memory_limit_exceeded':
        failures.append('expected_memory_rejection')
    task_result = tasks['summary']['rows'][0].get('result', {})
    if task_result.get('success') or task_result.get('resource_telemetry', {}).get('resource_status') != 'task_limit_exceeded':
        failures.append('expected_polling_task_rejection')
    if parallel['summary']['candidate_successes'] != 1:
        failures.append('legitimate_16_processes_failed')
    if reused['summary']['candidate_successes'] != 2:
        failures.append('slots_not_reusable')
    summary = {'passed': not failures, 'failures': failures, 'probes': results,
               'task_limit_interpretation': 'Sampled task count protection, not a hard pids.max boundary.'}
    dump(output / 'summary.json', summary)
    print(json.dumps({'passed': summary['passed'], 'failures': failures}), flush=True)
    return int(bool(failures))


def positive_int(value: str) -> int:
    parsed = int(value)
    if parsed <= 0:
        raise argparse.ArgumentTypeError("must be positive")
    return parsed


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    p = commands.add_parser("probe")
    p.add_argument("--backend-config", required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--case", choices=PROBE_CASES, required=True)
    p.add_argument("--count", type=positive_int, default=1)
    p.add_argument("--concurrency", type=positive_int, default=1)
    p.add_argument("--timeout", type=positive_int, default=20)
    p.add_argument("--hold-seconds", type=float, default=0)
    p.add_argument("--memory-mib", type=positive_int, default=256)
    p.add_argument("--fanout", type=positive_int, default=16)
    p.add_argument("--output-mib", type=positive_int, default=4)
    p.add_argument("--imports", nargs="+", default=["numpy", "scipy", "cvxpy"])
    p.add_argument("--forbidden-paths", nargs="+", default=[str(Path.home() / ".ssh"), str(REPO / "data")])
    p.set_defaults(run=probe)
    p = commands.add_parser("replay")
    p.add_argument("--manifest", required=True)
    p.add_argument("--sample", required=True)
    p.add_argument("--backend-config", required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--label", required=True)
    p.set_defaults(run=replay)
    p = commands.add_parser("compare")
    p.add_argument("--old", required=True)
    p.add_argument("--new", required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--rtol", type=float, default=1e-10)
    p.add_argument("--atol", type=float, default=1e-10)
    p.set_defaults(run=compare)
    p = commands.add_parser("lifecycle")
    p.add_argument("--backend-config", required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--case", choices=("parent_exit", "mixture"), required=True)
    p.add_argument("--watchdog-seconds", type=positive_int, default=90)
    p.set_defaults(run=lifecycle)
    args = parser.parse_args()
    # Store only serializable CLI arguments in provenance.
    action = args.run
    del args.run
    return action(args)


if __name__ == "__main__":
    raise SystemExit(main())
