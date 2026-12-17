from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[1]
OPENEVOLVE_ROOT = REPO_ROOT / "openevolve_adapted"
AHC_TASK_DIR = OPENEVOLVE_ROOT / "examples" / "ahc"
WORKER = AHC_TASK_DIR / "evaluators" / "_evaluator_worker.py"
PROBE_PROGRAMS = {
    "ahc039": AHC_TASK_DIR / "initial_programs" / "initial_program_ahc039.cpp",
    "ahc058": AHC_TASK_DIR / "initial_programs" / "initial_program_ahc058.cpp",
}
DEFAULT_WORKER_TIMEOUT_SECONDS = 540
EXPECTED_PUBLIC_CASES = 150

for path in (REPO_ROOT, OPENEVOLVE_ROOT, AHC_TASK_DIR):
    path_str = str(path)
    if path_str not in sys.path:
        sys.path.insert(0, path_str)

from openevolve_adapted.examples.ahc.compiler_shim import CompilerSelectionError, ensure_gpp12_shim


def _pythonpath() -> str:
    parts = [str(REPO_ROOT), str(OPENEVOLVE_ROOT), str(AHC_TASK_DIR)]
    if os.environ.get("PYTHONPATH"):
        parts.append(os.environ["PYTHONPATH"])
    return os.pathsep.join(parts)


def _print_import_probe_output(stdout: str | bytes | None, stderr: str | bytes | None) -> None:
    # TimeoutExpired may carry bytes even when subprocess.run(text=True).
    # Keep the tail so the last stage and timeout traceback survive noisy imports.
    for label, output in (("stdout", stdout), ("stderr", stderr)):
        if not output:
            continue
        if isinstance(output, bytes):
            output = output.decode("utf-8", errors="replace")
        print(f"[preflight] isolated import {label}:\n{output[-12000:]}", file=sys.stderr, flush=True)


def _preflight_only(
    *,
    ahc_python: Path,
    cache_dir: Path,
    problem_id: str,
    timeout: int,
) -> int:
    started = time.monotonic()

    def stage(name: str) -> None:
        print(
            f"[preflight] {problem_id}: stage={name} elapsed={time.monotonic() - started:.2f}s",
            flush=True,
        )

    stage("cache_check_begin")
    tester = cache_dir / "tester_binaries" / f"{problem_id}_tester"
    public_inputs_dir = cache_dir / "public_inputs_150"
    public_inputs = sorted(public_inputs_dir.glob(f"{problem_id}_*.json"))
    if not tester.is_file() or not os.access(tester, os.X_OK):
        print(
            f"ERROR: executable cached tester is missing for {problem_id}: {tester}",
            file=sys.stderr,
        )
        return 1
    if not public_inputs:
        print(
            "ERROR: cached public inputs are missing for "
            f"{problem_id}: {public_inputs_dir / (problem_id + '_*.json')}",
            file=sys.stderr,
        )
        return 1
    full_cache_file = None
    for candidate in public_inputs:
        try:
            payload = json.loads(candidate.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        inputs = payload.get("inputs") if isinstance(payload, dict) else None
        if (
            isinstance(payload, dict)
            and payload.get("problem_id") == problem_id
            and payload.get("lite_version") is False
            and isinstance(inputs, list)
            and len(inputs) == EXPECTED_PUBLIC_CASES
        ):
            full_cache_file = candidate
            break
    if full_cache_file is None:
        print(
            "ERROR: no exact full public-input cache with 150 cases for "
            f"{problem_id} under {public_inputs_dir}",
            file=sys.stderr,
        )
        return 1
    input_files_dir = public_inputs_dir / f"{problem_id}_inputs"
    missing_case = next(
        (
            index
            for index in range(EXPECTED_PUBLIC_CASES)
            if not (
                input_files_dir / f"{problem_id}_{index:06d}_input.txt"
            ).is_file()
            or (
                input_files_dir / f"{problem_id}_{index:06d}_input.txt"
            ).stat().st_size
            <= 0
        ),
        None,
    )
    if missing_case is not None:
        print(
            "ERROR: cached public input file is missing or empty for "
            f"{problem_id} case {missing_case}: "
            f"{input_files_dir / f'{problem_id}_{missing_case:06d}_input.txt'}",
            file=sys.stderr,
        )
        return 1

    if problem_id == "ahc058":
        from openevolve_adapted.examples.ahc.problem_assets import problem_directory, read_prompt

        try:
            read_prompt()
            problem_directory()
        except (OSError, ValueError) as exc:
            print(f"ERROR: invalid AHC058 assets: {exc}", file=sys.stderr)
            return 1
    stage("cache_check_passed")
    env = os.environ.copy()
    env["PYTHONPATH"] = _pythonpath()
    env["AHC_CACHE_DIR"] = str(cache_dir)
    env["ALE_BENCH_CACHE"] = str(cache_dir)
    stage("compiler_probe_begin")
    try:
        shim_dir = ensure_gpp12_shim()
    except CompilerSelectionError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1
    env["AHC_GXX12_COMPILER"] = os.environ["AHC_GXX12_COMPILER"]
    env["AHC_GXX12_SHIM_DIR"] = os.environ["AHC_GXX12_SHIM_DIR"]
    env["PATH"] = os.pathsep.join([str(shim_dir), env.get("PATH", "")])
    stage("compiler_probe_passed")

    import_timeout = min(timeout, 60)
    import_probe = f"""
import faulthandler
import time

started = time.monotonic()
def stage(name):
    print(f"[preflight] {problem_id}: stage={{name}} elapsed={{time.monotonic() - started:.2f}}s", flush=True)

faulthandler.enable()
faulthandler.dump_traceback_later({min(15.0, import_timeout / 2)!r}, repeat=True)
try:
    stage("import_eval_task_begin")
    from openevolve_adapted.examples.ahc.lib.eval_task import load_cached_public_inputs, run_ale_bench_task
    stage("import_case_runner_begin")
    from openevolve_adapted.examples.ahc.lib.tool_wrappers.case_runner import get_cached_input_file_path
    stage("cache_load_begin")
    inputs = load_cached_public_inputs({problem_id!r}, lite_version=False)
    assert len(inputs) == {EXPECTED_PUBLIC_CASES}
    stage("case_files_begin")
    assert all(get_cached_input_file_path({problem_id!r}, i) is not None for i in range({EXPECTED_PUBLIC_CASES}))
    assert callable(run_ale_bench_task)
    stage("isolated_import_passed")
finally:
    faulthandler.cancel_dump_traceback_later()
"""
    stage("isolated_import_begin")
    try:
        completed = subprocess.run(
            [str(ahc_python), "-u", "-c", import_probe],
            capture_output=True,
            env=env,
            text=True,
            timeout=import_timeout,
            check=False,
        )
    except subprocess.TimeoutExpired as exc:
        _print_import_probe_output(exc.stdout, exc.stderr)
        stage("isolated_import_timeout")
        print(f"ERROR: isolated AHC import probe timed out after {import_timeout}s", file=sys.stderr)
        return 1
    except OSError as exc:
        print(f"ERROR: isolated AHC import probe failed: {exc}", file=sys.stderr)
        return 1
    _print_import_probe_output(completed.stdout, completed.stderr)
    if completed.returncode != 0:
        print(
            f"ERROR: isolated AHC import probe failed: exit_code={completed.returncode}",
            file=sys.stderr,
        )
        return 1
    stage("preflight_passed")
    print(
        f"[preflight] {problem_id}: isolated imports, exact cache, and C++/GMP "
        "compiler probe passed"
    )
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="Probe the isolated AHC evaluator Python.")
    parser.add_argument("--problem-id", default="ahc039", choices=("ahc039", "ahc058"))
    parser.add_argument("--ahc-python", default=os.environ.get("AHC_PYTHON"))
    parser.add_argument("--cache-dir", default=os.environ.get("AHC_CACHE_DIR") or os.environ.get("ALE_BENCH_CACHE"))
    parser.add_argument(
        "--timeout",
        type=int,
        default=int(
            os.environ.get("AHC_WORKER_TIMEOUT", str(DEFAULT_WORKER_TIMEOUT_SECONDS))
        ),
    )
    parser.add_argument("--preflight-only", action="store_true")
    args = parser.parse_args()

    if not args.ahc_python:
        print(
            "ERROR: AHC_PYTHON is not set. Build the isolated AHC evaluator env "
            "with scripts/setup_ahc_env.sh.",
            file=sys.stderr,
        )
        return 1
    ahc_python = Path(args.ahc_python)
    if not ahc_python.is_file() or not os.access(ahc_python, os.X_OK):
        print(f"ERROR: AHC_PYTHON is not executable: {ahc_python}", file=sys.stderr)
        return 1

    cache_dir = Path(args.cache_dir or (AHC_TASK_DIR / "lib" / "cache"))
    if args.timeout <= 0:
        print("ERROR: AHC timeout must be positive", file=sys.stderr)
        return 1
    if args.preflight_only:
        return _preflight_only(
            ahc_python=ahc_python,
            cache_dir=cache_dir,
            problem_id=args.problem_id,
            timeout=args.timeout,
        )
    env = os.environ.copy()
    env["PYTHONPATH"] = _pythonpath()
    env["AHC_CACHE_DIR"] = str(cache_dir)
    env["ALE_BENCH_CACHE"] = str(cache_dir)
    try:
        shim_dir = ensure_gpp12_shim()
    except CompilerSelectionError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1
    env["AHC_GXX12_COMPILER"] = os.environ["AHC_GXX12_COMPILER"]
    env["AHC_GXX12_SHIM_DIR"] = os.environ["AHC_GXX12_SHIM_DIR"]
    env["PATH"] = os.pathsep.join([str(shim_dir), env.get("PATH", "")])
    print(f"[probe] g++-12 shim: {shim_dir / 'g++-12'} -> {os.environ['AHC_GXX12_COMPILER']}")

    code_path = PROBE_PROGRAMS[args.problem_id]
    code = code_path.read_text(encoding="utf-8")
    print(f"[probe] program: {code_path}")
    with tempfile.TemporaryDirectory(prefix="ahc_probe_") as tmp:
        tmp_dir = Path(tmp)
        program_path = tmp_dir / "program.cpp"
        output_json = tmp_dir / "result.json"
        program_path.write_text(code, encoding="utf-8")
        cmd = [
            str(ahc_python),
            str(WORKER),
            "--program-path",
            str(program_path),
            "--problem-id",
            args.problem_id,
            "--temp-dir",
            str(tmp_dir),
            "--num-cpus-per-task",
            "2",
            "--output-json",
            str(output_json),
        ]
        completed = subprocess.run(
            cmd,
            capture_output=True,
            env=env,
            text=True,
            timeout=args.timeout,
            check=False,
        )
        if completed.stdout:
            print(completed.stdout, end="")
        if completed.stderr:
            print(completed.stderr, end="", file=sys.stderr)
        if not output_json.exists():
            print(f"ERROR: worker did not write {output_json}; exit_code={completed.returncode}", file=sys.stderr)
            return 1
        payload = json.loads(output_json.read_text(encoding="utf-8"))
        print(json.dumps(payload, indent=2, sort_keys=True))
        return 0 if completed.returncode == 0 and payload.get("ok") else 1


if __name__ == "__main__":
    raise SystemExit(main())
