from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from typing import Any, Optional

import yaml

from openevolve_adapted.examples.ahc.evaluators import evaluator_modular


def _repo_root() -> Path:
    return Path(__file__).resolve().parents[3]


def _read_yaml(path: Path) -> dict[str, Any]:
    return yaml.safe_load(path.read_text(encoding="utf-8"))


def resolve_task_config_path(config_path: Path) -> tuple[Path, dict[str, Any]]:
    payload = _read_yaml(config_path)
    variables = payload.get("variables")
    if isinstance(variables, dict):
        core_parameters = variables.get("core_parameters")
        if isinstance(core_parameters, dict) and core_parameters.get("problem_id"):
            return config_path, payload

    task = payload.get("TASK")
    task_config_value = payload.get("TASK_CONFIG_PATH")
    if task and task_config_value:
        relative = Path(str(task_config_value))
        if relative.is_absolute() or ".." in relative.parts:
            raise ValueError("TASK_CONFIG_PATH must be repository-relative without '..'.")
        task_config_path = (_repo_root() / relative).resolve()
        expected_parent = (
            _repo_root() / "openevolve_adapted" / "examples" / str(task) / "configs"
        ).resolve()
        if task_config_path.parent != expected_parent:
            raise ValueError(
                f"TASK_CONFIG_PATH does not match TASK={task!r}: {task_config_path}"
            )
        if not task_config_path.exists():
            raise ValueError(
                f"Catalog config {config_path} resolves to missing task config {task_config_path}."
            )
        return task_config_path, _read_yaml(task_config_path)

    raise ValueError(
        f"{config_path} is not a supported config shape. Expected a catalog config or a task config."
    )


def load_problem_id(config_path: Path) -> tuple[str, Path]:
    resolved_task_config, payload = resolve_task_config_path(config_path)
    return str(payload["variables"]["core_parameters"]["problem_id"]), resolved_task_config


def preflight_ahc_environment(problem_id: str, cache_dir: Optional[Path] = None) -> dict[str, Any]:
    cache_dir = cache_dir or Path(
        os.environ.get("AHC_CACHE_DIR")
        or os.environ.get("ALE_BENCH_CACHE")
        or (Path(__file__).resolve().parent / "lib" / "cache")
    )
    tester_dir = cache_dir / "tester_binaries"
    public_inputs_dir = cache_dir / "public_inputs_150"
    tester_file = tester_dir / f"{problem_id}_tester"
    error = None
    if not cache_dir.exists():
        error = (
            f"AHC cache directory not found: {cache_dir}. "
            f"Run openevolve_adapted/examples/ahc/get_cache.sh first."
        )
    elif not tester_file.exists():
        error = (
            f"Missing cached tester binary for {problem_id}: {tester_file}. "
            f"Run openevolve_adapted/examples/ahc/get_cache.sh first."
        )
    elif not public_inputs_dir.exists():
        error = (
            f"Missing cached public inputs: {public_inputs_dir}. "
            f"Run openevolve_adapted/examples/ahc/get_cache.sh first."
        )
    elif problem_id == "ahc058":
        from openevolve_adapted.examples.ahc.problem_assets import problem_directory

        try:
            problem_directory()
        except (OSError, ValueError) as exc:
            error = str(exc)
    return {
        "ok": error is None,
        "problem_id": problem_id,
        "cache_path": str(cache_dir),
        "error": error,
    }


def summarize_ahc_result(result, problem_id: str, cache_path: str) -> dict[str, Any]:
    case_results = result.get("case_results", [])
    accepted = evaluator_modular._count_accepted(case_results)
    num_cases = len(case_results)
    raw_score = (
        sum(float(getattr(case_result, "absolute_score", 0.0)) for case_result in case_results) / num_cases
        if num_cases
        else 0.0
    )
    return {
        "problem_id": problem_id,
        "validity": 1.0 if num_cases > 0 else 0.0,
        "raw_score": raw_score,
        "combined_score": raw_score,
        "accepted_fraction": (accepted / num_cases) if num_cases else 0.0,
        "error": None,
        "cache_path": cache_path,
    }


def run_ahc_verifier(program_path: Path, problem_id: str, *, log_dir: Optional[Path] = None) -> dict[str, Any]:
    preflight = preflight_ahc_environment(problem_id)
    if not preflight["ok"]:
        return {
            "problem_id": problem_id,
            "validity": 0.0,
            "raw_score": 0.0,
            "combined_score": -1_000_000.0,
            "accepted_fraction": 0.0,
            "error": preflight["error"],
            "cache_path": preflight["cache_path"],
        }

    code = program_path.read_text(encoding="utf-8")
    result = evaluator_modular._run_ale_bench_task(
        code,
        problem_id=problem_id,
        lite_version=False,
        log_dir=str(log_dir or program_path.parent),
        num_cpus_per_task=int(os.environ.get("EVAL_CPUS_PER_TASK", "2")),
    )
    if "case_results" not in result:
        return {
            "problem_id": problem_id,
            "validity": 0.0,
            "raw_score": 0.0,
            "combined_score": -1_000_000.0,
            "accepted_fraction": 0.0,
            "error": result.get("msg", "ALE-Bench evaluation failed"),
            "cache_path": preflight["cache_path"],
        }
    return summarize_ahc_result(result, problem_id, preflight["cache_path"])


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run AHC real verifier.")
    parser.add_argument("--config", required=True)
    parser.add_argument("--program-path", type=Path, required=True, help="C++ source file to evaluate.")
    parser.add_argument("--output")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    if not args.program_path.is_file():
        parser.error(f"--program-path must point to a file: {args.program_path}")
    return args


def main() -> int:
    args = parse_args()
    problem_id, resolved_task_config = load_problem_id(Path(args.config))
    if args.dry_run:
        preflight = preflight_ahc_environment(problem_id)
        payload = {
            "resolved_task_config": str(resolved_task_config),
            "problem_id": problem_id,
            "program_path": str(args.program_path),
            "preflight": preflight,
        }
    else:
        payload = run_ahc_verifier(args.program_path, problem_id)
    rendered = json.dumps(payload, indent=2, ensure_ascii=False)
    if args.output:
        Path(args.output).write_text(rendered + "\n", encoding="utf-8")
    print(rendered)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
