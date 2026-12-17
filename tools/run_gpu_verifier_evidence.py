from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence


REPO_ROOT = Path(__file__).resolve().parents[1]
OPENEVOLVE_ROOT = REPO_ROOT / "openevolve_adapted"
GPU_MODE_LIB_ROOT = OPENEVOLVE_ROOT / "examples" / "gpu_mode" / "lib"
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from openevolve_adapted.examples.gpu_mode.backend_config import LOCAL_BACKEND, MODAL_BACKEND
from openevolve_adapted.examples.gpu_mode.local_backend import DEFAULT_LOCAL_WORKER_TIMEOUT_SECONDS
from openevolve_adapted.examples.gpu_mode.problem_metadata import get_formal_gpu_target, get_gpu_modal_target
from tools.tt_launch.experiment_profiles import OFFICIAL_MODEL_IDS
from tools.tt_verifier_contract import validate_evidence_payload

DEFAULT_OUTPUT_DIR = REPO_ROOT / "evidence" / "verifier_contract"
RUNNER_MODULE = "openevolve_adapted.examples.gpu_mode.run_real_verifier"
SUBPROCESS_TIMEOUT_SECONDS = 900

PROFILES = ("trimul", "mla_decode_nvidia")
FIXTURE_KEYS = {
    "trimul": "gpu_trimul",
    "mla_decode_nvidia": "gpu_mla_decode_nvidia",
}


@dataclass(frozen=True)
class EvidenceJob:
    profile: str
    case_type: str
    variant: str
    output_path: Path
    program_path: Path
    fixture_key: str | None
    config_path: Path
    backend: str
    worker_timeout_seconds: int
    gpu_target: str | None


def _config_path(model: str, profile: str) -> Path:
    return REPO_ROOT / "configs" / "gpu_mode" / model / f"{profile}.yaml"


def _output_name(profile: str, case_type: str, variant: str, gpu_target: str | None) -> str:
    formal_target = get_formal_gpu_target(profile).target_id
    target_suffix = "" if not gpu_target or gpu_target == formal_target else f"_{gpu_target}"
    if case_type == "success":
        return f"gpu_mode_{profile}{target_suffix}_success.json"
    return f"gpu_mode_{profile}{target_suffix}_invalid_{variant}.json"


def _selected_profiles(value: str) -> list[str]:
    return list(PROFILES) if value == "all" else [value]


def _selected_cases(value: str) -> list[str]:
    return ["invalid", "success"] if value == "all" else [value]


def _parse_success_programs(entries: Sequence[str]) -> dict[str, Path]:
    programs: dict[str, Path] = {}
    for entry in entries:
        if "=" not in entry:
            raise ValueError("--success-program entries must use PROFILE=PATH")
        profile, raw_path = entry.split("=", 1)
        profile = profile.strip()
        if profile not in PROFILES:
            raise ValueError(f"Unknown --success-program profile: {profile!r}")
        if profile in programs:
            raise ValueError(f"Duplicate --success-program profile: {profile!r}")
        programs[profile] = Path(raw_path).expanduser().resolve()
    return programs


def _write_invalid_fixture(path: Path, *, profile: str, variant: str) -> None:
    if variant == "missing_jit":
        path.write_text("def missing_kernel():\n    pass\n", encoding="utf-8")
        return
    if profile == "trimul" and variant == "identity":
        path.write_text(
            "@triton.jit\n"
            "def identity_kernel(x):\n"
            "    # Static gate should reject this before Modal preflight.\n"
            "    return x\n",
            encoding="utf-8",
        )
        return
    raise ValueError(f"Unsupported invalid fixture: profile={profile!r}, variant={variant!r}")


def _planned_jobs(
    *,
    profiles: Sequence[str],
    cases: Sequence[str],
    model: str,
    output_dir: Path,
    success_programs: dict[str, Path],
    temp_program_dir: Path,
    backend: str,
    worker_timeout_seconds: int,
    gpu_target: str | None,
) -> list[EvidenceJob]:
    jobs: list[EvidenceJob] = []
    for profile in profiles:
        effective_gpu_target = gpu_target
        if backend == MODAL_BACKEND and effective_gpu_target is None:
            effective_gpu_target = get_gpu_modal_target(profile).target_id
        config_path = _config_path(model, profile)
        if "invalid" in cases:
            variants = ["missing_jit"]
            if profile == "trimul":
                variants.append("identity")
            for variant in variants:
                program_path = temp_program_dir / f"{profile}_{variant}.py"
                _write_invalid_fixture(program_path, profile=profile, variant=variant)
                jobs.append(
                    EvidenceJob(
                        profile=profile,
                        case_type="invalid",
                        variant=variant,
                        output_path=output_dir / _output_name(profile, "invalid", variant, effective_gpu_target),
                        program_path=program_path,
                        fixture_key=FIXTURE_KEYS[profile],
                        config_path=config_path,
                        backend=backend,
                        worker_timeout_seconds=worker_timeout_seconds,
                        gpu_target=effective_gpu_target,
                    )
                )
        if "success" in cases:
            jobs.append(
                EvidenceJob(
                    profile=profile,
                    case_type="success",
                    variant="success",
                    output_path=output_dir / _output_name(profile, "success", "success", effective_gpu_target),
                    program_path=success_programs[profile],
                    fixture_key=None,
                    config_path=config_path,
                    backend=backend,
                    worker_timeout_seconds=worker_timeout_seconds,
                    gpu_target=effective_gpu_target,
                )
            )
    return jobs


def _validate_preconditions(
    *,
    profiles: Sequence[str],
    cases: Sequence[str],
    model: str,
    output_dir: Path,
    success_programs: dict[str, Path],
    overwrite: bool,
    gpu_target: str | None,
    backend: str,
) -> None:
    unknown_success_profiles = sorted(set(success_programs) - set(PROFILES))
    if unknown_success_profiles:
        raise ValueError(f"Unknown success-program profiles: {unknown_success_profiles}")
    if "success" in cases:
        missing = [profile for profile in profiles if profile not in success_programs]
        if missing:
            raise ValueError(f"Missing --success-program for profile(s): {', '.join(missing)}")
        missing_paths = [f"{profile}={success_programs[profile]}" for profile in profiles if not success_programs[profile].exists()]
        if missing_paths:
            raise ValueError(f"Success program path(s) do not exist: {', '.join(missing_paths)}")

    missing_configs = [str(_config_path(model, profile)) for profile in profiles if not _config_path(model, profile).exists()]
    if missing_configs:
        raise ValueError(f"Missing canonical config(s): {', '.join(missing_configs)}")

    planned_outputs: list[Path] = []
    for profile in profiles:
        effective_gpu_target = gpu_target
        if backend == MODAL_BACKEND and effective_gpu_target is None:
            effective_gpu_target = get_gpu_modal_target(profile).target_id
        if "invalid" in cases:
            planned_outputs.append(output_dir / _output_name(profile, "invalid", "missing_jit", effective_gpu_target))
            if profile == "trimul":
                planned_outputs.append(output_dir / _output_name(profile, "invalid", "identity", effective_gpu_target))
        if "success" in cases:
            planned_outputs.append(output_dir / _output_name(profile, "success", "success", effective_gpu_target))
    existing = [str(path) for path in planned_outputs if path.exists()]
    if existing and not overwrite:
        raise ValueError(f"Evidence output(s) already exist; pass --overwrite to replace: {', '.join(existing)}")


def _subprocess_env() -> dict[str, str]:
    env = os.environ.copy()
    path_parts = [str(REPO_ROOT), str(OPENEVOLVE_ROOT), str(GPU_MODE_LIB_ROOT)]
    existing = env.get("PYTHONPATH")
    if existing:
        path_parts.append(existing)
    env["PYTHONPATH"] = os.pathsep.join(path_parts)
    return env


def _command_for_job(job: EvidenceJob, staging_path: Path) -> list[str]:
    command = [
        sys.executable,
        "-m",
        RUNNER_MODULE,
        "--config",
        str(job.config_path),
        "--backend",
        job.backend,
        "--worker-timeout-seconds",
        str(job.worker_timeout_seconds),
        "--program-path",
        str(job.program_path),
        "--case-type",
        job.case_type,
        "--output",
        str(staging_path),
    ]
    if job.gpu_target:
        command.extend(["--gpu-target", job.gpu_target])
    if job.fixture_key is not None:
        command.extend(["--fixture-key", job.fixture_key])
    return command


def _staging_path(final_path: Path) -> Path:
    return final_path.with_name(f"{final_path.name}.tmp.{os.getpid()}")


def _cleanup(path: Path) -> None:
    try:
        path.unlink()
    except FileNotFoundError:
        pass
    except OSError:
        pass


def _run_job(job: EvidenceJob) -> Path:
    final_path = job.output_path
    staging_path = _staging_path(final_path)
    _cleanup(staging_path)
    command = _command_for_job(job, staging_path)
    timeout_seconds = job.worker_timeout_seconds + 60 if job.backend == LOCAL_BACKEND else SUBPROCESS_TIMEOUT_SECONDS
    try:
        result = subprocess.run(
            command,
            cwd=REPO_ROOT,
            env=_subprocess_env(),
            text=True,
            capture_output=True,
            check=False,
            timeout=timeout_seconds,
        )
        if result.returncode != 0:
            raise RuntimeError(
                f"Verifier command failed for {job.profile}/{job.case_type}/{job.variant}: "
                f"exit={result.returncode}; stderr={result.stderr.strip()}; stdout={result.stdout.strip()}"
            )
        payload = json.loads(staging_path.read_text(encoding="utf-8"))
        validate_evidence_payload(payload)
        os.replace(staging_path, final_path)
        return final_path
    except subprocess.TimeoutExpired as exc:
        raise RuntimeError(
            f"Verifier command timed out after {timeout_seconds}s for "
            f"{job.profile}/{job.case_type}/{job.variant}"
        ) from exc
    finally:
        _cleanup(staging_path)


def run(args: argparse.Namespace) -> list[Path]:
    profiles = _selected_profiles(args.profile)
    cases = _selected_cases(args.case)
    output_dir = args.output_dir.resolve()
    success_programs = _parse_success_programs(args.success_program)
    _validate_preconditions(
        profiles=profiles,
        cases=cases,
        model=args.model,
        output_dir=output_dir,
        success_programs=success_programs,
        overwrite=args.overwrite,
        gpu_target=args.gpu_target,
        backend=args.backend,
    )

    output_dir.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="gpu_verifier_evidence_") as temp_dir:
        jobs = _planned_jobs(
            profiles=profiles,
            cases=cases,
            model=args.model,
            output_dir=output_dir,
            success_programs=success_programs,
            temp_program_dir=Path(temp_dir),
            backend=args.backend,
            worker_timeout_seconds=args.worker_timeout_seconds,
            gpu_target=args.gpu_target,
        )
        return [_run_job(job) for job in jobs]


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate and validate gpu_mode verifier evidence.")
    parser.add_argument("--profile", choices=(*PROFILES, "all"), default="all")
    parser.add_argument("--case", choices=("invalid", "success", "all"), default="invalid")
    parser.add_argument(
        "--model",
        choices=OFFICIAL_MODEL_IDS,
        default="qwen3_8b",
    )
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--success-program", action="append", default=[], metavar="PROFILE=PATH")
    parser.add_argument("--backend", choices=(LOCAL_BACKEND, MODAL_BACKEND), default=LOCAL_BACKEND)
    parser.add_argument("--gpu-target")
    parser.add_argument(
        "--worker-timeout-seconds",
        type=int,
        default=DEFAULT_LOCAL_WORKER_TIMEOUT_SECONDS,
    )
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    try:
        outputs = run(args)
    except Exception as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1
    for path in outputs:
        print(path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
