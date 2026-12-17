from __future__ import annotations

import argparse
import json
from pathlib import Path


PARITY_CASE_FIXTURE = Path("tests/fixtures/tt_parity_cases/reward_gate_artifact_cases.json")
GPU_EVIDENCE_SCHEMA_VERSION = "gpu_mode_real_verifier_v2"
GPU_DRY_RUN_SCHEMA_VERSION = "gpu_mode_real_verifier_dry_run_v2"
GPU_LEGACY_EVIDENCE_SCHEMA_VERSIONS = {"gpu_mode_real_verifier_v1"}
GPU_LEGACY_DRY_RUN_SCHEMA_VERSIONS = {"gpu_mode_real_verifier_dry_run_v1"}

EXTERNAL_VERIFIER_CASES = {
    "ahc/ahc039": {
        "fixture_key": "ahc039",
        "runner": "openevolve_adapted/examples/ahc/run_real_verifier.py",
        "success_case": "success_scores",
        "invalid_case": "invalid_scores",
    },
    "ahc/ahc058": {
        "fixture_key": "ahc058",
        "runner": "openevolve_adapted/examples/ahc/run_real_verifier.py",
        "success_case": "success_scores",
        "invalid_case": "invalid_scores",
    },
    "denoising/pancreas": {
        "fixture_key": "denoising_pancreas",
        "runner": "openevolve_adapted/examples/denoising/postrun_benchmarks.py",
        "success_case": "success_output",
        "invalid_case": "invalid_output",
    },
    "gpu_mode/trimul": {
        "fixture_key": "gpu_trimul",
        "runner": "openevolve_adapted/examples/gpu_mode/run_real_verifier.py",
        "success_case": "score_seconds",
        "invalid_case": "invalid_program",
    },
    "gpu_mode/mla_decode_nvidia": {
        "fixture_key": "gpu_mla_decode_nvidia",
        "runner": "openevolve_adapted/examples/gpu_mode/run_real_verifier.py",
        "success_case": "score_seconds",
        "invalid_case": "invalid_program",
    },
}


REQUIRED_EVIDENCE_FIELDS = {
    "profile",
    "case_type",
    "fixture_key",
    "command",
    "environment",
    "raw_verifier_output",
    "normalized_metrics",
}

GPU_REQUIRED_EVIDENCE_FIELDS = REQUIRED_EVIDENCE_FIELDS | {
    "schema_version",
    "provenance",
}

GPU_ENVIRONMENT_FIELDS = {
    "python_version",
    "problem_id",
    "app_name",
    "function_name",
    "gpu_type",
    "score_scale",
    "task_yaml",
    "verifier_backend",
    "gpu_target_id",
    "formal_closure_target",
    "gpu_target_source",
}

GPU_VERIFIER_BACKENDS = {"local_hpc", "modal"}
GPU_TARGET_SOURCES = {"default", "config", "cli_override", "modal_auto"}
GPU_LOCAL_SUCCESS_ENVIRONMENT_FIELDS = {
    "actual_gpu_type",
    "expected_gpu_type",
    "gpu_type_match",
    "cuda_available",
}

GPU_NORMALIZED_METRIC_FIELDS = {
    "correctness",
    "raw_score",
    "reward",
    "combined_score",
}

GPU_PROVENANCE_FIELDS = {
    "repo_git_hash",
    "runner_path",
    "program_sha256",
    "task_yaml_sha256",
    "config_path",
    "generated_at",
    "warnings",
}


def gpu_contract_profiles() -> set[str]:
    return {profile for profile in EXTERNAL_VERIFIER_CASES if profile.startswith("gpu_mode/")}


def load_parity_cases(root: Path) -> dict:
    return json.loads((root / PARITY_CASE_FIXTURE).read_text(encoding="utf-8"))


def expected_contract_plan(root: Path) -> list[dict]:
    cases = load_parity_cases(root)
    plan = []
    for profile, spec in EXTERNAL_VERIFIER_CASES.items():
        fixture = cases[spec["fixture_key"]]
        for case_type, fixture_field in (("success", spec["success_case"]), ("invalid", spec["invalid_case"])):
            plan.append(
                {
                    "profile": profile,
                    "case_type": case_type,
                    "fixture_key": spec["fixture_key"],
                    "fixture_field": fixture_field,
                    "runner": spec["runner"],
                    "input_case": fixture[fixture_field],
                }
            )
    return plan


def _validate_case_consistency(payload: dict, metrics: dict) -> None:
    correctness = float(metrics["correctness"])
    if payload["case_type"] == "success" and correctness <= 0.0:
        raise ValueError("success verifier contract evidence must have correctness > 0")
    if payload["case_type"] == "invalid" and correctness > 0.0:
        raise ValueError("invalid verifier contract evidence must have correctness <= 0")


def _validate_gpu_evidence_payload(payload: dict) -> None:
    missing = sorted(GPU_REQUIRED_EVIDENCE_FIELDS - set(payload))
    if missing:
        raise ValueError(f"Missing GPU verifier evidence fields: {missing}")
    schema_version = payload["schema_version"]
    if schema_version in GPU_LEGACY_EVIDENCE_SCHEMA_VERSIONS:
        raise ValueError("legacy GPU verifier evidence schema is not accepted for formal evidence")
    if schema_version in GPU_LEGACY_DRY_RUN_SCHEMA_VERSIONS:
        raise ValueError("legacy GPU dry-run diagnostics are not verifier evidence")
    if schema_version == GPU_DRY_RUN_SCHEMA_VERSION:
        raise ValueError("GPU dry-run diagnostics are not verifier evidence")
    if schema_version != GPU_EVIDENCE_SCHEMA_VERSION:
        raise ValueError(f"GPU verifier evidence must use schema_version={GPU_EVIDENCE_SCHEMA_VERSION!r}")
    profile = payload["profile"]
    if profile not in gpu_contract_profiles():
        raise ValueError(f"Unknown GPU verifier profile: {profile!r}")
    if payload["case_type"] not in {"success", "invalid"}:
        raise ValueError(f"Invalid verifier contract case_type: {payload['case_type']!r}")
    expected_fixture_key = EXTERNAL_VERIFIER_CASES[profile]["fixture_key"]
    if payload["fixture_key"] is not None and payload["fixture_key"] != expected_fixture_key:
        raise ValueError(f"GPU fixture_key must be null or registered key {expected_fixture_key!r}")
    if not isinstance(payload["command"], list) or not all(isinstance(item, str) for item in payload["command"]):
        raise ValueError("GPU verifier evidence command must be an argv string list")
    environment = payload["environment"]
    if not isinstance(environment, dict):
        raise ValueError("GPU verifier environment must be an object")
    missing_env = sorted(GPU_ENVIRONMENT_FIELDS - set(environment))
    if missing_env:
        raise ValueError(f"GPU verifier environment missing fields: {missing_env}")
    verifier_backend = environment.get("verifier_backend")
    if verifier_backend not in GPU_VERIFIER_BACKENDS:
        raise ValueError(
            f"GPU verifier environment.verifier_backend must be one of {sorted(GPU_VERIFIER_BACKENDS)}, "
            f"got {verifier_backend!r}"
        )
    if not isinstance(environment.get("gpu_target_id"), str) or not environment["gpu_target_id"].strip():
        raise ValueError("GPU verifier environment.gpu_target_id must be a non-empty string")
    if not isinstance(environment.get("formal_closure_target"), bool):
        raise ValueError("GPU verifier environment.formal_closure_target must be a boolean")
    if environment.get("gpu_target_source") not in GPU_TARGET_SOURCES:
        raise ValueError(
            f"GPU verifier environment.gpu_target_source must be one of {sorted(GPU_TARGET_SOURCES)}, "
            f"got {environment.get('gpu_target_source')!r}"
        )
    if verifier_backend == "local_hpc" and payload["case_type"] == "success":
        missing_local_env = sorted(GPU_LOCAL_SUCCESS_ENVIRONMENT_FIELDS - set(environment))
        if missing_local_env:
            raise ValueError(f"GPU local_hpc success environment missing fields: {missing_local_env}")
        for key in ("actual_gpu_type", "expected_gpu_type"):
            if not isinstance(environment.get(key), str) or not environment[key].strip():
                raise ValueError(f"GPU local_hpc success environment.{key} must be a non-empty string")
        for key in ("gpu_type_match", "cuda_available"):
            if not isinstance(environment.get(key), bool):
                raise ValueError(f"GPU local_hpc success environment.{key} must be a boolean")
    if verifier_backend == "modal":
        for key in ("app_name", "function_name"):
            if not isinstance(environment.get(key), str) or not environment[key].strip():
                raise ValueError(f"GPU modal verifier environment.{key} must be a non-empty string")
    provenance = payload["provenance"]
    if not isinstance(provenance, dict):
        raise ValueError("GPU verifier provenance must be an object")
    missing_provenance = sorted(GPU_PROVENANCE_FIELDS - set(provenance))
    if missing_provenance:
        raise ValueError(f"GPU verifier provenance missing fields: {missing_provenance}")
    if not isinstance(provenance["warnings"], list):
        raise ValueError("GPU verifier provenance warnings must be a list")
    raw_output = payload["raw_verifier_output"]
    if not isinstance(raw_output, dict):
        raise ValueError("GPU raw_verifier_output must be an object")
    missing_raw = sorted({"status", "message", "details"} - set(raw_output))
    if missing_raw:
        raise ValueError(f"GPU raw_verifier_output missing fields: {missing_raw}")
    if not isinstance(raw_output["details"], dict):
        raise ValueError("GPU raw_verifier_output.details must be an object")
    metrics = payload["normalized_metrics"]
    missing_metrics = sorted(GPU_NORMALIZED_METRIC_FIELDS - set(metrics))
    if missing_metrics:
        raise ValueError(f"GPU normalized_metrics missing fields: {missing_metrics}")
    _validate_case_consistency(payload, metrics)
    if payload["case_type"] == "invalid" and metrics["raw_score"] is not None:
        raise ValueError("invalid GPU verifier evidence must have raw_score=None")
    if payload["case_type"] == "success" and metrics["raw_score"] is None:
        raise ValueError("success GPU verifier evidence must have a numeric raw_score")


def validate_evidence_payload(payload: dict) -> None:
    profile = payload.get("profile")
    if isinstance(profile, str) and profile.startswith("gpu_mode/"):
        _validate_gpu_evidence_payload(payload)
        return
    missing = sorted(REQUIRED_EVIDENCE_FIELDS - set(payload))
    if missing:
        raise ValueError(f"Missing verifier contract evidence fields: {missing}")
    if payload["case_type"] not in {"success", "invalid"}:
        raise ValueError(f"Invalid verifier contract case_type: {payload['case_type']!r}")
    metrics = payload["normalized_metrics"]
    if "correctness" not in metrics or "raw_score" not in metrics:
        raise ValueError("normalized_metrics must include correctness and raw_score")
    _validate_case_consistency(payload, metrics)


def main() -> None:
    parser = argparse.ArgumentParser(description="Emit the real-verifier contract smoke plan.")
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1])
    args = parser.parse_args()
    print(json.dumps(expected_contract_plan(args.root), indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
