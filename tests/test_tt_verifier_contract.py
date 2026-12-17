from pathlib import Path

import pytest

from openevolve_adapted.examples.gpu_mode.problem_metadata import gpu_profiles
from tools.tt_verifier_contract import (
    EXTERNAL_VERIFIER_CASES,
    GPU_DRY_RUN_SCHEMA_VERSION,
    GPU_EVIDENCE_SCHEMA_VERSION,
    expected_contract_plan,
    validate_evidence_payload,
)


ROOT = Path(__file__).resolve().parents[1]


def _gpu_payload(
    *,
    profile: str = "gpu_mode/trimul",
    case_type: str = "invalid",
    fixture_key: str | None = "gpu_trimul",
    schema_version: str = GPU_EVIDENCE_SCHEMA_VERSION,
    correctness: float = 0.0,
    raw_score=None,
):
    return {
        "schema_version": schema_version,
        "profile": profile,
        "case_type": case_type,
        "fixture_key": fixture_key,
        "command": ["run_real_verifier.py", "--case-type", case_type],
        "environment": {
            "python_version": "3.13.11",
            "problem_id": profile.removeprefix("gpu_mode/"),
            "app_name": None,
            "function_name": None,
            "gpu_type": "H200",
            "expected_gpu_type": "H200",
            "score_scale": 1500.0,
            "task_yaml": "openevolve_adapted/examples/gpu_mode/lib/bioml/trimul/task.yml",
            "verifier_backend": "local_hpc",
            "gpu_target_id": "h200_local",
            "formal_closure_target": True,
            "gpu_target_source": "config",
            "actual_gpu_type": "NVIDIA H200",
            "gpu_type_match": True,
            "cuda_available": True,
        },
        "raw_verifier_output": {
            "status": "static_gate_failed" if case_type == "invalid" else "success",
            "message": "ok" if case_type == "success" else "invalid",
            "details": {},
        },
        "normalized_metrics": {
            "validity": correctness,
            "correctness": correctness,
            "reward": 1.2 if case_type == "success" else 0.0,
            "raw_score": raw_score,
            "combined_score": -1250.0 if case_type == "success" else -1e15,
        },
        "provenance": {
            "repo_git_hash": "abc",
            "runner_path": "openevolve_adapted/examples/gpu_mode/run_real_verifier.py",
            "program_sha256": "def",
            "task_yaml_sha256": "ghi",
            "config_path": "configs/gpu_mode/qwen3_8b/trimul.yaml",
            "generated_at": "2026-07-03T00:00:00Z",
            "warnings": [],
        },
    }


def test_real_verifier_contract_plan_covers_success_and_invalid_for_external_profiles():
    plan = expected_contract_plan(ROOT)

    assert {item["profile"] for item in plan} == set(EXTERNAL_VERIFIER_CASES)
    for profile in EXTERNAL_VERIFIER_CASES:
        case_types = {item["case_type"] for item in plan if item["profile"] == profile}
        assert case_types == {"success", "invalid"}
    assert all(item["input_case"] is not None for item in plan)


def test_gpu_v2_verifier_evidence_accepts_invalid_and_success_payloads():
    validate_evidence_payload(_gpu_payload())

    validate_evidence_payload(
        _gpu_payload(case_type="success", correctness=1.0, raw_score=1250.0)
    )


@pytest.mark.parametrize(
    ("mutator", "message"),
    [
        (lambda payload: payload.pop("schema_version"), "Missing GPU verifier evidence fields"),
        (lambda payload: payload.__setitem__("schema_version", "gpu_mode_real_verifier_v1"), "legacy GPU verifier evidence schema"),
        (lambda payload: payload.__setitem__("schema_version", GPU_DRY_RUN_SCHEMA_VERSION), "dry-run"),
        (lambda payload: payload.__setitem__("profile", "gpu_mode/unknown"), "Unknown GPU verifier profile"),
        (lambda payload: payload.__setitem__("fixture_key", "gpu_mla_decode_nvidia"), "fixture_key"),
        (lambda payload: payload.__setitem__("command", "python run_real_verifier.py"), "argv string list"),
        (lambda payload: payload["provenance"].pop("repo_git_hash"), "provenance missing fields"),
        (lambda payload: payload["provenance"].__setitem__("warnings", "not-a-list"), "warnings must be a list"),
        (lambda payload: payload["normalized_metrics"].__setitem__("raw_score", -1_000_000.0), "raw_score=None"),
        (lambda payload: payload.__setitem__("case_type", "success"), "correctness > 0"),
    ],
)
def test_gpu_v2_verifier_evidence_rejects_invalid_shapes(mutator, message):
    payload = _gpu_payload()
    mutator(payload)
    with pytest.raises(ValueError, match=message):
        validate_evidence_payload(payload)


def test_gpu_v2_accepts_null_or_registered_fixture_key():
    payload = _gpu_payload(fixture_key=None)
    validate_evidence_payload(payload)
    payload = _gpu_payload(fixture_key="gpu_trimul")
    validate_evidence_payload(payload)


def test_gpu_metadata_profiles_match_verifier_contract_profiles():
    expected = {profile for profile in EXTERNAL_VERIFIER_CASES if profile.startswith("gpu_mode/")}
    assert gpu_profiles() == expected


def test_non_gpu_legacy_evidence_schema_still_accepts_legacy_payload():
    payload = {
        "profile": "denoising/pancreas",
        "case_type": "success",
        "fixture_key": "denoising_pancreas",
        "command": "python openevolve_adapted/examples/denoising/postrun_benchmarks.py ...",
        "environment": {"python": "3.11"},
        "raw_verifier_output": {"metric": "ok"},
        "normalized_metrics": {"correctness": 1.0, "raw_score": 0.0},
    }

    validate_evidence_payload(payload)


def test_real_verifier_invalid_case_cannot_report_positive_correctness():
    payload = {
        "profile": "ahc/ahc039",
        "case_type": "invalid",
        "fixture_key": "ahc039",
        "command": "python openevolve_adapted/examples/ahc/run_real_verifier.py ...",
        "environment": {"python": "3.11"},
        "raw_verifier_output": {"judge": "WRONG_ANSWER"},
        "normalized_metrics": {"correctness": 1.0, "raw_score": 0.0},
    }

    with pytest.raises(ValueError, match="correctness <= 0"):
        validate_evidence_payload(payload)
