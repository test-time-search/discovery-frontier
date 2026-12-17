import json
import os
import subprocess
import sys
from pathlib import Path

import pytest


ROOT = Path(__file__).resolve().parents[1]
OPENEVOLVE_ROOT = ROOT / "openevolve_adapted"
for path in (ROOT, OPENEVOLVE_ROOT):
    path_str = str(path)
    if path_str not in sys.path:
        sys.path.insert(0, path_str)

from tools import run_gpu_verifier_evidence as runner
from tools.tt_verifier_contract import validate_evidence_payload


def test_evidence_cli_defaults_to_qwen_and_rejects_retired_model():
    assert runner.parse_args([]).model == "qwen3_8b"
    assert runner.parse_args(["--model", "qwen38_27b"]).model == "qwen38_27b"
    with pytest.raises(SystemExit) as exc:
        runner.parse_args(["--model", "gpt_oss_120b"])
    assert exc.value.code == 2


def _gpu_payload(
    *,
    profile: str = "gpu_mode/trimul",
    case_type: str = "invalid",
    fixture_key: str | None = "gpu_trimul",
    command: list[str] | None = None,
    status: str | None = None,
    message: str = "ok",
    correctness: float | None = None,
    raw_score=None,
):
    if correctness is None:
        correctness = 1.0 if case_type == "success" else 0.0
    problem_id = profile.removeprefix("gpu_mode/")
    expected_gpu_type = "H200"
    gpu_target_id = "h200_native" if problem_id == "mla_decode_nvidia" else "h200_local"
    environment = {
        "python_version": "3.13.11",
        "problem_id": problem_id,
        "app_name": None,
        "function_name": None,
        "gpu_type": expected_gpu_type,
        "expected_gpu_type": expected_gpu_type,
        "score_scale": 5000.0 if problem_id == "mla_decode_nvidia" else 1500.0,
        "task_yaml": (
            "openevolve_adapted/examples/gpu_mode/lib/mla-decode/task.yml"
            if problem_id == "mla_decode_nvidia"
            else "openevolve_adapted/examples/gpu_mode/lib/bioml/trimul/task.yml"
        ),
        "verifier_backend": "local_hpc",
        "gpu_target_id": gpu_target_id,
        "formal_closure_target": True,
        "gpu_target_source": "config",
    }
    if case_type == "success":
        environment.update(
            {
                "actual_gpu_type": f"NVIDIA {expected_gpu_type}",
                "gpu_type_match": True,
                "cuda_available": True,
            }
        )
    return {
        "schema_version": "gpu_mode_real_verifier_v2",
        "profile": profile,
        "case_type": case_type,
        "fixture_key": fixture_key,
        "command": command or ["run_real_verifier.py", "--case-type", case_type],
        "environment": environment,
        "raw_verifier_output": {
            "status": status or ("success" if case_type == "success" else "static_gate_failed"),
            "message": message,
            "details": {"preflight_skipped_reason": "static_gate_failed"} if case_type == "invalid" else {},
        },
        "normalized_metrics": {
            "validity": correctness,
            "correctness": correctness,
            "reward": 1.2 if case_type == "success" else 0.0,
            "raw_score": 1250.0 if case_type == "success" and raw_score is None else raw_score,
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


def _read(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def test_gpu_evidence_runner_default_invalid_smoke_writes_contract_payloads(tmp_path: Path):
    exit_code = runner.main(["--output-dir", str(tmp_path)])

    assert exit_code == 0
    expected = {
        "gpu_mode_trimul_invalid_missing_jit.json",
        "gpu_mode_trimul_invalid_identity.json",
        "gpu_mode_mla_decode_nvidia_invalid_missing_jit.json",
    }
    assert {path.name for path in tmp_path.glob("*.json")} == expected
    assert not list(tmp_path.glob("*.tmp.*"))

    missing = _read(tmp_path / "gpu_mode_trimul_invalid_missing_jit.json")
    validate_evidence_payload(missing)
    assert missing["fixture_key"] == "gpu_trimul"
    assert missing["raw_verifier_output"]["status"] == "static_gate_failed"
    assert missing["raw_verifier_output"]["message"] == "Code must contain @triton.jit."
    assert missing["raw_verifier_output"]["details"]["preflight_skipped_reason"] == "static_gate_failed"

    identity = _read(tmp_path / "gpu_mode_trimul_invalid_identity.json")
    validate_evidence_payload(identity)
    assert identity["fixture_key"] == "gpu_trimul"
    assert identity["raw_verifier_output"]["status"] == "static_gate_failed"
    assert identity["raw_verifier_output"]["message"] == "Identity kernel is not allowed for trimul."

    mla = _read(tmp_path / "gpu_mode_mla_decode_nvidia_invalid_missing_jit.json")
    validate_evidence_payload(mla)
    assert mla["fixture_key"] == "gpu_mla_decode_nvidia"
    assert mla["normalized_metrics"]["raw_score"] is None


def test_gpu_evidence_runner_success_requires_all_selected_programs(tmp_path: Path, capsys):
    candidate = tmp_path / "candidate.py"
    candidate.write_text("@triton.jit\ndef kernel():\n    pass\n", encoding="utf-8")

    exit_code = runner.main(
        [
            "--case",
            "all",
            "--output-dir",
            str(tmp_path / "evidence"),
            "--success-program",
            f"trimul={candidate}",
        ]
    )

    assert exit_code == 1
    assert "mla_decode_nvidia" in capsys.readouterr().err
    assert not (tmp_path / "evidence").exists()


@pytest.mark.parametrize(
    "entry",
    [
        "unknown=/tmp/candidate.py",
        "trimul=/tmp/does-not-exist.py",
    ],
)
def test_gpu_evidence_runner_rejects_bad_success_program_specs(tmp_path: Path, entry: str):
    exit_code = runner.main(
        [
            "--profile",
            "trimul",
            "--case",
            "success",
            "--output-dir",
            str(tmp_path / "evidence"),
            "--success-program",
            entry,
        ]
    )

    assert exit_code == 1
    assert not (tmp_path / "evidence").exists()


def test_gpu_evidence_runner_rejects_duplicate_success_program(tmp_path: Path):
    candidate = tmp_path / "candidate.py"
    candidate.write_text("@triton.jit\ndef kernel():\n    pass\n", encoding="utf-8")

    exit_code = runner.main(
        [
            "--profile",
            "trimul",
            "--case",
            "success",
            "--output-dir",
            str(tmp_path / "evidence"),
            "--success-program",
            f"trimul={candidate}",
            "--success-program",
            f"trimul={candidate}",
        ]
    )

    assert exit_code == 1
    assert not (tmp_path / "evidence").exists()


def test_gpu_evidence_runner_rejects_existing_output_without_overwrite(tmp_path: Path):
    output_dir = tmp_path / "evidence"
    output_dir.mkdir()
    final_path = output_dir / "gpu_mode_trimul_invalid_missing_jit.json"
    final_path.write_text("old\n", encoding="utf-8")

    exit_code = runner.main(["--profile", "trimul", "--case", "invalid", "--output-dir", str(output_dir)])

    assert exit_code == 1
    assert final_path.read_text(encoding="utf-8") == "old\n"
    assert not list(output_dir.glob("*.tmp.*"))


def test_gpu_evidence_runner_success_command_uses_module_env_and_null_fixture_key(
    monkeypatch,
    tmp_path: Path,
):
    candidate = tmp_path / "candidate.py"
    candidate.write_text("@triton.jit\ndef kernel():\n    pass\n", encoding="utf-8")
    calls = []

    def fake_run(command, *, cwd, env, text, capture_output, check, timeout):
        calls.append(
            {
                "command": command,
                "cwd": cwd,
                "env": env,
                "text": text,
                "capture_output": capture_output,
                "check": check,
                "timeout": timeout,
            }
        )
        output_path = Path(command[command.index("--output") + 1])
        output_path.write_text(
            json.dumps(
                _gpu_payload(
                    case_type="success",
                    fixture_key=None,
                    command=command,
                    status="success",
                    message="GPU local HPC verifier completed successfully.",
                )
            ),
            encoding="utf-8",
        )
        return subprocess.CompletedProcess(command, 0, stdout="", stderr="")

    monkeypatch.setattr(runner.subprocess, "run", fake_run)

    exit_code = runner.main(
        [
            "--profile",
            "trimul",
            "--case",
            "success",
            "--output-dir",
            str(tmp_path / "evidence"),
            "--success-program",
            f"trimul={candidate}",
        ]
    )

    assert exit_code == 0
    assert len(calls) == 1
    command = calls[0]["command"]
    assert command[:3] == [sys.executable, "-m", runner.RUNNER_MODULE]
    assert command[command.index("--backend") + 1] == "local_hpc"
    assert command[command.index("--worker-timeout-seconds") + 1] == "1200"
    assert "--gpu-target" not in command
    assert "--case-type" in command
    assert command[command.index("--case-type") + 1] == "success"
    assert "--fixture-key" not in command
    assert command[command.index("--program-path") + 1] == str(candidate.resolve())
    assert calls[0]["cwd"] == runner.REPO_ROOT
    assert calls[0]["timeout"] == 1260
    pythonpath = calls[0]["env"]["PYTHONPATH"].split(os.pathsep)
    assert pythonpath[0] == str(runner.REPO_ROOT)
    assert pythonpath[1] == str(runner.OPENEVOLVE_ROOT)
    assert pythonpath[2] == str(runner.GPU_MODE_LIB_ROOT)

    payload = _read(tmp_path / "evidence" / "gpu_mode_trimul_success.json")
    validate_evidence_payload(payload)
    assert payload["fixture_key"] is None


def test_gpu_evidence_runner_invalid_command_passes_case_type_and_fixture_key(
    monkeypatch,
    tmp_path: Path,
):
    calls = []

    def fake_run(command, **kwargs):
        calls.append(command)
        output_path = Path(command[command.index("--output") + 1])
        output_path.write_text(
            json.dumps(
                _gpu_payload(
                    profile="gpu_mode/mla_decode_nvidia",
                    case_type="invalid",
                    fixture_key="gpu_mla_decode_nvidia",
                    command=command,
                    message="Code must contain @triton.jit.",
                )
            ),
            encoding="utf-8",
        )
        return subprocess.CompletedProcess(command, 0, stdout="", stderr="")

    monkeypatch.setattr(runner.subprocess, "run", fake_run)

    exit_code = runner.main(
        [
            "--profile",
            "mla_decode_nvidia",
            "--case",
            "invalid",
            "--output-dir",
            str(tmp_path / "evidence"),
        ]
    )

    assert exit_code == 0
    command = calls[0]
    assert command[command.index("--backend") + 1] == "local_hpc"
    assert command[command.index("--worker-timeout-seconds") + 1] == "1200"
    assert command[command.index("--case-type") + 1] == "invalid"
    assert command[command.index("--fixture-key") + 1] == "gpu_mla_decode_nvidia"


def test_gpu_evidence_runner_explicit_modal_backend_is_forwarded(
    monkeypatch,
    tmp_path: Path,
):
    calls = []

    def fake_run(command, **kwargs):
        calls.append(command)
        output_path = Path(command[command.index("--output") + 1])
        payload = _gpu_payload(
            case_type="invalid",
            fixture_key="gpu_trimul",
            command=command,
            message="Code must contain @triton.jit.",
        )
        payload["environment"]["verifier_backend"] = "modal"
        payload["environment"]["app_name"] = "discord-bot-runner"
        payload["environment"]["function_name"] = "run_pytorch_script_h100"
        payload["environment"]["gpu_type"] = "H100"
        payload["environment"]["expected_gpu_type"] = "H100"
        payload["environment"]["gpu_target_id"] = "h100_compat"
        payload["environment"]["formal_closure_target"] = False
        payload["environment"]["gpu_target_source"] = "modal_auto"
        output_path.write_text(json.dumps(payload), encoding="utf-8")
        return subprocess.CompletedProcess(command, 0, stdout="", stderr="")

    monkeypatch.setattr(runner.subprocess, "run", fake_run)

    exit_code = runner.main(
        [
            "--backend",
            "modal",
            "--gpu-target",
            "h100_compat",
            "--profile",
            "trimul",
            "--case",
            "invalid",
            "--output-dir",
            str(tmp_path / "evidence"),
        ]
    )

    assert exit_code == 0
    command = calls[0]
    assert command[command.index("--backend") + 1] == "modal"
    assert command[command.index("--gpu-target") + 1] == "h100_compat"
    assert command[command.index("--worker-timeout-seconds") + 1] == "1200"
    assert command[command.index("--case-type") + 1] == "invalid"


def test_gpu_evidence_runner_subprocess_failure_keeps_existing_output_and_cleans_tmp(
    monkeypatch,
    tmp_path: Path,
):
    output_dir = tmp_path / "evidence"
    output_dir.mkdir()
    final_path = output_dir / "gpu_mode_trimul_invalid_missing_jit.json"
    final_path.write_text("old\n", encoding="utf-8")

    def fake_run(command, **kwargs):
        output_path = Path(command[command.index("--output") + 1])
        output_path.write_text("partial\n", encoding="utf-8")
        return subprocess.CompletedProcess(command, 2, stdout="bad", stderr="boom")

    monkeypatch.setattr(runner.subprocess, "run", fake_run)

    exit_code = runner.main(
        [
            "--profile",
            "trimul",
            "--case",
            "invalid",
            "--output-dir",
            str(output_dir),
            "--overwrite",
        ]
    )

    assert exit_code == 1
    assert final_path.read_text(encoding="utf-8") == "old\n"
    assert not list(output_dir.glob("*.tmp.*"))


def test_gpu_evidence_runner_contract_failure_does_not_write_final(monkeypatch, tmp_path: Path):
    def fake_run(command, **kwargs):
        output_path = Path(command[command.index("--output") + 1])
        output_path.write_text(json.dumps({"profile": "gpu_mode/trimul"}), encoding="utf-8")
        return subprocess.CompletedProcess(command, 0, stdout="", stderr="")

    monkeypatch.setattr(runner.subprocess, "run", fake_run)

    output_dir = tmp_path / "evidence"
    exit_code = runner.main(["--profile", "trimul", "--case", "invalid", "--output-dir", str(output_dir)])

    assert exit_code == 1
    assert not (output_dir / "gpu_mode_trimul_invalid_missing_jit.json").exists()
    assert not list(output_dir.glob("*.tmp.*"))
