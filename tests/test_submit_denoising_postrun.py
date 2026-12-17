from __future__ import annotations

import json
import os
import subprocess
from pathlib import Path

import pytest


ROOT = Path(__file__).resolve().parents[1]
SUBMITTER = ROOT / "hpc_bash/submit_denoising_tt_with_postrun.sh"


def _payload(
    tmp_path: Path,
    *,
    purpose: str = "full",
    model_id: str = "qwen3_8b",
    bridge060_runtime: str | None = "1",
) -> Path:
    save_path = tmp_path / "data"
    for dataset in ("pbmc", "tabula"):
        dataset_dir = save_path / "denoising_frozen_resources" / dataset
        dataset_dir.mkdir(parents=True)
        (dataset_dir / "adata.h5ad").write_bytes(b"frozen")
        (dataset_dir / "manifest.json").write_text("{}\n", encoding="utf-8")
    run_dir = save_path / "denoising-run"
    payload_path = tmp_path / "execution_payload.json"
    payload_path.write_text(
        json.dumps(
            {
                "purpose": purpose,
                "repo_root_realpath": str(ROOT),
                "task": {
                    "task": "denoising",
                    "experiment_short_name": "pancreas",
                },
                "model": {"model_id": model_id},
                "paths": {
                    "run_dir": str(run_dir),
                    "record_dir": str(run_dir / "records"),
                },
                "base_job_env": {
                    "SAVE_PATH": str(save_path),
                    "DENOISING_PYTHON": str(save_path / "denoising_py311/bin/python"),
                    "OPENPROBLEMS_CACHE_DIR": str(save_path / "openproblems_cache"),
                    **({"TT_BRIDGE060_RUNTIME": bridge060_runtime} if bridge060_runtime is not None else {}),
                },
                "run_identity": {"replicate": "repA"},
            }
        )
        + "\n",
        encoding="utf-8",
    )
    return payload_path


def _fake_sbatch(tmp_path: Path) -> tuple[Path, Path]:
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    log_path = tmp_path / "sbatch.log"
    script = bin_dir / "sbatch"
    script.write_text(
        "#!/bin/bash\n"
        'COUNT_FILE="${FAKE_SBATCH_COUNT}"\n'
        'COUNT=$(cat "$COUNT_FILE" 2>/dev/null || printf "0")\n'
        'COUNT=$((COUNT + 1))\n'
        'printf "%s" "$COUNT" > "$COUNT_FILE"\n'
        'printf "ARGS %s\\n" "$*" >> "${FAKE_SBATCH_LOG}"\n'
        'printf "ENV %s|%s|%s|%s|%s|%s|%s\\n" "${BEST_ROOT:-}" "${OUTPUT_JSON:-}" '
        '"${DATASETS:-}" "${PREPARE_RESOURCES:-}" "${DENOISING_DATA_ROOT:-}" '
        '"${PROGRAM_PATH:-}" "${SBATCH_ACCOUNT:-}" '
        '>> "${FAKE_SBATCH_LOG}"\n'
        'if [ "$COUNT" -eq 1 ]; then printf "432100;test-cluster\\n"; '
        'else printf "432101;test-cluster\\n"; fi\n',
        encoding="utf-8",
    )
    script.chmod(0o755)
    return bin_dir, log_path


@pytest.mark.parametrize(
    ("model_id", "bridge060_runtime", "expected_wrapper"),
    (
        ("qwen3_8b", "1", "hpc_bash/submit_tt_qwen3.slurm"),
        ("qwen38_27b", None, "hpc_bash/submit_tt_qwen38.slurm"),
        ("qwen38_27b", "1", "hpc_bash/submit_tt_qwen38.slurm"),
    ),
)
def test_submitter_chains_full_denoising_postrun_with_afterok(
    tmp_path: Path,
    model_id: str,
    bridge060_runtime: str | None,
    expected_wrapper: str,
):
    payload = _payload(tmp_path, model_id=model_id, bridge060_runtime=bridge060_runtime)
    bin_dir, log_path = _fake_sbatch(tmp_path)
    env = os.environ.copy()
    env.update(
        {
            "PATH": f"{bin_dir}:{env['PATH']}",
            "FAKE_SBATCH_COUNT": str(tmp_path / "sbatch.count"),
            "FAKE_SBATCH_LOG": str(log_path),
            "PROGRAM_PATH": str(tmp_path / "stale-program.py"),
            # Opposite ambient state must not override the frozen payload.
            "TT_BRIDGE060_RUNTIME": "0" if bridge060_runtime == "1" else "1",
            "SBATCH_ACCOUNT": "example-allocation",
        }
    )
    completed = subprocess.run(
        ["bash", str(SUBMITTER), "--payload", str(payload)],
        cwd=ROOT,
        env=env,
        text=True,
        capture_output=True,
        check=False,
    )
    assert completed.returncode == 0, completed.stderr
    assert "training_job_id=432100" in completed.stdout
    assert "postrun_job_id=432101" in completed.stdout

    lines = log_path.read_text(encoding="utf-8").splitlines()
    assert f"{expected_wrapper} --payload" in lines[0]
    assert "--exclusive --no-requeue" in lines[0]
    assert lines[1].removeprefix("ENV ").split("|")[6] == "example-allocation"
    assert "--dependency=afterok:432100" in lines[2]
    assert "--kill-on-invalid-dep=yes" in lines[2]
    assert "-t 01:00:00" in lines[2]
    assert "hpc_bash/submit_denoising_openproblems_benchmark.slurm" in lines[2]
    postrun_env = lines[3].removeprefix("ENV ").split("|")
    assert postrun_env[2:4] == ["pbmc,tabula", "0"]
    assert postrun_env[4].endswith("/denoising_frozen_resources")
    assert postrun_env[5] == ""
    assert postrun_env[6] == "example-allocation"


def test_submitter_rejects_smoke_before_sbatch(tmp_path: Path):
    payload = _payload(tmp_path, purpose="smoke")
    bin_dir, log_path = _fake_sbatch(tmp_path)
    env = os.environ.copy()
    env.update(
        {
            "PATH": f"{bin_dir}:{env['PATH']}",
            "FAKE_SBATCH_COUNT": str(tmp_path / "sbatch.count"),
            "FAKE_SBATCH_LOG": str(log_path),
        }
    )
    completed = subprocess.run(
        ["bash", str(SUBMITTER), "--payload", str(payload)],
        cwd=ROOT,
        env=env,
        text=True,
        capture_output=True,
        check=False,
    )
    assert completed.returncode == 2
    assert "limited to full runs" in completed.stderr
    assert not log_path.exists()


@pytest.mark.parametrize("model_id", ["unknown_model", "gpt_oss_120b"])
def test_submitter_rejects_unsupported_model_before_sbatch(tmp_path: Path, model_id: str):
    payload = _payload(tmp_path, model_id=model_id)
    bin_dir, log_path = _fake_sbatch(tmp_path)
    env = os.environ.copy()
    env.update(
        {
            "PATH": f"{bin_dir}:{env['PATH']}",
            "FAKE_SBATCH_COUNT": str(tmp_path / "sbatch.count"),
            "FAKE_SBATCH_LOG": str(log_path),
        }
    )
    completed = subprocess.run(
        ["bash", str(SUBMITTER), "--payload", str(payload)],
        cwd=ROOT,
        env=env,
        text=True,
        capture_output=True,
        check=False,
    )
    assert completed.returncode == 2
    assert "unsupported denoising model_id" in completed.stderr
    assert not log_path.exists()


@pytest.mark.parametrize("runtime", [None, "0", "true"])
def test_submitter_rejects_legacy_qwen3_payload_before_either_job(tmp_path: Path, runtime):
    payload = _payload(tmp_path, bridge060_runtime=runtime)
    original_payload = payload.read_bytes()
    bin_dir, log_path = _fake_sbatch(tmp_path)
    env = {
        **os.environ,
        "PATH": f"{bin_dir}:{os.environ['PATH']}",
        "FAKE_SBATCH_COUNT": str(tmp_path / "sbatch.count"),
        "FAKE_SBATCH_LOG": str(log_path),
        "TT_BRIDGE060_RUNTIME": "1",
    }
    completed = subprocess.run(
        ["bash", str(SUBMITTER), "--payload", str(payload)],
        cwd=ROOT, env=env, text=True, capture_output=True, check=False,
    )
    assert completed.returncode == 2
    assert "legacy Qwen3 runtime payloads are retired" in completed.stderr
    assert not log_path.exists()
    assert not (tmp_path / "sbatch.count").exists()
    assert payload.read_bytes() == original_payload
