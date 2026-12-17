"""Exercise formal wrapper admission without modules, GPUs, or a Slurm job."""

from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess

import pytest


ROOT = Path(__file__).resolve().parents[1]
COMMON = ROOT / "hpc_bash/submit_tt.slurm"
QWEN3 = ROOT / "hpc_bash/submit_tt_qwen3.slurm"
QWEN38 = ROOT / "hpc_bash/submit_tt_qwen38.slurm"


@pytest.mark.parametrize("wrapper", [COMMON, QWEN3, QWEN38])
def test_formal_wrappers_default_to_exclusive_224_cpu_nodes(wrapper):
    lines = wrapper.read_text().splitlines()
    assert "#SBATCH --cpus-per-task=224" in lines
    assert "#SBATCH --exclusive" in lines
    subprocess.run(["bash", "-n", str(wrapper)], check=True)


def test_formal_qwen3_wrapper_keeps_the_previous_full_run_walltime():
    for path in (COMMON, QWEN3):
        assert "#SBATCH -t 48:00:00" in path.read_text().splitlines()


def _admit(tmp_path, *, model, runtime, wrapper=COMMON, shim=True):
    payload = {"model": {"model_id": model}, "base_job_env": {},
               "repo_root_realpath": str(ROOT)}
    if runtime is not None:
        payload["base_job_env"]["TT_BRIDGE060_RUNTIME"] = runtime
    path = tmp_path / "payload.json"
    original = json.dumps(payload)
    path.write_text(original)
    source = wrapper.read_text()
    if wrapper == COMMON:
        script = source.split('source "${PAYLOAD_REPO_ROOT}/scripts/config/site_modules.sh"', 1)[0]
        script += '\nprintf "ADMITTED:%s:%s\\n" "$SLIME_ENV_NAME" "$SCRATCH_BASE"\n'
    else:
        script = source.split('export TT_BRIDGE060_SUBMIT_SHIM=', 1)[0]
        script += '\nprintf "ADMITTED\\n"\n'
    env = {
        "PATH": os.environ["PATH"],
        "USER": "test-user",
        "SLURM_SUBMIT_DIR": str(ROOT),
        "SCRATCH_BASE": str(tmp_path / "scratch"),
    }
    if shim:
        env.update(
            TT_QWEN38_SUBMIT_SHIM="1" if model == "qwen38_27b" else "",
            TT_BRIDGE060_SUBMIT_SHIM="1" if model == "qwen3_8b" else "",
            SLIME_ENV_NAME="research-env",
        )
    result = subprocess.run(
        ["bash", "-c", script, str(wrapper), "--payload", str(path)],
        env=env,
        text=True,
        capture_output=True,
        timeout=10,
    )
    assert path.read_text() == original, "admission must never rewrite a frozen payload"
    return result


@pytest.mark.parametrize("wrapper", [COMMON, QWEN3])
@pytest.mark.parametrize("runtime", [None, "0", "true", 1])
def test_legacy_qwen3_payload_is_rejected_before_bootstrap(tmp_path, wrapper, runtime):
    result = _admit(tmp_path, model="qwen3_8b", runtime=runtime, wrapper=wrapper)
    assert result.returncode != 0
    assert "legacy Qwen3 runtime payloads are retired" in result.stderr
    assert "ADMITTED" not in result.stdout


@pytest.mark.parametrize("model,runtime", [("qwen3_8b", "1"), ("qwen38_27b", None)])
def test_formal_models_select_configured_environment_and_scratch(tmp_path, model, runtime):
    result = _admit(tmp_path, model=model, runtime=runtime)
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == f"ADMITTED:research-env:{tmp_path / 'scratch'}"


def test_qwen3_bridge_wrapper_accepts_only_its_frozen_runtime(tmp_path):
    result = _admit(tmp_path, model="qwen3_8b", runtime="1", wrapper=QWEN3)
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == "ADMITTED"


@pytest.mark.parametrize("model,runtime", [("qwen3_8b", "1"), ("qwen38_27b", None)])
def test_common_bootstrap_requires_model_shim(tmp_path, model, runtime):
    result = _admit(tmp_path, model=model, runtime=runtime, shim=False)
    assert result.returncode != 0
    assert "ADMITTED" not in result.stdout
    assert "submit_tt_qwen" in result.stderr


def test_common_bootstrap_rejects_other_models(tmp_path):
    result = _admit(tmp_path, model="gpt_oss_120b", runtime="1")
    assert result.returncode != 0
    assert "only supports qwen3_8b and qwen38_27b" in result.stderr


def test_qwen3_wrapper_rejects_qwen38(tmp_path):
    result = _admit(tmp_path, model="qwen38_27b", runtime=None, wrapper=QWEN3)
    assert result.returncode != 0
    assert "Qwen3-8B submit wrapper rejects other models" in result.stderr
