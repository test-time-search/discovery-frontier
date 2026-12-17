"""Exercise the real common-wrapper handoff without environment setup or GPUs."""

from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess

import pytest


ROOT = Path(__file__).resolve().parents[1]
COMMON = ROOT / "hpc_bash/submit_tt.slurm"


def checkout(root: Path) -> Path:
    # Retain real admission, handoff, and project selection. Omit module loading,
    # .bashrc, and training; the token helper is a local reporting stub.
    source = COMMON.read_text()
    admission = source.split("# Cluster module stack", 1)[0]
    project = source.split("# Project paths", 1)[1].split("# Python environment", 1)[0]
    wrapper = root / "hpc_bash/submit_tt.slurm"
    wrapper.parent.mkdir(parents=True)
    wrapper.write_text(admission + "\n# Project paths" + project + "\nexit 0\n")
    for relative in ("train.py", "tools/tt_launch/__main__.py"):
        path = root / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("")
    helper = root / "scripts/config/load_token_env.sh"
    helper.parent.mkdir(parents=True)
    helper.write_text(
        'printf "BOOTSTRAP_ROOT=%s\\n" "$PROJECT_DIR"\n'
        'load_token_env_file() { printf "TOKEN_PATH=%s\\n" "$1"; }\n'
    )
    for relative in ("scripts/config/site_env.sh", "slime/utils/discovery_site.py"):
        target = root / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes((ROOT / relative).read_bytes())
    return wrapper


def launch(tmp_path: Path, wrapper: Path, root_value, *, submit_dir: Path):
    payload = tmp_path / "execution_payload.json"
    original = json.dumps({
        "repo_root_realpath": root_value,
        "model": {"model_id": "qwen3_8b"},
        "base_job_env": {"TT_BRIDGE060_RUNTIME": "1"},
    })
    payload.write_text(original)
    result = subprocess.run(
        ["bash", str(wrapper), "--payload", str(payload)],
        cwd=tmp_path,
        env={"PATH": os.environ["PATH"], "USER": "test-user",
             "SLURM_SUBMIT_DIR": str(submit_dir),
             "TT_BRIDGE060_SUBMIT_SHIM": "1"},
        capture_output=True, text=True, timeout=10,
    )
    assert payload.read_text() == original
    return result


def test_old_submit_directory_hands_off_once_to_payload_checkout(tmp_path):
    old_root, new_root = tmp_path / "old checkout", tmp_path / "new checkout"
    old_wrapper = checkout(old_root)
    checkout(new_root)
    result = launch(tmp_path, old_wrapper, str(new_root), submit_dir=old_root)
    assert result.returncode == 0, result.stderr
    assert result.stdout.splitlines() == [
        f"BOOTSTRAP_ROOT={new_root}", f"TOKEN_PATH={new_root}/.env",
    ]
    assert not (old_root / "logs").exists()


def test_same_checkout_ignores_old_submit_directory_without_recursion(tmp_path):
    root = tmp_path / "current"
    wrapper = checkout(root)
    result = launch(tmp_path, wrapper, str(root), submit_dir=tmp_path / "retired")
    assert result.returncode == 0, result.stderr
    assert result.stdout.splitlines() == [
        f"BOOTSTRAP_ROOT={root}", f"TOKEN_PATH={root}/.env",
    ]
    assert "+ exec bash " not in result.stderr


@pytest.mark.parametrize("root_value", [None, "relative", "", 7, "/invalid\nroot"])
def test_invalid_payload_root_fails_before_bootstrap(tmp_path, root_value):
    root = tmp_path / "current"
    result = launch(tmp_path, checkout(root), root_value, submit_dir=root)
    assert result.returncode != 0
    assert "repo_root_realpath must be an absolute directory" in result.stderr
    assert "BOOTSTRAP_ROOT" not in result.stdout


@pytest.mark.parametrize("missing", ["hpc_bash/submit_tt.slurm", "train.py",
                                     "tools/tt_launch/__main__.py", "scripts/config/load_token_env.sh"])
def test_incomplete_target_checkout_fails_before_handoff(tmp_path, missing):
    old_root, new_root = tmp_path / "old", tmp_path / "new"
    old_wrapper = checkout(old_root)
    checkout(new_root)
    (new_root / missing).unlink()
    result = launch(tmp_path, old_wrapper, str(new_root), submit_dir=old_root)
    assert result.returncode != 0
    assert "missing a local required file" in result.stderr
    assert missing in result.stderr
    assert "BOOTSTRAP_ROOT" not in result.stdout


def test_target_wrapper_cannot_loop_back_to_old_checkout(tmp_path):
    old_root, new_root = tmp_path / "old", tmp_path / "new"
    old_wrapper = checkout(old_root)
    new_wrapper = checkout(new_root)
    new_wrapper.unlink()
    new_wrapper.symlink_to(old_wrapper)
    result = launch(tmp_path, old_wrapper, str(new_root), submit_dir=old_root)
    assert result.returncode != 0
    assert "missing a local required file" in result.stderr
    assert "BOOTSTRAP_ROOT" not in result.stdout


@pytest.mark.parametrize("model,wrapper_name", [
    ("qwen3_8b", "submit_tt_qwen3.slurm"),
    ("qwen38_27b", "submit_tt_qwen38.slurm"),
])
@pytest.mark.parametrize("spooled_copy", [False, True])
def test_model_shim_uses_payload_checkout_when_submitted_from_home(
    tmp_path, model, wrapper_name, spooled_copy,
):
    project = tmp_path / "scratch checkout"
    checkout(project)
    scratch = tmp_path / "scratch user"
    deps = scratch / "deps/discovery-frontier"
    (deps / "Megatron-Bridge/3rdparty/Megatron-LM").mkdir(parents=True)
    (deps / "preflight-environment-ready.json").write_text("{}")
    (deps / "environment.lock").write_text("")
    payload = tmp_path / "payload.json"
    original = json.dumps({
        "model": {"model_id": model},
        "base_job_env": {"TT_BRIDGE060_RUNTIME": "1"},
        "repo_root_realpath": str(project),
    })
    payload.write_text(original)
    wrapper = ROOT / "hpc_bash" / wrapper_name
    if spooled_copy:
        copy = tmp_path / "slurm_script"
        copy.write_text(wrapper.read_text())
        wrapper = copy
    home = tmp_path / "submit-home"
    home.mkdir()
    result = subprocess.run(
        ["bash", str(wrapper), "--payload", str(payload)],
        cwd=home,
        env={"PATH": os.environ["PATH"], "USER": "test-user",
             "SCRATCH_BASE": str(scratch), "SLURM_SUBMIT_DIR": str(home)},
        capture_output=True, text=True, timeout=10,
    )
    assert result.returncode == 0, result.stderr
    assert result.stdout.splitlines() == [
        f"BOOTSTRAP_ROOT={project}", f"TOKEN_PATH={project}/.env",
    ]
    assert payload.read_text() == original
    assert not (home / "hpc_bash").exists()
