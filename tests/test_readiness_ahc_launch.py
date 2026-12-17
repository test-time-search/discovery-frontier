"""AHC's separate evaluator must not join either Bridge060 training Ray cluster."""

import os
from pathlib import Path
import subprocess

import pytest

from scripts.probe_ahc_env import PROBE_PROGRAMS
from tools.tt_launch import core


ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.parametrize("problem", ["ahc039", "ahc058"])
@pytest.mark.parametrize("model,runtime,expected", [
    ("qwen38_27b", False, "local"),
    ("qwen3_8b", True, "local"),
    ("qwen3_8b", False, "local"),
])
def test_independent_ahc_mode_for_each_backend(monkeypatch, problem, model, runtime, expected):
    monkeypatch.setattr(core, "repository_revision", lambda root: "a" * 40)
    overrides = {"TT_BRIDGE060_RUNTIME": "1"} if runtime else {}
    _, payload = core.build_launch_artifacts(
        config=ROOT / "configs/ahc" / model / f"{problem}.yaml",
        method=ROOT / "configs/methods/dft.yaml", purpose="full", run_label="repReady",
        launch_run_id="00000000-0000-4000-8000-000000000003",
        run_timestamp_utc="20250101T0000Z", overrides=overrides,
        source_env={"USER": "tester", "PATH": os.environ["PATH"]},
    )
    assert payload["base_job_env"].get("AHC_EXECUTION_MODE") == expected
    argv = payload["train_argv"]
    program = PROBE_PROGRAMS[problem]
    assert program.name == f"initial_program_{problem}.cpp"
    assert core._arg_values(argv, "--evolving-gym-initial-program") == [str(program)]
    assert core._arg_values(argv, "--rollout-batch-size") == ["8"]
    assert core._arg_values(argv, "--n-samples-per-prompt") == ["64"]
    phase1 = "40000" if model == "qwen38_27b" else ("25000" if problem == "ahc058" else "22000")
    assert core._arg_values(argv, "--tt-phase1-max-tokens") == [phase1]


def test_ahc_compiler_modules_can_be_selected_by_site():
    wrapper = (ROOT / "hpc_bash/submit_tt.slurm").read_text()
    assert "scripts/config/site_modules.sh" in wrapper
    script = 'module() { printf "%s\\n" "$*"; }; source "$1"'
    result = subprocess.run(["bash", "-ec", script, "test", str(ROOT / "scripts/config/site_modules.sh")],
                            capture_output=True, text=True, check=True,
                            env={**os.environ, "DISCOVERY_MODULES": "GCCcore/13.3.0 GMP/6.3.0"})
    assert result.stdout.strip() == "load GCCcore/13.3.0 GMP/6.3.0"


@pytest.mark.parametrize("via_cli", [False, True])
def test_ahc_payload_freezes_effective_paths(tmp_path, monkeypatch, via_cli):
    monkeypatch.setattr(core, "repository_revision", lambda root: "a" * 40)
    configured = {
        "AHC_PYTHON": str(tmp_path / "evaluator/bin/python"),
        "AHC_CACHE_DIR": str(tmp_path / "cache"),
        "AHC_GXX12_COMPILER": str(tmp_path / "toolchain/bin/g++"),
    }
    source = {"USER": "tester", "PATH": os.environ["PATH"], "DISCOVERY_DATA_ROOT": str(tmp_path / "site")}
    overrides = {"SAVE_PATH": str(tmp_path / "run-data")}
    if via_cli:
        source.update({key: "/different" for key in configured})
        overrides.update(configured)
    else:
        source.update(configured)
    _, payload = core.build_launch_artifacts(
        config=ROOT / "configs/ahc/qwen3_8b/ahc058.yaml",
        method=ROOT / "configs/methods/dft.yaml", purpose="full", run_label="repReady",
        launch_run_id="00000000-0000-4000-8000-000000000003",
        run_timestamp_utc="20250101T0000Z", overrides=overrides, source_env=source,
    )
    env = payload["base_job_env"]
    assert {key: env[key] for key in configured} == configured
    assert env["ALE_BENCH_CACHE"] == configured["AHC_CACHE_DIR"]
    assert env["SAVE_PATH"] == overrides["SAVE_PATH"]


def test_setup_validates_the_selected_interpreter_without_building_another(tmp_path):
    executable = tmp_path / "existing-python"
    marker = tmp_path / "invocation"
    executable.write_text('#!/bin/sh\ncat > "$PROBE_FILE"\n')
    executable.chmod(0o755)
    environment = tmp_path / "unused-environment"
    env = {**os.environ, "AHC_ENV_DIR": str(environment), "AHC_PYTHON": str(executable),
           "PROBE_FILE": str(marker)}
    subprocess.run(["bash", str(ROOT / "scripts/setup_ahc_env.sh")], env=env, check=True)
    assert "from openevolve_adapted.examples.ahc.lib.eval_task" in marker.read_text()
    assert not environment.exists()
    executable.unlink()
    result = subprocess.run(["bash", str(ROOT / "scripts/setup_ahc_env.sh")], env=env, capture_output=True)
    assert result.returncode != 0 and b"AHC_PYTHON" in result.stderr
    assert not environment.exists()
