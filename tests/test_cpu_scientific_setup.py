"""Managed CPU dependency discovery and narrow setup orchestration checks."""
import os
from pathlib import Path
import subprocess

import pytest

from scripts.config import cpu_backend_runtime as runtime

ROOT = Path(__file__).resolve().parents[1]


def packages(root):
    for name in ("cvxpy", "osqp", "clarabel", "scs"):
        package = root / name
        package.mkdir(parents=True)
        (package / "__init__.py").write_text("raise RuntimeError('do not import during discovery')\n")
    return root


def test_managed_path_requires_no_export(tmp_path, monkeypatch):
    monkeypatch.setenv("SCRATCH_BASE", str(tmp_path))
    monkeypatch.delenv("TT_CPU_SCIENTIFIC_DEPS", raising=False)
    target = packages(tmp_path / "deps/discovery-frontier/cpu-scientific")
    assert runtime.scientific_dependency_root() == str(target)


def test_explicit_override_wins_and_missing_override_does_not_fallback(tmp_path, monkeypatch):
    monkeypatch.setenv("SCRATCH_BASE", str(tmp_path))
    packages(runtime.default_scientific_dependency_root())
    override = packages(tmp_path / "custom")
    monkeypatch.setenv("TT_CPU_SCIENTIFIC_DEPS", str(override))
    assert runtime.scientific_dependency_root() == str(override)
    monkeypatch.setenv("TT_CPU_SCIENTIFIC_DEPS", str(tmp_path / "missing"))
    with pytest.raises(RuntimeError, match="existing absolute"):
        runtime.scientific_dependency_root()


def test_incomplete_managed_directory_is_actionable(tmp_path, monkeypatch):
    monkeypatch.setenv("SCRATCH_BASE", str(tmp_path))
    monkeypatch.delenv("TT_CPU_SCIENTIFIC_DEPS", raising=False)
    runtime.default_scientific_dependency_root().mkdir(parents=True)
    with pytest.raises(RuntimeError, match="setup_cpu_scientific.sh"):
        runtime.scientific_dependency_root()


@pytest.mark.parametrize("maintenance", [None, "BRIDGE060_TMS_ONLY", "BRIDGE060_APEX_ONLY"])
def test_one_click_chains_existing_scripts_and_respects_package_only_modes(tmp_path, maintenance):
    scripts = tmp_path / "scripts"
    scripts.mkdir()
    (scripts / "setup_environment.sh").write_bytes((ROOT / "scripts/setup_environment.sh").read_bytes())
    for relative in ("scripts/setup_cache_paths.sh", "scripts/config/site_env.sh", "slime/utils/discovery_site.py"):
        target = tmp_path / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes((ROOT / relative).read_bytes())
    for name in ("slime_bridge_060", "ahc", "denoising"):
        (scripts / f"setup_{name}_env.sh").write_text(
            'set -eu\n'
            '[[ "$UV_CACHE_DIR" == "$SCRATCH_BASE/.cache/uv" && -d "$TMPDIR" ]]\n'
            '[[ "$TMPDIR" == "$SCRATCH_BASE/tmp/setup-manual" && -z "${PYTHONPATH:-}" ]]\n'
            f"echo called_{name}\n"
        )
    env = {"PATH": os.environ["PATH"], "HOME": str(tmp_path / "home"),
           "SCRATCH_BASE": str(tmp_path / "scratch"), "PYTHONPATH": "/foreign"}
    if maintenance:
        env[maintenance] = "1"
    result = subprocess.run(["bash", str(scripts / "setup_environment.sh")],
                            env=env, check=True, capture_output=True, text=True)
    calls = [line for line in result.stdout.splitlines() if line.startswith("called_")]
    assert calls == (["called_slime_bridge_060"] if maintenance else
                     ["called_slime_bridge_060", "called_ahc", "called_denoising"])


def test_setup_preserves_the_training_stack():
    source = (ROOT / "scripts/setup_cpu_scientific.sh").read_text()
    assert "--no-deps" in source and "--only-binary=:all:" in source
    assert source.index('if [[ -e "${TARGET}" ]]') < source.index("-m pip install")
    bridge = (ROOT / "scripts/setup_slime_bridge_060_env.sh").read_text()
    assert 'update --component apex --ready-marker "${READY_MARKER_TMP}"' in bridge
    assert 'scripts/setup_cpu_scientific.sh' in bridge
    slurm = (ROOT / "hpc_bash/setup_slime_bridge_060.slurm").read_text()
    assert 'scripts/setup_environment.sh' in slurm


@pytest.mark.parametrize("existing,check_fails", [(False, False), (True, False), (True, True), (False, True)])
def test_install_or_reuse_without_touching_existing_packages(tmp_path, existing, check_fails):
    # Exercise the real shell control flow without downloading/installing packages.
    calls = tmp_path / "calls"
    interpreter = tmp_path / "mock-python"
    interpreter.write_text('''#!/bin/bash
set -eu
if [[ "$1" = -m ]]; then
  echo install >> "$TEST_CALLS"
  [[ "$2" = pip && "$3" = install && "$4" = --target ]]
  touch "$5/package"
else
  echo check >> "$TEST_CALLS"
  [[ "$TEST_FAIL_CHECK" = 0 ]]
fi
''')
    interpreter.chmod(0o755)
    target = tmp_path / "dependencies with spaces" / "cpu-scientific"
    if existing:
        target.mkdir(parents=True)
        (target / "package").write_text("unchanged")
    env = {**os.environ, "PYTHON_BIN": str(interpreter),
           "TT_CPU_SCIENTIFIC_DEPS": str(target), "TEST_CALLS": str(calls),
           "TEST_FAIL_CHECK": str(int(check_fails))}
    result = subprocess.run(["bash", str(ROOT / "scripts/setup_cpu_scientific.sh")],
                            env=env, capture_output=True, text=True)
    assert (result.returncode != 0) == check_fails
    assert calls.read_text().splitlines() == (["check"] if existing else ["install", "check"])
    if existing:
        assert (target / "package").read_text() == "unchanged"
    else:
        assert target.exists() != check_fails
    assert not list(target.parent.glob("cpu-scientific.install.*"))


@pytest.mark.parametrize("script", ["scripts/setup_cpu_scientific.sh", "scripts/setup_environment.sh",
                                   "scripts/setup_cache_paths.sh",
                                   "scripts/setup_slime_bridge_060_env.sh",
                                   "hpc_bash/setup_slime_bridge_060.slurm"])
def test_shell_syntax(script):
    subprocess.run(["bash", "-n", str(ROOT / script)], check=True)
