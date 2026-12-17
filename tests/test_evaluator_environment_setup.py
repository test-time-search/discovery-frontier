"""Exercise the real evaluator installers without downloading GPU dependencies."""

import os
from pathlib import Path
import shutil
import subprocess
import sys

import pytest


ROOT = Path(__file__).resolve().parents[1]
OPENPROBLEMS_COMMIT = "f54e8e985e1391807c60741dbee99c85762fbd45"


def executable(path, body):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("#!/bin/bash\nset -eu\n" + body)
    path.chmod(0o755)


@pytest.fixture
def site(tmp_path):
    # Record every installer call. Only the probe is allowed on a second run.
    tools = tmp_path / "bin"
    executable(tools / "uv", """
echo "uv $*" >> "$LOG"
if [[ "$1" == venv ]]; then
  mkdir "$2/bin"
  cp "$MOCK_PYTHON" "$2/bin/python"
fi
""")
    executable(tools / "git", """
echo "git $*" >> "$LOG"
if [[ "$1" == clone ]]; then
  mkdir -p "${!#}"
elif [[ "$3" == rev-parse ]]; then
  echo "$UPSTREAM"
fi
""")
    executable(tools / "evaluator", """
[[ "$1" == -I && "$2" == -B ]]
if [[ "$3" == -c ]]; then
  exit "${BOOTSTRAP_STATUS:-0}"
fi
cat > "$PROBE"
exit "${PROBE_STATUS:-0}"
""")
    return {
        "PATH": f"{tools}:{os.environ['PATH']}",
        "HOME": str(tmp_path),
        "DISCOVERY_DATA_ROOT": str(tmp_path / "data"),
        "DEPS_ROOT": str(tmp_path / "deps"),
        "UPSTREAM": OPENPROBLEMS_COMMIT,
        "LOG": str(tmp_path / "calls"),
        "PROBE": str(tmp_path / "probe"),
        "MOCK_PYTHON": str(tools / "evaluator"),
    }


def setup(task, site, **overrides):
    return subprocess.run(
        ["bash", str(ROOT / f"scripts/setup_{task}_env.sh")],
        env={**site, **overrides}, capture_output=True, text=True, timeout=20,
    )


@pytest.mark.parametrize("task", ["ahc", "denoising"])
def test_fresh_install_then_reuse_and_fail_closed(task, site, tmp_path):
    if task == "denoising":
        for key in ("SAVE_PATH", "DENOISING_ENV_DIR", "OPENPROBLEMS_SRC_DIR"):
            site[key] = str(tmp_path / "stale" / key)
    result = setup(task, site)
    assert result.returncode == 0, result.stderr
    python = Path(site["DISCOVERY_DATA_ROOT"]) / f"{task}_py311/bin/python"
    log = Path(site["LOG"])
    calls = log.read_text()
    assert calls.count("uv venv") == 1
    assert "uv pip install" in calls
    for line in calls.splitlines():
        if line.startswith("uv pip install"):
            assert f"--python {python} " in line
    if task == "denoising":
        source = Path(site["DEPS_ROOT"]) / "openproblems"
        assert f" -e {source}\n" in calls
        assert not (tmp_path / "stale").exists()
        task_dir = ROOT / "openevolve_adapted/examples/denoising"
        upstream = (task_dir / "requirements/requirements-denoising.txt").read_text().splitlines()
        supplement = (task_dir / "requirements.txt").read_text().splitlines()
        for requirement in supplement:
            if requirement.startswith("git+"):
                assert requirement in calls and len(requirement.split("@")[-1]) == 40
            elif requirement and not requirement.startswith("#"):
                assert requirement in upstream
        for requirement in upstream:
            if requirement and not requirement.startswith("#") and "==" not in requirement:
                assert f" {requirement}==" in calls
        assert calls.count(" apply ") == 2
        assert "reset" not in calls

    probe = Path(site["PROBE"])
    assert "sys.version_info" in probe.read_text()
    probe.unlink()
    result = setup(task, site)
    assert result.returncode == 0, result.stderr
    assert probe.exists()
    assert setup(task, site, PROBE_STATUS="3").returncode == 3
    assert log.read_text() == calls


@pytest.mark.parametrize("task", ["ahc", "denoising"])
def test_incomplete_environment_is_never_recreated(task, site):
    directory = Path(site["DISCOVERY_DATA_ROOT"]) / f"{task}_py311"
    directory.mkdir(parents=True)
    (directory / "local").write_text("user data")
    assert setup(task, site).returncode != 0
    assert (directory / "local").read_text() == "user data"
    assert not Path(site["LOG"]).exists()


@pytest.mark.parametrize("task", ["ahc", "denoising"])
def test_wrong_bootstrap_python_stops_before_install(task, site):
    assert setup(task, site, BOOTSTRAP_STATUS="5").returncode == 5
    assert "pip install" not in Path(site["LOG"]).read_text()


def test_checkout_is_not_repurposed_for_new_environment(site):
    source = Path(site["DEPS_ROOT"]) / "openproblems"
    (source / ".git").mkdir(parents=True)
    (source / "file").write_text("uncommitted work")
    result = setup("denoising", site)
    assert result.returncode != 0 and str(source) in result.stderr
    assert (source / "file").read_text() == "uncommitted work"
    assert not Path(site["LOG"]).exists()
    assert not Path(site["DISCOVERY_DATA_ROOT"]).exists()


def test_wrong_upstream_tag_stops_before_applying_patches(site):
    result = setup("denoising", site, UPSTREAM="c" * 40)
    assert result.returncode != 0 and "commit" in result.stderr
    calls = Path(site["LOG"]).read_text()
    assert " apply " not in calls and " -e " not in calls


def test_existing_denoising_is_verified_before_import(site, tmp_path):
    # A real interpreter exercises the Python probe. If 3.11 is unavailable,
    # verification must stop even earlier at the version check.
    python = shutil.which("python3.11") or sys.executable
    selected = Path(site["DISCOVERY_DATA_ROOT"]) / "denoising_py311/bin/python"
    executable(selected, """exec "$REAL_PYTHON" -I -B -c '
import os, sys
sys.path.insert(0, os.environ["TEST_PACKAGES"])
exec(sys.stdin.read())
' "$4"
""")
    package = tmp_path / "openproblems"
    package.mkdir()
    (package / "__init__.py").write_text('raise RuntimeError("unexpected import")')
    result = setup("denoising", site, REAL_PYTHON=python, TEST_PACKAGES=str(tmp_path))
    assert result.returncode != 0
    if shutil.which("python3.11") or sys.version_info[:2] == (3, 11):
        assert "Expected patched OpenProblems" in result.stderr
    else:
        assert "requires Python 3.11" in result.stderr
    assert not Path(site["LOG"]).exists()
    assert not (package / "__pycache__").exists()
