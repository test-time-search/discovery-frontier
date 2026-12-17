"""Check optional site module initialization in a batch-like Bash process."""
import os
from pathlib import Path
import subprocess

ROOT = Path(__file__).resolve().parents[1]
HELPER = ROOT / "scripts/config/site_modules.sh"


def run(env):
    return subprocess.run(["bash", "-c", 'set -eu; source "$1"; echo "ready:$SLURM_CONF"', "test", str(HELPER)],
                          env={"PATH": os.environ["PATH"], "SLURM_CONF": "/scheduler/etc/slurm.conf", **env},
                          capture_output=True, text=True)


def test_preloaded_toolchain_needs_no_module_command():
    result = run({})
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == "ready:/scheduler/etc/slurm.conf"


def test_site_initialization_loads_requested_modules(tmp_path):
    init = tmp_path / "module init"
    init.write_text(': "$FPATH"\nmodule() { printf "<%s>\\n" "$@"; }\n')
    result = run({"DISCOVERY_MODULE_INIT": str(init), "DISCOVERY_MODULES": "CUDA/12.9.1 GCC/13 GMP/6"})
    assert result.returncode == 0, result.stderr
    assert result.stdout.splitlines() == ["<load>", "<CUDA/12.9.1>", "<GCC/13>", "<GMP/6>", "ready:/scheduler/etc/slurm.conf"]


def test_missing_requested_module_init_fails_closed(tmp_path):
    result = run({"DISCOVERY_MODULE_INIT": str(tmp_path / "absent")})
    assert result.returncode == 2
    assert "cannot read DISCOVERY_MODULE_INIT" in result.stderr


def test_initialization_preserves_caller_nounset_and_reports_failure(tmp_path):
    init = tmp_path / "init.sh"
    for exit_code in (0, 1):
        init.write_text(f': "$UNSET_BY_CALLER"\nreturn {exit_code}\n')
        for flag in ("+u", "-u"):
            result = subprocess.run(
                ["bash", "-c", 'set "$1"; source "$2"; status=$?; echo "$status $-"', "test", flag, str(HELPER)],
                env={"PATH": os.environ["PATH"], "DISCOVERY_MODULE_INIT": str(init)},
                capture_output=True, text=True, check=True,
            )
            status, flags = result.stdout.split()
            assert status == ("2" if exit_code else "0")
            assert ("u" in flags) == (flag == "-u")
