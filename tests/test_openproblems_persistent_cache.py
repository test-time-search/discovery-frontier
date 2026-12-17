"""Patch-only subprocess checks; no installed OpenProblems or datasets needed."""
from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess
import sys

import pytest


ROOT = Path(__file__).resolve().parents[1]
API_PATCH = ROOT / "openevolve_adapted/examples/denoising/requirements/openproblems_api_fix.patch"
CACHE_PATCH = ROOT / "scripts/patches/openproblems_persistent_cache.patch"
# Exact v1.0.0 cache module before the existing repository API patch.
UPSTREAM = '''import atexit
import logging
import os
import shutil
import tempfile

log = logging.getLogger("openproblems")


def _make_tempdir():
    tempdir = os.path.join(tempfile.gettempdir(), "openproblems_cache")
    try:
        os.mkdir(tempdir)
        log.debug("Created data cache directory")
    except OSError:
        log.debug("Data cache directory exists")
    return tempdir


TEMPDIR = _make_tempdir()


def _cleanup():
    if os.path.isdir(TEMPDIR):
        try:
            shutil.rmtree(TEMPDIR)
            log.debug("Removed data cache directory")
        except FileNotFoundError:
            log.debug("Data cache directory does not exist, cannot remove")
        except PermissionError:
            log.debug("Missing permissions to remove data cache directory")


atexit.register(_cleanup)


def no_cleanup():
    """Don't delete temporary data files on exit."""
    atexit.unregister(_cleanup)
'''


def patched_module(tmp_path: Path, *, persistent_patch: bool = True) -> Path:
    repository = tmp_path / "openproblems-source"
    module = repository / "openproblems/data/__init__.py"
    module.parent.mkdir(parents=True)
    module.write_text(UPSTREAM)
    subprocess.run(["git", "init", "-q", str(repository)], check=True, timeout=10)
    # Apply the real API patch's cache hunk first, not a hand-written substitute.
    subprocess.run(["git", "-C", str(repository), "apply", "--include=openproblems/data/__init__.py",
                    str(API_PATCH)], check=True, capture_output=True, text=True, timeout=10)
    if persistent_patch:
        for arguments in (("--check",), ()):
            subprocess.run(["git", "-C", str(repository), "apply", *arguments, str(CACHE_PATCH)],
                           check=True, capture_output=True, text=True, timeout=10)
    return module


def import_and_exit(module: Path, tmp_path: Path, *, explicit: str | None,
                    no_cleanup: bool = False, remove_env_after_import: bool = False) -> Path:
    temporary = tmp_path / "process-tmp"
    temporary.mkdir()
    environment = os.environ.copy()
    environment.pop("OPENPROBLEMS_CACHE_DIR", None)
    if explicit is not None:
        environment["OPENPROBLEMS_CACHE_DIR"] = explicit
    environment.update({"TMPDIR": str(temporary), "TEMP": str(temporary), "TMP": str(temporary),
                        "PYTHONDONTWRITEBYTECODE": "1"})
    script = (
        "import json, os, pathlib, runpy, sys\n"
        "module = runpy.run_path(sys.argv[1])\n"
        "cache = pathlib.Path(module['TEMPDIR'])\n"
        "(cache / 'candidate-cache-entry').write_text('preserve these bytes')\n"
        "if sys.argv[2] == '1':\n"
        "    module['no_cleanup']()\n"
        "    module['no_cleanup']()\n"
        "if sys.argv[3] == '1':\n"
        "    os.environ.pop('OPENPROBLEMS_CACHE_DIR', None)\n"
        "print(json.dumps(str(cache)))\n"
    )
    completed = subprocess.run([sys.executable, "-c", script, str(module), str(int(no_cleanup)),
                                str(int(remove_env_after_import))],
                               env=environment, check=True, capture_output=True, text=True, timeout=10)
    return Path(json.loads(completed.stdout))


def test_api_patch_alone_reproduces_explicit_shared_cache_deletion(tmp_path):
    module = patched_module(tmp_path, persistent_patch=False)
    explicit = tmp_path / "shared-cache"
    cache = import_and_exit(module, tmp_path, explicit=str(explicit))
    assert cache == explicit
    assert not cache.exists()


@pytest.mark.parametrize("no_cleanup,remove_env", [(False, False), (True, False), (False, True)])
def test_explicit_cache_survives_process_exit(tmp_path, no_cleanup, remove_env):
    module = patched_module(tmp_path)
    explicit = tmp_path / "shared-cache"
    explicit.mkdir()
    (explicit / "preexisting-data").write_bytes(b"existing dataset")
    cache = import_and_exit(module, tmp_path, explicit=str(explicit), no_cleanup=no_cleanup,
                            remove_env_after_import=remove_env)
    assert cache == explicit
    assert (cache / "preexisting-data").read_bytes() == b"existing dataset"
    assert (cache / "candidate-cache-entry").read_text() == "preserve these bytes"


@pytest.mark.parametrize("explicit", [None, ""])
def test_default_temporary_cache_is_still_deleted(tmp_path, explicit):
    module = patched_module(tmp_path)
    cache = import_and_exit(module, tmp_path, explicit=explicit)
    assert cache == tmp_path / "process-tmp/openproblems_cache"
    assert not cache.exists()


def test_no_cleanup_still_preserves_default_temporary_cache(tmp_path):
    module = patched_module(tmp_path)
    cache = import_and_exit(module, tmp_path, explicit=None, no_cleanup=True)
    assert (cache / "candidate-cache-entry").is_file()


def test_setup_applies_companion_after_api_patch_before_import_check():
    setup = (ROOT / "scripts/setup_denoising_env.sh").read_text()
    api_position = setup.index('apply "${REPO_ROOT}/openevolve_adapted/examples/denoising/requirements/openproblems_api_fix.patch"')
    cache_position = setup.index('apply "${REPO_ROOT}/scripts/patches/openproblems_persistent_cache.patch"')
    check_position = setup.index('"${REPO_ROOT}/scripts/check_denoising_env.py"')
    assert api_position < cache_position < check_position
