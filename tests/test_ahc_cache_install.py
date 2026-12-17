import ctypes
import os
from pathlib import Path
import shutil
import subprocess

import pytest

from openevolve_adapted.examples.ahc.publish_cache import publish

INSTALLER = Path(__file__).resolve().parents[1] / "openevolve_adapted/examples/ahc/get_cache.sh"


def cache_tree(root):
    binary = root / "tester_binaries/ahc058_tester"
    binary.parent.mkdir(parents=True)
    binary.write_bytes(b"tester")
    binary.chmod(0o755)
    inputs = root / "public_inputs_150"
    inputs.mkdir()
    (inputs / "ahc058.json").write_bytes(b"cases")
    return root


def test_initial_install_reuse_and_repair(tmp_path):
    source = cache_tree(tmp_path / "verified")
    stage, target = tmp_path / "staging", tmp_path / "cache"
    shutil.copytree(source, stage)
    publish(stage, target)
    binary = target / "tester_binaries/ahc058_tester"
    before = binary.stat()
    shutil.copytree(source, stage)
    publish(stage, target)
    assert binary.stat().st_ino == before.st_ino
    binary.write_bytes(b"corrupt")
    publish(stage, target)
    assert binary.read_bytes() == b"tester"
    assert (stage / "tester_binaries/ahc058_tester").read_bytes() == b"corrupt"


def test_existing_cache_survives_unsupported_filesystem_and_unrelated_files(tmp_path, monkeypatch):
    target = cache_tree(tmp_path / "cache")
    stage = cache_tree(tmp_path / "staging")
    binary = target / "tester_binaries/ahc058_tester"
    binary.write_bytes(b"existing")
    monkeypatch.setattr(ctypes, "CDLL", lambda *args, **kwargs: object())
    with pytest.raises(OSError, match="exchange is unavailable"):
        publish(stage, target)
    additional = target / "user-data"
    additional.write_bytes(b"user")
    with pytest.raises(ValueError, match="unrelated entries"):
        publish(stage, target)
    assert binary.read_bytes() == b"existing"
    assert additional.read_bytes() == b"user"


def test_download_integrity_failure_leaves_the_current_cache_in_place(tmp_path):
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    curl = bin_dir / "curl"
    curl.write_text(
        "#!/bin/sh\n"
        "test \"$1 $2 $3 $4 $5\" = '--disable --proto =https --proto-redir =https' || exit 31\n"
        'while [ "$1" != "--output" ]; do shift; done\n'
        'echo invalid > "$2"\n'
    )
    curl.chmod(0o755)
    target = cache_tree(tmp_path / "cache")
    env = {**os.environ, "PATH": f"{bin_dir}:{os.environ['PATH']}", "AHC_CACHE_DIR": str(target)}
    result = subprocess.run(["bash", str(INSTALLER)], capture_output=True, text=True, env=env)
    assert result.returncode != 0 and "SHA-256 mismatch" in result.stderr
    assert (target / "tester_binaries/ahc058_tester").read_bytes() == b"tester"
    assert not list(tmp_path.glob(".ahc-cache.*"))
