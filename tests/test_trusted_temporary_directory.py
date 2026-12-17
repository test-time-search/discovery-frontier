"""Failure evidence must survive propagation, GC, and finalizer invocation."""
import errno
import gc
from pathlib import Path
import subprocess
import sys
import tempfile

import pytest

from openevolve.modular_utils.resource_containment import ResourceContainmentFatal
from openevolve.modular_utils.trusted_temporary_directory import TrustedTemporaryDirectory


@pytest.mark.parametrize("failure", [ResourceContainmentFatal("original", "original fatal"),
                                    OSError(errno.EIO, "original I/O failure")])
def test_exception_skips_cleanup_and_detaches_gc_and_exit_finalizer(tmp_path, monkeypatch, failure):
    owner = TrustedTemporaryDirectory(dir=tmp_path)
    directory, finalizer = Path(owner.name), owner._finalizer
    cleanup_calls = []

    def cleanup(owner):
        cleanup_calls.append(owner.name)
        raise OSError(errno.EIO, "secondary cleanup failure")

    monkeypatch.setattr(tempfile.TemporaryDirectory, "cleanup", cleanup)
    with pytest.raises(type(failure)) as caught:
        with owner:
            raise failure
    assert caught.value is failure
    assert cleanup_calls == [] and not finalizer.alive
    assert failure.diagnostics["retained_trusted_directories"] == [str(directory)]
    del owner
    gc.collect()
    finalizer()  # An atexit call of this finalizer must also be a no-op.
    assert directory.is_dir() and cleanup_calls == []


def test_successful_work_still_cleans_its_directory(tmp_path):
    with TrustedTemporaryDirectory(dir=tmp_path) as directory:
        path = Path(directory)
        (path / "result.json").write_text("{}")
    assert not path.exists()


def test_failed_normal_cleanup_keeps_its_path_without_a_second_finalizer_attempt(tmp_path, monkeypatch):
    owner = TrustedTemporaryDirectory(dir=tmp_path)
    failure = OSError(errno.EIO, "cleanup failed")

    def cleanup(owner):
        raise failure

    monkeypatch.setattr(tempfile.TemporaryDirectory, "cleanup", cleanup)
    with pytest.raises(OSError) as caught:
        with owner:
            pass
    assert caught.value is failure and not owner._finalizer.alive
    assert failure.diagnostics["retained_trusted_directories"] == [owner.name]
    assert Path(owner.name).is_dir()


def test_failed_directory_does_not_block_natural_interpreter_exit(tmp_path):
    code = '''import sys, threading
from pathlib import Path
sys.path.insert(0, sys.argv[1])
from openevolve.modular_utils.resource_containment import ResourceContainmentFatal
from openevolve.modular_utils.trusted_temporary_directory import TrustedTemporaryDirectory
owner = TrustedTemporaryDirectory(dir=sys.argv[2])
def blocked_cleanup(*args, **kwargs):
    threading.Event().wait()
TrustedTemporaryDirectory._rmtree = blocked_cleanup
try:
    with owner:
        raise ResourceContainmentFatal("original", "original fatal")
except ResourceContainmentFatal:
    print(owner.name, flush=True)
# Exit naturally: an attached weakref finalizer would block forever.
'''
    source_root = Path(__file__).resolve().parents[1] / "openevolve_adapted"
    completed = subprocess.run([sys.executable, "-c", code, str(source_root), str(tmp_path)],
                               capture_output=True, text=True, timeout=3)
    assert completed.returncode == 0, completed.stderr
    assert Path(completed.stdout.strip()).is_dir()
