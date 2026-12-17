"""Atomically install a verified AHC cache on the cluster's shared filesystem."""

import ctypes
import errno
import filecmp
import hashlib
import os
from pathlib import Path
import sys
from zipfile import BadZipFile, ZipFile


# SHA-256 of the ZIP linked from TTT-Discover revision
# 6c40e82dab9d5de7416ac873ad5cd3106084aaed, examples/ahc/get_cache.sh.
ARCHIVE_SHA256 = "fc949b992aeb2db1c04075ea4bd515bcb2d7dff7635f20ecb8eeae302442a744"


def publish(staged: Path, target: Path) -> None:
    # Both simultaneous first installations use rename, which cannot overwrite
    # a nonempty directory. The loser reuses the winner's files.
    try:
        staged.rename(target)
        return
    except OSError as exc:
        if exc.errno not in (errno.ENOTEMPTY, errno.EEXIST):
            raise

    expected_paths = {path.relative_to(staged) for path in staged.rglob("*")}
    for relative in expected_paths:
        expected, current = staged / relative, target / relative
        if current.is_symlink():
            break
        if expected.is_dir() and current.is_dir():
            continue
        if not current.is_file() or not expected.is_file() or not filecmp.cmp(expected, current, shallow=False):
            break
        if expected.parent.name == "tester_binaries" and not os.access(current, os.X_OK):
            break
    else:
        return

    # The destination can be operator-supplied. Keep unrelated files, even if
    # the path also contains a partially populated AHC cache.
    if target.is_symlink() or any(path.relative_to(target) not in expected_paths for path in target.rglob("*")):
        raise ValueError(f"Existing cache contains unrelated entries; choose a dedicated AHC_CACHE_DIR: {target}")

    # Readers must see a complete directory throughout a refresh. The old
    # directory becomes the staging tree and is cleaned up by the caller.
    libc = ctypes.CDLL(None, use_errno=True)
    exchange = getattr(libc, "renameat2", None)
    if exchange is None:
        raise OSError("Atomic directory exchange is unavailable; existing cache was preserved")
    at_fdcwd = -100
    rename_exchange = 2
    if exchange(at_fdcwd, os.fsencode(staged), at_fdcwd, os.fsencode(target), rename_exchange) != 0:
        error = ctypes.get_errno()
        raise OSError(error, f"Cannot atomically replace {target}: {os.strerror(error)}")


def install(archive: Path, target: Path) -> None:
    digest = hashlib.sha256()
    with archive.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
        if digest.hexdigest() != ARCHIVE_SHA256:
            raise ValueError("AHC cache ZIP SHA-256 mismatch")
        stream.seek(0)
        with ZipFile(stream) as cache_zip:
            cache_zip.extractall(archive.parent)

    staged = archive.parent / "cache"
    # Python's ZIP extractor does not restore Unix permission bits.
    for problem in ("ahc039", "ahc058"):
        (staged / "tester_binaries" / f"{problem}_tester").chmod(0o755)
    publish(staged, target)


if __name__ == "__main__":
    try:
        install(Path(sys.argv[1]), Path(sys.argv[2]))
    except (ValueError, OSError, BadZipFile) as error:
        sys.exit(str(error))
    print(f"AHC cache is ready at {sys.argv[2]}")
