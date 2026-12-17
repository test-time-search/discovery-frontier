"""Copy runtime artifacts without following paths controlled by a candidate."""

import fnmatch
import os
from pathlib import Path
import secrets
import stat


_DIRECTORY_FLAGS = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW | os.O_CLOEXEC


def _open_directories(parent_fd, parts, *, create=False):
    current_fd = os.dup(parent_fd)
    try:
        for part in parts:
            if part in ("", "."):
                continue
            if part == "..":
                raise ValueError("runtime artifact paths cannot contain '..'")
            if create:
                try:
                    os.mkdir(part, dir_fd=current_fd)
                except FileExistsError:
                    pass
            next_fd = os.open(part, _DIRECTORY_FLAGS, dir_fd=current_fd)
            os.close(current_fd)
            current_fd = next_fd
        return current_fd
    except BaseException:
        os.close(current_fd)
        raise


def _open_root(path, *, create=False):
    path = Path(path)
    anchor_fd = os.open("/" if path.is_absolute() else ".", _DIRECTORY_FLAGS)
    try:
        parts = path.parts[1:] if path.is_absolute() else path.parts
        return _open_directories(anchor_fd, parts, create=create)
    finally:
        os.close(anchor_fd)


def _matches(parts, pattern):
    if not pattern:
        return not parts
    if pattern[0] == "**":
        return (_matches(parts, pattern[1:]) or
                bool(parts and not parts[0].startswith(".") and _matches(parts[1:], pattern)))
    return bool(parts and (not parts[0].startswith(".") or pattern[0].startswith("."))
                and fnmatch.fnmatchcase(parts[0], pattern[0])
                and _matches(parts[1:], pattern[1:]))


def _selected(parts, patterns):
    # Matching a directory selects all of its contents, including hidden files.
    return patterns is None or any(
        not pattern or any(_matches(parts[:end], pattern) for end in range(1, len(parts) + 1))
        for pattern in patterns
    )


def _copy_file(source_fd, name, destination_fd, directory_parts):
    try:
        info = os.stat(name, dir_fd=source_fd, follow_symlinks=False)
        if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1:
            return False
        file_fd = os.open(name, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK | os.O_CLOEXEC,
                          dir_fd=source_fd)
    except OSError:
        # Candidate entries may disappear, become unreadable, or turn into a
        # link. Destination failures below must instead reach the caller.
        return False
    try:
        # The entry may have changed since stat. Only the opened file matters.
        info = os.fstat(file_fd)
        if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1:
            return False
        target_fd = _open_directories(destination_fd, directory_parts, create=True)
        temporary = ".runtime-copy-" + secrets.token_hex(16)
        temporary_created = False
        try:
            output_fd = os.open(
                temporary, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW | os.O_CLOEXEC,
                0o600, dir_fd=target_fd,
            )
            temporary_created = True
            with os.fdopen(output_fd, "wb") as output:
                # A concurrently growing candidate file cannot prolong copying
                # beyond the size observed on its already-open descriptor.
                remaining = info.st_size
                while remaining:
                    chunk = os.read(file_fd, min(1024 * 1024, remaining))
                    if not chunk:
                        break
                    output.write(chunk)
                    remaining -= len(chunk)
                output.flush()
                os.fchmod(output.fileno(), stat.S_IMODE(info.st_mode))
                os.utime(output.fileno(), ns=(info.st_atime_ns, info.st_mtime_ns))
            # Replace the directory entry, never truncate an existing symlink
            # target or an existing regular file linked elsewhere.
            os.replace(temporary, name, src_dir_fd=target_fd, dst_dir_fd=target_fd)
            return True
        finally:
            try:
                try:
                    if temporary_created:
                        os.unlink(temporary, dir_fd=target_fd)
                except FileNotFoundError:
                    pass
            finally:
                os.close(target_fd)
    finally:
        os.close(file_fd)


def copy_runtime_files(source_dir, destination_dir, patterns=None) -> int:
    """Copy selected regular, single-link files; return the number copied.

    Patterns use relative glob components, including ``**``. A selected directory
    includes its hidden descendants; ``None`` selects the whole tree including
    hidden root entries. Symlinks, special files and inaccessible/raced entries
    are skipped. Existing destination directory symlinks are never followed;
    destination and copy failures raise OSError so callers cannot report a
    failed save as a successful empty copy.
    File contents, permission modes and timestamps are preserved.
    """
    if patterns is not None:
        if isinstance(patterns, (str, os.PathLike)):
            patterns = [patterns]
        parsed = []
        for pattern in patterns:
            path = Path(pattern)
            if path.is_absolute() or ".." in path.parts:
                raise ValueError("runtime artifact patterns must stay relative to the source")
            parsed.append(path.parts)
        patterns = parsed
    try:
        source_fd = _open_root(source_dir)
    except OSError:
        return 0
    try:
        destination_fd = _open_root(destination_dir, create=True)
        try:
            copied = 0
            destination_info = os.fstat(destination_fd)
            for relative, directories, files, directory_fd in os.fwalk(
                ".", follow_symlinks=False, dir_fd=source_fd,
            ):
                if os.path.samestat(os.fstat(directory_fd), destination_info):
                    # A destination inside the source must not copy itself.
                    directories.clear()
                    continue
                directory_parts = Path(relative).parts
                if directory_parts and _selected(directory_parts, patterns):
                    target_fd = _open_directories(destination_fd, directory_parts, create=True)
                    os.close(target_fd)
                for name in files:
                    if not _selected((*directory_parts, name), patterns):
                        continue
                    copied += _copy_file(directory_fd, name, destination_fd, directory_parts)
            return copied
        finally:
            os.close(destination_fd)
    finally:
        os.close(source_fd)
