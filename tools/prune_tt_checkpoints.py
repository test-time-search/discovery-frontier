#!/usr/bin/env python3
"""Prune committed TT checkpoints in ONE explicit run (dry-run by default).

Keep the newest committed checkpoint, the active resume origin, and any
--keep-rollout IDs (zero based) needed by queued resumes. Unpublished/partial
saves, results and logs are never deletion targets. Coordinate new submissions
with maintenance: queued resume references must be supplied explicitly; this
tool does not query Slurm. Do not run alongside a manual rollback or migration.

Usage, from the repository root:
  python tools/prune_tt_checkpoints.py --run-dir /absolute/path/to/run
  python tools/prune_tt_checkpoints.py --run-dir /absolute/path/to/run --keep-rollout 39 --apply

Safe to invoke periodically: no large-file hashing unless something can be
deleted. Before deletion, verify the retained latest bundle using the normal
resume validator. No training code, checkpoint contents or trackers are edited.
"""

from __future__ import annotations

import argparse
import contextlib
import fcntl
import json
import os
from pathlib import Path
import re
import shutil
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from slime.utils.tt_checkpoint import CheckpointError, load_checkpoint_manifest  # noqa: E402


def checked_path(root: Path, relative: str) -> Path:
    """Reject symlinks in the deletion path, even those pointing inside the run."""
    parts = Path(relative)
    if parts.is_absolute() or not parts.parts or ".." in parts.parts:
        raise CheckpointError(f"unsafe path: {relative}")
    path = root
    for part in parts.parts:
        path /= part
        if path.is_symlink():
            raise CheckpointError(f"symlink in checkpoint path: {path}")
    return path


def snapshot(root: Path) -> tuple[dict[int, dict], set[int], dict[str, bytes]]:
    """Small control files only; a malformed published checkpoint fails closed."""
    directory = checked_path(root, "resume/checkpoints")
    manifests, pins, controls = {}, set(), {}
    for entry in sorted(directory.iterdir()):
        match = re.fullmatch(r"rollout_(\d{7})", entry.name)
        if not match:
            continue
        path = checked_path(root, f"resume/checkpoints/{entry.name}/manifest.json")
        if not path.exists():
            continue  # An in-progress save is not a cleanup candidate.
        content = path.read_bytes()
        controls[str(path)] = content
        data = json.loads(content)
        if data.get("status") != "complete":
            continue
        manifests[int(match[1])] = load_checkpoint_manifest(path, verify_files=False)
    retained = checked_path(root, "resume/keep_rollouts.json")
    if retained.exists():
        content = retained.read_bytes()
        controls[str(retained)] = content
        ids = json.loads(content)
        if not isinstance(ids, list) or any(type(rid) is not int or rid not in manifests for rid in ids):
            raise CheckpointError("retained checkpoint list must name complete checkpoints")
        pins.update(ids)
    active = checked_path(root, "resume/active_invocation.json")
    if active.exists():
        content = active.read_bytes()
        controls[str(active)] = content
        rid = json.loads(content).get("checkpoint_rollout_id")
        if type(rid) is not int or rid < 0:
            raise CheckpointError("invalid active resume origin")
        pins.add(rid)
    tracker = checked_path(root, "latest_checkpointed_iteration.txt")
    if tracker.exists():
        content = tracker.read_bytes()
        controls[str(tracker)] = content
        rid = int(content.strip())
        # A tracker ahead of the manifest can be a normal in-progress save.
        # A tracker behind it can be rollback: do not delete anything.
        if manifests and rid < max(manifests):
            raise CheckpointError("model tracker is behind the latest manifest; possible rollback")
        pins.add(rid)
    return manifests, pins, controls


def targets(manifest: dict) -> list[str]:
    rid = manifest["rollout_id"]
    model = [manifest["model_path"]] if manifest["model_path"] is not None else []
    return [*model, *manifest["search_paths"].values(),
            f"resume/checkpoints/rollout_{rid:07d}"]


def fingerprint(root: Path, relatives: list[str]) -> dict[str, tuple]:
    """Metadata-only check that deletion targets have not changed during validation."""
    result = {}
    for relative in relatives:
        base = checked_path(root, relative)
        paths = [base]
        if base.is_dir():
            for parent, dirs, files in os.walk(base, followlinks=False):
                paths.extend(Path(parent) / name for name in dirs + files)
        for path in paths:
            stat = path.lstat()  # Missing files mean incomplete state; stop.
            if path.is_symlink():
                # The checkpoint load link is intentional; rmtree unlinks it,
                # never follows it. All other symlinks are unexpected.
                expected = re.fullmatch(r"resume/checkpoints/rollout_(\d{7})/load/iter_\1",
                                        path.relative_to(root).as_posix())
                if not expected or path.resolve() != root / f"iter_{expected[1]}":
                    raise CheckpointError(f"unexpected symlink: {path}")
            result[str(path)] = (stat.st_dev, stat.st_ino, stat.st_mode, stat.st_size,
                                 stat.st_mtime_ns, stat.st_ctime_ns)
    return result


@contextlib.contextmanager
def cleanup_lock(root: Path):
    """Serialize cleaners without acquiring the launcher's job-lifetime lock."""
    lock = checked_path(root, "resume/checkpoint_prune.lock")
    fd = os.open(lock, os.O_CREAT | os.O_RDWR | os.O_NOFOLLOW, 0o600)
    with os.fdopen(fd, "a+") as handle:
        fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield


def prune(run_dir: Path, *, keep_rollouts=(), apply: bool = False) -> list[int]:
    supplied = Path(run_dir).expanduser()
    if not supplied.is_absolute() or supplied.is_symlink():
        raise CheckpointError("--run-dir must be an absolute, non-symlink run directory")
    root = supplied.resolve(strict=True)
    if not checked_path(root, "resume/checkpoints").is_dir():
        raise CheckpointError("not a checkpointed run directory")
    if any(type(rid) is not int or rid < 0 for rid in keep_rollouts):
        raise CheckpointError("--keep-rollout must be a nonnegative, zero-based rollout ID")
    guard = cleanup_lock(root) if apply else contextlib.nullcontext()
    with guard:
        manifests, pins, controls = snapshot(root)
        if not manifests:
            return []
        latest = max(manifests)
        keep = pins | set(keep_rollouts) | {latest}
        victims = sorted(set(manifests) - keep)
        if not victims:
            return []
        protected = {item["path"] for rid, m in manifests.items() if rid in keep for item in m["files"]}
        planned = {rid: targets(manifests[rid]) for rid in victims}
        for relatives in planned.values():
            for relative in relatives:
                if any(name == relative or name.startswith(relative + "/") for name in protected):
                    raise CheckpointError(f"retained checkpoint still references {relative}")
        before = {rid: fingerprint(root, relatives) for rid, relatives in planned.items()}
        retained_before = fingerprint(root, sorted(protected))
        print(f"{root.name}: keep={sorted(keep)}; {'PLAN' if apply else 'DRY-RUN'}={victims}")
        if not apply:
            for relatives in planned.values():
                for relative in relatives:
                    print(f"  would delete {root / relative}")
            return victims
        # Full normal checksum validation once, only when deletion is needed.
        load_checkpoint_manifest(root / f"resume/checkpoints/rollout_{latest:07d}/manifest.json", verify_files=True)
        if not shutil.rmtree.avoids_symlink_attacks:
            raise CheckpointError("this platform lacks symlink-safe directory deletion")
        for rid, relatives in planned.items():
            if (snapshot(root)[2] != controls or fingerprint(root, relatives) != before[rid]
                    or fingerprint(root, sorted(protected)) != retained_before):
                raise CheckpointError("checkpoint state changed during cleanup; retry on the next check")
            # Withdraw the old commit before removing its files, so an
            # interrupted deletion cannot leave a selectable broken checkpoint.
            marker = checked_path(root, f"resume/checkpoints/rollout_{rid:07d}/manifest.json")
            marker.unlink()
            controls.pop(str(marker))
            for relative in relatives:
                path = checked_path(root, relative)
                if path.is_dir():
                    shutil.rmtree(path)
                else:
                    path.unlink()
            print(f"deleted r{rid}; kept r{latest}", flush=True)
        return victims


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run-dir", required=True, type=Path)
    parser.add_argument("--keep-rollout", action="append", type=int, default=[],
                        help="protect an additional zero-based rollout ID, e.g. 39 for step 40 (repeatable)")
    parser.add_argument("--apply", action="store_true", help="actually delete; default is preview only")
    args = parser.parse_args(argv)
    try:
        prune(args.run_dir, keep_rollouts=args.keep_rollout, apply=args.apply)
    except (CheckpointError, OSError, ValueError, TypeError, KeyError) as exc:
        print(f"checkpoint cleanup stopped: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
