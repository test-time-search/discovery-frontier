#!/usr/bin/env python3
"""Fail if staged text files contain obvious W&B secrets."""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path


TOKEN_PATTERNS = [
    re.compile(r"wandb_v1_[A-Za-z0-9_-]{20,}"),
    re.compile(r"\bWANDB_AUTH\s*=\s*['\"]?[A-Za-z0-9_-]{20,}"),
    re.compile(r"\bWANDB_TOKEN\s*=\s*['\"]?[A-Za-z0-9_-]{20,}"),
    re.compile(r"wandb\s+login\b.*[A-Za-z0-9_-]{40,}"),
]

SHELL_OR_LOG_SUFFIXES = {
    ".bash",
    ".err",
    ".log",
    ".md",
    ".out",
    ".sh",
    ".slurm",
    ".txt",
    ".yaml",
    ".yml",
}


def _is_text(path: Path) -> bool:
    try:
        sample = path.read_bytes()[:4096]
    except OSError:
        return False
    return b"\0" not in sample


def _scan_file(path: Path) -> list[str]:
    if not path.is_file() or not _is_text(path):
        return []

    try:
        text = path.read_text(encoding="utf-8", errors="ignore")
    except OSError:
        return []

    findings: list[str] = []
    for pattern in TOKEN_PATTERNS:
        if pattern.search(text):
            findings.append(f"{path}: matches secret pattern {pattern.pattern!r}")

    if path.suffix in SHELL_OR_LOG_SUFFIXES:
        for line_no, line in enumerate(text.splitlines(), start=1):
            if line.lstrip().startswith("#"):
                continue
            if "--wandb-key" in line:
                findings.append(f"{path}:{line_no}: contains deprecated W&B key CLI usage")

    return findings


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("paths", nargs="*", help="Files to scan")
    args = parser.parse_args()

    findings: list[str] = []
    for raw_path in args.paths:
        findings.extend(_scan_file(Path(raw_path)))

    if findings:
        print("Potential secret material found:", file=sys.stderr)
        for finding in findings:
            print(f"  - {finding}", file=sys.stderr)
        print("Rotate leaked credentials before rewriting or scrubbing history.", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
