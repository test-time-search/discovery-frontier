"""Confirm setup owns an existing micromamba prefix before changing it."""
from __future__ import annotations

import json
from pathlib import Path
import sys


def owns_prefix(prefix: Path, deps: Path, name: str, marker_path: Path) -> bool:
    # A readiness record in a reused DEPS_ROOT can point at an entirely
    # different environment even if the requested new prefix is empty.
    if marker_path.is_symlink() or prefix.is_symlink():
        raise ValueError("environment prefix and readiness marker must not be symbolic links")
    if marker_path.exists():
        marker = json.loads(marker_path.read_text())
        if (not isinstance(marker, dict) or marker.get("schema") != "bridge060_preflight_environment_v10"
                or marker.get("environment_name") != name
                or Path(marker["environment_prefix"]).resolve() != prefix
                or Path(marker["dependencies_root"]).resolve() != deps):
            raise ValueError(f"readiness marker belongs to a different installation: {marker_path}")

    if not prefix.exists():
        return False
    if not (prefix / "conda-meta" / "history").is_file():
        raise ValueError(f"existing prefix is not a conda environment: {prefix}")
    record = prefix / ".discovery-frontier-owner"
    if record.is_symlink():
        raise ValueError("ownership record must not be a symbolic link")
    if record.exists():
        if record.read_text() != f"{prefix}\n{deps}\n":
            raise ValueError(f"existing prefix belongs to a different installation: {prefix}")
        return True

    raise ValueError(f"existing environment has no matching ownership record: {prefix}. "
                     "Choose an unused SLIME_ENV_NAME or the original DEPS_ROOT.")


if __name__ == "__main__":
    try:
        prefix, deps, name, marker = sys.argv[1:]
        print(int(owns_prefix(Path(prefix), Path(deps).resolve(), name, Path(marker))))
    except (OSError, KeyError, TypeError, ValueError) as exc:
        sys.exit(f"ERROR: {exc}")
