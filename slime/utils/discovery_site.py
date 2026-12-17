"""Shared site paths for the Discovery Frontier CLI and shell launchers."""
from __future__ import annotations

import os
import re
import shlex
from pathlib import Path
from typing import Mapping

DEFAULT_ENV_NAME = "discovery-frontier"


def environment_name(env: Mapping[str, str]) -> str:
    name = env.get("SLIME_ENV_NAME") or DEFAULT_ENV_NAME
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", name):
        raise ValueError("SLIME_ENV_NAME must be a micromamba environment name")
    return name


def site_paths(env: Mapping[str, str]) -> dict[str, str]:
    name = environment_name(env)
    home = Path(env["HOME"]) if env.get("HOME") else Path.home()
    scratch = Path(env.get("SCRATCH_BASE") or home / ".local/share/discovery-frontier")
    paths = {
        "SCRATCH_BASE": scratch,
        "MAMBA_ROOT_PREFIX": Path(env.get("MAMBA_ROOT_PREFIX") or scratch / "micromamba"),
        "DEPS_ROOT": Path(env.get("DEPS_ROOT") or scratch / "deps" / name),
        "DISCOVERY_DATA_ROOT": Path(env.get("DISCOVERY_DATA_ROOT") or scratch / "data"),
    }
    for key, path in paths.items():
        if not path.is_absolute():
            raise ValueError(f"{key} must be an absolute path")
    return {"SLIME_ENV_NAME": name, **{key: str(path) for key, path in paths.items()}}


if __name__ == "__main__":
    for key, value in site_paths(os.environ).items():
        print(f"export {key}={shlex.quote(value)}")
