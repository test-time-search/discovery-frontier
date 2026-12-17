"""Locate independent source files for optional upstream comparisons."""
from __future__ import annotations

import importlib.util
import os
from functools import lru_cache
from pathlib import Path
from types import ModuleType


def upstream_root() -> Path:
    value = os.environ.get("TT_DISCOVER_REFERENCE")
    if not value:
        raise ValueError("Set TT_DISCOVER_REFERENCE to a TTT-Discover checkout; see docs/upstream-comparison.md")
    path = Path(value).expanduser().resolve()
    if not (path / "ttt_discover" / "tinker_utils" / "state.py").is_file():
        raise FileNotFoundError(f"Invalid TT_DISCOVER_REFERENCE checkout: {path}")
    return path


@lru_cache(maxsize=None)
def load_python_module(module_name: str, path: str) -> ModuleType:
    module_path = Path(path)
    spec = importlib.util.spec_from_file_location(module_name, module_path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Could not load module {module_name!r} from {module_path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def load_upstream_module(module_name: str, relative_path: str) -> ModuleType:
    return load_python_module(module_name, str(upstream_root() / relative_path))
