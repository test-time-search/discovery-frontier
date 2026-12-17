#!/usr/bin/env python3
"""Export interpreter/package paths for an explicitly selected CPU backend.

Backend selection and resources remain in the task YAML. This launch-time probe
does not import scientific packages or choose a backend from ambient environment.
"""

from __future__ import annotations

import argparse
from importlib.machinery import PathFinder
import importlib.util
import json
import os
from pathlib import Path
import shlex
import subprocess
import sys

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from slime.utils.discovery_site import site_paths


def default_scientific_dependency_root() -> Path:
    return Path(site_paths(os.environ)["DEPS_ROOT"]) / "cpu-scientific"


def scientific_dependency_root() -> str:
    explicit = os.environ.get("TT_CPU_SCIENTIFIC_DEPS", "")
    managed = default_scientific_dependency_root()
    external = bool(explicit) or managed.exists()
    root = Path(explicit).expanduser() if explicit else managed if external else Path(sys.prefix)
    if not root.is_absolute() or not root.is_dir():
        raise RuntimeError("TT_CPU_SCIENTIFIC_DEPS must be an existing absolute package directory")
    allowed = [root.resolve()] if external else [root.resolve(), Path(sys.base_prefix).resolve()]
    for module in ("cvxpy", "osqp", "clarabel", "scs"):
        spec = PathFinder.find_spec(module, [str(root)]) if external else importlib.util.find_spec(module)
        if (spec is None or not spec.origin
                or not any(Path(spec.origin).resolve().is_relative_to(path) for path in allowed)):
            raise RuntimeError(
                f"CPU scientific dependency {module} is missing from the selected runtime. "
                "Run bash scripts/setup_cpu_scientific.sh once; the managed dependency "
                "directory is discovered automatically."
            )
    return str(root)


def interpreter_paths(*, with_openproblems: bool = False) -> dict[str, str]:
    paths = {
        "TT_CPU_BACKEND_PYTHON": os.path.abspath(sys.executable),
        "TT_CPU_BACKEND_PYTHON_PREFIX": os.path.abspath(sys.prefix),
        "TT_CPU_BACKEND_PYTHON_BASE_PREFIX": str(Path(sys.base_prefix).resolve()),
        # UV venvs can refer to an interpreter through an unversioned symlink.
        # Keep that spelling as well as the resolved base prefix: pyvenv.cfg and
        # executable symlinks can require both destinations inside Bubblewrap.
        "TT_CPU_BACKEND_PYTHON_BASE_ALIAS": str(
            Path(os.path.abspath(sys._base_executable)).parent.parent
        ),
    }
    if with_openproblems:
        spec = importlib.util.find_spec("openproblems")
        if spec is not None and spec.origin is None:
            # A checkout's outer openproblems/ can shadow a PEP 660 editable
            # install with a namespace spec. Locate the installed package via
            # its registered finder without importing the scientific stack.
            for finder in sys.meta_path:
                find_spec = getattr(finder, "find_spec", None)
                candidate = find_spec("openproblems", None) if find_spec else None
                if candidate is not None and candidate.origin and Path(candidate.origin).is_file():
                    spec = candidate
                    break
        if spec is None or not spec.origin or not Path(spec.origin).is_file():
            raise RuntimeError("DENOISING_PYTHON has no file-backed openproblems package")
        paths["TT_CPU_BACKEND_OPENPROBLEMS_ROOT"] = str(
            Path(os.path.abspath(spec.origin)).parent
        )
    return paths


def runtime_paths(repo_root: Path, *, denoising_python: str | None = None) -> dict[str, str]:
    package = repo_root.resolve(strict=True) / "openevolve_adapted" / "openevolve"
    if not (package / "__init__.py").is_file():
        raise RuntimeError(f"Missing openevolve package: {package}")
    if denoising_python:
        result = subprocess.run(
            [denoising_python, str(Path(__file__).resolve()), "--probe-denoising"],
            check=True, capture_output=True, text=True, timeout=30,
        )
        paths = json.loads(result.stdout)
    else:
        paths = interpreter_paths()
        paths["TT_CPU_BACKEND_SCIENTIFIC_DEPS"] = scientific_dependency_root()
    paths.update({
        "TT_CPU_BACKEND_OPENEVOLVE_ROOT": str(package),
        # This parent is an import search path, not a readonly mount. Only the
        # exact openevolve package above is exposed from the source checkout.
        "TT_CPU_BACKEND_PYTHONPATH": str(package.parent),
    })
    for key, value in paths.items():
        if not Path(value).is_absolute() or not Path(value).exists():
            raise RuntimeError(f"Unavailable CPU backend runtime path {key}: {value}")
    return paths


def task_backend_type(config_path: Path) -> str:
    # Keep the denoising child probe stdlib-only; YAML is read by the launch
    # interpreter before probing the separately selected scientific environment.
    import yaml
    config = yaml.safe_load(config_path.read_bytes())
    if not isinstance(config, dict):
        raise ValueError("task YAML must be a mapping")
    backend = config.get("execution_backend")
    if backend is None:
        return ""
    if not isinstance(backend, dict) or not isinstance(backend.get("type"), str):
        raise ValueError("task execution_backend must specify its type")
    return backend["type"]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo-root", type=Path)
    parser.add_argument("--config", type=Path, help="Only discover paths when this task YAML selects slurm_bwrap")
    parser.add_argument("--backend-type", action="store_true", help="Read the selected task backend without probing dependencies")
    parser.add_argument("--denoising-python")
    parser.add_argument("--json", action="store_true", help="Emit discovered paths as JSON instead of shell exports")
    parser.add_argument("--probe-denoising", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.probe_denoising:
        print(json.dumps(interpreter_paths(with_openproblems=True)))
        return 0
    if args.backend_type:
        if args.config is None:
            parser.error("--backend-type requires --config")
        print(task_backend_type(args.config))
        return 0
    if args.config is not None and task_backend_type(args.config) != "slurm_bwrap":
        return 0
    if args.repo_root is None:
        parser.error("--repo-root is required")
    paths = runtime_paths(args.repo_root, denoising_python=args.denoising_python)
    print("[cpu-backend-runtime] " + json.dumps(paths, sort_keys=True), file=sys.stderr)
    if args.json:
        print(json.dumps(paths, sort_keys=True))
        return 0
    for key, value in paths.items():
        print(f"export {key}={shlex.quote(value)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
