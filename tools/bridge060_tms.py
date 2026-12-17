"""Update one pinned native package in Bridge060; never rebuild the environment.

The setup shell holds environment.lock while invoking ``update``. ``inspect``
is the TMS check; Apex has its own inspector. Both run in fresh processes.
"""

from __future__ import annotations

import argparse
import fcntl
import hashlib
import importlib.util
from importlib import metadata
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile


if __package__ in (None, ""):
    # Both setup and inspect_fresh invoke this file directly from arbitrary cwd.
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from slime.utils.bridge060_native import (
    TMS_COMMIT,
    TMS_REPOSITORY,
    TMS_REQUIREMENT,
    TMS_VERSION,
    inspect_tms_installation as inspect_installation,
    sha256,
)
from slime.utils.discovery_site import DEFAULT_ENV_NAME, environment_name

ENV_NAME = DEFAULT_ENV_NAME


def freeze(uv: Path, *, exclude_editable: bool = True) -> list[str]:
    argv = [str(uv), "pip", "freeze", "--python", sys.executable, "--strict"]
    if exclude_editable:
        argv.append("--exclude-editable")
    return entries(subprocess.check_output(argv, text=True))


def entries(text: str) -> list[str]:
    return [line.strip() for line in text.splitlines() if line.strip() and not line.startswith("#")]


def without_tms(lines: list[str], *, allow_missing: bool = False) -> list[str]:
    rest = [line for line in lines if not re.match(r"torch[-_.]memory[-_.]saver(?:\s|[=@<>!~;\[])", line, re.I)]
    if len(lines) - len(rest) not in ((0, 1) if allow_missing else (1,)):
        raise ValueError("expected exactly one torch-memory-saver requirement")
    return rest


def require_tms_only_change(before: list[str], after: list[str], *, allow_missing: bool = False) -> None:
    if without_tms(before, allow_missing=allow_missing) != without_tms(after, allow_missing=allow_missing):
        raise ValueError("refusing TMS update: non-TMS packages differ from the saved environment")


def write_atomic(path: Path, text: str) -> None:
    with tempfile.NamedTemporaryFile(mode="w", dir=path.parent, prefix=f".{path.name}.", delete=False) as stream:
        temporary = Path(stream.name)
        stream.write(text)
    temporary.replace(path)


def inspect_fresh(tool_path: Path | None = None) -> dict:
    env = dict(os.environ)
    for key in ("LD_PRELOAD", "TMS_INIT_ENABLE", "TMS_INIT_ENABLE_CPU_BACKUP"):
        env.pop(key, None)
    return json.loads(subprocess.check_output(
        [sys.executable, str(tool_path or Path(__file__).resolve()), "inspect"], text=True, env=env,
    ))


def _apex_helper():
    # File-based import also works when invoked as a script, without resolving
    # Megatron-LM's unrelated top-level tools package.
    path = Path(__file__).with_name("bridge060_apex.py")
    spec = importlib.util.spec_from_file_location("_bridge060_apex", path)
    if spec is None or spec.loader is None:
        raise RuntimeError("cannot load the Bridge060 Apex helper")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def update(ready_path: Path, *, component: str = "tms") -> dict:
    """Caller must hold the shared environment's exclusive setup lock."""
    if component == "tms":
        package, label, requirement = "torch-memory-saver", "TMS", TMS_REQUIREMENT
        marker_key, commit = "torch_memory_saver", TMS_COMMIT
        require_only_change = require_tms_only_change
        inspect_package = inspect_fresh
        build_vars = {"TMS_CUDA_MAJOR": "12"}
    elif component == "apex":
        apex = _apex_helper()
        package, label, requirement = "apex", "Apex", apex.APEX_REQUIREMENT
        marker_key, commit = "apex", apex.APEX_COMMIT
        require_only_change = apex.require_apex_only_change
        inspect_package = lambda: inspect_fresh(Path(apex.__file__))
        build_vars = apex.build_environment()
    else:
        raise ValueError(f"unsupported environment component: {component}")
    prefix = Path(sys.prefix).resolve()
    env_name = environment_name(os.environ)
    if prefix.name != env_name:
        raise ValueError(f"use {env_name}/bin/python, not {sys.executable}")
    marker = json.loads(ready_path.read_text())
    if marker.get("schema") != "bridge060_preflight_environment_v10":
        raise ValueError(f"{label}-only update requires an existing Bridge060 ready marker")
    if marker.get("environment_name") != env_name or Path(marker["environment_prefix"]).resolve() != prefix:
        raise ValueError("ready marker belongs to a different environment")
    if marker.get("status") not in ("ready_for_bridge060_preflight", f"updating_{component}", f"{component}_update_failed"):
        raise ValueError(f"unsupported environment state for {label}-only update")
    deps = ready_path.resolve().parent
    manifest = deps / "resolved-environment.txt"
    checksum = deps / "resolved-environment.txt.sha256"
    resolved = marker["resolved_environment"]
    if Path(resolved["manifest"]).resolve() != manifest:
        raise ValueError("ready marker references a different resolved manifest")
    digest = sha256(manifest)
    if resolved["sha256"] != digest or checksum.read_text().split() != [digest, manifest.name]:
        raise ValueError("resolved manifest / checksum / ready marker do not agree")
    original_manifest = manifest.read_text()
    uv = prefix / "bin" / "uv"
    before = freeze(uv)
    expected = entries(original_manifest)
    if marker["status"] == "ready_for_bridge060_preflight" and before != expected:
        raise ValueError("installed packages differ from the ready manifest; no packages were changed")
    require_only_change(expected, before, allow_missing=marker["status"] != "ready_for_bridge060_preflight")
    before_all = freeze(uv, exclude_editable=False)

    # Avoid a reinstall on a repeated invocation or a full setup using the new lock.
    installed = None
    try:
        current_version = metadata.version(package)
    except metadata.PackageNotFoundError:
        current_version = None  # A failed install may have removed the old package.
    if current_version is not None and (component == "apex" or current_version == TMS_VERSION):
        try:
            installed = inspect_package()
        except subprocess.CalledProcessError:
            pass  # Rebuild this package only if its native installation is broken.
    if installed is None:
        import torch

        if torch.__version__ != "2.13.0+cu129" or torch.version.cuda != "12.9":
            raise ValueError("refusing to change the existing Torch/CUDA contract")
        nvcc_binary = shutil.which("nvcc")
        if nvcc_binary is None:
            raise ValueError(f"load CUDA/12.9.1 before building {label}")
        nvcc = subprocess.check_output([nvcc_binary, "--version"], text=True)
        if not re.search(r"release 12\.9\b", nvcc):
            raise ValueError(f"load CUDA/12.9.1 before building {label}")
        # setup.py prefers CUDA_HOME over nvcc. Bind both to the checked toolkit,
        # rather than letting a stale CUDA_HOME compile cu13 under a cu12 name.
        cuda_home = str(Path(nvcc_binary).resolve().parent.parent)
    backup = Path(tempfile.mkdtemp(prefix=f"{component}-records-before-", dir=deps))
    for path in (ready_path, manifest, checksum):
        shutil.copy2(path, backup / path.name)
    print(f"[bridge060-{component}] saved environment records to {backup}", flush=True)
    updating = {**marker, "status": f"updating_{component}"}
    write_atomic(ready_path, json.dumps(updating, indent=2, sort_keys=True) + "\n")
    try:
        if installed is None:
            env = {**os.environ, **build_vars, "CUDA_HOME": cuda_home}
            if component == "apex":
                # Do not accidentally compile every optional contrib extension.
                env = {key: value for key, value in env.items() if not key.startswith("APEX_")}
                env.update(build_vars)
            env.pop("CUDA_PATH", None)
            for key in ("LD_PRELOAD", "TMS_INIT_ENABLE", "TMS_INIT_ENABLE_CPU_BACKUP"):
                env.pop(key, None)
            subprocess.run([
                str(uv), "pip", "install", "--python", sys.executable,
                "--no-deps", "--no-build-isolation", "--no-cache",
                "--reinstall-package", package, requirement,
            ], env=env, check=True)
            installed = inspect_package()
        subprocess.run([str(uv), "pip", "check", "--python", sys.executable], check=True)
        after = freeze(uv)
        require_only_change(before, after, allow_missing=True)
        require_only_change(before_all, freeze(uv, exclude_editable=False), allow_missing=True)
        headers = [line for line in original_manifest.splitlines() if line.startswith("#")]
        new_manifest = "\n".join(headers + after) + "\n"
        new_digest = hashlib.sha256(new_manifest.encode()).hexdigest()
        updated = {**marker, "status": "ready_for_bridge060_preflight", marker_key: installed,
                   "resolved_environment": {**resolved, "sha256": new_digest}}
        write_atomic(manifest, new_manifest)
        write_atomic(checksum, f"{new_digest}  {manifest.name}\n")
        write_atomic(ready_path, json.dumps(updated, indent=2, sort_keys=True) + "\n")
    except BaseException:
        # A publication error must not leave a new manifest with an old digest.
        # Restore records only; a retry accepts only this package's difference.
        shutil.copy2(backup / manifest.name, manifest)
        shutil.copy2(backup / checksum.name, checksum)
        write_atomic(ready_path, json.dumps({**updating, "status": f"{component}_update_failed"}, indent=2) + "\n")
        raise
    print(f"[bridge060-{component}] {label.upper()}_READY commit={commit}; other packages unchanged", flush=True)
    return updated


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("inspect", "update"))
    parser.add_argument("--ready-marker", type=Path)
    parser.add_argument("--component", choices=("tms", "apex"), default="tms")
    args = parser.parse_args()
    if args.command == "inspect":
        result = inspect_installation() if args.component == "tms" else _apex_helper().inspect_installation()
        print(json.dumps(result, sort_keys=True))
    else:
        if args.ready_marker is None:
            parser.error("update requires --ready-marker")
        # The setup shell retains this inherited descriptor for the whole update.
        # Refuse standalone unlocked mutations while an online job may be running.
        lock_path = args.ready_marker.resolve().parent / "environment.lock"
        if not os.path.samestat(os.fstat(9), lock_path.stat()):
            raise RuntimeError("package update must run through the locked setup script")
        fcntl.flock(9, fcntl.LOCK_EX | fcntl.LOCK_NB)
        update(args.ready_marker, component=args.component)


if __name__ == "__main__":
    main()
