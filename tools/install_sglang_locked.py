"""Build only SGLang, with source guards and isolated, pinned build tools.

The locked version is an explicit build input.
The caller holds the environment setup lock and configures scratch caches/TMPDIR.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tools.verify_environment import environment_prefix, load_snapshot, snapshot_source, source_drift


def guarded_source(snapshot, scratch):
    source, = [s for s in snapshot["sources"] if s["path"] == "sglang"]
    drift = source_drift(source, scratch)
    if drift:
        if drift.get("commit", source["commit"]) != source["commit"]:
            raise ValueError("SGLang commit does not match the snapshot")
        if source["modified"]:
            raise ValueError("SGLang changes do not match the reviewed cu129 overlay")
        raise ValueError("SGLang source must have no tracked changes")
    version = snapshot["packages"]["sglang"]
    if not version.endswith("+g" + source["commit"][:9]):
        raise ValueError("locked SGLang version does not identify the pinned commit")
    return snapshot_source(source["path"], scratch), version


def install(snapshot_dir, scratch):
    snapshot = load_snapshot(snapshot_dir)
    if Path(sys.prefix).resolve() != environment_prefix(scratch):
        raise ValueError("use the matching scratch environment's Python")
    root, version = guarded_source(snapshot, scratch)
    constraints = snapshot_dir / "sglang-build-constraints.txt"
    build_env = {**os.environ, "SETUPTOOLS_SCM_PRETEND_VERSION_FOR_SGLANG": version,
                 "SGLANG_BUILD_RUST_EXTS": "none", "PYTHONNOUSERSITE": "1"}
    build_env.pop("PYTHONPATH", None)
    subprocess.run([sys.executable, "-m", "pip", "install", "--no-deps", "--force-reinstall",
                    "--build-constraint", str(constraints), "--index-url", "https://pypi.org/simple",
                    "--editable", str(root / "python")], env=build_env, check=True)
    guarded_source(snapshot, scratch)
    actual = subprocess.check_output(
        [sys.executable, "-c", "from importlib.metadata import version; print(version('sglang'))"],
        text=True).strip()
    if actual != version:
        raise ValueError(f"SGLang build produced {actual}, expected {version}")
    print(json.dumps({"status": "sglang_locked_install_pass", "source": str(root), "version": actual}))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--snapshot", type=Path, required=True)
    parser.add_argument("--scratch", type=Path, required=True)
    args = parser.parse_args()
    install(args.snapshot.resolve(), args.scratch.resolve())
