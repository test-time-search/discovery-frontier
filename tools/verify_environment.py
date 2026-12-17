"""Validate the Discovery Frontier lock, or compare it with an installed runtime."""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
from importlib import metadata
import json
import os
from pathlib import Path
import platform
import re
import subprocess
import sys
from urllib.parse import unquote, urlsplit

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from slime.utils.discovery_site import site_paths


LOCK_FILES = {
    "conda-linux-64.lock", "pip-check.txt", "resolved-environment.txt",
    "resolved-environment.txt.sha256", "sglang-build-constraints.txt", "snapshot.json",
}
# The three editable distributions are checked from their own repositories.
SOURCES = {
    "Megatron-Bridge": ("megatron-bridge", "bridge_commit", {"pyproject.toml", "uv.lock"}),
    "Megatron-Bridge/3rdparty/Megatron-LM": ("megatron-core", "mcore_commit", set()),
    "sglang": ("sglang", "sglang_commit", {"python/pyproject.toml"}),
}


def runtime_paths(scratch):
    return site_paths({**os.environ, "SCRATCH_BASE": str(scratch.resolve())})


def snapshot_source(source_path, scratch):
    if source_path not in SOURCES:
        raise ValueError(f"invalid source path relative to DEPS_ROOT: {source_path}")
    root = Path(runtime_paths(scratch)["DEPS_ROOT"]).resolve()
    # Check every component, including the parent checkout of a submodule.
    for part in Path(source_path).parts:
        root = root / part
        if root.is_symlink():
            raise ValueError(f"symlink in source path under DEPS_ROOT: {root}")
    return root


def environment_prefix(scratch):
    paths = runtime_paths(scratch)
    return (Path(paths["MAMBA_ROOT_PREFIX"]) / "envs" / paths["SLIME_ENV_NAME"]).resolve()


def canonical(name):
    return re.sub(r"[-_.]+", "-", name).lower()


def differences(expected, actual):
    return {key: {"expected": expected.get(key), "actual": actual.get(key)}
            for key in sorted(expected.keys() | actual.keys())
            if expected.get(key) != actual.get(key)}


def _check_hashes(directory):
    sums = directory / "SHA256SUMS"
    if sums.is_symlink() or not sums.is_file():
        raise ValueError("SHA256SUMS must be a regular file")
    hashes = {}
    for line in sums.read_text().splitlines():
        digest, name = line.split(None, 1)
        if name not in LOCK_FILES or name in hashes:
            raise ValueError(f"unexpected or duplicate lock file: {name}")
        path = directory / name
        if path.is_symlink() or not path.is_file() or hashlib.sha256(path.read_bytes()).hexdigest() != digest:
            raise ValueError(f"snapshot checksum mismatch: {name}")
        hashes[name] = digest
    if hashes.keys() != LOCK_FILES:
        raise ValueError(f"missing checksums: {sorted(LOCK_FILES - hashes.keys())}")
    sidecar = (directory / "resolved-environment.txt.sha256").read_text().split()
    if sidecar != [hashes["resolved-environment.txt"], "resolved-environment.txt"]:
        raise ValueError("resolved-environment.txt.sha256 does not match SHA256SUMS")


def _check_manifest(directory, snapshot):
    conda = snapshot["conda"]
    if len(conda) != 41 or conda["python"][0] != snapshot["python"]:
        raise ValueError("incomplete or inconsistent Conda lock")
    explicit = [line for line in (directory / "conda-linux-64.lock").read_text().splitlines()
                if line and not line.startswith("#")]
    artifacts = {f"{name}-{version}-{build}.conda" for name, (version, build) in conda.items()}
    if not explicit or explicit[0] != "@EXPLICIT":
        raise ValueError("expected an explicit Conda lock")
    for url in explicit[1:]:
        match = re.fullmatch(r"https://conda\.anaconda\.org/conda-forge/(?:linux-64|noarch)/([^/]+)#[0-9a-f]{32}", url)
        if not match or match[1] not in artifacts:
            raise ValueError("invalid, duplicate or unexpected Conda artifact")
        artifacts.remove(match[1])
    if artifacts:
        raise ValueError(f"missing Conda artifacts: {sorted(artifacts)}")

    packages = snapshot["packages"]
    if len(packages) != 308:
        raise ValueError("incomplete Python package lock")
    manifest = (directory / "resolved-environment.txt").read_text().splitlines()
    python_series = snapshot["python"].rsplit(".", 1)[0]
    if f"# python={python_series}" not in manifest:
        raise ValueError("Python version differs from snapshot")
    remaining = set(packages)
    vcs = {}
    for line in manifest:
        if not line or line.startswith("#"):
            continue
        name, sep, location = line.partition(" @ ")
        if not sep:
            name, _, version = line.partition("==")
        if name not in remaining:
            raise ValueError(f"unexpected or duplicate requirement: {name}")
        remaining.remove(name)
        if not sep:
            if packages[name] != version:
                raise ValueError(f"version differs from snapshot: {name}")
        elif location.startswith("git+https://"):
            vcs[name] = location.rsplit("@", 1)[-1]
            if not re.fullmatch("[a-f0-9]{40}", vcs[name]):
                raise ValueError(f"missing source revision: {name}")
        elif not (location.startswith("https://") and location.endswith(".whl")
                  and location.rsplit("/", 1)[1].startswith(f"{name.replace('-', '_')}-{packages[name]}-")):
            raise ValueError(f"expected a pinned distribution: {name}")
    if (vcs != snapshot["vcs_packages"] or remaining != {entry[0] for entry in SOURCES.values()}
            or f"# transformer_engine_commit={vcs.get('transformer-engine')}" not in manifest):
        raise ValueError("Python manifest and source pins differ from snapshot")
    sources = snapshot["sources"]
    if len(sources) != len(SOURCES) or {s["path"] for s in sources} != SOURCES.keys():
        raise ValueError("invalid source list relative to DEPS_ROOT")
    for source in sources:
        package, header, files = SOURCES[source["path"]]
        commit = source["commit"]
        suffix = ("+g" if package == "sglang" else "+") + commit[:9]
        if (not re.fullmatch("[a-f0-9]{40}", commit) or f"# {header}={commit}" not in manifest
                or not packages[package].endswith(suffix)):
            raise ValueError(f"inconsistent source revision: {package}")
        overlays = source["overlay_sha256"]
        if (source["modified"] is not bool(files) or overlays.keys() != files
                or any(not re.fullmatch("[a-f0-9]{64}", digest) for digest in overlays.values())):
            raise ValueError(f"invalid source overlay: {package}")
    required = {"packaging", "semantic-version", "setuptools", "setuptools-rust",
                "setuptools-scm", "vcs-versioning", "wheel"}
    pins = [line for line in (directory / "sglang-build-constraints.txt").read_text().splitlines()
            if line and not line.startswith("#")]
    if len(pins) != len(required) or set(pins) != {f"{name}=={packages[name]}" for name in required}:
        raise ValueError("SGLang build constraints differ from the pinned toolchain")
    if (directory / "pip-check.txt").read_text().splitlines() != ["No broken requirements found."]:
        raise ValueError("the release requires a clean pip check")


def load_snapshot(directory):
    _check_hashes(directory)
    snapshot = json.loads((directory / "snapshot.json").read_text())
    if not isinstance(snapshot, dict) or snapshot.get("schema") != "discovery_frontier_environment_v1":
        raise ValueError("unsupported environment lock schema")
    try:
        _check_manifest(directory, snapshot)
    except (AttributeError, KeyError, IndexError, TypeError) as exc:
        raise ValueError(f"malformed environment lock: {exc}") from exc
    return snapshot


def source_drift(source, scratch):
    root = snapshot_source(source["path"], scratch)
    git = ["git", "-C", str(root)]
    commit = subprocess.check_output(git + ["rev-parse", "HEAD"], text=True).strip()
    status = subprocess.check_output(git + ["status", "--porcelain", "--untracked-files=no"],
                                     text=True, env={**os.environ, "GIT_OPTIONAL_LOCKS": "0"})
    overlays = source["overlay_sha256"]
    expected = {f" M {name}" for name in overlays}
    if commit != source["commit"] or set(status.splitlines()) != expected:
        return {"commit": commit, "status": status.splitlines(), "expected": source}
    for name, digest in overlays.items():
        path = root / name
        if path.resolve() != path or not path.is_file() or hashlib.sha256(path.read_bytes()).hexdigest() != digest:
            return {"overlay_mismatch": name}
    return {}


def inspect(directory, scratch, *, conda_only=False):
    snapshot = load_snapshot(directory)
    prefix = Path(sys.prefix).resolve()
    if prefix != environment_prefix(scratch):
        raise ValueError(f"Python is outside the configured environment: {prefix}")
    records = [json.loads(p.read_text()) for p in (prefix / "conda-meta").glob("*.json")]
    result = {"python": differences({"version": snapshot["python"]}, {"version": platform.python_version()}),
              "conda": differences(snapshot["conda"], {r["name"]: [r["version"], r["build"]] for r in records})}
    result["duplicate_conda"] = sorted(name for name, count in Counter(r["name"] for r in records).items() if count > 1)
    if not conda_only:
        installed = list(metadata.distributions())
        actual = {canonical(d.metadata["Name"]): d.version for d in installed}
        result["packages"] = differences(snapshot["packages"], actual)
        counts = Counter(canonical(d.metadata["Name"]) for d in installed)
        result["duplicate_packages"] = sorted(name for name, count in counts.items() if count > 1)
        vcs, editables = {}, {}
        for dist in installed:
            direct = json.loads(dist.read_text("direct_url.json") or "{}")
            name = canonical(dist.metadata["Name"])
            if direct.get("vcs_info"):
                vcs[name] = direct["vcs_info"]["commit_id"]
            if direct.get("dir_info", {}).get("editable") is True:
                url = urlsplit(direct.get("url", ""))
                path = Path(unquote(url.path))
                if (url.scheme != "file" or url.netloc not in ("", "localhost") or url.query or url.fragment
                        or not path.is_absolute() or ".." in path.parts):
                    raise ValueError(f"invalid editable file URL for {name}")
                editables[name] = str(path.resolve())
        result["vcs_packages"] = differences(snapshot["vcs_packages"], vcs)
        expected_editables = {}
        result["sources"] = {}
        for source in snapshot["sources"]:
            root = snapshot_source(source["path"], scratch)
            package = SOURCES[source["path"]][0]
            expected_editables[package] = str(root / "python" if package == "sglang" else root)
            drift = source_drift(source, scratch)
            if drift:
                result["sources"][source["path"]] = drift
        result["editables"] = differences(expected_editables, editables)
        check = subprocess.run([sys.executable, "-m", "pip", "check"], text=True, capture_output=True)
        expected = (directory / "pip-check.txt").read_text().splitlines()
        actual_check = check.stdout.strip().splitlines()
        result["pip_check"] = {} if expected == actual_check and check.returncode == 0 else {
            "expected": expected, "actual": actual_check, "stderr": check.stderr, "returncode": check.returncode}
    result["status"] = "mismatch" if any(result.values()) else "match"
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--snapshot", type=Path, required=True)
    parser.add_argument("--scratch", type=Path)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--check-lock", action="store_true", help="validate the repository lock without an installed runtime")
    mode.add_argument("--conda-only", action="store_true")
    args = parser.parse_args()
    if args.check_lock:
        lock = load_snapshot(args.snapshot)
        result = {"status": "match", "schema": lock["schema"], "conda": len(lock["conda"]),
                  "packages": len(lock["packages"]), "sources": len(lock["sources"])}
    else:
        if args.scratch is None:
            parser.error("--scratch is required to inspect an installed environment")
        result = inspect(args.snapshot, args.scratch, conda_only=args.conda_only)
    print(json.dumps(result, indent=2, sort_keys=True))
    return 0 if result["status"] == "match" else 1


if __name__ == "__main__":
    raise SystemExit(main())
