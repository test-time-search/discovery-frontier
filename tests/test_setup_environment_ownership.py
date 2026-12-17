import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess

import pytest


ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts/setup_slime_bridge_060_env.sh"


def make_site(tmp_path):
    name = "shared-research"
    root = tmp_path / "micromamba"
    prefix = root / "envs" / name
    deps = tmp_path / "deps"
    deps.mkdir()
    (prefix / "conda-meta").mkdir(parents=True)
    (prefix / "conda-meta/history").write_text("preserve me")
    ready = deps / "preflight-environment-ready.json"
    env = {
        "PATH": "/usr/bin:/bin", "HOME": str(tmp_path), "SLIME_ENV_NAME": name,
        "MAMBA_ROOT_PREFIX": str(root), "DEPS_ROOT": str(deps), "SCRATCH_BASE": str(tmp_path),
        "MAMBA_EXE": str(tmp_path / "not-installed"),
    }
    return prefix, deps, ready, env


@pytest.fixture
def site(tmp_path):
    return make_site(tmp_path)


def run_setup(env):
    return subprocess.run(["bash", str(SCRIPT)], env=env, capture_output=True, text=True, timeout=10)


def write_ready(ready, prefix, deps):
    manifest = deps / "resolved-environment.txt"
    ready.write_text(json.dumps({
        "schema": "bridge060_preflight_environment_v10", "environment_name": prefix.name,
        "environment_prefix": str(prefix), "dependencies_root": str(deps),
        "status": "ready_for_bridge060_preflight",
        "resolved_environment": {"manifest": str(manifest), "sha256": hashlib.sha256(
            (ROOT / "environments" / manifest.name).read_bytes()).hexdigest()},
    }))


@pytest.mark.parametrize("mode", ["normal", "BRIDGE060_TMS_ONLY", "BRIDGE060_APEX_ONLY"])
def test_setup_refuses_an_unrelated_conda_prefix_before_mutation(site, mode):
    prefix, deps, ready, env = site
    if mode != "normal":
        env[mode] = "1"
    result = run_setup(env)
    assert result.returncode != 0
    assert "no matching ownership record" in result.stderr
    assert (prefix / "conda-meta/history").read_text() == "preserve me"
    assert not (prefix / ".discovery-frontier-owner").exists()
    assert not ready.exists()
    assert not (deps / "resolved-environment.txt").exists()


@pytest.mark.parametrize("collision", ["different-deps", "different-prefix", "stale-ready", "symlink"])
def test_setup_rejects_path_and_marker_collisions(site, collision):
    prefix, deps, ready, env = site
    if collision == "symlink":
        other = deps / "foreign"
        prefix.rename(other)
        prefix.symlink_to(other, target_is_directory=True)
    elif collision == "different-deps":
        (prefix / ".discovery-frontier-owner").write_text(f"{prefix}\n{deps}/other\n")
    elif collision == "different-prefix":
        write_ready(ready, prefix.parent.parent / prefix.name, deps)
    else:
        write_ready(ready, prefix, deps)
    before = ready.read_bytes() if ready.exists() else None
    result = run_setup(env)
    assert result.returncode != 0
    assert any(message in result.stderr for message in
               ["different installation", "no matching ownership record", "symbolic link"])
    assert (prefix / "conda-meta/history").read_text() == "preserve me"
    if before is not None:
        assert ready.read_bytes() == before


def test_matching_ready_marker_and_editable_bridge_cannot_replace_owner(site):
    prefix, deps, ready, env = site
    write_ready(ready, prefix, deps)
    editable = prefix / "lib/python3.12/site-packages/megatron_bridge-0.6.0.dist-info/direct_url.json"
    editable.parent.mkdir(parents=True)
    editable.write_text(json.dumps({"url": (deps / "Megatron-Bridge").as_uri(),
                                    "dir_info": {"editable": True}}))
    before = ready.read_bytes()
    result = run_setup(env)
    assert result.returncode != 0 and "no matching ownership record" in result.stderr
    assert not (prefix / ".discovery-frontier-owner").exists()
    assert ready.read_bytes() == before
    assert (prefix / "conda-meta/history").read_text() == "preserve me"


def make_ready_site(tmp_path):
    """Use real lock bytes and setup scripts, replacing only the target interpreter."""
    prefix, deps, ready, env = make_site(tmp_path)
    (prefix / ".discovery-frontier-owner").write_text(f"{prefix}\n{deps}\n")
    for name in ("resolved-environment.txt", "resolved-environment.txt.sha256"):
        shutil.copyfile(ROOT / "environments" / name, deps / name)
    write_ready(ready, prefix, deps)
    (deps / "cpu-scientific").mkdir()
    env["TEST_REPO"] = str(ROOT)
    env["TEST_CALLS"] = str(tmp_path / "calls")
    python = prefix / "bin/python"
    python.parent.mkdir()
    python.write_text(r'''#!/usr/bin/env python3
import fcntl, json, os, sys
from pathlib import Path
env = os.environ
root, deps = Path(env["TEST_REPO"]), Path(env["DEPS_ROOT"])
tool, args = Path(sys.argv[1]), sys.argv[2:]
# Independent opens must see the inherited setup lock held even during checks.
assert os.path.samestat(os.fstat(9), os.stat(deps / "environment.lock"))
with (deps / "environment.lock").open() as lock:
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        pass
    else:
        raise AssertionError("setup lock was not held")
if tool == root / "tools/bridge060_tms.py":
    stage = "apex" if "--component" in args else "tms"
    marker = Path(env["TEST_MARKER"])
    assert args == ["update"] + (["--component", "apex"] if stage == "apex" else []) + ["--ready-marker", str(marker)]
    assert json.loads(marker.read_text())["status"] == "ready_for_bridge060_preflight"
elif tool == root / "tools/verify_environment.py":
    stage = "verify"
    assert args == ["--snapshot", str(root / "environments"), "--scratch", env["SCRATCH_BASE"]]
elif tool == root / "tools/check_environment_imports.py":
    stage = "imports"
    assert args == ["--ready-marker", env["TEST_MARKER"]] and env["CUDA_VISIBLE_DEVICES"] == ""
    assert Path(env["PATH"].split(":")[0]) == Path(sys.argv[0]).parent
elif tool == root / "scripts/check_cpu_scientific.py":
    stage = "solvers"
    assert args == [str(deps / "cpu-scientific")]
else:
    raise AssertionError(sys.argv)
with open(env["TEST_CALLS"], "a") as calls:
    print(stage, file=calls)
print(json.dumps({"stage": stage}))
if env.get("TEST_FAIL") == stage:
    sys.exit(9)
''')
    python.chmod(0o755)
    env["TEST_MARKER"] = str(ready)
    return prefix, deps, ready, env


@pytest.mark.parametrize("fail", [None, "verify", "imports", "solvers"])
def test_existing_environment_rechecks_without_rebuilding_or_replacing_ready(tmp_path, fail):
    prefix, deps, ready, env = make_ready_site(tmp_path)
    protected = [ready, deps / "resolved-environment.txt", deps / "resolved-environment.txt.sha256",
                 prefix / ".discovery-frontier-owner", prefix / "conda-meta/history", prefix / "bin/python"]
    before = [(p.stat().st_ino, p.stat().st_mtime_ns, p.read_bytes()) for p in protected]
    if fail:
        env["TEST_FAIL"] = fail
    result = run_setup(env)
    assert (result.returncode == 0) == (fail is None), result.stderr
    expected = ["verify", "imports", "solvers"]
    assert Path(env["TEST_CALLS"]).read_text().splitlines() == (
        expected[:expected.index(fail) + 1] if fail else expected)
    assert before == [(p.stat().st_ino, p.stat().st_mtime_ns, p.read_bytes()) for p in protected]
    assert ("[bridge060-build] reusing" in result.stdout) == (fail is None)
    if fail in ("verify", "imports"):
        assert not (deps / "snapshot-verification.json").exists()
        assert not (deps / "cpu-imports-verification.json").exists()


@pytest.mark.parametrize("damage", ["python", "ready", "manifest", "checksum", "status", "digest", "path",
                                     "owner-link", "ready-link", "manifest-link"])
def test_invalid_installs_fail_before_target_interpreter_runs(tmp_path, damage):
    prefix, deps, ready, env = make_ready_site(tmp_path)
    manifest = deps / "resolved-environment.txt"
    if damage in ("python", "ready"):
        (ready if damage == "ready" else prefix / "bin/python").unlink()
    elif damage in ("manifest", "checksum"):
        (manifest if damage == "manifest" else deps / "resolved-environment.txt.sha256").write_text("drift")
    elif damage.endswith("-link"):
        target = {"owner-link": prefix / ".discovery-frontier-owner", "ready-link": ready,
                  "manifest-link": manifest}[damage]
        target.rename(tmp_path / "other")
        target.symlink_to(tmp_path / "other")
    else:
        record = json.loads(ready.read_text())
        if damage == "status":
            record["status"] = "building"
        elif damage == "digest":
            record["resolved_environment"]["sha256"] = "0" * 64
        else:
            record["resolved_environment"]["manifest"] = str(tmp_path / "other")
        ready.write_text(json.dumps(record))
    before = ready.read_bytes() if ready.exists() else None
    result = run_setup(env)
    assert result.returncode != 0
    assert "set MAMBA_EXE" not in result.stderr
    assert not Path(env["TEST_CALLS"]).exists()
    assert (ready.read_bytes() if ready.exists() else None) == before


@pytest.mark.parametrize("leftover", ["Megatron-Bridge", "sglang", "resolved-environment.txt", "ready"])
def test_fresh_prefix_refuses_partial_dependencies_or_stale_marker(site, leftover):
    prefix, deps, ready, env = site
    prefix.rename(deps / "saved-prefix")
    if leftover == "ready":
        write_ready(ready, prefix, deps)
    else:
        (deps / leftover).write_text("preserve")
    result = run_setup(env)
    assert result.returncode != 0
    assert not prefix.exists()
    if leftover == "ready":
        assert "requires its original environment" in result.stderr
        assert ready.exists()
    else:
        assert "refusing to overwrite" in result.stderr
        assert (deps / leftover).read_text() == "preserve"
        assert not ready.exists()


@pytest.mark.parametrize("fail", [None, "tms", "apex", "verify", "imports", "solvers"])
def test_fresh_setup_publishes_marker_only_after_all_checks(tmp_path, fail):
    prefix, deps, ready, env = make_ready_site(tmp_path)
    temporary = ready.rename(deps / "ready.tmp")
    env.update(TEST_MARKER=str(temporary), TEST_FAIL=fail or "", READY_MARKER_TMP=str(temporary),
               READY_MARKER=str(ready), PYTHON_BIN=str(prefix / "bin/python"), REPO_ROOT=str(ROOT),
               TMS_TOOL=str(ROOT / "tools/bridge060_tms.py"), VERIFIER=str(ROOT / "tools/verify_environment.py"),
               LOCK_DIR=str(ROOT / "environments"))
    # Start with the same temporary marker as a completed GPU build. Run the
    # unmodified publication block and its verifier without cloning or building.
    script = SCRIPT.read_text()
    verify = script.split("verify_training_environment() {", 1)[1].split("\n}", 1)[0]
    final = script[script.index('"${PYTHON_BIN}" "${TMS_TOOL}" update --ready-marker "${READY_MARKER_TMP}"'):]
    shell = ('set -Eeuo pipefail\nexec 9>"$DEPS_ROOT/environment.lock"\nflock -n 9\n'
             'verify_training_environment() {' + verify + '\n}\n' + final)
    result = subprocess.run(["bash", "-c", shell], env=env, text=True, capture_output=True, timeout=10)
    assert (result.returncode == 0) == (fail is None), result.stderr
    stages = ["tms", "apex", "verify", "imports", "solvers"]
    assert Path(env["TEST_CALLS"]).read_text().splitlines() == (stages[:stages.index(fail) + 1] if fail else stages)
    assert ready.exists() == (fail is None)
