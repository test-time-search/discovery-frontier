"""No network/GPU/environment mutations: validate the environment lock contract."""
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys
from types import SimpleNamespace

import pytest

from tools import verify_environment as verify
from tools import install_sglang_locked as sglang_install

ROOT = Path(__file__).resolve().parents[1]
LOCK_ROOT = ROOT / "environments"


def test_snapshot_checksums_and_complete_counts():
    snapshot = verify.load_snapshot(LOCK_ROOT)
    assert len(snapshot["packages"]) == 308
    assert snapshot["python"] == "3.12.14"
    explicit = (LOCK_ROOT / "conda-linux-64.lock").read_text().splitlines()
    assert "@EXPLICIT" in explicit
    artifacts = [line for line in explicit if line.startswith("https://")]
    assert len(artifacts) == len(snapshot["conda"])
    assert all(len(line.rsplit("#", 1)[-1]) == 32 for line in artifacts)


@pytest.fixture(autouse=True)
def isolate_paths(monkeypatch):
    for key in ("SLIME_ENV_NAME", "MAMBA_ROOT_PREFIX", "DEPS_ROOT"):
        monkeypatch.delenv(key, raising=False)


@pytest.fixture
def lock(tmp_path):
    return shutil.copytree(LOCK_ROOT, tmp_path / "environments")


def rehash(lock, name):
    digest = hashlib.sha256((lock / name).read_bytes()).hexdigest()
    sums = lock / "SHA256SUMS"
    lines = [line if line.split()[1] != name else f"{digest}  {name}" for line in sums.read_text().splitlines()]
    sums.write_text("\n".join(lines) + "\n")


def test_check_lock_is_standalone(tmp_path):
    result = subprocess.run([sys.executable, "-I", "-B", "-S", str(ROOT / "tools/verify_environment.py"),
                             "--snapshot", str(LOCK_ROOT), "--check-lock"],
                            cwd=tmp_path, capture_output=True, text=True, check=True)
    assert json.loads(result.stdout) == {"status": "match", "schema": "discovery_frontier_environment_v1",
                                         "conda": 41, "packages": 308, "sources": 3}
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize("name", sorted(verify.LOCK_FILES))
def test_checksum_tampering_fails(lock, name):
    with (lock / name).open("a") as out:
        out.write("extra")
    with pytest.raises(ValueError, match="checksum mismatch"):
        verify.load_snapshot(lock)


@pytest.mark.parametrize("bad", ["missing", "duplicate", "../other", "/tmp/other"])
def test_checksum_list_is_exact(lock, bad):
    sums = lock / "SHA256SUMS"
    lines = sums.read_text().splitlines()
    if bad == "missing":
        lines.pop()
    else:
        lines.append(lines[0] if bad == "duplicate" else f"{'0' * 64}  {bad}")
    sums.write_text("\n".join(lines))
    with pytest.raises(ValueError, match="missing checksums|duplicate lock file"):
        verify.load_snapshot(lock)


@pytest.mark.parametrize("name", ["SHA256SUMS", "snapshot.json"])
def test_lock_symlinks_are_rejected(lock, name):
    path = lock / name
    path.unlink()
    path.symlink_to(LOCK_ROOT / name)
    with pytest.raises(ValueError, match="regular file|checksum mismatch"):
        verify.load_snapshot(lock)


@pytest.mark.parametrize("change,reason", [
    (lambda s: s.update(schema="unsupported"), "schema"),
    (lambda s: s["packages"].update(pip="0.0.0"), "version differs"),
    (lambda s: s["conda"].update(python=[s["python"], "wrong-build"]), "Conda artifact"),
    (lambda s: s["vcs_packages"].update(apex="0" * 40), "source pins"),
    (lambda s: s["sources"][0].update(commit="0" * 40), "source revision"),
    (lambda s: s["sources"][0].update(path="../Megatron-Bridge"), "source list"),
    (lambda s: s["sources"][0].update(overlay_sha256={}), "source overlay"),
    (lambda s: s["sources"][0].pop("overlay_sha256"), "malformed environment lock"),
])
def test_rehashed_inconsistent_snapshot_fails(lock, change, reason):
    snapshot = verify.load_snapshot(lock)
    change(snapshot)
    (lock / "snapshot.json").write_text(json.dumps(snapshot))
    rehash(lock, "snapshot.json")
    with pytest.raises(ValueError, match=reason):
        verify.load_snapshot(lock)


@pytest.mark.parametrize("name,reason", [
    ("sglang-build-constraints.txt", "build constraints"),
    ("resolved-environment.txt.sha256", "does not match"),
    ("pip-check.txt", "clean pip check"),
])
def test_rehashed_inconsistent_build_inputs_fail(lock, name, reason):
    (lock / name).write_text("invalid")
    rehash(lock, name)
    with pytest.raises(ValueError, match=reason):
        verify.load_snapshot(lock)


@pytest.mark.parametrize("path", ["/sglang", "../sglang", "sglang/..", "old/deps/sglang", "sglang//", ""])
def test_source_path_must_be_a_known_relative_checkout(path, tmp_path):
    with pytest.raises(ValueError, match="invalid source path"):
        verify.snapshot_source(path, tmp_path)


def test_custom_site_paths_and_nested_symlink_guard(tmp_path, monkeypatch):
    deps = tmp_path / "custom"
    monkeypatch.setenv("DEPS_ROOT", str(deps))
    monkeypatch.setenv("SLIME_ENV_NAME", "alternate")
    assert verify.environment_prefix(tmp_path) == tmp_path / "micromamba/envs/alternate"
    path = "Megatron-Bridge/3rdparty/Megatron-LM"
    assert verify.snapshot_source(path, tmp_path) == deps / path
    (deps / "Megatron-Bridge").mkdir(parents=True)
    (deps / "Megatron-Bridge/3rdparty").symlink_to(tmp_path)
    with pytest.raises(ValueError, match="symlink in source path"):
        verify.snapshot_source(path, tmp_path)


def test_exact_source_overlays_required(tmp_path, monkeypatch):
    source = verify.load_snapshot(LOCK_ROOT)["sources"][0]
    root = verify.snapshot_source(source["path"], tmp_path)
    root.mkdir(parents=True)
    status = [" M pyproject.toml", " M uv.lock"]
    monkeypatch.setattr(subprocess, "check_output", lambda args, **kwargs:
                        source["commit"] if "rev-parse" in args else "\n".join(status))
    for name in source["overlay_sha256"]:
        (root / name).write_bytes(b"reviewed")
        source["overlay_sha256"][name] = hashlib.sha256(b"reviewed").hexdigest()
    assert verify.source_drift(source, tmp_path) == {}
    status.append(" M extra.py")
    assert verify.source_drift(source, tmp_path)["status"] == status
    status.pop()
    (root / "uv.lock").write_bytes(b"changed")
    assert verify.source_drift(source, tmp_path) == {"overlay_mismatch": "uv.lock"}
    (root / "uv.lock").unlink()
    (root / "uv.lock").symlink_to(root / "pyproject.toml")
    assert verify.source_drift(source, tmp_path) == {"overlay_mismatch": "uv.lock"}


def test_installed_environment_checks_versions_duplicates_and_pip_exit_code(tmp_path, monkeypatch):
    snapshot = verify.load_snapshot(LOCK_ROOT)
    prefix = verify.environment_prefix(tmp_path)
    conda_meta = prefix / "conda-meta"
    conda_meta.mkdir(parents=True)
    for name, (version, build) in snapshot["conda"].items():
        (conda_meta / f"{name}.json").write_text(json.dumps({"name": name, "version": version, "build": build}))
    monkeypatch.setattr(sys, "prefix", str(prefix))
    monkeypatch.setattr(verify.platform, "python_version", lambda: snapshot["python"])
    assert verify.inspect(LOCK_ROOT, tmp_path, conda_only=True)["status"] == "match"
    installed = []
    deps = tmp_path / "custom deps"
    monkeypatch.setenv("DEPS_ROOT", str(deps))
    editables = {"megatron-bridge": deps / "Megatron-Bridge",
                 "megatron-core": deps / "Megatron-Bridge/3rdparty/Megatron-LM",
                 "sglang": deps / "sglang/python"}
    direct_urls = {name: {"dir_info": {"editable": True}, "url": path.as_uri()} for name, path in editables.items()}
    direct_urls.update({name: {"vcs_info": {"commit_id": commit}} for name, commit in snapshot["vcs_packages"].items()})
    for name, version in snapshot["packages"].items():
        installed.append(SimpleNamespace(metadata={"Name": name}, version=version,
                                         read_text=lambda key, name=name: json.dumps(direct_urls.get(name, {}))))
    monkeypatch.setattr(verify.metadata, "distributions", lambda: installed)
    monkeypatch.setattr(verify, "source_drift", lambda *_: {})
    check = subprocess.CompletedProcess([], 0, "No broken requirements found.\n", "")
    monkeypatch.setattr(subprocess, "run", lambda *a, **kw: check)
    assert verify.inspect(LOCK_ROOT, tmp_path)["status"] == "match"
    direct_urls["sglang"]["url"] = (deps / "sglang").as_uri()
    direct_urls["megatron-bridge"]["dir_info"]["editable"] = False
    direct_urls["megatron-core"]["url"] = (tmp_path / "unrelated").as_uri()
    failure = verify.inspect(LOCK_ROOT, tmp_path)
    assert failure["status"] == "mismatch" and failure["editables"].keys() == editables.keys()
    for name, path in editables.items():
        direct_urls[name] = {"dir_info": {"editable": True}, "url": path.as_uri()}
    direct_urls["sglang"]["url"] = "file:///tmp/deps/%2E%2E/sglang/python"
    with pytest.raises(ValueError, match="editable file URL"):
        verify.inspect(LOCK_ROOT, tmp_path)
    direct_urls["sglang"]["url"] = editables["sglang"].as_uri()
    check.returncode = 1
    failure = verify.inspect(LOCK_ROOT, tmp_path)
    assert failure["status"] == "mismatch" and failure["pip_check"]["returncode"] == 1
    check.returncode = 0
    shutil.copyfile(conda_meta / "python.json", conda_meta / "duplicate.json")
    installed[0].version = "wrong"
    installed.append(installed[0])
    failure = verify.inspect(LOCK_ROOT, tmp_path)
    name = installed[0].metadata["Name"]
    assert failure["status"] == "mismatch" and failure["duplicate_conda"] == ["python"]
    assert failure["packages"][name]["actual"] == "wrong" and failure["duplicate_packages"] == [name]


def test_all_drift_directions_are_reported():
    assert verify.canonical("Transformer_Engine.CU12") == "transformer-engine-cu12"
    assert verify.differences({"same": "1", "changed": "2", "missing": "3"},
                              {"same": "1", "changed": "4", "extra": "5"}) == {
        "changed": {"expected": "2", "actual": "4"},
        "extra": {"expected": None, "actual": "5"},
        "missing": {"expected": "3", "actual": None},
    }


def test_portable_manifest_matches_installed_snapshot():
    snapshot = verify.load_snapshot(LOCK_ROOT)
    manifest = (LOCK_ROOT / "resolved-environment.txt").read_text()
    assert "file://" not in manifest and "\n-e " not in manifest
    pins = dict(line.split("==", 1) for line in manifest.splitlines() if "==" in line and not line.startswith("#"))
    assert all(snapshot["packages"][name] == version for name, version in pins.items())
    assert pins["pip"] == "26.2.1"


def test_shell_syntax_and_scratch_entrypoint():
    paths = ["scripts/setup_slime_bridge_060_env.sh",
             "scripts/setup_cache_paths.sh",
             "scripts/repair_sglang_locked.sh"]
    for path in paths:
        subprocess.run(["bash", "-n", str(ROOT / path)], check=True)
    paths = (ROOT / "scripts/setup_cache_paths.sh").read_text()
    assert "export HOME=" not in paths
    assert "config/site_env.sh" in paths
    assert verify.environment_prefix(Path("/scratch/example")) == Path("/scratch/example/micromamba/envs/discovery-frontier")


@pytest.mark.parametrize("path,args", [
    ("scripts/repair_sglang_locked.sh", ["8b"]),
    ("scripts/repair_sglang_locked.sh", ["27b"]),
])
def test_retired_setup_targets_fail_before_environment_setup(tmp_path, path, args):
    scratch = tmp_path / "scratch"
    result = subprocess.run(
        ["/bin/bash", "--noprofile", "--norc", str(ROOT / path), *args],
        env={"PATH": str(tmp_path / "empty-path"), "SCRATCH_BASE": str(scratch),
             "HOME": str(tmp_path), "USER": "snapshot-test"},
        capture_output=True, text=True,
    )
    assert result.returncode == 2, result.stderr
    assert not scratch.exists()


def test_sglang_build_tools_are_separate_from_runtime():
    pins = dict(line.split("==", 1) for line in (LOCK_ROOT / "sglang-build-constraints.txt").read_text().splitlines()
                if line and not line.startswith("#"))
    snapshot = verify.load_snapshot(LOCK_ROOT)
    assert pins == {key: snapshot["packages"][key] for key in pins}
    assert pins["setuptools-scm"] == "10.2.1"


@pytest.fixture
def clean_sglang_snapshot():
    commit = "123456789abcdef0123456789abcdef012345678"
    return {
        "sources": [{"path": "sglang", "commit": commit, "modified": False, "overlay_sha256": {}}],
        "packages": {"sglang": "0.5.0.dev1+g" + commit[:9]},
    }


@pytest.mark.parametrize("commit_ok,dirty", [(False, ""), (True, "python/sglang/runtime.py\n")])
def test_sglang_version_override_refuses_wrong_source(tmp_path, monkeypatch, clean_sglang_snapshot, commit_ok, dirty):
    snapshot = clean_sglang_snapshot
    commit = snapshot["sources"][0]["commit"] if commit_ok else "0" * 40
    monkeypatch.setattr(subprocess, "check_output", lambda argv, **kw: commit if argv[-1] == "HEAD" and "rev-parse" in argv else dirty)
    with pytest.raises(ValueError, match="commit|tracked changes"):
        sglang_install.guarded_source(snapshot, tmp_path)


def test_sglang_clean_pin_supplies_locked_version(tmp_path, monkeypatch, clean_sglang_snapshot):
    snapshot = clean_sglang_snapshot
    monkeypatch.setattr(subprocess, "check_output", lambda argv, **kw: snapshot["sources"][0]["commit"] if "rev-parse" in argv else "")
    root, version = sglang_install.guarded_source(snapshot, tmp_path)
    assert root == tmp_path / "deps/discovery-frontier/sglang"
    assert version == snapshot["packages"]["sglang"]


def test_sglang_modified_pin_requires_reviewed_overlay(tmp_path, monkeypatch):
    snapshot = verify.load_snapshot(LOCK_ROOT)
    source = snapshot["sources"][-1]
    project = verify.snapshot_source(source["path"], tmp_path) / "python/pyproject.toml"
    project.parent.mkdir(parents=True)
    project.write_text("unapproved")
    monkeypatch.setattr(subprocess, "check_output", lambda argv, **kw: source["commit"] if "rev-parse" in argv else " M python/pyproject.toml\n")
    with pytest.raises(ValueError, match="reviewed cu129 overlay"):
        sglang_install.guarded_source(snapshot, tmp_path)


@pytest.mark.parametrize("matching_prefix", [False, True])
def test_sglang_install_uses_shared_snapshot_and_matching_prefix(tmp_path, monkeypatch, matching_prefix):
    snapshot = verify.load_snapshot(LOCK_ROOT)
    version = snapshot["packages"]["sglang"]
    prefix = tmp_path / "micromamba/envs/discovery-frontier" if matching_prefix else tmp_path / "wrong-env"
    monkeypatch.setattr(sglang_install.sys, "prefix", str(prefix))
    monkeypatch.setattr(sglang_install, "guarded_source", lambda snapshot, scratch: (scratch / "sglang", version))
    installs = []
    monkeypatch.setattr(subprocess, "run", lambda command, **kwargs: installs.append(command))
    monkeypatch.setattr(subprocess, "check_output", lambda command, **kwargs: version)
    if not matching_prefix:
        with pytest.raises(ValueError, match="matching scratch environment"):
            sglang_install.install(LOCK_ROOT, tmp_path)
        assert not installs
    else:
        sglang_install.install(LOCK_ROOT, tmp_path)
        command, = installs
        assert command[command.index("--build-constraint") + 1] == str(LOCK_ROOT / "sglang-build-constraints.txt")


@pytest.mark.parametrize("tag", ["8b", "27b"])
def test_cpu_probe_rejects_obsolete_model_selectors(tag):
    result = subprocess.run(
        [sys.executable, str(ROOT / "tools/check_environment_imports.py"), tag],
        capture_output=True, text=True,
    )
    assert result.returncode == 2
    assert "unrecognized arguments" in result.stderr
    assert "CPU_IMPORT_PASS" not in result.stderr


def test_cpu_probe_keeps_dependency_logs_out_of_json(monkeypatch, capsys):
    from tools import check_environment_imports as probe
    fake = SimpleNamespace(__file__=str(Path(sys.prefix) / "module.py"), __version__="2.13.0+cu129",
                           version=SimpleNamespace(cuda="12.9"))
    def noisy_import(name):
        print(f"dependency log: {name}")
        return fake
    monkeypatch.setattr(probe, "import_module", noisy_import)
    monkeypatch.setattr(probe.metadata, "version", lambda name: "locked")
    monkeypatch.setitem(sys.modules, "torch", fake)
    report = probe.check_imports()
    captured = capsys.readouterr()
    assert not captured.out
    assert "dependency log:" in captured.err
    assert json.loads(json.dumps(report))["status"] == "cpu_imports_pass"
    assert report["environment"] == "discovery-frontier"


@pytest.mark.parametrize("origin,reason", [(None, "location"), ("/outside/runtime.py", "location"),
                                            ("in-prefix", "Torch/CUDA")])
def test_cpu_probe_rejects_unknown_origins_and_version_drift(monkeypatch, origin, reason):
    from tools import check_environment_imports as probe
    if origin == "in-prefix":
        origin = str(Path(sys.prefix) / "module.py")
    fake = SimpleNamespace(__file__=origin, __version__="2.13.0+cu129", version=SimpleNamespace(cuda="wrong"))
    monkeypatch.setattr(probe, "import_module", lambda name: fake)
    monkeypatch.setitem(sys.modules, "torch", fake)
    with pytest.raises(RuntimeError, match=reason):
        probe.check_imports()


def test_import_probe_runs_production_preflight_on_bound_marker(tmp_path, monkeypatch):
    from tools import check_environment_imports as probe
    from slime.utils import bridge060_environment as runtime

    monkeypatch.setenv("DEPS_ROOT", str(tmp_path))
    checked = []
    path = tmp_path / "preflight-environment-ready.json"
    path.write_text(json.dumps({"schema": "bridge060_preflight_environment_v10",
                                "status": "ready_for_bridge060_preflight"}))
    with pytest.raises(ValueError, match="scope"):
        probe.check_ready_environment(path)

    marker = {
        "dependencies_root": str(tmp_path),
        "bridge_root": str(tmp_path / "Megatron-Bridge"),
        "sglang_root": str(tmp_path / "sglang"),
        "approved_overlay": {"patch": str(tmp_path / "bridge-text-runtime-overlay.patch")},
        "approved_sglang_overlay": {"patch": str(tmp_path / "sglang-cu129-runtime-overlay.patch")},
        "cuda_contract": {"constraints": str(tmp_path / "cu129-runtime-constraints.txt")},
        "resolved_environment": {"manifest": str(tmp_path / "resolved-environment.txt")},
    }
    monkeypatch.setattr(runtime, "_load_and_validate_ready_marker", lambda p: marker if p == path else None)
    monkeypatch.setattr(runtime, "_validate_installed_environment", checked.append)
    probe.check_ready_environment(path)
    assert checked == [marker]
    marker["approved_overlay"]["patch"] = str(tmp_path.parent / "bridge-text-runtime-overlay.patch")
    with pytest.raises(ValueError, match="unexpected location"):
        probe.check_ready_environment(path)
    marker["sglang_root"] = str(tmp_path.parent / "sglang")
    with pytest.raises(ValueError, match="sglang_root"):
        probe.check_ready_environment(path)
    assert len(checked) == 1
