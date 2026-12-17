"""CPU checks for Apex-only setup; native execution is a separate GPU probe."""

import json
import os
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

import pytest

from slime.utils import bridge060_native as native
from tools import bridge060_apex as apex
from tools import bridge060_preflight as preflight
from tools import bridge060_tms as tms


ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def migration(tmp_path, monkeypatch):
    monkeypatch.setenv("SLIME_ENV_NAME", "test-bridge")
    prefix = tmp_path / "test-bridge"
    prefix.mkdir()
    path = tmp_path / "preflight-environment-ready.json"
    manifest = tmp_path / "resolved-environment.txt"
    manifest.write_text("# original\nother==1\ntorch-memory-saver==fixed\n")
    digest = tms.sha256(manifest)
    checksum = tmp_path / "resolved-environment.txt.sha256"
    checksum.write_text(f"{digest}  {manifest.name}\n")
    marker = {"schema": "bridge060_preflight_environment_v10", "status": "ready_for_bridge060_preflight",
              "environment_name": prefix.name, "environment_prefix": str(prefix),
              "resolved_environment": {"manifest": str(manifest), "sha256": digest},
              "torch_memory_saver": {"commit": "preserved"}, "versions": {"torch": "unchanged"}}
    path.write_text(json.dumps(marker))
    state = SimpleNamespace(installed=False, drift=False, fail=False, commands=[], path=path,
                            marker=marker, manifest=manifest, checksum=checksum)
    monkeypatch.setattr(tms.sys, "prefix", str(prefix))
    monkeypatch.setattr(tms, "_apex_helper", lambda: apex)
    monkeypatch.setitem(tms.sys.modules, "torch", SimpleNamespace(
        __version__="2.13.0+cu129", version=SimpleNamespace(cuda="12.9")))

    def version(_):
        if not state.installed:
            raise tms.metadata.PackageNotFoundError("apex")
        return "0.1"

    def freeze(_uv, *, exclude_editable=True):
        lines = ([apex.APEX_REQUIREMENT] if state.installed else []) + [
            "other==2" if state.drift else "other==1", "torch-memory-saver==fixed"]
        return lines if exclude_editable else ["-e /fixed/Bridge"] + lines

    def run(argv, **kwargs):
        state.commands.append((argv, kwargs))
        if "install" in argv:
            state.installed = True
            if state.fail:
                raise subprocess.CalledProcessError(1, argv)

    monkeypatch.setattr(tms.metadata, "version", version)
    monkeypatch.setattr(tms, "freeze", freeze)
    monkeypatch.setattr(tms, "inspect_fresh", lambda _path: {"commit": apex.APEX_COMMIT})
    monkeypatch.setattr(tms.subprocess, "run", run)
    monkeypatch.setattr(tms.shutil, "which", lambda _: "/checked/cuda-12.9/bin/nvcc")
    monkeypatch.setattr(tms.subprocess, "check_output", lambda *_a, **_kw: "release 12.9, V12.9.86")
    return state


def test_apex_only_build_and_idempotence(migration, monkeypatch):
    monkeypatch.setenv("APEX_ALL_CONTRIB_EXT", "1")
    monkeypatch.setenv("CUDA_HOME", "/stale/cuda-13")
    result = tms.update(migration.path, component="apex")
    argv, kwargs = next(c for c in migration.commands if "install" in c[0])
    assert argv[-1] == apex.APEX_REQUIREMENT
    assert "--no-deps" in argv and "--no-build-isolation" in argv
    env = kwargs["env"]
    assert env["CUDA_HOME"] == "/checked/cuda-12.9"
    assert env["APEX_CPP_EXT"] == env["APEX_CUDA_EXT"] == "1"
    assert env["TORCH_CUDA_ARCH_LIST"] == "9.0"
    assert "APEX_ALL_CONTRIB_EXT" not in env
    assert result["versions"] == migration.marker["versions"]
    assert result["torch_memory_saver"] == migration.marker["torch_memory_saver"]
    assert result["apex"]["commit"] == apex.APEX_COMMIT
    assert result["resolved_environment"]["sha256"] == tms.sha256(migration.manifest)
    assert migration.checksum.read_text().split()[0] == tms.sha256(migration.manifest)
    migration.commands.clear()
    tms.update(migration.path, component="apex")
    assert not any("install" in c[0] for c in migration.commands)


def test_apex_failed_install_can_retry_without_updating_other_packages(migration):
    old = migration.manifest.read_text()
    migration.fail = True
    with pytest.raises(subprocess.CalledProcessError):
        tms.update(migration.path, component="apex")
    assert migration.manifest.read_text() == old
    assert json.loads(migration.path.read_text())["status"] == "apex_update_failed"
    migration.fail = False
    assert tms.update(migration.path, component="apex")["status"] == "ready_for_bridge060_preflight"


def test_apex_refuses_unrelated_drift(migration):
    migration.drift = True
    with pytest.raises(ValueError, match="installed packages differ"):
        tms.update(migration.path, component="apex")
    assert not migration.commands
    with pytest.raises(ValueError, match="non-Apex"):
        apex.require_apex_only_change(["torch==a"], [apex.APEX_REQUIREMENT, "torch==b"])
    with pytest.raises(ValueError, match="unsupported environment component"):
        tms.update(migration.path, component="unknown")


def test_apex_native_symbols_and_source_are_required(tmp_path, monkeypatch):
    monkeypatch.setattr(apex.sys, "prefix", str(tmp_path))
    monkeypatch.setitem(apex.sys.modules, "torch", SimpleNamespace(
        __version__="2.13.0+cu129", version=SimpleNamespace(cuda="12.9")))
    direct = {"url": apex.APEX_REPOSITORY, "vcs_info": {"commit_id": apex.APEX_COMMIT}}
    monkeypatch.setattr(native.metadata, "distribution", lambda _: SimpleNamespace(
        version="0.1", read_text=lambda _: json.dumps(direct)))
    modules = {}
    for name in ("apex_C", "amp_C", "fused_layer_norm_cuda", "fused_weight_gradient_mlp_cuda"):
        path = tmp_path / f"{name}.so"
        path.write_bytes(b"native")
        modules[name] = SimpleNamespace(__file__=str(path), wgrad_gemm_accum_fp32=lambda: None,
                                       wgrad_gemm_accum_fp16=lambda: None)
    monkeypatch.setattr(native.importlib, "import_module", lambda name: modules[name])
    assert len(apex.inspect_installation()["binaries"]) == 4
    modules["fused_weight_gradient_mlp_cuda"].wgrad_gemm_accum_fp32 = None
    with pytest.raises(ValueError, match="missing wgrad"):
        apex.inspect_installation()
    direct["vcs_info"]["commit_id"] = "wrong"
    with pytest.raises(ValueError, match="pinned NVIDIA"):
        apex.inspect_installation()


def test_apex_preflight_checks_native_record(monkeypatch):
    with pytest.raises(ValueError, match="missing the Apex"):
        preflight._validate_apex_environment({})
    observed = {"commit": apex.APEX_COMMIT}
    monkeypatch.setattr(native, "inspect_apex_installation", lambda: observed)
    assert preflight._validate_apex_environment({"apex": observed}) == observed
    with pytest.raises(ValueError, match="drifted"):
        preflight._validate_apex_environment({"apex": {"commit": "wrong"}})


def test_apex_setup_and_runtime_wiring():
    setup = (ROOT / "scripts/setup_slime_bridge_060_env.sh").read_text()
    start = setup.index('if [ "${BRIDGE060_APEX_ONLY:-0}" = 1 ]; then')
    assert setup.index("flock -n 9") < start < setup.index('if [ -f "${READY_MARKER}" ]')
    assert "--component apex" in setup[start:setup.index("\nfi", start)]
    source = (ROOT / "slime/utils/qwen38_runtime.py").read_text()
    assert source.index('if not marker.get("apex")') < source.index("    import train\n")
    snapshot = json.loads((ROOT / "environments/snapshot.json").read_text())
    assert apex.APEX_COMMIT == snapshot["vcs_packages"]["apex"]
    assert "--no-gradient-accumulation-fusion" not in (ROOT / "scripts/models/qwen38-27B.sh").read_text()


def test_documented_native_repairs_run_in_sequence():
    guide = (ROOT / "environments/README.md").read_text(encoding="utf-8")
    tms, apex = guide.split("APEX_JOB=$(sbatch", 1)
    assert "BRIDGE060_TMS_ONLY=1,BRIDGE060_APEX_ONLY=0" in tms
    assert "BRIDGE060_TMS_ONLY=0,BRIDGE060_APEX_ONLY=1" in apex
    assert '--dependency="afterok:${TMS_JOB}"' in apex


def test_apex_inspector_is_the_shared_runtime_function():
    assert apex.inspect_installation is native.inspect_apex_installation
    assert apex.APEX_COMMIT == native.APEX_COMMIT
    assert apex.APEX_REQUIREMENT == native.APEX_REQUIREMENT


def test_apex_rejects_wrong_torch_before_loading_extensions(monkeypatch):
    monkeypatch.setitem(sys.modules, "torch", SimpleNamespace(
        __version__="2.13.0+cu129", version=SimpleNamespace(cuda="13.0")))

    def unexpected_distribution(_):
        raise AssertionError("must validate Torch before inspecting Apex")

    monkeypatch.setattr(native.metadata, "distribution", unexpected_distribution)
    with pytest.raises(ValueError, match="existing Torch"):
        apex.inspect_installation()


def test_apex_direct_script_help_without_project_pythonpath(tmp_path):
    result = subprocess.run(
        [sys.executable, str(ROOT / "tools/bridge060_apex.py"), "--help"],
        cwd=tmp_path, env={**os.environ, "PYTHONPATH": ""},
        text=True, capture_output=True, check=True,
    )
    assert "inspect" in result.stdout
