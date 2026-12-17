"""CPU migration/contract tests; native compilation and IPC require HPC."""

import ast
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
from types import ModuleType, SimpleNamespace

import pytest

from slime.utils import bridge060_native as native
from tools import bridge060_tms as tms
from tools import bridge060_preflight as preflight


ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def migration(tmp_path, monkeypatch):
    prefix = tmp_path / tms.ENV_NAME
    prefix.mkdir()
    deps = tmp_path / "deps"
    deps.mkdir()
    path = deps / "preflight-environment-ready.json"
    manifest = deps / "resolved-environment.txt"
    manifest.write_text("# schema=preserved\nother==1\ntorch-memory-saver==0.0.10b1\n")
    digest = tms.sha256(manifest)
    checksum = deps / "resolved-environment.txt.sha256"
    checksum.write_text(f"{digest}  {manifest.name}\n")
    marker = {
        "schema": "bridge060_preflight_environment_v10", "status": "ready_for_bridge060_preflight",
        "environment_name": tms.ENV_NAME, "environment_prefix": str(prefix),
        "resolved_environment": {"manifest": str(manifest), "sha256": digest, "mode": "original"},
        "commits": {"bridge": "unchanged"}, "versions": {"torch": "unchanged"},
    }
    path.write_text(json.dumps(marker))
    state = SimpleNamespace(
        installed=False, changed_other=False, fail_check=False, fail_install=False, commands=[],
        path=path, manifest=manifest, checksum=checksum, marker=marker,
        original_manifest=manifest.read_text(), original_checksum=checksum.read_text(),
    )
    monkeypatch.setattr(tms.sys, "prefix", str(prefix))
    monkeypatch.setattr(tms.metadata, "version", lambda _: tms.TMS_VERSION if state.installed else "0.0.10b1")
    monkeypatch.setitem(tms.sys.modules, "torch", SimpleNamespace(
        __version__="2.13.0+cu129", version=SimpleNamespace(cuda="12.9"),
    ))

    def freeze(_uv, *, exclude_editable=True):
        lines = ["other==2" if state.changed_other else "other==1",
                 tms.TMS_REQUIREMENT if state.installed else "torch-memory-saver==0.0.10b1"]
        return lines if exclude_editable else ["-e /fixed/Megatron-Bridge"] + lines

    def run(argv, **kwargs):
        state.commands.append((argv, kwargs))
        if "install" in argv:
            state.installed = True
            if state.fail_install:
                raise subprocess.CalledProcessError(1, argv)
        if "check" in argv and state.fail_check:
            raise subprocess.CalledProcessError(1, argv)

    monkeypatch.setattr(tms, "freeze", freeze)
    monkeypatch.setattr(tms, "inspect_fresh", lambda: {"commit": tms.TMS_COMMIT, "binaries": "tested"})
    monkeypatch.setattr(tms.subprocess, "run", run)
    monkeypatch.setattr(tms.shutil, "which", lambda _: "/checked/cuda-12.9/bin/nvcc")
    monkeypatch.setattr(tms.subprocess, "check_output", lambda *_a, **_k: "Cuda compilation tools, release 12.9, V12.9.86")
    return state


def test_update_only_installs_pinned_tms_and_preserves_other_marker_fields(migration):
    result = tms.update(migration.path)
    install, options = next(c for c in migration.commands if "install" in c[0])
    assert install[-1] == tms.TMS_REQUIREMENT
    assert "--no-deps" in install and "--no-build-isolation" in install and "--no-cache" in install
    assert options["env"]["TMS_CUDA_MAJOR"] == "12"
    assert options["env"]["CUDA_HOME"] == "/checked/cuda-12.9"
    assert "CUDA_PATH" not in options["env"]
    assert all("sync" not in c[0] for c in migration.commands)
    assert result["commits"] == migration.marker["commits"]
    assert result["versions"] == migration.marker["versions"]
    assert result["resolved_environment"]["mode"] == "original"
    assert result["resolved_environment"]["sha256"] == tms.sha256(migration.manifest)
    assert migration.checksum.read_text().split()[0] == tms.sha256(migration.manifest)
    assert migration.manifest.read_text().startswith("# schema=preserved\nother==1\n")
    assert result["status"] == "ready_for_bridge060_preflight"
    assert len(list(migration.path.parent.glob("tms-records-before-*"))) == 1


def test_second_update_does_not_reinstall(migration):
    tms.update(migration.path)
    migration.commands.clear()
    tms.update(migration.path)
    assert not any("install" in command for command, _ in migration.commands)


def test_build_uses_verified_nvcc_not_stale_cuda_home(migration, monkeypatch):
    monkeypatch.setenv("CUDA_HOME", "/stale/cuda-13")
    monkeypatch.setenv("CUDA_PATH", "/stale/cuda-13")
    tms.update(migration.path)
    _, kwargs = next(c for c in migration.commands if "install" in c[0])
    assert kwargs["env"]["CUDA_HOME"] == "/checked/cuda-12.9"
    assert "CUDA_PATH" not in kwargs["env"]
    assert os.environ["CUDA_HOME"] == "/stale/cuda-13"


def test_retry_can_reinstall_tms_missing_after_failed_install(migration, monkeypatch):
    marker = {**migration.marker, "status": "tms_update_failed"}
    migration.path.write_text(json.dumps(marker))
    real_freeze = tms.freeze

    def freeze(uv, **kwargs):
        lines = real_freeze(uv, **kwargs)
        return lines if migration.installed else [line for line in lines if "torch-memory-saver" not in line]

    def version(_):
        if not migration.installed:
            raise tms.metadata.PackageNotFoundError("torch-memory-saver")
        return tms.TMS_VERSION

    monkeypatch.setattr(tms, "freeze", freeze)
    monkeypatch.setattr(tms.metadata, "version", version)
    assert tms.update(migration.path)["status"] == "ready_for_bridge060_preflight"


@pytest.mark.parametrize("failure", ["fail_check", "fail_install"])
def test_failed_install_or_check_preserves_old_records_and_allows_retry(migration, failure):
    setattr(migration, failure, True)
    with pytest.raises(subprocess.CalledProcessError):
        tms.update(migration.path)
    assert migration.manifest.read_text() == migration.original_manifest
    assert migration.checksum.read_text() == migration.original_checksum
    assert json.loads(migration.path.read_text())["status"] == "tms_update_failed"
    setattr(migration, failure, False)
    assert tms.update(migration.path)["status"] == "ready_for_bridge060_preflight"


@pytest.mark.parametrize("failed_file", ["resolved-environment.txt.sha256", "preflight-environment-ready.json"])
def test_partial_publication_restores_consistent_records_and_can_retry(migration, monkeypatch, failed_file):
    real_write = tms.write_atomic
    failed = False

    def fail_once(path, text):
        nonlocal failed
        if path.name == failed_file and migration.installed and not failed:
            failed = True
            raise OSError("publication failed")
        real_write(path, text)

    monkeypatch.setattr(tms, "write_atomic", fail_once)
    with pytest.raises(OSError, match="publication failed"):
        tms.update(migration.path)
    assert migration.manifest.read_text() == migration.original_manifest
    assert migration.checksum.read_text() == migration.original_checksum
    marker = json.loads(migration.path.read_text())
    assert marker["status"] == "tms_update_failed"
    assert marker["resolved_environment"]["sha256"] == tms.sha256(migration.manifest)
    assert tms.update(migration.path)["status"] == "ready_for_bridge060_preflight"


def test_unrelated_preexisting_drift_does_not_install_or_invalidate_ready(migration):
    migration.changed_other = True
    with pytest.raises(ValueError, match="installed packages differ"):
        tms.update(migration.path)
    assert not migration.commands
    assert json.loads(migration.path.read_text())["status"] == "ready_for_bridge060_preflight"


def test_unrelated_post_install_drift_is_not_published(migration, monkeypatch):
    run = tms.subprocess.run

    def mutate_other(argv, **kwargs):
        run(argv, **kwargs)
        if "install" in argv:
            migration.changed_other = True

    monkeypatch.setattr(tms.subprocess, "run", mutate_other)
    with pytest.raises(ValueError, match="non-TMS packages"):
        tms.update(migration.path)
    assert migration.manifest.read_text() == migration.original_manifest
    assert json.loads(migration.path.read_text())["status"] == "tms_update_failed"


def test_rejects_wrong_environment_and_bad_checksum_before_install(migration, monkeypatch):
    with monkeypatch.context() as patch:
        patch.setattr(tms.sys, "prefix", "/scratch/envs/unrelated-env")
        with pytest.raises(ValueError, match=f"use {tms.ENV_NAME}/bin/python"):
            tms.update(migration.path)
    migration.checksum.write_text("wrong hash")
    with pytest.raises(ValueError, match="do not agree"):
        tms.update(migration.path)
    assert not migration.commands


@pytest.mark.parametrize("spelling", ["torch_memory_saver", "torch-memory-saver", "torch.memory.saver"])
def test_requirement_filter_normalizes_tms_only(spelling):
    tms.require_tms_only_change(["a==1", f"{spelling}==0.0.10b1"], ["a==1", tms.TMS_REQUIREMENT])
    with pytest.raises(ValueError, match="non-TMS"):
        tms.require_tms_only_change(["a==1", f"{spelling}==0.0.10b1"], ["a==2", tms.TMS_REQUIREMENT])


@pytest.fixture
def native_install(tmp_path, monkeypatch):
    monkeypatch.setattr(tms.sys, "prefix", str(tmp_path))
    torch = SimpleNamespace(__version__="2.13.0+cu129", version=SimpleNamespace(cuda="12.9"))
    monkeypatch.setitem(tms.sys.modules, "torch", torch)
    state = SimpleNamespace(version=tms.TMS_VERSION, commit=tms.TMS_COMMIT, major=12, torch=torch, loaded=[])
    package = ModuleType("torch_memory_saver")
    package.__path__ = []
    utils = ModuleType("torch_memory_saver.utils")

    def resolve(stem):
        path = tmp_path / f"{stem}_cu{state.major}.abi3.so"
        path.write_bytes(b"fake binary")
        return path

    utils.get_binary_path_from_package = resolve
    monkeypatch.setitem(tms.sys.modules, "torch_memory_saver", package)
    monkeypatch.setitem(tms.sys.modules, "torch_memory_saver.utils", utils)
    monkeypatch.setattr(tms.metadata, "distribution", lambda _: SimpleNamespace(
        version=state.version, read_text=lambda _: json.dumps({
            "url": tms.TMS_REPOSITORY, "vcs_info": {"commit_id": state.commit},
        }),
    ))

    def cdll(path):
        state.loaded.append(path)
        return SimpleNamespace(tms_get_interesting_region=object(), tms_pause=object(), tms_resume=object())

    monkeypatch.setattr(native.ctypes, "CDLL", cdll)
    return state


def test_native_contract_selects_cu12_and_hashes_both_libraries(native_install):
    result = tms.inspect_installation()
    assert result["commit"] == tms.TMS_COMMIT
    assert result["cuda_major"] == 12  # Torch 2.13 does not mean CUDA 13.
    assert len(native_install.loaded) == 2
    for record in result["binaries"].values():
        assert "_cu12." in record["path"]
        assert record["sha256"] == hashlib.sha256(b"fake binary").hexdigest()


@pytest.mark.parametrize("field,value", [("version", "0.0.10b1"), ("commit", "wrong"), ("major", 13)])
def test_native_contract_rejects_wrong_package_or_binary(native_install, field, value):
    setattr(native_install, field, value)
    with pytest.raises(ValueError):
        tms.inspect_installation()


def test_native_contract_rejects_wrong_torch_before_loading_libraries(native_install):
    native_install.torch.version.cuda = "13.0"
    with pytest.raises(ValueError, match="existing Torch"):
        tms.inspect_installation()
    assert not native_install.loaded


def test_native_contract_requires_the_pause_resume_symbols(native_install, monkeypatch):
    monkeypatch.setattr(native.ctypes, "CDLL", lambda _: SimpleNamespace(tms_get_interesting_region=object()))
    with pytest.raises(AttributeError, match="tms_pause"):
        tms.inspect_installation()


def test_actor_resolver_changes_qwen38_only(native_install):
    path = ROOT / "slime/ray/actor_group.py"
    function = next(n for n in ast.parse(path.read_text()).body
                    if isinstance(n, ast.FunctionDef) and n.name == "_train_tms_preload_path")
    scope = {"os": os}
    exec(compile(ast.Module(body=[function], type_ignores=[]), str(path), "exec"), scope)
    tms.sys.modules["torch_memory_saver"].__file__ = "/legacy/site-packages/torch_memory_saver/__init__.py"
    resolver = scope["_train_tms_preload_path"]
    assert resolver(SimpleNamespace()) == "/legacy/site-packages/torch_memory_saver_hook_mode_preload.abi3.so"
    path = resolver(SimpleNamespace(custom_model_provider_path=(
        "tools.qwen38_27b_bridge.qwen38_27b_bridge_model_provider"
    )))
    assert path.endswith("torch_memory_saver_hook_mode_preload_cu12.abi3.so")


def test_preflight_requires_and_validates_tms_record(monkeypatch):
    with pytest.raises(ValueError, match="missing the TMS"):
        preflight._validate_tms_environment({})
    observed = {"commit": tms.TMS_COMMIT, "binaries": {"preload": {"sha256": "actual"}}}
    monkeypatch.setattr(native, "inspect_tms_installation", lambda: observed)
    assert preflight._validate_tms_environment({"torch_memory_saver": observed}) == observed
    with pytest.raises(ValueError, match="drifted"):
        preflight._validate_tms_environment({"torch_memory_saver": {**observed, "binaries": "tampered"}})


def test_tms_inspector_and_hash_are_shared_runtime_functions():
    assert tms.inspect_installation is native.inspect_tms_installation
    assert tms.sha256 is native.sha256
    assert tms.TMS_REQUIREMENT == native.TMS_REQUIREMENT


def test_tms_direct_script_help_without_project_pythonpath(tmp_path):
    result = subprocess.run(
        [sys.executable, str(ROOT / "tools/bridge060_tms.py"), "--help"],
        cwd=tmp_path, env={**os.environ, "PYTHONPATH": ""},
        text=True, capture_output=True, check=True,
    )
    assert "--component" in result.stdout


def test_native_inspector_import_does_not_load_torch_or_installer_tools():
    code = (
        "import sys; import slime.utils.bridge060_native; "
        "assert not any(name in sys.modules for name in "
        "('torch', 'torch_memory_saver', 'apex', 'tools.bridge060_tms', "
        "'tools.bridge060_apex', 'tools.bridge060_preflight'))"
    )
    subprocess.run([sys.executable, "-c", code], cwd=ROOT, check=True)


def test_setup_routes_tms_only_before_any_environment_mutation():
    source = (ROOT / "scripts/setup_slime_bridge_060_env.sh").read_text()
    start = source.index('if [ "${BRIDGE060_TMS_ONLY:-0}" = 1 ]; then')
    end = source.index("\nfi", start)
    assert source.index("flock -n 9") < start < source.index('if [ -f "${READY_MARKER}" ]')
    assert 'update --ready-marker "$READY_MARKER"' in source[start:end]
    assert "verify_training_environment" in source[start:end]
    assert "exit 0" in source[start:end]
    assert source.index("export TMS_CUDA_MAJOR=12") < source.index('"${UV_BIN}" pip sync')
    assert '"${PYTHON_BIN}" "${TMS_TOOL}" update --ready-marker "${READY_MARKER_TMP}"' in source


@pytest.mark.parametrize("component", ["tms", "apex"])
@pytest.mark.parametrize("fail", [None, "update", "verify", "imports"])
def test_real_setup_package_only_entry_inherits_exclusive_lock_and_exits(tmp_path, component, fail):
    from tests.test_setup_environment_ownership import make_ready_site, run_setup

    prefix, deps, ready, env = make_ready_site(tmp_path)
    env[f"BRIDGE060_{component.upper()}_ONLY"] = "1"
    if fail:
        env["TEST_FAIL"] = component if fail == "update" else fail
    before = ready.read_bytes()
    result = run_setup(env)
    assert (result.returncode == 0) == (fail is None), result.stderr
    stages = [component, "verify", "imports"]
    expected = stages[:stages.index(env["TEST_FAIL"]) + 1] if fail else stages
    assert Path(env["TEST_CALLS"]).read_text().splitlines() == expected
    assert ready.read_bytes() == before
    assert (prefix / "conda-meta/history").read_text() == "preserve me"
    if not fail:
        assert json.loads((deps / "snapshot-verification.json").read_text()) == {"stage": "verify"}
        assert json.loads((deps / "cpu-imports-verification.json").read_text()) == {"stage": "imports"}


def test_runtime_requires_updated_tms_before_model_startup():
    source = (ROOT / "slime/utils/qwen38_runtime.py").read_text()
    assert source.index('if not marker.get("torch_memory_saver")') < source.index("    import train\n")
    rollout = (ROOT / "slime/ray/rollout.py").read_text()
    assert 'env_vars["SLIME_QWEN38_TMS_PRELOAD"] = "1"' in rollout
