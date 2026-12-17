"""CPU proofs for moving production validation out of preflight tools."""

from __future__ import annotations

import copy
import hashlib
import inspect
import json
import os
from pathlib import Path
import subprocess
import sys
from types import ModuleType, SimpleNamespace

import pytest

from slime.utils import bridge060_environment as environment
from slime.utils import qwen38_runtime as runtime
from tools import bridge060_preflight as preflight
from tools import bridge060_qwen38_27b_capacity as capacity
from tools.verify_environment import load_snapshot


ROOT = Path(__file__).resolve().parents[1]
SETUP_SCRIPT = ROOT / "scripts" / "setup_slime_bridge_060_env.sh"
RUNTIME_TOOL = ROOT / "slime" / "utils" / "qwen38_runtime.py"
ENVIRONMENT_TOOL = ROOT / "slime" / "utils" / "bridge060_environment.py"


def test_production_validation_import_is_cold_and_independent_of_tools():
    result = subprocess.run(
        [
            sys.executable, "-c",
            "import sys; from types import ModuleType; "
            "sys.modules['tools'] = ModuleType('tools'); "
            "import slime.utils.bridge060_environment; "
            "import slime.utils.bridge060_native; "
            "import slime.utils.qwen38_runtime; "
            "import slime.utils.qwen38_artifact; "
            "assert not any(k.startswith('tools.') or k.split('.')[0] in "
            "('torch', 'ray', 'sglang', 'megatron', 'train', 'safetensors') "
            "for k in sys.modules)",
        ],
        cwd=ROOT, capture_output=True, text=True,
    )
    assert result.returncode == 0, result.stderr


def test_preflight_cli_help_without_repo_pythonpath(tmp_path):
    result = subprocess.run(
        [sys.executable, str(ROOT / "tools" / "bridge060_preflight.py"), "--help"],
        cwd=tmp_path, env={**os.environ, "PYTHONPATH": ""},
        capture_output=True, text=True,
    )
    assert result.returncode == 0, result.stderr


def test_validation_functions_have_one_production_owner():
    for name in (
        "_load_and_validate_ready_marker", "_validate_installed_environment",
        "_resolve_nccl_header_contract", "_resolve_cudnn_header_contract",
        "_resolve_cuda_header_contract", "_validate_tms_environment",
        "_validate_apex_environment",
    ):
        assert getattr(preflight, name) is getattr(environment, name)


@pytest.fixture
def ready_marker(tmp_path, monkeypatch):
    bridge = tmp_path / "bridge"
    mcore = bridge / "3rdparty" / "Megatron-LM"
    sglang = tmp_path / "sglang"
    mcore.mkdir(parents=True)
    (sglang / "python").mkdir(parents=True)
    bridge_files = {}
    for name in ("pyproject.toml", "uv.lock"):
        path = bridge / name
        path.write_text(name)
        bridge_files[name] = hashlib.sha256(path.read_bytes()).hexdigest()
    sglang_project = sglang / "python" / "pyproject.toml"
    sglang_project.write_text("sglang test overlay")
    overlay = copy.deepcopy(environment.EXPECTED_OVERLAY)
    overlay["file_sha256"] = bridge_files
    sg_overlay = copy.deepcopy(environment.EXPECTED_SGLANG_OVERLAY)
    sg_overlay["file_sha256"] = {
        "python/pyproject.toml": hashlib.sha256(sglang_project.read_bytes()).hexdigest(),
    }
    monkeypatch.setattr(environment, "EXPECTED_OVERLAY", overlay)
    monkeypatch.setattr(environment, "EXPECTED_SGLANG_OVERLAY", sg_overlay)

    def file_record(name, text):
        path = tmp_path / name
        path.write_text(text)
        return str(path), hashlib.sha256(path.read_bytes()).hexdigest()

    bridge_patch, bridge_hash = file_record("bridge.patch", "bridge overlay")
    sg_patch, sg_hash = file_record("sglang.patch", "sglang overlay")
    manifest, manifest_hash = file_record("freeze.txt", "test-package==1\n")
    constraints, constraints_hash = file_record(
        "constraints.txt", "\n".join(environment.EXPECTED_CU129_CONSTRAINTS) + "\n",
    )
    marker = {
        "schema": "bridge060_preflight_environment_v10",
        "status": "ready_for_bridge060_preflight",
        "scope": "phase1_bridge_lora_preflight_only",
        "environment_name": environment.EXPECTED_ENV_NAME,
        "environment_prefix": sys.prefix,
        "executables": {"ray": str((Path(sys.prefix) / "bin/ray").resolve())},
        "commits": dict(environment.EXPECTED_COMMITS),
        "approved_overlay": {**overlay, "patch": bridge_patch, "patch_sha256": bridge_hash},
        "approved_sglang_overlay": {**sg_overlay, "patch": sg_patch, "patch_sha256": sg_hash},
        "cuda_contract": {
            **environment.EXPECTED_CUDA_CONTRACT,
            "constraints": constraints, "constraints_sha256": constraints_hash,
        },
        "transformer_engine_build": environment.EXPECTED_TRANSFORMER_ENGINE_BUILD,
        "bridge_root": str(bridge), "sglang_root": str(sglang),
        "versions": {"megatron_bridge": "0.6.0", "flashinfer_python": "0.6.17"},
        "resolved_environment": {"manifest": manifest, "sha256": manifest_hash},
    }
    for component in ("nccl", "cudnn", "cuda"):
        contract = {"component": component, "verified": True}
        marker[f"{component}_header_contract"] = contract
        monkeypatch.setattr(
            environment, f"_resolve_{component}_header_contract",
            lambda value=contract: value,
        )
    roots = {
        str(bridge): ("megatron_bridge", " M pyproject.toml\n M uv.lock\n"),
        str(mcore): ("megatron_core", ""),
        str(sglang): ("sglang", " M python/pyproject.toml\n"),
    }

    def git_output(command, *, text):
        assert command[:2] == ["git", "-C"] and text is True
        component, status = roots[command[2]]
        if command[3:] == ["rev-parse", "HEAD"]:
            return environment.EXPECTED_COMMITS[component] + "\n"
        assert command[3:] == ["status", "--porcelain"]
        return status

    monkeypatch.setattr(environment.subprocess, "check_output", git_output)
    path = tmp_path / "ready.json"
    path.write_text(json.dumps(marker))
    return path, marker


def test_existing_environment_marker_is_accepted_without_regeneration(ready_marker):
    path, marker = ready_marker
    assert environment._load_and_validate_ready_marker(path) == marker
    assert preflight._load_and_validate_ready_marker(path) == marker


@pytest.mark.parametrize(("field", "value", "error"), [
    ("schema", "wrong", "schema"),
    ("status", "updating_tms", "not ready"),
    ("environment_prefix", "/wrong/environment", "does not belong"),
    ("commits", {}, "commit mismatch"),
    ("nccl_header_contract", {}, "NCCL header"),
    ("transformer_engine_build", {}, "Transformer Engine build"),
])
def test_moved_marker_validator_still_rejects_drift(ready_marker, field, value, error):
    path, marker = ready_marker
    marker[field] = value
    path.write_text(json.dumps(marker))
    for validate in (
        environment._load_and_validate_ready_marker,
        preflight._load_and_validate_ready_marker,
    ):
        with pytest.raises(ValueError, match=error):
            validate(path)


def test_moved_marker_validator_rejects_manifest_tampering(ready_marker):
    path, marker = ready_marker
    Path(marker["resolved_environment"]["manifest"]).write_text("changed==1\n")
    with pytest.raises(ValueError, match="manifest digest mismatch"):
        environment._load_and_validate_ready_marker(path)


@pytest.mark.parametrize(("marker", "error"), [
    ({}, "pinned TMS update"),
    ({"torch_memory_saver": {"commit": "present"}}, "requires Apex"),
])
def test_runtime_checks_native_markers_before_importing_training(monkeypatch, marker, error):
    monkeypatch.setattr(environment, "_load_and_validate_ready_marker", lambda _: marker)
    with pytest.raises(RuntimeError, match=error):
        runtime.runtime_probe(ready_marker=ROOT / "not-read.json", project_root=ROOT)


def test_runtime_cli_writes_probe_result(tmp_path, monkeypatch, capsys):
    payload = {
        "schema": runtime.SCHEMA, "scope": runtime.SCOPE,
        "status": "runtime_ready", "model_provider_contract": runtime.MODEL_PROVIDER_CONTRACT,
    }
    calls = []

    def probe(**kwargs):
        calls.append(kwargs)
        return payload

    monkeypatch.setattr(runtime, "runtime_probe", probe)
    result = tmp_path / "runtime-probe.json"
    args = [
        "runtime-probe", "--ready-marker", str(tmp_path / "ready.json"),
        "--project-root", str(ROOT), "--result", str(result),
    ]
    assert runtime.main(args) == 0
    assert calls == [{"ready_marker": tmp_path / "ready.json", "project_root": ROOT}]
    assert json.loads(result.read_text()) == payload
    assert f"RUNTIME_READY result={result.resolve()}" in capsys.readouterr().out


def test_artifact_cli_preserves_existing_validation_output(tmp_path, monkeypatch, capsys):
    from slime.utils import qwen38_artifact

    def validate(path):
        assert path == tmp_path
        return {"artifact_identity": {"tensor_count": 851}}

    monkeypatch.setattr(qwen38_artifact, "validate_shared_artifact", validate)
    monkeypatch.setattr(capacity, "validate_shared_artifact", validate)
    assert capacity._run_validate(SimpleNamespace(shared_artifact=tmp_path)) == 0
    original_output = capsys.readouterr().out
    assert runtime.main(["validate-artifact", "--shared-artifact", str(tmp_path)]) == 0
    assert capsys.readouterr().out == original_output


@pytest.fixture
def runtime_modules(tmp_path, monkeypatch):
    """Stub unavailable HPC packages, retaining real origin/API validation."""
    env_prefix = tmp_path / environment.EXPECTED_ENV_NAME
    bridge_root = tmp_path / "bridge"
    mcore_root = bridge_root / "3rdparty/Megatron-LM"
    sglang_root = tmp_path / "sglang"
    monkeypatch.setenv("CONDA_PREFIX", str(env_prefix))
    marker = {
        "torch_memory_saver": {"commit": "verified-by-environment-check"},
        "apex": {"commit": "verified-by-environment-check"},
        "bridge_root": str(bridge_root), "sglang_root": str(sglang_root),
    }
    marker_path = tmp_path / "ready.json"
    marker_path.write_text(json.dumps(marker))
    calls = []

    def load_marker(path):
        assert path == marker_path.resolve()
        calls.append("marker")
        return marker

    def installed(value):
        assert value == marker
        calls.append("installed")
        return {"pip_check": "passed"}

    monkeypatch.setattr(environment, "_load_and_validate_ready_marker", load_marker)
    monkeypatch.setattr(environment, "_validate_installed_environment", installed)
    modules = {}

    def add(name, origin):
        module = ModuleType(name)
        module.__file__ = str(origin / "__init__.py")
        module.__path__ = [str(origin)]
        modules[name] = module
        monkeypatch.setitem(sys.modules, name, module)
        if "." in name:
            parent, child = name.rsplit(".", 1)
            if parent in modules:
                setattr(modules[parent], child, module)
        return module

    add("megatron", mcore_root)
    bridge = add("megatron.bridge", bridge_root)
    bridge.AutoBridge = object()
    add("megatron.bridge.peft", bridge_root)
    add("megatron.bridge.peft.lora", bridge_root).LoRA = object()
    add("megatron.core", mcore_root)
    add("megatron.training", mcore_root)
    # Deliberately use a namespace sglang root: only concrete SRT origins count.
    add("sglang", sglang_root).__file__ = None
    add("sglang.srt", sglang_root)
    server_args = add("sglang.srt.server_args", sglang_root)
    server_args.ServerArgs = object()
    add("sglang.srt.utils", sglang_root).kill_process_tree = object()
    add("sglang_router", env_prefix)
    add("sglang_router.launch_router", env_prefix).RouterArgs = object()
    for name in ("ray", "datasets", "wandb"):
        add(name, env_prefix)
    add("train", ROOT)
    adapter = add("slime.backends.megatron_utils.model_provider", ROOT)

    def get_provider(args, role):
        import importlib

        assert role == "actor"
        module_name, name = args.custom_model_provider_path.rsplit(".", 1)
        return getattr(importlib.import_module(module_name), name)

    adapter.get_model_provider_func = get_provider
    adapter.wrap_model_provider_with_freeze = lambda provider, args: provider
    monkeypatch.setattr(runtime.importlib.metadata, "version", lambda name: f"pinned-{name}")
    return marker_path, calls, server_args


def test_runtime_probe_checks_actual_module_origins_and_preserves_payload(runtime_modules):
    marker_path, calls, _server_args = runtime_modules
    result = runtime.runtime_probe(ready_marker=marker_path, project_root=ROOT)
    assert calls == ["marker", "installed"]
    assert result["schema"] == "bridge060_qwen38_27b_runtime_v1"
    assert result["scope"] == "qwen38_27b_runtime_imports_and_provider_adapter"
    assert result["status"] == "runtime_ready"
    assert result["model_provider_contract"] == runtime.MODEL_PROVIDER_CONTRACT
    assert result["installed_environment"] == {"pip_check": "passed"}
    assert result["ready_marker_sha256"] == hashlib.sha256(marker_path.read_bytes()).hexdigest()
    assert "sglang" not in result["origins"]
    assert set(result) == {
        "schema", "scope", "status", "ready_marker", "ready_marker_sha256",
        "installed_environment", "origins", "distributions", "model_provider_contract",
    }


def test_runtime_probe_rejects_foreign_sglang_module(runtime_modules):
    marker_path, _calls, server_args = runtime_modules
    server_args.__file__ = "/foreign/sglang/server_args.py"
    with pytest.raises(RuntimeError, match="sglang_server_args imported from unexpected path"):
        runtime.runtime_probe(ready_marker=marker_path, project_root=ROOT)


def test_capacity_modules_are_covered_by_code_freeze_guards():
    capacity = (ROOT / "hpc_bash/preflight_bridge060_qwen38_27b_capacity.slurm").read_text()
    for filename in (
        "bridge060_environment.py", "bridge060_native.py", "qwen38_artifact.py",
    ):
        assert f'"slime/utils/{filename}"' in capacity
    assert capacity.count('"${SHARED_RUNTIME_PATHS[@]}"') == 3
    assert 'sha256sum --check --status "${SHARED_CODE_SHA256_PATH}"' in capacity


def test_bridge060_environment_contract_pins_the_slime_ray_runtime():
    setup_source = SETUP_SCRIPT.read_text(encoding="utf-8")
    common_source = ENVIRONMENT_TOOL.read_text(encoding="utf-8")

    assert 'readonly RAY_VERSION="2.55.1"' in setup_source
    assert 'readonly SGLANG_ROUTER_VERSION="0.3.2"' in setup_source
    # pip sync restores the expanded default extra from the lock. The setup
    # policy and runtime validation must agree even without an online resolver.
    lock = ROOT / "environments"
    packages = load_snapshot(lock)["packages"]
    manifest = (lock / "resolved-environment.txt").read_text().splitlines()
    policy = environment.EXPECTED_OVERLAY["slime_online_runtime_distributions"]
    assert policy == {"ray": "2.55.1", "ray_extra": "default", "sglang-router": "0.3.2"}
    assert "# ray_extra=default" in manifest
    assert '"# ray_extra=default"' in setup_source
    for package in ("ray", "sglang-router"):
        pin = f"{package}=={policy[package]}"
        assert packages[package] == policy[package]
        assert pin in manifest and pin in environment.EXPECTED_CU129_CONSTRAINTS
    for dependency in ("aiohttp", "aiohttp-cors", "colorful", "grpcio", "opencensus",
                       "opentelemetry-sdk", "opentelemetry-exporter-prometheus", "opentelemetry-proto",
                       "prometheus-client", "py-spy", "pydantic", "requests", "smart-open", "virtualenv"):
        assert f"{dependency}=={packages[dependency]}" in manifest
    assert '"sglang-router==${SGLANG_ROUTER_VERSION}"' in setup_source
    assert '"ray==${RAY_VERSION}"' in setup_source
    assert '"schema": "bridge060_preflight_environment_v10"' in setup_source
    assert '"ray": ray_version' in setup_source
    assert '"ray": str(ray_origin)' in setup_source
    assert '"sglang_router": str(sglang_router_origin)' in setup_source
    assert '"ray": str(ray_executable)' in setup_source

    assert '"runtime_policy_schema": "bridge060_text_runtime_cu129_v10"' in common_source
    assert '"ray==2.55.1"' in common_source
    assert '"sglang-router==0.3.2"' in common_source
    assert '"ray": importlib.metadata.version("ray")' in common_source
    assert '"ray": str(Path(inspect.getfile(ray)).resolve())' in common_source
    assert '"sglang_router": str(Path(inspect.getfile(sglang_router)).resolve())' in common_source
    assert 'marker.get("executables") != {"ray": str(ray_executable)}' in common_source


def test_runtime_probe_attests_concrete_sglang_modules_not_namespace_package():
    source = RUNTIME_TOOL.read_text(encoding="utf-8")

    assert "    import sglang\n" not in source
    assert '"sglang": _module_origin(sglang)' not in source
    assert '"sglang_server_args": _module_origin(sglang_server_args)' in source
    assert '"sglang_utils": _module_origin(sglang_utils)' in source
    assert 'for label in ("sglang_server_args", "sglang_utils"):' in source


def test_runtime_probe_exercises_full_custom_provider_adapter_contract():
    calls = []

    def get_model_provider(args, role):
        assert args.custom_model_provider_path == runtime._CONTRACT_PROBE_PROVIDER_PATH
        assert role == "actor"
        return runtime._contract_probe_custom_provider

    def wrap(provider, args):
        assert args.use_lora is False
        assert args.only_train_params_name_list is None
        assert args.freeze_params_name_list is None

        def wrapped(**kwargs):
            calls.append(kwargs)
            provider_kwargs = {
                "pre_process": kwargs["pre_process"],
                "post_process": kwargs["post_process"],
                "vp_stage": kwargs["vp_stage"],
            }
            parameters = inspect.signature(provider).parameters
            for key in ("config", "pg_collection"):
                if key in parameters:
                    provider_kwargs[key] = kwargs[key]
            return provider(**provider_kwargs)

        return wrapped

    def production_provider(
        pre_process=True,
        post_process=True,
        vp_stage=None,
        config=None,
        pg_collection=None,
    ):
        return None

    def bind_provider_process_groups(target, pg_collection):
        target._pg_collection = pg_collection

    result = runtime._exercise_model_provider_call_contract(
        get_model_provider,
        wrap,
        production_provider,
        bind_provider_process_groups,
    )

    assert result == runtime.MODEL_PROVIDER_CONTRACT
    assert calls[0]["vp_stage"] == 3
    assert calls[0]["config"] is not None
    assert calls[0]["pg_collection"] is not None
    assert "pg_collection" in inspect.signature(production_provider).parameters


def test_common_preflight_load_ignores_foreign_tools_package(monkeypatch):
    foreign_tools = ModuleType("tools")
    foreign_tools.__file__ = "/foreign/Megatron-LM/tools/__init__.py"
    monkeypatch.setitem(sys.modules, "tools", foreign_tools)

    common = runtime._load_runtime_environment(ROOT)

    assert Path(common.__file__).resolve() == ENVIRONMENT_TOOL
