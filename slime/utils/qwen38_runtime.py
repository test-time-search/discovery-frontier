"""Production startup checks for Qwen3.8-27B and Qwen3-8B on pinned Bridge 0.6."""

from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import inspect
import json
import os
from pathlib import Path
from types import SimpleNamespace
from typing import Any

from slime.utils.discovery_site import environment_name

SCHEMA = "bridge060_qwen38_27b_runtime_v1"
SCOPE = "qwen38_27b_runtime_imports_and_provider_adapter"
MODEL_PROVIDER_CONTRACT = {
    "status": "compatible",
    "megatron_context_kwargs": ["config", "pg_collection"],
    "bridge_provider_kwargs": ["pre_process", "post_process", "vp_stage"],
    "bridge_process_groups": "bound_from_megatron_core",
}
_CONTRACT_PROBE_PROVIDER_PATH = (
    "slime.utils.qwen38_runtime._contract_probe_custom_provider"
)


def _atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp.{os.getpid()}")
    temporary.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    os.replace(temporary, path)


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _module_origin(module: Any) -> Path:
    return Path(inspect.getfile(module)).resolve()


def _require_origin(path: Path, root: Path, *, label: str) -> None:
    if not path.is_relative_to(root.resolve()):
        raise RuntimeError(f"{label} imported from unexpected path: {path}")


def _load_runtime_environment(project_root: Path) -> Any:
    """Resolve shared validation without importing a foreign tools package."""

    from slime.utils import bridge060_environment

    _require_origin(
        Path(bridge060_environment.__file__).resolve(),
        project_root,
        label="bridge060_environment",
    )
    return bridge060_environment


def _contract_probe_custom_provider(
    pre_process: bool = True,
    post_process: bool = True,
    vp_stage: int | None = None,
    config: Any | None = None,
    pg_collection: Any | None = None,
) -> Any:
    return SimpleNamespace(
        named_parameters=lambda: (),
        provider_call={
            "pre_process": pre_process,
            "post_process": post_process,
            "vp_stage": vp_stage,
            "config": config,
            "pg_collection": pg_collection,
        },
    )


def _exercise_model_provider_call_contract(
    get_model_provider: Any,
    wrap_model_provider: Any,
    production_provider: Any,
    bind_provider_process_groups: Any,
) -> dict[str, Any]:
    """Exercise the pinned MCore-to-Bridge provider call before Ray starts."""

    provider_adapter = get_model_provider(
        SimpleNamespace(custom_model_provider_path=_CONTRACT_PROBE_PROVIDER_PATH),
        role="actor",
    )
    wrapped_provider = wrap_model_provider(
        provider_adapter,
        SimpleNamespace(
            use_lora=False,
            only_train_params_name_list=None,
            freeze_params_name_list=None,
        ),
    )
    config = object()
    pg_collection = object()
    model = wrapped_provider(
        pre_process=False,
        post_process=True,
        vp_stage=3,
        config=config,
        pg_collection=pg_collection,
    )
    expected_call = {
        "pre_process": False,
        "post_process": True,
        "vp_stage": 3,
        "config": config,
        "pg_collection": pg_collection,
    }
    if model.provider_call != expected_call:
        raise RuntimeError(
            "Slime custom model-provider adapters do not preserve the pinned "
            "Megatron-Core context for the Qwen3.8 provider"
        )

    production_parameters = inspect.signature(production_provider).parameters
    missing_parameters = {
        "config",
        "pg_collection",
    } - production_parameters.keys()
    if missing_parameters:
        raise RuntimeError(
            "Qwen3.8 production provider cannot receive pinned Megatron-Core "
            f"context: {sorted(missing_parameters)}"
        )
    bridge_state = SimpleNamespace(_pg_collection=None)
    bind_provider_process_groups(bridge_state, pg_collection)
    if bridge_state._pg_collection is not pg_collection:
        raise RuntimeError(
            "Qwen3.8 provider did not bind the Megatron-Core "
            "ProcessGroupCollection to Bridge 0.6"
        )
    return dict(MODEL_PROVIDER_CONTRACT)


def runtime_probe(*, ready_marker: Path, project_root: Path, model_id: str = "qwen38_27b") -> dict[str, Any]:
    """Re-attest the live online runtime before starting Ray."""

    if model_id not in {"qwen38_27b", "qwen3_8b"}:
        raise ValueError(f"unsupported Bridge 0.6 runtime model: {model_id}")
    project_root = project_root.resolve()
    common = _load_runtime_environment(project_root)
    marker = common._load_and_validate_ready_marker(ready_marker.resolve())
    if not marker.get("torch_memory_saver"):
        raise RuntimeError("Qwen3.8 IPC requires the pinned TMS update; run setup with BRIDGE060_TMS_ONLY=1")
    if not marker.get("apex"):
        raise RuntimeError("Qwen3.8 fused training requires Apex; run setup with BRIDGE060_APEX_ONLY=1")
    installed_environment = common._validate_installed_environment(marker)
    bridge_root = Path(marker["bridge_root"]).resolve()
    mcore_root = bridge_root / "3rdparty" / "Megatron-LM"
    sglang_root = Path(marker["sglang_root"]).resolve()
    environment_prefix = Path(os.environ.get("CONDA_PREFIX", "")).resolve()
    if environment_prefix.name != environment_name(os.environ):
        raise RuntimeError(
            f"unexpected Bridge runtime environment prefix: {environment_prefix}"
        )

    import datasets
    import megatron.bridge
    import megatron.core
    import megatron.training
    import ray
    import sglang_router
    from sglang.srt import server_args as sglang_server_args
    from sglang.srt import utils as sglang_utils
    import slime
    import train
    import wandb

    origins = {
        "megatron_bridge": _module_origin(megatron.bridge),
        "megatron_core": _module_origin(megatron.core),
        "megatron_training": _module_origin(megatron.training),
        "sglang_server_args": _module_origin(sglang_server_args),
        "sglang_utils": _module_origin(sglang_utils),
        "slime": _module_origin(slime),
        "train": _module_origin(train),
        "ray": _module_origin(ray),
        "sglang_router": _module_origin(sglang_router),
        "datasets": _module_origin(datasets),
        "wandb": _module_origin(wandb),
    }
    for label in ("megatron_bridge",):
        _require_origin(origins[label], bridge_root, label=label)
    for label in ("megatron_core", "megatron_training"):
        _require_origin(origins[label], mcore_root, label=label)
    # SGLang intentionally uses a namespace top-level package, for which
    # inspect.getfile() is undefined.  Attest the concrete SRT modules that
    # Slime actually imports instead of treating the namespace as a file.
    for label in ("sglang_server_args", "sglang_utils"):
        _require_origin(origins[label], sglang_root, label=label)
    for label in ("slime", "train"):
        _require_origin(origins[label], project_root, label=label)
    for label in ("ray", "sglang_router", "datasets", "wandb"):
        _require_origin(origins[label], environment_prefix, label=label)

    # These imports are the exact public surfaces consumed by Slime's online
    # path.  Merely importing the top-level distributions is insufficient.
    from megatron.bridge import AutoBridge
    from megatron.bridge.peft.lora import LoRA
    from sglang.srt.server_args import ServerArgs
    from sglang.srt.utils import kill_process_tree
    from sglang_router.launch_router import RouterArgs
    from slime.backends.megatron_utils.model_provider import (
        get_model_provider_func,
        wrap_model_provider_with_freeze,
    )
    from tools.qwen38_27b_bridge import (
        _bind_provider_process_groups,
        qwen38_27b_bridge_model_provider,
    )

    if not all(
        value is not None
        for value in (AutoBridge, LoRA, ServerArgs, kill_process_tree, RouterArgs)
    ):
        raise RuntimeError("online runtime public API probe returned an empty symbol")

    if model_id == "qwen38_27b":
        model_provider_contract = _exercise_model_provider_call_contract(
            get_model_provider_func,
            wrap_model_provider_with_freeze,
            qwen38_27b_bridge_model_provider,
            _bind_provider_process_groups,
        )
    else:
        # No Qwen3.8 provider/architecture validation is applied to Qwen3.
        # Real HF provider construction remains the official-model preflight.
        from slime.utils.bridge060_runtime import provide_with_process_groups

        provider = SimpleNamespace(provide=lambda **kwargs: kwargs)
        groups = object()
        observed = provide_with_process_groups(provider)(pg_collection=groups)
        if provider._pg_collection is not groups or observed != {"pre_process": True, "post_process": True}:
            raise RuntimeError("Bridge 0.6 generic process-group adapter failed")
        model_provider_contract = {
            "kind": "generic_autobridge", "process_group_adapter": "passed",
            "real_hf_provider": "checked_by_official_model_preflight",
        }

    distributions = {}
    for name in (
        "ray",
        "sglang-router",
        "datasets",
        "wandb",
        "megatron-bridge",
        "megatron-core",
        "sglang",
    ):
        distributions[name] = importlib.metadata.version(name)

    return {
        "schema": SCHEMA if model_id == "qwen38_27b" else "bridge060_qwen3_runtime_v1",
        "status": "runtime_ready",
        "scope": SCOPE if model_id == "qwen38_27b" else "qwen3_8b_runtime_imports_and_group_adapter",
        "ready_marker": str(ready_marker.resolve()),
        "ready_marker_sha256": _sha256_file(ready_marker.resolve()),
        "installed_environment": installed_environment,
        "origins": {key: str(value) for key, value in origins.items()},
        "distributions": distributions,
        "model_provider_contract": model_provider_contract,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    probe = commands.add_parser("runtime-probe")
    probe.add_argument("--ready-marker", type=Path, required=True)
    probe.add_argument("--project-root", type=Path, required=True)
    probe.add_argument("--result", type=Path, required=True)
    probe.add_argument("--model-id", choices=("qwen38_27b", "qwen3_8b"), default="qwen38_27b")
    artifact = commands.add_parser("validate-artifact")
    artifact.add_argument("--shared-artifact", type=Path, required=True)
    args = parser.parse_args(argv)
    if args.command == "runtime-probe":
        model_options = {} if args.model_id == "qwen38_27b" else {"model_id": args.model_id}
        result = runtime_probe(
            ready_marker=args.ready_marker, project_root=args.project_root, **model_options,
        )
        _atomic_write_json(args.result.resolve(), result)
        print(
            "[bridge060-runtime] "
            f"RUNTIME_READY result={args.result.resolve()}"
        )
    else:
        from slime.utils.qwen38_artifact import validate_shared_artifact

        validated = validate_shared_artifact(args.shared_artifact)
        print(
            "[bridge060-qwen38-27b] ARTIFACT_VALID "
            f"artifact={args.shared_artifact.resolve()} "
            f"tensors={validated['artifact_identity']['tensor_count']}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
