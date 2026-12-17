# Modified from the version distributed with ThetaEvolve for Discovery Frontier.
import logging
import hashlib
import json
import os
import re
from contextlib import contextmanager
from functools import partial
from pathlib import Path

# TODO: may need to copy those 2 functions and do refactoring.
from megatron.training.checkpointing import load_checkpoint as _load_checkpoint_megatron
from megatron.training.checkpointing import save_checkpoint
from megatron.training.global_vars import get_args

from slime.utils.megatron_bridge_lora import import_autobridge, is_bridge_lora_enabled
from slime.utils import megatron_bridge_utils

try:
    # Here we patch out the `validate_non_overlapping_shards_metadata` in both functions
    # because it is really slow for large models with many shards.
    # TODO: find a less hacky way to do this.
    import torch.distributed as dist
    import torch.distributed._shard.sharding_spec as shard_spec
    from torch.distributed._shard.sharded_tensor import ShardedTensor
    from torch.distributed._shard.sharded_tensor.metadata import ShardedTensorMetadata
    from torch.distributed._shard.sharded_tensor.shard import Shard
    from torch.distributed._shard.sharded_tensor.utils import _parse_and_validate_remote_device
    from torch.distributed._shard.sharding_spec.api import EnumerableShardingSpec

    def __post_init__(self):
        pass

    EnumerableShardingSpec.__post_init__ = __post_init__

    @classmethod
    def _init_from_local_shards_and_global_metadata(  # type: ignore[override]
        cls,
        local_shards: list[Shard],
        sharded_tensor_metadata: ShardedTensorMetadata,
        process_group=None,
        init_rrefs=False,
        sharding_spec=None,
    ) -> ShardedTensor:
        """
        Initialize a ShardedTensor with local shards and a global
        ShardedTensorMetadata built on each rank.

        Warning: This API is experimental and subject to change. It does
                 not do cross rank validations, and fully rely on the user
                 for the correctness of sharded_tensor_metadata on each rank
        """
        process_group = cls._normalize_pg(process_group)
        current_rank = dist.get_rank()  # intentional to get global rank

        shards_metadata = sharded_tensor_metadata.shards_metadata

        local_shard_metadatas = []

        # collect local shard metadatas from the global sharded_tensor_metadata
        for shard_metadata in shards_metadata:  # type: ignore[attr-defined]
            rank, local_device = _parse_and_validate_remote_device(process_group, shard_metadata.placement)

            if current_rank == rank:
                local_shard_metadatas.append(shard_metadata)

        shards_metadata = sharded_tensor_metadata.shards_metadata
        tensor_properties = sharded_tensor_metadata.tensor_properties

        if sharding_spec is None:
            spec = shard_spec._infer_sharding_spec_from_shards_metadata(shards_metadata)
        else:
            spec = sharding_spec

        sharded_tensor = ShardedTensor.__new__(
            ShardedTensor,
            spec,
            sharded_tensor_metadata.size,
            dtype=tensor_properties.dtype,
            layout=tensor_properties.layout,
            pin_memory=tensor_properties.pin_memory,
            requires_grad=tensor_properties.requires_grad,
        )

        # done validation, add local_shards
        sharded_tensor._local_shards = local_shards
        sharded_tensor._prepare_init(process_group=process_group, init_rrefs=init_rrefs)

        # run post initialization, i.e. map registration, rpc initialization
        sharded_tensor._post_init()
        return sharded_tensor

    ShardedTensor._init_from_local_shards_and_global_metadata = _init_from_local_shards_and_global_metadata

except ImportError:
    pass

logger = logging.getLogger(__name__)

__all__ = ["save_checkpoint"]

_SAFE_GLOBALS_REGISTERED = False


def _register_checkpoint_safe_globals() -> None:
    """Allow-list trusted classes used by local Megatron checkpoints.

    PyTorch 2.6 changed torch.load's default to weights_only=True. Older
    Megatron common checkpoints may contain optimizer objects such as AdamW.
    Keep weights_only protection enabled and register only the class observed
    in trusted local checkpoints instead of globally falling back to unsafe
    pickle loading.
    """

    global _SAFE_GLOBALS_REGISTERED
    if _SAFE_GLOBALS_REGISTERED:
        return

    safe_globals = []

    try:
        from torch.optim.adamw import AdamW

        safe_globals.append(AdamW)
    except Exception as exc:
        logger.warning("Skipping AdamW checkpoint safe global: %s", exc)

    try:
        from transformer_engine.pytorch.optimizers.fused_adam import FusedAdam

        safe_globals.append(FusedAdam)
    except Exception as exc:
        logger.warning("Skipping transformer_engine FusedAdam checkpoint safe global: %s", exc)

    if not safe_globals:
        logger.warning("No Megatron checkpoint safe globals were registered.")
        return

    try:
        import torch

        torch.serialization.add_safe_globals(safe_globals)
        _SAFE_GLOBALS_REGISTERED = True
    except Exception as exc:
        logger.warning("Failed to register Megatron checkpoint safe globals: %s", exc)


def _load_dp_reshardable_preserving_steps(part, native_load, *args, **kwargs):
    """Keep Adam steps restored from param_groups, not local bucket templates."""
    import torch

    inner = part.optimizer
    steps = {
        parameter: state["step"].detach().clone() if isinstance(state["step"], torch.Tensor) else state["step"]
        for parameter, state in inner.state.items()
        if "step" in state
    }
    result = native_load(*args, **kwargs)
    for parameter, step in steps.items():
        inner.state[parameter]["step"] = step
    # Bucket loads can replace moment/master tensors. Match Megatron's other
    # load layouts by rebinding the HybridDeviceOptimizer's CPU/GPU optimizers.
    inner._sync_hdo_state_to_sub_optimizers()
    return result


@contextmanager
def _preserve_hybrid_optimizer_steps(optimizer):
    """Work around Megatron's dp_reshardable Hybrid optimizer load order.

    load_state_dict restores the canonical Adam step from checkpoint groups,
    then the bucket loader overwrites it with a LocalNonpersistentObject step
    from dummy_step (usually 1). Intercept only that bucket load, after the
    canonical restoration. Do not change saving, other layouts, or proofs.
    """
    name = "load_parameter_state_from_dp_reshardable"
    missing = object()
    patched = []
    try:
        for part in getattr(optimizer, "chained_optimizers", [optimizer]):
            inner = getattr(part, "optimizer", None)
            native_load = getattr(part, name, None)
            if not callable(native_load) or not callable(getattr(inner, "_sync_hdo_state_to_sub_optimizers", None)):
                continue
            previous = vars(part).get(name, missing)
            setattr(part, name, partial(_load_dp_reshardable_preserving_steps, part, native_load))
            patched.append((part, previous))
        yield
    finally:
        for part, previous in reversed(patched):
            if previous is missing:
                delattr(part, name)
            else:
                setattr(part, name, previous)


def load_checkpoint(ddp_model, optimizer, opt_param_scheduler, checkpointing_context, skip_load_to_model_and_opt):
    # ref: how megatron `load_checkpoint` gets directory
    args = get_args()
    load_path = args.load
    explicit_resume = bool(getattr(args, "tt_resume_checkpoint", None)) and not getattr(
        args, "_tt_loading_auxiliary_checkpoint", False
    )
    if explicit_resume and (
        getattr(args, "finetune", False)
        or getattr(args, "no_load_optim", False)
        or getattr(args, "no_load_rng", False)
        or skip_load_to_model_and_opt
    ):
        raise ValueError("TT resume must restore model, optimizer, scheduler and RNG without finetuning")

    assert Path(load_path).exists() and _is_dir_nonempty(
        load_path
    ), f"{args.load=} does not exist or is an empty directory. Did you specify the wrong folder?"

    if _is_megatron_checkpoint(load_path):
        _register_checkpoint_safe_globals()
        with _preserve_hybrid_optimizer_steps(optimizer):
            result = _load_checkpoint_megatron(
                ddp_model=ddp_model,
                optimizer=optimizer,
                opt_param_scheduler=opt_param_scheduler,
                checkpointing_context=checkpointing_context,
                skip_load_to_model_and_opt=skip_load_to_model_and_opt,
            )
        if explicit_resume and result[0] != args.tt_resume_rollout_id:
            raise RuntimeError(
                f"TT model checkpoint iteration mismatch: expected {args.tt_resume_rollout_id}, got {result[0]}"
            )
        return result
    else:
        if explicit_resume:
            raise ValueError("Explicit TT resume requires its committed Megatron checkpoint; HF fallback is disabled")
        return _load_checkpoint_hf(
            ddp_model=ddp_model,
            optimizer=optimizer,
            args=args,
            load_path=load_path,
        )


def _is_megatron_checkpoint(path: str | Path) -> bool:
    return (Path(path) / "latest_checkpointed_iteration.txt").is_file() or bool(
        re.fullmatch(r"iter_\d{7}", Path(path).name)
    )


def _hash_training_value(value, digest, *, tensor_stats):
    """Hash local tensor values in bounded chunks, without checkpoint collectives."""
    import torch

    if isinstance(value, torch.Tensor):
        tensor = value.detach()
        digest.update(json.dumps(["tensor", str(tensor.dtype), list(tensor.shape)]).encode())
        flat = tensor.reshape(-1)
        chunk_elements = max(1, (16 * 1024 * 1024) // max(1, tensor.element_size()))
        for offset in range(0, flat.numel(), chunk_elements):
            chunk = flat[offset : offset + chunk_elements].contiguous().cpu()
            digest.update(chunk.view(torch.uint8).numpy().tobytes())
        tensor_stats["count"] += 1
        tensor_stats["bytes"] += tensor.numel() * tensor.element_size()
    elif isinstance(value, dict):
        digest.update(b"dict[")
        for key in sorted(value, key=lambda item: (type(item).__name__, str(item))):
            _hash_training_value(key, digest, tensor_stats=tensor_stats)
            _hash_training_value(value[key], digest, tensor_stats=tensor_stats)
        digest.update(b"]")
    elif isinstance(value, (list, tuple)):
        digest.update(b"sequence[")
        for item in value:
            _hash_training_value(item, digest, tensor_stats=tensor_stats)
        digest.update(b"]")
    elif isinstance(value, type):
        # HybridDeviceOptimizer keeps CPU/GPU optimizer classes in each
        # parameter group's defaults. Their names are stable across processes;
        # object repr/identity is not part of the optimizer checkpoint contract.
        digest.update(json.dumps(["class", value.__module__, value.__qualname__]).encode())
    elif value is None or isinstance(value, (str, int, float, bool)):
        digest.update(json.dumps([type(value).__name__, value], allow_nan=False).encode())
    else:
        raise TypeError(f"Unsupported value in TT training checkpoint proof: {type(value).__name__}")


def _training_value_fingerprint(value):
    digest = hashlib.sha256()
    tensor_stats = {"count": 0, "bytes": 0}
    _hash_training_value(value, digest, tensor_stats=tensor_stats)
    return {"sha256": digest.hexdigest(), "tensors": tensor_stats}


def _training_state_tensor_count(value):
    import torch

    if isinstance(value, torch.Tensor):
        return 1
    if isinstance(value, dict):
        return sum(_training_state_tensor_count(item) for item in value.values())
    if isinstance(value, (list, tuple)):
        return sum(_training_state_tensor_count(item) for item in value)
    return 0


def _optimizer_group_proof(group, state):
    # DistributedOptimizer serializes per-parameter Adam steps into an extra
    # group step on load. Exclude only that derived representation: parameter
    # state steps remain hashed below; effective group counters (e.g. FusedAdam)
    # are compared separately by optimizer_steps.
    return {
        "options": {key: value for key, value in group.items() if key not in {"params", "step"}},
        "parameters": [
            {"main_parameter": parameter, "state": state.get(parameter, {})}
            for parameter in group["params"]
        ],
    }


def _optimizer_step_values(inner):
    import torch

    steps = set()
    # Hybrid's parent groups can retain a previous resume's derived step.
    # Inspect the optimizers that actually update parameters, not that metadata.
    for exposed in getattr(inner, "sub_optimizers", [inner]):
        values = [state.get("step") for state in exposed.state.values()]
        if not isinstance(exposed, (torch.optim.Adam, torch.optim.AdamW)):
            values.extend(group.get("step") for group in exposed.param_groups)
        for step in values:
            if isinstance(step, torch.Tensor):
                step = step.item()
            if step is not None:
                steps.add(float(step))
    return steps


def _training_state_proof_mismatches(actual, expected, optimizer):
    changed = sorted(
        key for key in actual.keys() | expected.keys()
        if key not in actual or key not in expected or actual[key] != expected[key]
    )
    if changed != ["optimizer_steps"]:
        return changed
    # Legacy proofs also included stale Adam/AdamW group counters. Only allow
    # those extra earlier counters when every updating optimizer is Adam/AdamW
    # and the full parameter-state fingerprint (including real steps) matches.
    # Never apply this compatibility rule to FusedAdam's effective group step.
    import torch

    updating = []
    for part in getattr(optimizer, "chained_optimizers", [optimizer]):
        inner = getattr(part, "optimizer", None)
        updating.extend(getattr(inner, "sub_optimizers", [inner]))
    if updating and all(isinstance(item, (torch.optim.Adam, torch.optim.AdamW)) for item in updating):
        live_steps = set(actual["optimizer_steps"])
        saved_steps = set(expected["optimizer_steps"])
        if live_steps and live_steps <= saved_steps and all(
            0 <= step < min(live_steps) for step in saved_steps - live_steps
        ):
            return []
    return changed


def training_state_proof(model, optimizer, scheduler, rollout_id, reference_weights=None):
    """Describe actual rank-local weights, optimizer moments/master weights and schedule."""
    import torch.distributed as dist

    if optimizer is None or scheduler is None:
        raise RuntimeError("A resumable TT training checkpoint requires optimizer and scheduler")
    model_values = [
        [(name, parameter) for name, parameter in chunk.named_parameters()]
        for chunk in model
    ]
    optimizer_values = []
    optimizer_classes = []
    optimizer_steps = set()
    optimizer_state_entries = 0
    optimizer_parameter_count = 0
    optimizer_parameter_numel = 0
    optimizer_state_tensor_count = 0
    for part in getattr(optimizer, "chained_optimizers", [optimizer]):
        inner = getattr(part, "optimizer", None)
        classes = {
            "wrapper": f"{type(part).__module__}.{type(part).__qualname__}",
            "inner": f"{type(inner).__module__}.{type(inner).__qualname__}" if inner is not None else None,
        }
        optimizer_classes.append(classes)
        groups = []
        additional_state = []
        if inner is not None:
            local_parameters = [parameter for group in inner.param_groups for parameter in group["params"]]
            local_numel = sum(parameter.numel() for parameter in local_parameters)
            local_state_tensors = _training_state_tensor_count(dict(inner.state))
            optimizer_parameter_count += len(local_parameters)
            optimizer_parameter_numel += local_numel
            optimizer_state_entries += len(inner.state)
            optimizer_state_tensor_count += local_state_tensors
            if local_numel and (not inner.state or not local_state_tensors):
                raise RuntimeError(
                    "Cannot prove complete TT optimizer state: local optimizer parameters exist "
                    f"but moment tensors are absent for {classes}. "
                    "Inspect the CPU-offload optimizer's state exposure before publishing a checkpoint."
                )
            optimizer_steps.update(_optimizer_step_values(inner))
            for group in inner.param_groups:
                groups.append(_optimizer_group_proof(group, inner.state))
            # Some offload optimizers expose CPU shadow parameters as separate
            # state keys. Include their values even when param_groups uses the
            # device parameter, so their moments cannot disappear from proof.
            grouped_parameters = set(local_parameters)
            additional_state = [
                {"main_parameter": parameter, "state": state}
                for parameter, state in inner.state.items()
                if parameter not in grouped_parameters
            ]
        scaler = getattr(part, "grad_scaler", None)
        optimizer_values.append({
            "groups": groups,
            "additional_state": additional_state,
            "grad_scaler": scaler.state_dict() if scaler is not None else None,
        })
    scheduler_state = scheduler.state_dict()
    return {
        "schema": "tt_training_state_proof_v1",
        "rollout_id": int(rollout_id),
        "rank": dist.get_rank(),
        "world_size": dist.get_world_size(),
        "model": _training_value_fingerprint(model_values),
        "fixed_reference": _training_value_fingerprint(reference_weights) if reference_weights is not None else None,
        "optimizer": _training_value_fingerprint(optimizer_values),
        "optimizer_classes": optimizer_classes,
        "optimizer_parameter_count": optimizer_parameter_count,
        "optimizer_parameter_numel": optimizer_parameter_numel,
        "optimizer_state_entries": optimizer_state_entries,
        "optimizer_state_tensor_count": optimizer_state_tensor_count,
        "optimizer_steps": sorted(optimizer_steps),
        "scheduler": _training_value_fingerprint(scheduler_state),
        "scheduler_num_steps": getattr(scheduler, "num_steps", None),
    }


def _write_training_proof(path, proof):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8") as stream:
        json.dump(proof, stream, sort_keys=True, allow_nan=False)
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temporary, path)


def _save_reference_adapter(args, reference_weights, rollout_id):
    import torch
    import torch.distributed as dist
    from slime.utils.megatron_bridge_lora import is_lora_param_name

    rank = dist.get_rank()
    path = Path(args.save) / f"iter_{rollout_id:07d}" / f"tt_reference_adapter_rank_{rank:05d}.pt"
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".pt.tmp")
    # These are existing independent CPU backup tensors. Serialize only the
    # adapter; the fixed base is checked by its full streamed value fingerprint.
    payload = {
        "schema": "tt_reference_adapter_v1", "rollout_id": rollout_id, "rank": rank,
        "tensors": {name: value for name, value in reference_weights.items() if is_lora_param_name(name)},
    }
    with temporary.open("wb") as stream:
        torch.save(payload, stream)
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temporary, path)


def restore_reference_adapter(args, named_reference_tensors):
    import torch
    import torch.distributed as dist
    from slime.utils.megatron_bridge_lora import is_lora_param_name
    from slime.utils.tt_checkpoint import load_checkpoint_manifest

    manifest = load_checkpoint_manifest(args.tt_resume_checkpoint, verify_files=False)
    rank = dist.get_rank()
    path = Path(manifest["run_dir"]) / manifest["model_path"] / f"tt_reference_adapter_rank_{rank:05d}.pt"
    payload = torch.load(path, map_location="cpu", weights_only=True)
    if (
        not isinstance(payload, dict)
        or payload.get("schema") != "tt_reference_adapter_v1"
        or payload.get("rollout_id") != args.tt_resume_rollout_id
        or payload.get("rank") != rank
        or not isinstance(payload.get("tensors"), dict)
    ):
        raise RuntimeError("Fixed reference adapter checkpoint identity is invalid")
    live = {name: value for name, value in named_reference_tensors if is_lora_param_name(name)}
    saved = payload["tensors"]
    if set(live) != set(saved):
        raise RuntimeError("Fixed reference adapter checkpoint parameter names do not match the loaded model")
    with torch.no_grad():
        for name, value in saved.items():
            if not isinstance(value, torch.Tensor) or value.shape != live[name].shape or value.dtype != live[name].dtype:
                raise RuntimeError(f"Fixed reference adapter checkpoint tensor mismatch: {name}")
            live[name].copy_(value)


def save_training_state_proof(args, model, optimizer, scheduler, rollout_id, reference_weights=None):
    if reference_weights is not None:
        _save_reference_adapter(args, reference_weights, rollout_id)
    proof = training_state_proof(model, optimizer, scheduler, rollout_id, reference_weights)
    path = Path(args.save) / f"iter_{rollout_id:07d}" / f"tt_training_state_rank_{proof['rank']:05d}.json"
    _write_training_proof(path, proof)
    logger.info("TT_CHECKPOINT_TRAINING_SAVED %s", json.dumps(proof, sort_keys=True))


def verify_resumed_training_state(args, model, optimizer, scheduler, rollout_id, reference_weights=None):
    from slime.utils.tt_checkpoint import load_checkpoint_manifest

    manifest = load_checkpoint_manifest(args.tt_resume_checkpoint, verify_files=False)
    actual = training_state_proof(model, optimizer, scheduler, rollout_id, reference_weights)
    expected_path = Path(manifest["run_dir"]) / manifest["model_path"] / f"tt_training_state_rank_{actual['rank']:05d}.json"
    with expected_path.open(encoding="utf-8") as stream:
        expected = json.load(stream)
    changed = _training_state_proof_mismatches(actual, expected, optimizer)
    if changed:
        raise RuntimeError(f"TT restored training state does not match saved rank proof: {changed}")
    launch_id = args.tt_launch_run_id
    proof_path = Path(manifest["run_dir"]) / "resume" / "invocations" / launch_id / f"training_rank_{actual['rank']:05d}.json"
    _write_training_proof(proof_path, {**actual, "status": "matched", "manifest_path": args.tt_resume_checkpoint})
    logger.info("TT_RESUME_TRAINING_MATCHED %s", json.dumps(actual, sort_keys=True))


def _load_checkpoint_hf(ddp_model, optimizer, args, load_path: str):
    assert args.megatron_to_hf_mode == "bridge", "Only bridge mode is supported for loading HF checkpoint"

    logger.info(f"Load checkpoint from HuggingFace model into Megatron (path={load_path})")
    if not (Path(load_path) / "config.json").is_file():
        raise ValueError(
            f"Expected a HuggingFace checkpoint directory for bridge loading, but got: {load_path}"
        )

    with megatron_bridge_utils.patch_megatron_model(ddp_model):
        AutoBridge = import_autobridge()
        bridge = AutoBridge.from_hf_pretrained(load_path, trust_remote_code=True)
        try:
            bridge.load_hf_weights(ddp_model)
        except Exception as exc:
            if is_bridge_lora_enabled(args):
                raise RuntimeError(
                    "Bridge LoRA base-weight loading failed on a PEFT-wrapped model. "
                    "This is a Phase 0a blocker and means the current official Bridge "
                    "load_hf_weights path is not compatible with the injected adapter structure."
                ) from exc
            raise

    # Copied from Megatron-core :: load_checkpoint (with simplifications)
    if (args.fp16 or args.bf16) and optimizer is not None:
        assert not args.load_main_params_from_ckpt
        optimizer.reload_model_params()

    # We can see `successfully loaded checkpoint from ... [ t 1/2, p 1/1 ] at iteration 0`
    # when loading Megatron, thus it is 0
    iteration = 0
    num_floating_point_operations_so_far = 0
    return iteration, num_floating_point_operations_so_far


def _is_dir_nonempty(path):
    with os.scandir(path) as it:
        return any(it)
