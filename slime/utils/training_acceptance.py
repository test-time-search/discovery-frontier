"""Opt-in migration evidence from real parameters and serving checksums."""

import hashlib
import json
import math
import os
from pathlib import Path
import time


def enabled(args):
    """Enable evidence from frozen actor settings, without selecting a runtime."""
    from slime.utils.bridge060_runtime import enabled as bridge060_enabled

    return bridge060_enabled(args) or (
        getattr(args, "train_env_vars", None) or {}
    ).get("TT_TRAINING_ACCEPTANCE") == "1"


def _append(args, filename, record):
    root = Path(args.save) / "diagnostics" / "training_acceptance"
    root.mkdir(parents=True, exist_ok=True)
    with (root / filename).open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(record, sort_keys=True, allow_nan=False) + "\n")
    return root / filename


def parameter_fingerprints(model):
    import torch

    result = {}
    for stage, chunk in enumerate(model):
        for name, parameter in chunk.named_parameters():
            if not parameter.requires_grad:
                continue
            value = parameter.detach().cpu().contiguous()
            gradient = getattr(parameter, "main_grad", None)
            if gradient is None:
                gradient = parameter.grad
            result[f"{stage}:{name}"] = {
                "sha256": hashlib.sha256(value.reshape(-1).view(torch.uint8).numpy().tobytes()).hexdigest(),
                "numel": value.numel(), "dtype": str(value.dtype),
                "finite": bool(torch.isfinite(value).all()),
                "gradient_present": gradient is not None,
                "gradient_finite": bool(torch.isfinite(gradient).all()) if gradient is not None else None,
            }
    return result


def replay_numerical_snapshot(args, model, *, gradients=False):
    """Opt-in vectors for fixed replay + the existing debug-train-data flag.

    Only DP0 writes complete model-parameter TP shards. With the distributed
    optimizer, main_grad has only a DP-owned reduce-scatter slice updated;
    do not mislabel that full buffer view as global reduced gradients.
    This is diagnostic data, not a checkpoint; no training state is modified.
    """
    if not (getattr(args, "load_debug_rollout_data", None)
            and getattr(args, "save_debug_train_data", None)):
        return None
    from megatron.core import parallel_state as mpu

    if mpu.get_data_parallel_rank(with_context_parallel=True) != 0:
        return None
    started = time.monotonic()
    distributed_optimizer = getattr(args, "use_distributed_optimizer", False)
    parameters, grads, layout = {}, {}, {}
    for stage, chunk in enumerate(model):
        for name, parameter in chunk.named_parameters():
            if not parameter.requires_grad:
                continue
            key = f"{stage}:{name}"
            parameters[key] = parameter.detach().cpu().clone()
            layout[key] = {
                "tensor_model_parallel": bool(getattr(parameter, "tensor_model_parallel", False)),
                "partition_dim": int(getattr(parameter, "partition_dim", -1)),
                "partition_stride": int(getattr(parameter, "partition_stride", 1)),
            }
            if gradients and not distributed_optimizer:
                grad = getattr(parameter, "main_grad", None)
                if grad is None:
                    grad = parameter.grad
                if grad is not None:
                    grads[key] = grad.detach().cpu().clone()
    return {"parameters": parameters, "gradients": grads, "layout": layout,
            "gradient_scope": ("not_captured_dp_reduce_scatter" if distributed_optimizer
                               else "model_gradients" if gradients else "not_requested"),
            "tp_rank": mpu.get_tensor_model_parallel_rank(),
            "tp_size": mpu.get_tensor_model_parallel_world_size(),
            "snapshot_seconds": time.monotonic() - started}


def optimizer_update_proof(args, model, before, *, rollout_id, step_id, grad_norm, successful, elapsed,
                           numerical_before=None):
    import torch
    import torch.distributed as dist

    after = parameter_fingerprints(model)
    changed = [name for name in before if name in after and before[name]["sha256"] != after[name]["sha256"]]
    norm = float(grad_norm)
    finite = bool(before) and before.keys() == after.keys() and all(
        item["finite"] and item["gradient_finite"] is not False for item in [*before.values(), *after.values()]
    ) and math.isfinite(norm)
    gradients_observed = any(item["gradient_present"] for item in before.values())
    passed = bool(successful and finite and gradients_observed and changed)
    record = {
        "schema": "optimizer_update_acceptance_v1", "status": "pass" if passed else "fail",
        "rank": dist.get_rank(), "pid": os.getpid(), "rollout_id": rollout_id, "step_id": step_id,
        "optimizer_success": bool(successful), "grad_norm": norm if math.isfinite(norm) else None,
        "finite": finite, "gradients_observed": gradients_observed,
        "changed_parameters": changed, "before": before, "after": after,
        "elapsed_before_post_snapshot_seconds": elapsed,
    }
    if passed and numerical_before is not None:
        started = time.monotonic()
        numerical_after = replay_numerical_snapshot(args, model)
        assert numerical_after is not None
        directory = Path(args.save) / "diagnostics/training_acceptance"
        directory.mkdir(parents=True, exist_ok=True)
        vector_path = directory / f"numerical.r{rollout_id}.s{step_id}.rank{record['rank']}.pt"
        with vector_path.open("xb") as stream:
            torch.save({"schema": "replay_optimizer_vectors_v2", "rank": record['rank'],
                        "rollout_id": rollout_id, "step_id": step_id,
                        "before": numerical_before, "after": numerical_after}, stream)
        with vector_path.open("rb") as stream:
            vector_hash = hashlib.file_digest(stream, "sha256").hexdigest()
        record["numerical_evidence"] = {
            "path": str(vector_path), "sha256": vector_hash,
            "bytes": vector_path.stat().st_size,
            "pre_update_snapshot_seconds": numerical_before["snapshot_seconds"],
            "post_update_snapshot_write_hash_seconds": time.monotonic() - started,
            "gradient_scope": numerical_before["gradient_scope"],
            "gradient_stage": "before optimizer.step; no clipping/scaling performed by diagnostics",
        }
    path = _append(args, f"optimizer.rank{record['rank']}.jsonl", record)
    if not passed:
        raise RuntimeError(f"Optimizer acceptance failed; see {path}")
    return record


def receiver_checksum_proof(args, responses, *, stage, previous=None, elapsed=0.0):
    """Use native per-tensor checksums, not weight_version or RPC success alone."""
    expected_engines = args.actor_num_gpus_per_node // args.rollout_num_gpus_per_engine
    if not isinstance(responses, list) or len(responses) != expected_engines:
        raise RuntimeError("receiver checksum evidence is missing engines")
    normalized = []
    for index, response in enumerate(responses):
        if not isinstance(response, dict) or response.get("success") is not True:
            raise RuntimeError(f"receiver checksum failed on engine {index}: {response}")
        ranks = response.get("ranks") or []
        if len(ranks) != args.rollout_num_gpus_per_engine:
            raise RuntimeError(f"receiver checksum missing TP ranks on engine {index}")
        by_tp = {}
        for rank in ranks:
            tp = rank["parallelism_info"]["tp_rank"]
            checksums = rank.get("checksums") or {}
            if tp in by_tp or not checksums:
                raise RuntimeError("receiver checksum has duplicate ranks or no tensor checksums")
            by_tp[tp] = checksums
        if set(by_tp) != set(range(args.rollout_num_gpus_per_engine)):
            raise RuntimeError("receiver checksum has incorrect TP ranks")
        normalized.append(by_tp)
    if any(engine != normalized[0] for engine in normalized[1:]):
        raise RuntimeError("rollout replicas disagree on actual model tensor checksums")
    changed = []
    if previous is not None:
        for engine, ranks in enumerate(normalized):
            for tp, checksums in ranks.items():
                old = previous[engine][tp]
                if old.keys() != checksums.keys():
                    raise RuntimeError("receiver weight names changed across optimizer update")
                names = [name for name, checksum in checksums.items()
                         if name.endswith(".weight") and old[name] != checksum]
                if not names:
                    raise RuntimeError(f"engine {engine} TP{tp} did not receive changed weights")
                changed.append({"engine": engine, "tp_rank": tp, "changed_weight_names": names})
    _append(args, "receivers.jsonl", {
        "schema": "receiver_checksum_acceptance_v1", "stage": stage,
        "elapsed_seconds": elapsed, "responses": responses, "changed": changed,
        "time": time.time(),
    })
    return normalized
