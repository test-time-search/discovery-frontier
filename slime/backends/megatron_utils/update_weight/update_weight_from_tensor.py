from argparse import Namespace
from collections.abc import Callable, Mapping, Sequence
import json
import logging
import os
import threading
from typing import Any

import ray
import torch
import torch.distributed as dist
from megatron.core import mpu
from ray import ObjectRef
from ray.actor import ActorHandle

from slime.utils.distributed_utils import get_gloo_group

from ..sglang import FlattenedTensorBucket, MultiprocessingSerializer
from .hf_weight_iterator_base import HfWeightIteratorBase
from .update_weight_from_distributed import (
    connect_rollout_engines_from_distributed,
    disconnect_rollout_engines_from_distributed,
    post_process_weights,
    update_weights_from_distributed,
)


logger = logging.getLogger(__name__)
_ipc_bucket_observed = False


def _log_ipc_diagnostic(info, stage, error=None):
    try:
        record = {**info, "stage": stage}
        if error is not None:
            record["error"] = f"{type(error).__name__}: {error}"
        logger.warning("[qwen38-ipc] %s", json.dumps(record, sort_keys=True))
    except Exception:
        # A diagnostic logger must not replace the CUDA/serializer exception.
        pass


def _ipc_memory_details(flat):
    """Best-effort diagnostics; never replace a serialization error."""
    details = {}
    try:
        from torch_memory_saver import torch_memory_saver

        impl = getattr(torch_memory_saver, "_impl", None)
        details["tms_interesting_region"] = (
            bool(impl._binary_wrapper.cdll.tms_get_interesting_region()) if impl is not None else None
        )
    except Exception as exc:
        details["tms_query_error"] = f"{type(exc).__name__}: {exc}"
    try:
        from cuda.bindings import driver

        error, value = driver.cuPointerGetAttribute(
            driver.CUpointer_attribute.CU_POINTER_ATTRIBUTE_IS_LEGACY_CUDA_IPC_CAPABLE,
            flat.data_ptr(),
        )
        details["pointer_query_result"] = int(error)
        details["legacy_ipc_capable"] = int(value) if int(error) == 0 else None
    except Exception as exc:
        details["pointer_query_error"] = f"{type(exc).__name__}: {exc}"
    if details.get("legacy_ipc_capable") == 0:
        try:
            details.update(_ipc_segment_details(flat))
        except Exception as exc:
            details["segment_query_error"] = f"{type(exc).__name__}: {exc}"
    return details


def _ipc_segment_details(flat, segments=None):
    # Pinned Bridge060 Torch supports include_traces=False. Inspect only the
    # failing allocation: do not log the full snapshot or allocate test tensors.
    pointer = flat.data_ptr()
    if segments is None:
        segments = torch.cuda.memory_snapshot(include_traces=False)
    for segment in segments:
        if segment["device"] != flat.device.index:
            continue
        if not segment["address"] <= pointer < segment["address"] + segment["total_size"]:
            continue
        result = {"segment_found": True}
        for key in ("address", "total_size", "stream", "segment_pool_id", "is_expandable"):
            result[f"allocation_{key}"] = segment.get(key)
        for block in segment["blocks"]:
            if block["address"] <= pointer < block["address"] + block["size"]:
                result["allocation_block"] = {
                    key: block.get(key) for key in ("address", "size", "requested_size", "state")
                }
                break
        return result
    return {"segment_found": False}


def _ipc_bucket_context():
    from torch_memory_saver import torch_memory_saver

    impl = getattr(torch_memory_saver, "_impl", None)
    return {
        "thread_id": threading.get_ident(),
        "current_device": torch.cuda.current_device(),
        "current_stream": int(torch.cuda.current_stream().cuda_stream),
        "tms_interesting_region": (
            bool(impl._binary_wrapper.cdll.tms_get_interesting_region()) if impl is not None else None
        ),
    }


def _ipc_native_library_details():
    """Read existing symbol bindings only; never load a CUDA/TMS DSO or allocate.

    RTLD_DEFAULT lookup is not proof of libtorch's actual PLT binding. Record it
    as such so a matching provider cannot be mistaken for proof of the malloc
    path. A differing controller/global getter is actionable evidence, however.
    """
    import ctypes
    from pathlib import Path
    import sys

    class DlInfo(ctypes.Structure):
        _fields_ = [
            ("dli_fname", ctypes.c_char_p), ("dli_fbase", ctypes.c_void_p),
            ("dli_sname", ctypes.c_char_p), ("dli_saddr", ctypes.c_void_p),
        ]

    process = ctypes.CDLL(None)
    dladdr = None
    dladdr_error = None
    try:
        dladdr = process.dladdr
        dladdr.argtypes = [ctypes.c_void_p, ctypes.POINTER(DlInfo)]
        dladdr.restype = ctypes.c_int
    except Exception as exc:
        dladdr_error = f"{type(exc).__name__}: {exc}"

    def describe(library, name):
        try:
            symbol = getattr(library, name)
            address = ctypes.cast(symbol, ctypes.c_void_p).value
            if not address:
                return {"error": "null symbol address"}
            info = DlInfo()
            record = {"address": address}
            if dladdr_error is not None:
                record["provider_query_error"] = dladdr_error
            elif dladdr(address, ctypes.byref(info)):
                record["provider"] = info.dli_fname.decode(errors="replace") if info.dli_fname else None
                record["symbol"] = info.dli_sname.decode(errors="replace") if info.dli_sname else None
            if name == "tms_get_interesting_region":
                # Do not change the signatures cached on the live controller.
                getter = ctypes.CFUNCTYPE(ctypes.c_bool)(address)
                record["interesting_region"] = bool(getter())
            return record
        except Exception as exc:
            return {"error": f"{type(exc).__name__}: {exc}"}

    names = ("cudaMalloc", "tms_get_interesting_region", "tms_set_interesting_region")
    result = {
        "lookup_scope": "RTLD_DEFAULT_not_libtorch_PLT",
        "process_default_symbols": {name: describe(process, name) for name in names},
    }
    singleton = getattr(sys.modules.get("torch_memory_saver"), "torch_memory_saver", None)
    impl = getattr(singleton, "_impl", None)
    result["controller_initialized"] = impl is not None
    if impl is not None:
        try:
            controller = impl._binary_wrapper.cdll
            result.update(
                controller_hook_mode=impl._hook_mode,
                controller_library=str(controller._name),
                controller_symbols={name: describe(controller, name) for name in names},
            )
        except Exception as exc:
            result["controller_query_error"] = f"{type(exc).__name__}: {exc}"
    try:
        # Keep only relevant library identities, not the full process map.
        libraries = set()
        for line in Path("/proc/self/maps").read_text().splitlines():
            fields = line.split(maxsplit=5)
            if len(fields) != 6:
                continue
            path = fields[5]
            if any(name in Path(path).name for name in (
                "torch_memory_saver", "libcudart.so", "libc10_cuda.so",
            )):
                libraries.add((path, fields[3], fields[4]))
        result["mapped_libraries"] = [
            {"path": path, "device": device, "inode": inode}
            for path, device, inode in sorted(libraries)
        ]
    except Exception as exc:
        result["maps_query_error"] = f"{type(exc).__name__}: {exc}"
    return result


def _new_ipc_mem_pool():
    context = _ipc_bucket_context()
    if context["tms_interesting_region"] is not False:
        raise RuntimeError(
            "Qwen3.8 IPC private pool must be created inside "
            "torch_memory_saver.disable()"
        )
    pool = torch.cuda.MemPool()
    _log_ipc_diagnostic(
        {
            "rank": dist.get_rank(),
            "pool_id": list(pool.id),
            **context,
        },
        "private_pool_created",
    )
    return pool


def _build_ipc_bucket(named_tensors, *, ipc_mem_pool=None):
    # Observe the actual first bucket only. No synthetic CUDA allocations, cache
    # flushes, allocator changes, or retries; callers without the Qwen3.8 pool
    # opt-in keep the established direct allocation path.
    global _ipc_bucket_observed

    def construct():
        if ipc_mem_pool is None:
            return FlattenedTensorBucket(named_tensors=named_tensors)
        # The dedicated pool is empty on first use and is never used for model
        # allocations. Its backing allocations therefore cannot reuse default-
        # pool segments created while TMS was active.
        with torch.cuda.use_mem_pool(ipc_mem_pool):
            return FlattenedTensorBucket(named_tensors=named_tensors)

    if os.environ.get("BRIDGE060_QWEN38_IPC_DIAGNOSTICS") != "1" or _ipc_bucket_observed:
        return construct()
    _ipc_bucket_observed = True
    record = {}
    before_segments = None
    try:
        record["native_libraries"] = _ipc_native_library_details()
    except Exception as exc:
        record["native_library_query_error"] = f"{type(exc).__name__}: {exc}"
    try:
        record["rank"] = dist.get_rank()
        record["before_context"] = _ipc_bucket_context()
        before_segments = torch.cuda.memory_snapshot(include_traces=False)
    except Exception as exc:
        record["before_query_error"] = f"{type(exc).__name__}: {exc}"
    try:
        bucket = construct()
    except Exception as exc:
        _log_ipc_diagnostic(record, "bucket_creation_failed", exc)
        raise
    try:
        flat = bucket.get_flattened_tensor()
        record["after_context"] = _ipc_bucket_context()
        record["output_ptr"] = flat.data_ptr()
        record["segment_after"] = _ipc_segment_details(flat)
        if before_segments is not None:
            record["segment_before"] = _ipc_segment_details(flat, before_segments)
            if record["segment_after"]["segment_found"]:
                record["segment_address_seen_before"] = (
                    record["segment_before"].get("allocation_address")
                    == record["segment_after"]["allocation_address"]
                )
        # Address presence is an observation, not proof of allocation identity:
        # a freed segment's virtual address could be reused between snapshots.
    except Exception as exc:
        record["after_query_error"] = f"{type(exc).__name__}: {exc}"
    _log_ipc_diagnostic(record, "bucket_allocation")
    return bucket


def _serialize_ipc_payload(payload):
    # Only the Qwen3.8 diagnostic wrapper opts in. Normal/Qwen3 calls keep the
    # original serializer path without device synchronization or TMS queries.
    if os.environ.get("BRIDGE060_QWEN38_IPC_DIAGNOSTICS") != "1":
        return MultiprocessingSerializer.serialize(payload, output_str=True)

    flat = payload["flattened_tensor"]
    info = {
        "rank": dist.get_rank(),
        "thread_id": threading.get_ident(),
        "device": str(flat.device),
        "env": {key: os.environ.get(key) for key in (
            "CUDA_VISIBLE_DEVICES", "LD_PRELOAD", "TMS_INIT_ENABLE",
            "PYTORCH_ALLOC_CONF", "PYTORCH_CUDA_ALLOC_CONF",
        )},
    }
    try:
        info.update({
            "dtype": str(flat.dtype),
            "shape": list(flat.shape),
            "nbytes": flat.numel() * flat.element_size(),
            "data_ptr": flat.data_ptr(),
            "storage_ptr": flat.untyped_storage().data_ptr(),
            "storage_nbytes": flat.untyped_storage().nbytes(),
            "current_device": torch.cuda.current_device(),
            "allocator": torch.cuda.memory.get_allocator_backend(),
        })
    except Exception as exc:
        # Even a CUDA metadata query can surface an earlier asynchronous error.
        # Still reach the explicit synchronization boundary and report its result.
        info["metadata_query_error"] = f"{type(exc).__name__}: {exc}"
    _log_ipc_diagnostic(info, "before_sync")
    try:
        # Establish an error boundary after Bridge export/collectives/cat.
        # A pass here does not itself prove IPC support or solve the fault.
        torch.cuda.synchronize(flat.device)
    except Exception as exc:
        _log_ipc_diagnostic(info, "sync_failed", exc)
        raise

    info.update(_ipc_memory_details(flat))
    _log_ipc_diagnostic(info, "before_serialize")
    try:
        result = MultiprocessingSerializer.serialize(payload, output_str=True)
    except Exception as exc:
        _log_ipc_diagnostic(info, "serialize_failed", exc)
        raise
    _log_ipc_diagnostic({"rank": info["rank"], "nbytes": info.get("nbytes")}, "serialize_pass")
    return result


class UpdateWeightFromTensor:
    """
    Update rollout engines from tensor dict:
    load(dict→GPU) → broadcast PP/EP(GPU NCCL) → gather TP(GPU NCCL) → convert HF(GPU) → send.
    Colocated: GPU→CPU serialize → gather_object(Gloo CPU, collects from rollout_num_gpus_per_engine ranks) → Ray IPC to engine.
    Distributed: GPU NCCL broadcast to remote engines.
    """

    def __init__(
        self,
        args: Namespace,
        model: Sequence[torch.nn.Module],
        weights_getter: Callable[[], Mapping[str, torch.Tensor]],
        *,
        model_name: str,
        quantization_config: dict[str, int | str | list[str]] | None,
    ) -> None:
        """
        Compute param buckets, create IPC Gloo groups (rollout_num_gpus_per_engine ranks/group).
        """
        self.args = args
        self.model = model
        self.weights_getter = weights_getter
        self.model_name = model_name
        self.quantization_config = quantization_config
        self.weight_version = 0
        # This owner is populated only while one opt-in Qwen3.8 weight update
        # is in progress and is cleared before control returns to training.
        self._ipc_mem_pool = None

        self._hf_weight_iterator = HfWeightIteratorBase.create(
            args=args, model=model, model_name=model_name, quantization_config=quantization_config
        )

        # create the group within megatron.
        for start_rank in range(0, dist.get_world_size(), self.args.rollout_num_gpus_per_engine):
            end_rank = start_rank + self.args.rollout_num_gpus_per_engine
            group_ranks = list(range(start_rank, end_rank))
            new_group = dist.new_group(ranks=group_ranks, backend="gloo")
            if dist.get_rank() in group_ranks:
                self._ipc_gather_group = new_group
                self._ipc_gather_src = start_rank

        self._model_update_groups = None

    def connect_rollout_engines(
        self, rollout_engines: Sequence[ActorHandle], rollout_engine_lock: ActorHandle
    ) -> None:
        """
        Split colocated/distributed engines. Global source rank (DP=TP=PP=0) creates NCCL
        for distributed. Map ranks to colocated IPC engines.
        """
        self.rollout_engines = rollout_engines
        colocate_engine_nums = (
            self.args.actor_num_nodes * self.args.actor_num_gpus_per_node // self.args.rollout_num_gpus_per_engine
        )
        self.use_distribute = len(rollout_engines) > colocate_engine_nums

        if self.use_distribute:
            self.rollout_engines = rollout_engines[:colocate_engine_nums]
            self.distributed_rollout_engines = rollout_engines[colocate_engine_nums:]
            self._is_distributed_src_rank = (
                mpu.get_data_parallel_rank(with_context_parallel=True) == 0
                and mpu.get_tensor_model_parallel_rank() == 0
                and mpu.get_pipeline_model_parallel_rank() == 0
            )
            self._group_name = "slime"
            if self._is_distributed_src_rank:
                if self._model_update_groups is not None:
                    disconnect_rollout_engines_from_distributed(
                        self.args, self._group_name, self._model_update_groups, self.distributed_rollout_engines
                    )

                self._model_update_groups = connect_rollout_engines_from_distributed(
                    self.args, self._group_name, self.distributed_rollout_engines
                )

        # Here we assume the gpu id of rollout engines and train actors are the same.
        for i, engine in enumerate(self.rollout_engines):
            start_rank = i * self.args.rollout_num_gpus_per_engine
            end_rank = (i + 1) * self.args.rollout_num_gpus_per_engine
            group_ranks = list(range(start_rank, end_rank))
            if dist.get_rank() in group_ranks:
                self._ipc_engine = engine

    @torch.no_grad()
    def update_weights(self) -> None:
        """
        version++, flush caches, process buckets. Progress on rank 0.
        """
        self.weight_version += 1

        rank = dist.get_rank()
        if rank == 0:
            ray.get([engine.pause_generation.remote() for engine in self.rollout_engines])
            ray.get([engine.flush_cache.remote() for engine in self.rollout_engines])
            if self.quantization_config and self.quantization_config["quant_method"] in ["compressed-tensors"]:
                post_process_weights(
                    restore_weights_before_load=True,
                    post_process_quantization=False,
                    rollout_engines=self.rollout_engines,
                )
        dist.barrier(group=get_gloo_group())

        megatron_local_weights = self.weights_getter()

        try:
            for hf_named_tensors in self._hf_weight_iterator.get_hf_weight_chunks(megatron_local_weights):
                refs, long_lived_tensors = self._send_hf_params(hf_named_tensors)
                ray.get(refs)
                del long_lived_tensors, hf_named_tensors
                torch.cuda.ipc_collect()
        except Exception:
            if getattr(self.args, "custom_model_provider_path", None) == (
                "tools.qwen38_27b_bridge.qwen38_27b_bridge_model_provider"
            ):
                # A poisoned CUDA context can abort in MemPool destruction.
                # Record the original traceback before cleanup, without CUDA calls.
                try:
                    logger.exception("[qwen38-ipc] weight export/update failed before pool cleanup")
                except Exception:
                    pass
            raise
        finally:
            # A user-created MemPool remains non-freeable while its Python
            # owner lives. Limit it to this weight update so the surrounding
            # TMS disable() boundary can reclaim its cached segments before
            # training resumes, including when a receiver raises.
            self._ipc_mem_pool = None

        dist.barrier(group=get_gloo_group())
        torch.cuda.ipc_collect()

        # int4/fp4 post_process
        if rank == 0:
            if self.quantization_config and self.quantization_config["quant_method"] in ["compressed-tensors"]:
                post_process_weights(
                    restore_weights_before_load=False,
                    post_process_quantization=True,
                    rollout_engines=self.rollout_engines,
                )
            ray.get([engine.continue_generation.remote() for engine in self.rollout_engines])
        dist.barrier(group=get_gloo_group())

    def _send_hf_params(self, hf_named_tensors) -> tuple[list[ObjectRef], Any]:
        all_refs = []

        if (
            self._ipc_mem_pool is None
            and (os.environ.get("BRIDGE060_QWEN38_IPC_PRIVATE_POOL") == "1"
                 or os.environ.get("BRIDGE060_IPC_PRIVATE_POOL") == "1")
        ):
            self._ipc_mem_pool = _new_ipc_mem_pool()

        refs_colocated, long_lived_tensors = _send_to_colocated_engine(
            hf_named_tensors,
            ipc_engine=self._ipc_engine,
            ipc_gather_src=self._ipc_gather_src,
            ipc_gather_group=self._ipc_gather_group,
            weight_version=self.weight_version,
            ipc_mem_pool=self._ipc_mem_pool,
        )
        all_refs.extend(refs_colocated)

        if self.use_distribute and self._is_distributed_src_rank:
            refs_distributed = update_weights_from_distributed(
                self._group_name,
                self._model_update_groups,
                self.weight_version,
                self.distributed_rollout_engines,
                hf_named_tensors,
            )
            if refs_distributed:
                all_refs.extend(refs_distributed)

        return all_refs, long_lived_tensors


def _send_to_colocated_engine(
    hf_named_tensors: list[tuple[str, torch.Tensor]],
    *,
    ipc_engine,
    ipc_gather_src,
    ipc_gather_group,
    weight_version,
    ipc_mem_pool=None,
) -> tuple[list[ObjectRef], Any]:
    # TODO improve
    long_live_tensors = []

    if getattr(FlattenedTensorBucket, "supports_multi_dtypes", False):
        converted_named_tensors_by_dtypes = {"dtype": hf_named_tensors}
    else:
        converted_named_tensors_by_dtypes = {}
        for name, tensor in hf_named_tensors:
            dtype = tensor.dtype
            if dtype not in converted_named_tensors_by_dtypes:
                converted_named_tensors_by_dtypes[dtype] = []
            converted_named_tensors_by_dtypes[dtype].append((name, tensor))

    serialized_tensors = []
    for _dtype, named_tensors in converted_named_tensors_by_dtypes.items():
        flattened_tensor_bucket = _build_ipc_bucket(
            named_tensors,
            ipc_mem_pool=ipc_mem_pool,
        )
        metadata = flattened_tensor_bucket.get_metadata()
        flattened_tensor_data = {
            "flattened_tensor": flattened_tensor_bucket.get_flattened_tensor(),
            "metadata": metadata,
        }
        long_live_tensors.append(flattened_tensor_data)
        serialized_tensors.append(_serialize_ipc_payload(flattened_tensor_data))

    serialized_named_tensors = (
        [None] * dist.get_world_size(ipc_gather_group) if ipc_gather_src == dist.get_rank() else None
    )
    dist.gather_object(
        serialized_tensors,
        object_gather_list=serialized_named_tensors,
        dst=ipc_gather_src,
        group=ipc_gather_group,
    )

    refs = []
    if dist.get_rank() == ipc_gather_src:
        # TODO: here we assume all ranks have the same number of dtypes, not sure if that is correct.
        num_dtypes = len(serialized_named_tensors[0])
        for i in range(num_dtypes):
            kwargs = {
                "serialized_named_tensors": [tensors[i] for tensors in serialized_named_tensors],
                "load_format": "flattened_bucket",
                "weight_version": str(weight_version),
            }
            refs.append(ipc_engine.update_weights_from_tensor.remote(**kwargs))

    return refs, long_live_tensors
