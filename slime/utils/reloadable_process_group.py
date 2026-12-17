import json
import logging
import os
import time
from collections.abc import Callable
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import timedelta
from typing import Any

import torch
import torch.distributed as dist
from torch.distributed.distributed_c10d import PrefixStore, _get_default_group, _get_default_store

from slime.utils.distributed_utils import get_gloo_group, init_gloo_group, set_gloo_group
from slime.utils.memory_utils import available_memory, clear_memory, print_memory

logger = logging.getLogger(__name__)

old_new_group_dict = {}
default_process_group_states = {}


@dataclass
class _DefaultProcessGroupState:
    backend: str
    timeout: timedelta
    store: Any
    rank: int
    world_size: int
    generation: int = 0
    nccl_world_destroyed: bool = False
    failure_stage: str | None = None


@dataclass
class _LifecycleAttempt:
    transition: str
    stage: str = "start"


def register_default_process_group(timeout: timedelta) -> None:
    """Register the default WORLD group for coordinated destroy/reload.

    The store reference deliberately survives ``destroy_process_group``.  A
    distinct PrefixStore namespace is used for every replacement WORLD so
    rendezvous keys from an earlier generation cannot be reused.
    """
    if not dist.is_initialized():
        raise RuntimeError("Cannot register WORLD before torch.distributed is initialized")

    pid = os.getpid()
    state = _DefaultProcessGroupState(
        backend=str(dist.get_backend()),
        timeout=timeout,
        store=_get_default_store(),
        rank=dist.get_rank(),
        world_size=dist.get_world_size(),
    )
    default_process_group_states[pid] = state
    logger.info(
        "Registered default WORLD process group for reload: backend=%s, rank=%s, world_size=%s",
        state.backend,
        state.rank,
        state.world_size,
    )


def _uses_nccl(backend: str) -> bool:
    return "nccl" in backend.lower()


def _new_default_process_group(state: _DefaultProcessGroupState, backend: str) -> None:
    state.generation += 1
    store = PrefixStore(f"slime-reloadable-world-{state.generation}-{backend}", state.store)
    dist.init_process_group(
        backend=backend,
        store=store,
        rank=state.rank,
        world_size=state.world_size,
        timeout=state.timeout,
    )


def _read_process_resources() -> dict[str, Any]:
    """Best-effort FD snapshots; observability must never affect training."""
    fd_count = None
    system_file_nr = None
    try:
        fd_count = len(os.listdir("/proc/self/fd"))
    except (OSError, TypeError, ValueError):
        pass
    try:
        with open("/proc/sys/fs/file-nr", encoding="utf-8") as file_nr:
            values = [int(value) for value in file_nr.read().split()]
        if len(values) == 3:
            system_file_nr = values
    except (OSError, TypeError, ValueError):
        pass
    return {"fd_count": fd_count, "system_file_nr": system_file_nr}


def _group_counts(pid: int) -> tuple[int, int]:
    groups = ReloadableProcessGroup.GROUPS.get(pid, [])
    return len(groups), sum(group.group is not None for group in groups)


def get_process_group_lifecycle_snapshot() -> dict[str, Any]:
    """Return process-local lifecycle state for diagnostics and soak tests."""
    pid = os.getpid()
    state = default_process_group_states.get(pid)
    registered_count, active_count = _group_counts(pid)
    return {
        "registered": state is not None,
        "backend": None if state is None else state.backend,
        "rank": None if state is None else state.rank,
        "world_size": None if state is None else state.world_size,
        "generation": None if state is None else state.generation,
        "world_destroyed": None if state is None else state.nccl_world_destroyed,
        "failure_stage": None if state is None else state.failure_stage,
        "registered_group_count": registered_count,
        "active_group_count": active_count,
    }


def _emit_lifecycle_telemetry(
    *,
    attempt: _LifecycleAttempt,
    started_at: float,
    resources_before: dict[str, Any],
    error: Exception | None = None,
) -> None:
    """Emit one machine-readable lifecycle record without changing control flow."""
    try:
        resources_after = _read_process_resources()
        snapshot = get_process_group_lifecycle_snapshot()
        fd_before = resources_before["fd_count"]
        fd_after = resources_after["fd_count"]
        payload = {
            "pid": os.getpid(),
            "rank": snapshot["rank"],
            "transition": attempt.transition,
            "status": "failed" if error is not None else "success",
            "stage": attempt.stage,
            "generation": snapshot["generation"],
            "registered_group_count": snapshot["registered_group_count"],
            "active_group_count": snapshot["active_group_count"],
            "fd_before": fd_before,
            "fd_after": fd_after,
            "fd_delta": None if fd_before is None or fd_after is None else fd_after - fd_before,
            "system_file_nr_before": resources_before["system_file_nr"],
            "system_file_nr_after": resources_after["system_file_nr"],
            "elapsed_ms": round((time.monotonic() - started_at) * 1000, 3),
            "failure_stage": attempt.stage if error is not None else None,
            "error_type": None if error is None else type(error).__name__,
            "error_message": None if error is None else str(error),
        }
        log = logger.error if error is not None else logger.info
        log("[pg-lifecycle] %s", json.dumps(payload, sort_keys=True, separators=(",", ":")))
    except Exception:
        # Diagnostics are best-effort, including when a logging handler itself
        # is broken, and must never change distributed control flow.
        return


def _run_lifecycle_transition(
    transition: str,
    operation: Callable[[_LifecycleAttempt], None],
) -> None:
    started_at = time.monotonic()
    resources_before = _read_process_resources()
    attempt = _LifecycleAttempt(transition=transition)
    state = default_process_group_states.get(os.getpid())
    try:
        if state is not None and state.failure_stage is not None:
            attempt.stage = "blocked_after_failure"
            raise RuntimeError(
                "Process-group lifecycle is unusable after failure at "
                f"{state.failure_stage}; all ranks must terminate instead of retrying"
            )
        operation(attempt)
    except Exception as error:
        if state is not None and state.failure_stage is None:
            state.failure_stage = attempt.stage
        _emit_lifecycle_telemetry(
            attempt=attempt,
            started_at=started_at,
            resources_before=resources_before,
            error=error,
        )
        raise
    _emit_lifecycle_telemetry(
        attempt=attempt,
        started_at=started_at,
        resources_before=resources_before,
    )


def _destroy_default_nccl_process_group(
    state: _DefaultProcessGroupState,
    attempt: _LifecycleAttempt,
) -> None:
    # Pipeline ranks may own different overlapping subsets of groups.  A
    # rank-local, per-subgroup teardown lets one rank start rebuilding while
    # another is still shutting down and can deadlock in new_group().  WORLD
    # destruction makes PyTorch tear down every registered backend in its
    # canonical global order; wrappers are invalidated only after that.
    attempt.stage = "barrier_canonical_gloo"
    dist.barrier(group=get_gloo_group())
    attempt.stage = "destroy_world"
    dist.destroy_process_group()
    attempt.stage = "invalidate_subgroups"
    ReloadableProcessGroup.invalidate_process_groups()
    attempt.stage = "clear_canonical_gloo"
    set_gloo_group(None)

    attempt.stage = "initialize_temporary_gloo_world"
    _new_default_process_group(state, backend="gloo")
    attempt.stage = "bind_temporary_gloo_world"
    set_gloo_group(_get_default_group())
    state.nccl_world_destroyed = True
    attempt.stage = "complete"


def _reload_default_process_group(
    state: _DefaultProcessGroupState,
    attempt: _LifecycleAttempt,
) -> None:
    # While asleep WORLD itself is Gloo, so this readiness barrier cannot
    # allocate a CUDA communicator before every rank reaches wake-up.
    attempt.stage = "barrier_temporary_gloo_world"
    dist.barrier()
    attempt.stage = "destroy_temporary_gloo_world"
    dist.destroy_process_group()
    attempt.stage = "clear_temporary_gloo_world"
    set_gloo_group(None)

    attempt.stage = "initialize_default_world"
    _new_default_process_group(state, backend=state.backend)
    attempt.stage = "initialize_canonical_gloo"
    init_gloo_group()
    state.nccl_world_destroyed = False


_COMM_MEMORY_CHECK_SKIP_OPS = {
    "all_gather_into_tensor",
    "allgather_into_tensor_coalesced",
    "all_gather_single_coalesced",
    "barrier",
    "broadcast_object_list",
    "reduce_scatter_tensor",
    "all_to_all_single",
    "isend",
    "irecv",
}


def _should_check_memory_for_comm(op_name: str) -> bool:
    return op_name not in _COMM_MEMORY_CHECK_SKIP_OPS


def monkey_patch_torch_dist():
    pid = os.getpid()
    if pid in old_new_group_dict:
        assert dist.old_new_group == old_new_group_dict[pid]
        return

    logger.info("Applying monkey patch to torch.distributed")

    old_new_group = dist.new_group
    old_new_group_dict[pid] = old_new_group
    dist.old_new_group = old_new_group

    def new_group(*args, **kwargs):
        group = old_new_group(*args, **kwargs)
        explicit_backend = args[2] if len(args) >= 3 else kwargs.get("backend")
        backend = str(explicit_backend) if explicit_backend is not None else str(dist.get_backend())

        # Before WORLD is registered, preserve the historical behavior of
        # leaving CPU groups and singleton groups untouched.  Once WORLD is
        # registered its destruction invalidates every subgroup, so every
        # cached group must become reloadable regardless of backend or size.
        if backend == "gloo" and pid not in default_process_group_states:
            return group

        # Get ranks from arguments
        if len(args) >= 1 and args[0] is not None:
            ranks = args[0]
        elif "ranks" in kwargs and kwargs["ranks"] is not None:
            ranks = kwargs["ranks"]
        else:
            # If no ranks specified, use all ranks in world
            ranks = list(range(dist.get_world_size()))

        if len(ranks) == 1 and pid not in default_process_group_states:
            return group

        group = ReloadableProcessGroup(
            group,
            ranks,
            creation_args=args,
            creation_kwargs=kwargs,
            backend=backend,
        )
        return group

    dist.new_group = new_group

    def get_new_query_function(func):
        """Unwrap process groups for metadata queries without a GPU memory check."""

        def new_function(*args, **kwargs):
            args = tuple(_unwrap_process_group(arg) for arg in args)
            kwargs = {key: _unwrap_process_group(value) for key, value in kwargs.items()}
            return func(*args, **kwargs)

        return new_function

    def get_new_comm_function(func, op_name: str):
        """Unwrap process groups and preserve the existing communication guard."""

        def new_function(*args, **kwargs):
            args = tuple(_unwrap_process_group(arg) for arg in args)
            kwargs = {key: _unwrap_process_group(value) for key, value in kwargs.items()}
            with _wrap_low_level_call(check_memory=_should_check_memory_for_comm(op_name)):
                return func(*args, **kwargs)

        return new_function

    dist.get_rank = get_new_query_function(dist.get_rank)
    dist.get_world_size = get_new_query_function(dist.get_world_size)
    dist.get_backend = get_new_query_function(dist.get_backend)
    dist.get_global_rank = get_new_query_function(dist.get_global_rank)
    dist.get_group_rank = get_new_query_function(dist.get_group_rank)
    dist.get_process_group_ranks = get_new_query_function(dist.get_process_group_ranks)

    dist.all_reduce = get_new_comm_function(dist.all_reduce, "all_reduce")
    dist.all_gather = get_new_comm_function(dist.all_gather, "all_gather")
    dist.all_gather_into_tensor = get_new_comm_function(dist.all_gather_into_tensor, "all_gather_into_tensor")
    dist.all_gather_object = get_new_comm_function(dist.all_gather_object, "all_gather_object")
    dist.all_to_all = get_new_comm_function(dist.all_to_all, "all_to_all")
    dist.all_to_all_single = get_new_comm_function(dist.all_to_all_single, "all_to_all_single")
    dist.broadcast = get_new_comm_function(dist.broadcast, "broadcast")
    dist.broadcast_object_list = get_new_comm_function(dist.broadcast_object_list, "broadcast_object_list")
    dist.reduce = get_new_comm_function(dist.reduce, "reduce")
    dist.reduce_scatter = get_new_comm_function(dist.reduce_scatter, "reduce_scatter")
    dist.reduce_scatter_tensor = get_new_comm_function(dist.reduce_scatter_tensor, "reduce_scatter_tensor")
    # New Torch public names retain the memory guard of their legacy aliases.
    # MCore may cache those aliases before this patch; the PG overrides below
    # also cover that route. Older Torch installations have neither new name.
    if hasattr(dist, "all_gather_single"):
        dist.all_gather_single = get_new_comm_function(dist.all_gather_single, "all_gather_into_tensor")
    if hasattr(dist, "reduce_scatter_single"):
        dist.reduce_scatter_single = get_new_comm_function(dist.reduce_scatter_single, "reduce_scatter_tensor")
    dist.scatter = get_new_comm_function(dist.scatter, "scatter")
    dist.scatter_object_list = get_new_comm_function(dist.scatter_object_list, "scatter_object_list")
    dist.gather = get_new_comm_function(dist.gather, "gather")
    dist.gather_object = get_new_comm_function(dist.gather_object, "gather_object")
    dist.barrier = get_new_comm_function(dist.barrier, "barrier")
    dist.send = get_new_comm_function(dist.send, "send")
    dist.send_object_list = get_new_comm_function(dist.send_object_list, "send_object_list")
    dist.recv = get_new_comm_function(dist.recv, "recv")
    dist.recv_object_list = get_new_comm_function(dist.recv_object_list, "recv_object_list")
    dist._coalescing_manager = get_new_comm_function(dist._coalescing_manager, "_coalescing_manager")

    # p2p
    old_isend = dist.isend
    old_irecv = dist.irecv

    dist.isend = get_new_comm_function(dist.isend, "isend")
    dist.irecv = get_new_comm_function(dist.irecv, "irecv")

    def get_new_p2pop_function(func):
        def new_function(*args, **kwargs):
            def convert(arg):
                if isinstance(arg, ReloadableProcessGroup):
                    return arg._require_group()
                elif arg == dist.isend:
                    arg = old_isend
                elif arg == dist.irecv:
                    arg = old_irecv
                return arg

            args = (convert(arg) for arg in args)
            kwargs = {k: convert(v) for k, v in kwargs.items()}
            return func(*args, **kwargs)

        return new_function

    dist.P2POp.__new__ = get_new_p2pop_function(dist.P2POp.__new__)
    dist.P2POp.__init__ = get_new_p2pop_function(dist.P2POp.__init__)


def _unwrap_process_group(value):
    if isinstance(value, ReloadableProcessGroup):
        return value._require_group()
    return value


class ReloadableProcessGroup(torch.distributed.ProcessGroup):
    GROUPS = {}

    def __init__(self, group, ranks, *, creation_args=(), creation_kwargs=None, backend="nccl"):
        super().__init__(
            rank=dist.get_rank(group),
            size=dist.get_world_size(group),
        )
        self.group = group
        self.group_info = {
            "ranks": ranks,
            "args": tuple(creation_args),
            "kwargs": dict(creation_kwargs or {}),
            "backend": backend,
        }
        pid = os.getpid()
        if pid not in ReloadableProcessGroup.GROUPS:
            ReloadableProcessGroup.GROUPS[pid] = []
        ReloadableProcessGroup.GROUPS[pid].append(self)

    def __getattr__(self, name):
        return getattr(self._require_group(), name)

    def _require_group(self):
        if self.group is None:
            raise RuntimeError("ReloadableProcessGroup is inactive; call reload_process_groups() first")
        return self.group

    @staticmethod
    def destroy_process_groups():
        pid = os.getpid()
        for reloadable_group in ReloadableProcessGroup.GROUPS.get(pid, []):
            if reloadable_group.group is None:
                continue
            try:
                dist.destroy_process_group(reloadable_group.group)
            except ValueError as e:
                logger.warning(
                    f"Process group already invalid/destroyed; skipping cleanup. Exception: {e}",
                    exc_info=True,
                )

            del reloadable_group.group
            reloadable_group.group = None

    @staticmethod
    def invalidate_process_groups():
        """Drop stale handles after WORLD destruction closed all subgroups."""
        pid = os.getpid()
        for reloadable_group in ReloadableProcessGroup.GROUPS.get(pid, []):
            reloadable_group.group = None

    @staticmethod
    def reload_process_groups():
        pid = os.getpid()
        reloadable_groups = ReloadableProcessGroup.GROUPS.get(pid, [])
        backend_counts = {}
        for reloadable_group in reloadable_groups:
            backend = reloadable_group.group_info["backend"]
            backend_counts[backend] = backend_counts.get(backend, 0) + 1
        logger.info(
            "Reloading %s process groups in pid %s: %s",
            len(reloadable_groups),
            pid,
            backend_counts,
        )
        old_new_group = old_new_group_dict.get(pid)
        for reloadable_group in reloadable_groups:
            if reloadable_group.group is not None:
                continue
            if old_new_group is None:
                raise RuntimeError("torch.distributed.new_group was not registered before subgroup reload")
            group = old_new_group(
                *reloadable_group.group_info["args"],
                **reloadable_group.group_info["kwargs"],
            )
            reloadable_group.group = group

    def rank(self) -> int:
        return self._require_group().rank()

    def size(self) -> int:
        return self._require_group().size()

    def name(self) -> str:
        return self._require_group().name()

    def shutdown(self) -> None:
        if self.group is not None:
            self.group.shutdown()

    def abort(self) -> None:
        if self.group is not None:
            self.group.abort()

    def _fwd(self, method, *args, **kwargs):
        inner = self._require_group()
        with _wrap_low_level_call(check_memory=_should_check_memory_for_comm(method)):
            return getattr(inner, method)(*args, **kwargs)

    def _fwd_query(self, method, *args, **kwargs):
        return getattr(self._require_group(), method)(*args, **kwargs)

    def barrier(self, *a, **kw):
        return self._fwd("barrier", *a, **kw)

    def broadcast(self, *a, **kw):
        return self._fwd("broadcast", *a, **kw)

    def allreduce(self, *a, **kw):
        return self._fwd("allreduce", *a, **kw)

    def allreduce_coalesced(self, *a, **kw):
        return self._fwd("allreduce_coalesced", *a, **kw)

    def reduce(self, *a, **kw):
        return self._fwd("reduce", *a, **kw)

    def allgather(self, *a, **kw):
        return self._fwd("allgather", *a, **kw)

    def _allgather_base(self, *a, **kw):
        return self._fwd("_allgather_base", *a, **kw)

    # These names exist on the new C++ ProcessGroup base, so __getattr__ cannot
    # forward them. Without overrides Torch dispatches to this backend-less shell.
    def all_gather_single(self, *a, **kw):
        return self._fwd("all_gather_single", *a, **kw)

    def allgather_coalesced(self, *a, **kw):
        return self._fwd("allgather_coalesced", *a, **kw)

    def allgather_into_tensor_coalesced(self, *a, **kw):
        return self._fwd("allgather_into_tensor_coalesced", *a, **kw)

    def all_gather_single_coalesced(self, *a, **kw):
        return self._fwd("all_gather_single_coalesced", *a, **kw)

    def gather(self, *a, **kw):
        return self._fwd("gather", *a, **kw)

    def scatter(self, *a, **kw):
        return self._fwd("scatter", *a, **kw)

    def reduce_scatter(self, *a, **kw):
        return self._fwd("reduce_scatter", *a, **kw)

    def _reduce_scatter_base(self, *a, **kw):
        return self._fwd("_reduce_scatter_base", *a, **kw)

    def reduce_scatter_single(self, *a, **kw):
        return self._fwd("reduce_scatter_single", *a, **kw)

    def reduce_scatter_tensor_coalesced(self, *a, **kw):
        return self._fwd("reduce_scatter_tensor_coalesced", *a, **kw)

    def reduce_scatter_single_coalesced(self, *a, **kw):
        return self._fwd("reduce_scatter_single_coalesced", *a, **kw)

    def alltoall_base(self, *a, **kw):
        return self._fwd("alltoall_base", *a, **kw)

    def alltoall(self, *a, **kw):
        return self._fwd("alltoall", *a, **kw)

    def send(self, *a, **kw):
        return self._fwd("send", *a, **kw)

    def recv(self, *a, **kw):
        return self._fwd("recv", *a, **kw)

    def recv_anysource(self, *a, **kw):
        return self._fwd("recv_anysource", *a, **kw)

    def _start_coalescing(self, *a, **kw):
        return self._fwd_query("_start_coalescing", *a, **kw)

    def _end_coalescing(self, *a, **kw):
        return self._fwd("_end_coalescing", *a, **kw)

    def _get_backend_name(self):
        return self._fwd_query("_get_backend_name")

    def _get_backend(self, *a, **kw):
        return self._fwd_query("_get_backend", *a, **kw)

    def _set_default_backend(self, *a, **kw):
        return self._fwd_query("_set_default_backend", *a, **kw)

    @property
    def bound_device_id(self):
        return self._require_group().bound_device_id

    @bound_device_id.setter
    def bound_device_id(self, dev):
        self._require_group().bound_device_id = dev


def destroy_process_groups():
    """Destroy registered groups using one globally ordered WORLD teardown."""

    def operation(attempt: _LifecycleAttempt) -> None:
        state = default_process_group_states.get(os.getpid())
        if state is not None and state.nccl_world_destroyed:
            attempt.stage = "already_destroyed"
            return
        if state is not None and _uses_nccl(state.backend):
            _destroy_default_nccl_process_group(state, attempt)
            return
        attempt.stage = "destroy_subgroups"
        ReloadableProcessGroup.destroy_process_groups()
        attempt.stage = "complete"

    _run_lifecycle_transition("destroy", operation)


def reload_process_groups():
    """Restore WORLD when needed and recreate every registered subgroup."""

    def operation(attempt: _LifecycleAttempt) -> None:
        state = default_process_group_states.get(os.getpid())
        if state is not None and state.nccl_world_destroyed:
            _reload_default_process_group(state, attempt)
        attempt.stage = "reload_subgroups"
        ReloadableProcessGroup.reload_process_groups()
        attempt.stage = "complete"

    _run_lifecycle_transition("reload", operation)


@contextmanager
def _wrap_low_level_call(check_memory: bool = True):
    try:
        if check_memory:
            mem_info = available_memory()
            if mem_info["free_GB"] < 5:
                clear_memory()
        yield
    except Exception as e:
        mem_info = print_memory("after torch distributed error")
        e.add_note(f"{mem_info=}")
        raise
