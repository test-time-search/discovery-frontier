"""New Torch collective dispatch, including MCore's early-cached aliases."""

from contextlib import nullcontext
from datetime import timedelta
import os
from types import SimpleNamespace

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from slime.utils import distributed_utils
from slime.utils import reloadable_process_group as rpg

NUM_GPUS = 0


@pytest.mark.parametrize("method,check_memory", [
    ("all_gather_single", True),
    ("reduce_scatter_single", True),
    ("all_gather_single_coalesced", False),
    ("reduce_scatter_single_coalesced", True),
])
def test_new_group_methods_forward_to_live_inner_group(monkeypatch, method, check_memory):
    calls, guards = [], []
    work = object()

    def record(*args, **kwargs):
        calls.append((args, kwargs))
        return work

    monkeypatch.setattr(rpg.dist, "get_rank", lambda group: 0)
    monkeypatch.setattr(rpg.dist, "get_world_size", lambda group: 2)
    monkeypatch.setattr(rpg.ReloadableProcessGroup, "GROUPS", {})
    monkeypatch.setattr(rpg, "_wrap_low_level_call", lambda **kw: guards.append(kw) or nullcontext())
    inner = SimpleNamespace(**{method: record})
    group = rpg.ReloadableProcessGroup(inner, [0, 1])
    args, kwargs = (object(), object()), {"opts": object()}
    # Inherited C++ methods do not call __getattr__; these must be overrides.
    assert method in rpg.ReloadableProcessGroup.__dict__
    assert getattr(group, method)(*args, **kwargs) is work
    assert calls == [(args, kwargs)]
    assert guards == [{"check_memory": check_memory}]

    group.group = None
    with pytest.raises(RuntimeError, match="inactive"):
        getattr(group, method)(*args, **kwargs)
    assert len(calls) == 1
    second_work = object()
    group.group = SimpleNamespace(**{method: lambda *a, **kw: second_work})
    assert getattr(group, method)(*args, **kwargs) is second_work


@pytest.mark.parametrize("old,new", [
    ("_allgather_base", "all_gather_single"),
    ("_reduce_scatter_base", "reduce_scatter_single"),
    ("allgather_into_tensor_coalesced", "all_gather_single_coalesced"),
    ("reduce_scatter_tensor_coalesced", "reduce_scatter_single_coalesced"),
])
def test_new_aliases_preserve_corresponding_memory_guard(old, new):
    assert rpg._should_check_memory_for_comm(new) == rpg._should_check_memory_for_comm(old)


def _run_tensor_alias_worker(rank, world_size, rendezvous_path, hide_new_exports):
    # Match MCore's import-time caching BEFORE Slime patches torch.distributed.
    cached_gather = dist.all_gather_into_tensor
    cached_scatter = dist.reduce_scatter_tensor
    cached_new_gather = getattr(dist, "all_gather_single", None)
    cached_new_scatter = getattr(dist, "reduce_scatter_single", None)
    if hide_new_exports:
        for name in ("all_gather_single", "reduce_scatter_single"):
            if hasattr(dist, name):
                delattr(dist, name)

    timeout = timedelta(seconds=30)
    os.environ["GLOO_SOCKET_IFNAME"] = "lo"
    rpg.monkey_patch_torch_dist()
    if hide_new_exports:
        assert not hasattr(dist, "all_gather_single")
        assert not hasattr(dist, "reduce_scatter_single")
    elif cached_new_gather is not None:
        assert dist.all_gather_single is not cached_new_gather
        assert dist.reduce_scatter_single is not cached_new_scatter
    # Registration remains idempotent.
    patched_gather = getattr(dist, "all_gather_single", None)
    rpg.monkey_patch_torch_dist()
    assert getattr(dist, "all_gather_single", None) is patched_gather

    dist.init_process_group(backend="gloo", init_method=f"file://{rendezvous_path}",
                            rank=rank, world_size=world_size, timeout=timeout)
    distributed_utils.init_gloo_group()
    rpg.register_default_process_group(timeout)
    group = dist.new_group(ranks=list(range(world_size)), backend="gloo", timeout=timeout)
    assert isinstance(group, rpg.ReloadableProcessGroup)
    # Exercise the existing full WORLD lifecycle on CPU, as in the world tests.
    rpg._uses_nccl = lambda backend: True
    rpg.available_memory = lambda: {"free_GB": 100}
    rpg.print_memory = lambda *args: {"test": "cpu"}
    pairs = [(cached_gather, cached_scatter), (dist.all_gather_into_tensor, dist.reduce_scatter_tensor)]
    if not hide_new_exports and cached_new_gather is not None:
        pairs += [(cached_new_gather, cached_new_scatter), (dist.all_gather_single, dist.reduce_scatter_single)]

    try:
        for cycle in range(3):
            for gather, scatter in pairs:
                for async_op in (False, True):
                    inputs = torch.full((2,), float(rank + 1))
                    gathered = torch.empty(world_size * 2)
                    work = gather(gathered, inputs, group=group, async_op=async_op)
                    if async_op:
                        work.wait()
                    expected = torch.arange(1, world_size + 1, dtype=torch.float32).repeat_interleave(2)
                    assert torch.equal(gathered, expected)

                    reduced = torch.empty(2)
                    source = torch.full((world_size * 2,), float(rank + 1))
                    work = scatter(reduced, source, group=group, async_op=async_op)
                    if async_op:
                        work.wait()
                    assert torch.equal(reduced, torch.full((2,), float(world_size * (world_size + 1) // 2)))
            if cycle < 2:
                rpg.destroy_process_groups()
                assert group.group is None
                rpg.reload_process_groups()
                assert group.group is not None
    finally:
        dist.destroy_process_group()


@pytest.mark.parametrize("hide_new_exports", [False, True])
def test_cached_and_public_tensor_aliases_survive_world_reload(tmp_path, hide_new_exports):
    mp.spawn(_run_tensor_alias_worker,
             args=(2, str(tmp_path / "tensor-rendezvous"), hide_new_exports), nprocs=2, join=True)
