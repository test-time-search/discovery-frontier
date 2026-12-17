from __future__ import annotations

import json
import logging
import os
from datetime import timedelta
from types import SimpleNamespace

import pytest
import torch.distributed as dist
import torch.multiprocessing as mp

from slime.utils import distributed_utils
from slime.utils import reloadable_process_group as rpg

NUM_GPUS = 0


def _run_pp_group_reload_worker(rank: int, world_size: int, rendezvous_path: str) -> None:
    timeout = timedelta(seconds=60)
    os.environ["GLOO_SOCKET_IFNAME"] = "lo"
    rpg.monkey_patch_torch_dist()
    dist.init_process_group(
        backend="gloo",
        init_method=f"file://{rendezvous_path}",
        rank=rank,
        world_size=world_size,
        timeout=timeout,
    )
    distributed_utils.init_gloo_group()
    rpg.register_default_process_group(timeout=timeout)

    # The contract under test is globally ordered WORLD/subgroup teardown.  A
    # Gloo WORLD exercises that ordering without requiring CUDA in this suite.
    rpg._uses_nccl = lambda _backend: True
    group_specs = [
        ([0], "TP_0"),
        ([1], "TP_1"),
        ([2], "TP_2"),
        ([3], "TP_3"),
        ([0, 1, 2, 3], "PP"),
        ([0, 3], "EMBEDDING"),
        ([0], "POSITION_EMBEDDING"),
        ([0, 2], "DP_0"),
        ([1, 3], "DP_1"),
    ]
    groups = [
        dist.new_group(ranks=ranks, backend="gloo", timeout=timeout, group_desc=description)
        for ranks, description in group_specs
    ]
    pp_group = groups[4]

    for cycle in range(10):
        rpg.destroy_process_groups()
        assert all(group.group is None for group in groups)
        with pytest.raises(RuntimeError, match="inactive"):
            dist.get_world_size(pp_group)

        # Repeating sleep is a no-op: it must not advance WORLD generation.
        rpg.destroy_process_groups()
        assert rpg.get_process_group_lifecycle_snapshot()["generation"] == 2 * cycle + 1

        rpg.reload_process_groups()
        assert all(group.group is not None for group in groups)
        dist.barrier(group=pp_group)
        assert dist.get_world_size(pp_group) == world_size

        snapshot = rpg.get_process_group_lifecycle_snapshot()
        assert snapshot["generation"] == 2 * (cycle + 1)
        assert snapshot["registered_group_count"] == len(groups)
        assert snapshot["active_group_count"] == len(groups)
        assert not snapshot["world_destroyed"]

        # Repeating wake may scan the registry but cannot rebuild live groups.
        rpg.reload_process_groups()
        assert rpg.get_process_group_lifecycle_snapshot()["generation"] == 2 * (cycle + 1)

    dist.destroy_process_group()


def _run_object_collective_worker(rank: int, world_size: int, rendezvous_path: str) -> None:
    timeout = timedelta(seconds=30)
    os.environ["GLOO_SOCKET_IFNAME"] = "lo"
    rpg.monkey_patch_torch_dist()
    dist.init_process_group(
        backend="gloo",
        init_method=f"file://{rendezvous_path}",
        rank=rank,
        world_size=world_size,
        timeout=timeout,
    )
    distributed_utils.init_gloo_group()
    rpg.register_default_process_group(timeout=timeout)
    group = dist.new_group(ranks=list(range(world_size)), backend="gloo", timeout=timeout)
    assert isinstance(group, rpg.ReloadableProcessGroup)

    # Object collectives are communication operations.  Stub only the CUDA
    # memory guard so this remains a CPU contract test for wrapper unwrapping.
    rpg.available_memory = lambda: {"free_GB": 100}

    broadcast_values = [{"source": 0}] if rank == 0 else [None]
    dist.broadcast_object_list(broadcast_values, src=0, group=group)
    assert broadcast_values == [{"source": 0}]

    gathered = [None] * world_size
    dist.all_gather_object(gathered, {"rank": rank}, group=group)
    assert gathered == [{"rank": current_rank} for current_rank in range(world_size)]

    scattered = [None]
    scatter_input = [f"rank-{current_rank}" for current_rank in range(world_size)] if rank == 0 else None
    dist.scatter_object_list(scattered, scatter_input, src=0, group=group)
    assert scattered == [f"rank-{rank}"]

    gather_output = [None] * world_size if rank == 0 else None
    dist.gather_object(rank, gather_output, dst=0, group=group)
    if rank == 0:
        assert gather_output == list(range(world_size))

    if rank == 0:
        dist.send_object_list(["object-p2p"], dst=1, group=group)
    else:
        received = [None]
        dist.recv_object_list(received, src=0, group=group)
        assert received == ["object-p2p"]

    dist.destroy_process_group()


@pytest.mark.unit
def test_register_default_process_group_requires_initialized_world(monkeypatch):
    monkeypatch.setattr(rpg.dist, "is_initialized", lambda: False)

    with pytest.raises(RuntimeError, match="before torch.distributed is initialized"):
        rpg.register_default_process_group(timeout=timedelta(minutes=1))


@pytest.mark.unit
def test_register_default_process_group_captures_rendezvous_state(monkeypatch):
    timeout = timedelta(minutes=7)
    monkeypatch.setattr(rpg, "default_process_group_states", {})
    monkeypatch.setattr(rpg.ReloadableProcessGroup, "GROUPS", {})
    monkeypatch.setattr(rpg.dist, "is_initialized", lambda: True)
    monkeypatch.setattr(rpg.dist, "get_backend", lambda: "nccl")
    monkeypatch.setattr(rpg.dist, "get_rank", lambda: 3)
    monkeypatch.setattr(rpg.dist, "get_world_size", lambda: 8)
    monkeypatch.setattr(rpg, "_get_default_store", lambda: "rendezvous-store")

    rpg.register_default_process_group(timeout=timeout)

    state = rpg.default_process_group_states[rpg.os.getpid()]
    assert state.backend == "nccl"
    assert state.timeout == timeout
    assert state.store == "rendezvous-store"
    assert state.rank == 3
    assert state.world_size == 8
    assert not state.nccl_world_destroyed
    assert rpg.get_process_group_lifecycle_snapshot() == {
        "registered": True,
        "backend": "nccl",
        "rank": 3,
        "world_size": 8,
        "generation": 0,
        "world_destroyed": False,
        "failure_stage": None,
        "registered_group_count": 0,
        "active_group_count": 0,
    }


@pytest.mark.unit
def test_world_and_subgroups_follow_destroy_reload_order(monkeypatch):
    timeout = timedelta(minutes=2)
    state = rpg._DefaultProcessGroupState(
        backend="nccl",
        timeout=timeout,
        store="base-store",
        rank=1,
        world_size=4,
    )
    monkeypatch.setattr(rpg, "default_process_group_states", {rpg.os.getpid(): state})
    events = []

    monkeypatch.setattr(
        rpg.dist,
        "barrier",
        lambda group=None: events.append(("barrier", "WORLD" if group is None else group)),
    )
    monkeypatch.setattr(rpg.dist, "destroy_process_group", lambda: events.append(("destroy_world",)))
    monkeypatch.setattr(rpg.dist, "init_process_group", lambda **kwargs: events.append(("init", kwargs)))
    monkeypatch.setattr(rpg, "PrefixStore", lambda prefix, store: (prefix, store))
    monkeypatch.setattr(rpg, "get_gloo_group", lambda: "canonical-gloo")
    monkeypatch.setattr(rpg, "set_gloo_group", lambda group: events.append(("set_gloo", group)))
    monkeypatch.setattr(rpg, "_get_default_group", lambda: "cpu-world")
    monkeypatch.setattr(rpg, "init_gloo_group", lambda: events.append(("init_canonical_gloo",)))
    monkeypatch.setattr(
        rpg.ReloadableProcessGroup,
        "invalidate_process_groups",
        staticmethod(lambda: events.append(("invalidate_subgroups",))),
    )
    monkeypatch.setattr(
        rpg.ReloadableProcessGroup,
        "reload_process_groups",
        staticmethod(lambda: events.append(("reload_subgroups",))),
    )

    rpg.destroy_process_groups()
    assert state.nccl_world_destroyed
    assert state.generation == 1
    assert events == [
        ("barrier", "canonical-gloo"),
        ("destroy_world",),
        ("invalidate_subgroups",),
        ("set_gloo", None),
        (
            "init",
            {
                "backend": "gloo",
                "store": ("slime-reloadable-world-1-gloo", "base-store"),
                "rank": 1,
                "world_size": 4,
                "timeout": timeout,
            },
        ),
        ("set_gloo", "cpu-world"),
    ]

    events.clear()
    rpg.destroy_process_groups()
    assert events == []
    assert state.generation == 1

    rpg.reload_process_groups()
    assert not state.nccl_world_destroyed
    assert state.generation == 2
    assert events == [
        ("barrier", "WORLD"),
        ("destroy_world",),
        ("set_gloo", None),
        (
            "init",
            {
                "backend": "nccl",
                "store": ("slime-reloadable-world-2-nccl", "base-store"),
                "rank": 1,
                "world_size": 4,
                "timeout": timeout,
            },
        ),
        ("init_canonical_gloo",),
        ("reload_subgroups",),
    ]

    events.clear()
    rpg.reload_process_groups()
    assert events == [("reload_subgroups",)]
    assert state.generation == 2


@pytest.mark.unit
def test_subgroup_replay_preserves_creation_order_and_arguments(monkeypatch):
    first = SimpleNamespace(
        group=None,
        group_info={
            "args": ([0, 1], timedelta(seconds=4), "gloo"),
            "kwargs": {"group_desc": "first", "use_local_synchronization": False},
            "backend": "gloo",
        },
    )
    second = SimpleNamespace(
        group=None,
        group_info={
            "args": (),
            "kwargs": {"ranks": [1], "backend": "nccl", "group_desc": "second"},
            "backend": "nccl",
        },
    )
    calls = []

    def old_new_group(*args, **kwargs):
        calls.append((args, kwargs))
        return f"group-{len(calls)}"

    monkeypatch.setattr(rpg.ReloadableProcessGroup, "GROUPS", {rpg.os.getpid(): [first, second]})
    monkeypatch.setattr(rpg, "old_new_group_dict", {rpg.os.getpid(): old_new_group})

    rpg.ReloadableProcessGroup.reload_process_groups()

    assert calls == [
        (
            ([0, 1], timedelta(seconds=4), "gloo"),
            {"group_desc": "first", "use_local_synchronization": False},
        ),
        ((), {"ranks": [1], "backend": "nccl", "group_desc": "second"}),
    ]
    assert first.group == "group-1"
    assert second.group == "group-2"


@pytest.mark.unit
def test_invalidating_wrappers_drops_every_stale_group_handle(monkeypatch):
    groups = [SimpleNamespace(group=object()), SimpleNamespace(group=object())]
    monkeypatch.setattr(rpg.ReloadableProcessGroup, "GROUPS", {rpg.os.getpid(): groups})

    rpg.ReloadableProcessGroup.invalidate_process_groups()

    assert all(group.group is None for group in groups)


@pytest.mark.unit
def test_transition_failure_is_reported_and_cannot_be_retried(monkeypatch, caplog):
    state = rpg._DefaultProcessGroupState(
        backend="nccl",
        timeout=timedelta(minutes=1),
        store="store",
        rank=2,
        world_size=4,
    )
    calls = []
    monkeypatch.setattr(rpg, "default_process_group_states", {rpg.os.getpid(): state})
    monkeypatch.setattr(rpg, "_read_process_resources", lambda: {"fd_count": 17, "system_file_nr": [1, 0, 10]})

    def failing_barrier(group=None):
        calls.append(group)
        raise OSError("synthetic barrier failure")

    monkeypatch.setattr(rpg.dist, "barrier", failing_barrier)
    monkeypatch.setattr(rpg, "get_gloo_group", lambda: "canonical-gloo")

    with caplog.at_level(logging.ERROR, logger=rpg.__name__):
        with pytest.raises(OSError, match="synthetic barrier failure"):
            rpg.destroy_process_groups()
        with pytest.raises(RuntimeError, match="all ranks must terminate"):
            rpg.destroy_process_groups()

    assert calls == ["canonical-gloo"]
    assert state.failure_stage == "barrier_canonical_gloo"
    records = [record.message for record in caplog.records if record.message.startswith("[pg-lifecycle]")]
    first_payload = json.loads(records[0].split(" ", 1)[1])
    assert first_payload["status"] == "failed"
    assert first_payload["failure_stage"] == "barrier_canonical_gloo"
    assert first_payload["rank"] == 2
    assert first_payload["fd_delta"] == 0


@pytest.mark.unit
def test_telemetry_failure_never_changes_lifecycle_control_flow(monkeypatch):
    monkeypatch.setattr(rpg, "default_process_group_states", {})
    monkeypatch.setattr(rpg.ReloadableProcessGroup, "GROUPS", {})
    monkeypatch.setattr(rpg.ReloadableProcessGroup, "destroy_process_groups", staticmethod(lambda: None))
    monkeypatch.setattr(rpg.logger, "info", lambda *_args, **_kwargs: (_ for _ in ()).throw(OSError("log failed")))

    rpg.destroy_process_groups()


@pytest.mark.unit
def test_unregistered_world_preserves_subgroup_only_behavior(monkeypatch):
    events = []
    monkeypatch.setattr(rpg, "default_process_group_states", {})
    monkeypatch.setattr(
        rpg.ReloadableProcessGroup,
        "destroy_process_groups",
        staticmethod(lambda: events.append("destroy_subgroups")),
    )
    monkeypatch.setattr(
        rpg.ReloadableProcessGroup,
        "reload_process_groups",
        staticmethod(lambda: events.append("reload_subgroups")),
    )
    monkeypatch.setattr(
        rpg.dist,
        "destroy_process_group",
        lambda: pytest.fail("unregistered WORLD must not be destroyed"),
    )

    rpg.destroy_process_groups()
    rpg.reload_process_groups()

    assert events == ["destroy_subgroups", "reload_subgroups"]


@pytest.mark.unit
def test_canonical_gloo_group_bypasses_reload_registry(monkeypatch):
    calls = []
    monkeypatch.setattr(distributed_utils, "GLOO_GROUP", None)
    monkeypatch.setattr(distributed_utils.dist, "old_new_group", lambda **kwargs: calls.append(kwargs) or "raw-gloo", raising=False)
    monkeypatch.setattr(
        distributed_utils.dist,
        "new_group",
        lambda **_kwargs: pytest.fail("canonical Gloo must use the raw group constructor"),
    )

    assert distributed_utils.init_gloo_group() == "raw-gloo"
    assert calls == [{"backend": "gloo"}]
    distributed_utils.set_gloo_group(None)
    with pytest.raises(RuntimeError, match="has not been initialized"):
        distributed_utils.get_gloo_group()


@pytest.mark.unit
def test_pp_topology_survives_ten_world_and_subgroup_lifecycles(tmp_path):
    world_size = 4
    mp.spawn(
        _run_pp_group_reload_worker,
        args=(world_size, str(tmp_path / "pp-rendezvous")),
        nprocs=world_size,
        join=True,
    )


@pytest.mark.unit
def test_reloadable_gloo_group_supports_all_object_collectives(tmp_path):
    world_size = 2
    mp.spawn(
        _run_object_collective_worker,
        args=(world_size, str(tmp_path / "object-rendezvous")),
        nprocs=world_size,
        join=True,
    )


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__]))
