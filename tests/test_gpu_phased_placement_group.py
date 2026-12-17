from __future__ import annotations

import importlib
import sys
from types import ModuleType, SimpleNamespace

import pytest


def _import_placement_group_with_fake_ray(monkeypatch):
    captured = {}

    def record_offload():
        captured["offload_calls"] = captured.get("offload_calls", 0) + 1

    def record_check_weights(*, action):
        captured.setdefault("check_weight_actions", []).append(action)
        return action

    class NodeAffinitySchedulingStrategy:
        def __init__(self, *, node_id, soft):
            self.node_id = node_id
            self.soft = soft

    class PlacementGroupSchedulingStrategy:
        def __init__(self, **kwargs):
            self.kwargs = kwargs

    class FakeRolloutManager:
        @classmethod
        def options(cls, **options):
            captured["rollout_options"] = options
            handle = SimpleNamespace(
                offload=SimpleNamespace(
                    remote=record_offload
                ),
                check_weights=SimpleNamespace(remote=record_check_weights),
            )
            return SimpleNamespace(remote=lambda args, pg: handle)

    ray_module = ModuleType("ray")
    ray_module.remote = lambda **_resources: (lambda value: value)
    ray_module.get = lambda value: value
    ray_module.wait = lambda refs, timeout=None: (refs, [])
    ray_module.available_resources = lambda: {}
    ray_module.cluster_resources = lambda: {}
    ray_module.kill = lambda _actor: None
    ray_module.util = SimpleNamespace(
        get_node_ip_address=lambda: "10.0.0.1",
    )

    ray_util = ModuleType("ray.util")
    ray_pg = ModuleType("ray.util.placement_group")
    ray_pg.placement_group = lambda bundles, strategy: (bundles, strategy)
    ray_scheduling = ModuleType("ray.util.scheduling_strategies")
    ray_scheduling.NodeAffinitySchedulingStrategy = NodeAffinitySchedulingStrategy
    ray_scheduling.PlacementGroupSchedulingStrategy = PlacementGroupSchedulingStrategy

    actor_group = ModuleType("slime.ray.actor_group")
    actor_group.RayTrainGroup = object
    rollout = ModuleType("slime.ray.rollout")
    rollout.RolloutManager = FakeRolloutManager

    monkeypatch.setitem(sys.modules, "ray", ray_module)
    monkeypatch.setitem(sys.modules, "ray.util", ray_util)
    monkeypatch.setitem(sys.modules, "ray.util.placement_group", ray_pg)
    monkeypatch.setitem(sys.modules, "ray.util.scheduling_strategies", ray_scheduling)
    monkeypatch.setitem(sys.modules, "slime.ray.actor_group", actor_group)
    monkeypatch.setitem(sys.modules, "slime.ray.rollout", rollout)
    monkeypatch.delitem(sys.modules, "slime.ray.placement_group", raising=False)
    module = importlib.import_module("slime.ray.placement_group")
    return module, captured


def test_phased_bundle_resources_are_isolated_from_existing_pack_path(monkeypatch):
    module, _captured = _import_placement_group_with_fake_ray(monkeypatch)
    monkeypatch.setenv("SLIME_PG_CPU_PER_BUNDLE", "0.75")

    ordinary_bundles, ordinary_strategy = module._placement_group_bundle_spec(
        2,
        phased_gpu_verifier=False,
    )
    phased_bundles, phased_strategy = module._placement_group_bundle_spec(
        8,
        phased_gpu_verifier=True,
    )

    assert ordinary_strategy == "PACK"
    assert ordinary_bundles == [{"GPU": 1, "CPU": 0.75}] * 2
    assert phased_strategy == "STRICT_PACK"
    assert phased_bundles == [{"GPU": 1, "CPU": 3.0}] * 8


def test_rollout_manager_gets_hard_node_affinity_only_in_phased_mode(monkeypatch):
    module, captured = _import_placement_group_with_fake_ray(monkeypatch)
    monkeypatch.setenv("TT_GPU_PHASED_APP_PORT_MIN", "21010")
    monkeypatch.setenv("TT_GPU_PHASED_APP_PORT_MAX", "21254")
    args = SimpleNamespace(
        tt_gpu_phased_verifier=True,
        num_rollout=1,
        check_weight_update_equal=False,
        offload_rollout=False,
    )

    module.create_rollout_manager(args, ("pg", [], []), node_id="node-abc")

    strategy = captured["rollout_options"]["scheduling_strategy"]
    assert strategy.node_id == "node-abc"
    assert strategy.soft is False
    assert captured["rollout_options"]["runtime_env"] == {
        "env_vars": {
            "TT_GPU_PHASED_APP_PORT_MIN": "21010",
            "TT_GPU_PHASED_APP_PORT_MAX": "21254",
        }
    }

    args.tt_gpu_phased_verifier = False
    module.create_rollout_manager(args, ("pg", [], []), node_id=None)
    assert "scheduling_strategy" not in captured["rollout_options"]


def test_qwen38_rollout_manager_preserves_full_gpu_visibility(monkeypatch):
    module, captured = _import_placement_group_with_fake_ray(monkeypatch)
    monkeypatch.setenv("TT_GPU_PHASED_APP_PORT_MIN", "21010")
    monkeypatch.setenv("TT_GPU_PHASED_APP_PORT_MAX", "21254")
    args = SimpleNamespace(
        custom_model_provider_path=module.QWEN38_27B_PROVIDER_PATH,
        tt_gpu_phased_verifier=True,
        num_rollout=1,
        check_weight_update_equal=False,
        offload_rollout=False,
    )

    module.create_rollout_manager(args, ("pg", [], []), node_id="node-abc")

    assert captured["rollout_options"]["runtime_env"] == {
        "env_vars": {
            "RAY_EXPERIMENTAL_NOSET_CUDA_VISIBLE_DEVICES": "1",
            "TT_GPU_PHASED_APP_PORT_MIN": "21010",
            "TT_GPU_PHASED_APP_PORT_MAX": "21254",
        }
    }


def test_initial_offload_follows_rollout_settings_and_explicit_skip(monkeypatch):
    module, captured = _import_placement_group_with_fake_ray(monkeypatch)
    monkeypatch.setenv("TT_GPU_PHASED_APP_PORT_MIN", "21010")
    monkeypatch.setenv("TT_GPU_PHASED_APP_PORT_MAX", "21254")
    args = SimpleNamespace(
        tt_gpu_phased_verifier=True,
        num_rollout=1,
        check_weight_update_equal=False,
        offload_rollout=True,
    )

    module.create_rollout_manager(args, ("pg", [], []), node_id="node-abc")
    assert captured.get("offload_calls", 0) == 0

    args.tt_gpu_phased_verifier = False
    module.create_rollout_manager(args, ("pg", [], []), skip_initial_offload=True)
    assert captured.get("offload_calls", 0) == 0

    module.create_rollout_manager(args, ("pg", [], []))
    assert captured["offload_calls"] == 1

    args.offload_rollout = False
    module.create_rollout_manager(args, ("pg", [], []))
    assert captured["offload_calls"] == 1


def test_qwen38_uuid_bundles_follow_cuda_visible_device_order(monkeypatch):
    module, _captured = _import_placement_group_with_fake_ray(monkeypatch)
    visible = [f"GPU-{letter}" for letter in "abcdefgh"]
    bundle_infos = [
        (bundle, "node-a", visible[ordinal])
        for bundle, ordinal in enumerate((5, 2, 7, 0, 4, 1, 6, 3))
    ]

    ordered = module._order_qwen38_bundle_infos(bundle_infos, visible)

    assert [module._qwen38_local_gpu_ordinal(row[2], visible) for row in ordered] == list(range(8))
    assert [row[0] for row in ordered] == [3, 5, 1, 7, 4, 0, 6, 2]


def test_qwen38_numeric_ray_ids_map_over_uuid_visibility(monkeypatch):
    module, _captured = _import_placement_group_with_fake_ray(monkeypatch)
    visible = [f"GPU-{index}" for index in range(8)]
    bundle_infos = [
        (bundle, "node-a", ordinal)
        for bundle, ordinal in enumerate((7, 3, 1, 6, 0, 5, 2, 4))
    ]

    ordered = module._order_qwen38_bundle_infos(bundle_infos, visible)

    assert [row[2] for row in ordered] == list(range(8))


@pytest.mark.parametrize(
    ("bundle_infos", "visible", "message"),
    (
        (
            [(index, "node-a", index) for index in range(7)],
            [str(index) for index in range(8)],
            "8 bundles to match visible GPUs",
        ),
        (
            [(index, "node-a" if index < 7 else "node-b", index) for index in range(8)],
            [str(index) for index in range(8)],
            "exactly one node",
        ),
        (
            [(index, "node-a", index if index < 7 else "GPU-seven") for index in range(8)],
            [str(index) for index in range(8)],
            "cannot mix",
        ),
        (
            [(index, "node-a", index if index < 7 else 6) for index in range(8)],
            [str(index) for index in range(8)],
            "ordinals 0..7",
        ),
        ([], [], "nonempty, unique"),
        ([(0, "node-a", 0), (1, "node-a", 0)], ["0", "0"], "nonempty, unique"),
        (
            [(i, "node-a", i if i < 3 else 2) for i in range(4)],
            [str(i) for i in range(4)],
            "ordinals 0..3",
        ),
    ),
)
def test_qwen38_bundle_order_rejects_ambiguous_layouts(
    monkeypatch,
    bundle_infos,
    visible,
    message,
):
    module, _captured = _import_placement_group_with_fake_ray(monkeypatch)

    with pytest.raises(RuntimeError, match=message):
        module._order_qwen38_bundle_infos(bundle_infos, visible)


@pytest.mark.parametrize("num_gpus", [2, 4, 8])
@pytest.mark.parametrize("gpu_ids", ["uuid", "physical", "local"])
def test_qwen38_runtime_placement_uses_allocated_gpu_count(monkeypatch, num_gpus, gpu_ids):
    module, _ = _import_placement_group_with_fake_ray(monkeypatch)
    visible = ([str(2 * i + 1) for i in range(num_gpus)] if gpu_ids == "physical"
               else [f"GPU-{i}" for i in range(num_gpus)])
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", ",".join(visible))
    order = list(reversed(range(num_gpus)))
    pg = SimpleNamespace(ready=lambda: "ready")
    requested = []

    def create_pg(bundles, strategy):
        requested.append((bundles, strategy))
        return pg

    class Info:
        @staticmethod
        def options(**options):
            index = options["scheduling_strategy"].kwargs["placement_group_bundle_index"]
            ordinal = order[index]
            gpu = ordinal if gpu_ids == "local" else visible[ordinal]
            actor = SimpleNamespace(get_ip_and_gpu_id=SimpleNamespace(
                remote=lambda: ("10.0.0.1", gpu, "node-a")))
            return SimpleNamespace(remote=lambda: actor)

    monkeypatch.setattr(module, "placement_group", create_pg)
    monkeypatch.setattr(module, "InfoActor", Info)
    args = SimpleNamespace(
        debug_train_only=False, debug_rollout_only=False, colocate=True, use_critic=False,
        actor_num_nodes=1, actor_num_gpus_per_node=num_gpus,
        tt_gpu_phased_verifier=False, custom_model_provider_path=module.QWEN38_27B_PROVIDER_PATH,
    )
    result = module.create_placement_groups(args)
    assert len(requested[0][0]) == num_gpus
    assert requested[0][1] == "PACK"
    assert result["actor"] == result["rollout"]
    assert result["actor"][0] is pg
    assert result["actor"][1] == order
    assert result["actor"][2] == (list(range(num_gpus)) if gpu_ids == "local" else visible)
    assert result["node_id"] == "node-a"
