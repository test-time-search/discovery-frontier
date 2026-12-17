"""Execute real packing/actor/forward functions with CPU transport and model stubs.

No Megatron kernels or GPU memory behavior are simulated or claimed here.
"""

import ast
from contextlib import nullcontext
from functools import partial
import logging
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from slime.utils.seqlen_balancing import get_seqlen_balanced_partitions
from slime.utils import training_replay_metrics

ROOT = Path(__file__).resolve().parents[1]


def load_nodes(path, names, namespace, *, owner=None):
    tree = ast.parse((ROOT / path).read_text())
    nodes = tree.body
    if owner:
        nodes = next(n for n in nodes if isinstance(n, ast.ClassDef) and n.name == owner).body
    selected = [n for n in nodes if isinstance(n, (ast.FunctionDef, ast.ClassDef)) and n.name in names]
    assert len(selected) == len(names)
    future = ast.ImportFrom(module="__future__", names=[ast.alias(name="annotations")], level=0)
    module = ast.fix_missing_locations(ast.Module(body=[future, *selected], type_ignores=[]))
    exec(compile(module, str(ROOT / path), "exec"), namespace)


@pytest.fixture
def runtime(monkeypatch):
    reductions = []
    mpu = SimpleNamespace(
        get_data_parallel_world_size=lambda **kw: 1,
        get_data_parallel_group=lambda: "dp",
        get_virtual_pipeline_model_parallel_world_size=lambda: None,
        get_context_parallel_world_size=lambda: 1,
        is_pipeline_last_stage=lambda: True,
    )
    # Only collective/device boundaries are replaced; real torch, length
    # packing, balanced partitioning, and iterator logic run on CPU.
    monkeypatch.setattr(torch.cuda, "current_device", lambda: "cpu")
    namespace = {
        "torch": torch, "mpu": mpu,
        "dist": SimpleNamespace(ReduceOp=SimpleNamespace(MAX="max"),
            all_reduce=lambda tensor, **kw: reductions.append((tensor.tolist(), kw))),
        "get_seqlen_balanced_partitions": get_seqlen_balanced_partitions,
        "logger": logging.getLogger(__name__), "partial": partial,
    }
    load_nodes("slime/utils/data.py", {"get_minimum_num_micro_batch_size"}, namespace)
    load_nodes("slime/backends/megatron_utils/data.py",
        {"DataIterator", "get_data_iterator", "get_log_prob_data_iterator"}, namespace)
    return SimpleNamespace(ns=namespace, reductions=reductions, mpu=mpu)


def args(**changes):
    return SimpleNamespace(**{
        "use_dynamic_batch_size": True, "max_tokens_per_gpu": 2048,
        "log_probs_max_tokens_per_gpu": 8192, "global_batch_size": 8,
        "micro_batch_size": 1, "use_routing_replay": False, "use_rollout_routing_replay": False,
        **changes,
    })


def rollout():
    # Two optimizer steps, deliberately unsorted lengths.
    lengths = [600, 900, 1000, 800, 650, 700, 550, 750] * 2
    return {"total_lengths": lengths, "sample_ids": list(range(len(lengths)))}


def schedules(runtime, arguments, data):
    training = runtime.ns["get_data_iterator"](arguments, [], data)
    forward = runtime.ns["get_log_prob_data_iterator"](arguments, [], data, *training)
    return training, forward


def test_independent_forward_budget_changes_schedule_but_not_steps_or_samples(runtime):
    arguments, data = args(), rollout()
    (train, train_counts), (forward, forward_counts) = schedules(runtime, arguments, data)
    assert train_counts == [4, 4]
    assert forward_counts == [1, 1]
    assert train[0].rollout_data is forward[0].rollout_data is data
    assert arguments.max_tokens_per_gpu == 2048
    for iterator in (train[0], forward[0]):
        assert sorted(sum(iterator.micro_batch_indices, [])) == list(range(16))
    assert len(runtime.reductions) == 2


@pytest.mark.parametrize("budget,dynamic", [(None, True), (2048, True), (8192, False)])
def test_default_equal_or_static_batching_reuses_training_iterator(runtime, budget, dynamic):
    training, forward = schedules(runtime, args(log_probs_max_tokens_per_gpu=budget, use_dynamic_batch_size=dynamic), rollout())
    assert training[0] is forward[0]
    assert training[1] is forward[1]
    assert len(runtime.reductions) == int(dynamic)


def test_forward_budget_can_be_smaller_than_training(runtime):
    (_, training), (_, forward) = schedules(runtime, args(max_tokens_per_gpu=8192, log_probs_max_tokens_per_gpu=2048), rollout())
    assert training == [1, 1] and forward == [4, 4]


def test_single_long_samples_are_neither_truncated_nor_split(runtime):
    data = {"total_lengths": [30000] * 8, "sample_ids": list(range(8))}
    (train, counts), (forward, forward_counts) = schedules(runtime, args(), data)
    assert counts == forward_counts == [8]
    assert train[0].micro_batch_indices == forward[0].micro_batch_indices
    assert data["total_lengths"] == [30000] * 8


def test_forward_schedule_keeps_dynamic_batch_boundary_and_dp_max(runtime):
    data = rollout()
    data["dynamic_global_batch_size"] = 4
    def reduce(tensor, **kw):
        assert kw == {"op": "max", "group": "dp"}
        tensor.clamp_(min=2)  # Another DP rank needs at least 2 forwards.
    runtime.ns["dist"].all_reduce = reduce
    (_, train_counts), (forward, forward_counts) = schedules(runtime, args(), data)
    assert len(train_counts) == 4 and forward_counts == [2] * 4
    for step in range(4):
        assert sorted(sum(forward[0].micro_batch_indices[step * 2:step * 2 + 2], [])) == list(range(step * 4, step * 4 + 4))


@pytest.mark.parametrize("mode", ["use_routing_replay", "use_rollout_routing_replay"])
def test_moe_microbatch_replay_cannot_silently_consume_different_packing(runtime, mode):
    with pytest.raises(ValueError, match="MoE routing replay requires equal"):
        schedules(runtime, args(**{mode: True}), rollout())
    training, forward = schedules(runtime, args(log_probs_max_tokens_per_gpu=2048, **{mode: True}), rollout())
    assert training[0] is forward[0]


def load_forward(runtime):
    config = SimpleNamespace(timers="unused")
    def pipeline(**kw):
        # Return per-sample IDs as surrogate log-probs in execution order.
        # forward_only itself must undo packing to restore original order.
        iterator = kw["data_iterator"][0]
        return [{"log_probs": iterator.get_next(["sample_ids"])["sample_ids"]}
                for _ in range(kw["num_microbatches"])]
    runtime.ns.update(get_model_config=lambda model: config, get_forward_backward_func=lambda: pipeline)
    load_nodes("slime/backends/megatron_utils/model.py", {"forward_only"}, runtime.ns)
    return runtime.ns["forward_only"]


@pytest.mark.parametrize("prefix", ["", "ref_", "teacher_"])
def test_forward_only_restores_order_and_training_reads_updated_log_probs(runtime, prefix):
    arguments = args(seq_length=32768, custom_megatron_before_log_prob_hook_path=None,
        max_tokens_per_gpu=1500, log_probs_max_tokens_per_gpu=3000)
    data = rollout()
    (train, train_counts), (forward, forward_counts) = schedules(runtime, arguments, data)
    execution_order = sum(forward[0].micro_batch_indices, [])
    assert execution_order != data["sample_ids"]
    model = [SimpleNamespace(eval=lambda: None, train=lambda: None)]
    forward_only = load_forward(runtime)
    for _ in range(2):  # ref/actor reuse must reset exhausted iterators.
        result = forward_only(None, arguments, model, forward, forward_counts, prefix)
        assert result[prefix + "log_probs"] == data["sample_ids"]
    data.update(result)
    for _ in range(sum(train_counts)):
        batch = train[0].get_next(["sample_ids", prefix + "log_probs"])
        assert batch["sample_ids"] == batch[prefix + "log_probs"]


@pytest.mark.parametrize("skip_log_probs", [False, True])
def test_real_actor_uses_forward_schedule_for_all_models_but_original_for_training(runtime, skip_log_probs):
    arguments = args(compute_advantages_and_returns=True, keep_old_actor=False,
        use_rollout_logprobs=skip_log_probs, get_mismatch_metrics=False,
        use_critic=False, ref_update_interval=None,
        seq_length=32768, custom_megatron_before_log_prob_hook_path=None)
    data, events = rollout(), []
    model = [SimpleNamespace(eval=lambda: None, train=lambda: None)]
    forward_only = load_forward(runtime)
    def train(rollout_id, model, optimizer, scheduler, iterator, counts):
        assert counts == [4, 4]
        for _ in range(sum(counts)):
            keys = ["sample_ids"] if skip_log_probs else ["sample_ids", "log_probs", "ref_log_probs", "teacher_log_probs"]
            batch = iterator[0].get_next(keys)
            assert all(batch[key] == batch["sample_ids"] for key in keys)
        events.append("train")
    def compute(iterator, counts, store_prefix):
        assert counts == [1, 1]
        events.append(store_prefix)
        return forward_only(None, arguments, model, iterator, counts, store_prefix)
    runtime.ns.update(
        train=train, timer=lambda *a, **kw: nullcontext(), inverse_timer=lambda *a: nullcontext(),
        compute_advantages_and_returns=lambda *a: None, log_rollout_data=lambda *a: None,
        log_perf_data=lambda *a: None, train_dump_utils=SimpleNamespace(save_debug_train_data=lambda *a, **kw: None),
        training_replay_metrics=training_replay_metrics,
    )
    actor_tree = ast.parse((ROOT / "slime/backends/megatron_utils/actor.py").read_text())
    owner = next(n.name for n in actor_tree.body if isinstance(n, ast.ClassDef)
        and any(isinstance(m, ast.FunctionDef) and m.name == "train_actor" for m in n.body))
    load_nodes("slime/backends/megatron_utils/actor.py", {"train_actor"}, runtime.ns, owner=owner)
    actor = SimpleNamespace(args=arguments, model=model, compute_log_prob=compute,
        weights_backuper=SimpleNamespace(backup_tags=[] if skip_log_probs else ["ref", "teacher", "actor"], backup=lambda *a: None),
        _switch_model=lambda *a: None, _active_model_tag="actor", rollout_data_postprocess=None,
        optimizer=None, opt_param_scheduler=None, prof=SimpleNamespace(step=lambda **kw: None))
    runtime.ns["train_actor"](actor, 0, data)
    assert events == (["train"] if skip_log_probs else ["ref_", "teacher_", "", "train"])
    assert len(runtime.reductions) == (1 if skip_log_probs else 2)
