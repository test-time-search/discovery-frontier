"""Proof validation uses real CPU gradients/updates and malformed RPC fixtures."""

import ast
import copy
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from slime.utils.training_acceptance import (parameter_fingerprints, optimizer_update_proof,
                                            receiver_checksum_proof, replay_numerical_snapshot)


def _args(tmp_path):
    return SimpleNamespace(save=str(tmp_path), actor_num_gpus_per_node=8, rollout_num_gpus_per_engine=2)


@pytest.mark.parametrize('replay,dump', [(False, False), (True, False), (False, True)])
def test_numerical_vectors_require_explicit_replay_and_native_dump(replay, dump):
    # The disabled path cannot import Megatron or touch the model.
    args = SimpleNamespace(load_debug_rollout_data='/batch.pt' if replay else None,
                           save_debug_train_data='/dump.pt' if dump else None)
    assert replay_numerical_snapshot(args, None, gradients=True) is None


def test_numerical_vectors_copy_megatron_main_grad_instead_of_stale_grad(monkeypatch):
    mpu = SimpleNamespace(get_data_parallel_rank=lambda **kw: 0,
                          get_tensor_model_parallel_rank=lambda: 0,
                          get_tensor_model_parallel_world_size=lambda: 1)
    monkeypatch.setitem(sys.modules, 'megatron.core', SimpleNamespace(parallel_state=mpu))
    model = torch.nn.Linear(2, 1, bias=False)
    model.weight.main_grad = torch.full_like(model.weight, 3.)
    model.weight.grad = torch.ones_like(model.weight)
    result = replay_numerical_snapshot(SimpleNamespace(load_debug_rollout_data='/batch.pt',
                                       save_debug_train_data='/native.pt'), [model], gradients=True)
    model.weight.main_grad.zero_()
    assert torch.equal(result['gradients']['0:weight'], torch.full_like(model.weight, 3.))


@pytest.mark.parametrize('dp_rank', [0, 1])
def test_numerical_vectors_are_cpu_copies_not_optimizer_mutations(tmp_path, monkeypatch, dp_rank):
    mpu = SimpleNamespace(get_data_parallel_rank=lambda **kw: dp_rank,
                          get_tensor_model_parallel_rank=lambda: 0,
                          get_tensor_model_parallel_world_size=lambda: 1)
    monkeypatch.setitem(sys.modules, 'megatron.core', SimpleNamespace(parallel_state=mpu))
    monkeypatch.setattr(torch.distributed, 'get_rank', lambda: 0)
    args = _args(tmp_path)
    args.load_debug_rollout_data = '/batch.pt'
    args.save_debug_train_data = '/native-dump.pt'
    model = torch.nn.Linear(2, 1, bias=False)
    model.weight.tensor_model_parallel = True
    model.weight.partition_dim = 0
    model.weight.partition_stride = 1
    optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
    model(torch.ones(1, 2)).sum().backward()
    initial = model.weight.detach().clone()
    original_grad = model.weight.grad.detach().clone()
    original_rng = torch.get_rng_state().clone()
    vectors = replay_numerical_snapshot(args, [model], gradients=True)
    assert torch.equal(model.weight, initial) and torch.equal(model.weight.grad, original_grad)
    assert torch.equal(original_rng, torch.get_rng_state())
    if dp_rank != 0:
        assert vectors is None
        return
    before = parameter_fingerprints([model])
    optimizer.step()
    record = optimizer_update_proof(args, [model], before, rollout_id=0, step_id=0,
                                    grad_norm=2 ** .5, successful=True, elapsed=0,
                                    numerical_before=vectors)
    saved = torch.load(record['numerical_evidence']['path'], weights_only=True)
    assert torch.equal(saved['before']['parameters']['0:weight'], initial)
    assert torch.equal(saved['before']['gradients']['0:weight'], original_grad)
    assert saved['schema'] == 'replay_optimizer_vectors_v2'
    assert saved['before']['gradient_scope'] == 'model_gradients'
    assert torch.equal(saved['after']['parameters']['0:weight'], model.weight)
    assert saved['after']['gradients'] == {}
    assert saved['before']['layout']['0:weight'] == {
        'tensor_model_parallel': True, 'partition_dim': 0, 'partition_stride': 1}
    with pytest.raises(FileExistsError):
        optimizer_update_proof(args, [model], before, rollout_id=0, step_id=0,
                               grad_norm=2 ** .5, successful=True, elapsed=0,
                               numerical_before=vectors)


@pytest.mark.parametrize("update,finite,passes", [(True, True, True), (False, True, False), (True, False, False)])
def test_real_cpu_optimizer_changes_parameters_and_finite_gradients(tmp_path, monkeypatch, update, finite, passes):
    monkeypatch.setattr(torch.distributed, "get_rank", lambda: 0)
    model = torch.nn.Linear(2, 1, bias=False)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
    model(torch.ones(1, 2)).sum().backward()
    before = parameter_fingerprints([model])
    if update:
        optimizer.step()
    kwargs = dict(rollout_id=0, step_id=0, grad_norm=1.0 if finite else float("nan"), successful=True, elapsed=0.0)
    if passes:
        result = optimizer_update_proof(_args(tmp_path), [model], before, **kwargs)
        assert result["status"] == "pass" and result["changed_parameters"] == ["0:weight"]
    else:
        with pytest.raises(RuntimeError, match="acceptance failed"):
            optimizer_update_proof(_args(tmp_path), [model], before, **kwargs)
    saved = json.loads((tmp_path / "diagnostics/training_acceptance/optimizer.rank0.jsonl").read_text())
    assert saved["status"] == ("pass" if passes else "fail")


def test_distributed_optimizer_snapshot_does_not_mislabel_reduce_scatter_view(tmp_path, monkeypatch):
    import sys
    from slime.utils.training_acceptance import replay_numerical_snapshot
    mpu = SimpleNamespace(
        get_data_parallel_rank=lambda **kw: 0,
        get_tensor_model_parallel_rank=lambda: 0,
        get_tensor_model_parallel_world_size=lambda: 1)
    monkeypatch.setitem(sys.modules, 'megatron.core', SimpleNamespace(parallel_state=mpu))
    args = _args(tmp_path)
    args.load_debug_rollout_data = '/batch.pt'
    args.save_debug_train_data = '/native-dump.pt'
    args.use_distributed_optimizer = True
    model = torch.nn.Linear(2, 1, bias=False)
    model.weight.main_grad = torch.tensor([[1.0, 99.0]])  # non-owned slice can be stale
    before = model.weight.detach().clone()
    snapshot = replay_numerical_snapshot(args, [model], gradients=True)
    assert torch.equal(snapshot['parameters']['0:weight'], before)
    assert snapshot['gradients'] == {}
    assert snapshot['gradient_scope'] == 'not_captured_dp_reduce_scatter'
    assert torch.equal(model.weight.main_grad, torch.tensor([[1.0, 99.0]]))


def _responses(value):
    return [{"success": True, "ranks": [
        {"parallelism_info": {"tp_rank": tp}, "checksums": {"model.layers.0.mlp.weight": value + str(tp)}}
        for tp in range(2)
    ]} for engine in range(4)]


def test_checksum_proof_requires_changed_weights_in_every_tp_rank_and_replica(tmp_path):
    args = _args(tmp_path)
    before = receiver_checksum_proof(args, _responses("before"), stage="initial")
    after = receiver_checksum_proof(args, _responses("after"), stage="updated", previous=before)
    assert len(after) == 4
    saved = [json.loads(line) for line in (tmp_path / "diagnostics/training_acceptance/receivers.jsonl").read_text().splitlines()]
    assert len(saved[1]["changed"]) == 8


@pytest.mark.parametrize("failure", ["noop", "missing_engine", "missing_rank", "duplicate_rank", "different_replica", "rpc_only"])
def test_interface_success_is_not_weight_sync_evidence(tmp_path, failure):
    args = _args(tmp_path)
    before = receiver_checksum_proof(args, _responses("before"), stage="initial")
    responses = _responses("before" if failure == "noop" else "after")
    if failure == "missing_engine":
        responses.pop()
    elif failure == "missing_rank":
        responses[0]["ranks"].pop()
    elif failure == "duplicate_rank":
        responses[0]["ranks"][1]["parallelism_info"]["tp_rank"] = 0
    elif failure == "different_replica":
        responses[3]["ranks"][0]["checksums"]["model.layers.0.mlp.weight"] = "stale"
    elif failure == "rpc_only":
        responses = [{"success": True} for _ in range(4)]
    with pytest.raises(RuntimeError):
        receiver_checksum_proof(args, responses, stage="updated", previous=before)


def test_driver_acceptance_stop_is_after_sync_and_readback():
    source = (Path(__file__).resolve().parents[1] / "train.py").read_text()
    # Parse the real source too: this is an ordering guard, not an end-to-end run.
    ast.parse(source)
    start = source.index('stage=f"after_rollout_{rollout_id}"')
    stop = source.index("if checkpoint_stop:", start)
    assert source.index("actor_model.update_weights()", source.index("checkpoint_stop =")) < start < stop
    assert "_record_tt_checkpoint_pause" in source[stop:stop + 180]


@pytest.mark.parametrize("acceptance,replay,expected", [
    (True, False, True), (True, True, False),
    (False, False, False), (False, True, False),
])
def test_driver_receiver_gate_does_not_disable_optimizer_acceptance(acceptance, replay, expected):
    source = (Path(__file__).resolve().parents[1] / "train.py").read_text()
    tree = ast.parse(source)
    assignment, = [node for node in ast.walk(tree) if isinstance(node, ast.Assign)
                   and any(isinstance(target, ast.Name) and target.id == "receiver_acceptance"
                           for target in node.targets)]
    gate = eval(compile(ast.Expression(assignment.value), "train.py", "eval"), {
        "args": SimpleNamespace(debug_train_only=replay),
        "training_acceptance_enabled": lambda args: acceptance,
    })
    assert gate is expected
    blocks = [node for node in ast.walk(tree) if isinstance(node, ast.If)
              and isinstance(node.test, ast.Name) and node.test.id == "receiver_acceptance"]
    assert len(blocks) == 2  # Initial sync and post-update sync both skip replay.
    for block in blocks:
        code = ast.get_source_segment(source, block)
        assert "rollout_manager.check_weights.remote" in code
        assert "receiver_checksum_proof(" in code
    # Train-only mode must still require real optimizer/parameter evidence.
    from slime.utils.training_acceptance import enabled
    assert enabled(SimpleNamespace(debug_train_only=replay,
                                   train_env_vars={"TT_TRAINING_ACCEPTANCE": "1"}))
