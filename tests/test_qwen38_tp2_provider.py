"""CPU-only resource contract checks for the production Qwen3.8 provider."""

from __future__ import annotations

import logging
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace

import pytest

from slime.utils import qwen38_artifact
from tools import qwen38_27b_bridge as bridge


def _args(**overrides):
    return SimpleNamespace(**{**bridge.EXPECTED_RUNTIME, **overrides})


@pytest.mark.parametrize("tp", [1, 2, 4, 8])
@pytest.mark.parametrize("length", [32768, 65536])
def test_runtime_accepts_supported_eight_gpu_layouts(monkeypatch, tp, length):
    monkeypatch.setenv("WORLD_SIZE", "8")
    bridge._require_runtime(_args(tensor_model_parallel_size=tp, sequence_parallel=tp != 1, seq_length=length))


@pytest.mark.parametrize(
    "overrides,match",
    [
        ({"tensor_model_parallel_size": 1}, "sequence_parallel"),
        ({"tensor_model_parallel_size": 3}, "tensor_model_parallel_size"),
        ({"tensor_model_parallel_size": 16}, "tensor_model_parallel_size"),
        ({"pipeline_model_parallel_size": 2}, "pipeline_model_parallel_size"),
        ({"context_parallel_size": 2}, "context_parallel_size"),
        ({"expert_model_parallel_size": 2}, "expert_model_parallel_size"),
        ({"expert_tensor_parallel_size": 2}, "expert_tensor_parallel_size"),
        ({"seq_length": 0}, "seq_length"),
        ({"mtp_num_layers": 1}, "mtp_num_layers"),
        ({"sequence_parallel": False}, "sequence_parallel"),
        ({"bf16": False}, "bf16"),
        ({"fp16": True}, "fp16"),
    ],
)
def test_tp2_does_not_relax_other_runtime_constraints(monkeypatch, overrides, match):
    monkeypatch.setenv("WORLD_SIZE", "8")
    args = _args(**{"tensor_model_parallel_size": 2, **overrides})
    with pytest.raises(RuntimeError, match=match):
        bridge._require_runtime(args)


@pytest.mark.parametrize("tp", [1, 2, 4])
@pytest.mark.parametrize("world_size", [4, 16])
def test_runtime_accepts_other_divisible_gpu_counts(monkeypatch, tp, world_size):
    monkeypatch.setenv("WORLD_SIZE", str(world_size))
    bridge._require_runtime(_args(tensor_model_parallel_size=tp, sequence_parallel=tp != 1))


@pytest.mark.parametrize("world", ["", "0", "-1", "bad", "6"])
def test_runtime_rejects_invalid_or_indivisible_gpu_counts(monkeypatch, world):
    monkeypatch.setenv("WORLD_SIZE", world)
    with pytest.raises(RuntimeError, match="WORLD_SIZE"):
        bridge._require_runtime(_args(tensor_model_parallel_size=4))


def test_runtime_gpu_count_must_match_requested_actor_resources(monkeypatch):
    monkeypatch.setenv("WORLD_SIZE", "4")
    with pytest.raises(RuntimeError, match="WORLD_SIZE"):
        bridge._require_runtime(_args(actor_num_nodes=1, actor_num_gpus_per_node=8))


@pytest.mark.parametrize("tp", [1, 2, 4])
def test_runtime_rejects_sequence_parallel_incompatible_with_tp(monkeypatch, tp):
    monkeypatch.setenv("WORLD_SIZE", "8")
    with pytest.raises(RuntimeError, match="sequence_parallel"):
        bridge._require_runtime(_args(tensor_model_parallel_size=tp, sequence_parallel=tp == 1))


@pytest.fixture
def mocked_provider(monkeypatch, tmp_path):
    args = _args(
        tensor_model_parallel_size=2,
        seq_length=65536,
        hf_checkpoint=str(tmp_path),
        gradient_accumulation_fusion=True,
        recompute_granularity="full",
        recompute_method="uniform",
        recompute_num_layers=1,
    )
    calls = []

    class FakeProvider:
        def finalize(self):
            calls.append(("finalize", self.tensor_model_parallel_size))

        def provide(self, **kwargs):
            calls.append(("provide", self._pg_collection, kwargs))
            return self

    target = FakeProvider()

    def from_hf_pretrained(checkpoint, **kwargs):
        calls.append(("from_hf", checkpoint, kwargs))
        return SimpleNamespace(to_megatron_provider=lambda **kw: target)

    megatron = ModuleType("megatron")
    megatron_bridge = ModuleType("megatron.bridge")
    training = ModuleType("megatron.training")
    training.get_args = lambda: args
    megatron_bridge.AutoBridge = SimpleNamespace(from_hf_pretrained=from_hf_pretrained)
    for name, module in (
        ("megatron", megatron),
        ("megatron.bridge", megatron_bridge),
        ("megatron.training", training),
    ):
        monkeypatch.setitem(sys.modules, name, module)
    monkeypatch.setattr(qwen38_artifact, "validate_shared_artifact", lambda _: {})
    monkeypatch.setattr(bridge, "_PROVIDER", None)
    monkeypatch.setattr(bridge, "_PROVIDER_KEY", None)
    monkeypatch.setenv("WORLD_SIZE", "8")
    return args, target, calls


@pytest.mark.parametrize("tp,dp", [(1, 8), (2, 4), (4, 2), (8, 1)])
def test_provider_finalizes_and_logs_actual_parallel_layout(mocked_provider, caplog, tp, dp):
    args, target, calls = mocked_provider
    args.tensor_model_parallel_size = tp
    args.sequence_parallel = tp != 1
    groups = object()
    with caplog.at_level(logging.INFO, logger=bridge.__name__):
        result = bridge.qwen38_27b_bridge_model_provider(pg_collection=groups)
    assert result is target
    assert target.tensor_model_parallel_size == tp
    assert target.sequence_parallel is (tp != 1)
    assert target.seq_length == 65536
    assert target.recompute_granularity == "full"
    assert target.recompute_num_layers == 1
    assert target.gradient_accumulation_fusion is True
    assert ("finalize", tp) in calls
    assert calls[-1] == ("provide", groups, {"pre_process": True, "post_process": True})
    assert f"tp={tp} pp=1 cp=1 dp={dp} seq=65536" in caplog.text


@pytest.mark.parametrize("granularity", [None, "selective"])
def test_provider_clears_full_recompute_defaults(mocked_provider, granularity):
    args, target, _calls = mocked_provider
    target.recompute_granularity, target.recompute_method, target.recompute_num_layers = "full", "uniform", 1
    args.recompute_granularity, args.recompute_method, args.recompute_num_layers = granularity, None, None
    bridge.qwen38_27b_bridge_model_provider(pg_collection=object())
    assert (target.recompute_granularity, target.recompute_method, target.recompute_num_layers) == (granularity, None, None)


def test_provider_rejects_bridge_finalization_changing_tp(mocked_provider):
    _args_value, target, _calls = mocked_provider
    target.finalize = lambda: setattr(target, "tensor_model_parallel_size", 4)
    with pytest.raises(RuntimeError, match="finalized provider mismatch.*tensor_model_parallel_size"):
        bridge.qwen38_27b_bridge_model_provider(pg_collection=object())
    assert bridge._PROVIDER is None


@pytest.mark.parametrize("tp", [1, 2, 4])
def test_provider_rejects_bridge_finalization_changing_sequence_parallel(mocked_provider, tp):
    args, target, _calls = mocked_provider
    args.tensor_model_parallel_size = tp
    args.sequence_parallel = tp != 1
    target.finalize = lambda: setattr(target, "sequence_parallel", tp == 1)
    with pytest.raises(RuntimeError, match="finalized provider mismatch.*sequence_parallel"):
        bridge.qwen38_27b_bridge_model_provider(pg_collection=object())
    assert bridge._PROVIDER is None


@pytest.mark.parametrize(
    "field,value",
    [
        ("tensor_model_parallel_size", 4),
        ("seq_length", 32768),
        ("hf_checkpoint", "/another-checkpoint"),
        ("gradient_accumulation_fusion", False),
        ("recompute_num_layers", 2),
    ],
)
def test_cached_provider_rejects_changed_configuration(mocked_provider, field, value):
    args, _target, calls = mocked_provider
    bridge.qwen38_27b_bridge_model_provider(pg_collection=object())
    setattr(args, field, value)
    with pytest.raises(RuntimeError, match="cached provider runtime/checkpoint mismatch"):
        bridge.qwen38_27b_bridge_model_provider(pg_collection=object())
    assert sum(call[0] == "from_hf" for call in calls) == 1
    assert sum(call[0] == "provide" for call in calls) == 1


def test_provider_cache_key_distinguishes_sequence_parallel(mocked_provider):
    args, _target, _calls = mocked_provider
    checkpoint = Path(args.hf_checkpoint)
    original_key = bridge._provider_key(checkpoint, args)
    args.sequence_parallel = False
    assert bridge._provider_key(checkpoint, args) != original_key


def test_cached_provider_rejects_switch_to_tp1_layout(mocked_provider):
    args, _target, calls = mocked_provider
    bridge.qwen38_27b_bridge_model_provider(pg_collection=object())
    args.tensor_model_parallel_size = 1
    args.sequence_parallel = False
    with pytest.raises(RuntimeError, match="cached provider runtime/checkpoint mismatch"):
        bridge.qwen38_27b_bridge_model_provider(pg_collection=object())
    assert sum(call[0] == "provide" for call in calls) == 1


def test_cached_provider_reuses_matching_runtime_and_rebinds_groups(mocked_provider):
    _args_value, target, calls = mocked_provider
    bridge.qwen38_27b_bridge_model_provider(pg_collection=object())
    second_groups = object()
    assert bridge.qwen38_27b_bridge_model_provider(pg_collection=second_groups) is target
    assert target._pg_collection is second_groups
    assert sum(call[0] == "from_hf" for call in calls) == 1
    assert sum(call[0] == "provide" for call in calls) == 2


def test_cached_provider_rejects_mutated_parallel_layout(mocked_provider):
    _args_value, target, _calls = mocked_provider
    bridge.qwen38_27b_bridge_model_provider(pg_collection=object())
    target.tensor_model_parallel_size = 4
    with pytest.raises(RuntimeError, match="finalized provider mismatch.*tensor_model_parallel_size"):
        bridge.qwen38_27b_bridge_model_provider(pg_collection=object())
