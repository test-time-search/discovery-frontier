"""CPU contract checks for GDN adapters; not a CUDA/FLA performance proof."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace

import pytest
import torch
from torch import nn

from slime.utils import megatron_bridge_lora as bridge_lora
from slime.utils.qwen38_gdn_lora import (
    EXPECTED_GDN_WRAPPER_COUNTS,
    GDN_LORA_TARGET_MODULES,
    GDN_SPLIT_NAMES,
    _split_gdn_adapter_state,
    configure_gdn_lora,
)


class Adapter(nn.Module):
    def __init__(self, in_size=8, out_size=8, rank=4):
        super().__init__()
        self.linear_in = nn.Linear(in_size, rank, bias=False)
        self.linear_out = nn.Linear(rank, out_size, bias=False)

    def forward(self, value, *args, **kwargs):
        return self.linear_out(self.linear_in(value))

    def sharded_state_dict(self, prefix="", sharded_offsets=(), metadata=None):
        self.saved_options = (prefix, sharded_offsets, metadata)
        return {
            prefix + name: SimpleNamespace(data=weight, replica_id=(0, 0, 3))
            for name, weight in self.named_parameters()
        }


class Wrapper(nn.Module):
    def __init__(self, in_size=8, out_size=8):
        super().__init__()
        self.to_wrap = nn.Linear(in_size, out_size, bias=False)
        self.to_wrap.weight.requires_grad_(False)
        self.adapter = Adapter(in_size, out_size)

    def forward(self, value):
        return self.to_wrap(value) + self.adapter.linear_out(self.adapter.linear_in(value))


def model_fixture(tp=2):
    model = nn.Module()
    model.layers = nn.ModuleList()
    for layer_id in range(64):
        layer = nn.Module()
        layer.self_attention = nn.Module()
        attn = layer.self_attention
        if layer_id % 4 == 3:
            attn.linear_qkv, attn.linear_proj = Wrapper(), Wrapper()
        else:
            attn.qk_dim_local_tp = 4 // tp
            attn.v_dim_local_tp = 12 // tp
            attn.num_value_heads = 6
            attn.tp_size = tp
            attn.in_proj, attn.out_proj = Wrapper(8, 44 // tp), Wrapper(12 // tp, 8)
            attn.conv1d = nn.Conv1d(20 // tp, 20 // tp, 2)
            attn.out_norm = nn.LayerNorm(12 // tp)
            attn.A_log = nn.Parameter(torch.ones(6 // tp))
            attn.dt_bias = nn.Parameter(torch.ones(6 // tp))
            for name, param in attn.named_parameters():
                if ".adapter." not in name:
                    param.requires_grad_(False)
        layer.mlp = nn.Module()
        layer.mlp.linear_fc1, layer.mlp.linear_fc2 = Wrapper(), Wrapper()
        model.layers.append(layer)
    return model


@pytest.mark.parametrize("tp", [1, 2])
def test_gdn_profile_adds_96_trainable_adapters_without_unfreezing_base(tp):
    model = model_fixture(tp)
    assert configure_gdn_lora(model, list(GDN_LORA_TARGET_MODULES)) == EXPECTED_GDN_WRAPPER_COUNTS
    assert sum(EXPECTED_GDN_WRAPPER_COUNTS.values()) == 256
    originals = {name: p.clone() for name, p in model.named_parameters() if not p.requires_grad}
    for layer_id, layer in enumerate(model.layers):
        if layer_id % 4 == 3:
            continue
        # Exercise both adapter paths with a nondegenerate loss. The recurrent
        # GDN kernel itself is intentionally not emulated by this CPU check.
        mixer = layer.self_attention
        value = torch.randn(3, 1, 8, requires_grad=True)
        value_start = 2 * mixer.qk_dim_local_tp
        hidden = mixer.in_proj(value)[..., value_start:value_start + mixer.v_dim_local_tp]
        mixer.out_proj(hidden).square().sum().backward()
        assert value.grad is not None and value.grad.abs().sum() > 0
        for projection in (mixer.in_proj, mixer.out_proj):
            for p in projection.adapter.parameters():
                assert p.grad is not None and torch.isfinite(p.grad).all() and p.grad.abs().sum() > 0
    for name, p in model.named_parameters():
        if name in originals:
            assert p.grad is None
            torch.testing.assert_close(p, originals[name])


@pytest.mark.parametrize("tp", [1, 2])
def test_checkpoint_splits_only_gdn_input_adapter_b(monkeypatch, tp):
    calls = []
    module = ModuleType("megatron.core.ssm.utils")

    def split_factory(tensor, sections, names, dim):
        calls.append((tensor, sections, names, dim))
        # Faithful split/merge value contract; real ShardedTensor metadata and
        # distributed I/O are additionally exercised by native checkpointing.
        return SimpleNamespace(
            parts=dict(zip(names, tensor.data.split(sections, dim=dim))),
            replica_id=tensor.replica_id,
        )

    module._split_tensor_factory = split_factory
    monkeypatch.setitem(sys.modules, "megatron.core.ssm.utils", module)
    model = model_fixture(tp)
    configure_gdn_lora(model, list(GDN_LORA_TARGET_MODULES))
    adapter = model.layers[0].self_attention.in_proj.adapter
    original = adapter._qwen38_original_sharded_state_dict
    configure_gdn_lora(model, list(GDN_LORA_TARGET_MODULES))
    assert adapter._qwen38_original_sharded_state_dict == original  # idempotent, no nested patch
    metadata = {"dp_cp_group": object()}
    offsets = ((0, 3, 64),)
    state = adapter.sharded_state_dict("p.", offsets, metadata)
    assert adapter.saved_options == ("p.", offsets, metadata)
    assert len(calls) == 1
    sections = [4 // tp, 4 // tp, 12 // tp, 12 // tp, 6 // tp, 6 // tp]
    assert calls[0][1:] == (sections, list(GDN_SPLIT_NAMES), 0)
    assert state["p.linear_in.weight"].data is adapter.linear_in.weight
    split = state["p.linear_out.weight"]
    torch.testing.assert_close(torch.cat(list(split.parts.values())), adapter.linear_out.weight)
    assert split.replica_id == (0, 0, 3)
    assert not hasattr(model.layers[0].self_attention.out_proj.adapter, "_qwen38_gdn_split_sections")
    assert not hasattr(model.layers[3].self_attention.linear_qkv.adapter, "_qwen38_gdn_split_sections")
    assert not hasattr(model.layers[0].mlp.linear_fc1.adapter, "_qwen38_gdn_split_sections")


@pytest.mark.parametrize("problem", ["missing_target", "missing_wrapper", "unfrozen_base", "frozen_adapter", "wrong_projection"])
def test_gdn_coverage_fails_closed(problem):
    model = model_fixture()
    targets = list(GDN_LORA_TARGET_MODULES)
    mixer = model.layers[0].self_attention
    if problem == "missing_target":
        targets.remove("out_proj")
    elif problem == "missing_wrapper":
        del mixer.out_proj
    elif problem == "unfrozen_base":
        mixer.A_log.requires_grad_(True)
    elif problem == "frozen_adapter":
        mixer.in_proj.adapter.linear_in.weight.requires_grad_(False)
    else:
        del mixer.qk_dim_local_tp
    with pytest.raises((ValueError, RuntimeError)):
        configure_gdn_lora(model, targets)


@pytest.mark.parametrize("tp", [1, 2, 4])
def test_pinned_bridge_gdn_hf_export_equals_local_adapter_forward(tp):
    path = Path(__file__).parent / "fixtures/bridge060_gdn_mapping.py"
    spec = importlib.util.spec_from_file_location("gdn_pinned_mapping", path)
    reference = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(reference)
    config = SimpleNamespace(hidden_size=8, linear_key_head_dim=2, linear_value_head_dim=2,
                             linear_num_key_heads=4, linear_num_value_heads=12)
    # A is column-sharded on rank, B is column-sharded on GDN output rows.
    torch.manual_seed(7)
    rank = 4
    local_sections = [8 // tp, 8 // tp, 24 // tp, 24 // tp, 12 // tp, 12 // tp]
    local_base = [torch.randn(sum(local_sections), 8) for _ in range(tp)]
    local_a = [torch.randn(rank // tp, 8) for _ in range(tp)]
    local_b = [torch.randn(sum(local_sections), rank) for _ in range(tp)]
    all_a, all_b = torch.cat(local_a), torch.cat(local_b)
    scale = 0.5
    fused = torch.cat(local_base) + scale * (all_b @ all_a)
    grouped = reference.split_gdn_linear_weights(config, fused, tp_size=tp)
    hf_qkv, hf_z, hf_b, hf_a = reference._split_gdn_grouped_to_separate(config, *grouped)
    value = torch.randn(3, 8)
    outputs = [value @ weight.T + scale * ((value @ all_a.T) @ adapter_b.T)
               for weight, adapter_b in zip(local_base, local_b)]
    local_parts = [output.split(local_sections, dim=-1) for output in outputs]
    full_parts = [torch.cat([parts[i] for parts in local_parts], dim=-1) for i in range(6)]
    expected = (torch.cat(full_parts[:3], dim=-1), full_parts[3], full_parts[4], full_parts[5])
    for weight, output in zip((hf_qkv, hf_z, hf_b, hf_a), expected):
        torch.testing.assert_close(value @ weight.T, output, rtol=1e-5, atol=1e-5)


def test_legacy_default_profile_is_unchanged():
    assert bridge_lora.DEFAULT_BRIDGE_LORA_TARGET_MODULES == (
        "linear_qkv", "linear_proj", "linear_fc1", "linear_fc2",
    )


def native_fixture():
    path = Path(__file__).parent / "fixtures/bridge060_gdn_native.py"
    spec = importlib.util.spec_from_file_location("gdn_pinned_native", path)
    native = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = native  # dataclasses resolves annotations via the module registry
    spec.loader.exec_module(native)
    return native


@pytest.mark.parametrize("tp", [1, 2, 4])
def test_actual_mcore_checkpoint_metadata_prefix_and_roundtrip(monkeypatch, tp):
    native = native_fixture()
    module = ModuleType("megatron.core.ssm.utils")
    module._split_tensor_factory = native._split_tensor_factory
    monkeypatch.setitem(sys.modules, "megatron.core.ssm.utils", module)
    sections = (8 // tp, 8 // tp, 24 // tp, 24 // tp, 12 // tp, 12 // tp)
    prefix = "decoder.layers.self_attention.in_proj.adapter."
    metadata = {"dp_cp_group": object()}
    for rank in range(tp):
        data = torch.randn(sum(sections), 4)
        key = prefix + "linear_out.weight"
        # Same prepended layer axis and TP output-row sharding used by MCore.
        shard = native.ShardedTensor.from_rank_offsets(
            key, data, (0, 7, 64), (1, rank, tp), replica_id=(0, 0, 3), prepend_axis_num=1,
        )
        def original(p, offsets, meta):
            assert p == prefix and offsets == ((0, 7, 64),) and meta is metadata
            return {key: shard, prefix + "linear_in.weight": "unchanged"}
        adapter = SimpleNamespace(_qwen38_original_sharded_state_dict=original,
                                  _qwen38_gdn_split_sections=sections)
        state = _split_gdn_adapter_state(adapter, prefix, ((0, 7, 64),), metadata)
        assert state[prefix + "linear_in.weight"] == "unchanged"
        factory = state[key]
        pieces = factory.build()
        assert [piece.key for piece in pieces] == [key + "." + name for name in GDN_SPLIT_NAMES]
        assert [piece.global_shape for piece in pieces] == [(64, n, 4) for n in (8, 8, 24, 24, 12, 12)]
        assert [piece.global_offset for piece in pieces] == [(7, rank * n, 0) for n in sections]
        assert all(piece.replica_id == (0, 0, 3) and piece.axis_fragmentations == (64, tp, 1)
                   for piece in pieces)
        torch.testing.assert_close(factory.merge_fn([piece.data.clone() for piece in pieces]), data)
        # This pinned MCore version explicitly rejects flattened_range. Do not
        # silently introduce unsupported flattened optimizer-state semantics.
        with pytest.raises(native.CheckpointingException, match="flattened_range is not supported"):
            factory.build_fn(key, data, factory.replica_id, slice(1, data.numel() - 1))


@pytest.mark.parametrize("in_size,out_size", [(8, 44), (12, 8)])
def test_actual_bridge_wrapper_forward_backward_and_state_keys(in_size, out_size):
    native = native_fixture()
    class Base(nn.Linear):
        def forward(self, value):
            return super().forward(value), None
    base = Base(in_size, out_size, bias=False)
    base.weight.requires_grad_(False)
    adapter = Adapter(in_size, out_size)
    wrapper = native.LoRALinear(base, adapter)
    value = torch.randn(3, 1, in_size, requires_grad=True)
    output, bias = wrapper(value)
    assert bias is None
    expected = value @ (base.weight + adapter.linear_out.weight @ adapter.linear_in.weight).T
    torch.testing.assert_close(output, expected)
    output.square().sum().backward()
    assert base.weight.grad is None and value.grad is not None
    assert all(p.grad is not None and p.grad.abs().sum() > 0 for p in adapter.parameters())
    assert set(wrapper.state_dict(prefix="p.")) == {
        "p.weight", "p.adapter.linear_in.weight", "p.adapter.linear_out.weight",
    }
    wrapper._adapter_enabled = False
    torch.testing.assert_close(wrapper(value)[0], base(value)[0])


@pytest.mark.parametrize("profile,provider,expected", [
    (GDN_LORA_TARGET_MODULES, "tools.qwen38_27b_bridge.qwen38_27b_bridge_model_provider", True),
    (bridge_lora.DEFAULT_BRIDGE_LORA_TARGET_MODULES,
     "tools.qwen38_27b_bridge.qwen38_27b_bridge_model_provider", False),
    (bridge_lora.DEFAULT_BRIDGE_LORA_TARGET_MODULES, None, False),
])
def test_apply_calls_gdn_setup_only_for_explicit_qwen38_profile(monkeypatch, profile, provider, expected):
    from slime.utils import qwen38_gdn_lora
    module = ModuleType("megatron.bridge.peft.lora")
    class LoRA:
        def __init__(self, **kwargs):
            assert kwargs["target_modules"] == list(profile)
        def __call__(self, model, training):
            assert training is True
            return model
    module.LoRA = LoRA
    monkeypatch.setitem(sys.modules, "megatron.bridge.peft.lora", module)
    monkeypatch.setattr(bridge_lora, "_ensure_bridge_core_compatibility", lambda **kwargs: None)
    calls = []
    monkeypatch.setattr(qwen38_gdn_lora, "configure_gdn_lora", lambda model, targets: calls.append(targets))
    args = SimpleNamespace(use_lora=True, lora_target_modules=list(profile), lora_dim=32,
                           lora_alpha=16, lora_dropout=0.0, custom_model_provider_path=provider)
    model = model_fixture()
    assert bridge_lora.apply_bridge_lora_to_model(model, args) is model
    assert calls == ([list(profile)] if expected else [])
