from types import SimpleNamespace

import pytest
import torch

from slime.utils.megatron_bridge_lora import (
    DEFAULT_BRIDGE_LORA_TARGET_MODULES,
    is_lora_param_name,
    resolve_lora_target_modules,
    validate_bridge_lora_args,
    _fixed_replay_adapter_initialization,
)


def _make_args(**overrides):
    data = {
        "use_lora": False,
        "megatron_to_hf_mode": "raw",
        "only_train_params_name_list": None,
        "freeze_params_name_list": None,
        "enable_weights_backuper": True,
        "lora_dim": 32,
        "lora_alpha": 16,
        "lora_dropout": 0.0,
        "lora_target_modules": None,
    }
    data.update(overrides)
    return SimpleNamespace(**data)


def test_validate_bridge_lora_args_requires_bridge_mode():
    args = _make_args(use_lora=True)

    with pytest.raises(ValueError, match="--use-lora requires --megatron-to-hf-mode bridge"):
        validate_bridge_lora_args(args)


def test_validate_bridge_lora_args_populates_default_targets():
    args = _make_args(use_lora=True, megatron_to_hf_mode="bridge")

    validate_bridge_lora_args(args)

    assert args.lora_target_modules == list(DEFAULT_BRIDGE_LORA_TARGET_MODULES)


def test_validate_bridge_lora_args_rejects_disabled_backuper():
    args = _make_args(use_lora=True, megatron_to_hf_mode="bridge", enable_weights_backuper=False)

    with pytest.raises(ValueError, match="--disable-weights-backuper"):
        validate_bridge_lora_args(args)


def test_resolve_lora_target_modules_uses_defaults():
    args = _make_args()

    assert resolve_lora_target_modules(args) == list(DEFAULT_BRIDGE_LORA_TARGET_MODULES)


def test_is_lora_param_name_matches_bridge_lora_weights():
    assert is_lora_param_name("decoder.layers.0.self_attention.linear_qkv.adapter.linear_in.weight")
    assert is_lora_param_name("decoder.layers.0.self_attention.linear_qkv.adapter.linear_out.weight")
    assert is_lora_param_name("decoder.layers.0.mlp.linear_fc1.adapter.linear_in.bias")
    # The base weight of a wrapped module is not an adapter parameter, and neither is an
    # unwrapped weight. Both must stay out, otherwise the export diagnostic is meaningless.
    assert not is_lora_param_name("decoder.layers.0.self_attention.linear_qkv.to_wrap.weight")
    assert not is_lora_param_name("decoder.layers.0.self_attention.linear_qkv.weight")


def test_is_lora_param_name_rejects_hf_peft_spelling():
    # Megatron Bridge never emits the HF PEFT "lora_A"/"lora_B" names; matching them was the
    # bug that kept the export diagnostic permanently silent.
    assert not is_lora_param_name("decoder.layers.0.self_attention.linear_qkv.lora_A.weight")
    assert not is_lora_param_name("decoder.layers.0.self_attention.linear_qkv.lora_B.weight")


def test_normal_lora_does_not_change_rng_or_require_replay_config():
    model = torch.nn.Linear(2, 2)
    before = torch.get_rng_state().clone()
    with _fixed_replay_adapter_initialization(model, _make_args()):
        assert torch.equal(torch.get_rng_state(), before)
    assert torch.equal(torch.get_rng_state(), before)


def test_replay_lora_restores_shared_configs_and_rng_on_failure():
    model = torch.nn.Sequential(torch.nn.Linear(2, 2), torch.nn.Linear(2, 2))
    shared = SimpleNamespace(use_cpu_initialization=None)
    model.config = shared
    model[0].config = shared
    model[1].config = SimpleNamespace(use_cpu_initialization=False)
    before = torch.get_rng_state().clone()
    with pytest.raises(ValueError, match='original failure'):
        with _fixed_replay_adapter_initialization(model, _make_args(load_debug_rollout_data='batch.pt', seed=42)):
            assert model.config.use_cpu_initialization is True
            assert model[1].config.use_cpu_initialization is True
            torch.rand(100)
            raise ValueError('original failure')
    assert shared.use_cpu_initialization is None
    assert model[1].config.use_cpu_initialization is False
    assert torch.equal(torch.get_rng_state(), before)


def test_replay_lora_cpu_seed_is_independent_of_previous_rng_consumption(monkeypatch):
    model = torch.nn.Linear(2, 2)
    model.config = SimpleNamespace(use_cpu_initialization=False)
    monkeypatch.setattr(torch.cuda, 'manual_seed_all', lambda *args: pytest.fail('must not alter CUDA RNG'))
    samples = []
    for count in (17, 503):
        torch.rand(count)
        before = torch.get_rng_state().clone()
        with _fixed_replay_adapter_initialization(model, _make_args(load_debug_rollout_data='batch.pt', seed=42)):
            samples.append(torch.rand(128))
        assert torch.equal(torch.get_rng_state(), before)
    assert torch.equal(*samples)


def test_replay_lora_requires_native_cpu_init_config():
    with pytest.raises(RuntimeError, match='native model parallel config'):
        with _fixed_replay_adapter_initialization(torch.nn.Linear(2, 2), _make_args(load_debug_rollout_data='b', seed=42)):
            pass
