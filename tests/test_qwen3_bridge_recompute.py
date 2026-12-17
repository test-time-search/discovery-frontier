"""CPU regression checks for the generic Bridge runtime recompute policy."""

import argparse
import ast
from contextlib import nullcontext
import inspect
import logging
from pathlib import Path
import subprocess
from types import SimpleNamespace
from typing import Literal

import pytest


ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "slime/backends/megatron_utils/model_provider.py"


def _load_factory(**dependencies):
    # Execute the real factory without importing GPU-only Megatron packages.
    function = next(
        node for node in ast.parse(SOURCE.read_text()).body
        if isinstance(node, ast.FunctionDef) and node.name == "get_model_provider_func"
    )
    namespace = {
        "argparse": argparse, "inspect": inspect, "Literal": Literal,
        "TransformerConfig": object, "GPTModel": object, "nullcontext": nullcontext,
        "logger": logging.getLogger("slime.backends.megatron_utils.model_provider"),
        **dependencies,
    }
    exec(compile(ast.Module(body=[function], type_ignores=[]), str(SOURCE), "exec"), namespace)
    return namespace["get_model_provider_func"]


def _args(**overrides):
    return argparse.Namespace(**{
        "hf_checkpoint": "Qwen/Qwen3-8B", "megatron_to_hf_mode": "bridge",
        "tensor_model_parallel_size": 2, "pipeline_model_parallel_size": 1,
        "expert_model_parallel_size": 1, "expert_tensor_parallel_size": 1,
        "sequence_parallel": True, **overrides,
    })


def _fake_bridge(provider, events):
    class FakeBridge:
        @classmethod
        def from_hf_pretrained(cls, checkpoint, *, trust_remote_code):
            events.append(("from_hf", checkpoint, trust_remote_code))
            return cls()

        def to_megatron_provider(self, *, load_weights):
            assert load_weights is False
            events.append("provider")
            return provider

    return FakeBridge


@pytest.mark.parametrize("method,layers", [("uniform", 1), ("block", 2)])
def test_explicit_recompute_reaches_bridge_validation_before_provide(method, layers):
    events = []

    class FakeProvider:
        def finalize(self):
            events.append("finalize")
            self.validate()

        def validate(self):
            observed = (self.recompute_granularity, self.recompute_method, self.recompute_num_layers)
            assert observed == ("full", method, layers)
            events.append(("validate", observed))

        def provide(self, **kwargs):
            events.append(("provide", kwargs))
            return self

    provider = FakeProvider()
    factory = _load_factory(import_autobridge=lambda: _fake_bridge(provider, events))
    provide = factory(_args(recompute_granularity="full", recompute_method=method, recompute_num_layers=layers))
    assert events == [("from_hf", "Qwen/Qwen3-8B", True), "provider", "finalize", ("validate", ("full", method, layers))]
    assert provide(pre_process=False, post_process=True) is provider
    assert events[-1] == ("provide", {"pre_process": False, "post_process": True})


def test_missing_recompute_preserves_bridge_defaults():
    provider = SimpleNamespace(
        recompute_granularity="selective", recompute_method="provider_default", recompute_num_layers=9,
        finalize=lambda: None, provide=lambda: None,
    )
    factory = _load_factory(import_autobridge=lambda: _fake_bridge(provider, []))
    factory(_args())
    assert (provider.recompute_granularity, provider.recompute_method, provider.recompute_num_layers) == ("selective", "provider_default", 9)


@pytest.mark.parametrize("granularity", [None, "selective"])
def test_disabled_or_selective_recompute_clears_full_provider_defaults(granularity):
    provider = SimpleNamespace(
        recompute_granularity="full", recompute_method="uniform", recompute_num_layers=1,
        finalize=lambda: None, provide=lambda: None,
    )
    factory = _load_factory(import_autobridge=lambda: _fake_bridge(provider, []))
    factory(_args(recompute_granularity=granularity, recompute_method=None, recompute_num_layers=None))
    assert (provider.recompute_granularity, provider.recompute_method, provider.recompute_num_layers) == (granularity, None, None)


@pytest.mark.parametrize("granularity", [None, "selective"])
def test_bridge060_runtime_copy_preserves_explicit_recompute_none(granularity):
    from slime.utils.bridge060_runtime import copy_provider_runtime

    provider = SimpleNamespace(recompute_granularity="full", recompute_method="uniform", recompute_num_layers=1)
    copy_provider_runtime(provider, _args(recompute_granularity=granularity, recompute_method=None, recompute_num_layers=None))
    assert (provider.recompute_granularity, provider.recompute_method, provider.recompute_num_layers) == (granularity, None, None)


def test_explicit_invalid_zero_is_not_silently_replaced_by_provider_default():
    class FakeProvider:
        recompute_num_layers = 1

        def finalize(self):
            assert self.recompute_num_layers == 0
            raise ValueError("invalid recompute layer count")

    factory = _load_factory(import_autobridge=lambda: _fake_bridge(FakeProvider(), []))
    with pytest.raises(ValueError, match="invalid recompute layer count"):
        factory(_args(recompute_granularity="full", recompute_method="uniform", recompute_num_layers=0))


def test_recompute_log_reports_finalized_provider_values_not_input_arguments(caplog):
    class FakeProvider:
        def finalize(self):
            self.recompute_method = "block"
            self.recompute_num_layers = 3

        def provide(self):
            return self

    factory = _load_factory(import_autobridge=lambda: _fake_bridge(FakeProvider(), []))
    with caplog.at_level(logging.INFO, logger="slime.backends.megatron_utils.model_provider"):
        factory(_args(recompute_granularity="full", recompute_method="uniform", recompute_num_layers=1))
    assert "BRIDGE_RECOMPUTE_READY granularity=full method=block num_layers=3" in caplog.messages


def test_custom_qwen38_provider_does_not_enter_generic_bridge_or_receive_extra_fields():
    calls = []
    result = object()

    def custom(pre_process=True, post_process=True, config=None, pg_collection=None):
        calls.append((pre_process, post_process, config, pg_collection))
        return result

    def load_function(path):
        assert path == "tools.qwen38_27b_bridge.qwen38_27b_bridge_model_provider"
        return custom

    factory = _load_factory(load_function=load_function)
    provide = factory(_args(custom_model_provider_path="tools.qwen38_27b_bridge.qwen38_27b_bridge_model_provider",
                            recompute_granularity="full", recompute_method="uniform", recompute_num_layers=1))
    config, groups = object(), object()
    assert provide(config=config, pg_collection=groups) is result
    assert calls == [(True, True, config, groups)]


def test_nonbridge_provider_keeps_core_transformer_config_path():
    config = object()
    seen = []

    def core_config(args):
        seen.append(args)
        return config

    factory = _load_factory(
        core_transformer_config_from_args=core_config, import_module=lambda _: "native_spec",
        GPTModel=lambda **kwargs: SimpleNamespace(**kwargs),
    )
    args = _args(megatron_to_hf_mode="raw", transformer_impl="local", spec="native",
                 fp8_param_gather=False, padded_vocab_size=128, max_position_embeddings=1024,
                 fp16_lm_cross_entropy=False, untie_embeddings_and_output_weights=False,
                 position_embedding_type="rope", rotary_percent=1.0, rotary_base=1000000,
                 use_rope_scaling=False, mtp_num_layers=0,
                 recompute_granularity="full", recompute_method="uniform", recompute_num_layers=1)
    model = factory(args)()
    assert seen == [args]
    assert model.config is config


def test_qwen3_model_shim_sets_existing_log_probs_chunk_option_once():
    output = subprocess.check_output(
        ["bash", "-c", 'TT_LOG_PROBS_CHUNK_SIZE=2048; source "$1"; printf "%s\\n" "${MODEL_ARGS[@]}"', "bash", str(ROOT / "scripts/models/qwen3-8B.sh")],
        text=True,
    )
    tokens = output.splitlines()
    assert tokens.count("--log-probs-chunk-size") == 1
    assert tokens[tokens.index("--log-probs-chunk-size") + 1] == "2048"
