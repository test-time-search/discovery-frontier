"""CPU checks for launch attention/dropout policy on both formal Bridge paths."""

import argparse
import ast
from contextlib import nullcontext
from enum import Enum
import inspect
import logging
from pathlib import Path
import sys
from types import ModuleType, SimpleNamespace
from typing import Literal

import pytest

from slime.utils import bridge060_runtime, qwen38_artifact
from tools import qwen38_27b_bridge


ROOT = Path(__file__).resolve().parents[1]


class AttnBackend(Enum):
    flash = 1
    fused = 2
    unfused = 3
    local = 4
    auto = 5


@pytest.fixture
def backend_module(monkeypatch):
    # Same enum contract/import path as the pinned MCore, without CUDA imports.
    module = ModuleType("megatron.core.transformer.enums")
    module.AttnBackend = AttnBackend
    monkeypatch.setitem(sys.modules, module.__name__, module)


COPIERS = [bridge060_runtime.copy_provider_runtime, qwen38_27b_bridge._copy_runtime_provider_fields]


@pytest.mark.parametrize("copy", COPIERS)
@pytest.mark.parametrize("backend", ["flash", AttnBackend.flash, "auto", AttnBackend.auto])
def test_backend_is_typed_and_zero_dropout_overrides_provider(copy, backend, backend_module):
    provider = SimpleNamespace(attention_backend=AttnBackend.auto, attention_dropout=0.1, hidden_dropout=0.1)
    args = SimpleNamespace(attention_backend=backend, attention_dropout=0.0, hidden_dropout=0.0)
    copy(provider, args)
    expected = AttnBackend[backend] if isinstance(backend, str) else backend
    assert provider.attention_backend is expected
    assert provider.attention_dropout == provider.hidden_dropout == 0.0
    assert args.attention_backend == backend


@pytest.mark.parametrize("copy", COPIERS)
@pytest.mark.parametrize("backend", ["unknown", "FLASH", 1, True, object()])
def test_invalid_backend_is_rejected_before_assignment(copy, backend, backend_module):
    provider = SimpleNamespace(attention_backend=AttnBackend.auto)
    with pytest.raises((TypeError, ValueError), match="attention_backend"):
        copy(provider, SimpleNamespace(attention_backend=backend))
    assert provider.attention_backend is AttnBackend.auto


@pytest.mark.parametrize("copy", COPIERS)
@pytest.mark.parametrize("values", [{}, dict.fromkeys(bridge060_runtime.ATTENTION_PROVIDER_FIELDS)])
def test_missing_or_none_policy_preserves_provider_defaults(copy, values):
    provider = SimpleNamespace(attention_backend=AttnBackend.fused, attention_dropout=0.2, hidden_dropout=0.3)
    copy(provider, SimpleNamespace(**values))
    assert provider.attention_backend is AttnBackend.fused
    assert provider.attention_dropout == 0.2
    assert provider.hidden_dropout == 0.3


@pytest.mark.parametrize("copy", COPIERS)
def test_nonzero_dropout_and_explicit_recompute_none_are_preserved(copy, backend_module):
    provider = SimpleNamespace(recompute_granularity="full", recompute_method="uniform", recompute_num_layers=1)
    args = SimpleNamespace(attention_backend="fused", attention_dropout=0.2, hidden_dropout=0.3,
                           recompute_granularity=None, recompute_method=None, recompute_num_layers=None)
    copy(provider, args)
    assert provider.attention_backend is AttnBackend.fused
    assert (provider.attention_dropout, provider.hidden_dropout) == (0.2, 0.3)
    assert (provider.recompute_granularity, provider.recompute_method, provider.recompute_num_layers) == (None, None, None)


def _load_generic_factory(bridge):
    source = ROOT / "slime/backends/megatron_utils/model_provider.py"
    function = next(node for node in ast.parse(source.read_text()).body
                    if isinstance(node, ast.FunctionDef) and node.name == "get_model_provider_func")
    namespace = dict(argparse=argparse, inspect=inspect, Literal=Literal, TransformerConfig=object,
                     GPTModel=object, nullcontext=nullcontext, logger=logging.getLogger(__name__),
                     import_autobridge=lambda: bridge)
    exec(compile(ast.Module(body=[function], type_ignores=[]), str(source), "exec"), namespace)
    return namespace["get_model_provider_func"]


@pytest.mark.parametrize("model", ["qwen3_8b", "qwen38_27b"])
def test_real_provider_path_binds_policy_before_finalize(monkeypatch, tmp_path, model, backend_module):
    events = []

    class Provider:
        attention_backend = AttnBackend.auto
        attention_dropout = hidden_dropout = 0.1

        def finalize(self):
            assert self.attention_backend is AttnBackend.flash
            assert self.attention_dropout == self.hidden_dropout == 0.0
            events.append("finalize")

        def provide(self, **kwargs):
            events.append("provide")
            return self

    provider = Provider()
    args = SimpleNamespace(**qwen38_27b_bridge.EXPECTED_RUNTIME, hf_checkpoint=str(tmp_path),
                           megatron_to_hf_mode="bridge", attention_backend="flash",
                           attention_dropout=0.0, hidden_dropout=0.0,
                           train_env_vars={bridge060_runtime.RUNTIME_KEY: "1"})

    class AutoBridge:
        @staticmethod
        def from_hf_pretrained(*args, **kwargs):
            return SimpleNamespace(to_megatron_provider=lambda **kwargs: provider)

    if model == "qwen3_8b":
        provide = _load_generic_factory(AutoBridge)(args)
        assert provide(pg_collection=object()) is provider
    else:
        torch = ModuleType("torch")
        torch.bfloat16 = object()
        bridge = ModuleType("megatron.bridge")
        bridge.AutoBridge = AutoBridge
        training = ModuleType("megatron.training")
        training.get_args = lambda: args
        for module in (torch, bridge, training):
            monkeypatch.setitem(sys.modules, module.__name__, module)
        monkeypatch.setattr(qwen38_artifact, "validate_shared_artifact", lambda _: {})
        monkeypatch.setattr(qwen38_27b_bridge, "_PROVIDER", None)
        monkeypatch.setattr(qwen38_27b_bridge, "_PROVIDER_KEY", None)
        monkeypatch.setenv("WORLD_SIZE", "8")
        assert qwen38_27b_bridge.qwen38_27b_bridge_model_provider(pg_collection=object()) is provider
    assert events == ["finalize", "provide"]


@pytest.mark.parametrize("field,value", [("attention_backend", "fused"),
                                         ("attention_dropout", 0.2), ("hidden_dropout", 0.3)])
def test_qwen38_cache_identity_includes_attention_policy(field, value):
    args = SimpleNamespace(attention_backend="flash", attention_dropout=0.0, hidden_dropout=0.0)
    original = qwen38_27b_bridge._provider_key(Path("/checkpoint"), args)
    setattr(args, field, value)
    assert qwen38_27b_bridge._provider_key(Path("/checkpoint"), args) != original
