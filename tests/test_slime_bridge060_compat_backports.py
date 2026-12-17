from __future__ import annotations

import ast
import argparse
import copy
import inspect
from pathlib import Path
from types import SimpleNamespace
from typing import Literal


ROOT = Path(__file__).resolve().parents[1]
MODEL_PROVIDER_SOURCE = (
    ROOT / "slime" / "backends" / "megatron_utils" / "model_provider.py"
)
WEIGHT_UPDATE_SOURCE = (
    ROOT
    / "slime"
    / "backends"
    / "megatron_utils"
    / "update_weight"
    / "update_weight_from_tensor.py"
)
INITIALIZE_SOURCE = ROOT / "slime" / "backends" / "megatron_utils" / "initialize.py"
MODEL_SOURCE = ROOT / "slime" / "backends" / "megatron_utils" / "model.py"


def _load_provider_wrapper(*, lora_enabled, apply_lora, freeze):
    tree = ast.parse(
        MODEL_PROVIDER_SOURCE.read_text(encoding="utf-8"),
        filename=str(MODEL_PROVIDER_SOURCE),
    )
    function = next(
        node
        for node in tree.body
        if isinstance(node, ast.FunctionDef)
        and node.name == "wrap_model_provider_with_freeze"
    )
    namespace = {
        "inspect": inspect,
        "is_bridge_lora_enabled": lora_enabled,
        "apply_bridge_lora_to_model": apply_lora,
        "freeze_model_params": freeze,
    }
    exec(
        compile(
            ast.Module(body=[function], type_ignores=[]),
            filename=str(MODEL_PROVIDER_SOURCE),
            mode="exec",
        ),
        namespace,
    )
    return namespace["wrap_model_provider_with_freeze"]


def _load_custom_provider_adapter(*, load_function):
    tree = ast.parse(
        MODEL_PROVIDER_SOURCE.read_text(encoding="utf-8"),
        filename=str(MODEL_PROVIDER_SOURCE),
    )
    function = next(
        node
        for node in tree.body
        if isinstance(node, ast.FunctionDef)
        and node.name == "get_model_provider_func"
    )
    namespace = {
        "argparse": argparse,
        "inspect": inspect,
        "Literal": Literal,
        "TransformerConfig": object,
        "GPTModel": object,
        "load_function": load_function,
    }
    exec(
        compile(
            ast.Module(body=[function], type_ignores=[]),
            filename=str(MODEL_PROVIDER_SOURCE),
            mode="exec",
        ),
        namespace,
    )
    return namespace["get_model_provider_func"]


def _load_update_weights_method():
    tree = ast.parse(
        WEIGHT_UPDATE_SOURCE.read_text(encoding="utf-8"),
        filename=str(WEIGHT_UPDATE_SOURCE),
    )
    cls = next(
        node
        for node in tree.body
        if isinstance(node, ast.ClassDef) and node.name == "UpdateWeightFromTensor"
    )
    method = copy.deepcopy(
        next(
            node
            for node in cls.body
            if isinstance(node, ast.FunctionDef) and node.name == "update_weights"
        )
    )
    method.decorator_list = []
    module = ast.fix_missing_locations(ast.Module(body=[method], type_ignores=[]))
    return module


def test_provider_wrapper_forwards_only_context_supported_by_provider():
    model = object()
    config = object()
    pg_collection = object()
    calls = []
    frozen = []

    def provider(
        pre_process=True,
        post_process=True,
        vp_stage=None,
        config=None,
        pg_collection=None,
    ):
        calls.append(
            {
                "pre_process": pre_process,
                "post_process": post_process,
                "vp_stage": vp_stage,
                "config": config,
                "pg_collection": pg_collection,
            }
        )
        return model

    wrap = _load_provider_wrapper(
        lora_enabled=lambda _args: False,
        apply_lora=lambda value, _args: value,
        freeze=lambda value, _args: frozen.append(value),
    )
    wrapped = wrap(provider, SimpleNamespace())

    assert (
        wrapped(
            pre_process=False,
            post_process=True,
            vp_stage=3,
            config=config,
            pg_collection=pg_collection,
            future_megatron_kwarg="ignored",
        )
        is model
    )
    assert calls == [
        {
            "pre_process": False,
            "post_process": True,
            "vp_stage": 3,
            "config": config,
            "pg_collection": pg_collection,
        }
    ]
    assert frozen == [model]

    calls.clear()
    assert wrapped(True, False, 7) is model
    assert calls == [
        {
            "pre_process": True,
            "post_process": False,
            "vp_stage": 7,
            "config": None,
            "pg_collection": None,
        }
    ]


def test_provider_wrapper_keeps_legacy_qwen3_bridge_lora_provider_contract():
    bridge_model = object()
    lora_model = object()
    calls = []
    lora_calls = []
    frozen = []
    args = SimpleNamespace(use_lora=True)

    def bridge_provider(pre_process=True, post_process=True, vp_stage=None):
        calls.append((pre_process, post_process, vp_stage))
        return bridge_model

    wrap = _load_provider_wrapper(
        lora_enabled=lambda _args: True,
        apply_lora=lambda value, call_args: (
            lora_calls.append((value, call_args)) or lora_model
        ),
        freeze=lambda value, _args: frozen.append(value),
    )
    wrapped = wrap(bridge_provider, args)

    assert (
        wrapped(
            pre_process=True,
            post_process=False,
            vp_stage=None,
            config=object(),
            pg_collection=object(),
        )
        is lora_model
    )
    assert calls == [(True, False, None)]
    assert lora_calls == [(bridge_model, args)]
    assert frozen == []


def test_real_custom_provider_adapter_preserves_pinned_mcore_context():
    model = object()
    config = object()
    pg_collection = object()
    calls = []

    def custom_provider(
        pre_process=True,
        post_process=True,
        vp_stage=None,
        config=None,
        pg_collection=None,
    ):
        calls.append(
            {
                "pre_process": pre_process,
                "post_process": post_process,
                "vp_stage": vp_stage,
                "config": config,
                "pg_collection": pg_collection,
            }
        )
        return model

    get_provider = _load_custom_provider_adapter(
        load_function=lambda path: custom_provider,
    )
    inner_provider = get_provider(
        SimpleNamespace(custom_model_provider_path="synthetic.provider"),
    )
    outer_provider = _load_provider_wrapper(
        lora_enabled=lambda _args: False,
        apply_lora=lambda value, _args: value,
        freeze=lambda _value, _args: None,
    )(inner_provider, SimpleNamespace())

    assert (
        outer_provider(
            pre_process=False,
            post_process=True,
            vp_stage=5,
            config=config,
            pg_collection=pg_collection,
        )
        is model
    )
    assert calls == [
        {
            "pre_process": False,
            "post_process": True,
            "vp_stage": 5,
            "config": config,
            "pg_collection": pg_collection,
        }
    ]


def test_real_custom_provider_chain_keeps_legacy_qwen3_signature_and_lora():
    bridge_model = object()
    lora_model = object()
    args = SimpleNamespace(
        custom_model_provider_path="synthetic.legacy_qwen3_provider",
        use_lora=True,
    )
    calls = []
    lora_calls = []

    def legacy_provider(pre_process=True, post_process=True, vp_stage=None):
        calls.append((pre_process, post_process, vp_stage))
        return bridge_model

    inner_provider = _load_custom_provider_adapter(
        load_function=lambda path: legacy_provider,
    )(args)
    outer_provider = _load_provider_wrapper(
        lora_enabled=lambda _args: True,
        apply_lora=lambda value, call_args: (
            lora_calls.append((value, call_args)) or lora_model
        ),
        freeze=lambda _value, _args: None,
    )(inner_provider, args)

    assert (
        outer_provider(
            pre_process=True,
            post_process=False,
            vp_stage=2,
            config=object(),
            pg_collection=object(),
        )
        is lora_model
    )
    assert calls == [(True, False, 2)]
    assert lora_calls == [(bridge_model, args)]


def test_tensor_weight_update_releases_cuda_ipc_cache_after_consumers_finish():
    events = []

    class FakeDist:
        @staticmethod
        def get_rank():
            return 1

        @staticmethod
        def barrier(*, group):
            events.append(("barrier", group))

    class FakeRay:
        @staticmethod
        def get(refs):
            events.append(("ray_get", tuple(refs)))

    class FakeCuda:
        @staticmethod
        def ipc_collect():
            events.append(("ipc_collect",))

    class FakeTorch:
        cuda = FakeCuda()

    namespace = {
        "dist": FakeDist,
        "ray": FakeRay,
        "torch": FakeTorch,
        "get_gloo_group": lambda: "gloo",
        "post_process_weights": lambda **_kwargs: None,
    }
    exec(
        compile(
            _load_update_weights_method(),
            filename=str(WEIGHT_UPDATE_SOURCE),
            mode="exec",
        ),
        namespace,
    )

    class FakeIterator:
        @staticmethod
        def get_hf_weight_chunks(_weights):
            return iter((("chunk-1",), ("chunk-2",)))

    def send(chunk):
        events.append(("send", chunk))
        return [f"ref-{chunk[0]}"], [f"tensor-{chunk[0]}"]

    state = SimpleNamespace(
        weight_version=0,
        rollout_engines=(),
        quantization_config=None,
        weights_getter=lambda: "weights",
        _hf_weight_iterator=FakeIterator(),
        _send_hf_params=send,
    )

    namespace["update_weights"](state)

    assert events == [
        ("barrier", "gloo"),
        ("send", ("chunk-1",)),
        ("ray_get", ("ref-chunk-1",)),
        ("ipc_collect",),
        ("send", ("chunk-2",)),
        ("ray_get", ("ref-chunk-2",)),
        ("ipc_collect",),
        ("barrier", "gloo"),
        ("ipc_collect",),
        ("barrier", "gloo"),
    ]
    assert "del long_lived_tensors, hf_named_tensors" in (
        WEIGHT_UPDATE_SOURCE.read_text(encoding="utf-8")
    )


def test_gloo_compat_resolver_is_used_by_distributed_init_and_optimizer():
    initialize_source = INITIALIZE_SOURCE.read_text(encoding="utf-8")
    model_source = MODEL_SOURCE.read_text(encoding="utf-8")

    assert (
        "create_gloo_process_groups=resolve_use_gloo_process_groups(args)"
        in initialize_source
    )
    assert (
        "use_gloo_process_groups=resolve_use_gloo_process_groups(args)"
        in model_source
    )
