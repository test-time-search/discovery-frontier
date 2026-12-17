"""CPU-only regression coverage for the shared Bridge preflight."""

import argparse
import ast
import os
from pathlib import Path
import subprocess
import sys
from types import ModuleType, SimpleNamespace

import pytest


ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "tools/bridge_preflight.py"


@pytest.fixture
def preflight():
    # Execute the real module without importing its GPU-only dependencies.
    tree = ast.parse(SOURCE.read_text())
    tree.body = [node for node in tree.body if not (
        isinstance(node, ast.Import) and any(alias.name.startswith("torch") for alias in node.names)
        or isinstance(node, ast.ImportFrom) and node.module.startswith(("torch", "transformers", "slime"))
        or isinstance(node, ast.If)
    )]
    module = ModuleType("bridge_preflight_test")
    module.__file__ = str(SOURCE)
    module.torch = SimpleNamespace(cuda=SimpleNamespace(is_available=lambda: True))
    module.AutoConfig = SimpleNamespace()
    module.import_autobridge = lambda: None
    module.DEFAULT_BRIDGE_LORA_TARGET_MODULES = ("linear_qkv",)
    exec(compile(tree, str(SOURCE), "exec"), module.__dict__)
    return module


def _args(tmp_path, **overrides):
    return argparse.Namespace(**{
        "hf_checkpoint": str(tmp_path), "model_script": str(SOURCE), "renderer_style": "qwen3",
        "tensor_model_parallel_size": 1, "pipeline_model_parallel_size": 1,
        "context_parallel_size": 1, "expert_model_parallel_size": 1,
        "expert_tensor_parallel_size": 1, "use_lora": True, "lora_target_modules": None,
        **overrides,
    })


@pytest.mark.parametrize("tp", [1, 2, 4])
def test_main_finalizes_sequence_parallel_for_requested_topology(preflight, monkeypatch, tmp_path, tp):
    events = []
    provider = SimpleNamespace(num_layers=36, context_parallel_size=1)

    def finalize():
        assert provider.tensor_model_parallel_size == tp
        assert provider.sequence_parallel is (tp > 1)
        events.append("finalize")

    provider.finalize = finalize
    bridge = SimpleNamespace(to_megatron_provider=lambda **kwargs: provider)
    auto_bridge = SimpleNamespace(from_hf_pretrained=lambda *args, **kwargs: bridge)
    monkeypatch.setattr(preflight, "parse_args", lambda: _args(tmp_path, tensor_model_parallel_size=tp))
    monkeypatch.setattr(preflight, "load_model_args_from_script", lambda _: ["--num-layers", "36"])
    monkeypatch.setattr(preflight.AutoConfig, "from_pretrained", lambda *args, **kwargs: SimpleNamespace(), raising=False)
    monkeypatch.setattr(preflight, "import_autobridge", lambda: auto_bridge)
    monkeypatch.setattr(preflight, "validate_tokenizer_and_renderer", lambda *args: events.append("tokenizer"))
    monkeypatch.setattr(preflight, "maybe_run_lora_model_check", lambda *args: events.append("lora"))
    assert preflight.main() == 0
    assert events == ["finalize", "tokenizer", "lora"]


def test_model_shape_validation_still_rejects_mismatch(preflight):
    with pytest.raises(ValueError, match="num_layers: parser=35 expected=36"):
        preflight.validate_parser_against_provider({"num_layers": 35}, {"num_layers": 36}, SimpleNamespace())


@pytest.mark.parametrize("overrides,parser_args,cuda,allowed", [
    ({}, {}, True, True),
    ({"use_lora": False}, {}, True, False),
    ({}, {}, False, False),
    ({}, {"num_experts": 8}, True, False),
    ({"tensor_model_parallel_size": 2}, {}, True, False),
    ({"pipeline_model_parallel_size": 2}, {}, True, False),
    ({"context_parallel_size": 2}, {}, True, False),
])
def test_single_rank_model_build_gate(preflight, tmp_path, overrides, parser_args, cuda, allowed):
    preflight.torch.cuda.is_available = lambda: cuda
    can_build, reason = preflight._can_attempt_single_rank_model_build(_args(tmp_path, **overrides), parser_args)
    assert can_build is allowed
    assert reason


@pytest.mark.parametrize("runtime_option", [
    ["--log-probs-chunk-size", "2048"], ["--log-probs-chunk-size=2048"], [],
])
def test_lora_conversion_filters_only_runtime_chunk_option_and_restores_state(
    preflight, monkeypatch, tmp_path, runtime_option,
):
    constructor_tokens = [
        "--swiglu", "--num-layers", "36", "--hidden-size", "4096",
        "--group-query-attention", "--num-query-groups", "8", "--qk-layernorm",
        "--normalization", "RMSNorm", "--untie-embeddings-and-output-weights",
        "--recompute-granularity", "full", "--recompute-method", "uniform", "--recompute-num-layers", "1",
        # A similar, unrecognized option must reach the conversion parser rather than being swallowed.
        "--log-probs-chunk", "999",
    ]
    tokens = constructor_tokens[:4] + runtime_option + constructor_tokens[4:]
    original_tokens = tokens[:]
    original_argv = ["caller.py", "--unchanged"]
    monkeypatch.setattr(sys, "argv", original_argv)
    monkeypatch.setenv("WORLD_SIZE", "8")
    monkeypatch.delenv("RANK", raising=False)
    monkeypatch.setenv("MASTER_ADDR", "original-host")
    monkeypatch.delenv("MASTER_PORT", raising=False)
    env_before = {key: os.environ.get(key) for key in ("WORLD_SIZE", "RANK", "MASTER_ADDR", "MASTER_PORT")}
    state = {"initialized": False}
    calls = []

    def initialize(*, backend):
        assert backend == "nccl"
        state["initialized"] = True
        calls.append("initialize")

    def destroy():
        state["initialized"] = False
        calls.append("destroy")

    preflight.dist = SimpleNamespace(
        is_initialized=lambda: state["initialized"], init_process_group=initialize,
        get_rank=lambda: 0, destroy_process_group=destroy,
    )
    preflight.torch.cuda.device_count = lambda: 1
    preflight.torch.cuda.set_device = lambda device: calls.append(("device", device))

    class ConversionFailure(RuntimeError):
        pass

    def get_args():
        assert sys.argv[1:1 + len(constructor_tokens)] == constructor_tokens
        assert not any(token.startswith("--log-probs-chunk-size") for token in sys.argv)
        assert "--sequence-parallel" not in sys.argv
        for topology in ("tensor", "pipeline", "expert"):
            assert sys.argv[sys.argv.index(f"--{topology}-model-parallel-size") + 1] == "1"
        assert sys.argv[sys.argv.index("--expert-tensor-parallel-size") + 1] == "1"
        assert sys.argv[sys.argv.index("--context-parallel-size") + 1] == "1"
        assert os.environ["WORLD_SIZE"] == "1" and os.environ["RANK"] == "0"
        assert os.environ["MASTER_ADDR"] == "original-host"
        assert os.environ["MASTER_PORT"] == preflight.DEFAULT_BUILD_PORT
        state["save_dir"] = Path(sys.argv[sys.argv.index("--save") + 1])
        assert state["save_dir"].is_dir()
        raise ConversionFailure("real parser/model failures must propagate")

    monkeypatch.setattr(preflight, "_load_convert_module", lambda: SimpleNamespace(get_args=get_args))
    with pytest.raises(ConversionFailure, match="must propagate"):
        preflight.maybe_run_lora_model_check(_args(tmp_path), tokens, {})
    assert tokens == original_tokens
    assert sys.argv == original_argv
    assert {key: os.environ.get(key) for key in env_before} == env_before
    assert not state["initialized"]
    assert not state["save_dir"].exists()
    assert calls == ["initialize", ("device", 0), "destroy"]


@pytest.mark.parametrize("migrated", [False, True])
def test_gpu_preflight_preserves_explicit_bridge060_selection(
    preflight, monkeypatch, tmp_path, migrated,
):
    from test_qwen3_bridge_recompute import _args as provider_args, _fake_bridge, _load_factory

    groups = object()
    calls = []
    build_args = provider_args(tensor_model_parallel_size=1, sequence_parallel=False)

    class Provider:
        def finalize(self):
            calls.append("finalize")

        # Exact Bridge 0.6 call contract: no config or pg_collection keywords.
        def provide(self, pre_process=None, post_process=None, vp_stage=None):
            assert self._pg_collection is groups
            calls.append("provide")
            return self

    provider = Provider()
    factory = _load_factory(import_autobridge=lambda: _fake_bridge(provider, []))

    def get_model(provide, model_type, *, wrap_with_ddp):
        assert not wrap_with_ddp
        assert build_args.use_lora is False
        # Match the MCore 0.19 provider call.
        return [provide(pre_process=True, post_process=True, config=object(), pg_collection=groups)]

    for name, attributes in {
        "megatron.core.enums": {"ModelType": SimpleNamespace(encoder_or_decoder=object())},
        "megatron.training.training": {"get_model": get_model},
        "slime.backends.megatron_utils.initialize": {"init": lambda args: None},
        "slime.backends.megatron_utils.model_provider": {"get_model_provider_func": factory},
    }.items():
        module = ModuleType(name)
        module.__dict__.update(attributes)
        monkeypatch.setitem(sys.modules, name, module)
    preflight.dist = SimpleNamespace(is_initialized=lambda: True, get_rank=lambda: 0)
    preflight.torch.cuda.device_count = lambda: 1
    preflight.torch.cuda.set_device = lambda _: None
    preflight.ensure_lora_target_modules_exist = lambda chunk, targets: calls.append("targets")
    monkeypatch.setattr(preflight, "_maybe_destroy_distributed", lambda: calls.append("destroy"))
    monkeypatch.setattr(preflight, "_load_convert_module", lambda: SimpleNamespace(get_args=lambda: build_args))
    monkeypatch.setenv("TT_BRIDGE060_RUNTIME", "1")  # Ambient state alone must not enable it.
    args = _args(tmp_path, bridge060_runtime=migrated)
    if migrated:
        preflight.maybe_run_lora_model_check(args, [], {})
        assert calls == ["finalize", "provide", "targets", "destroy"]
        assert build_args.train_env_vars["TT_BRIDGE060_RUNTIME"] == "1"
    else:
        with pytest.raises(TypeError, match="unexpected keyword argument 'config'"):
            preflight.maybe_run_lora_model_check(args, [], {})
        assert calls == ["finalize", "destroy"]
        assert not hasattr(build_args, "train_env_vars")


@pytest.mark.parametrize("runtime", [None, "0", "1"])
def test_run_sh_forwards_explicit_runtime_to_preflight(tmp_path, runtime):
    source = (ROOT / "run.sh").read_text()
    start = source.index('    if [ "${TT_BRIDGE060_RUNTIME:-0}" = "1" ]; then')
    stop = source.index('\n    if [ "${LORA_ENABLED:-False}"', start)
    env = {} if runtime is None else {"TT_BRIDGE060_RUNTIME": runtime}
    result = subprocess.run(
        ["/bin/bash", "-eu", "-c", "preflight_args=(preflight.py)\n" + source[start:stop]
         + '\nprintf "%s\\n" "${preflight_args[@]}"'],
        env=env, capture_output=True, text=True, check=True,
    )
    assert ("--bridge060-runtime" in result.stdout.splitlines()) is (runtime == "1")
