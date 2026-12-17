"""Bridge 0.6 runtime adapters, independent of model architecture.

The frozen actor environment selects the runtime; an ambient shell variable
must not silently migrate a legacy payload. Importing this module is CPU-only.
"""

import json


RUNTIME_KEY = "TT_BRIDGE060_RUNTIME"
TRAIN_ENV = {
    "BRIDGE060_IPC_PRIVATE_POOL": "1",
    "CUDA_DEVICE_MAX_CONNECTIONS": "1",
    "GOMAXPROCS": "2",
    "TORCHINDUCTOR_COMPILE_THREADS": "1",
    RUNTIME_KEY: "1",
}
TRAIN_ENV_JSON = json.dumps(TRAIN_ENV, sort_keys=True, separators=(",", ":"))
RUNTIME_PROVIDER_FIELDS = (
    "tensor_model_parallel_size", "pipeline_model_parallel_size",
    "context_parallel_size", "expert_model_parallel_size",
    "expert_tensor_parallel_size", "sequence_parallel", "seq_length",
    "params_dtype", "pipeline_dtype", "fp16", "bf16",
    "gradient_accumulation_fusion", "recompute_granularity",
    "recompute_method", "recompute_num_layers",
)
ATTENTION_PROVIDER_FIELDS = ("attention_backend", "attention_dropout", "hidden_dropout")


def enabled(args):
    return (getattr(args, "train_env_vars", None) or {}).get(RUNTIME_KEY) == "1"


def copy_provider_runtime(provider, args):
    """Copy launch/runtime fields only; HF owns every architecture field."""
    for name in RUNTIME_PROVIDER_FIELDS:
        value = getattr(args, name, None)
        if value is not None or (name.startswith("recompute_") and hasattr(args, name)):
            setattr(provider, name, value)
    copy_provider_attention(provider, args)


def copy_provider_attention(provider, args):
    """Bind launch policy without replacing unspecified HF/provider defaults."""
    backend = getattr(args, "attention_backend", None)
    if backend is not None:
        # MCore's parser returns AttnBackend; programmatic callers may provide
        # its CLI name. TransformerConfig must never receive a plain string.
        from megatron.core.transformer.enums import AttnBackend

        if isinstance(backend, str):
            try:
                backend = AttnBackend[backend]
            except KeyError as exc:
                raise ValueError(f"Unknown attention_backend: {backend!r}") from exc
        if not isinstance(backend, AttnBackend):
            raise TypeError("attention_backend must be an AttnBackend member or its name")
        provider.attention_backend = backend
    for name in ("attention_dropout", "hidden_dropout"):
        value = getattr(args, name, None)
        if value is not None:
            setattr(provider, name, value)


def bind_process_groups(provider, pg_collection):
    if pg_collection is None:
        raise RuntimeError("Bridge 0.6 requires MCore's ProcessGroupCollection")
    provider._pg_collection = pg_collection


def provide_with_process_groups(provider):
    def provide(pre_process=True, post_process=True, vp_stage=None, config=None, pg_collection=None):
        bind_process_groups(provider, pg_collection)
        kwargs = {"pre_process": pre_process, "post_process": post_process}
        if vp_stage is not None:
            kwargs["vp_stage"] = vp_stage
        return provider.provide(**kwargs)

    return provide
