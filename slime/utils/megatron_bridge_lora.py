from __future__ import annotations

import logging
import re
from argparse import Namespace
from contextlib import contextmanager

import torch.nn as nn

_BRIDGE_INSTALL_HINT = (
    "Use the Discovery Frontier training environment with Megatron Bridge 0.6.0. "
    "See environments/README.md for setup and verification."
)

DEFAULT_BRIDGE_LORA_DIM = 32
DEFAULT_BRIDGE_LORA_ALPHA = 16
DEFAULT_BRIDGE_LORA_DROPOUT = 0.0
DEFAULT_BRIDGE_LORA_TARGET_MODULES = (
    "linear_qkv",
    "linear_proj",
    "linear_fc1",
    "linear_fc2",
)

# Megatron Bridge wraps a target module as LoRALinear(to_wrap=<base>, adapter=ParallelLinearAdapter),
# so adapter parameters appear as "<target>.adapter.linear_in|linear_out.*" in named_parameters().
# The HF PEFT "lora_A"/"lora_B" spelling never occurs on the Megatron side.
_LORA_PARAM_NAME_RE = re.compile(r"(^|\.)adapter\.(linear_in|linear_out)(\.|$)")

logger = logging.getLogger(__name__)


@contextmanager
def _fixed_replay_adapter_initialization(model, args):
    """Use native full-matrix CPU init so replay LoRA starts do not depend on TP.

Only adapter construction is affected. Megatron initializes the same global
matrix and then shards it; get_model subsequently moves the model to CUDA.
The surrounding CPU RNG and normal production configuration are restored.
"""
    if not getattr(args, 'load_debug_rollout_data', None):
        yield
        return
    import torch

    configs = {id(module.config): module.config for module in model.modules()
               if hasattr(module, 'config') and hasattr(module.config, 'use_cpu_initialization')}
    if not configs:
        raise RuntimeError('Fixed replay LoRA requires a native model parallel config')
    saved = [(config, config.use_cpu_initialization) for config in configs.values()]
    try:
        for config, _ in saved:
            config.use_cpu_initialization = True
        with torch.random.fork_rng(devices=[]):
            # Seed the CPU generator only; do not mutate any CUDA RNG tracker.
            torch.random.default_generator.manual_seed(args.seed)
            logger.info('Fixed replay LoRA: native full-matrix CPU initialization seed=%s', args.seed)
            yield
    finally:
        for config, value in saved:
            config.use_cpu_initialization = value


def is_bridge_lora_enabled(args: Namespace) -> bool:
    return bool(getattr(args, "use_lora", False))


def resolve_lora_target_modules(args: Namespace) -> list[str]:
    target_modules = getattr(args, "lora_target_modules", None)
    if target_modules:
        return list(target_modules)
    return list(DEFAULT_BRIDGE_LORA_TARGET_MODULES)


def is_lora_param_name(name: str) -> bool:
    return bool(_LORA_PARAM_NAME_RE.search(name))


def _collect_leaf_module_names(model: nn.Module) -> list[str]:
    leaf_names: set[str] = set()
    for module_name, _ in model.named_modules():
        if not module_name:
            continue
        leaf_names.add(module_name.rsplit(".", 1)[-1])
    return sorted(leaf_names)


def ensure_lora_target_modules_exist(model: nn.Module, target_modules: list[str]) -> None:
    available_leaf_names = _collect_leaf_module_names(model)
    available_leaf_name_set = set(available_leaf_names)
    missing = [name for name in target_modules if name not in available_leaf_name_set]
    if not missing:
        return

    candidate_preview = [
        name
        for name in available_leaf_names
        if any(token in name for token in ("linear", "proj", "router", "expert", "embed", "output"))
    ]
    if not candidate_preview:
        candidate_preview = available_leaf_names
    preview = ", ".join(candidate_preview[:40])
    raise ValueError(
        "Bridge LoRA target modules were not found on the instantiated Megatron model. "
        f"Missing: {', '.join(missing)}. "
        f"Available leaf module names include: {preview}"
    )


def _ensure_bridge_core_compatibility(*, require_lora: bool) -> None:
    try:
        from megatron.bridge import AutoBridge  # noqa: F401
    except ImportError as exc:
        raise RuntimeError(f"Failed to import Megatron Bridge AutoBridge. {_BRIDGE_INSTALL_HINT}") from exc

    if require_lora:
        try:
            from megatron.bridge.peft.lora import LoRA  # noqa: F401
        except ImportError as exc:
            raise RuntimeError(f"Failed to import Megatron Bridge LoRA. {_BRIDGE_INSTALL_HINT}") from exc


def import_autobridge():
    _ensure_bridge_core_compatibility(require_lora=False)
    try:
        from megatron.bridge import AutoBridge
    except ImportError as exc:
        raise RuntimeError(f"Failed to import Megatron Bridge AutoBridge. {_BRIDGE_INSTALL_HINT}") from exc
    return AutoBridge


def validate_bridge_lora_args(args: Namespace) -> None:
    if getattr(args, "only_train_params_name_list", None) and getattr(args, "freeze_params_name_list", None):
        raise ValueError("You can only specify ONE of: --only-train-params-name-list, or --freeze-params-name-list.")

    if not is_bridge_lora_enabled(args):
        args.lora_target_modules = list(getattr(args, "lora_target_modules", None) or [])
        return

    if getattr(args, "megatron_to_hf_mode", None) != "bridge":
        raise ValueError("--use-lora requires --megatron-to-hf-mode bridge.")
    if getattr(args, "only_train_params_name_list", None):
        raise ValueError("--use-lora cannot be combined with --only-train-params-name-list.")
    if getattr(args, "freeze_params_name_list", None):
        raise ValueError("--use-lora cannot be combined with --freeze-params-name-list.")
    if not getattr(args, "enable_weights_backuper", True):
        raise ValueError("--use-lora cannot be combined with --disable-weights-backuper.")
    if getattr(args, "lora_dim", 0) <= 0:
        raise ValueError("--lora-dim must be > 0.")
    if getattr(args, "lora_alpha", 0) <= 0:
        raise ValueError("--lora-alpha must be > 0.")
    if getattr(args, "lora_dropout", 0.0) < 0 or getattr(args, "lora_dropout", 0.0) >= 1:
        raise ValueError("--lora-dropout must be in [0, 1).")
    if not getattr(args, "lora_target_modules", None):
        args.lora_target_modules = list(DEFAULT_BRIDGE_LORA_TARGET_MODULES)


def apply_bridge_lora_to_model(model: nn.Module, args: Namespace) -> nn.Module:
    """Apply official Megatron Bridge LoRA transforms before DDP wrapping."""
    if not is_bridge_lora_enabled(args):
        return model

    try:
        _ensure_bridge_core_compatibility(require_lora=True)
        from megatron.bridge.peft.lora import LoRA
    except ImportError as exc:
        raise RuntimeError(f"Failed to import Megatron Bridge LoRA. {_BRIDGE_INSTALL_HINT}") from exc

    target_modules = resolve_lora_target_modules(args)
    ensure_lora_target_modules_exist(model, target_modules)

    lora = LoRA(
        target_modules=target_modules,
        dim=args.lora_dim,
        alpha=args.lora_alpha,
        dropout=args.lora_dropout,
    )
    with _fixed_replay_adapter_initialization(model, args):
        transformed = lora(model, training=True)
    if (
        getattr(args, "custom_model_provider_path", None)
        == "tools.qwen38_27b_bridge.qwen38_27b_bridge_model_provider"
        and {"in_proj", "out_proj"}.intersection(target_modules)
    ):
        from slime.utils.qwen38_gdn_lora import configure_gdn_lora

        configure_gdn_lora(transformed, target_modules)
    logger.info(
        "Applied official Megatron Bridge LoRA: dim=%s alpha=%s dropout=%s targets=%s",
        args.lora_dim,
        args.lora_alpha,
        args.lora_dropout,
        ",".join(target_modules),
    )
    return transformed
