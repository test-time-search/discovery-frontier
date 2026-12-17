# Modified from the version distributed with ThetaEvolve for Discovery Frontier.
import logging

from megatron.training.arguments import parse_args, validate_args as _native_validate_args

try:
    from megatron.core.tokenizers.utils.build_tokenizer import vocab_size_with_padding as _vocab_size_with_padding
except ImportError:
    from megatron.training.tokenizer.tokenizer import _vocab_size_with_padding

__all__ = ["validate_args", "parse_args", "set_default_megatron_args"]

logger = logging.getLogger(__name__)


def validate_args(args, *positional, **kwargs):
    """Keep a diagnostics directory without enabling native checkpoint saving.

Slime uses args.save for diagnostic output too. A None save_interval disables
all Slime periodic/final saves, while Megatron treats any save path as a request
to save checkpoints. Present the actual no-checkpoint intent to its validator,
then restore the diagnostics path, retaining every other validation/mutation.
"""
    if args.save is None or args.save_interval is not None:
        return _native_validate_args(args, *positional, **kwargs)
    controls = ('save_retain_interval', 'save_params_interval', 'tt_checkpoint_stop_after')
    if (any(getattr(args, name, None) is not None for name in controls)
            or getattr(args, 'tt_checkpoint_enabled', False)):
        raise ValueError('Checkpoint save controls require a positive save_interval')
    diagnostics_path = args.save
    args.save = None
    try:
        result = _native_validate_args(args, *positional, **kwargs)
        logger.info('Checkpoint saving disabled; retaining %s for diagnostics only', diagnostics_path)
        return result
    finally:
        args.save = diagnostics_path


def set_default_megatron_args(args):
    # always use zero optimizer
    args.use_distributed_optimizer = True
    # TODO: maybe change this after megatron has good fp8 support
    args.bf16 = not args.fp16
    # placeholders
    if args.seq_length is None:
        args.seq_length = 4096
    args.max_position_embeddings = args.seq_length
    # TODO: revisit this when megatron(dev) have solved the optimizer-cpu-offload ckpt saving bug
    args.dist_ckpt_save_pre_mcore_014 = True
    # compatible for megatron
    if hasattr(args, "rope_type") and args.rope_type is None:
        args.rope_type = "yarn" if args.multi_latent_attention else "rope"

    if args.vocab_size and not args.padded_vocab_size:
        args.padded_vocab_size = _vocab_size_with_padding(args.vocab_size, args)

    if not args.tokenizer_model and not args.tokenizer_type:
        logger.info("--tokenizer-model not set, use --hf-checkpoint as tokenizer model.")
        args.tokenizer_model = args.hf_checkpoint
        args.tokenizer_type = "HuggingFaceTokenizer"
    return args
