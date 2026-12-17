"""Small per-rank measurements for native fixed-batch replay only.

CUDA synchronization is explicit at stage boundaries. Allocator peaks are not
whole-device peaks; boundary free/total readings and external sampling remain
separate. No hooks run for ordinary production generation/training.
"""
from contextlib import contextmanager, nullcontext
from functools import wraps
import json
import logging
import os
from pathlib import Path
import sys
import time

import torch

logger = logging.getLogger(__name__)


def last_attention_backend():
    """Read the last native TE selection, not a claim about every microbatch."""
    module = sys.modules.get(
        'transformer_engine.pytorch.attention.dot_product_attention.dot_product_attention')
    cache = getattr(module, '_attention_backends', {})
    return {key: str(cache[key]) for key in
            ('use_flash_attention', 'flash_attention_backend', 'use_fused_attention',
             'fused_attention_backend', 'use_unfused_attention') if key in cache}


def schedule_summary(iterators, counts):
    iterator = iterators[0]
    data = iterator.rollout_data
    lengths = data['total_lengths']
    packs = iterator.micro_batch_indices
    if packs is None:
        width = iterator.micro_batch_size
        packs = [list(range(i, min(i + width, len(lengths)))) for i in range(0, len(lengths), width)]
    return {'samples': len(lengths), 'total_tokens': sum(lengths),
            'sample_indices': data.get('sample_indices'), 'total_lengths': list(lengths),
            'updates': len(counts), 'microbatches_per_update': list(counts),
            'pack_sample_indices': packs, 'pack_tokens': [sum(lengths[i] for i in pack) for pack in packs]}


@contextmanager
def stage(args, name, *, rollout_id=None, iterators=None, counts=None):
    if not getattr(args, 'load_debug_rollout_data', None):
        yield
        return
    rank = torch.distributed.get_rank() if torch.distributed.is_initialized() else getattr(args, 'rank', -1)
    record = {'stage': name, 'rollout_id': rollout_id, 'rank': rank, 'pid': os.getpid(),
              'cuda_visible_devices': os.environ.get('CUDA_VISIBLE_DEVICES'), 'started_unix_s': time.time(),
              'train_tp': args.tensor_model_parallel_size, 'cp': args.context_parallel_size}
    if iterators is not None:
        record['schedule'] = schedule_summary(iterators, counts)
    pending = time.perf_counter()
    torch.cuda.synchronize()
    record['pending_cuda_wait_before_s'] = time.perf_counter() - pending
    record['free_bytes_before'], record['device_total_bytes'] = torch.cuda.mem_get_info()
    before = torch.cuda.memory_stats()
    torch.cuda.reset_peak_memory_stats()
    started = time.perf_counter()
    success = False
    try:
        trace = (torch.profiler.record_function(f"replay/{name}")
                 if getattr(args, 'use_pytorch_profiler', False) else nullcontext())
        with trace:
            yield
            torch.cuda.synchronize()
        success = True
    finally:
        record.update(elapsed_s=time.perf_counter() - started, status='complete' if success else 'failed',
                      ended_unix_s=time.time())
        # Best effort on a failing CUDA context; never hide the original OOM or
        # training exception with a secondary diagnostics error.
        try:
            after = torch.cuda.memory_stats()
            record['attention_backend_requested'] = str(getattr(args, 'attention_backend', None))
            record['last_attention_backend'] = last_attention_backend()
            record.update(torch_peak_allocated_bytes=torch.cuda.max_memory_allocated(),
                          torch_peak_reserved_bytes=torch.cuda.max_memory_reserved(),
                          free_bytes_after=torch.cuda.mem_get_info()[0],
                          allocation_retries=after.get('num_alloc_retries', 0)-before.get('num_alloc_retries', 0),
                          allocator_ooms=after.get('num_ooms', 0)-before.get('num_ooms', 0))
            directory = Path(args.save) / 'diagnostics/training_replay'
            directory.mkdir(parents=True, exist_ok=True)
            with (directory / f'rank{rank}.jsonl').open('a') as stream:
                stream.write(json.dumps(record, allow_nan=False) + '\n')
        except Exception:
            logger.exception('Failed to record native replay stage %s', name)
            if success:
                raise


def measured(function):
    @wraps(function)
    def wrapper(self, *args, **kwargs):
        with stage(self.args, function.__name__, rollout_id=getattr(self, '_replay_rollout_id', None)):
            return function(self, *args, **kwargs)
    return wrapper
