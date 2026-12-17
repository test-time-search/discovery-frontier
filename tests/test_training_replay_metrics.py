"""Real metrics control/file code with fake CUDA counters, not a GPU simulation."""
import json
from types import SimpleNamespace

import pytest

from slime.utils import training_replay_metrics as metrics


def test_attention_snapshot_reads_cache_without_importing_or_changing_backend(monkeypatch):
    cache = {'use_fused_attention': True, 'use_flash_attention': False,
             'fused_attention_backend': 1, 'attention_params': object()}
    module = SimpleNamespace(_attention_backends=cache)
    monkeypatch.setitem(metrics.sys.modules,
        'transformer_engine.pytorch.attention.dot_product_attention.dot_product_attention', module)
    assert metrics.last_attention_backend() == {
        'use_fused_attention': 'True', 'use_flash_attention': 'False', 'fused_attention_backend': '1'}
    assert module._attention_backends is cache and cache['use_fused_attention'] is True


def test_formal_training_does_not_touch_cuda_or_files(monkeypatch):
    monkeypatch.setattr(metrics.torch.cuda, 'synchronize', lambda: pytest.fail('unexpected CUDA operation'))
    with metrics.stage(SimpleNamespace(load_debug_rollout_data=None), 'actor_train'):
        pass


def test_schedule_records_actual_order_without_consuming_iterator():
    iterator = SimpleNamespace(rollout_data={'total_lengths': [10, 20, 30], 'sample_indices': [7, 5, 9]},
                               micro_batch_indices=[[2], [1, 0]], offset=0)
    before = iterator.micro_batch_indices.copy()
    result = metrics.schedule_summary([iterator], [2])
    assert result['pack_tokens'] == [30, 30] and result['microbatches_per_update'] == [2]
    assert result['sample_indices'] == [7, 5, 9]
    assert iterator.offset == 0 and iterator.micro_batch_indices == before


@pytest.fixture
def cuda_counters(monkeypatch):
    calls = []
    monkeypatch.setattr(metrics.torch.distributed, 'is_initialized', lambda: True)
    monkeypatch.setattr(metrics.torch.distributed, 'get_rank', lambda: 3)
    monkeypatch.setattr(metrics.torch.cuda, 'synchronize', lambda: calls.append('sync'))
    monkeypatch.setattr(metrics.torch.cuda, 'reset_peak_memory_stats', lambda: calls.append('reset'))
    monkeypatch.setattr(metrics.torch.cuda, 'mem_get_info', lambda: (100, 1000))
    monkeypatch.setattr(metrics.torch.cuda, 'max_memory_allocated', lambda: 600)
    monkeypatch.setattr(metrics.torch.cuda, 'max_memory_reserved', lambda: 700)
    monkeypatch.setattr(metrics.torch.cuda, 'memory_stats', lambda: {'num_alloc_retries': 2, 'num_ooms': 0})
    return calls


@pytest.mark.parametrize('fail', [False, True])
def test_per_rank_phase_counters_and_original_error_survive(tmp_path, cuda_counters, fail):
    args = SimpleNamespace(load_debug_rollout_data='/batch.pt', save=tmp_path,
                           tensor_model_parallel_size=2, context_parallel_size=1)
    def run():
        with metrics.stage(args, 'actor_train', rollout_id=0):
            if fail:
                raise ValueError('original')
    if fail:
        with pytest.raises(ValueError, match='original'):
            run()
    else:
        run()
    record = json.loads((tmp_path / 'diagnostics/training_replay/rank3.jsonl').read_text())
    assert record['status'] == ('failed' if fail else 'complete')
    assert record['torch_peak_allocated_bytes'] == 600
    assert record['torch_peak_reserved_bytes'] == 700
    assert record['allocation_retries'] == 0
    assert record['free_bytes_before'] == record['free_bytes_after'] == 100
    assert cuda_counters == (['sync', 'reset'] if fail else ['sync', 'reset', 'sync'])


def test_phase_trace_marker_only_when_explicitly_profiled(tmp_path, cuda_counters, monkeypatch):
    from contextlib import contextmanager
    markers = []
    @contextmanager
    def mark(name):
        markers.append(name)
        yield
    monkeypatch.setattr(metrics.torch.profiler, 'record_function', mark)
    args = SimpleNamespace(load_debug_rollout_data='/batch.pt', save=tmp_path,
                           tensor_model_parallel_size=1, context_parallel_size=1)
    with metrics.stage(args, 'log_probs', rollout_id=0):
        pass
    assert markers == []
    args.use_pytorch_profiler = True
    with metrics.stage(args, 'actor_train', rollout_id=0):
        pass
    assert markers == ['replay/actor_train']
