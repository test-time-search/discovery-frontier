"""Native profiler wiring, plus a real CPU trace; not GPU timing evidence."""
import gzip
import json
from types import SimpleNamespace

import pytest
import torch

from slime.utils import profile_utils as prof


def arguments(**overrides):
    return SimpleNamespace(**{
        'use_pytorch_profiler': True, 'profile_ranks': [0],
        'profile_target': ['train_overall'], 'profile_step_start': 0,
        'profile_step_end': 1, 'tensorboard_dir': '/unused',
        'record_memory_history': False, **overrides})


def test_disabled_profiler_never_queries_rank(monkeypatch):
    monkeypatch.setattr(torch.distributed, 'get_rank', lambda: pytest.fail('rank queried'))
    recorder = prof.TrainProfiler(arguments(use_pytorch_profiler=False))
    assert recorder._torch_profiler_overall is None
    assert list(recorder.iterate_train_actor([1, 2])) == [1, 2]


def test_unselected_rank_does_not_construct_profiler(monkeypatch):
    monkeypatch.setattr(torch.distributed, 'get_rank', lambda: 1)
    monkeypatch.setattr(torch.profiler, 'profile', lambda **kw: pytest.fail('profiler constructed'))
    recorder = prof.TrainProfiler(arguments())
    assert recorder._torch_profiler_overall is None
    assert list(recorder.iterate_train_log_probs([1, 2])) == [1, 2]


@pytest.mark.parametrize('heavy', [False, True])
def test_native_collection_flags_are_respected(monkeypatch, heavy):
    monkeypatch.setattr(torch.distributed, 'get_rank', lambda: 0)
    monkeypatch.setattr(torch.profiler, 'profile', lambda **kwargs: kwargs)
    settings = prof._create_torch_profiler(arguments(
        pytorch_profiler_collect_shapes=heavy,
        pytorch_profiler_collect_callstack=heavy,
        record_memory_history=heavy), 'train_overall')
    for key in ['record_shapes', 'with_stack', 'profile_memory', 'with_flops']:
        assert settings[key] is heavy


def test_real_cpu_trace_has_stage_label_and_rank_specific_file(tmp_path, monkeypatch):
    monkeypatch.setattr(torch.distributed, 'get_rank', lambda: 0)
    recorder = prof.TrainProfiler(arguments(tensorboard_dir=str(tmp_path)))
    try:
        recorder.on_init_end()
        with torch.profiler.record_function('replay/ref_log_probs'):
            torch.ones(4, 4).mm(torch.ones(4, 4))
        recorder.step(0)
    finally:
        recorder._torch_profiler_overall.stop()
    path, = tmp_path.glob('train_overall_rank_0.*.pt.trace.json.gz')
    with gzip.open(path, 'rt') as stream:
        trace = json.load(stream)
    assert any(event.get('name') == 'replay/ref_log_probs' for event in trace['traceEvents'])
