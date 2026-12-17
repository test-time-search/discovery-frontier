"""Native fixed-batch replay argv contracts, using the real shell compiler."""
import ast
import json
import os
from pathlib import Path

import pytest

from tools.tt_launch import core

ROOT = Path(__file__).resolve().parents[1]
REPLAY = '/scratch/fixed/batch-{rollout_id}.pt'


def build(monkeypatch, task='ahc058', overrides=None, **kwargs):
    monkeypatch.setattr(core, 'repository_revision', lambda root: 'a' * 40)
    config = ('configs/ahc/qwen3_8b/ahc058.yaml' if task == 'ahc058'
              else 'configs/erdos_min_overlap/qwen3_8b/erdos.yaml')
    return core.build_launch_artifacts(
        config=ROOT / config, method=ROOT / 'configs/methods/dft.yaml',
        purpose='full', run_label='repReplay',
        launch_run_id='00000000-0000-4000-8000-000000000001', run_timestamp_utc='20260912T1900Z',
        source_env={'USER': 'tester', 'PATH': os.environ['PATH'],
                    'LOAD_DEBUG_ROLLOUT_DATA': '/unrequested.pt', 'SAVE_INTERVAL': 'none'},
        overrides=overrides or {}, **kwargs)


@pytest.mark.parametrize('task', ['ahc058', 'erdos'])
@pytest.mark.parametrize('tp', ['1', '2'])
@pytest.mark.parametrize('horizon', ['1', '3'])
def test_fixed_batch_independent_budgets_and_explicit_no_save(monkeypatch, tmp_path, task, tp, horizon):
    spec, payload = build(monkeypatch, task, {
        'LOAD_DEBUG_ROLLOUT_DATA': REPLAY, 'NUM_ROLLOUT': horizon, 'SAVE_INTERVAL': 'none',
        'TENSOR_MODEL_PARALLEL_SIZE': tp, 'TT_TRAIN_MAX_TOKENS_PER_GPU': '40960',
        'TT_LOG_PROBS_MAX_TOKENS_PER_GPU': '32768'})
    argv, env = payload['train_argv'], payload['base_job_env']
    assert core._arg_values(argv, '--load-debug-rollout-data') == [REPLAY]
    assert core._arg_values(argv, '--num-rollout') == [horizon]
    assert core._arg_values(argv, '--max-tokens-per-gpu') == ['40960']
    assert core._arg_values(argv, '--log-probs-max-tokens-per-gpu') == ['32768']
    assert '--save-interval' not in argv and '--tt-checkpoint-enabled' not in argv
    assert '--debug-rollout-only' not in argv and '--use-tis' in argv
    assert '--tt-execution-evidence-v2-enabled' in argv
    assert env['IS_TRAINING'] == 'True' and env['SAVE_INTERVAL'] == 'none'
    assert spec['invariants']['num_rollout'] == int(horizon)
    assert spec['winning_sources']['NUM_ROLLOUT'] == 'cli_override'
    assert spec['winning_sources']['SAVE_INTERVAL'] == 'cli_override'
    # The builder is intentionally in-memory; persist its exact spec in the
    # isolated test directory for the real disk-backed validator.
    spec_path = tmp_path / 'spec.json'
    spec_path.write_text(json.dumps(spec))
    validated_payload = {**payload, 'spec_path': str(spec_path)}
    core._validate_spec(validated_payload)
    core._validate_payload_evidence(payload)


def test_formal_defaults_ignore_ambient_debug_and_save_values(monkeypatch):
    _, payload = build(monkeypatch)
    assert core._arg_values(payload['train_argv'], '--num-rollout') == ['50']
    assert core._arg_values(payload['train_argv'], '--save-interval') == ['5']
    assert '--tt-checkpoint-enabled' in payload['train_argv']
    assert '--load-debug-rollout-data' not in payload['train_argv']
    assert core._arg_values(payload['train_argv'], '--attention-backend') == ['auto']


def test_explicit_attention_trial_preserves_provider_binding(monkeypatch):
    spec, payload = build(monkeypatch, overrides={
        'LOAD_DEBUG_ROLLOUT_DATA': REPLAY, 'NUM_ROLLOUT': '1', 'SAVE_INTERVAL': 'none',
        'ATTENTION_BACKEND': 'auto'})
    assert core._arg_values(payload['train_argv'], '--attention-backend') == ['auto']
    assert spec['winning_sources']['ATTENTION_BACKEND'] == 'cli_override'


@pytest.mark.parametrize('strategy', ['selective', 'none'])
def test_replay_can_explicitly_clear_inherited_full_recompute(monkeypatch, strategy):
    spec, payload = build(monkeypatch, overrides={
        'LOAD_DEBUG_ROLLOUT_DATA': REPLAY, 'NUM_ROLLOUT': '1', 'SAVE_INTERVAL': 'none',
        'TT_RECOMPUTE_GRANULARITY': strategy,
        'TT_RECOMPUTE_METHOD': '', 'TT_RECOMPUTE_NUM_LAYERS': ''})
    argv = payload['train_argv']
    assert core._arg_values(argv, '--recompute-granularity') == (
        ['selective'] if strategy == 'selective' else [])
    assert '--recompute-method' not in argv and '--recompute-num-layers' not in argv
    for key in ['TT_RECOMPUTE_METHOD', 'TT_RECOMPUTE_NUM_LAYERS']:
        assert payload['base_job_env'][key] == ''
        assert spec['winning_sources'][key] == 'cli_override'


@pytest.mark.parametrize('key,value', [('TT_RECOMPUTE_METHOD', 'uniform'),
                                     ('TT_RECOMPUTE_NUM_LAYERS', '1')])
def test_replay_nonempty_full_policy_cannot_be_ignored(monkeypatch, key, value):
    overrides = {'TT_RECOMPUTE_GRANULARITY': 'selective',
                 'TT_RECOMPUTE_METHOD': '', 'TT_RECOMPUTE_NUM_LAYERS': ''}
    overrides[key] = value
    with pytest.raises(core.LaunchError, match='apply only to full'):
        build(monkeypatch, overrides=overrides)


@pytest.mark.parametrize('values,match', [
    ({'NUM_ROLLOUT': '1'}, 'CLI override'),
    ({'LOAD_DEBUG_ROLLOUT_DATA': REPLAY}, 'SAVE_INTERVAL=none'),
    ({'LOAD_DEBUG_ROLLOUT_DATA': REPLAY, 'SAVE_INTERVAL': 'none', 'NUM_ROLLOUT': '0'}, 'NUM_ROLLOUT'),
    ({'LOAD_DEBUG_ROLLOUT_DATA': REPLAY, 'SAVE_INTERVAL': 'none', 'NUM_ROLLOUT': '-1'}, 'NUM_ROLLOUT'),
    ({'LOAD_DEBUG_ROLLOUT_DATA': REPLAY, 'SAVE_INTERVAL': 'none', 'NUM_ROLLOUT': '1.5'}, 'NUM_ROLLOUT'),
    ({'SAVE_INTERVAL': '0'}, 'SAVE_INTERVAL'),
    ({'SAVE_INTERVAL': 'bad'}, 'SAVE_INTERVAL'),
    ({'REPORT_DEBUG_MEMORY_SNAPSHOTS': 'typo'}, 'REPORT_DEBUG_MEMORY_SNAPSHOTS'),
])
def test_invalid_values_do_not_reach_shell(monkeypatch, values, match):
    with pytest.raises(core.LaunchError, match=match):
        build(monkeypatch, overrides=values,
              compiler=lambda *a, **kw: pytest.fail('invalid values reached shell'))


def test_no_save_cannot_request_checkpoint_stop(monkeypatch):
    with pytest.raises(core.LaunchError, match='checkpoint-stop-after'):
        build(monkeypatch, overrides={'SAVE_INTERVAL': 'none'}, checkpoint_stop_after=1)


def test_native_debug_dump_and_memory_flags_are_not_actor_environment_options(monkeypatch):
    values = {'SAVE_DEBUG_ROLLOUT_DATA': '/dump/{rollout_id}.pt',
              'SAVE_DEBUG_TRAIN_DATA': '/train/{rollout_id}-{rank}.pt',
              'REPORT_DEBUG_MEMORY_SNAPSHOTS': 'True'}
    _, payload = build(monkeypatch, overrides=values)
    argv = payload['train_argv']
    assert core._arg_values(argv, '--save-debug-rollout-data') == [values['SAVE_DEBUG_ROLLOUT_DATA']]
    assert core._arg_values(argv, '--save-debug-train-data') == [values['SAVE_DEBUG_TRAIN_DATA']]
    assert argv.count('--report-debug-memory-snapshots') == 1
    assert not any(key in core._arg_values(argv, '--train-env-vars')[0] for key in values)


@pytest.mark.parametrize('flag', ['--load-debug-rollout-data', '--save-debug-rollout-data',
                                 '--save-debug-train-data', '--report-debug-memory-snapshots', '--save-interval'])
def test_resolved_debug_and_no_save_policy_rejects_argv_drift(monkeypatch, flag):
    _, payload = build(monkeypatch, overrides={
        'LOAD_DEBUG_ROLLOUT_DATA': REPLAY, 'SAVE_INTERVAL': 'none', 'NUM_ROLLOUT': '1'})
    drifted = payload['train_argv'] + [flag]
    if flag != '--report-debug-memory-snapshots':
        drifted.append('/changed' if flag != '--save-interval' else '1')
    with pytest.raises(core.LaunchError, match=flag):
        core._assert_canonical_argv(drifted, values=payload['base_job_env'])


def test_native_none_interval_disables_final_save_too():
    # Execute the real small native scheduler function on CPU. This is not a
    # mock of the final-rollout behavior that a large interval would still hit.
    source = ROOT / 'slime/utils/misc.py'
    node, = [n for n in ast.parse(source.read_text()).body
             if isinstance(n, ast.FunctionDef) and n.name == 'should_run_periodic_action']
    namespace = {}
    exec(compile(ast.Module(body=[node], type_ignores=[]), str(source), 'exec'), namespace)
    schedule = namespace['should_run_periodic_action']
    assert not schedule(0, None, num_rollout=1)
    assert schedule(0, 9999, num_rollout=1)


def test_native_profiler_controls_are_frozen_and_default_off(monkeypatch):
    _, plain = build(monkeypatch)
    assert '--use-pytorch-profiler' not in plain['train_argv']
    assert '--tensorboard-dir' not in plain['train_argv']
    _, payload = build(monkeypatch, overrides={
        'USE_PYTORCH_PROFILER': 'True', 'PROFILE_STEP_START': '0',
        'PROFILE_STEP_END': '1', 'PROFILE_RANKS': '0 2',
        'TENSORBOARD_DIR': '/traces/one', 'PYTORCH_PROFILER_COLLECT_SHAPES': 'True',
        'PYTORCH_PROFILER_COLLECT_CALLSTACK': 'True'})
    argv = payload['train_argv']
    for flag in ['--use-pytorch-profiler', '--pytorch-profiler-collect-shapes',
                 '--pytorch-profiler-collect-callstack']:
        assert argv.count(flag) == 1
    assert core._arg_values(argv, '--profile-step-start') == ['0']
    assert core._arg_values(argv, '--profile-step-end') == ['1']
    index = argv.index('--profile-ranks')
    assert argv[index+1:index+3] == ['0', '2']
    core._assert_canonical_argv(argv, values=payload['base_job_env'])
    drifted = argv.copy()
    drifted[index+2] = '3'
    with pytest.raises(core.LaunchError, match='profile-ranks'):
        core._assert_canonical_argv(drifted, values=payload['base_job_env'])


@pytest.mark.parametrize('values,match', [
    ({'USE_PYTORCH_PROFILER': 'yes'}, 'USE_PYTORCH_PROFILER'),
    ({'USE_PYTORCH_PROFILER': 'True'}, 'TENSORBOARD_DIR'),
    ({'PROFILE_STEP_START': '-1'}, 'PROFILE_STEP_START'),
    ({'PROFILE_STEP_START': '0', 'PROFILE_STEP_END': '0'}, 'PROFILE_STEP_END'),
    ({'PROFILE_STEP_START': '1.5'}, 'PROFILE_STEP_START'),
    ({'PROFILE_RANKS': '0 --other-flag'}, 'PROFILE_RANKS'),
    ({'PROFILE_RANKS': '0 0'}, 'PROFILE_RANKS'),
    ({'PYTORCH_PROFILER_COLLECT_SHAPES': 'yes'}, 'PYTORCH_PROFILER_COLLECT_SHAPES'),
])
def test_invalid_profiler_values_fail_before_compilation(monkeypatch, values, match):
    with pytest.raises(core.LaunchError, match=match):
        build(monkeypatch, overrides=values,
              compiler=lambda *a, **kw: pytest.fail('invalid profiler reached compiler'))
