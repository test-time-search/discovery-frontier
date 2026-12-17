"""Inference-only native launch: finite horizon without changing formal YAML."""
import json
import os
from pathlib import Path

import pytest

from test_fixed_training_replay_launch import build
from tools.tt_launch import core


@pytest.mark.parametrize('fraction', ['0.85', '0.90'])
def test_tp8_single_native_rollout_and_no_training_checkpoint(monkeypatch, tmp_path, fraction):
    spec, payload = build(monkeypatch, overrides={
        'IS_TRAINING': 'False', 'NUM_ROLLOUT': '1', 'SAVE_INTERVAL': 'none',
        'TENSOR_MODEL_PARALLEL_SIZE': '1', 'ROLLOUT_NUM_GPUS_PER_ENGINE': '8',
        'TT_SGLANG_SERVER_CONCURRENCY': '512', 'TT_SGLANG_MEM_FRACTION_STATIC': fraction,
        'TT_SGLANG_ROUTER_POLICY': 'round_robin'})
    argv, env = payload['train_argv'], payload['base_job_env']
    assert '--debug-rollout-only' in argv
    assert '--tt-checkpoint-enabled' not in argv and '--save-interval' not in argv
    assert '--load-debug-rollout-data' not in argv and '--debug-train-only' not in argv
    expected = {'--num-rollout':'1', '--rollout-num-gpus-per-engine':'8',
        '--actor-num-nodes':'1', '--actor-num-gpus-per-node':'8',
        '--sglang-server-concurrency':'512', '--sglang-mem-fraction-static':fraction,
        '--evolving-gym-max-concurrent-evals':'100', '--tt-context-window':'32768',
        '--tt-context-buffer':'50', '--tt-phase1-max-tokens':'25000',
        '--rollout-max-response-len':'32768', '--num-attention-heads':'32', '--num-query-groups':'8'}
    for flag,value in expected.items(): assert core._arg_values(argv,flag)==[value],flag
    assert env['IS_TRAINING']=='False' and spec['winning_sources']['NUM_ROLLOUT']=='cli_override'
    core._assert_canonical_argv(argv, values=env)
    core._validate_payload_evidence(payload)
    path=tmp_path/'spec.json';path.write_text(json.dumps(spec))
    core._validate_spec({**payload,'spec_path':str(path)})


@pytest.mark.parametrize('horizon', ['1','3'])
def test_inference_horizon_is_not_a_hardcoded_single_step(monkeypatch,horizon):
    _,p=build(monkeypatch,overrides={'IS_TRAINING':'False','NUM_ROLLOUT':horizon,'SAVE_INTERVAL':'none'})
    assert core._arg_values(p['train_argv'],'--num-rollout')==[horizon]


@pytest.mark.parametrize('overrides', [
    {'IS_TRAINING':'typo'}, {'IS_TRAINING':'false'},
    {'IS_TRAINING':'False','NUM_ROLLOUT':'0'}, {'IS_TRAINING':'False','NUM_ROLLOUT':'1.5'},
])
def test_invalid_inference_settings_fail_before_shell(monkeypatch,overrides):
    with pytest.raises(core.LaunchError):
        build(monkeypatch,overrides=overrides,compiler=lambda *a,**kw:pytest.fail('invalid settings reached shell'))


def test_ordinary_training_defaults_are_unchanged(monkeypatch):
    _,p=build(monkeypatch)
    assert p['base_job_env']['IS_TRAINING']=='True'
    assert '--debug-rollout-only' not in p['train_argv']
    assert core._arg_values(p['train_argv'],'--num-rollout')==['50']
    assert core._arg_values(p['train_argv'],'--save-interval')==['5']


def test_two_tp8_points_change_only_memory_fraction(monkeypatch):
    common={'IS_TRAINING':'False','NUM_ROLLOUT':'1','SAVE_INTERVAL':'none',
        'TENSOR_MODEL_PARALLEL_SIZE':'1','ROLLOUT_NUM_GPUS_PER_ENGINE':'8',
        'TT_SGLANG_SERVER_CONCURRENCY':'512','TT_SGLANG_ROUTER_POLICY':'round_robin'}
    _,a=build(monkeypatch,overrides={**common,'TT_SGLANG_MEM_FRACTION_STATIC':'0.85'})
    _,b=build(monkeypatch,overrides={**common,'TT_SGLANG_MEM_FRACTION_STATIC':'0.90'})
    av,bv=a['train_argv'],b['train_argv']
    assert len(av)==len(bv)
    differences=[i for i,(left,right) in enumerate(zip(av,bv)) if left!=right]
    assert differences==[av.index('--sglang-mem-fraction-static')+1]
    assert '--sglang-disable-cuda-graph' not in av


@pytest.mark.parametrize("model", ["qwen3_8b", "qwen38_27b"])
@pytest.mark.parametrize("training", [True, False])
def test_formal_gpu_launch_allows_search_checkpoints(monkeypatch, model, training):
    root = Path(__file__).resolve().parents[1]
    monkeypatch.setattr(core, "repository_revision", lambda _: "a" * 40)
    _, payload = core.build_launch_artifacts(
        config=root / f"configs/gpu_mode/{model}/trimul.yaml",
        method=root / "configs/methods/lc_dft.yaml",
        purpose="full", run_label="repA", checkpoint_stop_after=25,
        source_env={"USER": "tester", "PATH": os.environ["PATH"]},
        overrides={"IS_TRAINING": str(training), "SAVE_INTERVAL": "5"},
    )
    argv = payload["train_argv"]
    assert ("--debug-rollout-only" in argv) is not training
    assert "--tt-gpu-phased-verifier" in argv
    assert "--tt-checkpoint-enabled" in argv
    assert core._arg_values(argv, "--num-rollout") == ["50"]
    assert core._arg_values(argv, "--tt-checkpoint-stop-after") == ["25"]
