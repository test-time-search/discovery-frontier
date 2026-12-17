"""Current LC allocation with PUCT quality; CPU-only formal-chain acceptance."""
from __future__ import annotations

import json
import math
import os
from dataclasses import replace
from pathlib import Path

import pytest
import test_tt_execution_evidence_v2_runtime as runtime
import test_tt_canonical_dft as dft_tests
from tools.tt_launch import core
from openevolve.evolving_gym.parent_selection.allocation import allocate_top_k, build_allocation_candidates
from openevolve.evolving_gym.parent_selection.contracts import CandidateSnapshot
from openevolve.evolving_gym.parent_selection.quality.dft import QualityCandidate
from openevolve.evolving_gym.parent_selection.quality.puct import (
    PUCT_QUALITY_TRANSFORMS, normalize_puct_scores, puct_quality,
)
from openevolve.evolving_gym.parent_selection.lambda_policy import LambdaContext, parse_lambda_policy, resolve_lambda

ROOT = Path(__file__).resolve().parents[1]
METHOD = ROOT / 'configs/methods/lc_puct_minmax.yaml'
RANK_METHOD = ROOT / 'configs/methods/lc_puct_rank.yaml'
POLICY = '{"type":"reverse_centered_sigmoid_v1"}'


def make_sampler(tmp_path, *, count=3, values=None, **kwargs):
    if values is None:
        values = list(range(1, count + 1))
    else:
        count = len(values)
    cfg = runtime.TTSamplerConfig(
        file_path=str(tmp_path / 'sampler.json'), parent_selector='lc_puct',
        allocation_type='max', allocation_lambda_policy=POLICY,
        total_rollouts=50, topk_children=100, max_buffer_size=100, batch_size=count, **kwargs,
    )
    sampler = runtime.TTStateSampler(cfg)
    sampler.add_initial_states([runtime._initial_state(f's{i}', float(value)) for i, value in enumerate(values)], save=False)
    return sampler


def sample(sampler, rollout=0, k=2):
    return sampler.sample_batch_with_context(
        k, lineage_blocking=True, parent_selector='lc_puct',
        execution_context=dft_tests._audit_context(rollout, r=2, k=k),
    )


@pytest.mark.parametrize('scores,expected', [
    ([10., 9.9, 0.], [1., .99, 0.]),
    ([-4., -3., -2.], [0., .5, 1.]),
    ([5., 5., 1.], [1., 1., 0.]),
    ([0., 0., 0.], [1., 1., 1.]),
    ([-2., -2.], [1., 1.]),
    ([8.], [1.]),
    ([], []),
    ([-1e308, 0., 1e308], [0., .5, 1.]),
    ([0., 1e-300, 2e-300], [0., .5, 1.]),
    ([1., math.nextafter(1., 2.)], [0., 1.]),
])
def test_minmax_boundaries(scores, expected):
    actual = normalize_puct_scores(scores)
    assert actual == pytest.approx(expected)
    assert all(0 <= value <= 1 for value in actual)


@pytest.mark.parametrize('invalid', [math.inf, -math.inf, math.nan])
def test_minmax_rejects_nonfinite_scores(invalid):
    with pytest.raises(ValueError, match='finite'):
        normalize_puct_scores([1., invalid])


def test_minmax_preserves_gaps_and_positive_affine_invariance():
    scores = [0., 9.9, 10., 5.]
    expected = [0., .99, 1., .5]
    assert normalize_puct_scores(scores) == pytest.approx(expected)
    assert normalize_puct_scores([7 * score - 13 for score in scores]) == pytest.approx(expected)


@pytest.mark.parametrize('scores,expected', [
    ([10., 9.9, 0.], [1., 2/3, 1/3]),
    ([5., 5., 1.], [1., 2/3, 1/3]),
    ([0., 0., 0.], [1., 2/3, 1/3]),
    ([1., 5., 5.], [1/3, 1., 2/3]),
    ([8.], [1.]), ([], []),
])
def test_rank_preserves_ordinal_positive_floor_and_stable_ties(scores, expected):
    assert normalize_puct_scores(scores, 'rank') == pytest.approx(expected)
    with pytest.raises(ValueError, match='normalization'):
        normalize_puct_scores(scores, 'unknown')


def test_minmax_quality_and_shared_allocation():
    snapshots = tuple(CandidateSnapshot(sid, i, 3-i, 2, path) for i, (sid, path) in enumerate([
        ('a1', ('root', 'a', 'a1')), ('a2', ('root', 'a', 'a2')),
        ('b1', ('root', 'b', 'b1')), ('b2', ('root', 'b', 'b2')),
    ]))
    qualities = puct_quality(snapshots, {'b2': 0., 'a2': 9.9, 'a1': 10., 'b1': 8.})
    assert [q.quality_score for q in qualities] == [1, .99, .8, 0]
    assert puct_quality(snapshots[:1], {'a1': 10.})[0].quality_score == 1
    assert puct_quality((), {}) == ()
    with pytest.raises(ValueError, match='complete candidate source'):
        puct_quality(snapshots, {'a1': 10.})
    dft = tuple(QualityCandidate(
        candidate=q.candidate, value_is_finite=True, finite_value=q.value_sort_key,
        value_sort_key=q.value_sort_key, parent_prior=q.parent_prior,
        parent_prior_source='state_value', parent_prior_fallback_used=False,
        q_dft=q.quality_score, quality_branch='observed_reuse', frontier_prior_reason=None,
        exact_evidence_count=1, exact_tail_mean=q.quality_score,
    ) for q in qualities)
    puct_inputs = build_allocation_candidates(qualities, initial_state_ids=('root',))
    dft_inputs = build_allocation_candidates(dft, initial_state_ids=('root',))
    for lam in (0, .4, 1):
        assert allocate_top_k(puct_inputs, k=2, allocation_type='max', lc_lambda=lam) == allocate_top_k(dft_inputs, k=2, allocation_type='max', lc_lambda=lam)
    selected, _ = allocate_top_k(puct_inputs, k=2, allocation_type='max', lc_lambda=1)
    assert selected == ('a1', 'b1')
    selected, _ = allocate_top_k(puct_inputs, k=4, allocation_type='max', lc_lambda=1)
    assert set(selected) == {'a1', 'a2', 'b1', 'b2'}  # Zero quality is not an eligibility filter.

    tied = puct_quality(snapshots, dict.fromkeys(['a1', 'a2', 'b1', 'b2'], 5.))
    tied_inputs = build_allocation_candidates(tied, initial_state_ids=('root',))
    selected, _ = allocate_top_k(tied_inputs, k=2, allocation_type='max', lc_lambda=1)
    assert selected == ('a1', 'b1')  # All-equal quality still permits lineage coverage.


@pytest.mark.parametrize('normalization', ['rank', 'minmax'])
def test_runtime_full_pool_and_no_lineage_blocking(tmp_path, normalization):
    sampler = make_sampler(tmp_path, count=70, puct_normalization=normalization)
    chosen, audit = sample(sampler, k=8)
    assert len(chosen) == 8
    assert len(audit['candidate_snapshots']) == 70
    assert len(audit['allocation_steps']) == sum(70-i for i in range(8))
    rows = audit['candidate_snapshots']
    expected = [(70-i)/70 if normalization == 'rank' else (69-i)/69 for i in range(70)]
    assert [row['quality_score'] for row in rows] == pytest.approx(expected)
    assert audit['strategy_attestation']['quality_transform'] == PUCT_QUALITY_TRANSFORMS[normalization]
    assert audit['strategy_attestation']['lineage_policy'] == 'none'
    assert audit['strategy_attestation']['candidate_pool_policy'] == 'full_source'
    assert all(row['allocation_features'] for row in rows)


@pytest.mark.parametrize('normalization', ['rank', 'minmax'])
def test_ties_reuse_puct_order_and_snapshot_restores_global_schedule(tmp_path, normalization):
    sampler = make_sampler(tmp_path / 'before', puct_c=0, puct_normalization=normalization)
    for state in sampler._states:
        state.value = state.raw_score = 1
    _, audit = sample(sampler, rollout=24)
    assert [r['state_id'] for r in audit['candidate_snapshots']] == ['s0', 's1', 's2']
    assert [r['quality_score'] for r in audit['candidate_snapshots']] == (
        [1., 2/3, 1/3] if normalization == 'rank' else [1., 1., 1.])
    assert [r['quality_tie_group_size'] for r in audit['candidate_snapshots']] == (
        [1, 1, 1] if normalization == 'rank' else [3, 3, 3])
    sampler._n = {'s0': 3, 's1': 2}
    sampler._m = {'s0': 4., 's1': 2.}
    sampler._T = 5
    checkpoint = tmp_path / 'checkpoint.json'
    sampler.save_resume_snapshot(str(checkpoint))
    restored = runtime.TTStateSampler(replace(sampler.cfg, file_path=str(tmp_path/'restored.json')), resume_snapshot_path=str(checkpoint))
    assert (restored._n, restored._m, restored._T) == (sampler._n, sampler._m, sampler._T)
    direct, expected = sample(sampler, rollout=25)
    resumed, observed = sample(restored, rollout=25)
    assert [s.id for s in direct] == [s.id for s in resumed]
    assert observed == expected
    resolution = resolve_lambda(parse_lambda_policy(json.loads(POLICY)), LambdaContext(25, 50))
    assert observed['strategy_attestation']['lambda_total_rollouts'] == 50
    assert observed['strategy_attestation']['effective_lambda'] == resolution.value
    opposite = 'minmax' if normalization == 'rank' else 'rank'
    with pytest.raises(ValueError, match='selector configuration'):
        runtime.TTStateSampler(replace(sampler.cfg, puct_normalization=opposite),
                                resume_snapshot_path=str(checkpoint))


def make_gym(tmp_path, *, values=None, puct_c=1., normalization='minmax', begin=True):
    gym = runtime._make_gym(tmp_path, label='lc-puct', allocation_type='ranked_topk', evidence_enabled=True)
    gym._tt_sampler = make_sampler(tmp_path/'lc-puct-runtime', values=values, puct_c=puct_c,
                                   puct_normalization=normalization)
    gym.tt_parent_selector = 'lc_puct'
    gym.tt_puct_c = puct_c
    gym.tt_allocation_type = 'max'
    gym.tt_allocation_lambda_policy_json = POLICY
    gym.tt_total_rollouts = 50
    if begin:
        runtime._begin(gym, tmp_path/'evidence', 0, 'lc-puct-attempt')
    return gym


def build_evidence(tmp_path, *, values=None, puct_c=1., normalization='minmax'):
    gym = make_gym(tmp_path, values=values, puct_c=puct_c, normalization=normalization)
    selected = runtime.SingleTaskEvolvingGym._sample_tt_states(gym, 2, lineage_blocking=True)
    runtime._record_children(gym, selected, rollout_id=0, children_per_parent=2)
    session = gym._tt_execution_evidence_v2
    root = Path(session.artifact_root)
    for child_id in session._child_attempt_ids:
        session.record_child_disposition(child_attempt_id=child_id, entered_train_batch=True,
            train_reward_values={'train_reward': 1.}, train_reward_source_key='reward',
            response='', response_length=0, response_cap_truncated=False, operational={}, sampler_update={})
    runtime.SingleTaskEvolvingGym.flush_tt_sampler_execution(gym, 0)
    return root


@pytest.mark.parametrize('values,puct_c,expected,ties', [
    ([1., 2., 3.], 1., [1., .5, 0.], [1, 1, 1]),
    ([0., 9.9, 10.], 0., [1., .99, 0.], [1, 1, 1]),
    ([0., 9.9, 10.], 1., [1., .8675, 0.], [1, 1, 1]),
    ([0., 10., 10.], 0., [1., 1., 0.], [2, 2, 1]),
    ([0., 0., 0.], 0., [1., 1., 1.], [3, 3, 3]),
])
@pytest.mark.parametrize('normalization', ['rank', 'minmax'])
def test_formal_gym_writes_and_reads_evidence(tmp_path, values, puct_c, expected, ties, normalization):
    root = build_evidence(tmp_path, values=values, puct_c=puct_c, normalization=normalization)
    if normalization == 'rank':
        expected, ties = [1., 2/3, 1/3], [1, 1, 1]
    from tools.tt_canonical_selector.evidence import load_observed_attempt
    attempt = load_observed_attempt(root)
    assert attempt.manifest['parent_selector'] == 'lc_puct'
    assert attempt.manifest['effective_lambda'] == 1
    assert len(attempt.allocation_slot_trace) == 5
    assert [r['quality_score'] for r in attempt.candidates] == pytest.approx(expected)
    assert [r['quality_tie_group_size'] for r in attempt.candidates] == ties
    assert attempt.manifest['quality_transform'] == PUCT_QUALITY_TRANSFORMS[normalization]
    from tools.tt_canonical_selector.search_tree_model import method_identity
    assert method_identity(attempt.manifest) == 'LC-PUCT'
    from tools.tt_canonical_selector.search_tree import build_bundle
    bundle, _ = build_bundle([('LC-PUCT', root)], direction='maximize')
    assert bundle['runs'][0]['method'] == 'LC-PUCT'
    assert bundle['runs'][0]['rollouts'][0]['puct_decisions'] == []


@pytest.mark.parametrize('tamper', ['rank_quality', 'tie_count', 'puct_score'])
def test_evidence_reader_rejects_incorrect_minmax_evidence(tmp_path, monkeypatch, tamper):
    root = build_evidence(tmp_path, values=[0., 9.9, 10.], puct_c=0.)
    reader = runtime.ExecutionEvidenceReader(root)
    candidates = list(reader.iter_candidate_snapshots())
    if tamper == 'rank_quality':
        candidates = [replace(row, quality_score=(3-i)/3) for i, row in enumerate(candidates)]
        match = 'minmax quality'
    elif tamper == 'tie_count':
        candidates[0] = replace(candidates[0], quality_tie_group_size=2)
        match = 'minmax quality'
    else:
        first = candidates[0]
        attestation = first.attestations[0]
        payload = dict(attestation.payload)
        payload['puct_score'] += 1
        candidates[0] = replace(first, attestations=(replace(attestation, payload=payload),))
        match = 'score decomposition'
    monkeypatch.setattr(reader, 'iter_candidate_snapshots', lambda: iter(candidates))
    with pytest.raises(runtime.EvidenceContractError, match=match):
        reader.validate_semantics()


def test_evidence_writer_rejects_rank_quality(tmp_path, monkeypatch, caplog):
    original = runtime.TTStateSampler._select_lc_puct_locked

    def wrong_quality(sampler, **kwargs):
        chosen, snapshot = original(sampler, **kwargs)
        rows = snapshot['candidate_snapshots']
        for index, row in enumerate(rows):
            row['quality_score'] = (len(rows) - index) / len(rows)
        return chosen, snapshot

    monkeypatch.setattr(runtime.TTStateSampler, '_select_lc_puct_locked', wrong_quality)
    gym = make_gym(tmp_path)
    selected = runtime.SingleTaskEvolvingGym._sample_tt_states(gym, 2, lineage_blocking=True)
    assert len(selected) == 2
    assert gym._tt_execution_evidence_v2 is None
    assert gym._tt_evidence_status['state'] == 'incomplete'
    assert 'LC-PUCT full-source minmax quality is invalid' in caplog.text


@pytest.mark.parametrize('method,normalization', [(METHOD, 'minmax'), (RANK_METHOD, 'rank')])
def test_formal_launcher_and_resume_keep_total_horizon(tmp_path, monkeypatch, method, normalization):
    monkeypatch.setattr(core, 'repository_revision', lambda _: 'a'*40)
    spec, payload = core.build_launch_artifacts(
        config=ROOT/'configs/erdos_min_overlap/qwen3_8b/erdos.yaml', method=method,
        purpose='full', run_label='repA', checkpoint_stop_after=25,
        source_env={'USER':'tester', 'PATH':os.environ['PATH']})
    assert payload['base_job_env']['TT_PARENT_SELECTOR'] == 'lc_puct'
    assert payload['base_job_env']['TT_PUCT_NORMALIZATION'] == normalization
    assert payload['method']['quality']['normalization'] == normalization
    argv = payload['train_argv']
    assert argv[argv.index('--tt-puct-normalization')+1] == normalization
    assert argv[argv.index('--num-rollout')+1] == '50'
    assert '--tt-puct-c' in argv and '--tt-dft-r-target' not in argv
    assert argv[argv.index('--tt-allocation-type')+1] == 'max'
    assert '--tt-allocation-lambda-policy-json' in argv
    # Exercise the real resume compiler; only opaque tensor-manifest IO is stubbed.
    manifest = {'rollout_id':24, 'total_rollouts':50, 'origin_spec':spec, 'origin_payload':payload,
                'manifest_sha256':'b'*64, 'launch_run_id':payload['launch_run_id'], 'run_dir':payload['paths']['run_dir']}
    monkeypatch.setattr(core, 'select_checkpoint', lambda *_: tmp_path/'manifest.json')
    monkeypatch.setattr(core, 'load_checkpoint_manifest', lambda *a, **kw: manifest)
    # Publish a unique invocation and remove its local launch files after checking.
    from unittest.mock import patch
    original_uuid = core.uuid.uuid4
    invocation = str(original_uuid())
    artifacts = ROOT/'evidence/tt_launch_v1'/invocation
    with patch.object(core.uuid, 'uuid4', return_value=invocation):
        try:
            path = core.resolve_resume_to_disk(run_dir=Path(manifest['run_dir']), checkpoint=24)
            resumed = core.load_payload(path)
            assert resumed['invariants']['num_rollout'] == 50
            assert '--tt-checkpoint-stop-after' not in resumed['train_argv']
            assert resumed['resume']['rollout_id'] == 24
            assert resumed['method'] == payload['method']
            assert core._training_argv_without_checkpoint_controls(resumed['train_argv']) == core._training_argv_without_checkpoint_controls(argv)
        finally:
            import shutil
            shutil.rmtree(artifacts, ignore_errors=True)


@pytest.mark.parametrize('normalization', ['rank', 'minmax'])
def test_ancestor_pairs_are_eligible(tmp_path, normalization):
    sampler = make_sampler(tmp_path, count=2, puct_c=0, puct_normalization=normalization)
    child = runtime.TTState(id='child', program_id='child-program', parent_state_id='s1',
        timestep=1, value=3., raw_score=3., code='child', construction=['child'])
    sampler.update(child, 's1', save=False)
    # Keep real visit statistics but make the parent-child pair the top quality pair.
    sampler._m['s1'] = 4.
    picked, audit = sample(sampler, rollout=49)
    assert [s.id for s in picked] == ['s1', 'child']
    assert audit['strategy_attestation']['effective_lambda'] == 0


def test_formal_train_validators_accept_only_current_lc_settings():
    import ast
    import math
    from types import SimpleNamespace
    path = ROOT/'slime/utils/arguments.py'
    names = {'_validate_canonical_puct_args', '_validate_allocation_lambda_policy_json',
             '_validate_canonical_dft_allocation_args', '_validate_tt_execution_evidence_v2_args'}
    module = ast.parse(path.read_text())
    namespace = {'math':math, 'json':json, 'Any':object}
    functions = [node for node in module.body if isinstance(node, ast.FunctionDef) and node.name in names]
    exec(compile(ast.Module(body=functions, type_ignores=[]), str(path), 'exec'), namespace)
    args = SimpleNamespace(tt_parent_selector='lc_puct', tt_puct_c=1.,
        tt_allocation_type='max', tt_allocation_lambda_policy_json=POLICY,
        tt_lc_lambda=None, num_rollout=50, tt_execution_evidence_v2_enabled=True,
        evolving_gym_mode='tt_discover', partial_rollout=False)
    namespace['_validate_canonical_puct_args'](args)
    namespace['_validate_canonical_dft_allocation_args'](args, tt_lc_lambda=None, lambda_policy=json.loads(POLICY))
    namespace['_validate_tt_execution_evidence_v2_args'](args)
    for field, value in [('tt_lc_lambda', .5), ('tt_allocation_type', 'noisy_or'),
                         ('tt_allocation_lambda_policy_json', '{"type":"constant","value":0.5}')]:
        invalid = SimpleNamespace(**vars(args))
        setattr(invalid, field, value)
        with pytest.raises(ValueError):
            namespace['_validate_canonical_puct_args'](invalid)


@pytest.mark.parametrize("config", [
    "configs/erdos_min_overlap/qwen3_8b/erdos.yaml",
    "configs/ahc/qwen3_8b/ahc058.yaml",
    "configs/gpu_mode/qwen3_8b/trimul.yaml",
    "configs/erdos_min_overlap/qwen38_27b/erdos.yaml",
])
def test_lc_methods_preserve_sampling_and_training_settings(monkeypatch, config):
    monkeypatch.setattr(core, "repository_revision", lambda _: "a" * 40)
    arguments = dict(config=ROOT/config, purpose="full", run_label="repA",
                     source_env={"USER": "tester", "PATH": os.environ["PATH"]})
    dft_spec, dft = core.build_launch_artifacts(
        method=ROOT/"configs/methods/lc_dft.yaml", **arguments)
    puct_spec, puct = core.build_launch_artifacts(method=METHOD, **arguments)
    assert puct["sampling"] == dft["sampling"]
    assert puct["method"]["allocation"] == dft["method"]["allocation"]
    dft_values, puct_values = dft_spec['resolved_values'], puct_spec['resolved_values']
    quality_fields = {'TT_PARENT_SELECTOR', 'TT_PUCT_C', 'TT_PUCT_NORMALIZATION', 'TT_DFT_R_TARGET', 'TT_DFT_FRONTIER_PRIOR_C'}
    identity_fields = {'CKPT_DIR', 'RECORD_PATH', 'RUN_DIR', 'RUN_NAME', 'RUN_SUFFIX', 'WANDB_GROUP', 'WANDB_GROUP_NAME'}
    pool_fields = {'TT_DFT_CANDIDATE_POOL_MULTIPLIER', 'TT_DFT_CANDIDATE_POOL_POLICY'}
    assert not pool_fields.intersection(dft_values)
    assert not pool_fields.intersection(puct_values)
    for key in dft_values.keys() | puct_values.keys():
        if key not in quality_fields | identity_fields:
            assert puct_values.get(key) == dft_values.get(key), key


def test_short_check_retains_full_global_schedule(monkeypatch):
    monkeypatch.setattr(core, "repository_revision", lambda _: "a" * 40)
    arguments = dict(config=ROOT/"configs/erdos_min_overlap/qwen3_8b/erdos.yaml",
                     method=METHOD, run_label="repA",
                     source_env={"USER": "tester", "PATH": os.environ["PATH"]})
    with pytest.raises(core.LaunchError, match="at least two rollouts"):
        core.build_launch_artifacts(purpose="smoke", **arguments)
    _, payload = core.build_launch_artifacts(purpose="full", overrides={"SAVE_INTERVAL":"1"},
                                             checkpoint_stop_after=1, **arguments)
    assert payload["invariants"]["num_rollout"] == 50
    assert payload["sampling"]["samples_per_parent"] == 64


def test_single_candidate_runtime(tmp_path):
    sampler = make_sampler(tmp_path, count=1)
    chosen, snapshot = sample(sampler, k=1)
    assert [s.id for s in chosen] == ['s0']
    assert snapshot['candidate_snapshots'][0]['quality_score'] == 1


@pytest.mark.parametrize('config', [
    'configs/erdos_min_overlap/qwen3_8b/erdos.yaml',
    'configs/ahc/qwen3_8b/ahc058.yaml',
])
def test_rank_and_minmax_profiles_only_change_quality_and_identity(config, monkeypatch):
    monkeypatch.setattr(core, 'repository_revision', lambda _: 'a'*40)
    arguments = dict(config=ROOT/config, purpose='full', run_label='repA',
                     source_env={'USER':'tester', 'PATH':os.environ['PATH']})
    left_spec, left = core.build_launch_artifacts(method=METHOD, **arguments)
    right_spec, right = core.build_launch_artifacts(method=RANK_METHOD, **arguments)
    assert left['sampling'] == right['sampling']
    assert left['method']['allocation'] == right['method']['allocation']
    assert left['method']['runtime'] == right['method']['runtime']
    identities = {'CKPT_DIR','RECORD_PATH','RUN_DIR','RUN_NAME','RUN_SUFFIX','WANDB_GROUP','WANDB_GROUP_NAME'}
    a, b = left_spec['resolved_values'], right_spec['resolved_values']
    for key in a.keys() | b.keys():
        if key not in identities | {'TT_PUCT_NORMALIZATION'}:
            assert a.get(key) == b.get(key), key
    argv = list(right['train_argv'])
    argv[argv.index('--tt-puct-normalization')+1] = 'minmax'
    for key in sorted(identities, key=lambda field: len(b.get(field, '')), reverse=True):
        if b.get(key) and key in a:
            argv = [token.replace(b[key], a[key]) for token in argv]
    assert argv == left['train_argv']


def test_normalization_is_method_owned_and_lc_puct_only(tmp_path, monkeypatch):
    from tools.tt_launch.method_profiles import load_method_profile, MethodProfileError
    import yaml
    for path, value in [(METHOD, 'unknown'), (METHOD, None),
                        (ROOT/'configs/methods/puct_hard_lineage.yaml', 'rank'),
                        (ROOT/'configs/methods/dft.yaml', 'rank')]:
        body = yaml.safe_load(path.read_text())
        body['quality']['normalization'] = value
        altered = tmp_path/'invalid.yaml'
        altered.write_text(yaml.safe_dump(body))
        with pytest.raises(MethodProfileError):
            load_method_profile(altered, repository_root=tmp_path)
    monkeypatch.setattr(core, 'repository_revision', lambda _: 'a'*40)
    with pytest.raises(core.LaunchError):
        core.build_launch_artifacts(config=ROOT/'configs/erdos_min_overlap/qwen3_8b/erdos.yaml',
            method=METHOD, purpose='full', run_label='repA',
            overrides={'TT_PUCT_NORMALIZATION':'rank'},
            source_env={'USER':'tester', 'PATH':os.environ['PATH']})


def test_rank_evidence_rejects_minmax_scores(tmp_path, monkeypatch):
    root = build_evidence(tmp_path, values=[0., 9.9, 10.], puct_c=0., normalization='rank')
    reader = runtime.ExecutionEvidenceReader(root)
    candidates = list(reader.iter_candidate_snapshots())
    wrong = [replace(row, quality_score=q) for row, q in zip(candidates, [1., .99, 0.])]
    monkeypatch.setattr(reader, 'iter_candidate_snapshots', lambda: iter(wrong))
    with pytest.raises(runtime.EvidenceContractError, match='rank quality'):
        reader.validate_semantics()
