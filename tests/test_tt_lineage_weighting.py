"""Configurable ancestor weights across formal launch, selection, and evidence."""
from dataclasses import replace
import json
import os
from pathlib import Path

import pytest
import test_tt_execution_evidence_v2_runtime as runtime
import test_tt_lc_puct as lc_puct
from openevolve.evolving_gym.parent_selection.allocation import (
    PROBLEM_ROOT_ID, allocate_top_k, build_allocation_candidates,
)
from openevolve.evolving_gym.parent_selection.contracts import CandidateSnapshot
from openevolve.evolving_gym.parent_selection.quality.puct import puct_quality
from tools.tt_launch import core
from tools.tt_launch.method_profiles import load_method_profile, method_profile_hash

ROOT = Path(__file__).resolve().parents[1]
DEFAULT = ROOT/'configs/methods/lc_dft.yaml'
UNIFORM = ROOT/'configs/methods/lc_dft_uniform_lineage.yaml'


def test_weights_preserve_features_and_change_coverage_only():
    paths = [('s', 'a', 'a1'), ('s', 'a', 'a1', 'a2'), ('s', 'b', 'b1'), ('s', 'c')]
    snapshots = tuple(CandidateSnapshot(p[-1], i, 1., len(p)-1, p) for i, p in enumerate(paths))
    quality = puct_quality(snapshots, {'a1':1., 'a2':1., 'b1':.4, 'c':.8})
    defaults = build_allocation_candidates(quality, initial_state_ids=['s'])
    uniform = build_allocation_candidates(quality, initial_state_ids=['s'], lineage_weighting='uniform')
    assert [x.feature_path for x in defaults] == [x.feature_path for x in uniform]
    a2 = next(x for x in defaults if x.quality.candidate.state_id == 'a2')
    assert dict(a2.phi) == pytest.approx({PROBLEM_ROOT_ID:3/13, 'a':4/13, 'a1':6/13})
    for item in uniform:
        assert dict(item.phi) == pytest.approx(dict.fromkeys(item.feature_path, 1/len(item.feature_path)))
        assert 's' not in item.feature_path
        assert item.quality.candidate.state_id not in item.feature_path
    select = lambda candidates, weight: allocate_top_k(candidates, k=2, allocation_type='max', lc_lambda=weight)[0]
    assert select(defaults, 1) == ('a2', 'a1')
    assert select(uniform, 1) == ('a2', 'c')
    assert select(defaults, 0) == select(uniform, 0)
    with pytest.raises(ValueError, match='weighting'):
        build_allocation_candidates(quality, initial_state_ids=['s'], lineage_weighting='invalid')


@pytest.mark.parametrize('mode', ['inverse_depth', 'uniform'])
@pytest.mark.parametrize('selector', ['dft', 'lc_puct'])
def test_sampler_checkpoint_keeps_weighting_and_selection(tmp_path, mode, selector):
    cfg = runtime.TTSamplerConfig(
        file_path=str(tmp_path/'sampler.json'), parent_selector=selector, allocation_type='max',
        allocation_lambda_policy=lc_puct.POLICY, lineage_weighting=mode, total_rollouts=50,
        dft_r_target=2, topk_children=100, max_buffer_size=100, batch_size=3,
    )
    sampler = runtime.TTStateSampler(cfg)
    sampler.add_initial_states([runtime._initial_state(f's{i}', float(i+1)) for i in range(3)], save=False)

    def sample(target, rollout):
        picked, snapshot = target.sample_batch_with_context(
            2, lineage_blocking=False, parent_selector=selector,
            execution_context=lc_puct.dft_tests._audit_context(rollout, r=2, k=2),
        )
        return picked, snapshot
    parent = 's1'
    for depth in range(1, 4):
        child = runtime.TTState(id=f'child-{depth}', program_id=f'p-{depth}', parent_state_id=parent,
            timestep=depth, value=depth+3., raw_score=depth+3., code=f'child-{depth}', construction=[depth])
        sampler.update(child, parent, save=False)
        parent = child.id
    sample(sampler, 24)
    checkpoint = tmp_path/'checkpoint.json'
    sampler.save_resume_snapshot(str(checkpoint))
    assert ('lineage_weighting' in sampler._resume_configuration()) == (mode == 'uniform')
    restored = runtime.TTStateSampler(replace(sampler.cfg, file_path=str(tmp_path/'restored.json')),
                                      resume_snapshot_path=str(checkpoint))
    expected, expected_audit = sample(sampler, 25)
    actual, actual_audit = sample(restored, 25)
    assert [s.id for s in actual] == [s.id for s in expected]
    assert actual_audit == expected_audit
    opposite = 'uniform' if mode == 'inverse_depth' else 'inverse_depth'
    with pytest.raises(ValueError, match='lineage weighting'):
        runtime.TTStateSampler(replace(sampler.cfg, lineage_weighting=opposite), resume_snapshot_path=str(checkpoint))


@pytest.mark.parametrize('config', [
    'configs/erdos_min_overlap/qwen3_8b/erdos.yaml',
    'configs/ahc/qwen3_8b/ahc058.yaml',
    'configs/erdos_min_overlap/qwen38_27b/erdos.yaml',
])
def test_formal_config_changes_only_weighting_and_identity(monkeypatch, config):
    monkeypatch.setattr(core, 'repository_revision', lambda _: 'a'*40)
    args = dict(config=ROOT/config, purpose='full', run_label='repA',
                source_env={'USER':'tester', 'PATH':os.environ['PATH']})
    base_spec, base = core.build_launch_artifacts(method=DEFAULT, **args)
    spec, payload = core.build_launch_artifacts(method=UNIFORM, **args)
    assert payload['sampling'] == base['sampling']
    assert payload['method']['quality'] == base['method']['quality']
    allocation = dict(payload['method']['allocation'])
    assert allocation.pop('lineage_weighting') == 'uniform'
    assert allocation == base['method']['allocation']
    actual = list(payload['train_argv'])
    i = actual.index('--tt-lineage-weighting')
    assert actual[i+1] == 'uniform'
    del actual[i:i+2]
    # Run paths are necessarily different; all resolved science/resource values agree.
    identities = {'CKPT_DIR','RECORD_PATH','RUN_DIR','RUN_NAME','RUN_SUFFIX','WANDB_GROUP','WANDB_GROUP_NAME'}
    old, new = base_spec['resolved_values'], spec['resolved_values']
    for key in old.keys() | new.keys():
        if key not in identities | {'TT_LINEAGE_WEIGHTING'}:
            assert old.get(key) == new.get(key), key
    assert 'TT_LINEAGE_WEIGHTING' not in old
    assert new['TT_LINEAGE_WEIGHTING'] == 'uniform'
    for key in sorted(identities, key=lambda field: len(new.get(field, '')), reverse=True):
        if new.get(key) and key in old:
            actual = [token.replace(new[key], old[key]) for token in actual]
    assert actual == base['train_argv']


def test_main_profile_hash_and_explicit_default_are_unchanged(tmp_path):
    _, profile = load_method_profile(DEFAULT, repository_root=ROOT)
    assert method_profile_hash(profile) == 'be4b9deefc1feb8c6662333797d64e69719b5320f3f8b0868c82a8b28d965b0b'
    explicit = tmp_path/'explicit.yaml'
    explicit.write_text(DEFAULT.read_text().replace('allocation:\n', 'allocation:\n  lineage_weighting: inverse_depth\n'))
    _, configured = load_method_profile(explicit, repository_root=tmp_path)
    assert configured == profile


@pytest.mark.parametrize('selector', ['dft', 'lc_puct'])
def test_uniform_gym_evidence_and_offline_analysis(tmp_path, selector):
    from tools.tt_canonical_selector.evidence import load_observed_attempt
    gym = runtime._make_gym(tmp_path, label='uniform', allocation_type='ranked_topk', evidence_enabled=True)
    cfg = replace(gym._tt_sampler.cfg, parent_selector=selector, allocation_type='max',
                  allocation_lambda_policy=lc_puct.POLICY, lineage_weighting='uniform',
                  total_rollouts=4, topk_children=20, max_buffer_size=100,
                  )
    gym._tt_sampler = runtime.TTStateSampler(cfg)
    gym._tt_sampler.add_initial_states([runtime._initial_state(f's{i}', float(i+1)) for i in range(3)], save=False)
    gym.tt_parent_selector = selector
    gym.tt_puct_c = 1.
    gym.tt_allocation_type = 'max'
    gym.tt_allocation_lambda_policy_json = lc_puct.POLICY
    gym.tt_dft_candidate_pool_policy = 'full_source'
    gym.tt_total_rollouts = 4
    gym.config.template_variables['PROBLEM_TYPE'] = 'erdos_min_overlap'
    root = tmp_path/'evidence'
    attempts = []
    for rollout in range(4):
        runtime._begin(gym, root, rollout, f'uniform-{rollout}')
        selected = runtime.SingleTaskEvolvingGym._sample_tt_states(gym, 2, lineage_blocking=False)
        runtime._record_children(gym, selected, rollout_id=rollout, children_per_parent=2)
        session = gym._tt_execution_evidence_v2
        assert session is not None
        for child_id in session._child_attempt_ids:
            session.record_child_disposition(child_attempt_id=child_id, entered_train_batch=True,
                train_reward_values={'train_reward':1.}, train_reward_source_key='reward',
                response='', response_length=0, response_cap_truncated=False, operational={}, sampler_update={})
        runtime.SingleTaskEvolvingGym.flush_tt_sampler_execution(gym, rollout)
        attempt = load_observed_attempt(Path(session.artifact_root))
        assert attempt.manifest['lineage_weighting'] == 'uniform'
        attempts.append(attempt)
    # The fixture grows a real lineage; checking only initial roots would hide a missing option.
    vectors = [row['allocation_phi'] for row in attempts[-1].candidates if row.get('allocation_phi')]
    assert any(len(phi) > 1 for phi in vectors)
    for phi in vectors:
        assert [pair['weight'] for pair in phi] == pytest.approx([1/len(phi)]*len(phi))
    if selector == 'dft':
        from tools.tt_canonical_selector.derive import main
        main(['online', '--run', f'uniform={root}/records/execution_evidence_v2',
                     '--out-dir', str(tmp_path/'analysis'), '--total-rollouts', '4',
                     '--raw-score-direction', 'maximize', '--raw-score-thresholds', '10,20'])
        from tools.tt_canonical_selector import replay
        from tools.tt_canonical_selector.verify import verify_artifact
        source = tmp_path/'portable'
        replay.main(['pack', '--run', f'uniform={root}/records/execution_evidence_v2',
                     '--total-rollouts', '4', '--out-dir', str(source)])
        registry = json.loads((source/'run_registry.json').read_text())
        assert registry['runs'][0]['source_lineage_weighting'] == 'uniform'
        main(['replay', '--source-dir', str(source), '--max-lambda-policy',
              'max_fixed={"type":"constant","value":0.5}', '--out-dir', str(tmp_path/'replay')])
        replay_registry = json.loads((tmp_path/'replay'/'run_registry.json').read_text())
        assert all(row['canonical_profile'].get('lineage_weighting') == 'uniform'
                   for row in replay_registry['profiles'])
        assert verify_artifact(tmp_path/'analysis')['status'] == 'verified'
        assert verify_artifact(tmp_path/'replay')['status'] == 'verified'


def test_uniform_formal_resume_retains_method(tmp_path, monkeypatch):
    import shutil
    monkeypatch.setattr(core, 'repository_revision', lambda _: 'a'*40)
    spec, payload = core.build_launch_artifacts(
        config=ROOT/'configs/erdos_min_overlap/qwen3_8b/erdos.yaml', method=UNIFORM,
        purpose='full', run_label='repA', checkpoint_stop_after=25,
        source_env={'USER':'tester', 'PATH':os.environ['PATH']})
    manifest = {'rollout_id':24, 'total_rollouts':50, 'origin_spec':spec, 'origin_payload':payload,
                'manifest_sha256':'b'*64, 'launch_run_id':payload['launch_run_id'], 'run_dir':payload['paths']['run_dir']}
    # Only opaque tensor IO is stubbed; compile the normal continuation payload.
    monkeypatch.setattr(core, 'select_checkpoint', lambda *_: tmp_path/'manifest.json')
    monkeypatch.setattr(core, 'load_checkpoint_manifest', lambda *a, **kw: manifest)
    invocation = str(core.uuid.uuid4())
    monkeypatch.setattr(core.uuid, 'uuid4', lambda: invocation)
    artifacts = ROOT/'evidence/tt_launch_v1'/invocation
    try:
        path = core.resolve_resume_to_disk(run_dir=Path(manifest['run_dir']), checkpoint=24)
        resumed = core.load_payload(path)
        assert resumed['invariants']['num_rollout'] == 50
        assert '--tt-checkpoint-stop-after' not in resumed['train_argv']
        assert resumed['resume']['rollout_id'] == 24
        assert resumed['method'] == payload['method']
        assert resumed['base_job_env']['TT_LINEAGE_WEIGHTING'] == 'uniform'
        assert core._training_argv_without_checkpoint_controls(resumed['train_argv']) == core._training_argv_without_checkpoint_controls(payload['train_argv'])
    finally:
        shutil.rmtree(artifacts, ignore_errors=True)


def test_lc_puct_accepts_same_weighting_option(tmp_path):
    path = tmp_path/'lc-puct.yaml'
    path.write_text(lc_puct.METHOD.read_text().replace('allocation:\n', 'allocation:\n  lineage_weighting: uniform\n'))
    _, profile = load_method_profile(path, repository_root=tmp_path)
    assert profile.allocation.lineage_weighting == 'uniform'
    _, main = load_method_profile(lc_puct.METHOD, repository_root=ROOT)
    assert profile.quality == main.quality
    assert replace(profile.allocation, lineage_weighting='inverse_depth') == main.allocation
