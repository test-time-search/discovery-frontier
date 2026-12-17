"""LC-PUCT resumes the recorded quality transform through the formal CPU path."""
import copy
from dataclasses import replace
import json
import os
from pathlib import Path
import shutil
from types import SimpleNamespace

import pytest
import torch

import test_tt_lc_puct as lc
from test_tt_search_checkpoint import datasource
from openevolve.config import Config, DatabaseConfig
from openevolve.database import Program, ProgramDatabase
from openevolve.evolving_gym import single_task_gym
from openevolve.evolving_gym.execution_evidence_registry import verify_execution_evidence_run
from openevolve.evolving_gym.parent_selection.quality.puct import PUCT_QUALITY_TRANSFORMS
from slime.utils import tt_checkpoint as checkpoint
from tools.tt_launch import core


def _sync_programs(gym):
    for state in gym._tt_sampler.iter_states():
        if state.program_id in gym.database.programs:
            continue
        gym.database.add(Program(id=state.program_id, code=state.code,
            metrics={'raw_score':state.raw_score, 'combined_score':state.value}))


@pytest.fixture(params=[
    pytest.param((normalization, historical, completed),
                 id=f'{normalization}-{"historical" if historical else "current"}-{completed}')
    for normalization in ('rank', 'minmax')
    for historical, completed in ((False, 25), (True, 25), (False, 50))
])
def saved_lc_run(request, tmp_path, monkeypatch):
    normalization, historical, completed = request.param
    monkeypatch.setattr(core, 'repository_revision', lambda _: 'a'*40)
    method = lc.RANK_METHOD if normalization == 'rank' else lc.METHOD
    spec, payload = core.build_launch_artifacts(
        config=lc.ROOT/'configs/erdos_min_overlap/qwen3_8b/erdos.yaml', method=method,
        purpose='full', run_label='repA', checkpoint_stop_after=completed if completed < 50 else None,
        source_env={'USER':'tester', 'PATH':os.environ['PATH']},
        overrides={'SAVE_PATH':str(tmp_path), 'IS_TRAINING':'False'},
    )
    if historical:
        # Both historical transforms used the same method identity and no mode flag.
        for item in (spec, payload):
            item['method']['quality'].pop('normalization', None)
            item['method']['method_id'] = 'lc_puct_max_reverse_centered_sigmoid_v1_full_source'
            item['method']['profile_path'] = 'configs/methods/' + lc.METHOD.name
        spec['resolved_values'].pop('TT_PUCT_NORMALIZATION')
        spec['winning_sources'].pop('TT_PUCT_NORMALIZATION')
        spec['ownership_registry']['spec_owned'].remove('TT_PUCT_NORMALIZATION')
        payload['base_job_env'].pop('TT_PUCT_NORMALIZATION')
        index = payload['train_argv'].index('--tt-puct-normalization')
        del payload['train_argv'][index:index+2]
        payload['train_argv_hash'] = core.hash_train_argv(payload['train_argv'])
    for item in (spec, payload):
        for key in ('spec_path', 'payload_path', 'readback_path'):
            item['paths'][key] = str(tmp_path/Path(item['paths'][key]).name)
    payload['spec_path'] = spec['paths']['spec_path']
    spec['spec_hash'] = core.hash_object(spec, 'spec_hash')
    payload['spec_hash'] = spec['spec_hash']
    payload['payload_hash'] = core.hash_object(payload, 'payload_hash')
    Path(payload['spec_path']).write_text(json.dumps(spec))
    Path(payload['paths']['payload_path']).write_text(json.dumps(payload))
    monkeypatch.setenv('TT_LAUNCH_PAYLOAD_PATH', payload['paths']['payload_path'])
    root = Path(payload['paths']['run_dir'])
    root.mkdir()
    gym = lc.make_gym(root, values=[1., 2.], normalization=normalization, begin=False)
    gym.tt_lineage_blocking = False
    gym.database = ProgramDatabase(DatabaseConfig(use_bulk_io=True))
    gym.config.database = gym.database.config
    gym.database.tt_objective_mode = 'maximize'
    gym._initial_program_id = gym._tt_sampler._initial_states[0].program_id
    gym._initialized = True
    for rollout in range(completed):
        lc.runtime._begin(gym, root, rollout, f'checkpoint-r{rollout}', run_id=root.name)
        parents = gym._sample_tt_states(2, lineage_blocking=False)
        lc.runtime._record_children(gym, parents, rollout_id=rollout, children_per_parent=2)
        gym.flush_tt_sampler_execution(rollout)
    _sync_programs(gym)
    args = SimpleNamespace(save=str(root), num_rollout=50, debug_rollout_only=True,
        save_interval=5, tt_checkpoint_enabled=True, tt_resume_checkpoint=None,
        tt_checkpoint_stop_after=None, rollout_global_dataset=False,
        tt_launch_run_id='restored', tt_execution_evidence_v2_enabled=True)
    source = datasource(args, gym)
    paths = source.save(completed - 1)
    if historical:
        sampler_path = root/paths['sampler']
        state = json.loads(sampler_path.read_text())
        del state['configuration']['puct_normalization']
        sampler_path.write_text(json.dumps(state))
        saved_source = torch.load(root/paths['datasource'], weights_only=False)
        saved_source['sampler_state_sha256'] = checkpoint.json_digest(state)
        torch.save(saved_source, root/paths['datasource'])
    manifest_path = Path(checkpoint.publish_checkpoint(args, completed - 1, paths))
    return normalization, historical, args, gym, manifest_path, payload


def test_fresh_lc_puct_evidence_rejects_unbound_period(tmp_path, caplog):
    gym = lc.make_gym(tmp_path, begin=False)
    gym.tt_allocation_lambda_policy_json = json.dumps({**json.loads(lc.POLICY), 'period': 25})
    lc.runtime._begin(gym, tmp_path, 0, 'unbound-period')
    assert gym._tt_execution_evidence_v2 is None
    assert 'LC-PUCT lambda period disagrees with the checkpoint history' in caplog.text


def _check_extension(root, restored, source):
    for rid in (50, 51):
        lc.runtime._begin(restored, root, rid, f'resumed-r{rid}', run_id=root.name)
        parents = restored._sample_tt_states(2, lineage_blocking=False)
        assert restored._tt_execution_evidence_v2 is not None
        lc.runtime._record_children(restored, parents, rollout_id=rid, children_per_parent=2)
        restored.flush_tt_sampler_execution(rid)
    registry = verify_execution_evidence_run(root/'records/execution_evidence_v2', require_complete=True)
    assert len(registry.chosen_attempts) == 52
    assert [horizon for horizon, _ in registry.checkpoint_prefixes] == [50]
    _sync_programs(restored)
    paths = source.save(51)
    manifest = checkpoint.publish_checkpoint(source.args, 51, paths)
    assert checkpoint.load_checkpoint_manifest(manifest, verify_files=True)['total_rollouts'] == 52


def test_resume_restores_quality_schedule_evidence_and_next_save(saved_lc_run, tmp_path, monkeypatch):
    normalization, historical, args, original, manifest_path, payload = saved_lc_run
    root = Path(args.save)
    manifest = checkpoint.load_checkpoint_manifest(manifest_path)
    last = manifest['rollout_id']
    extending = last + 1 == manifest['total_rollouts']
    target = 52 if extending else 50
    before = (root/manifest['search_paths']['sampler']).read_bytes()
    monkeypatch.setattr(single_task_gym, 'Evaluator', lambda *a, **kw: SimpleNamespace())
    initial = tmp_path/'initial.py'
    initial.write_text('def run(): return 0\n')
    config = Config()
    config.template_variables = {'PROBLEM_TYPE':'synthetic_canary'}
    config.database = copy.deepcopy(original.database.config)
    sampler_cfg = original._tt_sampler.cfg
    gym_args = dict(initial_program_path=str(initial), evaluation_file=str(tmp_path/'unused.py'),
        config=config, evolving_gym_mode='tt_discover', reward_process_type='task_reward',
        tt_parent_selector='lc_puct', tt_puct_c=sampler_cfg.puct_c,
        tt_puct_normalization=None if historical else normalization,
        tt_allocation_type='max', tt_allocation_lambda_policy_json=lc.POLICY,
        tt_total_rollouts=target, tt_batch_size=sampler_cfg.batch_size,
        tt_topk_children=sampler_cfg.topk_children, tt_max_buffer_size=sampler_cfg.max_buffer_size,
        tt_lineage_blocking=False, tt_execution_evidence_v2_enabled=True,
        tt_execution_evidence_model='synthetic-model', tt_target_metric='raw_score',
        tt_state_sampler_path=str(root/'live_sampler.json'), tt_resume_checkpoint=str(manifest_path))
    resumed_path = core.resolve_resume_to_disk(run_dir=root, checkpoint=last, num_rollout=target if extending else None)
    try:
        resumed_payload = core.load_payload(resumed_path)
        core._validate_resume_contract(resumed_payload)
        assert resumed_payload['method'] == payload['method']
        assert '--tt-checkpoint-stop-after' not in resumed_payload['train_argv']
        assert resumed_payload['invariants']['num_rollout'] == target
        monkeypatch.setenv('TT_LAUNCH_PAYLOAD_PATH', str(resumed_path))
        monkeypatch.setenv('TT_LAUNCH_RUN_ID', resumed_payload['launch_run_id'])
        restored = single_task_gym.SingleTaskEvolvingGym(**gym_args)
        assert restored.tt_puct_normalization == normalization
        args.tt_resume_checkpoint = str(manifest_path)
        args.tt_launch_run_id = resumed_payload['launch_run_id']
        args.num_rollout = target
        source = datasource(args, restored)
        source._load_tt_checkpoint(last)
        assert restored._tt_sampler.resume_state_sha256() == checkpoint.json_digest(json.loads(before))
        assert (root/manifest['search_paths']['sampler']).read_bytes() == before
        if extending:
            assert restored._tt_sampler.selection_policy.period == 50
            _check_extension(root, restored, source)
            return
        expected, expected_audit = lc.sample(original._tt_sampler, rollout=25)
        actual, actual_audit = lc.sample(restored._tt_sampler, rollout=25)
        assert [s.id for s in actual] == [s.id for s in expected]
        assert actual_audit == expected_audit
        assert actual_audit['strategy_attestation']['quality_transform'] == PUCT_QUALITY_TRANSFORMS[normalization]
        assert actual_audit['strategy_attestation']['lambda_total_rollouts'] == 50
        # Resume the observational ledger too: the new round must keep the same run identity.
        lc.runtime._begin(restored, root, 25, 'resumed-r25', run_id=root.name)
        parents = restored._sample_tt_states(2, lineage_blocking=False)
        assert restored._tt_execution_evidence_v2 is not None
        lc.runtime._record_children(restored, parents, rollout_id=25, children_per_parent=2)
        attempt_root = Path(restored._tt_execution_evidence_v2.artifact_root)
        restored.flush_tt_sampler_execution(25)
        reader = lc.runtime.ExecutionEvidenceReader(attempt_root)
        reader.validate_semantics()
        # The next saved state freezes the inferred mode, including after an old checkpoint.
        next_snapshot = tmp_path/'next_sampler.json'
        restored._tt_sampler.save_resume_snapshot(str(next_snapshot))
        assert json.loads(next_snapshot.read_text())['configuration']['puct_normalization'] == normalization
        again = lc.runtime.TTStateSampler(replace(restored._tt_sampler.cfg,
            file_path=str(tmp_path/'next_live.json')), resume_snapshot_path=str(next_snapshot))
        assert again.resume_state_sha256() == restored._tt_sampler.resume_state_sha256()
        opposite = 'minmax' if normalization == 'rank' else 'rank'
        with pytest.raises(ValueError, match='normalization differs from checkpoint evidence'):
            single_task_gym.SingleTaskEvolvingGym(**{**gym_args, 'tt_puct_normalization':opposite})
    finally:
        shutil.rmtree(resumed_path.parent)
