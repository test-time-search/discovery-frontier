"""Formal constant-lambda LC-DFT launch, resume and execution evidence."""
from __future__ import annotations

import json
import os
import shutil
from dataclasses import replace
from pathlib import Path

import pytest
import test_tt_execution_evidence_v2_runtime as runtime
from tools.tt_launch import core
from tools.tt_launch.method_profiles import load_method_profile
from tools.tt_canonical_selector.evidence import load_observed_attempt

ROOT = Path(__file__).resolve().parents[1]
CONSTANT = ROOT / "configs/methods/lc_dft_fixed.yaml"
REVERSE = ROOT / "configs/methods/lc_dft.yaml"


@pytest.mark.parametrize("config", [
    "configs/erdos_min_overlap/qwen3_8b/erdos.yaml",
    "configs/gpu_mode/qwen3_8b/trimul.yaml",
    "configs/erdos_min_overlap/qwen38_27b/erdos.yaml",
    "configs/gpu_mode/qwen38_27b/trimul.yaml",
])
def test_constant_launch_only_changes_lambda_and_run_identity(config):
    arguments = dict(
        config=ROOT / config, purpose="full", run_label="repA",
        launch_run_id="00000000-0000-4000-8000-000000000001",
        run_timestamp_utc="20261108T1200Z",
        source_env={"USER": "tester", "PATH": os.environ["PATH"]},
    )
    reverse_spec, reverse = core.build_launch_artifacts(method=REVERSE, **arguments)
    fixed_spec, fixed = core.build_launch_artifacts(method=CONSTANT, **arguments)
    _, reverse_profile = load_method_profile(REVERSE, repository_root=ROOT)
    _, fixed_profile = load_method_profile(CONSTANT, repository_root=ROOT)
    assert fixed_profile == replace(
        reverse_profile, method_id="max_constant_full_source",
        allocation=replace(reverse_profile.allocation, lambda_policy={"type": "constant", "value": 0.5}),
    )
    identity_fields = {
        "CKPT_DIR", "RECORD_PATH", "RUN_DIR", "RUN_NAME", "RUN_SUFFIX",
        "WANDB_GROUP", "WANDB_GROUP_NAME", "TT_ALLOCATION_LAMBDA_POLICY_JSON",
    }
    assert {k: v for k, v in fixed_spec["resolved_values"].items() if k not in identity_fields} == {
        k: v for k, v in reverse_spec["resolved_values"].items() if k not in identity_fields
    }

    def normalized_argv(payload):
        argv = list(payload["train_argv"])
        for flag in ("--wandb-group", "--tt-allocation-lambda-policy-json"):
            assert argv.count(flag) == 1
            argv[argv.index(flag) + 1] = flag
        return [token.replace(payload["run_identity"]["run_name"], "RUN") for token in argv]

    assert normalized_argv(fixed) == normalized_argv(reverse)
    derived_fields = {
        "spec_hash", "train_argv", "train_argv_hash", "base_job_env", "method",
        "run_identity", "paths", "payload_hash",
    }
    assert {k: v for k, v in fixed.items() if k not in derived_fields} == {
        k: v for k, v in reverse.items() if k not in derived_fields
    }
    assert json.loads(fixed["base_job_env"]["TT_ALLOCATION_LAMBDA_POLICY_JSON"]) == {
        "type": "constant", "value": 0.5,
    }
    assert fixed["invariants"]["num_rollout"] == 50
    assert fixed["sampling"]["samples_per_parent"] == 64


def test_constant_formal_resume_preserves_method_and_training(tmp_path, monkeypatch):
    spec, payload = core.build_launch_artifacts(
        config=ROOT / "configs/erdos_min_overlap/qwen3_8b/erdos.yaml",
        method=CONSTANT, purpose="full", run_label="repA", checkpoint_stop_after=25,
        source_env={"USER": "tester", "PATH": os.environ["PATH"]},
    )
    manifest = {
        "rollout_id": 24, "total_rollouts": 50, "origin_spec": spec, "origin_payload": payload,
        "manifest_sha256": "b" * 64, "launch_run_id": payload["launch_run_id"],
        "run_dir": payload["paths"]["run_dir"],
    }
    monkeypatch.setattr(core, "select_checkpoint", lambda *_: tmp_path / "manifest.json")
    monkeypatch.setattr(core, "load_checkpoint_manifest", lambda *a, **kw: manifest)
    invocation = str(core.uuid.uuid4())
    monkeypatch.setattr(core.uuid, "uuid4", lambda: invocation)
    artifacts = ROOT / "evidence/tt_launch_v1" / invocation
    try:
        path = core.resolve_resume_to_disk(run_dir=Path(manifest["run_dir"]), checkpoint=24)
        resumed = core.load_payload(path)
        assert resumed["invariants"]["num_rollout"] == 50
        assert resumed["resume"]["rollout_id"] == 24
        assert resumed["method"] == payload["method"]
        assert "--tt-checkpoint-stop-after" not in resumed["train_argv"]
        assert core._training_argv_without_checkpoint_controls(resumed["train_argv"]) == (
            core._training_argv_without_checkpoint_controls(payload["train_argv"])
        )
    finally:
        shutil.rmtree(artifacts, ignore_errors=True)


@pytest.mark.parametrize("rollout_id", [0, 24, 25, 49])
def test_constant_runtime_evidence_and_sampler_resume(tmp_path, rollout_id):
    _, profile = load_method_profile(CONSTANT, repository_root=ROOT)
    policy = dict(profile.allocation.lambda_policy)
    gym = runtime._make_gym(tmp_path, label="constant", allocation_type="ranked_topk", evidence_enabled=True)
    cfg = replace(
        gym._tt_sampler.cfg, allocation_type=profile.allocation.type,
        allocation_lambda_policy=policy,
        dft_r_target=profile.quality.r_target, dft_frontier_prior_c=profile.quality.frontier_prior_c,
        total_rollouts=50, max_buffer_size=100, batch_size=70,
    )
    sampler = runtime.TTStateSampler(cfg)
    sampler.add_initial_states([runtime._initial_state(f"s{i}", float(i + 1)) for i in range(70)], save=False)
    checkpoint = tmp_path / "sampler-checkpoint.json"
    sampler.save_resume_snapshot(str(checkpoint))
    restored = runtime.TTStateSampler(
        replace(cfg, file_path=str(tmp_path / "restored.json")), resume_snapshot_path=str(checkpoint),
    )
    context = {"run_id": "run", "rollout_id": rollout_id, "audit_attempt_uuid": "attempt",
               "selection_batch_id": "batch", "requested_parent_batch_size": 2,
               "expected_rollouts_per_parent": 64}
    direct, before = sampler.sample_batch_with_context(2, lineage_blocking=True, parent_selector="dft", execution_context=context)
    resumed, after = restored.sample_batch_with_context(2, lineage_blocking=True, parent_selector="dft", execution_context=context)
    assert [state.id for state in direct] == [state.id for state in resumed]
    assert before == after

    gym._tt_sampler = sampler
    gym.tt_allocation_type = "max"
    gym.tt_allocation_lambda_policy_json = json.dumps(policy)
    gym.tt_dft_candidate_pool_policy = "full_source"
    gym.tt_dft_r_target = 64
    gym.tt_total_rollouts = 50
    runtime._begin(gym, tmp_path / "evidence", rollout_id, "constant-attempt", expected_rollouts_per_parent=64)
    selected = runtime.SingleTaskEvolvingGym._sample_tt_states(gym, 2, lineage_blocking=True)
    runtime._record_children(gym, selected, rollout_id=rollout_id, children_per_parent=64)
    session = gym._tt_execution_evidence_v2
    root = Path(session.artifact_root)
    for child_id in session._child_attempt_ids:
        session.record_child_disposition(
            child_attempt_id=child_id, entered_train_batch=True,
            train_reward_values={"train_reward": 1.}, train_reward_source_key="reward",
            response="", response_length=0, response_cap_truncated=False, operational={}, sampler_update={},
        )
    runtime.SingleTaskEvolvingGym.flush_tt_sampler_execution(gym, rollout_id)
    observed = load_observed_attempt(root)
    assert observed.manifest["effective_lambda"] == 0.5
    assert observed.manifest["lambda_progress"] is None
    assert observed.manifest["lambda_total_rollouts"] == 50
    assert len(observed.candidates) == 70
    assert len(observed.allocation_slot_trace) == 139
