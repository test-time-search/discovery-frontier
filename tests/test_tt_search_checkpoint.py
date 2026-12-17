"""CPU search serialization and resume through the existing checkpoint path."""
import ast
import copy
from dataclasses import replace
import json
import logging
import os
from pathlib import Path
import shutil
from types import SimpleNamespace
import uuid

import pytest
import torch

import test_tt_execution_evidence_v2_runtime as runtime
from test_tt_training_boundary import _exec_function_from_source, _exec_method_from_source
from openevolve.config import DatabaseConfig
from openevolve.database import Program, ProgramDatabase
from slime.utils import tt_checkpoint as checkpoint
from tools import prune_tt_checkpoints, tt_resume_check
from tools.tt_launch import core

ROOT = Path(__file__).resolve().parents[1]


def datasource(args, gym):
    # Execute the real serializers without importing GPU/tokenizer dependencies.
    namespace = dict(os=os, Path=Path, copy=copy, shutil=shutil, torch=torch,
                     logger=logging.getLogger(__name__))
    methods = {name: _exec_method_from_source(
        ROOT / "slime/rollout/data_source.py", "RolloutDataSource", name, namespace,
    ) for name in ("save", "_save_tt_checkpoint", "_save_tt_database_snapshot", "_load_tt_checkpoint")}
    source = type("DataSource", (), methods)()
    source.args = args
    source.evolving_gym_manager = SimpleNamespace(gym=gym)
    source.sample_offset, source.epoch_id = 7, 2
    source.sample_group_index, source.sample_index = 8, 512
    source.metadata = {"task": "checkpoint-test"}
    return source


def configure(args, mode="bridge"):
    namespace = dict(os=os, uuid=uuid, _is_valid_megatron_checkpoint_dir=lambda p: (
        Path(p) / "latest_checkpointed_iteration.txt").is_file())
    fn = _exec_function_from_source(ROOT / "slime/utils/arguments.py", "_configure_tt_checkpoint_args", namespace)
    fn(args)
    args.megatron_to_hf_mode = mode
    args.ref_load, args.ref_ckpt_step = "frozen-reference-model", None
    namespace.update(args=args, _is_valid_hf_checkpoint_dir=lambda p: p == args.hf_checkpoint)
    namespace["_is_valid_megatron_checkpoint_dir"] = lambda p: bool(p) and (
        Path(p) / "latest_checkpointed_iteration.txt").is_file()
    tree = ast.parse((ROOT / "slime/utils/arguments.py").read_text())
    validate = next(node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == "slime_validate_args")
    fallback = next(node for node in validate.body if isinstance(node, ast.If)
                    and ast.unparse(node.test) == "args.megatron_to_hf_mode == 'bridge'")
    exec(compile(ast.Module(body=[fallback], type_ignores=[]), "model-loading-defaults", "exec"), namespace)


def restore_search(args, source):
    # Keep the actor's inference-only return and the full placement restore path;
    # distributed model initialization itself requires GPUs.
    actor_tree = ast.parse((ROOT / "slime/backends/megatron_utils/actor.py").read_text())
    actor_class = next(node for node in actor_tree.body if isinstance(node, ast.ClassDef)
                       and node.name == "MegatronTrainRayActor")
    init = next(node for node in actor_class.body if isinstance(node, ast.FunctionDef) and node.name == "init")
    branch = next(node for node in init.body if isinstance(node, ast.If)
                  and ast.unparse(node.test) == "self.args.debug_rollout_only")
    function = ast.parse("def actor_start(self): pass").body[0]
    function.body = [branch]
    namespace = {}
    exec(compile(ast.fix_missing_locations(ast.Module(body=[function], type_ignores=[])), "actor-start", "exec"), namespace)
    start = namespace["actor_start"](SimpleNamespace(args=args))
    assert start == args.tt_resume_rollout_id + 1
    actor = SimpleNamespace(async_init=lambda *_a, **_kw: [start] * 8, set_rollout_manager=lambda _: None)
    manager = SimpleNamespace(load=SimpleNamespace(remote=source._load_tt_checkpoint))
    args.actor_num_nodes, args.actor_num_gpus_per_node = 1, 8
    args.kl_coef, args.use_kl_loss, args.use_opd, args.use_critic = 0, False, False, False
    namespace.update(ray=SimpleNamespace(get=lambda x: x), allocate_train_group=lambda **_: actor)
    create = _exec_function_from_source(ROOT / "slime/ray/placement_group.py", "create_training_models", namespace)
    assert create(args, {"actor": None}, manager) == (actor, None)


@pytest.fixture
def saved_search(tmp_path, monkeypatch, request):
    monkeypatch.setattr(core, "repository_revision", lambda _: "a" * 40)
    horizon = getattr(request, "param", 50)
    smoke = horizon == 1
    overrides = {"SAVE_PATH": str(tmp_path), "SAVE_INTERVAL": "5", "IS_TRAINING": "False"}
    if not smoke and horizon != 50:
        overrides["NUM_ROLLOUT"] = str(horizon)
    spec, payload = core.build_launch_artifacts(
        config=ROOT / "configs/erdos_min_overlap/qwen3_8b/erdos.yaml",
        method=ROOT / "configs/methods" / ("lc_dft_fixed.yaml" if smoke else "lc_dft.yaml"),
        purpose="smoke" if smoke else "full", run_label="repA",
        checkpoint_stop_after=25 if horizon == 50 else None,
        source_env={"USER": "tester", "PATH": os.environ["PATH"]},
        overrides=overrides,
    )
    # Keep the real compiled payload; only its on-disk fixture paths are temporary.
    for item in (spec, payload):
        for key in ("spec_path", "payload_path", "readback_path"):
            item["paths"][key] = str(tmp_path / Path(item["paths"][key]).name)
    payload["spec_path"] = spec["paths"]["spec_path"]
    spec["spec_hash"] = core.hash_object(spec, "spec_hash")
    payload["spec_hash"] = spec["spec_hash"]
    payload["payload_hash"] = core.hash_object(payload, "payload_hash")
    Path(payload["spec_path"]).write_text(json.dumps(spec))
    Path(payload["paths"]["payload_path"]).write_text(json.dumps(payload))
    monkeypatch.setenv("TT_LAUNCH_PAYLOAD_PATH", payload["paths"]["payload_path"])
    root = Path(payload["paths"]["run_dir"])
    root.mkdir()
    args = SimpleNamespace(
        save=str(root), num_rollout=horizon, debug_rollout_only=True, save_interval=5,
        tt_checkpoint_enabled=True, tt_resume_checkpoint=None, tt_checkpoint_stop_after=None,
        tt_execution_evidence_v2_enabled=True, evolving_gym_mode="tt_discover",
        start_rollout_id=None, load=None, hf_checkpoint="frozen-base-model",
        rollout_global_dataset=False, tt_launch_run_id="restored",
    )
    gym = runtime._make_gym(root, label="rollout", allocation_type="max", evidence_enabled=True)
    initial_states = list(gym._tt_sampler.iter_states())
    gym._tt_sampler = runtime.TTStateSampler(replace(
        gym._tt_sampler.cfg, allocation_type="max", total_rollouts=horizon, lc_lambda=None,
        allocation_lambda_policy=payload["method"]["allocation"]["lambda_policy"],
    ))
    gym._tt_sampler.add_initial_states(initial_states, save=False)
    gym.tt_total_rollouts, gym.tt_allocation_type = horizon, "max"
    gym.tt_lc_lambda = None
    gym.tt_allocation_lambda_policy_json = json.dumps(gym._tt_sampler.cfg.allocation_lambda_policy)
    gym.tt_lineage_blocking = False
    gym._initialized = True
    gym.database = ProgramDatabase(DatabaseConfig(use_bulk_io=True))
    gym.database.tt_objective_mode = "maximize"
    gym._initial_program_id = gym._tt_sampler._states[0].program_id
    gym.begin_tt_execution_rollout(
        rollout_id=0, run_id=root.name, expected_rollouts_per_parent=2,
        requested_parent_batch_size=2, evidence_output_root=str(root), execution_attempt_uuid="checkpoint-r0",
    )
    parents = gym._sample_tt_states(2, lineage_blocking=False)
    runtime._record_children(gym, parents, rollout_id=0, children_per_parent=2)
    gym.flush_tt_sampler_execution(0)
    for state in gym._tt_sampler.iter_states():
        gym.database.add(Program(id=state.program_id, code=state.code,
                                 metrics={"raw_score": state.raw_score, "combined_score": state.value}))
    source = datasource(args, gym)
    paths = source.save(0)
    manifest_path = Path(checkpoint.publish_checkpoint(args, 0, paths))
    return args, gym, source, manifest_path, payload


@pytest.mark.parametrize("mode", ["bridge", "raw"])
def test_complete_search_roundtrip_preserves_next_selection_and_schedule(saved_search, mode):
    args, gym, source, path, _ = saved_search
    manifest = checkpoint.load_checkpoint_manifest(path)
    root = Path(args.save)
    assert manifest["model_path"] is manifest["model_load_path"] is None
    assert not list(root.glob("iter_*")) and not (path.parent / "load").exists()
    assert checkpoint.select_checkpoint(root) == path
    sampler = gym._tt_sampler
    assert sampler._ftba_bundle_records  # Actual observations, not an empty sampler.
    saved_digest = sampler.resume_state_sha256()
    original_ledger = copy.deepcopy(gym._tt_execution_evidence_v2_state_ledger)

    checkpoint.prepare_resume(path, "restored")
    restored = copy.copy(gym)
    restored._tt_resume_manifest = manifest
    restored.database = ProgramDatabase(copy.copy(gym.database.config))
    restored.database.tt_objective_mode = "maximize"
    restored.database.load(str(root / manifest["search_paths"]["database"]))
    restored._tt_sampler = runtime.TTStateSampler(
        replace(sampler.cfg), resume_snapshot_path=str(root / manifest["search_paths"]["sampler"]),
    )
    restored._tt_execution_evidence_v2_state_ledger = {}
    restored._tt_execution_evidence_v2_insertion_indices = {}
    args.tt_resume_checkpoint = str(path)
    configure(args, mode)
    assert args.start_rollout_id == 1 and args.num_rollout == 50
    assert args.load == (args.hf_checkpoint if mode == "bridge" else args.ref_load)
    assert args.hf_checkpoint == "frozen-base-model"
    assert not hasattr(args, "ckpt_step")
    continuation = datasource(args, restored)
    continuation.sample_group_index = continuation.sample_index = 0
    restore_search(args, continuation)
    assert restored._tt_sampler.resume_state_sha256() == saved_digest
    assert restored._tt_execution_evidence_v2_state_ledger == original_ledger
    assert restored.database.resume_state_sha256() == gym.database.resume_state_sha256()
    for name in ("sample_offset", "epoch_id", "sample_group_index", "sample_index", "metadata"):
        assert getattr(continuation, name) == getattr(source, name)
    context = dict(run_id=root.name, rollout_id=1, audit_attempt_uuid="next",
                   selection_batch_id="next-selection", requested_parent_batch_size=2,
                   expected_rollouts_per_parent=2)
    def choose(target):
        return target.sample_batch_with_context(2, lineage_blocking=False, parent_selector="dft",
                                                 execution_context=context)
    expected, expected_audit = choose(sampler)
    actual, actual_audit = choose(restored._tt_sampler)
    assert [s.id for s in actual] == [s.id for s in expected]
    assert actual_audit == expected_audit
    assert restored._tt_sampler._ftba_bundle_records == sampler._ftba_bundle_records
    proof = json.loads((root / f"resume/invocations/{args.tt_launch_run_id}/search_state.json").read_text())
    assert proof["next_rollout_id"] == 1 and proof["sampler_bundle_count"] > 0
    assert tt_resume_check.check_training(root, manifest, path.parent,
                                          {"base_job_env": {"IS_TRAINING": "False"}}) == 0


def test_formal_resume_keeps_frozen_mode_horizon_and_method(saved_search):
    args, _, _, path, original = saved_search
    resumed_path = core.resolve_resume_to_disk(run_dir=Path(args.save), checkpoint=0)
    try:
        resumed = core.load_payload(resumed_path)
        core._validate_resume_contract(resumed)
        assert resumed["resume"]["checkpoint_path"] == str(path)
        assert resumed["invariants"]["num_rollout"] == 50
        assert resumed["method"] == original["method"]
        assert resumed["base_job_env"]["IS_TRAINING"] == "False"
        assert resumed["base_job_env"]["SAVE_INTERVAL"] == "5"
        assert "--tt-checkpoint-stop-after" not in resumed["train_argv"]
        assert "--debug-rollout-only" in resumed["train_argv"]
        assert core._training_argv_without_checkpoint_controls(resumed["train_argv"]) == (
            core._training_argv_without_checkpoint_controls(original["train_argv"]))
    finally:
        shutil.rmtree(resumed_path.parent)


def test_extended_search_keeps_method_and_original_schedule(saved_search, monkeypatch):
    args, _, _, path, original = saved_search
    manifest = checkpoint.load_checkpoint_manifest(path)
    # Exercise extension at the completed horizon without generating 50 batches.
    manifest["rollout_id"] = manifest["total_rollouts"] - 1
    monkeypatch.setattr(core, "load_checkpoint_manifest", lambda *a, **kw: manifest)
    resumed_path = core.resolve_resume_to_disk(run_dir=Path(args.save), num_rollout=100)
    try:
        resumed = core.load_payload(resumed_path)
        core._validate_resume_contract(resumed)
        assert resumed["resume"]["lambda_period"] == 50
        assert resumed["method"] == original["method"]
        assert resumed["base_job_env"]["NUM_ROLLOUT"] == "100"
        expected = core._training_argv_without_checkpoint_controls(original["train_argv"])
        expected[expected.index("--num-rollout") + 1] = "100"
        assert core._training_argv_without_checkpoint_controls(resumed["train_argv"]) == expected
    finally:
        shutil.rmtree(resumed_path.parent)


@pytest.mark.parametrize("saved_search,segments", [
    (50, [(None, 5), (None, 10)]),
    (2, [(None, None), (4, None), (6, None)]),
    (1, [(2, None), (4, None)]),
], indirect=["saved_search"])
def test_search_can_continue_checkpoint_and_resume_again(saved_search, monkeypatch, segments):
    args, gym, _, path, _ = saved_search
    root = Path(args.save)
    pause = _exec_function_from_source(ROOT / "train.py", "_record_tt_checkpoint_pause", {
        "Path": Path, "json": json, "os": os, "logger": logging.getLogger(__name__),
    })
    invocation_paths = []
    try:
        for extension, pause_after in segments:
            payload_path = core.resolve_resume_to_disk(run_dir=root, num_rollout=extension,
                                                       checkpoint_stop_after=pause_after)
            invocation_paths.append(payload_path)
            payload = core.load_payload(payload_path)
            core._validate_resume_contract(payload)
            monkeypatch.setenv("TT_LAUNCH_PAYLOAD_PATH", str(payload_path))
            monkeypatch.setenv("TT_LAUNCH_RUN_ID", payload["launch_run_id"])
            manifest = checkpoint.prepare_resume(path, payload["launch_run_id"])
            restored = copy.copy(gym)
            restored._tt_resume_manifest = manifest
            restored.database = ProgramDatabase(copy.copy(gym.database.config))
            restored.database.tt_objective_mode = "maximize"
            restored.database.load(str(root / manifest["search_paths"]["database"]))
            restored._tt_sampler = runtime.TTStateSampler(
                replace(gym._tt_sampler.cfg),
                resume_snapshot_path=str(root / manifest["search_paths"]["sampler"]),
            )
            args.num_rollout = restored.tt_total_rollouts = payload["invariants"]["num_rollout"]
            if "lambda_period" in payload["resume"]:
                restored._tt_sampler.continuation_horizon = args.num_rollout
                restored.tt_allocation_lambda_policy_json = json.dumps(
                    restored._tt_sampler.selection_policy.semantic_object(), sort_keys=True, separators=(",", ":"))
            args.tt_resume_checkpoint = str(path)
            args.start_rollout_id = None
            args.tt_checkpoint_stop_after = pause_after
            stop = pause_after or args.num_rollout
            configure(args)
            source = datasource(args, restored)
            restore_search(args, source)
            assert restored._tt_sampler.resume_state_sha256() == gym._tt_sampler.resume_state_sha256()
            for rid in range(args.start_rollout_id, stop):
                restored.begin_tt_execution_rollout(
                    rollout_id=rid, run_id=root.name, expected_rollouts_per_parent=2,
                    requested_parent_batch_size=2, evidence_output_root=str(root),
                    execution_attempt_uuid=f"continuation-r{rid}",
                )
                parents = restored._sample_tt_states(2, lineage_blocking=False)
                runtime._record_children(restored, parents, rollout_id=rid, children_per_parent=2)
                restored.flush_tt_sampler_execution(rid)
                for state in restored._tt_sampler.iter_states():
                    if state.program_id not in restored.database.programs:
                        restored.database.add(Program(id=state.program_id, code=state.code,
                            metrics={"raw_score": state.raw_score, "combined_score": state.value}))
                source.sample_group_index += 2
                source.sample_index += 4
            path = Path(checkpoint.publish_checkpoint(args, stop - 1, source.save(stop - 1)))
            if pause_after:
                pause(args, stop - 1, path)
            report = tt_resume_check.check(payload_path, require_rollback=False)
            assert report["result"] == "CHECKPOINT_RESUME_SEGMENT_PASS"
            assert report["matched_training_ranks"] == 0
            assert report["segment_last_rollout_id"] == stop - 1
            assert report["active_child_count"] == stop * 4
            assert checkpoint.select_checkpoint(root) == path
            assert not list(root.glob("iter_*"))
            gym = restored
    finally:
        for payload_path in invocation_paths:
            shutil.rmtree(payload_path.parent)


@pytest.mark.parametrize("component", ["sampler", "database", "evidence", "datasource"])
def test_incomplete_or_corrupt_search_cannot_resume(saved_search, component):
    args, _, _, path, _ = saved_search
    manifest = checkpoint.load_checkpoint_manifest(path)
    member = Path(args.save) / manifest["search_paths"][component]
    if member.is_dir():
        member = next(p for p in member.rglob("*") if p.is_file())
    member.write_bytes(b"corrupt")
    with pytest.raises(checkpoint.CheckpointError, match="checkpoint member"):
        checkpoint.select_checkpoint(args.save)


def test_cannot_switch_search_checkpoint_into_training(saved_search):
    args, _, _, path, _ = saved_search
    args.tt_resume_checkpoint, args.debug_rollout_only = str(path), False
    with pytest.raises(ValueError, match="preserve the checkpoint training mode"):
        configure(args)


def test_pruning_search_only_keeps_latest_origin_and_uncommitted(saved_search):
    from test_prune_tt_checkpoints import write_checkpoint, seal
    args, _, _, path, _ = saved_search
    root = Path(args.save)
    for rid in (4, 9):
        marker = write_checkpoint(root, rid)
        def search_only(value):
            value.update(model_path=None, model_load_path=None,
                         origin_payload={"base_job_env": {"IS_TRAINING": "False"}})
            value["files"] = [f for f in value["files"] if not f["path"].startswith("iter_")]
        seal(marker, search_only)
        shutil.rmtree(marker.parent / "load")
        shutil.rmtree(root / f"iter_{rid:07d}")
    (root / "latest_checkpointed_iteration.txt").unlink()
    (root / "resume/active_invocation.json").write_text(json.dumps({"checkpoint_rollout_id": 0}))
    writing = root / "rollout/tt_state_sampler_14.json"
    writing.write_bytes(b"partial save in progress")
    assert prune_tt_checkpoints.prune(root, apply=True) == [4]
    checkpoint.load_checkpoint_manifest(path)
    checkpoint.load_checkpoint_manifest(root / "resume/checkpoints/rollout_0000009/manifest.json")
    assert writing.read_bytes() == b"partial save in progress"


def test_training_publish_still_requires_model_and_optimizer_proofs(saved_search):
    args, _, _, path, payload = saved_search
    args.debug_rollout_only = False
    payload["base_job_env"]["IS_TRAINING"] = "True"
    Path(payload["paths"]["payload_path"]).write_text(json.dumps(payload))
    manifest = checkpoint.load_checkpoint_manifest(path)
    path.unlink()
    model = Path(args.save) / "iter_0000000"
    model.mkdir()
    (model / "model.pt").write_bytes(b"opaque model tensor fixture")
    with pytest.raises(checkpoint.CheckpointError, match="rank-local training state proofs"):
        checkpoint.publish_checkpoint(args, 0, manifest["search_paths"])
    assert not path.exists()
    payload["base_job_env"].update(ACTOR_NUM_NODES="1", ACTOR_NUM_GPUS_PER_NODE="1")
    Path(payload["paths"]["payload_path"]).write_text(json.dumps(payload))
    proof = dict(rollout_id=0, rank=0, world_size=1, optimizer_parameter_numel=0, optimizer_state_tensor_count=0)
    proof_path = model / "tt_training_state_rank_00000.json"
    proof_path.write_text(json.dumps(proof))
    with pytest.raises(checkpoint.CheckpointError, match="nonempty optimizer-state proof"):
        checkpoint.publish_checkpoint(args, 0, manifest["search_paths"])
    assert not path.exists()
    proof.update(optimizer_parameter_numel=8, optimizer_state_tensor_count=2)
    proof_path.write_text(json.dumps(proof))
    checkpoint.publish_checkpoint(args, 0, manifest["search_paths"])
    training = checkpoint.load_checkpoint_manifest(path)
    assert training["model_path"] == "iter_0000000"
    args.tt_resume_checkpoint = str(path)
    configure(args)
    assert args.start_rollout_id == 1 and args.ckpt_step == 0
    assert args.load == str(Path(args.save) / training["model_load_path"])
    assert args.use_checkpoint_opt_param_scheduler is True
    assert args.override_opt_param_scheduler is False
