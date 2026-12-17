"""All fresh profiles freeze RR; old snapshots and explicit trials stay intact."""

import copy
import os
from pathlib import Path

import pytest

from tools.tt_launch import core
from tools.tt_launch.experiment_profiles import OFFICIAL_MODEL_IDS, registered_config_relative_paths


ROOT = Path(__file__).resolve().parents[1]
KEY = "TT_SGLANG_ROUTER_POLICY"
FLAG = "--sglang-router-policy"


@pytest.fixture
def build(monkeypatch):
    monkeypatch.setattr(core, "repository_revision", lambda root: "a" * 40)

    def resolve(config, *, purpose="full", policy=None, ambient=None):
        overrides = {} if policy is None else {KEY: policy}
        return core.build_launch_artifacts(
            config=ROOT / config, method=ROOT / "configs/methods/dft.yaml",
            purpose=purpose, run_label="repRR",
            launch_run_id="00000000-0000-4000-8000-000000000001",
            run_timestamp_utc="20250101T0000Z",
            source_env={"USER": "tester", "PATH": os.environ["PATH"], **(ambient or {})},
            overrides=overrides,
        )

    return resolve


@pytest.mark.parametrize("config", registered_config_relative_paths())
@pytest.mark.parametrize("purpose", ["full", "smoke"])
def test_all_fresh_profiles_freeze_round_robin(build, config, purpose):
    spec, payload = build(config, purpose=purpose)
    assert spec["resolved_values"][KEY] == payload["base_job_env"][KEY] == "round_robin"
    assert spec["winning_sources"][KEY] == f"task_profile:{config}"
    assert KEY in spec["ownership_registry"]["spec_owned"]
    assert core._arg_values(payload["train_argv"], FLAG) == ["round_robin"]


@pytest.mark.parametrize("model", OFFICIAL_MODEL_IDS)
def test_only_route_changes_and_ambient_cannot_override(build, monkeypatch, model):
    config = f"configs/ahc/{model}/ahc058.yaml"
    spec, payload = build(config)
    assert build(config, ambient={KEY: "power_of_two"}) == (spec, payload)
    _, old = build(config, policy="cache_aware")
    env = dict(payload["base_job_env"])
    env[KEY] = "cache_aware"
    assert env == old["base_job_env"]
    argv = payload["train_argv"].copy()
    index = argv.index(FLAG)
    argv[index + 1] = "cache_aware"
    assert argv == old["train_argv"]


@pytest.mark.parametrize("model", ["qwen3_8b", "qwen38_27b"])
@pytest.mark.parametrize("policy", ["cache_aware", "round_robin", "power_of_two"])
def test_explicit_qwen_routing_trials_still_take_precedence(build, model, policy):
    spec, payload = build(f"configs/ahc/{model}/ahc058.yaml", policy=policy)
    assert payload["base_job_env"][KEY] == policy
    assert spec["winning_sources"][KEY] == "cli_override"
    assert core._arg_values(payload["train_argv"], FLAG) == [policy]


@pytest.mark.parametrize("model", OFFICIAL_MODEL_IDS)
def test_frozen_policy_rejects_missing_different_or_duplicate_flag(build, model):
    _, payload = build(f"configs/ahc/{model}/ahc058.yaml")
    original = payload["train_argv"]
    index = original.index(FLAG)
    for argv in (
        original[:index] + original[index + 2:],
        original[:index + 1] + ["cache_aware"] + original[index + 2:],
        original + [FLAG, "round_robin"],
    ):
        with pytest.raises(core.LaunchError, match="frozen routing policy"):
            core._assert_qwen_trial_argv(argv, values=payload["base_job_env"])


@pytest.mark.parametrize("model", OFFICIAL_MODEL_IDS)
@pytest.mark.parametrize("historical", [False, True])
def test_resume_preserves_router_snapshot_without_recompiling(build, monkeypatch, tmp_path, model, historical):
    spec, payload = build(f"configs/ahc/{model}/ahc058.yaml")
    if historical:
        for values in (payload["base_job_env"], spec["resolved_values"], spec["winning_sources"]):
            del values[KEY]
        spec["ownership_registry"]["spec_owned"].remove(KEY)
        index = payload["train_argv"].index(FLAG)
        del payload["train_argv"][index:index + 2]
    # Test metadata-only snapshot preservation, not a GPU checkpoint acceptance.
    for artifact in (spec, payload):
        artifact["repo_root_realpath"] = str(tmp_path)
        artifact["train_entrypoint_realpath"] = str(tmp_path / "train.py")
    payload["train_argv"][0] = str(tmp_path / "train.py")
    payload["train_argv_hash"] = core.hash_train_argv(payload["train_argv"])
    spec["spec_hash"] = core.hash_object(spec, "spec_hash")
    payload["spec_hash"] = spec["spec_hash"]
    payload["payload_hash"] = core.hash_object(payload, "payload_hash")
    manifest_path = tmp_path / "r0" / "manifest.json"
    manifest = {
        "rollout_id": 0, "total_rollouts": int(payload["base_job_env"]["NUM_ROLLOUT"]),
        "origin_payload": copy.deepcopy(payload), "origin_spec": copy.deepcopy(spec),
        "manifest_sha256": "b" * 64, "launch_run_id": payload["launch_run_id"],
    }
    monkeypatch.setattr(core, "repository_root", lambda: tmp_path)
    monkeypatch.setattr(core, "select_checkpoint", lambda *a: manifest_path)
    monkeypatch.setattr(core, "load_checkpoint_manifest", lambda *a, **kw: manifest)
    monkeypatch.setattr(core, "_apply_compiler_defaults", lambda *a: pytest.fail("resume applied new defaults"))
    monkeypatch.setattr(core, "compile_train_argv", lambda *a, **kw: pytest.fail("resume recompiled"))
    resumed = core.load_payload(core.resolve_resume_to_disk(run_dir=tmp_path, checkpoint=0))
    assert core._training_argv_without_checkpoint_controls(resumed["train_argv"]) == (
        core._training_argv_without_checkpoint_controls(payload["train_argv"])
    )
    assert resumed["base_job_env"].get(KEY) == (None if historical else "round_robin")
    core._validate_spec(resumed)
