"""TP2 training / TP4 serving defaults and frozen topology compatibility."""

from __future__ import annotations

import copy
import os
from pathlib import Path

import pytest

from tools.tt_launch import core


ROOT = Path(__file__).resolve().parents[1]
QWEN38_CONFIGS = sorted((ROOT / "configs").glob("*/qwen38_27b/*.yaml"))


def build(monkeypatch, config, *, purpose="full", tp=None, rollout_tp=None):
    monkeypatch.setattr(core, "repository_revision", lambda root: "a" * 40)
    overrides = {"SAVE_INTERVAL": "1"}
    if tp is not None:
        overrides["TENSOR_MODEL_PARALLEL_SIZE"] = tp
    if rollout_tp is not None:
        overrides["ROLLOUT_NUM_GPUS_PER_ENGINE"] = rollout_tp
    return core.build_launch_artifacts(
        config=config, method=ROOT / "configs/methods/dft.yaml",
        purpose=purpose, run_label="repTP2Def",
        launch_run_id="00000000-0000-4000-8000-000000000001",
        run_timestamp_utc="20260908T1200Z",
        source_env={"USER": "tester", "PATH": os.environ["PATH"]},
        overrides=overrides,
    )


def test_all_ten_registered_qwen38_profiles_are_covered():
    assert len(QWEN38_CONFIGS) == 10


@pytest.mark.parametrize("model", ["qwen3_8b", "qwen38_27b"])
def test_concurrency_is_read_from_each_task_yaml(monkeypatch, tmp_path, model):
    config = ROOT / f"configs/ahc/{model}/ahc058.yaml"
    default = core.render_config_values(config)["TT_SGLANG_SERVER_CONCURRENCY"]
    other_config = ROOT / f"configs/erdos_min_overlap/{model}/erdos.yaml"
    other_default = core.render_config_values(other_config)["TT_SGLANG_SERVER_CONCURRENCY"]
    edited = tmp_path / "ahc058.yaml"
    edited.write_text(config.read_text().replace(
        f"TT_SGLANG_SERVER_CONCURRENCY: {default}", "TT_SGLANG_SERVER_CONCURRENCY: 96",
    ))
    render = core.render_config_values

    def render_edited_profile(path, **kwargs):
        return render(edited if path == config else path, **kwargs)

    monkeypatch.setattr(core, "render_config_values", render_edited_profile)
    spec, payload = build(monkeypatch, config)
    assert payload["base_job_env"]["TT_SGLANG_SERVER_CONCURRENCY"] == "96"
    assert core._arg_values(payload["train_argv"], "--sglang-server-concurrency") == ["96"]
    assert spec["winning_sources"]["TT_SGLANG_SERVER_CONCURRENCY"].startswith("task_profile:")
    _, other = build(monkeypatch, other_config)
    assert core._arg_values(other["train_argv"], "--sglang-server-concurrency") == [other_default]


@pytest.mark.parametrize("config", QWEN38_CONFIGS, ids=lambda path: f"{path.parents[1].name}/{path.name}")
@pytest.mark.parametrize("purpose", ["full", "smoke"])
def test_all_qwen38_new_launches_use_tp2_training_tp4_rollout(monkeypatch, config, purpose):
    concurrency = core.render_config_values(config)["TT_SGLANG_SERVER_CONCURRENCY"]
    spec, payload = build(monkeypatch, config, purpose=purpose)
    env, argv = payload["base_job_env"], payload["train_argv"]
    assert env["TENSOR_MODEL_PARALLEL_SIZE"] == "2"
    assert env["ROLLOUT_NUM_GPUS_PER_ENGINE"] == "4"
    assert env["TT_SGLANG_SERVER_CONCURRENCY"] == concurrency
    assert env["TT_SGLANG_MEM_FRACTION_STATIC"] == "0.85"
    for key in ("TT_SGLANG_SERVER_CONCURRENCY", "TT_SGLANG_MEM_FRACTION_STATIC"):
        assert spec["winning_sources"][key].startswith("task_profile:")
    assert env["ACTOR_NUM_GPUS_PER_NODE"] == "8"
    assert env["SEQUENCE_PARALLEL_ENABLED"] == "True"
    assert core._arg_values(argv, "--tensor-model-parallel-size") == ["2"]
    assert core._arg_values(argv, "--rollout-num-gpus-per-engine") == ["4"]
    assert core._arg_values(argv, "--seq-length") == ["65536"]
    assert core._arg_values(argv, "--tt-phase1-max-tokens") == ["40000"]
    assert core._arg_values(argv, "--tt-renderer-style") == ["qwen38_xhigh"]
    assert core._arg_values(argv, "--sglang-mem-fraction-static") == ["0.85"]
    assert core._arg_values(argv, "--sglang-server-concurrency") == [concurrency]
    # The task's per-engine multiplier is shared by two TP4 engines.
    assert int(core._arg_values(argv, "--sglang-server-concurrency")[0]) * 8 // 4 == int(concurrency) * 2
    if purpose == "full":
        assert payload["sampling"] == {
            "parent_count": 8, "samples_per_parent": 64, "over_sampling_batch_size": 8,
        }
    assert env["LORA_TARGET_MODULES"] == " ".join(core.QWEN38_GDN_LORA_TARGETS)
    assert spec["winning_sources"]["TENSOR_MODEL_PARALLEL_SIZE"].startswith("task_profile:")
    core._validate_model_binding(payload)
    core._validate_method_binding(payload)
    core._validate_payload_evidence(payload)
    if config.parents[1].name == "gpu_mode":
        assert payload["gpu_phased_verifier"]["pool_size"] == 8
        assert payload["gpu_phased_verifier"]["resources"]["gpus_per_node"] == 8
        core._validate_gpu_phased_verifier_contract(payload, sampling=payload["sampling"])


@pytest.mark.parametrize("qwen38_config", QWEN38_CONFIGS, ids=lambda path: f"{path.parents[1].name}/{path.name}")
@pytest.mark.parametrize("purpose", ["full", "smoke"])
def test_qwen3_formal_rollout_defaults_preserve_training_topology(monkeypatch, qwen38_config, purpose):
    config = qwen38_config.parents[1] / "qwen3_8b" / qwen38_config.name
    spec, payload = build(monkeypatch, config, purpose=purpose)
    expected_tp = "1"
    rollout_tp = "2"
    concurrency = "128"
    assert core._arg_values(payload["train_argv"], "--tensor-model-parallel-size") == [expected_tp]
    assert core._arg_values(payload["train_argv"], "--rollout-num-gpus-per-engine") == [rollout_tp]
    assert core._arg_values(payload["train_argv"], "--sglang-server-concurrency") == [concurrency]
    assert core._arg_values(payload["train_argv"], "--sglang-mem-fraction-static") == ["0.85"]
    assert payload["base_job_env"]["TT_SGLANG_SERVER_CONCURRENCY"] == concurrency
    assert payload["base_job_env"]["TT_SGLANG_MEM_FRACTION_STATIC"] == "0.85"
    # A smoke-purpose GPU launch deliberately reduces the allocation to 4 GPUs;
    # full production launches are the requested 8-GPU / global-512 defaults.
    expected_global = 256 if purpose == "smoke" and config.parents[1].name == "gpu_mode" else 512
    assert int(concurrency) * int(payload["base_job_env"]["ACTOR_NUM_GPUS_PER_NODE"]) // int(rollout_tp) == expected_global
    assert spec["winning_sources"]["TT_SGLANG_MEM_FRACTION_STATIC"].startswith("task_profile:")
    assert spec["winning_sources"]["TT_SGLANG_SERVER_CONCURRENCY"].startswith("task_profile:")
    assert payload["base_job_env"]["TT_BRIDGE060_RUNTIME"] == "1"
    assert core._arg_values(payload["train_argv"], "--train-env-vars") == [core.BRIDGE060_TRAIN_ENV_JSON]
    core._assert_canonical_argv(payload["train_argv"], values=payload["base_job_env"])
    if config.parents[1].name == "gpu_mode":
        core._validate_gpu_phased_verifier_contract(payload, sampling=payload["sampling"])


@pytest.mark.parametrize("name", ["trimul", "mla_decode_nvidia"])
@pytest.mark.parametrize("purpose", ["smoke", "full"])
@pytest.mark.parametrize("tp", ["2", "4"])
@pytest.mark.parametrize("rollout_tp", ["2", "4"])
def test_phased_launches_accept_tp2_and_tp4_topology(monkeypatch, name, purpose, tp, rollout_tp):
    _, payload = build(
        monkeypatch, ROOT / f"configs/gpu_mode/qwen38_27b/{name}.yaml", purpose=purpose, tp=tp,
        rollout_tp=rollout_tp,
    )
    assert core._arg_values(payload["train_argv"], "--tensor-model-parallel-size") == [tp]
    assert payload["gpu_phased_verifier"]["pool_size"] == 8
    core._validate_gpu_phased_verifier_contract(payload, sampling=payload["sampling"])
    core._validate_payload_evidence(payload)


@pytest.mark.parametrize("model,tp", [("qwen38_27b", "1"), ("qwen38_27b", "8")])
def test_global_default_does_not_relax_other_phased_layouts(monkeypatch, model, tp):
    with pytest.raises(core.LaunchError, match="gpu phased verifier"):
        build(monkeypatch, ROOT / f"configs/gpu_mode/{model}/trimul.yaml", tp=tp)


@pytest.mark.parametrize("family,profile", [("erdos_min_overlap", "erdos"), ("gpu_mode", "trimul")])
def test_existing_tp4_resume_does_not_adopt_new_tp2_default(monkeypatch, tmp_path, family, profile):
    spec, payload = build(
        monkeypatch, ROOT / f"configs/{family}/qwen38_27b/{profile}.yaml",
        tp="4", rollout_tp="2",
    )
    # A real resume reads the source checkout frozen in the origin payload.
    payload["train_argv_hash"] = core.hash_train_argv(payload["train_argv"])
    spec["spec_hash"] = core.hash_object(spec, "spec_hash")
    payload["spec_hash"] = spec["spec_hash"]
    payload["payload_hash"] = core.hash_object(payload, "payload_hash")
    manifest_path = tmp_path / "rollout_0000000" / "manifest.json"
    manifest = {
        "rollout_id": 0, "total_rollouts": int(payload["base_job_env"]["NUM_ROLLOUT"]),
        "origin_payload": copy.deepcopy(payload), "origin_spec": copy.deepcopy(spec),
        "manifest_sha256": "b" * 64, "launch_run_id": payload["launch_run_id"],
    }
    monkeypatch.setattr(core, "repository_root", lambda: ROOT)
    monkeypatch.setattr(core, "select_checkpoint", lambda *args: manifest_path)
    monkeypatch.setattr(core, "load_checkpoint_manifest", lambda *args, **kwargs: manifest)
    monkeypatch.setattr(core, "compile_train_argv", lambda *args, **kwargs: pytest.fail("resume recompiled"))
    resumed = core.load_payload(core.resolve_resume_to_disk(run_dir=tmp_path, checkpoint=0))
    assert resumed["base_job_env"]["TENSOR_MODEL_PARALLEL_SIZE"] == "4"
    assert resumed["base_job_env"]["ROLLOUT_NUM_GPUS_PER_ENGINE"] == "2"
    assert core._training_argv_without_checkpoint_controls(resumed["train_argv"]) == (
        core._training_argv_without_checkpoint_controls(payload["train_argv"])
    )
    core._validate_spec(resumed)
    core._validate_payload_evidence(resumed)
    core._validate_method_binding(resumed)
