"""Formal Qwen3.8 sampling is YAML-owned, not a new runtime fallback."""

import copy
import os
from pathlib import Path

import pytest

from scripts.config.yaml_to_shell_exports import load_config_mapping
from tools.tt_launch import core


ROOT = Path(__file__).resolve().parents[1]
QWEN38_CONFIGS = sorted((ROOT / "configs").glob("*/qwen38_27b/*.yaml"))
SAMPLING_FLAGS = {
    "--rollout-temperature": "1.0",
    "--rollout-top-p": "0.95",
    "--rollout-top-k": "20",
}


def _build(monkeypatch, config, purpose="full"):
    monkeypatch.setattr(core, "repository_revision", lambda root: "a" * 40)
    return core.build_launch_artifacts(
        config=config, method=ROOT / "configs/methods/dft.yaml",
        purpose=purpose, run_label="repSample",
        launch_run_id="00000000-0000-4000-8000-000000000001",
        run_timestamp_utc="20260912T1200Z",
        source_env={"USER": "tester", "PATH": os.environ["PATH"]},
    )


def test_catalog_covers_ten_qwen38_profiles_without_changing_qwen3_sampling():
    assert len(QWEN38_CONFIGS) == 10
    qwen3_configs = sorted((ROOT / "configs").glob("*/qwen3_8b/*.yaml"))
    assert len(qwen3_configs) == 10
    for config in qwen3_configs:
        assert "TT_SAMPLING_PROFILE" not in load_config_mapping(config), config


@pytest.mark.parametrize("purpose", ["full", "smoke"])
@pytest.mark.parametrize("config", QWEN38_CONFIGS, ids=lambda path: f"{path.parents[1].name}/{path.name}")
def test_formal_yaml_freezes_recommended_sampling_in_real_argv(monkeypatch, config, purpose):
    assert load_config_mapping(config)["TT_SAMPLING_PROFILE"] == "qwen38_thinking"
    spec, payload = _build(monkeypatch, config, purpose)
    key = "TT_SAMPLING_PROFILE"
    assert spec["resolved_values"][key] == payload["base_job_env"][key] == "qwen38_thinking"
    assert spec["winning_sources"][key] == f"task_profile:{config.relative_to(ROOT)}"
    assert key in spec["ownership_registry"]["spec_owned"]
    for flag, value in SAMPLING_FLAGS.items():
        assert payload["train_argv"].count(flag) == 1
        assert core._arg_values(payload["train_argv"], flag) == [value]
    core._validate_payload_evidence(payload)
    core._validate_model_binding(payload)


@pytest.mark.parametrize("purpose", ["full", "smoke"])
def test_qwen3_real_argv_keeps_existing_sampling(monkeypatch, purpose):
    _, payload = _build(monkeypatch, ROOT / "configs/ahc/qwen3_8b/ahc058.yaml", purpose)
    assert "TT_SAMPLING_PROFILE" not in payload["base_job_env"]
    assert core._arg_values(payload["train_argv"], "--rollout-temperature") == ["1.0"]
    assert core._arg_values(payload["train_argv"], "--rollout-top-p") == []
    assert core._arg_values(payload["train_argv"], "--rollout-top-k") == []


def test_unset_frozen_sampling_is_validated_without_reading_new_yaml_or_mutation(monkeypatch):
    # Compile the former unset sampling shape through the real shell. Other
    # settings stay current so this proof isolates only the sampling boundary.
    render = core.render_config_values

    def historical_values(*args, **kwargs):
        values = render(*args, **kwargs)
        values.pop("TT_SAMPLING_PROFILE", None)
        return values

    monkeypatch.setattr(core, "render_config_values", historical_values)
    _, payload = _build(monkeypatch, ROOT / "configs/ahc/qwen38_27b/ahc058.yaml")
    original = copy.deepcopy(payload)

    def unexpected_reload(*args, **kwargs):
        pytest.fail("frozen sampling validation must not read today's YAML")

    monkeypatch.setattr(core, "render_config_values", unexpected_reload)
    monkeypatch.setattr(core, "load_model_profile", unexpected_reload)
    core._validate_payload_evidence(payload)
    core._validate_model_binding(payload)
    assert payload == original
    assert payload["payload_hash"] == core.hash_object(payload, "payload_hash")
    assert payload["train_argv_hash"] == core.hash_train_argv(payload["train_argv"])
    assert "TT_SAMPLING_PROFILE" not in payload["base_job_env"]
    assert core._arg_values(payload["train_argv"], "--rollout-top-p") == []
    assert core._arg_values(payload["train_argv"], "--rollout-top-k") == []
