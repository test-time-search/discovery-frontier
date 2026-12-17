"""Formal launches do not expose Slime's partial-generation reuse feature."""

import os
from pathlib import Path

import pytest

from scripts.config.yaml_to_shell_exports import load_config_mapping
from tools.tt_launch import core

ROOT = Path(__file__).resolve().parents[1]


def test_experiment_catalog_has_no_partial_rollout_setting():
    configs = [
        path for path in (ROOT / "configs").rglob("*.yaml")
        if not {"archive", "methods", "models", "purposes", "execution_backends"}.intersection(path.relative_to(ROOT / "configs").parts)
    ]
    assert configs
    for config in configs:
        assert "TT_PARTIAL_ROLLOUT" not in load_config_mapping(config), config


@pytest.mark.parametrize("value", ["true", "false"])
def test_removed_partial_rollout_yaml_key_is_rejected(tmp_path, value):
    config = tmp_path / "experiment.yaml"
    config.write_text(f"TT_PARTIAL_ROLLOUT: {value}\n", encoding="utf-8")
    with pytest.raises(ValueError, match="Unknown keys.*TT_PARTIAL_ROLLOUT"):
        load_config_mapping(config)


@pytest.mark.parametrize("model", ["qwen3_8b", "qwen38_27b"])
@pytest.mark.parametrize("purpose,evidence_enabled", [("full", False), ("full", True), ("smoke", False)])
def test_real_launch_needs_no_partial_rollout_setting(monkeypatch, model, purpose, evidence_enabled):
    monkeypatch.setattr(core, "repository_revision", lambda root: "a" * 40)
    render = core.render_config_values
    monkeypatch.setattr(core, "render_config_values", lambda *a, **kw: {
        **render(*a, **kw), "TT_EVIDENCE_ENABLED": str(evidence_enabled),
    })
    spec, payload = core.build_launch_artifacts(
        config=ROOT / f"configs/erdos_min_overlap/{model}/erdos.yaml",
        method=ROOT / "configs/methods/dft.yaml",
        purpose=purpose,
        run_label="repNoPart",
        launch_run_id="00000000-0000-4000-8000-000000000001",
        run_timestamp_utc="20260912T1200Z",
        source_env={"USER": "tester", "PATH": os.environ["PATH"]},
    )
    assert "TT_PARTIAL_ROLLOUT" not in payload["base_job_env"]
    assert "--partial-rollout" not in payload["train_argv"]
    assert spec["invariants"]["partial_rollout"] is False
    if purpose == "full" and evidence_enabled:
        assert payload["base_job_env"]["TT_CHECKPOINT_ENABLED"] == "1"
        assert "--tt-checkpoint-enabled" in payload["train_argv"]
    core._validate_payload_evidence(payload)
