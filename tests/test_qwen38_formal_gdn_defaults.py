"""CPU-only checks of formal YAML defaults through the actual shell compiler."""

from itertools import takewhile
import os
from pathlib import Path

import pytest
import yaml

from tools.tt_launch import core


ROOT = Path(__file__).resolve().parents[1]
QWEN38_CONFIGS = sorted((ROOT / "configs").glob("*/qwen38_27b/*.yaml"))
BASE_TARGETS = ("linear_qkv", "linear_proj", "linear_fc1", "linear_fc2")
GDN_TARGETS = (*BASE_TARGETS, "in_proj", "out_proj")


def _assert_defaults(monkeypatch, config, targets):
    document = yaml.safe_load(config.read_text())
    assert document["LORA_TARGET_MODULES"] == list(targets)
    expected = {
        "LORA_ENABLED": True, "LORA_DIM": 32,
        "LORA_ALPHA": 16, "LORA_DROPOUT": 0.0,
    }
    for key, value in expected.items():
        assert document[key] == value
    monkeypatch.setattr(core, "repository_revision", lambda root: "a" * 40)
    spec, payload = core.build_launch_artifacts(
        config=config, method=ROOT / "configs/methods/dft.yaml",
        purpose="full", run_label="repGDNDef",
        launch_run_id="00000000-0000-4000-8000-000000000001",
        run_timestamp_utc="20260912T1200Z",
        source_env={"USER": "tester", "PATH": os.environ["PATH"]},
    )
    env, argv = payload["base_job_env"], payload["train_argv"]
    frozen = {key: str(value) for key, value in expected.items()}
    frozen["LORA_TARGET_MODULES"] = " ".join(targets)
    for key, value in frozen.items():
        assert env[key] == spec["resolved_values"][key] == value
        assert spec["winning_sources"][key] == f"task_profile:{config.relative_to(ROOT)}"
        assert key in spec["ownership_registry"]["spec_owned"]
    assert argv.count("--use-lora") == 1
    assert argv.count("--lora-target-modules") == 1
    start = argv.index("--lora-target-modules") + 1
    assert tuple(takewhile(lambda token: not token.startswith("--"), argv[start:])) == targets
    for flag, value in {"--lora-dim": "32", "--lora-alpha": "16", "--lora-dropout": "0.0"}.items():
        assert core._arg_values(argv, flag) == [value]
    core._validate_model_binding(payload)


def test_all_ten_formal_qwen38_profiles_are_covered():
    assert len(QWEN38_CONFIGS) == 10


@pytest.mark.parametrize("config", QWEN38_CONFIGS, ids=lambda path: f"{path.parents[1].name}/{path.name}")
def test_formal_qwen38_defaults_enable_all_six_lora_targets(monkeypatch, config):
    _assert_defaults(monkeypatch, config, GDN_TARGETS)


def test_qwen3_8b_ahc058_defaults_keep_four_targets_without_gdn(monkeypatch):
    _assert_defaults(monkeypatch, ROOT / "configs/ahc/qwen3_8b/ahc058.yaml", BASE_TARGETS)
