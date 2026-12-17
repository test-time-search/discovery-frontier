"""The YAML codec rejects ambiguity and replaces ambient values explicitly."""

import os
from pathlib import Path
import subprocess
import sys

import pytest

from scripts.config.yaml_to_shell_exports import load_config_mapping, load_unique_yaml


ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.parametrize("text", [
    "SEED: 42\nSEED: 7\n",
    "purpose:\n  NUM_ROLLOUT: 2\n  NUM_ROLLOUT: 5\n",
    "base: &base {SEED: 42}\nprofile: {<<: *base, SEED: 7}\n",
])
def test_duplicate_yaml_keys_are_rejected(text):
    with pytest.raises(ValueError, match="Duplicate YAML key"):
        load_unique_yaml(text)


def test_experiment_loader_does_not_silently_keep_last_value(tmp_path):
    config = tmp_path / "experiment.yaml"
    config.write_text("TRAIN_LR: 2e-5\nTRAIN_LR: 4e-5\n")
    with pytest.raises(ValueError, match="TRAIN_LR.*line 2"):
        load_config_mapping(config)


def test_exported_yaml_replaces_ambient_values_and_clears_null(tmp_path):
    config = tmp_path / "experiment.yaml"
    config.write_text("TRAIN_LR: 4e-5\nIS_TRAINING: false\nSAVE_HF_PATH: null\n")
    exported = subprocess.run(
        [sys.executable, str(ROOT / "scripts/config/yaml_to_shell_exports.py"), str(config)],
        capture_output=True, text=True, check=True,
    ).stdout
    result = subprocess.run(
        ["bash", "-c", 'eval "$1"; printf "%s\\n" "$TRAIN_LR" "$IS_TRAINING" "${SAVE_HF_PATH-unset}"',
         "yaml-exports", exported],
        env={**os.environ, "TRAIN_LR": "9", "IS_TRAINING": "True", "SAVE_HF_PATH": "/ambient"},
        capture_output=True, text=True, check=True,
    )
    assert result.stdout.splitlines() == ["4e-5", "False", "unset"]


@pytest.mark.parametrize("model", ["qwen3-8B", "qwen38-27B"])
def test_standalone_model_preflight_does_not_emit_empty_configured_arguments(model):
    env = dict(os.environ)
    env.pop("TT_CONTEXT_WINDOW", None)
    env.pop("TT_LOG_PROBS_CHUNK_SIZE", None)
    result = subprocess.run(
        ["bash", "-u", "-c", 'source "$1"; printf "%s\\0" "${MODEL_ARGS[@]}"',
         "model-preflight", str(ROOT / f"scripts/models/{model}.sh")],
        env=env, capture_output=True, check=True,
    )
    tokens = result.stdout.split(b"\0")[:-1]
    assert b"" not in tokens
    assert b"--seq-length" not in tokens
    assert b"--log-probs-chunk-size" not in tokens
