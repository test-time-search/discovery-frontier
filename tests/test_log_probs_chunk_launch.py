"""Exercise the real YAML codec and shell compiler for log-prob chunk sizing."""

import os
from pathlib import Path

import pytest

from scripts.config.yaml_to_shell_exports import load_config_mapping, render_config_values
from tools.tt_launch import core

ROOT = Path(__file__).resolve().parents[1]
KEY = "TT_LOG_PROBS_CHUNK_SIZE"
FLAG = "--log-probs-chunk-size"


def build(monkeypatch, tmp_path, model, value="2048", *, omitted=False):
    config = ROOT / f"configs/erdos_min_overlap/{model}/erdos.yaml"
    # Redirect only the file read: use the real codec, not injected rendered keys.
    contents = config.read_text(encoding="utf-8")
    lines = [line for line in contents.splitlines() if not line.startswith(f"{KEY}:")]
    if not omitted:
        lines.append(f"{KEY}: {value}")
    test_config = tmp_path / "experiment.yaml"
    test_config.write_text("\n".join(lines) + "\n", encoding="utf-8")
    monkeypatch.setattr(core, "render_config_values", lambda path, **kw: render_config_values(test_config, **kw))
    monkeypatch.setattr(core, "repository_revision", lambda root: "a" * 40)
    return core.build_launch_artifacts(
        config=config, method=ROOT / "configs/methods/dft.yaml",
        purpose="full", run_label="repChunk",
        launch_run_id="00000000-0000-4000-8000-000000000001",
        run_timestamp_utc="20260912T1200Z",
        source_env={"USER": "tester", "PATH": os.environ["PATH"], KEY: "999"},
    )


@pytest.mark.parametrize("model", ["qwen3_8b", "qwen38_27b"])
@pytest.mark.parametrize("value", ["-1", "0", "1", "512", "2048", "4096", "32768"])
def test_yaml_value_reaches_exactly_one_runtime_flag(monkeypatch, tmp_path, model, value):
    spec, payload = build(monkeypatch, tmp_path, model, value)
    assert payload["base_job_env"][KEY] == value
    assert spec["winning_sources"][KEY].startswith("task_profile:")
    assert core._arg_values(payload["train_argv"], FLAG) == [value]
    core._validate_payload_evidence(payload)


@pytest.mark.parametrize("value", ["true", "1.5", '""', "nan", '"1 2"'])
def test_invalid_chunk_size_rejected_before_shell(monkeypatch, tmp_path, value):
    monkeypatch.setattr(core.subprocess, "run", lambda *a, **kw: pytest.fail("invalid chunk compiled"))
    with pytest.raises(core.LaunchError, match=KEY):
        build(monkeypatch, tmp_path, "qwen3_8b", value)


@pytest.mark.parametrize("model", ["qwen3_8b", "qwen38_27b"])
@pytest.mark.parametrize("mutation", ["missing", "different", "duplicate"])
def test_frozen_chunk_setting_cannot_drift(monkeypatch, tmp_path, model, mutation):
    _, payload = build(monkeypatch, tmp_path, model, "4096")
    argv = list(payload["train_argv"])
    position = argv.index(FLAG)
    if mutation == "missing":
        del argv[position:position + 2]
    elif mutation == "different":
        argv[position + 1] = "2048"
    else:
        argv.extend([FLAG, "4096"])
    with pytest.raises(core.LaunchError, match="log-probs-chunk-size"):
        core._assert_canonical_argv(argv, values=payload["base_job_env"])


@pytest.mark.parametrize("model", ["qwen3_8b", "qwen38_27b"])
def test_new_launch_requires_explicit_chunk_size(monkeypatch, tmp_path, model):
    with pytest.raises(core.LaunchError, match=KEY):
        build(monkeypatch, tmp_path, model, omitted=True)


def test_all_active_model_yamls_expose_the_chunk_field():
    configs = [p for p in (ROOT / "configs").glob("*/*/*.yaml") if p.parent.name in {"qwen3_8b", "qwen38_27b"}]
    assert configs
    for path in configs:
        assert type(load_config_mapping(path)[KEY]) is int, path
