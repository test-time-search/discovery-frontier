"""Real YAML -> frozen launch -> real shell argv, without GPU work."""

import os
from pathlib import Path

import pytest

from scripts.config.yaml_to_shell_exports import load_config_mapping, render_config_values
from tools.tt_launch import core

ROOT = Path(__file__).resolve().parents[1]
TRAIN = "TT_TRAIN_MAX_TOKENS_PER_GPU"
LOGPROB = "TT_LOG_PROBS_MAX_TOKENS_PER_GPU"
GRANULARITY = "TT_RECOMPUTE_GRANULARITY"
METHOD = "TT_RECOMPUTE_METHOD"
LAYERS = "TT_RECOMPUTE_NUM_LAYERS"
ROUTER = "TT_SGLANG_ROUTER_POLICY"
KEYS = (TRAIN, LOGPROB, GRANULARITY, METHOD, LAYERS, ROUTER)


def build(monkeypatch, tmp_path, model="qwen3_8b", changes=None, *, omit=False):
    config = ROOT / f"configs/erdos_min_overlap/{model}/erdos.yaml"
    changes = changes or {}
    removed = KEYS if omit else changes
    lines = [s for s in config.read_text().splitlines() if s.split(":", 1)[0] not in removed]
    lines += [f"{key}: {value}" for key, value in changes.items()]
    yaml = tmp_path / "packing.yaml"
    yaml.write_text("\n".join(lines) + "\n")
    monkeypatch.setattr(core, "render_config_values", lambda path, **kw: render_config_values(yaml, **kw))
    monkeypatch.setattr(core, "repository_revision", lambda root: "a" * 40)
    return core.build_launch_artifacts(
        config=config, method=ROOT / "configs/methods/dft.yaml", purpose="full", run_label="repPacking",
        launch_run_id="00000000-0000-4000-8000-000000000001", run_timestamp_utc="20260912T1200Z",
        source_env={"USER": "tester", "PATH": os.environ["PATH"], TRAIN: "999", LOGPROB: "999", ROUTER: "cache_aware"},
    )


@pytest.mark.parametrize("model", ["qwen3_8b", "qwen38_27b"])
@pytest.mark.parametrize("training,forward", [(2048, "null"), (4096, 8192), (32768, 4096), (12345, 54321)])
def test_independent_budgets_reach_actual_argv(monkeypatch, tmp_path, model, training, forward):
    spec, payload = build(monkeypatch, tmp_path, model, {TRAIN: training, LOGPROB: forward})
    assert core._arg_values(payload["train_argv"], "--max-tokens-per-gpu") == [str(training)]
    assert core._arg_values(payload["train_argv"], "--log-probs-max-tokens-per-gpu") == ([] if forward == "null" else [str(forward)])
    assert spec["winning_sources"][TRAIN].startswith("task_profile:")
    core._validate_payload_evidence(payload)


@pytest.mark.parametrize("model", ["qwen3_8b", "qwen38_27b"])
@pytest.mark.parametrize("granularity,method,layers", [
    ("full", "uniform", 3), ("full", "block", 7),
    ("selective", "null", "null"), ("none", "null", "null"),
])
def test_recompute_strategy_maps_to_native_flags(monkeypatch, tmp_path, model, granularity, method, layers):
    _, payload = build(monkeypatch, tmp_path, model, {GRANULARITY: granularity, METHOD: method, LAYERS: layers})
    flags = payload["train_argv"]
    assert core._arg_values(flags, "--recompute-granularity") == ([] if granularity == "none" else [granularity])
    assert core._arg_values(flags, "--recompute-method") == ([method] if granularity == "full" else [])
    assert core._arg_values(flags, "--recompute-num-layers") == ([str(layers)] if granularity == "full" else [])


@pytest.mark.parametrize("model", ["qwen3_8b", "qwen38_27b"])
@pytest.mark.parametrize("policy", ["round_robin", "power_of_two", "cache_aware"])
def test_router_yaml_reaches_native_flag(monkeypatch, tmp_path, model, policy):
    spec, payload = build(monkeypatch, tmp_path, model, {ROUTER: policy})
    assert core._arg_values(payload["train_argv"], "--sglang-router-policy") == [policy]
    assert spec["winning_sources"][ROUTER].startswith("task_profile:")


@pytest.mark.parametrize("key,value", [
    (TRAIN, 0), (TRAIN, -1), (TRAIN, "true"), (TRAIN, 1.5),
    (LOGPROB, 0), (LOGPROB, -1), (LOGPROB, "false"), (LOGPROB, "nan"),
    (GRANULARITY, "typo"), (METHOD, "typo"), (LAYERS, -1), (LAYERS, "true"),
    (GRANULARITY, "selective"), (GRANULARITY, "none"), (ROUTER, "typo"),
])
def test_bad_type_or_inactive_combination_rejected_before_shell(monkeypatch, tmp_path, key, value):
    monkeypatch.setattr(core.subprocess, "run", lambda *a, **kw: pytest.fail("invalid configuration compiled"))
    with pytest.raises(core.LaunchError, match="TT_"):
        build(monkeypatch, tmp_path, changes={key: value})


@pytest.mark.parametrize("flag", ["--max-tokens-per-gpu", "--log-probs-max-tokens-per-gpu",
    "--recompute-granularity", "--recompute-method", "--recompute-num-layers", "--sglang-router-policy"])
@pytest.mark.parametrize("mutation", ["missing", "duplicate", "drift"])
def test_frozen_setting_is_not_silently_overridden(monkeypatch, tmp_path, flag, mutation):
    _, payload = build(monkeypatch, tmp_path, changes={LOGPROB: 8192})
    argv = list(payload["train_argv"])
    i = argv.index(flag)
    if mutation == "missing":
        del argv[i:i + 2]
    elif mutation == "duplicate":
        argv.extend([flag, argv[i + 1]])
    else:
        argv[i + 1] = "unexpected"
    with pytest.raises(core.LaunchError, match=flag):
        core._assert_canonical_argv(argv, values=payload["base_job_env"])


@pytest.mark.parametrize("model", ["qwen3_8b", "qwen38_27b"])
def test_omitted_scientific_fields_are_rejected(monkeypatch, tmp_path, model):
    with pytest.raises(core.LaunchError, match="missing required key.*TT_RECOMPUTE_GRANULARITY"):
        build(monkeypatch, tmp_path, model, omit=True)


def test_all_task_yamls_expose_explicit_experiment_settings():
    paths = [p for p in (ROOT / "configs").glob("*/*/*.yaml") if p.parent.name in {"qwen3_8b", "qwen38_27b"}]
    assert len(paths) == 20
    for path in paths:
        values = load_config_mapping(path)
        is_8b = path.parent.name == "qwen3_8b"
        forward_budget = (65536 if path.parent.parent.name == "ahc" else 32768) if is_8b else None
        assert {key: values[key] for key in KEYS} == {
            TRAIN: 40960 if is_8b else 2048, LOGPROB: forward_budget,
            GRANULARITY: "full", METHOD: "uniform", LAYERS: 1, ROUTER: "round_robin",
        }, path


def test_null_forward_budget_cannot_be_overridden_in_argv(monkeypatch, tmp_path):
    _, payload = build(monkeypatch, tmp_path)
    with pytest.raises(core.LaunchError, match="log-probs-max-tokens-per-gpu"):
        core._assert_canonical_argv(
            [*payload["train_argv"], "--log-probs-max-tokens-per-gpu", "8192"],
            values=payload["base_job_env"],
        )


def test_disabled_recompute_cannot_be_reenabled_in_argv(monkeypatch, tmp_path):
    _, payload = build(monkeypatch, tmp_path, changes={GRANULARITY: "none", METHOD: "null", LAYERS: "null"})
    with pytest.raises(core.LaunchError, match="recompute-granularity"):
        core._assert_canonical_argv(
            [*payload["train_argv"], "--recompute-granularity", "full"], values=payload["base_job_env"],
        )
