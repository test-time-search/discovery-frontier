"""CPU compilation must preserve configured resources and sampling counts."""
from dataclasses import replace
import os
from pathlib import Path

import pytest

from tools.tt_launch import core

ROOT = Path(__file__).resolve().parents[1]


def build(monkeypatch, *, model="qwen38_27b", yaml_values=None, overrides=None, r_target=None):
    render = core.render_config_values
    monkeypatch.setattr(core, "render_config_values", lambda *a, **kw: {**render(*a, **kw), **(yaml_values or {})})
    monkeypatch.setattr(core, "repository_revision", lambda root: "a" * 40)
    if r_target is not None:
        load = core.load_method_profile

        def method(*args, **kwargs):
            path, profile = load(*args, **kwargs)
            return path, replace(profile, quality=replace(profile.quality, r_target=r_target))

        monkeypatch.setattr(core, "load_method_profile", method)
    return core.build_launch_artifacts(
        config=ROOT / f"configs/ahc/{model}/ahc058.yaml",
        method=ROOT / "configs/methods/dft.yaml", purpose="full", run_label="repConfig",
        launch_run_id="00000000-0000-4000-8000-000000000001",
        run_timestamp_utc="20260912T1000Z",
        source_env={"USER": "tester", "PATH": os.environ["PATH"]}, overrides=overrides or {},
    )


def assert_bound(payload, key, flag, value):
    assert payload["base_job_env"][key] == str(value)
    assert core._arg_values(payload["train_argv"], flag) == [str(value)]
    core._validate_payload_evidence(payload)
    argv = list(payload["train_argv"])
    argv[argv.index(flag) + 1] = "999"
    with pytest.raises(core.LaunchError):
        core._assert_canonical_argv(argv, values=payload["base_job_env"])


@pytest.mark.parametrize("count", [4, 8])
def test_qwen38_actor_gpu_count_is_from_yaml(monkeypatch, count):
    _, payload = build(monkeypatch, yaml_values={"ACTOR_NUM_GPUS_PER_NODE": str(count)})
    assert_bound(payload, "ACTOR_NUM_GPUS_PER_NODE", "--actor-num-gpus-per-node", count)


@pytest.mark.parametrize("source", ["yaml", "cli"])
@pytest.mark.parametrize("budget", [4096, 32768])
def test_qwen38_training_budget_is_configurable(monkeypatch, source, budget):
    settings = {"TT_TRAIN_MAX_TOKENS_PER_GPU": str(budget)}
    _, payload = build(monkeypatch, **{"yaml_values" if source == "yaml" else "overrides": settings})
    assert_bound(payload, "TT_TRAIN_MAX_TOKENS_PER_GPU", "--max-tokens-per-gpu", budget)


@pytest.mark.parametrize("key", ["ACTOR_NUM_GPUS_PER_NODE", "TT_TRAIN_MAX_TOKENS_PER_GPU"])
@pytest.mark.parametrize("value", ["0", "-1", "1.5", "bad", ""])
def test_nonpositive_or_noninteger_resources_still_rejected(monkeypatch, key, value):
    with pytest.raises(core.LaunchError, match=key):
        build(monkeypatch, yaml_values={key: value})


@pytest.mark.parametrize("model", ["qwen3_8b", "qwen38_27b"])
@pytest.mark.parametrize("parents,children,oversampling", [(4, 64, 8), (2, 32, 4), (8, 16, 8)])
def test_configured_sampling_reaches_payload_and_argv(monkeypatch, model, parents, children, oversampling):
    settings = {"TT_GROUPS_PER_BATCH": str(parents), "TT_GROUP_SIZE": str(children), "TT_OVER_SAMPLING_BATCH_SIZE": str(oversampling)}
    spec, payload = build(monkeypatch, model=model, yaml_values=settings, r_target=children)
    expected = {"parent_count": parents, "samples_per_parent": children, "over_sampling_batch_size": oversampling}
    assert spec["sampling"] == payload["sampling"] == expected
    for key, flag, value in [
        ("TT_GROUPS_PER_BATCH", "--rollout-batch-size", parents),
        ("TT_GROUP_SIZE", "--n-samples-per-prompt", children),
        ("TT_OVER_SAMPLING_BATCH_SIZE", "--over-sampling-batch-size", oversampling),
    ]:
        assert_bound(payload, key, flag, value)


@pytest.mark.parametrize("position", [0, 1, 2])
@pytest.mark.parametrize("value", ["0", "-1", "1.5", "bad"])
def test_invalid_sampling_counts_still_rejected(monkeypatch, position, value):
    counts = ["8", "64", "8"]
    counts[position] = value
    settings = dict(zip(("TT_GROUPS_PER_BATCH", "TT_GROUP_SIZE", "TT_OVER_SAMPLING_BATCH_SIZE"), counts))
    with pytest.raises(core.LaunchError, match="sampling value"):
        build(monkeypatch, yaml_values=settings)


def test_sampling_must_match_dft_method_parameter(monkeypatch):
    with pytest.raises(core.LaunchError, match="independently configured sampling"):
        build(monkeypatch, r_target=32)


def test_existing_yaml_defaults_unchanged(monkeypatch):
    _, payload = build(monkeypatch)
    assert payload["sampling"] == {"parent_count": 8, "samples_per_parent": 64, "over_sampling_batch_size": 8}
    assert core._arg_values(payload["train_argv"], "--actor-num-gpus-per-node") == ["8"]
    assert core._arg_values(payload["train_argv"], "--max-tokens-per-gpu") == ["2048"]
