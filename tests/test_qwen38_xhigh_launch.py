"""Reasoning and sampling regression checks; no historical parameter snapshots."""

from __future__ import annotations

import os
from pathlib import Path

import pytest

from tools.tt_launch import core


ROOT = Path(__file__).resolve().parents[1]
XHIGH_TRIAL = {
    "TT_CONTEXT_WINDOW": "65536",
    "TT_PHASE1_MAX_TOKENS": "40000",
    "ROLLOUT_MAX_RESPONSE_LEN": "65536",
    "TT_REASONING_EFFORT": "xhigh",
    "TT_SAMPLING_PROFILE": "qwen38_thinking",
    "TENSOR_MODEL_PARALLEL_SIZE": "2",
    "ROLLOUT_NUM_GPUS_PER_ENGINE": "2",
    "LORA_TARGET_MODULES": "linear_qkv linear_proj linear_fc1 linear_fc2 in_proj out_proj",
    "TT_SGLANG_MEM_FRACTION_STATIC": "0.85",
    "TT_SGLANG_ROUTER_POLICY": "round_robin",
    "TT_GENERATION_DIAGNOSTICS": "1",
}


@pytest.mark.parametrize("config", [
    "configs/ahc/qwen38_27b/ahc058.yaml",
    "configs/gpu_mode/qwen38_27b/trimul.yaml",
])
def test_only_effort_changes_relative_to_same_medium_trial(monkeypatch, config):
    monkeypatch.setattr(core, "repository_revision", lambda root: "a" * 40)
    kwargs = dict(
        config=ROOT / config,
        method=ROOT / "configs/methods/dft.yaml", purpose="full", run_label="repXH",
        launch_run_id="00000000-0000-4000-8000-000000000001",
        run_timestamp_utc="20250101T0000Z",
        source_env={"USER": "tester", "PATH": os.environ["PATH"]}, checkpoint_stop_after=1,
    )
    _, xhigh = core.build_launch_artifacts(**kwargs, overrides={"SAVE_INTERVAL": "1", **XHIGH_TRIAL})
    _, medium = core.build_launch_artifacts(
        **kwargs, overrides={"SAVE_INTERVAL": "1", **XHIGH_TRIAL, "TT_REASONING_EFFORT": "medium"},
    )
    assert ["qwen38_medium" if arg == "qwen38_xhigh" else arg for arg in xhigh["train_argv"]] == medium["train_argv"]
    changed = {key for key in xhigh["base_job_env"] if xhigh["base_job_env"][key] != medium["base_job_env"][key]}
    assert changed == {"TT_REASONING_EFFORT", "MODEL_RENDERER_STYLE"}


@pytest.fixture
def build(monkeypatch):
    monkeypatch.setattr(core, "repository_revision", lambda root: "a" * 40)

    def resolve(overrides=None, *, model="qwen38_27b", ambient=None, historical_sampling=False):
        with monkeypatch.context() as context:
            if historical_sampling:
                render = core.render_config_values

                def historical_values(*args, **kwargs):
                    values = render(*args, **kwargs)
                    values.pop("TT_SAMPLING_PROFILE", None)
                    return values

                context.setattr(core, "render_config_values", historical_values)
            return core.build_launch_artifacts(
                config=ROOT / f"configs/ahc/{model}/ahc058.yaml",
                method=ROOT / "configs/methods/dft.yaml", purpose="full", run_label="repXS",
                launch_run_id="00000000-0000-4000-8000-000000000002",
                run_timestamp_utc="20250101T0000Z",
                source_env={"USER": "tester", "PATH": os.environ["PATH"], **(ambient or {})},
                overrides=overrides or {},
            )

    return resolve


def test_sampling_only_changes_explicit_flags_and_owned_setting(build):
    _, old = build(historical_sampling=True)
    spec, new = build({"TT_SAMPLING_PROFILE": "qwen38_thinking"})
    env = dict(new["base_job_env"])
    assert env.pop("TT_SAMPLING_PROFILE") == "qwen38_thinking"
    assert env == old["base_job_env"]
    argv = list(new["train_argv"])
    for flag in ("--rollout-top-p", "--rollout-top-k"):
        index = argv.index(flag)
        del argv[index:index + 2]
    assert argv == old["train_argv"]
    assert spec["winning_sources"]["TT_SAMPLING_PROFILE"] == "cli_override"
    assert "TT_SAMPLING_PROFILE" in spec["ownership_registry"]["spec_owned"]


@pytest.mark.parametrize("model,overrides", [
    ("qwen38_27b", {}), ("qwen38_27b", {"TT_REASONING_EFFORT": "medium"}),
    ("qwen3_8b", {}),
])
def test_old_sampling_and_ambient_isolation(build, model, overrides):
    expected = build(overrides, model=model, historical_sampling=True)
    assert build(overrides, model=model, historical_sampling=True, ambient={
        "TT_SAMPLING_PROFILE": "qwen38_thinking",
    }) == expected
    payload = expected[1]
    for flag in ("--rollout-top-p", "--rollout-top-k"):
        assert core._arg_values(payload["train_argv"], flag) == []
    assert "TT_SAMPLING_PROFILE" not in payload["base_job_env"]
    core._validate_model_binding(payload)


@pytest.mark.parametrize("model,profile", [
    ("qwen3_8b", "qwen38_thinking"), ("qwen38_27b", "unknown"),
    ("qwen38_27b", ""),
])
def test_sampling_override_rejects_wrong_model_or_profile(build, model, profile):
    with pytest.raises(core.LaunchError, match="TT_SAMPLING_PROFILE"):
        build({"TT_SAMPLING_PROFILE": profile}, model=model)


@pytest.mark.parametrize("flag,value", [
    ("--rollout-temperature", "0.7"), ("--rollout-top-p", "1.0"),
    ("--rollout-top-k", "-1"),
])
@pytest.mark.parametrize("change", ["drift", "duplicate", "missing"])
def test_frozen_sampling_rejects_flag_tampering(build, flag, value, change):
    _, payload = build({"TT_SAMPLING_PROFILE": "qwen38_thinking"})
    argv = payload["train_argv"].copy()
    index = argv.index(flag)
    if change == "drift":
        argv[index + 1] = value
    elif change == "duplicate":
        argv.extend([flag, argv[index + 1]])
    else:
        del argv[index:index + 2]
    with pytest.raises(core.LaunchError, match="TT_SAMPLING_PROFILE"):
        core._assert_qwen38_model_argv(argv, values=payload["base_job_env"])


def test_sampling_cannot_be_removed_from_new_or_injected_into_old_payload(build):
    _, old = build(historical_sampling=True)
    _, new = build({"TT_SAMPLING_PROFILE": "qwen38_thinking"})
    for argv, env in [(new["train_argv"], old["base_job_env"]),
                      (old["train_argv"], new["base_job_env"])]:
        with pytest.raises(core.LaunchError):
            core._assert_qwen38_model_argv(argv, values=env)


def test_resume_cli_does_not_accept_sampling_override():
    from tools.tt_launch.__main__ import build_parser

    with pytest.raises(SystemExit) as error:
        build_parser().parse_args([
            "resume", "--run-dir", "/unused", "--set", "TT_SAMPLING_PROFILE=qwen38_thinking",
        ])
    assert error.value.code == 2
