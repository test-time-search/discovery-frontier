"""Frozen single-variable performance controls; no GPU acceptance claims."""

import pytest

from test_qwen3_bridge060_runtime import TRIAL, build
from tools.tt_launch import core


@pytest.mark.parametrize("tp,concurrency", [("1", "32"), ("2", "64")])
def test_equal_global_concurrency_is_frozen(monkeypatch, tp, concurrency):
    spec, payload = build(monkeypatch, {
        **TRIAL, "ROLLOUT_NUM_GPUS_PER_ENGINE": tp,
        "TT_SGLANG_SERVER_CONCURRENCY": concurrency,
    })
    argv = payload["train_argv"]
    assert core._arg_values(argv, "--sglang-server-concurrency") == [concurrency]
    assert core._arg_values(argv, "--rollout-num-gpus-per-engine") == [tp]
    assert int(concurrency) * 8 // int(tp) == 256
    assert spec["winning_sources"]["TT_SGLANG_SERVER_CONCURRENCY"] == "cli_override"
    assert "TT_SGLANG_SERVER_CONCURRENCY" in spec["ownership_registry"]["spec_owned"]


def test_p2c_and_training_budget_bind_exactly(monkeypatch):
    _, payload = build(monkeypatch, {
        **TRIAL, "TT_SGLANG_ROUTER_POLICY": "power_of_two",
        "TT_TRAIN_MAX_TOKENS_PER_GPU": "32768",
    })
    argv = payload["train_argv"]
    for flag, value in [("--sglang-router-policy", "power_of_two"),
                        ("--max-tokens-per-gpu", "32768"),
                        ("--recompute-granularity", "full"),
                        ("--tt-context-window", "32768"),
                        ("--tt-phase1-max-tokens", "25000"),
                        ("--rollout-max-response-len", "32768")]:
        assert core._arg_values(argv, flag) == [value]


@pytest.mark.parametrize("key", ["TT_SGLANG_SERVER_CONCURRENCY", "TT_TRAIN_MAX_TOKENS_PER_GPU"])
@pytest.mark.parametrize("value", ["0", "-1", "1.5", "nan", "", "32 64"])
def test_invalid_performance_overrides_rejected(monkeypatch, key, value):
    with pytest.raises(core.LaunchError, match=key):
        build(monkeypatch, {**TRIAL, key: value})


@pytest.mark.parametrize("key,flag,value", [
    ("TT_SGLANG_SERVER_CONCURRENCY", "--sglang-server-concurrency", "32"),
    ("TT_TRAIN_MAX_TOKENS_PER_GPU", "--max-tokens-per-gpu", "32768"),
])
def test_payload_rejects_drift_and_duplicate_flags(monkeypatch, key, flag, value):
    _, payload = build(monkeypatch, {**TRIAL, key: value})
    argv = payload["train_argv"].copy()
    argv[argv.index(flag) + 1] = "1"
    with pytest.raises(core.LaunchError, match=key):
        core._assert_qwen_trial_argv(argv, values=payload["base_job_env"])
    with pytest.raises(core.LaunchError, match=key):
        core._assert_qwen_trial_argv(payload["train_argv"] + [flag, value], values=payload["base_job_env"])


def test_ambient_performance_overrides_do_not_change_payload(monkeypatch):
    expected = build(monkeypatch, TRIAL)
    assert build(monkeypatch, TRIAL, ambient={
        "TT_SGLANG_SERVER_CONCURRENCY": "999", "TT_TRAIN_MAX_TOKENS_PER_GPU": "999",
    }) == expected


def test_training_packing_uses_canonical_bridge_runtime(monkeypatch):
    key = "TT_TRAIN_MAX_TOKENS_PER_GPU"
    spec, payload = build(monkeypatch, {key: "32"})
    assert core._arg_values(payload["train_argv"], "--max-tokens-per-gpu") == ["32"]
    assert payload["base_job_env"]["TT_BRIDGE060_RUNTIME"] == "1"
    assert spec["winning_sources"]["TT_BRIDGE060_RUNTIME"] == "canonical_runtime:bridge060"


def test_concurrency_override_does_not_change_canonical_bridge_runtime(monkeypatch):
    spec, payload = build(monkeypatch, {"TT_SGLANG_SERVER_CONCURRENCY": "32"})
    assert core._arg_values(payload["train_argv"], "--sglang-server-concurrency") == ["32"]
    assert payload["base_job_env"]["TT_BRIDGE060_RUNTIME"] == "1"
    assert core._arg_values(payload["train_argv"], "--train-env-vars") == [core.BRIDGE060_TRAIN_ENV_JSON]
    assert spec["winning_sources"]["TT_BRIDGE060_RUNTIME"] == "canonical_runtime:bridge060"
    assert spec["winning_sources"]["TT_SGLANG_SERVER_CONCURRENCY"] == "cli_override"
