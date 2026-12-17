"""CPU-only proof of the default 64k launch; not an HPC memory acceptance."""

from __future__ import annotations

import os
from pathlib import Path
import json
import subprocess
import sys
from types import ModuleType, SimpleNamespace

import pytest

from tools import qwen38_27b_bridge as bridge
from tools.tt_launch import core


ROOT = Path(__file__).resolve().parents[1]
BUDGET = {
    "TT_CONTEXT_WINDOW": "65536",
    "TT_PHASE1_MAX_TOKENS": "40000",
    "ROLLOUT_MAX_RESPONSE_LEN": "65536",
}


def _build(monkeypatch, overrides=None, model="qwen38_27b"):
    monkeypatch.setattr(core, "repository_revision", lambda _root: "a" * 40)
    return core.build_launch_artifacts(
        config=ROOT / f"configs/erdos_min_overlap/{model}/erdos.yaml",
        method=ROOT / "configs/methods/dft.yaml",
        purpose="full", run_label="repB64",
        launch_run_id="00000000-0000-4000-8000-000000000001",
        run_timestamp_utc="20260907T1200Z",
        source_env={"USER": "tester", "PATH": os.environ["PATH"]},
        overrides={"SAVE_INTERVAL": "1", **(overrides or {})},
        checkpoint_stop_after=1,
    )


def test_64k_real_shell_updates_all_length_controls_and_keeps_xhigh(monkeypatch):
    spec, payload = _build(monkeypatch, {**BUDGET, "ROLLOUT_NUM_GPUS_PER_ENGINE": "2"})
    argv = payload["train_argv"]
    expected = {
        "--seq-length": "65536",
        "--sglang-context-length": "65536",
        "--tt-context-window": "65536",
        "--rollout-max-response-len": "65536",
        "--tt-phase1-max-tokens": "40000",
        "--tt-renderer-style": "qwen38_xhigh",
        "--tensor-model-parallel-size": "2",
        "--rollout-num-gpus-per-engine": "2",
        "--rollout-batch-size": "8",
        "--n-samples-per-prompt": "64",
        "--num-rollout": "50",
        "--save-interval": "1",
        "--tt-checkpoint-stop-after": "1",
    }
    for flag, value in expected.items():
        assert core._arg_values(argv, flag) == [value], flag
    for key, value in BUDGET.items():
        assert payload["base_job_env"][key] == value
        assert spec["winning_sources"][key] == "cli_override"

    # Stale budget fields must fail locally, before waiting for any GPUs.
    for flag in ("--seq-length", "--sglang-context-length", "--tt-context-window",
                 "--rollout-max-response-len", "--tt-phase1-max-tokens"):
        stale = list(argv)
        stale[stale.index(flag) + 1] = "32768"
        with pytest.raises(core.LaunchError, match=flag):
            core._assert_qwen38_model_argv(stale, values=payload["base_job_env"])


def test_default_launch_uses_64k_without_budget_overrides(monkeypatch):
    spec, payload = _build(monkeypatch)
    for key, value in BUDGET.items():
        assert payload["base_job_env"][key] == value
        assert spec["winning_sources"][key].startswith("task_profile:")
    argv = payload["train_argv"]
    assert core._arg_values(argv, "--seq-length") == ["65536"]
    assert core._arg_values(argv, "--sglang-context-length") == ["65536"]
    assert core._arg_values(argv, "--tt-phase1-max-tokens") == ["40000"]
    assert core._arg_values(argv, "--rollout-max-response-len") == ["65536"]


def test_explicit_32k_budget_remains_supported(monkeypatch):
    _, payload = _build(monkeypatch, {
        "TT_CONTEXT_WINDOW": "32768",
        "TT_PHASE1_MAX_TOKENS": "26000",
        "ROLLOUT_MAX_RESPONSE_LEN": "32768",
    })
    argv = payload["train_argv"]
    assert core._arg_values(argv, "--seq-length") == ["32768"]
    assert core._arg_values(argv, "--sglang-context-length") == ["32768"]
    assert core._arg_values(argv, "--tt-phase1-max-tokens") == ["26000"]
    assert core._arg_values(argv, "--rollout-max-response-len") == ["32768"]


def test_frozen_legacy_32k_response_cap_is_not_revalidated_as_new_budget(monkeypatch):
    _, payload = _build(monkeypatch, {
        "TT_CONTEXT_WINDOW": "32768",
        "TT_PHASE1_MAX_TOKENS": "26000",
        "ROLLOUT_MAX_RESPONSE_LEN": "32768",
    })
    argv = list(payload["train_argv"])
    context_index = argv.index("--sglang-context-length")
    del argv[context_index:context_index + 2]
    argv[argv.index("--rollout-max-response-len") + 1] = "20000"
    legacy_env = {**payload["base_job_env"], "ROLLOUT_MAX_RESPONSE_LEN": "20000"}
    assert "--sglang-context-length" not in argv
    core._assert_qwen38_model_argv(argv, values=legacy_env)


def test_64k_cli_resolves_one_round_with_full_horizon():
    argv = [
        sys.executable, "-m", "tools.tt_launch", "dry-run",
        "--config", "configs/erdos_min_overlap/qwen38_27b/erdos.yaml",
        "--method", "configs/methods/dft.yaml",
        "--purpose", "full", "--replicate", "repB64",
        "--save-interval", "1", "--checkpoint-stop-after", "1",
    ]
    for key, value in BUDGET.items():
        argv.extend(["--set", f"{key}={value}"])
    result = subprocess.run(argv, cwd=ROOT, capture_output=True, text=True, timeout=30)
    assert result.returncode == 0, result.stderr
    payload = json.loads(result.stdout)["payload"]
    for key, value in {**BUDGET, "TT_CHECKPOINT_STOP_AFTER": "1", "NUM_ROLLOUT": "50",
                       "SAVE_INTERVAL": "1", "TT_GROUPS_PER_BATCH": "8", "TT_GROUP_SIZE": "64"}.items():
        assert payload["base_job_env"][key] == value
    assert core._arg_values(payload["train_argv"], "--tt-renderer-style") == ["qwen38_xhigh"]


@pytest.mark.parametrize("model", ["qwen3_8b", "qwen38_27b"])
@pytest.mark.parametrize("overrides,match", [
    ({**BUDGET, "ROLLOUT_MAX_RESPONSE_LEN": "32768"}, "ROLLOUT_MAX_RESPONSE_LEN"),
    ({**BUDGET, "TT_CONTEXT_WINDOW": "0"}, "positive"),
    ({**BUDGET, "TT_CONTEXT_WINDOW": "-1"}, "positive"),
    ({**BUDGET, "TT_PHASE1_MAX_TOKENS": "0"}, "positive"),
    ({**BUDGET, "TT_PHASE1_MAX_TOKENS": "-1"}, "positive"),
    ({**BUDGET, "ROLLOUT_MAX_RESPONSE_LEN": "0"}, "positive"),
    ({**BUDGET, "ROLLOUT_MAX_RESPONSE_LEN": "-1"}, "positive"),
    ({**BUDGET, "TT_CONTEXT_BUFFER": "-1"}, "nonnegative"),
    ({**BUDGET, "TT_CONTEXT_BUFFER": "25536"}, "leave room"),
    ({**BUDGET, "TT_PHASE1_MAX_TOKENS": "65536"}, "leave room"),
    ({**BUDGET, "TT_PHASE1_MAX_TOKENS": "invalid"}, "integers"),
])
def test_rejects_inconsistent_budget_before_gpu_launch(monkeypatch, model, overrides, match):
    with pytest.raises(core.LaunchError, match=match):
        _build(monkeypatch, overrides, model)


@pytest.mark.parametrize("model", ["qwen3_8b", "qwen38_27b"])
@pytest.mark.parametrize("response", ["30000", "42000", "65536"])
@pytest.mark.parametrize("buffer", ["0", "64"])
def test_qwen_cli_budget_overrides_propagate_independent_caps(monkeypatch, model, response, buffer):
    overrides = {
        "TT_CONTEXT_WINDOW": "49152",
        "TT_PHASE1_MAX_TOKENS": "30000",
        "ROLLOUT_MAX_RESPONSE_LEN": response,
        "TT_CONTEXT_BUFFER": buffer,
    }
    spec, payload = _build(monkeypatch, overrides, model)
    for key, value in overrides.items():
        assert payload["base_job_env"][key] == value
        assert spec["winning_sources"][key] == "cli_override"
    for flag, value in {
        "--seq-length": "49152",
        "--sglang-context-length": "49152",
        "--tt-context-window": "49152",
        "--tt-phase1-max-tokens": "30000",
        "--rollout-max-response-len": response,
        "--tt-context-buffer": buffer,
    }.items():
        assert core._arg_values(payload["train_argv"], flag) == [value], flag


def test_qwen3_bridge060_budget_override_emits_one_sequence_length(monkeypatch):
    _, payload = _build(monkeypatch, {
        "TT_BRIDGE060_RUNTIME": "1",
        "TT_CONTEXT_WINDOW": "49152",
        "TT_PHASE1_MAX_TOKENS": "30000",
        "ROLLOUT_MAX_RESPONSE_LEN": "42000",
        "TT_CONTEXT_BUFFER": "64",
    }, "qwen3_8b")
    assert core._arg_values(payload["train_argv"], "--seq-length") == ["49152"]
    assert core._arg_values(payload["train_argv"], "--sglang-context-length") == ["49152"]


@pytest.mark.parametrize("length", [1, 16384, 32768, 49152, 65536, 131072])
def test_bridge_finalization_preserves_requested_sequence_length(monkeypatch, tmp_path, length):
    args = SimpleNamespace(**{**bridge.EXPECTED_RUNTIME, "seq_length": length},
                           hf_checkpoint=str(tmp_path))

    class FakeProvider:
        def finalize(self):
            pass

        def provide(self, **kwargs):
            assert self.seq_length == length
            return self

    target = FakeProvider()
    megatron = ModuleType("megatron")
    megatron_bridge = ModuleType("megatron.bridge")
    training = ModuleType("megatron.training")
    training.get_args = lambda: args
    megatron_bridge.AutoBridge = SimpleNamespace(
        from_hf_pretrained=lambda *a, **kw: SimpleNamespace(
            to_megatron_provider=lambda **kw: target,
        ),
    )
    for name, module in (("megatron", megatron), ("megatron.bridge", megatron_bridge),
                         ("megatron.training", training)):
        monkeypatch.setitem(sys.modules, name, module)
    from slime.utils import qwen38_artifact
    monkeypatch.setattr(qwen38_artifact, "validate_shared_artifact", lambda _: {})
    monkeypatch.setattr(bridge, "_PROVIDER", None)
    monkeypatch.setenv("WORLD_SIZE", "8")
    assert bridge.qwen38_27b_bridge_model_provider(pg_collection=object()) is target
    assert target.seq_length == length


@pytest.mark.parametrize("length", [0, -1, None, "32768", 1.5, True])
def test_bridge_rejects_nonpositive_or_noninteger_sequence_length(monkeypatch, length):
    monkeypatch.setenv("WORLD_SIZE", "8")
    args = SimpleNamespace(**{**bridge.EXPECTED_RUNTIME, "seq_length": length})
    with pytest.raises(RuntimeError, match="seq_length"):
        bridge._require_runtime(args)
