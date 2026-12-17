"""Formal launchers use the resolved attention-backend policy."""

import os
from pathlib import Path

import pytest

from tools.tt_launch import core


ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.parametrize("model", ["qwen3_8b", "qwen38_27b"])
@pytest.mark.parametrize("backend", [None, "fused"])
def test_attention_backend_has_one_explicit_source(monkeypatch, model, backend):
    original = core.render_config_values

    def without_backend(*args, **kwargs):
        values = original(*args, **kwargs)
        if backend is None:
            values.pop("ATTENTION_BACKEND", None)
        return values

    monkeypatch.setattr(core, "render_config_values", without_backend)
    monkeypatch.setattr(core, "repository_revision", lambda _: "a" * 40)
    kwargs = dict(
        config=ROOT / f"configs/ahc/{model}/ahc058.yaml",
        method=ROOT / "configs/methods/dft.yaml",
        purpose="full", run_label="repCheck",
        launch_run_id="00000000-0000-4000-8000-000000000001",
        run_timestamp_utc="20260917T1800Z",
        source_env={"USER": "tester", "PATH": os.environ["PATH"]},
        overrides={"ATTENTION_BACKEND": backend} if backend else {},
    )
    if backend is None:
        with pytest.raises(core.LaunchError, match="ATTENTION_BACKEND"):
            core.build_launch_artifacts(**kwargs)
        return
    _, payload = core.build_launch_artifacts(**kwargs)
    assert payload["base_job_env"]["ATTENTION_BACKEND"] == backend
    assert core._arg_values(payload["train_argv"], "--attention-backend") == [backend]


def test_training_shell_uses_only_the_resolved_attention_backend():
    source = (ROOT / "scripts/tt_train.sh").read_text()
    assert 'ATTENTION_BACKEND="${ATTENTION_BACKEND-}"' in source
    assert 'ATTENTION_BACKEND:-auto' not in source


@pytest.mark.parametrize("gpus", ["4", "3"])
def test_small_qwen38_checkpoint_segment_uses_formal_training_with_resource_validation(monkeypatch, gpus):
    monkeypatch.setattr(core, "repository_revision", lambda _: "a" * 40)
    kwargs = dict(
        config=ROOT / "configs/ahc/qwen38_27b/ahc039.yaml",
        method=ROOT / "configs/methods/lc_dft.yaml",
        purpose="full", run_label="repCheck",
        launch_run_id="00000000-0000-4000-8000-000000000002",
        run_timestamp_utc="20260917T1800Z",
        source_env={"USER": "tester", "PATH": os.environ["PATH"]},
        checkpoint_stop_after=1,
        overrides={
            "ACTOR_NUM_GPUS_PER_NODE": gpus,
            "TT_GROUPS_PER_BATCH": "1", "TT_GROUP_SIZE": "64", "TT_OVER_SAMPLING_BATCH_SIZE": "1",
            "SAVE_INTERVAL": "1", "TT_TRAINING_ACCEPTANCE": "1",
        },
    )
    if gpus == "3":
        with pytest.raises(core.LaunchError, match="divisib|divide"):
            core.build_launch_artifacts(**kwargs)
        return
    spec, payload = core.build_launch_artifacts(**kwargs)
    argv = payload["train_argv"]
    for flag, expected in {
        "--actor-num-gpus-per-node": "4", "--tensor-model-parallel-size": "2",
        "--rollout-num-gpus-per-engine": "4", "--rollout-batch-size": "1",
        "--n-samples-per-prompt": "64", "--over-sampling-batch-size": "1",
        "--attention-backend": "auto", "--tt-checkpoint-stop-after": "1",
        "--max-tokens-per-gpu": "2048", "--recompute-granularity": "full",
        "--tt-context-window": "65536", "--tt-phase1-max-tokens": "40000",
    }.items():
        assert core._arg_values(argv, flag) == [expected]
    assert payload["sampling"]["parent_count"] == 1
    assert spec["winning_sources"]["ACTOR_NUM_GPUS_PER_NODE"] == "cli_override"
    core._validate_payload_evidence(payload)
