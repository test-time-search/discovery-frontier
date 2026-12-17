"""TP legality follows GPU allocation and model dimensions, not tested choices."""

import os
from pathlib import Path

import pytest

from tools.tt_launch import core

ROOT = Path(__file__).resolve().parents[1]


BASE_TOPOLOGY = {"ACTOR_NUM_NODES": "1", "ACTOR_NUM_GPUS_PER_NODE": "8",
                 "TENSOR_MODEL_PARALLEL_SIZE": "1", "PIPELINE_MODEL_PARALLEL_SIZE": "1",
                 "CONTEXT_PARALLEL_SIZE": "1", "ROLLOUT_NUM_GPUS_PER_ENGINE": "2"}


def build(monkeypatch, model, settings):
    render = core.render_config_values
    monkeypatch.setattr(core, "render_config_values", lambda *a, **kw: {**render(*a, **kw), **settings})
    monkeypatch.setattr(core, "repository_revision", lambda root: "a" * 40)
    return core.build_launch_artifacts(
        config=ROOT / f"configs/ahc/{model}/ahc058.yaml",
        method=ROOT / "configs/methods/dft.yaml", purpose="full", run_label="repTP",
        launch_run_id="00000000-0000-4000-8000-000000000001",
        run_timestamp_utc="20260912T1200Z",
        source_env={"USER": "tester", "PATH": os.environ["PATH"]},
    )[1]


@pytest.mark.parametrize("model", ["qwen3_8b", "qwen38_27b"])
@pytest.mark.parametrize("train_tp", [1, 2, 4, 8])
@pytest.mark.parametrize("rollout_tp", [1, 2, 4, 8])
def test_real_shell_accepts_independent_dimension_compatible_tp(monkeypatch, model, train_tp, rollout_tp):
    payload = build(monkeypatch, model, {
        "TENSOR_MODEL_PARALLEL_SIZE": str(train_tp),
        "SEQUENCE_PARALLEL_ENABLED": str(train_tp != 1),
        "ROLLOUT_NUM_GPUS_PER_ENGINE": str(rollout_tp),
    })
    argv = payload["train_argv"]
    assert core._arg_values(argv, "--tensor-model-parallel-size") == [str(train_tp)]
    assert core._arg_values(argv, "--rollout-num-gpus-per-engine") == [str(rollout_tp)]
    assert ("--sequence-parallel" in argv) is (train_tp != 1)
    for flag in ("--tensor-model-parallel-size", "--rollout-num-gpus-per-engine"):
        changed = list(argv)
        changed[changed.index(flag) + 1] = "3"
        with pytest.raises(core.LaunchError):
            core._assert_canonical_argv(changed, values=payload["base_job_env"])


@pytest.mark.parametrize("key", ["TENSOR_MODEL_PARALLEL_SIZE", "ROLLOUT_NUM_GPUS_PER_ENGINE"])
@pytest.mark.parametrize("value", ["0", "-1", "1.5", "bad", "", "3", "16"])
def test_invalid_tp_or_insufficient_gpus_rejected(key, value):
    with pytest.raises(core.LaunchError, match=key):
        core._validate_qwen_parallel_resources({**BASE_TOPOLOGY, key: value})


@pytest.mark.parametrize("key", ["TENSOR_MODEL_PARALLEL_SIZE", "ROLLOUT_NUM_GPUS_PER_ENGINE"])
def test_tp_must_fit_configured_four_gpu_job(key):
    with pytest.raises(core.LaunchError, match=key):
        core._validate_qwen_parallel_resources({**BASE_TOPOLOGY, "ACTOR_NUM_GPUS_PER_NODE": "4", key: "8"})


@pytest.mark.parametrize("model", ["qwen3_8b", "qwen38_27b"])
def test_model_dimensions_reject_even_when_gpu_count_is_divisible(monkeypatch, model):
    # Divisible resource counts are insufficient: 27B has 24 query heads,
    # which cannot be split across TP32. Qwen3's 32 heads cannot use TP3.
    settings = {"ACTOR_NUM_GPUS_PER_NODE": "32", "ROLLOUT_NUM_GPUS_PER_ENGINE": "32"}
    with pytest.raises(core.LaunchError, match="num-attention-heads|num-query-groups"):
        if model == "qwen3_8b":
            # TP3 fits six GPUs but cannot split this model's 32 query heads.
            settings = {"ACTOR_NUM_GPUS_PER_NODE": "6", "TENSOR_MODEL_PARALLEL_SIZE": "3",
                        "ROLLOUT_NUM_GPUS_PER_ENGINE": "3", "IS_TRAINING": "False"}
        build(monkeypatch, model, settings)


def dimension_argv(*, tp="3", heads="12", kv="3", ffn="18"):
    return ["--tensor-model-parallel-size", tp, "--rollout-num-gpus-per-engine", tp,
            "--num-attention-heads", heads, "--num-query-groups", kv, "--ffn-hidden-size", ffn]


def test_dimensions_are_read_from_argv_not_a_model_table():
    core._assert_qwen_parallel_dimensions(dimension_argv(), values={"MODEL_ID": "qwen3_8b"})


@pytest.mark.parametrize("dimensions,match", [
    ({"heads": "10"}, "num-attention-heads"),
    ({"ffn": "17"}, "ffn-hidden-size"),
    ({"kv": "2"}, "num-query-groups"),
])
def test_incompatible_compiled_dimensions_rejected(dimensions, match):
    with pytest.raises(core.LaunchError, match=match):
        core._assert_qwen_parallel_dimensions(dimension_argv(**dimensions), values={"MODEL_ID": "qwen3_8b"})


def test_kv_replication_is_legal_when_tp_exceeds_kv_heads():
    core._assert_qwen_parallel_dimensions(
        dimension_argv(tp="8", heads="24", kv="4", ffn="17408"),
        values={"MODEL_ID": "qwen38_27b"},
    )
