from __future__ import annotations

import argparse
import ast
import hashlib
import os
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
import yaml

import tools.tt_launch.core as launch_core
from tools.tt_launch.core import build_launch_artifacts
from tools.tt_launch.method_profiles import (
    MethodProfileError,
    load_method_profile,
    method_profile_hash,
)


ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "configs/erdos_min_overlap/qwen3_8b/erdos.yaml"
MLA_CONFIG = ROOT / "configs/gpu_mode/qwen3_8b/mla_decode_nvidia.yaml"
MAX_LINEAR = ROOT / "configs/methods/lc_dft_linear_increasing.yaml"
MAX_SIGMOID = ROOT / "configs/methods/lc_dft_sigmoid_increasing.yaml"
MAX_LINEAR_FULL_SOURCE = ROOT / "configs/methods/lc_dft_linear_increasing.yaml"
MAX_SIGMOID_FULL_SOURCE = (
    ROOT / "configs/methods/lc_dft_sigmoid_increasing.yaml"
)
MAX_REVERSE_LINEAR_FULL_SOURCE = (
    ROOT / "configs/methods/lc_dft_linear_decreasing.yaml"
)
MAX_REVERSE_SIGMOID_FULL_SOURCE = (
    ROOT / "configs/methods/lc_dft.yaml"
)
FIXED_ID = "00000000-0000-4000-8000-000000000001"


def _fake_compiler(root, values, derived, *, source_env):
    del source_env
    argv = [
        str((root / "train.py").resolve()),
        *(
            [
                "--train-env-vars", launch_core.BRIDGE060_TRAIN_ENV_JSON,
                "--seq-length", values["TT_CONTEXT_WINDOW"],
                "--sglang-enable-metrics", "--sglang-disable-prefill-cuda-graph",
            ]
            if values.get("TT_BRIDGE060_RUNTIME") == "1" else []
        ),
        *(token for key, flag in (
            ("TT_SGLANG_SERVER_CONCURRENCY", "--sglang-server-concurrency"),
            ("TT_SGLANG_MEM_FRACTION_STATIC", "--sglang-mem-fraction-static"),
            ("TENSOR_MODEL_PARALLEL_SIZE", "--tensor-model-parallel-size"),
            ("PIPELINE_MODEL_PARALLEL_SIZE", "--pipeline-model-parallel-size"),
            ("CONTEXT_PARALLEL_SIZE", "--context-parallel-size"),
            ("ROLLOUT_NUM_GPUS_PER_ENGINE", "--rollout-num-gpus-per-engine"),
            ("TT_TRAIN_MAX_TOKENS_PER_GPU", "--max-tokens-per-gpu"),
            ("TT_LOG_PROBS_MAX_TOKENS_PER_GPU", "--log-probs-max-tokens-per-gpu"),
            ("TT_RECOMPUTE_GRANULARITY", "--recompute-granularity"),
            ("TT_RECOMPUTE_METHOD", "--recompute-method"),
            ("TT_RECOMPUTE_NUM_LAYERS", "--recompute-num-layers"),
        ) if key in values for token in (flag, values[key])),
        *(["--sequence-parallel"] if values.get("SEQUENCE_PARALLEL_ENABLED") == "True" else []),
        *(
            ["--log-probs-chunk-size", values["TT_LOG_PROBS_CHUNK_SIZE"]]
            if "TT_LOG_PROBS_CHUNK_SIZE" in values else []
        ),
        "--tt-parent-selector",
        values["TT_PARENT_SELECTOR"],
        "--tt-allocation-type",
        values["TT_ALLOCATION_TYPE"],
        "--num-rollout",
        values["NUM_ROLLOUT"],
        "--num-steps-per-rollout",
        values["NUM_STEPS_PER_ROLLOUT"],
        "--rollout-batch-size",
        values["TT_GROUPS_PER_BATCH"],
        "--n-samples-per-prompt",
        values["TT_GROUP_SIZE"],
        "--over-sampling-batch-size",
        values["TT_OVER_SAMPLING_BATCH_SIZE"],
        "--tt-dft-r-target",
        values["TT_DFT_R_TARGET"],
        "--tt-dft-frontier-prior-c",
        values["TT_DFT_FRONTIER_PRIOR_C"],
        "--tt-allocation-lambda-policy-json",
        values["TT_ALLOCATION_LAMBDA_POLICY_JSON"],
        *(
            ["--tt-execution-evidence-v2-enabled"]
            if values["TT_EVIDENCE_ENABLED"] == "True"
            else []
        ),
        "--save-interval",
        values["SAVE_INTERVAL"],
        *(["--tt-checkpoint-enabled"] if values.get("TT_CHECKPOINT_ENABLED") == "1" else []),
        *(
            ["--tt-resume-checkpoint", values["TT_RESUME_CHECKPOINT"]]
            if values.get("TT_RESUME_CHECKPOINT")
            else []
        ),
        *(
            ["--tt-checkpoint-stop-after", values["TT_CHECKPOINT_STOP_AFTER"]]
            if values.get("TT_CHECKPOINT_STOP_AFTER")
            else []
        ),
        *(
            ["--sglang-router-policy", values["TT_SGLANG_ROUTER_POLICY"]]
            if "TT_SGLANG_ROUTER_POLICY" in values
            else []
        ),
        "--wandb-team",
        values["WANDB_ENTITY"],
        "--wandb-project",
        values["WANDB_PROJECT"],
        "--wandb-group",
        derived["WANDB_GROUP_NAME"],
    ]
    return argv


def _load_slime_allocation_validator():
    path = ROOT / "slime/utils/arguments.py"
    module = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    function = next(
        node
        for node in module.body
        if isinstance(node, ast.FunctionDef)
        and node.name == "_validate_canonical_dft_allocation_args"
    )
    namespace = {"Any": Any}
    exec(
        compile(
            ast.Module(body=[function], type_ignores=[]),
            filename=str(path),
            mode="exec",
        ),
        namespace,
    )
    return namespace["_validate_canonical_dft_allocation_args"]




@pytest.mark.parametrize(
    ("path", "method_id", "policy"),
    (
        (
            MAX_LINEAR_FULL_SOURCE,
            "max_linear_full_source",
            {"type": "linear_progress", "start": 0.0, "end": 1.0},
        ),
        (
            MAX_SIGMOID_FULL_SOURCE,
            "max_centered_sigmoid_v1_full_source",
            {"type": "centered_sigmoid_v1"},
        ),
        (
            MAX_REVERSE_LINEAR_FULL_SOURCE,
            "max_reverse_linear_full_source",
            {"type": "linear_progress", "start": 1.0, "end": 0.0},
        ),
        (
            MAX_REVERSE_SIGMOID_FULL_SOURCE,
            "max_reverse_centered_sigmoid_v1_full_source",
            {"type": "reverse_centered_sigmoid_v1"},
        ),
    ),
)
def test_max_v4_full_source_profiles_emit_explicit_pool_policy_once(
    monkeypatch,
    path: Path,
    method_id: str,
    policy: dict[str, Any],
) -> None:
    _resolved, profile = load_method_profile(path, repository_root=ROOT)
    assert profile.schema_version == "tt_method_profile_v4"
    assert profile.method_id == method_id
    assert profile.selector_schema_version == "max_selector_v1"
    assert profile.allocation.type == "max"
    assert not hasattr(profile.allocation, "candidate_pool_multiplier")
    assert profile.allocation.candidate_pool_policy == "full_source"
    assert profile.allocation.lambda_policy == policy
    assert profile.semantic_object()["allocation"] == {
        "type": "max",
        "candidate_pool_policy": "full_source",
        "lambda_policy": policy,
    }

    monkeypatch.setattr(
        launch_core,
        "repository_revision",
        lambda _root: "a" * 40,
    )
    _spec, payload = build_launch_artifacts(
        config=CONFIG,
        method=path,
        purpose="full",
        run_label="repA",
        launch_run_id=FIXED_ID,
        run_timestamp_utc="20260815T1200Z",
        source_env={"USER": "tester", "PATH": os.environ.get("PATH", "")},
        compiler=_fake_compiler,
    )
    assert payload["method"]["allocation"] == {
        "type": "max",
        "candidate_pool_policy": "full_source",
        "lambda_policy": policy,
    }
    assert "TT_DFT_CANDIDATE_POOL_POLICY" not in payload["base_job_env"]
    assert "--tt-dft-candidate-pool-policy" not in payload["train_argv"]
    assert method_id in payload["run_identity"]["run_name"]


def test_max_launch_uses_only_v2_evidence(monkeypatch) -> None:
    monkeypatch.setattr(
        launch_core,
        "repository_revision",
        lambda _root: "a" * 40,
    )
    _spec, payload = build_launch_artifacts(
        config=CONFIG,
        method=MAX_LINEAR,
        purpose="full",
        run_label="repA",
        launch_run_id=FIXED_ID,
        run_timestamp_utc="20260815T1200Z",
        source_env={"USER": "tester", "PATH": os.environ.get("PATH", "")},
        compiler=_fake_compiler,
    )
    argv = payload["train_argv"]
    assert payload["invariants"]["evidence_enabled"] is True
    assert "--tt-batch-audit-enabled" not in argv
    assert "--tt-execution-evidence-v2-enabled" in argv


@pytest.mark.parametrize(
    ("source", "field", "value", "expected_error"),
    (
        pytest.param(
            MAX_SIGMOID_FULL_SOURCE, "lambda_policy", None,
            "allocation keys mismatch: missing=['lambda_policy'], unknown=[]",
            id="missing-policy",
        ),
        pytest.param(
            MAX_SIGMOID_FULL_SOURCE, "lambda", 0.5,
            "allocation keys mismatch: missing=[], unknown=['lambda']",
            id="legacy-scalar-lambda",
        ),
        pytest.param(
            MAX_SIGMOID_FULL_SOURCE, "lambda_policy.midpoint", 0.5,
            "allocation.lambda_policy keys mismatch: missing=[], unknown=['midpoint']",
            id="sigmoid-midpoint",
        ),
        pytest.param(
            MAX_REVERSE_SIGMOID_FULL_SOURCE, "lambda_policy.steepness", 12,
            "allocation.lambda_policy keys mismatch: missing=[], unknown=['steepness']",
            id="reverse-sigmoid-steepness",
        ),
        pytest.param(
            MAX_LINEAR_FULL_SOURCE, "candidate_pool_policy", None,
            "allocation keys mismatch: missing=['candidate_pool_policy'], unknown=[]",
            id="missing-pool-policy",
        ),
        pytest.param(
            MAX_LINEAR_FULL_SOURCE, "candidate_pool_policy", "quality_top_m",
            "tt_method_profile_v4 requires allocation.candidate_pool_policy='full_source'",
            id="unsupported-pool-policy",
        ),
        pytest.param(
            MAX_LINEAR_FULL_SOURCE, "candidate_pool_multiplier", 4,
            "allocation keys mismatch: missing=[], unknown=['candidate_pool_multiplier']",
            id="legacy-pool-multiplier",
        ),
    ),
)
def test_max_profile_rejects_invalid_allocation_field(
    tmp_path: Path, source: Path, field: str, value: Any, expected_error: str,
) -> None:
    _, profile = load_method_profile(source, repository_root=ROOT)
    document = profile.semantic_object()
    allocation = document["allocation"]
    section, _, key = field.rpartition(".")
    target = allocation[section] if section else allocation
    if value is None:
        del target[key]
    else:
        target[key] = value

    path = tmp_path / source.name
    path.write_text(yaml.safe_dump(document), encoding="utf-8")
    with pytest.raises(MethodProfileError) as exc:
        load_method_profile(path, repository_root=tmp_path)
    assert str(exc.value) == expected_error


def test_slime_max_contract_is_policy_only_and_unknown_types_fail_closed() -> None:
    validate = _load_slime_allocation_validator()
    base = SimpleNamespace(
        tt_parent_selector="dft",
        tt_dft_r_target=64,
        tt_allocation_type="max",
        num_rollout=50,
    )
    policy = {"type": "centered_sigmoid_v1"}
    assert validate(base, tt_lc_lambda=None, lambda_policy=policy) is None

    with pytest.raises(ValueError, match="cannot use --tt-lc-lambda"):
        validate(base, tt_lc_lambda=0.5, lambda_policy=policy)
    with pytest.raises(ValueError, match="requires.*policy"):
        validate(base, tt_lc_lambda=None, lambda_policy=None)

    unknown = SimpleNamespace(**vars(base))
    unknown.tt_allocation_type = "continuous_lineage_max"
    with pytest.raises(ValueError, match="invalid for canonical DFT"):
        validate(unknown, tt_lc_lambda=None, lambda_policy=None)


@pytest.mark.parametrize(
    ("scalar", "policy"),
    ((0.5, None), (None, {"type": "centered_sigmoid_v1"})),
)
def test_slime_rejects_retired_noisy_or_allocation(scalar, policy) -> None:
    validate = _load_slime_allocation_validator()
    args = SimpleNamespace(
        tt_parent_selector="dft", tt_dft_r_target=64,
        tt_allocation_type="noisy_or", num_rollout=50,
    )
    with pytest.raises(ValueError, match="invalid for canonical DFT"):
        validate(args, tt_lc_lambda=scalar, lambda_policy=policy)


def test_slime_cli_rejects_retired_noisy_or_allocation() -> None:
    path = ROOT / "slime/utils/arguments.py"
    module = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    declaration = next(
        node for node in ast.walk(module)
        if isinstance(node, ast.Expr) and isinstance(node.value, ast.Call)
        and isinstance(node.value.func, ast.Attribute)
        and node.value.func.attr == "add_argument" and node.value.args
        and isinstance(node.value.args[0], ast.Constant)
        and node.value.args[0].value == "--tt-allocation-type"
    )
    parser = argparse.ArgumentParser()
    exec(compile(ast.Module(body=[declaration], type_ignores=[]), str(path), "exec"), {"parser": parser})
    assert parser.parse_args(["--tt-allocation-type", "max"]).tt_allocation_type == "max"
    with pytest.raises(SystemExit) as exc:
        parser.parse_args(["--tt-allocation-type", "noisy_or"])
    assert exc.value.code == 2


@pytest.mark.parametrize(
    "path",
    (
        MAX_LINEAR,
        MAX_SIGMOID,
        MAX_LINEAR_FULL_SOURCE,
        MAX_SIGMOID_FULL_SOURCE,
        MAX_REVERSE_LINEAR_FULL_SOURCE,
        MAX_REVERSE_SIGMOID_FULL_SOURCE,
    ),
)
def test_real_shell_compiler_emits_max_policy_once(
    monkeypatch,
    path: Path,
) -> None:
    monkeypatch.setattr(
        launch_core,
        "repository_revision",
        lambda _root: "a" * 40,
    )
    _spec, payload = build_launch_artifacts(
        config=CONFIG,
        method=path,
        purpose="full",
        run_label="repA",
        launch_run_id=FIXED_ID,
        run_timestamp_utc="20260815T1200Z",
        source_env={"USER": "tester", "PATH": os.environ.get("PATH", "")},
        compiler=launch_core.compile_train_argv,
    )
    argv = payload["train_argv"]
    assert argv.count("--tt-allocation-type") == 1
    allocation_index = argv.index("--tt-allocation-type")
    assert argv[allocation_index + 1] == "max"
    assert argv.count("--tt-allocation-lambda-policy-json") == 1
    assert "--tt-lc-lambda" not in argv
    assert "--tt-dft-candidate-pool-policy" not in argv


def test_mla_full_reverse_sigmoid_shortens_wandb_group_without_renaming_run(
    monkeypatch,
) -> None:
    monkeypatch.setattr(
        launch_core,
        "repository_revision",
        lambda _root: "a" * 40,
    )
    spec, payload = build_launch_artifacts(
        config=MLA_CONFIG,
        method=MAX_REVERSE_SIGMOID_FULL_SOURCE,
        purpose="full",
        run_label="repA",
        launch_run_id=FIXED_ID,
        run_timestamp_utc="20260831T1200Z",
        source_env={"USER": "tester", "PATH": os.environ.get("PATH", "")},
        compiler=launch_core.compile_train_argv,
    )

    run_name = payload["run_identity"]["run_name"]
    expected_group = (
        f"{run_name[:110]}_"
        f"{hashlib.sha256(run_name.encode('utf-8')).hexdigest()[:8]}"
    )
    assert len(run_name) > 119
    assert len(expected_group) == 119
    assert payload["base_job_env"]["WANDB_GROUP"] == expected_group
    assert payload["base_job_env"]["NUM_ROLLOUT"] == "50"
    assert payload["base_job_env"]["SAVE_INTERVAL"] == "5"
    assert payload["invariants"]["num_rollout"] == 50
    assert spec["resolved_values"]["WANDB_GROUP"] == expected_group
    argv = payload["train_argv"]
    assert argv[argv.index("--wandb-group") + 1] == expected_group
    assert payload["paths"]["run_dir"].endswith(run_name)
