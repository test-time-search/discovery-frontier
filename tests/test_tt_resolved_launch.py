from __future__ import annotations

import copy
import hashlib
import json
import os
import re
import socket
import subprocess
import sys
import time
from pathlib import Path
from unittest.mock import patch

import pytest

import tools.tt_launch.core as launch_core
from openevolve_adapted.openevolve.evolving_gym.parent_selection.lambda_policy import (
    LambdaContext,
    parse_lambda_policy,
    resolve_lambda,
)
from tools.tt_launch.__main__ import build_parser
from tools.tt_launch.core import (
    LaunchError,
    build_launch_artifacts,
    compile_train_argv,
    execute_payload,
    hash_object,
    hash_train_argv,
    load_payload,
    resolve_to_disk,
)
from scripts.config.yaml_to_shell_exports import (
    _to_shell_value,
    load_config_mapping,
    render_config_values,
)
from tools.tt_launch.registry import (
    INHERITED_OPERATIONAL_KEYS,
    INHERITED_OPERATIONAL_PREFIXES,
    INHERITED_SECRET,
    LEGACY_SELECTOR_ENV,
    inherited_environment,
    ownership_manifest,
)
from tools.tt_launch.method_profiles import (
    MethodProfileError,
    load_method_profile,
    method_profile_hash,
)
from tools.tt_launch.model_profiles import (
    load_model_profile,
    model_profile_hash,
)
from tools.tt_launch.experiment_profiles import EXPERIMENT_PROFILE_SPECS, OFFICIAL_MODEL_IDS


ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "configs/erdos_min_overlap/qwen3_8b/erdos.yaml"
METHOD = ROOT / "configs/methods/dft.yaml"
MAX_LINEAR_METHOD = ROOT / "configs/methods/lc_dft_linear_increasing.yaml"
MAX_CENTERED_SIGMOID_METHOD = (
    ROOT / "configs/methods/lc_dft_sigmoid_increasing.yaml"
)
MAX_LINEAR_FULL_SOURCE_METHOD = ROOT / "configs/methods/lc_dft_linear_increasing.yaml"
MAX_CENTERED_SIGMOID_FULL_SOURCE_METHOD = (
    ROOT / "configs/methods/lc_dft_sigmoid_increasing.yaml"
)
MAX_REVERSE_LINEAR_FULL_SOURCE_METHOD = (
    ROOT / "configs/methods/lc_dft_linear_decreasing.yaml"
)
MAX_REVERSE_CENTERED_SIGMOID_FULL_SOURCE_METHOD = (
    ROOT / "configs/methods/lc_dft.yaml"
)
PUCT_METHODS = (
    ROOT / "configs/methods/puct_no_lineage.yaml",
    ROOT / "configs/methods/puct_hard_lineage.yaml",
)
FIXED_ID = "00000000-0000-4000-8000-000000000001"
FIXED_RUN_TIMESTAMP = "20260810T1200Z"
REAL_REPOSITORY_REVISION = launch_core.repository_revision


@pytest.fixture(autouse=True)
def _fast_repository_revision(monkeypatch):
    monkeypatch.setattr(
        launch_core,
        "repository_revision",
        lambda _root: "a" * 40,
    )


@pytest.fixture
def cpu_pool_runtime(monkeypatch):
    # These tests mock launching run.sh and focus on provenance/readback.
    # Controller resource validation is exercised in test_cpu_pool_launch.py.
    def allocation(contract, source_env, **_kwargs):
        leader = source_env.get("SLURM_JOB_ID", "12345")
        return {
            "schema_version": 1, "leader_job_id": leader,
            "components": [
                {"het_group": 0, "job_id": leader, "nodes": ["gpu001"],
                 "cpus_per_node": contract["main_cpus"],
                 "gpus_per_node": contract["main_gpus"]},
                {"het_group": 1, "job_id": str(int(leader) + 1),
                 "nodes": [f"cpu{i:03d}" for i in range(contract["extra_nodes"])],
                 "cpus_per_node": contract["extra_cpus"], "gpus_per_node": 0},
            ],
        }

    monkeypatch.setattr(launch_core, "validate_cpu_pool_allocation", allocation)


def _fake_compiler(root, values, derived, *, source_env):
    del source_env
    return [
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
        *(
            ["--sglang-server-concurrency", values["TT_SGLANG_SERVER_CONCURRENCY"]]
            if "TT_SGLANG_SERVER_CONCURRENCY" in values
            else []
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
        *(
            ["--tt-lc-lambda", values["TT_LC_LAMBDA"]]
            if "TT_LC_LAMBDA" in values
            else []
        ),
        *(
            [
                "--tt-allocation-lambda-policy-json",
                values["TT_ALLOCATION_LAMBDA_POLICY_JSON"],
            ]
            if "TT_ALLOCATION_LAMBDA_POLICY_JSON" in values
            else []
        ),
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


def _build(
    *,
    purpose="smoke",
    overrides=None,
    source_env=None,
    compiler=_fake_compiler,
    method=METHOD,
    evidence_enabled: bool = True,
    gpu_phased_verifier: str = "auto",
):
    kwargs = {
        "config": CONFIG,
        "method": method,
        "purpose": purpose,
        "run_label": "repA",
        "launch_run_id": FIXED_ID,
        "run_timestamp_utc": FIXED_RUN_TIMESTAMP,
        "overrides": overrides or {},
        "source_env": source_env
        or {"USER": "tester", "PATH": os.environ.get("PATH", "")},
        "compiler": compile_train_argv if compiler is None else compiler,
        "gpu_phased_verifier": gpu_phased_verifier,
    }
    render = launch_core.render_config_values
    with patch.object(launch_core, "render_config_values", side_effect=lambda *a, **kw: {
        **render(*a, **kw), "TT_EVIDENCE_ENABLED": str(evidence_enabled),
    }):
        return build_launch_artifacts(**kwargs)


def _write_artifacts(tmp_path: Path, spec: dict, payload: dict) -> Path:
    spec = copy.deepcopy(spec)
    payload = copy.deepcopy(payload)
    spec_path = tmp_path / "spec.json"
    payload_path = tmp_path / "execution_payload.json"
    readback_path = tmp_path / "launch_readback.json"
    # Execute tests exercise the real filesystem lock. Keep its target under
    # pytest's temporary tree instead of the resolved cluster scratch default.
    if not Path(spec["paths"]["run_dir"]).is_relative_to(tmp_path):
        run_dir = tmp_path / "run"
        spec["paths"].update(
            run_dir=str(run_dir), checkpoint_dir=str(run_dir),
            record_dir=str(run_dir / "records"),
        )
    spec["paths"]["spec_path"] = str(spec_path)
    spec["paths"]["payload_path"] = str(payload_path)
    spec["paths"]["readback_path"] = str(readback_path)
    spec["spec_hash"] = hash_object(spec, "spec_hash")
    payload["spec_path"] = str(spec_path)
    payload["spec_hash"] = spec["spec_hash"]
    payload["paths"] = copy.deepcopy(spec["paths"])
    payload["payload_hash"] = hash_object(payload, "payload_hash")
    spec_path.write_text(json.dumps(spec), encoding="utf-8")
    payload_path.write_text(json.dumps(payload), encoding="utf-8")
    return payload_path


@pytest.mark.parametrize("compiler_name", ["resolved", "max"])
@pytest.mark.parametrize("tp", ["1", "2"])
def test_unit_compilers_match_real_memory_and_parallel_flags(compiler_name, tp):
    from tests.test_tt_max_launch import _fake_compiler as max_compiler

    compiler = _fake_compiler if compiler_name == "resolved" else max_compiler
    kwargs = {"method": MAX_LINEAR_METHOD, "purpose": "full", "overrides": {"TENSOR_MODEL_PARALLEL_SIZE": tp}}
    _, simulated = _build(**kwargs, compiler=compiler)
    _, real = _build(**kwargs, compiler=None)
    for flag in (
        "--sglang-mem-fraction-static", "--sglang-server-concurrency",
        "--tensor-model-parallel-size", "--rollout-num-gpus-per-engine",
    ):
        assert launch_core._arg_values(simulated["train_argv"], flag) == launch_core._arg_values(real["train_argv"], flag)
    assert simulated["train_argv"].count("--sequence-parallel") == real["train_argv"].count("--sequence-parallel")


def test_resolved_spec_freezes_canonical_profile_and_unique_run_identity():
    spec, payload = _build()
    assert spec["schema_version"] == "tt_launch_spec_v3"
    assert payload["schema_version"] == "execution_payload_v3"
    assert payload["invariants"] == {
        "fresh_only": True,
        "num_rollout": 1,
        "num_steps_per_rollout": 1,
        "evidence_enabled": True,
        "partial_rollout": False,
    }
    assert payload["method"]["method_id"] == "dft"
    assert payload["method"]["quality"] == {
        "type": "dft",
        "r_target": 64,
        "frontier_prior_c": 0.5,
    }
    assert payload["method"]["allocation"] == {
        "type": "ranked_topk",
        "candidate_pool_policy": "full_source",
    }
    assert payload["sampling"] == {
        "parent_count": 8,
        "samples_per_parent": 64,
        "over_sampling_batch_size": 8,
    }
    assert payload["task"]["task"] == "erdos_min_overlap"
    assert payload["task"]["config_relative_path"].endswith(
        "openevolve_adapted/examples/erdos_min_overlap/configs/erdos.yaml"
    )
    assert payload["model"]["model_id"] == "qwen3_8b"
    assert payload["model"]["renderer_style"] == "qwen3"
    assert payload["run_identity"] == {
        "name_schema_version": "tt_run_name_v2",
        "replicate": "repA",
        "resolved_at_utc": FIXED_RUN_TIMESTAMP,
        "run_name": "qwen3_8b_trTrue_erdos_seed42_smoke_dft_repA_20260810T1200Z_00000000",
        "run_suffix": "_smoke_dft_repA_20260810T1200Z_00000000",
    }
    assert payload["train_argv"][0] == str((ROOT / "train.py").resolve())
    assert payload["train_argv_hash"] == hash_train_argv(payload["train_argv"])
    assert not any(key.startswith("TT_LAUNCH_") for key in payload["base_job_env"])
    assert payload["base_job_env"]["TT_RESOLVED_LAUNCH"] == "1"
    assert set(payload["base_job_env"]) <= set(spec["ownership_registry"]["spec_owned"])


def test_disabled_non_gpu_v3_shape_hash_and_readback_remain_compatible(
    tmp_path: Path,
):
    spec, payload = _build(gpu_phased_verifier="off")
    automatic_spec, automatic_payload = _build(gpu_phased_verifier="auto")

    assert spec == automatic_spec
    assert payload == automatic_payload
    assert spec["schema_version"] == "tt_launch_spec_v3"
    assert payload["schema_version"] == "execution_payload_v3"
    assert "gpu_phased_verifier" not in spec
    assert "gpu_phased_verifier" not in payload
    assert "TT_GPU_PHASED_VERIFIER" not in spec["resolved_values"]
    assert "TT_GPU_PHASED_VERIFIER" not in spec["winning_sources"]
    assert "TT_GPU_PHASED_VERIFIER" not in payload["base_job_env"]
    assert spec["spec_hash"] == hash_object(spec, "spec_hash")
    assert payload["payload_hash"] == hash_object(payload, "payload_hash")

    payload_path = _write_artifacts(tmp_path, spec, payload)
    loaded = load_payload(payload_path)
    validated_spec = launch_core._validate_spec(loaded)
    assert validated_spec["schema_version"] == "tt_launch_spec_v3"
    assert launch_core._validate_method_binding(loaded)["method_id"] == "dft"


@pytest.mark.parametrize("enabled", [True, False])
def test_smoke_evidence_setting_freezes_runtime_flag(enabled):
    spec, payload = _build(evidence_enabled=enabled, compiler=None)
    env = payload["base_job_env"]
    argv = payload["train_argv"]

    assert env["TT_EVIDENCE_ENABLED"] == str(enabled)
    assert "TT_BATCH_AUDIT_ENABLED" not in env
    assert "TT_EXECUTION_EVIDENCE_V2_ENABLED" not in env
    assert "--tt-batch-audit-enabled" not in argv
    assert ("--tt-execution-evidence-v2-enabled" in argv) is enabled
    assert payload["invariants"]["evidence_enabled"] is enabled
    assert spec["invariants"] == payload["invariants"]


def test_cli_and_builder_default_to_v2_for_smoke_and_full():
    parsed = build_parser().parse_args(
        [
            "dry-run",
            "--config",
            str(CONFIG),
            "--method",
            str(METHOD),
            "--purpose",
            "full",
            "--replicate",
            "repA",
        ]
    )
    assert not hasattr(parsed, "evidence_mode")
    assert parsed.gpu_phased_verifier == "auto"

    for purpose in ("smoke", "full"):
        spec, payload = _build(purpose=purpose)
        assert spec["invariants"] == payload["invariants"]
        assert payload["invariants"]["evidence_enabled"] is True
        assert payload["base_job_env"]["TT_EVIDENCE_ENABLED"] == "True"
        assert launch_core._validate_payload_evidence(payload) is True


def test_full_evidence_off_warns_about_checkpoint_limit():
    with pytest.warns(UserWarning, match="checkpoint/resume"):
        _, payload = _build(purpose="full", evidence_enabled=False)
    assert launch_core._validate_payload_evidence(payload) is False


def test_legacy_flag_is_rejected_in_new_payload():
    _spec, payload = _build(purpose="full")
    payload["train_argv"].append("--tt-batch-audit-enabled")
    with pytest.raises(LaunchError, match="tt-batch-audit-enabled"):
        launch_core._validate_payload_evidence(payload)


def test_full_and_smoke_differ_only_in_purpose_run_identity_and_rollout_count():
    smoke_spec, smoke_payload = _build(purpose="smoke")
    full_spec, full_payload = _build(purpose="full")
    assert smoke_spec["resolved_values"]["SAVE_INTERVAL"] == "5"
    assert full_spec["resolved_values"]["SAVE_INTERVAL"] == "5"
    assert smoke_payload["invariants"]["num_rollout"] == 1
    assert full_payload["invariants"]["num_rollout"] == 50
    assert "_smoke_" in smoke_payload["run_identity"]["run_name"]
    assert "_full_" in full_payload["run_identity"]["run_name"]


def test_run_name_derives_method_identity_instead_of_accepting_it_in_replicate():
    _, dft_payload = _build(method=METHOD, purpose="full")
    _, max_payload = _build(method=MAX_LINEAR_METHOD, purpose="full")
    assert dft_payload["run_identity"]["run_name"].endswith(
        "_full_dft_repA_20260810T1200Z_00000000"
    )
    assert max_payload["run_identity"]["run_name"].endswith(
        "_full_max_linear_full_source_repA_20260810T1200Z_00000000"
    )


@pytest.mark.parametrize("explicit_data_root", [False, True])
def test_spec_records_expansions_used_to_render_task_profile(tmp_path, explicit_data_root):
    source_env = {"USER": "tester", "SCRATCH_BASE": str(tmp_path / "scratch")}
    data_root = tmp_path / "scratch/data"
    if explicit_data_root:
        data_root = tmp_path / "experiment-data"
        source_env["DISCOVERY_DATA_ROOT"] = str(data_root)
    overrides = {"SAVE_PATH": str(tmp_path / "output")} if explicit_data_root else {}
    spec, _ = _build(source_env=source_env, overrides=overrides)
    expansions = spec["allowed_expansions"]
    assert expansions == {"USER": "tester", "DISCOVERY_DATA_ROOT": str(data_root)}
    rendered = render_config_values(Path(spec["config_path"]), expansion_env=expansions,
                                    allowed_variables=frozenset(expansions))
    assert rendered["SAVE_PATH"] == str(data_root)
    assert spec["resolved_values"]["SAVE_PATH"] == overrides.get("SAVE_PATH", rendered["SAVE_PATH"])


@pytest.mark.parametrize("method", [
    MAX_LINEAR_FULL_SOURCE_METHOD,
    MAX_CENTERED_SIGMOID_FULL_SOURCE_METHOD,
    MAX_REVERSE_LINEAR_FULL_SOURCE_METHOD,
    MAX_REVERSE_CENTERED_SIGMOID_FULL_SOURCE_METHOD,
    ROOT / "configs/methods/lc_dft_uniform_lineage.yaml",
])
def test_scheduled_dft_rejects_one_rollout_at_launch(method):
    with pytest.raises(LaunchError, match=r"at least two rollouts.*--purpose full --save-interval 1 --checkpoint-stop-after 1"):
        _build(method=method, compiler=None)


def test_constant_policy_accepts_single_rollout_smoke():
    method = ROOT / "configs/methods/lc_dft_fixed.yaml"
    _, payload = _build(method=method, compiler=None)
    assert payload["invariants"]["num_rollout"] == 1


@pytest.mark.parametrize(
    "run_label",
    ("dft-only-0806-repA", "nor-repA-0807", "repA_0807"),
)
def test_free_form_replicate_is_rejected(run_label: str):
    with pytest.raises(LaunchError, match="replicate must match"):
        build_launch_artifacts(
            config=CONFIG,
            method=METHOD,
            purpose="smoke",
            run_label=run_label,
            launch_run_id=FIXED_ID,
            run_timestamp_utc=FIXED_RUN_TIMESTAMP,
            source_env={"USER": "tester", "PATH": os.environ.get("PATH", "")},
            compiler=_fake_compiler,
        )


def test_method_profile_is_strict_typed_and_semantically_hashed():
    path, profile = load_method_profile(METHOD, repository_root=ROOT)
    assert path == METHOD.resolve()
    assert profile.method_id == "dft"
    assert profile.quality.r_target == 64
    assert not hasattr(profile.allocation, "candidate_pool_multiplier")
    assert method_profile_hash(profile) == (
        "d51c1900cd3848eebe3a2908cc2a27de368909638e47bca1a4b10c91bdf7e046"
    )


def test_model_profiles_are_strict_typed_and_semantically_hashed():
    expected = {
        "qwen3_8b": ("Qwen/Qwen3-8B", "qwen3"),
        "qwen38_27b": ("Qwen/Qwen3.8-27B", "qwen38_xhigh"),
    }
    hashes = set()
    for model_id, (hub_repo_id, renderer_style) in expected.items():
        path, profile = load_model_profile(
            ROOT / "configs/models" / f"{model_id}.yaml",
            repository_root=ROOT,
            expected_model_id=model_id,
        )
        assert path.name == f"{model_id}.yaml"
        assert profile.hub_repo_id == hub_repo_id
        assert profile.renderer_style == renderer_style
        hashes.add(model_profile_hash(profile))
    assert len(hashes) == 2






@pytest.mark.parametrize(
    ("rollout_id", "expected"),
    (
        (0, 0.0),
        (11, 0.03305257944822025),
        (24, 0.4692739995672883),
        (25, 0.5307260004327116),
        (49, 1.0),
    ),
)
def test_resolved_launch_centered_sigmoid_schedule(
    rollout_id: int,
    expected: float,
):
    resolution = resolve_lambda(
        parse_lambda_policy({"type": "centered_sigmoid_v1"}),
        LambdaContext(rollout_id=rollout_id, total_rollouts=50),
    )
    assert resolution.progress == rollout_id / 49
    assert resolution.value == pytest.approx(expected, rel=1e-15, abs=0.0)


def test_resolved_launch_centered_sigmoid_requires_two_rollouts():
    with pytest.raises(ValueError, match="at least two rollouts"):
        resolve_lambda(
            parse_lambda_policy({"type": "centered_sigmoid_v1"}),
            LambdaContext(rollout_id=0, total_rollouts=1),
        )


@pytest.mark.parametrize(
    ("rollout_id", "expected"),
    (
        (0, 1.0),
        (11, 1.0 - 0.03305257944822025),
        (24, 1.0 - 0.4692739995672883),
        (25, 1.0 - 0.5307260004327116),
        (49, 0.0),
    ),
)
def test_resolved_launch_reverse_centered_sigmoid_schedule(
    rollout_id: int,
    expected: float,
):
    resolution = resolve_lambda(
        parse_lambda_policy({"type": "reverse_centered_sigmoid_v1"}),
        LambdaContext(rollout_id=rollout_id, total_rollouts=50),
    )
    assert resolution.progress == rollout_id / 49
    assert resolution.value == pytest.approx(expected, rel=1e-15, abs=0.0)


def test_resolved_launch_reverse_centered_sigmoid_requires_two_rollouts():
    with pytest.raises(ValueError, match="at least two rollouts"):
        resolve_lambda(
            parse_lambda_policy({"type": "reverse_centered_sigmoid_v1"}),
            LambdaContext(rollout_id=0, total_rollouts=1),
        )


def test_ranked_profile_explicitly_omits_lambda():
    spec, payload = _build()
    assert payload["base_job_env"]["TT_ALLOCATION_TYPE"] == "ranked_topk"
    assert "TT_DFT_CANDIDATE_POOL_POLICY" not in payload["base_job_env"]
    assert "TT_DFT_CANDIDATE_POOL_POLICY" in spec[
        "ownership_registry"
    ]["explicitly_absent"]
    assert "TT_LC_LAMBDA" not in payload["base_job_env"]
    assert "TT_LC_LAMBDA" in spec["ownership_registry"]["explicitly_absent"]
    assert "TT_ALLOCATION_LAMBDA_POLICY_JSON" in spec[
        "ownership_registry"
    ]["explicitly_absent"]


def test_ownership_manifest_only_conditionally_removes_lambda():
    manifest = ownership_manifest(
        {
            "TT_LC_LAMBDA",
            "TT_ALLOCATION_LAMBDA_POLICY_JSON",
            "TT_LC_DEPTHS",
        }
    )

    assert "TT_LC_LAMBDA" not in manifest["explicitly_absent"]
    assert "TT_ALLOCATION_LAMBDA_POLICY_JSON" not in manifest[
        "explicitly_absent"
    ]
    assert "TT_DFT_CANDIDATE_POOL_POLICY" in manifest["explicitly_absent"]
    assert "TT_LC_DEPTHS" in manifest["spec_owned"]
    assert "TT_LC_DEPTHS" in manifest["explicitly_absent"]

    full_source_manifest = ownership_manifest(
        {"TT_DFT_CANDIDATE_POOL_POLICY"}
    )
    assert "TT_DFT_CANDIDATE_POOL_POLICY" in full_source_manifest[
        "explicitly_absent"
    ]


@pytest.mark.parametrize(
    ("body", "message"),
    (
        (
            "schema_version: tt_method_profile_v4\nmethod_id: dft\n"
            "quality: {type: dft, r_target: true, frontier_prior_c: 0.5}\n"
            "allocation: {type: ranked_topk, candidate_pool_policy: full_source}\n",
            "positive integer",
        ),
        (
            "schema_version: tt_method_profile_v4\nmethod_id: dft\n"
            "quality: {type: dft, r_target: 64, frontier_prior_c: 0.5, extra: 1}\n"
            "allocation: {type: ranked_topk, candidate_pool_policy: full_source}\n",
            "keys mismatch",
        ),
        (
            "schema_version: tt_method_profile_v4\nmethod_id: dft\n"
            "quality: {type: unknown, r_target: 64, frontier_prior_c: 0.5}\n"
            "allocation: {type: ranked_topk, candidate_pool_policy: full_source}\n",
            "unsupported method composition",
        ),
        (
            "schema_version: tt_method_profile_v4\nmethod_id: max_linear_full_source\n"
            "quality: {type: dft, r_target: 64, frontier_prior_c: 0.5}\n"
            "allocation: {type: max, candidate_pool_policy: full_source}\n",
            "keys mismatch",
        ),
        (
            "schema_version: tt_method_profile_v4\nmethod_id: dft\n"
            "quality: {type: dft, r_target: 64, frontier_prior_c: 0.5}\n"
            "allocation: {type: ranked_topk, candidate_pool_policy: full_source, lambda: 0.5}\n",
            "keys mismatch",
        ),
    ),
)
def test_invalid_method_profiles_fail_closed(tmp_path: Path, body: str, message: str):
    root = tmp_path / "repo"
    method = root / "configs/methods/invalid.yaml"
    method.parent.mkdir(parents=True)
    method.write_text(body, encoding="utf-8")
    with pytest.raises(MethodProfileError, match=message):
        load_method_profile(method, repository_root=root)


@pytest.mark.parametrize(
    ("method_id", "policy"),
    (
        ("noisy_or_linear_full_source", "{type: linear_progress, start: 0, end: 1}"),
        ("noisy_or_centered_sigmoid_v1_full_source", "{type: centered_sigmoid_v1}"),
    ),
)
def test_retired_noisy_or_method_profiles_are_rejected(tmp_path: Path, method_id: str, policy: str):
    method = tmp_path / "retired.yaml"
    method.write_text(
        "schema_version: tt_method_profile_v4\n"
        f"method_id: {method_id}\n"
        "quality: {type: dft, r_target: 64, frontier_prior_c: 0.5}\n"
        "allocation:\n"
        "  type: noisy_or\n"
        "  candidate_pool_policy: full_source\n"
        f"  lambda_policy: {policy}\n",
        encoding="utf-8",
    )
    with pytest.raises(MethodProfileError, match=r"unsupported allocation\.type: 'noisy_or'"):
        load_method_profile(method, repository_root=tmp_path)


@pytest.mark.parametrize("dispatch", (launch_core.submit_payload, execute_payload))
def test_frozen_noisy_or_payload_is_rejected_before_dispatch(tmp_path: Path, dispatch):
    spec, payload = _build(method=MAX_LINEAR_FULL_SOURCE_METHOD, purpose="full")
    for artifact, env_key in ((spec, "resolved_values"), (payload, "base_job_env")):
        artifact["method"]["allocation"]["type"] = "noisy_or"
        artifact[env_key]["TT_ALLOCATION_TYPE"] = "noisy_or"
    argv = payload["train_argv"]
    argv[argv.index("--tt-allocation-type") + 1] = "noisy_or"
    payload["train_argv_hash"] = hash_train_argv(argv)
    payload_path = _write_artifacts(tmp_path, spec, payload)
    launch_core._validate_spec(load_payload(payload_path))
    with pytest.raises(LaunchError, match="unsupported payload allocation type: 'noisy_or'"):
        dispatch(payload_path, source_env={"PATH": os.environ.get("PATH", "")})
    assert not (tmp_path / "submission.json").exists()
    assert not (tmp_path / "scheduler_submission.json").exists()


def _isolated_config_root(tmp_path: Path, monkeypatch) -> tuple[Path, Path]:
    isolated_root = tmp_path / "repo"
    config = isolated_root / "configs/erdos_min_overlap/qwen3_8b/erdos.yaml"
    config.parent.mkdir(parents=True)
    config.write_bytes(CONFIG.read_bytes())
    method = isolated_root / "configs/methods/dft.yaml"
    method.parent.mkdir(parents=True)
    method.write_bytes(METHOD.read_bytes())
    for relative in (
        "configs/models/qwen3_8b.yaml",
        "configs/purposes/smoke.yaml",
        "configs/execution_backends/cpu_pools/erdos_352.yaml",
        "openevolve_adapted/examples/erdos_min_overlap/configs/erdos.yaml",
        "openevolve_adapted/examples/erdos_min_overlap/initial_programs/initial_program.py",
        "openevolve_adapted/examples/erdos_min_overlap/evaluators/evaluator_modular.py",
        "scripts/models/qwen3-8B.sh",
        "train.py",
    ):
        source = ROOT / relative
        target = isolated_root / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(source.read_bytes())
    monkeypatch.setattr(launch_core, "repository_root", lambda: isolated_root)
    return config, method


def test_method_profile_must_be_inside_the_validated_checkout(tmp_path: Path):
    with pytest.raises(MethodProfileError, match="inside the validated repository"):
        load_method_profile(METHOD, repository_root=tmp_path)


def test_task_and_method_ownership_cannot_overlap(tmp_path: Path, monkeypatch):
    config, method = _isolated_config_root(tmp_path, monkeypatch)
    config.write_text(
        config.read_text(encoding="utf-8") + "\nTT_DFT_FRONTIER_PRIOR_C: 0.75\n",
        encoding="utf-8",
    )
    with pytest.raises(LaunchError, match="method-owned key"):
        build_launch_artifacts(
            config=config,
            method=method,
            purpose="smoke",
            run_label="repA",
            launch_run_id=FIXED_ID,
            source_env={"USER": "tester", "PATH": os.environ.get("PATH", "")},
            compiler=_fake_compiler,
        )


@pytest.mark.parametrize(
    "missing_key",
    (
        "EXPERIMENT_SHORT_NAME",
        "NUM_STEPS_PER_ROLLOUT",
        "SEED",
        "WANDB_PROJECT",
    ),
)
def test_missing_required_task_key_fails_with_launch_error(
    tmp_path: Path, monkeypatch, missing_key: str
):
    config, method = _isolated_config_root(tmp_path, monkeypatch)
    lines = config.read_text(encoding="utf-8").splitlines()
    config.write_text(
        "\n".join(line for line in lines if not line.startswith(f"{missing_key}:"))
        + "\n",
        encoding="utf-8",
    )

    with pytest.raises(LaunchError, match=rf"missing required key.*{missing_key}"):
        build_launch_artifacts(
            config=config,
            method=method,
            purpose="smoke",
            run_label="repA",
            launch_run_id=FIXED_ID,
            source_env={"USER": "tester", "PATH": os.environ.get("PATH", "")},
            compiler=_fake_compiler,
        )


@pytest.mark.parametrize("value", ("not-an-int", "0", "-1"))
def test_invalid_num_steps_per_rollout_fails_with_launch_error(
    tmp_path: Path, monkeypatch, value: str
):
    config, method = _isolated_config_root(tmp_path, monkeypatch)
    config.write_text(
        config.read_text(encoding="utf-8").replace(
            "NUM_STEPS_PER_ROLLOUT: 1", f"NUM_STEPS_PER_ROLLOUT: {value}"
        ),
        encoding="utf-8",
    )

    with pytest.raises(LaunchError, match="NUM_STEPS_PER_ROLLOUT"):
        build_launch_artifacts(
            config=config,
            method=method,
            purpose="smoke",
            run_label="repA",
            launch_run_id=FIXED_ID,
            source_env={"USER": "tester", "PATH": os.environ.get("PATH", "")},
            compiler=_fake_compiler,
        )


def test_wrong_experiment_short_name_fails_before_compilation(tmp_path: Path, monkeypatch):
    config, method = _isolated_config_root(tmp_path, monkeypatch)
    config.write_text(
        config.read_text(encoding="utf-8").replace(
            "EXPERIMENT_SHORT_NAME: erdos", "EXPERIMENT_SHORT_NAME: wrong"
        ),
        encoding="utf-8",
    )

    with pytest.raises(
        LaunchError,
        match="registered experiment value EXPERIMENT_SHORT_NAME mismatch",
    ):
        build_launch_artifacts(
            config=config,
            method=method,
            purpose="smoke",
            run_label="repA",
            launch_run_id=FIXED_ID,
            source_env={"USER": "tester", "PATH": os.environ.get("PATH", "")},
            compiler=_fake_compiler,
        )


def test_sampling_and_method_r_target_are_independent_but_must_match(
    tmp_path: Path, monkeypatch
):
    config, method = _isolated_config_root(tmp_path, monkeypatch)
    method.write_text(
        method.read_text(encoding="utf-8").replace("r_target: 64", "r_target: 32"),
        encoding="utf-8",
    )
    with pytest.raises(LaunchError, match="independently configured sampling"):
        build_launch_artifacts(
            config=config,
            method=method,
            purpose="smoke",
            run_label="repA",
            launch_run_id=FIXED_ID,
            source_env={"USER": "tester", "PATH": os.environ.get("PATH", "")},
            compiler=_fake_compiler,
        )


def test_dry_resolution_build_has_zero_filesystem_side_effects(tmp_path: Path, monkeypatch):
    config, method = _isolated_config_root(tmp_path, monkeypatch)
    spec, payload = build_launch_artifacts(
        config=config,
        method=method,
        purpose="smoke",
        run_label="repA",
        launch_run_id=FIXED_ID,
        source_env={"USER": "tester", "PATH": os.environ.get("PATH", "")},
        compiler=_fake_compiler,
    )
    assert spec["launch_run_id"] == FIXED_ID
    assert payload["launch_run_id"] == FIXED_ID
    assert not (config.parents[3] / "evidence").exists()


def test_resolve_persists_spec_payload_without_derived_cpu_task(tmp_path: Path, monkeypatch):
    config, method = _isolated_config_root(tmp_path, monkeypatch)
    payload_path = resolve_to_disk(
        config=config,
        method=method,
        purpose="smoke",
        run_label="repA",
        launch_run_id=FIXED_ID,
        source_env={"USER": "tester", "PATH": os.environ.get("PATH", "")},
        compiler=_fake_compiler,
    )
    assert payload_path.is_file()
    assert (payload_path.parent / "spec.json").is_file()
    assert sorted(path.name for path in payload_path.parent.iterdir()) == [
        "execution_payload.json",
        "spec.json",
    ]
    with pytest.raises(LaunchError, match="already exists"):
        resolve_to_disk(
            config=config,
            method=method,
            purpose="smoke",
            run_label="repA",
            launch_run_id=FIXED_ID,
            source_env={"USER": "tester", "PATH": os.environ.get("PATH", "")},
            compiler=_fake_compiler,
        )


def test_only_documented_cli_overrides_are_accepted():
    spec, _payload = _build(overrides={"WANDB_PROJECT": "project-override"})
    assert spec["resolved_values"]["WANDB_PROJECT"] == "project-override"
    assert spec["winning_sources"]["WANDB_PROJECT"] == "cli_override"
    with pytest.raises(LaunchError, match="not allowed"):
        _build(overrides={"EVAL_CPUS_PER_TASK": "8"})
    sampling = {
        "TT_GROUPS_PER_BATCH": "2",
        "TT_GROUP_SIZE": "8",
        "TT_OVER_SAMPLING_BATCH_SIZE": "2",
    }
    spec, _payload = _build(method=PUCT_METHODS[0], overrides=sampling, compiler=compile_train_argv)
    for key, value in sampling.items():
        assert spec["resolved_values"][key] == value
        assert spec["winning_sources"][key] == "cli_override"


def test_ambient_legacy_selector_environment_is_rejected():
    with pytest.raises(LaunchError, match="selector environment"):
        _build(source_env={"USER": "tester", "PATH": "", "TT_DFT_MIN_DEPTH": "64"})
    with pytest.raises(LaunchError, match="selector environment"):
        _build(
            source_env={
                "USER": "tester",
                "PATH": "",
                "TT_DFT_FRONTIER_PRIOR_C": "0.75",
            }
        )
    with pytest.raises(LaunchError, match="selector environment"):
        _build(source_env={"USER": "tester", "PATH": "", "TT_DFT_R_TARGET": "32"})
    with pytest.raises(LaunchError, match="selector environment"):
        _build(
            source_env={
                "USER": "tester",
                "PATH": "",
                "TT_DFT_CANDIDATE_POOL_POLICY": "full_source",
            }
        )
    with pytest.raises(LaunchError, match="selector environment"):
        _build(source_env={"USER": "tester", "PATH": "", "TT_ALLOCATION_TYPE": "noisy_or"})
    with pytest.raises(LaunchError, match="selector environment"):
        _build(source_env={"USER": "tester", "PATH": "", "TT_LC_LAMBDA": "0.5"})
    with pytest.raises(LaunchError, match="selector environment"):
        _build(
            source_env={
                "USER": "tester",
                "PATH": "",
                "TT_ALLOCATION_LAMBDA_POLICY_JSON": '{"type":"constant","value":0.5}',
            }
        )


@pytest.mark.parametrize(
    ("flag", "value", "error"),
    (
        ("--tt-allocation-type", "noisy_or", "method-owned flag"),
        ("--tt-lc-lambda", "0.5", "method-owned flag"),
        ("--tt-dft-candidate-pool-policy", "full_source", "legacy selector flag"),
        ("--tt-dft-candidate-pool-multiplier", "2", "legacy selector flag"),
        ("--tt-allocation-lambda-policy-json", "{type:constant,value:0.5}", "method-owned flag"),
    ),
)
def test_allocation_flags_are_rejected_from_raw_buckets(
    tmp_path: Path, monkeypatch, flag: str, value: str, error: str,
):
    config, method = _isolated_config_root(tmp_path, monkeypatch)
    body = config.read_text(encoding="utf-8") + f"\nROLLOUT_SLIME_ARGS: {flag} {value}\n"
    config.write_text(body, encoding="utf-8")
    with pytest.raises(LaunchError, match=error):
        build_launch_artifacts(
            config=config,
            method=method,
            purpose="smoke",
            run_label="repA",
            launch_run_id=FIXED_ID,
            source_env={"USER": "tester", "PATH": os.environ.get("PATH", "")},
            compiler=_fake_compiler,
        )


def test_job_level_secrets_never_enter_resolved_artifacts():
    spec, payload = _build(
        source_env={
            "USER": "tester",
            "PATH": os.environ.get("PATH", ""),
            "WANDB_API_KEY": "wandb-sentinel",
            "HUGGINGFACE_HUB_TOKEN": "hf-sentinel",
        }
    )
    serialized = json.dumps({"spec": spec, "payload": payload})
    assert "wandb-sentinel" not in serialized
    assert "hf-sentinel" not in serialized


def test_wandb_alias_mismatch_is_rejected():
    def bad_compiler(root, values, derived, *, source_env):
        argv = _fake_compiler(root, values, derived, source_env=source_env)
        argv[argv.index("--wandb-group") + 1] = "wrong"
        return argv

    with pytest.raises(LaunchError, match="WANDB_GROUP"):
        _build(compiler=bad_compiler)


def test_duplicate_controlled_flag_is_rejected():
    def duplicate_compiler(root, values, derived, *, source_env):
        argv = _fake_compiler(root, values, derived, source_env=source_env)
        argv.extend(["--tt-dft-frontier-prior-c", "0.5"])
        launch_core._assert_canonical_argv(argv, values=values)
        return argv

    with pytest.raises(LaunchError, match="must appear 1 time"):
        _build(compiler=duplicate_compiler)


def test_wrong_sampling_value_is_rejected_even_when_flag_count_is_valid():
    def wrong_sampling_compiler(root, values, derived, *, source_env):
        argv = _fake_compiler(root, values, derived, source_env=source_env)
        argv[argv.index("--n-samples-per-prompt") + 1] = "32"
        return argv

    with pytest.raises(LaunchError, match="--n-samples-per-prompt=64"):
        _build(compiler=wrong_sampling_compiler)


def test_wrong_method_r_target_is_rejected_even_when_sampling_is_unchanged():
    def wrong_method_compiler(root, values, derived, *, source_env):
        argv = _fake_compiler(root, values, derived, source_env=source_env)
        argv[argv.index("--tt-dft-r-target") + 1] = "32"
        return argv

    with pytest.raises(LaunchError, match="--tt-dft-r-target=64"):
        _build(compiler=wrong_method_compiler)


def test_resolve_repository_provenance_reads_head_without_status(monkeypatch):
    calls = []

    def fake_git(root, *args):
        calls.append((root, args))
        return "a" * 40

    monkeypatch.setattr(launch_core, "_run_git", fake_git)
    assert REAL_REPOSITORY_REVISION(ROOT) == "a" * 40
    assert calls == [(ROOT, ("rev-parse", "HEAD"))]


def test_execute_does_not_query_or_match_current_repository_revision(
    tmp_path: Path, monkeypatch, cpu_pool_runtime
):
    spec, payload = _build()
    payload_path = _write_artifacts(tmp_path, spec, payload)
    monkeypatch.setattr(
        launch_core,
        "repository_revision",
        lambda _root: pytest.fail("execute must not query the live repository"),
    )
    monkeypatch.setattr(
        launch_core.subprocess,
        "run",
        lambda command, **kwargs: launch_core.subprocess.CompletedProcess(command, 0),
    )
    assert execute_payload(
        payload_path,
        source_env={"PATH": os.environ.get("PATH", "")},
    ) == 0


def test_payload_hash_and_train_hash_detect_mutation(tmp_path: Path):
    spec, payload = _build()
    payload_path = _write_artifacts(tmp_path, spec, payload)
    loaded = load_payload(payload_path)
    loaded["train_argv"][-1] = "mutated"
    payload_path.write_text(json.dumps(loaded), encoding="utf-8")
    with pytest.raises(LaunchError, match="payload hash mismatch"):
        execute_payload(payload_path, source_env={"PATH": os.environ.get("PATH", "")})
    assert not (tmp_path / "submission.json").exists()


def test_method_profile_change_after_resolve_does_not_block_execute(
    tmp_path: Path, monkeypatch, cpu_pool_runtime
):
    config, method = _isolated_config_root(tmp_path, monkeypatch)
    spec, payload = build_launch_artifacts(
        config=config,
        method=method,
        purpose="smoke",
        run_label="repA",
        launch_run_id=FIXED_ID,
        source_env={"USER": "tester", "PATH": os.environ.get("PATH", "")},
        compiler=_fake_compiler,
    )
    artifact_root = tmp_path / "artifacts"
    artifact_root.mkdir()
    payload_path = _write_artifacts(artifact_root, spec, payload)
    method.write_text(
        method.read_text(encoding="utf-8").replace(
            "frontier_prior_c: 0.5", "frontier_prior_c: 0.75"
        ),
        encoding="utf-8",
    )
    monkeypatch.setattr(
        launch_core.subprocess,
        "run",
        lambda command, **kwargs: launch_core.subprocess.CompletedProcess(command, 0),
    )
    assert execute_payload(
        payload_path,
        source_env={"PATH": os.environ.get("PATH", "")},
    ) == 0
    assert (artifact_root / "submission.json").is_file()


def test_execute_never_reloads_live_registry_or_profiles(tmp_path: Path, monkeypatch, cpu_pool_runtime):
    spec, payload = _build()
    payload_path = _write_artifacts(tmp_path, spec, payload)

    def unexpected_live_read(*_args, **_kwargs):
        pytest.fail("execute must not reload live registry or profile files")

    for name in (
        "resolve_registered_experiment_profile",
        "validate_registered_profile_values",
        "load_method_profile",
        "load_model_profile",
    ):
        monkeypatch.setattr(launch_core, name, unexpected_live_read)
    monkeypatch.setattr(
        launch_core.subprocess,
        "run",
        lambda command, **kwargs: launch_core.subprocess.CompletedProcess(command, 0),
    )

    assert execute_payload(
        payload_path,
        source_env={"PATH": os.environ.get("PATH", "")},
    ) == 0


def test_individually_valid_spec_and_payload_cannot_disagree(tmp_path: Path):
    spec, payload = _build()
    payload_path = _write_artifacts(tmp_path, spec, payload)
    changed = load_payload(payload_path)
    changed["run_identity"] = dict(changed["run_identity"])
    changed["run_identity"]["run_name"] += "_wrong"
    changed["payload_hash"] = hash_object(changed, "payload_hash")
    payload_path.write_text(json.dumps(changed), encoding="utf-8")
    with pytest.raises(LaunchError, match="spec/payload field mismatch: run_identity"):
        execute_payload(payload_path, source_env={"PATH": os.environ.get("PATH", "")})
    assert not (tmp_path / "submission.json").exists()


def test_payload_purpose_cannot_diverge_from_full_spec(tmp_path: Path):
    spec, payload = _build(purpose="full")
    payload_path = _write_artifacts(tmp_path, spec, payload)
    changed = load_payload(payload_path)
    changed["purpose"] = "smoke"
    changed["payload_hash"] = hash_object(changed, "payload_hash")
    payload_path.write_text(json.dumps(changed), encoding="utf-8")
    with pytest.raises(LaunchError, match="spec/payload field mismatch: purpose"):
        execute_payload(payload_path, source_env={"PATH": os.environ.get("PATH", "")})
    assert not (tmp_path / "submission.json").exists()


def test_payload_cannot_be_executed_from_a_copied_location(tmp_path: Path):
    spec, payload = _build()
    payload_path = _write_artifacts(tmp_path, spec, payload)
    moved = tmp_path / "moved.json"
    moved.write_bytes(payload_path.read_bytes())
    with pytest.raises(LaunchError, match="moved from its resolved location"):
        execute_payload(moved, source_env={"PATH": os.environ.get("PATH", "")})
    assert not (tmp_path / "submission.json").exists()


def test_requeued_execution_is_rejected_before_runtime(tmp_path: Path):
    spec, payload = _build()
    payload_path = _write_artifacts(tmp_path, spec, payload)
    with pytest.raises(LaunchError, match="requeue_not_supported_fresh_only"):
        execute_payload(
            payload_path,
            source_env={"PATH": os.environ.get("PATH", ""), "SLURM_RESTART_COUNT": "1"},
        )
    assert not (tmp_path / "submission.json").exists()


def test_existing_fresh_only_target_is_rejected_before_runtime(tmp_path: Path):
    spec, payload = _build()
    run_dir = tmp_path / "run"
    for artifact in (spec, payload):
        artifact["paths"]["run_dir"] = str(run_dir)
        artifact["paths"]["checkpoint_dir"] = str(run_dir)
        artifact["paths"]["record_dir"] = str(run_dir / "records")
    payload_path = _write_artifacts(tmp_path, spec, payload)
    run_dir.mkdir()
    with pytest.raises(LaunchError, match="fresh-only target already exists"):
        execute_payload(payload_path, source_env={"PATH": os.environ.get("PATH", "")})
    assert not (tmp_path / "submission.json").exists()


def test_checkout_binding_rejects_foreign_train_entrypoint(tmp_path: Path):
    spec, payload = _build()
    foreign_entrypoint = str((ROOT / "run.sh").resolve())
    spec["train_entrypoint_realpath"] = foreign_entrypoint
    payload["train_entrypoint_realpath"] = foreign_entrypoint
    payload["train_argv"][0] = foreign_entrypoint
    payload["train_argv_hash"] = hash_train_argv(payload["train_argv"])
    payload_path = _write_artifacts(tmp_path, spec, payload)
    with pytest.raises(LaunchError, match="entrypoint"):
        execute_payload(payload_path, source_env={"PATH": os.environ.get("PATH", "")})
    assert not (tmp_path / "submission.json").exists()


def test_execute_writes_readback_and_uses_exact_payload_argv(tmp_path: Path, monkeypatch, cpu_pool_runtime):
    spec, payload = _build()
    run_dir = tmp_path / "run"
    record_dir = run_dir / "records"
    for artifact in (spec, payload):
        artifact["paths"]["run_dir"] = str(run_dir)
        artifact["paths"]["checkpoint_dir"] = str(run_dir)
        artifact["paths"]["record_dir"] = str(record_dir)
    payload_path = _write_artifacts(tmp_path, spec, payload)
    calls = []

    def fake_run(command, **kwargs):
        calls.append((command, kwargs))
        return launch_core.subprocess.CompletedProcess(command, 0)

    monkeypatch.setattr(launch_core.subprocess, "run", fake_run)
    assert execute_payload(
        payload_path,
        source_env={
            "PATH": os.environ.get("PATH", ""),
            "SLURM_JOB_ID": "12345",
            "WANDB_API_KEY": "sentinel-secret",
        },
    ) == 0
    loaded = load_payload(payload_path)
    claim = json.loads((tmp_path / "submission.json").read_text(encoding="utf-8"))
    assert claim["schema_version"] == "tt_launch_submission_v1"
    assert claim["launch_run_id"] == loaded["launch_run_id"]
    assert claim["payload_hash"] == loaded["payload_hash"]
    assert claim["slurm_job_id"] == "12345"
    readback = json.loads(Path(loaded["paths"]["readback_path"]).read_text(encoding="utf-8"))
    assert calls[0][0] == ["bash", str(ROOT / "run.sh")]
    assert calls[0][1]["env"]["TT_LAUNCH_PAYLOAD_HASH"] == loaded["payload_hash"]
    assert calls[0][1]["env"]["WANDB_API_KEY"] == "sentinel-secret"
    assert "sentinel-secret" not in json.dumps(readback)
    assert readback["status"] == "complete"
    assert readback["slurm_job_id"] == "12345"
    assert readback["checkout_binding"] is True
    assert readback["cpu_pool_allocation"]["leader_job_id"] == "12345"
    assert calls[0][1]["env"]["TT_CPU_POOL_VALIDATED"] == "1"
    assert readback["resolved_environment"]["TT_PARENT_SELECTOR"] == {
        "value": "dft",
        "owner": "spec_owned",
        "source": "method_profile:configs/methods/dft.yaml",
        "verification": "executor_injected",
    }
    assert readback["shell_asserted_spec_keys"] == list(launch_core.SHELL_ASSERTED_SPEC_KEYS)
    with pytest.raises(LaunchError, match="already been claimed for execution"):
        execute_payload(
            payload_path,
            source_env={"PATH": os.environ.get("PATH", ""), "SLURM_JOB_ID": "12345"},
        )


def test_config_catalog_namespaces_and_strict_experiment_codec(monkeypatch):
    monkeypatch.setenv("USER", "tester")
    monkeypatch.setenv("DISCOVERY_DATA_ROOT", "/data/test")
    experiments = [
        path
        for path in (ROOT / "configs").rglob("*.yaml")
        if not ({"archive", "methods", "models", "execution_backends", "purposes"} & set(path.parts))
    ]
    models = sorted((ROOT / "configs/models").glob("*.yaml"))
    archived = list((ROOT / "configs/archive").rglob("*.yaml"))
    expected_full = {
        ROOT / profile.config_relative_path(model_id)
        for profile in EXPERIMENT_PROFILE_SPECS
        for model_id in OFFICIAL_MODEL_IDS
    }
    # Twenty full profiles share the explicit smoke purpose preset.
    assert set(experiments) == expected_full
    assert {path.stem for path in models} == set(OFFICIAL_MODEL_IDS)
    assert not archived
    for path in experiments:
        loaded = load_config_mapping(path)
        rendered = render_config_values(
            path,
            expansion_env={"USER": "tester", "DISCOVERY_DATA_ROOT": "/data/test"},
            allowed_variables=frozenset({"USER", "DISCOVERY_DATA_ROOT"}),
        )
        legacy_rendered = {
            key: _to_shell_value(value, key)
            for key, value in loaded.items()
            if value is not None
        }
        assert rendered == legacy_rendered
        assert all(isinstance(value, str) for value in rendered.values())
        relative = path.relative_to(ROOT / "configs")
        assert len(relative.parts) == 3
        assert rendered["MODEL_ID"] == relative.parts[1]
        task_path = ROOT / rendered["TASK_CONFIG_PATH"]
        assert task_path.is_file()
        assert task_path.parent == (
            ROOT / "openevolve_adapted/examples" / rendered["TASK"] / "configs"
        )
        # INITIAL_PROGRAM_POSTFIX selects the initial-program variant, which
        # must exist for every registered experiment profile.
        program_dir = ROOT / "openevolve_adapted/examples" / rendered["TASK"] / "initial_programs"
        suffix = ".cpp" if rendered["TASK"] == "ahc" else ".py"
        program_path = program_dir / f"initial_program{rendered['INITIAL_PROGRAM_POSTFIX']}{suffix}"
        assert program_path.parent == program_dir
        assert program_path.is_file(), f"{path}: missing {program_path}"
        assert "TT" + "_RENDERER_STYLE" not in rendered


def test_task_configs_pin_reviewed_current_content():
    # AC1/AC2 and Erdos include the accepted 1000s prompt budget, 1105s
    # candidate deadline, and 1205s outer watchdog. CPU task YAMLs now own
    # the unchanged slurm_bwrap policy previously stored in backend profiles.
    # All ten tasks explicitly disable the source character limit; the semantic
    # contract is also checked in test_max_code_length_config.py.
    expected_hashes = {
        "ac_inequalities/configs/ac1.yaml": "3c2c0bc592ad18849e4b0d0219d754932b2222113a55a93238c3d8d8a0ef6001",
        "ac_inequalities/configs/ac2.yaml": "4b686dfc3c5a1f9fb00eab1108256e99cb822d54709328e087cbbcf92e911a65",
        "ahc/configs/ahc039.yaml": "2e6716e1ac7c11f8ce74ece21920e53d75e682042020009c60e284694bca10f0",
        "ahc/configs/ahc058.yaml": "1dd44f8118ef46402891b6b6aa3e19fd033722639e868f1663d0c66e05108e00",
        "circle_packing/configs/n26.yaml": "c18c2344017386658b23b84f0b9d4cfa5205fb35c3686afbe148f726ae74bdc2",
        "circle_packing/configs/n32.yaml": "a5cb3972aac7a94250f1b1e64aa2d76cbb81011c24062f02dc71065c385bda0f",
        "denoising/configs/pancreas.yaml": "171eb608ce435c7b653e7c755d33a0fe625d89d6b0b602f26465cd8f1ba1d9af",
        "erdos_min_overlap/configs/erdos.yaml": "8f97e29e662bc4f0d44529834e47e7b7e1be8627bf4db8eb59df97e9406db225",
        "gpu_mode/configs/mla_decode_nvidia.yaml": "afa8a668804421f437d42ebdc14d1ac839430f8a2dce8a18b1e2308dd281fbae",
        "gpu_mode/configs/trimul.yaml": "0ea6174d3176c92478a6d43a91a56c49fbef137f7b4070a7411247314fe493ca",
    }
    config_root = ROOT / "openevolve_adapted/examples"
    observed = {}
    for relative_path in expected_hashes:
        text = (config_root / relative_path).read_text(encoding="utf-8")
        observed[relative_path] = hashlib.sha256(text.encode("utf-8")).hexdigest()
    assert observed == expected_hashes


def test_removed_thetaevolve_launch_surface_has_zero_active_references():
    forbidden_terms = (
        "CONFIG" + "_POSTFIX",
        "SMALL" + "_MODEL_NAME",
        "LAZY" + "_OUTPUT_PENALTY",
        "TT" + "_RENDERER_STYLE",
        "lazy" + "_penalty",
        # The runtime attribute/argparse dest and the CLI flag spellings are
        # not covered by the uppercase env-var term above.
        "lazy" + "_output_penalty",
        "lazy" + "-output-penalty",
        "old_code" + "_hashes",
        "init_old_code" + "_hashes",
        "check_lazy" + "_output",
        "it" + "_XL",
    )
    # Use tracked paths so local scratch files and virtual environments stay out of the scan.
    listed = subprocess.run(
        ["git", "ls-files", "-z"],
        cwd=ROOT,
        stdout=subprocess.PIPE,
        check=True,
    ).stdout.decode("utf-8")
    tracked = [Path(item) for item in listed.split("\0") if item]
    assert len(tracked) > 100, "git ls-files returned an implausibly small tree"

    # Published results and frozen fixtures preserve original command and config names.
    offenders = []
    for relative in tracked:
        if relative.parts[0] == "results" or relative.parts[:2] == ("tests", "fixtures"):
            continue
        try:
            text = (ROOT / relative).read_text(encoding="utf-8")
        except (OSError, UnicodeDecodeError):
            continue
        for term in forbidden_terms:
            if term in text:
                offenders.append(f"{relative.as_posix()}: {term}")
    assert offenders == []


def test_task_profile_does_not_own_method_parameters():
    rendered = render_config_values(
        CONFIG,
        expansion_env={"USER": "tester", "DISCOVERY_DATA_ROOT": "/data/test"},
        allowed_variables=frozenset({"USER", "DISCOVERY_DATA_ROOT"}),
    )
    assert not ({
        "TT_PARENT_SELECTOR",
        "TT_DFT_R_TARGET",
        "TT_DFT_FRONTIER_PRIOR_C",
        "TT_DFT_CANDIDATE_POOL_MULTIPLIER",
        "TT_DFT_CANDIDATE_POOL_POLICY",
        "TT_ALLOCATION_TYPE",
        "TT_LC_LAMBDA",
        "TT_ALLOCATION_LAMBDA_POLICY_JSON",
    } & set(rendered))


def test_shell_fallbacks_and_environment_owners_are_exhaustively_classified():
    spec, _payload = _build()
    shell = "\n".join(
        (ROOT / path).read_text(encoding="utf-8")
        for path in ("run.sh", "scripts/tt_train.sh")
    )
    fallback_keys = set(re.findall(r"\$\{([A-Za-z_][A-Za-z0-9_]*)[:-]", shell))
    spec_owned = set(spec["ownership_registry"]["spec_owned"])
    runtime_derived = set(spec["ownership_registry"]["runtime_derived"])
    inherited = set(INHERITED_OPERATIONAL_KEYS) | set(INHERITED_SECRET)
    explicitly_absent = set(spec["ownership_registry"]["explicitly_absent"])
    internal_or_runtime = {
        "GIT_HASH",
        "MASTER_ADDR",
        "RAY_PORT_RANGE_LOCK_FD",
        "SLIME_SCRIPT_EXTERNAL_RAY",
        "TT_LAUNCH_COMPILE_ONLY",
        "TT_LAUNCH_FAMILY",
        "TT_RESOLVED_ARGV_FILE",
        "TT_RUN_GIT_HASH",
        "TT_CPU_POOL_VALIDATED",
        "TT_CPU_POOL_ROOT",
        "group_raw",
    }
    inactive_or_resolved_exclusions = {
        **{
            key: "optional validated Qwen CLI setting absent from the default 8B payload"
            for key in (
                launch_core.QWEN38_TRAINING_OVERRIDE_KEYS
                | launch_core.QWEN3_TRAINING_OVERRIDE_KEYS
                | launch_core.QWEN_TRIAL_OVERRIDE_KEYS
            )
        },
        "TT_CHECKPOINT_ENABLED": "derived only for supported checkpoint-enabled launches",
        "TT_CHECKPOINT_STOP_AFTER": "derived from the optional checkpoint validation stop",
        "TT_RESUME_CHECKPOINT": "derived only from a committed resume checkpoint",
        "DENOISING_ENV_DIR": "inactive denoising-only task branch",
        "DENOISING_PYTHON": "inactive denoising-only task branch",
        "OPENPROBLEMS_CACHE_DIR": "inactive denoising-only task branch",
        "AHC_ENV_DIR": "inactive AHC-only task branch",
        "AHC_PYTHON": "inactive AHC-only task branch",
        "AHC_CACHE_DIR": "inactive AHC-only task branch",
        "ALE_BENCH_CACHE": "inactive AHC-only task branch",
        "AHC_GXX12_SHIM_DIR": "inactive AHC-only task branch",
        "AHC_WORKER_TIMEOUT": "inactive AHC-only task branch",
        "TT_ALLOCATION_LAMBDA_POLICY_JSON": (
            "method-owned only for tt_method_profile_v3; omitted from v2 manifests "
            "to preserve the frozen v2 ownership contract"
        ),
        "TT_LINEAGE_WEIGHTING": (
            "method-owned for explicit non-default weighting; the inverse_depth "
            "default is omitted from the resolved environment"
        ),
            "TT_GPU_PHASED_VERIFIER": (
                "compiler-only toggle omitted from disabled execution_payload_v3"
            ),
            "NUM_GPUS_PER_NODE": "spec-owned only by gpu_phased_verifier_v2 payloads",
    }
    assert all(inactive_or_resolved_exclusions.values())
    unclassified = {
        key
        for key in fallback_keys
        if key not in spec_owned
        and key not in runtime_derived
        and key not in LEGACY_SELECTOR_ENV
        and key not in inherited
        and key not in explicitly_absent
        and key not in internal_or_runtime
        and key not in inactive_or_resolved_exclusions
        and not any(key.startswith(prefix) for prefix in INHERITED_OPERATIONAL_PREFIXES)
    }
    assert unclassified == set()
    assert set(launch_core.COMPILER_DEFAULTS) <= set(spec["resolved_values"])

    owner_sets = {
        name: set(values)
        for name, values in spec["ownership_registry"].items()
        if name != "code_default_owned"
    }
    names = sorted(owner_sets)
    for index, left in enumerate(names):
        for right in names[index + 1 :]:
            assert owner_sets[left].isdisjoint(owner_sets[right]), (left, right)


def test_slurm_bootstrap_operational_environment_survives_executor_filtering():
    source = {
        "HF_HOME": "/scratch/hf",
        "HUGGINGFACE_HUB_CACHE": "/scratch/hf/hub",
        "HF_DATASETS_CACHE": "/scratch/hf/datasets",
        "WANDB_CACHE_DIR": "/scratch/wandb",
        "TRITON_CACHE_DIR": "/scratch/triton",
        "NCCL_DEBUG": "INFO",
        "TORCH_NCCL_BLOCKING_WAIT": "1",
        "TORCH_NCCL_ASYNC_ERROR_HANDLING": "1",
        "SLIME_DESTROY_WORLD_PROCESS_GROUP": "0",
        "OMP_NUM_THREADS": "1",
        "WANDB_API_KEY": "secret",
        "AMBIENT_UNCLASSIFIED": "must-not-pass",
    }
    filtered = inherited_environment(source)
    assert set(source) - {"AMBIENT_UNCLASSIFIED"} == set(filtered)


def test_launcher_only_inherits_the_exact_slime_world_lifecycle_key():
    source = {
        "SLIME_DESTROY_WORLD_PROCESS_GROUP": "0",
        "SLIME_UNCLASSIFIED_RUNTIME_OPTION": "must-not-pass",
    }

    assert inherited_environment(source) == {
        "SLIME_DESTROY_WORLD_PROCESS_GROUP": "0",
    }


def test_runtime_shell_uses_hard_aware_nofile_and_current_nccl_error_handling():
    train_script = (ROOT / "scripts" / "tt_train.sh").read_text(encoding="utf-8")
    slurm = (ROOT / "hpc_bash" / "submit_tt.slurm").read_text(encoding="utf-8")

    assert 'NOFILE_SOFT_LIMIT_BEFORE="$(ulimit -Sn)"' in train_script
    assert 'NOFILE_HARD_LIMIT="$(ulimit -Hn)"' in train_script
    assert 'ulimit -Sn "$NOFILE_TARGET"' in train_script
    assert "/proc/sys/fs/file-nr" in train_script
    assert "export TORCH_NCCL_ASYNC_ERROR_HANDLING=1" in slurm
    assert "export NCCL_ASYNC_ERROR_HANDLING=" not in slurm


def test_gpu_phased_shell_uses_job_scoped_ray_without_global_cleanup():
    train_script = (ROOT / "scripts" / "tt_train.sh").read_text(encoding="utf-8")
    cleanup_start = train_script.index(
        'elif [ "$GPU_PHASED_JOB_SCOPED_RAY" = "1" ]; then'
    )
    cleanup_end = train_script.index(
        'elif [ "${SLIME_SCRIPT_EXTERNAL_RAY}" != "1" ]; then', cleanup_start
    )
    phased_cleanup = train_script[cleanup_start:cleanup_end]
    assert "pkill" not in phased_cleanup
    assert "ray stop" not in phased_cleanup
    assert "unset RAY_ADDRESS" in phased_cleanup

    assert '--num-gpus "${NUM_GPUS_PER_NODE}"' in train_script
    assert '--num-cpus "${SLURM_CPUS_PER_TASK}"' in train_script
    assert (
        'if [ "$GPU_PHASED_JOB_SCOPED_RAY" = "1" ]; then\n'
        '  TRAIN_LAYOUT_ARGS+=(--num-gpus-per-node "${NUM_GPUS_PER_NODE}")'
        in train_script
    )
    assert "--include-dashboard=false" in train_script
    assert (
        "export RAY_DEDUP_LOGS_ALLOW_REGEX='stage=guardian_armed'"
        in train_script
    )
    phased_framework_export = (
        'if [ "$GPU_PHASED_JOB_SCOPED_RAY" = "1" ] || [ "${MODEL_ID:-}" = "qwen38_27b" ] '
        '|| [ "${TT_BRIDGE060_RUNTIME:-0}" = "1" ]; then\n'
        '  export PYTHONPATH="$TT_RUNTIME_PYTHONPATH"\n'
        "fi"
    )
    assert train_script.count(phased_framework_export) == 1
    assert train_script.index(phased_framework_export) < train_script.index(
        "ray start --head"
    )
    non_phased_framework_export = (
        'if [ "$GPU_PHASED_JOB_SCOPED_RAY" != "1" ]; then\n'
        '  export PYTHONPATH="$TT_RUNTIME_PYTHONPATH"\n'
        "fi"
    )
    assert train_script.count(non_phased_framework_export) == 1
    assert train_script.index(non_phased_framework_export) > train_script.index(
        "ray start --head"
    )
    dedup_export = train_script.index(
        "export RAY_DEDUP_LOGS_ALLOW_REGEX='stage=guardian_armed'"
    )
    assert dedup_export < train_script.index("ray start --head")
    assert dedup_export < train_script.index(
        "run_tt_train_driver {RAY_PORT_RANGE_LOCK_FD}>&-"
    )
    assert "--ray-client-server-port=0" not in train_script
    assert '--ray-client-server-port "${RAY_CLIENT_SERVER_PORT}"' in train_script
    assert (
        '--dashboard-agent-listen-port "${RAY_DASHBOARD_AGENT_LISTEN_PORT}"'
        in train_script
    )
    for flag in (
        "--object-manager-port",
        "--node-manager-port",
        "--min-worker-port",
        "--max-worker-port",
        "--dashboard-port",
        "--dashboard-agent-grpc-port",
        "--runtime-env-agent-port",
        "--metrics-export-port",
        "--redis-shard-ports",
    ):
        assert flag in train_script
    assert "RAY_PORT_RANGE_SLOT_COUNT=2" in train_script
    assert "RAY_PORT_RANGE_WIDTH=1000" in train_script
    assert "RAY_REDIS_SHARD_PORT=$((range_base + 9))" in train_script
    assert (
        "export TT_GPU_PHASED_APP_PORT_MIN=$((range_base + 10))"
        in train_script
    )
    assert (
        "export TT_GPU_PHASED_APP_PORT_MAX=$((range_base + 275))"
        in train_script
    )
    assert (
        "export TT_GPU_PHASED_TRAIN_MASTER_PORT=$((range_base + 276))"
        in train_script
    )
    assert "RAY_WORKER_PORT_MIN=$((range_base + 277))" in train_script
    assert "flock -n \"$RAY_PORT_RANGE_LOCK_FD\"" in train_script
    assert "no collision-free phased Ray port range is available" in train_script
    assert "trap release_gpu_phased_ray_port_lease EXIT" in train_script
    assert "ray start --head \\" in train_script
    assert "{RAY_PORT_RANGE_LOCK_FD}>&-" in train_script
    assert "run_tt_train_driver {RAY_PORT_RANGE_LOCK_FD}>&-" in train_script
    assert (
        "phased job-scoped client-server address: "
        "${MASTER_ADDR}:${RAY_CLIENT_SERVER_PORT}"
    ) in train_script
    assert (
        "phased job-scoped dashboard-agent address: "
        "${MASTER_ADDR}:${RAY_DASHBOARD_AGENT_LISTEN_PORT}"
    ) in train_script
    assert 'export RAY_ADDRESS="${MASTER_ADDR}:${RAY_HEAD_PORT}"' in train_script
    assert '/tmp/r.${SLURM_JOB_ID}.XXXXXX' in train_script
    phased_mktemp = re.search(
        r'RAY_TMP_DIR="\$\(mktemp -d "(?P<template>/tmp/r\.\$\{SLURM_JOB_ID\}\.XXXXXX)"\)"',
        train_script,
    )
    assert phased_mktemp is not None
    assert "TT_LAUNCH_RUN_ID" not in phased_mktemp.group(0)
    port_probe = re.search(
        r"if ! python3 -c '(?P<program>.*?)' \"\$MASTER_ADDR\"",
        train_script,
        flags=re.DOTALL,
    )
    assert port_probe is not None
    assert compile(
        port_probe.group("program"),
        "<gpu-phased-ray-port-probe>",
        "exec",
    ) is not None


def test_gpu_phased_ray_temp_root_fits_linux_af_unix_path_budget():
    train_script = (ROOT / "scripts" / "tt_train.sh").read_text(
        encoding="utf-8"
    )
    phased_mktemp = re.search(
        r'RAY_TMP_DIR="\$\(mktemp -d "(?P<template>/tmp/r\.\$\{SLURM_JOB_ID\}\.XXXXXX)"\)"',
        train_script,
    )
    assert phased_mktemp is not None

    job_id = "9" * 20
    session_relative = Path(
        "session_9999-12-31_23-59-59_999999_2147483647/sockets/plasma_store"
    )
    template_root = (
        phased_mktemp.group("template")
        .replace("${SLURM_JOB_ID}", job_id)
        .replace("XXXXXX", "ABCDEF")
    )
    template_socket = str(Path(template_root) / session_relative)
    assert len(os.fsencode(template_socket)) <= 107


def test_gpu_phased_guardian_markers_bypass_ray_cross_actor_deduplication():
    program = r'''
from ray._private.ray_constants import RAY_DEDUP_LOGS_ALLOW_REGEX
from ray._private.ray_logging import LogDeduplicator

assert RAY_DEDUP_LOGS_ALLOW_REGEX == "stage=guardian_armed"
deduplicator = LogDeduplicator(
    agg_window_s=5,
    allow_re=RAY_DEDUP_LOGS_ALLOW_REGEX,
    skip_re=None,
)
expected = []
emitted = []
for rank in range(4):
    line = (
        f"GPU_PHASED engine_rank={rank} stage=guardian_armed "
        f"guardian_phase=armed guardian_pid={1000 + rank} "
        f"guardian_start_time_ticks={2000 + rank} "
        f"sentinel_phase=armed sentinel_pid={3000 + rank} "
        f"sentinel_start_time_ticks={4000 + rank}"
    )
    expected.append(line)
    for batch in deduplicator.deduplicate(
        {"ip": "127.0.0.1", "pid": str(rank), "lines": [line]}
    ):
        emitted.extend(batch["lines"])
assert emitted == expected
assert deduplicator.recent == {}
'''
    environment = os.environ.copy()
    environment["RAY_DEDUP_LOGS"] = "1"
    environment["RAY_DEDUP_LOGS_ALLOW_REGEX"] = "stage=guardian_armed"
    subprocess.run(
        [sys.executable, "-c", program],
        env=environment,
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        timeout=10,
        check=True,
    )


def test_gpu_phased_ray_port_leases_are_exclusive_and_released_on_owner_death(
    tmp_path: Path,
):
    train_script = (ROOT / "scripts" / "tt_train.sh").read_text(
        encoding="utf-8"
    )
    lease_fragment = train_script[
        train_script.index('RAY_PORT_RANGE_LOCK_FD=""') : train_script.index(
            'if [ -z "$MODEL_ARTIFACT_NAME" ]; then'
        )
    ]

    range_width = 32
    range_base = None
    for candidate in range(24000, 60000, range_width * 2):
        sockets = []
        try:
            for port in range(candidate, candidate + range_width * 2):
                sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
                sock.bind(("127.0.0.1", port))
                sockets.append(sock)
        except PermissionError:
            pytest.skip("sandbox does not allow localhost socket binding")
        except OSError:
            pass
        else:
            range_base = candidate
            break
        finally:
            for sock in sockets:
                sock.close()
    assert range_base is not None

    lease_root = tmp_path / "leases"
    common = (
        "set -e\n"
        + lease_fragment
        + f'RAY_PORT_LEASE_ROOT="{lease_root}"\n'
        + f"RAY_PORT_RANGE_BASE={range_base}\n"
        + f"RAY_PORT_RANGE_WIDTH={range_width}\n"
        + "RAY_PORT_RANGE_SLOT_COUNT=2\n"
        + 'MASTER_ADDR="127.0.0.1"\n'
    )

    def start_holder(ready_path: Path):
        process = subprocess.Popen(
            [
                "bash",
                "-c",
                common
                + "acquire_gpu_phased_ray_port_lease\n"
                + f'printf "%s\\n" "$RAY_PORT_RANGE_SLOT" > "{ready_path}"\n'
                + "trap release_gpu_phased_ray_port_lease EXIT\n"
                + "read -r _\n",
            ],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
        deadline = time.monotonic() + 10
        while not ready_path.exists() and process.poll() is None:
            assert time.monotonic() < deadline
            time.sleep(0.02)
        assert process.poll() is None
        return process

    first_ready = tmp_path / "first.ready"
    second_ready = tmp_path / "second.ready"
    first = start_holder(first_ready)
    second = start_holder(second_ready)
    try:
        assert {first_ready.read_text().strip(), second_ready.read_text().strip()} == {
            "0",
            "1",
        }
        unavailable = subprocess.run(
            [
                "bash",
                "-c",
                common
                + "acquire_gpu_phased_ray_port_lease && exit 0\n"
                + "exit 75\n",
            ],
            text=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            timeout=10,
        )
        assert unavailable.returncode == 75

        first.kill()
        first.wait(timeout=10)
        reacquired = subprocess.run(
            [
                "bash",
                "-c",
                common
                + "acquire_gpu_phased_ray_port_lease\n"
                + 'printf "%s\\n" "$RAY_PORT_RANGE_SLOT"\n'
                + "release_gpu_phased_ray_port_lease\n",
            ],
            text=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            timeout=10,
            check=True,
        )
        assert reacquired.stdout.strip() == "0"
    finally:
        if first.poll() is None:
            first.kill()
            first.wait(timeout=10)
        if second.poll() is None:
            assert second.stdin is not None
            second.stdin.write("\n")
            second.stdin.flush()
            second.wait(timeout=10)


def test_gpu_phased_smoke_readme_requires_one_complete_rollout():
    readme = (ROOT / "openevolve_adapted" / "examples" / "gpu_mode" / "README.md").read_text(encoding="utf-8")

    assert (
        'tail -F "logs/gpu-trimul-phased-smoke-repA_${JOB_ID}.out"'
        in readme
    )
    assert "scancel \"$JOB_ID\"" not in readme
    _, payload = build_launch_artifacts(
        config=ROOT / "configs/gpu_mode/qwen3_8b/trimul.yaml",
        method=METHOD, purpose="smoke", run_label="repA",
    )
    env = payload["base_job_env"]
    engines = int(env["ACTOR_NUM_GPUS_PER_NODE"]) // int(env["ROLLOUT_NUM_GPUS_PER_ENGINE"])
    assert {int(rank) for rank in re.findall(r"engine_rank=(\d+)", readme)} == set(range(engines))
    for marker in (
        "stage=guardian_armed",
        "guardian_phase=armed",
        "sentinel_phase=armed",
        "GPU_PHASED rollout_id=0 stage=generation_complete children=64",
        f"GPU_PHASED rollout_id=0 stage=rollout_engines_unloaded engines={engines}",
        "GPU_PHASED rollout_id=0 stage=canary_complete slots=4",
        "GPU_PHASED rollout_id=0 stage=quiescence_complete verified=<real-request-count>",
        "GPU_PHASED rollout_id=0 stage=commit_complete children=64",
        'sacct -j "$JOB_ID" -o JobID,State,ExitCode,Elapsed',
        "`COMPLETED` with exit code `0:0`",
    ):
        assert marker in readme
    assert "zero or more `stage=verifier_progress`" in readme
    assert "one work-conserving queue" in readme
    assert "`unique_started>4` while\n  `completed<4`" in readme
    assert "single complete rollout" in readme
    assert (
        "GPU_PHASED rollout_id=1 stage=rollout_engines_onloaded "
        f"tags=kv_cache,cuda_graph engines={engines}"
        not in readme
    )
    assert "require 16 four-wide waves" not in readme
    assert "four-wide waves" not in readme


def test_megatron_actor_registers_world_before_megatron_and_primes_pp_world():
    actor = (ROOT / "slime" / "backends" / "megatron_utils" / "actor.py").read_text(encoding="utf-8")

    super_init = actor.index("super().init(args, role, with_ref, with_opd_teacher)")
    register_world = actor.index("register_default_process_group(timeout=")
    megatron_init = actor.index("\n        init(args)\n", register_world)
    assert super_init < register_world < megatron_init
    assert 'os.getenv("SLIME_DESTROY_WORLD_PROCESS_GROUP", "1").lower() not in {' in actor
    assert "if args.use_critic:" in actor
    assert 'if not args.colocate:' in actor
    assert 'world_reload_incompatible_reasons.append("the custom actor-critic process group is not reloadable")' in actor
    assert '"the non-colocated weight-update process groups are not reloadable"' in actor
    assert "if destroy_world_enabled and world_reload_incompatible_reasons:" in actor
    assert "elif destroy_world_enabled:" in actor

    wake_start = actor.index("    def wake_up(self) -> None:")
    wake_end = actor.index("    def _get_rollout_data", wake_start)
    wake_body = actor[wake_start:wake_end]
    reload_world = wake_body.index("reload_process_groups()")
    pp_guard = wake_body.index("mpu.get_pipeline_model_parallel_world_size() > 2")
    prime_world = wake_body.index("dist.barrier(device_ids=[torch.cuda.current_device()])")
    assert reload_world < pp_guard < prime_world


def test_launcher_repo_root_matches_its_own_depth():
    # REPO_ROOT is how the launcher locates train.py, and it is derived from the
    # launcher's own path. The real-shell tests that would catch a wrong parent
    # count are skipped on Windows and `bash -n` cannot see the error, so pin
    # the depth statically: moving the file must update this line with it.
    launcher = ROOT / "scripts/tt_train.sh"
    assignments = [
        line
        for line in launcher.read_text(encoding="utf-8").splitlines()
        if line.startswith("REPO_ROOT=")
    ]
    assert len(assignments) == 1, assignments
    assert "BASH_SOURCE[0]" in assignments[0]
    assert assignments[0].count("/..") == len(launcher.relative_to(ROOT).parent.parts)


@pytest.mark.skipif(os.name == "nt", reason="shell compiler is exercised under Linux/WSL")
def test_real_shell_compiler_produces_canonical_unique_flags():
    spec, payload = _build(compiler=None)
    argv = payload["train_argv"]
    assert _arg_values_for_test(argv, "--num-rollout") == ["1"]
    for flag in (
        "--tt-parent-selector",
        "--num-rollout",
        "--num-steps-per-rollout",
        "--rollout-batch-size",
        "--n-samples-per-prompt",
        "--tt-dft-r-target",
        "--tt-dft-frontier-prior-c",
    ):
        assert argv.count(flag) == 1
    assert argv.count("--tt-execution-evidence-v2-enabled") == 1
    assert "--tt-batch-audit-enabled" not in argv
    assert "--partial-rollout" not in argv
    assert argv.count("--use-lora") == 1
    assert _arg_values_for_test(argv, "--lora-target-modules") == [
        "linear_qkv",
        "linear_proj",
        "linear_fc1",
        "linear_fc2",
    ]
    assert "--train-backend" not in argv
    assert payload["base_job_env"]["TT_BRIDGE060_RUNTIME"] == "1"
    assert spec["winning_sources"]["TT_BRIDGE060_RUNTIME"] == "canonical_runtime:bridge060"
    assert _arg_values_for_test(argv, "--train-env-vars") == [launch_core.BRIDGE060_TRAIN_ENV_JSON]
    assert argv.count("--sglang-enable-metrics") == 1
    assert argv.count("--sglang-disable-prefill-cuda-graph") == 1
    normalized = [
        token.replace(str(ROOT.resolve()), "<REPO_ROOT>").replace(
            payload["base_job_env"]["SAVE_PATH"], "<SAVE_PATH>"
        )
        for token in argv
    ]
    assert len(normalized) == 248
    assert hash_train_argv(normalized) == (
        "26dc23078ecc339b633608bcf787b36039e68431f515ce923c1887f91fb9dc4e"
    )
    normalized_env = {
        key: value.replace(str(ROOT.resolve()), "<REPO_ROOT>").replace(
            payload["base_job_env"]["SAVE_PATH"], "<SAVE_PATH>"
        )
        for key, value in payload["base_job_env"].items()
    }
    golden_contract = {
        "purpose": spec["purpose"],
        "run_label": spec["run_label"],
        "precedence": spec["precedence"],
        "winning_sources": spec["winning_sources"],
        "ownership_registry": spec["ownership_registry"],
        "method": {
            **spec["method"],
            "profile_path": spec["method"]["profile_path"].replace(
                str(ROOT.resolve()), "<REPO_ROOT>"
            ),
        },
        "task": {
            **spec["task"],
            "config_path": spec["task"]["config_path"].replace(
                str(ROOT.resolve()), "<REPO_ROOT>"
            ),
        },
        "model": {
            **spec["model"],
            "profile_path": spec["model"]["profile_path"].replace(
                str(ROOT.resolve()), "<REPO_ROOT>"
            ),
        },
        "sampling": spec["sampling"],
        "invariants": spec["invariants"],
        "run_identity": spec["run_identity"],
        "base_job_env": normalized_env,
        "train_argv": normalized,
    }
    # YAML-owned chunk sizing changes provenance, not the default argv.
    assert "TT_PARTIAL_ROLLOUT" not in normalized_env
    assert "TT_PARTIAL_ROLLOUT" not in spec["winning_sources"]
    assert normalized_env["TT_LOG_PROBS_CHUNK_SIZE"] == "2048"
    assert spec["winning_sources"]["TT_LOG_PROBS_CHUNK_SIZE"].startswith("task_profile:")
    # Nested backend and CPU-pool bindings also contain checkout-local paths.
    golden_contract = json.loads(json.dumps(golden_contract).replace(str(ROOT.resolve()), "<REPO_ROOT>"))
    # The source-release contract omits the optional W&B team and binds its project.
    assert hash_object({"golden": golden_contract}, "unused") == (
        "8d8a40df91d47d00180c7498920ded6f49a03692da25ad505046f779e903c6a5"
    )


@pytest.mark.skipif(os.name == "nt", reason="shell compiler is exercised under Linux/WSL")
@pytest.mark.parametrize("backend", ["auto", "flash", "fused", "unfused", "local"])
def test_real_shell_attention_backend_needs_no_separate_allowlist(backend):
    # The launcher forwards one policy; Megatron/Bridge validates its enum.
    captured: dict = {}

    def _capture(root, values, derived, *, source_env):
        captured["call"] = (root, dict(values), dict(derived), dict(source_env))
        return compile_train_argv(root, values, derived, source_env=source_env)

    _build(compiler=_capture)
    root, values, derived, source_env = captured["call"]
    assert "VALIDATED_ATTENTION_BACKENDS" not in values
    values["ATTENTION_BACKEND"] = backend
    argv = compile_train_argv(root, values, derived, source_env=source_env)
    assert _arg_values_for_test(argv, "--attention-backend") == [backend]

    # Already-resolved jobs may still carry the retired key; it must be inert,
    # even when its stale value disagrees with the requested policy.
    legacy = dict(values, VALIDATED_ATTENTION_BACKENDS="retired-value")
    assert compile_train_argv(root, legacy, derived, source_env=source_env) == argv


@pytest.mark.parametrize(
    ("method", "encoded"),
    (
        (
            MAX_LINEAR_METHOD,
            '{"end":1.0,"start":0.0,"type":"linear_progress"}',
        ),
        (
            MAX_CENTERED_SIGMOID_METHOD,
            '{"type":"centered_sigmoid_v1"}',
        ),
    ),
)
@pytest.mark.skipif(os.name == "nt", reason="shell compiler is exercised under Linux/WSL")
def test_real_shell_compiler_emits_lambda_policy_once(method: Path, encoded: str):
    _spec, payload = _build(method=method, compiler=None, purpose="full")
    argv = payload["train_argv"]

    assert _arg_values_for_test(argv, "--tt-parent-selector") == ["dft"]
    assert _arg_values_for_test(argv, "--tt-allocation-type") == ["max"]
    assert _arg_values_for_test(
        argv, "--tt-allocation-lambda-policy-json"
    ) == [encoded]
    assert "--tt-lc-lambda" not in argv
    assert payload["base_job_env"]["TT_ALLOCATION_LAMBDA_POLICY_JSON"] == encoded


@pytest.mark.parametrize(
    "method",
    (
        MAX_LINEAR_FULL_SOURCE_METHOD,
        MAX_CENTERED_SIGMOID_FULL_SOURCE_METHOD,
    ),
)
@pytest.mark.skipif(os.name == "nt", reason="shell compiler is exercised under Linux/WSL")
def test_real_shell_compiler_emits_full_source_policy_once(method: Path):
    _spec, payload = _build(method=method, compiler=None, purpose="full")
    argv = payload["train_argv"]

    assert "--tt-dft-candidate-pool-policy" not in argv
    assert "TT_DFT_CANDIDATE_POOL_POLICY" not in payload["base_job_env"]


def _arg_values_for_test(argv: list[str], flag: str) -> list[str]:
    index = argv.index(flag)
    values = []
    for token in argv[index + 1 :]:
        if token.startswith("--"):
            break
        values.append(token)
    return values


@pytest.mark.skipif(os.name == "nt", reason="shell compiler is exercised under Linux/WSL")
def test_real_shell_full_profile_has_frozen_normalized_golden():
    spec, payload = _build(
        purpose="full",
        compiler=None,
    )
    normalized = [
        token.replace(str(ROOT.resolve()), "<REPO_ROOT>").replace(
            payload["base_job_env"]["SAVE_PATH"], "<SAVE_PATH>"
        )
        for token in payload["train_argv"]
    ]
    normalized_env = {
        key: value.replace(str(ROOT.resolve()), "<REPO_ROOT>").replace(
            payload["base_job_env"]["SAVE_PATH"], "<SAVE_PATH>"
        )
        for key, value in payload["base_job_env"].items()
    }
    golden_contract = {
        "purpose": spec["purpose"],
        "run_label": spec["run_label"],
        "precedence": spec["precedence"],
        "winning_sources": spec["winning_sources"],
        "ownership_registry": spec["ownership_registry"],
        "method": {
            **spec["method"],
            "profile_path": spec["method"]["profile_path"].replace(
                str(ROOT.resolve()), "<REPO_ROOT>"
            ),
        },
        "task": {
            **spec["task"],
            "config_path": spec["task"]["config_path"].replace(
                str(ROOT.resolve()), "<REPO_ROOT>"
            ),
        },
        "model": {
            **spec["model"],
            "profile_path": spec["model"]["profile_path"].replace(
                str(ROOT.resolve()), "<REPO_ROOT>"
            ),
        },
        "sampling": spec["sampling"],
        "invariants": spec["invariants"],
        "run_identity": spec["run_identity"],
        "base_job_env": normalized_env,
        "train_argv": normalized,
    }
    assert len(normalized) == 248
    assert hash_train_argv(normalized) == (
        "b145cb04c81e5e0acc5d86a530a285baabd55713b86dd17543cca563f3956361"
    )
    golden_contract = json.loads(json.dumps(golden_contract).replace(str(ROOT.resolve()), "<REPO_ROOT>"))
    # Full and smoke share the same portable tracking defaults.
    assert hash_object({"golden": golden_contract}, "unused") == (
        "4568ca9cf0d4e39d4dbd4c5be39d987465bd8c1dcf26462c287bbb7bf5c90711"
    )
