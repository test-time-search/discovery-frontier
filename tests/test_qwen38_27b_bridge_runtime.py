from __future__ import annotations

import inspect
import json
import os
from pathlib import Path
import subprocess
import sys
from types import ModuleType, SimpleNamespace

import pytest

from tools import bridge060_qwen38_27b_capacity as capacity
from slime.utils import qwen38_artifact
from tools import qwen38_27b_bridge as provider
from slime.backends.megatron_utils.misc_utils import resolve_use_gloo_process_groups
from slime.ray import train_actor


ROOT = Path(__file__).resolve().parents[1]
MODEL_SCRIPT = ROOT / "scripts" / "models" / "qwen38-27B.sh"
CAPACITY_WRAPPER = ROOT / "hpc_bash" / "preflight_bridge060_qwen38_27b_capacity.slurm"
SUBMIT_WRAPPER = ROOT / "hpc_bash" / "submit_tt_qwen38.slurm"


def _runtime_args(**overrides):
    values = dict(provider.EXPECTED_RUNTIME)
    values.update(overrides)
    return SimpleNamespace(**values)


@pytest.mark.parametrize("value", [True, False])
def test_gloo_process_group_flag_uses_new_megatron_name(value):
    args = SimpleNamespace(use_gloo_process_groups=value)

    assert resolve_use_gloo_process_groups(args) is value


@pytest.mark.parametrize("value", [True, False])
def test_gloo_process_group_flag_falls_back_to_legacy_megatron_name(value):
    args = SimpleNamespace(enable_gloo_process_groups=value)

    assert resolve_use_gloo_process_groups(args) is value


def test_gloo_process_group_flag_prefers_new_megatron_name():
    args = SimpleNamespace(
        use_gloo_process_groups=False,
        enable_gloo_process_groups=True,
    )

    assert resolve_use_gloo_process_groups(args) is False


def test_gloo_process_group_flag_rejects_unknown_megatron_api():
    with pytest.raises(AttributeError, match="define neither"):
        resolve_use_gloo_process_groups(SimpleNamespace())


@pytest.mark.parametrize("tp,sequence_parallel", [(1, False), (2, True), (4, True), (8, True)])
def test_production_provider_requires_tp_to_fit_actual_gpus(monkeypatch, tp, sequence_parallel):
    monkeypatch.setenv("WORLD_SIZE", "8")
    args = _runtime_args(tensor_model_parallel_size=tp, sequence_parallel=sequence_parallel)
    provider._require_runtime(args)

    with pytest.raises(RuntimeError, match="tensor_model_parallel_size"):
        provider._require_runtime(_runtime_args(tensor_model_parallel_size=16))
    monkeypatch.setenv("WORLD_SIZE", "16")
    provider._require_runtime(args)
    monkeypatch.setenv("WORLD_SIZE", "0")
    with pytest.raises(RuntimeError, match="WORLD_SIZE"):
        provider._require_runtime(args)


@pytest.mark.parametrize("tp", [1, 2, 4])
def test_production_provider_forwards_dynamic_runtime_fields(tp):
    marker = object()
    args = _runtime_args(
        tensor_model_parallel_size=tp,
        sequence_parallel=tp != 1,
        params_dtype=marker,
        pipeline_dtype=marker,
        gradient_accumulation_fusion=False,
        recompute_granularity="full",
        recompute_method="uniform",
        recompute_num_layers=1,
        decoder_first_pipeline_num_layers=None,
        decoder_last_pipeline_num_layers=None,
    )
    target = SimpleNamespace()

    provider._copy_runtime_provider_fields(target, args)

    assert target.tensor_model_parallel_size == tp
    assert target.sequence_parallel is (tp != 1)
    assert target.params_dtype is marker
    assert target.pipeline_dtype is marker
    assert target.gradient_accumulation_fusion is False
    assert target.recompute_granularity == "full"
    assert target.recompute_method == "uniform"
    assert target.recompute_num_layers == 1
    assert target.mtp_num_layers == 0


def test_production_provider_binds_pinned_mcore_process_groups():
    target = SimpleNamespace(_pg_collection=None)
    pg_collection = object()

    provider._bind_provider_process_groups(target, pg_collection)

    assert target._pg_collection is pg_collection
    with pytest.raises(RuntimeError, match="requires the ProcessGroupCollection"):
        provider._bind_provider_process_groups(target, None)


def test_production_provider_accepts_pinned_mcore_context_kwargs():
    parameters = inspect.signature(
        provider.qwen38_27b_bridge_model_provider
    ).parameters

    assert "config" in parameters
    assert "pg_collection" in parameters


def test_production_provider_binds_groups_before_bridge_model_build(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
):
    built_model = object()
    pg_collection = object()

    class FakeBridgeProvider:
        _pg_collection = None

        def provide(self, **kwargs):
            assert self._pg_collection is pg_collection
            assert kwargs == {
                "pre_process": False,
                "post_process": True,
                "vp_stage": 2,
            }
            return built_model

    args = _runtime_args(hf_checkpoint=str(tmp_path))
    megatron_module = ModuleType("megatron")
    bridge_module = ModuleType("megatron.bridge")
    bridge_module.AutoBridge = object()
    training_module = ModuleType("megatron.training")
    training_module.get_args = lambda: args
    megatron_module.bridge = bridge_module
    megatron_module.training = training_module
    monkeypatch.setitem(sys.modules, "megatron", megatron_module)
    monkeypatch.setitem(sys.modules, "megatron.bridge", bridge_module)
    monkeypatch.setitem(sys.modules, "megatron.training", training_module)
    monkeypatch.setenv("WORLD_SIZE", "8")
    monkeypatch.setattr(qwen38_artifact, "validate_shared_artifact", lambda _path: {})
    cached = FakeBridgeProvider()
    provider._copy_runtime_provider_fields(cached, args)
    monkeypatch.setattr(provider, "_PROVIDER", cached)
    monkeypatch.setattr(provider, "_PROVIDER_KEY", provider._provider_key(tmp_path.resolve(), args))

    model = provider.qwen38_27b_bridge_model_provider(
        pre_process=False,
        post_process=True,
        vp_stage=2,
        config=object(),
        pg_collection=pg_collection,
    )

    assert model is built_model


def test_qwen38_model_script_freezes_formal_precision_and_chunk_contract():
    source = MODEL_SCRIPT.read_text(encoding="utf-8")

    for token in (
        "--custom-model-provider-path tools.qwen38_27b_bridge.qwen38_27b_bridge_model_provider",
        '--seq-length "$TT_CONTEXT_WINDOW"',
        '--log-probs-chunk-size "$TT_LOG_PROBS_CHUNK_SIZE"',
        "--norm-epsilon 1e-6",
        "--mtp-num-layers 0",
        "--bf16",
    ):
        assert source.count(token) == 1
    assert "--layernorm-epsilon" not in source
    assert "--fp16" not in source
    assert "--no-gradient-accumulation-fusion" not in source


@pytest.mark.parametrize("model_id", ["qwen38_27b", "qwen3_8b"])
def test_formal_qwen_runtime_keeps_repo_tools_ahead_of_megatron(tmp_path, model_id):
    source = (ROOT / "scripts" / "tt_train.sh").read_text(encoding="utf-8")
    block = source.split("# Megatron-LM also ships", 1)[1].split(
        "# Avoid a burst of idle CPU workers", 1
    )[0]
    result = subprocess.run(
        ["bash", "-e", "-c", "# Megatron-LM also ships" + block
         + '\nprintf "%s" "$TT_RUNTIME_PYTHONPATH"'],
        env={
            "PATH": os.environ["PATH"],
            "MODEL_ID": model_id,
            "TT_BRIDGE060_RUNTIME": "1" if model_id == "qwen3_8b" else "0",
            "REPO_ROOT": str(ROOT),
            "MEGATRON_RUNTIME_DIR": "/megatron",
            "PYTHONPATH": "/inherited",
            "SCRATCH_BASE": str(tmp_path),
            "SLIME_ENV_NAME": "discovery-frontier",
            "SLURM_JOB_ID": "123456",
        },
        check=True, capture_output=True, text=True,
    )
    assert result.stdout == f"{ROOT}:{ROOT}/openevolve_adapted:/megatron:/inherited"
    assert source.count('"${TRAIN_ACTOR_ENV_ARGS[@]}"') == 2


@pytest.mark.parametrize("model_id", ["qwen38_27b", "qwen3_8b", "gpt_oss_120b"])
def test_runtime_env_selects_model_specific_bridge_contract_before_ray(model_id):
    source = (ROOT / "scripts" / "tt_train.sh").read_text(encoding="utf-8")
    block = "TRAIN_ACTOR_ENV_ARGS=()" + source.split("TRAIN_ACTOR_ENV_ARGS=()", 1)[1].split("\nesac", 1)[0] + "\nesac"
    assert source.index(block) < source.index("ray start --head")
    result = subprocess.run(
        ["bash", "-c", block + '\nprintf "%s\\0" "$TORCHINDUCTOR_COMPILE_THREADS" "$CUDA_DEVICE_MAX_CONNECTIONS" "$GOMAXPROCS" "${TRAIN_ACTOR_ENV_ARGS[@]}"'],
        check=True, capture_output=True, text=True,
        env={"PATH": os.environ["PATH"], "MODEL_ID": model_id,
             "TT_BRIDGE060_RUNTIME": "1" if model_id == "qwen3_8b" else "0",
             "TORCHINDUCTOR_COMPILE_THREADS": "32", "CUDA_DEVICE_MAX_CONNECTIONS": "8", "GOMAXPROCS": "16"},
    )
    values = result.stdout.rstrip("\0").split("\0")
    if model_id == "qwen38_27b":
        assert values[:4] == ["1", "1", "2", "--train-env-vars"]
        assert json.loads(values[4]) == {
            "BRIDGE060_QWEN38_IPC_PRIVATE_POOL": "1",
            "CUDA_DEVICE_MAX_CONNECTIONS": "1",
            "GOMAXPROCS": "2",
            "TORCHINDUCTOR_COMPILE_THREADS": "1",
        }
    elif model_id == "qwen3_8b":
        assert values[:4] == ["1", "1", "2", "--train-env-vars"]
        assert json.loads(values[4]) == {
            "BRIDGE060_IPC_PRIVATE_POOL": "1",
            "CUDA_DEVICE_MAX_CONNECTIONS": "1",
            "GOMAXPROCS": "2",
            "TORCHINDUCTOR_COMPILE_THREADS": "1",
            "TT_BRIDGE060_RUNTIME": "1",
        }
    else:
        assert values == ["32", "8", "16"]


def _run_real_ray_start_block(
    tmp_path, model_id, *, external=False, fail_stage="", inherited_prestart=None
):
    source = (ROOT / "scripts" / "tt_train.sh").read_text(encoding="utf-8")
    block = source.split("# Megatron-LM also ships", 1)[1].split("\nexport TRITON_DISABLE=1", 1)[0]
    block = "# Megatron-LM also ships" + block
    # Execute the real branch without starting Ray, allocating ports, or GPUs.
    stubs = r'''
mktemp() {
  case "$*" in
    *diagnostics*) command mktemp "$@" ;;
    *) printf '%s\n' "$TEST_RAY_TMP" ;;
  esac
}
timeout() { shift; "$@"; }
release_gpu_phased_ray_port_lease() { :; }
acquire_gpu_phased_ray_port_lease() {
  printf 'LEASE_CALL\n'
  [ "$TEST_FAIL_STAGE" != port ] || return 41
  exec {RAY_PORT_RANGE_LOCK_FD}</dev/null
  RAY_PORT_RANGE_SLOT=3
  RAY_HEAD_PORT=45123
  RAY_OBJECT_MANAGER_PORT=45124
  RAY_NODE_MANAGER_PORT=45125
  RAY_WORKER_PORT_MIN=45200
  RAY_WORKER_PORT_MAX=45299
  RAY_DASHBOARD_PORT=45126
  RAY_CLIENT_SERVER_PORT=45127
  RAY_DASHBOARD_AGENT_LISTEN_PORT=45128
  RAY_DASHBOARD_AGENT_GRPC_PORT=45129
  RAY_RUNTIME_ENV_AGENT_PORT=45130
  RAY_METRICS_EXPORT_PORT=45131
  RAY_REDIS_SHARD_PORT=45132
}
python3() {
  [ "$1" = -c ] || return 0
  printf '%s\n' 45123
}
ray() {
  bash -c 'printf "HEAD_PRESTART=%s\n" "${RAY_prestart_worker_first_driver-unset}"'
  printf 'RAY_CALL\0%s\0' "$PYTHONPATH"
  printf '%s\0' "$@"
  printf '\n'
  [ "$TEST_FAIL_STAGE" != ray ] || return 42
}
'''
    env = {
        **os.environ,
        "MODEL_ID": model_id,
        "TT_BRIDGE060_RUNTIME": "1" if model_id == "qwen3_8b" else "0",
        "REPO_ROOT": str(ROOT),
        "CKPT_DIR": str(tmp_path / "run"),
        "SCRATCH_BASE": str(tmp_path),
        "SLIME_ENV_NAME": "discovery-frontier",
        "SLURM_JOB_ID": "123456",
        "SLURM_CPUS_PER_TASK": "208",
        "MEGATRON_RUNTIME_DIR": "/megatron",
        "PYTHONPATH": "/inherited",
        "GPU_PHASED_JOB_SCOPED_RAY": "0",
        "SLIME_SCRIPT_EXTERNAL_RAY": "1" if external else "0",
        "MASTER_ADDR": "127.0.0.1",
        "GPUS_PER_NODE": "8",
        "TEST_RAY_TMP": str(tmp_path / "ray"),
        "TEST_FAIL_STAGE": fail_stage,
    }
    env.pop("RAY_ADDRESS", None)
    env.pop("RAY_prestart_worker_first_driver", None)
    if inherited_prestart is not None:
        env["RAY_prestart_worker_first_driver"] = inherited_prestart
    if external:
        env["RAY_ADDRESS"] = "127.0.0.1:54321"
    driver = r'''
bash -c 'printf "DRIVER_ADDRESS=%s\nDRIVER_PRESTART=%s\n" "${RAY_ADDRESS-}" "${RAY_prestart_worker_first_driver-unset}"'
'''
    return subprocess.run(
        ["bash", "-e", "-c", stubs + block + driver],
        env=env, cwd=ROOT, capture_output=True, text=True,
    )


@pytest.mark.parametrize("model_id", ["qwen38_27b", "qwen3_8b"])
@pytest.mark.parametrize("inherited_prestart", [None, "1"])
def test_real_ray_start_preserves_address_and_scopes_prestart(
    tmp_path, model_id, inherited_prestart
):
    result = _run_real_ray_start_block(
        tmp_path, model_id, inherited_prestart=inherited_prestart
    )
    assert result.returncode == 0, result.stderr
    expected_prestart = "0"
    assert f"HEAD_PRESTART={expected_prestart}" in result.stdout.splitlines()
    assert f"DRIVER_PRESTART={expected_prestart}" in result.stdout.splitlines()
    calls = [line for line in result.stdout.splitlines() if line.startswith("RAY_CALL\0")]
    assert len(calls) == 1
    _, head_pythonpath, *argv = calls[0].rstrip("\0").split("\0")
    assert argv[:2] == ["start", "--head"]
    assert argv[argv.index("--temp-dir") + 1] == str(tmp_path / "ray")
    assert argv[argv.index("--num-gpus") + 1] == "8"
    assert argv[argv.index("--num-cpus") + 1] == "208"
    assert head_pythonpath == f"{ROOT}:{ROOT}/openevolve_adapted:/megatron:/inherited"
    assert argv.count("--port") == 1
    port = argv[argv.index("--port") + 1]
    assert port == "45123"
    assert "LEASE_CALL" in result.stdout.splitlines()
    assert "--include-dashboard=false" in argv
    assert argv[argv.index("--dashboard-port") + 1] == "45126"
    assert "--dashboard-host=0.0.0.0" not in argv
    assert f"DRIVER_ADDRESS=127.0.0.1:{port}" in result.stdout.splitlines()


@pytest.mark.parametrize("model_id", ["qwen38_27b", "qwen3_8b"])
def test_real_ray_start_preserves_external_qwen_cluster(tmp_path, model_id):
    result = _run_real_ray_start_block(tmp_path, model_id, external=True)
    assert result.returncode == 0, result.stderr
    assert "RAY_CALL\0" not in result.stdout
    assert "LEASE_CALL" not in result.stdout
    assert "DRIVER_ADDRESS=127.0.0.1:54321" in result.stdout.splitlines()


@pytest.mark.parametrize(("fail_stage", "exit_code"), [("port", 41), ("ray", 42)])
@pytest.mark.parametrize("model_id", ["qwen38_27b", "qwen3_8b"])
def test_qwen_ray_start_failure_does_not_launch_driver(tmp_path, model_id, fail_stage, exit_code):
    result = _run_real_ray_start_block(tmp_path, model_id, fail_stage=fail_stage)
    assert result.returncode == exit_code
    assert "DRIVER_ADDRESS=" not in result.stdout
    assert "LEASE_CALL" in result.stdout
    assert ("RAY_CALL\0" in result.stdout) is (fail_stage == "ray")


def test_nonformal_model_cannot_start_legacy_ray_runtime(tmp_path):
    result = _run_real_ray_start_block(tmp_path, "gpt_oss_120b")
    assert result.returncode == 2
    assert "unsupported formal Ray runtime" in result.stderr
    assert "RAY_CALL\0" not in result.stdout
    assert "DRIVER_ADDRESS=" not in result.stdout


def test_gradient_norm_diagnostic_is_saved_by_global_rank_zero():
    model_runtime = (
        ROOT / "slime" / "backends" / "megatron_utils" / "model.py"
    ).read_text(encoding="utf-8")
    grad_save_block = model_runtime.split(
        "if args.ci_save_grad_norm is not None:", 1
    )[1].split("elif args.ci_load_grad_norm is not None:", 1)[0]
    assert "dist.get_rank() == 0" in grad_save_block


def test_safetensors_header_rejects_truncated_input(tmp_path: Path):
    path = tmp_path / "broken.safetensors"
    path.write_bytes(b"short")

    with pytest.raises(ValueError, match="header length prefix"):
        capacity._safetensors_header(path)


def test_text_exclusion_uses_source_index_after_transformers_filters_diagnostics():
    evidence = capacity._validate_text_loader_diagnostics(
        {"missing_keys": [], "unexpected_keys": [], "error_msgs": []},
        {"tensor_categories": {"text": 851, "vision": 333, "mtp": 15}},
    )

    assert evidence == {
        "ignored_source_tensor_count": 348,
        "ignored_source_tensor_categories": {"vision": 333, "mtp": 15},
    }


def test_text_exclusion_rejects_true_residual_unexpected_keys():
    with pytest.raises(ValueError, match="non-vision/non-MTP"):
        capacity._validate_text_loader_diagnostics(
            {
                "missing_keys": [],
                "unexpected_keys": ["unexpected.weight"],
                "error_msgs": [],
            },
            {"tensor_categories": {"text": 851, "vision": 333, "mtp": 15}},
        )


def test_capacity_result_is_finalized_before_shared_artifact_publication():
    wrapper = CAPACITY_WRAPPER.read_text(encoding="utf-8")

    assert f'REPO_WRAPPER_REL="{CAPACITY_WRAPPER.relative_to(ROOT).as_posix()}"' in wrapper
    assert wrapper.count("--stage publish") == 1
    assert wrapper.index('payload["status"] = "gate_passed_pending_slurm_completion"') < wrapper.index(
        "--stage publish"
    )


def test_qwen38_submit_wrapper_selects_the_validated_bridge_runtime():
    wrapper = SUBMIT_WRAPPER.read_text(encoding="utf-8")

    assert 'source "${PROJECT_DIR}/scripts/config/site_env.sh"' in wrapper
    assert "export TT_QWEN38_SUBMIT_SHIM=1" in wrapper
    assert 'exec 9>"${DEPS_ROOT}/environment.lock"' in wrapper
    assert "flock -s -n 9" in wrapper
    assert "CUDA_MODULE" not in wrapper


def test_maintained_submit_wrapper_routes_qwen38_to_its_fixed_runtime():
    wrapper = (ROOT / "hpc_bash" / "submit_tt.slurm").read_text(
        encoding="utf-8"
    )

    assert 'PAYLOAD_MODEL_ID="$(python3 -c' in wrapper
    assert 'source "${PAYLOAD_REPO_ROOT}/scripts/config/site_modules.sh"' in wrapper
    assert 'CUDA/12.8.0' not in wrapper
    assert 'SLIME_ENV_NAME="${SLIME_ENV_NAME:-' not in wrapper
    assert 'elif [ -d "$BASE_DIR/Megatron-LM" ]; then' not in wrapper
    assert "qwen38_27b payloads must use hpc_bash/submit_tt_qwen38.slurm" in wrapper
    assert "command -v nvcc" in wrapper
    assert 'micromamba activate "$SLIME_ENV_NAME"' in wrapper
    assert 'BRIDGE_MEGATRON_DIR="${DEPS_ROOT}/Megatron-Bridge/3rdparty/Megatron-LM"' in wrapper
    assert 'export PYTHONPATH="$BASE_DIR:$BASE_DIR/openevolve_adapted:${BRIDGE_MEGATRON_DIR}"' in wrapper
    assert "python -m slime.utils.qwen38_runtime runtime-probe" in wrapper
    assert "qwen38_runtime_probe_${SLURM_JOB_ID:-local}.json" in wrapper
    assert 'export PYTHONNOUSERSITE=1' in wrapper
    assert '${BRIDGE_MEGATRON_DIR}:${PYTHONPATH:-}' not in wrapper


def test_train_actor_maps_ray_numeric_ids_over_slurm_gpu_uuids(monkeypatch):
    visible = [f"GPU-{index}" for index in range(8)]
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", ",".join(visible))
    monkeypatch.setattr(train_actor.ray, "get_gpu_ids", lambda: [4])

    assert train_actor.get_local_gpu_id() == 4
    assert train_actor._local_gpu_ordinal("GPU-6", visible) == 6


def test_qwen38_train_rank_must_match_local_gpu_ordinal():
    args = SimpleNamespace(
        custom_model_provider_path=provider.QWEN38_27B_PROVIDER_PATH,
        num_gpus_per_node=8,
    )

    train_actor._validate_qwen38_rank_device(args, rank=5, local_rank=5)
    with pytest.raises(RuntimeError, match="rank/GPU placement mismatch"):
        train_actor._validate_qwen38_rank_device(args, rank=5, local_rank=4)
