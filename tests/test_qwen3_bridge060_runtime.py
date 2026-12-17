"""CPU contract checks for the shared Qwen3-8B training runtime."""

import copy
import json
import os
from pathlib import Path
import subprocess
from types import SimpleNamespace

import pytest

from slime.utils import bridge060_runtime
from tools.tt_launch import core
from test_qwen3_bridge_recompute import _args, _fake_bridge, _load_factory
from test_qwen38_bridge_adapter_backups import make_export


ROOT = Path(__file__).resolve().parents[1]
TRIAL = {
    # Exercise explicit overrides independently of the defaults.
    "TT_SGLANG_SERVER_CONCURRENCY": "64",
    "TENSOR_MODEL_PARALLEL_SIZE": "1",
    "ROLLOUT_NUM_GPUS_PER_ENGINE": "2",
    "TT_SGLANG_MEM_FRACTION_STATIC": "0.85",
    "TT_GENERATION_DIAGNOSTICS": "1",
    "TT_SGLANG_ROUTER_POLICY": "round_robin",
    "TT_BRIDGE060_RUNTIME": "1",
}


def build(monkeypatch, overrides=None, *, ambient=None):
    monkeypatch.setattr(core, "repository_revision", lambda root: "a" * 40)
    return core.build_launch_artifacts(
        config=ROOT / "configs/ahc/qwen3_8b/ahc058.yaml",
        method=ROOT / "configs/methods/dft.yaml", purpose="full", run_label="repB060",
        launch_run_id="00000000-0000-4000-8000-000000000002",
        run_timestamp_utc="20250101T0000Z",
        source_env={"USER": "tester", "PATH": os.environ["PATH"], **(ambient or {})},
        overrides={"SAVE_INTERVAL": "1", **(overrides or {})}, checkpoint_stop_after=1,
    )


def test_explicit_trial_preserves_workload_and_owns_runtime_and_router(monkeypatch):
    spec, payload = build(monkeypatch, TRIAL)
    argv, env = payload["train_argv"], payload["base_job_env"]
    expected = {
        "--actor-num-gpus-per-node": "8", "--tensor-model-parallel-size": "1",
        "--rollout-num-gpus-per-engine": "2", "--sglang-mem-fraction-static": "0.85",
        "--rollout-batch-size": "8", "--n-samples-per-prompt": "64",
        "--over-sampling-batch-size": "8", "--sglang-server-concurrency": "64",
        "--tt-context-window": "32768", "--rollout-max-response-len": "32768",
        "--seq-length": "32768",
        "--tt-phase1-max-tokens": "25000", "--tt-renderer-style": "qwen3",
        "--recompute-granularity": "full", "--recompute-method": "uniform",
        "--recompute-num-layers": "1", "--lora-dim": "32", "--lora-alpha": "16",
        "--sglang-router-policy": "round_robin", "--tt-checkpoint-stop-after": "1",
        "--train-env-vars": bridge060_runtime.TRAIN_ENV_JSON,
    }
    for flag, value in expected.items():
        assert core._arg_values(argv, flag) == [value], flag
    for key, value in TRIAL.items():
        assert env[key] == value
        assert spec["winning_sources"][key] == "cli_override"
        assert key in spec["ownership_registry"]["spec_owned"]
    for flag in ("--sequence-parallel", "--custom-model-provider-path", "--sglang-disable-decode-cuda-graph", "--sglang-disable-cuda-graph"):
        assert flag not in argv
    start = argv.index("--lora-target-modules") + 1
    assert "--sglang-enable-metrics" in argv
    assert argv.count("--sglang-disable-prefill-cuda-graph") == 1
    assert env["AHC_EXECUTION_MODE"] == "local"
    assert argv[start:start + 4] == ["linear_qkv", "linear_proj", "linear_fc1", "linear_fc2"]
    core._validate_payload_evidence(payload)
    core._validate_model_binding(payload)


def test_fresh_runtime_is_bridge060_and_ambient_cannot_change_it(monkeypatch):
    original = build(monkeypatch)
    assert build(monkeypatch, ambient=TRIAL) == original
    argv = original[1]["train_argv"]
    assert core._arg_values(argv, "--train-env-vars") == [bridge060_runtime.TRAIN_ENV_JSON]
    # Fresh resolves now use Bridge 0.6; ambient settings still cannot change
    # the runtime or the frozen routing policy.
    assert core._arg_values(argv, "--sglang-router-policy") == ["round_robin"]
    assert argv.count("--sglang-disable-prefill-cuda-graph") == 1
    monkeypatch.setenv("TT_BRIDGE060_RUNTIME", "1")
    assert not bridge060_runtime.enabled(SimpleNamespace())


@pytest.mark.parametrize("key,value", [("TT_BRIDGE060_RUNTIME", "true"), ("TT_SGLANG_ROUTER_POLICY", "random")])
def test_invalid_runtime_options_rejected(monkeypatch, key, value):
    with pytest.raises(core.LaunchError, match=key):
        build(monkeypatch, {**TRIAL, key: value})


@pytest.mark.parametrize("flag,value", [("--sglang-router-policy", "cache_aware"), ("--train-env-vars", "{}")])
def test_frozen_runtime_and_router_drift_rejected(monkeypatch, flag, value):
    _, payload = build(monkeypatch, TRIAL)
    argv = copy.copy(payload["train_argv"])
    argv[argv.index(flag) + 1] = value
    with pytest.raises(core.LaunchError):
        core._assert_qwen_trial_argv(argv, values=payload["base_job_env"])


@pytest.mark.parametrize("change", ["missing_prefill_gate", "disable_decode", "disable_all"])
def test_migrated_graph_policy_preserves_decode_and_rejects_frozen_drift(monkeypatch, change):
    _, payload = build(monkeypatch, TRIAL)
    argv = copy.copy(payload["train_argv"])
    if change == "missing_prefill_gate":
        argv.remove("--sglang-disable-prefill-cuda-graph")
    elif change == "disable_decode":
        argv.append("--sglang-disable-decode-cuda-graph")
    else:
        argv.append("--sglang-disable-cuda-graph")
    with pytest.raises(core.LaunchError):
        core._assert_qwen_trial_argv(argv, values=payload["base_job_env"])


def test_generic_provider_binds_real_mcore_groups_without_qwen38_architecture():
    class Provider:
        hidden_size = 4096
        num_layers = 36

        def finalize(self):
            assert self.context_parallel_size == 1
            assert self.recompute_granularity == "full"
            assert self.bf16 is True

        def provide(self, **kwargs):
            return self._pg_collection, kwargs

    provider = Provider()
    factory = _load_factory(import_autobridge=lambda: _fake_bridge(provider, []))
    args = _args(tensor_model_parallel_size=1, sequence_parallel=False,
                 context_parallel_size=1, bf16=True, train_env_vars=bridge060_runtime.TRAIN_ENV,
                 recompute_granularity="full", recompute_method="uniform", recompute_num_layers=1)
    provide = factory(args)
    groups = object()
    assert provide(pg_collection=groups) == (groups, {"pre_process": True, "post_process": True})
    assert (provider.hidden_size, provider.num_layers) == (4096, 36)
    with pytest.raises(RuntimeError, match="ProcessGroupCollection"):
        provide()


def test_migrated_offloaded_lora_exports_current_adapter_backups():
    _, iterator, backups, instances, _ = make_export(overrides={
        "custom_model_provider_path": None, "train_env_vars": bridge060_runtime.TRAIN_ENV,
    })
    weights = dict(row for chunk in iterator.get_hf_weight_chunks(backups) for row in chunk)
    assert "merged0" in weights and "legacy" not in weights
    assert len(instances) == 1 and instances[0].closed
    assert backups["vp_stages.0.adapter.linear_in.weight"].transfers == 1


def test_scripts_parse_and_limits_precede_private_ray_start():
    scripts = ["scripts/tt_train.sh", "hpc_bash/submit_tt.slurm",
               "hpc_bash/submit_tt_qwen3.slurm"]
    for path in scripts:
        subprocess.run(["bash", "-n", str(ROOT / path)], check=True)
    source = (ROOT / scripts[0]).read_text()
    assert source.index("export TORCHINDUCTOR_COMPILE_THREADS=1 CUDA_DEVICE_MAX_CONNECTIONS=1 GOMAXPROCS=2") < source.index("ray start --head")
    assert 'export RAY_ADDRESS="${MASTER_ADDR}:${RAY_HEAD_PORT}"' in source
    assert "Bridge 0.6 uses a private head" in source
    assert "pkill " not in source and "ray stop --force" not in source


def test_formal_batch_shell_finds_existing_scratch_mamba(tmp_path):
    source = (ROOT / "hpc_bash/submit_tt.slurm").read_text()
    assert 'MAMBA_EXE="$(discovery_find_micromamba)"' in source
    runtime_bin = tmp_path / "bin"
    runtime_bin.mkdir()
    mamba = runtime_bin / "micromamba"
    mamba.write_text("#!/bin/sh\nexit 0\n")
    mamba.chmod(0o755)
    result = subprocess.run(
        ["/bin/bash", "-ec", 'source "$1"; discovery_find_micromamba', "test", str(ROOT / "scripts/config/site_env.sh")],
        env={"PATH": "/usr/bin:/bin", "SCRATCH_BASE": str(tmp_path)},
        capture_output=True, text=True,
    )
    assert result.returncode == 0 and result.stdout.strip() == str(mamba)


@pytest.mark.parametrize("module_path", ["", "/module/gcc/lib64:/module/gmp/lib"])
def test_locked_runtime_libraries_precede_compiler_modules_before_probe(tmp_path, module_path):
    source = (ROOT / "hpc_bash/submit_tt.slurm").read_text()
    line = next(line for line in source.splitlines() if line.lstrip().startswith("export LD_LIBRARY_PATH="))
    assert source.index(line) < source.index("python -m slime.utils.qwen38_runtime runtime-probe")
    env = {"CONDA_PREFIX": str(tmp_path)}
    if module_path:
        env["LD_LIBRARY_PATH"] = module_path
    result = subprocess.run(
        ["/bin/bash", "-eu", "-c", line + '\nprintf "%s" "$LD_LIBRARY_PATH"'],
        env=env, capture_output=True, text=True, check=True,
    )
    assert result.stdout.split(":")[0] == str(tmp_path / "lib")
    assert result.stdout == str(tmp_path / "lib") + (":" + module_path if module_path else "")
