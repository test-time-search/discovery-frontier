"""CPU launch checks for runtime retirement and preflight environment binding."""

import copy
import json
import os
from pathlib import Path
import subprocess
import sys

import pytest

from slime.utils.bridge060_runtime import TRAIN_ENV_JSON
from tools.tt_launch import core
from tools.tt_launch.registry import inherited_environment


ROOT = Path(__file__).resolve().parents[1]
Q3_CONFIGS = tuple(sorted(ROOT.glob("configs/*/qwen3_8b/*.yaml")))
Q3_FORMAL_CONFIGS = tuple(p for p in Q3_CONFIGS if not p.stem.endswith("_smoke"))


def build(config, *, purpose="full", overrides=None, ambient=None):
    return core.build_launch_artifacts(
        config=config, method=ROOT / "configs/methods/dft.yaml", purpose=purpose,
        run_label="repRuntime", launch_run_id="00000000-0000-4000-8000-000000000001",
        run_timestamp_utc="20260912T1200Z", overrides=overrides or {},
        source_env={"USER": "tester", "PATH": os.environ["PATH"], **(ambient or {})},
    )


@pytest.mark.parametrize("config", Q3_FORMAL_CONFIGS, ids=lambda p: str(p.relative_to(ROOT)))
@pytest.mark.parametrize("purpose", ["full", "smoke"])
def test_every_new_8b_payload_freezes_bridge060(config, purpose):
    assert len(Q3_FORMAL_CONFIGS) == 10
    spec, payload = build(config, purpose=purpose)
    env, argv = payload["base_job_env"], payload["train_argv"]
    assert env["TT_BRIDGE060_RUNTIME"] == "1"
    assert spec["winning_sources"]["TT_BRIDGE060_RUNTIME"] == "canonical_runtime:bridge060"
    assert "TT_BRIDGE060_RUNTIME" in spec["ownership_registry"]["spec_owned"]
    assert core._arg_values(argv, "--train-env-vars") == [TRAIN_ENV_JSON]
    assert core._arg_values(argv, "--seq-length") == [env["TT_CONTEXT_WINDOW"]]
    assert argv.count("--sglang-disable-prefill-cuda-graph") == 1
    assert "--sglang-disable-decode-cuda-graph" not in argv
    assert "--sglang-disable-cuda-graph" not in argv
    assert "--rollout-top-p" not in argv and "--rollout-top-k" not in argv
    core._validate_payload_evidence(payload)


def test_ambient_cannot_restore_retired_runtime():
    config = ROOT / "configs/ahc/qwen3_8b/ahc058.yaml"
    assert build(config, ambient={"TT_BRIDGE060_RUNTIME": "0"}) == build(config)
    with pytest.raises(core.LaunchError, match="TT_BRIDGE060_RUNTIME"):
        build(config, overrides={"TT_BRIDGE060_RUNTIME": "0"})


def test_old_runtime_is_rejected_without_rewriting_frozen_payload():
    _, payload = build(ROOT / "configs/ahc/qwen3_8b/ahc058.yaml")
    payload["base_job_env"].pop("TT_BRIDGE060_RUNTIME")
    before = copy.deepcopy(payload)
    with pytest.raises(core.LaunchError, match="legacy Qwen3-8B runtime is retired"):
        core._assert_canonical_argv(payload["train_argv"], values=payload["base_job_env"])
    assert payload == before


def test_preflight_paths_and_user_site_isolation_reach_child_python():
    source = {
        "PATH": os.environ["PATH"], "PYTHONNOUSERSITE": "1",
        "MEGATRON_DIR": "/tmp/prevalidated/Bridge/Megatron-LM",
        "PYTHONPATH": "/tmp/prevalidated/Bridge/Megatron-LM",
        "SLIME_ENV_NAME": "discovery-frontier",
        "TT_SAMPLING_PROFILE": "ambient_must_not_leak",
    }
    env = inherited_environment(source)
    assert "TT_SAMPLING_PROFILE" not in env
    result = subprocess.run(
        [sys.executable, "-B", "-c", "import json,os,sys; print(json.dumps([sys.flags.no_user_site, os.environ['MEGATRON_DIR'], os.environ['PYTHONPATH']]))"],
        env=env, check=True, capture_output=True, text=True,
    )
    assert json.loads(result.stdout) == [1, source["MEGATRON_DIR"], source["PYTHONPATH"]]


def test_formal_shell_has_no_legacy_global_cleanup_or_fixed_dashboard():
    script = ROOT / "scripts/tt_train.sh"
    source = script.read_text()
    subprocess.run(["bash", "-n", str(script)], check=True)
    assert "pkill " not in source
    assert "ray stop --force" not in source
    assert "--dashboard-port=8265" not in source
    assert 'MEGATRON_RUNTIME_DIR="$REPO_ROOT/Megatron-LM"' not in source
    assert 'elif [ "${MODEL_ID:-}" = "qwen38_27b" ] || [ "${TT_BRIDGE060_RUNTIME:-0}" = "1" ]; then' in source
    assert "MEGATRON_DIR from the validated Bridge runtime is missing" in source


QWEN38_CONFIG = ROOT / "configs/ahc/qwen38_27b/ahc058.yaml"
CONCURRENCY = "TT_SGLANG_SERVER_CONCURRENCY"


@pytest.mark.parametrize("key,flag,value", [
    (CONCURRENCY, "--sglang-server-concurrency", "1"),
    (CONCURRENCY, "--sglang-server-concurrency", "48"),
    (CONCURRENCY, "--sglang-server-concurrency", "512"),
    ("TT_TRAIN_MAX_TOKENS_PER_GPU", "--max-tokens-per-gpu", "49152"),
    ("SAVE_DEBUG_ROLLOUT_DATA", "--save-debug-rollout-data", "/tmp/rollout-{rollout_id}.pt"),
])
def test_qwen38_launch_overrides_reach_training_argv(key, flag, value):
    spec, payload = build(QWEN38_CONFIG, overrides={key: value})
    assert payload["base_job_env"][key] == value
    assert spec["winning_sources"][key] == "cli_override"
    assert core._arg_values(payload["train_argv"], flag) == [value]


def test_qwen38_concurrency_comes_from_config_without_override():
    spec, payload = build(QWEN38_CONFIG, ambient={CONCURRENCY: "48"})
    value = core.render_config_values(QWEN38_CONFIG)[CONCURRENCY]
    assert spec["winning_sources"][CONCURRENCY].startswith("task_profile:")
    assert core._arg_values(payload["train_argv"], "--sglang-server-concurrency") == [value]


@pytest.mark.parametrize("key,value", [
    (CONCURRENCY, "0"), (CONCURRENCY, "-1"), (CONCURRENCY, "1.5"),
    (CONCURRENCY, ""), (CONCURRENCY, "32 64"), (CONCURRENCY, "nan"),
    ("ROLLOUT_NUM_GPUS_PER_ENGINE", "3"), ("ROLLOUT_NUM_GPUS_PER_ENGINE", "16"),
])
def test_qwen38_rejects_invalid_rollout_controls_before_compilation(monkeypatch, key, value):
    monkeypatch.setattr(core, "repository_revision", lambda root: "a" * 40)
    monkeypatch.setattr(core.subprocess, "run", lambda *a, **kw: pytest.fail("compiled invalid settings"))
    with pytest.raises(core.LaunchError, match=key):
        build(QWEN38_CONFIG, overrides={key: value})


@pytest.mark.parametrize("replacement", [[], ["40"], ["48", "48"]])
def test_qwen38_rejects_concurrency_argv_drift(replacement):
    _, payload = build(QWEN38_CONFIG, overrides={CONCURRENCY: "48"})
    argv = list(payload["train_argv"])
    flag = "--sglang-server-concurrency"
    index = argv.index(flag)
    argv[index:index + 2] = [token for value in replacement for token in (flag, value)]
    with pytest.raises(core.LaunchError, match=CONCURRENCY):
        core._assert_canonical_argv(argv, values=payload["base_job_env"])


def test_submit_scripts_and_shared_environment_lock():
    submit = ROOT / "hpc_bash/submit_tt.slurm"
    wrapper = ROOT / "hpc_bash/submit_tt_qwen38.slurm"
    for path in (submit, wrapper):
        subprocess.run(["bash", "-n", str(path)], check=True)
    source = submit.read_text()
    assert 'load_token_env_file "${PROJECT_DIR}/.env"' in source
    assert "login_with_exported_tokens" in source.splitlines()
    source = wrapper.read_text()
    existing = source.split('if [ -f "${DEPS_ROOT}/environment.lock" ]; then', 1)[1].split("\nelse\n", 1)[0]
    assert 'exec 9<"${DEPS_ROOT}/environment.lock"' in existing
    assert "9>" not in existing
    assert "flock -s -n 9" in source


def test_runtime_uses_per_run_cache_paths_and_system_tmp(tmp_path):
    paths = {
        "HF_HOME": "hf", "HUGGINGFACE_HUB_CACHE": "hf/hub", "HF_DATASETS_CACHE": "hf/datasets",
        "TRITON_CACHE_DIR": "triton", "WANDB_CACHE_DIR": "wandb", "WANDB_DIR": "",
    }
    ambient = {key: "/ambient" for key in [*paths, "TMPDIR", "NUMBA_CACHE_DIR", "XDG_CACHE_HOME"]}
    setup = (ROOT / "run.sh").read_text().split("# setup paths\n", 1)[1].split("# wandb\n", 1)[0]
    result = subprocess.run(
        ["bash", "-c", "set -eu\n" + setup + "\nenv -0"],
        env={**inherited_environment(ambient), "PATH": os.environ["PATH"], "SAVE_PATH": str(tmp_path)},
        capture_output=True, check=True, text=True,
    )
    env = dict(row.split("=", 1) for row in result.stdout.split("\0") if row)
    assert env["TMPDIR"] == "/tmp"
    assert "NUMBA_CACHE_DIR" not in env and "XDG_CACHE_HOME" not in env
    for key, relative in paths.items():
        assert Path(env[key]) == tmp_path / relative
