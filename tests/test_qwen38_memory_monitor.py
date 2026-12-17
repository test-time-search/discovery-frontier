"""Exercise shared submit monitoring and the Qwen3.8 shim without GPU/Ray."""

from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess
import sys

import pytest


ROOT = Path(__file__).resolve().parents[1]
WRAPPER = ROOT / "hpc_bash/submit_tt_qwen38.slurm"
COMMON_WRAPPER = ROOT / "hpc_bash/submit_tt.slurm"


def _run_wrapper(
    tmp_path, *, model_id="qwen3_8b", enabled=None,
    train_status=0, probe_failure=False, loop_failure=False,
    slurm_job_id="12345",
):
    project = tmp_path / "project with spaces"
    (project / "hpc_bash").mkdir(parents=True)
    for relative in ("scripts/config/site_env.sh", "slime/utils/discovery_site.py"):
        target = project / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes((ROOT / relative).read_bytes())
    scratch = tmp_path / "scratch"
    deps = scratch / "deps/discovery-frontier"
    (deps / "Megatron-Bridge/3rdparty/Megatron-LM").mkdir(parents=True)
    (deps / "preflight-environment-ready.json").write_text("{}")
    payload = project / "payload.json"
    payload.write_text(json.dumps({
        "model": {"model_id": model_id},
        "repo_root_realpath": str(project),
    }))
    common = COMMON_WRAPPER.read_text()
    monitor_block = common.split("# GPU memory sampling (all models, default on)", 1)[1]
    monitor_block = monitor_block.split("# End GPU memory sampling setup.", 1)[0]
    entrypoint = project / "hpc_bash/submit_tt.slurm"
    entrypoint.write_text(
        '#!/bin/bash\nset -Eeuo pipefail\n'
        'PROJECT_DIR="$SLURM_SUBMIT_DIR"\n'
        'PAYLOAD_MODEL_ID="$TEST_MODEL_ID"\n'
        'mkdir -p "$PROJECT_DIR/logs"\n'
        + monitor_block
        + '\nprintf "TRAIN_CALLED %s %s\\n" "$1" "$2"\n'
        'sleep 0.2\nbash -c \'exit "$TEST_TRAIN_STATUS"\'\n'
        'echo TRAIN_COMPLETED\n'
    )
    binary = tmp_path / "bin"
    binary.mkdir()
    monitor = binary / "nvidia-smi"
    monitor.write_text(
        f"#!{sys.executable}\n"
        "import os, signal, sys, time\n"
        "from pathlib import Path\n"
        "root = Path(os.environ['TEST_MONITOR_ROOT'])\n"
        "with (root / 'monitor-calls').open('a') as calls:\n"
        "    calls.write(' '.join(sys.argv[1:]) + '\\n')\n"
        "if '--loop=5' not in sys.argv:\n"
        "    if os.environ['TEST_PROBE_FAILURE'] == '1': sys.exit(9)\n"
        "    print('timestamp, index, uuid, memory.total, memory.used, memory.free, utilization.gpu', flush=True)\n"
        "    print('2026/09/06 00:00:00, 0, GPU-test, 143771, 50000, 93771, 90', flush=True)\n"
        "    sys.exit(0)\n"
        "try: os.fstat(9)\n"
        "except OSError: (root / 'monitor-fd9-closed').write_text('yes')\n"
        "if os.environ['TEST_LOOP_FAILURE'] == '1': sys.exit(8)\n"
        "def stop(*args):\n"
        "    (root / 'monitor-stopped').write_text('yes')\n"
        "    sys.exit(0)\n"
        "signal.signal(signal.SIGTERM, stop)\n"
        "(root / 'monitor-started').write_text(str(os.getpid()))\n"
        "print('2026/09/06 00:00:05, 0, GPU-test, 143771, 60000, 83771, 99', flush=True)\n"
        "while True: time.sleep(0.05)\n"
    )
    monitor.chmod(0o755)
    env = {
        **os.environ,
        "SLURM_SUBMIT_DIR": str(project),
        "SCRATCH_BASE": str(scratch),
        "PATH": str(binary) + os.pathsep + os.environ["PATH"],
        "TEST_MODEL_ID": model_id,
        "TEST_TRAIN_STATUS": str(train_status),
        "TEST_MONITOR_ROOT": str(tmp_path),
        "TEST_PROBE_FAILURE": str(int(probe_failure)),
        "TEST_LOOP_FAILURE": str(int(loop_failure)),
    }
    for key in ("TT_GPU_MEMORY_LOG", "SLURM_JOB_ID"):
        env.pop(key, None)
    if enabled is not None:
        env["TT_GPU_MEMORY_LOG"] = enabled
    if slurm_job_id is not None:
        env["SLURM_JOB_ID"] = slurm_job_id
    if model_id == "qwen38_27b":
        entrypoint = WRAPPER
    result = subprocess.run(
        ["bash", str(entrypoint), "--payload", str(payload)],
        env=env, capture_output=True, text=True, timeout=10,
    )
    return result, project / f"logs/gpu_memory_{slurm_job_id}.csv"


@pytest.mark.parametrize("model_id", ["qwen3_8b", "qwen38_27b"])
@pytest.mark.parametrize("train_status", [0, 7])
def test_monitor_defaults_on_cleans_up_and_preserves_training_status(tmp_path, model_id, train_status):
    result, log = _run_wrapper(tmp_path, model_id=model_id, train_status=train_status)
    assert result.returncode == train_status, result.stderr
    assert "TRAIN_CALLED --payload" in result.stdout
    assert "interval_seconds=5" in result.stdout
    assert (tmp_path / "monitor-started").exists()
    assert (tmp_path / "monitor-stopped").exists()
    assert (tmp_path / "monitor-fd9-closed").exists()
    assert (tmp_path / "monitor-calls").read_text().count("--loop=5") == 1
    assert len(log.read_text().splitlines()) == 3


@pytest.mark.parametrize("model_id", ["qwen3_8b", "qwen38_27b"])
def test_monitor_explicit_disable_does_not_launch_sampler(tmp_path, model_id):
    result, log = _run_wrapper(tmp_path, model_id=model_id, enabled="0")
    assert result.returncode == 0, result.stderr
    assert "TRAIN_CALLED" in result.stdout
    assert not log.exists()
    assert not (tmp_path / "monitor-started").exists()


def test_monitor_warns_and_continues_if_gpu_query_fails(tmp_path):
    result, _log = _run_wrapper(tmp_path, probe_failure=True)
    assert result.returncode == 0
    assert "TRAIN_COMPLETED" in result.stdout
    assert "WARNING: GPU memory sampling unavailable" in result.stderr
    assert not (tmp_path / "monitor-started").exists()


@pytest.mark.parametrize("train_status", [0, 7])
def test_monitor_failure_warns_without_changing_training_status(tmp_path, train_status):
    result, _log = _run_wrapper(tmp_path, train_status=train_status, loop_failure=True)
    assert result.returncode == train_status
    assert "sampler exited" in result.stderr


def test_monitor_rejects_invalid_switch(tmp_path):
    result, _log = _run_wrapper(tmp_path, enabled="typo")
    assert result.returncode == 2
    assert "TRAIN_CALLED" not in result.stdout


@pytest.mark.parametrize("model_id", ["qwen3_8b", "qwen38_27b"])
def test_old_model_specific_switch_is_ignored(tmp_path, monkeypatch, model_id):
    monkeypatch.setenv("TT_QWEN38_MEMORY_LOG", "0")
    result, log = _run_wrapper(tmp_path, model_id=model_id)
    assert result.returncode == 0, result.stderr
    assert log.exists()
    assert (tmp_path / "monitor-calls").read_text().count("--loop=5") == 1


def test_sampler_is_owned_only_by_common_wrapper_without_legacy_branches():
    common, shim = COMMON_WRAPPER.read_text(), WRAPPER.read_text()
    assert "--loop=5" not in shim
    assert common.count("--loop=5") == 1
    assert "TT_QWEN38_MEMORY_LOG" not in common + shim
    assert "TT_GPU_MEMORY_LOG_IN_COMMON" not in common + shim


def test_monitor_without_slurm_job_warns_and_skips(tmp_path):
    result, log = _run_wrapper(tmp_path, slurm_job_id=None)
    assert result.returncode == 0, result.stderr
    assert "no Slurm job id" in result.stderr
    assert "TRAIN_COMPLETED" in result.stdout
    assert not log.exists()
    assert not (tmp_path / "monitor-calls").exists()


def test_erdos_cli_resolves_explicit_32k_trial_and_two_round_pause():
    argv = [
        sys.executable, "-m", "tools.tt_launch", "dry-run",
        "--config", "configs/erdos_min_overlap/qwen38_27b/erdos.yaml",
        "--method", "configs/methods/dft.yaml",
        "--purpose", "full", "--replicate", "repMemR",
        "--set", "TT_CONTEXT_WINDOW=32768",
        "--set", "TT_PHASE1_MAX_TOKENS=26000",
        "--set", "ROLLOUT_MAX_RESPONSE_LEN=32768",
        "--set", "TENSOR_MODEL_PARALLEL_SIZE=4",
        "--set", "ROLLOUT_NUM_GPUS_PER_ENGINE=2",
        "--save-interval", "1", "--checkpoint-stop-after", "2",
    ]
    result = subprocess.run(argv, cwd=ROOT, capture_output=True, text=True, timeout=30)
    assert result.returncode == 0, result.stderr
    payload = json.loads(result.stdout)["payload"]
    env = payload["base_job_env"]
    for key, value in {
        "NUM_ROLLOUT": "50", "SAVE_INTERVAL": "1", "TT_CHECKPOINT_STOP_AFTER": "2",
        "TT_CONTEXT_WINDOW": "32768", "TT_PHASE1_MAX_TOKENS": "26000",
        "ROLLOUT_MAX_RESPONSE_LEN": "32768", "TT_GROUPS_PER_BATCH": "8", "TT_GROUP_SIZE": "64",
        "TENSOR_MODEL_PARALLEL_SIZE": "4", "ROLLOUT_NUM_GPUS_PER_ENGINE": "2",
    }.items():
        assert env[key] == value
    assert payload["model"]["model_id"] == "qwen38_27b"
