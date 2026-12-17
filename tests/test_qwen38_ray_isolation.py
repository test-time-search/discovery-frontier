"""Execute isolated shell sections with inert stubs: never start/stop real Ray."""

import os
from pathlib import Path
import subprocess

import pytest


ROOT = Path(__file__).resolve().parents[1]
SOURCE = (ROOT / "scripts/tt_train.sh").read_text()


def _shell(code, **settings):
    env = {"PATH": os.environ["PATH"], "MODEL_ID": "qwen38_27b", "SLIME_SCRIPT_EXTERNAL_RAY": "0",
           "TT_LAUNCH_COMPILE_ONLY": "0", "GPU_PHASED_JOB_SCOPED_RAY": "0", **settings}
    result = subprocess.run(["bash", "-ec", code], env=env, capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
    return result.stdout


def _cleanup_section():
    start = SOURCE.index('if [ "$TT_LAUNCH_COMPILE_ONLY" = "1" ]; then\n  :\n')
    end = SOURCE.index('\nif [ "$TT_LAUNCH_COMPILE_ONLY" = "1" ]; then\n  set -eux', start)
    return SOURCE[start:end]


@pytest.mark.parametrize("settings,global_cleanup", [
    ({}, False),
    ({"SLIME_SCRIPT_EXTERNAL_RAY": "1"}, False),
    ({"TT_LAUNCH_COMPILE_ONLY": "1"}, False),
    ({"MODEL_ID": "qwen3_8b", "TT_BRIDGE060_RUNTIME": "1"}, False),
    ({"MODEL_ID": "qwen3_8b", "GPU_PHASED_JOB_SCOPED_RAY": "1"}, False),

])
def test_qwen38_skips_global_cleanup_without_changing_other_paths(settings, global_cleanup):
    stubs = "\n".join(f'{name}() {{ echo GLOBAL_{name}; }}' for name in ("rm", "pkill", "ray", "sleep"))
    output = _shell(stubs + "\n" + _cleanup_section(), **settings)
    assert ("GLOBAL_" in output) is global_cleanup


def test_retired_qwen3_runtime_fails_without_global_cleanup():
    result = subprocess.run(["bash", "-c", _cleanup_section()], env={
        "PATH": os.environ["PATH"], "MODEL_ID": "qwen3_8b", "TT_LAUNCH_COMPILE_ONLY": "0",
        "SLIME_SCRIPT_EXTERNAL_RAY": "0", "GPU_PHASED_JOB_SCOPED_RAY": "0",
    }, capture_output=True, text=True)
    assert result.returncode != 0
    assert "job-scoped Bridge Ray runtime" in result.stderr


def _ray_start_section():
    start = SOURCE.index('if [ "${SLIME_SCRIPT_EXTERNAL_RAY}" != "1" ]; then\n  if [ "$GPU_PHASED_JOB_SCOPED_RAY" = "1" ]; then')
    return SOURCE[start:SOURCE.index('\nexport TRITON_DISABLE=1', start)]


def test_qwen38_uses_leased_ports_job_tmp_and_no_phased_application_environment():
    stubs = r'''
MASTER_ADDR=127.0.0.1
SLURM_JOB_ID=123
SLURM_CPUS_PER_TASK=208
GPUS_PER_NODE=8
RAY_PORT_RANGE_LOCK_FD=""
mktemp() { printf '/tmp/r.123.fixture\n'; }
ray() { printf 'RAY_ARGV=%s\n' "$*"; }
acquire_gpu_phased_ray_port_lease() {
  exec {RAY_PORT_RANGE_LOCK_FD}</dev/null
  RAY_PORT_RANGE_SLOT=1
  RAY_HEAD_PORT=21000
  RAY_CLIENT_SERVER_PORT=21001
  RAY_DASHBOARD_AGENT_LISTEN_PORT=21002
  RAY_OBJECT_MANAGER_PORT=21003
  RAY_NODE_MANAGER_PORT=21004
  RAY_RUNTIME_ENV_AGENT_PORT=21005
  RAY_DASHBOARD_AGENT_GRPC_PORT=21006
  RAY_METRICS_EXPORT_PORT=21007
  RAY_DASHBOARD_PORT=21008
  RAY_REDIS_SHARD_PORT=21009
  RAY_WORKER_PORT_MIN=21277
  RAY_WORKER_PORT_MAX=21999
  export TT_GPU_PHASED_APP_PORT_MIN=21010 TT_GPU_PHASED_APP_PORT_MAX=21275 TT_GPU_PHASED_TRAIN_MASTER_PORT=21276
}
'''
    assertions = r'''
test "$RAY_ADDRESS" = 127.0.0.1:21000
test -z "${TT_GPU_PHASED_APP_PORT_MIN+x}"
test -z "${TT_GPU_PHASED_APP_PORT_MAX+x}"
test -z "${TT_GPU_PHASED_TRAIN_MASTER_PORT+x}"
test "$GPU_PHASED_JOB_SCOPED_RAY" = 0
'''
    output = _shell(stubs + _ray_start_section() + assertions)
    argv = next(line for line in output.splitlines() if line.startswith("RAY_ARGV="))
    for value in ("--port 21000", "--dashboard-port 21008", "--ray-client-server-port 21001",
                  "--dashboard-agent-listen-port 21002", "--runtime-env-agent-port 21005",
                  "--object-manager-port 21003", "--node-manager-port 21004",
                  "--dashboard-agent-grpc-port 21006", "--metrics-export-port 21007",
                  "--redis-shard-ports 21009", "--min-worker-port 21277", "--max-worker-port 21999",
                  "--num-gpus 8", "--num-cpus 208", "--temp-dir /tmp/r.123.fixture"):
        assert value in argv
    assert "8265" not in argv


def test_isolation_is_runtime_only_and_driver_does_not_inherit_lease():
    compile_exit = SOURCE.index('  exit 0\nfi', SOURCE.index("TT_LAUNCH_ARGV_V1", 1000))
    runtime_setup = SOURCE.index('source "$REPO_ROOT/scripts/ray_runtime.sh"')
    new_branch = SOURCE.index('    # Reuse the host-wide Ray lease')
    assert compile_exit < runtime_setup < new_branch
    assert 'trap finish_tt_ray_runtime EXIT' in SOURCE
    assert 'if [ -n "${RAY_PORT_RANGE_LOCK_FD:-}" ]; then\n  # Only this shell' in SOURCE
    assert 'run_tt_train_driver {RAY_PORT_RANGE_LOCK_FD}>&-' in SOURCE
    subprocess.run(["bash", "-n", str(ROOT / "scripts/tt_train.sh")], check=True)
