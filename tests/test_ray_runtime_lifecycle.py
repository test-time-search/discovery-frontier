import os
from pathlib import Path
import subprocess

import pytest


ROOT = Path(__file__).resolve().parents[1]
HELPER = ROOT / "scripts/ray_runtime.sh"
LIMITS = {
    "RAY_num_server_call_thread": "2",
    "RAY_gcs_server_rpc_server_thread_num": "4",
    "RAY_gcs_server_rpc_client_thread_num": "4",
    "RAY_object_manager_rpc_threads_num": "2",
    "RAY_num_grpc_internal_threads": "2",
    "RAY_worker_num_grpc_internal_threads": "2",
}


def _run(tmp_path, code, **overrides):
    env = {key: value for key, value in os.environ.items() if key not in LIMITS}
    env.pop("TT_RAY_DIAGNOSTICS_DIR", None)
    env.update(REPO_ROOT=str(ROOT), CKPT_DIR=str(tmp_path / "run"), SLURM_JOB_ID="515401")
    env.update(overrides)
    stubs = r'''
timeout() { shift; "$@"; }
python3() { :; }
release_gpu_phased_ray_port_lease() { printf 'LEASE_RELEASED\n'; }
'''
    return subprocess.run(
        ["bash", "-c", f'set -e\nsource "{HELPER}"\n' + stubs + code],
        env=env, text=True, capture_output=True, cwd=ROOT,
    )


def test_thread_limits_are_exported_and_overrides_preserved(tmp_path):
    outputs = "\n".join(f'bash -c \'printf "{key}=%s\\n" "${key}"\'' for key in LIMITS)
    result = _run(tmp_path, 'configure_tt_ray_runtime\ntest -z "$RAY_TMP_DIR"\n' + outputs,
                  RAY_num_server_call_thread="3", RAY_TMP_DIR="/other-job")
    assert result.returncode == 0, result.stderr
    for key, value in {**LIMITS, "RAY_num_server_call_thread": "3"}.items():
        assert f"{key}={value}" in result.stdout.splitlines()
    paths = list((tmp_path / "run/diagnostics").glob("ray.515401.*"))
    assert len(paths) == 1
    assert paths[0].stat().st_mode & 0o777 == 0o700


@pytest.mark.parametrize("exit_code", [0, 7])
@pytest.mark.parametrize("copy_fails", [False, True])
def test_exit_archives_real_logs_preserves_original_status_and_lease(tmp_path, exit_code, copy_fails):
    ray_tmp = tmp_path / "ray"
    logs = ray_tmp / "session_1/logs"
    logs.mkdir(parents=True)
    (logs / "raylet.err").write_text("worker startup EAGAIN\n")
    (ray_tmp / "session_latest").symlink_to(logs.parent, target_is_directory=True)
    diagnostics = tmp_path / "diagnostics"
    failure = 'cp() { return 124; }\n' if copy_fails else ""
    result = _run(tmp_path, failure + f"trap finish_tt_ray_runtime EXIT\nexit {exit_code}",
                  RAY_TMP_DIR=str(ray_tmp), TT_RAY_DIAGNOSTICS_DIR=str(diagnostics))
    assert result.returncode == exit_code, result.stderr
    assert "LEASE_RELEASED" in result.stdout
    assert (logs / "raylet.err").read_text() == "worker startup EAGAIN\n"
    if copy_fails:
        assert "archive incomplete" in result.stderr
    else:
        assert (diagnostics / "ray-logs/raylet.err").read_text() == "worker startup EAGAIN\n"


def test_archive_does_not_follow_another_ray_root(tmp_path):
    ray_tmp = tmp_path / "ray"
    ray_tmp.mkdir()
    other = tmp_path / "other/session/logs"
    other.mkdir(parents=True)
    (other / "raylet.err").write_text("other job\n")
    (ray_tmp / "session_latest").symlink_to(other.parent, target_is_directory=True)
    diagnostics = tmp_path / "diagnostics"
    result = _run(tmp_path, "archive_tt_ray_logs", RAY_TMP_DIR=str(ray_tmp),
                  TT_RAY_DIAGNOSTICS_DIR=str(diagnostics))
    assert result.returncode == 0
    assert not diagnostics.exists()


def test_snapshot_failure_does_not_mask_training_error(tmp_path):
    result = _run(tmp_path, 'python3() { return 1; }\ntrap finish_tt_ray_runtime EXIT\nexit 9',
                  TT_RAY_DIAGNOSTICS_DIR=str(tmp_path / "diagnostics"))
    assert result.returncode == 9
    assert "snapshot unavailable at exit_9" in result.stderr
    assert "LEASE_RELEASED" in result.stdout


def test_build_inspection_failure_is_nonfatal(tmp_path):
    result = _run(tmp_path, 'python3() { return 124; }\nconfigure_tt_ray_runtime\necho CONFIGURED')
    assert result.returncode == 0
    assert "installed-build check unavailable" in result.stderr
    assert "CONFIGURED" in result.stdout


def test_runtime_only_integration_keeps_compile_and_external_paths_isolated():
    source = (ROOT / "scripts/tt_train.sh").read_text()
    compile_end = source.index("  exit 0\nfi", source.index("TT_LAUNCH_ARGV_V1", 1000))
    setup = source.index('source "$REPO_ROOT/scripts/ray_runtime.sh"')
    assert compile_end < setup < source.index("ray start --head")
    assert 'if [ "${SLIME_SCRIPT_EXTERNAL_RAY}" != "1" ]; then' in source[setup - 80:setup]
    assert 'trap finish_tt_ray_runtime EXIT' in source
    tail = source[source.index("TRAIN_EXIT_CODE=$?"):]
    assert tail.index('exit "$TRAIN_EXIT_CODE"') < tail.index("trap - EXIT")
    driver = (ROOT / "train.py").read_text()
    snapshot = driver.index('record_host_resources("before_training_actors")')
    assert driver.rfind('if os.environ.get("TT_RAY_DIAGNOSTICS_DIR"):', 0, snapshot) > 0
    assert snapshot < driver.index("actor_model, critic_model = create_training_models(")
