import json
import subprocess
from types import SimpleNamespace

import pytest

from slime.utils import ray_thread_limits as limits


def configured_env():
    return {
        **{f"RAY_{key}": "2" for key in limits.CONFIG_KEYS},
        limits.GRPC_ENV_KEY: "2",
        "UNRELATED_SECRET": "never-print-this-value",
    }


def test_check_uses_installed_parser_without_ray_start(monkeypatch):
    env = configured_env()

    def run(argv, **kwargs):
        assert "ray.init(" not in argv[2]
        assert "resource.RLIMIT_CORE, (0, 0)" in argv[2]
        assert json.loads(argv[3]) == {key: 2 for key in limits.CONFIG_KEYS}
        assert kwargs["env"] == env
        assert kwargs["timeout"] == 20
        return SimpleNamespace(returncode=0, stdout=json.dumps({
            "ray_version": "2.49.0", "ray_initialized": False,
            "config_keys_accepted": True,
            "grpc_env_binary_markers": {"core_worker": True, "raylet": True, "gcs_server": True},
        }))

    monkeypatch.setattr(limits.subprocess, "run", run)
    result = limits.check_thread_controls(env)
    assert result["status"] == "checked"
    assert "never-print" not in json.dumps(result)


@pytest.mark.parametrize("value", ["", "0", "-1", "two", "2.0", "2; secret", "２"])
def test_invalid_setting_does_not_import_ray(monkeypatch, value):
    env = configured_env()
    env[limits.GRPC_ENV_KEY] = value
    monkeypatch.setattr(limits.subprocess, "run", lambda *a, **k: pytest.fail("unexpected subprocess"))
    result = limits.check_thread_controls(env)
    assert result["status"] == "warning"
    assert result["invalid_or_missing"] == [limits.GRPC_ENV_KEY]
    assert "secret" not in json.dumps(result)


def test_unknown_config_abort_is_reported_without_raw_output(monkeypatch):
    monkeypatch.setattr(limits.subprocess, "run", lambda *a, **k: SimpleNamespace(
        returncode=-6, stdout="secret", stderr="another secret",
    ))
    result = limits.check_thread_controls(configured_env())
    assert result["check_exit_code"] == -6
    assert result["status"] == "warning"
    assert "secret" not in json.dumps(result)


def test_check_timeout_is_nonfatal(monkeypatch):
    def timeout(*args, **kwargs):
        raise subprocess.TimeoutExpired("python", 20, output="secret")

    monkeypatch.setattr(limits.subprocess, "run", timeout)
    result = limits.check_thread_controls(configured_env())
    assert result["check_error"] == "TimeoutExpired"
    assert "secret" not in json.dumps(result)


def test_missing_native_marker_does_not_claim_support(monkeypatch):
    monkeypatch.setattr(limits.subprocess, "run", lambda *a, **k: SimpleNamespace(
        returncode=0, stdout=json.dumps({
            "ray_version": "custom", "ray_initialized": False, "config_keys_accepted": True,
            "grpc_env_binary_markers": {"core_worker": True, "raylet": False, "gcs_server": None},
        }),
    ))
    assert limits.check_thread_controls(configured_env())["status"] == "warning"
