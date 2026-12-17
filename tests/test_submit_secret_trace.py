"""Exercise submit authentication with fake credentials, never live logins."""

from __future__ import annotations

import os
from pathlib import Path
import shlex
import subprocess

import pytest


ROOT = Path(__file__).resolve().parents[1]
WRAPPER = ROOT / "hpc_bash/submit_tt.slurm"
TOKEN_HELPER = ROOT / "scripts/config/load_token_env.sh"
FAKE_HF = "test-only-hf-credential-with spaces"
FAKE_WANDB = "test-only-wandb-credential-with spaces"


def _environment(tmp_path, *, hf=True, wandb=True):
    env = dict(os.environ)
    for key in ("BASH_ENV", "ENV", "BASH_XTRACEFD", "HUGGINGFACE_HUB_TOKEN", "WANDB_API_KEY"):
        env.pop(key, None)
    env["TEST_AUTH_CALLS"] = str(tmp_path / "auth_calls")
    if hf:
        env["HUGGINGFACE_HUB_TOKEN"] = FAKE_HF
    if wandb:
        env["WANDB_API_KEY"] = FAKE_WANDB
    return env


def _auth_block():
    text = WRAPPER.read_text()
    return text.split("# Optional non-interactive logins", 1)[1].split(
        "# =========================\n# Runtime settings", 1
    )[0].split("\n", 1)[1]


@pytest.mark.parametrize("tracing", [False, True])
@pytest.mark.parametrize(
    "hf,wandb,hf_status,wandb_status,expected_status",
    [
        (True, True, 0, 0, 0),
        (False, False, 0, 0, 0),
        (True, False, 0, 0, 0),
        (False, True, 0, 0, 0),
        (True, True, 7, 0, 7),
        (True, True, 0, 9, 9),
    ],
)
def test_auth_never_traces_credentials_and_preserves_status(
    tmp_path, tracing, hf, wandb, hf_status, wandb_status, expected_status
):
    env = _environment(tmp_path, hf=hf, wandb=wandb)
    env.update(TEST_HF_STATUS=str(hf_status), TEST_WANDB_STATUS=str(wandb_status))
    # Deliberately noisy fake clients prove that even failure output is hidden.
    script = (
        "set -Eeuo pipefail\n"
        + f"source {shlex.quote(str(TOKEN_HELPER))}\n"
        + "hf() { printf 'hf:%s\\n' \"$*\" >> \"$TEST_AUTH_CALLS\"; "
        "printf '%s\\n' \"$*\"; printf '%s\\n' \"$*\" >&2; return \"$TEST_HF_STATUS\"; }\n"
        "wandb() { printf 'wandb:%s\\n' \"$*\" >> \"$TEST_AUTH_CALLS\"; "
        "printf '%s\\n' \"$*\"; printf '%s\\n' \"$*\" >&2; return \"$TEST_WANDB_STATUS\"; }\n"
        + ("set -x\n" if tracing else "set +x\n")
        # Exercise the wrapper's real ERR trap, including command rendering.
        + next(line for line in WRAPPER.read_text().splitlines() if line.startswith("trap "))
        + "\n"
        + _auth_block()
        + "\necho TRACE_AFTER\n"
    )
    result = subprocess.run(
        ["bash", "-c", script], env=env, text=True, capture_output=True, timeout=10
    )
    assert result.returncode == expected_status, result.stderr
    output = result.stdout + result.stderr
    assert FAKE_HF not in output
    assert FAKE_WANDB not in output
    if expected_status:
        assert "TRACE_AFTER" not in output
        assert f"login failed exit={expected_status}" in result.stderr
        assert "[ERROR] line=" in result.stderr
    else:
        assert "TRACE_AFTER" in result.stdout
        assert ("+ echo TRACE_AFTER" in result.stderr) is tracing

    calls_file = Path(env["TEST_AUTH_CALLS"])
    calls = calls_file.read_text().splitlines() if calls_file.exists() else []
    expected_calls = []
    if hf:
        expected_calls.append(f"hf:auth login --token {FAKE_HF}")
    if wandb and not hf_status:
        expected_calls.append(f"wandb:login --relogin {FAKE_WANDB}")
    assert calls == expected_calls


def test_batch_shell_does_not_source_user_login_scripts():
    assert ".bashrc" not in WRAPPER.read_text()
