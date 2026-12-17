"""CPU-only shell-boundary tests; checkpoint semantics are tested by the core."""

from dataclasses import dataclass
import fcntl
import json
import os
from pathlib import Path
import shlex
import subprocess
import sys

import pytest


ROOT = Path(__file__).resolve().parents[1]
WRAPPER = ROOT / "hpc_bash/submit_tt_qwen38.slurm"


@dataclass
class ShellHarness:
    project: Path
    run_dir: Path
    payload: Path
    deps: Path
    python: Path
    log: Path
    env: dict[str, str]

    def run(self, *args, **overrides):
        return subprocess.run(
            ["bash", str(WRAPPER), *map(str, args)],
            cwd=self.project,
            env={**self.env, **overrides},
            text=True,
            capture_output=True,
            timeout=10,
        )

    def calls(self, kind):
        records = self.log.read_text().splitlines() if self.log.exists() else []
        return [row for line in records if (row := json.loads(line))["kind"] == kind]


@pytest.fixture
def harness(tmp_path):
    scratch = tmp_path / "fake scratch"
    project = scratch / "discovery-frontier"
    run_dir = project / "runs" / "run with spaces"
    run_dir.mkdir(parents=True)
    for relative in ("scripts/config/site_env.sh", "slime/utils/discovery_site.py"):
        target = project / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes((ROOT / relative).read_bytes())
    cli = project / "tools/tt_launch/__main__.py"
    cli.parent.mkdir(parents=True)
    cli.write_text("")
    payload = run_dir / "resolved payload.json"
    deps = scratch / "deps/research-env"
    (deps / "Megatron-Bridge/3rdparty/Megatron-LM").mkdir(parents=True)
    (deps / "preflight-environment-ready.json").write_text("{}")
    (deps / "environment.lock").write_text("existing lock must not be truncated\n")
    python = scratch / "micromamba/envs/research-env/bin/python"
    python.parent.mkdir(parents=True)
    python.write_text(f"#!{sys.executable}\n" + '''import json
import os
from pathlib import Path
import sys

if sys.argv[1:3] == ["-m", "tools.tt_launch"]:
    with open(os.environ["TEST_CALL_LOG"], "a") as log:
        log.write(json.dumps({"kind": "resume", "argv": sys.argv[1:],
                              "executable": sys.argv[0], "cwd": os.getcwd(),
                              "no_user_site": os.environ.get("PYTHONNOUSERSITE"),
                              "python_path": os.environ.get("PYTHONPATH")}) + "\\n")
    code = int(os.environ.get("TEST_CLI_EXIT", "0"))
    if code:
        print(os.environ["TEST_CLI_ERROR"], file=sys.stderr)
        raise SystemExit(code)
    payload = Path(os.environ["TEST_PAYLOAD"])
    payload.write_text(os.environ["TEST_PAYLOAD_CONTENT"])
    print(os.environ.get("TEST_CLI_STDOUT", str(payload)))
    raise SystemExit(0)
os.execv(sys.executable, [sys.executable, *sys.argv[1:]])
''')
    python.chmod(0o700)
    common = project / "hpc_bash/submit_tt.slurm"
    common.parent.mkdir()
    common.write_text("#!/bin/bash\nexec " + shlex.quote(sys.executable) + ''' - "$@" <<'PY'
import json
import os
import sys
with open(os.environ["TEST_CALL_LOG"], "a") as log:
    log.write(json.dumps({"kind": "common", "argv": sys.argv[1:],
                          "env_name": os.environ.get("SLIME_ENV_NAME"),
                          "shim": os.environ.get("TT_QWEN38_SUBMIT_SHIM"),
                          "payload": json.load(open(sys.argv[2]))}) + "\\n")
raise SystemExit(int(os.environ.get("TEST_COMMON_EXIT", "0")))
PY
''')
    log = tmp_path / "calls.jsonl"
    env = {key: value for key, value in os.environ.items()
           if not key.startswith(("SLURM_", "TT_", "TEST_", "PYTHON"))}
    env.update({
        "SLURM_JOB_ID": "12345",
        "SLURM_SUBMIT_DIR": str(project),
        "SCRATCH_BASE": str(scratch),
        "SLIME_ENV_NAME": "research-env",
        "TEST_CALL_LOG": str(log),
        "TEST_PAYLOAD": str(payload),
        "TEST_PAYLOAD_CONTENT": json.dumps({
            "model": {"model_id": "qwen38_27b"},
            "repo_root_realpath": str(project),
            "train_argv": ["--num-rollout", "50"],
        }),
    })
    return ShellHarness(project, run_dir, payload, deps, python, log, env)


def test_pinned_checkpoint_resolves_in_allocation_and_forwards_payload_unchanged(harness):
    assert not harness.payload.exists()
    lock = harness.deps / "environment.lock"
    lock_contents = lock.read_bytes()
    result = harness.run("--resume-run-dir", harness.run_dir, "--checkpoint", "24")
    assert result.returncode == 0, result.stderr
    assert harness.calls("resume") == [{
        "kind": "resume",
        "argv": ["-m", "tools.tt_launch", "resume", "--run-dir",
                 str(harness.run_dir), "--checkpoint", "24"],
        "executable": str(harness.python),
        "cwd": str(harness.project),
        "no_user_site": "1",
        "python_path": f"{harness.project}:{harness.project}/openevolve_adapted",
    }]
    assert harness.calls("common") == [{
        "kind": "common",
        "argv": ["--payload", str(harness.payload)],
        "env_name": "research-env",
        "shim": "1",
        "payload": json.loads(harness.env["TEST_PAYLOAD_CONTENT"]),
    }]
    assert result.stdout == f"TT_RESUME_PAYLOAD={harness.payload}\n"
    assert lock.read_bytes() == lock_contents


@pytest.mark.parametrize("options", [
    [],
    ["--checkpoint", "24", "--checkpoint-stop-after", "40"],
    ["--checkpoint-stop-after", "40", "--checkpoint", "24"],
])
def test_latest_default_and_explicit_stop_forward_only_requested_options(harness, options):
    result = harness.run("--resume-run-dir", harness.run_dir, *options)
    assert result.returncode == 0, result.stderr
    assert harness.calls("resume")[0]["argv"] == [
        "-m", "tools.tt_launch", "resume", "--run-dir", str(harness.run_dir), *options,
    ]
    assert len(harness.calls("common")) == 1


def test_deferred_resume_uses_working_checkout_not_submit_home(harness, tmp_path):
    result = harness.run("--resume-run-dir", harness.run_dir,
                         SLURM_SUBMIT_DIR=str(tmp_path / "home"))
    assert result.returncode == 0, result.stderr
    assert harness.calls("resume")[0]["cwd"] == str(harness.project)


def test_deferred_resume_from_home_accepts_explicit_project(harness, tmp_path):
    result = subprocess.run(
        ["bash", str(WRAPPER), "--resume-run-dir", str(harness.run_dir)],
        cwd=tmp_path,
        env={**harness.env, "SLURM_SUBMIT_DIR": str(tmp_path), "PROJECT_DIR": str(harness.project)},
        capture_output=True, text=True, timeout=10,
    )
    assert result.returncode == 0, result.stderr
    assert harness.calls("resume")[0]["cwd"] == str(harness.project)


@pytest.mark.parametrize("error", ["checkpoint 24 is missing", "checkpoint 24 is corrupt"])
def test_checkpoint_resolution_failure_never_enters_common_wrapper(harness, error):
    result = harness.run("--resume-run-dir", harness.run_dir, "--checkpoint", "24",
                         TEST_CLI_EXIT="1", TEST_CLI_ERROR=error)
    assert result.returncode == 2
    assert error in result.stderr
    assert "no training was started" in result.stderr
    assert len(harness.calls("resume")) == 1
    assert not harness.calls("common")
    assert not harness.payload.exists()


@pytest.mark.parametrize("content", [
    '{"model":{"model_id":"qwen3_8b"}}',
    '{"model":{}}',
    "not json",
])
def test_invalid_resolved_payload_fails_closed(harness, content):
    result = harness.run("--resume-run-dir", harness.run_dir, TEST_PAYLOAD_CONTENT=content)
    assert result.returncode != 0
    assert not harness.calls("common")


@pytest.mark.parametrize("output", ["", "relative/payload.json", "/missing/payload.json", "noisy"])
def test_invalid_cli_stdout_fails_closed(harness, output):
    if output == "noisy":
        output = f"unexpected log line\n{harness.payload}"
    result = harness.run("--resume-run-dir", harness.run_dir, TEST_CLI_STDOUT=output)
    assert result.returncode == 2
    assert "existing absolute path" in result.stderr
    assert not harness.calls("common")


@pytest.mark.parametrize("args", [
    [], ["--resume-run-dir"], ["--resume-run-dir", "relative/run"],
    ["--payload"], ["--payload", ""],
    ["--unknown", "24"],
    ["--resume-run-dir", "RUN", "--checkpoint"],
    ["--resume-run-dir", "RUN", "--checkpoint-stop-after"],
    ["--resume-run-dir", "RUN", "--checkpoint", "latest"],
    ["--resume-run-dir", "RUN", "--checkpoint", "-1"],
    ["--resume-run-dir", "RUN", "--checkpoint-stop-after", "bad"],
    ["--resume-run-dir", "RUN", "--unknown", "24"],
    ["--resume-run-dir", "RUN", "--checkpoint", "24", "--checkpoint", "25"],
    ["--resume-run-dir", "RUN", "--checkpoint-stop-after", "40", "--checkpoint-stop-after", "50"],
    ["--resume-run-dir", "RUN", "--payload", "24"],
    ["--payload", "RUN", "--checkpoint", "24"],
])
def test_invalid_arguments_fail_before_launch_or_resolution(harness, args):
    args = [str(harness.run_dir) if arg == "RUN" else arg for arg in args]
    result = harness.run(*args)
    assert result.returncode == 2
    assert "Usage:" in result.stderr
    assert not harness.calls("resume")
    assert not harness.calls("common")


def test_deferred_resume_requires_slurm_allocation(harness):
    harness.env.pop("SLURM_JOB_ID")
    result = harness.run("--resume-run-dir", harness.run_dir)
    assert result.returncode == 2
    assert "inside a Slurm allocation" in result.stderr
    assert not harness.calls("resume")
    assert not harness.calls("common")


@pytest.mark.parametrize("missing", ["python", "ready", "megatron"])
def test_missing_validated_runtime_fails_before_resolution(harness, missing):
    if missing == "python":
        harness.python.unlink()
    elif missing == "ready":
        (harness.deps / "preflight-environment-ready.json").unlink()
    else:
        (harness.deps / "Megatron-Bridge/3rdparty/Megatron-LM").rmdir()
    result = harness.run("--resume-run-dir", harness.run_dir)
    assert result.returncode == 2
    assert "unavailable" in result.stderr
    assert not harness.calls("resume")
    assert not harness.calls("common")


def test_active_environment_setup_prevents_resolution(harness):
    with (harness.deps / "environment.lock").open() as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        result = harness.run("--resume-run-dir", harness.run_dir)
    assert result.returncode == 2
    assert "setup is currently active" in result.stderr
    assert not harness.calls("resume")
    assert not harness.calls("common")


@pytest.mark.parametrize("mode", ["fresh", "resume"])
@pytest.mark.parametrize("exit_code", [0, 37])
def test_existing_payload_mode_and_common_exit_status_are_preserved(harness, mode, exit_code):
    if mode == "fresh":
        harness.payload.write_text(harness.env["TEST_PAYLOAD_CONTENT"])
        harness.env.pop("SLURM_JOB_ID")
        harness.python.unlink()  # Fresh mode retains its original Python admission path.
        args = ["--payload", harness.payload]
    else:
        args = ["--resume-run-dir", harness.run_dir]
    result = harness.run(*args, TEST_COMMON_EXIT=str(exit_code))
    assert result.returncode == exit_code, result.stderr
    assert harness.calls("common")[0]["argv"] == ["--payload", str(harness.payload)]
    assert len(harness.calls("resume")) == (mode == "resume")
