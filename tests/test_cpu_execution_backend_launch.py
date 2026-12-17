"""CPU execution policy comes from the task YAML."""
from __future__ import annotations

import hashlib
import os
from pathlib import Path

import pytest
import yaml

from scripts.config.yaml_to_shell_exports import load_config_mapping
from tools.tt_launch import core
from tools.tt_launch.execution_backends import BACKEND_PROFILE_KEY, validate_task_backend


ROOT = Path(__file__).resolve().parents[1]
TASKS = [("ac_inequalities", "ac1"), ("ac_inequalities", "ac2"),
         ("erdos_min_overlap", "erdos"), ("circle_packing", "n26"),
         ("circle_packing", "n32"), ("denoising", "pancreas")]
CPU_POOL_CONCURRENCY_8B = {"erdos": 352, "ac1": 480, "ac2": 480}
CPU_POOL_CONCURRENCY_27B = {"ac1": 224, "ac2": 224, "erdos": 160, "n26": 160, "n32": 160}


def backend_data():
    return {"type": "slurm_bwrap", "slurm_bwrap": {
        "python_executable": "$TEST_PYTHON", "runtime_roots": ["$TEST_RUNTIME"],
        "step_cpus": 1, "logical_cpus": 2, "memory_mb": 512, "max_tasks": 64,
    }}


@pytest.mark.parametrize("family,name", TASKS)
def test_all_models_select_the_same_task_backend(family, name):
    configs = [load_config_mapping(ROOT / f"configs/{family}/{model}/{name}.yaml")
               for model in ("qwen3_8b", "qwen38_27b")]
    assert all(BACKEND_PROFILE_KEY not in config for config in configs)
    assert configs[0]["TASK_CONFIG_PATH"] == configs[1]["TASK_CONFIG_PATH"]
    assert configs[0]["TT_MAX_CONCURRENT_EVALS"] == CPU_POOL_CONCURRENCY_8B.get(name, 100)
    assert configs[1]["TT_MAX_CONCURRENT_EVALS"] == CPU_POOL_CONCURRENCY_27B.get(name, 100)
    path = ROOT / configs[0]["TASK_CONFIG_PATH"]
    before = path.read_bytes()
    assert validate_task_backend(path, require_cpu=True) == "slurm_bwrap"
    assert path.read_bytes() == before
    resources = yaml.safe_load(before)["execution_backend"]["slurm_bwrap"]
    assert resources["memory_mb"] == 0
    assert resources["step_cpus"] == 1 and resources["logical_cpus"] == 2
    assert resources["max_tree_rss_mb"] == (16384 if name == "pancreas" else 8192)


def test_no_cpu_backend_activation_for_ahc_or_gpu():
    for family, name in [("ahc", "ahc039"), ("ahc", "ahc058"),
                         ("gpu_mode", "trimul"), ("gpu_mode", "mla_decode_nvidia")]:
        for model in ("qwen3_8b", "qwen38_27b"):
            config = load_config_mapping(ROOT / f"configs/{family}/{model}/{name}.yaml")
            assert BACKEND_PROFILE_KEY not in config
            assert validate_task_backend(ROOT / config["TASK_CONFIG_PATH"]) != "slurm_bwrap"


@pytest.mark.parametrize("model", ["qwen3_8b", "qwen38_27b"])
@pytest.mark.parametrize("family,name", TASKS)
@pytest.mark.parametrize("purpose", ["full", "smoke"])
def test_resolved_launch_uses_task_yaml_without_rewriting(monkeypatch, model, family, name, purpose):
    monkeypatch.setattr(core, "repository_revision", lambda _root: "a" * 40)
    path = ROOT / f"openevolve_adapted/examples/{family}/configs/{name}.yaml"
    before = path.read_bytes()
    spec, payload = core.build_launch_artifacts(
        config=ROOT / f"configs/{family}/{model}/{name}.yaml",
        method=ROOT / "configs/methods/dft.yaml", purpose=purpose, run_label="repCPU",
        launch_run_id="00000000-0000-4000-8000-000000000001",
        run_timestamp_utc="20260914T0700Z",
        source_env={"USER": "tester", "PATH": os.environ["PATH"]},
    )
    assert path.read_bytes() == before
    assert "execution_backend_overlay" not in payload["task"]
    assert payload["base_job_env"]["CONFIG_YAML"] == str(path)
    assert payload["task"]["config_sha256"] == hashlib.sha256(before).hexdigest()
    concurrency = CPU_POOL_CONCURRENCY_8B if model == "qwen3_8b" else CPU_POOL_CONCURRENCY_27B
    assert payload["base_job_env"]["TT_MAX_CONCURRENT_EVALS"] == str(concurrency.get(name, 100))
    assert core._arg_values(payload["train_argv"], "--evolving-gym-config-path") == [str(path)]
    assert spec["task"] == payload["task"]
    core._validate_task_binding(payload, verify_files=True)


@pytest.fixture(params=[("circle_packing", "n26"), ("ahc", "ahc039"), ("gpu_mode", "trimul")])
def direct_task_payload(request, monkeypatch):
    family, name = request.param
    monkeypatch.setattr(core, "repository_revision", lambda _: "a" * 40)
    _, payload = core.build_launch_artifacts(
        config=ROOT / f"configs/{family}/qwen3_8b/{name}.yaml",
        method=ROOT / "configs/methods/dft.yaml", purpose="full", run_label="repHash",
        source_env={"USER": "tester", "PATH": os.environ["PATH"]},
    )
    return payload


def test_direct_task_binding_allows_source_edits_but_checks_yaml(tmp_path, monkeypatch, direct_task_payload):
    payload = direct_task_payload
    source = Path(payload["task"]["config_path"])
    temporary = tmp_path / "task.yaml"
    temporary.write_bytes(source.read_bytes())
    read_bytes = Path.read_bytes
    reads = []

    def read_temporary_contents(path):
        if path == source:
            reads.append(path)
            return read_bytes(temporary)
        return read_bytes(path)

    # Keep the real payload and repository untouched; simulate later file edits
    # by reading this temporary copy at its bound task path.
    monkeypatch.setattr(Path, "read_bytes", read_temporary_contents)
    core._validate_task_binding(payload, verify_files=True)
    assert reads == [source]

    frozen_hash = payload["task"]["config_sha256"]
    temporary.write_bytes(read_bytes(temporary) + b"\n# Deployment-only maintenance edit.\n")
    reads.clear()
    core._validate_task_binding(payload, verify_files=True)
    assert payload["task"]["config_sha256"] == frozen_hash
    assert reads == [source]

    temporary.write_text("[]\n")
    reads.clear()
    with pytest.raises(core.LaunchError, match="task config must be a mapping"):
        core._validate_task_binding(payload, verify_files=True)
    assert reads == [source]


def test_direct_task_binding_without_file_verification_does_no_io(monkeypatch, direct_task_payload):
    monkeypatch.setattr(Path, "read_bytes", lambda _path: pytest.fail("verify_files=False read a file"))
    assert core._validate_task_binding(direct_task_payload, verify_files=False) == direct_task_payload["task"]


def test_new_launch_rejects_retired_overlay_selector(monkeypatch):
    render = core.render_config_values
    monkeypatch.setattr(core, "render_config_values", lambda *a, **kw: {
        **render(*a, **kw), BACKEND_PROFILE_KEY: "retired-backend.yaml"})
    with pytest.raises(core.LaunchError, match="retired|TT_EXECUTION_BACKEND_CONFIG_PATH"):
        core.build_launch_artifacts(
            config=ROOT / "configs/ac_inequalities/qwen3_8b/ac1.yaml",
            method=ROOT / "configs/methods/dft.yaml", purpose="full", run_label="repCPU",
            source_env={"USER": "tester", "PATH": os.environ["PATH"]},
        )


def test_static_smoke_snapshot_is_not_a_resolved_launch_entry():
    with pytest.raises(core.LaunchError, match="not registered"):
        core.build_launch_artifacts(
            config=ROOT / "configs/ac_inequalities/qwen3_8b/ac1_smoke.yaml",
            method=ROOT / "configs/methods/dft.yaml", purpose="smoke", run_label="repCPU",
            source_env={"USER": "tester", "PATH": os.environ["PATH"]},
        )


def test_missing_resource_choice_still_fails_closed(tmp_path):
    backend = backend_data()
    backend["slurm_bwrap"]["step_cpus"] = None
    path = tmp_path / "task.yaml"
    path.write_text(yaml.safe_dump({"execution_backend": backend}))
    with pytest.raises(ValueError, match="must be explicitly configured"):
        validate_task_backend(path, require_cpu=True)
