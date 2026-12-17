"""AC1/AC2 defaults preserve the original 430-slot launch contracts."""
from __future__ import annotations

import copy
import hashlib
import os
from pathlib import Path

import pytest
import yaml

from tools.tt_launch import core, cpu_pool


ROOT = Path(__file__).resolve().parents[1]
LEGACY_PROFILE_SHA256 = "680360b9776a4a5009ced2264c99bb282673b064c3fb905eb4be4605d849f5c4"


@pytest.fixture(params=["ac1", "ac2"])
def ac_task(request):
    return request.param


@pytest.fixture
def expanded_pool(tmp_path, ac_task):
    profile = f"configs/execution_backends/cpu_pools/{ac_task}_480.yaml"
    destination = tmp_path / profile
    destination.parent.mkdir(parents=True)
    destination.write_bytes((ROOT / profile).read_bytes())
    values = {
        "MODEL_ID": "qwen3_8b", "TT_BRIDGE060_RUNTIME": "1",
        "ACTOR_NUM_NODES": "1", "ACTOR_NUM_GPUS_PER_NODE": "8",
        "TT_MAX_CONCURRENT_EVALS": "480", "EXPERIMENT_SHORT_NAME": ac_task,
        "TASK_CONFIG_PATH": f"openevolve_adapted/examples/ac_inequalities/configs/{ac_task}.yaml",
        "CONFIG_YAML": str(ROOT / f"openevolve_adapted/examples/ac_inequalities/configs/{ac_task}.yaml"),
        cpu_pool.PROFILE_KEY: profile,
    }
    return tmp_path, values


def test_default_480_compile_preserves_explicit_430_binding_and_science(monkeypatch, ac_task):
    monkeypatch.setattr(core, "repository_revision", lambda _: "a" * 40)
    kwargs = {
        "config": ROOT / f"configs/ac_inequalities/qwen3_8b/{ac_task}.yaml",
        "method": ROOT / "configs/methods/dft.yaml", "purpose": "full",
        "run_label": "repCPU", "launch_run_id": "00000000-0000-4000-8000-000000000001",
        "source_env": {"USER": "tester", "PATH": os.environ["PATH"]},
    }
    render = core.render_config_values

    def render_legacy_430(*args, **kwargs):
        return {**render(*args, **kwargs),
                cpu_pool.PROFILE_KEY: f"configs/execution_backends/cpu_pools/{ac_task}.yaml",
                "TT_MAX_CONCURRENT_EVALS": "430"}

    with monkeypatch.context() as legacy:
        legacy.setattr(core, "render_config_values", render_legacy_430)
        _, original = core.build_launch_artifacts(**kwargs)
    old_contract = copy.deepcopy(original["cpu_pool"])
    assert original["base_job_env"]["TT_MAX_CONCURRENT_EVALS"] == "430"
    assert (old_contract["extra_nodes"], old_contract["extra_cpus"], old_contract["extra_slots"]) == (6, 112, 55)
    assert old_contract["profile_relative_path"] == f"configs/execution_backends/cpu_pools/{ac_task}.yaml"

    spec, expanded = core.build_launch_artifacts(**kwargs)
    contract = expanded["cpu_pool"]
    assert spec["cpu_pool"] == contract
    assert contract["profile_relative_path"] == f"configs/execution_backends/cpu_pools/{ac_task}_480.yaml"
    assert (contract["main_slots"], contract["extra_nodes"], contract["extra_slots"],
            contract["extra_cpus"]) == (100, 4, 95, 192)
    assert contract["main_slots"] + contract["extra_nodes"] * contract["extra_slots"] == 480
    expected_argv = list(original["train_argv"])
    expected_argv[expected_argv.index("--evolving-gym-max-concurrent-evals") + 1] = "480"
    assert expanded["train_argv"] == expected_argv
    original_env, expanded_env = original["base_job_env"], expanded["base_job_env"]
    assert original_env.keys() == expanded_env.keys()
    assert {key for key in original_env if original_env[key] != expanded_env[key]} == {
        cpu_pool.PROFILE_KEY, cpu_pool.CONFIG_ENV, "TT_MAX_CONCURRENT_EVALS",
    }
    for key in ("launch_run_id", "model", "method", "task", "sampling", "invariants",
                "run_identity", "paths"):
        assert expanded[key] == original[key]
    core._validate_cpu_pool_binding(expanded, verify_files=True)
    core._validate_cpu_pool_binding(original, verify_files=True)
    assert original["cpu_pool"] == old_contract
    assert old_contract["profile_sha256"] == LEGACY_PROFILE_SHA256
    assert hashlib.sha256(Path(old_contract["profile_path"]).read_bytes()).hexdigest() == old_contract["profile_sha256"]

    argv = cpu_pool.submission_argv(expanded, qos="scavenger")
    split = argv.index(":")
    main, extra = argv[:split], argv[split + 1:]
    assert {"--nodes=1-1", "--cpus-per-task=224", "--gpus-per-node=8"} <= set(main)
    assert {"--nodes=4-4", "--ntasks=4", "--ntasks-per-node=1", "--cpus-per-task=192",
            "--gres=none", "--mem=262144M"} <= set(extra)
    assert not any(argument.startswith("--gpus") for argument in extra)
    assert "--exclusive" not in extra


@pytest.mark.parametrize("concurrency", ["430", "479", "481", "512"])
def test_480_profile_rejects_mismatched_capacity(expanded_pool, concurrency):
    root, values = expanded_pool
    with pytest.raises(ValueError, match="slots disagree"):
        cpu_pool.bind_cpu_pool(root, {**values, "TT_MAX_CONCURRENT_EVALS": concurrency})


@pytest.mark.parametrize("model,task", [
    ("qwen3_8b", "erdos"), ("qwen38_27b", "ac1"), ("qwen38_27b", "ac2"),
])
def test_480_shape_is_limited_to_8b_ac1_ac2(expanded_pool, model, task):
    root, values = expanded_pool
    values.update(MODEL_ID=model, EXPERIMENT_SHORT_NAME=task,
                  TASK_CONFIG_PATH=f"openevolve_adapted/examples/ac_inequalities/configs/{task}.yaml")
    with pytest.raises(ValueError, match="approved"):
        cpu_pool.bind_cpu_pool(root, values)


@pytest.mark.parametrize("key,value", [
    ("extra_cpus", 190), ("extra_slots", 96), ("extra_nodes", 5),
])
def test_480_profile_rejects_resource_drift(expanded_pool, key, value):
    root, values = expanded_pool
    path = root / values[cpu_pool.PROFILE_KEY]
    resources = yaml.safe_load(path.read_text())
    path.write_text(yaml.safe_dump({**resources, key: value}))
    with pytest.raises(ValueError, match="approved"):
        cpu_pool.bind_cpu_pool(root, values)
