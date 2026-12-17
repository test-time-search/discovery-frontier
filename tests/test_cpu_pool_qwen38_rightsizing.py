"""27B CPU defaults preserve scientific and checkpoint launch contracts."""
from __future__ import annotations

import copy
import os
from pathlib import Path

import pytest
import yaml

from tools.tt_launch import core, cpu_pool


ROOT = Path(__file__).resolve().parents[1]
TEST_ACCOUNT = "test-project"
CASES = [
    ("ac1", 224, 126, 2), ("ac2", 224, 126, 2), ("erdos", 160, 122, 1),
    ("n26", 160, 122, 1), ("n32", 160, 122, 1),
]


def task_family(task):
    if task in {"n26", "n32"}:
        return "circle_packing"
    return "erdos_min_overlap" if task == "erdos" else "ac_inequalities"


def pool_profile(task):
    profile = "circle" if task in {"n26", "n32"} else task
    return f"configs/execution_backends/cpu_pools/qwen38_{profile}.yaml"


@pytest.fixture(params=CASES, ids=[f"{task}-{capacity}" for task, capacity, _, _ in CASES])
def sizing(request):
    return request.param


@pytest.fixture
def compiled(sizing, monkeypatch):
    task, capacity, _, _ = sizing
    family = task_family(task)
    render = core.render_config_values
    monkeypatch.setattr(core, "repository_revision", lambda _: "a" * 40)
    kwargs = {
        "config": ROOT / f"configs/{family}/qwen38_27b/{task}.yaml",
        "method": ROOT / "configs/methods/dft.yaml", "purpose": "full",
        "run_label": "repCPU", "launch_run_id": "00000000-0000-4000-8000-000000000001",
        "source_env": {"USER": "tester", "PATH": os.environ["PATH"]},
        "checkpoint_stop_after": 25,
    }
    spec, default = core.build_launch_artifacts(**kwargs)
    assert spec["cpu_pool"] == default["cpu_pool"]
    result = {capacity: default}

    def with_legacy_resources(*args, **render_kwargs):
        values = {**render(*args, **render_kwargs), "TT_MAX_CONCURRENT_EVALS": "100"}
        values.pop(cpu_pool.PROFILE_KEY, None)
        return values

    with monkeypatch.context() as legacy:
        legacy.setattr(core, "render_config_values", with_legacy_resources)
        _, payload = core.build_launch_artifacts(**kwargs)
    result[100] = payload
    return result, spec


def test_rightsizing_changes_only_evaluation_capacity_and_uses_canonical_profile(sizing, compiled):
    task, capacity, cpus, nodes = sizing
    payloads, _ = compiled
    baseline = payloads[100]
    assert baseline.get("cpu_pool") is None
    assert core._arg_values(baseline["train_argv"], "--evolving-gym-max-concurrent-evals") == ["100"]
    payload = payloads[capacity]
    assert payload["base_job_env"].get("TT_CPU_SCIENTIFIC_DEPS") == baseline["base_job_env"].get("TT_CPU_SCIENTIFIC_DEPS")
    expected = list(baseline["train_argv"])
    expected[expected.index("--evolving-gym-max-concurrent-evals") + 1] = str(capacity)
    assert payload["train_argv"] == expected
    for key in ("launch_run_id", "model", "method", "task", "sampling", "invariants",
                "run_identity", "paths"):
        assert payload[key] == baseline[key]
    core._validate_cpu_pool_binding(payload, verify_files=True)
    contract = payloads[capacity]["cpu_pool"]
    assert contract["profile_relative_path"] == pool_profile(task)
    assert (contract["main_slots"], contract["extra_nodes"], contract["extra_slots"],
            contract["extra_cpus"]) == (100, nodes, (capacity - 100) // nodes, cpus)
    assert contract["main_slots"] + contract["extra_nodes"] * contract["extra_slots"] == capacity


def test_resume_preserves_capacity_and_heterogeneous_submission(
    sizing, compiled, tmp_path, monkeypatch,
):
    _, capacity, _, nodes = sizing
    payloads, spec = compiled
    original = copy.deepcopy(payloads[capacity])
    original["repo_root_realpath"] = str(tmp_path)
    original["payload_hash"] = core.hash_object(original, "payload_hash")
    manifest = {
        "rollout_id": 24, "total_rollouts": 50, "origin_spec": spec, "origin_payload": original,
        "manifest_sha256": "b" * 64, "launch_run_id": original["launch_run_id"],
    }
    monkeypatch.setattr(core, "repository_root", lambda: tmp_path)
    monkeypatch.setattr(core, "select_checkpoint", lambda *_: tmp_path / "checkpoints/24/manifest.json")
    monkeypatch.setattr(core, "load_checkpoint_manifest", lambda *args, **kwargs: manifest)
    resumed = core.load_payload(core.resolve_resume_to_disk(run_dir=tmp_path / "run", checkpoint=24))
    assert resumed["cpu_pool"] == original["cpu_pool"]
    assert resumed["base_job_env"].get("TT_CPU_SCIENTIFIC_DEPS") == original["base_job_env"].get("TT_CPU_SCIENTIFIC_DEPS")
    assert resumed["resume"]["rollout_id"] == 24
    assert resumed["launch_run_id"] != original["launch_run_id"]
    assert core._training_argv_without_checkpoint_controls(resumed["train_argv"]) == core._training_argv_without_checkpoint_controls(original["train_argv"])
    assert resumed["base_job_env"]["TT_MAX_CONCURRENT_EVALS"] == str(capacity)
    for payload in (original, resumed):
        assert not any(key.startswith("SLURM_") for key in payload["base_job_env"])
        argv = cpu_pool.submission_argv(payload, qos="scavenger")
        assert argv.count(":") == 1
        gpu, cpu = argv[:argv.index(":")], argv[argv.index(":") + 1:]
        assert "--gpus-per-node=8" in gpu and "--cpus-per-task=224" in gpu
        assert "--exclusive" in gpu and "--gres=none" in cpu
        assert "--exclusive" not in cpu
        assert "--qos=scavenger" in gpu and "--qos=scavenger" in cpu
        assert f"--cpus-per-task={payload['cpu_pool']['extra_cpus']}" in cpu
        assert f"--nodes={nodes}-{nodes}" in cpu and "--mem=262144M" in cpu
        assert f"--ntasks={nodes}" in cpu and "--ntasks-per-node=1" in cpu
        assert argv[-3].endswith("/submit_tt_qwen38.slurm")
    assert core._arg_values(resumed["train_argv"], "--num-rollout") == ["50"]
    assert core._arg_values(resumed["train_argv"], "--save-interval") == ["5"]
    if sizing[0] == "ac1":
        assert core._arg_values(resumed["train_argv"], "--tt-phase1-max-tokens") == ["40000"]


@pytest.fixture
def pool(sizing, tmp_path):
    task, capacity, _, _ = sizing
    profile = pool_profile(task)
    destination = tmp_path / profile
    destination.parent.mkdir(parents=True)
    destination.write_bytes((ROOT / profile).read_bytes())
    values = {
        "MODEL_ID": "qwen38_27b", "MEGATRON_TO_HF_MODE": "bridge",
        "ACTOR_NUM_NODES": "1", "ACTOR_NUM_GPUS_PER_NODE": "8",
        "EXPERIMENT_SHORT_NAME": task, "TT_MAX_CONCURRENT_EVALS": str(capacity),
        "TASK_CONFIG_PATH": f"openevolve_adapted/examples/{task_family(task)}/configs/{task}.yaml",
        "CONFIG_YAML": str(ROOT / f"openevolve_adapted/examples/{task_family(task)}/configs/{task}.yaml"),
        cpu_pool.PROFILE_KEY: profile,
    }
    return tmp_path, values, cpu_pool.bind_cpu_pool(tmp_path, values)


@pytest.mark.parametrize("mismatch", ["unsupported-task", "8b", "100-slots", "256-slots", "off-by-one"])
def test_rightsized_profile_rejects_wrong_model_task_or_capacity(pool, mismatch):
    root, original, _ = pool
    values = dict(original)
    if mismatch == "unsupported-task":
        task = "trimul"
        values.update(EXPERIMENT_SHORT_NAME=task,
                      TASK_CONFIG_PATH=f"openevolve_adapted/examples/ac_inequalities/configs/{task}.yaml")
    elif mismatch == "8b":
        values.update(MODEL_ID="qwen3_8b", TT_BRIDGE060_RUNTIME="1")
    else:
        values["TT_MAX_CONCURRENT_EVALS"] = {
            "100-slots": "100", "256-slots": "256",
            "off-by-one": str(int(values["TT_MAX_CONCURRENT_EVALS"]) + 1),
        }[mismatch]
    with pytest.raises(ValueError, match="approved|slots disagree|not supported"):
        cpu_pool.bind_cpu_pool(root, values)


@pytest.mark.parametrize("key,value", [
    ("MEGATRON_TO_HF_MODE", "raw"),
    ("ACTOR_NUM_NODES", "2"), ("ACTOR_NUM_GPUS_PER_NODE", "4"),
    ("TASK_CONFIG_PATH", "openevolve_adapted/examples/gpu_mode/configs/trimul.yaml"),
])
def test_27b_profile_rejects_mixed_runtime(pool, key, value):
    root, values, _ = pool
    with pytest.raises(ValueError):
        cpu_pool.bind_cpu_pool(root, {**values, key: value})


@pytest.mark.parametrize("key,value", [("extra_slots", 79), ("extra_cpus", 160), ("extra_nodes", 3)])
def test_27b_profile_rejects_unapproved_resource_expansion(pool, key, value):
    root, values, contract = pool
    profile = root / values[cpu_pool.PROFILE_KEY]
    resources = {name: contract[name] for name in cpu_pool.RESOURCE_KEYS}
    profile.write_text(yaml.safe_dump({**resources, key: value}))
    with pytest.raises(ValueError, match="approved"):
        cpu_pool.bind_cpu_pool(root, values)


@pytest.mark.parametrize("task,capacity,nodes,cpus,slots", [
    ("ac1", 160, 1, 122, 60), ("ac1", 192, 1, 186, 92),
    ("ac2", 192, 1, 186, 92), ("ac1", 256, 2, 158, 78),
    ("ac2", 256, 2, 158, 78),
])
def test_legacy_frozen_profile_still_validates(tmp_path, task, capacity, nodes, cpus, slots):
    profile = f"configs/execution_backends/cpu_pools/qwen38_{task}.yaml"
    destination = tmp_path / profile
    destination.parent.mkdir(parents=True)
    resources = yaml.safe_load((ROOT / profile).read_text())
    resources.update(extra_nodes=nodes, extra_cpus=cpus, extra_slots=slots)
    destination.write_text(yaml.safe_dump(resources))
    values = {
        "MODEL_ID": "qwen38_27b", "MEGATRON_TO_HF_MODE": "bridge",
        "ACTOR_NUM_NODES": "1", "ACTOR_NUM_GPUS_PER_NODE": "8",
        "EXPERIMENT_SHORT_NAME": task, "TT_MAX_CONCURRENT_EVALS": str(capacity),
        "TASK_CONFIG_PATH": f"openevolve_adapted/examples/ac_inequalities/configs/{task}.yaml",
        "CONFIG_YAML": str(ROOT / f"openevolve_adapted/examples/ac_inequalities/configs/{task}.yaml"),
        cpu_pool.PROFILE_KEY: profile,
    }
    contract = cpu_pool.bind_cpu_pool(tmp_path, values)
    values[cpu_pool.CONFIG_ENV] = cpu_pool.config_json(contract)
    cpu_pool.validate_cpu_pool_binding(tmp_path, values, contract, verify_files=True)
    assert contract["main_slots"] + contract["extra_nodes"] * contract["extra_slots"] == capacity
    assert "TT_BRIDGE060_RUNTIME" not in values
    argv = cpu_pool.submission_argv({"cpu_pool": contract, "base_job_env": values,
        "repo_root_realpath": str(tmp_path), "paths": {"payload_path": str(tmp_path / "payload.json")}})
    assert argv.count(":") == 1
    assert argv[-3].endswith("/submit_tt_qwen38.slurm")


@pytest.mark.parametrize("resuming", [False, True])
@pytest.mark.parametrize("het_size", [None, "", "1", "3"])
def test_27b_rejects_missing_or_malformed_heterogeneous_allocation_before_claim(
    pool, monkeypatch, resuming, het_size,
):
    root, values, contract = pool
    payload = {"repo_root_realpath": str(root), "cpu_pool": contract, "base_job_env": values,
               "model": {"model_id": "qwen38_27b"}, "paths": {"run_dir": str(root / "run")}}
    if resuming:
        payload["resume"] = {"rollout_id": 24}
    path = root / "execution_payload.json"
    monkeypatch.setattr(core, "load_payload", lambda _: copy.deepcopy(payload))
    for name in ("_validate_payload_location", "_validate_spec", "_validate_payload_evidence",
                 "_validate_checkout_binding", "_validate_method_binding", "_validate_task_binding",
                 "_validate_model_binding", "_validate_cpu_pool_binding", "_validate_resume_contract",
                 "_fresh_only_preflight", "_validate_gpu_phased_runtime_allocation"):
        monkeypatch.setattr(core, name, lambda *args, **kwargs: None)
    env = {"SLURM_JOB_ID": "101"}
    if het_size is not None:
        env["SLURM_HET_SIZE"] = het_size
    with pytest.raises(core.LaunchError, match="exactly two heterogeneous Slurm components"):
        core._execute_payload_locked(path, source_env=env, lock_fd=-1)
    assert not (root / "submission.json").exists()
    assert not (root / "run").exists()


@pytest.fixture
def allocation(pool, monkeypatch):
    _, _, contract = pool
    cpus = contract["extra_cpus"]
    nodes = contract["extra_nodes"]
    hosts = [f"cpu{i + 1:03d}" for i in range(nodes)]
    owner = f"tester({os.getuid()})"
    jobs = {
        "101": f"JobId=101 HetJobId=101 HetJobOffset=0 UserId={owner} JobState=RUNNING Account={TEST_ACCOUNT} QOS=scavenger NumNodes=1 NumCPUs=224 NumTasks=1 CPUs/Task=224 NodeList=gpu001 MinMemoryNode=1024G AllocTRES=cpu=224,mem=1024G,node=1,gres/gpu=8,gres/gpu:h200=8",
        "102": f"JobId=102 HetJobId=101 HetJobOffset=1 UserId={owner} JobState=RUNNING Account={TEST_ACCOUNT} QOS=scavenger NumNodes={nodes} NumCPUs={cpus * nodes} NumTasks={nodes} CPUs/Task={cpus} NodeList={','.join(hosts)} MinMemoryNode=256G AllocTRES=cpu={cpus * nodes},mem={256 * nodes}G,node={nodes}",
    }

    def control(*args, **kwargs):
        if args[:2] == ("show", "job"):
            return jobs[args[-1]]
        if args[:2] == ("show", "node"):
            return "NodeName=gpu001 RealMemory=1048576 MemSpecLimit=0"
        assert args[:2] == ("show", "hostnames")
        return args[-1].replace(",", "\n")

    monkeypatch.setattr(cpu_pool, "_scontrol", control)
    monkeypatch.setattr(cpu_pool.socket, "gethostname", lambda: "gpu001.example")
    env = {"SLURM_JOB_ID": "101", "SLURM_JOB_CPUS_PER_NODE": "224", "SLURM_CPUS_PER_TASK": "224"}
    env.update(SLURM_HET_SIZE="2", SLURM_JOB_ID_HET_GROUP_0="101",
               SLURM_JOB_ID_HET_GROUP_1="102", SLURM_CPUS_PER_TASK_HET_GROUP_0="224",
               SLURM_JOB_CPUS_PER_NODE_HET_GROUP_0="224",
               SLURM_JOB_CPUS_PER_NODE_HET_GROUP_1=",".join([str(contract["extra_cpus"])] * contract["extra_nodes"]))
    return contract, env, jobs


def test_qwen38_coscheduled_gpu_cpu_allocation_uses_heterogeneous_routing(allocation):
    contract, env, _ = allocation
    observed = cpu_pool.validate_runtime_allocation(contract, env)
    assert observed["leader_job_id"] == "101"
    assert [c["het_group"] for c in observed["components"]] == [0, 1]
    assert observed["components"][1]["nodes"] == [f"cpu{i + 1:03d}" for i in range(contract["extra_nodes"])]
    runtime = cpu_pool.primary_runtime_env(contract, observed)
    assert runtime["SLURM_GPUS_PER_NODE"] == "8"
    assert runtime["SLURM_JOB_NUM_NODES"] == "1"


@pytest.mark.parametrize("mismatch", ["node-count", "total-cpus", "cpus-per-task", "cpus-per-node"])
def test_qwen38_rejects_wrong_allocation(allocation, mismatch):
    contract, env, jobs = allocation
    cpus = contract["extra_cpus"]
    nodes = contract["extra_nodes"]
    if mismatch == "node-count":
        jobs["102"] = jobs["102"].replace(f"NumNodes={nodes}", f"NumNodes={nodes + 1}")
    elif mismatch == "total-cpus":
        jobs["102"] = jobs["102"].replace(f"NumCPUs={cpus * nodes}", f"NumCPUs={cpus * nodes + 2}")
    elif mismatch == "cpus-per-task":
        jobs["102"] = jobs["102"].replace(f"CPUs/Task={cpus}", f"CPUs/Task={cpus + 2}")
    else:
        env["SLURM_JOB_CPUS_PER_NODE_HET_GROUP_1"] = ",".join([str(cpus - 2)] * nodes)
    with pytest.raises(ValueError, match="unexpected|per-node"):
        cpu_pool.validate_runtime_allocation(contract, env)
