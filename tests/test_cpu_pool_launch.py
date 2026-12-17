"""CPU pool launch contracts: single-node GPU placement and frozen CPU-only extras."""
from __future__ import annotations

import copy
import json
import os
import shutil
import venv
from pathlib import Path
from types import SimpleNamespace

import pytest
import yaml

from tools.tt_launch import core, cpu_pool
from tools.tt_launch.__main__ import build_parser


ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def pool(tmp_path):
    resources = yaml.safe_load((ROOT / "configs/execution_backends/cpu_pools/erdos.yaml").read_text())
    (tmp_path / "pool.yaml").write_text(yaml.safe_dump(resources))
    values = {"MODEL_ID": "qwen3_8b", "TT_BRIDGE060_RUNTIME": "1",
              "ACTOR_NUM_NODES": "1", "ACTOR_NUM_GPUS_PER_NODE": "8",
              "TT_MAX_CONCURRENT_EVALS": "256", "EXPERIMENT_SHORT_NAME": "erdos",
              "TASK_CONFIG_PATH": "openevolve_adapted/examples/erdos_min_overlap/configs/erdos.yaml",
              "CONFIG_YAML": str(ROOT / "openevolve_adapted/examples/erdos_min_overlap/configs/erdos.yaml"),
              cpu_pool.PROFILE_KEY: "pool.yaml"}
    contract = cpu_pool.bind_cpu_pool(tmp_path, values)
    values[cpu_pool.CONFIG_ENV] = cpu_pool.config_json(contract)
    return tmp_path, values, contract


@pytest.mark.parametrize("family,name,concurrency", [
    ("erdos_min_overlap", "erdos", 352), ("ac_inequalities", "ac1", 480),
    ("ac_inequalities", "ac2", 480),
])
def test_real_compile_freezes_pool_without_changing_science(monkeypatch, family, name, concurrency):
    monkeypatch.setattr(core, "repository_revision", lambda _: "a" * 40)
    spec, payload = core.build_launch_artifacts(
        config=ROOT / f"configs/{family}/qwen3_8b/{name}.yaml",
        method=ROOT / "configs/methods/dft.yaml", purpose="full", run_label="repCPU",
        launch_run_id="00000000-0000-4000-8000-000000000001",
        source_env={"USER": "tester", "PATH": os.environ["PATH"]},
    )
    contract = payload["cpu_pool"]
    assert spec["cpu_pool"] == contract
    assert json.loads(payload["base_job_env"][cpu_pool.CONFIG_ENV]) == contract
    assert contract["profile_relative_path"] == f"configs/execution_backends/cpu_pools/{name}_{concurrency}.yaml"
    assert contract["main_slots"] + contract["extra_nodes"] * contract["extra_slots"] == concurrency
    assert core._arg_values(payload["train_argv"], "--evolving-gym-max-concurrent-evals") == [str(concurrency)]
    assert core._arg_values(payload["train_argv"], "--actor-num-nodes") == ["1"]
    assert core._arg_values(payload["train_argv"], "--actor-num-gpus-per-node") == ["8"]
    assert core._arg_values(payload["train_argv"], "--num-rollout") == ["50"]
    assert core._arg_values(payload["train_argv"], "--tt-phase1-max-tokens") == ["26000"]
    original = yaml.safe_load(Path(payload["task"]["config_path"]).read_text())
    assert payload["base_job_env"]["CONFIG_YAML"] == payload["task"]["config_path"]
    assert original["execution_backend"]["type"] == "slurm_bwrap"
    assert "execution_backend_overlay" not in payload["task"]
    core._validate_cpu_pool_binding(payload, verify_files=True)
    for runtime_key in ("TT_CPU_POOL_ROOT", "TT_CPU_POOL_VALIDATED"):
        assert runtime_key not in payload["base_job_env"]
    other = yaml.safe_load((ROOT / f"configs/{family}/qwen38_27b/{name}.yaml").read_text())
    qwen38_capacity = {"erdos": 160, "ac1": 224, "ac2": 224}[name]
    assert other["TT_MAX_CONCURRENT_EVALS"] == qwen38_capacity
    assert other[cpu_pool.PROFILE_KEY] == f"configs/execution_backends/cpu_pools/qwen38_{name}.yaml"


def test_pool_source_hash_and_json_are_both_bound(pool):
    root, values, contract = pool
    cpu_pool.validate_cpu_pool_binding(root, values, contract, verify_files=True)
    values[cpu_pool.CONFIG_ENV] = "{}"
    with pytest.raises(ValueError, match="JSON does not match"):
        cpu_pool.validate_cpu_pool_binding(root, values, contract)
    values[cpu_pool.CONFIG_ENV] = cpu_pool.config_json(contract)
    with (root / "pool.yaml").open("a") as stream:
        stream.write("\n# changed\n")
    with pytest.raises(ValueError, match="changed since"):
        cpu_pool.validate_cpu_pool_binding(root, values, contract, verify_files=True)


def test_historical_pool_contract_can_be_read_without_its_task_file(pool):
    root, values, contract = pool
    values["CONFIG_YAML"] = str(root / "historical-launch/effective-task.yaml")
    assert not Path(values["CONFIG_YAML"]).exists()
    cpu_pool.validate_cpu_pool_binding(root, values, contract, verify_files=False)
    with pytest.raises(FileNotFoundError):
        cpu_pool.validate_cpu_pool_binding(root, values, contract, verify_files=True)


@pytest.mark.parametrize("key,value", [("main_gpus", 16), ("extra_slots", 53),
                                     ("main_slots", True), ("extra_nodes", 4)])
def test_pool_rejects_unapproved_resources(pool, key, value):
    root, values, _ = pool
    raw = yaml.safe_load((root / "pool.yaml").read_text())
    raw[key] = value
    (root / "pool.yaml").write_text(yaml.safe_dump(raw))
    with pytest.raises(ValueError):
        cpu_pool.bind_cpu_pool(root, values)


@pytest.mark.parametrize("profile,concurrency,shape", [
    ("erdos.yaml", "256", (100, 3, 52, 106)),
    ("erdos_320.yaml", "320", (100, 2, 110, 222)),
    ("erdos_352.yaml", "352", (100, 3, 84, 170)),
])
def test_erdos_profiles_bind_and_preserve_original_256(pool, profile, concurrency, shape):
    root, original_values, original_contract = pool
    values = {**original_values, "TT_MAX_CONCURRENT_EVALS": concurrency,
              cpu_pool.PROFILE_KEY: f"configs/execution_backends/cpu_pools/{profile}"}
    contract = cpu_pool.bind_cpu_pool(ROOT, values)
    assert tuple(contract[key] for key in (
        "main_slots", "extra_nodes", "extra_slots", "extra_cpus")) == shape
    assert contract["main_slots"] + contract["extra_nodes"] * contract["extra_slots"] == int(concurrency)
    assert (contract["main_cpus"], contract["main_gpus"], contract["extra_memory_mb"]) == (224, 8, 262144)
    values[cpu_pool.CONFIG_ENV] = cpu_pool.config_json(contract)
    cpu_pool.validate_cpu_pool_binding(ROOT, values, contract, verify_files=True)
    cpu_pool.validate_cpu_pool_binding(root, original_values, original_contract, verify_files=True)
    assert original_values["TT_MAX_CONCURRENT_EVALS"] == "256"
    if concurrency == "256":
        assert contract["profile_sha256"] == "893cdec840a9b4214bf66f2f897f85b76aef286cce239ce164c2fd8d2248e715"


@pytest.fixture(params=["320", "352"])
def erdos_expanded_pool(pool, request):
    root, values, _ = pool
    (root / "pool.yaml").write_bytes(
        (ROOT / f"configs/execution_backends/cpu_pools/erdos_{request.param}.yaml").read_bytes())
    values["TT_MAX_CONCURRENT_EVALS"] = request.param
    contract = cpu_pool.bind_cpu_pool(root, values)
    values[cpu_pool.CONFIG_ENV] = cpu_pool.config_json(contract)
    return root, values, contract


@pytest.mark.parametrize("model,task", [
    ("qwen3_8b", "ac1"), ("qwen3_8b", "ac2"),
    ("qwen38_27b", "erdos"), ("qwen38_27b", "ac1"), ("qwen38_27b", "ac2"),
])
def test_erdos_expanded_shape_is_limited_to_8b_erdos(erdos_expanded_pool, model, task):
    root, values, contract = erdos_expanded_pool
    values.update(MODEL_ID=model, EXPERIMENT_SHORT_NAME=task,
                  TASK_CONFIG_PATH=f"openevolve_adapted/examples/ac_inequalities/configs/{task}.yaml")
    with pytest.raises(ValueError, match="approved|not supported"):
        cpu_pool.bind_cpu_pool(root, values)
    with pytest.raises(ValueError, match="approved|not supported"):
        cpu_pool.validate_cpu_pool_binding(root, values, contract)


@pytest.mark.parametrize("concurrency", ["256", "319", "321", "351", "353"])
def test_erdos_expanded_rejects_mismatched_capacity(erdos_expanded_pool, concurrency):
    root, values, contract = erdos_expanded_pool
    values["TT_MAX_CONCURRENT_EVALS"] = concurrency
    with pytest.raises(ValueError, match="slots disagree"):
        cpu_pool.bind_cpu_pool(root, values)
    with pytest.raises(ValueError, match="slots disagree"):
        cpu_pool.validate_cpu_pool_binding(root, values, contract)


@pytest.mark.parametrize("nodes,cpus,slots", [
    (2, 220, 110), (4, 112, 55), (3, 168, 84),
])
def test_erdos_expanded_does_not_allow_other_shapes(erdos_expanded_pool, nodes, cpus, slots):
    root, values, contract = erdos_expanded_pool
    resources = {key: contract[key] for key in cpu_pool.RESOURCE_KEYS}
    resources.update(extra_nodes=nodes, extra_cpus=cpus, extra_slots=slots)
    (root / "pool.yaml").write_text(yaml.safe_dump(resources))
    values["TT_MAX_CONCURRENT_EVALS"] = str(100 + nodes * slots)
    forged_contract = {**contract, **resources}
    values[cpu_pool.CONFIG_ENV] = cpu_pool.config_json(forged_contract)
    with pytest.raises(ValueError, match="approved"):
        cpu_pool.bind_cpu_pool(root, values)
    with pytest.raises(ValueError, match="approved"):
        cpu_pool.validate_cpu_pool_binding(root, values, forged_contract)


def test_old_payload_needs_no_pool_and_ambient_json_cannot_activate_it(tmp_path):
    cpu_pool.validate_cpu_pool_binding(tmp_path, {}, None, verify_files=True)
    core._validate_cpu_pool_binding({"repo_root_realpath": str(tmp_path), "base_job_env": {}})
    with pytest.raises(ValueError, match="not bound"):
        cpu_pool.validate_cpu_pool_binding(tmp_path, {cpu_pool.CONFIG_ENV: "{}"}, None)
    from tools.tt_launch.registry import inherited_environment
    assert inherited_environment({"TT_CPU_POOL_ROOT": "/tmp/untrusted", "TT_CPU_POOL_VALIDATED": "1"}) == {}


@pytest.fixture
def allocation(pool, monkeypatch):
    _, _, contract = pool
    jobs = {
        "101": "JobId=101 HetJobId=101 HetJobOffset=0 JobState=RUNNING Account=test-project QOS=standard NumNodes=1 NumCPUs=224 NumTasks=1 CPUs/Task=224 NodeList=gpu001 MinMemoryNode=1024G AllocTRES=cpu=224,mem=1024G,node=1,gres/gpu=8,gres/gpu:h200=8",
        "102": "JobId=102 HetJobId=101 HetJobOffset=1 JobState=RUNNING Account=test-project QOS=standard NumNodes=3 NumCPUs=318 NumTasks=3 CPUs/Task=106 NodeList=cpu[001-003] MinMemoryNode=256G AllocTRES=cpu=318,mem=768G,node=3",
    }
    def control(*args, **kwargs):
        if args[:2] == ("show", "job"):
            return "\n".join(jobs.values()) if args[-1] == "101" else jobs[args[-1]]
        if args[:2] == ("show", "node"):
            return "NodeName=gpu001 RealMemory=1048576 MemSpecLimit=0"
        return "gpu001" if args[-1] == "gpu001" else "cpu001\ncpu002\ncpu003"
    monkeypatch.setattr(cpu_pool, "_scontrol", control)
    monkeypatch.setattr(cpu_pool.socket, "gethostname", lambda: "gpu001.example")
    env = {"SLURM_HET_SIZE": "2", "SLURM_JOB_ID": "101", "SLURM_JOB_ID_HET_GROUP_0": "101",
           "SLURM_JOB_ID_HET_GROUP_1": "102", "SLURM_CPUS_PER_TASK_HET_GROUP_0": "224",
           "SLURM_JOB_CPUS_PER_NODE_HET_GROUP_0": "224",
           "SLURM_JOB_CPUS_PER_NODE_HET_GROUP_1": "106(x3)"}
    return contract, env, jobs


def test_allocation_controller_and_per_node_readback(allocation):
    contract, env, _ = allocation
    result = cpu_pool.validate_runtime_allocation(contract, env)
    assert result["components"][0]["nodes"] == ["gpu001"]
    assert result["components"][1]["gpus_per_node"] == 0
    assert result["components"][1]["job_id"] == "102"


@pytest.mark.parametrize("account", ["test-project", "alternate-project", "another-project"])
def test_allocation_accepts_and_records_matching_project_accounts(allocation, account):
    contract, env, jobs = allocation
    for job_id in jobs:
        jobs[job_id] = jobs[job_id].replace("test-project", account)
    result = cpu_pool.validate_runtime_allocation(contract, env)
    assert [component["account"] for component in result["components"]] == [account, account]


@pytest.mark.parametrize("account_field", ["", "Account=(null)", "Account=None"])
def test_allocation_rejects_missing_primary_account(allocation, account_field):
    contract, env, jobs = allocation
    jobs["101"] = jobs["101"].replace("Account=test-project", account_field)
    with pytest.raises(ValueError, match="primary allocation account is missing"):
        cpu_pool.validate_runtime_allocation(contract, env)


@pytest.mark.parametrize("qos", ["standard", "scavenger", "site_custom"])
def test_allocation_records_scheduler_qos_without_a_policy_whitelist(allocation, qos):
    contract, env, jobs = allocation
    for job_id in jobs:
        jobs[job_id] = jobs[job_id].replace("QOS=standard", f"QOS={qos}")
    result = cpu_pool.validate_runtime_allocation(contract, env)
    assert [component["qos"] for component in result["components"]] == [qos, qos]


@pytest.mark.parametrize("qos", ["standard", "scavenger"])
@pytest.mark.parametrize("old,new", [
    ("NumCPUs=318", "NumCPUs=320"), ("NumNodes=3", "NumNodes=4"),
    ("HetJobId=101", "HetJobId=999"), ("mem=768G", "mem=1024G"),
    ("MinMemoryNode=256G", "MinMemoryNode=128G"),
    ("Account=test-project", "Account=wrong-account"),
    ("node=3", "node=3,gres/gpu=8"),
])
def test_allocation_rejects_extra_component_resource_drift(allocation, old, new, qos):
    contract, env, jobs = allocation
    for job_id in jobs:
        jobs[job_id] = jobs[job_id].replace("QOS=standard", f"QOS={qos}")
    jobs["102"] = jobs["102"].replace(old, new)
    with pytest.raises(ValueError):
        cpu_pool.validate_runtime_allocation(contract, env)


def test_allocation_rejects_wrong_primary_gpu_or_host(allocation, monkeypatch):
    contract, env, jobs = allocation
    jobs["101"] = jobs["101"].replace("gres/gpu=8", "gres/gpu=4")
    with pytest.raises(ValueError, match="GPU"):
        cpu_pool.validate_runtime_allocation(contract, env)
    jobs["101"] = jobs["101"].replace("gres/gpu=4", "gres/gpu=8")
    monkeypatch.setattr(cpu_pool.socket, "gethostname", lambda: "cpu001")
    with pytest.raises(ValueError, match="not on the primary"):
        cpu_pool.validate_runtime_allocation(contract, env)


def test_allocation_rejects_missing_or_mixed_component_cpu_counts(allocation):
    contract, env, _ = allocation
    env["SLURM_JOB_CPUS_PER_NODE_HET_GROUP_1"] = "104,106,108"
    with pytest.raises(ValueError, match="per-node CPU allocations"):
        cpu_pool.validate_runtime_allocation(contract, env)


def test_allocation_requires_primary_all_node_memory(allocation):
    contract, env, jobs = allocation
    jobs["101"] = jobs["101"].replace("mem=1024G", "mem=512G")
    with pytest.raises(ValueError, match="full allocatable node memory"):
        cpu_pool.validate_runtime_allocation(contract, env)


def test_runtime_validator_supports_explicit_memory_for_isolated_cpu_probe(allocation):
    contract, env, jobs = allocation
    contract = dict(contract, main_cpus=4, main_gpus=0, main_memory_mb=8192)
    jobs["101"] = (jobs["101"].replace("NumCPUs=224", "NumCPUs=4")
                   .replace("CPUs/Task=224", "CPUs/Task=4").replace("cpu=224", "cpu=4")
                   .replace("1024G", "8G").replace(",gres/gpu=8,gres/gpu:h200=8", ""))
    env["SLURM_CPUS_PER_TASK_HET_GROUP_0"] = "4"
    env["SLURM_JOB_CPUS_PER_NODE_HET_GROUP_0"] = "4"
    result = cpu_pool.validate_runtime_allocation(contract, env)
    assert result["components"][0]["gpus_per_node"] == 0


@pytest.mark.parametrize("ordinary_cpu_value", [None, "106"])
def test_heterogeneous_batch_derives_primary_view_from_suffixed_resources(allocation, ordinary_cpu_value):
    contract, env, _ = allocation
    if ordinary_cpu_value is not None:
        env["SLURM_CPUS_PER_TASK"] = ordinary_cpu_value
    observed = cpu_pool.validate_runtime_allocation(contract, env)
    runtime = dict(env)
    runtime.update(cpu_pool.primary_runtime_env(contract, observed))
    assert runtime["SLURM_CPUS_PER_TASK"] == "224"
    assert runtime["SLURM_JOB_NUM_NODES"] == runtime["SLURM_NNODES"] == "1"
    assert runtime["SLURM_JOB_NODELIST"] == runtime["SLURM_NODELIST"] == "gpu001"
    assert runtime["SLURM_JOB_CPUS_PER_NODE"] == "224"
    assert runtime["SLURM_GPUS_ON_NODE"] == runtime["SLURM_GPUS_PER_NODE"] == "8"
    assert runtime["SLURM_JOB_ID_HET_GROUP_1"] == "102"
    assert runtime["SLURM_JOB_CPUS_PER_NODE_HET_GROUP_1"] == "106(x3)"


@pytest.mark.parametrize("value", [None, "106"])
def test_primary_component_cpu_suffix_is_required_and_checked(allocation, value):
    contract, env, _ = allocation
    env.pop("SLURM_CPUS_PER_TASK_HET_GROUP_0")
    if value is not None:
        env["SLURM_CPUS_PER_TASK_HET_GROUP_0"] = value
    env["SLURM_CPUS_PER_TASK"] = "224"
    with pytest.raises(ValueError, match="primary component"):
        cpu_pool.validate_runtime_allocation(contract, env)


def _stub_submission_validation(monkeypatch, root, values, contract):
    path = root / "execution_payload.json"
    payload = {"cpu_pool": contract, "repo_root_realpath": str(root), "base_job_env": values,
               "model": {"model_id": values["MODEL_ID"]},
               "invariants": {"fresh_only": True},
               "paths": {"payload_path": str(path)}, "payload_hash": "a" * 64}
    monkeypatch.setattr(core, "load_payload", lambda _: copy.deepcopy(payload))
    for name in ("_validate_payload_location", "_validate_spec", "_validate_payload_evidence",
                 "_validate_checkout_binding", "_validate_method_binding", "_validate_task_binding",
                 "_validate_model_binding", "_validate_cpu_pool_binding"):
        monkeypatch.setattr(core, name, lambda *args, **kwargs: None)
    return path, payload


@pytest.mark.parametrize("qos", ["standard", "scavenger", "site_custom"])
@pytest.mark.parametrize("hold", [False, True])
@pytest.mark.parametrize("account", [None, "alternate-project"])
def test_submit_dry_run_and_real_dispatch_share_frozen_argv(pool, monkeypatch, qos, hold, account):
    root, values, contract = pool
    path, _ = _stub_submission_validation(monkeypatch, root, values, contract)
    calls = []
    def sbatch(argv, **kwargs):
        calls.append((argv, kwargs))
        return SimpleNamespace(returncode=0, stdout="98765\n", stderr="")
    monkeypatch.setattr(core.subprocess, "run", sbatch)
    monkeypatch.setattr(core, "_preflight_cpu_pool_runtime", lambda *_: {"test": "separate runtime coverage below"})
    dry = core.submit_payload(path, dry_run=True, qos=qos, hold=hold, account=account)
    assert calls == [] and not (root / "scheduler_submission.json").exists()
    assert dry["argv"].count("--hold") == int(hold)
    assert dry["argv"][-3] == str(root / "hpc_bash/submit_tt_qwen3.slurm")
    split = dry["argv"].index(":")
    assert [arg for arg in dry["argv"][:split] if arg.startswith("--qos=")] == [f"--qos={qos}"]
    assert [arg for arg in dry["argv"][split:] if arg.startswith("--qos=")] == [f"--qos={qos}"]
    account_args = [] if account is None else [f"--account={account}"]
    assert [arg for arg in dry["argv"][:split] if arg.startswith("--account=")] == account_args
    assert [arg for arg in dry["argv"][split:] if arg.startswith("--account=")] == account_args
    assert "--gpus-per-node=8" in dry["argv"][:split]
    assert "--nodes=1-1" in dry["argv"][:split]
    assert "--gres=none" in dry["argv"][split:]
    assert "--exclusive" not in dry["argv"][split:]
    assert not any("--gpus" in arg for arg in dry["argv"][split:])
    real = core.submit_payload(path, qos=qos, hold=hold, account=account,
                              source_env={"PATH": "/usr/bin", "SBATCH_GPUS": "99", "SBATCH_EXCLUSIVE": "1",
                                          "SBATCH_ACCOUNT": "inherited-account"})
    assert real["slurm_job_id"] == "98765"
    assert calls[0][0] == dry["argv"]
    assert calls[0][1]["env"] == {"PATH": "/usr/bin"}
    assert json.loads((root / "scheduler_submission.json").read_text())["argv"] == dry["argv"]
    with pytest.raises(core.LaunchError, match="already has a scheduler submission"):
        core.submit_payload(path)
    assert len(calls) == 1


def test_runtime_allocation_failure_precedes_submission_claim(pool, monkeypatch):
    root, values, contract = pool
    path, payload = _stub_submission_validation(monkeypatch, root, values, contract)
    payload["invariants"] = {"fresh_only": True}
    payload["paths"]["run_dir"] = str(root / "run")
    monkeypatch.setattr(core, "_fresh_only_preflight", lambda _: None)
    monkeypatch.setattr(core, "_validate_gpu_phased_runtime_allocation", lambda *_: None)
    def reject(actual_contract, source_env):
        assert actual_contract == contract and source_env == {}
        raise ValueError("extra GPU was allocated")
    monkeypatch.setattr(core, "validate_cpu_pool_allocation", reject)
    with pytest.raises(core.LaunchError, match="extra GPU was allocated"):
        core._execute_payload_locked(path, source_env={}, lock_fd=-1)
    assert not (root / "submission.json").exists()


def test_submit_cli_has_explicit_dry_run():
    args = build_parser().parse_args(["submit", "--payload", "/tmp/p.json", "--dry-run"])
    assert args.dry_run and args.payload == Path("/tmp/p.json")
    assert args.qos is None
    assert args.partition is None and args.cpu_partition is None
    assert args.account is None


@pytest.mark.parametrize("account", [None, "alternate-project"])
def test_submit_cli_passes_scheduler_qos_and_account(monkeypatch, account):
    from tools.tt_launch import __main__ as cli
    calls = []
    monkeypatch.setattr(cli, "submit_payload", lambda *args, **kwargs: calls.append((args, kwargs)))
    account_args = [] if account is None else ["--account", account]
    cli.main(["submit", "--payload", "/tmp/p.json", "--dry-run", "--partition", "gpu", "--cpu-partition", "cpu", "--qos", "scavenger", *account_args])
    expected = {"dry_run": True, "qos": "scavenger", "partition": "gpu", "cpu_partition": "cpu"}
    if account is not None:
        expected["account"] = account
    assert calls == [((Path("/tmp/p.json"),), expected)]


@pytest.mark.parametrize("account", ["", " ", "project name", "project\nname"])
def test_submit_rejects_empty_or_whitespace_account_before_dispatch(pool, monkeypatch, account):
    root, values, contract = pool
    path, _ = _stub_submission_validation(monkeypatch, root, values, contract)
    with pytest.raises(core.LaunchError, match="Slurm account"):
        core.submit_payload(path, account=account)
    assert not (root / "scheduler_submission.json").exists()


@pytest.fixture
def submission_runtime(pool, monkeypatch):
    root, values, contract = pool
    path, _ = _stub_submission_validation(monkeypatch, root, values, contract)
    helper = root / "scripts/config/cpu_backend_runtime.py"
    helper.parent.mkdir(parents=True)
    shutil.copyfile(ROOT / "scripts/config/cpu_backend_runtime.py", helper)
    site = root / "slime/utils/discovery_site.py"
    site.parent.mkdir(parents=True)
    shutil.copyfile(ROOT / "slime/utils/discovery_site.py", site)
    package = root / "openevolve_adapted/openevolve"
    package.mkdir(parents=True)
    (package / "__init__.py").write_text("")
    scratch = root / "scratch"
    runtime = scratch / "micromamba/envs/discovery-frontier"
    venv.EnvBuilder(with_pip=False).create(runtime)
    fake_bin = root / "bin"
    fake_bin.mkdir()
    sbatch = fake_bin / "sbatch"
    sbatch.write_text('#!/bin/sh\nprintf "%s" "${TT_CPU_SCIENTIFIC_DEPS-unset}" > "$DISPATCH_LOG"\nprintf "98765\\n"\n')
    sbatch.chmod(0o755)
    env = {**os.environ, "SCRATCH_BASE": str(scratch), "PATH": str(fake_bin) + os.pathsep + os.environ["PATH"],
           "DISPATCH_LOG": str(root / "dispatched")}
    env.pop("TT_CPU_SCIENTIFIC_DEPS", None)
    return root, path, runtime, env


@pytest.mark.parametrize("explicit", [True, False])
def test_submit_checks_real_target_runtime_and_preserves_dependency_source(submission_runtime, explicit):
    root, path, runtime, env = submission_runtime
    deps = root / "solver directory" if explicit else next(runtime.glob("lib/python*/site-packages"))
    deps.mkdir(exist_ok=True)
    for name in ("cvxpy", "osqp", "clarabel", "scs"):
        package = deps / name
        package.mkdir()
        (package / "__init__.py").write_text("raise AssertionError('preflight must not import science')\n")
    if explicit:
        env["TT_CPU_SCIENTIFIC_DEPS"] = str(deps)
    result = core.submit_payload(path, source_env=env)
    assert result["slurm_job_id"] == "98765"
    receipt = json.loads((root / "scheduler_submission.json").read_text())
    checked = receipt["cpu_runtime_preflight"]
    assert checked["target_python"] == str(runtime / "bin/python")
    assert checked["dependency_source"] == ("explicit_directory" if explicit else "interpreter")
    assert checked["runtime_paths"]["TT_CPU_BACKEND_SCIENTIFIC_DEPS"] == str(deps if explicit else runtime)
    assert (root / "dispatched").read_text() == (str(deps) if explicit else "unset")


@pytest.mark.parametrize("missing", ["export", "directory", "interpreter"])
def test_submit_runtime_failure_precedes_sbatch_and_receipt_but_dry_run_is_offline(submission_runtime, missing):
    root, path, runtime, env = submission_runtime
    if missing == "directory":
        env["TT_CPU_SCIENTIFIC_DEPS"] = str(root / "missing-deps")
    elif missing == "interpreter":
        env["SCRATCH_BASE"] = str(root / "missing-runtime")
    assert core.submit_payload(path, dry_run=True, source_env=env)["dry_run"]
    expected = {"export": "CPU scientific dependency cvxpy is missing",
                "directory": "existing absolute package directory",
                "interpreter": "target Bridge interpreter is unavailable"}[missing]
    with pytest.raises(core.LaunchError, match=expected):
        core.submit_payload(path, source_env=env)
    assert not (root / "dispatched").exists()
    assert not (root / "scheduler_submission.json").exists()
