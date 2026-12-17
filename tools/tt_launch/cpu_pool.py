"""Frozen resources for one GPU node and a heterogeneous CPU evaluation pool."""
from __future__ import annotations

import hashlib
import json
import re
import socket
import subprocess
from pathlib import Path
from typing import Any, Mapping

import yaml

from .execution_backends import validate_task_backend


PROFILE_KEY = "TT_CPU_POOL_CONFIG_PATH"
CONFIG_ENV = "TT_CPU_POOL_CONFIG_JSON"
SHAPES = {"erdos": (3, 106, 52), "ac1": (6, 112, 55), "ac2": (6, 112, 55)}
QWEN38_SHAPES = {
    "ac1": (2, 126, 62), "ac2": (2, 126, 62), "erdos": (1, 122, 60),
    "n26": (1, 122, 60), "n32": (1, 122, 60),
}
RESOURCE_KEYS = {
    "schema_version", "main_slots", "main_cpus", "main_gpus", "main_memory_mb",
    "extra_nodes", "extra_cpus", "extra_slots", "extra_memory_mb",
}
SOURCE_KEYS = {"profile_relative_path", "profile_path", "profile_sha256"}


def config_json(contract: Mapping[str, Any]) -> str:
    return json.dumps(contract, sort_keys=True, separators=(",", ":"), allow_nan=False)


def _resources(raw: Any, task_name: str, model_id: str = "qwen3_8b") -> dict[str, int]:
    if not isinstance(raw, dict) or set(raw) != RESOURCE_KEYS:
        raise ValueError("CPU pool profile must contain only the resource contract fields")
    if any(type(value) is not int for value in raw.values()):
        raise ValueError("CPU pool resource fields must be integers")
    shapes = QWEN38_SHAPES if model_id == "qwen38_27b" else SHAPES
    if task_name not in shapes:
        raise ValueError("CPU pool task is not supported for this model")
    nodes, cpus, slots = shapes[task_name]
    expected = {
        "schema_version": 1, "main_slots": 100, "main_cpus": 224,
        "main_gpus": 8, "main_memory_mb": 0, "extra_nodes": nodes,
        "extra_cpus": cpus, "extra_slots": slots, "extra_memory_mb": 262144,
    }
    approved = [expected]
    if model_id == "qwen3_8b" and task_name in {"ac1", "ac2"}:
        # Also accept the 480-slot contract selected by current AC profiles.
        approved.append({**expected, "extra_nodes": 4, "extra_cpus": 192, "extra_slots": 95})
    if model_id == "qwen3_8b" and task_name == "erdos":
        # Accept the prior 320-slot contract and the current 352-slot profiles.
        approved.append({**expected, "extra_nodes": 2, "extra_cpus": 222, "extra_slots": 110})
        approved.append({**expected, "extra_nodes": 3, "extra_cpus": 170, "extra_slots": 84})
    if model_id == "qwen38_27b" and task_name in {"ac1", "ac2"}:
        # Keep prior 256/192-slot contracts valid for frozen runs/checkpoints.
        approved.append({**expected, "extra_nodes": 2, "extra_cpus": 158, "extra_slots": 78})
        approved.append({**expected, "extra_nodes": 1, "extra_cpus": 186, "extra_slots": 92})
        if task_name == "ac1":
            # The prior 160-slot AC1 profile remains valid for frozen invocations.
            approved.append({**expected, "extra_nodes": 1, "extra_cpus": 122, "extra_slots": 60})
    if raw not in approved:
        raise ValueError(f"CPU pool resources do not match the approved {task_name} shape")
    return dict(raw)


def _check_environment(values: Mapping[str, str], contract: Mapping[str, Any]) -> None:
    model = values.get("MODEL_ID")
    if not (model == "qwen38_27b" or
            (model == "qwen3_8b" and values.get("TT_BRIDGE060_RUNTIME") == "1")):
        raise ValueError("CPU pool requires the supported 8B or 27B Bridge runtime")
    if values.get("MEGATRON_TO_HF_MODE", "bridge") != "bridge":
        raise ValueError("CPU pool requires the Bridge runtime")
    if values.get("ACTOR_NUM_NODES", "1") != "1" or values.get("ACTOR_NUM_GPUS_PER_NODE") != "8":
        raise ValueError("CPU pool requires all eight training GPUs on one node")
    concurrency = contract["main_slots"] + contract["extra_nodes"] * contract["extra_slots"]
    if values.get("TT_MAX_CONCURRENT_EVALS") != str(concurrency):
        raise ValueError("CPU pool slots disagree with TT_MAX_CONCURRENT_EVALS")
    task_name = values.get("EXPERIMENT_SHORT_NAME", "")
    family = "erdos_min_overlap" if task_name == "erdos" else "ac_inequalities"
    if task_name in {"n26", "n32"}:
        family = "circle_packing"
    expected_task = f"openevolve_adapted/examples/{family}/configs/{task_name}.yaml"
    if values.get("TASK_CONFIG_PATH") != expected_task:
        raise ValueError("CPU pool requires the canonical task YAML")


def bind_cpu_pool(root: Path, values: Mapping[str, str]) -> dict[str, Any] | None:
    relative = values.get(PROFILE_KEY)
    if relative is None:
        if CONFIG_ENV in values:
            raise ValueError("CPU pool JSON must be derived from an explicit profile")
        return None
    path = Path(relative)
    if not relative or path.is_absolute() or ".." in path.parts:
        raise ValueError("CPU pool profile must be repository-relative without '..'")
    source = root / path
    if source.is_symlink() or not source.resolve().is_relative_to(root.resolve()):
        raise ValueError("CPU pool profile must be a nonsymlink repository file")
    raw_bytes = source.read_bytes()
    contract: dict[str, Any] = _resources(
        yaml.safe_load(raw_bytes), values.get("EXPERIMENT_SHORT_NAME", ""),
        values.get("MODEL_ID", ""),
    )
    _check_environment(values, contract)
    # New resolution and explicit file verification inspect the selected YAML.
    # Frozen continuations can still point to their original effective-task.yaml.
    task_path = Path(values.get("CONFIG_YAML", str(root / values["TASK_CONFIG_PATH"])))
    validate_task_backend(task_path, require_cpu=True)
    contract.update(profile_relative_path=path.as_posix(), profile_path=str(source.resolve()),
                    profile_sha256=hashlib.sha256(raw_bytes).hexdigest())
    return contract


def validate_cpu_pool_binding(
    root: Path, values: Mapping[str, str], contract: Any, *, verify_files: bool = False,
) -> None:
    if contract is None:
        if PROFILE_KEY in values or CONFIG_ENV in values:
            raise ValueError("CPU pool profile is not bound to the frozen payload")
        return
    if not isinstance(contract, dict) or set(contract) != RESOURCE_KEYS | SOURCE_KEYS:
        raise ValueError("CPU pool frozen contract keys are invalid")
    _resources({key: contract[key] for key in RESOURCE_KEYS},
               values.get("EXPERIMENT_SHORT_NAME", ""), values.get("MODEL_ID", ""))
    _check_environment(values, contract)
    if values.get(CONFIG_ENV) != config_json(contract):
        raise ValueError("CPU pool JSON does not match its frozen resource contract")
    relative = contract["profile_relative_path"]
    if not isinstance(relative, str) or not relative or Path(relative).is_absolute() or ".." in Path(relative).parts:
        raise ValueError("CPU pool profile path binding is invalid")
    path = root / relative
    if values.get(PROFILE_KEY) != relative or str(path.resolve()) != contract["profile_path"]:
        raise ValueError("CPU pool profile path disagrees with the resolved configuration")
    if not path.resolve().is_relative_to(root.resolve()):
        raise ValueError("CPU pool profile is outside the repository")
    digest = contract["profile_sha256"]
    if not isinstance(digest, str) or re.fullmatch(r"[0-9a-f]{64}", digest) is None:
        raise ValueError("CPU pool profile SHA256 is invalid")
    if verify_files and bind_cpu_pool(root, values) != contract:
        raise ValueError("CPU pool profile changed since resolution")


def _scontrol(*args: str, source_env: Mapping[str, str] | None = None) -> str:
    result = subprocess.run(["scontrol", *args], capture_output=True, text=True,
                            timeout=20, check=False,
                            env=None if source_env is None else dict(source_env))
    if result.returncode:
        raise ValueError(f"scontrol failed while validating CPU pool ({result.returncode})")
    return result.stdout


def _cpu_counts(value: str) -> list[int]:
    result = []
    for item in value.split(","):
        match = re.fullmatch(r"([1-9][0-9]*)(?:\(x([1-9][0-9]*)\))?", item)
        if match is None:
            raise ValueError("CPU pool cannot parse per-node allocated CPUs")
        count, repeats = int(match[1]), int(match[2] or 1)
        if repeats > 100:
            raise ValueError("CPU pool per-node CPU list is too long")
        result.extend([count] * repeats)
    return result


def _gpu_count(tres: Mapping[str, str]) -> int:
    typed = [int(value) for key, value in tres.items() if key.startswith("gres/gpu:")]
    if "gres/gpu" in tres:
        total = int(tres["gres/gpu"])
        if typed and sum(typed) != total:
            raise ValueError("CPU pool typed GPU resources contradict the total GPU count")
        return total
    return sum(typed)


def _memory_mb(value: str) -> float:
    match = re.fullmatch(r"([0-9]+(?:\.[0-9]+)?)([KMGT]?)", value)
    if match is None:
        raise ValueError("CPU pool cannot parse allocated memory")
    return float(match[1]) * {"K": 1 / 1024, "": 1, "M": 1, "G": 1024, "T": 1024 * 1024}[match[2]]


def validate_runtime_allocation(
    contract: Mapping[str, Any], source_env: Mapping[str, str],
) -> dict[str, Any]:
    """Compare Slurm controller allocation and local placement before claiming a run."""
    if source_env.get("SLURM_HET_SIZE") != "2":
        raise ValueError("CPU pool requires exactly two heterogeneous Slurm components")
    ids = [source_env.get(f"SLURM_JOB_ID_HET_GROUP_{i}", "") for i in range(2)]
    if any(re.fullmatch(r"[1-9][0-9]*", value) is None for value in ids) or ids[0] == ids[1]:
        raise ValueError("CPU pool component job IDs are missing or invalid")
    if source_env.get("SLURM_JOB_ID") != ids[0]:
        raise ValueError("CPU pool launcher must run under the heterogeneous job leader")
    components = []
    for group, job_id in enumerate(ids):
        nodes = 1 if group == 0 else contract["extra_nodes"]
        cpus = contract["main_cpus"] if group == 0 else contract["extra_cpus"]
        gpus = contract["main_gpus"] if group == 0 else 0
        # A leader query may return both components; select this exact JobId.
        matches = []
        for line in _scontrol("show", "job", "--oneliner", job_id, source_env=source_env).splitlines():
            fields = dict(re.findall(r"(?:^|\s)([A-Za-z][A-Za-z0-9_/:]*)=(\S+)", line))
            if fields.get("JobId") == job_id:
                matches.append(fields)
        if len(matches) != 1:
            raise ValueError("CPU pool controller readback is missing or ambiguous")
        job = matches[0]
        if group == 0:
            account = job.get("Account")
            if not account or account in {"(null)", "None"}:
                raise ValueError("CPU pool primary allocation account is missing")
        expected = {"JobState": "RUNNING", "HetJobId": ids[0], "HetJobOffset": str(group),
                    "Account": account,
                    "NumNodes": str(nodes), "NumCPUs": str(nodes * cpus),
                    "NumTasks": str(nodes), "CPUs/Task": str(cpus)}
        for key, value in expected.items():
            if job.get(key) != value:
                raise ValueError(f"CPU pool component {group} has unexpected {key}: {job.get(key)!r}")
        tres = dict(item.split("=", 1) for item in job.get("AllocTRES", "").split(",") if "=" in item)
        if tres.get("cpu") != str(nodes * cpus) or tres.get("node") != str(nodes) or _gpu_count(tres) != gpus:
            raise ValueError(f"CPU pool component {group} AllocTRES differs from its frozen CPU/GPU shape")
        for key in tres:
            if key.startswith("gres/") and not (key == "gres/gpu" or key.startswith("gres/gpu:")):
                raise ValueError("CPU pool allocation contains an unrequested GRES")
        if group and any(int(value) for key, value in tres.items() if key.startswith("gres/gpu")):
            raise ValueError("CPU pool extra component must not allocate GPUs")
        if group and _memory_mb(tres.get("mem", "")) != nodes * contract["extra_memory_mb"]:
            raise ValueError("CPU pool extra component memory differs from its frozen request")
        if group and _memory_mb(job.get("MinMemoryNode", "")) != contract["extra_memory_mb"]:
            raise ValueError("CPU pool per-node memory request differs from its frozen request")
        if not group and _memory_mb(tres.get("mem", "")) <= 0:
            raise ValueError("CPU pool primary all-node memory allocation is missing")
        hostnames = _scontrol("show", "hostnames", job.get("NodeList", ""), source_env=source_env).split()
        if len(hostnames) != nodes or len(set(hostnames)) != nodes:
            raise ValueError("CPU pool node list differs from its frozen node count")
        if not group and contract["main_memory_mb"] == 0:
            node_records = []
            for line in _scontrol("show", "node", "--oneliner", hostnames[0], source_env=source_env).splitlines():
                fields = dict(re.findall(r"(?:^|\s)([A-Za-z][A-Za-z0-9_/:]*)=(\S+)", line))
                if fields.get("NodeName") == hostnames[0]:
                    node_records.append(fields)
            if len(node_records) != 1:
                raise ValueError("CPU pool cannot verify primary all-node memory")
            node = node_records[0]
            allocatable_mb = int(node.get("RealMemory", "")) - int(node.get("MemSpecLimit", "0"))
            if _memory_mb(tres["mem"]) != allocatable_mb:
                raise ValueError("CPU pool primary memory is not the full allocatable node memory")
        elif not group and (
            _memory_mb(tres["mem"]) != contract["main_memory_mb"]
            or _memory_mb(job.get("MinMemoryNode", "")) != contract["main_memory_mb"]
        ):
            raise ValueError("CPU pool primary memory differs from its frozen request")
        counts = _cpu_counts(source_env.get(f"SLURM_JOB_CPUS_PER_NODE_HET_GROUP_{group}", ""))
        if counts != [cpus] * nodes:
            raise ValueError(f"CPU pool component {group} per-node CPU allocations differ")
        # Account and QoS are scheduler metadata, not frozen CPU/GPU resources.
        components.append({"het_group": group, "job_id": job_id, "nodes": hostnames,
                           "account": account, "qos": job.get("QOS"),
                           "cpus_per_node": cpus, "gpus_per_node": gpus, "alloc_tres": tres})
    if set(components[0]["nodes"]) & set(components[1]["nodes"]):
        raise ValueError("CPU pool primary and extra node lists overlap")
    primary = components[0]["nodes"][0]
    if socket.gethostname().split(".", 1)[0] != primary.split(".", 1)[0]:
        raise ValueError("CPU pool training launcher is not on the primary GPU node")
    if source_env.get("SLURM_CPUS_PER_TASK_HET_GROUP_0") != str(contract["main_cpus"]):
        raise ValueError("CPU pool primary component does not retain its CPU allocation")
    return {"schema_version": 1, "leader_job_id": ids[0], "components": components}


def primary_runtime_env(
    contract: Mapping[str, Any], allocation: Mapping[str, Any],
) -> dict[str, str]:
    """Expose the validated primary component to the existing single-node trainer.

    Heterogeneous batch environments may omit ordinary resource variables. The
    component-suffixed values are retained separately for CPU worker routing.
    """
    primary = allocation["components"][0]
    if (primary["het_group"] != 0 or len(primary["nodes"]) != 1
            or primary["cpus_per_node"] != contract["main_cpus"]
            or primary["gpus_per_node"] != contract["main_gpus"]):
        raise ValueError("CPU pool cannot derive training environment from an invalid primary readback")
    node = primary["nodes"][0]
    return {
        "SLURM_CPUS_PER_TASK": str(primary["cpus_per_node"]),
        "SLURM_JOB_NUM_NODES": "1", "SLURM_NNODES": "1",
        "SLURM_JOB_NODELIST": node, "SLURM_NODELIST": node,
        "SLURM_JOB_CPUS_PER_NODE": str(primary["cpus_per_node"]),
        "SLURM_GPUS_ON_NODE": str(primary["gpus_per_node"]),
        "SLURM_GPUS_PER_NODE": str(primary["gpus_per_node"]),
    }


def submission_argv(
    payload: Mapping[str, Any], *, qos: str | None = None, account: str | None = None,
    partition: str | None = None, cpu_partition: str | None = None,
) -> list[str]:
    contract = payload.get("cpu_pool")
    if contract is None:
        raise ValueError("submit requires a frozen CPU pool; existing non-pool wrappers remain unchanged")
    model = payload["base_job_env"].get("MODEL_ID")
    if model == "qwen38_27b":
        shim, label = "submit_tt_qwen38.slurm", "27B"
    elif model == "qwen3_8b":
        shim, label = "submit_tt_qwen3.slurm", "8B"
    else:
        raise ValueError(f"Unsupported CPU pool model: {model}")
    common = []
    for key, value in (("account", account), ("qos", qos), ("partition", partition), ("cpu-partition", cpu_partition)):
        if value is not None and (not value or any(char.isspace() for char in value)):
            raise ValueError(f"Slurm {key} must be a nonempty name without whitespace")
        if value is not None and key in {"account", "qos"}:
            common.append(f"--{key}={value}")
    primary_partition = [f"--partition={partition}"] if partition else []
    worker_partition = [f"--partition={cpu_partition}"] if cpu_partition else []
    root = Path(payload["repo_root_realpath"])
    return [
        "sbatch", "--parsable", *common, *primary_partition,
        "--no-requeue", "--time=48:00:00", "--export=ALL", f"--chdir={root}",
        f"--job-name=TT-{label}-{payload['base_job_env']['EXPERIMENT_SHORT_NAME']}-cpu",
        f"--output={root}/logs/tt_cpu_pool_%j.out", f"--error={root}/logs/tt_cpu_pool_%j.err",
        "--nodes=1-1", "--ntasks=1", "--ntasks-per-node=1", "--cpus-per-task=224",
        "--gpus-per-node=8", "--exclusive", "--mem=0", ":",
        *common, *worker_partition,
        f"--nodes={contract['extra_nodes']}-{contract['extra_nodes']}",
        f"--ntasks={contract['extra_nodes']}", "--ntasks-per-node=1",
        f"--cpus-per-task={contract['extra_cpus']}", "--gres=none",
        f"--mem={contract['extra_memory_mb']}M",
        str(root / "hpc_bash" / shim),
        "--payload", str(payload["paths"]["payload_path"]),
    ]
