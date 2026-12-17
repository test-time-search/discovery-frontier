"""Explicit source-path relocation for an already frozen launch."""

import copy
import hashlib
import json
from pathlib import Path


def rebind_source_paths(payload, target, *, verify_sources=False):
    result = copy.deepcopy(payload)
    source = Path(payload["repo_root_realpath"]).resolve()
    target = Path(target).resolve()
    if source == target:
        return result

    def moved(value):
        path = Path(value)
        return str(target / path.relative_to(source)) if path.is_relative_to(source) else value

    env = result["base_job_env"]
    for key in ("INITIAL_PROGRAM", "EVALUATOR_FILE", "MODEL_SCRIPT_PATH", "EXPERIMENT_CONFIG"):
        previous = env[key]
        env[key] = moved(previous)
        if verify_sources and key != "EXPERIMENT_CONFIG":
            if not Path(env[key]).is_file():
                raise ValueError(f"relocated runtime source missing: {env[key]}")
            if key == "INITIAL_PROGRAM" and (
                hashlib.sha256(Path(previous).read_bytes()).digest()
                != hashlib.sha256(Path(env[key]).read_bytes()).digest()
            ):
                raise ValueError("checkout relocation changed INITIAL_PROGRAM contents")
    task = result["task"]
    task["config_path"] = moved(task["config_path"])
    env["CONFIG_YAML"] = moved(env["CONFIG_YAML"])
    for key in ("method", "model"):
        result[key]["profile_path"] = moved(result[key]["profile_path"])
    if result.get("cpu_pool") is not None:
        result["cpu_pool"]["profile_path"] = moved(result["cpu_pool"]["profile_path"])
        env["TT_CPU_POOL_CONFIG_JSON"] = json.dumps(result["cpu_pool"], sort_keys=True, separators=(",", ":"))
    result["repo_root_realpath"] = str(target)
    result["train_entrypoint_realpath"] = str(target / "train.py")
    argv = result["train_argv"]
    argv[0] = result["train_entrypoint_realpath"]
    source_flags = {"--evolving-gym-initial-program": "INITIAL_PROGRAM",
                    "--evolving-gym-evaluator-file": "EVALUATOR_FILE",
                    "--evolving-gym-config-path": "CONFIG_YAML"}
    for index, token in enumerate(argv):
        flag = token.split("=", 1)[0]
        if flag in source_flags:
            previous = payload["base_job_env"][source_flags[flag]]
            actual = token.split("=", 1)[1] if "=" in token else argv[index + 1]
            if actual != previous:
                raise ValueError(f"frozen source argument disagrees with environment: {flag}")
            value = env[source_flags[flag]]
            if "=" in token:
                argv[index] = flag + "=" + value
            else:
                argv[index + 1] = value
    return result
