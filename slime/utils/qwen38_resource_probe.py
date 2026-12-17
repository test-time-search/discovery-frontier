"""Opt-in resource diagnostics for Qwen3.8 workers."""

import json
import logging
import os
from pathlib import Path
import sys

from slime.utils.host_resources import THREAD_ENV, _cgroup_snapshot, _snapshot


RESOURCE_DIR_ENV = "BRIDGE060_QWEN38_RESOURCE_DIR"


def child_environment():
    """Return Ray worker overrides when resource logging is enabled."""
    root = os.environ.get(RESOURCE_DIR_ENV)
    if not root:
        return {}
    return {
        **dict.fromkeys(THREAD_ENV, "1"),
        RESOURCE_DIR_ENV: root,
        "NCCL_DEBUG": "INFO",
        "NCCL_DEBUG_FILE": str(Path(root) / "nccl.%h.%p.log"),
        "TORCH_SHOW_CPP_STACKTRACES": "1",
        "TORCH_DISABLE_ADDR2LINE": "1",
    }


def record(stage):
    root = os.environ.get(RESOURCE_DIR_ENV)
    if not root:
        return
    try:
        data = _snapshot(stage)
        path = Path(root) / f"resources.{os.getpid()}.jsonl"
        with path.open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(data, sort_keys=True) + "\n")
        logging.getLogger(__name__).info("[qwen38-resources] stage=%s pid=%s path=%s", stage, os.getpid(), path)
    except Exception as exc:
        logging.getLogger(__name__).warning("[qwen38-resources] snapshot unavailable at %s: %s", stage, exc)


def check_thread_environment(stage):
    if not os.environ.get(RESOURCE_DIR_ENV):
        return
    record(stage)
    wrong = {key: os.environ.get(key) for key in THREAD_ENV if os.environ.get(key) != "1"}
    torch = sys.modules.get("torch")
    if torch is not None and torch.get_num_threads() != 1:
        wrong["torch_intra_threads"] = torch.get_num_threads()
    if wrong:
        raise RuntimeError(f"Qwen3.8 thread limits did not reach {stage}: {wrong}")
