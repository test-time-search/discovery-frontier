"""Read-only native package contracts for the pinned Bridge 0.6 environment.

Keep Torch imports and native library loading inside the inspectors: importing
this module must not initialize either runtime. Installation and GPU probes
remain in their command-line tools.
"""

from __future__ import annotations

import ctypes
import hashlib
import importlib
from importlib import metadata
import json
from pathlib import Path
import sys


TMS_COMMIT = "8d30c59ca12a68d9deccbc9c6599076a1218cbc5"
TMS_REPOSITORY = "https://github.com/zhuzilin/torch_memory_saver.git"
TMS_VERSION = "0.0.9.post1+slime"
TMS_REQUIREMENT = f"torch-memory-saver @ git+{TMS_REPOSITORY}@{TMS_COMMIT}"

# Rebuild the repository's existing Apex pin against the new Torch/CUDA ABI.
APEX_COMMIT = "10417aceddd7d5d05d7cbf7b0fc2daad1105f8b4"
APEX_REPOSITORY = "https://github.com/NVIDIA/apex.git"
APEX_REQUIREMENT = f"apex @ git+{APEX_REPOSITORY}@{APEX_COMMIT}"


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def inspect_tms_installation() -> dict:
    import torch
    from torch_memory_saver.utils import get_binary_path_from_package

    if torch.__version__ != "2.13.0+cu129" or torch.version.cuda != "12.9":
        raise ValueError("TMS migration requires the existing Torch 2.13.0+cu129 / CUDA 12.9")
    dist = metadata.distribution("torch-memory-saver")
    direct = json.loads(dist.read_text("direct_url.json") or "{}")
    if dist.version != TMS_VERSION or direct.get("url") != TMS_REPOSITORY:
        raise ValueError("TMS version/source does not match the pinned Slime fork")
    if direct.get("vcs_info", {}).get("commit_id") != TMS_COMMIT:
        raise ValueError("TMS Git commit does not match the pinned Slime fork")
    binaries = {}
    for mode in ("preload", "torch"):
        path = Path(get_binary_path_from_package(f"torch_memory_saver_hook_mode_{mode}")).resolve()
        if not path.is_relative_to(Path(sys.prefix).resolve()) or f"_{mode}_cu12." not in path.name:
            raise ValueError(f"TMS must load the target environment's cu12 binary: {path}")
        library = ctypes.CDLL(str(path))
        for symbol in ("tms_get_interesting_region", "tms_pause", "tms_resume"):
            getattr(library, symbol)
        binaries[mode] = {"path": str(path), "sha256": sha256(path)}
    return {"version": dist.version, "repository": TMS_REPOSITORY, "commit": TMS_COMMIT,
            "cuda_major": 12, "binaries": binaries}


def inspect_apex_installation() -> dict:
    import torch

    if torch.__version__ != "2.13.0+cu129" or torch.version.cuda != "12.9":
        raise ValueError("Apex requires the existing Torch 2.13.0+cu129 / CUDA 12.9")
    dist = metadata.distribution("apex")
    direct = json.loads(dist.read_text("direct_url.json") or "{}")
    if direct.get("url") != APEX_REPOSITORY or direct.get("vcs_info", {}).get("commit_id") != APEX_COMMIT:
        raise ValueError("Apex source does not match the pinned NVIDIA commit")
    binaries = {}
    for name in ("apex_C", "amp_C", "fused_layer_norm_cuda", "fused_weight_gradient_mlp_cuda"):
        module = importlib.import_module(name)
        path = Path(module.__file__).resolve()
        if not path.is_relative_to(Path(sys.prefix).resolve()) or path.suffix != ".so":
            raise ValueError(f"Apex extension must come from the target environment: {path}")
        if name == "fused_weight_gradient_mlp_cuda":
            for symbol in ("wgrad_gemm_accum_fp32", "wgrad_gemm_accum_fp16"):
                if not callable(getattr(module, symbol, None)):
                    raise ValueError(f"Apex native extension is missing {symbol}")
        binaries[name] = {"path": str(path), "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}
    return {"version": dist.version, "repository": APEX_REPOSITORY, "commit": APEX_COMMIT,
            "binaries": binaries}
