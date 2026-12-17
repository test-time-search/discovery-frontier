"""Read-only contracts for the pinned Bridge 0.6 environment.

Shared by production startup and preflight tools. Importing this module does
not initialize Torch, native extensions, CUDA, or distributed state.
"""

from __future__ import annotations

import hashlib
import importlib.metadata
import inspect
import json
import os
import platform
from pathlib import Path
import re
import shutil
import subprocess
import sys
from typing import Any


from slime.utils.discovery_site import DEFAULT_ENV_NAME, environment_name

EXPECTED_ENV_NAME = DEFAULT_ENV_NAME
EXPECTED_COMMITS = {
    "megatron_bridge": "0f113aba4bf625ab31c3a99f771ee24aa97d6dfd",
    "megatron_core": "cd4afffa648426a959dc7cb1e24b5ce7d0c3ff54",
    "sglang": "1cf2b8c54d81802abc15dcf23a29b9cc687bc01e",
    "transformer_engine": "4329ff84bfbdaa778a33cba02a15fb0807c64689",
}
EXPECTED_OVERLAY = {
    "runtime_policy_schema": "bridge060_text_runtime_cu129_v10",
    "file_sha256": {
        "pyproject.toml": "93863f01584950155e2db2c4ec5d1c07219fb30357c41164fa215095d2bd9147",
        "uv.lock": "c0cb0a2dfc909a29dde9ca1a57e96c5d57a7a437416af15f9de164b59454ce34",
    },
    "deleted_bridge_dependencies": [
        "nvidia-resiliency-ext",
        "open-clip-torch>=3.2.0",
        "flashinfer-python==0.6.8.post1",
        "flashinfer-cubin==0.6.8.post1",
        "qwen-vl-utils",
    ],
    "replaced_bridge_dependencies": {
        "megatron-core[dev,mlm]": "megatron-core[mlm]",
    },
    "bridge_export_runtime_distributions": {
        "nvidia-modelopt": "0.46.0rc1",
        "nvidia-ml-py": "13.610.43",
        "pulp": "3.3.2",
    },
    "sglang_runtime_owned_distributions": {
        "anyio": "4.14.2",
    },
    "slime_online_runtime_distributions": {
        "ray": "2.55.1",
        "ray_extra": "default",
        "sglang-router": "0.3.2",
    },
    "lock_pruned_distributions": [
        "flashinfer-python",
        "flashinfer-cubin",
        "open-clip-torch",
        "nvidia-resiliency-ext",
        "qwen-vl-utils",
        "av",
        "anyio",
        "openai",
        "timm",
    ],
    "lock_forbidden_distributions": [
        "emerging-optimizers",
        "flashinfer-cubin",
        "flashinfer-python",
        "hypercorn",
        "megatron-energon",
        "multi-storage-client",
        "nvidia-cudnn-frontend",
        "nvidia-modelopt",
        "nvidia-resiliency-ext",
        "open-clip-torch",
        "openai",
        "orjson",
        "qwen-vl-utils",
        "av",
        "anyio",
        "quart",
        "tensorstore",
        "timm",
        "wget",
        "zstandard",
    ],
    "excluded_runtime_distributions": [
        "av",
        "emerging-optimizers",
        "hypercorn",
        "megatron-energon",
        "multi-storage-client",
        "nvidia-resiliency-ext",
        "open-clip-torch",
        "qwen-vl-utils",
        "quart",
        "tensorstore",
        "wget",
    ],
}
EXPECTED_CUDA_RUNTIME_VERSIONS = {
    "torch": "2.13.0+cu129",
    "torchvision": "0.28.0+cu129",
    "torchaudio": "2.11.0+cu129",
    "torchcodec": "0.15.0+cu129",
    "cuda_python": "12.9.7",
    "nvidia_nccl_cu12": "2.29.7",
    "nvidia_cudnn_cu12": "9.20.0.48",
    "sgl_deep_ep": "0.1.1+cu129",
    "sgl_deep_gemm": "0.1.5.post3+cu129",
    "sglang_kernel": "0.4.6.post1+cu129",
    "humming_kernels": "0.1.10",
    "nvidia_cutlass_dsl": "4.6.2",
}
EXPECTED_SGLANG_OVERLAY = {
    "runtime_policy_schema": "bridge060_text_runtime_cu129_v10",
    "file_sha256": {
        "python/pyproject.toml": "8abd08396fd80c215f16b268c008cfc117aa52577a9b28cca5a625502e7fc5df",
    },
    "replaced_sglang_dependencies": {
        "cuda-python>=13.0": "cuda-python>=12,<13",
        "flashinfer_python[cu13]==0.6.17": "flashinfer_python[cu12]==0.6.17",
        "humming-kernels[cu13]==0.1.10": "humming-kernels[cu12]==0.1.10",
        "nvidia-cutlass-dsl[cu13]==4.6.2": "nvidia-cutlass-dsl==4.6.2",
    },
    "cu129_runtime_distributions": EXPECTED_CUDA_RUNTIME_VERSIONS,
}
EXPECTED_CU129_CONSTRAINTS = [
    "torch==2.13.0+cu129",
    "torchvision==0.28.0+cu129",
    "torchaudio==2.11.0+cu129",
    "torchcodec==0.15.0+cu129",
    "cuda-python==12.9.7",
    "nvidia-nccl-cu12==2.29.7",
    "nvidia-cudnn-cu12==9.20.0.48",
    "ray==2.55.1",
    "sgl-deep-ep==0.1.1+cu129",
    "sgl-deep-gemm==0.1.5.post3+cu129",
    "sglang-kernel==0.4.6.post1+cu129",
    "sglang-router==0.3.2",
    "anyio==4.14.2",
]
EXPECTED_CUDA_CONTRACT = {
    "toolkit_release": "12.9",
    "wheel_tag": "cu129",
    "pytorch_index": "https://download.pytorch.org/whl/cu129",
    "sglang_index": "https://docs.sglang.ai/whl/cu129/",
    "forbidden_distribution_suffix": "-cu13",
    "observed_forbidden_distributions": [],
}
EXPECTED_TRANSFORMER_ENGINE_BUILD = {
    "nvte_framework": "pytorch",
    "nvte_with_nccl_ep": "0",
    "pytorch_ep_binding_present": False,
    "build_cpath_order": [
        "nvidia_nccl_cu12",
        "nvidia_cudnn_cu12",
        "cuda_toolkit",
    ],
    "inherits_ambient_cpath": False,
    "host_cpp_preprocess_probe": "passed",
    "scope": "dense_qwen_ep1",
}
def _resolve_nccl_header_contract() -> dict[str, Any]:
    distribution_name = "nvidia-nccl-cu12"
    expected_version = "2.29.7"
    observed_version = importlib.metadata.version(distribution_name)
    if observed_version != expected_version:
        raise ValueError(
            f"expected {distribution_name}=={expected_version}, got {observed_version}"
        )
    root = Path(
        importlib.metadata.distribution(distribution_name).locate_file("nvidia/nccl")
    ).resolve()
    environment_prefix = Path(sys.prefix).resolve()
    if not root.is_relative_to(environment_prefix):
        raise ValueError(f"NCCL wheel resolved outside the active environment: {root}")
    include_dir = root / "include"
    header = include_dir / "nccl.h"
    library = root / "lib" / "libnccl.so.2"
    if not header.is_file():
        raise ValueError(f"NCCL wheel header is missing: {header}")
    if not library.is_file():
        raise ValueError(f"NCCL wheel library is missing: {library}")
    header_text = header.read_text()
    header_version: list[int] = []
    for name in ("NCCL_MAJOR", "NCCL_MINOR", "NCCL_PATCH"):
        match = re.search(
            rf"^#define {name}[ \t]+([0-9]+)$", header_text, re.MULTILINE
        )
        if match is None:
            raise ValueError(f"NCCL header is missing version macro {name}: {header}")
        header_version.append(int(match.group(1)))
    if header_version != [2, 29, 7]:
        raise ValueError(f"unexpected NCCL header version macros: {header_version}")
    return {
        "distribution": distribution_name,
        "version": observed_version,
        "include_dir": str(include_dir),
        "header": str(header),
        "header_sha256": hashlib.sha256(header.read_bytes()).hexdigest(),
        "header_version": header_version,
        "library": str(library),
        "injection": "command_scoped_cpath",
        "runtime_loader_override": False,
    }


def _resolve_cudnn_header_contract() -> dict[str, Any]:
    from packaging.version import Version

    distribution_name = "nvidia-cudnn-cu12"
    expected_version = "9.20.0.48"
    observed_version = importlib.metadata.version(distribution_name)
    if observed_version != expected_version:
        raise ValueError(
            f"expected {distribution_name}=={expected_version}, got {observed_version}"
        )
    root = Path(
        importlib.metadata.distribution(distribution_name).locate_file("nvidia/cudnn")
    ).resolve()
    environment_prefix = Path(sys.prefix).resolve()
    if not root.is_relative_to(environment_prefix):
        raise ValueError(f"cuDNN wheel resolved outside the active environment: {root}")
    include_dir = root / "include"
    header = include_dir / "cudnn.h"
    version_header = include_dir / "cudnn_version.h"
    library = root / "lib" / "libcudnn.so.9"
    for required in (header, version_header, library):
        if not required.is_file():
            raise ValueError(f"cuDNN wheel file is missing: {required}")
    version_text = version_header.read_text()
    header_version: list[int] = []
    for name in ("CUDNN_MAJOR", "CUDNN_MINOR", "CUDNN_PATCHLEVEL"):
        match = re.search(
            rf"^[ \t]*#[ \t]*define[ \t]+{name}[ \t]+([0-9]+)\b",
            version_text,
            re.MULTILINE,
        )
        if match is None:
            raise ValueError(
                f"cuDNN header is missing version macro {name}: {version_header}"
            )
        header_version.append(int(match.group(1)))
    if list(Version(observed_version).release)[:3] != header_version:
        raise ValueError(
            "cuDNN wheel/header version mismatch: "
            f"distribution={observed_version} header={header_version}"
        )
    return {
        "distribution": distribution_name,
        "version": observed_version,
        "include_dir": str(include_dir),
        "header": str(header),
        "header_sha256": hashlib.sha256(header.read_bytes()).hexdigest(),
        "version_header": str(version_header),
        "version_header_sha256": hashlib.sha256(version_header.read_bytes()).hexdigest(),
        "header_version": header_version,
        "library": str(library),
        "injection": "command_scoped_cpath",
        "runtime_loader_override": False,
    }


def _resolve_cuda_header_contract() -> dict[str, Any]:
    cuda_home_value = os.environ.get("CUDA_HOME")
    if not cuda_home_value:
        raise ValueError("CUDA_HOME is required to validate CUDA toolkit headers")
    cuda_home = Path(cuda_home_value).resolve()
    candidates = [
        cuda_home / "targets" / f"{platform.machine()}-linux" / "include",
        cuda_home / "include",
    ]
    include_dir = next(
        (
            candidate.resolve()
            for candidate in candidates
            if (candidate / "cuda_runtime_api.h").is_file()
            and (candidate / "cuda.h").is_file()
        ),
        None,
    )
    if include_dir is None:
        raise ValueError(
            f"cuda_runtime_api.h and cuda.h were not found under CUDA_HOME={cuda_home}"
        )
    if not include_dir.is_relative_to(cuda_home):
        raise ValueError(
            f"CUDA toolkit include resolves outside CUDA_HOME: {include_dir}"
        )
    runtime_header = include_dir / "cuda_runtime_api.h"
    version_header = include_dir / "cuda.h"
    version_match = re.search(
        r"^[ \t]*#[ \t]*define[ \t]+CUDA_VERSION[ \t]+([0-9]+)\b",
        version_header.read_text(),
        re.MULTILINE,
    )
    if version_match is None:
        raise ValueError(f"CUDA_VERSION is missing from {version_header}")
    cuda_version = int(version_match.group(1))
    if cuda_version != 12090:
        raise ValueError(f"expected CUDA_VERSION 12090, got {cuda_version}")
    return {
        "cuda_home": str(cuda_home),
        "include_dir": str(include_dir),
        "runtime_header": str(runtime_header),
        "runtime_header_sha256": hashlib.sha256(runtime_header.read_bytes()).hexdigest(),
        "version_header": str(version_header),
        "version_header_sha256": hashlib.sha256(version_header.read_bytes()).hexdigest(),
        "cuda_version": cuda_version,
        "toolkit_release": "12.9",
        "include_policy": "targets_arch_linux_then_root",
        "injection": "command_scoped_cpath",
        "runtime_loader_override": False,
    }


def _load_and_validate_ready_marker(path: Path) -> dict[str, Any]:
    if not path.is_file():
        raise FileNotFoundError(f"environment ready marker is missing: {path}")
    marker = json.loads(path.read_text())
    if marker.get("schema") != "bridge060_preflight_environment_v10":
        raise ValueError(f"unexpected ready-marker schema: {marker.get('schema')!r}")
    if marker.get("status") != "ready_for_bridge060_preflight":
        raise ValueError(f"environment is not ready: {marker.get('status')!r}")
    if marker.get("scope") != "phase1_bridge_lora_preflight_only":
        raise ValueError(f"unexpected ready-marker scope: {marker.get('scope')!r}")
    expected_name = environment_name(os.environ)
    if marker.get("environment_name") != expected_name:
        raise ValueError(
            f"expected environment {expected_name}, got {marker.get('environment_name')!r}"
        )
    if Path(marker["environment_prefix"]).resolve() != Path(sys.prefix).resolve():
        raise ValueError(
            "preflight Python does not belong to the environment recorded by the ready marker: "
            f"python={sys.prefix} marker={marker['environment_prefix']}"
        )
    expected_ray_executable = (Path(sys.prefix) / "bin" / "ray").resolve()
    if marker.get("executables") != {"ray": str(expected_ray_executable)}:
        raise ValueError(
            "ready-marker Ray executable mismatch: "
            f"expected={expected_ray_executable} got={marker.get('executables')!r}"
        )
    if marker.get("commits") != EXPECTED_COMMITS:
        raise ValueError(
            f"ready-marker commit mismatch: expected={EXPECTED_COMMITS} got={marker.get('commits')}"
        )
    overlay = marker.get("approved_overlay", {})
    for key, expected in EXPECTED_OVERLAY.items():
        if overlay.get(key) != expected:
            raise ValueError(
                f"ready-marker overlay mismatch for {key}: "
                f"expected={expected!r} got={overlay.get(key)!r}"
            )
    sglang_overlay = marker.get("approved_sglang_overlay", {})
    for key, expected in EXPECTED_SGLANG_OVERLAY.items():
        if sglang_overlay.get(key) != expected:
            raise ValueError(
                f"ready-marker SGLang overlay mismatch for {key}: "
                f"expected={expected!r} got={sglang_overlay.get(key)!r}"
            )
    cuda_contract = marker.get("cuda_contract", {})
    for key, expected in EXPECTED_CUDA_CONTRACT.items():
        if cuda_contract.get(key) != expected:
            raise ValueError(
                f"ready-marker CUDA contract mismatch for {key}: "
                f"expected={expected!r} got={cuda_contract.get(key)!r}"
            )
    if marker.get("transformer_engine_build") != EXPECTED_TRANSFORMER_ENGINE_BUILD:
        raise ValueError(
            "ready-marker Transformer Engine build mismatch: "
            f"expected={EXPECTED_TRANSFORMER_ENGINE_BUILD!r} "
            f"got={marker.get('transformer_engine_build')!r}"
        )
    expected_nccl_header_contract = _resolve_nccl_header_contract()
    if marker.get("nccl_header_contract") != expected_nccl_header_contract:
        raise ValueError(
            "ready-marker NCCL header contract mismatch: "
            f"expected={expected_nccl_header_contract!r} "
            f"got={marker.get('nccl_header_contract')!r}"
        )
    expected_cudnn_header_contract = _resolve_cudnn_header_contract()
    if marker.get("cudnn_header_contract") != expected_cudnn_header_contract:
        raise ValueError(
            "ready-marker cuDNN header contract mismatch: "
            f"expected={expected_cudnn_header_contract!r} "
            f"got={marker.get('cudnn_header_contract')!r}"
        )
    expected_cuda_header_contract = _resolve_cuda_header_contract()
    if marker.get("cuda_header_contract") != expected_cuda_header_contract:
        raise ValueError(
            "ready-marker CUDA header contract mismatch: "
            f"expected={expected_cuda_header_contract!r} "
            f"got={marker.get('cuda_header_contract')!r}"
        )

    bridge_root = Path(marker["bridge_root"]).resolve()
    sglang_root = Path(marker["sglang_root"]).resolve()
    mcore_root = bridge_root / "3rdparty" / "Megatron-LM"

    def git_output(root: Path, *args: str) -> str:
        return subprocess.check_output(
            ["git", "-C", str(root), *args],
            text=True,
        ).strip()

    observed_revisions = {
        "megatron_bridge": git_output(bridge_root, "rev-parse", "HEAD"),
        "megatron_core": git_output(mcore_root, "rev-parse", "HEAD"),
        "sglang": git_output(sglang_root, "rev-parse", "HEAD"),
    }
    for name, observed in observed_revisions.items():
        expected = EXPECTED_COMMITS[name]
        if observed != expected:
            raise ValueError(f"{name} checkout moved: expected={expected} observed={observed}")
    bridge_status = git_output(bridge_root, "status", "--porcelain")
    if [line.lstrip() for line in bridge_status.splitlines()] != [
        "M pyproject.toml",
        "M uv.lock",
    ]:
        raise ValueError(f"unexpected Bridge checkout status: {bridge_status!r}")
    for name, root in (("megatron_core", mcore_root),):
        status = git_output(root, "status", "--porcelain")
        if status:
            raise ValueError(f"{name} checkout is dirty: {status!r}")
    sglang_status = git_output(sglang_root, "status", "--porcelain")
    if [line.lstrip() for line in sglang_status.splitlines()] != [
        "M python/pyproject.toml",
    ]:
        raise ValueError(f"unexpected SGLang checkout status: {sglang_status!r}")
    overlay_patch = Path(overlay.get("patch", ""))
    if not overlay_patch.is_file():
        raise ValueError(f"approved overlay patch is missing: {overlay_patch}")
    overlay_patch_digest = hashlib.sha256(overlay_patch.read_bytes()).hexdigest()
    if overlay_patch_digest != overlay.get("patch_sha256"):
        raise ValueError(
            "approved overlay patch digest mismatch: "
            f"expected={overlay.get('patch_sha256')} observed={overlay_patch_digest}"
        )
    observed_file_sha256 = {
        name: hashlib.sha256((bridge_root / name).read_bytes()).hexdigest()
        for name in ("pyproject.toml", "uv.lock")
    }
    if observed_file_sha256 != EXPECTED_OVERLAY["file_sha256"]:
        raise ValueError(
            "Bridge checkout no longer matches the reviewed overlay contents: "
            f"expected={EXPECTED_OVERLAY['file_sha256']} "
            f"observed={observed_file_sha256}"
        )
    sglang_overlay_patch = Path(sglang_overlay.get("patch", ""))
    if not sglang_overlay_patch.is_file():
        raise ValueError(f"approved SGLang overlay patch is missing: {sglang_overlay_patch}")
    sglang_overlay_patch_digest = hashlib.sha256(
        sglang_overlay_patch.read_bytes()
    ).hexdigest()
    if sglang_overlay_patch_digest != sglang_overlay.get("patch_sha256"):
        raise ValueError(
            "approved SGLang overlay patch digest mismatch: "
            f"expected={sglang_overlay.get('patch_sha256')} "
            f"observed={sglang_overlay_patch_digest}"
        )
    observed_sglang_file_sha256 = {
        "python/pyproject.toml": hashlib.sha256(
            (sglang_root / "python" / "pyproject.toml").read_bytes()
        ).hexdigest(),
    }
    if observed_sglang_file_sha256 != EXPECTED_SGLANG_OVERLAY["file_sha256"]:
        raise ValueError(
            "SGLang checkout no longer matches the reviewed cu129 overlay: "
            f"expected={EXPECTED_SGLANG_OVERLAY['file_sha256']} "
            f"observed={observed_sglang_file_sha256}"
        )
    constraints_path = Path(cuda_contract.get("constraints", ""))
    if not constraints_path.is_file():
        raise ValueError(f"cu129 constraints file is missing: {constraints_path}")
    if constraints_path.read_text().splitlines() != EXPECTED_CU129_CONSTRAINTS:
        raise ValueError("cu129 constraints content no longer matches the reviewed policy")
    constraints_digest = hashlib.sha256(constraints_path.read_bytes()).hexdigest()
    if constraints_digest != cuda_contract.get("constraints_sha256"):
        raise ValueError(
            "cu129 constraints digest mismatch: "
            f"expected={cuda_contract.get('constraints_sha256')} "
            f"observed={constraints_digest}"
        )
    from packaging.version import Version

    if Version(marker.get("versions", {}).get("megatron_bridge", "0")).base_version != "0.6.0":
        raise ValueError("ready marker does not attest Megatron Bridge base version 0.6.0")
    if marker.get("versions", {}).get("flashinfer_python") != "0.6.17":
        raise ValueError("ready marker does not attest the SGLang-owned FlashInfer 0.6.17")
    resolved = marker.get("resolved_environment", {})
    manifest_path = Path(resolved.get("manifest", ""))
    if not manifest_path.is_file():
        raise ValueError(f"resolved environment manifest is missing: {manifest_path}")
    observed_digest = hashlib.sha256(manifest_path.read_bytes()).hexdigest()
    if observed_digest != resolved.get("sha256"):
        raise ValueError(
            "resolved environment manifest digest mismatch: "
            f"expected={resolved.get('sha256')} observed={observed_digest}"
        )
    return marker


def _optional_distribution_version(name: str) -> str | None:
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return None


def _validate_tms_environment(marker: dict[str, Any]) -> dict[str, Any]:
    expected = marker.get("torch_memory_saver")
    if not expected:
        raise ValueError("ready marker is missing the TMS native record")
    from slime.utils.bridge060_native import inspect_tms_installation

    observed = inspect_tms_installation()
    if observed != expected:
        raise ValueError("TMS package/native libraries drifted from the environment marker")
    return observed


def _validate_apex_environment(marker: dict[str, Any]) -> dict[str, Any]:
    if not marker.get("apex"):
        raise ValueError("ready marker is missing the Apex native record")
    from slime.utils.bridge060_native import inspect_apex_installation

    observed = inspect_apex_installation()
    if observed != marker["apex"]:
        raise ValueError("Apex native libraries drifted from the environment marker")
    return observed


def _validate_installed_environment(marker: dict[str, Any]) -> dict[str, Any]:
    """Re-attest the live environment instead of trusting the setup snapshot."""
    import megatron.core
    import ray
    import datasets
    import sglang_router
    import torch
    import transformer_engine.pytorch as transformer_engine_pytorch
    import transformer_engine_torch
    import transformers
    import wandb
    from megatron.bridge import AutoBridge
    from megatron.bridge.peft.lora import LoRA
    from modelopt.torch.quantization.utils import is_quantized
    from packaging.utils import canonicalize_name
    from packaging.version import Version
    from sglang.srt.models.qwen3_5_text import Qwen3_5ForCausalLM

    if sys.version_info[:2] != (3, 12):
        raise ValueError(f"expected Python 3.12, got {sys.version}")

    observed_versions = {
        "python": ".".join(map(str, sys.version_info[:3])),
        "torch": torch.__version__,
        "torch_cuda": torch.version.cuda,
        "torchvision": importlib.metadata.version("torchvision"),
        "torchaudio": importlib.metadata.version("torchaudio"),
        "torchcodec": importlib.metadata.version("torchcodec"),
        "cuda_python": importlib.metadata.version("cuda-python"),
        "nvidia_nccl_cu12": importlib.metadata.version("nvidia-nccl-cu12"),
        "nvidia_cudnn_cu12": importlib.metadata.version("nvidia-cudnn-cu12"),
        "sgl_deep_ep": importlib.metadata.version("sgl-deep-ep"),
        "sgl_deep_gemm": importlib.metadata.version("sgl-deep-gemm"),
        "sglang_kernel": importlib.metadata.version("sglang-kernel"),
        "humming_kernels": importlib.metadata.version("humming-kernels"),
        "nvidia_cutlass_dsl": importlib.metadata.version("nvidia-cutlass-dsl"),
        "transformers": transformers.__version__,
        "megatron_bridge": importlib.metadata.version("megatron-bridge"),
        "megatron_core": importlib.metadata.version("megatron-core"),
        "sglang": importlib.metadata.version("sglang"),
        "flashinfer_python": importlib.metadata.version("flashinfer-python"),
        "flashinfer_cubin": _optional_distribution_version("flashinfer-cubin"),
        "transformer_engine": importlib.metadata.version("transformer-engine"),
        "nvidia_modelopt": importlib.metadata.version("nvidia-modelopt"),
        "nvidia_ml_py": importlib.metadata.version("nvidia-ml-py"),
        "pulp": importlib.metadata.version("pulp"),
        "anyio": importlib.metadata.version("anyio"),
        "ray": importlib.metadata.version("ray"),
        "sglang_router": importlib.metadata.version("sglang-router"),
        "datasets": importlib.metadata.version("datasets"),
        "wandb": importlib.metadata.version("wandb"),
    }
    if observed_versions != marker.get("versions"):
        raise ValueError(
            "installed distribution versions drifted from the ready marker: "
            f"expected={marker.get('versions')} observed={observed_versions}"
        )
    observed_cuda_runtime_versions = {
        key: observed_versions[key] for key in EXPECTED_CUDA_RUNTIME_VERSIONS
    }
    if observed_cuda_runtime_versions != EXPECTED_CUDA_RUNTIME_VERSIONS:
        raise ValueError(
            "installed cu129 runtime mismatch: "
            f"expected={EXPECTED_CUDA_RUNTIME_VERSIONS} "
            f"observed={observed_cuda_runtime_versions}"
        )
    if observed_versions["torch"] != "2.13.0+cu129":
        raise ValueError(
            f"expected torch 2.13.0+cu129, got {observed_versions['torch']}"
        )
    if observed_versions["torch_cuda"] != "12.9":
        raise ValueError(
            f"expected CUDA 12.9 torch, got {observed_versions['torch_cuda']}"
        )
    if hasattr(transformer_engine_torch, "ep_initialize"):
        raise ValueError("Transformer Engine exposes out-of-scope NCCL-EP bindings")
    observed_nccl_header_contract = _resolve_nccl_header_contract()
    if observed_nccl_header_contract != marker.get("nccl_header_contract"):
        raise ValueError(
            "live NCCL header contract drifted from the ready marker: "
            f"marker={marker.get('nccl_header_contract')!r} "
            f"observed={observed_nccl_header_contract!r}"
        )
    observed_cudnn_header_contract = _resolve_cudnn_header_contract()
    if observed_cudnn_header_contract != marker.get("cudnn_header_contract"):
        raise ValueError(
            "live cuDNN header contract drifted from the ready marker: "
            f"marker={marker.get('cudnn_header_contract')!r} "
            f"observed={observed_cudnn_header_contract!r}"
        )
    observed_cuda_header_contract = _resolve_cuda_header_contract()
    if observed_cuda_header_contract != marker.get("cuda_header_contract"):
        raise ValueError(
            "live CUDA header contract drifted from the ready marker: "
            f"marker={marker.get('cuda_header_contract')!r} "
            f"observed={observed_cuda_header_contract!r}"
        )
    if observed_versions["transformers"] != "5.12.1":
        raise ValueError(
            f"expected transformers 5.12.1, got {observed_versions['transformers']}"
        )
    if Version(str(observed_versions["megatron_bridge"])).base_version != "0.6.0":
        raise ValueError(
            f"expected Megatron Bridge 0.6.0, got {observed_versions['megatron_bridge']}"
        )
    if Version(str(observed_versions["megatron_core"])).base_version != "0.19.0":
        raise ValueError(
            f"expected Megatron Core 0.19.0, got {observed_versions['megatron_core']}"
        )
    if observed_versions["flashinfer_python"] != "0.6.17":
        raise ValueError(
            "expected SGLang-owned FlashInfer 0.6.17, got "
            f"{observed_versions['flashinfer_python']}"
        )
    if observed_versions["transformer_engine"] != "2.17.1+4329ff84":
        raise ValueError(
            "expected Transformer Engine 2.17.1+4329ff84, got "
            f"{observed_versions['transformer_engine']}"
        )
    if observed_versions["nvidia_modelopt"] != "0.46.0rc1":
        raise ValueError(
            "expected NVIDIA ModelOpt 0.46.0rc1, got "
            f"{observed_versions['nvidia_modelopt']}"
        )
    if observed_versions["nvidia_ml_py"] != "13.610.43":
        raise ValueError(
            "expected nvidia-ml-py 13.610.43, got "
            f"{observed_versions['nvidia_ml_py']}"
        )
    if observed_versions["pulp"] != "3.3.2":
        raise ValueError(f"expected PuLP 3.3.2, got {observed_versions['pulp']}")
    if observed_versions["anyio"] != "4.14.2":
        raise ValueError(f"expected AnyIO 4.14.2, got {observed_versions['anyio']}")
    if observed_versions["ray"] != "2.55.1":
        raise ValueError(f"expected Ray 2.55.1, got {observed_versions['ray']}")
    if observed_versions["sglang_router"] != "0.3.2":
        raise ValueError(
            "expected SGLang Router 0.3.2, got "
            f"{observed_versions['sglang_router']}"
        )
    ray_executable_raw = shutil.which("ray")
    if ray_executable_raw is None:
        raise ValueError("Ray CLI is missing from the activated environment")
    ray_executable = Path(ray_executable_raw).resolve()
    expected_ray_executable = (Path(sys.prefix) / "bin" / "ray").resolve()
    if ray_executable != expected_ray_executable:
        raise ValueError(
            "Ray CLI resolved outside the target environment: "
            f"expected={expected_ray_executable} observed={ray_executable}"
        )
    if marker.get("executables") != {"ray": str(ray_executable)}:
        raise ValueError(
            "live Ray CLI drifted from the ready marker: "
            f"marker={marker.get('executables')!r} observed={ray_executable}"
        )

    unexpected_installed = {
        name: version
        for name in EXPECTED_OVERLAY["excluded_runtime_distributions"]
        if (version := _optional_distribution_version(name)) is not None
    }
    if unexpected_installed:
        raise ValueError(
            f"excluded phase-1 distributions are installed: {unexpected_installed}"
        )
    cu13_distributions = sorted(
        f"{distribution.metadata.get('Name')}=={distribution.version}"
        for distribution in importlib.metadata.distributions()
        if canonicalize_name(distribution.metadata.get("Name", "")).endswith("-cu13")
    )
    if cu13_distributions:
        raise ValueError(f"CUDA 13 distributions remain installed: {cu13_distributions}")

    observed_origins = {
        "megatron_bridge": str(Path(inspect.getfile(AutoBridge)).resolve()),
        "megatron_core": str(Path(inspect.getfile(megatron.core)).resolve()),
        "sglang_qwen35": str(Path(inspect.getfile(Qwen3_5ForCausalLM)).resolve()),
        "ray": str(Path(inspect.getfile(ray)).resolve()),
        "datasets": str(Path(inspect.getfile(datasets)).resolve()),
        "sglang_router": str(Path(inspect.getfile(sglang_router)).resolve()),
        "wandb": str(Path(inspect.getfile(wandb)).resolve()),
    }
    expected_origins = marker.get("module_origins")
    if observed_origins != expected_origins:
        raise ValueError(
            "live module origins drifted from the ready marker: "
            f"expected={expected_origins} observed={observed_origins}"
        )
    assert (
        AutoBridge is not None
        and LoRA is not None
        and Qwen3_5ForCausalLM is not None
        and transformer_engine_pytorch is not None
        and is_quantized is not None
    )

    uv_bin = Path(sys.prefix) / "bin" / "uv"
    if not uv_bin.is_file():
        raise FileNotFoundError(f"environment uv executable is missing: {uv_bin}")
    subprocess.run(
        [str(uv_bin), "pip", "check", "--python", sys.executable],
        check=True,
        text=True,
    )
    observed_freeze = subprocess.check_output(
        [
            str(uv_bin),
            "pip",
            "freeze",
            "--python",
            sys.executable,
            "--exclude-editable",
            "--strict",
        ],
        text=True,
    ).splitlines()
    manifest_path = Path(marker["resolved_environment"]["manifest"])
    expected_freeze = [
        line
        for line in manifest_path.read_text().splitlines()
        if line and not line.startswith("#")
    ]
    if observed_freeze != expected_freeze:
        expected_only = sorted(set(expected_freeze) - set(observed_freeze))
        observed_only = sorted(set(observed_freeze) - set(expected_freeze))
        raise ValueError(
            "installed environment no longer matches the resolved manifest: "
            f"missing={expected_only[:10]} unexpected={observed_only[:10]}"
        )

    tms_contract = _validate_tms_environment(marker)
    apex_contract = _validate_apex_environment(marker)
    return {
        "versions": observed_versions,
        "module_origins": observed_origins,
        "nccl_header_contract": observed_nccl_header_contract,
        "cudnn_header_contract": observed_cudnn_header_contract,
        "cuda_header_contract": observed_cuda_header_contract,
        "resolved_manifest_sha256": hashlib.sha256(manifest_path.read_bytes()).hexdigest(),
        "pip_check": "passed",
        "freeze_entry_count": len(observed_freeze),
        "torch_memory_saver": tms_contract,
        "apex": apex_contract,
    }
