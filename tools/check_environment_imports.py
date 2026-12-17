"""CPU-only import acceptance; this does not execute a model or GPU kernel."""
import argparse
from importlib import import_module, metadata
from contextlib import redirect_stdout
import json
import os
from pathlib import Path
import sys
import time

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from slime.utils.discovery_site import site_paths


def check_imports():
    paths = site_paths(os.environ)
    roots = [Path(sys.prefix).resolve(), Path(paths["DEPS_ROOT"]).resolve()]
    started = time.monotonic()
    modules = ["torch", "apex_C", "amp_C", "fused_layer_norm_cuda",
               "fused_weight_gradient_mlp_cuda", "transformer_engine.pytorch",
               "transformer_engine_torch", "sglang", "torch_memory_saver",
               "megatron.core", "megatron.bridge", "sglang.srt.models.qwen3_5_text"]
    loaded = {}
    # Some dependencies configure log handlers on stdout during import.
    # Keep their diagnostics out of the JSON result stream.
    with redirect_stdout(sys.stderr):
        for name in modules:
            module = import_module(name)
            origin = getattr(module, "__file__", None)
            locations = [origin] if origin else list(getattr(module, "__path__", []))
            if not locations or any(not any(Path(p).resolve().is_relative_to(root) for root in roots)
                                    for p in locations):
                raise RuntimeError(f"unexpected import location for {name}: {locations}")
            loaded[name] = origin or locations
            print(f"CPU_IMPORT_PASS {name}", file=sys.stderr, flush=True)
    torch = sys.modules["torch"]
    expected = ("2.13.0+cu129", "12.9")
    actual = (torch.__version__, torch.version.cuda)
    if actual != expected:
        raise RuntimeError(f"expected Torch/CUDA {expected}, found {actual}")
    return {"status": "cpu_imports_pass", "environment": paths["SLIME_ENV_NAME"], "modules": loaded,
            "sglang": metadata.version("sglang"), "torch": torch.__version__,
            "cuda": torch.version.cuda, "elapsed_seconds": round(time.monotonic() - started, 2),
            "gpu_execution_tested": False}


def check_ready_environment(marker_path):
    # Use the same header, patch, native-library and freeze checks as model startup.
    from slime.utils import bridge060_environment as runtime

    deps = Path(site_paths(os.environ)["DEPS_ROOT"]).resolve()
    if marker_path.is_symlink() or marker_path.resolve().parent != deps:
        raise ValueError("ready marker must be a regular file in DEPS_ROOT")
    marker = runtime._load_and_validate_ready_marker(marker_path)
    for name, path in {
        "dependencies_root": deps, "bridge_root": deps / "Megatron-Bridge", "sglang_root": deps / "sglang",
    }.items():
        if Path(marker[name]).resolve() != path:
            raise ValueError(f"unexpected {name} in ready marker")
    bound = {
        "bridge-text-runtime-overlay.patch": marker["approved_overlay"]["patch"],
        "sglang-cu129-runtime-overlay.patch": marker["approved_sglang_overlay"]["patch"],
        "cu129-runtime-constraints.txt": marker["cuda_contract"]["constraints"],
        "resolved-environment.txt": marker["resolved_environment"]["manifest"],
    }
    for name, path in bound.items():
        if Path(path).resolve() != deps / name:
            raise ValueError(f"unexpected location for {name} in ready marker")
    with redirect_stdout(sys.stderr):
        runtime._validate_installed_environment(marker)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    default_marker = Path(site_paths(os.environ)["DEPS_ROOT"]) / "preflight-environment-ready.json"
    parser.add_argument("--ready-marker", type=Path, default=default_marker)
    args = parser.parse_args()
    result = check_imports()
    check_ready_environment(args.ready_marker)
    result["training_preflight"] = "pass"
    print(json.dumps(result, indent=2, sort_keys=True))
