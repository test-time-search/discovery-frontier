"""Check installed Ray thread controls without starting a cluster or loading CUDA.

The common keys below exist in Ray 2.49 and 2.55.1. Native gRPC instead
reads its CPU-count hint directly from the environment, through Ray's patch:
https://github.com/ray-project/ray/pull/54988
https://github.com/ray-project/ray/pull/58771

This diagnostic is deliberately non-fatal: unsupported installed builds are
reported, not turned into another model preflight failure. It checks configuration
recognition, not the resulting live thread count or freedom from resource limits.
"""

import argparse
import json
import os
import subprocess
import sys
from collections.abc import Mapping


CONFIG_KEYS = (
    "num_server_call_thread",
    "gcs_server_rpc_server_thread_num",
    "gcs_server_rpc_client_thread_num",
    "object_manager_rpc_threads_num",
    "worker_num_grpc_internal_threads",
)
GRPC_ENV_KEY = "RAY_num_grpc_internal_threads"

# RayConfig rejects unknown keys with a native fatal error, so validate in a
# short-lived child with coredumps disabled rather than the launcher process.
_CHECK_CODE = """
import json
import mmap
import pathlib
import resource
import sys
resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
import ray
from ray import _raylet
ray._config.initialize(sys.argv[1].encode())
root = pathlib.Path(ray.__file__).parent
binaries = {
    "core_worker": pathlib.Path(_raylet.__file__),
    "raylet": root / "core/src/ray/raylet/raylet",
    "gcs_server": root / "core/src/ray/gcs/gcs_server",
}
markers = {}
for name, path in binaries.items():
    try:
        with path.open("rb") as f, mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ) as data:
            markers[name] = data.find(b"RAY_num_grpc_internal_threads\\0") >= 0
    except (OSError, ValueError):
        markers[name] = None
print(json.dumps({
    "ray_version": ray.__version__,
    "ray_initialized": ray.is_initialized(),
    "config_keys_accepted": True,
    "grpc_env_binary_markers": markers,
}, sort_keys=True))
"""


def check_thread_controls(environ: Mapping[str, str] | None = None) -> dict:
    """Report only whitelisted settings; never echo arbitrary native stderr."""
    environ = dict(os.environ if environ is None else environ)
    names = tuple(f"RAY_{key}" for key in CONFIG_KEYS) + (GRPC_ENV_KEY,)
    values = {}
    invalid = []
    for name in names:
        raw = environ.get(name, "")
        if not raw.isascii() or not raw.isdecimal() or int(raw) <= 0:
            invalid.append(name)
        else:
            values[name] = int(raw)
    report = {"event": "ray_thread_controls", "settings": values}
    if invalid:
        return {**report, "status": "warning", "invalid_or_missing": invalid}
    config = {key: values[f"RAY_{key}"] for key in CONFIG_KEYS}
    try:
        process = subprocess.run(
            [sys.executable, "-c", _CHECK_CODE, json.dumps(config)],
            env=environ,
            capture_output=True,
            text=True,
            timeout=20,
            check=False,
        )
    except (OSError, subprocess.TimeoutExpired) as exc:
        return {**report, "status": "warning", "check_error": type(exc).__name__}
    if process.returncode:
        return {**report, "status": "warning", "check_exit_code": process.returncode}
    try:
        checked = json.loads(process.stdout.strip().splitlines()[-1])
    except (IndexError, ValueError):
        return {**report, "status": "warning", "check_error": "invalid_check_output"}
    # Marker presence corroborates build support; it is not a measurement of
    # active gRPC threads. Live resource snapshots provide the separate evidence.
    markers = checked.get("grpc_env_binary_markers", {})
    supported = checked.get("config_keys_accepted") is True and all(
        markers.get(name) is True for name in ("core_worker", "raylet", "gcs_server")
    ) and checked.get("ray_initialized") is False
    return {**report, **checked, "status": "checked" if supported else "warning"}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", required=True)
    parser.parse_args()
    print("[ray-thread-controls] " + json.dumps(check_thread_controls(), sort_keys=True))


if __name__ == "__main__":
    main()
