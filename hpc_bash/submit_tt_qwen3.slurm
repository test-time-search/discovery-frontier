#!/bin/bash
# Formal Qwen3-8B entrypoint; its model profile uses the locked Bridge runtime.
#SBATCH -J TT-Q3B060
#SBATCH -N 1
#SBATCH --ntasks-per-node=1
#SBATCH --gpus-per-node=8
#SBATCH --cpus-per-task=224
#SBATCH --exclusive
#SBATCH -t 48:00:00
#SBATCH -o logs/tt_qwen3_bridge060_%j.out
#SBATCH -e logs/tt_qwen3_bridge060_%j.err

set -Eeuo pipefail
if [ "$#" -ne 2 ] || [ "$1" != "--payload" ] || [[ "$2" != /* ]] || [ ! -f "$2" ]; then
  echo "Usage: sbatch [options] $0 --payload ABSOLUTE_PATH" >&2
  exit 2
fi
PAYLOAD_PATH="$2"
# sbatch --chdir does not change SLURM_SUBMIT_DIR. The payload names the
# checkout even when this wrapper is a Slurm-spooled copy submitted from home.
PROJECT_DIR="$(python3 - "$PAYLOAD_PATH" <<'PY'
import json
from pathlib import Path
import sys

with open(sys.argv[1]) as handle:
    payload = json.load(handle)
if payload["model"]["model_id"] != "qwen3_8b":
    sys.exit("ERROR: the Qwen3-8B submit wrapper rejects other models.")
if payload["base_job_env"].get("TT_BRIDGE060_RUNTIME") != "1":
    sys.exit("ERROR: legacy Qwen3 runtime payloads are retired; resolve a new Bridge 0.6.0 payload.")
root = payload.get("repo_root_realpath")
if not isinstance(root, str) or not Path(root).is_absolute() or any(c in root for c in "\0\r\n"):
    sys.exit("ERROR: payload repo_root_realpath must be an absolute directory")
root = Path(root).resolve()
if not (root / "hpc_bash/submit_tt.slurm").is_file():
    sys.exit(f"ERROR: payload checkout is missing the common wrapper: {root}")
print(root)
PY
)"
source "${PROJECT_DIR}/scripts/config/site_env.sh"
export TT_BRIDGE060_SUBMIT_SHIM=1
if [ ! -f "$DEPS_ROOT/preflight-environment-ready.json" ] || [ ! -d "$DEPS_ROOT/Megatron-Bridge/3rdparty/Megatron-LM" ]; then
  echo "ERROR: locked Bridge 0.6 environment is not ready: $DEPS_ROOT" >&2
  exit 2
fi
exec 9>"$DEPS_ROOT/environment.lock"
flock -s -n 9 || { echo "ERROR: environment setup is active" >&2; exit 2; }
exec bash "$PROJECT_DIR/hpc_bash/submit_tt.slurm" --payload "$PAYLOAD_PATH"
