#!/bin/bash
# Qwen3.8-27B environment shim; the maintained submit path remains authoritative.

#SBATCH -J TT-qwen38
#SBATCH -N 1
#SBATCH --ntasks-per-node=1
#SBATCH --gpus-per-node=8
#SBATCH --cpus-per-task=224
#SBATCH --exclusive
#SBATCH -t 48:00:00
#SBATCH -o logs/tt_qwen38_%j.out
#SBATCH -e logs/tt_qwen38_%j.err

set -Eeuo pipefail

usage() {
  echo "Usage: sbatch [SBATCH_OPTIONS] $0 --payload ABSOLUTE_PATH" >&2
  echo "   or: sbatch --dependency=afterok:JOB_ID [SBATCH_OPTIONS] $0 --resume-run-dir ABSOLUTE_RUN_DIR [--checkpoint ROLLOUT_ID] [--checkpoint-stop-after COMPLETED_ROLLOUTS]" >&2
  exit 2
}

PAYLOAD_PATH=""
RESUME_ARGS=()
case "${1:-}" in
  --payload)
    [ "$#" -eq 2 ] && [ -n "$2" ] || usage
    PAYLOAD_PATH="$2"
    ;;
  --resume-run-dir)
    [ "$#" -ge 2 ] && [[ "$2" = /* ]] || usage
    if [ -z "${SLURM_JOB_ID:-}" ]; then
      echo "ERROR: deferred resume must run inside a Slurm allocation; submit with sbatch." >&2
      exit 2
    fi
    RESUME_ARGS=(--run-dir "$2")
    shift 2
    CHECKPOINT_SEEN=0
    STOP_SEEN=0
    while [ "$#" -gt 0 ]; do
      [ "$#" -ge 2 ] && [[ "$2" =~ ^[0-9]+$ ]] || usage
      case "$1" in
        --checkpoint)
          [ "$CHECKPOINT_SEEN" -eq 0 ] || usage
          CHECKPOINT_SEEN=1
          ;;
        --checkpoint-stop-after)
          [ "$STOP_SEEN" -eq 0 ] || usage
          STOP_SEEN=1
          ;;
        *) usage ;;
      esac
      RESUME_ARGS+=("$1" "$2")
      shift 2
    done
    ;;
  *) usage ;;
esac

validate_payload() {
  if [[ "${PAYLOAD_PATH}" != /* ]] || [ ! -f "${PAYLOAD_PATH}" ]; then
    echo "ERROR: Qwen3.8 payload must be an existing absolute path: ${PAYLOAD_PATH}" >&2
    exit 2
  fi
  "$1" - "${PAYLOAD_PATH}" <<'PY'
import json
from pathlib import Path
import sys

with open(sys.argv[1]) as handle:
    payload = json.load(handle)
if payload["model"]["model_id"] != "qwen38_27b":
    sys.exit("ERROR: Qwen3.8 submit wrapper rejects this model_id")
root = payload.get("repo_root_realpath")
if not isinstance(root, str) or not Path(root).is_absolute() or any(c in root for c in "\0\r\n"):
    sys.exit("ERROR: payload repo_root_realpath must be an absolute directory")
root = Path(root).resolve()
if not (root / "hpc_bash/submit_tt.slurm").is_file():
    sys.exit(f"ERROR: payload checkout is missing the common wrapper: {root}")
print(root)
PY
}

# Preserve early admission of existing payloads, before environment bootstrap.
if [ -n "${PAYLOAD_PATH}" ]; then
  PROJECT_DIR="$(validate_payload python3)"
else
  # Slurm enters --chdir before starting the deferred resume.
  PROJECT_DIR="${PROJECT_DIR:-$PWD}"
  if [[ ! -f "${PROJECT_DIR}/tools/tt_launch/__main__.py" ]]; then
    echo "ERROR: submit with --chdir pointing to the repository root" >&2
    exit 2
  fi
  PROJECT_DIR="$(readlink -f "${PROJECT_DIR}")"
fi

source "${PROJECT_DIR}/scripts/config/site_env.sh"
export TT_QWEN38_SUBMIT_SHIM=1
BRIDGE_MEGATRON_DIR="${DEPS_ROOT}/Megatron-Bridge/3rdparty/Megatron-LM"
if [ ! -f "${DEPS_ROOT}/preflight-environment-ready.json" ] || [ ! -d "${BRIDGE_MEGATRON_DIR}" ]; then
  echo "ERROR: validated Bridge 0.6.0 environment is unavailable under ${DEPS_ROOT}" >&2
  exit 2
fi
if ! command -v flock >/dev/null 2>&1; then
  echo "ERROR: flock is required to protect the shared Bridge environment." >&2
  exit 2
fi
if [ -f "${DEPS_ROOT}/environment.lock" ]; then
  # A shared flock needs no writable descriptor. Do not touch or truncate an
  # existing environment lock merely to run a validated read-only experiment.
  exec 9<"${DEPS_ROOT}/environment.lock"
else
  exec 9>"${DEPS_ROOT}/environment.lock"
fi
if ! flock -s -n 9; then
  echo "ERROR: Bridge 0.6.0 environment setup is currently active." >&2
  exit 2
fi

if [ "${#RESUME_ARGS[@]}" -gt 0 ]; then
  # This body runs after Slurm releases the dependency, never at sbatch time.
  # Use the existing Bridge Python: a batch shell's python3 may lack PyYAML.
  RESUME_PYTHON="${MAMBA_ROOT_PREFIX}/envs/${SLIME_ENV_NAME}/bin/python"
  if [ ! -x "${RESUME_PYTHON}" ]; then
    echo "ERROR: validated Bridge Python is unavailable: ${RESUME_PYTHON}" >&2
    exit 2
  fi
  cd "${PROJECT_DIR}"
  if ! PAYLOAD_PATH="$(PYTHONNOUSERSITE=1 PYTHONPATH="${PROJECT_DIR}:${PROJECT_DIR}/openevolve_adapted" \
    "${RESUME_PYTHON}" -m tools.tt_launch resume "${RESUME_ARGS[@]}")"; then
    echo "ERROR: deferred checkpoint resolution failed; no training was started." >&2
    exit 2
  fi
  PROJECT_DIR="$(validate_payload "${RESUME_PYTHON}")"
  printf 'TT_RESUME_PAYLOAD=%s\n' "${PAYLOAD_PATH}"
fi

exec bash "${PROJECT_DIR}/hpc_bash/submit_tt.slurm" --payload "${PAYLOAD_PATH}"
