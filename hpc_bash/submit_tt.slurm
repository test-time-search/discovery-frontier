#!/bin/bash
# =========================
# Slurm job resource request
# Reference node with 8 H200 GPUs, 1128G memory and 224 CPUs
# =========================
#SBATCH -J TT
#SBATCH -N 1
#SBATCH --ntasks-per-node=1
#SBATCH --gpus-per-node=8
#SBATCH --cpus-per-task=224
#SBATCH --exclusive
#SBATCH -t 48:00:00
#SBATCH -o logs/tt_submit_%j.out
#SBATCH -e logs/tt_submit_%j.err

# =========================
# Shell safety / debug mode
# =========================
set -Eeuo pipefail
set -x
trap 'echo "[ERROR] line=$LINENO cmd=$BASH_COMMAND exit=$?" >&2' ERR

if [ "$#" -ne 2 ] || [ "$1" != "--payload" ] || [ -z "$2" ]; then
  echo "Usage: sbatch [SBATCH_OPTIONS] hpc_bash/submit_tt.slurm --payload ABSOLUTE_PATH" >&2
  exit 2
fi
PAYLOAD_PATH="$2"
if [[ "$PAYLOAD_PATH" != /* ]]; then
  echo "ERROR: --payload must be an absolute path: $PAYLOAD_PATH" >&2
  exit 2
fi
if [ ! -f "$PAYLOAD_PATH" ]; then
  echo "ERROR: payload not found: $PAYLOAD_PATH" >&2
  exit 2
fi
readonly PAYLOAD_PATH

# Queued batch scripts retain their original submit directory. Follow the
# payload's checkout before loading any environment or experiment code.
PAYLOAD_REPO_ROOT="$(python3 - "${PAYLOAD_PATH}" <<'PY'
import json
from pathlib import Path
import sys

with open(sys.argv[1]) as handle:
    root_value = json.load(handle).get("repo_root_realpath")
if (not isinstance(root_value, str) or not root_value
        or any(character in root_value for character in "\0\r\n")
        or not Path(root_value).is_absolute()):
    sys.exit("ERROR: payload repo_root_realpath must be an absolute directory")
root = Path(root_value).resolve()
for relative in ("hpc_bash/submit_tt.slurm", "train.py",
                 "tools/tt_launch/__main__.py", "scripts/config/load_token_env.sh"):
    path = root / relative
    if not path.is_file() or not path.resolve().is_relative_to(root):
        sys.exit(f"ERROR: payload checkout is missing a local required file: {path}")
if (root / "hpc_bash/submit_tt.slurm").resolve().parent.parent != root:
    sys.exit("ERROR: payload common wrapper must belong to its repository root")
print(root)
PY
)"
readonly PAYLOAD_REPO_ROOT
SCRIPT_REPO_ROOT="$(dirname "$(dirname "$(readlink -f "${BASH_SOURCE[0]:-$0}")")")"
if [ "${SCRIPT_REPO_ROOT}" != "${PAYLOAD_REPO_ROOT}" ]; then
  exec bash "${PAYLOAD_REPO_ROOT}/hpc_bash/submit_tt.slurm" --payload "${PAYLOAD_PATH}"
fi

PAYLOAD_MODEL_ID="$(python3 -c 'import json,sys; print(json.load(open(sys.argv[1]))["model"]["model_id"])' "${PAYLOAD_PATH}")"
readonly PAYLOAD_MODEL_ID
PAYLOAD_BRIDGE060="$(python3 -c 'import json,sys; p=json.load(open(sys.argv[1])); print("1" if p["model"]["model_id"] == "qwen38_27b" or p["base_job_env"].get("TT_BRIDGE060_RUNTIME") == "1" else "0")' "${PAYLOAD_PATH}")"
readonly PAYLOAD_BRIDGE060
if [ "${PAYLOAD_MODEL_ID}" = "qwen38_27b" ]; then
  if [ "${TT_QWEN38_SUBMIT_SHIM:-0}" != "1" ]; then
    echo "ERROR: qwen38_27b payloads must use hpc_bash/submit_tt_qwen38.slurm" >&2
    exit 2
  fi
elif [ "${PAYLOAD_MODEL_ID}" = "qwen3_8b" ]; then
  if [ "${PAYLOAD_BRIDGE060}" != "1" ]; then
    echo "ERROR: legacy Qwen3 runtime payloads are retired; resolve a new Bridge 0.6.0 payload." >&2
    exit 2
  fi
  if [ "${TT_BRIDGE060_SUBMIT_SHIM:-0}" != "1" ]; then
    echo "ERROR: Qwen3 payloads require submit_tt_qwen3.slurm" >&2
    exit 2
  fi
else
  echo "ERROR: the formal Bridge 0.6.0 launcher only supports qwen3_8b and qwen38_27b; got ${PAYLOAD_MODEL_ID}" >&2
  exit 2
fi
# Cluster module stack
source "${PAYLOAD_REPO_ROOT}/scripts/config/site_env.sh"
source "${PAYLOAD_REPO_ROOT}/scripts/config/site_modules.sh"
if ! command -v nvcc >/dev/null 2>&1; then
  echo "ERROR: the loaded Bridge 0.6.0 CUDA module does not provide nvcc." >&2
  exit 2
fi
NVCC_BIN="$(readlink -f "$(command -v nvcc)")"
export CUDA_HOME="$(dirname "$(dirname "${NVCC_BIN}")")"

# =========================
# Project paths
# Use the payload checkout even when Slurm retains an older submit directory.
# =========================
BASE_DIR="${PAYLOAD_REPO_ROOT}"
PROJECT_DIR="${BASE_DIR}"
TOKEN_ENV_HELPER="${PROJECT_DIR}/scripts/config/load_token_env.sh"

cd "${PROJECT_DIR}"
mkdir -p logs

if [ ! -f "$TOKEN_ENV_HELPER" ]; then
  echo "ERROR: token env helper not found: $TOKEN_ENV_HELPER"
  exit 1
fi
# shellcheck disable=SC1090
source "$TOKEN_ENV_HELPER"
load_token_env_file "${PROJECT_DIR}/.env"
# =========================
# Python environment
# =========================
# Avoid nounset failures in CUDA activation scripts.
export NVCC_PREPEND_FLAGS="${NVCC_PREPEND_FLAGS:-}"
export NVCC_APPEND_FLAGS="${NVCC_APPEND_FLAGS:-}"

echo "[env] SCRATCH_BASE=${SCRATCH_BASE}"
echo "[env] MAMBA_ROOT_PREFIX=${MAMBA_ROOT_PREFIX}"
echo "[env] SLIME_ENV_NAME=${SLIME_ENV_NAME}"
MAMBA_EXE="$(discovery_find_micromamba)"
export MAMBA_EXE
eval "$("${MAMBA_EXE}" shell hook --shell bash --root-prefix "$MAMBA_ROOT_PREFIX")"
micromamba activate "$SLIME_ENV_NAME"

if [ ! -d "$BASE_DIR/openevolve_adapted" ]; then
  echo "ERROR: required project paths not found under $BASE_DIR"
  echo "  missing? openevolve_adapted=$BASE_DIR/openevolve_adapted"
  exit 1
fi
BRIDGE_MEGATRON_DIR="${DEPS_ROOT}/Megatron-Bridge/3rdparty/Megatron-LM"
QWEN38_READY_MARKER="${DEPS_ROOT}/preflight-environment-ready.json"
if [ ! -f "${QWEN38_READY_MARKER}" ] || [ ! -d "${BRIDGE_MEGATRON_DIR}" ]; then
  echo "ERROR: validated Bridge 0.6.0 environment is unavailable under ${DEPS_ROOT}"
  exit 1
fi
export PYTHONNOUSERSITE=1
export MEGATRON_DIR="${BRIDGE_MEGATRON_DIR}"
export PYTHONPATH="$BASE_DIR:$BASE_DIR/openevolve_adapted:${BRIDGE_MEGATRON_DIR}"
# GMP's GCC module must not preempt the pinned Python/CUDA runtime's C++ ABI.
# Reuse the installed environment libraries; do not change either environment.
export LD_LIBRARY_PATH="${CONDA_PREFIX}/lib${LD_LIBRARY_PATH:+:${LD_LIBRARY_PATH}}"
QWEN38_RUNTIME_PROBE_RESULT="$(dirname "${PAYLOAD_PATH}")/qwen38_runtime_probe_${SLURM_JOB_ID:-local}.json"
python -m slime.utils.qwen38_runtime runtime-probe \
  --model-id "${PAYLOAD_MODEL_ID}" \
  --ready-marker "${QWEN38_READY_MARKER}" \
  --project-root "$BASE_DIR" \
  --result "${QWEN38_RUNTIME_PROBE_RESULT}"

# =========================
# Network / cache / auth
# =========================

# Put model/dataset/wandb caches on scratch instead of $HOME.
export HF_HOME="${HF_HOME:-$SCRATCH_BASE/.cache/huggingface}"
export HUGGINGFACE_HUB_CACHE="${HUGGINGFACE_HUB_CACHE:-$HF_HOME/hub}"
export HF_DATASETS_CACHE="${HF_DATASETS_CACHE:-$HF_HOME/datasets}"
export WANDB_CACHE_DIR="${WANDB_CACHE_DIR:-$SCRATCH_BASE/.cache/wandb}"
export WANDB_DIR="${WANDB_DIR:-$PROJECT_DIR}"
export TRITON_CACHE_DIR="${TRITON_CACHE_DIR:-$SCRATCH_BASE/.cache/triton}"
mkdir -p "$HF_HOME" "$HUGGINGFACE_HUB_CACHE" "$HF_DATASETS_CACHE" "$WANDB_CACHE_DIR" "$WANDB_DIR" "$TRITON_CACHE_DIR"

# Optional non-interactive logins if tokens are already exported in the shell.
# Enter without secret arguments: disabling xtrace inside run_secret_command
# alone is too late to hide the caller's token check and argument expansion.
# A subshell preserves the caller's tracing and ERR trap even on failure.
login_with_exported_tokens() (
  set +x
  trap 'auth_status=$?; printf "[ERROR] authentication setup failed exit=%s\n" "$auth_status" >&2; exit "$auth_status"' ERR
  if [ -n "${HUGGINGFACE_HUB_TOKEN:-}" ]; then
    # CLI failure output may include credentials, so emit only our own status.
    if run_secret_command hf auth login --token "$HUGGINGFACE_HUB_TOKEN" >/dev/null 2>&1; then
      echo "[auth] Hugging Face login succeeded"
    else
      auth_status=$?
      echo "[ERROR] Hugging Face login failed exit=${auth_status}" >&2
      exit "$auth_status"
    fi
  fi
  if [ -n "${WANDB_API_KEY:-}" ]; then
    if run_secret_command wandb login --relogin "$WANDB_API_KEY" >/dev/null 2>&1; then
      echo "[auth] W&B login succeeded"
    else
      auth_status=$?
      echo "[ERROR] W&B login failed exit=${auth_status}" >&2
      exit "$auth_status"
    fi
  fi
)
login_with_exported_tokens

# =========================
# Runtime settings
# =========================
# Conservative NCCL defaults for multi-GPU Slurm jobs on the cluster.
export NCCL_DEBUG=INFO
export TORCH_NCCL_BLOCKING_WAIT=1
export TORCH_NCCL_ASYNC_ERROR_HANDLING=1
export NCCL_SOCKET_IFNAME=^lo,docker0
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1

# =========================
# Preflight checks + main entrypoint
# =========================
if ! nvidia-smi -L >/dev/null 2>&1; then
  echo "[FATAL] no GPU visible on $(hostname)"
  exit 1
fi

echo "[preflight] host=$(hostname) gpu_count=$(nvidia-smi -L | wc -l)"

# =========================
# GPU memory sampling (all models, default on)
# One persistent process; device samples, not instantaneous allocation peaks.
# =========================
GPU_MEMORY_ENABLED="${TT_GPU_MEMORY_LOG-1}"
case "${GPU_MEMORY_ENABLED}" in
  0|1) ;;
  *) echo "ERROR: TT_GPU_MEMORY_LOG must be 0 or 1." >&2; exit 2 ;;
esac
if [ "${GPU_MEMORY_ENABLED}" = "1" ]; then
  if [ -z "${SLURM_JOB_ID:-}" ]; then
    echo "WARNING: GPU memory sampling skipped: no Slurm job id." >&2
  else
    MEMORY_LOG="${PROJECT_DIR}/logs/gpu_memory_${SLURM_JOB_ID}.csv"
    MEMORY_QUERY="timestamp,index,uuid,memory.total,memory.used,memory.free,utilization.gpu"
    if nvidia-smi --query-gpu="${MEMORY_QUERY}" --format=csv,nounits > "${MEMORY_LOG}"; then
      # Do not retain the Qwen3.8 environment lock in the sampler process.
      nvidia-smi --query-gpu="${MEMORY_QUERY}" --format=csv,noheader,nounits --loop=5 >> "${MEMORY_LOG}" 9>&- &
      MEMORY_MONITOR_PID=$!
      stop_memory_monitor() {
        if ! kill -0 "${MEMORY_MONITOR_PID}" 2>/dev/null; then
          echo "WARNING: GPU memory sampler exited early; CSV may be incomplete: ${MEMORY_LOG}" >&2
        fi
        kill "${MEMORY_MONITOR_PID}" 2>/dev/null || true
        wait "${MEMORY_MONITOR_PID}" 2>/dev/null || true
        return 0
      }
      trap stop_memory_monitor EXIT
      echo "[gpu-memory] interval_seconds=5 csv=${MEMORY_LOG}"
    else
      echo "WARNING: GPU memory sampling unavailable; continuing experiment: ${MEMORY_LOG}" >&2
    fi
  fi
fi
# End GPU memory sampling setup.

echo "[resolved_launch] PROJECT_DIR=${PROJECT_DIR}"
echo "[resolved_launch] PAYLOAD_PATH=${PAYLOAD_PATH}"
echo "Starting TT run at: $(date)"
echo "Node: $(hostname), JobID: ${SLURM_JOB_ID:-N/A}"

python3 -m tools.tt_launch execute --payload "${PAYLOAD_PATH}"

echo "TT run completed at: $(date)"
