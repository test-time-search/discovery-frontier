#!/bin/bash
# Four-H200 Bridge 0.6.0 + Qwen3.8-27B TP4 LoRA capacity gate.

#SBATCH -J bridge060-qwen38-27b
#SBATCH -N 1
#SBATCH --ntasks-per-node=1
#SBATCH --no-requeue
#SBATCH --gpus-per-node=H200:4
#SBATCH --cpus-per-task=64
#SBATCH --mem=256G
#SBATCH -t 04:00:00
#SBATCH -o logs/bridge060_qwen38_27b_%j.out
#SBATCH -e logs/bridge060_qwen38_27b_%j.err

set -Eeuo pipefail
trap 'echo "[bridge060-qwen38-27b-job] ERROR line=${LINENO} command=${BASH_COMMAND} exit=$?" >&2' ERR
if [ -z "${SLURM_JOB_ID:-}" ]; then
  echo "ERROR: this capacity gate must be submitted with sbatch." >&2
  exit 2
fi
if [ "${SLURM_RESTART_COUNT:-0}" != "0" ]; then
  echo "ERROR: the capacity gate does not support a requeued job." >&2
  exit 2
fi

PROJECT_DIR="${PROJECT_DIR:-${SLURM_SUBMIT_DIR:-$PWD}}"
source "${PROJECT_DIR}/scripts/config/site_env.sh"
source "${PROJECT_DIR}/scripts/config/site_modules.sh"
readonly WRAPPER_PATH="$(readlink -f "${BASH_SOURCE[0]}")"
if ! command -v nvcc >/dev/null 2>&1; then
  echo "ERROR: the loaded CUDA module does not provide nvcc." >&2
  exit 2
fi
NVCC_BIN="$(readlink -f "$(command -v nvcc)")"
export CUDA_HOME="$(dirname "$(dirname "${NVCC_BIN}")")"
PROJECT_DIR="$(readlink -f "${PROJECT_DIR}")"
cd "${PROJECT_DIR}"
readonly TOOL_PATH="${PROJECT_DIR}/tools/bridge060_qwen38_27b_capacity.py"
readonly COMMON_TOOL_PATH="${PROJECT_DIR}/tools/bridge060_preflight.py"
readonly REPO_WRAPPER_REL="hpc_bash/preflight_bridge060_qwen38_27b_capacity.slurm"
readonly REPO_WRAPPER_PATH="${PROJECT_DIR}/${REPO_WRAPPER_REL}"
readonly SHARED_RUNTIME_PATHS=(
  "slime/utils/bridge060_environment.py"
  "slime/utils/bridge060_native.py"
  "slime/utils/qwen38_artifact.py"
)
if [ ! -f "${TOOL_PATH}" ] || [ ! -f "${COMMON_TOOL_PATH}" ] || [ ! -f "${REPO_WRAPPER_PATH}" ]; then
  echo "ERROR: submit this job from the repository root." >&2
  exit 2
fi
REPO_ROOT="$(git -C "${PROJECT_DIR}" rev-parse --show-toplevel)"
if [ "$(readlink -f "${REPO_ROOT}")" != "${PROJECT_DIR}" ]; then
  echo "ERROR: PROJECT_DIR is not the Git root: ${PROJECT_DIR}" >&2
  exit 2
fi
if ! git -C "${PROJECT_DIR}" ls-files --error-unmatch -- \
  "${SHARED_RUNTIME_PATHS[@]}" \
  "tools/bridge060_qwen38_27b_capacity.py" \
  "tools/bridge060_preflight.py" \
  "${REPO_WRAPPER_REL}" >/dev/null; then
  echo "ERROR: capacity-gate code must be committed before submission." >&2
  exit 2
fi
if ! git -C "${PROJECT_DIR}" diff --quiet HEAD -- \
  "${SHARED_RUNTIME_PATHS[@]}" \
  "tools/bridge060_qwen38_27b_capacity.py" \
  "tools/bridge060_preflight.py" \
  "${REPO_WRAPPER_REL}"; then
  echo "ERROR: capacity-gate code differs from the checked-out commit." >&2
  exit 2
fi

export ENV_NAME="${SLIME_ENV_NAME}"
export SAVE_PATH="${SAVE_PATH:-${DISCOVERY_DATA_ROOT}}"
export READY_MARKER="${DEPS_ROOT}/preflight-environment-ready.json"
if [ ! -d "${DEPS_ROOT}" ]; then
  echo "ERROR: environment dependency root not found: ${DEPS_ROOT}" >&2
  exit 2
fi
if ! command -v flock >/dev/null 2>&1; then
  echo "ERROR: flock is required to serialize environment setup and preflight." >&2
  exit 2
fi
if [ ! -f "${READY_MARKER}" ]; then
  echo "ERROR: environment marker not found: ${READY_MARKER}" >&2
  exit 2
fi
exec 9>"${DEPS_ROOT}/environment.lock"
if ! flock -s -n 9; then
  echo "ERROR: Bridge 0.6.0 environment setup is currently active." >&2
  exit 2
fi

MAMBA_EXE="$(discovery_find_micromamba)"
export MAMBA_EXE
eval "$("${MAMBA_EXE}" shell hook --shell bash --root-prefix "${MAMBA_ROOT_PREFIX}")"
micromamba activate "${ENV_NAME}"

export PYTHONNOUSERSITE=1
unset PYTHONPATH
export HF_HOME="${SCRATCH_BASE}/.cache/huggingface"
export HF_HUB_CACHE="${HF_HOME}/hub"
export UV_CACHE_DIR="${SCRATCH_BASE}/.cache/uv/${ENV_NAME}"
export TRITON_CACHE_DIR="${SCRATCH_BASE}/.cache/triton/${ENV_NAME}/${SLURM_JOB_ID}"
export CUDA_CACHE_PATH="${SCRATCH_BASE}/.cache/cuda/${ENV_NAME}/${SLURM_JOB_ID}"
export TMPDIR="${SCRATCH_BASE}/tmp/${ENV_NAME}/${SLURM_JOB_ID}"
export OMP_NUM_THREADS=32

readonly ARTIFACT_ROOT="${SCRATCH_BASE}/preflight/${ENV_NAME}/${SLURM_JOB_ID}"
readonly SHARED_ARTIFACT="${SAVE_PATH}/shm/Qwen3.8-27B-text-1d4bf0f2"
readonly SOURCE_MODEL="Qwen/Qwen3.8-27B"
readonly SOURCE_REVISION="1d4bf0f2ff6012fd82039f2fa52739d0dd7c60c0"
mkdir -p "${HF_HUB_CACHE}" "${TRITON_CACHE_DIR}" "${CUDA_CACHE_PATH}" "${TMPDIR}" "${ARTIFACT_ROOT}"

export TT_PREFLIGHT_REPO_HEAD="$(git -C "${PROJECT_DIR}" rev-parse HEAD)"
REPO_TRACKED_STATUS="$(git -C "${PROJECT_DIR}" status --porcelain=v1 --untracked-files=no)"
if [ -n "${REPO_TRACKED_STATUS}" ]; then
  export TT_PREFLIGHT_REPO_TRACKED_DIRTY="true"
  export TT_PREFLIGHT_REPO_TRACKED_STATUS_COUNT="$(printf '%s\n' "${REPO_TRACKED_STATUS}" | wc -l | tr -d ' ')"
else
  export TT_PREFLIGHT_REPO_TRACKED_DIRTY="false"
  export TT_PREFLIGHT_REPO_TRACKED_STATUS_COUNT="0"
fi
export TT_PREFLIGHT_REPO_TRACKED_STATUS_SHA256="$(printf '%s' "${REPO_TRACKED_STATUS}" | sha256sum | awk '{print $1}')"
export TT_PREFLIGHT_TOOL_SHA256="$(sha256sum "${TOOL_PATH}" | awk '{print $1}')"
export TT_PREFLIGHT_COMMON_TOOL_SHA256="$(sha256sum "${COMMON_TOOL_PATH}" | awk '{print $1}')"
export TT_PREFLIGHT_WRAPPER_SHA256="$(sha256sum "${WRAPPER_PATH}" | awk '{print $1}')"
REPO_WRAPPER_SHA256="$(sha256sum "${REPO_WRAPPER_PATH}" | awk '{print $1}')"
if [ "${REPO_WRAPPER_SHA256}" != "${TT_PREFLIGHT_WRAPPER_SHA256}" ]; then
  echo "ERROR: the submitted Slurm script differs from the repository wrapper." >&2
  exit 2
fi
export TT_PREFLIGHT_PYTHON="$(readlink -f "$(command -v python)")"
export TT_PREFLIGHT_CUDA_MODULE="${DISCOVERY_MODULES:-preloaded}"
export TT_PREFLIGHT_LOADED_MODULES="${LOADEDMODULES:-}"

readonly SHARED_CODE_SHA256_PATH="${ARTIFACT_ROOT}/shared-runtime-code.sha256"
for relative_path in "${SHARED_RUNTIME_PATHS[@]}"; do
  sha256sum "${PROJECT_DIR}/${relative_path}"
done >"${SHARED_CODE_SHA256_PATH}"

verify_code_unchanged() {
  if ! sha256sum --check --status "${SHARED_CODE_SHA256_PATH}"; then
    echo "ERROR: shared Bridge runtime code changed while the job was running." >&2
    return 2
  fi
  if [ "$(sha256sum "${TOOL_PATH}" | awk '{print $1}')" != "${TT_PREFLIGHT_TOOL_SHA256}" ]; then
    echo "ERROR: 27B capacity tool changed while the job was running." >&2
    return 2
  fi
  if [ "$(sha256sum "${COMMON_TOOL_PATH}" | awk '{print $1}')" != "${TT_PREFLIGHT_COMMON_TOOL_SHA256}" ]; then
    echo "ERROR: shared Bridge preflight tool changed while the job was running." >&2
    return 2
  fi
}

echo "[bridge060-qwen38-27b-job] project=${PROJECT_DIR}"
echo "[bridge060-qwen38-27b-job] source=${SOURCE_MODEL}@${SOURCE_REVISION}"
echo "[bridge060-qwen38-27b-job] artifact_root=${ARTIFACT_ROOT}"
nvidia-smi --query-gpu=index,name,driver_version,memory.total --format=csv,noheader

verify_code_unchanged
python "${TOOL_PATH}" \
  --stage extract \
  --artifact-root "${ARTIFACT_ROOT}" \
  --ready-marker "${READY_MARKER}" \
  --source-model "${SOURCE_MODEL}" \
  --source-revision "${SOURCE_REVISION}" \
  --tensor-model-parallel-size 4 \
  --sequence-length 16 \
  --lora-dim 32 \
  --lora-alpha 16 \
  --learning-rate 0.01

verify_code_unchanged
python -m torch.distributed.run \
  --standalone \
  --nproc_per_node=4 \
  "${TOOL_PATH}" \
  --stage capacity \
  --artifact-root "${ARTIFACT_ROOT}" \
  --ready-marker "${READY_MARKER}" \
  --source-model "${SOURCE_MODEL}" \
  --source-revision "${SOURCE_REVISION}" \
  --tensor-model-parallel-size 4 \
  --sequence-length 16 \
  --lora-dim 32 \
  --lora-alpha 16 \
  --learning-rate 0.01

verify_code_unchanged
RESULT_PATH="${ARTIFACT_ROOT}/preflight-result.json"
python - "${RESULT_PATH}" "${SLURM_JOB_ID}" "${SLURM_RESTART_COUNT:-0}" <<'PY'
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import sys
import time

path = Path(sys.argv[1])
payload = json.loads(path.read_text())
if payload.get("schema") != "bridge060_qwen38_27b_capacity_v1":
    raise SystemExit(f"unexpected result schema: {payload.get('schema')!r}")
if payload.get("scope") != "tp4_short_sequence_bridge_lora_parameter_fit_v1":
    raise SystemExit(f"unexpected result scope: {payload.get('scope')!r}")
if payload.get("status") != "gate_computation_passed_pending_torchrun":
    raise SystemExit(f"capacity gate did not pass: {payload.get('status')!r}")
payload["status"] = "gate_passed_pending_slurm_completion"
extract_result_path = path.parent / "extract-result.json"
extract_result_bytes = extract_result_path.read_bytes()
if hashlib.sha256(extract_result_bytes).hexdigest() != payload["provenance"]["extract_result_sha256"]:
    raise SystemExit("extract result changed after the TP4 capacity stage")
extract_result = json.loads(extract_result_bytes)
payload["slurm_wrapper"] = {
    "job_id": sys.argv[2],
    "restart_count": sys.argv[3],
    "torchrun_exit_code": 0,
    "wrapper_finalized_at_unix_s": time.time(),
    "required_sacct_state": "COMPLETED",
    "required_sacct_exit_code": "0:0",
    "node_list": os.environ.get("SLURM_JOB_NODELIST"),
    "job_gpus": os.environ.get("SLURM_JOB_GPUS"),
    "gpus_on_node": os.environ.get("SLURM_GPUS_ON_NODE"),
    "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
    "visible_gpus": extract_result.get("visible_gpus"),
    "environment_prefix": os.environ.get("CONDA_PREFIX"),
    "python_executable": os.environ["TT_PREFLIGHT_PYTHON"],
    "cuda_home": os.environ.get("CUDA_HOME"),
    "cuda_module": os.environ["TT_PREFLIGHT_CUDA_MODULE"],
    "loaded_modules": os.environ["TT_PREFLIGHT_LOADED_MODULES"],
    "hf_hub_cache": os.environ.get("HF_HUB_CACHE"),
    "code_provenance": {
        "repo_head_at_start": os.environ["TT_PREFLIGHT_REPO_HEAD"],
        "tracked_dirty_at_start": os.environ["TT_PREFLIGHT_REPO_TRACKED_DIRTY"] == "true",
        "tracked_status_entry_count": int(os.environ["TT_PREFLIGHT_REPO_TRACKED_STATUS_COUNT"]),
        "tracked_status_sha256": os.environ["TT_PREFLIGHT_REPO_TRACKED_STATUS_SHA256"],
        "capacity_tool_sha256": os.environ["TT_PREFLIGHT_TOOL_SHA256"],
        "common_tool_sha256": os.environ["TT_PREFLIGHT_COMMON_TOOL_SHA256"],
        "slurm_wrapper_sha256": os.environ["TT_PREFLIGHT_WRAPPER_SHA256"],
    },
}
temporary = path.with_name(f".{path.name}.tmp.wrapper.{os.getpid()}")
try:
    temporary.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    os.replace(temporary, path)
finally:
    temporary.unlink(missing_ok=True)
PY

verify_code_unchanged
python "${TOOL_PATH}" \
  --stage publish \
  --artifact-root "${ARTIFACT_ROOT}" \
  --ready-marker "${READY_MARKER}" \
  --shared-artifact "${SHARED_ARTIFACT}" \
  --source-model "${SOURCE_MODEL}" \
  --source-revision "${SOURCE_REVISION}" \
  --tensor-model-parallel-size 4 \
  --sequence-length 16 \
  --lora-dim 32 \
  --lora-alpha 16 \
  --learning-rate 0.01

echo "[bridge060-qwen38-27b-job] gate_passed result=${RESULT_PATH}"
echo "[bridge060-qwen38-27b-job] final success additionally requires sacct COMPLETED 0:0 for job ${SLURM_JOB_ID}"
