#!/bin/bash
# Build the shared training and evaluator environments.

#SBATCH -J bridge060-build
#SBATCH -N 1
#SBATCH --ntasks-per-node=1
#SBATCH --no-requeue
#SBATCH --cpus-per-task=64
#SBATCH --mem=256G
#SBATCH -t 08:00:00
#SBATCH -o logs/bridge060_build_%j.out
#SBATCH -e logs/bridge060_build_%j.err

set -Eeuo pipefail
trap 'echo "[bridge060-build-job] ERROR line=${LINENO} command=${BASH_COMMAND} exit=$?" >&2' ERR
if [ "${SLURM_RESTART_COUNT:-0}" != "0" ]; then
  echo "ERROR: Bridge 0.6.0 setup does not support a requeued job." >&2
  exit 2
fi

PROJECT_DIR="${PROJECT_DIR:-${SLURM_SUBMIT_DIR:-$PWD}}"
source "${PROJECT_DIR}/scripts/config/site_env.sh"
source "${PROJECT_DIR}/scripts/config/site_modules.sh"
if ! command -v nvcc >/dev/null 2>&1; then
  echo "ERROR: the loaded CUDA module does not provide nvcc." >&2
  exit 2
fi
NVCC_BIN="$(readlink -f "$(command -v nvcc)")"
export CUDA_HOME="$(dirname "$(dirname "${NVCC_BIN}")")"

cd "${PROJECT_DIR}"

if [ ! -f "${PROJECT_DIR}/scripts/setup_environment.sh" ]; then
  echo "ERROR: submit this job from the repository root." >&2
  exit 2
fi

export ENV_NAME="${SLIME_ENV_NAME}"

echo "[bridge060-build-job] project=${PROJECT_DIR}"
echo "[bridge060-build-job] environment=${ENV_NAME}"
echo "[bridge060-build-job] micromamba=${MAMBA_EXE:-auto}"
echo "[bridge060-build-job] dependencies=${DEPS_ROOT}"
echo "[bridge060-build-job] cuda_module=${DISCOVERY_MODULES:-preloaded}"
echo "[bridge060-build-job] cuda_home=${CUDA_HOME}"

bash "${PROJECT_DIR}/scripts/setup_environment.sh"
