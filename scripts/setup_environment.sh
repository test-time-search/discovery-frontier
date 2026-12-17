#!/bin/bash
# One entry point for the maintained training and evaluator environments.
# Run through hpc_bash/setup_slime_bridge_060.slurm for Slurm module initialization.
set -Eeuo pipefail
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
source "${REPO_ROOT}/scripts/setup_cache_paths.sh"
# Match the training job when site modules provide an older C++ ABI.
export LD_LIBRARY_PATH="${MAMBA_ROOT_PREFIX}/envs/${SLIME_ENV_NAME}/lib${LD_LIBRARY_PATH:+:${LD_LIBRARY_PATH}}"

bash "${REPO_ROOT}/scripts/setup_slime_bridge_060_env.sh"
# Preserve the existing explicit, single-package maintenance commands.
if [[ "${BRIDGE060_TMS_ONLY:-0}" = 1 || "${BRIDGE060_APEX_ONLY:-0}" = 1 ]]; then
  exit 0
fi
export PATH="${MAMBA_ROOT_PREFIX}/envs/${SLIME_ENV_NAME}/bin:${PATH}"
bash "${REPO_ROOT}/scripts/setup_ahc_env.sh"
bash "${REPO_ROOT}/scripts/setup_denoising_env.sh"
echo '[environment] training, CPU solvers, AHC and Denoising environments verified'
echo '[environment] datasets, model downloads and GPU training smoke remain separate checks'
