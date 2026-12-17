#!/bin/bash
# Source this file; do not rewrite HOME or initialize the login shell.
source "$(dirname "${BASH_SOURCE[0]}")/config/site_env.sh" || return 2
export CONDA_PKGS_DIRS="${MAMBA_ROOT_PREFIX}/pkgs"
export CONDA_ENVS_PATH="${MAMBA_ROOT_PREFIX}/envs"
export XDG_CACHE_HOME="${SCRATCH_BASE}/.cache"
export XDG_CONFIG_HOME="${SCRATCH_BASE}/.config"
export XDG_DATA_HOME="${SCRATCH_BASE}/.local/share"
export UV_CACHE_DIR="${XDG_CACHE_HOME}/uv"
export UV_PYTHON_INSTALL_DIR="${XDG_DATA_HOME}/uv/python"
export PIP_CACHE_DIR="${XDG_CACHE_HOME}/pip"
export HF_HOME="${XDG_CACHE_HOME}/huggingface"
export TORCH_HOME="${XDG_CACHE_HOME}/torch"
export TORCH_EXTENSIONS_DIR="${XDG_CACHE_HOME}/torch_extensions/${SLIME_ENV_NAME}"
export TRITON_CACHE_DIR="${XDG_CACHE_HOME}/triton/${SLIME_ENV_NAME}"
export CUDA_CACHE_PATH="${XDG_CACHE_HOME}/nv/ComputeCache"
export MPLCONFIGDIR="${XDG_CONFIG_HOME}/matplotlib"
export TMPDIR="${SCRATCH_BASE}/tmp/setup-${SLURM_JOB_ID:-manual}"
export TMP="${TMPDIR}" TEMP="${TMPDIR}"
export PYTHONNOUSERSITE=1
export PIP_DISABLE_PIP_VERSION_CHECK=1
export PATH="${SCRATCH_BASE}/bin:${PATH}"
unset PYTHONPATH
mkdir -p "${MAMBA_ROOT_PREFIX}" "${XDG_CACHE_HOME}" "${XDG_CONFIG_HOME}" "${XDG_DATA_HOME}" "${TMPDIR}"
