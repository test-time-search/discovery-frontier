#!/bin/bash
# Install/reuse the CPU solver additions; never pip-upgrade the training stack.
set -Eeuo pipefail
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
source "${REPO_ROOT}/scripts/config/site_env.sh"
PYTHON_BIN="${PYTHON_BIN:-${MAMBA_ROOT_PREFIX}/envs/${SLIME_ENV_NAME}/bin/python}"
TARGET="${TT_CPU_SCIENTIFIC_DEPS:-${DEPS_ROOT}/cpu-scientific}"
export PYTHONNOUSERSITE=1
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
unset PYTHONPATH

if [[ ! -x "${PYTHON_BIN}" || "${TARGET}" != /* ]]; then
  echo 'ERROR: setup requires the Bridge interpreter and an absolute dependency directory.' >&2
  exit 2
fi
mkdir -p "$(dirname "${TARGET}")"
exec 8>"${TARGET}.lock"
flock -n 8 || { echo 'ERROR: another CPU dependency setup is running.' >&2; exit 2; }

if [[ -e "${TARGET}" ]]; then
  # In particular, do not reinstall files underneath running CPU candidates.
  "${PYTHON_BIN}" "${REPO_ROOT}/scripts/check_cpu_scientific.py" "${TARGET}"
  echo "[cpu-scientific] reusing ${TARGET}"
  exit 0
fi

install_tmp="$(mktemp -d "${TARGET}.install.XXXXXX")"
trap 'rm -rf -- "${install_tmp}"' EXIT
"${PYTHON_BIN}" -m pip install --target "${install_tmp}" --no-deps \
  --only-binary=:all: -r "${REPO_ROOT}/scripts/requirements-cpu-scientific.txt"
"${PYTHON_BIN}" "${REPO_ROOT}/scripts/check_cpu_scientific.py" "${install_tmp}"
mv -T "${install_tmp}" "${TARGET}"
trap - EXIT
echo "[cpu-scientific] ready ${TARGET}; no path export needed for the default location"
