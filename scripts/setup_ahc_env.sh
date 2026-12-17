#!/bin/bash
# Build the Python 3.11 evaluator environment required by TTT-discover AHC.

set -Eeuo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
source "${REPO_ROOT}/scripts/config/site_env.sh"
SAVE_PATH="${SAVE_PATH:-${DISCOVERY_DATA_ROOT}}"
AHC_ENV_DIR="${AHC_ENV_DIR:-${SAVE_PATH}/ahc_py311}"
UV_PYTHON_INSTALL_DIR="${UV_PYTHON_INSTALL_DIR:-${SCRATCH_BASE}/.cache/uv/python}"
UV_CACHE_DIR="${UV_CACHE_DIR:-${SCRATCH_BASE}/.cache/uv/cache}"
export UV_PYTHON_INSTALL_DIR
export UV_CACHE_DIR

if [[ "${AHC_ENV_DIR}" != /* ]]; then
  echo "ERROR: AHC_ENV_DIR must be an absolute path" >&2
  exit 1
fi

# An operator-selected interpreter always takes precedence. Never run a
# package installer against an existing environment, even if validation fails.
check_ahc() {
  if [[ "$1" != /* || ! -f "$1" || ! -x "$1" ]]; then
    echo "ERROR: AHC_PYTHON must name an existing absolute executable ($1). Set AHC_ENV_DIR to a new path to build an environment." >&2
    exit 1
  fi
  "$1" -I -B - "${REPO_ROOT}" <<'CHECK'
import sys
if sys.version_info[:2] != (3, 11):
    sys.exit("AHC_PYTHON requires Python 3.11")
sys.path[:0] = [sys.argv[1], sys.argv[1] + "/openevolve_adapted"]
from openevolve_adapted.examples.ahc.lib.eval_task import run_ale_bench_task
CHECK
}

if [[ -n "${AHC_PYTHON:-}" || -e "${AHC_ENV_DIR}" || -L "${AHC_ENV_DIR}" ]]; then
  AHC_PYTHON="${AHC_PYTHON:-${AHC_ENV_DIR}/bin/python}"
  check_ahc "${AHC_PYTHON}"
  echo "[ahc] using existing evaluator ${AHC_PYTHON}"
  exit 0
fi

if ! command -v uv >/dev/null 2>&1; then
  echo "ERROR: uv is required. Install with: curl -LsSf https://astral.sh/uv/install.sh | sh"
  exit 1
fi

echo "[ahc] env=${AHC_ENV_DIR}"
echo "[ahc] uv_python_install_dir=${UV_PYTHON_INSTALL_DIR}"
echo "[ahc] uv_cache_dir=${UV_CACHE_DIR}"

if [ -n "${AHC_BOOTSTRAP_PYTHON:-}" ]; then
  PYTHON_SPEC="${AHC_BOOTSTRAP_PYTHON}"
elif command -v python3.11 >/dev/null 2>&1; then
  PYTHON_SPEC="$(command -v python3.11)"
else
  PYTHON_SPEC="3.11"
fi
echo "[ahc] python_spec=${PYTHON_SPEC}"

# Claim the empty destination before invoking uv. Concurrent setup must stop.
mkdir -p "$(dirname "${AHC_ENV_DIR}")"
mkdir "${AHC_ENV_DIR}"
if ! uv venv "${AHC_ENV_DIR}" --python "${PYTHON_SPEC}"; then
  if [ -x "${PYTHON_SPEC}" ]; then
    echo "[ahc] uv venv failed; falling back to ${PYTHON_SPEC} -m venv"
    "${PYTHON_SPEC}" -m venv "${AHC_ENV_DIR}"
  else
    cat >&2 <<EOF
ERROR: uv failed to create the Python 3.11 environment from '${PYTHON_SPEC}'.
If uv managed Python is broken on this host, create/provide a real Python 3.11
interpreter and rerun, for example:
  micromamba create -y -p "${SCRATCH_BASE}/py311_bootstrap" python=3.11
  AHC_BOOTSTRAP_PYTHON="${SCRATCH_BASE}/py311_bootstrap/bin/python" bash scripts/setup_ahc_env.sh
EOF
    exit 1
  fi
fi

AHC_PYTHON="${AHC_ENV_DIR}/bin/python"
"${AHC_PYTHON}" -I -B -c 'import sys
if sys.version_info[:2] != (3, 11) or sys.prefix == sys.base_prefix:
    sys.exit("AHC requires a Python 3.11 virtual environment")'
uv pip install --python "${AHC_PYTHON}" -r "${REPO_ROOT}/openevolve_adapted/examples/ahc/requirements.txt"
check_ahc "${AHC_PYTHON}"

echo "[ahc] done"
echo "Set for runs:"
echo "  export AHC_ENV_DIR=${AHC_ENV_DIR}"
echo "  export AHC_PYTHON=${AHC_ENV_DIR}/bin/python"
echo "  export AHC_CACHE_DIR=\${AHC_CACHE_DIR:-\${ALE_BENCH_CACHE:-${SAVE_PATH}/ahc_cache}}"
echo "  export ALE_BENCH_CACHE=\$AHC_CACHE_DIR"
echo "  export AHC_GXX12_SHIM_DIR=\${AHC_GXX12_SHIM_DIR:-${SAVE_PATH}/ahc_bin}"
