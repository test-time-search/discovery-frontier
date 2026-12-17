#!/bin/bash
# Build the Python 3.11 evaluator environment for the local denoising task.

set -Eeuo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
source "${REPO_ROOT}/scripts/config/site_env.sh"
DENOISING_ENV_DIR="${DISCOVERY_DATA_ROOT}/denoising_py311"
OPENPROBLEMS_SRC_DIR="${DEPS_ROOT}/openproblems"
UV_PYTHON_INSTALL_DIR="${UV_PYTHON_INSTALL_DIR:-${SCRATCH_BASE}/.cache/uv/python}"
UV_CACHE_DIR="${UV_CACHE_DIR:-${SCRATCH_BASE}/.cache/uv/cache}"
export UV_PYTHON_INSTALL_DIR
export UV_CACHE_DIR

DENOISING_PYTHON="${DENOISING_ENV_DIR}/bin/python"
SIMSCITY_COMMIT=3fce7384f3f75de567d5f3104cd14514e0dc749f
MCV_COMMIT=04d9df0e59a247200153b3ce38952a086169769f
OPENPROBLEMS_COMMIT=f54e8e985e1391807c60741dbee99c85762fbd45

if [[ -e "${DENOISING_ENV_DIR}" || -L "${DENOISING_ENV_DIR}" ]]; then
  if [[ ! -f "${DENOISING_PYTHON}" || ! -x "${DENOISING_PYTHON}" ]]; then
    echo "ERROR: Incomplete denoising environment at ${DENOISING_ENV_DIR}: missing executable ${DENOISING_PYTHON}" >&2
    exit 1
  fi
  echo "[denoising] checking existing evaluator ${DENOISING_PYTHON}"
else
  # The editable checkout is part of the evaluator. Never repurpose or
  # reset an existing clone when building another environment.
  if [[ -e "${OPENPROBLEMS_SRC_DIR}" || -L "${OPENPROBLEMS_SRC_DIR}" ]]; then
    echo "ERROR: Cannot install OpenProblems: checkout path ${OPENPROBLEMS_SRC_DIR} already exists." >&2
    exit 1
  fi
  if ! command -v uv >/dev/null 2>&1; then
    echo "ERROR: uv is required. Install with: curl -LsSf https://astral.sh/uv/install.sh | sh"
    exit 1
  fi

  echo "[denoising] env=${DENOISING_ENV_DIR}"
  echo "[denoising] openproblems=${OPENPROBLEMS_SRC_DIR}"
  echo "[denoising] uv_python_install_dir=${UV_PYTHON_INSTALL_DIR}"
  echo "[denoising] uv_cache_dir=${UV_CACHE_DIR}"

  if [ -n "${DENOISING_BOOTSTRAP_PYTHON:-}" ]; then
    PYTHON_SPEC="${DENOISING_BOOTSTRAP_PYTHON}"
  elif command -v python3.11 >/dev/null 2>&1; then
    PYTHON_SPEC="$(command -v python3.11)"
  else
    PYTHON_SPEC="3.11"
  fi
  echo "[denoising] python_spec=${PYTHON_SPEC}"

  mkdir -p "$(dirname "${DENOISING_ENV_DIR}")"
  mkdir "${DENOISING_ENV_DIR}"
  if ! uv venv "${DENOISING_ENV_DIR}" --python "${PYTHON_SPEC}"; then
    if [ -x "${PYTHON_SPEC}" ]; then
      echo "[denoising] uv venv failed; falling back to ${PYTHON_SPEC} -m venv"
      "${PYTHON_SPEC}" -m venv "${DENOISING_ENV_DIR}"
    else
      cat >&2 <<EOF
ERROR: uv failed to create the Python 3.11 environment from '${PYTHON_SPEC}'.
If uv managed Python is broken on this host, create/provide a real Python 3.11
interpreter and rerun, for example:
  micromamba create -y -p "${SCRATCH_BASE}/py311_bootstrap" python=3.11
  DENOISING_BOOTSTRAP_PYTHON="${SCRATCH_BASE}/py311_bootstrap/bin/python" bash scripts/setup_denoising_env.sh
EOF
      exit 1
    fi
  fi
  "${DENOISING_PYTHON}" -I -B -c 'import sys
if sys.version_info[:2] != (3, 11) or sys.prefix == sys.base_prefix:
    sys.exit("Denoising requires a Python 3.11 virtual environment")'

  # OpenProblems v1.0.0 imports pkg_resources.
  install=(uv pip install --python "${DENOISING_PYTHON}")
  "${install[@]}" setuptools==80.10.2 wheel==0.48.0
  # Keep the upstream snapshot intact and pin its four floating requirements.
  "${install[@]}" -r "${REPO_ROOT}/openevolve_adapted/examples/denoising/requirements/requirements-denoising.txt" \
    tiktoken==0.14.0 litellm==1.83.0 polars==2.2.0 jupyter==1.1.1
  "${install[@]}" "git+https://github.com/czbiohub/simscity.git@${SIMSCITY_COMMIT}"
  "${install[@]}" --no-deps "git+https://github.com/czbiohub/molecular-cross-validation.git@${MCV_COMMIT}"

  git clone --depth 1 --branch v1.0.0 https://github.com/openproblems-bio/openproblems.git "${OPENPROBLEMS_SRC_DIR}"
  if [[ "$(git -C "${OPENPROBLEMS_SRC_DIR}" rev-parse HEAD)" != "${OPENPROBLEMS_COMMIT}" ]]; then
    echo "ERROR: Unexpected OpenProblems v1.0.0 commit" >&2
    exit 1
  fi
  git -C "${OPENPROBLEMS_SRC_DIR}" apply "${REPO_ROOT}/openevolve_adapted/examples/denoising/requirements/openproblems_api_fix.patch"
  # Keep explicitly configured shared caches across import/check/post-run exits.
  git -C "${OPENPROBLEMS_SRC_DIR}" apply "${REPO_ROOT}/scripts/patches/openproblems_persistent_cache.patch"
  "${install[@]}" --no-deps -e "${OPENPROBLEMS_SRC_DIR}"
fi

# Probe in isolation, including when a user already has a populated data cache.
"${DENOISING_PYTHON}" -I -B - "${REPO_ROOT}/scripts/check_denoising_env.py" <<'CHECK'
from hashlib import sha256
from importlib.util import find_spec
from pathlib import Path
import os
import runpy
import sys
import tempfile

if sys.version_info[:2] != (3, 11):
    sys.exit("Denoising requires Python 3.11")
# Resolve the actual installed package before importing it. An unpatched
# OpenProblems can remove a caller-owned data cache at process exit.
spec = find_spec("openproblems")
if spec is None or not spec.origin:
    sys.exit("Missing OpenProblems in the selected denoising environment")
root = Path(spec.origin).parent
for relative, expected in {
    "data/__init__.py": "92fb0a1731cbea3da051c71e09588541eb3411585d46b0b595209f157d116def",
    "data/tabula_muris_senis.py": "b9cca12e67a02045b47463ca5ccf005b71936a61b5fe433914c8e4cb935bf42d",
    "tasks/denoising/datasets/utils.py": "afdd8c717c7a0d1a4c8debbf9b9b3a0998f8b5759af87f6e6f3db23c00f04c50",
}.items():
    path = root / relative
    if not path.is_file() or sha256(path.read_bytes()).hexdigest() != expected:
        sys.exit(f"Expected patched OpenProblems v1.0.0 at {path}. Check the OpenProblems checkout and its patches.")
with tempfile.TemporaryDirectory() as scratch:
    tempfile.tempdir = scratch
    os.environ.update(OPENPROBLEMS_CACHE_DIR=scratch + "/openproblems",
                      NUMBA_CACHE_DIR=scratch + "/numba", MPLCONFIGDIR=scratch + "/mpl")
    runpy.run_path(sys.argv[1], run_name="__main__")
CHECK

echo "[denoising] verified ${DENOISING_PYTHON}"
