#!/bin/bash
# =========================
# Slurm job resource request
# PBMC / Tabula OpenProblems post-run benchmark.
# This job does not train a model and does not require GPUs.
# =========================
#SBATCH -J denoise-op
#SBATCH -N 1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=32
#SBATCH --mem=256G
#SBATCH -t 00:10:00
#SBATCH -o logs/denoising_openproblems_%j.out
#SBATCH -e logs/denoising_openproblems_%j.err

set -Eeuo pipefail
set -x
trap 'echo "[ERROR] line=$LINENO cmd=$BASH_COMMAND exit=$?" >&2' ERR

# Use the submit directory as the repo root when submitted from the project root.
PROJECT_DIR="${PROJECT_DIR:-${SLURM_SUBMIT_DIR:-$PWD}}"
cd "${PROJECT_DIR}"
source "${PROJECT_DIR}/scripts/config/site_env.sh"
mkdir -p logs evidence

if [ -z "${TT_POSTRUN_PAYLOAD_PATH:-}" ] || [ -z "${DENOISING_PYTHON:-}" ]; then
  export DENOISING_PYTHON="${DISCOVERY_DATA_ROOT}/denoising_py311/bin/python"
fi
export OPENPROBLEMS_CACHE_DIR="${OPENPROBLEMS_CACHE_DIR:-${DISCOVERY_DATA_ROOT}/openproblems_cache}"
export DENOISING_DATA_ROOT="${DENOISING_DATA_ROOT:-${DISCOVERY_DATA_ROOT}/denoising_frozen_resources}"
export PYTHONPATH="${PROJECT_DIR}:${PROJECT_DIR}/openevolve_adapted:${DEPS_ROOT}/openproblems:${PYTHONPATH:-}"

# Keep scientific Python thread pools bounded inside the Slurm allocation.
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-${SLURM_CPUS_PER_TASK:-32}}"
export OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-${SLURM_CPUS_PER_TASK:-32}}"
export MKL_NUM_THREADS="${MKL_NUM_THREADS:-${SLURM_CPUS_PER_TASK:-32}}"
export NUMEXPR_NUM_THREADS="${NUMEXPR_NUM_THREADS:-${SLURM_CPUS_PER_TASK:-32}}"

if [ ! -x "${DENOISING_PYTHON}" ]; then
  echo "ERROR: DENOISING_PYTHON is not executable: ${DENOISING_PYTHON}" >&2
  echo "Run bash scripts/setup_denoising_env.sh to install the denoising evaluator." >&2
  exit 2
fi

# A checkpoint validation stop exits successfully so Slurm afterok also fires.
# Bind this check to the submitted training invocation, not a later resumed one.
if [ -n "${TT_POSTRUN_PAYLOAD_PATH:-}" ]; then
  POSTRUN_TRAINING_STATUS="$("${DENOISING_PYTHON}" - "${TT_POSTRUN_PAYLOAD_PATH}" "${BEST_ROOT:-}" <<'PY'
import json
import re
import sys
from pathlib import Path

payload = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
run_dir = Path(payload["paths"]["run_dir"])
invocation = payload["launch_run_id"]
if not isinstance(invocation, str) or re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]{0,127}", invocation) is None:
    raise SystemExit("Invalid training invocation in automatic post-run payload")
if not run_dir.is_absolute() or Path(sys.argv[2]) != run_dir / "records" / "best_program":
    raise SystemExit("Automatic post-run BEST_ROOT disagrees with its training payload")
pause_path = run_dir / "resume" / "invocations" / invocation / "paused.json"
if pause_path.is_file():
    pause = json.loads(pause_path.read_text(encoding="utf-8"))
    if pause.get("reason") != "checkpoint_validation_stop":
        raise SystemExit("Unrecognized training pause; refusing automatic post-run")
    print("paused")
else:
    print("ready")
PY
)"
  if [ "$POSTRUN_TRAINING_STATUS" = "paused" ]; then
    echo "[denoising-openproblems] skipped: training invocation paused for checkpoint_validation_stop"
    exit 0
  fi
fi

# BEST_METRIC is read from training-time best_metadata_step_*.json
# (the Pancreas evaluator path), not from PBMC / Tabula benchmark rows.
BEST_METRIC="${BEST_METRIC:-raw_score}"
BEST_MODE="${BEST_MODE:-minimize}"
if [ -z "${PROGRAM_PATH:-}" ]; then
  if [ -z "${BEST_ROOT:-}" ]; then
    echo "ERROR: PROGRAM_PATH or BEST_ROOT is required. Examples:" >&2
    echo "  PROGRAM_PATH=/path/to/best_candidate.py sbatch hpc_bash/submit_denoising_openproblems_benchmark.slurm" >&2
    echo "  BEST_ROOT=/path/to/data/<run>/records/best_program sbatch hpc_bash/submit_denoising_openproblems_benchmark.slurm" >&2
    exit 2
  fi
  # Select in the publisher after it captures the current resume invocation.
  PROGRAM_ARGS=(--best-root "${BEST_ROOT}" --best-metric "${BEST_METRIC}" --best-mode "${BEST_MODE}")
else
  if [ ! -f "${PROGRAM_PATH}" ]; then
    echo "ERROR: PROGRAM_PATH does not exist: ${PROGRAM_PATH}" >&2
    exit 2
  fi
  PROGRAM_ARGS=(--program-path "${PROGRAM_PATH}")
fi

echo "[denoising-openproblems] project=${PROJECT_DIR}"
echo "[denoising-openproblems] best_root=${BEST_ROOT:-}"
echo "[denoising-openproblems] best_metric=${BEST_METRIC}"
echo "[denoising-openproblems] best_mode=${BEST_MODE}"
echo "[denoising-openproblems] program=${PROGRAM_PATH:-selected-at-publication}"
echo "[denoising-openproblems] python=${DENOISING_PYTHON}"
echo "[denoising-openproblems] cache=${OPENPROBLEMS_CACHE_DIR}"
echo "[denoising-openproblems] data_root=${DENOISING_DATA_ROOT}"

"${DENOISING_PYTHON}" "${PROJECT_DIR}/scripts/check_denoising_env.py"

DATASETS="${DATASETS:-pbmc,tabula}"
PREPARE_RESOURCES="${PREPARE_RESOURCES:-1}"
FORCE_PREPARE="${FORCE_PREPARE:-0}"
PREPARE_SUMMARY="${PREPARE_SUMMARY:-${DENOISING_DATA_ROOT}/prepare_summary_${SLURM_JOB_ID:-manual}.json}"
OUTPUT_JSON="${OUTPUT_JSON:-${PROJECT_DIR}/evidence/denoising_openproblems_benchmark_${SLURM_JOB_ID:-manual}.json}"
SUBPROCESS_TIMEOUT_S="${SUBPROCESS_TIMEOUT_S:-700}"

if [ "${PREPARE_RESOURCES}" = "1" ]; then
  SKIP_PREPARE=0
  if [ "${FORCE_PREPARE}" != "1" ]; then
    if "${DENOISING_PYTHON}" - "${DENOISING_DATA_ROOT}" "${DATASETS}" <<'PY'
import json
import sys
from pathlib import Path

root = Path(sys.argv[1])
datasets = [item.strip() for item in sys.argv[2].split(",") if item.strip()]
for dataset in datasets:
    dataset_dir = root / dataset
    adata_path = dataset_dir / "adata.h5ad"
    manifest_path = dataset_dir / "manifest.json"
    if not adata_path.is_file() or not manifest_path.is_file():
        raise SystemExit(1)
    try:
        manifest = json.loads(manifest_path.read_text())
    except Exception:
        raise SystemExit(1)
    if not isinstance(manifest.get("openproblems_reference_metrics"), dict):
        raise SystemExit(1)
print(f"[denoising-openproblems] existing frozen resources found for {','.join(datasets)}")
PY
    then
      SKIP_PREPARE=1
      echo "[denoising-openproblems] skipping prepare; set FORCE_PREPARE=1 to rebuild"
    fi
  fi
  if [ "${SKIP_PREPARE}" = "0" ]; then
    PREPARE_ARGS=(
      -m openevolve_adapted.examples.denoising.prepare_resources
      --source openproblems
      --data-root "${DENOISING_DATA_ROOT}"
      --datasets "${DATASETS}"
      --output "${PREPARE_SUMMARY}"
    )
    if [ "${FORCE_PREPARE}" = "1" ]; then
      PREPARE_ARGS+=(--force)
    fi
    "${DENOISING_PYTHON}" "${PREPARE_ARGS[@]}"
  fi
fi

"${DENOISING_PYTHON}" -m openevolve_adapted.examples.denoising.postrun_benchmarks \
  "${PROGRAM_ARGS[@]}" \
  --datasets "${DATASETS}" \
  --data-root "${DENOISING_DATA_ROOT}" \
  --strict-openproblems-resources \
  --use-subprocess \
  --python-executable "${DENOISING_PYTHON}" \
  --subprocess-timeout-s "${SUBPROCESS_TIMEOUT_S}" \
  --require-openproblems-benchmark \
  --output "${OUTPUT_JSON}"

echo "[denoising-openproblems] output=${OUTPUT_JSON}"
if [ -f "${PREPARE_SUMMARY}" ]; then
  echo "[denoising-openproblems] prepare_summary=${PREPARE_SUMMARY}"
fi
