#!/bin/bash

if [ "$#" -ne 2 ] || [ "$1" != "--payload" ] || [ -z "$2" ]; then
  echo "Usage: $0 --payload ABSOLUTE_PATH" >&2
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

PYTHON_BIN="${PYTHON_BIN:-python3}"
if ! command -v "$PYTHON_BIN" >/dev/null 2>&1; then
  echo "ERROR: Python executable not found: $PYTHON_BIN" >&2
  exit 2
fi
if ! command -v sbatch >/dev/null 2>&1; then
  echo "ERROR: sbatch is not available" >&2
  exit 2
fi

if ! PAYLOAD_FIELDS="$($PYTHON_BIN - "$PAYLOAD_PATH" <<'PY'
import json
import sys
from pathlib import Path

payload_path = Path(sys.argv[1])
try:
    payload = json.loads(payload_path.read_text(encoding="utf-8"))
except (OSError, json.JSONDecodeError) as exc:
    raise SystemExit(f"ERROR: cannot read payload: {exc}")

task = payload.get("task")
paths = payload.get("paths")
env = payload.get("base_job_env")
identity = payload.get("run_identity")
model = payload.get("model")
if not all(isinstance(value, dict) for value in (task, paths, env, identity, model)):
    raise SystemExit(
        "ERROR: payload is missing task, paths, environment, run identity, or model"
    )
if task.get("task") != "denoising" or task.get("experiment_short_name") != "pancreas":
    raise SystemExit("ERROR: automatic post-run is only supported for denoising/pancreas")
if payload.get("purpose") != "full":
    raise SystemExit("ERROR: automatic PBMC/Tabula post-run is limited to full runs")

required = {
    "project_dir": payload.get("repo_root_realpath"),
    "run_dir": paths.get("run_dir"),
    "record_dir": paths.get("record_dir"),
    "save_path": env.get("SAVE_PATH"),
    "denoising_python": env.get("DENOISING_PYTHON"),
    "openproblems_cache": env.get("OPENPROBLEMS_CACHE_DIR"),
    "replicate": identity.get("replicate"),
    "model_id": model.get("model_id"),
}
for key, value in required.items():
    if not isinstance(value, str) or not value or "\n" in value:
        raise SystemExit(f"ERROR: payload field {key} must be a non-empty single-line string")

# Reject retired runtime contracts before submitting either dependent job.
# An ambient runtime flag must never migrate an already resolved payload.
if required["model_id"] == "qwen3_8b" and env.get("TT_BRIDGE060_RUNTIME") != "1":
    raise SystemExit(
        "ERROR: legacy Qwen3 runtime payloads are retired; resolve a new Bridge 0.6.0 payload."
    )

for key in ("project_dir", "run_dir", "record_dir", "save_path"):
    if not Path(required[key]).is_absolute():
        raise SystemExit(f"ERROR: payload field {key} must be absolute")
if Path(required["record_dir"]) != Path(required["run_dir"]) / "records":
    raise SystemExit("ERROR: payload record_dir must equal run_dir/records")

for key in (
    "project_dir",
    "run_dir",
    "record_dir",
    "save_path",
    "denoising_python",
    "openproblems_cache",
    "replicate",
    "model_id",
):
    print(required[key])
PY
)"; then
  exit 2
fi

mapfile -t FIELDS <<< "$PAYLOAD_FIELDS"
if [ "${#FIELDS[@]}" -ne 8 ]; then
  echo "ERROR: failed to resolve the denoising payload fields" >&2
  exit 2
fi

PROJECT_DIR="${FIELDS[0]}"
RUN_DIR="${FIELDS[1]}"
RECORD_DIR="${FIELDS[2]}"
SAVE_PATH="${FIELDS[3]}"
DENOISING_PYTHON="${FIELDS[4]}"
OPENPROBLEMS_CACHE_DIR="${FIELDS[5]}"
REPLICATE="${FIELDS[6]}"
MODEL_ID="${FIELDS[7]}"
DENOISING_DATA_ROOT="${SAVE_PATH}/denoising_frozen_resources"
BEST_ROOT="${RECORD_DIR}/best_program"
OUTPUT_JSON="${RECORD_DIR}/postrun/denoising_openproblems.json"

if [ ! -d "$PROJECT_DIR" ]; then
  echo "ERROR: payload repository root does not exist: $PROJECT_DIR" >&2
  exit 2
fi
for DATASET in pbmc tabula; do
  if [ ! -s "${DENOISING_DATA_ROOT}/${DATASET}/adata.h5ad" ] || \
     [ ! -s "${DENOISING_DATA_ROOT}/${DATASET}/manifest.json" ]; then
    echo "ERROR: frozen ${DATASET} resources are not prepared under ${DENOISING_DATA_ROOT}" >&2
    exit 2
  fi
done

cd "$PROJECT_DIR" || exit 2

case "$MODEL_ID" in
  qwen38_27b)
    TRAIN_WRAPPER="hpc_bash/submit_tt_qwen38.slurm"
    ;;
  qwen3_8b)
    TRAIN_WRAPPER="hpc_bash/submit_tt_qwen3.slurm"
    ;;
  *)
    echo "ERROR: unsupported denoising model_id: $MODEL_ID" >&2
    exit 2
    ;;
esac

if ! TRAIN_SUBMISSION="$(sbatch --parsable \
  --exclusive \
  --no-requeue \
  --cpus-per-task=224 \
  -J "TT-denoise-${REPLICATE}" \
  "$TRAIN_WRAPPER" \
  --payload "$PAYLOAD_PATH")"; then
  echo "ERROR: Pancreas training submission failed" >&2
  exit 1
fi
TRAIN_JOB_ID="${TRAIN_SUBMISSION%%;*}"
if [[ ! "$TRAIN_JOB_ID" =~ ^[0-9]+$ ]]; then
  echo "ERROR: unexpected training sbatch response: $TRAIN_SUBMISSION" >&2
  exit 1
fi

unset PROGRAM_PATH
export PROJECT_DIR DENOISING_PYTHON OPENPROBLEMS_CACHE_DIR
export DENOISING_DATA_ROOT BEST_ROOT OUTPUT_JSON
export TT_POSTRUN_PAYLOAD_PATH="$PAYLOAD_PATH"
export DATASETS="pbmc,tabula"
export PREPARE_RESOURCES=0
export SUBPROCESS_TIMEOUT_S=1200
export BEST_METRIC=raw_score
export BEST_MODE=minimize

if ! POSTRUN_SUBMISSION="$(sbatch --parsable \
  --dependency="afterok:${TRAIN_JOB_ID}" \
  --kill-on-invalid-dep=yes \
  -J "TT-denoise-post-${REPLICATE}" \
  --cpus-per-task=32 \
  --mem=256G \
  -t 01:00:00 \
  --export=ALL \
  hpc_bash/submit_denoising_openproblems_benchmark.slurm)"; then
  echo "ERROR: training job ${TRAIN_JOB_ID} was submitted, but post-run submission failed" >&2
  exit 1
fi
POSTRUN_JOB_ID="${POSTRUN_SUBMISSION%%;*}"
if [[ ! "$POSTRUN_JOB_ID" =~ ^[0-9]+$ ]]; then
  echo "ERROR: unexpected post-run sbatch response: $POSTRUN_SUBMISSION" >&2
  echo "Training job was submitted as ${TRAIN_JOB_ID}" >&2
  exit 1
fi

echo "training_job_id=${TRAIN_JOB_ID}"
echo "postrun_job_id=${POSTRUN_JOB_ID}"
echo "dependency=afterok:${TRAIN_JOB_ID}"
echo "postrun_output=${OUTPUT_JSON}"
