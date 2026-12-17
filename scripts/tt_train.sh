#!/bin/bash
# Single source of the canonical train argv, in two modes:
#
#   TT_LAUNCH_COMPILE_ONLY=1  assemble the argv, emit it NUL-separated after
#                              the TT_LAUNCH_ARGV_V1 marker, and exit without
#                              touching Ray, the filesystem, or the network.
#                              Used by tools/tt_launch at resolve time.
#   TT_LAUNCH_COMPILE_ONLY=0  assemble the same argv and run it. Invoked by
#                              run.sh on the compute node after the model and
#                              environment are ready.
#
# Both modes must build the argv from the same code path: that identity is what
# makes the resolved payload's frozen train_argv_hash meaningful.

if [ $# -ne 9 ]; then
  echo "Usage: $0 WANDB_PROJECT RUN_NAME INITIAL_PROGRAM EVALUATOR_FILE CONFIG_YAML SAVE_PATH IS_TRAINING REWARD_PROCESS_TYPE SEED"
  exit 1
fi

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
source "${REPO_ROOT}/scripts/config/site_env.sh" || exit 2
MODEL_ARTIFACT_NAME="${MODEL_LOCAL_ARTIFACT_NAME:-}"
MODEL_SCRIPT_PATH="${MODEL_SCRIPT_PATH:-}"
SLIME_SCRIPT_EXTERNAL_RAY="${SLIME_SCRIPT_EXTERNAL_RAY:-0}"
TT_LAUNCH_COMPILE_ONLY="${TT_LAUNCH_COMPILE_ONLY:-0}"
TT_RESOLVED_ARGV_FILE="${TT_RESOLVED_ARGV_FILE:-}"
if [ "${MODEL_ID:-}" = "qwen3_8b" ] && [ "${TT_BRIDGE060_RUNTIME:-0}" != "1" ]; then
  echo "ERROR: legacy Qwen3-8B runtime is retired; resolve a new Bridge 0.6 payload." >&2
  exit 2
fi
if [ "$TT_LAUNCH_COMPILE_ONLY" != "1" ] \
   && [ "${CONDA_PREFIX##*/}" != "${SLIME_ENV_NAME}" ]; then
  echo "ERROR: formal experiments require the configured Bridge environment (${SLIME_ENV_NAME})" >&2
  exit 2
fi
RESOLVED_EXPECTED_SAVE_SHM_DIR="${SAVE_SHM_DIR:-}"
if [ -n "${MEGATRON_DIR:-}" ]; then
  MEGATRON_RUNTIME_DIR="$MEGATRON_DIR"
elif [ "$TT_LAUNCH_COMPILE_ONLY" = "1" ]; then
  # The compiler never imports or touches this path.
  MEGATRON_RUNTIME_DIR="${DEPS_ROOT}/Megatron-Bridge/3rdparty/Megatron-LM"
else
  echo "ERROR: MEGATRON_DIR from the validated Bridge runtime is missing" >&2
  exit 2
fi
RESOLVED_EXPECTED_CKPT_DIR="${CKPT_DIR:-}"
RESOLVED_EXPECTED_RECORD_PATH="${RECORD_PATH:-}"
GPU_PHASED_JOB_SCOPED_RAY=0
if [ "${TT_GPU_PHASED_VERIFIER:-False}" = "True" ] && [ -n "${NUM_GPUS_PER_NODE:-}" ]; then
  GPU_PHASED_JOB_SCOPED_RAY=1
fi
if [ "$TT_LAUNCH_COMPILE_ONLY" != "1" ] && [ "$GPU_PHASED_JOB_SCOPED_RAY" = "1" ]; then
  # Ray normally canonicalizes away numeric rank/PID fields before log
  # deduplication.  Preserve one guardian line per SGLang actor without
  # disabling deduplication for the rest of the job.
  export RAY_DEDUP_LOGS_ALLOW_REGEX='stage=guardian_armed'
fi

RAY_PORT_RANGE_LOCK_FD=""
RAY_PORT_LEASE_ROOT="/tmp/tt-gpu-phased-ray-port-ranges-v1"
RAY_PORT_RANGE_BASE=20000
RAY_PORT_RANGE_WIDTH=1000
# The registered target is an eight-GPU, 224-CPU DGX.  Two disjoint leases
# support either one full-node phased job or the maximum two half-node jobs.
RAY_PORT_RANGE_SLOT_COUNT=2

release_gpu_phased_ray_port_lease() {
  if [ -n "${RAY_PORT_RANGE_LOCK_FD:-}" ]; then
    flock -u "$RAY_PORT_RANGE_LOCK_FD" 2>/dev/null || true
    exec {RAY_PORT_RANGE_LOCK_FD}>&-
    unset RAY_PORT_RANGE_LOCK_FD
  fi
}

acquire_gpu_phased_ray_port_lease() {
  if ! command -v flock >/dev/null 2>&1; then
    echo "ERROR: phased job-scoped Ray requires flock for its port lease." >&2
    return 1
  fi
  if mkdir -m 1777 "$RAY_PORT_LEASE_ROOT" 2>/dev/null; then
    :
  elif [ ! -d "$RAY_PORT_LEASE_ROOT" ] || [ -L "$RAY_PORT_LEASE_ROOT" ]; then
    echo "ERROR: invalid phased Ray port-lease root: ${RAY_PORT_LEASE_ROOT}" >&2
    return 1
  fi

  local slot range_base range_max lock_path
  for ((slot = 0; slot < RAY_PORT_RANGE_SLOT_COUNT; slot++)); do
    range_base=$((RAY_PORT_RANGE_BASE + slot * RAY_PORT_RANGE_WIDTH))
    range_max=$((range_base + RAY_PORT_RANGE_WIDTH - 1))
    lock_path="${RAY_PORT_LEASE_ROOT}/slot-${slot}.lock"
    (
      set -o noclobber
      umask 022
      : > "$lock_path"
    ) 2>/dev/null || true
    if [ ! -f "$lock_path" ] || [ -L "$lock_path" ]; then
      echo "ERROR: invalid phased Ray port-lease file: ${lock_path}" >&2
      return 1
    fi

    exec {RAY_PORT_RANGE_LOCK_FD}<"$lock_path"
    if ! flock -n "$RAY_PORT_RANGE_LOCK_FD"; then
      exec {RAY_PORT_RANGE_LOCK_FD}>&-
      RAY_PORT_RANGE_LOCK_FD=""
      continue
    fi

    if ! python3 -c '
import socket
import sys

host = sys.argv[1]
range_min = int(sys.argv[2])
range_max = int(sys.argv[3])
sockets = []
try:
    for port in range(range_min, range_max + 1):
        sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        try:
            sock.bind((host, port))
        except BaseException:
            sock.close()
            raise
        sockets.append(sock)
finally:
    for sock in sockets:
        sock.close()
' "$MASTER_ADDR" "$range_base" "$range_max"; then
      flock -u "$RAY_PORT_RANGE_LOCK_FD" 2>/dev/null || true
      exec {RAY_PORT_RANGE_LOCK_FD}>&-
      RAY_PORT_RANGE_LOCK_FD=""
      continue
    fi

    RAY_PORT_RANGE_SLOT="$slot"
    RAY_HEAD_PORT="$range_base"
    RAY_CLIENT_SERVER_PORT=$((range_base + 1))
    RAY_DASHBOARD_AGENT_LISTEN_PORT=$((range_base + 2))
    RAY_OBJECT_MANAGER_PORT=$((range_base + 3))
    RAY_NODE_MANAGER_PORT=$((range_base + 4))
    RAY_RUNTIME_ENV_AGENT_PORT=$((range_base + 5))
    RAY_DASHBOARD_AGENT_GRPC_PORT=$((range_base + 6))
    RAY_METRICS_EXPORT_PORT=$((range_base + 7))
    RAY_DASHBOARD_PORT=$((range_base + 8))
    RAY_REDIS_SHARD_PORT=$((range_base + 9))
    # Keep every phased application listener under the same host-wide
    # lease as Ray.  The first two application ports are owned by the router;
    # SGLang receives the remainder through offset 275, and the training
    # process group owns offset 276.  Ray workers use a disjoint subrange.
    export TT_GPU_PHASED_APP_PORT_MIN=$((range_base + 10))
    export TT_GPU_PHASED_APP_PORT_MAX=$((range_base + 275))
    export TT_GPU_PHASED_TRAIN_MASTER_PORT=$((range_base + 276))
    RAY_WORKER_PORT_MIN=$((range_base + 277))
    RAY_WORKER_PORT_MAX="$range_max"
    return 0
  done

  echo "ERROR: no collision-free phased Ray port range is available." >&2
  return 1
}

if [ -z "$MODEL_ARTIFACT_NAME" ]; then
  echo "ERROR: MODEL_LOCAL_ARTIFACT_NAME is required."
  exit 1
fi
if [ -z "$MODEL_SCRIPT_PATH" ] || [ ! -f "$MODEL_SCRIPT_PATH" ]; then
  echo "ERROR: MODEL_SCRIPT_PATH is required and must exist."
  exit 1
fi

WANDB_PROJECT=$1
RUN_NAME=$2
INITIAL_PROGRAM=$3
EVALUATOR_FILE=$4
CONFIG_YAML=$5
SAVE_PATH=$6
IS_TRAINING=$7
REWARD_PROCESS_TYPE=$8
SEED=$9

SAVE_SHM_DIR="${SAVE_PATH}/shm"
CKPT_DIR="${SAVE_PATH}/${RUN_NAME}"
RECORD_PATH="${SAVE_PATH}/${RUN_NAME}/records"

if [ "${TT_RESOLVED_LAUNCH:-0}" = "1" ]; then
  if [ "$SAVE_SHM_DIR" != "$RESOLVED_EXPECTED_SAVE_SHM_DIR" ] \
    || [ "$CKPT_DIR" != "$RESOLVED_EXPECTED_CKPT_DIR" ] \
    || [ "$RECORD_PATH" != "$RESOLVED_EXPECTED_RECORD_PATH" ]; then
    echo "ERROR: resolved runtime path derivation disagrees with the payload" >&2
    exit 1
  fi
fi

if [ "$IS_TRAINING" = "False" ] || [ "$IS_TRAINING" = "false" ]; then
    DEBUG_ROLLOUT_ONLY="--debug-rollout-only"
    echo "Inference-only mode enabled (IS_TRAINING=$IS_TRAINING)"
else
    DEBUG_ROLLOUT_ONLY=""
    echo "Normal training mode (IS_TRAINING=$IS_TRAINING)"
fi

if [ "$TT_LAUNCH_COMPILE_ONLY" != "1" ]; then
  mkdir -p "${CKPT_DIR}"
fi

if [ "$TT_LAUNCH_COMPILE_ONLY" = "1" ]; then
  :
elif [ "$GPU_PHASED_JOB_SCOPED_RAY" = "1" ]; then
  unset RAY_ADDRESS
  echo "[ray] phased execution uses a job-scoped Ray head; skip global ray/sglang cleanup"
elif [ "${MODEL_ID:-}" = "qwen38_27b" ] && [ "${SLIME_SCRIPT_EXTERNAL_RAY}" != "1" ]; then
  unset RAY_ADDRESS
  echo "[ray] Qwen3.8 uses a job-scoped head; skip global ray/sglang cleanup"
elif [ "${TT_BRIDGE060_RUNTIME:-0}" = "1" ] && [ "${SLIME_SCRIPT_EXTERNAL_RAY}" != "1" ]; then
  unset RAY_ADDRESS
  echo "[ray] Bridge 0.6 uses a private head; skip global ray/sglang cleanup"
elif [ "${SLIME_SCRIPT_EXTERNAL_RAY}" != "1" ]; then
  echo "ERROR: formal experiments require a job-scoped Bridge Ray runtime" >&2
  exit 2
else
  echo "[ray] external ray mode enabled; skip local ray/sglang cleanup"
fi

if [ "$TT_LAUNCH_COMPILE_ONLY" = "1" ]; then
  set -eux
else
  set -ex
fi

extract_first_int() {
  local raw="${1:-}"
  if [ -z "$raw" ]; then
    return 1
  fi

  local parsed
  parsed="$(printf '%s\n' "$raw" | grep -Eo '[0-9]+' | head -n 1 || true)"
  if [ -z "$parsed" ]; then
    return 1
  fi

  printf '%s\n' "$parsed"
}

count_cuda_visible_devices() {
  local cvd="${CUDA_VISIBLE_DEVICES:-}"
  if [ -z "$cvd" ] || [ "$cvd" = "NoDevFiles" ]; then
    return 1
  fi

  local count
  count="$(printf '%s\n' "$cvd" | awk -F',' '{count=0; for (i=1; i<=NF; i++) if ($i ~ /[^[:space:]]/) count++; print count}')"
  if [ -z "$count" ] || [ "$count" -le 0 ]; then
    return 1
  fi

  printf '%s\n' "$count"
}

is_positive_int() {
  [[ "${1:-}" =~ ^[0-9]+$ ]] && [ "$1" -gt 0 ]
}

preflight_tt_global_batch_divisibility() {
  local world_size mp_size dp train_global_batch recommended_group
  local effective_rollout_batch_size effective_rollout_batch_source
  local effective_group_size effective_group_source
  local effective_over_sampling_batch_size effective_over_sampling_source

  if [ "$IS_TRAINING" = "False" ] || [ "$IS_TRAINING" = "false" ]; then
    echo "[preflight] skip global batch divisibility check for debug rollout mode"
    return 0
  fi

  effective_rollout_batch_size="$ROLLOUT_BATCH_SIZE"
  effective_rollout_batch_source="$ROLLOUT_BATCH_SOURCE"
  effective_group_size="$ROLLOUT_GROUP_SIZE"
  effective_group_source="$ROLLOUT_GROUP_SOURCE"
  effective_over_sampling_batch_size="$OVER_SAMPLING_BATCH_SIZE"
  effective_over_sampling_source="$OVER_SAMPLING_BATCH_SOURCE"

  if ! is_positive_int "$ACTOR_NUM_NODES" || ! is_positive_int "$ACTOR_NUM_GPUS_PER_NODE" \
    || ! is_positive_int "$TENSOR_MODEL_PARALLEL_SIZE" || ! is_positive_int "$PIPELINE_MODEL_PARALLEL_SIZE" \
    || ! is_positive_int "$CONTEXT_PARALLEL_SIZE" || ! is_positive_int "$EXPERT_MODEL_PARALLEL_SIZE" \
    || ! is_positive_int "$EXPERT_TENSOR_PARALLEL_SIZE" || ! is_positive_int "$effective_rollout_batch_size" \
    || ! is_positive_int "$effective_group_size" || ! is_positive_int "$effective_over_sampling_batch_size"; then
    echo "ERROR: topology and rollout batch knobs must be positive integers."
    echo "ACTOR_NUM_NODES=${ACTOR_NUM_NODES} ACTOR_NUM_GPUS_PER_NODE=${ACTOR_NUM_GPUS_PER_NODE} TP=${TENSOR_MODEL_PARALLEL_SIZE} PP=${PIPELINE_MODEL_PARALLEL_SIZE} CP=${CONTEXT_PARALLEL_SIZE} EP=${EXPERT_MODEL_PARALLEL_SIZE} ETP=${EXPERT_TENSOR_PARALLEL_SIZE}"
    echo "effective_rollout_batch_size=${effective_rollout_batch_size}(${effective_rollout_batch_source}) effective_n_samples_per_prompt=${effective_group_size}(${effective_group_source}) effective_over_sampling_batch_size=${effective_over_sampling_batch_size}(${effective_over_sampling_source})"
    exit 1
  fi

  if [ "$EXPERT_MODEL_PARALLEL_SIZE" -ne 1 ] || [ "$EXPERT_TENSOR_PARALLEL_SIZE" -ne 1 ]; then
    echo "[preflight] skip global batch divisibility check for EP/ETP topology: EP=${EXPERT_MODEL_PARALLEL_SIZE} ETP=${EXPERT_TENSOR_PARALLEL_SIZE}"
    return 0
  fi

  world_size=$((ACTOR_NUM_NODES * ACTOR_NUM_GPUS_PER_NODE))
  mp_size=$((TENSOR_MODEL_PARALLEL_SIZE * PIPELINE_MODEL_PARALLEL_SIZE * CONTEXT_PARALLEL_SIZE))
  if [ "$mp_size" -le 0 ] || [ $((world_size % mp_size)) -ne 0 ]; then
    echo "ERROR: world_size=${world_size} must be divisible by TP*PP*CP=${mp_size}."
    exit 1
  fi

  dp=$((world_size / mp_size))
  train_global_batch=$((effective_rollout_batch_size * effective_group_size))
  if [ "$dp" -le 0 ]; then
    echo "ERROR: computed data_parallel_size=${dp}; check topology settings."
    exit 1
  fi
  if [ $((train_global_batch % dp)) -ne 0 ]; then
    recommended_group=1
    while [ $(((effective_rollout_batch_size * recommended_group) % dp)) -ne 0 ]; do
      recommended_group=$((recommended_group + 1))
    done
    echo "ERROR: global batch size (${train_global_batch}) is not divisible by data parallel size (${dp})."
    echo "Topology: world_size=${world_size} TP=${TENSOR_MODEL_PARALLEL_SIZE} PP=${PIPELINE_MODEL_PARALLEL_SIZE} CP=${CONTEXT_PARALLEL_SIZE} EP=1 ETP=1."
    echo "Effective rollout knobs: rollout_batch_size=${effective_rollout_batch_size}(${effective_rollout_batch_source}) n_samples_per_prompt=${effective_group_size}(${effective_group_source}) over_sampling_batch_size=${effective_over_sampling_batch_size}(${effective_over_sampling_source})."
    echo "Recommended minimal fix for current rollout_batch_size: n_samples_per_prompt=${recommended_group}."
    echo "For 8g TP=2 CP=1 2-step smoke, use: --rollout-batch-size 1 --n-samples-per-prompt 4 --over-sampling-batch-size 1."
    exit 1
  fi

  echo "[preflight] global_batch=${train_global_batch} divisible by data_parallel_size=${dp} rollout_batch_size=${effective_rollout_batch_size}(${effective_rollout_batch_source}) n_samples_per_prompt=${effective_group_size}(${effective_group_source}) over_sampling_batch_size=${effective_over_sampling_batch_size}(${effective_over_sampling_source})"
}

resolve_wandb_group_name() {
  local group_raw="${WANDB_GROUP_NAME:-$RUN_NAME}"
  # slime appends "_${wandb_id}" when wandb_random_suffix is enabled, so keep
  # the base group at <=119 chars to stay within W&B's 128-char GroupName cap.
  local max_group_base_len=119
  if [ "${#group_raw}" -gt "$max_group_base_len" ]; then
    local hash
    hash="$(printf '%s' "$group_raw" | sha256sum | cut -c1-8)"
    group_raw="${group_raw:0:110}_${hash}"
  fi
  printf '%s\n' "$group_raw"
}

print_runtime_versions() {
  echo "[versions] git_hash=${GIT_HASH:-unknown}"
  echo "[versions] driver=$(nvidia-smi --query-gpu=driver_version --format=csv,noheader 2>/dev/null | head -n 1 || true)"
  PYTHONPATH="$REPO_ROOT/openevolve_adapted:$MEGATRON_RUNTIME_DIR:${PYTHONPATH:-}" python3 - <<'PY' || true
import importlib
import subprocess

def module_version(name: str) -> str:
    try:
        module = importlib.import_module(name)
    except Exception as exc:
        return f"<unavailable: {type(exc).__name__}: {exc}>"
    return str(getattr(module, "__version__", "<unknown>"))

items = {
    "torch": "torch",
    "transformer_engine": "transformer_engine",
    "megatron.core": "megatron.core",
    "megatron.bridge": "megatron.bridge",
    "apex": "apex",
}
for label, module_name in items.items():
    print(f"[versions] {label}={module_version(module_name)}")

try:
    import torch
    print(f"[versions] cuda_runtime={torch.version.cuda}")
    print(f"[versions] nccl={torch.cuda.nccl.version() if torch.cuda.is_available() else '<cuda-unavailable>'}")
except Exception as exc:
    print(f"[versions] torch_cuda_probe=<unavailable: {type(exc).__name__}: {exc}>")

try:
    out = subprocess.check_output(["python3", "-m", "pip", "show", "nvidia-nccl-cu12"], text=True, stderr=subprocess.DEVNULL)
    for line in out.splitlines():
        if line.startswith("Version:"):
            print(f"[versions] nvidia-nccl-cu12={line.split(':', 1)[1].strip()}")
            break
except Exception:
    pass
PY
}

SLURM_NUM_NODES="$(extract_first_int "${SLURM_JOB_NUM_NODES:-${SLURM_NNODES:-}}" || true)"
if [ "${SLIME_SCRIPT_EXTERNAL_RAY}" != "1" ] && [ -n "$SLURM_NUM_NODES" ] && [ "$SLURM_NUM_NODES" -gt 1 ]; then
  if [ "${TT_CPU_POOL_VALIDATED:-0}" = "1" ] \
    && [ "${TT_RESOLVED_LAUNCH:-0}" = "1" ] \
    && [ "${SLURM_HET_SIZE:-}" = "2" ] \
    && [ "${ACTOR_NUM_NODES:-1}" = "1" ] \
    && [ -n "${TT_CPU_POOL_CONFIG_JSON:-}" ] \
    && [ -n "${TT_CPU_POOL_ROOT:-}" ]; then
    echo "[cpu-pool] validated heterogeneous allocation; Ray training stays on its single GPU node."
  else
    echo "ERROR: Multi-node Slurm allocation detected (nodes=$SLURM_NUM_NODES)."
    echo "Current launcher requires a validated CPU pool or an external Ray cluster."
    exit 1
  fi
fi
if [ "${SLIME_SCRIPT_EXTERNAL_RAY}" = "1" ] && [ -n "$SLURM_NUM_NODES" ]; then
  echo "[ray] external ray mode sees slurm allocation with nodes=${SLURM_NUM_NODES}"
fi

if [ "$GPU_PHASED_JOB_SCOPED_RAY" = "1" ]; then
  GPUS_PER_NODE="${NUM_GPUS_PER_NODE}"
else
  # Preserve the existing fallback for every non-phased launch.  An unrelated
  # ambient NUM_GPUS_PER_NODE must not change its training argv or Ray shape.
  GPUS_PER_NODE="${ACTOR_NUM_GPUS_PER_NODE:-}"
fi
if [ -z "$GPUS_PER_NODE" ]; then
  GPUS_PER_NODE="$(count_cuda_visible_devices || true)"
fi
if [ -z "$GPUS_PER_NODE" ]; then
  GPUS_PER_NODE="$(extract_first_int "${SLURM_GPUS_ON_NODE:-}" || true)"
fi
if [ -z "$GPUS_PER_NODE" ]; then
  SLURM_TASKS_PER_NODE="$(extract_first_int "${SLURM_NTASKS_PER_NODE:-}" || true)"
  SLURM_GPUS_PER_TASK_INT="$(extract_first_int "${SLURM_GPUS_PER_TASK:-}" || true)"
  if [ -n "${SLURM_TASKS_PER_NODE:-}" ] && [ -n "${SLURM_GPUS_PER_TASK_INT:-}" ]; then
    GPUS_PER_NODE="$((SLURM_TASKS_PER_NODE * SLURM_GPUS_PER_TASK_INT))"
  fi
fi
if [ -z "$GPUS_PER_NODE" ]; then
  GPUS_PER_NODE="$(nvidia-smi -L | wc -l | tr -d ' ')"
fi
if [ -z "$GPUS_PER_NODE" ] || [ "$GPUS_PER_NODE" -le 0 ]; then
  echo "ERROR: Failed to determine single-node GPU count."
  exit 1
fi

ROLLOUT_NUM_GPUS_PER_ENGINE="${ROLLOUT_NUM_GPUS_PER_ENGINE-}"
TENSOR_MODEL_PARALLEL_SIZE="${TENSOR_MODEL_PARALLEL_SIZE-}"
PIPELINE_MODEL_PARALLEL_SIZE="${PIPELINE_MODEL_PARALLEL_SIZE-}"
CONTEXT_PARALLEL_SIZE="${CONTEXT_PARALLEL_SIZE-}"
EXPERT_MODEL_PARALLEL_SIZE="${EXPERT_MODEL_PARALLEL_SIZE-}"
EXPERT_TENSOR_PARALLEL_SIZE="${EXPERT_TENSOR_PARALLEL_SIZE-}"
ACTOR_NUM_NODES="${ACTOR_NUM_NODES-}"
ACTOR_NUM_GPUS_PER_NODE="${ACTOR_NUM_GPUS_PER_NODE-}"
COLOCATE="${COLOCATE-}"
ROLLOUT_NUM_GPUS="${ROLLOUT_NUM_GPUS:-}"
NUM_ROLLOUT="${NUM_ROLLOUT-}"
NUM_STEPS_PER_ROLLOUT="${NUM_STEPS_PER_ROLLOUT-}"
DUMP_DETAILS_DIR="${DUMP_DETAILS_DIR:-}"
SAVE_DEBUG_ROLLOUT_DATA="${SAVE_DEBUG_ROLLOUT_DATA:-}"
LOAD_DEBUG_ROLLOUT_DATA="${LOAD_DEBUG_ROLLOUT_DATA:-}"
LOAD_DEBUG_ROLLOUT_DATA_SUBSAMPLE="${LOAD_DEBUG_ROLLOUT_DATA_SUBSAMPLE:-}"
SAVE_DEBUG_TRAIN_DATA="${SAVE_DEBUG_TRAIN_DATA:-}"
REPORT_DEBUG_MEMORY_SNAPSHOTS="${REPORT_DEBUG_MEMORY_SNAPSHOTS:-False}"
ATTENTION_BACKEND="${ATTENTION_BACKEND-}"

if [ "$TT_LAUNCH_COMPILE_ONLY" = "1" ]; then
  GIT_HASH="${TT_RUN_GIT_HASH:-compile_only}"
else
  GIT_HASH="$(git -C "$REPO_ROOT" rev-parse HEAD 2>/dev/null || printf 'unknown')"
fi
export TT_RUN_GIT_HASH="$GIT_HASH"

if [ "${COLOCATE}" = "False" ] && [ -z "${ROLLOUT_NUM_GPUS}" ]; then
  ROLLOUT_NUM_GPUS="${ROLLOUT_NUM_GPUS_PER_ENGINE}"
fi

echo "[topology] actor_num_nodes=${ACTOR_NUM_NODES} actor_num_gpus_per_node=${ACTOR_NUM_GPUS_PER_NODE} rollout_num_gpus=${ROLLOUT_NUM_GPUS:-<colocate>} rollout_num_gpus_per_engine=${ROLLOUT_NUM_GPUS_PER_ENGINE} colocate=${COLOCATE} tensor_model_parallel_size=${TENSOR_MODEL_PARALLEL_SIZE} pipeline_model_parallel_size=${PIPELINE_MODEL_PARALLEL_SIZE} context_parallel_size=${CONTEXT_PARALLEL_SIZE} expert_model_parallel_size=${EXPERT_MODEL_PARALLEL_SIZE} expert_tensor_parallel_size=${EXPERT_TENSOR_PARALLEL_SIZE} num_rollout=${NUM_ROLLOUT} num_steps_per_rollout=${NUM_STEPS_PER_ROLLOUT}"
echo "[topology] sequence_parallel_enabled=${SEQUENCE_PARALLEL_ENABLED-} attention_backend=${ATTENTION_BACKEND}"
echo "[overrides] lora_enabled=${LORA_ENABLED:-<unset>} lora_target_modules=${LORA_TARGET_MODULES:-<default>}"
echo "[overrides] rollout_slime_args=${ROLLOUT_SLIME_ARGS:-<none>}"
echo "[overrides] optimizer_slime_args=${OPTIMIZER_SLIME_ARGS:-<none>}"
echo "[overrides] dump_details_dir=${DUMP_DETAILS_DIR:-<none>} save_debug_rollout_data=${SAVE_DEBUG_ROLLOUT_DATA:-<none>} load_debug_rollout_data=${LOAD_DEBUG_ROLLOUT_DATA:-<none>} report_debug_memory_snapshots=${REPORT_DEBUG_MEMORY_SNAPSHOTS}"

if [ "$TT_LAUNCH_COMPILE_ONLY" != "1" ]; then
  print_runtime_versions
fi

configure_cpu_backend_nproc() {
  # Read the same task YAML used by the evaluator, including frozen continuations.
  [ "${TT_LAUNCH_COMPILE_ONLY:-0}" != "1" ] || return 0
  local backend_type
  backend_type="$(python3 "$REPO_ROOT/scripts/config/cpu_backend_runtime.py" \
    --config "$CONFIG_YAML" --backend-type)" || return 1
  [ "$backend_type" = "slurm_bwrap" ] || return 0
  local soft_before hard_limit soft_after
  local minimum=65536
  soft_before="$(ulimit -Su)" || return 1
  hard_limit="$(ulimit -Hu)" || return 1
  if [ "$hard_limit" != "unlimited" ] && [ "$hard_limit" -lt "$minimum" ]; then
    echo "[limits] ERROR: slurm_bwrap requires nproc soft >= ${minimum}; inherited soft=${soft_before} hard=${hard_limit}. Raise the job's hard limit before launching." >&2
    return 1
  fi
  if [ "$soft_before" != "unlimited" ] && [ "$soft_before" -lt "$minimum" ]; then
    if ! ulimit -S -u "$minimum"; then
      echo "[limits] ERROR: unable to raise slurm_bwrap nproc soft limit from ${soft_before} to ${minimum} (hard=${hard_limit})" >&2
      return 1
    fi
  fi
  soft_after="$(ulimit -Su)" || return 1
  if [ "$soft_after" != "unlimited" ] && [ "$soft_after" -lt "$minimum" ]; then
    echo "[limits] ERROR: slurm_bwrap nproc soft limit remains ${soft_after}; minimum=${minimum}" >&2
    return 1
  fi
  echo "[limits] nproc backend=slurm_bwrap soft_before=${soft_before} soft=${soft_after} hard=${hard_limit} minimum=${minimum}"
}

# Set before Ray and the training process; their evaluator/Slurm worker
# descendants inherit it. Compilation and other execution backends are inert.
configure_cpu_backend_nproc || exit 1

if [ "$TT_LAUNCH_COMPILE_ONLY" != "1" ]; then
  NOFILE_SOFT_LIMIT_BEFORE="$(ulimit -Sn)"
  NOFILE_HARD_LIMIT="$(ulimit -Hn)"
  NOFILE_TARGET=1048576
  if [ "$NOFILE_HARD_LIMIT" != "unlimited" ] && [ "$NOFILE_HARD_LIMIT" -lt "$NOFILE_TARGET" ]; then
    NOFILE_TARGET="$NOFILE_HARD_LIMIT"
  fi
  if [ "$NOFILE_SOFT_LIMIT_BEFORE" != "unlimited" ] && [ "$NOFILE_SOFT_LIMIT_BEFORE" -lt "$NOFILE_TARGET" ]; then
    if ! ulimit -Sn "$NOFILE_TARGET"; then
      echo "[limits] WARNING: unable to raise nofile soft limit to ${NOFILE_TARGET}" >&2
    fi
  fi
  echo "[limits] nofile soft_before=${NOFILE_SOFT_LIMIT_BEFORE} soft=$(ulimit -Sn) hard=${NOFILE_HARD_LIMIT} target=${NOFILE_TARGET}"
  if [ -r /proc/sys/fs/file-nr ]; then
    FILE_NR_SNAPSHOT="$(tr '\t' ' ' < /proc/sys/fs/file-nr)"
    echo "[limits] file-nr allocated unused maximum: ${FILE_NR_SNAPSHOT}"
  else
    echo "[limits] file-nr unavailable"
  fi
fi

export TOKENIZERS_PARALLELISM=false

if [ "$TT_LAUNCH_COMPILE_ONLY" = "1" ]; then
    NVLINK_COUNT=0
    HAS_NVLINK=0
else
    NVLINK_COUNT=$(nvidia-smi topo -m 2>/dev/null | grep -o 'NV[0-9][0-9]*' | wc -l)
    if [ "$NVLINK_COUNT" -gt 0 ]; then
        HAS_NVLINK=1
    else
        HAS_NVLINK=0
    fi
fi
echo "NVLINK_COUNT: $NVLINK_COUNT"
echo "HAS_NVLINK: $HAS_NVLINK (detected $NVLINK_COUNT NVLink references)"

# shellcheck disable=SC1090
source "$MODEL_SCRIPT_PATH"
if [ -z "${DISTRIBUTED_ARGS+x}" ]; then
  DISTRIBUTED_ARGS=()
fi

MEGATRON_TO_HF_MODE="${MEGATRON_TO_HF_MODE:-raw}"
REF_LOAD_PATH="${SAVE_SHM_DIR}/${MODEL_ARTIFACT_NAME}_torch_dist"
if [ "$MEGATRON_TO_HF_MODE" = "bridge" ]; then
  REF_LOAD_PATH="${SAVE_SHM_DIR}/${MODEL_ARTIFACT_NAME}"
fi

# The resolved experiment/purpose YAML owns these scientific values.
# Empty expansions preserve execution of historical frozen argv; no new value
# is selected here when an old payload lacks a newly structured field.
ROLLOUT_BATCH_SIZE="${TT_GROUPS_PER_BATCH-}"
ROLLOUT_BATCH_SOURCE="TT_GROUPS_PER_BATCH"
ROLLOUT_GROUP_SIZE="${TT_GROUP_SIZE-}"
ROLLOUT_GROUP_SOURCE="TT_GROUP_SIZE"
OVER_SAMPLING_BATCH_SIZE="${TT_OVER_SAMPLING_BATCH_SIZE-}"
OVER_SAMPLING_BATCH_SOURCE="TT_OVER_SAMPLING_BATCH_SIZE"
MAX_CONCURRENT_EVALS="${TT_MAX_CONCURRENT_EVALS-}"
EVAL_CPUS_PER_TASK="${EVAL_CPUS_PER_TASK-}"
ROLLOUT_MAX_RESPONSE_LEN="${ROLLOUT_MAX_RESPONSE_LEN-}"
export EVAL_CPUS_PER_TASK
preflight_tt_global_batch_divisibility
echo "[eval] eval_cpus_per_task=${EVAL_CPUS_PER_TASK} max_concurrent_evals=${MAX_CONCURRENT_EVALS} rollout_batch_size=${ROLLOUT_BATCH_SIZE} n_samples_per_prompt=${ROLLOUT_GROUP_SIZE}"

IS_TT_DISCOVER=0
if [[ "${EXTRA_SLIME_ARGS:-}" =~ (^|[[:space:]])--evolving-gym-mode([=[:space:]])tt_discover($|[[:space:]]) ]]; then
  IS_TT_DISCOVER=1
fi
if [ "$IS_TT_DISCOVER" -eq 1 ]; then
  VALID_TT_PARENT_SELECTORS=" puct_hard_lineage puct_no_lineage lc_puct dft "
  if [ -z "${TT_PARENT_SELECTOR:-}" ]; then
    echo "ERROR: TTT-discover runs must set TT_PARENT_SELECTOR explicitly, e.g. TT_PARENT_SELECTOR=puct_hard_lineage." >&2
    exit 1
  fi
  case "${VALID_TT_PARENT_SELECTORS}" in
    *" ${TT_PARENT_SELECTOR} "*) ;;
    *)
      echo "ERROR: Unsupported TT_PARENT_SELECTOR=${TT_PARENT_SELECTOR}." >&2
      echo "Allowed selectors: puct_hard_lineage puct_no_lineage lc_puct dft" >&2
      exit 1
      ;;
  esac
  case "${TT_PARENT_SELECTOR}" in
    dft|puct_hard_lineage|puct_no_lineage|lc_puct)
      if [ "${TT_RESOLVED_LAUNCH:-0}" != "1" ] \
        && [ "$TT_LAUNCH_COMPILE_ONLY" != "1" ]; then
        echo "ERROR: canonical selectors can only be launched through python -m tools.tt_launch." >&2
        exit 1
      fi
      ;;
  esac
  TT_LEGACY_LINEAGE_ARGS="${EXTRA_SLIME_ARGS:-} ${ROLLOUT_SLIME_ARGS:-}"
  if [[ "${TT_LEGACY_LINEAGE_ARGS}" =~ (^|[[:space:]])--(no-)?tt-lineage-blocking($|[[:space:]]) ]]; then
    echo "ERROR: TTT-discover official launch uses TT_PARENT_SELECTOR, not --tt-lineage-blocking flags." >&2
    exit 1
  fi
  TT_PHASE1_MAX_TOKENS_EFFECTIVE="${TT_PHASE1_MAX_TOKENS-}"
  if ! is_positive_int "${ROLLOUT_MAX_RESPONSE_LEN}" || ! is_positive_int "${TT_PHASE1_MAX_TOKENS_EFFECTIVE}"; then
    echo "ERROR: TTT-discover requires positive integer ROLLOUT_MAX_RESPONSE_LEN and TT_PHASE1_MAX_TOKENS." >&2
    echo "Got ROLLOUT_MAX_RESPONSE_LEN=${ROLLOUT_MAX_RESPONSE_LEN}, TT_PHASE1_MAX_TOKENS=${TT_PHASE1_MAX_TOKENS_EFFECTIVE}." >&2
    exit 1
  fi
  if [ "${ROLLOUT_MAX_RESPONSE_LEN}" -lt "${TT_PHASE1_MAX_TOKENS_EFFECTIVE}" ]; then
    echo "ERROR: ROLLOUT_MAX_RESPONSE_LEN (${ROLLOUT_MAX_RESPONSE_LEN}) must be >= TT_PHASE1_MAX_TOKENS (${TT_PHASE1_MAX_TOKENS_EFFECTIVE}) for TTT-discover." >&2
    exit 1
  fi
fi

if [ "${LORA_ENABLED-}" = "True" ] && [ "$MEGATRON_TO_HF_MODE" != "bridge" ]; then
  echo "ERROR: LORA_ENABLED=True requires MEGATRON_TO_HF_MODE=bridge."
  exit 1
fi

CKPT_ARGS=(
   --megatron-to-hf-mode "${MEGATRON_TO_HF_MODE}"
   --hf-checkpoint "${SAVE_SHM_DIR}/${MODEL_ARTIFACT_NAME}"
   --ref-load "${REF_LOAD_PATH}"
   --load "${CKPT_DIR}/"
   --save "${CKPT_DIR}/"
)
# Omitting the native flag gives save_interval=None, including the last rollout.
# A large positive interval would still save at the final rollout.
if [ "${SAVE_INTERVAL-}" != "none" ]; then
  CKPT_ARGS+=(--save-interval "${SAVE_INTERVAL-}")
fi
if [ "${TT_CHECKPOINT_ENABLED:-0}" = "1" ]; then
  CKPT_ARGS+=(--tt-checkpoint-enabled)
fi
if [ -n "${TT_RESUME_CHECKPOINT:-}" ]; then
  CKPT_ARGS+=(--tt-resume-checkpoint "${TT_RESUME_CHECKPOINT}")
fi
if [ -n "${TT_CHECKPOINT_STOP_AFTER:-}" ]; then
  CKPT_ARGS+=(--tt-checkpoint-stop-after "${TT_CHECKPOINT_STOP_AFTER}")
fi

if [ -n "${SAVE_HF_PATH:-}" ]; then
  CKPT_ARGS+=(--save-hf "${SAVE_HF_PATH}")
fi

ROLLOUT_ARGS=(
  --disable-rollout-global-dataset
  --data-source-path slime.rollout.data_source.RolloutDataSourceWithBuffer
  --evolving-gym
  --evolving-gym-initial-program "${INITIAL_PROGRAM}"
  --evolving-gym-evaluator-file "${EVALUATOR_FILE}"
  --evolving-gym-config-path "${CONFIG_YAML}"
  --evolving-gym-max-concurrent-evals "${MAX_CONCURRENT_EVALS}"
  --evolving-gym-log-prompts
  --evolving-gym-record
  --evolving-gym-record-dir "${RECORD_PATH}"
  --evolving-gym-seed ${SEED}
  --evolving-gym-reward-process-type "${REWARD_PROCESS_TYPE}"
  --apply-chat-template
  --rm-type evolving-gym
  --reward-key reward
  --num-rollout "${NUM_ROLLOUT}"
  --rollout-batch-size "${ROLLOUT_BATCH_SIZE}"
  --n-samples-per-prompt "${ROLLOUT_GROUP_SIZE}"
  --rollout-max-response-len "${ROLLOUT_MAX_RESPONSE_LEN}"
  --rollout-temperature "${ROLLOUT_TEMPERATURE-}"
  --over-sampling-batch-size "${OVER_SAMPLING_BATCH_SIZE}"
  --num-steps-per-rollout "${NUM_STEPS_PER_ROLLOUT}"
  --wandb-always-use-train-step
  --balance-data
)

if [ -n "${TT_SAMPLING_PROFILE:-}" ]; then
  if [ "${MODEL_ID:-}" != "qwen38_27b" ] || [ "$TT_SAMPLING_PROFILE" != "qwen38_thinking" ]; then
    echo "ERROR: TT_SAMPLING_PROFILE requires Qwen3.8-27B and qwen38_thinking" >&2
    exit 2
  fi
  # Both generation phases inherit the configured temperature and this
  # explicitly selected model sampling profile.
  ROLLOUT_ARGS+=(--rollout-top-p 0.95 --rollout-top-k 20)
fi

if [ -n "${MODEL_RENDERER_STYLE:-}" ]; then
  ROLLOUT_ARGS+=(--tt-renderer-style "${MODEL_RENDERER_STYLE}")
fi
if [ -n "${TT_CONTEXT_WINDOW:-}" ]; then
  ROLLOUT_ARGS+=(--tt-context-window "${TT_CONTEXT_WINDOW}")
fi
if [ -n "${TT_CONTEXT_BUFFER:-}" ]; then
  ROLLOUT_ARGS+=(--tt-context-buffer "${TT_CONTEXT_BUFFER}")
fi

case "${TT_EVIDENCE_ENABLED:-True}" in
  True|true)
    ROLLOUT_ARGS+=(--tt-execution-evidence-v2-enabled)
    ;;
  False|false) ;;
  *) echo "ERROR: TT_EVIDENCE_ENABLED must be a YAML boolean." >&2; exit 1 ;;
esac
case "${TT_GPU_PHASED_VERIFIER:-False}" in
  True)
    if [ "${TT_RESOLVED_LAUNCH:-0}" != "1" ] && [ "$TT_LAUNCH_COMPILE_ONLY" != "1" ]; then
      echo "ERROR: TT_GPU_PHASED_VERIFIER is launcher-owned." >&2
      exit 1
    fi
    SLIME_PG_CPU_PER_BUNDLE="3.0"
    ROLLOUT_ARGS+=(--tt-gpu-phased-verifier)
    ;;
  False|"")
    ;;
  *)
    echo "ERROR: TT_GPU_PHASED_VERIFIER must be canonical True or False." >&2
    exit 1
    ;;
esac
if [ -n "${TT_PARENT_SELECTOR:-}" ]; then
  ROLLOUT_ARGS+=(--tt-parent-selector "${TT_PARENT_SELECTOR}")
fi
if [ -n "${TT_PUCT_C:-}" ]; then
  ROLLOUT_ARGS+=(--tt-puct-c "${TT_PUCT_C}")
fi
if [ -n "${TT_PUCT_NORMALIZATION:-}" ]; then
  ROLLOUT_ARGS+=(--tt-puct-normalization "${TT_PUCT_NORMALIZATION}")
fi
if [ -n "${TT_LINEAGE_WEIGHTING:-}" ]; then
  ROLLOUT_ARGS+=(--tt-lineage-weighting "${TT_LINEAGE_WEIGHTING}")
fi
if [ -n "${TT_ALLOCATION_TYPE:-}" ]; then
  ROLLOUT_ARGS+=(--tt-allocation-type "${TT_ALLOCATION_TYPE}")
fi
if [ -n "${TT_LC_LAMBDA:-}" ]; then
  ROLLOUT_ARGS+=(--tt-lc-lambda "${TT_LC_LAMBDA}")
fi
if [ -n "${TT_ALLOCATION_LAMBDA_POLICY_JSON:-}" ]; then
  ROLLOUT_ARGS+=(--tt-allocation-lambda-policy-json "${TT_ALLOCATION_LAMBDA_POLICY_JSON}")
fi
if [ -n "${TT_DFT_R_TARGET:-}" ]; then
  ROLLOUT_ARGS+=(--tt-dft-r-target "${TT_DFT_R_TARGET}")
fi
if [ -n "${TT_DFT_FRONTIER_PRIOR_C:-}" ]; then
  ROLLOUT_ARGS+=(--tt-dft-frontier-prior-c "${TT_DFT_FRONTIER_PRIOR_C}")
fi
if [ -n "${DUMP_DETAILS_DIR}" ]; then
  ROLLOUT_ARGS+=(--dump-details "${DUMP_DETAILS_DIR}")
fi
if [ "${TT_GENERATION_DIAGNOSTICS:-0}" = "1" ]; then
  ROLLOUT_ARGS+=(--tt-generation-diagnostics-dir "${TT_GENERATION_DIAGNOSTICS_DIR}")
fi
if [ -n "${SAVE_DEBUG_ROLLOUT_DATA}" ]; then
  ROLLOUT_ARGS+=(--save-debug-rollout-data "${SAVE_DEBUG_ROLLOUT_DATA}")
fi
if [ -n "${LOAD_DEBUG_ROLLOUT_DATA}" ]; then
  ROLLOUT_ARGS+=(--load-debug-rollout-data "${LOAD_DEBUG_ROLLOUT_DATA}")
fi
if [ -n "${LOAD_DEBUG_ROLLOUT_DATA_SUBSAMPLE}" ]; then
  ROLLOUT_ARGS+=(--load-debug-rollout-data-subsample "${LOAD_DEBUG_ROLLOUT_DATA_SUBSAMPLE}")
fi
if [ -n "${SAVE_DEBUG_TRAIN_DATA}" ]; then
  ROLLOUT_ARGS+=(--save-debug-train-data "${SAVE_DEBUG_TRAIN_DATA}")
fi

ROLLOUT_OVERRIDE_ARGS=()
if [ -n "${ROLLOUT_SLIME_ARGS:-}" ]; then
  # shellcheck disable=SC2206
  ROLLOUT_OVERRIDE_ARGS=(${ROLLOUT_SLIME_ARGS})
  ROLLOUT_ARGS+=("${ROLLOUT_OVERRIDE_ARGS[@]}")
fi

PERF_ARGS=(
  --tensor-model-parallel-size "${TENSOR_MODEL_PARALLEL_SIZE}"
  --pipeline-model-parallel-size "${PIPELINE_MODEL_PARALLEL_SIZE}"
  --context-parallel-size "${CONTEXT_PARALLEL_SIZE}"
  --expert-model-parallel-size "${EXPERT_MODEL_PARALLEL_SIZE}"
  --expert-tensor-parallel-size "${EXPERT_TENSOR_PARALLEL_SIZE}"
)
case "${TT_RECOMPUTE_GRANULARITY-}" in
  full)
    PERF_ARGS+=(--recompute-granularity full
      --recompute-method "${TT_RECOMPUTE_METHOD-}"
      --recompute-num-layers "${TT_RECOMPUTE_NUM_LAYERS-}")
    ;;
  selective|none)
    if [ -n "${TT_RECOMPUTE_METHOD:-}${TT_RECOMPUTE_NUM_LAYERS:-}" ]; then
      echo "TT_RECOMPUTE_METHOD/NUM_LAYERS apply only to full; use YAML null otherwise" >&2
      exit 1
    fi
    if [ "${TT_RECOMPUTE_GRANULARITY}" = "selective" ]; then
      PERF_ARGS+=(--recompute-granularity selective)
    fi
    ;;
  "")
    # Historical payloads execute their frozen argv below. They need not gain
    # a newly required YAML field merely to pass unused argv reconstruction.
    if [ "$TT_LAUNCH_COMPILE_ONLY" = "1" ] || [ -z "$TT_RESOLVED_ARGV_FILE" ]; then
      echo "TT_RECOMPUTE_GRANULARITY must be explicitly configured" >&2
      exit 1
    fi
    ;;
  *) echo "TT_RECOMPUTE_GRANULARITY must be full, selective or none" >&2; exit 1 ;;
esac
PERF_ARGS+=(--use-dynamic-batch-size --max-tokens-per-gpu "${TT_TRAIN_MAX_TOKENS_PER_GPU-}")
if [ -n "${TT_LOG_PROBS_MAX_TOKENS_PER_GPU:-}" ]; then
  PERF_ARGS+=(--log-probs-max-tokens-per-gpu "${TT_LOG_PROBS_MAX_TOKENS_PER_GPU}")
fi

if [ "${SEQUENCE_PARALLEL_ENABLED-}" = "True" ]; then
  PERF_ARGS+=(--sequence-parallel)
fi

POLICY_ARGS=(
  --advantage-estimator "${TRAIN_ADVANTAGE_ESTIMATOR-}"
  --entropy-coef "${TRAIN_ENTROPY_COEF-}"
  --eps-clip "${TRAIN_EPS_CLIP-}"
  --eps-clip-high "${TRAIN_EPS_CLIP_HIGH-}"
  --kl-coef "${KL_COEF-}"
  --use-tis
)
if [ "$IS_TT_DISCOVER" -eq 1 ]; then
  POLICY_ARGS+=(--tt-phase1-max-tokens "${TT_PHASE1_MAX_TOKENS-}"
    --use-dynamic-global-batch-size)
fi

OPTIMIZER_ARGS=(
  --optimizer "${TRAIN_OPTIMIZER-}"
  --lr "${TRAIN_LR-}"
  --lr-decay-style "${TRAIN_LR_DECAY_STYLE-}"
  --weight-decay "${TRAIN_WEIGHT_DECAY-}"
  --adam-beta1 "${TRAIN_ADAM_BETA1-}"
  --adam-beta2 "${TRAIN_ADAM_BETA2-}"
  --adam-eps "${TRAIN_ADAM_EPS-}"
  --optimizer-cpu-offload
  --overlap-cpu-optimizer-d2h-h2d
  --use-precision-aware-optimizer
)

OPTIMIZER_OVERRIDE_ARGS=()
if [ -n "${OPTIMIZER_SLIME_ARGS:-}" ]; then
  # shellcheck disable=SC2206
  OPTIMIZER_OVERRIDE_ARGS=(${OPTIMIZER_SLIME_ARGS})
  OPTIMIZER_ARGS+=("${OPTIMIZER_OVERRIDE_ARGS[@]}")
fi

WANDB_GROUP_FINAL="$(resolve_wandb_group_name)"
WANDB_ARGS=(
  --use-wandb
  --wandb-project "${WANDB_PROJECT}"
  --wandb-group "${WANDB_GROUP_FINAL}"
)

if [[ -n "${WANDB_ENTITY:-}" ]]; then
  WANDB_ARGS+=(--wandb-team "${WANDB_ENTITY}")
fi

SGLANG_ARGS=(
  --rollout-num-gpus-per-engine "${ROLLOUT_NUM_GPUS_PER_ENGINE}"
  --sglang-mem-fraction-static "${TT_SGLANG_MEM_FRACTION_STATIC}"
  --sglang-server-concurrency "${TT_SGLANG_SERVER_CONCURRENCY-}"
  --sglang-cuda-graph-bs 1 2 4 8 $(seq 16 8 256)
)
if [ -n "${TT_SGLANG_ROUTER_POLICY:-}" ]; then
  SGLANG_ARGS+=(--sglang-router-policy "${TT_SGLANG_ROUTER_POLICY}")
fi
if [ -n "${TT_SGLANG_MAMBA_FULL_MEMORY_RATIO:-}" ]; then
  # Optional cache partition override; unset preserves the backend default.
  SGLANG_ARGS+=(--sglang-mamba-full-memory-ratio "${TT_SGLANG_MAMBA_FULL_MEMORY_RATIO}")
fi
case "${MODEL_ID:-}" in
  qwen3_8b|qwen38_27b)
    # The same configured window must reach both training and serving.
    SGLANG_ARGS+=(--sglang-context-length "${TT_CONTEXT_WINDOW-}")
    ;;
esac
TRAIN_ACTOR_ENV_ARGS=()
if [ -n "${TT_TRAINING_ACCEPTANCE:-}" ] && {
  [ "${MODEL_ID:-}" != "qwen38_27b" ] || [ "$TT_TRAINING_ACCEPTANCE" != "1" ];
}; then
  echo "ERROR: TT_TRAINING_ACCEPTANCE requires Qwen3.8-27B and value 1" >&2
  exit 2
fi
if [ "${TT_BRIDGE060_RUNTIME:-0}" = "1" ]; then
  export TORCHINDUCTOR_COMPILE_THREADS=1 CUDA_DEVICE_MAX_CONNECTIONS=1 GOMAXPROCS=2
  TRAIN_ACTOR_ENV_ARGS=(
    --train-env-vars
    '{"BRIDGE060_IPC_PRIVATE_POOL":"1","CUDA_DEVICE_MAX_CONNECTIONS":"1","GOMAXPROCS":"2","TORCHINDUCTOR_COMPILE_THREADS":"1","TT_BRIDGE060_RUNTIME":"1"}'
  )
  SGLANG_ARGS+=(--sglang-enable-metrics)
  # Qwen3's breakable prefill graph conflicts with colocated memory saving.
  # Run prefill eagerly while preserving decode graphs and offload.
  SGLANG_ARGS+=(--sglang-disable-prefill-cuda-graph)
fi
case "${MODEL_ID:-}" in
  qwen38_27b)
    export TORCHINDUCTOR_COMPILE_THREADS=1
    # Ray workers inherit the head's environment, not later driver exports.
    export CUDA_DEVICE_MAX_CONNECTIONS=1
    # Bound wandb-core's Go parallelism on the many-core training node.
    export GOMAXPROCS=2
    # Pinned SGLang defaults Qwen3.8 prefill to a breakable CUDA graph,
    # which cannot participate in colocated rollout memory saving.  Keep the
    # decode graph and memory saver, but run prefill eagerly.
    SGLANG_ARGS+=(--sglang-disable-prefill-cuda-graph)
    # Allocate Bridge weight-export buckets from an isolated IPC pool. Passing
    # this through Slime's actor runtime env keeps the compatibility behavior
    # model-scoped; existing Qwen3 actors retain their current path.
    TRAIN_ACTOR_ENV_ARGS=(
      --train-env-vars
      '{"BRIDGE060_QWEN38_IPC_PRIVATE_POOL":"1","CUDA_DEVICE_MAX_CONNECTIONS":"1","GOMAXPROCS":"2","TORCHINDUCTOR_COMPILE_THREADS":"1"}'
    )
    if [ "${TT_TRAINING_ACCEPTANCE:-0}" = "1" ]; then
      # Diagnostics only: keep model-specific runtime checks separate.
      TRAIN_ACTOR_ENV_ARGS=(
        --train-env-vars
        '{"BRIDGE060_QWEN38_IPC_PRIVATE_POOL":"1","CUDA_DEVICE_MAX_CONNECTIONS":"1","GOMAXPROCS":"2","TORCHINDUCTOR_COMPILE_THREADS":"1","TT_TRAINING_ACCEPTANCE":"1"}'
      )
      SGLANG_ARGS+=(--sglang-enable-metrics)
    fi
    ;;
esac
if [ -n "${ROLLOUT_NUM_GPUS}" ]; then
  SGLANG_ARGS+=(--rollout-num-gpus "${ROLLOUT_NUM_GPUS}")
fi

MISC_ARGS=(
  ${DEBUG_ROLLOUT_ONLY}
  --seed ${SEED}
  --attention-dropout "${TRAIN_ATTENTION_DROPOUT-}"
  --hidden-dropout "${TRAIN_HIDDEN_DROPOUT-}"
  --accumulate-allreduce-grads-in-fp32
  --attention-softmax-in-fp32
  --attention-backend "${ATTENTION_BACKEND}"
)
if [ "${REPORT_DEBUG_MEMORY_SNAPSHOTS}" = "True" ]; then
  MISC_ARGS+=(--report-debug-memory-snapshots)
fi
if [ "${USE_PYTORCH_PROFILER:-False}" = "True" ]; then
  MISC_ARGS+=(--use-pytorch-profiler)
fi
if [ -n "${PROFILE_STEP_START:-}" ]; then
  MISC_ARGS+=(--profile-step-start "$PROFILE_STEP_START")
fi
if [ -n "${PROFILE_STEP_END:-}" ]; then
  MISC_ARGS+=(--profile-step-end "$PROFILE_STEP_END")
fi
if [ -n "${PROFILE_RANKS:-}" ]; then
  read -r -a PROFILE_RANK_VALUES <<< "$PROFILE_RANKS"
  MISC_ARGS+=(--profile-ranks "${PROFILE_RANK_VALUES[@]}")
fi
if [ -n "${TENSORBOARD_DIR:-}" ]; then
  MISC_ARGS+=(--tensorboard-dir "$TENSORBOARD_DIR")
fi
if [ "${PYTORCH_PROFILER_COLLECT_SHAPES:-False}" = "True" ]; then
  MISC_ARGS+=(--pytorch-profiler-collect-shapes)
fi
if [ "${PYTORCH_PROFILER_COLLECT_CALLSTACK:-False}" = "True" ]; then
  MISC_ARGS+=(--pytorch-profiler-collect-callstack)
fi

EXTRA_ARGS=()
if [ -n "${EXTRA_SLIME_ARGS:-}" ]; then
  # shellcheck disable=SC2206
  EXTRA_ARGS=(${EXTRA_SLIME_ARGS})
fi

LORA_ARGS=()
if [ "${LORA_ENABLED-}" = "True" ]; then
  LORA_ARGS=(
    --use-lora
    --lora-dim "${LORA_DIM-}"
    --lora-alpha "${LORA_ALPHA-}"
    --lora-dropout "${LORA_DROPOUT-}"
  )

  if [ -n "${LORA_TARGET_MODULES:-}" ]; then
    read -r -a LORA_TARGET_MODULES_ARR <<< "${LORA_TARGET_MODULES}"
    if [ "${#LORA_TARGET_MODULES_ARR[@]}" -gt 0 ]; then
      LORA_ARGS+=(--lora-target-modules "${LORA_TARGET_MODULES_ARR[@]}")
    fi
  fi
fi

if [ "${#LORA_ARGS[@]}" -gt 0 ]; then
  echo "[lora] args=${LORA_ARGS[*]}"
else
  echo "[lora] args=<none>"
fi

export MASTER_ADDR=${MASTER_ADDR:-"127.0.0.1"}
TRAIN_LAYOUT_ARGS=(
  --actor-num-nodes "${ACTOR_NUM_NODES}"
  --actor-num-gpus-per-node "${ACTOR_NUM_GPUS_PER_NODE}"
)
if [ "$GPU_PHASED_JOB_SCOPED_RAY" = "1" ]; then
  TRAIN_LAYOUT_ARGS+=(--num-gpus-per-node "${NUM_GPUS_PER_NODE}")
fi
if [ "${COLOCATE}" = "True" ]; then
  TRAIN_LAYOUT_ARGS+=(--colocate)
fi

FINAL_TRAIN_ARGV=(
  "$REPO_ROOT/train.py"
  "${TRAIN_LAYOUT_ARGS[@]}"
  "${MODEL_ARGS[@]}"
  "${CKPT_ARGS[@]}"
  "${ROLLOUT_ARGS[@]}"
  "${OPTIMIZER_ARGS[@]}"
  "${POLICY_ARGS[@]}"
  "${LORA_ARGS[@]}"
  "${DISTRIBUTED_ARGS[@]}"
  "${WANDB_ARGS[@]}"
  "${PERF_ARGS[@]}"
  "${SGLANG_ARGS[@]}"
  "${MISC_ARGS[@]}"
  "${TRAIN_ACTOR_ENV_ARGS[@]}"
  "${EXTRA_ARGS[@]}"
)

if [ "${TT_RESOLVED_LAUNCH:-0}" != "1" ] && [ "$TT_LAUNCH_COMPILE_ONLY" != "1" ]; then
  for ((token_index = 0; token_index < ${#FINAL_TRAIN_ARGV[@]}; token_index++)); do
    token="${FINAL_TRAIN_ARGV[$token_index]}"
    if [ "$token" = "--tt-parent-selector" ]; then
      case "${FINAL_TRAIN_ARGV[$((token_index + 1))]:-}" in
        dft|puct_hard_lineage|puct_no_lineage|lc_puct)
          echo "ERROR: canonical selectors can only be launched through python -m tools.tt_launch." >&2
          exit 1
          ;;
      esac
    fi
    case "$token" in
      --tt-parent-selector=dft|--tt-parent-selector=puct_hard_lineage|--tt-parent-selector=puct_no_lineage|--tt-parent-selector=lc_puct)
        echo "ERROR: canonical selectors can only be launched through python -m tools.tt_launch." >&2
        exit 1
        ;;
    esac
  done
fi

if [ "$TT_LAUNCH_COMPILE_ONLY" = "1" ]; then
  printf '\0TT_LAUNCH_ARGV_V1\0'
  printf '%s\0' "${FINAL_TRAIN_ARGV[@]}"
  exit 0
fi

# Megatron-LM also ships a regular top-level ``tools`` package. Qwen3.8 uses
# repository-owned ``tools.*`` runtime hooks, so the repository root must stay
# ahead of Megatron in every Ray worker's import path. Other model runtimes keep
# their established ordering.
if [ "${MODEL_ID:-}" = "qwen38_27b" ] || [ "${TT_BRIDGE060_RUNTIME:-0}" = "1" ]; then
  if [ -z "${SCRATCH_BASE:-}" ] || [ -z "${SLIME_ENV_NAME:-}" ] || [ -z "${SLURM_JOB_ID:-}" ]; then
    echo "ERROR: Qwen3.8 requires SCRATCH_BASE, SLIME_ENV_NAME, and SLURM_JOB_ID for its writable SGLang caches." >&2
    exit 2
  fi
  export SGLANG_CACHE_DIR="${SCRATCH_BASE}/.cache/sglang/${SLIME_ENV_NAME}/jobs/${SLURM_JOB_ID}"
  export SGLANG_JIT_CACHE_DIR="${SCRATCH_BASE}/.cache/sglang/${SLIME_ENV_NAME}/jit"
  mkdir -p "${SGLANG_CACHE_DIR}" "${SGLANG_JIT_CACHE_DIR}"
  TT_RUNTIME_PYTHONPATH="$REPO_ROOT:$REPO_ROOT/openevolve_adapted:$MEGATRON_RUNTIME_DIR:${PYTHONPATH:-}"
else
  TT_RUNTIME_PYTHONPATH="$REPO_ROOT/openevolve_adapted:$MEGATRON_RUNTIME_DIR:${PYTHONPATH:-}"
fi

# Avoid a burst of idle CPU workers exhausting native threads at driver startup.
# Set this before Ray starts; workers needed by actual tasks still start on demand.
if [ "${MODEL_ID:-}" = "qwen3_8b" ] || [ "${MODEL_ID:-}" = "qwen38_27b" ]; then
  export RAY_prestart_worker_first_driver=0
  if [ "${SLIME_SCRIPT_EXTERNAL_RAY}" != "1" ]; then
    source "$REPO_ROOT/scripts/ray_runtime.sh"
    configure_tt_ray_runtime || exit "$?"
    trap finish_tt_ray_runtime EXIT
  fi
fi

# Phased and Qwen3.8 Ray workers inherit their import path from the Ray head.
# Export the repo-local runtime packages before starting that process.
if [ "$GPU_PHASED_JOB_SCOPED_RAY" = "1" ] || [ "${MODEL_ID:-}" = "qwen38_27b" ] || [ "${TT_BRIDGE060_RUNTIME:-0}" = "1" ]; then
  export PYTHONPATH="$TT_RUNTIME_PYTHONPATH"
fi

if [ "${SLIME_SCRIPT_EXTERNAL_RAY}" != "1" ]; then
  if [ "$GPU_PHASED_JOB_SCOPED_RAY" = "1" ]; then
    # Ray appends a long session/sockets path below this root.  Keep the root
    # short enough for Linux's 107-byte AF_UNIX path limit while retaining a
    # job-identifiable, collision-free directory.
    RAY_TMP_DIR="$(mktemp -d "/tmp/r.${SLURM_JOB_ID}.XXXXXX")"
    acquire_gpu_phased_ray_port_lease
    if ! declare -F finish_tt_ray_runtime >/dev/null; then
      trap release_gpu_phased_ray_port_lease EXIT
    fi
    echo "[ray] phased job-scoped temp dir: ${RAY_TMP_DIR}"
    echo "[ray] phased job-scoped port slot: ${RAY_PORT_RANGE_SLOT}"
    echo "[ray] phased job-scoped address: ${MASTER_ADDR}:${RAY_HEAD_PORT}"
    echo "[ray] phased job-scoped client-server address: ${MASTER_ADDR}:${RAY_CLIENT_SERVER_PORT}"
    echo "[ray] phased job-scoped dashboard-agent address: ${MASTER_ADDR}:${RAY_DASHBOARD_AGENT_LISTEN_PORT}"
    echo "[ray] phased job-scoped application ports: ${TT_GPU_PHASED_APP_PORT_MIN}-${TT_GPU_PHASED_APP_PORT_MAX}"
    echo "[ray] phased job-scoped worker ports: ${RAY_WORKER_PORT_MIN}-${RAY_WORKER_PORT_MAX}"
    ray start --head \
      --node-ip-address "${MASTER_ADDR}" \
      --port "${RAY_HEAD_PORT}" \
      --object-manager-port "${RAY_OBJECT_MANAGER_PORT}" \
      --node-manager-port "${RAY_NODE_MANAGER_PORT}" \
      --min-worker-port "${RAY_WORKER_PORT_MIN}" \
      --max-worker-port "${RAY_WORKER_PORT_MAX}" \
      --num-gpus "${NUM_GPUS_PER_NODE}" \
      --num-cpus "${SLURM_CPUS_PER_TASK}" \
      --temp-dir "${RAY_TMP_DIR}" \
      --disable-usage-stats \
      --include-dashboard=false \
      --dashboard-port "${RAY_DASHBOARD_PORT}" \
      --ray-client-server-port "${RAY_CLIENT_SERVER_PORT}" \
      --dashboard-agent-listen-port "${RAY_DASHBOARD_AGENT_LISTEN_PORT}" \
      --dashboard-agent-grpc-port "${RAY_DASHBOARD_AGENT_GRPC_PORT}" \
      --runtime-env-agent-port "${RAY_RUNTIME_ENV_AGENT_PORT}" \
      --metrics-export-port "${RAY_METRICS_EXPORT_PORT}" \
      --redis-shard-ports "${RAY_REDIS_SHARD_PORT}" \
      {RAY_PORT_RANGE_LOCK_FD}>&-
    export RAY_ADDRESS="${MASTER_ADDR}:${RAY_HEAD_PORT}"
  elif [ "${MODEL_ID:-}" = "qwen38_27b" ] || [ "${TT_BRIDGE060_RUNTIME:-0}" = "1" ]; then
    # Reuse the host-wide Ray lease without enabling phased application ports
    # or changing the frozen training argv. The EXIT hook archives this root.
    RAY_TMP_DIR="$(mktemp -d "/tmp/r.${SLURM_JOB_ID}.XXXXXX")"
    acquire_gpu_phased_ray_port_lease
    unset TT_GPU_PHASED_APP_PORT_MIN TT_GPU_PHASED_APP_PORT_MAX TT_GPU_PHASED_TRAIN_MASTER_PORT
    echo "[ray] Bridge job-scoped temp dir: ${RAY_TMP_DIR}"
    echo "[ray] Bridge job-scoped port slot: ${RAY_PORT_RANGE_SLOT}"
    ray start --head \
      --node-ip-address "${MASTER_ADDR}" \
      --port "${RAY_HEAD_PORT}" \
      --object-manager-port "${RAY_OBJECT_MANAGER_PORT}" \
      --node-manager-port "${RAY_NODE_MANAGER_PORT}" \
      --min-worker-port "${RAY_WORKER_PORT_MIN}" \
      --max-worker-port "${RAY_WORKER_PORT_MAX}" \
      --num-gpus "${GPUS_PER_NODE}" \
      --num-cpus "${SLURM_CPUS_PER_TASK}" \
      --temp-dir "${RAY_TMP_DIR}" \
      --disable-usage-stats \
      --include-dashboard=false \
      --dashboard-port "${RAY_DASHBOARD_PORT}" \
      --ray-client-server-port "${RAY_CLIENT_SERVER_PORT}" \
      --dashboard-agent-listen-port "${RAY_DASHBOARD_AGENT_LISTEN_PORT}" \
      --dashboard-agent-grpc-port "${RAY_DASHBOARD_AGENT_GRPC_PORT}" \
      --runtime-env-agent-port "${RAY_RUNTIME_ENV_AGENT_PORT}" \
      --metrics-export-port "${RAY_METRICS_EXPORT_PORT}" \
      --redis-shard-ports "${RAY_REDIS_SHARD_PORT}" \
      {RAY_PORT_RANGE_LOCK_FD}>&- || exit "$?"
    export RAY_ADDRESS="${MASTER_ADDR}:${RAY_HEAD_PORT}"
    echo "[ray] Bridge driver address: ${RAY_ADDRESS}"
  else
    echo "ERROR: unsupported formal Ray runtime" >&2
    exit 2
  fi
else
  echo "[ray] using pre-existing external ray cluster at MASTER_ADDR=${MASTER_ADDR}"
fi

export TRITON_DISABLE=1

export FAST_MOUNT=$SAVE_PATH/fast_mount
export HF_DATASETS_CACHE=$FAST_MOUNT/hf/datasets
export DATASETS_CACHE=$HF_DATASETS_CACHE
export DATASETS_TMPDIR=$FAST_MOUNT/tmp
export PYARROW_TMP_DIR=$FAST_MOUNT/tmp

mkdir -p "$HF_DATASETS_CACHE" "$DATASETS_TMPDIR"
echo "[disk] HF_DATASETS_CACHE=$HF_DATASETS_CACHE TMPDIR=$TMPDIR"

if [ "$GPU_PHASED_JOB_SCOPED_RAY" != "1" ]; then
  export PYTHONPATH="$TT_RUNTIME_PYTHONPATH"
fi
export CUDA_DEVICE_MAX_CONNECTIONS="1"
export NCCL_NVLS_ENABLE="${HAS_NVLINK}"
export DATASETS_CACHE="${HF_DATASETS_CACHE}"
export WANDB_GROUP="${WANDB_GROUP_FINAL}"
export SLIME_PG_CPU_PER_BUNDLE="${SLIME_PG_CPU_PER_BUNDLE-}"

run_tt_train_driver() {
  if [ -n "$TT_RESOLVED_ARGV_FILE" ]; then
    if [ ! -f "$TT_RESOLVED_ARGV_FILE" ]; then
      echo "ERROR: resolved train argv file not found: $TT_RESOLVED_ARGV_FILE" >&2
      exit 1
    fi
    RESOLVED_TRAIN_ARGV=()
    while IFS= read -r -d '' token; do
      RESOLVED_TRAIN_ARGV+=("$token")
    done < "$TT_RESOLVED_ARGV_FILE"
    if [ "${#RESOLVED_TRAIN_ARGV[@]}" -eq 0 ] || [ "${RESOLVED_TRAIN_ARGV[0]}" != "$REPO_ROOT/train.py" ]; then
      echo "ERROR: resolved train argv is empty or bound to a different train.py" >&2
      exit 1
    fi
    python3 "${RESOLVED_TRAIN_ARGV[@]}"
  else
    python3 "$REPO_ROOT/train.py" \
      ${TRAIN_LAYOUT_ARGS[@]} \
      ${MODEL_ARGS[@]} \
      ${CKPT_ARGS[@]} \
      ${ROLLOUT_ARGS[@]} \
      ${OPTIMIZER_ARGS[@]} \
      ${POLICY_ARGS[@]} \
      ${LORA_ARGS[@]} \
      ${DISTRIBUTED_ARGS[@]} \
      ${WANDB_ARGS[@]} \
      ${PERF_ARGS[@]} \
      ${SGLANG_ARGS[@]} \
      ${MISC_ARGS[@]} \
      "${TRAIN_ACTOR_ENV_ARGS[@]}" \
      ${EXTRA_ARGS[@]}
  fi
}

set +e
if [ -n "${RAY_PORT_RANGE_LOCK_FD:-}" ]; then
  # Only this shell owns the port-range lease.  Ray daemons and the long-lived
  # training driver must not keep it alive if Slurm terminates the shell.
  run_tt_train_driver {RAY_PORT_RANGE_LOCK_FD}>&-
else
  run_tt_train_driver
fi
TRAIN_EXIT_CODE=$?
set -e

if declare -F finish_tt_ray_runtime >/dev/null; then
  # Keep the EXIT hook: archive before Slurm removes the node-local /tmp.
  exit "$TRAIN_EXIT_CODE"
fi
release_gpu_phased_ray_port_lease
trap - EXIT
exit "$TRAIN_EXIT_CODE"
