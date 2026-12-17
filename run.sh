#!/bin/bash
# Modified from the version distributed with ThetaEvolve for Discovery Frontier.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
TT_RESOLVED_LAUNCH="${TT_RESOLVED_LAUNCH:-0}"
PYTHON_BIN=""
TOKEN_ENV_HELPER="$SCRIPT_DIR/scripts/config/load_token_env.sh"

if [ "$TT_RESOLVED_LAUNCH" != "1" ]; then
    echo "ERROR: run.sh only accepts a validated resolved-launch payload." >&2
    exit 1
fi

if [ ! -f "$TOKEN_ENV_HELPER" ]; then
    echo "ERROR: Token env helper not found: $TOKEN_ENV_HELPER"
    exit 1
fi
# shellcheck disable=SC1090
source "$TOKEN_ENV_HELPER"
REQUIRED_CONFIG_KEYS=(
    SAVE_PATH
    MODEL_ID
    MODEL_HUB_REPO_ID
    MODEL_LOCAL_ARTIFACT_NAME
    MODEL_SCRIPT_PATH
    MODEL_RENDERER_STYLE
    MODEL_SUPPORT_TIER
    TASK
    TASK_CONFIG_PATH
    EXPERIMENT_SHORT_NAME
    EXPERIMENT_CONFIG
    IS_TRAINING
    REWARD_PROCESS_TYPE
    SEED
    INITIAL_PROGRAM_POSTFIX
    NOTE
    WANDB_ENTITY
    WANDB_PROJECT
    FORCE_DOWNLOAD
    RUN_NAME
    RUN_EXPERIMENT_NAME
    INITIAL_PROGRAM
    EVALUATOR_FILE
    CONFIG_YAML
    SAVE_SHM_DIR
    CKPT_DIR
    RECORD_PATH
)

usage() {
    cat <<'EOF'
Usage: python3 -m tools.tt_launch execute --payload /absolute/path/to/execution_payload.json
EOF
}

detect_python_bin() {
    if command -v python >/dev/null 2>&1; then
        PYTHON_BIN="python"
        return
    fi
    if command -v python3 >/dev/null 2>&1; then
        PYTHON_BIN="python3"
        return
    fi
    echo "ERROR: python/python3 is required."
    exit 1
}

load_dotenv_tokens() {
    load_token_env_file "$SCRIPT_DIR/.env"
}

run_bridge_preflight() {
    local preflight_tool="$SCRIPT_DIR/tools/bridge_preflight.py"
    if [ ! -f "$preflight_tool" ]; then
        echo "ERROR: Bridge preflight tool not found: $preflight_tool"
        exit 1
    fi

    local model_script_path="$1"
    local hf_checkpoint="$2"
    local renderer_style="$3"

    local preflight_args=(
        "$PYTHON_BIN" "$preflight_tool"
        --hf-checkpoint "$hf_checkpoint"
        --model-script "$model_script_path"
        --renderer-style "$renderer_style"
        --tensor-model-parallel-size "${TENSOR_MODEL_PARALLEL_SIZE:-1}"
        --pipeline-model-parallel-size "${PIPELINE_MODEL_PARALLEL_SIZE:-1}"
        --context-parallel-size "${CONTEXT_PARALLEL_SIZE:-1}"
        --expert-model-parallel-size "${EXPERT_MODEL_PARALLEL_SIZE:-1}"
        --expert-tensor-parallel-size "${EXPERT_TENSOR_PARALLEL_SIZE:-1}"
        --actor-num-gpus-per-node "${ACTOR_NUM_GPUS_PER_NODE:-1}"
        --rollout-num-gpus-per-engine "${ROLLOUT_NUM_GPUS_PER_ENGINE:-1}"
    )

    if [ "${TT_BRIDGE060_RUNTIME:-0}" = "1" ]; then
        preflight_args+=(--bridge060-runtime)
    fi

    if [ "${LORA_ENABLED:-False}" = "True" ]; then
        preflight_args+=(--use-lora)
        if [ -n "${LORA_TARGET_MODULES:-}" ]; then
            local lora_target_modules_arr=()
            read -r -a lora_target_modules_arr <<< "${LORA_TARGET_MODULES}"
            if [ "${#lora_target_modules_arr[@]}" -gt 0 ]; then
                preflight_args+=(--lora-target-modules "${lora_target_modules_arr[@]}")
            fi
        fi
    fi

    echo "[bridge_preflight] running official-model preflight"
    local megatron_dir="${MEGATRON_DIR:-}"
    if [ -z "$megatron_dir" ] || [ ! -d "$megatron_dir" ]; then
        echo "ERROR: official-model preflight requires the validated MEGATRON_DIR" >&2
        return 2
    fi
    PYTHONPATH="$megatron_dir:${PYTHONPATH:-}" "${preflight_args[@]}"
}

assert_required_config_keys() {
    local key
    local missing=()

    for key in "${REQUIRED_CONFIG_KEYS[@]}"; do
        if [ -z "${!key+x}" ]; then
            missing+=("$key")
        fi
    done

    if [ "${#missing[@]}" -gt 0 ]; then
        echo "ERROR: Missing required experiment keys: ${missing[*]}"
        echo "The validated resolved payload must provide every required key."
        exit 1
    fi
}

configure_cpu_backend_runtime() {
    # Resolve runtime paths for the backend specified in the task YAML.
    local runtime_args=(--repo-root "$SCRIPT_DIR" --config "$CONFIG_YAML")
    if [ "$TASK" = "denoising" ]; then
        runtime_args+=(--denoising-python "$DENOISING_PYTHON")
    fi
    local runtime_exports
    runtime_exports="$("$PYTHON_BIN" "$SCRIPT_DIR/scripts/config/cpu_backend_runtime.py" "${runtime_args[@]}")"
    # The repository-owned helper emits fixed names and shlex-quoted values.
    eval "$runtime_exports"
}

if [ "$#" -ne 0 ]; then
    echo "ERROR: run.sh does not accept direct arguments." >&2
    usage
    exit 1
fi

detect_python_bin
load_dotenv_tokens
echo "[resolved_launch] using validated payload environment"
if [ "${TT_LAUNCH_FAMILY:-}" != "tt_launch_v1" ]; then
    echo "ERROR: resolved launch family is missing or unsupported" >&2
    exit 1
fi
for provenance_key in \
    TT_LAUNCH_RUN_ID \
    TT_LAUNCH_SPEC_HASH \
    TT_LAUNCH_PAYLOAD_HASH \
    TT_LAUNCH_TRAIN_ARGV_HASH \
    TT_LAUNCH_REPO_REVISION \
    TT_LAUNCH_PAYLOAD_PATH \
    TT_RESOLVED_ARGV_FILE; do
    if [ -z "${!provenance_key:-}" ]; then
        echo "ERROR: resolved launch is missing ${provenance_key}" >&2
        exit 1
    fi
done
assert_required_config_keys

# Validate FORCE_DOWNLOAD format.
case "$FORCE_DOWNLOAD" in
    1|true|True|TRUE) FORCE_DOWNLOAD=1 ;;
    0|false|False|FALSE|"") FORCE_DOWNLOAD=0 ;;
    *)
        echo "ERROR: FORCE_DOWNLOAD must be one of {0,1,true,false}. Got: $FORCE_DOWNLOAD"
        exit 1
        ;;
esac

MEGATRON_TO_HF_MODE="${MEGATRON_TO_HF_MODE:-raw}"
case "$MEGATRON_TO_HF_MODE" in
    raw|bridge) ;;
    *)
        echo "ERROR: MEGATRON_TO_HF_MODE must be one of {raw,bridge}. Got: $MEGATRON_TO_HF_MODE"
        exit 1
        ;;
esac

MIGRATED_FLAGS=(
    --megatron-to-hf-mode
    --lr
    --save-interval
    --save-hf
    --kl-coef
    --weight-decay
    --adam-beta1
    --adam-beta2
    --adam-eps
    --rollout-batch-size
    --n-samples-per-prompt
    --over-sampling-batch-size
    --evolving-gym-max-concurrent-evals
    --tt-phase1-max-tokens
    --use-lora
    --lora-dim
    --lora-alpha
    --lora-dropout
    --lora-target-modules
)
for flag in "${MIGRATED_FLAGS[@]}"; do
    if [[ "${EXTRA_SLIME_ARGS:-}" =~ (^|[[:space:]])${flag}([=[:space:]]|$) ]]; then
        echo "ERROR: ${flag} must not be passed via EXTRA_SLIME_ARGS."
        echo "Set the corresponding experiment YAML key instead."
        exit 1
    fi
done

resolved_assert_equal() {
    local field="$1"
    local actual="$2"
    local expected="$3"
    if [ "$actual" != "$expected" ]; then
        echo "ERROR: resolved runtime changed ${field}: ${actual} != ${expected}" >&2
        exit 1
    fi
}

resolved_require_file() {
    local field="$1"
    local path="$2"
    if [ ! -f "$path" ]; then
        echo "ERROR: resolved ${field} does not exist: ${path}" >&2
        exit 1
    fi
}

resolved_assert_equal RUN_EXPERIMENT_NAME "$RUN_EXPERIMENT_NAME" "$EXPERIMENT_SHORT_NAME"
resolved_assert_equal SAVE_SHM_DIR "$SAVE_SHM_DIR" "$SAVE_PATH/shm"
resolved_assert_equal CKPT_DIR "$CKPT_DIR" "$SAVE_PATH/$RUN_NAME"
resolved_assert_equal RECORD_PATH "$RECORD_PATH" "$SAVE_PATH/$RUN_NAME/records"
resolved_require_file INITIAL_PROGRAM "$INITIAL_PROGRAM"
resolved_require_file EVALUATOR_FILE "$EVALUATOR_FILE"
resolved_require_file CONFIG_YAML "$CONFIG_YAML"
resolved_require_file MODEL_SCRIPT_PATH "$MODEL_SCRIPT_PATH"

MODEL_ARTIFACT_NAME="$MODEL_LOCAL_ARTIFACT_NAME"
echo "Using model: $MODEL_ID ($MODEL_ARTIFACT_NAME)"
echo "Model support tier: $MODEL_SUPPORT_TIER"
echo "Using TT renderer: $MODEL_RENDERER_STYLE"

######################################################

# Path configuration
mkdir -p "$SAVE_PATH"
mkdir -p "$SAVE_PATH/tmp"
mkdir -p "$SAVE_PATH/hf"
mkdir -p "$SAVE_PATH/wandb"
mkdir -p "$SAVE_PATH/shm"
mkdir -p "$SAVE_PATH/triton"

# setup paths
export TMPDIR=/tmp
export HF_HOME="$SAVE_PATH/hf"
export HUGGINGFACE_HUB_CACHE="$SAVE_PATH/hf/hub"
export HF_DATASETS_CACHE="$SAVE_PATH/hf/datasets"
export TRITON_CACHE_DIR="$SAVE_PATH/triton"
export WANDB_CACHE_DIR="$SAVE_PATH/wandb"
export WANDB_DIR="$SAVE_PATH"
export SAVE_SHM_DIR

# wandb
# W&B creates a fixed "wandb/" child under WANDB_DIR. Point WANDB_DIR at the
# project run root to avoid nested "$SAVE_PATH/wandb/wandb" directories.
if [[ -z "${WANDB_API_KEY:-}" ]]; then
    export WANDB_MODE="${WANDB_MODE:-offline}"
fi
if [[ -z "${WANDB_ENTITY:-}" ]]; then
    unset WANDB_ENTITY
fi
export WANDB_PROJECT="$WANDB_PROJECT"

if [ "$TASK" = "denoising" ]; then
    export DENOISING_ENV_DIR="${DENOISING_ENV_DIR:-${DISCOVERY_DATA_ROOT}/denoising_py311}"
    export DENOISING_PYTHON="${DENOISING_PYTHON:-${DENOISING_ENV_DIR}/bin/python}"
    export OPENPROBLEMS_CACHE_DIR="${OPENPROBLEMS_CACHE_DIR:-${SAVE_PATH}/openproblems_cache}"
    if [ ! -x "$DENOISING_PYTHON" ]; then
        echo "ERROR: denoising evaluator Python is not executable: $DENOISING_PYTHON"
        echo "Install the denoising evaluator with:"
        echo "  bash scripts/setup_denoising_env.sh"
        exit 1
    fi
    if ! "$DENOISING_PYTHON" "$SCRIPT_DIR/scripts/check_denoising_env.py"
    then
        echo "ERROR: denoising evaluator env failed the full dependency preflight."
        echo "Python: $DENOISING_PYTHON"
        echo "Rebuild with scripts/setup_denoising_env.sh, or add missing direct packages from:"
        echo "  openevolve_adapted/examples/denoising/requirements.txt"
        exit 1
    fi
fi

# Export before tt_train.sh starts the job-scoped Ray head. Its evaluation
# workers inherit these paths, including the independent Pancreas interpreter.
configure_cpu_backend_runtime

if [ "$TASK" = "ahc" ]; then
    export AHC_ENV_DIR="${AHC_ENV_DIR:-${SAVE_PATH}/ahc_py311}"
    export AHC_PYTHON="${AHC_PYTHON:-${AHC_ENV_DIR}/bin/python}"
    export AHC_CACHE_DIR="${AHC_CACHE_DIR:-${ALE_BENCH_CACHE:-${SAVE_PATH}/ahc_cache}}"
    export ALE_BENCH_CACHE="${AHC_CACHE_DIR}"
    export AHC_GXX12_SHIM_DIR="${AHC_GXX12_SHIM_DIR:-${SAVE_PATH}/ahc_bin}"
    export AHC_WORKER_TIMEOUT="${AHC_WORKER_TIMEOUT:-540}"
    if [ ! -x "$AHC_PYTHON" ]; then
        echo "ERROR: AHC evaluator Python is not executable: $AHC_PYTHON"
        echo "Build it with scripts/setup_ahc_env.sh before submitting AHC."
        exit 1
    fi
    if ! "$AHC_PYTHON" "$SCRIPT_DIR/scripts/probe_ahc_env.py" \
        --problem-id "$EXPERIMENT_SHORT_NAME" \
        --ahc-python "$AHC_PYTHON" \
        --cache-dir "$AHC_CACHE_DIR" \
        --timeout "$AHC_WORKER_TIMEOUT" \
        --preflight-only
    then
        echo "ERROR: AHC isolated runtime/cache/compiler preflight failed."
        exit 1
    fi
fi

if [ "$TASK" = "gpu_mode" ]; then
    export PYTHONPATH="$SCRIPT_DIR:$SCRIPT_DIR/openevolve_adapted:$SCRIPT_DIR/openevolve_adapted/examples/gpu_mode/lib${PYTHONPATH:+:$PYTHONPATH}"
    if ! "$PYTHON_BIN" "$SCRIPT_DIR/openevolve_adapted/examples/gpu_mode/run_real_verifier.py" \
        --config "$EXPERIMENT_CONFIG" \
        --backend "$TT_GPU_VERIFIER_BACKEND" \
        --gpu-target "$TT_GPU_VERIFIER_TARGET" \
        --worker-timeout-seconds "$TT_GPU_LOCAL_WORKER_TIMEOUT_SECONDS" \
        --dry-run
    then
        echo "ERROR: gpu_mode local verifier preflight failed."
        exit 1
    fi
fi

# ########################## MODEL SETUP #############################

# Qwen3.8 uses only the text artifact published by its TP4 capacity gate.  It
# must never fall through to the generic full-checkpoint download/delete path.
if [ "$MODEL_ID" = "qwen38_27b" ]; then
    if [ "$MODEL_HUB_REPO_ID" != "Qwen/Qwen3.8-27B" ] \
       || [ "$MODEL_ARTIFACT_NAME" != "Qwen3.8-27B-text-1d4bf0f2" ] \
       || [ "$MEGATRON_TO_HF_MODE" != "bridge" ] \
       || [ "$FORCE_DOWNLOAD" -ne 0 ]; then
        echo "ERROR: Qwen3.8 resolved model contract is invalid." >&2
        exit 1
    fi
    "$PYTHON_BIN" "$SCRIPT_DIR/tools/bridge060_qwen38_27b_capacity.py" \
        --stage validate \
        --artifact-root "$SAVE_PATH/tmp/qwen38-artifact-validation" \
        --shared-artifact "$SAVE_SHM_DIR/$MODEL_ARTIFACT_NAME"
else
    bash "$SCRIPT_DIR/scripts/config/prepare_hf_model.sh" "$MODEL_HUB_REPO_ID" \
        "$SAVE_SHM_DIR/$MODEL_ARTIFACT_NAME" "$FORCE_DOWNLOAD"
fi

if [ "$MEGATRON_TO_HF_MODE" = "bridge" ]; then
    echo "Bridge mode enabled, skipping torch_dist conversion."
    if [ "$MODEL_SUPPORT_TIER" = "official" ] && [ "$MODEL_ID" != "qwen38_27b" ]; then
        run_bridge_preflight "$MODEL_SCRIPT_PATH" "$SAVE_SHM_DIR/$MODEL_ARTIFACT_NAME" "$MODEL_RENDERER_STYLE"
    fi
else
    # shellcheck disable=SC1090
    source "$MODEL_SCRIPT_PATH"
    if [ ! -d "$SAVE_SHM_DIR/${MODEL_ARTIFACT_NAME}_torch_dist" ] || [ "$FORCE_DOWNLOAD" -eq 1 ]; then
        echo "Converting HF model to torch dist format..."
        MEGATRON_DIR="${MEGATRON_DIR:-$SCRIPT_DIR/Megatron-LM}"
        if [ ! -d "$MEGATRON_DIR" ]; then
            echo "ERROR: Megatron-LM not found at $MEGATRON_DIR"
            exit 1
        fi
        PYTHONPATH="$MEGATRON_DIR:${PYTHONPATH:-}" "$PYTHON_BIN" "$SCRIPT_DIR/tools/convert_hf_to_torch_dist.py" "${MODEL_ARGS[@]}" --hf-checkpoint "$SAVE_SHM_DIR/$MODEL_ARTIFACT_NAME" --save "$SAVE_SHM_DIR/${MODEL_ARTIFACT_NAME}_torch_dist"
        echo "Conversion completed, torch dist model saved at $SAVE_SHM_DIR/${MODEL_ARTIFACT_NAME}_torch_dist"
    else
        echo "Torch dist model already exists at $SAVE_SHM_DIR/${MODEL_ARTIFACT_NAME}_torch_dist, skipping conversion"
    fi
fi

# ########################## MAIN EXECUTION #############################

echo "=== Experiment Configuration ==="
echo "EXPERIMENT_CONFIG: ${EXPERIMENT_CONFIG}"
echo "RUN_NAME: ${RUN_NAME}"
echo "TASK: ${TASK}"
echo "INITIAL_PROGRAM: ${INITIAL_PROGRAM}"
echo "EVALUATOR_FILE: ${EVALUATOR_FILE}"
echo "CONFIG_YAML: ${CONFIG_YAML}"
echo "SAVE_PATH: ${SAVE_PATH}"
if [ -n "${RUN_SUFFIX:-}" ]; then
    echo "RUN_SUFFIX: ${RUN_SUFFIX}"
fi
echo "MODEL_RENDERER_STYLE: $MODEL_RENDERER_STYLE"
echo "================================"

mkdir -p "$SAVE_PATH/$RUN_NAME"

TRAIN_LAUNCHER="$SCRIPT_DIR/scripts/tt_train.sh"
if [ ! -f "$TRAIN_LAUNCHER" ]; then
    echo "ERROR: train launcher not found: $TRAIN_LAUNCHER"
    exit 1
fi

# you can replace the shared launcher with a debug launcher if needed
bash "$TRAIN_LAUNCHER" \
    "${WANDB_PROJECT}" \
    "${RUN_NAME}" \
    "${INITIAL_PROGRAM}" \
    "${EVALUATOR_FILE}" \
    "${CONFIG_YAML}" \
    "${SAVE_PATH}" \
    "${IS_TRAINING}" \
    "${REWARD_PROCESS_TYPE}" \
    "${SEED}" \
    2>&1 | tee -a "${SAVE_PATH}/${RUN_NAME}/train_log.txt"
