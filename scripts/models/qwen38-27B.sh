# Parser shim for the validated Qwen3.8-27B text-only Bridge artifact.
MODEL_ARGS=(
   --swiglu
   --num-layers 64
   --hidden-size 5120
   --ffn-hidden-size 17408
   --num-attention-heads 24
   --group-query-attention
   --num-query-groups 4
   --kv-channels 256
   --position-embedding-type rope
   --rotary-percent 0.25
   --disable-bias-linear
   --normalization "RMSNorm"
   --norm-epsilon 1e-6
   --rotary-base 10000000
   --vocab-size 248320
   --qk-layernorm
   --untie-embeddings-and-output-weights
   --mtp-num-layers 0
   --bf16
   # Gradient accumulation fusion uses the pinned Apex CUDA extension;
   # Qwen3.8 runtime-probe checks its installation before starting Ray.
)
if [[ -n "${TT_CONTEXT_WINDOW-}" ]]; then
   MODEL_ARGS+=(--seq-length "$TT_CONTEXT_WINDOW")
fi
if [[ -n "${TT_LOG_PROBS_CHUNK_SIZE-}" ]]; then
   MODEL_ARGS+=(--log-probs-chunk-size "$TT_LOG_PROBS_CHUNK_SIZE")
fi

DISTRIBUTED_ARGS=(
   --custom-model-provider-path tools.qwen38_27b_bridge.qwen38_27b_bridge_model_provider
)
