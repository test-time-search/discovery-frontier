# Modified from the version distributed with ThetaEvolve for Discovery Frontier.
# Parser/launcher shim for the official Qwen3-8B checkpoint.
# In bridge mode, the HF checkpoint plus Megatron-Bridge provider remains the
# authoritative model structure source. These args exist to satisfy the
# Megatron parser and launch path.
# MODEL_ARGS_ROTARY_BASE should not be overridden for normal bridge-mode runs;
# preflight intentionally rejects parser/provider rotary mismatches.
MODEL_ARGS=(
   --swiglu
   --num-layers 36
   --hidden-size 4096
   --ffn-hidden-size 12288
   --num-attention-heads 32
   --group-query-attention
   --num-query-groups 8
   --use-rotary-position-embeddings
   --disable-bias-linear
   --normalization "RMSNorm"
   --norm-epsilon 1e-6
   --rotary-base "${MODEL_ARGS_ROTARY_BASE:-1000000}"
   --vocab-size 151936
   --kv-channels 128
   --qk-layernorm
   --untie-embeddings-and-output-weights
)
if [[ -n "${TT_CONTEXT_WINDOW-}" ]]; then
   MODEL_ARGS+=(--seq-length "$TT_CONTEXT_WINDOW")
fi
# Chunk the existing log-prob/loss calculations after the full logits tensor.
if [[ -n "${TT_LOG_PROBS_CHUNK_SIZE-}" ]]; then
   MODEL_ARGS+=(--log-probs-chunk-size "$TT_LOG_PROBS_CHUNK_SIZE")
fi
