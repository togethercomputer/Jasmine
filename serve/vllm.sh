#!/usr/bin/env bash
# Serve a trained decision model with vLLM on one GPU, OpenAI-compatible, prefix caching on.
#
#   serve/vllm.sh runs/qdm-4b-v0/merged qdm-4b-v0            # merged weights
#   serve/vllm.sh Qwen/Qwen3.5-4B qdm-4b-v0 runs/qdm-4b-v0/adapter   # base + LoRA adapter
#
# Then: python -m qdm.client examples/faithfulness-noul.json --base-url http://localhost:8000/v1 --model qdm-4b-v0
#
# Decision workloads are prefill-heavy and one-token output: keep max-model-len at the training
# sequence length, cap output at 8 tokens on the client (qdm.contract does), and leave prefix
# caching on so N questions about one state share the state's KV cache.
set -euo pipefail
MODEL="${1:?model path or HF id}"
NAME="${2:?served model name}"
ADAPTER="${3:-}"
PORT="${PORT:-8000}"
MAX_LEN="${MAX_LEN:-8192}"
ARGS=(vllm serve "$MODEL" --served-model-name "$NAME" --port "$PORT" --max-model-len "$MAX_LEN"
      --enable-prefix-caching --max-logprobs 24 --dtype bfloat16)   # structured outputs: vLLM's default backend
if [[ -n "$ADAPTER" ]]; then
  ARGS+=(--enable-lora --lora-modules "$NAME=$ADAPTER" --max-lora-rank 64)
fi
exec "${ARGS[@]}"
