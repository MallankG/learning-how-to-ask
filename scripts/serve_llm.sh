#!/usr/bin/env bash
# Serve the frozen user simulator / evaluator. Needs a GPU with about 80 GB or more. Untested here.
set -euo pipefail
CUDA_VISIBLE_DEVICES="${LLM_GPU:-1}" vllm serve "${LLM_MODEL:-Qwen/Qwen3.8-27B}" \
  --port "${PORT:-8000}" --max-model-len 32768 --gpu-memory-utilization 0.9 --enable-prefix-caching
