#!/usr/bin/env bash
# Run llama.cpp against tu102_drv + the in-tree CUDA/cuBLAS shim.
# Does not switch drivers. Call after: systemctl --user stop llama-qwen4.service && ./switch_drv.sh mine
set -euo pipefail
ROOT="$(cd "$(dirname "$0")" && pwd)"
BIN="${LLAMA_BIN:-/home/sa/src/llama.cpp/build-tu102/bin/llama-cli}"
SHIM="${SHIM_DIR:-$ROOT/shim}"
export LD_LIBRARY_PATH="${SHIM}${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export GGML_CUDA_DISABLE_GRAPHS="${GGML_CUDA_DISABLE_GRAPHS:-1}"
exec sudo -E "$BIN" "$@"
