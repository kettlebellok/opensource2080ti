#!/usr/bin/env bash
# Stage 3: Qwen4-35B-A3B-Uncensored-AD-IQ3_S, 32 greedy tokens.
# Usage:
#   ./run_stage3_qwen4.sh nvidia   # official libcudart (GPU bound to nvidia.ko)
#   ./run_stage3_qwen4.sh mine     # 2080ti/shim + tu102_drv (GPU bound to tu102_drv)
set -euo pipefail

MODE="${1:-}"
if [[ "$MODE" != nvidia && "$MODE" != mine ]]; then
  echo "usage: $0 nvidia|mine" >&2
  exit 2
fi

ROOT="$(cd "$(dirname "$0")" && pwd)"
BIN="${LLAMA_BIN:-/home/sa/src/llama.cpp/build-tu102/bin/llama-cli}"
MODEL="${MODEL:-/home/sa/models/Qwen4-35B-A3B-Uncensored-AD-IQ3_S-00001-of-00002.gguf}"
FA_MODE="${FA_MODE:-on}"
CTX="${CTX:-4096}"
OUTDIR="${OUTDIR:-$ROOT/stage3_out}"
mkdir -p "$OUTDIR"
LOG="$OUTDIR/${MODE}.log"
TXT="$OUTDIR/${MODE}.txt"

args=(
  -m "$MODEL"
  -ngl 99
  --load-mode mmap
  --lazy-mode on
  -fit on
  -c "$CTX" -n 32 -b 128 -ub 128
  --temp 0 --seed 1
  -fa "$FA_MODE"
  --cache-type-k q8_0
  --cache-type-v q8_0
  -st
  -p 'The capital of France is'
  --no-display-prompt
  --simple-io
  --no-warmup
)

echo "[stage3] $MODE  bin=$BIN  fa=$FA_MODE  ctx=$CTX" >&2
echo "[stage3] logging to $TXT / $LOG" >&2

if [[ "$MODE" == mine ]]; then
  run_prefix=()
  if [[ ! ( -r /dev/tu102 && -w /dev/tu102 ) ]]; then
    run_prefix=(sudo)
  fi
  graph_env=(-u GGML_CUDA_DISABLE_GRAPHS)
  if [[ "${GGML_CUDA_DISABLE_GRAPHS:-0}" == "1" ]]; then
    graph_env=(GGML_CUDA_DISABLE_GRAPHS=1)
  fi
  "${run_prefix[@]}" env \
    "${graph_env[@]}" \
    "LD_PRELOAD=${ROOT}/shim/libcudart.so.12:${ROOT}/shim/libcublas.so.12:${ROOT}/shim/libcublasLt.so.12" \
    "LD_LIBRARY_PATH=${ROOT}/shim" \
    "TU102_PROFILE=${TU102_PROFILE:-0}" \
    "$BIN" "${args[@]}" < /dev/null >"$TXT" 2>"$LOG"
else
  unset LD_LIBRARY_PATH || true
  "$BIN" "${args[@]}" < /dev/null >"$TXT" 2>"$LOG"
fi

if grep -qE 'failed to initialize CUDA|no CUDA-capable device|no usable GPU found|CUDA error' "$LOG"; then
  echo "[stage3] FAIL: $MODE did not complete cleanly on GPU. Tail of $LOG:" >&2
  tail -n 30 "$LOG" >&2
  exit 1
fi

echo "=== $MODE stdout ==="
cat "$TXT"
echo "=== wrote $TXT $LOG ==="
