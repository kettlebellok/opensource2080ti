#!/usr/bin/env bash
# Stage 2: Qwen2.5-0.5B-Instruct Q4_K_M, 32 greedy tokens.
# Usage:
#   ./run_stage2_tiny.sh nvidia   # official libcudart (GPU bound to nvidia.ko)
#   ./run_stage2_tiny.sh mine     # 2080ti/shim + tu102_drv (GPU bound to tu102_drv)
set -euo pipefail

MODE="${1:-}"
if [[ "$MODE" != nvidia && "$MODE" != mine ]]; then
  echo "usage: $0 nvidia|mine" >&2
  exit 2
fi

ROOT="$(cd "$(dirname "$0")" && pwd)"
BIN="${LLAMA_BIN:-/home/sa/src/llama.cpp/build-tu102/bin/llama-cli}"
MODEL="${MODEL:-/home/sa/models/tiny/Qwen2.5-0.5B-Instruct-Q4_K_M.gguf}"
OUTDIR="${OUTDIR:-$ROOT/stage2_out}"
mkdir -p "$OUTDIR"
LOG="$OUTDIR/${MODE}.log"
TXT="$OUTDIR/${MODE}.txt"

args=(
  -m "$MODEL"
  -ngl 99
  -c 512 -n 32 -b 128 -ub 128
  --temp 0 --seed 1
  -fa off
  -st
  -p 'The capital of France is'
  --no-display-prompt
  --simple-io
  --no-warmup
)

echo "[stage2] $MODE  bin=$BIN" >&2
echo "[stage2] logging to $TXT / $LOG" >&2

# Use `sudo env LD_PRELOAD=... LD_LIBRARY_PATH=...`:
# 1. `sudo -E` drops LD_* under secure_path/env_reset on Ubuntu.
# 2. `llama-cli` and `libggml-cuda.so.1` carry DT_RPATH pointing to
#    /home/sa/opt/buildenv/lib, which overrides LD_LIBRARY_PATH unless LD_PRELOAD
#    forces our shim SONAMEs to load first.
if [[ "$MODE" == mine ]]; then
  sudo env \
    "LD_PRELOAD=${ROOT}/shim/libcudart.so.12:${ROOT}/shim/libcublas.so.12:${ROOT}/shim/libcublasLt.so.12" \
    "LD_LIBRARY_PATH=${ROOT}/shim" \
    "GGML_CUDA_DISABLE_GRAPHS=1" \
    "TU102_PROFILE=${TU102_PROFILE:-0}" \
    "$BIN" "${args[@]}" < /dev/null >"$TXT" 2>"$LOG"
else
  unset LD_LIBRARY_PATH || true
  "$BIN" "${args[@]}" < /dev/null >"$TXT" 2>"$LOG"
fi

if grep -qE 'failed to initialize CUDA|no CUDA-capable device|no usable GPU found' "$LOG"; then
  echo "[stage2] FAIL: $MODE did not use the GPU. Tail of $LOG:" >&2
  tail -n 30 "$LOG" >&2
  exit 1
fi

echo "=== $MODE stdout ==="
cat "$TXT"
echo "=== wrote $TXT $LOG ==="
