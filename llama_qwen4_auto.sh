#!/usr/bin/env bash
# Auto-selecting launcher for llama-qwen4.service:
#   - Uses custom tu102_drv + 2080ti/shim when 0000:05:00.0 is bound to tu102_drv
#     and /dev/tu102 is readable/writable by this user (non-root).
#   - Seamlessly falls back to the official nvidia build otherwise (e.g. after reboot
#     or when switched back via ./switch_drv.sh nvidia).
set -euo pipefail

ROOT="/home/sa/code/cuda/2612/2080ti"
PCI_DEV="0000:05:00.0"
SHIMDIR="${ROOT}/shim"
PRELOAD="${SHIMDIR}/libcudart.so.12:${SHIMDIR}/libcublas.so.12:${SHIMDIR}/libcublasLt.so.12"

ARGS=(
  -m /home/sa/models/Qwen4-35B-A3B-Uncensored-AD-IQ3_S-00001-of-00002.gguf
  --mmproj /home/sa/models/mmproj-Qwen4-35B-A3B-F16.gguf
  --alias qwen4-35b-a3b-uncensored
  -ngl 99
  --load-mode mmap
  --lazy-mode on
  -c 65536
  -np 1
  -b 512
  -ub 512
  -t 6
  -fa on
  --cache-type-k q8_0
  --cache-type-v q8_0
  --spec-type draft-mtp
  --spec-draft-n-max 2
  --jinja
  --host 127.0.0.1
  --port 8080
)

bound="(none)"
if [ -L "/sys/bus/pci/devices/${PCI_DEV}/driver" ]; then
  bound="$(basename "$(readlink -f "/sys/bus/pci/devices/${PCI_DEV}/driver")")"
fi

if [ "${bound}" = "tu102_drv" ] && [ -r /dev/tu102 ] && [ -w /dev/tu102 ]; then
  graph_env=(-u GGML_CUDA_DISABLE_GRAPHS)
  graph_label="on"
  if [ "${GGML_CUDA_DISABLE_GRAPHS:-0}" = "1" ]; then
    graph_env=("GGML_CUDA_DISABLE_GRAPHS=1")
    graph_label="off"
  fi
  echo "[llama_qwen4_auto] Using tu102_drv + shim (graphs=${graph_label})" >&2
  exec env \
    "${graph_env[@]}" \
    "LD_PRELOAD=${PRELOAD}" \
    "LD_LIBRARY_PATH=${SHIMDIR}" \
    /home/sa/src/llama.cpp/build-tu102/bin/llama-server "${ARGS[@]}"
else
  echo "[llama_qwen4_auto] Using official nvidia build (bound=${bound})" >&2
  exec /home/sa/src/llama.cpp/build/bin/llama-server "${ARGS[@]}"
fi
