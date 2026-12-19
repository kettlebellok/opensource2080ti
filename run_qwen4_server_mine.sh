#!/usr/bin/env bash
# Run Qwen4-35B-A3B llama-server on tu102_drv.ko + 2080ti/shim.
# Usage:
#   ./run_qwen4_server_mine.sh [run] [extra llama-server args...]
#   ./run_qwen4_server_mine.sh smoke [extra llama-server args...]
#   ./run_qwen4_server_mine.sh status
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PCI_DEV="0000:05:00.0"
SHIMDIR="${ROOT}/shim"
PRELOAD="${SHIMDIR}/libcudart.so.12:${SHIMDIR}/libcublas.so.12:${SHIMDIR}/libcublasLt.so.12"

BIN="${LLAMA_SERVER_BIN:-/home/sa/src/llama.cpp/build-tu102/bin/llama-server}"
MODEL="${MODEL:-/home/sa/models/Qwen4-35B-A3B-Uncensored-AD-IQ3_S-00001-of-00002.gguf}"
MMPROJ="${MMPROJ:-/home/sa/models/mmproj-Qwen4-35B-A3B-F16.gguf}"
ALIAS="${ALIAS:-qwen4-35b-a3b-uncensored}"

HOST="${HOST:-127.0.0.1}"
PORT="${PORT:-8080}"
NGL="${NGL:-99}"
FIT_MODE="${FIT_MODE:-on}"
CTX="${CTX:-65536}"
NP="${NP:-1}"
BATCH="${BATCH:-512}"
UBATCH="${UBATCH:-512}"
THREADS="${THREADS:-6}"
FA_MODE="${FA_MODE:-on}"
SPEC_MTP="${SPEC_MTP:-1}"
NO_WARMUP="${NO_WARMUP:-0}"
HEALTH_TIMEOUT="${HEALTH_TIMEOUT:-180}"
OUTDIR="${OUTDIR:-${ROOT}/server_out}"
SMOKE_PIDFILE=""
SMOKE_BG_PID=""

usage() {
	cat <<EOF
Usage: $(basename "$0") <run|smoke|status> [extra llama-server args...]

Subcommands:
  run     Start llama-server in foreground on ${HOST}:${PORT} (default)
  smoke   Start llama-server in background, test /health, /v1/models, and
          /v1/chat/completions, print GPU/offload logs, then shut down cleanly
  status  Query /health and /v1/models on http://${HOST}:${PORT}

Key environment overrides:
  HOST=${HOST}  PORT=${PORT}  CTX=${CTX}  NGL=${NGL}  FIT_MODE=${FIT_MODE}
  BATCH=${BATCH}  UBATCH=${UBATCH}  THREADS=${THREADS}  FA_MODE=${FA_MODE}
  SPEC_MTP=${SPEC_MTP} (1=draft-mtp, 0=off)  NO_WARMUP=${NO_WARMUP}
  MMPROJ=${MMPROJ} (set empty or 'off' to disable)
  HEALTH_TIMEOUT=${HEALTH_TIMEOUT}  OUTDIR=${OUTDIR}
EOF
}

get_bound_driver() {
	local drv_link="/sys/bus/pci/devices/${PCI_DEV}/driver"
	if [ -L "${drv_link}" ]; then
		basename "$(readlink -f "${drv_link}")"
	else
		echo "(none)"
	fi
}

http_get() {
	local url="$1"
	local timeout="${2:-3}"
	python3 -c '
import sys, urllib.request
url, tout = sys.argv[1], float(sys.argv[2])
try:
    with urllib.request.urlopen(url, timeout=tout) as r:
        sys.stdout.buffer.write(r.read())
        sys.exit(0 if r.status == 200 else 1)
except Exception as e:
    sys.stderr.write(f"http_get {url}: {e}\n")
    sys.exit(1)
' "${url}" "${timeout}"
}

http_post_json() {
	local url="$1"
	local payload="$2"
	local timeout="${3:-180}"
	python3 -c '
import sys, urllib.request
url, body, tout = sys.argv[1], sys.argv[2].encode("utf-8"), float(sys.argv[3])
req = urllib.request.Request(url, data=body, headers={"Content-Type": "application/json"}, method="POST")
try:
    with urllib.request.urlopen(req, timeout=tout) as r:
        sys.stdout.buffer.write(r.read())
        sys.exit(0 if r.status == 200 else 1)
except Exception as e:
    sys.stderr.write(f"http_post_json {url}: {e}\n")
    sys.exit(1)
' "${url}" "${payload}" "${timeout}"
}

check_port_free() {
	if command -v ss >/dev/null 2>&1; then
		if ss -ltnH 2>/dev/null | awk '{print $4}' | grep -qE "(^|:)${PORT}$"; then
			echo "Error: ${HOST}:${PORT} is already in use. Stop llama-qwen4.service or pick PORT=..." >&2
			return 1
		fi
	elif command -v python3 >/dev/null 2>&1; then
		if http_get "http://${HOST}:${PORT}/health" 1 >/dev/null 2>&1; then
			echo "Error: an HTTP server is already responding on ${HOST}:${PORT}." >&2
			return 1
		fi
	fi
	return 0
}

preflight_checks() {
	local bound
	bound="$(get_bound_driver)"
	if [ ! -e /dev/tu102 ] || [ "${bound}" != "tu102_drv" ]; then
		echo "Error: /dev/tu102 missing or ${PCI_DEV} bound to '${bound}' (expected 'tu102_drv')." >&2
		echo "Run: systemctl --user stop llama-qwen4.service && ./switch_drv.sh mine" >&2
		return 1
	fi

	local f
	for f in \
		"${SHIMDIR}/libcudart.so.12" \
		"${SHIMDIR}/libcublas.so.12" \
		"${SHIMDIR}/libcublasLt.so.12" \
		"${BIN}" \
		"${MODEL}"; do
		if [ ! -e "${f}" ]; then
			echo "Error: required file not found: ${f}" >&2
			return 1
		fi
	done

	check_port_free
}

build_server_args() {
	SERVER_ARGS=(
		-m "${MODEL}"
	)
	if [ -n "${MMPROJ}" ] && [ "${MMPROJ}" != "off" ] && [ -e "${MMPROJ}" ]; then
		SERVER_ARGS+=(--mmproj "${MMPROJ}")
	fi
	SERVER_ARGS+=(
		--alias "${ALIAS}"
		-ngl "${NGL}"
		--load-mode mmap
		--lazy-mode on
		-fit "${FIT_MODE}"
		-c "${CTX}"
		-np "${NP}"
		-b "${BATCH}"
		-ub "${UBATCH}"
		-t "${THREADS}"
		-fa "${FA_MODE}"
		--cache-type-k q8_0
		--cache-type-v q8_0
	)
	if [ "${SPEC_MTP}" = "1" ]; then
		SERVER_ARGS+=(--spec-type draft-mtp --spec-draft-n-max 2)
	fi
	if [ "${NO_WARMUP}" = "1" ]; then
		SERVER_ARGS+=(--no-warmup)
	fi
	SERVER_ARGS+=(
		--jinja
		--host "${HOST}"
		--port "${PORT}"
	)
	if [ "$#" -gt 0 ]; then
		SERVER_ARGS+=("$@")
	fi
}

cmd_run() {
	preflight_checks
	build_server_args "$@"
	local prefix=()
	if [ ! -r /dev/tu102 ] || [ ! -w /dev/tu102 ]; then
		prefix=(sudo)
	fi
	local graph_env=(-u GGML_CUDA_DISABLE_GRAPHS)
	local graph_label="on"
	if [ "${GGML_CUDA_DISABLE_GRAPHS:-0}" = "1" ]; then
		graph_env=("GGML_CUDA_DISABLE_GRAPHS=1")
		graph_label="off"
	fi
	echo "[qwen4-server] starting on http://${HOST}:${PORT} (tu102_drv + shim, graphs=${graph_label})" >&2
	exec "${prefix[@]}" env \
		"${graph_env[@]}" \
		"LD_PRELOAD=${PRELOAD}" \
		"LD_LIBRARY_PATH=${SHIMDIR}" \
		"${BIN}" "${SERVER_ARGS[@]}"
}

format_json() {
	if command -v python3 >/dev/null 2>&1; then
		python3 -m json.tool
	else
		cat
	fi
}

is_pid_running() {
	local p="$1"
	local st
	st="$(ps -p "$p" -o stat= 2>/dev/null | tr -d '[:space:]')"
	[ -n "${st}" ] && [ "${st#Z}" = "${st}" ]
}

cmd_smoke() {
	if ! command -v python3 >/dev/null 2>&1; then
		echo "Error: python3 is required for smoke subcommand." >&2
		exit 1
	fi

	preflight_checks
	build_server_args "$@"

	mkdir -p "${OUTDIR}"
	local log="${OUTDIR}/qwen4_mine.log"
	SMOKE_PIDFILE="${OUTDIR}/qwen4_mine.pid"
	SMOKE_BG_PID=""
	: > "${log}"
	: > "${SMOKE_PIDFILE}"

	local kill_prefix=()
	local use_sudo=0
	if [ ! -r /dev/tu102 ] || [ ! -w /dev/tu102 ]; then
		kill_prefix=(sudo)
		use_sudo=1
	fi

	cleanup() {
		local target_pid=""
		if [ -n "${SMOKE_PIDFILE}" ] && [ -s "${SMOKE_PIDFILE}" ]; then
			target_pid="$(cat "${SMOKE_PIDFILE}" 2>/dev/null || true)"
		fi
		[ -z "${target_pid}" ] && target_pid="${SMOKE_BG_PID}"
		if [ -n "${target_pid}" ] && "${kill_prefix[@]}" kill -0 "${target_pid}" >/dev/null 2>&1; then
			"${kill_prefix[@]}" kill -TERM "${target_pid}" >/dev/null 2>&1 || true
			local i
			for i in 1 2 3 4 5 6 7 8 9 10; do
				if ! "${kill_prefix[@]}" kill -0 "${target_pid}" >/dev/null 2>&1; then
					break
				fi
				sleep 0.5
			done
			if "${kill_prefix[@]}" kill -0 "${target_pid}" >/dev/null 2>&1; then
				"${kill_prefix[@]}" kill -KILL "${target_pid}" >/dev/null 2>&1 || true
			fi
		fi
		[ -n "${SMOKE_BG_PID}" ] && wait "${SMOKE_BG_PID}" 2>/dev/null || true
		[ -n "${SMOKE_PIDFILE}" ] && rm -f "${SMOKE_PIDFILE}"
	}
	trap cleanup EXIT INT TERM

	if [ "${use_sudo}" -eq 1 ]; then
		sudo -v
	fi
	local graph_label="on"
	if [ "${GGML_CUDA_DISABLE_GRAPHS:-0}" = "1" ]; then
		graph_label="off"
	fi
	echo "[qwen4-server] launching smoke instance (log=${log}, graphs=${graph_label})..." >&2
	"${kill_prefix[@]}" sh -c '
		pidfile="$1"
		preload="$2"
		shimdir="$3"
		bin="$4"
		dis_graphs="$5"
		shift 5
		echo $$ > "$pidfile"
		if [ "$dis_graphs" = "1" ]; then
			exec env "LD_PRELOAD=$preload" "LD_LIBRARY_PATH=$shimdir" "GGML_CUDA_DISABLE_GRAPHS=1" "$bin" "$@"
		else
			exec env -u GGML_CUDA_DISABLE_GRAPHS "LD_PRELOAD=$preload" "LD_LIBRARY_PATH=$shimdir" "$bin" "$@"
		fi
	' _ "${SMOKE_PIDFILE}" "${PRELOAD}" "${SHIMDIR}" "${BIN}" "${GGML_CUDA_DISABLE_GRAPHS:-0}" "${SERVER_ARGS[@]}" >"${log}" 2>&1 &
	SMOKE_BG_PID=$!

	local ready=0
	local elapsed=0
	while [ "${elapsed}" -lt "${HEALTH_TIMEOUT}" ]; do
		if http_get "http://${HOST}:${PORT}/health" 2 >/dev/null 2>&1; then
			ready=1
			break
		fi
		if ! is_pid_running "${SMOKE_BG_PID}"; then
			echo "[qwen4-server] FAIL: server exited early before becoming healthy." >&2
			tail -n 40 "${log}" >&2 || true
			return 1
		fi
		sleep 1
		elapsed=$((elapsed + 1))
	done

	if [ "${ready}" -ne 1 ]; then
		echo "[qwen4-server] FAIL: timed out after ${HEALTH_TIMEOUT}s waiting for /health." >&2
		tail -n 40 "${log}" >&2 || true
		return 1
	fi

	echo "=== /health OK (${elapsed}s) ==="
	echo "=== Server GPU / Offload / VRAM log excerpt ==="
	grep -E 'ggml_cuda_init|offloaded|CUDA0|fit|VRAM|slot|listening|mtmd|mmproj|error|fail' "${log}" | tail -n 35 || true

	echo ""
	echo "=== GET /v1/models ==="
	http_get "http://${HOST}:${PORT}/v1/models" 10 | format_json

	echo ""
	echo "=== POST /v1/chat/completions ==="
	local req_json resp_json
	req_json=$(printf '{"model":"%s","messages":[{"role":"user","content":"What is the capital of France? Answer in one short sentence."}],"max_tokens":32,"temperature":0,"seed":1}' "${ALIAS}")
	resp_json="$(http_post_json "http://${HOST}:${PORT}/v1/chat/completions" "${req_json}" 180)"
	printf '%s\n' "${resp_json}" | format_json

	if ! printf '%s' "${resp_json}" | grep -q '"choices"'; then
		echo "[qwen4-server] FAIL: chat completion response missing choices." >&2
		return 1
	fi
	if grep -qE 'failed to initialize CUDA|no CUDA-capable device|no usable GPU found|CUDA error' "${log}"; then
		echo "[qwen4-server] FAIL: CUDA error detected in ${log}." >&2
		tail -n 30 "${log}" >&2
		return 1
	fi
	echo ""
	echo "[qwen4-server] smoke PASSED (full log: ${log})"
}

cmd_status() {
	if ! command -v python3 >/dev/null 2>&1; then
		echo "Error: python3 is required for status subcommand." >&2
		exit 1
	fi
	echo "=== GET http://${HOST}:${PORT}/health ==="
	http_get "http://${HOST}:${PORT}/health" 3 || true
	echo ""
	echo "=== GET http://${HOST}:${PORT}/v1/models ==="
	(http_get "http://${HOST}:${PORT}/v1/models" 3 | format_json) || true
}

subcmd="${1:-run}"
case "${subcmd}" in
	run)
		[ "$#" -gt 0 ] && shift
		cmd_run "$@"
		;;
	smoke)
		[ "$#" -gt 0 ] && shift
		cmd_smoke "$@"
		;;
	status)
		cmd_status
		;;
	-h|--help)
		usage
		;;
	*)
		usage >&2
		exit 2
		;;
esac
