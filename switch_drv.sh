#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PCI_DEV="0000:05:00.0"
KO_PATH="${SCRIPT_DIR}/tu102_drv.ko"

usage() {
	cat <<EOF
Usage: $(basename "$0") <status|mine|nvidia>
  status  Show bound driver for ${PCI_DEV}, loaded modules, and device users
  mine    Unload nvidia modules and load ${KO_PATH}
  nvidia  Unload tu102_drv and load nvidia + nvidia_uvm (for CUDA/inference)
EOF
}

is_mod_loaded() {
	grep -qE "^$1[[:space:]]" /proc/modules
}

get_bound_driver() {
	local drv_link="/sys/bus/pci/devices/${PCI_DEV}/driver"
	if [ -L "${drv_link}" ]; then
		basename "$(readlink -f "${drv_link}")"
	else
		echo "(none)"
	fi
}

require_root() {
	if [ "${EUID}" -ne 0 ]; then
		exec sudo env FORCE_RESET="${FORCE_RESET:-0}" GSP_MODE="${GSP_MODE:-0}" "$0" "$@"
	fi
}

list_existing_dev_nodes() {
	local nodes=()
	local p
	shopt -s nullglob
	for p in /dev/nvidia* "$@"; do
		[ -e "$p" ] && nodes+=("$p")
	done
	shopt -u nullglob
	if [ "${#nodes[@]}" -gt 0 ]; then
		printf '%s\n' "${nodes[@]}"
	fi
}

cmd_status() {
	echo "=== PCI ${PCI_DEV} ==="
	echo "Bound driver: $(get_bound_driver)"
	echo ""
	echo "=== Loaded modules (tu102_drv / nvidia*) ==="
	lsmod | grep -E '^(tu102_drv|nvidia)' || echo "(none)"
	echo ""
	echo "=== Processes holding GPU device nodes ==="
	mapfile -t devs < <(list_existing_dev_nodes /dev/dri/card1)
	if [ "${#devs[@]}" -eq 0 ]; then
		echo "(no /dev/nvidia* or /dev/dri/card1 nodes present)"
	else
		fuser -v "${devs[@]}" 2>&1 || echo "(none)"
	fi
}

cmd_mine() {
	require_root "mine"

	mapfile -t nv_devs < <(list_existing_dev_nodes)
	if [ "${#nv_devs[@]}" -gt 0 ] && fuser "${nv_devs[@]}" >/dev/null 2>&1; then
		echo "Error: processes are still holding /dev/nvidia*:" >&2
		fuser -v "${nv_devs[@]}" 2>&1 >&2 || true
		echo "Stop those processes (or reboot with blacklist if desktop holds them) and retry." >&2
		exit 1
	fi

	if [ -w /sys/bus/pci/drivers_autoprobe ]; then
		trap restore_autoprobe EXIT
		echo 0 > /sys/bus/pci/drivers_autoprobe
	fi

	quiesce_nvidia_udev

	if is_mod_loaded "tu102_drv"; then
		echo "Unloading existing tu102_drv..."
		rmmod tu102_drv
	fi

	if [ ! -f "${KO_PATH}" ]; then
		echo "Error: ${KO_PATH} not found. Build it first with: make -C \"${SCRIPT_DIR}\"" >&2
		exit 1
	fi

	local sign_file="/lib/modules/$(uname -r)/build/scripts/sign-file"
	local mok_priv="/var/lib/shim-signed/mok/MOK.priv"
	local mok_der="/var/lib/shim-signed/mok/MOK.der"
	if [ -z "$(modinfo -F sig_id "${KO_PATH}" 2>/dev/null || true)" ] && \
	   [ -x "${sign_file}" ] && [ -f "${mok_priv}" ] && [ -f "${mok_der}" ]; then
		echo "Signing ${KO_PATH} with MOK..."
		"${sign_file}" sha256 "${mok_priv}" "${mok_der}" "${KO_PATH}"
	fi

	local insmod_args=()
	if [ "${GSP_MODE:-0}" = "1" ]; then
		insmod_args+=("gsp_mode=1")
		echo "Loading ${KO_PATH} (gsp_mode=1)..."
	else
		echo "Loading ${KO_PATH}..."
	fi
	insmod "${KO_PATH}" "${insmod_args[@]}"
	if [ "$(get_bound_driver)" = "(none)" ] && [ -w /sys/bus/pci/drivers/tu102_drv/bind ]; then
		echo "Binding ${PCI_DEV} to tu102_drv..."
		echo "${PCI_DEV}" > /sys/bus/pci/drivers/tu102_drv/bind
	fi
	restore_autoprobe
	trap - EXIT
	local bound
	bound="$(get_bound_driver)"
	echo "Bound driver: ${bound}"
	if [ "${bound}" != "tu102_drv" ]; then
		echo "Error: expected ${PCI_DEV} bound to tu102_drv, got '${bound}'." >&2
		exit 1
	fi
	echo ""
	echo "=== dmesg (tu102) ==="
	dmesg | grep -i tu102 | tail -n 50 || dmesg | tail -n 50
}

unbind_gpu() {
	local drv
	drv="$(get_bound_driver)"
	if [ "${drv}" != "(none)" ]; then
		local unbind="/sys/bus/pci/drivers/${drv}/unbind"
		if [ -w "${unbind}" ]; then
			echo "Unbinding ${drv} from ${PCI_DEV}..."
			echo "${PCI_DEV}" > "${unbind}" || true
		fi
	fi
}

pci_reset_gpu() {
	local reset_node="/sys/bus/pci/devices/${PCI_DEV}/reset"
	unbind_gpu
	if [ "$(get_bound_driver)" != "(none)" ]; then
		echo "Warning: ${PCI_DEV} still bound to $(get_bound_driver); skip FLR." >&2
		return 1
	fi
	if [ ! -w "${reset_node}" ]; then
		echo "Warning: ${reset_node} not writable." >&2
		return 1
	fi
	echo "Resetting ${PCI_DEV} (methods: $(cat "/sys/bus/pci/devices/${PCI_DEV}/reset_method" 2>/dev/null || echo default))..."
	if ! echo 1 > "${reset_node}"; then
		echo "Warning: PCI reset failed; nvidia may report 'No devices found'." >&2
		return 1
	fi
	sleep 2
	return 0
}

install_runtime_udev_override() {
	mkdir -p /run/udev/rules.d
	cat > /run/udev/rules.d/71-nvidia.rules <<'EOF'
# Runtime override for tu102_drv <-> nvidia switching:
# Breaks the 71-nvidia.rules add/remove modprobe nvidia-uvm + nvidia-persistenced oscillation loop.
SUBSYSTEM=="pci", ATTRS{vendor}=="0x10de", DRIVERS=="nvidia", TAG+="seat", TAG+="master-of-seat"
ACTION=="add", DEVPATH=="/bus/pci/drivers/nvidia", RUN+="/sbin/ub-device-create"
ACTION=="add", DEVPATH=="/module/nvidia_uvm", SUBSYSTEM=="module", RUN+="/sbin/ub-device-create"
EOF
	udevadm control --reload >/dev/null 2>&1 || true
}

mask_nvidia_persistenced() {
	systemctl mask --runtime nvidia-persistenced.service >/dev/null 2>&1 || true
	systemctl stop nvidia-persistenced.service >/dev/null 2>&1 || true
	pkill -x nvidia-persistenced >/dev/null 2>&1 || true
}

unmask_nvidia_persistenced() {
	systemctl unmask --runtime nvidia-persistenced.service >/dev/null 2>&1 || true
}

wait_nvidia_modprobes() {
	local i
	for i in $(seq 1 8); do
		if ! pgrep -f 'modprobe.*nvidia' >/dev/null 2>&1; then
			return 0
		fi
		sleep 0.25
	done
	return 0
}

unload_nvidia_stack() {
	local mod
	for mod in nvidia_drm nvidia_modeset nvidia_uvm nvidia; do
		if is_mod_loaded "${mod}"; then
			echo "Unloading ${mod}..."
			rmmod "${mod}" 2>/dev/null || true
		fi
	done
}

quiesce_nvidia_udev() {
	local round
	install_runtime_udev_override
	mask_nvidia_persistenced
	for round in 1 2 3 4 5; do
		wait_nvidia_modprobes
		local drv
		drv="$(get_bound_driver)"
		if [ "${drv}" != "(none)" ] && [ "${drv}" != "tu102_drv" ]; then
			unbind_gpu
		fi
		unload_nvidia_stack
		udevadm settle --timeout=3 >/dev/null 2>&1 || true
		wait_nvidia_modprobes
		if ! is_mod_loaded "nvidia" && ! is_mod_loaded "nvidia_uvm" && ! pgrep -f 'modprobe.*nvidia' >/dev/null 2>&1; then
			return 0
		fi
		sleep 0.5
	done
	return 0
}

ensure_uvm_node() {
	local path="$1"
	local want_major="$2"
	local minor="$3"
	if [ -c "${path}" ]; then
		local cur_major
		cur_major="$(printf '%d' "0x$(stat -c '%t' "${path}" 2>/dev/null || echo 0)" 2>/dev/null || echo 0)"
		if [ "${cur_major}" = "${want_major}" ]; then
			return 0
		fi
		rm -f "${path}" || true
	fi
	mknod -m 666 "${path}" c "${want_major}" "${minor}" 2>/dev/null || true
}

ensure_nvidia_uvm() {
	local attempt uvm_major
	for attempt in 1 2 3; do
		udevadm settle --timeout=3 >/dev/null 2>&1 || true
		if ! grep -qE '[[:space:]]nvidia-uvm$' /proc/devices; then
			modprobe nvidia_uvm || true
			udevadm settle --timeout=3 >/dev/null 2>&1 || true
		fi
		uvm_major="$(awk '$2 == "nvidia-uvm" { print $1 }' /proc/devices)"
		if [ -n "${uvm_major}" ]; then
			ensure_uvm_node /dev/nvidia-uvm "${uvm_major}" 0
			ensure_uvm_node /dev/nvidia-uvm-tools "${uvm_major}" 1
			sleep 0.3
			if grep -qE '[[:space:]]nvidia-uvm$' /proc/devices; then
				return 0
			fi
		else
			sleep 0.5
		fi
	done
	return 1
}

load_nvidia_stack() {
	modprobe nvidia || true
	if [ "$(get_bound_driver)" = "(none)" ] && [ -w /sys/bus/pci/drivers_probe ]; then
		echo "${PCI_DEV}" > /sys/bus/pci/drivers_probe || true
	fi
	ensure_nvidia_uvm || true
}

restore_autoprobe() {
	if [ -w /sys/bus/pci/drivers_autoprobe ]; then
		echo 1 > /sys/bus/pci/drivers_autoprobe || true
	fi
}

cleanup_nvidia_transition() {
	restore_autoprobe
	unmask_nvidia_persistenced
}

nvidia_stack_healthy() {
	nvidia-smi -L >/dev/null 2>&1 && grep -qE '[[:space:]]nvidia-uvm$' /proc/devices
}

cmd_nvidia() {
	require_root "nvidia"

	trap cleanup_nvidia_transition EXIT
	local prev_autoprobe=1
	if [ -r /sys/bus/pci/drivers_autoprobe ] && [ -w /sys/bus/pci/drivers_autoprobe ]; then
		prev_autoprobe="$(cat /sys/bus/pci/drivers_autoprobe 2>/dev/null || echo 1)"
		echo 0 > /sys/bus/pci/drivers_autoprobe
	fi

	local did_unload=0
	if is_mod_loaded "tu102_drv"; then
		echo "Unloading tu102_drv..."
		rmmod tu102_drv
		did_unload=1
	fi

	# Drain 71-nvidia.rules udev ping-pong workers while PCI autoprobe is disabled.
	quiesce_nvidia_udev

	# tu102_drv leaves WPR2 / LS falcons / PMC_ENABLE in a state the
	# NVIDIA RM refuses to take over; a PCIe reset restores power-on state.
	if [ "${did_unload}" -eq 1 ] || [ "${FORCE_RESET:-0}" = "1" ]; then
		pci_reset_gpu || true
	fi

	if [ -w /sys/bus/pci/drivers_autoprobe ]; then
		echo "${prev_autoprobe}" > /sys/bus/pci/drivers_autoprobe || echo 1 > /sys/bus/pci/drivers_autoprobe
	fi

	echo "Loading nvidia and nvidia_uvm (without nvidia_drm)..."
	load_nvidia_stack
	echo "Bound driver: $(get_bound_driver)"
	echo ""
	echo "=== nvidia-smi -L ==="
	nvidia-smi -L || true
	if nvidia-smi -L >/dev/null 2>&1 && ! grep -qE '[[:space:]]nvidia-uvm$' /proc/devices; then
		echo "nvidia is healthy; reloading nvidia_uvm..." >&2
		ensure_nvidia_uvm || true
	fi
	if ! nvidia_stack_healthy; then
		echo "NVIDIA stack incomplete (nvidia-smi or nvidia-uvm missing); retrying with forced PCI FLR..." >&2
		if [ -w /sys/bus/pci/drivers_autoprobe ]; then
			echo 0 > /sys/bus/pci/drivers_autoprobe
		fi
		quiesce_nvidia_udev
		pci_reset_gpu || true
		restore_autoprobe
		load_nvidia_stack
		echo "Bound driver (retry): $(get_bound_driver)"
		nvidia-smi -L || true
	fi
	unmask_nvidia_persistenced
	trap - EXIT
}

if [ "$#" -ne 1 ]; then
	usage
	exit 1
fi

case "$1" in
	status)
		cmd_status
		;;
	mine)
		cmd_mine
		;;
	nvidia)
		cmd_nvidia
		;;
	-h|--help)
		usage
		;;
	*)
		usage >&2
		exit 1
		;;
esac
