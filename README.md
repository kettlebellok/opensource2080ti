# opensource2080ti (`tu102_drv` + `mycuda` + CUDA Runtime/cuBLAS Shim)

A from-scratch open-source Linux kernel driver, userspace compute runtime, and drop-in CUDA/cuBLAS shim for **NVIDIA Turing TU102 (RTX 2080 Ti, `sm_75`)**, capable of running real CUDA kernels, CUDA Graphs, and `llama.cpp` LLM inference (**Qwen4-35B-A3B** on a 22 GiB modded RTX 2080 Ti) **without `nvidia.ko` or `nvidia-uvm.ko`**.

---

## How It Works (Architecture)

The stack has three layers:

1. **Kernel Driver ([tu102_drv.c](tu102_drv.c), [tu102_acr.c](tu102_acr.c), [tu102_gr.c](tu102_gr.c), [tu102_gsp.c](tu102_gsp.c))**
   - Maps PCI BAR0/BAR1, sets up Ver2 GPU MMU page tables, and exposes `/dev/tu102` (`tu102_uapi.h`).
   - Boots GPU Falcons via ACR (`AHESASC` / `ASB`), initializes SEC2/GSP (`gsp_mode=0` legacy Falcon path or `gsp_mode=1` GSP-RM RPC path for full PCIe Gen3 x16 & PState P0 clocks), and brings up the Copy Engine (`0xc5b5`) and Compute/Graphics channel (`TURING_COMPUTE_A`, `0xc5c0`).
   - Submits batched QMD rings and tracks hardware fences.

2. **Userspace Compute Runtime ([mycuda.c](mycuda.c), [mycuda.h](mycuda.h))**
   - Manages GPU VRAM allocation (`myCudaMalloc` / `myCudaFree`), H2D/D2H/D2D DMA transfers, cubin ELF loading (`.nv.constant*`, `.nv.shared.*`, `.nv.local.*`, `.nv.info.*`), QMD v02.02 construction, and hardware QMD chaining (`DEPENDENT_QMD_POINTER`).
   - Exposes `libmycuda.a` for native C programs (tested by [mycuda_test.c](mycuda_test.c)).

3. **Drop-in CUDA & cuBLAS Shim ([shim/](shim/))**
   - `libcudart.so.12` ([shim/libcudart_shim.c](shim/libcudart_shim.c)): intercepts CUDA runtime APIs (`cudaMalloc`, `cudaMemcpy*`, `cudaMemset*`, `cudaLaunchKernel`, `__cudaRegisterFatBinary` / `__cudaRegisterFunction`, `cudaStreamBeginCapture` / `cudaGraphInstantiate` / `cudaGraphLaunch`, events, device properties) and translates them to `mycuda`.
   - `libcuda.so.1` ([shim/libcuda_shim.c](shim/libcuda_shim.c)): minimal CUDA Driver API shim.
   - `libcublas.so.12` & `libcublasLt.so.12` ([shim/libcublas_shim.cu](shim/libcublas_shim.cu), [shim/libcublasLt_shim.c](shim/libcublasLt_shim.c)): `sm_75` GEMM/strided-batched GEMM kernels compiled with `nvcc`.
   - Existing `sm_75` CUDA binaries (such as `llama.cpp` `llama-cli` / `llama-server`) run unmodified via `LD_PRELOAD`.

---

## Verified Benchmarks (RTX 2080 Ti 22 GiB, `GSP_MODE=1`)

- **`shim/test_shim` (8/8 PASSED)**:
  - `200x async saxpy`: `0.500 ms` (`2.50 µs/launch`)
  - `SM clock`: `1364.9 MHz` | `VRAM copy`: `552.04 GB/s`
  - Dynamic shared memory (`48 KiB`), local memory spill + `atomicAdd`, FP16 WMMA `128x128x128`, and `cudaGraph` replay + `ExecUpdate` all passing.
- **`llama.cpp` (`Qwen4-35B-A3B-Uncensored-AD-IQ3_S`, `ctx=65536`, `b=512`, `ub=512`, `fa=on`, MTP)**:
  - Short prompt (`35` tokens): **`146.27 t/s`** prefill | **`85.41 t/s`** decode
  - Long prompt (`2273` tokens): **`1567.05 t/s`** prefill | **`83.92 t/s`** decode

---

## Repository Layout

| Path | Description |
| :--- | :--- |
| `tu102_drv.c`, `tu102_uapi.h` | Core PCIe driver, MMU, VRAM allocator, ioctl UAPI (`/dev/tu102`) |
| `tu102_acr.c`, `tu102_acr.h` | WPR2 shadow & ACR firmware bootstrapping |
| `tu102_gr.c` | PGRAPH golden context & `0xc5c0` compute channel setup/submission |
| `tu102_gsp.c`, `tu102_gsp_r535.h` | GSP-RM (`gsp_mode=1`) boot, RPCs, clock/PCIe P0 setup, event draining |
| `tu102_ctl.c` | CLI tool for register R/W, PRAMIN/BAR1/DMA/IRQ/compute diagnostics |
| `mycuda.c`, `mycuda.h` | Userspace CUDA-like runtime (`libmycuda.a`) |
| `kernels.cu`, `mycuda_test.c` | Standalone `mycuda` test kernels and test runner |
| `shim/` | `libcudart.so.12`, `libcuda.so.1`, `libcublas.so.12`, `libcublasLt.so.12`, `test_shim.cu`, `test_cublas.cu` |
| `switch_drv.sh` | Helper to swap between `nvidia` and `tu102_drv` on PCI `0000:05:00.0` |
| `run_*.sh`, `llama_qwen4_auto.sh` | Helper scripts for running `llama.cpp` (`llama-cli` / `llama-server`) |
| `EXPERIMENT_LOG.md`, `STEP6_LLM_WORKLOG.md` | Detailed bring-up and debugging logs |

---

## Prerequisites

1. **Hardware**: NVIDIA Turing **TU102** (RTX 2080 Ti) on Linux `x86_64`.
   > **Note**: Helper scripts hardcode PCI BDF `0000:05:00.0` (`PCI_DEV="0000:05:00.0"` in `switch_drv.sh` and `llama_qwen4_auto.sh`). Update this to match your GPU's BDF from `lspci | grep -i nvidia`.
2. **Kernel Headers & Build Tools**: `linux-headers-$(uname -r)`, `gcc`, `make`.
3. **CUDA Toolkit (`nvcc` + headers)**: Needed to build `kernels.cubin` and `shim/` (`Makefile` defaults to `CUDA_DIR=/home/sa/opt/buildenv`; override with `CUDA_DIR=/usr/local/cuda` or `NVCC=...`).
4. **NVIDIA Firmware in `/lib/firmware/nvidia/tu102/`**: Required by `request_firmware()` (ACR, SEC2, GR `sw_*.bin`, and `gsp/*.bin` for `GSP_MODE=1`).
5. **Secure Boot (if enabled)**: `tu102_drv.ko` must be signed with your enrolled MOK key (`make sign`, see `MOK_PRIV` / `MOK_DER` in [Makefile](Makefile)).

---

## Quick Start

### 1. Build Driver, Runtime, and Shim

```bash
# Build kernel module (tu102_drv.ko), tu102_ctl, libmycuda.a, kernels.cubin, mycuda_test
make CUDA_DIR=/usr/local/cuda NVCC=/usr/local/cuda/bin/nvcc

# Build CUDA/cuBLAS shim libraries and shim tests
make -C shim CUDA_DIR=/usr/local/cuda
```

*(If your CUDA toolkit is at `/home/sa/opt/buildenv`, plain `make && make -C shim` works without overrides.)*

### 2. Switch from `nvidia` to `tu102_drv`

Stop any process using `/dev/nvidia*` first, then load `tu102_drv.ko`. Using `GSP_MODE=1` is strongly recommended for full PCIe Gen3 x16 and boost clocks:

```bash
# Check current driver binding
./switch_drv.sh status

# Unload nvidia/nvidia_uvm and load tu102_drv (gsp_mode=1)
GSP_MODE=1 ./switch_drv.sh mine
```

*(To switch back to the official NVIDIA driver at any time: `./switch_drv.sh nvidia`.)*

### 3. Run Hardware & Shim Self-Tests

```bash
# Kernel/hardware diagnostics (BAR0, PRAMIN, BAR1, IRQ, CE DMA, Compute topology)
./tu102_ctl info
./tu102_ctl dma-test 32
./tu102_ctl compute-info

# Native mycuda test
./mycuda_test

# Drop-in CUDA runtime & cuBLAS shim tests
./shim/test_shim
./shim/test_cublas
```

### 4. Run Any `sm_75` CUDA Application via `LD_PRELOAD`

Preload the shim libraries instead of the system CUDA/cuBLAS libraries:

```bash
SHIMDIR=/path/to/2080ti/shim
LD_PRELOAD="${SHIMDIR}/libcudart.so.12:${SHIMDIR}/libcublas.so.12:${SHIMDIR}/libcublasLt.so.12" \
LD_LIBRARY_PATH="${SHIMDIR}" \
  /path/to/your_sm75_cuda_binary [args...]
```

For `llama.cpp`, compile with `-DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=75` and launch with the `LD_PRELOAD` command above (or see [run_qwen4_server_mine.sh](run_qwen4_server_mine.sh)).

---

## Runtime Environment Variables

| Variable | Default | Description |
| :--- | :--- | :--- |
| `GSP_MODE` | `0` (module param `gsp_mode=0`) | Set `GSP_MODE=1` when loading `tu102_drv.ko` to boot GSP-RM and unlock full clocks/PCIe Gen3 |
| `TU102_QMD_CHAIN` | `1` | Hardware QMD chaining via `DEPENDENT_QMD_POINTER` (`0` to disable) |
| `TU102_DIRECT_RING` | `0` | `1` uses coherent sysmem QMD ring instead of VRAM ring |
| `TU102_LOG_SMEM` | `0` | `1` logs kernel launches with total shared memory `> 32 KiB` |
| `TU102_DRY_SMEM_CAP` | `0` | Rejects kernel launches exceeding `<bytes>` before GPU submission (safe dry-run) |
| `TU102_ALLOW_64K_SMEM` | `0` | Raises pre-launch shared-memory guard from `49152 B` to `65536 B` |
| `TU102_PROFILE` | `0` | `1` prints launch/sync/ring profiling summary on exit |

---

## Known Limitations

- **Target Hardware**: Specifically written for Turing **TU102** (`sm_75`), single GPU (`device 0`).
- **Per-Block Shared Memory Cap**: Opt-in shared memory is capped at **48 KiB (`49152 B`)** by default in `shim/libcudart_shim.c` and `mycuda.c` because QMDs exceeding 48 KiB currently trigger `GSP Xid:13 (SKEDCHECK18_L1_CONFIG_TOO_SMALL)` on `tu102_drv`.
- **CUDA API Coverage**: `shim/` implements the runtime/driver/cuBLAS subset needed by compute workloads and `llama.cpp` (no OpenGL/Vulkan interop or managed memory).
