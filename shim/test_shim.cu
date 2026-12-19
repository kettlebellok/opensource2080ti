#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <mma.h>

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <vector>

static double monotonic_sec(void)
{
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
}

using namespace nvcuda;

#define CHECK_CUDA(call)                                                       \
    do {                                                                       \
        cudaError_t err__ = (call);                                            \
        if (err__ != cudaSuccess) {                                            \
            std::fprintf(stderr, "CUDA error at %s:%d (%s): %s (%d)\n",        \
                         __FILE__, __LINE__, #call, cudaGetErrorString(err__), \
                         (int)err__);                                          \
            return 1;                                                          \
        }                                                                      \
    } while (0)

/* Exercises .nv.constant3 (__constant__) and .nv.global.init + .rel.nv.constant4 R_CUDA_64 */
__constant__ float c_bias[4];
__device__ float d_lut[8] = {1.0f, -2.0f, 3.0f, -4.0f, 0.5f, -0.5f, 2.0f, 1.5f};

#define TILE 16
__global__ void matmul_tiled_bias(const float *A, const float *B, float *C, int N)
{
    __shared__ float As[TILE][TILE];
    __shared__ float Bs[TILE][TILE];

    int row = blockIdx.y * TILE + threadIdx.y;
    int col = blockIdx.x * TILE + threadIdx.x;
    float acc = 0.0f;

    for (int t = 0; t < N; t += TILE) {
        As[threadIdx.y][threadIdx.x] = (row < N && t + threadIdx.x < N) ? A[row * N + t + threadIdx.x] : 0.0f;
        Bs[threadIdx.y][threadIdx.x] = (t + threadIdx.y < N && col < N) ? B[(t + threadIdx.y) * N + col] : 0.0f;
        __syncthreads();
        for (int k = 0; k < TILE; k++)
            acc += As[threadIdx.y][k] * Bs[k][threadIdx.x];
        __syncthreads();
    }

    if (row < N && col < N)
        C[row * N + col] = acc + c_bias[col & 3] + d_lut[(row + col) & 7];
}

__global__ void smem_dyn_kernel(float *out, int count)
{
    extern __shared__ float sm[];
    int tid = threadIdx.x;
    for (int i = tid; i < count; i += blockDim.x)
        sm[i] = (float)(i % 97) * 0.25f;
    __syncthreads();
    if (tid == 0) {
        float sum = 0.0f;
        for (int i = 0; i < count; i++)
            sum += sm[i];
        out[blockIdx.x] = sum;
    }
}

__global__ void reduce_atomic_spill_kernel(const float *in, float *out, int n, int idx_seed)
{
    /* Force local memory allocation with volatile dynamic indexing */
    volatile float scratch[64];
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    for (int i = 0; i < 64; i++)
        scratch[i] = 0.0f;
    if (tid < n) {
        int slot = (tid + idx_seed) & 63;
        int slot2 = (slot + 17) & 63;
        scratch[slot] = in[tid];
        scratch[slot2] += 0.0f;
        float v = scratch[slot] + scratch[slot2] + d_lut[tid & 7] - d_lut[tid & 7];
        atomicAdd(out, v);
    }
}

__global__ void wmma_fp16_gemm(const __half *A, const __half *B, float *C, int M, int N, int K)
{
    int warpM = blockIdx.y;
    int warpN = blockIdx.x;

    wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> a_frag;
    wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::row_major> b_frag;
    wmma::fragment<wmma::accumulator, 16, 16, 16, float> c_frag;
    wmma::fill_fragment(c_frag, 0.0f);

    for (int k = 0; k < K; k += 16) {
        wmma::load_matrix_sync(a_frag, A + warpM * 16 * K + k, K);
        wmma::load_matrix_sync(b_frag, B + k * N + warpN * 16, N);
        wmma::mma_sync(c_frag, a_frag, b_frag, c_frag);
    }
    wmma::store_matrix_sync(C + warpM * 16 * N + warpN * 16, c_frag, N, wmma::mem_row_major);
}

__global__ void saxpy_kernel(float a, const float *x, float *y, int n)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n)
        y[i] = a * x[i] + y[i];
}

__global__ void spin_clock_kernel(unsigned long long target_cycles, unsigned long long *out)
{
    unsigned long long t0 = clock64();
    while (clock64() - t0 < target_cycles) {
    }
    out[0] = clock64() - t0;
}

__global__ void vram_bw_copy_kernel(const float4 *src, float4 *dst, int n)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n)
        dst[i] = src[i];
}

int main()
{
    int count = 0, rt_ver = 0, fails = 0;
    CHECK_CUDA(cudaGetDeviceCount(&count));
    CHECK_CUDA(cudaSetDevice(0));
    CHECK_CUDA(cudaRuntimeGetVersion(&rt_ver));

    cudaDeviceProp prop{};
    CHECK_CUDA(cudaGetDeviceProperties(&prop, 0));
    size_t mem_free = 0, mem_total = 0;
    CHECK_CUDA(cudaMemGetInfo(&mem_free, &mem_total));
    std::printf("[1] Device: %s (sm_%d%d, %d SMs, vram=%zu MiB free/%zu MiB total, rt=%d)\n",
                prop.name, prop.major, prop.minor, prop.multiProcessorCount,
                mem_free >> 20, mem_total >> 20, rt_ver);
    if (count != 1 || prop.major != 7 || prop.minor != 5)
        fails++;

    /* 2. .nv.constant3 + .nv.global.init (R_CUDA_64 reloc) + shared-memory tiled matmul */
    {
        const int N = 256;
        const size_t bytes = (size_t)N * N * sizeof(float);
        float h_bias[4] = {1.0f, 2.0f, -1.5f, 0.5f};
        float h_lut[8]  = {1.0f, -2.0f, 3.0f, -4.0f, 0.5f, -0.5f, 2.0f, 1.5f};
        CHECK_CUDA(cudaMemcpyToSymbol(c_bias, h_bias, sizeof(h_bias)));

        std::vector<float> hA(N * N), hB(N * N), hC(N * N, 0.0f);
        for (int i = 0; i < N * N; i++) {
            hA[i] = (float)((i % 13) - 6) * 0.25f;
            hB[i] = (float)(((i * 3) % 11) - 5) * 0.25f;
        }
        float *dA = nullptr, *dB = nullptr, *dC = nullptr;
        CHECK_CUDA(cudaMalloc(&dA, bytes));
        CHECK_CUDA(cudaMalloc(&dB, bytes));
        CHECK_CUDA(cudaMalloc(&dC, bytes));
        CHECK_CUDA(cudaMemcpy(dA, hA.data(), bytes, cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(dB, hB.data(), bytes, cudaMemcpyHostToDevice));

        dim3 block(TILE, TILE);
        dim3 grid(N / TILE, N / TILE);
        matmul_tiled_bias<<<grid, block>>>(dA, dB, dC, N);
        CHECK_CUDA(cudaGetLastError());
        CHECK_CUDA(cudaMemcpy(hC.data(), dC, bytes, cudaMemcpyDeviceToHost));

        float max_err = 0.0f, ref0 = 0.0f;
        for (int r = 0; r < N; r++) {
            for (int c = 0; c < N; c++) {
                float ref = 0.0f;
                for (int k = 0; k < N; k++)
                    ref += hA[r * N + k] * hB[k * N + c];
                ref += h_bias[c & 3] + h_lut[(r + c) & 7];
                if (r == 0 && c == 0) ref0 = ref;
                float err = std::fabs(hC[r * N + c] - ref);
                if (err > max_err) max_err = err;
            }
        }
        CHECK_CUDA(cudaFree(dA));
        CHECK_CUDA(cudaFree(dB));
        CHECK_CUDA(cudaFree(dC));
        std::printf("[2] matmul_tiled + __constant__ + __device__ init (.rel.nv.constant4): "
                    "got[0]=%.4f ref[0]=%.4f max_err=%.6f %s\n",
                    hC[0], ref0, max_err, (max_err < 1e-3f) ? "PASSED" : "FAILED");
        if (max_err >= 1e-3f) fails++;
    }

    /* 3. Dynamic Shared Memory (48 KiB opt-in carveout) */
    {
        const size_t dyn_bytes = 49152;
        const int floats = dyn_bytes / sizeof(float);
        float *dOut = nullptr, hOut = 0.0f;
        CHECK_CUDA(cudaFuncSetAttribute((const void *)smem_dyn_kernel,
                                        cudaFuncAttributeMaxDynamicSharedMemorySize, 65536));
        CHECK_CUDA(cudaMalloc(&dOut, sizeof(float)));
        smem_dyn_kernel<<<1, 256, dyn_bytes>>>(dOut, floats);
        CHECK_CUDA(cudaMemcpy(&hOut, dOut, sizeof(float), cudaMemcpyDeviceToHost));
        CHECK_CUDA(cudaFree(dOut));

        double ref = 0.0;
        for (int i = 0; i < floats; i++)
            ref += (double)(i % 97) * 0.25;
        float err = std::fabs(hOut - (float)ref);
        std::printf("[3] smem_dyn (48 KiB): got=%.2f ref=%.2f %s\n",
                    hOut, (float)ref, (err < 1.0f) ? "PASSED" : "FAILED");
        if (err >= 1.0f) fails++;
    }

    /* 4. Local Memory Spill + atomicAdd */
    {
        const int N = 65536;
        std::vector<float> hIn(N);
        double ref = 0.0;
        for (int i = 0; i < N; i++) {
            hIn[i] = (float)((i % 17) - 8) * 0.125f;
            ref += hIn[i];
        }
        float *dIn = nullptr, *dOut = nullptr, hOut = 0.0f;
        CHECK_CUDA(cudaMalloc(&dIn, N * sizeof(float)));
        CHECK_CUDA(cudaMalloc(&dOut, sizeof(float)));
        CHECK_CUDA(cudaMemset(dOut, 0, sizeof(float)));
        CHECK_CUDA(cudaMemcpy(dIn, hIn.data(), N * sizeof(float), cudaMemcpyHostToDevice));
        reduce_atomic_spill_kernel<<<(N + 255) / 256, 256>>>(dIn, dOut, N, 3);
        CHECK_CUDA(cudaMemcpy(&hOut, dOut, sizeof(float), cudaMemcpyDeviceToHost));
        CHECK_CUDA(cudaFree(dIn));
        CHECK_CUDA(cudaFree(dOut));
        float err = std::fabs(hOut - (float)ref);
        std::printf("[4] reduce_atomic + local spill: got=%.4f ref=%.4f %s\n",
                    hOut, (float)ref, (err < 1e-2f) ? "PASSED" : "FAILED");
        if (err >= 1e-2f) fails++;
    }

    /* 5. Turing Tensor Core WMMA FP16 GEMM (128x128x128) */
    {
        const int M = 128, N = 128, K = 128;
        std::vector<__half> hA(M * K), hB(K * N);
        std::vector<float> hC(M * N, 0.0f);
        for (int i = 0; i < M * K; i++) hA[i] = __float2half((float)((i % 7) - 3) * 0.25f);
        for (int i = 0; i < K * N; i++) hB[i] = __float2half((float)((i % 5) - 2) * 0.25f);
        __half *dA = nullptr, *dB = nullptr;
        float *dC = nullptr;
        CHECK_CUDA(cudaMalloc(&dA, M * K * sizeof(__half)));
        CHECK_CUDA(cudaMalloc(&dB, K * N * sizeof(__half)));
        CHECK_CUDA(cudaMalloc(&dC, M * N * sizeof(float)));
        CHECK_CUDA(cudaMemcpy(dA, hA.data(), M * K * sizeof(__half), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(dB, hB.data(), K * N * sizeof(__half), cudaMemcpyHostToDevice));

        dim3 grid(N / 16, M / 16);
        dim3 block(32, 1, 1);
        wmma_fp16_gemm<<<grid, block>>>(dA, dB, dC, M, N, K);
        CHECK_CUDA(cudaMemcpy(hC.data(), dC, M * N * sizeof(float), cudaMemcpyDeviceToHost));
        CHECK_CUDA(cudaFree(dA));
        CHECK_CUDA(cudaFree(dB));
        CHECK_CUDA(cudaFree(dC));

        float max_err = 0.0f;
        for (int r = 0; r < M; r++) {
            for (int c = 0; c < N; c++) {
                float ref = 0.0f;
                for (int k = 0; k < K; k++)
                    ref += __half2float(hA[r * K + k]) * __half2float(hB[k * N + c]);
                float err = std::fabs(hC[r * N + c] - ref);
                if (err > max_err) max_err = err;
            }
        }
        std::printf("[5] wmma FP16 GEMM (128x128x128): max_err=%.6f %s\n",
                    max_err, (max_err < 1e-2f) ? "PASSED" : "FAILED");
        if (max_err >= 1e-2f) fails++;
    }

    /* 6. Async Stream + Events + 200x saxpy + Occupancy/FuncAttributes */
    {
        const int N = 4096;
        const int ITERS = 200;
        std::vector<float> hX(N, 1.0f), hY(N, 2.0f);
        float *dX = nullptr, *dY = nullptr;
        CHECK_CUDA(cudaMalloc(&dX, N * sizeof(float)));
        CHECK_CUDA(cudaMalloc(&dY, N * sizeof(float)));
        CHECK_CUDA(cudaMemcpy(dX, hX.data(), N * sizeof(float), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(dY, hY.data(), N * sizeof(float), cudaMemcpyHostToDevice));

        cudaStream_t stream = nullptr;
        cudaEvent_t ev_start = nullptr, ev_stop = nullptr;
        CHECK_CUDA(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
        CHECK_CUDA(cudaEventCreateWithFlags(&ev_start, 0));
        CHECK_CUDA(cudaEventCreateWithFlags(&ev_stop, 0));

        CHECK_CUDA(cudaEventRecord(ev_start, stream));
        for (int it = 0; it < ITERS; it++)
            saxpy_kernel<<<(N + 255) / 256, 256, 0, stream>>>(0.5f, dX, dY, N);
        CHECK_CUDA(cudaEventRecord(ev_stop, stream));
        CHECK_CUDA(cudaEventSynchronize(ev_stop));
        float ms = 0.0f;
        CHECK_CUDA(cudaEventElapsedTime(&ms, ev_start, ev_stop));
        CHECK_CUDA(cudaMemcpy(hY.data(), dY, N * sizeof(float), cudaMemcpyDeviceToHost));

        float expected = 2.0f + ITERS * 0.5f;
        float max_err = 0.0f;
        for (int i = 0; i < N; i++) {
            float err = std::fabs(hY[i] - expected);
            if (err > max_err) max_err = err;
        }

        cudaFuncAttributes fattr{};
        int active_blocks = 0;
        CHECK_CUDA(cudaFuncGetAttributes(&fattr, (const void *)saxpy_kernel));
        CHECK_CUDA(cudaOccupancyMaxActiveBlocksPerMultiprocessorWithFlags(
            &active_blocks, (const void *)saxpy_kernel, 256, 0, 0));

        CHECK_CUDA(cudaEventDestroy(ev_start));
        CHECK_CUDA(cudaEventDestroy(ev_stop));
        CHECK_CUDA(cudaStreamDestroy(stream));
        CHECK_CUDA(cudaFree(dX));
        CHECK_CUDA(cudaFree(dY));

        std::printf("[6] async 200x saxpy: %.3f ms (%.2f us/launch) y[0]=%.1f (ref=%.1f), "
                    "regs=%d occ=%d blks/SM %s\n",
                    ms, (ms * 1000.0f) / ITERS, hY[0], expected,
                    fattr.numRegs, active_blocks,
                    (max_err < 1e-3f && active_blocks > 0) ? "PASSED" : "FAILED");
        if (max_err >= 1e-3f || active_blocks <= 0) fails++;
    }

    /* 7. Hardware SM Clock (clock64) & VRAM Bandwidth (64 MiB float4 copy) */
    {
        unsigned long long *dCycles = nullptr, hCycles = 0;
        CHECK_CUDA(cudaMalloc(&dCycles, sizeof(*dCycles)));
        spin_clock_kernel<<<1, 1>>>(1000ULL, dCycles);
        CHECK_CUDA(cudaDeviceSynchronize());

        double t0 = monotonic_sec();
        spin_clock_kernel<<<1, 1>>>(1000ULL, dCycles);
        CHECK_CUDA(cudaDeviceSynchronize());
        double t_short = monotonic_sec() - t0;

        t0 = monotonic_sec();
        spin_clock_kernel<<<1, 1>>>(50000000ULL, dCycles);
        CHECK_CUDA(cudaDeviceSynchronize());
        double t_long = monotonic_sec() - t0;

        CHECK_CUDA(cudaMemcpy(&hCycles, dCycles, sizeof(hCycles), cudaMemcpyDeviceToHost));
        CHECK_CUDA(cudaFree(dCycles));
        double dt_clk = t_long - t_short;
        double sm_mhz = (dt_clk > 0.0) ? ((double)hCycles / (dt_clk * 1e6)) : 0.0;

        const int N4 = 4 * 1024 * 1024; /* 64 MiB per buffer -> 128 MiB R+W/iter */
        const size_t bytes64 = (size_t)N4 * sizeof(float4);
        float4 *dSrc = nullptr, *dDst = nullptr;
        CHECK_CUDA(cudaMalloc(&dSrc, bytes64));
        CHECK_CUDA(cudaMalloc(&dDst, bytes64));
        CHECK_CUDA(cudaMemset(dSrc, 0x3c, bytes64));
        CHECK_CUDA(cudaMemset(dDst, 0x00, bytes64));

        vram_bw_copy_kernel<<<(N4 + 255) / 256, 256>>>(dSrc, dDst, N4);
        CHECK_CUDA(cudaDeviceSynchronize());

        t0 = monotonic_sec();
        for (int it = 0; it < 10; it++)
            vram_bw_copy_kernel<<<(N4 + 255) / 256, 256>>>(dSrc, dDst, N4);
        CHECK_CUDA(cudaDeviceSynchronize());
        double dt_bw = monotonic_sec() - t0;

        unsigned char chk[16] = {0};
        CHECK_CUDA(cudaMemcpy(chk, dDst, sizeof(chk), cudaMemcpyDeviceToHost));

        /* Quick verification of unaligned async GPU memset + D2D 1D/2D memcpy */
        unsigned char *dU1 = (unsigned char *)dSrc + 3;
        unsigned char *dU2 = (unsigned char *)dDst + 5;
        const size_t ulen = 4099;
        CHECK_CUDA(cudaMemsetAsync(dU1, 0xa5, ulen, nullptr));
        CHECK_CUDA(cudaMemcpyAsync(dU2, dU1, ulen, cudaMemcpyDeviceToDevice, nullptr));
        std::vector<unsigned char> hU(ulen + 16, 0);
        CHECK_CUDA(cudaMemcpy(hU.data(), (unsigned char *)dDst, ulen + 16, cudaMemcpyDeviceToHost));
        int memops_ok = 1;
        for (size_t j = 0; j < ulen; j++) {
            if (hU[5 + j] != 0xa5) {
                memops_ok = 0;
                break;
            }
        }
        if (hU[4] != 0x3c || hU[5 + ulen] != 0x3c)
            memops_ok = 0;

        /* Pitched cudaMemcpy2DAsync D2D (both 16B-aligned and arbitrary non-aligned) */
        const size_t sp1 = 512, dp1 = 768, w1 = 256, h1 = 64;
        const size_t sp2 = 256, dp2 = 384, w2 = 131, h2 = 37;
        unsigned char *d2s = (unsigned char *)dSrc + 65536;
        unsigned char *d2d = (unsigned char *)dDst + 65536;
        std::vector<unsigned char> h2src(h1 * sp1, 0), h2dst(h1 * dp1, 0x55);
        for (size_t r = 0; r < h1; r++)
            for (size_t c = 0; c < w1; c++)
                h2src[r * sp1 + c] = (unsigned char)((r * 37U + c * 13U + 7U) & 0xffU);
        CHECK_CUDA(cudaMemcpy(d2s, h2src.data(), h2src.size(), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemset(d2d, 0x55, h2dst.size()));
        CHECK_CUDA(cudaMemcpy2DAsync(d2d, dp1, d2s, sp1, w1, h1, cudaMemcpyDeviceToDevice, nullptr));
        CHECK_CUDA(cudaMemcpy(h2dst.data(), d2d, h2dst.size(), cudaMemcpyDeviceToHost));
        for (size_t r = 0; r < h1 && memops_ok; r++) {
            for (size_t c = 0; c < dp1; c++) {
                unsigned char exp = (c < w1) ? h2src[r * sp1 + c] : 0x55;
                if (h2dst[r * dp1 + c] != exp) { memops_ok = 0; break; }
            }
        }
        CHECK_CUDA(cudaMemset(d2d, 0x77, h2 * dp2));
        CHECK_CUDA(cudaMemcpy2DAsync(d2d + 3, dp2, d2s + 1, sp2, w2, h2, cudaMemcpyDeviceToDevice, nullptr));
        CHECK_CUDA(cudaMemcpy(h2dst.data(), d2d, h2 * dp2, cudaMemcpyDeviceToHost));
        for (size_t r = 0; r < h2 && memops_ok; r++) {
            for (size_t c = 0; c < dp2; c++) {
                unsigned char exp = (c >= 3 && c < 3 + w2) ? h2src[r * sp2 + 1 + (c - 3)] : 0x77;
                if (h2dst[r * dp2 + c] != exp) { memops_ok = 0; break; }
            }
        }

        CHECK_CUDA(cudaFree(dSrc));
        CHECK_CUDA(cudaFree(dDst));

        int bw_ok = (chk[0] == 0x3c && chk[15] == 0x3c && memops_ok && sm_mhz > 10.0 && dt_bw > 0.0);
        double gbps = (dt_bw > 0.0) ? ((10.0 * 128.0 * 1048576.0) / (dt_bw * 1e9)) : 0.0;
        std::printf("[7] hw_clock_and_bw: SM=%.1f MHz, VRAM_copy=%.2f GB/s (64 MiB x10), async_memops=%s %s\n",
                    sm_mhz, gbps, memops_ok ? "OK" : "BAD", bw_ok ? "PASSED" : "FAILED");
        if (!bw_ok) fails++;
    }

    /* 8. Lightweight CUDA Graph Capture, Replay (5x back-to-back) & ExecUpdate */
    {
        const int N = 1024;
        const size_t bytes = (size_t)N * sizeof(float);
        float *dX = nullptr, *dY = nullptr, *dZ = nullptr, *d2d = nullptr;
        std::vector<float> hX(N, 1.0f), hZ(N, 0.0f), h2d(N * 2, 0.0f);
        CHECK_CUDA(cudaMalloc(&dX, bytes));
        CHECK_CUDA(cudaMalloc(&dY, bytes));
        CHECK_CUDA(cudaMalloc(&dZ, bytes));
        CHECK_CUDA(cudaMalloc(&d2d, bytes * 2));
        CHECK_CUDA(cudaMemcpy(dX, hX.data(), bytes, cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemset(dY, 0, bytes));
        CHECK_CUDA(cudaMemset(dZ, 0, bytes));
        CHECK_CUDA(cudaMemset(d2d, 0, bytes * 2));

        cudaStream_t stream = nullptr;
        cudaEvent_t ev = nullptr;
        CHECK_CUDA(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
        CHECK_CUDA(cudaEventCreateWithFlags(&ev, 0));

        cudaGraph_t g1 = nullptr, g2 = nullptr;
        cudaGraphExec_t exec = nullptr;
        cudaStreamCaptureStatus cap_st = cudaStreamCaptureStatusNone;
        CHECK_CUDA(cudaStreamBeginCapture(stream, cudaStreamCaptureModeRelaxed));
        CHECK_CUDA(cudaStreamIsCapturing(stream, &cap_st));
        CHECK_CUDA(cudaMemsetAsync(dY, 0, bytes, stream));
        saxpy_kernel<<<(N + 255) / 256, 256, 0, stream>>>(1.5f, dX, dY, N);
        saxpy_kernel<<<(N + 255) / 256, 256, 0, stream>>>(2.5f, dX, dY, N);
        CHECK_CUDA(cudaMemcpyAsync(dZ, dY, bytes, cudaMemcpyDeviceToDevice, stream));
        CHECK_CUDA(cudaMemcpy2DAsync(d2d, 256, dY, 128, 128, 16, cudaMemcpyDeviceToDevice, stream));
        CHECK_CUDA(cudaEventRecord(ev, stream));
        CHECK_CUDA(cudaStreamWaitEvent(stream, ev, 0));
        CHECK_CUDA(cudaStreamEndCapture(stream, &g1));

        size_t n_nodes = 0;
        CHECK_CUDA(cudaGraphGetNodes(g1, nullptr, &n_nodes));
        std::vector<cudaGraphNode_t> nodes(n_nodes);
        CHECK_CUDA(cudaGraphGetNodes(g1, nodes.data(), &n_nodes));
        cudaGraphNodeType ntype = cudaGraphNodeTypeEmpty;
        int types_ok = (n_nodes == 5 && cap_st == cudaStreamCaptureStatusActive);
        for (size_t i = 0; i < n_nodes; i++) {
            CHECK_CUDA(cudaGraphNodeGetType(nodes[i], &ntype));
            if (ntype != cudaGraphNodeTypeKernel)
                types_ok = 0;
        }

        CHECK_CUDA(cudaGraphInstantiate(&exec, g1, 0));
        CHECK_CUDA(cudaGraphDestroy(g1));

        /* Launch 5 times back-to-back without intermediate sync */
        for (int it = 0; it < 5; it++)
            CHECK_CUDA(cudaGraphLaunch(exec, stream));
        CHECK_CUDA(cudaStreamSynchronize(stream));
        CHECK_CUDA(cudaMemcpy(hZ.data(), dZ, bytes, cudaMemcpyDeviceToHost));
        CHECK_CUDA(cudaMemcpy(h2d.data(), d2d, bytes * 2, cudaMemcpyDeviceToHost));

        float z1 = hZ[0];
        int replay_ok = (types_ok && std::fabs(z1 - 4.0f) < 1e-4f &&
                         std::fabs(hZ[N - 1] - 4.0f) < 1e-4f &&
                         std::fabs(h2d[0] - 4.0f) < 1e-4f &&
                         std::fabs(h2d[32] - 0.0f) < 1e-4f &&
                         std::fabs(h2d[64] - 4.0f) < 1e-4f);

        /* Capture updated graph with changed scalars & test cudaGraphExecUpdate */
        CHECK_CUDA(cudaStreamBeginCapture(stream, cudaStreamCaptureModeRelaxed));
        CHECK_CUDA(cudaMemsetAsync(dY, 0, bytes, stream));
        saxpy_kernel<<<(N + 255) / 256, 256, 0, stream>>>(3.0f, dX, dY, N);
        saxpy_kernel<<<(N + 255) / 256, 256, 0, stream>>>(4.0f, dX, dY, N);
        CHECK_CUDA(cudaMemcpyAsync(dZ, dY, bytes, cudaMemcpyDeviceToDevice, stream));
        CHECK_CUDA(cudaMemcpy2DAsync(d2d, 256, dY, 128, 128, 16, cudaMemcpyDeviceToDevice, stream));
        CHECK_CUDA(cudaStreamEndCapture(stream, &g2));

        cudaGraphExecUpdateResultInfo uinfo{};
        cudaError_t uerr = cudaGraphExecUpdate(exec, g2, &uinfo);
        CHECK_CUDA(cudaGraphDestroy(g2));
        CHECK_CUDA(cudaGraphLaunch(exec, stream));
        CHECK_CUDA(cudaStreamSynchronize(stream));
        CHECK_CUDA(cudaMemcpy(hZ.data(), dZ, bytes, cudaMemcpyDeviceToHost));

        int update_ok = (uerr == cudaSuccess &&
                         uinfo.result == cudaGraphExecUpdateSuccess &&
                         std::fabs(hZ[0] - 7.0f) < 1e-4f &&
                         std::fabs(hZ[N - 1] - 7.0f) < 1e-4f);

        CHECK_CUDA(cudaGraphExecDestroy(exec));
        CHECK_CUDA(cudaEventDestroy(ev));
        CHECK_CUDA(cudaStreamDestroy(stream));
        CHECK_CUDA(cudaFree(dX));
        CHECK_CUDA(cudaFree(dY));
        CHECK_CUDA(cudaFree(dZ));
        CHECK_CUDA(cudaFree(d2d));

        int g_ok = replay_ok && update_ok;
        std::printf("[8] cudaGraph (5x replay + ExecUpdate): nodes=%zu z1=%.1f z2=%.1f %s\n",
                    n_nodes, z1, hZ[0], g_ok ? "PASSED" : "FAILED");
        if (!g_ok) fails++;
    }

    if (fails) {
        std::printf("SHIM TESTS FAILED (%d failures)!\n", fails);
        return 1;
    }
    std::printf("ALL SHIM TESTS PASSED!\n");
    return 0;
}
