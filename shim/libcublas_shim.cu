#define CUBLASAPI
#define CUBLASWINAPI
#include "cublas_shim_internal.h"
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <new>
#include <pthread.h>

#define CUBLAS_HANDLE_MAGIC 0xC0B1A512U
#define TILE 16

struct cublas_prof_entry {
    const char *op;
    int ta, tb, m, n, k, batch, dta, dtb, dtc;
    uint64_t calls;
    uint64_t ns;
};

#define CUBLAS_PROF_CAP 128

static struct {
    int probed;
    int level;
    pthread_mutex_t mu;
    int n_entries;
    uint64_t total_calls;
    uint64_t total_ns;
    cublas_prof_entry entries[CUBLAS_PROF_CAP];
} g_cublas_prof = { 0, 0, PTHREAD_MUTEX_INITIALIZER, 0, 0, 0, {} };

static inline uint64_t cublas_now_ns(void)
{
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (uint64_t)ts.tv_sec * 1000000000ULL + (uint64_t)ts.tv_nsec;
}

static void dump_cublas_profile(void)
{
    if (g_cublas_prof.level <= 0)
        return;
    static const char *const dt_names[4] = { "F32", "F16", "BF16", "E4M3" };
    std::fprintf(stderr,
                 "\n[tu102_profile:cublas] level=%d total_calls=%llu total_time=%.2f ms shapes=%d\n",
                 g_cublas_prof.level,
                 (unsigned long long)g_cublas_prof.total_calls,
                 (double)g_cublas_prof.total_ns / 1e6,
                 g_cublas_prof.n_entries);
    int order[CUBLAS_PROF_CAP];
    int n = g_cublas_prof.n_entries;
    for (int i = 0; i < n; i++)
        order[i] = i;
    for (int i = 0; i < n; i++) {
        for (int j = i + 1; j < n; j++) {
            const cublas_prof_entry &a = g_cublas_prof.entries[order[i]];
            const cublas_prof_entry &b = g_cublas_prof.entries[order[j]];
            bool swap = (g_cublas_prof.level >= 2) ? (b.ns > a.ns) : (b.calls > a.calls);
            if (swap) {
                int tmp = order[i];
                order[i] = order[j];
                order[j] = tmp;
            }
        }
    }
    int limit = n < 25 ? n : 25;
    for (int idx = 0; idx < limit; idx++) {
        const cublas_prof_entry &e = g_cublas_prof.entries[order[idx]];
        const char *na = (e.dta >= 0 && e.dta < 4) ? dt_names[e.dta] : "?";
        const char *nb = (e.dtb >= 0 && e.dtb < 4) ? dt_names[e.dtb] : "?";
        const char *nc = (e.dtc >= 0 && e.dtc < 4) ? dt_names[e.dtc] : "?";
        std::fprintf(stderr,
                     "[tu102_profile:cublas]   #%02d %-8s calls=%6llu ms=%8.2f (%d,%d,%d b=%d t=%d,%d %s*%s->%s)\n",
                     idx + 1, e.op, (unsigned long long)e.calls, (double)e.ns / 1e6,
                     e.m, e.n, e.k, e.batch, e.ta, e.tb, na, nb, nc);
    }
}

static int get_cublas_prof_level(void)
{
    if (!g_cublas_prof.probed) {
        pthread_mutex_lock(&g_cublas_prof.mu);
        if (!g_cublas_prof.probed) {
            const char *env = std::getenv("TU102_PROFILE");
            if (env && std::atoi(env) > 0) {
                g_cublas_prof.level = std::atoi(env);
                std::atexit(dump_cublas_profile);
            }
            g_cublas_prof.probed = 1;
        }
        pthread_mutex_unlock(&g_cublas_prof.mu);
    }
    return g_cublas_prof.level;
}

static void record_cublas_shape(const char *op, int ta, int tb,
                                int m, int n, int k, int batch,
                                int dta, int dtb, int dtc, uint64_t dt_ns)
{
    pthread_mutex_lock(&g_cublas_prof.mu);
    g_cublas_prof.total_calls++;
    g_cublas_prof.total_ns += dt_ns;
    for (int i = 0; i < g_cublas_prof.n_entries; i++) {
        cublas_prof_entry &e = g_cublas_prof.entries[i];
        if (e.m == m && e.n == n && e.k == k && e.batch == batch &&
            e.ta == ta && e.tb == tb && e.dta == dta && e.dtb == dtb &&
            e.dtc == dtc && std::strcmp(e.op, op) == 0) {
            e.calls++;
            e.ns += dt_ns;
            pthread_mutex_unlock(&g_cublas_prof.mu);
            return;
        }
    }
    if (g_cublas_prof.n_entries < CUBLAS_PROF_CAP) {
        cublas_prof_entry &e = g_cublas_prof.entries[g_cublas_prof.n_entries++];
        e.op = op;
        e.ta = ta;
        e.tb = tb;
        e.m = m;
        e.n = n;
        e.k = k;
        e.batch = batch;
        e.dta = dta;
        e.dtb = dtb;
        e.dtc = dtc;
        e.calls = 1;
        e.ns = dt_ns;
    }
    pthread_mutex_unlock(&g_cublas_prof.mu);
}

struct cublas_shim_handle {
    uint32_t magic;
    cudaStream_t stream;
    cublasMath_t math;
    void *workspace;
    size_t workspace_size;
};

enum DType : int {
    DT_F32  = 0,
    DT_F16  = 1,
    DT_BF16 = 2,
    DT_E4M3 = 3,
};

static inline int map_cuda_type(cudaDataType t)
{
    switch (t) {
    case CUDA_R_32F:     return DT_F32;
    case CUDA_R_16F:     return DT_F16;
    case CUDA_R_16BF:    return DT_BF16;
    case CUDA_R_8F_E4M3: return DT_E4M3;
    default:             return -1;
    }
}

static inline size_t dtype_size(int dt)
{
    switch (dt) {
    case DT_F32:  return 4;
    case DT_F16:
    case DT_BF16: return 2;
    case DT_E4M3: return 1;
    default:      return 4;
    }
}

__device__ static inline float e4m3_to_float(uint8_t bits)
{
    const int sign = (bits >> 7) & 1;
    const int exp  = (bits >> 3) & 0xf;
    const int mant = bits & 0x7;
    float f;
    if (exp == 0) {
        f = (mant == 0) ? 0.0f : ldexpf((float)mant / 8.0f, -6);
    } else if (exp == 0xf && mant == 0x7) {
        f = 0.0f / 0.0f;
    } else {
        f = ldexpf(1.0f + (float)mant / 8.0f, exp - 7);
    }
    return sign ? -f : f;
}

__device__ static inline uint8_t float_to_e4m3(float v)
{
    uint32_t u;
    memcpy(&u, &v, sizeof(u));
    const uint8_t sign = (uint8_t)((u >> 24) & 0x80U);
    const uint32_t fexp = (u >> 23) & 0xffU;
    const uint32_t fmant = u & 0x7fffffU;

    if (fexp == 0xffU)
        return fmant ? (uint8_t)(sign | 0x7fU) : (uint8_t)(sign | 0x7eU);
    if (fexp == 0U)
        return sign;
    if (fabsf(v) >= 448.0f)
        return (uint8_t)(sign | 0x7eU);

    const int e = (int)fexp - 127;
    if (e < -6) {
        const int q = __float2int_rn(fabsf(v) * 512.0f);
        if (q <= 0)
            return sign;
        if (q >= 8)
            return (uint8_t)(sign | 0x08U);
        return (uint8_t)(sign | (uint8_t)q);
    }

    int e4_exp = e + 7;
    uint32_t mant = fmant >> 20;
    const uint32_t rem = fmant & 0xfffffU;
    if (rem > 0x80000U || (rem == 0x80000U && (mant & 1U))) {
        mant++;
        if (mant == 8U) {
            mant = 0U;
            e4_exp++;
        }
    }
    if (e4_exp > 15 || (e4_exp == 15 && mant >= 7U))
        return (uint8_t)(sign | 0x7eU);
    return (uint8_t)(sign | ((uint32_t)e4_exp << 3) | mant);
}

__device__ static inline float load_elem(const void *base, int64_t idx, int dt)
{
    if (dt == DT_F32)
        return ((const float *)base)[idx];
    if (dt == DT_F16)
        return __half2float(((const __half *)base)[idx]);
    if (dt == DT_BF16) {
        uint32_t u = (uint32_t)((const uint16_t *)base)[idx] << 16;
        float f;
        memcpy(&f, &u, sizeof(f));
        return f;
    }
    return e4m3_to_float(((const uint8_t *)base)[idx]);
}

__device__ static inline void store_elem(void *base, int64_t idx, int dt, float v)
{
    if (dt == DT_F32) {
        ((float *)base)[idx] = v;
        return;
    }
    if (dt == DT_F16) {
        ((__half *)base)[idx] = __float2half(v);
        return;
    }
    if (dt == DT_BF16) {
        uint32_t u;
        memcpy(&u, &v, sizeof(u));
        ((uint16_t *)base)[idx] = (uint16_t)(u >> 16);
        return;
    }
    ((uint8_t *)base)[idx] = float_to_e4m3(v);
}

__device__ static inline int64_t a_index(int i, int p, int lda, int trans)
{
    return trans ? ((int64_t)p + (int64_t)i * lda)
                 : ((int64_t)i + (int64_t)p * lda);
}

__device__ static inline int64_t b_index(int p, int j, int ldb, int trans)
{
    return trans ? ((int64_t)j + (int64_t)p * ldb)
                 : ((int64_t)p + (int64_t)j * ldb);
}

__global__ void gemm_strided_kernel(const void *A, const void *B, void *C,
                                    int m, int n, int k, int lda, int ldb, int ldc,
                                    int transa, int transb, float alpha, float beta,
                                    int dta, int dtb, int dtc,
                                    long long strideA, long long strideB, long long strideC,
                                    const float *scaleA, const float *scaleB)
{
    const int64_t batch = (int64_t)blockIdx.z;
    const char *Ab = (const char *)A + batch * strideA;
    const char *Bb = (const char *)B + batch * strideB;
    char *Cb = (char *)C + batch * strideC;

    const int row = (int)blockIdx.y * TILE + (int)threadIdx.y;
    const int col = (int)blockIdx.x * TILE + (int)threadIdx.x;
    float acc = 0.0f;

    __shared__ float As[TILE][TILE];
    __shared__ float Bs[TILE][TILE];

    const float sa = scaleA ? *scaleA : 1.0f;
    const float sb = scaleB ? *scaleB : 1.0f;

    for (int t = 0; t < k; t += TILE) {
        int ap = t + (int)threadIdx.x;
        As[threadIdx.y][threadIdx.x] =
            (row < m && ap < k) ? load_elem(Ab, a_index(row, ap, lda, transa), dta) * sa : 0.0f;

        int bp = t + (int)threadIdx.y;
        Bs[threadIdx.y][threadIdx.x] =
            (bp < k && col < n) ? load_elem(Bb, b_index(bp, col, ldb, transb), dtb) * sb : 0.0f;

        __syncthreads();
        for (int kk = 0; kk < TILE; kk++)
            acc += As[threadIdx.y][kk] * Bs[kk][threadIdx.x];
        __syncthreads();
    }

    if (row < m && col < n) {
        int64_t idx = (int64_t)row + (int64_t)col * ldc;
        float out = alpha * acc;
        if (beta != 0.0f)
            out += beta * load_elem(Cb, idx, dtc);
        store_elem(Cb, idx, dtc, out);
    }
}

__global__ void gemm_ptrbatch_kernel(const void *const *Aarray, const void *const *Barray,
                                     void *const *Carray,
                                     int m, int n, int k, int lda, int ldb, int ldc,
                                     int transa, int transb, float alpha, float beta,
                                     int dta, int dtb, int dtc)
{
    const int batch = (int)blockIdx.z;
    const void *A = Aarray[batch];
    const void *B = Barray[batch];
    void *C = Carray[batch];

    const int row = (int)blockIdx.y * TILE + (int)threadIdx.y;
    const int col = (int)blockIdx.x * TILE + (int)threadIdx.x;
    float acc = 0.0f;

    __shared__ float As[TILE][TILE];
    __shared__ float Bs[TILE][TILE];

    for (int t = 0; t < k; t += TILE) {
        int ap = t + (int)threadIdx.x;
        As[threadIdx.y][threadIdx.x] =
            (row < m && ap < k) ? load_elem(A, a_index(row, ap, lda, transa), dta) : 0.0f;

        int bp = t + (int)threadIdx.y;
        Bs[threadIdx.y][threadIdx.x] =
            (bp < k && col < n) ? load_elem(B, b_index(bp, col, ldb, transb), dtb) : 0.0f;

        __syncthreads();
        for (int kk = 0; kk < TILE; kk++)
            acc += As[threadIdx.y][kk] * Bs[kk][threadIdx.x];
        __syncthreads();
    }

    if (row < m && col < n) {
        int64_t idx = (int64_t)row + (int64_t)col * ldc;
        float out = alpha * acc;
        if (beta != 0.0f)
            out += beta * load_elem(C, idx, dtc);
        store_elem(C, idx, dtc, out);
    }
}

__global__ void strsm_right_upper_kernel(const float *const *Aarray, float *const *Barray,
                                         int m, int n, int lda, int ldb, float alpha)
{
    const int batch = (int)blockIdx.y;
    const int row = (int)blockIdx.x * (int)blockDim.x + (int)threadIdx.x;
    if (row >= m)
        return;

    const float *A = Aarray[batch];
    float *B = Barray[batch];

    for (int j = 0; j < n; j++) {
        float sum = 0.0f;
        for (int p = 0; p < j; p++)
            sum += B[(int64_t)row + (int64_t)p * ldb] * A[(int64_t)p + (int64_t)j * lda];
        float rhs = alpha * B[(int64_t)row + (int64_t)j * ldb] - sum;
        float diag = A[(int64_t)j + (int64_t)j * lda];
        B[(int64_t)row + (int64_t)j * ldb] = rhs / diag;
    }
}

static cublasStatus_t check_handle(cublasHandle_t handle, cublas_shim_handle **out)
{
    if (!handle)
        return CUBLAS_STATUS_NOT_INITIALIZED;
    cublas_shim_handle *h = (cublas_shim_handle *)handle;
    if (h->magic != CUBLAS_HANDLE_MAGIC)
        return CUBLAS_STATUS_NOT_INITIALIZED;
    if (out)
        *out = h;
    return CUBLAS_STATUS_SUCCESS;
}

static float load_scalar(const void *val, cublasComputeType_t compute, float def_val)
{
    if (!val)
        return def_val;
    if (compute == CUBLAS_COMPUTE_16F || compute == CUBLAS_COMPUTE_16F_PEDANTIC) {
        __half hv;
        memcpy(&hv, val, sizeof(hv));
        return __half2float(hv);
    }
    float f;
    memcpy(&f, val, sizeof(f));
    return f;
}

static cublasStatus_t launch_strided(cublas_shim_handle *h,
                                     cublasOperation_t transa, cublasOperation_t transb,
                                     int m, int n, int k, float alpha,
                                     const void *A, int dta, int lda, long long strideA,
                                     const void *B, int dtb, int ldb, long long strideB,
                                     float beta,
                                     void *C, int dtc, int ldc, long long strideC,
                                     int batch, const float *scaleA, const float *scaleB)
{
    if (m == 0 || n == 0 || batch == 0)
        return CUBLAS_STATUS_SUCCESS;
    if (m < 0 || n < 0 || k < 0 || batch < 0 || !A || !B || !C)
        return CUBLAS_STATUS_INVALID_VALUE;

    const int prof = get_cublas_prof_level();
    uint64_t t0 = 0;
    if (prof > 0) {
        if (prof >= 2)
            cudaStreamSynchronize(h->stream);
        t0 = cublas_now_ns();
    }

    dim3 block(TILE, TILE, 1);
    const int max_z = 65535;
    int done = 0;
    while (done < batch) {
        int chunk = batch - done;
        if (chunk > max_z)
            chunk = max_z;
        dim3 grid((unsigned)((n + TILE - 1) / TILE),
                  (unsigned)((m + TILE - 1) / TILE),
                  (unsigned)chunk);
        const char *Aoff = (const char *)A + (long long)done * strideA;
        const char *Boff = (const char *)B + (long long)done * strideB;
        char *Coff = (char *)C + (long long)done * strideC;
        gemm_strided_kernel<<<grid, block, 0, h->stream>>>(
            Aoff, Boff, Coff, m, n, k, lda, ldb, ldc, (int)transa, (int)transb,
            alpha, beta, dta, dtb, dtc, strideA, strideB, strideC, scaleA, scaleB);
        if (cudaGetLastError() != cudaSuccess)
            return CUBLAS_STATUS_EXECUTION_FAILED;
        done += chunk;
    }
    if (prof > 0) {
        if (prof >= 2)
            cudaStreamSynchronize(h->stream);
        record_cublas_shape("strided", (int)transa, (int)transb, m, n, k, batch,
                            dta, dtb, dtc, cublas_now_ns() - t0);
    }
    return CUBLAS_STATUS_SUCCESS;
}

static cublasStatus_t launch_ptrbatch(cublas_shim_handle *h,
                                      cublasOperation_t transa, cublasOperation_t transb,
                                      int m, int n, int k, float alpha,
                                      const void *const *Aarray, int dta, int lda,
                                      const void *const *Barray, int dtb, int ldb,
                                      float beta,
                                      void *const *Carray, int dtc, int ldc, int batch)
{
    if (m == 0 || n == 0 || batch == 0)
        return CUBLAS_STATUS_SUCCESS;
    if (m < 0 || n < 0 || k < 0 || batch < 0 || !Aarray || !Barray || !Carray)
        return CUBLAS_STATUS_INVALID_VALUE;

    const int prof = get_cublas_prof_level();
    uint64_t t0 = 0;
    if (prof > 0) {
        if (prof >= 2)
            cudaStreamSynchronize(h->stream);
        t0 = cublas_now_ns();
    }

    dim3 block(TILE, TILE, 1);
    const int max_z = 65535;
    int done = 0;
    while (done < batch) {
        int chunk = batch - done;
        if (chunk > max_z)
            chunk = max_z;
        dim3 grid((unsigned)((n + TILE - 1) / TILE),
                  (unsigned)((m + TILE - 1) / TILE),
                  (unsigned)chunk);
        gemm_ptrbatch_kernel<<<grid, block, 0, h->stream>>>(
            Aarray + done, Barray + done, Carray + done, m, n, k, lda, ldb, ldc,
            (int)transa, (int)transb, alpha, beta, dta, dtb, dtc);
        if (cudaGetLastError() != cudaSuccess)
            return CUBLAS_STATUS_EXECUTION_FAILED;
        done += chunk;
    }
    if (prof > 0) {
        if (prof >= 2)
            cudaStreamSynchronize(h->stream);
        record_cublas_shape("ptrbatch", (int)transa, (int)transb, m, n, k, batch,
                            dta, dtb, dtc, cublas_now_ns() - t0);
    }
    return CUBLAS_STATUS_SUCCESS;
}

extern "C" {

cublasStatus_t CUBLASWINAPI cublasCreate_v2(cublasHandle_t *handle)
{
    if (!handle)
        return CUBLAS_STATUS_INVALID_VALUE;
    cublas_shim_handle *h = new (std::nothrow) cublas_shim_handle();
    if (!h)
        return CUBLAS_STATUS_ALLOC_FAILED;
    h->magic = CUBLAS_HANDLE_MAGIC;
    h->stream = nullptr;
    h->math = CUBLAS_DEFAULT_MATH;
    h->workspace = nullptr;
    h->workspace_size = 0;
    *handle = (cublasHandle_t)h;
    return CUBLAS_STATUS_SUCCESS;
}

cublasStatus_t CUBLASWINAPI cublasDestroy_v2(cublasHandle_t handle)
{
    cublas_shim_handle *h = nullptr;
    cublasStatus_t st = check_handle(handle, &h);
    if (st != CUBLAS_STATUS_SUCCESS)
        return st;
    h->magic = 0;
    delete h;
    return CUBLAS_STATUS_SUCCESS;
}

cublasStatus_t CUBLASWINAPI cublasSetStream_v2(cublasHandle_t handle, cudaStream_t streamId)
{
    cublas_shim_handle *h = nullptr;
    cublasStatus_t st = check_handle(handle, &h);
    if (st != CUBLAS_STATUS_SUCCESS)
        return st;
    h->stream = streamId;
    return CUBLAS_STATUS_SUCCESS;
}

cublasStatus_t CUBLASWINAPI cublasSetWorkspace_v2(cublasHandle_t handle, void *workspace,
                                                  size_t workspaceSizeInBytes)
{
    cublas_shim_handle *h = nullptr;
    cublasStatus_t st = check_handle(handle, &h);
    if (st != CUBLAS_STATUS_SUCCESS)
        return st;
    h->workspace = workspace;
    h->workspace_size = workspaceSizeInBytes;
    return CUBLAS_STATUS_SUCCESS;
}

cublasStatus_t CUBLASWINAPI cublasSetMathMode(cublasHandle_t handle, cublasMath_t mode)
{
    cublas_shim_handle *h = nullptr;
    cublasStatus_t st = check_handle(handle, &h);
    if (st != CUBLAS_STATUS_SUCCESS)
        return st;
    h->math = mode;
    return CUBLAS_STATUS_SUCCESS;
}

const char *CUBLASWINAPI cublasGetStatusString(cublasStatus_t status)
{
    switch (status) {
    case CUBLAS_STATUS_SUCCESS:          return "CUBLAS_STATUS_SUCCESS";
    case CUBLAS_STATUS_NOT_INITIALIZED:  return "CUBLAS_STATUS_NOT_INITIALIZED";
    case CUBLAS_STATUS_ALLOC_FAILED:     return "CUBLAS_STATUS_ALLOC_FAILED";
    case CUBLAS_STATUS_INVALID_VALUE:    return "CUBLAS_STATUS_INVALID_VALUE";
    case CUBLAS_STATUS_ARCH_MISMATCH:    return "CUBLAS_STATUS_ARCH_MISMATCH";
    case CUBLAS_STATUS_MAPPING_ERROR:    return "CUBLAS_STATUS_MAPPING_ERROR";
    case CUBLAS_STATUS_EXECUTION_FAILED: return "CUBLAS_STATUS_EXECUTION_FAILED";
    case CUBLAS_STATUS_INTERNAL_ERROR:   return "CUBLAS_STATUS_INTERNAL_ERROR";
    case CUBLAS_STATUS_NOT_SUPPORTED:    return "CUBLAS_STATUS_NOT_SUPPORTED";
    default:                             return "CUBLAS_STATUS_UNKNOWN";
    }
}

cublasStatus_t CUBLASWINAPI cublasSgemm_v2(cublasHandle_t handle, cublasOperation_t transa,
                                           cublasOperation_t transb, int m, int n, int k,
                                           const float *alpha, const float *A, int lda,
                                           const float *B, int ldb, const float *beta,
                                           float *C, int ldc)
{
    cublas_shim_handle *h = nullptr;
    cublasStatus_t st = check_handle(handle, &h);
    if (st != CUBLAS_STATUS_SUCCESS)
        return st;
    float a = alpha ? *alpha : 1.0f;
    float b = beta ? *beta : 0.0f;
    return launch_strided(h, transa, transb, m, n, k, a, A, DT_F32, lda, 0,
                          B, DT_F32, ldb, 0, b, C, DT_F32, ldc, 0, 1, nullptr, nullptr);
}

cublasStatus_t CUBLASWINAPI cublasSgemmStridedBatched(cublasHandle_t handle, cublasOperation_t transa,
                                                      cublasOperation_t transb, int m, int n, int k,
                                                      const float *alpha, const float *A, int lda,
                                                      long long int strideA, const float *B, int ldb,
                                                      long long int strideB, const float *beta,
                                                      float *C, int ldc, long long int strideC,
                                                      int batchCount)
{
    cublas_shim_handle *h = nullptr;
    cublasStatus_t st = check_handle(handle, &h);
    if (st != CUBLAS_STATUS_SUCCESS)
        return st;
    float a = alpha ? *alpha : 1.0f;
    float b = beta ? *beta : 0.0f;
    return launch_strided(h, transa, transb, m, n, k, a, A, DT_F32, lda,
                          strideA * (long long)sizeof(float),
                          B, DT_F32, ldb, strideB * (long long)sizeof(float),
                          b, C, DT_F32, ldc, strideC * (long long)sizeof(float),
                          batchCount, nullptr, nullptr);
}

cublasStatus_t CUBLASWINAPI cublasSgemmBatched(cublasHandle_t handle, cublasOperation_t transa,
                                               cublasOperation_t transb, int m, int n, int k,
                                               const float *alpha, const float *const Aarray[], int lda,
                                               const float *const Barray[], int ldb, const float *beta,
                                               float *const Carray[], int ldc, int batchCount)
{
    cublas_shim_handle *h = nullptr;
    cublasStatus_t st = check_handle(handle, &h);
    if (st != CUBLAS_STATUS_SUCCESS)
        return st;
    float a = alpha ? *alpha : 1.0f;
    float b = beta ? *beta : 0.0f;
    return launch_ptrbatch(h, transa, transb, m, n, k, a,
                           (const void *const *)Aarray, DT_F32, lda,
                           (const void *const *)Barray, DT_F32, ldb,
                           b, (void *const *)Carray, DT_F32, ldc, batchCount);
}

cublasStatus_t CUBLASWINAPI cublasGemmEx(cublasHandle_t handle, cublasOperation_t transa,
                                         cublasOperation_t transb, int m, int n, int k,
                                         const void *alpha, const void *A, cudaDataType Atype, int lda,
                                         const void *B, cudaDataType Btype, int ldb,
                                         const void *beta, void *C, cudaDataType Ctype, int ldc,
                                         cublasComputeType_t computeType, cublasGemmAlgo_t algo)
{
    (void)algo;
    cublas_shim_handle *h = nullptr;
    cublasStatus_t st = check_handle(handle, &h);
    if (st != CUBLAS_STATUS_SUCCESS)
        return st;
    int dta = map_cuda_type(Atype);
    int dtb = map_cuda_type(Btype);
    int dtc = map_cuda_type(Ctype);
    if (dta < 0 || dtb < 0 || dtc < 0)
        return CUBLAS_STATUS_NOT_SUPPORTED;
    float a = load_scalar(alpha, computeType, 1.0f);
    float b = load_scalar(beta, computeType, 0.0f);
    return launch_strided(h, transa, transb, m, n, k, a, A, dta, lda, 0,
                          B, dtb, ldb, 0, b, C, dtc, ldc, 0, 1, nullptr, nullptr);
}

cublasStatus_t CUBLASWINAPI cublasGemmStridedBatchedEx(
    cublasHandle_t handle, cublasOperation_t transa, cublasOperation_t transb,
    int m, int n, int k, const void *alpha,
    const void *A, cudaDataType Atype, int lda, long long int strideA,
    const void *B, cudaDataType Btype, int ldb, long long int strideB,
    const void *beta, void *C, cudaDataType Ctype, int ldc, long long int strideC,
    int batchCount, cublasComputeType_t computeType, cublasGemmAlgo_t algo)
{
    (void)algo;
    cublas_shim_handle *h = nullptr;
    cublasStatus_t st = check_handle(handle, &h);
    if (st != CUBLAS_STATUS_SUCCESS)
        return st;
    int dta = map_cuda_type(Atype);
    int dtb = map_cuda_type(Btype);
    int dtc = map_cuda_type(Ctype);
    if (dta < 0 || dtb < 0 || dtc < 0)
        return CUBLAS_STATUS_NOT_SUPPORTED;
    float a = load_scalar(alpha, computeType, 1.0f);
    float b = load_scalar(beta, computeType, 0.0f);
    return launch_strided(h, transa, transb, m, n, k, a,
                          A, dta, lda, strideA * (long long)dtype_size(dta),
                          B, dtb, ldb, strideB * (long long)dtype_size(dtb),
                          b, C, dtc, ldc, strideC * (long long)dtype_size(dtc),
                          batchCount, nullptr, nullptr);
}

cublasStatus_t CUBLASWINAPI cublasGemmBatchedEx(
    cublasHandle_t handle, cublasOperation_t transa, cublasOperation_t transb,
    int m, int n, int k, const void *alpha,
    const void *const Aarray[], cudaDataType Atype, int lda,
    const void *const Barray[], cudaDataType Btype, int ldb,
    const void *beta, void *const Carray[], cudaDataType Ctype, int ldc,
    int batchCount, cublasComputeType_t computeType, cublasGemmAlgo_t algo)
{
    (void)algo;
    cublas_shim_handle *h = nullptr;
    cublasStatus_t st = check_handle(handle, &h);
    if (st != CUBLAS_STATUS_SUCCESS)
        return st;
    int dta = map_cuda_type(Atype);
    int dtb = map_cuda_type(Btype);
    int dtc = map_cuda_type(Ctype);
    if (dta < 0 || dtb < 0 || dtc < 0)
        return CUBLAS_STATUS_NOT_SUPPORTED;
    float a = load_scalar(alpha, computeType, 1.0f);
    float b = load_scalar(beta, computeType, 0.0f);
    return launch_ptrbatch(h, transa, transb, m, n, k, a,
                           Aarray, dta, lda, Barray, dtb, ldb, b, Carray, dtc, ldc, batchCount);
}

cublasStatus_t CUBLASWINAPI cublasStrsmBatched(cublasHandle_t handle, cublasSideMode_t side,
                                               cublasFillMode_t uplo, cublasOperation_t trans,
                                               cublasDiagType_t diag, int m, int n,
                                               const float *alpha, const float *const A[], int lda,
                                               float *const B[], int ldb, int batchCount)
{
    cublas_shim_handle *h = nullptr;
    cublasStatus_t st = check_handle(handle, &h);
    if (st != CUBLAS_STATUS_SUCCESS)
        return st;
    if (side != CUBLAS_SIDE_RIGHT || uplo != CUBLAS_FILL_MODE_UPPER ||
        trans != CUBLAS_OP_N || diag != CUBLAS_DIAG_NON_UNIT)
        return CUBLAS_STATUS_NOT_SUPPORTED;
    if (m == 0 || n == 0 || batchCount == 0)
        return CUBLAS_STATUS_SUCCESS;
    const int prof = get_cublas_prof_level();
    uint64_t t0 = 0;
    if (prof > 0) {
        if (prof >= 2)
            cudaStreamSynchronize(h->stream);
        t0 = cublas_now_ns();
    }
    float a = alpha ? *alpha : 1.0f;
    dim3 block(32, 1, 1);
    dim3 grid((unsigned)((m + 31) / 32), (unsigned)batchCount, 1);
    strsm_right_upper_kernel<<<grid, block, 0, h->stream>>>(A, B, m, n, lda, ldb, a);
    if (cudaGetLastError() != cudaSuccess)
        return CUBLAS_STATUS_EXECUTION_FAILED;
    if (prof > 0) {
        if (prof >= 2)
            cudaStreamSynchronize(h->stream);
        record_cublas_shape("strsm", 0, 0, m, n, 0, batchCount,
                            DT_F32, DT_F32, DT_F32, cublas_now_ns() - t0);
    }
    return CUBLAS_STATUS_SUCCESS;
}

cublasStatus_t cublas_shim_gemm_scaled(
    cublasOperation_t transa, cublasOperation_t transb,
    int m, int n, int k, float alpha,
    const void *A, cudaDataType Atype, int lda, long long strideA_bytes,
    const void *B, cudaDataType Btype, int ldb, long long strideB_bytes,
    float beta,
    void *C, cudaDataType Ctype, int ldc, long long strideC_bytes,
    int batch, cudaStream_t stream,
    const float *scaleA, const float *scaleB)
{
    cublas_shim_handle tmp{};
    tmp.magic = CUBLAS_HANDLE_MAGIC;
    tmp.stream = stream;
    int dta = map_cuda_type(Atype);
    int dtb = map_cuda_type(Btype);
    int dtc = map_cuda_type(Ctype);
    if (dta < 0 || dtb < 0 || dtc < 0)
        return CUBLAS_STATUS_NOT_SUPPORTED;
    return launch_strided(&tmp, transa, transb, m, n, k, alpha,
                          A, dta, lda, strideA_bytes,
                          B, dtb, ldb, strideB_bytes,
                          beta, C, dtc, ldc, strideC_bytes,
                          batch, scaleA, scaleB);
}

} /* extern "C" */
