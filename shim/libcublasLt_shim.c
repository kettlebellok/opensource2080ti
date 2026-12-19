#define CUBLASAPI
#define CUBLASWINAPI
#include "cublas_shim_internal.h"
#include <cublasLt.h>
#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#define LT_HANDLE_MAGIC 0x17C0B1A7U
#define LT_DESC_MAGIC   0x17DE5C00U
#define LT_LAYOUT_MAGIC 0x17A70A00U
#define LT_PREF_MAGIC   0x17A7E000U

struct lt_handle {
    uint32_t magic;
};

struct lt_desc {
    uint32_t magic;
    cublasComputeType_t compute;
    cudaDataType scale_type;
    cublasOperation_t transa;
    cublasOperation_t transb;
    const float *scaleA;
    const float *scaleB;
};

struct lt_layout {
    uint32_t magic;
    cudaDataType type;
    uint64_t rows;
    uint64_t cols;
    int64_t ld;
    int32_t batch_count;
    int64_t stride_elems;
};

struct lt_pref {
    uint32_t magic;
};

static size_t dtype_bytes(cudaDataType t)
{
    switch (t) {
    case CUDA_R_32F:     return 4;
    case CUDA_R_16F:
    case CUDA_R_16BF:    return 2;
    case CUDA_R_8F_E4M3: return 1;
    default:             return 4;
    }
}

static float fp16_bits_to_float(uint16_t h)
{
    uint32_t sign = (uint32_t)(h & 0x8000U) << 16;
    uint32_t exp  = (h >> 10) & 0x1fU;
    uint32_t mant = h & 0x3ffU;
    uint32_t bits;
    if (exp == 0) {
        if (mant == 0) {
            bits = sign;
        } else {
            float f = ldexpf((float)mant / 1024.0f, -14);
            return sign ? -f : f;
        }
    } else if (exp == 0x1fU) {
        bits = sign | 0x7f800000U | (mant << 13);
    } else {
        bits = sign | ((exp + 112U) << 23) | (mant << 13);
    }
    float out;
    memcpy(&out, &bits, sizeof(out));
    return out;
}

static float read_scale_scalar(const void *p, cudaDataType scale_type, float def_val)
{
    if (!p)
        return def_val;
    if (scale_type == CUDA_R_16F) {
        uint16_t h = 0;
        memcpy(&h, p, sizeof(h));
        return fp16_bits_to_float(h);
    }
    float f = def_val;
    memcpy(&f, p, sizeof(f));
    return f;
}

cublasStatus_t CUBLASWINAPI cublasLtCreate(cublasLtHandle_t *lightHandle)
{
    if (!lightHandle)
        return CUBLAS_STATUS_INVALID_VALUE;
    struct lt_handle *h = calloc(1, sizeof(*h));
    if (!h)
        return CUBLAS_STATUS_ALLOC_FAILED;
    h->magic = LT_HANDLE_MAGIC;
    *lightHandle = (cublasLtHandle_t)h;
    return CUBLAS_STATUS_SUCCESS;
}

cublasStatus_t CUBLASWINAPI cublasLtDestroy(cublasLtHandle_t lightHandle)
{
    struct lt_handle *h = (struct lt_handle *)lightHandle;
    if (!h || h->magic != LT_HANDLE_MAGIC)
        return CUBLAS_STATUS_NOT_INITIALIZED;
    h->magic = 0;
    free(h);
    return CUBLAS_STATUS_SUCCESS;
}

cublasStatus_t CUBLASWINAPI cublasLtMatmulDescCreate(cublasLtMatmulDesc_t *matmulDesc,
                                                     cublasComputeType_t computeType,
                                                     cudaDataType_t scaleType)
{
    if (!matmulDesc)
        return CUBLAS_STATUS_INVALID_VALUE;
    struct lt_desc *d = calloc(1, sizeof(*d));
    if (!d)
        return CUBLAS_STATUS_ALLOC_FAILED;
    d->magic = LT_DESC_MAGIC;
    d->compute = computeType;
    d->scale_type = scaleType;
    d->transa = CUBLAS_OP_N;
    d->transb = CUBLAS_OP_N;
    *matmulDesc = (cublasLtMatmulDesc_t)d;
    return CUBLAS_STATUS_SUCCESS;
}

cublasStatus_t CUBLASWINAPI cublasLtMatmulDescDestroy(cublasLtMatmulDesc_t matmulDesc)
{
    struct lt_desc *d = (struct lt_desc *)matmulDesc;
    if (!d || d->magic != LT_DESC_MAGIC)
        return CUBLAS_STATUS_INVALID_VALUE;
    d->magic = 0;
    free(d);
    return CUBLAS_STATUS_SUCCESS;
}

cublasStatus_t CUBLASWINAPI cublasLtMatmulDescSetAttribute(cublasLtMatmulDesc_t matmulDesc,
                                                           cublasLtMatmulDescAttributes_t attr,
                                                           const void *buf, size_t sizeInBytes)
{
    struct lt_desc *d = (struct lt_desc *)matmulDesc;
    if (!d || d->magic != LT_DESC_MAGIC || !buf)
        return CUBLAS_STATUS_INVALID_VALUE;
    switch (attr) {
    case CUBLASLT_MATMUL_DESC_TRANSA:
        if (sizeInBytes < sizeof(cublasOperation_t))
            return CUBLAS_STATUS_INVALID_VALUE;
        memcpy(&d->transa, buf, sizeof(cublasOperation_t));
        return CUBLAS_STATUS_SUCCESS;
    case CUBLASLT_MATMUL_DESC_TRANSB:
        if (sizeInBytes < sizeof(cublasOperation_t))
            return CUBLAS_STATUS_INVALID_VALUE;
        memcpy(&d->transb, buf, sizeof(cublasOperation_t));
        return CUBLAS_STATUS_SUCCESS;
    case CUBLASLT_MATMUL_DESC_A_SCALE_POINTER:
        if (sizeInBytes < sizeof(const float *))
            return CUBLAS_STATUS_INVALID_VALUE;
        memcpy(&d->scaleA, buf, sizeof(const float *));
        return CUBLAS_STATUS_SUCCESS;
    case CUBLASLT_MATMUL_DESC_B_SCALE_POINTER:
        if (sizeInBytes < sizeof(const float *))
            return CUBLAS_STATUS_INVALID_VALUE;
        memcpy(&d->scaleB, buf, sizeof(const float *));
        return CUBLAS_STATUS_SUCCESS;
    default:
        return CUBLAS_STATUS_SUCCESS;
    }
}

cublasStatus_t CUBLASWINAPI cublasLtMatrixLayoutCreate(cublasLtMatrixLayout_t *matLayout,
                                                       cudaDataType type, uint64_t rows,
                                                       uint64_t cols, int64_t ld)
{
    if (!matLayout)
        return CUBLAS_STATUS_INVALID_VALUE;
    struct lt_layout *l = calloc(1, sizeof(*l));
    if (!l)
        return CUBLAS_STATUS_ALLOC_FAILED;
    l->magic = LT_LAYOUT_MAGIC;
    l->type = type;
    l->rows = rows;
    l->cols = cols;
    l->ld = ld;
    l->batch_count = 1;
    l->stride_elems = 0;
    *matLayout = (cublasLtMatrixLayout_t)l;
    return CUBLAS_STATUS_SUCCESS;
}

cublasStatus_t CUBLASWINAPI cublasLtMatrixLayoutDestroy(cublasLtMatrixLayout_t matLayout)
{
    struct lt_layout *l = (struct lt_layout *)matLayout;
    if (!l || l->magic != LT_LAYOUT_MAGIC)
        return CUBLAS_STATUS_INVALID_VALUE;
    l->magic = 0;
    free(l);
    return CUBLAS_STATUS_SUCCESS;
}

cublasStatus_t CUBLASWINAPI cublasLtMatrixLayoutSetAttribute(cublasLtMatrixLayout_t matLayout,
                                                             cublasLtMatrixLayoutAttribute_t attr,
                                                             const void *buf, size_t sizeInBytes)
{
    struct lt_layout *l = (struct lt_layout *)matLayout;
    if (!l || l->magic != LT_LAYOUT_MAGIC || !buf)
        return CUBLAS_STATUS_INVALID_VALUE;
    if (attr == CUBLASLT_MATRIX_LAYOUT_BATCH_COUNT) {
        if (sizeInBytes < sizeof(int32_t))
            return CUBLAS_STATUS_INVALID_VALUE;
        memcpy(&l->batch_count, buf, sizeof(int32_t));
        return CUBLAS_STATUS_SUCCESS;
    }
    if (attr == CUBLASLT_MATRIX_LAYOUT_STRIDED_BATCH_OFFSET) {
        if (sizeInBytes < sizeof(int64_t))
            return CUBLAS_STATUS_INVALID_VALUE;
        memcpy(&l->stride_elems, buf, sizeof(int64_t));
        return CUBLAS_STATUS_SUCCESS;
    }
    return CUBLAS_STATUS_SUCCESS;
}

cublasStatus_t CUBLASWINAPI cublasLtMatmulPreferenceCreate(cublasLtMatmulPreference_t *pref)
{
    if (!pref)
        return CUBLAS_STATUS_INVALID_VALUE;
    struct lt_pref *p = calloc(1, sizeof(*p));
    if (!p)
        return CUBLAS_STATUS_ALLOC_FAILED;
    p->magic = LT_PREF_MAGIC;
    *pref = (cublasLtMatmulPreference_t)p;
    return CUBLAS_STATUS_SUCCESS;
}

cublasStatus_t CUBLASWINAPI cublasLtMatmulPreferenceDestroy(cublasLtMatmulPreference_t pref)
{
    struct lt_pref *p = (struct lt_pref *)pref;
    if (!p || p->magic != LT_PREF_MAGIC)
        return CUBLAS_STATUS_INVALID_VALUE;
    p->magic = 0;
    free(p);
    return CUBLAS_STATUS_SUCCESS;
}

cublasStatus_t CUBLASWINAPI cublasLtMatmulAlgoGetHeuristic(
    cublasLtHandle_t lightHandle, cublasLtMatmulDesc_t operationDesc,
    cublasLtMatrixLayout_t Adesc, cublasLtMatrixLayout_t Bdesc,
    cublasLtMatrixLayout_t Cdesc, cublasLtMatrixLayout_t Ddesc,
    cublasLtMatmulPreference_t preference, int requestedAlgoCount,
    cublasLtMatmulHeuristicResult_t heuristicResultsArray[], int *returnAlgoCount)
{
    (void)lightHandle; (void)operationDesc; (void)Adesc;
    (void)Bdesc; (void)Cdesc; (void)Ddesc; (void)preference;
    if (!returnAlgoCount)
        return CUBLAS_STATUS_INVALID_VALUE;
    *returnAlgoCount = 0;
    if (requestedAlgoCount <= 0 || !heuristicResultsArray)
        return CUBLAS_STATUS_SUCCESS;
    memset(&heuristicResultsArray[0], 0, sizeof(heuristicResultsArray[0]));
    heuristicResultsArray[0].workspaceSize = 0;
    heuristicResultsArray[0].state = CUBLAS_STATUS_SUCCESS;
    heuristicResultsArray[0].wavesCount = 1.0f;
    *returnAlgoCount = 1;
    return CUBLAS_STATUS_SUCCESS;
}

cublasStatus_t CUBLASWINAPI cublasLtMatmul(
    cublasLtHandle_t lightHandle, cublasLtMatmulDesc_t computeDesc,
    const void *alpha, const void *A, cublasLtMatrixLayout_t Adesc,
    const void *B, cublasLtMatrixLayout_t Bdesc, const void *beta,
    const void *C, cublasLtMatrixLayout_t Cdesc, void *D, cublasLtMatrixLayout_t Ddesc,
    const cublasLtMatmulAlgo_t *algo, void *workspace, size_t workspaceSizeInBytes,
    cudaStream_t stream)
{
    (void)lightHandle; (void)algo; (void)workspace; (void)workspaceSizeInBytes;
    struct lt_desc *d = (struct lt_desc *)computeDesc;
    struct lt_layout *la = (struct lt_layout *)Adesc;
    struct lt_layout *lb = (struct lt_layout *)Bdesc;
    struct lt_layout *lc = (struct lt_layout *)Cdesc;
    struct lt_layout *ld = (struct lt_layout *)Ddesc;
    if (!d || d->magic != LT_DESC_MAGIC || !la || !lb || !lc || !ld)
        return CUBLAS_STATUS_INVALID_VALUE;

    float ahost = read_scale_scalar(alpha, d->scale_type, 1.0f);
    float bhost = read_scale_scalar(beta, d->scale_type, 0.0f);
    if (C != D && bhost != 0.0f)
        return CUBLAS_STATUS_NOT_SUPPORTED;

    int m = (d->transa == CUBLAS_OP_N) ? (int)la->rows : (int)la->cols;
    int k = (d->transa == CUBLAS_OP_N) ? (int)la->cols : (int)la->rows;
    int n = (d->transb == CUBLAS_OP_N) ? (int)lb->cols : (int)lb->rows;

    int batch = la->batch_count > 1 ? la->batch_count : 1;
    if (lb->batch_count > batch) batch = lb->batch_count;
    if (ld->batch_count > batch) batch = ld->batch_count;

    void *out = D ? D : (void *)C;
    struct lt_layout *lout = D ? ld : lc;
    cudaDataType ctype = lout->type;
    int ldc = (int)lout->ld;

    /* Per cublasLt.h, CUBLASLT_MATRIX_LAYOUT_STRIDED_BATCH_OFFSET is in elements. */
    long long strideA_bytes = (la->batch_count > 1)
        ? (long long)la->stride_elems * (long long)dtype_bytes(la->type) : 0;
    long long strideB_bytes = (lb->batch_count > 1)
        ? (long long)lb->stride_elems * (long long)dtype_bytes(lb->type) : 0;
    long long strideC_bytes = (lout->batch_count > 1)
        ? (long long)lout->stride_elems * (long long)dtype_bytes(ctype) : 0;

    return cublas_shim_gemm_scaled(
        d->transa, d->transb, m, n, k, ahost,
        A, la->type, (int)la->ld, strideA_bytes,
        B, lb->type, (int)lb->ld, strideB_bytes,
        bhost, out, ctype, ldc, strideC_bytes,
        batch, stream, d->scaleA, d->scaleB);
}
