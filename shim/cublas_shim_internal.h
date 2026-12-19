#ifndef CUBLAS_SHIM_INTERNAL_H
#define CUBLAS_SHIM_INTERNAL_H

#ifndef CUBLASAPI
#define CUBLASAPI
#endif
#ifndef CUBLASWINAPI
#define CUBLASWINAPI
#endif
#include <cublas_api.h>
#include <cuda_runtime.h>

#ifdef __cplusplus
extern "C" {
#endif

cublasStatus_t cublas_shim_gemm_scaled(
    cublasOperation_t transa, cublasOperation_t transb,
    int m, int n, int k,
    float alpha,
    const void *A, cudaDataType Atype, int lda, long long strideA_bytes,
    const void *B, cudaDataType Btype, int ldb, long long strideB_bytes,
    float beta,
    void *C, cudaDataType Ctype, int ldc, long long strideC_bytes,
    int batch, cudaStream_t stream,
    const float *scaleA, const float *scaleB);

#ifdef __cplusplus
}
#endif

#endif /* CUBLAS_SHIM_INTERNAL_H */
