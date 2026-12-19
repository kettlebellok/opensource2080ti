#include <cublas_v2.h>
#include <cublasLt.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cmath>
#include <cstdio>
#include <vector>

#define CHECK_CUDA(call)                                                       \
    do {                                                                       \
        cudaError_t e__ = (call);                                              \
        if (e__ != cudaSuccess) {                                              \
            std::fprintf(stderr, "CUDA err %s:%d: %s\n", __FILE__, __LINE__,   \
                         cudaGetErrorString(e__));                             \
            return 1;                                                          \
        }                                                                      \
    } while (0)

#define CHECK_BLAS(call)                                                       \
    do {                                                                       \
        cublasStatus_t s__ = (call);                                           \
        if (s__ != CUBLAS_STATUS_SUCCESS) {                                    \
            std::fprintf(stderr, "cuBLAS err %s:%d: %s (%d)\n",                \
                         __FILE__, __LINE__, cublasGetStatusString(s__),       \
                         (int)s__);                                            \
            return 1;                                                          \
        }                                                                      \
    } while (0)

static void cpu_gemm_colmajor(bool ta, bool tb, int m, int n, int k,
                              float alpha, const float *A, int lda,
                              const float *B, int ldb, float beta,
                              float *C, int ldc)
{
    for (int j = 0; j < n; j++) {
        for (int i = 0; i < m; i++) {
            float acc = 0.0f;
            for (int p = 0; p < k; p++) {
                float a = ta ? A[p + i * lda] : A[i + p * lda];
                float b = tb ? B[j + p * ldb] : B[p + j * ldb];
                acc += a * b;
            }
            C[i + j * ldc] = alpha * acc + (beta != 0.0f ? beta * C[i + j * ldc] : 0.0f);
        }
    }
}

int main()
{
    cublasHandle_t handle = nullptr;
    cublasLtHandle_t lt = nullptr;
    CHECK_BLAS(cublasCreate(&handle));
    CHECK_BLAS(cublasLtCreate(&lt));
    int fails = 0;

    /* 1. cublasSgemm (N,N and T,N) */
    {
        const int M = 37, N = 29, K = 41;
        std::vector<float> hA(M * K), hAT(K * M), hB(K * N), hC(M * N, 0.5f), ref(M * N, 0.5f);
        for (int i = 0; i < M * K; i++) hA[i] = ((i % 9) - 4) * 0.25f;
        for (int i = 0; i < K * M; i++) hAT[i] = ((i % 7) - 3) * 0.25f;
        for (int i = 0; i < K * N; i++) hB[i] = ((i % 11) - 5) * 0.25f;

        float *dA = nullptr, *dAT = nullptr, *dB = nullptr, *dC = nullptr;
        CHECK_CUDA(cudaMalloc(&dA, M * K * sizeof(float)));
        CHECK_CUDA(cudaMalloc(&dAT, K * M * sizeof(float)));
        CHECK_CUDA(cudaMalloc(&dB, K * N * sizeof(float)));
        CHECK_CUDA(cudaMalloc(&dC, M * N * sizeof(float)));
        CHECK_CUDA(cudaMemcpy(dA, hA.data(), M * K * sizeof(float), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(dAT, hAT.data(), K * M * sizeof(float), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(dB, hB.data(), K * N * sizeof(float), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(dC, hC.data(), M * N * sizeof(float), cudaMemcpyHostToDevice));

        float alpha = 1.5f, beta = 0.5f;
        CHECK_BLAS(cublasSgemm(handle, CUBLAS_OP_N, CUBLAS_OP_N, M, N, K,
                               &alpha, dA, M, dB, K, &beta, dC, M));
        CHECK_CUDA(cudaMemcpy(hC.data(), dC, M * N * sizeof(float), cudaMemcpyDeviceToHost));
        cpu_gemm_colmajor(false, false, M, N, K, alpha, hA.data(), M, hB.data(), K, beta, ref.data(), M);

        float err1 = 0.0f;
        for (size_t i = 0; i < hC.size(); i++) err1 = std::fmax(err1, std::fabs(hC[i] - ref[i]));

        beta = 0.0f;
        CHECK_BLAS(cublasSgemm(handle, CUBLAS_OP_T, CUBLAS_OP_N, M, N, K,
                               &alpha, dAT, K, dB, K, &beta, dC, M));
        CHECK_CUDA(cudaMemcpy(hC.data(), dC, M * N * sizeof(float), cudaMemcpyDeviceToHost));
        cpu_gemm_colmajor(true, false, M, N, K, alpha, hAT.data(), K, hB.data(), K, 0.0f, ref.data(), M);

        float err2 = 0.0f;
        for (size_t i = 0; i < hC.size(); i++) err2 = std::fmax(err2, std::fabs(hC[i] - ref[i]));
        float err = std::fmax(err1, err2);
        std::printf("[1] cublasSgemm (N,N + T,N): max_err=%.6f %s\n", err, err < 1e-3f ? "PASSED" : "FAILED");
        if (err >= 1e-3f) fails++;
        CHECK_CUDA(cudaFree(dA)); CHECK_CUDA(cudaFree(dAT));
        CHECK_CUDA(cudaFree(dB)); CHECK_CUDA(cudaFree(dC));
    }

    /* 2. cublasGemmEx (F16->F32 & F16->F16 with CUBLAS_COMPUTE_16F) */
    {
        const int M = 32, N = 24, K = 32;
        std::vector<__half> hA(K * M), hB(K * N), hC16(M * N);
        std::vector<float> fA(K * M), fB(K * N), hC32(M * N, 0.0f), ref(M * N, 0.0f);
        for (int i = 0; i < K * M; i++) { fA[i] = ((i % 5) - 2) * 0.25f; hA[i] = __float2half(fA[i]); }
        for (int i = 0; i < K * N; i++) { fB[i] = ((i % 7) - 3) * 0.25f; hB[i] = __float2half(fB[i]); }

        __half *dA = nullptr, *dB = nullptr, *dC16 = nullptr;
        float *dC32 = nullptr;
        CHECK_CUDA(cudaMalloc(&dA, K * M * sizeof(__half)));
        CHECK_CUDA(cudaMalloc(&dB, K * N * sizeof(__half)));
        CHECK_CUDA(cudaMalloc(&dC32, M * N * sizeof(float)));
        CHECK_CUDA(cudaMalloc(&dC16, M * N * sizeof(__half)));
        CHECK_CUDA(cudaMemcpy(dA, hA.data(), K * M * sizeof(__half), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(dB, hB.data(), K * N * sizeof(__half), cudaMemcpyHostToDevice));

        float a32 = 1.0f, b32 = 0.0f;
        CHECK_BLAS(cublasGemmEx(handle, CUBLAS_OP_T, CUBLAS_OP_N, M, N, K,
                                &a32, dA, CUDA_R_16F, K, dB, CUDA_R_16F, K,
                                &b32, dC32, CUDA_R_32F, M, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT));
        CHECK_CUDA(cudaMemcpy(hC32.data(), dC32, M * N * sizeof(float), cudaMemcpyDeviceToHost));
        cpu_gemm_colmajor(true, false, M, N, K, 1.0f, fA.data(), K, fB.data(), K, 0.0f, ref.data(), M);

        float err32 = 0.0f;
        for (size_t i = 0; i < hC32.size(); i++) err32 = std::fmax(err32, std::fabs(hC32[i] - ref[i]));

        __half a16 = __float2half(1.0f), b16 = __float2half(0.0f);
        CHECK_BLAS(cublasGemmEx(handle, CUBLAS_OP_T, CUBLAS_OP_N, M, N, K,
                                &a16, dA, CUDA_R_16F, K, dB, CUDA_R_16F, K,
                                &b16, dC16, CUDA_R_16F, M, CUBLAS_COMPUTE_16F, CUBLAS_GEMM_DEFAULT));
        CHECK_CUDA(cudaMemcpy(hC16.data(), dC16, M * N * sizeof(__half), cudaMemcpyDeviceToHost));

        float err16 = 0.0f;
        for (size_t i = 0; i < hC16.size(); i++)
            err16 = std::fmax(err16, std::fabs(__half2float(hC16[i]) - ref[i]));
        float err = std::fmax(err32, err16);
        std::printf("[2] cublasGemmEx (F16->F32 & F16->F16): max_err=%.6f %s\n",
                    err, err < 1e-2f ? "PASSED" : "FAILED");
        if (err >= 1e-2f) fails++;
        CHECK_CUDA(cudaFree(dA)); CHECK_CUDA(cudaFree(dB));
        CHECK_CUDA(cudaFree(dC32)); CHECK_CUDA(cudaFree(dC16));
    }

    /* 3. cublasSgemmStridedBatched + cublasSgemmBatched */
    {
        const int M = 17, N = 19, K = 23, B = 4;
        std::vector<float> hA(B * M * K), hB(B * K * N), hC(B * M * N, 0.0f), ref(B * M * N, 0.0f);
        for (size_t i = 0; i < hA.size(); i++) hA[i] = ((int)(i % 7) - 3) * 0.25f;
        for (size_t i = 0; i < hB.size(); i++) hB[i] = ((int)(i % 5) - 2) * 0.25f;

        float *dA = nullptr, *dB = nullptr, *dC = nullptr;
        CHECK_CUDA(cudaMalloc(&dA, hA.size() * sizeof(float)));
        CHECK_CUDA(cudaMalloc(&dB, hB.size() * sizeof(float)));
        CHECK_CUDA(cudaMalloc(&dC, hC.size() * sizeof(float)));
        CHECK_CUDA(cudaMemcpy(dA, hA.data(), hA.size() * sizeof(float), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(dB, hB.data(), hB.size() * sizeof(float), cudaMemcpyHostToDevice));

        float a = 1.0f, b = 0.0f;
        CHECK_BLAS(cublasSgemmStridedBatched(handle, CUBLAS_OP_N, CUBLAS_OP_N, M, N, K,
                                             &a, dA, M, M * K, dB, K, K * N, &b, dC, M, M * N, B));
        CHECK_CUDA(cudaMemcpy(hC.data(), dC, hC.size() * sizeof(float), cudaMemcpyDeviceToHost));
        for (int bi = 0; bi < B; bi++)
            cpu_gemm_colmajor(false, false, M, N, K, 1.0f,
                              hA.data() + bi * M * K, M, hB.data() + bi * K * N, K,
                              0.0f, ref.data() + bi * M * N, M);

        float err_strided = 0.0f;
        for (size_t i = 0; i < hC.size(); i++) err_strided = std::fmax(err_strided, std::fabs(hC[i] - ref[i]));

        std::vector<const float *> hAp(B), hBp(B);
        std::vector<float *> hCp(B);
        for (int bi = 0; bi < B; bi++) {
            hAp[bi] = dA + bi * M * K;
            hBp[bi] = dB + bi * K * N;
            hCp[bi] = dC + bi * M * N;
        }
        const float **dAp = nullptr, **dBp = nullptr;
        float **dCp = nullptr;
        CHECK_CUDA(cudaMalloc(&dAp, B * sizeof(float *)));
        CHECK_CUDA(cudaMalloc(&dBp, B * sizeof(float *)));
        CHECK_CUDA(cudaMalloc(&dCp, B * sizeof(float *)));
        CHECK_CUDA(cudaMemcpy(dAp, hAp.data(), B * sizeof(float *), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(dBp, hBp.data(), B * sizeof(float *), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(dCp, hCp.data(), B * sizeof(float *), cudaMemcpyHostToDevice));

        CHECK_CUDA(cudaMemset(dC, 0, hC.size() * sizeof(float)));
        CHECK_BLAS(cublasSgemmBatched(handle, CUBLAS_OP_N, CUBLAS_OP_N, M, N, K,
                                      &a, dAp, M, dBp, K, &b, dCp, M, B));
        CHECK_CUDA(cudaMemcpy(hC.data(), dC, hC.size() * sizeof(float), cudaMemcpyDeviceToHost));

        float err_ptr = 0.0f;
        for (size_t i = 0; i < hC.size(); i++) err_ptr = std::fmax(err_ptr, std::fabs(hC[i] - ref[i]));
        float err = std::fmax(err_strided, err_ptr);
        std::printf("[3] cublasSgemmStridedBatched + PtrBatched: max_err=%.6f %s\n",
                    err, err < 1e-3f ? "PASSED" : "FAILED");
        if (err >= 1e-3f) fails++;
        CHECK_CUDA(cudaFree(dAp)); CHECK_CUDA(cudaFree(dBp)); CHECK_CUDA(cudaFree(dCp));
        CHECK_CUDA(cudaFree(dA)); CHECK_CUDA(cudaFree(dB)); CHECK_CUDA(cudaFree(dC));
    }

    /* 4. cublasStrsmBatched (RIGHT UPPER N NON_UNIT) */
    {
        const int M = 8, N = 8, B = 2;
        std::vector<float> hA(B * N * N, 0.0f), hB(B * M * N, 0.0f), hB0(B * M * N, 0.0f);
        for (int bi = 0; bi < B; bi++) {
            for (int c = 0; c < N; c++) {
                for (int r = 0; r <= c; r++)
                    hA[bi * N * N + r + c * N] = (r == c) ? 2.0f : 0.25f;
            }
            for (int c = 0; c < N; c++)
                for (int r = 0; r < M; r++)
                    hB0[bi * M * N + r + c * M] = (float)(r + 1 + c + bi);
        }
        hB = hB0;
        float *dA = nullptr, *dB = nullptr;
        CHECK_CUDA(cudaMalloc(&dA, hA.size() * sizeof(float)));
        CHECK_CUDA(cudaMalloc(&dB, hB.size() * sizeof(float)));
        CHECK_CUDA(cudaMemcpy(dA, hA.data(), hA.size() * sizeof(float), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(dB, hB.data(), hB.size() * sizeof(float), cudaMemcpyHostToDevice));

        const float *hAp[2] = {dA, dA + N * N};
        float *hBp[2] = {dB, dB + M * N};
        const float **dAp = nullptr;
        float **dBp = nullptr;
        CHECK_CUDA(cudaMalloc(&dAp, sizeof(hAp)));
        CHECK_CUDA(cudaMalloc(&dBp, sizeof(hBp)));
        CHECK_CUDA(cudaMemcpy(dAp, hAp, sizeof(hAp), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(dBp, hBp, sizeof(hBp), cudaMemcpyHostToDevice));

        float a = 1.0f;
        CHECK_BLAS(cublasStrsmBatched(handle, CUBLAS_SIDE_RIGHT, CUBLAS_FILL_MODE_UPPER,
                                      CUBLAS_OP_N, CUBLAS_DIAG_NON_UNIT, M, N, &a,
                                      dAp, N, dBp, M, B));
        CHECK_CUDA(cudaMemcpy(hB.data(), dB, hB.size() * sizeof(float), cudaMemcpyDeviceToHost));

        float err = 0.0f;
        for (int bi = 0; bi < B; bi++) {
            std::vector<float> prod(M * N, 0.0f);
            cpu_gemm_colmajor(false, false, M, N, N, 1.0f,
                              hB.data() + bi * M * N, M, hA.data() + bi * N * N, N,
                              0.0f, prod.data(), M);
            for (int i = 0; i < M * N; i++)
                err = std::fmax(err, std::fabs(prod[i] - hB0[bi * M * N + i]));
        }
        std::printf("[4] cublasStrsmBatched (RIGHT UPPER): max_err=%.6f %s\n",
                    err, err < 1e-4f ? "PASSED" : "FAILED");
        if (err >= 1e-4f) fails++;
        CHECK_CUDA(cudaFree(dAp)); CHECK_CUDA(cudaFree(dBp));
        CHECK_CUDA(cudaFree(dA)); CHECK_CUDA(cudaFree(dB));
    }

    /* 5. cublasLtMatmul Batched F16->F32 verifying element-unit STRIDED_BATCH_OFFSET */
    {
        const int M = 16, N = 16, K = 16, B = 4;
        const int64_t strideA_e = M * K, strideB_e = K * N, strideC_e = M * N;
        std::vector<__half> hA(B * strideA_e), hB(B * strideB_e);
        std::vector<float> fA(B * strideA_e), fB(B * strideB_e);
        std::vector<float> hC(B * strideC_e, 0.0f), ref(B * strideC_e, 0.0f);
        for (size_t i = 0; i < fA.size(); i++) { fA[i] = ((int)(i % 7) - 3) * 0.25f; hA[i] = __float2half(fA[i]); }
        for (size_t i = 0; i < fB.size(); i++) { fB[i] = ((int)(i % 5) - 2) * 0.25f; hB[i] = __float2half(fB[i]); }

        __half *dA = nullptr, *dB = nullptr;
        float *dC = nullptr;
        CHECK_CUDA(cudaMalloc(&dA, hA.size() * sizeof(__half)));
        CHECK_CUDA(cudaMalloc(&dB, hB.size() * sizeof(__half)));
        CHECK_CUDA(cudaMalloc(&dC, hC.size() * sizeof(float)));
        CHECK_CUDA(cudaMemcpy(dA, hA.data(), hA.size() * sizeof(__half), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(dB, hB.data(), hB.size() * sizeof(__half), cudaMemcpyHostToDevice));

        cublasLtMatmulDesc_t desc = nullptr;
        cublasLtMatrixLayout_t la = nullptr, lb = nullptr, lc = nullptr;
        cublasLtMatmulPreference_t pref = nullptr;
        cublasLtMatmulHeuristicResult_t heur{};
        int n_algos = 0;
        CHECK_BLAS(cublasLtMatmulDescCreate(&desc, CUBLAS_COMPUTE_32F, CUDA_R_32F));
        cublasOperation_t opN = CUBLAS_OP_N;
        CHECK_BLAS(cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_TRANSA, &opN, sizeof(opN)));
        CHECK_BLAS(cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_TRANSB, &opN, sizeof(opN)));
        CHECK_BLAS(cublasLtMatrixLayoutCreate(&la, CUDA_R_16F, M, K, M));
        CHECK_BLAS(cublasLtMatrixLayoutCreate(&lb, CUDA_R_16F, K, N, K));
        CHECK_BLAS(cublasLtMatrixLayoutCreate(&lc, CUDA_R_32F, M, N, M));
        int32_t b32 = B;
        CHECK_BLAS(cublasLtMatrixLayoutSetAttribute(la, CUBLASLT_MATRIX_LAYOUT_BATCH_COUNT, &b32, sizeof(b32)));
        CHECK_BLAS(cublasLtMatrixLayoutSetAttribute(lb, CUBLASLT_MATRIX_LAYOUT_BATCH_COUNT, &b32, sizeof(b32)));
        CHECK_BLAS(cublasLtMatrixLayoutSetAttribute(lc, CUBLASLT_MATRIX_LAYOUT_BATCH_COUNT, &b32, sizeof(b32)));
        CHECK_BLAS(cublasLtMatrixLayoutSetAttribute(la, CUBLASLT_MATRIX_LAYOUT_STRIDED_BATCH_OFFSET, &strideA_e, sizeof(strideA_e)));
        CHECK_BLAS(cublasLtMatrixLayoutSetAttribute(lb, CUBLASLT_MATRIX_LAYOUT_STRIDED_BATCH_OFFSET, &strideB_e, sizeof(strideB_e)));
        CHECK_BLAS(cublasLtMatrixLayoutSetAttribute(lc, CUBLASLT_MATRIX_LAYOUT_STRIDED_BATCH_OFFSET, &strideC_e, sizeof(strideC_e)));
        CHECK_BLAS(cublasLtMatmulPreferenceCreate(&pref));
        CHECK_BLAS(cublasLtMatmulAlgoGetHeuristic(lt, desc, la, lb, lc, lc, pref, 1, &heur, &n_algos));

        float a = 1.0f, b = 0.0f;
        CHECK_BLAS(cublasLtMatmul(lt, desc, &a, dA, la, dB, lb, &b, dC, lc, dC, lc,
                                  &heur.algo, nullptr, 0, nullptr));
        CHECK_CUDA(cudaMemcpy(hC.data(), dC, hC.size() * sizeof(float), cudaMemcpyDeviceToHost));
        for (int bi = 0; bi < B; bi++)
            cpu_gemm_colmajor(false, false, M, N, K, 1.0f,
                              fA.data() + bi * strideA_e, M, fB.data() + bi * strideB_e, K,
                              0.0f, ref.data() + bi * strideC_e, M);

        float err = 0.0f;
        for (size_t i = 0; i < hC.size(); i++) err = std::fmax(err, std::fabs(hC[i] - ref[i]));
        std::printf("[5] cublasLtMatmul Batched (F16->F32, elem stride): max_err=%.6f %s\n",
                    err, (n_algos >= 1 && err < 1e-3f) ? "PASSED" : "FAILED");
        if (n_algos < 1 || err >= 1e-3f) fails++;

        CHECK_BLAS(cublasLtMatmulPreferenceDestroy(pref));
        CHECK_BLAS(cublasLtMatrixLayoutDestroy(la));
        CHECK_BLAS(cublasLtMatrixLayoutDestroy(lb));
        CHECK_BLAS(cublasLtMatrixLayoutDestroy(lc));
        CHECK_BLAS(cublasLtMatmulDescDestroy(desc));
        CHECK_CUDA(cudaFree(dA)); CHECK_CUDA(cudaFree(dB)); CHECK_CUDA(cudaFree(dC));
    }

    /* 6. cublasGemmEx (F32 -> CUDA_R_8F_E4M3 output: C1 regression test) */
    {
        auto cpu_e4m3_to_float = [](uint8_t bits) -> float {
            const int sign = (bits >> 7) & 1;
            const int exp = (bits >> 3) & 0xf;
            const int mant = bits & 0x7;
            float f;
            if (exp == 0)
                f = (mant == 0) ? 0.0f : std::ldexp((float)mant / 8.0f, -6);
            else if (exp == 0xf && mant == 0x7)
                f = NAN;
            else
                f = std::ldexp(1.0f + (float)mant / 8.0f, exp - 7);
            return sign ? -f : f;
        };

        /* M=6, N=1, K=1 with B[0]=1.0f: output directly equals A */
        const int M = 6, N = 1, K = 1;
        const std::vector<float> hA = { 0.0f, -2.5f, 12.0f, 0.005859375f /* 3*2^-9 subnormal */,
                                        1000.0f /* sat +448 */, -1000.0f /* sat -448 */ };
        const std::vector<float> hB = { 1.0f };
        const std::vector<float> hExp = { 0.0f, -2.5f, 12.0f, 0.005859375f, 448.0f, -448.0f };
        std::vector<uint8_t> hC(M * N, 0xaa);

        float *dA = nullptr, *dB = nullptr;
        uint8_t *dC = nullptr;
        CHECK_CUDA(cudaMalloc(&dA, M * K * sizeof(float)));
        CHECK_CUDA(cudaMalloc(&dB, K * N * sizeof(float)));
        CHECK_CUDA(cudaMalloc(&dC, M * N * sizeof(uint8_t)));
        CHECK_CUDA(cudaMemcpy(dA, hA.data(), M * K * sizeof(float), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(dB, hB.data(), K * N * sizeof(float), cudaMemcpyHostToDevice));

        float a = 1.0f, b = 0.0f;
        CHECK_BLAS(cublasGemmEx(handle, CUBLAS_OP_N, CUBLAS_OP_N, M, N, K,
                                &a, dA, CUDA_R_32F, M, dB, CUDA_R_32F, K,
                                &b, dC, CUDA_R_8F_E4M3, M, CUBLAS_COMPUTE_32F,
                                CUBLAS_GEMM_DEFAULT));
        CHECK_CUDA(cudaMemcpy(hC.data(), dC, M * N * sizeof(uint8_t), cudaMemcpyDeviceToHost));

        float max_err = 0.0f;
        bool ok = true;
        for (int i = 0; i < M; i++) {
            float got = cpu_e4m3_to_float(hC[i]);
            float err = std::fabs(got - hExp[i]);
            if (err > max_err) max_err = err;
            if (!(err <= 1e-5f)) ok = false;
        }
        /* Ensure saturation bytes are exact: +448 => 0x7e, -448 => 0xfe */
        if (hC[4] != 0x7e || hC[5] != 0xfe) ok = false;
        std::printf("[6] cublasGemmEx (F32->E4M3 out, subnormal+sat): max_err=%.6f sat=[0x%02x,0x%02x] %s\n",
                    max_err, hC[4], hC[5], ok ? "PASSED" : "FAILED");
        if (!ok) fails++;
        CHECK_CUDA(cudaFree(dA)); CHECK_CUDA(cudaFree(dB)); CHECK_CUDA(cudaFree(dC));
    }

    CHECK_BLAS(cublasLtDestroy(lt));
    CHECK_BLAS(cublasDestroy(handle));

    if (fails) {
        std::printf("CUBLAS SHIM TESTS FAILED (%d failures)!\n", fails);
        return 1;
    }
    std::printf("ALL CUBLAS SHIM TESTS PASSED!\n");
    return 0;
}
