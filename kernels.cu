#include <cuda_fp16.h>
#include <mma.h>

using namespace nvcuda;

__constant__ float c_bias[16];

extern "C" __global__ void vectorAdd(const float *a, const float *b, float *c, int n)
{
	int i = blockIdx.x * blockDim.x + threadIdx.x;
	if (i < n)
		c[i] = a[i] + b[i];
}

extern "C" __global__ void saxpy(float alpha, const float *x, float *y, int n)
{
	int i = blockIdx.x * blockDim.x + threadIdx.x;
	if (i < n)
		y[i] = alpha * x[i] + y[i];
}

extern "C" __global__ void matmul_tiled(const float *A, const float *B, float *C, int N)
{
	__shared__ float As[16][16];
	__shared__ float Bs[16][16];

	int row = blockIdx.y * 16 + threadIdx.y;
	int col = blockIdx.x * 16 + threadIdx.x;
	float sum = 0.0f;

	for (int t = 0; t < N; t += 16) {
		As[threadIdx.y][threadIdx.x] =
			(row < N && (t + threadIdx.x) < N) ?
			A[row * N + t + threadIdx.x] : 0.0f;
		Bs[threadIdx.y][threadIdx.x] =
			((t + threadIdx.y) < N && col < N) ?
			B[(t + threadIdx.y) * N + col] : 0.0f;
		__syncthreads();

		for (int k = 0; k < 16; k++)
			sum += As[threadIdx.y][k] * Bs[k][threadIdx.x];
		__syncthreads();
	}

	if (row < N && col < N)
		C[row * N + col] = sum + c_bias[col & 15];
}

extern "C" __global__ void smem_dyn_test(const float *in, float *out,
					 int n, int floats_per_block)
{
	extern __shared__ float smem[];
	int base = blockIdx.x * floats_per_block;

	for (int i = threadIdx.x; i < floats_per_block; i += blockDim.x) {
		int idx = base + i;
		smem[i] = (idx < n) ? in[idx] : 0.0f;
	}
	__syncthreads();

	for (int i = threadIdx.x; i < floats_per_block; i += blockDim.x) {
		int idx = base + i;
		if (idx < n)
			out[idx] = smem[floats_per_block - 1 - i] + 1.0f;
	}
}

extern "C" __global__ void wmma_fp16_gemm(const half *A, const half *B,
					  float *C, int M, int N, int K)
{
	int warp_id = threadIdx.x >> 5;
	int warp_m = blockIdx.y * 2 + (warp_id >> 1);
	int warp_n = blockIdx.x * 2 + (warp_id & 1);
	int row = warp_m * 16;
	int col = warp_n * 16;

	if (row >= M || col >= N)
		return;

	wmma::fragment<wmma::matrix_a, 16, 16, 16, half, wmma::row_major> a_frag;
	wmma::fragment<wmma::matrix_b, 16, 16, 16, half, wmma::row_major> b_frag;
	wmma::fragment<wmma::accumulator, 16, 16, 16, float> c_frag;
	wmma::fill_fragment(c_frag, 0.0f);

	for (int k = 0; k < K; k += 16) {
		wmma::load_matrix_sync(a_frag, A + row * K + k, K);
		wmma::load_matrix_sync(b_frag, B + k * N + col, N);
		wmma::mma_sync(c_frag, a_frag, b_frag, c_frag);
	}

	wmma::store_matrix_sync(C + row * N + col, c_frag, N, wmma::mem_row_major);
}

extern "C" __global__ void reduce_atomic_spill(const float *in, float *out,
					       int n, int perm)
{
	volatile float scratch[128];
	int idx = blockIdx.x * blockDim.x + threadIdx.x;
	float val = (idx < n) ? in[idx] : 0.0f;
	float acc = 0.0f;

	#pragma unroll 1
	for (int i = 0; i < 128; i++)
		scratch[(i ^ perm) & 127] = (i == (perm & 127)) ? val : 0.0f;

	#pragma unroll 1
	for (int i = 0; i < 128; i++)
		acc += scratch[i];

	if (idx < n)
		atomicAdd(out, acc);
}
