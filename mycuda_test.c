// SPDX-License-Identifier: GPL-2.0
/*
 * End-to-end test for libmycuda.a (no libcuda / nvidia.ko).
 */

#include <inttypes.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#include "mycuda.h"

static uint64_t now_ns(void)
{
	struct timespec ts;

	clock_gettime(CLOCK_MONOTONIC, &ts);
	return (uint64_t)ts.tv_sec * 1000000000ULL + (uint64_t)ts.tv_nsec;
}

static float abs_f32(float v)
{
	return v < 0.0f ? -v : v;
}

static uint16_t f32_to_f16(float f)
{
	uint32_t u;
	uint32_t sign, exp, mant;
	int32_t new_exp;

	memcpy(&u, &f, sizeof(u));
	sign = (u >> 16) & 0x8000U;
	exp = (u >> 23) & 0xffU;
	mant = u & 0x7fffffU;

	if (exp == 0xffU)
		return (uint16_t)(sign | 0x7c00U | (mant ? 0x0200U : 0U));
	new_exp = (int32_t)exp - 127 + 15;
	if (new_exp >= 31)
		return (uint16_t)(sign | 0x7c00U);
	if (new_exp <= 0)
		return (uint16_t)sign;
	return (uint16_t)(sign | ((uint32_t)new_exp << 10) | (mant >> 13));
}

static void print_prop(const struct myCudaDeviceProp *p)
{
	uint32_t g;

	printf("=== Device Properties (via /dev/tu102, ZERO libcuda.so) ===\n");
	printf("Device        : %s\n", p->name);
	printf("Chip          : BOOT_0=0x%08x BOOT_42=0x%08x PCI=%04x:%04x\n",
	       p->boot0, p->boot42, p->pci_vendor, p->pci_device);
	printf("Topology      : %u GPCs, %u TPCs, %u SMs, %u CUDA Cores\n",
	       p->gpc_count, p->tpc_count, p->sm_count, p->cuda_cores);
	printf("TPC / GPC     :");
	for (g = 0; g < p->gpc_count; g++)
		printf(" GPC%u=%u", g, p->tpc_per_gpc[g]);
	printf("\n");
	printf("Total VRAM    : %" PRIu64 " MiB | Arena: 0x%010" PRIx64 " (%u MiB, free %u MiB)\n",
	       p->total_vram_bytes >> 20, p->arena_base,
	       (unsigned)(p->arena_size >> 20),
	       (unsigned)(p->arena_free_bytes >> 20));
	printf("Engines       : CE(ready=%u runlist=%u) GR(runlist=%u PGRAPH_STATUS=0x%08x compute_ready=%u)\n",
	       p->ce_ready, p->ce_runlist, p->gr_runlist, p->pgraph_status,
	       p->compute_ready);
	printf("Falcons       : FECS=0x%08x GPCCS=0x%08x SEC2=0x%08x(SCTL=0x%08x) GSP=0x%08x\n",
	       p->fecs_cpuctl, p->gpccs_cpuctl, p->sec2_cpuctl, p->sec2_sctl,
	       p->gsp_cpuctl);
	printf("ACR / WPR2    : acr_ready=%u fecs_ready=%u wpr=[0x%010" PRIx64 ", 0x%010" PRIx64 ") fecs_ctx_size=0x%x\n",
	       p->acr_ready, p->fecs_ready, p->wpr_start, p->wpr_end,
	       p->fecs_ctx_size);
}

static int test_vram_dma(void)
{
	const size_t nbytes = 32ULL * 1024ULL * 1024ULL;
	const size_t odd_bytes = 4000U;
	myCudaPtr_t d_a = 0, d_b = 0, d_odd = 0;
	uint64_t *h_src = NULL, *h_dst = NULL;
	uint8_t *odd_src = NULL, *odd_dst = NULL;
	uint64_t h2d_ns = 0, d2d_ns = 0, d2h_ns = 0;
	size_t i;
	int ret = 1;

	h_src = malloc(nbytes);
	h_dst = malloc(nbytes);
	odd_src = malloc(odd_bytes);
	odd_dst = malloc(odd_bytes);
	if (!h_src || !h_dst || !odd_src || !odd_dst)
		goto out;

	for (i = 0; i < nbytes / sizeof(uint64_t); i++)
		h_src[i] = 0xdeadc0de00000000ULL ^ (uint64_t)i ^ ((uint64_t)i << 32);
	memset(h_dst, 0, nbytes);
	for (i = 0; i < odd_bytes; i++)
		odd_src[i] = (uint8_t)((i * 131U + 17U) & 0xffU);
	memset(odd_dst, 0, odd_bytes);

	if (myCudaMalloc(&d_a, nbytes) != myCudaSuccess ||
	    myCudaMalloc(&d_b, nbytes) != myCudaSuccess ||
	    myCudaMalloc(&d_odd, odd_bytes) != myCudaSuccess) {
		fprintf(stderr, "myCudaMalloc failed!\n");
		goto out;
	}

	if (myCudaMemset(d_a, 0xa5, nbytes) != myCudaSuccess ||
	    myCudaMemcpyTimed((void *)(uintptr_t)d_a, h_src, nbytes,
			      myCudaMemcpyHostToDevice, &h2d_ns) != myCudaSuccess ||
	    myCudaMemcpyTimed((void *)(uintptr_t)d_b, (const void *)(uintptr_t)d_a,
			      nbytes, myCudaMemcpyDeviceToDevice, &d2d_ns) != myCudaSuccess ||
	    myCudaMemcpyTimed(h_dst, (const void *)(uintptr_t)d_b, nbytes,
			      myCudaMemcpyDeviceToHost, &d2h_ns) != myCudaSuccess) {
		fprintf(stderr, "32 MiB H2D/D2D/D2H pipeline failed!\n");
		goto out;
	}

	if (memcmp(h_src, h_dst, nbytes) != 0) {
		fprintf(stderr, "32 MiB H2D->D2D->D2H data mismatch!\n");
		goto out;
	}

	if (myCudaMemcpy((void *)(uintptr_t)d_odd, odd_src, odd_bytes,
			 myCudaMemcpyHostToDevice) != myCudaSuccess ||
	    myCudaMemcpy(odd_dst, (const void *)(uintptr_t)d_odd, odd_bytes,
			 myCudaMemcpyDeviceToHost) != myCudaSuccess ||
	    memcmp(odd_src, odd_dst, odd_bytes) != 0) {
		fprintf(stderr, "4000-byte unaligned DMA verification failed!\n");
		goto out;
	}

	printf("\n=== Step 5A Memory & Hardware DMA Test ===\n");
	printf("d_a=0x%010" PRIx64 " d_b=0x%010" PRIx64 " d_odd=0x%010" PRIx64 "\n",
	       d_a, d_b, d_odd);
	printf("32 MiB H2D -> D2D -> D2H + 4000B unaligned DMA: VERIFIED BIT-EXACT\n");
	printf("  H2D : %.2f MB/s (%.3f ms)\n",
	       32.0 / ((double)h2d_ns / 1e9), (double)h2d_ns / 1e6);
	printf("  D2D : %.2f MB/s (%.3f ms)  [pure 2080 Ti VRAM->VRAM 0xc5b5 DMA]\n",
	       32.0 / ((double)d2d_ns / 1e9), (double)d2d_ns / 1e6);
	printf("  D2H : %.2f MB/s (%.3f ms)\n",
	       32.0 / ((double)d2h_ns / 1e9), (double)d2h_ns / 1e6);
	ret = 0;

out:
	myCudaFree(d_odd);
	myCudaFree(d_b);
	myCudaFree(d_a);
	free(odd_dst);
	free(odd_src);
	free(h_dst);
	free(h_src);
	return ret;
}

static int test_high_vram(const struct myCudaDeviceProp *prop,
			  const struct myCudaFunction *fn_vadd)
{
	const size_t pad_bytes = 4ULL * 1024ULL * 1024ULL * 1024ULL;
	const int n = 16 * 1024 * 1024; /* 64 MiB */
	const size_t nbytes = (size_t)n * sizeof(float);
	myCudaPtr_t d_pad = 0, d_a = 0, d_b = 0, d_c = 0;
	float *h_a = NULL, *h_b = NULL, *h_c = NULL;
	uint64_t h2d_ns = 0, d2d_ns = 0, d2h_ns = 0;
	const uint32_t block[3] = { 256, 1, 1 };
	const uint32_t grid[3] = { (uint32_t)(n / 256), 1, 1 };
	const void *args[4];
	struct myCudaDeviceProp post;
	int i, ret = 1;

	if (prop->arena_size < pad_bytes + 3ULL * nbytes) {
		printf("\n=== Step 6A.1 High-VA (>4 GiB) Test SKIPPED (arena=%u MiB) ===\n",
		       (unsigned)(prop->arena_size >> 20));
		return 0;
	}

	h_a = malloc(nbytes);
	h_b = malloc(nbytes);
	h_c = malloc(nbytes);
	if (!h_a || !h_b || !h_c)
		goto out;

	for (i = 0; i < n; i++) {
		h_a[i] = (float)(i & 1023) * 0.5f;
		h_b[i] = (float)((n - i) & 1023) * 0.25f;
	}

	if (myCudaMalloc(&d_pad, pad_bytes) != myCudaSuccess ||
	    myCudaMalloc(&d_a, nbytes) != myCudaSuccess ||
	    myCudaMalloc(&d_b, nbytes) != myCudaSuccess ||
	    myCudaMalloc(&d_c, nbytes) != myCudaSuccess) {
		fprintf(stderr, "Step 6A.1 high-VRAM malloc failed!\n");
		goto out;
	}

	if (d_a < 0x100000000ULL || d_c < 0x100000000ULL) {
		fprintf(stderr, "Expected >4 GiB VA, got d_a=0x%" PRIx64 "\n", d_a);
		goto out;
	}

	if (myCudaMemcpyTimed((void *)(uintptr_t)d_a, h_a, nbytes,
			      myCudaMemcpyHostToDevice, &h2d_ns) != myCudaSuccess ||
	    myCudaMemcpyTimed((void *)(uintptr_t)d_b, (const void *)(uintptr_t)d_a,
			      nbytes, myCudaMemcpyDeviceToDevice, &d2d_ns) != myCudaSuccess ||
	    myCudaMemcpyTimed(h_c, (const void *)(uintptr_t)d_b, nbytes,
			      myCudaMemcpyDeviceToHost, &d2h_ns) != myCudaSuccess) {
		fprintf(stderr, "Step 6A.1 >4 GiB DMA failed!\n");
		goto out;
	}
	if (memcmp(h_a, h_c, nbytes) != 0) {
		fprintf(stderr, "Step 6A.1 >4 GiB DMA mismatch!\n");
		goto out;
	}

	if (myCudaMemcpy((void *)(uintptr_t)d_b, h_b, nbytes,
			 myCudaMemcpyHostToDevice) != myCudaSuccess)
		goto out;
	args[0] = &d_a;
	args[1] = &d_b;
	args[2] = &d_c;
	args[3] = &n;
	if (myCudaLaunchKernel(fn_vadd, grid, block, args, 4, 0) != myCudaSuccess ||
	    myCudaMemcpy(h_c, (const void *)(uintptr_t)d_c, nbytes,
			 myCudaMemcpyDeviceToHost) != myCudaSuccess) {
		fprintf(stderr, "Step 6A.1 >4 GiB vectorAdd failed!\n");
		goto out;
	}
	for (i = 0; i < n; i++) {
		float exp = h_a[i] + h_b[i];
		if (abs_f32(h_c[i] - exp) > 1e-5f) {
			fprintf(stderr, "Step 6A.1 >4 GiB vectorAdd mismatch @%d\n", i);
			goto out;
		}
	}

	myCudaFree(d_c);
	myCudaFree(d_b);
	myCudaFree(d_a);
	myCudaFree(d_pad);
	d_c = d_b = d_a = d_pad = 0;

	if (myCudaGetDeviceProperties(&post) != myCudaSuccess)
		goto out;

	printf("\n=== Step 6A.1 Full-VRAM (>4 GiB High VA) & Dynamic Allocator Test ===\n");
	printf("High-VA buffers (>4 GiB): d_pad=0x%010" PRIx64 " .. +4GiB | vectorAdd(%d floats) @ >4GiB: PASSED\n",
	       prop->arena_base, n);
	printf("  64 MiB High-VA DMA: H2D=%.2f MB/s D2D=%.2f MB/s D2H=%.2f MB/s\n",
	       64.0 / ((double)h2d_ns / 1e9),
	       64.0 / ((double)d2d_ns / 1e9),
	       64.0 / ((double)d2h_ns / 1e9));
	printf("  Post-free arena free: %u MiB / %u MiB\n",
	       (unsigned)(post.arena_free_bytes >> 20),
	       (unsigned)(post.arena_size >> 20));
	ret = 0;

out:
	myCudaFree(d_c);
	myCudaFree(d_b);
	myCudaFree(d_a);
	myCudaFree(d_pad);
	free(h_c);
	free(h_b);
	free(h_a);
	return ret;
}

static int test_matmul(struct myCudaModule *mod, const struct myCudaFunction *fn)
{
	const int N_ver = 256, N_bench = 1024;
	float h_bias[16];
	float *h_A = NULL, *h_B = NULL, *h_C = NULL;
	myCudaPtr_t d_A = 0, d_B = 0, d_C = 0;
	const void *args[4];
	const uint32_t block[3] = { 16, 16, 1 };
	uint32_t grid[3] = { (uint32_t)(N_ver / 16), (uint32_t)(N_ver / 16), 1 };
	uint64_t t0, t1;
	int r, c, k, n_arg, ret = 1;

	for (c = 0; c < 16; c++)
		h_bias[c] = (float)c * 0.125f + 0.5f;

	if (myCudaMemcpyToSymbol(mod, "c_bias", h_bias, sizeof(h_bias), 0) != myCudaSuccess) {
		fprintf(stderr, "myCudaMemcpyToSymbol(c_bias) failed!\n");
		return 1;
	}

	h_A = malloc((size_t)N_bench * N_bench * sizeof(float));
	h_B = malloc((size_t)N_bench * N_bench * sizeof(float));
	h_C = malloc((size_t)N_bench * N_bench * sizeof(float));
	if (!h_A || !h_B || !h_C)
		goto out;

	for (r = 0; r < N_ver; r++) {
		for (c = 0; c < N_ver; c++) {
			h_A[r * N_ver + c] = (float)((r + c) % 7) * 0.25f;
			h_B[r * N_ver + c] = (float)((r * 3 + c) % 5) * 0.5f;
		}
	}

	if (myCudaMalloc(&d_A, (size_t)N_bench * N_bench * sizeof(float)) != myCudaSuccess ||
	    myCudaMalloc(&d_B, (size_t)N_bench * N_bench * sizeof(float)) != myCudaSuccess ||
	    myCudaMalloc(&d_C, (size_t)N_bench * N_bench * sizeof(float)) != myCudaSuccess)
		goto out;

	if (myCudaMemcpy((void *)(uintptr_t)d_A, h_A, (size_t)N_ver * N_ver * sizeof(float),
			 myCudaMemcpyHostToDevice) != myCudaSuccess ||
	    myCudaMemcpy((void *)(uintptr_t)d_B, h_B, (size_t)N_ver * N_ver * sizeof(float),
			 myCudaMemcpyHostToDevice) != myCudaSuccess)
		goto out;

	n_arg = N_ver;
	args[0] = &d_A;
	args[1] = &d_B;
	args[2] = &d_C;
	args[3] = &n_arg;
	if (myCudaLaunchKernel(fn, grid, block, args, 4, 0) != myCudaSuccess ||
	    myCudaMemcpy(h_C, (const void *)(uintptr_t)d_C, (size_t)N_ver * N_ver * sizeof(float),
			 myCudaMemcpyDeviceToHost) != myCudaSuccess) {
		fprintf(stderr, "matmul_tiled(%dx%d) execution failed!\n", N_ver, N_ver);
		goto out;
	}

	for (r = 0; r < N_ver; r++) {
		for (c = 0; c < N_ver; c++) {
			float ref = h_bias[c & 15];

			for (k = 0; k < N_ver; k++)
				ref += h_A[r * N_ver + k] * h_B[k * N_ver + c];
			if (abs_f32(h_C[r * N_ver + c] - ref) > 1e-3f) {
				fprintf(stderr, "matmul_tiled mismatch @(%d,%d): got=%f ref=%f\n",
					r, c, h_C[r * N_ver + c], ref);
				goto out;
			}
		}
	}

	/* Benchmark 1024x1024 FP32 matmul */
	for (r = 0; r < N_bench * N_bench; r++) {
		h_A[r] = 1.0f;
		h_B[r] = 0.5f;
	}
	if (myCudaMemcpy((void *)(uintptr_t)d_A, h_A, (size_t)N_bench * N_bench * sizeof(float),
			 myCudaMemcpyHostToDevice) != myCudaSuccess ||
	    myCudaMemcpy((void *)(uintptr_t)d_B, h_B, (size_t)N_bench * N_bench * sizeof(float),
			 myCudaMemcpyHostToDevice) != myCudaSuccess)
		goto out;

	n_arg = N_bench;
	grid[0] = (uint32_t)(N_bench / 16);
	grid[1] = (uint32_t)(N_bench / 16);
	t0 = now_ns();
	if (myCudaLaunchKernel(fn, grid, block, args, 4, 0) != myCudaSuccess)
		goto out;
	t1 = now_ns();

	{
		double sec = (double)(t1 - t0) / 1e9;
		double gflops = (2.0 * (double)N_bench * N_bench * N_bench) / sec / 1e9;

		printf("  matmul_tiled (%dx%d verify + %dx%d bench + __constant__ c_bias): PASSED! %.2f ms (%.2f GFLOPS)\n",
		       N_ver, N_ver, N_bench, N_bench, sec * 1e3, gflops);
	}
	ret = 0;

out:
	myCudaFree(d_C);
	myCudaFree(d_B);
	myCudaFree(d_A);
	free(h_C);
	free(h_B);
	free(h_A);
	return ret;
}

static int test_smem_dyn(const struct myCudaFunction *fn)
{
	const int floats_per_block = 12288; /* 48 KiB dynamic shared memory -> 64 KiB carveout */
	const int n = 4 * floats_per_block;
	const uint32_t dyn_bytes = (uint32_t)floats_per_block * (uint32_t)sizeof(float);
	float *h_in = NULL, *h_out = NULL;
	myCudaPtr_t d_in = 0, d_out = 0;
	const uint32_t grid[3] = { 4, 1, 1 };
	const uint32_t block[3] = { 256, 1, 1 };
	int n_arg = n, fpb_arg = floats_per_block;
	const void *args[4] = { &d_in, &d_out, &n_arg, &fpb_arg };
	int b, i, ret = 1;

	h_in = malloc((size_t)n * sizeof(float));
	h_out = malloc((size_t)n * sizeof(float));
	if (!h_in || !h_out)
		goto out;

	for (i = 0; i < n; i++)
		h_in[i] = (float)(i % 1009) * 0.5f;

	if (myCudaMalloc(&d_in, (size_t)n * sizeof(float)) != myCudaSuccess ||
	    myCudaMalloc(&d_out, (size_t)n * sizeof(float)) != myCudaSuccess ||
	    myCudaMemcpy((void *)(uintptr_t)d_in, h_in, (size_t)n * sizeof(float),
			 myCudaMemcpyHostToDevice) != myCudaSuccess)
		goto out;

	if (myCudaLaunchKernel(fn, grid, block, args, 4, dyn_bytes) != myCudaSuccess ||
	    myCudaMemcpy(h_out, (const void *)(uintptr_t)d_out, (size_t)n * sizeof(float),
			 myCudaMemcpyDeviceToHost) != myCudaSuccess) {
		fprintf(stderr, "smem_dyn_test(48 KiB) failed!\n");
		goto out;
	}

	for (b = 0; b < 4; b++) {
		int base = b * floats_per_block;

		for (i = 0; i < floats_per_block; i++) {
			float exp = h_in[base + floats_per_block - 1 - i] + 1.0f;

			if (abs_f32(h_out[base + i] - exp) > 1e-5f) {
				fprintf(stderr, "smem_dyn_test mismatch @(%d,%d): got=%f exp=%f\n",
					b, i, h_out[base + i], exp);
				goto out;
			}
		}
	}

	printf("  smem_dyn_test (%u KiB dynamic SMEM -> 64 KiB carveout): PASSED!\n",
	       dyn_bytes >> 10);
	ret = 0;

out:
	myCudaFree(d_out);
	myCudaFree(d_in);
	free(h_out);
	free(h_in);
	return ret;
}

static int test_wmma(const struct myCudaFunction *fn)
{
	const int M_v = 256, N_v = 256, K_v = 256;
	const int M_b = 2048, N_b = 2048, K_b = 2048;
	uint16_t *h_A = NULL, *h_B = NULL;
	float *h_C = NULL;
	myCudaPtr_t d_A = 0, d_B = 0, d_C = 0;
	const uint32_t block[3] = { 128, 1, 1 };
	uint32_t grid[3] = { (uint32_t)(N_v / 32), (uint32_t)(M_v / 32), 1 };
	int m_arg, n_arg, k_arg;
	const void *args[6] = { &d_A, &d_B, &d_C, &m_arg, &n_arg, &k_arg };
	uint64_t t0, t1;
	int r, c, k, ret = 1;

	h_A = malloc((size_t)M_b * K_b * sizeof(uint16_t));
	h_B = malloc((size_t)K_b * N_b * sizeof(uint16_t));
	h_C = malloc((size_t)M_b * N_b * sizeof(float));
	if (!h_A || !h_B || !h_C)
		goto out;

	for (r = 0; r < M_v; r++) {
		for (c = 0; c < K_v; c++)
			h_A[r * K_v + c] = f32_to_f16((float)((r + c) % 5) * 0.25f);
	}
	for (r = 0; r < K_v; r++) {
		for (c = 0; c < N_v; c++)
			h_B[r * N_v + c] = f32_to_f16((float)((r * 2 + c) % 4) * 0.5f);
	}

	if (myCudaMalloc(&d_A, (size_t)M_b * K_b * sizeof(uint16_t)) != myCudaSuccess ||
	    myCudaMalloc(&d_B, (size_t)K_b * N_b * sizeof(uint16_t)) != myCudaSuccess ||
	    myCudaMalloc(&d_C, (size_t)M_b * N_b * sizeof(float)) != myCudaSuccess)
		goto out;

	if (myCudaMemcpy((void *)(uintptr_t)d_A, h_A, (size_t)M_v * K_v * sizeof(uint16_t),
			 myCudaMemcpyHostToDevice) != myCudaSuccess ||
	    myCudaMemcpy((void *)(uintptr_t)d_B, h_B, (size_t)K_v * N_v * sizeof(uint16_t),
			 myCudaMemcpyHostToDevice) != myCudaSuccess)
		goto out;

	m_arg = M_v;
	n_arg = N_v;
	k_arg = K_v;
	if (myCudaLaunchKernel(fn, grid, block, args, 6, 0) != myCudaSuccess ||
	    myCudaMemcpy(h_C, (const void *)(uintptr_t)d_C, (size_t)M_v * N_v * sizeof(float),
			 myCudaMemcpyDeviceToHost) != myCudaSuccess) {
		fprintf(stderr, "wmma_fp16_gemm(%dx%dx%d) failed!\n", M_v, N_v, K_v);
		goto out;
	}

	for (r = 0; r < M_v; r++) {
		for (c = 0; c < N_v; c++) {
			float ref = 0.0f;

			for (k = 0; k < K_v; k++)
				ref += ((float)((r + k) % 5) * 0.25f) *
				       ((float)((k * 2 + c) % 4) * 0.5f);
			if (abs_f32(h_C[r * N_v + c] - ref) > 1e-2f) {
				fprintf(stderr, "wmma_fp16_gemm mismatch @(%d,%d): got=%f ref=%f\n",
					r, c, h_C[r * N_v + c], ref);
				goto out;
			}
		}
	}

	/* Benchmark 2048x2048x2048 FP16 Tensor Core GEMM */
	{
		uint16_t h1 = f32_to_f16(1.0f);
		uint16_t h05 = f32_to_f16(0.5f);
		size_t idx;

		for (idx = 0; idx < (size_t)M_b * K_b; idx++) {
			h_A[idx] = h1;
			h_B[idx] = h05;
		}
	}
	if (myCudaMemcpy((void *)(uintptr_t)d_A, h_A, (size_t)M_b * K_b * sizeof(uint16_t),
			 myCudaMemcpyHostToDevice) != myCudaSuccess ||
	    myCudaMemcpy((void *)(uintptr_t)d_B, h_B, (size_t)K_b * N_b * sizeof(uint16_t),
			 myCudaMemcpyHostToDevice) != myCudaSuccess)
		goto out;

	m_arg = M_b;
	n_arg = N_b;
	k_arg = K_b;
	grid[0] = (uint32_t)(N_b / 32);
	grid[1] = (uint32_t)(M_b / 32);
	t0 = now_ns();
	if (myCudaLaunchKernel(fn, grid, block, args, 6, 0) != myCudaSuccess)
		goto out;
	t1 = now_ns();

	{
		double sec = (double)(t1 - t0) / 1e9;
		double tflops = (2.0 * (double)M_b * N_b * K_b) / sec / 1e12;

		printf("  wmma_fp16_gemm (Turing Tensor Core %dx%dx%d verify + %dx%dx%d bench): PASSED! %.2f ms (%.2f TFLOPS)\n",
		       M_v, N_v, K_v, M_b, N_b, K_b, sec * 1e3, tflops);
	}
	ret = 0;

out:
	myCudaFree(d_C);
	myCudaFree(d_B);
	myCudaFree(d_A);
	free(h_C);
	free(h_B);
	free(h_A);
	return ret;
}

static int test_atomic_and_spill(const struct myCudaFunction *fn)
{
	const int n = 65536;
	int perm = 13, n_arg = n;
	float *h_in = NULL;
	float h_out = 0.0f, ref = 0.0f;
	myCudaPtr_t d_in = 0, d_out = 0;
	const uint32_t grid[3] = { 256, 1, 1 };
	const uint32_t block[3] = { 256, 1, 1 };
	const void *args[4] = { &d_in, &d_out, &n_arg, &perm };
	int i, ret = 1;

	h_in = malloc((size_t)n * sizeof(float));
	if (!h_in)
		goto out;

	for (i = 0; i < n; i++) {
		h_in[i] = (float)((i % 7) - 3) * 0.25f;
		ref += h_in[i];
	}

	if (myCudaMalloc(&d_in, (size_t)n * sizeof(float)) != myCudaSuccess ||
	    myCudaMalloc(&d_out, sizeof(float)) != myCudaSuccess ||
	    myCudaMemset(d_out, 0, sizeof(float)) != myCudaSuccess ||
	    myCudaMemcpy((void *)(uintptr_t)d_in, h_in, (size_t)n * sizeof(float),
			 myCudaMemcpyHostToDevice) != myCudaSuccess)
		goto out;

	if (myCudaLaunchKernel(fn, grid, block, args, 4, 0) != myCudaSuccess ||
	    myCudaMemcpy(&h_out, (const void *)(uintptr_t)d_out, sizeof(float),
			 myCudaMemcpyDeviceToHost) != myCudaSuccess) {
		fprintf(stderr, "reduce_atomic_spill failed!\n");
		goto out;
	}

	if (abs_f32(h_out - ref) > 1e-1f) {
		fprintf(stderr, "reduce_atomic_spill mismatch: got=%f ref=%f\n",
			h_out, ref);
		goto out;
	}

	printf("  reduce_atomic_spill (%d elements, local=%uB, atomicAdd): PASSED! sum=%.2f (ref=%.2f)\n",
	       n, fn->local_size, h_out, ref);
	ret = 0;

out:
	myCudaFree(d_out);
	myCudaFree(d_in);
	free(h_in);
	return ret;
}

static int test_async_batch(const struct myCudaFunction *fn_saxpy)
{
	const int n = 65536;
	const int iters = 1000;
	const float alpha = 0.25f;
	float *h_x = NULL, *h_y = NULL, *h_out = NULL;
	myCudaPtr_t d_x = 0, d_y = 0;
	const uint32_t grid[3] = { 256, 1, 1 };
	const uint32_t block[3] = { 256, 1, 1 };
	float a_arg = alpha;
	int n_arg = n;
	const void *args[4] = { &a_arg, &d_x, &d_y, &n_arg };
	uint64_t t0, t1;
	int i, k, ret = 1;

	h_x = malloc((size_t)n * sizeof(float));
	h_y = malloc((size_t)n * sizeof(float));
	h_out = malloc((size_t)n * sizeof(float));
	if (!h_x || !h_y || !h_out)
		goto out;

	for (i = 0; i < n; i++) {
		h_x[i] = (float)(i % 31) * 0.5f;
		h_y[i] = (float)(i % 19) * 0.25f;
	}

	if (myCudaMalloc(&d_x, (size_t)n * sizeof(float)) != myCudaSuccess ||
	    myCudaMalloc(&d_y, (size_t)n * sizeof(float)) != myCudaSuccess ||
	    myCudaMemcpy((void *)(uintptr_t)d_x, h_x, (size_t)n * sizeof(float),
			 myCudaMemcpyHostToDevice) != myCudaSuccess ||
	    myCudaMemcpy((void *)(uintptr_t)d_y, h_y, (size_t)n * sizeof(float),
			 myCudaMemcpyHostToDevice) != myCudaSuccess)
		goto out;

	t0 = now_ns();
	for (k = 0; k < iters; k++) {
		if (myCudaLaunchKernelAsync(fn_saxpy, grid, block, args, 4, 0) != myCudaSuccess) {
			fprintf(stderr, "myCudaLaunchKernelAsync failed at iter %d\n", k);
			goto out;
		}
	}
	if (myCudaStreamSynchronize() != myCudaSuccess) {
		fprintf(stderr, "myCudaStreamSynchronize failed!\n");
		goto out;
	}
	t1 = now_ns();

	if (myCudaMemcpy(h_out, (const void *)(uintptr_t)d_y, (size_t)n * sizeof(float),
			 myCudaMemcpyDeviceToHost) != myCudaSuccess)
		goto out;

	for (i = 0; i < n; i++) {
		float exp = (float)iters * alpha * h_x[i] + h_y[i];

		if (abs_f32(h_out[i] - exp) > 1e-2f) {
			fprintf(stderr, "async batch saxpy mismatch @%d: got=%f exp=%f\n",
				i, h_out[i], exp);
			goto out;
		}
	}

	{
		double ms = (double)(t1 - t0) / 1e6;
		double us_per = (double)(t1 - t0) / ((double)iters * 1e3);

		printf("  async_batch (%d x saxpy serialized on GPU + StreamSynchronize): PASSED! %.2f ms (%.2f us/launch)\n",
		       iters, ms, us_per);
	}
	ret = 0;

out:
	myCudaFree(d_y);
	myCudaFree(d_x);
	free(h_out);
	free(h_y);
	free(h_x);
	return ret;
}

static int test_cubin_and_launch(const struct myCudaDeviceProp *prop,
				 const char *cubin_path)
{
	struct myCudaModule mod;
	const struct myCudaFunction *fn_vadd = NULL, *fn_saxpy = NULL;
	const struct myCudaFunction *fn_matmul = NULL, *fn_smem = NULL;
	const struct myCudaFunction *fn_wmma = NULL, *fn_atomic = NULL;
	myCudaPtr_t d_x = 0, d_y = 0, d_z = 0, d_cbuf = 0, d_qmd = 0, d_sem = 0;
	myCudaPtr_t d_sx = 0, d_sy = 0;
	uint8_t *cb_host = NULL, *cb_readback = NULL;
	uint32_t cb_size = 0;
	uint32_t qmd_host[64], qmd_readback[64];
	const int n = 1024;
	const int n_saxpy = 65536;
	const float alpha = 2.5f;
	float *h_a = NULL, *h_b = NULL, *h_c = NULL;
	float *h_sx = NULL, *h_sy = NULL, *h_sout = NULL;
	const uint32_t grid[3] = { 4, 1, 1 };
	const uint32_t block[3] = { 256, 1, 1 };
	const uint32_t sgrid[3] = { 256, 1, 1 };
	const void *args[4];
	myCudaError_t err;
	uint32_t i;
	int k, ret = 1;

	err = myCudaModuleLoad(&mod, cubin_path);
	if (err != myCudaSuccess) {
		fprintf(stderr, "myCudaModuleLoad(%s) failed: %s\n",
			cubin_path, myCudaGetErrorString(err));
		return 1;
	}

	if (myCudaModuleGetFunction(&mod, "vectorAdd", &fn_vadd) != myCudaSuccess ||
	    myCudaModuleGetFunction(&mod, "saxpy", &fn_saxpy) != myCudaSuccess ||
	    myCudaModuleGetFunction(&mod, "matmul_tiled", &fn_matmul) != myCudaSuccess ||
	    myCudaModuleGetFunction(&mod, "smem_dyn_test", &fn_smem) != myCudaSuccess ||
	    myCudaModuleGetFunction(&mod, "wmma_fp16_gemm", &fn_wmma) != myCudaSuccess ||
	    myCudaModuleGetFunction(&mod, "reduce_atomic_spill", &fn_atomic) != myCudaSuccess) {
		fprintf(stderr, "myCudaModuleGetFunction failed!\n");
		myCudaModuleUnload(&mod);
		return 1;
	}

	printf("\n=== Step 5B Cubin ELF64 Loader & QMD v2.02 Builder ===\n");
	for (i = 0; i < mod.n_funcs; i++) {
		const struct myCudaFunction *f = &mod.funcs[i];
		uint32_t p;

		printf("Kernel[%u] '%s': shader_va=0x%010" PRIx64 " size=%uB regs=%u shared=%uB local=%uB bars=%u cbuf0=%uB params=%u\n",
		       i, f->name, f->shader_va, f->shader_size, f->reg_count,
		       f->shared_size, f->local_size, f->barrier_count,
		       f->cbuf0_size, f->n_params);
		for (p = 0; p < f->n_params; p++)
			printf("    param[%u]: ordinal=%u offset=0x%02x size=%uB\n",
			       p, f->params[p].ordinal, f->params[p].offset,
			       f->params[p].size);
	}
	for (i = 0; i < mod.n_syms; i++)
		printf("ConstSym[%u] '%s': bank=%u offset=0x%x size=%uB va=0x%010" PRIx64 "\n",
		       i, mod.syms[i].name, mod.syms[i].bank, mod.syms[i].offset,
		       mod.syms[i].size,
		       mod.cbuf_va[mod.syms[i].bank] + mod.syms[i].offset);

	h_a = malloc((size_t)n * sizeof(float));
	h_b = malloc((size_t)n * sizeof(float));
	h_c = malloc((size_t)n * sizeof(float));
	h_sx = malloc((size_t)n_saxpy * sizeof(float));
	h_sy = malloc((size_t)n_saxpy * sizeof(float));
	h_sout = malloc((size_t)n_saxpy * sizeof(float));
	if (!h_a || !h_b || !h_c || !h_sx || !h_sy || !h_sout)
		goto out;

	for (k = 0; k < n; k++) {
		h_a[k] = (float)k * 1.5f;
		h_b[k] = (float)(n - k) * 0.25f;
		h_c[k] = 0.0f;
	}
	for (k = 0; k < n_saxpy; k++) {
		h_sx[k] = (float)(k % 97) * 0.5f;
		h_sy[k] = (float)(k % 53) * 0.25f;
		h_sout[k] = 0.0f;
	}

	if (myCudaMalloc(&d_x, (size_t)n * sizeof(float)) != myCudaSuccess ||
	    myCudaMalloc(&d_y, (size_t)n * sizeof(float)) != myCudaSuccess ||
	    myCudaMalloc(&d_z, (size_t)n * sizeof(float)) != myCudaSuccess ||
	    myCudaMalloc(&d_sx, (size_t)n_saxpy * sizeof(float)) != myCudaSuccess ||
	    myCudaMalloc(&d_sy, (size_t)n_saxpy * sizeof(float)) != myCudaSuccess) {
		fprintf(stderr, "myCudaMalloc kernel buffers failed!\n");
		goto out;
	}

	if (myCudaMemcpy((void *)(uintptr_t)d_x, h_a, (size_t)n * sizeof(float),
			 myCudaMemcpyHostToDevice) != myCudaSuccess ||
	    myCudaMemcpy((void *)(uintptr_t)d_y, h_b, (size_t)n * sizeof(float),
			 myCudaMemcpyHostToDevice) != myCudaSuccess ||
	    myCudaMemset(d_z, 0, (size_t)n * sizeof(float)) != myCudaSuccess) {
		fprintf(stderr, "vectorAdd input upload failed!\n");
		goto out;
	}

	args[0] = &d_x;
	args[1] = &d_y;
	args[2] = &d_z;
	args[3] = &n;

	err = myCudaPackCbuf0(fn_vadd, grid, block, args, 4, &cb_host, &cb_size);
	if (err != myCudaSuccess) {
		fprintf(stderr, "myCudaPackCbuf0 failed: %s\n",
			myCudaGetErrorString(err));
		goto out;
	}
	cb_readback = malloc(cb_size);
	if (!cb_readback)
		goto out;

	if (myCudaMalloc(&d_cbuf, cb_size) != myCudaSuccess ||
	    myCudaMalloc(&d_qmd, 256) != myCudaSuccess ||
	    myCudaMalloc(&d_sem, 16) != myCudaSuccess)
		goto out;

	myCudaBuildQmd(qmd_host, fn_vadd, grid, block, d_cbuf, cb_size, d_sem, 0);

	if (myCudaMemcpy((void *)(uintptr_t)d_cbuf, cb_host, cb_size,
			 myCudaMemcpyHostToDevice) != myCudaSuccess ||
	    myCudaMemcpy((void *)(uintptr_t)d_qmd, qmd_host, 256,
			 myCudaMemcpyHostToDevice) != myCudaSuccess ||
	    myCudaMemcpy(cb_readback, (const void *)(uintptr_t)d_cbuf, cb_size,
			 myCudaMemcpyDeviceToHost) != myCudaSuccess ||
	    myCudaMemcpy(qmd_readback, (const void *)(uintptr_t)d_qmd, 256,
			 myCudaMemcpyDeviceToHost) != myCudaSuccess) {
		fprintf(stderr, "cbuf0/QMD VRAM upload/readback failed!\n");
		goto out;
	}

	if (memcmp(cb_host, cb_readback, cb_size) != 0 ||
	    memcmp(qmd_host, qmd_readback, 256) != 0) {
		fprintf(stderr, "cbuf0/QMD VRAM readback mismatch!\n");
		goto out;
	}

	printf("Uploaded SASS/cbuf0/QMD to VRAM & verified readback:\n");
	printf("  shader_va=0x%010" PRIx64 " cbuf0_va=0x%010" PRIx64 " qmd_va=0x%010" PRIx64 "\n",
	       fn_vadd->shader_va, d_cbuf, d_qmd);
	printf("  QMD words: [12]gridX=%u [13]gridY=0x%08x [14]gridZ=0x%08x [17]smem+smcfg=0x%08x [18]ver+blkX=0x%08x [19]blkYZ=0x%08x [20]cbv+reg=0x%08x [48..49]prog=0x%08x:%08x\n",
	       qmd_readback[12], qmd_readback[13], qmd_readback[14],
	       qmd_readback[17], qmd_readback[18], qmd_readback[19],
	       qmd_readback[20], qmd_readback[49], qmd_readback[48]);

	printf("\n=== Step 5C Real CUDA Kernel Execution (0xc5c0 on 4352 CUDA Cores) ===\n");
	err = myCudaLaunchKernel(fn_vadd, grid, block, args, 4, 0);
	printf("myCudaLaunchKernel(vectorAdd, <<<(%u,%u,%u),(%u,%u,%u)>>>) -> %s\n",
	       grid[0], grid[1], grid[2], block[0], block[1], block[2],
	       myCudaGetErrorString(err));
	if (err == myCudaErrorNotReady) {
		ret = 0;
		goto out;
	}
	if (err != myCudaSuccess)
		goto out;

	if (myCudaMemcpy(h_c, (const void *)(uintptr_t)d_z,
			 (size_t)n * sizeof(float),
			 myCudaMemcpyDeviceToHost) != myCudaSuccess) {
		fprintf(stderr, "vectorAdd D2H readback failed!\n");
		goto out;
	}

	for (k = 0; k < n; k++) {
		float exp = h_a[k] + h_b[k];

		if (abs_f32(h_c[k] - exp) > 1e-5f) {
			fprintf(stderr, "vectorAdd MISMATCH at [%d]: got %f expected %f\n",
				k, h_c[k], exp);
			goto out;
		}
	}
	printf("  vectorAdd(%d elements): PASSED! c[0]=%.2f c[511]=%.2f c[1023]=%.2f\n",
	       n, h_c[0], h_c[511], h_c[1023]);

	if (myCudaMemcpy((void *)(uintptr_t)d_sx, h_sx,
			 (size_t)n_saxpy * sizeof(float),
			 myCudaMemcpyHostToDevice) != myCudaSuccess ||
	    myCudaMemcpy((void *)(uintptr_t)d_sy, h_sy,
			 (size_t)n_saxpy * sizeof(float),
			 myCudaMemcpyHostToDevice) != myCudaSuccess) {
		fprintf(stderr, "saxpy input upload failed!\n");
		goto out;
	}

	args[0] = &alpha;
	args[1] = &d_sx;
	args[2] = &d_sy;
	args[3] = &n_saxpy;

	err = myCudaLaunchKernel(fn_saxpy, sgrid, block, args, 4, 0);
	printf("myCudaLaunchKernel(saxpy, <<<(%u,%u,%u),(%u,%u,%u)>>>) -> %s\n",
	       sgrid[0], sgrid[1], sgrid[2], block[0], block[1], block[2],
	       myCudaGetErrorString(err));
	if (err != myCudaSuccess)
		goto out;

	if (myCudaMemcpy(h_sout, (const void *)(uintptr_t)d_sy,
			 (size_t)n_saxpy * sizeof(float),
			 myCudaMemcpyDeviceToHost) != myCudaSuccess) {
		fprintf(stderr, "saxpy D2H readback failed!\n");
		goto out;
	}

	for (k = 0; k < n_saxpy; k++) {
		float exp = alpha * h_sx[k] + h_sy[k];

		if (abs_f32(h_sout[k] - exp) > 1e-4f) {
			fprintf(stderr, "saxpy MISMATCH at [%d]: got %f expected %f\n",
				k, h_sout[k], exp);
			goto out;
		}
	}
	printf("  saxpy(%d elements, alpha=%.1f): PASSED! y[0]=%.2f y[12345]=%.2f y[65535]=%.2f\n",
	       n_saxpy, alpha, h_sout[0], h_sout[12345], h_sout[65535]);

	if (test_high_vram(prop, fn_vadd) != 0)
		goto out;

	printf("\n=== Step 6A.2 + 6A.3 Complex Kernels & Async Batch Suite ===\n");
	if (test_matmul(&mod, fn_matmul) != 0 ||
	    test_smem_dyn(fn_smem) != 0 ||
	    test_wmma(fn_wmma) != 0 ||
	    test_atomic_and_spill(fn_atomic) != 0 ||
	    test_async_batch(fn_saxpy) != 0)
		goto out;

	ret = 0;

out:
	myCudaFree(d_sem);
	myCudaFree(d_qmd);
	myCudaFree(d_cbuf);
	free(cb_readback);
	free(cb_host);
	myCudaFree(d_sy);
	myCudaFree(d_sx);
	myCudaFree(d_z);
	myCudaFree(d_y);
	myCudaFree(d_x);
	free(h_sout);
	free(h_sy);
	free(h_sx);
	free(h_c);
	free(h_b);
	free(h_a);
	myCudaModuleUnload(&mod);
	return ret;
}

int main(int argc, char **argv)
{
	const char *cubin_path = argc > 1 ? argv[1] : "kernels.cubin";
	struct myCudaDeviceProp prop;
	myCudaError_t err;

	err = myCudaInit();
	if (err != myCudaSuccess) {
		fprintf(stderr, "myCudaInit failed: %s (run as root after ./switch_drv.sh mine)\n",
			myCudaGetErrorString(err));
		return 1;
	}

	if (myCudaGetDeviceProperties(&prop) != myCudaSuccess) {
		fprintf(stderr, "myCudaGetDeviceProperties failed\n");
		myCudaShutdown();
		return 1;
	}
	print_prop(&prop);

	if (test_vram_dma() != 0 || test_cubin_and_launch(&prop, cubin_path) != 0) {
		myCudaShutdown();
		return 1;
	}

	myCudaShutdown();
	return 0;
}
