/* SPDX-License-Identifier: GPL-2.0 */
#ifndef MYCUDA_H
#define MYCUDA_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef uint64_t myCudaPtr_t;

typedef enum myCudaError {
	myCudaSuccess = 0,
	myCudaErrorInvalidValue = 1,
	myCudaErrorMemoryAllocation = 2,
	myCudaErrorNotReady = 3,
	myCudaErrorFileNotFound = 4,
	myCudaErrorInvalidImage = 5,
	myCudaErrorSystem = 6,
} myCudaError_t;

typedef enum myCudaMemcpyKind {
	myCudaMemcpyHostToDevice = 1,
	myCudaMemcpyDeviceToHost = 2,
	myCudaMemcpyDeviceToDevice = 3,
} myCudaMemcpyKind_t;

struct myCudaDeviceProp {
	char name[64];
	uint32_t boot0;
	uint32_t boot42;
	uint32_t pci_vendor;
	uint32_t pci_device;
	uint64_t total_vram_bytes;
	uint64_t arena_base;
	uint64_t arena_size;
	uint64_t arena_free_bytes;
	uint32_t gpc_count;
	uint32_t tpc_count;
	uint32_t sm_count;
	uint32_t cuda_cores;
	uint32_t tpc_per_gpc[8];
	uint32_t ce_ready;
	uint32_t ce_runlist;
	uint32_t gr_runlist;
	uint32_t pgraph_status;
	uint32_t fecs_cpuctl;
	uint32_t gpccs_cpuctl;
	uint32_t sec2_cpuctl;
	uint32_t gsp_cpuctl;
	uint32_t acr_ready;
	uint32_t fecs_ready;
	uint32_t sec2_sctl;
	uint32_t fecs_ctx_size;
	uint64_t wpr_start;
	uint64_t wpr_end;
	uint32_t compute_ready;
	int temp_mc;
};

#define MYCUDA_MAX_PARAMS  64U
#define MYCUDA_MAX_FUNCS   64U
#define MYCUDA_MAX_CBUFS   8U
#define MYCUDA_MAX_SYMBOLS 64U

struct myCudaParamInfo {
	uint16_t ordinal;
	uint16_t offset;
	uint16_t size;
};

struct myCudaSymbol {
	char name[128];
	uint32_t bank;
	uint32_t offset;
	uint32_t size;
};

struct myCudaFunction {
	char name[128];
	myCudaPtr_t shader_va;
	uint32_t shader_size;
	uint32_t reg_count;
	uint32_t shared_size;
	uint32_t local_size;
	uint32_t max_threads;
	uint32_t barrier_count;
	uint32_t param_cbank_offset;
	uint32_t param_total_size;
	uint32_t cbuf0_size;
	uint8_t *cbuf0_init;
	myCudaPtr_t cbuf_va[MYCUDA_MAX_CBUFS];
	uint32_t cbuf_size[MYCUDA_MAX_CBUFS];
	uint32_t cbuf_owned_mask;
	uint32_t n_params;
	struct myCudaParamInfo params[MYCUDA_MAX_PARAMS];
};

struct myCudaModule {
	uint32_t n_funcs;
	struct myCudaFunction funcs[MYCUDA_MAX_FUNCS];
	myCudaPtr_t cbuf_va[MYCUDA_MAX_CBUFS];
	uint32_t cbuf_size[MYCUDA_MAX_CBUFS];
	uint32_t n_syms;
	struct myCudaSymbol syms[MYCUDA_MAX_SYMBOLS];
};

const char *myCudaGetErrorString(myCudaError_t err);

myCudaError_t myCudaInit(void);
void myCudaShutdown(void);
myCudaError_t myCudaGetDeviceProperties(struct myCudaDeviceProp *prop);

myCudaError_t myCudaMalloc(myCudaPtr_t *devPtr, size_t size);
myCudaError_t myCudaFree(myCudaPtr_t devPtr);
myCudaError_t myCudaMemcpy(void *dst, const void *src, size_t count,
			   myCudaMemcpyKind_t kind);
myCudaError_t myCudaMemcpyTimed(void *dst, const void *src, size_t count,
				myCudaMemcpyKind_t kind, uint64_t *elapsed_ns);
myCudaError_t myCudaMemset(myCudaPtr_t devPtr, int value, size_t count);
myCudaError_t myCudaDeviceSynchronize(void);
myCudaError_t myCudaStreamSynchronize(void);

myCudaError_t myCudaModuleLoad(struct myCudaModule *mod, const char *cubin_path);
void myCudaModuleUnload(struct myCudaModule *mod);
myCudaError_t myCudaModuleGetFunction(const struct myCudaModule *mod,
				      const char *name,
				      const struct myCudaFunction **fn_out);
myCudaError_t myCudaMemcpyToSymbol(const struct myCudaModule *mod,
				   const char *symbol_name,
				   const void *src,
				   size_t count,
				   size_t offset);

myCudaError_t myCudaPackCbuf0(const struct myCudaFunction *fn,
			      const uint32_t grid[3],
			      const uint32_t block[3],
			      const void * const *args,
			      uint32_t n_args,
			      uint8_t **cbuf0_out,
			      uint32_t *cbuf0_size_out);

void myCudaBuildQmd(uint32_t qmd[64],
		    const struct myCudaFunction *fn,
		    const uint32_t grid[3],
		    const uint32_t block[3],
		    uint64_t cbuf0_va,
		    uint32_t cbuf0_size,
		    uint64_t sem_va,
		    uint32_t shared_mem_dyn);

myCudaError_t myCudaValidateSmem(const struct myCudaFunction *fn,
				 const uint32_t grid[3],
				 const uint32_t block[3],
				 uint32_t shared_mem_dyn,
				 const uint32_t qmd[64]);

myCudaError_t myCudaSubmitQmd(myCudaPtr_t qmd_va,
			      const struct myCudaFunction *fn,
			      myCudaPtr_t cbuf0_va,
			      myCudaPtr_t sem_va,
			      const uint32_t grid[3],
			      const uint32_t block[3],
			      uint32_t shared_mem_dyn);

myCudaError_t myCudaLaunchKernel(const struct myCudaFunction *fn,
				 const uint32_t grid[3],
				 const uint32_t block[3],
				 const void * const *args,
				 uint32_t n_args,
				 uint32_t shared_mem_dyn);

myCudaError_t myCudaLaunchKernelAsync(const struct myCudaFunction *fn,
				      const uint32_t grid[3],
				      const uint32_t block[3],
				      const void * const *args,
				      uint32_t n_args,
				      uint32_t shared_mem_dyn);

uint32_t myCudaGetCbuf0Size(const struct myCudaFunction *fn);
myCudaError_t myCudaPackCbuf0Into(const struct myCudaFunction *fn,
				  const uint32_t grid[3],
				  const uint32_t block[3],
				  const void * const *args,
				  uint32_t n_args,
				  uint8_t *cb_out,
				  uint32_t cb_size);
myCudaError_t myCudaEnqueuePrebuiltQmd(const uint32_t qmd[64]);
myCudaError_t myCudaFlushAsync(void);

#ifdef __cplusplus
}
#endif

#endif /* MYCUDA_H */
