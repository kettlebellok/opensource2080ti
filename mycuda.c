// SPDX-License-Identifier: GPL-2.0
/*
 * Minimal userspace CUDA runtime over /dev/tu102 (no libcuda / nvidia.ko).
 */

#define _POSIX_C_SOURCE 199309L
#include <elf.h>
#include <errno.h>
#include <fcntl.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/ioctl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>

#include "mycuda.h"
#include "tu102_uapi.h"

#define MYCUDA_DEV_PATH "/dev/tu102"
#define MYCUDA_RING_QUARTER_SLOTS TU102_MAX_BATCH_QMDS
#define MYCUDA_RING_MAX_QUARTERS  4U
#define MYCUDA_RING_FALLBACK_QUARTERS 2U
#define MYCUDA_RING_SLOT_SIZE     1024U
#define MYCUDA_RING_CBUF_MAX      768U
#define MYCUDA_SHMEM_WIN_VA       0x0000000ffe000000ULL
#define MYCUDA_LMEM_WIN_VA        0x0000000fff000000ULL

static int g_tu102_fd = -1;

static myCudaPtr_t g_ring_va = 0;
static uint8_t *g_ring_host = NULL;
static int g_ring_direct = 0;
static uint32_t g_ring_quarters = 0;
static uint32_t g_ring_q = 0;
static uint32_t g_batch_count = 0;
static int g_batch_compact = 0;
static int g_qmd_chain = -1;
static uint64_t g_batch_qmd_vas[MYCUDA_RING_QUARTER_SLOTS];
static uint32_t g_quarter_fence[MYCUDA_RING_MAX_QUARTERS] = { 0, 0, 0, 0 };
static int g_async_inflight = 0;

static struct {
	int enabled;
	int registered;
	uint64_t batch_flushes;
	uint64_t batch_qmds;
	uint64_t batch_ring_wait_ns;
	uint64_t batch_h2d_ns;
	uint64_t batch_submit_ns;
	uint64_t sync_calls;
	uint64_t sync_ns;
	uint64_t sync_launch_fallback_calls;
} g_mc_prof;

static uint64_t mc_monotonic_ns(void)
{
	struct timespec ts;

	clock_gettime(CLOCK_MONOTONIC, &ts);
	return (uint64_t)ts.tv_sec * 1000000000ULL + (uint64_t)ts.tv_nsec;
}

static void dump_mycuda_profile(void)
{
	if (!g_mc_prof.enabled)
		return;
	fprintf(stderr,
		"[tu102_profile:mycuda] direct=%d chain=%d batch_flushes=%llu qmds=%llu wait=%.2f ms ring_h2d=%.2f ms submit_ioctl=%.2f ms sync_calls=%llu sync=%.2f ms sync_launch_fallback=%llu\n",
		g_ring_direct,
		(g_qmd_chain > 0) ? 1 : 0,
		(unsigned long long)g_mc_prof.batch_flushes,
		(unsigned long long)g_mc_prof.batch_qmds,
		(double)g_mc_prof.batch_ring_wait_ns / 1e6,
		(double)g_mc_prof.batch_h2d_ns / 1e6,
		(double)g_mc_prof.batch_submit_ns / 1e6,
		(unsigned long long)g_mc_prof.sync_calls,
		(double)g_mc_prof.sync_ns / 1e6,
		(unsigned long long)g_mc_prof.sync_launch_fallback_calls);
}

static myCudaError_t flush_async_batch(int sync);

static inline uint32_t read_u32_le(const uint8_t *p)
{
	return (uint32_t)p[0] | ((uint32_t)p[1] << 8) |
	       ((uint32_t)p[2] << 16) | ((uint32_t)p[3] << 24);
}

static void qmd_set_bits(uint32_t qmd[64], int hi, int lo, uint32_t val)
{
	int width = hi - lo + 1;
	uint32_t mask = (width >= 32) ? 0xffffffffU : ((1U << width) - 1U);
	int word = lo / 32;
	int shift = lo % 32;
	int end_word = hi / 32;

	val &= mask;
	qmd[word] = (qmd[word] & ~(mask << shift)) | (val << shift);
	if (end_word != word && shift > 0) {
		int rem_shift = 32 - shift;

		qmd[end_word] = (qmd[end_word] & ~(mask >> rem_shift)) |
				(val >> rem_shift);
	}
}

/* Turing (TU102, SM 7.5) only supports 32 KiB (9) and 64 KiB (17) SMEM carveouts */
static uint32_t qmd_sm_config_smem(uint32_t size)
{
	if (size > 32U * 1024U)
		return (64U * 1024U / 4096U) + 1U;
	return (32U * 1024U / 4096U) + 1U;
}

const char *myCudaGetErrorString(myCudaError_t err)
{
	switch (err) {
	case myCudaSuccess:
		return "myCudaSuccess";
	case myCudaErrorInvalidValue:
		return "myCudaErrorInvalidValue";
	case myCudaErrorMemoryAllocation:
		return "myCudaErrorMemoryAllocation";
	case myCudaErrorNotReady:
		return "myCudaErrorNotReady (compute engine not booted)";
	case myCudaErrorFileNotFound:
		return "myCudaErrorFileNotFound";
	case myCudaErrorInvalidImage:
		return "myCudaErrorInvalidImage";
	case myCudaErrorSystem:
		return "myCudaErrorSystem";
	default:
		return "myCudaErrorUnknown";
	}
}

static myCudaError_t ensure_open(void)
{
	if (g_tu102_fd >= 0)
		return myCudaSuccess;
	return myCudaInit();
}

myCudaError_t myCudaInit(void)
{
	struct tu102_info info;

	if (g_tu102_fd >= 0)
		return myCudaSuccess;

	if (!g_mc_prof.registered) {
		const char *env = getenv("TU102_PROFILE");

		if (env && atoi(env) > 0) {
			g_mc_prof.enabled = 1;
			atexit(dump_mycuda_profile);
		}
		g_mc_prof.registered = 1;
	}

	g_tu102_fd = open(MYCUDA_DEV_PATH, O_RDWR);
	if (g_tu102_fd < 0)
		return (errno == ENOENT) ? myCudaErrorFileNotFound : myCudaErrorSystem;

	if (ioctl(g_tu102_fd, TU102_IOC_GET_INFO, &info) < 0) {
		close(g_tu102_fd);
		g_tu102_fd = -1;
		return myCudaErrorSystem;
	}

	if (!info.ce_ready) {
		close(g_tu102_fd);
		g_tu102_fd = -1;
		return myCudaErrorNotReady;
	}

	return myCudaSuccess;
}

void myCudaShutdown(void)
{
	if (g_tu102_fd >= 0) {
		if (g_batch_count > 0U || g_async_inflight)
			(void)myCudaStreamSynchronize();
		if (g_ring_direct) {
			if (g_ring_host)
				(void)munmap(g_ring_host, TU102_QMD_RING_SIZE);
		} else {
			if (g_ring_va) {
				struct tu102_vram_free req = { .gpu_va = g_ring_va };

				(void)ioctl(g_tu102_fd, TU102_IOC_VRAM_FREE, &req);
			}
			free(g_ring_host);
		}
		g_ring_va = 0;
		g_ring_host = NULL;
		g_ring_direct = 0;
		g_ring_quarters = 0;
		g_ring_q = 0;
		g_batch_count = 0;
		g_batch_compact = 0;
		memset(g_quarter_fence, 0, sizeof(g_quarter_fence));
		g_async_inflight = 0;
		close(g_tu102_fd);
		g_tu102_fd = -1;
	}
}

myCudaError_t myCudaGetDeviceProperties(struct myCudaDeviceProp *prop)
{
	struct tu102_info info;
	struct tu102_compute_info ci;
	uint32_t i;

	if (!prop)
		return myCudaErrorInvalidValue;
	if (ensure_open() != myCudaSuccess)
		return myCudaErrorSystem;

	if (ioctl(g_tu102_fd, TU102_IOC_GET_INFO, &info) < 0)
		return myCudaErrorSystem;
	if (ioctl(g_tu102_fd, TU102_IOC_COMPUTE_INFO, &ci) < 0)
		return myCudaErrorSystem;

	memset(prop, 0, sizeof(*prop));
	snprintf(prop->name, sizeof(prop->name),
		 "NVIDIA TU102 (RTX 2080 Ti 22GB Custom Runtime)");
	prop->boot0 = info.boot0;
	prop->boot42 = info.boot42;
	prop->pci_vendor = info.pci_nv0 & 0xffffU;
	prop->pci_device = (info.pci_nv0 >> 16) & 0xffffU;
	prop->total_vram_bytes = info.vram_size;
	prop->arena_base = ci.vram_arena_base;
	prop->arena_size = ci.vram_arena_size;
	prop->arena_free_bytes = ci.vram_free_bytes;
	prop->gpc_count = ci.gpc_count;
	prop->tpc_count = ci.tpc_count;
	prop->sm_count = ci.sm_count;
	prop->cuda_cores = ci.cuda_cores;
	for (i = 0; i < 8U; i++)
		prop->tpc_per_gpc[i] = ci.tpc_per_gpc[i];
	prop->ce_ready = info.ce_ready;
	prop->ce_runlist = info.ce_runlist;
	prop->gr_runlist = ci.gr_runlist;
	prop->pgraph_status = ci.pgraph_status;
	prop->fecs_cpuctl = ci.fecs_cpuctl;
	prop->gpccs_cpuctl = ci.gpccs_cpuctl;
	prop->sec2_cpuctl = ci.sec2_cpuctl;
	prop->gsp_cpuctl = ci.gsp_cpuctl;
	prop->acr_ready = ci.acr_ready;
	prop->fecs_ready = ci.fecs_ready;
	prop->sec2_sctl = ci.sec2_sctl;
	prop->fecs_ctx_size = ci.fecs_ctx_size;
	prop->wpr_start = ci.wpr_start;
	prop->wpr_end = ci.wpr_end;
	prop->compute_ready = ci.compute_ready;
	prop->temp_mc = info.temp_mc;
	return myCudaSuccess;
}

myCudaError_t myCudaMalloc(myCudaPtr_t *devPtr, size_t size)
{
	struct tu102_vram_alloc req;
	myCudaError_t err;

	if (!devPtr || !size)
		return myCudaErrorInvalidValue;
	err = ensure_open();
	if (err != myCudaSuccess)
		return err;

	memset(&req, 0, sizeof(req));
	req.size = (uint64_t)size;
	req.align = (size >= 65536ULL) ? 65536ULL : 4096ULL;

	if (ioctl(g_tu102_fd, TU102_IOC_VRAM_ALLOC, &req) < 0)
		return (errno == ENOMEM || errno == ENOSPC) ?
		       myCudaErrorMemoryAllocation : myCudaErrorSystem;

	*devPtr = req.gpu_va;
	return myCudaSuccess;
}

myCudaError_t myCudaFree(myCudaPtr_t devPtr)
{
	struct tu102_vram_free req;
	myCudaError_t err;

	if (!devPtr)
		return myCudaSuccess;
	err = ensure_open();
	if (err != myCudaSuccess)
		return err;

	if (g_batch_count > 0U || g_async_inflight) {
		err = myCudaStreamSynchronize();
		if (err != myCudaSuccess)
			return err;
	}

	req.gpu_va = devPtr;
	if (ioctl(g_tu102_fd, TU102_IOC_VRAM_FREE, &req) < 0)
		return (errno == ENOENT) ? myCudaErrorInvalidValue : myCudaErrorSystem;

	return myCudaSuccess;
}

myCudaError_t myCudaMemcpyTimed(void *dst, const void *src, size_t count,
				myCudaMemcpyKind_t kind, uint64_t *elapsed_ns)
{
	struct tu102_memcpy req;
	myCudaError_t err;

	if (!dst || !src)
		return myCudaErrorInvalidValue;
	if (kind != myCudaMemcpyHostToDevice &&
	    kind != myCudaMemcpyDeviceToHost &&
	    kind != myCudaMemcpyDeviceToDevice)
		return myCudaErrorInvalidValue;

	err = ensure_open();
	if (err != myCudaSuccess)
		return err;

	if (g_batch_count > 0U) {
		err = flush_async_batch(0);
		if (err != myCudaSuccess)
			return err;
	}

	memset(&req, 0, sizeof(req));
	req.dst = (uint64_t)(uintptr_t)dst;
	req.src = (uint64_t)(uintptr_t)src;
	req.bytes = (uint64_t)count;
	req.kind = (uint32_t)kind;

	if (ioctl(g_tu102_fd, TU102_IOC_MEMCPY, &req) < 0)
		return (errno == EINVAL) ? myCudaErrorInvalidValue : myCudaErrorSystem;

	if (elapsed_ns)
		*elapsed_ns = req.elapsed_ns;
	return myCudaSuccess;
}

myCudaError_t myCudaMemcpy(void *dst, const void *src, size_t count,
			   myCudaMemcpyKind_t kind)
{
	return myCudaMemcpyTimed(dst, src, count, kind, NULL);
}

myCudaError_t myCudaMemset(myCudaPtr_t devPtr, int value, size_t count)
{
	struct tu102_memset req;
	myCudaError_t err;

	if (!devPtr)
		return myCudaErrorInvalidValue;
	err = ensure_open();
	if (err != myCudaSuccess)
		return err;

	if (g_batch_count > 0U) {
		err = flush_async_batch(0);
		if (err != myCudaSuccess)
			return err;
	}

	memset(&req, 0, sizeof(req));
	req.dst_va = devPtr;
	req.bytes = (uint64_t)count;
	req.value = (uint32_t)(value & 0xff);

	if (ioctl(g_tu102_fd, TU102_IOC_MEMSET, &req) < 0)
		return (errno == EINVAL) ? myCudaErrorInvalidValue : myCudaErrorSystem;

	return myCudaSuccess;
}

myCudaError_t myCudaStreamSynchronize(void)
{
	struct tu102_compute_sync sreq;
	myCudaError_t err;

	err = ensure_open();
	if (err != myCudaSuccess)
		return err;

	if (g_batch_count > 0U)
		return flush_async_batch(1);

	if (!g_async_inflight)
		return myCudaSuccess;

	memset(&sreq, 0, sizeof(sreq));
	sreq.target_fence = 0U;
	sreq.timeout_ms = 5000U;
	{
		uint64_t t0 = g_mc_prof.enabled ? mc_monotonic_ns() : 0;

		if (ioctl(g_tu102_fd, TU102_IOC_COMPUTE_SYNC, &sreq) < 0)
			return myCudaErrorSystem;
		if (g_mc_prof.enabled) {
			g_mc_prof.sync_calls++;
			g_mc_prof.sync_ns += mc_monotonic_ns() - t0;
		}
	}

	memset(g_quarter_fence, 0, sizeof(g_quarter_fence));
	g_async_inflight = 0;
	return myCudaSuccess;
}

myCudaError_t myCudaDeviceSynchronize(void)
{
	return myCudaStreamSynchronize();
}

static int cmp_param_ordinal(const void *a, const void *b)
{
	const struct myCudaParamInfo *pa = (const struct myCudaParamInfo *)a;
	const struct myCudaParamInfo *pb = (const struct myCudaParamInfo *)b;

	if (pa->ordinal < pb->ordinal)
		return -1;
	if (pa->ordinal > pb->ordinal)
		return 1;
	return 0;
}

static const Elf64_Shdr *find_section(const uint8_t *buf, const Elf64_Ehdr *eh,
				      const char *shstr, size_t shstr_len,
				      const char *target)
{
	const Elf64_Shdr *shdrs = (const Elf64_Shdr *)(buf + eh->e_shoff);
	uint16_t i;

	for (i = 0; i < eh->e_shnum; i++) {
		if (shdrs[i].sh_name < shstr_len &&
		    strcmp(shstr + shdrs[i].sh_name, target) == 0)
			return &shdrs[i];
	}
	return NULL;
}

static void parse_nv_info(const uint8_t *data, size_t len,
			  struct myCudaFunction *fn)
{
	size_t pos = 0;

	while (pos + 4 <= len) {
		uint32_t hdr = read_u32_le(data + pos);
		uint8_t fmt = (uint8_t)(hdr & 0xffU);
		uint8_t attr = (uint8_t)((hdr >> 8) & 0xffU);
		uint16_t val_or_len = (uint16_t)(hdr >> 16);

		pos += 4;
		if (fmt == 0x01U || fmt == 0x02U || fmt == 0x03U) {
			if (attr == 0x19U && !fn->param_total_size)
				fn->param_total_size = val_or_len;
			continue;
		}
		if (fmt != 0x04U)
			break;
		if (pos + val_or_len > len)
			break;

		if (attr == 0x0aU && val_or_len >= 8U) {
			/* EIATTR_PARAM_CBANK: [symidx(4), offset(2) | size(2)] */
			uint32_t w1 = read_u32_le(data + pos + 4);

			fn->param_cbank_offset = w1 & 0xffffU;
			fn->param_total_size = (w1 >> 16) & 0xffffU;
		} else if (attr == 0x17U && val_or_len >= 12U &&
			   fn->n_params < MYCUDA_MAX_PARAMS) {
			/* EIATTR_KPARAM_INFO */
			uint32_t w1 = read_u32_le(data + pos + 4);
			uint32_t w2 = read_u32_le(data + pos + 8);
			struct myCudaParamInfo *p = &fn->params[fn->n_params++];

			p->ordinal = (uint16_t)(w1 & 0xffffU);
			p->offset = (uint16_t)((w1 >> 16) & 0xffffU);
			p->size = (uint16_t)((w2 >> 18) & 0x3fffU);
		} else if ((attr == 0x11U || attr == 0x12U) && val_or_len >= 8U) {
			uint32_t sz = read_u32_le(data + pos + 4);

			if (sz > fn->local_size)
				fn->local_size = sz;
		} else if (attr == 0x05U && val_or_len >= 12U) {
			fn->max_threads = read_u32_le(data + pos + 4);
		} else if (attr == 0x2fU && val_or_len >= 8U && !fn->reg_count) {
			fn->reg_count = read_u32_le(data + pos + 4);
		}

		pos += val_or_len;
	}

	if (fn->n_params > 1U)
		qsort(fn->params, fn->n_params, sizeof(fn->params[0]),
		      cmp_param_ordinal);
}

static void parse_global_nv_info(const uint8_t *data, size_t len,
				 uint32_t target_symidx,
				 struct myCudaFunction *fn)
{
	size_t pos = 0;

	while (pos + 4 <= len) {
		uint32_t hdr = read_u32_le(data + pos);
		uint8_t fmt = (uint8_t)(hdr & 0xffU);
		uint8_t attr = (uint8_t)((hdr >> 8) & 0xffU);
		uint16_t val_or_len = (uint16_t)(hdr >> 16);

		pos += 4;
		if (fmt == 0x01U || fmt == 0x02U || fmt == 0x03U)
			continue;
		if (fmt != 0x04U || pos + val_or_len > len)
			break;

		if (val_or_len >= 8U &&
		    read_u32_le(data + pos) == target_symidx) {
			uint32_t val = read_u32_le(data + pos + 4);

			if ((attr == 0x11U || attr == 0x12U) &&
			    val > fn->local_size)
				fn->local_size = val;
			else if (attr == 0x2fU && !fn->reg_count)
				fn->reg_count = val;
		}

		pos += val_or_len;
	}
}

myCudaError_t myCudaModuleLoad(struct myCudaModule *mod, const char *cubin_path)
{
	FILE *fp;
	struct stat st;
	uint8_t *buf = NULL;
	const Elf64_Ehdr *eh;
	const Elf64_Shdr *shdrs, *shstr_sec, *global_info_sec;
	const Elf64_Shdr *symtab_sec, *strtab_sec;
	const char *shstr;
	size_t shstr_len;
	int32_t *sec_bank = NULL;
	uint16_t i;
	uint32_t b;
	myCudaError_t err = myCudaSuccess;

	if (!mod || !cubin_path)
		return myCudaErrorInvalidValue;

	memset(mod, 0, sizeof(*mod));

	err = ensure_open();
	if (err != myCudaSuccess)
		return err;

	fp = fopen(cubin_path, "rb");
	if (!fp)
		return myCudaErrorFileNotFound;
	if (fstat(fileno(fp), &st) < 0 || st.st_size < (off_t)sizeof(Elf64_Ehdr)) {
		fclose(fp);
		return myCudaErrorInvalidImage;
	}

	buf = malloc((size_t)st.st_size);
	if (!buf) {
		fclose(fp);
		return myCudaErrorMemoryAllocation;
	}
	if (fread(buf, 1, (size_t)st.st_size, fp) != (size_t)st.st_size) {
		free(buf);
		fclose(fp);
		return myCudaErrorInvalidImage;
	}
	fclose(fp);

	eh = (const Elf64_Ehdr *)buf;
	if (memcmp(eh->e_ident, ELFMAG, SELFMAG) != 0 ||
	    eh->e_ident[EI_CLASS] != ELFCLASS64 ||
	    eh->e_shoff == 0 ||
	    eh->e_shoff + (size_t)eh->e_shnum * eh->e_shentsize > (size_t)st.st_size ||
	    eh->e_shstrndx >= eh->e_shnum) {
		free(buf);
		return myCudaErrorInvalidImage;
	}

	shdrs = (const Elf64_Shdr *)(buf + eh->e_shoff);
	shstr_sec = &shdrs[eh->e_shstrndx];
	if (shstr_sec->sh_offset + shstr_sec->sh_size > (size_t)st.st_size) {
		free(buf);
		return myCudaErrorInvalidImage;
	}
	shstr = (const char *)(buf + shstr_sec->sh_offset);
	shstr_len = (size_t)shstr_sec->sh_size;

	sec_bank = malloc((size_t)eh->e_shnum * sizeof(*sec_bank));
	if (!sec_bank) {
		free(buf);
		return myCudaErrorMemoryAllocation;
	}
	for (i = 0; i < eh->e_shnum; i++)
		sec_bank[i] = -1;

	/* Upload module-wide .nv.constant1 .. .nv.constant7 sections */
	for (i = 0; i < eh->e_shnum; i++) {
		const char *sname;
		uint32_t bank, alloc_sz;
		uint8_t *tmp;

		if (shdrs[i].sh_name >= shstr_len)
			continue;
		sname = shstr + shdrs[i].sh_name;
		if (strncmp(sname, ".nv.constant", 12) != 0 ||
		    sname[12] < '1' || sname[12] > '7' || sname[13] != '\0')
			continue;
		if (shdrs[i].sh_size == 0 ||
		    shdrs[i].sh_offset + shdrs[i].sh_size > (size_t)st.st_size)
			continue;

		bank = (uint32_t)(sname[12] - '0');
		if (mod->cbuf_va[bank])
			continue;

		alloc_sz = ((uint32_t)shdrs[i].sh_size + 255U) & ~255U;
		tmp = calloc(1, alloc_sz);
		if (!tmp) {
			err = myCudaErrorMemoryAllocation;
			goto fail;
		}
		memcpy(tmp, buf + shdrs[i].sh_offset, (size_t)shdrs[i].sh_size);

		err = myCudaMalloc(&mod->cbuf_va[bank], alloc_sz);
		if (err != myCudaSuccess) {
			free(tmp);
			goto fail;
		}
		err = myCudaMemcpy((void *)(uintptr_t)mod->cbuf_va[bank], tmp,
				   alloc_sz, myCudaMemcpyHostToDevice);
		free(tmp);
		if (err != myCudaSuccess)
			goto fail;

		mod->cbuf_size[bank] = alloc_sz;
		sec_bank[i] = (int32_t)bank;
	}

	/* Record constant symbol locations from .symtab */
	symtab_sec = find_section(buf, eh, shstr, shstr_len, ".symtab");
	strtab_sec = find_section(buf, eh, shstr, shstr_len, ".strtab");
	if (symtab_sec && strtab_sec &&
	    symtab_sec->sh_offset + symtab_sec->sh_size <= (size_t)st.st_size &&
	    strtab_sec->sh_offset + strtab_sec->sh_size <= (size_t)st.st_size) {
		const Elf64_Sym *syms =
			(const Elf64_Sym *)(buf + symtab_sec->sh_offset);
		const char *strs = (const char *)(buf + strtab_sec->sh_offset);
		size_t n_syms = (size_t)(symtab_sec->sh_size / sizeof(Elf64_Sym));
		size_t s;

		for (s = 0; s < n_syms && mod->n_syms < MYCUDA_MAX_SYMBOLS; s++) {
			uint16_t shndx = syms[s].st_shndx;

			if (ELF64_ST_TYPE(syms[s].st_info) != STT_OBJECT ||
			    shndx >= eh->e_shnum || sec_bank[shndx] < 0 ||
			    syms[s].st_name >= strtab_sec->sh_size)
				continue;

			snprintf(mod->syms[mod->n_syms].name,
				 sizeof(mod->syms[mod->n_syms].name), "%s",
				 strs + syms[s].st_name);
			mod->syms[mod->n_syms].bank = (uint32_t)sec_bank[shndx];
			mod->syms[mod->n_syms].offset = (uint32_t)syms[s].st_value;
			mod->syms[mod->n_syms].size = (uint32_t)syms[s].st_size;
			mod->n_syms++;
		}
	}

	global_info_sec = find_section(buf, eh, shstr, shstr_len, ".nv.info");

	for (i = 0; i < eh->e_shnum && mod->n_funcs < MYCUDA_MAX_FUNCS; i++) {
		const char *sname;
		const char *fname;
		char sec_name[256];
		const Elf64_Shdr *info_sec, *c0_sec, *shared_sec, *local_sec;
		struct myCudaFunction *fn;
		uint32_t symidx;

		if (shdrs[i].sh_name >= shstr_len)
			continue;
		sname = shstr + shdrs[i].sh_name;
		if (strncmp(sname, ".text.", 6) != 0 || shdrs[i].sh_size == 0)
			continue;
		if (shdrs[i].sh_offset + shdrs[i].sh_size > (size_t)st.st_size) {
			err = myCudaErrorInvalidImage;
			goto fail;
		}

		fname = sname + 6;
		fn = &mod->funcs[mod->n_funcs];
		memset(fn, 0, sizeof(*fn));
		snprintf(fn->name, sizeof(fn->name), "%s", fname);
		fn->shader_size = (uint32_t)shdrs[i].sh_size;
		fn->reg_count = (uint32_t)(shdrs[i].sh_info >> 24);
		fn->barrier_count = (uint32_t)((shdrs[i].sh_flags >> 20) & 0x1fU);
		fn->param_cbank_offset = 0x160U;
		symidx = shdrs[i].sh_info & 0xffffffU;

		if (global_info_sec &&
		    global_info_sec->sh_offset + global_info_sec->sh_size <= (size_t)st.st_size)
			parse_global_nv_info(buf + global_info_sec->sh_offset,
					     (size_t)global_info_sec->sh_size,
					     symidx, fn);

		snprintf(sec_name, sizeof(sec_name), ".nv.info.%s", fname);
		info_sec = find_section(buf, eh, shstr, shstr_len, sec_name);
		if (info_sec &&
		    info_sec->sh_offset + info_sec->sh_size <= (size_t)st.st_size)
			parse_nv_info(buf + info_sec->sh_offset,
				      (size_t)info_sec->sh_size, fn);

		snprintf(sec_name, sizeof(sec_name), ".nv.shared.%s", fname);
		shared_sec = find_section(buf, eh, shstr, shstr_len, sec_name);
		if (shared_sec)
			fn->shared_size = (uint32_t)shared_sec->sh_size;

		snprintf(sec_name, sizeof(sec_name), ".nv.local.%s", fname);
		local_sec = find_section(buf, eh, shstr, shstr_len, sec_name);
		if (local_sec && (uint32_t)local_sec->sh_size > fn->local_size)
			fn->local_size = (uint32_t)local_sec->sh_size;

		for (b = 1U; b < MYCUDA_MAX_CBUFS; b++) {
			const Elf64_Shdr *cb_sec;

			fn->cbuf_va[b] = mod->cbuf_va[b];
			fn->cbuf_size[b] = mod->cbuf_size[b];

			snprintf(sec_name, sizeof(sec_name), ".nv.constant%u.%s",
				 b, fname);
			cb_sec = find_section(buf, eh, shstr, shstr_len, sec_name);
			if (cb_sec && cb_sec->sh_size > 0 &&
			    cb_sec->sh_offset + cb_sec->sh_size <= (size_t)st.st_size) {
				uint32_t csz = ((uint32_t)cb_sec->sh_size + 255U) & ~255U;
				uint8_t *tmp = calloc(1, csz);

				if (!tmp) {
					err = myCudaErrorMemoryAllocation;
					goto fail;
				}
				memcpy(tmp, buf + cb_sec->sh_offset,
				       (size_t)cb_sec->sh_size);
				err = myCudaMalloc(&fn->cbuf_va[b], csz);
				if (err != myCudaSuccess) {
					free(tmp);
					goto fail;
				}
				err = myCudaMemcpy((void *)(uintptr_t)fn->cbuf_va[b],
						   tmp, csz,
						   myCudaMemcpyHostToDevice);
				free(tmp);
				if (err != myCudaSuccess) {
					myCudaFree(fn->cbuf_va[b]);
					fn->cbuf_va[b] = mod->cbuf_va[b];
					goto fail;
				}
				fn->cbuf_size[b] = csz;
				fn->cbuf_owned_mask |= (1U << b);
			}
		}

		snprintf(sec_name, sizeof(sec_name), ".nv.constant0.%s", fname);
		c0_sec = find_section(buf, eh, shstr, shstr_len, sec_name);
		if (c0_sec && c0_sec->sh_size > 0 &&
		    c0_sec->sh_offset + c0_sec->sh_size <= (size_t)st.st_size) {
			uint32_t c0_alloc = ((uint32_t)c0_sec->sh_size + 255U) & ~255U;
			fn->cbuf0_init = calloc(1, c0_alloc);
			if (!fn->cbuf0_init) {
				err = myCudaErrorMemoryAllocation;
				goto fail;
			}
			memcpy(fn->cbuf0_init, buf + c0_sec->sh_offset,
			       (size_t)c0_sec->sh_size);
			fn->cbuf0_size = c0_alloc;
		} else {
			uint32_t min_sz = fn->param_cbank_offset +
					  fn->param_total_size;
			fn->cbuf0_size = min_sz > 0x180U ? min_sz : 0x180U;
			fn->cbuf0_size = (fn->cbuf0_size + 255U) & ~255U;
		}

		err = myCudaMalloc(&fn->shader_va, fn->shader_size);
		if (err != myCudaSuccess)
			goto fail;

		err = myCudaMemcpy((void *)(uintptr_t)fn->shader_va,
				   buf + shdrs[i].sh_offset,
				   fn->shader_size,
				   myCudaMemcpyHostToDevice);
		if (err != myCudaSuccess) {
			myCudaFree(fn->shader_va);
			fn->shader_va = 0;
			goto fail;
		}

		mod->n_funcs++;
	}

	free(sec_bank);
	free(buf);
	if (mod->n_funcs == 0U)
		return myCudaErrorInvalidImage;
	return myCudaSuccess;

fail:
	free(sec_bank);
	free(buf);
	myCudaModuleUnload(mod);
	return err;
}

void myCudaModuleUnload(struct myCudaModule *mod)
{
	uint32_t i, b;

	if (!mod)
		return;
	for (i = 0; i < mod->n_funcs; i++) {
		if (mod->funcs[i].shader_va)
			myCudaFree(mod->funcs[i].shader_va);
		for (b = 1U; b < MYCUDA_MAX_CBUFS; b++) {
			if ((mod->funcs[i].cbuf_owned_mask & (1U << b)) &&
			    mod->funcs[i].cbuf_va[b])
				myCudaFree(mod->funcs[i].cbuf_va[b]);
		}
		free(mod->funcs[i].cbuf0_init);
	}
	for (b = 0U; b < MYCUDA_MAX_CBUFS; b++) {
		if (mod->cbuf_va[b])
			myCudaFree(mod->cbuf_va[b]);
	}
	memset(mod, 0, sizeof(*mod));
}

myCudaError_t myCudaModuleGetFunction(const struct myCudaModule *mod,
				      const char *name,
				      const struct myCudaFunction **fn_out)
{
	uint32_t i;

	if (!mod || !name || !fn_out)
		return myCudaErrorInvalidValue;

	for (i = 0; i < mod->n_funcs; i++) {
		if (strcmp(mod->funcs[i].name, name) == 0) {
			*fn_out = &mod->funcs[i];
			return myCudaSuccess;
		}
	}
	return myCudaErrorInvalidValue;
}

myCudaError_t myCudaMemcpyToSymbol(const struct myCudaModule *mod,
				   const char *symbol_name,
				   const void *src,
				   size_t count,
				   size_t offset)
{
	uint32_t i;

	if (!mod || !symbol_name || !src)
		return myCudaErrorInvalidValue;

	for (i = 0; i < mod->n_syms; i++) {
		const struct myCudaSymbol *s = &mod->syms[i];

		if (strcmp(s->name, symbol_name) == 0) {
			if (s->bank >= MYCUDA_MAX_CBUFS || !mod->cbuf_va[s->bank] ||
			    offset + count > s->size)
				return myCudaErrorInvalidValue;
			return myCudaMemcpy((void *)(uintptr_t)(mod->cbuf_va[s->bank] +
								s->offset + offset),
					    src, count,
					    myCudaMemcpyHostToDevice);
		}
	}
	return myCudaErrorInvalidValue;
}

static uint32_t calc_cbuf0_size(const struct myCudaFunction *fn)
{
	uint32_t size = fn->cbuf0_size;
	uint32_t need = fn->param_cbank_offset + fn->param_total_size;

	if (size < need)
		size = need;
	/* QMD CONSTANT_BUFFER_SIZE is (size >> 4) 16-byte units. nvcc
	 * .nv.constant0 is often exactly param_cbank_offset+param_total
	 * (e.g. 0x17c) which truncates the last params (C/y/n) if used raw. */
	if (size < 256U)
		size = 256U;
	return (size + 255U) & ~255U;
}

static myCudaError_t pack_cbuf0_into(const struct myCudaFunction *fn,
				     const uint32_t grid[3],
				     const uint32_t block[3],
				     const void * const *args,
				     uint32_t n_args,
				     uint8_t *cb,
				     uint32_t size)
{
	uint64_t shmem_win = MYCUDA_SHMEM_WIN_VA;
	uint64_t lmem_win = MYCUDA_LMEM_WIN_VA;
	uint64_t gen_off = 0xfffdc0ULL;
	uint32_t i;

	memset(cb, 0, size);
	if (fn->cbuf0_init && fn->cbuf0_size <= size)
		memcpy(cb, fn->cbuf0_init, fn->cbuf0_size);

	/* CUDA ABI system constant buffer offsets inside cbuf0 */
	memcpy(cb + 0x00, &block[0], 4);
	memcpy(cb + 0x04, &block[1], 4);
	memcpy(cb + 0x08, &block[2], 4);
	memcpy(cb + 0x0c, &grid[0], 4);
	memcpy(cb + 0x10, &grid[1], 4);
	memcpy(cb + 0x14, &grid[2], 4);
	memcpy(cb + 0x18, &shmem_win, 8);
	memcpy(cb + 0x20, &lmem_win, 8);
	memcpy(cb + 0x28, &gen_off, 8);

	for (i = 0; i < n_args; i++) {
		uint32_t off = fn->param_cbank_offset + fn->params[i].offset;

		if (!args || !args[i] || off + fn->params[i].size > size)
			return myCudaErrorInvalidValue;
		memcpy(cb + off, args[i], fn->params[i].size);
	}
	return myCudaSuccess;
}

myCudaError_t myCudaPackCbuf0(const struct myCudaFunction *fn,
			      const uint32_t grid[3],
			      const uint32_t block[3],
			      const void * const *args,
			      uint32_t n_args,
			      uint8_t **cbuf0_out,
			      uint32_t *cbuf0_size_out)
{
	uint32_t size;
	uint8_t *cb;
	myCudaError_t err;

	if (!fn || !grid || !block || !cbuf0_out || !cbuf0_size_out)
		return myCudaErrorInvalidValue;
	if (n_args != fn->n_params)
		return myCudaErrorInvalidValue;

	size = calc_cbuf0_size(fn);
	cb = malloc(size);
	if (!cb)
		return myCudaErrorMemoryAllocation;

	err = pack_cbuf0_into(fn, grid, block, args, n_args, cb, size);
	if (err != myCudaSuccess) {
		free(cb);
		return err;
	}

	*cbuf0_out = cb;
	*cbuf0_size_out = size;
	return myCudaSuccess;
}

static int g_smem_env_inited;
static int g_log_smem;
static uint32_t g_dry_smem_cap;
static uint32_t g_max_smem_bytes = 49152U;

static void init_smem_env(void)
{
	const char *e;

	if (g_smem_env_inited)
		return;
	g_smem_env_inited = 1;
	e = getenv("TU102_LOG_SMEM");
	if (e && atoi(e) != 0)
		g_log_smem = 1;
	e = getenv("TU102_ALLOW_64K_SMEM");
	if (e && atoi(e) != 0)
		g_max_smem_bytes = 65536U;
	e = getenv("TU102_DRY_SMEM_CAP");
	if (e && e[0] != '\0') {
		unsigned long v = strtoul(e, NULL, 0);
		if (v > 0UL && v <= 0xffffffffUL)
			g_dry_smem_cap = (uint32_t)v;
	}
}

myCudaError_t myCudaValidateSmem(const struct myCudaFunction *fn,
				 const uint32_t grid[3],
				 const uint32_t block[3],
				 uint32_t shared_mem_dyn,
				 const uint32_t qmd[64])
{
	uint64_t raw_total, total_shared;
	uint32_t qmd17, qmd20;

	if (!fn || !grid || !block)
		return myCudaErrorInvalidValue;

	init_smem_env();
	raw_total = (uint64_t)fn->shared_size + (uint64_t)shared_mem_dyn;
	total_shared = (raw_total + 255ULL) & ~255ULL;
	qmd17 = qmd ? qmd[17] : 0U;
	qmd20 = qmd ? qmd[20] : 0U;

	if (total_shared > (uint64_t)g_max_smem_bytes) {
		fprintf(stderr,
			"mycuda: total_shared=%llu (static=%u dyn=%u) exceeds TU102 %uB cap for %s "
			"grid=(%u,%u,%u) block=(%u,%u,%u) qmd17=0x%08x qmd20=0x%08x "
			"(set TU102_ALLOW_64K_SMEM=1 to override)\n",
			(unsigned long long)total_shared, fn->shared_size,
			shared_mem_dyn, g_max_smem_bytes, fn->name,
			grid[0], grid[1], grid[2],
			block[0], block[1], block[2],
			qmd17, qmd20);
		return myCudaErrorInvalidValue;
	}

	if (g_dry_smem_cap > 0U && total_shared > (uint64_t)g_dry_smem_cap) {
		fprintf(stderr,
			"mycuda smem: fn=%s static=%u dyn=%u total=%llu grid=(%u,%u,%u) block=(%u,%u,%u) "
			"qmd17=0x%08x qmd20=0x%08x [BLOCKED by TU102_DRY_SMEM_CAP=%u]\n",
			fn->name, fn->shared_size, shared_mem_dyn,
			(unsigned long long)total_shared,
			grid[0], grid[1], grid[2],
			block[0], block[1], block[2],
			qmd17, qmd20, g_dry_smem_cap);
		return myCudaErrorInvalidValue;
	}

	if (g_log_smem && total_shared > 32768ULL) {
		fprintf(stderr,
			"mycuda smem: fn=%s static=%u dyn=%u total=%llu grid=(%u,%u,%u) block=(%u,%u,%u) "
			"qmd17=0x%08x qmd20=0x%08x\n",
			fn->name, fn->shared_size, shared_mem_dyn,
			(unsigned long long)total_shared,
			grid[0], grid[1], grid[2],
			block[0], block[1], block[2],
			qmd17, qmd20);
	}
	return myCudaSuccess;
}

void myCudaBuildQmd(uint32_t qmd[64],
		    const struct myCudaFunction *fn,
		    const uint32_t grid[3],
		    const uint32_t block[3],
		    uint64_t cbuf0_va,
		    uint32_t cbuf0_size,
		    uint64_t sem_va,
		    uint32_t shared_mem_dyn)
{
	uint32_t total_shared, local_high, barriers, b;

	memset(qmd, 0, 256);

	total_shared = (fn->shared_size + shared_mem_dyn + 255U) & ~255U;
	local_high = fn->local_size ? ((fn->local_size + 0x240U + 31U) & ~31U) : 0U;
	barriers = fn->barrier_count & 0x1fU;
	if (!barriers && total_shared > 0U)
		barriers = 1U;

	/*
	 * QMD Version 02.02 (Volta/Turing NVC3C0 / NVC5C0).
	 * Bit positions verbatim from NVIDIA open-gpu-doc classes/compute/clc3c0qmd.h.
	 */
	qmd_set_bits(qmd, 134, 134, 1U);	/* SM_GLOBAL_CACHING_ENABLE */
	qmd_set_bits(qmd, 189, 189, 1U);	/* INVALIDATE_SHADER_DATA_CACHE */
	qmd_set_bits(qmd, 369, 368, 3U);	/* CWD_MEMBAR_TYPE = L1_MEMBAR */

	qmd_set_bits(qmd, 378, 378, 1U);	/* API_VISIBLE_CALL_LIMIT = NO_CHECK */
	qmd_set_bits(qmd, 382, 382, 0U);	/* SAMPLER_INDEX = INDEPENDENTLY */

	qmd_set_bits(qmd, 415, 384, grid[0]);	/* CTA_RASTER_WIDTH */
	qmd_set_bits(qmd, 431, 416, grid[1]);	/* CTA_RASTER_HEIGHT */
	qmd_set_bits(qmd, 463, 448, grid[2]);	/* CTA_RASTER_DEPTH */

	qmd_set_bits(qmd, 561, 544, total_shared); /* SHARED_MEMORY_SIZE */
	qmd_set_bits(qmd, 568, 562, qmd_sm_config_smem(total_shared));	/* MIN_SM_CONFIG_SHARED_MEM_SIZE */
	qmd_set_bits(qmd, 575, 569, qmd_sm_config_smem(64U * 1024U));	/* MAX_SM_CONFIG_SHARED_MEM_SIZE (TU102) */
	qmd_set_bits(qmd, 579, 576, 2U);	   /* QMD_VERSION = 2 */
	qmd_set_bits(qmd, 583, 580, 2U);	   /* QMD_MAJOR_VERSION = 2 */

	qmd_set_bits(qmd, 607, 592, block[0]);	/* CTA_THREAD_DIMENSION0 */
	qmd_set_bits(qmd, 623, 608, block[1]);	/* CTA_THREAD_DIMENSION1 */
	qmd_set_bits(qmd, 639, 624, block[2]);	/* CTA_THREAD_DIMENSION2 */
	qmd_set_bits(qmd, 656, 648, fn->reg_count ? fn->reg_count : 16U); /* REGISTER_COUNT_V */
	qmd_set_bits(qmd, 663, 657, qmd_sm_config_smem(total_shared));	/* TARGET_SM_CONFIG_SHARED_MEM_SIZE */

	qmd_set_bits(qmd, 951, 928, 0U);		/* SHADER_LOCAL_MEMORY_LOW_SIZE */
	qmd_set_bits(qmd, 959, 955, barriers);		/* BARRIER_COUNT */
	qmd_set_bits(qmd, 983, 960, local_high);	/* SHADER_LOCAL_MEMORY_HIGH_SIZE */
	qmd_set_bits(qmd, 1023, 1016, 0x75U);		/* SASS_VERSION = sm_75 */

	/* Constant Buffer 0 */
	qmd_set_bits(qmd, 640, 640, 1U);	/* CONSTANT_BUFFER_VALID(0) */
	qmd_set_bits(qmd, 1055, 1024, (uint32_t)(cbuf0_va & 0xffffffffULL));
	qmd_set_bits(qmd, 1072, 1056, (uint32_t)((cbuf0_va >> 32) & 0x1ffffULL));
	qmd_set_bits(qmd, 1074, 1074, 1U);	/* CONSTANT_BUFFER_INVALIDATE(0) */
	qmd_set_bits(qmd, 1087, 1075, ((cbuf0_size + 255U) & ~255U) >> 4);

	/* Constant Buffers 1..7 (e.g. .nv.constant2 / .nv.constant3) */
	for (b = 1U; b < MYCUDA_MAX_CBUFS; b++) {
		int base = (int)b * 64;

		if (!fn->cbuf_va[b] || !fn->cbuf_size[b])
			continue;
		qmd_set_bits(qmd, 640 + (int)b, 640 + (int)b, 1U);
		qmd_set_bits(qmd, 1055 + base, 1024 + base,
			     (uint32_t)(fn->cbuf_va[b] & 0xffffffffULL));
		qmd_set_bits(qmd, 1072 + base, 1056 + base,
			     (uint32_t)((fn->cbuf_va[b] >> 32) & 0x1ffffULL));
		qmd_set_bits(qmd, 1074 + base, 1074 + base, 0U);	/* immutable bank 1..7 */
		qmd_set_bits(qmd, 1087 + base, 1075 + base,
			     ((fn->cbuf_size[b] + 255U) & ~255U) >> 4);
	}

	/* 64-bit Program VA (Turing NVC5C0) */
	qmd_set_bits(qmd, 1567, 1536, (uint32_t)(fn->shader_va & 0xffffffffULL));
	qmd_set_bits(qmd, 1584, 1568, (uint32_t)((fn->shader_va >> 32) & 0x1ffffULL));

	/* QMD hardware semaphore release (distinguishes QMD completion vs pushbuf WFI) */
	if (sem_va != 0ULL) {
		qmd_set_bits(qmd, 138, 138, 1U);	/* SEMAPHORE_RELEASE_ENABLE0_TRUE */
		qmd_set_bits(qmd, 366, 366, 1U);	/* RELEASE_MEMBAR_TYPE_FE_SYSMEMBAR */
		qmd_set_bits(qmd, 767, 736, (uint32_t)(sem_va & 0xffffffffULL));
		qmd_set_bits(qmd, 775, 768, (uint32_t)((sem_va >> 32) & 0xffULL));
		qmd_set_bits(qmd, 799, 799, 1U);	/* RELEASE0_STRUCTURE_SIZE_ONE_WORD */
		qmd_set_bits(qmd, 831, 800, 0x1337c0deU);
	}
}

myCudaError_t myCudaSubmitQmd(myCudaPtr_t qmd_va,
			      const struct myCudaFunction *fn,
			      myCudaPtr_t cbuf0_va,
			      myCudaPtr_t sem_va,
			      const uint32_t grid[3],
			      const uint32_t block[3],
			      uint32_t shared_mem_dyn)
{
	struct tu102_compute_launch req;
	myCudaError_t err;

	if (!fn || !grid || !block)
		return myCudaErrorInvalidValue;
	err = ensure_open();
	if (err != myCudaSuccess)
		return err;

	memset(&req, 0, sizeof(req));
	req.qmd_va = qmd_va;
	req.shader_va = fn->shader_va;
	req.cbuf0_va = cbuf0_va;
	req.sem_va = sem_va;
	req.grid[0] = grid[0];
	req.grid[1] = grid[1];
	req.grid[2] = grid[2];
	req.block[0] = block[0];
	req.block[1] = block[1];
	req.block[2] = block[2];
	req.shared_mem = fn->shared_size + shared_mem_dyn;
	req.timeout_ms = 5000U;

	if (ioctl(g_tu102_fd, TU102_IOC_COMPUTE_LAUNCH, &req) < 0) {
		if (errno == ENXIO)
			return myCudaErrorNotReady;
		if (errno == EINVAL)
			return myCudaErrorInvalidValue;
		return myCudaErrorSystem;
	}
	return myCudaSuccess;
}

myCudaError_t myCudaLaunchKernel(const struct myCudaFunction *fn,
				 const uint32_t grid[3],
				 const uint32_t block[3],
				 const void * const *args,
				 uint32_t n_args,
				 uint32_t shared_mem_dyn)
{
	uint8_t *cb_host = NULL;
	uint32_t cb_size = 0;
	uint32_t qmd[64];
	myCudaPtr_t cb_va = 0, qmd_va = 0, sem_va = 0;
	uint32_t zero_sem = 0;
	myCudaError_t err;

	if (g_mc_prof.enabled)
		g_mc_prof.sync_launch_fallback_calls++;

	if (g_batch_count > 0U || g_async_inflight) {
		err = myCudaStreamSynchronize();
		if (err != myCudaSuccess)
			return err;
	}

	err = myCudaPackCbuf0(fn, grid, block, args, n_args, &cb_host, &cb_size);
	if (err != myCudaSuccess)
		return err;

	err = myCudaMalloc(&cb_va, cb_size);
	if (err != myCudaSuccess)
		goto out;
	err = myCudaMalloc(&qmd_va, 256);
	if (err != myCudaSuccess)
		goto out;
	err = myCudaMalloc(&sem_va, 16);
	if (err != myCudaSuccess)
		goto out;

	err = myCudaMemcpy((void *)(uintptr_t)cb_va, cb_host, cb_size,
			   myCudaMemcpyHostToDevice);
	if (err != myCudaSuccess)
		goto out;
	err = myCudaMemcpy((void *)(uintptr_t)sem_va, &zero_sem, sizeof(zero_sem),
			   myCudaMemcpyHostToDevice);
	if (err != myCudaSuccess)
		goto out;

	myCudaBuildQmd(qmd, fn, grid, block, cb_va, cb_size, sem_va, shared_mem_dyn);
	err = myCudaValidateSmem(fn, grid, block, shared_mem_dyn, qmd);
	if (err != myCudaSuccess)
		goto out;
	err = myCudaMemcpy((void *)(uintptr_t)qmd_va, qmd, sizeof(qmd),
			   myCudaMemcpyHostToDevice);
	if (err != myCudaSuccess)
		goto out;

	err = myCudaSubmitQmd(qmd_va, fn, cb_va, sem_va, grid, block,
			      shared_mem_dyn);

out:
	if (sem_va)
		myCudaFree(sem_va);
	if (qmd_va)
		myCudaFree(qmd_va);
	if (cb_va)
		myCudaFree(cb_va);
	free(cb_host);
	return err;
}

static myCudaError_t ensure_async_ring(void)
{
	struct tu102_vram_alloc req;
	const char *direct_env;
	size_t fallback_bytes = (size_t)MYCUDA_RING_FALLBACK_QUARTERS *
				MYCUDA_RING_QUARTER_SLOTS * MYCUDA_RING_SLOT_SIZE;

	if (g_ring_va && g_ring_host)
		return myCudaSuccess;

	/* Opt-in zero-copy coherent 4 MiB QMD ring (slower on Qwen4 due to PCIe QMD/cbuf0 fetches) */
	direct_env = getenv("TU102_DIRECT_RING");
	if (direct_env && atoi(direct_env) > 0) {
		void *mapped = mmap(NULL, TU102_QMD_RING_SIZE,
				    PROT_READ | PROT_WRITE, MAP_SHARED,
				    g_tu102_fd,
				    (off_t)TU102_MMAP_QMD_RING_OFFSET);
		if (mapped != MAP_FAILED) {
			g_ring_host = (uint8_t *)mapped;
			g_ring_va = TU102_QMD_RING_VA;
			g_ring_direct = 1;
			g_ring_quarters = MYCUDA_RING_MAX_QUARTERS;
			g_ring_q = 0U;
			return myCudaSuccess;
		}
	}

	/* Default: 2-half L2-cached GDDR6 VRAM ring uploaded via CE DMA */
	if (!g_ring_host) {
		g_ring_host = malloc(fallback_bytes);
		if (!g_ring_host)
			return myCudaErrorMemoryAllocation;
	}

	if (!g_ring_va) {
		memset(&req, 0, sizeof(req));
		req.size = fallback_bytes;
		req.align = 4096ULL;
		if (ioctl(g_tu102_fd, TU102_IOC_VRAM_ALLOC, &req) < 0)
			return (errno == ENOMEM || errno == ENOSPC) ?
			       myCudaErrorMemoryAllocation : myCudaErrorSystem;
		g_ring_va = req.gpu_va;
	}
	g_ring_direct = 0;
	g_ring_quarters = MYCUDA_RING_FALLBACK_QUARTERS;
	g_ring_q = 0U;
	return myCudaSuccess;
}

static myCudaError_t flush_async_batch(int sync)
{
	struct tu102_memcpy mreq;
	struct tu102_compute_batch breq;
	uint64_t q_base_bytes;
	uint32_t bytes;
	myCudaError_t err;

	if (!g_batch_count) {
		if (sync && g_async_inflight)
			return myCudaStreamSynchronize();
		return myCudaSuccess;
	}

	err = ensure_open();
	if (err != myCudaSuccess)
		return err;

	/* Wait for previous batch in this same ring quarter before overwriting it */
	if (g_quarter_fence[g_ring_q] != 0U) {
		struct tu102_compute_sync sreq;
		uint64_t tw = g_mc_prof.enabled ? mc_monotonic_ns() : 0;

		memset(&sreq, 0, sizeof(sreq));
		sreq.target_fence = g_quarter_fence[g_ring_q];
		sreq.timeout_ms = 5000U;
		if (ioctl(g_tu102_fd, TU102_IOC_COMPUTE_SYNC, &sreq) < 0)
			return myCudaErrorSystem;
		if (g_mc_prof.enabled)
			g_mc_prof.batch_ring_wait_ns += mc_monotonic_ns() - tw;
		g_quarter_fence[g_ring_q] = 0U;
	}

	if (g_qmd_chain < 0) {
		const char *env = getenv("TU102_QMD_CHAIN");

		g_qmd_chain = (env && env[0] == '0' && env[1] == '\0') ? 0 : 1;
	}

	/* Optionally chain consecutive QMDs directly in SKED hardware via DEPENDENT_QMD_POINTER */
	if (g_qmd_chain && g_batch_count > 1U) {
		uint32_t stride = g_batch_compact ? 256U : MYCUDA_RING_SLOT_SIZE;
		uint8_t *q_host = g_ring_host +
				  (size_t)g_ring_q * MYCUDA_RING_QUARTER_SLOTS *
				  MYCUDA_RING_SLOT_SIZE;
		uint32_t k, *q_last;

		for (k = 0; k + 1U < g_batch_count; k++) {
			uint32_t *qk = (uint32_t *)(q_host + (size_t)k * stride);

			qmd_set_bits(qk, 141, 141, 1U);	/* DEPENDENT_QMD_SCHEDULE_ENABLE = TRUE */
			qmd_set_bits(qk, 142, 142, 1U);	/* DEPENDENT_QMD_TYPE = GRID */
			qmd_set_bits(qk, 143, 143, 0U);	/* DEPENDENT_QMD_FIELD_COPY = FALSE */
			qmd_set_bits(qk, 511, 480,
				     (uint32_t)(g_batch_qmd_vas[k + 1U] >> 8));
		}
		q_last = (uint32_t *)(q_host + (size_t)(g_batch_count - 1U) * stride);
		qmd_set_bits(q_last, 141, 141, 0U);
		qmd_set_bits(q_last, 511, 480, 0U);
	}

	if (g_ring_direct) {
		/* Coherent WB sysmem ring: ensure all QMD/cbuf0 writes are visible before doorbell */
		__sync_synchronize();
	} else {
		uint64_t th = g_mc_prof.enabled ? mc_monotonic_ns() : 0;

		q_base_bytes = (uint64_t)g_ring_q * MYCUDA_RING_QUARTER_SLOTS *
			       MYCUDA_RING_SLOT_SIZE;
		bytes = g_batch_count *
			(g_batch_compact ? 256U : MYCUDA_RING_SLOT_SIZE);

		memset(&mreq, 0, sizeof(mreq));
		mreq.dst = g_ring_va + q_base_bytes;
		mreq.src = (uint64_t)(uintptr_t)(g_ring_host + (size_t)q_base_bytes);
		mreq.bytes = bytes;
		mreq.kind = TU102_MEMCPY_H2D;
		if (ioctl(g_tu102_fd, TU102_IOC_MEMCPY, &mreq) < 0)
			return myCudaErrorSystem;
		if (g_mc_prof.enabled)
			g_mc_prof.batch_h2d_ns += mc_monotonic_ns() - th;
	}

	{
		uint64_t ts = g_mc_prof.enabled ? mc_monotonic_ns() : 0;

		memset(&breq, 0, sizeof(breq));
		breq.qmd_vas = (uint64_t)(uintptr_t)g_batch_qmd_vas;
		breq.count = (g_qmd_chain && g_batch_count > 1U) ? 1U : g_batch_count;
		breq.flags = TU102_LAUNCH_SERIALIZE | (sync ? 0U : TU102_LAUNCH_ASYNC);
		breq.timeout_ms = 5000U;
		if (ioctl(g_tu102_fd, TU102_IOC_COMPUTE_SUBMIT_BATCH, &breq) < 0) {
			if (errno == ENXIO)
				return myCudaErrorNotReady;
			if (errno == EINVAL)
				return myCudaErrorInvalidValue;
			return myCudaErrorSystem;
		}
		if (g_mc_prof.enabled) {
			g_mc_prof.batch_flushes++;
			g_mc_prof.batch_qmds += g_batch_count;
			g_mc_prof.batch_submit_ns += mc_monotonic_ns() - ts;
		}
	}

	if (sync) {
		memset(g_quarter_fence, 0, sizeof(g_quarter_fence));
		g_async_inflight = 0;
	} else {
		g_quarter_fence[g_ring_q] = breq.fence_out;
		g_async_inflight = 1;
	}

	g_batch_count = 0U;
	g_batch_compact = 0;
	g_ring_q = (g_ring_q + 1U) % g_ring_quarters;
	return myCudaSuccess;
}

uint32_t myCudaGetCbuf0Size(const struct myCudaFunction *fn)
{
	if (!fn)
		return 0U;
	return calc_cbuf0_size(fn);
}

myCudaError_t myCudaPackCbuf0Into(const struct myCudaFunction *fn,
				  const uint32_t grid[3],
				  const uint32_t block[3],
				  const void * const *args,
				  uint32_t n_args,
				  uint8_t *cb_out,
				  uint32_t cb_size)
{
	if (!fn || !grid || !block || !cb_out)
		return myCudaErrorInvalidValue;
	if (n_args != fn->n_params || cb_size < calc_cbuf0_size(fn))
		return myCudaErrorInvalidValue;
	return pack_cbuf0_into(fn, grid, block, args, n_args, cb_out, cb_size);
}

myCudaError_t myCudaEnqueuePrebuiltQmd(const uint32_t qmd[64])
{
	size_t slot_off;
	myCudaError_t err;

	if (!qmd)
		return myCudaErrorInvalidValue;
	err = ensure_open();
	if (err != myCudaSuccess)
		return err;
	err = ensure_async_ring();
	if (err != myCudaSuccess)
		return err;

	if (g_batch_count > 0U && !g_batch_compact) {
		err = flush_async_batch(0);
		if (err != myCudaSuccess)
			return err;
	}
	if (g_batch_count >= MYCUDA_RING_QUARTER_SLOTS) {
		err = flush_async_batch(0);
		if (err != myCudaSuccess)
			return err;
	}
	if (g_batch_count == 0U)
		g_batch_compact = 1;

	slot_off = (size_t)g_ring_q * MYCUDA_RING_QUARTER_SLOTS *
		   MYCUDA_RING_SLOT_SIZE +
		   (size_t)g_batch_count * 256U;

	memcpy(g_ring_host + slot_off, qmd, 256U);
	g_batch_qmd_vas[g_batch_count++] = g_ring_va + (uint64_t)slot_off;
	return myCudaSuccess;
}

myCudaError_t myCudaFlushAsync(void)
{
	return flush_async_batch(0);
}

myCudaError_t myCudaLaunchKernelAsync(const struct myCudaFunction *fn,
				      const uint32_t grid[3],
				      const uint32_t block[3],
				      const void * const *args,
				      uint32_t n_args,
				      uint32_t shared_mem_dyn)
{
	uint32_t cb_size, slot_idx;
	uint8_t *slot_host;
	myCudaPtr_t slot_va, qmd_va, cb_va;
	myCudaError_t err;

	if (!fn || !grid || !block)
		return myCudaErrorInvalidValue;
	if (n_args != fn->n_params)
		return myCudaErrorInvalidValue;

	err = ensure_open();
	if (err != myCudaSuccess)
		return err;

	cb_size = calc_cbuf0_size(fn);
	if (cb_size > MYCUDA_RING_CBUF_MAX)
		return myCudaLaunchKernel(fn, grid, block, args, n_args,
					  shared_mem_dyn);

	err = ensure_async_ring();
	if (err != myCudaSuccess)
		return err;

	if (g_batch_count > 0U && g_batch_compact) {
		err = flush_async_batch(0);
		if (err != myCudaSuccess)
			return err;
	}
	if (g_batch_count >= MYCUDA_RING_QUARTER_SLOTS) {
		err = flush_async_batch(0);
		if (err != myCudaSuccess)
			return err;
	}
	if (g_batch_count == 0U)
		g_batch_compact = 0;

	slot_idx = g_ring_q * MYCUDA_RING_QUARTER_SLOTS + g_batch_count;
	slot_host = g_ring_host + (size_t)slot_idx * MYCUDA_RING_SLOT_SIZE;
	slot_va = g_ring_va + (uint64_t)slot_idx * MYCUDA_RING_SLOT_SIZE;
	qmd_va = slot_va;
	cb_va = slot_va + 256ULL;

	err = pack_cbuf0_into(fn, grid, block, args, n_args, slot_host + 256U,
			      cb_size);
	if (err != myCudaSuccess)
		return err;

	myCudaBuildQmd((uint32_t *)slot_host, fn, grid, block, cb_va, cb_size,
		       0ULL, shared_mem_dyn);
	err = myCudaValidateSmem(fn, grid, block, shared_mem_dyn,
				 (const uint32_t *)slot_host);
	if (err != myCudaSuccess)
		return err;
	g_batch_qmd_vas[g_batch_count++] = qmd_va;
	return myCudaSuccess;
}
