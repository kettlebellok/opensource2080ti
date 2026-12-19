/* SPDX-License-Identifier: GPL-2.0 WITH Linux-syscall-note */
#ifndef TU102_UAPI_H
#define TU102_UAPI_H

#include <linux/ioctl.h>
#include <linux/types.h>

#define TU102_IOC_MAGIC 'T'

struct tu102_info {
	__u32 boot0;
	__u32 boot42;
	__u32 pci_nv0;
	__u32 pmc_enable;
	__u64 bar0_phys;
	__u64 bar0_size;
	__u64 vram_size;
	__u64 ptimer_ns;
	__s32 temp_mc;
	__u32 temp_valid;
	__u32 temp_raw;
	__u32 pcie_gen;
	__u32 pcie_width;
	__u32 irq_num;
	__u32 irq_count;
	__u32 msi_enabled;
	__u32 _pad;
	__u32 _pad1b;
	__u64 bar1_phys;
	__u64 bar1_size;
	__u64 bar1_vram_base;
	__u32 bar1_bound;
	__u32 _pad2;
	__u32 ce_ready;
	__u32 ce_runlist;
	__u32 ce_reset_id;
	__u32 ce_pri_base;
	__u32 ce_fence;
	__u32 _pad3;
};

struct tu102_reg_rw {
	__u32 offset;
	__u32 value;
};

struct tu102_pramin_test {
	__u64 vram_addr;
	__u32 orig[4];
	__u32 written[4];
	__u32 readback[4];
	__u32 passed;
	__u32 _pad;
};

struct tu102_pramin_rw {
	__u64 vram_addr;
	__u32 value;
	__u32 is_write;
};

struct tu102_irq_test {
	__u32 delay_ms;
	__u32 fired;
	__u64 t_start_ns;
	__u64 t_irq_ns;
	__u64 delta_ns;
	__u32 irq_count;
	__u32 pmc_status;
	__u32 ptimer_status;
	__u32 pmc_en;
};

struct tu102_bar1_map {
	__u64 vram_base;
	__u64 bar1_size;
};

struct tu102_bar1_test {
	__u64 vram_base;
	__u32 bar1_wrote;
	__u32 pramin_read;
	__u32 pramin_wrote;
	__u32 bar1_read;
	__u32 passed;
	__u32 _pad;
};

struct tu102_dma_bench {
	__u32 size_mb;
	__u32 passed;
	__u64 bytes;
	__u64 h2d_ns;
	__u64 d2h_ns;
	__u32 ce_runlist;
	__u32 ce_fence;
	__u32 gp_get;
	__u32 gp_put;
};

#define TU102_MEMCPY_H2D 1U
#define TU102_MEMCPY_D2H 2U
#define TU102_MEMCPY_D2D 3U

struct tu102_vram_alloc {
	__u64 size;
	__u64 align;
	__u64 gpu_va;
	__u64 alloc_size;
};

struct tu102_vram_free {
	__u64 gpu_va;
};

struct tu102_memcpy {
	__u64 dst;
	__u64 src;
	__u64 bytes;
	__u32 kind;
	__u32 _pad;
	__u64 elapsed_ns;
};

struct tu102_memset {
	__u64 dst_va;
	__u64 bytes;
	__u32 value;
	__u32 _pad;
	__u64 elapsed_ns;
};

struct tu102_compute_info {
	__u32 gpc_count;
	__u32 tpc_count;
	__u32 sm_count;
	__u32 cuda_cores;
	__u32 tpc_per_gpc[8];
	__u32 gr_runlist;
	__u32 gr_reset_id;
	__u32 pgraph_status;
	__u32 fecs_cpuctl;
	__u32 fecs_sctl;
	__u32 gpccs_cpuctl;
	__u32 gpccs_sctl;
	__u32 sec2_cpuctl;
	__u32 gsp_cpuctl;
	__u32 compute_ready;
	__u32 acr_ready;
	__u64 vram_arena_base;
	__u64 vram_arena_size;
	__u64 vram_free_bytes;
	__u32 fecs_ready;
	__u32 sec2_sctl;
	__u32 fecs_ctx_size;
	__u32 _pad2;
	__u64 wpr_start;
	__u64 wpr_end;
};

struct tu102_compute_launch {
	__u64 qmd_va;
	__u64 shader_va;
	__u64 cbuf0_va;
	__u64 sem_va;
	__u32 grid[3];
	__u32 block[3];
	__u32 shared_mem;
	__u32 timeout_ms;
	__u32 launched;
	__u32 status;
};

#define TU102_LAUNCH_ASYNC	(1U << 0)
#define TU102_LAUNCH_SERIALIZE	(1U << 1)
#define TU102_MAX_BATCH_QMDS	1024U

#define TU102_QMD_RING_VA		0x00600000ULL
#define TU102_QMD_RING_SIZE		(4ULL * 1024ULL * 1024ULL)
#define TU102_MMAP_QMD_RING_OFFSET	0x40000000ULL

struct tu102_compute_batch {
	__u64 qmd_vas;
	__u32 count;
	__u32 flags;
	__u32 timeout_ms;
	__u32 fence_out;
	__u32 status;
	__u32 _pad;
};

struct tu102_compute_sync {
	__u32 target_fence;
	__u32 timeout_ms;
	__u32 reached_fence;
	__u32 status;
};

#define TU102_IOC_GET_INFO       _IOR(TU102_IOC_MAGIC, 0x01, struct tu102_info)
#define TU102_IOC_REG_READ       _IOWR(TU102_IOC_MAGIC, 0x02, struct tu102_reg_rw)
#define TU102_IOC_REG_WRITE      _IOW(TU102_IOC_MAGIC, 0x03, struct tu102_reg_rw)
#define TU102_IOC_PRAMIN_TEST    _IOWR(TU102_IOC_MAGIC, 0x04, struct tu102_pramin_test)
#define TU102_IOC_PRAMIN_RW      _IOWR(TU102_IOC_MAGIC, 0x05, struct tu102_pramin_rw)
#define TU102_IOC_IRQ_TEST       _IOWR(TU102_IOC_MAGIC, 0x06, struct tu102_irq_test)
#define TU102_IOC_BAR1_MAP       _IOWR(TU102_IOC_MAGIC, 0x07, struct tu102_bar1_map)
#define TU102_IOC_BAR1_TEST      _IOWR(TU102_IOC_MAGIC, 0x08, struct tu102_bar1_test)
#define TU102_IOC_DMA_BENCH      _IOWR(TU102_IOC_MAGIC, 0x09, struct tu102_dma_bench)
#define TU102_IOC_VRAM_ALLOC     _IOWR(TU102_IOC_MAGIC, 0x0a, struct tu102_vram_alloc)
#define TU102_IOC_VRAM_FREE      _IOW(TU102_IOC_MAGIC, 0x0b, struct tu102_vram_free)
#define TU102_IOC_MEMCPY         _IOWR(TU102_IOC_MAGIC, 0x0c, struct tu102_memcpy)
#define TU102_IOC_MEMSET         _IOWR(TU102_IOC_MAGIC, 0x0d, struct tu102_memset)
#define TU102_IOC_COMPUTE_INFO   _IOR(TU102_IOC_MAGIC, 0x0e, struct tu102_compute_info)
#define TU102_IOC_COMPUTE_LAUNCH _IOWR(TU102_IOC_MAGIC, 0x0f, struct tu102_compute_launch)
#define TU102_IOC_COMPUTE_SUBMIT_BATCH _IOWR(TU102_IOC_MAGIC, 0x10, struct tu102_compute_batch)
#define TU102_IOC_COMPUTE_SYNC   _IOWR(TU102_IOC_MAGIC, 0x11, struct tu102_compute_sync)

#endif /* TU102_UAPI_H */
