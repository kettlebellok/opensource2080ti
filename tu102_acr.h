/* SPDX-License-Identifier: GPL-2.0 */
#ifndef TU102_ACR_H
#define TU102_ACR_H

#include <linux/types.h>

#define TU102_FALCON_PMU_BASE		0x10a000U
#define TU102_FALCON_GSP_BASE		0x110000U
#define TU102_FALCON_FECS_BASE		0x409000U
#define TU102_FALCON_GPCCS_BASE		0x41a000U
#define TU102_FALCON_SEC2_BASE		0x840000U

/* Falcon core MMIO offsets (relative to falcon base) */
#define NV_FALCON_IRQMCLR		0x014U
#define NV_FALCON_MAILBOX0		0x040U
#define NV_FALCON_MAILBOX1		0x044U
#define NV_FALCON_BOOT_0		0x084U
#define NV_FALCON_CPUCTL		0x100U
#define NV_FALCON_BOOTVEC		0x104U
#define NV_FALCON_HWCFG			0x108U
#define NV_FALCON_DMACTL		0x10cU
#define NV_FALCON_CPUCTL_ALIAS		0x130U
#define NV_FALCON_IMEMC(i)		(0x180U + ((i) * 16U))
#define NV_FALCON_IMEMD(i)		(0x184U + ((i) * 16U))
#define NV_FALCON_IMEMT(i)		(0x188U + ((i) * 16U))
#define NV_FALCON_DMEMC(i)		(0x1c0U + ((i) * 8U))
#define NV_FALCON_DMEMD(i)		(0x1c4U + ((i) * 8U))
#define NV_FALCON_SCTL			0x240U
#define NV_FALCON_ENGCTL		0x3c0U
#define NV_FALCON_SCP_CTL_STAT		0x408U
#define NV_FALCON_FBIF_CTL		0x624U
#define NV_FALCON_EMEMC(i)		(0xac0U + ((i) * 8U))
#define NV_FALCON_EMEMD(i)		(0xac4U + ((i) * 8U))
#define NV_FALCON_CMDQ_HEAD(i)		(0xc00U + ((i) * 8U))
#define NV_FALCON_CMDQ_TAIL(i)		(0xc04U + ((i) * 8U))
#define NV_FALCON_MSGQ_HEAD(i)		(0xc80U + ((i) * 8U))
#define NV_FALCON_MSGQ_TAIL(i)		(0xc84U + ((i) * 8U))

/* MMU WPR info & FECS context switch control */
#define NV_PFB_PRI_MMU_WPR_INFO		0x100cd4U
#define NV_PGRAPH_PRI_FECS_METHOD_DATA	0x409500U
#define NV_PGRAPH_PRI_FECS_METHOD_PUSH	0x409504U
#define NV_PGRAPH_PRI_FECS_CTXSW_MB(i)	(0x409800U + ((i) * 4U))

/* Reserved VRAM space for ACR WPR2 shadow+active regions (above 224 MiB arena) */
#define TU102_ACR_WPR_BASE		0x1e000000ULL

/* ACR LSF IDs & SEC2 RTOS command unit */
#define TU102_ACR_LSF_FECS		2U
#define TU102_ACR_LSF_GPCCS		3U
#define TU102_ACR_LSF_SEC2		7U
#define TU102_ACR_LSF_FLAG_FORCE_PRIV	8U
#define TU102_SEC2_UNIT_INIT		1U
#define TU102_SEC2_UNIT_ACR		7U
#define TU102_SEC2_EMEM_OFFSET		0x01000000U

#define TU102_NVFW_BIN_MAGIC_STD	0x000010deU
#define TU102_NVFW_BIN_MAGIC_BL		0x3b1d14f0U

struct tu102_nvfw_bin_hdr {
	u32 bin_magic;
	u32 bin_ver;
	u32 bin_size;
	u32 header_offset;
	u32 data_offset;
	u32 data_size;
} __packed;

struct tu102_nvfw_hs_hdr {
	u32 sig_dbg_offset;
	u32 sig_dbg_size;
	u32 sig_prod_offset;
	u32 sig_prod_size;
	u32 patch_loc_offset;
	u32 patch_sig_offset;
	u32 hdr_offset;
	u32 hdr_size;
} __packed;

struct tu102_nvfw_hs_load_hdr {
	u32 non_sec_code_off;
	u32 non_sec_code_size;
	u32 data_dma_base;
	u32 data_size;
	u32 num_apps;
	u32 app_code_off;
	u32 app_code_size;
} __packed;

struct tu102_nvfw_bl_desc {
	u32 start_tag;
	u32 dbg_off;
	u32 dbg_size;
	u32 code_size;
} __packed;

struct tu102_wpr_hdr_v1 {
	u32 falcon_id;
	u32 lsb_offset;
	u32 bootstrap_owner;
	u32 lazy_bootstrap;
	u32 bin_version;
	u32 status;
} __packed;

struct tu102_lsb_hdr_v1 {
	u8 signature[0xc0];
	u32 ucode_off;
	u32 ucode_size;
	u32 data_size;
	u32 bl_code_size;
	u32 bl_imem_off;
	u32 bl_data_off;
	u32 bl_data_size;
	u32 app_code_off;
	u32 app_code_size;
	u32 app_data_off;
	u32 app_data_size;
	u32 flags;
} __packed;

struct tu102_bl_dmem_desc_v2 {
	u32 reserved[4];
	u32 signature[4];
	u32 ctx_dma;
	u64 code_dma_base;
	u32 non_sec_code_off;
	u32 non_sec_code_size;
	u32 sec_code_off;
	u32 sec_code_size;
	u32 code_entry_point;
	u64 data_dma_base;
	u32 data_size;
	u32 argc;
	u32 argv;
} __packed;

struct tu102_acr_state {
	bool acr_ready;
	bool fecs_ready;
	u64 wpr_prev;
	u64 wpr_start;
	u64 wpr_end;
	u64 wpr_size;
	u32 fecs_ctx_size;
	u32 ahesasc_mbox0;
	u32 asb_mbox0;
	u32 sec2_sctl;
	u32 fecs_sctl;
	u32 gpccs_sctl;
	u8 *unload_fw_buf;
	size_t unload_fw_size;
};

struct tu102_dev;

static int tu102_acr_boot(struct tu102_dev *dev);
static void tu102_acr_unload(struct tu102_dev *dev);

#endif /* TU102_ACR_H */
