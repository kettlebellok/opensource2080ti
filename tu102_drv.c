// SPDX-License-Identifier: GPL-2.0
/*
 * Minimal RTX 2080 Ti (TU102) PCI driver - Step 4:
 *   - Hardware info (Chip ID, VRAM size, Temp, PTIMER, PCIe link, BAR1, CE)
 *   - PRAMIN 1 MiB sliding window VRAM read/write & non-destructive self-test
 *   - PCI MSI/INTx IRQ registration & NV_PTIMER alarm hardware interrupt test
 *   - Hand-built TU102 Ver2 5-level MMU page tables + Instance Block in VRAM
 *   - BAR1 (256 MiB WC) mapping, dynamic window remapping, and mmap() support
 *   - PTOP async Copy Engine discovery, Runlist/Channel/Doorbell, 0xc5b5 DMA
 *   - /dev/tu102 ioctl interface + /sys/kernel/debug/tu102/ debugfs interface
 */

#include <linux/atomic.h>
#include <linux/bitops.h>
#include <linux/completion.h>
#include <linux/debugfs.h>
#include <linux/delay.h>
#include <linux/dma-mapping.h>
#include <linux/err.h>
#include <linux/fs.h>
#include <linux/interrupt.h>
#include <linux/io.h>
#include <linux/jiffies.h>
#include <linux/ktime.h>
#include <linux/list.h>
#include <linux/miscdevice.h>
#include <linux/mm.h>
#include <linux/module.h>
#include <linux/mutex.h>
#include <linux/pci.h>
#include <linux/seq_file.h>
#include <linux/sizes.h>
#include <linux/slab.h>
#include <linux/uaccess.h>
#include <linux/vmalloc.h>

#include "tu102_uapi.h"
#include "tu102_acr.h"
#include "tu102_gsp_r535.h"

#define DRV_NAME "tu102_drv"

static bool gsp_mode;
module_param(gsp_mode, bool, 0444);
MODULE_PARM_DESC(gsp_mode, "Boot GSP-RM 535.113.01 instead of bare-metal ACR/GR (default: false)");

/* BAR0 MMIO register offsets */
#define NV_PMC_BOOT_0			0x000000
#define NV_PMC_INTR_0			0x000100
#define NV_PMC_INTR_1			0x000104
#define NV_PMC_INTR_EN_0		0x000140
#define NV_PMC_INTR_EN_SET_0		0x000160
#define NV_PMC_INTR_EN_CLEAR_0		0x000180
#define NV_PMC_INTR_EN_CLEAR_1		0x000184
#define NV_PMC_INTR_PTIMER		BIT(20)
#define NV_PMC_ENABLE			0x000200
#define NV_PMC_BOOT_42			0x000a00

#define NV_PBUS_BAR0_WINDOW		0x001700
#define NV_PBUS_BAR1_BLOCK		0x001704
#define NV_PBUS_BIND_STATUS		0x001710
#define NV_PFIFO_CFG0			0x002004
#define NV_PFIFO_INTR_0			0x002100
#define NV_PFIFO_INTR_EN_0		0x002140
#define NV_PFIFO_INTR_SCHED_ERROR	0x00254c
#define NV_PFIFO_SCHED_DISABLE		0x002630
#define NV_PFIFO_RUNLIST_PREEMPT	0x002638U
#define NV_PFIFO_RUNLIST_BASE_LO(id)	(0x002b00 + ((id) * 0x10))
#define NV_PFIFO_RUNLIST_BASE_HI(id)	(0x002b04 + ((id) * 0x10))
#define NV_PFIFO_RUNLIST_SUBMIT(id)	(0x002b08 + ((id) * 0x10))
#define NV_PFIFO_RUNLIST_INFO(id)	(0x002b0c + ((id) * 0x10))
#define NV_PFIFO_PBDMA_STATUS(i)	(0x003080 + ((i) * 4))
#define NV_PPBDMA_GP_BASE(i)		(0x040048 + ((i) * 0x2000))
#define NV_PPBDMA_INTR_0(i)		(0x040108 + ((i) * 0x2000))
#define NV_PPBDMA_INTR_EN_0(i)		(0x04010c + ((i) * 0x2000))
#define NV_PPBDMA_TIMEOUT(i)		(0x04012c + ((i) * 0x2000))
#define NV_PPBDMA_HCE_CTRL(i)		(0x04013c + ((i) * 0x2000))
#define NV_PPBDMA_INTR_1(i)		(0x040148 + ((i) * 0x2000))
#define NV_PPBDMA_INTR_EN_1(i)		(0x04014c + ((i) * 0x2000))
#define NV_PBUS_FB_FLUSH		0x070000

#define NV_PTIMER_INTR_0		0x009100
#define NV_PTIMER_INTR_EN_0		0x009140
#define NV_PTIMER_INTR_ALARM		BIT(0)
#define NV_PTIMER_TIME_0		0x009400
#define NV_PTIMER_TIME_1		0x009410
#define NV_PTIMER_ALARM_0		0x009420

#define NV_THERM_I2CS_SENSOR_00		0x020460
#define NV_PTOP_DEVICE_INFO(i)		(0x022700 + ((i) * 4))

#define NV_PBUS_PCI_NV_0		0x088000
#define NV_XVE_MSI_REARM		0x088704

#define NV_PFB_PRI_MMU_LOCAL_MEM_RANGE	0x100ce0

#define NV_PGSP_FALCON_CPUCTL		0x110100
#define NV_PGRAPH_STATUS		0x400700
#define NV_PGRAPH_PRI_FECS_FALCON_CPUCTL 0x409100
#define NV_PGRAPH_PRI_FECS_FALCON_SCTL	0x409240
#define NV_PGRAPH_PRI_FECS_CFG		0x409604
#define NV_PGRAPH_PRI_GPCS_GPCCS_FALCON_CPUCTL 0x41a100
#define NV_PGRAPH_PRI_GPCS_GPCCS_FALCON_SCTL 0x41a240
#define NV_PGRAPH_PRI_GPC_GPCCS_CFG(g)	(0x502608 + ((g) * 0x8000))
#define NV_PSEC_FALCON_CPUCTL		0x840100

#define NV_PRAMIN_BASE			0x700000
#define NV_PRAMIN_SIZE			0x100000

#define NV_PCCSR_CHANNEL_INST(ch)	(0x800000 + ((ch) * 8))
#define NV_PCCSR_CHANNEL(ch)		(0x800004 + ((ch) * 8))

#define NV_PFIFO_TU102_PBDMA_EN		0xb65000
/* TU102 VFN priv=0xb80000, user(TURING_USERMODE_A 0xc461)=+0x30000 -> 0xbb0000 */
#define NV_VFN_DOORBELL			0xbb0090
#define NV_MMU_INVALIDATE_PDB_LO	0xb830a0
#define NV_MMU_INVALIDATE_PDB_HI	0xb830a4
#define NV_MMU_INVALIDATE_TRIGGER	0xb830b0

/* Safe mid-VRAM regions (away from 0x0 and top-of-VRAM WPR/GSP) */
#define TU102_PRAMIN_DEFAULT_ADDR	0x01000000ULL	/* 16 MiB */
#define TU102_MMU_BASE			0x02000000ULL	/* 32 MiB */
#define TU102_MMU_INST_ADDR		(TU102_MMU_BASE + 0x0000ULL)
#define TU102_MMU_PD3_ADDR		(TU102_MMU_BASE + 0x1000ULL)
#define TU102_MMU_PD2_ADDR		(TU102_MMU_BASE + 0x2000ULL)
#define TU102_MMU_PD1_ADDR		(TU102_MMU_BASE + 0x3000ULL)
#define TU102_MMU_PD0_ADDR		(TU102_MMU_BASE + 0x4000ULL)
#define TU102_BAR1_DEFAULT_VRAM		0x10000000ULL	/* 256 MiB */

/* Step 4: Channel VRAM structures (single 64 KiB window at 33 MiB) */
#define TU102_CH_BASE			0x02100000ULL	/* 33 MiB */
#define TU102_CH_INST_ADDR		(TU102_CH_BASE + 0x0000ULL)
#define TU102_CH_PD3_ADDR		(TU102_CH_BASE + 0x1000ULL)
#define TU102_CH_PD2_ADDR		(TU102_CH_BASE + 0x2000ULL)
#define TU102_CH_PD1_ADDR		(TU102_CH_BASE + 0x3000ULL)
#define TU102_CH_PD0_ADDR		(TU102_CH_BASE + 0x4000ULL)
#define TU102_CH_PT0_ADDR		(TU102_CH_BASE + 0x5000ULL)
#define TU102_CH_PT1_ADDR		(TU102_CH_BASE + 0x6000ULL)
#define TU102_CH_PT2_ADDR		(TU102_CH_BASE + 0x7000ULL)
#define TU102_CH_USERD_ADDR		(TU102_CH_BASE + 0x8000ULL)
#define TU102_CH_RUNL_ADDR		(TU102_CH_BASE + 0x9000ULL)
#define TU102_GR_BASE			0x02200000ULL
#define TU102_GR_USERD_ADDR		(TU102_GR_BASE + 0x8000ULL)
#define TU102_CH_PD0_POOL_BASE		0x02400000ULL	/* 64 x 4 KiB = 256 KiB (32 GiB) */
#define TU102_GR_PD0_POOL_BASE		0x02500000ULL	/* 64 x 4 KiB = 256 KiB (32 GiB) */
#define TU102_MMU_MAX_PD0		64U		/* 64 * 512 MiB = 32 GiB */

#define TU102_CE_CTRL_SIZE		SZ_64K
#define TU102_CE_CHID			0U
#define TU102_CE_GPFIFO_ENTRIES		512U
#define TU102_CE_PB_OFFSET		0x1000U
#define TU102_CE_PB_DWORDS		((56U * 1024U) / 4U)
#define TU102_CE_SEM_OFFSET		0xf000U

#define TU102_CE_DATA_CHUNKS		16U
#define TU102_CE_CHUNK_SIZE		SZ_256K
#define TU102_CE_DATA_SIZE		(TU102_CE_DATA_CHUNKS * TU102_CE_CHUNK_SIZE)
#define TU102_CE_DATA_VA		0x00200000ULL
#define TU102_CE_VRAM_VA		0x10000000ULL
#define TU102_CE_CTX_VRAM_ADDR		(TU102_CE_VRAM_VA + 0x0f000000ULL)
#define TU102_CE_CLASS			0x0000c5b5U	/* TURING_DMA_COPY_A */

#define TU102_GR_SLM_VA			0x20000000ULL	/* 256 MiB Shader Local Memory */
#define TU102_GR_SLM_SIZE		(256ULL * SZ_1M)
#define TU102_VRAM_TOP_GUARD		SZ_256M
#define TU102_VRAM_MAIN_BASE		(TU102_GR_SLM_VA + TU102_GR_SLM_SIZE)
#define TU102_VRAM_ARENA_BASE		TU102_CE_VRAM_VA
#define TU102_VRAM_ARENA_SIZE		(224ULL * SZ_1M)

struct tu102_vram_block {
	struct list_head list;
	u64 base;
	u64 size;
	bool in_use;
	struct file *owner;
};

#define TU102_QMD_RING_CHUNKS		16U
#define TU102_QMD_RING_CHUNK_SIZE	SZ_256K

struct tu102_dev {
	struct pci_dev *pdev;
	void __iomem *bar0;
	void __iomem *bar1;
	resource_size_t bar0_phys;
	resource_size_t bar0_size;
	resource_size_t bar1_phys;
	resource_size_t bar1_size;
	u64 vram_size;
	u64 bar1_vram_base;
	u32 saved_bar0_window;
	u32 saved_bar1_block;
	u32 saved_pmc_enable;
	bool bar1_bound;
	bool ce_found;
	bool ce_ready;
	bool gr_found;
	bool gr_bound;
	bool compute_ready;
	bool ce_on_gr_chan;
	u32 ce_runlist;
	u32 ce_reset_id;
	u32 ce_pri_base;
	u32 gr_runlist;
	u32 gr_reset_id;
	u32 ce_fence;
	u32 ce_gp_put;
	u32 ce_pb_dword;
	u32 gr_fence;
	u32 gr_synced_fence;
	bool gr_pending;
	u32 gr_gp_put;
	u32 gr_pb_dword;
	u32 gr_doorbell_token;
	void *ce_ctrl_cpu;
	dma_addr_t ce_ctrl_dma;
	void *gr_ctrl_cpu;
	dma_addr_t gr_ctrl_dma;
	void *ce_data_cpu[TU102_CE_DATA_CHUNKS];
	dma_addr_t ce_data_dma[TU102_CE_DATA_CHUNKS];
	void *qmd_ring_cpu[TU102_QMD_RING_CHUNKS];
	dma_addr_t qmd_ring_dma[TU102_QMD_RING_CHUNKS];
	bool qmd_ring_ready;
	u64 *gr_qva_scratch;
	struct list_head vram_blocks;
	u64 vram_arena_base;
	u64 vram_arena_size;
	int irq;
	bool msi_enabled;
	atomic_t irq_count;
	u64 last_irq_ptimer_ns;
	u32 last_pmc_status;
	u32 last_ptimer_status;
	struct completion timer_irq_done;
	struct mutex pramin_lock;
	struct mutex irq_test_lock;
	struct mutex bar1_lock;
	struct mutex ce_lock;
	struct mutex gr_lock;
	struct mutex vram_lock;
	struct tu102_acr_state acr;
	struct tu102_gsp_state gsp;
	struct miscdevice miscdev;
	struct dentry *dbg_dir;
};

static u64 tu102_read_ptimer(struct tu102_dev *dev)
{
	u32 hi1, lo, hi2;
	int i;

	for (i = 0; i < 8; i++) {
		hi1 = ioread32(dev->bar0 + NV_PTIMER_TIME_1);
		lo = ioread32(dev->bar0 + NV_PTIMER_TIME_0);
		hi2 = ioread32(dev->bar0 + NV_PTIMER_TIME_1);
		if (hi1 == hi2)
			break;
	}

	return ((u64)hi2 << 32) | lo;
}

static u64 tu102_read_vram_size(struct tu102_dev *dev)
{
	u32 lmr = ioread32(dev->bar0 + NV_PFB_PRI_MMU_LOCAL_MEM_RANGE);
	u32 lmag = (lmr & 0x000003f0U) >> 4;
	u32 lsca = lmr & 0x0000000fU;
	u64 size;

	if (!lmag || lsca > 20)
		return 0;

	size = (u64)lmag << (lsca + 20);
	if (lmr & BIT(30))
		size = div_u64(size * 15ULL, 16);

	return size;
}

static s32 tu102_read_temp_mc(struct tu102_dev *dev, u32 *raw_out, bool *valid_out)
{
	u32 raw = ioread32(dev->bar0 + NV_THERM_I2CS_SENSOR_00);
	bool valid = !!(raw & BIT(29));

	if (raw_out)
		*raw_out = raw;
	if (valid_out)
		*valid_out = valid;

	if (!valid)
		return -1;

	return (s32)(((u64)(raw & 0x0001fff8U) * 1000ULL) >> 8);
}

static void tu102_fill_info(struct tu102_dev *dev, struct tu102_info *info)
{
	u32 temp_raw = 0;
	bool temp_valid = false;
	u16 lnksta = 0;

	BUILD_BUG_ON(sizeof(struct tu102_info) != 144);
	BUILD_BUG_ON(offsetof(struct tu102_info, bar1_phys) != 88);

	memset(info, 0, sizeof(*info));

	info->boot0 = ioread32(dev->bar0 + NV_PMC_BOOT_0);
	info->boot42 = ioread32(dev->bar0 + NV_PMC_BOOT_42);
	info->pci_nv0 = ioread32(dev->bar0 + NV_PBUS_PCI_NV_0);
	info->pmc_enable = ioread32(dev->bar0 + NV_PMC_ENABLE);

	info->bar0_phys = (u64)dev->bar0_phys;
	info->bar0_size = (u64)dev->bar0_size;
	info->vram_size = dev->vram_size;
	info->ptimer_ns = tu102_read_ptimer(dev);

	info->temp_mc = tu102_read_temp_mc(dev, &temp_raw, &temp_valid);
	info->temp_valid = temp_valid ? 1 : 0;
	info->temp_raw = temp_raw;

	if (pcie_capability_read_word(dev->pdev, PCI_EXP_LNKSTA, &lnksta) == 0) {
		info->pcie_gen = lnksta & PCI_EXP_LNKSTA_CLS;
		info->pcie_width = (lnksta & PCI_EXP_LNKSTA_NLW) >>
				   PCI_EXP_LNKSTA_NLW_SHIFT;
	}

	info->irq_num = dev->irq > 0 ? (u32)dev->irq : 0;
	info->irq_count = (u32)atomic_read(&dev->irq_count);
	info->msi_enabled = dev->msi_enabled ? 1 : 0;

	info->bar1_phys = (u64)dev->bar1_phys;
	info->bar1_size = (u64)dev->bar1_size;
	info->bar1_vram_base = dev->bar1_vram_base;
	info->bar1_bound = dev->bar1_bound ? 1 : 0;

	info->ce_ready = dev->ce_ready ? 1 : 0;
	info->ce_runlist = dev->ce_runlist;
	info->ce_reset_id = dev->ce_reset_id;
	info->ce_pri_base = dev->ce_pri_base;
	info->ce_fence = dev->ce_fence;
}

static void tu102_pramin_set_window(struct tu102_dev *dev, u64 vram_base)
{
	iowrite32((u32)(vram_base >> 16), dev->bar0 + NV_PBUS_BAR0_WINDOW);
	(void)ioread32(dev->bar0 + NV_PBUS_BAR0_WINDOW);
}

static void tu102_pramin_restore_window(struct tu102_dev *dev, u32 orig_win)
{
	iowrite32(orig_win, dev->bar0 + NV_PBUS_BAR0_WINDOW);
	(void)ioread32(dev->bar0 + NV_PBUS_BAR0_WINDOW);
}

/* Caller must hold dev->pramin_lock and have BAR0 window set to addr & ~0xffff */
static void tu102_pramin_write32_win(struct tu102_dev *dev, u64 vram_addr, u32 val)
{
	u32 off = (u32)(vram_addr & 0xffffULL);

	iowrite32(val, dev->bar0 + NV_PRAMIN_BASE + off);
}

/* Caller must hold dev->pramin_lock and have BAR0 window set to addr & ~0xffff */
static void tu102_pramin_write64_win(struct tu102_dev *dev, u64 vram_addr, u64 val)
{
	tu102_pramin_write32_win(dev, vram_addr, (u32)(val & 0xffffffffULL));
	tu102_pramin_write32_win(dev, vram_addr + 4, (u32)(val >> 32));
}

/* Caller must hold dev->pramin_lock and have BAR0 window set to addr & ~0xffff */
static void tu102_pramin_zero_4k_win(struct tu102_dev *dev, u64 vram_4k_addr)
{
	u32 base_off = (u32)(vram_4k_addr & 0xffffULL);
	u32 i;

	for (i = 0; i < SZ_4K; i += 4)
		iowrite32(0, dev->bar0 + NV_PRAMIN_BASE + base_off + i);
}

static int tu102_pramin_rw_u32(struct tu102_dev *dev, u64 vram_addr,
			       u32 *val, bool is_write)
{
	u32 orig_win;
	u64 base = vram_addr & ~0xffffULL;
	u32 off = (u32)(vram_addr & 0xffffULL);

	if ((vram_addr & 3ULL) || !dev->vram_size ||
	    vram_addr > dev->vram_size - 4)
		return -EINVAL;

	mutex_lock(&dev->pramin_lock);
	orig_win = ioread32(dev->bar0 + NV_PBUS_BAR0_WINDOW);
	tu102_pramin_set_window(dev, base);

	if (is_write) {
		iowrite32(*val, dev->bar0 + NV_PRAMIN_BASE + off);
		(void)ioread32(dev->bar0 + NV_PBUS_BAR0_WINDOW);
	} else {
		*val = ioread32(dev->bar0 + NV_PRAMIN_BASE + off);
	}

	tu102_pramin_restore_window(dev, orig_win);
	mutex_unlock(&dev->pramin_lock);

	return 0;
}

static int tu102_run_pramin_test(struct tu102_dev *dev,
				 struct tu102_pramin_test *t)
{
	static const u32 patterns[4] = {
		0x55aa1234U, 0xdeadbeefU, 0xcafebabeU, 0x20807102U
	};
	u64 addr = t->vram_addr ? t->vram_addr : TU102_PRAMIN_DEFAULT_ADDR;
	u64 base = addr & ~0xffffULL;
	u32 off = (u32)(addr & 0xffffULL);
	u32 orig_win;
	int i;

	if ((addr & 3ULL) || !dev->vram_size ||
	    addr > dev->vram_size - 16 || off > (0x10000U - 16U))
		return -EINVAL;

	t->vram_addr = addr;
	t->passed = 1;

	mutex_lock(&dev->pramin_lock);
	orig_win = ioread32(dev->bar0 + NV_PBUS_BAR0_WINDOW);
	tu102_pramin_set_window(dev, base);

	for (i = 0; i < 4; i++)
		t->orig[i] = ioread32(dev->bar0 + NV_PRAMIN_BASE + off + i * 4);

	for (i = 0; i < 4; i++) {
		t->written[i] = patterns[i];
		iowrite32(patterns[i], dev->bar0 + NV_PRAMIN_BASE + off + i * 4);
	}
	(void)ioread32(dev->bar0 + NV_PBUS_BAR0_WINDOW);

	for (i = 0; i < 4; i++) {
		t->readback[i] = ioread32(dev->bar0 + NV_PRAMIN_BASE + off + i * 4);
		if (t->readback[i] != t->written[i])
			t->passed = 0;
	}

	for (i = 0; i < 4; i++)
		iowrite32(t->orig[i], dev->bar0 + NV_PRAMIN_BASE + off + i * 4);
	(void)ioread32(dev->bar0 + NV_PBUS_BAR0_WINDOW);

	tu102_pramin_restore_window(dev, orig_win);
	mutex_unlock(&dev->pramin_lock);

	return 0;
}

static int tu102_bar1_fb_flush(struct tu102_dev *dev)
{
	unsigned long deadline = jiffies + msecs_to_jiffies(100);

	iowrite32(0x1U, dev->bar0 + NV_PBUS_FB_FLUSH);
	while (ioread32(dev->bar0 + NV_PBUS_FB_FLUSH) & 0x2U) {
		if (time_after(jiffies, deadline)) {
			dev_warn(&dev->pdev->dev,
				 "NV_PBUS_FB_FLUSH timeout (0x%08x)\n",
				 ioread32(dev->bar0 + NV_PBUS_FB_FLUSH));
			return -ETIMEDOUT;
		}
		cpu_relax();
	}
	return 0;
}

static int tu102_bar1_bind_wait(struct tu102_dev *dev)
{
	unsigned long deadline = jiffies + msecs_to_jiffies(100);

	while (ioread32(dev->bar0 + NV_PBUS_BIND_STATUS) & 0x3U) {
		if (time_after(jiffies, deadline)) {
			dev_warn(&dev->pdev->dev,
				 "NV_PBUS_BIND_STATUS timeout (0x%08x)\n",
				 ioread32(dev->bar0 + NV_PBUS_BIND_STATUS));
			return -ETIMEDOUT;
		}
		cpu_relax();
	}
	return 0;
}

static int tu102_vmm_flush_pdb(struct tu102_dev *dev, u64 pd3_addr,
			       bool hub_only)
{
	unsigned long deadline = jiffies + msecs_to_jiffies(200);
	u32 trigger = hub_only ? 0x80000007U : 0x80000003U;

	iowrite32((u32)(pd3_addr >> 8), dev->bar0 + NV_MMU_INVALIDATE_PDB_LO);
	iowrite32((u32)(pd3_addr >> 40), dev->bar0 + NV_MMU_INVALIDATE_PDB_HI);
	iowrite32(trigger, dev->bar0 + NV_MMU_INVALIDATE_TRIGGER);

	while (ioread32(dev->bar0 + NV_MMU_INVALIDATE_TRIGGER) & 0x80000000U) {
		if (time_after(jiffies, deadline)) {
			dev_warn(&dev->pdev->dev,
				 "NV_MMU_INVALIDATE timeout (0x%08x)\n",
				 ioread32(dev->bar0 + NV_MMU_INVALIDATE_TRIGGER));
			return -ETIMEDOUT;
		}
		cpu_relax();
	}
	return 0;
}

static u64 tu102_ver2_pde(u64 next_table_vram_addr)
{
	return ((next_table_vram_addr >> 4) & 0x0fffffffffffff00ULL) | 0x2ULL;
}

static u64 tu102_ver2_huge_pte_flags(u64 phys_vram_addr, bool priv, bool ro)
{
	u64 entry = ((phys_vram_addr >> 4) & 0x0fffffffffffff00ULL) | 0x1ULL;

	if (priv)
		entry |= BIT_ULL(5);
	if (ro)
		entry |= BIT_ULL(6);
	return entry;
}

static u64 tu102_ver2_huge_pte(u64 phys_vram_addr)
{
	return tu102_ver2_huge_pte_flags(phys_vram_addr, false, false);
}

static u64 tu102_ver2_sys_pte(dma_addr_t phys_sys_addr)
{
	return (((u64)phys_sys_addr >> 4) & 0x0fffffffffffff00ULL) | 0x0dULL;
}

/* Caller holds dev->pramin_lock and has BAR0 window covering inst_addr */
static void tu102_write_inst_pdb_win(struct tu102_dev *dev, u64 inst_addr,
				     u64 pd3_addr)
{
	u64 pdb = pd3_addr | 0x00000c00ULL;
	u32 pdb_lo = lower_32_bits(pdb);
	u32 pdb_hi = upper_32_bits(pdb);
	u32 s;

	tu102_pramin_write32_win(dev, inst_addr + 0x200, pdb_lo);
	tu102_pramin_write32_win(dev, inst_addr + 0x204, pdb_hi);
	tu102_pramin_write32_win(dev, inst_addr + 0x21c, 0);
	tu102_pramin_write32_win(dev, inst_addr + 0x298, 1);
	tu102_pramin_write32_win(dev, inst_addr + 0x29c, 0);
	tu102_pramin_write32_win(dev, inst_addr + 0x2a0, pdb_lo);
	tu102_pramin_write32_win(dev, inst_addr + 0x2a4, pdb_hi);
	tu102_pramin_write32_win(dev, inst_addr + 0x2a8, 0);

	for (s = 1; s < 64; s++) {
		u64 base = inst_addr + 0x2a0ULL + (u64)s * 0x10ULL;

		tu102_pramin_write32_win(dev, base + 0x0, 1);
		tu102_pramin_write32_win(dev, base + 0x4, 1);
		tu102_pramin_write32_win(dev, base + 0x8, 0);
	}
}

/* Caller holds dev->bar1_lock */
static void tu102_bar1_write_pd0(struct tu102_dev *dev, u64 vram_base)
{
	u32 n_pages = (u32)min_t(u64, dev->bar1_size / SZ_2M, 256ULL);
	u32 orig_win;
	u32 i;

	mutex_lock(&dev->pramin_lock);
	orig_win = ioread32(dev->bar0 + NV_PBUS_BAR0_WINDOW);
	tu102_pramin_set_window(dev, TU102_MMU_BASE);

	for (i = 0; i < n_pages; i++) {
		u64 entry_addr = TU102_MMU_PD0_ADDR + (u64)i * 16ULL;
		u64 phys = vram_base + (u64)i * SZ_2M;

		tu102_pramin_write64_win(dev, entry_addr,
					 tu102_ver2_huge_pte(phys));
		tu102_pramin_write64_win(dev, entry_addr + 8ULL, 0ULL);
	}
	(void)ioread32(dev->bar0 + NV_PBUS_BAR0_WINDOW);

	tu102_pramin_restore_window(dev, orig_win);
	mutex_unlock(&dev->pramin_lock);
}

static int tu102_bar1_setup(struct tu102_dev *dev, u64 vram_base)
{
	u32 orig_win;
	int ret;

	if (!IS_ALIGNED(vram_base, SZ_2M) || !dev->vram_size ||
	    !dev->bar1_size || vram_base > dev->vram_size - dev->bar1_size)
		return -EINVAL;

	mutex_lock(&dev->bar1_lock);

	/*
	 * All 5 MMU pages (inst, PD3, PD2, PD1, PD0) reside in [0x02000000,
	 * 0x02005000), which fits in a single 64 KiB PRAMIN window at
	 * TU102_MMU_BASE.
	 */
	mutex_lock(&dev->pramin_lock);
	orig_win = ioread32(dev->bar0 + NV_PBUS_BAR0_WINDOW);
	tu102_pramin_set_window(dev, TU102_MMU_BASE);

	tu102_pramin_zero_4k_win(dev, TU102_MMU_INST_ADDR);
	tu102_pramin_zero_4k_win(dev, TU102_MMU_PD3_ADDR);
	tu102_pramin_zero_4k_win(dev, TU102_MMU_PD2_ADDR);
	tu102_pramin_zero_4k_win(dev, TU102_MMU_PD1_ADDR);
	tu102_pramin_zero_4k_win(dev, TU102_MMU_PD0_ADDR);

	/* Upper PDE chain: PD3[0] -> PD2 -> PD1 -> PD0 */
	tu102_pramin_write64_win(dev, TU102_MMU_PD3_ADDR,
				 tu102_ver2_pde(TU102_MMU_PD2_ADDR));
	tu102_pramin_write64_win(dev, TU102_MMU_PD2_ADDR,
				 tu102_ver2_pde(TU102_MMU_PD1_ADDR));
	tu102_pramin_write64_win(dev, TU102_MMU_PD1_ADDR,
				 tu102_ver2_pde(TU102_MMU_PD0_ADDR));

	/* Instance Block: main PDB + 64 subcontexts (gp100 + gv100 layout) */
	tu102_write_inst_pdb_win(dev, TU102_MMU_INST_ADDR, TU102_MMU_PD3_ADDR);
	(void)ioread32(dev->bar0 + NV_PBUS_BAR0_WINDOW);

	tu102_pramin_restore_window(dev, orig_win);
	mutex_unlock(&dev->pramin_lock);

	/* Populate PD0 2 MiB leaf entries */
	tu102_bar1_write_pd0(dev, vram_base);

	ret = tu102_bar1_fb_flush(dev);
	if (ret)
		goto out;

	iowrite32(0x80000000U | (u32)(TU102_MMU_INST_ADDR >> 12),
		  dev->bar0 + NV_PBUS_BAR1_BLOCK);
	ret = tu102_bar1_bind_wait(dev);
	if (ret)
		goto out;

	ret = tu102_vmm_flush_pdb(dev, TU102_MMU_PD3_ADDR, true);
	if (ret)
		goto out;

	dev->bar1_vram_base = vram_base;
	dev->bar1_bound = true;

out:
	mutex_unlock(&dev->bar1_lock);
	return ret;
}

static int tu102_bar1_remap(struct tu102_dev *dev, u64 vram_base)
{
	int ret;

	if (!dev->bar1_bound)
		return tu102_bar1_setup(dev, vram_base);

	if (!IS_ALIGNED(vram_base, SZ_2M) || !dev->vram_size ||
	    !dev->bar1_size || vram_base > dev->vram_size - dev->bar1_size)
		return -EINVAL;

	mutex_lock(&dev->bar1_lock);

	tu102_bar1_write_pd0(dev, vram_base);
	ret = tu102_bar1_fb_flush(dev);
	if (ret)
		goto out;

	ret = tu102_vmm_flush_pdb(dev, TU102_MMU_PD3_ADDR, true);
	if (ret)
		goto out;

	dev->bar1_vram_base = vram_base;

out:
	mutex_unlock(&dev->bar1_lock);
	return ret;
}

static int tu102_run_bar1_test(struct tu102_dev *dev,
			       struct tu102_bar1_test *t)
{
	u32 orig0 = 0, orig1 = 0;
	u64 addr0, addr1;
	int ret;

	memset(t, 0, sizeof(*t));
	if (!dev->bar1_bound || !dev->bar1 || dev->bar1_size < SZ_2M + 4)
		return -ENODEV;

	mutex_lock(&dev->bar1_lock);

	addr0 = dev->bar1_vram_base;
	addr1 = dev->bar1_vram_base + SZ_2M;
	t->vram_base = addr0;

	ret = tu102_pramin_rw_u32(dev, addr0, &orig0, false);
	if (ret)
		goto out;
	ret = tu102_pramin_rw_u32(dev, addr1, &orig1, false);
	if (ret)
		goto out;

	/* 1. Write via BAR1 WC, flush FB, read back via PRAMIN */
	t->bar1_wrote = 0xba512080U;
	iowrite32(t->bar1_wrote, dev->bar1 + 0);
	tu102_bar1_fb_flush(dev);
	ret = tu102_pramin_rw_u32(dev, addr0, &t->pramin_read, false);
	if (ret)
		goto restore;

	/* 2. Write via PRAMIN, read back via BAR1 (different 2 MiB PDE0 slot) */
	t->pramin_wrote = 0x102f00d5U;
	ret = tu102_pramin_rw_u32(dev, addr1, &t->pramin_wrote, true);
	if (ret)
		goto restore;
	t->bar1_read = ioread32(dev->bar1 + SZ_2M);

	t->passed = (t->pramin_read == t->bar1_wrote) &&
		    (t->bar1_read == t->pramin_wrote);

restore:
	(void)tu102_pramin_rw_u32(dev, addr0, &orig0, true);
	(void)tu102_pramin_rw_u32(dev, addr1, &orig1, true);
	tu102_bar1_fb_flush(dev);

out:
	mutex_unlock(&dev->bar1_lock);
	return ret;
}

static int tu102_runlist_wait(struct tu102_dev *dev, u32 runlist_id)
{
	unsigned long deadline = jiffies + msecs_to_jiffies(200);

	while (ioread32(dev->bar0 + NV_PFIFO_RUNLIST_INFO(runlist_id)) & BIT(15)) {
		if (time_after(jiffies, deadline)) {
			dev_warn(&dev->pdev->dev,
				 "RUNLIST(%u) wait timeout (0x%08x)\n",
				 runlist_id,
				 ioread32(dev->bar0 + NV_PFIFO_RUNLIST_INFO(runlist_id)));
			return -ETIMEDOUT;
		}
		cpu_relax();
	}
	return 0;
}

static int tu102_discover_ce(struct tu102_dev *dev)
{
	struct ptop_lce_info {
		u32 runlist;
		u32 reset_id;
		u32 pri_base;
		bool has_runlist;
		bool has_reset;
	} lces[16];
	int n_lce = 0;
	u32 gr_runlist = 0;
	bool in_dev = false;
	bool has_runlist = false, has_reset = false, has_type = false;
	u32 cur_rl = 0, cur_rst = 0, cur_pri = 0, cur_type = 0;
	int i;

	for (i = 0; i < 64; i++) {
		u32 w = ioread32(dev->bar0 + NV_PTOP_DEVICE_INFO(i));
		u32 etype = w & 0x3U;

		if (w == 0)
			continue;

		if (!in_dev) {
			in_dev = true;
			has_runlist = false;
			has_reset = false;
			has_type = false;
			cur_rl = 0;
			cur_rst = 0;
			cur_pri = 0;
			cur_type = 0;
		}

		if (etype == 1U) {
			cur_pri = w & 0x00fff000U;
		} else if (etype == 2U) {
			if (w & BIT(4)) {
				cur_rl = (w >> 21) & 0xfU;
				has_runlist = true;
			}
			if (w & BIT(2)) {
				cur_rst = (w >> 9) & 0x1fU;
				has_reset = true;
			}
		} else if (etype == 3U) {
			cur_type = (w >> 2) & 0x1fffffffU;
			has_type = true;
		}

		if (!(w & BIT(31))) {
			if (has_type) {
				if (cur_type == 0U && has_runlist) {
					gr_runlist = cur_rl;
					dev->gr_found = true;
					dev->gr_runlist = cur_rl;
					if (has_reset)
						dev->gr_reset_id = cur_rst;
				}
				if (cur_type == 0x13U && n_lce < ARRAY_SIZE(lces)) {
					lces[n_lce].runlist = cur_rl;
					lces[n_lce].reset_id = cur_rst;
					lces[n_lce].pri_base = cur_pri;
					lces[n_lce].has_runlist = has_runlist;
					lces[n_lce].has_reset = has_reset;
					dev_info(&dev->pdev->dev,
						 "PTOP LCE[%d]: runlist=%u(valid=%d) reset_id=%u(valid=%d) pri=0x%06x\n",
						 n_lce, cur_rl, has_runlist,
						 cur_rst, has_reset, cur_pri);
					n_lce++;
				}
			}
			in_dev = false;
		}
	}

	for (i = 0; i < n_lce; i++) {
		if (lces[i].has_runlist && lces[i].has_reset &&
		    lces[i].runlist != gr_runlist) {
			dev->ce_found = true;
			dev->ce_runlist = lces[i].runlist;
			dev->ce_reset_id = lces[i].reset_id;
			dev->ce_pri_base = lces[i].pri_base;
			return 0;
		}
	}

	for (i = 0; i < n_lce; i++) {
		if (lces[i].has_runlist && lces[i].has_reset) {
			dev->ce_found = true;
			dev->ce_runlist = lces[i].runlist;
			dev->ce_reset_id = lces[i].reset_id;
			dev->ce_pri_base = lces[i].pri_base;
			return 0;
		}
	}

	return -ENODEV;
}

static void tu102_ce_free_buffers(struct tu102_dev *dev)
{
	u32 i;

	for (i = 0; i < TU102_CE_DATA_CHUNKS; i++) {
		if (dev->ce_data_cpu[i]) {
			dma_free_coherent(&dev->pdev->dev, TU102_CE_CHUNK_SIZE,
					  dev->ce_data_cpu[i],
					  dev->ce_data_dma[i]);
			dev->ce_data_cpu[i] = NULL;
		}
	}
	if (dev->ce_ctrl_cpu) {
		dma_free_coherent(&dev->pdev->dev, TU102_CE_CTRL_SIZE,
				  dev->ce_ctrl_cpu, dev->ce_ctrl_dma);
		dev->ce_ctrl_cpu = NULL;
	}
}

static int tu102_ce_alloc_data_buffers(struct tu102_dev *dev)
{
	u32 i;

	for (i = 0; i < TU102_CE_DATA_CHUNKS; i++) {
		if (dev->ce_data_cpu[i])
			continue;
		dev->ce_data_cpu[i] = dma_alloc_coherent(&dev->pdev->dev,
							 TU102_CE_CHUNK_SIZE,
							 &dev->ce_data_dma[i],
							 GFP_KERNEL);
		if (!dev->ce_data_cpu[i]) {
			tu102_ce_free_buffers(dev);
			return -ENOMEM;
		}
	}
	return 0;
}

/* Caller holds dev->pramin_lock and has PRAMIN window covering pt1/pt2 */
static void tu102_mmu_write_ce_pts_win(struct tu102_dev *dev, u64 pt1_addr,
				       u64 pt2_addr)
{
	u32 p;

	/* PT1 & PT2: 1024 x 4 KiB pages for 4 MiB data_buf @ VA 0x00200000 */
	for (p = 0; p < 512U; p++) {
		u32 chunk = p / 64U;
		u32 page_in_chunk = p % 64U;
		dma_addr_t pa1 = dev->ce_data_dma[chunk] + (u64)page_in_chunk * SZ_4K;
		dma_addr_t pa2 = dev->ce_data_dma[8U + chunk] + (u64)page_in_chunk * SZ_4K;

		tu102_pramin_write64_win(dev, pt1_addr + (u64)p * 8ULL,
					 tu102_ver2_sys_pte(pa1));
		tu102_pramin_write64_win(dev, pt2_addr + (u64)p * 8ULL,
					 tu102_ver2_sys_pte(pa2));
	}
}

static void tu102_qmd_ring_free(struct tu102_dev *dev)
{
	u32 i;

	dev->qmd_ring_ready = false;
	kfree(dev->gr_qva_scratch);
	dev->gr_qva_scratch = NULL;
	for (i = 0; i < TU102_QMD_RING_CHUNKS; i++) {
		if (dev->qmd_ring_cpu[i]) {
			dma_free_coherent(&dev->pdev->dev,
					  TU102_QMD_RING_CHUNK_SIZE,
					  dev->qmd_ring_cpu[i],
					  dev->qmd_ring_dma[i]);
			dev->qmd_ring_cpu[i] = NULL;
		}
	}
}

static int tu102_qmd_ring_alloc(struct tu102_dev *dev)
{
	u32 i;

	for (i = 0; i < TU102_QMD_RING_CHUNKS; i++) {
		if (dev->qmd_ring_cpu[i])
			continue;
		dev->qmd_ring_cpu[i] = dma_alloc_coherent(&dev->pdev->dev,
							  TU102_QMD_RING_CHUNK_SIZE,
							  &dev->qmd_ring_dma[i],
							  GFP_KERNEL);
		if (!dev->qmd_ring_cpu[i]) {
			tu102_qmd_ring_free(dev);
			return -ENOMEM;
		}
		memset(dev->qmd_ring_cpu[i], 0, TU102_QMD_RING_CHUNK_SIZE);
	}

	if (!dev->gr_qva_scratch) {
		dev->gr_qva_scratch = kmalloc_array(TU102_MAX_BATCH_QMDS,
						    sizeof(u64), GFP_KERNEL);
		if (!dev->gr_qva_scratch) {
			tu102_qmd_ring_free(dev);
			return -ENOMEM;
		}
	}

	dev->qmd_ring_ready = true;
	return 0;
}

/* Caller holds dev->pramin_lock and has PRAMIN window covering pt3/pt4 */
static void tu102_mmu_write_qmd_ring_pts_win(struct tu102_dev *dev, u64 pt3_addr,
					     u64 pt4_addr)
{
	u32 p;

	/* PT3 & PT4: 1024 x 4 KiB pages for 4 MiB coherent QMD ring @ VA 0x00600000 */
	for (p = 0; p < 512U; p++) {
		u32 chunk = p / 64U;
		u32 page_in_chunk = p % 64U;
		dma_addr_t pa3 = dev->qmd_ring_dma[chunk] +
				 (u64)page_in_chunk * SZ_4K;
		dma_addr_t pa4 = dev->qmd_ring_dma[8U + chunk] +
				 (u64)page_in_chunk * SZ_4K;

		tu102_pramin_write64_win(dev, pt3_addr + (u64)p * 8ULL,
					 tu102_ver2_sys_pte(pa3));
		tu102_pramin_write64_win(dev, pt4_addr + (u64)p * 8ULL,
					 tu102_ver2_sys_pte(pa4));
	}
}

static void tu102_ce_unbind_rl8(struct tu102_dev *dev)
{
	iowrite32(ioread32(dev->bar0 + NV_PCCSR_CHANNEL(TU102_CE_CHID)) | BIT(11),
		  dev->bar0 + NV_PCCSR_CHANNEL(TU102_CE_CHID));
	iowrite32(0, dev->bar0 + NV_PFIFO_RUNLIST_BASE_LO(dev->ce_runlist));
	iowrite32(0, dev->bar0 + NV_PFIFO_RUNLIST_BASE_HI(dev->ce_runlist));
	iowrite32(0, dev->bar0 + NV_PFIFO_RUNLIST_SUBMIT(dev->ce_runlist));
	(void)tu102_runlist_wait(dev, dev->ce_runlist);
	iowrite32(BIT(dev->ce_runlist),
		  dev->bar0 + NV_PFIFO_RUNLIST_PREEMPT);
	udelay(50);
	iowrite32(0, dev->bar0 + NV_PCCSR_CHANNEL_INST(TU102_CE_CHID));
}

static void tu102_ce_rebind_rl8(struct tu102_dev *dev)
{
	iowrite32(0x80000000U | (u32)(TU102_CH_INST_ADDR >> 12),
		  dev->bar0 + NV_PCCSR_CHANNEL_INST(TU102_CE_CHID));
	iowrite32(ioread32(dev->bar0 + NV_PCCSR_CHANNEL(TU102_CE_CHID)) | BIT(10),
		  dev->bar0 + NV_PCCSR_CHANNEL(TU102_CE_CHID));
	iowrite32(lower_32_bits(TU102_CH_RUNL_ADDR),
		  dev->bar0 + NV_PFIFO_RUNLIST_BASE_LO(dev->ce_runlist));
	iowrite32(upper_32_bits(TU102_CH_RUNL_ADDR),
		  dev->bar0 + NV_PFIFO_RUNLIST_BASE_HI(dev->ce_runlist));
	iowrite32(2U, dev->bar0 + NV_PFIFO_RUNLIST_SUBMIT(dev->ce_runlist));
	(void)tu102_runlist_wait(dev, dev->ce_runlist);
	iowrite32((dev->ce_runlist << 16) | TU102_CE_CHID,
		  dev->bar0 + NV_VFN_DOORBELL);
}

static void tu102_ce_teardown(struct tu102_dev *dev)
{
	if (dev->ce_ready) {
		if (!dev->ce_on_gr_chan)
			tu102_ce_unbind_rl8(dev);
		iowrite32(dev->saved_pmc_enable | BIT(8), dev->bar0 + NV_PMC_ENABLE);
		(void)ioread32(dev->bar0 + NV_PMC_ENABLE);
		dev->ce_ready = false;
		dev->ce_on_gr_chan = false;
	}
	tu102_ce_free_buffers(dev);
}

/* Caller holds dev->pramin_lock; updates BAR0 PRAMIN window */
static void tu102_mmu_map_vram_huge_win(struct tu102_dev *dev, u64 pd1_addr,
					u64 pd0_pool_base, u64 pt0_addr,
					u64 pt1_addr, u64 pt2_addr,
					u64 pt3_addr, u64 pt4_addr,
					bool map_gr_ctx_priv)
{
	u64 map_bytes = (dev->vram_size > TU102_VRAM_TOP_GUARD) ?
			(dev->vram_size - TU102_VRAM_TOP_GUARD) : dev->vram_size;
	u64 cur_win = ~0ULL;
	u32 n_pd0, d, p;

	n_pd0 = (u32)DIV_ROUND_UP_ULL(map_bytes, SZ_512M);
	if (n_pd0 > TU102_MMU_MAX_PD0)
		n_pd0 = TU102_MMU_MAX_PD0;
	if (!n_pd0)
		n_pd0 = 1U;

	for (d = 0; d < n_pd0; d++) {
		u64 pd0_addr = pd0_pool_base + (u64)d * SZ_4K;
		u64 win_base = pd0_addr & ~0xffffULL;

		if (win_base != cur_win) {
			tu102_pramin_set_window(dev, win_base);
			cur_win = win_base;
		}
		tu102_pramin_zero_4k_win(dev, pd0_addr);

		if (d == 0U) {
			tu102_pramin_write64_win(dev, pd0_addr + 0ULL * 16ULL + 8ULL,
						 tu102_ver2_pde(pt0_addr));
			tu102_pramin_write64_win(dev, pd0_addr + 1ULL * 16ULL + 8ULL,
						 tu102_ver2_pde(pt1_addr));
			tu102_pramin_write64_win(dev, pd0_addr + 2ULL * 16ULL + 8ULL,
						 tu102_ver2_pde(pt2_addr));
			if (pt3_addr)
				tu102_pramin_write64_win(dev, pd0_addr + 3ULL * 16ULL + 8ULL,
							 tu102_ver2_pde(pt3_addr));
			if (pt4_addr)
				tu102_pramin_write64_win(dev, pd0_addr + 4ULL * 16ULL + 8ULL,
							 tu102_ver2_pde(pt4_addr));
			if (map_gr_ctx_priv) {
				/* RW privileged GR context pool: [0x04000000, 0x0e000000) */
				for (p = 32U; p < 112U; p++) {
					u64 phys = (u64)p * SZ_2M;

					tu102_pramin_write64_win(dev,
								 pd0_addr + (u64)p * 16ULL,
								 tu102_ver2_huge_pte_flags(phys, true, false));
				}
				/* RO privileged GR context pool: [0x0e000000, 0x10000000) */
				for (p = 112U; p < 128U; p++) {
					u64 phys = (u64)p * SZ_2M;

					tu102_pramin_write64_win(dev,
								 pd0_addr + (u64)p * 16ULL,
								 tu102_ver2_huge_pte_flags(phys, true, true));
				}
			}
			for (p = 0; p < 128U; p++) {
				u64 phys = TU102_CE_VRAM_VA + (u64)p * SZ_2M;

				if (phys + SZ_2M > map_bytes)
					break;
				tu102_pramin_write64_win(dev,
							 pd0_addr + (u64)(128U + p) * 16ULL,
							 tu102_ver2_huge_pte(phys));
			}
		} else {
			if (map_gr_ctx_priv && d == 48U)
				continue;
			for (p = 0; p < 256U; p++) {
				u64 phys = (u64)d * SZ_512M + (u64)p * SZ_2M;

				if (phys + SZ_2M > map_bytes)
					break;
				tu102_pramin_write64_win(dev,
							 pd0_addr + (u64)p * 16ULL,
							 tu102_ver2_huge_pte(phys));
			}
		}
	}

	tu102_pramin_set_window(dev, pd1_addr & ~0xffffULL);
	for (d = 0; d < n_pd0; d++) {
		u64 pd0_addr = pd0_pool_base + (u64)d * SZ_4K;

		if (map_gr_ctx_priv && d == 48U)
			continue;
		tu102_pramin_write64_win(dev, pd1_addr + (u64)d * 8ULL,
					 tu102_ver2_pde(pd0_addr));
	}
}

static int tu102_ce_setup(struct tu102_dev *dev)
{
	u32 orig_win, i, p;
	int ret;

	if (!dev->ce_found || !dev->vram_size ||
	    dev->vram_size < TU102_CE_VRAM_VA + SZ_256M)
		return -ENODEV;

	ret = dma_set_mask_and_coherent(&dev->pdev->dev, DMA_BIT_MASK(47));
	if (ret)
		ret = dma_set_mask_and_coherent(&dev->pdev->dev, DMA_BIT_MASK(40));
	if (ret)
		ret = dma_set_mask_and_coherent(&dev->pdev->dev, DMA_BIT_MASK(32));
	if (ret)
		return ret;

	dev->ce_ctrl_cpu = dma_alloc_coherent(&dev->pdev->dev, TU102_CE_CTRL_SIZE,
					      &dev->ce_ctrl_dma, GFP_KERNEL);
	if (!dev->ce_ctrl_cpu)
		return -ENOMEM;

	ret = tu102_ce_alloc_data_buffers(dev);
	if (ret)
		return ret;

	dev->saved_pmc_enable = ioread32(dev->bar0 + NV_PMC_ENABLE);
	/*
	 * Never reset PFIFO (BIT(8)) on TU102: resetting PFIFO clears Turing's
	 * VFN/GFID doorbell CHID translation state, causing 0xbb0090 to route
	 * all non-zero CHIDs to CHID 0. Only reset the CE engine itself.
	 */
	iowrite32((dev->saved_pmc_enable | BIT(8)) & ~BIT(dev->ce_reset_id),
		  dev->bar0 + NV_PMC_ENABLE);
	(void)ioread32(dev->bar0 + NV_PMC_ENABLE);
	udelay(20);
	iowrite32(dev->saved_pmc_enable | BIT(8) | BIT(dev->ce_reset_id),
		  dev->bar0 + NV_PMC_ENABLE);
	(void)ioread32(dev->bar0 + NV_PMC_ENABLE);
	udelay(20);

	/*
	 * All 10 Channel VRAM pages reside in [0x02100000, 0x0210a000),
	 * fitting inside a single 64 KiB PRAMIN window at TU102_CH_BASE.
	 */
	mutex_lock(&dev->pramin_lock);
	orig_win = ioread32(dev->bar0 + NV_PBUS_BAR0_WINDOW);

	/* Zero 16 KiB CE engine context buffer at 0x1f000000 before switching to CH_BASE */
	tu102_pramin_set_window(dev, TU102_CE_CTX_VRAM_ADDR);
	for (i = 0; i < 4U; i++)
		tu102_pramin_zero_4k_win(dev, TU102_CE_CTX_VRAM_ADDR + (u64)i * SZ_4K);

	tu102_pramin_set_window(dev, TU102_CH_BASE);

	tu102_pramin_zero_4k_win(dev, TU102_CH_INST_ADDR);
	tu102_pramin_zero_4k_win(dev, TU102_CH_PD3_ADDR);
	tu102_pramin_zero_4k_win(dev, TU102_CH_PD2_ADDR);
	tu102_pramin_zero_4k_win(dev, TU102_CH_PD1_ADDR);
	tu102_pramin_zero_4k_win(dev, TU102_CH_PD0_ADDR);
	tu102_pramin_zero_4k_win(dev, TU102_CH_PT0_ADDR);
	tu102_pramin_zero_4k_win(dev, TU102_CH_PT1_ADDR);
	tu102_pramin_zero_4k_win(dev, TU102_CH_PT2_ADDR);
	tu102_pramin_zero_4k_win(dev, TU102_CH_USERD_ADDR);
	tu102_pramin_zero_4k_win(dev, TU102_CH_RUNL_ADDR);

	/* Upper PDEs: PD3[0] -> PD2 -> PD1 -> PD0[0..n_pd0-1] */
	tu102_pramin_write64_win(dev, TU102_CH_PD3_ADDR,
				 tu102_ver2_pde(TU102_CH_PD2_ADDR));
	tu102_pramin_write64_win(dev, TU102_CH_PD2_ADDR,
				 tu102_ver2_pde(TU102_CH_PD1_ADDR));

	/* PT0: 16 x 4 KiB pages for ctrl_buf @ VA 0x00000000 */
	for (p = 0; p < (TU102_CE_CTRL_SIZE / SZ_4K); p++) {
		tu102_pramin_write64_win(dev, TU102_CH_PT0_ADDR + (u64)p * 8ULL,
					 tu102_ver2_sys_pte(dev->ce_ctrl_dma +
							    (u64)p * SZ_4K));
	}

	tu102_mmu_write_ce_pts_win(dev, TU102_CH_PT1_ADDR, TU102_CH_PT2_ADDR);

	tu102_mmu_map_vram_huge_win(dev, TU102_CH_PD1_ADDR, TU102_CH_PD0_POOL_BASE,
				    TU102_CH_PT0_ADDR, TU102_CH_PT1_ADDR,
				    TU102_CH_PT2_ADDR, 0, 0, false);
	tu102_pramin_set_window(dev, TU102_CH_BASE);

	/* Channel Instance Block: RAMFC (gv100 layout) + Ver2 PDB */
	tu102_pramin_write32_win(dev, TU102_CH_INST_ADDR + 0x008,
				 lower_32_bits(TU102_CH_USERD_ADDR));
	tu102_pramin_write32_win(dev, TU102_CH_INST_ADDR + 0x00c,
				 upper_32_bits(TU102_CH_USERD_ADDR));
	tu102_pramin_write32_win(dev, TU102_CH_INST_ADDR + 0x010, 0x0000faceU);
	tu102_pramin_write32_win(dev, TU102_CH_INST_ADDR + 0x030, 0x7ffff902U);
	tu102_pramin_write32_win(dev, TU102_CH_INST_ADDR + 0x048, 0x00000000U);
	tu102_pramin_write32_win(dev, TU102_CH_INST_ADDR + 0x04c, 9U << 16);
	tu102_pramin_write32_win(dev, TU102_CH_INST_ADDR + 0x084, 0x20400000U);
	tu102_pramin_write32_win(dev, TU102_CH_INST_ADDR + 0x094, 0x30000000U);
	tu102_pramin_write32_win(dev, TU102_CH_INST_ADDR + 0x0e4, 0x00000020U);
	tu102_pramin_write32_win(dev, TU102_CH_INST_ADDR + 0x0e8, TU102_CE_CHID);
	tu102_pramin_write32_win(dev, TU102_CH_INST_ADDR + 0x0f4, 0x00001100U);
	tu102_pramin_write32_win(dev, TU102_CH_INST_ADDR + 0x0f8, 0x10003080U);
	tu102_write_inst_pdb_win(dev, TU102_CH_INST_ADDR, TU102_CH_PD3_ADDR);

	/* GV100/TU102 CE engine context (gv100_ectx_ce_bind): PA == VA == 0x1f000000 */
	tu102_pramin_write32_win(dev, TU102_CH_INST_ADDR + 0x220,
				 lower_32_bits(TU102_CE_CTX_VRAM_ADDR));
	tu102_pramin_write32_win(dev, TU102_CH_INST_ADDR + 0x224,
				 upper_32_bits(TU102_CE_CTX_VRAM_ADDR));
	tu102_pramin_write32_win(dev, TU102_CH_INST_ADDR + 0x0ac, BIT(17));

	/*
	 * Runlist entry 0 (16 bytes): GV100/TU102 TSG (cgrp) header.
	 * Every channel on Turing must sit inside a TSG entry (chan_nr = 1).
	 */
	tu102_pramin_write32_win(dev, TU102_CH_RUNL_ADDR + 0x0, 0x80030001U);
	tu102_pramin_write32_win(dev, TU102_CH_RUNL_ADDR + 0x4, 1U);
	tu102_pramin_write32_win(dev, TU102_CH_RUNL_ADDR + 0x8, TU102_CE_CHID);
	tu102_pramin_write32_win(dev, TU102_CH_RUNL_ADDR + 0xc, 0U);

	/* Runlist entry 1 (16 bytes): CE Channel */
	tu102_pramin_write32_win(dev, TU102_CH_RUNL_ADDR + 0x10,
				 lower_32_bits(TU102_CH_USERD_ADDR));
	tu102_pramin_write32_win(dev, TU102_CH_RUNL_ADDR + 0x14,
				 upper_32_bits(TU102_CH_USERD_ADDR));
	tu102_pramin_write32_win(dev, TU102_CH_RUNL_ADDR + 0x18,
				 lower_32_bits(TU102_CH_INST_ADDR) | TU102_CE_CHID);
	tu102_pramin_write32_win(dev, TU102_CH_RUNL_ADDR + 0x1c,
				 upper_32_bits(TU102_CH_INST_ADDR));

	(void)ioread32(dev->bar0 + NV_PBUS_BAR0_WINDOW);
	tu102_pramin_restore_window(dev, orig_win);
	mutex_unlock(&dev->pramin_lock);

	ret = tu102_bar1_fb_flush(dev);
	if (ret)
		goto err_restore;

	ret = tu102_vmm_flush_pdb(dev, TU102_CH_PD3_ADDR, false);
	if (ret)
		goto err_restore;

	iowrite32(0xffffffffU, dev->bar0 + NV_PFIFO_INTR_0);
	iowrite32(0, dev->bar0 + NV_PFIFO_INTR_EN_0);
	iowrite32(ioread32(dev->bar0 + NV_PFIFO_TU102_PBDMA_EN) | 0x80000000U,
		  dev->bar0 + NV_PFIFO_TU102_PBDMA_EN);

	/* Initialize all PBDMAs (gk208_runq_init / gk104_runq_init / gf100_runq_init) */
	{
		u32 n_pbdma = ioread32(dev->bar0 + NV_PFIFO_CFG0) & 0xffU;
		u32 q;

		if (n_pbdma > 16U)
			n_pbdma = 16U;
		for (q = 0; q < n_pbdma; q++) {
			u32 hce = ioread32(dev->bar0 + NV_PPBDMA_HCE_CTRL(q));

			iowrite32(hce & 0xeffffeffU, dev->bar0 + NV_PPBDMA_HCE_CTRL(q));
			iowrite32(0xffffffffU, dev->bar0 + NV_PPBDMA_INTR_0(q));
			iowrite32(0xfffffeffU, dev->bar0 + NV_PPBDMA_INTR_EN_0(q));
			iowrite32(0xffffffffU, dev->bar0 + NV_PPBDMA_INTR_1(q));
			iowrite32(0xffffffffU, dev->bar0 + NV_PPBDMA_INTR_EN_1(q));
			iowrite32(0x000f4240U, dev->bar0 + NV_PPBDMA_TIMEOUT(q));
		}
	}

	iowrite32(BIT(dev->ce_runlist), dev->bar0 + NV_PFIFO_RUNLIST_PREEMPT);
	udelay(50);
	iowrite32(ioread32(dev->bar0 + NV_PCCSR_CHANNEL(TU102_CE_CHID)) | BIT(11),
		  dev->bar0 + NV_PCCSR_CHANNEL(TU102_CE_CHID));
	iowrite32(0, dev->bar0 + NV_PCCSR_CHANNEL_INST(TU102_CE_CHID));

	iowrite32(0x80000000U | (u32)(TU102_CH_INST_ADDR >> 12),
		  dev->bar0 + NV_PCCSR_CHANNEL_INST(TU102_CE_CHID));

	/* Enable CE channel BEFORE submitting Runlist 8 so PFIFO schedules it */
	iowrite32(ioread32(dev->bar0 + NV_PCCSR_CHANNEL(TU102_CE_CHID)) | BIT(10),
		  dev->bar0 + NV_PCCSR_CHANNEL(TU102_CE_CHID));

	/* Ensure runlist scheduler is enabled before submitting */
	{
		u32 sched_dis = ioread32(dev->bar0 + NV_PFIFO_SCHED_DISABLE);

		if (sched_dis & BIT(dev->ce_runlist))
			iowrite32(sched_dis & ~BIT(dev->ce_runlist),
				  dev->bar0 + NV_PFIFO_SCHED_DISABLE);
	}

	iowrite32(lower_32_bits(TU102_CH_RUNL_ADDR),
		  dev->bar0 + NV_PFIFO_RUNLIST_BASE_LO(dev->ce_runlist));
	iowrite32(upper_32_bits(TU102_CH_RUNL_ADDR),
		  dev->bar0 + NV_PFIFO_RUNLIST_BASE_HI(dev->ce_runlist));
	iowrite32(2U, dev->bar0 + NV_PFIFO_RUNLIST_SUBMIT(dev->ce_runlist));
	ret = tu102_runlist_wait(dev, dev->ce_runlist);
	if (ret)
		goto err_unbind;

	iowrite32((dev->ce_runlist << 16) | TU102_CE_CHID,
		  dev->bar0 + NV_VFN_DOORBELL);

	dev->ce_fence = 0;
	dev->ce_gp_put = 0;
	dev->ce_pb_dword = 0;
	dev->ce_ready = true;
	return 0;

err_unbind:
	iowrite32(0, dev->bar0 + NV_PCCSR_CHANNEL_INST(TU102_CE_CHID));
err_restore:
	iowrite32(dev->saved_pmc_enable | BIT(8), dev->bar0 + NV_PMC_ENABLE);
	tu102_ce_free_buffers(dev);
	return ret;
}

static int tu102_gr_submit_ce_copy(struct tu102_dev *dev, u64 src_va,
				   u64 dst_va, u32 pitch, u32 lines);

/* Caller holds dev->ce_lock */
static int tu102_ce_submit_one_locked(struct tu102_dev *dev, u64 src_va,
				      u64 dst_va, u32 pitch, u32 lines)
{
	const u32 ndwords = 16U;
	u32 *gpfifo = (u32 *)dev->ce_ctrl_cpu;
	u32 *pb_base = (u32 *)((u8 *)dev->ce_ctrl_cpu + TU102_CE_PB_OFFSET);
	u32 *pb;
	volatile u32 *sem = (volatile u32 *)((u8 *)dev->ce_ctrl_cpu + TU102_CE_SEM_OFFSET);
	u32 pb_off, next_fence;
	u64 pb_va, sem_va;
	u32 gp_idx, gp_get = 0;
	unsigned long deadline;

	if (!dev->ce_ready || !pitch || !lines)
		return -EINVAL;

	if (dev->ce_on_gr_chan)
		return tu102_gr_submit_ce_copy(dev, src_va, dst_va, pitch, lines);

	if (dev->ce_pb_dword + ndwords > TU102_CE_PB_DWORDS)
		dev->ce_pb_dword = 0;

	pb_off = dev->ce_pb_dword;
	pb = pb_base + pb_off;
	pb_va = (u64)TU102_CE_PB_OFFSET + (u64)pb_off * 4ULL;
	sem_va = (u64)TU102_CE_SEM_OFFSET;
	next_fence = dev->ce_fence + 1U;

	/* subc 4 (0x8000): SET_OBJECT -> TURING_DMA_COPY_A (0xc5b5) */
	pb[0] = 0x20018000U;
	pb[1] = TU102_CE_CLASS;

	/* OFFSET_IN_UPPER..LINE_COUNT (0x0400..0x041c) */
	pb[2] = 0x20088100U;
	pb[3] = upper_32_bits(src_va);
	pb[4] = lower_32_bits(src_va);
	pb[5] = upper_32_bits(dst_va);
	pb[6] = lower_32_bits(dst_va);
	pb[7] = pitch;
	pb[8] = pitch;
	pb[9] = pitch;
	pb[10] = lines;

	/* SEMAPHORE_A..PAYLOAD (0x0240..0x0248) */
	pb[11] = 0x20038090U;
	pb[12] = upper_32_bits(sem_va);
	pb[13] = lower_32_bits(sem_va);
	pb[14] = next_fence;

	/* LAUNCH_DMA: NON_PIPELINED(2) | SRC_PITCH | DST_PITCH | MULTI_LINE | FLUSH | SEM_ONE_WORD */
	pb[15] = 0x838e80c0U;

	gp_idx = dev->ce_gp_put;
	gpfifo[gp_idx * 2U + 0U] = lower_32_bits(pb_va);
	gpfifo[gp_idx * 2U + 1U] = (upper_32_bits(pb_va) & 0xffU) | BIT(9) |
				   (ndwords << 10);

	wmb();

	dev->ce_pb_dword = pb_off + ndwords;
	dev->ce_gp_put = (gp_idx + 1U) % TU102_CE_GPFIFO_ENTRIES;

	(void)tu102_pramin_rw_u32(dev, TU102_CH_USERD_ADDR + 0x8c,
				  &dev->ce_gp_put, true);
	(void)tu102_bar1_fb_flush(dev);
	iowrite32((dev->ce_runlist << 16) | TU102_CE_CHID,
		  dev->bar0 + NV_VFN_DOORBELL);

	deadline = jiffies + msecs_to_jiffies(500);
	while (READ_ONCE(*sem) != next_fence) {
		if (time_after(jiffies, deadline)) {
			(void)tu102_pramin_rw_u32(dev, TU102_CH_USERD_ADDR + 0x88,
						  &gp_get, false);
			dev_err(&dev->pdev->dev,
				"CE DMA timeout (fence=%u sem=%u GP_GET=%u GP_PUT=%u INST=0x%08x CHAN=0x%08x PFIFO_INTR=0x%08x SCHED_ERR=0x%08x SCHED_DIS=0x%08x RL_INFO=0x%08x PBDMA9_ST=0x%08x PBDMA9_GPB=0x%08x PBDMA9_I0=0x%08x PBDMA9_I1=0x%08x)\n",
				next_fence, READ_ONCE(*sem), gp_get,
				dev->ce_gp_put,
				ioread32(dev->bar0 + NV_PCCSR_CHANNEL_INST(TU102_CE_CHID)),
				ioread32(dev->bar0 + NV_PCCSR_CHANNEL(TU102_CE_CHID)),
				ioread32(dev->bar0 + NV_PFIFO_INTR_0),
				ioread32(dev->bar0 + NV_PFIFO_INTR_SCHED_ERROR),
				ioread32(dev->bar0 + NV_PFIFO_SCHED_DISABLE),
				ioread32(dev->bar0 + NV_PFIFO_RUNLIST_INFO(dev->ce_runlist)),
				ioread32(dev->bar0 + NV_PFIFO_PBDMA_STATUS(9)),
				ioread32(dev->bar0 + NV_PPBDMA_GP_BASE(9)),
				ioread32(dev->bar0 + NV_PPBDMA_INTR_0(9)),
				ioread32(dev->bar0 + NV_PPBDMA_INTR_1(9)));
			return -ETIMEDOUT;
		}
		cpu_relax();
	}

	dev->ce_fence = next_fence;
	return 0;
}

/* Caller holds dev->ce_lock */
static int tu102_ce_copy_locked(struct tu102_dev *dev, u64 src_va, u64 dst_va,
				u32 bytes)
{
	u32 bulk, tail;
	int ret;

	if (!dev->ce_ready || !bytes || bytes > SZ_16M)
		return -EINVAL;

	if (bytes < SZ_4K)
		return tu102_ce_submit_one_locked(dev, src_va, dst_va,
						  bytes, 1U);

	bulk = bytes & ~((u32)SZ_4K - 1U);
	tail = bytes & ((u32)SZ_4K - 1U);

	ret = tu102_ce_submit_one_locked(dev, src_va, dst_va,
					 SZ_4K, bulk / SZ_4K);
	if (!ret && tail)
		ret = tu102_ce_submit_one_locked(dev, src_va + bulk,
						 dst_va + bulk, tail, 1U);

	return ret;
}

static int tu102_run_ce_selftest(struct tu102_dev *dev)
{
	u64 *src, *dst;
	u32 i, nwords = SZ_64K / sizeof(u64);
	int ret;

	if (!dev->ce_ready)
		return -ENODEV;

	mutex_lock(&dev->ce_lock);
	src = (u64 *)dev->ce_data_cpu[0];
	dst = (u64 *)((u8 *)dev->ce_data_cpu[0] + SZ_64K);

	for (i = 0; i < nwords; i++)
		src[i] = 0x2080c5b500000000ULL ^ (u64)i;
	memset(dst, 0, SZ_64K);

	ret = tu102_ce_copy_locked(dev, TU102_CE_DATA_VA, TU102_CE_VRAM_VA,
				   SZ_64K);
	if (ret)
		goto out;

	ret = tu102_ce_copy_locked(dev, TU102_CE_VRAM_VA,
				   TU102_CE_DATA_VA + SZ_64K, SZ_64K);
	if (ret)
		goto out;

	if (memcmp(src, dst, SZ_64K) != 0)
		ret = -EIO;

out:
	mutex_unlock(&dev->ce_lock);
	return ret;
}

static int tu102_run_dma_bench(struct tu102_dev *dev,
			       struct tu102_dma_bench *b)
{
	u32 size_mb = b->size_mb ? b->size_mb : 32U;
	u64 total_bytes, done, vram_off;
	u32 c, i;
	int ret = 0;

	if (!dev->ce_ready)
		return -ENODEV;

	if (size_mb < 1U)
		size_mb = 1U;
	if (size_mb > 256U)
		size_mb = 256U;

	total_bytes = (u64)size_mb * SZ_1M;
	memset(b, 0, sizeof(*b));
	b->size_mb = size_mb;
	b->bytes = total_bytes;

	mutex_lock(&dev->ce_lock);

	/* Fill 4 MiB host staging buffer with deterministic 64-bit pattern */
	for (c = 0; c < TU102_CE_DATA_CHUNKS; c++) {
		u64 *p = (u64 *)dev->ce_data_cpu[c];
		u32 words = TU102_CE_CHUNK_SIZE / sizeof(u64);

		for (i = 0; i < words; i++) {
			u64 idx = (u64)c * words + i;
			p[i] = 0x2080c5b500000000ULL ^ idx ^ (idx << 32);
		}
	}

	/* H2D: Host RAM (VA 0x00200000) -> VRAM (VA 0x10000000+) */
	for (done = 0, vram_off = 0; done < total_bytes; ) {
		u32 xfer = (u32)min_t(u64, total_bytes - done, TU102_CE_DATA_SIZE);
		u64 t0 = ktime_get_ns();

		ret = tu102_ce_copy_locked(dev, TU102_CE_DATA_VA,
					   TU102_CE_VRAM_VA + vram_off, xfer);
		b->h2d_ns += ktime_get_ns() - t0;
		if (ret)
			goto out;

		done += xfer;
		vram_off = (vram_off + xfer) % SZ_256M;
	}

	/* D2H: VRAM -> Host RAM + full per-chunk pattern verification */
	b->passed = 1;
	for (done = 0, vram_off = 0; done < total_bytes; ) {
		u32 xfer = (u32)min_t(u64, total_bytes - done, TU102_CE_DATA_SIZE);
		u64 t0;
		u32 rem = xfer;

		for (c = 0; c < TU102_CE_DATA_CHUNKS; c++)
			memset(dev->ce_data_cpu[c], 0, TU102_CE_CHUNK_SIZE);

		t0 = ktime_get_ns();
		ret = tu102_ce_copy_locked(dev, TU102_CE_VRAM_VA + vram_off,
					   TU102_CE_DATA_VA, xfer);
		b->d2h_ns += ktime_get_ns() - t0;
		if (ret) {
			b->passed = 0;
			goto out;
		}

		for (c = 0; c < TU102_CE_DATA_CHUNKS && rem > 0; c++) {
			u64 *p = (u64 *)dev->ce_data_cpu[c];
			u32 words = min_t(u32, rem, TU102_CE_CHUNK_SIZE) / sizeof(u64);

			for (i = 0; i < words; i++) {
				u64 idx = (u64)c * (TU102_CE_CHUNK_SIZE / sizeof(u64)) + i;
				u64 exp = 0x2080c5b500000000ULL ^ idx ^ (idx << 32);

				if (p[i] != exp) {
					b->passed = 0;
					break;
				}
			}
			rem -= words * sizeof(u64);
		}

		done += xfer;
		vram_off = (vram_off + xfer) % SZ_256M;
	}

	(void)tu102_pramin_rw_u32(dev,
				  (dev->ce_on_gr_chan ? TU102_GR_USERD_ADDR :
				   TU102_CH_USERD_ADDR) + 0x88,
				  &b->gp_get, false);
	b->gp_put = dev->ce_on_gr_chan ? dev->gr_gp_put : dev->ce_gp_put;
	b->ce_runlist = dev->ce_on_gr_chan ? 0U : dev->ce_runlist;
	b->ce_fence = dev->ce_fence;

out:
	mutex_unlock(&dev->ce_lock);
	return ret;
}

static irqreturn_t tu102_irq_handler(int irq, void *opaque)
{
	struct tu102_dev *dev = opaque;
	u32 pmc = ioread32(dev->bar0 + NV_PMC_INTR_0);
	u32 tintr = ioread32(dev->bar0 + NV_PTIMER_INTR_0);

	if ((pmc & NV_PMC_INTR_PTIMER) || (tintr & NV_PTIMER_INTR_ALARM)) {
		iowrite32(tintr ? tintr : NV_PTIMER_INTR_ALARM,
			  dev->bar0 + NV_PTIMER_INTR_0);
		iowrite32(0, dev->bar0 + NV_PTIMER_INTR_EN_0);
		iowrite32(NV_PMC_INTR_PTIMER,
			  dev->bar0 + NV_PMC_INTR_EN_CLEAR_0);

		if (dev->msi_enabled)
			iowrite8(0xff, dev->bar0 + NV_XVE_MSI_REARM);

		dev->last_irq_ptimer_ns = tu102_read_ptimer(dev);
		dev->last_pmc_status = pmc;
		dev->last_ptimer_status = tintr;
		atomic_inc(&dev->irq_count);
		complete(&dev->timer_irq_done);
		return IRQ_HANDLED;
	}

	return IRQ_NONE;
}

static void tu102_mask_clear_irqs(struct tu102_dev *dev)
{
	iowrite32(0, dev->bar0 + NV_PTIMER_INTR_EN_0);
	iowrite32(0xffffffffU, dev->bar0 + NV_PTIMER_INTR_0);
	iowrite32(0xffffffffU, dev->bar0 + NV_PMC_INTR_EN_CLEAR_0);
	iowrite32(0xffffffffU, dev->bar0 + NV_PMC_INTR_EN_CLEAR_1);
}

static int tu102_run_irq_test(struct tu102_dev *dev, struct tu102_irq_test *t)
{
	u32 delay_ms = t->delay_ms ? t->delay_ms : 20;
	u64 t_start;
	u32 alarm;
	long wait_ret;

	if (delay_ms < 1)
		delay_ms = 1;
	if (delay_ms > 1000)
		delay_ms = 1000;

	memset(t, 0, sizeof(*t));
	t->delay_ms = delay_ms;

	mutex_lock(&dev->irq_test_lock);

	reinit_completion(&dev->timer_irq_done);

	iowrite32(0, dev->bar0 + NV_PTIMER_INTR_EN_0);
	iowrite32(0xffffffffU, dev->bar0 + NV_PTIMER_INTR_0);
	iowrite32(NV_PMC_INTR_PTIMER, dev->bar0 + NV_PMC_INTR_EN_SET_0);
	if (dev->msi_enabled)
		iowrite8(0xff, dev->bar0 + NV_XVE_MSI_REARM);

	t_start = tu102_read_ptimer(dev);
	alarm = ((u32)(t_start & 0xffffffffULL) + delay_ms * 1000000U) & ~0x1fU;

	iowrite32(alarm, dev->bar0 + NV_PTIMER_ALARM_0);
	iowrite32(NV_PTIMER_INTR_ALARM, dev->bar0 + NV_PTIMER_INTR_EN_0);

	wait_ret = wait_for_completion_interruptible_timeout(
		&dev->timer_irq_done, msecs_to_jiffies(delay_ms + 500));

	if (wait_ret > 0) {
		t->fired = 1;
		t->t_start_ns = t_start;
		t->t_irq_ns = dev->last_irq_ptimer_ns;
		t->delta_ns = t->t_irq_ns >= t_start ? (t->t_irq_ns - t_start) : 0;
		t->pmc_status = dev->last_pmc_status;
		t->ptimer_status = dev->last_ptimer_status;
		t->pmc_en = ioread32(dev->bar0 + NV_PMC_INTR_EN_0);
	} else {
		t->fired = 0;
		t->t_start_ns = t_start;
		t->t_irq_ns = tu102_read_ptimer(dev);
		t->delta_ns = t->t_irq_ns >= t_start ? (t->t_irq_ns - t_start) : 0;
		t->pmc_status = ioread32(dev->bar0 + NV_PMC_INTR_0);
		t->ptimer_status = ioread32(dev->bar0 + NV_PTIMER_INTR_0);
		t->pmc_en = ioread32(dev->bar0 + NV_PMC_INTR_EN_0);
	}

	iowrite32(0, dev->bar0 + NV_PTIMER_INTR_EN_0);
	iowrite32(0xffffffffU, dev->bar0 + NV_PTIMER_INTR_0);
	iowrite32(NV_PMC_INTR_PTIMER, dev->bar0 + NV_PMC_INTR_EN_CLEAR_0);

	t->irq_count = (u32)atomic_read(&dev->irq_count);

	mutex_unlock(&dev->irq_test_lock);

	if (wait_ret == -ERESTARTSYS)
		return -ERESTARTSYS;

	return 0;
}

static void tu102_vram_arena_destroy(struct tu102_dev *dev)
{
	struct tu102_vram_block *b, *tmp;

	mutex_lock(&dev->vram_lock);
	list_for_each_entry_safe(b, tmp, &dev->vram_blocks, list) {
		list_del(&b->list);
		kfree(b);
	}
	dev->vram_arena_base = 0;
	dev->vram_arena_size = 0;
	mutex_unlock(&dev->vram_lock);
}

static void tu102_vram_arena_init(struct tu102_dev *dev)
{
	struct tu102_vram_block *blk;

	tu102_vram_arena_destroy(dev);

	mutex_lock(&dev->vram_lock);
	if (dev->vram_size >= TU102_VRAM_MAIN_BASE + TU102_VRAM_TOP_GUARD + SZ_256M) {
		dev->vram_arena_base = TU102_VRAM_MAIN_BASE;
		dev->vram_arena_size = (dev->vram_size - TU102_VRAM_TOP_GUARD) -
				       TU102_VRAM_MAIN_BASE;
	} else {
		dev->vram_arena_base = TU102_VRAM_ARENA_BASE;
		dev->vram_arena_size = TU102_VRAM_ARENA_SIZE;
	}

	blk = kzalloc(sizeof(*blk), GFP_KERNEL);
	if (blk) {
		blk->base = dev->vram_arena_base;
		blk->size = dev->vram_arena_size;
		blk->in_use = false;
		list_add(&blk->list, &dev->vram_blocks);
	}
	mutex_unlock(&dev->vram_lock);
}

static u64 tu102_vram_free_bytes(struct tu102_dev *dev)
{
	struct tu102_vram_block *b;
	u64 total = 0;

	mutex_lock(&dev->vram_lock);
	list_for_each_entry(b, &dev->vram_blocks, list) {
		if (!b->in_use)
			total += b->size;
	}
	mutex_unlock(&dev->vram_lock);
	return total;
}

static bool tu102_vram_range_valid(struct tu102_dev *dev, u64 va, u64 bytes,
				   struct file *owner)
{
	struct tu102_vram_block *b;
	bool is_admin = owner ? capable(CAP_SYS_ADMIN) : true;
	u64 end;
	bool ok = false;

	if (!bytes || check_add_overflow(va, bytes, &end))
		return false;

	mutex_lock(&dev->vram_lock);
	list_for_each_entry(b, &dev->vram_blocks, list) {
		if (b->in_use && (!owner || b->owner == owner || is_admin) &&
		    va >= b->base && end <= b->base + b->size) {
			ok = true;
			break;
		}
	}
	mutex_unlock(&dev->vram_lock);
	return ok;
}

static int tu102_vram_alloc(struct tu102_dev *dev, struct tu102_vram_alloc *req,
			    struct file *owner)
{
	struct tu102_vram_block *b;
	u64 align = req->align ? req->align : SZ_4K;
	u64 alloc_size;
	int ret = -ENOMEM;

	if (!dev->ce_ready || !dev->vram_size || !dev->vram_arena_size ||
	    dev->vram_size < dev->vram_arena_base + dev->vram_arena_size)
		return -ENODEV;

	if (!req->size)
		return -EINVAL;

	if (align < SZ_4K)
		align = SZ_4K;
	if (!is_power_of_2(align) || align > dev->vram_arena_size)
		return -EINVAL;

	alloc_size = ALIGN(req->size, SZ_4K);
	if (alloc_size < req->size || alloc_size > dev->vram_arena_size)
		return -ENOMEM;

	mutex_lock(&dev->vram_lock);
	list_for_each_entry(b, &dev->vram_blocks, list) {
		struct tu102_vram_block *head = NULL, *tail = NULL;
		u64 aligned_base, b_end, tail_size;

		if (b->in_use)
			continue;

		aligned_base = ALIGN(b->base, align);
		b_end = b->base + b->size;
		if (aligned_base < b->base || aligned_base > b_end ||
		    b_end - aligned_base < alloc_size)
			continue;

		tail_size = b_end - (aligned_base + alloc_size);
		if (aligned_base > b->base) {
			head = kzalloc(sizeof(*head), GFP_KERNEL);
			if (!head)
				break;
		}
		if (tail_size > 0ULL) {
			tail = kzalloc(sizeof(*tail), GFP_KERNEL);
			if (!tail) {
				kfree(head);
				break;
			}
		}

		if (head) {
			head->base = b->base;
			head->size = aligned_base - b->base;
			head->in_use = false;
			head->owner = NULL;
			list_add_tail(&head->list, &b->list);
		}
		if (tail) {
			tail->base = aligned_base + alloc_size;
			tail->size = tail_size;
			tail->in_use = false;
			tail->owner = NULL;
			list_add(&tail->list, &b->list);
		}

		b->base = aligned_base;
		b->size = alloc_size;
		b->in_use = true;
		b->owner = owner;

		req->gpu_va = aligned_base;
		req->alloc_size = alloc_size;
		ret = 0;
		break;
	}
	mutex_unlock(&dev->vram_lock);
	return ret;
}

static int tu102_vram_free(struct tu102_dev *dev,
			   const struct tu102_vram_free *req,
			   struct file *owner)
{
	struct tu102_vram_block *b;
	bool is_admin = owner ? capable(CAP_SYS_ADMIN) : true;
	int ret = -ENOENT;

	mutex_lock(&dev->vram_lock);
	list_for_each_entry(b, &dev->vram_blocks, list) {
		if (b->in_use && b->base == req->gpu_va) {
			if (owner && b->owner != owner && !is_admin) {
				ret = -EPERM;
				break;
			}
			b->in_use = false;
			b->owner = NULL;
			if (!list_is_last(&b->list, &dev->vram_blocks)) {
				struct tu102_vram_block *next =
					list_next_entry(b, list);

				if (!next->in_use) {
					b->size += next->size;
					list_del(&next->list);
					kfree(next);
				}
			}
			if (!list_is_first(&b->list, &dev->vram_blocks)) {
				struct tu102_vram_block *prev =
					list_prev_entry(b, list);

				if (!prev->in_use) {
					prev->size += b->size;
					list_del(&b->list);
					kfree(b);
				}
			}
			ret = 0;
			break;
		}
	}
	mutex_unlock(&dev->vram_lock);
	return ret;
}

static void tu102_vram_free_owner(struct tu102_dev *dev, struct file *owner)
{
	struct tu102_vram_block *b, *next;
	u64 freed = 0;

	if (!owner)
		return;

	mutex_lock(&dev->vram_lock);
	list_for_each_entry(b, &dev->vram_blocks, list) {
		if (b->in_use && b->owner == owner) {
			b->in_use = false;
			b->owner = NULL;
			freed += b->size;
		}
	}
	b = list_first_entry_or_null(&dev->vram_blocks,
				     struct tu102_vram_block, list);
	while (b && !list_is_last(&b->list, &dev->vram_blocks)) {
		next = list_next_entry(b, list);
		if (!b->in_use && !next->in_use) {
			b->size += next->size;
			list_del(&next->list);
			kfree(next);
		} else {
			b = next;
		}
	}
	mutex_unlock(&dev->vram_lock);

	if (freed > 0)
		dev_info(&dev->pdev->dev,
			 "VRAM auto-reclaimed %llu MiB on fd close\n",
			 freed >> 20);
}

static int tu102_gr_sync(struct tu102_dev *dev, u32 target_fence, u32 timeout_ms);

static int tu102_copy_stage_from_user(struct tu102_dev *dev,
				      const void __user *usrc, u32 bytes)
{
	u32 c, off = 0;

	for (c = 0; c < TU102_CE_DATA_CHUNKS && off < bytes; c++) {
		u32 part = min_t(u32, bytes - off, TU102_CE_CHUNK_SIZE);

		if (copy_from_user(dev->ce_data_cpu[c],
				   (const u8 __user *)usrc + off, part))
			return -EFAULT;
		off += part;
	}
	return 0;
}

static int tu102_copy_stage_to_user(struct tu102_dev *dev, void __user *udst,
				    u32 bytes)
{
	u32 c, off = 0;

	for (c = 0; c < TU102_CE_DATA_CHUNKS && off < bytes; c++) {
		u32 part = min_t(u32, bytes - off, TU102_CE_CHUNK_SIZE);

		if (copy_to_user((u8 __user *)udst + off,
				 dev->ce_data_cpu[c], part))
			return -EFAULT;
		off += part;
	}
	return 0;
}

static int tu102_vram_memcpy(struct tu102_dev *dev, struct tu102_memcpy *req,
			     struct file *owner)
{
	u64 t0, done = 0;
	int ret = 0;

	if (!dev->ce_ready)
		return -ENODEV;

	if (!req->bytes) {
		req->elapsed_ns = 0;
		return 0;
	}

	switch (req->kind) {
	case TU102_MEMCPY_H2D:
		if (!tu102_vram_range_valid(dev, req->dst, req->bytes, owner))
			return -EINVAL;
		break;
	case TU102_MEMCPY_D2H:
		if (!tu102_vram_range_valid(dev, req->src, req->bytes, owner))
			return -EINVAL;
		break;
	case TU102_MEMCPY_D2D:
		if (!tu102_vram_range_valid(dev, req->src, req->bytes, owner) ||
		    !tu102_vram_range_valid(dev, req->dst, req->bytes, owner))
			return -EINVAL;
		break;
	default:
		return -EINVAL;
	}

	if (dev->ce_on_gr_chan && READ_ONCE(dev->gr_pending)) {
		ret = tu102_gr_sync(dev, 0, 5000U);
		if (ret)
			return ret;
	}

	t0 = ktime_get_ns();
	mutex_lock(&dev->ce_lock);

	while (done < req->bytes) {
		if (req->kind == TU102_MEMCPY_H2D) {
			u32 xfer = (u32)min_t(u64, req->bytes - done,
					      TU102_CE_DATA_SIZE);

			ret = tu102_copy_stage_from_user(dev,
				(const void __user *)(uintptr_t)(req->src + done),
				xfer);
			if (ret)
				break;
			ret = tu102_ce_copy_locked(dev, TU102_CE_DATA_VA,
						   req->dst + done, xfer);
			if (ret)
				break;
			done += xfer;
		} else if (req->kind == TU102_MEMCPY_D2H) {
			u32 xfer = (u32)min_t(u64, req->bytes - done,
					      TU102_CE_DATA_SIZE);

			ret = tu102_ce_copy_locked(dev, req->src + done,
						   TU102_CE_DATA_VA, xfer);
			if (ret)
				break;
			ret = tu102_copy_stage_to_user(dev,
				(void __user *)(uintptr_t)(req->dst + done),
				xfer);
			if (ret)
				break;
			done += xfer;
		} else {
			u32 xfer = (u32)min_t(u64, req->bytes - done, SZ_16M);

			ret = tu102_ce_copy_locked(dev, req->src + done,
						   req->dst + done, xfer);
			if (ret)
				break;
			done += xfer;
		}
	}

	mutex_unlock(&dev->ce_lock);
	req->elapsed_ns = ktime_get_ns() - t0;
	return ret;
}

static int tu102_vram_memset(struct tu102_dev *dev, struct tu102_memset *req,
			     struct file *owner)
{
	u64 t0, done = 0;
	u32 fill_bytes, c, off = 0;
	int ret = 0;

	if (!dev->ce_ready)
		return -ENODEV;

	if (!req->bytes) {
		req->elapsed_ns = 0;
		return 0;
	}

	if (!tu102_vram_range_valid(dev, req->dst_va, req->bytes, owner))
		return -EINVAL;

	if (dev->ce_on_gr_chan && READ_ONCE(dev->gr_pending)) {
		ret = tu102_gr_sync(dev, 0, 5000U);
		if (ret)
			return ret;
	}

	t0 = ktime_get_ns();
	mutex_lock(&dev->ce_lock);

	fill_bytes = (u32)min_t(u64, req->bytes, TU102_CE_DATA_SIZE);
	for (c = 0; c < TU102_CE_DATA_CHUNKS && off < fill_bytes; c++) {
		u32 part = min_t(u32, fill_bytes - off, TU102_CE_CHUNK_SIZE);

		memset(dev->ce_data_cpu[c], (int)(req->value & 0xffU), part);
		off += part;
	}

	while (done < req->bytes) {
		u32 xfer = (u32)min_t(u64, req->bytes - done,
				      TU102_CE_DATA_SIZE);

		ret = tu102_ce_copy_locked(dev, TU102_CE_DATA_VA,
					   req->dst_va + done, xfer);
		if (ret)
			break;
		done += xfer;
	}

	mutex_unlock(&dev->ce_lock);
	req->elapsed_ns = ktime_get_ns() - t0;
	return ret;
}

static void tu102_gsp_drain_events(struct tu102_dev *dev);

#include "tu102_acr.c"
#include "tu102_gr.c"
#include "tu102_gsp.c"

static void tu102_fill_compute_info(struct tu102_dev *dev,
				    struct tu102_compute_info *ci)
{
	u32 gpc, tpc_sum = 0;

	memset(ci, 0, sizeof(*ci));

	ci->gpc_count = ioread32(dev->bar0 + NV_PGRAPH_PRI_FECS_CFG) & 0x1fU;
	if (ci->gpc_count > ARRAY_SIZE(ci->tpc_per_gpc))
		ci->gpc_count = ARRAY_SIZE(ci->tpc_per_gpc);

	for (gpc = 0; gpc < ci->gpc_count; gpc++) {
		u32 tpc = ioread32(dev->bar0 + NV_PGRAPH_PRI_GPC_GPCCS_CFG(gpc)) & 0x1fU;

		ci->tpc_per_gpc[gpc] = tpc;
		tpc_sum += tpc;
	}

	ci->tpc_count = tpc_sum;
	ci->sm_count = tpc_sum * 2U;	/* TU102: 2 SMs per TPC */
	ci->cuda_cores = ci->sm_count * 64U;	/* Turing: 64 FP32 cores/SM */
	ci->gr_runlist = dev->gr_runlist;
	ci->gr_reset_id = dev->gr_reset_id;
	ci->pgraph_status = ioread32(dev->bar0 + NV_PGRAPH_STATUS);
	ci->fecs_cpuctl = ioread32(dev->bar0 + NV_PGRAPH_PRI_FECS_FALCON_CPUCTL);
	ci->fecs_sctl = ioread32(dev->bar0 + NV_PGRAPH_PRI_FECS_FALCON_SCTL);
	ci->gpccs_cpuctl = ioread32(dev->bar0 + NV_PGRAPH_PRI_GPCS_GPCCS_FALCON_CPUCTL);
	ci->gpccs_sctl = ioread32(dev->bar0 + NV_PGRAPH_PRI_GPCS_GPCCS_FALCON_SCTL);
	ci->sec2_cpuctl = ioread32(dev->bar0 + NV_PSEC_FALCON_CPUCTL);
	ci->gsp_cpuctl = ioread32(dev->bar0 + NV_PGSP_FALCON_CPUCTL);
	ci->compute_ready = dev->compute_ready ? 1U : 0U;
	ci->acr_ready = dev->acr.acr_ready ? 1U : 0U;
	ci->vram_arena_base = dev->vram_arena_base;
	ci->vram_arena_size = dev->vram_arena_size;
	ci->vram_free_bytes = tu102_vram_free_bytes(dev);
	ci->fecs_ready = dev->acr.fecs_ready ? 1U : 0U;
	ci->sec2_sctl = ioread32(dev->bar0 + TU102_FALCON_SEC2_BASE + NV_FALCON_SCTL);
	ci->fecs_ctx_size = dev->acr.fecs_ctx_size;
	ci->wpr_start = dev->acr.wpr_start;
	ci->wpr_end = dev->acr.wpr_end;
}

static int tu102_compute_launch(struct tu102_dev *dev,
				struct tu102_compute_launch *req,
				struct file *owner)
{
	u32 block_threads;

	req->launched = 0;

	if (!tu102_qmd_va_valid(dev, req->qmd_va, owner)) {
		req->status = (u32)(-EINVAL);
		return -EINVAL;
	}

	if (!req->shader_va ||
	    !tu102_vram_range_valid(dev, req->shader_va, 4ULL, owner)) {
		req->status = (u32)(-EINVAL);
		return -EINVAL;
	}

	if (!req->cbuf0_va ||
	    !tu102_vram_range_valid(dev, req->cbuf0_va, 256ULL, owner)) {
		req->status = (u32)(-EINVAL);
		return -EINVAL;
	}

	if (!req->grid[0] || !req->grid[1] || !req->grid[2] ||
	    !req->block[0] || !req->block[1] || !req->block[2] ||
	    req->block[0] > 1024U || req->block[1] > 1024U ||
	    req->block[2] > 64U || req->shared_mem > (96U * 1024U)) {
		req->status = (u32)(-EINVAL);
		return -EINVAL;
	}

	block_threads = req->block[0] * req->block[1];
	if (block_threads > 1024U || block_threads * req->block[2] > 1024U) {
		req->status = (u32)(-EINVAL);
		return -EINVAL;
	}

	if (req->sem_va && !tu102_vram_range_valid(dev, req->sem_va, 16ULL, owner)) {
		req->status = (u32)(-EINVAL);
		return -EINVAL;
	}

	if (!dev->compute_ready || !dev->gr_bound) {
		req->status = (u32)(-ENXIO);
		return -ENXIO;
	}

	return tu102_gr_launch_qmd(dev, req);
}

static int tu102_compute_submit_batch(struct tu102_dev *dev,
				      struct tu102_compute_batch *req,
				      struct file *owner)
{
	if (!dev->compute_ready || !dev->gr_bound) {
		req->status = (u32)(-ENXIO);
		return -ENXIO;
	}
	return tu102_gr_submit_batch(dev, req, owner);
}

static int tu102_compute_sync(struct tu102_dev *dev,
			      struct tu102_compute_sync *req)
{
	int ret;

	if (!dev->compute_ready || !dev->gr_bound) {
		req->status = (u32)(-ENXIO);
		return -ENXIO;
	}
	ret = tu102_gr_sync(dev, req->target_fence, req->timeout_ms);
	req->reached_fence = dev->gr_synced_fence;
	req->status = (u32)ret;
	return ret;
}

static long tu102_ioctl(struct file *filp, unsigned int cmd, unsigned long arg)
{
	struct tu102_dev *dev =
		container_of(filp->private_data, struct tu102_dev, miscdev);
	void __user *uarg = (void __user *)arg;

	switch (cmd) {
	case TU102_IOC_GET_INFO: {
		struct tu102_info info;

		tu102_fill_info(dev, &info);
		if (copy_to_user(uarg, &info, sizeof(info)))
			return -EFAULT;
		return 0;
	}
	case TU102_IOC_REG_READ: {
		struct tu102_reg_rw rw;

		if (!capable(CAP_SYS_ADMIN))
			return -EPERM;
		if (copy_from_user(&rw, uarg, sizeof(rw)))
			return -EFAULT;
		if ((rw.offset & 3U) || (resource_size_t)rw.offset > dev->bar0_size - 4)
			return -EINVAL;
		rw.value = ioread32(dev->bar0 + rw.offset);
		if (copy_to_user(uarg, &rw, sizeof(rw)))
			return -EFAULT;
		return 0;
	}
	case TU102_IOC_REG_WRITE: {
		struct tu102_reg_rw rw;

		if (!capable(CAP_SYS_ADMIN))
			return -EPERM;
		if (copy_from_user(&rw, uarg, sizeof(rw)))
			return -EFAULT;
		if ((rw.offset & 3U) || (resource_size_t)rw.offset > dev->bar0_size - 4)
			return -EINVAL;
		iowrite32(rw.value, dev->bar0 + rw.offset);
		return 0;
	}
	case TU102_IOC_PRAMIN_TEST: {
		struct tu102_pramin_test test;
		int ret;

		if (!capable(CAP_SYS_ADMIN))
			return -EPERM;
		if (copy_from_user(&test, uarg, sizeof(test)))
			return -EFAULT;
		ret = tu102_run_pramin_test(dev, &test);
		if (ret)
			return ret;
		if (copy_to_user(uarg, &test, sizeof(test)))
			return -EFAULT;
		return 0;
	}
	case TU102_IOC_PRAMIN_RW: {
		struct tu102_pramin_rw rw;
		int ret;

		if (!capable(CAP_SYS_ADMIN))
			return -EPERM;
		if (copy_from_user(&rw, uarg, sizeof(rw)))
			return -EFAULT;
		ret = tu102_pramin_rw_u32(dev, rw.vram_addr, &rw.value,
					  !!rw.is_write);
		if (ret)
			return ret;
		if (!rw.is_write && copy_to_user(uarg, &rw, sizeof(rw)))
			return -EFAULT;
		return 0;
	}
	case TU102_IOC_IRQ_TEST: {
		struct tu102_irq_test test;
		int ret;

		if (!capable(CAP_SYS_ADMIN))
			return -EPERM;
		if (copy_from_user(&test, uarg, sizeof(test)))
			return -EFAULT;
		ret = tu102_run_irq_test(dev, &test);
		if (ret)
			return ret;
		if (copy_to_user(uarg, &test, sizeof(test)))
			return -EFAULT;
		return 0;
	}
	case TU102_IOC_BAR1_MAP: {
		struct tu102_bar1_map m;
		int ret;

		if (!capable(CAP_SYS_ADMIN))
			return -EPERM;
		if (copy_from_user(&m, uarg, sizeof(m)))
			return -EFAULT;
		ret = tu102_bar1_remap(dev, m.vram_base);
		if (ret)
			return ret;
		m.vram_base = dev->bar1_vram_base;
		m.bar1_size = (u64)dev->bar1_size;
		if (copy_to_user(uarg, &m, sizeof(m)))
			return -EFAULT;
		return 0;
	}
	case TU102_IOC_BAR1_TEST: {
		struct tu102_bar1_test test;
		int ret;

		if (!capable(CAP_SYS_ADMIN))
			return -EPERM;
		ret = tu102_run_bar1_test(dev, &test);
		if (ret)
			return ret;
		if (copy_to_user(uarg, &test, sizeof(test)))
			return -EFAULT;
		return 0;
	}
	case TU102_IOC_DMA_BENCH: {
		struct tu102_dma_bench bench;
		int ret;

		if (!capable(CAP_SYS_ADMIN))
			return -EPERM;
		if (copy_from_user(&bench, uarg, sizeof(bench)))
			return -EFAULT;
		ret = tu102_run_dma_bench(dev, &bench);
		if (ret)
			return ret;
		if (copy_to_user(uarg, &bench, sizeof(bench)))
			return -EFAULT;
		return 0;
	}
	case TU102_IOC_VRAM_ALLOC: {
		struct tu102_vram_alloc req;
		int ret;

		if (copy_from_user(&req, uarg, sizeof(req)))
			return -EFAULT;
		ret = tu102_vram_alloc(dev, &req, filp);
		if (ret)
			return ret;
		if (copy_to_user(uarg, &req, sizeof(req)))
			return -EFAULT;
		return 0;
	}
	case TU102_IOC_VRAM_FREE: {
		struct tu102_vram_free req;

		if (copy_from_user(&req, uarg, sizeof(req)))
			return -EFAULT;
		return tu102_vram_free(dev, &req, filp);
	}
	case TU102_IOC_MEMCPY: {
		struct tu102_memcpy req;
		int ret;

		if (copy_from_user(&req, uarg, sizeof(req)))
			return -EFAULT;
		ret = tu102_vram_memcpy(dev, &req, filp);
		if (ret)
			return ret;
		if (copy_to_user(uarg, &req, sizeof(req)))
			return -EFAULT;
		return 0;
	}
	case TU102_IOC_MEMSET: {
		struct tu102_memset req;
		int ret;

		if (copy_from_user(&req, uarg, sizeof(req)))
			return -EFAULT;
		ret = tu102_vram_memset(dev, &req, filp);
		if (ret)
			return ret;
		if (copy_to_user(uarg, &req, sizeof(req)))
			return -EFAULT;
		return 0;
	}
	case TU102_IOC_COMPUTE_INFO: {
		struct tu102_compute_info ci;

		tu102_gsp_drain_events(dev);
		tu102_fill_compute_info(dev, &ci);
		if (copy_to_user(uarg, &ci, sizeof(ci)))
			return -EFAULT;
		return 0;
	}
	case TU102_IOC_COMPUTE_LAUNCH: {
		struct tu102_compute_launch req;
		int ret;

		if (copy_from_user(&req, uarg, sizeof(req)))
			return -EFAULT;
		ret = tu102_compute_launch(dev, &req, filp);
		if (copy_to_user(uarg, &req, sizeof(req)))
			return -EFAULT;
		return ret;
	}
	case TU102_IOC_COMPUTE_SUBMIT_BATCH: {
		struct tu102_compute_batch req;
		int ret;

		if (copy_from_user(&req, uarg, sizeof(req)))
			return -EFAULT;
		ret = tu102_compute_submit_batch(dev, &req, filp);
		if (copy_to_user(uarg, &req, sizeof(req)))
			return -EFAULT;
		return ret;
	}
	case TU102_IOC_COMPUTE_SYNC: {
		struct tu102_compute_sync req;
		int ret;

		if (copy_from_user(&req, uarg, sizeof(req)))
			return -EFAULT;
		ret = tu102_compute_sync(dev, &req);
		if (copy_to_user(uarg, &req, sizeof(req)))
			return -EFAULT;
		return ret;
	}
	default:
		return -ENOTTY;
	}
}

static int tu102_mmap(struct file *filp, struct vm_area_struct *vma)
{
	struct tu102_dev *dev =
		container_of(filp->private_data, struct tu102_dev, miscdev);
	u64 offset = (u64)vma->vm_pgoff << PAGE_SHIFT;
	unsigned long size = vma->vm_end - vma->vm_start;

	if (offset == TU102_MMAP_QMD_RING_OFFSET) {
		unsigned long dst_off = 0;
		u32 i;

		if (!dev->qmd_ring_ready)
			return -ENODEV;
		if (size != TU102_QMD_RING_SIZE)
			return -EINVAL;

		/*
		 * Keep default WB page_prot (do NOT use writecombine): CPU does
		 * RMW on QMD bitfields and x86_64 WB RAM is PCIe-snoop coherent
		 * with GPU VOLATILE sysmem PTEs (0x0d).
		 */
		vm_flags_set(vma, VM_IO | VM_DONTEXPAND | VM_DONTDUMP);
		for (i = 0; i < TU102_QMD_RING_CHUNKS; i++) {
			u32 p;

			for (p = 0; p < (TU102_QMD_RING_CHUNK_SIZE / PAGE_SIZE); p++) {
				void *va = (u8 *)dev->qmd_ring_cpu[i] +
					   (unsigned long)p * PAGE_SIZE;
				unsigned long pfn = is_vmalloc_addr(va) ?
					vmalloc_to_pfn(va) :
					(virt_to_phys(va) >> PAGE_SHIFT);
				int ret;

				ret = remap_pfn_range(vma,
						      vma->vm_start + dst_off,
						      pfn, PAGE_SIZE,
						      vma->vm_page_prot);
				if (ret)
					return ret;
				dst_off += PAGE_SIZE;
			}
		}
		return 0;
	}

	if (!capable(CAP_SYS_ADMIN))
		return -EPERM;

	if (!dev->bar1_bound || !dev->bar1)
		return -ENODEV;

	if (!size || offset >= dev->bar1_size || size > dev->bar1_size - offset)
		return -EINVAL;

	vma->vm_page_prot = pgprot_writecombine(vma->vm_page_prot);

	return io_remap_pfn_range(vma, vma->vm_start,
				  (dev->bar1_phys >> PAGE_SHIFT) + vma->vm_pgoff,
				  size, vma->vm_page_prot);
}

static int tu102_release(struct inode *inode, struct file *filp)
{
	struct tu102_dev *dev =
		container_of(filp->private_data, struct tu102_dev, miscdev);

	(void)inode;
	tu102_gsp_drain_events(dev);
	if (dev->compute_ready && dev->gr_bound && READ_ONCE(dev->gr_pending))
		(void)tu102_gr_sync(dev, 0, 5000U);
	tu102_vram_free_owner(dev, filp);
	return 0;
}

static const struct file_operations tu102_fops = {
	.owner = THIS_MODULE,
	.unlocked_ioctl = tu102_ioctl,
	.mmap = tu102_mmap,
	.release = tu102_release,
	.llseek = noop_llseek,
};

static int tu102_dbg_info_show(struct seq_file *m, void *v)
{
	struct tu102_dev *dev = m->private;
	struct tu102_info info;

	tu102_fill_info(dev, &info);

	seq_printf(m, "NV_PMC_BOOT_0:  0x%08x (arch=0x%02x impl=0x%x rev=%x.%x)\n",
		   info.boot0, (info.boot0 >> 24) & 0x1f,
		   (info.boot0 >> 20) & 0x0f, (info.boot0 >> 4) & 0x0f,
		   info.boot0 & 0x0f);
	seq_printf(m, "NV_PMC_BOOT_42: 0x%08x\n", info.boot42);
	seq_printf(m, "NV_PBUS_PCI_NV0:0x%08x (vendor=0x%04x device=0x%04x)\n",
		   info.pci_nv0, info.pci_nv0 & 0xffff,
		   (info.pci_nv0 >> 16) & 0xffff);
	seq_printf(m, "NV_PMC_ENABLE:  0x%08x\n", info.pmc_enable);
	seq_printf(m, "BAR0:           phys=0x%llx size=%llu MiB\n",
		   info.bar0_phys, info.bar0_size >> 20);
	seq_printf(m, "BAR1:           phys=0x%llx size=%llu MiB bound=%u vram_base=0x%llx\n",
		   info.bar1_phys, info.bar1_size >> 20,
		   info.bar1_bound, info.bar1_vram_base);
	seq_printf(m, "VRAM:           %llu MiB (%llu bytes)\n",
		   info.vram_size >> 20, info.vram_size);
	if (info.temp_valid)
		seq_printf(m, "Temp:           %d.%03d C (raw=0x%08x)\n",
			   info.temp_mc / 1000, abs(info.temp_mc) % 1000,
			   info.temp_raw);
	else
		seq_printf(m, "Temp:           invalid (raw=0x%08x)\n",
			   info.temp_raw);
	seq_printf(m, "PTIMER:         %llu ns\n", info.ptimer_ns);
	seq_printf(m, "PCIe Link:      Gen%u x%u\n",
		   info.pcie_gen, info.pcie_width);
	seq_printf(m, "IRQ:            irq=%u mode=%s count=%u\n",
		   info.irq_num, info.msi_enabled ? "MSI" : "INTx",
		   info.irq_count);
	seq_printf(m, "CE Channel:     ready=%u runlist=%u reset_id=%u pri=0x%06x fence=%u\n",
		   info.ce_ready, info.ce_runlist, info.ce_reset_id,
		   info.ce_pri_base, info.ce_fence);

	return 0;
}
DEFINE_SHOW_ATTRIBUTE(tu102_dbg_info);

static int tu102_dbg_pramin_test_show(struct seq_file *m, void *v)
{
	struct tu102_dev *dev = m->private;
	struct tu102_pramin_test t;
	int ret, i;

	memset(&t, 0, sizeof(t));
	ret = tu102_run_pramin_test(dev, &t);
	if (ret)
		return ret;

	seq_printf(m, "PRAMIN test at VRAM 0x%llx: %s\n",
		   t.vram_addr, t.passed ? "PASSED" : "FAILED");
	for (i = 0; i < 4; i++) {
		seq_printf(m, "  [%d] orig=0x%08x written=0x%08x readback=0x%08x\n",
			   i, t.orig[i], t.written[i], t.readback[i]);
	}

	return 0;
}
DEFINE_SHOW_ATTRIBUTE(tu102_dbg_pramin_test);

static int tu102_dbg_irq_test_show(struct seq_file *m, void *v)
{
	struct tu102_dev *dev = m->private;
	struct tu102_irq_test t;
	int ret;

	memset(&t, 0, sizeof(t));
	t.delay_ms = 20;
	ret = tu102_run_irq_test(dev, &t);
	if (ret)
		return ret;

	seq_printf(m, "IRQ test (%u ms): %s\n",
		   t.delay_ms, t.fired ? "FIRED" : "TIMEOUT");
	seq_printf(m, "  t_start=%llu ns t_irq=%llu ns delta=%llu ns\n",
		   t.t_start_ns, t.t_irq_ns, t.delta_ns);
	seq_printf(m, "  irq_count=%u pmc=0x%08x ptimer=0x%08x pmc_en=0x%08x\n",
		   t.irq_count, t.pmc_status, t.ptimer_status, t.pmc_en);

	return 0;
}
DEFINE_SHOW_ATTRIBUTE(tu102_dbg_irq_test);

static int tu102_dbg_bar1_test_show(struct seq_file *m, void *v)
{
	struct tu102_dev *dev = m->private;
	struct tu102_bar1_test t;
	int ret;

	ret = tu102_run_bar1_test(dev, &t);
	if (ret)
		return ret;

	seq_printf(m, "BAR1 <-> PRAMIN cross-test @VRAM 0x%llx: %s\n",
		   t.vram_base, t.passed ? "PASSED" : "FAILED");
	seq_printf(m, "  BAR1->PRAMIN: wrote=0x%08x read=0x%08x\n",
		   t.bar1_wrote, t.pramin_read);
	seq_printf(m, "  PRAMIN->BAR1: wrote=0x%08x read=0x%08x\n",
		   t.pramin_wrote, t.bar1_read);

	return 0;
}
DEFINE_SHOW_ATTRIBUTE(tu102_dbg_bar1_test);

static int tu102_dbg_dma_test_show(struct seq_file *m, void *v)
{
	struct tu102_dev *dev = m->private;
	struct tu102_dma_bench b;
	int ret;

	memset(&b, 0, sizeof(b));
	b.size_mb = 32;
	ret = tu102_run_dma_bench(dev, &b);
	if (ret)
		return ret;

	seq_printf(m, "CE DMA bench (%u MiB, runlist=%u, fence=%u): %s\n",
		   b.size_mb, b.ce_runlist, b.ce_fence,
		   b.passed ? "VERIFIED OK" : "FAILED");
	seq_printf(m, "  H2D: %llu ns  D2H: %llu ns  GP_GET=%u GP_PUT=%u\n",
		   b.h2d_ns, b.d2h_ns, b.gp_get, b.gp_put);

	return 0;
}
DEFINE_SHOW_ATTRIBUTE(tu102_dbg_dma_test);

static int tu102_probe(struct pci_dev *pdev, const struct pci_device_id *id)
{
	struct tu102_dev *dev;
	struct tu102_info info;
	struct tu102_pramin_test ptest;
	struct tu102_irq_test itest;
	struct tu102_bar1_test btest;
	u32 boot0;
	u64 t0, t1;
	int ret;

	dev = devm_kzalloc(&pdev->dev, sizeof(*dev), GFP_KERNEL);
	if (!dev)
		return -ENOMEM;

	dev->pdev = pdev;
	atomic_set(&dev->irq_count, 0);
	init_completion(&dev->timer_irq_done);
	mutex_init(&dev->pramin_lock);
	mutex_init(&dev->irq_test_lock);
	mutex_init(&dev->bar1_lock);
	mutex_init(&dev->ce_lock);
	mutex_init(&dev->gr_lock);
	mutex_init(&dev->vram_lock);
	INIT_LIST_HEAD(&dev->vram_blocks);

	ret = pcim_enable_device(pdev);
	if (ret) {
		dev_err(&pdev->dev, "failed to enable PCI device: %d\n", ret);
		return ret;
	}

	dev->bar0 = pcim_iomap_region(pdev, 0, DRV_NAME);
	if (IS_ERR(dev->bar0)) {
		ret = PTR_ERR(dev->bar0);
		dev_err(&pdev->dev, "failed to iomap BAR0: %d\n", ret);
		return ret;
	}

	dev->bar0_phys = pci_resource_start(pdev, 0);
	dev->bar0_size = pci_resource_len(pdev, 0);
	pci_set_drvdata(pdev, dev);

	boot0 = ioread32(dev->bar0 + NV_PMC_BOOT_0);
	if (boot0 == 0xffffffffU) {
		dev_err(&pdev->dev, "BAR0 unreadable (NV_PMC_BOOT_0=0xffffffff)\n");
		return -EIO;
	}

	dev->saved_bar0_window = ioread32(dev->bar0 + NV_PBUS_BAR0_WINDOW);
	dev->saved_bar1_block = ioread32(dev->bar0 + NV_PBUS_BAR1_BLOCK);
	dev->vram_size = tu102_read_vram_size(dev);
	tu102_vram_arena_init(dev);

	dev->bar1_phys = pci_resource_start(pdev, 1);
	dev->bar1_size = pci_resource_len(pdev, 1);
	ret = pcim_request_region(pdev, 1, DRV_NAME);
	if (ret) {
		dev_err(&pdev->dev, "failed to request BAR1: %d\n", ret);
		goto err_win;
	}

	dev->bar1 = devm_ioremap_wc(&pdev->dev, dev->bar1_phys, dev->bar1_size);
	if (!dev->bar1) {
		dev_err(&pdev->dev, "failed to ioremap_wc BAR1\n");
		ret = -ENOMEM;
		goto err_win;
	}

	pci_set_master(pdev);
	ret = dma_set_mask_and_coherent(&pdev->dev, DMA_BIT_MASK(47));
	if (ret)
		ret = dma_set_mask_and_coherent(&pdev->dev, DMA_BIT_MASK(40));
	if (ret)
		ret = dma_set_mask_and_coherent(&pdev->dev, DMA_BIT_MASK(32));
	if (ret) {
		dev_err(&pdev->dev, "failed to set DMA mask: %d\n", ret);
		goto err_win;
	}
	tu102_mask_clear_irqs(dev);

	ret = pci_alloc_irq_vectors(pdev, 1, 1, PCI_IRQ_MSI | PCI_IRQ_INTX);
	if (ret < 0) {
		dev_err(&pdev->dev, "failed to allocate IRQ vector: %d\n", ret);
		goto err_win;
	}

	dev->irq = pci_irq_vector(pdev, 0);
	dev->msi_enabled = pdev->msi_enabled;

	ret = request_irq(dev->irq, tu102_irq_handler,
			  dev->msi_enabled ? 0 : IRQF_SHARED,
			  DRV_NAME, dev);
	if (ret) {
		dev_err(&pdev->dev, "failed to request IRQ %d: %d\n",
			dev->irq, ret);
		goto err_irq_vecs;
	}

	tu102_fill_info(dev, &info);
	t0 = tu102_read_ptimer(dev);
	udelay(1000);
	t1 = tu102_read_ptimer(dev);

	dev_info(&pdev->dev, "BAR0 mapped at phys %pa (size %pa)\n",
		 &dev->bar0_phys, &dev->bar0_size);
	dev_info(&pdev->dev, "BAR1 WC mapped at phys %pa (size %pa)\n",
		 &dev->bar1_phys, &dev->bar1_size);
	dev_info(&pdev->dev,
		 "NV_PMC_BOOT_0=0x%08x (arch=0x%02x impl=0x%x rev=%x.%x) NV_PMC_BOOT_42=0x%08x\n",
		 info.boot0, (info.boot0 >> 24) & 0x1f,
		 (info.boot0 >> 20) & 0x0f, (info.boot0 >> 4) & 0x0f,
		 info.boot0 & 0x0f, info.boot42);
	dev_info(&pdev->dev,
		 "VRAM=%llu MiB Temp=%d.%03dC (valid=%u raw=0x%08x) PCIe=Gen%u x%u\n",
		 info.vram_size >> 20, info.temp_mc / 1000,
		 abs(info.temp_mc) % 1000, info.temp_valid, info.temp_raw,
		 info.pcie_gen, info.pcie_width);
	dev_info(&pdev->dev,
		 "PTIMER tick check: t0=%llu ns t1=%llu ns (dt=%llu ns)\n",
		 t0, t1, t1 >= t0 ? (t1 - t0) : 0);

	memset(&ptest, 0, sizeof(ptest));
	ret = tu102_run_pramin_test(dev, &ptest);
	if (ret == 0) {
		dev_info(&pdev->dev,
			 "PRAMIN self-test @0x%llx: %s (orig=0x%08x written=0x%08x readback=0x%08x)\n",
			 ptest.vram_addr, ptest.passed ? "PASSED" : "FAILED",
			 ptest.orig[0], ptest.written[0], ptest.readback[0]);
	} else {
		dev_warn(&pdev->dev, "PRAMIN self-test skipped/err: %d\n", ret);
	}

	if (!gsp_mode) {
		if (dev->vram_size >= TU102_BAR1_DEFAULT_VRAM + dev->bar1_size) {
			ret = tu102_bar1_setup(dev, TU102_BAR1_DEFAULT_VRAM);
			if (ret == 0) {
				ret = tu102_run_bar1_test(dev, &btest);
				if (ret == 0) {
					dev_info(&pdev->dev,
						 "BAR1 Ver2 MMU self-test @VRAM 0x%llx: %s (BAR1->PRAMIN 0x%08x==0x%08x, PRAMIN->BAR1 0x%08x==0x%08x)\n",
						 btest.vram_base,
						 btest.passed ? "PASSED" : "FAILED",
						 btest.bar1_wrote, btest.pramin_read,
						 btest.pramin_wrote, btest.bar1_read);
				} else {
					dev_warn(&pdev->dev,
						 "BAR1 cross-test err: %d\n", ret);
				}
			} else {
				dev_warn(&pdev->dev, "BAR1 MMU setup failed: %d\n", ret);
			}
		} else {
			dev_warn(&pdev->dev, "VRAM too small for default BAR1 mapping\n");
		}
	}

	memset(&itest, 0, sizeof(itest));
	itest.delay_ms = 20;
	ret = tu102_run_irq_test(dev, &itest);
	if (ret == 0 && itest.fired) {
		dev_info(&pdev->dev,
			 "IRQ self-test (%s irq=%d): FIRED in %llu ns (pmc=0x%08x ptimer=0x%08x count=%u)\n",
			 dev->msi_enabled ? "MSI" : "INTx", dev->irq,
			 itest.delta_ns, itest.pmc_status, itest.ptimer_status,
			 itest.irq_count);
	} else {
		dev_warn(&pdev->dev,
			 "IRQ self-test (%s irq=%d): TIMEOUT/err=%d (pmc=0x%08x ptimer=0x%08x pmc_en=0x%08x)\n",
			 dev->msi_enabled ? "MSI" : "INTx", dev->irq, ret,
			 itest.pmc_status, itest.ptimer_status, itest.pmc_en);
	}

	if (gsp_mode) {
		ret = tu102_gsp_init(dev);
		if (ret) {
			dev_warn(&pdev->dev, "GSP-RM init incomplete: %d\n", ret);
		} else {
			ret = tu102_gsp_setup_compute(dev);
			if (ret)
				dev_warn(&pdev->dev,
					 "GSP-RM compute channel setup incomplete: %d\n",
					 ret);
		}
	} else {
		int ce_disc_ret = tu102_discover_ce(dev);

		ret = tu102_acr_boot(dev);
		if (ret)
			dev_warn(&pdev->dev, "ACR / FECS boot incomplete: %d\n", ret);

		if (ce_disc_ret == 0) {
			ret = tu102_ce_setup(dev);
			if (ret == 0) {
				ret = tu102_run_ce_selftest(dev);
				if (ret == 0) {
					dev_info(&pdev->dev,
						 "CE DMA self-test (0xc5b5 runlist=%u reset_id=%u pri=0x%06x): PASSED (64 KiB H2D+D2H fence=%u)\n",
						 dev->ce_runlist, dev->ce_reset_id,
						 dev->ce_pri_base, dev->ce_fence);
				} else {
					dev_warn(&pdev->dev,
						 "CE DMA self-test failed: %d\n", ret);
				}
			} else {
				dev_warn(&pdev->dev, "CE channel setup failed: %d\n", ret);
			}
		} else {
			dev_warn(&pdev->dev, "PTOP async CE discovery failed: %d\n", ce_disc_ret);
		}

		if (dev->acr.acr_ready && dev->ce_ready) {
			ret = tu102_gr_setup(dev);
			if (ret)
				dev_warn(&pdev->dev, "GR compute channel setup incomplete: %d\n", ret);
		}
	}

	dev->miscdev.minor = MISC_DYNAMIC_MINOR;
	dev->miscdev.name = "tu102";
	dev->miscdev.fops = &tu102_fops;
	dev->miscdev.parent = &pdev->dev;
	dev->miscdev.mode = 0666;

	ret = misc_register(&dev->miscdev);
	if (ret) {
		dev_err(&pdev->dev, "failed to register /dev/tu102: %d\n", ret);
		goto err_bar1;
	}

	dev->dbg_dir = debugfs_create_dir("tu102", NULL);
	if (!IS_ERR_OR_NULL(dev->dbg_dir)) {
		debugfs_create_file("info", 0444, dev->dbg_dir, dev,
				    &tu102_dbg_info_fops);
		debugfs_create_file("pramin_test", 0444, dev->dbg_dir, dev,
				    &tu102_dbg_pramin_test_fops);
		debugfs_create_file("irq_test", 0444, dev->dbg_dir, dev,
				    &tu102_dbg_irq_test_fops);
		debugfs_create_file("bar1_test", 0444, dev->dbg_dir, dev,
				    &tu102_dbg_bar1_test_fops);
		debugfs_create_file("dma_test", 0444, dev->dbg_dir, dev,
				    &tu102_dbg_dma_test_fops);
	}

	return 0;

err_bar1:
	if (gsp_mode) {
		tu102_gsp_fini(dev);
	} else {
		tu102_gr_teardown(dev);
		tu102_acr_unload(dev);
		tu102_ce_teardown(dev);
	}
	tu102_qmd_ring_free(dev);
	if (dev->bar1_bound) {
		iowrite32(dev->saved_bar1_block, dev->bar0 + NV_PBUS_BAR1_BLOCK);
		(void)tu102_bar1_bind_wait(dev);
		(void)tu102_vmm_flush_pdb(dev, TU102_MMU_PD3_ADDR, true);
	}
	tu102_mask_clear_irqs(dev);
	free_irq(dev->irq, dev);
err_irq_vecs:
	pci_free_irq_vectors(pdev);
err_win:
	tu102_vram_arena_destroy(dev);
	tu102_pramin_restore_window(dev, dev->saved_bar0_window);
	return ret;
}

static void tu102_remove(struct pci_dev *pdev)
{
	struct tu102_dev *dev = pci_get_drvdata(pdev);

	if (dev) {
		debugfs_remove_recursive(dev->dbg_dir);
		misc_deregister(&dev->miscdev);
		if (gsp_mode) {
			tu102_gsp_fini(dev);
		} else {
			tu102_gr_teardown(dev);
			tu102_acr_unload(dev);
			tu102_ce_teardown(dev);
		}
		tu102_qmd_ring_free(dev);
		tu102_vram_arena_destroy(dev);
		tu102_mask_clear_irqs(dev);
		free_irq(dev->irq, dev);
		pci_free_irq_vectors(pdev);
		if (dev->bar1_bound) {
			iowrite32(dev->saved_bar1_block,
				  dev->bar0 + NV_PBUS_BAR1_BLOCK);
			(void)tu102_bar1_bind_wait(dev);
			(void)tu102_vmm_flush_pdb(dev, TU102_MMU_PD3_ADDR, true);
		}
		tu102_pramin_restore_window(dev, dev->saved_bar0_window);
	}

	dev_info(&pdev->dev, "detaching %s\n", DRV_NAME);
}

static const struct pci_device_id tu102_pci_ids[] = {
	{ PCI_DEVICE(PCI_VENDOR_ID_NVIDIA, 0x1e07) }, /* RTX 2080 Ti Rev. A */
	{ PCI_DEVICE(PCI_VENDOR_ID_NVIDIA, 0x1e04) }, /* RTX 2080 Ti */
	{ 0, }
};
MODULE_DEVICE_TABLE(pci, tu102_pci_ids);

static struct pci_driver tu102_pci_driver = {
	.name = DRV_NAME,
	.id_table = tu102_pci_ids,
	.probe = tu102_probe,
	.remove = tu102_remove,
};

module_pci_driver(tu102_pci_driver);

MODULE_LICENSE("GPL");
MODULE_AUTHOR("sa");
MODULE_DESCRIPTION("Minimal RTX 2080 Ti (TU102) driver - Step 5: VRAM Alloc, 0xc5b5 DMA Memcpy, Compute Info/Launch");
MODULE_FIRMWARE("nvidia/tu102/gsp/gsp-535.113.01.bin");
MODULE_FIRMWARE("nvidia/tu102/gsp/booter_load-535.113.01.bin");
MODULE_FIRMWARE("nvidia/tu102/gsp/booter_unload-535.113.01.bin");
MODULE_FIRMWARE("nvidia/tu102/gsp/bootloader-535.113.01.bin");
MODULE_FIRMWARE("nvidia/tu102/acr/bl.bin");