// SPDX-License-Identifier: GPL-2.0
/*
 * TU102 ACR (Access Control Region) Security Boot for RTX 2080 Ti:
 *   - Constructs WPR2 shadow image in VRAM (WPR headers + LSB headers + FECS/GPCCS/SEC2 images + BL descriptors)
 *   - Runs signed HS microcode via Falcon PIO:
 *       1) ucode_ahesasc.bin on SEC2 (0x840000) -> copies & locks WPR2
 *       2) ucode_asb.bin     on GSP  (0x110000) -> bootstraps SEC2 RTOS in LS mode
 *   - Starts SEC2 RTOS, receives INIT queue descriptors, issues ACR_BOOTSTRAP_FALCON
 *     for FECS (2) and GPCCS (3) via EMEM CMDQ/MSGQ
 *   - Starts GPCCS & FECS in LS mode, waits for FECS_CTXSW_MAILBOX(0) == 1, queries GR ctx size
 *   - Unloads ACR via ucode_unload.bin on PMU (0x10a000) on module detach
 */

#include <linux/firmware.h>
#include <linux/slab.h>
#include <linux/vmalloc.h>

static inline u32 tu102_flcn_rd32(struct tu102_dev *dev, u32 base, u32 reg)
{
	return ioread32(dev->bar0 + base + reg);
}

static inline void tu102_flcn_wr32(struct tu102_dev *dev, u32 base, u32 reg, u32 val)
{
	iowrite32(val, dev->bar0 + base + reg);
}

static void tu102_acr_vram_write(struct tu102_dev *dev, u64 vram_addr,
				 const void *src, size_t len)
{
	const u8 *p = src;
	size_t off = 0;
	u32 orig_win;

	mutex_lock(&dev->pramin_lock);
	orig_win = ioread32(dev->bar0 + NV_PBUS_BAR0_WINDOW);

	while (off < len) {
		u64 cur = vram_addr + off;
		u64 win_base = cur & ~0xffffULL;
		u32 win_off = (u32)(cur & 0xffffULL);
		size_t chunk = min_t(size_t, len - off, 0x10000U - win_off);
		size_t i = 0;

		tu102_pramin_set_window(dev, win_base);
		while (i + 4 <= chunk) {
			u32 w;

			memcpy(&w, p + off + i, sizeof(w));
			iowrite32(w, dev->bar0 + NV_PRAMIN_BASE + win_off + i);
			i += 4;
		}
		if (i < chunk) {
			u32 w = 0;

			memcpy(&w, p + off + i, chunk - i);
			iowrite32(w, dev->bar0 + NV_PRAMIN_BASE + win_off + i);
		}
		off += chunk;
	}

	(void)ioread32(dev->bar0 + NV_PBUS_BAR0_WINDOW);
	tu102_pramin_restore_window(dev, orig_win);
	mutex_unlock(&dev->pramin_lock);
}

static void tu102_acr_vram_zero(struct tu102_dev *dev, u64 vram_addr, size_t len)
{
	size_t off = 0;
	u32 orig_win;

	mutex_lock(&dev->pramin_lock);
	orig_win = ioread32(dev->bar0 + NV_PBUS_BAR0_WINDOW);

	while (off < len) {
		u64 cur = vram_addr + off;
		u64 win_base = cur & ~0xffffULL;
		u32 win_off = (u32)(cur & 0xffffULL);
		size_t chunk = min_t(size_t, len - off, 0x10000U - win_off);
		size_t i;

		tu102_pramin_set_window(dev, win_base);
		for (i = 0; i < chunk; i += 4)
			iowrite32(0U, dev->bar0 + NV_PRAMIN_BASE + win_off + i);
		off += chunk;
	}

	(void)ioread32(dev->bar0 + NV_PBUS_BAR0_WINDOW);
	tu102_pramin_restore_window(dev, orig_win);
	mutex_unlock(&dev->pramin_lock);
}

static int tu102_flcn_wait_scrub(struct tu102_dev *dev, u32 base)
{
	unsigned long deadline = jiffies + msecs_to_jiffies(50);

	(void)tu102_flcn_rd32(dev, base, NV_FALCON_MAILBOX0);
	while (tu102_flcn_rd32(dev, base, NV_FALCON_DMACTL) & 0x6U) {
		if (time_after(jiffies, deadline)) {
			dev_err(&dev->pdev->dev,
				"falcon 0x%06x mem scrub timeout (DMACTL=0x%08x)\n",
				base, tu102_flcn_rd32(dev, base, NV_FALCON_DMACTL));
			return -ETIMEDOUT;
		}
		usleep_range(50, 100);
	}
	return 0;
}

static int tu102_flcn_reset(struct tu102_dev *dev, u32 base)
{
	u32 engctl = tu102_flcn_rd32(dev, base, NV_FALCON_ENGCTL);

	tu102_flcn_wr32(dev, base, NV_FALCON_ENGCTL, engctl | 0x1U);
	udelay(10);
	tu102_flcn_wr32(dev, base, NV_FALCON_ENGCTL, engctl & ~0x1U);

	return tu102_flcn_wait_scrub(dev, base);
}

static void tu102_flcn_imem_wr(struct tu102_dev *dev, u32 base, u32 imem_off,
			       const u8 *data, u32 len, bool sec)
{
	u32 pos = 0;

	if (!len)
		return;

	tu102_flcn_wr32(dev, base, NV_FALCON_IMEMC(0),
			(sec ? BIT(28) : 0U) | BIT(24) | (imem_off & 0xfffffffcU));

	while (pos < len) {
		u32 cur_off = imem_off + pos;
		u32 page_rem = 256U - (cur_off & 0xffU);
		u32 chunk = min(len - pos, page_rem);
		u32 i = 0;

		tu102_flcn_wr32(dev, base, NV_FALCON_IMEMT(0), cur_off >> 8);
		while (i + 4 <= chunk) {
			u32 w;

			memcpy(&w, data + pos + i, sizeof(w));
			tu102_flcn_wr32(dev, base, NV_FALCON_IMEMD(0), w);
			i += 4;
		}
		if (i < chunk) {
			u32 w = 0;

			memcpy(&w, data + pos + i, chunk - i);
			tu102_flcn_wr32(dev, base, NV_FALCON_IMEMD(0), w);
		}
		pos += chunk;
	}
}

static void tu102_flcn_dmem_wr(struct tu102_dev *dev, u32 base, u32 dmem_off,
			       const u8 *data, u32 len)
{
	u32 i = 0;

	if (!len)
		return;

	tu102_flcn_wr32(dev, base, NV_FALCON_DMEMC(0),
			BIT(24) | (dmem_off & 0xfffffffcU));

	while (i + 4 <= len) {
		u32 w;

		memcpy(&w, data + i, sizeof(w));
		tu102_flcn_wr32(dev, base, NV_FALCON_DMEMD(0), w);
		i += 4;
	}
	if (i < len) {
		u32 w = 0;

		memcpy(&w, data + i, len - i);
		tu102_flcn_wr32(dev, base, NV_FALCON_DMEMD(0), w);
	}
}

static void tu102_flcn_emem_rd(struct tu102_dev *dev, u32 base, u32 emem_off,
			       void *out, u32 len)
{
	u32 off = emem_off & 0x00ffffffU;
	u8 *dst = out;
	u32 i = 0;

	tu102_flcn_wr32(dev, base, NV_FALCON_EMEMC(0), BIT(25) | (off & ~3U));
	while (i + 4 <= len) {
		u32 w = tu102_flcn_rd32(dev, base, NV_FALCON_EMEMD(0));

		memcpy(dst + i, &w, sizeof(w));
		i += 4;
	}
	if (i < len) {
		u32 w = tu102_flcn_rd32(dev, base, NV_FALCON_EMEMD(0));

		memcpy(dst + i, &w, len - i);
	}
}

static void tu102_flcn_emem_wr(struct tu102_dev *dev, u32 base, u32 emem_off,
			       const void *in, u32 len)
{
	u32 off = emem_off & 0x00ffffffU;
	const u8 *src = in;
	u32 i = 0;

	tu102_flcn_wr32(dev, base, NV_FALCON_EMEMC(0), BIT(24) | (off & ~3U));
	while (i + 4 <= len) {
		u32 w;

		memcpy(&w, src + i, sizeof(w));
		tu102_flcn_wr32(dev, base, NV_FALCON_EMEMD(0), w);
		i += 4;
	}
	if (i < len) {
		u32 w = 0;

		memcpy(&w, src + i, len - i);
		tu102_flcn_wr32(dev, base, NV_FALCON_EMEMD(0), w);
	}
}

static void tu102_flcn_start_v1(struct tu102_dev *dev, u32 base)
{
	if (tu102_flcn_rd32(dev, base, NV_FALCON_CPUCTL) & 0x40U)
		tu102_flcn_wr32(dev, base, NV_FALCON_CPUCTL_ALIAS, 0x2U);
	else
		tu102_flcn_wr32(dev, base, NV_FALCON_CPUCTL, 0x2U);
}

static void tu102_acr_wpr_check(struct tu102_dev *dev, u64 *lo_out, u64 *hi_out)
{
	u32 lo_reg, hi_reg;

	iowrite32(2U, dev->bar0 + NV_PFB_PRI_MMU_WPR_INFO);
	lo_reg = ioread32(dev->bar0 + NV_PFB_PRI_MMU_WPR_INFO);
	*lo_out = (u64)(lo_reg & 0xffffff00U) << 8;

	iowrite32(3U, dev->bar0 + NV_PFB_PRI_MMU_WPR_INFO);
	hi_reg = ioread32(dev->bar0 + NV_PFB_PRI_MMU_WPR_INFO);
	*hi_out = ((u64)(hi_reg & 0xffffff00U) << 8) + 0x20000ULL;
}

static bool tu102_flcn_is_debug(struct tu102_dev *dev, u32 base)
{
	if (base == TU102_FALCON_SEC2_BASE)
		return !!(tu102_flcn_rd32(dev, base, 0x408U) & BIT(20));
	if (base == TU102_FALCON_PMU_BASE)
		return !!(tu102_flcn_rd32(dev, base, 0xc08U) & BIT(20));
	return false;
}

static int tu102_flcn_run_hs_fw(struct tu102_dev *dev, u32 base, const char *tag,
				const u8 *fw_data, size_t fw_size,
				bool patch_acr_desc, const struct tu102_acr_state *acr,
				u32 *mbox0_out, u32 *mbox1_out)
{
	const struct tu102_nvfw_bin_hdr *bin_hdr;
	const struct tu102_nvfw_hs_hdr *hs_hdr;
	const struct tu102_nvfw_hs_load_hdr *load_hdr;
	u32 patch_loc, patch_sig, sig_off, sig_sz;
	const u8 *data_base;
	u8 *dmem_buf;
	bool dbg_mode;
	unsigned long deadline;
	u32 cpuctl, mbox0, mbox1, sctl;
	int ret;

	if (fw_size < sizeof(*bin_hdr))
		return -EINVAL;
	bin_hdr = (const struct tu102_nvfw_bin_hdr *)fw_data;
	if (bin_hdr->bin_magic != TU102_NVFW_BIN_MAGIC_STD) {
		dev_err(&dev->pdev->dev, "%s: bad bin_magic 0x%08x\n",
			tag, bin_hdr->bin_magic);
		return -EINVAL;
	}
	if ((u64)bin_hdr->header_offset + sizeof(*hs_hdr) > fw_size ||
	    (u64)bin_hdr->data_offset + bin_hdr->data_size > fw_size) {
		dev_err(&dev->pdev->dev, "%s: truncated HS container\n", tag);
		return -EINVAL;
	}

	hs_hdr = (const struct tu102_nvfw_hs_hdr *)(fw_data + bin_hdr->header_offset);
	if ((u64)hs_hdr->patch_loc_offset + 4 > fw_size ||
	    (u64)hs_hdr->patch_sig_offset + 4 > fw_size ||
	    (u64)hs_hdr->hdr_offset + sizeof(*load_hdr) > fw_size) {
		dev_err(&dev->pdev->dev, "%s: invalid HS header offsets\n", tag);
		return -EINVAL;
	}

	patch_loc = *(const u32 *)(fw_data + hs_hdr->patch_loc_offset);
	patch_sig = *(const u32 *)(fw_data + hs_hdr->patch_sig_offset);
	load_hdr = (const struct tu102_nvfw_hs_load_hdr *)(fw_data + hs_hdr->hdr_offset);
	data_base = fw_data + bin_hdr->data_offset;

	if ((u64)load_hdr->non_sec_code_off + load_hdr->non_sec_code_size > bin_hdr->data_size ||
	    (u64)load_hdr->app_code_off + load_hdr->app_code_size > bin_hdr->data_size ||
	    (u64)load_hdr->data_dma_base + load_hdr->data_size > bin_hdr->data_size) {
		dev_err(&dev->pdev->dev, "%s: invalid HS section bounds\n", tag);
		return -EINVAL;
	}

	dbg_mode = tu102_flcn_is_debug(dev, base);
	sig_off = dbg_mode ? hs_hdr->sig_dbg_offset : hs_hdr->sig_prod_offset;
	sig_sz = dbg_mode ? hs_hdr->sig_dbg_size : hs_hdr->sig_prod_size;
	if ((u64)sig_off + sig_sz > fw_size || (u64)patch_sig >= sig_sz) {
		dev_err(&dev->pdev->dev, "%s: invalid signature bounds\n", tag);
		return -EINVAL;
	}

	dmem_buf = kmemdup(data_base + load_hdr->data_dma_base,
			   load_hdr->data_size, GFP_KERNEL);
	if (!dmem_buf)
		return -ENOMEM;

	if (patch_loc >= load_hdr->data_dma_base) {
		u32 dmem_patch = patch_loc - load_hdr->data_dma_base;
		u32 copy_sz = min_t(u32, sig_sz - patch_sig, 16U);

		if ((u64)dmem_patch + copy_sz > load_hdr->data_size) {
			kfree(dmem_buf);
			return -EINVAL;
		}
		memcpy(dmem_buf + dmem_patch, fw_data + sig_off + patch_sig, copy_sz);
	}

	if (patch_acr_desc) {
		if (load_hdr->data_size < 0x23cU) {
			kfree(dmem_buf);
			return -EINVAL;
		}
		*(u32 *)(dmem_buf + 0x210U) = 1U;			/* wpr_region_id */
		*(u32 *)(dmem_buf + 0x21cU) = 2U;			/* regions.no_regions */
		*(u32 *)(dmem_buf + 0x220U) = (u32)(acr->wpr_start >> 8);
		*(u32 *)(dmem_buf + 0x224U) = (u32)(acr->wpr_end >> 8);
		*(u32 *)(dmem_buf + 0x228U) = 1U;			/* region_id */
		*(u32 *)(dmem_buf + 0x22cU) = 0xfU;			/* read_mask */
		*(u32 *)(dmem_buf + 0x230U) = 0xcU;			/* write_mask */
		*(u32 *)(dmem_buf + 0x234U) = 2U;			/* client_mask */
		*(u32 *)(dmem_buf + 0x238U) = (u32)(acr->wpr_prev >> 8);
	}

	ret = tu102_flcn_reset(dev, base);
	if (ret) {
		kfree(dmem_buf);
		return ret;
	}

	tu102_flcn_wr32(dev, base, NV_FALCON_BOOT_0,
			ioread32(dev->bar0 + NV_PMC_BOOT_0));
	{
		u32 fbif_ctl = (base == TU102_FALCON_PMU_BASE) ?
			       0xe24U : NV_FALCON_FBIF_CTL;

		tu102_flcn_wr32(dev, base, fbif_ctl,
				tu102_flcn_rd32(dev, base, fbif_ctl) | 0x80U);
	}
	tu102_flcn_wr32(dev, base, NV_FALCON_DMACTL, 0U);

	tu102_flcn_imem_wr(dev, base, load_hdr->non_sec_code_off,
			   data_base + load_hdr->non_sec_code_off,
			   load_hdr->non_sec_code_size, false);
	tu102_flcn_imem_wr(dev, base, load_hdr->app_code_off,
			   data_base + load_hdr->app_code_off,
			   load_hdr->app_code_size, true);
	tu102_flcn_dmem_wr(dev, base, 0U, dmem_buf, load_hdr->data_size);
	kfree(dmem_buf);

	tu102_flcn_wr32(dev, base, NV_FALCON_MAILBOX0, 0xcafebeefU);
	tu102_flcn_wr32(dev, base, NV_FALCON_MAILBOX1, 0U);
	tu102_flcn_wr32(dev, base, NV_FALCON_BOOTVEC, load_hdr->non_sec_code_off);
	tu102_flcn_wr32(dev, base, NV_FALCON_CPUCTL, 0x2U);

	deadline = jiffies + msecs_to_jiffies(2000);
	while (!(tu102_flcn_rd32(dev, base, NV_FALCON_CPUCTL) & 0x10U)) {
		if (time_after(jiffies, deadline)) {
			cpuctl = tu102_flcn_rd32(dev, base, NV_FALCON_CPUCTL);
			mbox0 = tu102_flcn_rd32(dev, base, NV_FALCON_MAILBOX0);
			mbox1 = tu102_flcn_rd32(dev, base, NV_FALCON_MAILBOX1);
			sctl = tu102_flcn_rd32(dev, base, NV_FALCON_SCTL);
			dev_err(&dev->pdev->dev,
				"%s(0x%06x): HALT timeout (CPUCTL=0x%08x MBOX0=0x%08x MBOX1=0x%08x SCTL=0x%08x)\n",
				tag, base, cpuctl, mbox0, mbox1, sctl);
			if (mbox0_out)
				*mbox0_out = mbox0;
			if (mbox1_out)
				*mbox1_out = mbox1;
			return -ETIMEDOUT;
		}
		usleep_range(100, 200);
	}

	cpuctl = tu102_flcn_rd32(dev, base, NV_FALCON_CPUCTL);
	mbox0 = tu102_flcn_rd32(dev, base, NV_FALCON_MAILBOX0);
	mbox1 = tu102_flcn_rd32(dev, base, NV_FALCON_MAILBOX1);
	sctl = tu102_flcn_rd32(dev, base, NV_FALCON_SCTL);
	if (mbox0_out)
		*mbox0_out = mbox0;
	if (mbox1_out)
		*mbox1_out = mbox1;

	if (mbox0 != 0U) {
		dev_err(&dev->pdev->dev,
			"%s(0x%06x): FAILED (dbg=%d CPUCTL=0x%08x MBOX0=0x%08x MBOX1=0x%08x SCTL=0x%08x)\n",
			tag, base, dbg_mode, cpuctl, mbox0, mbox1, sctl);
		return -EIO;
	}

	dev_info(&dev->pdev->dev,
		 "%s(0x%06x): OK (dbg=%d CPUCTL=0x%08x MBOX0=0x%08x MBOX1=0x%08x SCTL=0x%08x)\n",
		 tag, base, dbg_mode, cpuctl, mbox0, mbox1, sctl);
	return 0;
}

struct tu102_lsf_image {
	u32 falcon_id;
	u32 flags;
	u32 bin_version;
	u32 ctx_dma;
	u32 argc;
	u32 argv;
	u32 bl_code_size;
	u32 bl_imem_offset;
	u32 app_size;
	u32 app_start_offset;
	u32 app_imem_entry;
	u32 app_resident_code_offset;
	u32 app_resident_code_size;
	u32 app_resident_data_offset;
	u32 app_resident_data_size;
	u32 ucode_size;
	u32 data_size;
	u8 sig[0xc0];
	u8 *img;
	u32 img_size;
	u32 off_lsb;
	u32 off_img;
	u32 off_bld;
	u32 bl_data_size;
};

static int tu102_acr_load_gr_lsf(struct tu102_dev *dev, const char *prefix,
				 u32 falcon_id, u32 flags,
				 struct tu102_lsf_image *lsf)
{
	char path[96];
	const struct firmware *bl_fw = NULL, *inst_fw = NULL;
	const struct firmware *data_fw = NULL, *sig_fw = NULL;
	const struct tu102_nvfw_bin_hdr *bin_hdr;
	const struct tu102_nvfw_bl_desc *bl_desc;
	u32 inst_aligned, data_aligned;
	int ret = -EINVAL;

	memset(lsf, 0, sizeof(*lsf));
	lsf->falcon_id = falcon_id;
	lsf->flags = flags;

	snprintf(path, sizeof(path), "nvidia/tu102/gr/%s_bl.bin", prefix);
	ret = request_firmware(&bl_fw, path, &dev->pdev->dev);
	if (ret) {
		dev_err(&dev->pdev->dev, "ACR: missing firmware %s (%d)\n", path, ret);
		goto out;
	}
	snprintf(path, sizeof(path), "nvidia/tu102/gr/%s_inst.bin", prefix);
	ret = request_firmware(&inst_fw, path, &dev->pdev->dev);
	if (ret) {
		dev_err(&dev->pdev->dev, "ACR: missing firmware %s (%d)\n", path, ret);
		goto out;
	}
	snprintf(path, sizeof(path), "nvidia/tu102/gr/%s_data.bin", prefix);
	ret = request_firmware(&data_fw, path, &dev->pdev->dev);
	if (ret) {
		dev_err(&dev->pdev->dev, "ACR: missing firmware %s (%d)\n", path, ret);
		goto out;
	}
	snprintf(path, sizeof(path), "nvidia/tu102/gr/%s_sig.bin", prefix);
	ret = request_firmware(&sig_fw, path, &dev->pdev->dev);
	if (ret) {
		dev_err(&dev->pdev->dev, "ACR: missing firmware %s (%d)\n", path, ret);
		goto out;
	}

	if (bl_fw->size < sizeof(*bin_hdr) || sig_fw->size != sizeof(lsf->sig)) {
		ret = -EINVAL;
		goto out;
	}

	bin_hdr = (const struct tu102_nvfw_bin_hdr *)bl_fw->data;
	if ((u64)bin_hdr->header_offset + sizeof(*bl_desc) > bl_fw->size ||
	    (u64)bin_hdr->data_offset + bin_hdr->data_size > bl_fw->size) {
		ret = -EINVAL;
		goto out;
	}
	bl_desc = (const struct tu102_nvfw_bl_desc *)(bl_fw->data + bin_hdr->header_offset);

	lsf->bl_code_size = ALIGN(bl_desc->code_size, 256U);
	lsf->bl_imem_offset = bl_desc->start_tag << 8;
	lsf->app_start_offset = lsf->bl_code_size;
	inst_aligned = ALIGN((u32)inst_fw->size, 256U);
	data_aligned = ALIGN((u32)data_fw->size, 256U);
	lsf->app_resident_code_offset = 0U;
	lsf->app_resident_code_size = inst_aligned;
	lsf->app_resident_data_offset = inst_aligned;
	lsf->app_resident_data_size = data_aligned;
	lsf->app_size = inst_aligned + data_aligned;
	lsf->img_size = lsf->bl_code_size + lsf->app_size;
	lsf->ucode_size = ALIGN(lsf->app_resident_data_offset, 256U) + lsf->bl_code_size;
	lsf->data_size = lsf->app_size - ALIGN(lsf->app_resident_data_offset, 256U);

	if ((u64)bin_hdr->data_offset + lsf->bl_code_size > bl_fw->size) {
		ret = -EINVAL;
		goto out;
	}

	lsf->img = vzalloc(lsf->img_size);
	if (!lsf->img) {
		ret = -ENOMEM;
		goto out;
	}

	memcpy(lsf->img, bl_fw->data + bin_hdr->data_offset, lsf->bl_code_size);
	memcpy(lsf->img + lsf->app_start_offset, inst_fw->data, inst_fw->size);
	memcpy(lsf->img + lsf->app_start_offset + lsf->app_resident_data_offset,
	       data_fw->data, data_fw->size);
	memcpy(lsf->sig, sig_fw->data, sizeof(lsf->sig));
	lsf->bin_version = *(const u32 *)(lsf->sig + 0x50U);
	ret = 0;

out:
	release_firmware(sig_fw);
	release_firmware(data_fw);
	release_firmware(inst_fw);
	release_firmware(bl_fw);
	return ret;
}

static int tu102_acr_load_sec2_lsf(struct tu102_dev *dev,
				   struct tu102_lsf_image *lsf)
{
	const struct firmware *desc_fw = NULL, *img_fw = NULL, *sig_fw = NULL;
	const u8 *d;
	u32 app_data_off_aligned;
	int ret = -EINVAL;

	memset(lsf, 0, sizeof(*lsf));
	lsf->falcon_id = TU102_ACR_LSF_SEC2;
	lsf->ctx_dma = 6U;
	lsf->argc = 1U;
	lsf->argv = TU102_SEC2_EMEM_OFFSET;

	ret = request_firmware(&desc_fw, "nvidia/tu102/sec2/desc.bin", &dev->pdev->dev);
	if (ret) {
		dev_err(&dev->pdev->dev, "ACR: missing sec2/desc.bin (%d)\n", ret);
		goto out;
	}
	ret = request_firmware(&img_fw, "nvidia/tu102/sec2/image.bin", &dev->pdev->dev);
	if (ret) {
		dev_err(&dev->pdev->dev, "ACR: missing sec2/image.bin (%d)\n", ret);
		goto out;
	}
	ret = request_firmware(&sig_fw, "nvidia/tu102/sec2/sig.bin", &dev->pdev->dev);
	if (ret) {
		dev_err(&dev->pdev->dev, "ACR: missing sec2/sig.bin (%d)\n", ret);
		goto out;
	}

	if (desc_fw->size < 0x84U || sig_fw->size != sizeof(lsf->sig)) {
		ret = -EINVAL;
		goto out;
	}

	/* Parse nvfw_ls_desc_v1 offsets (+0x54..+0x80) */
	d = desc_fw->data;
	lsf->bl_code_size = ALIGN(*(const u32 *)(d + 0x54U), 256U);
	lsf->bl_imem_offset = *(const u32 *)(d + 0x58U);
	lsf->app_start_offset = *(const u32 *)(d + 0x60U);
	lsf->app_size = ALIGN(*(const u32 *)(d + 0x64U), 256U);
	lsf->app_imem_entry = *(const u32 *)(d + 0x6cU);
	lsf->app_resident_code_offset = *(const u32 *)(d + 0x74U);
	lsf->app_resident_code_size = *(const u32 *)(d + 0x78U);
	lsf->app_resident_data_offset = *(const u32 *)(d + 0x7cU);
	lsf->app_resident_data_size = *(const u32 *)(d + 0x80U);

	app_data_off_aligned = ALIGN(lsf->app_resident_data_offset, 256U);
	lsf->ucode_size = app_data_off_aligned + lsf->bl_code_size;
	lsf->data_size = lsf->app_size - app_data_off_aligned;
	lsf->img_size = ALIGN((u32)img_fw->size, 256U);

	lsf->img = vzalloc(lsf->img_size);
	if (!lsf->img) {
		ret = -ENOMEM;
		goto out;
	}
	memcpy(lsf->img, img_fw->data, img_fw->size);
	memcpy(lsf->sig, sig_fw->data, sizeof(lsf->sig));
	lsf->bin_version = *(const u32 *)(lsf->sig + 0x50U);
	ret = 0;

out:
	release_firmware(sig_fw);
	release_firmware(img_fw);
	release_firmware(desc_fw);
	return ret;
}

static void tu102_acr_free_lsf(struct tu102_lsf_image *lsf)
{
	if (lsf->img) {
		vfree(lsf->img);
		lsf->img = NULL;
	}
}

static int tu102_acr_build_wpr(struct tu102_dev *dev, struct tu102_acr_state *acr)
{
	struct tu102_lsf_image lsfs[3];
	u32 wpr_offset = 0x300U;
	u64 half_size, total_size;
	u8 *shadow = NULL;
	u32 i;
	int ret;

	BUILD_BUG_ON(sizeof(struct tu102_wpr_hdr_v1) != 0x18);
	BUILD_BUG_ON(sizeof(struct tu102_lsb_hdr_v1) != 0xf0);
	BUILD_BUG_ON(sizeof(struct tu102_bl_dmem_desc_v2) != 0x54);

	memset(lsfs, 0, sizeof(lsfs));

	ret = tu102_acr_load_gr_lsf(dev, "fecs", TU102_ACR_LSF_FECS, 0U, &lsfs[0]);
	if (ret)
		goto out;
	ret = tu102_acr_load_gr_lsf(dev, "gpccs", TU102_ACR_LSF_GPCCS,
				    TU102_ACR_LSF_FLAG_FORCE_PRIV, &lsfs[1]);
	if (ret)
		goto out;
	ret = tu102_acr_load_sec2_lsf(dev, &lsfs[2]);
	if (ret)
		goto out;

	/* gp102_acr_wpr_layout */
	for (i = 0; i < ARRAY_SIZE(lsfs); i++) {
		lsfs[i].off_lsb = wpr_offset;
		lsfs[i].off_img = ALIGN(wpr_offset + (u32)sizeof(struct tu102_lsb_hdr_v1),
					0x1000U);
		lsfs[i].off_bld = ALIGN(lsfs[i].off_img + lsfs[i].img_size, 0x100U);
		lsfs[i].bl_data_size = ALIGN((u32)sizeof(struct tu102_bl_dmem_desc_v2),
					     0x100U);
		wpr_offset = lsfs[i].off_bld + lsfs[i].bl_data_size;
	}

	/* gp102_acr_wpr_alloc: total = ALIGN(wpr_offset * 2, 512 KiB) */
	total_size = ALIGN((u64)wpr_offset * 2ULL, SZ_512K);
	half_size = total_size >> 1;
	if (TU102_ACR_WPR_BASE + total_size > TU102_CE_CTX_VRAM_ADDR ||
	    wpr_offset > half_size) {
		dev_err(&dev->pdev->dev,
			"ACR: WPR size 0x%llx exceeds reserved window\n",
			total_size);
		ret = -ENOSPC;
		goto out;
	}

	acr->wpr_prev = TU102_ACR_WPR_BASE;
	acr->wpr_start = TU102_ACR_WPR_BASE + half_size;
	acr->wpr_end = TU102_ACR_WPR_BASE + total_size;
	acr->wpr_size = half_size;

	shadow = vzalloc(half_size);
	if (!shadow) {
		ret = -ENOMEM;
		goto out;
	}

	/* Terminate empty legacy header at +0x200 and populate WPR v1 headers at +0 */
	*(u32 *)(shadow + 0x200U) = 0xffffffffU;
	for (i = 0; i < ARRAY_SIZE(lsfs); i++) {
		struct tu102_wpr_hdr_v1 *wh =
			(struct tu102_wpr_hdr_v1 *)(shadow + i * sizeof(*wh));
		struct tu102_lsb_hdr_v1 *lsb =
			(struct tu102_lsb_hdr_v1 *)(shadow + lsfs[i].off_lsb);
		struct tu102_bl_dmem_desc_v2 *bld =
			(struct tu102_bl_dmem_desc_v2 *)(shadow + lsfs[i].off_bld);
		u64 img_abs = acr->wpr_start + lsfs[i].off_img + lsfs[i].app_start_offset;

		wh->falcon_id = lsfs[i].falcon_id;
		wh->lsb_offset = lsfs[i].off_lsb;
		wh->bootstrap_owner = 1U;
		wh->lazy_bootstrap = 1U;
		wh->bin_version = lsfs[i].bin_version;
		wh->status = 1U;

		memcpy(lsb->signature, lsfs[i].sig, sizeof(lsb->signature));
		lsb->ucode_off = lsfs[i].off_img;
		lsb->ucode_size = lsfs[i].ucode_size;
		lsb->data_size = lsfs[i].data_size;
		lsb->bl_code_size = lsfs[i].bl_code_size;
		lsb->bl_imem_off = lsfs[i].bl_imem_offset;
		lsb->bl_data_off = lsfs[i].off_bld;
		lsb->bl_data_size = lsfs[i].bl_data_size;
		lsb->app_code_off = lsfs[i].app_start_offset +
				    lsfs[i].app_resident_code_offset;
		lsb->app_code_size = lsfs[i].app_resident_code_size;
		lsb->app_data_off = lsfs[i].app_start_offset +
				    lsfs[i].app_resident_data_offset;
		lsb->app_data_size = lsfs[i].app_resident_data_size;
		lsb->flags = lsfs[i].flags;

		memcpy(shadow + lsfs[i].off_img, lsfs[i].img, lsfs[i].img_size);

		bld->ctx_dma = lsfs[i].ctx_dma;
		bld->code_dma_base = img_abs +
			(lsfs[i].falcon_id == TU102_ACR_LSF_SEC2 ?
			 0U : lsfs[i].app_resident_code_offset);
		bld->non_sec_code_off = lsfs[i].app_resident_code_offset;
		bld->non_sec_code_size = lsfs[i].app_resident_code_size;
		bld->code_entry_point = lsfs[i].app_imem_entry;
		bld->data_dma_base = img_abs + lsfs[i].app_resident_data_offset;
		bld->data_size = lsfs[i].app_resident_data_size;
		bld->argc = lsfs[i].argc;
		bld->argv = lsfs[i].argv;
	}
	*(u32 *)(shadow + ARRAY_SIZE(lsfs) * sizeof(struct tu102_wpr_hdr_v1)) =
		0xffffffffU;

	tu102_acr_vram_write(dev, acr->wpr_prev, shadow, half_size);
	tu102_acr_vram_zero(dev, acr->wpr_start, half_size);
	ret = tu102_bar1_fb_flush(dev);

	dev_info(&dev->pdev->dev,
		 "ACR WPR2 shadow built: prev=0x%llx start=0x%llx end=0x%llx used=0x%x/0x%llx\n",
		 acr->wpr_prev, acr->wpr_start, acr->wpr_end, wpr_offset, half_size);

out:
	vfree(shadow);
	for (i = 0; i < ARRAY_SIZE(lsfs); i++)
		tu102_acr_free_lsf(&lsfs[i]);
	return ret;
}

struct tu102_sec2_init_q {
	u32 offset;
	u16 size;
	u8 index;
	u8 id;
} __packed;

struct tu102_sec2_init_msg {
	u8 unit_id;
	u8 size;
	u8 ctrl_flags;
	u8 seq_id;
	u8 msg_type;
	u8 pad[3];
	struct tu102_sec2_init_q q[3];
} __packed;

struct tu102_sec2_acr_cmd {
	u8 unit_id;
	u8 size;
	u8 ctrl_flags;
	u8 seq_id;
	u8 cmd_type;
	u8 flags;
	u8 pad[2];
	u32 reserved;
	u32 falcon_id;
} __packed;

struct tu102_sec2_acr_msg {
	u8 unit_id;
	u8 size;
	u8 ctrl_flags;
	u8 seq_id;
	u8 msg_type;
	u8 pad[3];
	u32 error_code;
	u32 falcon_id;
} __packed;

static int tu102_acr_sec2_bootstrap_gr(struct tu102_dev *dev,
				       struct tu102_acr_state *acr)
{
	struct tu102_sec2_init_msg init_msg;
	u32 cmdq_off = 0, cmdq_sz = 0, msgq_off = 0, msgq_sz = 0;
	u8 cmdq_idx = 0, msgq_idx = 0;
	bool has_cmdq = false, has_msgq = false;
	u32 sec2_sctl, head, tail;
	unsigned long deadline;
	static const u32 targets[2] = { TU102_ACR_LSF_FECS, TU102_ACR_LSF_GPCCS };
	u8 seq = 1U;
	int i;

	sec2_sctl = tu102_flcn_rd32(dev, TU102_FALCON_SEC2_BASE, NV_FALCON_SCTL);
	acr->sec2_sctl = sec2_sctl;
	if (!(sec2_sctl & BIT(0))) {
		dev_err(&dev->pdev->dev,
			"SEC2 not in LSMODE after ASB (SCTL=0x%08x CPUCTL=0x%08x)\n",
			sec2_sctl,
			tu102_flcn_rd32(dev, TU102_FALCON_SEC2_BASE, NV_FALCON_CPUCTL));
		return -EIO;
	}

	/* Disable SEC2 IRQ forwarding and start SEC2 RTOS */
	tu102_flcn_wr32(dev, TU102_FALCON_SEC2_BASE, NV_FALCON_IRQMCLR, 0xffffffffU);
	tu102_flcn_start_v1(dev, TU102_FALCON_SEC2_BASE);

	deadline = jiffies + msecs_to_jiffies(2000);
	for (;;) {
		head = tu102_flcn_rd32(dev, TU102_FALCON_SEC2_BASE, NV_FALCON_MSGQ_HEAD(0));
		tail = tu102_flcn_rd32(dev, TU102_FALCON_SEC2_BASE, NV_FALCON_MSGQ_TAIL(0));
		if (head != tail)
			break;
		if (time_after(jiffies, deadline)) {
			dev_err(&dev->pdev->dev,
				"SEC2 RTOS INIT msg timeout (SCTL=0x%08x CPUCTL=0x%08x MBOX0=0x%08x)\n",
				tu102_flcn_rd32(dev, TU102_FALCON_SEC2_BASE, NV_FALCON_SCTL),
				tu102_flcn_rd32(dev, TU102_FALCON_SEC2_BASE, NV_FALCON_CPUCTL),
				tu102_flcn_rd32(dev, TU102_FALCON_SEC2_BASE, NV_FALCON_MAILBOX0));
			return -ETIMEDOUT;
		}
		usleep_range(100, 200);
	}

	memset(&init_msg, 0, sizeof(init_msg));
	tu102_flcn_emem_rd(dev, TU102_FALCON_SEC2_BASE, tail, &init_msg, sizeof(init_msg));
	tu102_flcn_wr32(dev, TU102_FALCON_SEC2_BASE, NV_FALCON_MSGQ_TAIL(0), head);

	if (init_msg.unit_id != TU102_SEC2_UNIT_INIT || init_msg.msg_type != 0U) {
		dev_err(&dev->pdev->dev,
			"SEC2 INIT msg unexpected (unit=%u size=%u type=%u)\n",
			init_msg.unit_id, init_msg.size, init_msg.msg_type);
		return -EIO;
	}

	for (i = 0; i < 3; i++) {
		if (init_msg.q[i].id == 0U && !has_cmdq) {
			cmdq_off = init_msg.q[i].offset;
			cmdq_sz = init_msg.q[i].size;
			cmdq_idx = init_msg.q[i].index;
			has_cmdq = true;
		} else if (init_msg.q[i].id == 1U && !has_msgq) {
			msgq_off = init_msg.q[i].offset;
			msgq_sz = init_msg.q[i].size;
			msgq_idx = init_msg.q[i].index;
			has_msgq = true;
		}
	}

	if (!has_cmdq || !has_msgq || cmdq_sz < 32U || !msgq_sz) {
		dev_err(&dev->pdev->dev,
			"SEC2 INIT invalid queues (cmdq=%d@0x%x/%u idx=%u msgq=%d@0x%x/%u idx=%u)\n",
			has_cmdq, cmdq_off, cmdq_sz, cmdq_idx,
			has_msgq, msgq_off, msgq_sz, msgq_idx);
		return -EIO;
	}

	dev_info(&dev->pdev->dev,
		 "SEC2 RTOS INIT OK (SCTL=0x%08x cmdq[%u]=0x%x/%u msgq[%u]=0x%x/%u)\n",
		 sec2_sctl, cmdq_idx, cmdq_off, cmdq_sz, msgq_idx, msgq_off, msgq_sz);

	for (i = 0; i < ARRAY_SIZE(targets); i++) {
		struct tu102_sec2_acr_cmd cmd;
		struct tu102_sec2_acr_msg msg;
		u32 chead, mhead, mtail;

		memset(&cmd, 0, sizeof(cmd));
		cmd.unit_id = TU102_SEC2_UNIT_ACR;
		cmd.size = sizeof(cmd);
		cmd.ctrl_flags = 0x03U;	/* STATUS | INTR */
		cmd.seq_id = seq++;
		cmd.cmd_type = 0U;	/* BOOTSTRAP_FALCON */
		cmd.falcon_id = targets[i];

		chead = tu102_flcn_rd32(dev, TU102_FALCON_SEC2_BASE,
					NV_FALCON_CMDQ_HEAD(cmdq_idx));
		if (chead < cmdq_off || chead + sizeof(cmd) > cmdq_off + cmdq_sz)
			chead = cmdq_off;

		tu102_flcn_emem_wr(dev, TU102_FALCON_SEC2_BASE, chead, &cmd, sizeof(cmd));
		tu102_flcn_wr32(dev, TU102_FALCON_SEC2_BASE,
				NV_FALCON_CMDQ_HEAD(cmdq_idx), chead + sizeof(cmd));

		deadline = jiffies + msecs_to_jiffies(2000);
		for (;;) {
			mhead = tu102_flcn_rd32(dev, TU102_FALCON_SEC2_BASE,
						NV_FALCON_MSGQ_HEAD(msgq_idx));
			mtail = tu102_flcn_rd32(dev, TU102_FALCON_SEC2_BASE,
						NV_FALCON_MSGQ_TAIL(msgq_idx));
			if (mhead != mtail)
				break;
			if (time_after(jiffies, deadline)) {
				dev_err(&dev->pdev->dev,
					"SEC2 ACR bootstrap timeout for falcon %u\n",
					targets[i]);
				return -ETIMEDOUT;
			}
			usleep_range(100, 200);
		}

		memset(&msg, 0, sizeof(msg));
		tu102_flcn_emem_rd(dev, TU102_FALCON_SEC2_BASE, mtail, &msg, sizeof(msg));
		tu102_flcn_wr32(dev, TU102_FALCON_SEC2_BASE,
				NV_FALCON_MSGQ_TAIL(msgq_idx), mhead);

		if (msg.error_code != 0U || msg.falcon_id != targets[i]) {
			dev_err(&dev->pdev->dev,
				"SEC2 ACR bootstrap falcon %u FAILED (err=0x%x reply_id=%u)\n",
				targets[i], msg.error_code, msg.falcon_id);
			return -EIO;
		}
	}

	acr->fecs_sctl = tu102_flcn_rd32(dev, TU102_FALCON_FECS_BASE, NV_FALCON_SCTL);
	acr->gpccs_sctl = tu102_flcn_rd32(dev, TU102_FALCON_GPCCS_BASE, NV_FALCON_SCTL);
	if (!(acr->fecs_sctl & BIT(0)) || !(acr->gpccs_sctl & BIT(0))) {
		dev_err(&dev->pdev->dev,
			"GR Falcons not in LSMODE (FECS SCTL=0x%08x GPCCS SCTL=0x%08x)\n",
			acr->fecs_sctl, acr->gpccs_sctl);
		return -EIO;
	}

	dev_info(&dev->pdev->dev,
		 "SEC2 ACR bootstrapped GR Falcons: FECS SCTL=0x%08x GPCCS SCTL=0x%08x\n",
		 acr->fecs_sctl, acr->gpccs_sctl);
	return 0;
}

static int tu102_acr_start_gr_falcons(struct tu102_dev *dev,
				      struct tu102_acr_state *acr)
{
	unsigned long deadline;
	u32 pmc, mb0;

	if (dev->gr_found) {
		pmc = ioread32(dev->bar0 + NV_PMC_ENABLE);
		if (!(pmc & BIT(dev->gr_reset_id))) {
			iowrite32(pmc | BIT(dev->gr_reset_id),
				  dev->bar0 + NV_PMC_ENABLE);
			(void)ioread32(dev->bar0 + NV_PMC_ENABLE);
			udelay(10);
		}
	}

	iowrite32(0U, dev->bar0 + NV_PGRAPH_PRI_FECS_CTXSW_MB(0));
	tu102_flcn_wr32(dev, TU102_FALCON_GPCCS_BASE, NV_FALCON_DMACTL, 0U);
	tu102_flcn_wr32(dev, TU102_FALCON_FECS_BASE, NV_FALCON_DMACTL, 0U);

	tu102_flcn_start_v1(dev, TU102_FALCON_GPCCS_BASE);
	tu102_flcn_start_v1(dev, TU102_FALCON_FECS_BASE);

	deadline = jiffies + msecs_to_jiffies(2000);
	for (;;) {
		mb0 = ioread32(dev->bar0 + NV_PGRAPH_PRI_FECS_CTXSW_MB(0));
		if (mb0 & 0x1U)
			break;
		if (time_after(jiffies, deadline)) {
			dev_err(&dev->pdev->dev,
				"FECS ctxctl startup timeout (MB0=0x%08x FECS_CPUCTL=0x%08x GPCCS_CPUCTL=0x%08x)\n",
				mb0,
				tu102_flcn_rd32(dev, TU102_FALCON_FECS_BASE, NV_FALCON_CPUCTL),
				tu102_flcn_rd32(dev, TU102_FALCON_GPCCS_BASE, NV_FALCON_CPUCTL));
			return -ETIMEDOUT;
		}
		usleep_range(100, 200);
	}

	/* Set FECS watchdog timeout, then query Golden Context size (method 0x10) */
	iowrite32(0U, dev->bar0 + NV_PGRAPH_PRI_FECS_CTXSW_MB(0));
	iowrite32(0x7fffffffU, dev->bar0 + NV_PGRAPH_PRI_FECS_METHOD_DATA);
	iowrite32(0x21U, dev->bar0 + NV_PGRAPH_PRI_FECS_METHOD_PUSH);

	iowrite32(0U, dev->bar0 + NV_PGRAPH_PRI_FECS_CTXSW_MB(0));
	iowrite32(0U, dev->bar0 + NV_PGRAPH_PRI_FECS_METHOD_DATA);
	iowrite32(0x10U, dev->bar0 + NV_PGRAPH_PRI_FECS_METHOD_PUSH);

	deadline = jiffies + msecs_to_jiffies(2000);
	for (;;) {
		mb0 = ioread32(dev->bar0 + NV_PGRAPH_PRI_FECS_CTXSW_MB(0));
		if (mb0 != 0U)
			break;
		if (time_after(jiffies, deadline)) {
			dev_err(&dev->pdev->dev,
				"FECS ctx_size query timeout (CPUCTL=0x%08x)\n",
				tu102_flcn_rd32(dev, TU102_FALCON_FECS_BASE, NV_FALCON_CPUCTL));
			return -ETIMEDOUT;
		}
		usleep_range(50, 100);
	}

	acr->fecs_ctx_size = mb0;
	acr->fecs_ready = true;
	dev_info(&dev->pdev->dev,
		 "FECS/GPCCS running in LS mode: FECS_CTXSW_MB0=PASS ctx_size=0x%x (%u bytes)\n",
		 acr->fecs_ctx_size, acr->fecs_ctx_size);
	return 0;
}

static int tu102_acr_boot(struct tu102_dev *dev)
{
	struct tu102_acr_state *acr = &dev->acr;
	const struct firmware *ahesasc_fw = NULL, *asb_fw = NULL, *unload_fw = NULL;
	u64 wpr_lo = 0, wpr_hi = 0;
	u32 pmc_before, pmc_after, mbox1 = 0;
	int ret;

	memset(acr, 0, sizeof(*acr));

	/* Bring PMU and all engines out of reset (matching nv50_mc_init) */
	pmc_before = ioread32(dev->bar0 + NV_PMC_ENABLE);
	iowrite32(0xffffffffU, dev->bar0 + NV_PMC_ENABLE);
	pmc_after = ioread32(dev->bar0 + NV_PMC_ENABLE);
	udelay(20);
	dev_info(&dev->pdev->dev, "ACR: NV_PMC_ENABLE 0x%08x -> 0x%08x\n",
		 pmc_before, pmc_after);

	ret = request_firmware(&unload_fw, "nvidia/tu102/acr/ucode_unload.bin",
			       &dev->pdev->dev);
	if (ret == 0) {
		acr->unload_fw_buf = kmemdup(unload_fw->data, unload_fw->size,
					     GFP_KERNEL);
		if (acr->unload_fw_buf)
			acr->unload_fw_size = unload_fw->size;
		release_firmware(unload_fw);
	} else {
		dev_warn(&dev->pdev->dev,
			 "ACR: ucode_unload.bin not found (%d); WPR unload disabled\n",
			 ret);
	}

	tu102_acr_wpr_check(dev, &wpr_lo, &wpr_hi);
	if (wpr_lo < wpr_hi) {
		u32 pre_m0 = 0;

		dev_warn(&dev->pdev->dev,
			 "ACR: stale WPR2 already locked [0x%llx, 0x%llx), running pre-unload on PMU\n",
			 wpr_lo, wpr_hi);
		if (acr->unload_fw_buf) {
			ret = tu102_flcn_run_hs_fw(dev, TU102_FALCON_PMU_BASE,
						   "ACR PRE-UNLOAD",
						   acr->unload_fw_buf,
						   acr->unload_fw_size,
						   false, acr, &pre_m0, &mbox1);
			if (ret) {
				dev_err(&dev->pdev->dev,
					"ACR pre-unload failed: %d (MBOX0=0x%08x)\n",
					ret, pre_m0);
				goto out;
			}
			tu102_acr_wpr_check(dev, &wpr_lo, &wpr_hi);
			dev_info(&dev->pdev->dev,
				 "ACR: post pre-unload WPR check [0x%llx, 0x%llx)\n",
				 wpr_lo, wpr_hi);
		}
	}

	ret = tu102_acr_build_wpr(dev, acr);
	if (ret)
		goto out;

	ret = request_firmware(&ahesasc_fw, "nvidia/tu102/acr/ucode_ahesasc.bin",
			       &dev->pdev->dev);
	if (ret) {
		dev_err(&dev->pdev->dev, "ACR: missing ucode_ahesasc.bin (%d)\n", ret);
		goto out;
	}
	ret = request_firmware(&asb_fw, "nvidia/tu102/acr/ucode_asb.bin",
			       &dev->pdev->dev);
	if (ret) {
		dev_err(&dev->pdev->dev, "ACR: missing ucode_asb.bin (%d)\n", ret);
		goto out;
	}

	ret = tu102_flcn_run_hs_fw(dev, TU102_FALCON_SEC2_BASE, "ACR AHESASC",
				   ahesasc_fw->data, ahesasc_fw->size,
				   true, acr, &acr->ahesasc_mbox0, &mbox1);
	if (ret)
		goto out;

	tu102_acr_wpr_check(dev, &wpr_lo, &wpr_hi);
	if (wpr_lo != acr->wpr_start || wpr_hi != acr->wpr_end) {
		dev_err(&dev->pdev->dev,
			"ACR WPR check mismatch: got [0x%llx, 0x%llx) expected [0x%llx, 0x%llx)\n",
			wpr_lo, wpr_hi, acr->wpr_start, acr->wpr_end);
		ret = -EIO;
		goto out;
	}
	dev_info(&dev->pdev->dev, "ACR WPR check VERIFIED: [0x%llx, 0x%llx)\n",
		 wpr_lo, wpr_hi);

	ret = tu102_flcn_run_hs_fw(dev, TU102_FALCON_GSP_BASE, "ACR ASB",
				   asb_fw->data, asb_fw->size,
				   false, acr, &acr->asb_mbox0, &mbox1);
	if (ret)
		goto out;

	acr->acr_ready = true;
	ret = 0;

out:
	release_firmware(asb_fw);
	release_firmware(ahesasc_fw);
	if (!acr->acr_ready) {
		kfree(acr->unload_fw_buf);
		acr->unload_fw_buf = NULL;
		acr->unload_fw_size = 0;
	}
	return ret;
}

static int tu102_acr_boot_gr_falcons(struct tu102_dev *dev)
{
	struct tu102_acr_state *acr = &dev->acr;
	int ret;

	if (!acr->acr_ready)
		return -ENODEV;

	ret = tu102_acr_sec2_bootstrap_gr(dev, acr);
	if (ret)
		return ret;

	return tu102_acr_start_gr_falcons(dev, acr);
}

static void tu102_acr_unload(struct tu102_dev *dev)
{
	struct tu102_acr_state *acr = &dev->acr;
	u64 wpr_lo = 0, wpr_hi = 0;
	u32 mbox0 = 0, mbox1 = 0;
	u32 pmc;
	int ret;

	if (acr->acr_ready && acr->unload_fw_buf) {
		/*
		 * Quiesce the LS falcons that execute out of WPR2 before the HS
		 * unload ucode tears it down (nouveau: engine fini precedes ACR fini).
		 *   SEC2 RTOS: falcon engine reset (ENGCTL)
		 *   FECS/GPCCS: PGRAPH reset through NV_PMC_ENABLE bit 12
		 */
		(void)tu102_flcn_reset(dev, TU102_FALCON_SEC2_BASE);
		pmc = ioread32(dev->bar0 + NV_PMC_ENABLE);
		iowrite32(pmc & ~BIT(12), dev->bar0 + NV_PMC_ENABLE);
		(void)ioread32(dev->bar0 + NV_PMC_ENABLE);
		udelay(20);

		/* Nouveau gp108_acr_hsfw_0 executes unload without flcn_acr_desc patching */
		ret = tu102_flcn_run_hs_fw(dev, TU102_FALCON_PMU_BASE,
					   "ACR UNLOAD", acr->unload_fw_buf,
					   acr->unload_fw_size, false, acr,
					   &mbox0, &mbox1);
		tu102_acr_wpr_check(dev, &wpr_lo, &wpr_hi);
		if (wpr_lo >= wpr_hi)
			dev_info(&dev->pdev->dev,
				 "ACR unload: WPR2 released (ret=%d MBOX0=0x%08x)\n",
				 ret, mbox0);
		else
			dev_warn(&dev->pdev->dev,
				 "ACR unload: WPR2 still locked [0x%llx, 0x%llx) (ret=%d MBOX0=0x%08x); PCI reset required before nvidia.ko\n",
				 wpr_lo, wpr_hi, ret, mbox0);
	}
	kfree(acr->unload_fw_buf);
	acr->unload_fw_buf = NULL;
	acr->unload_fw_size = 0;
	acr->acr_ready = false;
	acr->fecs_ready = false;
}
