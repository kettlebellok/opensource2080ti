// SPDX-License-Identifier: GPL-2.0
/*
 * TU102 GSP-RM 535.113.01 Boot & Clean Unload (Phase G1)
 *
 * Implements the Linux v6.12 Nouveau r535 GSP-RM bring-up sequence for TU102:
 *   1. Shadow & parse VBIOS from PROM (`NV_PROM_BASE` + `BIT` `'p'` -> `0x85` FWSEC)
 *   2. Compute Top-of-VRAM WPR2 layout (FRTS, bootloader, ELF, heap, WprMeta, non-WPR heap)
 *   3. Execute `fwsec-frts` (`0x15`) on GSP Falcon (`0x110000`) to lock FRTS region in WPR2
 *   4. Build 3-level Radix3 page tables for `.fwimage`, allocate LibOS/logs/RMARGS/SHM queues
 *   5. Pre-enqueue `GSP_SET_SYSTEM_INFO` + `SET_REGISTRY`, reset GSP into RISC-V mode
 *   6. Run `booter_load-535.113.01.bin` on SEC2 (`0x840000`) with `wpr_meta.addr`
 *   7. Poll `msgq` and execute `GSP_RUN_CPU_SEQUENCER` opcodes until `GSP_INIT_DONE`
 *   8. On detach (`tu102_gsp_fini`): `UNLOADING_GUEST_DRIVER` -> `fwsec-sb` (`0x19`) -> `booter_unload`
 */

#include <linux/elf.h>
#include <linux/firmware.h>
#include <linux/log2.h>
#include <linux/scatterlist.h>
#include <linux/unaligned.h>
#include <linux/vmalloc.h>

static void tu102_gsp_check_abi(void)
{
	BUILD_BUG_ON(sizeof(struct r535_gsp_fw_wpr_meta) != 256);
	BUILD_BUG_ON(sizeof(struct r535_libos_mem_region_init_arg) != 32);
	BUILD_BUG_ON(sizeof(struct r535_gsp_arguments_cached) != 80);
	BUILD_BUG_ON(offsetof(struct r535_gsp_msg, data) != 48);
	BUILD_BUG_ON(sizeof(struct r535_gsp_rpc) != 32);
	BUILD_BUG_ON(sizeof(struct r535_packed_registry_entry) != 16);
	BUILD_BUG_ON(sizeof(struct r535_rpc_unloading_guest_driver) != 8);
	BUILD_BUG_ON(sizeof(struct r535_rpc_gsp_rm_alloc) != 32);
	BUILD_BUG_ON(sizeof(struct r535_rpc_gsp_rm_control) != 24);
	BUILD_BUG_ON(sizeof(struct r535_rpc_free) != 16);
	BUILD_BUG_ON(sizeof(struct r535_nv0000_alloc_params) != 108);
	BUILD_BUG_ON(sizeof(struct r535_nv0080_alloc_params) != 56);
	BUILD_BUG_ON(sizeof(struct r535_nv2080_alloc_params) != 4);
	BUILD_BUG_ON(sizeof(struct r535_nv_vaspace_alloc_params) != 48);
	BUILD_BUG_ON(sizeof(struct r535_nv90f1_copy_server_rsvd_pdes) != 184);
	BUILD_BUG_ON(sizeof(struct r535_nv_mem_desc_params) != 24);
	BUILD_BUG_ON(sizeof(struct r535_nv_channel_alloc_params) != 360);
	BUILD_BUG_ON(offsetof(struct r535_nv_channel_alloc_params, instance_mem) != 144);
	BUILD_BUG_ON(offsetof(struct r535_nv_channel_alloc_params, internal_flags) != 244);
	BUILD_BUG_ON(offsetof(struct r535_nv_channel_alloc_params, process_id) != 296);
	BUILD_BUG_ON(sizeof(struct r535_gr_ctx_buffers_info_params) != 1600);
	BUILD_BUG_ON(sizeof(struct r535_nv2080_promote_ctx_entry) != 32);
	BUILD_BUG_ON(sizeof(struct r535_nv2080_promote_ctx_params) != 560);
	BUILD_BUG_ON(offsetof(struct r535_nv2080_promote_ctx_params, promote_entry) != 48);
	BUILD_BUG_ON(sizeof(struct r535_nv2080_ce_mthdbuf_size_params) != 4);
	BUILD_BUG_ON(sizeof(struct r535_nva06f_bind_params) != 4);
	BUILD_BUG_ON(sizeof(struct r535_nva06f_schedule_params) != 2);
	BUILD_BUG_ON(sizeof(struct r535_nvc36f_work_submit_token_params) != 4);
	BUILD_BUG_ON(sizeof(struct r535_nvc0b5_alloc_params) != 8);
	BUILD_BUG_ON(sizeof(struct r535_nv2080_perf_boost_params) != 8);
}

static inline void tu102_gsp_flcn_mask(struct tu102_dev *dev, u32 base,
				       u32 reg, u32 mask, u32 val)
{
	u32 tmp = tu102_flcn_rd32(dev, base, reg);

	tu102_flcn_wr32(dev, base, reg, (tmp & ~mask) | (val & mask));
}

static inline void tu102_gsp_bar0_mask(struct tu102_dev *dev, u32 reg,
				       u32 mask, u32 val)
{
	u32 tmp = ioread32(dev->bar0 + reg);

	iowrite32((tmp & ~mask) | (val & mask), dev->bar0 + reg);
}

static void tu102_gsp_flcn_imem_wr_tag(struct tu102_dev *dev, u32 base,
				       u32 imem_off, const u8 *data, u32 len,
				       u16 tag_start, bool sec)
{
	u32 pos = 0;
	u16 tag = tag_start;

	if (!len)
		return;

	tu102_flcn_wr32(dev, base, NV_FALCON_IMEMC(0),
			(sec ? BIT(28) : 0U) | BIT(24) | (imem_off & 0xfffffffcU));

	while (pos < len) {
		u32 chunk = min_t(u32, len - pos, 256U);
		u32 i = 0;

		tu102_flcn_wr32(dev, base, NV_FALCON_IMEMT(0), tag++);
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

static u32 tu102_gsp_flcn_code_limit(struct tu102_dev *dev, u32 base)
{
	return (tu102_flcn_rd32(dev, base, NV_FALCON_HWCFG) & 0x1ffU) << 8;
}

static bool tu102_gsp_riscv_active(struct tu102_dev *dev)
{
	return !!(ioread32(dev->bar0 + NV_PGSP_RISCV_CPUCTL) & 0x00000001U);
}

static int tu102_gsp_mem_alloc(struct tu102_dev *dev, size_t size,
			       struct tu102_gsp_mem *mem)
{
	memset(mem, 0, sizeof(*mem));
	mem->size = size;
	mem->data = dma_alloc_coherent(&dev->pdev->dev, size, &mem->addr,
				       GFP_KERNEL);
	if (!mem->data)
		return -ENOMEM;

	memset(mem->data, 0, size);
	return 0;
}

static void tu102_gsp_mem_free(struct tu102_dev *dev, struct tu102_gsp_mem *mem)
{
	if (mem->data) {
		memset(mem->data, 0xff, mem->size);
		dma_free_coherent(&dev->pdev->dev, mem->size, mem->data,
				  mem->addr);
		memset(mem, 0, sizeof(*mem));
	}
}

static void tu102_gsp_sg_free(struct tu102_dev *dev, struct sg_table *sgt,
			      bool *valid)
{
	struct scatterlist *sgl;
	int i;

	if (!*valid)
		return;

	dma_unmap_sgtable(&dev->pdev->dev, sgt, DMA_BIDIRECTIONAL, 0);
	for_each_sgtable_sg(sgt, sgl, i) {
		struct page *page = sg_page(sgl);

		if (page)
			__free_page(page);
	}
	sg_free_table(sgt);
	*valid = false;
}

static int tu102_gsp_sg_alloc(struct tu102_dev *dev, u64 size,
			      struct sg_table *sgt, bool *valid)
{
	const unsigned int pages = DIV_ROUND_UP_ULL(size, PAGE_SIZE);
	struct scatterlist *sgl;
	int ret, i;

	*valid = false;
	ret = sg_alloc_table(sgt, pages, GFP_KERNEL);
	if (ret)
		return ret;

	for_each_sgtable_sg(sgt, sgl, i) {
		struct page *page = alloc_page(GFP_KERNEL | __GFP_ZERO);

		if (!page) {
			for_each_sgtable_sg(sgt, sgl, i) {
				if (sg_page(sgl))
					__free_page(sg_page(sgl));
			}
			sg_free_table(sgt);
			return -ENOMEM;
		}
		sg_set_page(sgl, page, PAGE_SIZE, 0);
	}

	ret = dma_map_sgtable(&dev->pdev->dev, sgt, DMA_BIDIRECTIONAL, 0);
	if (ret) {
		for_each_sgtable_sg(sgt, sgl, i) {
			if (sg_page(sgl))
				__free_page(sg_page(sgl));
		}
		sg_free_table(sgt);
		return ret;
	}

	*valid = true;
	return 0;
}

static void tu102_gsp_sg_copy_from(struct tu102_dev *dev, struct sg_table *sgt,
				   const u8 *src, size_t len)
{
	struct scatterlist *sgl;
	size_t off = 0;
	int i;

	for_each_sgtable_sg(sgt, sgl, i) {
		size_t chunk = min_t(size_t, len - off, sgl->length);

		if (!chunk)
			break;
		memcpy(sg_virt(sgl), src + off, chunk);
		off += chunk;
	}

	dma_sync_sgtable_for_device(&dev->pdev->dev, sgt, DMA_TO_DEVICE);
}

static void tu102_gsp_radix3_free(struct tu102_dev *dev,
				  struct tu102_gsp_radix3 *rx3)
{
	tu102_gsp_sg_free(dev, &rx3->lvl2, &rx3->lvl2_valid);
	tu102_gsp_mem_free(dev, &rx3->lvl1);
	tu102_gsp_mem_free(dev, &rx3->lvl0);
}

static int tu102_gsp_radix3_build(struct tu102_dev *dev,
				  struct sg_table *elf_sgt, u64 elf_len,
				  struct tu102_gsp_radix3 *rx3)
{
	struct sg_dma_page_iter sg_dma_iter;
	struct scatterlist *sg;
	size_t lvl2_size;
	u64 num_elf_pages = DIV_ROUND_UP_ULL(elf_len, GSP_PAGE_SIZE);
	u64 *pte;
	int ret, i, page_idx = 0;

	memset(rx3, 0, sizeof(*rx3));

	ret = tu102_gsp_mem_alloc(dev, GSP_PAGE_SIZE, &rx3->lvl0);
	if (ret)
		return ret;

	ret = tu102_gsp_mem_alloc(dev, GSP_PAGE_SIZE, &rx3->lvl1);
	if (ret)
		goto err_lvl1;

	lvl2_size = ALIGN(num_elf_pages * sizeof(u64), GSP_PAGE_SIZE);
	ret = tu102_gsp_sg_alloc(dev, lvl2_size, &rx3->lvl2, &rx3->lvl2_valid);
	if (ret)
		goto err_lvl2;

	pte = rx3->lvl0.data;
	*pte = rx3->lvl1.addr;

	pte = rx3->lvl1.data;
	for_each_sgtable_dma_page(&rx3->lvl2, &sg_dma_iter, 0)
		*pte++ = sg_page_iter_dma_address(&sg_dma_iter);

	for_each_sgtable_sg(&rx3->lvl2, sg, i) {
		void *sgl_end = (u8 *)sg_virt(sg) + sg->length;

		pte = sg_virt(sg);
		for_each_sgtable_dma_page(elf_sgt, &sg_dma_iter, page_idx) {
			*pte++ = sg_page_iter_dma_address(&sg_dma_iter);
			page_idx++;
			if ((void *)pte >= sgl_end)
				break;
		}
	}

	dma_sync_sgtable_for_device(&dev->pdev->dev, &rx3->lvl2, DMA_TO_DEVICE);
	return 0;

err_lvl2:
	tu102_gsp_mem_free(dev, &rx3->lvl1);
err_lvl1:
	tu102_gsp_mem_free(dev, &rx3->lvl0);
	return ret;
}

static void tu102_gsp_create_pte_array(u64 *ptes, dma_addr_t addr, size_t size)
{
	unsigned int num_pages = DIV_ROUND_UP_ULL(size, GSP_PAGE_SIZE);
	unsigned int i;

	for (i = 0; i < num_pages; i++)
		ptes[i] = (u64)addr + ((u64)i << GSP_PAGE_SHIFT);
}

static u64 tu102_gsp_libos_id8(const char *name)
{
	u64 id = 0;
	int i;

	for (i = 0; i < (int)sizeof(id) && *name; i++, name++)
		id = (id << 8) | (u8)*name;

	return id;
}

/* ---- VBIOS PROM Reader & BIT/'p'/0x85 FWSEC Lookup ---- */

static bool tu102_vbios_addr(const struct tu102_gsp_vbios *vbios, u32 *addr,
			     u32 size)
{
	if (*addr >= vbios->image0_size && vbios->imaged_addr) {
		*addr -= vbios->image0_size;
		*addr += vbios->imaged_addr;
	}

	return *addr + size <= vbios->size;
}

static u8 tu102_vbios_rd08(const struct tu102_gsp_vbios *vbios, u32 addr)
{
	if (tu102_vbios_addr(vbios, &addr, 1))
		return vbios->data[addr];
	return 0;
}

static u16 tu102_vbios_rd16(const struct tu102_gsp_vbios *vbios, u32 addr)
{
	if (tu102_vbios_addr(vbios, &addr, 2))
		return get_unaligned_le16(&vbios->data[addr]);
	return 0;
}

static u32 tu102_vbios_rd32(const struct tu102_gsp_vbios *vbios, u32 addr)
{
	if (tu102_vbios_addr(vbios, &addr, 4))
		return get_unaligned_le32(&vbios->data[addr]);
	return 0;
}

static const void *tu102_vbios_ptr(const struct tu102_gsp_vbios *vbios,
				   u32 addr, u32 min_size)
{
	if (tu102_vbios_addr(vbios, &addr, min_size))
		return vbios->data + addr;
	return NULL;
}

static int tu102_vbios_prom_fetch(struct tu102_dev *dev,
				  struct tu102_gsp_vbios *vbios, u32 upto)
{
	u32 limit = ALIGN(upto, 4U);
	u32 i;

	if (limit > NV_PROM_MAX_SIZE)
		return -EINVAL;
	if (vbios->size >= limit)
		return 0;

	for (i = vbios->size; i < limit; i += 4) {
		u32 w = ioread32(dev->bar0 + NV_PROM_BASE + i);

		memcpy(vbios->data + i, &w, sizeof(w));
	}
	vbios->size = limit;
	return 0;
}

static int tu102_gsp_vbios_read(struct tu102_dev *dev,
				struct tu102_gsp_vbios *vbios)
{
	static const u8 bit_sig[5] = { 0xff, 0xb8, 'B', 'I', 'T' };
	u32 orig_nv20;
	u32 offset = 0;
	int idx = 0;
	int ret = 0;

	memset(vbios, 0, sizeof(*vbios));
	vbios->data = vmalloc(NV_PROM_MAX_SIZE);
	if (!vbios->data)
		return -ENOMEM;

	/* Disable PCI ROM shadowing while reading NV_PROM (matches nvbios_prom_init) */
	orig_nv20 = ioread32(dev->bar0 + NV_PBUS_PCI_NV_20);
	iowrite32(orig_nv20 & ~0x00000001U, dev->bar0 + NV_PBUS_PCI_NV_20);
	(void)ioread32(dev->bar0 + NV_PBUS_PCI_NV_20);

	while (idx < 16) {
		u16 rom_sig, pcir_off, pcir_hdr_len, img_blocks;
		u32 pcir_sig, pcir_addr, img_size;
		u8 img_type, last;

		ret = tu102_vbios_prom_fetch(dev, vbios, offset + 0x1000U);
		if (ret)
			break;

		rom_sig = get_unaligned_le16(&vbios->data[offset]);
		if (rom_sig != 0xaa55U && rom_sig != 0xbb77U && rom_sig != 0x4e56U) {
			dev_err(&dev->pdev->dev,
				"GSP VBIOS: bad ROM sig 0x%04x at 0x%x\n",
				rom_sig, offset);
			ret = -EINVAL;
			break;
		}

		pcir_off = get_unaligned_le16(&vbios->data[offset + 0x18U]);
		if (!pcir_off || offset + pcir_off + 0x20U > vbios->size) {
			ret = -EINVAL;
			break;
		}

		pcir_addr = offset + pcir_off;
		pcir_sig = get_unaligned_le32(&vbios->data[pcir_addr]);
		if (pcir_sig != 0x52494350U && /* PCIR */
		    pcir_sig != 0x53494752U && /* RGIS */
		    pcir_sig != 0x5344504eU) { /* NPDS */
			dev_err(&dev->pdev->dev,
				"GSP VBIOS: bad PCIR sig 0x%08x at 0x%x\n",
				pcir_sig, pcir_addr);
			ret = -EINVAL;
			break;
		}

		pcir_hdr_len = get_unaligned_le16(&vbios->data[pcir_addr + 0x0aU]);
		img_blocks = get_unaligned_le16(&vbios->data[pcir_addr + 0x10U]);
		img_type = vbios->data[pcir_addr + 0x14U];
		last = !!(vbios->data[pcir_addr + 0x15U] & 0x80U);
		img_size = (u32)img_blocks * 512U;

		if (img_type != 0x70U) {
			u32 npde_addr = ALIGN(pcir_addr + pcir_hdr_len, 16U);

			if (npde_addr + 0x10U <= vbios->size &&
			    get_unaligned_le32(&vbios->data[npde_addr]) == 0x4544504eU) {
				img_size = (u32)get_unaligned_le16(&vbios->data[npde_addr + 0x08U]) * 512U;
				last = !!(vbios->data[npde_addr + 0x0aU] & 0x80U);
			}
		} else {
			last = 1;
		}

		if (!img_size) {
			ret = -EINVAL;
			break;
		}

		ret = tu102_vbios_prom_fetch(dev, vbios, offset + img_size);
		if (ret)
			break;

		if (idx == 0)
			vbios->image0_size = img_size;
		else if (img_type == 0xe0U && !vbios->imaged_addr)
			vbios->imaged_addr = offset;

		offset += img_size;
		idx++;
		if (last)
			break;
	}

	iowrite32(orig_nv20, dev->bar0 + NV_PBUS_PCI_NV_20);
	(void)ioread32(dev->bar0 + NV_PBUS_PCI_NV_20);

	if (ret) {
		vfree(vbios->data);
		vbios->data = NULL;
		return ret;
	}

	for (offset = 0; offset + sizeof(bit_sig) <= vbios->size; offset++) {
		if (memcmp(vbios->data + offset, bit_sig, sizeof(bit_sig)) == 0) {
			vbios->bit_offset = offset;
			break;
		}
	}

	if (!vbios->bit_offset) {
		dev_err(&dev->pdev->dev, "GSP VBIOS: BIT header not found\n");
		vfree(vbios->data);
		vbios->data = NULL;
		return -ENOENT;
	}

	dev_info(&dev->pdev->dev,
		 "GSP VBIOS PROM read: size=0x%x image0=0x%x imaged=0x%x bit=0x%x\n",
		 vbios->size, vbios->image0_size, vbios->imaged_addr,
		 vbios->bit_offset);
	return 0;
}

static int tu102_vbios_find_fwsec(const struct tu102_gsp_vbios *vbios,
				  u32 *ucode_off_out)
{
	u8 entry_sz = tu102_vbios_rd08(vbios, vbios->bit_offset + 9U);
	u8 entries = tu102_vbios_rd08(vbios, vbios->bit_offset + 10U);
	u32 entry = vbios->bit_offset + 12U;
	u8 i;

	for (i = 0; i < entries; i++, entry += entry_sz) {
		u8 id = tu102_vbios_rd08(vbios, entry);
		u8 bit_ver, pmu_hdr, pmu_len, pmu_cnt, j;
		u16 bit_len, bit_off;
		u32 pmu_tbl;

		if (id != 'p')
			continue;

		bit_ver = tu102_vbios_rd08(vbios, entry + 1U);
		bit_len = tu102_vbios_rd16(vbios, entry + 2U);
		bit_off = tu102_vbios_rd16(vbios, entry + 4U);
		if (bit_ver != 2 || bit_len < 4)
			return -EINVAL;

		pmu_tbl = tu102_vbios_rd32(vbios, bit_off);
		if (!pmu_tbl)
			return -ENOENT;

		pmu_hdr = tu102_vbios_rd08(vbios, pmu_tbl + 1U);
		pmu_len = tu102_vbios_rd08(vbios, pmu_tbl + 2U);
		pmu_cnt = tu102_vbios_rd08(vbios, pmu_tbl + 3U);

		for (j = 0; j < pmu_cnt; j++) {
			u32 ent = pmu_tbl + pmu_hdr + ((u32)j * pmu_len);

			if (tu102_vbios_rd08(vbios, ent) == 0x85U) {
				*ucode_off_out = tu102_vbios_rd32(vbios, ent + 2U);
				return 0;
			}
		}
		return -ENOENT;
	}

	return -ENOENT;
}

/* ---- FWSEC-FRTS / FWSEC-SB on GSP Falcon ---- */

static int tu102_gsp_fwsec_run(struct tu102_dev *dev, const char *tag,
			       u32 init_cmd)
{
	struct tu102_gsp_state *gsp = &dev->gsp;
	const struct r535_fwsec_ucode_desc_v2 *desc;
	const struct tu102_nvfw_bin_hdr *bl_hdr;
	const struct r535_nvfw_bl_desc *bld;
	struct r535_falcon_appif_hdr_v1 *app_hdr;
	struct tu102_gsp_mem fw_mem;
	struct tu102_bl_dmem_desc_v2 bld_desc;
	u32 ucode_off = 0, desc_hdr, desc_size, desc_vers;
	u32 code_limit, bl_boot_addr, mbox0, scratch;
	u8 *dmem;
	unsigned long deadline;
	int i, ret;

	if (!gsp->acr_bl_buf) {
		dev_err(&dev->pdev->dev, "%s: acr/bl.bin not cached\n", tag);
		return -ENODEV;
	}

	ret = tu102_vbios_find_fwsec(&gsp->vbios, &ucode_off);
	if (ret) {
		dev_err(&dev->pdev->dev,
			"%s: VBIOS FWSEC (type 0x85) not found: %d\n",
			tag, ret);
		return ret;
	}

	desc = tu102_vbios_ptr(&gsp->vbios, ucode_off, sizeof(*desc));
	if (!desc || !(desc->hdr & 0x00000001U)) {
		dev_err(&dev->pdev->dev, "%s: invalid FWSEC desc at 0x%x\n",
			tag, ucode_off);
		return -EINVAL;
	}

	desc_hdr = desc->hdr;
	desc_size = (desc_hdr & 0xffff0000U) >> 16;
	desc_vers = (desc_hdr & 0x0000ff00U) >> 8;
	if (desc_vers != 2) {
		dev_err(&dev->pdev->dev,
			"%s: unsupported FWSEC desc version %u\n",
			tag, desc_vers);
		return -EINVAL;
	}

	if (!tu102_vbios_ptr(&gsp->vbios, ucode_off,
			     desc_size + desc->imem_load_size + desc->dmem_load_size)) {
		dev_err(&dev->pdev->dev, "%s: truncated FWSEC payload\n", tag);
		return -EINVAL;
	}

	dev_info(&dev->pdev->dev,
		 "%s: desc v%u sz=0x%x iface=0x%x imem=(0x%x,0x%x sec=0x%x/0x%x) dmem=(off=0x%x phys=0x%x sz=0x%x)\n",
		 tag, desc_vers, desc_size, desc->interface_offset,
		 desc->imem_phys_base, desc->imem_load_size,
		 desc->imem_sec_base, desc->imem_sec_size,
		 desc->dmem_offset, desc->dmem_phys_base, desc->dmem_load_size);

	ret = tu102_gsp_mem_alloc(dev,
				  ALIGN(desc->imem_load_size + desc->dmem_load_size,
					256U),
				  &fw_mem);
	if (ret)
		return ret;

	memcpy(fw_mem.data, (const u8 *)desc + desc_size,
	       desc->imem_load_size + desc->dmem_load_size);

	/* Patch DMEMMAPPER interface in DMEM copy */
	dmem = (u8 *)fw_mem.data + desc->dmem_offset;
	app_hdr = (struct r535_falcon_appif_hdr_v1 *)(dmem + desc->interface_offset);
	if (app_hdr->ver != 1) {
		dev_err(&dev->pdev->dev, "%s: bad appif ver %u\n",
			tag, app_hdr->ver);
		ret = -EINVAL;
		goto out_free;
	}

	for (i = 0; i < app_hdr->cnt; i++) {
		struct r535_falcon_appif_v1 *app =
			(struct r535_falcon_appif_v1 *)((u8 *)app_hdr +
							app_hdr->hdr +
							i * app_hdr->len);
		struct r535_falcon_appif_dmemmapper_v3 *dmemmap;
		struct r535_fwsec_frts_cmd *frtscmd;

		if (app->id != R535_FALCON_APPIF_ID_DMEMMAPPER)
			continue;

		dmemmap = (struct r535_falcon_appif_dmemmapper_v3 *)(dmem + app->dmem_base);
		dmemmap->init_cmd = init_cmd;

		frtscmd = (struct r535_fwsec_frts_cmd *)(dmem + dmemmap->cmd_in_buffer_offset);
		frtscmd->read_vbios.ver = 1;
		frtscmd->read_vbios.hdr = sizeof(frtscmd->read_vbios);
		frtscmd->read_vbios.addr = 0;
		frtscmd->read_vbios.size = 0;
		frtscmd->read_vbios.flags = 2;

		if (init_cmd == R535_FALCON_APPIF_DMEMMAPPER_CMD_FRTS) {
			frtscmd->frts_region.ver = 1;
			frtscmd->frts_region.hdr = sizeof(frtscmd->frts_region);
			frtscmd->frts_region.addr = (u32)(gsp->frts_addr >> 12);
			frtscmd->frts_region.size = (u32)(gsp->frts_size >> 12);
			frtscmd->frts_region.type = R535_FRTS_CMD_REGION_TYPE_FB;
		}
		break;
	}

	if (i == app_hdr->cnt) {
		dev_err(&dev->pdev->dev, "%s: DMEMMAPPER entry not found\n", tag);
		ret = -EINVAL;
		goto out_free;
	}

	dma_wmb();

	/* Parse acr/bl.bin */
	bl_hdr = (const struct tu102_nvfw_bin_hdr *)gsp->acr_bl_buf;
	bld = (const struct r535_nvfw_bl_desc *)(gsp->acr_bl_buf + bl_hdr->header_offset);
	bl_boot_addr = bld->start_tag << 8;

	ret = tu102_flcn_reset(dev, NV_PGSP_FALCON_BASE);
	if (ret)
		goto out_free;

	tu102_gsp_flcn_mask(dev, NV_PGSP_FALCON_BASE, NV_FALCON_FBIF_CTL,
			    0x00000080U, 0x00000080U);
	tu102_flcn_wr32(dev, NV_PGSP_FALCON_BASE, NV_FALCON_DMACTL, 0U);

	code_limit = tu102_gsp_flcn_code_limit(dev, NV_PGSP_FALCON_BASE);
	if (code_limit < bld->code_size) {
		dev_err(&dev->pdev->dev,
			"%s: GSP IMEM code_limit=0x%x < bl_size=0x%x\n",
			tag, code_limit, bld->code_size);
		ret = -EINVAL;
		goto out_free;
	}

	tu102_gsp_flcn_imem_wr_tag(dev, NV_PGSP_FALCON_BASE,
				   code_limit - bld->code_size,
				   gsp->acr_bl_buf + bl_hdr->data_offset + bld->code_off,
				   bld->code_size, bld->start_tag, false);

	/* Route DMAIDX_PHYS_SYS_NCOH (4) -> 0x5 in FBIF_TRANSCFG */
	tu102_gsp_flcn_mask(dev, NV_PGSP_FALCON_BASE,
			    0x600U + TU102_FALCON_DMAIDX_PHYS_SYS_NCOH * 4U,
			    0x00000007U, 0x00000005U);

	memset(&bld_desc, 0, sizeof(bld_desc));
	bld_desc.ctx_dma = TU102_FALCON_DMAIDX_PHYS_SYS_NCOH;
	bld_desc.code_dma_base = fw_mem.addr;
	bld_desc.non_sec_code_off = desc->imem_phys_base;
	bld_desc.non_sec_code_size = desc->imem_load_size - desc->imem_sec_size;
	bld_desc.sec_code_off = desc->imem_sec_base;
	bld_desc.sec_code_size = desc->imem_sec_size;
	bld_desc.code_entry_point = 0U;
	bld_desc.data_dma_base = fw_mem.addr + desc->dmem_offset;
	bld_desc.data_size = desc->dmem_load_size;

	tu102_flcn_dmem_wr(dev, NV_PGSP_FALCON_BASE, 0U,
			   (const u8 *)&bld_desc, sizeof(bld_desc));

	tu102_flcn_wr32(dev, NV_PGSP_FALCON_BASE, NV_FALCON_MAILBOX0, 0U);
	tu102_flcn_wr32(dev, NV_PGSP_FALCON_BASE, NV_FALCON_BOOTVEC, bl_boot_addr);
	tu102_flcn_wr32(dev, NV_PGSP_FALCON_BASE, NV_FALCON_CPUCTL, 0x2U);

	deadline = jiffies + msecs_to_jiffies(2000);
	while (!(tu102_flcn_rd32(dev, NV_PGSP_FALCON_BASE, NV_FALCON_CPUCTL) & 0x10U)) {
		if (time_after(jiffies, deadline)) {
			dev_err(&dev->pdev->dev,
				"%s: halt timeout (CPUCTL=0x%08x MBOX0=0x%08x SCTL=0x%08x)\n",
				tag,
				tu102_flcn_rd32(dev, NV_PGSP_FALCON_BASE, NV_FALCON_CPUCTL),
				tu102_flcn_rd32(dev, NV_PGSP_FALCON_BASE, NV_FALCON_MAILBOX0),
				tu102_flcn_rd32(dev, NV_PGSP_FALCON_BASE, NV_FALCON_SCTL));
			ret = -ETIMEDOUT;
			goto out_free;
		}
		usleep_range(100, 200);
	}

	mbox0 = tu102_flcn_rd32(dev, NV_PGSP_FALCON_BASE, NV_FALCON_MAILBOX0);
	if (mbox0 != 0U) {
		dev_err(&dev->pdev->dev,
			"%s: mailbox error MBOX0=0x%08x MBOX1=0x%08x\n",
			tag, mbox0,
			tu102_flcn_rd32(dev, NV_PGSP_FALCON_BASE, NV_FALCON_MAILBOX1));
		ret = -EIO;
		goto out_free;
	}

	if (init_cmd == R535_FALCON_APPIF_DMEMMAPPER_CMD_FRTS) {
		scratch = ioread32(dev->bar0 + NV_PBUS_VBIOS_SCRATCH(0xeU)) >> 16;
		if (scratch) {
			dev_err(&dev->pdev->dev, "%s: scratch(0xe) error 0x%04x\n",
				tag, scratch);
			ret = -EIO;
			goto out_free;
		}
		gsp->wpr2_lo_reg = ioread32(dev->bar0 + NV_PFB_PRI_MMU_WPR2_ADDR_LO);
		gsp->wpr2_hi_reg = ioread32(dev->bar0 + NV_PFB_PRI_MMU_WPR2_ADDR_HI);
		dev_info(&dev->pdev->dev,
			 "%s: OK (WPR2_LO=0x%08x WPR2_HI=0x%08x)\n",
			 tag, gsp->wpr2_lo_reg, gsp->wpr2_hi_reg);
	} else {
		scratch = ioread32(dev->bar0 + NV_PBUS_VBIOS_SCRATCH(0x15U)) & 0xffffU;
		if (scratch) {
			dev_err(&dev->pdev->dev, "%s: scratch(0x15) error 0x%04x\n",
				tag, scratch);
			ret = -EIO;
			goto out_free;
		}
		dev_info(&dev->pdev->dev, "%s: OK\n", tag);
	}

	ret = 0;

out_free:
	tu102_gsp_mem_free(dev, &fw_mem);
	return ret;
}

/* ---- SEC2 HS Booter Execution (booter_load / booter_unload) ---- */

static int tu102_gsp_booter_exec(struct tu102_dev *dev, const char *tag,
				 const u8 *blob, size_t blob_sz,
				 u32 mbox0, u32 mbox1)
{
	const struct tu102_nvfw_bin_hdr *hdr;
	const struct r535_nvfw_hs_header_v2 *hshdr;
	const struct r535_nvfw_hs_load_header_v2 *lhdr;
	u32 loc, sig, cnt, sig_len;
	u8 *img;
	u32 cpuctl, out_m0, out_m1, sctl;
	unsigned long deadline;
	int ret;

	if (blob_sz < sizeof(*hdr))
		return -EINVAL;

	hdr = (const struct tu102_nvfw_bin_hdr *)blob;
	if (hdr->bin_magic != TU102_NVFW_BIN_MAGIC_STD ||
	    (u64)hdr->header_offset + sizeof(*hshdr) > blob_sz ||
	    (u64)hdr->data_offset + hdr->data_size > blob_sz) {
		dev_err(&dev->pdev->dev, "%s: bad NVFW bin header\n", tag);
		return -EINVAL;
	}

	hshdr = (const struct r535_nvfw_hs_header_v2 *)(blob + hdr->header_offset);
	if ((u64)hshdr->patch_loc + 4 > blob_sz ||
	    (u64)hshdr->patch_sig + 4 > blob_sz ||
	    (u64)hshdr->num_sig + 4 > blob_sz ||
	    (u64)hshdr->header_offset + sizeof(*lhdr) + 8 > blob_sz) {
		dev_err(&dev->pdev->dev, "%s: bad HS header v2 offsets\n", tag);
		return -EINVAL;
	}

	loc = *(const u32 *)(blob + hshdr->patch_loc);
	sig = *(const u32 *)(blob + hshdr->patch_sig);
	cnt = *(const u32 *)(blob + hshdr->num_sig);
	lhdr = (const struct r535_nvfw_hs_load_header_v2 *)(blob + hshdr->header_offset);
	if (!cnt || !lhdr->num_apps) {
		dev_err(&dev->pdev->dev, "%s: invalid cnt=%u num_apps=%u\n",
			tag, cnt, lhdr->num_apps);
		return -EINVAL;
	}

	sig_len = hshdr->sig_prod_size / cnt;
	if ((u64)hshdr->sig_prod_offset + sig + sig_len > blob_sz ||
	    (u64)loc + sig_len > hdr->data_size ||
	    (u64)lhdr->os_code_size + lhdr->app[0].size > hdr->data_size ||
	    (u64)lhdr->os_data_offset + lhdr->os_data_size > hdr->data_size) {
		dev_err(&dev->pdev->dev, "%s: invalid HS load/sig bounds\n", tag);
		return -EINVAL;
	}

	img = vmalloc(hdr->data_size);
	if (!img)
		return -ENOMEM;

	memcpy(img, blob + hdr->data_offset, hdr->data_size);
	memcpy(img + loc, blob + hshdr->sig_prod_offset + sig, sig_len);

	ret = tu102_flcn_reset(dev, NV_PSEC_FALCON_BASE);
	if (ret) {
		vfree(img);
		return ret;
	}

	tu102_gsp_flcn_mask(dev, NV_PSEC_FALCON_BASE, NV_FALCON_FBIF_CTL,
			    0x00000080U, 0x00000080U);
	tu102_flcn_wr32(dev, NV_PSEC_FALCON_BASE, NV_FALCON_DMACTL, 0U);

	tu102_gsp_flcn_imem_wr_tag(dev, NV_PSEC_FALCON_BASE,
				   lhdr->os_code_offset, img,
				   lhdr->os_code_size,
				   lhdr->os_code_offset >> 8, false);
	tu102_gsp_flcn_imem_wr_tag(dev, NV_PSEC_FALCON_BASE,
				   lhdr->app[0].offset,
				   img + lhdr->os_code_size,
				   lhdr->app[0].size,
				   lhdr->app[0].offset >> 8, true);
	tu102_flcn_dmem_wr(dev, NV_PSEC_FALCON_BASE, 0U,
			   img + lhdr->os_data_offset, lhdr->os_data_size);
	vfree(img);

	tu102_flcn_wr32(dev, NV_PSEC_FALCON_BASE, NV_FALCON_MAILBOX0, mbox0);
	tu102_flcn_wr32(dev, NV_PSEC_FALCON_BASE, NV_FALCON_MAILBOX1, mbox1);
	tu102_flcn_wr32(dev, NV_PSEC_FALCON_BASE, NV_FALCON_BOOTVEC,
			lhdr->os_code_offset);
	tu102_flcn_wr32(dev, NV_PSEC_FALCON_BASE, NV_FALCON_CPUCTL, 0x2U);

	deadline = jiffies + msecs_to_jiffies(2000);
	while (!(tu102_flcn_rd32(dev, NV_PSEC_FALCON_BASE, NV_FALCON_CPUCTL) & 0x10U)) {
		if (time_after(jiffies, deadline)) {
			cpuctl = tu102_flcn_rd32(dev, NV_PSEC_FALCON_BASE, NV_FALCON_CPUCTL);
			out_m0 = tu102_flcn_rd32(dev, NV_PSEC_FALCON_BASE, NV_FALCON_MAILBOX0);
			out_m1 = tu102_flcn_rd32(dev, NV_PSEC_FALCON_BASE, NV_FALCON_MAILBOX1);
			sctl = tu102_flcn_rd32(dev, NV_PSEC_FALCON_BASE, NV_FALCON_SCTL);
			dev_err(&dev->pdev->dev,
				"%s: SEC2 halt timeout (CPUCTL=0x%08x MBOX0=0x%08x MBOX1=0x%08x SCTL=0x%08x)\n",
				tag, cpuctl, out_m0, out_m1, sctl);
			return -ETIMEDOUT;
		}
		usleep_range(100, 200);
	}

	cpuctl = tu102_flcn_rd32(dev, NV_PSEC_FALCON_BASE, NV_FALCON_CPUCTL);
	out_m0 = tu102_flcn_rd32(dev, NV_PSEC_FALCON_BASE, NV_FALCON_MAILBOX0);
	out_m1 = tu102_flcn_rd32(dev, NV_PSEC_FALCON_BASE, NV_FALCON_MAILBOX1);
	sctl = tu102_flcn_rd32(dev, NV_PSEC_FALCON_BASE, NV_FALCON_SCTL);
	if (out_m0 != 0U) {
		dev_err(&dev->pdev->dev,
			"%s: SEC2 error (CPUCTL=0x%08x MBOX0=0x%08x MBOX1=0x%08x SCTL=0x%08x)\n",
			tag, cpuctl, out_m0, out_m1, sctl);
		return -EIO;
	}

	dev_info(&dev->pdev->dev,
		 "%s: OK (CPUCTL=0x%08x MBOX0=0x%08x MBOX1=0x%08x SCTL=0x%08x)\n",
		 tag, cpuctl, out_m0, out_m1, sctl);
	return 0;
}

/* ---- CMDQ / MSGQ & RPC Engine + CPU Sequencer ---- */

static int tu102_gsp_cmdq_push(struct tu102_dev *dev, void *argv)
{
	struct tu102_gsp_state *gsp = &dev->gsp;
	struct r535_gsp_rpc *rpc = container_of(argv, struct r535_gsp_rpc, data);
	struct r535_gsp_msg *cmd = container_of((void *)rpc, struct r535_gsp_msg, data);
	u32 argc = cmd->checksum;
	u64 *ptr = (u64 *)cmd;
	u64 *end;
	u64 csum = 0;
	u32 wptr, size, off = 0;
	unsigned long deadline;

	argc = ALIGN(R535_GSP_MSG_HDR_SIZE + argc, GSP_PAGE_SIZE);
	end = (u64 *)((u8 *)ptr + argc);
	cmd->pad = 0;
	cmd->checksum = 0;
	cmd->sequence = gsp->cmdq_seq++;
	cmd->elem_count = DIV_ROUND_UP(argc, GSP_PAGE_SIZE);

	while (ptr < end)
		csum ^= *ptr++;
	cmd->checksum = upper_32_bits(csum) ^ lower_32_bits(csum);

	wptr = READ_ONCE(*gsp->cmdq_wptr);
	deadline = jiffies + msecs_to_jiffies(2000);
	do {
		struct r535_gsp_msg *cqe;

		for (;;) {
			int free_slots = (int)READ_ONCE(*gsp->cmdq_rptr) +
					 (int)gsp->cmdq_cnt - (int)wptr - 1;

			if (free_slots >= (int)gsp->cmdq_cnt)
				free_slots -= (int)gsp->cmdq_cnt;
			if (free_slots >= 1)
				break;
			if (time_after(jiffies, deadline)) {
				kvfree(cmd);
				return -ETIMEDOUT;
			}
			usleep_range(5, 20);
		}

		cqe = (struct r535_gsp_msg *)((u8 *)gsp->cmdq_ptr + GSP_PAGE_SIZE +
					      wptr * GSP_PAGE_SIZE);
		size = min_t(u32, argc, (gsp->cmdq_cnt - wptr) * GSP_PAGE_SIZE);
		memcpy(cqe, (u8 *)cmd + off, size);

		wptr += DIV_ROUND_UP(size, GSP_PAGE_SIZE);
		if (wptr == gsp->cmdq_cnt)
			wptr = 0;

		off += size;
		argc -= size;
	} while (argc);

	wmb();
	WRITE_ONCE(*gsp->cmdq_wptr, wptr);
	mb();

	iowrite32(0U, dev->bar0 + NV_PGSP_QUEUE_HEAD(0));
	kvfree(cmd);
	return 0;
}

static void *tu102_gsp_rpc_get(u32 fn, u32 argc)
{
	u32 msg_payload = ALIGN(sizeof(struct r535_gsp_rpc) + argc, sizeof(u64));
	u32 alloc_sz = ALIGN(R535_GSP_MSG_HDR_SIZE + msg_payload, GSP_MSG_MIN_SIZE);
	struct r535_gsp_msg *cmd;
	struct r535_gsp_rpc *rpc;

	cmd = kvzalloc(alloc_sz, GFP_KERNEL);
	if (!cmd)
		return ERR_PTR(-ENOMEM);

	cmd->checksum = msg_payload;
	rpc = (struct r535_gsp_rpc *)cmd->data;
	rpc->header_version = R535_GSP_RPC_HEADER_VERSION;
	rpc->signature = R535_GSP_RPC_SIGNATURE;
	rpc->function = fn;
	rpc->rpc_result = 0xffffffffU;
	rpc->rpc_result_private = 0xffffffffU;
	rpc->length = sizeof(*rpc) + argc;
	return rpc->data;
}

static struct r535_gsp_rpc *tu102_gsp_msgq_recv_one(struct tu102_dev *dev,
						    unsigned long deadline)
{
	struct tu102_gsp_state *gsp = &dev->gsp;
	struct r535_gsp_msg *mqe;
	const struct r535_gsp_rpc *peek;
	u32 rptr, wptr, req_len, pages_needed, first_chunk;
	int used;
	u8 *buf;

	rptr = READ_ONCE(*gsp->msgq_rptr);
	pages_needed = DIV_ROUND_UP(R535_GSP_MSG_HDR_SIZE + sizeof(*peek),
				    GSP_PAGE_SIZE);

	for (;;) {
		wptr = READ_ONCE(*gsp->msgq_wptr);
		rmb();
		used = (int)wptr + (int)gsp->msgq_cnt - (int)rptr;
		if (used >= (int)gsp->msgq_cnt)
			used -= (int)gsp->msgq_cnt;
		if (used >= (int)pages_needed)
			break;
		if (time_after(jiffies, deadline))
			return ERR_PTR(-ETIMEDOUT);
		usleep_range(20, 100);
	}

	mqe = (struct r535_gsp_msg *)((u8 *)gsp->msgq_ptr + GSP_PAGE_SIZE +
				      rptr * GSP_PAGE_SIZE);
	peek = (const struct r535_gsp_rpc *)mqe->data;
	req_len = READ_ONCE(peek->length);
	if (req_len < sizeof(*peek))
		return ERR_PTR(-EIO);

	pages_needed = DIV_ROUND_UP(R535_GSP_MSG_HDR_SIZE + req_len,
				    GSP_PAGE_SIZE);
	if (!pages_needed || pages_needed >= gsp->msgq_cnt)
		return ERR_PTR(-EINVAL);

	for (;;) {
		wptr = READ_ONCE(*gsp->msgq_wptr);
		rmb();
		used = (int)wptr + (int)gsp->msgq_cnt - (int)rptr;
		if (used >= (int)gsp->msgq_cnt)
			used -= (int)gsp->msgq_cnt;
		if (used >= (int)pages_needed)
			break;
		if (time_after(jiffies, deadline))
			return ERR_PTR(-ETIMEDOUT);
		usleep_range(20, 100);
	}

	buf = kvmalloc(req_len, GFP_KERNEL);
	if (!buf)
		return ERR_PTR(-ENOMEM);

	first_chunk = ((gsp->msgq_cnt - rptr) * GSP_PAGE_SIZE) - R535_GSP_MSG_HDR_SIZE;
	first_chunk = min_t(u32, req_len, first_chunk);
	memcpy(buf, mqe->data, first_chunk);

	rptr += DIV_ROUND_UP(first_chunk + R535_GSP_MSG_HDR_SIZE, GSP_PAGE_SIZE);
	if (rptr >= gsp->msgq_cnt)
		rptr -= gsp->msgq_cnt;

	if (req_len > first_chunk) {
		u32 rem = req_len - first_chunk;
		void *wrap_src = (u8 *)gsp->msgq_ptr + GSP_PAGE_SIZE;

		memcpy(buf + first_chunk, wrap_src, rem);
		rptr += DIV_ROUND_UP(rem, GSP_PAGE_SIZE);
	}

	mb();
	WRITE_ONCE(*gsp->msgq_rptr, rptr);
	return (struct r535_gsp_rpc *)buf;
}

static int tu102_gsp_run_cpu_sequencer(struct tu102_dev *dev,
				       const struct r535_rpc_run_cpu_sequencer *seq,
				       u32 repc)
{
	struct tu102_gsp_state *gsp = &dev->gsp;
	u32 save_area[8];
	u32 ptr = 0;
	int ret;

	if (repc < sizeof(*seq))
		return -EINVAL;

	memcpy(save_area, seq->reg_save_area, sizeof(save_area));
	dev_info(&dev->pdev->dev,
		 "GSP CPU sequencer: cmdIndex=%u bufDWords=%u\n",
		 seq->cmd_index, seq->buffer_size_dword);

	while (ptr < seq->cmd_index) {
		const struct r535_gsp_seq_cmd *cmd =
			(const struct r535_gsp_seq_cmd *)&seq->command_buffer[ptr];
		u32 op = cmd->opcode;
		u32 payload_dw = r535_gsp_seq_payload_dwords(op);

		if (ptr + 1U + payload_dw > seq->cmd_index)
			return -EINVAL;
		ptr += 1U + payload_dw;

		switch (op) {
		case GSP_SEQ_BUF_OPCODE_REG_WRITE:
			iowrite32(cmd->payload.reg_write.val,
				  dev->bar0 + cmd->payload.reg_write.addr);
			break;
		case GSP_SEQ_BUF_OPCODE_REG_MODIFY:
			tu102_gsp_bar0_mask(dev, cmd->payload.reg_modify.addr,
					    cmd->payload.reg_modify.mask,
					    cmd->payload.reg_modify.val);
			break;
		case GSP_SEQ_BUF_OPCODE_REG_POLL: {
			u32 usec = cmd->payload.reg_poll.timeout ?
				   cmd->payload.reg_poll.timeout : 4000000U;
			u32 elapsed = 0;

			(void)ioread32(dev->bar0 + cmd->payload.reg_poll.addr);
			while ((ioread32(dev->bar0 + cmd->payload.reg_poll.addr) &
				cmd->payload.reg_poll.mask) != cmd->payload.reg_poll.val) {
				if (elapsed >= usec)
					break;
				udelay(10);
				elapsed += 10;
			}
			break;
		}
		case GSP_SEQ_BUF_OPCODE_DELAY_US:
			udelay(cmd->payload.delay_us.val);
			break;
		case GSP_SEQ_BUF_OPCODE_REG_STORE:
			if (cmd->payload.reg_store.index < ARRAY_SIZE(save_area)) {
				save_area[cmd->payload.reg_store.index] =
					ioread32(dev->bar0 + cmd->payload.reg_store.addr);
			}
			break;
		case GSP_SEQ_BUF_OPCODE_CORE_RESET:
			ret = tu102_flcn_reset(dev, NV_PGSP_FALCON_BASE);
			if (ret)
				return ret;
			tu102_gsp_flcn_mask(dev, NV_PGSP_FALCON_BASE,
					    NV_FALCON_FBIF_CTL,
					    0x00000080U, 0x00000080U);
			tu102_flcn_wr32(dev, NV_PGSP_FALCON_BASE,
					NV_FALCON_DMACTL, 0U);
			break;
		case GSP_SEQ_BUF_OPCODE_CORE_START:
			tu102_flcn_start_v1(dev, NV_PGSP_FALCON_BASE);
			break;
		case GSP_SEQ_BUF_OPCODE_CORE_WAIT_FOR_HALT: {
			unsigned long dl = jiffies + msecs_to_jiffies(2000);

			while (!(tu102_flcn_rd32(dev, NV_PGSP_FALCON_BASE,
						 NV_FALCON_CPUCTL) & 0x10U)) {
				if (time_after(jiffies, dl))
					return -ETIMEDOUT;
				usleep_range(50, 200);
			}
			break;
		}
		case GSP_SEQ_BUF_OPCODE_CORE_RESUME: {
			unsigned long dl = jiffies + msecs_to_jiffies(2000);
			u32 sec2_m0;

			ret = tu102_flcn_reset(dev, NV_PGSP_FALCON_BASE);
			if (ret)
				return ret;

			tu102_flcn_wr32(dev, NV_PGSP_FALCON_BASE,
					NV_FALCON_MAILBOX0,
					lower_32_bits(gsp->libos.addr));
			tu102_flcn_wr32(dev, NV_PGSP_FALCON_BASE,
					NV_FALCON_MAILBOX1,
					upper_32_bits(gsp->libos.addr));

			tu102_flcn_start_v1(dev, NV_PSEC_FALCON_BASE);

			while (!(ioread32(dev->bar0 + NV_GSP_CORE_RESUME_STAT) & 0x04000000U)) {
				if (time_after(jiffies, dl)) {
					dev_err(&dev->pdev->dev,
						"GSP CORE_RESUME timeout (0x1180f8=0x%08x)\n",
						ioread32(dev->bar0 + NV_GSP_CORE_RESUME_STAT));
					return -ETIMEDOUT;
				}
				usleep_range(50, 200);
			}

			sec2_m0 = tu102_flcn_rd32(dev, NV_PSEC_FALCON_BASE,
						  NV_FALCON_MAILBOX0);
			if (sec2_m0) {
				dev_err(&dev->pdev->dev,
					"GSP CORE_RESUME SEC2 err: 0x%08x\n",
					sec2_m0);
				return -EIO;
			}

			iowrite32(gsp->boot_app_version,
				  dev->bar0 + NV_PGSP_FALCON_OS);
			if (!tu102_gsp_riscv_active(dev)) {
				dev_err(&dev->pdev->dev,
					"GSP RISC-V inactive after CORE_RESUME (0x%08x)\n",
					ioread32(dev->bar0 + NV_PGSP_RISCV_CPUCTL));
				return -EIO;
			}
			dev_info(&dev->pdev->dev,
				 "GSP CORE_RESUME: OK (RISC-V active)\n");
			break;
		}
		default:
			dev_err(&dev->pdev->dev,
				"GSP sequencer: unknown opcode 0x%08x\n", op);
			return -EINVAL;
		}
	}

	gsp->seq_runs++;
	return 0;
}

static int tu102_gsp_poll_rpc_msg(struct tu102_dev *dev, u32 target_fn,
				  u32 timeout_ms, struct r535_gsp_rpc **out_msg)
{
	unsigned long deadline = jiffies + msecs_to_jiffies(timeout_ms);

	if (out_msg)
		*out_msg = NULL;

	for (;;) {
		struct r535_gsp_rpc *msg = tu102_gsp_msgq_recv_one(dev, deadline);
		u32 fn, res, pay_len;
		int ret = 0;

		if (IS_ERR(msg))
			return PTR_ERR(msg);

		fn = msg->function;
		res = msg->rpc_result;
		pay_len = msg->length - sizeof(*msg);

		if (res) {
			dev_err(&dev->pdev->dev,
				"GSP RPC msg fn=%u err result=0x%x priv=0x%x\n",
				fn, res, msg->rpc_result_private);
			kvfree(msg);
			return -EINVAL;
		}

		if (fn == target_fn) {
			if (out_msg)
				*out_msg = msg;
			else
				kvfree(msg);
			return 0;
		}

		switch (fn) {
		case NV_VGPU_MSG_EVENT_GSP_RUN_CPU_SEQUENCER:
			ret = tu102_gsp_run_cpu_sequencer(
				dev,
				(const struct r535_rpc_run_cpu_sequencer *)msg->data,
				pay_len);
			break;
		case NV_VGPU_MSG_EVENT_OS_ERROR_LOG:
			if (pay_len >= sizeof(struct r535_rpc_os_error_log)) {
				const struct r535_rpc_os_error_log *err =
					(const struct r535_rpc_os_error_log *)msg->data;
				dev_err(&dev->pdev->dev,
					"GSP Xid:%u (rl=%u ch=%u) %.*s\n",
					err->except_type, err->runlist_id,
					err->chid,
					(int)sizeof(err->err_string),
					err->err_string);
			}
			break;
		case NV_VGPU_MSG_EVENT_RC_TRIGGERED:
			if (pay_len >= 20U) {
				const u32 *d = (const u32 *)msg->data;

				dev_err(&dev->pdev->dev,
					"GSP RC triggered: eng=0x%x chid=%u except=%u scope=%u\n",
					d[0], d[1], d[2], d[3]);
			}
			break;
		case NV_VGPU_MSG_EVENT_MMU_FAULT_QUEUED:
			dev_err(&dev->pdev->dev,
				"GSP MMU_FAULT_QUEUED event (len=%u)\n", pay_len);
			break;
		case NV_VGPU_MSG_EVENT_UCODE_LIBOS_PRINT:
		case NV_VGPU_MSG_EVENT_PERF_BRIDGELESS_INFO_UPDATE:
		case NV_VGPU_MSG_EVENT_GSP_SEND_USER_SHARED_DATA:
		case NV_VGPU_MSG_EVENT_POST_EVENT:
			break;
		default:
			dev_info(&dev->pdev->dev,
				 "GSP RPC msg event fn=0x%x len=%u\n",
				 fn, pay_len);
			break;
		}

		kvfree(msg);
		if (ret)
			return ret;
	}
}

static void tu102_gsp_drain_events(struct tu102_dev *dev)
{
	struct tu102_gsp_state *gsp = &dev->gsp;
	u32 i;

	if (!gsp->running || !gsp->msgq_rptr || !gsp->msgq_wptr)
		return;
	if (!mutex_trylock(&gsp->rpc_lock))
		return;

	for (i = 0; i < 64U; i++) {
		u32 rptr = READ_ONCE(*gsp->msgq_rptr);
		u32 wptr = READ_ONCE(*gsp->msgq_wptr);
		struct r535_gsp_rpc *msg;
		u32 fn, pay_len;

		rmb();
		if (rptr == wptr)
			break;

		msg = tu102_gsp_msgq_recv_one(dev, jiffies + msecs_to_jiffies(20));
		if (IS_ERR(msg))
			break;

		fn = msg->function;
		pay_len = (msg->length >= sizeof(*msg)) ? (msg->length - sizeof(*msg)) : 0U;

		switch (fn) {
		case NV_VGPU_MSG_EVENT_OS_ERROR_LOG:
			if (pay_len >= sizeof(struct r535_rpc_os_error_log)) {
				const struct r535_rpc_os_error_log *err =
					(const struct r535_rpc_os_error_log *)msg->data;
				dev_err(&dev->pdev->dev,
					"GSP Xid:%u (rl=%u ch=%u) %.*s\n",
					err->except_type, err->runlist_id,
					err->chid,
					(int)sizeof(err->err_string),
					err->err_string);
			}
			break;
		case NV_VGPU_MSG_EVENT_RC_TRIGGERED:
			if (pay_len >= 20U) {
				const u32 *d = (const u32 *)msg->data;

				dev_err(&dev->pdev->dev,
					"GSP RC triggered: eng=0x%x chid=%u except=%u scope=%u\n",
					d[0], d[1], d[2], d[3]);
			}
			break;
		case NV_VGPU_MSG_EVENT_MMU_FAULT_QUEUED:
			dev_err(&dev->pdev->dev,
				"GSP MMU_FAULT_QUEUED event (len=%u)\n", pay_len);
			break;
		case NV_VGPU_MSG_EVENT_UCODE_LIBOS_PRINT:
		case NV_VGPU_MSG_EVENT_PERF_BRIDGELESS_INFO_UPDATE:
		case NV_VGPU_MSG_EVENT_GSP_SEND_USER_SHARED_DATA:
		case NV_VGPU_MSG_EVENT_POST_EVENT:
			break;
		default:
			dev_info(&dev->pdev->dev,
				 "GSP RPC msg event fn=0x%x len=%u\n",
				 fn, pay_len);
			break;
		}
		kvfree(msg);
	}

	mutex_unlock(&gsp->rpc_lock);
}

static int tu102_gsp_poll_rpc(struct tu102_dev *dev, u32 target_fn,
			      u32 timeout_ms)
{
	return tu102_gsp_poll_rpc_msg(dev, target_fn, timeout_ms, NULL);
}

static int tu102_gsp_rpc_call(struct tu102_dev *dev, void *argv, u32 timeout_ms,
			      struct r535_gsp_rpc **out_msg)
{
	struct tu102_gsp_state *gsp = &dev->gsp;
	struct r535_gsp_rpc *rpc = container_of(argv, struct r535_gsp_rpc, data);
	u32 fn = rpc->function;
	int ret;

	mutex_lock(&gsp->rpc_lock);
	ret = tu102_gsp_cmdq_push(dev, argv);
	if (ret == 0)
		ret = tu102_gsp_poll_rpc_msg(dev, fn, timeout_ms, out_msg);
	mutex_unlock(&gsp->rpc_lock);
	return ret;
}

static int tu102_gsp_rm_alloc(struct tu102_dev *dev, u32 h_client, u32 h_parent,
			      u32 h_object, u32 h_class, const void *params,
			      u32 params_sz)
{
	struct r535_rpc_gsp_rm_alloc *rpc, *rep;
	struct r535_gsp_rpc *msg = NULL;
	u32 pay_len;
	int ret;

	rpc = tu102_gsp_rpc_get(NV_VGPU_MSG_FUNCTION_GSP_RM_ALLOC,
				sizeof(*rpc) + params_sz);
	if (IS_ERR(rpc))
		return PTR_ERR(rpc);

	rpc->h_client = h_client;
	rpc->h_parent = h_parent;
	rpc->h_object = h_object;
	rpc->h_class = h_class;
	rpc->status = 0;
	rpc->params_size = params_sz;
	if (params && params_sz)
		memcpy(rpc->params, params, params_sz);

	ret = tu102_gsp_rpc_call(dev, rpc, 5000U, &msg);
	if (ret) {
		dev_err(&dev->pdev->dev,
			"GSP RM_ALLOC cls=0x%x obj=0x%08x transport err=%d\n",
			h_class, h_object, ret);
		return ret;
	}

	pay_len = msg->length - sizeof(*msg);
	if (pay_len < sizeof(*rep)) {
		dev_err(&dev->pdev->dev,
			"GSP RM_ALLOC cls=0x%x short reply (%u)\n",
			h_class, pay_len);
		kvfree(msg);
		return -EIO;
	}

	rep = (struct r535_rpc_gsp_rm_alloc *)msg->data;
	if (rep->status) {
		dev_err(&dev->pdev->dev,
			"GSP RM_ALLOC cls=0x%x parent=0x%08x obj=0x%08x failed: status=0x%08x\n",
			h_class, h_parent, h_object, rep->status);
		kvfree(msg);
		return -EIO;
	}

	kvfree(msg);
	return 0;
}

static int tu102_gsp_rm_ctrl(struct tu102_dev *dev, u32 h_client, u32 h_object,
			     u32 cmd, void *params_inout, u32 params_sz)
{
	struct r535_rpc_gsp_rm_control *rpc, *rep;
	struct r535_gsp_rpc *msg = NULL;
	u32 pay_len;
	int ret;

	rpc = tu102_gsp_rpc_get(NV_VGPU_MSG_FUNCTION_GSP_RM_CONTROL,
				sizeof(*rpc) + params_sz);
	if (IS_ERR(rpc))
		return PTR_ERR(rpc);

	rpc->h_client = h_client;
	rpc->h_object = h_object;
	rpc->cmd = cmd;
	rpc->status = 0;
	rpc->params_size = params_sz;
	if (params_inout && params_sz)
		memcpy(rpc->params, params_inout, params_sz);

	ret = tu102_gsp_rpc_call(dev, rpc, 5000U, &msg);
	if (ret) {
		dev_err(&dev->pdev->dev,
			"GSP RM_CTRL cmd=0x%08x obj=0x%08x transport err=%d\n",
			cmd, h_object, ret);
		return ret;
	}

	pay_len = msg->length - sizeof(*msg);
	if (pay_len < sizeof(*rep)) {
		dev_err(&dev->pdev->dev,
			"GSP RM_CTRL cmd=0x%08x short reply (%u)\n",
			cmd, pay_len);
		kvfree(msg);
		return -EIO;
	}

	rep = (struct r535_rpc_gsp_rm_control *)msg->data;
	if (rep->status) {
		dev_err(&dev->pdev->dev,
			"GSP RM_CTRL cmd=0x%08x cli=0x%08x obj=0x%08x failed: status=0x%08x\n",
			cmd, h_client, h_object, rep->status);
		kvfree(msg);
		return -EIO;
	}

	if (params_inout && params_sz) {
		if (pay_len < sizeof(*rep) + params_sz) {
			dev_err(&dev->pdev->dev,
				"GSP RM_CTRL cmd=0x%08x truncated params (%u < %zu)\n",
				cmd, pay_len, sizeof(*rep) + params_sz);
			kvfree(msg);
			return -EIO;
		}
		memcpy(params_inout, rep->params, params_sz);
	}

	kvfree(msg);
	return 0;
}

static void tu102_gsp_rm_free(struct tu102_dev *dev, u32 h_client, u32 h_object)
{
	struct r535_rpc_free *rpc, *rep;
	struct r535_gsp_rpc *msg = NULL;
	u32 pay_len;
	int ret;

	if (!h_client || !h_object)
		return;

	rpc = tu102_gsp_rpc_get(NV_VGPU_MSG_FUNCTION_FREE, sizeof(*rpc));
	if (IS_ERR(rpc))
		return;

	rpc->h_root = h_client;
	rpc->h_object_parent = 0U;
	rpc->h_object_old = h_object;

	ret = tu102_gsp_rpc_call(dev, rpc, 5000U, &msg);
	if (ret) {
		dev_warn(&dev->pdev->dev,
			 "GSP RM_FREE obj=0x%08x transport err=%d\n",
			 h_object, ret);
		return;
	}

	pay_len = msg->length - sizeof(*msg);
	if (pay_len >= sizeof(*rep)) {
		rep = (struct r535_rpc_free *)msg->data;
		if (rep->status)
			dev_warn(&dev->pdev->dev,
				 "GSP RM_FREE obj=0x%08x status=0x%08x\n",
				 h_object, rep->status);
	}
	kvfree(msg);
}

/* ---- Initial Boot RPCs: GSP_SET_SYSTEM_INFO & SET_REGISTRY ---- */

static int tu102_gsp_rpc_set_system_info(struct tu102_dev *dev)
{
	struct r535_gsp_system_info *info;

	info = tu102_gsp_rpc_get(NV_VGPU_MSG_FUNCTION_GSP_SET_SYSTEM_INFO,
				 sizeof(*info));
	if (IS_ERR(info))
		return PTR_ERR(info);

	info->gpu_phys_addr = (u64)dev->bar0_phys;
	info->gpu_phys_fb_addr = (u64)dev->bar1_phys;
	info->gpu_phys_inst_addr = (u64)pci_resource_start(dev->pdev, 3);
	info->nv_domain_bus_device_func = pci_dev_id(dev->pdev);
	info->max_user_va = TASK_SIZE;
	info->pci_config_mirror_base = 0x088000U;
	info->pci_config_mirror_size = 0x001000U;

	return tu102_gsp_cmdq_push(dev, info);
}

static int tu102_gsp_rpc_set_registry(struct tu102_dev *dev)
{
	static const struct {
		const char *key;
		u32 val;
	} entries[] = {
		{ "RMSecBusResetEnable", 1U },
		{ "RMForcePcieConfigSave", 1U },
	};
	struct r535_packed_registry_table *tbl;
	size_t tbl_sz = struct_size(tbl, entries, ARRAY_SIZE(entries));
	size_t str_off;
	u32 i;

	for (i = 0; i < ARRAY_SIZE(entries); i++)
		tbl_sz += strlen(entries[i].key) + 1U;

	tbl = tu102_gsp_rpc_get(NV_VGPU_MSG_FUNCTION_SET_REGISTRY, (u32)tbl_sz);
	if (IS_ERR(tbl))
		return PTR_ERR(tbl);

	tbl->size = (u32)tbl_sz;
	tbl->num_entries = ARRAY_SIZE(entries);
	str_off = struct_size(tbl, entries, ARRAY_SIZE(entries));

	for (i = 0; i < ARRAY_SIZE(entries); i++) {
		size_t klen = strlen(entries[i].key) + 1U;

		tbl->entries[i].name_offset = (u32)str_off;
		tbl->entries[i].type = R535_REGISTRY_TYPE_DWORD;
		tbl->entries[i].data = entries[i].val;
		tbl->entries[i].length = sizeof(u32);
		memcpy((u8 *)tbl + str_off, entries[i].key, klen);
		str_off += klen;
	}

	return tu102_gsp_cmdq_push(dev, tbl);
}

static int tu102_gsp_rpc_unloading_guest_driver(struct tu102_dev *dev)
{
	struct r535_rpc_unloading_guest_driver *rpc;
	int ret;

	rpc = tu102_gsp_rpc_get(NV_VGPU_MSG_FUNCTION_UNLOADING_GUEST_DRIVER,
				sizeof(*rpc));
	if (IS_ERR(rpc))
		return PTR_ERR(rpc);

	rpc->in_pm_transition = 0;
	rpc->gc6_entering = 0;
	rpc->new_level = NV2080_CTRL_GPU_SET_POWER_STATE_GPU_LEVEL_0;

	ret = tu102_gsp_cmdq_push(dev, rpc);
	if (ret)
		return ret;

	return tu102_gsp_poll_rpc(dev, NV_VGPU_MSG_FUNCTION_UNLOADING_GUEST_DRIVER,
				  4000U);
}

/* ---- ELF Parser & Shared Memory Setup ---- */

static int tu102_gsp_elf_section(const u8 *img, size_t img_len,
				 const char *name, const u8 **pdata, u64 *psize)
{
	const struct elf64_hdr *ehdr = (const struct elf64_hdr *)img;
	const struct elf64_shdr *shdr;
	const char *names;
	u16 i;

	if (img_len < sizeof(*ehdr) ||
	    memcmp(ehdr->e_ident, ELFMAG, SELFMAG) != 0 ||
	    ehdr->e_shoff + (u64)ehdr->e_shnum * sizeof(*shdr) > img_len ||
	    ehdr->e_shstrndx >= ehdr->e_shnum)
		return -EINVAL;

	shdr = (const struct elf64_shdr *)(img + ehdr->e_shoff);
	if ((u64)shdr[ehdr->e_shstrndx].sh_offset + shdr[ehdr->e_shstrndx].sh_size > img_len)
		return -EINVAL;
	names = (const char *)(img + shdr[ehdr->e_shstrndx].sh_offset);

	for (i = 0; i < ehdr->e_shnum; i++, shdr++) {
		const char *sname = names + shdr->sh_name;

		if (strcmp(sname, name) == 0 &&
		    (u64)shdr->sh_offset + shdr->sh_size <= img_len) {
			*pdata = img + shdr->sh_offset;
			*psize = shdr->sh_size;
			return 0;
		}
	}

	return -ENOENT;
}

static u64 tu102_gsp_vga_workspace_addr(struct tu102_dev *dev, u64 fb_size)
{
	u64 base = fb_size - 0x100000ULL;
	u32 val = ioread32(dev->bar0 + NV_PDISP_VGA_WORKSPACE_BASE);
	u64 addr;

	if ((val & 0xffff0000U) == 0xbadf0000U || !(val & 0x00000008U))
		return base;

	addr = (u64)(val & 0xffffff00U) << 8;
	if (addr < base || addr >= fb_size)
		return fb_size - 0x20000ULL;

	return addr;
}

static int tu102_gsp_shared_init(struct tu102_dev *dev)
{
	struct tu102_gsp_state *gsp = &dev->gsp;
	const u32 cmdq_sz = 0x40000U;
	const u32 msgq_sz = 0x40000U;
	struct r535_msgq_hdr *cmdq, *msgq;
	u64 *ptes;
	u32 i;
	int ret;

	gsp->shm_ptes_nr = (cmdq_sz + msgq_sz) >> GSP_PAGE_SHIFT;
	gsp->shm_ptes_nr += DIV_ROUND_UP(gsp->shm_ptes_nr * (u32)sizeof(u64),
					 GSP_PAGE_SIZE);
	gsp->shm_ptes_size = ALIGN(gsp->shm_ptes_nr * (u32)sizeof(u64),
				   GSP_PAGE_SIZE);

	ret = tu102_gsp_mem_alloc(dev, gsp->shm_ptes_size + cmdq_sz + msgq_sz,
				  &gsp->shm);
	if (ret)
		return ret;

	ptes = gsp->shm.data;
	gsp->cmdq_ptr = (u8 *)ptes + gsp->shm_ptes_size;
	gsp->msgq_ptr = (u8 *)gsp->cmdq_ptr + cmdq_sz;

	for (i = 0; i < gsp->shm_ptes_nr; i++)
		ptes[i] = (u64)gsp->shm.addr + ((u64)i << GSP_PAGE_SHIFT);

	cmdq = gsp->cmdq_ptr;
	cmdq->tx.version = 0;
	cmdq->tx.size = cmdq_sz;
	cmdq->tx.entry_off = GSP_PAGE_SIZE;
	cmdq->tx.msg_size = GSP_PAGE_SIZE;
	cmdq->tx.msg_count = (cmdq_sz - GSP_PAGE_SIZE) / GSP_PAGE_SIZE;
	cmdq->tx.write_ptr = 0;
	cmdq->tx.flags = 1;
	cmdq->tx.rx_hdr_off = offsetof(struct r535_msgq_hdr, rx.read_ptr);

	msgq = gsp->msgq_ptr;

	gsp->cmdq_cnt = cmdq->tx.msg_count;
	gsp->cmdq_wptr = &cmdq->tx.write_ptr;
	gsp->cmdq_rptr = &msgq->rx.read_ptr;
	gsp->msgq_cnt = cmdq->tx.msg_count;
	gsp->msgq_wptr = &msgq->tx.write_ptr;
	gsp->msgq_rptr = &cmdq->rx.read_ptr;
	return 0;
}

static int tu102_gsp_libos_and_meta_init(struct tu102_dev *dev)
{
	struct tu102_gsp_state *gsp = &dev->gsp;
	struct r535_libos_mem_region_init_arg *args;
	struct r535_gsp_arguments_cached *rmargs;
	struct r535_gsp_fw_wpr_meta *meta;
	int ret;

	ret = tu102_gsp_mem_alloc(dev, GSP_PAGE_SIZE, &gsp->libos);
	if (ret)
		return ret;
	ret = tu102_gsp_mem_alloc(dev, 0x10000U, &gsp->loginit);
	if (ret)
		return ret;
	ret = tu102_gsp_mem_alloc(dev, 0x10000U, &gsp->logintr);
	if (ret)
		return ret;
	ret = tu102_gsp_mem_alloc(dev, 0x10000U, &gsp->logrm);
	if (ret)
		return ret;
	ret = tu102_gsp_shared_init(dev);
	if (ret)
		return ret;
	ret = tu102_gsp_mem_alloc(dev, GSP_PAGE_SIZE, &gsp->rmargs);
	if (ret)
		return ret;
	ret = tu102_gsp_mem_alloc(dev, GSP_PAGE_SIZE, &gsp->wpr_meta);
	if (ret)
		return ret;

	args = gsp->libos.data;
	args[0].id8 = tu102_gsp_libos_id8("LOGINIT");
	args[0].pa = gsp->loginit.addr;
	args[0].size = gsp->loginit.size;
	args[0].kind = R535_LIBOS_MEMORY_REGION_CONTIGUOUS;
	args[0].loc = R535_LIBOS_MEMORY_REGION_LOC_SYSMEM;
	tu102_gsp_create_pte_array((u64 *)gsp->loginit.data + 1,
				   gsp->loginit.addr, gsp->loginit.size);

	args[1].id8 = tu102_gsp_libos_id8("LOGINTR");
	args[1].pa = gsp->logintr.addr;
	args[1].size = gsp->logintr.size;
	args[1].kind = R535_LIBOS_MEMORY_REGION_CONTIGUOUS;
	args[1].loc = R535_LIBOS_MEMORY_REGION_LOC_SYSMEM;
	tu102_gsp_create_pte_array((u64 *)gsp->logintr.data + 1,
				   gsp->logintr.addr, gsp->logintr.size);

	args[2].id8 = tu102_gsp_libos_id8("LOGRM");
	args[2].pa = gsp->logrm.addr;
	args[2].size = gsp->logrm.size;
	args[2].kind = R535_LIBOS_MEMORY_REGION_CONTIGUOUS;
	args[2].loc = R535_LIBOS_MEMORY_REGION_LOC_SYSMEM;
	tu102_gsp_create_pte_array((u64 *)gsp->logrm.data + 1,
				   gsp->logrm.addr, gsp->logrm.size);

	rmargs = gsp->rmargs.data;
	rmargs->msgq_init_args.shared_mem_phys_addr = gsp->shm.addr;
	rmargs->msgq_init_args.page_table_entry_count = gsp->shm_ptes_nr;
	rmargs->msgq_init_args.cmd_queue_offset =
		(u8 *)gsp->cmdq_ptr - (u8 *)gsp->shm.data;
	rmargs->msgq_init_args.stat_queue_offset =
		(u8 *)gsp->msgq_ptr - (u8 *)gsp->shm.data;

	args[3].id8 = tu102_gsp_libos_id8("RMARGS");
	args[3].pa = gsp->rmargs.addr;
	args[3].size = gsp->rmargs.size;
	args[3].kind = R535_LIBOS_MEMORY_REGION_CONTIGUOUS;
	args[3].loc = R535_LIBOS_MEMORY_REGION_LOC_SYSMEM;

	meta = gsp->wpr_meta.data;
	meta->magic = R535_GSP_FW_WPR_META_MAGIC;
	meta->revision = R535_GSP_FW_WPR_META_REVISION;
	meta->sysmem_addr_of_radix3_elf = gsp->radix3.lvl0.addr;
	meta->size_of_radix3_elf = gsp->elf_size;
	meta->sysmem_addr_of_bootloader = gsp->boot_fw.addr;
	meta->size_of_bootloader = gsp->boot_fw.size;
	meta->bootloader_code_offset = gsp->boot_code_offset;
	meta->bootloader_data_offset = gsp->boot_data_offset;
	meta->bootloader_manifest_offset = gsp->boot_manifest_offset;
	meta->sysmem_addr_of_signature = gsp->sig.addr;
	meta->size_of_signature = gsp->sig.size;
	meta->gsp_fw_rsvd_start = gsp->non_wpr_heap_addr;
	meta->non_wpr_heap_offset = gsp->non_wpr_heap_addr;
	meta->non_wpr_heap_size = gsp->non_wpr_heap_size;
	meta->gsp_fw_wpr_start = gsp->wpr2_addr;
	meta->gsp_fw_heap_offset = gsp->heap_addr;
	meta->gsp_fw_heap_size = gsp->heap_size;
	meta->gsp_fw_offset = gsp->elf_addr;
	meta->boot_bin_offset = gsp->boot_addr;
	meta->frts_offset = gsp->frts_addr;
	meta->frts_size = gsp->frts_size;
	meta->gsp_fw_wpr_end = ALIGN_DOWN(gsp->vga_ws_addr, 0x20000ULL);
	meta->fb_size = gsp->fb_size;
	meta->vga_workspace_offset = gsp->vga_ws_addr;
	meta->vga_workspace_size = gsp->vga_ws_size;
	return 0;
}

static void tu102_gsp_release_all(struct tu102_dev *dev)
{
	struct tu102_gsp_state *gsp = &dev->gsp;

	tu102_gsp_mem_free(dev, &gsp->mthdbuf);
	if (dev->gr_ctrl_cpu) {
		dma_free_coherent(&dev->pdev->dev, TU102_GR_CTRL_SIZE,
				  dev->gr_ctrl_cpu, dev->gr_ctrl_dma);
		dev->gr_ctrl_cpu = NULL;
	}
	tu102_qmd_ring_free(dev);
	tu102_ce_free_buffers(dev);

	tu102_gsp_mem_free(dev, &gsp->wpr_meta);
	tu102_gsp_mem_free(dev, &gsp->rmargs);
	tu102_gsp_mem_free(dev, &gsp->shm);
	tu102_gsp_mem_free(dev, &gsp->logrm);
	tu102_gsp_mem_free(dev, &gsp->logintr);
	tu102_gsp_mem_free(dev, &gsp->loginit);
	tu102_gsp_mem_free(dev, &gsp->libos);
	tu102_gsp_mem_free(dev, &gsp->boot_fw);
	tu102_gsp_radix3_free(dev, &gsp->radix3);
	tu102_gsp_mem_free(dev, &gsp->sig);
	tu102_gsp_sg_free(dev, &gsp->elf_sgt, &gsp->elf_sgt_valid);

	vfree(gsp->vbios.data);
	gsp->vbios.data = NULL;
	vfree(gsp->booter_unload_buf);
	gsp->booter_unload_buf = NULL;
	vfree(gsp->acr_bl_buf);
	gsp->acr_bl_buf = NULL;
}

/* ---- Phase G2: P0 Boost, VMM Promotion, Golden GR Init & Unified Compute Channel ---- */

#define TU102_GSP_GOLDEN_CH_BASE	0x02600000ULL
#define TU102_GSP_CTX_RW_BASE		0x04000000ULL
#define TU102_GSP_CTX_RW_LIMIT		0x0e000000ULL
#define TU102_GSP_CTX_RO_BASE		0x0e000000ULL
#define TU102_GSP_CTX_RO_LIMIT		0x10000000ULL
#define TU102_GSP_SERVER_RSVD_VA	0x600000000ULL

static int tu102_gsp_get_static_info(struct tu102_dev *dev)
{
	struct tu102_gsp_state *gsp = &dev->gsp;
	struct r535_gsp_rpc *msg = NULL;
	void *req;
	u32 pay_len;
	int ret;

	req = tu102_gsp_rpc_get(NV_VGPU_MSG_FUNCTION_GET_GSP_STATIC_INFO,
				R535_GSP_STATIC_CONFIG_SIZE);
	if (IS_ERR(req))
		return PTR_ERR(req);

	ret = tu102_gsp_rpc_call(dev, req, 5000U, &msg);
	if (ret)
		return ret;

	pay_len = msg->length - sizeof(*msg);
	if (pay_len < R535_GSP_STATIC_CONFIG_SIZE) {
		dev_err(&dev->pdev->dev,
			"GSP GET_GSP_STATIC_INFO short reply (%u < %u)\n",
			pay_len, R535_GSP_STATIC_CONFIG_SIZE);
		kvfree(msg);
		return -EIO;
	}

	memcpy(&gsp->bar1_pde_base,
	       msg->data + R535_GSP_STATIC_OFF_BAR1_PDE, sizeof(u64));
	memcpy(&gsp->bar2_pde_base,
	       msg->data + R535_GSP_STATIC_OFF_BAR2_PDE, sizeof(u64));
	memcpy(&gsp->h_internal_client,
	       msg->data + R535_GSP_STATIC_OFF_HCLIENT, sizeof(u32));
	memcpy(&gsp->h_internal_device,
	       msg->data + R535_GSP_STATIC_OFF_HDEV, sizeof(u32));
	memcpy(&gsp->h_internal_subdevice,
	       msg->data + R535_GSP_STATIC_OFF_HSUBDEV, sizeof(u32));
	kvfree(msg);

	dev_info(&dev->pdev->dev,
		 "GSP StaticInfo: int_cli=0x%08x int_dev=0x%08x int_sub=0x%08x bar1_pdb=0x%llx bar2_pdb=0x%llx\n",
		 gsp->h_internal_client, gsp->h_internal_device,
		 gsp->h_internal_subdevice, gsp->bar1_pde_base,
		 gsp->bar2_pde_base);
	if (!gsp->h_internal_client || !gsp->h_internal_subdevice)
		return -EIO;
	return 0;
}

static int tu102_gsp_alloc_root_device(struct tu102_dev *dev)
{
	struct tu102_gsp_state *gsp = &dev->gsp;
	struct r535_nv0000_alloc_params cli = {};
	struct r535_nv0080_alloc_params devp = {};
	struct r535_nv2080_alloc_params subp = {};
	int ret;

	cli.h_client = 0xc1d00001U;
	cli.process_id = ~0U;
	ret = tu102_gsp_rm_alloc(dev, cli.h_client, cli.h_client,
				 cli.h_client, NV01_ROOT, &cli, sizeof(cli));
	if (ret)
		return ret;
	gsp->h_client = cli.h_client;

	devp.h_client_share = gsp->h_client;
	ret = tu102_gsp_rm_alloc(dev, gsp->h_client, gsp->h_client,
				 0xde1d0000U, NV01_DEVICE_0,
				 &devp, sizeof(devp));
	if (ret)
		return ret;
	gsp->h_device = 0xde1d0000U;

	subp.sub_device_id = 0U;
	ret = tu102_gsp_rm_alloc(dev, gsp->h_client, gsp->h_device,
				 0x5d1d0000U, NV20_SUBDEVICE_0,
				 &subp, sizeof(subp));
	if (ret)
		return ret;
	gsp->h_subdevice = 0x5d1d0000U;
	return 0;
}

static void tu102_gsp_apply_p0_boost(struct tu102_dev *dev)
{
	struct tu102_gsp_state *gsp = &dev->gsp;
	struct r535_nv2080_perf_boost_params boost = {
		.flags = NV2080_CTRL_PERF_BOOST_FLAGS_CMD_BOOST_TO_MAX,
		.duration = NV2080_CTRL_PERF_BOOST_DURATION_INFINITE,
	};
	u16 lnksta = 0;
	int ret;

	ret = tu102_gsp_rm_ctrl(dev, gsp->h_client, gsp->h_subdevice,
				NV2080_CTRL_CMD_PERF_BOOST,
				&boost, sizeof(boost));
	if (ret) {
		boost.duration = NV2080_CTRL_PERF_BOOST_DURATION_MAX;
		ret = tu102_gsp_rm_ctrl(dev, gsp->h_client, gsp->h_subdevice,
					NV2080_CTRL_CMD_PERF_BOOST,
					&boost, sizeof(boost));
	}

	if (ret == 0)
		gsp->boost_active = true;
	else
		dev_warn(&dev->pdev->dev,
			 "GSP PERF_BOOST failed (%d), continuing anyway\n", ret);

	(void)pcie_capability_read_word(dev->pdev, PCI_EXP_LNKSTA, &lnksta);
	dev_info(&dev->pdev->dev,
		 "GSP Post-Boost: active=%d PCIe=Gen%u x%u 0x137044=0x%08x 0x132000=0x%08x 0x132004=0x%08x\n",
		 gsp->boost_active, lnksta & PCI_EXP_LNKSTA_CLS,
		 (lnksta & PCI_EXP_LNKSTA_NLW) >> PCI_EXP_LNKSTA_NLW_SHIFT,
		 ioread32(dev->bar0 + 0x137044U),
		 ioread32(dev->bar0 + 0x132000U),
		 ioread32(dev->bar0 + 0x132004U));
}

static int tu102_gsp_build_vmm(struct tu102_dev *dev)
{
	u32 orig_win, p;
	int ret;

	if (!dev->gr_ctrl_cpu) {
		dev->gr_ctrl_cpu = dma_alloc_coherent(&dev->pdev->dev,
						      TU102_GR_CTRL_SIZE,
						      &dev->gr_ctrl_dma,
						      GFP_KERNEL);
		if (!dev->gr_ctrl_cpu)
			return -ENOMEM;
	}

	ret = tu102_ce_alloc_data_buffers(dev);
	if (ret)
		return ret;

	ret = tu102_qmd_ring_alloc(dev);
	if (ret)
		return ret;

	mutex_lock(&dev->pramin_lock);
	orig_win = ioread32(dev->bar0 + NV_PBUS_BAR0_WINDOW);
	tu102_pramin_set_window(dev, TU102_GR_BASE);

	tu102_pramin_zero_4k_win(dev, TU102_GR_INST_ADDR);
	tu102_pramin_zero_4k_win(dev, TU102_GR_GOLD_INST_ADDR);
	tu102_pramin_zero_4k_win(dev, TU102_GR_PD3_ADDR);
	tu102_pramin_zero_4k_win(dev, TU102_GR_PD2_ADDR);
	tu102_pramin_zero_4k_win(dev, TU102_GR_PD1_ADDR);
	tu102_pramin_zero_4k_win(dev, TU102_GR_PD0_ADDR);
	tu102_pramin_zero_4k_win(dev, TU102_GR_PT0_ADDR);
	tu102_pramin_zero_4k_win(dev, TU102_GR_USERD_ADDR);
	tu102_pramin_zero_4k_win(dev, TU102_GR_PT3_ADDR);
	tu102_pramin_zero_4k_win(dev, TU102_GR_PT4_ADDR);

	tu102_pramin_write64_win(dev, TU102_GR_PD3_ADDR,
				 tu102_ver2_pde(TU102_GR_PD2_ADDR));
	tu102_pramin_write64_win(dev, TU102_GR_PD2_ADDR,
				 tu102_ver2_pde(TU102_GR_PD1_ADDR));

	/* PT0: 64 x 4 KiB pages for 256 KiB gr_ctrl_buf @ VA 0x00000000 */
	for (p = 0; p < (TU102_GR_CTRL_SIZE / SZ_4K); p++) {
		tu102_pramin_write64_win(dev, TU102_GR_PT0_ADDR + (u64)p * 8ULL,
					 tu102_ver2_sys_pte(dev->gr_ctrl_dma +
							    (u64)p * SZ_4K));
	}

	tu102_mmu_write_qmd_ring_pts_win(dev, TU102_GR_PT3_ADDR,
					 TU102_GR_PT4_ADDR);

	/* Reuse TU102_CH_BASE PT1/PT2 pages for 4 MiB CE staging @ VA 0x00200000 */
	tu102_pramin_set_window(dev, TU102_CH_BASE);
	tu102_pramin_zero_4k_win(dev, TU102_CH_PT1_ADDR);
	tu102_pramin_zero_4k_win(dev, TU102_CH_PT2_ADDR);
	tu102_mmu_write_ce_pts_win(dev, TU102_CH_PT1_ADDR, TU102_CH_PT2_ADDR);

	/* Map RW/RO PRIV GR ctx pools [0x04000000, 0x10000000) + user VRAM [0x10000000, vram-256M) */
	tu102_mmu_map_vram_huge_win(dev, TU102_GR_PD1_ADDR,
				    TU102_GR_PD0_POOL_BASE, TU102_GR_PT0_ADDR,
				    TU102_CH_PT1_ADDR, TU102_CH_PT2_ADDR,
				    TU102_GR_PT3_ADDR, TU102_GR_PT4_ADDR, true);

	(void)ioread32(dev->bar0 + NV_PBUS_BAR0_WINDOW);
	tu102_pramin_restore_window(dev, orig_win);
	mutex_unlock(&dev->pramin_lock);

	ret = tu102_bar1_fb_flush(dev);
	if (ret)
		return ret;
	return tu102_vmm_flush_pdb(dev, TU102_GR_PD3_ADDR, false);
}

static int tu102_gsp_promote_vmm(struct tu102_dev *dev)
{
	struct tu102_gsp_state *gsp = &dev->gsp;
	struct r535_nv_vaspace_alloc_params vasp = {};
	struct r535_nv90f1_copy_server_rsvd_pdes rsvd = {};
	int ret;

	vasp.index = NV_VASPACE_ALLOCATION_INDEX_GPU_NEW;
	ret = tu102_gsp_rm_alloc(dev, gsp->h_client, gsp->h_device,
				 0x90f10000U, FERMI_VASPACE_A,
				 &vasp, sizeof(vasp));
	if (ret)
		return ret;
	gsp->h_vaspace = 0x90f10000U;

	rsvd.page_size = 0x20000000ULL;
	rsvd.virt_addr_lo = TU102_GSP_SERVER_RSVD_VA;
	rsvd.virt_addr_hi = TU102_GSP_SERVER_RSVD_VA + 0x1fffffffULL;
	rsvd.num_levels_to_copy = 3U;

	rsvd.levels[0].phys_address = TU102_GR_PD3_ADDR;
	rsvd.levels[0].size = 0x20ULL;
	rsvd.levels[0].aperture = 1U;
	rsvd.levels[0].page_shift = 0x2fU;

	rsvd.levels[1].phys_address = TU102_GR_PD2_ADDR;
	rsvd.levels[1].size = 0x1000ULL;
	rsvd.levels[1].aperture = 1U;
	rsvd.levels[1].page_shift = 0x26U;

	rsvd.levels[2].phys_address = TU102_GR_PD1_ADDR;
	rsvd.levels[2].size = 0x1000ULL;
	rsvd.levels[2].aperture = 1U;
	rsvd.levels[2].page_shift = 0x1dU;

	ret = tu102_gsp_rm_ctrl(dev, gsp->h_client, gsp->h_vaspace,
				NV90F1_CTRL_CMD_VASPACE_COPY_SERVER_RESERVED_PDES,
				&rsvd, sizeof(rsvd));
	if (ret)
		return ret;

	ret = tu102_bar1_fb_flush(dev);
	if (ret)
		return ret;
	return tu102_vmm_flush_pdb(dev, TU102_GR_PD3_ADDR, false);
}

static int tu102_gsp_query_gr_ctxbufs(struct tu102_dev *dev)
{
	struct tu102_gsp_state *gsp = &dev->gsp;
	static const struct {
		u32  id0;
		u16  id1;
		bool global;
		bool init;
		bool ro;
	} map[] = {
		{ R535_GR_CTX_ENG_ID_GRAPHICS,		R535_PROMOTE_CTX_BUFFER_ID_MAIN,			false, true,  false },
		{ R535_GR_CTX_ENG_ID_PATCH,		R535_PROMOTE_CTX_BUFFER_ID_PATCH,			false, true,  false },
		{ R535_GR_CTX_ENG_ID_BUNDLE_CB,		R535_PROMOTE_CTX_BUFFER_ID_BUFFER_BUNDLE_CB,		true,  false, false },
		{ R535_GR_CTX_ENG_ID_PAGEPOOL,		R535_PROMOTE_CTX_BUFFER_ID_PAGEPOOL,			true,  false, false },
		{ R535_GR_CTX_ENG_ID_ATTRIBUTE_CB,	R535_PROMOTE_CTX_BUFFER_ID_ATTRIBUTE_CB,		true,  false, false },
		{ R535_GR_CTX_ENG_ID_RTV_CB_GLOBAL,	R535_PROMOTE_CTX_BUFFER_ID_RTV_CB_GLOBAL,		true,  false, false },
		{ R535_GR_CTX_ENG_ID_FECS_EVENT,	R535_PROMOTE_CTX_BUFFER_ID_FECS_EVENT,			true,  true,  false },
		{ R535_GR_CTX_ENG_ID_PRIV_ACCESS_MAP,	R535_PROMOTE_CTX_BUFFER_ID_PRIV_ACCESS_MAP,		true,  true,  true  },
	};
	struct r535_gr_ctx_buffers_info_params *info;
	u32 i;
	int ret;

	info = kzalloc(sizeof(*info), GFP_KERNEL);
	if (!info)
		return -ENOMEM;

	ret = tu102_gsp_rm_ctrl(dev, gsp->h_internal_client,
				gsp->h_internal_subdevice,
				NV2080_CTRL_CMD_INTERNAL_STATIC_KGR_GET_CONTEXT_BUFFERS_INFO,
				info, sizeof(*info));
	if (ret) {
		kfree(info);
		return ret;
	}

	gsp->gr_ctxbuf_nr = 0;
	for (i = 0; i < R535_GR_CTX_ENG_ID_COUNT; i++) {
		u32 size = info->engines[0].engine[i].size;
		u8 page, align;
		size_t id;

		for (id = 0; id < ARRAY_SIZE(map); id++) {
			if (map[id].id0 == i)
				break;
		}
		if (id >= ARRAY_SIZE(map) || !size)
			continue;

		if (map[id].id1 == R535_PROMOTE_CTX_BUFFER_ID_MAIN) {
			gsp->gr_main_ctx_size = size;
			size = ALIGN(size, 0x1000U) + 64U * 0x1000U;
		}

		if (size >= (1U << 21))
			page = 21;
		else if (size >= (1U << 16))
			page = 16;
		else
			page = 12;

		if (map[id].id1 == R535_PROMOTE_CTX_BUFFER_ID_ATTRIBUTE_CB)
			align = (u8)order_base_2(size);
		else
			align = page;

		if (gsp->gr_ctxbuf_nr >= ARRAY_SIZE(gsp->gr_ctxbuf))
			continue;

		gsp->gr_ctxbuf[gsp->gr_ctxbuf_nr].buffer_id = map[id].id1;
		gsp->gr_ctxbuf[gsp->gr_ctxbuf_nr].size = size;
		gsp->gr_ctxbuf[gsp->gr_ctxbuf_nr].page = page;
		gsp->gr_ctxbuf[gsp->gr_ctxbuf_nr].align = align;
		gsp->gr_ctxbuf[gsp->gr_ctxbuf_nr].global = map[id].global;
		gsp->gr_ctxbuf[gsp->gr_ctxbuf_nr].init = map[id].init;
		gsp->gr_ctxbuf[gsp->gr_ctxbuf_nr].ro = map[id].ro;
		gsp->gr_ctxbuf[gsp->gr_ctxbuf_nr].global_pa = 0;
		gsp->gr_ctxbuf_nr++;

		if (map[id].id1 == R535_PROMOTE_CTX_BUFFER_ID_PRIV_ACCESS_MAP &&
		    gsp->gr_ctxbuf_nr < ARRAY_SIZE(gsp->gr_ctxbuf)) {
			gsp->gr_ctxbuf[gsp->gr_ctxbuf_nr] =
				gsp->gr_ctxbuf[gsp->gr_ctxbuf_nr - 1];
			gsp->gr_ctxbuf[gsp->gr_ctxbuf_nr].buffer_id =
				R535_PROMOTE_CTX_BUFFER_ID_UNRESTRICTED_PRIV_ACCESS_MAP;
			gsp->gr_ctxbuf_nr++;
		}
	}

	kfree(info);
	if (!gsp->gr_ctxbuf_nr)
		return -EINVAL;

	dev_info(&dev->pdev->dev,
		 "GSP GR ctxbufs: count=%d main_ctx=0x%x\n",
		 gsp->gr_ctxbuf_nr, gsp->gr_main_ctx_size);
	return 0;
}

static int tu102_gsp_alloc_ctx_vram(struct tu102_dev *dev, u32 size, u8 page,
				    u8 align, bool ro, bool zero_init,
				    u64 *pa_out)
{
	struct tu102_gsp_state *gsp = &dev->gsp;
	u64 align_bytes = 1ULL << max_t(u8, align, page);
	u64 alloc_bytes = ALIGN((u64)size, 1ULL << page);
	u64 *cursor = ro ? &gsp->gr_ctx_ro_cursor : &gsp->gr_ctx_rw_cursor;
	u64 limit = ro ? TU102_GSP_CTX_RO_LIMIT : TU102_GSP_CTX_RW_LIMIT;
	u64 pa = ALIGN(*cursor, align_bytes);

	if (pa + alloc_bytes > limit) {
		dev_err(&dev->pdev->dev,
			"GSP GR ctx VRAM pool exhausted (ro=%d cur=0x%llx sz=0x%llx)\n",
			ro, pa, alloc_bytes);
		return -ENOMEM;
	}

	*cursor = pa + alloc_bytes;
	if (zero_init)
		tu102_acr_vram_zero(dev, pa, (size_t)alloc_bytes);

	*pa_out = pa;
	return 0;
}

static int tu102_gsp_gr_promote_ctx(struct tu102_dev *dev, bool golden,
				    u32 h_chan)
{
	struct tu102_gsp_state *gsp = &dev->gsp;
	struct r535_nv2080_promote_ctx_params *ctrl;
	bool flushed = false;
	int i, ret;

	ctrl = kzalloc(sizeof(*ctrl), GFP_KERNEL);
	if (!ctrl)
		return -ENOMEM;

	ctrl->engine_type = NV2080_ENGINE_TYPE_GR0;
	ctrl->h_chan_client = gsp->h_client;
	ctrl->h_object = h_chan;

	for (i = 0; i < gsp->gr_ctxbuf_nr; i++) {
		struct tu102_gsp_gr_ctxbuf *buf = &gsp->gr_ctxbuf[i];
		struct r535_nv2080_promote_ctx_entry *entry =
			&ctrl->promote_entry[ctrl->entry_count];
		const bool alloc = golden || !buf->global;
		u64 pa = 0;

		entry->buffer_id = buf->buffer_id;
		entry->b_initialize = (buf->init && alloc) ? 1 : 0;

		if (alloc) {
			ret = tu102_gsp_alloc_ctx_vram(dev, buf->size, buf->page,
						       buf->align, buf->ro,
						       buf->init, &pa);
			if (ret) {
				kfree(ctrl);
				return ret;
			}
			if (buf->init)
				flushed = true;
			if (golden)
				buf->global_pa = pa;
			if (buf->buffer_id == R535_PROMOTE_CTX_BUFFER_ID_PRIV_ACCESS_MAP)
				entry->b_nonmapped = 1;
		} else {
			if (buf->buffer_id ==
			    R535_PROMOTE_CTX_BUFFER_ID_UNRESTRICTED_PRIV_ACCESS_MAP)
				continue;
			pa = buf->global_pa;
		}

		if (!entry->b_nonmapped)
			entry->gpu_virt_addr = pa;

		if (entry->b_initialize) {
			entry->gpu_phys_addr = pa;
			entry->size = buf->size;
			entry->phys_attr = 4U;
		}

		ctrl->entry_count++;
	}

	if (flushed) {
		ret = tu102_bar1_fb_flush(dev);
		if (ret) {
			kfree(ctrl);
			return ret;
		}
	}

	ret = tu102_gsp_rm_ctrl(dev, gsp->h_client, gsp->h_subdevice,
				NV2080_CTRL_CMD_GPU_PROMOTE_CTX,
				ctrl, sizeof(*ctrl));
	kfree(ctrl);
	return ret;
}

static void tu102_gsp_fill_chan_params(struct r535_nv_channel_alloc_params *p,
				       u32 h_vaspace, u64 gp_offset,
				       u32 gp_entries, u64 inst_pa,
				       u64 userd_pa, u64 mthdbuf_addr,
				       u32 mthdbuf_size, u32 mthdbuf_as)
{
	memset(p, 0, sizeof(*p));
	p->gp_fifo_offset = gp_offset;
	p->gp_fifo_entries = gp_entries;
	p->flags = R535_NVOS04_FLAGS_CHANNEL_TYPE_PHYSICAL |
		   R535_NVOS04_FLAGS_PRIVILEGED_CHANNEL_TRUE |
		   R535_NVOS04_FLAGS_CHANNEL_USERD_INDEX_PAGE_FIXED_TRUE;
	p->h_vaspace = h_vaspace;
	p->engine_type = NV2080_ENGINE_TYPE_GR0;

	p->instance_mem.base = inst_pa;
	p->instance_mem.size = 0x1000ULL;
	p->instance_mem.address_space = 2U;
	p->instance_mem.cache_attrib = 1U;

	p->userd_mem.base = userd_pa;
	p->userd_mem.size = 0x200ULL;
	p->userd_mem.address_space = 2U;
	p->userd_mem.cache_attrib = 1U;

	p->ramfc_mem.base = inst_pa;
	p->ramfc_mem.size = 0x200ULL;
	p->ramfc_mem.address_space = 2U;
	p->ramfc_mem.cache_attrib = 1U;

	p->mthdbuf_mem.base = mthdbuf_addr;
	p->mthdbuf_mem.size = mthdbuf_size;
	p->mthdbuf_mem.address_space = mthdbuf_as;
	p->mthdbuf_mem.cache_attrib = (mthdbuf_as == 2U) ? 1U : 0U;

	p->internal_flags = R535_KCHAN_INTERNALFLAGS_PRIVILEGE_ADMIN |
			    R535_KCHAN_INTERNALFLAGS_ERR_NOTIF_NONE |
			    R535_KCHAN_INTERNALFLAGS_ECC_ERR_NOTIF_NONE;
}

static int tu102_gsp_golden_gr_init(struct tu102_dev *dev)
{
	struct tu102_gsp_state *gsp = &dev->gsp;
	struct r535_nv_channel_alloc_params *ch;
	const u32 h_gold_chan = 0xf1f00001U;
	const u32 h_3d = 0x97000000U;
	int ret;

	ch = kzalloc(sizeof(*ch), GFP_KERNEL);
	if (!ch)
		return -ENOMEM;

	tu102_acr_vram_zero(dev, TU102_GSP_GOLDEN_CH_BASE, 0x8000U);
	ret = tu102_bar1_fb_flush(dev);
	if (ret)
		goto out_free_struct;

	tu102_gsp_fill_chan_params(ch, gsp->h_vaspace, 0ULL,
				   TU102_GR_GPFIFO_ENTRIES,
				   TU102_GSP_GOLDEN_CH_BASE,
				   TU102_GSP_GOLDEN_CH_BASE + 0x1000ULL,
				   TU102_GSP_GOLDEN_CH_BASE + 0x2000ULL,
				   0x5000U, 2U);

	ret = tu102_gsp_rm_alloc(dev, gsp->h_client, gsp->h_device,
				 h_gold_chan, TURING_CHANNEL_GPFIFO_A,
				 ch, sizeof(*ch));
	if (ret)
		goto out_free_struct;

	ret = tu102_gsp_gr_promote_ctx(dev, true, h_gold_chan);
	if (ret)
		goto out_free_chan;

	ret = tu102_gsp_rm_alloc(dev, gsp->h_client, h_gold_chan,
				 h_3d, TURING_A, NULL, 0U);
	if (ret)
		goto out_free_chan;

	tu102_gsp_rm_free(dev, gsp->h_client, h_3d);

out_free_chan:
	tu102_gsp_rm_free(dev, gsp->h_client, h_gold_chan);
out_free_struct:
	kfree(ch);
	return ret;
}

static int tu102_gsp_alloc_compute_channel(struct tu102_dev *dev)
{
	struct tu102_gsp_state *gsp = &dev->gsp;
	struct r535_nv2080_ce_mthdbuf_size_params msz = {};
	struct r535_nv_channel_alloc_params *ch;
	struct r535_nva06f_bind_params bindp = {};
	struct r535_nva06f_schedule_params schedp = {};
	struct r535_nvc36f_work_submit_token_params tokp = {};
	struct r535_nvc0b5_alloc_params cep = {};
	int ret;

	if (tu102_gsp_rm_ctrl(dev, gsp->h_internal_client,
			      gsp->h_internal_subdevice,
			      NV2080_CTRL_CMD_CE_GET_FAULT_METHOD_BUFFER_SIZE,
			      &msz, sizeof(msz)) == 0 && msz.size)
		gsp->mthdbuf_size = msz.size;
	else
		gsp->mthdbuf_size = 0x5000U;

	ret = tu102_gsp_mem_alloc(dev, gsp->mthdbuf_size, &gsp->mthdbuf);
	if (ret)
		return ret;

	ch = kzalloc(sizeof(*ch), GFP_KERNEL);
	if (!ch)
		return -ENOMEM;

	tu102_acr_vram_zero(dev, TU102_GR_INST_ADDR, SZ_4K);
	tu102_acr_vram_zero(dev, TU102_GR_USERD_ADDR, SZ_4K);
	memset(dev->gr_ctrl_cpu, 0, TU102_GR_CTRL_SIZE);
	ret = tu102_bar1_fb_flush(dev);
	if (ret) {
		kfree(ch);
		return ret;
	}

	tu102_gsp_fill_chan_params(ch, gsp->h_vaspace, 0ULL,
				   TU102_GR_GPFIFO_ENTRIES,
				   TU102_GR_INST_ADDR, TU102_GR_USERD_ADDR,
				   gsp->mthdbuf.addr, gsp->mthdbuf_size, 1U);

	ret = tu102_gsp_rm_alloc(dev, gsp->h_client, gsp->h_device,
				 0xf1f00000U, TURING_CHANNEL_GPFIFO_A,
				 ch, sizeof(*ch));
	kfree(ch);
	if (ret)
		return ret;
	gsp->h_chan = 0xf1f00000U;

	ret = tu102_gsp_gr_promote_ctx(dev, false, gsp->h_chan);
	if (ret)
		return ret;

	bindp.engine_type = NV2080_ENGINE_TYPE_GR0;
	ret = tu102_gsp_rm_ctrl(dev, gsp->h_client, gsp->h_chan,
				NVA06F_CTRL_CMD_BIND, &bindp, sizeof(bindp));
	if (ret)
		return ret;

	schedp.b_enable = 1U;
	ret = tu102_gsp_rm_ctrl(dev, gsp->h_client, gsp->h_chan,
				NVA06F_CTRL_CMD_GPFIFO_SCHEDULE,
				&schedp, sizeof(schedp));
	if (ret)
		return ret;

	ret = tu102_gsp_rm_ctrl(dev, gsp->h_client, gsp->h_chan,
				NVC36F_CTRL_CMD_GPFIFO_GET_WORK_SUBMIT_TOKEN,
				&tokp, sizeof(tokp));
	if (ret)
		return ret;
	gsp->work_submit_token = tokp.work_submit_token;

	ret = tu102_gsp_rm_alloc(dev, gsp->h_client, gsp->h_chan,
				 0xc5c00000U, TURING_COMPUTE_A, NULL, 0U);
	if (ret)
		return ret;
	gsp->h_compute = 0xc5c00000U;

	cep.version = 1U;
	cep.engine_type = NV2080_ENGINE_TYPE_COPY0;
	ret = tu102_gsp_rm_alloc(dev, gsp->h_client, gsp->h_chan,
				 0xc5b50000U, TURING_DMA_COPY_A,
				 &cep, sizeof(cep));
	if (ret)
		return ret;
	gsp->h_ce = 0xc5b50000U;

	dev->gr_doorbell_token = gsp->work_submit_token;
	dev->gr_gp_put = 0;
	dev->gr_pb_dword = 0;
	dev->gr_fence = 0;
	dev->gr_synced_fence = 0;
	dev->gr_pending = false;
	dev->gr_bound = true;

	ret = tu102_gr_init_compute_pb(dev);
	if (ret) {
		dev->gr_bound = false;
		return ret;
	}

	tu102_acr_vram_zero(dev, TU102_GR_SLM_VA, SZ_64K);
	ret = tu102_gr_submit_ce_copy(dev, TU102_GR_SLM_VA,
				      TU102_GR_SLM_VA + 0x100ULL, 64U, 1U);
	if (ret) {
		dev_warn(&dev->pdev->dev,
			 "GSP GRCE 0xc5b5 scratch self-test failed: %d\n", ret);
		dev->gr_bound = false;
		return ret;
	}

	dev->ce_ready = true;
	dev->ce_on_gr_chan = true;
	ret = tu102_run_ce_selftest(dev);
	if (ret) {
		dev_warn(&dev->pdev->dev,
			 "GSP CE 64 KiB H2D+D2H self-test failed: %d\n", ret);
		dev->ce_ready = false;
		dev->ce_on_gr_chan = false;
		dev->gr_bound = false;
		return ret;
	}

	dev->ce_found = true;
	dev->ce_runlist = 0U;
	dev->gr_found = true;
	dev->gr_runlist = 0U;
	dev->compute_ready = true;
	dev->acr.acr_ready = true;
	dev->acr.fecs_ready = true;
	dev->acr.fecs_ctx_size = gsp->gr_main_ctx_size;
	dev->acr.wpr_start = gsp->wpr2_addr;
	dev->acr.wpr_end = gsp->wpr2_addr + gsp->wpr2_size;

	dev_info(&dev->pdev->dev,
		 "GSP-RM Compute+GRCE Channel READY (token=0x%08x main_ctx=0x%x fence=%u mthdbuf=0x%x)\n",
		 gsp->work_submit_token, gsp->gr_main_ctx_size,
		 dev->gr_fence, gsp->mthdbuf_size);
	return 0;
}

static int tu102_gsp_setup_compute(struct tu102_dev *dev)
{
	struct tu102_gsp_state *gsp = &dev->gsp;
	int ret;

	if (!gsp->running)
		return -ENODEV;

	gsp->gr_ctx_rw_cursor = TU102_GSP_CTX_RW_BASE;
	gsp->gr_ctx_ro_cursor = TU102_GSP_CTX_RO_BASE;

	ret = tu102_gsp_get_static_info(dev);
	if (ret)
		return ret;

	ret = tu102_gsp_alloc_root_device(dev);
	if (ret)
		return ret;

	tu102_gsp_apply_p0_boost(dev);

	ret = tu102_gsp_build_vmm(dev);
	if (ret)
		return ret;

	ret = tu102_gsp_promote_vmm(dev);
	if (ret)
		return ret;

	ret = tu102_gsp_query_gr_ctxbufs(dev);
	if (ret)
		return ret;

	ret = tu102_gsp_golden_gr_init(dev);
	if (ret)
		return ret;

	return tu102_gsp_alloc_compute_channel(dev);
}

static void tu102_gsp_dump_diag(struct tu102_dev *dev)
{
	struct tu102_gsp_state *gsp = &dev->gsp;

	dev_err(&dev->pdev->dev,
		"GSP DIAG: GSP_CPUCTL=0x%08x RISCV_CPUCTL=0x%08x MBOX0=0x%08x MBOX1=0x%08x\n",
		tu102_flcn_rd32(dev, NV_PGSP_FALCON_BASE, NV_FALCON_CPUCTL),
		ioread32(dev->bar0 + NV_PGSP_RISCV_CPUCTL),
		tu102_flcn_rd32(dev, NV_PGSP_FALCON_BASE, NV_FALCON_MAILBOX0),
		tu102_flcn_rd32(dev, NV_PGSP_FALCON_BASE, NV_FALCON_MAILBOX1));
	dev_err(&dev->pdev->dev,
		"GSP DIAG: WPR2_LO=0x%08x WPR2_HI=0x%08x cmdq(w=%u r=%u) msgq(w=%u r=%u) loginit_put=0x%llx\n",
		ioread32(dev->bar0 + NV_PFB_PRI_MMU_WPR2_ADDR_LO),
		ioread32(dev->bar0 + NV_PFB_PRI_MMU_WPR2_ADDR_HI),
		gsp->cmdq_wptr ? *gsp->cmdq_wptr : 0U,
		gsp->cmdq_rptr ? *gsp->cmdq_rptr : 0U,
		gsp->msgq_wptr ? *gsp->msgq_wptr : 0U,
		gsp->msgq_rptr ? *gsp->msgq_rptr : 0U,
		gsp->loginit.data ? *(u64 *)gsp->loginit.data : 0ULL);
}

/* ---- Public Entrypoints (tu102_gsp_init / tu102_gsp_fini) ---- */

static int tu102_gsp_init(struct tu102_dev *dev)
{
	struct tu102_gsp_state *gsp = &dev->gsp;
	const struct firmware *fw_gsp = NULL, *fw_bload = NULL;
	const struct firmware *fw_bunload = NULL, *fw_bl = NULL;
	const struct firmware *fw_acr_bl = NULL;
	const struct tu102_nvfw_bin_hdr *bl_hdr;
	const struct r535_rm_riscv_ucode_desc *bl_desc;
	const u8 *elf_data = NULL, *sig_data = NULL;
	u64 elf_sz = 0, sig_sz = 0, fb_gb;
	u32 pmc_before, pmc_after, temp_raw = 0;
	u16 lnksta = 0;
	s32 temp_mc;
	bool temp_valid = false;
	int ret;

	tu102_gsp_check_abi();
	memset(gsp, 0, sizeof(*gsp));
	mutex_init(&gsp->rpc_lock);

	pmc_before = ioread32(dev->bar0 + NV_PMC_ENABLE);
	iowrite32(0xffffffffU, dev->bar0 + NV_PMC_ENABLE);
	pmc_after = ioread32(dev->bar0 + NV_PMC_ENABLE);
	udelay(20);
	dev_info(&dev->pdev->dev,
		 "GSP-RM(535.113.01): NV_PMC_ENABLE 0x%08x -> 0x%08x\n",
		 pmc_before, pmc_after);

	if (ioread32(dev->bar0 + NV_PFB_PRI_MMU_WPR2_ADDR_HI) != 0U) {
		dev_warn(&dev->pdev->dev,
			 "GSP-RM: stale WPR2 present (LO=0x%08x HI=0x%08x), attempting boot anyway\n",
			 ioread32(dev->bar0 + NV_PFB_PRI_MMU_WPR2_ADDR_LO),
			 ioread32(dev->bar0 + NV_PFB_PRI_MMU_WPR2_ADDR_HI));
	}

	ret = request_firmware(&fw_gsp,
			       "nvidia/tu102/gsp/gsp-535.113.01.bin",
			       &dev->pdev->dev);
	if (ret)
		goto err_fw;
	ret = request_firmware(&fw_bload,
			       "nvidia/tu102/gsp/booter_load-535.113.01.bin",
			       &dev->pdev->dev);
	if (ret)
		goto err_fw;
	ret = request_firmware(&fw_bunload,
			       "nvidia/tu102/gsp/booter_unload-535.113.01.bin",
			       &dev->pdev->dev);
	if (ret)
		goto err_fw;
	ret = request_firmware(&fw_bl,
			       "nvidia/tu102/gsp/bootloader-535.113.01.bin",
			       &dev->pdev->dev);
	if (ret)
		goto err_fw;
	ret = request_firmware(&fw_acr_bl,
			       "nvidia/tu102/acr/bl.bin",
			       &dev->pdev->dev);
	if (ret)
		goto err_fw;

	gsp->booter_unload_buf = vmalloc(fw_bunload->size);
	gsp->acr_bl_buf = vmalloc(fw_acr_bl->size);
	if (!gsp->booter_unload_buf || !gsp->acr_bl_buf) {
		ret = -ENOMEM;
		goto err_fw;
	}
	memcpy(gsp->booter_unload_buf, fw_bunload->data, fw_bunload->size);
	gsp->booter_unload_size = fw_bunload->size;
	memcpy(gsp->acr_bl_buf, fw_acr_bl->data, fw_acr_bl->size);
	gsp->acr_bl_size = fw_acr_bl->size;

	/* Parse gsp-535.113.01.bin ELF sections */
	ret = tu102_gsp_elf_section(fw_gsp->data, fw_gsp->size, ".fwimage",
				    &elf_data, &elf_sz);
	if (ret)
		goto err_fw;
	ret = tu102_gsp_sg_alloc(dev, ALIGN(elf_sz, PAGE_SIZE), &gsp->elf_sgt,
				 &gsp->elf_sgt_valid);
	if (ret)
		goto err_fw;
	tu102_gsp_sg_copy_from(dev, &gsp->elf_sgt, elf_data, elf_sz);
	gsp->elf_len = elf_sz;

	ret = tu102_gsp_elf_section(fw_gsp->data, fw_gsp->size,
				    ".fwsignature_tu10x", &sig_data, &sig_sz);
	if (ret)
		goto err_fw;
	ret = tu102_gsp_mem_alloc(dev, ALIGN(sig_sz, 256U), &gsp->sig);
	if (ret)
		goto err_fw;
	memcpy(gsp->sig.data, sig_data, sig_sz);

	ret = tu102_gsp_radix3_build(dev, &gsp->elf_sgt, gsp->elf_len,
				     &gsp->radix3);
	if (ret)
		goto err_fw;

	/* Parse bootloader-535.113.01.bin */
	bl_hdr = (const struct tu102_nvfw_bin_hdr *)fw_bl->data;
	if (fw_bl->size < sizeof(*bl_hdr) ||
	    bl_hdr->bin_magic != TU102_NVFW_BIN_MAGIC_STD ||
	    (u64)bl_hdr->header_offset + sizeof(*bl_desc) > fw_bl->size ||
	    (u64)bl_hdr->data_offset + bl_hdr->data_size > fw_bl->size) {
		ret = -EINVAL;
		goto err_fw;
	}
	bl_desc = (const struct r535_rm_riscv_ucode_desc *)(fw_bl->data +
							    bl_hdr->header_offset);
	ret = tu102_gsp_mem_alloc(dev, bl_hdr->data_size, &gsp->boot_fw);
	if (ret)
		goto err_fw;
	memcpy(gsp->boot_fw.data, fw_bl->data + bl_hdr->data_offset,
	       bl_hdr->data_size);
	gsp->boot_code_offset = bl_desc->monitor_code_offset;
	gsp->boot_data_offset = bl_desc->monitor_data_offset;
	gsp->boot_manifest_offset = bl_desc->manifest_offset;
	gsp->boot_app_version = bl_desc->app_version;

	/* Read VBIOS PROM before WPR2 setup */
	ret = tu102_gsp_vbios_read(dev, &gsp->vbios);
	if (ret)
		goto err_fw;

	/* Calculate TU102 Top-of-VRAM WPR2 layout */
	gsp->fb_size = dev->vram_size;
	gsp->vga_ws_addr = tu102_gsp_vga_workspace_addr(dev, gsp->fb_size);
	gsp->vga_ws_size = gsp->fb_size - gsp->vga_ws_addr;

	gsp->frts_size = 0x100000ULL;
	gsp->frts_addr = ALIGN_DOWN(gsp->vga_ws_addr, 0x20000ULL) - gsp->frts_size;

	gsp->boot_size = gsp->boot_fw.size;
	gsp->boot_addr = ALIGN_DOWN(gsp->frts_addr - gsp->boot_size, 0x1000ULL);

	gsp->elf_size = gsp->elf_len;
	gsp->elf_addr = ALIGN_DOWN(gsp->boot_addr - gsp->elf_size, 0x10000ULL);

	fb_gb = DIV_ROUND_UP_ULL(gsp->fb_size, 1ULL << 30);
	gsp->heap_size = GSP_FW_HEAP_BASE_SIZE +
			 ALIGN(GSP_FW_HEAP_SIZE_PER_GB_FB * fb_gb, 1ULL << 20) +
			 ALIGN(GSP_FW_HEAP_CLIENT_ALLOC_SIZE, 1ULL << 20);
	if (gsp->heap_size < GSP_FW_HEAP_MIN_SIZE)
		gsp->heap_size = GSP_FW_HEAP_MIN_SIZE;

	gsp->heap_addr = ALIGN_DOWN(gsp->elf_addr - gsp->heap_size, 0x100000ULL);
	gsp->heap_size = ALIGN_DOWN(gsp->elf_addr - gsp->heap_addr, 0x100000ULL);

	gsp->wpr2_addr = ALIGN_DOWN(gsp->heap_addr - sizeof(struct r535_gsp_fw_wpr_meta),
				    0x100000ULL);
	gsp->wpr2_size = (gsp->frts_addr + gsp->frts_size) - gsp->wpr2_addr;

	gsp->non_wpr_heap_size = 0x100000ULL;
	gsp->non_wpr_heap_addr = gsp->wpr2_addr - gsp->non_wpr_heap_size;

	dev_info(&dev->pdev->dev,
		 "GSP VRAM layout (fb=0x%llx): non_wpr=0x%llx wpr2=0x%llx heap=[0x%llx+0x%llx] elf=0x%llx boot=0x%llx frts=0x%llx vga=0x%llx\n",
		 gsp->fb_size, gsp->non_wpr_heap_addr, gsp->wpr2_addr,
		 gsp->heap_addr, gsp->heap_size, gsp->elf_addr,
		 gsp->boot_addr, gsp->frts_addr, gsp->vga_ws_addr);

	ret = tu102_gsp_fwsec_run(dev, "GSP FWSEC-FRTS",
				  R535_FALCON_APPIF_DMEMMAPPER_CMD_FRTS);
	if (ret)
		goto err_fw;

	ret = tu102_gsp_libos_and_meta_init(dev);
	if (ret)
		goto err_fw;

	ret = tu102_gsp_rpc_set_system_info(dev);
	if (ret)
		goto err_fw;

	ret = tu102_gsp_rpc_set_registry(dev);
	if (ret)
		goto err_fw;

	/* Reset GSP and pass libos init args pointer */
	ret = tu102_flcn_reset(dev, NV_PGSP_FALCON_BASE);
	if (ret)
		goto err_fw;

	tu102_flcn_wr32(dev, NV_PGSP_FALCON_BASE, NV_FALCON_MAILBOX0,
			lower_32_bits(gsp->libos.addr));
	tu102_flcn_wr32(dev, NV_PGSP_FALCON_BASE, NV_FALCON_MAILBOX1,
			upper_32_bits(gsp->libos.addr));
	wmb();

	/* Launch booter_load on SEC2 */
	ret = tu102_gsp_booter_exec(dev, "GSP BOOTER-LOAD",
				    fw_bload->data, fw_bload->size,
				    lower_32_bits(gsp->wpr_meta.addr),
				    upper_32_bits(gsp->wpr_meta.addr));
	if (ret)
		goto err_diag;

	iowrite32(gsp->boot_app_version, dev->bar0 + NV_PGSP_FALCON_OS);
	if (!tu102_gsp_riscv_active(dev)) {
		dev_err(&dev->pdev->dev,
			"GSP RISC-V did not become active after booter_load (0x%08x)\n",
			ioread32(dev->bar0 + NV_PGSP_RISCV_CPUCTL));
		ret = -EIO;
		goto err_diag;
	}
	dev_info(&dev->pdev->dev,
		 "GSP RISC-V active (0x111240=0x%08x), polling for GSP_INIT_DONE...\n",
		 ioread32(dev->bar0 + NV_PGSP_RISCV_CPUCTL));

	ret = tu102_gsp_poll_rpc(dev, NV_VGPU_MSG_EVENT_GSP_INIT_DONE, 10000U);
	if (ret) {
		dev_err(&dev->pdev->dev,
			"GSP_INIT_DONE failed or timed out: %d\n", ret);
		goto err_diag;
	}

	gsp->running = true;
	gsp->initialized = true;
	gsp->wpr2_lo_reg = ioread32(dev->bar0 + NV_PFB_PRI_MMU_WPR2_ADDR_LO);
	gsp->wpr2_hi_reg = ioread32(dev->bar0 + NV_PFB_PRI_MMU_WPR2_ADDR_HI);
	(void)pcie_capability_read_word(dev->pdev, PCI_EXP_LNKSTA, &lnksta);
	temp_mc = tu102_read_temp_mc(dev, &temp_raw, &temp_valid);

	dev_info(&dev->pdev->dev,
		 "GSP-RM 535.113.01 READY (GSP_INIT_DONE seq_runs=%u WPR2_LO=0x%08x WPR2_HI=0x%08x)\n",
		 gsp->seq_runs, gsp->wpr2_lo_reg, gsp->wpr2_hi_reg);
	dev_info(&dev->pdev->dev,
		 "GSP Telemetry: PCIe=Gen%u x%u Temp=%d.%03dC PMC_EN=0x%08x 0x137044=0x%08x 0x132000=0x%08x 0x132004=0x%08x\n",
		 lnksta & PCI_EXP_LNKSTA_CLS,
		 (lnksta & PCI_EXP_LNKSTA_NLW) >> PCI_EXP_LNKSTA_NLW_SHIFT,
		 temp_mc / 1000, abs(temp_mc) % 1000,
		 ioread32(dev->bar0 + NV_PMC_ENABLE),
		 ioread32(dev->bar0 + 0x137044U),
		 ioread32(dev->bar0 + 0x132000U),
		 ioread32(dev->bar0 + 0x132004U));

	release_firmware(fw_acr_bl);
	release_firmware(fw_bl);
	release_firmware(fw_bunload);
	release_firmware(fw_bload);
	release_firmware(fw_gsp);
	return 0;

err_diag:
	tu102_gsp_dump_diag(dev);
err_fw:
	release_firmware(fw_acr_bl);
	release_firmware(fw_bl);
	release_firmware(fw_bunload);
	release_firmware(fw_bload);
	release_firmware(fw_gsp);
	tu102_gsp_release_all(dev);
	return ret;
}

static void tu102_gsp_fini(struct tu102_dev *dev)
{
	struct tu102_gsp_state *gsp = &dev->gsp;
	unsigned long dl;
	u32 wpr2_hi;
	int ret;

	if (gsp->running) {
		if (dev->gr_bound)
			(void)tu102_gr_sync(dev, 0, 2000U);

		dev->compute_ready = false;
		dev->ce_ready = false;
		dev->ce_on_gr_chan = false;
		dev->gr_bound = false;

		if (gsp->h_ce) {
			tu102_gsp_rm_free(dev, gsp->h_client, gsp->h_ce);
			gsp->h_ce = 0;
		}
		if (gsp->h_compute) {
			tu102_gsp_rm_free(dev, gsp->h_client, gsp->h_compute);
			gsp->h_compute = 0;
		}
		if (gsp->h_chan) {
			tu102_gsp_rm_free(dev, gsp->h_client, gsp->h_chan);
			gsp->h_chan = 0;
		}
		if (gsp->h_vaspace) {
			tu102_gsp_rm_free(dev, gsp->h_client, gsp->h_vaspace);
			gsp->h_vaspace = 0;
		}
		if (gsp->boost_active) {
			struct r535_nv2080_perf_boost_params clr = {
				.flags = NV2080_CTRL_PERF_BOOST_FLAGS_CMD_CLEAR,
				.duration = 0U,
			};

			(void)tu102_gsp_rm_ctrl(dev, gsp->h_client,
						gsp->h_subdevice,
						NV2080_CTRL_CMD_PERF_BOOST,
						&clr, sizeof(clr));
			gsp->boost_active = false;
		}
		if (gsp->h_subdevice) {
			tu102_gsp_rm_free(dev, gsp->h_client, gsp->h_subdevice);
			gsp->h_subdevice = 0;
		}
		if (gsp->h_device) {
			tu102_gsp_rm_free(dev, gsp->h_client, gsp->h_device);
			gsp->h_device = 0;
		}
		if (gsp->h_client) {
			tu102_gsp_rm_free(dev, gsp->h_client, gsp->h_client);
			gsp->h_client = 0;
		}

		ret = tu102_gsp_rpc_unloading_guest_driver(dev);
		if (ret)
			dev_warn(&dev->pdev->dev,
				 "GSP UNLOADING_GUEST_DRIVER err: %d\n", ret);

		dl = jiffies + msecs_to_jiffies(2000);
		while (!(tu102_flcn_rd32(dev, NV_PGSP_FALCON_BASE,
					 NV_FALCON_MAILBOX0) & 0x80000000U)) {
			if (time_after(jiffies, dl)) {
				dev_warn(&dev->pdev->dev,
					 "GSP shutdown mailbox bit timeout (MBOX0=0x%08x)\n",
					 tu102_flcn_rd32(dev, NV_PGSP_FALCON_BASE,
							 NV_FALCON_MAILBOX0));
				break;
			}
			usleep_range(100, 300);
		}

		(void)tu102_flcn_reset(dev, NV_PGSP_FALCON_BASE);

		if (gsp->vbios.data && gsp->acr_bl_buf) {
			ret = tu102_gsp_fwsec_run(dev, "GSP FWSEC-SB",
						  R535_FALCON_APPIF_DMEMMAPPER_CMD_SB);
			if (ret)
				dev_warn(&dev->pdev->dev,
					 "GSP FWSEC-SB err: %d\n", ret);
		}

		wpr2_hi = ioread32(dev->bar0 + NV_PFB_PRI_MMU_WPR2_ADDR_HI);
		if (wpr2_hi && gsp->booter_unload_buf) {
			ret = tu102_gsp_booter_exec(dev, "GSP BOOTER-UNLOAD",
						    gsp->booter_unload_buf,
						    gsp->booter_unload_size,
						    0xffU, 0xffU);
			wpr2_hi = ioread32(dev->bar0 + NV_PFB_PRI_MMU_WPR2_ADDR_HI);
			if (ret || wpr2_hi)
				dev_warn(&dev->pdev->dev,
					 "GSP booter_unload incomplete: ret=%d WPR2_HI=0x%08x\n",
					 ret, wpr2_hi);
			else
				dev_info(&dev->pdev->dev,
					 "GSP booter_unload: WPR2 released (WPR2_HI=0x00000000)\n");
		}
		gsp->running = false;
	}

	tu102_gsp_release_all(dev);
}
