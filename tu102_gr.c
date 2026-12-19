// SPDX-License-Identifier: GPL-2.0
/*
 * TU102 PGRAPH Initialization, Golden GR Context & 0xc5c0 Compute Channel:
 *   - Loads NVIDIA signed TU102 GR netlist tables (sw_nonctx, sw_ctx,
 *     sw_bundle_init, sw_veid_bundle_init, sw_method_init) + bundle64
 *   - Initializes PGRAPH, programs GPC/TPC/SM IDs across all 6 GPCs / 34 TPCs
 *   - Captures Golden GR Context via FECS bind_pointer + wfi_golden_save
 *   - Sets up Channel 1 on Runlist 0 (TURING_COMPUTE_A 0xc5c0) with Turing subctx PDB
 *   - Submits QMD v02.02 launches via SEND_PCAS_A / SEND_SIGNALING_PCAS_B + WFI/MEM_OP/SEM
 */

#include <linux/firmware.h>

/* PGRAPH registers (TU102) */
#define NV_PGRAPH_INTR			0x400100U
#define NV_PGRAPH_EXCEPTION		0x400108U
#define NV_PGRAPH_EXCEPTION1		0x400118U
#define NV_PGRAPH_EXCEPTION2		0x40011cU
#define NV_PGRAPH_NONSTALL_INTR		0x400120U
#define NV_PGRAPH_INTR_ROUTE		0x400124U
#define NV_PGRAPH_EXCEPTION1_EN		0x400130U
#define NV_PGRAPH_EXCEPTION2_EN		0x400134U
#define NV_PGRAPH_EXCEPTION_EN		0x400138U
#define NV_PGRAPH_INTR_EN		0x40013cU
#define NV_PGRAPH_BUNDLE_ADDR		0x400200U
#define NV_PGRAPH_BUNDLE_DATA		0x400204U
#define NV_PGRAPH_BUNDLE_CONFIG		0x400208U
#define NV_PGRAPH_BUNDLE_DATA_HI	0x40020cU
#define NV_PGRAPH_FIFO			0x400500U
#define NV_PGRAPH_FE_GO_IDLE_CHECK	0x404154U
#define NV_PGRAPH_FE_CTXSW_STATUS	0x404170U
#define NV_PGRAPH_FE_SW_METHOD_ADDR	0x404488U
#define NV_PGRAPH_FE_SW_METHOD_DATA	0x40448cU
#define NV_PGRAPH_FE_HWW_ESR		0x404490U
#define NV_PGRAPH_BE_EXCEPT_CLR		0x405840U
#define NV_PGRAPH_BE_EXCEPT_EN		0x405844U
#define NV_PGRAPH_FECS_RESET		0x409614U
#define NV_PGRAPH_FECS_CURRENT_CTX	0x409b00U
#define NV_PGRAPH_PRI_GPCS_TPCS_CFG	0x405b00U

/* PBDMA0 true Turing offsets */
#define NV_PPBDMA0_GP_PUT		0x040000U
#define NV_PPBDMA0_GP_GET		0x040014U
#define NV_PPBDMA0_GET			0x040018U
#define NV_PPBDMA0_GP_FETCH		0x040050U
#define NV_PPBDMA0_PUT			0x04005cU
#define NV_PPBDMA0_TARGET		0x0400acU
#define NV_PPBDMA0_HCE_STATE		0x0400e4U
#define NV_PPBDMA0_USERD_GP_PUT		0x0400ecU
#define NV_PPBDMA0_CHANNEL		0x040120U

/* GR Channel 0 VRAM structures (single 64 KiB PRAMIN window @ 34 MiB; TU102_GR_BASE/USERD_ADDR in tu102_drv.c) */
#define TU102_GR_INST_ADDR		(TU102_GR_BASE + 0x0000ULL)
#define TU102_GR_GOLD_INST_ADDR		(TU102_GR_BASE + 0x1000ULL)
#define TU102_GR_PD3_ADDR		(TU102_GR_BASE + 0x2000ULL)
#define TU102_GR_PD2_ADDR		(TU102_GR_BASE + 0x3000ULL)
#define TU102_GR_PD1_ADDR		(TU102_GR_BASE + 0x4000ULL)
#define TU102_GR_PD0_ADDR		(TU102_GR_BASE + 0x5000ULL)
#define TU102_GR_PT0_ADDR		(TU102_GR_BASE + 0x6000ULL)
#define TU102_GR_RUNL_ADDR		(TU102_GR_BASE + 0x9000ULL)
#define TU102_GR_PT3_ADDR		(TU102_GR_BASE + 0xa000ULL)
#define TU102_GR_PT4_ADDR		(TU102_GR_BASE + 0xb000ULL)

/*
 * Identity-mapped GR buffers inside [0x10000000, 0x20000000), above WPR2
 * (0x1e000000..0x1e080000) and non-overlapping with TU102_CE_CTX_VRAM_ADDR (0x1f000000).
 */
#define TU102_GR_GOLD_CTX_VA		0x1e200000ULL
#define TU102_GR_GOLD_SAVE_VA		(TU102_GR_GOLD_CTX_VA + 0x80000ULL)
#define TU102_GR_CH_CTX_VA		0x1e400000ULL
#define TU102_GR_SCRATCH_VA		0x1e600000ULL
#define TU102_GR_PAGEPOOL_VA		0x1e800000ULL
#define TU102_GR_BUNDLE_VA		0x1e840000ULL
#define TU102_GR_UNKNOWN_VA		0x1e880000ULL
#define TU102_GR_ATTRIB_VA		0x1f200000ULL
#define TU102_GR_ATTRIB_MAX_SIZE	(14U * SZ_1M)

#define TU102_GR_CTRL_SIZE		SZ_256K
#define TU102_GR_GPFIFO_ENTRIES		512U
#define TU102_GR_PB_OFFSET		0x1000U
#define TU102_GR_SEM_OFFSET		(TU102_GR_CTRL_SIZE - SZ_4K)
#define TU102_GR_PB_DWORDS		((TU102_GR_SEM_OFFSET - TU102_GR_PB_OFFSET) / 4U)

#define TU102_GR_CLASS			0x0000c5c0U	/* TURING_COMPUTE_A */
#define TU102_GR_CHID			0U
#define TU102_GR_RUNLIST		0U
#define TU102_GR_SUBC			1U

/* Modern NVC46F DMA INC_METHOD format (clc46f.h: SEC_OP_INC_METHOD = 1 << 29) */
#define TU102_GR_MTHD_INC(mthd, cnt) \
	((1U << 29) | ((u32)(cnt) << 16) | (TU102_GR_SUBC << 13) | ((u32)(mthd) >> 2))
#define TU102_HOST_MTHD_INC(mthd, cnt) \
	((1U << 29) | ((u32)(cnt) << 16) | ((u32)(mthd) >> 2))

/* NVC46F (TURING_CHANNEL_GPFIFO_A) host methods */
#define NVC46F_MEM_OP_A			0x0028U
#define NVC46F_SEM_ADDR_LO		0x005cU
#define NVC46F_WFI			0x0078U

/* NVC5C0 (TURING_COMPUTE_A) method offsets */
#define NVC5C0_SET_OBJECT			0x0000U
#define NVC5C0_WAIT_FOR_IDLE			0x0110U
#define NVC5C0_INVALIDATE_TEXTURE_HEADER_CACHE_NO_WFI 0x0244U
#define NVC5C0_INVALIDATE_SKED_CACHES		0x0298U
#define NVC5C0_SET_SHADER_SHARED_MEMORY_WINDOW_A 0x02a0U
#define NVC5C0_SEND_PCAS_A			0x02b4U
#define NVC5C0_SEND_SIGNALING_PCAS_B		0x02bcU
#define NVC5C0_SET_SHADER_LOCAL_MEMORY_NON_THROTTLED_A 0x02e4U
#define NVC5C0_SET_SPA_VERSION			0x0310U
#define NVC5C0_SET_SHADER_LOCAL_MEMORY_A	0x0790U
#define NVC5C0_SET_SHADER_LOCAL_MEMORY_WINDOW_A 0x07b0U
#define NVC5C0_INVALIDATE_SAMPLER_CACHE_NO_WFI	0x1424U
#define NVC5C0_SET_TEX_SAMPLER_POOL_A		0x155cU
#define NVC5C0_SET_TEX_HEADER_POOL_A		0x1574U
#define NVC5C0_INVALIDATE_SHADER_CACHES_NO_WFI	0x1698U

static int tu102_gr_wait_idle(struct tu102_dev *dev)
{
	unsigned long deadline = jiffies + msecs_to_jiffies(1000);
	u32 status;

	for (;;) {
		status = ioread32(dev->bar0 + NV_PGRAPH_STATUS);
		if (!(status & 0x1U))
			return 0;
		if (time_after(jiffies, deadline)) {
			dev_err(&dev->pdev->dev,
				"PGRAPH wait_idle timeout (STATUS=0x%08x INTR=0x%08x EXC=0x%08x)\n",
				status,
				ioread32(dev->bar0 + NV_PGRAPH_INTR),
				ioread32(dev->bar0 + NV_PGRAPH_EXCEPTION));
			return -ETIMEDOUT;
		}
		usleep_range(20, 50);
	}
}

static void tu102_gr_apply_nonctx(struct tu102_dev *dev, const struct firmware *fw)
{
	size_t i;

	for (i = 0; i + 8 <= fw->size; i += 8) {
		u32 addr = *(const u32 *)(fw->data + i);
		u32 data = *(const u32 *)(fw->data + i + 4);

		iowrite32(data, dev->bar0 + addr);
	}
}

static void tu102_gr_apply_ctx(struct tu102_dev *dev, const struct firmware *fw)
{
	size_t i;

	for (i = 0; i + 12 <= fw->size; i += 12) {
		u32 addr = *(const u32 *)(fw->data + i);
		u32 data = *(const u32 *)(fw->data + i + 8);

		iowrite32(data, dev->bar0 + addr);
	}
}

static int tu102_gr_icmd_wr(struct tu102_dev *dev, u32 addr, u32 data,
			    bool has_hi, u32 data_hi,
			    bool *has_last_data, u32 *last_data)
{
	unsigned long deadline = jiffies + msecs_to_jiffies(500);
	int ret;

	if (!*has_last_data || *last_data != data) {
		iowrite32(data, dev->bar0 + NV_PGRAPH_BUNDLE_DATA);
		if (has_hi)
			iowrite32(data_hi, dev->bar0 + NV_PGRAPH_BUNDLE_DATA_HI);
		*last_data = data;
		*has_last_data = true;
	}

	iowrite32(addr, dev->bar0 + NV_PGRAPH_BUNDLE_ADDR);
	if ((addr & 0xffffU) == 0xe100U) {
		ret = tu102_gr_wait_idle(dev);
		if (ret)
			return ret;
	}

	while (ioread32(dev->bar0 + NV_PGRAPH_STATUS) & 0x4U) {
		if (time_after(jiffies, deadline)) {
			dev_err(&dev->pdev->dev,
				"PGRAPH icmd timeout (addr=0x%08x data=0x%08x STATUS=0x%08x)\n",
				addr, data, ioread32(dev->bar0 + NV_PGRAPH_STATUS));
			return -ETIMEDOUT;
		}
		cpu_relax();
	}
	return 0;
}

static int tu102_gr_apply_bundle(struct tu102_dev *dev, const struct firmware *fw,
				 bool veid_mode)
{
	bool has_last = false;
	u32 last_data = 0;
	size_t i;
	int ret = 0;

	iowrite32(0x80000000U, dev->bar0 + NV_PGRAPH_BUNDLE_CONFIG);

	for (i = 0; i + 8 <= fw->size; i += 8) {
		u32 addr = *(const u32 *)(fw->data + i);
		u32 data = *(const u32 *)(fw->data + i + 4);
		u32 n_veid = (veid_mode && (addr & 0xffffU) != 0xe100U) ? 64U : 1U;
		u32 v;

		for (v = 0; v < n_veid; v++) {
			ret = tu102_gr_icmd_wr(dev, addr + v * 0x100000U, data,
					       false, 0U, &has_last, &last_data);
			if (ret)
				goto out;
		}
	}

out:
	iowrite32(0U, dev->bar0 + NV_PGRAPH_BUNDLE_CONFIG);
	return ret;
}

static int tu102_gr_apply_bundle64(struct tu102_dev *dev)
{
	bool has_last = false;
	u32 last_data = 0;
	u32 i;
	int ret;

	iowrite32(0x80000000U, dev->bar0 + NV_PGRAPH_BUNDLE_CONFIG);

	ret = tu102_gr_icmd_wr(dev, 0x1000U, 4U, true, 0U, &has_last, &last_data);
	if (ret)
		goto out;

	for (i = 0; i < 64U; i++) {
		ret = tu102_gr_icmd_wr(dev, 0x2020U + i, 0U, true, 0U,
				       &has_last, &last_data);
		if (ret)
			goto out;
	}

	ret = tu102_gr_icmd_wr(dev, 0x1e100U, 1U, true, 0U, &has_last, &last_data);

out:
	iowrite32(0U, dev->bar0 + NV_PGRAPH_BUNDLE_CONFIG);
	return ret;
}

static void tu102_gr_apply_method_init(struct tu102_dev *dev, const struct firmware *fw)
{
	size_t i;
	u32 last_data = 0;
	bool has_last = false;

	for (i = 0; i + 8 <= fw->size; i += 8) {
		u32 raw = *(const u32 *)(fw->data + i);
		u32 data = *(const u32 *)(fw->data + i + 4);

		if (!has_last || last_data != data) {
			iowrite32(data, dev->bar0 + NV_PGRAPH_FE_SW_METHOD_DATA);
			last_data = data;
			has_last = true;
		}
		iowrite32(raw | 0x80000000U, dev->bar0 + NV_PGRAPH_FE_SW_METHOD_ADDR);
	}
}

static void tu102_gr_init_num_tpc_per_gpc(struct tu102_dev *dev, u32 gpc_count,
					  const u32 tpc_per_gpc[8],
					  bool write_406028, bool write_405870)
{
	u32 chunk;

	for (chunk = 0; chunk < 4U; chunk++) {
		u32 val = 0;
		u32 k;

		for (k = 0; k < 8U; k++) {
			u32 g = chunk * 8U + k;

			if (g < gpc_count)
				val |= (tpc_per_gpc[g] & 0xfU) << (k * 4U);
		}
		if (write_406028)
			iowrite32(val, dev->bar0 + 0x406028U + chunk * 4U);
		if (write_405870)
			iowrite32(val, dev->bar0 + 0x405870U + chunk * 4U);
	}
}

struct tu102_gr_topo {
	u32 gpc_nr;
	u32 rop_nr;
	u32 tpc_nr[8];
	u32 tpc_max;
	u32 tpc_total;
	u32 ppc_mask[8];
	u32 ppc_tpc_mask[8][3];
	u32 ppc_tpc_nr[8][3];
	u32 ppc_tpc_min;
	u32 ppc_tpc_max;
	u32 screen_tile_row_offset;
	u8 tile[48];
};

static void tu102_gr_read_topo(struct tu102_dev *dev, struct tu102_gr_topo *t)
{
	static const u8 primes[] = {
		3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37, 41, 43, 47, 53, 59, 61
	};
	int init_frac[8], init_err[8], run_err[8];
	u32 mul_factor, comm_denom;
	u8 gpc_map[8];
	bool sorted;
	u32 g, p, i, j;

	memset(t, 0, sizeof(*t));
	t->rop_nr = min_t(u32, ioread32(dev->bar0 + 0x12006cU) & 0x1fU, 16U);
	t->gpc_nr = min_t(u32, ioread32(dev->bar0 + NV_PGRAPH_PRI_FECS_CFG) & 0x1fU, 8U);

	for (g = 0; g < t->gpc_nr; g++) {
		t->tpc_nr[g] = ioread32(dev->bar0 + NV_PGRAPH_PRI_GPC_GPCCS_CFG(g)) & 0x1fU;
		t->tpc_max = max(t->tpc_max, t->tpc_nr[g]);
		t->tpc_total += t->tpc_nr[g];

		for (p = 0; p < 3U; p++) {
			u32 m = ioread32(dev->bar0 + 0x500c30U + g * 0x8000U + p * 4U);
			u32 nr;

			t->ppc_tpc_mask[g][p] = m;
			if (!m)
				continue;
			t->ppc_mask[g] |= BIT(p);
			nr = hweight32(m);
			t->ppc_tpc_nr[g][p] = nr;
			if (!t->ppc_tpc_min || t->ppc_tpc_min > nr)
				t->ppc_tpc_min = nr;
			t->ppc_tpc_max = max(t->ppc_tpc_max, nr);
		}
	}

	if (!t->tpc_total || !t->gpc_nr || !t->tpc_max)
		return;

	/* gf100_gr_oneinit_tiles / gm200_gr_oneinit_tiles */
	switch (t->tpc_total) {
	case 15: t->screen_tile_row_offset = 0x06U; break;
	case 14: t->screen_tile_row_offset = 0x05U; break;
	case 13: t->screen_tile_row_offset = 0x02U; break;
	case 11: t->screen_tile_row_offset = 0x07U; break;
	case 10: t->screen_tile_row_offset = 0x06U; break;
	case 7:
	case 5:  t->screen_tile_row_offset = 0x01U; break;
	case 3:  t->screen_tile_row_offset = 0x02U; break;
	case 2:
	case 1:  t->screen_tile_row_offset = 0x01U; break;
	default:
		t->screen_tile_row_offset = 0x03U;
		for (i = 0; i < ARRAY_SIZE(primes); i++) {
			if (t->tpc_total % primes[i]) {
				t->screen_tile_row_offset = primes[i];
				break;
			}
		}
		break;
	}

	for (i = 0; i < t->gpc_nr; i++)
		gpc_map[i] = (u8)i;
	sorted = false;
	while (!sorted) {
		sorted = true;
		for (i = 0; i + 1U < t->gpc_nr; i++) {
			if (t->tpc_nr[gpc_map[i + 1U]] > t->tpc_nr[gpc_map[i]]) {
				u8 swap = gpc_map[i];

				gpc_map[i] = gpc_map[i + 1U];
				gpc_map[i + 1U] = swap;
				sorted = false;
			}
		}
	}

	mul_factor = ((t->gpc_nr * t->tpc_max) & 1U) ? 2U : 1U;
	comm_denom = t->gpc_nr * t->tpc_max * mul_factor;
	for (i = 0; i < t->gpc_nr; i++) {
		init_frac[i] = (int)(t->tpc_nr[gpc_map[i]] * t->gpc_nr * mul_factor);
		init_err[i] = (int)(i * t->tpc_max * mul_factor) - (int)(comm_denom / 2U);
		run_err[i] = init_frac[i] + init_err[i];
	}

	for (i = 0; i < t->tpc_total && i < ARRAY_SIZE(t->tile); ) {
		for (j = 0; j < t->gpc_nr && i < t->tpc_total; j++) {
			if ((run_err[j] * 2) >= (int)comm_denom) {
				t->tile[i++] = gpc_map[j];
				run_err[j] += init_frac[j] - (int)comm_denom;
			} else {
				run_err[j] += init_frac[j];
			}
		}
	}
}

static void tu102_gr_init_zcull(struct tu102_dev *dev, const struct tu102_gr_topo *t)
{
	const u32 tile_nr = 6U * 6U;
	u8 bank[8];
	u32 magicgpc918, gpc, i, j;

	if (!t->tpc_total)
		return;

	magicgpc918 = DIV_ROUND_UP(0x00800000U, t->tpc_total);
	memset(bank, 0, sizeof(bank));

	for (i = 0; i < tile_nr; i += 8U) {
		u32 data = 0;

		for (j = 0; j < 8U && i + j < t->tpc_total; j++) {
			u8 g = t->tile[i + j];

			if (g < ARRAY_SIZE(bank)) {
				data |= (u32)bank[g] << (j * 4U);
				bank[g]++;
			}
		}
		iowrite32(data, dev->bar0 + 0x418980U + (i / 8U) * 4U);
	}

	for (gpc = 0; gpc < t->gpc_nr; gpc++) {
		iowrite32((t->screen_tile_row_offset << 8) | t->tpc_nr[gpc],
			  dev->bar0 + 0x500914U + gpc * 0x8000U);
		iowrite32(0x00040000U | t->tpc_total,
			  dev->bar0 + 0x500910U + gpc * 0x8000U);
		iowrite32(magicgpc918, dev->bar0 + 0x500918U + gpc * 0x8000U);
	}

	iowrite32(magicgpc918, dev->bar0 + 0x41bfd4U);
}

static void tu102_gr_init_dist_skip_table(struct tu102_dev *dev,
					  const struct tu102_gr_topo *t)
{
	u32 data[8];
	u32 gpc, ppc, i;

	memset(data, 0, sizeof(data));
	for (gpc = 0; gpc < t->gpc_nr; gpc++) {
		for (ppc = 0; ppc < 3U; ppc++) {
			u32 tpcs = t->ppc_tpc_nr[gpc][ppc];
			u32 tpcm = t->ppc_tpc_mask[gpc][ppc];

			while (tpcs-- > t->ppc_tpc_min)
				tpcm &= tpcm - 1U;
			tpcm ^= t->ppc_tpc_mask[gpc][ppc];
			data[gpc / 4U] |= (tpcm & 0xffU) << ((gpc & 3U) * 8U);
		}
	}

	for (i = 0; i < ARRAY_SIZE(data); i++)
		iowrite32(data[i], dev->bar0 + 0x4064d0U + i * 4U);
}

static void tu102_gr_init_ppc_attrib(struct tu102_dev *dev,
				     const struct tu102_gr_topo *t)
{
	const u32 alpha = 0x800U;
	const u32 attrib = 0x700U;
	const u32 gfxp = 0xfa8U;
	const u32 alpha_max = 0xc00U;
	const u32 max_batches = 0xffffU;
	u32 ao = 0U;
	u32 bo = alpha_max * t->tpc_total;
	u32 gpc, ppc, n = 0U;

	iowrite32(attrib, dev->bar0 + 0x405830U);
	iowrite32(alpha, dev->bar0 + 0x40585cU);
	iowrite32(((alpha / 4U) << 16) | max_batches, dev->bar0 + 0x4064c4U);

	for (gpc = 0; gpc < t->gpc_nr; gpc++) {
		for (ppc = 0; ppc < 3U; ppc++, n++) {
			u32 as = alpha * t->ppc_tpc_nr[gpc][ppc];
			u32 bs = attrib * t->ppc_tpc_max;
			u32 gs = gfxp * t->ppc_tpc_max;
			u32 u = 0x418ea0U + n * 4U;
			u32 o = 0x503000U + gpc * 0x8000U + ppc * 0x200U;

			if (!(t->ppc_mask[gpc] & BIT(ppc)))
				continue;

			iowrite32(gs, dev->bar0 + o + 0xc0U);
			iowrite32(bo, dev->bar0 + o + 0xf4U);
			iowrite32(bs, dev->bar0 + o + 0xf0U);
			bo += gs;
			iowrite32(as, dev->bar0 + o + 0xe4U);
			iowrite32(ao, dev->bar0 + o + 0xf8U);
			ao += alpha_max * t->ppc_tpc_nr[gpc][ppc];
			iowrite32(bs, dev->bar0 + u);
		}
	}

	iowrite32(0x100U, dev->bar0 + 0x4181e4U);
	iowrite32(0x100U, dev->bar0 + 0x41befcU);
}

static void tu102_gr_init_rop_mapping(struct tu102_dev *dev,
				      const struct tu102_gr_topo *t)
{
	const u32 mapregs = DIV_ROUND_UP(6U * 6U, 6U);
	u32 data, i, j;

	if (!t->tpc_total)
		return;

	iowrite32((t->tpc_total << 8) | t->screen_tile_row_offset,
		  dev->bar0 + 0x418bb8U);
	for (i = 0; i < mapregs; i++) {
		for (data = 0, j = 0; j < 6U; j++)
			data |= (u32)(t->tile[i * 6U + j] & 0x1fU) << (j * 5U);
		iowrite32(data, dev->bar0 + 0x418b08U + i * 4U);
		iowrite32(data, dev->bar0 + 0x41bf00U + i * 4U);
		iowrite32(data, dev->bar0 + 0x40780cU + i * 4U);
	}

	iowrite32((t->tpc_total << 8) | t->screen_tile_row_offset,
		  dev->bar0 + 0x41bfd0U);
	for (i = 0, j = 1; i < 5U; i++, j += 4U) {
		u32 v19 = (1U << (j + 0U)) % t->tpc_total;
		u32 v20 = (1U << (j + 1U)) % t->tpc_total;
		u32 v21 = (1U << (j + 2U)) % t->tpc_total;
		u32 v22 = (1U << (j + 3U)) % t->tpc_total;

		iowrite32((v22 << 24) | (v21 << 16) | (v20 << 8) | v19,
			  dev->bar0 + 0x41bfb0U + i * 4U);
	}

	iowrite32((t->tpc_total << 8) | t->screen_tile_row_offset,
		  dev->bar0 + 0x4078bcU);
}

static u32 tu102_gr_nonpes_aware_tpc(const u32 ppc_tpc_mask[8][3],
				     u32 gpc, u32 tpc)
{
	u32 pes, tpc_new = 0;

	for (pes = 0; pes < 3U; pes++) {
		u32 mask = ppc_tpc_mask[gpc][pes];

		if (mask & BIT(tpc)) {
			tpc_new += hweight32((BIT(tpc) - 1U) & mask);
			return tpc_new;
		}
		tpc_new += hweight32(mask);
	}
	return tpc;
}

static void tu102_gr_program_sm_ids(struct tu102_dev *dev, bool init_stage,
				    u32 *gpc_count_out, u32 *tpc_sum_out)
{
	u32 gpc_count, tpc_sum = 0;
	u32 tpc_per_gpc[8];
	u32 ppc_tpc_mask[8][3];
	u32 gpc_tpc_cfg[16];
	u32 tpc_smid_cfg[16];
	u32 g, t, p, i, sm_id = 0;

	memset(tpc_per_gpc, 0, sizeof(tpc_per_gpc));
	memset(ppc_tpc_mask, 0, sizeof(ppc_tpc_mask));
	memset(gpc_tpc_cfg, 0, sizeof(gpc_tpc_cfg));
	memset(tpc_smid_cfg, 0, sizeof(tpc_smid_cfg));

	gpc_count = ioread32(dev->bar0 + NV_PGRAPH_PRI_FECS_CFG) & 0x1fU;
	if (gpc_count > ARRAY_SIZE(tpc_per_gpc))
		gpc_count = ARRAY_SIZE(tpc_per_gpc);

	for (g = 0; g < gpc_count; g++) {
		tpc_per_gpc[g] = ioread32(dev->bar0 + NV_PGRAPH_PRI_GPC_GPCCS_CFG(g)) & 0x1fU;
		tpc_sum += tpc_per_gpc[g];
		for (p = 0; p < 3U; p++)
			ppc_tpc_mask[g][p] = ioread32(dev->bar0 + 0x500c30U + g * 0x8000U + p * 4U);
	}

	if (gpc_count_out)
		*gpc_count_out = gpc_count;
	if (tpc_sum_out)
		*tpc_sum_out = tpc_sum;

	for (g = 0; g < gpc_count; g++) {
		for (t = 0; t < tpc_per_gpc[g]; t++) {
			u32 off = ((g << 4) + t) << 11;
			u32 nonpes_tpc = tu102_gr_nonpes_aware_tpc(ppc_tpc_mask, g, t);
			u32 nonpes_off = ((g << 4) + nonpes_tpc) << 11;

			if (init_stage) {
				u32 idx = (t / 4U) * gpc_count + g;

				if ((sm_id / 4U) < ARRAY_SIZE(gpc_tpc_cfg))
					gpc_tpc_cfg[sm_id / 4U] |=
						(((g << 4) | t) & 0xffU) << ((sm_id & 3U) * 8U);
				if (idx < ARRAY_SIZE(tpc_smid_cfg))
					tpc_smid_cfg[idx] |= (sm_id & 0xffU) << ((t & 3U) * 8U);

				iowrite32(sm_id, dev->bar0 + 0x500c10U + g * 0x8000U + nonpes_tpc * 4U);
				iowrite32(0x403f0000U, dev->bar0 + 0x504430U + off);
				iowrite32(1U, dev->bar0 + 0x504610U + off);
				iowrite32(4U, dev->bar0 + 0x50472cU + off);
				iowrite32(4U, dev->bar0 + 0x5047acU + off);
			} else {
				iowrite32(sm_id, dev->bar0 + 0x504608U + nonpes_off);
				iowrite32(sm_id, dev->bar0 + 0x504088U + nonpes_off);
			}
			sm_id++;
		}
	}

	if (init_stage) {
		u32 nr_dwords = min_t(u32, DIV_ROUND_UP(tpc_sum, 4U), 16U);

		for (i = 0; i < nr_dwords; i++)
			iowrite32(gpc_tpc_cfg[i], dev->bar0 + 0x405b60U + i * 4U);
		for (i = 0; i < 16U; i++)
			iowrite32(tpc_smid_cfg[i], dev->bar0 + 0x405ba0U + i * 4U);

		iowrite32((tpc_sum << 8) | gpc_count,
			  dev->bar0 + NV_PGRAPH_PRI_GPCS_TPCS_CFG);
		tu102_gr_init_num_tpc_per_gpc(dev, gpc_count, tpc_per_gpc, true, true);
	} else {
		tu102_gr_init_num_tpc_per_gpc(dev, gpc_count, tpc_per_gpc, false, true);
		iowrite32(0U, dev->bar0 + 0x406500U);
	}
}

static int tu102_gr_fecs_method_wait(struct tu102_dev *dev, const char *tag,
				     u32 inst_val, u32 method,
				     u32 clear_mask, u32 pass_bit, u32 fail_bit)
{
	unsigned long deadline = jiffies + msecs_to_jiffies(2000);
	u32 mb0;

	mb0 = ioread32(dev->bar0 + NV_PGRAPH_PRI_FECS_CTXSW_MB(0));
	iowrite32(mb0 & ~clear_mask, dev->bar0 + NV_PGRAPH_PRI_FECS_CTXSW_MB(0));
	iowrite32(inst_val, dev->bar0 + NV_PGRAPH_PRI_FECS_METHOD_DATA);
	iowrite32(method, dev->bar0 + NV_PGRAPH_PRI_FECS_METHOD_PUSH);

	for (;;) {
		mb0 = ioread32(dev->bar0 + NV_PGRAPH_PRI_FECS_CTXSW_MB(0));
		if (mb0 & pass_bit)
			return 0;
		if (mb0 & fail_bit) {
			dev_err(&dev->pdev->dev,
				"%s failed (mthd=0x%x MB0=0x%08x MB1=0x%08x)\n",
				tag, method, mb0,
				ioread32(dev->bar0 + NV_PGRAPH_PRI_FECS_CTXSW_MB(1)));
			return -EIO;
		}
		if (time_after(jiffies, deadline)) {
			dev_err(&dev->pdev->dev,
				"%s timeout (mthd=0x%x MB0=0x%08x FECS_CPUCTL=0x%08x)\n",
				tag, method, mb0,
				ioread32(dev->bar0 + NV_PGRAPH_PRI_FECS_FALCON_CPUCTL));
			return -ETIMEDOUT;
		}
		usleep_range(50, 100);
	}
}

static int tu102_gr_wait_fe_ctxsw(struct tu102_dev *dev, const char *tag)
{
	unsigned long deadline = jiffies + msecs_to_jiffies(2000);

	while (ioread32(dev->bar0 + NV_PGRAPH_FE_CTXSW_STATUS) & 0x10U) {
		if (time_after(jiffies, deadline)) {
			dev_err(&dev->pdev->dev,
				"%s: FE_CTXSW_STATUS timeout (0x%08x)\n",
				tag, ioread32(dev->bar0 + NV_PGRAPH_FE_CTXSW_STATUS));
			return -ETIMEDOUT;
		}
		usleep_range(50, 100);
	}
	return 0;
}

static void tu102_gr_patch_ctx_hdr(struct tu102_dev *dev, u64 ctx_va, bool is_channel)
{
	static const u32 base_offs[4] = { 0x1cU, 0x20U, 0x28U, 0x2cU };
	static const u32 base_vals[4] = { 1U, 0U, 0U, 0U };
	static const u32 ch_offs[5] = { 0x10U, 0x14U, 0x18U, 0xf4U, 0xf8U };
	u32 zero = 0U;
	int i;

	for (i = 0; i < ARRAY_SIZE(base_offs); i++)
		tu102_acr_vram_write(dev, ctx_va + base_offs[i],
				     &base_vals[i], sizeof(u32));

	if (is_channel) {
		for (i = 0; i < ARRAY_SIZE(ch_offs); i++)
			tu102_acr_vram_write(dev, ctx_va + ch_offs[i],
					     &zero, sizeof(u32));
	}
}

static void tu102_gr_init_gpc_mmu(struct tu102_dev *dev)
{
	iowrite32(ioread32(dev->bar0 + 0x100c80U) & 0xf8001fffU, dev->bar0 + 0x418880U);
	iowrite32(0U, dev->bar0 + 0x418890U);
	iowrite32(0U, dev->bar0 + 0x418894U);
	iowrite32(ioread32(dev->bar0 + 0x100cc8U), dev->bar0 + 0x4188b4U);
	iowrite32(ioread32(dev->bar0 + 0x100cccU), dev->bar0 + 0x4188b8U);
	iowrite32(ioread32(dev->bar0 + 0x100cc4U), dev->bar0 + 0x4188b0U);
}

static int tu102_gr_init_hw_state(struct tu102_dev *dev,
				  const struct firmware *sw_nonctx,
				  u32 *gpc_count_out, u32 *tpc_sum_out)
{
	struct tu102_gr_topo topo;
	u32 fbps, g, p, r, gpc_count, pes_mask = 0;
	u32 gr_bit = BIT(dev->gr_found ? dev->gr_reset_id : 12U);
	u32 pmc;
	int ret;

	/* Hard-reset PGRAPH via NV_PMC_ENABLE so FE/CWD/SKED/GPC/SM start clean */
	pmc = ioread32(dev->bar0 + NV_PMC_ENABLE);
	iowrite32(pmc & ~gr_bit, dev->bar0 + NV_PMC_ENABLE);
	(void)ioread32(dev->bar0 + NV_PMC_ENABLE);
	udelay(20);
	iowrite32(pmc | gr_bit, dev->bar0 + NV_PMC_ENABLE);
	(void)ioread32(dev->bar0 + NV_PMC_ENABLE);
	udelay(20);

	/* Mirror FB MMU config registers (gp100_fb_init_unkn) */
	iowrite32(ioread32(dev->bar0 + 0x100c80U), dev->bar0 + 0x1fac80U);
	iowrite32(ioread32(dev->bar0 + 0x100cc4U), dev->bar0 + 0x1facc4U);
	iowrite32(ioread32(dev->bar0 + 0x100cc8U), dev->bar0 + 0x1facc8U);
	iowrite32(ioread32(dev->bar0 + 0x100cccU), dev->bar0 + 0x1facccU);

	/* Disable PGRAPH FIFO while loading initial non-context state */
	iowrite32(ioread32(dev->bar0 + NV_PGRAPH_FIFO) & ~0x00010001U,
		  dev->bar0 + NV_PGRAPH_FIFO);

	iowrite32(ioread32(dev->bar0 + 0x419bd8U) & ~0x700U, dev->bar0 + 0x419bd8U);
	tu102_gr_init_gpc_mmu(dev);

	tu102_gr_apply_nonctx(dev, sw_nonctx);
	ret = tu102_gr_wait_idle(dev);
	if (ret)
		return ret;

	tu102_gr_read_topo(dev, &topo);

	iowrite32(1U, dev->bar0 + 0x503018U);	/* gk104_gr_init_vsc_stream_master */
	tu102_gr_init_zcull(dev, &topo);
	iowrite32(ioread32(dev->bar0 + 0x100800U), dev->bar0 + 0x4188acU);

	/* gp100_gr_init_rop_active_fbps */
	fbps = ioread32(dev->bar0 + 0x12006cU) & 0xfU;
	iowrite32((ioread32(dev->bar0 + 0x408850U) & ~0xfU) | fbps,
		  dev->bar0 + 0x408850U);
	iowrite32((ioread32(dev->bar0 + 0x408958U) & ~0xfU) | fbps,
		  dev->bar0 + 0x408958U);

	/* gp102_gr_init_swdx_pes_mask */
	gpc_count = ioread32(dev->bar0 + NV_PGRAPH_PRI_FECS_CFG) & 0x1fU;
	if (gpc_count > 8U)
		gpc_count = 8U;
	for (g = 0; g < gpc_count; g++)
		pes_mask |= (ioread32(dev->bar0 + 0x500c50U + g * 0x8000U) & 0xfU) << (g * 4U);
	iowrite32(pes_mask, dev->bar0 + 0x4181d0U);

	tu102_gr_program_sm_ids(dev, true, gpc_count_out, tpc_sum_out);
	tu102_gr_init_dist_skip_table(dev, &topo);

	/* Re-enable PGRAPH FIFO so PBDMA can feed methods into PGRAPH */
	iowrite32(0x00010001U, dev->bar0 + NV_PGRAPH_FIFO);

	/* Clear/configure exceptions and HWW ESRs (matching gf100_gr_init) */
	iowrite32(0xffffffffU, dev->bar0 + NV_PGRAPH_INTR);
	iowrite32(0xffffffffU, dev->bar0 + NV_PGRAPH_NONSTALL_INTR);
	iowrite32(0xffffffffU, dev->bar0 + NV_PGRAPH_INTR_EN);
	iowrite32(2U, dev->bar0 + NV_PGRAPH_INTR_ROUTE);
	iowrite32(0x006e0003U, dev->bar0 + 0x409c24U);
	iowrite32(0xc0000000U, dev->bar0 + 0x405848U);
	iowrite32(ioread32(dev->bar0 + 0x40584cU) | 0x1U, dev->bar0 + 0x40584cU);
	iowrite32(0xc0000000U, dev->bar0 + 0x404000U);
	iowrite32(0xc0000000U, dev->bar0 + 0x404600U);
	iowrite32(0xc0000000U, dev->bar0 + 0x408030U);
	iowrite32(0xc0000000U, dev->bar0 + 0x406018U);
	iowrite32(0xc0000000U, dev->bar0 + NV_PGRAPH_FE_HWW_ESR);
	iowrite32(0xc0000000U, dev->bar0 + NV_PGRAPH_BE_EXCEPT_CLR);
	iowrite32(0x40000000U, dev->bar0 + 0x407020U);
	iowrite32(0x00ffffffU, dev->bar0 + NV_PGRAPH_BE_EXCEPT_EN);
	iowrite32(0xffffffffU, dev->bar0 + NV_PGRAPH_EXCEPTION);
	iowrite32(0xffffffffU, dev->bar0 + NV_PGRAPH_EXCEPTION_EN);
	iowrite32(0xffffffffU, dev->bar0 + NV_PGRAPH_EXCEPTION1);
	iowrite32(0xffffffffU, dev->bar0 + NV_PGRAPH_EXCEPTION1_EN);
	iowrite32(0xffffffffU, dev->bar0 + NV_PGRAPH_EXCEPTION2);
	iowrite32(0xffffffffU, dev->bar0 + NV_PGRAPH_EXCEPTION2_EN);
	for (g = 0; g < gpc_count; g++) {
		u32 ntpc = ioread32(dev->bar0 + NV_PGRAPH_PRI_GPC_GPCCS_CFG(g)) & 0x1fU;
		u32 t;

		iowrite32(0xc0000000U, dev->bar0 + 0x500420U + g * 0x8000U);
		iowrite32(0xc0000000U, dev->bar0 + 0x500900U + g * 0x8000U);
		iowrite32(0xc0000000U, dev->bar0 + 0x501028U + g * 0x8000U);
		iowrite32(0xc0000000U, dev->bar0 + 0x500824U + g * 0x8000U);
		for (t = 0; t < ntpc; t++) {
			u32 off = ((g << 4) + t) << 11;

			iowrite32(0xffffffffU, dev->bar0 + 0x504508U + off);
			iowrite32(0xffffffffU, dev->bar0 + 0x50450cU + off);
			iowrite32(0xc0000000U, dev->bar0 + 0x504084U + off);
		}
		iowrite32(0xffffffffU, dev->bar0 + 0x502c90U + g * 0x8000U);
		iowrite32(0xffffffffU, dev->bar0 + 0x502c94U + g * 0x8000U);
		for (p = 0; p < 3U; p++) {
			if (topo.ppc_mask[g] & BIT(p))
				iowrite32(0xc0000000U,
					  dev->bar0 + 0x503038U + g * 0x8000U + p * 0x200U);
		}
	}
	for (r = 0; r < topo.rop_nr; r++) {
		u32 roff = 0x410000U + r * 0x400U;

		iowrite32(0x40000000U, dev->bar0 + roff + 0x144U);
		iowrite32(0x40000000U, dev->bar0 + roff + 0x070U);
		iowrite32(0xffffffffU, dev->bar0 + roff + 0x204U);
		iowrite32(0xffffffffU, dev->bar0 + roff + 0x208U);
	}
	iowrite32(ioread32(dev->bar0 + 0x4188a4U) | 0x03000000U, dev->bar0 + 0x4188a4U);

	return tu102_gr_wait_idle(dev);
}

static int tu102_gr_capture_golden_ctx(struct tu102_dev *dev,
				       const struct firmware *sw_ctx,
				       const struct firmware *sw_bundle,
				       const struct firmware *sw_veid,
				       const struct firmware *sw_method,
				       u32 attrib_sz)
{
	struct tu102_gr_topo topo;
	u32 gold_inst_val, r404154, one = 1U;
	int ret;

	iowrite32(0x12U, dev->bar0 + NV_PGRAPH_FE_CTXSW_STATUS);
	ret = tu102_gr_wait_fe_ctxsw(dev, "FE ctxsw reset");
	if (ret)
		return ret;

	/* gf100_gr_fecs_reset: active-low reset deassert (leave 0x770 set) */
	iowrite32(0x70U, dev->bar0 + NV_PGRAPH_FECS_RESET);
	udelay(20);
	iowrite32(ioread32(dev->bar0 + NV_PGRAPH_FECS_RESET) | 0x700U,
		  dev->bar0 + NV_PGRAPH_FECS_RESET);
	udelay(20);
	(void)ioread32(dev->bar0 + NV_PGRAPH_FECS_RESET);

	iowrite32(0x10U, dev->bar0 + NV_PGRAPH_FE_CTXSW_STATUS);
	ret = tu102_gr_wait_fe_ctxsw(dev, "FE ctxsw re-enable");
	if (ret)
		return ret;

	iowrite32(1U, dev->bar0 + 0x40802cU);

	gold_inst_val = 0x80000000U | (u32)(TU102_GR_GOLD_INST_ADDR >> 12);
	ret = tu102_gr_fecs_method_wait(dev, "FECS bind_pointer",
					gold_inst_val, 0x3U,
					0x30U, BIT(4), BIT(5));
	if (ret)
		return ret;

	tu102_gr_patch_ctx_hdr(dev, TU102_GR_GOLD_CTX_VA, false);
	tu102_acr_vram_write(dev, TU102_GR_GOLD_CTX_VA + 0x1cU, &one, sizeof(one));
	tu102_gr_patch_ctx_hdr(dev, TU102_GR_GOLD_SAVE_VA, false);
	ret = tu102_bar1_fb_flush(dev);
	if (ret)
		return ret;

	/* gf100_grctx_generate_main: gate 0x260=0 while loading golden context */
	iowrite32(0U, dev->bar0 + 0x000260U);
	tu102_gr_apply_ctx(dev, sw_ctx);
	iowrite32(ioread32(dev->bar0 + 0x419bd8U) & ~0x700U, dev->bar0 + 0x419bd8U);
	ret = tu102_gr_wait_idle(dev);
	if (ret)
		return ret;

	r404154 = ioread32(dev->bar0 + NV_PGRAPH_FE_GO_IDLE_CHECK);
	iowrite32(0U, dev->bar0 + NV_PGRAPH_FE_GO_IDLE_CHECK);

	/* pagepool (128 KiB) */
	iowrite32((u32)(TU102_GR_PAGEPOOL_VA >> 8), dev->bar0 + 0x40800cU);
	iowrite32(0x8007d800U, dev->bar0 + 0x408010U);
	iowrite32((u32)(TU102_GR_PAGEPOOL_VA >> 8), dev->bar0 + 0x419004U);
	iowrite32(0U, dev->bar0 + 0x419008U);

	/* bundle (0x3000) */
	iowrite32((u32)(TU102_GR_BUNDLE_VA >> 8), dev->bar0 + 0x408004U);
	iowrite32(0x80000030U, dev->bar0 + 0x408008U);
	iowrite32((u32)(TU102_GR_BUNDLE_VA >> 8), dev->bar0 + 0x418e24U);
	iowrite32(0x80000030U, dev->bar0 + 0x418e28U);
	iowrite32((0x180U << 16) | 0xa80U, dev->bar0 + 0x4064c8U);

	/* attrib_cb */
	iowrite32((u32)(TU102_GR_ATTRIB_VA >> 12) | 0x80000000U, dev->bar0 + 0x418810U);
	iowrite32((u32)(TU102_GR_ATTRIB_VA >> 12) | 0x10000000U, dev->bar0 + 0x419848U);
	iowrite32((u32)(TU102_GR_ATTRIB_VA >> 12) | 0x10000000U, dev->bar0 + 0x419c2cU);
	iowrite32((u32)(TU102_GR_ATTRIB_VA >> 12), dev->bar0 + 0x419e00U);
	iowrite32((attrib_sz >> 7) | 0x80000000U, dev->bar0 + 0x419e04U);

	/* attrib + PPC attrib partitioning */
	tu102_gr_read_topo(dev, &topo);
	tu102_gr_init_ppc_attrib(dev, &topo);

	/* unknown (0x80000) */
	iowrite32((u32)(TU102_GR_UNKNOWN_VA >> 8), dev->bar0 + 0x408070U);
	iowrite32(0x800U, dev->bar0 + 0x408074U);
	iowrite32((u32)(TU102_GR_UNKNOWN_VA >> 8), dev->bar0 + 0x419034U);
	iowrite32(0U, dev->bar0 + 0x408078U);

	/* gv100_grctx_generate_unkn */
	iowrite32(ioread32(dev->bar0 + 0x41980cU) | 0x10U, dev->bar0 + 0x41980cU);
	iowrite32(ioread32(dev->bar0 + 0x41be08U) | 0x4U, dev->bar0 + 0x41be08U);
	iowrite32(ioread32(dev->bar0 + 0x4064c0U) | BIT(31), dev->bar0 + 0x4064c0U);
	iowrite32(ioread32(dev->bar0 + 0x405800U) | BIT(27), dev->bar0 + 0x405800U);
	iowrite32(ioread32(dev->bar0 + 0x419c00U) | 0x8U, dev->bar0 + 0x419c00U);

	tu102_gr_program_sm_ids(dev, false, NULL, NULL);
	tu102_gr_init_rop_mapping(dev, &topo);
	ret = tu102_gr_wait_idle(dev);
	if (ret)
		return ret;

	iowrite32(ioread32(dev->bar0 + 0x400088U) & ~0x60000U, dev->bar0 + 0x400088U);

	ret = tu102_gr_apply_bundle(dev, sw_bundle, false);
	if (ret)
		return ret;
	ret = tu102_gr_apply_bundle(dev, sw_veid, true);
	if (ret)
		return ret;
	ret = tu102_gr_apply_bundle64(dev);
	if (ret)
		return ret;

	iowrite32(ioread32(dev->bar0 + 0x400088U) | 0x60000U, dev->bar0 + 0x400088U);
	iowrite32(r404154, dev->bar0 + NV_PGRAPH_FE_GO_IDLE_CHECK);

	tu102_gr_apply_method_init(dev, sw_method);
	iowrite32(1U, dev->bar0 + 0x000260U);

	iowrite32(ioread32(dev->bar0 + 0x419c0cU) | BIT(31), dev->bar0 + 0x419c0cU);
	iowrite32(ioread32(dev->bar0 + 0x40584cU) & ~BIT(3), dev->bar0 + 0x40584cU);
	iowrite32(ioread32(dev->bar0 + 0x400080U), dev->bar0 + 0x400080U);

	ret = tu102_gr_wait_idle(dev);
	if (ret)
		return ret;

	ret = tu102_gr_fecs_method_wait(dev, "FECS wfi_golden_save",
					gold_inst_val, 0x9U,
					0x3U, BIT(0), BIT(1));
	if (ret)
		return ret;

	iowrite32(ioread32(dev->bar0 + NV_PGRAPH_FECS_CURRENT_CTX) & ~0x80000000U,
		  dev->bar0 + NV_PGRAPH_FECS_CURRENT_CTX);

	dev_info(&dev->pdev->dev,
		 "GR Golden Context captured: ctx_size=0x%x attrib_cb=0x%x\n",
		 dev->acr.fecs_ctx_size, attrib_sz);
	return 0;
}

/* Caller holds dev->pramin_lock and has PRAMIN window covering inst_addr */
static void tu102_gr_write_ramfc_win(struct tu102_dev *dev, u64 inst_addr,
				     u64 userd_addr, u32 gp_log2, u32 chid)
{
	tu102_pramin_write32_win(dev, inst_addr + 0x008, lower_32_bits(userd_addr));
	tu102_pramin_write32_win(dev, inst_addr + 0x00c, upper_32_bits(userd_addr));
	tu102_pramin_write32_win(dev, inst_addr + 0x010, 0x0000faceU);
	tu102_pramin_write32_win(dev, inst_addr + 0x030, 0x7ffff902U);
	tu102_pramin_write32_win(dev, inst_addr + 0x048, 0x00000000U);
	tu102_pramin_write32_win(dev, inst_addr + 0x04c, gp_log2 << 16);
	tu102_pramin_write32_win(dev, inst_addr + 0x084, 0x20400000U);
	tu102_pramin_write32_win(dev, inst_addr + 0x094, 0x30000fffU);
	tu102_pramin_write32_win(dev, inst_addr + 0x0e4, 0x00000020U);
	tu102_pramin_write32_win(dev, inst_addr + 0x0e8, chid);
	tu102_pramin_write32_win(dev, inst_addr + 0x0f4, 0x00001100U);
	tu102_pramin_write32_win(dev, inst_addr + 0x0f8, 0x10003080U);
}

/* Appends 15 dwords: NVC5C0 WFI + NVC46F WFI + SYS_MEMBAR + 32-bit semaphore release */
static u32 tu102_gr_append_sync_tail(u32 *pb, u32 next_fence)
{
	pb[0] = TU102_GR_MTHD_INC(NVC5C0_WAIT_FOR_IDLE, 1U);
	pb[1] = 0U;
	pb[2] = TU102_HOST_MTHD_INC(NVC46F_WFI, 1U);
	pb[3] = 1U;					/* WFI_SCOPE_ALL */
	pb[4] = TU102_HOST_MTHD_INC(NVC46F_MEM_OP_A, 4U);
	pb[5] = 0U;					/* MEM_OP_A */
	pb[6] = 0U;					/* MEM_OP_B */
	pb[7] = 0U;					/* MEM_OP_C: SYS_MEMBAR */
	pb[8] = 5U << 27;				/* MEM_OP_D: OPERATION_MEMBAR */
	pb[9] = TU102_HOST_MTHD_INC(NVC46F_SEM_ADDR_LO, 5U);
	pb[10] = TU102_GR_SEM_OFFSET;			/* SEM_ADDR_LO */
	pb[11] = 0U;					/* SEM_ADDR_HI */
	pb[12] = next_fence;				/* SEM_PAYLOAD_LO */
	pb[13] = 0U;					/* SEM_PAYLOAD_HI */
	pb[14] = 1U;					/* RELEASE | 32BIT | WFI_DIS */
	return 15U;
}

/* Caller holds dev->gr_lock */
static int tu102_gr_wait_fence_locked(struct tu102_dev *dev, u32 target_fence,
				      u32 timeout_ms, bool is_launch)
{
	volatile u32 *sem = (volatile u32 *)((u8 *)dev->gr_ctrl_cpu + TU102_GR_SEM_OFFSET);
	u32 gp_get = 0;
	unsigned long deadline;

	if (!dev->gr_bound)
		return -ENXIO;

	deadline = jiffies + msecs_to_jiffies(timeout_ms ? timeout_ms : 2000U);
	while ((s32)(READ_ONCE(*sem) - target_fence) < 0) {
		if (time_after(jiffies, deadline)) {
			(void)tu102_pramin_rw_u32(dev, TU102_GR_USERD_ADDR + 0x88,
						  &gp_get, false);
			dev_err(&dev->pdev->dev,
				"GR %s timeout (fence=%u sem=%u GP_GET=%u GP_PUT=%u GPP=0x%x GPG=0x%x GPF=0x%x GET=0x%x PUT=0x%x TGT=0x%08x HCE=0x%08x UGP=0x%x CH=0x%08x PBDMA_EN=0x%08x STATUS=0x%08x FIFO=0x%08x FE_ESR=0x%08x GR_INTR=0x%08x GR_EXC=0x%08x INST=0x%08x CHAN=0x%08x PFIFO_INTR=0x%08x PBDMA0_ST=0x%08x PBDMA0_I0=0x%08x PBDMA0_I1=0x%08x ENG0_ST=0x%08x FECS_CTX=0x%08x)\n",
				is_launch ? "QMD launch" : "channel init",
				target_fence, READ_ONCE(*sem), gp_get, dev->gr_gp_put,
				ioread32(dev->bar0 + NV_PPBDMA0_GP_PUT),
				ioread32(dev->bar0 + NV_PPBDMA0_GP_GET),
				ioread32(dev->bar0 + NV_PPBDMA0_GP_FETCH),
				ioread32(dev->bar0 + NV_PPBDMA0_GET),
				ioread32(dev->bar0 + NV_PPBDMA0_PUT),
				ioread32(dev->bar0 + NV_PPBDMA0_TARGET),
				ioread32(dev->bar0 + NV_PPBDMA0_HCE_STATE),
				ioread32(dev->bar0 + NV_PPBDMA0_USERD_GP_PUT),
				ioread32(dev->bar0 + NV_PPBDMA0_CHANNEL),
				ioread32(dev->bar0 + NV_PFIFO_TU102_PBDMA_EN),
				ioread32(dev->bar0 + NV_PGRAPH_STATUS),
				ioread32(dev->bar0 + NV_PGRAPH_FIFO),
				ioread32(dev->bar0 + NV_PGRAPH_FE_HWW_ESR),
				ioread32(dev->bar0 + NV_PGRAPH_INTR),
				ioread32(dev->bar0 + NV_PGRAPH_EXCEPTION),
				ioread32(dev->bar0 + NV_PCCSR_CHANNEL_INST(TU102_GR_CHID)),
				ioread32(dev->bar0 + NV_PCCSR_CHANNEL(TU102_GR_CHID)),
				ioread32(dev->bar0 + NV_PFIFO_INTR_0),
				ioread32(dev->bar0 + NV_PFIFO_PBDMA_STATUS(0)),
				ioread32(dev->bar0 + NV_PPBDMA_INTR_0(0)),
				ioread32(dev->bar0 + NV_PPBDMA_INTR_1(0)),
				ioread32(dev->bar0 + 0x002640U),
				ioread32(dev->bar0 + NV_PGRAPH_FECS_CURRENT_CTX));
			dev_err(&dev->pdev->dev,
				"GR fault detail (CLASS_ERR=0x%08x TRAP_ADDR=0x%08x TRAP_LO=0x%08x EXC1=0x%08x EXC2=0x%08x SKED_ESR=0x%08x SKED_ESR2=0x%08x SM0_W=0x%08x SM0_G=0x%08x SM1_W=0x%08x SM1_G=0x%08x MMU_FAULT=0x%08x)\n",
				ioread32(dev->bar0 + 0x400110U),
				ioread32(dev->bar0 + 0x400704U),
				ioread32(dev->bar0 + 0x400708U),
				ioread32(dev->bar0 + NV_PGRAPH_EXCEPTION1),
				ioread32(dev->bar0 + NV_PGRAPH_EXCEPTION2),
				ioread32(dev->bar0 + 0x407020U),
				ioread32(dev->bar0 + 0x407030U),
				ioread32(dev->bar0 + 0x419f30U),
				ioread32(dev->bar0 + 0x419f34U),
				ioread32(dev->bar0 + 0x419fb0U),
				ioread32(dev->bar0 + 0x419fb4U),
				ioread32(dev->bar0 + 0x100e20U));
			dev_err(&dev->pdev->dev,
				"GR activity (ST1=0x%08x ST2=0x%08x ACT0=0x%08x ACT1=0x%08x ACT2=0x%08x ACT3=0x%08x ACT4=0x%08x CWD_FS=0x%08x SKED_ACT=0x%08x FE_GI=0x%08x GPC0_EXC=0x%08x GPC0_ACT=0x%08x/%08x/%08x/%08x TPC0_ACT0=0x%08x TPC0_TRAP=0x%08x)\n",
				ioread32(dev->bar0 + 0x400604U),
				ioread32(dev->bar0 + 0x400608U),
				ioread32(dev->bar0 + 0x400380U),
				ioread32(dev->bar0 + 0x400384U),
				ioread32(dev->bar0 + 0x400388U),
				ioread32(dev->bar0 + 0x40038cU),
				ioread32(dev->bar0 + 0x400390U),
				ioread32(dev->bar0 + 0x405b00U),
				ioread32(dev->bar0 + 0x407054U),
				ioread32(dev->bar0 + 0x404194U),
				ioread32(dev->bar0 + 0x500c00U),
				ioread32(dev->bar0 + 0x502c80U),
				ioread32(dev->bar0 + 0x502c84U),
				ioread32(dev->bar0 + 0x502c88U),
				ioread32(dev->bar0 + 0x502c8cU),
				ioread32(dev->bar0 + 0x504500U),
				ioread32(dev->bar0 + 0x504508U));
			tu102_gsp_drain_events(dev);
			return -ETIMEDOUT;
		}
		cpu_relax();
	}

	dev->gr_synced_fence = READ_ONCE(*sem);
	if ((s32)(dev->gr_synced_fence - dev->gr_fence) >= 0)
		dev->gr_pending = false;
	return 0;
}

/* Caller holds dev->gr_lock */
static int tu102_gr_push_pb_locked(struct tu102_dev *dev, const u32 *words,
				   u32 ndwords, u32 next_fence, bool wait,
				   u32 timeout_ms, bool is_launch)
{
	u32 *gpfifo = (u32 *)dev->gr_ctrl_cpu;
	u32 *pb_base = (u32 *)((u8 *)dev->gr_ctrl_cpu + TU102_GR_PB_OFFSET);
	u32 *pb;
	u32 pb_off, gp_idx, inflight;
	u32 doorbell_val = dev->gr_doorbell_token;
	u64 pb_va;
	u32 i;
	int ret;

	if (!dev->gr_bound || !ndwords || ndwords > TU102_GR_PB_DWORDS)
		return -EINVAL;

	inflight = dev->gr_fence - dev->gr_synced_fence;
	if (dev->gr_pending &&
	    (dev->gr_pb_dword + ndwords > TU102_GR_PB_DWORDS ||
	     inflight >= TU102_GR_GPFIFO_ENTRIES - 8U)) {
		ret = tu102_gr_wait_fence_locked(dev, dev->gr_fence, 5000U, false);
		if (ret)
			return ret;
	}

	if (dev->gr_pb_dword + ndwords > TU102_GR_PB_DWORDS)
		dev->gr_pb_dword = 0;

	pb_off = dev->gr_pb_dword;
	pb = pb_base + pb_off;
	pb_va = (u64)TU102_GR_PB_OFFSET + (u64)pb_off * 4ULL;

	for (i = 0; i < ndwords; i++)
		pb[i] = words[i];

	gp_idx = dev->gr_gp_put;
	gpfifo[gp_idx * 2U + 0U] = lower_32_bits(pb_va);
	gpfifo[gp_idx * 2U + 1U] = (upper_32_bits(pb_va) & 0xffU) | BIT(9) |
				   (ndwords << 10);

	wmb();

	dev->gr_pb_dword = pb_off + ndwords;
	dev->gr_gp_put = (gp_idx + 1U) % TU102_GR_GPFIFO_ENTRIES;
	dev->gr_fence = next_fence;
	dev->gr_pending = true;

	(void)tu102_pramin_rw_u32(dev, TU102_GR_USERD_ADDR + 0x8c,
				  &dev->gr_gp_put, true);
	(void)tu102_bar1_fb_flush(dev);
	iowrite32(doorbell_val, dev->bar0 + NV_VFN_DOORBELL);

	if (!wait)
		return 0;

	return tu102_gr_wait_fence_locked(dev, next_fence, timeout_ms, is_launch);
}

/* Caller holds dev->gr_lock */
static int tu102_gr_submit_pb_locked(struct tu102_dev *dev, const u32 *words,
				     u32 ndwords, u32 next_fence,
				     u32 timeout_ms, bool is_launch)
{
	return tu102_gr_push_pb_locked(dev, words, ndwords, next_fence, true,
				       timeout_ms, is_launch);
}

static int tu102_gr_submit_ce_copy(struct tu102_dev *dev, u64 src_va,
				   u64 dst_va, u32 pitch, u32 lines)
{
	u32 pb[16];
	u32 next_fence;
	int ret;

	mutex_lock(&dev->gr_lock);
	next_fence = dev->gr_fence + 1U;
	pb[0] = 0x20018000U;		/* subc 4: SET_OBJECT */
	pb[1] = TU102_CE_CLASS;		/* 0xc5b5 (GRCE / LCE[0] on RL0) */
	pb[2] = 0x20088100U;		/* OFFSET_IN_UPPER..LINE_COUNT */
	pb[3] = upper_32_bits(src_va);
	pb[4] = lower_32_bits(src_va);
	pb[5] = upper_32_bits(dst_va);
	pb[6] = lower_32_bits(dst_va);
	pb[7] = pitch;
	pb[8] = pitch;
	pb[9] = pitch;
	pb[10] = lines;
	pb[11] = 0x20038090U;		/* SEMAPHORE_A..PAYLOAD */
	pb[12] = 0U;
	pb[13] = TU102_GR_SEM_OFFSET;
	pb[14] = next_fence;
	pb[15] = 0x838e80c0U;		/* IMMD LAUNCH_DMA: NON_PIPELINED | FLUSH | SEM_ONE_WORD | PITCH | MULTI_LINE */

	ret = tu102_gr_submit_pb_locked(dev, pb, 16U, next_fence, 1000U, false);
	if (ret == 0)
		dev->ce_fence++;
	mutex_unlock(&dev->gr_lock);
	return ret;
}

static void tu102_gr_teardown(struct tu102_dev *dev)
{
	if (dev->gr_bound) {
		iowrite32(ioread32(dev->bar0 + NV_PCCSR_CHANNEL(TU102_GR_CHID)) | BIT(11),
			  dev->bar0 + NV_PCCSR_CHANNEL(TU102_GR_CHID));
		iowrite32(0, dev->bar0 + NV_PFIFO_RUNLIST_BASE_LO(TU102_GR_RUNLIST));
		iowrite32(0, dev->bar0 + NV_PFIFO_RUNLIST_BASE_HI(TU102_GR_RUNLIST));
		iowrite32(0, dev->bar0 + NV_PFIFO_RUNLIST_SUBMIT(TU102_GR_RUNLIST));
		(void)tu102_runlist_wait(dev, TU102_GR_RUNLIST);
		iowrite32(BIT(TU102_GR_RUNLIST),
			  dev->bar0 + NV_PFIFO_RUNLIST_PREEMPT);
		udelay(50);
		iowrite32(0, dev->bar0 + NV_PCCSR_CHANNEL_INST(TU102_GR_CHID));
		dev->gr_bound = false;
	}
	if (dev->gr_ctrl_cpu) {
		dma_free_coherent(&dev->pdev->dev, TU102_GR_CTRL_SIZE,
				  dev->gr_ctrl_cpu, dev->gr_ctrl_dma);
		dev->gr_ctrl_cpu = NULL;
	}
	tu102_qmd_ring_free(dev);
	dev->gr_pending = false;
	dev->compute_ready = false;
}

static int tu102_gr_init_compute_pb(struct tu102_dev *dev)
{
	u32 init_pb[56];
	u32 tail_len;
	int ret;

	init_pb[0] = TU102_GR_MTHD_INC(NVC5C0_SET_OBJECT, 1U);
	init_pb[1] = TU102_GR_CLASS;
	init_pb[2] = TU102_GR_MTHD_INC(NVC5C0_SET_SHADER_SHARED_MEMORY_WINDOW_A, 2U);
	init_pb[3] = 0x0000000fU;	/* 0x0000000f_fe000000 (above 22 GiB VRAM) */
	init_pb[4] = 0xfe000000U;
	init_pb[5] = TU102_GR_MTHD_INC(NVC5C0_SET_SHADER_LOCAL_MEMORY_WINDOW_A, 2U);
	init_pb[6] = 0x0000000fU;	/* 0x0000000f_ff000000 (above 22 GiB VRAM) */
	init_pb[7] = 0xff000000U;
	init_pb[8] = TU102_GR_MTHD_INC(NVC5C0_SET_SHADER_LOCAL_MEMORY_A, 2U);
	init_pb[9] = upper_32_bits(TU102_GR_SLM_VA);
	init_pb[10] = lower_32_bits(TU102_GR_SLM_VA);
	init_pb[11] = TU102_GR_MTHD_INC(NVC5C0_SET_SHADER_LOCAL_MEMORY_NON_THROTTLED_A, 3U);
	init_pb[12] = 0x00000000U;	/* SIZE_UPPER */
	init_pb[13] = 0x00700000U;	/* SIZE_LOWER = 7 MiB per TPC (238 MiB <= 256 MiB SLM) */
	init_pb[14] = 0x000000ffU;	/* MAX_SM_COUNT = 0xff */
	init_pb[15] = TU102_GR_MTHD_INC(NVC5C0_SET_SPA_VERSION, 1U);
	init_pb[16] = 0x00000705U;	/* SM 7.5 (TU102) */
	init_pb[17] = TU102_GR_MTHD_INC(NVC5C0_SET_TEX_HEADER_POOL_A, 3U);
	init_pb[18] = 0x00000000U;
	init_pb[19] = 0x00000000U;
	init_pb[20] = 0x00000000U;
	init_pb[21] = TU102_GR_MTHD_INC(NVC5C0_INVALIDATE_TEXTURE_HEADER_CACHE_NO_WFI, 1U);
	init_pb[22] = 0x00000000U;
	init_pb[23] = TU102_GR_MTHD_INC(NVC5C0_SET_TEX_SAMPLER_POOL_A, 3U);
	init_pb[24] = 0x00000000U;
	init_pb[25] = 0x00000000U;
	init_pb[26] = 0x00000000U;
	init_pb[27] = TU102_GR_MTHD_INC(NVC5C0_INVALIDATE_SAMPLER_CACHE_NO_WFI, 1U);
	init_pb[28] = 0x00000000U;
	tail_len = tu102_gr_append_sync_tail(&init_pb[29], 1U);

	mutex_lock(&dev->gr_lock);
	ret = tu102_gr_submit_pb_locked(dev, init_pb, 29U + tail_len,
					1U, 1000U, false);
	mutex_unlock(&dev->gr_lock);
	return ret;
}

static int tu102_gr_setup(struct tu102_dev *dev)
{
	const struct firmware *sw_nonctx = NULL, *sw_ctx = NULL;
	const struct firmware *sw_bundle = NULL, *sw_veid = NULL, *sw_method = NULL;
	u32 orig_win, ctx_aligned, gpc_count = 0, tpc_sum = 0, attrib_sz;
	u32 p, q, sched_dis;
	int ret;

	if (!dev->acr.acr_ready || !dev->ce_ready)
		return -ENODEV;

	ret = request_firmware(&sw_nonctx, "nvidia/tu102/gr/sw_nonctx.bin",
			       &dev->pdev->dev);
	if (ret)
		goto out;
	ret = request_firmware(&sw_ctx, "nvidia/tu102/gr/sw_ctx.bin",
			       &dev->pdev->dev);
	if (ret)
		goto out;
	ret = request_firmware(&sw_bundle, "nvidia/tu102/gr/sw_bundle_init.bin",
			       &dev->pdev->dev);
	if (ret)
		goto out;
	ret = request_firmware(&sw_veid, "nvidia/tu102/gr/sw_veid_bundle_init.bin",
			       &dev->pdev->dev);
	if (ret)
		goto out;
	ret = request_firmware(&sw_method, "nvidia/tu102/gr/sw_method_init.bin",
			       &dev->pdev->dev);
	if (ret)
		goto out;

	dev->gr_ctrl_cpu = dma_alloc_coherent(&dev->pdev->dev, TU102_GR_CTRL_SIZE,
					      &dev->gr_ctrl_dma, GFP_KERNEL);
	if (!dev->gr_ctrl_cpu) {
		ret = -ENOMEM;
		goto out;
	}

	ret = tu102_qmd_ring_alloc(dev);
	if (ret)
		goto out;

	/*
	 * Match Nouveau initialization order:
	 *   1. Reset PGRAPH, mirror FB MMU, load sw_nonctx + init_fs + exceptions
	 *   2. Bootstrap FECS/GPCCS in LS mode via SEC2 ACR and start ctxctl
	 */
	ret = tu102_gr_init_hw_state(dev, sw_nonctx, &gpc_count, &tpc_sum);
	if (ret)
		goto out;

	ret = tu102_acr_boot_gr_falcons(dev);
	if (ret)
		goto out;

	if (dev->acr.fecs_ctx_size < SZ_4K || dev->acr.fecs_ctx_size > 0x180000U) {
		dev_err(&dev->pdev->dev, "GR: unexpected fecs_ctx_size 0x%x\n",
			dev->acr.fecs_ctx_size);
		ret = -EINVAL;
		goto out;
	}

	attrib_sz = ALIGN((tpc_sum * 0x0c00U + gpc_count * 6U * 0x0fa8U) * 32U, 128U);
	if (attrib_sz > TU102_GR_ATTRIB_MAX_SIZE) {
		dev_warn(&dev->pdev->dev,
			 "GR: clamping attrib_cb size 0x%x -> 0x%x\n",
			 attrib_sz, TU102_GR_ATTRIB_MAX_SIZE);
		attrib_sz = TU102_GR_ATTRIB_MAX_SIZE;
	}

	/* 2. Build GR Ver2 5-level MMU page tables + Golden Instance Block */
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
	tu102_pramin_zero_4k_win(dev, TU102_GR_RUNL_ADDR);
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

	/* Map full VRAM huge pages [0x10000000, vram_size - 256M) into GR MMU */
	tu102_mmu_map_vram_huge_win(dev, TU102_GR_PD1_ADDR, TU102_GR_PD0_POOL_BASE,
				    TU102_GR_PT0_ADDR, TU102_CH_PT1_ADDR,
				    TU102_CH_PT2_ADDR, TU102_GR_PT3_ADDR,
				    TU102_GR_PT4_ADDR, false);
	tu102_pramin_set_window(dev, TU102_GR_BASE);

	/* Golden temp instance block */
	tu102_write_inst_pdb_win(dev, TU102_GR_GOLD_INST_ADDR, TU102_GR_PD3_ADDR);
	tu102_pramin_write32_win(dev, TU102_GR_GOLD_INST_ADDR + 0x210,
				 lower_32_bits(TU102_GR_GOLD_SAVE_VA | 4ULL));
	tu102_pramin_write32_win(dev, TU102_GR_GOLD_INST_ADDR + 0x214,
				 upper_32_bits(TU102_GR_GOLD_SAVE_VA | 4ULL));
	tu102_pramin_write32_win(dev, TU102_GR_GOLD_INST_ADDR + 0x0ac, BIT(16));

	(void)ioread32(dev->bar0 + NV_PBUS_BAR0_WINDOW);
	tu102_pramin_restore_window(dev, orig_win);
	mutex_unlock(&dev->pramin_lock);

	ret = tu102_bar1_fb_flush(dev);
	if (ret)
		goto out;
	ret = tu102_vmm_flush_pdb(dev, TU102_GR_PD3_ADDR, false);
	if (ret)
		goto out;

	/* Zero Golden CTX + GR state buffers */
	ctx_aligned = ALIGN(dev->acr.fecs_ctx_size, 256U);
	tu102_acr_vram_zero(dev, TU102_GR_GOLD_CTX_VA, SZ_4K);
	tu102_acr_vram_zero(dev, TU102_GR_GOLD_SAVE_VA, ALIGN(ctx_aligned, SZ_4K));
	tu102_acr_vram_zero(dev, TU102_GR_PAGEPOOL_VA, SZ_128K);
	tu102_acr_vram_zero(dev, TU102_GR_BUNDLE_VA, SZ_16K);
	tu102_acr_vram_zero(dev, TU102_GR_UNKNOWN_VA, 0x80000U);
	tu102_acr_vram_zero(dev, TU102_GR_ATTRIB_VA, SZ_64K);
	tu102_acr_vram_zero(dev, TU102_GR_SCRATCH_VA, SZ_64K);
	tu102_acr_vram_zero(dev, TU102_GR_SLM_VA, SZ_64K);

	/* 3. Capture Golden GR Context via FECS */
	ret = tu102_gr_capture_golden_ctx(dev, sw_ctx, sw_bundle, sw_veid,
					  sw_method, attrib_sz);
	if (ret)
		goto out;

	dev_info(&dev->pdev->dev,
		 "GR post-golden checkpoint (STATUS=0x%08x TPC0_ACT0=0x%08x)\n",
		 ioread32(dev->bar0 + NV_PGRAPH_STATUS),
		 ioread32(dev->bar0 + 0x504500U));

	/* 4. Copy Golden GR Context into Channel 1 context buffer using CE */
	mutex_lock(&dev->ce_lock);
	ret = tu102_ce_copy_locked(dev, TU102_GR_GOLD_SAVE_VA,
				   TU102_GR_CH_CTX_VA, ctx_aligned);
	mutex_unlock(&dev->ce_lock);
	if (ret)
		goto out;

	tu102_gr_patch_ctx_hdr(dev, TU102_GR_CH_CTX_VA, true);
	ret = tu102_bar1_fb_flush(dev);
	if (ret)
		goto out;

	/* Hand off CHID=0 from RL8 (LCE[2]) to Unified RL0 (GR + GRCE) */
	mutex_lock(&dev->ce_lock);
	tu102_ce_unbind_rl8(dev);
	mutex_unlock(&dev->ce_lock);

	tu102_acr_vram_zero(dev, TU102_CE_CTX_VRAM_ADDR, SZ_16K);

	/* 5. Build Unified Channel 0 Instance Block (GR + GRCE) + Runlist 0 (TSG 0 + Channel 0) */
	mutex_lock(&dev->pramin_lock);
	orig_win = ioread32(dev->bar0 + NV_PBUS_BAR0_WINDOW);
	tu102_pramin_set_window(dev, TU102_GR_BASE);

	tu102_gr_write_ramfc_win(dev, TU102_GR_INST_ADDR, TU102_GR_USERD_ADDR, 9U,
				 TU102_GR_CHID);
	tu102_write_inst_pdb_win(dev, TU102_GR_INST_ADDR, TU102_GR_PD3_ADDR);
	tu102_pramin_write32_win(dev, TU102_GR_INST_ADDR + 0x210,
				 lower_32_bits(TU102_GR_CH_CTX_VA | 4ULL));
	tu102_pramin_write32_win(dev, TU102_GR_INST_ADDR + 0x214,
				 upper_32_bits(TU102_GR_CH_CTX_VA | 4ULL));
	tu102_pramin_write32_win(dev, TU102_GR_INST_ADDR + 0x220,
				 lower_32_bits(TU102_CE_CTX_VRAM_ADDR));
	tu102_pramin_write32_win(dev, TU102_GR_INST_ADDR + 0x224,
				 upper_32_bits(TU102_CE_CTX_VRAM_ADDR));
	tu102_pramin_write32_win(dev, TU102_GR_INST_ADDR + 0x0ac,
				 BIT(16) | BIT(17));

	/* Runlist 0 entry 0: TSG header */
	tu102_pramin_write32_win(dev, TU102_GR_RUNL_ADDR + 0x0, 0x80030001U);
	tu102_pramin_write32_win(dev, TU102_GR_RUNL_ADDR + 0x4, 1U);
	tu102_pramin_write32_win(dev, TU102_GR_RUNL_ADDR + 0x8, TU102_GR_CHID);
	tu102_pramin_write32_win(dev, TU102_GR_RUNL_ADDR + 0xc, 0U);

	/* Runlist 0 entry 1: Channel 1 */
	tu102_pramin_write32_win(dev, TU102_GR_RUNL_ADDR + 0x10,
				 lower_32_bits(TU102_GR_USERD_ADDR));
	tu102_pramin_write32_win(dev, TU102_GR_RUNL_ADDR + 0x14,
				 upper_32_bits(TU102_GR_USERD_ADDR));
	tu102_pramin_write32_win(dev, TU102_GR_RUNL_ADDR + 0x18,
				 lower_32_bits(TU102_GR_INST_ADDR) | TU102_GR_CHID);
	tu102_pramin_write32_win(dev, TU102_GR_RUNL_ADDR + 0x1c,
				 upper_32_bits(TU102_GR_INST_ADDR));

	(void)ioread32(dev->bar0 + NV_PBUS_BAR0_WINDOW);
	tu102_pramin_restore_window(dev, orig_win);
	mutex_unlock(&dev->pramin_lock);

	ret = tu102_bar1_fb_flush(dev);
	if (ret)
		goto out;
	ret = tu102_vmm_flush_pdb(dev, TU102_GR_PD3_ADDR, false);
	if (ret)
		goto out;

	/* 6. Re-init PBDMA0/1, preempt Runlist 0, bind Channel 1 & submit Runlist 0 */
	iowrite32(ioread32(dev->bar0 + NV_PFIFO_TU102_PBDMA_EN) | 0x80000000U,
		  dev->bar0 + NV_PFIFO_TU102_PBDMA_EN);
	for (q = 0; q < 2U; q++) {
		u32 hce = ioread32(dev->bar0 + NV_PPBDMA_HCE_CTRL(q));

		iowrite32(hce & 0xeffffeffU, dev->bar0 + NV_PPBDMA_HCE_CTRL(q));
		iowrite32(0xffffffffU, dev->bar0 + NV_PPBDMA_INTR_0(q));
		iowrite32(0xfffffeffU, dev->bar0 + NV_PPBDMA_INTR_EN_0(q));
		iowrite32(0xffffffffU, dev->bar0 + NV_PPBDMA_INTR_1(q));
		iowrite32(0xffffffffU, dev->bar0 + NV_PPBDMA_INTR_EN_1(q));
		iowrite32(0x000f4240U, dev->bar0 + NV_PPBDMA_TIMEOUT(q));
	}
	iowrite32(BIT(TU102_GR_RUNLIST), dev->bar0 + NV_PFIFO_RUNLIST_PREEMPT);
	udelay(50);
	iowrite32(ioread32(dev->bar0 + NV_PCCSR_CHANNEL(TU102_GR_CHID)) | BIT(11),
		  dev->bar0 + NV_PCCSR_CHANNEL(TU102_GR_CHID));
	iowrite32(0, dev->bar0 + NV_PCCSR_CHANNEL_INST(TU102_GR_CHID));

	iowrite32(0x80000000U | (u32)(TU102_GR_INST_ADDR >> 12),
		  dev->bar0 + NV_PCCSR_CHANNEL_INST(TU102_GR_CHID));
	iowrite32(ioread32(dev->bar0 + NV_PCCSR_CHANNEL(TU102_GR_CHID)) | BIT(10),
		  dev->bar0 + NV_PCCSR_CHANNEL(TU102_GR_CHID));

	sched_dis = ioread32(dev->bar0 + NV_PFIFO_SCHED_DISABLE);
	if (sched_dis & BIT(TU102_GR_RUNLIST))
		iowrite32(sched_dis & ~BIT(TU102_GR_RUNLIST),
			  dev->bar0 + NV_PFIFO_SCHED_DISABLE);

	iowrite32(lower_32_bits(TU102_GR_RUNL_ADDR),
		  dev->bar0 + NV_PFIFO_RUNLIST_BASE_LO(TU102_GR_RUNLIST));
	iowrite32(upper_32_bits(TU102_GR_RUNL_ADDR),
		  dev->bar0 + NV_PFIFO_RUNLIST_BASE_HI(TU102_GR_RUNLIST));
	iowrite32(2U, dev->bar0 + NV_PFIFO_RUNLIST_SUBMIT(TU102_GR_RUNLIST));
	ret = tu102_runlist_wait(dev, TU102_GR_RUNLIST);
	if (ret) {
		iowrite32(0, dev->bar0 + NV_PCCSR_CHANNEL_INST(TU102_GR_CHID));
		goto out;
	}

	dev->gr_doorbell_token = (TU102_GR_RUNLIST << 16) | TU102_GR_CHID;
	iowrite32(dev->gr_doorbell_token, dev->bar0 + NV_VFN_DOORBELL);

	dev->gr_gp_put = 0;
	dev->gr_pb_dword = 0;
	dev->gr_fence = 0;
	dev->gr_synced_fence = 0;
	dev->gr_pending = false;
	dev->gr_bound = true;

	/* 7. Bind TURING_COMPUTE_A (0xc5c0) + memory windows (above 22 GiB) & 256 MiB SLM */
	ret = tu102_gr_init_compute_pb(dev);
	if (ret) {
		tu102_gr_teardown(dev);
		mutex_lock(&dev->ce_lock);
		tu102_ce_rebind_rl8(dev);
		mutex_unlock(&dev->ce_lock);
		goto out;
	}

	dev_info(&dev->pdev->dev,
		 "GR post-init_pb checkpoint (STATUS=0x%08x TPC0_ACT0=0x%08x)\n",
		 ioread32(dev->bar0 + NV_PGRAPH_STATUS),
		 ioread32(dev->bar0 + 0x504500U));

	/* Verify GRCE (0xc5b5 LCE[0]) also works on the Unified RL0 CHID=0 channel */
	ret = tu102_gr_submit_ce_copy(dev, TU102_GR_SCRATCH_VA,
				      TU102_GR_SCRATCH_VA + 0x100ULL, 64U, 1U);
	if (ret) {
		dev_warn(&dev->pdev->dev,
			 "GR 0xc5c0 OK (fence=1) but GRCE 0xc5b5 self-test failed: %d\n",
			 ret);
		tu102_gr_teardown(dev);
		mutex_lock(&dev->ce_lock);
		tu102_ce_rebind_rl8(dev);
		mutex_unlock(&dev->ce_lock);
		goto out;
	}

	dev->ce_on_gr_chan = true;
	dev->compute_ready = true;
	dev_info(&dev->pdev->dev,
		 "GR+GRCE Unified Channel (0xc5c0+0xc5b5 runlist=%u chid=%u): READY (golden_ctx=0x%x fence=%u)\n",
		 TU102_GR_RUNLIST, TU102_GR_CHID, dev->acr.fecs_ctx_size, dev->gr_fence);
	dev_info(&dev->pdev->dev,
		 "GR idle state (STATUS=0x%08x ACT0=0x%08x ACT4=0x%08x GPC0_ACT3=0x%08x TPC0_ACT0=0x%08x SKED_ACT=0x%08x FE_GI=0x%08x GPC0_PES=0x%x/%x/%x)\n",
		 ioread32(dev->bar0 + NV_PGRAPH_STATUS),
		 ioread32(dev->bar0 + 0x400380U),
		 ioread32(dev->bar0 + 0x400390U),
		 ioread32(dev->bar0 + 0x502c8cU),
		 ioread32(dev->bar0 + 0x504500U),
		 ioread32(dev->bar0 + 0x407054U),
		 ioread32(dev->bar0 + 0x404194U),
		 ioread32(dev->bar0 + 0x500c30U),
		 ioread32(dev->bar0 + 0x500c34U),
		 ioread32(dev->bar0 + 0x500c38U));

out:
	if (ret && dev->gr_ctrl_cpu && !dev->gr_bound) {
		dma_free_coherent(&dev->pdev->dev, TU102_GR_CTRL_SIZE,
				  dev->gr_ctrl_cpu, dev->gr_ctrl_dma);
		dev->gr_ctrl_cpu = NULL;
	}
	release_firmware(sw_method);
	release_firmware(sw_veid);
	release_firmware(sw_bundle);
	release_firmware(sw_ctx);
	release_firmware(sw_nonctx);
	return ret;
}

static int tu102_gr_launch_qmd(struct tu102_dev *dev,
			       struct tu102_compute_launch *req)
{
	u32 pb[26];
	u32 next_fence, timeout_ms, tail_len;
	int ret;

	if (!dev->compute_ready || !dev->gr_bound) {
		req->status = (u32)(-ENXIO);
		return -ENXIO;
	}

	timeout_ms = req->timeout_ms ? req->timeout_ms : 2000U;
	timeout_ms = clamp_t(u32, timeout_ms, 100U, 10000U);

	mutex_lock(&dev->gr_lock);
	(void)tu102_bar1_fb_flush(dev);

	next_fence = dev->gr_fence + 1U;
	pb[0] = TU102_GR_MTHD_INC(NVC5C0_INVALIDATE_SKED_CACHES, 1U);
	pb[1] = 0U;
	pb[2] = TU102_GR_MTHD_INC(NVC5C0_INVALIDATE_SHADER_CACHES_NO_WFI, 1U);
	pb[3] = 0x00001011U;	/* INSTRUCTION | GLOBAL_DATA | CONSTANT */
	pb[4] = TU102_GR_MTHD_INC(NVC5C0_SEND_PCAS_A, 1U);
	pb[5] = (u32)(req->qmd_va >> 8);
	pb[6] = TU102_GR_MTHD_INC(NVC5C0_SEND_SIGNALING_PCAS_B, 1U);
	pb[7] = 0x00000003U;	/* INVALIDATE (bit 0) | SCHEDULE (bit 1) */
	tail_len = tu102_gr_append_sync_tail(&pb[8], next_fence);

	ret = tu102_gr_submit_pb_locked(dev, pb, 8U + tail_len,
					next_fence, timeout_ms, true);
	if (ret == 0) {
		(void)tu102_bar1_fb_flush(dev);
	} else {
		u32 hw50 = 0, hw51 = 0, hw52 = 0, hw53 = 0, sem_val = 0;
		u32 c_lo = 0, c_hi = 0, c0 = 0, c1 = 0;
		u64 c_va = 0;
		u32 g, t, found = 0;

		(void)tu102_bar1_fb_flush(dev);
		(void)tu102_pramin_rw_u32(dev, req->qmd_va + 50U * 4U, &hw50, false);
		(void)tu102_pramin_rw_u32(dev, req->qmd_va + 51U * 4U, &hw51, false);
		(void)tu102_pramin_rw_u32(dev, req->qmd_va + 52U * 4U, &hw52, false);
		(void)tu102_pramin_rw_u32(dev, req->qmd_va + 53U * 4U, &hw53, false);
		if (req->sem_va)
			(void)tu102_pramin_rw_u32(dev, req->sem_va, &sem_val, false);
		if (req->cbuf0_va) {
			(void)tu102_pramin_rw_u32(dev, req->cbuf0_va + 0x170ULL, &c_lo, false);
			(void)tu102_pramin_rw_u32(dev, req->cbuf0_va + 0x174ULL, &c_hi, false);
			c_va = ((u64)c_hi << 32) | c_lo;
			if (c_va >= TU102_CE_VRAM_VA && c_va + 8ULL <= dev->vram_size) {
				(void)tu102_pramin_rw_u32(dev, c_va, &c0, false);
				(void)tu102_pramin_rw_u32(dev, c_va + 4ULL, &c1, false);
			}
		}
		dev_err(&dev->pdev->dev,
			"GR QMD HW state (qmd=0x%llx hw50=0x%08x hw51=0x%08x hw52=0x%08x hw53=0x%08x sem_va=0x%llx sem_val=0x%08x c_va=0x%llx c0=0x%08x c1=0x%08x)\n",
			req->qmd_va, hw50, hw51, hw52, hw53, req->sem_va, sem_val, c_va, c0, c1);
		dev_err(&dev->pdev->dev,
			"GR CWD regs (PART_CTL=0x%08x PART_DATA=0x%08x 5b50=0x%08x GTID0=0x%08x SMID0=0x%08x DIST1=0x%08x SKIP0=0x%08x DS_ATTR=0x%08x DS_ALPHA=0x%08x)\n",
			ioread32(dev->bar0 + 0x405b2cU),
			ioread32(dev->bar0 + 0x405b30U),
			ioread32(dev->bar0 + 0x405b50U),
			ioread32(dev->bar0 + 0x405b60U),
			ioread32(dev->bar0 + 0x405ba0U),
			ioread32(dev->bar0 + 0x4064c4U),
			ioread32(dev->bar0 + 0x4064d0U),
			ioread32(dev->bar0 + 0x405830U),
			ioread32(dev->bar0 + 0x40585cU));
		dev_err(&dev->pdev->dev,
			"GR SM/MMU regs (MMU_CTL=0x%08x LTCS=0x%08x MMU_PM=0x%08x CB_A=0x%08x CB_S=0x%08x PPC0=0x%08x/%08x/%08x TPC0=0x%08x/%08x/%08x)\n",
			ioread32(dev->bar0 + 0x418880U),
			ioread32(dev->bar0 + 0x4188acU),
			ioread32(dev->bar0 + 0x4188b0U),
			ioread32(dev->bar0 + 0x419e00U),
			ioread32(dev->bar0 + 0x419e04U),
			ioread32(dev->bar0 + 0x5030c0U),
			ioread32(dev->bar0 + 0x5030f0U),
			ioread32(dev->bar0 + 0x5030f4U),
			ioread32(dev->bar0 + 0x504430U),
			ioread32(dev->bar0 + 0x504608U),
			ioread32(dev->bar0 + 0x504610U));
		dev_err(&dev->pdev->dev,
			"GR CWD/SKED/TPC detail (4041b8=0x%08x 4041c4=0x%08x 5b04=0x%08x 5b10=0x%08x 5b20=0x%08x 5b28=0x%08x 7040=0x%08x 7048=0x%08x 70a0=0x%08x TPC0_ACT1=0x%08x SM_W_A0=0x%08x/%08x)\n",
			ioread32(dev->bar0 + 0x4041b8U),
			ioread32(dev->bar0 + 0x4041c4U),
			ioread32(dev->bar0 + 0x405b04U),
			ioread32(dev->bar0 + 0x405b10U),
			ioread32(dev->bar0 + 0x405b20U),
			ioread32(dev->bar0 + 0x405b28U),
			ioread32(dev->bar0 + 0x407040U),
			ioread32(dev->bar0 + 0x407048U),
			ioread32(dev->bar0 + 0x4070a0U),
			ioread32(dev->bar0 + 0x504504U),
			ioread32(dev->bar0 + 0x504600U),
			ioread32(dev->bar0 + 0x504604U));
		for (g = 0; g < 6U && found < 4U; g++) {
			u32 ntpc = ioread32(dev->bar0 + NV_PGRAPH_PRI_GPC_GPCCS_CFG(g)) & 0x1fU;

			for (t = 0; t < ntpc && found < 4U; t++) {
				u32 off = ((g << 4) + t) << 11;
				u32 trap = ioread32(dev->bar0 + 0x504508U + off);
				u32 w0 = ioread32(dev->bar0 + 0x504730U + off);
				u32 g0 = ioread32(dev->bar0 + 0x504734U + off);
				u32 w1 = ioread32(dev->bar0 + 0x5047b0U + off);
				u32 g1 = ioread32(dev->bar0 + 0x5047b4U + off);

				if (trap || w0 || g0 || w1 || g1) {
					dev_err(&dev->pdev->dev,
						"GR SM trap GPC%u/TPC%u: TPC_TRAP=0x%08x SM0(W=0x%08x G=0x%08x) SM1(W=0x%08x G=0x%08x)\n",
						g, t, trap, w0, g0, w1, g1);
					found++;
				}
			}
		}
	}
	mutex_unlock(&dev->gr_lock);

	if (ret) {
		req->status = (u32)ret;
		return ret;
	}

	req->launched = 1;
	req->status = 0;
	return 0;
}

static int tu102_gr_sync(struct tu102_dev *dev, u32 target_fence, u32 timeout_ms)
{
	u32 wait_fence;
	int ret = 0;

	if (!dev->compute_ready || !dev->gr_bound)
		return -ENXIO;

	mutex_lock(&dev->gr_lock);
	if (READ_ONCE(dev->gr_pending)) {
		wait_fence = target_fence ? target_fence : dev->gr_fence;
		if ((s32)(wait_fence - dev->gr_synced_fence) > 0) {
			ret = tu102_gr_wait_fence_locked(dev, wait_fence,
							 timeout_ms ? timeout_ms : 5000U,
							 true);
			if (!ret)
				(void)tu102_bar1_fb_flush(dev);
		} else {
			dev->gr_pending = false;
		}
	}
	mutex_unlock(&dev->gr_lock);
	return ret;
}

static bool tu102_qmd_va_valid(struct tu102_dev *dev, u64 va,
			       struct file *owner)
{
	if (!va || (va & 0xffULL))
		return false;
	if (tu102_vram_range_valid(dev, va, 256ULL, owner))
		return true;
	if (dev->qmd_ring_ready && va >= TU102_QMD_RING_VA &&
	    va + 256ULL <= TU102_QMD_RING_VA + TU102_QMD_RING_SIZE)
		return true;
	return false;
}

static int tu102_gr_submit_batch(struct tu102_dev *dev,
				 struct tu102_compute_batch *req,
				 struct file *owner)
{
	u32 *gpfifo, *pb_base, *pb;
	u64 *qvas;
	u64 pb_va;
	u32 k, pos = 0, ndwords, pb_off, gp_idx, inflight;
	u32 next_fence, timeout_ms, tail_len, doorbell_val;
	bool async, serialize, scratch_alloc = false;
	int ret;

	if (!dev->compute_ready || !dev->gr_bound) {
		req->status = (u32)(-ENXIO);
		return -ENXIO;
	}
	if (!req->count || req->count > TU102_MAX_BATCH_QMDS || !req->qmd_vas) {
		req->status = (u32)(-EINVAL);
		return -EINVAL;
	}

	serialize = !!(req->flags & TU102_LAUNCH_SERIALIZE);
	async = !!(req->flags & TU102_LAUNCH_ASYNC);
	ndwords = 4U + req->count * (serialize ? 6U : 4U) -
		  (serialize ? 2U : 0U) + 15U;
	if (!ndwords || ndwords > TU102_GR_PB_DWORDS) {
		req->status = (u32)(-EINVAL);
		return -EINVAL;
	}

	timeout_ms = req->timeout_ms ? clamp_t(u32, req->timeout_ms, 100U, 30000U) : 5000U;

	mutex_lock(&dev->gr_lock);
	qvas = dev->gr_qva_scratch;
	if (!qvas) {
		qvas = kmalloc_array(req->count, sizeof(u64), GFP_KERNEL);
		if (!qvas) {
			mutex_unlock(&dev->gr_lock);
			req->status = (u32)(-ENOMEM);
			return -ENOMEM;
		}
		scratch_alloc = true;
	}

	if (copy_from_user(qvas, (const void __user *)(uintptr_t)req->qmd_vas,
			   (size_t)req->count * sizeof(u64))) {
		ret = -EFAULT;
		goto out_unlock;
	}

	for (k = 0; k < req->count; k++) {
		if (!tu102_qmd_va_valid(dev, qvas[k], owner)) {
			ret = -EINVAL;
			goto out_unlock;
		}
	}

	gpfifo = (u32 *)dev->gr_ctrl_cpu;
	pb_base = (u32 *)((u8 *)dev->gr_ctrl_cpu + TU102_GR_PB_OFFSET);
	doorbell_val = dev->gr_doorbell_token;

	inflight = dev->gr_fence - dev->gr_synced_fence;
	if (dev->gr_pending &&
	    (dev->gr_pb_dword + ndwords > TU102_GR_PB_DWORDS ||
	     inflight >= TU102_GR_GPFIFO_ENTRIES - 8U)) {
		ret = tu102_gr_wait_fence_locked(dev, dev->gr_fence, 5000U, false);
		if (ret)
			goto out_unlock;
	}

	if (dev->gr_pb_dword + ndwords > TU102_GR_PB_DWORDS)
		dev->gr_pb_dword = 0;

	pb_off = dev->gr_pb_dword;
	pb = pb_base + pb_off;
	pb_va = (u64)TU102_GR_PB_OFFSET + (u64)pb_off * 4ULL;
	next_fence = dev->gr_fence + 1U;

	pb[pos++] = TU102_GR_MTHD_INC(NVC5C0_INVALIDATE_SKED_CACHES, 1U);
	pb[pos++] = 0U;
	pb[pos++] = TU102_GR_MTHD_INC(NVC5C0_INVALIDATE_SHADER_CACHES_NO_WFI, 1U);
	pb[pos++] = 0x00001011U;

	for (k = 0; k < req->count; k++) {
		pb[pos++] = TU102_GR_MTHD_INC(NVC5C0_SEND_PCAS_A, 1U);
		pb[pos++] = (u32)(qvas[k] >> 8);
		pb[pos++] = TU102_GR_MTHD_INC(NVC5C0_SEND_SIGNALING_PCAS_B, 1U);
		pb[pos++] = 0x00000003U;
		if (serialize && k + 1U < req->count) {
			pb[pos++] = TU102_GR_MTHD_INC(NVC5C0_WAIT_FOR_IDLE, 1U);
			pb[pos++] = 0U;
		}
	}

	tail_len = tu102_gr_append_sync_tail(&pb[pos], next_fence);
	pos += tail_len;
	WARN_ON_ONCE(pos != ndwords);

	gp_idx = dev->gr_gp_put;
	gpfifo[gp_idx * 2U + 0U] = lower_32_bits(pb_va);
	gpfifo[gp_idx * 2U + 1U] = (upper_32_bits(pb_va) & 0xffU) | BIT(9) |
				   (pos << 10);

	wmb();

	dev->gr_pb_dword = pb_off + pos;
	dev->gr_gp_put = (gp_idx + 1U) % TU102_GR_GPFIFO_ENTRIES;
	dev->gr_fence = next_fence;
	dev->gr_pending = true;

	(void)tu102_pramin_rw_u32(dev, TU102_GR_USERD_ADDR + 0x8c,
				  &dev->gr_gp_put, true);
	(void)tu102_bar1_fb_flush(dev);
	iowrite32(doorbell_val, dev->bar0 + NV_VFN_DOORBELL);

	if (!async) {
		ret = tu102_gr_wait_fence_locked(dev, next_fence, timeout_ms, true);
		if (ret == 0)
			(void)tu102_bar1_fb_flush(dev);
	} else {
		ret = 0;
	}

	req->fence_out = next_fence;

out_unlock:
	if (scratch_alloc)
		kfree(qvas);
	mutex_unlock(&dev->gr_lock);

	req->status = (u32)ret;
	return ret;
}
