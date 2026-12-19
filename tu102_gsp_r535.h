/* SPDX-License-Identifier: GPL-2.0 */
/*
 * NVIDIA GSP-RM 535.113.01 ABI structures and constants for TU102 (RTX 2080 Ti).
 * Layouts match Linux v6.12 Nouveau nvrm/535.113.01 headers (natural C ABI alignment).
 */
#ifndef TU102_GSP_R535_H
#define TU102_GSP_R535_H

#include <linux/types.h>
#include <linux/scatterlist.h>
#include <linux/mutex.h>

#define GSP_PAGE_SHIFT				12
#define GSP_PAGE_SIZE				(1U << GSP_PAGE_SHIFT)
#define GSP_MSG_MIN_SIZE			GSP_PAGE_SIZE
#define GSP_MSG_MAX_SIZE			(GSP_PAGE_SIZE * 16U)

/* Falcon DMA context index */
#define TU102_FALCON_DMAIDX_PHYS_SYS_NCOH	4U

/* TU102 GSP / WPR2 / FWSEC MMIO registers */
#define NV_PGSP_FALCON_BASE			0x110000U
#define NV_PGSP_RISCV_CPUCTL			0x111240U
#define NV_PGSP_QUEUE_HEAD(i)			(0x110c00U + ((i) * 8U))
#define NV_PGSP_FALCON_OS			0x110080U
#define NV_PSEC_FALCON_BASE			0x840000U
#define NV_PBUS_VBIOS_SCRATCH(i)		(0x001400U + ((i) * 4U))
#define NV_PFB_PRI_MMU_WPR2_ADDR_LO		0x1fa824U
#define NV_PFB_PRI_MMU_WPR2_ADDR_HI		0x1fa828U
#define NV_PDISP_VGA_WORKSPACE_BASE		0x625f04U
#define NV_PROM_BASE				0x300000U
#define NV_PROM_MAX_SIZE			0x100000U
#define NV_PBUS_PCI_NV_20			0x088050U
#define NV_GSP_CORE_RESUME_STAT			0x1180f8U

/* GSP WPR heap sizing parameters (r535.113.01) */
#define GSP_FW_HEAP_BASE_SIZE			(8ULL << 20)
#define GSP_FW_HEAP_MIN_SIZE			(64ULL << 20)
#define GSP_FW_HEAP_SIZE_PER_GB_FB		(96ULL << 10)
#define GSP_FW_HEAP_CLIENT_ALLOC_SIZE		((48ULL << 10) * 2048ULL)

/* NVFW HS v2 headers (used by booter_load-535.113.01.bin / booter_unload-535.113.01.bin) */
struct r535_nvfw_hs_header_v2 {
	u32 sig_prod_offset;
	u32 sig_prod_size;
	u32 patch_loc;
	u32 patch_sig;
	u32 meta_data_offset;
	u32 meta_data_size;
	u32 num_sig;
	u32 header_offset;
	u32 header_size;
};

struct r535_nvfw_hs_load_header_v2 {
	u32 os_code_offset;
	u32 os_code_size;
	u32 os_data_offset;
	u32 os_data_size;
	u32 num_apps;
	struct {
		u32 offset;
		u32 size;
	} app[];
};

struct r535_nvfw_bl_desc {
	u32 start_tag;
	u32 dmem_load_off;
	u32 code_off;
	u32 code_size;
	u32 data_off;
	u32 data_size;
};

/* VBIOS FWSEC ucode descriptors & DMEMMAPPER */
struct r535_fwsec_ucode_desc_v2 {
	u32 hdr;
	u32 stored_size;
	u32 uncompressed_size;
	u32 virtual_entry;
	u32 interface_offset;
	u32 imem_phys_base;
	u32 imem_load_size;
	u32 imem_virt_base;
	u32 imem_sec_base;
	u32 imem_sec_size;
	u32 dmem_offset;
	u32 dmem_phys_base;
	u32 dmem_load_size;
	u32 alt_imem_load_size;
	u32 alt_dmem_load_size;
};

struct r535_falcon_appif_hdr_v1 {
	u8 ver;
	u8 hdr;
	u8 len;
	u8 cnt;
};

#define R535_FALCON_APPIF_ID_DMEMMAPPER		0x00000004U
#define R535_FALCON_APPIF_DMEMMAPPER_CMD_FRTS	0x00000015U
#define R535_FALCON_APPIF_DMEMMAPPER_CMD_SB	0x00000019U
#define R535_FRTS_CMD_REGION_TYPE_FB		0x00000002U

struct r535_falcon_appif_v1 {
	u32 id;
	u32 dmem_base;
};

struct r535_falcon_appif_dmemmapper_v3 {
	u32 signature;
	u16 version;
	u16 size;
	u32 cmd_in_buffer_offset;
	u32 cmd_in_buffer_size;
	u32 cmd_out_buffer_offset;
	u32 cmd_out_buffer_size;
	u32 nvf_img_data_buffer_offset;
	u32 nvf_img_data_buffer_size;
	u32 printf_buffer_hdr;
	u32 ucode_build_time_stamp;
	u32 ucode_signature;
	u32 init_cmd;
	u32 ucode_feature;
	u32 ucode_cmd_mask0;
	u32 ucode_cmd_mask1;
	u32 multi_tgt_tbl;
};

struct r535_fwsec_frts_cmd {
	struct {
		u32 ver;
		u32 hdr;
		u64 addr;
		u32 size;
		u32 flags;
	} read_vbios;
	struct {
		u32 ver;
		u32 hdr;
		u32 addr;
		u32 size;
		u32 type;
	} frts_region;
};

/* RM_RISCV_UCODE_DESC (bootloader-535.113.01.bin header) */
struct r535_rm_riscv_ucode_desc {
	u32 version;
	u32 bootloader_offset;
	u32 bootloader_size;
	u32 bootloader_param_offset;
	u32 bootloader_param_size;
	u32 riscv_elf_offset;
	u32 riscv_elf_size;
	u32 app_version;
	u32 manifest_offset;
	u32 manifest_size;
	u32 monitor_data_offset;
	u32 monitor_data_size;
	u32 monitor_code_offset;
	u32 monitor_code_size;
	u32 is_monitor_enabled;
	u32 swbrom_code_offset;
	u32 swbrom_code_size;
	u32 swbrom_data_offset;
	u32 swbrom_data_size;
	u32 fb_reserved_size;
	u32 signed_as_code;
};

/* GspFwWprMeta (must be exactly 256 bytes) */
#define R535_GSP_FW_WPR_META_REVISION		1ULL
#define R535_GSP_FW_WPR_META_MAGIC		0xdc3aae21371a60b3ULL

struct r535_gsp_fw_wpr_meta {
	u64 magic;
	u64 revision;

	u64 sysmem_addr_of_radix3_elf;
	u64 size_of_radix3_elf;

	u64 sysmem_addr_of_bootloader;
	u64 size_of_bootloader;

	u64 bootloader_code_offset;
	u64 bootloader_data_offset;
	u64 bootloader_manifest_offset;

	union {
		struct {
			u64 sysmem_addr_of_signature;
			u64 size_of_signature;
		};
		struct {
			u32 gsp_fw_heap_free_list_wpr_offset;
			u32 unused0;
			u64 unused1;
		};
	};

	u64 gsp_fw_rsvd_start;

	u64 non_wpr_heap_offset;
	u64 non_wpr_heap_size;

	u64 gsp_fw_wpr_start;

	u64 gsp_fw_heap_offset;
	u64 gsp_fw_heap_size;

	u64 gsp_fw_offset;
	u64 boot_bin_offset;

	u64 frts_offset;
	u64 frts_size;

	u64 gsp_fw_wpr_end;
	u64 fb_size;

	u64 vga_workspace_offset;
	u64 vga_workspace_size;

	u64 boot_count;

	union {
		struct {
			u64 partition_rpc_addr;
			u16 partition_rpc_request_offset;
			u16 partition_rpc_reply_offset;
			u32 elf_code_offset;
			u32 elf_data_offset;
			u32 elf_code_size;
			u32 elf_data_size;
			u32 ls_ucode_version;
		};
		struct {
			u32 partition_rpc_padding[4];
			u64 sysmem_addr_of_crash_report_queue;
			u32 size_of_crash_report_queue;
			u32 ls_ucode_version_padding[1];
		};
	};

	u8  gsp_fw_heap_vf_partition_count;
	u8  padding[7];
	u64 verified;
};

/* LibOS init arguments */
#define R535_LIBOS_MEMORY_REGION_CONTIGUOUS	1
#define R535_LIBOS_MEMORY_REGION_LOC_SYSMEM	1

struct r535_libos_mem_region_init_arg {
	u64 id8;
	u64 pa;
	u64 size;
	u8  kind;
	u8  loc;
};

/* Message queue headers */
struct r535_msgq_tx_hdr {
	u32 version;
	u32 size;
	u32 msg_size;
	u32 msg_count;
	u32 write_ptr;
	u32 flags;
	u32 rx_hdr_off;
	u32 entry_off;
};

struct r535_msgq_rx_hdr {
	u32 read_ptr;
};

struct r535_msgq_hdr {
	struct r535_msgq_tx_hdr tx;
	struct r535_msgq_rx_hdr rx;
};

/* GSP_ARGUMENTS_CACHED */
struct r535_msgq_init_args {
	u64 shared_mem_phys_addr;
	u32 page_table_entry_count;
	u64 cmd_queue_offset;
	u64 stat_queue_offset;
	u64 lockless_cmd_queue_offset;
	u64 lockless_stat_queue_offset;
};

struct r535_gsp_sr_init_args {
	u32 old_level;
	u32 flags;
	u8  in_pm_transition;
};

struct r535_gsp_arguments_cached {
	struct r535_msgq_init_args msgq_init_args;
	struct r535_gsp_sr_init_args sr_init_args;
	u32 gpu_instance;
	struct {
		u64 pa;
		u64 size;
	} profiler_args;
};

/* Message queue framing + RPC header */
struct r535_gsp_msg {
	u8  auth_tag_buffer[16];
	u8  aad_buffer[16];
	u32 checksum;
	u32 sequence;
	u32 elem_count;
	u32 pad;
	u8  data[];
};

#define R535_GSP_MSG_HDR_SIZE			offsetof(struct r535_gsp_msg, data)
#define R535_GSP_RPC_HEADER_VERSION		0x03000000U
#define R535_GSP_RPC_SIGNATURE			(('C' << 24) | ('P' << 16) | ('R' << 8) | 'V')

struct r535_gsp_rpc {
	u32 header_version;
	u32 signature;
	u32 length;
	u32 function;
	u32 rpc_result;
	u32 rpc_result_private;
	u32 sequence;
	u32 spare;
	u8  data[];
};

/* RPC Function & Event IDs (535.113.01) */
#define NV_VGPU_MSG_FUNCTION_FREE			10U
#define NV_VGPU_MSG_FUNCTION_UNLOADING_GUEST_DRIVER	47U
#define NV_VGPU_MSG_FUNCTION_GET_GSP_STATIC_INFO	65U
#define NV_VGPU_MSG_FUNCTION_CONTINUATION_RECORD	71U
#define NV_VGPU_MSG_FUNCTION_GSP_SET_SYSTEM_INFO	72U
#define NV_VGPU_MSG_FUNCTION_SET_REGISTRY		73U
#define NV_VGPU_MSG_FUNCTION_GSP_RM_CONTROL		76U
#define NV_VGPU_MSG_FUNCTION_GSP_RM_ALLOC		103U

#define NV_VGPU_MSG_EVENT_GSP_INIT_DONE			0x1001U
#define NV_VGPU_MSG_EVENT_GSP_RUN_CPU_SEQUENCER		0x1002U
#define NV_VGPU_MSG_EVENT_POST_EVENT			0x1003U
#define NV_VGPU_MSG_EVENT_RC_TRIGGERED			0x1004U
#define NV_VGPU_MSG_EVENT_MMU_FAULT_QUEUED		0x1005U
#define NV_VGPU_MSG_EVENT_OS_ERROR_LOG			0x1006U
#define NV_VGPU_MSG_EVENT_UCODE_LIBOS_PRINT		0x100cU
#define NV_VGPU_MSG_EVENT_PERF_BRIDGELESS_INFO_UPDATE	0x100fU
#define NV_VGPU_MSG_EVENT_GSP_SEND_USER_SHARED_DATA	0x101bU

#define NV2080_CTRL_GPU_SET_POWER_STATE_GPU_LEVEL_0	0x00000000U
#define NV2080_CTRL_GPU_SET_POWER_STATE_GPU_LEVEL_3	0x00000003U

/* GspSystemInfo + dependencies */
#define R535_ACPI_ID_MAP_MAX_DISPLAYS			16U

struct r535_businfo {
	u16 device_id;
	u16 vendor_id;
	u16 subdevice_id;
	u16 subvendor_id;
	u8  revision_id;
};

struct r535_dod_method_data {
	u32 status;
	u32 acpi_id_list_len;
	u32 acpi_id_list[R535_ACPI_ID_MAP_MAX_DISPLAYS];
};

struct r535_jt_method_data {
	u32 status;
	u32 jt_caps;
	u16 jt_rev_id;
	u8  sbios_caps;
};

struct r535_mux_method_data_elem {
	u32 acpi_id;
	u32 mode;
	u32 status;
};

struct r535_mux_method_data {
	u32 table_len;
	struct r535_mux_method_data_elem acpi_id_mux_mode_table[R535_ACPI_ID_MAP_MAX_DISPLAYS];
	struct r535_mux_method_data_elem acpi_id_mux_part_table[R535_ACPI_ID_MAP_MAX_DISPLAYS];
};

struct r535_caps_method_data {
	u32 status;
	u32 optimus_caps;
};

struct r535_acpi_method_data {
	u8  valid;
	struct r535_dod_method_data dod_method_data;
	struct r535_jt_method_data jt_method_data;
	struct r535_mux_method_data mux_method_data;
	struct r535_caps_method_data caps_method_data;
};

struct r535_gsp_vf_info {
	u32 total_vfs;
	u32 first_vf_offset;
	u64 first_vf_bar0_address;
	u64 first_vf_bar1_address;
	u64 first_vf_bar2_address;
	u8  is_64bit_bar0;
	u8  is_64bit_bar1;
	u8  is_64bit_bar2;
};

struct r535_gsp_system_info {
	u64 gpu_phys_addr;
	u64 gpu_phys_fb_addr;
	u64 gpu_phys_inst_addr;
	u64 nv_domain_bus_device_func;
	u64 sim_access_buf_phys_addr;
	u64 pcie_atomics_op_mask;
	u64 console_mem_size;
	u64 max_user_va;
	u32 pci_config_mirror_base;
	u32 pci_config_mirror_size;
	u8  oor_arch;
	u64 cl_pdb_properties;
	u32 chipset;
	u8  gpu_behind_bridge;
	u8  mnoc_available;
	u8  upstream_l0s_unsupported;
	u8  upstream_l1_unsupported;
	u8  upstream_l1_por_supported;
	u8  upstream_l1_por_mobile_only;
	u8  upstream_address_valid;
	struct r535_businfo fhb_bus_info;
	struct r535_businfo chipset_id_info;
	struct r535_acpi_method_data acpi_method_data;
	u32 hypervisor_type;
	u8  is_passthru;
	u64 sys_timer_offset_ns;
	struct r535_gsp_vf_info gsp_vf_info;
};

/* PACKED_REGISTRY_TABLE / ENTRY */
#define R535_REGISTRY_TYPE_DWORD			1U
#define R535_REGISTRY_TYPE_BINARY			2U
#define R535_REGISTRY_TYPE_STRING			3U

struct r535_packed_registry_entry {
	u32 name_offset;
	u8  type;
	u32 data;
	u32 length;
};

struct r535_packed_registry_table {
	u32 size;
	u32 num_entries;
	struct r535_packed_registry_entry entries[];
};

/* RPC payloads */
struct r535_rpc_unloading_guest_driver {
	u8  in_pm_transition;
	u8  gc6_entering;
	u32 new_level;
};

struct r535_rpc_os_error_log {
	u32 except_type;
	u32 runlist_id;
	u32 chid;
	char err_string[0x100];
};

struct r535_rpc_run_cpu_sequencer {
	u32 buffer_size_dword;
	u32 cmd_index;
	u32 reg_save_area[8];
	u32 command_buffer[];
};

enum r535_gsp_seq_opcode {
	GSP_SEQ_BUF_OPCODE_REG_WRITE = 0,
	GSP_SEQ_BUF_OPCODE_REG_MODIFY,
	GSP_SEQ_BUF_OPCODE_REG_POLL,
	GSP_SEQ_BUF_OPCODE_DELAY_US,
	GSP_SEQ_BUF_OPCODE_REG_STORE,
	GSP_SEQ_BUF_OPCODE_CORE_RESET,
	GSP_SEQ_BUF_OPCODE_CORE_START,
	GSP_SEQ_BUF_OPCODE_CORE_WAIT_FOR_HALT,
	GSP_SEQ_BUF_OPCODE_CORE_RESUME,
};

struct r535_gsp_seq_cmd {
	u32 opcode;
	union {
		struct { u32 addr; u32 val; } reg_write;
		struct { u32 addr; u32 mask; u32 val; } reg_modify;
		struct { u32 addr; u32 mask; u32 val; u32 timeout; u32 error; } reg_poll;
		struct { u32 val; } delay_us;
		struct { u32 addr; u32 index; } reg_store;
	} payload;
};

static inline u32 r535_gsp_seq_payload_dwords(u32 op)
{
	switch (op) {
	case GSP_SEQ_BUF_OPCODE_REG_WRITE:	return 2;
	case GSP_SEQ_BUF_OPCODE_REG_MODIFY:	return 3;
	case GSP_SEQ_BUF_OPCODE_REG_POLL:	return 5;
	case GSP_SEQ_BUF_OPCODE_DELAY_US:	return 1;
	case GSP_SEQ_BUF_OPCODE_REG_STORE:	return 2;
	default:				return 0;
	}
}

/* Driver-side GSP state */
struct tu102_gsp_mem {
	void *data;
	dma_addr_t addr;
	size_t size;
};

struct tu102_gsp_radix3 {
	struct tu102_gsp_mem lvl0;
	struct tu102_gsp_mem lvl1;
	struct sg_table lvl2;
	bool lvl2_valid;
};

struct tu102_gsp_vbios {
	u8 *data;
	u32 size;
	u32 image0_size;
	u32 imaged_addr;
	u32 bit_offset;
};

struct tu102_gsp_state {
	bool initialized;
	bool running;
	struct mutex rpc_lock;

	/* VBIOS copy (kept for fwsec-sb during unload) */
	struct tu102_gsp_vbios vbios;

	/* Cached booter_unload & acr/bl blobs for clean teardown */
	u8 *booter_unload_buf;
	size_t booter_unload_size;
	u8 *acr_bl_buf;
	size_t acr_bl_size;

	/* Top-of-VRAM WPR2 layout */
	u64 fb_size;
	u64 vga_ws_addr;
	u64 vga_ws_size;
	u64 frts_addr;
	u64 frts_size;
	u64 boot_addr;
	u64 boot_size;
	u64 elf_addr;
	u64 elf_size;
	u64 heap_addr;
	u64 heap_size;
	u64 wpr2_addr;
	u64 wpr2_size;
	u64 non_wpr_heap_addr;
	u64 non_wpr_heap_size;

	/* Bootloader metadata */
	struct tu102_gsp_mem boot_fw;
	u32 boot_code_offset;
	u32 boot_data_offset;
	u32 boot_manifest_offset;
	u32 boot_app_version;

	/* ELF firmware + signature + Radix3 */
	struct sg_table elf_sgt;
	bool elf_sgt_valid;
	u64 elf_len;
	struct tu102_gsp_mem sig;
	struct tu102_gsp_radix3 radix3;

	/* LibOS, WPR meta, RM args, shared queues, logs */
	struct tu102_gsp_mem wpr_meta;
	struct tu102_gsp_mem libos;
	struct tu102_gsp_mem loginit;
	struct tu102_gsp_mem logintr;
	struct tu102_gsp_mem logrm;
	struct tu102_gsp_mem rmargs;
	struct tu102_gsp_mem shm;

	/* Queue pointers inside shm */
	u32 shm_ptes_nr;
	u32 shm_ptes_size;
	void *cmdq_ptr;
	void *msgq_ptr;
	u32 cmdq_cnt;
	u32 msgq_cnt;
	u32 *cmdq_wptr;
	u32 *cmdq_rptr;
	u32 *msgq_wptr;
	u32 *msgq_rptr;
	u32 cmdq_seq;

	/* Telemetry captured after GSP_INIT_DONE */
	u32 wpr2_lo_reg;
	u32 wpr2_hi_reg;
	u32 seq_runs;

	/* Phase G2: GSP-RM Client/Device/VMM/GR/Compute/CE state */
	u32 h_internal_client;
	u32 h_internal_device;
	u32 h_internal_subdevice;
	u64 bar1_pde_base;
	u64 bar2_pde_base;

	u32 h_client;
	u32 h_device;
	u32 h_subdevice;
	u32 h_vaspace;
	u32 h_chan;
	u32 h_compute;
	u32 h_ce;
	bool boost_active;

	u32 mthdbuf_size;
	struct tu102_gsp_mem mthdbuf;
	u32 work_submit_token;
	u32 gr_main_ctx_size;

	struct tu102_gsp_gr_ctxbuf {
		u16 buffer_id;
		u32 size;
		u8 page;
		u8 align;
		bool global;
		bool init;
		bool ro;
		u64 global_pa;
	} gr_ctxbuf[9];
	int gr_ctxbuf_nr;
	u64 gr_ctx_rw_cursor;
	u64 gr_ctx_ro_cursor;
};

/* ---- Phase G2 RM Class, Engine, Control & Struct ABI (535.113.01) ---- */

#define NV01_ROOT					0x00000000U
#define NV01_DEVICE_0					0x00000080U
#define NV20_SUBDEVICE_0				0x00002080U
#define FERMI_VASPACE_A					0x000090f1U
#define TURING_CHANNEL_GPFIFO_A				0x0000c46fU
#define TURING_A					0x0000c597U
#define TURING_DMA_COPY_A				0x0000c5b5U
#define TURING_COMPUTE_A				0x0000c5c0U

#define NV2080_ENGINE_TYPE_GR0				0x00000001U
#define NV2080_ENGINE_TYPE_COPY0			0x00000009U

#define NV_VASPACE_ALLOCATION_INDEX_GPU_NEW		0x00000000U
#define NV90F1_CTRL_CMD_VASPACE_COPY_SERVER_RESERVED_PDES 0x90f10106U

#define NV2080_CTRL_CMD_PERF_BOOST			0x2080200aU
#define NV2080_CTRL_PERF_BOOST_FLAGS_CMD_CLEAR		0x00000000U
#define NV2080_CTRL_PERF_BOOST_FLAGS_CMD_BOOST_TO_MAX	0x00000002U
#define NV2080_CTRL_PERF_BOOST_DURATION_MAX		3600U
#define NV2080_CTRL_PERF_BOOST_DURATION_INFINITE	0xffffffffU

#define NV2080_CTRL_CMD_INTERNAL_STATIC_KGR_GET_CONTEXT_BUFFERS_INFO 0x20800a32U
#define NV2080_CTRL_CMD_GPU_PROMOTE_CTX			0x2080012bU
#define NV2080_CTRL_CMD_CE_GET_FAULT_METHOD_BUFFER_SIZE	0x20802a08U
#define NVA06F_CTRL_CMD_GPFIFO_SCHEDULE			0xa06f0103U
#define NVA06F_CTRL_CMD_BIND				0xa06f0104U
#define NVC36F_CTRL_CMD_GPFIFO_GET_WORK_SUBMIT_TOKEN	0xc36f0108U

#define R535_GSP_STATIC_CONFIG_SIZE			2168U
#define R535_GSP_STATIC_OFF_BAR1_PDE			2088U
#define R535_GSP_STATIC_OFF_BAR2_PDE			2096U
#define R535_GSP_STATIC_OFF_HCLIENT			2152U
#define R535_GSP_STATIC_OFF_HDEV			2156U
#define R535_GSP_STATIC_OFF_HSUBDEV			2160U

#define R535_NVOS04_FLAGS_CHANNEL_TYPE_PHYSICAL		0U
#define R535_NVOS04_FLAGS_PRIVILEGED_CHANNEL_TRUE	BIT(5)
#define R535_NVOS04_FLAGS_CHANNEL_USERD_INDEX_PAGE_FIXED_TRUE BIT(21)

#define R535_KCHAN_INTERNALFLAGS_PRIVILEGE_ADMIN	0x00000001U
#define R535_KCHAN_INTERNALFLAGS_ERR_NOTIF_NONE		(1U << 2)
#define R535_KCHAN_INTERNALFLAGS_ECC_ERR_NOTIF_NONE	(1U << 4)

#define R535_GR_CTX_ENG_ID_GRAPHICS			0x00U
#define R535_GR_CTX_ENG_ID_PAGEPOOL			0x0dU
#define R535_GR_CTX_ENG_ID_PATCH			0x10U
#define R535_GR_CTX_ENG_ID_BUNDLE_CB			0x11U
#define R535_GR_CTX_ENG_ID_ATTRIBUTE_CB			0x13U
#define R535_GR_CTX_ENG_ID_RTV_CB_GLOBAL		0x14U
#define R535_GR_CTX_ENG_ID_FECS_EVENT			0x17U
#define R535_GR_CTX_ENG_ID_PRIV_ACCESS_MAP		0x18U
#define R535_GR_CTX_ENG_ID_COUNT			0x19U
#define R535_GR_MAX_ENGINES				8U

#define R535_PROMOTE_CTX_BUFFER_ID_MAIN			0U
#define R535_PROMOTE_CTX_BUFFER_ID_PATCH		2U
#define R535_PROMOTE_CTX_BUFFER_ID_BUFFER_BUNDLE_CB	3U
#define R535_PROMOTE_CTX_BUFFER_ID_PAGEPOOL		4U
#define R535_PROMOTE_CTX_BUFFER_ID_ATTRIBUTE_CB		5U
#define R535_PROMOTE_CTX_BUFFER_ID_RTV_CB_GLOBAL	6U
#define R535_PROMOTE_CTX_BUFFER_ID_FECS_EVENT		9U
#define R535_PROMOTE_CTX_BUFFER_ID_PRIV_ACCESS_MAP	10U
#define R535_PROMOTE_CTX_BUFFER_ID_UNRESTRICTED_PRIV_ACCESS_MAP 11U

struct r535_rpc_gsp_rm_alloc {
	u32 h_client;
	u32 h_parent;
	u32 h_object;
	u32 h_class;
	u32 status;
	u32 params_size;
	u32 flags;
	u8  reserved[4];
	u8  params[];
};

struct r535_rpc_gsp_rm_control {
	u32 h_client;
	u32 h_object;
	u32 cmd;
	u32 status;
	u32 params_size;
	u32 flags;
	u8  params[];
};

struct r535_rpc_free {
	u32 h_root;
	u32 h_object_parent;
	u32 h_object_old;
	u32 status;
};

struct r535_nv0000_alloc_params {
	u32  h_client;
	u32  process_id;
	char process_name[100];
};

struct r535_nv0080_alloc_params {
	u32 device_id;
	u32 h_client_share;
	u32 h_target_client;
	u32 h_target_device;
	u32 flags;
	u64 va_space_size;
	u64 va_start_internal;
	u64 va_limit_internal;
	u32 va_mode;
};

struct r535_nv2080_alloc_params {
	u32 sub_device_id;
};

struct r535_nv_vaspace_alloc_params {
	u32 index;
	u32 flags;
	u64 va_size;
	u64 va_start_internal;
	u64 va_limit_internal;
	u32 big_page_size;
	u64 va_base;
};

struct r535_nv90f1_copy_server_rsvd_pdes {
	u32 h_subdevice;
	u32 subdevice_id;
	u64 page_size;
	u64 virt_addr_lo;
	u64 virt_addr_hi;
	u32 num_levels_to_copy;
	struct {
		u64 phys_address;
		u64 size;
		u32 aperture;
		u8  page_shift;
	} levels[6];
};

struct r535_nv_mem_desc_params {
	u64 base;
	u64 size;
	u32 address_space;
	u32 cache_attrib;
};

struct r535_nv_channel_alloc_params {
	u32 h_object_error;
	u32 h_object_buffer;
	u64 gp_fifo_offset;
	u32 gp_fifo_entries;
	u32 flags;
	u32 h_context_share;
	u32 h_vaspace;
	u32 h_userd_memory[8];
	u64 userd_offset[8];
	u32 engine_type;
	u32 cid;
	u32 sub_device_id;
	u32 h_object_ecc_error;
	struct r535_nv_mem_desc_params instance_mem;
	struct r535_nv_mem_desc_params userd_mem;
	struct r535_nv_mem_desc_params ramfc_mem;
	struct r535_nv_mem_desc_params mthdbuf_mem;
	u32 h_phys_channel_group;
	u32 internal_flags;
	struct r535_nv_mem_desc_params error_notifier_mem;
	struct r535_nv_mem_desc_params ecc_error_notifier_mem;
	u32 process_id;
	u32 sub_process_id;
	u32 encrypt_iv[3];
	u32 decrypt_iv[3];
	u32 hmac_nonce[8];
};

struct r535_gr_ctx_buffer_info {
	u32 size;
	u32 alignment;
};

struct r535_gr_ctx_buffers_info_params {
	struct {
		struct r535_gr_ctx_buffer_info engine[R535_GR_CTX_ENG_ID_COUNT];
	} engines[R535_GR_MAX_ENGINES];
};

struct r535_nv2080_promote_ctx_entry {
	u64 gpu_phys_addr;
	u64 gpu_virt_addr;
	u64 size;
	u32 phys_attr;
	u16 buffer_id;
	u8  b_initialize;
	u8  b_nonmapped;
};

struct r535_nv2080_promote_ctx_params {
	u32 engine_type;
	u32 h_client;
	u32 chid;
	u32 h_chan_client;
	u32 h_object;
	u32 h_virt_memory;
	u64 virt_address;
	u64 size;
	u32 entry_count;
	struct r535_nv2080_promote_ctx_entry promote_entry[16];
};

struct r535_nv2080_ce_mthdbuf_size_params {
	u32 size;
};

struct r535_nva06f_bind_params {
	u32 engine_type;
};

struct r535_nva06f_schedule_params {
	u8 b_enable;
	u8 b_skip_submit;
};

struct r535_nvc36f_work_submit_token_params {
	u32 work_submit_token;
};

struct r535_nvc0b5_alloc_params {
	u32 version;
	u32 engine_type;
};

struct r535_nv2080_perf_boost_params {
	u32 flags;
	u32 duration;
};

struct tu102_dev;

static int tu102_gsp_init(struct tu102_dev *dev);
static int tu102_gsp_setup_compute(struct tu102_dev *dev);
static void tu102_gsp_fini(struct tu102_dev *dev);

#endif /* TU102_GSP_R535_H */
