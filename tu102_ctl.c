// SPDX-License-Identifier: GPL-2.0
/*
 * Userspace control/inspection CLI for /dev/tu102.
 */

#include <errno.h>
#include <fcntl.h>
#include <inttypes.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/ioctl.h>
#include <sys/mman.h>
#include <time.h>
#include <unistd.h>

#include "tu102_uapi.h"

#define DEV_PATH "/dev/tu102"

static void usage(const char *prog)
{
	fprintf(stderr,
		"Usage: %s <command> [args...]\n"
		"Commands:\n"
		"  info                        Show GPU chip, VRAM, temp, PTIMER, PCIe, IRQ, BAR1 info\n"
		"  rd <hex_offset>             Read 32-bit BAR0 register\n"
		"  wr <hex_offset> <hex_val>   Write 32-bit BAR0 register\n"
		"  pramin-test [hex_vram_addr] Run non-destructive PRAMIN VRAM read/write test\n"
		"  vram-rd <hex_vram_addr>     Read 32-bit word from VRAM via PRAMIN\n"
		"  vram-wr <hex_vram_addr> <hex_val> Write 32-bit word to VRAM via PRAMIN\n"
		"  irq-test [delay_ms]         Trigger one-shot NV_PTIMER hardware IRQ (1..1000 ms)\n"
		"  bar1-test                   Cross-verify BAR1 MMU mapping against PRAMIN\n"
		"  bar1-map <hex_vram_base>    Slide 256 MiB BAR1 window to 2 MiB-aligned VRAM addr\n"
		"  bar1-bench [size_mb]        mmap /dev/tu102 and benchmark BAR1 write/read + verify\n"
		"  dma-test [size_mb]          Run GPU Copy Engine (0xc5b5) PCIe DMA H2D+D2H bench\n"
		"  compute-info                Show TU102 SM/TPC/GPC topology, Falcon & arena info\n",
		prog);
}

static int parse_u64_hex(const char *s, __u64 *out)
{
	char *end = NULL;
	unsigned long long v;

	if (!s || !*s)
		return -1;
	errno = 0;
	v = strtoull(s, &end, 16);
	if (errno || !end || *end != '\0')
		return -1;
	*out = (__u64)v;
	return 0;
}

static int parse_u32_hex(const char *s, __u32 *out)
{
	__u64 v;

	if (parse_u64_hex(s, &v) < 0 || v > 0xffffffffULL)
		return -1;
	*out = (__u32)v;
	return 0;
}

static int parse_u32_dec(const char *s, __u32 *out)
{
	char *end = NULL;
	unsigned long v;

	if (!s || !*s)
		return -1;
	errno = 0;
	v = strtoul(s, &end, 10);
	if (errno || !end || *end != '\0' || v > 0xffffffffUL)
		return -1;
	*out = (__u32)v;
	return 0;
}

static int open_dev(void)
{
	int fd = open(DEV_PATH, O_RDWR);

	if (fd < 0) {
		fprintf(stderr, "Failed to open %s: %s\n", DEV_PATH, strerror(errno));
		fprintf(stderr, "Hint: ensure tu102_drv is loaded and run with sudo.\n");
	}
	return fd;
}

static int cmd_info(int fd)
{
	struct tu102_info info;
	uint32_t arch, impl, major, minor;

	memset(&info, 0, sizeof(info));
	if (ioctl(fd, TU102_IOC_GET_INFO, &info) < 0) {
		perror("TU102_IOC_GET_INFO");
		return 1;
	}

	arch = (info.boot0 >> 24) & 0x1f;
	impl = (info.boot0 >> 20) & 0x0f;
	major = (info.boot0 >> 4) & 0x0f;
	minor = info.boot0 & 0x0f;

	printf("Chip ID    : NV_PMC_BOOT_0=0x%08x (arch=0x%02x impl=0x%x rev=%x.%x)\n",
	       info.boot0, arch, impl, major, minor);
	printf("BOOT_42    : 0x%08x\n", info.boot42);
	printf("PCI_NV_0   : 0x%08x (vendor=0x%04x device=0x%04x)\n",
	       info.pci_nv0, info.pci_nv0 & 0xffff, (info.pci_nv0 >> 16) & 0xffff);
	printf("PMC_ENABLE : 0x%08x\n", info.pmc_enable);
	printf("BAR0       : phys=0x%016" PRIx64 " size=%" PRIu64 " MiB\n",
	       (uint64_t)info.bar0_phys, (uint64_t)(info.bar0_size >> 20));
	printf("VRAM       : %" PRIu64 " MiB (%" PRIu64 " bytes)\n",
	       (uint64_t)(info.vram_size >> 20), (uint64_t)info.vram_size);
	if (info.temp_valid) {
		printf("Temp       : %.3f C (raw=0x%08x)\n",
		       info.temp_mc / 1000.0, info.temp_raw);
	} else {
		printf("Temp       : invalid (raw=0x%08x)\n", info.temp_raw);
	}
	printf("PTIMER     : %" PRIu64 " ns (%.6f s)\n",
	       (uint64_t)info.ptimer_ns, info.ptimer_ns / 1e9);
	printf("PCIe Link  : Gen%u x%u\n", info.pcie_gen, info.pcie_width);
	printf("IRQ        : irq=%u mode=%s count=%u\n",
	       info.irq_num, info.msi_enabled ? "MSI" : "INTx", info.irq_count);
	printf("BAR1       : phys=0x%016" PRIx64 " size=%" PRIu64 " MiB bound=%s vram_base=0x%010" PRIx64 "\n",
	       (uint64_t)info.bar1_phys, (uint64_t)(info.bar1_size >> 20),
	       info.bar1_bound ? "yes" : "no", (uint64_t)info.bar1_vram_base);
	printf("CE Channel : ready=%s runlist=%u reset_id=%u pri=0x%06x fence=%u\n",
	       info.ce_ready ? "yes" : "no", info.ce_runlist,
	       info.ce_reset_id, info.ce_pri_base, info.ce_fence);

	return 0;
}

static int cmd_rd(int fd, const char *off_s)
{
	struct tu102_reg_rw rw;

	memset(&rw, 0, sizeof(rw));
	if (parse_u32_hex(off_s, &rw.offset) < 0) {
		fprintf(stderr, "Invalid hex offset: %s\n", off_s);
		return 1;
	}
	if (ioctl(fd, TU102_IOC_REG_READ, &rw) < 0) {
		perror("TU102_IOC_REG_READ");
		return 1;
	}
	printf("BAR0[0x%06x] = 0x%08x\n", rw.offset, rw.value);
	return 0;
}

static int cmd_wr(int fd, const char *off_s, const char *val_s)
{
	struct tu102_reg_rw rw;

	memset(&rw, 0, sizeof(rw));
	if (parse_u32_hex(off_s, &rw.offset) < 0 || parse_u32_hex(val_s, &rw.value) < 0) {
		fprintf(stderr, "Invalid hex offset/value\n");
		return 1;
	}
	if (ioctl(fd, TU102_IOC_REG_WRITE, &rw) < 0) {
		perror("TU102_IOC_REG_WRITE");
		return 1;
	}
	printf("BAR0[0x%06x] <- 0x%08x\n", rw.offset, rw.value);
	return 0;
}

static int cmd_pramin_test(int fd, const char *addr_s)
{
	struct tu102_pramin_test t;
	int i;

	memset(&t, 0, sizeof(t));
	if (addr_s && parse_u64_hex(addr_s, &t.vram_addr) < 0) {
		fprintf(stderr, "Invalid hex VRAM address: %s\n", addr_s);
		return 1;
	}
	if (ioctl(fd, TU102_IOC_PRAMIN_TEST, &t) < 0) {
		perror("TU102_IOC_PRAMIN_TEST");
		return 1;
	}

	printf("PRAMIN test at VRAM 0x%010" PRIx64 ": %s\n",
	       (uint64_t)t.vram_addr, t.passed ? "PASSED" : "FAILED");
	for (i = 0; i < 4; i++) {
		printf("  [%d] orig=0x%08x written=0x%08x readback=0x%08x\n",
		       i, t.orig[i], t.written[i], t.readback[i]);
	}
	return t.passed ? 0 : 1;
}

static int cmd_vram_rd(int fd, const char *addr_s)
{
	struct tu102_pramin_rw rw;

	memset(&rw, 0, sizeof(rw));
	if (parse_u64_hex(addr_s, &rw.vram_addr) < 0) {
		fprintf(stderr, "Invalid hex VRAM address: %s\n", addr_s);
		return 1;
	}
	rw.is_write = 0;
	if (ioctl(fd, TU102_IOC_PRAMIN_RW, &rw) < 0) {
		perror("TU102_IOC_PRAMIN_RW");
		return 1;
	}
	printf("VRAM[0x%010" PRIx64 "] = 0x%08x\n", (uint64_t)rw.vram_addr, rw.value);
	return 0;
}

static int cmd_vram_wr(int fd, const char *addr_s, const char *val_s)
{
	struct tu102_pramin_rw rw;

	memset(&rw, 0, sizeof(rw));
	if (parse_u64_hex(addr_s, &rw.vram_addr) < 0 || parse_u32_hex(val_s, &rw.value) < 0) {
		fprintf(stderr, "Invalid hex VRAM address/value\n");
		return 1;
	}
	rw.is_write = 1;
	if (ioctl(fd, TU102_IOC_PRAMIN_RW, &rw) < 0) {
		perror("TU102_IOC_PRAMIN_RW");
		return 1;
	}
	printf("VRAM[0x%010" PRIx64 "] <- 0x%08x\n", (uint64_t)rw.vram_addr, rw.value);
	return 0;
}

static int cmd_irq_test(int fd, const char *delay_s)
{
	struct tu102_irq_test t;

	memset(&t, 0, sizeof(t));
	if (delay_s && parse_u32_dec(delay_s, &t.delay_ms) < 0) {
		fprintf(stderr, "Invalid delay_ms: %s\n", delay_s);
		return 1;
	}
	if (ioctl(fd, TU102_IOC_IRQ_TEST, &t) < 0) {
		perror("TU102_IOC_IRQ_TEST");
		return 1;
	}

	printf("IRQ test (requested %u ms): %s\n",
	       t.delay_ms, t.fired ? "FIRED" : "TIMEOUT");
	printf("  t_start    : %" PRIu64 " ns\n", (uint64_t)t.t_start_ns);
	printf("  t_irq      : %" PRIu64 " ns\n", (uint64_t)t.t_irq_ns);
	printf("  delta      : %" PRIu64 " ns (%.3f ms)\n",
	       (uint64_t)t.delta_ns, t.delta_ns / 1e6);
	printf("  irq_count  : %u\n", t.irq_count);
	printf("  PMC_INTR_0 : 0x%08x (PMC_INTR_EN_0=0x%08x)\n",
	       t.pmc_status, t.pmc_en);
	printf("  PTIMER_INTR: 0x%08x\n", t.ptimer_status);

	return t.fired ? 0 : 1;
}

static int cmd_bar1_test(int fd)
{
	struct tu102_bar1_test t;

	memset(&t, 0, sizeof(t));
	if (ioctl(fd, TU102_IOC_BAR1_TEST, &t) < 0) {
		perror("TU102_IOC_BAR1_TEST");
		return 1;
	}

	printf("BAR1 <-> PRAMIN cross-test @VRAM 0x%010" PRIx64 ": %s\n",
	       (uint64_t)t.vram_base, t.passed ? "PASSED" : "FAILED");
	printf("  BAR1->PRAMIN : wrote=0x%08x read=0x%08x\n",
	       t.bar1_wrote, t.pramin_read);
	printf("  PRAMIN->BAR1 : wrote=0x%08x read=0x%08x\n",
	       t.pramin_wrote, t.bar1_read);

	return t.passed ? 0 : 1;
}

static int cmd_bar1_map(int fd, const char *addr_s)
{
	struct tu102_bar1_map m;

	memset(&m, 0, sizeof(m));
	if (parse_u64_hex(addr_s, &m.vram_base) < 0) {
		fprintf(stderr, "Invalid hex VRAM base: %s\n", addr_s);
		return 1;
	}
	if (ioctl(fd, TU102_IOC_BAR1_MAP, &m) < 0) {
		perror("TU102_IOC_BAR1_MAP");
		return 1;
	}
	printf("BAR1 (%" PRIu64 " MiB) remapped to VRAM base 0x%010" PRIx64 "\n",
	       (uint64_t)(m.bar1_size >> 20), (uint64_t)m.vram_base);
	return 0;
}

static double elapsed_sec(const struct timespec *a, const struct timespec *b)
{
	return (double)(b->tv_sec - a->tv_sec) +
	       (double)(b->tv_nsec - a->tv_nsec) / 1e9;
}

static int cmd_bar1_bench(int fd, const char *size_s)
{
	struct tu102_info info;
	__u32 size_mb = 16;
	__u32 max_mb;
	size_t bytes, i, nwords;
	uint64_t *host_buf = NULL, *verify_buf = NULL;
	void *bar1_ptr = MAP_FAILED;
	struct timespec t0, t1, t2;
	double wr_sec, rd_sec;
	int ret = 1;

	memset(&info, 0, sizeof(info));
	if (ioctl(fd, TU102_IOC_GET_INFO, &info) < 0) {
		perror("TU102_IOC_GET_INFO");
		return 1;
	}
	if (!info.bar1_bound || info.bar1_size < (1ULL << 20)) {
		fprintf(stderr, "BAR1 is not bound\n");
		return 1;
	}

	max_mb = (__u32)(info.bar1_size >> 20);
	if (size_s && parse_u32_dec(size_s, &size_mb) < 0) {
		fprintf(stderr, "Invalid size_mb: %s\n", size_s);
		return 1;
	}
	if (size_mb < 1)
		size_mb = 1;
	if (size_mb > max_mb)
		size_mb = max_mb;

	bytes = (size_t)size_mb * (1024ULL * 1024ULL);
	nwords = bytes / sizeof(uint64_t);

	host_buf = malloc(bytes);
	verify_buf = malloc(bytes);
	if (!host_buf || !verify_buf) {
		fprintf(stderr, "Out of host memory\n");
		goto out;
	}

	for (i = 0; i < nwords; i++)
		host_buf[i] = 0x2080710200000000ULL ^ (uint64_t)i ^ ((uint64_t)i << 32);

	bar1_ptr = mmap(NULL, bytes, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
	if (bar1_ptr == MAP_FAILED) {
		perror("mmap(/dev/tu102)");
		goto out;
	}

	clock_gettime(CLOCK_MONOTONIC, &t0);
	memcpy(bar1_ptr, host_buf, bytes);
	__sync_synchronize();
	clock_gettime(CLOCK_MONOTONIC, &t1);

	memcpy(verify_buf, bar1_ptr, bytes);
	clock_gettime(CLOCK_MONOTONIC, &t2);

	wr_sec = elapsed_sec(&t0, &t1);
	rd_sec = elapsed_sec(&t1, &t2);

	if (memcmp(host_buf, verify_buf, bytes) != 0) {
		fprintf(stderr, "BAR1 data verification FAILED!\n");
		goto out;
	}

	printf("BAR1 mmap benchmark (%u MiB @ VRAM 0x%010" PRIx64 "): VERIFIED OK\n",
	       size_mb, (uint64_t)info.bar1_vram_base);
	printf("  Write : %.2f MB/s (%.3f ms)\n",
	       (double)size_mb / wr_sec, wr_sec * 1000.0);
	printf("  Read  : %.2f MB/s (%.3f ms)\n",
	       (double)size_mb / rd_sec, rd_sec * 1000.0);
	ret = 0;

out:
	if (bar1_ptr != MAP_FAILED)
		munmap(bar1_ptr, bytes);
	free(verify_buf);
	free(host_buf);
	return ret;
}

static int cmd_dma_test(int fd, const char *size_s)
{
	struct tu102_dma_bench b;
	double mb, h2d_ms, d2h_ms;

	memset(&b, 0, sizeof(b));
	if (size_s && parse_u32_dec(size_s, &b.size_mb) < 0) {
		fprintf(stderr, "Invalid size_mb: %s\n", size_s);
		return 1;
	}

	if (ioctl(fd, TU102_IOC_DMA_BENCH, &b) < 0) {
		perror("TU102_IOC_DMA_BENCH");
		return 1;
	}

	mb = (double)b.bytes / (1024.0 * 1024.0);
	h2d_ms = (double)b.h2d_ns / 1e6;
	d2h_ms = (double)b.d2h_ns / 1e6;

	printf("CE PCIe DMA (%u MiB, runlist=%u, fence=%u, GP_GET=%u GP_PUT=%u): %s\n",
	       b.size_mb, b.ce_runlist, b.ce_fence, b.gp_get, b.gp_put,
	       b.passed ? "VERIFIED OK" : "FAILED");
	printf("  H2D (Host -> VRAM) : %.2f MB/s (%.3f ms)\n",
	       b.h2d_ns ? (mb / ((double)b.h2d_ns / 1e9)) : 0.0, h2d_ms);
	printf("  D2H (VRAM -> Host) : %.2f MB/s (%.3f ms)\n",
	       b.d2h_ns ? (mb / ((double)b.d2h_ns / 1e9)) : 0.0, d2h_ms);

	return b.passed ? 0 : 1;
}

static int cmd_compute_info(int fd)
{
	struct tu102_compute_info ci;
	__u32 g;

	if (ioctl(fd, TU102_IOC_COMPUTE_INFO, &ci) < 0) {
		perror("TU102_IOC_COMPUTE_INFO");
		return 1;
	}

	printf("Topology     : %u GPCs, %u TPCs, %u SMs, %u CUDA Cores\n",
	       ci.gpc_count, ci.tpc_count, ci.sm_count, ci.cuda_cores);
	printf("TPC / GPC    :");
	for (g = 0; g < ci.gpc_count; g++)
		printf(" GPC%u=%u", g, ci.tpc_per_gpc[g]);
	printf("\n");
	printf("GR Engine    : runlist=%u reset_id=%u PGRAPH_STATUS=0x%08x compute_ready=%s\n",
	       ci.gr_runlist, ci.gr_reset_id, ci.pgraph_status,
	       ci.compute_ready ? "yes" : "no");
	printf("Falcons      : FECS(CPUCTL=0x%08x SCTL=0x%08x) GPCCS(CPUCTL=0x%08x SCTL=0x%08x)\n",
	       ci.fecs_cpuctl, ci.fecs_sctl, ci.gpccs_cpuctl, ci.gpccs_sctl);
	printf("Sec Falcons  : SEC2(CPUCTL=0x%08x SCTL=0x%08x) GSP_CPUCTL=0x%08x\n",
	       ci.sec2_cpuctl, ci.sec2_sctl, ci.gsp_cpuctl);
	printf("ACR / WPR2   : acr_ready=%s fecs_ready=%s wpr=[0x%010" PRIx64 ", 0x%010" PRIx64 ") fecs_ctx_size=0x%x\n",
	       ci.acr_ready ? "yes" : "no", ci.fecs_ready ? "yes" : "no",
	       (uint64_t)ci.wpr_start, (uint64_t)ci.wpr_end, ci.fecs_ctx_size);
	printf("VRAM Arena   : base=0x%010" PRIx64 " size=%" PRIu64 " MiB free=%" PRIu64 " MiB\n",
	       (uint64_t)ci.vram_arena_base,
	       (uint64_t)(ci.vram_arena_size >> 20),
	       (uint64_t)(ci.vram_free_bytes >> 20));
	return 0;
}

int main(int argc, char **argv)
{
	int fd, ret;

	if (argc < 2 || strcmp(argv[1], "-h") == 0 || strcmp(argv[1], "--help") == 0) {
		usage(argv[0]);
		return argc < 2 ? 1 : 0;
	}

	fd = open_dev();
	if (fd < 0)
		return 1;

	if (strcmp(argv[1], "info") == 0 && argc == 2) {
		ret = cmd_info(fd);
	} else if (strcmp(argv[1], "rd") == 0 && argc == 3) {
		ret = cmd_rd(fd, argv[2]);
	} else if (strcmp(argv[1], "wr") == 0 && argc == 4) {
		ret = cmd_wr(fd, argv[2], argv[3]);
	} else if (strcmp(argv[1], "pramin-test") == 0 && (argc == 2 || argc == 3)) {
		ret = cmd_pramin_test(fd, argc == 3 ? argv[2] : NULL);
	} else if (strcmp(argv[1], "vram-rd") == 0 && argc == 3) {
		ret = cmd_vram_rd(fd, argv[2]);
	} else if (strcmp(argv[1], "vram-wr") == 0 && argc == 4) {
		ret = cmd_vram_wr(fd, argv[2], argv[3]);
	} else if (strcmp(argv[1], "irq-test") == 0 && (argc == 2 || argc == 3)) {
		ret = cmd_irq_test(fd, argc == 3 ? argv[2] : NULL);
	} else if (strcmp(argv[1], "bar1-test") == 0 && argc == 2) {
		ret = cmd_bar1_test(fd);
	} else if (strcmp(argv[1], "bar1-map") == 0 && argc == 3) {
		ret = cmd_bar1_map(fd, argv[2]);
	} else if (strcmp(argv[1], "bar1-bench") == 0 && (argc == 2 || argc == 3)) {
		ret = cmd_bar1_bench(fd, argc == 3 ? argv[2] : NULL);
	} else if (strcmp(argv[1], "dma-test") == 0 && (argc == 2 || argc == 3)) {
		ret = cmd_dma_test(fd, argc == 3 ? argv[2] : NULL);
	} else if (strcmp(argv[1], "compute-info") == 0 && argc == 2) {
		ret = cmd_compute_info(fd);
	} else {
		usage(argv[0]);
		ret = 1;
	}

	close(fd);
	return ret;
}
