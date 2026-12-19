#define _GNU_SOURCE
/*
 * nvcc host stubs pass dim3 as packed registers (xy in uint64, z in uint32),
 * not as 12-byte SysV MEMORY structs. Hide those prototypes from the toolkit
 * header so our implementations match the generated call convention.
 */
#define cudaLaunchKernel cudaLaunchKernel_hdr
#define cudaLaunchCooperativeKernel cudaLaunchCooperativeKernel_hdr
#define __cudaLaunchKernel __cudaLaunchKernel_hdr
#define __cudaLaunchKernel_ptsz __cudaLaunchKernel_ptsz_hdr
#define __cudaPushCallConfiguration __cudaPushCallConfiguration_hdr
#include <cuda_runtime_api.h>
#undef cudaLaunchKernel
#undef cudaLaunchCooperativeKernel
#undef __cudaLaunchKernel
#undef __cudaLaunchKernel_ptsz
#undef __cudaPushCallConfiguration
#include <fatbinary_section.h>
#include <dlfcn.h>
#include <elf.h>
#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#include "../mycuda.h"

extern cudaError_t shim_launch_memset_async(void *dst, int value,
                                            size_t count, cudaStream_t stream);
extern cudaError_t shim_launch_memcpy_d2d_async(void *dst, const void *src,
                                                size_t count, cudaStream_t stream);
extern cudaError_t shim_launch_memcpy_d2d_2d_async(void *dst, size_t dpitch,
                                                   const void *src, size_t spitch,
                                                   size_t width, size_t height,
                                                   cudaStream_t stream);

/* =========================================================================
 * Helpers & Error State
 * ========================================================================= */

static inline uint64_t align_up_u64(uint64_t v, uint64_t a)
{
    return (v + a - 1ULL) & ~(a - 1ULL);
}

static cudaError_t map_mycuda_err(myCudaError_t e)
{
    switch (e) {
    case myCudaSuccess:               return cudaSuccess;
    case myCudaErrorInvalidValue:     return cudaErrorInvalidValue;
    case myCudaErrorMemoryAllocation: return cudaErrorMemoryAllocation;
    case myCudaErrorNotReady:         return cudaErrorInitializationError;
    case myCudaErrorFileNotFound:     return cudaErrorNoDevice;
    case myCudaErrorInvalidImage:     return cudaErrorInvalidKernelImage;
    case myCudaErrorSystem:           return cudaErrorUnknown;
    default:                          return cudaErrorUnknown;
    }
}

static _Thread_local cudaError_t tls_last_err = cudaSuccess;

static inline cudaError_t set_err(cudaError_t e)
{
    if (e != cudaSuccess)
        tls_last_err = e;
    return e;
}

static uint64_t monotonic_ns(void)
{
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (uint64_t)ts.tv_sec * 1000000000ULL + (uint64_t)ts.tv_nsec;
}

/* =========================================================================
 * Dynamic ZSTD Decompressor Loader
 * ========================================================================= */

typedef size_t (*zstd_decompress_fn_t)(void *dst, size_t dstCap,
                                       const void *src, size_t compressedSize);
typedef unsigned (*zstd_is_error_fn_t)(size_t code);

static struct {
    int probed;
    void *handle;
    zstd_decompress_fn_t decompress;
    zstd_is_error_fn_t is_error;
} g_zstd;

static int load_zstd(void)
{
    if (g_zstd.probed)
        return g_zstd.decompress != NULL ? 0 : -1;
    g_zstd.probed = 1;
    g_zstd.handle = dlopen("libzstd.so.1", RTLD_LAZY | RTLD_LOCAL);
    if (!g_zstd.handle)
        g_zstd.handle = dlopen("/usr/lib/x86_64-linux-gnu/libzstd.so.1", RTLD_LAZY | RTLD_LOCAL);
    if (!g_zstd.handle)
        return -1;
    g_zstd.decompress = (zstd_decompress_fn_t)dlsym(g_zstd.handle, "ZSTD_decompress");
    g_zstd.is_error = (zstd_is_error_fn_t)dlsym(g_zstd.handle, "ZSTD_isError");
    return (g_zstd.decompress && g_zstd.is_error) ? 0 : -1;
}

/* =========================================================================
 * GPU Initialization & Allocation Tracking
 * ========================================================================= */

typedef struct {
    myCudaPtr_t va;
    size_t size;
} dev_alloc_t;

typedef struct {
    void *ptr;
    size_t size;
    unsigned int flags;
    int malloc_owned;
} host_alloc_t;

static pthread_mutex_t g_lock;
static pthread_once_t g_lock_once = PTHREAD_ONCE_INIT;

static void init_lock_once(void)
{
    pthread_mutexattr_t attr;
    pthread_mutexattr_init(&attr);
    pthread_mutexattr_settype(&attr, PTHREAD_MUTEX_RECURSIVE);
    pthread_mutex_init(&g_lock, &attr);
    pthread_mutexattr_destroy(&attr);
}

static inline void lock_shim(void)
{
    pthread_once(&g_lock_once, init_lock_once);
    pthread_mutex_lock(&g_lock);
}

static inline void unlock_shim(void)
{
    pthread_mutex_unlock(&g_lock);
}

static int g_gpu_inited = 0;
static struct myCudaDeviceProp g_dev_prop;
static int g_cur_device = 0;
static unsigned int g_dev_flags = 0;

static dev_alloc_t *g_dev_allocs = NULL;
static size_t g_n_dev_allocs = 0;
static size_t g_cap_dev_allocs = 0;
static size_t g_dev_used_bytes = 0;

static host_alloc_t *g_host_allocs = NULL;
static size_t g_n_host_allocs = 0;
static size_t g_cap_host_allocs = 0;

static struct {
    int enabled;
    int registered;
    uint64_t launch_calls;
    uint64_t launch_ns;
    uint64_t memcpy_calls[4];
    uint64_t memcpy_bytes[4];
    uint64_t memcpy_ns[4];
    uint64_t memcpy_sync_calls;
    uint64_t memcpy_sync_ns;
    uint64_t memcpy2d_d2d_calls;
    uint64_t memcpy2d_sync_calls;
    uint64_t memcpy2d_rows;
    uint64_t memcpy2d_bytes;
    uint64_t memcpy2d_ns;
    uint64_t memcpy2d_sync_ns;
    uint64_t memset_calls;
    uint64_t memset_bytes;
    uint64_t memset_ns;
    uint64_t memset_sync_ns;
    uint64_t sync_calls;
    uint64_t sync_ns;
    uint64_t ev_timed_calls;
    uint64_t ev_timed_ns;
    uint64_t ev_untimed_calls;
    uint64_t graph_instantiates;
    uint64_t graph_updates;
    uint64_t graph_launches;
    uint64_t graph_nodes;
    uint64_t graph_launch_ns;
} g_prof;

/* Forward declarations for lightweight CUDA Graph capture & replay */
struct shim_func;

enum shim_gnode_type {
    SHIM_GNODE_KERNEL = 0,
    SHIM_GNODE_MEMCPY = 1,
    SHIM_GNODE_MEMCPY2D = 2,
};

struct CUgraphNode_st {
    uint32_t magic;
    enum shim_gnode_type type;
    /* Kernel node */
    struct shim_func *fn;
    uint32_t grid[3];
    uint32_t block[3];
    uint32_t shared_mem;
    uint32_t cbuf0_size;
    uint8_t cbuf0_inline[768];
    uint8_t *cbuf0_heap;
    /* Memcpy / Memcpy2D node */
    void *dst;
    const void *src;
    size_t count;
    size_t dpitch;
    size_t spitch;
    size_t width;
    size_t height;
    myCudaMemcpyKind_t mk;
    int h2h;
};

struct CUgraph_st {
    uint32_t magic;
    struct CUgraphNode_st *nodes;
    size_t count;
    size_t cap;
};

struct shim_exec_node {
    enum shim_gnode_type type;
    struct shim_func *fn;
    uint32_t qmd[64];
    void *dst;
    const void *src;
    size_t count;
    size_t dpitch;
    size_t spitch;
    size_t width;
    size_t height;
    myCudaMemcpyKind_t mk;
    int h2h;
};

struct CUgraphExec_st {
    uint32_t magic;
    struct shim_exec_node *nodes;
    size_t count;
    myCudaPtr_t cbuf_vram;
    size_t cbuf_vram_size;
};

#define SHIM_GRAPH_MAGIC     0x47525048U
#define SHIM_GNODE_MAGIC     0x474E4F44U
#define SHIM_GRAPHEXEC_MAGIC 0x47455845U

static int g_capturing = 0;
static struct CUgraph_st *g_capture_graph = NULL;

static struct CUgraphNode_st *graph_append_node(struct CUgraph_st *g)
{
    if (!g)
        return NULL;
    if (g->count == g->cap) {
        size_t ncap = g->cap ? g->cap * 2U : 128U;
        struct CUgraphNode_st *p = realloc(g->nodes, ncap * sizeof(*p));
        if (!p)
            return NULL;
        g->nodes = p;
        g->cap = ncap;
    }
    struct CUgraphNode_st *n = &g->nodes[g->count++];
    memset(n, 0, sizeof(*n));
    n->magic = SHIM_GNODE_MAGIC;
    return n;
}

static void dump_cudart_profile(void);

static cudaError_t ensure_gpu_init(void)
{
    myCudaError_t err;
    if (g_gpu_inited)
        return cudaSuccess;
    if (!g_prof.registered) {
        const char *env = getenv("TU102_PROFILE");
        if (env && atoi(env) > 0) {
            g_prof.enabled = atoi(env);
            atexit(dump_cudart_profile);
        }
        g_prof.registered = 1;
    }
    err = myCudaInit();
    if (err != myCudaSuccess)
        return map_mycuda_err(err);
    err = myCudaGetDeviceProperties(&g_dev_prop);
    if (err != myCudaSuccess) {
        myCudaShutdown();
        return map_mycuda_err(err);
    }
    g_gpu_inited = 1;
    return cudaSuccess;
}

static void record_dev_alloc(myCudaPtr_t va, size_t size)
{
    if (g_n_dev_allocs == g_cap_dev_allocs) {
        size_t ncap = g_cap_dev_allocs ? g_cap_dev_allocs * 2 : 128;
        dev_alloc_t *p = realloc(g_dev_allocs, ncap * sizeof(*p));
        if (!p)
            return;
        g_dev_allocs = p;
        g_cap_dev_allocs = ncap;
    }
    g_dev_allocs[g_n_dev_allocs].va = va;
    g_dev_allocs[g_n_dev_allocs].size = size;
    g_n_dev_allocs++;
    g_dev_used_bytes += size;
}

static int remove_dev_alloc(myCudaPtr_t va, size_t *out_size)
{
    for (size_t i = 0; i < g_n_dev_allocs; i++) {
        if (g_dev_allocs[i].va == va) {
            if (out_size)
                *out_size = g_dev_allocs[i].size;
            if (g_dev_used_bytes >= g_dev_allocs[i].size)
                g_dev_used_bytes -= g_dev_allocs[i].size;
            g_dev_allocs[i] = g_dev_allocs[g_n_dev_allocs - 1];
            g_n_dev_allocs--;
            return 1;
        }
    }
    return 0;
}

static int is_device_ptr(const void *ptr)
{
    uint64_t addr = (uint64_t)(uintptr_t)ptr;
    for (size_t i = 0; i < g_n_dev_allocs; i++) {
        uint64_t base = g_dev_allocs[i].va;
        uint64_t end = base + (uint64_t)g_dev_allocs[i].size;
        if (addr >= base && addr < end)
            return 1;
    }
    /* Also allow module global / constant VAs within the GPU arena */
    if (g_gpu_inited && addr >= g_dev_prop.arena_base &&
        addr < g_dev_prop.arena_base + g_dev_prop.arena_size)
        return 1;
    return 0;
}

static void record_host_alloc(void *ptr, size_t size, unsigned int flags, int malloc_owned)
{
    if (g_n_host_allocs == g_cap_host_allocs) {
        size_t ncap = g_cap_host_allocs ? g_cap_host_allocs * 2 : 64;
        host_alloc_t *p = realloc(g_host_allocs, ncap * sizeof(*p));
        if (!p)
            return;
        g_host_allocs = p;
        g_cap_host_allocs = ncap;
    }
    g_host_allocs[g_n_host_allocs++] = (host_alloc_t){
        .ptr = ptr, .size = size, .flags = flags, .malloc_owned = malloc_owned
    };
}

static int pop_host_alloc(void *ptr, int require_owned, int *out_owned)
{
    for (size_t i = 0; i < g_n_host_allocs; i++) {
        if (g_host_allocs[i].ptr == ptr) {
            if (require_owned && !g_host_allocs[i].malloc_owned)
                return 0;
            if (out_owned)
                *out_owned = g_host_allocs[i].malloc_owned;
            g_host_allocs[i] = g_host_allocs[g_n_host_allocs - 1];
            g_n_host_allocs--;
            return 1;
        }
    }
    return 0;
}

/* =========================================================================
 * Fatbin & Lazy ELF64 Cubin Loader
 * ========================================================================= */

#define FATBIN_MAGIC_WRAPPER  0x466243B1U
#define FATBIN_MAGIC_DATA     0xBA55ED50U
#define FATBIN_KIND_ELF       2U
#define FATBIN_FLAG_ZSTD      0x8000U
#define FATBIN_TARGET_SM75    75U
#define R_CUDA_64             2U

#define EIATTR_MAX_THREADS    0x05U
#define EIATTR_PARAM_CBANK    0x0aU
#define EIATTR_MIN_STACK_SIZE 0x11U
#define EIATTR_FRAME_SIZE     0x12U
#define EIATTR_KPARAM_INFO    0x17U
#define EIATTR_CBANK_PARAM_SZ 0x19U
#define EIATTR_REGCOUNT       0x2fU

typedef struct shim_module {
    struct shim_module *self;
    const void *raw_fatbin;
    int registered_done;

    /* Lazily extracted sm_75 ELF64 cubin */
    int elf_parsed;
    uint8_t *elf_buf;
    size_t elf_size;
    const Elf64_Ehdr *ehdr;
    const Elf64_Shdr *shdrs;
    const char *shstrtab;
    size_t shstr_size;
    const Elf64_Sym *symtab;
    size_t n_syms;
    const char *strtab;
    size_t strtab_size;

    /* Lazily uploaded module-level VRAM sections & constant banks */
    int globals_loaded;
    myCudaPtr_t *sec_va;
    myCudaPtr_t cbuf_va[MYCUDA_MAX_CBUFS];
    uint32_t cbuf_size[MYCUDA_MAX_CBUFS];
} shim_module_t;

typedef struct shim_func {
    shim_module_t *mod;
    const void *host_fun;
    char *dev_name;
    int loaded;
    int max_dyn_smem;
    uint64_t profile_calls;
    struct myCudaFunction myfn;
} shim_func_t;

typedef struct shim_var {
    shim_module_t *mod;
    const void *host_var;
    char *dev_name;
    size_t size;
    int is_constant;
    int is_global;
} shim_var_t;

static shim_module_t **g_mods = NULL;
static size_t g_n_mods = 0;
static size_t g_cap_mods = 0;

static shim_func_t **g_funcs = NULL;
static size_t g_n_funcs = 0;
static size_t g_cap_funcs = 0;
static shim_func_t **g_func_ht = NULL;
static size_t g_func_ht_cap = 0;

static shim_var_t *g_vars = NULL;
static size_t g_n_vars = 0;
static size_t g_cap_vars = 0;

static void dump_cudart_profile(void)
{
    if (!g_prof.enabled)
        return;
    fprintf(stderr,
            "\n[tu102_profile:cudart] launch=%llu (%.2f ms) sync=%llu (%.2f ms)\n",
            (unsigned long long)g_prof.launch_calls,
            (double)g_prof.launch_ns / 1e6,
            (unsigned long long)g_prof.sync_calls,
            (double)g_prof.sync_ns / 1e6);
    static const char *const kind_names[4] = { "H2H", "H2D", "D2H", "D2D" };
    for (int k = 0; k < 4; k++) {
        if (g_prof.memcpy_calls[k]) {
            fprintf(stderr,
                    "[tu102_profile:cudart] memcpy_%s=%llu bytes=%.2f MiB time=%.2f ms\n",
                    kind_names[k],
                    (unsigned long long)g_prof.memcpy_calls[k],
                    (double)g_prof.memcpy_bytes[k] / 1048576.0,
                    (double)g_prof.memcpy_ns[k] / 1e6);
        }
    }
    fprintf(stderr,
            "[tu102_profile:cudart] memcpy_pre_sync=%llu (%.2f ms) memset=%llu bytes=%.2f MiB time=%.2f ms (pre_sync=%.2f ms)\n",
            (unsigned long long)g_prof.memcpy_sync_calls,
            (double)g_prof.memcpy_sync_ns / 1e6,
            (unsigned long long)g_prof.memset_calls,
            (double)g_prof.memset_bytes / 1048576.0,
            (double)g_prof.memset_ns / 1e6,
            (double)g_prof.memset_sync_ns / 1e6);
    fprintf(stderr,
            "[tu102_profile:cudart] memcpy2d_d2d=%llu memcpy2d_sync=%llu rows=%llu bytes=%.2f MiB time=%.2f ms (pre_sync=%.2f ms)\n",
            (unsigned long long)g_prof.memcpy2d_d2d_calls,
            (unsigned long long)g_prof.memcpy2d_sync_calls,
            (unsigned long long)g_prof.memcpy2d_rows,
            (double)g_prof.memcpy2d_bytes / 1048576.0,
            (double)g_prof.memcpy2d_ns / 1e6,
            (double)g_prof.memcpy2d_sync_ns / 1e6);
    fprintf(stderr,
            "[tu102_profile:cudart] event_record_timed=%llu (%.2f ms) untimed=%llu\n",
            (unsigned long long)g_prof.ev_timed_calls,
            (double)g_prof.ev_timed_ns / 1e6,
            (unsigned long long)g_prof.ev_untimed_calls);
    fprintf(stderr,
            "[tu102_profile:cudart] graphs inst=%llu upd=%llu launch=%llu nodes=%llu time=%.2f ms\n",
            (unsigned long long)g_prof.graph_instantiates,
            (unsigned long long)g_prof.graph_updates,
            (unsigned long long)g_prof.graph_launches,
            (unsigned long long)g_prof.graph_nodes,
            (double)g_prof.graph_launch_ns / 1e6);

    const shim_func_t *top[15] = { 0 };
    for (size_t i = 0; i < g_n_funcs; i++) {
        const shim_func_t *f = g_funcs[i];
        if (!f || f->profile_calls == 0)
            continue;
        for (int s = 0; s < 15; s++) {
            if (!top[s] || f->profile_calls > top[s]->profile_calls) {
                for (int j = 14; j > s; j--)
                    top[j] = top[j - 1];
                top[s] = f;
                break;
            }
        }
    }
    for (int s = 0; s < 15 && top[s]; s++) {
        fprintf(stderr, "[tu102_profile:cudart]   #%02d calls=%8llu %s\n",
                s + 1, (unsigned long long)top[s]->profile_calls,
                top[s]->dev_name ? top[s]->dev_name : "(null)");
    }
}

static const char *sec_name(const shim_module_t *mod, uint32_t sh_name)
{
    if (!mod->shstrtab || sh_name >= mod->shstr_size)
        return "";
    return mod->shstrtab + sh_name;
}

static const char *sym_name(const shim_module_t *mod, uint32_t st_name)
{
    if (!mod->strtab || st_name >= mod->strtab_size)
        return "";
    return mod->strtab + st_name;
}

static int parse_fatbin_blob(const uint8_t *fb, uint8_t **out_elf, size_t *out_sz)
{
    uint32_t magic;
    uint16_t hdr_sz;
    uint64_t fat_sz;

    if (!fb)
        return -1;
    memcpy(&magic, fb, sizeof(magic));
    if (magic != FATBIN_MAGIC_DATA)
        return -1;

    memcpy(&hdr_sz, fb + 6, sizeof(hdr_sz));
    memcpy(&fat_sz, fb + 8, sizeof(fat_sz));
    size_t pos = hdr_sz;
    size_t end = (size_t)hdr_sz + (size_t)fat_sz;

    while (pos + 64 <= end) {
        const uint32_t *w = (const uint32_t *)(fb + pos);
        uint32_t kind = w[0] & 0xffffU;
        uint32_t ehdr_sz = w[1];
        uint64_t pay_sz = ((uint64_t)w[3] << 32) | w[2];
        uint32_t comp_sz = w[4];
        uint32_t sm = w[7];
        uint32_t flags = w[10];
        uint64_t uncomp_sz = ((uint64_t)w[15] << 32) | w[14];

        if (ehdr_sz < 64 || pos + ehdr_sz + pay_sz > end)
            break;

        if (kind == FATBIN_KIND_ELF && sm == FATBIN_TARGET_SM75) {
            const uint8_t *pay = fb + pos + ehdr_sz;
            if (flags & FATBIN_FLAG_ZSTD) {
                if (load_zstd() != 0 || comp_sz == 0 || uncomp_sz == 0)
                    return -1;
                uint8_t *buf = malloc((size_t)uncomp_sz);
                if (!buf)
                    return -1;
                size_t got = g_zstd.decompress(buf, (size_t)uncomp_sz, pay, comp_sz);
                if (g_zstd.is_error(got) || got != (size_t)uncomp_sz) {
                    free(buf);
                    return -1;
                }
                *out_elf = buf;
                *out_sz = (size_t)uncomp_sz;
                return 0;
            }
            /* Uncompressed ELF cubin */
            size_t copy_sz = (uncomp_sz > 0 && uncomp_sz <= pay_sz)
                                 ? (size_t)uncomp_sz
                                 : (size_t)pay_sz;
            if (comp_sz != 0)
                return -1; /* unsupported non-ZSTD compression (e.g., LZ4) */
            uint8_t *buf = malloc(copy_sz);
            if (!buf)
                return -1;
            memcpy(buf, pay, copy_sz);
            *out_elf = buf;
            *out_sz = copy_sz;
            return 0;
        }
        pos += (size_t)ehdr_sz + (size_t)pay_sz;
    }
    return -1;
}

static int ensure_mod_elf(shim_module_t *mod)
{
    uint32_t magic;
    if (mod->elf_parsed)
        return mod->elf_buf ? 0 : -1;
    mod->elf_parsed = 1;

    if (!mod->raw_fatbin)
        return -1;

    memcpy(&magic, mod->raw_fatbin, sizeof(magic));
    if (magic == FATBIN_MAGIC_WRAPPER) {
        const __fatBinC_Wrapper_t *w = (const __fatBinC_Wrapper_t *)mod->raw_fatbin;
        if (w->version == 2 && w->filename_or_fatbins) {
            const void *const *arr = (const void *const *)w->filename_or_fatbins;
            uint32_t dmagic = 0;
            if (w->data)
                memcpy(&dmagic, w->data, sizeof(dmagic));
            if (dmagic == FATBIN_MAGIC_DATA) {
                if (parse_fatbin_blob((const uint8_t *)w->data, &mod->elf_buf, &mod->elf_size) != 0)
                    return -1;
            } else {
                for (size_t i = 0; arr[i]; i++) {
                    if (parse_fatbin_blob((const uint8_t *)arr[i], &mod->elf_buf, &mod->elf_size) == 0)
                        break;
                }
            }
        } else if (w->data) {
            parse_fatbin_blob((const uint8_t *)w->data, &mod->elf_buf, &mod->elf_size);
        }
    } else if (magic == FATBIN_MAGIC_DATA) {
        parse_fatbin_blob((const uint8_t *)mod->raw_fatbin, &mod->elf_buf, &mod->elf_size);
    }

    if (!mod->elf_buf || mod->elf_size < sizeof(Elf64_Ehdr))
        return -1;

    const Elf64_Ehdr *eh = (const Elf64_Ehdr *)mod->elf_buf;
    if (memcmp(eh->e_ident, ELFMAG, SELFMAG) != 0 ||
        eh->e_ident[EI_CLASS] != ELFCLASS64 ||
        eh->e_shoff + (size_t)eh->e_shnum * eh->e_shentsize > mod->elf_size) {
        free(mod->elf_buf);
        mod->elf_buf = NULL;
        return -1;
    }

    mod->ehdr = eh;
    mod->shdrs = (const Elf64_Shdr *)(mod->elf_buf + eh->e_shoff);
    if (eh->e_shstrndx < eh->e_shnum) {
        const Elf64_Shdr *ss = &mod->shdrs[eh->e_shstrndx];
        if (ss->sh_offset + ss->sh_size <= mod->elf_size) {
            mod->shstrtab = (const char *)(mod->elf_buf + ss->sh_offset);
            mod->shstr_size = (size_t)ss->sh_size;
        }
    }
    for (uint16_t i = 0; i < eh->e_shnum; i++) {
        if (mod->shdrs[i].sh_type == SHT_SYMTAB) {
            const Elf64_Shdr *st = &mod->shdrs[i];
            if (st->sh_offset + st->sh_size <= mod->elf_size) {
                mod->symtab = (const Elf64_Sym *)(mod->elf_buf + st->sh_offset);
                mod->n_syms = (size_t)(st->sh_size / sizeof(Elf64_Sym));
                if (st->sh_link < eh->e_shnum) {
                    const Elf64_Shdr *str = &mod->shdrs[st->sh_link];
                    if (str->sh_offset + str->sh_size <= mod->elf_size) {
                        mod->strtab = (const char *)(mod->elf_buf + str->sh_offset);
                        mod->strtab_size = (size_t)str->sh_size;
                    }
                }
            }
            break;
        }
    }
    mod->sec_va = calloc(eh->e_shnum, sizeof(myCudaPtr_t));
    return mod->sec_va ? 0 : -1;
}

static int apply_relocs_for_section(shim_module_t *mod, uint32_t target_sec,
                                    uint8_t *buf, size_t buf_sz)
{
    if (!mod->symtab)
        return 0;

    for (uint16_t i = 0; i < mod->ehdr->e_shnum; i++) {
        const Elf64_Shdr *rsec = &mod->shdrs[i];
        if (rsec->sh_type != SHT_REL || rsec->sh_info != target_sec)
            continue;
        if (rsec->sh_offset + rsec->sh_size > mod->elf_size)
            return -1;
        size_t n_rel = (size_t)(rsec->sh_size / sizeof(Elf64_Rel));
        const Elf64_Rel *rels = (const Elf64_Rel *)(mod->elf_buf + rsec->sh_offset);
        for (size_t r = 0; r < n_rel; r++) {
            uint32_t sym_idx = (uint32_t)ELF64_R_SYM(rels[r].r_info);
            uint32_t rtype = (uint32_t)ELF64_R_TYPE(rels[r].r_info);
            uint64_t off = rels[r].r_offset;

            if (rtype != R_CUDA_64) {
                fprintf(stderr, "libcudart_shim: unsupported reloc type %u in %s\n",
                        rtype, sec_name(mod, rsec->sh_name));
                return -1;
            }
            if (sym_idx >= mod->n_syms || off + 8 > buf_sz)
                return -1;
            const Elf64_Sym *sym = &mod->symtab[sym_idx];
            if (sym->st_shndx == SHN_UNDEF) {
                /* Device runtime hooks (e.g. vprintf) are unused on normal paths; leave 0. */
                continue;
            }
            if (sym->st_shndx >= mod->ehdr->e_shnum || mod->sec_va[sym->st_shndx] == 0) {
                fprintf(stderr, "libcudart_shim: unresolved reloc sym %s (shndx=%u)\n",
                        sym_name(mod, sym->st_name), sym->st_shndx);
                return -1;
            }
            uint64_t sym_va = mod->sec_va[sym->st_shndx] + sym->st_value;
            uint64_t cur = 0;
            memcpy(&cur, buf + off, sizeof(cur));
            cur += sym_va;
            memcpy(buf + off, &cur, sizeof(cur));
        }
    }
    return 0;
}

static cudaError_t ensure_mod_globals(shim_module_t *mod)
{
    cudaError_t cerr = ensure_gpu_init();
    if (cerr != cudaSuccess)
        return cerr;
    if (ensure_mod_elf(mod) != 0)
        return cudaErrorInvalidKernelImage;
    if (mod->globals_loaded)
        return cudaSuccess;

    uint16_t shnum = mod->ehdr->e_shnum;

    /* Pass 1: allocate VRAM for .nv.global.init, .nv.global, and module .nv.constant1..7 */
    for (uint16_t i = 0; i < shnum; i++) {
        const Elf64_Shdr *sh = &mod->shdrs[i];
        const char *name = sec_name(mod, sh->sh_name);
        if (sh->sh_size == 0)
            continue;

        if (strcmp(name, ".nv.global.init") == 0) {
            myCudaPtr_t va = 0;
            if (sh->sh_offset + sh->sh_size > mod->elf_size)
                return cudaErrorInvalidKernelImage;
            if (myCudaMalloc(&va, (size_t)align_up_u64(sh->sh_size, 256)) != myCudaSuccess)
                return cudaErrorMemoryAllocation;
            if (myCudaMemcpy((void *)(uintptr_t)va, mod->elf_buf + sh->sh_offset,
                             (size_t)sh->sh_size, myCudaMemcpyHostToDevice) != myCudaSuccess) {
                myCudaFree(va);
                return cudaErrorUnknown;
            }
            mod->sec_va[i] = va;
        } else if (strcmp(name, ".nv.global") == 0) {
            myCudaPtr_t va = 0;
            if (myCudaMalloc(&va, (size_t)align_up_u64(sh->sh_size, 256)) != myCudaSuccess)
                return cudaErrorMemoryAllocation;
            if (myCudaMemset(va, 0, (size_t)sh->sh_size) != myCudaSuccess) {
                myCudaFree(va);
                return cudaErrorUnknown;
            }
            mod->sec_va[i] = va;
        } else if (strncmp(name, ".nv.constant", 12) == 0 &&
                   name[12] >= '1' && name[12] < (char)('0' + MYCUDA_MAX_CBUFS) &&
                   name[13] == '\0') {
            uint32_t bank = (uint32_t)(name[12] - '0');
            size_t alloc_sz = (size_t)align_up_u64(sh->sh_size, 256ULL);
            myCudaPtr_t va = 0;
            if (sh->sh_offset + sh->sh_size > mod->elf_size)
                return cudaErrorInvalidKernelImage;
            if (myCudaMalloc(&va, alloc_sz) != myCudaSuccess)
                return cudaErrorMemoryAllocation;
            mod->sec_va[i] = va;
            mod->cbuf_va[bank] = va;
            mod->cbuf_size[bank] = (uint32_t)alloc_sz;
        }
    }

    /* Pass 2: patch R_CUDA_64 relocations & upload module .nv.constant1..7 */
    for (uint16_t i = 0; i < shnum; i++) {
        const Elf64_Shdr *sh = &mod->shdrs[i];
        const char *name = sec_name(mod, sh->sh_name);
        if (sh->sh_size == 0)
            continue;
        if (strncmp(name, ".nv.constant", 12) == 0 &&
            name[12] >= '1' && name[12] < (char)('0' + MYCUDA_MAX_CBUFS) &&
            name[13] == '\0') {
            uint32_t bank = (uint32_t)(name[12] - '0');
            size_t alloc_sz = (size_t)align_up_u64(sh->sh_size, 256ULL);
            uint8_t *tmp = calloc(1, alloc_sz);
            if (!tmp)
                return cudaErrorMemoryAllocation;
            memcpy(tmp, mod->elf_buf + sh->sh_offset, (size_t)sh->sh_size);
            if (apply_relocs_for_section(mod, i, tmp, (size_t)sh->sh_size) != 0) {
                free(tmp);
                return cudaErrorInvalidKernelImage;
            }
            myCudaError_t e = myCudaMemcpy((void *)(uintptr_t)mod->cbuf_va[bank],
                                           tmp, alloc_sz,
                                           myCudaMemcpyHostToDevice);
            free(tmp);
            if (e != myCudaSuccess)
                return map_mycuda_err(e);
        }
    }

    mod->globals_loaded = 1;
    return cudaSuccess;
}

static void parse_nv_info_global(shim_module_t *mod, uint32_t func_sym_idx,
                                 uint32_t *reg_count_out, uint32_t *frame_sz_out)
{
    for (uint16_t i = 0; i < mod->ehdr->e_shnum; i++) {
        const Elf64_Shdr *sh = &mod->shdrs[i];
        if (strcmp(sec_name(mod, sh->sh_name), ".nv.info") != 0)
            continue;
        if (sh->sh_offset + sh->sh_size > mod->elf_size)
            break;
        const uint8_t *b = mod->elf_buf + sh->sh_offset;
        size_t pos = 0, end = (size_t)sh->sh_size;
        while (pos + 4 <= end) {
            uint8_t fmt = b[pos];
            uint8_t attr = b[pos + 1];
            uint16_t val_sz = 0;
            memcpy(&val_sz, b + pos + 2, 2);
            if (fmt == 0x04) {
                if (pos + 4 + val_sz > end)
                    break;
                if (val_sz >= 8) {
                    uint32_t sidx = 0, v = 0;
                    memcpy(&sidx, b + pos + 4, 4);
                    memcpy(&v, b + pos + 8, 4);
                    if (sidx == func_sym_idx) {
                        if (attr == EIATTR_REGCOUNT && v > 0)
                            *reg_count_out = v;
                        else if (attr == EIATTR_FRAME_SIZE || attr == EIATTR_MIN_STACK_SIZE) {
                            if (v > *frame_sz_out)
                                *frame_sz_out = v;
                        }
                    }
                }
                pos += 4 + val_sz;
            } else {
                pos += 4;
            }
        }
        break;
    }
}

static cudaError_t ensure_func_loaded(shim_func_t *fn)
{
    if (!fn || !fn->mod)
        return cudaErrorInvalidDeviceFunction;
    if (fn->loaded)
        return cudaSuccess;

    shim_module_t *mod = fn->mod;
    cudaError_t cerr = ensure_mod_globals(mod);
    if (cerr != cudaSuccess)
        return cerr;

    /* Locate STT_FUNC symbol and its .text.<fn> section */
    uint32_t func_sym_idx = UINT32_MAX;
    uint16_t text_sec_idx = 0;
    for (size_t s = 0; s < mod->n_syms; s++) {
        const Elf64_Sym *sym = &mod->symtab[s];
        if (ELF64_ST_TYPE(sym->st_info) == STT_FUNC &&
            strcmp(sym_name(mod, sym->st_name), fn->dev_name) == 0 &&
            sym->st_shndx < mod->ehdr->e_shnum) {
            func_sym_idx = (uint32_t)s;
            text_sec_idx = sym->st_shndx;
            break;
        }
    }
    if (text_sec_idx == 0) {
        char text_sec_name[512];
        snprintf(text_sec_name, sizeof(text_sec_name), ".text.%s", fn->dev_name);
        for (uint16_t i = 0; i < mod->ehdr->e_shnum; i++) {
            if (strcmp(sec_name(mod, mod->shdrs[i].sh_name), text_sec_name) == 0) {
                text_sec_idx = i;
                break;
            }
        }
    }
    if (text_sec_idx == 0 || text_sec_idx >= mod->ehdr->e_shnum) {
        fprintf(stderr, "libcudart_shim: kernel symbol '%s' not found in sm_75 cubin\n",
                fn->dev_name);
        return cudaErrorInvalidDeviceFunction;
    }

    const Elf64_Shdr *tsh = &mod->shdrs[text_sec_idx];
    if (tsh->sh_offset + tsh->sh_size > mod->elf_size || tsh->sh_size == 0)
        return cudaErrorInvalidKernelImage;

    struct myCudaFunction mf;
    memset(&mf, 0, sizeof(mf));
    snprintf(mf.name, sizeof(mf.name), "%s", fn->dev_name);
    mf.max_threads = 1024;
    mf.param_cbank_offset = 0x160U;
    mf.reg_count = (tsh->sh_info >> 24) & 0xffU;
    mf.barrier_count = (uint32_t)((tsh->sh_flags >> 20) & 0x1fU);

    uint32_t info_regs = 0, frame_sz = 0;
    if (func_sym_idx != UINT32_MAX)
        parse_nv_info_global(mod, func_sym_idx, &info_regs, &frame_sz);
    if (mf.reg_count == 0 && info_regs > 0)
        mf.reg_count = info_regs;
    mf.local_size = frame_sz;

    /* Inherit module-level constant banks 1..7 */
    for (uint32_t b = 1; b < MYCUDA_MAX_CBUFS; b++) {
        mf.cbuf_va[b] = mod->cbuf_va[b];
        mf.cbuf_size[b] = mod->cbuf_size[b];
    }

    /* Scan function-associated sections (.nv.shared., .nv.local., .nv.constant*, .nv.info) */
    char shared_name[512], local_name[512], info_name[512];
    snprintf(shared_name, sizeof(shared_name), ".nv.shared.%s", fn->dev_name);
    snprintf(local_name, sizeof(local_name), ".nv.local.%s", fn->dev_name);
    snprintf(info_name, sizeof(info_name), ".nv.info.%s", fn->dev_name);

    int max_ord = -1;
    for (uint16_t i = 0; i < mod->ehdr->e_shnum; i++) {
        const Elf64_Shdr *sh = &mod->shdrs[i];
        const char *sname = sec_name(mod, sh->sh_name);

        if (strcmp(sname, shared_name) == 0) {
            mf.shared_size = (uint32_t)sh->sh_size;
        } else if (strcmp(sname, local_name) == 0) {
            if ((uint32_t)sh->sh_size > mf.local_size)
                mf.local_size = (uint32_t)sh->sh_size;
        } else if (strncmp(sname, ".nv.constant", 12) == 0 &&
                   sname[12] >= '0' && sname[12] < (char)('0' + MYCUDA_MAX_CBUFS) &&
                   sname[13] == '.' && strcmp(sname + 14, fn->dev_name) == 0) {
            uint32_t bank = (uint32_t)(sname[12] - '0');
            if (sh->sh_offset + sh->sh_size > mod->elf_size)
                return cudaErrorInvalidKernelImage;
            if (bank == 0 && sh->sh_size > 0) {
                size_t c0_alloc = (size_t)align_up_u64(sh->sh_size, 256ULL);
                uint8_t *cb0 = calloc(1, c0_alloc);
                if (!cb0)
                    return cudaErrorMemoryAllocation;
                memcpy(cb0, mod->elf_buf + sh->sh_offset, (size_t)sh->sh_size);
                if (apply_relocs_for_section(mod, i, cb0, (size_t)sh->sh_size) != 0) {
                    free(cb0);
                    return cudaErrorInvalidKernelImage;
                }
                mf.cbuf0_init = cb0;
                mf.cbuf0_size = (uint32_t)c0_alloc;
            } else if (bank > 0 && sh->sh_size > 0) {
                myCudaPtr_t va = 0;
                size_t alloc_sz = (size_t)align_up_u64(sh->sh_size, 256ULL);
                uint8_t *tmp = calloc(1, alloc_sz);
                if (!tmp)
                    return cudaErrorMemoryAllocation;
                memcpy(tmp, mod->elf_buf + sh->sh_offset, (size_t)sh->sh_size);
                if (apply_relocs_for_section(mod, i, tmp, (size_t)sh->sh_size) != 0) {
                    free(tmp);
                    return cudaErrorInvalidKernelImage;
                }
                if (myCudaMalloc(&va, alloc_sz) != myCudaSuccess) {
                    free(tmp);
                    return cudaErrorMemoryAllocation;
                }
                if (myCudaMemcpy((void *)(uintptr_t)va, tmp, alloc_sz,
                                 myCudaMemcpyHostToDevice) != myCudaSuccess) {
                    free(tmp);
                    myCudaFree(va);
                    return cudaErrorUnknown;
                }
                free(tmp);
                mf.cbuf_va[bank] = va;
                mf.cbuf_size[bank] = (uint32_t)alloc_sz;
                mf.cbuf_owned_mask |= (1U << bank);
            }
        } else if (strcmp(sname, info_name) == 0 ||
                   (strncmp(sname, ".nv.info.", 9) == 0 && sh->sh_info == text_sec_idx)) {
            if (sh->sh_offset + sh->sh_size > mod->elf_size)
                return cudaErrorInvalidKernelImage;
            const uint8_t *b = mod->elf_buf + sh->sh_offset;
            size_t pos = 0, end = (size_t)sh->sh_size;
            while (pos + 4 <= end) {
                uint8_t fmt = b[pos];
                uint8_t attr = b[pos + 1];
                uint16_t val_sz = 0;
                memcpy(&val_sz, b + pos + 2, 2);
                if (fmt == 0x04) {
                    if (pos + 4 + val_sz > end)
                        break;
                    const uint8_t *pay = b + pos + 4;
                    if (attr == EIATTR_PARAM_CBANK && val_sz >= 8) {
                        uint16_t off = 0, psz = 0;
                        memcpy(&off, pay + 4, 2);
                        memcpy(&psz, pay + 6, 2);
                        mf.param_cbank_offset = off;
                        mf.param_total_size = psz;
                    } else if (attr == EIATTR_KPARAM_INFO && val_sz >= 12) {
                        uint16_t ord = 0, off = 0;
                        uint32_t fl = 0;
                        memcpy(&ord, pay + 4, 2);
                        memcpy(&off, pay + 6, 2);
                        memcpy(&fl, pay + 8, 4);
                        uint16_t psz = (uint16_t)((fl >> 18) & 0x3fffU);
                        if (ord >= MYCUDA_MAX_PARAMS) {
                            fprintf(stderr, "libcudart_shim: %s param ordinal %u >= %u\n",
                                    fn->dev_name, ord, MYCUDA_MAX_PARAMS);
                            free(mf.cbuf0_init);
                            return cudaErrorInvalidValue;
                        }
                        mf.params[ord].ordinal = ord;
                        mf.params[ord].offset = off;
                        mf.params[ord].size = psz;
                        if ((int)ord > max_ord)
                            max_ord = (int)ord;
                    } else if (attr == EIATTR_MAX_THREADS && val_sz >= 12) {
                        uint32_t tx = 0, ty = 0, tz = 0;
                        memcpy(&tx, pay, 4);
                        memcpy(&ty, pay + 4, 4);
                        memcpy(&tz, pay + 8, 4);
                        if (tx && ty && tz)
                            mf.max_threads = tx * ty * tz;
                    }
                    pos += 4 + val_sz;
                } else {
                    if (attr == EIATTR_CBANK_PARAM_SZ && mf.param_total_size == 0)
                        mf.param_total_size = val_sz;
                    pos += 4;
                }
            }
        }
    }
    mf.n_params = (max_ord >= 0) ? (uint32_t)(max_ord + 1) : 0U;
    if (mf.cbuf0_size == 0U) {
        uint32_t min_sz = mf.param_cbank_offset + mf.param_total_size;
        mf.cbuf0_size = (uint32_t)align_up_u64(min_sz > 0x180U ? min_sz : 0x180U, 256ULL);
    }

    /* Allocate & upload .text.<fn> shader with >= 128B zero tail padding */
    size_t text_alloc = (size_t)align_up_u64(tsh->sh_size + 128ULL, 256ULL);
    uint8_t *code_pad = calloc(1, text_alloc);
    if (!code_pad) {
        free(mf.cbuf0_init);
        return cudaErrorMemoryAllocation;
    }
    memcpy(code_pad, mod->elf_buf + tsh->sh_offset, (size_t)tsh->sh_size);
    if (myCudaMalloc(&mf.shader_va, text_alloc) != myCudaSuccess) {
        free(code_pad);
        free(mf.cbuf0_init);
        return cudaErrorMemoryAllocation;
    }
    myCudaError_t e = myCudaMemcpy((void *)(uintptr_t)mf.shader_va, code_pad,
                                   text_alloc, myCudaMemcpyHostToDevice);
    free(code_pad);
    if (e != myCudaSuccess) {
        myCudaFree(mf.shader_va);
        free(mf.cbuf0_init);
        return map_mycuda_err(e);
    }
    mf.shader_size = (uint32_t)tsh->sh_size;

    fn->myfn = mf;
    fn->max_dyn_smem = 49152;
    fn->loaded = 1;
    return cudaSuccess;
}

static inline size_t func_ptr_hash(const void *p)
{
    uint64_t x = (uint64_t)(uintptr_t)p;
    x ^= x >> 33;
    x *= 0xff51afd7ed558ccdULL;
    x ^= x >> 33;
    return (size_t)x;
}

static void func_ht_insert_raw(shim_func_t **ht, size_t cap, shim_func_t *fn)
{
    size_t mask = cap - 1;
    size_t idx = func_ptr_hash(fn->host_fun) & mask;
    while (ht[idx])
        idx = (idx + 1) & mask;
    ht[idx] = fn;
}

static void func_ht_add(shim_func_t *fn)
{
    if ((g_n_funcs + 1) * 2 > g_func_ht_cap) {
        size_t ncap = g_func_ht_cap ? g_func_ht_cap * 2 : 256;
        shim_func_t **nht = calloc(ncap, sizeof(*nht));
        if (!nht)
            return;
        for (size_t i = 0; i < g_func_ht_cap; i++) {
            if (g_func_ht[i])
                func_ht_insert_raw(nht, ncap, g_func_ht[i]);
        }
        free(g_func_ht);
        g_func_ht = nht;
        g_func_ht_cap = ncap;
    }
    func_ht_insert_raw(g_func_ht, g_func_ht_cap, fn);
}

static shim_func_t *find_func_by_ptr(const void *func)
{
    if (g_func_ht && g_func_ht_cap) {
        size_t mask = g_func_ht_cap - 1;
        size_t idx = func_ptr_hash(func) & mask;
        while (g_func_ht[idx]) {
            if (g_func_ht[idx]->host_fun == func)
                return g_func_ht[idx];
            idx = (idx + 1) & mask;
        }
    }
    for (size_t i = 0; i < g_n_funcs; i++) {
        if (g_funcs[i]->host_fun == func || (const void *)g_funcs[i] == func)
            return g_funcs[i];
    }
    return NULL;
}

static shim_var_t *find_var_by_ptr(const void *symbol)
{
    for (size_t i = 0; i < g_n_vars; i++) {
        if (g_vars[i].host_var == symbol)
            return &g_vars[i];
    }
    return NULL;
}

static cudaError_t resolve_symbol_va(const shim_var_t *v, size_t offset, myCudaPtr_t *out_va)
{
    cudaError_t cerr = ensure_mod_globals(v->mod);
    if (cerr != cudaSuccess)
        return cerr;
    for (size_t s = 0; s < v->mod->n_syms; s++) {
        const Elf64_Sym *sym = &v->mod->symtab[s];
        if (strcmp(sym_name(v->mod, sym->st_name), v->dev_name) == 0 &&
            sym->st_shndx < v->mod->ehdr->e_shnum &&
            v->mod->sec_va[sym->st_shndx] != 0) {
            *out_va = v->mod->sec_va[sym->st_shndx] + sym->st_value + offset;
            return cudaSuccess;
        }
    }
    return cudaErrorInvalidSymbol;
}

/* =========================================================================
 * Compiler Runtime Registration & Launch Configuration Stack
 * ========================================================================= */

typedef struct {
    dim3 grid;
    dim3 block;
    size_t smem;
    cudaStream_t stream;
} call_cfg_t;

#define CALL_CFG_STACK_MAX 32
static _Thread_local call_cfg_t tls_cfg_stack[CALL_CFG_STACK_MAX];
static _Thread_local int tls_cfg_top = 0;

void ** CUDARTAPI __cudaRegisterFatBinary(void *fatCubin)
{
    shim_module_t *mod = calloc(1, sizeof(*mod));
    if (!mod)
        return NULL;
    mod->self = mod;
    mod->raw_fatbin = fatCubin;

    lock_shim();
    if (g_n_mods == g_cap_mods) {
        size_t ncap = g_cap_mods ? g_cap_mods * 2 : 32;
        shim_module_t **p = realloc(g_mods, ncap * sizeof(*p));
        if (p) {
            g_mods = p;
            g_cap_mods = ncap;
        }
    }
    if (g_n_mods < g_cap_mods)
        g_mods[g_n_mods++] = mod;
    unlock_shim();
    return (void **)mod;
}

void CUDARTAPI __cudaRegisterFatBinaryEnd(void **fatCubinHandle)
{
    shim_module_t *mod = (shim_module_t *)fatCubinHandle;
    if (mod)
        mod->registered_done = 1;
}

void CUDARTAPI __cudaUnregisterFatBinary(void **fatCubinHandle)
{
    shim_module_t *mod = (shim_module_t *)fatCubinHandle;
    if (!mod)
        return;
    lock_shim();
    /* Do not call GPU ioctls here if driver already tore down; free CPU buffers cleanly */
    for (size_t i = 0; i < g_n_funcs; i++) {
        if (g_funcs[i] && g_funcs[i]->mod == mod) {
            free(g_funcs[i]->dev_name);
            free(g_funcs[i]->myfn.cbuf0_init);
            g_funcs[i]->mod = NULL;
        }
    }
    free(mod->sec_va);
    free(mod->elf_buf);
    mod->sec_va = NULL;
    mod->elf_buf = NULL;
    unlock_shim();
}

void CUDARTAPI __cudaRegisterFunction(void **fatCubinHandle,
                                       const char *hostFun,
                                       char *deviceFun,
                                       const char *deviceName,
                                       int thread_limit,
                                       uint3 *tid,
                                       uint3 *bid,
                                       dim3 *bDim,
                                       dim3 *gDim,
                                       int *wSize)
{
    (void)deviceFun; (void)thread_limit; (void)tid; (void)bid;
    (void)bDim; (void)gDim; (void)wSize;
    shim_module_t *mod = (shim_module_t *)fatCubinHandle;
    const char *dname = deviceName ? deviceName : deviceFun;
    if (!mod || !hostFun || !dname)
        return;

    shim_func_t *fn = calloc(1, sizeof(*fn));
    if (!fn)
        return;
    fn->mod = mod;
    fn->host_fun = hostFun;
    fn->dev_name = strdup(dname);
    fn->max_dyn_smem = 49152;

    lock_shim();
    if (g_n_funcs == g_cap_funcs) {
        size_t ncap = g_cap_funcs ? g_cap_funcs * 2 : 128;
        shim_func_t **p = realloc(g_funcs, ncap * sizeof(*p));
        if (p) {
            g_funcs = p;
            g_cap_funcs = ncap;
        }
    }
    if (g_n_funcs < g_cap_funcs) {
        func_ht_add(fn);
        g_funcs[g_n_funcs++] = fn;
    }
    unlock_shim();
}

void CUDARTAPI __cudaRegisterVar(void **fatCubinHandle,
                                  char *hostVar,
                                  char *deviceAddress,
                                  const char *deviceName,
                                  int ext,
                                  size_t size,
                                  int constant,
                                  int global)
{
    (void)deviceAddress; (void)ext;
    shim_module_t *mod = (shim_module_t *)fatCubinHandle;
    const char *dname = deviceName ? deviceName : deviceAddress;
    if (!mod || !hostVar || !dname)
        return;

    lock_shim();
    if (g_n_vars == g_cap_vars) {
        size_t ncap = g_cap_vars ? g_cap_vars * 2 : 64;
        shim_var_t *p = realloc(g_vars, ncap * sizeof(*p));
        if (p) {
            g_vars = p;
            g_cap_vars = ncap;
        }
    }
    if (g_n_vars < g_cap_vars) {
        g_vars[g_n_vars++] = (shim_var_t){
            .mod = mod,
            .host_var = hostVar,
            .dev_name = strdup(dname),
            .size = size,
            .is_constant = constant,
            .is_global = global,
        };
    }
    unlock_shim();
}

void CUDARTAPI __cudaRegisterManagedVar(void **fatCubinHandle,
                                         void **hostVarPtrAddress,
                                         char *deviceAddress,
                                         const char *deviceName,
                                         int ext,
                                         size_t size,
                                         int constant,
                                         int global)
{
    (void)fatCubinHandle; (void)hostVarPtrAddress; (void)deviceAddress;
    (void)deviceName; (void)ext; (void)size; (void)constant; (void)global;
}

char CUDARTAPI __cudaInitModule(void **fatCubinHandle)
{
    (void)fatCubinHandle;
    return 1;
}

static dim3 dim3_from_packed(unsigned long long xy, unsigned int z)
{
    dim3 d;
    d.x = (unsigned int)xy;
    d.y = (unsigned int)(xy >> 32);
    d.z = z;
    return d;
}

/* nvcc ABI: rdi=grid.xy rsi=grid.z rdx=block.xy rcx=block.z r8=smem r9=stream */
unsigned CUDARTAPI __cudaPushCallConfiguration(unsigned long long gridXY, unsigned int gridZ,
                                               unsigned long long blockXY, unsigned int blockZ,
                                               size_t sharedMem, cudaStream_t stream)
{
    if (tls_cfg_top >= CALL_CFG_STACK_MAX)
        return 1U;
    tls_cfg_stack[tls_cfg_top++] = (call_cfg_t){
        .grid = dim3_from_packed(gridXY, gridZ),
        .block = dim3_from_packed(blockXY, blockZ),
        .smem = sharedMem,
        .stream = stream
    };
    return 0U;
}

cudaError_t CUDARTAPI __cudaPopCallConfiguration(dim3 *gridDim, dim3 *blockDim,
                                                 size_t *sharedMem, void *stream)
{
    if (tls_cfg_top <= 0)
        return cudaErrorInvalidConfiguration;
    call_cfg_t c = tls_cfg_stack[--tls_cfg_top];
    if (gridDim) *gridDim = c.grid;
    if (blockDim) *blockDim = c.block;
    if (sharedMem) *sharedMem = c.smem;
    if (stream) *(cudaStream_t *)stream = c.stream;
    return cudaSuccess;
}

cudaError_t CUDARTAPI __cudaGetKernel(cudaKernel_t *kernelPtr, const void *entryFuncAddr)
{
    if (!kernelPtr || !entryFuncAddr)
        return cudaErrorInvalidValue;
    *kernelPtr = (cudaKernel_t)entryFuncAddr;
    return cudaSuccess;
}

/* =========================================================================
 * Device Management & Properties
 * ========================================================================= */

cudaError_t CUDARTAPI cudaGetDeviceCount(int *count)
{
    if (!count)
        return set_err(cudaErrorInvalidValue);
    lock_shim();
    cudaError_t err = ensure_gpu_init();
    unlock_shim();
    if (err != cudaSuccess)
        return set_err(err);
    *count = 1;
    return cudaSuccess;
}

cudaError_t CUDARTAPI cudaGetDevice(int *device)
{
    if (!device)
        return set_err(cudaErrorInvalidValue);
    *device = g_cur_device;
    return cudaSuccess;
}

cudaError_t CUDARTAPI cudaSetDevice(int device)
{
    if (device != 0)
        return set_err(cudaErrorInvalidDevice);
    lock_shim();
    cudaError_t err = ensure_gpu_init();
    if (err == cudaSuccess)
        g_cur_device = device;
    unlock_shim();
    return set_err(err);
}

cudaError_t CUDARTAPI cudaSetDeviceFlags(unsigned int flags)
{
    g_dev_flags = flags;
    return cudaSuccess;
}

cudaError_t CUDARTAPI cudaRuntimeGetVersion(int *runtimeVersion)
{
    if (!runtimeVersion)
        return set_err(cudaErrorInvalidValue);
    *runtimeVersion = 12080;
    return cudaSuccess;
}

cudaError_t CUDARTAPI cudaGetLastError(void)
{
    cudaError_t e = tls_last_err;
    tls_last_err = cudaSuccess;
    return e;
}

cudaError_t CUDARTAPI cudaPeekAtLastError(void)
{
    return tls_last_err;
}

const char * CUDARTAPI cudaGetErrorName(cudaError_t error)
{
    switch (error) {
    case cudaSuccess:                    return "cudaSuccess";
    case cudaErrorInvalidValue:          return "cudaErrorInvalidValue";
    case cudaErrorMemoryAllocation:      return "cudaErrorMemoryAllocation";
    case cudaErrorInitializationError:   return "cudaErrorInitializationError";
    case cudaErrorInvalidSymbol:         return "cudaErrorInvalidSymbol";
    case cudaErrorInvalidDevicePointer:  return "cudaErrorInvalidDevicePointer";
    case cudaErrorInvalidDeviceFunction: return "cudaErrorInvalidDeviceFunction";
    case cudaErrorInvalidDevice:         return "cudaErrorInvalidDevice";
    case cudaErrorNoDevice:              return "cudaErrorNoDevice";
    case cudaErrorInvalidKernelImage:    return "cudaErrorInvalidKernelImage";
    case cudaErrorNotSupported:          return "cudaErrorNotSupported";
    default:                             return "cudaErrorUnknown";
    }
}

const char * CUDARTAPI cudaGetErrorString(cudaError_t error)
{
    switch (error) {
    case cudaSuccess:                    return "no error";
    case cudaErrorInvalidValue:          return "invalid argument";
    case cudaErrorMemoryAllocation:      return "out of memory";
    case cudaErrorInitializationError:   return "initialization error";
    case cudaErrorInvalidSymbol:         return "invalid device symbol";
    case cudaErrorInvalidDevicePointer:  return "invalid device pointer";
    case cudaErrorInvalidDeviceFunction: return "invalid device function";
    case cudaErrorInvalidDevice:         return "invalid device ordinal";
    case cudaErrorNoDevice:              return "no CUDA-capable device is detected";
    case cudaErrorInvalidKernelImage:    return "device kernel image is invalid";
    case cudaErrorNotSupported:          return "operation not supported";
    default:                             return "unknown error";
    }
}

cudaError_t CUDARTAPI cudaGetDeviceProperties_v2(struct cudaDeviceProp *prop, int device)
{
    if (!prop)
        return set_err(cudaErrorInvalidValue);
    if (device != 0)
        return set_err(cudaErrorInvalidDevice);

    lock_shim();
    cudaError_t err = ensure_gpu_init();
    struct myCudaDeviceProp dp = g_dev_prop;
    unlock_shim();
    if (err != cudaSuccess)
        return set_err(err);

    memset(prop, 0, sizeof(*prop));
    snprintf(prop->name, sizeof(prop->name), "%s",
             dp.name[0] ? dp.name : "NVIDIA GeForce RTX 2080 Ti");
    /* Stable deterministic UUID */
    memcpy(prop->uuid.bytes, "TU102MYCUDA2612!", 16);
    prop->totalGlobalMem = (size_t)dp.arena_size;
    prop->sharedMemPerBlock = 49152;
    prop->regsPerBlock = 65536;
    prop->warpSize = 32;
    prop->memPitch = 2147483647ULL;
    prop->maxThreadsPerBlock = 1024;
    prop->maxThreadsDim[0] = 1024;
    prop->maxThreadsDim[1] = 1024;
    prop->maxThreadsDim[2] = 64;
    prop->maxGridSize[0] = 2147483647;
    prop->maxGridSize[1] = 65535;
    prop->maxGridSize[2] = 65535;
    prop->clockRate = 1545000;
    prop->totalConstMem = 65536;
    prop->major = 7;
    prop->minor = 5;
    prop->textureAlignment = 512;
    prop->texturePitchAlignment = 32;
    prop->deviceOverlap = 1;
    prop->multiProcessorCount = dp.sm_count ? (int)dp.sm_count : 68;
    prop->integrated = 0;
    prop->canMapHostMemory = 0;
    prop->computeMode = cudaComputeModeDefault;
    prop->concurrentKernels = 1;
    prop->pciBusID = 5;
    prop->pciDeviceID = 0;
    prop->pciDomainID = 0;
    prop->asyncEngineCount = 1;
    prop->unifiedAddressing = 1;
    prop->memoryClockRate = 7000000;
    prop->memoryBusWidth = 352;
    prop->l2CacheSize = 5767168;
    prop->maxThreadsPerMultiProcessor = 1024;
    prop->globalL1CacheSupported = 1;
    prop->localL1CacheSupported = 1;
    prop->sharedMemPerMultiprocessor = 65536;
    prop->regsPerMultiprocessor = 65536;
    prop->managedMemory = 0;
    prop->pageableMemoryAccess = 0;
    prop->concurrentManagedAccess = 0;
    prop->computePreemptionSupported = 1;
    prop->cooperativeLaunch = 0;
    /*
     * TU102 NVC5C0 currently triggers GSP Xid:13 SKEDCHECK18_L1_CONFIG_TOO_SMALL
     * above 48 KiB per-block shared memory (e.g. mul_mat_q J=128 at 57856 B).
     * Capping opt-in at 49152 keeps mmq at J=64 (48384 B) and matches verified HW.
     */
    prop->sharedMemPerBlockOptin = 49152;
    prop->maxBlocksPerMultiProcessor = 16;
    return cudaSuccess;
}

#undef cudaGetDeviceProperties
cudaError_t CUDARTAPI cudaGetDeviceProperties(struct cudaDeviceProp *prop, int device)
{
    return cudaGetDeviceProperties_v2(prop, device);
}

cudaError_t CUDARTAPI cudaDeviceGetAttribute(int *value, enum cudaDeviceAttr attr, int device)
{
    if (!value)
        return set_err(cudaErrorInvalidValue);
    if (device != 0)
        return set_err(cudaErrorInvalidDevice);

    lock_shim();
    cudaError_t err = ensure_gpu_init();
    int sm_cnt = g_dev_prop.sm_count ? (int)g_dev_prop.sm_count : 68;
    unlock_shim();
    if (err != cudaSuccess)
        return set_err(err);

    switch (attr) {
    case cudaDevAttrMaxThreadsPerBlock:              *value = 1024; break;
    case cudaDevAttrMaxBlockDimX:                    *value = 1024; break;
    case cudaDevAttrMaxBlockDimY:                    *value = 1024; break;
    case cudaDevAttrMaxBlockDimZ:                    *value = 64; break;
    case cudaDevAttrMaxGridDimX:                     *value = 2147483647; break;
    case cudaDevAttrMaxGridDimY:                     *value = 65535; break;
    case cudaDevAttrMaxGridDimZ:                     *value = 65535; break;
    case cudaDevAttrMaxSharedMemoryPerBlock:         *value = 49152; break;
    case cudaDevAttrTotalConstantMemory:             *value = 65536; break;
    case cudaDevAttrWarpSize:                        *value = 32; break;
    case cudaDevAttrMaxRegistersPerBlock:            *value = 65536; break;
    case cudaDevAttrClockRate:                       *value = 1545000; break;
    case cudaDevAttrMultiProcessorCount:             *value = sm_cnt; break;
    case cudaDevAttrMaxThreadsPerMultiProcessor:     *value = 1024; break;
    case cudaDevAttrUnifiedAddressing:               *value = 1; break;
    case cudaDevAttrComputeCapabilityMajor:          *value = 7; break;
    case cudaDevAttrComputeCapabilityMinor:          *value = 5; break;
    case cudaDevAttrMaxSharedMemoryPerMultiprocessor:*value = 65536; break;
    case cudaDevAttrManagedMemory:                   *value = 0; break;
    case cudaDevAttrPageableMemoryAccess:            *value = 0; break;
    case cudaDevAttrConcurrentManagedAccess:         *value = 0; break;
    case cudaDevAttrCooperativeLaunch:               *value = 0; break;
    case cudaDevAttrMaxSharedMemoryPerBlockOptin:    *value = 49152; break;
    case cudaDevAttrMaxBlocksPerMultiprocessor:      *value = 16; break;
    case cudaDevAttrL2CacheSize:                     *value = 5767168; break;
    case cudaDevAttrGlobalL1CacheSupported:          *value = 1; break;
    case cudaDevAttrLocalL1CacheSupported:           *value = 1; break;
    case cudaDevAttrMaxRegistersPerMultiprocessor:   *value = 65536; break;
    case cudaDevAttrCanMapHostMemory:                *value = 0; break;
    case cudaDevAttrHostRegisterSupported:           *value = 0; break;
    case cudaDevAttrConcurrentKernels:               *value = 1; break;
    case cudaDevAttrEccEnabled:                      *value = 0; break;
    case cudaDevAttrPciBusId:                        *value = 5; break;
    case cudaDevAttrPciDeviceId:                     *value = 0; break;
    case cudaDevAttrPciDomainId:                     *value = 0; break;
    case cudaDevAttrMemoryPoolsSupported:            *value = 0; break;
    default:                                         *value = 0; break;
    }
    return cudaSuccess;
}

cudaError_t CUDARTAPI cudaDeviceGetPCIBusId(char *pciBusId, int len, int device)
{
    if (!pciBusId || len <= 0)
        return set_err(cudaErrorInvalidValue);
    if (device != 0)
        return set_err(cudaErrorInvalidDevice);
    snprintf(pciBusId, (size_t)len, "0000:05:00.0");
    return cudaSuccess;
}

cudaError_t CUDARTAPI cudaDeviceCanAccessPeer(int *canAccessPeer, int device, int peerDevice)
{
    (void)device; (void)peerDevice;
    if (!canAccessPeer)
        return set_err(cudaErrorInvalidValue);
    *canAccessPeer = 0;
    return cudaSuccess;
}

cudaError_t CUDARTAPI cudaDeviceEnablePeerAccess(int peerDevice, unsigned int flags)
{
    (void)peerDevice; (void)flags;
    return set_err(cudaErrorNotSupported);
}

cudaError_t CUDARTAPI cudaDeviceSynchronize(void)
{
    lock_shim();
    cudaError_t err = ensure_gpu_init();
    if (err == cudaSuccess) {
        uint64_t t0 = g_prof.enabled ? monotonic_ns() : 0;
        err = map_mycuda_err(myCudaDeviceSynchronize());
        if (g_prof.enabled) {
            g_prof.sync_calls++;
            g_prof.sync_ns += monotonic_ns() - t0;
        }
    }
    unlock_shim();
    return set_err(err);
}

/* =========================================================================
 * Memory Management & Transfers
 * ========================================================================= */

cudaError_t CUDARTAPI cudaMalloc(void **devPtr, size_t size)
{
    if (!devPtr)
        return set_err(cudaErrorInvalidValue);
    *devPtr = NULL;

    lock_shim();
    cudaError_t err = ensure_gpu_init();
    if (err == cudaSuccess) {
        size_t req = size ? size : 256;
        myCudaPtr_t va = 0;
        myCudaError_t me = myCudaMalloc(&va, req);
        if (me == myCudaSuccess) {
            record_dev_alloc(va, req);
            *devPtr = (void *)(uintptr_t)va;
        } else {
            err = map_mycuda_err(me);
        }
    }
    unlock_shim();
    return set_err(err);
}

cudaError_t CUDARTAPI cudaFree(void *devPtr)
{
    if (!devPtr)
        return cudaSuccess;

    lock_shim();
    cudaError_t err = ensure_gpu_init();
    if (err == cudaSuccess) {
        myCudaPtr_t va = (myCudaPtr_t)(uintptr_t)devPtr;
        /* Drain pending GPU work before returning memory to allocator */
        myCudaStreamSynchronize();
        if (remove_dev_alloc(va, NULL)) {
            err = map_mycuda_err(myCudaFree(va));
        } else {
            err = cudaErrorInvalidDevicePointer;
        }
    }
    unlock_shim();
    return set_err(err);
}

cudaError_t CUDARTAPI cudaMallocManaged(void **devPtr, size_t size, unsigned int flags)
{
    (void)devPtr; (void)size; (void)flags;
    return set_err(cudaErrorNotSupported);
}

cudaError_t CUDARTAPI cudaHostAlloc(void **pHost, size_t size, unsigned int flags)
{
    if (!pHost)
        return set_err(cudaErrorInvalidValue);
    void *p = NULL;
    size_t alloc_sz = size ? size : 64;
    if (posix_memalign(&p, 4096, alloc_sz) != 0 || !p)
        return set_err(cudaErrorMemoryAllocation);
    memset(p, 0, alloc_sz);
    lock_shim();
    record_host_alloc(p, alloc_sz, flags, 1);
    unlock_shim();
    *pHost = p;
    return cudaSuccess;
}

cudaError_t CUDARTAPI cudaMallocHost(void **ptr, size_t size)
{
    return cudaHostAlloc(ptr, size, 0);
}

cudaError_t CUDARTAPI cudaFreeHost(void *ptr)
{
    if (!ptr)
        return cudaSuccess;
    lock_shim();
    int owned = 0;
    int found = pop_host_alloc(ptr, 0, &owned);
    unlock_shim();
    if (!found || owned)
        free(ptr);
    return cudaSuccess;
}

cudaError_t CUDARTAPI cudaHostRegister(void *ptr, size_t size, unsigned int flags)
{
    if (!ptr || size == 0)
        return set_err(cudaErrorInvalidValue);
    lock_shim();
    record_host_alloc(ptr, size, flags, 0);
    unlock_shim();
    return cudaSuccess;
}

cudaError_t CUDARTAPI cudaHostUnregister(void *ptr)
{
    if (!ptr)
        return set_err(cudaErrorInvalidValue);
    lock_shim();
    pop_host_alloc(ptr, 0, NULL);
    unlock_shim();
    return cudaSuccess;
}

cudaError_t CUDARTAPI cudaHostGetDevicePointer(void **pDevice, void *pHost, unsigned int flags)
{
    (void)pDevice; (void)pHost; (void)flags;
    return set_err(cudaErrorNotSupported);
}

cudaError_t CUDARTAPI cudaMemGetInfo(size_t *free_mem, size_t *total_mem)
{
    lock_shim();
    cudaError_t err = ensure_gpu_init();
    if (err == cudaSuccess) {
        size_t tot = (size_t)g_dev_prop.arena_size;
        size_t avail = (tot > g_dev_used_bytes) ? (tot - g_dev_used_bytes) : 0;
        if (free_mem) *free_mem = avail;
        if (total_mem) *total_mem = tot;
    }
    unlock_shim();
    return set_err(err);
}

static cudaError_t resolve_memcpy_kind(void *dst, const void *src, enum cudaMemcpyKind kind,
                                       myCudaMemcpyKind_t *out_mykind, int *out_h2h)
{
    *out_h2h = 0;
    if (kind == cudaMemcpyDefault) {
        int d_dev = is_device_ptr(dst);
        int s_dev = is_device_ptr(src);
        if (!d_dev && !s_dev) {
            *out_h2h = 1;
            return cudaSuccess;
        }
        if (d_dev && !s_dev) *out_mykind = myCudaMemcpyHostToDevice;
        else if (!d_dev && s_dev) *out_mykind = myCudaMemcpyDeviceToHost;
        else *out_mykind = myCudaMemcpyDeviceToDevice;
        return cudaSuccess;
    }
    switch (kind) {
    case cudaMemcpyHostToHost:     *out_h2h = 1; return cudaSuccess;
    case cudaMemcpyHostToDevice:   *out_mykind = myCudaMemcpyHostToDevice; return cudaSuccess;
    case cudaMemcpyDeviceToHost:   *out_mykind = myCudaMemcpyDeviceToHost; return cudaSuccess;
    case cudaMemcpyDeviceToDevice: *out_mykind = myCudaMemcpyDeviceToDevice; return cudaSuccess;
    default:                       return cudaErrorInvalidMemcpyDirection;
    }
}

cudaError_t CUDARTAPI cudaMemcpyAsync(void *dst, const void *src, size_t count,
                                      enum cudaMemcpyKind kind, cudaStream_t stream)
{
    (void)stream;
    if (count == 0)
        return cudaSuccess;
    if (!dst || !src)
        return set_err(cudaErrorInvalidValue);

    lock_shim();
    cudaError_t err = ensure_gpu_init();
    if (err == cudaSuccess) {
        myCudaMemcpyKind_t mk = myCudaMemcpyHostToDevice;
        int h2h = 0;
        err = resolve_memcpy_kind(dst, src, kind, &mk, &h2h);
        if (err == cudaSuccess) {
            if (!h2h && mk == myCudaMemcpyDeviceToDevice) {
                uintptr_t da = (uintptr_t)dst;
                uintptr_t sa = (uintptr_t)src;
                int non_overlap = (da + count <= sa) || (sa + count <= da);
                if (non_overlap) {
                    uint64_t t0 = g_prof.enabled ? monotonic_ns() : 0;
                    err = shim_launch_memcpy_d2d_async(dst, src, count, stream);
                    if (g_prof.enabled) {
                        g_prof.memcpy_calls[3]++;
                        g_prof.memcpy_bytes[3] += (uint64_t)count;
                        g_prof.memcpy_ns[3] += monotonic_ns() - t0;
                    }
                    unlock_shim();
                    return set_err(err);
                }
            }
            if (g_capturing) {
                struct CUgraphNode_st *n = graph_append_node(g_capture_graph);
                if (!n) {
                    err = cudaErrorMemoryAllocation;
                } else {
                    n->type = SHIM_GNODE_MEMCPY;
                    n->dst = dst;
                    n->src = src;
                    n->count = count;
                    n->mk = mk;
                    n->h2h = h2h;
                }
                unlock_shim();
                return set_err(err);
            }
            /* Maintain strict stream FIFO ordering between pending kernels and DMA/BAR1 copy */
            uint64_t t0 = g_prof.enabled ? monotonic_ns() : 0;
            myCudaStreamSynchronize();
            uint64_t t1 = g_prof.enabled ? monotonic_ns() : 0;
            if (h2h) {
                memmove(dst, src, count);
            } else {
                err = map_mycuda_err(myCudaMemcpy(dst, src, count, mk));
            }
            if (g_prof.enabled) {
                uint64_t t2 = monotonic_ns();
                int idx = h2h ? 0 :
                    (mk == myCudaMemcpyHostToDevice ? 1 :
                     (mk == myCudaMemcpyDeviceToHost ? 2 : 3));
                g_prof.memcpy_sync_calls++;
                g_prof.memcpy_sync_ns += (t1 - t0);
                g_prof.memcpy_calls[idx]++;
                g_prof.memcpy_bytes[idx] += (uint64_t)count;
                g_prof.memcpy_ns[idx] += (t2 - t1);
            }
        }
    }
    unlock_shim();
    return set_err(err);
}

cudaError_t CUDARTAPI cudaMemcpy(void *dst, const void *src, size_t count,
                                 enum cudaMemcpyKind kind)
{
    return cudaMemcpyAsync(dst, src, count, kind, NULL);
}

cudaError_t CUDARTAPI cudaMemcpy2DAsync(void *dst, size_t dpitch, const void *src, size_t spitch,
                                        size_t width, size_t height, enum cudaMemcpyKind kind,
                                        cudaStream_t stream)
{
    (void)stream;
    if (width == 0 || height == 0)
        return cudaSuccess;
    if (!dst || !src || dpitch < width || spitch < width)
        return set_err(cudaErrorInvalidValue);

    if (dpitch == width && spitch == width)
        return cudaMemcpyAsync(dst, src, width * height, kind, stream);

    lock_shim();
    cudaError_t err = ensure_gpu_init();
    if (err == cudaSuccess) {
        myCudaMemcpyKind_t mk = myCudaMemcpyHostToDevice;
        int h2h = 0;
        err = resolve_memcpy_kind(dst, src, kind, &mk, &h2h);
        if (err == cudaSuccess) {
            if (!h2h && mk == myCudaMemcpyDeviceToDevice) {
                uintptr_t da = (uintptr_t)dst;
                uintptr_t sa = (uintptr_t)src;
                uintptr_t da_end = da + (height - 1U) * dpitch + width;
                uintptr_t sa_end = sa + (height - 1U) * spitch + width;
                if (da_end <= sa || sa_end <= da) {
                    uint64_t t0 = g_prof.enabled ? monotonic_ns() : 0;
                    err = shim_launch_memcpy_d2d_2d_async(dst, dpitch, src, spitch,
                                                          width, height, stream);
                    if (g_prof.enabled) {
                        g_prof.memcpy2d_d2d_calls++;
                        g_prof.memcpy2d_rows += (uint64_t)height;
                        g_prof.memcpy2d_bytes += (uint64_t)width * (uint64_t)height;
                        g_prof.memcpy2d_ns += monotonic_ns() - t0;
                    }
                    unlock_shim();
                    return set_err(err);
                }
            }
            if (g_capturing) {
                struct CUgraphNode_st *n = graph_append_node(g_capture_graph);
                if (!n) {
                    err = cudaErrorMemoryAllocation;
                } else {
                    n->type = SHIM_GNODE_MEMCPY2D;
                    n->dst = dst;
                    n->src = src;
                    n->dpitch = dpitch;
                    n->spitch = spitch;
                    n->width = width;
                    n->height = height;
                    n->mk = mk;
                    n->h2h = h2h;
                }
                unlock_shim();
                return set_err(err);
            }
            uint64_t t0 = g_prof.enabled ? monotonic_ns() : 0;
            myCudaStreamSynchronize();
            uint64_t t1 = g_prof.enabled ? monotonic_ns() : 0;
            const uint8_t *sp = (const uint8_t *)src;
            uint8_t *dp = (uint8_t *)dst;
            for (size_t row = 0; row < height; row++) {
                if (h2h) {
                    memmove(dp + row * dpitch, sp + row * spitch, width);
                } else {
                    myCudaError_t me = myCudaMemcpy(dp + row * dpitch, sp + row * spitch, width, mk);
                    if (me != myCudaSuccess) {
                        err = map_mycuda_err(me);
                        break;
                    }
                }
            }
            if (g_prof.enabled) {
                uint64_t t2 = monotonic_ns();
                g_prof.memcpy2d_sync_calls++;
                g_prof.memcpy2d_rows += (uint64_t)height;
                g_prof.memcpy2d_bytes += (uint64_t)width * (uint64_t)height;
                g_prof.memcpy2d_sync_ns += (t1 - t0);
                g_prof.memcpy2d_ns += (t2 - t1);
            }
        }
    }
    unlock_shim();
    return set_err(err);
}

cudaError_t CUDARTAPI cudaMemcpyPeerAsync(void *dst, int dstDevice, const void *src, int srcDevice,
                                          size_t count, cudaStream_t stream)
{
    if (dstDevice != 0 || srcDevice != 0)
        return set_err(cudaErrorInvalidDevice);
    return cudaMemcpyAsync(dst, src, count, cudaMemcpyDeviceToDevice, stream);
}

cudaError_t CUDARTAPI cudaMemcpyToSymbol(const void *symbol, const void *src, size_t count,
                                         size_t offset, enum cudaMemcpyKind kind)
{
    if (count == 0)
        return cudaSuccess;
    if (!symbol || !src)
        return set_err(cudaErrorInvalidValue);
    if (kind != cudaMemcpyHostToDevice && kind != cudaMemcpyDeviceToDevice)
        return set_err(cudaErrorInvalidMemcpyDirection);

    lock_shim();
    cudaError_t err = ensure_gpu_init();
    if (err == cudaSuccess) {
        shim_var_t *v = find_var_by_ptr(symbol);
        if (!v) {
            err = cudaErrorInvalidSymbol;
        } else {
            myCudaPtr_t dst_va = 0;
            err = resolve_symbol_va(v, offset, &dst_va);
            if (err == cudaSuccess) {
                myCudaStreamSynchronize();
                myCudaMemcpyKind_t mk = (kind == cudaMemcpyDeviceToDevice)
                                            ? myCudaMemcpyDeviceToDevice
                                            : myCudaMemcpyHostToDevice;
                err = map_mycuda_err(myCudaMemcpy((void *)(uintptr_t)dst_va, src, count, mk));
            }
        }
    }
    unlock_shim();
    return set_err(err);
}

cudaError_t CUDARTAPI cudaMemcpyFromSymbol(void *dst, const void *symbol, size_t count,
                                           size_t offset, enum cudaMemcpyKind kind)
{
    if (count == 0)
        return cudaSuccess;
    if (!dst || !symbol)
        return set_err(cudaErrorInvalidValue);
    if (kind != cudaMemcpyDeviceToHost && kind != cudaMemcpyDeviceToDevice)
        return set_err(cudaErrorInvalidMemcpyDirection);

    lock_shim();
    cudaError_t err = ensure_gpu_init();
    if (err == cudaSuccess) {
        shim_var_t *v = find_var_by_ptr(symbol);
        if (!v) {
            err = cudaErrorInvalidSymbol;
        } else {
            myCudaPtr_t src_va = 0;
            err = resolve_symbol_va(v, offset, &src_va);
            if (err == cudaSuccess) {
                myCudaStreamSynchronize();
                myCudaMemcpyKind_t mk = (kind == cudaMemcpyDeviceToDevice)
                                            ? myCudaMemcpyDeviceToDevice
                                            : myCudaMemcpyDeviceToHost;
                err = map_mycuda_err(myCudaMemcpy(dst, (const void *)(uintptr_t)src_va, count, mk));
            }
        }
    }
    unlock_shim();
    return set_err(err);
}

cudaError_t CUDARTAPI cudaMemsetAsync(void *devPtr, int value, size_t count, cudaStream_t stream)
{
    (void)stream;
    if (count == 0)
        return cudaSuccess;
    if (!devPtr)
        return set_err(cudaErrorInvalidValue);

    lock_shim();
    cudaError_t err = ensure_gpu_init();
    if (err == cudaSuccess) {
        uint64_t t0 = g_prof.enabled ? monotonic_ns() : 0;
        err = shim_launch_memset_async(devPtr, value, count, stream);
        if (g_prof.enabled) {
            g_prof.memset_calls++;
            g_prof.memset_bytes += (uint64_t)count;
            g_prof.memset_ns += monotonic_ns() - t0;
        }
    }
    unlock_shim();
    return set_err(err);
}

cudaError_t CUDARTAPI cudaMemset(void *devPtr, int value, size_t count)
{
    return cudaMemsetAsync(devPtr, value, count, NULL);
}

/* =========================================================================
 * Streams & Events
 * ========================================================================= */

struct CUstream_st {
    uint32_t magic;
    unsigned int flags;
};

struct CUevent_st {
    uint32_t magic;
    unsigned int flags;
    int recorded;
    uint64_t ts_ns;
};

#define SHIM_STREAM_MAGIC 0x5354524DU
#define SHIM_EVENT_MAGIC  0x45564E54U

cudaError_t CUDARTAPI cudaStreamCreateWithFlags(cudaStream_t *pStream, unsigned int flags)
{
    if (!pStream)
        return set_err(cudaErrorInvalidValue);
    struct CUstream_st *s = malloc(sizeof(*s));
    if (!s)
        return set_err(cudaErrorMemoryAllocation);
    s->magic = SHIM_STREAM_MAGIC;
    s->flags = flags;
    *pStream = s;
    return cudaSuccess;
}

cudaError_t CUDARTAPI cudaStreamCreate(cudaStream_t *pStream)
{
    return cudaStreamCreateWithFlags(pStream, 0);
}

cudaError_t CUDARTAPI cudaStreamDestroy(cudaStream_t stream)
{
    if (stream && stream != cudaStreamLegacy && stream != cudaStreamPerThread &&
        stream->magic == SHIM_STREAM_MAGIC) {
        stream->magic = 0;
        free(stream);
    }
    return cudaSuccess;
}

cudaError_t CUDARTAPI cudaStreamSynchronize(cudaStream_t stream)
{
    (void)stream;
    lock_shim();
    cudaError_t err = ensure_gpu_init();
    if (err == cudaSuccess) {
        uint64_t t0 = g_prof.enabled ? monotonic_ns() : 0;
        err = map_mycuda_err(myCudaStreamSynchronize());
        if (g_prof.enabled) {
            g_prof.sync_calls++;
            g_prof.sync_ns += monotonic_ns() - t0;
        }
    }
    unlock_shim();
    return set_err(err);
}

cudaError_t CUDARTAPI cudaStreamWaitEvent(cudaStream_t stream, cudaEvent_t event, unsigned int flags)
{
    (void)stream; (void)event; (void)flags;
    /* All kernel/DMA operations currently serialize on the unified GR+CE channel */
    return cudaSuccess;
}

cudaError_t CUDARTAPI cudaEventCreateWithFlags(cudaEvent_t *event, unsigned int flags)
{
    if (!event)
        return set_err(cudaErrorInvalidValue);
    struct CUevent_st *e = calloc(1, sizeof(*e));
    if (!e)
        return set_err(cudaErrorMemoryAllocation);
    e->magic = SHIM_EVENT_MAGIC;
    e->flags = flags;
    *event = e;
    return cudaSuccess;
}

cudaError_t CUDARTAPI cudaEventCreate(cudaEvent_t *event)
{
    return cudaEventCreateWithFlags(event, 0);
}

cudaError_t CUDARTAPI cudaEventDestroy(cudaEvent_t event)
{
    if (event && event->magic == SHIM_EVENT_MAGIC) {
        event->magic = 0;
        free(event);
    }
    return cudaSuccess;
}

cudaError_t CUDARTAPI cudaEventRecord(cudaEvent_t event, cudaStream_t stream)
{
    (void)stream;
    if (!event || event->magic != SHIM_EVENT_MAGIC)
        return set_err(cudaErrorInvalidValue);

    lock_shim();
    cudaError_t err = ensure_gpu_init();
    if (err == cudaSuccess) {
        if (g_capturing) {
            event->ts_ns = 0;
            event->recorded = 1;
            unlock_shim();
            return set_err(cudaSuccess);
        }
        if (!(event->flags & cudaEventDisableTiming)) {
            uint64_t t0 = g_prof.enabled ? monotonic_ns() : 0;
            err = map_mycuda_err(myCudaStreamSynchronize());
            if (g_prof.enabled) {
                g_prof.ev_timed_calls++;
                g_prof.ev_timed_ns += monotonic_ns() - t0;
            }
            if (err == cudaSuccess)
                event->ts_ns = monotonic_ns();
        } else if (g_prof.enabled) {
            g_prof.ev_untimed_calls++;
        }
        if (err == cudaSuccess)
            event->recorded = 1;
    }
    unlock_shim();
    return set_err(err);
}

cudaError_t CUDARTAPI cudaEventSynchronize(cudaEvent_t event)
{
    if (!event || event->magic != SHIM_EVENT_MAGIC)
        return set_err(cudaErrorInvalidValue);

    lock_shim();
    cudaError_t err = ensure_gpu_init();
    if (err == cudaSuccess)
        err = map_mycuda_err(myCudaStreamSynchronize());
    unlock_shim();
    return set_err(err);
}

cudaError_t CUDARTAPI cudaEventQuery(cudaEvent_t event)
{
    if (!event || event->magic != SHIM_EVENT_MAGIC)
        return set_err(cudaErrorInvalidValue);
    return cudaSuccess;
}

cudaError_t CUDARTAPI cudaEventElapsedTime(float *ms, cudaEvent_t start, cudaEvent_t end)
{
    if (!ms || !start || !end ||
        start->magic != SHIM_EVENT_MAGIC || end->magic != SHIM_EVENT_MAGIC)
        return set_err(cudaErrorInvalidValue);
    if (!start->recorded || !end->recorded)
        return set_err(cudaErrorInvalidValue);
    int64_t diff = (int64_t)end->ts_ns - (int64_t)start->ts_ns;
    *ms = (float)((double)diff / 1000000.0);
    return cudaSuccess;
}

/* =========================================================================
 * Kernel Launch, Function Attributes & Occupancy
 * ========================================================================= */

static cudaError_t launch_common(const void *func, dim3 gridDim, dim3 blockDim,
                                 void **args, size_t sharedMem, cudaStream_t stream)
{
    (void)stream;
    if (!func)
        return set_err(cudaErrorInvalidDeviceFunction);
    if (gridDim.x == 0 || gridDim.y == 0 || gridDim.z == 0 ||
        blockDim.x == 0 || blockDim.y == 0 || blockDim.z == 0)
        return set_err(cudaErrorInvalidConfiguration);

    lock_shim();
    cudaError_t err = ensure_gpu_init();
    if (err == cudaSuccess) {
        shim_func_t *fn = find_func_by_ptr(func);
        if (!fn) {
            err = cudaErrorInvalidDeviceFunction;
        } else {
            err = ensure_func_loaded(fn);
            if (err == cudaSuccess) {
                uint32_t g[3] = { gridDim.x, gridDim.y, gridDim.z };
                uint32_t b[3] = { blockDim.x, blockDim.y, blockDim.z };
                if (g_capturing) {
                    struct CUgraphNode_st *n = graph_append_node(g_capture_graph);
                    if (!n) {
                        err = cudaErrorMemoryAllocation;
                    } else {
                        uint32_t cb_size = myCudaGetCbuf0Size(&fn->myfn);
                        uint8_t *dst_cb = n->cbuf0_inline;
                        if (cb_size > sizeof(n->cbuf0_inline)) {
                            dst_cb = malloc(cb_size);
                            if (!dst_cb) {
                                g_capture_graph->count--;
                                err = cudaErrorMemoryAllocation;
                            } else {
                                n->cbuf0_heap = dst_cb;
                            }
                        }
                        if (err == cudaSuccess) {
                            myCudaError_t pe = myCudaPackCbuf0Into(
                                &fn->myfn, g, b, (const void * const *)args,
                                fn->myfn.n_params, dst_cb, cb_size);
                            if (pe != myCudaSuccess) {
                                if (n->cbuf0_heap) {
                                    free(n->cbuf0_heap);
                                    n->cbuf0_heap = NULL;
                                }
                                g_capture_graph->count--;
                                err = map_mycuda_err(pe);
                            } else {
                                n->type = SHIM_GNODE_KERNEL;
                                n->fn = fn;
                                n->grid[0] = g[0];
                                n->grid[1] = g[1];
                                n->grid[2] = g[2];
                                n->block[0] = b[0];
                                n->block[1] = b[1];
                                n->block[2] = b[2];
                                n->shared_mem = (uint32_t)sharedMem;
                                n->cbuf0_size = cb_size;
                            }
                        }
                    }
                } else {
                    uint64_t t0 = g_prof.enabled ? monotonic_ns() : 0;
                    myCudaError_t me = myCudaLaunchKernelAsync(
                        &fn->myfn, g, b, (const void * const *)args,
                        fn->myfn.n_params, (uint32_t)sharedMem);
                    if (g_prof.enabled) {
                        fn->profile_calls++;
                        g_prof.launch_calls++;
                        g_prof.launch_ns += monotonic_ns() - t0;
                    }
                    err = map_mycuda_err(me);
                }
            }
        }
    }
    unlock_shim();
    return set_err(err);
}

/* nvcc ABI: rdi=func rsi=grid.xy edx=grid.z rcx=block.xy r8d=block.z r9=args
 * stack: sharedMem, stream */
cudaError_t CUDARTAPI cudaLaunchKernel(const void *func, unsigned long long gridXY,
                                       unsigned int gridZ, unsigned long long blockXY,
                                       unsigned int blockZ, void **args, size_t sharedMem,
                                       cudaStream_t stream)
{
    return launch_common(func, dim3_from_packed(gridXY, gridZ),
                         dim3_from_packed(blockXY, blockZ), args, sharedMem, stream);
}

cudaError_t CUDARTAPI __cudaLaunchKernel(cudaKernel_t kernel, unsigned long long gridXY,
                                         unsigned int gridZ, unsigned long long blockXY,
                                         unsigned int blockZ, void **args, size_t sharedMem,
                                         cudaStream_t stream)
{
    return launch_common((const void *)kernel, dim3_from_packed(gridXY, gridZ),
                         dim3_from_packed(blockXY, blockZ), args, sharedMem, stream);
}

cudaError_t CUDARTAPI __cudaLaunchKernel_ptsz(cudaKernel_t kernel, unsigned long long gridXY,
                                              unsigned int gridZ, unsigned long long blockXY,
                                              unsigned int blockZ, void **args, size_t sharedMem,
                                              cudaStream_t stream)
{
    return launch_common((const void *)kernel, dim3_from_packed(gridXY, gridZ),
                         dim3_from_packed(blockXY, blockZ), args, sharedMem, stream);
}

cudaError_t CUDARTAPI cudaLaunchKernelExC(const cudaLaunchConfig_t *config,
                                          const void *func, void **args)
{
    if (!config)
        return set_err(cudaErrorInvalidValue);
    return launch_common(func, config->gridDim, config->blockDim,
                         args, config->dynamicSmemBytes, config->stream);
}

cudaError_t CUDARTAPI cudaLaunchCooperativeKernel(const void *func, unsigned long long gridXY,
                                                  unsigned int gridZ, unsigned long long blockXY,
                                                  unsigned int blockZ, void **args, size_t sharedMem,
                                                  cudaStream_t stream)
{
    return launch_common(func, dim3_from_packed(gridXY, gridZ),
                         dim3_from_packed(blockXY, blockZ), args, sharedMem, stream);
}

cudaError_t CUDARTAPI cudaFuncGetAttributes(struct cudaFuncAttributes *attr, const void *func)
{
    if (!attr || !func)
        return set_err(cudaErrorInvalidValue);

    lock_shim();
    cudaError_t err = ensure_gpu_init();
    shim_func_t *fn = (err == cudaSuccess) ? find_func_by_ptr(func) : NULL;
    if (err == cudaSuccess && !fn)
        err = cudaErrorInvalidDeviceFunction;
    if (err == cudaSuccess)
        err = ensure_func_loaded(fn);
    if (err == cudaSuccess) {
        size_t const_tot = fn->myfn.cbuf0_size;
        for (uint32_t b = 1; b < MYCUDA_MAX_CBUFS; b++)
            const_tot += fn->myfn.cbuf_size[b];
        memset(attr, 0, sizeof(*attr));
        attr->sharedSizeBytes = fn->myfn.shared_size;
        attr->constSizeBytes = const_tot;
        attr->localSizeBytes = fn->myfn.local_size;
        attr->maxThreadsPerBlock = (int)fn->myfn.max_threads;
        attr->numRegs = (int)fn->myfn.reg_count;
        attr->ptxVersion = 75;
        attr->binaryVersion = 75;
        attr->cacheModeCA = 0;
        attr->maxDynamicSharedSizeBytes = fn->max_dyn_smem;
        attr->preferredShmemCarveout = -1;
    }
    unlock_shim();
    return set_err(err);
}

cudaError_t CUDARTAPI cudaFuncSetAttribute(const void *func, enum cudaFuncAttribute attr, int value)
{
    if (!func)
        return set_err(cudaErrorInvalidDeviceFunction);

    lock_shim();
    cudaError_t err = ensure_gpu_init();
    shim_func_t *fn = (err == cudaSuccess) ? find_func_by_ptr(func) : NULL;
    if (err == cudaSuccess && !fn)
        err = cudaErrorInvalidDeviceFunction;
    if (err == cudaSuccess) {
        if (attr == cudaFuncAttributeMaxDynamicSharedMemorySize) {
            err = ensure_func_loaded(fn);
            if (err == cudaSuccess) {
                if (value < 0) {
                    err = cudaErrorInvalidValue;
                } else {
                    uint64_t raw_total = (uint64_t)fn->myfn.shared_size + (uint64_t)value;
                    uint64_t aligned_total = (raw_total + 255ULL) & ~255ULL;
                    if (aligned_total > 65536ULL)
                        err = cudaErrorInvalidValue;
                    else
                        fn->max_dyn_smem = value;
                }
            }
        }
    }
    unlock_shim();
    return set_err(err);
}

cudaError_t CUDARTAPI cudaOccupancyMaxActiveBlocksPerMultiprocessorWithFlags(
    int *numBlocks, const void *func, int blockSize, size_t dynamicSMemSize, unsigned int flags)
{
    (void)flags;
    if (!numBlocks || !func || blockSize <= 0 || blockSize > 1024)
        return set_err(cudaErrorInvalidValue);

    lock_shim();
    cudaError_t err = ensure_gpu_init();
    shim_func_t *fn = (err == cudaSuccess) ? find_func_by_ptr(func) : NULL;
    if (err == cudaSuccess && !fn)
        err = cudaErrorInvalidDeviceFunction;
    if (err == cudaSuccess)
        err = ensure_func_loaded(fn);
    if (err == cudaSuccess) {
        int warps_per_blk = (blockSize + 31) / 32;
        int by_warps = 32 / warps_per_blk;
        int by_blocks = 16;
        int regs = (int)fn->myfn.reg_count;
        int by_regs = by_blocks;
        if (regs > 0) {
            int regs_per_warp = ((regs * 32 + 255) / 256) * 256;
            int regs_per_blk = regs_per_warp * warps_per_blk;
            by_regs = (regs_per_blk > 0) ? (65536 / regs_per_blk) : 0;
        }
        size_t tot_smem = fn->myfn.shared_size + dynamicSMemSize;
        int by_smem = by_blocks;
        if (tot_smem > 65536)
            by_smem = 0;
        else if (tot_smem > 0)
            by_smem = (int)(65536 / tot_smem);

        int res = by_warps;
        if (by_blocks < res) res = by_blocks;
        if (by_regs < res) res = by_regs;
        if (by_smem < res) res = by_smem;
        if (res < 0) res = 0;
        *numBlocks = res;
    }
    unlock_shim();
    return set_err(err);
}

cudaError_t CUDARTAPI cudaOccupancyMaxActiveBlocksPerMultiprocessor(
    int *numBlocks, const void *func, int blockSize, size_t dynamicSMemSize)
{
    return cudaOccupancyMaxActiveBlocksPerMultiprocessorWithFlags(
        numBlocks, func, blockSize, dynamicSMemSize, 0);
}

/* =========================================================================
 * Lightweight CUDA Graph Capture & Reusable VRAM-cbuf0 Replay
 * ========================================================================= */

static size_t graph_total_cbuf_bytes(const struct CUgraph_st *g)
{
    size_t total = 0;
    for (size_t i = 0; i < g->count; i++) {
        if (g->nodes[i].type == SHIM_GNODE_KERNEL)
            total += ((size_t)g->nodes[i].cbuf0_size + 255U) & ~255U;
    }
    return total;
}

static cudaError_t graph_populate_exec(struct CUgraphExec_st *exec,
                                       const struct CUgraph_st *g)
{
    size_t total_cb = graph_total_cbuf_bytes(g);
    uint8_t *host_cb = NULL;
    size_t off = 0;

    if (total_cb > 0) {
        host_cb = malloc(total_cb);
        if (!host_cb)
            return cudaErrorMemoryAllocation;
    }

    for (size_t i = 0; i < g->count; i++) {
        const struct CUgraphNode_st *src = &g->nodes[i];
        struct shim_exec_node *dst = &exec->nodes[i];
        memset(dst, 0, sizeof(*dst));
        dst->type = src->type;

        if (src->type == SHIM_GNODE_KERNEL) {
            uint32_t aligned_sz = (src->cbuf0_size + 255U) & ~255U;
            const uint8_t *cb_src = src->cbuf0_heap ? src->cbuf0_heap : src->cbuf0_inline;
            memcpy(host_cb + off, cb_src, src->cbuf0_size);
            if (aligned_sz > src->cbuf0_size)
                memset(host_cb + off + src->cbuf0_size, 0, aligned_sz - src->cbuf0_size);

            dst->fn = src->fn;
            myCudaBuildQmd(dst->qmd, &src->fn->myfn, src->grid, src->block,
                           exec->cbuf_vram + off, aligned_sz, 0ULL,
                           src->shared_mem);
            myCudaError_t ve = myCudaValidateSmem(&src->fn->myfn, src->grid,
                                                  src->block, src->shared_mem,
                                                  dst->qmd);
            if (ve != myCudaSuccess) {
                free(host_cb);
                return map_mycuda_err(ve);
            }
            /* Immutable VRAM-resident Graph cbuf0: skip per-launch CBUF invalidate */
            dst->qmd[1074U / 32U] &= ~(1U << (1074U % 32U));
            off += aligned_sz;
        } else {
            dst->dst = src->dst;
            dst->src = src->src;
            dst->count = src->count;
            dst->dpitch = src->dpitch;
            dst->spitch = src->spitch;
            dst->width = src->width;
            dst->height = src->height;
            dst->mk = src->mk;
            dst->h2h = src->h2h;
        }
    }

    cudaError_t err = cudaSuccess;
    if (total_cb > 0) {
        err = map_mycuda_err(myCudaMemcpy((void *)(uintptr_t)exec->cbuf_vram,
                                          host_cb, total_cb,
                                          myCudaMemcpyHostToDevice));
        free(host_cb);
    }
    return err;
}

cudaError_t CUDARTAPI cudaStreamIsCapturing(cudaStream_t stream,
                                            enum cudaStreamCaptureStatus *pCaptureStatus)
{
    (void)stream;
    if (!pCaptureStatus)
        return set_err(cudaErrorInvalidValue);
    lock_shim();
    *pCaptureStatus = g_capturing ? cudaStreamCaptureStatusActive
                                  : cudaStreamCaptureStatusNone;
    unlock_shim();
    return cudaSuccess;
}

cudaError_t CUDARTAPI cudaStreamBeginCapture(cudaStream_t stream, enum cudaStreamCaptureMode mode)
{
    (void)stream;
    (void)mode;
    lock_shim();
    cudaError_t err = ensure_gpu_init();
    if (err == cudaSuccess) {
        if (g_capturing) {
            err = cudaErrorStreamCaptureInvalidated;
        } else {
            struct CUgraph_st *g = calloc(1, sizeof(*g));
            if (!g) {
                err = cudaErrorMemoryAllocation;
            } else {
                g->magic = SHIM_GRAPH_MAGIC;
                g_capture_graph = g;
                g_capturing = 1;
            }
        }
    }
    unlock_shim();
    return set_err(err);
}

cudaError_t CUDARTAPI cudaStreamEndCapture(cudaStream_t stream, cudaGraph_t *pGraph)
{
    (void)stream;
    if (!pGraph)
        return set_err(cudaErrorInvalidValue);
    lock_shim();
    if (!g_capturing || !g_capture_graph) {
        *pGraph = NULL;
        unlock_shim();
        return set_err(cudaErrorStreamCaptureImplicit);
    }
    *pGraph = g_capture_graph;
    g_capture_graph = NULL;
    g_capturing = 0;
    unlock_shim();
    return set_err(cudaSuccess);
}

cudaError_t CUDARTAPI cudaGraphInstantiate(cudaGraphExec_t *pGraphExec, cudaGraph_t graph,
                                           unsigned long long flags)
{
    (void)flags;
    if (!pGraphExec || !graph || graph->magic != SHIM_GRAPH_MAGIC)
        return set_err(cudaErrorInvalidValue);

    lock_shim();
    cudaError_t err = ensure_gpu_init();
    if (err == cudaSuccess) {
        struct CUgraphExec_st *exec = calloc(1, sizeof(*exec));
        if (!exec) {
            err = cudaErrorMemoryAllocation;
        } else {
            exec->magic = SHIM_GRAPHEXEC_MAGIC;
            exec->count = graph->count;
            if (graph->count > 0) {
                exec->nodes = calloc(graph->count, sizeof(*exec->nodes));
                if (!exec->nodes)
                    err = cudaErrorMemoryAllocation;
            }
            if (err == cudaSuccess) {
                size_t total_cb = graph_total_cbuf_bytes(graph);
                if (total_cb > 0) {
                    myCudaError_t me = myCudaMalloc(&exec->cbuf_vram, total_cb);
                    if (me != myCudaSuccess)
                        err = map_mycuda_err(me);
                    else
                        exec->cbuf_vram_size = total_cb;
                }
            }
            if (err == cudaSuccess)
                err = graph_populate_exec(exec, graph);

            if (err == cudaSuccess) {
                *pGraphExec = exec;
                if (g_prof.enabled)
                    g_prof.graph_instantiates++;
            } else {
                if (exec->cbuf_vram)
                    (void)myCudaFree(exec->cbuf_vram);
                free(exec->nodes);
                exec->magic = 0;
                free(exec);
                *pGraphExec = NULL;
            }
        }
    }
    unlock_shim();
    return set_err(err);
}

cudaError_t CUDARTAPI cudaGraphLaunch(cudaGraphExec_t graphExec, cudaStream_t stream)
{
    (void)stream;
    if (!graphExec || graphExec->magic != SHIM_GRAPHEXEC_MAGIC)
        return set_err(cudaErrorInvalidValue);

    lock_shim();
    if (g_capturing) {
        unlock_shim();
        return set_err(cudaErrorStreamCaptureUnsupported);
    }
    cudaError_t err = ensure_gpu_init();
    if (err == cudaSuccess) {
        uint64_t t0 = g_prof.enabled ? monotonic_ns() : 0;
        for (size_t i = 0; i < graphExec->count; i++) {
            const struct shim_exec_node *n = &graphExec->nodes[i];
            if (n->type == SHIM_GNODE_KERNEL) {
                myCudaError_t me = myCudaEnqueuePrebuiltQmd(n->qmd);
                if (me != myCudaSuccess) {
                    err = map_mycuda_err(me);
                    break;
                }
                if (g_prof.enabled && n->fn)
                    n->fn->profile_calls++;
            } else if (n->type == SHIM_GNODE_MEMCPY) {
                (void)myCudaStreamSynchronize();
                if (n->h2h) {
                    memmove(n->dst, n->src, n->count);
                } else {
                    myCudaError_t me = myCudaMemcpy(n->dst, n->src, n->count, n->mk);
                    if (me != myCudaSuccess) {
                        err = map_mycuda_err(me);
                        break;
                    }
                }
            } else if (n->type == SHIM_GNODE_MEMCPY2D) {
                (void)myCudaStreamSynchronize();
                const uint8_t *sp = (const uint8_t *)n->src;
                uint8_t *dp = (uint8_t *)n->dst;
                for (size_t row = 0; row < n->height; row++) {
                    if (n->h2h) {
                        memmove(dp + row * n->dpitch, sp + row * n->spitch, n->width);
                    } else {
                        myCudaError_t me = myCudaMemcpy(dp + row * n->dpitch,
                                                        sp + row * n->spitch,
                                                        n->width, n->mk);
                        if (me != myCudaSuccess) {
                            err = map_mycuda_err(me);
                            break;
                        }
                    }
                }
                if (err != cudaSuccess)
                    break;
            }
        }
        /* Coalesce consecutive cudaGraphLaunch() chunks into full 1024-QMD batches */
        if (g_prof.enabled) {
            g_prof.graph_launches++;
            g_prof.graph_nodes += (uint64_t)graphExec->count;
            g_prof.graph_launch_ns += monotonic_ns() - t0;
        }
    }
    unlock_shim();
    return set_err(err);
}

cudaError_t CUDARTAPI cudaGraphExecUpdate(cudaGraphExec_t hGraphExec, cudaGraph_t hGraph,
                                          cudaGraphExecUpdateResultInfo *resultInfo)
{
    if (resultInfo) {
        memset(resultInfo, 0, sizeof(*resultInfo));
        resultInfo->result = cudaGraphExecUpdateError;
    }
    if (!hGraphExec || hGraphExec->magic != SHIM_GRAPHEXEC_MAGIC ||
        !hGraph || hGraph->magic != SHIM_GRAPH_MAGIC)
        return set_err(cudaErrorInvalidValue);

    lock_shim();
    int match = (hGraph->count == hGraphExec->count);
    for (size_t i = 0; match && i < hGraph->count; i++) {
        if (hGraph->nodes[i].type != hGraphExec->nodes[i].type)
            match = 0;
    }
    size_t total_cb = graph_total_cbuf_bytes(hGraph);
    if (!match || total_cb > hGraphExec->cbuf_vram_size) {
        if (resultInfo) {
            resultInfo->result = cudaGraphExecUpdateErrorTopologyChanged;
            resultInfo->errorNode = NULL;
        }
        unlock_shim();
        return set_err(cudaErrorGraphExecUpdateFailure);
    }

    (void)myCudaStreamSynchronize();
    cudaError_t err = graph_populate_exec(hGraphExec, hGraph);
    if (err == cudaSuccess) {
        if (resultInfo)
            resultInfo->result = cudaGraphExecUpdateSuccess;
        if (g_prof.enabled)
            g_prof.graph_updates++;
    }
    unlock_shim();
    return set_err(err);
}

cudaError_t CUDARTAPI cudaGraphGetNodes(cudaGraph_t graph, cudaGraphNode_t *nodes, size_t *numNodes)
{
    if (!graph || graph->magic != SHIM_GRAPH_MAGIC || !numNodes)
        return set_err(cudaErrorInvalidValue);

    lock_shim();
    if (!nodes) {
        *numNodes = graph->count;
    } else {
        size_t n = (*numNodes < graph->count) ? *numNodes : graph->count;
        for (size_t i = 0; i < n; i++)
            nodes[i] = &graph->nodes[i];
        *numNodes = n;
    }
    unlock_shim();
    return cudaSuccess;
}

cudaError_t CUDARTAPI cudaGraphNodeGetType(cudaGraphNode_t node, enum cudaGraphNodeType *pType)
{
    if (!node || node->magic != SHIM_GNODE_MAGIC || !pType)
        return set_err(cudaErrorInvalidValue);
    *pType = (node->type == SHIM_GNODE_KERNEL) ? cudaGraphNodeTypeKernel
                                               : cudaGraphNodeTypeMemcpy;
    return cudaSuccess;
}

cudaError_t CUDARTAPI cudaGraphKernelNodeGetAttribute(cudaGraphNode_t hNode,
                                                      cudaKernelNodeAttrID attr,
                                                      cudaKernelNodeAttrValue *value_out)
{
    (void)attr;
    if (!hNode || hNode->magic != SHIM_GNODE_MAGIC || !value_out)
        return set_err(cudaErrorInvalidValue);
    memset(value_out, 0, sizeof(*value_out));
    return cudaSuccess;
}

cudaError_t CUDARTAPI cudaGraphExecDestroy(cudaGraphExec_t graphExec)
{
    if (!graphExec || graphExec->magic != SHIM_GRAPHEXEC_MAGIC)
        return cudaSuccess;

    lock_shim();
    if (g_gpu_inited) {
        (void)myCudaStreamSynchronize();
        if (graphExec->cbuf_vram)
            (void)myCudaFree(graphExec->cbuf_vram);
    }
    free(graphExec->nodes);
    graphExec->magic = 0;
    free(graphExec);
    unlock_shim();
    return cudaSuccess;
}

cudaError_t CUDARTAPI cudaGraphDestroy(cudaGraph_t graph)
{
    if (!graph || graph->magic != SHIM_GRAPH_MAGIC)
        return cudaSuccess;

    lock_shim();
    for (size_t i = 0; i < graph->count; i++) {
        free(graph->nodes[i].cbuf0_heap);
        graph->nodes[i].magic = 0;
    }
    free(graph->nodes);
    graph->magic = 0;
    free(graph);
    unlock_shim();
    return cudaSuccess;
}
