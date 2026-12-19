#include <cuda_runtime.h>
#include <stddef.h>
#include <stdint.h>

__global__ void shim_memset_kernel(uint8_t *dst, uint32_t val_byte, size_t n)
{
    if (n <= 64U) {
        size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
        if (i < n)
            dst[i] = (uint8_t)val_byte;
        return;
    }

    size_t head = (16U - ((uintptr_t)dst & 15U)) & 15U;
    size_t rem = n - head;
    size_t n_vec = rem >> 4;
    size_t tail_off = head + (n_vec << 4);

    if (blockIdx.x == 0U && threadIdx.x == 0U) {
        for (size_t i = 0; i < head; i++)
            dst[i] = (uint8_t)val_byte;
        for (size_t i = tail_off; i < n; i++)
            dst[i] = (uint8_t)val_byte;
    }

    uint32_t b = val_byte & 0xffU;
    uint32_t w32 = b * 0x01010101U;
    uint4 w128 = make_uint4(w32, w32, w32, w32);
    uint4 *vd = (uint4 *)(dst + head);
    size_t step = (size_t)gridDim.x * blockDim.x;
    for (size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x; idx < n_vec; idx += step)
        vd[idx] = w128;
}

__global__ void shim_memcpy_d2d_kernel(uint8_t *dst, const uint8_t *src, size_t n)
{
    if (n <= 64U) {
        size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
        if (i < n)
            dst[i] = src[i];
        return;
    }

    uintptr_t diff = (uintptr_t)dst ^ (uintptr_t)src;
    size_t step = (size_t)gridDim.x * blockDim.x;
    size_t tid = (size_t)blockIdx.x * blockDim.x + threadIdx.x;

    if ((diff & 15U) == 0U) {
        size_t head = (16U - ((uintptr_t)dst & 15U)) & 15U;
        size_t rem = n - head;
        size_t n_vec = rem >> 4;
        size_t tail_off = head + (n_vec << 4);

        if (blockIdx.x == 0U && threadIdx.x == 0U) {
            for (size_t i = 0; i < head; i++)
                dst[i] = src[i];
            for (size_t i = tail_off; i < n; i++)
                dst[i] = src[i];
        }

        uint4 *vd = (uint4 *)(dst + head);
        const uint4 *vs = (const uint4 *)(src + head);
        for (size_t idx = tid; idx < n_vec; idx += step)
            vd[idx] = vs[idx];
    } else if ((diff & 3U) == 0U) {
        size_t head = (4U - ((uintptr_t)dst & 3U)) & 3U;
        size_t rem = n - head;
        size_t n_vec = rem >> 2;
        size_t tail_off = head + (n_vec << 2);

        if (blockIdx.x == 0U && threadIdx.x == 0U) {
            for (size_t i = 0; i < head; i++)
                dst[i] = src[i];
            for (size_t i = tail_off; i < n; i++)
                dst[i] = src[i];
        }

        uint32_t *vd = (uint32_t *)(dst + head);
        const uint32_t *vs = (const uint32_t *)(src + head);
        for (size_t idx = tid; idx < n_vec; idx += step)
            vd[idx] = vs[idx];
    } else {
        for (size_t idx = tid; idx < n; idx += step)
            dst[idx] = src[idx];
    }
}

extern "C" cudaError_t shim_launch_memset_async(void *dst, int value,
                                                size_t count, cudaStream_t stream)
{
    if (count == 0U)
        return cudaSuccess;
    if (count <= 64U) {
        shim_memset_kernel<<<1, 64, 0, stream>>>((uint8_t *)dst,
                                                  (uint32_t)(value & 0xff),
                                                  count);
        return cudaGetLastError();
    }
    size_t work = count >> 4;
    size_t blocks = (work + 255U) / 256U;
    if (blocks == 0U)
        blocks = 1U;
    if (blocks > 4096U)
        blocks = 4096U;
    shim_memset_kernel<<<(unsigned)blocks, 256, 0, stream>>>(
        (uint8_t *)dst, (uint32_t)(value & 0xff), count);
    return cudaGetLastError();
}

extern "C" cudaError_t shim_launch_memcpy_d2d_async(void *dst, const void *src,
                                                    size_t count, cudaStream_t stream)
{
    if (count == 0U || dst == src)
        return cudaSuccess;
    if (count <= 64U) {
        shim_memcpy_d2d_kernel<<<1, 64, 0, stream>>>((uint8_t *)dst,
                                                      (const uint8_t *)src,
                                                      count);
        return cudaGetLastError();
    }
    uintptr_t diff = (uintptr_t)dst ^ (uintptr_t)src;
    size_t work = ((diff & 15U) == 0U) ? (count >> 4) :
                  (((diff & 3U) == 0U) ? (count >> 2) : count);
    size_t blocks = (work + 255U) / 256U;
    if (blocks == 0U)
        blocks = 1U;
    if (blocks > 4096U)
        blocks = 4096U;
    shim_memcpy_d2d_kernel<<<(unsigned)blocks, 256, 0, stream>>>(
        (uint8_t *)dst, (const uint8_t *)src, count);
    return cudaGetLastError();
}

template <typename T>
__global__ void shim_memcpy_d2d_2d_kernel(uint8_t *dst, size_t dpitch,
                                          const uint8_t *src, size_t spitch,
                                          size_t row_elems, size_t total)
{
    size_t tid = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t step = (size_t)gridDim.x * blockDim.x;

    for (size_t idx = tid; idx < total; idx += step) {
        size_t r = idx / row_elems;
        size_t c = idx - r * row_elems;
        ((T *)(dst + r * dpitch))[c] = ((const T *)(src + r * spitch))[c];
    }
}

extern "C" cudaError_t shim_launch_memcpy_d2d_2d_async(void *dst, size_t dpitch,
                                                        const void *src, size_t spitch,
                                                        size_t width, size_t height,
                                                        cudaStream_t stream)
{
    if (width == 0U || height == 0U)
        return cudaSuccess;

    uintptr_t bits = (uintptr_t)dst | (uintptr_t)src |
                     (uintptr_t)dpitch | (uintptr_t)spitch | (uintptr_t)width;
    if ((bits & 15U) == 0U) {
        size_t row_elems = width >> 4;
        size_t total = row_elems * height;
        size_t blocks = (total + 255U) / 256U;
        if (blocks == 0U) blocks = 1U;
        if (blocks > 4096U) blocks = 4096U;
        shim_memcpy_d2d_2d_kernel<uint4><<<(unsigned)blocks, 256, 0, stream>>>(
            (uint8_t *)dst, dpitch, (const uint8_t *)src, spitch, row_elems, total);
    } else if ((bits & 3U) == 0U) {
        size_t row_elems = width >> 2;
        size_t total = row_elems * height;
        size_t blocks = (total + 255U) / 256U;
        if (blocks == 0U) blocks = 1U;
        if (blocks > 4096U) blocks = 4096U;
        shim_memcpy_d2d_2d_kernel<uint32_t><<<(unsigned)blocks, 256, 0, stream>>>(
            (uint8_t *)dst, dpitch, (const uint8_t *)src, spitch, row_elems, total);
    } else {
        size_t total = width * height;
        unsigned threads = (total <= 64U) ? 64U : 256U;
        size_t blocks = (total + threads - 1U) / threads;
        if (blocks == 0U) blocks = 1U;
        if (blocks > 4096U) blocks = 4096U;
        shim_memcpy_d2d_2d_kernel<uint8_t><<<(unsigned)blocks, threads, 0, stream>>>(
            (uint8_t *)dst, dpitch, (const uint8_t *)src, spitch, width, total);
    }
    return cudaGetLastError();
}
