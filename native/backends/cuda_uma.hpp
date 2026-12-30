// Unified-Memory CUDA backend scaffold for NVIDIA DGX Spark / Grace Hopper.
// Targets hardware-coherent unified memory ONLY (no discrete PCIe staging).
//
// Zero-copy NVMe -> GPU path:
//   1. Allocate page-aligned host-pinned / managed slab via cudaMallocManaged
//      (or posix_memalign + cudaHostRegister(..., cudaHostRegisterMapped)).
//   2. Linux io_uring / pread(O_DIRECT / POSIX_FADV_DONTNEED) lands pages
//      directly into the slab (reusing native/mflashkv_io_linux.cpp).
//   3. Metal BC5_RGSnorm equivalent: bind 4-bit KV slab to cudaTextureObject_t
//      with cudaCreateChannelDescBC5() for fixed-function TMU dequantization.
#pragma once

#include <cstddef>
#include <cstdint>

#if defined(__CUDACC__) || defined(MFLASHKV_ENABLE_CUDA)
#include <cuda_runtime.h>
#endif

namespace mflashkv::cuda_uma {

struct UMAPagePool {
    void* ptr = nullptr;
    size_t total_bytes = 0;
    bool coherent_uma = false;
};

inline bool probe_unified_memory(int device_id = 0) {
#if defined(__CUDACC__) || defined(MFLASHKV_ENABLE_CUDA)
    int managed = 0;
    int concurrent = 0;
    int pageable = 0;
    if (cudaDeviceGetAttribute(&managed, cudaDevAttrManagedMemory, device_id) != cudaSuccess) return false;
    if (cudaDeviceGetAttribute(&concurrent, cudaDevAttrConcurrentManagedAccess, device_id) != cudaSuccess) return false;
    cudaDeviceGetAttribute(&pageable, cudaDevAttrPageableMemoryAccess, device_id);
    return (managed != 0) && (concurrent != 0 || pageable != 0);
#else
    (void)device_id;
    return false;
#endif
}

inline int alloc_uma_pool(UMAPagePool* out, size_t total_bytes) {
    if (!out || total_bytes == 0) return -1;
#if defined(__CUDACC__) || defined(MFLASHKV_ENABLE_CUDA)
    void* p = nullptr;
    cudaError_t err = cudaMallocManaged(&p, total_bytes, cudaMemAttachGlobal);
    if (err != cudaSuccess || !p) return -2;
    out->ptr = p;
    out->total_bytes = total_bytes;
    out->coherent_uma = probe_unified_memory(0);
    return 0;
#else
    (void)total_bytes;
    out->ptr = nullptr;
    out->total_bytes = 0;
    out->coherent_uma = false;
    return -99; // built without -DMFLASHKV_ENABLE_CUDA
#endif
}

inline void free_uma_pool(UMAPagePool* pool) {
    if (!pool || !pool->ptr) return;
#if defined(__CUDACC__) || defined(MFLASHKV_ENABLE_CUDA)
    cudaFree(pool->ptr);
#endif
    pool->ptr = nullptr;
    pool->total_bytes = 0;
}

} // namespace mflashkv::cuda_uma
