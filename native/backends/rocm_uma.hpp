// Unified-Memory ROCm/HIP backend scaffold for AMD Strix Halo (128 GB UMA).
// Targets hardware-coherent APU unified memory ONLY (no discrete PCIe staging).
//
// Zero-copy NVMe -> GPU path:
//   1. Allocate page-aligned coherent mapped slab via hipHostMalloc(..., hipHostMallocMapped | hipHostMallocCoherent).
//   2. Linux io_uring / pread(O_DIRECT / POSIX_FADV_DONTNEED) lands pages
//      directly into the slab (reusing native/mflashkv_io_linux.cpp).
//   3. Metal BC5_RGSnorm equivalent: bind 4-bit KV slab to hipTextureObject_t
//      (or Vulkan VK_FORMAT_BC5_SNORM_BLOCK) for hardware TMU dequantization.
#pragma once

#include <cstddef>
#include <cstdint>

#if defined(__HIPCC__) || defined(MFLASHKV_ENABLE_ROCM)
#include <hip/hip_runtime.h>
#endif

namespace mflashkv::rocm_uma {

struct UMAPagePool {
    void* ptr = nullptr;
    void* dev_ptr = nullptr;
    size_t total_bytes = 0;
    bool coherent_uma = false;
};

inline bool probe_unified_memory(int device_id = 0) {
#if defined(__HIPCC__) || defined(MFLASHKV_ENABLE_ROCM)
    hipDeviceProp_t props{};
    if (hipGetDeviceProperties(&props, device_id) != hipSuccess) return false;
    return (props.integrated != 0) || (props.managedMemory != 0);
#else
    (void)device_id;
    return false;
#endif
}

inline int alloc_uma_pool(UMAPagePool* out, size_t total_bytes) {
    if (!out || total_bytes == 0) return -1;
#if defined(__HIPCC__) || defined(MFLASHKV_ENABLE_ROCM)
    void* p = nullptr;
    hipError_t err = hipHostMalloc(&p, total_bytes, hipHostMallocMapped | hipHostMallocCoherent);
    if (err != hipSuccess || !p) return -2;
    void* dp = nullptr;
    if (hipHostGetDevicePointer(&dp, p, 0) != hipSuccess) {
        hipHostFree(p);
        return -3;
    }
    out->ptr = p;
    out->dev_ptr = dp;
    out->total_bytes = total_bytes;
    out->coherent_uma = probe_unified_memory(0);
    return 0;
#else
    (void)total_bytes;
    out->ptr = nullptr;
    out->dev_ptr = nullptr;
    out->total_bytes = 0;
    out->coherent_uma = false;
    return -99; // built without -DMFLASHKV_ENABLE_ROCM
#endif
}

inline void free_uma_pool(UMAPagePool* pool) {
    if (!pool || !pool->ptr) return;
#if defined(__HIPCC__) || defined(MFLASHKV_ENABLE_ROCM)
    hipHostFree(pool->ptr);
#endif
    pool->ptr = nullptr;
    pool->dev_ptr = nullptr;
    pool->total_bytes = 0;
}

} // namespace mflashkv::rocm_uma
