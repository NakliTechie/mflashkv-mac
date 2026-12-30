# Unified-Memory Ports (CUDA & ROCm)

`mlx-nvme` targets **hardware-coherent unified-memory machines only** for non-Mac ports, skipping discrete PCIe multi-GPU staging:

| Target Hardware | Backend | Zero-Copy NVMe → GPU Path | Hardware 4-bit KV TMU Equivalent |
|---|---|---|---|
| **Apple Silicon** (M1–M4) | Metal (`native/mflashkv_io.mm`) | `pread(F_NOCACHE)` → `MTLBuffer(storageModeShared)` | `MTLPixelFormatBC5_RGSnorm` (`bc5_tmu_sdpa_splitk`) |
| **NVIDIA DGX Spark / Grace Hopper** | CUDA (`native/backends/cuda_uma.hpp`) | `io_uring`/`pread` → `cudaMallocManaged` / `cudaHostRegisterMapped` | `cudaTextureObject_t` (`cudaCreateChannelDescBC5`) |
| **AMD Strix Halo (128 GB)** | ROCm/HIP (`native/backends/rocm_uma.hpp`) | `io_uring`/`pread` → `hipHostMalloc(..., hipHostMallocMapped \| hipHostMallocCoherent)` | `hipTextureObject_t` / Vulkan `VK_FORMAT_BC5_SNORM_BLOCK` |

## Shared Linux I/O Engine

Both CUDA and ROCm backends reuse the already-verified Linux scheduler in `native/mflashkv_io_linux.cpp` (live-verified on DGX Spark at `1,070 MiB/s` at `QD=4` with zero-dependency FIPS-197 AES-256-CTR in `native/mflashkv_aes256_ctr.hpp`).

## Build

```bash
# Portable Linux POSIX + AES-256-CTR (no GPU SDK required)
bash native/build_linux.sh --backend posix [--uring]

# NVIDIA DGX Spark / Grace Hopper (CUDA Unified Memory)
bash native/build_linux.sh --backend cuda [--uring]

# AMD Strix Halo 128 GB (ROCm/HIP Unified Memory)
bash native/build_linux.sh --backend rocm [--uring]
```

## Status

- **POSIX + FIPS-197 AES-256-CTR:** Live-verified on DGX Spark (`1,070 MiB/s`, `QD=4`).
- **CUDA UMA (`native/backends/cuda_uma.hpp`):** Header & build scaffold ready; next step is compiling with `--backend cuda` on DGX Spark and wiring `cudaMallocManaged` slot allocation into `mflashkv_io_linux.cpp` + `mlx[cuda]`.
- **ROCm/HIP UMA (`native/backends/rocm_uma.hpp`):** Header & build scaffold ready; hardware verification pending Strix Halo access.
