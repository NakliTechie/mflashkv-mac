// native/mflashkv_io.h
// C ABI for mflashkv-mac L0/L1/L2 engine:
//   L0: 4 KiB-aligned APFS KV page store (F_NOCACHE) + 128 B/page in-RAM block index
//   L1: Priority async pread(F_NOCACHE) scheduler (High: 4 KiB KV/PLE, Normal: MoE experts)
//   L2: Shared LRU KV page pool (page-aligned, zero-copy into MLX / Metal)

#pragma once

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct MFlashKVEngine MFlashKVEngine;

typedef struct MFlashKVConfig {
    const char* kv_store_path;     // Path to 4 KiB-aligned KV backing file (created/truncated if new)
    uint32_t num_kv_layers;        // Full-attention layers (10 for Qwen4-35B-A3B)
    uint32_t page_bytes;           // 4096 (4 tokens x 2 KV x 2 heads x 256 dim x FP8)
    uint32_t cache_capacity_pages; // Total LRU slots across all KV layers
    uint32_t io_threads;           // Worker threads for pread(F_NOCACHE) (default 8)
    uint32_t use_metal_shared;     // 1 = allocate cache pool as MTLBuffer(storageModeShared)
    uint32_t encrypt_pages;        // 1 = AES-256-CTR encrypt every KV page on disk & crypto-shred key on destroy
    uint32_t open_existing;        // 1 = reopen existing KV backing file without O_TRUNC (session resume)
    uint32_t writeback_mode;       // 1 = keep hot KV pages in RAM LRU with 0 NVMe writes until eviction/flush
} MFlashKVConfig;

// 128-byte in-RAM block index entry per (layer, page)
typedef struct __attribute__((aligned(16))) MFlashBlockIndexEntry {
    uint32_t page_id;
    uint32_t token_start;
    uint16_t valid_tokens;
    uint16_t flags;
    float kv_scale;
    uint8_t summary[112];
} MFlashBlockIndexEntry;

typedef struct MFlashKVStats {
    uint64_t kv_hits;
    uint64_t kv_misses;
    uint64_t kv_evictions;
    uint64_t kv_writes;
    uint64_t kv_bytes_read;
    uint64_t kv_bytes_written;
    uint64_t expert_bytes_read;
    uint64_t ple_bytes_read;
    uint64_t total_wait_us;
    uint32_t cache_used_pages;
    uint32_t cache_capacity_pages;
} MFlashKVStats;

// Lifecycle
MFlashKVEngine* mflashkv_create(const MFlashKVConfig* cfg);
void mflashkv_destroy(MFlashKVEngine* eng);

// Direct pointer to the contiguous cache pool (capacity_pages * page_bytes bytes).
// Valid for the lifetime of the engine; safe for zero-copy numpy/MLX/Metal views.
void* mflashkv_cache_pool_ptr(MFlashKVEngine* eng);
size_t mflashkv_cache_pool_bytes(MFlashKVEngine* eng);

// Write one or more 4 KiB pages for a layer to SSD (F_NOCACHE) and insert into LRU cache.
// Returns 0 on success, non-zero on error.
int mflashkv_put_pages(
    MFlashKVEngine* eng,
    uint32_t layer_slot,
    const uint32_t* page_ids,
    const void* src_pages, // count * page_bytes contiguous bytes
    uint32_t count,
    int32_t* out_cache_slots // optional (may be NULL): cache slot assigned to each page
);

// Update / read 128 B/page in-RAM block index entry.
int mflashkv_set_block_index(
    MFlashKVEngine* eng,
    uint32_t layer_slot,
    uint32_t page_id,
    const MFlashBlockIndexEntry* entry
);
int mflashkv_get_block_index(
    MFlashKVEngine* eng,
    uint32_t layer_slot,
    uint32_t page_id,
    MFlashBlockIndexEntry* out_entry
);

// High-priority async KV prefetch (called at layer L-3).
// Checks LRU cache: hits are pinned immediately; misses allocate LRU slots and enqueue
// high-priority pread(F_NOCACHE) jobs directly into the cache pool.
// Returns a ticket (>0) to pass to mflashkv_wait(), or 0 if all pages were already in cache.
// out_cache_slots (required, length=count) receives the slot index in the cache pool for each page.
uint64_t mflashkv_prefetch_kv_async(
    MFlashKVEngine* eng,
    uint32_t layer_slot,
    const uint32_t* page_ids,
    uint32_t count,
    int32_t* out_cache_slots
);

// Wait for an async ticket (KV, PLE, or expert) to complete. Returns 0 on success.
int mflashkv_wait(MFlashKVEngine* eng, uint64_t ticket);

// Unpin pages after layer L finishes attention so their slots can be evicted by LRU.
void mflashkv_unpin_slots(MFlashKVEngine* eng, const int32_t* cache_slots, uint32_t count);

// Synchronous gather helper: ensures all requested pages are in cache (fetching misses via
// high-priority pool) and writes their cache slot indices into out_cache_slots (pinned).
int mflashkv_gather_kv_sync(
    MFlashKVEngine* eng,
    uint32_t layer_slot,
    const uint32_t* page_ids,
    uint32_t count,
    int32_t* out_cache_slots
);

// Synchronous gather + copy into caller's contiguous buffer (count * page_bytes bytes),
// then immediately unpin all slots in one C++ call.
int mflashkv_gather_copy_sync(
    MFlashKVEngine* eng,
    uint32_t layer_slot,
    const uint32_t* page_ids,
    uint32_t count,
    void* dst_pages
);

// High-priority async raw file read (used for PLE n-gram 4 KiB pages).
// Normal-priority async raw file read (used for MoE routed experts, priority=0 normal, 1 high).
uint64_t mflashkv_read_file_async(
    MFlashKVEngine* eng,
    int fd,
    const uint64_t* file_offsets,
    const uint64_t* sizes,
    void* const* dst_ptrs,
    uint32_t count,
    int priority // 1 = high (KV/PLE), 0 = normal (MoE expert)
);

void mflashkv_get_stats(MFlashKVEngine* eng, MFlashKVStats* out_stats);
uint64_t mflashkv_eviction_count(MFlashKVEngine* eng);
// Current host thermal state: 0=nominal, 1=fair, 2=serious (QD/2), 3=critical (QD=1).
int mflashkv_thermal_state(void);

// Atomic cold session persistence: flush dirty pages + fsync KV store + write/load block index atomically.
int mflashkv_flush_dirty(MFlashKVEngine* eng);
int mflashkv_save_session_index(MFlashKVEngine* eng, const char* index_path);
int mflashkv_load_session_index(MFlashKVEngine* eng, const char* index_path);

// Hardware Metal TMU BC5_RGSnorm (4 bits/val) KV pack & unpack (macOS Apple Silicon).
int mflashkv_bc5_pack_kv(
    const uint16_t* k_bf16,
    const uint16_t* v_bf16,
    uint32_t n_pages,
    uint32_t n_kv_heads,
    uint32_t head_dim,
    uint32_t page_bytes,
    uint8_t* out_pages,
    float* out_scales
);
int mflashkv_bc5_tmu_unpack_kv(
    const uint8_t* in_pages,
    const float* scales,
    uint32_t n_pages,
    uint32_t n_kv_heads,
    uint32_t head_dim,
    uint32_t page_bytes,
    uint16_t* out_k_bf16,
    uint16_t* out_v_bf16
);
// Fused S==1 GQA/MHA decode-attention directly over hardware TMU BC5_RGSnorm texture (0 intermediate BF16 KV buffer).
int mflashkv_bc5_tmu_sdpa_decode(
    const uint16_t* q_bf16,
    const uint8_t* in_pages,
    const float* scales,
    const uint16_t* tail_k_bf16,
    const uint16_t* tail_v_bf16,
    uint32_t n_pages,
    uint32_t n_tail,
    uint32_t n_q_heads,
    uint32_t n_kv_heads,
    uint32_t head_dim,
    uint32_t page_bytes,
    float sm_scale,
    uint16_t* out_bf16
);

#ifdef __cplusplus
}
#endif
