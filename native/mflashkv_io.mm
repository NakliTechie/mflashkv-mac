// native/mflashkv_io.mm
// Standalone C++/Obj-C++ Metal async SSD I/O + 4 KiB KV page store + LRU cache engine.
// Build:
//   clang++ -std=c++20 -O2 -shared -fPIC -fobjc-arc \
//     -framework Foundation -framework Metal \
//     native/mflashkv_io.mm -o build/libmflashkv_io.dylib

#import <CommonCrypto/CommonCryptor.h>
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include "mflashkv_io.h"
#include "mflashkv_index_io.hpp"

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <fcntl.h>
#include <mutex>
#include <sys/stat.h>
#include <thread>
#include <unistd.h>
#include <unordered_map>
#include <vector>

static_assert(sizeof(MFlashBlockIndexEntry) == 128, "MFlashBlockIndexEntry must be 128 bytes");

namespace {

using Clock = std::chrono::steady_clock;

constexpr uint32_t kHeaderMagic = 0x564B464Du; // 'MFKV'
constexpr uint32_t kHeaderVersion = 1;
constexpr size_t kHeaderBytes = 4096;

struct StoreHeader {
    uint32_t magic;
    uint32_t version;
    uint32_t num_kv_layers;
    uint32_t page_bytes;
    uint64_t generation;
    uint8_t reserved[kHeaderBytes - 24];
};
static_assert(sizeof(StoreHeader) == kHeaderBytes, "Header must be 4096 bytes");

struct PageKey {
    uint32_t layer_slot;
    uint32_t page_id;
    bool operator==(const PageKey& o) const {
        return layer_slot == o.layer_slot && page_id == o.page_id;
    }
};

struct PageKeyHash {
    size_t operator()(const PageKey& k) const noexcept {
        uint64_t v = (static_cast<uint64_t>(k.layer_slot) << 32) | k.page_id;
        v ^= v >> 33;
        v *= 0xff51afd7ed558ccdULL;
        v ^= v >> 33;
        return static_cast<size_t>(v);
    }
};

struct TicketState;

struct CacheSlot {
    PageKey key{0, 0};
    bool valid = false;
    bool loading = false;
    bool dirty = false;
    uint32_t pin_count = 0;
    int32_t prev = -1; // MRU direction
    int32_t next = -1; // LRU direction
    std::shared_ptr<TicketState> inflight_ticket;
};

struct TicketState {
    std::mutex mu;
    std::condition_variable cv;
    std::atomic<uint32_t> remaining{0};
    std::atomic<int> error{0};
    Clock::time_point submitted_at;
    std::vector<std::shared_ptr<TicketState>> deps;
};

struct IOJob {
    int fd = -1;
    uint64_t offset = 0;
    uint64_t size = 0;
    void* dst = nullptr;
    std::shared_ptr<TicketState> ticket;
    bool is_kv = true;
    bool is_ple = false;
    uint32_t layer_slot = 0;
    uint32_t page_id = 0;
    int32_t cache_slot = -1;
};

static bool pread_all(int fd, void* buf, size_t count, off_t offset) {
    auto* p = static_cast<uint8_t*>(buf);
    size_t done = 0;
    while (done < count) {
        ssize_t r = ::pread(fd, p + done, count - done, offset + static_cast<off_t>(done));
        if (r < 0) {
            if (errno == EINTR) continue;
            return false;
        }
        if (r == 0) return false;
        done += static_cast<size_t>(r);
    }
    return true;
}

static bool pwrite_all(int fd, const void* buf, size_t count, off_t offset) {
    const auto* p = static_cast<const uint8_t*>(buf);
    size_t done = 0;
    while (done < count) {
        ssize_t w = ::pwrite(fd, p + done, count - done, offset + static_cast<off_t>(done));
        if (w < 0) {
            if (errno == EINTR) continue;
            return false;
        }
        if (w == 0) return false;
        done += static_cast<size_t>(w);
    }
    return true;
}

// Hardware-accelerated AES-256-CTR transform (symmetric for encrypt & decrypt)
static bool aes256_ctr_crypt(
    const uint8_t key[32],
    uint32_t layer_slot,
    uint32_t page_id,
    uint64_t generation,
    const uint8_t* src,
    uint8_t* dst,
    size_t len
) {
    uint8_t iv[16];
    std::memcpy(iv + 0, &layer_slot, 4);
    std::memcpy(iv + 4, &page_id, 4);
    std::memcpy(iv + 8, &generation, 8);
    CCCryptorRef cryptor = nullptr;
    CCCryptorStatus st = CCCryptorCreateWithMode(
        kCCEncrypt,
        kCCModeCTR,
        kCCAlgorithmAES,
        ccNoPadding,
        iv,
        key,
        32,
        nullptr,
        0,
        0,
        kCCModeOptionCTR_BE,
        &cryptor
    );
    if (st != kCCSuccess || !cryptor) return false;
    size_t moved = 0;
    st = CCCryptorUpdate(cryptor, src, len, dst, len, &moved);
    CCCryptorRelease(cryptor);
    return (st == kCCSuccess && moved == len);
}

static int query_macos_thermal_state_cached() {
    static std::atomic<int64_t> last_ns{0};
    static std::atomic<int> cached_state{0};
    auto now_ns = std::chrono::duration_cast<std::chrono::nanoseconds>(
        Clock::now().time_since_epoch()).count();
    int64_t prev = last_ns.load(std::memory_order_relaxed);
    if (now_ns - prev < 2000000000LL) {
        return cached_state.load(std::memory_order_relaxed);
    }
    if (last_ns.compare_exchange_strong(prev, now_ns, std::memory_order_relaxed)) {
        int st = 0;
        @autoreleasepool {
            NSProcessInfoThermalState ts = [[NSProcessInfo processInfo] thermalState];
            if (ts == NSProcessInfoThermalStateFair) st = 1;
            else if (ts == NSProcessInfoThermalStateSerious) st = 2;
            else if (ts == NSProcessInfoThermalStateCritical) st = 3;
        }
        cached_state.store(st, std::memory_order_relaxed);
        return st;
    }
    return cached_state.load(std::memory_order_relaxed);
}

} // namespace

struct MFlashKVEngine {
    MFlashKVConfig cfg{};
    int kv_fd = -1;
    int kv_rd_fd = -1; // Dedicated O_RDONLY + F_NOCACHE descriptor for lower APFS P99 read latency
    uint64_t generation = 1;
    bool encrypt_pages = false;
    bool writeback_mode = false;
    uint8_t session_key[32]{};

    // Contiguous page-aligned cache pool
    id<MTLDevice> mtl_device = nil;
    id<MTLBuffer> mtl_pool = nil;
    uint8_t* pool_ptr = nullptr;
    size_t pool_bytes = 0;
    bool owns_posix_pool = false;

    // LRU cache state (guarded by cache_mu)
    std::mutex cache_mu;
    std::vector<CacheSlot> slots;
    std::unordered_map<PageKey, int32_t, PageKeyHash> key_to_slot;
    int32_t lru_head = -1; // Most recently used
    int32_t lru_tail = -1; // Least recently used
    uint32_t used_pages = 0;

    // 128 B/page in-RAM block index: indexed by [layer_slot][page_id]
    std::mutex index_mu;
    std::vector<std::vector<MFlashBlockIndexEntry>> block_index;

    // Priority async I/O thread pool (guarded by io_mu)
    std::mutex io_mu;
    std::condition_variable io_cv;
    std::deque<IOJob> high_q;   // 4 KiB KV + PLE reads
    std::deque<IOJob> normal_q; // 0.5-2 MiB MoE expert reads
    uint32_t active_ios = 0;
    bool stop_workers = false;
    std::vector<std::thread> workers;

    // Active tickets (guarded by ticket_mu)
    std::mutex ticket_mu;
    uint64_t next_ticket_id = 1;
    std::unordered_map<uint64_t, std::shared_ptr<TicketState>> tickets;

    // Telemetry
    std::atomic<uint64_t> kv_hits{0};
    std::atomic<uint64_t> kv_misses{0};
    std::atomic<uint64_t> kv_evictions{0};
    std::atomic<uint64_t> kv_writes{0};
    std::atomic<uint64_t> kv_bytes_read{0};
    std::atomic<uint64_t> kv_bytes_written{0};
    std::atomic<uint64_t> expert_bytes_read{0};
    std::atomic<uint64_t> ple_bytes_read{0};
    std::atomic<uint64_t> total_wait_us{0};

    uint64_t page_file_offset(uint32_t layer_slot, uint32_t page_id) const {
        uint64_t idx = static_cast<uint64_t>(page_id) * cfg.num_kv_layers + layer_slot;
        return kHeaderBytes + idx * cfg.page_bytes;
    }

    void lru_detach(int32_t s) {
        int32_t p = slots[s].prev;
        int32_t n = slots[s].next;
        if (p != -1) slots[p].next = n;
        else lru_head = n;
        if (n != -1) slots[n].prev = p;
        else lru_tail = p;
        slots[s].prev = -1;
        slots[s].next = -1;
    }

    void lru_push_front(int32_t s) {
        slots[s].prev = -1;
        slots[s].next = lru_head;
        if (lru_head != -1) slots[lru_head].prev = s;
        lru_head = s;
        if (lru_tail == -1) lru_tail = s;
    }

    // Flush a single dirty cache slot to APFS NVMe (must hold cache_mu).
    bool flush_slot_to_disk(int32_t s) {
        if (s < 0 || !slots[s].valid || !slots[s].dirty) return true;
        const size_t pb = cfg.page_bytes;
        const uint32_t layer_slot = slots[s].key.layer_slot;
        const uint32_t pid = slots[s].key.page_id;
        const uint64_t off = page_file_offset(layer_slot, pid);
        const uint8_t* page_src = pool_ptr + static_cast<size_t>(s) * pb;
        const uint8_t* disk_src = page_src;
        std::vector<uint8_t> enc_buf;
        if (encrypt_pages) {
            enc_buf.resize(pb);
            if (!aes256_ctr_crypt(session_key, layer_slot, pid, generation, page_src, enc_buf.data(), pb)) {
                return false;
            }
            disk_src = enc_buf.data();
        }
        if (!pwrite_all(kv_fd, disk_src, pb, static_cast<off_t>(off))) {
            return false;
        }
        slots[s].dirty = false;
        kv_writes.fetch_add(1, std::memory_order_relaxed);
        kv_bytes_written.fetch_add(pb, std::memory_order_relaxed);
        return true;
    }

    // Must hold cache_mu. Returns -1 if all slots are pinned.
    int32_t alloc_or_evict_slot() {
        if (used_pages < cfg.cache_capacity_pages) {
            int32_t s = static_cast<int32_t>(used_pages++);
            lru_push_front(s);
            return s;
        }
        // Walk from LRU tail to find first unpinned slot
        int32_t cur = lru_tail;
        while (cur != -1) {
            if (slots[cur].pin_count == 0) {
                if (slots[cur].valid) {
                    if (slots[cur].dirty) {
                        if (!flush_slot_to_disk(cur)) return -1;
                    }
                    auto it = key_to_slot.find(slots[cur].key);
                    if (it != key_to_slot.end() && it->second == cur) {
                        key_to_slot.erase(it);
                    }
                    slots[cur].valid = false;
                    slots[cur].dirty = false;
                    kv_evictions.fetch_add(1, std::memory_order_relaxed);
                }
                lru_detach(cur);
                lru_push_front(cur);
                return cur;
            }
            cur = slots[cur].prev;
        }
        return -1;
    }

    uint32_t effective_qd() const {
        int ts = query_macos_thermal_state_cached();
        if (ts >= 3) return 1;
        if (ts == 2) return std::max<uint32_t>(2, cfg.io_threads / 2);
        return cfg.io_threads;
    }

    void worker_loop() {
        while (true) {
            IOJob job;
            {
                std::unique_lock<std::mutex> lk(io_mu);
                io_cv.wait(lk, [&]() {
                    if (stop_workers) return true;
                    if (high_q.empty() && normal_q.empty()) return false;
                    return active_ios < effective_qd();
                });
                if (stop_workers && high_q.empty() && normal_q.empty()) {
                    return;
                }
                // Always drain high-priority (KV/PLE) before normal-priority (MoE experts)
                if (!high_q.empty()) {
                    job = std::move(high_q.front());
                    high_q.pop_front();
                } else {
                    job = std::move(normal_q.front());
                    normal_q.pop_front();
                }
                ++active_ios;
            }

            bool ok = pread_all(job.fd, job.dst, static_cast<size_t>(job.size),
                                static_cast<off_t>(job.offset));
            {
                std::lock_guard<std::mutex> lk(io_mu);
                if (active_ios > 0) --active_ios;
            }
            io_cv.notify_one();
            if (!ok) {
                job.ticket->error.store(-1, std::memory_order_relaxed);
            } else {
                if (job.is_kv && encrypt_pages) {
                    auto* p = static_cast<uint8_t*>(job.dst);
                    if (!aes256_ctr_crypt(session_key, job.layer_slot, job.page_id, generation, p, p, static_cast<size_t>(job.size))) {
                        job.ticket->error.store(-2, std::memory_order_relaxed);
                        ok = false;
                    }
                }
                if (ok) {
                    if (job.is_kv) {
                        kv_bytes_read.fetch_add(job.size, std::memory_order_relaxed);
                    } else if (job.is_ple) {
                        ple_bytes_read.fetch_add(job.size, std::memory_order_relaxed);
                    } else {
                        expert_bytes_read.fetch_add(job.size, std::memory_order_relaxed);
                    }
                }
            }

            if (job.is_kv && job.cache_slot >= 0) {
                std::lock_guard<std::mutex> clk(cache_mu);
                auto& sl = slots[job.cache_slot];
                if (sl.inflight_ticket == job.ticket) {
                    sl.loading = false;
                    sl.inflight_ticket.reset();
                    if (!ok) {
                        auto it = key_to_slot.find(sl.key);
                        if (it != key_to_slot.end() && it->second == job.cache_slot) {
                            key_to_slot.erase(it);
                        }
                        sl.valid = false;
                    }
                }
            }

            if (job.ticket->remaining.fetch_sub(1, std::memory_order_acq_rel) == 1) {
                std::lock_guard<std::mutex> lk(job.ticket->mu);
                job.ticket->cv.notify_all();
            }
        }
    }
};

extern "C" {

MFlashKVEngine* mflashkv_create(const MFlashKVConfig* cfg) {
    if (!cfg || !cfg->kv_store_path || cfg->num_kv_layers == 0 ||
        cfg->page_bytes == 0 || cfg->cache_capacity_pages == 0) {
        return nullptr;
    }

    auto* eng = new MFlashKVEngine();
    eng->cfg = *cfg;
    if (eng->cfg.io_threads == 0) eng->cfg.io_threads = 8;

    // Open or create 4 KiB-aligned APFS KV backing file with F_NOCACHE
    eng->encrypt_pages = (cfg->encrypt_pages != 0);
    eng->writeback_mode = (cfg->writeback_mode != 0);
    if (eng->encrypt_pages) {
        ::arc4random_buf(eng->session_key, sizeof(eng->session_key));
    }
    int open_flags = cfg->open_existing ? O_RDWR : (O_RDWR | O_CREAT | O_TRUNC);
    eng->kv_fd = ::open(cfg->kv_store_path, open_flags, 0644);
    if (eng->kv_fd < 0) {
        delete eng;
        return nullptr;
    }
    ::fcntl(eng->kv_fd, F_NOCACHE, 1);

    if (cfg->open_existing) {
        StoreHeader hdr{};
        if (::pread(eng->kv_fd, &hdr, kHeaderBytes, 0) != static_cast<ssize_t>(kHeaderBytes) ||
            hdr.magic != kHeaderMagic || hdr.version != kHeaderVersion ||
            hdr.num_kv_layers != cfg->num_kv_layers || hdr.page_bytes != cfg->page_bytes) {
            ::close(eng->kv_fd);
            delete eng;
            return nullptr;
        }
        eng->generation = hdr.generation;
    } else {
        StoreHeader hdr{};
        hdr.magic = kHeaderMagic;
        hdr.version = kHeaderVersion;
        hdr.num_kv_layers = cfg->num_kv_layers;
        hdr.page_bytes = cfg->page_bytes;
        hdr.generation = 1;
        eng->generation = 1;
        if (::pwrite(eng->kv_fd, &hdr, kHeaderBytes, 0) != static_cast<ssize_t>(kHeaderBytes)) {
            ::close(eng->kv_fd);
            delete eng;
            return nullptr;
        }
    }

    // Open dedicated O_RDONLY + F_NOCACHE fd for KV pread jobs (-21% to -32% APFS P99)
    eng->kv_rd_fd = ::open(cfg->kv_store_path, O_RDONLY);
    if (eng->kv_rd_fd >= 0) {
        ::fcntl(eng->kv_rd_fd, F_NOCACHE, 1);
    }

    // Allocate contiguous page-aligned shared cache pool
    eng->pool_bytes = static_cast<size_t>(cfg->cache_capacity_pages) * cfg->page_bytes;
    if (cfg->use_metal_shared) {
        @autoreleasepool {
            eng->mtl_device = MTLCreateSystemDefaultDevice();
            if (eng->mtl_device) {
                eng->mtl_pool = [eng->mtl_device newBufferWithLength:eng->pool_bytes
                                                             options:MTLResourceStorageModeShared];
                if (eng->mtl_pool) {
                    eng->pool_ptr = static_cast<uint8_t*>([eng->mtl_pool contents]);
                }
            }
        }
    }
    if (!eng->pool_ptr) {
        void* p = nullptr;
        if (::posix_memalign(&p, 4096, eng->pool_bytes) != 0 || !p) {
            ::close(eng->kv_fd);
            delete eng;
            return nullptr;
        }
        eng->pool_ptr = static_cast<uint8_t*>(p);
        eng->owns_posix_pool = true;
    }
    std::memset(eng->pool_ptr, 0, eng->pool_bytes);

    eng->slots.resize(cfg->cache_capacity_pages);
    eng->key_to_slot.reserve(cfg->cache_capacity_pages * 2);
    eng->block_index.resize(cfg->num_kv_layers);

    // Launch priority async I/O workers
    eng->workers.reserve(eng->cfg.io_threads);
    for (uint32_t i = 0; i < eng->cfg.io_threads; ++i) {
        eng->workers.emplace_back([eng]() { eng->worker_loop(); });
    }

    return eng;
}

void mflashkv_destroy(MFlashKVEngine* eng) {
    if (!eng) return;
    {
        std::lock_guard<std::mutex> lk(eng->io_mu);
        eng->stop_workers = true;
    }
    eng->io_cv.notify_all();
    for (auto& w : eng->workers) {
        if (w.joinable()) w.join();
    }
    if (eng->kv_rd_fd >= 0) {
        ::close(eng->kv_rd_fd);
    }
    if (eng->kv_fd >= 0) {
        ::close(eng->kv_fd);
    }
    // Instant crypto-shredding: wipe ephemeral 256-bit session key from RAM
    volatile uint8_t* kp = eng->session_key;
    for (size_t i = 0; i < sizeof(eng->session_key); ++i) kp[i] = 0;
    if (eng->owns_posix_pool && eng->pool_ptr) {
        std::free(eng->pool_ptr);
    }
    @autoreleasepool {
        eng->mtl_pool = nil;
        eng->mtl_device = nil;
    }
    delete eng;
}

void* mflashkv_cache_pool_ptr(MFlashKVEngine* eng) {
    return eng ? eng->pool_ptr : nullptr;
}

size_t mflashkv_cache_pool_bytes(MFlashKVEngine* eng) {
    return eng ? eng->pool_bytes : 0;
}

int mflashkv_put_pages(
    MFlashKVEngine* eng,
    uint32_t layer_slot,
    const uint32_t* page_ids,
    const void* src_pages,
    uint32_t count,
    int32_t* out_cache_slots
) {
    if (!eng || layer_slot >= eng->cfg.num_kv_layers || !page_ids || !src_pages) return -1;
    const uint8_t* src = static_cast<const uint8_t*>(src_pages);
    const size_t pb = eng->cfg.page_bytes;

    // 0. Write-back RAM-headroom spill gate: keep hot pages in unified RAM with 0 NVMe writes
    //    until LRU eviction or explicit mflashkv_flush_dirty / mflashkv_save_session_index.
    if (eng->writeback_mode) {
        std::lock_guard<std::mutex> lk(eng->cache_mu);
        std::vector<uint8_t> enc_buf;
        for (uint32_t i = 0; i < count; ++i) {
            uint32_t pid = page_ids[i];
            const uint8_t* page_src = src + static_cast<size_t>(i) * pb;
            PageKey key{layer_slot, pid};
            auto it = eng->key_to_slot.find(key);
            int32_t slot = -1;
            if (it != eng->key_to_slot.end()) {
                int32_t existing = it->second;
                if (eng->slots[existing].pin_count == 0 && !eng->slots[existing].loading) {
                    slot = existing;
                    eng->lru_detach(slot);
                    eng->lru_push_front(slot);
                } else {
                    eng->key_to_slot.erase(it);
                    eng->slots[existing].valid = false;
                    eng->slots[existing].dirty = false;
                    slot = eng->alloc_or_evict_slot();
                    if (slot >= 0) {
                        eng->slots[slot].key = key;
                        eng->slots[slot].valid = true;
                        eng->slots[slot].loading = false;
                        eng->slots[slot].inflight_ticket.reset();
                        eng->key_to_slot[key] = slot;
                    }
                }
            } else {
                slot = eng->alloc_or_evict_slot();
                if (slot >= 0) {
                    eng->slots[slot].key = key;
                    eng->slots[slot].valid = true;
                    eng->slots[slot].loading = false;
                    eng->slots[slot].inflight_ticket.reset();
                    eng->key_to_slot[key] = slot;
                }
            }
            if (slot >= 0) {
                std::memcpy(eng->pool_ptr + static_cast<size_t>(slot) * pb, page_src, pb);
                eng->slots[slot].dirty = true;
            } else {
                // All LRU slots pinned: write directly to NVMe so no data is lost
                uint64_t off = eng->page_file_offset(layer_slot, pid);
                const uint8_t* disk_src = page_src;
                if (eng->encrypt_pages) {
                    enc_buf.resize(pb);
                    if (!aes256_ctr_crypt(eng->session_key, layer_slot, pid, eng->generation, page_src, enc_buf.data(), pb)) {
                        return -3;
                    }
                    disk_src = enc_buf.data();
                }
                if (!pwrite_all(eng->kv_fd, disk_src, pb, static_cast<off_t>(off))) return -2;
                eng->kv_writes.fetch_add(1, std::memory_order_relaxed);
                eng->kv_bytes_written.fetch_add(pb, std::memory_order_relaxed);
            }
            if (out_cache_slots) out_cache_slots[i] = slot;
        }
        // Update 128 B/page in-RAM block index
        {
            std::lock_guard<std::mutex> ilk(eng->index_mu);
            auto& vec = eng->block_index[layer_slot];
            uint32_t max_pid = 0;
            for (uint32_t i = 0; i < count; ++i) {
                if (page_ids[i] > max_pid) max_pid = page_ids[i];
            }
            if (count > 0 && max_pid >= vec.size()) {
                vec.resize(max_pid + 1);
            }
            for (uint32_t i = 0; i < count; ++i) {
                uint32_t pid = page_ids[i];
                auto& e = vec[pid];
                e.page_id = pid;
                e.token_start = pid * 4;
                e.valid_tokens = 4;
            }
        }
        return 0;
    }

    // 1. Write all pages to NVMe: coalesce contiguous file-offset runs into one pwrite_all,
    //    and dispatch non-contiguous multi-page batches in parallel via GCD (N0 bit-exact).
    bool all_contig = (count > 1);
    uint64_t base_off = (count > 0) ? eng->page_file_offset(layer_slot, page_ids[0]) : 0;
    for (uint32_t i = 1; i < count && all_contig; ++i) {
        if (eng->page_file_offset(layer_slot, page_ids[i]) != base_off + static_cast<uint64_t>(i) * pb) {
            all_contig = false;
        }
    }

    if (all_contig) {
        const size_t total_bytes = static_cast<size_t>(count) * pb;
        if (eng->encrypt_pages) {
            std::vector<uint8_t> enc_all(total_bytes);
            std::atomic<int> enc_err{0};
            struct EncCtx {
                MFlashKVEngine* eng;
                uint32_t layer_slot;
                const uint32_t* page_ids;
                const uint8_t* src;
                uint8_t* dst;
                size_t pb;
                std::atomic<int>* err;
            } ectx{eng, layer_slot, page_ids, src, enc_all.data(), pb, &enc_err};
            dispatch_apply_f(count, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), &ectx,
                [](void* vp, size_t i) {
                    auto* c = static_cast<EncCtx*>(vp);
                    if (!aes256_ctr_crypt(c->eng->session_key, c->layer_slot, c->page_ids[i],
                                          c->eng->generation, c->src + i * c->pb, c->dst + i * c->pb, c->pb)) {
                        c->err->store(-3, std::memory_order_relaxed);
                    }
                });
            if (enc_err.load(std::memory_order_relaxed) != 0) return -3;
            if (!pwrite_all(eng->kv_fd, enc_all.data(), total_bytes, static_cast<off_t>(base_off))) {
                return -2;
            }
        } else {
            if (!pwrite_all(eng->kv_fd, src, total_bytes, static_cast<off_t>(base_off))) {
                return -2;
            }
        }
        eng->kv_writes.fetch_add(count, std::memory_order_relaxed);
        eng->kv_bytes_written.fetch_add(total_bytes, std::memory_order_relaxed);
    } else if (count >= 8) {
        std::atomic<int> io_err{0};
        struct PutCtx {
            MFlashKVEngine* eng;
            uint32_t layer_slot;
            const uint32_t* page_ids;
            const uint8_t* src;
            size_t pb;
            std::atomic<int>* err;
        } pctx{eng, layer_slot, page_ids, src, pb, &io_err};
        dispatch_apply_f(count, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), &pctx,
            [](void* vp, size_t i) {
                auto* c = static_cast<PutCtx*>(vp);
                if (c->err->load(std::memory_order_relaxed) != 0) return;
                uint32_t pid = c->page_ids[i];
                uint64_t off = c->eng->page_file_offset(c->layer_slot, pid);
                const uint8_t* page_src = c->src + i * c->pb;
                std::vector<uint8_t> enc_buf;
                const uint8_t* disk_src = page_src;
                if (c->eng->encrypt_pages) {
                    enc_buf.resize(c->pb);
                    if (!aes256_ctr_crypt(c->eng->session_key, c->layer_slot, pid,
                                          c->eng->generation, page_src, enc_buf.data(), c->pb)) {
                        c->err->store(-3, std::memory_order_relaxed);
                        return;
                    }
                    disk_src = enc_buf.data();
                }
                if (!pwrite_all(c->eng->kv_fd, disk_src, c->pb, static_cast<off_t>(off))) {
                    c->err->store(-2, std::memory_order_relaxed);
                }
            });
        int err = io_err.load(std::memory_order_relaxed);
        if (err != 0) return err;
        eng->kv_writes.fetch_add(count, std::memory_order_relaxed);
        eng->kv_bytes_written.fetch_add(static_cast<size_t>(count) * pb, std::memory_order_relaxed);
    } else {
        std::vector<uint8_t> enc_buf;
        if (eng->encrypt_pages) enc_buf.resize(pb);
        for (uint32_t i = 0; i < count; ++i) {
            uint32_t pid = page_ids[i];
            uint64_t off = eng->page_file_offset(layer_slot, pid);
            const uint8_t* page_src = src + static_cast<size_t>(i) * pb;
            const uint8_t* disk_src = page_src;
            if (eng->encrypt_pages) {
                if (!aes256_ctr_crypt(eng->session_key, layer_slot, pid, eng->generation, page_src, enc_buf.data(), pb)) {
                    return -3;
                }
                disk_src = enc_buf.data();
            }
            if (!pwrite_all(eng->kv_fd, disk_src, pb, static_cast<off_t>(off))) {
                return -2;
            }
            eng->kv_writes.fetch_add(1, std::memory_order_relaxed);
            eng->kv_bytes_written.fetch_add(pb, std::memory_order_relaxed);
        }
    }

    // 2. Update LRU cache under a single lock acquisition; never overwrite a pinned slot in place
    {
        std::lock_guard<std::mutex> lk(eng->cache_mu);
        for (uint32_t i = 0; i < count; ++i) {
            uint32_t pid = page_ids[i];
            const uint8_t* page_src = src + static_cast<size_t>(i) * pb;
            PageKey key{layer_slot, pid};
            auto it = eng->key_to_slot.find(key);
            int32_t slot = -1;
            if (it != eng->key_to_slot.end()) {
                int32_t existing = it->second;
                if (eng->slots[existing].pin_count == 0 && !eng->slots[existing].loading) {
                    slot = existing;
                    eng->lru_detach(slot);
                    eng->lru_push_front(slot);
                } else {
                    eng->key_to_slot.erase(it);
                    eng->slots[existing].valid = false;
                    slot = eng->alloc_or_evict_slot();
                    if (slot >= 0) {
                        eng->slots[slot].key = key;
                        eng->slots[slot].valid = true;
                        eng->slots[slot].loading = false;
                        eng->slots[slot].inflight_ticket.reset();
                        eng->key_to_slot[key] = slot;
                    }
                }
            } else {
                slot = eng->alloc_or_evict_slot();
                if (slot >= 0) {
                    eng->slots[slot].key = key;
                    eng->slots[slot].valid = true;
                    eng->slots[slot].loading = false;
                    eng->slots[slot].inflight_ticket.reset();
                    eng->key_to_slot[key] = slot;
                }
            }
            if (slot >= 0) {
                std::memcpy(eng->pool_ptr + static_cast<size_t>(slot) * pb, page_src, pb);
            }
            if (out_cache_slots) {
                out_cache_slots[i] = slot;
            }
        }
    }
    // Keep in-RAM block index populated in C++ (avoids per-page Python ctypes loops)
    {
        std::lock_guard<std::mutex> ilk(eng->index_mu);
        auto& vec = eng->block_index[layer_slot];
        uint32_t max_pid = 0;
        for (uint32_t i = 0; i < count; ++i) {
            if (page_ids[i] > max_pid) max_pid = page_ids[i];
        }
        if (count > 0 && max_pid >= vec.size()) {
            vec.resize(max_pid + 1);
        }
        for (uint32_t i = 0; i < count; ++i) {
            uint32_t pid = page_ids[i];
            auto& e = vec[pid];
            e.page_id = pid;
            e.token_start = pid * 4u;
            e.valid_tokens = 4u;
            e.flags = 1u;
            e.kv_scale = 1.0f;
        }
    }
    return 0;
}

int mflashkv_set_block_index(
    MFlashKVEngine* eng,
    uint32_t layer_slot,
    uint32_t page_id,
    const MFlashBlockIndexEntry* entry
) {
    if (!eng || layer_slot >= eng->cfg.num_kv_layers || !entry) return -1;
    std::lock_guard<std::mutex> lk(eng->index_mu);
    auto& vec = eng->block_index[layer_slot];
    if (page_id >= vec.size()) {
        vec.resize(page_id + 1);
    }
    vec[page_id] = *entry;
    return 0;
}

int mflashkv_get_block_index(
    MFlashKVEngine* eng,
    uint32_t layer_slot,
    uint32_t page_id,
    MFlashBlockIndexEntry* out_entry
) {
    if (!eng || layer_slot >= eng->cfg.num_kv_layers || !out_entry) return -1;
    std::lock_guard<std::mutex> lk(eng->index_mu);
    const auto& vec = eng->block_index[layer_slot];
    if (page_id >= vec.size()) return -2;
    *out_entry = vec[page_id];
    return 0;
}

uint64_t mflashkv_prefetch_kv_async(
    MFlashKVEngine* eng,
    uint32_t layer_slot,
    const uint32_t* page_ids,
    uint32_t count,
    int32_t* out_cache_slots
) {
    if (!eng || layer_slot >= eng->cfg.num_kv_layers || !page_ids || !out_cache_slots || count == 0) {
        return 0;
    }

    auto tstate = std::make_shared<TicketState>();
    tstate->submitted_at = Clock::now();
    std::vector<IOJob> misses;
    misses.reserve(count);

    {
        std::lock_guard<std::mutex> lk(eng->cache_mu);
        for (uint32_t i = 0; i < count; ++i) {
            PageKey key{layer_slot, page_ids[i]};
            auto it = eng->key_to_slot.find(key);
            if (it != eng->key_to_slot.end()) {
                int32_t s = it->second;
                eng->slots[s].pin_count++;
                eng->lru_detach(s);
                eng->lru_push_front(s);
                out_cache_slots[i] = s;
                if (eng->slots[s].loading && eng->slots[s].inflight_ticket) {
                    tstate->deps.push_back(eng->slots[s].inflight_ticket);
                }
                eng->kv_hits.fetch_add(1, std::memory_order_relaxed);
            } else {
                int32_t s = eng->alloc_or_evict_slot();
                if (s < 0) {
                    out_cache_slots[i] = -1;
                    continue;
                }
                eng->slots[s].key = key;
                eng->slots[s].valid = true;
                eng->slots[s].loading = true;
                eng->slots[s].inflight_ticket = tstate;
                eng->slots[s].pin_count++;
                eng->key_to_slot[key] = s;
                out_cache_slots[i] = s;
                eng->kv_misses.fetch_add(1, std::memory_order_relaxed);

                IOJob job;
                job.fd = (eng->kv_rd_fd >= 0) ? eng->kv_rd_fd : eng->kv_fd;
                job.offset = eng->page_file_offset(layer_slot, page_ids[i]);
                job.size = eng->cfg.page_bytes;
                job.dst = eng->pool_ptr + static_cast<size_t>(s) * eng->cfg.page_bytes;
                job.ticket = tstate;
                job.is_kv = true;
                job.layer_slot = layer_slot;
                job.page_id = page_ids[i];
                job.cache_slot = s;
                misses.push_back(job);
            }
        }
    }

    if (misses.empty() && tstate->deps.empty()) {
        return 0; // All ready hits — zero SSD I/O needed
    }

    tstate->remaining.store(static_cast<uint32_t>(misses.size()), std::memory_order_relaxed);

    uint64_t tid = 0;
    {
        std::lock_guard<std::mutex> lk(eng->ticket_mu);
        tid = eng->next_ticket_id++;
        eng->tickets[tid] = tstate;
    }

    if (!misses.empty()) {
        {
            std::lock_guard<std::mutex> lk(eng->io_mu);
            for (auto& j : misses) {
                eng->high_q.push_back(std::move(j));
            }
        }
        eng->io_cv.notify_all();
    }
    return tid;
}

int mflashkv_wait(MFlashKVEngine* eng, uint64_t ticket) {
    if (!eng || ticket == 0) return 0;
    std::shared_ptr<TicketState> tstate;
    {
        std::lock_guard<std::mutex> lk(eng->ticket_mu);
        auto it = eng->tickets.find(ticket);
        if (it == eng->tickets.end()) return 0;
        tstate = std::move(it->second);
        eng->tickets.erase(it);
    }

    auto t0 = Clock::now();
    int err = 0;
    for (auto& dep : tstate->deps) {
        std::unique_lock<std::mutex> dlk(dep->mu);
        dep->cv.wait(dlk, [&]() {
            return dep->remaining.load(std::memory_order_acquire) == 0;
        });
        int de = dep->error.load(std::memory_order_relaxed);
        if (de != 0 && err == 0) err = de;
    }
    {
        std::unique_lock<std::mutex> lk(tstate->mu);
        tstate->cv.wait(lk, [&]() {
            return tstate->remaining.load(std::memory_order_acquire) == 0;
        });
    }
    uint64_t wait_us = static_cast<uint64_t>(
        std::chrono::duration_cast<std::chrono::microseconds>(Clock::now() - t0).count());
    eng->total_wait_us.fetch_add(wait_us, std::memory_order_relaxed);
    int own_err = tstate->error.load(std::memory_order_relaxed);
    return own_err != 0 ? own_err : err;
}

void mflashkv_unpin_slots(MFlashKVEngine* eng, const int32_t* cache_slots, uint32_t count) {
    if (!eng || !cache_slots) return;
    std::lock_guard<std::mutex> lk(eng->cache_mu);
    for (uint32_t i = 0; i < count; ++i) {
        int32_t s = cache_slots[i];
        if (s >= 0 && static_cast<uint32_t>(s) < eng->cfg.cache_capacity_pages) {
            if (eng->slots[s].pin_count > 0) {
                eng->slots[s].pin_count--;
            }
        }
    }
}

int mflashkv_gather_kv_sync(
    MFlashKVEngine* eng,
    uint32_t layer_slot,
    const uint32_t* page_ids,
    uint32_t count,
    int32_t* out_cache_slots
) {
    uint64_t tid = mflashkv_prefetch_kv_async(eng, layer_slot, page_ids, count, out_cache_slots);
    return mflashkv_wait(eng, tid);
}

int mflashkv_gather_copy_sync(
    MFlashKVEngine* eng,
    uint32_t layer_slot,
    const uint32_t* page_ids,
    uint32_t count,
    void* dst_pages
) {
    if (!eng || !page_ids || !dst_pages || count == 0) return 0;
    std::vector<int32_t> slots(count, -1);
    int rc = mflashkv_gather_kv_sync(eng, layer_slot, page_ids, count, slots.data());
    if (rc != 0) {
        mflashkv_unpin_slots(eng, slots.data(), count);
        return rc;
    }
    const size_t pb = eng->cfg.page_bytes;
    uint8_t* dst = static_cast<uint8_t*>(dst_pages);
    int err = 0;
    for (uint32_t i = 0; i < count; ++i) {
        int32_t s = slots[i];
        if (s < 0) {
            err = -3;
            break;
        }
        std::memcpy(dst + static_cast<size_t>(i) * pb,
                    eng->pool_ptr + static_cast<size_t>(s) * pb,
                    pb);
    }
    mflashkv_unpin_slots(eng, slots.data(), count);
    return err;
}

uint64_t mflashkv_read_file_async(
    MFlashKVEngine* eng,
    int fd,
    const uint64_t* file_offsets,
    const uint64_t* sizes,
    void* const* dst_ptrs,
    uint32_t count,
    int priority
) {
    if (!eng || fd < 0 || !file_offsets || !sizes || !dst_ptrs || count == 0) return 0;

    auto tstate = std::make_shared<TicketState>();
    tstate->remaining.store(count, std::memory_order_relaxed);
    tstate->submitted_at = Clock::now();

    uint64_t tid = 0;
    {
        std::lock_guard<std::mutex> lk(eng->ticket_mu);
        tid = eng->next_ticket_id++;
        eng->tickets[tid] = tstate;
    }

    {
        std::lock_guard<std::mutex> lk(eng->io_mu);
        auto& q = (priority > 0) ? eng->high_q : eng->normal_q;
        for (uint32_t i = 0; i < count; ++i) {
            IOJob job;
            job.fd = fd;
            job.offset = file_offsets[i];
            job.size = sizes[i];
            job.dst = dst_ptrs[i];
            job.ticket = tstate;
            job.is_kv = false;
            job.is_ple = (priority > 0);
            q.push_back(std::move(job));
        }
    }
    eng->io_cv.notify_all();
    return tid;
}

void mflashkv_get_stats(MFlashKVEngine* eng, MFlashKVStats* out_stats) {
    if (!eng || !out_stats) return;
    out_stats->kv_hits = eng->kv_hits.load(std::memory_order_relaxed);
    out_stats->kv_misses = eng->kv_misses.load(std::memory_order_relaxed);
    out_stats->kv_evictions = eng->kv_evictions.load(std::memory_order_relaxed);
    out_stats->kv_writes = eng->kv_writes.load(std::memory_order_relaxed);
    out_stats->kv_bytes_read = eng->kv_bytes_read.load(std::memory_order_relaxed);
    out_stats->kv_bytes_written = eng->kv_bytes_written.load(std::memory_order_relaxed);
    out_stats->expert_bytes_read = eng->expert_bytes_read.load(std::memory_order_relaxed);
    out_stats->ple_bytes_read = eng->ple_bytes_read.load(std::memory_order_relaxed);
    out_stats->total_wait_us = eng->total_wait_us.load(std::memory_order_relaxed);
    {
        std::lock_guard<std::mutex> lk(eng->cache_mu);
        out_stats->cache_used_pages = eng->used_pages;
        out_stats->cache_capacity_pages = eng->cfg.cache_capacity_pages;
    }
}

uint64_t mflashkv_eviction_count(MFlashKVEngine* eng) {
    return eng ? eng->kv_evictions.load(std::memory_order_relaxed) : 0;
}

int mflashkv_thermal_state(void) {
    return query_macos_thermal_state_cached();
}

int mflashkv_flush_dirty(MFlashKVEngine* eng) {
    if (!eng) return -1;
    std::lock_guard<std::mutex> lk(eng->cache_mu);
    for (uint32_t s = 0; s < eng->used_pages; ++s) {
        if (eng->slots[s].valid && eng->slots[s].dirty) {
            if (!eng->flush_slot_to_disk(static_cast<int32_t>(s))) return -2;
        }
    }
    return 0;
}

int mflashkv_save_session_index(MFlashKVEngine* eng, const char* index_path) {
    if (!eng || !index_path) return -1;
    int frc = mflashkv_flush_dirty(eng);
    if (frc != 0) return frc;
    return mflashkv_detail::save_session_index_impl(eng, index_path, kHeaderMagic);
}

int mflashkv_load_session_index(MFlashKVEngine* eng, const char* index_path) {
    return mflashkv_detail::load_session_index_impl(eng, index_path, kHeaderMagic);
}

} // extern "C"
