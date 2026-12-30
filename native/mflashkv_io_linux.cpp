// native/mflashkv_io_linux.cpp
// Linux backend implementing the exact native/mflashkv_io.h C ABI for DGX Spark / Linux NVMe.
// Uses POSIX_FADV_DONTNEED + optional liburing (-DMFLASHKV_USE_IO_URING -luring) for async
// batched NVMe reads, with a priority-queued pread worker pool fallback.
//
// Build on Linux:
//   g++ -std=c++20 -O3 -shared -fPIC native/mflashkv_io_linux.cpp -pthread -o build/libmflashkv_io.so
//   (add -DMFLASHKV_USE_IO_URING -luring when liburing-dev is installed)

#include "mflashkv_io.h"
#include "mflashkv_aes256_ctr.hpp"
#include "mflashkv_index_io.hpp"

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <fcntl.h>
#include <memory>
#include <mutex>
#include <string>
#include <sys/stat.h>
#include <thread>
#include <unistd.h>
#include <unordered_map>
#include <vector>

#ifdef MFLASHKV_USE_IO_URING
#include <liburing.h>
#endif

#ifdef MFLASHKV_ENABLE_CUDA
#include "backends/cuda_uma.hpp"
#endif

#ifdef MFLASHKV_ENABLE_ROCM
#include "backends/rocm_uma.hpp"
#endif

static_assert(sizeof(MFlashBlockIndexEntry) == 128, "MFlashBlockIndexEntry must be 128 bytes");

namespace {

using Clock = std::chrono::steady_clock;

constexpr uint32_t kHeaderMagic = 0x564B464Du;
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
    uint32_t pin_count = 0;
    int32_t prev = -1;
    int32_t next = -1;
    std::shared_ptr<TicketState> inflight_ticket;
};

struct TicketState {
    std::mutex mu;
    std::condition_variable cv;
    std::atomic<uint32_t> remaining{0};
    std::atomic<int> error{0};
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

static bool fill_random_bytes(uint8_t* buf, size_t n) {
    int fd = ::open("/dev/urandom", O_RDONLY);
    if (fd < 0) return false;
    size_t got = 0;
    while (got < n) {
        ssize_t r = ::read(fd, buf + got, n - got);
        if (r <= 0) { ::close(fd); return false; }
        got += static_cast<size_t>(r);
    }
    ::close(fd);
    return true;
}

} // namespace

struct MFlashKVEngine {
    MFlashKVConfig cfg{};
    int kv_fd = -1;
    uint64_t generation = 1;
    bool encrypt_pages = false;
    mflashkv_aes::AES256Key aes_key{};
    uint8_t* pool_ptr = nullptr;
    size_t pool_bytes = 0;

    std::mutex cache_mu;
    std::vector<CacheSlot> slots;
    std::unordered_map<PageKey, int32_t, PageKeyHash> key_to_slot;
    int32_t lru_head = -1;
    int32_t lru_tail = -1;
    uint32_t used_pages = 0;

    std::mutex index_mu;
    std::vector<std::vector<MFlashBlockIndexEntry>> block_index;

    std::mutex io_mu;
    std::condition_variable io_cv;
    std::deque<IOJob> high_q;
    std::deque<IOJob> normal_q;
    bool stop_workers = false;
    std::vector<std::thread> workers;

    std::mutex ticket_mu;
    uint64_t next_ticket_id = 1;
    std::unordered_map<uint64_t, std::shared_ptr<TicketState>> tickets;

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

    int32_t alloc_or_evict_slot() {
        if (used_pages < cfg.cache_capacity_pages) {
            int32_t s = static_cast<int32_t>(used_pages++);
            lru_push_front(s);
            return s;
        }
        int32_t cur = lru_tail;
        while (cur != -1) {
            if (slots[cur].pin_count == 0) {
                if (slots[cur].valid) {
                    key_to_slot.erase(slots[cur].key);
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

    void worker_loop() {
#ifdef MFLASHKV_USE_IO_URING
        struct io_uring ring{};
        bool have_ring = (io_uring_queue_init(64, &ring, 0) == 0);
#endif
        while (true) {
            std::vector<IOJob> batch;
            {
                std::unique_lock<std::mutex> lk(io_mu);
                io_cv.wait(lk, [&]() {
                    return stop_workers || !high_q.empty() || !normal_q.empty();
                });
                if (stop_workers && high_q.empty() && normal_q.empty()) {
                    break;
                }
                // Drain up to 32 high-priority jobs first (batched into io_uring when available)
                while (!high_q.empty() && batch.size() < 32) {
                    batch.push_back(std::move(high_q.front()));
                    high_q.pop_front();
                }
                if (batch.empty()) {
                    while (!normal_q.empty() && batch.size() < 8) {
                        batch.push_back(std::move(normal_q.front()));
                        normal_q.pop_front();
                    }
                }
            }

#ifdef MFLASHKV_USE_IO_URING
            if (have_ring && batch.size() > 1) {
                size_t queued = 0;
                for (size_t i = 0; i < batch.size(); ++i) {
                    struct io_uring_sqe* sqe = io_uring_get_sqe(&ring);
                    if (!sqe) {
                        batch[i].ticket->error.store(-1, std::memory_order_relaxed);
                        if (batch[i].ticket->remaining.fetch_sub(1, std::memory_order_acq_rel) == 1) {
                            std::lock_guard<std::mutex> tlk(batch[i].ticket->mu);
                            batch[i].ticket->cv.notify_all();
                        }
                        continue;
                    }
                    io_uring_prep_read(sqe, batch[i].fd, batch[i].dst,
                                       static_cast<unsigned>(batch[i].size), batch[i].offset);
                    io_uring_sqe_set_data(sqe, reinterpret_cast<void*>(i));
                    ++queued;
                }
                int sub = (queued > 0) ? io_uring_submit(&ring) : 0;
                if (sub < 0) {
                    for (auto& job : batch) {
                        job.ticket->error.store(sub, std::memory_order_relaxed);
                        if (job.ticket->remaining.fetch_sub(1, std::memory_order_acq_rel) == 1) {
                            std::lock_guard<std::mutex> tlk(job.ticket->mu);
                            job.ticket->cv.notify_all();
                        }
                    }
                    continue;
                }
                for (int c = 0; c < sub; ++c) {
                    struct io_uring_cqe* cqe = nullptr;
                    int wrc = io_uring_wait_cqe(&ring, &cqe);
                    if (wrc < 0 || !cqe) {
                        for (auto& job : batch) job.ticket->error.store(-1, std::memory_order_relaxed);
                        break;
                    }
                    size_t idx = reinterpret_cast<size_t>(io_uring_cqe_get_data(cqe));
                    int res = cqe->res;
                    io_uring_cqe_seen(&ring, cqe);
                    auto& job = batch[idx];
                    if (res != static_cast<int>(job.size)) {
                        job.ticket->error.store(-1, std::memory_order_relaxed);
                    } else {
                        if (job.is_kv && encrypt_pages) {
                            auto* p = static_cast<uint8_t*>(job.dst);
                            mflashkv_aes::ctr_crypt(aes_key, job.layer_slot, job.page_id, generation, p, p, static_cast<size_t>(job.size));
                        }
                        if (job.is_kv) kv_bytes_read.fetch_add(job.size, std::memory_order_relaxed);
                        else if (job.is_ple) ple_bytes_read.fetch_add(job.size, std::memory_order_relaxed);
                        else expert_bytes_read.fetch_add(job.size, std::memory_order_relaxed);
                    }
                    if (job.ticket->remaining.fetch_sub(1, std::memory_order_acq_rel) == 1) {
                        std::lock_guard<std::mutex> tlk(job.ticket->mu);
                        job.ticket->cv.notify_all();
                    }
                }
                continue;
            }
#endif
            for (auto& job : batch) {
                ssize_t r = ::pread(job.fd, job.dst, static_cast<size_t>(job.size),
                                    static_cast<off_t>(job.offset));
                bool ok = (r == static_cast<ssize_t>(job.size));
                if (!ok) {
                    job.ticket->error.store(-1, std::memory_order_relaxed);
                } else {
#ifdef POSIX_FADV_DONTNEED
                    ::posix_fadvise(job.fd, static_cast<off_t>(job.offset),
                                    static_cast<off_t>(job.size), POSIX_FADV_DONTNEED);
#endif
                    if (job.is_kv && encrypt_pages) {
                        auto* p = static_cast<uint8_t*>(job.dst);
                        mflashkv_aes::ctr_crypt(aes_key, job.layer_slot, job.page_id, generation, p, p, static_cast<size_t>(job.size));
                    }
                    if (job.is_kv) kv_bytes_read.fetch_add(job.size, std::memory_order_relaxed);
                    else if (job.is_ple) ple_bytes_read.fetch_add(job.size, std::memory_order_relaxed);
                    else expert_bytes_read.fetch_add(job.size, std::memory_order_relaxed);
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
                    std::lock_guard<std::mutex> tlk(job.ticket->mu);
                    job.ticket->cv.notify_all();
                }
            }
        }
#ifdef MFLASHKV_USE_IO_URING
        if (have_ring) io_uring_queue_exit(&ring);
#endif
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
    eng->encrypt_pages = (cfg->encrypt_pages != 0);
    if (eng->encrypt_pages) {
        uint8_t raw_key[32]{};
        if (!fill_random_bytes(raw_key, sizeof(raw_key))) {
            delete eng;
            return nullptr;
        }
        eng->aes_key.init(raw_key);
        volatile uint8_t* kp = raw_key;
        for (size_t i = 0; i < sizeof(raw_key); ++i) kp[i] = 0;
    }

    int open_flags = cfg->open_existing ? O_RDWR : (O_RDWR | O_CREAT | O_TRUNC);
    eng->kv_fd = ::open(cfg->kv_store_path, open_flags, 0644);
    if (eng->kv_fd < 0) {
        delete eng;
        return nullptr;
    }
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

    eng->pool_bytes = static_cast<size_t>(cfg->cache_capacity_pages) * cfg->page_bytes;
#if defined(MFLASHKV_ENABLE_CUDA)
    mflashkv::cuda_uma::UMAPagePool cuda_pool{};
    if (mflashkv::cuda_uma::alloc_uma_pool(&cuda_pool, eng->pool_bytes) != 0 || !cuda_pool.ptr) {
        ::close(eng->kv_fd);
        delete eng;
        return nullptr;
    }
    eng->pool_ptr = static_cast<uint8_t*>(cuda_pool.ptr);
#elif defined(MFLASHKV_ENABLE_ROCM)
    mflashkv::rocm_uma::UMAPagePool rocm_pool{};
    if (mflashkv::rocm_uma::alloc_uma_pool(&rocm_pool, eng->pool_bytes) != 0 || !rocm_pool.ptr) {
        ::close(eng->kv_fd);
        delete eng;
        return nullptr;
    }
    eng->pool_ptr = static_cast<uint8_t*>(rocm_pool.ptr);
#else
    void* p = nullptr;
    if (::posix_memalign(&p, 4096, eng->pool_bytes) != 0 || !p) {
        ::close(eng->kv_fd);
        delete eng;
        return nullptr;
    }
    eng->pool_ptr = static_cast<uint8_t*>(p);
#endif
    std::memset(eng->pool_ptr, 0, eng->pool_bytes);

    eng->slots.resize(cfg->cache_capacity_pages);
    eng->key_to_slot.reserve(cfg->cache_capacity_pages * 2);
    eng->block_index.resize(cfg->num_kv_layers);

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
    if (eng->kv_fd >= 0) ::close(eng->kv_fd);
    eng->aes_key.shred();
    if (eng->pool_ptr) {
#if defined(MFLASHKV_ENABLE_CUDA)
        mflashkv::cuda_uma::UMAPagePool cuda_pool{eng->pool_ptr, eng->pool_bytes, true};
        mflashkv::cuda_uma::free_uma_pool(&cuda_pool);
#elif defined(MFLASHKV_ENABLE_ROCM)
        mflashkv::rocm_uma::UMAPagePool rocm_pool{eng->pool_ptr, nullptr, eng->pool_bytes, true};
        mflashkv::rocm_uma::free_uma_pool(&rocm_pool);
#else
        std::free(eng->pool_ptr);
#endif
    }
    delete eng;
}

void* mflashkv_cache_pool_ptr(MFlashKVEngine* eng) { return eng ? eng->pool_ptr : nullptr; }
size_t mflashkv_cache_pool_bytes(MFlashKVEngine* eng) { return eng ? eng->pool_bytes : 0; }

int mflashkv_put_pages(
    MFlashKVEngine* eng, uint32_t layer_slot, const uint32_t* page_ids,
    const void* src_pages, uint32_t count, int32_t* out_cache_slots) {
    if (!eng || layer_slot >= eng->cfg.num_kv_layers || !page_ids || !src_pages) return -1;
    const uint8_t* src = static_cast<const uint8_t*>(src_pages);
    const size_t pb = eng->cfg.page_bytes;

    std::vector<uint8_t> enc_buf;
    if (eng->encrypt_pages) enc_buf.resize(pb);

    for (uint32_t i = 0; i < count; ++i) {
        uint32_t pid = page_ids[i];
        uint64_t off = eng->page_file_offset(layer_slot, pid);
        const uint8_t* page_src = src + static_cast<size_t>(i) * pb;
        const uint8_t* disk_src = page_src;
        if (eng->encrypt_pages) {
            mflashkv_aes::ctr_crypt(eng->aes_key, layer_slot, pid, eng->generation, page_src, enc_buf.data(), pb);
            disk_src = enc_buf.data();
        }
        if (::pwrite(eng->kv_fd, disk_src, pb, static_cast<off_t>(off)) != static_cast<ssize_t>(pb)) {
            return -2;
        }
#ifdef POSIX_FADV_DONTNEED
        ::posix_fadvise(eng->kv_fd, static_cast<off_t>(off), static_cast<off_t>(pb), POSIX_FADV_DONTNEED);
#endif
        eng->kv_writes.fetch_add(1, std::memory_order_relaxed);
        eng->kv_bytes_written.fetch_add(pb, std::memory_order_relaxed);

        std::lock_guard<std::mutex> lk(eng->cache_mu);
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
        if (out_cache_slots) out_cache_slots[i] = slot;
    }

    std::lock_guard<std::mutex> ilk(eng->index_mu);
    auto& vec = eng->block_index[layer_slot];
    uint32_t max_pid = 0;
    for (uint32_t i = 0; i < count; ++i) if (page_ids[i] > max_pid) max_pid = page_ids[i];
    if (count > 0 && max_pid >= vec.size()) vec.resize(max_pid + 1);
    for (uint32_t i = 0; i < count; ++i) {
        uint32_t pid = page_ids[i];
        auto& e = vec[pid];
        e.page_id = pid;
        e.token_start = pid * 4u;
        e.valid_tokens = 4u;
        e.flags = 1u;
        e.kv_scale = 1.0f;
    }
    return 0;
}

int mflashkv_set_block_index(MFlashKVEngine* eng, uint32_t layer_slot, uint32_t page_id, const MFlashBlockIndexEntry* entry) {
    if (!eng || layer_slot >= eng->cfg.num_kv_layers || !entry) return -1;
    std::lock_guard<std::mutex> lk(eng->index_mu);
    auto& vec = eng->block_index[layer_slot];
    if (page_id >= vec.size()) vec.resize(page_id + 1);
    vec[page_id] = *entry;
    return 0;
}

int mflashkv_get_block_index(MFlashKVEngine* eng, uint32_t layer_slot, uint32_t page_id, MFlashBlockIndexEntry* out_entry) {
    if (!eng || layer_slot >= eng->cfg.num_kv_layers || !out_entry) return -1;
    std::lock_guard<std::mutex> lk(eng->index_mu);
    const auto& vec = eng->block_index[layer_slot];
    if (page_id >= vec.size()) return -2;
    *out_entry = vec[page_id];
    return 0;
}

uint64_t mflashkv_prefetch_kv_async(
    MFlashKVEngine* eng, uint32_t layer_slot, const uint32_t* page_ids,
    uint32_t count, int32_t* out_cache_slots) {
    if (!eng || layer_slot >= eng->cfg.num_kv_layers || !page_ids || !out_cache_slots || count == 0) return 0;
    auto tstate = std::make_shared<TicketState>();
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
                if (s < 0) { out_cache_slots[i] = -1; continue; }
                eng->slots[s].key = key;
                eng->slots[s].valid = true;
                eng->slots[s].loading = true;
                eng->slots[s].inflight_ticket = tstate;
                eng->slots[s].pin_count++;
                eng->key_to_slot[key] = s;
                out_cache_slots[i] = s;
                eng->kv_misses.fetch_add(1, std::memory_order_relaxed);

                IOJob job;
                job.fd = eng->kv_fd;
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
    if (misses.empty() && tstate->deps.empty()) return 0;
    tstate->remaining.store(static_cast<uint32_t>(misses.size()), std::memory_order_relaxed);
    uint64_t tid = 0;
    {
        std::lock_guard<std::mutex> lk(eng->ticket_mu);
        tid = eng->next_ticket_id++;
        eng->tickets[tid] = tstate;
    }
    {
        std::lock_guard<std::mutex> lk(eng->io_mu);
        for (auto& j : misses) { j.ticket = tstate; eng->high_q.push_back(std::move(j)); }
    }
    eng->io_cv.notify_all();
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
    {
        std::unique_lock<std::mutex> lk(tstate->mu);
        tstate->cv.wait(lk, [&]() { return tstate->remaining.load(std::memory_order_acquire) == 0; });
    }
    eng->total_wait_us.fetch_add(
        static_cast<uint64_t>(std::chrono::duration_cast<std::chrono::microseconds>(Clock::now() - t0).count()),
        std::memory_order_relaxed);
    return tstate->error.load(std::memory_order_relaxed);
}

void mflashkv_unpin_slots(MFlashKVEngine* eng, const int32_t* cache_slots, uint32_t count) {
    if (!eng || !cache_slots) return;
    std::lock_guard<std::mutex> lk(eng->cache_mu);
    for (uint32_t i = 0; i < count; ++i) {
        int32_t s = cache_slots[i];
        if (s >= 0 && static_cast<uint32_t>(s) < eng->cfg.cache_capacity_pages && eng->slots[s].pin_count > 0) {
            eng->slots[s].pin_count--;
        }
    }
}

int mflashkv_gather_kv_sync(MFlashKVEngine* eng, uint32_t layer_slot, const uint32_t* page_ids, uint32_t count, int32_t* out_cache_slots) {
    uint64_t tid = mflashkv_prefetch_kv_async(eng, layer_slot, page_ids, count, out_cache_slots);
    return mflashkv_wait(eng, tid);
}

int mflashkv_gather_copy_sync(MFlashKVEngine* eng, uint32_t layer_slot, const uint32_t* page_ids, uint32_t count, void* dst_pages) {
    if (!eng || !page_ids || !dst_pages || count == 0) return 0;
    std::vector<int32_t> slots(count, -1);
    int rc = mflashkv_gather_kv_sync(eng, layer_slot, page_ids, count, slots.data());
    if (rc != 0) { mflashkv_unpin_slots(eng, slots.data(), count); return rc; }
    const size_t pb = eng->cfg.page_bytes;
    uint8_t* dst = static_cast<uint8_t*>(dst_pages);
    int err = 0;
    for (uint32_t i = 0; i < count; ++i) {
        if (slots[i] < 0) { err = -3; break; }
        std::memcpy(dst + static_cast<size_t>(i) * pb, eng->pool_ptr + static_cast<size_t>(slots[i]) * pb, pb);
    }
    mflashkv_unpin_slots(eng, slots.data(), count);
    return err;
}

uint64_t mflashkv_read_file_async(
    MFlashKVEngine* eng, int fd, const uint64_t* file_offsets,
    const uint64_t* sizes, void* const* dst_ptrs, uint32_t count, int priority) {
    if (!eng || fd < 0 || !file_offsets || !sizes || !dst_ptrs || count == 0) return 0;
    auto tstate = std::make_shared<TicketState>();
    tstate->remaining.store(count, std::memory_order_relaxed);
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
    std::lock_guard<std::mutex> lk(eng->cache_mu);
    out_stats->cache_used_pages = eng->used_pages;
    out_stats->cache_capacity_pages = eng->cfg.cache_capacity_pages;
}

uint64_t mflashkv_eviction_count(MFlashKVEngine* eng) {
    return eng ? eng->kv_evictions.load(std::memory_order_relaxed) : 0;
}

int mflashkv_thermal_state(void) {
    return 0;
}

int mflashkv_flush_dirty(MFlashKVEngine* eng) {
    return eng ? 0 : -1;
}

int mflashkv_save_session_index(MFlashKVEngine* eng, const char* index_path) {
    return mflashkv_detail::save_session_index_impl(eng, index_path, kHeaderMagic);
}

int mflashkv_load_session_index(MFlashKVEngine* eng, const char* index_path) {
    return mflashkv_detail::load_session_index_impl(eng, index_path, kHeaderMagic);
}

} // extern "C"
