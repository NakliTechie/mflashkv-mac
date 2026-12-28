// bench/ssd_microbench.mm
// Mixed-load SSD contention microbenchmark for mflashkv-mac.
// Compares MTLIOCommandQueue vs. threaded pread(F_NOCACHE) into shared MTLBuffers
// under concurrent 4 KiB random KV reads + 0.5-2 MB sequential expert reads.
//
// Build:
//   clang++ -std=c++20 -O2 -fobjc-arc -framework Foundation -framework Metal \
//     bench/ssd_microbench.mm -o build/ssd_microbench

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <csignal>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <filesystem>
#include <mutex>
#include <numeric>
#include <random>
#include <string>
#include <sys/stat.h>
#include <thread>
#include <unistd.h>
#include <vector>

namespace fs = std::filesystem;
using Clock = std::chrono::steady_clock;

static std::string g_temp_dir;

static void cleanup_temp_dir() {
    if (!g_temp_dir.empty()) {
        std::error_code ec;
        fs::remove_all(g_temp_dir, ec);
    }
}

static void signal_handler(int sig) {
    cleanup_temp_dir();
    std::_Exit(128 + sig);
}

struct LatencyStats {
    double p50_us = 0.0;
    double p95_us = 0.0;
    double p99_us = 0.0;
    double max_us = 0.0;
    double mean_us = 0.0;
    double throughput_mbs = 0.0;
    size_t count = 0;
};

static LatencyStats compute_stats(std::vector<double> samples_us, double total_bytes, double wall_s) {
    LatencyStats s;
    s.count = samples_us.size();
    if (samples_us.empty()) return s;
    std::sort(samples_us.begin(), samples_us.end());
    auto pct = [&](double p) {
        size_t idx = static_cast<size_t>(std::ceil(p * samples_us.size())) - 1;
        idx = std::min(idx, samples_us.size() - 1);
        return samples_us[idx];
    };
    s.p50_us = pct(0.50);
    s.p95_us = pct(0.95);
    s.p99_us = pct(0.99);
    s.max_us = samples_us.back();
    s.mean_us = std::accumulate(samples_us.begin(), samples_us.end(), 0.0) / samples_us.size();
    s.throughput_mbs = (wall_s > 0.0) ? (total_bytes / (1024.0 * 1024.0)) / wall_s : 0.0;
    return s;
}

static bool create_test_file(const std::string& path, size_t size_bytes) {
    int fd = ::open(path.c_str(), O_CREAT | O_TRUNC | O_WRONLY, 0644);
    if (fd < 0) {
        perror("open create_test_file");
        return false;
    }
    ::fcntl(fd, F_NOCACHE, 1);

    constexpr size_t kChunk = 4 * 1024 * 1024;
    std::vector<uint8_t> buf(kChunk);
    for (size_t i = 0; i < kChunk; i += 4) {
        uint32_t v = static_cast<uint32_t>(i * 2654435761u);
        std::memcpy(buf.data() + i, &v, 4);
    }

    size_t written = 0;
    while (written < size_bytes) {
        size_t n = std::min(kChunk, size_bytes - written);
        ssize_t w = ::write(fd, buf.data(), n);
        if (w <= 0) {
            perror("write create_test_file");
            ::close(fd);
            return false;
        }
        written += static_cast<size_t>(w);
    }
    ::fsync(fd);
    ::close(fd);
    return true;
}

struct BenchConfig {
    size_t file_size_bytes = 400ULL * 1024 * 1024; // 400 MiB (under 500 MB cap)
    size_t kv_page_bytes = 4096;                   // 4 KiB MFlashKV page
    size_t kv_pages_per_batch = 64;                // 64 pages = 256 KiB per lookahead burst
    size_t expert_bytes = 1024 * 1024;             // 1 MiB sequential expert read (0.5-2 MB range)
    size_t experts_per_batch = 2;                  // 2 cold experts streamed concurrently
    int iterations = 120;
    int warmup = 15;
    int pread_threads = 8;
};

struct BenchResult {
    std::string name;
    LatencyStats kv_batch;
    LatencyStats expert_batch;
    LatencyStats combined_batch;
    uint64_t checksum = 0;
};

// Mode 1: Threaded pread(F_NOCACHE) directly into MTLBuffer(storageModeShared).contents
static BenchResult run_pread_bench(id<MTLDevice> device, const std::string& file_path, const BenchConfig& cfg) {
    BenchResult res;
    res.name = "pread(F_NOCACHE) -> MTLBuffer(Shared) [" + std::to_string(cfg.pread_threads) + " threads]";

    int fd = ::open(file_path.c_str(), O_RDONLY);
    if (fd < 0) {
        perror("open pread");
        return res;
    }
    ::fcntl(fd, F_NOCACHE, 1);

    const size_t kv_buf_bytes = cfg.kv_pages_per_batch * cfg.kv_page_bytes;
    const size_t exp_buf_bytes = cfg.experts_per_batch * cfg.expert_bytes;

    id<MTLBuffer> kv_buf = [device newBufferWithLength:kv_buf_bytes options:MTLResourceStorageModeShared];
    id<MTLBuffer> exp_buf = [device newBufferWithLength:exp_buf_bytes options:MTLResourceStorageModeShared];
    uint8_t* kv_ptr = static_cast<uint8_t*>([kv_buf contents]);
    uint8_t* exp_ptr = static_cast<uint8_t*>([exp_buf contents]);

    const size_t kv_region_pages = (cfg.file_size_bytes / 2) / cfg.kv_page_bytes;
    const size_t exp_region_offset = cfg.file_size_bytes / 2;
    const size_t exp_region_slots = (cfg.file_size_bytes / 2) / cfg.expert_bytes;

    std::mt19937_64 rng(42);
    std::uniform_int_distribution<size_t> kv_dist(0, kv_region_pages - 1);
    std::uniform_int_distribution<size_t> exp_dist(0, exp_region_slots - 1);

    std::vector<double> kv_lat_us;
    std::vector<double> exp_lat_us;
    std::vector<double> comb_lat_us;
    kv_lat_us.reserve(cfg.iterations);
    exp_lat_us.reserve(cfg.iterations);
    comb_lat_us.reserve(cfg.iterations);

    double total_kv_bytes = 0.0;
    double total_exp_bytes = 0.0;
    double total_wall_s = 0.0;
    uint64_t checksum = 0;

    std::vector<size_t> kv_offsets(cfg.kv_pages_per_batch);
    std::vector<size_t> exp_offsets(cfg.experts_per_batch);

    for (int iter = -cfg.warmup; iter < cfg.iterations; ++iter) {
        for (size_t i = 0; i < cfg.kv_pages_per_batch; ++i) {
            kv_offsets[i] = kv_dist(rng) * cfg.kv_page_bytes;
        }
        for (size_t i = 0; i < cfg.experts_per_batch; ++i) {
            exp_offsets[i] = exp_region_offset + exp_dist(rng) * cfg.expert_bytes;
        }

        auto t0 = Clock::now();
        std::atomic<double> kv_done_us{0.0};
        std::atomic<double> exp_done_us{0.0};

        // Launch KV random 4 KiB reads and expert sequential reads concurrently
        std::thread kv_group([&]() {
            int nthreads = std::min(cfg.pread_threads, static_cast<int>(cfg.kv_pages_per_batch));
            std::vector<std::thread> workers;
            workers.reserve(nthreads);
            std::atomic<size_t> next_idx{0};
            for (int t = 0; t < nthreads; ++t) {
                workers.emplace_back([&]() {
                    while (true) {
                        size_t idx = next_idx.fetch_add(1, std::memory_order_relaxed);
                        if (idx >= cfg.kv_pages_per_batch) break;
                        ssize_t r = ::pread(fd, kv_ptr + idx * cfg.kv_page_bytes, cfg.kv_page_bytes,
                                            static_cast<off_t>(kv_offsets[idx]));
                        if (r != static_cast<ssize_t>(cfg.kv_page_bytes)) {
                            std::fprintf(stderr, "short kv pread: %zd\n", r);
                        }
                    }
                });
            }
            for (auto& w : workers) w.join();
            kv_done_us.store(std::chrono::duration<double, std::micro>(Clock::now() - t0).count());
        });

        std::thread exp_group([&]() {
            std::vector<std::thread> workers;
            workers.reserve(cfg.experts_per_batch);
            for (size_t i = 0; i < cfg.experts_per_batch; ++i) {
                workers.emplace_back([&, i]() {
                    ssize_t r = ::pread(fd, exp_ptr + i * cfg.expert_bytes, cfg.expert_bytes,
                                        static_cast<off_t>(exp_offsets[i]));
                    if (r != static_cast<ssize_t>(cfg.expert_bytes)) {
                        std::fprintf(stderr, "short exp pread: %zd\n", r);
                    }
                });
            }
            for (auto& w : workers) w.join();
            exp_done_us.store(std::chrono::duration<double, std::micro>(Clock::now() - t0).count());
        });

        kv_group.join();
        exp_group.join();
        double comb_us = std::chrono::duration<double, std::micro>(Clock::now() - t0).count();

        checksum ^= kv_ptr[0] ^ exp_ptr[0];

        if (iter >= 0) {
            kv_lat_us.push_back(kv_done_us.load());
            exp_lat_us.push_back(exp_done_us.load());
            comb_lat_us.push_back(comb_us);
            total_kv_bytes += static_cast<double>(kv_buf_bytes);
            total_exp_bytes += static_cast<double>(exp_buf_bytes);
            total_wall_s += comb_us / 1e6;
        }
    }

    ::close(fd);
    res.kv_batch = compute_stats(kv_lat_us, total_kv_bytes, total_wall_s);
    res.expert_batch = compute_stats(exp_lat_us, total_exp_bytes, total_wall_s);
    res.combined_batch = compute_stats(comb_lat_us, total_kv_bytes + total_exp_bytes, total_wall_s);
    res.checksum = checksum;
    return res;
}

// Mode 2: MTLIOCommandQueue (High priority queue for 4 KiB KV reads + Normal priority queue for expert reads)
static BenchResult run_mtlio_bench(id<MTLDevice> device, const std::string& file_path, const BenchConfig& cfg) {
    BenchResult res;
    res.name = "MTLIOCommandQueue (High-prio KV + Normal-prio Expert)";

    NSError* err = nil;
    NSURL* url = [NSURL fileURLWithPath:[NSString stringWithUTF8String:file_path.c_str()]];
    id<MTLIOFileHandle> handle = [device newIOFileHandleWithURL:url error:&err];
    if (!handle || err) {
        std::fprintf(stderr, "newIOFileHandleWithURL failed: %s\n",
                     err ? [[err localizedDescription] UTF8String] : "unknown");
        return res;
    }

    MTLIOCommandQueueDescriptor* hiDesc = [[MTLIOCommandQueueDescriptor alloc] init];
    hiDesc.type = MTLIOCommandQueueTypeConcurrent;
    hiDesc.priority = MTLIOPriorityHigh;
    id<MTLIOCommandQueue> kv_queue = [device newIOCommandQueueWithDescriptor:hiDesc error:&err];

    MTLIOCommandQueueDescriptor* normDesc = [[MTLIOCommandQueueDescriptor alloc] init];
    normDesc.type = MTLIOCommandQueueTypeConcurrent;
    normDesc.priority = MTLIOPriorityNormal;
    id<MTLIOCommandQueue> exp_queue = [device newIOCommandQueueWithDescriptor:normDesc error:&err];

    if (!kv_queue || !exp_queue) {
        std::fprintf(stderr, "newIOCommandQueueWithDescriptor failed\n");
        return res;
    }

    const size_t kv_buf_bytes = cfg.kv_pages_per_batch * cfg.kv_page_bytes;
    const size_t exp_buf_bytes = cfg.experts_per_batch * cfg.expert_bytes;

    id<MTLBuffer> kv_buf = [device newBufferWithLength:kv_buf_bytes options:MTLResourceStorageModeShared];
    id<MTLBuffer> exp_buf = [device newBufferWithLength:exp_buf_bytes options:MTLResourceStorageModeShared];
    uint8_t* kv_ptr = static_cast<uint8_t*>([kv_buf contents]);
    uint8_t* exp_ptr = static_cast<uint8_t*>([exp_buf contents]);

    const size_t kv_region_pages = (cfg.file_size_bytes / 2) / cfg.kv_page_bytes;
    const size_t exp_region_offset = cfg.file_size_bytes / 2;
    const size_t exp_region_slots = (cfg.file_size_bytes / 2) / cfg.expert_bytes;

    std::mt19937_64 rng(42);
    std::uniform_int_distribution<size_t> kv_dist(0, kv_region_pages - 1);
    std::uniform_int_distribution<size_t> exp_dist(0, exp_region_slots - 1);

    std::vector<double> kv_lat_us;
    std::vector<double> exp_lat_us;
    std::vector<double> comb_lat_us;
    kv_lat_us.reserve(cfg.iterations);
    exp_lat_us.reserve(cfg.iterations);
    comb_lat_us.reserve(cfg.iterations);

    double total_kv_bytes = 0.0;
    double total_exp_bytes = 0.0;
    double total_wall_s = 0.0;
    uint64_t checksum = 0;

    std::vector<size_t> kv_offsets(cfg.kv_pages_per_batch);
    std::vector<size_t> exp_offsets(cfg.experts_per_batch);

    for (int iter = -cfg.warmup; iter < cfg.iterations; ++iter) {
        @autoreleasepool {
            for (size_t i = 0; i < cfg.kv_pages_per_batch; ++i) {
                kv_offsets[i] = kv_dist(rng) * cfg.kv_page_bytes;
            }
            for (size_t i = 0; i < cfg.experts_per_batch; ++i) {
                exp_offsets[i] = exp_region_offset + exp_dist(rng) * cfg.expert_bytes;
            }

            id<MTLIOCommandBuffer> kv_cb = [kv_queue commandBuffer];
            for (size_t i = 0; i < cfg.kv_pages_per_batch; ++i) {
                [kv_cb loadBuffer:kv_buf
                           offset:i * cfg.kv_page_bytes
                             size:cfg.kv_page_bytes
                     sourceHandle:handle
               sourceHandleOffset:kv_offsets[i]];
            }

            id<MTLIOCommandBuffer> exp_cb = [exp_queue commandBuffer];
            for (size_t i = 0; i < cfg.experts_per_batch; ++i) {
                [exp_cb loadBuffer:exp_buf
                            offset:i * cfg.expert_bytes
                              size:cfg.expert_bytes
                      sourceHandle:handle
                sourceHandleOffset:exp_offsets[i]];
            }

            auto t0 = Clock::now();
            std::atomic<double> kv_done_us{0.0};
            std::atomic<double> exp_done_us{0.0};
            auto* kv_done_ptr = &kv_done_us;
            auto* exp_done_ptr = &exp_done_us;

            [kv_cb addCompletedHandler:^(id<MTLIOCommandBuffer> cb) {
                if (cb.status != MTLIOStatusComplete) {
                    std::fprintf(stderr, "kv_cb failed status=%ld\n", (long)cb.status);
                }
                kv_done_ptr->store(std::chrono::duration<double, std::micro>(Clock::now() - t0).count());
            }];
            [exp_cb addCompletedHandler:^(id<MTLIOCommandBuffer> cb) {
                if (cb.status != MTLIOStatusComplete) {
                    std::fprintf(stderr, "exp_cb failed status=%ld\n", (long)cb.status);
                }
                exp_done_ptr->store(std::chrono::duration<double, std::micro>(Clock::now() - t0).count());
            }];

            [kv_cb commit];
            [exp_cb commit];
            [kv_cb waitUntilCompleted];
            [exp_cb waitUntilCompleted];
            double comb_us = std::chrono::duration<double, std::micro>(Clock::now() - t0).count();

            checksum ^= kv_ptr[0] ^ exp_ptr[0];

            if (iter >= 0) {
                kv_lat_us.push_back(kv_done_us.load());
                exp_lat_us.push_back(exp_done_us.load());
                comb_lat_us.push_back(comb_us);
                total_kv_bytes += static_cast<double>(kv_buf_bytes);
                total_exp_bytes += static_cast<double>(exp_buf_bytes);
                total_wall_s += comb_us / 1e6;
            }
        }
    }

    res.kv_batch = compute_stats(kv_lat_us, total_kv_bytes, total_wall_s);
    res.expert_batch = compute_stats(exp_lat_us, total_exp_bytes, total_wall_s);
    res.combined_batch = compute_stats(comb_lat_us, total_kv_bytes + total_exp_bytes, total_wall_s);
    res.checksum = checksum;
    return res;
}

static void print_result(const BenchResult& r, size_t kv_pages, size_t exp_count, size_t exp_kb) {
    std::printf("\n=== %s ===\n", r.name.c_str());
    std::printf("  KV burst (%zu x 4 KiB random):   P50 = %7.1f us | P95 = %7.1f us | P99 = %7.1f us | Max = %7.1f us\n",
                kv_pages, r.kv_batch.p50_us, r.kv_batch.p95_us, r.kv_batch.p99_us, r.kv_batch.max_us);
    std::printf("  Expert burst (%zu x %zu KiB seq): P50 = %7.1f us | P95 = %7.1f us | P99 = %7.1f us | Max = %7.1f us\n",
                exp_count, exp_kb, r.expert_batch.p50_us, r.expert_batch.p95_us, r.expert_batch.p99_us, r.expert_batch.max_us);
    std::printf("  Combined wall-clock:              P50 = %7.1f us | P99 = %7.1f us | Agg BW = %6.1f MiB/s | chk=%llu\n",
                r.combined_batch.p50_us, r.combined_batch.p99_us, r.combined_batch.throughput_mbs,
                static_cast<unsigned long long>(r.checksum));
}

int main(int argc, char** argv) {
    std::signal(SIGINT, signal_handler);
    std::signal(SIGTERM, signal_handler);

    @autoreleasepool {
        id<MTLDevice> device = MTLCreateSystemDefaultDevice();
        if (!device) {
            std::fprintf(stderr, "No Metal device found.\n");
            return 1;
        }
        std::printf("Device: %s\n", [[device name] UTF8String]);

        // Create single capped temp directory on internal NVMe (/tmp)
        char tmpl[] = "/tmp/mflashkv_ssd_bench_XXXXXX";
        char* dir = ::mkdtemp(tmpl);
        if (!dir) {
            perror("mkdtemp");
            return 1;
        }
        g_temp_dir = dir;
        std::string file_path = g_temp_dir + "/ssd_bench_400m.bin";

        BenchConfig cfg;
        bool custom_profile = (argc > 1);
        size_t custom_expert_kb = 1024;
        size_t custom_kv_pages = 64;
        if (argc > 1) custom_expert_kb = static_cast<size_t>(std::stoul(argv[1]));
        if (argc > 2) custom_kv_pages = static_cast<size_t>(std::stoul(argv[2]));

        std::printf("Temp dir: %s (fresh %.1f MiB F_NOCACHE file per run to prevent OS page-cache bleed)\n",
                    g_temp_dir.c_str(), cfg.file_size_bytes / (1024.0 * 1024.0));

        // Sweep 3 representative mixed-load profiles (or 1 custom profile when CLI args are given)
        struct Profile {
            std::string label;
            size_t kv_pages;
            size_t experts;
            size_t expert_kb;
        };
        std::vector<Profile> profiles;
        if (custom_profile) {
            profiles.push_back({
                "Custom (" + std::to_string(custom_kv_pages) + "x4KiB KV + 2x" + std::to_string(custom_expert_kb) + "KiB expert)",
                custom_kv_pages,
                2,
                custom_expert_kb,
            });
        } else {
            profiles = {
                {"Light  (64x4KiB KV + 2x512KiB expert)",  64, 2, 512},
                {"Medium (64x4KiB KV + 2x1MiB expert)",   64, 2, 1024},
                {"Heavy  (128x4KiB KV + 4x1MiB expert)", 128, 4, 1024},
            };
        }

        int run_id = 0;
        for (const auto& p : profiles) {
            std::printf("\n======================================================================\n");
            std::printf("PROFILE: %s\n", p.label.c_str());
            std::printf("======================================================================\n");
            BenchConfig run_cfg = cfg;
            run_cfg.kv_pages_per_batch = p.kv_pages;
            run_cfg.experts_per_batch = p.experts;
            run_cfg.expert_bytes = p.expert_kb * 1024;

            std::string pread_file = g_temp_dir + "/bench_pread_" + std::to_string(run_id) + ".bin";
            if (!create_test_file(pread_file, cfg.file_size_bytes)) {
                cleanup_temp_dir();
                return 1;
            }
            auto r_pread = run_pread_bench(device, pread_file, run_cfg);
            ::unlink(pread_file.c_str());
            if (r_pread.combined_batch.p50_us <= 0.0) {
                std::fprintf(stderr, "pread benchmark failed for profile %s\n", p.label.c_str());
                cleanup_temp_dir();
                return 1;
            }
            print_result(r_pread, p.kv_pages, p.experts, p.expert_kb);

            std::string mtlio_file = g_temp_dir + "/bench_mtlio_" + std::to_string(run_id) + ".bin";
            if (!create_test_file(mtlio_file, cfg.file_size_bytes)) {
                cleanup_temp_dir();
                return 1;
            }
            auto r_mtlio = run_mtlio_bench(device, mtlio_file, run_cfg);
            ::unlink(mtlio_file.c_str());
            if (r_mtlio.combined_batch.p50_us <= 0.0) {
                std::fprintf(stderr, "MTLIO benchmark failed for profile %s\n", p.label.c_str());
                cleanup_temp_dir();
                return 1;
            }
            print_result(r_mtlio, p.kv_pages, p.experts, p.expert_kb);
            ++run_id;
        }

        cleanup_temp_dir();
        std::printf("\nCleaned up temp dir: %s\n", g_temp_dir.c_str());
    }
    return 0;
}
