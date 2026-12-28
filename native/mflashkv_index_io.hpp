#pragma once
/*
 * Shared POSIX session block-index save/load helpers for macOS and Linux backends.
 * Both MFlashKVEngine definitions expose: kv_fd, index_mu, block_index, cfg.num_kv_layers.
 */
#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>

#include <cstdint>
#include <mutex>
#include <string>
#include <vector>

#include "mflashkv_io.h"

namespace mflashkv_detail {

template <typename EngineT>
inline int save_session_index_impl(EngineT* eng, const char* index_path, uint32_t magic) {
    if (!eng || !index_path) return -1;
    if (::fsync(eng->kv_fd) != 0) return -2;

    std::string tmp_path = std::string(index_path) + ".tmp";
    int fd = ::open(tmp_path.c_str(), O_WRONLY | O_CREAT | O_TRUNC, 0644);
    if (fd < 0) return -3;

    std::lock_guard<std::mutex> lk(eng->index_mu);
    uint32_t hdr[2] = {magic, static_cast<uint32_t>(eng->block_index.size())};
    if (::write(fd, hdr, sizeof(hdr)) != static_cast<ssize_t>(sizeof(hdr))) {
        ::close(fd);
        return -4;
    }
    for (const auto& vec : eng->block_index) {
        uint32_t n = static_cast<uint32_t>(vec.size());
        if (::write(fd, &n, sizeof(n)) != static_cast<ssize_t>(sizeof(n))) {
            ::close(fd);
            return -5;
        }
        if (n > 0) {
            size_t bytes = static_cast<size_t>(n) * sizeof(MFlashBlockIndexEntry);
            if (::write(fd, vec.data(), bytes) != static_cast<ssize_t>(bytes)) {
                ::close(fd);
                return -6;
            }
        }
    }
    ::fsync(fd);
    ::close(fd);
    return (::rename(tmp_path.c_str(), index_path) == 0) ? 0 : -7;
}

template <typename EngineT>
inline int load_session_index_impl(EngineT* eng, const char* index_path, uint32_t magic) {
    if (!eng || !index_path) return -1;
    int fd = ::open(index_path, O_RDONLY);
    if (fd < 0) return -2;

    struct stat st{};
    if (::fstat(fd, &st) != 0 || st.st_size < static_cast<off_t>(sizeof(uint32_t) * 2)) {
        ::close(fd);
        return -3;
    }
    uint64_t remaining = static_cast<uint64_t>(st.st_size);

    uint32_t hdr[2] = {0, 0};
    if (::read(fd, hdr, sizeof(hdr)) != static_cast<ssize_t>(sizeof(hdr)) ||
        hdr[0] != magic || hdr[1] != eng->cfg.num_kv_layers) {
        ::close(fd);
        return -3;
    }
    remaining -= sizeof(hdr);

    std::vector<std::vector<MFlashBlockIndexEntry>> parsed(hdr[1]);
    for (uint32_t l = 0; l < hdr[1]; ++l) {
        if (remaining < sizeof(uint32_t)) {
            ::close(fd);
            return -4;
        }
        uint32_t n = 0;
        if (::read(fd, &n, sizeof(n)) != static_cast<ssize_t>(sizeof(n))) {
            ::close(fd);
            return -4;
        }
        remaining -= sizeof(n);
        uint64_t bytes = static_cast<uint64_t>(n) * sizeof(MFlashBlockIndexEntry);
        if (bytes > remaining) {
            ::close(fd);
            return -5;
        }
        parsed[l].resize(n);
        if (n > 0) {
            if (::read(fd, parsed[l].data(), static_cast<size_t>(bytes)) != static_cast<ssize_t>(bytes)) {
                ::close(fd);
                return -5;
            }
            remaining -= bytes;
        }
    }
    ::close(fd);
    std::lock_guard<std::mutex> lk(eng->index_mu);
    eng->block_index.swap(parsed);
    return 0;
}

} // namespace mflashkv_detail
