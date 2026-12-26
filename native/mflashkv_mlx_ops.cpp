// native/mflashkv_mlx_ops.cpp
// Native C++20 MLX Primitive for zero-sync, zero-copy SSD/LRU KV gather during S==1 decode.
// Gathers complete pages from MFlashKVEngine directly into [1, 2, M, 256] bfloat16 output
// in unified memory — zero Python/NumPy/ctypes, zero per-layer mx.eval() stalls.

#include <nanobind/nanobind.h>
#include <nanobind/stl/pair.h>

#include <mlx/allocator.h>
#include <mlx/array.h>
#include <mlx/backend/cpu/encoder.h>
#include <mlx/device.h>
#include <mlx/ops.h>
#include <mlx/primitives.h>
#include <mlx/stream.h>
#include <mlx/types/half_types.h>

#include "mflashkv_io.h"

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <memory>
#include <stdexcept>
#include <vector>

namespace nb = nanobind;
namespace mx = mlx::core;

namespace {

constexpr int kTokensPerPage = 4;
constexpr int kNumKvHeads = 2;
constexpr int kHeadDim = 256;

// Precomputed OCP FP8 E4M3fn -> float32 lookup table (matches mlx::core::from_fp8)
struct FP8Lut {
    float table[256];
    constexpr FP8Lut() : table{} {
        for (int i = 0; i < 256; ++i) {
            int sign = (i >> 7) & 1;
            int exp = (i >> 3) & 0xF;
            int mant = i & 0x7;
            float val = 0.0f;
            if (exp == 0) {
                val = (static_cast<float>(mant) / 8.0f) * (1.0f / 64.0f);
            } else if (exp == 15 && mant == 7) {
                val = 0.0f;
            } else {
                float m = 1.0f + static_cast<float>(mant) / 8.0f;
                int e = exp - 7;
                float p = 1.0f;
                if (e >= 0) {
                    for (int k = 0; k < e; ++k) p *= 2.0f;
                } else {
                    for (int k = 0; k < -e; ++k) p *= 0.5f;
                }
                val = m * p;
            }
            table[i] = sign ? -val : val;
        }
    }
};

constexpr FP8Lut kFp8Lut{};

inline uint16_t float_to_bf16_bits(float f) {
    uint32_t u;
    std::memcpy(&u, &f, sizeof(u));
    uint32_t lsb = (u >> 16) & 1u;
    uint32_t rounding_bias = 0x7FFFu + lsb;
    return static_cast<uint16_t>((u + rounding_bias) >> 16);
}

class MFlashKVGatherDecode : public mx::Primitive {
  public:
    MFlashKVGatherDecode(
        mx::Stream stream,
        MFlashKVEngine* engine,
        uint32_t layer_slot,
        uint32_t n_complete_pages,
        bool use_bf16_pages,
        const float* page_scales_ptr)
        : mx::Primitive(stream),
          engine_(engine),
          layer_slot_(layer_slot),
          n_complete_pages_(n_complete_pages),
          use_bf16_pages_(use_bf16_pages),
          page_scales_ptr_(page_scales_ptr) {}

    void eval_cpu(
        const std::vector<mx::array>& inputs,
        std::vector<mx::array>& outputs) override {
        // inputs[0]: tok   [1, 1, M] int32
        // inputs[1]: valid [1, 1, M] bool
        const mx::array& tok_arr = inputs[0];
        const mx::array& valid_arr = inputs[1];
        const int M = tok_arr.shape(2);

        mx::array& k_out = outputs[0]; // [1, 2, M, 256] bfloat16
        mx::array& v_out = outputs[1]; // [1, 2, M, 256] bfloat16

        const size_t out_elems = static_cast<size_t>(kNumKvHeads) * M * kHeadDim;
        const size_t out_bytes = out_elems * sizeof(uint16_t);
        k_out.set_data(mx::allocator::malloc(out_bytes));
        v_out.set_data(mx::allocator::malloc(out_bytes));

        auto* k_dst = reinterpret_cast<uint16_t*>(k_out.data<mx::bfloat16_t>());
        auto* v_dst = reinterpret_cast<uint16_t*>(v_out.data<mx::bfloat16_t>());
        const int32_t* tok = tok_arr.data<int32_t>();
        const bool* valid = valid_arr.data<bool>();

        MFlashKVEngine* engine = engine_;
        const uint32_t layer_slot = layer_slot_;
        const uint32_t n_complete_pages = n_complete_pages_;
        const bool use_bf16_pages = use_bf16_pages_;
        const float* page_scales_ptr = page_scales_ptr_;

        auto& encoder = mx::cpu::get_command_encoder(stream());
        encoder.set_input_array(tok_arr);
        encoder.set_input_array(valid_arr);
        encoder.set_output_array(k_out);
        encoder.set_output_array(v_out);
        encoder.dispatch([=]() {
            std::memset(k_dst, 0, out_bytes);
            std::memset(v_dst, 0, out_bytes);

            // 1. Collect unique complete page IDs in C++
            std::vector<uint32_t> unique_pids;
            unique_pids.reserve(64);
            const int32_t complete_tok_limit = static_cast<int32_t>(n_complete_pages) * kTokensPerPage;
            for (int m = 0; m < M; ++m) {
                if (!valid[m]) continue;
                int32_t t = tok[m];
                if (t >= 0 && t < complete_tok_limit) {
                    unique_pids.push_back(static_cast<uint32_t>(t / kTokensPerPage));
                }
            }
            std::sort(unique_pids.begin(), unique_pids.end());
            unique_pids.erase(std::unique(unique_pids.begin(), unique_pids.end()), unique_pids.end());

            if (unique_pids.empty()) {
                return;
            }

            // 2. Gather from native LRU/NVMe pool (zero-copy pointer into shared MTLBuffer)
            std::vector<int32_t> slots(unique_pids.size(), -1);
            int rc = mflashkv_gather_kv_sync(
                engine,
                layer_slot,
                unique_pids.data(),
                static_cast<uint32_t>(unique_pids.size()),
                slots.data());
            if (rc != 0) {
                mflashkv_unpin_slots(engine, slots.data(), static_cast<uint32_t>(slots.size()));
                throw std::runtime_error("mflashkv_gather_kv_sync failed inside C++ MLX primitive");
            }

            const uint8_t* pool_ptr = static_cast<const uint8_t*>(mflashkv_cache_pool_ptr(engine));
            const size_t page_bytes = use_bf16_pages ? (4096u * 2u) : 4096u;

            // 3. Unpack directly into [1, 2, M, 256] bfloat16 output
            for (int m = 0; m < M; ++m) {
                if (!valid[m]) continue;
                int32_t t = tok[m];
                if (t < 0 || t >= complete_tok_limit) continue;

                uint32_t pid = static_cast<uint32_t>(t / kTokensPerPage);
                int rem = t % kTokensPerPage;
                auto it = std::lower_bound(unique_pids.begin(), unique_pids.end(), pid);
                size_t idx = static_cast<size_t>(it - unique_pids.begin());
                int32_t slot = slots[idx];
                if (slot < 0) continue;

                const uint8_t* page_base = pool_ptr + static_cast<size_t>(slot) * page_bytes;
                if (use_bf16_pages) {
                    const uint16_t* p16 = reinterpret_cast<const uint16_t*>(page_base);
                    const size_t tok_off = static_cast<size_t>(rem) * 2 * kNumKvHeads * kHeadDim;
                    for (int h = 0; h < kNumKvHeads; ++h) {
                        const uint16_t* src_k = p16 + tok_off + static_cast<size_t>(h) * kHeadDim;
                        const uint16_t* src_v = p16 + tok_off + static_cast<size_t>(kNumKvHeads + h) * kHeadDim;
                        uint16_t* dst_k = k_dst + (static_cast<size_t>(h) * M + m) * kHeadDim;
                        uint16_t* dst_v = v_dst + (static_cast<size_t>(h) * M + m) * kHeadDim;
                        std::memcpy(dst_k, src_k, kHeadDim * sizeof(uint16_t));
                        std::memcpy(dst_v, src_v, kHeadDim * sizeof(uint16_t));
                    }
                } else {
                    const size_t tok_off = static_cast<size_t>(rem) * 2 * kNumKvHeads * kHeadDim;
                    const float* sc = page_scales_ptr + static_cast<size_t>(pid) * 2 * kNumKvHeads;
                    for (int h = 0; h < kNumKvHeads; ++h) {
                        const uint8_t* src_k = page_base + tok_off + static_cast<size_t>(h) * kHeadDim;
                        const uint8_t* src_v = page_base + tok_off + static_cast<size_t>(kNumKvHeads + h) * kHeadDim;
                        uint16_t* dst_k = k_dst + (static_cast<size_t>(h) * M + m) * kHeadDim;
                        uint16_t* dst_v = v_dst + (static_cast<size_t>(h) * M + m) * kHeadDim;
                        const float sk = sc[h];
                        const float sv = sc[kNumKvHeads + h];
                        for (int d = 0; d < kHeadDim; ++d) {
                            dst_k[d] = float_to_bf16_bits(kFp8Lut.table[src_k[d]] * sk);
                            dst_v[d] = float_to_bf16_bits(kFp8Lut.table[src_v[d]] * sv);
                        }
                    }
                }
            }

            // 4. Immediately unpin LRU slots
            mflashkv_unpin_slots(engine, slots.data(), static_cast<uint32_t>(slots.size()));
        });
    }

    void eval_gpu(
        const std::vector<mx::array>& inputs,
        std::vector<mx::array>& outputs) override {
        eval_cpu(inputs, outputs);
    }

    const char* name() const override { return "MFlashKVGatherDecode"; }

  private:
    MFlashKVEngine* engine_;
    uint32_t layer_slot_;
    uint32_t n_complete_pages_;
    bool use_bf16_pages_;
    const float* page_scales_ptr_;
};

std::pair<mx::array, mx::array> gather_decode_kv(
    uintptr_t engine_ptr,
    uint32_t layer_slot,
    const mx::array& tok,
    const mx::array& valid,
    uint32_t n_complete_pages,
    bool use_bf16_pages,
    uintptr_t page_scales_ptr) {
    auto* eng = reinterpret_cast<MFlashKVEngine*>(engine_ptr);
    const auto* scales = reinterpret_cast<const float*>(page_scales_ptr);

    mx::Stream cpu_stream = mx::default_stream(mx::Device::cpu);
    mx::array tok_c = mx::contiguous(mx::astype(tok, mx::int32, cpu_stream), false, cpu_stream);
    mx::array val_c = mx::contiguous(mx::astype(valid, mx::bool_, cpu_stream), false, cpu_stream);

    int M = tok_c.shape(2);
    mx::Shape out_shape = {1, kNumKvHeads, M, kHeadDim};
    auto prim = std::make_shared<MFlashKVGatherDecode>(
        cpu_stream, eng, layer_slot, n_complete_pages, use_bf16_pages, scales);

    auto outs = mx::array::make_arrays(
        {out_shape, out_shape},
        {mx::bfloat16, mx::bfloat16},
        prim,
        {tok_c, val_c});
    return {outs[0], outs[1]};
}

} // namespace

NB_MODULE(_cpp_ops, m) {
    m.doc() = "Native C++20 MLX primitives for mflashkv-mac";
    m.def(
        "gather_decode_kv",
        &gather_decode_kv,
        nb::arg("engine_ptr"),
        nb::arg("layer_slot"),
        nb::arg("tok"),
        nb::arg("valid"),
        nb::arg("n_complete_pages"),
        nb::arg("use_bf16_pages"),
        nb::arg("page_scales_ptr"));
}
