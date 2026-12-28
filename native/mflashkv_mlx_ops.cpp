// native/mflashkv_mlx_ops.cpp
// Native C++20 MLX Primitives + ExpertTracker for mflashkv-mac v0.4.0:
//   1. gather_decode_kv  - generalized zero-sync/zero-copy KV gather for Qwen4 & any GQA/MHA model
//   2. gather_pages_kv   - generalized page-list KV gather+dequantize for GenericSSDKVCache
//   3. put_pages_kv      - C++ BF16 / Scaled FP8 E4M3fn pack + 4 KiB pad + mflashkv_put_pages
//   4. gather_mla_pages / put_mla_pages - compressed-latent MLA KV ops (DeepSeek-V2/V3, Kimi-K2)
//   5. ExpertTracker     - C++ multi-timescale EMA eviction + online L->L+1 co-activation predictor

#include <nanobind/nanobind.h>
#include <nanobind/stl/pair.h>
#include <nanobind/stl/vector.h>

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
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <memory>
#include <stdexcept>
#include <vector>
#if defined(__aarch64__)
#include <arm_neon.h>
#endif
#if defined(__APPLE__)
#include <dispatch/dispatch.h>
#endif

namespace nb = nanobind;
namespace mx = mlx::core;

namespace {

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
constexpr float kFp8E4M3Max = 448.0f;

inline uint16_t float_to_bf16_bits(float f) {
    uint32_t u;
    std::memcpy(&u, &f, sizeof(u));
    uint32_t lsb = (u >> 16) & 1u;
    uint32_t rounding_bias = 0x7FFFu + lsb;
    return static_cast<uint16_t>((u + rounding_bias) >> 16);
}

inline float bf16_bits_to_float(uint16_t b) {
    uint32_t u = static_cast<uint32_t>(b) << 16;
    float f;
    std::memcpy(&f, &u, sizeof(f));
    return f;
}

// ARM64 NEON vectorized FP8 E4M3fn -> BF16 scaled unpack (4 elems/iter, exact RNE)
inline void fp8_to_bf16_scaled_row(
    const uint8_t* __restrict__ src,
    uint16_t* __restrict__ dst,
    int n,
    float scale) {
    int d = 0;
#if defined(__aarch64__)
    const float32x4_t vscale = vdupq_n_f32(scale);
    const uint32x4_t vone = vdupq_n_u32(1u);
    const uint32x4_t vbias_base = vdupq_n_u32(0x7FFFu);
    for (; d + 4 <= n; d += 4) {
        alignas(16) float vals[4] = {
            kFp8Lut.table[src[d]],
            kFp8Lut.table[src[d + 1]],
            kFp8Lut.table[src[d + 2]],
            kFp8Lut.table[src[d + 3]],
        };
        float32x4_t vf = vmulq_f32(vld1q_f32(vals), vscale);
        uint32x4_t vu = vreinterpretq_u32_f32(vf);
        uint32x4_t lsb = vandq_u32(vshrq_n_u32(vu, 16), vone);
        uint16x4_t bf = vshrn_n_u32(vaddq_u32(vu, vaddq_u32(vbias_base, lsb)), 16);
        vst1_u16(dst + d, bf);
    }
#endif
    for (; d < n; ++d) {
        dst[d] = float_to_bf16_bits(kFp8Lut.table[src[d]] * scale);
    }
}

// ARM64 NEON vectorized BF16 abs-max reduction (8 elems/iter)
inline float bf16_amax_row(const uint16_t* __restrict__ src, int n) {
    float amax = 0.0f;
    int d = 0;
#if defined(__aarch64__)
    float32x4_t vmax0 = vdupq_n_f32(0.0f);
    float32x4_t vmax1 = vdupq_n_f32(0.0f);
    for (; d + 8 <= n; d += 8) {
        uint16x8_t v16 = vld1q_u16(src + d);
        uint32x4_t lo = vshll_n_u16(vget_low_u16(v16), 16);
        uint32x4_t hi = vshll_high_n_u16(v16, 16);
        vmax0 = vmaxq_f32(vmax0, vabsq_f32(vreinterpretq_f32_u32(lo)));
        vmax1 = vmaxq_f32(vmax1, vabsq_f32(vreinterpretq_f32_u32(hi)));
    }
    amax = vmaxvq_f32(vmaxq_f32(vmax0, vmax1));
#endif
    for (; d < n; ++d) {
        amax = std::max(amax, std::fabs(bf16_bits_to_float(src[d])));
    }
    return amax;
}

// IEEE-754 float32 -> OCP FP8 E4M3fn (round-to-nearest-even, clamp to +-448.0)
inline uint8_t float_to_fp8_e4m3(float f) {
    uint32_t u;
    std::memcpy(&u, &f, sizeof(u));
    uint8_t sign = static_cast<uint8_t>((u >> 24) & 0x80u);
    uint32_t abs_u = u & 0x7FFFFFFFu;
    if (abs_u == 0) return sign;
    // Preserve NaN as E4M3fn NaN (0x7F / 0xFF)
    if (abs_u > 0x7F800000u) {
        return static_cast<uint8_t>(sign | 0x7Fu);
    }
    // Clamp >= 448.0 -> 0x7E (max finite E4M3fn)
    if (abs_u >= 0x43E00000u) {
        return static_cast<uint8_t>(sign | 0x7Eu);
    }
    int exp = static_cast<int>((abs_u >> 23) & 0xFFu) - 127;
    uint32_t mant = abs_u & 0x7FFFFFu;
    if (exp < -6) {
        // Subnormal in E4M3fn (min positive = 2^-9)
        int shift = (-6 - exp) + 20;
        if (shift >= 25) return sign;
        uint32_t sig = (1u << 23) | mant;
        uint32_t q = sig >> shift;
        uint32_t rem = sig & ((1u << shift) - 1u);
        uint32_t half = 1u << (shift - 1);
        if (rem > half || (rem == half && (q & 1u))) {
            q += 1u;
        }
        return static_cast<uint8_t>(sign | (q & 0x7Fu));
    }
    int fp8_exp = exp + 7;
    uint32_t q = mant >> 20;
    uint32_t rem = mant & 0xFFFFFu;
    constexpr uint32_t half = 1u << 19;
    if (rem > half || (rem == half && (q & 1u))) {
        q += 1u;
        if (q == 8u) {
            q = 0u;
            fp8_exp += 1;
        }
    }
    if (fp8_exp >= 15) {
        if (fp8_exp > 15 || q >= 7u) {
            return static_cast<uint8_t>(sign | 0x7Eu);
        }
    }
    return static_cast<uint8_t>(sign | (static_cast<uint8_t>(fp8_exp) << 3) | static_cast<uint8_t>(q));
}

inline size_t align_up_4k(size_t n) {
    return ((n + 4095u) / 4096u) * 4096u;
}

// ============================================================================
// 1. Generalized MFlashKVGatherDecode (Qwen4 + any GQA/MHA model)
// ============================================================================

class MFlashKVGatherDecode : public mx::Primitive {
  public:
    MFlashKVGatherDecode(
        mx::Stream stream,
        MFlashKVEngine* engine,
        uint32_t layer_slot,
        uint32_t n_complete_pages,
        bool use_bf16_pages,
        const float* page_scales_ptr,
        int n_kv_heads,
        int head_dim,
        int tokens_per_page,
        size_t page_bytes)
        : mx::Primitive(stream),
          engine_(engine),
          layer_slot_(layer_slot),
          n_complete_pages_(n_complete_pages),
          use_bf16_pages_(use_bf16_pages),
          page_scales_ptr_(page_scales_ptr),
          n_kv_heads_(n_kv_heads),
          head_dim_(head_dim),
          tokens_per_page_(tokens_per_page),
          page_bytes_(page_bytes) {}

    void eval_cpu(
        const std::vector<mx::array>& inputs,
        std::vector<mx::array>& outputs) override {
        const mx::array& tok_arr = inputs[0];
        const mx::array& valid_arr = inputs[1];
        const int M = tok_arr.shape(2);

        mx::array& k_out = outputs[0]; // [1, n_kv_heads, M, head_dim] bfloat16
        mx::array& v_out = outputs[1]; // [1, n_kv_heads, M, head_dim] bfloat16

        const size_t out_elems = static_cast<size_t>(n_kv_heads_) * M * head_dim_;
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
        const int n_kv_heads = n_kv_heads_;
        const int head_dim = head_dim_;
        const int tokens_per_page = tokens_per_page_;
        const size_t page_bytes = page_bytes_;

        auto& encoder = mx::cpu::get_command_encoder(stream());
        encoder.set_input_array(tok_arr);
        encoder.set_input_array(valid_arr);
        encoder.set_output_array(k_out);
        encoder.set_output_array(v_out);
        encoder.dispatch([=]() {
            std::memset(k_dst, 0, out_bytes);
            std::memset(v_dst, 0, out_bytes);

            std::vector<uint32_t> unique_pids;
            unique_pids.reserve(64);
            const int32_t complete_tok_limit = static_cast<int32_t>(n_complete_pages) * tokens_per_page;
            for (int m = 0; m < M; ++m) {
                if (!valid[m]) continue;
                int32_t t = tok[m];
                if (t >= 0 && t < complete_tok_limit) {
                    unique_pids.push_back(static_cast<uint32_t>(t / tokens_per_page));
                }
            }
            std::sort(unique_pids.begin(), unique_pids.end());
            unique_pids.erase(std::unique(unique_pids.begin(), unique_pids.end()), unique_pids.end());

            if (unique_pids.empty()) {
                return;
            }

            std::vector<int32_t> slots(unique_pids.size(), -1);
            int rc = mflashkv_gather_kv_sync(
                engine,
                layer_slot,
                unique_pids.data(),
                static_cast<uint32_t>(unique_pids.size()),
                slots.data());
            if (rc != 0) {
                mflashkv_unpin_slots(engine, slots.data(), static_cast<uint32_t>(slots.size()));
                throw std::runtime_error("mflashkv_gather_kv_sync failed inside MFlashKVGatherDecode");
            }
            for (int32_t s : slots) {
                if (s < 0) {
                    mflashkv_unpin_slots(engine, slots.data(), static_cast<uint32_t>(slots.size()));
                    throw std::runtime_error("MFlashKVGatherDecode: LRU cache exhausted (all slots pinned)");
                }
            }

            const uint8_t* pool_ptr = static_cast<const uint8_t*>(mflashkv_cache_pool_ptr(engine));

            auto unpack_token = [&](int m) {
                if (!valid[m]) return;
                int32_t t = tok[m];
                if (t < 0 || t >= complete_tok_limit) return;

                uint32_t pid = static_cast<uint32_t>(t / tokens_per_page);
                int rem = t % tokens_per_page;
                auto it = std::lower_bound(unique_pids.begin(), unique_pids.end(), pid);
                size_t idx = static_cast<size_t>(it - unique_pids.begin());
                int32_t slot = slots[idx];
                if (slot < 0) return;

                const uint8_t* page_base = pool_ptr + static_cast<size_t>(slot) * page_bytes;
                const size_t tok_off = static_cast<size_t>(rem) * 2 * n_kv_heads * head_dim;
                if (use_bf16_pages) {
                    const uint16_t* p16 = reinterpret_cast<const uint16_t*>(page_base);
                    for (int h = 0; h < n_kv_heads; ++h) {
                        const uint16_t* src_k = p16 + tok_off + static_cast<size_t>(h) * head_dim;
                        const uint16_t* src_v = p16 + tok_off + static_cast<size_t>(n_kv_heads + h) * head_dim;
                        uint16_t* dst_k = k_dst + (static_cast<size_t>(h) * M + m) * head_dim;
                        uint16_t* dst_v = v_dst + (static_cast<size_t>(h) * M + m) * head_dim;
                        std::memcpy(dst_k, src_k, static_cast<size_t>(head_dim) * sizeof(uint16_t));
                        std::memcpy(dst_v, src_v, static_cast<size_t>(head_dim) * sizeof(uint16_t));
                    }
                } else {
                    const float* sc = page_scales_ptr + static_cast<size_t>(pid) * 2 * n_kv_heads;
                    for (int h = 0; h < n_kv_heads; ++h) {
                        const uint8_t* src_k = page_base + tok_off + static_cast<size_t>(h) * head_dim;
                        const uint8_t* src_v = page_base + tok_off + static_cast<size_t>(n_kv_heads + h) * head_dim;
                        uint16_t* dst_k = k_dst + (static_cast<size_t>(h) * M + m) * head_dim;
                        uint16_t* dst_v = v_dst + (static_cast<size_t>(h) * M + m) * head_dim;
                        const float sk = sc[h];
                        const float sv = sc[n_kv_heads + h];
                        fp8_to_bf16_scaled_row(src_k, dst_k, head_dim, sk);
                        fp8_to_bf16_scaled_row(src_v, dst_v, head_dim, sv);
                    }
                }
            };

#if defined(__APPLE__)
            if (M >= 64) {
                struct Ctx { decltype(unpack_token)& fn; } ctx{unpack_token};
                dispatch_apply_f(
                    static_cast<size_t>(M),
                    dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0),
                    &ctx,
                    [](void* c, size_t m) { static_cast<Ctx*>(c)->fn(static_cast<int>(m)); });
            } else {
                for (int m = 0; m < M; ++m) unpack_token(m);
            }
#else
            for (int m = 0; m < M; ++m) unpack_token(m);
#endif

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
    int n_kv_heads_;
    int head_dim_;
    int tokens_per_page_;
    size_t page_bytes_;
};

// ============================================================================
// 2. Generalized MFlashKVGatherPages (page-list gather+unpack for GenericSSDKVCache)
// ============================================================================

class MFlashKVGatherPages : public mx::Primitive {
  public:
    MFlashKVGatherPages(
        mx::Stream stream,
        MFlashKVEngine* engine,
        uint32_t layer_slot,
        bool use_bf16_pages,
        const float* page_scales_ptr,
        int n_kv_heads,
        int head_dim,
        int tokens_per_page,
        size_t page_bytes,
        int chunk_pages)
        : mx::Primitive(stream),
          engine_(engine),
          layer_slot_(layer_slot),
          use_bf16_pages_(use_bf16_pages),
          page_scales_ptr_(page_scales_ptr),
          n_kv_heads_(n_kv_heads),
          head_dim_(head_dim),
          tokens_per_page_(tokens_per_page),
          page_bytes_(page_bytes),
          chunk_pages_(std::max(1, chunk_pages)) {}

    void eval_cpu(
        const std::vector<mx::array>& inputs,
        std::vector<mx::array>& outputs) override {
        const mx::array& pids_arr = inputs[0]; // [K] uint32
        const int K = pids_arr.shape(0);
        const int total_toks = K * tokens_per_page_;

        mx::array& k_out = outputs[0]; // [1, n_kv_heads, K*r, head_dim] bfloat16
        mx::array& v_out = outputs[1]; // [1, n_kv_heads, K*r, head_dim] bfloat16

        const size_t out_bytes = static_cast<size_t>(n_kv_heads_) * total_toks * head_dim_ * sizeof(uint16_t);
        k_out.set_data(mx::allocator::malloc(out_bytes));
        v_out.set_data(mx::allocator::malloc(out_bytes));

        auto* k_dst = reinterpret_cast<uint16_t*>(k_out.data<mx::bfloat16_t>());
        auto* v_dst = reinterpret_cast<uint16_t*>(v_out.data<mx::bfloat16_t>());
        const uint32_t* pids = pids_arr.data<uint32_t>();

        MFlashKVEngine* engine = engine_;
        const uint32_t layer_slot = layer_slot_;
        const bool use_bf16_pages = use_bf16_pages_;
        const float* page_scales_ptr = page_scales_ptr_;
        const int n_kv_heads = n_kv_heads_;
        const int head_dim = head_dim_;
        const int tokens_per_page = tokens_per_page_;
        const size_t page_bytes = page_bytes_;
        const int chunk_pages = chunk_pages_;

        auto& encoder = mx::cpu::get_command_encoder(stream());
        encoder.set_input_array(pids_arr);
        encoder.set_output_array(k_out);
        encoder.set_output_array(v_out);
        encoder.dispatch([=]() {
            if (K == 0) return;
            const uint8_t* pool_ptr = static_cast<const uint8_t*>(mflashkv_cache_pool_ptr(engine));
            std::vector<int32_t> slots(static_cast<size_t>(std::min(K, chunk_pages)), -1);

            for (int s0 = 0; s0 < K; s0 += chunk_pages) {
                int cnt = std::min(chunk_pages, K - s0);
                int rc = mflashkv_gather_kv_sync(
                    engine, layer_slot, pids + s0, static_cast<uint32_t>(cnt), slots.data());
                if (rc != 0) {
                    mflashkv_unpin_slots(engine, slots.data(), static_cast<uint32_t>(cnt));
                    throw std::runtime_error("mflashkv_gather_kv_sync failed inside MFlashKVGatherPages");
                }

                // Guard against LRU slot exhaustion before dereferencing pool_ptr
                for (int i = 0; i < cnt; ++i) {
                    if (slots[i] < 0) {
                        mflashkv_unpin_slots(engine, slots.data(), static_cast<uint32_t>(cnt));
                        throw std::runtime_error("MFlashKVGatherPages: LRU cache exhausted (all slots pinned)");
                    }
                }

                auto unpack_page = [&](int i) {
                    int32_t slot = slots[i];
                    uint32_t pid = pids[s0 + i];
                    const uint8_t* page_base = pool_ptr + static_cast<size_t>(slot) * page_bytes;
                    int tok_base = (s0 + i) * tokens_per_page;
                    if (use_bf16_pages) {
                        const uint16_t* p16 = reinterpret_cast<const uint16_t*>(page_base);
                        for (int r = 0; r < tokens_per_page; ++r) {
                            const size_t tok_off = static_cast<size_t>(r) * 2 * n_kv_heads * head_dim;
                            int t_pos = tok_base + r;
                            for (int h = 0; h < n_kv_heads; ++h) {
                                const uint16_t* src_k = p16 + tok_off + static_cast<size_t>(h) * head_dim;
                                const uint16_t* src_v = p16 + tok_off + static_cast<size_t>(n_kv_heads + h) * head_dim;
                                uint16_t* dst_k = k_dst + (static_cast<size_t>(h) * total_toks + t_pos) * head_dim;
                                uint16_t* dst_v = v_dst + (static_cast<size_t>(h) * total_toks + t_pos) * head_dim;
                                std::memcpy(dst_k, src_k, static_cast<size_t>(head_dim) * sizeof(uint16_t));
                                std::memcpy(dst_v, src_v, static_cast<size_t>(head_dim) * sizeof(uint16_t));
                            }
                        }
                    } else {
                        const float* sc = page_scales_ptr + static_cast<size_t>(pid) * 2 * n_kv_heads;
                        for (int r = 0; r < tokens_per_page; ++r) {
                            const size_t tok_off = static_cast<size_t>(r) * 2 * n_kv_heads * head_dim;
                            int t_pos = tok_base + r;
                            for (int h = 0; h < n_kv_heads; ++h) {
                                const uint8_t* src_k = page_base + tok_off + static_cast<size_t>(h) * head_dim;
                                const uint8_t* src_v = page_base + tok_off + static_cast<size_t>(n_kv_heads + h) * head_dim;
                                uint16_t* dst_k = k_dst + (static_cast<size_t>(h) * total_toks + t_pos) * head_dim;
                                uint16_t* dst_v = v_dst + (static_cast<size_t>(h) * total_toks + t_pos) * head_dim;
                                const float sk = sc[h];
                                const float sv = sc[n_kv_heads + h];
                                fp8_to_bf16_scaled_row(src_k, dst_k, head_dim, sk);
                                fp8_to_bf16_scaled_row(src_v, dst_v, head_dim, sv);
                            }
                        }
                    }
                };

#if defined(__APPLE__)
                if (cnt >= 16) {
                    struct Ctx { decltype(unpack_page)& fn; } ctx{unpack_page};
                    dispatch_apply_f(
                        static_cast<size_t>(cnt),
                        dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0),
                        &ctx,
                        [](void* c, size_t i) { static_cast<Ctx*>(c)->fn(static_cast<int>(i)); });
                } else {
                    for (int i = 0; i < cnt; ++i) unpack_page(i);
                }
#else
                for (int i = 0; i < cnt; ++i) unpack_page(i);
#endif

                mflashkv_unpin_slots(engine, slots.data(), static_cast<uint32_t>(cnt));
            }
        });
    }

    void eval_gpu(
        const std::vector<mx::array>& inputs,
        std::vector<mx::array>& outputs) override {
        eval_cpu(inputs, outputs);
    }

    const char* name() const override { return "MFlashKVGatherPages"; }

  private:
    MFlashKVEngine* engine_;
    uint32_t layer_slot_;
    bool use_bf16_pages_;
    const float* page_scales_ptr_;
    int n_kv_heads_;
    int head_dim_;
    int tokens_per_page_;
    size_t page_bytes_;
    int chunk_pages_;
};

// ============================================================================
// 3. C++ Compressed-Latent MLA Gather Primitive (DeepSeek-V2/V3, Kimi-K2)
// ============================================================================

class MFlashMLAGatherPages : public mx::Primitive {
  public:
    MFlashMLAGatherPages(
        mx::Stream stream,
        MFlashKVEngine* engine,
        uint32_t layer_slot,
        bool use_bf16_pages,
        const float* page_scales_ptr,
        int latent_dim,
        int tokens_per_page,
        size_t page_bytes,
        int chunk_pages)
        : mx::Primitive(stream),
          engine_(engine),
          layer_slot_(layer_slot),
          use_bf16_pages_(use_bf16_pages),
          page_scales_ptr_(page_scales_ptr),
          latent_dim_(latent_dim),
          tokens_per_page_(tokens_per_page),
          page_bytes_(page_bytes),
          chunk_pages_(std::max(1, chunk_pages)) {}

    void eval_cpu(
        const std::vector<mx::array>& inputs,
        std::vector<mx::array>& outputs) override {
        const mx::array& pids_arr = inputs[0]; // [K] uint32
        const int K = pids_arr.shape(0);
        const int total_toks = K * tokens_per_page_;

        mx::array& lat_out = outputs[0]; // [1, 1, K*r, latent_dim] bfloat16
        const size_t out_bytes = static_cast<size_t>(total_toks) * latent_dim_ * sizeof(uint16_t);
        lat_out.set_data(mx::allocator::malloc(out_bytes));

        auto* dst = reinterpret_cast<uint16_t*>(lat_out.data<mx::bfloat16_t>());
        const uint32_t* pids = pids_arr.data<uint32_t>();

        MFlashKVEngine* engine = engine_;
        const uint32_t layer_slot = layer_slot_;
        const bool use_bf16_pages = use_bf16_pages_;
        const float* page_scales_ptr = page_scales_ptr_;
        const int latent_dim = latent_dim_;
        const int tokens_per_page = tokens_per_page_;
        const size_t page_bytes = page_bytes_;
        const int chunk_pages = chunk_pages_;

        auto& encoder = mx::cpu::get_command_encoder(stream());
        encoder.set_input_array(pids_arr);
        encoder.set_output_array(lat_out);
        encoder.dispatch([=]() {
            if (K == 0) return;
            const uint8_t* pool_ptr = static_cast<const uint8_t*>(mflashkv_cache_pool_ptr(engine));
            std::vector<int32_t> slots(static_cast<size_t>(std::min(K, chunk_pages)), -1);

            for (int s0 = 0; s0 < K; s0 += chunk_pages) {
                int cnt = std::min(chunk_pages, K - s0);
                int rc = mflashkv_gather_kv_sync(
                    engine, layer_slot, pids + s0, static_cast<uint32_t>(cnt), slots.data());
                if (rc != 0) {
                    mflashkv_unpin_slots(engine, slots.data(), static_cast<uint32_t>(cnt));
                    throw std::runtime_error("mflashkv_gather_kv_sync failed inside MFlashMLAGatherPages");
                }

                for (int i = 0; i < cnt; ++i) {
                    int32_t slot = slots[i];
                    if (slot < 0) {
                        mflashkv_unpin_slots(engine, slots.data(), static_cast<uint32_t>(cnt));
                        throw std::runtime_error("MFlashMLAGatherPages: LRU cache exhausted (all slots pinned)");
                    }
                    uint32_t pid = pids[s0 + i];
                    const uint8_t* page_base = pool_ptr + static_cast<size_t>(slot) * page_bytes;
                    int tok_base = (s0 + i) * tokens_per_page;
                    const size_t elems_per_page = static_cast<size_t>(tokens_per_page) * latent_dim;
                    uint16_t* dst_page = dst + static_cast<size_t>(tok_base) * latent_dim;
                    if (use_bf16_pages) {
                        std::memcpy(dst_page, page_base, elems_per_page * sizeof(uint16_t));
                    } else {
                        const float sc = page_scales_ptr[pid];
                        fp8_to_bf16_scaled_row(page_base, dst_page, static_cast<int>(elems_per_page), sc);
                    }
                }

                mflashkv_unpin_slots(engine, slots.data(), static_cast<uint32_t>(cnt));
            }
        });
    }

    void eval_gpu(
        const std::vector<mx::array>& inputs,
        std::vector<mx::array>& outputs) override {
        eval_cpu(inputs, outputs);
    }

    const char* name() const override { return "MFlashMLAGatherPages"; }

  private:
    MFlashKVEngine* engine_;
    uint32_t layer_slot_;
    bool use_bf16_pages_;
    const float* page_scales_ptr_;
    int latent_dim_;
    int tokens_per_page_;
    size_t page_bytes_;
    int chunk_pages_;
};

// ============================================================================
// 4. C++ Pack + Quantize + NVMe Put (eliminates Python/NumPy pack copies)
// ============================================================================

mx::array put_pages_kv(
    uintptr_t engine_ptr,
    uint32_t layer_slot,
    const mx::array& k_tok,
    const mx::array& v_tok,
    uint32_t start_pid,
    int tokens_per_page,
    size_t page_bytes,
    bool use_bf16_pages) {
    auto* eng = reinterpret_cast<MFlashKVEngine*>(engine_ptr);
    mx::Stream cpu_stream = mx::default_stream(mx::Device::cpu);

    mx::array k_bf = mx::contiguous(mx::astype(k_tok, mx::bfloat16, cpu_stream), false, cpu_stream);
    mx::array v_bf = mx::contiguous(mx::astype(v_tok, mx::bfloat16, cpu_stream), false, cpu_stream);
    k_bf.eval();
    v_bf.eval();

    if (tokens_per_page <= 0 || k_bf.ndim() != 3 || v_bf.ndim() != 3 || k_bf.shape() != v_bf.shape()) {
        throw std::invalid_argument("put_pages_kv: k_tok and v_tok must be 3D with identical shape and tokens_per_page > 0");
    }
    const int total_toks = k_bf.shape(0);
    const int n_kv_heads = k_bf.shape(1);
    const int head_dim = k_bf.shape(2);
    const size_t elem_b = use_bf16_pages ? 2u : 1u;
    const size_t raw_pb = static_cast<size_t>(tokens_per_page) * 2u * n_kv_heads * head_dim * elem_b;
    if (raw_pb > page_bytes) {
        throw std::invalid_argument("put_pages_kv: raw_page_bytes exceeds page_bytes");
    }
    const int n_pages = total_toks / tokens_per_page;
    if (n_pages <= 0) {
        return mx::zeros({0, 2, n_kv_heads}, mx::float32);
    }

    const auto* k_src = reinterpret_cast<const uint16_t*>(k_bf.data<mx::bfloat16_t>());
    const auto* v_src = reinterpret_cast<const uint16_t*>(v_bf.data<mx::bfloat16_t>());

    std::vector<uint8_t> buf(static_cast<size_t>(n_pages) * page_bytes, 0);
    std::vector<uint32_t> pids(static_cast<size_t>(n_pages));
    std::vector<float> scales_vec(static_cast<size_t>(n_pages) * 2 * n_kv_heads, 1.0f);

    for (int p = 0; p < n_pages; ++p) {
        pids[p] = start_pid + static_cast<uint32_t>(p);
        uint8_t* page_base = buf.data() + static_cast<size_t>(p) * page_bytes;

        if (use_bf16_pages) {
            auto* p16 = reinterpret_cast<uint16_t*>(page_base);
            for (int r = 0; r < tokens_per_page; ++r) {
                int t_idx = p * tokens_per_page + r;
                const size_t tok_off = static_cast<size_t>(r) * 2 * n_kv_heads * head_dim;
                for (int h = 0; h < n_kv_heads; ++h) {
                    const uint16_t* sk = k_src + (static_cast<size_t>(t_idx) * n_kv_heads + h) * head_dim;
                    const uint16_t* sv = v_src + (static_cast<size_t>(t_idx) * n_kv_heads + h) * head_dim;
                    std::memcpy(p16 + tok_off + static_cast<size_t>(h) * head_dim, sk, static_cast<size_t>(head_dim) * sizeof(uint16_t));
                    std::memcpy(p16 + tok_off + static_cast<size_t>(n_kv_heads + h) * head_dim, sv, static_cast<size_t>(head_dim) * sizeof(uint16_t));
                }
            }
        } else {
            float* sc = scales_vec.data() + static_cast<size_t>(p) * 2 * n_kv_heads;
            for (int h = 0; h < n_kv_heads; ++h) {
                float amax_k = 0.0f;
                float amax_v = 0.0f;
                for (int r = 0; r < tokens_per_page; ++r) {
                    int t_idx = p * tokens_per_page + r;
                    const uint16_t* sk = k_src + (static_cast<size_t>(t_idx) * n_kv_heads + h) * head_dim;
                    const uint16_t* sv = v_src + (static_cast<size_t>(t_idx) * n_kv_heads + h) * head_dim;
                    amax_k = std::max(amax_k, bf16_amax_row(sk, head_dim));
                    amax_v = std::max(amax_v, bf16_amax_row(sv, head_dim));
                }
                float scale_k = std::max(amax_k / kFp8E4M3Max, 1e-6f);
                float scale_v = std::max(amax_v / kFp8E4M3Max, 1e-6f);
                sc[h] = scale_k;
                sc[n_kv_heads + h] = scale_v;

                for (int r = 0; r < tokens_per_page; ++r) {
                    int t_idx = p * tokens_per_page + r;
                    const size_t tok_off = static_cast<size_t>(r) * 2 * n_kv_heads * head_dim;
                    const uint16_t* sk = k_src + (static_cast<size_t>(t_idx) * n_kv_heads + h) * head_dim;
                    const uint16_t* sv = v_src + (static_cast<size_t>(t_idx) * n_kv_heads + h) * head_dim;
                    uint8_t* dk = page_base + tok_off + static_cast<size_t>(h) * head_dim;
                    uint8_t* dv = page_base + tok_off + static_cast<size_t>(n_kv_heads + h) * head_dim;
                    for (int d = 0; d < head_dim; ++d) {
                        dk[d] = float_to_fp8_e4m3(bf16_bits_to_float(sk[d]) / scale_k);
                        dv[d] = float_to_fp8_e4m3(bf16_bits_to_float(sv[d]) / scale_v);
                    }
                }
            }
        }
    }

    int rc = mflashkv_put_pages(
        eng, layer_slot, pids.data(), buf.data(), static_cast<uint32_t>(n_pages), nullptr);
    if (rc != 0) {
        throw std::runtime_error("mflashkv_put_pages failed inside put_pages_kv");
    }

    return mx::array(scales_vec.data(), {n_pages, 2, n_kv_heads}, mx::float32);
}

mx::array put_mla_pages(
    uintptr_t engine_ptr,
    uint32_t layer_slot,
    const mx::array& lat_tok,
    uint32_t start_pid,
    int tokens_per_page,
    size_t page_bytes,
    bool use_bf16_pages) {
    auto* eng = reinterpret_cast<MFlashKVEngine*>(engine_ptr);
    mx::Stream cpu_stream = mx::default_stream(mx::Device::cpu);

    mx::array lat_bf = mx::contiguous(mx::astype(lat_tok, mx::bfloat16, cpu_stream), false, cpu_stream);
    lat_bf.eval();

    if (tokens_per_page <= 0 || lat_bf.ndim() != 2) {
        throw std::invalid_argument("put_mla_pages: lat_tok must be 2D and tokens_per_page > 0");
    }
    const int total_toks = lat_bf.shape(0);
    const int latent_dim = lat_bf.shape(1);
    const size_t elem_b = use_bf16_pages ? 2u : 1u;
    const size_t raw_pb = static_cast<size_t>(tokens_per_page) * latent_dim * elem_b;
    if (raw_pb > page_bytes) {
        throw std::invalid_argument("put_mla_pages: raw_page_bytes exceeds page_bytes");
    }
    const int n_pages = total_toks / tokens_per_page;
    if (n_pages <= 0) {
        return mx::zeros({0}, mx::float32);
    }

    const auto* src = reinterpret_cast<const uint16_t*>(lat_bf.data<mx::bfloat16_t>());
    std::vector<uint8_t> buf(static_cast<size_t>(n_pages) * page_bytes, 0);
    std::vector<uint32_t> pids(static_cast<size_t>(n_pages));
    std::vector<float> scales_vec(static_cast<size_t>(n_pages), 1.0f);
    const size_t elems_per_page = static_cast<size_t>(tokens_per_page) * latent_dim;

    for (int p = 0; p < n_pages; ++p) {
        pids[p] = start_pid + static_cast<uint32_t>(p);
        uint8_t* page_base = buf.data() + static_cast<size_t>(p) * page_bytes;
        const uint16_t* p_src = src + static_cast<size_t>(p) * elems_per_page;
        if (use_bf16_pages) {
            std::memcpy(page_base, p_src, elems_per_page * sizeof(uint16_t));
        } else {
            float amax = bf16_amax_row(p_src, static_cast<int>(elems_per_page));
            float sc = std::max(amax / kFp8E4M3Max, 1e-6f);
            scales_vec[p] = sc;
            for (size_t e = 0; e < elems_per_page; ++e) {
                page_base[e] = float_to_fp8_e4m3(bf16_bits_to_float(p_src[e]) / sc);
            }
        }
    }

    int rc = mflashkv_put_pages(
        eng, layer_slot, pids.data(), buf.data(), static_cast<uint32_t>(n_pages), nullptr);
    if (rc != 0) {
        throw std::runtime_error("mflashkv_put_pages failed inside put_mla_pages");
    }

    return mx::array(scales_vec.data(), {n_pages}, mx::float32);
}

// ============================================================================
// 5. C++ ExpertTracker (Multi-timescale EMA + Online L->L+1 Co-Activation)
// ============================================================================

class ExpertTracker {
  public:
    explicit ExpertTracker(int num_experts)
        : num_experts_(num_experts),
          ema_fast_(static_cast<size_t>(num_experts), 0.0f),
          ema_slow_(static_cast<size_t>(num_experts), 0.0f),
          coact_(static_cast<size_t>(num_experts) * static_cast<size_t>(num_experts), 0.0f),
          updates_(0) {}

    void record_active(const std::vector<int>& active_eids) {
        for (int i = 0; i < num_experts_; ++i) {
            ema_fast_[i] *= 0.85f;
            ema_slow_[i] *= 0.985f;
        }
        for (int eid : active_eids) {
            if (eid >= 0 && eid < num_experts_) {
                ema_fast_[eid] += 0.15f;
                ema_slow_[eid] += 0.015f;
            }
        }
    }

    int pick_victim(
        const std::vector<int>& resident_eids,
        const std::vector<int>& protected_eids) const {
        int best_eid = -1;
        float best_score = std::numeric_limits<float>::infinity();
        for (int eid : resident_eids) {
            if (eid < 0 || eid >= num_experts_) continue;
            bool is_prot = false;
            for (int p : protected_eids) {
                if (p == eid) {
                    is_prot = true;
                    break;
                }
            }
            if (is_prot) continue;
            float score = 0.4f * ema_fast_[eid] + 0.6f * ema_slow_[eid];
            if (score < best_score) {
                best_score = score;
                best_eid = eid;
            }
        }
        return best_eid;
    }

    void record_transition(
        const std::vector<int>& prev_eids,
        const std::vector<int>& curr_eids) {
        ++updates_;
        // Periodic exponential decay so the table adapts to domain shifts
        if ((updates_ & 63u) == 0u) {
            for (float& v : coact_) v *= 0.9f;
        }
        for (int p : prev_eids) {
            if (p < 0 || p >= num_experts_) continue;
            float* row = coact_.data() + static_cast<size_t>(p) * num_experts_;
            for (int c : curr_eids) {
                if (c >= 0 && c < num_experts_) {
                    row[c] += 1.0f;
                }
            }
        }
    }

    std::vector<int> predict_next(const std::vector<int>& curr_eids, int top_k) const {
        if (curr_eids.empty() || top_k <= 0 || updates_ == 0) {
            return {};
        }
        std::vector<float> scores(static_cast<size_t>(num_experts_), 0.0f);
        for (int p : curr_eids) {
            if (p < 0 || p >= num_experts_) continue;
            const float* row = coact_.data() + static_cast<size_t>(p) * num_experts_;
            for (int c = 0; c < num_experts_; ++c) {
                scores[c] += row[c];
            }
        }
        std::vector<int> order(static_cast<size_t>(num_experts_));
        for (int i = 0; i < num_experts_; ++i) order[i] = i;
        int k = std::min(top_k, num_experts_);
        std::partial_sort(
            order.begin(),
            order.begin() + k,
            order.end(),
            [&](int a, int b) { return scores[a] > scores[b]; });
        std::vector<int> out;
        out.reserve(static_cast<size_t>(k));
        for (int i = 0; i < k; ++i) {
            if (scores[order[i]] > 0.0f) {
                out.push_back(order[i]);
            }
        }
        return out;
    }

    float score(int eid) const {
        if (eid < 0 || eid >= num_experts_) return 0.0f;
        return 0.4f * ema_fast_[eid] + 0.6f * ema_slow_[eid];
    }

  private:
    int num_experts_;
    std::vector<float> ema_fast_;
    std::vector<float> ema_slow_;
    std::vector<float> coact_;
    uint32_t updates_;
};

// ============================================================================
// Python entrypoints
// ============================================================================

std::pair<mx::array, mx::array> gather_decode_kv(
    uintptr_t engine_ptr,
    uint32_t layer_slot,
    const mx::array& tok,
    const mx::array& valid,
    uint32_t n_complete_pages,
    bool use_bf16_pages,
    uintptr_t page_scales_ptr,
    int n_kv_heads,
    int head_dim,
    int tokens_per_page,
    size_t page_bytes) {
    auto* eng = reinterpret_cast<MFlashKVEngine*>(engine_ptr);
    const auto* scales = reinterpret_cast<const float*>(page_scales_ptr);

    if (page_bytes == 0) {
        size_t elem_b = use_bf16_pages ? 2u : 1u;
        page_bytes = align_up_4k(static_cast<size_t>(tokens_per_page) * 2u * n_kv_heads * head_dim * elem_b);
    }

    mx::Stream cpu_stream = mx::default_stream(mx::Device::cpu);
    mx::array tok_c = mx::contiguous(mx::astype(tok, mx::int32, cpu_stream), false, cpu_stream);
    mx::array val_c = mx::contiguous(mx::astype(valid, mx::bool_, cpu_stream), false, cpu_stream);

    int M = tok_c.shape(2);
    mx::Shape out_shape = {1, n_kv_heads, M, head_dim};
    auto prim = std::make_shared<MFlashKVGatherDecode>(
        cpu_stream,
        eng,
        layer_slot,
        n_complete_pages,
        use_bf16_pages,
        scales,
        n_kv_heads,
        head_dim,
        tokens_per_page,
        page_bytes);

    auto outs = mx::array::make_arrays(
        {out_shape, out_shape},
        {mx::bfloat16, mx::bfloat16},
        prim,
        {tok_c, val_c});
    return {outs[0], outs[1]};
}

std::pair<mx::array, mx::array> gather_pages_kv(
    uintptr_t engine_ptr,
    uint32_t layer_slot,
    const mx::array& pids,
    bool use_bf16_pages,
    uintptr_t page_scales_ptr,
    int n_kv_heads,
    int head_dim,
    int tokens_per_page,
    size_t page_bytes,
    int chunk_pages) {
    auto* eng = reinterpret_cast<MFlashKVEngine*>(engine_ptr);
    const auto* scales = reinterpret_cast<const float*>(page_scales_ptr);

    mx::Stream cpu_stream = mx::default_stream(mx::Device::cpu);
    mx::array pids_c = mx::contiguous(mx::astype(pids, mx::uint32, cpu_stream), false, cpu_stream);

    int K = pids_c.shape(0);
    mx::Shape out_shape = {1, n_kv_heads, K * tokens_per_page, head_dim};
    auto prim = std::make_shared<MFlashKVGatherPages>(
        cpu_stream,
        eng,
        layer_slot,
        use_bf16_pages,
        scales,
        n_kv_heads,
        head_dim,
        tokens_per_page,
        page_bytes,
        chunk_pages);

    auto outs = mx::array::make_arrays(
        {out_shape, out_shape},
        {mx::bfloat16, mx::bfloat16},
        prim,
        {pids_c});
    return {outs[0], outs[1]};
}

mx::array gather_mla_pages(
    uintptr_t engine_ptr,
    uint32_t layer_slot,
    const mx::array& pids,
    bool use_bf16_pages,
    uintptr_t page_scales_ptr,
    int latent_dim,
    int tokens_per_page,
    size_t page_bytes,
    int chunk_pages) {
    auto* eng = reinterpret_cast<MFlashKVEngine*>(engine_ptr);
    const auto* scales = reinterpret_cast<const float*>(page_scales_ptr);

    mx::Stream cpu_stream = mx::default_stream(mx::Device::cpu);
    mx::array pids_c = mx::contiguous(mx::astype(pids, mx::uint32, cpu_stream), false, cpu_stream);

    int K = pids_c.shape(0);
    mx::Shape out_shape = {1, 1, K * tokens_per_page, latent_dim};
    auto prim = std::make_shared<MFlashMLAGatherPages>(
        cpu_stream,
        eng,
        layer_slot,
        use_bf16_pages,
        scales,
        latent_dim,
        tokens_per_page,
        page_bytes,
        chunk_pages);

    auto outs = mx::array::make_arrays(
        {out_shape},
        {mx::bfloat16},
        prim,
        {pids_c});
    return outs[0];
}

} // namespace

NB_MODULE(_cpp_ops, m) {
    m.doc() = "Native C++20 MLX primitives and ExpertTracker for mflashkv-mac v0.4.0";

    m.def(
        "gather_decode_kv",
        &gather_decode_kv,
        nb::arg("engine_ptr"),
        nb::arg("layer_slot"),
        nb::arg("tok"),
        nb::arg("valid"),
        nb::arg("n_complete_pages"),
        nb::arg("use_bf16_pages"),
        nb::arg("page_scales_ptr"),
        nb::arg("n_kv_heads") = 2,
        nb::arg("head_dim") = 256,
        nb::arg("tokens_per_page") = 4,
        nb::arg("page_bytes") = 0);

    m.def(
        "gather_pages_kv",
        &gather_pages_kv,
        nb::arg("engine_ptr"),
        nb::arg("layer_slot"),
        nb::arg("pids"),
        nb::arg("use_bf16_pages"),
        nb::arg("page_scales_ptr"),
        nb::arg("n_kv_heads"),
        nb::arg("head_dim"),
        nb::arg("tokens_per_page") = 4,
        nb::arg("page_bytes") = 4096,
        nb::arg("chunk_pages") = 512);

    m.def(
        "put_pages_kv",
        &put_pages_kv,
        nb::arg("engine_ptr"),
        nb::arg("layer_slot"),
        nb::arg("k_tok"),
        nb::arg("v_tok"),
        nb::arg("start_pid"),
        nb::arg("tokens_per_page") = 4,
        nb::arg("page_bytes") = 4096,
        nb::arg("use_bf16_pages") = false);

    m.def(
        "gather_mla_pages",
        &gather_mla_pages,
        nb::arg("engine_ptr"),
        nb::arg("layer_slot"),
        nb::arg("pids"),
        nb::arg("use_bf16_pages"),
        nb::arg("page_scales_ptr"),
        nb::arg("latent_dim"),
        nb::arg("tokens_per_page") = 4,
        nb::arg("page_bytes") = 4096,
        nb::arg("chunk_pages") = 512);

    m.def(
        "put_mla_pages",
        &put_mla_pages,
        nb::arg("engine_ptr"),
        nb::arg("layer_slot"),
        nb::arg("lat_tok"),
        nb::arg("start_pid"),
        nb::arg("tokens_per_page") = 4,
        nb::arg("page_bytes") = 4096,
        nb::arg("use_bf16_pages") = false);

    nb::class_<ExpertTracker>(m, "ExpertTracker")
        .def(nb::init<int>(), nb::arg("num_experts"))
        .def("record_active", &ExpertTracker::record_active, nb::arg("active_eids"))
        .def("pick_victim", &ExpertTracker::pick_victim, nb::arg("resident_eids"), nb::arg("protected_eids"))
        .def("record_transition", &ExpertTracker::record_transition, nb::arg("prev_eids"), nb::arg("curr_eids"))
        .def("predict_next", &ExpertTracker::predict_next, nb::arg("curr_eids"), nb::arg("top_k"))
        .def("score", &ExpertTracker::score, nb::arg("eid"));
}
