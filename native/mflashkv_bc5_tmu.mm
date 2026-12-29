// native/mflashkv_bc5_tmu.mm
// Hardware Metal TMU BC5_RGSnorm KV-cache encoder/decoder for Apple Silicon.
// Layout: 1 KV page (4 tokens x n_kv_heads x head_dim of K and V) = 1 BC5 block-row
// of width (n_kv_heads * head_dim) and height 4, stride = page_bytes.
// R channel = K, G channel = V (4.0 bits/value = 2x smaller than FP8, 4x smaller than BF16).

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <dispatch/dispatch.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <mutex>
#include <vector>

#include "mflashkv_io.h"

namespace {

static inline float bf16_to_f32(uint16_t h) {
    uint32_t u = static_cast<uint32_t>(h) << 16;
    float f;
    std::memcpy(&f, &u, sizeof(f));
    return f;
}

static inline void pack_bc4_snorm_block(const float vals[16], uint8_t dst[8]) {
    float mn = vals[0], mx = vals[0];
    for (int i = 1; i < 16; ++i) {
        if (vals[i] < mn) mn = vals[i];
        if (vals[i] > mx) mx = vals[i];
    }
    int8_t e0 = static_cast<int8_t>(std::clamp(std::lround(mx * 127.0f), -127L, 127L));
    int8_t e1 = static_cast<int8_t>(std::clamp(std::lround(mn * 127.0f), -127L, 127L));
    if (e0 == e1) {
        if (e0 > -127) e1 = static_cast<int8_t>(e0 - 1);
        else e0 = static_cast<int8_t>(e1 + 1);
    }
    dst[0] = static_cast<uint8_t>(e0);
    dst[1] = static_cast<uint8_t>(e1);
    float f0 = static_cast<float>(e0) / 127.0f;
    float f1 = static_cast<float>(e1) / 127.0f;
    float inv_span = 7.0f / (f0 - f1);
    uint64_t bits = 0;
    for (int i = 0; i < 16; ++i) {
        int q = static_cast<int>(std::clamp(std::lround((f0 - vals[i]) * inv_span), 0L, 7L));
        uint64_t code = (q == 0) ? 0ULL : (q == 7 ? 1ULL : static_cast<uint64_t>(q + 1));
        bits |= (code << (3 * i));
    }
    for (int b = 0; b < 6; ++b) {
        dst[2 + b] = static_cast<uint8_t>((bits >> (8 * b)) & 0xFF);
    }
}

static const char* kBC5ShaderSrc = R"(
#include <metal_stdlib>
using namespace metal;

struct BC5Params {
    uint n_pages;
    uint n_kv_heads;
    uint head_dim;
    uint total_tokens;
    uint page_offset;
};

// Writes directly into [n_kv_heads, total_tokens, head_dim] BF16 layout with fused scale!
kernel void bc5_tmu_unpack_kv_bf16(
    texture2d<float, access::read> tex [[texture(0)]],
    device const float* scales [[buffer(0)]],
    device bfloat* out_k [[buffer(1)]],
    device bfloat* out_v [[buffer(2)]],
    constant BC5Params& p [[buffer(3)]],
    uint2 gid [[thread_position_in_grid]])
{
    uint width = p.n_kv_heads * p.head_dim;
    uint height = p.n_pages * 4;
    if (gid.x >= width || gid.y >= height) return;

    float4 rg = tex.read(gid);
    uint local_page = gid.y >> 2;
    uint global_page = p.page_offset + local_page;
    uint tok = global_page * 4 + (gid.y & 3);
    uint h = gid.x / p.head_dim;
    uint d = gid.x - h * p.head_dim;

    float sk = scales[(global_page * 2 + 0) * p.n_kv_heads + h];
    float sv = scales[(global_page * 2 + 1) * p.n_kv_heads + h];

    uint out_idx = (h * p.total_tokens + tok) * p.head_dim + d;
    out_k[out_idx] = bfloat(rg.r * sk);
    out_v[out_idx] = bfloat(rg.g * sv);
}
)";

struct BC5Params {
    uint32_t n_pages;
    uint32_t n_kv_heads;
    uint32_t head_dim;
    uint32_t total_tokens;
    uint32_t page_offset;
};

struct BC5MetalContext {
    std::mutex mu;
    bool initialized = false;
    bool ok = false;
    id<MTLDevice> dev = nil;
    id<MTLCommandQueue> queue = nil;
    id<MTLComputePipelineState> pso = nil;

    // Reusable Metal objects to avoid per-call allocations
    id<MTLTexture> tex = nil;
    uint32_t tex_w = 0;
    uint32_t tex_h = 0;
    id<MTLBuffer> scales_buf = nil;
    size_t scales_cap = 0;
    id<MTLBuffer> out_k_buf = nil;
    id<MTLBuffer> out_v_buf = nil;
    size_t out_cap = 0;

    bool ensure_init() {
        if (initialized) return ok;
        initialized = true;
        @autoreleasepool {
            dev = MTLCreateSystemDefaultDevice();
            if (!dev) return false;
            NSError* err = nil;
            id<MTLLibrary> lib = [dev newLibraryWithSource:[NSString stringWithUTF8String:kBC5ShaderSrc]
                                                   options:nil
                                                     error:&err];
            if (!lib) return false;
            id<MTLFunction> fn = [lib newFunctionWithName:@"bc5_tmu_unpack_kv_bf16"];
            if (!fn) return false;
            pso = [dev newComputePipelineStateWithFunction:fn error:&err];
            if (!pso) return false;
            queue = [dev newCommandQueue];
            ok = (queue != nil);
        }
        return ok;
    }

    bool ensure_buffers(uint32_t width, uint32_t slice_h, size_t scales_bytes, size_t out_bytes) {
        if (!tex || tex_w != width || tex_h < slice_h) {
            uint32_t alloc_h = std::min<uint32_t>(16384, std::max<uint32_t>(slice_h, tex_h * 2));
            alloc_h = ((alloc_h + 3) / 4) * 4;
            MTLTextureDescriptor* desc = [MTLTextureDescriptor
                texture2DDescriptorWithPixelFormat:MTLPixelFormatBC5_RGSnorm
                                             width:width
                                            height:alloc_h
                                         mipmapped:NO];
            desc.usage = MTLTextureUsageShaderRead;
            desc.storageMode = MTLStorageModeShared;
            tex = [dev newTextureWithDescriptor:desc];
            if (!tex) return false;
            tex_w = width;
            tex_h = alloc_h;
        }
        if (!scales_buf || scales_cap < scales_bytes) {
            size_t cap = std::max(scales_bytes, scales_cap * 2);
            scales_buf = [dev newBufferWithLength:cap options:MTLResourceStorageModeShared];
            if (!scales_buf) return false;
            scales_cap = cap;
        }
        if (!out_k_buf || out_cap < out_bytes) {
            size_t cap = std::max(out_bytes, out_cap * 2);
            out_k_buf = [dev newBufferWithLength:cap options:MTLResourceStorageModeShared];
            out_v_buf = [dev newBufferWithLength:cap options:MTLResourceStorageModeShared];
            if (!out_k_buf || !out_v_buf) return false;
            out_cap = cap;
        }
        return true;
    }
};

static BC5MetalContext& bc5_ctx() {
    static BC5MetalContext ctx;
    return ctx;
}

} // namespace

extern "C" {

int mflashkv_bc5_pack_kv(
    const uint16_t* k_bf16,
    const uint16_t* v_bf16,
    uint32_t n_pages,
    uint32_t n_kv_heads,
    uint32_t head_dim,
    uint32_t page_bytes,
    uint8_t* out_pages,
    float* out_scales
) {
    if (!k_bf16 || !v_bf16 || !out_pages || !out_scales || n_pages == 0 ||
        n_kv_heads == 0 || head_dim == 0 || (head_dim % 4) != 0) {
        return -1;
    }
    const size_t raw_pb = static_cast<size_t>(n_kv_heads) * head_dim * 4;
    if (raw_pb > page_bytes) return -2;

    struct PackCtx {
        const uint16_t* k_bf16;
        const uint16_t* v_bf16;
        uint32_t n_kv_heads;
        uint32_t head_dim;
        uint32_t page_bytes;
        size_t raw_pb;
        uint8_t* out_pages;
        float* out_scales;
    } pctx{k_bf16, v_bf16, n_kv_heads, head_dim, page_bytes, raw_pb, out_pages, out_scales};

    dispatch_apply_f(n_pages, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), &pctx,
        [](void* vp, size_t p) {
            auto* c = static_cast<PackCtx*>(vp);
            const uint32_t H = c->n_kv_heads;
            const uint32_t D = c->head_dim;
            const uint32_t d_blocks = D / 4;
            uint8_t* page_dst = c->out_pages + p * c->page_bytes;
            if (c->page_bytes > c->raw_pb) {
                std::memset(page_dst + c->raw_pb, 0, c->page_bytes - c->raw_pb);
            }
            for (uint32_t h = 0; h < H; ++h) {
                float max_k = 1e-6f;
                float max_v = 1e-6f;
                for (uint32_t t = 0; t < 4; ++t) {
                    const size_t base = ((p * 4 + t) * H + h) * D;
                    for (uint32_t d = 0; d < D; ++d) {
                        float fk = std::fabs(bf16_to_f32(c->k_bf16[base + d]));
                        float fv = std::fabs(bf16_to_f32(c->v_bf16[base + d]));
                        if (fk > max_k) max_k = fk;
                        if (fv > max_v) max_v = fv;
                    }
                }
                c->out_scales[(p * 2 + 0) * H + h] = max_k;
                c->out_scales[(p * 2 + 1) * H + h] = max_v;
                const float inv_k = 1.0f / max_k;
                const float inv_v = 1.0f / max_v;

                for (uint32_t db = 0; db < d_blocks; ++db) {
                    float kv[16], vv[16];
                    for (uint32_t t = 0; t < 4; ++t) {
                        const size_t base = ((p * 4 + t) * H + h) * D + db * 4;
                        for (uint32_t dd = 0; dd < 4; ++dd) {
                            kv[t * 4 + dd] = bf16_to_f32(c->k_bf16[base + dd]) * inv_k;
                            vv[t * 4 + dd] = bf16_to_f32(c->v_bf16[base + dd]) * inv_v;
                        }
                    }
                    uint8_t* blk = page_dst + (h * d_blocks + db) * 16;
                    pack_bc4_snorm_block(kv, blk);
                    pack_bc4_snorm_block(vv, blk + 8);
                }
            }
        });
    return 0;
}

int mflashkv_bc5_tmu_unpack_kv(
    const uint8_t* in_pages,
    const float* scales,
    uint32_t n_pages,
    uint32_t n_kv_heads,
    uint32_t head_dim,
    uint32_t page_bytes,
    uint16_t* out_k_bf16,
    uint16_t* out_v_bf16
) {
    if (!in_pages || !scales || !out_k_bf16 || !out_v_bf16 || n_pages == 0 ||
        n_kv_heads == 0 || head_dim == 0 || (head_dim % 4) != 0) {
        return -1;
    }
    const size_t raw_pb = static_cast<size_t>(n_kv_heads) * head_dim * 4;
    if (raw_pb > page_bytes) return -2;

    auto& ctx = bc5_ctx();
    std::lock_guard<std::mutex> lk(ctx.mu);
    if (!ctx.ensure_init()) return -3;

    const uint32_t width = n_kv_heads * head_dim;
    const uint32_t total_tokens = n_pages * 4;
    const uint32_t max_slice_pages = 4096; // 4096 * 4 = 16384 max Metal 2D texture height
    const uint32_t slice_h = std::min(n_pages, max_slice_pages) * 4;
    const size_t scales_bytes = static_cast<size_t>(n_pages) * 2 * n_kv_heads * sizeof(float);
    const size_t out_bytes = static_cast<size_t>(n_kv_heads) * total_tokens * head_dim * sizeof(uint16_t);

    @autoreleasepool {
        if (!ctx.ensure_buffers(width, slice_h, scales_bytes, out_bytes)) return -4;
        std::memcpy([ctx.scales_buf contents], scales, scales_bytes);

        for (uint32_t p0 = 0; p0 < n_pages; p0 += max_slice_pages) {
            uint32_t np = std::min(max_slice_pages, n_pages - p0);
            uint32_t h_px = np * 4;
            [ctx.tex replaceRegion:MTLRegionMake2D(0, 0, width, h_px)
                       mipmapLevel:0
                         withBytes:in_pages + static_cast<size_t>(p0) * page_bytes
                       bytesPerRow:page_bytes];

            BC5Params params{np, n_kv_heads, head_dim, total_tokens, p0};
            id<MTLCommandBuffer> cb = [ctx.queue commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            [enc setComputePipelineState:ctx.pso];
            [enc setTexture:ctx.tex atIndex:0];
            [enc setBuffer:ctx.scales_buf offset:0 atIndex:0];
            [enc setBuffer:ctx.out_k_buf offset:0 atIndex:1];
            [enc setBuffer:ctx.out_v_buf offset:0 atIndex:2];
            [enc setBytes:&params length:sizeof(params) atIndex:3];
            [enc dispatchThreads:MTLSizeMake(width, h_px, 1)
                threadsPerThreadgroup:MTLSizeMake(16, 16, 1)];
            [enc endEncoding];
            [cb commit];
            [cb waitUntilCompleted];
            if ([cb status] != MTLCommandBufferStatusCompleted) return -5;
        }

        std::memcpy(out_k_bf16, [ctx.out_k_buf contents], out_bytes);
        std::memcpy(out_v_bf16, [ctx.out_v_buf contents], out_bytes);
    }
    return 0;
}

} // extern "C"
