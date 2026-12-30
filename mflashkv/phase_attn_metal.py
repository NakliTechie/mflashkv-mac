"""Fused Metal Split-K decode-attention kernel for PhaseAttn v2.0 (phase2 & phase1.5).

Runs directly inside MLX's Metal command stream via `mx.fast.metal_kernel`:
- Zero BF16 K/V materialization during decode (reads packed uint8 lattice indices
  and fp16 per-token RMS directly).
- Exact in-threadgroup Walsh-Hadamard transform (FWHT) for K @ RH^T (zero matmul).
- Supports Full RoPE and Partial RoPE (rot_dim <= head_dim, e.g. Qwen4 hd=256/rot=64).
- Deferred Value unmixing: accumulates weighted V centroids in rotated lattice space
  inside the Split-K loop and applies ONE (RH^T / wo_norm + mu_v) after reduction.
"""

from __future__ import annotations

from functools import lru_cache

import mlx.core as mx
import numpy as np

_SPLITK_SOURCE = r"""
    // Grid: (n_splits, n_q_heads, 1) threadgroups, 32 threads per threadgroup (1 SIMD-group).
    uint split_id = threadgroup_position_in_grid.x;
    uint qh       = threadgroup_position_in_grid.y;
    uint lane     = thread_position_in_threadgroup.x;

    uint n_q_heads = params[0];
    uint n_kv_heads = params[1];
    uint T         = params[2];
    uint hd        = params[3];
    uint rot_dim   = params[4];
    uint k_bd      = params[5];
    uint v_bd      = params[6];
    uint n_splits  = params[7];
    uint pos_start = params[8];
    float scale    = as_type<float>(params[9]);

    uint gqa_ratio = n_q_heads / n_kv_heads;
    uint kvh = qh / gqa_ratio;

    uint tokens_per_split = (T + n_splits - 1) / n_splits;
    uint t0 = split_id * tokens_per_split;
    uint t1 = min(T, t0 + tokens_per_split);

    uint k_nb = hd / k_bd;
    uint v_nb = hd / v_bd;
    float inv_sqrt_hd = rsqrt(float(hd));
    uint half_rot = rot_dim >> 1;

    threadgroup float s_q[256];
    threadgroup float s_k[256];
    threadgroup float s_mu_k[256];
    threadgroup float s_inv_wk[256];
    threadgroup float s_signs[256];
    threadgroup float s_acc[256];

    // Load per-head query, gauge (mu_k, 1/w_k), and RH signs into threadgroup SRAM
    for (uint d = lane; d < hd; d += 32) {
        s_q[d]      = float(Q[qh * hd + d]);
        s_mu_k[d]   = float(mu_k[kvh * hd + d]);
        float wk    = float(w_k[kvh * hd + d]);
        s_inv_wk[d] = 1.0f / max(wk, 1e-4f);
        s_signs[d]  = float(rh_signs[d]) * inv_sqrt_hd;
        s_acc[d]    = 0.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float m_i = -1e30f;
    float l_i = 0.0f;

    uint kv_tok_base_k = kvh * T * k_nb;
    uint kv_tok_base_v = kvh * T * v_nb;
    uint kv_rms_base   = kvh * T;

    for (uint t = t0; t < t1; ++t) {
        // 1. Dequantize K in rotated lattice space -> s_k[0..hd-1]
        float krms = float(k_rms[kv_rms_base + t]);
        uint k_off = kv_tok_base_k + t * k_nb;
        for (uint d = lane; d < hd; d += 32) {
            uint blk = d / k_bd;
            uint sub = d - blk * k_bd;
            uint code = uint(k_idx[k_off + blk]);
            s_k[d] = float(cb_k[code * k_bd + sub]) * krms;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // 2. Exact in-place Walsh-Hadamard transform (FWHT) over s_k[0..hd-1]
        for (uint step = 1; step < hd; step <<= 1) {
            uint half_pairs = hd >> 1;
            for (uint p = lane; p < half_pairs; p += 32) {
                uint grp = p / step;
                uint rem = p - grp * step;
                uint i0 = (grp * 2) * step + rem;
                uint i1 = i0 + step;
                float a = s_k[i0];
                float b = s_k[i1];
                s_k[i0] = a + b;
                s_k[i1] = a - b;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        // 3. Unscale by signs / (sqrt(hd) * w_k) + mu_k
        for (uint d = lane; d < hd; d += 32) {
            s_k[d] = s_mu_k[d] + (s_k[d] * s_signs[d]) * s_inv_wk[d];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // 4. Forward split-half RoPE on [0..rot_dim-1] + dot product with Q
        float pos_f = float(pos_start + t);
        float partial_dot = 0.0f;
        for (uint j = lane; j < half_rot; j += 32) {
            float ang = pos_f * float(inv_freq[j]);
            float c = cos(ang);
            float s = sin(ang);
            float re = s_k[j];
            float im = s_k[j + half_rot];
            float kr_re = re * c - im * s;
            float kr_im = im * c + re * s;
            partial_dot += s_q[j] * kr_re + s_q[j + half_rot] * kr_im;
        }
        for (uint d = rot_dim + lane; d < hd; d += 32) {
            partial_dot += s_q[d] * s_k[d];
        }

        float score = simd_sum(partial_dot) * scale;

        // 5. Online softmax update (identical across all 32 lanes)
        float m_new = max(m_i, score);
        float alpha = (l_i > 0.0f) ? exp(m_i - m_new) : 0.0f;
        float p_w   = exp(score - m_new);
        l_i = l_i * alpha + p_w;
        m_i = m_new;

        // 6. Deferred Value accumulation directly in rotated lattice space (ZERO FWHT!)
        float vrms = float(v_rms[kv_rms_base + t]);
        uint v_off = kv_tok_base_v + t * v_nb;
        float pv_scale = p_w * vrms;
        for (uint d = lane; d < hd; d += 32) {
            uint blk = d / v_bd;
            uint sub = d - blk * v_bd;
            uint code = uint(v_idx[v_off + blk]);
            s_acc[d] = s_acc[d] * alpha + pv_scale * float(cb_v[code * v_bd + sub]);
        }
    }

    // Write Split-K partial outputs
    uint out_idx = qh * n_splits + split_id;
    if (lane == 0) {
        out_m[out_idx] = m_i;
        out_l[out_idx] = l_i;
    }
    uint acc_base = out_idx * hd;
    for (uint d = lane; d < hd; d += 32) {
        out_acc[acc_base + d] = s_acc[d];
    }
"""


_SPLITK_HD128_FAST_SOURCE = r"""
    // Zero-barrier register-only Split-K kernel for hd == 128, rot_dim == 128, k_bd == 4.
    // Supports both v_bd == 4 (phase2 VQ4D-256) and v_bd == 8 (phase1.5 E8-256).
    // Grid: (n_splits * 32, n_q_heads, 1), threadgroup: (32, 1, 1).
    uint split_id = threadgroup_position_in_grid.x;
    uint qh       = threadgroup_position_in_grid.y;
    uint lane     = thread_position_in_threadgroup.x;

    uint n_q_heads  = params[0];
    uint n_kv_heads = params[1];
    uint T          = params[2];
    uint v_bd       = params[6];
    uint n_splits   = params[7];
    uint pos_start  = params[8];
    float scale     = as_type<float>(params[9]);

    uint gqa_ratio = n_q_heads / n_kv_heads;
    uint kvh = qh / gqa_ratio;

    uint tokens_per_split = (T + n_splits - 1) / n_splits;
    uint t0 = split_id * tokens_per_split;
    uint t1 = min(T, t0 + tokens_per_split);

    uint base_d = lane * 4;
    float inv_sqrt_hd = 0.0883883476f; // 1 / sqrt(128)

    // Preload Q, mu_k, signs / (sqrt(128) * w_k), and RoPE inv_freq into registers
    uint q_off = qh * 128 + base_d;
    float q0 = float(Q[q_off + 0]);
    float q1 = float(Q[q_off + 1]);
    float q2 = float(Q[q_off + 2]);
    float q3 = float(Q[q_off + 3]);

    uint kv_d = kvh * 128 + base_d;
    float mu0 = float(mu_k[kv_d + 0]);
    float mu1 = float(mu_k[kv_d + 1]);
    float mu2 = float(mu_k[kv_d + 2]);
    float mu3 = float(mu_k[kv_d + 3]);

    float sc0 = float(rh_signs[base_d + 0]) * inv_sqrt_hd / max(float(w_k[kv_d + 0]), 1e-4f);
    float sc1 = float(rh_signs[base_d + 1]) * inv_sqrt_hd / max(float(w_k[kv_d + 1]), 1e-4f);
    float sc2 = float(rh_signs[base_d + 2]) * inv_sqrt_hd / max(float(w_k[kv_d + 2]), 1e-4f);
    float sc3 = float(rh_signs[base_d + 3]) * inv_sqrt_hd / max(float(w_k[kv_d + 3]), 1e-4f);

    uint jbase = (lane & 15) * 4;
    float if0 = float(inv_freq[jbase + 0]);
    float if1 = float(inv_freq[jbase + 1]);
    float if2 = float(inv_freq[jbase + 2]);
    float if3 = float(inv_freq[jbase + 3]);
    bool is_im = (lane >= 16);

    float m_i = -1e30f;
    float l_i = 0.0f;
    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;

    uint k_base   = kvh * T * 32;
    uint v_nb     = 128 / v_bd;
    uint v_base   = kvh * T * v_nb;
    uint rms_base = kvh * T;
    uint v_blk_l  = (v_bd == 4) ? lane : (lane >> 1);
    uint v_sub_l  = (v_bd == 4) ? 0    : ((lane & 1) * 4);

    for (uint t = t0; t < t1; ++t) {
        // 1. Dequantize 4 K elements directly into registers (1 byte load/lane)
        float krms = float(k_rms[rms_base + t]);
        uint kc = uint(k_idx[k_base + t * 32 + lane]) * 4;
        float k0 = float(cb_k[kc + 0]) * krms;
        float k1 = float(cb_k[kc + 1]) * krms;
        float k2 = float(cb_k[kc + 2]) * krms;
        float k3 = float(cb_k[kc + 3]) * krms;

        // 2. Exact 128-point FWHT in registers (ZERO threadgroup_barrier!)
        float a0 = k0 + k1; float a1 = k0 - k1;
        float a2 = k2 + k3; float a3 = k2 - k3;
        k0 = a0 + a2; k1 = a1 + a3; k2 = a0 - a2; k3 = a1 - a3;

        #pragma unroll
        for (uint m = 1; m <= 16; m <<= 1) {
            float o0 = simd_shuffle_xor(k0, m);
            float o1 = simd_shuffle_xor(k1, m);
            float o2 = simd_shuffle_xor(k2, m);
            float o3 = simd_shuffle_xor(k3, m);
            bool hi = (lane & m) != 0;
            k0 = hi ? (o0 - k0) : (k0 + o0);
            k1 = hi ? (o1 - k1) : (k1 + o1);
            k2 = hi ? (o2 - k2) : (k2 + o2);
            k3 = hi ? (o3 - k3) : (k3 + o3);
        }

        // 3. Unscale + add stationary Pre-RoPE carrier mu_k
        k0 = mu0 + k0 * sc0;
        k1 = mu1 + k1 * sc1;
        k2 = mu2 + k2 * sc2;
        k3 = mu3 + k3 * sc3;

        // 4. Forward split-half RoPE via 1 simd_shuffle_xor(16) + Q dot product
        float p0 = simd_shuffle_xor(k0, 16);
        float p1 = simd_shuffle_xor(k1, 16);
        float p2 = simd_shuffle_xor(k2, 16);
        float p3 = simd_shuffle_xor(k3, 16);

        float pos_f = float(pos_start + t);
        float c0 = cos(pos_f * if0); float s0 = sin(pos_f * if0);
        float c1 = cos(pos_f * if1); float s1 = sin(pos_f * if1);
        float c2 = cos(pos_f * if2); float s2 = sin(pos_f * if2);
        float c3 = cos(pos_f * if3); float s3 = sin(pos_f * if3);

        float kr0 = is_im ? (k0 * c0 + p0 * s0) : (k0 * c0 - p0 * s0);
        float kr1 = is_im ? (k1 * c1 + p1 * s1) : (k1 * c1 - p1 * s1);
        float kr2 = is_im ? (k2 * c2 + p2 * s2) : (k2 * c2 - p2 * s2);
        float kr3 = is_im ? (k3 * c3 + p3 * s3) : (k3 * c3 - p3 * s3);

        float dot = q0 * kr0 + q1 * kr1 + q2 * kr2 + q3 * kr3;
        float score = simd_sum(dot) * scale;

        // 5. Online softmax + deferred Value accumulation in registers
        float m_new = max(m_i, score);
        float alpha = (l_i > 0.0f) ? exp(m_i - m_new) : 0.0f;
        float p_w   = exp(score - m_new);
        l_i = l_i * alpha + p_w;
        m_i = m_new;

        float pv = p_w * float(v_rms[rms_base + t]);
        uint vc = uint(v_idx[v_base + t * v_nb + v_blk_l]) * v_bd + v_sub_l;
        acc0 = acc0 * alpha + pv * float(cb_v[vc + 0]);
        acc1 = acc1 * alpha + pv * float(cb_v[vc + 1]);
        acc2 = acc2 * alpha + pv * float(cb_v[vc + 2]);
        acc3 = acc3 * alpha + pv * float(cb_v[vc + 3]);
    }

    uint out_idx = qh * n_splits + split_id;
    if (lane == 0) {
        out_m[out_idx] = m_i;
        out_l[out_idx] = l_i;
    }
    uint acc_base = out_idx * 128 + base_d;
    out_acc[acc_base + 0] = acc0;
    out_acc[acc_base + 1] = acc1;
    out_acc[acc_base + 2] = acc2;
    out_acc[acc_base + 3] = acc3;
"""


@lru_cache(maxsize=1)
def _get_splitk_hd128_kernel():
    return mx.fast.metal_kernel(
        name="phase_attn_splitk_hd128_fast",
        input_names=[
            "Q",
            "k_idx",
            "k_rms",
            "v_idx",
            "v_rms",
            "cb_k",
            "cb_v",
            "mu_k",
            "w_k",
            "rh_signs",
            "inv_freq",
            "params",
        ],
        output_names=["out_m", "out_l", "out_acc"],
        source=_SPLITK_HD128_FAST_SOURCE,
    )


@lru_cache(maxsize=1)
def _get_splitk_kernel():
    return mx.fast.metal_kernel(
        name="phase_attn_splitk_decode",
        input_names=[
            "Q",
            "k_idx",
            "k_rms",
            "v_idx",
            "v_rms",
            "cb_k",
            "cb_v",
            "mu_k",
            "w_k",
            "rh_signs",
            "inv_freq",
            "params",
        ],
        output_names=["out_m", "out_l", "out_acc"],
        source=_SPLITK_SOURCE,
    )


@lru_cache(maxsize=8)
def get_rh_signs_mlx(dim: int, seed: int = 20260401) -> mx.array:
    rng = np.random.default_rng(seed)
    signs = np.where(rng.random(dim) > 0.5, 1.0, -1.0).astype(np.float32)
    return mx.array(signs, dtype=mx.float32)


def phase_attn_splitk_interior_attention(
    q: mx.array,          # [1, n_q, 1, hd]
    k_idx: mx.array,      # [1, n_kv, T, hd // k_bd] uint8
    k_rms: mx.array,      # [1, n_kv, T, 1] float16
    v_idx: mx.array,      # [1, n_kv, T, hd // v_bd] uint8
    v_rms: mx.array,      # [1, n_kv, T, 1] float16
    cb_k: mx.array,       # [256, k_bd] float32
    cb_v: mx.array,       # [256, v_bd] float32
    mu_k: mx.array,       # [1, n_kv, 1, hd] float16
    w_k: mx.array,        # [1, n_kv, 1, hd] float16
    mu_v: mx.array,       # [1, n_kv, 1, hd] float16
    wo_norm: mx.array,    # [1, 1, 1, hd] float32
    rh_mat: mx.array,     # [hd, hd] float32
    rh_signs: mx.array,   # [hd] float32
    inv_freq: mx.array,   # [rot_dim // 2] float32
    pos_start: int,
    scale: float,
    k_bd: int,
    v_bd: int,
    n_splits: int = 16,
) -> tuple[mx.array, mx.array, mx.array]:
    """Compute exact (out_num [1, n_q, 1, hd], lse_m [1, n_q, 1, 1], lse_l [1, n_q, 1, 1]) over packed interior.

    Returns unnormalized numerator `sum_i exp(s_i - m) * v_i` plus `(m, l)` so the caller
    can perform an exact 2-way online-softmax LSE merge with exact BF16 sink + recent tokens.
    """
    n_q = int(q.shape[1])
    n_kv = int(k_idx.shape[1])
    T = int(k_idx.shape[2])
    hd = int(q.shape[-1])
    rot_dim = int(inv_freq.shape[0]) * 2
    splits = max(1, min(n_splits, (T + 15) // 16))

    scale_bits = int(np.frombuffer(np.float32(scale).tobytes(), dtype=np.uint32)[0])
    params = mx.array(
        [n_q, n_kv, T, hd, rot_dim, k_bd, v_bd, splits, int(pos_start), scale_bits],
        dtype=mx.uint32,
    )

    use_fast_hd128 = (hd == 128 and rot_dim == 128 and k_bd == 4 and v_bd in (4, 8))
    kernel = _get_splitk_hd128_kernel() if use_fast_hd128 else _get_splitk_kernel()
    out_m, out_l, out_acc = kernel(
        inputs=[
            q.reshape(n_q, hd).astype(mx.float32),
            k_idx.reshape(-1),
            k_rms.reshape(-1).astype(mx.float16),
            v_idx.reshape(-1),
            v_rms.reshape(-1).astype(mx.float16),
            cb_k.reshape(-1).astype(mx.float32),
            cb_v.reshape(-1).astype(mx.float32),
            mu_k.reshape(n_kv, hd).astype(mx.float16),
            w_k.reshape(n_kv, hd).astype(mx.float16),
            rh_signs.astype(mx.float32),
            inv_freq.astype(mx.float32),
            params,
        ],
        grid=(splits * 32, n_q, 1),
        threadgroup=(32, 1, 1),
        output_shapes=[(n_q, splits), (n_q, splits), (n_q, splits, hd)],
        output_dtypes=[mx.float32, mx.float32, mx.float32],
    )

    # Exact Split-K LSE reduction across `splits`
    m_global = mx.max(out_m, axis=-1, keepdims=True)  # [n_q, 1]
    w_s = mx.where(out_l > 0.0, mx.exp(out_m - m_global), 0.0)  # [n_q, splits]
    l_global = mx.sum(out_l * w_s, axis=-1, keepdims=True)  # [n_q, 1]
    acc_rot = mx.sum(out_acc * w_s[:, :, None], axis=1)  # [n_q, hd]

    # Deferred Value unmixing: ONE matmul per head instead of T matmuls!
    # sum_i w_i * (mu_v + (u_i @ RH^T) / wo_norm) = l_global * mu_v + (acc_rot @ RH^T) / wo_norm
    gqa_ratio = n_q // n_kv
    mu_v_q = mx.repeat(mu_v.reshape(n_kv, hd).astype(mx.float32), gqa_ratio, axis=0)
    wo_1d = wo_norm.reshape(1, hd).astype(mx.float32)
    v_num = l_global * mu_v_q + (acc_rot @ rh_mat.T) / wo_1d  # [n_q, hd]

    return (
        v_num.reshape(1, n_q, 1, hd),
        m_global.reshape(1, n_q, 1, 1),
        l_global.reshape(1, n_q, 1, 1),
    )


def merge_exact_and_interior_sdpa(
    q: mx.array,              # [1, n_q, 1, hd]
    k_exact: mx.array,        # [1, n_kv, T_ex, hd]
    v_exact: mx.array,        # [1, n_kv, T_ex, hd]
    v_int_num: mx.array,      # [1, n_q, 1, hd] float32
    m_int: mx.array,          # [1, n_q, 1, 1] float32
    l_int: mx.array,          # [1, n_q, 1, 1] float32
    scale: float,
) -> mx.array:
    """Exact 2-way online-softmax merge of BF16 sink+recent tokens and Split-K interior."""
    n_q = int(q.shape[1])
    n_kv = int(k_exact.shape[1])
    gqa_ratio = n_q // n_kv
    q_f = q.astype(mx.float32)
    k_f = mx.repeat(k_exact.astype(mx.float32), gqa_ratio, axis=1) if gqa_ratio > 1 else k_exact.astype(mx.float32)
    v_f = mx.repeat(v_exact.astype(mx.float32), gqa_ratio, axis=1) if gqa_ratio > 1 else v_exact.astype(mx.float32)

    scores = (q_f @ k_f.transpose(0, 1, 3, 2)) * scale  # [1, n_q, 1, T_ex]
    m_ex = mx.max(scores, axis=-1, keepdims=True)
    p_ex = mx.exp(scores - m_ex)
    l_ex = mx.sum(p_ex, axis=-1, keepdims=True)
    v_ex_num = p_ex @ v_f  # [1, n_q, 1, hd]

    m_tot = mx.maximum(m_int, m_ex)
    w_int = mx.where(l_int > 0.0, mx.exp(m_int - m_tot), 0.0)
    w_ex = mx.exp(m_ex - m_tot)
    l_tot = mx.maximum(l_int * w_int + l_ex * w_ex, 1e-12)
    out = (v_int_num * w_int + v_ex_num * w_ex) / l_tot
    return out.astype(q.dtype)
