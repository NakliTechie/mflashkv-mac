"""Pure-MLX GPU-accelerated PhaseAttn v2.0 KV cache (2.0-bit and 1.5-bit).

Ported from jacksonjp0311-gif/phase-attn (MIT) to native Apple Silicon MLX:
- Co-rotating Pre-RoPE gauge frame (exact inverse RoPE unwind -> subtract
  stationary carrier mu_k -> water-filling scale w_k = sigma_k^-0.25).
- Randomized Sylvester Hadamard rotation (RH_dim) to isotropicize coordinates.
- Zero-calibration spherical lattice vector quantization:
  * `phase2`:   K=VQ4D-256 (2.0 bpe), V=VQ4D-256 (2.0 bpe) -> ~7.4x vs BF16
  * `phase1.5`: K=VQ4D-256 (2.0 bpe), V=E8-256   (1.0 bpe) -> ~9.6x vs BF16
- Preserves attention sink tokens (default 4) and recent window (default 16)
  in exact FP16/BF16.
- Supports both Full RoPE and Partial RoPE (rotary_dim <= head_dim, e.g. Qwen4).
"""

from __future__ import annotations

import itertools
import math
from functools import lru_cache
from typing import Any

import mlx.core as mx
import numpy as np


@lru_cache(maxsize=8)
def _make_rh_mlx(dim: int, seed: int = 20260401) -> mx.array:
    if dim <= 0 or (dim & (dim - 1)) != 0:
        raise ValueError(f"head_dim must be a power of 2, got {dim}")
    H = np.array([[1.0]], dtype=np.float32)
    while H.shape[0] < dim:
        H = np.block([[H, H], [H, -H]])
    H = H / math.sqrt(float(dim))
    rng = np.random.default_rng(seed)
    signs = np.where(rng.random(dim) > 0.5, 1.0, -1.0).astype(np.float32)
    return mx.array(signs[:, None] * H, dtype=mx.float32)


@lru_cache(maxsize=4)
def _get_codebook_mlx(name: str) -> tuple[mx.array, mx.array, int]:
    """Return (codebook [256, bd], norm2 [256], block_dim) on MLX GPU."""
    key = name.lower().strip()
    if key == "vq4d_256":
        rng = np.random.default_rng(45)
        X = rng.standard_normal((65536, 4)).astype(np.float32)
        cb = X[:256].copy()
        for _ in range(25):
            cn2 = np.sum(cb * cb, axis=-1)
            idx = np.argmax(2.0 * (X @ cb.T) - cn2[None, :], axis=-1)
            sums = np.zeros_like(cb)
            cnts = np.zeros((256, 1), dtype=np.float32)
            np.add.at(sums, idx, X)
            np.add.at(cnts[:, 0], idx, 1.0)
            cb = np.where(cnts > 0, sums / np.maximum(cnts, 1.0), cb)
        cb_mx = mx.array(cb, dtype=mx.float32)
        return cb_mx, mx.sum(cb_mx * cb_mx, axis=-1), 4

    if key == "e8_256":
        vecs = []
        inv_sqrt2 = 1.0 / math.sqrt(2.0)
        inv_sqrt8 = 1.0 / math.sqrt(8.0)
        for i in range(8):
            for j in range(i + 1, 8):
                for s1 in (-1.0, 1.0):
                    for s2 in (-1.0, 1.0):
                        v = [0.0] * 8
                        v[i] = s1 * inv_sqrt2
                        v[j] = s2 * inv_sqrt2
                        vecs.append(v)
        for signs in itertools.product((-1.0, 1.0), repeat=8):
            if sum(1 for s in signs if s < 0) % 2 == 0:
                vecs.append([s * inv_sqrt8 for s in signs])
        outer_u = np.array(vecs, dtype=np.float32)
        inner_u = np.array(
            [[s if k == i else 0.0 for k in range(8)] for i in range(8) for s in (-1.0, 1.0)],
            dtype=np.float32,
        )
        rng = np.random.default_rng(42)
        X = rng.standard_normal((32768, 8)).astype(np.float32)
        r_in, r_out = 1.45, 2.75
        for _ in range(12):
            cb = np.concatenate([inner_u * r_in, outer_u * r_out], axis=0)
            cn2 = np.sum(cb * cb, axis=-1)
            idx = np.argmax(2.0 * (X @ cb.T) - cn2[None, :], axis=-1)
            m_in = idx < 16
            m_out = ~m_in
            if m_in.any():
                r_in = float(np.mean(np.sum(X[m_in] * inner_u[idx[m_in]], axis=-1)))
            if m_out.any():
                r_out = float(np.mean(np.sum(X[m_out] * outer_u[idx[m_out] - 16], axis=-1)))
        cb = np.concatenate([inner_u * r_in, outer_u * r_out], axis=0)
        cb_mx = mx.array(cb, dtype=mx.float32)
        return cb_mx, mx.sum(cb_mx * cb_mx, axis=-1), 8

    raise ValueError(f"Unknown PhaseAttn codebook: {name!r}")


def _rope_rotate_mlx(x: mx.array, inv_freq: mx.array, positions: mx.array, unwind: bool) -> mx.array:
    """Exact inverse (unwind=True) or forward (unwind=False) split-half RoPE on MLX GPU."""
    rot_dim = int(inv_freq.shape[0]) * 2
    x_rot = x[..., :rot_dim]
    ang = positions.astype(mx.float32)[:, None] * inv_freq.astype(mx.float32)[None, :]
    c = mx.cos(ang)[None, None, :, :]
    s = mx.sin(ang)[None, None, :, :]
    half = rot_dim // 2
    re = x_rot[..., :half]
    im = x_rot[..., half:]
    if unwind:
        out = mx.concatenate([re * c + im * s, im * c - re * s], axis=-1)
    else:
        out = mx.concatenate([re * c - im * s, im * c + re * s], axis=-1)
    if rot_dim == x.shape[-1]:
        return out
    return mx.concatenate([out, x[..., rot_dim:]], axis=-1)


def _vq_pack_mlx(x: mx.array, cb: mx.array, cn2: mx.array, bd: int) -> tuple[mx.array, mx.array]:
    """Quantize [B, H, T, D] float32 -> (indices uint8 [B, H, T, D//bd], rms float16 [B, H, T, 1])."""
    B, H, T, D = x.shape
    rms = mx.sqrt(mx.mean(x * x, axis=-1, keepdims=True) + 1e-8).astype(mx.float16)
    rms_f = mx.maximum(rms.astype(mx.float32), 1e-6)
    xn = (x / rms_f).reshape(B * H * T * (D // bd), bd)
    scores = 2.0 * (xn @ cb.T) - cn2[None, :]
    idx = mx.argmax(scores, axis=-1).astype(mx.uint8).reshape(B, H, T, D // bd)
    return idx, rms


def _vq_unpack_mlx(idx: mx.array, rms: mx.array, cb: mx.array, bd: int) -> mx.array:
    """Dequantize (indices uint8 [B, H, T, D//bd], rms float16) -> float32 [B, H, T, D]."""
    B, H, T, nb = idx.shape
    vals = mx.take(cb, idx.reshape(-1).astype(mx.int32), axis=0).reshape(B, H, T, nb * bd)
    return vals * rms.astype(mx.float32)


class PhaseAttnKVCache:
    """Drop-in mlx-lm KV cache using PhaseAttn v2.0 2-bit / 1.5-bit GPU compression.

    During single-token decode (`S == 1`), when `fused_decode=True` (default),
    uses the fused Metal Split-K kernel (`mflashkv/phase_attn_metal.py`) directly
    on packed uint8 lattice indices with deferred Value unmixing — zero BF16
    interior materialization and block-buffered packing (`pack_block_size=64`).
    """

    def __init__(
        self,
        layer_idx: int,
        inv_freq: mx.array,
        wo_norm: mx.array,
        preset: str = "phase2",
        sink_tokens: int = 4,
        recent_window: int = 16,
        waterfill_alpha: float = 0.25,
        pack_block_size: int = 64,
        fused_decode: bool = True,
    ) -> None:
        self.layer_idx = layer_idx
        self.inv_freq = inv_freq.astype(mx.float32)
        self.wo_norm = mx.maximum(wo_norm.astype(mx.float32).reshape(1, 1, 1, -1), 1e-4)
        self.preset = preset
        self.sink_tokens = int(sink_tokens)
        self.recent_window = int(recent_window)
        self.waterfill_alpha = float(waterfill_alpha)
        self.pack_block_size = int(max(1, pack_block_size))
        self.fused_decode = bool(fused_decode)

        if preset == "phase2":
            self._k_cb, self._k_cn2, self._k_bd = _get_codebook_mlx("vq4d_256")
            self._v_cb, self._v_cn2, self._v_bd = _get_codebook_mlx("vq4d_256")
        elif preset == "phase1.5":
            self._k_cb, self._k_cn2, self._k_bd = _get_codebook_mlx("vq4d_256")
            self._v_cb, self._v_cn2, self._v_bd = _get_codebook_mlx("e8_256")
        else:
            raise ValueError(f"Unsupported PhaseAttn preset: {preset!r} (expected 'phase2' or 'phase1.5')")

        self.offset: int = 0
        self._dtype: mx.Dtype = mx.bfloat16
        self._sink_k: mx.array | None = None
        self._sink_v: mx.array | None = None
        self._recent_k: mx.array | None = None
        self._recent_v: mx.array | None = None

        # Fitted gauge frame (fitted once on first interior block)
        self._mu_k: mx.array | None = None
        self._w_k: mx.array | None = None
        self._mu_v: mx.array | None = None

        # Compact packed interior storage (uint8 indices + fp16 rms)
        self._k_idx_chunks: list[mx.array] = []
        self._k_rms_chunks: list[mx.array] = []
        self._k_pos_chunks: list[mx.array] = []
        self._v_idx_chunks: list[mx.array] = []
        self._v_rms_chunks: list[mx.array] = []

        # Contiguous packed view (rebuilt only when a new block spills)
        self._k_idx_flat: mx.array | None = None
        self._k_rms_flat: mx.array | None = None
        self._v_idx_flat: mx.array | None = None
        self._v_rms_flat: mx.array | None = None

        # Cached decoded interior (used only on multi-token prefill or unfused fallback)
        self._decoded_k: mx.array | None = None
        self._decoded_v: mx.array | None = None
        self._packed_tokens: int = 0
        self._fused_step_active: bool = False

    def _pack_interior(self, k_mid: mx.array, v_mid: mx.array, start_pos: int) -> None:
        T = int(k_mid.shape[2])
        if T <= 0:
            return
        hd = int(k_mid.shape[-1])
        rh = _make_rh_mlx(hd)
        positions = mx.arange(start_pos, start_pos + T, dtype=mx.int32)
        k_f = k_mid.astype(mx.float32)
        v_f = v_mid.astype(mx.float32)
        k_pre = _rope_rotate_mlx(k_f, self.inv_freq, positions, unwind=True)

        if self._mu_k is None:
            mu_k = mx.mean(k_pre, axis=2, keepdims=True)
            sig_k = mx.maximum(mx.sqrt(mx.mean((k_pre - mu_k) ** 2, axis=2, keepdims=True)), 1e-4)
            w_k = sig_k ** (-self.waterfill_alpha)
            mu_v = mx.mean(v_f, axis=2, keepdims=True)
            self._mu_k = mu_k.astype(mx.float16)
            self._w_k = w_k.astype(mx.float16)
            self._mu_v = mu_v.astype(mx.float16)

        mu_k_f = self._mu_k.astype(mx.float32)
        w_k_f = self._w_k.astype(mx.float32)
        mu_v_f = self._mu_v.astype(mx.float32)

        dk_h = ((k_pre - mu_k_f) * w_k_f) @ rh
        k_idx, k_rms = _vq_pack_mlx(dk_h, self._k_cb, self._k_cn2, self._k_bd)

        vw = ((v_f - mu_v_f) * self.wo_norm) @ rh
        v_idx, v_rms = _vq_pack_mlx(vw, self._v_cb, self._v_cn2, self._v_bd)

        self._k_idx_chunks.append(k_idx)
        self._k_rms_chunks.append(k_rms)
        self._k_pos_chunks.append(positions)
        self._v_idx_chunks.append(v_idx)
        self._v_rms_chunks.append(v_rms)
        self._packed_tokens += T
        self._k_idx_flat = None
        self._k_rms_flat = None
        self._v_idx_flat = None
        self._v_rms_flat = None
        self._decoded_k = None
        self._decoded_v = None

    def _ensure_packed_flat(self) -> tuple[mx.array, mx.array, mx.array, mx.array]:
        if self._k_idx_flat is None:
            self._k_idx_flat = (
                mx.concatenate(self._k_idx_chunks, axis=2)
                if len(self._k_idx_chunks) > 1
                else self._k_idx_chunks[0]
            )
            self._k_rms_flat = (
                mx.concatenate(self._k_rms_chunks, axis=2)
                if len(self._k_rms_chunks) > 1
                else self._k_rms_chunks[0]
            )
            self._v_idx_flat = (
                mx.concatenate(self._v_idx_chunks, axis=2)
                if len(self._v_idx_chunks) > 1
                else self._v_idx_chunks[0]
            )
            self._v_rms_flat = (
                mx.concatenate(self._v_rms_chunks, axis=2)
                if len(self._v_rms_chunks) > 1
                else self._v_rms_chunks[0]
            )
        return self._k_idx_flat, self._k_rms_flat, self._v_idx_flat, self._v_rms_flat

    def _get_decoded_interior(self) -> tuple[mx.array | None, mx.array | None]:
        if self._packed_tokens == 0:
            return None, None
        if self._decoded_k is not None and self._decoded_v is not None:
            return self._decoded_k, self._decoded_v

        k_idx, k_rms, v_idx, v_rms = self._ensure_packed_flat()
        k_pos = mx.concatenate(self._k_pos_chunks, axis=0) if len(self._k_pos_chunks) > 1 else self._k_pos_chunks[0]

        hd = int(k_idx.shape[-1]) * self._k_bd
        rh = _make_rh_mlx(hd)
        mu_k_f = self._mu_k.astype(mx.float32)
        w_k_f = mx.maximum(self._w_k.astype(mx.float32), 1e-4)
        mu_v_f = self._mu_v.astype(mx.float32)

        dk_h = _vq_unpack_mlx(k_idx, k_rms, self._k_cb, self._k_bd)
        k_pre = mu_k_f + (dk_h @ rh.T) / w_k_f
        k_post = _rope_rotate_mlx(k_pre, self.inv_freq, k_pos, unwind=False).astype(self._dtype)

        vw = _vq_unpack_mlx(v_idx, v_rms, self._v_cb, self._v_bd)
        v_rec = (mu_v_f + (vw @ rh.T) / self.wo_norm).astype(self._dtype)

        self._decoded_k = k_post
        self._decoded_v = v_rec
        return k_post, v_rec

    def fused_decode_sdpa(
        self,
        queries: mx.array,
        k_exact: mx.array,
        v_exact: mx.array,
        scale: float,
    ) -> mx.array:
        """Run fused Metal Split-K decode attention directly over packed uint8 interior + exact sink/recent."""
        from mflashkv.phase_attn_metal import (
            get_rh_signs_mlx,
            merge_exact_and_interior_sdpa,
            phase_attn_splitk_interior_attention,
        )

        k_idx, k_rms, v_idx, v_rms = self._ensure_packed_flat()
        hd = int(queries.shape[-1])
        rh_mat = _make_rh_mlx(hd)
        rh_signs = get_rh_signs_mlx(hd)

        v_int_num, m_int, l_int = phase_attn_splitk_interior_attention(
            q=queries,
            k_idx=k_idx,
            k_rms=k_rms,
            v_idx=v_idx,
            v_rms=v_rms,
            cb_k=self._k_cb,
            cb_v=self._v_cb,
            mu_k=self._mu_k,
            w_k=self._w_k,
            mu_v=self._mu_v,
            wo_norm=self.wo_norm,
            rh_mat=rh_mat,
            rh_signs=rh_signs,
            inv_freq=self.inv_freq,
            pos_start=self.sink_tokens,
            scale=scale,
            k_bd=self._k_bd,
            v_bd=self._v_bd,
        )
        return merge_exact_and_interior_sdpa(
            q=queries,
            k_exact=k_exact,
            v_exact=v_exact,
            v_int_num=v_int_num,
            m_int=m_int,
            l_int=l_int,
            scale=scale,
        )

    def update_and_fetch(self, keys: mx.array, values: mx.array) -> tuple[mx.array, mx.array]:
        self._dtype = keys.dtype
        new_t = int(keys.shape[2])
        cur_pos = self.offset

        rem_k, rem_v = keys, values
        # 1. Fill sink tokens first
        cur_sink = 0 if self._sink_k is None else int(self._sink_k.shape[2])
        if cur_sink < self.sink_tokens:
            take = min(self.sink_tokens - cur_sink, int(rem_k.shape[2]))
            if self._sink_k is None:
                self._sink_k = rem_k[:, :, :take, :]
                self._sink_v = rem_v[:, :, :take, :]
            else:
                self._sink_k = mx.concatenate([self._sink_k, rem_k[:, :, :take, :]], axis=2)
                self._sink_v = mx.concatenate([self._sink_v, rem_v[:, :, :take, :]], axis=2)
            rem_k = rem_k[:, :, take:, :]
            rem_v = rem_v[:, :, take:, :]

        # 2. Append remaining tokens to recent ring; spill overflow into packed PhaseAttn interior
        # During S == 1 decode, buffer up to `recent_window + pack_block_size` before packing a block.
        if int(rem_k.shape[2]) > 0:
            if self._recent_k is None:
                self._recent_k = rem_k
                self._recent_v = rem_v
            else:
                self._recent_k = mx.concatenate([self._recent_k, rem_k], axis=2)
                self._recent_v = mx.concatenate([self._recent_v, rem_v], axis=2)

            rec_len = int(self._recent_k.shape[2])
            spill_threshold = (
                self.recent_window + self.pack_block_size
                if (new_t == 1 and self._packed_tokens > 0)
                else self.recent_window
            )
            if rec_len > spill_threshold:
                spill = rec_len - self.recent_window
                spill_start = self.sink_tokens + self._packed_tokens
                self._pack_interior(
                    self._recent_k[:, :, :spill, :],
                    self._recent_v[:, :, :spill, :],
                    start_pos=spill_start,
                )
                self._recent_k = self._recent_k[:, :, spill:, :]
                self._recent_v = self._recent_v[:, :, spill:, :]

        self.offset = cur_pos + new_t

        # 3. Fused Metal Split-K decode path: return ONLY exact BF16 sink + recent (0 interior materialization!)
        if (
            new_t == 1
            and self.fused_decode
            and self._fused_step_active
            and self._packed_tokens > 0
            and int(keys.shape[0]) == 1
        ):
            self._decoded_k = None
            self._decoded_v = None
            parts_k = [p for p in (self._sink_k, self._recent_k) if p is not None]
            parts_v = [p for p in (self._sink_v, self._recent_v) if p is not None]
            if len(parts_k) == 1:
                return parts_k[0], parts_v[0]
            return mx.concatenate(parts_k, axis=2), mx.concatenate(parts_v, axis=2)

        # 4. Prefill or unfused fallback: assemble full K, V for attention
        parts_k = []
        parts_v = []
        if self._sink_k is not None:
            parts_k.append(self._sink_k)
            parts_v.append(self._sink_v)
        mid_k, mid_v = self._get_decoded_interior()
        if mid_k is not None and mid_v is not None:
            parts_k.append(mid_k)
            parts_v.append(mid_v)
        if self._recent_k is not None:
            parts_k.append(self._recent_k)
            parts_v.append(self._recent_v)

        if len(parts_k) == 1:
            return parts_k[0], parts_v[0]
        return mx.concatenate(parts_k, axis=2), mx.concatenate(parts_v, axis=2)

    @property
    def state(self) -> tuple[mx.array, mx.array]:
        k, v = self._get_decoded_interior()
        return (k if k is not None else mx.zeros((1, 1, 0, 1)), v if v is not None else mx.zeros((1, 1, 0, 1)))

    def memory_report(self) -> dict[str, Any]:
        packed_bytes = sum(a.nbytes for a in self._k_idx_chunks + self._k_rms_chunks + self._v_idx_chunks + self._v_rms_chunks)
        gauge_bytes = (self._mu_k.nbytes + self._w_k.nbytes + self._mu_v.nbytes) if self._mu_k is not None else 0
        sink_bytes = (self._sink_k.nbytes + self._sink_v.nbytes) if self._sink_k is not None else 0
        rec_bytes = (self._recent_k.nbytes + self._recent_v.nbytes) if self._recent_k is not None else 0
        total_comp = packed_bytes + gauge_bytes + sink_bytes + rec_bytes
        if self._sink_k is not None:
            B, H, _, D = self._sink_k.shape
            bf16_equiv = B * H * self.offset * D * 2 * 2
        else:
            bf16_equiv = 0
        return {
            "preset": self.preset,
            "tokens": self.offset,
            "packed_tokens": self._packed_tokens,
            "compressed_bytes": total_comp,
            "bf16_equiv_bytes": bf16_equiv,
            "compression_ratio": round(bf16_equiv / max(total_comp, 1), 2),
        }


def install_phase_attn_sdpa_hook(model: Any, caches: list[PhaseAttnKVCache]) -> None:
    """Install idempotent SDPA hook so mlx-lm models run fused Metal Split-K PhaseAttn decode."""
    import sys
    import mlx_lm.layers.attention as _attn_mod

    orig = getattr(_attn_mod, "_mflashkv_orig_sdpa", _attn_mod.scaled_dot_product_attention)
    _attn_mod._mflashkv_orig_sdpa = orig

    def _phase_sdpa(
        queries: mx.array,
        keys: mx.array,
        values: mx.array,
        cache: Any,
        scale: float,
        mask: Any,
        sinks: Any = None,
    ) -> mx.array:
        if (
            isinstance(cache, PhaseAttnKVCache)
            and cache.fused_decode
            and cache._fused_step_active
            and cache._packed_tokens > 0
            and int(queries.shape[0]) == 1
            and int(queries.shape[2]) == 1
            and sinks is None
        ):
            return cache.fused_decode_sdpa(queries, keys, values, scale=scale)
        return orig(queries, keys, values, cache=cache, scale=scale, mask=mask, sinks=sinks)

    _attn_mod.scaled_dot_product_attention = _phase_sdpa
    # Also patch every attention layer's defining module AND the model's module
    patched_mods = {type(model).__module__}
    layers = model.model.layers if hasattr(model, "model") else model.layers
    for layer in layers:
        attn = getattr(layer, "self_attn", None)
        if attn is not None:
            patched_mods.add(type(attn).__module__)
    for mod_name in patched_mods:
        mod = sys.modules.get(mod_name)
        if mod is not None and hasattr(mod, "scaled_dot_product_attention"):
            mod.scaled_dot_product_attention = _phase_sdpa
    for c in caches:
        c._fused_step_active = True


def make_phase_attn_cache(
    model: Any,
    preset: str = "phase2",
    sink_tokens: int = 4,
    recent_window: int = 16,
    fused_decode: bool = True,
) -> list[PhaseAttnKVCache]:
    """Create a per-layer list of PhaseAttnKVCache for any mlx-lm model."""
    args = getattr(model, "args", None)
    layers = model.model.layers if hasattr(model, "model") else model.layers
    n_q = int(getattr(args, "num_attention_heads", 32))
    hd = int(getattr(args, "head_dim", getattr(args, "hidden_size", 4096) // n_q))
    rope_theta = float(getattr(args, "rope_theta", 1000000.0))
    partial_factor = float(getattr(args, "partial_rotary_factor", 1.0))
    rot_dim = int(round(hd * partial_factor))
    inv_freq = mx.array(
        1.0 / (rope_theta ** (np.arange(0, rot_dim, 2, dtype=np.float32) / rot_dim)),
        dtype=mx.float32,
    )

    caches: list[PhaseAttnKVCache] = []
    for li, layer in enumerate(layers):
        attn = getattr(layer, "self_attn", None)
        o_proj = getattr(attn, "o_proj", None) if attn is not None else None
        if o_proj is not None and hasattr(o_proj, "weight"):
            if hasattr(o_proj, "scales"):
                wo_w = mx.dequantize(
                    o_proj.weight,
                    o_proj.scales,
                    o_proj.biases,
                    group_size=o_proj.group_size,
                    bits=o_proj.bits,
                ).astype(mx.float32)
            else:
                wo_w = o_proj.weight.astype(mx.float32)
            wo_h = wo_w.reshape(wo_w.shape[0], n_q, hd)
            wo_norm = mx.maximum(mx.mean(mx.sqrt(mx.sum(wo_h * wo_h, axis=0)), axis=0), 1e-4)
        else:
            wo_norm = mx.ones((hd,), dtype=mx.float32)
        mx.eval(wo_norm)
        caches.append(
            PhaseAttnKVCache(
                layer_idx=li,
                inv_freq=inv_freq,
                wo_norm=wo_norm,
                preset=preset,
                sink_tokens=sink_tokens,
                recent_window=recent_window,
                fused_decode=fused_decode,
            )
        )
    if fused_decode:
        install_phase_attn_sdpa_hook(model, caches)
    return caches
