"""Rung 8 + 8b: Training-free Quest min-max KV page centroid indexer with Level-2 Super-Box
and staggered refresh interval (ri=16).

Computes per-page, per-KV-head element-wise (k_min, k_max) summaries in compact FP8
during append(), plus Level-2 Super-Box envelopes over groups of `sbox_pages` (16) pages:

    score(q, box b) = sum_d max(q_d * k_min[b, d], q_d * k_max[b, d])

Two-stage hierarchical selection:
  1. Score Level-2 Super-Boxes (16x fewer columns at 64K-1M context) and keep top candidates.
  2. Refine only the child pages inside winning Super-Boxes to pick the exact top-K pages.

Staggered refresh (`refresh_interval=16`):
  On S==1 decode, layer `layer_slot` refreshes its top-K page set when
  `(decode_step + layer_slot) % refresh_interval == 0` and reuses cached page IDs on
  intermediate steps (always appending the newest partial block).
"""

from __future__ import annotations

import math

import mlx.core as mx

from mflashkv.kv_cache import FP8_E4M3_MAX, TOKENS_PER_PAGE

_QUEST_METAL_HEADER = """
inline float fp8_e4m3_to_f32(uchar x) {
    uint sign = (x >> 7) & 1u;
    uint exp = (x >> 3) & 0xFu;
    uint mant = x & 0x7u;
    float val;
    if (exp == 0u) {
        val = float(mant) * (1.0f / 512.0f);
    } else if (exp == 15u && mant == 7u) {
        val = 0.0f;
    } else {
        val = ldexp(1.0f + float(mant) * 0.125f, int(exp) - 7);
    }
    return sign ? -val : val;
}
"""

_QUEST_METAL_SOURCE = """
    uint b = threadgroup_position_in_grid.x;
    uint lane = thread_position_in_threadgroup.x;
    uint N = b_sc_shape[0];
    if (b >= N) return;
    uint H = qp_sum_shape[0];
    uint D = qp_sum_shape[1];
    float total = 0.0f;
    for (uint h = 0; h < H; ++h) {
        float sc = b_sc[b * H + h];
        uint box_off = (b * H + h) * D;
        uint q_off = h * D;
        float h_acc = 0.0f;
        for (uint d = lane; d < D; d += 32u) {
            float kmax = fp8_e4m3_to_f32(b_max[box_off + d]);
            float kmin = fp8_e4m3_to_f32(b_min[box_off + d]);
            h_acc += qp_sum[q_off + d] * kmax + qn_sum[q_off + d] * kmin;
        }
        h_acc = simd_sum(h_acc);
        if (lane == 0u) {
            total += h_acc * sc;
        }
    }
    if (lane == 0u) {
        out[b] = total * inv_sqrt_d[0];
    }
"""

_QUEST_SCORE_KERNEL = None


def _get_quest_metal_kernel():
    global _QUEST_SCORE_KERNEL
    if _QUEST_SCORE_KERNEL is None and hasattr(mx.fast, "metal_kernel"):
        _QUEST_SCORE_KERNEL = mx.fast.metal_kernel(
            name="quest_score_boxes_fp8",
            input_names=["qp_sum", "qn_sum", "b_min", "b_max", "b_sc", "inv_sqrt_d"],
            output_names=["out"],
            header=_QUEST_METAL_HEADER,
            source=_QUEST_METAL_SOURCE,
        )
    return _QUEST_SCORE_KERNEL


class QuestPageIndexer:
    """Training-free hierarchical Quest min/max key centroid indexer (FP8 E4M3)."""

    def __init__(
        self,
        n_kv_heads: int = 2,
        head_dim: int = 256,
        tokens_per_page: int = TOKENS_PER_PAGE,
        token_budget: int = 2048,
        sbox_pages: int = 16,
        refresh_interval: int = 16,
        layer_slot: int = 0,
        initial_capacity_pages: int = 1024,
    ) -> None:
        self.n_kv_heads = n_kv_heads
        self.head_dim = head_dim
        self.tokens_per_page = tokens_per_page
        self.token_budget = token_budget
        self.block_topk = max(1, token_budget // tokens_per_page)
        self.sbox_pages = max(2, sbox_pages)
        self.refresh_interval = max(1, refresh_interval)
        self.layer_slot = layer_slot

        self.n_pages: int = 0
        # Append-only chunk lists (eliminates O(N) MLX copy-on-write churn during prefill/decode)
        self._k_min_fp8 = mx.zeros((0, n_kv_heads, head_dim), dtype=mx.uint8)
        self._k_max_fp8 = mx.zeros((0, n_kv_heads, head_dim), dtype=mx.uint8)
        self._scales = mx.ones((0, n_kv_heads, 1), dtype=mx.float32)
        self._l1_min_chunks: list[mx.array] = []
        self._l1_max_chunks: list[mx.array] = []
        self._l1_sc_chunks: list[mx.array] = []
        self._l1_dirty: bool = False

        # Level-2 Super-Box envelopes (each covers `sbox_pages` consecutive pages)
        self.n_sboxes: int = 0
        self._sb_min_fp8 = mx.zeros((0, n_kv_heads, head_dim), dtype=mx.uint8)
        self._sb_max_fp8 = mx.zeros((0, n_kv_heads, head_dim), dtype=mx.uint8)
        self._sb_scales = mx.ones((0, n_kv_heads, 1), dtype=mx.float32)
        self._l2_min_chunks: list[mx.array] = []
        self._l2_max_chunks: list[mx.array] = []
        self._l2_sc_chunks: list[mx.array] = []
        self._l2_dirty: bool = False
        # Unboxed L1 tail (< sbox_pages) kept in float32 for zero-copy L2 envelope updates
        self._sb_pending_min: mx.array | None = None
        self._sb_pending_max: mx.array | None = None

        # Incomplete tail keys [n_tail, n_kv_heads, head_dim] until a full page forms
        self._tail_k: mx.array | None = None
        self.offset: int = 0

        # Staggered refresh cache for S==1 decode
        self._decode_step: int = 0
        self._cached_ids: mx.array | None = None
        self._cached_valid_blocks: mx.array | None = None

    def _materialize_l1(self) -> None:
        if not self._l1_dirty:
            return
        if self._l1_min_chunks:
            self._k_min_fp8 = (
                self._l1_min_chunks[0]
                if len(self._l1_min_chunks) == 1
                else mx.concatenate(self._l1_min_chunks, axis=0)
            )
            self._k_max_fp8 = (
                self._l1_max_chunks[0]
                if len(self._l1_max_chunks) == 1
                else mx.concatenate(self._l1_max_chunks, axis=0)
            )
            self._scales = (
                self._l1_sc_chunks[0]
                if len(self._l1_sc_chunks) == 1
                else mx.concatenate(self._l1_sc_chunks, axis=0)
            )
            mx.eval(self._k_min_fp8, self._k_max_fp8, self._scales)
            self._l1_min_chunks = [self._k_min_fp8]
            self._l1_max_chunks = [self._k_max_fp8]
            self._l1_sc_chunks = [self._scales]
        else:
            self._k_min_fp8 = mx.zeros((0, self.n_kv_heads, self.head_dim), dtype=mx.uint8)
            self._k_max_fp8 = mx.zeros((0, self.n_kv_heads, self.head_dim), dtype=mx.uint8)
            self._scales = mx.ones((0, self.n_kv_heads, 1), dtype=mx.float32)
        self._l1_dirty = False

    def _materialize_l2(self) -> None:
        if not self._l2_dirty:
            return
        if self._l2_min_chunks:
            self._sb_min_fp8 = (
                self._l2_min_chunks[0]
                if len(self._l2_min_chunks) == 1
                else mx.concatenate(self._l2_min_chunks, axis=0)
            )
            self._sb_max_fp8 = (
                self._l2_max_chunks[0]
                if len(self._l2_max_chunks) == 1
                else mx.concatenate(self._l2_max_chunks, axis=0)
            )
            self._sb_scales = (
                self._l2_sc_chunks[0]
                if len(self._l2_sc_chunks) == 1
                else mx.concatenate(self._l2_sc_chunks, axis=0)
            )
            mx.eval(self._sb_min_fp8, self._sb_max_fp8, self._sb_scales)
            self._l2_min_chunks = [self._sb_min_fp8]
            self._l2_max_chunks = [self._sb_max_fp8]
            self._l2_sc_chunks = [self._sb_scales]
        else:
            self._sb_min_fp8 = mx.zeros((0, self.n_kv_heads, self.head_dim), dtype=mx.uint8)
            self._sb_max_fp8 = mx.zeros((0, self.n_kv_heads, self.head_dim), dtype=mx.uint8)
            self._sb_scales = mx.ones((0, self.n_kv_heads, 1), dtype=mx.float32)
        self._l2_dirty = False

    def _quantize_boxes(
        self, b_min: mx.array, b_max: mx.array
    ) -> tuple[mx.array, mx.array, mx.array]:
        amax = mx.maximum(
            mx.max(mx.abs(b_min), axis=-1, keepdims=True),
            mx.max(mx.abs(b_max), axis=-1, keepdims=True),
        )
        scale = mx.maximum(amax / FP8_E4M3_MAX, mx.array(1e-6, dtype=mx.float32))
        return mx.to_fp8(b_min / scale), mx.to_fp8(b_max / scale), scale

    def append_keys(self, k: mx.array) -> None:
        """Ingest post-RoPE keys k of shape [1, n_kv_heads, S, head_dim] and update L1/L2 boxes."""
        k_tok = k[0].transpose(1, 0, 2)  # [S, n_kv_heads, head_dim]
        if self._tail_k is not None:
            k_tok = mx.concatenate([self._tail_k, k_tok], axis=0)

        total = int(k_tok.shape[0])
        n_new = total // self.tokens_per_page
        rem = total % self.tokens_per_page

        if n_new > 0:
            n_flush = n_new * self.tokens_per_page
            k_pages = k_tok[:n_flush].astype(mx.float32).reshape(
                n_new, self.tokens_per_page, self.n_kv_heads, self.head_dim
            )
            p_min = mx.min(k_pages, axis=1)  # [n_new, n_kv_heads, head_dim]
            p_max = mx.max(k_pages, axis=1)  # [n_new, n_kv_heads, head_dim]
            min_fp8, max_fp8, scale = self._quantize_boxes(p_min, p_max)
            mx.eval(min_fp8, max_fp8, scale)

            self._l1_min_chunks.append(min_fp8)
            self._l1_max_chunks.append(max_fp8)
            self._l1_sc_chunks.append(scale)
            self._l1_dirty = True
            self.n_pages += n_new

            # Update Level-2 Super-Boxes directly from the rolling unboxed buffer (zero L1 copy)
            cur_min = p_min if self._sb_pending_min is None else mx.concatenate([self._sb_pending_min, p_min], axis=0)
            cur_max = p_max if self._sb_pending_max is None else mx.concatenate([self._sb_pending_max, p_max], axis=0)
            n_cur = int(cur_min.shape[0])
            n_new_sb = n_cur // self.sbox_pages
            sb_rem = n_cur % self.sbox_pages
            if n_new_sb > 0:
                n_box_pages = n_new_sb * self.sbox_pages
                sb_min = mx.min(
                    cur_min[:n_box_pages].reshape(n_new_sb, self.sbox_pages, self.n_kv_heads, self.head_dim),
                    axis=1,
                )
                sb_max = mx.max(
                    cur_max[:n_box_pages].reshape(n_new_sb, self.sbox_pages, self.n_kv_heads, self.head_dim),
                    axis=1,
                )
                smin_fp8, smax_fp8, sscale = self._quantize_boxes(sb_min, sb_max)
                mx.eval(smin_fp8, smax_fp8, sscale)
                self._l2_min_chunks.append(smin_fp8)
                self._l2_max_chunks.append(smax_fp8)
                self._l2_sc_chunks.append(sscale)
                self._l2_dirty = True
                self.n_sboxes += n_new_sb
            if sb_rem > 0:
                self._sb_pending_min = mx.contiguous(cur_min[-sb_rem:])
                self._sb_pending_max = mx.contiguous(cur_max[-sb_rem:])
                mx.eval(self._sb_pending_min, self._sb_pending_max)
            else:
                self._sb_pending_min = None
                self._sb_pending_max = None

        if rem > 0:
            self._tail_k = mx.contiguous(k_tok[-rem:])
        else:
            self._tail_k = None

        self.offset += int(k.shape[2])

    def truncate(self, new_offset: int, new_tail_k: mx.array | None = None) -> None:
        """Roll back Quest L1/L2 centroid state and invalidate staggered refresh cache."""
        if new_offset < 0 or new_offset > self.offset:
            raise ValueError(f"Invalid Quest truncate offset {new_offset} (current={self.offset})")
        self._materialize_l1()
        self._materialize_l2()
        self.n_pages = new_offset // self.tokens_per_page
        self.n_sboxes = self.n_pages // self.sbox_pages
        self._k_min_fp8 = self._k_min_fp8[: self.n_pages]
        self._k_max_fp8 = self._k_max_fp8[: self.n_pages]
        self._scales = self._scales[: self.n_pages]
        self._l1_min_chunks = [self._k_min_fp8] if self.n_pages > 0 else []
        self._l1_max_chunks = [self._k_max_fp8] if self.n_pages > 0 else []
        self._l1_sc_chunks = [self._scales] if self.n_pages > 0 else []
        self._sb_min_fp8 = self._sb_min_fp8[: self.n_sboxes]
        self._sb_max_fp8 = self._sb_max_fp8[: self.n_sboxes]
        self._sb_scales = self._sb_scales[: self.n_sboxes]
        self._l2_min_chunks = [self._sb_min_fp8] if self.n_sboxes > 0 else []
        self._l2_max_chunks = [self._sb_max_fp8] if self.n_sboxes > 0 else []
        self._l2_sc_chunks = [self._sb_scales] if self.n_sboxes > 0 else []
        boxed_limit = self.n_sboxes * self.sbox_pages
        if self.n_pages > boxed_limit:
            sc_p = self._scales[boxed_limit : self.n_pages]
            self._sb_pending_min = mx.from_fp8(self._k_min_fp8[boxed_limit : self.n_pages], dtype=mx.float32) * sc_p
            self._sb_pending_max = mx.from_fp8(self._k_max_fp8[boxed_limit : self.n_pages], dtype=mx.float32) * sc_p
        else:
            self._sb_pending_min = None
            self._sb_pending_max = None
        new_rem = new_offset % self.tokens_per_page
        if new_rem == 0:
            self._tail_k = None
        elif new_tail_k is not None:
            self._tail_k = mx.contiguous(new_tail_k[:new_rem])
        elif self._tail_k is not None and new_rem <= int(self._tail_k.shape[0]):
            self._tail_k = mx.contiguous(self._tail_k[:new_rem])
        else:
            self._tail_k = None
        self.offset = new_offset
        self._cached_ids = None
        self._cached_valid_blocks = None

    def export_state(self) -> dict:
        """Export Quest L1/L2 FP8 boxes and tail keys for cold-restart persistence."""
        import numpy as np

        self._materialize_l1()
        self._materialize_l2()
        n1 = self.n_pages
        n2 = self.n_sboxes
        l1_min = self._k_min_fp8[:n1]
        l1_max = self._k_max_fp8[:n1]
        l1_sc = self._scales[:n1]
        l2_min = self._sb_min_fp8[:n2]
        l2_max = self._sb_max_fp8[:n2]
        l2_sc = self._sb_scales[:n2]
        mx.eval(l1_min, l1_max, l1_sc, l2_min, l2_max, l2_sc)
        out = {
            "offset": self.offset,
            "n_pages": n1,
            "n_sboxes": n2,
            "l1_min": np.array(l1_min, dtype=np.uint8),
            "l1_max": np.array(l1_max, dtype=np.uint8),
            "l1_sc": np.array(l1_sc, dtype=np.float32),
            "l2_min": np.array(l2_min, dtype=np.uint8),
            "l2_max": np.array(l2_max, dtype=np.uint8),
            "l2_sc": np.array(l2_sc, dtype=np.float32),
        }
        if self._tail_k is not None:
            tk = self._tail_k.astype(mx.float32)
            mx.eval(tk)
            out["tail_k"] = np.array(tk, dtype=np.float32)
        return out

    def restore_state(self, state: dict) -> None:
        """Restore Quest L1/L2 FP8 boxes and tail keys after cold restart."""
        n1 = int(state["n_pages"])
        n2 = int(state["n_sboxes"])
        if n1 > 0:
            self._k_min_fp8 = mx.array(state["l1_min"], dtype=mx.uint8)
            self._k_max_fp8 = mx.array(state["l1_max"], dtype=mx.uint8)
            self._scales = mx.array(state["l1_sc"], dtype=mx.float32)
            self._l1_min_chunks = [self._k_min_fp8]
            self._l1_max_chunks = [self._k_max_fp8]
            self._l1_sc_chunks = [self._scales]
        else:
            self._k_min_fp8 = mx.zeros((0, self.n_kv_heads, self.head_dim), dtype=mx.uint8)
            self._k_max_fp8 = mx.zeros((0, self.n_kv_heads, self.head_dim), dtype=mx.uint8)
            self._scales = mx.ones((0, self.n_kv_heads, 1), dtype=mx.float32)
            self._l1_min_chunks, self._l1_max_chunks, self._l1_sc_chunks = [], [], []
        self._l1_dirty = False
        if n2 > 0:
            self._sb_min_fp8 = mx.array(state["l2_min"], dtype=mx.uint8)
            self._sb_max_fp8 = mx.array(state["l2_max"], dtype=mx.uint8)
            self._sb_scales = mx.array(state["l2_sc"], dtype=mx.float32)
            self._l2_min_chunks = [self._sb_min_fp8]
            self._l2_max_chunks = [self._sb_max_fp8]
            self._l2_sc_chunks = [self._sb_scales]
        else:
            self._sb_min_fp8 = mx.zeros((0, self.n_kv_heads, self.head_dim), dtype=mx.uint8)
            self._sb_max_fp8 = mx.zeros((0, self.n_kv_heads, self.head_dim), dtype=mx.uint8)
            self._sb_scales = mx.ones((0, self.n_kv_heads, 1), dtype=mx.float32)
            self._l2_min_chunks, self._l2_max_chunks, self._l2_sc_chunks = [], [], []
        self._l2_dirty = False
        self.n_pages = n1
        self.n_sboxes = n2
        boxed_limit = n2 * self.sbox_pages
        if n1 > boxed_limit:
            sc_p = self._scales[boxed_limit:n1]
            self._sb_pending_min = mx.from_fp8(self._k_min_fp8[boxed_limit:n1], dtype=mx.float32) * sc_p
            self._sb_pending_max = mx.from_fp8(self._k_max_fp8[boxed_limit:n1], dtype=mx.float32) * sc_p
        else:
            self._sb_pending_min = None
            self._sb_pending_max = None
        self.offset = int(state["offset"])
        if state.get("tail_k") is not None:
            self._tail_k = mx.array(state["tail_k"], dtype=mx.bfloat16)
        else:
            self._tail_k = None
        self._cached_ids = None
        self._cached_valid_blocks = None

    def _score_boxes(
        self,
        qp_flat: mx.array,
        qn_flat: mx.array,
        b_min_fp8: mx.array,
        b_max_fp8: mx.array,
        b_scales: mx.array,
        S: int,
        G: int,
    ) -> mx.array:
        """Compute Quest upper-bound scores [1, S, N_boxes].

        On S == 1 decode, runs a fused Metal compute kernel directly on uint8 FP8 boxes
        (zero float32 dequant allocation, zero transposes, G-summed query in L1 cache).
        """
        n_boxes = int(b_scales.shape[0])
        if S == 1:
            kernel = _get_quest_metal_kernel()
            if kernel is not None:
                # Sum query positive/negative parts across GQA group G once (exact: sum_g(q_g * k) = (sum_g q_g) * k)
                qp_sum = mx.contiguous(qp_flat.sum(axis=1))  # [n_kv_heads, D]
                qn_sum = mx.contiguous(qn_flat.sum(axis=1))  # [n_kv_heads, D]
                inv_sd = mx.array([1.0 / math.sqrt(self.head_dim)], dtype=mx.float32)
                (scores_1d,) = kernel(
                    inputs=[
                        qp_sum,
                        qn_sum,
                        mx.contiguous(b_min_fp8),
                        mx.contiguous(b_max_fp8),
                        mx.contiguous(b_scales),
                        inv_sd,
                    ],
                    grid=(max(n_boxes, 1) * 32, 1, 1),
                    threadgroup=(32, 1, 1),
                    output_shapes=[(n_boxes,)],
                    output_dtypes=[mx.float32],
                )
                return scores_1d[None, None, :]

        k_min = mx.from_fp8(b_min_fp8, dtype=mx.float32) * b_scales
        k_max = mx.from_fp8(b_max_fp8, dtype=mx.float32) * b_scales
        k_max_t = k_max.transpose(1, 2, 0)  # [n_kv_heads, D, N]
        k_min_t = k_min.transpose(1, 2, 0)  # [n_kv_heads, D, N]
        ub = (qp_flat @ k_max_t + qn_flat @ k_min_t).reshape(self.n_kv_heads, S, G, n_boxes)
        return ub.sum(axis=(0, 2))[None] / math.sqrt(self.head_dim)

    def select_pages(
        self,
        q: mx.array,
        kv_len: int,
        use_superbox: bool = True,
    ) -> tuple[mx.array, mx.array] | None:
        """Select top-K pages per query using hierarchical Quest min/max upper bound.

        Returns None if kv_len <= token_budget, else (tok [1, S, (k+1)*r], valid [1, S, (k+1)*r]).
        """
        if kv_len <= self.token_budget or self.n_pages == 0:
            return None

        B, H, S, D = q.shape
        r = self.tokens_per_page
        n_blocks = self.n_pages
        q_pos_idx = (kv_len - S) + mx.arange(S, dtype=mx.int32)
        n_complete = (q_pos_idx + 1) // r  # [S]

        # Staggered refresh fast path on S == 1 decode: reuse cached top-K page IDs
        if S == 1 and self.refresh_interval > 1:
            step = self._decode_step
            self._decode_step += 1
            if (
                self._cached_ids is not None
                and self._cached_valid_blocks is not None
                and ((step + self.layer_slot) % self.refresh_interval != 0)
            ):
                ids = mx.concatenate([self._cached_ids, n_complete[None, :, None]], axis=-1)
                tok = (ids[..., None] * r + mx.arange(r, dtype=mx.int32)).reshape(B, 1, -1)
                picked = mx.concatenate(
                    [self._cached_valid_blocks, mx.ones((B, 1, 1), dtype=mx.bool_)], axis=-1
                )
                valid = mx.repeat(picked, r, axis=-1) & (tok <= q_pos_idx[None, :, None])
                return mx.minimum(tok, kv_len - 1), mx.stop_gradient(valid)

        G = H // self.n_kv_heads
        qf = q[0].astype(mx.float32).reshape(self.n_kv_heads, G, S, D).transpose(2, 0, 1, 3)
        qp_flat = mx.maximum(qf, 0.0).transpose(1, 0, 2, 3).reshape(self.n_kv_heads, S * G, D)
        qn_flat = mx.minimum(qf, 0.0).transpose(1, 0, 2, 3).reshape(self.n_kv_heads, S * G, D)

        k = min(self.block_topk, n_blocks)
        self._materialize_l1()
        self._materialize_l2()

        # Level-2 Super-Box hierarchical pruning when S == 1 and n_sboxes is large enough to benefit
        sbp = self.sbox_pages
        sb_topk = max(math.ceil(k / sbp) * 4, 8)
        if use_superbox and S == 1 and self.n_sboxes > sb_topk * 2:
            sb_scores = self._score_boxes(
                qp_flat,
                qn_flat,
                self._sb_min_fp8[: self.n_sboxes],
                self._sb_max_fp8[: self.n_sboxes],
                self._sb_scales[: self.n_sboxes],
                S=1,
                G=G,
            )  # [1, 1, n_sboxes]
            top_sb = mx.argpartition(-sb_scores, sb_topk - 1, axis=-1)[0, 0, :sb_topk]
            # Expand winning super-boxes to child page IDs + any trailing unboxed pages
            cand_pages = (top_sb[:, None] * sbp + mx.arange(sbp, dtype=mx.int32)[None, :]).reshape(-1)
            boxed_limit = self.n_sboxes * sbp
            if n_blocks > boxed_limit:
                tail_pages = mx.arange(boxed_limit, n_blocks, dtype=mx.int32)
                cand_pages = mx.concatenate([cand_pages, tail_pages], axis=0)
            cand_scores = self._score_boxes(
                qp_flat,
                qn_flat,
                self._k_min_fp8[cand_pages],
                self._k_max_fp8[cand_pages],
                self._scales[cand_pages],
                S=1,
                G=G,
            )  # [1, 1, n_cand]
            cand_scores = mx.where(cand_pages[None, None, :] < n_complete[None, :, None], cand_scores, -mx.inf)
            k_eff = min(k, int(cand_pages.shape[0]))
            top_local = mx.argpartition(-cand_scores, k_eff - 1, axis=-1)[..., :k_eff]
            best = mx.take_along_axis(cand_scores, top_local, axis=-1)
            ids = cand_pages[top_local].astype(mx.int32)
        else:
            scores = self._score_boxes(
                qp_flat,
                qn_flat,
                self._k_min_fp8[:n_blocks],
                self._k_max_fp8[:n_blocks],
                self._scales[:n_blocks],
                S=S,
                G=G,
            )
            cols = mx.arange(n_blocks, dtype=mx.int32)[None, None, :]
            scores = mx.where(cols < n_complete[None, :, None], scores, -mx.inf)
            top = mx.argpartition(-scores, k - 1, axis=-1)[..., :k]
            best = mx.take_along_axis(scores, top, axis=-1)
            ids = top.astype(mx.int32)

        valid_blocks = best > -mx.inf
        if S == 1 and self.refresh_interval > 1:
            self._cached_ids = ids
            self._cached_valid_blocks = valid_blocks

        ids = mx.concatenate([ids, n_complete[None, :, None]], axis=-1)
        tok = (ids[..., None] * r + mx.arange(r, dtype=mx.int32)).reshape(B, S, -1)
        picked = mx.concatenate([valid_blocks, mx.ones((B, S, 1), dtype=mx.bool_)], axis=-1)
        valid = mx.repeat(picked, r, axis=-1) & (tok <= q_pos_idx[None, :, None])
        return mx.minimum(tok, kv_len - 1), mx.stop_gradient(valid)
