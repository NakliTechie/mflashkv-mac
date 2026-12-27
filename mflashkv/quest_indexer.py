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
        self._cap: int = initial_capacity_pages
        # Level-1 page centroids: [cap, n_kv_heads, head_dim] uint8 FP8 + [cap, n_kv_heads, 1] scale
        self._k_min_fp8 = mx.zeros((self._cap, n_kv_heads, head_dim), dtype=mx.uint8)
        self._k_max_fp8 = mx.zeros((self._cap, n_kv_heads, head_dim), dtype=mx.uint8)
        self._scales = mx.ones((self._cap, n_kv_heads, 1), dtype=mx.float32)

        # Level-2 Super-Box envelopes (each covers `sbox_pages` consecutive pages)
        self.n_sboxes: int = 0
        self._sb_cap: int = max(64, initial_capacity_pages // self.sbox_pages)
        self._sb_min_fp8 = mx.zeros((self._sb_cap, n_kv_heads, head_dim), dtype=mx.uint8)
        self._sb_max_fp8 = mx.zeros((self._sb_cap, n_kv_heads, head_dim), dtype=mx.uint8)
        self._sb_scales = mx.ones((self._sb_cap, n_kv_heads, 1), dtype=mx.float32)

        # Incomplete tail keys [n_tail, n_kv_heads, head_dim] until a full page forms
        self._tail_k: mx.array | None = None
        self.offset: int = 0

        # Staggered refresh cache for S==1 decode
        self._decode_step: int = 0
        self._cached_ids: mx.array | None = None
        self._cached_valid_blocks: mx.array | None = None

    def _grow_l1(self, needed: int) -> None:
        if needed <= self._cap:
            return
        new_cap = max(needed, self._cap * 2)
        pad_n = new_cap - self._cap
        self._k_min_fp8 = mx.concatenate(
            [self._k_min_fp8, mx.zeros((pad_n, self.n_kv_heads, self.head_dim), dtype=mx.uint8)],
            axis=0,
        )
        self._k_max_fp8 = mx.concatenate(
            [self._k_max_fp8, mx.zeros((pad_n, self.n_kv_heads, self.head_dim), dtype=mx.uint8)],
            axis=0,
        )
        self._scales = mx.concatenate(
            [self._scales, mx.ones((pad_n, self.n_kv_heads, 1), dtype=mx.float32)],
            axis=0,
        )
        self._cap = new_cap

    def _grow_l2(self, needed: int) -> None:
        if needed <= self._sb_cap:
            return
        new_cap = max(needed, self._sb_cap * 2)
        pad_n = new_cap - self._sb_cap
        self._sb_min_fp8 = mx.concatenate(
            [self._sb_min_fp8, mx.zeros((pad_n, self.n_kv_heads, self.head_dim), dtype=mx.uint8)],
            axis=0,
        )
        self._sb_max_fp8 = mx.concatenate(
            [self._sb_max_fp8, mx.zeros((pad_n, self.n_kv_heads, self.head_dim), dtype=mx.uint8)],
            axis=0,
        )
        self._sb_scales = mx.concatenate(
            [self._sb_scales, mx.ones((pad_n, self.n_kv_heads, 1), dtype=mx.float32)],
            axis=0,
        )
        self._sb_cap = new_cap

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

            start = self.n_pages
            end = start + n_new
            self._grow_l1(end)
            self._k_min_fp8[start:end] = min_fp8
            self._k_max_fp8[start:end] = max_fp8
            self._scales[start:end] = scale
            self.n_pages = end

            # Update any newly completed Level-2 Super-Boxes
            target_sboxes = self.n_pages // self.sbox_pages
            if target_sboxes > self.n_sboxes:
                sb_start = self.n_sboxes
                n_new_sb = target_sboxes - sb_start
                p0 = sb_start * self.sbox_pages
                p1 = target_sboxes * self.sbox_pages
                sc_slice = self._scales[p0:p1]
                l1_min = (mx.from_fp8(self._k_min_fp8[p0:p1], dtype=mx.float32) * sc_slice).reshape(
                    n_new_sb, self.sbox_pages, self.n_kv_heads, self.head_dim
                )
                l1_max = (mx.from_fp8(self._k_max_fp8[p0:p1], dtype=mx.float32) * sc_slice).reshape(
                    n_new_sb, self.sbox_pages, self.n_kv_heads, self.head_dim
                )
                sb_min = mx.min(l1_min, axis=1)
                sb_max = mx.max(l1_max, axis=1)
                smin_fp8, smax_fp8, sscale = self._quantize_boxes(sb_min, sb_max)
                self._grow_l2(target_sboxes)
                self._sb_min_fp8[sb_start:target_sboxes] = smin_fp8
                self._sb_max_fp8[sb_start:target_sboxes] = smax_fp8
                self._sb_scales[sb_start:target_sboxes] = sscale
                self.n_sboxes = target_sboxes

        if rem > 0:
            self._tail_k = mx.contiguous(k_tok[-rem:])
        else:
            self._tail_k = None

        self.offset += int(k.shape[2])

    def truncate(self, new_offset: int) -> None:
        """Roll back Quest L1/L2 centroid state and invalidate staggered refresh cache."""
        if new_offset < 0 or new_offset > self.offset:
            raise ValueError(f"Invalid Quest truncate offset {new_offset} (current={self.offset})")
        self.n_pages = new_offset // self.tokens_per_page
        self.n_sboxes = self.n_pages // self.sbox_pages
        new_rem = new_offset % self.tokens_per_page
        if new_rem == 0:
            self._tail_k = None
        elif self._tail_k is not None and new_rem <= int(self._tail_k.shape[0]):
            self._tail_k = mx.contiguous(self._tail_k[:new_rem])
        else:
            self._tail_k = None
        self.offset = new_offset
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
        """Compute Quest upper-bound scores [1, S, N_boxes] via two batched matmuls."""
        k_min = mx.from_fp8(b_min_fp8, dtype=mx.float32) * b_scales
        k_max = mx.from_fp8(b_max_fp8, dtype=mx.float32) * b_scales
        k_max_t = k_max.transpose(1, 2, 0)  # [n_kv_heads, D, N]
        k_min_t = k_min.transpose(1, 2, 0)  # [n_kv_heads, D, N]
        n_boxes = int(b_scales.shape[0])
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
