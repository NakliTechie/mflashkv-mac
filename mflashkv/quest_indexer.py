"""Rung 8: Training-free Quest min-max KV page centroid indexer (universal fallback).

Computes per-page, per-KV-head element-wise (k_min, k_max) summaries in compact FP8
during append() and scores candidate pages with the exact Quest upper bound:

    score(q, page p) = sum_d max(q_d * k_min[p, d], q_d * k_max[p, d])

Works on ANY GQA/MHA model without a trained sparse indexer checkpoint (such as
qwen4-index.safetensors), enabling universal SSD-paged KV caching across Llama,
Qwen3, Gemma, and Qwen4 models.
"""

from __future__ import annotations

import math

import mlx.core as mx
import numpy as np

from mflashkv.kv_cache import FP8_E4M3_MAX, TOKENS_PER_PAGE


class QuestPageIndexer:
    """Training-free per-page min/max key centroid indexer (FP8 E4M3 storage)."""

    def __init__(
        self,
        n_kv_heads: int = 2,
        head_dim: int = 256,
        tokens_per_page: int = TOKENS_PER_PAGE,
        token_budget: int = 2048,
        initial_capacity_pages: int = 1024,
    ) -> None:
        self.n_kv_heads = n_kv_heads
        self.head_dim = head_dim
        self.tokens_per_page = tokens_per_page
        self.token_budget = token_budget
        self.block_topk = max(1, token_budget // tokens_per_page)

        self.n_pages: int = 0
        self._cap: int = initial_capacity_pages
        # Compact FP8 E4M3 min/max buffers: [cap, n_kv_heads, head_dim] uint8
        # Plus per-page per-head float32 scale: [cap, n_kv_heads, 1]
        self._k_min_fp8 = mx.zeros((self._cap, n_kv_heads, head_dim), dtype=mx.uint8)
        self._k_max_fp8 = mx.zeros((self._cap, n_kv_heads, head_dim), dtype=mx.uint8)
        self._scales = mx.ones((self._cap, n_kv_heads, 1), dtype=mx.float32)

        # Incomplete tail keys [n_tail, n_kv_heads, head_dim] until a full page forms
        self._tail_k: mx.array | None = None
        self.offset: int = 0

    def _grow(self, needed: int) -> None:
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

    def append_keys(self, k: mx.array) -> None:
        """Ingest post-RoPE keys k of shape [1, n_kv_heads, S, head_dim] and update page centroids."""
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
            amax = mx.maximum(
                mx.max(mx.abs(p_min), axis=-1, keepdims=True),
                mx.max(mx.abs(p_max), axis=-1, keepdims=True),
            )
            scale = mx.maximum(amax / FP8_E4M3_MAX, mx.array(1e-6, dtype=mx.float32))
            min_fp8 = mx.to_fp8(p_min / scale)
            max_fp8 = mx.to_fp8(p_max / scale)

            start = self.n_pages
            end = start + n_new
            self._grow(end)
            self._k_min_fp8[start:end] = min_fp8
            self._k_max_fp8[start:end] = max_fp8
            self._scales[start:end] = scale
            self.n_pages = end

        if rem > 0:
            self._tail_k = mx.contiguous(k_tok[-rem:])
        else:
            self._tail_k = None

        self.offset += int(k.shape[2])

    def truncate(self, new_offset: int) -> None:
        """Roll back Quest centroid state on speculative rejection."""
        if new_offset < 0 or new_offset > self.offset:
            raise ValueError(f"Invalid Quest truncate offset {new_offset} (current={self.offset})")
        self.n_pages = new_offset // self.tokens_per_page
        new_rem = new_offset % self.tokens_per_page
        if new_rem == 0:
            self._tail_k = None
        elif self._tail_k is not None and new_rem <= int(self._tail_k.shape[0]):
            self._tail_k = mx.contiguous(self._tail_k[:new_rem])
        else:
            self._tail_k = None
        self.offset = new_offset

    def select_pages(
        self, q: mx.array, kv_len: int
    ) -> tuple[mx.array, mx.array] | None:
        """Select top-K pages per query using exact Quest min/max upper bound.

        Args:
            q: Post-RoPE queries of shape [1, n_q_heads, S, head_dim].
            kv_len: Total KV length including current tokens.

        Returns:
            None if kv_len <= token_budget (use dense causal attention),
            else (tok [1, S, (k+1)*r] int32, valid [1, S, (k+1)*r] bool) matching QSAIndexer ABI.
        """
        if kv_len <= self.token_budget or self.n_pages == 0:
            return None

        B, H, S, D = q.shape
        r = self.tokens_per_page
        n_blocks = self.n_pages
        G = H // self.n_kv_heads

        # Dequantize active page centroids [n_blocks, n_kv_heads, D]
        sc = self._scales[:n_blocks]
        k_min = mx.from_fp8(self._k_min_fp8[:n_blocks], dtype=mx.float32) * sc
        k_max = mx.from_fp8(self._k_max_fp8[:n_blocks], dtype=mx.float32) * sc

        # Reshape q -> [S, n_kv_heads, G, D]
        qf = q[0].astype(mx.float32).reshape(self.n_kv_heads, G, S, D).transpose(2, 0, 1, 3)
        # Quest upper bound: for each element, max(q * k_min, q * k_max) =
        # q_pos * k_max + q_neg * k_min (exact and computes via TWO fast matmuls!)
        q_pos = mx.maximum(qf, 0.0)
        q_neg = mx.minimum(qf, 0.0)

        # Transpose centroids to [n_kv_heads, D, n_blocks] for batched matmul
        k_max_t = k_max.transpose(1, 2, 0)  # [n_kv_heads, D, n_blocks]
        k_min_t = k_min.transpose(1, 2, 0)  # [n_kv_heads, D, n_blocks]

        # [n_kv_heads, S*G, D] @ [n_kv_heads, D, n_blocks] -> [n_kv_heads, S*G, n_blocks]
        qp_flat = q_pos.transpose(1, 0, 2, 3).reshape(self.n_kv_heads, S * G, D)
        qn_flat = q_neg.transpose(1, 0, 2, 3).reshape(self.n_kv_heads, S * G, D)
        ub = (qp_flat @ k_max_t + qn_flat @ k_min_t).reshape(self.n_kv_heads, S, G, n_blocks)
        # Aggregate across all query heads (sum of upper bounds, scaled by 1/sqrt(D))
        scores = ub.sum(axis=(0, 2))[None] / math.sqrt(D)  # [1, S, n_blocks]

        # Causal mask: each query s at position (kv_len - S + s) only sees complete pages < its own page
        q_pos_idx = (kv_len - S) + mx.arange(S, dtype=mx.int32)
        n_complete = (q_pos_idx + 1) // r  # [S]
        cols = mx.arange(n_blocks, dtype=mx.int32)[None, None, :]  # [1, 1, n_blocks]
        scores = mx.where(cols < n_complete[None, :, None], scores, -mx.inf)

        k = min(self.block_topk, n_blocks)
        top = mx.argpartition(-scores, k - 1, axis=-1)[..., :k]
        best = mx.take_along_axis(scores, top, axis=-1)
        ids = top.astype(mx.int32)

        # Append each query's own partial block (identical ABI to QSAIndexer)
        ids = mx.concatenate([ids, n_complete[None, :, None]], axis=-1)
        tok = (ids[..., None] * r + mx.arange(r, dtype=mx.int32)).reshape(B, S, -1)
        picked = mx.concatenate([best > -mx.inf, mx.ones((B, S, 1), dtype=mx.bool_)], axis=-1)
        valid = mx.repeat(picked, r, axis=-1) & (tok <= q_pos_idx[None, :, None])
        return mx.minimum(tok, kv_len - 1), mx.stop_gradient(valid)
