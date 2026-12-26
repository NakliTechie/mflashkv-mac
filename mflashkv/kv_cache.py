"""4 KiB SSD-backed KV cache and L-3 lookahead prefetch controller for Qwen4-35B-A3B."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any

import mlx.core as mx
import numpy as np

from mflashkv.io_engine import BlockIndexEntry, MFlashIOEngine

TOKENS_PER_PAGE = 4
N_KV_HEADS = 2
HEAD_DIM = 256
# 4 tokens * 2 (K,V) * 2 kv_heads * 256 head_dim * 1 byte (FP8 E4M3) = 4,096 bytes
PAGE_BYTES = TOKENS_PER_PAGE * 2 * N_KV_HEADS * HEAD_DIM


def pack_kv_pages_fp8(k: mx.array, v: mx.array) -> np.ndarray:
    """Pack [n_pages * 4, 2, 256] K and V tensors into contiguous [n_pages, 4096] uint8 FP8."""
    n_tok = k.shape[0]
    assert n_tok % TOKENS_PER_PAGE == 0
    n_pages = n_tok // TOKENS_PER_PAGE
    # Layout per page: [4 tokens, 2 (K/V), 2 kv_heads, 256 head_dim] -> 4096 bytes
    kv = mx.stack([k, v], axis=1)  # [n_tok, 2, 2, 256]
    kv_fp8 = mx.to_fp8(kv).reshape(n_pages, PAGE_BYTES)
    mx.eval(kv_fp8)
    return np.array(kv_fp8, dtype=np.uint8, copy=False)


def unpack_kv_pages_fp8(raw_pages: np.ndarray, dtype: mx.Dtype = mx.bfloat16) -> tuple[mx.array, mx.array]:
    """Unpack [n_pages, 4096] uint8 FP8 pages into K, V of shape [1, 2, n_pages * 4, 256]."""
    n_pages = raw_pages.shape[0]
    arr = mx.array(raw_pages.reshape(n_pages * TOKENS_PER_PAGE, 2, N_KV_HEADS, HEAD_DIM))
    kv = mx.from_fp8(arr, dtype=dtype)  # [T, 2, 2, 256]
    k = kv[:, 0].transpose(1, 0, 2)[None]  # [1, 2, T, 256]
    v = kv[:, 1].transpose(1, 0, 2)[None]  # [1, 2, T, 256]
    return k, v


def pack_kv_pages_bf16(k: mx.array, v: mx.array) -> np.ndarray:
    """Pack [n_pages * 4, 2, 256] K and V tensors into contiguous [n_pages, 8192] uint8 BF16."""
    n_tok = k.shape[0]
    assert n_tok % TOKENS_PER_PAGE == 0
    n_pages = n_tok // TOKENS_PER_PAGE
    kv = mx.stack([k.astype(mx.bfloat16), v.astype(mx.bfloat16)], axis=1)
    kv_u8 = kv.view(mx.uint8).reshape(n_pages, PAGE_BYTES * 2)
    mx.eval(kv_u8)
    return np.array(kv_u8, dtype=np.uint8, copy=False)


def unpack_kv_pages_bf16(raw_pages: np.ndarray, dtype: mx.Dtype = mx.bfloat16) -> tuple[mx.array, mx.array]:
    """Unpack [n_pages, 8192] uint8 BF16 pages into K, V of shape [1, 2, n_pages * 4, 256]."""
    n_pages = raw_pages.shape[0]
    arr = mx.array(raw_pages.reshape(n_pages * TOKENS_PER_PAGE, 2, N_KV_HEADS, HEAD_DIM * 2))
    kv = arr.view(mx.bfloat16).astype(dtype)
    k = kv[:, 0].transpose(1, 0, 2)[None]
    v = kv[:, 1].transpose(1, 0, 2)[None]
    return k, v


class SSDPagedKVCache:
    """SSD-paged KV cache for one Qwen4 full-attention layer (B=1).

    Complete 4-token pages live on APFS (`MFlashIOEngine`) and are cached in the
    shared unified-memory LRU pool (4 KiB FP8 or 8 KiB BF16). Only the 0..3-token
    incomplete tail stays in RAM.
    """

    def __init__(
        self,
        engine: MFlashIOEngine,
        layer_slot: int,
        dtype: mx.Dtype = mx.bfloat16,
    ) -> None:
        self.engine = engine
        self.layer_slot = layer_slot
        self.dtype = dtype
        self.use_bf16_pages = engine.page_bytes == PAGE_BYTES * 2
        self.offset: int = 0
        self.n_complete_pages: int = 0
        # Incomplete tail buffer: shape [n_tail, 2, 256] where 0 <= n_tail < 4
        self._tail_k: mx.array | None = None
        self._tail_v: mx.array | None = None

    @property
    def n_tail(self) -> int:
        return 0 if self._tail_k is None else int(self._tail_k.shape[0])

    def append(self, k: mx.array, v: mx.array) -> None:
        """Append K, V of shape [1, 2, S, 256]; flush any complete 4-token pages to SSD."""
        k_tok = k[0].transpose(1, 0, 2)  # [S, 2, 256]
        v_tok = v[0].transpose(1, 0, 2)  # [S, 2, 256]
        if self._tail_k is not None:
            k_tok = mx.concatenate([self._tail_k, k_tok], axis=0)
            v_tok = mx.concatenate([self._tail_v, v_tok], axis=0)

        total = int(k_tok.shape[0])
        n_new_pages = total // TOKENS_PER_PAGE
        rem = total % TOKENS_PER_PAGE

        if n_new_pages > 0:
            n_flush = n_new_pages * TOKENS_PER_PAGE
            raw = (
                pack_kv_pages_bf16(k_tok[:n_flush], v_tok[:n_flush])
                if self.use_bf16_pages
                else pack_kv_pages_fp8(k_tok[:n_flush], v_tok[:n_flush])
            )
            start_pid = self.n_complete_pages
            pids = np.arange(start_pid, start_pid + n_new_pages, dtype=np.uint32)
            self.engine.put_pages(self.layer_slot, pids, raw)

            for i in range(n_new_pages):
                pid = int(start_pid + i)
                entry = BlockIndexEntry(
                    page_id=pid,
                    token_start=pid * TOKENS_PER_PAGE,
                    valid_tokens=TOKENS_PER_PAGE,
                    flags=1,
                    kv_scale=1.0,
                )
                self.engine.set_block_index(self.layer_slot, pid, entry)
            self.n_complete_pages += n_new_pages

        if rem > 0:
            self._tail_k = mx.contiguous(k_tok[-rem:])
            self._tail_v = mx.contiguous(v_tok[-rem:])
        else:
            self._tail_k = None
            self._tail_v = None

        self.offset += int(k.shape[2])

    def _gather_pages_chunked(self, pids: np.ndarray) -> tuple[mx.array, mx.array]:
        """Gather complete page IDs in chunks <= cache_capacity_pages so LRU pins never overflow."""
        chunk = max(1, self.engine.cache_capacity_pages)
        ks: list[mx.array] = []
        vs: list[mx.array] = []
        for s0 in range(0, int(pids.size), chunk):
            sub = pids[s0 : s0 + chunk]
            slots = self.engine.gather_kv_sync(self.layer_slot, sub)
            try:
                raw = self.engine.pool_pages[slots].copy()
                k_p, v_p = (
                    unpack_kv_pages_bf16(raw, dtype=self.dtype)
                    if self.use_bf16_pages
                    else unpack_kv_pages_fp8(raw, dtype=self.dtype)
                )
                ks.append(k_p)
                vs.append(v_p)
            finally:
                self.engine.unpin_slots(slots)
        if len(ks) == 1:
            return ks[0], vs[0]
        return mx.concatenate(ks, axis=2), mx.concatenate(vs, axis=2)

    def gather_all_dense(self) -> tuple[mx.array, mx.array]:
        """Materialize full prefix KV (used when kv_len <= indexer budget, <= 2048 tokens)."""
        parts_k: list[mx.array] = []
        parts_v: list[mx.array] = []
        if self.n_complete_pages > 0:
            pids = np.arange(self.n_complete_pages, dtype=np.uint32)
            k_p, v_p = self._gather_pages_chunked(pids)
            parts_k.append(k_p)
            parts_v.append(v_p)

        if self._tail_k is not None:
            parts_k.append(self._tail_k.transpose(1, 0, 2)[None])
            parts_v.append(self._tail_v.transpose(1, 0, 2)[None])

        if len(parts_k) == 1:
            return parts_k[0], parts_v[0]
        return mx.concatenate(parts_k, axis=2), mx.concatenate(parts_v, axis=2)

    def gather_selected_pages(
        self, page_ids: np.ndarray
    ) -> tuple[mx.array, mx.array, dict[int, int]]:
        """Gather a set of complete page IDs from LRU/SSD and append the in-RAM tail.

        Returns (k_gathered [1, 2, T_g, 256], v_gathered [1, 2, T_g, 256], page_to_local_idx).
        """
        unique_pids = np.unique(page_ids[page_ids < self.n_complete_pages]).astype(np.uint32)
        parts_k: list[mx.array] = []
        parts_v: list[mx.array] = []
        page_to_local: dict[int, int] = {}

        if unique_pids.size > 0:
            k_p, v_p = self._gather_pages_chunked(unique_pids)
            parts_k.append(k_p)
            parts_v.append(v_p)
            for idx, pid in enumerate(unique_pids.tolist()):
                page_to_local[pid] = idx

        if self._tail_k is not None:
            parts_k.append(self._tail_k.transpose(1, 0, 2)[None])
            parts_v.append(self._tail_v.transpose(1, 0, 2)[None])

        k_out = parts_k[0] if len(parts_k) == 1 else mx.concatenate(parts_k, axis=2)
        v_out = parts_v[0] if len(parts_v) == 1 else mx.concatenate(parts_v, axis=2)
        return k_out, v_out, page_to_local


@dataclass
class PendingPrefetch:
    layer_idx: int
    layer_slot: int
    ticket: int
    page_ids: np.ndarray
    slots: np.ndarray


@dataclass
class LookaheadMetrics:
    prefetches_issued: int = 0
    prefetched_pages_total: int = 0
    reselected_pages_total: int = 0
    lookahead_hits_total: int = 0

    @property
    def recall(self) -> float:
        if self.reselected_pages_total == 0:
            return 1.0
        return self.lookahead_hits_total / self.reselected_pages_total


class LookaheadController:
    """Coordinates L-3 async KV prefetch using NativeQuery('residual') and L reselection."""

    def __init__(self, engine: MFlashIOEngine, lead: int = 3) -> None:
        self.engine = engine
        self.lead = lead
        self._pending: dict[int, PendingPrefetch] = {}
        self.metrics = LookaheadMetrics()

    def issue_prefetch(
        self,
        h: mx.array,
        target_layer: Any,
        target_layer_idx: int,
        target_layer_slot: int,
        idx_cache: Any,
        n_complete_pages: int,
    ) -> None:
        """Called at layer (target_layer_idx - 3) during decode (S == 1).

        Uses NativeQuery('residual'): projects the target layer's hyper-connection
        input through target_layer.self_attn.indexer.index_qk_proj[:512] to predict
        top-K page IDs and enqueues high-priority async pread(F_NOCACHE) reads.
        """
        if h.shape[1] != 1 or idx_cache is None or n_complete_pages == 0:
            return
        indexer = target_layer.self_attn.indexer
        kv_len = int(idx_cache.offset)
        if kv_len <= indexer.token_budget:
            return

        r = indexer.compress_ratio
        n_blocks = min(kv_len // r, n_complete_pages)
        if n_blocks == 0:
            return

        # NativeQuery("residual"): mix hyper-connection streams using target layer's mixer
        x_early, _ = target_layer.attn_hyper_connection(h)
        split = indexer.n_heads * indexer.head_dim
        qk_early = indexer.index_qk_proj(x_early)
        q_early = qk_early[..., :split].reshape(1, 1, indexer.n_heads, indexer.head_dim)
        q_early = indexer.q_layernorm(q_early).transpose(0, 2, 1, 3)
        q_early = indexer.rope(q_early, offset=kv_len).astype(mx.float32)

        block_keys = idx_cache.values[:, 0, r - 1 : n_blocks * r : r]
        scores = q_early @ block_keys[:, None].astype(mx.float32).swapaxes(-1, -2)
        scores = mx.maximum(scores, 0).sum(axis=1) / math.sqrt(indexer.head_dim)

        k = min(indexer.block_topk, n_blocks)
        top = mx.argpartition(-scores, k - 1, axis=-1)[..., :k]
        mx.eval(top)
        page_ids = np.array(top[0, 0], dtype=np.uint32)

        ticket, slots = self.engine.prefetch_kv_async(target_layer_slot, page_ids)
        self._pending[target_layer_idx] = PendingPrefetch(
            layer_idx=target_layer_idx,
            layer_slot=target_layer_slot,
            ticket=ticket,
            page_ids=page_ids,
            slots=slots,
        )
        self.metrics.prefetches_issued += 1
        self.metrics.prefetched_pages_total += int(page_ids.size)

    def wait_and_release(
        self, target_layer_idx: int, selected_page_ids: np.ndarray | None = None
    ) -> None:
        """Wait for L-3 prefetch at layer L, record lookahead recall, and unpin slots."""
        pending = self._pending.pop(target_layer_idx, None)
        if pending is None:
            return
        self.engine.wait(pending.ticket)
        if selected_page_ids is not None and selected_page_ids.size > 0:
            prefetched_set = set(pending.page_ids.tolist())
            selected_set = set(selected_page_ids.tolist())
            self.metrics.reselected_pages_total += len(selected_set)
            self.metrics.lookahead_hits_total += len(selected_set & prefetched_set)
        self.engine.unpin_slots(pending.slots)

    def clear(self) -> None:
        for pending in list(self._pending.values()):
            self.engine.wait(pending.ticket)
            self.engine.unpin_slots(pending.slots)
        self._pending.clear()
