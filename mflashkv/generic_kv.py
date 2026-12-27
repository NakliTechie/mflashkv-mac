"""Rung 9: Model-agnostic NVMe-paged KVCache adapter for standard mlx-lm GQA/MHA models.

Drop-in replacement for `mlx_lm.models.cache.KVCache` supporting any standard
`mlx-lm` architecture (Llama, Qwen3, Gemma, Mistral, Phi, etc.) with:
  - Arbitrary `(n_kv_heads, head_dim)` packed into 4 KiB-aligned APFS pages via `MFlashIOEngine`
  - Exact BF16 or per-head scaled FP8 E4M3 page storage
  - Optional training-free Quest Level-2 Super-Box + staggered `ri=16` sparse decode
    (via a lightweight non-invasive `q` hook on each layer's `self_attn`)
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import mlx.core as mx
import numpy as np
from mlx_lm.models.cache import create_attention_mask

from mflashkv.io_engine import MFlashIOEngine
from mflashkv.kv_cache import FP8_E4M3_MAX, TOKENS_PER_PAGE
from mflashkv.quest_indexer import QuestPageIndexer


def _align_up_4k(n: int) -> int:
    return ((n + 4095) // 4096) * 4096


class GenericSSDKVCache:
    """Drop-in mlx-lm KVCache backed by MFlashIOEngine + QuestPageIndexer (B=1)."""

    def __init__(
        self,
        engine: MFlashIOEngine,
        layer_slot: int,
        n_kv_heads: int,
        head_dim: int,
        tokens_per_page: int = TOKENS_PER_PAGE,
        use_bf16_pages: bool = False,
        token_budget: int = 2048,
        sbox_pages: int = 16,
        refresh_interval: int = 16,
        dtype: mx.Dtype = mx.bfloat16,
    ) -> None:
        self.engine = engine
        self.layer_slot = layer_slot
        self.n_kv_heads = n_kv_heads
        self.head_dim = head_dim
        self.tokens_per_page = tokens_per_page
        self.use_bf16_pages = use_bf16_pages
        self.dtype = dtype

        elem_bytes = 2 if use_bf16_pages else 1
        self.raw_page_bytes = tokens_per_page * 2 * n_kv_heads * head_dim * elem_bytes
        if self.raw_page_bytes > engine.page_bytes:
            raise ValueError(
                f"raw_page_bytes ({self.raw_page_bytes}) > engine.page_bytes ({engine.page_bytes})"
            )

        self.offset: int = 0
        self.n_complete_pages: int = 0
        self._tail_k: mx.array | None = None
        self._tail_v: mx.array | None = None
        self._scale_cap: int = 1024
        self._page_scales = np.ones((self._scale_cap, 2, n_kv_heads), dtype=np.float32)
        self._gather_scratch = np.empty((256, engine.page_bytes), dtype=np.uint8)

        self.quest = QuestPageIndexer(
            n_kv_heads=n_kv_heads,
            head_dim=head_dim,
            tokens_per_page=tokens_per_page,
            token_budget=token_budget,
            sbox_pages=sbox_pages,
            refresh_interval=refresh_interval,
            layer_slot=layer_slot,
        )
        self._pending_query: mx.array | None = None

    @property
    def is_trimmable(self) -> bool:
        return True

    def size(self) -> int:
        return self.offset

    def empty(self) -> bool:
        return self.offset == 0

    def make_mask(self, *args: Any, **kwargs: Any) -> Any:
        return create_attention_mask(*args, offset=self.offset, **kwargs)

    def set_query(self, q: mx.array) -> None:
        """Optionally attach post-RoPE query [1, n_q_heads, S, head_dim] for sparse Quest decode."""
        self._pending_query = q

    def _ensure_scale_cap(self, needed: int) -> None:
        if needed <= self._scale_cap:
            return
        new_cap = max(needed, self._scale_cap * 2)
        new_arr = np.ones((new_cap, 2, self.n_kv_heads), dtype=np.float32)
        new_arr[: self.n_complete_pages] = self._page_scales[: self.n_complete_pages]
        self._page_scales = new_arr
        self._scale_cap = new_cap

    def _pack_pages(self, k_flush: mx.array, v_flush: mx.array, n_pages: int) -> tuple[np.ndarray, np.ndarray | None]:
        """Pack [n_pages * r, n_kv_heads, head_dim] K/V into [n_pages, engine.page_bytes] uint8."""
        pb = self.engine.page_bytes
        if self.use_bf16_pages:
            kv = mx.stack([k_flush.astype(mx.bfloat16), v_flush.astype(mx.bfloat16)], axis=1)
            raw = kv.view(mx.uint8).reshape(n_pages, self.raw_page_bytes)
            mx.eval(raw)
            raw_np = np.array(raw, dtype=np.uint8, copy=False)
            scales_np = None
        else:
            kv = mx.stack([k_flush.astype(mx.float32), v_flush.astype(mx.float32)], axis=1).reshape(
                n_pages, self.tokens_per_page, 2, self.n_kv_heads, self.head_dim
            )
            amax = mx.max(mx.abs(kv), axis=(1, 4), keepdims=True)
            scale = mx.maximum(amax / FP8_E4M3_MAX, mx.array(1e-6, dtype=mx.float32))
            kv_fp8 = mx.to_fp8(kv / scale).reshape(n_pages, self.raw_page_bytes)
            scales_mx = scale.reshape(n_pages, 2, self.n_kv_heads)
            mx.eval(kv_fp8, scales_mx)
            raw_np = np.array(kv_fp8, dtype=np.uint8, copy=False)
            scales_np = np.array(scales_mx, dtype=np.float32, copy=False)

        if self.raw_page_bytes == pb:
            return raw_np, scales_np
        padded = np.zeros((n_pages, pb), dtype=np.uint8)
        padded[:, : self.raw_page_bytes] = raw_np
        return padded, scales_np

    def _unpack_pages(self, raw_padded: np.ndarray, pids: np.ndarray) -> tuple[mx.array, mx.array]:
        n_pages = raw_padded.shape[0]
        raw = raw_padded[:, : self.raw_page_bytes]
        if self.use_bf16_pages:
            arr = mx.array(
                raw.reshape(n_pages * self.tokens_per_page, 2, self.n_kv_heads, self.head_dim * 2)
            )
            kv = arr.view(mx.bfloat16).astype(self.dtype)
        else:
            arr = mx.array(
                raw.reshape(n_pages, self.tokens_per_page, 2, self.n_kv_heads, self.head_dim)
            )
            sc = mx.array(self._page_scales[pids], dtype=mx.float32)[:, None, :, :, None]
            kv = (mx.from_fp8(arr, dtype=mx.float32) * sc).astype(self.dtype).reshape(
                n_pages * self.tokens_per_page, 2, self.n_kv_heads, self.head_dim
            )
        k = kv[:, 0].transpose(1, 0, 2)[None]
        v = kv[:, 1].transpose(1, 0, 2)[None]
        return k, v

    def _gather_pages(self, pids: np.ndarray) -> tuple[mx.array, mx.array]:
        chunk = max(1, self.engine.cache_capacity_pages)
        ks: list[mx.array] = []
        vs: list[mx.array] = []
        for s0 in range(0, int(pids.size), chunk):
            sub = pids[s0 : s0 + chunk]
            count = int(sub.size)
            if count > self._gather_scratch.shape[0]:
                self._gather_scratch = np.empty((count, self.engine.page_bytes), dtype=np.uint8)
            raw = self.engine.gather_copy_sync(self.layer_slot, sub, dst=self._gather_scratch)
            k_p, v_p = self._unpack_pages(raw, sub)
            ks.append(k_p)
            vs.append(v_p)
        if len(ks) == 1:
            return ks[0], vs[0]
        return mx.concatenate(ks, axis=2), mx.concatenate(vs, axis=2)

    def _append(self, keys: mx.array, values: mx.array) -> None:
        self.dtype = keys.dtype
        k_tok = keys[0].transpose(1, 0, 2)  # [S, n_kv_heads, head_dim]
        v_tok = values[0].transpose(1, 0, 2)
        if self._tail_k is not None:
            k_tok = mx.concatenate([self._tail_k, k_tok], axis=0)
            v_tok = mx.concatenate([self._tail_v, v_tok], axis=0)

        total = int(k_tok.shape[0])
        n_new = total // self.tokens_per_page
        rem = total % self.tokens_per_page

        if n_new > 0:
            n_flush = n_new * self.tokens_per_page
            start_pid = self.n_complete_pages
            raw, scales = self._pack_pages(k_tok[:n_flush], v_tok[:n_flush], n_new)
            if scales is not None:
                self._ensure_scale_cap(start_pid + n_new)
                self._page_scales[start_pid : start_pid + n_new] = scales
            pids = np.arange(start_pid, start_pid + n_new, dtype=np.uint32)
            self.engine.put_pages(self.layer_slot, pids, raw)
            self.n_complete_pages += n_new

        if rem > 0:
            self._tail_k = mx.contiguous(k_tok[-rem:])
            self._tail_v = mx.contiguous(v_tok[-rem:])
        else:
            self._tail_k = None
            self._tail_v = None

        self.offset += int(keys.shape[2])
        self.quest.append_keys(keys)

    def trim(self, n: int) -> int:
        drop = min(max(0, n), self.offset)
        if drop == 0:
            return 0
        new_offset = self.offset - drop
        new_complete = new_offset // self.tokens_per_page
        new_rem = new_offset % self.tokens_per_page
        if new_rem == 0:
            self._tail_k = None
            self._tail_v = None
        elif new_complete == self.n_complete_pages and self._tail_k is not None:
            self._tail_k = mx.contiguous(self._tail_k[:new_rem])
            self._tail_v = mx.contiguous(self._tail_v[:new_rem])
        else:
            k_p, v_p = self._gather_pages(np.array([new_complete], dtype=np.uint32))
            self._tail_k = mx.contiguous(k_p[0, :, :new_rem, :].transpose(1, 0, 2))
            self._tail_v = mx.contiguous(v_p[0, :, :new_rem, :].transpose(1, 0, 2))
        self.n_complete_pages = new_complete
        self.offset = new_offset
        self.quest.truncate(new_offset)
        return drop

    def update_and_fetch(self, keys: mx.array, values: mx.array) -> tuple[mx.array, mx.array]:
        """Standard mlx-lm KVCache API.

        - Prefill (S > 1) or short context (offset <= token_budget): returns full dense KV.
        - Decode (S == 1) past token_budget with pending query: returns sparse Quest-selected KV.
        """
        S = int(keys.shape[2])
        self._append(keys, values)
        q = self._pending_query
        self._pending_query = None

        # Sparse Quest path on S == 1 decode when over budget and query is available
        if S == 1 and q is not None and self.offset > self.quest.token_budget:
            sel = self.quest.select_pages(q, self.offset)
            if sel is not None:
                tok, valid = sel
                mx.eval(tok, valid)
                tok_np = np.array(tok[0, 0], dtype=np.int32)
                val_np = np.array(valid[0, 0], dtype=bool)
                valid_toks = tok_np[val_np]
                pids = np.unique(valid_toks // self.tokens_per_page).astype(np.uint32)
                complete_pids = pids[pids < self.n_complete_pages]
                parts_k: list[mx.array] = []
                parts_v: list[mx.array] = []
                if complete_pids.size > 0:
                    k_p, v_p = self._gather_pages(complete_pids)
                    parts_k.append(k_p)
                    parts_v.append(v_p)
                if self._tail_k is not None and self._tail_v is not None:
                    parts_k.append(self._tail_k.transpose(1, 0, 2)[None])
                    parts_v.append(self._tail_v.transpose(1, 0, 2)[None])
                k_out = parts_k[0] if len(parts_k) == 1 else mx.concatenate(parts_k, axis=2)
                v_out = parts_v[0] if len(parts_v) == 1 else mx.concatenate(parts_v, axis=2)
                return k_out, v_out

        # Exact dense gather (all complete pages + tail)
        parts_k = []
        parts_v = []
        if self.n_complete_pages > 0:
            k_p, v_p = self._gather_pages(np.arange(self.n_complete_pages, dtype=np.uint32))
            parts_k.append(k_p)
            parts_v.append(v_p)
        if self._tail_k is not None and self._tail_v is not None:
            parts_k.append(self._tail_k.transpose(1, 0, 2)[None])
            parts_v.append(self._tail_v.transpose(1, 0, 2)[None])
        k_all = parts_k[0] if len(parts_k) == 1 else mx.concatenate(parts_k, axis=2)
        v_all = parts_v[0] if len(parts_v) == 1 else mx.concatenate(parts_v, axis=2)
        return k_all, v_all


def make_ssd_prompt_cache(
    model: Any,
    kv_store_path: str | Path,
    cache_capacity_mb: int = 512,
    kv_dtype: str = "fp8",
    token_budget: int = 2048,
    sbox_pages: int = 16,
    refresh_interval: int = 16,
    io_threads: int = 8,
    encrypt_pages: bool = False,
) -> tuple[list[GenericSSDKVCache], MFlashIOEngine]:
    """Create a model-agnostic NVMe-paged KV cache list for any standard mlx-lm GQA/MHA model."""
    layers = model.layers
    n_layers = len(layers)
    attn0 = layers[0].self_attn
    n_kv_heads = int(getattr(attn0, "n_kv_heads", getattr(attn0, "num_key_value_heads", 8)))
    head_dim = int(getattr(attn0, "head_dim", 128))
    use_bf16 = kv_dtype == "bf16"
    elem_bytes = 2 if use_bf16 else 1
    raw_pb = TOKENS_PER_PAGE * 2 * n_kv_heads * head_dim * elem_bytes
    page_bytes = _align_up_4k(raw_pb)
    cap_pages = max(64, (cache_capacity_mb * 1024 * 1024) // page_bytes)

    engine = MFlashIOEngine(
        kv_store_path=kv_store_path,
        num_kv_layers=n_layers,
        page_bytes=page_bytes,
        cache_capacity_pages=cap_pages,
        io_threads=io_threads,
        use_metal_shared=True,
        encrypt_pages=encrypt_pages,
    )
    caches = [
        GenericSSDKVCache(
            engine=engine,
            layer_slot=i,
            n_kv_heads=n_kv_heads,
            head_dim=head_dim,
            use_bf16_pages=use_bf16,
            token_budget=token_budget,
            sbox_pages=sbox_pages,
            refresh_interval=refresh_interval,
        )
        for i in range(n_layers)
    ]
    return caches, engine
