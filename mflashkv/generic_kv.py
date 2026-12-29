"""Model-agnostic NVMe-paged KVCache adapter for standard mlx-lm GQA/MHA models.

v0.4.0 upgrades:
  - Uses native C++20 `libmlx` ops (`gather_pages_kv`, `put_pages_kv`, `gather_decode_kv`)
    for zero-copy, zero-NumPy-overhead page packing, FP8 quantization, and decode gather.
  - Supports `use_cpp_ops=False` toggle for clean v0.3 vs. v0.4 A/B benchmarking.
  - Supports `export_state()` / `restore_state()` for <100 ms cold-restart disk session resume.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import mlx.core as mx
import numpy as np
from mlx_lm.models.cache import create_attention_mask

from mflashkv.io_engine import MFlashIOEngine
from mflashkv.kv_cache import FP8_E4M3_MAX, TOKENS_PER_PAGE, align_up_4k as _align_up_4k, grow_scale_buffer
from mflashkv.quest_indexer import QuestPageIndexer

try:
    from mflashkv import _cpp_ops as _CPP_OPS
except ImportError:
    _CPP_OPS = None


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
        use_cpp_ops: bool = True,
        use_bc5_tmu: bool = False,
    ) -> None:
        self.engine = engine
        self.layer_slot = layer_slot
        self.n_kv_heads = n_kv_heads
        self.head_dim = head_dim
        self.tokens_per_page = tokens_per_page
        self.use_bc5_tmu = bool(use_bc5_tmu)
        self.use_bf16_pages = bool(use_bf16_pages) and not self.use_bc5_tmu
        self.dtype = dtype
        self.use_cpp_ops = bool(use_cpp_ops and _CPP_OPS is not None)

        if self.use_bc5_tmu:
            if tokens_per_page != 4 or (head_dim % 4) != 0:
                raise ValueError("BC5 TMU mode requires tokens_per_page==4 and head_dim % 4 == 0.")
            # 16 bytes per 4x4 K/V block = 4 bits/val (exact 2x smaller than FP8, 4x vs BF16)
            self.raw_page_bytes = 4 * n_kv_heads * head_dim
        else:
            elem_bytes = 2 if self.use_bf16_pages else 1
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
        self._retired_scales: list[np.ndarray] = []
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
        self._page_scales, self._scale_cap = grow_scale_buffer(
            self._page_scales, self._retired_scales, self.n_complete_pages, needed
        )

    def _pack_pages(self, k_flush: mx.array, v_flush: mx.array, n_pages: int) -> tuple[np.ndarray, np.ndarray | None]:
        """Python fallback pack [n_pages * r, n_kv_heads, head_dim] K/V into [n_pages, engine.page_bytes]."""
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
        if self.use_bc5_tmu:
            k_u16, v_u16 = self.engine.bc5_tmu_unpack_kv(
                raw_padded, self._page_scales[pids], n_pages, self.n_kv_heads, self.head_dim
            )
            k = mx.array(k_u16).view(mx.bfloat16)[None]
            v = mx.array(v_u16).view(mx.bfloat16)[None]
            if self.dtype != mx.bfloat16:
                k = k.astype(self.dtype)
                v = v.astype(self.dtype)
            return k, v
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
        if not self.use_bc5_tmu and self.use_cpp_ops and _CPP_OPS is not None:
            pids_mx = mx.array(pids, dtype=mx.uint32)
            k_p, v_p = _CPP_OPS.gather_pages_kv(
                self.engine.handle_ptr,
                self.layer_slot,
                pids_mx,
                self.use_bf16_pages,
                int(self._page_scales.ctypes.data),
                self.n_kv_heads,
                self.head_dim,
                self.tokens_per_page,
                self.engine.page_bytes,
                max(1, self.engine.cache_capacity_pages),
            )
            if self.dtype != mx.bfloat16:
                k_p = k_p.astype(self.dtype)
                v_p = v_p.astype(self.dtype)
            return k_p, v_p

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
            if self.use_bc5_tmu:
                kf = k_tok[:n_flush].astype(mx.bfloat16).view(mx.uint16)
                vf = v_tok[:n_flush].astype(mx.bfloat16).view(mx.uint16)
                mx.eval(kf, vf)
                raw, scales = self.engine.bc5_pack_kv(
                    np.array(kf, dtype=np.uint16, copy=False),
                    np.array(vf, dtype=np.uint16, copy=False),
                    n_new,
                    self.n_kv_heads,
                    self.head_dim,
                )
                self._ensure_scale_cap(start_pid + n_new)
                self._page_scales[start_pid : start_pid + n_new] = scales
                pids = np.arange(start_pid, start_pid + n_new, dtype=np.uint32)
                self.engine.put_pages(self.layer_slot, pids, raw)
            elif self.use_cpp_ops and _CPP_OPS is not None:
                scales_mx = _CPP_OPS.put_pages_kv(
                    self.engine.handle_ptr,
                    self.layer_slot,
                    k_tok[:n_flush],
                    v_tok[:n_flush],
                    start_pid,
                    self.tokens_per_page,
                    self.engine.page_bytes,
                    self.use_bf16_pages,
                )
                if not self.use_bf16_pages:
                    self._ensure_scale_cap(start_pid + n_new)
                    self._page_scales[start_pid : start_pid + n_new] = np.array(
                        scales_mx, dtype=np.float32, copy=False
                    )
            else:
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
        self.quest.truncate(new_offset, new_tail_k=self._tail_k)
        return drop

    def export_state(self) -> dict[str, Any]:
        """Export lightweight per-layer metadata (scales, tail, Quest L1/L2) for cold-restart."""
        state: dict[str, Any] = {
            "offset": self.offset,
            "n_complete_pages": self.n_complete_pages,
            "scales": self._page_scales[: self.n_complete_pages].copy(),
            "quest": self.quest.export_state(),
        }
        if self._tail_k is not None and self._tail_v is not None:
            tk = self._tail_k.astype(mx.float32)
            tv = self._tail_v.astype(mx.float32)
            mx.eval(tk, tv)
            state["tail_k"] = np.array(tk, dtype=np.float32)
            state["tail_v"] = np.array(tv, dtype=np.float32)
        return state

    def restore_state(self, state: dict[str, Any]) -> None:
        """Restore per-layer metadata after reopening the NVMe KV backing store."""
        scales = state["scales"]
        self.n_complete_pages = 0
        if scales.shape[0] > 0:
            self._ensure_scale_cap(scales.shape[0])
            self._page_scales[: scales.shape[0]] = scales
        self.offset = int(state["offset"])
        self.n_complete_pages = int(state["n_complete_pages"])
        if "tail_k" in state and state["tail_k"] is not None:
            self._tail_k = mx.array(state["tail_k"]).astype(self.dtype)
            self._tail_v = mx.array(state["tail_v"]).astype(self.dtype)
        else:
            self._tail_k = None
            self._tail_v = None
        if "quest" in state and state["quest"] is not None:
            self.quest.restore_state(state["quest"])
        else:
            self.quest.offset = self.offset
            self.quest.n_pages = self.n_complete_pages

    def update_and_fetch(self, keys: mx.array, values: mx.array) -> tuple[mx.array, mx.array]:
        """Standard mlx-lm KVCache API.

        - Prefill (S > 1) or short context (offset <= token_budget): returns full dense KV.
        - Decode (S == 1) past token_budget with pending query: returns sparse Quest-selected KV
          via zero-sync C++ `gather_decode_kv` when available.
        """
        S = int(keys.shape[2])
        self._append(keys, values)
        q = self._pending_query
        self._pending_query = None

        # Sparse Quest path on S == 1 decode when over budget and query is available.
        # Compacts valid complete page IDs and uses parallel NEON C++ gather_pages_kv
        # (zero ghost tokens, exact parity with Python fallback).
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


def attach_quest_hooks(model: Any, caches: list[GenericSSDKVCache]) -> None:
    """Attach lightweight non-invasive post-RoPE query hooks to mlx-lm self_attn layers.

    On S == 1 decode past `token_budget`, captures post-RoPE `queries` (1st rope call)
    and passes it to `cache.set_query(q)` so `GenericSSDKVCache` runs sparse Quest decode
    automatically on Llama, Qwen3, Gemma, Mistral, and Phi models.
    """
    for layer, cache in zip(model.layers, caches):
        attn = getattr(layer, "self_attn", None)
        if attn is None or not hasattr(attn, "rope"):
            continue
        orig_rope = getattr(attn, "_mflashkv_orig_rope", attn.rope)
        attn._mflashkv_orig_rope = orig_rope

        def _make_hook(rope_fn: Any, c: GenericSSDKVCache):
            def _hook(x: mx.array, *args: Any, **kwargs: Any) -> mx.array:
                out = rope_fn(x, *args, **kwargs)
                if (
                    out.ndim == 4
                    and out.shape[2] == 1
                    and c._pending_query is None
                    and c.offset >= c.quest.token_budget
                ):
                    c.set_query(out)
                return out

            return _hook

        attn.rope = _make_hook(orig_rope, cache)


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
    use_cpp_ops: bool = True,
    open_existing: bool = False,
    enable_quest_hooks: bool = True,
    writeback: bool = False,
) -> tuple[list[GenericSSDKVCache], MFlashIOEngine]:
    """Create a model-agnostic NVMe-paged KV cache list for any standard mlx-lm GQA/MHA model."""
    if kv_dtype in ("phase2", "phase1.5"):
        from mflashkv.phase_attn import make_phase_attn_cache

        engine = MFlashIOEngine(
            kv_store_path=kv_store_path,
            num_kv_layers=1,
            page_bytes=4096,
            cache_capacity_pages=16,
            io_threads=1,
            use_metal_shared=False,
            writeback=True,
        )
        return make_phase_attn_cache(model, preset=kv_dtype), engine

    layers = model.layers
    n_layers = len(layers)
    attn0 = layers[0].self_attn
    n_kv_heads = int(getattr(attn0, "n_kv_heads", getattr(attn0, "num_key_value_heads", 8)))
    head_dim = int(getattr(attn0, "head_dim", 128))
    use_bc5 = kv_dtype == "bc5"
    use_bf16 = kv_dtype == "bf16"
    if use_bc5:
        raw_pb = 4 * n_kv_heads * head_dim
    else:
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
        open_existing=open_existing,
        writeback=writeback,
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
            use_cpp_ops=use_cpp_ops,
            use_bc5_tmu=use_bc5,
        )
        for i in range(n_layers)
    ]
    if enable_quest_hooks:
        attach_quest_hooks(model, caches)
    return caches, engine


class BatchedSSDKVCache:
    """Drop-in B-stream wrapper over B per-session GenericSSDKVCache instances.

    Allows unmodified mlx-lm models to decode B concurrent sessions in a single
    batched forward pass (amortizing 100% of dense weight reads across all B streams)
    while each stream maintains its own NVMe-backed KV cache.
    """

    def __init__(self, stream_caches: list[GenericSSDKVCache]) -> None:
        if not stream_caches:
            raise ValueError("BatchedSSDKVCache requires at least 1 stream cache.")
        self.caches = stream_caches
        self.batch_size = len(stream_caches)

    @property
    def offset(self) -> mx.array:
        return mx.array([c.offset for c in self.caches], dtype=mx.int32)

    def make_mask(self, N: int = 1, return_array: bool = False, **kwargs: Any) -> Any:
        # Left-pad mask when streams have unequal offsets; None when equal and N == 1
        offs = [c.offset for c in self.caches]
        max_off = max(offs)
        if N == 1 and all(o == max_off for o in offs):
            return None
        total = max_off + N
        if N == 1:
            pos = mx.arange(total)[None, :]
            lens = mx.array([o + 1 for o in offs])[:, None]
            return (pos < lens)[:, None, None, :]
        return create_attention_mask(N=N, offset=max_off, **kwargs)

    def update_and_fetch(self, keys: mx.array, values: mx.array) -> tuple[mx.array, mx.array]:
        # keys, values: [B, n_kv_heads, S, head_dim]
        ks, vs = [], []
        max_t = 0
        for b, c in enumerate(self.caches):
            kb, vb = c.update_and_fetch(keys[b : b + 1], values[b : b + 1])
            ks.append(kb)
            vs.append(vb)
            t_b = int(kb.shape[2])
            if t_b > max_t:
                max_t = t_b
        padded_k, padded_v = [], []
        for kb, vb in zip(ks, vs):
            pad = max_t - int(kb.shape[2])
            if pad > 0:
                kb = mx.pad(kb, [(0, 0), (0, 0), (0, pad), (0, 0)])
                vb = mx.pad(vb, [(0, 0), (0, 0), (0, pad), (0, 0)])
            padded_k.append(kb)
            padded_v.append(vb)
        return mx.concatenate(padded_k, axis=0), mx.concatenate(padded_v, axis=0)
