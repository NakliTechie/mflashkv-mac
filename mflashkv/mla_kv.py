"""v0.4.0: Compressed-Latent MLA NVMe-paged KV cache adapter (DeepSeek-V2/V3, Kimi-K2).

Multi-head Latent Attention (MLA) stores a single compressed latent vector per token
(`c_kv` of dim `kv_lora_rank` concatenated with `k_pe` of dim `qk_rope_head_dim`,
e.g. `512 + 64 = 576` dims) instead of separate K/V head tensors.

`MLASSDKVCache` implements the `mlx-lm` cache interface:
  - `update_and_fetch(keys, values)` where `keys` has shape `[1, 1, S, latent_dim]`
    (and `values` may be an empty array or `None` / passthrough).
  - Packs `tokens_per_page` latents into 4 KiB-aligned BF16 or per-page scaled FP8 pages
    via native C++20 `put_mla_pages` / `gather_mla_pages` (with Python fallback).
  - Supports `trim(n)` and cold-restart `export_state()` / `restore_state()`.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import mlx.core as mx
import numpy as np
from mlx_lm.models.cache import create_attention_mask

from mflashkv.io_engine import MFlashIOEngine
from mflashkv.kv_cache import FP8_E4M3_MAX, TOKENS_PER_PAGE

try:
    from mflashkv import _cpp_ops as _CPP_OPS
except ImportError:
    _CPP_OPS = None


def _align_up_4k(n: int) -> int:
    return ((n + 4095) // 4096) * 4096


class MLASSDKVCache:
    """NVMe-paged compressed-latent KV cache for DeepSeek-V2/V3 and Kimi-K2 MLA models."""

    def __init__(
        self,
        engine: MFlashIOEngine,
        layer_slot: int,
        latent_dim: int = 576,
        tokens_per_page: int = TOKENS_PER_PAGE,
        use_bf16_pages: bool = False,
        dtype: mx.Dtype = mx.bfloat16,
        use_cpp_ops: bool = True,
    ) -> None:
        self.engine = engine
        self.layer_slot = layer_slot
        self.latent_dim = latent_dim
        self.tokens_per_page = tokens_per_page
        self.use_bf16_pages = use_bf16_pages
        self.dtype = dtype
        self.use_cpp_ops = bool(use_cpp_ops and _CPP_OPS is not None)

        elem_bytes = 2 if use_bf16_pages else 1
        self.raw_page_bytes = tokens_per_page * latent_dim * elem_bytes
        if self.raw_page_bytes > engine.page_bytes:
            raise ValueError(
                f"MLA raw_page_bytes ({self.raw_page_bytes}) > engine.page_bytes ({engine.page_bytes})"
            )

        self.offset: int = 0
        self.n_complete_pages: int = 0
        self._tail: mx.array | None = None  # [rem, latent_dim]
        self._scale_cap: int = 1024
        self._page_scales = np.ones((self._scale_cap,), dtype=np.float32)
        self._retired_scales: list[np.ndarray] = []
        self._gather_scratch = np.empty((256, engine.page_bytes), dtype=np.uint8)

    def is_trimmable(self) -> bool:
        return True

    def size(self) -> int:
        return self.offset

    def empty(self) -> bool:
        return self.offset == 0

    def make_mask(self, *args: Any, **kwargs: Any) -> Any:
        return create_attention_mask(*args, offset=self.offset, **kwargs)

    def _ensure_scale_cap(self, needed: int) -> None:
        if needed <= self._scale_cap:
            return
        new_cap = max(needed, self._scale_cap * 2)
        new_arr = np.ones((new_cap,), dtype=np.float32)
        copy_n = min(self.n_complete_pages, self._scale_cap)
        if copy_n > 0:
            new_arr[:copy_n] = self._page_scales[:copy_n]
        self._retired_scales.append(self._page_scales)
        self._page_scales = new_arr
        self._scale_cap = new_cap

    def _pack_pages_py(self, lat_flush: mx.array, n_pages: int) -> tuple[np.ndarray, np.ndarray | None]:
        pb = self.engine.page_bytes
        if self.use_bf16_pages:
            raw = lat_flush.astype(mx.bfloat16).view(mx.uint8).reshape(n_pages, self.raw_page_bytes)
            mx.eval(raw)
            raw_np = np.array(raw, dtype=np.uint8, copy=False)
            scales_np = None
        else:
            x = lat_flush.astype(mx.float32).reshape(n_pages, self.tokens_per_page * self.latent_dim)
            amax = mx.max(mx.abs(x), axis=1, keepdims=True)
            sc = mx.maximum(amax / FP8_E4M3_MAX, mx.array(1e-6, dtype=mx.float32))
            fp8 = mx.to_fp8(x / sc).reshape(n_pages, self.raw_page_bytes)
            sc_1d = sc.reshape(n_pages)
            mx.eval(fp8, sc_1d)
            raw_np = np.array(fp8, dtype=np.uint8, copy=False)
            scales_np = np.array(sc_1d, dtype=np.float32, copy=False)

        if self.raw_page_bytes == pb:
            return raw_np, scales_np
        padded = np.zeros((n_pages, pb), dtype=np.uint8)
        padded[:, : self.raw_page_bytes] = raw_np
        return padded, scales_np

    def _gather_pages(self, pids: np.ndarray) -> mx.array:
        if self.use_cpp_ops and _CPP_OPS is not None:
            pids_mx = mx.array(pids, dtype=mx.uint32)
            out = _CPP_OPS.gather_mla_pages(
                self.engine.handle_ptr,
                self.layer_slot,
                pids_mx,
                self.use_bf16_pages,
                int(self._page_scales.ctypes.data),
                self.latent_dim,
                self.tokens_per_page,
                self.engine.page_bytes,
                max(1, self.engine.cache_capacity_pages),
            )
            return out.astype(self.dtype) if self.dtype != mx.bfloat16 else out

        chunk = max(1, self.engine.cache_capacity_pages)
        parts: list[mx.array] = []
        for s0 in range(0, int(pids.size), chunk):
            sub = pids[s0 : s0 + chunk]
            cnt = int(sub.size)
            if cnt > self._gather_scratch.shape[0]:
                self._gather_scratch = np.empty((cnt, self.engine.page_bytes), dtype=np.uint8)
            raw_pad = self.engine.gather_copy_sync(self.layer_slot, sub, dst=self._gather_scratch)
            raw = raw_pad[:, : self.raw_page_bytes]
            if self.use_bf16_pages:
                arr = mx.array(raw.reshape(cnt * self.tokens_per_page, self.latent_dim * 2))
                lat = arr.view(mx.bfloat16).astype(self.dtype)
            else:
                arr = mx.array(raw.reshape(cnt, self.tokens_per_page * self.latent_dim))
                sc = mx.array(self._page_scales[sub], dtype=mx.float32)[:, None]
                lat = (mx.from_fp8(arr, dtype=mx.float32) * sc).astype(self.dtype).reshape(
                    cnt * self.tokens_per_page, self.latent_dim
                )
            parts.append(lat[None, None])
        return parts[0] if len(parts) == 1 else mx.concatenate(parts, axis=2)

    def _append(self, latent: mx.array) -> None:
        """Append latent [1, 1, S, latent_dim] (or [1, S, latent_dim])."""
        self.dtype = latent.dtype
        lat_tok = latent.reshape(-1, self.latent_dim)
        if self._tail is not None:
            lat_tok = mx.concatenate([self._tail, lat_tok], axis=0)

        total = int(lat_tok.shape[0])
        n_new = total // self.tokens_per_page
        rem = total % self.tokens_per_page

        if n_new > 0:
            n_flush = n_new * self.tokens_per_page
            start_pid = self.n_complete_pages
            if self.use_cpp_ops and _CPP_OPS is not None:
                sc_mx = _CPP_OPS.put_mla_pages(
                    self.engine.handle_ptr,
                    self.layer_slot,
                    lat_tok[:n_flush],
                    start_pid,
                    self.tokens_per_page,
                    self.engine.page_bytes,
                    self.use_bf16_pages,
                )
                if not self.use_bf16_pages:
                    self._ensure_scale_cap(start_pid + n_new)
                    self._page_scales[start_pid : start_pid + n_new] = np.array(
                        sc_mx, dtype=np.float32, copy=False
                    )
            else:
                raw, scales = self._pack_pages_py(lat_tok[:n_flush], n_new)
                if scales is not None:
                    self._ensure_scale_cap(start_pid + n_new)
                    self._page_scales[start_pid : start_pid + n_new] = scales
                pids = np.arange(start_pid, start_pid + n_new, dtype=np.uint32)
                self.engine.put_pages(self.layer_slot, pids, raw)
            self.n_complete_pages += n_new

        self._tail = mx.contiguous(lat_tok[-rem:]) if rem > 0 else None
        self.offset += int(latent.shape[-2])

    def trim(self, n: int) -> int:
        drop = min(max(0, n), self.offset)
        if drop == 0:
            return 0
        new_offset = self.offset - drop
        new_complete = new_offset // self.tokens_per_page
        new_rem = new_offset % self.tokens_per_page
        if new_rem == 0:
            self._tail = None
        elif new_complete == self.n_complete_pages and self._tail is not None:
            self._tail = mx.contiguous(self._tail[:new_rem])
        else:
            p = self._gather_pages(np.array([new_complete], dtype=np.uint32))
            self._tail = mx.contiguous(p[0, 0, :new_rem, :])
        self.n_complete_pages = new_complete
        self.offset = new_offset
        return drop

    def update_and_fetch(
        self, keys: mx.array, values: mx.array | None = None
    ) -> tuple[mx.array, mx.array | None]:
        """Update compressed-latent cache and fetch full [1, 1, offset, latent_dim]."""
        self._append(keys)
        parts: list[mx.array] = []
        if self.n_complete_pages > 0:
            parts.append(self._gather_pages(np.arange(self.n_complete_pages, dtype=np.uint32)))
        if self._tail is not None:
            parts.append(self._tail[None, None])
        lat_all = parts[0] if len(parts) == 1 else mx.concatenate(parts, axis=2)
        return lat_all, values

    def export_state(self) -> dict[str, Any]:
        state: dict[str, Any] = {
            "offset": self.offset,
            "n_complete_pages": self.n_complete_pages,
            "scales": self._page_scales[: self.n_complete_pages].copy(),
        }
        if self._tail is not None:
            t = self._tail.astype(mx.float32)
            mx.eval(t)
            state["tail"] = np.array(t, dtype=np.float32)
        return state

    def restore_state(self, state: dict[str, Any]) -> None:
        scales = state["scales"]
        self.n_complete_pages = 0
        if scales.shape[0] > 0:
            self._ensure_scale_cap(scales.shape[0])
            self._page_scales[: scales.shape[0]] = scales
        self.offset = int(state["offset"])
        self.n_complete_pages = int(state["n_complete_pages"])
        self._tail = (
            mx.array(state["tail"]).astype(self.dtype)
            if state.get("tail") is not None
            else None
        )


def make_mla_ssd_prompt_cache(
    n_layers: int,
    latent_dim: int,
    kv_store_path: str | Path,
    cache_capacity_mb: int = 512,
    kv_dtype: str = "fp8",
    tokens_per_page: int = TOKENS_PER_PAGE,
    io_threads: int = 8,
    encrypt_pages: bool = False,
    use_cpp_ops: bool = True,
    open_existing: bool = False,
) -> tuple[list[MLASSDKVCache], MFlashIOEngine]:
    """Create a list of NVMe-paged MLA caches for DeepSeek-V2/V3 or Kimi-K2 models."""
    use_bf16 = kv_dtype == "bf16"
    elem_bytes = 2 if use_bf16 else 1
    raw_pb = tokens_per_page * latent_dim * elem_bytes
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
    )
    caches = [
        MLASSDKVCache(
            engine=engine,
            layer_slot=i,
            latent_dim=latent_dim,
            tokens_per_page=tokens_per_page,
            use_bf16_pages=use_bf16,
            use_cpp_ops=use_cpp_ops,
        )
        for i in range(n_layers)
    ]
    return caches, engine
