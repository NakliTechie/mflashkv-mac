"""PLE / Engram n-gram SSD streamer.

Reads all 16 hashed n-gram heads in ONE parallel high-priority async pread batch
via MFlashIOEngine, saving ~11.5 GB of RAM on Qwen4-35B-A3B with bit-exact parity.

v0.2 optimizations:
- Token-entry async prefetch (`prefetch(ids, cache)`) overlapped with embed + layer 0.
- Zero-allocation single-batch `S == 1` decode path: reads all 16 heads into one
  contiguous pre-allocated buffer and runs ONE batched `mx.dequantize` call.
"""

from __future__ import annotations

from collections import OrderedDict
from typing import Any

import mlx.core as mx
import mlx.nn as nn
import numpy as np

from mflashkv.io_engine import MFlashIOEngine
from mflashkv.safetensors_index import SafetensorsShardIndex, TensorSliceInfo, raw_bytes_to_mlx


class SSDNGramEmbedding(nn.Module):
    """Drop-in SSD-backed replacement for mlx_lm qwen4_exp NGramEmbedding.

    Includes an optional bounded Zipfian Hot-Row LRU cache (`hot_cache_mb`,
    default 64 MB across all heads) inspired by klab's tiered-NVMe Engram store.
    Frequent n-grams hit RAM in nanoseconds with zero NVMe pread syscalls while
    staying 100% bit-exact.
    """

    def __init__(
        self,
        orig_ngram: Any,
        shard_index: SafetensorsShardIndex,
        engine: MFlashIOEngine,
        layer_idx: int = 1,
        group_size: int = 64,
        bits: int = 4,
        hot_cache_mb: float = 64.0,
    ) -> None:
        super().__init__()
        self.ngram_size = orig_ngram.ngram_size
        self.heads_per_ngram = orig_ngram.heads_per_ngram
        self.ngram_heads = orig_ngram.ngram_heads
        self.eos_token_id = orig_ngram.eos_token_id
        self.head_vocab_sizes = orig_ngram.head_vocab_sizes
        self._mults = orig_ngram._mults
        self._sizes = orig_ngram._sizes
        self._offsets = orig_ngram._offsets
        self._ngram_tokens = orig_ngram._ngram_tokens

        self.shard_index = shard_index
        self.engine = engine
        self.group_size = group_size
        self.bits = bits
        self.hot_cache_mb = float(max(0.0, hot_cache_mb))

        prefix = f"model.layers.{layer_idx}.ple.ple_embedding.ngram_embedding"
        self.head_infos: list[tuple[TensorSliceInfo, TensorSliceInfo | None, TensorSliceInfo | None]] = []
        for h in range(self.ngram_heads):
            w_info = shard_index.get(f"{prefix}.{h}.weight")
            s_key = f"{prefix}.{h}.scales"
            b_key = f"{prefix}.{h}.biases"
            s_info = shard_index.get(s_key) if shard_index.has(s_key) else None
            b_info = shard_index.get(b_key) if shard_index.has(b_key) else None
            self.head_infos.append((w_info, s_info, b_info))

        # Bounded per-head Zipfian Hot-Row LRU cache
        bytes_per_row_all_heads = sum(
            wi.row_bytes + (si.row_bytes if si is not None else 0) + (bi.row_bytes if bi is not None else 0)
            for wi, si, bi in self.head_infos
        )
        if self.hot_cache_mb > 0.0 and bytes_per_row_all_heads > 0:
            self._max_rows_per_head = max(
                1, int((self.hot_cache_mb * 1024.0 * 1024.0) // bytes_per_row_all_heads)
            )
        else:
            self._max_rows_per_head = 0
        self._hot_caches: list[OrderedDict[int, tuple[bytes, bytes | None, bytes | None]]] = [
            OrderedDict() for _ in range(self.ngram_heads)
        ]
        self._hot_hits = 0
        self._hot_misses = 0

        # Check if all heads share identical row layout for zero-alloc batched S == 1 decode
        w0, s0, b0 = self.head_infos[0]
        self._uniform_heads = all(
            wi.row_bytes == w0.row_bytes
            and wi.dtype == w0.dtype
            and wi.shape[1:] == w0.shape[1:]
            and (si is None) == (s0 is None)
            and (si is None or (si.row_bytes == s0.row_bytes and si.dtype == s0.dtype and si.shape[1:] == s0.shape[1:]))
            and (bi is None) == (b0 is None)
            and (bi is None or (bi.row_bytes == b0.row_bytes and bi.dtype == b0.dtype and bi.shape[1:] == b0.shape[1:]))
            for wi, si, bi in self.head_infos
        )
        if self._uniform_heads:
            H = self.ngram_heads
            self._s1_w_buf = np.empty((H, w0.row_bytes), dtype=np.uint8)
            self._s1_s_buf = np.empty((H, s0.row_bytes), dtype=np.uint8) if s0 is not None else None
            self._s1_b_buf = np.empty((H, b0.row_bytes), dtype=np.uint8) if b0 is not None else None
        else:
            self._s1_w_buf = None
            self._s1_s_buf = None
            self._s1_b_buf = None

        self._pending: dict[str, Any] | None = None

    def _compute_rows(self, ids: mx.array, cache: Any | None) -> tuple[np.ndarray, int, int]:
        from mlx_lm.models.qwen4_exp.layers import _keep_last

        n, eos = self.ngram_size, self.eos_token_id
        if cache is not None and cache[3] is not None:
            prev = cache[3] ^ eos
        else:
            prev = mx.full((ids.shape[0], n - 1), eos, ids.dtype)
        history = mx.concatenate([prev, ids], axis=1)
        if cache is not None:
            cache[3] = _keep_last(history, n=n - 1, lengths=cache.lengths) ^ eos

        tokens = self._ngram_tokens(history.astype(mx.int64))
        mixed = tokens[0] * self._mults[0]
        rows_list = []
        for s in range(1, n):
            mixed = mx.bitwise_xor(mixed, tokens[s] * self._mults[s])
            lo = (s - 1) * self.heads_per_ngram
            rows_list.append(mixed[..., None] % self._sizes[lo : lo + self.heads_per_ngram])
        rows = mx.concatenate(rows_list, axis=-1)
        mx.eval(rows)

        B, S, H = rows.shape
        rows_np = np.array(rows, dtype=np.int64).reshape(B * S, H)
        return rows_np, B, S

    def _hot_put(self, h: int, row_idx: int, w_b: bytes, s_b: bytes | None, b_b: bytes | None) -> None:
        if self._max_rows_per_head <= 0:
            return
        cache = self._hot_caches[h]
        cache[row_idx] = (w_b, s_b, b_b)
        cache.move_to_end(row_idx)
        while len(cache) > self._max_rows_per_head:
            cache.popitem(last=False)

    def hot_cache_stats(self) -> dict[str, Any]:
        total = self._hot_hits + self._hot_misses
        return {
            "hits": self._hot_hits,
            "misses": self._hot_misses,
            "hit_rate": round(self._hot_hits / total, 4) if total > 0 else 0.0,
            "entries": sum(len(c) for c in self._hot_caches),
            "capacity_rows_per_head": self._max_rows_per_head,
            "hot_cache_mb": self.hot_cache_mb,
        }

    def _submit_reads(self, rows_np: np.ndarray, B: int, S: int) -> dict[str, Any]:
        H = self.ngram_heads
        reads_by_fd: dict[int, tuple[list[int], list[int], list[np.ndarray]]] = {}

        # Fast path: single-token decode (B == 1, S == 1) with uniform head layout
        if B == 1 and S == 1 and self._uniform_heads and self._s1_w_buf is not None:
            r0 = rows_np[0].tolist()
            s1_misses: list[tuple[int, int]] = []
            for h in range(H):
                row_idx = int(r0[h])
                cache = self._hot_caches[h]
                cached = cache.get(row_idx) if self._max_rows_per_head > 0 else None
                if cached is not None:
                    cache.move_to_end(row_idx)
                    w_b, s_b, b_b = cached
                    self._s1_w_buf[h] = np.frombuffer(w_b, dtype=np.uint8)
                    if s_b is not None and self._s1_s_buf is not None:
                        self._s1_s_buf[h] = np.frombuffer(s_b, dtype=np.uint8)
                    if b_b is not None and self._s1_b_buf is not None:
                        self._s1_b_buf[h] = np.frombuffer(b_b, dtype=np.uint8)
                    self._hot_hits += 1
                    continue

                self._hot_misses += 1
                s1_misses.append((h, row_idx))
                w_info, s_info, b_info = self.head_infos[h]
                offs, szs, dsts = reads_by_fd.setdefault(w_info.fd, ([], [], []))
                offs.append(w_info.data_offset + row_idx * w_info.row_bytes)
                szs.append(w_info.row_bytes)
                dsts.append(self._s1_w_buf[h])
                if s_info is not None and self._s1_s_buf is not None:
                    offs_s, szs_s, dsts_s = reads_by_fd.setdefault(s_info.fd, ([], [], []))
                    offs_s.append(s_info.data_offset + row_idx * s_info.row_bytes)
                    szs_s.append(s_info.row_bytes)
                    dsts_s.append(self._s1_s_buf[h])
                if b_info is not None and self._s1_b_buf is not None:
                    offs_b, szs_b, dsts_b = reads_by_fd.setdefault(b_info.fd, ([], [], []))
                    offs_b.append(b_info.data_offset + row_idx * b_info.row_bytes)
                    szs_b.append(b_info.row_bytes)
                    dsts_b.append(self._s1_b_buf[h])

            tickets = [
                self.engine.read_file_async(
                    fd,
                    np.array(offs, dtype=np.uint64),
                    np.array(szs, dtype=np.uint64),
                    dsts,
                    priority=1,
                )
                for fd, (offs, szs, dsts) in reads_by_fd.items()
            ]
            return {"mode": "s1_fast", "tickets": tickets, "B": B, "S": S, "s1_misses": s1_misses}

        # General multi-token path (prefill chunks)
        head_plan: list[
            tuple[
                int,
                np.ndarray,
                list[np.ndarray],
                list[np.ndarray] | None,
                list[np.ndarray] | None,
                list[tuple[int, int]],
            ]
        ] = []

        for h in range(H):
            w_info, s_info, b_info = self.head_infos[h]
            unique_rows, inverse = np.unique(rows_np[:, h], return_inverse=True)
            cache = self._hot_caches[h]
            w_bufs: list[np.ndarray] = []
            s_bufs: list[np.ndarray] | None = [] if s_info is not None else None
            b_bufs: list[np.ndarray] | None = [] if b_info is not None else None
            miss_positions: list[tuple[int, int]] = []  # (pos_in_unique, row_idx)

            for pos, r_raw in enumerate(unique_rows.tolist()):
                r = int(r_raw)
                cached = cache.get(r) if self._max_rows_per_head > 0 else None
                if cached is not None:
                    cache.move_to_end(r)
                    w_b, s_b, b_b = cached
                    w_bufs.append(np.frombuffer(w_b, dtype=np.uint8))
                    if s_bufs is not None and s_b is not None:
                        s_bufs.append(np.frombuffer(s_b, dtype=np.uint8))
                    if b_bufs is not None and b_b is not None:
                        b_bufs.append(np.frombuffer(b_b, dtype=np.uint8))
                    self._hot_hits += 1
                    continue

                self._hot_misses += 1
                miss_positions.append((pos, r))
                wb = np.empty(w_info.row_bytes, dtype=np.uint8)
                w_bufs.append(wb)
                offs, szs, dsts = reads_by_fd.setdefault(w_info.fd, ([], [], []))
                offs.append(w_info.data_offset + r * w_info.row_bytes)
                szs.append(w_info.row_bytes)
                dsts.append(wb)
                if s_info is not None and s_bufs is not None:
                    sb = np.empty(s_info.row_bytes, dtype=np.uint8)
                    s_bufs.append(sb)
                    offs_s, szs_s, dsts_s = reads_by_fd.setdefault(s_info.fd, ([], [], []))
                    offs_s.append(s_info.data_offset + r * s_info.row_bytes)
                    szs_s.append(s_info.row_bytes)
                    dsts_s.append(sb)
                if b_info is not None and b_bufs is not None:
                    bb = np.empty(b_info.row_bytes, dtype=np.uint8)
                    b_bufs.append(bb)
                    offs_b, szs_b, dsts_b = reads_by_fd.setdefault(b_info.fd, ([], [], []))
                    offs_b.append(b_info.data_offset + r * b_info.row_bytes)
                    szs_b.append(b_info.row_bytes)
                    dsts_b.append(bb)

            head_plan.append((int(unique_rows.size), inverse, w_bufs, s_bufs, b_bufs, miss_positions))

        tickets = [
            self.engine.read_file_async(
                fd,
                np.array(offs, dtype=np.uint64),
                np.array(szs, dtype=np.uint64),
                dsts,
                priority=1,
            )
            for fd, (offs, szs, dsts) in reads_by_fd.items()
        ]
        return {"mode": "general", "tickets": tickets, "B": B, "S": S, "head_plan": head_plan}

    def _finish_reads(self, pending: dict[str, Any]) -> mx.array:
        for t in pending["tickets"]:
            self.engine.wait(t)

        B = pending["B"]
        S = pending["S"]
        if pending["mode"] == "s1_fast":
            if self._max_rows_per_head > 0:
                for h, row_idx in pending.get("s1_misses", ()):
                    self._hot_put(
                        h,
                        row_idx,
                        self._s1_w_buf[h].tobytes(),
                        self._s1_s_buf[h].tobytes() if self._s1_s_buf is not None else None,
                        self._s1_b_buf[h].tobytes() if self._s1_b_buf is not None else None,
                    )
            H = self.ngram_heads
            w0, s0, b0 = self.head_infos[0]
            w_arr = raw_bytes_to_mlx(self._s1_w_buf.reshape(-1), w0.dtype, (H, *w0.shape[1:]))
            if s0 is not None and b0 is not None and self._s1_s_buf is not None and self._s1_b_buf is not None:
                s_arr = raw_bytes_to_mlx(self._s1_s_buf.reshape(-1), s0.dtype, (H, *s0.shape[1:]))
                b_arr = raw_bytes_to_mlx(self._s1_b_buf.reshape(-1), b0.dtype, (H, *b0.shape[1:]))
                deq = mx.dequantize(w_arr, s_arr, b_arr, group_size=self.group_size, bits=self.bits)
            else:
                deq = w_arr
            return deq.reshape(1, 1, -1)

        head_outs: list[mx.array] = []
        for h, (n_uniq, inverse, w_bufs, s_bufs, b_bufs, miss_positions) in enumerate(pending["head_plan"]):
            if self._max_rows_per_head > 0:
                for pos, row_idx in miss_positions:
                    self._hot_put(
                        h,
                        row_idx,
                        w_bufs[pos].tobytes(),
                        s_bufs[pos].tobytes() if s_bufs is not None else None,
                        b_bufs[pos].tobytes() if b_bufs is not None else None,
                    )
            w_info, s_info, b_info = self.head_infos[h]
            w_arr = raw_bytes_to_mlx(np.concatenate(w_bufs), w_info.dtype, (n_uniq, *w_info.shape[1:]))
            if s_info is not None and b_info is not None and s_bufs is not None and b_bufs is not None:
                s_arr = raw_bytes_to_mlx(np.concatenate(s_bufs), s_info.dtype, (n_uniq, *s_info.shape[1:]))
                b_arr = raw_bytes_to_mlx(np.concatenate(b_bufs), b_info.dtype, (n_uniq, *b_info.shape[1:]))
                deq = mx.dequantize(w_arr, s_arr, b_arr, group_size=self.group_size, bits=self.bits)
            else:
                deq = w_arr
            gathered = mx.take(deq, mx.array(inverse, dtype=mx.int32), axis=0)
            head_outs.append(gathered.reshape(B, S, -1))
        return mx.concatenate(head_outs, axis=-1)

    def prefetch(self, ids: mx.array, cache: Any | None = None) -> None:
        """Issue async 16-head PLE pread at token entry (overlaps with embed + layer 0)."""
        if self._pending is not None:
            for t in self._pending["tickets"]:
                self.engine.wait(t)
            self._pending = None
        rows_np, B, S = self._compute_rows(ids, cache)
        self._pending = self._submit_reads(rows_np, B, S)

    def __call__(self, ids: mx.array, cache: Any | None = None) -> mx.array:
        if self._pending is not None:
            pending = self._pending
            self._pending = None
            return self._finish_reads(pending)
        rows_np, B, S = self._compute_rows(ids, cache)
        pending = self._submit_reads(rows_np, B, S)
        return self._finish_reads(pending)
