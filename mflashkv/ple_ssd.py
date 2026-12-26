"""PLE / Engram n-gram SSD streamer.

Reads all 16 hashed n-gram heads in ONE parallel high-priority async pread batch
via MFlashIOEngine, saving ~11.5 GB of RAM on Qwen4-35B-A3B with bit-exact parity.
"""

from __future__ import annotations

from typing import Any

import mlx.core as mx
import mlx.nn as nn
import numpy as np

from mflashkv.io_engine import MFlashIOEngine
from mflashkv.safetensors_index import SafetensorsShardIndex, TensorSliceInfo, raw_bytes_to_mlx


class SSDNGramEmbedding(nn.Module):
    """Drop-in SSD-backed replacement for mlx_lm qwen4_exp NGramEmbedding."""

    def __init__(
        self,
        orig_ngram: Any,
        shard_index: SafetensorsShardIndex,
        engine: MFlashIOEngine,
        layer_idx: int = 1,
        group_size: int = 64,
        bits: int = 4,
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

        prefix = f"model.layers.{layer_idx}.ple.ple_embedding.ngram_embedding"
        self.head_infos: list[tuple[TensorSliceInfo, TensorSliceInfo | None, TensorSliceInfo | None]] = []
        for h in range(self.ngram_heads):
            w_info = shard_index.get(f"{prefix}.{h}.weight")
            s_key = f"{prefix}.{h}.scales"
            b_key = f"{prefix}.{h}.biases"
            s_info = shard_index.get(s_key) if shard_index.has(s_key) else None
            b_info = shard_index.get(b_key) if shard_index.has(b_key) else None
            self.head_infos.append((w_info, s_info, b_info))

    def _read_all_heads_batched(self, rows_np: np.ndarray, B: int, S: int) -> mx.array:
        """Issue ONE parallel high-priority async pread batch across all 16 n-gram heads."""
        H = self.ngram_heads
        reads_by_fd: dict[int, tuple[list[int], list[int], list[np.ndarray]]] = {}
        head_plan: list[tuple[int, np.ndarray, list[np.ndarray], list[np.ndarray] | None, list[np.ndarray] | None]] = []

        def _queue(info: TensorSliceInfo, unique_rows: np.ndarray) -> list[np.ndarray]:
            rb = info.row_bytes
            bufs: list[np.ndarray] = []
            offs, szs, dsts = reads_by_fd.setdefault(info.fd, ([], [], []))
            for r in unique_rows.tolist():
                buf = np.empty(rb, dtype=np.uint8)
                bufs.append(buf)
                offs.append(info.data_offset + r * rb)
                szs.append(rb)
                dsts.append(buf)
            return bufs

        for h in range(H):
            w_info, s_info, b_info = self.head_infos[h]
            unique_rows, inverse = np.unique(rows_np[:, h], return_inverse=True)
            w_bufs = _queue(w_info, unique_rows)
            s_bufs = _queue(s_info, unique_rows) if s_info is not None else None
            b_bufs = _queue(b_info, unique_rows) if b_info is not None else None
            head_plan.append((int(unique_rows.size), inverse, w_bufs, s_bufs, b_bufs))

        # Submit all FDs in parallel, then wait once
        tickets = [
            self.engine.read_file_async(
                fd,
                np.array(offs, dtype=np.uint64),
                np.array(szs, dtype=np.uint64),
                dsts,
                priority=1,  # High priority
            )
            for fd, (offs, szs, dsts) in reads_by_fd.items()
        ]
        for t in tickets:
            self.engine.wait(t)

        head_outs: list[mx.array] = []
        for h, (n_uniq, inverse, w_bufs, s_bufs, b_bufs) in enumerate(head_plan):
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

    def __call__(self, ids: mx.array, cache: Any | None = None) -> mx.array:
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
        return self._read_all_heads_batched(rows_np, B, S)
