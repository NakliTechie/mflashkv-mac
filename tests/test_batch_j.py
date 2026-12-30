"""Batch J verification suite:
1. Write-back RAM-headroom spill gate (0 SSD writes while in RAM, exact spill on eviction, cold reload).
2. Pure-MLX GPU PhaseAttn v2.0 (phase2 & phase1.5) end-to-end cache correctness & compression ratio.
3. Zipfian Hot-Row LRU cache for 16-head PLE n-gram streamer (bit-exact parity & hit rate).
4. Optional PreCog-kv ANE sidecar 4 KiB lock-free seqlock reader ABI.
"""

from __future__ import annotations

import os
import struct
import time
from pathlib import Path

import mlx.core as mx
import numpy as np
from safetensors.numpy import save_file

from mflashkv.ane_sidecar import (
    PRECOG_SEQLOCK_PAGE_BYTES,
    PrecogSeqlockReader,
    _SEQLOCK_FMT,
    check_ane_sidecar_support,
)
from mflashkv.io_engine import MFlashIOEngine
from mflashkv.phase_attn import PhaseAttnKVCache
from mflashkv.ple_ssd import SSDNGramEmbedding
from mflashkv.safetensors_index import SafetensorsShardIndex


def test_writeback_ram_headroom_and_spill_gate(tmp_path: Path) -> None:
    kv_path = tmp_path / "wb.kv"
    page_bytes = 4096
    rng = np.random.default_rng(123)
    pages = [rng.integers(0, 256, size=page_bytes, dtype=np.uint8) for _ in range(12)]

    with MFlashIOEngine(kv_path, num_kv_layers=1, page_bytes=page_bytes, cache_capacity_pages=8, io_threads=2, writeback=True) as eng:
        # 8 pages fit in RAM capacity -> 0 bytes written to NVMe
        eng.put_pages(0, np.arange(8, dtype=np.uint32), np.stack(pages[:8]))
        st0 = eng.stats()
        assert st0.kv_bytes_written == 0, f"Expected 0 bytes written in RAM headroom, got {st0.kv_bytes_written}"

        # 4 more pages force 4 evictions -> exact spill of evicted dirty pages
        eng.put_pages(0, np.arange(8, 12, dtype=np.uint32), np.stack(pages[8:12]))
        st1 = eng.stats()
        assert st1.kv_bytes_written >= 4 * page_bytes

        # All 12 pages readable verbatim (chunked <= cap)
        for s0 in range(0, 12, 4):
            gathered = eng.gather_copy_sync(0, np.arange(s0, s0 + 4, dtype=np.uint32))
            for j in range(4):
                assert np.array_equal(gathered[j], pages[s0 + j])

        # Explicit flush persists remaining dirty slots for session checkpointing
        eng.flush()
        eng.save_session_index(tmp_path / "wb.idx")

    # Cold reopen reads all 12 pages verbatim from disk
    with MFlashIOEngine(kv_path, num_kv_layers=1, page_bytes=page_bytes, cache_capacity_pages=4, io_threads=2, open_existing=True, writeback=True) as eng2:
        eng2.load_session_index(tmp_path / "wb.idx")
        for s0 in range(0, 12, 4):
            gathered2 = eng2.gather_copy_sync(0, np.arange(s0, s0 + 4, dtype=np.uint32))
            for j in range(4):
                assert np.array_equal(gathered2[j], pages[s0 + j])


def test_phase_attn_mlx_gpu_cache_compression_and_shapes() -> None:
    hd = 64
    n_kv = 4
    inv_freq = mx.array(1.0 / (10000.0 ** (np.arange(0, hd, 2, dtype=np.float32) / hd)), dtype=mx.float32)
    wo_norm = mx.ones((hd,), dtype=mx.float32)

    for preset, min_ratio in [("phase2", 6.0), ("phase1.5", 7.5)]:
        cache = PhaseAttnKVCache(layer_idx=0, inv_freq=inv_freq, wo_norm=wo_norm, preset=preset, sink_tokens=4, recent_window=16)
        k_pre = mx.random.normal((1, n_kv, 1024, hd)).astype(mx.bfloat16)
        v_pre = mx.random.normal((1, n_kv, 1024, hd)).astype(mx.bfloat16)
        k_out, v_out = cache.update_and_fetch(k_pre, v_pre)
        mx.eval(k_out, v_out)
        assert k_out.shape == (1, n_kv, 1024, hd)
        assert v_out.shape == (1, n_kv, 1024, hd)
        assert cache.offset == 1024

        # Decode 4 incremental tokens
        for step in range(4):
            kd = mx.random.normal((1, n_kv, 1, hd)).astype(mx.bfloat16)
            vd = mx.random.normal((1, n_kv, 1, hd)).astype(mx.bfloat16)
            ko, vo = cache.update_and_fetch(kd, vd)
            mx.eval(ko, vo)
            assert ko.shape == (1, n_kv, 1025 + step, hd)
            assert cache.offset == 1025 + step

        rep = cache.memory_report()
        assert rep["compression_ratio"] >= min_ratio, f"{preset} ratio too low: {rep}"

    # Verify zero-barrier Metal Split-K fused decode matches exact unpacked SDPA (hd=128)
    hd128 = 128
    inv128 = mx.array(1.0 / (1000000.0 ** (np.arange(0, hd128, 2, dtype=np.float32) / hd128)), dtype=mx.float32)
    wo128 = mx.ones((hd128,), dtype=mx.float32)
    for preset in ("phase2", "phase1.5"):
        c = PhaseAttnKVCache(0, inv128, wo128, preset=preset, sink_tokens=4, recent_window=16, fused_decode=False)
        k_full, v_full = c.update_and_fetch(
            mx.random.normal((1, 4, 256, hd128)).astype(mx.bfloat16),
            mx.random.normal((1, 4, 256, hd128)).astype(mx.bfloat16),
        )
        q = mx.random.normal((1, 16, 1, hd128)).astype(mx.bfloat16)
        scale = 128 ** -0.5
        ref = mx.fast.scaled_dot_product_attention(q, k_full, v_full, scale=scale)
        k_ex = mx.concatenate([c._sink_k, c._recent_k], axis=2)
        v_ex = mx.concatenate([c._sink_v, c._recent_v], axis=2)
        fused = c.fused_decode_sdpa(q, k_ex, v_ex, scale=scale)
        mx.eval(ref, fused)
        err = float(mx.max(mx.abs(ref.astype(mx.float32) - fused.astype(mx.float32))).item())
        assert err < 5e-3, f"Fused Metal PhaseAttn parity error too high ({preset}): {err}"


def test_ple_zipfian_hot_row_lru_cache_bit_exact(tmp_path: Path) -> None:
    class MockNGram:
        def __init__(self, H: int = 16, vocab: int = 128) -> None:
            self.ngram_size = 3
            self.heads_per_ngram = H // 2
            self.ngram_heads = H
            self.eos_token_id = 0
            self.head_vocab_sizes = [vocab] * H
            self._mults = [mx.array(1000003, dtype=mx.int64), mx.array(2000003, dtype=mx.int64), mx.array(3000007, dtype=mx.int64)]
            self._sizes = mx.array([vocab] * H, dtype=mx.int64)
            self._offsets = mx.zeros((H,), dtype=mx.int64)

        def _ngram_tokens(self, history: mx.array) -> list[mx.array]:
            S = history.shape[1] - (self.ngram_size - 1)
            return [history[:, i : i + S] for i in range(self.ngram_size)]

    H, V, D = 16, 128, 32
    rng = np.random.default_rng(9)
    tensors = {
        f"model.layers.1.ple.ple_embedding.ngram_embedding.{h}.weight": rng.standard_normal((V, D)).astype(np.float16)
        for h in range(H)
    }
    save_file(tensors, str(tmp_path / "model.safetensors"))

    sidx = SafetensorsShardIndex(tmp_path, nocache=True)
    try:
        with MFlashIOEngine(tmp_path / "kv.bin", num_kv_layers=1, page_bytes=4096, cache_capacity_pages=16, io_threads=2) as eng:
            orig = MockNGram(H=H, vocab=V)
            ple_cold = SSDNGramEmbedding(orig, sidx, eng, layer_idx=1, hot_cache_mb=0.0)
            ple_hot = SSDNGramEmbedding(orig, sidx, eng, layer_idx=1, hot_cache_mb=8.0)

            toks = (rng.zipf(1.7, size=96) % 32).astype(np.int32)
            ids_pre = mx.array(toks[:64])[None, :]
            o_cold = ple_cold(ids_pre, cache=None)
            o_hot = ple_hot(ids_pre, cache=None)
            mx.eval(o_cold, o_hot)
            assert mx.array_equal(o_cold, o_hot).item()

            for tid in toks[64:]:
                oc = ple_cold(mx.array([[int(tid)]], dtype=mx.int32), cache=None)
                oh = ple_hot(mx.array([[int(tid)]], dtype=mx.int32), cache=None)
                mx.eval(oc, oh)
                assert mx.array_equal(oc, oh).item()

            st = ple_hot.hot_cache_stats()
            assert st["hits"] > 0 and st["hit_rate"] > 0.4
    finally:
        sidx.close()


def test_ane_sidecar_precog_seqlock_reader(tmp_path: Path) -> None:
    info = check_ane_sidecar_support()
    assert info["seqlock_page_bytes"] == PRECOG_SEQLOCK_PAGE_BYTES

    sl_path = tmp_path / "precog.seqlock"
    buf = bytearray(PRECOG_SEQLOCK_PAGE_BYTES)
    struct.pack_into(
        _SEQLOCK_FMT,
        buf,
        0,
        42,           # seq (even = stable)
        time.monotonic_ns(),
        1,            # route_id = projector
        192,          # reasoning_budget
        0.875,        # p_none
        0,            # exact_id_flags
        1,            # active_surface_slot
        16,           # k_slots
        10,           # n_qsa_layers (Qwen4-35B)
        4096,         # k_bytes_per_row
        4096,         # v_bytes_per_row
        64,           # idx_bytes_per_row
        21,           # frames_published
    )
    sl_path.write_bytes(bytes(buf))

    with PrecogSeqlockReader(sl_path) as reader:
        dec = reader.read()
        assert dec.seq == 42
        assert dec.route_id == 1
        assert dec.route_name == "projector"
        assert dec.reasoning_budget == 192
        assert abs(dec.p_none - 0.875) < 1e-6
        assert dec.k_slots == 16
        assert dec.n_qsa_layers == 10
        assert dec.frames_published == 21


if __name__ == "__main__":
    import tempfile

    with tempfile.TemporaryDirectory(prefix="batch_j_test_") as td:
        p = Path(td)
        for sub in ("wb", "ple", "ane"):
            (p / sub).mkdir()
        test_writeback_ram_headroom_and_spill_gate(p / "wb")
        test_phase_attn_mlx_gpu_cache_compression_and_shapes()
        test_ple_zipfian_hot_row_lru_cache_bit_exact(p / "ple")
        test_ane_sidecar_precog_seqlock_reader(p / "ane")
    print("PASS: test_batch_j (writeback + phase2/phase1.5 + PLE hot-cache + ANE seqlock)")
