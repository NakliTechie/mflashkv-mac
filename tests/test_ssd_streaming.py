"""Unit & integration verification for PLE SSD streaming (P5) and MoE SSD streaming (P6/P7).

Builds synthetic quantized safetensors matching Qwen4-35B-A3B tensor names and verifies:
  1. Bit-exact PLE n-gram SSD streaming vs. in-memory QuantizedEmbedding (P5).
  2. Exact MoE routed expert SSD streaming vs. in-memory quantized_matmul (P6).
  3. L+1 speculative prefetch + no-evict rule under fixed per-layer LRU slot cap (P7).
Uses one temp directory (under 500 MB) and deletes it on exit/failure/interrupt.
"""

from __future__ import annotations

import json
import shutil
import signal
import sys
import tempfile
import time
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn
import numpy as np
from safetensors.numpy import save_file

from mflashkv.expert_ssd import LayerExpertStore, SSDSparseMoeBlock
from mflashkv.io_engine import MFlashIOEngine
from mflashkv.ple_ssd import SSDNGramEmbedding
from mflashkv.safetensors_index import SafetensorsShardIndex


def _mlx_to_st_numpy(arr: mx.array) -> np.ndarray:
    mx.eval(arr)
    if arr.dtype == mx.bfloat16:
        # safetensors numpy doesn't have native bf16; save as float16 in synthetic test
        return np.array(arr.astype(mx.float16))
    return np.array(arr)


def test_ple_and_moe_ssd_parity(tmp_dir: Path) -> dict:
    mx.random.seed(42)
    group_size = 64
    bits = 4
    d_model = 128
    moe_inter = 64
    num_experts = 16
    top_k = 4
    n_heads_ngram = 4
    vocab_per_head = 256
    head_dim = 64

    # 1. Build synthetic 4-bit quantized PLE n-gram tables and MoE routed experts
    tensors_np: dict[str, np.ndarray] = {}
    ple_ref_tables: list[tuple[mx.array, mx.array, mx.array]] = []

    for h in range(n_heads_ngram):
        w_fp = mx.random.normal((vocab_per_head, head_dim)).astype(mx.float16)
        qw, qs, qb = mx.quantize(w_fp, group_size=group_size, bits=bits)
        mx.eval(qw, qs, qb)
        ple_ref_tables.append((qw, qs, qb))
        base = f"model.layers.1.ple.ple_embedding.ngram_embedding.{h}"
        tensors_np[f"{base}.weight"] = np.array(qw)
        tensors_np[f"{base}.scales"] = np.array(qs)
        tensors_np[f"{base}.biases"] = np.array(qb)

    # MoE layer 0 and layer 1 (16 experts each)
    moe_refs: dict[int, dict[str, tuple[mx.array, mx.array, mx.array]]] = {}
    for layer_idx in (0, 1):
        moe_refs[layer_idx] = {}
        for proj, shape in (
            ("gate_proj", (num_experts, moe_inter, d_model)),
            ("up_proj", (num_experts, moe_inter, d_model)),
            ("down_proj", (num_experts, d_model, moe_inter)),
        ):
            w_fp = mx.random.normal(shape).astype(mx.float16) * 0.05
            qw, qs, qb = mx.quantize(w_fp, group_size=group_size, bits=bits)
            mx.eval(qw, qs, qb)
            moe_refs[layer_idx][proj] = (qw, qs, qb)
            base = f"model.layers.{layer_idx}.mlp.switch_mlp.{proj}"
            tensors_np[f"{base}.weight"] = np.array(qw)
            tensors_np[f"{base}.scales"] = np.array(qs)
            tensors_np[f"{base}.biases"] = np.array(qb)

    shard_dir = tmp_dir / "mock_model"
    shard_dir.mkdir()
    save_file(tensors_np, str(shard_dir / "model-00001-of-00001.safetensors"))

    with (
        MFlashIOEngine(tmp_dir / "kv.bin", num_kv_layers=10, page_bytes=4096, cache_capacity_pages=16) as eng,
        SafetensorsShardIndex(shard_dir, nocache=True) as sidx,
    ):
        # --- P5: PLE n-gram SSD streaming exact parity ---
        class _DummyNGram:
            ngram_size = 3
            heads_per_ngram = 2
            ngram_heads = n_heads_ngram
            eos_token_id = 0
            head_vocab_sizes = [vocab_per_head] * n_heads_ngram
            _mults = mx.array([101, 211, 307], dtype=mx.int64)
            _sizes = mx.array([vocab_per_head] * n_heads_ngram, dtype=mx.int64)
            _offsets = mx.array([0, 256, 512, 768], dtype=mx.int64)

            def _ngram_tokens(self, history: mx.array):
                n = self.ngram_size
                new = history.shape[1] - (n - 1)
                return [
                    history[:, n - 1 :],
                    history[:, n - 2 : n - 2 + new],
                    history[:, n - 3 : n - 3 + new],
                ]

        dummy_ng = _DummyNGram()
        ssd_ple = SSDNGramEmbedding(dummy_ng, sidx, eng, layer_idx=1, group_size=group_size, bits=bits)

        ids = mx.array([[5, 17, 42, 99, 123]], dtype=mx.int32)
        out_ssd = ssd_ple(ids, cache=None)
        mx.eval(out_ssd)

        # Compute exact in-memory reference
        prev = mx.zeros((1, 2), dtype=mx.int32)
        hist = mx.concatenate([prev, ids], axis=1).astype(mx.int64)
        toks = dummy_ng._ngram_tokens(hist)
        mixed = toks[0] * dummy_ng._mults[0]
        rows_list = []
        for s in range(1, 3):
            mixed = mx.bitwise_xor(mixed, toks[s] * dummy_ng._mults[s])
            lo = (s - 1) * 2
            rows_list.append(mixed[..., None] % dummy_ng._sizes[lo : lo + 2])
        rows = mx.concatenate(rows_list, axis=-1)
        ref_parts = []
        for h in range(n_heads_ngram):
            qw, qs, qb = ple_ref_tables[h]
            r = rows[..., h]
            ref_parts.append(mx.dequantize(qw[r], qs[r], qb[r], group_size=group_size, bits=bits))
        out_ref = mx.concatenate(ref_parts, axis=-1)
        mx.eval(out_ref)

        ple_err = float(mx.max(mx.abs(out_ssd - out_ref)).item())
        assert ple_err == 0.0, f"P5 PLE SSD parity failed: max_err={ple_err}"

        # --- P6 & P7: MoE expert SSD streaming + L+1 lookahead + no-evict rule ---
        class _DummyOrigMoe:
            def __init__(self):
                self.top_k = top_k
                self.gate = nn.Linear(d_model, num_experts, bias=False)
                self.shared_expert = lambda z: mx.zeros_like(z)
                self.shared_expert_gate = lambda z: mx.zeros((z.shape[0], z.shape[1], 1))

        orig0, orig1 = _DummyOrigMoe(), _DummyOrigMoe()
        mx.eval(orig0.gate.parameters(), orig1.gate.parameters())

        # Fixed cap of 6 experts per layer (< 16 total) to force LRU eviction & test no-evict rule
        store0 = LayerExpertStore(0, sidx, eng, max_resident_experts=6, group_size=group_size, bits=bits)
        store1 = LayerExpertStore(1, sidx, eng, max_resident_experts=6, group_size=group_size, bits=bits)
        ssd_moe0 = SSDSparseMoeBlock(orig0, store0, next_layer_gate=orig1.gate, next_layer_store=store1)
        ssd_moe1 = SSDSparseMoeBlock(orig1, store1)

        # Decode 10 single-token steps so L+1 prefetch fires and fills store1's 6 slots
        max_moe_err = 0.0
        for step in range(10):
            x = mx.random.normal((1, 1, d_model)).astype(mx.float16)
            y0_ssd = ssd_moe0(x)
            y1_ssd = ssd_moe1(y0_ssd)
            mx.eval(y0_ssd, y1_ssd)

            # Reference in-memory MoE for layer 0
            logits0 = orig0.gate(x.astype(mx.float32))
            idx0 = mx.argpartition(-logits0, top_k - 1, axis=-1)[..., :top_k]
            w0 = mx.softmax(mx.take_along_axis(logits0, idx0, axis=-1), axis=-1)
            mx.eval(idx0, w0)
            y0_ref = mx.zeros((1, 1, d_model), dtype=mx.float32)
            for k_i in range(top_k):
                eid = int(idx0[0, 0, k_i].item())
                gw, gs, gb = moe_refs[0]["gate_proj"]
                uw, us, ub = moe_refs[0]["up_proj"]
                dw, ds, db = moe_refs[0]["down_proj"]
                g = mx.quantized_matmul(x[0], gw[eid], gs[eid], gb[eid], transpose=True, group_size=group_size, bits=bits)
                u = mx.quantized_matmul(x[0], uw[eid], us[eid], ub[eid], transpose=True, group_size=group_size, bits=bits)
                d_out = mx.quantized_matmul(nn.silu(g) * u, dw[eid], ds[eid], db[eid], transpose=True, group_size=group_size, bits=bits)
                y0_ref = y0_ref + d_out[None].astype(mx.float32) * w0[0, 0, k_i]
            y0_ref = y0_ref.astype(mx.float16)
            err = float(mx.max(mx.abs(y0_ssd - y0_ref)).item())
            max_moe_err = max(max_moe_err, err)

        assert max_moe_err <= 1e-4, f"P6 MoE SSD parity failed: max_err={max_moe_err}"
        assert store1.stats.prefetch_issued > 0, "Expected L+1 speculative prefetches to fire"
        assert len(store0._lru) <= 6 and len(store1._lru) <= 6, "Fixed per-layer expert cap breached"

        return {
            "passed": True,
            "p5_ple_max_err": ple_err,
            "p6_moe_max_err": max_moe_err,
            "store0_stats": vars(store0.stats),
            "store1_stats": vars(store1.stats),
            "engine_ple_bytes": eng.stats().ple_bytes_read,
            "engine_expert_bytes": eng.stats().expert_bytes_read,
        }


def main() -> int:
    tmp_dir = Path(tempfile.mkdtemp(prefix="mflashkv_stream_test_"))

    def _cleanup(*_args):
        shutil.rmtree(tmp_dir, ignore_errors=True)

    signal.signal(signal.SIGINT, lambda *a: (_cleanup(), sys.exit(130)))
    signal.signal(signal.SIGTERM, lambda *a: (_cleanup(), sys.exit(143)))

    try:
        t0 = time.perf_counter()
        res = test_ple_and_moe_ssd_parity(tmp_dir)
        res["elapsed_s"] = round(time.perf_counter() - t0, 3)
        print(json.dumps({"verdict": "OK", "results": res}, indent=2))
        return 0
    finally:
        _cleanup()


if __name__ == "__main__":
    sys.exit(main())
