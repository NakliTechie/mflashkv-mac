"""Verification suite for Rung 8: Training-free Quest min-max KV page centroid indexer."""

from __future__ import annotations

import json
import math
import shutil
import sys
import tempfile
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import mlx.core as mx
import numpy as np

from mflashkv.io_engine import MFlashIOEngine
from mflashkv.kv_cache import PAGE_BYTES
from mflashkv.quest_indexer import QuestPageIndexer
from mflashkv.runtime import MFlashKVSession, load_mflashkv_model
from tests.test_v02_optimizations import _build_tiny_qwen4_dir


def test_quest_needle_recall() -> dict:
    """Verify Quest min-max upper bound finds a planted needle page at 8K context (3.2% budget)."""
    rng = np.random.default_rng(7)
    n_tokens = 8192
    n_kv_heads = 2
    n_q_heads = 16
    head_dim = 256
    needle_pos = 3137  # page 784
    needle_page = needle_pos // 4

    k_np = rng.standard_normal((1, n_kv_heads, n_tokens, head_dim)).astype(np.float32) * 0.25
    q_np = rng.standard_normal((1, n_q_heads, 1, head_dim)).astype(np.float32) * 0.25
    # Plant a strong matching key at needle_pos
    sig = rng.standard_normal((head_dim,)).astype(np.float32)
    sig /= np.linalg.norm(sig)
    k_np[0, :, needle_pos, :] = sig * 4.0
    q_np[0, :, 0, :] = sig * 4.0

    q_idx = QuestPageIndexer(n_kv_heads=n_kv_heads, head_dim=head_dim, token_budget=256)
    q_idx.append_keys(mx.array(k_np, dtype=mx.bfloat16))
    assert q_idx.n_pages == n_tokens // 4

    t0 = time.perf_counter()
    tok, valid = q_idx.select_pages(mx.array(q_np, dtype=mx.bfloat16), kv_len=n_tokens)
    mx.eval(tok, valid)
    select_ms = (time.perf_counter() - t0) * 1000.0

    picked_tokens = set(np.array(tok[0, 0])[np.array(valid[0, 0])].tolist())
    assert needle_pos in picked_tokens, f"Quest missed needle_pos={needle_pos} (page {needle_page})!"
    return {
        "context_tokens": n_tokens,
        "budget_tokens": 256,
        "needle_page": needle_page,
        "needle_recalled": True,
        "select_ms": round(select_ms, 3),
    }


def test_quest_64k_superbox_and_staggered_ri() -> dict:
    """Benchmark Level-2 Super-Box vs flat Quest at 64K tokens + staggered ri=16 speedup."""
    rng = np.random.default_rng(19)
    n_tokens = 65536  # 16,384 pages = 1,024 Super-Boxes
    n_kv_heads = 2
    n_q_heads = 16
    head_dim = 256
    needle_pos = 41217  # page 10304
    needle_page = needle_pos // 4

    k_np = rng.standard_normal((1, n_kv_heads, n_tokens, head_dim)).astype(np.float32) * 0.25
    q_np = rng.standard_normal((1, n_q_heads, 1, head_dim)).astype(np.float32) * 0.25
    sig = rng.standard_normal((head_dim,)).astype(np.float32)
    sig /= np.linalg.norm(sig)
    k_np[0, :, needle_pos, :] = sig * 4.0
    q_np[0, :, 0, :] = sig * 4.0

    q_arr = mx.array(q_np, dtype=mx.bfloat16)
    q_idx = QuestPageIndexer(
        n_kv_heads=n_kv_heads,
        head_dim=head_dim,
        token_budget=2048,
        sbox_pages=16,
        refresh_interval=1,
    )
    q_idx.append_keys(mx.array(k_np, dtype=mx.bfloat16))
    mx.eval(q_idx._k_min_fp8, q_idx._k_max_fp8, q_idx._sb_min_fp8, q_idx._sb_max_fp8)
    assert q_idx.n_pages == 16384 and q_idx.n_sboxes == 1024

    # Warmup both paths
    for flag in (False, True):
        t, v = q_idx.select_pages(q_arr, kv_len=n_tokens, use_superbox=flag)
        mx.eval(t, v)

    # Benchmark flat (use_superbox=False) vs hierarchical Super-Box (use_superbox=True)
    N = 10
    t0 = time.perf_counter()
    for _ in range(N):
        t_flat, v_flat = q_idx.select_pages(q_arr, kv_len=n_tokens, use_superbox=False)
        mx.eval(t_flat, v_flat)
    flat_ms = (time.perf_counter() - t0) * 1000.0 / N

    t0 = time.perf_counter()
    for _ in range(N):
        t_sb, v_sb = q_idx.select_pages(q_arr, kv_len=n_tokens, use_superbox=True)
        mx.eval(t_sb, v_sb)
    sb_ms = (time.perf_counter() - t0) * 1000.0 / N

    picked_sb = set(np.array(t_sb[0, 0])[np.array(v_sb[0, 0])].tolist())
    assert needle_pos in picked_sb, f"Super-Box missed 64K needle_pos={needle_pos}!"

    # Benchmark staggered ri=16 across 16 decode steps
    q_idx.refresh_interval = 16
    q_idx._decode_step = 0
    q_idx._cached_ids = None
    t0 = time.perf_counter()
    for _ in range(16):
        t_ri, v_ri = q_idx.select_pages(q_arr, kv_len=n_tokens, use_superbox=True)
        mx.eval(t_ri, v_ri)
    ri16_ms = (time.perf_counter() - t0) * 1000.0 / 16

    return {
        "context_tokens": n_tokens,
        "n_pages": q_idx.n_pages,
        "n_sboxes": q_idx.n_sboxes,
        "needle_recalled_64k": True,
        "flat_quest_ms": round(flat_ms, 2),
        "superbox_ms": round(sb_ms, 2),
        "superbox_speedup": round(flat_ms / max(sb_ms, 1e-6), 2),
        "staggered_ri16_ms": round(ri16_ms, 2),
        "total_speedup_vs_flat": round(flat_ms / max(ri16_ms, 1e-6), 1),
    }


def test_quest_tiny_qwen4_e2e(tmp: Path) -> dict:
    """Verify QuestPageIndexer works end-to-end in MFlashKVSession with NO trained indexer."""
    mdir = tmp / "tiny_quest"
    _build_tiny_qwen4_dir(mdir)
    rng = np.random.default_rng(99)
    prompt = rng.integers(10, 900, size=(1, 160), dtype=np.int32)

    eng = MFlashIOEngine(
        kv_store_path=tmp / "quest_e2e.kv",
        num_kv_layers=2,
        page_bytes=PAGE_BYTES,
        cache_capacity_pages=128,
        io_threads=4,
    )
    try:
        model, shard_idx, _ = load_mflashkv_model(
            mdir,
            engine=eng,
            index_path=None,  # ZERO trained indexer!
            offload_ple=True,
            offload_experts=True,
            experts_per_layer_cache=16,
        )
        sess = MFlashKVSession(
            model, eng, wired_cap_mb=0, enable_lookahead=False, indexer_mode="quest"
        )
        t0 = time.perf_counter()
        for s0 in range(0, 160, 64):
            logits = sess.step(mx.array(prompt[:, s0 : s0 + 64]))
            mx.eval(logits)
        prefill_ms = (time.perf_counter() - t0) * 1000.0
        assert mx.all(mx.isfinite(logits)).item()

        tok = int(mx.argmax(logits[0, -1]).item())
        t0 = time.perf_counter()
        for _ in range(12):
            logits = sess.step(mx.array([[tok]], dtype=mx.int32))
            mx.eval(logits)
            tok = int(mx.argmax(logits[0, -1]).item())
        decode_ms = (time.perf_counter() - t0) * 1000.0 / 12
        assert mx.all(mx.isfinite(logits)).item()
        shard_idx.close()
        return {
            "passed": True,
            "prefill_ms": round(prefill_ms, 2),
            "decode_ms_per_tok": round(decode_ms, 2),
        }
    finally:
        eng.close()


def main() -> None:
    tmp = Path(tempfile.mkdtemp(prefix="mflashkv_quest_"))
    try:
        out = {
            "quest_needle_recall_8k": test_quest_needle_recall(),
            "quest_64k_superbox_and_ri16": test_quest_64k_superbox_and_staggered_ri(),
            "quest_tiny_qwen4_e2e": test_quest_tiny_qwen4_e2e(tmp),
        }
        print(json.dumps(out, indent=2))
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    main()
