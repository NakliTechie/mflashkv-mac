"""Unit and integration verification suite for the native Metal/APFS KV engine.

Uses one temporary directory (capped well under 5,000 files / 500 MB) and deletes it
on success, failure, or interrupt.
"""

from __future__ import annotations

import json
import os
import shutil
import signal
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import mlx.core as mx
import numpy as np

from mflashkv.io_engine import BlockIndexEntry, MFlashIOEngine
from mflashkv.kv_cache import (
    HEAD_DIM,
    N_KV_HEADS,
    PAGE_BYTES,
    SSDPagedKVCache,
    TOKENS_PER_PAGE,
    pack_kv_pages_fp8_scaled,
    unpack_kv_pages_fp8_scaled,
)

REPO_ROOT = Path(__file__).resolve().parent.parent
_DEFAULT_ROOT = Path(os.environ.get("MFLASHKV_MODEL_DIR", "./models/qwen4-35b-a3b-mflashkv"))
MODEL_DIR = _DEFAULT_ROOT / "qwen4-35b-a3b-4bit"
INDEX_PATH = _DEFAULT_ROOT / "weights" / "qwen4-index.safetensors"


def test_l0_l1_l2_engine(tmp_path: Path) -> dict:
    """Verify 4 KiB APFS store, 128 B block index, LRU eviction + pinning, and async prefetch."""
    store_path = tmp_path / "kv_store.bin"
    # Small 32-page LRU pool so 200 written pages force heavy LRU evictions and cold SSD reads
    with MFlashIOEngine(
        kv_store_path=store_path,
        num_kv_layers=10,
        page_bytes=PAGE_BYTES,
        cache_capacity_pages=32,
        io_threads=8,
        use_metal_shared=True,
    ) as eng:
        rng = np.random.default_rng(1234)
        n_pages = 200
        written = rng.integers(0, 256, size=(n_pages, PAGE_BYTES), dtype=np.uint8)
        pids = np.arange(n_pages, dtype=np.uint32)

        # Write 200 pages to layer_slot=3 (forces 168 evictions out of 32-slot LRU)
        eng.put_pages(3, pids, written)
        for i in range(n_pages):
            entry = BlockIndexEntry(
                page_id=i, token_start=i * 4, valid_tokens=4, flags=1, kv_scale=1.25
            )
            eng.set_block_index(3, i, entry)

        # Verify 128 B block index roundtrip
        e0 = eng.get_block_index(3, 0)
        e199 = eng.get_block_index(3, 199)
        assert e0.page_id == 0 and e0.token_start == 0 and abs(e0.kv_scale - 1.25) < 1e-6
        assert e199.page_id == 199 and e199.token_start == 796

        # Async prefetch 16 evicted pages (0..15) + 8 hot pages (192..199)
        req_pids = np.concatenate([np.arange(0, 16), np.arange(192, 200)]).astype(np.uint32)
        ticket, slots = eng.prefetch_kv_async(3, req_pids)
        assert ticket > 0, "Expected async SSD read for evicted pages"
        eng.wait(ticket)

        # Verify bit-for-bit equality against original written bytes
        gathered = eng.pool_pages[slots].copy()
        eng.unpin_slots(slots)
        expected = written[req_pids]
        assert np.array_equal(gathered, expected), "Cold SSD KV page mismatch after LRU eviction!"

        # Verify raw async file read (priority=0 normal for experts, priority=1 high for PLE)
        exp_path = tmp_path / "mock_expert.bin"
        exp_data = rng.integers(0, 256, size=(2 * 1024 * 1024,), dtype=np.uint8)
        exp_path.write_bytes(exp_data.tobytes())
        fd = os.open(str(exp_path), os.O_RDONLY)
        try:
            dst0 = np.empty(1024 * 1024, dtype=np.uint8)
            dst1 = np.empty(1024 * 1024, dtype=np.uint8)
            t_exp = eng.read_file_async(
                fd,
                np.array([0, 1024 * 1024], dtype=np.uint64),
                np.array([1024 * 1024, 1024 * 1024], dtype=np.uint64),
                [dst0, dst1],
                priority=0,
            )
            eng.wait(t_exp)
            assert np.array_equal(dst0, exp_data[: 1024 * 1024])
            assert np.array_equal(dst1, exp_data[1024 * 1024 :])
        finally:
            os.close(fd)

        st = eng.stats()
        assert st.kv_writes == n_pages
        assert st.kv_misses >= 16
        assert st.kv_evictions >= 168
        assert st.expert_bytes_read == 2 * 1024 * 1024
        return {
            "passed": True,
            "kv_writes": st.kv_writes,
            "kv_hits": st.kv_hits,
            "kv_misses": st.kv_misses,
            "kv_evictions": st.kv_evictions,
            "expert_bytes_read": st.expert_bytes_read,
        }


def test_ssd_paged_kv_cache_parity(tmp_path: Path) -> dict:
    """Verify SSDPagedKVCache FP8 pack/unpack + partial tail + sparse page gather parity."""
    store_path = tmp_path / "kv_parity.bin"
    with MFlashIOEngine(
        kv_store_path=store_path,
        num_kv_layers=10,
        page_bytes=PAGE_BYTES,
        cache_capacity_pages=16,  # force eviction during 100-token stream
        io_threads=4,
    ) as eng:
        cache = SSDPagedKVCache(eng, layer_slot=0, dtype=mx.bfloat16)
        mx.random.seed(7)

        # Prefill 98 tokens (24 complete pages + 2 tail tokens), then 5 decode steps -> 103 tokens
        k_ref_all = mx.random.normal((1, N_KV_HEADS, 103, HEAD_DIM)).astype(mx.bfloat16)
        v_ref_all = mx.random.normal((1, N_KV_HEADS, 103, HEAD_DIM)).astype(mx.bfloat16)
        mx.eval(k_ref_all, v_ref_all)

        cache.append(k_ref_all[:, :, :98, :], v_ref_all[:, :, :98, :])
        assert cache.offset == 98 and cache.n_complete_pages == 24 and cache.n_tail == 2

        for t in range(98, 103):
            cache.append(k_ref_all[:, :, t : t + 1, :], v_ref_all[:, :, t : t + 1, :])
        assert cache.offset == 103 and cache.n_complete_pages == 25 and cache.n_tail == 3

        # Dense gather check against direct FP8 reference (complete pages) + exact BF16 tail
        k_got, v_got = cache.gather_all_dense()
        mx.eval(k_got, v_got)
        assert k_got.shape == (1, N_KV_HEADS, 103, HEAD_DIM)

        # Reference scaled FP8 roundtrip for first 100 tokens, exact BF16 for 3 tail tokens
        raw_ref, scales_ref = pack_kv_pages_fp8_scaled(
            k_ref_all[0, :, :100, :].transpose(1, 0, 2),
            v_ref_all[0, :, :100, :].transpose(1, 0, 2),
        )
        k_fp8_ref, v_fp8_ref = unpack_kv_pages_fp8_scaled(raw_ref, scales_ref, dtype=mx.bfloat16)
        k_expected = mx.concatenate([k_fp8_ref, k_ref_all[:, :, 100:, :]], axis=2)
        v_expected = mx.concatenate([v_fp8_ref, v_ref_all[:, :, 100:, :]], axis=2)

        k_err = float(mx.max(mx.abs(k_got - k_expected)).item())
        v_err = float(mx.max(mx.abs(v_got - v_expected)).item())
        assert k_err == 0.0 and v_err == 0.0, f"Paged KV mismatch: k_err={k_err}, v_err={v_err}"

        # Sparse gather check for pages [0, 5, 24] + tail
        k_sp, v_sp, pmap = cache.gather_selected_pages(np.array([0, 5, 24], dtype=np.uint32))
        mx.eval(k_sp, v_sp)
        assert k_sp.shape == (1, N_KV_HEADS, 3 * 4 + 3, HEAD_DIM)
        assert pmap == {0: 0, 5: 1, 24: 2}
        # Page 5 tokens = [20..23] -> local [4..7]
        p5_err = float(mx.max(mx.abs(k_sp[:, :, 4:8, :] - k_expected[:, :, 20:24, :])).item())
        assert p5_err == 0.0
        return {"passed": True, "k_err": k_err, "v_err": v_err, "sparse_p5_err": p5_err}


def test_cli_contract() -> dict:
    """Verify mlx-nvme status --json adheres to §0 Agent Contract and exact verdict exit codes."""
    from mflashkv.cli import VERDICT_EXIT

    proc = subprocess.run(
        [sys.executable, "-m", "mflashkv.cli", "status", "--json"],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
    )
    data = json.loads(proc.stdout)
    assert data["verdict"] in VERDICT_EXIT
    assert proc.returncode == VERDICT_EXIT[data["verdict"]], (
        f"Exit code {proc.returncode} != VERDICT_EXIT[{data['verdict']!r}]={VERDICT_EXIT[data['verdict']]}"
    )
    assert data["native_dylib_exists"] is True
    return {"passed": True, "cli_verdict": data["verdict"], "shards": data["model_shards_present"]}


def main() -> int:
    tmp_dir = Path(tempfile.mkdtemp(prefix="mflashkv_kv_test_"))

    def _cleanup(*_args):
        shutil.rmtree(tmp_dir, ignore_errors=True)

    signal.signal(signal.SIGINT, lambda *a: (_cleanup(), sys.exit(130)))
    signal.signal(signal.SIGTERM, lambda *a: (_cleanup(), sys.exit(143)))

    try:
        t0 = time.perf_counter()
        results = {
            "l0_l1_l2_engine": test_l0_l1_l2_engine(tmp_dir),
            "ssd_paged_kv_parity": test_ssd_paged_kv_cache_parity(tmp_dir),
            "cli_contract": test_cli_contract(),
        }
        shards = sorted(MODEL_DIR.glob("model-*.safetensors")) if MODEL_DIR.exists() else []
        results["model_weights_ready"] = len(shards) == 7 and INDEX_PATH.exists()
        results["elapsed_s"] = round(time.perf_counter() - t0, 3)
        print(json.dumps({"verdict": "OK", "results": results}, indent=2))
        return 0
    finally:
        _cleanup()


if __name__ == "__main__":
    sys.exit(main())
