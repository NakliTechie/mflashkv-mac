"""Unit and parity tests for v0.4.0 features:
  1. Generalized C++20 `gather_pages_kv`, `put_pages_kv`, `gather_decode_kv` parity vs Python
  2. Compressed-latent MLA (`MLASSDKVCache`) BF16 + Scaled FP8 + trim + cold-restart persistence
  3. C++ `ExpertTracker` multi-timescale EMA eviction + online L->L+1 co-activation lookahead
  4. Multi-session concurrency (`SessionManager` with `max_sessions` LRU NVMe swap)
  5. Cold-restart disk session resume across two separate `MFlashRunner` instances
"""

from __future__ import annotations

import json
import tempfile
import threading
import urllib.request
from pathlib import Path
from types import SimpleNamespace

import mlx.core as mx
import mlx.nn as nn
import numpy as np

from mflashkv import _cpp_ops
from mflashkv.generic_kv import GenericSSDKVCache
from mflashkv.io_engine import MFlashIOEngine
from mflashkv.mla_kv import MLASSDKVCache, make_mla_ssd_prompt_cache
from mflashkv.server import MFlashRunner, make_openai_server


class _TinyGQALayer(nn.Module):
    def __init__(self, d: int = 32, n_kv: int = 4, hd: int = 8) -> None:
        super().__init__()
        self.n_kv_heads = n_kv
        self.head_dim = hd
        self.proj_q = nn.Linear(d, n_kv * hd, bias=False)
        self.proj_k = nn.Linear(d, n_kv * hd, bias=False)
        self.proj_v = nn.Linear(d, n_kv * hd, bias=False)
        self.proj_o = nn.Linear(n_kv * hd, d, bias=False)
        self.self_attn = SimpleNamespace(n_kv_heads=n_kv, head_dim=hd)

    def __call__(self, x: mx.array, cache=None) -> mx.array:
        B, S, _ = x.shape
        q = self.proj_q(x).reshape(B, S, self.n_kv_heads, self.head_dim).transpose(0, 2, 1, 3)
        k = self.proj_k(x).reshape(B, S, self.n_kv_heads, self.head_dim).transpose(0, 2, 1, 3)
        v = self.proj_v(x).reshape(B, S, self.n_kv_heads, self.head_dim).transpose(0, 2, 1, 3)
        if cache is not None:
            k, v = cache.update_and_fetch(k, v)
        scores = (q @ k.transpose(0, 1, 3, 2)) * (self.head_dim ** -0.5)
        out = (mx.softmax(scores, axis=-1) @ v).transpose(0, 2, 1, 3).reshape(B, S, -1)
        return self.proj_o(out)


class _TinyModel(nn.Module):
    def __init__(self, vocab: int = 64, d: int = 32) -> None:
        super().__init__()
        self.emb = nn.Embedding(vocab, d)
        self.layers = [_TinyGQALayer(d, 4, 8), _TinyGQALayer(d, 4, 8)]
        self.head = nn.Linear(d, vocab, bias=False)

    def __call__(self, ids: mx.array, cache=None) -> mx.array:
        h = self.emb(ids)
        for i, layer in enumerate(self.layers):
            h = h + layer(h, cache=cache[i] if cache is not None else None)
        return self.head(h)


class _TinyTokenizer:
    eos_token_id = 63

    def encode(self, text: str) -> list[int]:
        return [1 + (ord(c) % 60) for c in text] or [1]

    def decode(self, ids: list[int]) -> str:
        return "".join(chr(65 + (i % 26)) for i in ids)


def _make_tiny_runner(
    model: _TinyModel,
    session_dir: Path | None = None,
    max_sessions: int = 4,
    kv_dtype: str = "bf16",
) -> MFlashRunner:
    return MFlashRunner.from_loaded(
        model,
        _TinyTokenizer(),
        model_name="tiny-test",
        kv_dtype=kv_dtype,
        kv_cache_mb=8,
        prefill_chunk=8,
        session_dir=session_dir,
        max_sessions=max_sessions,
        eos_ids={63},
    )


def test_cpp_generic_kv_parity() -> None:
    """Verify C++ put_pages_kv / gather_pages_kv / gather_decode_kv match Python on GQA shapes."""
    mx.random.seed(42)
    n_kv_heads, head_dim = 8, 128  # Llama-3.2 / Qwen3 shape
    with tempfile.TemporaryDirectory(prefix="mflashkv_cpp_gqa_") as td:
        for use_bf16 in (True, False):
            pb = 16384 if use_bf16 else 8192
            eng_py = MFlashIOEngine(Path(td) / f"py_{use_bf16}.kv", 1, pb, 64, 4, True)
            eng_cpp = MFlashIOEngine(Path(td) / f"cpp_{use_bf16}.kv", 1, pb, 64, 4, True)
            try:
                c_py = GenericSSDKVCache(
                    eng_py, 0, n_kv_heads, head_dim, use_bf16_pages=use_bf16, use_cpp_ops=False
                )
                c_cpp = GenericSSDKVCache(
                    eng_cpp, 0, n_kv_heads, head_dim, use_bf16_pages=use_bf16, use_cpp_ops=True
                )
                k = (mx.random.normal((1, n_kv_heads, 27, head_dim)) * 2.5).astype(mx.bfloat16)
                v = (mx.random.normal((1, n_kv_heads, 27, head_dim)) * 2.5).astype(mx.bfloat16)
                kp, vp = c_py.update_and_fetch(k, v)
                kc, vc = c_cpp.update_and_fetch(k, v)
                mx.eval(kp, vp, kc, vc)
                dk = float(mx.max(mx.abs(kp.astype(mx.float32) - kc.astype(mx.float32))).item())
                dv = float(mx.max(mx.abs(vp.astype(mx.float32) - vc.astype(mx.float32))).item())
                tol = 0.0 if use_bf16 else 1e-2
                assert dk <= tol and dv <= tol, f"use_bf16={use_bf16} diff k={dk} v={dv}"

                # Also verify generalized C++ gather_decode_kv on sparse token indices
                tok = mx.array([[[0, 3, 8, 15, 20, 23]]], dtype=mx.int32)
                valid = mx.array([[[True, True, True, True, True, True]]], dtype=mx.bool_)
                kd, vd = _cpp_ops.gather_decode_kv(
                    eng_cpp.handle_ptr,
                    0,
                    tok,
                    valid,
                    c_cpp.n_complete_pages,
                    use_bf16,
                    int(c_cpp._page_scales.ctypes.data),
                    n_kv_heads,
                    head_dim,
                    4,
                    pb,
                )
                mx.eval(kd, vd)
                ref_k = kc[:, :, mx.array([0, 3, 8, 15, 20, 23]), :]
                ref_v = vc[:, :, mx.array([0, 3, 8, 15, 20, 23]), :]
                mx.eval(ref_k, ref_v)
                assert float(mx.max(mx.abs(kd - ref_k)).item()) == 0.0
                assert float(mx.max(mx.abs(vd - ref_v)).item()) == 0.0
            finally:
                eng_py.close()
                eng_cpp.close()


def test_mla_ssd_kv_cache() -> None:
    """Verify MLASSDKVCache BF16 exactness, FP8 accuracy, trim(), and cold-restart restore."""
    mx.random.seed(7)
    latent_dim = 576  # DeepSeek-V2/V3: 512 (c_kv) + 64 (k_pe)
    with tempfile.TemporaryDirectory(prefix="mflashkv_mla_") as td:
        for kv_dtype in ("bf16", "fp8"):
            kv_path = Path(td) / f"mla_{kv_dtype}.kv"
            caches, eng = make_mla_ssd_prompt_cache(
                n_layers=2,
                latent_dim=latent_dim,
                kv_store_path=kv_path,
                cache_capacity_mb=16,
                kv_dtype=kv_dtype,
                use_cpp_ops=True,
            )
            try:
                lat1 = mx.random.normal((1, 1, 18, latent_dim)).astype(mx.bfloat16)
                lat2 = mx.random.normal((1, 1, 7, latent_dim)).astype(mx.bfloat16)
                out1, _ = caches[0].update_and_fetch(lat1, None)
                out2, _ = caches[0].update_and_fetch(lat2, None)
                mx.eval(out1, out2)
                ref = mx.concatenate([lat1, lat2], axis=2)
                mx.eval(ref)
                err = float(mx.max(mx.abs(out2.astype(mx.float32) - ref.astype(mx.float32))).item())
                if kv_dtype == "bf16":
                    assert err == 0.0, f"MLA BF16 mismatch: {err}"
                else:
                    assert err < 0.25, f"MLA FP8 max err too high: {err}"

                # Trim 5 tokens (from 25 -> 20) and verify exact length & values
                dropped = caches[0].trim(5)
                assert dropped == 5 and caches[0].size() == 20
                extra = mx.random.normal((1, 1, 2, latent_dim)).astype(mx.bfloat16)
                out3, _ = caches[0].update_and_fetch(extra, None)
                mx.eval(out3)
                assert out3.shape == (1, 1, 22, latent_dim)
                ref_trimmed = mx.concatenate([ref[:, :, :20, :], extra], axis=2)
                mx.eval(ref_trimmed)
                trim_err = float(mx.max(mx.abs(out3.astype(mx.float32) - ref_trimmed.astype(mx.float32))).item())
                if kv_dtype == "bf16":
                    assert trim_err == 0.0, f"MLA BF16 post-trim value mismatch: {trim_err}"
                else:
                    assert trim_err < 0.25, f"MLA FP8 post-trim value err too high: {trim_err}"

                # Cold-restart export_state / restore_state value parity
                saved_state = caches[0].export_state()
                idx_path = Path(td) / f"mla_{kv_dtype}.idx"
                eng.save_session_index(idx_path)
            finally:
                eng.close()

            caches2, eng2 = make_mla_ssd_prompt_cache(
                n_layers=2,
                latent_dim=latent_dim,
                kv_store_path=kv_path,
                cache_capacity_mb=16,
                kv_dtype=kv_dtype,
                use_cpp_ops=True,
                open_existing=True,
            )
            try:
                eng2.load_session_index(idx_path)
                caches2[0].restore_state(saved_state)
                extra2 = mx.random.normal((1, 1, 1, latent_dim)).astype(mx.bfloat16)
                out4, _ = caches2[0].update_and_fetch(extra2, None)
                mx.eval(out4)
                ref_resumed = mx.concatenate([ref_trimmed, extra2], axis=2)
                mx.eval(ref_resumed)
                res_err = float(mx.max(mx.abs(out4.astype(mx.float32) - ref_resumed.astype(mx.float32))).item())
                if kv_dtype == "bf16":
                    assert res_err == 0.0, f"MLA BF16 cold-restore mismatch: {res_err}"
                else:
                    assert res_err < 0.25, f"MLA FP8 cold-restore err too high: {res_err}"
            finally:
                eng2.close()


def test_cpp_expert_tracker_and_lookahead() -> None:
    """Verify C++ ExpertTracker EMA eviction and L->L+1 co-activation prediction."""
    tracker = _cpp_ops.ExpertTracker(64)
    # Train strong L -> L+1 transitions: {1, 2} -> {10, 11}, {3, 4} -> {20, 21}
    for _ in range(30):
        tracker.record_active([1, 2])
        tracker.record_transition([1, 2], [10, 11])
    for _ in range(5):
        tracker.record_active([3, 4])
        tracker.record_transition([3, 4], [20, 21])

    preds_a = tracker.predict_next([1, 2], 2)
    preds_b = tracker.predict_next([3, 4], 2)
    assert set(preds_a) == {10, 11}, f"Unexpected preds_a: {preds_a}"
    assert set(preds_b) == {20, 21}, f"Unexpected preds_b: {preds_b}"

    # Expert 50 was never active -> must be evicted before hot experts 1, 2, 3, 4
    victim = tracker.pick_victim([1, 2, 3, 4, 50], [1, 2])
    assert victim == 50, f"Expected victim 50, got {victim}"


def test_multisession_concurrency_and_cold_restart_resume() -> None:
    """Verify max_sessions LRU disk swap + full process cold-restart session resume."""
    mx.random.seed(123)
    model = _TinyModel()
    mx.eval(model.parameters())

    with tempfile.TemporaryDirectory(prefix="mflashkv_sess_v04_") as td:
        sdir = Path(td) / "sessions"
        # Runner 1 with max_sessions=2 serving 3 concurrent sessions (A, B, C)
        r1 = _make_tiny_runner(model, session_dir=sdir, max_sessions=2, kv_dtype="bf16")
        try:
            out_a1, st_a1 = r1.generate("Alpha session prompt context 0123456789", max_tokens=4, session_id="sessA")
            out_b1, st_b1 = r1.generate(
                r1.format_messages([{"role": "user", "content": "Beta session prompt context abcdefghij"}]),
                max_tokens=4,
                session_id="sessB",
            )
            # Session C evicts sessA from RAM to NVMe disk
            out_c1, st_c1 = r1.generate("Gamma session prompt context zyxwvutsrq", max_tokens=4, session_id="sessC")
            assert len(r1._sessions) == 2
            assert "sessA" not in r1._sessions
            assert (sdir / "sess_sessA.meta.json").exists()

            # Returning to sessA reloads from disk with full cached prefix!
            out_a2, st_a2 = r1.generate(
                "Alpha session prompt context 0123456789 follow up question",
                max_tokens=4,
                session_id="sessA",
            )
            assert st_a2["restored_from_disk"] is True
            assert st_a2["cached_prefix_tokens"] >= st_a1["prompt_tokens"]
        finally:
            r1.close()

        # Runner 2 (simulating full server restart on the same --session-dir)
        r2 = _make_tiny_runner(model, session_dir=sdir, max_sessions=2, kv_dtype="bf16")
        try:
            # Verify HTTP /v1/sessions lists persisted sessions before any request
            srv = make_openai_server(r2, host="127.0.0.1", port=0)
            port = srv.server_address[1]
            th = threading.Thread(target=srv.serve_forever, daemon=True)
            th.start()
            try:
                with urllib.request.urlopen(f"http://127.0.0.1:{port}/v1/sessions", timeout=10) as resp:
                    listed = json.loads(resp.read())
                sids = {s["session_id"] for s in listed["sessions"]}
                assert {"sessA", "sessB", "sessC"}.issubset(sids)

                # Cold-restart Turn 2 on sessB via X-Session-Id header
                req = urllib.request.Request(
                    f"http://127.0.0.1:{port}/v1/chat/completions",
                    data=json.dumps({
                        "messages": [{"role": "user", "content": "Beta session prompt context abcdefghij turn 2"}],
                        "max_tokens": 4,
                        "temperature": 0.0,
                    }).encode(),
                    headers={"Content-Type": "application/json", "X-Session-Id": "sessB"},
                )
                with urllib.request.urlopen(req, timeout=15) as resp:
                    body = json.loads(resp.read())
                st_b2 = body["mflashkv_stats"]
                assert st_b2["session_id"] == "sessB"
                assert st_b2["restored_from_disk"] is True
                assert st_b2["cached_prefix_tokens"] > 0

                # Exact parity check: compare cold-restart resumed output vs fresh full-prefill run
                out_fresh, _ = r2.generate(
                    r2.format_messages([{"role": "user", "content": "Beta session prompt context abcdefghij turn 2"}]),
                    max_tokens=4,
                    reuse_session=False,
                    session_id="fresh_ref",
                )
                assert body["choices"][0]["message"]["content"] == out_fresh
            finally:
                srv.shutdown()
                srv.server_close()
        finally:
            r2.close()


def test_p1_regressions() -> None:
    """Verify all P1 review fixes: >1024-page restore, zero-ghost sparse decode, trim tail sync, is_trimmable()."""
    mx.random.seed(99)
    n_kv_heads, head_dim = 2, 32
    with tempfile.TemporaryDirectory(prefix="mflashkv_p1_reg_") as td:
        kv_path = Path(td) / "p1_large.kv"
        idx_path = Path(td) / "p1_large.idx"
        pb = 4096
        eng1 = MFlashIOEngine(kv_path, 1, pb, 256, 4, True)
        try:
            c1 = GenericSSDKVCache(
                eng1, 0, n_kv_heads, head_dim, use_bf16_pages=False, token_budget=64, use_cpp_ops=True
            )
            assert c1.is_trimmable() is True
            # Append 4405 tokens (1101 complete pages > 1024 initial scale_cap, plus 1 tail token)
            k = mx.random.normal((1, n_kv_heads, 4405, head_dim)).astype(mx.bfloat16)
            v = mx.random.normal((1, n_kv_heads, 4405, head_dim)).astype(mx.bfloat16)
            c1._append(k, v)
            assert c1.n_complete_pages == 1101
            assert len(c1._retired_scales) >= 1  # Old scale buffers retained safely

            # Verify zero-ghost-token sparse decode parity between C++ and Python paths
            q = mx.random.normal((1, n_kv_heads * 2, 1, head_dim)).astype(mx.bfloat16)
            k1 = mx.random.normal((1, n_kv_heads, 1, head_dim)).astype(mx.bfloat16)
            v1 = mx.random.normal((1, n_kv_heads, 1, head_dim)).astype(mx.bfloat16)
            c1.set_query(q)
            kc, vc = c1.update_and_fetch(k1, v1)
            mx.eval(kc, vc)
            # No all-zero ghost vectors in returned K
            row_norms = mx.sum(mx.abs(kc.astype(mx.float32)), axis=-1)
            mx.eval(row_norms)
            assert float(mx.min(row_norms).item()) > 0.0, "Ghost zero token found in sparse decode!"

            # Save state & engine index, then cold-restore into a fresh engine + cache
            state = c1.export_state()
            eng1.save_session_index(idx_path)
        finally:
            eng1.close()

        eng2 = MFlashIOEngine(kv_path, 1, pb, 256, 4, True, open_existing=True)
        try:
            eng2.load_session_index(idx_path)
            c2 = GenericSSDKVCache(
                eng2, 0, n_kv_heads, head_dim, use_bf16_pages=False, token_budget=64, use_cpp_ops=True
            )
            c2.restore_state(state)
            assert c2.n_complete_pages == 1101
            assert c2.quest.n_pages == 1101
            assert c2.quest.n_sboxes == 1101 // 16
            # Sparse decode after >4K restore must match C++ vs Python sparse output values
            c2.set_query(q)
            k_res, v_res = c2.update_and_fetch(k1, v1)
            mx.eval(k_res, v_res)
            assert k_res.shape[2] > 0

            c2_py = GenericSSDKVCache(
                eng2, 0, n_kv_heads, head_dim, use_bf16_pages=False, token_budget=64, use_cpp_ops=False
            )
            c2_py.restore_state(state)
            c2_py.set_query(q)
            k_py, v_py = c2_py.update_and_fetch(k1, v1)
            mx.eval(k_py, v_py)
            assert k_res.shape == k_py.shape and v_res.shape == v_py.shape
            k_diff = float(mx.max(mx.abs(k_res.astype(mx.float32) - k_py.astype(mx.float32))).item())
            v_diff = float(mx.max(mx.abs(v_res.astype(mx.float32) - v_py.astype(mx.float32))).item())
            assert k_diff < 1e-2 and v_diff < 1e-2, f"C++ vs Python sparse mismatch: k={k_diff}, v={v_diff}"

            # Cross-page trim must keep Quest._tail_k synced with GenericSSDKVCache._tail_k and preserve values
            c2.trim(5)
            assert c2._tail_k is not None and c2.quest._tail_k is not None
            assert c2._tail_k.shape == c2.quest._tail_k.shape
            tail_diff = float(mx.max(mx.abs(c2._tail_k.astype(mx.float32) - c2.quest._tail_k.astype(mx.float32))).item())
            assert tail_diff == 0.0, f"Post-trim tail_k divergence: {tail_diff}"
        finally:
            eng2.close()


if __name__ == "__main__":
    test_cpp_generic_kv_parity()
    print("PASS: test_cpp_generic_kv_parity")
    test_mla_ssd_kv_cache()
    print("PASS: test_mla_ssd_kv_cache")
    test_cpp_expert_tracker_and_lookahead()
    print("PASS: test_cpp_expert_tracker_and_lookahead")
    test_multisession_concurrency_and_cold_restart_resume()
    print("PASS: test_multisession_concurrency_and_cold_restart_resume")
    test_p1_regressions()
    print("PASS: test_p1_regressions")
    print("ALL v0.4.0 TESTS PASSED")
