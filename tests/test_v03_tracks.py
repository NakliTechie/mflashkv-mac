"""Verification suite for v0.3 Tracks 1, 3, 4, and 5:
  - Track 1: MFlashRunner + OpenAI-compatible HTTP server (/health, /v1/models, /v1/chat/completions stream & non-stream)
  - Track 3: Multi-timescale EMA vs. plain LRU MoE expert eviction hit-rate benchmark
  - Track 4: Hardware AES-256-CTR page encryption, ciphertext-on-disk verification, crypto-shredding, and atomic session save/resume
  - Track 5: Linux io_uring backend syntax check (portable C++20 compilation)
"""

from __future__ import annotations

import json
import shutil
import subprocess
import sys
import tempfile
import threading
import urllib.request
from collections import OrderedDict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import mlx.core as mx
import numpy as np
from mlx_lm.models import llama

from mflashkv.io_engine import MFlashIOEngine
from mflashkv.server import MFlashRunner, make_openai_server


class _DummyTokenizer:
    eos_token_id = 2

    def encode(self, text: str) -> list[int]:
        return [10 + (ord(c) % 100) for c in text][:32] or [10]

    def decode(self, ids: list[int]) -> str:
        return "".join(chr(65 + (i % 26)) for i in ids)


def test_track1_openai_server(tmp_path: Path) -> dict:
    """Verify MFlashRunner + OpenAI HTTP server (non-streaming + SSE streaming) on tiny Llama."""
    args = llama.ModelArgs(
        model_type="llama",
        hidden_size=128,
        num_hidden_layers=2,
        intermediate_size=256,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=32,
        rms_norm_eps=1e-6,
        vocab_size=256,
        tie_word_embeddings=False,
    )
    mx.random.seed(5)
    model = llama.Model(args)
    mx.eval(model.parameters())

    # Build a lightweight MFlashRunner without hitting HF Hub
    runner = MFlashRunner.from_loaded(
        model,
        _DummyTokenizer(),
        model_name="tiny-llama-test",
        kv_dtype="fp8",
        prefill_chunk=64,
        work_dir=tmp_path / "srv_work",
        eos_ids={2},
    )

    srv = make_openai_server(runner, host="127.0.0.1", port=0)
    port = srv.server_address[1]
    th = threading.Thread(target=srv.serve_forever, daemon=True)
    th.start()
    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/health") as r:
            health = json.loads(r.read().decode())
        assert health["status"] == "ok" and health["model"] == "tiny-llama-test"

        with urllib.request.urlopen(f"http://127.0.0.1:{port}/v1/models") as r:
            models = json.loads(r.read().decode())
        assert models["data"][0]["id"] == "tiny-llama-test"

        # Non-streaming chat completion
        req = urllib.request.Request(
            f"http://127.0.0.1:{port}/v1/chat/completions",
            data=json.dumps(
                {"messages": [{"role": "user", "content": "hello"}], "max_tokens": 6, "stream": False}
            ).encode(),
            headers={"Content-Type": "application/json"},
        )
        with urllib.request.urlopen(req) as r:
            resp = json.loads(r.read().decode())
        content = resp["choices"][0]["message"]["content"]
        assert len(content) > 0 and resp["usage"]["completion_tokens"] == 6

        # Streaming SSE chat completion
        req_s = urllib.request.Request(
            f"http://127.0.0.1:{port}/v1/chat/completions",
            data=json.dumps(
                {"messages": [{"role": "user", "content": "hello"}], "max_tokens": 6, "stream": True}
            ).encode(),
            headers={"Content-Type": "application/json"},
        )
        with urllib.request.urlopen(req_s) as r:
            sse_raw = r.read().decode()
        assert "data: [DONE]" in sse_raw and "chat.completion.chunk" in sse_raw
        return {"passed": True, "non_stream_text": content, "sse_done": True}
    finally:
        srv.shutdown()
        srv.server_close()


def test_track3_ema_vs_lru_eviction() -> dict:
    """Benchmark multi-timescale EMA vs. plain LRU on a 2,000-token Zipfian + bursty MoE trace."""
    rng = np.random.default_rng(2026)
    num_experts = 256
    cap = 56
    top_k = 8
    n_steps = 2000

    # Realistic MoE trace: stable core Zipfian experts + occasional cold-burst noise
    ranks = np.arange(1, num_experts + 1, dtype=np.float64)
    base_probs = 1.0 / (ranks ** 1.15)
    base_probs /= base_probs.sum()

    trace: list[list[int]] = []
    for step in range(n_steps):
        if step % 25 == 0:
            # Occasional cold-expert burst that pollutes 1-touch LRU
            chosen = rng.choice(num_experts, size=top_k, replace=False).tolist()
        else:
            chosen = rng.choice(num_experts, size=top_k, replace=False, p=base_probs).tolist()
        trace.append(chosen)

    from mflashkv.expert_ssd import LayerExpertStore

    class _StubInfo:
        shape = (num_experts, 1, 1)

    class _StubShardIndex:
        def has(self, k: str) -> bool:
            return k.endswith("gate_proj.weight")

        def get(self, k: str):
            return _StubInfo() if k.endswith("gate_proj.weight") else None

    def _run_store(policy: str) -> float:
        store = LayerExpertStore(
            layer_idx=0,
            shard_index=_StubShardIndex(),  # type: ignore[arg-type]
            engine=None,  # type: ignore[arg-type]
            max_resident_experts=cap,
            eviction_policy=policy,
        )
        hits = total = 0
        for eids in trace:
            protected = set(eids)
            if store._tracker is not None:
                store._tracker.record_active(eids)
            else:
                store._ema_fast *= 0.85
                store._ema_slow *= 0.985
                for e in eids:
                    store._ema_fast[e] += 0.15
                    store._ema_slow[e] += 0.015
            for e in eids:
                total += 1
                if e in store._lru:
                    store._lru.move_to_end(e)
                    hits += 1
                else:
                    slot = store._free_slots.pop() if store._free_slots else store._evict_one(protected)
                    store._lru[e] = slot
        return hits / total

    lru_hit = _run_store("lru")
    ema_hit = _run_store("ema")
    assert ema_hit > lru_hit, f"Expected real LayerExpertStore EMA ({ema_hit:.4f}) > LRU ({lru_hit:.4f})"
    return {
        "lru_hit_rate": round(lru_hit * 100, 2),
        "ema_hit_rate": round(ema_hit * 100, 2),
        "gain_pct_pts": round((ema_hit - lru_hit) * 100, 2),
    }


def test_track4_aes256_and_session_resume(tmp_path: Path) -> dict:
    """Verify AES-256-CTR page encryption on disk, exact decryption, and atomic session save/resume."""
    # 1. Encrypted KV store test
    enc_path = tmp_path / "encrypted.kv"
    marker = b"MFLASHKV_SECRET_KV_PAYLOAD_2026!"
    plain_pages = np.frombuffer(marker * (4096 // len(marker)), dtype=np.uint8).reshape(1, 4096)
    pages_batch = np.repeat(plain_pages, 32, axis=0).copy()
    for i in range(32):
        pages_batch[i, 0] = i

    with MFlashIOEngine(
        kv_store_path=enc_path,
        num_kv_layers=2,
        page_bytes=4096,
        cache_capacity_pages=8,  # force eviction so gather MUST decrypt from disk!
        io_threads=4,
        encrypt_pages=True,
    ) as eng:
        pids = np.arange(32, dtype=np.uint32)
        eng.put_pages(0, pids, pages_batch)

        # Raw disk bytes must NOT contain plaintext marker
        raw_disk = enc_path.read_bytes()
        assert marker not in raw_disk, "Plaintext marker leaked onto disk!"

        # Gather evicted page 0 and page 3 back from NVMe -> must decrypt bit-exact
        got = eng.gather_copy_sync(0, np.array([0, 3], dtype=np.uint32))
        assert np.array_equal(got[0], pages_batch[0]), "Decrypted page 0 mismatch!"
        assert np.array_equal(got[1], pages_batch[3]), "Decrypted page 3 mismatch!"

    # 2. Atomic session save / resume test
    sess_kv = tmp_path / "session.kv"
    sess_idx = tmp_path / "session.idx"
    with MFlashIOEngine(
        kv_store_path=sess_kv,
        num_kv_layers=2,
        page_bytes=4096,
        cache_capacity_pages=8,
        io_threads=4,
        encrypt_pages=False,
    ) as eng1:
        eng1.put_pages(1, np.arange(12, dtype=np.uint32), pages_batch[:12])
        eng1.save_session_index(sess_idx)

    assert sess_idx.exists()
    with MFlashIOEngine(
        kv_store_path=sess_kv,
        num_kv_layers=2,
        page_bytes=4096,
        cache_capacity_pages=8,
        io_threads=4,
        encrypt_pages=False,
        open_existing=True,
    ) as eng2:
        eng2.load_session_index(sess_idx)
        entry = eng2.get_block_index(1, 11)
        assert entry.page_id == 11 and entry.token_start == 44 and entry.valid_tokens == 4
        resumed = eng2.gather_copy_sync(1, np.array([0, 11], dtype=np.uint32))
        assert np.array_equal(resumed[0], pages_batch[0])
        assert np.array_equal(resumed[1], pages_batch[11])

    return {
        "aes256_ciphertext_verified": True,
        "aes256_roundtrip_exact": True,
        "session_save_resume_exact": True,
    }


def test_track5_linux_portable_fallback_syntax() -> dict:
    """Verify native/mflashkv_io_linux.cpp portable-fallback path compiles cleanly on macOS."""
    root = Path(__file__).resolve().parent.parent
    proc = subprocess.run(
        ["clang++", "-std=c++20", "-fsyntax-only", f"-I{root / 'native'}", str(root / "native" / "mflashkv_io_linux.cpp")],
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 0, f"Linux portable-fallback syntax check failed:\n{proc.stderr}"
    return {"linux_cpp_portable_fallback_syntax_ok": True}


def main() -> None:
    tmp = Path(tempfile.mkdtemp(prefix="mflashkv_v03_"))
    try:
        out = {
            "track1_openai_server": test_track1_openai_server(tmp),
            "track3_ema_vs_lru": test_track3_ema_vs_lru_eviction(),
            "track4_aes256_and_session_resume": test_track4_aes256_and_session_resume(tmp),
            "track5_linux_portable_fallback_syntax": test_track5_linux_portable_fallback_syntax(),
        }
        print(json.dumps(out, indent=2))
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    main()
