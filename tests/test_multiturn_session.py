"""Verification suite for multi-turn KV prefix-cache persistence in MFlashRunner & serve."""

from __future__ import annotations

import json
import shutil
import sys
import tempfile
import threading
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import mlx.core as mx
from mlx_lm.models import llama

from mflashkv.server import MFlashRunner, make_openai_server


class _CharTokenizer:
    eos_token_id = 2

    def encode(self, text: str) -> list[int]:
        return [10 + (ord(c) % 200) for c in text] or [10]

    def decode(self, ids: list[int]) -> str:
        return "".join(chr(65 + (i % 26)) for i in ids)


def _make_tiny_llama_runner(tmp: Path) -> MFlashRunner:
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
    mx.random.seed(17)
    model = llama.Model(args)
    mx.eval(model.parameters())

    runner = MFlashRunner.__new__(MFlashRunner)
    runner.model_spec = str(tmp / "tiny-llama")
    runner.model_dir = tmp / "tiny-llama"
    runner.model_name = "tiny-llama-multiturn"
    runner.kv_dtype = "bf16"
    runner.kv_cache_mb = 32
    runner.indexer_mode = "quest"
    runner.prefill_chunk = 64
    runner.speculative = False
    runner.wired_cap_mb = 0
    runner.encrypt_pages = False
    runner._owns_tmp = False
    runner._work_dir = tmp / "work"
    runner._work_dir.mkdir(parents=True, exist_ok=True)
    runner._lock = threading.Lock()
    runner._active_tokens = []
    runner._active_qwen4_session = None
    runner._active_generic_caches = None
    runner._active_generic_engine = None
    runner._active_generic_kv_path = None
    runner.is_qwen4 = False
    runner.shard_index = None
    runner.engine = None
    runner.model = model
    runner.tokenizer = _CharTokenizer()
    runner.eos_ids = {2}
    runner.load_s = 0.01
    return runner


def test_multiturn_prefix_reuse_and_trim(tmp: Path) -> dict:
    runner = _make_tiny_llama_runner(tmp)
    try:
        # Turn 1: cold prefill
        p1 = "user: explain nvme kv paging on apple silicon metal\nassistant:"
        t1, s1 = runner.generate(p1, max_tokens=6, temperature=0.0, reuse_session=True)
        assert s1["cached_prefix_tokens"] == 0
        assert s1["prefilled_new_tokens"] == s1["prompt_tokens"]

        # Turn 2: multi-turn append (must reuse Turn 1 prefix, zero re-prefill!)
        p2 = p1 + t1 + "\nuser: now compare with plain mlx\nassistant:"
        t2_cached, s2 = runner.generate(p2, max_tokens=6, temperature=0.0, reuse_session=True)
        assert s2["cached_prefix_tokens"] >= len(runner.tokenizer.encode(p1)), (
            f"Expected prefix hit, got {s2}"
        )
        assert s2["prefilled_new_tokens"] < s2["prompt_tokens"]

        # Verify exact greedy parity vs fresh cold prefill of p2
        t2_fresh, _ = runner.generate(p2, max_tokens=6, temperature=0.0, reuse_session=False)
        assert t2_cached == t2_fresh, f"Multi-turn mismatch: {t2_cached!r} vs {t2_fresh!r}"

        # Turn 3: edited mid-conversation prompt (triggers trim() to LCP!)
        p3 = p1 + "DIFFERENT_TURN\nassistant:"
        t3_trimmed, s3 = runner.generate(p3, max_tokens=6, temperature=0.0, reuse_session=True)
        assert s3["cached_prefix_tokens"] == len(runner.tokenizer.encode(p1))
        t3_fresh, _ = runner.generate(p3, max_tokens=6, temperature=0.0, reuse_session=False)
        assert t3_trimmed == t3_fresh, f"Trimmed mismatch: {t3_trimmed!r} vs {t3_fresh!r}"

        # Verify /v1/sessions/save & /v1/sessions/reset HTTP endpoints
        srv = make_openai_server(runner, host="127.0.0.1", port=0)
        port = srv.server_address[1]
        th = threading.Thread(target=srv.serve_forever, daemon=True)
        th.start()
        try:
            idx_out = tmp / "saved.idx"
            req_save = urllib.request.Request(
                f"http://127.0.0.1:{port}/v1/sessions/save",
                data=json.dumps({"index_path": str(idx_out)}).encode(),
                headers={"Content-Type": "application/json"},
            )
            with urllib.request.urlopen(req_save) as r:
                save_res = json.loads(r.read().decode())
            assert save_res["saved"] is True and idx_out.exists()

            req_rst = urllib.request.Request(
                f"http://127.0.0.1:{port}/v1/sessions/reset",
                data=b"{}",
                headers={"Content-Type": "application/json"},
            )
            with urllib.request.urlopen(req_rst) as r:
                rst_res = json.loads(r.read().decode())
            assert rst_res["reset"] is True and rst_res["cached_tokens"] == 0
        finally:
            srv.shutdown()
            srv.server_close()

        return {
            "turn1_prompt_tokens": s1["prompt_tokens"],
            "turn2_cached_prefix": s2["cached_prefix_tokens"],
            "turn2_prefilled_new": s2["prefilled_new_tokens"],
            "turn2_exact_parity": True,
            "turn3_trimmed_prefix": s3["cached_prefix_tokens"],
            "turn3_exact_parity": True,
            "http_save_and_reset": True,
        }
    finally:
        runner.close()


def main() -> None:
    tmp = Path(tempfile.mkdtemp(prefix="mflashkv_mt_"))
    try:
        print(json.dumps(test_multiturn_prefix_reuse_and_trim(tmp), indent=2))
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    main()
