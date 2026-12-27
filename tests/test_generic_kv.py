"""Verification suite for Rung 9: Model-agnostic GenericSSDKVCache on real mlx-lm Llama."""

from __future__ import annotations

import json
import shutil
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import mlx.core as mx
import numpy as np
from mlx_lm.models import llama
from mlx_lm.models.cache import make_prompt_cache

from mflashkv.generic_kv import make_ssd_prompt_cache


def test_generic_llama_parity_and_sparse_quest(tmp: Path) -> dict:
    """Verify drop-in GenericSSDKVCache on an unmodified mlx-lm Llama model."""
    args = llama.ModelArgs(
        model_type="llama",
        hidden_size=256,
        num_hidden_layers=4,
        intermediate_size=512,
        num_attention_heads=8,
        num_key_value_heads=4,
        head_dim=64,
        rms_norm_eps=1e-6,
        vocab_size=1024,
        tie_word_embeddings=False,
    )
    mx.random.seed(42)
    model = llama.Model(args)
    mx.eval(model.parameters())

    rng = np.random.default_rng(11)
    prompt = rng.integers(5, 900, size=(1, 96), dtype=np.int32)
    n_gen = 10

    # 1. Unmodified mlx-lm KVCache reference
    ref_cache = make_prompt_cache(model)
    ref_logits = model(mx.array(prompt), cache=ref_cache)
    mx.eval(ref_logits)
    ref_first = ref_logits[:, -1, :]
    ref_toks = [int(mx.argmax(ref_first, axis=-1).item())]
    for _ in range(n_gen - 1):
        rl = model(mx.array([[ref_toks[-1]]], dtype=mx.int32), cache=ref_cache)
        mx.eval(rl)
        ref_toks.append(int(mx.argmax(rl[:, -1, :], axis=-1).item()))

    # 2. Drop-in GenericSSDKVCache (BF16 dense exact parity, ZERO model edits!)
    bf16_caches, bf16_eng = make_ssd_prompt_cache(
        model, tmp / "llama_bf16.kv", cache_capacity_mb=16, kv_dtype="bf16", token_budget=2048
    )
    try:
        l_bf16 = model(mx.array(prompt), cache=bf16_caches)
        mx.eval(l_bf16)
        bf16_diff = float(mx.max(mx.abs(l_bf16[:, -1, :] - ref_first)))
        bf16_toks = [int(mx.argmax(l_bf16[:, -1, :], axis=-1).item())]
        for _ in range(n_gen - 1):
            l_bf16 = model(mx.array([[bf16_toks[-1]]], dtype=mx.int32), cache=bf16_caches)
            mx.eval(l_bf16)
            bf16_toks.append(int(mx.argmax(l_bf16[:, -1, :], axis=-1).item()))
        assert bf16_toks == ref_toks, f"Llama BF16 mismatch: {bf16_toks} vs {ref_toks}"
        assert bf16_diff < 2e-2, f"Llama BF16 logit diff too high: {bf16_diff}"
        bf16_stats = bf16_eng.stats()

        # Verify trim() rollback works cleanly
        trimmed = bf16_caches[0].trim(5)
        assert trimmed == 5 and bf16_caches[0].offset == 96 + (n_gen - 1) - 5
    finally:
        bf16_eng.close()

    # 3. Drop-in GenericSSDKVCache (4 KiB Scaled FP8 + Quest sparse decode over budget)
    fp8_caches, fp8_eng = make_ssd_prompt_cache(
        model, tmp / "llama_fp8.kv", cache_capacity_mb=16, kv_dtype="fp8", token_budget=64
    )
    try:
        l_fp8 = model(mx.array(prompt), cache=fp8_caches)
        mx.eval(l_fp8)
        fp8_toks = [int(mx.argmax(l_fp8[:, -1, :], axis=-1).item())]
        for _ in range(n_gen - 1):
            # Attach dummy query to exercise Quest sparse gather path on S==1 decode
            q_dummy = mx.random.normal((1, 8, 1, 64), dtype=mx.bfloat16)
            for c in fp8_caches:
                c.set_query(q_dummy)
            l_fp8 = model(mx.array([[fp8_toks[-1]]], dtype=mx.int32), cache=fp8_caches)
            mx.eval(l_fp8)
            fp8_toks.append(int(mx.argmax(l_fp8[:, -1, :], axis=-1).item()))
        assert mx.all(mx.isfinite(l_fp8)).item()
        fp8_stats = fp8_eng.stats()
        assert fp8_stats.kv_bytes_written > 0
    finally:
        fp8_eng.close()

    return {
        "llama_bf16_exact_tokens": f"{sum(a == b for a, b in zip(bf16_toks, ref_toks))}/{n_gen}",
        "llama_bf16_first_logit_diff": round(bf16_diff, 5),
        "llama_bf16_kv_bytes_written": bf16_stats.kv_bytes_written,
        "llama_fp8_quest_kv_bytes_written": fp8_stats.kv_bytes_written,
        "llama_fp8_quest_passed": True,
    }


def main() -> None:
    tmp = Path(tempfile.mkdtemp(prefix="mflashkv_gen_"))
    try:
        print(json.dumps(test_generic_llama_parity_and_sparse_quest(tmp), indent=2))
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    main()
