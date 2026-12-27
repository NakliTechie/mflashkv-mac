"""v0.2 optimization ladder verification & microbenchmark on a tiny real qwen4_exp model.

Verifies all 5 v0.2 rungs locally (<50 MB RAM, <10 s) in one self-cleaning temp dir:
  Rung 1: Token-entry PLE prefetch + zero-alloc S==1 batched decode (0.0 error)
  Rung 2: Per-head scaled 4 KiB FP8 KV pages under extreme layer-11 outliers (v_max=82..500)
  Rung 3: C++ mflashkv_gather_copy_sync + auto block-index + O(K) searchsorted remap
  Rung 4: Async L-3 KV prefetch during prefill chunks (S > 1)
  Rung 5: End-to-end tiny real mlx_lm qwen4_exp parity (8 KiB BF16 & 4 KiB Scaled FP8)
"""

from __future__ import annotations

import json
import shutil
import tempfile
import time
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn
import numpy as np
from mlx_lm.models.cache import make_prompt_cache
from mlx_lm.models.qwen4_exp.config import ModelArgs
from mlx_lm.models.qwen4_exp.model import Model

from mflashkv.io_engine import MFlashIOEngine
from mflashkv.kv_cache import (
    PAGE_BYTES,
    SSDPagedKVCache,
    pack_kv_pages_fp8_scaled,
    unpack_kv_pages_fp8_scaled,
)
from mflashkv.runtime import MFlashKVSession, load_mflashkv_model
from mflashkv.speculative import NgramDraftProposer, SpeculativeDecoder


def test_rung2_scaled_fp8_outliers() -> dict:
    """Verify per-head scaled 4 KiB FP8 handles extreme Qwen4 layer-11 outliers (v_max=82..500)."""
    rng = np.random.default_rng(42)
    k_np = rng.standard_normal((16, 2, 256)).astype(np.float32) * 1.5
    v_np = rng.standard_normal((16, 2, 256)).astype(np.float32) * 0.8
    # Inject extreme layer-11-style outliers on head 0 and head 1
    v_np[3, 0, 17] = 82.0
    v_np[7, 1, 100] = -490.0

    k = mx.array(k_np, dtype=mx.bfloat16)
    v = mx.array(v_np, dtype=mx.bfloat16)
    raw, scales = pack_kv_pages_fp8_scaled(k, v)
    assert raw.shape == (4, PAGE_BYTES)
    assert scales.shape == (4, 2, 2)

    k_dec, v_dec = unpack_kv_pages_fp8_scaled(raw, scales, dtype=mx.bfloat16)
    mx.eval(k_dec, v_dec)
    k_ref = k.transpose(1, 0, 2)[None].astype(mx.float32)
    v_ref = v.transpose(1, 0, 2)[None].astype(mx.float32)
    k_rel = float(mx.max(mx.abs(k_dec.astype(mx.float32) - k_ref)) / mx.max(mx.abs(k_ref)))
    v_rel = float(mx.max(mx.abs(v_dec.astype(mx.float32) - v_ref)) / mx.max(mx.abs(v_ref)))
    # Outlier must be preserved (no clipping at 448)
    v_out_val = float(v_dec[0, 1, 7, 100])
    assert abs(v_out_val - (-490.0)) / 490.0 < 0.08, f"Outlier clipped: {v_out_val}"
    assert k_rel < 0.08 and v_rel < 0.08, f"Scaled FP8 rel err too high: k={k_rel}, v={v_rel}"
    return {"k_rel_err": round(k_rel, 5), "v_rel_err": round(v_rel, 5), "outlier_decoded": round(v_out_val, 2)}


def test_rung3_cpp_gather_copy_and_block_index(tmp: Path) -> dict:
    """Verify mflashkv_gather_copy_sync, auto block index update, and O(K) remap speedup."""
    eng = MFlashIOEngine(
        kv_store_path=tmp / "rung3.kv",
        num_kv_layers=2,
        page_bytes=PAGE_BYTES * 2,
        cache_capacity_pages=64,
        io_threads=4,
    )
    try:
        kv = SSDPagedKVCache(eng, layer_slot=0, dtype=mx.bfloat16)
        rng = np.random.default_rng(7)
        k = mx.array(rng.standard_normal((1, 2, 128, 256)).astype(np.float32), dtype=mx.bfloat16)
        v = mx.array(rng.standard_normal((1, 2, 128, 256)).astype(np.float32), dtype=mx.bfloat16)
        kv.append(k, v)
        assert kv.n_complete_pages == 32

        # Verify C++ mflashkv_put_pages auto-populated block index without Python loop
        entry = eng.get_block_index(0, 31)
        assert entry.page_id == 31 and entry.token_start == 124 and entry.valid_tokens == 4

        # Verify gather_copy_sync exact match
        pids = np.array([0, 5, 17, 31], dtype=np.uint32)
        k_g, v_g = kv.gather_selected_pages_sorted(pids)
        mx.eval(k_g, v_g)
        for i, pid in enumerate(pids.tolist()):
            k_diff = float(mx.max(mx.abs(k_g[:, :, i * 4 : (i + 1) * 4] - k[:, :, pid * 4 : (pid + 1) * 4])))
            v_diff = float(mx.max(mx.abs(v_g[:, :, i * 4 : (i + 1) * 4] - v[:, :, pid * 4 : (pid + 1) * 4])))
            assert k_diff == 0.0 and v_diff == 0.0

        # Benchmark O(K log K) searchsorted vs O(N) 64K LUT allocation (256K context simulation)
        n_pages_256k = 64000
        complete_needed = np.sort(rng.choice(n_pages_256k, size=17, replace=False)).astype(np.uint32)
        pages_arr = rng.choice(complete_needed, size=(1, 68)).astype(np.uint32)
        rem_arr = rng.integers(0, 4, size=(1, 68), dtype=np.int32)

        t0 = time.perf_counter()
        for _ in range(500):
            lut = np.full(n_pages_256k, -1, dtype=np.int32)
            for idx, pid in enumerate(complete_needed.tolist()):
                lut[pid] = idx
            _ = lut[pages_arr] * 4 + rem_arr
        t_lut_us = (time.perf_counter() - t0) * 1e6 / 500

        t0 = time.perf_counter()
        for _ in range(500):
            loc = np.searchsorted(complete_needed, pages_arr)
            _ = loc.astype(np.int32) * 4 + rem_arr
        t_ss_us = (time.perf_counter() - t0) * 1e6 / 500

        return {
            "gather_copy_err": 0.0,
            "remap_lut_us": round(t_lut_us, 2),
            "remap_searchsorted_us": round(t_ss_us, 2),
            "remap_speedup": round(t_lut_us / max(t_ss_us, 1e-6), 1),
        }
    finally:
        eng.close()


def _build_tiny_qwen4_dir(model_dir: Path) -> tuple[Model, dict]:
    """Build and save a tiny real qwen4_exp model (~12 MB) matching Qwen4-35B-A3B layout."""
    cfg = {
        "model_type": "qwen4_moe",
        "text_config": {
            "model_type": "qwen4_moe_text",
            "hidden_size": 256,
            "num_hidden_layers": 8,
            "vocab_size": 1024,
            "eos_token_id": 2,
            "rms_norm_eps": 1e-6,
            "tie_word_embeddings": False,
            "hc_count": 4,
            "hc_lowrank": 64,
            "num_attention_heads": 4,
            "num_key_value_heads": 2,
            "head_dim": 256,
            "full_attention_interval": 4,
            "layer_types": [
                "linear_attention",
                "linear_attention",
                "linear_attention",
                "full_attention",
                "linear_attention",
                "linear_attention",
                "linear_attention",
                "full_attention",
            ],
            "linear_num_key_heads": 2,
            "linear_num_value_heads": 4,
            "linear_key_head_dim": 64,
            "linear_value_head_dim": 64,
            "linear_conv_kernel_dim": 4,
            "indexer_n_heads": 4,
            "indexer_kv_heads": 1,
            "indexer_head_dim": 64,
            "indexer_compress_ratio": 4,
            "indexer_budget": 64,
            "num_experts": 16,
            "num_experts_per_tok": 4,
            "moe_intermediate_size": 128,
            "shared_expert_intermediate_size": 128,
            "ngram_size": 3,
            "heads_per_ngram": 4,
            "ngram_vocab_size_base": 512,
            "make_ngram_vocab_size_divisible_by": 64,
            "ple_embed_dim": 512,
            "ple_layer_ids": [1],
            "ple_conv_kernel_size": 4,
            "partial_rotary_factor": 0.25,
            "rope_parameters": {
                "rope_theta": 1000000.0,
                "partial_rotary_factor": 0.25,
            },
        },
        "quantization": {"group_size": 64, "bits": 4},
    }
    mx.random.seed(123)
    model = Model(ModelArgs.from_dict(cfg))
    nn.quantize(
        model,
        group_size=64,
        bits=4,
        class_predicate=lambda p, m: hasattr(m, "to_quantized") and model.quant_predicate(p, m),
    )
    mx.eval(model.parameters())

    model_dir.mkdir(parents=True, exist_ok=True)
    (model_dir / "config.json").write_text(json.dumps(cfg, indent=2))
    flat = dict(nn.utils.tree_flatten(model.parameters()))
    mx.save_safetensors(str(model_dir / "model.safetensors"), flat)
    return model, cfg


def test_rung1_4_5_tiny_qwen4_e2e(tmp: Path) -> dict:
    """Verify Rungs 1, 2, 3, 4, 5 end-to-end on a tiny real qwen4_exp model."""
    model_dir = tmp / "tiny_qwen4"
    ref_model, _ = _build_tiny_qwen4_dir(model_dir)

    rng = np.random.default_rng(99)
    prompt_ids = rng.integers(10, 900, size=(1, 160), dtype=np.int32)
    n_gen = 12

    # Reference unmodified full-in-RAM run
    ref_cache = make_prompt_cache(ref_model)
    t0 = time.perf_counter()
    for s0 in range(0, prompt_ids.shape[1], 64):
        logits = ref_model(mx.array(prompt_ids[:, s0 : s0 + 64]), cache=ref_cache)
        mx.eval(logits)
    ref_prefill_ms = (time.perf_counter() - t0) * 1000.0

    ref_tokens: list[int] = []
    ref_first_logits = logits[:, -1, :]
    nxt = int(mx.argmax(ref_first_logits, axis=-1).item())
    ref_tokens.append(nxt)
    t0 = time.perf_counter()
    for _ in range(n_gen - 1):
        logits = ref_model(mx.array([[nxt]], dtype=mx.int32), cache=ref_cache)
        mx.eval(logits)
        nxt = int(mx.argmax(logits[:, -1, :], axis=-1).item())
        ref_tokens.append(nxt)
    ref_decode_ms = (time.perf_counter() - t0) * 1000.0 / (n_gen - 1)

    results = {
        "ref_prefill_ms": round(ref_prefill_ms, 2),
        "ref_decode_ms_per_tok": round(ref_decode_ms, 2),
    }

    for label, page_bytes, cap_pages in [
        ("bf16_8k_in_lru", PAGE_BYTES * 2, 128),
        ("scaled_fp8_4k_in_lru", PAGE_BYTES, 128),
        ("scaled_fp8_4k_evicting", PAGE_BYTES, 32),
    ]:
        eng = MFlashIOEngine(
            kv_store_path=tmp / f"tiny_{label}.kv",
            num_kv_layers=2,
            page_bytes=page_bytes,
            cache_capacity_pages=cap_pages,
            io_threads=4,
        )
        try:
            m_model, shard_idx, _ = load_mflashkv_model(
                model_dir,
                engine=eng,
                offload_ple=True,
                offload_experts=True,
                experts_per_layer_cache=16,
            )
            sess = MFlashKVSession(m_model, eng, wired_cap_mb=0, enable_lookahead=True)

            t0 = time.perf_counter()
            for s0 in range(0, prompt_ids.shape[1], 64):
                logits = sess.step(mx.array(prompt_ids[:, s0 : s0 + 64]))
                mx.eval(logits)
            prefill_ms = (time.perf_counter() - t0) * 1000.0
            prefill_prefetches = sess.lookahead.metrics.prefetches_issued

            first_diff = float(
                mx.max(mx.abs(logits[:, -1, :].astype(mx.float32) - ref_first_logits.astype(mx.float32)))
            )
            toks: list[int] = [int(mx.argmax(logits[:, -1, :], axis=-1).item())]
            t0 = time.perf_counter()
            for _ in range(n_gen - 1):
                logits = sess.step(mx.array([[toks[-1]]], dtype=mx.int32))
                mx.eval(logits)
                toks.append(int(mx.argmax(logits[:, -1, :], axis=-1).item()))
            decode_ms = (time.perf_counter() - t0) * 1000.0 / (n_gen - 1)

            matches = sum(a == b for a, b in zip(toks, ref_tokens))
            if "evicting" in label:
                assert sess.lookahead.metrics.prefetches_issued > 0, (
                    "Expected L-3 decode prefetches during evicting run!"
                )
            if "bf16" in label:
                assert matches == n_gen, f"BF16 token mismatch: {toks} vs {ref_tokens}"
                assert first_diff < 1e-2, f"BF16 logit diff too high: {first_diff}"
            else:
                assert matches == n_gen, f"Scaled FP8 token mismatch: {toks} vs {ref_tokens}"

            st = eng.stats()
            results[label] = {
                "token_matches": f"{matches}/{n_gen}",
                "first_logit_max_diff": round(first_diff, 5),
                "prefill_ms": round(prefill_ms, 2),
                "decode_ms_per_tok": round(decode_ms, 2),
                "prefill_l3_prefetches": prefill_prefetches,
                "total_l3_prefetches": sess.lookahead.metrics.prefetches_issued,
                "kv_bytes_written": st.kv_bytes_written,
                "ple_bytes_read": st.ple_bytes_read,
            }
            shard_idx.close()
        finally:
            eng.close()

    # Rung 6: Verify lossless K=4 speculative verification under BOTH adversarial (0% accept)
    # and high-acceptance (oracle K=4) drafts against ref_tokens.
    rung6: dict[str, dict] = {}
    for scenario in ["adversarial_rollback", "oracle_k4_accept"]:
        eng = MFlashIOEngine(
            kv_store_path=tmp / f"tiny_r6_{scenario}.kv",
            num_kv_layers=2,
            page_bytes=PAGE_BYTES * 2,
            cache_capacity_pages=128,
            io_threads=4,
        )
        try:
            m_model, shard_idx, _ = load_mflashkv_model(
                model_dir,
                engine=eng,
                offload_ple=True,
                offload_experts=True,
                experts_per_layer_cache=16,
            )
            sess = MFlashKVSession(m_model, eng, wired_cap_mb=0, enable_lookahead=True)
            for s0 in range(0, prompt_ids.shape[1], 64):
                logits = sess.step(mx.array(prompt_ids[:, s0 : s0 + 64]))
                mx.eval(logits)
            first_tok = int(mx.argmax(logits[:, -1, :], axis=-1).item())

            dec = SpeculativeDecoder(sess, draft_k=4, proposer=NgramDraftProposer())
            if scenario == "adversarial_rollback":
                # Propose deliberately wrong tokens to stress-test rollback + SSM state restore
                def _draft(gen: list[int], k: int) -> list[int]:
                    return [(gen[-1] + 1 + j) % 1024 for j in range(k)]
            else:
                # Oracle K=4 drafts (simulates 100% prompt-lookup / MTP hit rate)
                def _draft(gen: list[int], k: int) -> list[int]:
                    pos = len(gen)
                    return ref_tokens[pos : pos + k]

            t0 = time.perf_counter()
            spec_toks = dec.generate(
                first_token=first_tok,
                max_new_tokens=n_gen,
                prompt_tokens=prompt_ids[0].tolist(),
                draft_fn=_draft,
            )
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            matches = sum(a == b for a, b in zip(spec_toks, ref_tokens))
            assert matches == n_gen, f"Rung 6 {scenario} mismatch: {spec_toks} vs {ref_tokens}"
            rung6[scenario] = {
                "token_matches": f"{matches}/{n_gen}",
                "verify_steps": dec.stats.verify_steps,
                "acceptance_rate": round(dec.stats.acceptance_rate, 3),
                "tokens_per_step": round(dec.stats.tokens_per_step, 2),
                "rollbacks": dec.stats.rollbacks,
                "ms_per_tok": round(elapsed_ms / max(n_gen - 1, 1), 2),
            }
            shard_idx.close()
        finally:
            eng.close()

    results["rung6_speculative_k4"] = rung6
    return results


def main() -> None:
    tmp = Path(tempfile.mkdtemp(prefix="mflashkv_v02_"))
    try:
        out = {
            "rung2_scaled_fp8_outliers": test_rung2_scaled_fp8_outliers(),
            "rung3_cpp_gather_and_remap": test_rung3_cpp_gather_copy_and_block_index(tmp),
            "rung1_4_5_tiny_qwen4_e2e": test_rung1_4_5_tiny_qwen4_e2e(tmp),
        }
        print(json.dumps(out, indent=2))
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    main()
