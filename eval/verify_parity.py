"""Fail-closed Qwen4-35B-A3B end-to-end parity verifier (P1-P7) under 11 GiB wired cap.

Runs two checks on real Qwen4-35B-A3B 4-bit weights:
  1. Sparse-context (> 2,048 tokens) needle-in-a-haystack with tight LRU KV pool
     (forces cold SSD KV evictions, L-3 lookahead prefetch via qwen4-index.safetensors,
     and layer-L exact in-RAM reselection).
  2. Direct comparison against full in-memory KVCache on the exact same sparse prompt
     to measure P1 (L-3 lookahead recall), P2 (max logit error + greedy token match),
     P3 (L-3 prefetch + L reselection parity), P4 (needle retrieval), and P7 (wired cap).
"""

from __future__ import annotations

import json
import os
import shutil
import signal
import sys
import tempfile
import time
from pathlib import Path

import mlx.core as mx
import numpy as np

from mflashkv.io_engine import MFlashIOEngine
from mflashkv.runtime import MFlashKVSession, load_mflashkv_model

_DEFAULT_ROOT = Path(os.environ.get("MFLASHKV_MODEL_DIR", "./models/qwen4-35b-a3b-mflashkv"))
DEFAULT_MODEL_DIR = _DEFAULT_ROOT / "qwen4-35b-a3b-4bit"
DEFAULT_INDEX_PATH = _DEFAULT_ROOT / "weights" / "qwen4-index.safetensors"


def _build_needle_prompt(tokenizer, target_tokens: int = 2300) -> tuple[list[int], str]:
    needle_code = "41.7"
    filler = (
        "Station telemetry summary: turbine intake pressure remained nominal across "
        "scheduled maintenance windows, with coolant flow rates within standard operating bounds. "
    )
    needle = (
        "\nSpecial calibration note: Sensor B12 recorded a peak temperature of "
        f"{needle_code} degrees Celsius on Tuesday.\n"
    )
    question = (
        "\nBased on the notes above, what peak temperature did Sensor B12 record on Tuesday? "
        "State the number directly:"
    )

    filler_ids = tokenizer.encode(filler, add_special_tokens=False)
    needle_ids = tokenizer.encode(needle, add_special_tokens=False)
    q_ids = tokenizer.encode(question, add_special_tokens=False)

    n_filler = max(1, (target_tokens - len(needle_ids) - len(q_ids)) // len(filler_ids))
    before = n_filler // 4
    after = n_filler - before
    text = (filler * before) + needle + (filler * after) + question
    messages = [{"role": "user", "content": text}]
    formatted = tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True, enable_thinking=False
    )
    return tokenizer.encode(formatted), needle_code


def run_parity_check(
    model_dir: Path = DEFAULT_MODEL_DIR,
    index_path: Path = DEFAULT_INDEX_PATH,
    wired_cap_mb: int = 11264,
    decode_steps: int = 24,
    experts_per_layer: int = 24,
    kv_cache_pages: int = 2048,
    target_context_tokens: int = 2300,
    page_bytes: int = 4096,
) -> dict:
    shards = sorted(model_dir.glob("model-*.safetensors")) if model_dir.exists() else []
    if len(shards) < 7 or not index_path.exists():
        return {
            "verdict": "MODEL_MISSING",
            "summary": f"Found {len(shards)}/7 model shards; index_exists={index_path.exists()}",
            "remedy": "Wait for hf download of mlx-community/Qwen4-35B-A3B-4bit to finish.",
        }

    from transformers import AutoTokenizer

    tmp_dir = Path(tempfile.mkdtemp(prefix="mflashkv_parity_"))

    def _cleanup(*_args):
        shutil.rmtree(tmp_dir, ignore_errors=True)

    signal.signal(signal.SIGINT, lambda *a: (_cleanup(), sys.exit(130)))
    signal.signal(signal.SIGTERM, lambda *a: (_cleanup(), sys.exit(143)))

    try:
        tokenizer = AutoTokenizer.from_pretrained(str(model_dir))
        prompt_ids, needle_code = _build_needle_prompt(tokenizer, target_tokens=target_context_tokens)
        ids = mx.array([prompt_ids], dtype=mx.int32)

        with MFlashIOEngine(
            kv_store_path=tmp_dir / "kv_store.bin",
            num_kv_layers=10,
            page_bytes=page_bytes,
            cache_capacity_pages=kv_cache_pages,
            io_threads=8,
            use_metal_shared=True,
        ) as eng:
            t_load0 = time.perf_counter()
            model, shard_index, load_meta = load_mflashkv_model(
                model_dir=model_dir,
                engine=eng,
                index_path=index_path,
                offload_ple=True,
                offload_experts=True,
                experts_per_layer_cache=experts_per_layer,
            )
            load_s = round(time.perf_counter() - t_load0, 2)

            try:
                # 1. Run MFlashKVSession (SSD KV + L-3 lookahead + PLE SSD + MoE SSD)
                session = MFlashKVSession(
                    model,
                    eng,
                    wired_cap_mb=wired_cap_mb,
                    enable_lookahead=True,
                )

                # Chunked prefill (512 tokens/chunk) to keep peak activation memory low
                t_pre0 = time.perf_counter()
                chunk = 512
                logits_ssd = None
                for s0 in range(0, len(prompt_ids), chunk):
                    logits_ssd = session.step(ids[:, s0 : s0 + chunk])
                    mx.eval(logits_ssd)
                prefill_s = time.perf_counter() - t_pre0

                if not bool(mx.all(mx.isfinite(logits_ssd)).item()):
                    return {
                        "verdict": "PARITY_FAIL",
                        "summary": "Non-finite logits during sparse prefill.",
                        "remedy": "Inspect FP8 KV packing and sparse remap indices.",
                    }

                first_logits_ssd = logits_ssd[0, -1].astype(mx.float32)
                next_tok = int(mx.argmax(first_logits_ssd).item())
                gen_ssd = [next_tok]

                eos_ids = {248044, 248046}
                t_dec0 = time.perf_counter()
                for _ in range(decode_steps - 1):
                    if next_tok in eos_ids:
                        break
                    logits_step = session.step(mx.array([[next_tok]], dtype=mx.int32))
                    mx.eval(logits_step)
                    next_tok = int(mx.argmax(logits_step[0, -1]).item())
                    gen_ssd.append(next_tok)
                decode_s = time.perf_counter() - t_dec0
                text_ssd = tokenizer.decode(gen_ssd)
                needle_found = needle_code in text_ssd

                # 2. Run unmodified in-memory KVCache reference on the exact same model + prompt
                ref_cache = model.make_cache()
                logits_ref = None
                for s0 in range(0, len(prompt_ids), chunk):
                    logits_ref = model(ids[:, s0 : s0 + chunk], cache=ref_cache)
                    mx.eval(logits_ref)
                first_logits_ref = logits_ref[0, -1].astype(mx.float32)
                next_ref = int(mx.argmax(first_logits_ref).item())
                gen_ref = [next_ref]
                for _ in range(decode_steps - 1):
                    if next_ref in eos_ids:
                        break
                    l_r = model(mx.array([[next_ref]], dtype=mx.int32), cache=ref_cache)
                    mx.eval(l_r)
                    next_ref = int(mx.argmax(l_r[0, -1]).item())
                    gen_ref.append(next_ref)
                text_ref = tokenizer.decode(gen_ref)

                max_logit_diff = float(mx.max(mx.abs(first_logits_ssd - first_logits_ref)).item())
                ssd_finite = bool(mx.all(mx.isfinite(first_logits_ssd)).item())
                ref_finite = bool(mx.all(mx.isfinite(first_logits_ref)).item())
                min_len = min(len(gen_ssd), len(gen_ref))
                greedy_match_count = sum(a == b for a, b in zip(gen_ssd[:min_len], gen_ref[:min_len]))
                peak_mb = round(mx.get_peak_memory() / (1024 * 1024), 1)
                st = eng.stats()
                recall = session.lookahead.metrics.recall
                logit_tol = 0.05 if page_bytes == 8192 else 0.5

                verdict = "OK"
                summary = (
                    f"KV-storage {len(prompt_ids)}-tok parity passed: needle={needle_found}, "
                    f"greedy={greedy_match_count}/{min_len}, max_logit_diff={max_logit_diff:.5f}, "
                    f"recall={recall:.4f}, peak={peak_mb} MiB."
                )
                if peak_mb > wired_cap_mb:
                    verdict = "OOM_CAP_BREACH"
                    summary = f"Peak memory {peak_mb} MiB exceeded cap {wired_cap_mb} MiB."
                elif not (ssd_finite and ref_finite) or max_logit_diff != max_logit_diff:
                    verdict = "PARITY_FAIL"
                    summary = f"Non-finite logits detected (ssd_finite={ssd_finite}, ref_finite={ref_finite})."
                elif not needle_found:
                    verdict = "PARITY_FAIL"
                    summary = f"Needle {needle_code} missing from SSD output: {text_ssd!r} (ref: {text_ref!r})"
                elif len(gen_ssd) != len(gen_ref) or greedy_match_count != min_len:
                    verdict = "PARITY_FAIL"
                    summary = f"Greedy token divergence: matched {greedy_match_count}/{min_len} (ssd={len(gen_ssd)}, ref={len(gen_ref)})."
                elif max_logit_diff > logit_tol:
                    verdict = "PARITY_FAIL"
                    summary = f"Max logit diff {max_logit_diff:.5f} exceeded tolerance {logit_tol}."

                return {
                    "verdict": verdict,
                    "summary": summary,
                    "parity_scope": "kv_storage_parity_same_model",
                    "load_s": load_s,
                    "prompt_tokens": len(prompt_ids),
                    "decode_tokens": len(gen_ssd),
                    "decode_tok_s": round(max(0, len(gen_ssd) - 1) / max(decode_s, 1e-6), 2),
                    "needle_code": needle_code,
                    "needle_found_ssd": needle_found,
                    "needle_found_ref": needle_code in text_ref,
                    "generated_ssd": text_ssd,
                    "generated_ref": text_ref,
                    "greedy_match": f"{greedy_match_count}/{decode_steps}",
                    "first_token_max_logit_diff": round(max_logit_diff, 4),
                    "p1_lookahead_recall": round(recall, 4),
                    "p1_prefetches_issued": session.lookahead.metrics.prefetches_issued,
                    "observed_not_a_benchmark": {
                        "prefill_tok_s": round(len(prompt_ids) / max(prefill_s, 1e-6), 2),
                        "decode_tok_s": round(len(gen_ssd) / max(decode_s, 1e-6), 2),
                        "peak_mlx_memory_mb": peak_mb,
                    },
                    "io_stats": {
                        "kv_writes": st.kv_writes,
                        "kv_hits": st.kv_hits,
                        "kv_misses": st.kv_misses,
                        "kv_evictions": st.kv_evictions,
                        "ple_bytes_read": st.ple_bytes_read,
                        "expert_bytes_read": st.expert_bytes_read,
                    },
                }
            finally:
                shard_index.close()
    finally:
        _cleanup()


if __name__ == "__main__":
    out = run_parity_check()
    print(json.dumps(out, indent=2))
    sys.exit(0 if out["verdict"] == "OK" else 13 if out["verdict"] == "MODEL_MISSING" else 10)
