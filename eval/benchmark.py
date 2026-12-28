"""Benchmark harness for mflashkv-mac (locked dev & lockbox splits).

Measures on Apple Silicon:
  - Prefill tok/s, Decode tok/s, TTFT (s)
  - Peak MLX GPU memory (MiB) under the 11 GiB wired cap
  - L-3 lookahead recall, Expert LRU hit rate, KV LRU hit/miss/eviction counts
  - Needle retrieval accuracy on deterministic dev and lockbox splits
  - Comparison against in-memory KVCache baseline (where it fits)

All temporary KV store files live in one temp directory (< 500 MB) deleted on exit.
"""

from __future__ import annotations

import argparse
import hashlib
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
EOS_IDS = {248044, 248046}

# Locked deterministic dev and lockbox benchmark cases
SPLITS = {
    "dev": [
        {
            "id": "dev_2500_sensor",
            "target_tokens": 2500,
            "depth_frac": 0.25,
            "filler": (
                "Station telemetry summary: turbine intake pressure remained nominal across "
                "scheduled maintenance windows, with coolant flow rates within standard operating bounds. "
            ),
            "needle": "\nSpecial calibration note: Sensor B12 recorded a peak temperature of 41.7 degrees Celsius on Tuesday.\n",
            "question": "\nBased on the notes above, what peak temperature did Sensor B12 record on Tuesday? State the number directly:",
            "expected": "41.7",
        },
        {
            "id": "dev_8192_bridge",
            "target_tokens": 8192,
            "depth_frac": 0.40,
            "filler": (
                "Civil inspection log: expansion joint clearances along the north viaduct matched "
                "seasonal thermal projections, and deck drainage channels remained unobstructed. "
            ),
            "needle": "\nInspection amendment: Pier 14 load cell registered a maximum tension of 682.4 kilonewtons during the morning freight crossing.\n",
            "question": "\nAccording to the inspection amendment, what maximum tension did the Pier 14 load cell register? State the number directly:",
            "expected": "682.4",
        },
    ],
    "lockbox": [
        {
            "id": "lockbox_3072_hydro",
            "target_tokens": 3072,
            "depth_frac": 0.30,
            "filler": (
                "Hydrology bulletin: reservoir inflow rates stayed consistent with weekly snowmelt "
                "models, and spillway gate sensors reported steady baseline readings throughout the shift. "
            ),
            "needle": "\nField addendum: Gauge W7 measured a dissolved oxygen level of 9.34 milligrams per liter at dawn.\n",
            "question": "\nFrom the field addendum, what dissolved oxygen level did Gauge W7 measure at dawn? State the number directly:",
            "expected": "9.34",
        },
        {
            "id": "lockbox_8192_optics",
            "target_tokens": 8192,
            "depth_frac": 0.60,
            "filler": (
                "Observatory status note: dome humidity remained below threshold and primary mirror "
                "cooling fans maintained thermal equilibrium with ambient mountain air. "
            ),
            "needle": "\nCalibration addendum: Spectrometer channel C4 peaked at a wavelength of 532.8 nanometers during the reference sweep.\n",
            "question": "\nAccording to the calibration addendum, at what wavelength did spectrometer channel C4 peak? State the number directly:",
            "expected": "532.8",
        },
    ],
}


def split_sha256(split_name: str) -> str:
    canonical = json.dumps(SPLITS[split_name], sort_keys=True).encode("utf-8")
    return hashlib.sha256(canonical).hexdigest()


def build_prompt_ids(tokenizer, case: dict) -> list[int]:
    filler_ids = tokenizer.encode(case["filler"], add_special_tokens=False)
    needle_ids = tokenizer.encode(case["needle"], add_special_tokens=False)
    q_ids = tokenizer.encode(case["question"], add_special_tokens=False)
    n_filler = max(1, (case["target_tokens"] - len(needle_ids) - len(q_ids)) // len(filler_ids))
    before = int(n_filler * case["depth_frac"])
    after = n_filler - before
    text = (case["filler"] * before) + case["needle"] + (case["filler"] * after) + case["question"]
    formatted = tokenizer.apply_chat_template(
        [{"role": "user", "content": text}],
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=False,
    )
    return tokenizer.encode(formatted)


def run_benchmark(
    split_name: str = "dev",
    model_dir: Path = DEFAULT_MODEL_DIR,
    index_path: Path = DEFAULT_INDEX_PATH,
    wired_cap_mb: int = 11264,
    experts_per_layer: int = 24,
    kv_cache_pages: int = 4096,
    page_bytes: int = 8192,
    decode_steps: int = 24,
    prefill_chunk: int = 512,
    run_in_memory_baseline: bool = True,
    max_cases: int | None = None,
) -> dict:
    from transformers import AutoTokenizer

    cases = SPLITS[split_name][:max_cases] if max_cases else SPLITS[split_name]
    tmp_dir = Path(tempfile.mkdtemp(prefix=f"mflashkv_bench_{split_name}_"))

    def _cleanup(*_args):
        shutil.rmtree(tmp_dir, ignore_errors=True)

    signal.signal(signal.SIGINT, lambda *a: (_cleanup(), sys.exit(130)))
    signal.signal(signal.SIGTERM, lambda *a: (_cleanup(), sys.exit(143)))

    try:
        tokenizer = AutoTokenizer.from_pretrained(str(model_dir))
        t_load0 = time.perf_counter()

        with MFlashIOEngine(
            kv_store_path=tmp_dir / "kv_store.bin",
            num_kv_layers=10,
            page_bytes=page_bytes,
            cache_capacity_pages=kv_cache_pages,
            io_threads=8,
            use_metal_shared=True,
        ) as eng:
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
                case_results = []
                for case in cases:
                    prompt_ids = build_prompt_ids(tokenizer, case)
                    ids = mx.array([prompt_ids], dtype=mx.int32)
                    mx.reset_peak_memory()

                    # Reset expert stats across all layers
                    for layer in model.model.layers:
                        if hasattr(layer.mlp, "store"):
                            st_e = layer.mlp.store.stats
                            st_e.hits = st_e.misses = st_e.evictions = 0
                            st_e.prefetch_issued = st_e.prefetch_skipped_no_evict = 0

                    st_before = eng.stats()
                    session = MFlashKVSession(
                        model,
                        eng,
                        wired_cap_mb=wired_cap_mb,
                        enable_lookahead=True,
                    )

                    t_pre0 = time.perf_counter()
                    logits = None
                    for s0 in range(0, len(prompt_ids), prefill_chunk):
                        logits = session.step(ids[:, s0 : s0 + prefill_chunk])
                        mx.eval(logits)
                    ttft_s = time.perf_counter() - t_pre0

                    next_tok = int(mx.argmax(logits[0, -1]).item())
                    gen_ssd = [next_tok]

                    t_dec0 = time.perf_counter()
                    for _ in range(decode_steps - 1):
                        if next_tok in EOS_IDS:
                            break
                        l_s = session.step(mx.array([[next_tok]], dtype=mx.int32))
                        mx.eval(l_s)
                        next_tok = int(mx.argmax(l_s[0, -1]).item())
                        gen_ssd.append(next_tok)
                    decode_s = time.perf_counter() - t_dec0
                    peak_ssd_mb = round(mx.get_peak_memory() / (1024 * 1024), 1)

                    st_after = eng.stats()
                    exp_hits = sum(
                        layer.mlp.store.stats.hits
                        for layer in model.model.layers
                        if hasattr(layer.mlp, "store")
                    )
                    exp_misses = sum(
                        layer.mlp.store.stats.misses
                        for layer in model.model.layers
                        if hasattr(layer.mlp, "store")
                    )
                    exp_hit_rate = exp_hits / max(exp_hits + exp_misses, 1)

                    txt_ssd = tokenizer.decode(gen_ssd)
                    passed = case["expected"] in txt_ssd

                    entry = {
                        "id": case["id"],
                        "prompt_tokens": len(prompt_ids),
                        "decode_tokens": len(gen_ssd),
                        "passed": passed,
                        "ttft_s": round(ttft_s, 2),
                        "prefill_tok_s": round(len(prompt_ids) / max(ttft_s, 1e-6), 2),
                        "decode_tok_s": round(max(0, len(gen_ssd) - 1) / max(decode_s, 1e-6), 2),
                        "peak_mlx_mb": peak_ssd_mb,
                        "l3_recall": round(session.lookahead.metrics.recall, 4),
                        "expert_lru_hit_rate": round(exp_hit_rate, 4),
                        "kv_hits": st_after.kv_hits - st_before.kv_hits,
                        "kv_misses": st_after.kv_misses - st_before.kv_misses,
                        "kv_evictions": st_after.kv_evictions - st_before.kv_evictions,
                        "io_wait_ms": round((st_after.total_wait_us - st_before.total_wait_us) / 1000.0, 2),
                        "expert_gb_read": round((st_after.expert_bytes_read - st_before.expert_bytes_read) / 1e9, 2),
                    }
                    # Keep lockbox output bounded (no raw failing text leaked for lockbox)
                    if split_name == "dev":
                        entry["generated_text"] = txt_ssd

                    # Optional in-memory KVCache baseline on the same patched model (KV-storage parity)
                    if run_in_memory_baseline and len(prompt_ids) <= 4096:
                        del session
                        __import__("gc").collect()
                        mx.clear_cache()
                        mx.reset_peak_memory()
                        ref_cache = model.make_cache()
                        t_r0 = time.perf_counter()
                        l_r = None
                        for s0 in range(0, len(prompt_ids), prefill_chunk):
                            l_r = model(ids[:, s0 : s0 + prefill_chunk], cache=ref_cache)
                            mx.eval(l_r)
                        ref_ttft_s = time.perf_counter() - t_r0
                        nt_r = int(mx.argmax(l_r[0, -1]).item())
                        gen_ref = [nt_r]
                        t_rd0 = time.perf_counter()
                        for _ in range(decode_steps - 1):
                            if nt_r in EOS_IDS:
                                break
                            l_r = model(mx.array([[nt_r]], dtype=mx.int32), cache=ref_cache)
                            mx.eval(l_r)
                            nt_r = int(mx.argmax(l_r[0, -1]).item())
                            gen_ref.append(nt_r)
                        ref_dec_s = time.perf_counter() - t_rd0
                        ref_peak_mb = round(mx.get_peak_memory() / (1024 * 1024), 1)
                        min_l = min(len(gen_ssd), len(gen_ref))
                        entry["in_mem_kv_baseline"] = {
                            "ttft_s": round(ref_ttft_s, 2),
                            "prefill_tok_s": round(len(prompt_ids) / max(ref_ttft_s, 1e-6), 2),
                            "decode_tok_s": round(len(gen_ref) / max(ref_dec_s, 1e-6), 2),
                            "peak_mlx_mb": ref_peak_mb,
                            "greedy_match": f"{sum(a==b for a,b in zip(gen_ssd[:min_l], gen_ref[:min_l]))}/{min_l}",
                            "passed": case["expected"] in tokenizer.decode(gen_ref),
                        }

                    case_results.append(entry)

                n_pass = sum(1 for c in case_results if c["passed"])
                max_peak = max(c["peak_mlx_mb"] for c in case_results)
                verdict = "OK"
                if wired_cap_mb > 0 and max_peak > wired_cap_mb:
                    verdict = "OOM_CAP_BREACH"
                elif n_pass < len(case_results):
                    verdict = "PARITY_FAIL"

                return {
                    "verdict": verdict,
                    "split": split_name,
                    "split_sha256": split_sha256(split_name),
                    "config": {
                        "wired_cap_mb": wired_cap_mb,
                        "experts_per_layer": experts_per_layer,
                        "kv_cache_pages": kv_cache_pages,
                        "page_bytes": page_bytes,
                        "prefill_chunk": prefill_chunk,
                    },
                    "load_s": load_s,
                    "passed_count": f"{n_pass}/{len(case_results)}",
                    "max_peak_mlx_mb": max_peak,
                    "cases": case_results,
                }
            finally:
                shard_index.close()
    finally:
        _cleanup()


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--split", choices=["dev", "lockbox"], default="dev")
    p.add_argument("--model", type=str, default=str(DEFAULT_MODEL_DIR))
    p.add_argument("--index", type=str, default=str(DEFAULT_INDEX_PATH))
    p.add_argument("--experts-per-layer", type=int, default=56)
    p.add_argument("--kv-cache-pages", type=int, default=8192)
    p.add_argument("--page-bytes", type=int, default=8192, choices=[4096, 8192])
    p.add_argument("--wired-cap-mb", type=int, default=11264)
    p.add_argument("--decode-steps", type=int, default=24)
    p.add_argument("--prefill-chunk", type=int, default=1024)
    p.add_argument("--no-baseline", action="store_true")
    p.add_argument("--out", type=str, default="")
    args = p.parse_args()

    res = run_benchmark(
        split_name=args.split,
        model_dir=Path(args.model),
        index_path=Path(args.index),
        wired_cap_mb=args.wired_cap_mb,
        experts_per_layer=args.experts_per_layer,
        kv_cache_pages=args.kv_cache_pages,
        page_bytes=args.page_bytes,
        decode_steps=args.decode_steps,
        prefill_chunk=args.prefill_chunk,
        run_in_memory_baseline=not args.no_baseline,
    )
    txt = json.dumps(res, indent=2)
    if args.out:
        out_p = Path(args.out)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(txt + "\n")
    print(txt)
    return 0 if res["verdict"] == "OK" else 10


if __name__ == "__main__":
    sys.exit(main())
