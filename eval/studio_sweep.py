"""Context-length sweep (8K, 32K, 64K, 128K) comparing plain MLX (all in RAM)
vs. MFlashKV (SSD KV + SSD PLE + resident or streamed MoE) on Apple Silicon.

Runs each mode in its own clean load/cache cycle and prints per-case JSON lines
so progress is visible immediately. All temp KV files live in one temp dir deleted on exit.
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import shutil
import signal
import sys
import tempfile
import time
from pathlib import Path

import mlx.core as mx

from mflashkv.io_engine import MFlashIOEngine
from mflashkv.runtime import MFlashKVSession, load_mflashkv_model

_DEFAULT_ROOT = Path(os.environ.get("MFLASHKV_MODEL_DIR", "./models/qwen4-35b-a3b-mflashkv"))
DEFAULT_MODEL_DIR = _DEFAULT_ROOT / "qwen4-35b-a3b-4bit"
DEFAULT_INDEX_PATH = _DEFAULT_ROOT / "weights" / "qwen4-index.safetensors"
EOS_IDS = {248044, 248046}


def build_needle_ids(tokenizer, target_tokens: int, code: str) -> list[int]:
    filler = (
        "Telemetry archive entry: coolant loop pressure, turbine shaft vibration, and "
        "substation bus voltage remained within nominal tolerances during the routine check. "
    )
    needle = f"\nCalibration amendment: Sensor K9 recorded a peak reading of {code} pascals on Thursday.\n"
    question = "\nBased on the calibration amendment above, what peak reading did Sensor K9 record on Thursday? Answer with only the number:"
    f_ids = tokenizer.encode(filler, add_special_tokens=False)
    n_ids = tokenizer.encode(needle, add_special_tokens=False)
    q_ids = tokenizer.encode(question, add_special_tokens=False)
    n_rep = max(1, (target_tokens - len(n_ids) - len(q_ids)) // len(f_ids))
    before = n_rep // 3
    after = n_rep - before
    text = (filler * before) + needle + (filler * after) + question
    formatted = tokenizer.apply_chat_template(
        [{"role": "user", "content": text}],
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=False,
    )
    return tokenizer.encode(formatted)


def run_mode(
    mode: str,
    lengths: list[int],
    model_dir: Path,
    index_path: Path,
    decode_steps: int = 16,
    prefill_chunk: int = 1024,
    kv_cache_pages: int = 16384,
    page_bytes: int = 8192,
    indexer_mode: str = "trained",
    on_case=None,
) -> dict:
    """Modes:
      - 'plain_mlx': stock MLX, everything in RAM (weights + PLE + in-memory KVCache)
      - 'mflashkv_kv_only': all weights + PLE in RAM, only cold KV pages on SSD
      - 'mflashkv_full_moe': 256 experts in RAM, PLE + cold KV on SSD
      - 'mflashkv_stream_moe': 56 experts/layer LRU + PLE + cold KV on SSD (low-RAM mode)
    """
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(str(model_dir))
    tmp_dir = Path(tempfile.mkdtemp(prefix=f"mflashkv_sweep_{mode}_"))

    def _cleanup(*_args):
        shutil.rmtree(tmp_dir, ignore_errors=True)

    signal.signal(signal.SIGINT, lambda *a: (_cleanup(), sys.exit(130)))
    signal.signal(signal.SIGTERM, lambda *a: (_cleanup(), sys.exit(143)))

    try:
        info = mx.device_info()
        max_ws = int(info.get("max_recommended_working_set_size", 0))
        if max_ws > 0 and hasattr(mx, "set_wired_limit"):
            mx.set_wired_limit(max_ws)

        mx.reset_peak_memory()
        t_load0 = time.perf_counter()

        offload_ple = mode in ("mflashkv_full_moe", "mflashkv_stream_moe")
        offload_experts = mode in ("mflashkv_full_moe", "mflashkv_stream_moe")
        experts_cap = 256 if mode == "mflashkv_full_moe" else 56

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
                index_path=index_path if mode != "plain_mlx" else None,
                offload_ple=offload_ple,
                offload_experts=offload_experts,
                experts_per_layer_cache=experts_cap,
            )
            load_s = round(time.perf_counter() - t_load0, 2)
            load_mem_mb = round(mx.get_active_memory() / (1024 * 1024), 1)
            print(
                f"[{mode}] loaded in {load_s}s, active_ram={load_mem_mb} MiB",
                flush=True,
            )

            results = []
            try:
                for i, length in enumerate(lengths):
                    code = f"{410 + i * 37}.{3 + i}"
                    prompt_ids = build_needle_ids(tokenizer, length, code)
                    ids = mx.array([prompt_ids], dtype=mx.int32)
                    mx.reset_peak_memory()
                    st_before = eng.stats()

                    try:
                        if mode == "plain_mlx":
                            cache = model.make_cache()
                            t_pre0 = time.perf_counter()
                            logits = None
                            for s0 in range(0, len(prompt_ids), prefill_chunk):
                                logits = model(ids[:, s0 : s0 + prefill_chunk], cache=cache)
                                mx.eval(logits)
                            ttft_s = time.perf_counter() - t_pre0
                            nt = int(mx.argmax(logits[0, -1]).item())
                            gen = [nt]
                            t_dec0 = time.perf_counter()
                            for _ in range(decode_steps - 1):
                                if nt in EOS_IDS:
                                    break
                                logits = model(mx.array([[nt]], dtype=mx.int32), cache=cache)
                                mx.eval(logits)
                                nt = int(mx.argmax(logits[0, -1]).item())
                                gen.append(nt)
                            dec_s = time.perf_counter() - t_dec0
                            del cache
                        else:
                            session = MFlashKVSession(
                                model,
                                eng,
                                wired_cap_mb=0,
                                enable_lookahead=(indexer_mode == "trained"),
                                indexer_mode=indexer_mode,
                            )
                            t_pre0 = time.perf_counter()
                            logits = None
                            for s0 in range(0, len(prompt_ids), prefill_chunk):
                                logits = session.step(ids[:, s0 : s0 + prefill_chunk])
                                mx.eval(logits)
                            ttft_s = time.perf_counter() - t_pre0
                            nt = int(mx.argmax(logits[0, -1]).item())
                            gen = [nt]
                            t_dec0 = time.perf_counter()
                            for _ in range(decode_steps - 1):
                                if nt in EOS_IDS:
                                    break
                                logits = session.step(mx.array([[nt]], dtype=mx.int32))
                                mx.eval(logits)
                                nt = int(mx.argmax(logits[0, -1]).item())
                                gen.append(nt)
                            dec_s = time.perf_counter() - t_dec0
                            del session

                        peak_mb = round(mx.get_peak_memory() / (1024 * 1024), 1)
                        st_after = eng.stats()
                        txt = tokenizer.decode(gen)
                        passed = code in txt
                        rec = {
                            "mode": mode,
                            "target_tokens": length,
                            "prompt_tokens": len(prompt_ids),
                            "decode_tokens": len(gen),
                            "passed": passed,
                            "ttft_s": round(ttft_s, 2),
                            "prefill_tok_s": round(len(prompt_ids) / max(ttft_s, 1e-6), 2),
                            "decode_tok_s": round(max(0, len(gen) - 1) / max(dec_s, 1e-6), 2),
                            "peak_mlx_mb": peak_mb,
                            "kv_misses": st_after.kv_misses - st_before.kv_misses,
                            "io_wait_ms": round((st_after.total_wait_us - st_before.total_wait_us) / 1000.0, 1),
                        }
                    except Exception as exc:
                        rec = {
                            "mode": mode,
                            "target_tokens": length,
                            "prompt_tokens": len(prompt_ids),
                            "decode_tokens": 0,
                            "passed": False,
                            "ttft_s": 0.0,
                            "prefill_tok_s": 0.0,
                            "decode_tok_s": 0.0,
                            "peak_mlx_mb": round(mx.get_peak_memory() / (1024 * 1024), 1),
                            "kv_misses": 0,
                            "io_wait_ms": 0.0,
                            "error": f"{type(exc).__name__}: {exc}",
                        }
                    results.append(rec)
                    print(json.dumps(rec), flush=True)
                    if on_case is not None:
                        on_case(load_s, rec)
                    gc.collect()
                    mx.clear_cache()
            finally:
                shard_index.close()

        del model
        gc.collect()
        mx.clear_cache()
        return {"mode": mode, "load_s": load_s, "load_mem_mb": load_mem_mb, "cases": results}
    finally:
        _cleanup()


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument(
        "--modes",
        nargs="+",
        default=["plain_mlx", "mflashkv_kv_only", "mflashkv_full_moe"],
        choices=["plain_mlx", "mflashkv_kv_only", "mflashkv_full_moe", "mflashkv_stream_moe"],
    )
    p.add_argument("--lengths", nargs="+", type=int, default=[8192, 32768, 65536])
    p.add_argument("--model", type=str, default=str(DEFAULT_MODEL_DIR))
    p.add_argument("--index", type=str, default=str(DEFAULT_INDEX_PATH))
    p.add_argument("--decode-steps", type=int, default=16)
    p.add_argument("--kv-cache-pages", type=int, default=16384)
    p.add_argument("--out", type=str, default="")
    args = p.parse_args()

    out = {"modes": []}
    for m in args.modes:
        out["modes"].append(
            run_mode(
                mode=m,
                lengths=args.lengths,
                model_dir=Path(args.model),
                index_path=Path(args.index),
                decode_steps=args.decode_steps,
                kv_cache_pages=args.kv_cache_pages,
            )
        )
    txt = json.dumps(out, indent=2)
    if args.out:
        Path(args.out).write_text(txt + "\n")
    print("=== SUMMARY ===")
    print(txt)
    return 0


if __name__ == "__main__":
    sys.exit(main())
