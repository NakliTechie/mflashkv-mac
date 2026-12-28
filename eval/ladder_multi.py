"""Run the 3-rung context-scaling ladder (Plain MLX, KV-only SSD, MFlashKV PLE+KV SSD)
N times (default 5) on Apple Silicon, logging every trial incrementally to JSONL and
printing all individual runs plus mean/std summary.
"""

from __future__ import annotations

import argparse
import json
import os
import statistics
import sys
import time
from pathlib import Path

from eval.studio_sweep import DEFAULT_INDEX_PATH, DEFAULT_MODEL_DIR, run_mode

MODES = ["plain_mlx", "mflashkv_kv_only", "mflashkv_full_moe"]
LENGTHS = [32768, 65536, 131072, 262144]


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--start-trial", type=int, default=1)
    p.add_argument("--trials", type=int, default=5)
    p.add_argument("--modes", nargs="+", default=MODES)
    p.add_argument("--lengths", nargs="+", type=int, default=LENGTHS)
    p.add_argument("--kv-cache-pages", type=int, default=131072)
    p.add_argument("--kv-dtype", choices=["bf16", "fp8"], default="bf16")
    p.add_argument("--indexer", choices=["trained", "quest"], default="trained")
    p.add_argument("--decode-steps", type=int, default=16)
    p.add_argument("--model", type=str, default=str(DEFAULT_MODEL_DIR))
    p.add_argument("--index", type=str, default=str(DEFAULT_INDEX_PATH))
    p.add_argument("--jsonl", type=str, default="./ladder_5x_runs.jsonl")
    p.add_argument("--out", type=str, default="./ladder_5x_summary.json")
    p.add_argument("--allow-large-temp", action="store_true", help="Acknowledge >500 MB temporary KV store for >=64K runs")
    args = p.parse_args()

    page_bytes = 4096 if args.kv_dtype == "fp8" else 8192
    est_kv_mb = (max(args.lengths) // 4) * 10 * page_bytes / (1024 * 1024)
    if est_kv_mb > 500 and not args.allow_large_temp:
        print(
            f"[warn] Estimated temp KV store ({est_kv_mb:.0f} MiB) exceeds 500 MiB default cap; "
            "pass --allow-large-temp to proceed.",
            file=sys.stderr,
        )
        return 2

    jsonl_path = Path(args.jsonl)
    all_runs: list[dict] = []
    done_cases: set[tuple] = set()
    if jsonl_path.exists():
        for line in jsonl_path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if line:
                row = json.loads(line)
                all_runs.append(row)
                if not row.get("error"):
                    done_cases.add((
                        row["trial"],
                        row["mode"],
                        row["target_tokens"],
                        row.get("kv_dtype", args.kv_dtype),
                        row.get("indexer", args.indexer),
                        row.get("decode_steps", args.decode_steps),
                    ))

    t_start = time.perf_counter()
    for trial in range(args.start_trial, args.trials + 1):
        print(f"\n================ TRIAL {trial}/{args.trials} ================", flush=True)
        for mode in args.modes:
            rem_lengths = [
                L
                for L in args.lengths
                if (trial, mode, L, args.kv_dtype, args.indexer, args.decode_steps) not in done_cases
            ]
            if not rem_lengths:
                print(f"[skip] trial={trial} mode={mode} already complete in {jsonl_path}", flush=True)
                continue

            def _record(load_s: float, rec: dict, _t=trial, _m=mode) -> None:
                row = {
                    "trial": _t,
                    "mode": _m,
                    "kv_dtype": args.kv_dtype,
                    "indexer": args.indexer,
                    "decode_steps": args.decode_steps,
                    "load_s": load_s,
                    **rec,
                }
                all_runs.append(row)
                if not row.get("error"):
                    done_cases.add((_t, _m, rec["target_tokens"], args.kv_dtype, args.indexer, args.decode_steps))
                with jsonl_path.open("a", encoding="utf-8") as f:
                    f.write(json.dumps(row) + "\n")

            run_mode(
                mode=mode,
                lengths=rem_lengths,
                model_dir=Path(args.model),
                index_path=Path(args.index) if args.indexer == "trained" else None,
                decode_steps=args.decode_steps,
                kv_cache_pages=args.kv_cache_pages,
                page_bytes=4096 if args.kv_dtype == "fp8" else 8192,
                indexer_mode=args.indexer,
                on_case=_record,
            )

    # Aggregate mean and std per (target_tokens, mode) over non-errored trials only
    summary_rows = []
    for length in args.lengths:
        for mode in args.modes:
            subset = [
                r
                for r in all_runs
                if r["target_tokens"] == length
                and r["mode"] == mode
                and not r.get("error")
                and r.get("kv_dtype", args.kv_dtype) == args.kv_dtype
                and r.get("indexer", args.indexer) == args.indexer
            ]
            if not subset:
                continue

            def _mean(k: str) -> float:
                return round(statistics.mean(r[k] for r in subset), 2)

            def _stdev(k: str) -> float:
                return round(statistics.stdev(r[k] for r in subset), 2) if len(subset) > 1 else 0.0

            summary_rows.append(
                {
                    "target_tokens": length,
                    "mode": mode,
                    "trials": len(subset),
                    "passed": f"{sum(1 for r in subset if r['passed'])}/{len(subset)}",
                    "load_s_mean": _mean("load_s"),
                    "load_s_std": _stdev("load_s"),
                    "prefill_tok_s_mean": _mean("prefill_tok_s"),
                    "prefill_tok_s_std": _stdev("prefill_tok_s"),
                    "decode_tok_s_mean": _mean("decode_tok_s"),
                    "decode_tok_s_std": _stdev("decode_tok_s"),
                    "peak_mlx_mb_mean": _mean("peak_mlx_mb"),
                    "peak_mlx_mb_std": _stdev("peak_mlx_mb"),
                    "runs": [
                        {
                            "trial": r["trial"],
                            "load_s": r["load_s"],
                            "prefill_tok_s": r["prefill_tok_s"],
                            "decode_tok_s": r["decode_tok_s"],
                            "peak_mlx_mb": r["peak_mlx_mb"],
                            "passed": r["passed"],
                        }
                        for r in subset
                    ],
                }
            )

    payload = {
        "trials": args.trials,
        "kv_cache_pages": args.kv_cache_pages,
        "total_elapsed_s": round(time.perf_counter() - t_start, 1),
        "summary": summary_rows,
        "all_runs": all_runs,
    }
    Path(args.out).write_text(json.dumps(payload, indent=2) + "\n")
    print("\n=== 5X LADDER SUMMARY ===", flush=True)
    print(json.dumps(summary_rows, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
