"""mflashkv CLI adhering to docs/spec.md §0 Agent Contract and manifest.json."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

VERDICT_EXIT = {
    "OK": 0,
    "PARITY_FAIL": 10,
    "OOM_CAP_BREACH": 11,
    "IO_STALL": 12,
    "MODEL_MISSING": 13,
    "INDETERMINATE": 14,
}

DEFAULT_MODEL_ROOT = Path(
    os.environ.get("MFLASHKV_MODEL_DIR", "./models/qwen4-35b-a3b-mflashkv")
)
REPO_ROOT = Path(__file__).resolve().parent.parent


def _emit(payload: dict, as_json: bool) -> int:
    verdict = payload.get("verdict", "INDETERMINATE")
    code = VERDICT_EXIT.get(verdict, 14)
    if as_json:
        print(json.dumps(payload, indent=2))
    else:
        summary = payload.get("summary", verdict)
        print(f"[{verdict}] {summary}")
        if "remedy" in payload:
            print(f"Remedy: {payload['remedy']}")
    return code


def cmd_status(args: argparse.Namespace) -> int:
    model_root = Path(args.model_dir) if getattr(args, "model_dir", None) else DEFAULT_MODEL_ROOT
    index_path = model_root / "weights" / "qwen4-index.safetensors"
    model_dir = model_root / "qwen4-35b-a3b-4bit"
    dylib_path = REPO_ROOT / "build" / "libmflashkv_io.dylib"
    bench_bin = REPO_ROOT / "build" / "ssd_microbench"

    model_shards = sorted(model_dir.glob("model-*.safetensors")) if model_dir.exists() else []
    missing = []
    if not index_path.exists():
        missing.append(str(index_path))
    if len(model_shards) < 7:
        missing.append(f"{model_dir} ({len(model_shards)}/7 shards)")
    if not dylib_path.exists():
        missing.append(str(dylib_path))

    verdict = "OK" if not missing else "MODEL_MISSING"
    payload = {
        "verdict": verdict,
        "summary": "Ready" if verdict == "OK" else f"Missing: {', '.join(missing)}",
        "io_backend": "pread(F_NOCACHE) -> MTLBuffer(storageModeShared)",
        "wired_cap_mb": 11264,
        "native_dylib": str(dylib_path),
        "native_dylib_exists": dylib_path.exists(),
        "bench_binary_exists": bench_bin.exists(),
        "index_exists": index_path.exists(),
        "model_shards_present": len(model_shards),
        "model_shards_expected": 7,
    }
    if missing:
        payload["remedy"] = (
            "Build build/libmflashkv_io.dylib and set MFLASHKV_MODEL_DIR (or pass --model-dir) "
            "pointing to your downloaded Qwen4-35B-A3B-4bit + qwen4-index.safetensors directory."
        )
    return _emit(payload, args.json)


def cmd_bench_ssd(args: argparse.Namespace) -> int:
    bench_bin = REPO_ROOT / "build" / "ssd_microbench"
    if not bench_bin.exists():
        return _emit(
            {
                "verdict": "INDETERMINATE",
                "summary": "SSD microbenchmark binary not built.",
                "remedy": "clang++ -std=c++20 -O2 -fobjc-arc -framework Foundation -framework Metal bench/ssd_microbench.mm -o build/ssd_microbench",
            },
            args.json,
        )
    cmd = [str(bench_bin)]
    if args.expert_kb:
        cmd.append(str(args.expert_kb))
    if args.kv_pages:
        cmd.append(str(args.kv_pages))
    proc = subprocess.run(cmd, capture_output=True, text=True)
    if proc.returncode != 0:
        return _emit(
            {
                "verdict": "INDETERMINATE",
                "summary": f"ssd_microbench exited {proc.returncode}",
                "stderr": proc.stderr[-500:],
                "remedy": "Check /tmp write permissions and Metal device availability.",
            },
            args.json,
        )
    return _emit(
        {
            "verdict": "OK",
            "summary": "Mixed-load SSD microbenchmark completed.",
            "output": proc.stdout,
        },
        args.json,
    )


def cmd_verify_parity(args: argparse.Namespace) -> int:
    from eval.verify_parity import run_parity_check

    payload = run_parity_check(
        model_dir=Path(args.model),
        index_path=Path(args.index),
        wired_cap_mb=args.wired_cap_mb,
        decode_steps=args.decode_steps,
        page_bytes=args.page_bytes,
    )
    return _emit(payload, args.json)


def cmd_benchmark(args: argparse.Namespace) -> int:
    from eval.benchmark import run_benchmark

    payload = run_benchmark(
        split_name=args.split,
        model_dir=Path(args.model),
        index_path=Path(args.index),
        wired_cap_mb=args.wired_cap_mb,
        experts_per_layer=args.experts_per_layer,
        kv_cache_pages=args.kv_cache_pages,
        page_bytes=args.page_bytes,
        prefill_chunk=args.prefill_chunk,
        run_in_memory_baseline=not args.no_baseline,
    )
    return _emit(payload, args.json)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="mflashkv")
    sub = parser.add_subparsers(dest="command", required=True)

    p_status = sub.add_parser("status", help="Single perception act")
    p_status.add_argument("--model-dir", default=None)
    p_status.add_argument("--json", action="store_true")
    p_status.set_defaults(func=cmd_status)

    p_bench = sub.add_parser("bench-ssd", help="Run mixed-load SSD contention microbenchmark")
    p_bench.add_argument("--expert-kb", type=int, default=0)
    p_bench.add_argument("--kv-pages", type=int, default=0)
    p_bench.add_argument("--json", action="store_true")
    p_bench.set_defaults(func=cmd_bench_ssd)

    p_parity = sub.add_parser("verify-parity", help="Run fail-closed parity check on Qwen4-35B-A3B")
    p_parity.add_argument("--model", default=str(DEFAULT_MODEL_ROOT / "qwen4-35b-a3b-4bit"))
    p_parity.add_argument("--index", default=str(DEFAULT_MODEL_ROOT / "weights" / "qwen4-index.safetensors"))
    p_parity.add_argument("--wired-cap-mb", type=int, default=11264)
    p_parity.add_argument("--decode-steps", type=int, default=24)
    p_parity.add_argument("--page-bytes", type=int, default=8192, choices=[4096, 8192])
    p_parity.add_argument("--json", action="store_true")
    p_parity.set_defaults(func=cmd_verify_parity)

    p_bmark = sub.add_parser("benchmark", help="Run locked dev/lockbox benchmark")
    p_bmark.add_argument("--split", choices=["dev", "lockbox"], default="dev")
    p_bmark.add_argument("--model", default=str(DEFAULT_MODEL_ROOT / "qwen4-35b-a3b-4bit"))
    p_bmark.add_argument("--index", default=str(DEFAULT_MODEL_ROOT / "weights" / "qwen4-index.safetensors"))
    p_bmark.add_argument("--experts-per-layer", type=int, default=56)
    p_bmark.add_argument("--kv-cache-pages", type=int, default=8192)
    p_bmark.add_argument("--page-bytes", type=int, default=8192, choices=[4096, 8192])
    p_bmark.add_argument("--prefill-chunk", type=int, default=1024)
    p_bmark.add_argument("--wired-cap-mb", type=int, default=11264)
    p_bmark.add_argument("--no-baseline", action="store_true")
    p_bmark.add_argument("--json", action="store_true")
    p_bmark.set_defaults(func=cmd_benchmark)

    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
