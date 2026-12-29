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
    from mflashkv.io_engine import MFlashIOEngine, _default_lib_path

    model_root = Path(args.model_dir) if getattr(args, "model_dir", None) else DEFAULT_MODEL_ROOT
    index_path = model_root / "weights" / "qwen4-index.safetensors"
    model_dir = model_root / "qwen4-35b-a3b-4bit"
    dylib_path = _default_lib_path()
    bench_bin = REPO_ROOT / "build" / "ssd_microbench"
    thermal = MFlashIOEngine.thermal_state(dylib_path) if dylib_path.exists() else "unknown"
    storage = MFlashIOEngine.probe_storage_tier(model_root if model_root.exists() else Path.cwd())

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
        "io_backend": "pread(O_RDONLY+F_NOCACHE) -> MTLBuffer(storageModeShared)",
        "thermal_state": thermal,
        "storage_tier": storage,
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


def cmd_generate(args: argparse.Namespace) -> int:
    from mflashkv.server import MFlashRunner

    try:
        runner = MFlashRunner(
            model_dir=args.model,
            index_path=args.index,
            kv_dtype=args.kv_dtype,
            indexer_mode=args.indexer,
            kv_cache_mb=args.kv_cache_mb,
            experts_per_layer=args.experts_per_layer,
            wired_cap_mb=args.wired_cap_mb,
            speculative=args.speculative,
            encrypt_pages=args.encrypt_kv,
            session_dir=args.session_dir,
            kv_store_dir=args.kv_store_dir,
            use_cpp_ops=not args.no_cpp_ops,
            ram_budget_gb=args.ram_budget_gb,
            writeback=not args.write_through,
        )
    except FileNotFoundError as exc:
        return _emit(
            {
                "verdict": "MODEL_MISSING",
                "summary": str(exc),
                "remedy": (
                    "Download Qwen4-35B-A3B-4bit per README.md, or pass any mlx-lm Hugging Face model "
                    "(e.g. mflashkv generate --model mlx-community/Qwen3-4B-4bit --prompt 'Hello')."
                ),
            },
            as_json=args.json,
        )
    try:
        if args.json:
            text, stats = runner.generate(
                args.prompt,
                max_tokens=args.max_tokens,
                temperature=args.temperature,
                session_id=args.session_id,
            )
            return _emit(
                {"verdict": "OK", "model": runner.model_name, "text": text, "stats": stats},
                as_json=True,
            )
        final_stats: dict = {}
        for delta, stats in runner.stream_generate(
            args.prompt,
            max_tokens=args.max_tokens,
            temperature=args.temperature,
            session_id=args.session_id,
        ):
            if delta:
                print(delta, end="", flush=True)
            if stats is not None:
                final_stats = stats
        print(
            f"\n\n[{final_stats.get('prompt_tokens', 0)} prompt tok @ "
            f"{final_stats.get('prefill_tok_s', 0)} tok/s | "
            f"{final_stats.get('completion_tokens', 0)} gen tok @ "
            f"{final_stats.get('decode_tok_s', 0)} tok/s | "
            f"peak GPU {final_stats.get('peak_gpu_mb', 0)} MiB]",
            file=sys.stderr,
        )
        return 0
    finally:
        runner.close()


def cmd_serve(args: argparse.Namespace) -> int:
    from mflashkv.server import MFlashRunner, make_openai_server

    try:
        runner = MFlashRunner(
            model_dir=args.model,
            index_path=args.index,
            kv_dtype=args.kv_dtype,
            indexer_mode=args.indexer,
            kv_cache_mb=args.kv_cache_mb,
            experts_per_layer=args.experts_per_layer,
            wired_cap_mb=args.wired_cap_mb,
            speculative=args.speculative,
            encrypt_pages=args.encrypt_kv,
            session_dir=args.session_dir,
            max_sessions=args.max_sessions,
            kv_store_dir=args.kv_store_dir,
            use_cpp_ops=not args.no_cpp_ops,
            ram_budget_gb=args.ram_budget_gb,
            writeback=not args.write_through,
        )
    except FileNotFoundError as exc:
        return _emit(
            {
                "verdict": "MODEL_MISSING",
                "summary": str(exc),
                "remedy": (
                    "Download Qwen4-35B-A3B-4bit per README.md, or pass any mlx-lm Hugging Face model "
                    "(e.g. mlx-nvme serve --model mlx-community/Qwen3-4B-4bit --port 8080)."
                ),
            },
            as_json=getattr(args, "json", False),
        )
    srv = make_openai_server(runner, host=args.host, port=args.port)
    print(
        f"[mflashkv serve] listening on http://{args.host}:{args.port} "
        f"(model={runner.model_name}, kv={runner.kv_dtype}, indexer={runner.indexer_mode}, load={runner.load_s}s)",
        flush=True,
    )
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        srv.server_close()
        runner.close()
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="mlx-nvme")
    sub = parser.add_subparsers(dest="command", required=True)

    p_status = sub.add_parser("status", help="Check native libraries, hardware budget, and model readiness")
    p_status.add_argument("--model-dir", default=None, help="Path to downloaded Qwen4 model root")
    p_status.add_argument("--json", action="store_true", help="Output machine-readable JSON")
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

    p_bmark = sub.add_parser("benchmark", help="Run throughput, memory, and needle-retrieval benchmark")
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

    p_gen = sub.add_parser("generate", help="Generate text from Qwen4 or any mlx-lm GQA model with NVMe KV")
    p_gen.add_argument("--model", default=str(DEFAULT_MODEL_ROOT / "qwen4-35b-a3b-4bit"), help="Local model dir or Hugging Face repo ID")
    p_gen.add_argument("--index", default=str(DEFAULT_MODEL_ROOT / "weights" / "qwen4-index.safetensors"), help="Path to qwen4-index.safetensors (optional with --indexer quest)")
    p_gen.add_argument("--prompt", required=True, help="Input prompt text")
    p_gen.add_argument("--max-tokens", type=int, default=128, help="Max tokens to generate")
    p_gen.add_argument("--temperature", type=float, default=0.0, help="Sampling temperature (0 = greedy)")
    p_gen.add_argument("--kv-dtype", choices=["bf16", "fp8", "bc5", "phase2", "phase1.5"], default="bf16", help="KV format: bf16 (16b), fp8 (8b), Metal TMU bc5 (4b), or PhaseAttn phase2 (2b) / phase1.5 (1.5b)")
    p_gen.add_argument("--ane-sidecar", default=None, help="Optional path to a 4 KiB PreCog-kv ANE seqlock mmap file (ephemeral per-turn routing; never touches --session-dir)")
    p_gen.add_argument("--indexer", choices=["trained", "quest"], default="trained", help="Sparse KV selector: trained L-3 or training-free Quest")
    p_gen.add_argument("--kv-cache-mb", type=int, default=1024, help="In-RAM KV LRU pool size in MiB")
    p_gen.add_argument("--experts-per-layer", type=int, default=256, help="Resident MoE experts per layer (56 for 16-24 GB Macs, 256 for 64 GB)")
    p_gen.add_argument("--wired-cap-mb", type=int, default=0, help="Metal wired RAM cap in MiB (0 = uncapped)")
    p_gen.add_argument("--speculative", action="store_true", help="Enable lossless K=4 prompt-lookup speculative verify (greedy)")
    p_gen.add_argument("--encrypt-kv", action="store_true", help="AES-256-CTR encrypt KV pages on NVMe and crypto-shred key on exit")
    p_gen.add_argument("--session-dir", default=None, help="Directory for persistent NVMe KV sessions across restarts")
    p_gen.add_argument("--kv-store-dir", default=None, help="Optional scratch directory for writable KV files (e.g. external NVMe to save internal SSD wear)")
    p_gen.add_argument("--write-through", action="store_true", help="Disable write-back RAM spill gate and write every KV page immediately to NVMe")
    p_gen.add_argument("--session-id", default="default", help="Session ID for persistent KV prefix reuse")
    p_gen.add_argument("--no-cpp-ops", action="store_true", help="Disable C++20 MLX ops in GenericSSDKVCache (v0.3 Python fallback)")
    p_gen.add_argument("--ram-budget-gb", type=float, default=0.0, help="Explicit Metal RAM + KV pool budget in GiB (0 = auto)")
    p_gen.add_argument("--json", action="store_true", help="Output JSON response with stats")
    p_gen.set_defaults(func=cmd_generate)

    p_srv = sub.add_parser("serve", help="Start local OpenAI-compatible HTTP server (/v1/chat/completions)")
    p_srv.add_argument("--model", default=str(DEFAULT_MODEL_ROOT / "qwen4-35b-a3b-4bit"), help="Local model dir or Hugging Face repo ID")
    p_srv.add_argument("--index", default=str(DEFAULT_MODEL_ROOT / "weights" / "qwen4-index.safetensors"), help="Path to qwen4-index.safetensors (optional with --indexer quest)")
    p_srv.add_argument("--host", default="127.0.0.1", help="Bind host (default 127.0.0.1)")
    p_srv.add_argument("--port", type=int, default=8080, help="Bind port (default 8080)")
    p_srv.add_argument("--kv-dtype", choices=["bf16", "fp8", "bc5", "phase2", "phase1.5"], default="bf16", help="KV format: bf16 (16b), fp8 (8b), Metal TMU bc5 (4b), or PhaseAttn phase2 (2b) / phase1.5 (1.5b)")
    p_srv.add_argument("--ane-sidecar", default=None, help="Optional path to a 4 KiB PreCog-kv ANE seqlock mmap file (ephemeral per-turn routing; never touches --session-dir)")
    p_srv.add_argument("--indexer", choices=["trained", "quest"], default="trained", help="Sparse KV selector: trained L-3 or training-free Quest")
    p_srv.add_argument("--kv-cache-mb", type=int, default=1024, help="In-RAM KV LRU pool size in MiB")
    p_srv.add_argument("--experts-per-layer", type=int, default=256, help="Resident MoE experts per layer (56 for 16-24 GB Macs, 256 for 64 GB)")
    p_srv.add_argument("--wired-cap-mb", type=int, default=0, help="Metal wired RAM cap in MiB (0 = uncapped)")
    p_srv.add_argument("--speculative", action="store_true", help="Enable lossless K=4 prompt-lookup speculative verify")
    p_srv.add_argument("--encrypt-kv", action="store_true", help="AES-256-CTR encrypt KV pages on NVMe and crypto-shred key on exit")
    p_srv.add_argument("--session-dir", default=None, help="Directory for persistent NVMe KV sessions across restarts")
    p_srv.add_argument("--kv-store-dir", default=None, help="Optional scratch directory for writable KV files (e.g. external NVMe to save internal SSD wear)")
    p_srv.add_argument("--write-through", action="store_true", help="Disable write-back RAM spill gate and write every KV page immediately to NVMe")
    p_srv.add_argument("--max-sessions", type=int, default=4, help="Max concurrent in-RAM NVMe KV sessions before LRU disk swap")
    p_srv.add_argument("--no-cpp-ops", action="store_true", help="Disable C++20 MLX ops in GenericSSDKVCache (v0.3 Python fallback)")
    p_srv.add_argument("--ram-budget-gb", type=float, default=0.0, help="Explicit Metal RAM + KV pool budget in GiB (0 = auto)")
    p_srv.add_argument("--json", action="store_true", help="Emit machine-readable JSON on startup errors")
    p_srv.set_defaults(func=cmd_serve)

    args = parser.parse_args(argv)
    try:
        return args.func(args)
    except Exception as exc:
        return _emit(
            {
                "verdict": "INDETERMINATE",
                "summary": f"{type(exc).__name__}: {exc}",
                "remedy": "Check arguments and environment, or run `mlx-nvme status --json`.",
            },
            as_json=bool(getattr(args, "json", False)),
        )


if __name__ == "__main__":
    sys.exit(main())
