# mlx-nvme (`mflashkv`) — Technical Specification & Parity Matrix

Build order: **Feature complete → Benchmark → Optimise**.

---

## §0 CLI & Automation Contract

This section defines the interface contract for every CLI command, runtime module, and verification harness in `mlx-nvme` (package `mflashkv`).

1. **Single perception act:** `mlx-nvme status --json` renders hardware memory budget, installed model/indexer presence, active I/O backend (`pread`), and wired-memory cap in one bounded call.
2. **Closed vocabularies and structured output:** Every command supports `--json` and returns one typed verdict from a closed enum:
   - `OK` (exit `0`) — command or check succeeded.
   - `PARITY_FAIL` (exit `10`) — numeric or greedy-token divergence exceeded the parity threshold.
   - `OOM_CAP_BREACH` (exit `11`) — peak GPU memory exceeded the configured wired cap (default `11264` MiB).
   - `IO_STALL` (exit `12`) — SSD prefetch P99 exceeded the 3-layer GDN compute window budget.
   - `MODEL_MISSING` (exit `13`) — required weight or indexer file missing or checksum mismatch.
   - `INDETERMINATE` (exit `14`) — evaluator could not run cleanly (missing reference, interrupted run, or corrupted artifact); never reported as `OK`.
   - Every non-`OK` response includes `remedy` with the exact next command.
3. **Bounded output:** Output grows only with divergence and failing rows, never with context length (up to 1M tokens), page count, or expert count. Passing runs emit one summary line (or one compact JSON object ≤ 4 KiB).
4. **Crash safety and idempotency:** Metadata writes use atomic replacement. The APFS KV page store writes a 4 KiB generation header on open and discards incomplete pages on recovery. Benchmark and test temporary directories register `SIGINT`/`SIGTERM` cleanup handlers.
5. **Layer tower (each layer consumes only the layer directly below):**
   - `L0 Storage` — APFS 4 KiB-aligned KV page store, PLE n-gram safetensors store, and MoE expert shard store (`F_NOCACHE`).
   - `L1 Async I/O Scheduler` — `libmflashkv_io.dylib` (C++/Obj-C++ Metal): priority queue issuing high-priority KV/PLE reads and normal-priority MoE expert reads directly into `MTLBuffer(storageModeShared)`.
   - `L2 Unified Residency` — Fixed-cap wired-memory manager (default 11 GiB): pinned dense/GDN/shared weights + shared LRU KV page pool + per-layer LRU routed-expert pool (with non-blocking speculative staging and no-evict rule).
   - `L3 Lookahead & Selection` — `L−3` residual query projection (`NativeQuery("residual")` via `qwen4-index.safetensors` in native BF16), in-RAM block index (128 B/page), layer `L` exact top-K reselection, and `L+1` training-free MoE router predictor.
   - `L4 Model Runtime` — `Qwen4-35B-A3B` forward pass in MLX (`mlx-lm` `qwen4_exp`) consuming `L1`–`L3` via zero-copy shared Metal buffers.
   - `L5 CLI & Tool Manifest` — `mlx-nvme` CLI (`mflashkv` alias) + `manifest.json`.
6. **Evaluator boundary (fail-closed):** Parity and benchmark verifiers live under `eval/` and compare against an unmodified full-in-memory reference run. Missing references, hash mismatches, or NaN/Inf logits fail closed with `INDETERMINATE` or `PARITY_FAIL`, never `OK`.

---

## §1 Runtime Selection

**Selected base runtime: MLX + Metal C++ (`mlx-lm` + standalone `libmflashkv_io.dylib`).**

| Criterion | MLX + Metal C++ (Selected) | `llama.cpp` Metal | Swift / Metal |
|---|---|---|---|
| `Qwen4-35B-A3B` model support | Native `qwen4_exp` in `mlx-lm` | Experimental backend | Requires full model implementation |
| `qwen4-index.safetensors` loading | Direct safetensors load in native BF16 (`NativeQuery("residual")`, 20 tensors) | Requires custom GGUF conversion + remapping | Direct safetensors load |
| Unified SSD I/O (`L1`) | Standalone C++/Obj-C++ `libmflashkv_io.dylib` writing into shared `MTLBuffer`s | Tightly coupled to `ggml-metal` graph lifecycle | Native Metal |
| Lookahead scheduling (`L−3` KV + `L+1` MoE) | Clean per-layer hooks; `mlx-stream` precedent | Invasive changes to compute graph | Clean once model exists |

**Three SSD offload surfaces in `Qwen4-35B-A3B` (32.18 GB at 4-bit):**
1. **Cold KV pages (high priority):** 10 full-attention layers (`3, 7, ..., 39`), prefetched at `L−3` via `qwen4-index.safetensors` (native BF16) with exact in-RAM reselection at layer `L`. Default 8 KiB BF16 pages (2×4 KiB APFS-aligned) for exact parity; 4 KiB FP8 also supported.
2. **PLE / Engram n-gram rows (high priority):** ~11.5 GB 10M-row n-gram table at layer 1, streamed directly from safetensors shards per token (`0.0` max error).
3. **Cold MoE routed experts (normal priority):** ~17.3 GB across 40 layers (256 experts/layer, 8 active/token), streamed via sequential prefill slabs + sorted `mx.gather_qmm` and a 56-expert/layer decode LRU + non-blocking `L+1` staging buffer.

---

## §2 Parity Matrix

Numerics are judged against the unmodified full-in-memory `Qwen4-35B-A3B` 4-bit MLX reference on Apple Silicon.

| ID | Capability | Reference Baseline | Pass Criterion |
|---|---|---|---|
| `P1` | `qwen4-index.safetensors` on 4-bit weights | Exact layer-`L` sparse top-K indexer | `L−3` lookahead recall ≥ 95% on 2K–3K sparse context with native BF16 indexer |
| `P2` | APFS SSD KV paging + 128 B/page block index | In-memory `KVCache` | Exact greedy match through EOS; `0.0` unit roundtrip error across LRU evictions |
| `P3` | `L−3` async KV prefetch + layer `L` in-RAM reselection | Synchronous SSD KV read + exact layer `L` selection | Identical selected page set at layer `L`; sync fallback on lookahead miss |
| `P4` | Long-context needle retrieval | Full in-memory KV | 100% retrieval on locked `dev` and `lockbox` splits |
| `P5` | PLE / Engram n-gram SSD streaming | In-memory quantized PLE table | `0.0` bit-exact row equality |
| `P6` | Cold MoE routed expert SSD streaming + `L+1` lookahead | Full in-memory MoE weights | Max output error ≤ 1e-4 vs. in-memory 4-bit MoE |
| `P7` | Unified priority I/O scheduler + 11 GiB wired cap | Uncapped 24 GB Mac run | Zero OOM; peak MLX GPU memory ≤ 11.0 GiB |
| `P8` | CLI & manifest contract | `manifest.json` declared commands | All commands return closed verdict enum with `--json` |

---

## §3 Mixed-Load SSD Contention Microbenchmark

Measured on `Apple M4 Pro` (24 GB RAM, macOS 26.7.3, internal NVMe) via `bench/ssd_microbench.mm` using a fresh 400 MiB `F_NOCACHE` file per run (deleted between runs to prevent OS page-cache bleed, 15 warmup + 120 measured iterations):

| Profile | Backend | KV P50 / P99 (ms) | Expert P50 / P99 (ms) | Combined P50 / P99 (ms) | Agg BW (MiB/s) |
|---|---|---|---|---|---|
| Light (`64×4 KiB` KV + `2×512 KiB` expert) | `pread(F_NOCACHE)` (8 thr) | **1.06 / 1.30** | **0.41 / 0.57** | **1.07 / 1.31** | **1,150** |
| Light (`64×4 KiB` KV + `2×512 KiB` expert) | `MTLIOCommandQueue` | 1.51 / 2.38 | 0.43 / 0.58 | 1.52 / 2.39 | 813 |
| Medium (`64×4 KiB` KV + `2×1 MiB` expert) | `pread(F_NOCACHE)` (8 thr) | **1.19 / 1.35** | **0.59 / 0.75** | **1.20 / 1.36** | **1,859** |
| Medium (`64×4 KiB` KV + `2×1 MiB` expert) | `MTLIOCommandQueue` | 1.54 / 2.17 | 0.43 / 0.89 | 1.55 / 2.17 | 1,430 |
| Heavy (`128×4 KiB` KV + `4×1 MiB` expert) | `pread(F_NOCACHE)` (8 thr) | **2.18 / 2.51** | **0.96 / 1.22** | **2.19 / 2.52** | **2,026** |
| Heavy (`128×4 KiB` KV + `4×1 MiB` expert) | `MTLIOCommandQueue` | 2.20 / 6.78 | 0.48 / 1.36 | 2.20 / 6.79 | 1,916 |

**Decision:** Threaded `pread(F_NOCACHE)` into `MTLBuffer(storageModeShared)` beats `MTLIOCommandQueue` on every mixed-load profile and eliminates the 2.2–6.8 ms P99 tail spikes on 4 KiB random bursts, keeping a typical 64-page KV + 2-expert miss burst (1.20 ms P50 / 1.36 ms P99) within the 3-layer GDN compute window (~1.1–1.8 ms on a 16 GB Apple Silicon Mac).

## Batches F–J Extensions (Verified on M4 Max 64 GB & DGX Spark)

- **Write-back RAM-headroom spill gate (default):** `MFlashIOEngine(writeback=True)` retains dirty KV pages in the bounded RAM LRU pool with `0 MB` NAND writes until eviction or explicit `flush()` / `save_session_index()`. Measured on M4 Max (`Llama-3.2-3B` 8K, 512 MB cap): `968.35 tok/s` prefill (+30%), `33.77 tok/s` decode (+31%), `0.0 MB` written vs. `448.88 MB` write-through. `--kv-store-dir` routes writable KV scratch/session files to external NVMe.
- **Hardware Metal TMU `BC5_RGSnorm` 4-bit KV (`--kv-dtype bc5`):** 2.0× smaller KV pages than FP8 (`896.44 MB` vs `1,792.88 MB` at 32K, `1,792.44 MB` vs `3,584.88 MB` at 64K) with Split-K Flash-Decoding (`1.58×–2.02×` faster than unfused BC5 SDPA, `max_err=0.00049`).
- **PhaseAttn v2.0 MLX GPU KV cache (`--kv-dtype phase2` / `phase1.5`):** Pre-RoPE gauge unwind + `RH_dim` + spherical lattice VQ (`VQ4D-256` / `E8-256`) preserving 4 sink + 16 recent BF16 tokens. Achieves `7.40×` (`phase2`) to `9.56×` (`phase1.5`) compression vs. BF16 and outperforms 4-bit BC5 on real non-synthetic document top-1 agreement (`82.03%` vs `67.19%` on `Qwen3-0.6B-4bit`).
- **Zipfian Hot-Row LRU cache for 16-head PLE (`ple_hot_cache_mb=64.0`):** Bit-exact raw-byte LRU cache in `SSDNGramEmbedding` achieving `61.48%` hit rate (`2.02×` speedup) on Zipfian test streams and `47.97%` hit rate (`52.25 tok/s` decode) on live `Qwen4-35B-A3B`.
- **Batched multi-stream decode (`BatchedSSDKVCache`) & APFS CoW session fork (`POST /v1/sessions/fork`):** `2.02×` aggregate decode on `Qwen3-8B` (`B=4`) and `17.5×–18.8×` faster TTFT via APFS `clonefile`.
- **Optional PreCog-kv ANE sidecar (`--ane-sidecar`):** Lock-free 4 KiB `PrecogSeqlockPage` reader (`mflashkv/ane_sidecar.py`), strictly ephemeral per-turn and isolated from exact `--session-dir` NVMe checkpoints.
- **Linux unified-memory backend (`native/mflashkv_io_linux.cpp`):** Portable `pread` + `POSIX_FADV_DONTNEED` + optional `io_uring` + zero-dependency FIPS-197 AES-256-CTR, verified on NVIDIA DGX Spark (`1,070 MiB/s` at `QD=4`).
