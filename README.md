# mlx-nvme

Unified NVMe SSD streaming runtime for Apple Silicon **MLX** models — paging cold KV caches (GQA & MLA), PLE/Engram n-gram tables, and cold MoE routed experts directly from APFS into Metal unified memory.

Run `Llama-3.2-3B`, `Qwen3-8B`, `Gemma`, `Mistral`, and `Qwen4-35B-A3B` at **64K–256K context** with **2.7×–3.8× faster long-context decode** than in-RAM MLX, **0 MB SSD wear while KV fits in RAM headroom** (write-back spill gate), **2×–9.6× KV compression** (`fp8` / Metal TMU `bc5` / `phase2` / `phase1.5`), **20× faster cold-restart resume**, and **0% AES-256-CTR overhead**.

![mlx-nvme vs Plain MLX benchmark comparison](docs/results.png)

## Install

**Prebuilt macOS Apple Silicon wheel (Python 3.12, no Xcode required):**

```bash
uv pip install "git+https://github.com/ml-explore/mlx-lm.git" https://github.com/NakliTechie/mlx-nvme/releases/download/v0.5.0/mlx_nvme-0.5.0-cp312-cp312-macosx_14_0_arm64.whl
```

**Or build from source** (macOS Apple Silicon with Xcode CLT, or Linux with `g++` + optional `liburing-dev`):

```bash
git clone https://github.com/NakliTechie/mlx-nvme.git
cd mlx-nvme
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python "git+https://github.com/ml-explore/mlx-lm.git" safetensors numpy nanobind
uv pip install --python .venv/bin/python --no-deps -e .
bash native/build.sh
```

## Quick start

Run any `mlx-lm` GQA model from Hugging Face with write-back NVMe-paged KV, multi-session concurrency (`X-Session-Id`), APFS CoW session forks (`POST /v1/sessions/fork`), cold-restart resume (`--session-dir`), optional external-NVMe routing (`--kv-store-dir`), and AES-256-CTR encryption (`--encrypt-kv`):

```bash
mlx-nvme generate --model mlx-community/Llama-3.2-3B-Instruct-4bit --kv-dtype bc5 --prompt "Explain KV paging in one paragraph."
mlx-nvme serve --model Qwen/Qwen3-8B --kv-dtype fp8 --session-dir ./sessions --max-sessions 4 --port 8080
```

Or run `Qwen4-35B-A3B-4bit` (32.2 GB on disk) with full 3-surface streaming (KV + PLE + MoE):

```bash
export MFLASHKV_MODEL_DIR=./models/qwen4-35b-a3b-mflashkv
hf download mlx-community/Qwen4-35B-A3B-4bit --local-dir "$MFLASHKV_MODEL_DIR/qwen4-35b-a3b-4bit"
hf download saladday1/Qwen4-35B-A3B-MFlashKV weights/qwen4-index.safetensors --local-dir "$MFLASHKV_MODEL_DIR"

mlx-nvme serve --port 8080 --kv-dtype fp8 --encrypt-kv
```

## Architecture

One C++20/Metal async I/O scheduler (`libmflashkv_io.dylib` via dedicated `O_RDONLY + F_NOCACHE` read fd + coalesced APFS `pwrite_all` into `MTLBuffer`, or `io_uring`/POSIX + FIPS-197 AES-256-CTR on Linux) plus native ARM64 NEON `libmlx` primitives (`mflashkv/_cpp_ops*.so`), Split-K Metal TMU BC5 decode-attention, and a 32-thread SIMD-group Metal Quest kernel:

- **Cold KV pages (GQA & MLA, high priority):** Single-format hot-RAM / cold-NVMe write-back pool (`0 MB` SSD wear until LRU eviction or explicit checkpoint), supporting `bf16` (16b), scaled `fp8` (8b), hardware Metal TMU **`bc5`** (`MTLPixelFormatBC5_RGSnorm`, 4b, Split-K fused decode), and pure-MLX GPU **PhaseAttn v2.0** (`phase2` 7.4× / `phase1.5` 9.6×); plus Quest Level-2 Super-Box pruning, `BatchedSSDKVCache` (`B>1`), APFS `clonefile` session forks, and AES-256-CTR crypto-shredding.
- **PLE / Engram n-gram rows (high priority):** Bounded 64 MB **Zipfian Hot-Row LRU cache** in front of 16-head parallel `pread` overlapped with `embed_tokens` + layer 0 (`0.0` max error, `48%–61%` hit rate, saves ~11.5 GB RAM on Qwen4).
- **Cold MoE routed experts (normal priority):** Contiguous slabs with sorted `mx.gather_qmm`, C++ `ExpertTracker` multi-timescale EMA eviction + online `L→L+1` co-activation lookahead, lossless `K=4` speculative verify (`--speculative`), and optional ephemeral `--ane-sidecar` PreCog-kv seqlock reader.

## Benchmarks (Apple M4 Max 64 GB, Internal NVMe)

### Context ladder: Plain MLX (in-RAM) vs. `mlx-nvme`

| Model | Context | Mode | Prefill (tok/s) | Decode (tok/s) | Peak GPU | Result |
|---|---:|---|---:|---:|---:|---|
| `Llama-3.2-3B-4bit` | 32K | Plain MLX / `fp8` / **`bc5` TMU** | 1020.8 / 160.7 / **214.0** | 17.6 / **19.1** / 17.3 | 5.89 / 2.71 / **2.64 GB** | **2.0× less SSD** |
| `Llama-3.2-3B-4bit` | 64K | `fp8` / **`bc5` TMU** | 89.9 / 88.7 | 16.1 / **16.6** | 3.34 / **3.22 GB** | **2.0× less SSD** |
| `Llama-3.2-3B-4bit` | 128K | Plain MLX / **`mlx-nvme`** | 137.0 / 90.5 | 3.86 / **14.59** (**3.78×**) | 17.58 / **10.85 GiB** | **-38% RAM** |
| `Qwen3-8B` (15 GB) | 32K | Plain MLX / **`mlx-nvme`** | 264.1 / 163.5 | 4.42 / **12.85** (**2.91×**) | 21.50 / **19.28 GiB** | **2.9× decode** |
| `Qwen3-8B` (15 GB) | 128K | Plain MLX / **`mlx-nvme`** | OOM / **66.0** | OOM / **5.18** | OOM / **26.61 GiB** | **Fits (vs OOM)** |
| `Qwen4-35B-A3B-4bit` | 32K | **`fp8` (PR #1)** / 1K+PLE LRU | **299.1** / 167.3 | **36.8** / **52.3** | 39.03 GB / — | **48% PLE hits** |
| `Qwen4-35B-A3B-4bit` | 64K | Plain MLX / **`mlx-nvme` BF16** | 191.5 / **268.5** | 31.2 / **37.8** (**+21%**) | 36.80 / **22.16 GiB** | **-14.6 GiB** |
| `Qwen4-35B-A3B-4bit` | 256K | Plain MLX / **`mlx-nvme` FP8** | OOM / **176.9** | OOM / **19.9** | OOM / **23.12 GiB** | **Fits (vs OOM)** |

### Systems highlights (M4 Max 64 GB, verified)

- **Write-back spill gate (`Llama-3.2-3B`, 8K, 512 MB RAM cap):** `968.4` prefill / `33.8` decode / **`0.0 MB` SSD written** vs. `743.4` / `25.8` / `448.9 MB` write-through (**+30% prefill, +31% decode, 0 NAND wear**).
- **PhaseAttn v2.0 (`--kv-dtype phase2`):** **`7.40×`** KV compression vs. BF16 (`1,067.2 tok/s` prefill at 8K on M4 Max); on real non-synthetic docs (`Qwen3-0.6B`), `phase2` beats 4-bit BC5 on top-1 agreement (`82.0%` vs `67.2%`) at `1.84×` smaller size.
- **Batched multi-stream decode (`BatchedSSDKVCache`, `B=4`):** `Qwen3-8B` `21.6 → 43.7 tok/s` (**`2.02×`**); `Llama-3.2-3B` `55.4 → 64.6 tok/s` (`1.17×`).
- **APFS CoW session fork (`POST /v1/sessions/fork`, 30.5K prefix):** **17.5×–18.8× faster TTFT** (`99.95%` hit rate); cold-restart disk resume at 64K is **`20.2×` faster** (`406.9 s → 20.1 s`).
- **Hardware AES-256-CTR (`--encrypt-kv`, `Qwen4-35B` 64K):** **0% overhead**, bit-identical tokens. Tight-RAM MoE (`56` experts/layer) fits in **`9.26 GiB` peak GPU**.

## Credits & Origin

Started as the Apple Silicon port of **[MiniMax-AI/MFlashKV](https://github.com/MiniMax-AI/MFlashKV)** (`mflashkv-mac`) and expanded into a general-purpose NVMe streaming runtime for MLX, drawing on:
- **[saladday1/Qwen4-35B-A3B-MFlashKV](https://huggingface.co/saladday1/Qwen4-35B-A3B-MFlashKV)** — `L−3` sparse attention indexer and SSD n-gram embedding design.
- **[xero00000/expert-streaming-engine](https://github.com/xero00000/expert-streaming-engine)** — Metal `BC5_RGSnorm` hardware TMU 4-bit KV and Split-K decode ideas.
- **[jacksonjp0311-gif/phase-attn](https://github.com/jacksonjp0311-gif/phase-attn)** — Pre-RoPE gauge unwind + spherical lattice VQ (`VQ4D-256` / `E8-256`).
- **[supernovae/model-lab](https://github.com/supernovae/model-lab)** (`klab`) & **[b-ostrov/PreCog-kv](https://github.com/b-ostrov/PreCog-kv)** — Zipfian Engram hot-row caching and 4 KiB lock-free ANE seqlock ABI.
- **[davidtai/mlx-stream](https://github.com/davidtai/mlx-stream)**, **[grdi1/moe-expert-forecast](https://github.com/grdi1/moe-expert-forecast)**, **Quest**, & **HorizonKV** — MoE lookahead, EMA eviction, Level-2 Super-Box pruning, and encrypted cold KV sessions.

## Docs & License

- [docs/spec.md](docs/spec.md) · [manifest.json](manifest.json) · [LICENSE](LICENSE) (Apache-2.0)
