# mlx-nvme

Unified NVMe SSD streaming runtime for Apple Silicon **MLX** models — paging cold KV caches (GQA & MLA), PLE/Engram n-gram tables, and cold MoE routed experts directly from APFS into Metal unified memory.

Run `Llama-3.2-3B`, `Qwen3-8B`, `Gemma`, `Mistral`, and `Qwen4-35B-A3B` at **64K–256K context** with **2.7×–3.8× faster long-context decode** than in-RAM MLX, **20× faster cold-restart multi-turn resume**, and **0% AES-256-CTR encryption overhead**.

![mlx-nvme v0.4.0 vs Plain MLX benchmark comparison](docs/results.png)

## Install

**Prebuilt macOS Apple Silicon wheel (Python 3.12, no Xcode required):**

```bash
uv pip install "git+https://github.com/ml-explore/mlx-lm.git" https://github.com/NakliTechie/mlx-nvme/releases/download/v0.4.1/mlx_nvme-0.4.1-cp312-cp312-macosx_14_0_arm64.whl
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

Run any `mlx-lm` GQA model straight from Hugging Face with NVMe-paged KV, multi-session concurrency (`X-Session-Id`), cold-restart disk resume (`--session-dir`), and optional AES-256-CTR encryption (`--encrypt-kv`):

```bash
mlx-nvme generate --model mlx-community/Llama-3.2-3B-Instruct-4bit --kv-dtype fp8 --prompt "Explain KV paging in one paragraph."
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

One C++20/Metal async I/O scheduler (`libmflashkv_io.dylib` via `pread(F_NOCACHE)` → `MTLBuffer`, or `io_uring` on Linux) plus native ARM64 NEON `libmlx` primitives (`mflashkv/_cpp_ops*.so`) and a 32-thread SIMD-group Metal Quest kernel:

- **Cold KV pages (GQA & MLA, high priority):** 4 KiB-aligned APFS store (8 KiB BF16 or per-head scaled 4 KiB FP8 E4M3fn), parallel NEON unpack (`dispatch_apply_f`), training-free **Quest Level-2 Super-Box + staggered `ri=16`** (`GenericSSDKVCache` for CLI/server GQA models; `MLASSDKVCache` as a library-level Python adapter for MLA models), **AES-256-CTR + crypto-shredding**, and atomic cold-restart session resume (`--session-dir`).
- **PLE / Engram n-gram rows (high priority):** Token-entry 16-head parallel `pread` overlapped with `embed_tokens` + layer 0 (`0.0` max error, saves ~11.5 GB RAM on Qwen4).
- **Cold MoE routed experts (normal priority):** Contiguous slabs with sorted `mx.gather_qmm`, C++ `ExpertTracker` multi-timescale EMA eviction + online `L→L+1` co-activation lookahead, and lossless `K=4` speculative verify (`--speculative`).

## Benchmarks (Apple M4 Max 64 GB, Internal NVMe)

### Multi-model context ladder: Plain MLX (in-RAM) vs. `mlx-nvme` v0.4.0

| Model | Context | Mode | Prefill (tok/s) | Decode (tok/s) | Peak GPU | Result |
|---|---:|---|---:|---:|---:|---|
| `Llama-3.2-3B-4bit` | 32K | Plain MLX / **v0.4.0** | 1020.8 / 129.9 | 17.64 / **21.55** (**+22%**) | 5.89 / **4.10 GiB** | **-30% RAM** |
| `Llama-3.2-3B-4bit` | 128K | Plain MLX / **v0.4.0** | 137.0 / 90.5 | 3.86 / **14.59** (**3.78×**) | 17.58 / **10.85 GiB** | **-38% RAM** |
| `Qwen3-8B` (15 GB) | 32K | Plain MLX / **v0.4.0** | 264.1 / 163.5 | 4.42 / **12.85** (**2.91×**) | 21.50 / **19.28 GiB** | **2.9× decode** |
| `Qwen3-8B` (15 GB) | 64K | Plain MLX / **v0.4.0** | 179.6 / 110.3 | 3.14 / **8.61** (**2.74×**) | 26.10 / **21.73 GiB** | **-4.4 GiB** |
| `Qwen3-8B` (15 GB) | 128K | Plain MLX / **v0.4.0** | OOM / **66.0** | OOM / **5.18** | OOM / **26.61 GiB** | **Fits (vs OOM)** |
| `Qwen4-35B-A3B-4bit` | 64K | Plain MLX / **v0.4.0 BF16** | 191.5 / **268.5** | 31.2 / **37.8** (**+21%**) | 36.80 / **22.16 GiB** | **-14.6 GiB** |
| `Qwen4-35B-A3B-4bit` | 128K | Plain MLX / **v0.4.0 Quest** | 153.7 / **173.1** | 34.9 / **27.0** | 43.22 / 22.47* GiB | **No indexer** |
| `Qwen4-35B-A3B-4bit` | 256K | Plain MLX / **v0.4.0 FP8** | OOM / **176.9** | OOM / **19.9** | 51.7 (OOM) / **23.12 GiB** | **Fits (vs OOM)** |

*\*22.47 GiB with trained `L−3` indexer at 128K; training-free Quest chunked L1/L2 fix landed in v0.4.0.*

### Systems highlights (M4 Max 64 GB, verified)

- **Cold-restart NVMe session resume (`Llama-3.2-3B-4bit`, 64K, `--session-dir`):** Turn 1 cold prefill `406.9 s` → Turn 2 in-RAM reuse `21.9 s` (`18.6×`) → evicted to NVMe + full runner restart → Turn 3 disk resume **`20.1 s`** (**`20.2×` faster**, `65,540` cached tokens).
- **Hardware AES-256-CTR (`--encrypt-kv`, `Qwen4-35B` 64K BF16):** `187.5` prefill / `27.7` decode vs. `178.9` / `26.6` unencrypted (**0% overhead**, bit-identical tokens).
- **Tight-RAM MoE (`Qwen4-35B` 32K, `56` experts/layer):** Runs in **`9.26 GiB` peak GPU** at `182.0` prefill / `16.3` decode (`80.5%` expert hit rate, `55.0%` C++ lookahead hit rate).

## Credits & Origin

Started as the Apple Silicon port of **[MiniMax-AI/MFlashKV](https://github.com/MiniMax-AI/MFlashKV)** (`mflashkv-mac`) and expanded into a general-purpose NVMe streaming runtime for MLX, drawing on:
- **[saladday1/Qwen4-35B-A3B-MFlashKV](https://huggingface.co/saladday1/Qwen4-35B-A3B-MFlashKV)** — `L−3` sparse attention indexer and SSD n-gram embedding design.
- **[davidtai/mlx-stream](https://github.com/davidtai/mlx-stream)** & **[grdi1/moe-expert-forecast](https://github.com/grdi1/moe-expert-forecast)** — `L+1` MoE lookahead and multi-timescale EMA expert eviction.
- **Quest** (Tang et al.) & **HorizonKV** — min-max KV page centroids, Level-2 Super-Box pruning, staggered refresh, and encrypted cold KV sessions.

## Docs & License

- [docs/spec.md](docs/spec.md) · [manifest.json](manifest.json) · [LICENSE](LICENSE) (Apache-2.0)
