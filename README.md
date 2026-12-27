# mflashkv-mac

Apple Silicon (Metal) port of **MFlashKV** with unified NVMe streaming for cold KV-cache pages, PLE/Engram n-gram tables, and cold MoE routed experts — running `Qwen4-35B-A3B` (32.2 GB at 4-bit) at up to 256K context on Apple Silicon Macs, plus a model-agnostic `mlx-lm` `KVCache` adapter for standard GQA models.

![MFlashKV v0.2 vs Plain MLX benchmark comparison](docs/results.png)

## Install

Requires Apple Silicon macOS with Xcode Command Line Tools (`clang++`, Metal) and `uv` (Python 3.12).

```bash
git clone https://github.com/NakliTechie/mflashkv-mac.git
cd mflashkv-mac

uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python "git+https://github.com/ml-explore/mlx-lm.git" safetensors numpy nanobind
uv pip install --python .venv/bin/python --no-deps -e .
bash native/build.sh

export MFLASHKV_MODEL_DIR=./models/qwen4-35b-a3b-mflashkv
hf download mlx-community/Qwen4-35B-A3B-4bit --local-dir "$MFLASHKV_MODEL_DIR/qwen4-35b-a3b-4bit"
hf download saladday1/Qwen4-35B-A3B-MFlashKV weights/qwen4-index.safetensors --local-dir "$MFLASHKV_MODEL_DIR"
```

## Try it

```bash
.venv/bin/mflashkv status --json
.venv/bin/mflashkv bench-ssd --json
.venv/bin/mflashkv verify-parity --json
.venv/bin/python eval/ladder_multi.py --trials 1 --modes mflashkv_full_moe --lengths 32768 65536 131072 --kv-dtype bf16
.venv/bin/python eval/ladder_multi.py --trials 1 --modes mflashkv_full_moe --lengths 32768 65536 --kv-dtype fp8 --indexer quest
```

## Architecture

`Qwen4-35B-A3B` (4-bit MLX) is 32.18 GB on disk: ~11.5 GB PLE/Engram n-gram tables, ~17.3 GB MoE routed experts, and ~3.4 GB resident backbone. `mflashkv-mac` keeps the resident backbone plus configurable LRU caches in unified memory, offloading cold surfaces behind one priority `pread(F_NOCACHE)` async I/O scheduler (`build/libmflashkv_io.dylib`) and a native C++20 `libmlx` primitive (`mflashkv/_cpp_ops*.so`):

- **Cold KV pages (high priority):** APFS 4 KiB-aligned KV store supporting both 8 KiB BF16 and per-head scaled 4 KiB FP8 E4M3 pages, gathered zero-sync via `MFlashKVGatherDecode` on MLX's C++ CPU command encoder. Supports both trained `L−3` `qwen4-index.safetensors` (eviction-gated, 95.9%–97.6% recall) and **training-free Quest Level-2 Super-Box + staggered `ri=16` centroids** (`--indexer quest`, zero trained weights).
- **PLE / Engram n-gram rows (high priority):** Token-entry async 16-head parallel `pread` overlapped with `embed_tokens` + layer 0 (`0.0` max error, saves ~11.5 GB RAM).
- **Cold MoE routed experts (normal priority):** Contiguous per-layer expert slabs with sorted `mx.gather_qmm`, `L+1` staging, and lossless `K=4` speculative verification (`mflashkv/speculative.py`).
- **Model-agnostic `mlx-lm` adapter:** `make_ssd_prompt_cache()` in `mflashkv/generic_kv.py` provides a drop-in NVMe-paged `KVCache` for standard GQA models (Llama, Qwen3, Gemma, Mistral).

## Benchmarks (Internal NVMe, Uncapped)

### Mixed-load SSD I/O (`bench/ssd_microbench.mm`, `F_NOCACHE`)

| Machine | Profile (`64×4 KiB` KV + `2×1 MiB` expert) | `pread(F_NOCACHE)` (8 thr) P50 / P99 | `MTLIOCommandQueue` P50 / P99 |
|---|---|---|---|
| Apple M4 Pro (24 GB) | Medium | **1.20 ms / 1.36 ms** (1,859 MiB/s) | 1.55 ms / 2.17 ms (1,430 MiB/s) |
| Apple M4 Max (64 GB) | Medium | **1.22 ms / 1.39 ms** (1,830 MiB/s) | 3.00 ms / 4.23 ms (798 MiB/s) |

### Context-scaling ladder: 32K → 256K (Apple M4 Max 64 GB, `Qwen4-35B-A3B-4bit`, 1 GiB KV LRU)

| Context | Mode | Pass | Load (s) | Prefill (tok/s) | Decode (tok/s) | Peak GPU (GiB) | RAM Saved |
|---|---|---|---|---|---|---|---|
| **32K** (31,658) | Plain MLX (in-RAM, 3x avg) | 3/3 | `9.23` | `275.1` | `42.0` | `33.60` | — |
| **32K** (31,658) | **v0.2 BF16 (8 KiB, C++ op)** | **1/1** | **`0.98`** | **`278.4`** | `20.2`* | **`22.01`** | **11.59 GiB** |
| **32K** (31,658) | **v0.2 Quest FP8 (no indexer)** | **1/1** | **`0.99`** | **`296.1`** | `15.1`* | `23.35` | **10.25 GiB** |
| **64K** (63,298) | Plain MLX (in-RAM, 3x avg) | 3/3 | `9.23` | `191.5` | `31.2` | `36.80` | — |
| **64K** (63,298) | **v0.2 BF16 (8 KiB, C++ op)** | **1/1** | **`0.98`** | **`268.5`** (**+40%**) | **`37.8`** (**+21%**) | **`22.16`** | **14.64 GiB** |
| **64K** (63,298) | **v0.2 Quest FP8 (no indexer)** | **1/1** | **`0.99`** | **`282.9`** (**+48%**) | **`32.3`** (**+4%**) | `28.18` | **8.62 GiB** |
| **128K** (126,550) | Plain MLX (in-RAM, 3x avg) | 3/3 | `9.23` | `153.7` | `34.9` | `43.22` | — |
| **128K** (126,550) | **v0.2 BF16 (8 KiB, C++ op)** | **1/1** | **`1.00`** | **`188.3`** (**+22%**) | `22.2` | **`22.47`** | **20.75 GiB** |
| **128K** (126,550) | **v0.2 Scaled FP8 (4 KiB)** | **1/1** | `1.02` | `143.5` | `21.2` | **`22.47`** | **20.75 GiB** |
| **256K** (253,110) | Plain MLX (in-RAM) | **0/1** | `8.73` | OOM | OOM | `51.72` (OOM) | — |
| **256K** (253,110) | **v0.2 Scaled FP8 (4 KiB)** | **1/1** | **`1.02`** | `102.7` | **`25.0`** | **`23.36`** | **fits (vs. OOM)** |

*\*First-case 32K decode includes one-time `mx.compile` JIT warmup; 64K–256K run warm.*

### Machine comparison (`lockbox` 2.9K / 7.5K context, `--wired-cap-mb 0`)

| Machine | Experts / Layer LRU | Accuracy | Prefill (tok/s) | Decode (tok/s) | Expert LRU Hit | Peak GPU (GiB) | Cold Load (s) |
|---|---|---|---|---|---|---|---|
| Apple M4 Pro (24 GB) | 56 | **2/2** | 66.87 / 25.74 | 2.06 / 0.06* | 82.1% / 83.0% | 8.76 | 1.68 |
| Apple M4 Max (64 GB) | 256 | **2/2** | **246.97 / 287.21** | **35.62 / 19.96** | **100% / 100%** | 21.95 | **0.99** |

*\*On the 24 GB M4 Pro with desktop apps open, Metal's 17.8 GiB uncapped working set triggered macOS swap on the 7.5K case.*

## Credits & Origin

Built on the ideas and checkpoints from:
- **[MiniMax-AI/MFlashKV](https://github.com/MiniMax-AI/MFlashKV)** — SSD-backed KV paging with multi-layer lookahead prefetch and in-VRAM reselection.
- **[saladday1/Qwen4-35B-A3B-MFlashKV](https://huggingface.co/saladday1/Qwen4-35B-A3B-MFlashKV)** — the 65 MiB `L−3` sparse attention indexer (`qwen4-index.safetensors`) and SSD n-gram embedding design.
- **[davidtai/mlx-stream](https://github.com/davidtai/mlx-stream)** — training-free `L+1` MoE router lookahead with a no-evict rule on Apple Silicon.
- **Quest** (Tang et al.) & **HorizonKV** — min-max KV page centroids, Level-2 Super-Box pruning, and staggered refresh intervals.

## Docs & License

- [docs/spec.md](docs/spec.md) · [manifest.json](manifest.json) · [LICENSE](LICENSE) (Apache-2.0)
