# mflashkv-mac

Apple Silicon (Metal) port of **MFlashKV** with unified SSD streaming for cold KV-cache pages, PLE/Engram n-gram tables, and cold MoE routed experts — running `Qwen4-35B-A3B` (32.2 GB at 4-bit) on Apple Silicon Macs from internal NVMe.

## Install

Requires Apple Silicon macOS with Xcode Command Line Tools (`clang++`, Metal) and `uv` (Python 3.12).

```bash
git clone https://github.com/NakliTechie/mflashkv-mac.git
cd mflashkv-mac

mkdir -p build
clang++ -std=c++20 -O2 -shared -fPIC -fobjc-arc \
  -framework Foundation -framework Metal \
  native/mflashkv_io.mm -o build/libmflashkv_io.dylib
clang++ -std=c++20 -O2 -fobjc-arc \
  -framework Foundation -framework Metal \
  bench/ssd_microbench.mm -o build/ssd_microbench

uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python "git+https://github.com/ml-explore/mlx-lm.git" safetensors numpy
uv pip install --python .venv/bin/python --no-deps -e .

export MFLASHKV_MODEL_DIR=./models/qwen4-35b-a3b-mflashkv
hf download mlx-community/Qwen4-35B-A3B-4bit --local-dir "$MFLASHKV_MODEL_DIR/qwen4-35b-a3b-4bit"
hf download saladday1/Qwen4-35B-A3B-MFlashKV weights/qwen4-index.safetensors --local-dir "$MFLASHKV_MODEL_DIR"
```

## Try it

```bash
.venv/bin/mflashkv status --json
.venv/bin/mflashkv bench-ssd --json
.venv/bin/mflashkv verify-parity --json
.venv/bin/mflashkv benchmark --split lockbox --wired-cap-mb 0 --json
```

## Architecture

`Qwen4-35B-A3B` (4-bit MLX) is 32.18 GB on disk: ~11.5 GB PLE/Engram n-gram tables, ~17.3 GB MoE routed experts, and ~3.4 GB resident backbone. `mflashkv-mac` keeps the resident backbone plus configurable LRU caches in unified memory, offloading cold surfaces behind one priority `pread(F_NOCACHE)` async I/O scheduler (`build/libmflashkv_io.dylib`):

- **Cold KV pages (high priority):** APFS-aligned KV pages (8 KiB BF16 default for exact parity; 4 KiB FP8 supported) prefetched 3 layers ahead (`L−3`) via `qwen4-index.safetensors` (native BF16, 95.9%–97.6% recall) with exact in-RAM reselection at layer `L`.
- **PLE / Engram n-gram rows (high priority):** Batched 16-head parallel safetensors offset reads (`0.0` max error, saves ~11.5 GB RAM).
- **Cold MoE routed experts (normal priority):** Contiguous per-layer expert slabs with sorted `mx.gather_qmm` and zero `mx.stack` copies; supports both full-resident (256 experts/layer) and LRU-streamed (56 experts/layer + non-blocking `L+1` staging) modes.

## Benchmarks (Internal NVMe, Uncapped)

### Mixed-load SSD I/O (`bench/ssd_microbench.mm`, `F_NOCACHE`)

| Machine | Profile (`64×4 KiB` KV + `2×1 MiB` expert) | `pread(F_NOCACHE)` (8 thr) P50 / P99 | `MTLIOCommandQueue` P50 / P99 |
|---|---|---|---|
| Apple M4 Pro (24 GB) | Medium | **1.20 ms / 1.36 ms** (1,859 MiB/s) | 1.55 ms / 2.17 ms (1,430 MiB/s) |
| Apple M4 Max (64 GB) | Medium | **1.22 ms / 1.39 ms** (1,830 MiB/s) | 3.00 ms / 4.23 ms (798 MiB/s) |

### 3-rung ladder: 32K → 128K (3-trial mean ± std) + 256K (Apple M4 Max 64 GB, 1 GiB KV LRU)

| Context | Mode | Pass | Load (s) | Prefill (tok/s) | Decode (tok/s) | Peak GPU (GiB) | RAM Saved |
|---|---|---|---|---|---|---|---|
| **32K** (31,658) | Plain MLX (all in RAM) | 3/3 | 9.23 ± 0.60 | 275.1 ± 69.2 | 42.0 ± 8.7 | 33.60 | — |
| **32K** (31,658) | KV-only on SSD | 3/3 | 9.67 ± 0.52 | 254.5 ± 44.5 | 29.3 ± 3.4 | 32.74 | 0.86 GiB |
| **32K** (31,658) | **MFlashKV** (PLE + KV on SSD) | 3/3 | **1.06 ± 0.03** | 224.4 ± 72.0 | 25.1 ± 8.0 | **22.01** | **11.59 GiB** |
| **64K** (63,298) | Plain MLX (all in RAM) | 3/3 | 9.23 ± 0.60 | 191.5 ± 46.8 | 31.2 ± 6.9 | 36.80 | — |
| **64K** (63,298) | KV-only on SSD | 3/3 | 9.67 ± 0.52 | 233.8 ± 44.5 | 26.4 ± 1.9 | 32.89 | 3.91 GiB |
| **64K** (63,298) | **MFlashKV** (PLE + KV on SSD) | 3/3 | **1.06 ± 0.03** | 170.9 ± 83.4 | 18.6 ± 7.2 | **22.16** | **14.64 GiB** |
| **128K** (126,550) | Plain MLX (all in RAM) | 3/3 | 9.23 ± 0.60 | 153.7 ± 10.5 | 34.9 ± 3.2 | 43.22 | — |
| **128K** (126,550) | KV-only on SSD | 3/3 | 9.99 ± 0.78 | 171.6 ± 32.6 | 23.9 ± 1.5 | 33.20 | 10.02 GiB |
| **128K** (126,550) | **MFlashKV** (PLE + KV on SSD) | 3/3 | **1.06 ± 0.03** | 141.9 ± 17.2 | **22.6 ± 0.3** | **22.47** | **20.75 GiB** |
| **256K** (253,110) | Plain MLX (all in RAM) | 0/1 | 8.73 | OOM | OOM | 51.72 (OOM) | — |
| **256K** (253,110) | **KV-only on SSD** | **1/1** | 10.16 | 105.0 | **24.7** | **33.80** | fits (vs. OOM) |
| **256K** (253,110) | **MFlashKV** (PLE + KV on SSD) | **1/1** | **1.05** | 105.0 | **23.5** | **23.07** | **fits (vs. OOM)** |

*From 32K to 256K (8× context), Plain MLX grows +18.1 GiB and OOMs at 256K (`51.72 GiB`), while MFlashKV grows +1.06 GiB (`22.01 → 23.07 GiB`), loads 8.7× faster (`1.06 s` vs. `9.23 s`), and sustains `22.6–23.5 tok/s` decode at 128K–256K.*

### Machine comparison (`lockbox` 2.9K / 7.5K context, `--wired-cap-mb 0`)

| Machine | Experts / Layer LRU | Accuracy | Prefill (tok/s) | Decode (tok/s) | Expert LRU Hit | Peak GPU (GiB) | Cold Load (s) |
|---|---|---|---|---|---|---|---|
| Apple M4 Pro (24 GB) | 56 | **2/2** | 66.87 / 25.74 | 2.06 / 0.06* | 82.1% / 83.0% | 8.76 | 1.68 |
| Apple M4 Max (64 GB) | 256 | **2/2** | **246.97 / 287.21** | **35.62 / 19.96** | **100% / 100%** | 21.95 | **0.99** |

*\*On the 24 GB M4 Pro with desktop apps open, Metal's 17.8 GiB uncapped working set triggered macOS swap on the 7.5K case.*

## Credits & Origin

Built on the ideas and checkpoints from:
- **[MiniMax-AI/MFlashKV](https://github.com/MiniMax-AI/MFlashKV)** — SSD-backed KV paging with multi-layer lookahead prefetch and in-VRAM reselection.
- **[saladday1/Qwen4-35B-A3B-MFlashKV](https://huggingface.co/saladday1/Qwen4-35B-A3B-MFlashKV)** — the 65 MiB `L−3` sparse attention indexer (`qwen4-index.safetensors`) and SSD n-gram embedding design originally built for a 32 GB RTX 5090 + NVMe on Linux.
- **`mlx-stream`** — training-free `L+1` MoE router lookahead with a no-evict rule for speculative expert guesses on Apple Silicon.

## Docs & License

- [docs/spec.md](docs/spec.md) · [manifest.json](manifest.json) · [LICENSE](LICENSE) (Apache-2.0)
