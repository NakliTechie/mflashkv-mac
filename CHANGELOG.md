# Changelog

All notable changes to `mlx-nvme` are documented in this file.

## [0.4.1] — 2026-12-29

### Added
- **Multi-agent APFS CoW shared-prefix session forking:** `MFlashRunner.fork_session(...)`, `POST /v1/sessions/fork`, `fork_from`/`agent_level` on `/v1/chat/completions`, and per-level `prefix_telemetry()` on `GET /v1/sessions` (17.5×–18.8× faster TTFT and 99.95%–99.96% prefix hit rate at 30.5K context on M4 Max Studio).
- **Zero-dependency Linux FIPS-197 AES-256-CTR encryption:** `native/mflashkv_aes256_ctr.hpp` wired into `native/mflashkv_io_linux.cpp` with instant volatile crypto-shredding (live-verified on ARM64 Linux / DGX Spark).
- **macOS thermal pacing & explicit RAM budget:** `NSProcessInfoThermalState` queue-depth backoff (`mflashkv_thermal_state()`), dedicated `O_RDONLY + F_NOCACHE` read descriptor (-21% to -32% APFS P99 latency), and `--ram-budget-gb` CLI flag.
- **Coalesced APFS `pwrite` & parallel multi-page writes (PR #1):** Coalesces contiguous `page_ids` runs into one `pwrite_all` syscall and parallelizes non-contiguous multi-page writes via GCD (`dispatch_apply_f`) — 18.5× faster plain `put_pages`, 12.4× faster AES-256-CTR `put_pages`, and 1.64× faster E2E Llama prefill (`N0` bit-exact).
- `MFlashRunner.from_loaded(...)` factory, shared POSIX `native/mflashkv_index_io.hpp`, fail-closed `INDETERMINATE` (exit code 14) CLI JSON handler, and `tests/test_autopilot_hardening.py`.

### Changed
- Confined HTTP `POST /v1/sessions/save` strictly to `--session-dir` and rejected client-supplied `index_path` with HTTP 400.
- Unified `__version__` across `mflashkv` and `mlx_nvme` via `importlib.metadata`, and synced `manifest.json` and `docs/spec.md` to `mlx-nvme` v0.4 CLI flags and HTTP session endpoints.
- Updated `scripts/build_wheel.sh` to rewrite internal `.dist-info/WHEEL` (`Root-Is-Purelib: false`, `Tag: cp312-cp312-macosx_14_0_arm64`) and `.dist-info/RECORD` SHA-256 hashes when tagging platform wheels.
- Replaced overlapping nullable `_SessionSlot` fields with typed backend state objects (`_Qwen4BackendState`, `_GenericBackendState`).
- Clarified `MLASSDKVCache` as a library-level Python adapter in `README.md`.

### Fixed
- **Server & storage safety:** Added model-fingerprint + generation-tagged checkpoints with `.corrupt` quarantine on restore, forward-pass and speculative-EOS slot reset, 16 MiB HTTP request body cap, `max_tokens <= 0` handling, reserved `session_id` validation, and on-disk cleanup on `reset_session("all")`.
- **Native C++ & Linux hardening:** Guarded `key_to_slot.erase` by slot match and cleared `valid` on pinned detach (`native/mflashkv_io.mm`); failed closed on Linux `encrypt_pages=True`, ported `loading`/`inflight_ticket` lifecycle and `io_uring` return checks (`native/mflashkv_io_linux.cpp`); validated negative slots and page/shape bounds in `native/mflashkv_mlx_ops.cpp`; validated contiguous `uint8` buffers, retained async destination buffers per ticket until `wait()`, and called `mx.synchronize()` before `mflashkv_destroy` (`mflashkv/io_engine.py`); bounded `mflashkv_load_session_index` counts against `fstat` file size.
- **Evaluators & speculative decode:** Gated `eval/verify_parity.py` `OK` verdict on finite logits, needle match, exact greedy tokens, and logit tolerance; passed `new_tail_k` on speculative rollback and rejected `--speculative` with Quest; validated resident missing weight keys explicitly in `mflashkv/runtime.py`; fixed `len(gen) - 1` decode tok/s timing, cache isolation, fingerprinted `ladder_multi.py` resume keys, and 500 MiB temp-dir preflight.
- **CLI & benchmarks:** Resolved Hugging Face `config.json` before runner selection, rejected unsupported `--session-dir` and Qwen4-only flag combinations at startup, fixed `mlx-nvme status` dylib lookup via `_default_lib_path()`, and honored custom `--expert-kb` / `--kv-pages` flags and error exit codes in `bench/ssd_microbench.mm`.

### Removed
- Deleted unused unscaled FP8 helpers (`pack_kv_pages_fp8`, `unpack_kv_pages_fp8`), `_ensure_v04_attrs()`, `_active_tokens` setter, `_EMPTY_TAIL`, `DTYPE_ITEMSIZE`, dead `LookaheadController.lead` / unreachable prefill branch, and unused imports.

## [0.4.0] — 2026-12-28

### Added
- Renamed package and repository to `mlx-nvme` (`mflashkv` alias preserved).
- Native C++20 `libmlx` primitives with ARM64 NEON unpack and 32-thread SIMD-group Metal Quest kernel.
- Compressed-latent `MLASSDKVCache` adapter, C++ `ExpertTracker` multi-timescale EMA eviction, multi-session concurrency (`--max-sessions`), and cold-restart NVMe session resume (`--session-dir`).
- Prebuilt macOS arm64 wheel (`scripts/build_wheel.sh`).
