# AGENTS.md — mflashkv-mac

## Build order

Feature complete → Benchmark → Optimise.
- Reach accuracy parity with full in-memory KV/weights first, recorded in `docs/spec.md`.
- Benchmark against the reference on the same machine without tuning.
- Optimise only after a benchmark number exists, holding accuracy parity on every step.

## Verification discipline

- Build the whole change before running tests, evals, or diagnostics; check once at the boundary.
- Put generated test, evaluation, and diagnostic data in one temporary directory capped at 5,000 files and 500 MB, and delete it on success, failure, or interrupt.
- Never commit model weights, safetensors, or build outputs to this repository.
