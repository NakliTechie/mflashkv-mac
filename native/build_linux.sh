#!/usr/bin/env bash
# Build Linux unified-memory libmflashkv_io.so for POSIX, CUDA (DGX Spark / Grace Hopper), or ROCm (Strix Halo).
# Usage: bash native/build_linux.sh [--backend posix|cuda|rocm] [--uring]
set -euo pipefail

BACKEND="posix"
USE_URING=0
while [[ $# -gt 0 ]]; do
  case "$1" in
    --backend) BACKEND="$2"; shift 2 ;;
    --uring)   USE_URING=1; shift ;;
    *) echo "Unknown arg: $1" >&2; exit 2 ;;
  esac
done

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
OUT="$ROOT/mflashkv/libmflashkv_io.so"
FLAGS=(-std=c++20 -O3 -shared -fPIC -pthread -I"$ROOT/native")
LIBS=()

if [[ "$USE_URING" -eq 1 ]]; then
  FLAGS+=(-DMFLASHKV_USE_IO_URING)
  LIBS+=(-luring)
fi

case "$BACKEND" in
  posix)
    echo "[build_linux] POSIX + FIPS-197 AES-256-CTR"
    g++ "${FLAGS[@]}" "$ROOT/native/mflashkv_io_linux.cpp" -o "$OUT" "${LIBS[@]}"
    ;;
  cuda)
    echo "[build_linux] CUDA Unified Memory (DGX Spark / Grace Hopper)"
    CUDA_HOME="${CUDA_HOME:-/usr/local/cuda}"
    FLAGS+=(-DMFLASHKV_ENABLE_CUDA -I"$CUDA_HOME/include")
    LIBS+=(-L"$CUDA_HOME/lib64" -lcudart)
    g++ "${FLAGS[@]}" "$ROOT/native/mflashkv_io_linux.cpp" -o "$OUT" "${LIBS[@]}"
    ;;
  rocm)
    echo "[build_linux] ROCm/HIP Unified Memory (AMD Strix Halo 128 GB)"
    ROCM_PATH="${ROCM_PATH:-/opt/rocm}"
    FLAGS+=(-DMFLASHKV_ENABLE_ROCM -D__HIP_PLATFORM_AMD__ -I"$ROCM_PATH/include")
    LIBS+=(-L"$ROCM_PATH/lib" -lamdhip64)
    g++ "${FLAGS[@]}" "$ROOT/native/mflashkv_io_linux.cpp" -o "$OUT" "${LIBS[@]}"
    ;;
  *)
    echo "Unsupported backend: $BACKEND (expected posix, cuda, or rocm)" >&2
    exit 2
    ;;
esac

echo "[build_linux] built $OUT (backend=$BACKEND, uring=$USE_URING)"
