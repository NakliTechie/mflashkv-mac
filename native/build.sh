#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
PY="${PYTHON:-$ROOT/.venv/bin/python}"
OS="$(uname -s)"

mkdir -p "$ROOT/build"

if [ "$OS" = "Darwin" ]; then
  echo "[build] libmflashkv_io.dylib (macOS Metal + BC5 TMU + APFS + CommonCrypto AES-256)"
  clang++ -std=c++20 -O3 -march=armv8.5-a -shared -fPIC -fobjc-arc \
    -install_name @rpath/libmflashkv_io.dylib \
    -framework Foundation -framework Metal \
    "$ROOT/native/mflashkv_io.mm" "$ROOT/native/mflashkv_bc5_tmu.mm" -o "$ROOT/build/libmflashkv_io.dylib"

  echo "[build] ssd_microbench"
  clang++ -std=c++20 -O3 -fobjc-arc \
    -framework Foundation -framework Metal \
    "$ROOT/bench/ssd_microbench.mm" -o "$ROOT/build/ssd_microbench"

  if "$PY" -c "import mlx, nanobind" 2>/dev/null; then
    MLX_DIR="$("$PY" -c "import mlx; print(list(mlx.__path__)[0])")"
    NB_INC="$("$PY" -c "import nanobind; print(nanobind.include_dir())")"
    NB_SRC="$("$PY" -c "import nanobind, pathlib; print(pathlib.Path(nanobind.include_dir()).parent / 'src')")"
    NB_EXT="$("$PY" -c "import nanobind, pathlib; print(pathlib.Path(nanobind.include_dir()).parent / 'ext' / 'robin_map' / 'include')")"
    PY_INC="$("$PY" -c "import sysconfig; print(sysconfig.get_path('include'))")"
    EXT_SUFFIX="$("$PY" -c "import sysconfig; print(sysconfig.get_config_var('EXT_SUFFIX'))")"

    echo "[build] mflashkv/_cpp_ops${EXT_SUFFIX} (C++20 libmlx primitive + ARM64 NEON)"
    clang++ -std=c++20 -O3 -march=armv8.5-a -shared -fPIC -undefined dynamic_lookup -DNB_DOMAIN=mlx \
      -I"$ROOT/native" -I"$MLX_DIR/include" -I"$NB_INC" -I"$NB_EXT" -I"$PY_INC" \
      "$ROOT/native/mflashkv_mlx_ops.cpp" "$NB_SRC/nb_combined.cpp" \
      -L"$MLX_DIR/lib" -Wl,-rpath,@loader_path/../mlx/lib -Wl,-rpath,"$MLX_DIR/lib" -lmlx \
      -L"$ROOT/build" -Wl,-rpath,@loader_path -Wl,-rpath,@loader_path/../build -lmflashkv_io \
      -o "$ROOT/mflashkv/_cpp_ops${EXT_SUFFIX}"
  else
    echo "[skip] nanobind not installed; skipping C++ MLX _cpp_ops extension"
  fi
elif [ "$OS" = "Linux" ]; then
  URING_FLAGS=""
  if printf '#include <liburing.h>\nint main(){return 0;}\n' | g++ -x c++ - -luring -o /dev/null 2>/dev/null; then
    echo "[build] libmflashkv_io.so (Linux io_uring + POSIX_FADV_DONTNEED)"
    URING_FLAGS="-DMFLASHKV_USE_IO_URING -luring"
  else
    echo "[build] libmflashkv_io.so (Linux pread + POSIX_FADV_DONTNEED; install liburing-dev for io_uring)"
  fi
  g++ -std=c++20 -O3 -shared -fPIC \
    -I"$ROOT/native" "$ROOT/native/mflashkv_io_linux.cpp" \
    -pthread $URING_FLAGS -o "$ROOT/build/libmflashkv_io.so"
else
  echo "Unsupported OS: $OS" >&2
  exit 1
fi
