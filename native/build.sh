#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
PY="${PYTHON:-$ROOT/.venv/bin/python}"

mkdir -p "$ROOT/build"

echo "[build] libmflashkv_io.dylib"
clang++ -std=c++20 -O3 -shared -fPIC -fobjc-arc \
  -framework Foundation -framework Metal \
  "$ROOT/native/mflashkv_io.mm" -o "$ROOT/build/libmflashkv_io.dylib"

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

  echo "[build] mflashkv/_cpp_ops${EXT_SUFFIX} (C++20 libmlx primitive)"
  clang++ -std=c++20 -O3 -shared -fPIC -undefined dynamic_lookup -DNB_DOMAIN=mlx \
    -I"$ROOT/native" -I"$MLX_DIR/include" -I"$NB_INC" -I"$NB_EXT" -I"$PY_INC" \
    "$ROOT/native/mflashkv_mlx_ops.cpp" "$NB_SRC/nb_combined.cpp" \
    -L"$MLX_DIR/lib" -Wl,-rpath,"$MLX_DIR/lib" -lmlx \
    -L"$ROOT/build" -Wl,-rpath,@loader_path/../build -lmflashkv_io \
    -o "$ROOT/mflashkv/_cpp_ops${EXT_SUFFIX}"
else
  echo "[skip] nanobind not installed; skipping C++ MLX _cpp_ops extension (install with: uv pip install nanobind)"
fi
