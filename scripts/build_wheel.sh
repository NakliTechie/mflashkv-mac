#!/usr/bin/env bash
# Build a self-contained, relocatable macOS arm64 wheel with bundled libmflashkv_io.dylib
# and mflashkv/_cpp_ops*.so so end users can `pip install` without Xcode Command Line Tools.
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
PY="${PYTHON:-$ROOT/.venv/bin/python}"

cd "$ROOT"
bash native/build.sh

# Stage libmflashkv_io.dylib inside mflashkv/ so wheel packaging bundles it cleanly
cp "$ROOT/build/libmflashkv_io.dylib" "$ROOT/mflashkv/libmflashkv_io.dylib"
# Ensure install_name uses @rpath so _cpp_ops resolves it via @loader_path inside site-packages
install_name_tool -id "@rpath/libmflashkv_io.dylib" "$ROOT/mflashkv/libmflashkv_io.dylib"
for so in "$ROOT"/mflashkv/_cpp_ops*.so; do
  if [ -f "$so" ]; then
    install_name_tool -change "build/libmflashkv_io.dylib" "@rpath/libmflashkv_io.dylib" "$so" 2>/dev/null || true
  fi
done

mkdir -p "$ROOT/dist"
"$PY" -m pip wheel --no-deps --no-build-isolation --wheel-dir "$ROOT/dist" "$ROOT" 2>/dev/null || \
  uv build --wheel --out-dir "$ROOT/dist" "$ROOT"

# Tag wheel as platform-specific macosx_14_0_arm64 (contains native arm64 .dylib/.so)
PY_TAG="$("$PY" -c "import sys; print(f'cp{sys.version_info.major}{sys.version_info.minor}')")"
for whl in "$ROOT"/dist/mlx_nvme-*-py3-none-any.whl "$ROOT"/dist/mflashkv_mac-*-py3-none-any.whl; do
  if [ -f "$whl" ]; then
    NEW_WHL="${whl%-py3-none-any.whl}-${PY_TAG}-${PY_TAG}-macosx_14_0_arm64.whl"
    mv "$whl" "$NEW_WHL"
    echo "[wheel] built $NEW_WHL"
  fi
done

# Clean staged dylib from source tree (kept in build/ for dev)
rm -f "$ROOT/mflashkv/libmflashkv_io.dylib"
ls -lh "$ROOT"/dist/*.whl
