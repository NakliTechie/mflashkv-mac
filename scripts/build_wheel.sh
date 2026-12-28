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

# Tag wheel as platform-specific macosx_14_0_arm64 and rewrite internal WHEEL + RECORD metadata
PY_TAG="$("$PY" -c "import sys; print(f'cp{sys.version_info.major}{sys.version_info.minor}')")"
PLAT_TAG="${PY_TAG}-${PY_TAG}-macosx_14_0_arm64"
for whl in "$ROOT"/dist/mlx_nvme-*-py3-none-any.whl "$ROOT"/dist/mflashkv_mac-*-py3-none-any.whl; do
  if [ -f "$whl" ]; then
    NEW_WHL="${whl%-py3-none-any.whl}-${PLAT_TAG}.whl"
    "$PY" - "$whl" "$NEW_WHL" "$PLAT_TAG" <<'PYEOF'
import base64, csv, hashlib, io, sys, zipfile

src_whl, dst_whl, plat_tag = sys.argv[1], sys.argv[2], sys.argv[3]
entries = {}
with zipfile.ZipFile(src_whl, "r") as zin:
    for info in zin.infolist():
        entries[info.filename] = (info, zin.read(info.filename))

wheel_key = next(k for k in entries if k.endswith(".dist-info/WHEEL"))
record_key = next(k for k in entries if k.endswith(".dist-info/RECORD"))

wheel_lines = []
for line in entries[wheel_key][1].decode("utf-8").splitlines():
    if line.startswith("Root-Is-Purelib:"):
        wheel_lines.append("Root-Is-Purelib: false")
    elif line.startswith("Tag:"):
        wheel_lines.append(f"Tag: {plat_tag}")
    else:
        wheel_lines.append(line)
wheel_bytes = ("\n".join(wheel_lines) + "\n").encode("utf-8")
entries[wheel_key] = (entries[wheel_key][0], wheel_bytes)

buf = io.StringIO()
writer = csv.writer(buf, lineterminator="\n")
for fname, (_, data) in entries.items():
    if fname == record_key:
        writer.writerow([fname, "", ""])
    else:
        digest = base64.urlsafe_b64encode(hashlib.sha256(data).digest()).rstrip(b"=").decode("ascii")
        writer.writerow([fname, f"sha256={digest}", str(len(data))])
entries[record_key] = (entries[record_key][0], buf.getvalue().encode("utf-8"))

with zipfile.ZipFile(dst_whl, "w", compression=zipfile.ZIP_DEFLATED) as zout:
    for fname, (info, data) in entries.items():
        zout.writestr(info, data)
PYEOF
    rm -f "$whl"
    echo "[wheel] built $NEW_WHL (Root-Is-Purelib: false, Tag: $PLAT_TAG)"
  fi
done

# Clean staged dylib from source tree (kept in build/ for dev)
rm -f "$ROOT/mflashkv/libmflashkv_io.dylib"
ls -lh "$ROOT"/dist/*.whl
