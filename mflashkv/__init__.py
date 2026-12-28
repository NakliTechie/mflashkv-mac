"""mflashkv-mac: Apple Silicon MFlashKV runtime with unified SSD streaming."""

from __future__ import annotations

from importlib.metadata import PackageNotFoundError, version as _pkg_version

from mflashkv.io_engine import BlockIndexEntry, MFlashIOEngine, MFlashStats

try:
    __version__ = _pkg_version("mlx-nvme")
except PackageNotFoundError:
    __version__ = "0.4.1"

__all__ = [
    "BlockIndexEntry",
    "LookaheadController",
    "MFlashIOEngine",
    "MFlashKVSession",
    "MFlashStats",
    "SSDPagedKVCache",
    "__version__",
    "apply_mflashkv_index",
]


def __getattr__(name: str):
    if name in ("LookaheadController", "SSDPagedKVCache"):
        from mflashkv import kv_cache

        return getattr(kv_cache, name)
    if name in ("MFlashKVSession", "apply_mflashkv_index"):
        from mflashkv import runtime

        return getattr(runtime, name)
    raise AttributeError(f"module 'mflashkv' has no attribute {name!r}")
