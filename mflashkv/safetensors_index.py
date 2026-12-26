"""Zero-RAM safetensors shard header indexer with F_NOCACHE file descriptors."""

from __future__ import annotations

import fcntl
import json
import os
import struct
from dataclasses import dataclass
from pathlib import Path

import mlx.core as mx
import numpy as np

# macOS F_NOCACHE fcntl command
_F_NOCACHE = getattr(fcntl, "F_NOCACHE", 48)

DTYPE_ITEMSIZE = {
    "BOOL": 1,
    "U8": 1,
    "I8": 1,
    "F8_E4M3": 1,
    "I16": 2,
    "U16": 2,
    "F16": 2,
    "BF16": 2,
    "I32": 4,
    "U32": 4,
    "F32": 4,
    "I64": 8,
    "U64": 8,
    "F64": 8,
}

DTYPE_TO_MLX = {
    "U8": mx.uint8,
    "I8": mx.int8,
    "U16": mx.uint16,
    "I16": mx.int16,
    "F16": mx.float16,
    "BF16": mx.bfloat16,
    "U32": mx.uint32,
    "I32": mx.int32,
    "F32": mx.float32,
}

DTYPE_TO_NUMPY_VIEW = {
    "U8": np.uint8,
    "I8": np.int8,
    "U16": np.uint16,
    "I16": np.int16,
    "F16": np.float16,
    "BF16": np.uint16,  # raw 16-bit view; converted via mx.array(...).view(mx.bfloat16)
    "U32": np.uint32,
    "I32": np.int32,
    "F32": np.float32,
}


@dataclass(frozen=True)
class TensorSliceInfo:
    name: str
    shard_path: Path
    fd: int
    dtype: str
    shape: tuple[int, ...]
    data_offset: int  # Absolute byte offset in shard file
    nbytes: int

    @property
    def row_bytes(self) -> int:
        if not self.shape:
            return self.nbytes
        return self.nbytes // self.shape[0]


class SafetensorsShardIndex:
    """Indexes tensor byte offsets across safetensors shards without loading weights."""

    def __init__(self, model_dir: str | Path, nocache: bool = True) -> None:
        self.model_dir = Path(model_dir)
        self.nocache = nocache
        self._fds: dict[Path, int] = {}
        self.tensors: dict[str, TensorSliceInfo] = {}
        self._index_shards()

    def _open_shard(self, path: Path) -> int:
        if path in self._fds:
            return self._fds[path]
        fd = os.open(str(path), os.O_RDONLY)
        if self.nocache:
            try:
                fcntl.fcntl(fd, _F_NOCACHE, 1)
            except OSError:
                pass
        self._fds[path] = fd
        return fd

    def _index_shards(self) -> None:
        shards = sorted(self.model_dir.glob("*.safetensors"))
        if not shards:
            raise FileNotFoundError(f"No .safetensors files found in {self.model_dir}")
        for shard in shards:
            fd = self._open_shard(shard)
            hdr_len_bytes = os.pread(fd, 8, 0)
            if len(hdr_len_bytes) != 8:
                raise ValueError(f"Truncated safetensors header in {shard}")
            (hdr_len,) = struct.unpack("<Q", hdr_len_bytes)
            hdr_raw = os.pread(fd, hdr_len, 8)
            header = json.loads(hdr_raw.decode("utf-8"))
            base_off = 8 + hdr_len
            for name, meta in header.items():
                if name == "__metadata__":
                    continue
                start, end = meta["data_offsets"]
                self.tensors[name] = TensorSliceInfo(
                    name=name,
                    shard_path=shard,
                    fd=fd,
                    dtype=meta["dtype"],
                    shape=tuple(meta["shape"]),
                    data_offset=base_off + start,
                    nbytes=end - start,
                )

    def get(self, name: str) -> TensorSliceInfo:
        return self.tensors[name]

    def has(self, name: str) -> bool:
        return name in self.tensors

    def close(self) -> None:
        for fd in self._fds.values():
            try:
                os.close(fd)
            except OSError:
                pass
        self._fds.clear()

    def __enter__(self) -> "SafetensorsShardIndex":
        return self

    def __exit__(self, *exc) -> None:
        self.close()

    def __del__(self) -> None:
        self.close()


def raw_bytes_to_mlx(buf: np.ndarray, dtype_str: str, shape: tuple[int, ...]) -> mx.array:
    """Convert raw uint8 buffer read from safetensors into an MLX array of the exact dtype."""
    if dtype_str == "BF16":
        u16 = buf.view(np.uint16).reshape(shape)
        return mx.array(u16).view(mx.bfloat16)
    np_dt = DTYPE_TO_NUMPY_VIEW[dtype_str]
    return mx.array(buf.view(np_dt).reshape(shape))
