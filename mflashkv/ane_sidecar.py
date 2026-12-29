"""Optional Apple Silicon ANE sidecar bridge (PreCog-kv v1.5.0 seqlock ABI).

Implements a zero-dependency reader for the 4 KiB page-aligned lock-free atomic
seqlock (`PrecogSeqlockPage` from b-ostrov/PreCog-kv `ane_sidecar/seqlock.h`).

Design boundary:
- Strictly opt-in (`--ane-sidecar <seqlock_mmap_path>`).
- Ephemeral per-turn routing & steering metadata only; NEVER mutates or
  persists into exact `--session-dir` NVMe KV checkpoints.
"""

from __future__ import annotations

import mmap
import os
import platform
import struct
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

PRECOG_SEQLOCK_PAGE_BYTES = 4096
# Exact C struct layout of PrecogSeqlockPage (64 bytes at offset 0 of 4 KiB page):
#   uint64_t seq;
#   uint64_t publish_timestamp_ns;
#   uint32_t route_id;              // 0=native, 1=projector, 2=mapper, 3=exact_id_bypass
#   uint32_t reasoning_budget;      // 0, 80, 192, 384
#   float    p_none;                // Gatekeeper P(no_tool)
#   uint32_t exact_id_flags;
#   uint32_t active_surface_slot;   // 0 or 1
#   uint32_t k_slots;               // 16 (projector) or 512/1024 (mapper)
#   uint32_t n_qsa_layers;          // 10 (Qwen4-35B) or 12 (Qwen3.8-122B)
#   uint32_t k_bytes_per_row;
#   uint32_t v_bytes_per_row;
#   uint32_t idx_bytes_per_row;
#   uint64_t frames_published;
_SEQLOCK_FMT = "<QQIIfIIIIIIIQ"
_SEQLOCK_SIZE = struct.calcsize(_SEQLOCK_FMT)

ROUTE_NAMES = {
    0: "native",
    1: "projector",
    2: "mapper",
    3: "exact_id_bypass",
}


@dataclass(frozen=True)
class PrecogRouteDecision:
    seq: int
    publish_timestamp_ns: int
    route_id: int
    route_name: str
    reasoning_budget: int
    p_none: float
    exact_id_flags: int
    active_surface_slot: int
    k_slots: int
    n_qsa_layers: int
    k_bytes_per_row: int
    v_bytes_per_row: int
    idx_bytes_per_row: int
    frames_published: int


class PrecogSeqlockReader:
    """Lock-free reader for a 4 KiB PrecogSeqlockPage shared-memory file."""

    def __init__(self, seqlock_path: str | Path) -> None:
        self.path = Path(seqlock_path)
        if not self.path.exists():
            raise FileNotFoundError(f"ANE sidecar seqlock file not found: {self.path}")
        if self.path.stat().st_size < PRECOG_SEQLOCK_PAGE_BYTES:
            raise ValueError(
                f"ANE sidecar seqlock file too small ({self.path.stat().st_size} < {PRECOG_SEQLOCK_PAGE_BYTES} bytes)"
            )
        self._fd = os.open(str(self.path), os.O_RDONLY)
        self._mm = mmap.mmap(self._fd, PRECOG_SEQLOCK_PAGE_BYTES, access=mmap.ACCESS_READ)

    def read(self, max_retries: int = 64) -> PrecogRouteDecision:
        """Read a consistent snapshot using the seqlock protocol."""
        for _ in range(max_retries):
            s1 = struct.unpack_from("<Q", self._mm, 0)[0]
            if s1 & 1:
                time.sleep(0.00001)
                continue
            raw = bytes(self._mm[:_SEQLOCK_SIZE])
            s2 = struct.unpack_from("<Q", self._mm, 0)[0]
            if s1 == s2 and (s2 & 1) == 0:
                fields = struct.unpack(_SEQLOCK_FMT, raw)
                route_id = int(fields[2])
                return PrecogRouteDecision(
                    seq=int(fields[0]),
                    publish_timestamp_ns=int(fields[1]),
                    route_id=route_id,
                    route_name=ROUTE_NAMES.get(route_id, f"unknown_{route_id}"),
                    reasoning_budget=int(fields[3]),
                    p_none=float(fields[4]),
                    exact_id_flags=int(fields[5]),
                    active_surface_slot=int(fields[6]),
                    k_slots=int(fields[7]),
                    n_qsa_layers=int(fields[8]),
                    k_bytes_per_row=int(fields[9]),
                    v_bytes_per_row=int(fields[10]),
                    idx_bytes_per_row=int(fields[11]),
                    frames_published=int(fields[12]),
                )
        raise TimeoutError(f"PrecogSeqlockReader exceeded {max_retries} retries on {self.path}")

    def close(self) -> None:
        if getattr(self, "_mm", None) is not None:
            self._mm.close()
            self._mm = None
        if getattr(self, "_fd", -1) >= 0:
            os.close(self._fd)
            self._fd = -1

    def __enter__(self) -> "PrecogSeqlockReader":
        return self

    def __exit__(self, *args: Any) -> None:
        self.close()


def check_ane_sidecar_support() -> dict[str, Any]:
    """Report Apple Silicon ANE sidecar readiness without heavy imports."""
    is_mac_arm = platform.system() == "Darwin" and platform.machine() == "arm64"
    return {
        "supported": is_mac_arm,
        "platform": platform.system(),
        "arch": platform.machine(),
        "seqlock_page_bytes": PRECOG_SEQLOCK_PAGE_BYTES,
        "seqlock_struct_bytes": _SEQLOCK_SIZE,
    }
