"""ctypes bindings for libmflashkv_io.dylib (L0/L1/L2 native Metal/APFS engine)."""

from __future__ import annotations

import ctypes
from dataclasses import dataclass
from pathlib import Path

import numpy as np


class _MFlashKVConfig(ctypes.Structure):
    _fields_ = [
        ("kv_store_path", ctypes.c_char_p),
        ("num_kv_layers", ctypes.c_uint32),
        ("page_bytes", ctypes.c_uint32),
        ("cache_capacity_pages", ctypes.c_uint32),
        ("io_threads", ctypes.c_uint32),
        ("use_metal_shared", ctypes.c_uint32),
        ("encrypt_pages", ctypes.c_uint32),
        ("open_existing", ctypes.c_uint32),
        ("writeback_mode", ctypes.c_uint32),
    ]


class BlockIndexEntry(ctypes.Structure):
    """Exact 128-byte in-RAM block index entry per (layer_slot, page_id)."""

    _fields_ = [
        ("page_id", ctypes.c_uint32),
        ("token_start", ctypes.c_uint32),
        ("valid_tokens", ctypes.c_uint16),
        ("flags", ctypes.c_uint16),
        ("kv_scale", ctypes.c_float),
        ("summary", ctypes.c_uint8 * 112),
    ]


assert ctypes.sizeof(BlockIndexEntry) == 128


class _MFlashKVStats(ctypes.Structure):
    _fields_ = [
        ("kv_hits", ctypes.c_uint64),
        ("kv_misses", ctypes.c_uint64),
        ("kv_evictions", ctypes.c_uint64),
        ("kv_writes", ctypes.c_uint64),
        ("kv_bytes_read", ctypes.c_uint64),
        ("kv_bytes_written", ctypes.c_uint64),
        ("expert_bytes_read", ctypes.c_uint64),
        ("ple_bytes_read", ctypes.c_uint64),
        ("total_wait_us", ctypes.c_uint64),
        ("cache_used_pages", ctypes.c_uint32),
        ("cache_capacity_pages", ctypes.c_uint32),
    ]


@dataclass(frozen=True)
class MFlashStats:
    kv_hits: int
    kv_misses: int
    kv_evictions: int
    kv_writes: int
    kv_bytes_read: int
    kv_bytes_written: int
    expert_bytes_read: int
    ple_bytes_read: int
    total_wait_us: int
    cache_used_pages: int
    cache_capacity_pages: int


def _default_lib_path() -> Path:
    ext = "dylib" if __import__("sys").platform == "darwin" else "so"
    pkg_dir = Path(__file__).resolve().parent
    bundled = pkg_dir / f"libmflashkv_io.{ext}"
    if bundled.exists():
        return bundled
    return pkg_dir.parent / "build" / f"libmflashkv_io.{ext}"


def _load_library(lib_path: Path | None = None) -> ctypes.CDLL:
    path = lib_path or _default_lib_path()
    if not path.exists():
        raise FileNotFoundError(
            f"Native library missing at {path}. Build it with: "
            "clang++ -std=c++20 -O2 -shared -fPIC -fobjc-arc "
            "-framework Foundation -framework Metal "
            "native/mflashkv_io.mm -o build/libmflashkv_io.dylib"
        )
    lib = ctypes.CDLL(str(path))
    vp = ctypes.c_void_p
    u32 = ctypes.c_uint32
    u64 = ctypes.c_uint64
    i32p = ctypes.POINTER(ctypes.c_int32)
    u32p = ctypes.POINTER(ctypes.c_uint32)
    u64p = ctypes.POINTER(ctypes.c_uint64)

    lib.mflashkv_create.argtypes = [ctypes.POINTER(_MFlashKVConfig)]
    lib.mflashkv_create.restype = vp

    lib.mflashkv_destroy.argtypes = [vp]
    lib.mflashkv_destroy.restype = None

    lib.mflashkv_cache_pool_ptr.argtypes = [vp]
    lib.mflashkv_cache_pool_ptr.restype = vp

    lib.mflashkv_cache_pool_bytes.argtypes = [vp]
    lib.mflashkv_cache_pool_bytes.restype = ctypes.c_size_t

    lib.mflashkv_put_pages.argtypes = [vp, u32, u32p, vp, u32, i32p]
    lib.mflashkv_put_pages.restype = ctypes.c_int

    lib.mflashkv_set_block_index.argtypes = [vp, u32, u32, ctypes.POINTER(BlockIndexEntry)]
    lib.mflashkv_set_block_index.restype = ctypes.c_int

    lib.mflashkv_get_block_index.argtypes = [vp, u32, u32, ctypes.POINTER(BlockIndexEntry)]
    lib.mflashkv_get_block_index.restype = ctypes.c_int

    lib.mflashkv_prefetch_kv_async.argtypes = [vp, u32, u32p, u32, i32p]
    lib.mflashkv_prefetch_kv_async.restype = u64

    lib.mflashkv_wait.argtypes = [vp, u64]
    lib.mflashkv_wait.restype = ctypes.c_int

    lib.mflashkv_unpin_slots.argtypes = [vp, i32p, u32]
    lib.mflashkv_unpin_slots.restype = None

    lib.mflashkv_gather_kv_sync.argtypes = [vp, u32, u32p, u32, i32p]
    lib.mflashkv_gather_kv_sync.restype = ctypes.c_int

    lib.mflashkv_gather_copy_sync.argtypes = [vp, u32, u32p, u32, vp]
    lib.mflashkv_gather_copy_sync.restype = ctypes.c_int

    lib.mflashkv_read_file_async.argtypes = [
        vp,
        ctypes.c_int,
        u64p,
        u64p,
        ctypes.POINTER(vp),
        u32,
        ctypes.c_int,
    ]
    lib.mflashkv_read_file_async.restype = u64

    lib.mflashkv_get_stats.argtypes = [vp, ctypes.POINTER(_MFlashKVStats)]
    lib.mflashkv_get_stats.restype = None

    lib.mflashkv_eviction_count.argtypes = [vp]
    lib.mflashkv_eviction_count.restype = u64

    if hasattr(lib, "mflashkv_thermal_state"):
        lib.mflashkv_thermal_state.argtypes = []
        lib.mflashkv_thermal_state.restype = ctypes.c_int

    if hasattr(lib, "mflashkv_flush_dirty"):
        lib.mflashkv_flush_dirty.argtypes = [vp]
        lib.mflashkv_flush_dirty.restype = ctypes.c_int

    lib.mflashkv_save_session_index.argtypes = [vp, ctypes.c_char_p]
    lib.mflashkv_save_session_index.restype = ctypes.c_int

    lib.mflashkv_load_session_index.argtypes = [vp, ctypes.c_char_p]
    lib.mflashkv_load_session_index.restype = ctypes.c_int

    if hasattr(lib, "mflashkv_bc5_pack_kv"):
        lib.mflashkv_bc5_pack_kv.argtypes = [vp, vp, u32, u32, u32, u32, vp, vp]
        lib.mflashkv_bc5_pack_kv.restype = ctypes.c_int
    if hasattr(lib, "mflashkv_bc5_tmu_unpack_kv"):
        lib.mflashkv_bc5_tmu_unpack_kv.argtypes = [vp, vp, u32, u32, u32, u32, vp, vp]
        lib.mflashkv_bc5_tmu_unpack_kv.restype = ctypes.c_int
    if hasattr(lib, "mflashkv_bc5_tmu_sdpa_decode"):
        lib.mflashkv_bc5_tmu_sdpa_decode.argtypes = [
            vp, vp, vp, vp, vp, u32, u32, u32, u32, u32, u32, ctypes.c_float, vp
        ]
        lib.mflashkv_bc5_tmu_sdpa_decode.restype = ctypes.c_int

    return lib


class MFlashIOEngine:
    """Managed wrapper over libmflashkv_io.dylib with zero-copy cache pool view."""

    def __init__(
        self,
        kv_store_path: str | Path,
        num_kv_layers: int = 10,
        page_bytes: int = 4096,
        cache_capacity_pages: int = 16384,
        io_threads: int = 8,
        use_metal_shared: bool = True,
        encrypt_pages: bool = False,
        open_existing: bool = False,
        writeback: bool = False,
        lib_path: Path | None = None,
    ) -> None:
        self._lib = _load_library(lib_path)
        self.kv_store_path = Path(kv_store_path)
        self.num_kv_layers = num_kv_layers
        self.page_bytes = page_bytes
        self.cache_capacity_pages = cache_capacity_pages
        self.encrypt_pages = encrypt_pages
        self.writeback = bool(writeback)

        cfg = _MFlashKVConfig(
            kv_store_path=str(self.kv_store_path).encode("utf-8"),
            num_kv_layers=num_kv_layers,
            page_bytes=page_bytes,
            cache_capacity_pages=cache_capacity_pages,
            io_threads=io_threads,
            use_metal_shared=1 if use_metal_shared else 0,
            encrypt_pages=1 if encrypt_pages else 0,
            open_existing=1 if open_existing else 0,
            writeback_mode=1 if writeback else 0,
        )
        self._handle = self._lib.mflashkv_create(ctypes.byref(cfg))
        if not self._handle:
            raise RuntimeError(f"mflashkv_create failed for {self.kv_store_path}")

        ptr = self._lib.mflashkv_cache_pool_ptr(self._handle)
        nbytes = self._lib.mflashkv_cache_pool_bytes(self._handle)
        buf_type = ctypes.c_uint8 * nbytes
        self._pool_raw = np.ctypeslib.as_array(buf_type.from_address(ptr))
        self.pool_pages = self._pool_raw.reshape(cache_capacity_pages, page_bytes)
        self._inflight_buffers: dict[int, tuple] = {}

    def close(self) -> None:
        if getattr(self, "_handle", None):
            # Ensure any pending lazy MLX ops referencing this engine complete before destroy
            try:
                import sys

                if "mlx.core" in sys.modules:
                    sys.modules["mlx.core"].synchronize()
            except Exception:
                pass
            self._lib.mflashkv_destroy(self._handle)
            self._handle = None
            if hasattr(self, "_inflight_buffers"):
                self._inflight_buffers.clear()

    def __enter__(self) -> "MFlashIOEngine":
        return self

    def __exit__(self, *exc) -> None:
        self.close()

    def __del__(self) -> None:
        self.close()

    def put_pages(
        self, layer_slot: int, page_ids: np.ndarray, page_bytes_arr: np.ndarray
    ) -> np.ndarray:
        pids = np.ascontiguousarray(page_ids, dtype=np.uint32)
        raw = np.ascontiguousarray(page_bytes_arr, dtype=np.uint8)
        count = int(pids.size)
        if raw.nbytes != count * self.page_bytes:
            raise ValueError(
                f"Expected {count * self.page_bytes} bytes for {count} pages, got {raw.nbytes}"
            )
        out_slots = np.empty(count, dtype=np.int32)
        rc = self._lib.mflashkv_put_pages(
            self._handle,
            layer_slot,
            pids.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)),
            raw.ctypes.data_as(ctypes.c_void_p),
            count,
            out_slots.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        )
        if rc != 0:
            raise OSError(f"mflashkv_put_pages failed with rc={rc}")
        return out_slots

    def set_block_index(self, layer_slot: int, page_id: int, entry: BlockIndexEntry) -> None:
        rc = self._lib.mflashkv_set_block_index(
            self._handle, layer_slot, page_id, ctypes.byref(entry)
        )
        if rc != 0:
            raise RuntimeError(f"mflashkv_set_block_index failed rc={rc}")

    def get_block_index(self, layer_slot: int, page_id: int) -> BlockIndexEntry:
        entry = BlockIndexEntry()
        rc = self._lib.mflashkv_get_block_index(
            self._handle, layer_slot, page_id, ctypes.byref(entry)
        )
        if rc != 0:
            raise KeyError(f"block index missing for layer={layer_slot}, page={page_id}")
        return entry

    def prefetch_kv_async(
        self, layer_slot: int, page_ids: np.ndarray
    ) -> tuple[int, np.ndarray]:
        pids = np.ascontiguousarray(page_ids, dtype=np.uint32)
        count = int(pids.size)
        out_slots = np.empty(count, dtype=np.int32)
        if count == 0:
            return 0, out_slots
        ticket = self._lib.mflashkv_prefetch_kv_async(
            self._handle,
            layer_slot,
            pids.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)),
            count,
            out_slots.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        )
        return int(ticket), out_slots

    def wait(self, ticket: int) -> None:
        if ticket == 0:
            return
        try:
            rc = self._lib.mflashkv_wait(self._handle, ticket)
            if rc != 0:
                raise OSError(f"mflashkv_wait failed rc={rc} for ticket={ticket}")
        finally:
            self._inflight_buffers.pop(ticket, None)

    def unpin_slots(self, slots: np.ndarray) -> None:
        if slots.size == 0:
            return
        s = np.ascontiguousarray(slots, dtype=np.int32)
        self._lib.mflashkv_unpin_slots(
            self._handle,
            s.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            int(s.size),
        )

    def gather_kv_sync(self, layer_slot: int, page_ids: np.ndarray) -> np.ndarray:
        pids = np.ascontiguousarray(page_ids, dtype=np.uint32)
        count = int(pids.size)
        out_slots = np.empty(count, dtype=np.int32)
        if count == 0:
            return out_slots
        rc = self._lib.mflashkv_gather_kv_sync(
            self._handle,
            layer_slot,
            pids.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)),
            count,
            out_slots.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        )
        if rc != 0:
            raise OSError(f"mflashkv_gather_kv_sync failed rc={rc}")
        if np.any(out_slots < 0):
            self.unpin_slots(out_slots[out_slots >= 0])
            raise RuntimeError(
                f"LRU cache capacity ({self.cache_capacity_pages}) exceeded by gather of {count} pages"
            )
        return out_slots

    def gather_copy_sync(
        self, layer_slot: int, page_ids: np.ndarray, dst: np.ndarray | None = None
    ) -> np.ndarray:
        """Gather pages and copy into a contiguous [count, page_bytes] uint8 buffer in one C++ call."""
        pids = np.ascontiguousarray(page_ids, dtype=np.uint32)
        count = int(pids.size)
        if (
            dst is None
            or dst.dtype != np.uint8
            or not dst.flags["C_CONTIGUOUS"]
            or dst.ndim != 2
            or dst.shape[0] < count
            or dst.shape[1] != self.page_bytes
        ):
            out = np.empty((count, self.page_bytes), dtype=np.uint8)
        else:
            out = dst[:count]
        if count == 0:
            return out
        rc = self._lib.mflashkv_gather_copy_sync(
            self._handle,
            layer_slot,
            pids.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)),
            count,
            out.ctypes.data_as(ctypes.c_void_p),
        )
        if rc != 0:
            raise RuntimeError(
                f"mflashkv_gather_copy_sync failed rc={rc} (count={count}, cap={self.cache_capacity_pages})"
            )
        return out

    def read_file_async(
        self,
        fd: int,
        offsets: np.ndarray,
        sizes: np.ndarray,
        dst_buffers: list[np.ndarray],
        priority: int = 0,
    ) -> int:
        offs = np.ascontiguousarray(offsets, dtype=np.uint64)
        szs = np.ascontiguousarray(sizes, dtype=np.uint64)
        count = len(dst_buffers)
        if int(offs.size) != count or int(szs.size) != count:
            raise ValueError(
                f"read_file_async length mismatch: offsets={offs.size}, sizes={szs.size}, dst={count}"
            )
        for i, buf in enumerate(dst_buffers):
            if not buf.flags["C_CONTIGUOUS"]:
                raise ValueError(f"read_file_async dst_buffers[{i}] must be C-contiguous")
            if buf.nbytes < int(szs[i]):
                raise ValueError(
                    f"read_file_async dst_buffers[{i}] too small ({buf.nbytes} < {int(szs[i])})"
                )
        ptr_arr = (ctypes.c_void_p * count)(
            *(buf.ctypes.data for buf in dst_buffers)
        )
        ticket = int(
            self._lib.mflashkv_read_file_async(
                self._handle,
                fd,
                offs.ctypes.data_as(ctypes.POINTER(ctypes.c_uint64)),
                szs.ctypes.data_as(ctypes.POINTER(ctypes.c_uint64)),
                ptr_arr,
                count,
                priority,
            )
        )
        if ticket != 0:
            self._inflight_buffers[ticket] = (offs, szs, list(dst_buffers), ptr_arr)
        return ticket

    @property
    def handle_ptr(self) -> int:
        return int(self._handle)

    @staticmethod
    def thermal_state(lib_path: str | Path | None = None) -> str:
        """Query macOS thermal state for NVMe QD pacing ('nominal'|'fair'|'serious'|'critical')."""
        names = ("nominal", "fair", "serious", "critical")
        try:
            lib = _load_library(Path(lib_path) if lib_path is not None else None)
            if hasattr(lib, "mflashkv_thermal_state"):
                idx = int(lib.mflashkv_thermal_state())
                if 0 <= idx < len(names):
                    return names[idx]
        except Exception:
            pass
        return "nominal"

    @staticmethod
    def probe_storage_tier(target_dir: str | Path) -> dict[str, object]:
        """Fast (~15 ms) 4 KiB F_NOCACHE random-read probe + OS solid-state check.

        Classifies backing storage as 'nvme_ssd', 'usb_ssd', or 'hdd_or_slow' so users
        get an immediate warning if --model or --session-dir is placed on a rotational HDD.
        """
        import fcntl
        import os
        import subprocess
        import sys
        import tempfile
        import time

        probe_dir = Path(target_dir)
        while not probe_dir.exists() and probe_dir != probe_dir.parent:
            probe_dir = probe_dir.parent
        solid_state: bool | None = None
        if sys.platform == "darwin":
            try:
                out = subprocess.run(
                    ["diskutil", "info", str(probe_dir)],
                    capture_output=True,
                    text=True,
                    timeout=2.0,
                ).stdout
                for line in out.splitlines():
                    if "Solid State:" in line:
                        solid_state = "Yes" in line
                        break
            except Exception:
                pass

        iops = 0.0
        try:
            with tempfile.NamedTemporaryFile(dir=probe_dir, prefix=".mlx_nvme_probe_", delete=True) as tf:
                tf.write(b"\x5a" * (4096 * 64))
                tf.flush()
                os.fsync(tf.fileno())
                fd = os.open(tf.name, os.O_RDONLY)
                try:
                    f_nocache = getattr(fcntl, "F_NOCACHE", 48)
                    if sys.platform == "darwin":
                        fcntl.fcntl(fd, f_nocache, 1)
                    n_reads = 64
                    t0 = time.perf_counter()
                    for i in range(n_reads):
                        os.pread(fd, 4096, ((i * 19) % 64) * 4096)
                    dt = max(time.perf_counter() - t0, 1e-6)
                    iops = n_reads / dt
                finally:
                    os.close(fd)
        except Exception:
            pass

        if solid_state is False or (iops > 0.0 and iops < 500.0):
            tier = "hdd_or_slow"
            warning = (
                f"Backing path {probe_dir} appears to be a slow/rotational drive "
                f"(solid_state={solid_state}, ~{iops:.0f} 4K IOPS). Move models/sessions to internal APFS NVMe."
            )
        elif iops >= 5000.0 or solid_state is True:
            tier = "nvme_ssd"
            warning = None
        else:
            tier = "usb_ssd"
            warning = None
        return {
            "path": str(probe_dir),
            "tier": tier,
            "solid_state": solid_state,
            "rand4k_iops": round(iops, 1),
            "warning": warning,
        }

    @property
    def has_evictions(self) -> bool:
        return bool(self._lib.mflashkv_eviction_count(self._handle) > 0)

    def bc5_pack_kv(
        self,
        k_bf16_u16: np.ndarray,
        v_bf16_u16: np.ndarray,
        n_pages: int,
        n_kv_heads: int,
        head_dim: int,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Pack BF16 K/V [n_pages*4, n_kv_heads, head_dim] into BC5_RGSnorm pages (4 bits/val)."""
        if not hasattr(self._lib, "mflashkv_bc5_pack_kv"):
            raise RuntimeError("BC5 TMU support requires macOS Metal libmflashkv_io.dylib.")
        k_c = np.ascontiguousarray(k_bf16_u16, dtype=np.uint16)
        v_c = np.ascontiguousarray(v_bf16_u16, dtype=np.uint16)
        out_pages = np.empty((n_pages, self.page_bytes), dtype=np.uint8)
        out_scales = np.empty((n_pages, 2, n_kv_heads), dtype=np.float32)
        rc = self._lib.mflashkv_bc5_pack_kv(
            k_c.ctypes.data,
            v_c.ctypes.data,
            int(n_pages),
            int(n_kv_heads),
            int(head_dim),
            int(self.page_bytes),
            out_pages.ctypes.data,
            out_scales.ctypes.data,
        )
        if rc != 0:
            raise RuntimeError(f"mflashkv_bc5_pack_kv failed rc={rc}")
        return out_pages, out_scales

    def bc5_tmu_unpack_kv(
        self,
        raw_pages: np.ndarray,
        scales: np.ndarray,
        n_pages: int,
        n_kv_heads: int,
        head_dim: int,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Decode BC5_RGSnorm pages via Apple Silicon Metal hardware TMU into [n_kv_heads, n_pages*4, head_dim] BF16 u16."""
        if not hasattr(self._lib, "mflashkv_bc5_tmu_unpack_kv"):
            raise RuntimeError("BC5 TMU support requires macOS Metal libmflashkv_io.dylib.")
        raw_c = np.ascontiguousarray(raw_pages, dtype=np.uint8)
        sc_c = np.ascontiguousarray(scales, dtype=np.float32)
        out_k = np.empty((n_kv_heads, n_pages * 4, head_dim), dtype=np.uint16)
        out_v = np.empty((n_kv_heads, n_pages * 4, head_dim), dtype=np.uint16)
        rc = self._lib.mflashkv_bc5_tmu_unpack_kv(
            raw_c.ctypes.data,
            sc_c.ctypes.data,
            int(n_pages),
            int(n_kv_heads),
            int(head_dim),
            int(self.page_bytes),
            out_k.ctypes.data,
            out_v.ctypes.data,
        )
        if rc != 0:
            raise RuntimeError(f"mflashkv_bc5_tmu_unpack_kv failed rc={rc}")
        return out_k, out_v

    def bc5_tmu_sdpa_decode(
        self,
        q_bf16_u16: np.ndarray,
        raw_pages: np.ndarray,
        scales: np.ndarray,
        n_pages: int,
        n_q_heads: int,
        n_kv_heads: int,
        head_dim: int,
        sm_scale: float,
        tail_k_u16: np.ndarray | None = None,
        tail_v_u16: np.ndarray | None = None,
    ) -> np.ndarray:
        """Fused S==1 GQA/MHA decode-attention directly over hardware Metal TMU BC5_RGSnorm texture."""
        if not hasattr(self._lib, "mflashkv_bc5_tmu_sdpa_decode"):
            raise RuntimeError("Fused BC5 TMU SDPA requires macOS Metal libmflashkv_io.dylib.")
        q_c = np.ascontiguousarray(q_bf16_u16, dtype=np.uint16)
        raw_c = np.ascontiguousarray(raw_pages, dtype=np.uint8) if n_pages > 0 else np.empty(0, dtype=np.uint8)
        sc_c = np.ascontiguousarray(scales, dtype=np.float32) if n_pages > 0 else np.empty(0, dtype=np.float32)
        n_tail = int(tail_k_u16.shape[0]) if tail_k_u16 is not None else 0
        tk_c = np.ascontiguousarray(tail_k_u16, dtype=np.uint16) if n_tail > 0 else None
        tv_c = np.ascontiguousarray(tail_v_u16, dtype=np.uint16) if n_tail > 0 else None
        out = np.empty((n_q_heads, head_dim), dtype=np.uint16)
        rc = self._lib.mflashkv_bc5_tmu_sdpa_decode(
            q_c.ctypes.data,
            raw_c.ctypes.data if n_pages > 0 else 0,
            sc_c.ctypes.data if n_pages > 0 else 0,
            tk_c.ctypes.data if tk_c is not None else 0,
            tv_c.ctypes.data if tv_c is not None else 0,
            int(n_pages),
            int(n_tail),
            int(n_q_heads),
            int(n_kv_heads),
            int(head_dim),
            int(self.page_bytes),
            float(sm_scale),
            out.ctypes.data,
        )
        if rc != 0:
            raise RuntimeError(f"mflashkv_bc5_tmu_sdpa_decode failed rc={rc}")
        return out

    def flush(self) -> None:
        """Flush all dirty write-back RAM pages to APFS NVMe."""
        if getattr(self, "_handle", None) and hasattr(self._lib, "mflashkv_flush_dirty"):
            rc = self._lib.mflashkv_flush_dirty(self._handle)
            if rc != 0:
                raise RuntimeError(f"mflashkv_flush_dirty failed rc={rc}")

    def save_session_index(self, index_path: str | Path) -> None:
        rc = self._lib.mflashkv_save_session_index(
            self._handle, str(index_path).encode("utf-8")
        )
        if rc != 0:
            raise OSError(f"mflashkv_save_session_index failed rc={rc}")

    def load_session_index(self, index_path: str | Path) -> None:
        rc = self._lib.mflashkv_load_session_index(
            self._handle, str(index_path).encode("utf-8")
        )
        if rc != 0:
            raise OSError(f"mflashkv_load_session_index failed rc={rc}")

    def stats(self) -> MFlashStats:
        st = _MFlashKVStats()
        self._lib.mflashkv_get_stats(self._handle, ctypes.byref(st))
        return MFlashStats(
            kv_hits=st.kv_hits,
            kv_misses=st.kv_misses,
            kv_evictions=st.kv_evictions,
            kv_writes=st.kv_writes,
            kv_bytes_read=st.kv_bytes_read,
            kv_bytes_written=st.kv_bytes_written,
            expert_bytes_read=st.expert_bytes_read,
            ple_bytes_read=st.ple_bytes_read,
            total_wait_us=st.total_wait_us,
            cache_used_pages=st.cache_used_pages,
            cache_capacity_pages=st.cache_capacity_pages,
        )
