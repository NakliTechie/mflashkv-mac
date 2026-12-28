"""Cold MoE routed expert SSD streaming and L+1 lookahead predictor.

Design:
  - Contiguous per-layer expert slab `[max_resident_experts, *shape]` so `mx.gather_qmm`
    indexes LRU slots directly with zero `mx.stack` copies.
  - When `max_resident_experts >= num_experts` (e.g. 256 on 64 GB Macs), the full
    contiguous slab stays resident after first load: zero redundant prefill SSD reads
    and zero CPU-GPU `mx.eval` syncs during decode.
  - When `max_resident_experts < num_experts` (16-24 GB Macs), prefill uses a 9-read
    sequential slab + sorted `mx.gather_qmm` (warm-seeding the LRU slab at zero extra
    I/O), and decode uses the contiguous LRU slab + non-blocking L+1 staging buffer
    (no-evict rule).
"""

from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass
from typing import Any

import mlx.core as mx
import mlx.nn as nn
import numpy as np

from mflashkv.io_engine import MFlashIOEngine
from mflashkv.safetensors_index import SafetensorsShardIndex, TensorSliceInfo, raw_bytes_to_mlx

try:
    from mflashkv import _cpp_ops as _CPP_OPS
except ImportError:
    _CPP_OPS = None

_TAGS = (
    "gate_proj.weight",
    "gate_proj.scales",
    "gate_proj.biases",
    "up_proj.weight",
    "up_proj.scales",
    "up_proj.biases",
    "down_proj.weight",
    "down_proj.scales",
    "down_proj.biases",
)


@dataclass
class _PendingExpertRead:
    expert_id: int
    tickets: list[int]
    buffers: dict[str, tuple[np.ndarray, TensorSliceInfo]]
    speculative: bool


@dataclass
class ExpertCacheStats:
    hits: int = 0
    misses: int = 0
    evictions: int = 0
    prefetch_issued: int = 0
    prefetch_hits: int = 0
    prefetch_skipped_no_evict: int = 0


class LayerExpertStore:
    """Contiguous-slab LRU cache + non-blocking speculative staging buffer for one MoE layer."""

    def __init__(
        self,
        layer_idx: int,
        shard_index: SafetensorsShardIndex,
        engine: MFlashIOEngine,
        max_resident_experts: int = 56,
        max_speculative_slots: int = 8,
        group_size: int = 64,
        bits: int = 4,
        eviction_policy: str = "ema",
    ) -> None:
        self.layer_idx = layer_idx
        self.shard_index = shard_index
        self.engine = engine
        self.max_speculative_slots = max_speculative_slots
        self.group_size = group_size
        self.bits = bits
        self.eviction_policy = eviction_policy

        prefix = f"model.layers.{layer_idx}.mlp.switch_mlp"
        self.proj_infos: dict[str, TensorSliceInfo | None] = {}
        for tag in _TAGS:
            key = f"{prefix}.{tag}"
            self.proj_infos[tag] = shard_index.get(key) if shard_index.has(key) else None

        self.num_experts = self.proj_infos["gate_proj.weight"].shape[0]
        self.max_resident_experts = min(max_resident_experts, self.num_experts)
        self.is_full_capacity = self.max_resident_experts >= self.num_experts

        # Contiguous Metal slabs: tag -> mx.array of shape [max_resident_experts, *expert_shape]
        self._slab: dict[str, mx.array] | None = None
        self._full_loaded: bool = False

        # LRU map: expert_id -> slot index in [0, max_resident_experts)
        self._lru: OrderedDict[int, int] = OrderedDict()
        # Multi-timescale EMA + online L->L+1 co-activation tracker (C++ when available)
        self._tracker = _CPP_OPS.ExpertTracker(self.num_experts) if _CPP_OPS is not None else None
        self._ema_fast = np.zeros(self.num_experts, dtype=np.float32)
        self._ema_slow = np.zeros(self.num_experts, dtype=np.float32)
        self._last_active: list[int] = []
        self._pending_prev_eids: list[int] | None = None
        self._prev_layer_store: LayerExpertStore | None = None
        self._free_slots: list[int] = list(range(self.max_resident_experts - 1, -1, -1))
        self._pending: dict[int, _PendingExpertRead] = {}
        self._draining: list[_PendingExpertRead] = []
        self.stats = ExpertCacheStats()

    def _evict_one(self, protected: set[int]) -> int:
        """Evict one resident expert (never evicting `protected`) and return its freed slot."""
        if self.eviction_policy == "ema":
            if self._tracker is not None:
                best_eid = self._tracker.pick_victim(list(self._lru.keys()), list(protected))
                if best_eid >= 0:
                    slot = self._lru.pop(best_eid)
                    self.stats.evictions += 1
                    return slot
            else:
                best_eid = -1
                best_score = float("inf")
                for eid in self._lru:
                    if eid in protected:
                        continue
                    score = 0.4 * float(self._ema_fast[eid]) + 0.6 * float(self._ema_slow[eid])
                    if score < best_score:
                        best_score = score
                        best_eid = eid
                if best_eid >= 0:
                    slot = self._lru.pop(best_eid)
                    self.stats.evictions += 1
                    return slot
        # Fallback: plain LRU
        for eid in list(self._lru.keys()):
            if eid not in protected:
                slot = self._lru.pop(eid)
                self.stats.evictions += 1
                return slot
        raise RuntimeError(
            f"LayerExpertStore capacity ({self.max_resident_experts}) is smaller than "
            f"protected active experts ({len(protected)}); increase experts_per_layer."
        )

    def record_transition(self, prev_eids: list[int], curr_eids: list[int]) -> None:
        """Update online L->L+1 co-activation matrix."""
        if self._tracker is not None:
            self._tracker.record_transition(prev_eids, curr_eids)

    def predict_next_experts(self, curr_eids: list[int], top_k: int) -> list[int]:
        """Predict top-K experts for the next MoE layer from learned L->L+1 transitions."""
        if self._tracker is not None:
            return list(self._tracker.predict_next(curr_eids, top_k))
        return []

    def _ensure_slab_allocated(self) -> None:
        if self._slab is not None:
            return
        from mflashkv.safetensors_index import DTYPE_TO_MLX

        slab: dict[str, mx.array] = {}
        for tag, info in self.proj_infos.items():
            if info is None:
                continue
            slab[tag] = mx.zeros(
                (self.max_resident_experts, *info.shape[1:]),
                dtype=DTYPE_TO_MLX[info.dtype],
            )
        mx.eval(*slab.values())
        self._slab = slab

    def load_full_layer_slab(self) -> dict[str, mx.array]:
        """Read all experts for this layer in 9 sequential preads.

        If `is_full_capacity` is True, caches the slab permanently so subsequent
        prefill chunks and all decode steps do zero SSD reads and zero syncs.
        """
        if self._full_loaded and self._slab is not None:
            return self._slab

        reads_by_fd: dict[int, tuple[list[int], list[int], list[np.ndarray]]] = {}
        buffers: dict[str, tuple[np.ndarray, TensorSliceInfo]] = {}
        for tag, info in self.proj_infos.items():
            if info is None:
                continue
            buf = np.empty(info.nbytes, dtype=np.uint8)
            buffers[tag] = (buf, info)
            offs, szs, dsts = reads_by_fd.setdefault(info.fd, ([], [], []))
            offs.append(info.data_offset)
            szs.append(info.nbytes)
            dsts.append(buf)

        tickets = []
        for fd, (offs, szs, dsts) in reads_by_fd.items():
            tickets.append(
                self.engine.read_file_async(
                    fd,
                    np.array(offs, dtype=np.uint64),
                    np.array(szs, dtype=np.uint64),
                    dsts,
                    priority=0,
                )
            )
        for t in tickets:
            self.engine.wait(t)

        slab: dict[str, mx.array] = {}
        for tag, (buf, info) in buffers.items():
            slab[tag] = raw_bytes_to_mlx(buf, info.dtype, info.shape)
        mx.eval(*slab.values())

        if self.is_full_capacity:
            self._slab = slab
            self._full_loaded = True
            self._free_slots.clear()
            self._lru = OrderedDict((i, i) for i in range(self.num_experts))
        return slab

    def seed_lru_from_slab(self, slab: dict[str, mx.array], hot_expert_ids: list[int]) -> None:
        """Warm-seed the contiguous LRU slab from a transient prefill slab at zero SSD cost."""
        if self._full_loaded:
            return
        self._ensure_slab_allocated()
        assert self._slab is not None

        chosen = [int(e) for e in hot_expert_ids[: self.max_resident_experts]]
        if not chosen:
            return
        protected = set(chosen)
        idx_mx = mx.array(chosen, dtype=mx.int32)
        slots_to_fill: list[int] = []
        for eid in chosen:
            if eid in self._lru:
                self._lru.move_to_end(eid)
                slots_to_fill.append(self._lru[eid])
            else:
                if self._free_slots:
                    slot = self._free_slots.pop()
                else:
                    slot = self._evict_one(protected)
                self._lru[eid] = slot
                slots_to_fill.append(slot)

        slot_mx = mx.array(slots_to_fill, dtype=mx.int32)
        for tag, arr in self._slab.items():
            arr[slot_mx] = mx.take(slab[tag], idx_mx, axis=0)
            self._slab[tag] = arr
        mx.eval(*self._slab.values())

    def _enqueue_expert_read(self, expert_id: int, speculative: bool) -> None:
        if self._full_loaded or expert_id in self._lru or expert_id in self._pending:
            return
        if speculative:
            in_flight_spec = sum(1 for p in self._pending.values() if p.speculative)
            if in_flight_spec >= self.max_speculative_slots:
                self.stats.prefetch_skipped_no_evict += 1
                return

        reads_by_fd: dict[int, tuple[list[int], list[int], list[np.ndarray]]] = {}
        buffers: dict[str, tuple[np.ndarray, TensorSliceInfo]] = {}
        for tag, info in self.proj_infos.items():
            if info is None:
                continue
            rb = info.row_bytes
            buf = np.empty(rb, dtype=np.uint8)
            buffers[tag] = (buf, info)
            offs, szs, dsts = reads_by_fd.setdefault(info.fd, ([], [], []))
            offs.append(info.data_offset + expert_id * rb)
            szs.append(rb)
            dsts.append(buf)

        tickets = []
        for fd, (offs, szs, dsts) in reads_by_fd.items():
            tickets.append(
                self.engine.read_file_async(
                    fd,
                    np.array(offs, dtype=np.uint64),
                    np.array(szs, dtype=np.uint64),
                    dsts,
                    priority=0,
                )
            )
        self._pending[expert_id] = _PendingExpertRead(
            expert_id=expert_id,
            tickets=tickets,
            buffers=buffers,
            speculative=speculative,
        )
        if speculative:
            self.stats.prefetch_issued += 1

    def prefetch_async(self, expert_ids: list[int]) -> None:
        if self._full_loaded:
            return
        for eid in expert_ids:
            self._enqueue_expert_read(int(eid), speculative=True)

    def discard_unused_speculative(self) -> None:
        if self._draining:
            for pend in self._draining:
                for t in pend.tickets:
                    self.engine.wait(t)
            self._draining.clear()
        stale = [eid for eid, p in self._pending.items() if p.speculative]
        for eid in stale:
            self._draining.append(self._pending.pop(eid))

    def ensure_experts_in_slab(self, expert_ids: list[int]) -> tuple[dict[str, mx.array], list[int]]:
        """Ensure all requested experts reside in `self._slab` and return `(slab, slot_indices)`."""
        if self._full_loaded and self._slab is not None:
            self.stats.hits += len(expert_ids)
            return self._slab, expert_ids

        self._ensure_slab_allocated()
        assert self._slab is not None

        unique_needed = sorted(set(int(e) for e in expert_ids))
        protected = set(unique_needed)
        self._last_active = unique_needed
        # Record exact same-token L -> L+1 co-activation transition on previous layer's tracker
        if self._prev_layer_store is not None and self._pending_prev_eids:
            self._prev_layer_store.record_transition(self._pending_prev_eids, unique_needed)
            self._pending_prev_eids = None
        # Update multi-timescale EMA frequency/recency scores (C++ fast path or NumPy fallback)
        if self._tracker is not None:
            self._tracker.record_active(unique_needed)
        else:
            self._ema_fast *= 0.85
            self._ema_slow *= 0.985
            for eid in unique_needed:
                self._ema_fast[eid] += 0.15
                self._ema_slow[eid] += 0.015

        to_materialize: list[int] = []
        for eid in unique_needed:
            if eid in self._lru:
                self._lru.move_to_end(eid)
                self.stats.hits += 1
            elif eid in self._pending:
                to_materialize.append(eid)
                self.stats.hits += 1
                if self._pending[eid].speculative:
                    self.stats.prefetch_hits += 1
            else:
                self.stats.misses += 1
                self._enqueue_expert_read(eid, speculative=False)
                to_materialize.append(eid)

        if to_materialize:
            slots_updated: list[int] = []
            tag_slices: dict[str, list[mx.array]] = {t: [] for t in self._slab}
            for eid in to_materialize:
                pend = self._pending.pop(eid)
                for t in pend.tickets:
                    self.engine.wait(t)
                if self._free_slots:
                    slot = self._free_slots.pop()
                else:
                    slot = self._evict_one(protected)
                self._lru[eid] = slot
                slots_updated.append(slot)
                for tag in self._slab:
                    buf, info = pend.buffers[tag]
                    tag_slices[tag].append(raw_bytes_to_mlx(buf, info.dtype, info.shape[1:]))

            slot_mx = mx.array(slots_updated, dtype=mx.int32)
            for tag, arr in self._slab.items():
                arr[slot_mx] = mx.stack(tag_slices[tag], axis=0)
                self._slab[tag] = arr

        self.discard_unused_speculative()
        return self._slab, [self._lru[int(e)] for e in expert_ids]


class SSDSparseMoeBlock(nn.Module):
    """Drop-in SSD-streamed replacement for mlx_lm qwen4_exp SparseMoeBlock."""

    def __init__(
        self,
        orig_moe: Any,
        store: LayerExpertStore,
        next_layer_gate: Any | None = None,
        next_layer_store: LayerExpertStore | None = None,
    ) -> None:
        super().__init__()
        self.top_k = orig_moe.top_k
        self.gate = orig_moe.gate
        self.shared_expert = orig_moe.shared_expert
        self.shared_expert_gate = orig_moe.shared_expert_gate
        self.store = store
        self.next_layer_gate = next_layer_gate
        self.next_layer_store = next_layer_store

    def _run_slab_gather(
        self, x: mx.array, slab: dict[str, mx.array], idx: mx.array, w: mx.array
    ) -> mx.array:
        """Run fused `mx.gather_qmm` directly against a contiguous expert slab (zero mx.stack)."""
        from mlx_lm.layers.moe import _gather_sort, _scatter_unsort

        gs, bits = self.store.group_size, self.store.bits
        x_exp = mx.expand_dims(x, (-2, -3))
        do_sort = idx.size >= 64
        if do_sort:
            x_s, idx_s, inv_order = _gather_sort(x_exp, idx)
        else:
            x_s, idx_s, inv_order = x_exp, idx, None

        if "gate_proj.scales" in slab:
            x_up = mx.gather_qmm(
                x_s,
                slab["up_proj.weight"],
                slab["up_proj.scales"],
                slab.get("up_proj.biases"),
                rhs_indices=idx_s,
                transpose=True,
                group_size=gs,
                bits=bits,
                sorted_indices=do_sort,
            )
            x_gate = mx.gather_qmm(
                x_s,
                slab["gate_proj.weight"],
                slab["gate_proj.scales"],
                slab.get("gate_proj.biases"),
                rhs_indices=idx_s,
                transpose=True,
                group_size=gs,
                bits=bits,
                sorted_indices=do_sort,
            )
            act = nn.silu(x_gate) * x_up
            y_s = mx.gather_qmm(
                act,
                slab["down_proj.weight"],
                slab["down_proj.scales"],
                slab.get("down_proj.biases"),
                rhs_indices=idx_s,
                transpose=True,
                group_size=gs,
                bits=bits,
                sorted_indices=do_sort,
            )
        else:
            x_up = mx.gather_mm(
                x_s, slab["up_proj.weight"].swapaxes(-1, -2), rhs_indices=idx_s, sorted_indices=do_sort
            )
            x_gate = mx.gather_mm(
                x_s, slab["gate_proj.weight"].swapaxes(-1, -2), rhs_indices=idx_s, sorted_indices=do_sort
            )
            y_s = mx.gather_mm(
                nn.silu(x_gate) * x_up,
                slab["down_proj.weight"].swapaxes(-1, -2),
                rhs_indices=idx_s,
                sorted_indices=do_sort,
            )

        if do_sort:
            y_s = _scatter_unsort(y_s, inv_order, idx.shape)
        y = y_s.squeeze(-2)
        return (y * w[..., None]).sum(axis=-2).astype(x.dtype)

    def __call__(self, x: mx.array) -> mx.array:
        # Fast zero-sync path when all experts are permanently resident in the contiguous slab
        if self.store._full_loaded and self.store._slab is not None:
            logits = self.gate(x.astype(mx.float32))
            idx = mx.argpartition(-logits, self.top_k - 1, axis=-1)[..., : self.top_k]
            idx = mx.stop_gradient(idx)
            w = mx.softmax(mx.take_along_axis(logits, idx, axis=-1), axis=-1)
            self.store.stats.hits += int(idx.size)
            out = self._run_slab_gather(x, self.store._slab, idx, w)
            return out + mx.sigmoid(self.shared_expert_gate(x)) * self.shared_expert(x)

        logits = self.gate(x.astype(mx.float32))
        idx = mx.argpartition(-logits, self.top_k - 1, axis=-1)[..., : self.top_k]
        idx = mx.stop_gradient(idx)
        w = mx.softmax(mx.take_along_axis(logits, idx, axis=-1), axis=-1)

        B, S, _ = x.shape
        if B == 1 and S == 1:
            # Prefer zero-GPU-cost C++ L->L+1 co-activation predictor once warm;
            # fall back to next_layer_gate only during cold start, fused into ONE mx.eval sync.
            need_gate_fallback = (
                self.next_layer_gate is not None
                and self.next_layer_store is not None
                and not self.next_layer_store._full_loaded
                and not self.store.predict_next_experts(self.store._last_active or [0], 1)
            )
            if need_gate_fallback:
                pred_logits = self.next_layer_gate(x.astype(mx.float32))
                pred_idx = mx.argpartition(-pred_logits, self.top_k - 1, axis=-1)[..., : self.top_k]
                mx.eval(idx, pred_idx)
                eids = np.array(idx[0, 0], dtype=np.int32).tolist()
                fallback_preds = np.array(pred_idx).reshape(-1).tolist()
            else:
                mx.eval(idx)
                eids = np.array(idx[0, 0], dtype=np.int32).tolist()
                fallback_preds = []

            slab, slot_ids = self.store.ensure_experts_in_slab(eids)
            if self.next_layer_store is not None and not self.next_layer_store._full_loaded:
                self.next_layer_store._prev_layer_store = self.store
                self.next_layer_store._pending_prev_eids = eids
                coact_preds = self.store.predict_next_experts(eids, self.top_k)
                preds = coact_preds if coact_preds else fallback_preds
                if preds:
                    self.next_layer_store.prefetch_async(preds)
            slot_idx = mx.array(slot_ids, dtype=mx.uint32).reshape(1, 1, self.top_k)
            out = self._run_slab_gather(x, slab, slot_idx, w)
        else:
            slab = self.store.load_full_layer_slab()
            out = self._run_slab_gather(x, slab, idx, w)
            if not self.store._full_loaded:
                mx.eval(idx, out)
                idx_np = np.array(idx, dtype=np.int32)
                uniq, counts = np.unique(idx_np, return_counts=True)
                hot = uniq[np.argsort(-counts)].tolist()
                self.store.seed_lru_from_slab(slab, hot)
                del slab

        return out + mx.sigmoid(self.shared_expert_gate(x)) * self.shared_expert(x)
