"""Unified runner and OpenAI-compatible HTTP server for mflashkv-mac (v0.4.0).

Supports:
  - Qwen4 (`qwen4_moe` / `qwen4_exp`): full 3-surface NVMe streaming (KV + PLE + MoE),
    trained L-3 indexer or training-free Quest Level-2 Super-Box, optional K=4 speculative verify.
  - Any standard mlx-lm GQA/MHA model (Llama, Qwen3, Gemma, Mistral): drop-in NVMe-paged
    KV cache via C++20-accelerated `GenericSSDKVCache` + Quest Level-2 Super-Box.
  - Multi-session concurrency (`--max-sessions N`, `X-Session-Id` / `session_id`):
    concurrent long-context sessions with LRU eviction to NVMe so inactive sessions
    hold zero RAM LRU pages.
  - Cold-restart disk session resume (`--session-dir DIR`): atomically persists KV block
    index, FP8 scales, tail tensors, and token IDs to NVMe so sessions survive server
    restarts and resume Turn 2 with zero re-prefill.
"""

from __future__ import annotations

import ctypes
import hashlib
import json
import logging
import os
import re
import shutil
import sys
import tempfile
import threading
import time
import uuid
from collections import OrderedDict
from dataclasses import dataclass, field
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Iterator

import mlx.core as mx
import numpy as np

from mflashkv.generic_kv import BatchedSSDKVCache, GenericSSDKVCache, attach_quest_hooks, make_ssd_prompt_cache
from mflashkv.io_engine import MFlashIOEngine
from mflashkv.runtime import MFlashKVSession, load_mflashkv_model
from mflashkv.speculative import NgramDraftProposer, SpeculativeDecoder


def _sample_next_token(logits_1d: mx.array, temperature: float) -> int:
    if temperature <= 0.0:
        return int(mx.argmax(logits_1d, axis=-1).item())
    scaled = logits_1d.astype(mx.float32) / float(temperature)
    return int(mx.random.categorical(scaled).item())


def _lcp_len(a: list[int], b: list[int]) -> int:
    n = min(len(a), len(b))
    i = 0
    while i < n and a[i] == b[i]:
        i += 1
    return i


_LOG = logging.getLogger("mlx_nvme.server")
_SID_RE = re.compile(r"^[A-Za-z0-9_-]{1,64}$")
_MAX_HTTP_BODY_BYTES = 16 * 1024 * 1024


def _validate_sid(sid: str | None, allow_all: bool = False) -> str:
    if sid is None or str(sid).strip() == "":
        return "default"
    s = str(sid).strip()
    if s == "all":
        if allow_all:
            return "all"
        raise ValueError("session_id 'all' is reserved for /v1/sessions/reset.")
    if not _SID_RE.match(s):
        raise ValueError(
            "Invalid session_id: must be 1-64 characters matching [A-Za-z0-9_-]."
        )
    return s


def _clone_file_cow(src: Path, dst: Path) -> bool:
    """APFS O(1) copy-on-write clone on macOS (clonefile), with portable copy2 fallback."""
    dst.unlink(missing_ok=True)
    if sys.platform == "darwin":
        try:
            libc = ctypes.CDLL(None)
            if libc.clonefile(os.fsencode(src), os.fsencode(dst), ctypes.c_uint32(0)) == 0:
                return True
        except Exception:
            pass
    shutil.copy2(src, dst)
    return False


@dataclass
class _Qwen4BackendState:
    session: MFlashKVSession
    kv_engine: MFlashIOEngine


@dataclass
class _GenericBackendState:
    caches: list[GenericSSDKVCache]
    engine: MFlashIOEngine


@dataclass
class _SessionSlot:
    session_id: str
    backend: _Qwen4BackendState | _GenericBackendState
    tokens: list[int] = field(default_factory=list)
    checkpoint_gen: int = 0
    kv_path: Path | None = None


def _detect_is_qwen4(model_spec: str, model_dir: Path) -> bool:
    """Resolve local or Hugging Face config.json to decide Qwen4 vs generic mlx-lm runner."""
    cfg_path = model_dir / "config.json"
    if cfg_path.exists():
        cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
        return str(cfg.get("model_type", "")).lower() in ("qwen4_moe", "qwen4_exp")
    if model_spec.count("/") == 1 and not model_spec.startswith((".", "/", "~")):
        try:
            from huggingface_hub import hf_hub_download

            downloaded = Path(hf_hub_download(repo_id=model_spec, filename="config.json"))
            cfg = json.loads(downloaded.read_text(encoding="utf-8"))
            return str(cfg.get("model_type", "")).lower() in ("qwen4_moe", "qwen4_exp")
        except Exception:
            return False
    raise FileNotFoundError(
        f"Model directory not found: {model_spec}. "
        "Pass a local model path, set MFLASHKV_MODEL_DIR, or pass a Hugging Face repo ID "
        "(e.g. --model mlx-community/Qwen3-4B-4bit)."
    )


class MFlashRunner:
    """Model-agnostic NVMe-backed text generator with multi-session concurrency and disk resume."""

    def __init__(
        self,
        model_dir: str | Path,
        index_path: str | Path | None = None,
        kv_dtype: str = "bf16",
        indexer_mode: str = "trained",
        kv_cache_mb: int = 1024,
        experts_per_layer: int = 256,
        wired_cap_mb: int = 0,
        prefill_chunk: int = 1024,
        speculative: bool = False,
        kv_store_dir: str | Path | None = None,
        encrypt_pages: bool = False,
        session_dir: str | Path | None = None,
        max_sessions: int = 4,
        use_cpp_ops: bool = True,
        ram_budget_gb: float = 0.0,
        writeback: bool = True,
    ) -> None:
        self.model_spec = str(model_dir)
        self.model_dir = Path(model_dir)
        self.model_name = self.model_dir.name
        self.kv_dtype = kv_dtype
        self.writeback = bool(writeback)
        self.ram_budget_gb = max(0.0, float(ram_budget_gb))
        if self.ram_budget_gb > 0.0:
            budget_bytes = int(self.ram_budget_gb * 1024 * 1024 * 1024)
            mx.set_memory_limit(budget_bytes)
            mx.set_cache_limit(max(64 * 1024 * 1024, budget_bytes // 4))
            budget_mb = int(self.ram_budget_gb * 1024)
            kv_cache_mb = min(kv_cache_mb, max(128, int(budget_mb * 0.35)))
            if wired_cap_mb == 0 or wired_cap_mb > budget_mb:
                wired_cap_mb = budget_mb
        self.kv_cache_mb = kv_cache_mb
        self.indexer_mode = indexer_mode
        self.prefill_chunk = prefill_chunk
        self.speculative = speculative
        self.wired_cap_mb = wired_cap_mb
        self.encrypt_pages = encrypt_pages
        self.max_sessions = max(1, int(max_sessions))
        self.use_cpp_ops = bool(use_cpp_ops)

        self._session_dir: Path | None = Path(session_dir) if session_dir is not None else None
        if self._session_dir is not None:
            self._session_dir.mkdir(parents=True, exist_ok=True)
            self._owns_tmp = False
            self._work_dir = self._session_dir
            st_probe = MFlashIOEngine.probe_storage_tier(self._session_dir)
            if st_probe.get("warning"):
                _LOG.warning("%s", st_probe["warning"])
        else:
            self._owns_tmp = kv_store_dir is None
            self._work_dir = (
                Path(tempfile.mkdtemp(prefix="mflashkv_run_"))
                if kv_store_dir is None
                else Path(kv_store_dir)
            )
            self._work_dir.mkdir(parents=True, exist_ok=True)

        self._lock = threading.Lock()
        self._sessions: OrderedDict[str, _SessionSlot] = OrderedDict()
        self._level_telemetry: dict[int, dict[str, int]] = {}

        self.is_qwen4 = _detect_is_qwen4(self.model_spec, self.model_dir)

        if self._session_dir is not None:
            if self.is_qwen4:
                raise ValueError(
                    "--session-dir persistent disk resume is not supported for Qwen4 models yet; "
                    "omit --session-dir or use a generic mlx-lm GQA model."
                )
            if self.encrypt_pages:
                raise ValueError(
                    "--session-dir cannot be combined with --encrypt-kv (ephemeral AES keys are "
                    "crypto-shredded on exit); disable one of the two flags."
                )

        if not self.is_qwen4:
            if self.speculative:
                raise ValueError(
                    "--speculative is only supported for Qwen4 models; omit --speculative for generic mlx-lm models."
                )
            if self.wired_cap_mb > 0:
                _LOG.warning(
                    "--wired-cap-mb=%d is ignored for generic mlx-lm models (Qwen4-only).",
                    self.wired_cap_mb,
                )
            if self.indexer_mode == "trained":
                _LOG.warning(
                    "Generic mlx-lm models use training-free Quest indexing; overriding --indexer trained -> quest."
                )
                self.indexer_mode = "quest"

        self.shard_index = None
        self.engine: MFlashIOEngine | None = None
        self.model: Any = None
        self.tokenizer: Any = None
        self.eos_ids: set[int] = set()

        t0 = time.perf_counter()
        if self.is_qwen4:
            from transformers import AutoTokenizer

            self.tokenizer = AutoTokenizer.from_pretrained(str(self.model_dir))
            page_bytes = 4096 if kv_dtype == "fp8" else 8192
            cap_pages = max(256, (kv_cache_mb * 1024 * 1024) // page_bytes)
            self.engine = MFlashIOEngine(
                kv_store_path=self._work_dir / "kv_store.bin",
                num_kv_layers=10,
                page_bytes=page_bytes,
                cache_capacity_pages=cap_pages,
                io_threads=8,
                use_metal_shared=True,
                encrypt_pages=encrypt_pages,
            )
            use_idx = (
                Path(index_path)
                if (indexer_mode == "trained" and index_path and Path(index_path).exists())
                else None
            )
            if use_idx is None:
                self.indexer_mode = "quest"
            self.model, self.shard_index, _ = load_mflashkv_model(
                model_dir=self.model_dir,
                engine=self.engine,
                index_path=use_idx,
                offload_ple=True,
                offload_experts=True,
                experts_per_layer_cache=experts_per_layer,
            )
        else:
            from mlx_lm import load as mlx_load

            self.model, self.tokenizer = mlx_load(self.model_spec)

        eos = getattr(self.tokenizer, "eos_token_id", None)
        if isinstance(eos, list):
            self.eos_ids = {int(x) for x in eos}
        elif eos is not None:
            self.eos_ids = {int(eos)}
        self.load_s = round(time.perf_counter() - t0, 2)

    @classmethod
    def from_loaded(
        cls,
        model: Any,
        tokenizer: Any,
        *,
        model_name: str = "loaded-model",
        model_spec: str | None = None,
        kv_dtype: str = "bf16",
        kv_cache_mb: int = 32,
        indexer_mode: str = "quest",
        prefill_chunk: int = 64,
        encrypt_pages: bool = False,
        session_dir: str | Path | None = None,
        work_dir: str | Path | None = None,
        max_sessions: int = 4,
        use_cpp_ops: bool = True,
        eos_ids: set[int] | None = None,
    ) -> "MFlashRunner":
        """Construct an MFlashRunner directly from an in-memory model and tokenizer (tests/embedding)."""
        r = cls.__new__(cls)
        r.model_spec = model_spec or model_name
        r.model_dir = Path(model_name)
        r.model_name = model_name
        r.kv_dtype = kv_dtype
        r.kv_cache_mb = kv_cache_mb
        r.indexer_mode = indexer_mode
        r.prefill_chunk = prefill_chunk
        r.speculative = False
        r.wired_cap_mb = 0
        r.encrypt_pages = encrypt_pages
        r.max_sessions = max(1, int(max_sessions))
        r.use_cpp_ops = bool(use_cpp_ops)
        r.writeback = True
        r.is_qwen4 = False
        r.shard_index = None
        r.engine = None
        r.model = model
        r.tokenizer = tokenizer
        if eos_ids is not None:
            r.eos_ids = set(eos_ids)
        else:
            eos = getattr(tokenizer, "eos_token_id", None)
            r.eos_ids = {int(x) for x in eos} if isinstance(eos, list) else ({int(eos)} if eos is not None else set())
        r.load_s = 0.01
        r._lock = threading.Lock()
        r._sessions = OrderedDict()
        r._level_telemetry = {}
        if session_dir is not None:
            r._session_dir = Path(session_dir)
            r._session_dir.mkdir(parents=True, exist_ok=True)
            r._work_dir = r._session_dir
            r._owns_tmp = False
        elif work_dir is not None:
            r._session_dir = None
            r._work_dir = Path(work_dir)
            r._work_dir.mkdir(parents=True, exist_ok=True)
            r._owns_tmp = False
        else:
            r._session_dir = None
            r._work_dir = Path(tempfile.mkdtemp(prefix="mflashkv_run_"))
            r._owns_tmp = True
        return r

    @property
    def _active_tokens(self) -> list[int]:
        slot = self._sessions.get("default")
        return slot.tokens if slot is not None else []

    def _model_fingerprint(self) -> str:
        """Stable model + cache-geometry fingerprint so incompatible checkpoints never load."""
        layers = getattr(self.model, "layers", None)
        n_layers = len(layers) if layers is not None else 0
        n_kv, hd = 0, 0
        if layers:
            attn0 = getattr(layers[0], "self_attn", None)
            if attn0 is not None:
                n_kv = int(getattr(attn0, "n_kv_heads", getattr(attn0, "num_key_value_heads", 0)))
                hd = int(getattr(attn0, "head_dim", 0))
        sig = f"{getattr(self, 'model_spec', self.model_name)}|{self.model_name}|{self.kv_dtype}|{n_layers}|{n_kv}|{hd}"
        return hashlib.sha256(sig.encode("utf-8")).hexdigest()[:24]

    def _session_paths(self, sid: str) -> tuple[Path, Path, Path, Path]:
        base = self._work_dir / f"sess_{sid}"
        return (
            base.with_suffix(".kv"),
            base.with_suffix(".idx"),
            base.with_suffix(".meta.json"),
            base.with_suffix(".scales.npz"),
        )

    def _persist_slot_to_disk(self, slot: _SessionSlot) -> bool:
        """Atomically persist a generic session's NVMe KV index, scales, tails, and token IDs."""
        if (
            self._session_dir is None
            or self.is_qwen4
            or self.encrypt_pages
            or not isinstance(slot.backend, _GenericBackendState)
        ):
            return False
        kv_path, idx_path, meta_path, scales_path = self._session_paths(slot.session_id)
        slot.checkpoint_gen += 1
        gen = slot.checkpoint_gen
        slot.backend.engine.save_session_index(idx_path)

        npz_dict: dict[str, np.ndarray] = {"checkpoint_gen": np.array([gen], dtype=np.int64)}
        layer_meta: list[dict[str, Any]] = []
        for i, cache in enumerate(slot.backend.caches):
            st = cache.export_state()
            npz_dict[f"scales_{i}"] = st["scales"]
            has_tail = "tail_k" in st and st["tail_k"] is not None
            if has_tail:
                npz_dict[f"tail_k_{i}"] = st["tail_k"]
                npz_dict[f"tail_v_{i}"] = st["tail_v"]
            qst = st.get("quest")
            has_quest = qst is not None
            has_q_tail = bool(has_quest and qst.get("tail_k") is not None)
            if has_quest:
                npz_dict[f"ql1_min_{i}"] = qst["l1_min"]
                npz_dict[f"ql1_max_{i}"] = qst["l1_max"]
                npz_dict[f"ql1_sc_{i}"] = qst["l1_sc"]
                npz_dict[f"ql2_min_{i}"] = qst["l2_min"]
                npz_dict[f"ql2_max_{i}"] = qst["l2_max"]
                npz_dict[f"ql2_sc_{i}"] = qst["l2_sc"]
                if has_q_tail:
                    npz_dict[f"qtail_k_{i}"] = qst["tail_k"]
            layer_meta.append(
                {
                    "offset": st["offset"],
                    "n_complete_pages": st["n_complete_pages"],
                    "has_tail": has_tail,
                    "has_quest": has_quest,
                    "quest_n_pages": qst["n_pages"] if has_quest else 0,
                    "quest_n_sboxes": qst["n_sboxes"] if has_quest else 0,
                    "has_q_tail": has_q_tail,
                }
            )
        tmp_scales = scales_path.with_suffix(".scales.tmp.npz")
        np.savez(tmp_scales, **npz_dict)
        tmp_scales.replace(scales_path)

        meta = {
            "session_id": slot.session_id,
            "checkpoint_gen": gen,
            "model_name": self.model_name,
            "model_fingerprint": self._model_fingerprint(),
            "kv_dtype": self.kv_dtype,
            "layer_count": len(layer_meta),
            "tokens": slot.tokens,
            "layers": layer_meta,
            "kv_path": str(kv_path),
            "kv_file_size": kv_path.stat().st_size if kv_path.exists() else 0,
            "saved_at": time.time(),
        }
        tmp_meta = meta_path.with_suffix(".meta.tmp")
        tmp_meta.write_text(json.dumps(meta), encoding="utf-8")
        tmp_meta.replace(meta_path)
        return True

    def _quarantine_corrupt_checkpoint(self, sid: str) -> None:
        kv_p, idx_p, meta_p, sc_p = self._session_paths(sid)
        for p in (meta_p, idx_p, sc_p):
            if p.exists():
                p.replace(p.with_suffix(p.suffix + ".corrupt"))

    def _try_restore_slot_from_disk(self, sid: str) -> _SessionSlot | None:
        """Reload a persisted generic session from NVMe after validating fingerprint & generation."""
        if self._session_dir is None or self.is_qwen4 or self.encrypt_pages:
            return None
        kv_path, idx_path, meta_path, scales_path = self._session_paths(sid)
        if not (kv_path.exists() and idx_path.exists() and meta_path.exists() and scales_path.exists()):
            return None
        eng: MFlashIOEngine | None = None
        try:
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            if meta.get("kv_dtype") != self.kv_dtype or meta.get("model_name") != self.model_name:
                return None
            saved_fp = meta.get("model_fingerprint")
            if saved_fp is not None and saved_fp != self._model_fingerprint():
                return None
            if kv_path.stat().st_size < int(meta.get("kv_file_size", 0)):
                raise ValueError("KV backing file truncated relative to checkpoint metadata")
            caches, eng = make_ssd_prompt_cache(
                self.model,
                kv_store_path=kv_path,
                cache_capacity_mb=self.kv_cache_mb,
                kv_dtype=self.kv_dtype,
                encrypt_pages=False,
                use_cpp_ops=self.use_cpp_ops,
                open_existing=True,
            )
            if len(meta.get("layers", [])) != len(caches):
                raise ValueError(
                    f"Checkpoint layer_count ({len(meta.get('layers', []))}) != model layers ({len(caches)})"
                )
            eng.load_session_index(idx_path)
            with np.load(scales_path) as data:
                if "checkpoint_gen" in data and "checkpoint_gen" in meta:
                    if int(data["checkpoint_gen"][0]) != int(meta["checkpoint_gen"]):
                        raise ValueError("Checkpoint generation mismatch between scales and meta")
                for i, (cache, lm) in enumerate(zip(caches, meta["layers"], strict=True)):
                    st: dict[str, Any] = {
                        "offset": lm["offset"],
                        "n_complete_pages": lm["n_complete_pages"],
                        "scales": data[f"scales_{i}"],
                    }
                    if lm.get("has_tail"):
                        st["tail_k"] = data[f"tail_k_{i}"]
                        st["tail_v"] = data[f"tail_v_{i}"]
                    if lm.get("has_quest"):
                        qst: dict[str, Any] = {
                            "offset": lm["offset"],
                            "n_pages": lm["quest_n_pages"],
                            "n_sboxes": lm["quest_n_sboxes"],
                            "l1_min": data[f"ql1_min_{i}"],
                            "l1_max": data[f"ql1_max_{i}"],
                            "l1_sc": data[f"ql1_sc_{i}"],
                            "l2_min": data[f"ql2_min_{i}"],
                            "l2_max": data[f"ql2_max_{i}"],
                            "l2_sc": data[f"ql2_sc_{i}"],
                        }
                        if lm.get("has_q_tail"):
                            qst["tail_k"] = data[f"qtail_k_{i}"]
                        st["quest"] = qst
                    cache.restore_state(st)
            return _SessionSlot(
                session_id=sid,
                backend=_GenericBackendState(caches=caches, engine=eng),
                tokens=[int(t) for t in meta["tokens"]],
                checkpoint_gen=int(meta.get("checkpoint_gen", 0)),
                kv_path=kv_path,
            )
        except (OSError, ValueError, KeyError, json.JSONDecodeError) as exc:
            if eng is not None:
                eng.close()
            _LOG.warning("Quarantining corrupt session checkpoint '%s': %s", sid, exc)
            self._quarantine_corrupt_checkpoint(sid)
            return None

    def _close_slot(self, slot: _SessionSlot, remove_files: bool = False) -> None:
        slot.tokens = []
        if isinstance(slot.backend, _Qwen4BackendState):
            slot.backend.kv_engine.close()
        elif isinstance(slot.backend, _GenericBackendState):
            slot.backend.engine.close()
        if remove_files:
            if slot.kv_path is not None:
                slot.kv_path.unlink(missing_ok=True)
            kv_p, idx_p, meta_p, sc_p = self._session_paths(slot.session_id)
            for p in (kv_p, idx_p, meta_p, sc_p):
                p.unlink(missing_ok=True)

    def _evict_lru_session_if_needed(self, incoming_sid: str) -> None:
        if incoming_sid in self._sessions or len(self._sessions) < self.max_sessions:
            return
        old_sid, old_slot = self._sessions.popitem(last=False)
        persisted = self._persist_slot_to_disk(old_slot)
        self._close_slot(old_slot, remove_files=not persisted)

    def _get_or_restore_slot(self, session_id: str) -> _SessionSlot | None:
        sid = _validate_sid(session_id)
        if sid in self._sessions:
            self._sessions.move_to_end(sid)
            return self._sessions[sid]
        restored = self._try_restore_slot_from_disk(sid)
        if restored is not None:
            self._evict_lru_session_if_needed(sid)
            self._sessions[sid] = restored
            return restored
        return None

    def _record_prefix_telemetry(self, agent_level: int, prompt_tokens: int, cached_prefix: int) -> float:
        lvl = max(0, int(agent_level))
        bucket = self._level_telemetry.setdefault(
            lvl, {"requests": 0, "prompt_tokens": 0, "cached_prefix_tokens": 0}
        )
        bucket["requests"] += 1
        bucket["prompt_tokens"] += int(prompt_tokens)
        bucket["cached_prefix_tokens"] += int(cached_prefix)
        return round(cached_prefix / max(prompt_tokens, 1), 4)

    def prefix_telemetry(self) -> dict[str, dict[str, Any]]:
        """Per-agent-level prefix hit-rate telemetry (cached_tokens / prompt_tokens)."""
        out: dict[str, dict[str, Any]] = {}
        for lvl in sorted(self._level_telemetry):
            b = self._level_telemetry[lvl]
            out[str(lvl)] = {
                "requests": b["requests"],
                "prompt_tokens": b["prompt_tokens"],
                "cached_prefix_tokens": b["cached_prefix_tokens"],
                "hit_rate": round(b["cached_prefix_tokens"] / max(b["prompt_tokens"], 1), 4),
            }
        return out

    def fork_session(
        self,
        source_session_id: str,
        target_session_id: str,
        agent_level: int = 1,
    ) -> dict[str, Any]:
        """Fork a persisted prefix session into target_session_id using O(1) APFS clonefile CoW."""
        if self._session_dir is None or self.is_qwen4 or self.encrypt_pages:
            raise RuntimeError(
                "fork_session requires --session-dir on a generic mlx-lm model without --encrypt-kv."
            )
        src_sid = _validate_sid(source_session_id)
        dst_sid = _validate_sid(target_session_id)
        if src_sid == dst_sid:
            raise ValueError("source_session_id and target_session_id must differ.")

        src_slot = self._sessions.get(src_sid)
        if src_slot is not None:
            self._persist_slot_to_disk(src_slot)
        src_kv, src_idx, src_meta, src_sc = self._session_paths(src_sid)
        if not (src_kv.exists() and src_idx.exists() and src_meta.exists() and src_sc.exists()):
            raise RuntimeError(f"Source session '{src_sid}' has no persisted prefix on disk.")

        # Reset any existing target session before cloning
        if dst_sid in self._sessions:
            self._close_slot(self._sessions.pop(dst_sid), remove_files=True)
        dst_kv, dst_idx, dst_meta, dst_sc = self._session_paths(dst_sid)
        cow_used = _clone_file_cow(src_kv, dst_kv)
        shutil.copy2(src_idx, dst_idx)
        shutil.copy2(src_sc, dst_sc)
        meta = json.loads(src_meta.read_text(encoding="utf-8"))
        meta["session_id"] = dst_sid
        meta["forked_from"] = src_sid
        meta["agent_level"] = max(0, int(agent_level))
        meta["kv_path"] = str(dst_kv)
        meta["saved_at"] = time.time()
        tmp_meta = dst_meta.with_suffix(".meta.tmp")
        tmp_meta.write_text(json.dumps(meta), encoding="utf-8")
        tmp_meta.replace(dst_meta)
        return {
            "forked": True,
            "source_session_id": src_sid,
            "target_session_id": dst_sid,
            "agent_level": meta["agent_level"],
            "cached_tokens": len(meta.get("tokens", [])),
            "apfs_cow_clone": cow_used,
        }

    def list_sessions(self) -> list[dict[str, Any]]:
        """List active in-RAM sessions plus persisted on-disk sessions."""
        out: dict[str, dict[str, Any]] = {}
        if self._session_dir is not None:
            for meta_path in sorted(self._session_dir.glob("sess_*.meta.json")):
                try:
                    m = json.loads(meta_path.read_text(encoding="utf-8"))
                    sid = m["session_id"]
                    out[sid] = {
                        "session_id": sid,
                        "state": "on_disk",
                        "cached_tokens": len(m.get("tokens", [])),
                    }
                except Exception:
                    continue
        for sid, slot in self._sessions.items():
            out[sid] = {
                "session_id": sid,
                "state": "active",
                "cached_tokens": len(slot.tokens),
            }
        return list(out.values())

    def reset_session(self, session_id: str | None = "default") -> None:
        """Discard one session (or all active and persisted sessions if session_id == 'all')."""
        sid = _validate_sid(session_id, allow_all=True)
        if sid == "all":
            for slot in list(self._sessions.values()):
                self._close_slot(slot, remove_files=True)
            self._sessions.clear()
            if self._session_dir is not None:
                for p in self._session_dir.glob("sess_*"):
                    if p.is_file():
                        p.unlink(missing_ok=True)
            return
        slot = self._sessions.pop(sid, None)
        if slot is not None:
            self._close_slot(slot, remove_files=True)
        else:
            kv_p, idx_p, meta_p, sc_p = self._session_paths(sid)
            for p in (kv_p, idx_p, meta_p, sc_p):
                p.unlink(missing_ok=True)

    def save_session(
        self, index_path: str | Path | None = None, session_id: str = "default"
    ) -> dict[str, Any]:
        """Atomically persist a session's KV block index and fsync the NVMe backing store."""
        sid = _validate_sid(session_id)
        slot = self._sessions.get(sid)
        if slot is None:
            raise RuntimeError(f"No active KV session '{sid}' to save.")
        if isinstance(slot.backend, _Qwen4BackendState):
            q_eng = slot.backend.kv_engine or self.engine
            if q_eng is None or index_path is None:
                raise RuntimeError("index_path is required to save a Qwen4 session.")
            q_eng.save_session_index(index_path)
            return {
                "saved": True,
                "session_id": sid,
                "index_path": str(index_path),
                "cached_tokens": len(slot.tokens),
            }
        if index_path is not None:
            slot.backend.engine.save_session_index(index_path)
        persisted = self._persist_slot_to_disk(slot)
        if index_path is None and not persisted:
            raise RuntimeError(
                "Cannot persist session: configure --session-dir (and disable --encrypt-kv)."
            )
        return {
            "saved": True,
            "session_id": sid,
            "index_path": str(index_path) if index_path is not None else str(self._session_paths(sid)[1]),
            "persisted_full_session": persisted,
            "cached_tokens": len(slot.tokens),
        }

    def close(self) -> None:
        for slot in list(self._sessions.values()):
            persisted = self._persist_slot_to_disk(slot)
            self._close_slot(slot, remove_files=not persisted)
        self._sessions.clear()
        if self.shard_index is not None:
            self.shard_index.close()
            self.shard_index = None
        if self.engine is not None:
            self.engine.close()
            self.engine = None
        if self._owns_tmp and self._work_dir.exists():
            shutil.rmtree(self._work_dir, ignore_errors=True)

    def format_messages(self, messages: list[dict[str, str]]) -> str:
        if hasattr(self.tokenizer, "apply_chat_template") and getattr(
            self.tokenizer, "chat_template", None
        ):
            return self.tokenizer.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True
            )
        parts = [f"{m.get('role', 'user')}: {m.get('content', '')}" for m in messages]
        parts.append("assistant:")
        return "\n".join(parts)

    def _encode(self, prompt: str) -> list[int]:
        ids = self.tokenizer.encode(prompt)
        if not ids:
            ids = [1]
        return [int(x) for x in ids]

    def stream_generate(
        self,
        prompt: str,
        max_tokens: int = 128,
        temperature: float = 0.0,
        reuse_session: bool = True,
        session_id: str = "default",
        fork_from: str | None = None,
        agent_level: int = 0,
    ) -> Iterator[tuple[str, dict[str, Any] | None]]:
        """Yield (text_delta, None) per step, then ("", final_stats) on completion."""
        sid = _validate_sid(session_id)
        with self._lock:
            if fork_from is not None and sid not in self._sessions:
                dst_meta = self._session_paths(sid)[2]
                if not dst_meta.exists():
                    self.fork_session(fork_from, sid, agent_level=agent_level)
            prompt_ids = self._encode(prompt)
            n_prompt = len(prompt_ids)
            if max_tokens <= 0:
                yield "", {
                    "session_id": sid,
                    "restored_from_disk": False,
                    "prompt_tokens": n_prompt,
                    "cached_prefix_tokens": 0,
                    "prefilled_new_tokens": 0,
                    "completion_tokens": 0,
                    "ttft_s": 0.0,
                    "prefill_tok_s": 0.0,
                    "decode_tok_s": 0.0,
                    "peak_gpu_mb": 0.0,
                }
                return
            mx.reset_peak_memory()

            if not reuse_session:
                self.reset_session(sid)

            t_pre0 = time.perf_counter()
            cached_prefix = 0
            restored_from_disk = False
            was_in_ram = sid in self._sessions
            slot = self._get_or_restore_slot(sid) if reuse_session else None
            if slot is not None and not was_in_ram:
                restored_from_disk = True
            active_tokens = slot.tokens if slot is not None else []

            if self.is_qwen4:
                assert self.engine is not None
                lcp = _lcp_len(active_tokens, prompt_ids)
                if lcp == n_prompt and lcp > 0:
                    lcp -= 1

                if (
                    reuse_session
                    and slot is not None
                    and isinstance(slot.backend, _Qwen4BackendState)
                    and lcp > 0
                    and lcp == len(active_tokens)
                ):
                    session = slot.backend.session
                    cached_prefix = lcp
                else:
                    if slot is not None:
                        self.reset_session(sid)
                    self._evict_lru_session_if_needed(sid)
                    # Dedicated per-session KV engine so concurrent Qwen4 sessions never overwrite page IDs
                    page_bytes = 4096 if self.kv_dtype == "fp8" else 8192
                    cap_pages = max(256, (self.kv_cache_mb * 1024 * 1024) // page_bytes)
                    q_kv_path = self._work_dir / f"qwen4_{sid}_{uuid.uuid4().hex[:8]}.kv"
                    q_kv_eng = MFlashIOEngine(
                        kv_store_path=q_kv_path,
                        num_kv_layers=10,
                        page_bytes=page_bytes,
                        cache_capacity_pages=cap_pages,
                        io_threads=8,
                        use_metal_shared=True,
                        encrypt_pages=self.encrypt_pages,
                    )
                    session = MFlashKVSession(
                        self.model,
                        q_kv_eng,
                        wired_cap_mb=self.wired_cap_mb,
                        enable_lookahead=(self.indexer_mode == "trained"),
                        indexer_mode=self.indexer_mode,
                    )
                    slot = _SessionSlot(
                        session_id=sid,
                        backend=_Qwen4BackendState(session=session, kv_engine=q_kv_eng),
                        kv_path=q_kv_path,
                    )
                    self._sessions[sid] = slot
                    cached_prefix = 0

                delta_ids = prompt_ids[cached_prefix:]
                ids_arr = mx.array([delta_ids], dtype=mx.int32)
                logits = None
                try:
                    for s0 in range(0, len(delta_ids), self.prefill_chunk):
                        logits = session.step(ids_arr[:, s0 : s0 + self.prefill_chunk])
                        mx.eval(logits)
                except Exception:
                    self.reset_session(sid)
                    raise
                ttft_s = time.perf_counter() - t_pre0
                assert logits is not None
                first_tok = _sample_next_token(logits[0, -1], temperature)
                generated = [first_tok]
                prev_text = self.tokenizer.decode(generated)
                slot.tokens = list(prompt_ids)
                t_dec0 = time.perf_counter()
                spec_desync = False
                try:
                    yield prev_text, None

                    t_dec0 = time.perf_counter()
                    if self.speculative and temperature <= 0.0 and max_tokens > 1:
                        dec = SpeculativeDecoder(session, draft_k=4, proposer=NgramDraftProposer())
                        dec.proposer.ingest(prompt_ids)
                        dec.proposer.ingest([first_tok])
                        while len(generated) < max_tokens and generated[-1] not in self.eos_ids:
                            rem = max_tokens - len(generated)
                            k_draft = min(3, rem - 1)
                            drafts = dec.proposer.propose(k_draft) if k_draft > 0 else []
                            emitted = dec.verify_step(generated[-1], drafts)
                            for idx_e, tok in enumerate(emitted):
                                generated.append(tok)
                                slot.tokens = prompt_ids + generated[:-1]
                                dec.proposer.ingest([tok])
                                cur_text = self.tokenizer.decode(generated)
                                delta = cur_text[len(prev_text) :]
                                prev_text = cur_text
                                if delta:
                                    yield delta, None
                                if tok in self.eos_ids or len(generated) >= max_tokens:
                                    if idx_e + 1 < len(emitted):
                                        spec_desync = True
                                    break
                    else:
                        for _ in range(max_tokens - 1):
                            if generated[-1] in self.eos_ids:
                                break
                            logits = session.step(mx.array([[generated[-1]]], dtype=mx.int32))
                            mx.eval(logits)
                            nt = _sample_next_token(logits[0, -1], temperature)
                            generated.append(nt)
                            slot.tokens = prompt_ids + generated[:-1]
                            cur_text = self.tokenizer.decode(generated)
                            delta = cur_text[len(prev_text) :]
                            prev_text = cur_text
                            if delta:
                                yield delta, None
                except Exception:
                    self.reset_session(sid)
                    raise
                finally:
                    if spec_desync:
                        self.reset_session(sid)
                    elif sid in self._sessions:
                        slot.tokens = prompt_ids + generated[:-1]
                dec_s = time.perf_counter() - t_dec0
            else:
                lcp = _lcp_len(active_tokens, prompt_ids)
                if lcp == n_prompt and lcp > 0:
                    lcp -= 1

                if (
                    reuse_session
                    and slot is not None
                    and isinstance(slot.backend, _GenericBackendState)
                    and lcp > 0
                ):
                    caches = slot.backend.caches
                    drop = len(active_tokens) - lcp
                    if drop > 0:
                        for c in caches:
                            c.trim(drop)
                    cached_prefix = lcp
                else:
                    if slot is not None:
                        self.reset_session(sid)
                    self._evict_lru_session_if_needed(sid)
                    kv_path = (
                        self._session_paths(sid)[0]
                        if self._session_dir is not None
                        else self._work_dir / f"generic_{sid}_{uuid.uuid4().hex[:8]}.kv"
                    )
                    caches, eng = make_ssd_prompt_cache(
                        self.model,
                        kv_store_path=kv_path,
                        cache_capacity_mb=self.kv_cache_mb,
                        kv_dtype=self.kv_dtype,
                        encrypt_pages=self.encrypt_pages,
                        use_cpp_ops=self.use_cpp_ops,
                        writeback=getattr(self, "writeback", True),
                    )
                    slot = _SessionSlot(
                        session_id=sid,
                        backend=_GenericBackendState(caches=caches, engine=eng),
                        kv_path=kv_path,
                    )
                    self._sessions[sid] = slot
                    cached_prefix = 0

                # Ensure model self_attn Quest hooks point at this active session's caches
                attach_quest_hooks(self.model, caches)

                delta_ids = prompt_ids[cached_prefix:]
                ids_arr = mx.array([delta_ids], dtype=mx.int32)
                logits = None
                try:
                    for s0 in range(0, len(delta_ids), self.prefill_chunk):
                        logits = self.model(ids_arr[:, s0 : s0 + self.prefill_chunk], cache=caches)
                        mx.eval(logits)
                except Exception:
                    self.reset_session(sid)
                    raise
                ttft_s = time.perf_counter() - t_pre0
                assert logits is not None
                first_tok = _sample_next_token(logits[0, -1], temperature)
                generated = [first_tok]
                prev_text = self.tokenizer.decode(generated)
                slot.tokens = list(prompt_ids)
                t_dec0 = time.perf_counter()
                try:
                    yield prev_text, None

                    t_dec0 = time.perf_counter()
                    for _ in range(max_tokens - 1):
                        if generated[-1] in self.eos_ids:
                            break
                        logits = self.model(
                            mx.array([[generated[-1]]], dtype=mx.int32), cache=caches
                        )
                        mx.eval(logits)
                        nt = _sample_next_token(logits[0, -1], temperature)
                        generated.append(nt)
                        slot.tokens = prompt_ids + generated[:-1]
                        cur_text = self.tokenizer.decode(generated)
                        delta = cur_text[len(prev_text) :]
                        prev_text = cur_text
                        if delta:
                            yield delta, None
                except Exception:
                    self.reset_session(sid)
                    raise
                finally:
                    if sid in self._sessions:
                        slot.tokens = prompt_ids + generated[:-1]
                        self._persist_slot_to_disk(slot)
                dec_s = time.perf_counter() - t_dec0

            prefilled_new = n_prompt - cached_prefix
            decoded_after_first = max(0, len(generated) - 1)
            hit_rate = self._record_prefix_telemetry(agent_level, n_prompt, cached_prefix)
            stats = {
                "session_id": sid,
                "agent_level": max(0, int(agent_level)),
                "restored_from_disk": restored_from_disk,
                "prompt_tokens": n_prompt,
                "cached_prefix_tokens": cached_prefix,
                "prefix_hit_rate": hit_rate,
                "prefilled_new_tokens": prefilled_new,
                "completion_tokens": len(generated),
                "ttft_s": round(ttft_s, 3),
                "prefill_tok_s": round(prefilled_new / max(ttft_s, 1e-6), 2),
                "decode_tok_s": round(decoded_after_first / max(dec_s, 1e-6), 2) if decoded_after_first > 0 else 0.0,
                "peak_gpu_mb": round(mx.get_peak_memory() / (1024 * 1024), 1),
            }
            yield "", stats

    def generate(
        self,
        prompt: str,
        max_tokens: int = 128,
        temperature: float = 0.0,
        reuse_session: bool = True,
        session_id: str = "default",
        fork_from: str | None = None,
        agent_level: int = 0,
    ) -> tuple[str, dict[str, Any]]:
        chunks: list[str] = []
        final_stats: dict[str, Any] = {}
        for delta, stats in self.stream_generate(
            prompt,
            max_tokens=max_tokens,
            temperature=temperature,
            reuse_session=reuse_session,
            session_id=session_id,
            fork_from=fork_from,
            agent_level=agent_level,
        ):
            if delta:
                chunks.append(delta)
            if stats is not None:
                final_stats = stats
        return "".join(chunks), final_stats

    def batch_generate(
        self,
        prompts: list[str],
        max_tokens: int = 32,
        temperature: float = 0.0,
        session_ids: list[str] | None = None,
    ) -> list[tuple[str, dict[str, Any]]]:
        """Decode B concurrent generic mlx-lm sessions in one batched forward pass.

        Amortizes dense model weight reads across all B streams while each stream
        persists its own NVMe-backed GenericSSDKVCache.
        """
        if self.is_qwen4:
            raise ValueError("batch_generate is currently supported for generic mlx-lm models.")
        B = len(prompts)
        if B == 0:
            return []
        if B == 1:
            sid = session_ids[0] if session_ids else "default"
            return [self.generate(prompts[0], max_tokens=max_tokens, temperature=temperature, session_id=sid)]

        sids = [
            _validate_sid(session_ids[i] if (session_ids and i < len(session_ids)) else f"batch_{i}")
            for i in range(B)
        ]
        with self._lock:
            mx.reset_peak_memory()
            t0 = time.perf_counter()
            slots: list[_SessionSlot] = []
            prompt_ids_list: list[list[int]] = []
            first_toks: list[int] = []
            for i, (prompt, sid) in enumerate(zip(prompts, sids)):
                pids = self._encode(prompt)
                prompt_ids_list.append(pids)
                if sid in self._sessions:
                    self.reset_session(sid)
                kv_path = (
                    self._session_paths(sid)[0]
                    if self._session_dir is not None
                    else self._work_dir / f"batch_{sid}_{uuid.uuid4().hex[:8]}.kv"
                )
                caches, eng = make_ssd_prompt_cache(
                    self.model,
                    kv_store_path=kv_path,
                    cache_capacity_mb=max(64, self.kv_cache_mb // B),
                    kv_dtype=self.kv_dtype,
                    encrypt_pages=self.encrypt_pages,
                    use_cpp_ops=self.use_cpp_ops,
                    enable_quest_hooks=False,
                )
                slot = _SessionSlot(
                    session_id=sid,
                    backend=_GenericBackendState(caches=caches, engine=eng),
                    tokens=list(pids),
                    kv_path=kv_path,
                )
                self._sessions[sid] = slot
                slots.append(slot)
                ids_arr = mx.array([pids], dtype=mx.int32)
                logits = None
                for s0 in range(0, len(pids), self.prefill_chunk):
                    logits = self.model(ids_arr[:, s0 : s0 + self.prefill_chunk], cache=caches)
                    mx.eval(logits)
                assert logits is not None
                first_toks.append(_sample_next_token(logits[0, -1], temperature))

            t_pre = time.perf_counter() - t0
            n_layers = len(slots[0].backend.caches)  # type: ignore[union-attr]
            batched_caches = [
                BatchedSSDKVCache([s.backend.caches[l] for s in slots])  # type: ignore[union-attr]
                for l in range(n_layers)
            ]
            gen_seqs = [[ft] for ft in first_toks]
            done = [ft in self.eos_ids for ft in first_toks]
            t_dec0 = time.perf_counter()
            for _ in range(max(0, max_tokens - 1)):
                if all(done):
                    break
                step_ids = mx.array([[seq[-1]] for seq in gen_seqs], dtype=mx.int32)
                logits = self.model(step_ids, cache=batched_caches)
                mx.eval(logits)
                for b in range(B):
                    if not done[b]:
                        nt = _sample_next_token(logits[b, -1], temperature)
                        gen_seqs[b].append(nt)
                        if nt in self.eos_ids:
                            done[b] = True
            t_dec = time.perf_counter() - t_dec0
            peak_mb = round(mx.get_peak_memory() / (1024 * 1024), 1)
            total_dec_toks = sum(max(0, len(s) - 1) for s in gen_seqs)
            agg_dec_tps = round(total_dec_toks / max(t_dec, 1e-6), 2) if total_dec_toks > 0 else 0.0

            results: list[tuple[str, dict[str, Any]]] = []
            for b in range(B):
                slots[b].tokens = prompt_ids_list[b] + gen_seqs[b][:-1]
                text = self.tokenizer.decode(gen_seqs[b])
                results.append(
                    (
                        text,
                        {
                            "session_id": sids[b],
                            "batch_size": B,
                            "prompt_tokens": len(prompt_ids_list[b]),
                            "completion_tokens": len(gen_seqs[b]),
                            "batch_prefill_s": round(t_pre, 3),
                            "aggregate_decode_tok_s": agg_dec_tps,
                            "peak_gpu_mb": peak_mb,
                        },
                    )
                )
            return results


def make_openai_server(
    runner: MFlashRunner, host: str = "127.0.0.1", port: int = 8080
) -> ThreadingHTTPServer:
    """Create a stdlib ThreadingHTTPServer exposing OpenAI-compatible endpoints + multi-session control."""

    class _Handler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:
            return

        def _send_json(self, code: int, body: dict[str, Any]) -> None:
            raw = json.dumps(body).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def do_GET(self) -> None:
            if self.path == "/health":
                with runner._lock:
                    health = {
                        "status": "ok",
                        "model": runner.model_name,
                        "kv_dtype": runner.kv_dtype,
                        "indexer": runner.indexer_mode,
                        "load_s": runner.load_s,
                        "cached_tokens": len(runner._active_tokens),
                        "active_sessions": len(runner._sessions),
                        "max_sessions": runner.max_sessions,
                        "session_dir": str(runner._session_dir) if runner._session_dir else None,
                    }
                self._send_json(200, health)
            elif self.path == "/v1/sessions":
                with runner._lock:
                    sess = runner.list_sessions()
                    telem = runner.prefix_telemetry()
                self._send_json(
                    200,
                    {"sessions": sess, "max_sessions": runner.max_sessions, "prefix_telemetry": telem},
                )
            elif self.path == "/v1/models":
                self._send_json(
                    200,
                    {
                        "object": "list",
                        "data": [
                            {
                                "id": runner.model_name,
                                "object": "model",
                                "created": int(time.time()),
                                "owned_by": "mflashkv-mac",
                            }
                        ],
                    },
                )
            else:
                self._send_json(404, {"error": f"Unknown endpoint {self.path}"})

        def do_POST(self) -> None:
            try:
                length = int(self.headers.get("Content-Length", "0"))
            except ValueError:
                self._send_json(400, {"error": "Invalid Content-Length header"})
                return
            if length < 0 or length > _MAX_HTTP_BODY_BYTES:
                self._send_json(413, {"error": f"Request body exceeds {_MAX_HTTP_BODY_BYTES} byte limit"})
                return
            try:
                raw_body = self.rfile.read(length).decode("utf-8") if length > 0 else "{}"
                payload = json.loads(raw_body) if raw_body.strip() else {}
                if not isinstance(payload, dict):
                    raise ValueError("JSON body must be an object")
            except (UnicodeDecodeError, json.JSONDecodeError, ValueError) as exc:
                self._send_json(400, {"error": f"Invalid JSON request: {exc}"})
                return

            raw_sid = payload.get("session_id") or self.headers.get("X-Session-Id") or "default"

            if self.path == "/v1/sessions/reset":
                try:
                    sid = _validate_sid(raw_sid, allow_all=True)
                    with runner._lock:
                        runner.reset_session(sid)
                    self._send_json(200, {"reset": True, "session_id": sid, "cached_tokens": 0})
                except ValueError as exc:
                    self._send_json(400, {"error": str(exc)})
                return

            if self.path == "/v1/sessions/save":
                if "index_path" in payload and payload["index_path"] is not None:
                    self._send_json(
                        400,
                        {"error": "index_path is not accepted over HTTP; configure --session-dir on the server."},
                    )
                    return
                try:
                    sid = _validate_sid(raw_sid)
                    with runner._lock:
                        res = runner.save_session(None, session_id=sid)
                    self._send_json(200, res)
                except Exception as exc:
                    self._send_json(400, {"error": str(exc)})
                return

            if self.path == "/v1/sessions/fork":
                try:
                    src = payload.get("source_session_id")
                    dst = payload.get("target_session_id")
                    if not src or not dst:
                        raise ValueError("source_session_id and target_session_id are required.")
                    lvl = int(payload.get("agent_level", 1))
                    with runner._lock:
                        res = runner.fork_session(src, dst, agent_level=lvl)
                    self._send_json(200, res)
                except Exception as exc:
                    self._send_json(400, {"error": str(exc)})
                return

            if self.path != "/v1/chat/completions":
                self._send_json(404, {"error": f"Unknown endpoint {self.path}"})
                return

            try:
                sid = _validate_sid(raw_sid)
                messages = payload.get("messages") or []
                if not isinstance(messages, list):
                    raise ValueError("messages must be a list")
                max_tokens = int(payload.get("max_tokens", 128))
                temperature = float(payload.get("temperature", 0.0))
                if temperature < 0.0:
                    raise ValueError("temperature must be >= 0")
                stream = bool(payload.get("stream", False))
                reuse_session = bool(payload.get("reuse_session", True))
                fork_from = payload.get("fork_from")
                agent_level = int(payload.get("agent_level", 0))
            except (TypeError, ValueError) as exc:
                self._send_json(400, {"error": str(exc)})
                return

            prompt = runner.format_messages(messages)
            cid = f"chatcmpl-{uuid.uuid4().hex[:12]}"
            created = int(time.time())

            if not stream:
                try:
                    text, stats = runner.generate(
                        prompt,
                        max_tokens=max_tokens,
                        temperature=temperature,
                        reuse_session=reuse_session,
                        session_id=sid,
                        fork_from=fork_from,
                        agent_level=agent_level,
                    )
                except Exception as exc:
                    self._send_json(500, {"error": str(exc)})
                    return
                self._send_json(
                    200,
                    {
                        "id": cid,
                        "object": "chat.completion",
                        "created": created,
                        "model": runner.model_name,
                        "choices": [
                            {
                                "index": 0,
                                "message": {"role": "assistant", "content": text},
                                "finish_reason": "stop",
                            }
                        ],
                        "usage": {
                            "prompt_tokens": stats["prompt_tokens"],
                            "completion_tokens": stats["completion_tokens"],
                            "total_tokens": stats["prompt_tokens"] + stats["completion_tokens"],
                            "cached_tokens": stats["cached_prefix_tokens"],
                        },
                        "mflashkv_stats": stats,
                    },
                )
                return

            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Cache-Control", "no-cache")
            self.end_headers()
            for delta, stats in runner.stream_generate(
                prompt,
                max_tokens=max_tokens,
                temperature=temperature,
                reuse_session=reuse_session,
                session_id=sid,
            ):
                if delta:
                    chunk = {
                        "id": cid,
                        "object": "chat.completion.chunk",
                        "created": created,
                        "model": runner.model_name,
                        "choices": [
                            {"index": 0, "delta": {"content": delta}, "finish_reason": None}
                        ],
                    }
                    self.wfile.write(f"data: {json.dumps(chunk)}\n\n".encode("utf-8"))
                    self.wfile.flush()
                if stats is not None:
                    done_chunk = {
                        "id": cid,
                        "object": "chat.completion.chunk",
                        "created": created,
                        "model": runner.model_name,
                        "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
                    }
                    self.wfile.write(f"data: {json.dumps(done_chunk)}\n\n".encode("utf-8"))
                    self.wfile.write(b"data: [DONE]\n\n")
                    self.wfile.flush()

    return ThreadingHTTPServer((host, port), _Handler)
