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

import json
import re
import shutil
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

from mflashkv.generic_kv import GenericSSDKVCache, attach_quest_hooks, make_ssd_prompt_cache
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


def _sanitize_sid(sid: str | None) -> str:
    if not sid:
        return "default"
    clean = re.sub(r"[^A-Za-z0-9_-]", "_", str(sid).strip())[:64]
    return clean or "default"


@dataclass
class _SessionSlot:
    session_id: str
    tokens: list[int] = field(default_factory=list)
    qwen4_session: MFlashKVSession | None = None
    qwen4_kv_engine: MFlashIOEngine | None = None
    generic_caches: list[GenericSSDKVCache] | None = None
    generic_engine: MFlashIOEngine | None = None
    kv_path: Path | None = None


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
    ) -> None:
        self.model_spec = str(model_dir)
        self.model_dir = Path(model_dir)
        self.model_name = self.model_dir.name
        self.kv_dtype = kv_dtype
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

        cfg_path = self.model_dir / "config.json"
        if cfg_path.exists():
            cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
            mtype = str(cfg.get("model_type", "")).lower()
            self.is_qwen4 = mtype in ("qwen4_moe", "qwen4_exp")
        elif self.model_spec.count("/") == 1 and not self.model_spec.startswith((".", "/", "~")):
            self.is_qwen4 = False
        else:
            raise FileNotFoundError(
                f"Model directory not found: {self.model_spec}. "
                "Pass a local model path, set MFLASHKV_MODEL_DIR, or pass a Hugging Face repo ID "
                "(e.g. --model mlx-community/Qwen3-4B-4bit)."
            )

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

    def _ensure_v04_attrs(self) -> None:
        if not hasattr(self, "_sessions"):
            self._sessions = OrderedDict()
        if not hasattr(self, "max_sessions"):
            self.max_sessions = 4
        if not hasattr(self, "_session_dir"):
            self._session_dir = None
        if not hasattr(self, "use_cpp_ops"):
            self.use_cpp_ops = True
        if not hasattr(self, "kv_cache_mb"):
            self.kv_cache_mb = 512

    @property
    def _active_tokens(self) -> list[int]:
        self._ensure_v04_attrs()
        slot = self._sessions.get("default")
        return slot.tokens if slot is not None else []

    @_active_tokens.setter
    def _active_tokens(self, value: list[int]) -> None:
        self._ensure_v04_attrs()
        if "default" in self._sessions:
            self._sessions["default"].tokens = list(value)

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
            or slot.generic_engine is None
            or slot.generic_caches is None
        ):
            return False
        kv_path, idx_path, meta_path, scales_path = self._session_paths(slot.session_id)
        slot.generic_engine.save_session_index(idx_path)

        npz_dict: dict[str, np.ndarray] = {}
        layer_meta: list[dict[str, Any]] = []
        for i, cache in enumerate(slot.generic_caches):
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
            "model_name": self.model_name,
            "kv_dtype": self.kv_dtype,
            "tokens": slot.tokens,
            "layers": layer_meta,
            "kv_path": str(kv_path),
            "saved_at": time.time(),
        }
        tmp_meta = meta_path.with_suffix(".meta.tmp")
        tmp_meta.write_text(json.dumps(meta), encoding="utf-8")
        tmp_meta.replace(meta_path)
        return True

    def _try_restore_slot_from_disk(self, sid: str) -> _SessionSlot | None:
        """Reload a persisted generic session from NVMe in <100 ms with zero re-prefill."""
        if self._session_dir is None or self.is_qwen4 or self.encrypt_pages:
            return None
        kv_path, idx_path, meta_path, scales_path = self._session_paths(sid)
        if not (kv_path.exists() and idx_path.exists() and meta_path.exists() and scales_path.exists()):
            return None
        try:
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            if meta.get("kv_dtype") != self.kv_dtype or meta.get("model_name") != self.model_name:
                return None
            caches, eng = make_ssd_prompt_cache(
                self.model,
                kv_store_path=kv_path,
                cache_capacity_mb=self.kv_cache_mb,
                kv_dtype=self.kv_dtype,
                encrypt_pages=False,
                use_cpp_ops=self.use_cpp_ops,
                open_existing=True,
            )
            eng.load_session_index(idx_path)
            with np.load(scales_path) as data:
                for i, (cache, lm) in enumerate(zip(caches, meta["layers"])):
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
                tokens=[int(t) for t in meta["tokens"]],
                generic_caches=caches,
                generic_engine=eng,
                kv_path=kv_path,
            )
        except Exception:
            return None

    def _close_slot(self, slot: _SessionSlot, remove_files: bool = False) -> None:
        slot.tokens = []
        slot.qwen4_session = None
        if slot.qwen4_kv_engine is not None:
            slot.qwen4_kv_engine.close()
            slot.qwen4_kv_engine = None
        slot.generic_caches = None
        if slot.generic_engine is not None:
            slot.generic_engine.close()
            slot.generic_engine = None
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
        sid = _sanitize_sid(session_id)
        if sid in self._sessions:
            self._sessions.move_to_end(sid)
            return self._sessions[sid]
        restored = self._try_restore_slot_from_disk(sid)
        if restored is not None:
            self._evict_lru_session_if_needed(sid)
            self._sessions[sid] = restored
            return restored
        return None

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
        """Discard one session (or all sessions if session_id == 'all')."""
        self._ensure_v04_attrs()
        if session_id == "all":
            for slot in list(self._sessions.values()):
                self._close_slot(slot, remove_files=True)
            self._sessions.clear()
            return
        sid = _sanitize_sid(session_id)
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
        self._ensure_v04_attrs()
        sid = _sanitize_sid(session_id)
        slot = self._sessions.get(sid)
        if slot is None:
            raise RuntimeError(f"No active KV session '{sid}' to save.")
        if self.is_qwen4:
            q_eng = slot.qwen4_kv_engine or self.engine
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
            assert slot.generic_engine is not None
            slot.generic_engine.save_session_index(index_path)
        persisted = self._persist_slot_to_disk(slot)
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
    ) -> Iterator[tuple[str, dict[str, Any] | None]]:
        """Yield (text_delta, None) per step, then ("", final_stats) on completion."""
        self._ensure_v04_attrs()
        sid = _sanitize_sid(session_id)
        with self._lock:
            prompt_ids = self._encode(prompt)
            n_prompt = len(prompt_ids)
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
                    and slot.qwen4_session is not None
                    and lcp > 0
                    and lcp == len(active_tokens)
                ):
                    session = slot.qwen4_session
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
                        qwen4_session=session,
                        qwen4_kv_engine=q_kv_eng,
                        kv_path=q_kv_path,
                    )
                    self._sessions[sid] = slot
                    cached_prefix = 0

                delta_ids = prompt_ids[cached_prefix:]
                ids_arr = mx.array([delta_ids], dtype=mx.int32)
                logits = None
                for s0 in range(0, len(delta_ids), self.prefill_chunk):
                    logits = session.step(ids_arr[:, s0 : s0 + self.prefill_chunk])
                    mx.eval(logits)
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
                    if self.speculative and temperature <= 0.0 and max_tokens > 1:
                        dec = SpeculativeDecoder(session, draft_k=4, proposer=NgramDraftProposer())
                        dec.proposer.ingest(prompt_ids)
                        dec.proposer.ingest([first_tok])
                        while len(generated) < max_tokens and generated[-1] not in self.eos_ids:
                            rem = max_tokens - len(generated)
                            k_draft = min(3, rem - 1)
                            drafts = dec.proposer.propose(k_draft) if k_draft > 0 else []
                            emitted = dec.verify_step(generated[-1], drafts)
                            for tok in emitted:
                                generated.append(tok)
                                slot.tokens = prompt_ids + generated[:-1]
                                dec.proposer.ingest([tok])
                                cur_text = self.tokenizer.decode(generated)
                                delta = cur_text[len(prev_text) :]
                                prev_text = cur_text
                                if delta:
                                    yield delta, None
                                if tok in self.eos_ids or len(generated) >= max_tokens:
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
                finally:
                    slot.tokens = prompt_ids + generated[:-1]
                dec_s = time.perf_counter() - t_dec0
            else:
                lcp = _lcp_len(active_tokens, prompt_ids)
                if lcp == n_prompt and lcp > 0:
                    lcp -= 1

                if reuse_session and slot is not None and slot.generic_caches is not None and lcp > 0:
                    caches = slot.generic_caches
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
                    )
                    slot = _SessionSlot(
                        session_id=sid,
                        generic_caches=caches,
                        generic_engine=eng,
                        kv_path=kv_path,
                    )
                    self._sessions[sid] = slot
                    cached_prefix = 0

                # Ensure model self_attn Quest hooks point at this active session's caches
                attach_quest_hooks(self.model, caches)

                delta_ids = prompt_ids[cached_prefix:]
                ids_arr = mx.array([delta_ids], dtype=mx.int32)
                logits = None
                for s0 in range(0, len(delta_ids), self.prefill_chunk):
                    logits = self.model(ids_arr[:, s0 : s0 + self.prefill_chunk], cache=caches)
                    mx.eval(logits)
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
                finally:
                    slot.tokens = prompt_ids + generated[:-1]
                    self._persist_slot_to_disk(slot)
                dec_s = time.perf_counter() - t_dec0

            prefilled_new = n_prompt - cached_prefix
            decoded_after_first = max(0, len(generated) - 1)
            stats = {
                "session_id": sid,
                "restored_from_disk": restored_from_disk,
                "prompt_tokens": n_prompt,
                "cached_prefix_tokens": cached_prefix,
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
    ) -> tuple[str, dict[str, Any]]:
        chunks: list[str] = []
        final_stats: dict[str, Any] = {}
        for delta, stats in self.stream_generate(
            prompt,
            max_tokens=max_tokens,
            temperature=temperature,
            reuse_session=reuse_session,
            session_id=session_id,
        ):
            if delta:
                chunks.append(delta)
            if stats is not None:
                final_stats = stats
        return "".join(chunks), final_stats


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
            runner._ensure_v04_attrs()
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
                self._send_json(200, {"sessions": sess, "max_sessions": runner.max_sessions})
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
            length = int(self.headers.get("Content-Length", "0"))
            raw_body = self.rfile.read(length).decode("utf-8") if length > 0 else "{}"
            payload = json.loads(raw_body) if raw_body.strip() else {}
            sid = payload.get("session_id") or self.headers.get("X-Session-Id") or "default"

            if self.path == "/v1/sessions/reset":
                with runner._lock:
                    runner.reset_session(sid)
                self._send_json(200, {"reset": True, "session_id": sid, "cached_tokens": 0})
                return

            if self.path == "/v1/sessions/save":
                idx_path = payload.get("index_path")
                try:
                    with runner._lock:
                        res = runner.save_session(idx_path, session_id=sid)
                    self._send_json(200, res)
                except Exception as exc:
                    self._send_json(400, {"error": str(exc)})
                return

            if self.path != "/v1/chat/completions":
                self._send_json(404, {"error": f"Unknown endpoint {self.path}"})
                return

            messages = payload.get("messages") or []
            max_tokens = int(payload.get("max_tokens", 128))
            temperature = float(payload.get("temperature", 0.0))
            stream = bool(payload.get("stream", False))
            reuse_session = bool(payload.get("reuse_session", True))
            prompt = runner.format_messages(messages)
            cid = f"chatcmpl-{uuid.uuid4().hex[:12]}"
            created = int(time.time())

            if not stream:
                text, stats = runner.generate(
                    prompt,
                    max_tokens=max_tokens,
                    temperature=temperature,
                    reuse_session=reuse_session,
                    session_id=sid,
                )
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
