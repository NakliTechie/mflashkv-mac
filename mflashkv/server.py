"""Unified runner and OpenAI-compatible HTTP server for mflashkv-mac.

Supports:
  - Qwen4 (`qwen4_moe` / `qwen4_exp`): full 3-surface NVMe streaming (KV + PLE + MoE),
    trained L-3 indexer or training-free Quest Level-2 Super-Box, optional K=4 speculative verify.
  - Any standard mlx-lm GQA/MHA model (Llama, Qwen3, Gemma, Mistral): drop-in NVMe-paged
    KV cache via `GenericSSDKVCache` + Quest Level-2 Super-Box.
  - Multi-turn KV session persistence: reuses the longest common token prefix across
    /v1/chat/completions turns (zero re-prefill of prior turns; trim-on-edit for GQA models).
"""

from __future__ import annotations

import json
import shutil
import tempfile
import threading
import time
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Iterator

import mlx.core as mx

from mflashkv.generic_kv import GenericSSDKVCache, make_ssd_prompt_cache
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


class MFlashRunner:
    """Model-agnostic NVMe-backed text generator with multi-turn KV prefix persistence."""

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

        self._owns_tmp = kv_store_dir is None
        self._work_dir = (
            Path(tempfile.mkdtemp(prefix="mflashkv_run_"))
            if kv_store_dir is None
            else Path(kv_store_dir)
        )
        self._work_dir.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()

        # Persistent multi-turn session state
        self._active_tokens: list[int] = []
        self._active_qwen4_session: MFlashKVSession | None = None
        self._active_generic_caches: list[GenericSSDKVCache] | None = None
        self._active_generic_engine: MFlashIOEngine | None = None
        self._active_generic_kv_path: Path | None = None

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

    def reset_session(self) -> None:
        """Discard the active multi-turn KV session."""
        self._active_tokens = []
        self._active_qwen4_session = None
        self._active_generic_caches = None
        eng = getattr(self, "_active_generic_engine", None)
        if eng is not None:
            eng.close()
            self._active_generic_engine = None
        kvp = getattr(self, "_active_generic_kv_path", None)
        if kvp is not None:
            kvp.unlink(missing_ok=True)
            self._active_generic_kv_path = None

    def save_session(self, index_path: str | Path) -> dict[str, Any]:
        """Atomically persist the active KV block index and fsync the NVMe backing store."""
        eng = self.engine if self.is_qwen4 else self._active_generic_engine
        if eng is None:
            raise RuntimeError("No active KV session to save.")
        eng.save_session_index(index_path)
        return {
            "saved": True,
            "index_path": str(index_path),
            "cached_tokens": len(self._active_tokens),
        }

    def close(self) -> None:
        self.reset_session()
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
    ) -> Iterator[tuple[str, dict[str, Any] | None]]:
        """Yield (text_delta, None) per step, then ("", final_stats) on completion."""
        with self._lock:
            prompt_ids = self._encode(prompt)
            n_prompt = len(prompt_ids)
            mx.reset_peak_memory()

            active_tokens = getattr(self, "_active_tokens", [])
            if not reuse_session:
                self.reset_session()
                active_tokens = []

            t_pre0 = time.perf_counter()
            cached_prefix = 0

            if self.is_qwen4:
                assert self.engine is not None
                lcp = _lcp_len(active_tokens, prompt_ids)
                if lcp == n_prompt and lcp > 0:
                    lcp -= 1  # Always feed at least 1 token to produce logits

                # Qwen4 has recurrent GDN state: reuse on exact append-only continuation
                if (
                    reuse_session
                    and self._active_qwen4_session is not None
                    and lcp > 0
                    and lcp == len(active_tokens)
                ):
                    session = self._active_qwen4_session
                    cached_prefix = lcp
                else:
                    session = MFlashKVSession(
                        self.model,
                        self.engine,
                        wired_cap_mb=self.wired_cap_mb,
                        enable_lookahead=(self.indexer_mode == "trained"),
                        indexer_mode=self.indexer_mode,
                    )
                    self._active_qwen4_session = session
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
                        cur_text = self.tokenizer.decode(generated)
                        delta = cur_text[len(prev_text) :]
                        prev_text = cur_text
                        if delta:
                            yield delta, None
                dec_s = time.perf_counter() - t_dec0
                # Exact tokens currently materialized inside session KV cache
                self._active_tokens = prompt_ids + generated[:-1]
            else:
                lcp = _lcp_len(active_tokens, prompt_ids)
                if lcp == n_prompt and lcp > 0:
                    lcp -= 1

                caches = getattr(self, "_active_generic_caches", None)
                if reuse_session and caches is not None and lcp > 0:
                    drop = len(active_tokens) - lcp
                    if drop > 0:
                        for c in caches:
                            c.trim(drop)
                    cached_prefix = lcp
                else:
                    self.reset_session()
                    kv_path = self._work_dir / f"generic_{uuid.uuid4().hex[:8]}.kv"
                    caches, eng = make_ssd_prompt_cache(
                        self.model,
                        kv_store_path=kv_path,
                        cache_capacity_mb=getattr(self, "kv_cache_mb", 512),
                        kv_dtype=self.kv_dtype,
                        encrypt_pages=self.encrypt_pages,
                    )
                    self._active_generic_caches = caches
                    self._active_generic_engine = eng
                    self._active_generic_kv_path = kv_path
                    cached_prefix = 0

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
                    cur_text = self.tokenizer.decode(generated)
                    delta = cur_text[len(prev_text) :]
                    prev_text = cur_text
                    if delta:
                        yield delta, None
                dec_s = time.perf_counter() - t_dec0
                self._active_tokens = prompt_ids + generated[:-1]

            prefilled_new = n_prompt - cached_prefix
            stats = {
                "prompt_tokens": n_prompt,
                "cached_prefix_tokens": cached_prefix,
                "prefilled_new_tokens": prefilled_new,
                "completion_tokens": len(generated),
                "ttft_s": round(ttft_s, 3),
                "prefill_tok_s": round(prefilled_new / max(ttft_s, 1e-6), 2),
                "decode_tok_s": round(len(generated) / max(dec_s, 1e-6), 2),
                "peak_gpu_mb": round(mx.get_peak_memory() / (1024 * 1024), 1),
            }
            yield "", stats

    def generate(
        self,
        prompt: str,
        max_tokens: int = 128,
        temperature: float = 0.0,
        reuse_session: bool = True,
    ) -> tuple[str, dict[str, Any]]:
        chunks: list[str] = []
        final_stats: dict[str, Any] = {}
        for delta, stats in self.stream_generate(
            prompt, max_tokens=max_tokens, temperature=temperature, reuse_session=reuse_session
        ):
            if delta:
                chunks.append(delta)
            if stats is not None:
                final_stats = stats
        return "".join(chunks), final_stats


def make_openai_server(
    runner: MFlashRunner, host: str = "127.0.0.1", port: int = 8080
) -> ThreadingHTTPServer:
    """Create a stdlib ThreadingHTTPServer exposing OpenAI-compatible endpoints + session control."""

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
                self._send_json(
                    200,
                    {
                        "status": "ok",
                        "model": runner.model_name,
                        "kv_dtype": runner.kv_dtype,
                        "indexer": runner.indexer_mode,
                        "load_s": runner.load_s,
                        "cached_tokens": len(getattr(runner, "_active_tokens", [])),
                    },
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
            length = int(self.headers.get("Content-Length", "0"))
            raw_body = self.rfile.read(length).decode("utf-8") if length > 0 else "{}"
            payload = json.loads(raw_body) if raw_body.strip() else {}

            if self.path == "/v1/sessions/reset":
                with runner._lock:
                    runner.reset_session()
                self._send_json(200, {"reset": True, "cached_tokens": 0})
                return

            if self.path == "/v1/sessions/save":
                idx_path = payload.get("index_path")
                if not idx_path:
                    self._send_json(400, {"error": "index_path is required"})
                    return
                try:
                    with runner._lock:
                        res = runner.save_session(idx_path)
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
