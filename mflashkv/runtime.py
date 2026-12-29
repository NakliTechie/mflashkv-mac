"""MFlashKV runtime integration with mlx-lm Qwen4ExpModel."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import mlx.core as mx
import numpy as np
from mlx_lm.layers.attention import create_attention_mask, scaled_dot_product_attention
from mlx_lm.layers.recurrent import create_ssm_mask
from mlx_lm.models.cache import ArraysCache, CacheList, KVCache
from mlx_lm.models.qwen4_exp.layers import _inject
from safetensors import safe_open

from mflashkv.expert_ssd import LayerExpertStore, SSDSparseMoeBlock
from mflashkv.io_engine import MFlashIOEngine
from mflashkv.kv_cache import LookaheadController, SSDPagedKVCache, TOKENS_PER_PAGE
from mflashkv.ple_ssd import SSDNGramEmbedding
from mflashkv.quest_indexer import QuestPageIndexer
from mflashkv.safetensors_index import SafetensorsShardIndex

try:
    from mflashkv import _cpp_ops as _CPP_OPS
except ImportError:
    _CPP_OPS = None


def load_mflashkv_model(
    model_dir: str | Path,
    engine: MFlashIOEngine,
    index_path: str | Path | None = None,
    offload_ple: bool = True,
    offload_experts: bool = True,
    experts_per_layer_cache: int = 32,
    ple_hot_cache_mb: float = 64.0,
) -> tuple[Any, SafetensorsShardIndex, dict[str, Any]]:
    """Load Qwen4-35B-A3B with only always-resident weights in RAM (~4.2 GB).

    Skips loading the ~11.5 GB PLE n-gram tables and ~17.3 GB MoE routed experts
    into RAM when offload_ple/offload_experts are True, wiring them directly to
    SafetensorsShardIndex + MFlashIOEngine instead.
    """
    import json
    import mlx.nn as nn
    from mlx_lm.models.qwen4_exp.config import ModelArgs
    from mlx_lm.models.qwen4_exp.model import Model

    model_path = Path(model_dir)
    cfg = json.loads((model_path / "config.json").read_text())
    quant = cfg.get("quantization") or cfg.get("quantization_config") or {}
    group_size = int(quant.get("group_size", 64))
    bits = int(quant.get("bits", 4))

    model = Model(ModelArgs.from_dict(cfg))
    if quant:
        nn.quantize(
            model,
            group_size=group_size,
            bits=bits,
            class_predicate=lambda p, m: hasattr(m, "to_quantized")
            and model.quant_predicate(p, m),
        )

    shard_index = SafetensorsShardIndex(model_path, nocache=True)

    # Load only resident tensors (skip PLE n-gram tables and MoE routed switch_mlp if offloaded)
    resident_weights: dict[str, mx.array] = {}
    skipped_bytes = 0
    for name, info in shard_index.tensors.items():
        if name.startswith(("mtp.", "model.mtp.", "model.visual.", "visual.", "vision_tower.")):
            continue
        if offload_ple and ".ple_embedding.ngram_embedding." in name:
            skipped_bytes += info.nbytes
            continue
        if offload_experts and ".mlp.switch_mlp." in name:
            skipped_bytes += info.nbytes
            continue
        raw = np.frombuffer(
            __import__("os").pread(info.fd, info.nbytes, info.data_offset), dtype=np.uint8
        )
        from mflashkv.safetensors_index import raw_bytes_to_mlx

        resident_weights[name] = raw_bytes_to_mlx(raw, info.dtype, info.shape)

    sanitized = model.sanitize(resident_weights)
    expected_keys = {k for k, _ in __import__("mlx.utils", fromlist=["tree_flatten"]).tree_flatten(model.parameters())}
    missing = expected_keys - set(sanitized.keys())
    unexpected_missing = [
        k
        for k in sorted(missing)
        if not (
            (offload_ple and ".ple_embedding.ngram_embedding." in k)
            or (offload_experts and ".mlp.switch_mlp." in k)
            or k.startswith(("mtp.", "model.mtp.", "model.visual.", "visual.", "vision_tower."))
        )
    ]
    if unexpected_missing:
        raise RuntimeError(
            f"Missing {len(unexpected_missing)} resident model weights: {unexpected_missing[:5]}"
        )
    model.load_weights(list(sanitized.items()), strict=False)

    # Wire SSD PLE streamer
    if offload_ple:
        for i, layer in enumerate(model.model.layers):
            if layer.ple is not None:
                layer.ple.ple_embedding = SSDNGramEmbedding(
                    layer.ple.ple_embedding,
                    shard_index=shard_index,
                    engine=engine,
                    layer_idx=i,
                    group_size=group_size,
                    bits=bits,
                    hot_cache_mb=ple_hot_cache_mb,
                )

    # Wire SSD MoE expert streamers + L+1 router lookahead
    expert_stores: list[LayerExpertStore] = []
    if offload_experts:
        for i in range(len(model.model.layers)):
            expert_stores.append(
                LayerExpertStore(
                    layer_idx=i,
                    shard_index=shard_index,
                    engine=engine,
                    max_resident_experts=experts_per_layer_cache,
                    group_size=group_size,
                    bits=bits,
                )
            )
        for i, layer in enumerate(model.model.layers):
            next_gate = model.model.layers[i + 1].mlp.gate if i + 1 < len(model.model.layers) else None
            next_store = expert_stores[i + 1] if i + 1 < len(expert_stores) else None
            layer.mlp = SSDSparseMoeBlock(
                layer.mlp,
                store=expert_stores[i],
                next_layer_gate=next_gate,
                next_layer_store=next_store,
            )

    index_info = None
    if index_path is not None:
        index_info = apply_mflashkv_index(model, index_path)

    mx.eval(model.parameters())
    meta = {
        "resident_tensors_loaded": len(sanitized),
        "offloaded_bytes": skipped_bytes,
        "offload_ple": offload_ple,
        "offload_experts": offload_experts,
        "experts_per_layer_cache": experts_per_layer_cache,
        "index_info": index_info,
    }
    return model, shard_index, meta


def apply_mflashkv_index(model: Any, index_path: str | Path) -> dict[str, Any]:
    """Overlay saladday1/Qwen4-35B-A3B-MFlashKV qwen4-index.safetensors onto the model.

    Keeps the 20 sparse-indexer tensors (65 MiB total) in native BF16 nn.Linear
    layers so L-3 lookahead recall stays >= 97% on 4-bit Qwen4-35B-A3B weights.
    """
    import mlx.nn as nn

    path = Path(index_path)
    if not path.exists():
        raise FileNotFoundError(f"Index checkpoint not found: {path}")

    with safe_open(str(path), framework="numpy") as f:
        meta = f.metadata() or {}
        if meta.get("lead") != "3" or meta.get("shared") != "residual":
            raise ValueError(f"Unexpected qwen4-index metadata: {meta}")
        keys = list(f.keys())

    tensors = mx.load(str(path))
    applied = 0
    for key in keys:
        parts = key.split(".")
        layer_idx = int(parts[1])
        parent = model.model.layers[layer_idx]
        for attr in parts[2:-2]:
            parent = getattr(parent, attr)
        mod_name = parts[-2]
        w = tensors[key]
        out_dim, in_dim = w.shape
        lin = nn.Linear(in_dim, out_dim, bias=False)
        lin.weight = w
        setattr(parent, mod_name, lin)
        applied += 1

    return {"metadata": meta, "tensors_applied": applied, "dtype": "bfloat16"}


class MFlashKVSession:
    """Runs Qwen4ExpModel with 4 KiB SSD KV paging, L-3 prefetch, and L reselection."""

    def __init__(
        self,
        model: Any,
        engine: MFlashIOEngine,
        wired_cap_mb: int | None = 11264,
        enable_lookahead: bool = True,
        indexer_mode: str = "trained",
    ) -> None:
        self.model = model
        self.engine = engine
        self.enable_lookahead = enable_lookahead and (indexer_mode == "trained")
        self.indexer_mode = indexer_mode
        self.lookahead = LookaheadController(engine)

        if hasattr(mx, "set_wired_limit"):
            if wired_cap_mb is not None and wired_cap_mb > 0:
                mx.set_wired_limit(wired_cap_mb * 1024 * 1024)
            else:
                # Uncapped: wire up to Metal's full recommended working set so macOS
                # does not page out resident weights and LRU caches between layers.
                info = mx.device_info()
                max_ws = int(info.get("max_recommended_working_set_size", 0))
                if max_ws > 0:
                    mx.set_wired_limit(max_ws)

        self.full_attn_layers = [
            i for i, layer in enumerate(model.layers) if layer.layer_type == "full_attention"
        ]
        self.layer_to_slot = {idx: slot for slot, idx in enumerate(self.full_attn_layers)}
        # Map trigger layer (L - 3) -> target full-attention layer L
        self.trigger_to_target = {
            idx - 3: idx for idx in self.full_attn_layers if idx >= 3
        }
        self.caches = self._make_caches()
        # Track SSD PLE embeddings for token-entry async prefetch (overlaps with embed + layer 0)
        self._ple_entries = [
            (idx, layer.ple.ple_embedding)
            for idx, layer in enumerate(model.layers)
            if layer.ple is not None and isinstance(layer.ple.ple_embedding, SSDNGramEmbedding)
        ]
        # Compiled static-shape elementwise gate*out helper for decode
        self._gated_out = mx.compile(lambda o, g: o * mx.sigmoid(g))

    def _make_caches(self) -> list[Any]:
        caches: list[Any] = []
        for idx, layer in enumerate(self.model.layers):
            if layer.layer_type == "full_attention":
                ssd_kv = SSDPagedKVCache(self.engine, self.layer_to_slot[idx])
                if self.indexer_mode == "quest":
                    attn = layer.self_attn
                    budget = getattr(attn.indexer, "token_budget", 2048)
                    q_idx = QuestPageIndexer(
                        n_kv_heads=attn.n_kv_heads,
                        head_dim=attn.head_dim,
                        token_budget=budget,
                        layer_slot=self.layer_to_slot[idx],
                    )
                    caches.append(CacheList(ssd_kv, q_idx))
                else:
                    caches.append(CacheList(ssd_kv, KVCache()))
            else:
                caches.append(ArraysCache(2 if layer.ple is None else 4))
        return caches

    def _paged_full_attention(
        self,
        layer: Any,
        layer_idx: int,
        x: mx.array,
        mask: Any,
        cache: CacheList,
    ) -> mx.array:
        attn = layer.self_attn
        B, S, _ = x.shape
        assert B == 1, "MFlashKVSession currently supports batch size 1"
        ssd_kv: SSDPagedKVCache = cache[0]
        idx_cache: KVCache = cache[1]
        offset = ssd_kv.offset

        q, gate = mx.split(attn.q_proj(x).reshape(B, S, attn.n_heads, -1), 2, axis=-1)
        gate = gate.reshape(B, S, -1)
        q = attn.q_norm(q).transpose(0, 2, 1, 3)
        k = attn.k_norm(attn.k_proj(x).reshape(B, S, attn.n_kv_heads, -1)).transpose(
            0, 2, 1, 3
        )
        v = attn.v_proj(x).reshape(B, S, attn.n_kv_heads, -1).transpose(0, 2, 1, 3)
        q, k = attn.rope(q, offset=offset), attn.rope(k, offset=offset)

        # Persist new tokens into 4 KiB APFS KV store + LRU cache
        ssd_kv.append(k, v)
        kv_len = ssd_kv.offset

        # Exact in-RAM sparse selection at layer L (trained QSAIndexer OR training-free Quest)
        if isinstance(idx_cache, QuestPageIndexer):
            idx_cache.append_keys(k)
            selection = idx_cache.select_pages(q, kv_len)
        else:
            selection = attn.indexer(x, idx_cache)

        if selection is None:
            # Context fits within indexer budget (<= 2048 tokens): dense causal attention
            self.lookahead.wait_and_release(layer_idx, None)
            k_all, v_all = ssd_kv.gather_all_dense()
            out = scaled_dot_product_attention(
                q, k_all, v_all, cache=None, scale=attn.scale, mask=mask
            )
        elif S == 1 and _CPP_OPS is not None:
            # Zero-sync C++ MLX primitive fast path: NO mx.eval(tok, valid), NO NumPy, NO mx.take on pages!
            tok, valid = selection
            self.lookahead.wait_and_release(layer_idx, None)
            k_sel, v_sel = _CPP_OPS.gather_decode_kv(
                self.engine.handle_ptr,
                ssd_kv.layer_slot,
                tok,
                valid,
                ssd_kv.n_complete_pages,
                ssd_kv.use_bf16_pages,
                int(ssd_kv._page_scales.ctypes.data),
            )
            # Blend 0..3 in-RAM tail tokens directly on GPU (zero CPU<->GPU sync on tail!)
            if ssd_kv._tail_k is not None and ssd_kv._tail_v is not None:
                comp_lim = ssd_kv.n_complete_pages * TOKENS_PER_PAGE
                t_idx = tok[0, 0]  # [M]
                is_tail = (t_idx >= comp_lim) & valid[0, 0]  # [M]
                tail_pos = mx.clip(t_idx - comp_lim, 0, ssd_kv.n_tail - 1)
                k_tail = mx.take(ssd_kv._tail_k.transpose(1, 0, 2), tail_pos, axis=1)[None]
                v_tail = mx.take(ssd_kv._tail_v.transpose(1, 0, 2), tail_pos, axis=1)[None]
                m_tail = is_tail[None, None, :, None]
                k_sel = mx.where(m_tail, k_tail, k_sel)
                v_sel = mx.where(m_tail, v_tail, v_sel)
            out = mx.fast.scaled_dot_product_attention(
                q, k_sel, v_sel, scale=attn.scale, mask=valid[:, None]
            )
        else:
            tok, valid = selection  # [1, S, (k+1)*4]
            mx.eval(tok, valid)
            tok_np = np.array(tok[0], dtype=np.int32)
            valid_np = np.array(valid[0], dtype=bool)
            valid_toks = tok_np[valid_np]
            needed_pages = np.unique(valid_toks // TOKENS_PER_PAGE).astype(np.uint32)
            complete_needed = needed_pages[needed_pages < ssd_kv.n_complete_pages]

            # Complete L-3 async prefetch (and record lookahead recall)
            self.lookahead.wait_and_release(layer_idx, complete_needed)

            # Gather exact selected pages via single-call C++ gather_copy_sync
            k_g, v_g = ssd_kv.gather_selected_pages_sorted(complete_needed)
            n_local_pages = int(complete_needed.size)
            tail_base = n_local_pages * TOKENS_PER_PAGE

            # O(K log K) vectorized remap via searchsorted (zero O(n_complete_pages) LUT alloc)
            remap = np.zeros(tok_np.shape, dtype=np.int32)
            pages_arr = (tok_np // TOKENS_PER_PAGE).astype(np.uint32, copy=False)
            rem_arr = tok_np % TOKENS_PER_PAGE
            if n_local_pages > 0:
                complete_m = (pages_arr < ssd_kv.n_complete_pages) & valid_np
                if np.any(complete_m):
                    loc_idx = np.searchsorted(complete_needed, pages_arr[complete_m])
                    remap[complete_m] = (
                        loc_idx.astype(np.int32) * TOKENS_PER_PAGE + rem_arr[complete_m]
                    )
            tail_m = (pages_arr >= ssd_kv.n_complete_pages) & valid_np
            if np.any(tail_m):
                remap[tail_m] = tail_base + (
                    tok_np[tail_m] - ssd_kv.n_complete_pages * TOKENS_PER_PAGE
                )

            tok_local = mx.array(remap)[None]
            if S == 1:
                k_sel = mx.take(k_g[0], tok_local[0, 0], axis=1)[None]
                v_sel = mx.take(v_g[0], tok_local[0, 0], axis=1)[None]
                out = mx.fast.scaled_dot_product_attention(
                    q, k_sel, v_sel, scale=attn.scale, mask=valid[:, None]
                )
            else:
                out = attn._sparse_attention(q, k_g, v_g, tok_local, valid)

        out = out.transpose(0, 2, 1, 3).reshape(B, S, -1)
        return attn.o_proj(self._gated_out(out, gate))

    def step(self, ids: mx.array) -> mx.array:
        """Run one forward pass (prefill chunk or single decode token) and return logits."""
        # Overlap 16-head PLE NVMe pread with embed_tokens + layer 0 compute
        for ple_idx, ple_emb in self._ple_entries:
            ple_emb.prefetch(ids, self.caches[ple_idx])

        inner = self.model.model
        h = inner.embed_tokens(ids)

        attn_cache = self.caches[inner.first_attention]
        # Pass a lightweight offset proxy for causal mask generation
        mask = create_attention_mask(h, cache=attn_cache[0])
        conv_mask = create_ssm_mask(h, cache=self.caches[inner.first_linear])

        h = mx.tile(h, (1, 1, inner.hc))
        for i, (layer, c) in enumerate(zip(inner.layers, self.caches, strict=True)):
            # Issue L-3 async KV prefetch before this layer's compute
            if self.enable_lookahead and i in self.trigger_to_target:
                target_idx = self.trigger_to_target[i]
                target_layer = inner.layers[target_idx]
                target_cache = self.caches[target_idx]
                self.lookahead.issue_prefetch(
                    h=h,
                    target_layer=target_layer,
                    target_layer_idx=target_idx,
                    target_layer_slot=self.layer_to_slot[target_idx],
                    idx_cache=target_cache[1],
                    n_complete_pages=target_cache[0].n_complete_pages,
                )

            if layer.ple is not None:
                h = h + layer.ple(h, ids, c, mask=conv_mask)

            x, inject = layer.attn_hyper_connection(h)
            if layer.layer_type == "linear_attention":
                x = layer.linear_attn(x, conv_mask, c)
            else:
                x = self._paged_full_attention(layer, i, x, mask, c)
            h = _inject(h, x, inject)

            x, inject = layer.mlp_hyper_connection(h)
            h = _inject(h, layer.mlp(x), inject)

        out = inner.hyper_connection_mixer(h)
        if self.model.args.text.tie_word_embeddings:
            return inner.embed_tokens.as_linear(out)
        return self.model.lm_head(out)
