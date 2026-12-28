"""Rung 6: Lossless K=4 multi-token speculative verification for MFlashKVSession.

Amortizes cold MoE expert NVMe reads, PLE reads, and KV gathers across K tokens per
forward pass while guaranteeing bit-exact greedy equivalence to S==1 decode via:
  - Exact SSDPagedKVCache.truncate() + KVCache.trim() rollback
  - Lightweight ArraysCache (GDN recurrent + PLE conv/ngram) snapshot & restore on rejection
  - Zero-RAM NgramDraftProposer (prompt lookup + recent suffix) or pluggable draft_fn
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import mlx.core as mx
from mlx_lm.models.cache import ArraysCache, CacheList, KVCache

from mflashkv.kv_cache import SSDPagedKVCache
from mflashkv.runtime import MFlashKVSession


@dataclass
class SpeculativeStats:
    verify_steps: int = 0
    draft_tokens_proposed: int = 0
    draft_tokens_accepted: int = 0
    total_tokens_emitted: int = 0
    rollbacks: int = 0

    @property
    def acceptance_rate(self) -> float:
        if self.draft_tokens_proposed == 0:
            return 0.0
        return self.draft_tokens_accepted / self.draft_tokens_proposed

    @property
    def tokens_per_step(self) -> float:
        if self.verify_steps == 0:
            return 0.0
        return self.total_tokens_emitted / self.verify_steps


class NgramDraftProposer:
    """Zero-RAM prompt-lookup + suffix n-gram drafter for long-context workloads."""

    def __init__(self, max_n: int = 4, min_n: int = 2) -> None:
        self.max_n = max_n
        self.min_n = min_n
        self._tokens: list[int] = []
        # Map n-gram tuple -> most recent starting index of the continuation
        self._index: dict[tuple[int, ...], int] = {}

    def ingest(self, tokens: list[int]) -> None:
        start = len(self._tokens)
        self._tokens.extend(tokens)
        total = len(self._tokens)
        for pos in range(max(0, start - self.max_n), total):
            for n in range(self.min_n, self.max_n + 1):
                if pos >= n:
                    key = tuple(self._tokens[pos - n : pos])
                    self._index[key] = pos

    def propose(self, k_draft: int) -> list[int]:
        """Propose up to k_draft continuation tokens from the longest matching suffix."""
        total = len(self._tokens)
        for n in range(self.max_n, self.min_n - 1, -1):
            if total < n:
                continue
            key = tuple(self._tokens[total - n : total])
            hit = self._index.get(key)
            if hit is not None and hit < total:
                cand = self._tokens[hit : min(hit + k_draft, total)]
                if cand:
                    return cand
        return []


def _clone_tree(obj: object) -> object:
    if obj is None:
        return None
    if isinstance(obj, mx.array):
        return mx.array(obj)
    if isinstance(obj, list):
        return [_clone_tree(x) for x in obj]
    if isinstance(obj, tuple):
        return tuple(_clone_tree(x) for x in obj)
    return obj


def _snapshot_caches(session: MFlashKVSession) -> list[tuple[str, object]]:
    """Snapshot recurrent ArraysCache states and KV offsets before a speculative verify pass."""
    snap: list[tuple[str, object]] = []
    for c in session.caches:
        if isinstance(c, CacheList):
            ssd_kv: SSDPagedKVCache = c[0]
            idx_cache: KVCache = c[1]
            snap.append(("kv", (ssd_kv.offset, int(idx_cache.offset))))
        elif isinstance(c, ArraysCache):
            raw = c.cache if hasattr(c, "cache") else c.state
            state_copy = _clone_tree(raw)
            lengths_copy = _clone_tree(getattr(c, "lengths", None))
            snap.append(("arrays", (state_copy, lengths_copy)))
        else:
            snap.append(("other", None))
    return snap


def _restore_caches(session: MFlashKVSession, snap: list[tuple[str, object]]) -> None:
    """Restore session caches to the exact pre-verify snapshot."""
    session.lookahead.clear()
    for c, (kind, data) in zip(session.caches, snap, strict=True):
        if kind == "kv":
            ssd_off, idx_off = data  # type: ignore[misc]
            ssd_kv: SSDPagedKVCache = c[0]
            idx_cache: KVCache = c[1]
            ssd_kv.truncate(ssd_off)
            if hasattr(idx_cache, "truncate"):
                try:
                    idx_cache.truncate(idx_off, new_tail_k=ssd_kv._tail_k)
                except TypeError:
                    idx_cache.truncate(idx_off)
            else:
                drop = int(idx_cache.offset) - idx_off
                if drop > 0:
                    idx_cache.trim(drop)
        elif kind == "arrays":
            state_copy, lengths_copy = data  # type: ignore[misc]
            if hasattr(c, "cache"):
                c.cache = _clone_tree(state_copy)
            else:
                c.state = _clone_tree(state_copy)
            if hasattr(c, "lengths"):
                c.lengths = _clone_tree(lengths_copy)


class SpeculativeDecoder:
    """Lossless K-token speculative verifier over MFlashKVSession."""

    def __init__(
        self,
        session: MFlashKVSession,
        draft_k: int = 4,
        proposer: NgramDraftProposer | None = None,
    ) -> None:
        assert draft_k >= 2, "draft_k must be >= 2"
        if getattr(session, "indexer_mode", "trained") == "quest":
            raise ValueError(
                "SpeculativeDecoder requires trained indexer mode; Quest staggered refresh "
                "is not lossless under multi-token verify."
            )
        self.session = session
        self.draft_k = draft_k
        self.proposer = proposer if proposer is not None else NgramDraftProposer()
        self.stats = SpeculativeStats()

    def verify_step(
        self,
        last_token: int,
        draft_tokens: list[int],
    ) -> list[int]:
        """Verify [last_token, *draft_tokens] in ONE forward pass; return 1..K accepted tokens.

        Guaranteed to return the exact same greedy tokens as sequential S==1 decode.
        """
        if not draft_tokens:
            logits = self.session.step(mx.array([[last_token]], dtype=mx.int32))
            mx.eval(logits)
            nxt = int(mx.argmax(logits[0, -1]).item())
            self.stats.verify_steps += 1
            self.stats.total_tokens_emitted += 1
            return [nxt]

        k_draft = len(draft_tokens)
        snap = _snapshot_caches(self.session)

        # Single S = 1 + k_draft forward pass (amortizes NVMe MoE/KV/PLE reads)
        seq = [last_token, *draft_tokens]
        logits = self.session.step(mx.array([seq], dtype=mx.int32))
        mx.eval(logits)
        preds = mx.argmax(logits[0], axis=-1).tolist()

        # Check greedy agreement prefix
        n_accepted = 0
        for i in range(k_draft):
            if int(preds[i]) == int(draft_tokens[i]):
                n_accepted += 1
            else:
                break

        emitted = draft_tokens[:n_accepted] + [int(preds[n_accepted])]
        self.stats.verify_steps += 1
        self.stats.draft_tokens_proposed += k_draft
        self.stats.draft_tokens_accepted += n_accepted
        self.stats.total_tokens_emitted += len(emitted)

        if n_accepted == k_draft:
            # All K-1 drafts accepted! Caches are already at offset_before + K; zero rollback.
            return emitted

        # Partial or zero acceptance: restore pre-verify snapshot and commit the (n_accepted + 1)
        # verified input tokens [last_token, *draft_tokens[:n_accepted]] so recurrent SSM state
        # and KV cache match sequential decode bit-for-bit.
        self.stats.rollbacks += 1
        _restore_caches(self.session, snap)
        commit_inputs = [last_token, *draft_tokens[:n_accepted]]
        _ = self.session.step(mx.array([commit_inputs], dtype=mx.int32))
        mx.eval(_)
        return emitted

    def generate(
        self,
        first_token: int,
        max_new_tokens: int,
        prompt_tokens: list[int] | None = None,
        eos_ids: set[int] | None = None,
        draft_fn: Callable[[list[int], int], list[int]] | None = None,
    ) -> list[int]:
        """Generate up to max_new_tokens starting from first_token (from prefill logits)."""
        eos = eos_ids or set()
        if prompt_tokens:
            self.proposer.ingest(prompt_tokens)
        generated = [first_token]
        self.proposer.ingest([first_token])

        while len(generated) < max_new_tokens:
            if generated[-1] in eos:
                break
            rem = max_new_tokens - len(generated)
            k_draft = min(self.draft_k - 1, rem - 1)
            if k_draft <= 0:
                drafts = []
            elif draft_fn is not None:
                drafts = draft_fn(generated, k_draft)
            else:
                drafts = self.proposer.propose(k_draft)

            emitted = self.verify_step(generated[-1], drafts)
            for tok in emitted:
                generated.append(tok)
                self.proposer.ingest([tok])
                if tok in eos or len(generated) >= max_new_tokens:
                    break
        return generated
