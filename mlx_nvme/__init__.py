"""mlx-nvme: Unified NVMe SSD streaming runtime for Apple Silicon MLX models.

Re-exports the core NVMe KV, MLA, Quest indexer, and OpenAI-compatible server APIs.
"""

from __future__ import annotations

from typing import Any

from mflashkv import __version__
from mflashkv.io_engine import MFlashIOEngine, MFlashStats

__all__ = [
    "__version__",
    "MFlashIOEngine",
    "MFlashStats",
    "SSDPagedKVCache",
    "TOKENS_PER_PAGE",
    "QuestPageIndexer",
    "GenericSSDKVCache",
    "make_ssd_prompt_cache",
    "MLASSDKVCache",
    "make_mla_ssd_prompt_cache",
    "MFlashRunner",
    "make_openai_server",
]


def __getattr__(name: str) -> Any:
    if name in ("SSDPagedKVCache", "TOKENS_PER_PAGE"):
        from mflashkv import kv_cache

        return getattr(kv_cache, name)
    if name == "QuestPageIndexer":
        from mflashkv import quest_indexer

        return quest_indexer.QuestPageIndexer
    if name in ("GenericSSDKVCache", "make_ssd_prompt_cache"):
        from mflashkv import generic_kv

        return getattr(generic_kv, name)
    if name in ("MLASSDKVCache", "make_mla_ssd_prompt_cache"):
        from mflashkv import mla_kv

        return getattr(mla_kv, name)
    if name in ("MFlashRunner", "make_openai_server"):
        from mflashkv import server

        return getattr(server, name)
    raise AttributeError(f"module 'mlx_nvme' has no attribute {name!r}")
