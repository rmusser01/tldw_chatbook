"""Say so before search indexing downloads an embedding model (TASK-34000.33, L-33c).

The first import on a fresh profile builds the shared RAG service, and the
build itself fetches the embedding model from Hugging Face:
``RAGService.__init__`` embeds a probe text to learn the model's dimension.
The review saw ~15.7 s of undisclosed network egress in a local-first app.
``pending_model_download`` answers, BEFORE that build, from the same RAG
config the build will use, whether a download is about to happen -- so the
Library queue can name the model and its source while it runs.

Stdlib-only at import; the config, the wrapper's model rule and
``huggingface_hub`` are imported inside the probe. Tests patch
``_hub_offline``, ``_model_cached`` and ``_model_cache_dir`` (TASK-21562:
the suite runs with the hub offline, and its constant freezes at import).
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass
from typing import Any
from urllib.parse import urlsplit

from loguru import logger

HUGGING_FACE = "Hugging Face"
_HUB_HOST = "huggingface.co"
#: Cached means its config AND one weights file: a half-finished earlier
#: download still fetches.
_WEIGHT_FILES = ("model.safetensors", "pytorch_model.bin")
#: A large model's weights are shards listed in an index; it is cached when
#: the index and every shard it names are.
_SHARDED_WEIGHT_INDEXES = ("model.safetensors.index.json", "pytorch_model.bin.index.json")


@dataclass(frozen=True)
class ModelDownloadDisclosure:
    """A download building the shared RAG service will start.

    Attributes:
        repo_id: The model repository, e.g.
            ``sentence-transformers/all-MiniLM-L6-v2``.
        source: Where it comes from (``"Hugging Face"`` or a named mirror).
    """

    repo_id: str
    source: str

    @property
    def line(self) -> str:
        """The queue line shown while the download runs."""
        return (
            "Preparing search index — one-time model download: "
            f"{self.repo_id} from {self.source}…"
        )


def pending_model_download(config: Any = None) -> ModelDownloadDisclosure | None:
    """Return the download building the shared RAG service would start, if any.

    Args:
        config: The RAG config the build will use; ``None`` resolves the
            active one (``resolve_active_rag_config``), as the shared build
            does for the indexer.

    Returns:
        ``None`` when nothing will be fetched: not a Hub model (mock,
        ``openai/``, a local folder -- the wrapper's own rule), the hub is
        offline or absent, or the model is cached. Never raises.
    """
    try:
        if config is None:
            from .simplified.active_config import resolve_active_rag_config

            config = resolve_active_rag_config()
        from .simplified.embeddings_wrapper import hub_repo_for_model

        repo_id = hub_repo_for_model(str(getattr(config, "embedding_model", "") or ""))
        if repo_id is None or _hub_offline():
            return None
        if _model_cached(repo_id, _model_cache_dir()):
            return None
        return ModelDownloadDisclosure(repo_id=repo_id, source=_hub_source())
    except Exception as exc:
        logger.debug(f"Model download probe failed: {type(exc).__name__}")
        return None


def _hub_offline() -> bool:
    try:
        from huggingface_hub import constants
    except ImportError:
        return True  # no hub client: nothing can be fetched through it
    return bool(getattr(constants, "HF_HUB_OFFLINE", False))


def _model_cache_dir() -> str:
    """The folder the shared build hands the embeddings wrapper (``rag_service.py:781``)."""
    from tldw_chatbook.config import get_model_cache_dir

    return str(get_model_cache_dir())


def _model_cached(repo_id: str, cache_dir: str | None) -> bool:
    from huggingface_hub import try_to_load_from_cache

    def cached_path(filename: str) -> str | None:
        path = try_to_load_from_cache(repo_id, filename, cache_dir=cache_dir)
        return path if isinstance(path, str) else None

    def sharded_cached(index_name: str) -> bool:
        index = cached_path(index_name)
        if index is None:
            return False
        with open(index, encoding="utf-8") as handle:
            shards = set(json.load(handle).get("weight_map", {}).values())
        return bool(shards) and all(cached_path(shard) for shard in shards)

    if cached_path("config.json") is None:
        return False
    return any(cached_path(name) for name in _WEIGHT_FILES) or any(
        sharded_cached(name) for name in _SHARDED_WEIGHT_INDEXES
    )


def _hub_source() -> str:
    endpoint = os.environ.get("HF_ENDPOINT", "").strip()
    host = urlsplit(endpoint).hostname if endpoint else None
    if not host or host == _HUB_HOST:
        return HUGGING_FACE
    return f"{HUGGING_FACE} mirror {host}"
