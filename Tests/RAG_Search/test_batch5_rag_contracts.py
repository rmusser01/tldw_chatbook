"""Regression tests for Batch 5 RAG contracts (P1-6, P1-14a, P1-14b, RAG P2)."""

from __future__ import annotations

import inspect
import sqlite3
from pathlib import Path
from types import SimpleNamespace
from typing import List

import pytest
from loguru import logger

from tldw_chatbook.Chat.Chat_Functions import chat_api_call as real_chat_api_call
from tldw_chatbook.RAG_Search import reranker as reranker_module
from tldw_chatbook.RAG_Search.reranker import (
    REASONING_TOKEN_FLOOR,
    PointwiseReranker,
    RerankingConfig,
)
from tldw_chatbook.RAG_Search.simplified import (
    IndexingResult,
    RAGConfig,
    create_rag_service,
)
from tldw_chatbook.RAG_Search.simplified.rag_service import RAGService
from tldw_chatbook.RAG_Search.simplified.vector_store import (
    InMemoryVectorStore,
    SearchResult,
)


# ---------------------------------------------------------------------------
# P1-6: _readable_result_note_ids standalone fallback & error warning
# ---------------------------------------------------------------------------


def test_readable_result_note_ids_allows_standalone_index_when_no_chachanotes_db(
    monkeypatch: pytest.MonkeyPatch,
):
    """When no ChaChaNotes DB exists (standalone vector index), note IDs are admitted."""
    service = RAGService.__new__(RAGService)
    monkeypatch.setattr(service, "_resolve_chachanotes_db_path", lambda: None)

    ids = {"note-1", "note-2"}
    assert service._readable_result_note_ids(ids) == ids


def test_readable_result_note_ids_logs_warning_and_fails_closed_on_db_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    """A DB/OS/value failure fails closed (empty set) AND logs a warning."""
    service = RAGService.__new__(RAGService)
    fake_db = tmp_path / "broken.sqlite"
    fake_db.write_bytes(b"not-a-db")
    monkeypatch.setattr(service, "_resolve_chachanotes_db_path", lambda: fake_db)

    def _boom(_path: Path):
        raise sqlite3.DatabaseError("database disk image is malformed")

    monkeypatch.setattr(service, "_connect_chacha_readonly", _boom)

    warnings: list[str] = []
    sink_id = logger.add(warnings.append, level="WARNING", format="{message}")
    try:
        result = service._readable_result_note_ids({"note-1"})
    finally:
        logger.remove(sink_id)

    assert result == set()
    assert warnings, "expected a warning log when ChaChaNotes DB read fails"


# ---------------------------------------------------------------------------
# P1-14a: IndexingResult metadata field & parent indexing success
# ---------------------------------------------------------------------------


def test_indexing_result_accepts_and_serializes_metadata():
    """IndexingResult accepts optional metadata and preserves it in to_dict()."""
    result = IndexingResult(
        doc_id="doc-1",
        chunks_created=3,
        time_taken=0.25,
        success=True,
        metadata={"parent_chunks_created": 2, "parent_retrieval_enabled": True},
    )
    assert result.metadata == {
        "parent_chunks_created": 2,
        "parent_retrieval_enabled": True,
    }
    as_dict = result.to_dict()
    assert as_dict["metadata"] == result.metadata


@pytest.mark.asyncio
async def test_enhanced_rag_index_document_and_batch_with_parents_succeed():
    """index_document_with_parents and index_batch_with_parents return success=True."""
    config = RAGConfig()
    config.embedding.model = "mock"
    config.vector_store.type = "in_memory"

    service = create_rag_service(profile_name="hybrid_enhanced", config=config)

    text = "Parent document retrieval test paragraph with distinct domain facts. " * 25
    single = await service.index_document_with_parents(
        doc_id="parent-single-1",
        content=text,
        title="Single Parent Doc",
        metadata={"source": "unit"},
        use_structural_chunking=False,
    )
    assert single.success is True, f"single parent indexing failed: {single.error}"
    assert single.error is None
    assert single.chunks_created > 0
    assert isinstance(single.metadata, dict)
    assert single.metadata.get("parent_retrieval_enabled") is True

    batch = await service.index_batch_with_parents(
        documents=[
            {
                "id": "parent-batch-1",
                "content": text,
                "title": "Batch Doc 1",
                "metadata": {"source": "batch"},
            }
        ],
        show_progress=False,
        use_structural_chunking=False,
    )
    assert len(batch) == 1
    assert batch[0].success is True, f"batch parent indexing failed: {batch[0].error}"
    assert batch[0].chunks_created > 0
    assert isinstance(batch[0].metadata, dict)
    assert "parent_chunks_created" in batch[0].metadata


# ---------------------------------------------------------------------------
# P1-14b: InMemoryVectorStore._get_cached_memory_info
# ---------------------------------------------------------------------------


def test_in_memory_vector_store_memory_info_and_pressure(
    monkeypatch: pytest.MonkeyPatch,
):
    """InMemoryVectorStore implements _get_cached_memory_info for stats & pressure."""
    import tldw_chatbook.RAG_Search.simplified.vector_store as vs_module

    store = InMemoryVectorStore(
        max_documents=100,
        memory_threshold_mb=50,
    )

    assert hasattr(store, "_get_cached_memory_info")

    fake_rss_bytes = 200 * 1024 * 1024  # 200 MB > 50 MB threshold
    monkeypatch.setattr(
        vs_module.psutil,
        "Process",
        lambda: SimpleNamespace(memory_info=lambda: SimpleNamespace(rss=fake_rss_bytes)),
    )
    monkeypatch.setattr(
        vs_module.psutil,
        "virtual_memory",
        lambda: SimpleNamespace(available=8 * 1024 * 1024 * 1024, percent=25.0),
    )

    mem_mb = store._get_cached_memory_info()
    assert mem_mb == pytest.approx(200.0)

    stats = store.get_collection_stats()
    assert stats["process_memory_mb"] == pytest.approx(200.0)

    # Force interval elapsed so _check_memory_pressure runs immediately.
    store._last_memory_check = 0.0
    assert store._check_memory_pressure() is True


# ---------------------------------------------------------------------------
# RAG P2: Reranker _effective_max_tokens widens for reasoning-by-default models
# ---------------------------------------------------------------------------


def _install_reranker_seam(monkeypatch: pytest.MonkeyPatch) -> List[dict]:
    sig = inspect.signature(real_chat_api_call)
    landings: List[dict] = []

    def fake_chat_api_call(*args, **kwargs):
        bound = sig.bind(*args, **kwargs)
        landings.append(dict(bound.arguments))
        return '{"score": 0.75}'

    monkeypatch.setattr(reranker_module, "chat_api_call", fake_chat_api_call)
    return landings


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("provider", "model"),
    [
        ("openai", "o3-mini"),
        ("openai", "gpt-5-mini"),
        ("deepseek", "deepseek-reasoner"),
        ("deepseek", "deepseek-v4-flash"),
        ("openrouter", "deepseek/deepseek-r1"),
        ("google", "gemini-2.5-flash"),
        ("anthropic", "claude-opus-5"),
        ("ollama", "qwq:32b"),
        ("moonshot", "kimi-k2-thinking"),
    ],
)
async def test_reranker_widens_max_tokens_for_reasoning_by_default_models(
    monkeypatch: pytest.MonkeyPatch, provider: str, model: str
):
    """Reasoning-by-default models get at least REASONING_TOKEN_FLOOR even with include_reasoning=False."""
    reranker = PointwiseReranker(
        RerankingConfig(
            model_provider=provider,
            model_name=model,
            include_reasoning=False,
            max_tokens=100,
            cache_results=False,
        )
    )
    landings = _install_reranker_seam(monkeypatch)
    sample = [
        SearchResult(
            id="doc-1",
            score=0.8,
            document="test passage",
            metadata={"doc_title": "doc-1", "source_type": "media"},
        )
    ]

    await reranker.rerank("test query", sample)

    assert landings, "reranker should have invoked chat_api_call"
    assert landings[0]["max_tokens"] >= REASONING_TOKEN_FLOOR


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("provider", "model"),
    [
        ("openai", "gpt-4o-mini"),
        ("openai", "gpt-3.5-turbo"),
        ("deepseek", "deepseek-chat"),
        ("anthropic", "claude-opus-4-7"),
    ],
)
async def test_reranker_keeps_small_budget_for_non_reasoning_models(
    monkeypatch: pytest.MonkeyPatch, provider: str, model: str
):
    """Non-reasoning models with include_reasoning=False keep their configured max_tokens."""
    reranker = PointwiseReranker(
        RerankingConfig(
            model_provider=provider,
            model_name=model,
            include_reasoning=False,
            max_tokens=100,
            cache_results=False,
        )
    )
    landings = _install_reranker_seam(monkeypatch)
    sample = [
        SearchResult(
            id="doc-1",
            score=0.8,
            document="test passage",
            metadata={"doc_title": "doc-1", "source_type": "media"},
        )
    ]

    await reranker.rerank("test query", sample)

    assert landings[0]["max_tokens"] == 100
