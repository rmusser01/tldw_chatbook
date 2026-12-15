"""An old semantic result or FTS database must respect the restored Notes owner's deletion fence."""

from contextlib import closing
import sqlite3
from unittest.mock import AsyncMock

import pytest

from Tests.RAG_Search.test_keyword_leg_chacha import _make_service
from Tests.Sync_Interop.test_notes_purge_store import attached, barrier
from Tests.Sync_Interop.test_notes_publication import Transport
from Tests.Sync_Interop.test_notes_replica_repository import envelope, replica
from tldw_chatbook.DB.ChaChaNotes_DB import CharactersRAGDB
from tldw_chatbook.RAG_Search.simplified.vector_store import SearchResult

pytestmark = pytest.mark.bootstrap_profile


@pytest.mark.asyncio
async def test_cached_results_and_readonly_fts_respect_the_same_terminal_note(
    tmp_path, monkeypatch
):
    path = tmp_path / "notes.db"
    db = CharactersRAGDB(path, client_id="a")
    try:
        _, store = attached(db, Transport())
        event = envelope()
        assert replica(db).apply_note_envelope(event)["status"] == "applied"
        original = db.get_note_by_id("note-1")["content"]
        db.add_note("Independent", "keep", note_id="keep")
        with closing(sqlite3.connect(tmp_path / "old.db")) as backup:
            db.get_connection().backup(backup)
        store.apply_barrier(barrier())
        rag = _make_service(chachanotes_db_path=str(path))
        stale = SearchResult(
            "note_note-1", 1, original, {"source_type": "note", "source_id": "note-1"}
        )
        keep = SearchResult(
            "note_keep", 0.9, "keep", {"source_type": "note", "doc_id": "note_keep"}
        )
        media = SearchResult(
            "media_note-1",
            0.8,
            "other owner",
            {"source_type": "media", "source_id": "note-1"},
        )
        candidates = [stale, keep, media]
        cache = AsyncMock(return_value=(candidates, original))
        monkeypatch.setattr(rag.cache, "get_async", cache)
        assert await rag.search("cached search") == [keep, media]
        with (
            closing(sqlite3.connect(tmp_path / "old.db")) as before,
            closing(sqlite3.connect(path)) as target,
        ):
            before.backup(target)
        assert await rag.search("cached search") == [media]
        assert rag._chacha_fts_rows(path, "Independent", 8)["note"] == []
        cache.return_value = None
        monkeypatch.setattr(
            rag, "_semantic_search_scoped", AsyncMock(return_value=candidates)
        )
        cache_write = AsyncMock()
        monkeypatch.setattr(rag.cache, "put_async", cache_write)
        assert await rag.search("fresh search") == [media]
        cache_write.assert_not_awaited()
    finally:
        db.close_connection()
