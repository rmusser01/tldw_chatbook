"""
Tests for ingestion-time RAG indexing (task-247).

Covers:
- The media post-ingest hook seam on MediaDatabase.add_media_with_keywords
  (fires post-commit, never breaks ingestion, unregisterable).
- The deps/config availability gate: with embeddings deps missing no indexing
  is attempted and ingestion is unaffected (AC #5).
- Document builders producing the metadata contract consumed by
  library_local_rag_search_service._semantic_row (source_id / chunk_id /
  title / source_type).
- The IngestionIndexer background worker: indexes, skips unchanged items,
  re-indexes updated items (deleting stale chunks first), and survives +
  reports indexing failures (AC #1, #4).
- End-to-end: ingest a document with distinctive content -> background worker
  indexes it -> semantic search returns it (AC #2), using the deterministic
  mock embedding backend; a chromadb-gated variant proves the persistent
  round-trip.
- Bulk backfill of pre-existing media/notes/conversations, incremental on the
  second run (AC #3).

Real SQLite tmp-file databases are used throughout (in-memory media DBs are
thread-local and invisible to the worker thread by design).
"""

import asyncio
import sqlite3
import threading
import time
from datetime import datetime, timedelta, timezone
from itertools import islice

import pytest

from tldw_chatbook.DB import Client_Media_DB_v2 as media_db_module
from tldw_chatbook.DB.Client_Media_DB_v2 import MediaDatabase
from tldw_chatbook.DB.RAG_Indexing_DB import RAGIndexingDB
from tldw_chatbook.Local_Ingestion.local_file_ingestion import persist_parsed_media
from tldw_chatbook.RAG_Search import ingestion_indexing
from tldw_chatbook.RAG_Search.ingestion_indexing import (
    IndexEntry,
    IndexRemoval,
    IngestionIndexer,
    backfill_semantic_index,
    conversation_document,
    index_entries,
    install_media_ingest_hook,
    media_document,
    media_index_entry,
    note_document,
    semantic_indexing_available,
    uninstall_media_ingest_hook,
)
from tldw_chatbook.RAG_Search.simplified.data_models import IndexingResult
from tldw_chatbook.Utils.optional_deps import embeddings_rag_deps_installed


DISTINCTIVE_CONTENT = (
    "The zanzibar quokka manifesto describes how quokkas organise snorkeling "
    "expeditions near flamingo lagoons. Zanzibar quokka snorkeling requires "
    "specialised flamingo-approved equipment and a manifesto committee."
)

DECOY_CONTENT = (
    "Corporate tax law amendments for fiscal year filings involve depreciation "
    "schedules, withholding obligations and statutory audit deadlines."
)


# === Fixtures ===


@pytest.fixture
def media_db(tmp_path):
    db = MediaDatabase(tmp_path / "media.db", client_id="test-ingest")
    yield db
    try:
        db.close_connection()
    except Exception:
        pass


@pytest.fixture
def indexing_db(tmp_path):
    return RAGIndexingDB(tmp_path / "rag_indexing.db")


@pytest.fixture(autouse=True)
def _clean_hook_registry():
    """Ensure no post-ingest callbacks or hook installs leak between tests."""
    yield
    uninstall_media_ingest_hook()
    media_db_module._MEDIA_POST_INGEST_CALLBACKS.clear()
    media_db_module._MEDIA_POST_DELETE_CALLBACKS.clear()


def _add_media(
    db,
    *,
    title="Doc",
    content="hello world content",
    media_type="document",
    overwrite=True,
    url=None,
):
    return db.add_media_with_keywords(
        url=url,
        title=title,
        media_type=media_type,
        content=content,
        keywords=["test"],
        overwrite=overwrite,
    )


def _parsed_media_payload(*, content: str, url: str) -> dict[str, object]:
    """Return the minimum real parse payload accepted by the persistence seam."""
    return {
        "file_type": "plaintext",
        "title": "Suppression fixture",
        "media_type": "plaintext",
        "content": content,
        "keywords": [],
        "url": url,
        "analysis_content": None,
        "author": None,
        "chunks": None,
        "chunk_options": None,
    }


class FakeVectorStore:
    def __init__(self):
        self.deleted = []

    def delete_document(self, doc_id):
        self.deleted.append(doc_id)


class FakeSearchCache:
    def __init__(self):
        self.clear_count = 0

    def clear(self):
        self.clear_count += 1


class FakeRAGService:
    """Minimal stand-in exposing the real batch indexing API."""

    def __init__(self):
        self.vector_store = FakeVectorStore()
        self.cache = FakeSearchCache()
        self.indexed_docs = []
        self.fail = False
        # TASK-38591: when set, results mimic a PARTIAL store -- success=True
        # with a non-None error (some chunks failed embedding generation),
        # exactly what indexing_helpers._record_success produces.
        self.partial = False
        self.close_calls = 0

    def close(self):
        """task-640 item 2: mirrors EnhancedRAGServiceV2's real close(), so
        tests can assert get_shared_rag_service() releases a build it
        discards due to a construction race."""
        self.close_calls += 1

    async def index_batch_optimized(self, documents, show_progress=True, batch_size=32):
        if self.fail:
            raise RuntimeError("boom: embedding backend exploded")
        self.indexed_docs.extend(documents)
        return [
            IndexingResult(
                doc_id=d["id"],
                chunks_created=2,
                time_taken=0.0,
                success=True,
                error=(
                    "2 chunks failed embedding generation"
                    if self.partial
                    else None
                ),
            )
            for d in documents
        ]

    async def search(self, *args, **kwargs):
        """Search seam: the shared-service resolver only accepts runtimes
        with a callable ``search`` (task-250 availability validation)."""
        return []


@pytest.fixture
def fake_service():
    return FakeRAGService()


@pytest.fixture
def indexer(fake_service, indexing_db):
    idx = IngestionIndexer(rag_service=fake_service, indexing_db=indexing_db)
    yield idx
    idx.stop()


def _entry(
    item_id="1",
    *,
    content=DISTINCTIVE_CONTENT,
    title="Quokka Manifesto",
    last_modified=None,
    item_type="media",
):
    last_modified = last_modified or datetime.now(timezone.utc)
    return IndexEntry(
        item_id=str(item_id),
        item_type=item_type,
        last_modified=last_modified,
        document={
            "id": f"{item_type}_{item_id}",
            "content": content,
            "title": title,
            "metadata": {
                "source_id": str(item_id),
                "title": title,
                "source_type": item_type,
            },
        },
    )


# === Post-ingest hook seam (DB layer) ===


@pytest.mark.unit
class TestMediaPostIngestHook:
    def test_callback_fires_post_commit_for_new_media(self, media_db):
        seen = []

        def callback(db, media_id, media_uuid):
            # The committed row must be visible from within the callback.
            row = db.get_media_by_id(media_id)
            seen.append((media_id, media_uuid, row["content"] if row else None))

        media_db_module.register_media_post_ingest_callback(callback)
        try:
            media_id, media_uuid, _msg = _add_media(
                media_db, content="post commit visible"
            )
        finally:
            media_db_module.unregister_media_post_ingest_callback(callback)

        assert media_id is not None
        assert seen == [(media_id, media_uuid, "post commit visible")]

    def test_no_callback_for_duplicate_without_overwrite(self, media_db):
        calls = []
        _add_media(media_db, content="dup content", overwrite=False)

        media_db_module.register_media_post_ingest_callback(
            lambda db, mid, muuid: calls.append(mid)
        )
        try:
            media_id, _, message = _add_media(
                media_db, content="dup content", overwrite=False
            )
        finally:
            media_db_module._MEDIA_POST_INGEST_CALLBACKS.clear()

        assert media_id is None
        assert "already exists" in message
        assert calls == []

    def test_callback_exception_does_not_break_ingestion(self, media_db):
        def bad_callback(db, media_id, media_uuid):
            raise RuntimeError("hook exploded")

        media_db_module.register_media_post_ingest_callback(bad_callback)
        try:
            media_id, _, _ = _add_media(media_db, content="survives hook errors")
        finally:
            media_db_module._MEDIA_POST_INGEST_CALLBACKS.clear()

        assert media_id is not None
        assert media_db.get_media_by_id(media_id) is not None

    def test_unregister_stops_callbacks(self, media_db):
        calls = []

        def cb(db, mid, muuid):
            return calls.append(mid)

        media_db_module.register_media_post_ingest_callback(cb)
        media_db_module.unregister_media_post_ingest_callback(cb)

        _add_media(media_db, content="nobody listening")
        assert calls == []

    def test_callback_fires_for_content_update(self, media_db):
        calls = []
        media_id, _, _ = _add_media(
            media_db, content="version one", url="https://example.com/x"
        )

        media_db_module.register_media_post_ingest_callback(
            lambda db, mid, muuid: calls.append(mid)
        )
        try:
            updated_id, _, _ = _add_media(
                media_db,
                content="version two",
                url="https://example.com/x",
                overwrite=True,
            )
        finally:
            media_db_module._MEDIA_POST_INGEST_CALLBACKS.clear()

        assert updated_id == media_id
        assert calls == [media_id]

    def test_delete_callback_observes_committed_source_state(self, media_db):
        seen = []
        media_id, media_uuid, _ = _add_media(
            media_db, content="delete callback ordering"
        )

        def callback(db, deleted_id, deleted_uuid):
            row = db.get_media_by_id(deleted_id, include_deleted=True)
            seen.append((deleted_id, deleted_uuid, row["deleted"]))

        media_db_module.register_media_post_delete_callback(callback)
        try:
            assert media_db.soft_delete_media(media_id)
        finally:
            media_db_module.unregister_media_post_delete_callback(callback)

        assert seen == [(media_id, media_uuid, 1)]

    def test_delete_callback_failure_does_not_roll_back_source(self, media_db):
        media_id, _, _ = _add_media(media_db, content="delete survives observer")

        def bad_callback(db, deleted_id, deleted_uuid):
            raise RuntimeError("delete observer exploded")

        media_db_module.register_media_post_delete_callback(bad_callback)
        try:
            assert media_db.soft_delete_media(media_id)
        finally:
            media_db_module.unregister_media_post_delete_callback(bad_callback)

        row = media_db.get_media_by_id(media_id, include_deleted=True)
        assert row["deleted"] == 1

    def test_hard_delete_callback_fires_after_source_is_gone(self, media_db):
        seen = []
        media_id, media_uuid, _ = _add_media(
            media_db, content="hard delete callback ordering"
        )
        assert media_db.soft_delete_media(media_id)

        def callback(db, deleted_id, deleted_uuid):
            row = db.get_media_by_id(deleted_id, include_deleted=True)
            seen.append((deleted_id, deleted_uuid, row))

        media_db_module.register_media_post_delete_callback(callback)
        try:
            assert media_db.hard_delete_old_media(days_old=-1) == 1
        finally:
            media_db_module.unregister_media_post_delete_callback(callback)

        assert seen == [(media_id, media_uuid, None)]


@pytest.mark.unit
class TestPerIngestIndexingSuppression:
    @staticmethod
    def _install_capturing_hook(monkeypatch):
        submitted: list[IndexEntry] = []

        class CapturingIndexer:
            def submit(self, entry: IndexEntry) -> bool:
                submitted.append(entry)
                return True

        monkeypatch.setattr(
            ingestion_indexing, "semantic_indexing_available", lambda: True
        )
        monkeypatch.setattr(
            ingestion_indexing, "get_ingestion_indexer", CapturingIndexer
        )
        install_media_ingest_hook()
        return submitted

    def test_embeddings_disabled_suppresses_one_hook_but_persists_media(
        self, media_db, monkeypatch
    ):
        """Dropping the per-write guard must make this write enqueue again."""
        submitted = self._install_capturing_hook(monkeypatch)
        disabled_id, _, _ = persist_parsed_media(
            _parsed_media_payload(
                content="embeddings disabled source", url="file:///disabled.txt"
            ),
            media_db,
            generate_embeddings=False,
        )
        enabled_id, _, _ = persist_parsed_media(
            _parsed_media_payload(
                content="embeddings enabled source", url="file:///enabled.txt"
            ),
            media_db,
            generate_embeddings=True,
        )

        assert disabled_id is not None
        assert media_db.get_media_by_id(disabled_id) is not None
        assert enabled_id is not None
        assert [entry.item_id for entry in submitted] == [str(enabled_id)]

    def test_suppression_resets_after_an_exception(self, media_db, monkeypatch):
        """Removing the context-manager reset would keep later writes silent."""
        submitted = self._install_capturing_hook(monkeypatch)

        with pytest.raises(RuntimeError, match="expected persistence failure"):
            with ingestion_indexing.suppress_ingestion_indexing():
                raise RuntimeError("expected persistence failure")

        media_id, _, _ = _add_media(
            media_db,
            content="index after failed write",
            url="file:///after-error.txt",
        )

        assert media_id is not None
        assert [entry.item_id for entry in submitted] == [str(media_id)]

    def test_suppression_in_one_thread_does_not_suppress_another(
        self, media_db, monkeypatch
    ):
        """A thread-local guard must not silence a concurrent ingest."""
        submitted = self._install_capturing_hook(monkeypatch)
        worker_result: dict[str, object] = {}

        def _write_in_other_thread() -> None:
            try:
                worker_result["media_id"] = _add_media(
                    media_db,
                    content="other thread source",
                    url="file:///other-thread.txt",
                )[0]
            except Exception as exc:  # pragma: no cover - asserted below
                worker_result["error"] = exc

        with ingestion_indexing.suppress_ingestion_indexing():
            suppressed_id, _, _ = _add_media(
                media_db,
                content="suppressed thread source",
                url="file:///suppressed-thread.txt",
            )
            worker = threading.Thread(target=_write_in_other_thread)
            worker.start()
            worker.join(timeout=5)

        assert suppressed_id is not None
        assert not worker.is_alive()
        assert "error" not in worker_result
        assert worker_result["media_id"] is not None
        assert [entry.item_id for entry in submitted] == [
            str(worker_result["media_id"])
        ]


# === Availability gate (AC #5) ===


@pytest.mark.unit
class TestAvailabilityGate:
    def test_no_indexing_attempted_when_deps_missing(self, media_db, monkeypatch):
        monkeypatch.setattr(
            ingestion_indexing, "embeddings_rag_deps_installed", lambda: False
        )

        def _fail_if_touched():
            raise AssertionError("indexer must not be touched when deps are missing")

        monkeypatch.setattr(
            ingestion_indexing, "get_ingestion_indexer", _fail_if_touched
        )

        install_media_ingest_hook()
        media_id, _, _ = _add_media(media_db, content="no deps, still ingests fine")

        assert media_id is not None
        assert media_db.get_media_by_id(media_id) is not None

        assert media_db.soft_delete_media(media_id)

    def test_semantic_indexing_available_false_when_deps_missing(self, monkeypatch):
        monkeypatch.setattr(
            ingestion_indexing, "embeddings_rag_deps_installed", lambda: False
        )
        assert semantic_indexing_available() is False

    def test_config_kill_switch_disables_indexing(self, media_db, monkeypatch):
        monkeypatch.setattr(
            ingestion_indexing, "embeddings_rag_deps_installed", lambda: True
        )
        monkeypatch.setattr(
            ingestion_indexing,
            "get_cli_setting",
            lambda section, key, default=None: (
                {"indexing": {"enabled": False}}
                if (section, key) == ("AppRAGSearchConfig", "rag")
                else default
            ),
        )

        def _fail_if_touched():
            raise AssertionError("indexer must not be touched when disabled by config")

        monkeypatch.setattr(
            ingestion_indexing, "get_ingestion_indexer", _fail_if_touched
        )

        install_media_ingest_hook()
        media_id, _, _ = _add_media(media_db, content="disabled by config")
        assert media_id is not None

    def test_install_hook_is_idempotent(self, media_db, monkeypatch):
        submitted = []

        class OneShotIndexer:
            def submit(self, entry):
                submitted.append(entry)
                return True

        monkeypatch.setattr(
            ingestion_indexing, "get_ingestion_indexer", lambda: OneShotIndexer()
        )
        monkeypatch.setattr(
            ingestion_indexing, "embeddings_rag_deps_installed", lambda: True
        )

        install_media_ingest_hook()
        install_media_ingest_hook()
        _add_media(media_db, content="only one submission expected")

        assert len(submitted) == 1


# === Document builders (metadata contract for _semantic_row) ===


@pytest.mark.unit
class TestDocumentBuilders:
    def test_media_document_contract(self):
        media = {
            "id": 42,
            "uuid": "abc-123",
            "title": "Quokka Manifesto",
            "type": "document",
            "content": DISTINCTIVE_CONTENT,
            "last_modified": "2026-07-16T10:00:00.000Z",
        }
        doc = media_document(media)
        assert doc["id"] == "media_42"
        assert doc["content"] == DISTINCTIVE_CONTENT
        assert doc["title"] == "Quokka Manifesto"
        meta = doc["metadata"]
        assert meta["source_id"] == "42"
        assert meta["title"] == "Quokka Manifesto"
        assert meta["source_type"] == "media"

    def test_media_document_returns_none_without_content(self):
        assert media_document({"id": 1, "title": "empty", "content": ""}) is None
        assert media_document({"id": 1, "title": "none"}) is None

    def test_media_index_entry_parses_timestamp(self):
        media = {
            "id": 7,
            "title": "T",
            "content": "some content",
            "last_modified": "2026-07-16T10:00:00.123Z",
        }
        entry = media_index_entry(media)
        assert entry.item_id == "7"
        assert entry.item_type == "media"
        assert entry.last_modified.tzinfo is not None

    def test_note_document_contract(self):
        note = {
            "id": "note-uuid-1",
            "title": "My Note",
            "content": "note body",
            "last_modified": "2026-07-16T10:00:00Z",
        }
        doc = note_document(note)
        assert doc["id"] == "note_note-uuid-1"
        assert doc["metadata"]["source_type"] == "note"
        assert doc["metadata"]["source_id"] == "note-uuid-1"
        assert doc["metadata"]["title"] == "My Note"

    def test_conversation_document_contract(self):
        conv = {
            "id": "conv-1",
            "title": "Chat about quokkas",
            "last_modified": "2026-07-16T10:00:00Z",
        }
        messages = [
            {"sender": "user", "content": "Tell me about quokkas"},
            {"sender": "assistant", "content": "Quokkas are marsupials."},
        ]
        doc = conversation_document(conv, messages)
        assert doc["id"] == "conversation_conv-1"
        assert doc["metadata"]["source_type"] == "conversation"
        assert doc["metadata"]["source_id"] == "conv-1"
        assert "Tell me about quokkas" in doc["content"]
        assert "Quokkas are marsupials." in doc["content"]

    def test_conversation_document_none_without_messages(self):
        assert conversation_document({"id": "conv-2", "title": "empty"}, []) is None


# === Background worker (AC #1, #4) ===


@pytest.mark.unit
class TestIngestionIndexer:
    def test_committed_media_queue_does_not_retain_backlogged_bodies(
        self, media_db, indexer, fake_service, monkeypatch
    ):
        entered, release = threading.Event(), threading.Event()
        original = fake_service.index_batch_optimized

        async def hold_first(documents, **kwargs):
            if not entered.is_set():
                entered.set()
                assert release.wait(15)
            return await original(documents, **kwargs)

        monkeypatch.setattr(fake_service, "index_batch_optimized", hold_first)
        monkeypatch.setattr(ingestion_indexing, "semantic_indexing_available", lambda: True)
        monkeypatch.setattr(ingestion_indexing, "get_ingestion_indexer", lambda: indexer)
        install_media_ingest_hook()
        try:
            _add_media(media_db, url="fixture:blocker")
            assert entered.wait(10)
            retained_bytes = []
            for n in range(16):
                _add_media(media_db, url=f"fixture:item-{n}", content=f"{n} " + "T" * 65536)
                if n in (3, 15):
                    with indexer._queue.mutex:
                        retained_bytes.append(sum(
                            len(getattr(work.entry, "document", {}).get("content", ""))
                            for work in indexer._queue.queue
                        ))
            assert retained_bytes == [0, 0]
        finally:
            release.set()
        assert indexer.wait_until_idle(15)
        assert indexer.stats()["indexed"] == 17

    def test_duplicate_revisions_keep_newest_timestamp_and_retry_partial_writes(
        self, indexing_db, fake_service
    ):
        older = _entry("revision", last_modified=datetime.now(timezone.utc))
        newer = _entry("revision", last_modified=older.last_modified + timedelta(seconds=1))
        older.document["content"] = "superseded"
        newer.document["content"] = "latest"
        fake_service.partial = True
        result = asyncio.run(index_entries(fake_service, indexing_db, [newer, older]))
        assert [d["content"] for d in fake_service.indexed_docs] == ["latest"]
        assert result["failed"] == 1
        assert indexing_db.get_indexed_item_info("revision", "media") is None
        fake_service.partial = False
        result = asyncio.run(index_entries(fake_service, indexing_db, [older, newer]))
        assert result["indexed"] == 1
        assert not indexing_db.needs_reindexing("revision", "media", newer.last_modified)

    def test_submit_indexes_and_marks_item(self, indexer, fake_service, indexing_db):
        entry = _entry("11")
        assert indexer.submit(entry) is True
        assert indexer.wait_until_idle(timeout=10)

        assert [d["id"] for d in fake_service.indexed_docs] == ["media_11"]
        info = indexing_db.get_indexed_item_info("11", "media")
        assert info is not None
        assert info["chunk_count"] == 2
        stats = indexer.stats()
        assert stats["indexed"] == 1
        assert stats["failed"] == 0

    def test_unchanged_item_is_skipped(self, indexer, fake_service, indexing_db):
        ts = datetime.now(timezone.utc)
        indexing_db.mark_item_indexed("22", "media", last_modified=ts, chunk_count=2)

        indexer.submit(_entry("22", last_modified=ts))
        assert indexer.wait_until_idle(timeout=10)

        assert fake_service.indexed_docs == []
        assert indexer.stats()["skipped"] == 1

    def test_updated_item_is_reindexed_with_stale_chunk_delete(
        self, indexer, fake_service, indexing_db
    ):
        old = datetime.now(timezone.utc) - timedelta(hours=1)
        indexing_db.mark_item_indexed("33", "media", last_modified=old, chunk_count=2)

        indexer.submit(_entry("33", last_modified=datetime.now(timezone.utc)))
        assert indexer.wait_until_idle(timeout=10)

        assert [d["id"] for d in fake_service.indexed_docs] == ["media_33"]
        assert "media_33" in fake_service.vector_store.deleted

    def test_failure_is_recorded_and_worker_survives(
        self, indexer, fake_service, indexing_db
    ):
        failures = []
        indexer.set_failure_notifier(lambda msg: failures.append(msg))

        fake_service.fail = True
        indexer.submit(_entry("44"))
        assert indexer.wait_until_idle(timeout=10)

        stats = indexer.stats()
        assert stats["failed"] == 1
        assert "boom" in (stats["last_error"] or "")
        assert failures, "failure notifier should have been invoked"
        assert indexing_db.get_indexed_item_info("44", "media") is None

        # Worker must still be alive and able to process new work (AC #4).
        fake_service.fail = False
        indexer.submit(_entry("45"))
        assert indexer.wait_until_idle(timeout=10)
        assert indexer.stats()["indexed"] == 1
        assert indexing_db.get_indexed_item_info("45", "media") is not None

    def test_partial_chunk_loss_is_surfaced_and_left_for_retry(
        self, indexer, fake_service, indexing_db
    ):
        """TASK-38591(b): success=True + error is a partial store; the item
        must NOT be recorded as fully indexed (that would skip it forever)
        and the loss must surface in the summary the daemon reports."""
        fake_service.partial = True
        entry = _entry("77")
        summary = asyncio.run(index_entries(fake_service, indexing_db, [entry]))

        assert fake_service.indexed_docs, "the document WAS submitted for indexing"
        assert summary["indexed"] == 0
        assert summary["failed"] == 1
        assert any("partial chunk loss" in message for message in summary["errors"])
        # No indexing-state row: the item re-indexes on the next pass.
        assert indexing_db.get_indexed_item_info("77", "media") is None

    def test_partial_item_is_retried_until_it_fully_succeeds(
        self, indexer, fake_service, indexing_db
    ):
        """The unchanged-timestamp retry: a partially-stored item is
        re-indexed (same last_modified) until a pass fully succeeds, after
        which the normal skip semantics resume."""
        entry = _entry("78", last_modified=datetime.now(timezone.utc))

        fake_service.partial = True
        asyncio.run(index_entries(fake_service, indexing_db, [entry]))
        assert len(fake_service.indexed_docs) == 1
        # Same last_modified, NOT skipped -- retry, not full success.
        asyncio.run(index_entries(fake_service, indexing_db, [entry]))
        assert len(fake_service.indexed_docs) == 2

        fake_service.partial = False
        summary = asyncio.run(index_entries(fake_service, indexing_db, [entry]))
        assert summary["indexed"] == 1
        assert indexing_db.get_indexed_item_info("78", "media") is not None
        # Fully indexed now: an unchanged rerun skips.
        summary = asyncio.run(index_entries(fake_service, indexing_db, [entry]))
        assert summary["skipped"] == 1
        assert len(fake_service.indexed_docs) == 3

    def test_partial_update_of_previously_indexed_item_keeps_old_timestamp(
        self, fake_service, indexing_db
    ):
        """A partial re-index of an item recorded at an older timestamp
        leaves that OLD row in place (so the newer last_modified still
        compares as un-indexed), rather than pinning the new one."""
        old = datetime.now(timezone.utc) - timedelta(hours=1)
        indexing_db.mark_item_indexed("79", "media", last_modified=old, chunk_count=2)

        fake_service.partial = True
        entry = _entry("79", last_modified=datetime.now(timezone.utc))
        summary = asyncio.run(index_entries(fake_service, indexing_db, [entry]))
        assert summary["failed"] == 1

        info = indexing_db.get_indexed_item_info("79", "media")
        assert info is not None
        recorded = datetime.fromisoformat(str(info["last_modified"]))
        assert recorded == old, "partial store must not advance the timestamp"

    def test_submit_does_not_block_caller(self, indexing_db):
        release = threading.Event()

        class SlowService(FakeRAGService):
            async def index_batch_optimized(
                self, documents, show_progress=True, batch_size=32
            ):
                await asyncio.to_thread(release.wait, 10)
                return await super().index_batch_optimized(
                    documents, show_progress, batch_size
                )

        slow = SlowService()
        idx = IngestionIndexer(rag_service=slow, indexing_db=indexing_db)
        try:
            start = time.monotonic()
            idx.submit(_entry("55"))
            elapsed = time.monotonic() - start
            assert elapsed < 1.0, "submit must not wait for indexing to complete"
            release.set()
            assert idx.wait_until_idle(timeout=10)
        finally:
            release.set()
            idx.stop()

    def test_removal_deletes_vector_document_then_tracking_state(
        self, indexer, fake_service, indexing_db
    ):
        entry = _entry("57")
        assert indexer.submit(entry)
        assert indexer.wait_until_idle(timeout=10)
        assert indexing_db.get_indexed_item_info("57", "media") is not None

        assert indexer.submit_removal(
            IndexRemoval(
                item_id="57",
                item_type="media",
                document_id="media_57",
            )
        )
        assert indexer.wait_until_idle(timeout=10)

        assert fake_service.vector_store.deleted[-1] == "media_57"
        assert fake_service.cache.clear_count == 2
        assert indexing_db.get_indexed_item_info("57", "media") is None
        assert indexer.stats()["removed"] == 1

    def test_failed_vector_removal_retains_tracking_for_reconciliation(
        self, indexing_db
    ):
        class FailingVectorStore:
            def delete_document(self, doc_id):
                raise RuntimeError("vector store unavailable")

        service = FakeRAGService()
        service.vector_store = FailingVectorStore()
        indexing_db.mark_item_indexed(
            "58", "media", datetime.now(timezone.utc), chunk_count=2
        )
        idx = IngestionIndexer(rag_service=service, indexing_db=indexing_db)
        try:
            assert idx.submit_removal(IndexRemoval("58", "media", "media_58"))
            assert idx.wait_until_idle(timeout=10)
            assert indexing_db.get_indexed_item_info("58", "media") is not None
            assert idx.stats()["failed"] == 1
        finally:
            idx.stop()


# === End-to-end: ingest -> worker -> semantic search (AC #1, #2) ===


def _make_real_service(store_type="memory", persist_dir=None):
    from tldw_chatbook.RAG_Search.simplified.config import RAGConfig
    from tldw_chatbook.RAG_Search.simplified.rag_service import RAGService

    cfg = RAGConfig()
    cfg.embedding.model = "mock"  # deterministic bag-of-words backend, offline
    cfg.embedding.device = "cpu"
    cfg.vector_store.type = store_type
    cfg.vector_store.persist_directory = persist_dir
    cfg.chunking.chunk_size = 60
    cfg.chunking.chunk_overlap = 10
    cfg.search.enable_cache = False
    return RAGService(cfg)


@pytest.mark.integration
@pytest.mark.bootstrap_profile
@pytest.mark.skipif(
    not embeddings_rag_deps_installed(), reason="embeddings_rag deps not installed"
)
class TestEndToEndSemanticSearch:
    def _ingest_and_search(self, media_db, tmp_path, monkeypatch, service):
        indexer = IngestionIndexer(
            rag_service=service,
            indexing_db=RAGIndexingDB(tmp_path / "rag_indexing.db"),
        )
        monkeypatch.setattr(
            ingestion_indexing, "get_ingestion_indexer", lambda: indexer
        )
        install_media_ingest_hook()
        try:
            _add_media(media_db, title="Tax Law Digest", content=DECOY_CONTENT)
            media_id, _, _ = _add_media(
                media_db, title="Quokka Manifesto", content=DISTINCTIVE_CONTENT
            )
            assert media_id is not None
            assert indexer.wait_until_idle(timeout=60), (
                "background indexing did not finish"
            )
            assert indexer.stats()["failed"] == 0, indexer.stats()["last_error"]

            results = asyncio.run(
                service.search(
                    "zanzibar quokka snorkeling manifesto",
                    top_k=3,
                    search_type="semantic",
                    include_citations=False,
                )
            )
            return media_id, results
        finally:
            uninstall_media_ingest_hook()
            indexer.stop()

    def test_queued_overwrites_leave_only_the_latest_persistent_chunks(
        self, media_db, indexing_db, tmp_path, monkeypatch
    ):
        pytest.importorskip("chromadb")
        service = _make_real_service("chroma", str(tmp_path / "chroma"))
        indexer = IngestionIndexer(rag_service=service, indexing_db=indexing_db)
        entered, release = threading.Event(), threading.Event()
        original = service.index_batch_optimized

        async def hold_first(documents, **kwargs):
            if not entered.is_set():
                entered.set()
                assert release.wait(15)
            return await original(documents, **kwargs)

        monkeypatch.setattr(service, "index_batch_optimized", hold_first)
        monkeypatch.setattr(ingestion_indexing, "get_ingestion_indexer", lambda: indexer)
        install_media_ingest_hook()
        try:
            _add_media(media_db, url="fixture:other")
            assert entered.wait(10)
            media_id, _, _ = _add_media(
                media_db, url="fixture:revision", content="previous cobalt details " * 90
            )
            overwritten_id, _, _ = _add_media(
                media_db, url="fixture:revision", content="current turquoise replacement"
            )
            assert overwritten_id == media_id
            removed_id, _, _ = _add_media(media_db, url="fixture:remove", content="removed document")
            restored_id, _, _ = _add_media(media_db, url="fixture:restore", content="restored document")
            assert media_db.soft_delete_media(removed_id)
            assert media_db.soft_delete_media(restored_id)
            assert media_db.undelete_media(restored_id)
            release.set()
            assert indexer.wait_until_idle(30)
            stored = service.vector_store.collection.get(
                where={"doc_id": f"media_{media_id}"}, include=["documents"]
            )["documents"]
            assert len(stored) == 1
            assert "turquoise" in stored[0] and "cobalt" not in stored[0]
            tracked = indexing_db.get_indexed_item_info(str(media_id), "media")
            assert tracked["chunk_count"] == len(stored)
            collection = service.vector_store.collection
            assert not collection.get(where={"doc_id": f"media_{removed_id}"})["ids"]
            assert collection.get(where={"doc_id": f"media_{restored_id}"})["ids"]
            assert indexing_db.get_indexed_item_info(str(removed_id), "media") is None
            assert indexer.stats()["failed"] == 0
        finally:
            release.set()
            indexer.stop()
            service.close()

    def test_semantic_search_returns_newly_ingested_document(
        self, media_db, tmp_path, monkeypatch
    ):
        service = _make_real_service("memory")
        media_id, results = self._ingest_and_search(
            media_db, tmp_path, monkeypatch, service
        )

        assert results, "semantic search returned nothing for distinctive content"
        top = results[0]
        assert top.metadata["source_id"] == str(media_id)
        assert top.metadata["source_type"] == "media"
        assert top.metadata["title"] == "Quokka Manifesto"
        assert top.metadata.get("chunk_id"), (
            "chunk_id must be present for _semantic_row"
        )

    def test_rag_services_keep_query_caches_isolated(self):
        first = _make_real_service("memory")
        second = _make_real_service("memory")

        assert first.cache is not second.cache
        assert first.cache.enabled is False
        assert second.cache.enabled is False

    def test_soft_delete_removes_semantic_result_and_undelete_restores_it(
        self, media_db, tmp_path, monkeypatch
    ):
        service = _make_real_service("memory")
        indexing_db = RAGIndexingDB(tmp_path / "rag-lifecycle.db")
        indexer = IngestionIndexer(
            rag_service=service,
            indexing_db=indexing_db,
        )
        monkeypatch.setattr(
            ingestion_indexing, "get_ingestion_indexer", lambda: indexer
        )
        install_media_ingest_hook()
        try:
            media_id, _, _ = _add_media(
                media_db,
                title="Quokka Manifesto",
                content=DISTINCTIVE_CONTENT,
            )
            assert indexer.wait_until_idle(timeout=60)

            assert media_db.soft_delete_media(media_id)
            assert indexer.wait_until_idle(timeout=60)
            deleted_results = asyncio.run(
                service.search(
                    "zanzibar quokka snorkeling manifesto",
                    top_k=3,
                    search_type="semantic",
                    include_citations=False,
                )
            )
            assert all(
                result.metadata.get("source_id") != str(media_id)
                for result in deleted_results
            )
            assert indexing_db.get_indexed_item_info(str(media_id), "media") is None

            assert media_db.undelete_media(media_id)
            assert indexer.wait_until_idle(timeout=60)
            restored_results = asyncio.run(
                service.search(
                    "zanzibar quokka snorkeling manifesto",
                    top_k=3,
                    search_type="semantic",
                    include_citations=False,
                )
            )
            assert any(
                result.metadata.get("source_id") == str(media_id)
                for result in restored_results
            )

            assert media_db.mark_as_trash(media_id)
            assert indexer.wait_until_idle(timeout=60)
            trashed_results = asyncio.run(
                service.search(
                    "zanzibar quokka snorkeling manifesto",
                    top_k=3,
                    search_type="semantic",
                    include_citations=False,
                )
            )
            assert all(
                result.metadata.get("source_id") != str(media_id)
                for result in trashed_results
            )

            assert media_db.restore_from_trash(media_id)
            assert indexer.wait_until_idle(timeout=60)
            untrashed_results = asyncio.run(
                service.search(
                    "zanzibar quokka snorkeling manifesto",
                    top_k=3,
                    search_type="semantic",
                    include_citations=False,
                )
            )
            assert any(
                result.metadata.get("source_id") == str(media_id)
                for result in untrashed_results
            )
        finally:
            uninstall_media_ingest_hook()
            indexer.stop()

    def test_v2_service_with_parallel_profile_indexes_and_searches(
        self, media_db, tmp_path, monkeypatch
    ):
        """Regression: EnhancedRAGServiceV2 with parallel processing enabled
        used to crash on index_batch_optimized (imports of nonexistent
        enhanced_indexing_helpers functions); it must now index via the base
        optimized path."""
        from tldw_chatbook.RAG_Search.simplified.config import RAGConfig
        from tldw_chatbook.RAG_Search.simplified.enhanced_rag_service_v2 import (
            EnhancedRAGServiceV2,
        )

        cfg = RAGConfig()
        cfg.embedding.model = "mock"
        cfg.embedding.device = "cpu"
        cfg.vector_store.type = "memory"
        cfg.vector_store.persist_directory = None
        cfg.chunking.chunk_size = 60
        cfg.chunking.chunk_overlap = 10
        cfg.search.enable_cache = False
        service = EnhancedRAGServiceV2(
            config=cfg,
            enable_parent_retrieval=False,
            enable_reranking=False,
            enable_parallel_processing=True,
        )
        media_id, results = self._ingest_and_search(
            media_db, tmp_path, monkeypatch, service
        )

        assert results
        assert results[0].metadata["source_id"] == str(media_id)

    def test_chroma_round_trip_persists_ingested_document(
        self, media_db, tmp_path, monkeypatch
    ):
        pytest.importorskip("chromadb")
        persist_dir = tmp_path / "chromadb"
        service = _make_real_service("chroma", persist_dir)
        media_id, results = self._ingest_and_search(
            media_db, tmp_path, monkeypatch, service
        )

        assert results
        assert results[0].metadata["source_id"] == str(media_id)

        # A fresh service over the same persist dir must still find it.
        service2 = _make_real_service("chroma", persist_dir)
        results2 = asyncio.run(
            service2.search(
                "zanzibar quokka snorkeling manifesto",
                top_k=3,
                search_type="semantic",
                include_citations=False,
            )
        )
        assert results2
        assert results2[0].metadata["source_id"] == str(media_id)


# === Backfill (AC #3) ===


@pytest.mark.integration
@pytest.mark.skipif(
    not embeddings_rag_deps_installed(), reason="embeddings_rag deps not installed"
)
class TestBackfill:
    @pytest.mark.bootstrap_profile
    def test_backfill_media_notes_conversations_and_incremental_rerun(
        self, media_db, tmp_path
    ):
        from tldw_chatbook.DB.ChaChaNotes_DB import CharactersRAGDB

        # Pre-existing content, ingested with no hook installed.
        m1, _, _ = _add_media(
            media_db, title="Quokka Manifesto", content=DISTINCTIVE_CONTENT
        )
        m2, _, _ = _add_media(media_db, title="Tax Law Digest", content=DECOY_CONTENT)
        assert m1 and m2

        cha_db = CharactersRAGDB(tmp_path / "cha.db", "test-backfill")
        note_id = cha_db.add_note(
            "Wombat Note",
            "Wombats dig unusually square burrows near eucalyptus groves.",
        )
        conv_id = cha_db.add_conversation({"title": "Chat about pelicans"})
        cha_db.add_message(
            {
                "conversation_id": conv_id,
                "sender": "user",
                "content": "Do pelicans migrate across hemispheres?",
            }
        )
        cha_db.add_message(
            {
                "conversation_id": conv_id,
                "sender": "assistant",
                "content": "Some pelican populations are migratory, yes.",
            }
        )

        service = _make_real_service("memory")
        indexing_db = RAGIndexingDB(tmp_path / "rag_indexing.db")

        summary = asyncio.run(
            backfill_semantic_index(
                media_db=media_db,
                chachanotes_db=cha_db,
                rag_service=service,
                indexing_db=indexing_db,
            )
        )
        assert summary["indexed"] == 4  # 2 media + 1 note + 1 conversation
        assert summary["failed"] == 0
        assert indexing_db.get_indexed_item_info(str(m1), "media") is not None
        assert indexing_db.get_indexed_item_info(note_id, "note") is not None
        assert indexing_db.get_indexed_item_info(conv_id, "conversation") is not None

        # Semantic search sees backfilled content from every source type.
        note_results = asyncio.run(
            service.search(
                "square wombat burrows",
                top_k=3,
                search_type="semantic",
                include_citations=False,
            )
        )
        assert note_results
        assert note_results[0].metadata["source_type"] == "note"

        conv_results = asyncio.run(
            service.search(
                "pelicans migrate hemispheres",
                top_k=3,
                search_type="semantic",
                include_citations=False,
            )
        )
        assert conv_results
        assert conv_results[0].metadata["source_type"] == "conversation"

        # Second run is incremental: nothing re-indexed.
        summary2 = asyncio.run(
            backfill_semantic_index(
                media_db=media_db,
                chachanotes_db=cha_db,
                rag_service=service,
                indexing_db=indexing_db,
            )
        )
        assert summary2["indexed"] == 0
        assert summary2["skipped"] == 4

    def test_backfill_unavailable_without_deps(self, media_db, tmp_path, monkeypatch):
        monkeypatch.setattr(
            ingestion_indexing, "embeddings_rag_deps_installed", lambda: False
        )
        summary = asyncio.run(backfill_semantic_index(media_db=media_db))
        assert summary["status"] == "unavailable"
        assert summary["indexed"] == 0

    def test_media_backfill_seeks_past_visited_rows_across_deletion(self, media_db):
        ids = [
            _add_media(media_db, title=f"Media {i}", content=f"Distinct text {i}")[0]
            for i in range(4)
        ]
        entries = ingestion_indexing._iter_media_entries(media_db, page_size=2)
        assert [next(entries).item_id, next(entries).item_id] == [
            str(i) for i in ids[:2]
        ]

        assert media_db.soft_delete_media(ids[0])
        assert [entry.item_id for entry in entries] == [str(i) for i in ids[2:]]

        statements = []
        conn = media_db.get_connection()
        conn.set_trace_callback(statements.append)
        try:
            assert ingestion_indexing._active_media_ids(media_db, page_size=2) == {
                str(i) for i in ids[1:]
            }
        finally:
            conn.set_trace_callback(None)
        scans = [sql for sql in statements if sql.startswith("SELECT id FROM Media")]
        assert len(scans) == 2 and all("OFFSET" not in sql for sql in scans)
        assert f"id > {ids[2]}" in scans[-1]

    def test_notes_backfill_seeks_across_date_ties_and_consumed_deletion(
        self, monkeypatch
    ):
        from tldw_chatbook.DB.ChaChaNotes_DB import CharactersRAGDB

        monkeypatch.setitem(
            sqlite3.converters,
            "DATETIME",
            lambda raw: datetime.fromisoformat(raw.decode()),
        )
        database = CharactersRAGDB(":memory:", "notes-backfill")
        try:
            with database.transaction() as connection:
                connection.executemany(
                    "INSERT INTO notes(id, title, content, last_modified, deleted) "
                    "VALUES (?, ?, ?, ?, ?)",
                    [
                        (
                            f"note-{i}",
                            f"Note {i}",
                            f"Body {i}" if i != 5 else "",
                            "2026-02-01" if i else "2026-01-01",
                            int(i == 2),
                        )
                        for i in range(7)
                    ],
                )
            traced = []
            database.get_connection().set_trace_callback(traced.append)
            entries = ingestion_indexing._iter_note_entries(database, page_size=2)
            assert next(entries).item_id == "note-6"
            with database.transaction() as connection:
                connection.execute("UPDATE notes SET deleted = 1 WHERE id = 'note-6'")
            assert [entry.item_id for entry in islice(entries, 5)] == [
                "note-4",
                "note-3",
                "note-1",
                "note-0",
            ]
            pages = [
                sql
                for sql in traced
                if sql.startswith("SELECT ") and "FROM notes WHERE deleted = 0" in sql
            ]
            assert len(pages) == 4
            assert all("OFFSET" not in sql for sql in pages)
            assert "last_modified = " in pages[1] and "rowid < " in pages[1]
            assert "last_modified < " in pages[1]
        finally:
            database.close()

    def test_backfill_reconciles_tracked_media_deleted_while_hook_was_absent(
        self, media_db, tmp_path
    ):
        media_id, _, _ = _add_media(
            media_db,
            title="Orphaned projection",
            content=DISTINCTIVE_CONTENT,
        )
        service = FakeRAGService()
        indexing_db = RAGIndexingDB(tmp_path / "rag-reconcile.db")
        first = asyncio.run(
            ingestion_indexing.index_entries(
                service,
                indexing_db,
                [_entry(str(media_id))],
            )
        )
        assert first["indexed"] == 1
        assert media_db.soft_delete_media(media_id)

        summary = asyncio.run(
            backfill_semantic_index(
                media_db=media_db,
                rag_service=service,
                indexing_db=indexing_db,
                item_types=("media",),
            )
        )

        assert summary["removed"] == 1
        assert service.vector_store.deleted[-1] == f"media_{media_id}"
        assert indexing_db.get_indexed_item_info(str(media_id), "media") is None


# === Shared service wiring ===


@pytest.mark.unit
class TestSharedRagService:
    def test_set_and_reset_shared_service(self):
        fake = FakeRAGService()
        ingestion_indexing.set_shared_rag_service(fake)
        try:
            assert ingestion_indexing.get_shared_rag_service() is fake
        finally:
            ingestion_indexing.reset_shared_rag_service()

    def test_peek_shared_service_never_creates(self):
        """peek returns the existing service or None; it must not construct one (task-251)."""
        ingestion_indexing.reset_shared_rag_service()
        assert ingestion_indexing.peek_shared_rag_service() is None

        fake = FakeRAGService()
        ingestion_indexing.set_shared_rag_service(fake)
        try:
            assert ingestion_indexing.peek_shared_rag_service() is fake
        finally:
            ingestion_indexing.reset_shared_rag_service()
        assert ingestion_indexing.peek_shared_rag_service() is None

    def test_chat_rag_events_uses_shared_service(self, monkeypatch):
        from types import SimpleNamespace

        from tldw_chatbook.Event_Handlers.Chat_Events.chat_rag_events import (
            get_or_initialize_rag_service,
        )
        from tldw_chatbook.RAG_Search import semantic_availability

        monkeypatch.setattr(
            semantic_availability, "embeddings_rag_deps_installed", lambda: True
        )
        fake = FakeRAGService()
        ingestion_indexing.set_shared_rag_service(fake)
        try:
            app = SimpleNamespace(_rag_service=None, config=None)
            service = asyncio.run(get_or_initialize_rag_service(app))
            assert service is fake
            assert app._rag_service is fake
        finally:
            ingestion_indexing.reset_shared_rag_service()


@pytest.mark.unit
class TestSharedRagServiceLockDeadlock:
    """task-641: get_shared_rag_service() must never hold
    ``_shared_service_lock`` across the blocking ``create_rag_service()``
    call (which can trigger real network I/O, e.g. a HuggingFace model
    download) -- otherwise any concurrent lock-taking caller
    (``reset_shared_rag_service`` / ``set_shared_rag_service``, both
    reachable from the main/UI thread via
    ``active_config.set_active_profile`` and the Settings-screen
    save/Backfill/Clone paths) blocks for the full duration of the stalled
    construction, which is exactly the 6+ minute total-app-freeze the UAT
    ``sample(1)`` stack capture showed (main thread parked in
    ``PyThread_acquire_lock_timed`` while a worker thread sat in a raw
    ``select()`` on a stalled socket).
    """

    _THREAD_SCHEDULING_TIMEOUT_SECONDS = 30.0

    @pytest.fixture(autouse=True)
    def _isolate_build_lock(self, monkeypatch):
        monkeypatch.setattr(
            ingestion_indexing, "_shared_service_build_lock", threading.Lock()
        )

    def _patch_construction(self, monkeypatch, build_fn):
        import tldw_chatbook.RAG_Search.simplified as simplified_pkg
        import tldw_chatbook.RAG_Search.simplified.active_config as active_config

        monkeypatch.setattr(simplified_pkg, "create_rag_service", build_fn)
        # resolve_active_rag_config() is evaluated as part of resolving what
        # to build -- fake it so this test never touches a real
        # ConfigProfileManager / on-disk profiles dir (same rationale as
        # Tests/RAG/test_first_run_import.py's lock-ordering regression test).
        monkeypatch.setattr(
            active_config, "resolve_active_rag_config", lambda **kwargs: object()
        )

    def test_reset_does_not_block_on_in_flight_construction(self, monkeypatch):
        """RED for task-641: a reset/set-active call concurrent with a slow
        (simulated stalled-network) construction must complete promptly
        instead of waiting on the lock construction currently holds."""
        ingestion_indexing.reset_shared_rag_service()
        entered_construction = threading.Event()
        release_construction = threading.Event()

        def _slow_create_rag_service(**kwargs):
            entered_construction.set()
            # Stand-in for the stalled HuggingFace CloudFront socket read
            # the UAT sample(1) capture showed.
            release_construction.wait(timeout=self._THREAD_SCHEDULING_TIMEOUT_SECONDS)
            return FakeRAGService()

        self._patch_construction(monkeypatch, _slow_create_rag_service)

        builder = threading.Thread(
            target=ingestion_indexing.get_shared_rag_service, daemon=True
        )
        builder.start()
        try:
            assert entered_construction.wait(
                timeout=self._THREAD_SCHEDULING_TIMEOUT_SECONDS
            ), "construction never started"

            # While construction is still blocked "mid-download", a
            # concurrent reset (as fired from the main/UI thread by
            # Backfill's save path / Clone / Set active) must not queue
            # up behind it.
            start = time.monotonic()
            ingestion_indexing.reset_shared_rag_service()
            elapsed = time.monotonic() - start
            assert elapsed < 1.0, (
                f"reset_shared_rag_service() blocked for {elapsed:.2f}s on "
                "in-flight construction -- this is the task-641 deadlock"
            )
        finally:
            release_construction.set()
            builder.join(timeout=self._THREAD_SCHEDULING_TIMEOUT_SECONDS)
            assert not builder.is_alive()
            ingestion_indexing.reset_shared_rag_service()

    def test_concurrent_callers_construct_exactly_once(self, monkeypatch):
        """Task-249 invariant preserved by the task-641 fix: two threads
        racing get_shared_rag_service() with no service yet installed must
        still trigger construction at most once -- the second caller waits
        for (and reuses) the first's result rather than paying the
        construction cost twice. This is what
        ``_shared_service_build_lock`` (separate from ``_shared_service_
        lock``, so it never blocks reset/set) is for."""
        ingestion_indexing.reset_shared_rag_service()
        calls = []
        calls_lock = threading.Lock()

        def _counting_create_rag_service(**kwargs):
            with calls_lock:
                calls.append(1)
            time.sleep(0.05)
            return FakeRAGService()

        self._patch_construction(monkeypatch, _counting_create_rag_service)

        results = []

        def _call():
            results.append(ingestion_indexing.get_shared_rag_service())

        t1 = threading.Thread(target=_call, daemon=True)
        t2 = threading.Thread(target=_call, daemon=True)
        t1.start()
        t2.start()
        try:
            t1.join(timeout=self._THREAD_SCHEDULING_TIMEOUT_SECONDS)
            t2.join(timeout=self._THREAD_SCHEDULING_TIMEOUT_SECONDS)
            assert not t1.is_alive() and not t2.is_alive()
            assert len(calls) == 1, f"construction ran {len(calls)} times, expected 1"
            assert len(results) == 2
            assert results[0] is not None and results[0] is results[1]
        finally:
            ingestion_indexing.reset_shared_rag_service()

    def test_reset_racing_in_flight_construction_discards_the_stale_build(
        self, monkeypatch
    ):
        """task-641 AC#3 (no double-construction leak on a construction/reset
        race): if reset_shared_rag_service() lands while a build is already
        past the lock and mid-``create_rag_service()``, that build must be
        discarded at swap time rather than quietly resurrecting a since-
        superseded profile immediately after the reset -- so at most one
        instance is EVER installed as the shared singleton, and it is never
        the stale, pre-reset one."""
        ingestion_indexing.reset_shared_rag_service()
        entered_construction = threading.Event()
        release_construction = threading.Event()

        def _slow_create_rag_service(**kwargs):
            entered_construction.set()
            release_construction.wait(timeout=self._THREAD_SCHEDULING_TIMEOUT_SECONDS)
            return FakeRAGService()

        self._patch_construction(monkeypatch, _slow_create_rag_service)

        results = []
        builder = threading.Thread(
            target=lambda: results.append(ingestion_indexing.get_shared_rag_service()),
            daemon=True,
        )
        builder.start()
        try:
            assert entered_construction.wait(
                timeout=self._THREAD_SCHEDULING_TIMEOUT_SECONDS
            ), "construction never started"

            # Reset while the build above is still in flight.
            ingestion_indexing.reset_shared_rag_service()

            release_construction.set()
            builder.join(timeout=self._THREAD_SCHEDULING_TIMEOUT_SECONDS)
            assert not builder.is_alive()

            # The in-flight build's own result was discarded (it reflects a
            # since-superseded generation): its caller sees None, and the
            # stale instance was NEVER installed as the shared singleton.
            assert results == [None]
            assert ingestion_indexing.peek_shared_rag_service() is None
        finally:
            release_construction.set()
            ingestion_indexing.reset_shared_rag_service()

    def test_reset_racing_in_flight_construction_closes_the_discarded_build(
        self, monkeypatch
    ):
        """task-640 item 2: a build discarded because a concurrent reset
        superseded its generation must have close() called on it (releasing
        whatever real resources -- thread pool, embeddings, vector store,
        DB connection pools -- EnhancedRAGServiceV2.close() frees) instead
        of just being dropped for GC."""
        ingestion_indexing.reset_shared_rag_service()
        entered_construction = threading.Event()
        release_construction = threading.Event()
        built_holder = []

        def _slow_create_rag_service(**kwargs):
            entered_construction.set()
            release_construction.wait(timeout=self._THREAD_SCHEDULING_TIMEOUT_SECONDS)
            built = FakeRAGService()
            built_holder.append(built)
            return built

        self._patch_construction(monkeypatch, _slow_create_rag_service)

        builder = threading.Thread(
            target=ingestion_indexing.get_shared_rag_service, daemon=True
        )
        builder.start()
        try:
            assert entered_construction.wait(
                timeout=self._THREAD_SCHEDULING_TIMEOUT_SECONDS
            ), "construction never started"
            ingestion_indexing.reset_shared_rag_service()
            release_construction.set()
            builder.join(timeout=self._THREAD_SCHEDULING_TIMEOUT_SECONDS)
            assert not builder.is_alive()

            assert len(built_holder) == 1
            assert built_holder[0].close_calls == 1, (
                "the build discarded by the concurrent reset was never "
                "closed -- its resources (thread pool/embeddings/vector "
                "store/DB connection pools) leak"
            )
        finally:
            release_construction.set()
            ingestion_indexing.reset_shared_rag_service()

    def test_concurrent_set_racing_in_flight_construction_closes_the_discarded_build(
        self, monkeypatch
    ):
        """task-640 item 2, the other discard branch: an injected
        set_shared_rag_service() winning while a build is in flight must
        also close the losing (discarded) build -- and must NOT close the
        winner it just installed."""
        ingestion_indexing.reset_shared_rag_service()
        entered_construction = threading.Event()
        release_construction = threading.Event()
        built_holder = []

        def _slow_create_rag_service(**kwargs):
            entered_construction.set()
            release_construction.wait(timeout=self._THREAD_SCHEDULING_TIMEOUT_SECONDS)
            built = FakeRAGService()
            built_holder.append(built)
            return built

        self._patch_construction(monkeypatch, _slow_create_rag_service)

        results = []
        builder = threading.Thread(
            target=lambda: results.append(ingestion_indexing.get_shared_rag_service()),
            daemon=True,
        )
        builder.start()
        winner = FakeRAGService()
        try:
            assert entered_construction.wait(
                timeout=self._THREAD_SCHEDULING_TIMEOUT_SECONDS
            ), "construction never started"
            ingestion_indexing.set_shared_rag_service(winner)
            release_construction.set()
            builder.join(timeout=self._THREAD_SCHEDULING_TIMEOUT_SECONDS)
            assert not builder.is_alive()

            assert results == [winner]
            assert len(built_holder) == 1
            assert built_holder[0].close_calls == 1, (
                "the build discarded because an injected "
                "set_shared_rag_service() already won was never closed"
            )
            assert winner.close_calls == 0, (
                "the WINNING (installed) service must never be closed just "
                "because a concurrent build lost the race"
            )
        finally:
            release_construction.set()
            ingestion_indexing.reset_shared_rag_service()

    def test_config_resolution_runs_before_the_build_lock_not_serialized_behind_it(
        self, monkeypatch
    ):
        """task-640 item 1: resolve_active_rag_config()/_configured_profile()
        must run BEFORE _shared_service_build_lock is acquired at all, so a
        second caller's config resolution is never serialized behind a slow
        in-flight build holding that lock."""
        import tldw_chatbook.RAG_Search.simplified as simplified_pkg
        import tldw_chatbook.RAG_Search.simplified.active_config as active_config

        ingestion_indexing.reset_shared_rag_service()
        entered_construction = threading.Event()
        release_construction = threading.Event()

        def _slow_create_rag_service(**kwargs):
            entered_construction.set()
            release_construction.wait(timeout=self._THREAD_SCHEDULING_TIMEOUT_SECONDS)
            return FakeRAGService()

        monkeypatch.setattr(
            simplified_pkg, "create_rag_service", _slow_create_rag_service
        )

        resolve_calls = []
        resolve_calls_lock = threading.Lock()
        second_resolve_seen = threading.Event()

        def _tracking_resolve(**kwargs):
            with resolve_calls_lock:
                resolve_calls.append(1)
                count = len(resolve_calls)
            if count == 2:
                second_resolve_seen.set()
            return object()

        monkeypatch.setattr(
            active_config, "resolve_active_rag_config", _tracking_resolve
        )

        t1 = threading.Thread(
            target=ingestion_indexing.get_shared_rag_service, daemon=True
        )
        t1.start()
        try:
            assert entered_construction.wait(
                timeout=self._THREAD_SCHEDULING_TIMEOUT_SECONDS
            ), "construction never started"
            # t1 is now stuck mid-build, holding _shared_service_build_lock
            # (its own config resolution already happened before that).
            t2 = threading.Thread(
                target=ingestion_indexing.get_shared_rag_service, daemon=True
            )
            t2.start()
            try:
                assert second_resolve_seen.wait(
                    timeout=self._THREAD_SCHEDULING_TIMEOUT_SECONDS
                ), (
                    "the second caller's config resolution was blocked "
                    "behind the in-flight build's _shared_service_build_"
                    "lock -- config resolution must run BEFORE that lock "
                    "is acquired (task-640 item 1)"
                )
            finally:
                release_construction.set()
                t2.join(timeout=self._THREAD_SCHEDULING_TIMEOUT_SECONDS)
                assert not t2.is_alive()
        finally:
            release_construction.set()
            t1.join(timeout=self._THREAD_SCHEDULING_TIMEOUT_SECONDS)
            assert not t1.is_alive()
            ingestion_indexing.reset_shared_rag_service()

    def test_reset_landing_between_resolve_and_generation_capture_discards_the_build(
        self, monkeypatch
    ):
        """task-640 review pinning test: a reset landing in the window
        between "config resolved" and "generation captured" must still
        cause the build to be discarded -- NOT installed as the shared
        singleton.

        Mirrors the reviewer's adversarial repro exactly: the getter is
        blocked mid config-resolution (simulating the config-profile disk
        read); a concurrent reset_shared_rag_service() lands while it's
        still blocked there; resolution then completes (returning config
        resolved BEFORE the reset) and the getter proceeds into the locks.

        Capturing `_shared_service_generation` AFTER resolving config (the
        bug) reads the reset's ALREADY-BUMPED value, so the swap-time
        check sees "generation matches" and installs the stale-config
        build. Capturing it BEFORE resolution (the fix) means the reset
        bumps generation PAST what was already captured, so the swap-time
        check correctly discards the build instead.
        """
        import tldw_chatbook.RAG_Search.simplified as simplified_pkg
        import tldw_chatbook.RAG_Search.simplified.active_config as active_config

        ingestion_indexing.reset_shared_rag_service()

        resolve_entered = threading.Event()
        resolve_may_return = threading.Event()

        def _fake_resolve(**kwargs):
            # The getter is INSIDE its pre-lock config resolution when the
            # concurrent reset (simulating a user's profile switch) lands.
            resolve_entered.set()
            assert resolve_may_return.wait(
                timeout=self._THREAD_SCHEDULING_TIMEOUT_SECONDS
            )
            return "CONFIG_RESOLVED_BEFORE_THE_RESET"

        def _fake_create(**kwargs):
            fake = FakeRAGService()
            fake.cfg = kwargs.get("config")
            return fake

        monkeypatch.setattr(active_config, "resolve_active_rag_config", _fake_resolve)
        monkeypatch.setattr(simplified_pkg, "create_rag_service", _fake_create)

        results = []
        getter = threading.Thread(
            target=lambda: results.append(ingestion_indexing.get_shared_rag_service()),
            daemon=True,
        )
        getter.start()
        try:
            assert resolve_entered.wait(
                timeout=self._THREAD_SCHEDULING_TIMEOUT_SECONDS
            ), "getter never entered config resolution"

            # The user switches profiles NOW: settings save ->
            # set_active_profile() -> reset_shared_rag_service(). Bumps
            # generation, clears the singleton.
            ingestion_indexing.reset_shared_rag_service()

            # Config resolution (started pre-reset) completes, returning
            # the OLD profile's config; the getter proceeds into the locks.
            resolve_may_return.set()
            getter.join(timeout=self._THREAD_SCHEDULING_TIMEOUT_SECONDS)
            assert not getter.is_alive()

            assert results == [None], (
                "the getter returned a service built from config resolved "
                "BEFORE the reset, instead of discarding it"
            )
            installed = ingestion_indexing.peek_shared_rag_service()
            assert installed is None, (
                "a service built from config resolved BEFORE the reset was "
                "installed as the shared singleton -- the generation check "
                "did not catch it because generation was captured AFTER "
                "config resolution instead of before"
            )
        finally:
            resolve_may_return.set()
            getter.join(timeout=self._THREAD_SCHEDULING_TIMEOUT_SECONDS)
            ingestion_indexing.reset_shared_rag_service()


class TestFirstRunIndexingIsNotReportedAsFailure:
    """A fresh install must not present its first successful ingest as a failure.

    With the embeddings_rag deps installed but no embedding model downloaded,
    every chunk fails to embed and the indexer reported "RAG indexing failed" as
    a warning toast. The import itself succeeded, so the first thing a new user
    saw after their first working action was a failure they did not cause and
    could not act on (task-685).
    """

    def _indexer(self, tmp_path, notes):
        idx = IngestionIndexer(
            rag_service=None,
            indexing_db=RAGIndexingDB(tmp_path / "rag_indexing.db"),
        )
        idx.set_failure_notifier(lambda m: notes.append(("failure", m)))
        idx.set_guidance_notifier(lambda m: notes.append(("guidance", m)))
        return idx

    def test_embeddings_never_worked_is_guidance_not_a_failure(self, tmp_path):
        notes: list[tuple[str, str]] = []
        idx = self._indexer(tmp_path, notes)

        idx._report_index_summary(
            {
                "indexed": 0,
                "skipped": 0,
                "failed": 2,
                "errors": ["All chunks failed embedding generation"] * 2,
            }
        )

        assert notes, "the user was told nothing at all"
        kind, message = notes[-1]
        assert kind == "guidance", f"still reported as a {kind}: {message}"
        # AC#2: say what indexing gives and how to turn it on.
        lowered = message.lower()
        assert "search" in lowered
        assert "embedding" in lowered
        assert "failed" not in lowered, "guidance must not read as a failure"

    def test_a_real_failure_on_a_working_install_still_surfaces(self, tmp_path):
        """AC#3. Embeddings clearly work here -- something indexed -- so a
        failure on one item is a genuine problem, not a first-run gap."""
        notes: list[tuple[str, str]] = []
        idx = self._indexer(tmp_path, notes)

        idx._report_index_summary(
            {
                "indexed": 5,
                "skipped": 0,
                "failed": 1,
                "errors": ["All chunks failed embedding generation"],
            }
        )

        assert notes and notes[-1][0] == "failure", notes

    def test_an_unrelated_error_always_surfaces(self, tmp_path):
        """A vector-store or DB error is never a missing-model story."""
        notes: list[tuple[str, str]] = []
        idx = self._indexer(tmp_path, notes)

        idx._report_index_summary(
            {"indexed": 0, "skipped": 0, "failed": 1, "errors": ["disk I/O error"]}
        )

        assert notes and notes[-1][0] == "failure", notes

    def test_a_failure_in_the_first_batch_after_a_restart_still_surfaces(
        self, tmp_path
    ):
        """The in-process counter resets every run; indexing history does not.

        On a configured install the first batch after any restart has
        ``_stats["indexed"] == 0``, so relying on that alone downgraded a
        genuine failure to guidance -- and the same error text is produced by
        embeddings init errors and circuit breakers, not only by a missing
        model. The indexing DB is the durable record that embeddings have worked
        here before (task-685 review).
        """
        notes: list[tuple[str, str]] = []
        indexing_db = RAGIndexingDB(tmp_path / "rag_indexing.db")
        # A previous run indexed something on this install.
        indexing_db.mark_item_indexed(
            item_id="1", item_type="media", last_modified=datetime.now(), chunk_count=3
        )

        idx = IngestionIndexer(rag_service=None, indexing_db=indexing_db)
        idx.set_failure_notifier(lambda m: notes.append(("failure", m)))
        idx.set_guidance_notifier(lambda m: notes.append(("guidance", m)))

        idx._report_index_summary(
            {
                "indexed": 0,
                "skipped": 0,
                "failed": 1,
                "errors": ["All chunks failed embedding generation"],
            }
        )

        assert notes and notes[-1][0] == "failure", (
            f"a real failure was downgraded on a configured install: {notes}"
        )


@pytest.mark.unit
class TestBackfillCliStorage:
    """TASK-36947.7 (ADR-250 s6): the backfill CLI opens only the databases its
    item types read, through the shared factory, and closes them in a finally."""

    @staticmethod
    def _run(tmp_path, monkeypatch, argv, seen, *, fail=False):
        import tldw_chatbook.config as config
        from tldw_chatbook.DB.ChaChaNotes_DB import ConsoleLibraryMigrationSeed
        from tldw_chatbook.RAG_Search import backfill

        async def fake_backfill(**kwargs):
            seen.update(kwargs)
            if fail:
                raise RuntimeError("backfill failed")
            return {"status": "ok", "failed": 0}

        monkeypatch.setattr(backfill, "semantic_indexing_available", lambda: True)
        monkeypatch.setattr(backfill, "backfill_semantic_index", fake_backfill)
        monkeypatch.setattr(config, "get_media_db_path", lambda: tmp_path / "media.db")
        monkeypatch.setattr(
            config, "get_chachanotes_db_path", lambda: tmp_path / "chachanotes.db"
        )
        monkeypatch.setattr(
            config,
            "load_console_library_migration_seed",
            lambda *_a, **_k: ConsoleLibraryMigrationSeed(auto_retrieve_on_send=False),
        )
        return backfill.main(argv)

    def test_opens_only_what_the_types_need_and_closes_it(self, tmp_path, monkeypatch):
        seen = {}
        assert self._run(tmp_path, monkeypatch, ["--types", "media"], seen) == 0

        assert seen["chachanotes_db"] is None
        assert isinstance(seen["media_db"], MediaDatabase)
        assert getattr(seen["media_db"]._local, "conn", None) is None

    def test_closes_the_databases_when_the_backfill_raises(self, tmp_path, monkeypatch):
        seen = {}
        with pytest.raises(RuntimeError, match="backfill failed"):
            self._run(tmp_path, monkeypatch, ["--types", "note"], seen, fail=True)

        assert seen["media_db"] is None
        assert getattr(seen["chachanotes_db"]._local, "conn", None) is None
