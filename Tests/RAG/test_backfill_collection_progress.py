"""Collection-scoped incremental backfill and complete text-only transcripts."""

import asyncio
from datetime import datetime, timedelta, timezone

import pytest

from Tests.RAG.test_ingestion_indexing import (
    FakeRAGService,
    _add_media,
    _make_real_service,
)
from tldw_chatbook import config
from tldw_chatbook.Chat.console_semantic_revision import install_semantic_coordination
from tldw_chatbook.DB.ChaChaNotes_DB import CharactersRAGDB, ConsoleLibraryMigrationSeed
from tldw_chatbook.DB.Client_Media_DB_v2 import MediaDatabase
from tldw_chatbook.DB.RAG_Indexing_DB import RAGIndexingDB
from tldw_chatbook.RAG_Search import ingestion_indexing as indexing
from tldw_chatbook.Sync_Interop.chat_sync_source import install_chat_sync_hashing

pytestmark = pytest.mark.bootstrap_profile


@pytest.fixture(autouse=True)
def admit_test_embedding_backend(monkeypatch):
    """Every case supplies a fake indexer or the offline deterministic model."""
    monkeypatch.setattr(indexing, "embeddings_rag_deps_installed", lambda: True)


def run(**kwargs):
    return asyncio.run(indexing.backfill_semantic_index(**kwargs))


def test_native_collection_progress_survives_switches_and_isolated_cleanup(tmp_path):
    pytest.importorskip("chromadb")
    from tldw_chatbook.RAG_Search.simplified.config import RAGConfig
    from tldw_chatbook.RAG_Search.simplified.rag_service import RAGService

    media = MediaDatabase(tmp_path / "media.db", client_id="fixtures")
    tracking = RAGIndexingDB(tmp_path / "tracking.db")
    media_id, _, _ = _add_media(
        media, content="distinctive turquoise source for semantic search"
    )

    def service(chunk_size, top_k):
        cfg = RAGConfig()
        cfg.embedding.model = "mock"
        cfg.vector_store.type = "chroma"
        cfg.vector_store.persist_directory = tmp_path / "vectors"
        cfg.chunking.chunk_size = chunk_size
        cfg.chunking.chunk_overlap = 3
        cfg.search.top_k = top_k
        return RAGService(cfg)

    try:
        for size, top_k, expected in (
            (40, 4, "indexed"),
            (80, 4, "indexed"),
            (40, 7, "skipped"),
        ):
            rag = service(size, top_k)
            try:
                summary = run(
                    media_db=media,
                    indexing_db=tracking,
                    rag_service=rag,
                    item_types=("media",),
                )
                assert summary[expected] == 1
                rows = asyncio.run(
                    rag.search("turquoise source", search_type="semantic", top_k=2)
                )
                assert rows[0].metadata["source_id"] == str(media_id)
            finally:
                rag.close()
        media.soft_delete_media(media_id)
        for size in (40, 80):
            rag = service(size, 4)
            try:
                summary = run(
                    media_db=media,
                    indexing_db=tracking,
                    rag_service=rag,
                    item_types=("media",),
                )
                assert summary["removed"] == 1
            finally:
                rag.close()
    finally:
        media.close_connection()
        tracking.close()


def seed_chat(db, count, facts=None):
    chat = db.add_conversation({"title": f"Transcript {count}"})
    start = datetime(2024, 1, 1, tzinfo=timezone.utc)
    ids = db.add_message_import_batch(
        [
            {
                "conversation_id": chat,
                "sender": "User",
                "role": "user",
                "timestamp": (start + timedelta(seconds=n)).isoformat(),
                "content": (facts or {}).get(n, f"message{n:05d}"),
                **(
                    {"image_data": b"attachment" * 4096, "image_mime_type": "image/png"}
                    if n == 0
                    else {}
                ),
            }
            for n in range(count)
        ]
    )
    db.set_conversation_active_leaf(chat, ids[-1])
    return chat, ids


@pytest.mark.parametrize("count", [501, 1001])
def test_complete_transcript_and_unchanged_skip_never_read_attachment_blobs(
    tmp_path, count
):
    install_semantic_coordination()
    install_chat_sync_hashing()
    db = CharactersRAGDB(
        tmp_path / "chat.db",
        client_id=config.CLI_APP_CLIENT_ID,
        console_library_migration_seed=ConsoleLibraryMigrationSeed(
            auto_retrieve_on_send=False
        ),
    )
    track = RAGIndexingDB(tmp_path / "track.db")
    service = FakeRAGService()
    try:
        chat, messages = seed_chat(db, count)
        # Releases before this change recorded success after only the first 500 messages.
        source = db.get_conversation_by_id(chat)
        track.mark_item_indexed(
            chat,
            "conversation",
            indexing._coerce_timestamp(source["last_modified"]),
            chunk_count=1,
        )
        params = dict(
            chachanotes_db=db,
            indexing_db=track,
            rag_service=service,
            item_types=("conversation",),
            page_size=1,
        )
        statements = []
        db.get_connection().set_trace_callback(statements.append)
        assert run(**params)["indexed"] == 1
        first_text = service.indexed_docs[-1]["content"]
        assert "message00000" in first_text and f"message{count - 1:05d}" in first_text
        assert not any("m.image_data" in query for query in statements)
        statements.clear()
        assert run(**params)["skipped"] == 1
        assert not any("m.content" in query for query in statements)
        db.update_message(
            messages[0], {"content": "revised transcript head"}, expected_version=1
        )
        assert run(**params)["indexed"] == 1
        assert "revised transcript head" in service.indexed_docs[-1]["content"]
    finally:
        db.close_connection()
        track.close()


@pytest.mark.parametrize("population", [5, 20, 50])
def test_only_changed_conversations_hydrate_across_corpus_sizes(
    tmp_path, population, monkeypatch
):
    install_semantic_coordination()
    install_chat_sync_hashing()
    db = CharactersRAGDB(
        tmp_path / "chat.db",
        client_id=config.CLI_APP_CLIENT_ID,
        console_library_migration_seed=ConsoleLibraryMigrationSeed(
            auto_retrieve_on_send=False
        ),
    )
    tracking = RAGIndexingDB(tmp_path / "track.db")
    try:
        chats = [seed_chat(db, 1)[0] for _ in range(population)]
        service = FakeRAGService()
        params = dict(
            chachanotes_db=db,
            indexing_db=tracking,
            rag_service=service,
            item_types=("conversation",),
            page_size=100,
        )
        assert run(**params)["indexed"] == population
        statements = []
        db.get_connection().set_trace_callback(statements.append)
        assert run(**params)["skipped"] == population
        reads = [
            query for query in statements if query.lstrip().upper().startswith("SELECT")
        ]
        assert len(reads) == 2
        assert all(
            "m.content" not in query and "image_data" not in query for query in reads
        )
        db.add_message(
            {"conversation_id": chats[-1], "sender": "User", "content": "Fresh orchid"}
        )
        original = db.iter_rag_transcript_messages

        def interrupted(chat_id):
            yield next(original(chat_id))
            raise OSError("injected source interruption")

        with monkeypatch.context() as overrides:
            overrides.setattr(db, "iter_rag_transcript_messages", interrupted)
            summary = run(**params)
            assert summary["status"] == "partial"
            assert any(
                "injected source interruption" in msg for msg in summary["errors"]
            )
        statements.clear()
        summary = run(**params)
        assert (summary["indexed"], summary["skipped"]) == (1, population - 1)
        assert sum("m.content" in query for query in statements) == 1
        assert "Fresh orchid" in service.indexed_docs[-1]["content"]
    finally:
        db.close_connection()
        tracking.close()


@pytest.mark.parametrize("length", [501, 1001])
def test_ordinary_backfill_retrieves_both_ends(tmp_path, length):
    install_semantic_coordination()
    install_chat_sync_hashing()
    db = CharactersRAGDB(
        tmp_path / "chat.db",
        client_id=config.CLI_APP_CLIENT_ID,
        console_library_migration_seed=ConsoleLibraryMigrationSeed(
            auto_retrieve_on_send=False
        ),
    )
    tracking = RAGIndexingDB(tmp_path / "track.db")
    service = _make_real_service("memory")
    try:
        chat, _ = seed_chat(
            db,
            length,
            {
                0: "zircon bronzewing chrysanthemum",
                length - 1: "saffron cyclotron topaz",
            },
        )
        result = run(
            chachanotes_db=db,
            indexing_db=tracking,
            rag_service=service,
            item_types=("conversation",),
        )
        assert result["indexed"] == 1
        for query in ("zircon bronzewing chrysanthemum", "saffron cyclotron topaz"):
            hits = asyncio.run(
                service.search(
                    query, search_type="semantic", top_k=10, include_citations=False
                )
            )
            assert any(
                query in hit.document and hit.metadata["source_id"] == chat
                for hit in hits
            )
    finally:
        service.close()
        tracking.close()
        db.close_connection()
