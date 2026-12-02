"""Public configuration and source ownership at the RAG Backfill entry points."""

import asyncio
import json
import os
import tomllib
from pathlib import Path
from unittest.mock import Mock

import pytest
import toml

from tldw_chatbook import config
from tldw_chatbook.RAG_Search import backfill, ingestion_indexing


@pytest.mark.parametrize("page_size", [0, -1])
def test_invalid_page_size_refused_before_index_or_source_access(
    monkeypatch, page_size
):
    availability = Mock(side_effect=AssertionError("unexpected service access"))
    monkeypatch.setattr(backfill, "semantic_indexing_available", availability)
    assert backfill.main(["--types", "media", "--page-size", str(page_size)]) == 2
    monkeypatch.setattr(ingestion_indexing, "semantic_indexing_available", availability)
    with pytest.raises(ValueError, match="page_size"):
        asyncio.run(ingestion_indexing.backfill_semantic_index(page_size=page_size))
    availability.assert_not_called()


@pytest.mark.bootstrap_profile
def test_example_disables_the_live_automatic_indexing_gate():
    source = Path(ingestion_indexing.__file__).with_name("rag_config_example.toml")
    example = tomllib.loads(source.read_text())
    assert set(example) == {"AppRAGSearchConfig"}
    indexing = example["AppRAGSearchConfig"]["rag"]["indexing"]
    assert set(indexing) == {"enabled"}
    indexing["enabled"] = False
    target = Path(os.environ["TLDW_CONFIG_PATH"])
    original = target.read_bytes()
    try:
        target.write_text(toml.dumps(example))
        config.load_cli_config_and_ensure_existence(force_reload=True)
        assert not ingestion_indexing._indexing_enabled_in_config()
    finally:
        target.write_bytes(original)
        config.load_cli_config_and_ensure_existence(force_reload=True)


@pytest.mark.bootstrap_profile
def test_cli_uses_installation_owner_and_excludes_other_owners(
    tmp_path, monkeypatch, capsys
):
    from Tests.RAG.test_ingestion_indexing import FakeRAGService
    from tldw_chatbook.Chat.console_semantic_revision import (
        install_semantic_coordination,
    )
    from tldw_chatbook.DB.ChaChaNotes_DB import (
        CharactersRAGDB,
        ConsoleLibraryMigrationSeed,
    )
    from tldw_chatbook.DB.RAG_Indexing_DB import RAGIndexingDB
    from tldw_chatbook.Sync_Interop.chat_sync_source import install_chat_sync_hashing

    install_semantic_coordination()
    install_chat_sync_hashing()
    path = tmp_path / "chat.db"
    seed = ConsoleLibraryMigrationSeed(auto_retrieve_on_send=False)
    for owner in (config.CLI_APP_CLIENT_ID, "different-owner"):
        db = CharactersRAGDB(path, client_id=owner, console_library_migration_seed=seed)
        try:
            chat = db.add_conversation({"title": owner})
            db.add_message(
                {
                    "conversation_id": chat,
                    "sender": "User",
                    "role": "user",
                    "content": owner,
                }
            )
        finally:
            db.close_connection()
    service = FakeRAGService()
    tracking = RAGIndexingDB(tmp_path / "index.db")
    monkeypatch.setattr(config, "get_chachanotes_db_path", lambda: path)
    monkeypatch.setattr(config, "load_console_library_migration_seed", lambda: seed)
    monkeypatch.setattr(backfill, "semantic_indexing_available", lambda: True)
    monkeypatch.setattr(ingestion_indexing, "semantic_indexing_available", lambda: True)
    monkeypatch.setattr(ingestion_indexing, "get_shared_rag_service", lambda: service)
    monkeypatch.setattr(ingestion_indexing, "_default_indexing_db", lambda: tracking)
    for expected in ("indexed", "skipped"):
        assert backfill.main(["--types", "conversation", "--page-size", "1"]) == 0
        assert json.loads(capsys.readouterr().out)[expected] == 1
    assert [d["title"] for d in service.indexed_docs] == [config.CLI_APP_CLIENT_ID]
