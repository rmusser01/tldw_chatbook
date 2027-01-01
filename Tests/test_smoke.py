"""
Smoke Tests for tldw_chatbook
These tests cover critical paths to ensure basic functionality works.
Run with: pytest Tests/test_smoke.py -v
"""

import os
import sqlite3
import tempfile
from contextlib import closing
from unittest.mock import patch

import pytest

from Tests.DB.fixtures.chachanotes_old_files import CHAT as OLD_CHAT
from Tests.DB.fixtures.chachanotes_old_files import CLIENT as OLD_CLIENT
from Tests.DB.fixtures.chachanotes_old_files import NOTE as OLD_NOTE
from Tests.DB.fixtures.chachanotes_old_files import OLD_FILES, copy_old_file
from Tests.private_profile import private_profile_test

# Test markers for organization
pytestmark = pytest.mark.smoke


class TestDatabaseSmoke:
    """Smoke tests for database functionality."""

    def test_database_initialization(self):
        """Test that the main database can be initialized."""
        from tldw_chatbook.DB.ChaChaNotes_DB import CharactersRAGDB as ChaChaNotes_DB

        with tempfile.TemporaryDirectory() as tmpdir:
            db_path = os.path.join(tmpdir, "test.db")
            db = ChaChaNotes_DB(db_path, "test_client")

            # Basic checks
            assert db is not None
            assert os.path.exists(db_path)

            # Check schema version
            with db.transaction() as cursor:
                cursor.execute("SELECT version FROM db_schema_version")
                version = cursor.fetchone()[0]
                assert version > 0

            db.close()

    @pytest.mark.parametrize("name", OLD_FILES)
    def test_chat_database_from_an_earlier_version_opens(self, tmp_path, name):
        """Files that earlier versions made keep their chats and notes, and can be backed up."""
        from threading import Event

        from tldw_chatbook.Backup_Recovery.sqlite_validation import validate_candidate
        from tldw_chatbook.DB.ChaChaNotes_DB import CharactersRAGDB
        from tldw_chatbook.DB.recovery_core import core_adapters

        path = copy_old_file(tmp_path / "chats.db", name)
        for _start in ("first", "second"):
            db = CharactersRAGDB(path, OLD_CLIENT)
            try:
                chats = db.list_all_active_conversations(limit=10)
                messages = db.get_messages_for_conversation(OLD_CHAT)
                note = db.get_note_by_id(OLD_NOTE)
            finally:
                db.close()
            assert [chat["title"] for chat in chats] == ["holiday plan"]
            assert [message["content"] for message in messages] == [
                "Where is the lighthouse?",
                "On the north shore.",
            ]
            assert note["content"] == "body of the old note"
        owner = next(
            adapter
            for adapter in core_adapters()
            if adapter.owner_id == "db.chachanotes.primary"
        )
        assert validate_candidate(owner, path, Event(), migrate=False) == ()

    @pytest.mark.parametrize(
        ("name", "table", "column", "insert"),
        [
            (
                "2025-05-26-v4",
                "messages",
                "content",
                "messages(id, conversation_id, sender, content, client_id) VALUES"
                " ('a', 'kept-chat', 'user', 'gone', 'x'),"
                " ('b', 'kept-chat', 'user', 'gone', 'x'),"
                " ('c', 'kept-chat', 'user', 'gone', 'x')",
            ),
            (
                "2025-05-26-v4",
                "conversations",
                "title",
                "conversations(id, root_id, character_id, title, client_id) VALUES"
                " ('a', 'a', 1, 'gone', 'x'), ('b', 'b', 1, NULL, 'x')",
            ),
            (
                "2026-07-17-v21",
                "notes",
                "title",
                "notes(id, title, content, client_id)"
                " VALUES ('a', 'gone', 'gone', 'x')",
            ),
            (
                "2025-07-16-v10",
                "chat_dictionaries",
                "name",
                "chat_dictionaries(name, client_id)"
                " VALUES ('kept', 'x'), ('gone', 'x')",
            ),
            (
                # What the old trigger did when a deleted character changed again.
                "2026-08-21-v43",
                "character_cards",
                "name",
                "character_cards_fts(character_cards_fts, rowid, name, description,"
                " personality, scenario, system_prompt) SELECT 'delete', id, name,"
                " description, personality, scenario, system_prompt"
                " FROM character_cards WHERE deleted = 1",
            ),
        ],
        ids=["messages", "conversations", "notes", "dictionaries", "characters"],
    )
    def test_old_chat_database_with_a_miscounted_search_index_opens(
        self, tmp_path, name, table, column, insert
    ):
        """Old triggers miscounted deleted rows; opening or a later delete then failed."""
        from tldw_chatbook.DB.ChaChaNotes_DB import CharactersRAGDB

        path = copy_old_file(tmp_path / "chats.db", name)
        with closing(sqlite3.connect(path)) as connection, connection:
            connection.execute(f"INSERT INTO {insert}")
            for change in ("deleted = 1", "client_id = 'y'"):
                connection.execute(
                    f"UPDATE {table} SET {change}, version = version + 1"
                    f" WHERE {column} = 'gone'"
                )
        db = CharactersRAGDB(path, OLD_CLIENT)
        try:
            with db.transaction() as cursor:
                cursor.execute(
                    f"UPDATE {table} SET deleted = 1, version = version + 1,"
                    " client_id = ? WHERE deleted = 0",
                    (OLD_CLIENT,),
                )
                indexed = cursor.execute(f"SELECT count(*) FROM {table}_fts_docsize")
                assert indexed.fetchone()[0] == 0
        finally:
            db.close()

    def test_world_books_of_an_old_chat_database_can_be_edited(self, tmp_path):
        """Two triggers of one early build made SQLite refuse every longer text."""
        from tldw_chatbook.Character_Chat.world_book_manager import WorldBookManager
        from tldw_chatbook.DB.ChaChaNotes_DB import CharactersRAGDB

        text = "a tall tower at the end of the long road along the coast"
        db = CharactersRAGDB(copy_old_file(tmp_path / "chats.db", "2025-07-08-v9"), "x")
        try:
            stale = db.execute_query(
                "SELECT rowid FROM world_book_entries_fts"
                " WHERE world_book_entries_fts MATCH 'road'"
            )
            assert stale.fetchall() == []
            books = WorldBookManager(db)
            assert books.update_world_book_entry(2, content=text)
            assert books.update_world_book(1, name=text)
            assert books.get_world_book(1)["name"] == text
        finally:
            db.close()

    def test_old_chat_database_with_an_unknown_table_stays_unchanged(self, tmp_path):
        """Only layouts that a real version made are known; anything else is refused."""
        from tldw_chatbook.DB.ChaChaNotes_DB import CharactersRAGDB, SchemaError

        path = copy_old_file(tmp_path / "chats.db", "release-0.1.8.0-v17")
        with closing(sqlite3.connect(path)) as connection, connection:
            connection.execute("CREATE TABLE somebody_elses(x)")
        before = path.read_bytes()
        with pytest.raises(SchemaError, match="unsupported installed catalog"):
            CharactersRAGDB(path, "first start")
        assert path.read_bytes() == before

    def test_chat_database_opens_after_a_deleted_character_came_back(self, tmp_path):
        """Restoring a character must not leave a file that the next start refuses."""
        from tldw_chatbook.DB.ChaChaNotes_DB import CharactersRAGDB

        path = tmp_path / "chats.db"
        db = CharactersRAGDB(path, "first start")
        try:
            character = db.add_character_card({"name": "Mira"})
            db.soft_delete_character_card(character, 1)
            db.restore_character_card(character, 2)
        finally:
            db.close()
        db = CharactersRAGDB(path, "second start")
        try:
            assert db.get_character_card_by_id(character)["name"] == "Mira"
        finally:
            db.close()

    @private_profile_test
    def test_media_database_initialization(self, request):
        """Test that the media database can be initialized."""
        from tldw_chatbook.DB.Client_Media_DB_v2 import MediaDatabase as ClientMediaDB

        with tempfile.TemporaryDirectory() as tmpdir:
            db_path = os.path.join(tmpdir, "media.db")
            # MediaDatabase requires client_id parameter
            db = ClientMediaDB(db_path, "test_client")

            assert db is not None
            assert os.path.exists(db_path)
            db.close()

    def test_chat_database_reopens_in_a_file_shared_with_subscriptions(self, tmp_path):
        """A profile may keep both in one file (ADR-401); each start opens it again."""
        from tldw_chatbook.DB.ChaChaNotes_DB import CharactersRAGDB
        from tldw_chatbook.DB.Subscriptions_DB import SubscriptionsDB

        path = tmp_path / "shared.db"
        db = CharactersRAGDB(path, "first start")
        note_id = db.add_note(title="Kept", content="written before the second start")
        db.close()
        SubscriptionsDB(path).close()

        db = CharactersRAGDB(path, "second start")
        try:
            note = db.get_note_by_id(note_id)
        finally:
            db.close()
        assert note["content"] == "written before the second start"


class TestCoreFeatures:
    """Smoke tests for core application features."""

    def test_conversation_creation(self):
        """Test creating a conversation."""
        from tldw_chatbook.DB.ChaChaNotes_DB import CharactersRAGDB as ChaChaNotes_DB

        with tempfile.TemporaryDirectory() as tmpdir:
            db = ChaChaNotes_DB(os.path.join(tmpdir, "test.db"), "test_client")

            # Create a conversation
            conv_data = {
                "title": "Test Conversation",
                "character_id": None,  # No character
            }
            conv_id = db.add_conversation(conv_data)
            assert conv_id is not None

            # Verify it exists by searching
            convs = db.search_conversations_by_title("Test Conversation")
            assert len(convs) > 0
            assert convs[0]["title"] == "Test Conversation"

            db.close()

    def test_character_creation(self):
        """Test creating a character."""
        from tldw_chatbook.DB.ChaChaNotes_DB import CharactersRAGDB as ChaChaNotes_DB

        with tempfile.TemporaryDirectory() as tmpdir:
            db = ChaChaNotes_DB(os.path.join(tmpdir, "test.db"), "test_client")

            # Create a character
            char_data = {
                "name": "Test Character",
                "description": "A test character",
                "personality": "Friendly",
                "scenario": "Testing",
            }
            char_id = db.add_character_card(char_data)
            assert char_id is not None

            # Verify it exists
            char = db.get_character_card_by_name("Test Character")
            assert char is not None
            assert char["name"] == "Test Character"

            db.close()

    def test_note_creation(self):
        """Test creating a note."""
        from tldw_chatbook.DB.ChaChaNotes_DB import CharactersRAGDB as ChaChaNotes_DB

        with tempfile.TemporaryDirectory() as tmpdir:
            db = ChaChaNotes_DB(os.path.join(tmpdir, "test.db"), "test_client")

            # Create a note
            note_id = db.add_note(title="Test Note", content="This is a test note")
            assert note_id is not None

            # Verify it exists using the correct method name
            notes = db.search_notes("Test Note")
            assert len(notes) >= 1
            assert any(note["title"] == "Test Note" for note in notes)

            db.close()


class TestLLMIntegration:
    """Smoke tests for LLM integration."""

    @patch("tldw_chatbook.LLM_Calls.LLM_API_Calls.chat_with_openai")
    def test_llm_api_call_mock(self, mock_chat):
        """Test that LLM API calls can be made (mocked)."""
        from tldw_chatbook.LLM_Calls.LLM_API_Calls import chat_with_openai

        # Mock response
        mock_chat.return_value = "Test response"

        # Make call
        response = chat_with_openai(
            [{"role": "user", "content": "Hello"}],
            api_key="test_key",
            model="gpt-3.5-turbo",
        )

        assert response == "Test response"
        mock_chat.assert_called_once()

    def test_llm_provider_list(self):
        """Test that LLM providers are available."""
        from tldw_chatbook.config import API_MODELS_BY_PROVIDER, LOCAL_PROVIDERS

        # Check that we have providers
        assert len(API_MODELS_BY_PROVIDER) > 0

        # Check common providers exist (using proper case)
        assert "OpenAI" in API_MODELS_BY_PROVIDER
        assert "Anthropic" in API_MODELS_BY_PROVIDER
        assert (
            "Ollama" in LOCAL_PROVIDERS
        )  # Ollama is in LOCAL_PROVIDERS, not API_MODELS_BY_PROVIDER


class TestUIComponents:
    """Smoke tests for UI components."""

    @pytest.mark.asyncio
    @private_profile_test
    async def test_app_initialization(self, request):
        """Test that the main app can be initialized."""
        from tldw_chatbook.app import TldwCli

        # Create app instance
        app = TldwCli()
        assert app is not None

        # Check title (using TITLE constant)
        assert app.TITLE is not None
        assert "tldw chatbook" in app.TITLE


class TestConfiguration:
    """Smoke tests for configuration."""

    @private_profile_test
    def test_config_loading(self, request):
        """Test that configuration can be loaded."""
        from tldw_chatbook.config import get_cli_setting, settings

        # Check that settings is loaded
        assert settings is not None

        # Check a basic setting using the correct API
        theme = get_cli_setting("theme", default="dark")
        # Theme might not be configured, just check it's a string if it exists
        assert isinstance(theme, (str, type(None)))

    @private_profile_test
    def test_paths_exist(self, request):
        """Test that required paths are set up."""
        from tldw_chatbook.config import (
            get_chachanotes_db_path,
            get_media_db_path,
            get_prompts_db_path,
            get_user_data_dir,
        )

        # Check paths are defined
        assert get_chachanotes_db_path() is not None
        assert get_media_db_path() is not None
        assert get_prompts_db_path() is not None
        assert get_user_data_dir() is not None


class TestSecurity:
    """Smoke tests for security features."""

    def test_path_validation(self):
        """Test path validation security."""
        from tldw_chatbook.Utils.path_validation import validate_path

        # Test valid path
        with tempfile.TemporaryDirectory() as tmpdir:
            valid_path = validate_path("test.txt", tmpdir)
            assert valid_path is not None

            # Test path traversal attempt
            with pytest.raises(ValueError):
                validate_path("../../../etc/passwd", tmpdir)

    def test_sql_validation(self):
        """Test SQL identifier validation."""
        from tldw_chatbook.DB.sql_validation import (
            validate_identifier,
            validate_table_name,
        )

        # Valid identifiers
        assert validate_identifier("users") is True
        assert validate_identifier("user_data") is True

        # Invalid identifiers (validate_identifier returns False, not raises)
        assert validate_identifier("users; DROP TABLE users;") is False
        assert validate_identifier("users'") is False

        # Test table name validation
        assert validate_table_name("conversations", "chachanotes") is True
        assert validate_table_name("invalid_table", "chachanotes") is False


class TestRAGFunctionality:
    """Smoke tests for RAG functionality."""

    @private_profile_test
    def test_rag_service_initialization(self, request):
        """Test that RAG service can be initialized."""
        try:
            from tldw_chatbook.RAG_Search.simplified.config import (
                create_config_for_testing,
            )
            from tldw_chatbook.RAG_Search.simplified.rag_service import RAGService

            # Use the supported deterministic backend: a smoke test must not
            # download the production model merely because extras are installed.
            config = create_config_for_testing()
            with RAGService(config) as service:
                assert service is not None

        except ImportError:
            pytest.skip("RAG dependencies not installed")

    @private_profile_test
    def test_chunking_service(self, request):
        """Test text chunking functionality."""
        from tldw_chatbook.RAG_Search.chunking_service import ChunkingService

        service = ChunkingService()

        # Test basic chunking with proper overlap settings
        text = "This is a test. " * 100  # Long text
        # Set overlap to be less than chunk_size
        chunks = service.chunk_text(text, chunk_size=100, chunk_overlap=20)

        assert len(chunks) >= 1  # At least one chunk
        # Check that chunks exist and have text
        assert all("text" in chunk for chunk in chunks)
        assert all(isinstance(chunk["text"], str) for chunk in chunks)


class TestOptionalFeatures:
    """Smoke tests for optional features."""

    def test_optional_dependencies(self):
        """Test optional dependency detection."""
        from tldw_chatbook.Utils.optional_deps import DEPENDENCIES_AVAILABLE

        # Check that DEPENDENCIES_AVAILABLE is a dict
        assert isinstance(DEPENDENCIES_AVAILABLE, dict)

        # Check some common dependencies
        for dep in ["torch", "embeddings_rag", "chromadb"]:
            assert dep in DEPENDENCIES_AVAILABLE
            assert isinstance(DEPENDENCIES_AVAILABLE[dep], bool)

    def test_metrics_initialization(self):
        """Test metrics system initialization."""
        from tldw_chatbook.Metrics.metrics import log_counter, log_histogram

        # Test basic metric recording
        log_counter("test_counter", 1, {"env": "test"})
        log_histogram("test_duration", 1.5, {"operation": "test"})
        # Should not raise exceptions


# Quick test runner for smoke tests only
if __name__ == "__main__":
    pytest.main([__file__, "-v", "--tb=short"])
