"""Learning-repository transaction tests (TASK-36949.2), kept hypothesis-free.

They live apart from ``test_study_functionality.py``, whose property tests
import ``hypothesis`` at module level, so a PR lane that installs no
hypothesis can collect them (TASK-41039).
"""

import contextlib
import gc
import shutil
import sqlite3
import weakref

import pytest

from tldw_chatbook.DB.ChaChaNotes_DB import CharactersRAGDB, CharactersRAGDBError


@pytest.fixture
def client_id():
    return "test_study_client"


@pytest.fixture
def db_path(tmp_path):
    return tmp_path / "test_study_db.sqlite"


@pytest.fixture
def db_instance(db_path, client_id, chachanotes_template_db):
    shutil.copyfile(chachanotes_template_db, db_path)
    db = CharactersRAGDB(db_path, client_id)
    try:
        yield db
    finally:
        db.close_connection()


class TestLearningRepositoryTransactions:
    """TASK-36949.2: learning writes join CharactersRAGDB's own transaction."""

    @staticmethod
    def _committed_deck_names(db_path):
        """Read decks through a second connection: it sees committed rows only."""
        with contextlib.closing(sqlite3.connect(db_path)) as reader:
            return {row[0] for row in reader.execute("SELECT name FROM decks")}

    def test_repository_is_cached_and_bound_to_the_database(self, db_instance):
        assert db_instance.learning is db_instance.learning
        assert db_instance.learning.db is db_instance

    def test_write_inside_outer_transaction_commits_with_it(self, db_instance, db_path):
        with db_instance.transaction():
            deck_id = db_instance.learning.create_deck("Joined")
            assert "Joined" not in self._committed_deck_names(db_path)
        assert "Joined" in self._committed_deck_names(db_path)
        assert db_instance.learning.get_deck(deck_id)["name"] == "Joined"

    def test_write_inside_outer_transaction_rolls_back_with_it(self, db_instance):
        learning = db_instance.learning
        deck_id = learning.create_deck("Kept")
        card_ids = []
        with pytest.raises(RuntimeError):
            with db_instance.transaction():
                learning.create_deck("Doomed")
                card_ids.append(
                    learning.create_flashcard(
                        {"deck_id": deck_id, "front": "Q", "back": "A"}
                    )
                )
                learning.update_flashcard_review(card_ids[0], 4)
                raise RuntimeError("abort outer transaction")
        assert learning.get_flashcard(card_ids[0]) is None
        assert learning.get_deck(deck_id)["card_count"] == 0
        assert [deck["name"] for deck in learning.list_decks()] == ["Kept"]
        assert db_instance.managed_transaction_depth() == 0

    @staticmethod
    def _fresh_db(db_path, client_id, template):
        shutil.copyfile(template, db_path)
        return CharactersRAGDB(db_path, client_id)

    def test_dropped_database_is_freed_without_the_cycle_collector(
        self, db_path, client_id, chachanotes_template_db
    ):
        """Reading db.learning must not tie the db into a cycle only gc can free."""
        db = self._fresh_db(db_path, client_id, chachanotes_template_db)
        assert db.learning.list_decks() == []
        alive = weakref.ref(db)
        gc_was_enabled = gc.isenabled()
        gc.disable()
        try:
            del db
            assert alive() is None
        finally:
            if gc_was_enabled:
                gc.enable()

    def test_repository_of_a_freed_database_fails_clearly(
        self, db_path, client_id, chachanotes_template_db
    ):
        db = self._fresh_db(db_path, client_id, chachanotes_template_db)
        learning = db.learning
        del db
        gc.collect()
        with pytest.raises(CharactersRAGDBError, match="no longer exists"):
            learning.list_decks()

    def test_characters_rag_db_keeps_no_learning_members(self):
        from tldw_chatbook.DB.learning_repository import LearningRepository

        moved = {name for name in vars(LearningRepository) if not name.startswith("__")}
        assert "create_deck" in moved and "_DUE_FLASHCARDS_SQL" in moved
        assert sorted(moved & set(dir(CharactersRAGDB))) == []
