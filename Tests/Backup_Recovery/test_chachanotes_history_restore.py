"""Detached restore must choose a migration by the installed historical catalog."""

from contextlib import closing
import sqlite3
from threading import Event
from unittest.mock import patch

import pytest

from Tests.DB.fixtures import chachanotes_old_files as old_files
from Tests.DB.fixtures.chachanotes_histories import CHAT, NOTE, copy_history
from Tests.DB.fixtures.subscriptions_v3 import remove_clock_columns
from tldw_chatbook.Backup_Recovery import sqlite_validation as validation
from tldw_chatbook.DB.recovery_core import core_adapters

pytestmark = pytest.mark.bootstrap_profile


def _owner():
    return next(a for a in core_adapters() if a.owner_id == "db.chachanotes.primary")


@pytest.mark.parametrize(
    ("history", "version"),
    [("dev", 91), ("dev", 92)] + [("checkpoint", v) for v in range(91, 98)],
)
def test_detached_upgrade_preserves_populated_original_history(
    tmp_path, history, version
):
    from tldw_chatbook.Backup_Recovery.detached_layout import _normalize_sqlite
    from tldw_chatbook.DB.ChaChaNotes_DB import CharactersRAGDB
    from tldw_chatbook.DB.recovery_core_schema import CHACHANOTES_V101_SCHEMAS

    source = copy_history(tmp_path / "original.db", history, version)
    if history == "checkpoint" and version >= 96:
        with closing(sqlite3.connect(source)) as original, original:
            original.execute(
                "INSERT INTO chat_sync_intents(domain,object_id,local_version,operation,payload_json,"
                "conversation_id,request_json,client_sequence) VALUES (?,?,?,?,?,?,?,?)",
                (
                    "chat.conversation",
                    CHAT,
                    3,
                    "upsert",
                    '{"title":"Pending"}',
                    CHAT,
                    '{"request":7}',
                    7,
                ),
            )
    before = source.read_bytes()
    assert _owner().validate(source) == ()
    candidate = tmp_path / "staged.db"
    _normalize_sqlite(_owner(), source, candidate, Event())
    assert validation.validated_schema_version(_owner(), candidate, Event()) == version
    assert (
        validation.validate_candidate(_owner(), candidate, Event(), migrate=True) == ()
    )

    with closing(sqlite3.connect(candidate)) as restored:
        catalog = tuple(
            row[0]
            for row in restored.execute(
                "SELECT sql FROM sqlite_schema WHERE sql IS NOT NULL ORDER BY type,name"
            )
        )
        assert catalog in CHACHANOTES_V101_SCHEMAS
        assert restored.execute("SELECT version FROM db_schema_version").fetchone() == (
            101,
        )
        assert restored.execute("PRAGMA foreign_key_check").fetchall() == []
        assert restored.execute(
            "SELECT COUNT(*) FROM notes_fts WHERE notes_fts MATCH 'fixture'"
        ).fetchone() == (1,)
        assert restored.execute(
            "SELECT client_envelope_id, object_id, object_revision FROM note_sync_replica_receipts"
        ).fetchall() == (
            [("fixture-envelope", NOTE, 3)] if history == "checkpoint" else []
        )
        assert restored.execute(
            "SELECT conversation_id,revision,overrides_json FROM console_tool_override_preferences"
        ).fetchall() == ([(CHAT, 4, "{}")] if (history, version) == ("dev", 92) else [])
        assert restored.execute(
            "SELECT request_json,client_sequence FROM chat_sync_intents"
        ).fetchall() == (
            [('{"request":7}', 7)] if history == "checkpoint" and version >= 96 else []
        )

    reopened = CharactersRAGDB(candidate, "restore-test")
    try:
        assert reopened.get_note_by_id(NOTE)["content"] == "fixture body"
        assert reopened.get_conversation_by_id(CHAT)["title"] == "fixture chat"
    finally:
        reopened.close()
    assert before == source.read_bytes()


@pytest.mark.parametrize(
    ("name", "version"),
    [(name, version) for name in old_files.OLD_FILES for version in (76, 101)]
    + [("release-0.1.8.0-v17", version) for version in (84, 92, 97)],
)
def test_upgraded_earlier_file_can_be_backed_up_and_restored(
    tmp_path, monkeypatch, name, version
):
    """Tables that keep their earlier layout pass the checks of a backup and a restore."""
    from tldw_chatbook.Backup_Recovery.detached_layout import _normalize_sqlite
    from tldw_chatbook.DB.ChaChaNotes_DB import CharactersRAGDB

    source = old_files.copy_old_file(tmp_path / "chats.db", name)
    with monkeypatch.context() as earlier:
        earlier.setattr(CharactersRAGDB, "_CURRENT_SCHEMA_VERSION", version)
        CharactersRAGDB(source, old_files.CLIENT).close()
    before = source.read_bytes()
    assert _owner().validate(source) == ()
    candidate = tmp_path / "staged.db"
    _normalize_sqlite(_owner(), source, candidate, Event())
    assert validation.validated_schema_version(_owner(), candidate, Event()) == version
    assert (
        validation.validate_candidate(_owner(), candidate, Event(), migrate=True) == ()
    )
    assert before == source.read_bytes()

    restored = CharactersRAGDB(candidate, old_files.CLIENT)
    try:
        messages = restored.get_messages_for_conversation(old_files.CHAT)
        assert [message["content"] for message in messages] == [
            "Where is the lighthouse?",
            "On the north shore.",
        ]
        assert restored.get_note_by_id(old_files.NOTE)["content"] == (
            "body of the old note"
        )
    finally:
        restored.close()


@pytest.mark.parametrize("damage", ["mixed", "wrong_stamp", "partial"])
def test_unrecognized_history_refuses_before_candidate_ddl(
    tmp_path, monkeypatch, damage
):
    path = copy_history(tmp_path / "unknown.db", "checkpoint", 92)
    with closing(sqlite3.connect(path)) as candidate, candidate:
        if damage == "mixed":
            from tldw_chatbook.DB.chachanotes_history import DEV_SCRIPTS

            candidate.executescript(DEV_SCRIPTS[1].read_text(encoding="utf-8"))
        elif damage == "wrong_stamp":
            candidate.execute("UPDATE db_schema_version SET version=91")
        else:
            candidate.execute("DROP TABLE note_sync_publish_intents")
    before = path.read_bytes()
    attempted = []
    original = validation._Restrictions.authorize

    def observe(self, *args):
        if self.migrating and args[0] in (
            sqlite3.SQLITE_ALTER_TABLE,
            sqlite3.SQLITE_CREATE_TABLE,
            sqlite3.SQLITE_DROP_TRIGGER,
            sqlite3.SQLITE_UPDATE,
            sqlite3.SQLITE_INSERT,
            sqlite3.SQLITE_DELETE,
        ):
            attempted.append(args)
        return original(self, *args)

    monkeypatch.setattr(validation._Restrictions, "authorize", observe)
    assert validation.validate_candidate(_owner(), path, Event(), migrate=True) == (
        "unsupported_schema_version"
        if damage == "wrong_stamp"
        else "unsupported_schema",
    )
    assert attempted == []
    assert before == path.read_bytes()


def test_interrupted_convergence_rolls_back_completed_file_and_retries(
    tmp_path, monkeypatch
):
    path = copy_history(tmp_path / "interrupted.db", "checkpoint", 97)
    before = path.read_bytes()
    original = validation._Restrictions.authorize
    rebuilt = []

    def interrupt(self, action, name, table, database, source):
        if self.migrating:
            if action == sqlite3.SQLITE_CREATE_TRIGGER:
                rebuilt.append(name)
            if (
                action == sqlite3.SQLITE_CREATE_TABLE
                and name == "console_tool_override_preferences"
            ):
                return sqlite3.SQLITE_DENY
        return original(self, action, name, table, database, source)

    with monkeypatch.context() as fault:
        fault.setattr(validation._Restrictions, "authorize", interrupt)
        assert validation.validate_candidate(_owner(), path, Event(), migrate=True) == (
            "sqlite_validation_unavailable",
        )
    assert "console_trace_surface_replacements_lineage" in rebuilt
    assert path.read_bytes() == before
    assert validation.validated_schema_version(_owner(), path, Event()) == 97
    assert validation.validate_candidate(_owner(), path, Event(), migrate=True) == ()


@pytest.mark.parametrize(
    ("history", "version"),
    [
        ("dev-opened-checkpoint", 91),
        ("checkpoint-opened-dev", 91),
        ("checkpoint-opened-dev", 92),
    ],
)
def test_catalogs_written_by_the_other_historical_constructor_are_refused(
    tmp_path, history, version
):
    path = copy_history(tmp_path / "cross-open.db", history, version)
    before = path.read_bytes()
    assert _owner().validate(path) == ("unsupported_schema",)
    assert validation.validate_candidate(_owner(), path, Event(), migrate=True) == (
        "unsupported_schema",
    )
    assert path.read_bytes() == before


@pytest.mark.parametrize(
    ("history", "version", "subscriptions"),
    [("common", 90, 2), ("dev", 92, 3), ("checkpoint", 91, 2), ("checkpoint", 97, 3), ("dev", 92, 4)],
)
def test_shared_subscriptions_and_chachanotes_migrate_together(
    tmp_path, history, version, subscriptions
):
    from tldw_chatbook.DB.Subscriptions_DB import SubscriptionsDB
    from tldw_chatbook.DB.recovery_operations import (
        recovery_adapters,
        subscriptions_chachanotes_history,
    )

    path = tmp_path / "shared.db"
    if history == "common":
        from Tests.ChaChaNotesDB.historical_bootstrap import chachanotes_db_at_version

        with chachanotes_db_at_version(path, version) as product:
            note_id = product.add_note("Before the fork", "fixture body")
    else:
        copy_history(path, history, version)
        note_id = NOTE
    SubscriptionsDB(path).close()
    with closing(sqlite3.connect(path)) as conn, conn:
        if subscriptions < 4:
            remove_clock_columns(conn)
            conn.execute("UPDATE schema_version SET version=?", (subscriptions,))
        if subscriptions == 2:
            conn.execute("DROP INDEX idx_subscriptions_source")
        conn.execute(
            "INSERT INTO subscriptions(name,type,source) VALUES (?,?,?)",
            ("Saved feed", "rss", "https://example.org/feed"),
        )
    owner = next(a for a in recovery_adapters() if a.owner_id == "db.subscriptions")
    assert validation.validated_schema_version(owner, path, Event()) == subscriptions
    assert validation.validate_candidate(owner, path, Event(), migrate=True) == ()
    with closing(sqlite3.connect(path)) as conn:
        assert conn.execute("SELECT MAX(version) FROM schema_version").fetchone() == (
            4,
        )
        assert conn.execute("SELECT version FROM db_schema_version").fetchone() == (101,)
        schema = tuple(
            row[0]
            for row in conn.execute(
                "SELECT sql FROM sqlite_schema WHERE sql IS NOT NULL ORDER BY type,name"
            )
        )
        assert subscriptions_chachanotes_history(101, schema) == "merged"
        assert conn.execute(
            "SELECT name FROM subscriptions WHERE source='https://example.org/feed'"
        ).fetchone() == ("Saved feed",)
        assert conn.execute(
            "SELECT content FROM notes WHERE id=?", (note_id,)
        ).fetchone() == ("fixture body",)
    first = path.read_bytes()
    assert validation.validate_candidate(owner, path, Event(), migrate=True) == ()
    assert path.read_bytes() == first


@pytest.mark.parametrize(
    ("history", "version", "shared"), [("dev", 92, False), ("checkpoint", 97, True)]
)
def test_real_manual_note_links_survive_detached_restore(
    tmp_path, history, version, shared
):
    from tldw_chatbook.Backup_Recovery.detached_layout import _normalize_sqlite
    from tldw_chatbook.DB.ChaChaNotes_DB import CharactersRAGDB
    from tldw_chatbook.DB.Subscriptions_DB import SubscriptionsDB
    from tldw_chatbook.DB.recovery_operations import recovery_adapters
    from tldw_chatbook.Notes.Notes_Library import NotesInteropService

    source = copy_history(tmp_path / "linked.db", history, version)
    with patch.object(CharactersRAGDB, "_CURRENT_SCHEMA_VERSION", version):
        db = CharactersRAGDB(source, "graph-owner")
        service = NotesInteropService(tmp_path, "graph-owner", global_db_to_use=db)
        try:
            target = db.add_note("A related note", "links survive restore")
            edge = service.create_note_link(
                "graph-owner",
                NOTE,
                target,
                directed=True,
                metadata={"label": "see also"},
            )
        finally:
            service.close_all_user_connections()
            db.close_connection()
    owner = _owner()
    if shared:
        SubscriptionsDB(source).close()
        owner = next(a for a in recovery_adapters() if a.owner_id == "db.subscriptions")
    candidate = tmp_path / "staged.db"
    assert owner.validate(source) == ()
    _normalize_sqlite(owner, source, candidate, Event())
    assert validation.validate_candidate(owner, candidate, Event(), migrate=True) == ()
    with closing(sqlite3.connect(candidate)) as restored:
        assert restored.execute("SELECT version FROM db_schema_version").fetchone() == (
            101,
        )
    db = CharactersRAGDB(candidate, "read-graph")
    service = NotesInteropService(tmp_path, "graph-owner", global_db_to_use=db)
    try:
        assert service.list_note_links("graph-owner", center_note_id=target) == [edge]
    finally:
        service.close_all_user_connections()
        db.close_connection()
    with closing(sqlite3.connect(source)) as damaged, damaged:
        damaged.execute("PRAGMA journal_mode=DELETE")
        damaged.execute("DROP INDEX idx_local_note_graph_links_from")
    original = source.read_bytes()
    assert validation.validate_candidate(owner, source, Event(), migrate=True) == (
        "unsupported_schema",
    )
    assert source.read_bytes() == original


def test_native_shared_history_requires_matching_watchlist_stamp(tmp_path):
    from tldw_chatbook.DB.ChaChaNotes_DB import SchemaError
    from tldw_chatbook.DB.Subscriptions_DB import SubscriptionsDB
    from tldw_chatbook.DB.chachanotes_history import installed_history

    path = copy_history(tmp_path / "clock.db", "dev", 92)
    SubscriptionsDB(path).close()
    with closing(sqlite3.connect(path)) as conn:
        assert installed_history(conn, 92) == "dev"
        conn.execute("UPDATE schema_version SET version=3")
        with pytest.raises(SchemaError):
            installed_history(conn, 92)
        remove_clock_columns(conn)
        assert installed_history(conn, 92) == "dev"
        conn.execute("UPDATE schema_version SET version=4")
        with pytest.raises(SchemaError):
            installed_history(conn, 92)


def test_shared_restore_failure_rolls_back_both_version_stores(tmp_path, monkeypatch):
    from tldw_chatbook.DB.Subscriptions_DB import SubscriptionsDB
    from tldw_chatbook.DB.recovery_operations import recovery_adapters

    path = copy_history(tmp_path / "interrupted.db", "checkpoint", 97)
    SubscriptionsDB(path).close()
    with closing(sqlite3.connect(path)) as candidate, candidate:
        candidate.execute("PRAGMA journal_mode=DELETE")
        remove_clock_columns(candidate)
        candidate.execute("DROP INDEX idx_subscriptions_source")
        candidate.execute("UPDATE schema_version SET version=2")
    owner = next(a for a in recovery_adapters() if a.owner_id == "db.subscriptions")
    before = path.read_bytes()
    original = validation._Restrictions.authorize
    reached = []

    def interrupt(self, action, name, table, database, source):
        if (
            self.migrating
            and action == sqlite3.SQLITE_CREATE_TABLE
            and name == "console_tool_override_preferences"
        ):
            reached.append(self.migration_owner)
            return sqlite3.SQLITE_DENY
        return original(self, action, name, table, database, source)

    with monkeypatch.context() as fault:
        fault.setattr(validation._Restrictions, "authorize", interrupt)
        assert validation.validate_candidate(owner, path, Event(), migrate=True) == (
            "sqlite_validation_unavailable",
        )
    assert reached == ["db.chachanotes.primary"]
    assert path.read_bytes() == before
    assert validation.validated_schema_version(owner, path, Event()) == 2
    assert validation.validate_candidate(owner, path, Event(), migrate=True) == ()


def test_note_graph_catalog_with_a_repeated_declaration_is_unrecognized():
    from tldw_chatbook.DB.recovery_core_schema import (
        CHACHANOTES_V92_SCHEMAS,
        chachanotes_history,
        with_note_graph,
        without_note_graph,
    )
    from tldw_chatbook.DB.recovery_operations import (
        _SUBSCRIPTIONS_TOOL_OVERRIDES_V92_SCHEMAS,
        subscriptions_chachanotes_history,
    )

    for base, classify in (
        (CHACHANOTES_V92_SCHEMAS[0], chachanotes_history),
        (
            _SUBSCRIPTIONS_TOOL_OVERRIDES_V92_SCHEMAS[0],
            subscriptions_chachanotes_history,
        ),
    ):
        graph = with_note_graph(base)
        declaration = next(sql for sql in graph if sql not in base)
        repeated = graph + (declaration,)
        assert without_note_graph(repeated) is repeated
        assert classify(92, repeated) is None
