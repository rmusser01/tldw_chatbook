"""Current-dev integration keeps divergent feature storage inert."""

import gzip
import hashlib
import sqlite3
from contextlib import closing
from pathlib import Path

import pytest

from Tests.ChaChaNotesDB.historical_bootstrap import chachanotes_db_at_version
from tldw_chatbook.DB.ChaChaNotes_DB import CharactersRAGDB, SchemaError

FIXTURE = Path(__file__).parents[1] / "fixtures" / "document_editing" / "published_feature81.db.gz"


def _logical_state(path):
    with closing(sqlite3.connect(path)) as connection:
        return tuple(connection.iterdump())


@pytest.mark.parametrize("live_wal", [False, True])
def test_published_feature81_refuses_before_logical_migration(tmp_path, live_wal):
    """Removing the admission guard would migrate a different version81 lineage."""
    payload = gzip.decompress(FIXTURE.read_bytes())
    assert hashlib.sha256(payload).hexdigest() == "8dec8e36b3f6dd9d8ef3196b39e42be4ea50ce3b4753ef25ae26100b28aedf44"
    path = tmp_path / "feature81.db"
    path.write_bytes(payload)
    path.chmod(0o600)
    with closing(sqlite3.connect(path)) as held:
        assert held.execute("SELECT version FROM db_schema_version").fetchone() == (81,)
        assert held.execute("SELECT name FROM sqlite_schema WHERE name='console_response_rule_bindings'").fetchone() is None
        if live_wal:
            held.execute("PRAGMA wal_autocheckpoint=0")
            held.execute("UPDATE notes SET content=? WHERE id='feature-note'", ("key: WAL source  \r\n",))
            held.commit()
            assert Path(str(path) + "-wal").stat().st_size > 0
        before = _logical_state(path)
        opened = None
        try:
            with pytest.raises(SchemaError, match="unreleased structured Notes"):
                opened = CharactersRAGDB(path, client_id="current-guard")
        finally:
            if opened is not None:
                opened.close_connection()
        assert _logical_state(path) == before


@pytest.mark.parametrize("version,live_wal", [(81, False), (80, True)])
def test_native_historical_lineage_still_upgrades(tmp_path, version, live_wal):
    path = tmp_path / "native.db"
    with chachanotes_db_at_version(path, version) as db:
        assert "content_language" not in {row[1] for row in db.get_connection().execute("PRAGMA table_info(notes)")}
        if version == 81:
            assert db.get_connection().execute("SELECT name FROM sqlite_schema WHERE name='console_response_rule_bindings'").fetchone() is not None
        db.get_connection().execute("INSERT INTO notes(id,title,content,client_id) VALUES(?,?,?,?)", ("native-note", "  Native  ", "source  \r\n", "native"))
        db.get_connection().commit()
    with closing(sqlite3.connect(path)) as held:
        if live_wal:
            held.execute("PRAGMA wal_autocheckpoint=0")
            held.execute("UPDATE notes SET content='live WAL source' WHERE id='native-note'")
            held.commit()
            assert Path(str(path) + "-wal").stat().st_size > 0
        db = CharactersRAGDB(path, client_id="current-native")
        try:
            assert db._get_db_version(db.get_connection()) == 93
            note = db.get_note_by_id("native-note")
            assert note["content"] == ("live WAL source" if live_wal else "source  \r\n")
            assert note["content_language"] is None
            assert db.get_connection().execute("SELECT name FROM sqlite_schema WHERE name='console_response_rule_bindings'").fetchone() is not None
        finally:
            db.close_connection()


def test_native92_source_language_and_strict_recovery_upgrade(tmp_path):
    from threading import Event
    from tldw_chatbook.Backup_Recovery.sqlite_validation import validate_candidate
    from tldw_chatbook.DB.recovery_core import core_adapters
    from tldw_chatbook.DB.ChaChaNotes_DB import InputError

    path = tmp_path / "native92.db"
    source = '\ufeffkey: 9007199254740993\r\n# source  \r\n'
    historical_backup = tmp_path / "native92-backup.db"
    with chachanotes_db_at_version(path, 92) as db:
        assert "content_language" not in {row[1] for row in db.get_connection().execute("PRAGMA table_info(notes)")}
        db.get_connection().execute("INSERT INTO notes(id,title,content,client_id) VALUES(?,?,?,?)", ("old-note", "  Exact title  ", source, "native92"))
        db.get_connection().commit()
        assert db.backup_database(str(historical_backup))
    db = CharactersRAGDB(path, client_id="language93")
    try:
        assert db.get_note_by_id("old-note")["content"] == source
        assert db.get_note_by_id("old-note")["content_language"] is None
        note = db.add_note(title="  New title  ", content=source, content_language="future/mode")
        db.update_note(note, {"content": source + "x"}, expected_version=1)
        assert db.get_note_by_id(note)["content_language"] == "future/mode"
        db.update_note(note, {"content_language": None}, expected_version=2)
        with pytest.raises(InputError):
            db.update_note(note, {"content_language": ""}, expected_version=3)
        assert (db.get_note_by_id(note)["title"], db.get_note_by_id(note)["content_language"], db.get_note_by_id(note)["version"]) == ("  New title  ", None, 3)
        backup = tmp_path / "language-backup.db"
        assert db.backup_database(str(backup))
    finally:
        db.close_connection()
    owner = next(a for a in core_adapters() if a.owner_id == "db.chachanotes.primary")
    assert validate_candidate(owner, historical_backup, Event(), migrate=False) == ()
    assert validate_candidate(owner, historical_backup, Event(), migrate=True) == ()
    with closing(sqlite3.connect(historical_backup)) as connection:
        assert connection.execute("SELECT content,content_language FROM notes WHERE id='old-note'").fetchone() == (source, None)
        assert connection.execute("SELECT version FROM db_schema_version").fetchone() == (93,)
        connection.execute("CREATE TABLE unrecognized(value TEXT)")
        connection.commit()
    assert validate_candidate(owner, historical_backup, Event(), migrate=False) == ("unsupported_schema",)
    assert validate_candidate(owner, backup, Event(), migrate=False) == ()
    assert validate_candidate(owner, backup, Event(), migrate=True) == ()
    restored = CharactersRAGDB(backup, client_id="restored93")
    try:
        assert restored.get_note_by_id("old-note")["content"] == source
    finally:
        restored.close_connection()


@pytest.mark.parametrize("subscription_version", [2, 3])
def test_shared_subscription_catalog_keeps_exact_note_language(tmp_path, subscription_version):
    import json
    from threading import Event
    from tldw_chatbook.Backup_Recovery.sqlite_validation import validate_candidate
    from tldw_chatbook.DB.Subscriptions_DB import SubscriptionsDB
    from tldw_chatbook.DB.recovery_operations import recovery_adapters

    path = tmp_path / "shared.db"
    subscriptions = SubscriptionsDB(path)
    subscriptions.add_subscription("Historical source", "rss", "https://example.invalid/feed")
    subscriptions.close()
    notes = CharactersRAGDB(path, client_id="shared-language")
    source = "\ufeffkey: 9007199254740993\r\n# source  \r\n"
    note_id = notes.add_note(title="Source", content=source, content_language="future/mode")
    notes.close_connection()
    # ADR-207 v2/v3 have identical installed DDL; only the provenance data step differs.
    with closing(sqlite3.connect(path)) as connection, connection:
        connection.execute("UPDATE schema_version SET version=?", (subscription_version,))
        connection.execute("UPDATE subscriptions SET processing_options=?", ('{"keep":"literal"}',))
    owner = next(a for a in recovery_adapters() if a.owner_id == "db.subscriptions")
    assert validate_candidate(owner, path, Event(), migrate=False) == ()
    assert validate_candidate(owner, path, Event(), migrate=True) == ()
    with closing(sqlite3.connect(path)) as connection:
        assert connection.execute("SELECT version FROM schema_version").fetchone() == (3,)
        assert connection.execute("SELECT content,content_language FROM notes WHERE id=?", (note_id,)).fetchone() == (source, "future/mode")
        options = json.loads(connection.execute("SELECT processing_options FROM subscriptions").fetchone()[0])
        assert options == ({"keep": "literal", "url_provenance": "unknown"} if subscription_version == 2 else {"keep": "literal"})
        connection.execute("CREATE TABLE unrecognized(value TEXT)")
        connection.commit()
    assert validate_candidate(owner, path, Event(), migrate=False) == ("unsupported_schema",)
