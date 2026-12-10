"""Verify an existing Notes library can be restored across the replica migration."""

from contextlib import closing
import sqlite3
from threading import Event

import pytest

from Tests.ChaChaNotesDB.historical_bootstrap import chachanotes_db_at_version
from tldw_chatbook.Backup_Recovery.sqlite_validation import validate_candidate
from tldw_chatbook.DB.private_sqlite import copy_private_sqlite
from tldw_chatbook.DB.recovery_core import core_adapters
from tldw_chatbook.DB.ChaChaNotes_DB import CharactersRAGDB

pytestmark = pytest.mark.bootstrap_profile


def test_restore_v90_library_preserves_note_without_claiming_replica_ownership(tmp_path):
    source = tmp_path / "old.sqlite"
    with chachanotes_db_at_version(source, 90) as db:
        note_id = db.add_note("Unlinked note", "  [example](local)\n")
    before = source.read_bytes()
    candidate = tmp_path / "restored.sqlite"
    copy_private_sqlite("recovery.core.chachanotes", source, candidate)
    owner = next(a for a in core_adapters() if a.owner_id == "db.chachanotes.primary")

    assert validate_candidate(owner, candidate, Event(), migrate=True) == ()
    with closing(sqlite3.connect(candidate)) as restored:
        assert restored.execute(
            "SELECT version FROM db_schema_version WHERE schema_name = 'rag_char_chat_schema'"
        ).fetchone() == (CharactersRAGDB._CURRENT_SCHEMA_VERSION,)
        assert restored.execute(
            "SELECT title, content, conversation_id, message_id FROM notes WHERE id = ?",
            (note_id,),
        ).fetchone() == ("Unlinked note", "  [example](local)\n", None, None)
        assert restored.execute("SELECT COUNT(*) FROM note_sync_replica_heads").fetchone() == (0,)
    assert source.read_bytes() == before


@pytest.mark.parametrize(
    ("action", "name", "owner", "database", "source"),
    [
        (sqlite3.SQLITE_ALTER_TABLE, "main", "messages", None, None),
        (sqlite3.SQLITE_DELETE, "notes", None, "main", None),
        (sqlite3.SQLITE_UPDATE, "notes", "title", "main", None),
        (sqlite3.SQLITE_CREATE_TABLE, "note_sync_replica_heads", None, "temp", None),
        (sqlite3.SQLITE_CREATE_TABLE, "note_sync_replica_heads", None, "main", "trigger"),
        (sqlite3.SQLITE_CREATE_INDEX, "sqlite_autoindex_note_sync_replica_rows_1",
         "note_sync_replica_heads", "main", None),
    ],
)
def test_replica_schema_step_is_limited_to_its_installed_tables(action, name, owner, database, source):
    from tldw_chatbook.Backup_Recovery.sqlite_validation import _Restrictions

    with closing(sqlite3.connect(":memory:")) as connection:
        guard = _Restrictions(connection)
        guard.migrating = True
        guard.migration_owner = "db.chachanotes.primary"
        guard.notes_replica_migration = True
        assert guard.authorize(action, name, owner, database, source) == sqlite3.SQLITE_DENY


@pytest.mark.asyncio
async def test_recovered_publication_keeps_original_database_generation_and_pending_request(tmp_path):
    from Tests.Sync_Interop.test_notes_publication import Transport, publisher

    source = tmp_path / "source.sqlite"
    client = Transport()
    client.fail = True
    from Tests.DB.fixtures.chachanotes_histories import copy_history

    copy_history(source, "checkpoint", 92)
    with chachanotes_db_at_version(source, 92) as db:
        writer = publisher(db, client)
        writer.attach_writer(last_server_sequence=0)
        note_id = db.add_note("Draft", "preserve whitespace  ")
        with pytest.raises(TimeoutError):
            await writer.push_next()
        snapshot = tuple(db.get_connection().execute(
            "SELECT local_note_id, payload_json, request_json FROM note_sync_publish_intents"
        ).fetchone())
        assert snapshot[0] == note_id and all(snapshot[1:])

    before = source.read_bytes()
    candidate = tmp_path / "restored.sqlite"
    copy_private_sqlite("recovery.core.chachanotes", source, candidate)
    owner = next(a for a in core_adapters() if a.owner_id == "db.chachanotes.primary")
    assert validate_candidate(owner, candidate, Event(), migrate=True) == ()
    with chachanotes_db_at_version(candidate, CharactersRAGDB._CURRENT_SCHEMA_VERSION) as restored:
        with pytest.raises(PermissionError, match="source reconciliation"):
            publisher(restored, client).attach_writer(last_server_sequence=0)
        assert tuple(restored.get_connection().execute(
            "SELECT local_note_id, payload_json, request_json FROM note_sync_publish_intents"
        ).fetchone()) == snapshot
        assert restored.get_note_by_id(note_id)["content"] == "preserve whitespace  "
    assert source.read_bytes() == before
    assert len(client.requests) == 1


@pytest.mark.parametrize(
    ("action", "name", "owner", "database", "source"),
    [
        (sqlite3.SQLITE_ALTER_TABLE, "main", "notes", None, None),
        (sqlite3.SQLITE_UPDATE, "note_sync_publish_bindings", "source_ino", "main", None),
        (sqlite3.SQLITE_DELETE, "note_sync_publish_intents", None, "main", None),
        (sqlite3.SQLITE_CREATE_TABLE, "note_sync_replica_heads", None, "main", None),
        (sqlite3.SQLITE_CREATE_TABLE, "note_sync_publish_objects", None, "temp", None),
        (sqlite3.SQLITE_CREATE_TABLE, "note_sync_publish_intents", None, "main", "trigger"),
        (sqlite3.SQLITE_CREATE_INDEX, "sqlite_autoindex_note_sync_publish_objects_1",
         "note_sync_publish_intents", "main", None),
    ],
)
def test_publication_step_cannot_change_content_or_rebind_generation(action, name, owner, database, source):
    from tldw_chatbook.Backup_Recovery.sqlite_validation import _Restrictions

    with closing(sqlite3.connect(":memory:")) as connection:
        guard = _Restrictions(connection)
        guard.migrating = True
        guard.migration_owner = "db.chachanotes.primary"
        guard.notes_publication_migration = True
        assert guard.authorize(action, name, owner, database, source) == sqlite3.SQLITE_DENY


def test_review_schema_step_only_creates_its_exact_witness_table():
    from tldw_chatbook.Backup_Recovery.sqlite_validation import _Restrictions

    with closing(sqlite3.connect(":memory:")) as connection:
        guard = _Restrictions(connection)
        guard.migrating = True
        guard.migration_owner = "db.chachanotes.primary"
        guard.notes_review_migration = True
        table = "note_sync_collision_reviews"
        assert guard.authorize(sqlite3.SQLITE_CREATE_TABLE, table, None, "main", None) == sqlite3.SQLITE_OK
        for operation in (
            (sqlite3.SQLITE_INSERT, table, None, "main", None),
            (sqlite3.SQLITE_UPDATE, table, "choice", "main", None),
            (sqlite3.SQLITE_CREATE_TABLE, "notes", None, "main", None),
            (sqlite3.SQLITE_CREATE_TABLE, table, None, "main", "trigger"),
            (sqlite3.SQLITE_CREATE_INDEX, f"sqlite_autoindex_{table}_1", "notes", "main", None),
        ):
            assert guard.authorize(*operation) == sqlite3.SQLITE_DENY


def test_first_link_recovery_step_cannot_publish_or_rebind_a_recovered_library():
    from tldw_chatbook.Backup_Recovery.sqlite_validation import _Restrictions

    with closing(sqlite3.connect(":memory:")) as connection:
        guard = _Restrictions(connection)
        guard.migrating = True
        guard.migration_owner = "db.chachanotes.primary"
        guard.notes_first_link_migration = True
        for table in ("note_sync_first_links", "note_sync_first_link_changes", "note_sync_first_link_purges"):
            assert guard.authorize(sqlite3.SQLITE_CREATE_TABLE, table, None, "main", None) == sqlite3.SQLITE_OK
            assert guard.authorize(sqlite3.SQLITE_INSERT, table, None, "main", None) == sqlite3.SQLITE_DENY
        for operation in (
            (sqlite3.SQLITE_UPDATE, "note_sync_first_links", "phase", "main", None),
            (sqlite3.SQLITE_UPDATE, "note_sync_publish_bindings", "source_dev", "main", None),
            (sqlite3.SQLITE_CREATE_INDEX, "sqlite_autoindex_note_sync_first_link_changes_1",
             "note_sync_publish_intents", "main", None),
            (sqlite3.SQLITE_CREATE_TABLE, "note_sync_first_links", None, "main", "trigger"),
        ):
            assert guard.authorize(*operation) == sqlite3.SQLITE_DENY


def test_isolated_profile_restore_quarantines_enrolled_notes_before_first_offline_read(tmp_path):
    """Publish an actual older archive after deletion and open its normal offline Notes reader."""
    from Tests.Backup_Recovery.test_home_citation_retirement import _run
    from Tests.Backup_Recovery.test_isolated_restore import _DATA_RESTORE, _SEED

    seed = _SEED + """
from Tests.Sync_Interop.test_notes_purge_store import attached
from Tests.Sync_Interop.test_notes_publication import Transport
from Tests.Sync_Interop.test_notes_replica_repository import envelope, replica
notes = CharactersRAGDB(root/'notes.db', 'original-installation')
writer, store = attached(notes, Transport())
assert replica(notes).apply_note_envelope(envelope())['status'] == 'applied'
notes.close_connection()
"""
    purge = """
from pathlib import Path
from Tests.Sync_Interop.test_notes_purge_store import attached, barrier
from Tests.Sync_Interop.test_notes_publication import Transport
from tldw_chatbook.DB.ChaChaNotes_DB import CharactersRAGDB
notes = CharactersRAGDB(Path.home()/'seed'/'notes.db','original-installation')
writer, store = attached(notes, Transport())
store.apply_barrier(barrier())
assert notes.get_note_by_id('note-1') is None
notes.close_connection()
"""
    read = """
from pathlib import Path
import json
from tldw_chatbook.Backup_Recovery.isolated_restore import select_profile
descriptor=json.loads((Path.home()/'launch.json').read_text())
select_profile(descriptor['profile'],Path(descriptor['control']))
from tldw_chatbook.Backup_Recovery.storage_admission import admit_startup
admit_startup()
from tldw_chatbook import config
from tldw_chatbook.DB.ChaChaNotes_DB import CharactersRAGDB, CharactersRAGDBError
notes=CharactersRAGDB(config.get_chachanotes_db_path(),config.CLI_APP_CLIENT_ID)
try:
    notes.get_note_by_id('note-1')
except CharactersRAGDBError as e:
    assert 'reconcil' in str(e)
else:
    raise AssertionError('An unreconciled isolated profile displayed a restored Note')
notes.close_connection()
"""
    # _DATA_RESTORE takes the snapshot before publishing its independent profile. Each
    # subsequent subprocess uses the original or restored configuration explicitly.
    verify = """
for script in (PURGE,READ):
    checked = subprocess.run([sys.executable,'-c',script], capture_output=True,text=True,timeout=45)
    assert checked.returncode==0, checked.stderr[-2500:]
"""
    _run(tmp_path,"data","isolated",script="SEED="+repr(seed)+"\nPURGE="+repr(purge)+"\nREAD="+repr(read)+"\n"+_DATA_RESTORE+verify,timeout=145)
