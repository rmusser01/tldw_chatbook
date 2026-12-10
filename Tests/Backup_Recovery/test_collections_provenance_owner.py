"""Populated, source-bound Collections v4 provenance migration outcomes."""

import json
import sqlite3
from contextlib import closing
from pathlib import Path
from threading import Event

import pytest

from tldw_chatbook.DB.Library_Collections_DB import LibraryCollectionsDB
from tldw_chatbook.DB.recovery_core import core_adapters


def _adapter():
    return next(a for a in core_adapters() if a.owner_id == "db.library_collections")


def _legacy(path):
    fixture = json.loads(
        (Path(__file__).parent / "fixtures/collections_v4.json").read_text()
    )
    with closing(sqlite3.connect(path)) as connection:
        for statement in fixture["ddl"]:
            connection.execute(statement)
        connection.execute("INSERT INTO schema_version VALUES (4)")
        connection.execute(
            "INSERT INTO library_collections (collection_id,name,created_at,updated_at) VALUES ('collection', 'Before upgrade', '2000-01-01', '2000-01-02')"
        )
        connection.execute("""INSERT INTO collection_capture_items
            (authority_key,capture_id,submitted_url,canonical_url,domain,title,status,favorite,
             processing_state,created_at,updated_at,revision)
            VALUES ('local:test','captured','http://intranet/article',
            'http://intranet/article','intranet','Original','saved',0,'failed',
            '2000-01-01','2000-01-02',7)""")
        connection.execute(
            "INSERT INTO collection_capture_tags VALUES ('local:test',1,'science','Science')"
        )
        connection.execute(
            "INSERT INTO collection_capture_item_tags VALUES ('local:test','captured',1)"
        )
        connection.commit()
        return _snapshot(connection)


def _snapshot(connection):
    tables = (
        "library_collections",
        "collection_capture_items",
        "collection_capture_tags",
        "collection_capture_item_tags",
    )
    return {
        table: (
            [r[1] for r in connection.execute(f"PRAGMA table_info({table})")],
            connection.execute(f"SELECT * FROM {table}").fetchall(),
        )
        for table in tables
    }


def _preserved(connection, before):
    for table, (columns, rows) in before.items():
        projection = ",".join(f'"{column}"' for column in columns)
        assert (
            connection.execute(f"SELECT {projection} FROM {table}").fetchall() == rows
        )
    assert connection.execute(
        "SELECT url_provenance FROM collection_capture_items"
    ).fetchall() == [("unknown",)]
    assert connection.execute("SELECT MAX(version) FROM schema_version").fetchone() == (
        7,
    )
    assert connection.execute("PRAGMA foreign_key_check").fetchall() == []


@pytest.mark.parametrize("route", ["runtime", "installed"])
def test_populated_v4_migrates_and_reopens_without_inventing_authority(tmp_path, route):
    from tldw_chatbook.Backup_Recovery.sqlite_validation import validate_candidate

    path = tmp_path / "collections.sqlite"
    before = _legacy(path)
    assert _adapter().validate(path) == ()
    if route == "installed":
        assert validate_candidate(_adapter(), path, Event(), migrate=True) == ()
    for _ in range(2):
        db = LibraryCollectionsDB(path)
        try:
            with db.connection() as connection:
                # Native row factory belongs to the store; comparison preserves it.
                for table, (columns, rows) in before.items():
                    projection = ",".join(f'"{column}"' for column in columns)
                    assert [
                        tuple(r)
                        for r in connection.execute(f"SELECT {projection} FROM {table}")
                    ] == rows
                assert (
                    connection.execute(
                        "SELECT url_provenance FROM collection_capture_items"
                    ).fetchone()[0]
                    == "unknown"
                )
        finally:
            db.close()
        with closing(sqlite3.connect(path)) as connection:
            _preserved(connection, before)
        assert _adapter().validate(path) == ()


def test_v4_runtime_failure_rolls_back_provenance_and_original_history(
    tmp_path, monkeypatch
):
    path = tmp_path / "collections.sqlite"
    _legacy(path)
    with closing(sqlite3.connect(path)) as connection:
        before = list(connection.iterdump())
    acquired = []
    original = LibraryCollectionsDB._get_connection

    def capture(self):
        connection = original(self)
        acquired.append(connection)
        return connection

    with monkeypatch.context() as patch:
        patch.setattr(LibraryCollectionsDB, "_get_connection", capture)
        patch.setattr(
            LibraryCollectionsDB,
            "_REVIEW_SET_SCHEMA_DDL",
            ("SELECT missing_after_provenance",),
        )
        try:
            with pytest.raises(sqlite3.Error):
                LibraryCollectionsDB(path)
        finally:
            for connection in acquired:
                connection.close()
    with closing(sqlite3.connect(path)) as connection:
        assert list(connection.iterdump()) == before
    db = LibraryCollectionsDB(path)
    db.close()
    assert _adapter().validate(path) == ()


@pytest.mark.parametrize("damage", ["future", "empty", "hybrid", "foreign_column"])
def test_installed_collections_refuses_unproven_lineage_without_mutation(
    tmp_path, damage
):
    from tldw_chatbook.Backup_Recovery.sqlite_validation import validate_candidate

    path = tmp_path / "collections.sqlite"
    _legacy(path)
    with closing(sqlite3.connect(path)) as connection:
        connection.execute(
            {
                "future": "UPDATE schema_version SET version=8",
                "empty": "DELETE FROM schema_version",
                "hybrid": "UPDATE schema_version SET version=5",
                "foreign_column": "ALTER TABLE collection_capture_items ADD COLUMN foreign_field TEXT",
            }[damage]
        )
        connection.commit()
        before = list(connection.iterdump())
    assert validate_candidate(_adapter(), path, Event(), migrate=True)
    with closing(sqlite3.connect(path)) as connection:
        assert list(connection.iterdump()) == before


def test_collections_native_capture_relocation_keeps_migrated_unknown_and_history(
    tmp_path, monkeypatch
):
    from Tests.Backup_Recovery.test_core_owners import application_authority
    from tldw_chatbook.Backup_Recovery.models import StorageItem

    source = tmp_path / "collections.sqlite"
    expected = _legacy(source)
    db = LibraryCollectionsDB(source)
    db.close()
    before = source.read_bytes()
    stage = tmp_path / "stage"
    stage.mkdir(mode=0o700)
    authority = application_authority(tmp_path, source, monkeypatch)
    adapter = _adapter()
    destination = stage / "snapshot.sqlite"
    item = StorageItem(
        "db.library_collections",
        "profile:test:db.library_collections",
        source,
        "included",
        (),
    )
    with (
        authority.maintenance(("core", "bootstrap.unbound"), 1) as session,
        session.capture_scope((source,), stage),
    ):
        adapter.capture(item, destination, Event())
        assert adapter.validate(destination) == ()
        adapter.relocate(destination, {"unused": tmp_path / "new-path"})
    assert source.read_bytes() == before
    with closing(sqlite3.connect(destination)) as connection:
        _preserved(connection, expected)


@pytest.mark.parametrize("lineage", ["fresh-v5", "migrated-v5"])
def test_detached_v5_upgrades_without_binding_or_queuing_existing_captures(
    tmp_path, lineage
):
    from tldw_chatbook.Backup_Recovery.sqlite_validation import validate_candidate
    from tldw_chatbook.DB.recovery_core_schema import COLLECTIONS_V4_TO_V5_SQL

    path = tmp_path / "collections.sqlite"
    if lineage == "migrated-v5":
        expected = _legacy(path)
        with closing(sqlite3.connect(path)) as conn:
            for statement in COLLECTIONS_V4_TO_V5_SQL:
                conn.execute(statement)
            conn.commit()
    else:
        with closing(sqlite3.connect(path)) as conn:
            for statement in (
                *LibraryCollectionsDB._LEGACY_SCHEMA_DDL,
                *LibraryCollectionsDB._CAPTURE_SCHEMA_DDL,
                *LibraryCollectionsDB._REVIEW_SET_SCHEMA_DDL,
            ):
                conn.execute(statement)
            conn.execute("INSERT INTO schema_version VALUES (5)")
            conn.execute("""INSERT INTO collection_capture_items
                (authority_key,capture_id,submitted_url,canonical_url,status,favorite,processing_state,created_at,updated_at)
                VALUES ('local:test','capture','https://example.org/','https://example.org/','archived',1,'ready','2000-01-01','2000-01-02')""")
            conn.commit()
            expected = _snapshot(conn)

    adapter = _adapter()
    assert adapter.validate(path) == ()
    assert validate_candidate(adapter, path, Event(), migrate=True) == ()
    with closing(sqlite3.connect(path)) as conn:
        _preserved(conn, expected)
        assert conn.execute(
            "SELECT COUNT(*) FROM reading_bookmark_bindings"
        ).fetchone() == (0,)
        assert conn.execute(
            "SELECT COUNT(*) FROM reading_bookmark_records"
        ).fetchone() == (0,)
    db = LibraryCollectionsDB(path)
    db.close()
    assert adapter.validate(path) == ()


def test_backup_and_native_reopen_preserve_bookmark_and_content_selection_sends_and_reviews(
    tmp_path, monkeypatch
):
    from Tests.Backup_Recovery.test_core_owners import application_authority
    from tldw_chatbook.Backup_Recovery.models import StorageItem
    from tldw_chatbook.Library.collections_capture_models import (
        CapturePageRequest,
        CaptureSaveRequest,
    )
    from tldw_chatbook.Library.reading_content_owner import ReadingContentOwner
    from tldw_chatbook.Library.collections_capture_repository import (
        CollectionsCaptureRepository,
    )
    from tldw_chatbook.Library.reading_bookmark_owner import ReadingBookmarkOwner

    source = tmp_path / "collections.sqlite"
    db = LibraryCollectionsDB(source)
    repo = CollectionsCaptureRepository(db, authority_key="local:test")
    owner = ReadingBookmarkOwner(repo, "selected-home", lambda: None)
    owner.bind()
    detail = repo.save_capture(
        CaptureSaveRequest(
            repo.authority_key, "https://example.org/", freeform_note="Local note"
        )
    ).capture
    first = owner.outgoing(detail.identity.capture_id)
    owner.acknowledge(first, "first-head")
    repo.update_capture(
        detail.identity, expected_revision=detail.revision, changes={"favorite": True}
    )
    in_flight = owner.outgoing(detail.identity.capture_id)
    content = ReadingContentOwner(owner, "separate device confirmation")
    content.enable()
    search = repo.create_saved_search(
        "Field notes", CapturePageRequest(repo.authority_key, search="arrival")
    )
    search_key = "saved_search:" + search.search_id
    pending_search = content.outgoing(search_key)
    unknown = {
        "v": 1,
        "kind": "saved_search",
        "name": "Unimplemented",
        "created_at": "2026-04-01",
        "query": {"v": 9, "future": {"order": ["a", "b"]}},
    }
    import uuid

    assert content.apply(str(uuid.uuid4()), "future head", unknown) == "held"
    reviews = content.reviews()
    db.close()
    stage = tmp_path / "stage"
    stage.mkdir(mode=0o700)
    destination = stage / "restored.sqlite"
    authority = application_authority(tmp_path, source, monkeypatch)
    adapter = _adapter()
    item = StorageItem(
        "db.library_collections",
        "profile:test:db.library_collections",
        source,
        "included",
        (),
    )
    with (
        authority.maintenance(("core", "bootstrap.unbound"), 1) as session,
        session.capture_scope((source,), stage),
    ):
        adapter.capture(item, destination, Event())
        assert adapter.validate(destination) == ()
        adapter.relocate(destination, {"unused": tmp_path / "relocated"})
    destination_profile = tmp_path / "restored-profile"
    destination_profile.mkdir(mode=0o700)
    application_authority(destination_profile, destination, monkeypatch)
    restored_db = LibraryCollectionsDB(destination)
    try:
        restored = CollectionsCaptureRepository(
            restored_db, authority_key=repo.authority_key
        )
        with pytest.raises(ValueError, match="reading_binding_changed"):
            ReadingBookmarkOwner(restored, "other-home", lambda: None).bind()
        resumed = ReadingBookmarkOwner(restored, "selected-home", lambda: None)
        assert resumed.outgoing(detail.identity.capture_id) == in_flight
        resumed.acknowledge(in_flight, "second-head")
        assert resumed.outgoing(detail.identity.capture_id) is None
        assert restored.get_detail(detail.identity).favorite
        restored_content = ReadingContentOwner(resumed, "separate device confirmation")
        assert restored_content.selected()
        assert not ReadingContentOwner(resumed, "new device confirmation").selected()
        assert restored_content.outgoing(search_key) == pending_search
        assert restored_content.reviews() == reviews
        restored_content.acknowledge(pending_search, "search head")
        assert restored_content.outgoing(search_key) is None
    finally:
        restored_db.close()


@pytest.mark.parametrize("route", ["native", "detached_restore"])
def test_populated_v6_bookmark_enrollment_upgrades_without_enrolling_content(
    tmp_path, route
):
    from tldw_chatbook.Backup_Recovery.sqlite_validation import validate_candidate
    from tldw_chatbook.DB.recovery_core_schema import (
        COLLECTIONS_V4_TO_V5_SQL,
        COLLECTIONS_V5_TO_V6_SQL,
    )
    from tldw_chatbook.Library.collections_capture_repository import (
        CollectionsCaptureRepository,
    )
    from tldw_chatbook.Library.reading_bookmark_owner import ReadingBookmarkOwner
    from tldw_chatbook.Library.reading_content_owner import ReadingContentOwner

    path = tmp_path / "old-library.sqlite"
    _legacy(path)
    with closing(sqlite3.connect(path)) as conn:
        for statement in (*COLLECTIONS_V4_TO_V5_SQL, *COLLECTIONS_V5_TO_V6_SQL):
            conn.execute(statement)
        conn.execute(
            "INSERT INTO reading_bookmark_bindings VALUES('local:test','existing-home')"
        )
        conn.execute(
            "INSERT INTO reading_bookmark_records(authority_key,local_id,portable_id,head,acknowledged_hash) "
            "VALUES('local:test','captured','33760cc4-3c85-40df-83ea-36a738b9910c','existing-head','old-digest')"
        )
        conn.execute(
            "INSERT INTO reading_bookmark_rows VALUES('local:test','captured')"
        )
        conn.commit()
    if route == "detached_restore":
        assert validate_candidate(_adapter(), path, Event(), migrate=True) == ()
    db = LibraryCollectionsDB(path)
    try:
        repo = CollectionsCaptureRepository(db, authority_key="local:test")
        bookmarks = ReadingBookmarkOwner(repo, "existing-home", lambda: None)
        assert not ReadingContentOwner(bookmarks, "old-device").selected()
        with db.read_transaction() as conn:
            assert (
                conn.execute("SELECT head FROM reading_bookmark_records").fetchone()[0]
                == "existing-head"
            )
            assert (
                conn.execute("SELECT COUNT(*) FROM reading_content_records").fetchone()[
                    0
                ]
                == 0
            )
    finally:
        db.close()
    assert _adapter().validate(path) == ()
