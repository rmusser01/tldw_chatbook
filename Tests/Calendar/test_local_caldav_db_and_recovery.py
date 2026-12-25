"""Tests for LocalCalendarDB schema v1 -> v2 migration, CalDAV CRUD, and recovery."""

from __future__ import annotations

import sqlite3
from pathlib import Path

import pytest

from tldw_chatbook.Calendar_Interop.errors import (
    CalendarNotFound,
    CalendarValidationError,
)
from tldw_chatbook.Calendar_Interop.local_calendar_db import (
    LocalCalendarDB,
    SCHEMA_VERSION,
)
from tldw_chatbook.Calendar_Interop.recovery import recovery_adapters

# Frozen copy of the shipped v1 schema DDL (mirrors recovery.py v1 tuple verbatim).
_V1_DDL: tuple[str, ...] = (
    """
    CREATE TABLE IF NOT EXISTS local_calendar_schema_meta (
        key TEXT PRIMARY KEY,
        value TEXT NOT NULL
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS calendars (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        tenant_id TEXT NOT NULL DEFAULT 'local',
        owner_user_id INTEGER NOT NULL DEFAULT 1,
        org_id INTEGER,
        name TEXT NOT NULL,
        description TEXT,
        color TEXT,
        timezone TEXT NOT NULL DEFAULT 'UTC',
        visibility TEXT NOT NULL DEFAULT 'private',
        default_reminder_policy_json TEXT,
        rbac_policy_ref TEXT,
        archived_at TEXT,
        created_at TEXT NOT NULL,
        updated_at TEXT NOT NULL
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS calendar_memberships (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        calendar_id INTEGER NOT NULL REFERENCES calendars(id) ON DELETE CASCADE,
        principal_type TEXT NOT NULL,
        principal_id TEXT NOT NULL,
        role TEXT NOT NULL,
        created_at TEXT NOT NULL,
        updated_at TEXT NOT NULL,
        UNIQUE(calendar_id, principal_type, principal_id)
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS calendar_items (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        calendar_id INTEGER NOT NULL REFERENCES calendars(id) ON DELETE CASCADE,
        kind TEXT NOT NULL CHECK (kind IN ('event', 'todo')),
        source_owner TEXT NOT NULL DEFAULT 'tldw',
        provider_owned INTEGER NOT NULL DEFAULT 0,
        title TEXT NOT NULL,
        description TEXT,
        location TEXT,
        start_at TEXT,
        end_at TEXT,
        due_at TEXT,
        timezone TEXT,
        all_day INTEGER NOT NULL DEFAULT 0,
        status TEXT NOT NULL DEFAULT 'confirmed',
        local_tags_json TEXT NOT NULL DEFAULT '[]',
        metadata_json TEXT NOT NULL DEFAULT '{}',
        external_binding_id INTEGER,
        source_uid TEXT,
        source_etag TEXT,
        source_ctag TEXT,
        source_updated_at TEXT,
        copied_from_item_id INTEGER REFERENCES calendar_items(id) ON DELETE SET NULL,
        linked_projection_type TEXT,
        linked_projection_id TEXT,
        deleted_at TEXT,
        remote_deleted_at TEXT,
        created_at TEXT NOT NULL,
        updated_at TEXT NOT NULL
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS calendar_recurrences (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        calendar_item_id INTEGER NOT NULL UNIQUE REFERENCES calendar_items(id) ON DELETE CASCADE,
        rrule TEXT,
        rdate_json TEXT,
        exdate_json TEXT,
        timezone TEXT,
        created_at TEXT NOT NULL,
        updated_at TEXT NOT NULL
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS calendar_annotations (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        calendar_item_id INTEGER NOT NULL REFERENCES calendar_items(id) ON DELETE CASCADE,
        author_user_id INTEGER NOT NULL,
        body TEXT NOT NULL,
        tags_json TEXT NOT NULL DEFAULT '[]',
        deleted_at TEXT,
        created_at TEXT NOT NULL,
        updated_at TEXT NOT NULL
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS calendar_links (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        calendar_item_id INTEGER NOT NULL REFERENCES calendar_items(id) ON DELETE CASCADE,
        target_type TEXT NOT NULL,
        target_id TEXT NOT NULL,
        label TEXT,
        url TEXT,
        metadata_json TEXT NOT NULL DEFAULT '{}',
        created_at TEXT NOT NULL,
        updated_at TEXT NOT NULL
    )
    """,
    """
    CREATE INDEX IF NOT EXISTS idx_calendars_owner_active
        ON calendars(tenant_id, owner_user_id, archived_at, id)
    """,
    """
    CREATE INDEX IF NOT EXISTS idx_calendar_memberships_calendar
        ON calendar_memberships(calendar_id, id)
    """,
    """
    CREATE UNIQUE INDEX IF NOT EXISTS ux_calendar_items_external_source
        ON calendar_items(external_binding_id, source_uid)
        WHERE external_binding_id IS NOT NULL AND source_uid IS NOT NULL
    """,
    """
    CREATE INDEX IF NOT EXISTS idx_calendar_items_calendar_window
        ON calendar_items(calendar_id, deleted_at, remote_deleted_at, start_at, due_at)
    """,
    """
    CREATE INDEX IF NOT EXISTS idx_calendar_items_copied_from
        ON calendar_items(copied_from_item_id)
    """,
    """
    CREATE INDEX IF NOT EXISTS idx_calendar_annotations_item
        ON calendar_annotations(calendar_item_id, deleted_at, id)
    """,
    """
    CREATE UNIQUE INDEX IF NOT EXISTS ux_calendar_annotations_tag_overlay
        ON calendar_annotations(calendar_item_id, author_user_id)
        WHERE body = '' AND deleted_at IS NULL
    """,
    """
    CREATE INDEX IF NOT EXISTS idx_calendar_links_item
        ON calendar_links(calendar_item_id, id)
    """,
    """
    CREATE INDEX IF NOT EXISTS idx_calendar_links_target
        ON calendar_links(target_type, target_id)
    """,
)


def _create_populated_v1_db(db_path: Path) -> None:
    ts = "2026-12-01T10:00:00+00:00"
    conn = sqlite3.connect(str(db_path))
    try:
        conn.execute("PRAGMA foreign_keys = ON")
        for stmt in _V1_DDL:
            conn.execute(stmt)
        conn.execute(
            "INSERT INTO local_calendar_schema_meta(key, value) VALUES ('schema_version', '1')"
        )
        conn.execute(
            """
            INSERT INTO calendars (
                tenant_id, owner_user_id, name, timezone, visibility, created_at, updated_at
            ) VALUES ('local', 1, 'Legacy Personal', 'America/Los_Angeles', 'private', ?, ?)
            """,
            (ts, ts),
        )
        cal_id = conn.execute("SELECT id FROM calendars").fetchone()[0]
        conn.execute(
            """
            INSERT INTO calendar_memberships (
                calendar_id, principal_type, principal_id, role, created_at, updated_at
            ) VALUES (?, 'user', '1', 'owner', ?, ?)
            """,
            (cal_id, ts, ts),
        )
        conn.execute(
            """
            INSERT INTO calendar_items (
                calendar_id, kind, source_owner, provider_owned, title, start_at, end_at,
                timezone, local_tags_json, metadata_json, created_at, updated_at
            ) VALUES (?, 'event', 'tldw', 0, 'Legacy Standup', '2026-12-08T17:00:00+00:00',
                      '2026-12-08T17:30:00+00:00', 'America/Los_Angeles', '["legacy"]', '{}', ?, ?)
            """,
            (cal_id, ts, ts),
        )
        item_id = conn.execute("SELECT id FROM calendar_items").fetchone()[0]
        conn.execute(
            """
            INSERT INTO calendar_recurrences (
                calendar_item_id, rrule, timezone, created_at, updated_at
            ) VALUES (?, 'FREQ=DAILY', 'America/Los_Angeles', ?, ?)
            """,
            (item_id, ts, ts),
        )
        conn.execute(
            """
            INSERT INTO calendar_annotations (
                calendar_item_id, author_user_id, body, tags_json, created_at, updated_at
            ) VALUES (?, 1, 'Legacy note', '["keep"]', ?, ?)
            """,
            (item_id, ts, ts),
        )
        conn.execute(
            """
            INSERT INTO calendar_annotations (
                calendar_item_id, author_user_id, body, tags_json, created_at, updated_at
            ) VALUES (?, 1, '', '["overlay"]', ?, ?)
            """,
            (item_id, ts, ts),
        )
        conn.execute(
            """
            INSERT INTO calendar_links (
                calendar_item_id, target_type, target_id, label, metadata_json, created_at, updated_at
            ) VALUES (?, 'note', 'note-legacy', 'Agenda', '{}', ?, ?)
            """,
            (item_id, ts, ts),
        )
        conn.commit()
    finally:
        conn.close()


def _sqlite_schema_sql(db_path: Path) -> tuple[str, ...]:
    conn = sqlite3.connect(str(db_path))
    try:
        rows = conn.execute(
            "SELECT sql FROM sqlite_schema WHERE sql IS NOT NULL ORDER BY type, name"
        ).fetchall()
        return tuple(row[0] for row in rows)
    finally:
        conn.close()


def _schema_version_value(db_path: Path) -> str:
    conn = sqlite3.connect(str(db_path))
    try:
        row = conn.execute(
            "SELECT value FROM local_calendar_schema_meta WHERE key = 'schema_version'"
        ).fetchone()
        assert row is not None
        return str(row[0])
    finally:
        conn.close()


def test_fresh_db_initializes_v2_and_passes_recovery_validation(tmp_path):
    assert SCHEMA_VERSION == 2
    db_path = tmp_path / "tldw_chatbook_calendar.db"
    db = LocalCalendarDB(db_path)
    try:
        with db.connection() as conn:
            assert conn.execute("PRAGMA foreign_key_check").fetchall() == []
            row = conn.execute(
                "SELECT value FROM local_calendar_schema_meta WHERE key = 'schema_version'"
            ).fetchone()
            assert row["value"] == "2"
            tables = {
                r["name"]
                for r in conn.execute(
                    "SELECT name FROM sqlite_schema WHERE type = 'table'"
                ).fetchall()
            }
            assert {
                "external_calendar_accounts",
                "external_calendar_bindings",
                "calendar_sync_events",
            }.issubset(tables)
            indexes = {
                r["name"]
                for r in conn.execute(
                    "SELECT name FROM sqlite_schema WHERE type = 'index'"
                ).fetchall()
            }
            assert {
                "idx_external_calendar_accounts_owner",
                "idx_external_calendar_bindings_account",
                "idx_external_calendar_bindings_calendar",
                "ux_external_calendar_bindings_active",
                "idx_calendar_sync_events_binding",
            }.issubset(indexes)
    finally:
        db.close()

    adapter = recovery_adapters()[0]
    assert adapter.versions == (1, 2)
    assert adapter.validate(db_path) == ()


def test_v1_backup_db_remains_valid_for_recovery_adapter(tmp_path):
    v1_path = tmp_path / "legacy_v1_calendar.db"
    _create_populated_v1_db(v1_path)

    adapter = recovery_adapters()[0]
    assert adapter.validate(v1_path) == ()


def test_v1_db_migrates_cleanly_to_v2_and_matches_fresh_schema(tmp_path):
    fresh_path = tmp_path / "fresh_v2.db"
    fresh = LocalCalendarDB(fresh_path)
    fresh.close()

    v1_path = tmp_path / "migrated_v1.db"
    _create_populated_v1_db(v1_path)

    adapter = recovery_adapters()[0]
    assert adapter.validate(v1_path) == ()

    migrated = LocalCalendarDB(v1_path)
    try:
        assert _schema_version_value(v1_path) == "2"
        calendars = migrated.list_calendars()
        assert len(calendars) == 1
        assert calendars[0].name == "Legacy Personal"
        cal_id = calendars[0].id
        assert len(migrated.list_memberships(cal_id)) == 1
        items = migrated.list_items_in_window(
            [cal_id],
            "2026-12-08T00:00:00+00:00",
            "2026-12-09T00:00:00+00:00",
        )
        assert [i.title for i in items] == ["Legacy Standup"]
        item_id = items[0].id
        assert items[0].local_tags == ["legacy"]
        assert migrated.list_recurrences_for_items([item_id])[item_id].rrule == "FREQ=DAILY"
        assert [a.body for a in migrated.list_annotations(item_id)] == ["Legacy note"]
        assert migrated.list_tag_overlays_for_items([item_id], author_user_id=1)[item_id][0].tags == [
            "overlay"
        ]
        assert [link.target_id for link in migrated.list_links(item_id)] == ["note-legacy"]
        with migrated.connection() as conn:
            assert conn.execute("PRAGMA foreign_key_check").fetchall() == []
    finally:
        migrated.close()

    assert _sqlite_schema_sql(v1_path) == _sqlite_schema_sql(fresh_path)
    assert adapter.validate(v1_path) == ()


@pytest.mark.parametrize("bad_version", ["99", "0", "not-an-int"])
def test_opening_unknown_or_invalid_schema_version_fails_closed(tmp_path, bad_version):
    db_path = tmp_path / f"bad_{bad_version}.db"
    _create_populated_v1_db(db_path)
    conn = sqlite3.connect(str(db_path))
    try:
        conn.execute(
            "UPDATE local_calendar_schema_meta SET value = ? WHERE key = 'schema_version'",
            (bad_version,),
        )
        conn.commit()
    finally:
        conn.close()

    schema_before = _sqlite_schema_sql(db_path)
    with pytest.raises(CalendarValidationError):
        LocalCalendarDB(db_path)

    assert _schema_version_value(db_path) == bad_version
    assert _sqlite_schema_sql(db_path) == schema_before


def test_account_binding_and_sync_event_crud(tmp_path):
    db_path = tmp_path / "crud.db"
    db = LocalCalendarDB(db_path)
    try:
        cal = db.create_calendar(name="Imported", timezone="UTC")

        acct = db.create_external_account(
            provider="caldav",
            display_name="Work Radicale",
            server_url="https://cal.example.com/dav/",
            username="alice",
            secret_ref="caldav:" + "a" * 32,
            account_metadata={"note": "primary"},
        )
        assert acct.status == "active"
        assert acct.account_metadata == {"note": "primary"}
        assert db.get_external_account(acct.id).id == acct.id
        assert [a.id for a in db.list_external_accounts()] == [acct.id]

        updated_acct = db.update_external_account(
            acct.id, {"display_name": "Work CalDAV", "status": "verified"}
        )
        assert updated_acct.display_name == "Work CalDAV"
        assert updated_acct.status == "verified"

        with pytest.raises(CalendarValidationError):
            db.update_external_account(acct.id, {"unknown": "x"})
        with pytest.raises(CalendarValidationError):
            db.update_external_account(acct.id, {"status": "bogus"})
        with pytest.raises(CalendarValidationError):
            db.update_external_account(acct.id, {"display_name": None})

        binding = db.create_external_binding(
            account_id=acct.id,
            calendar_id=cal.id,
            remote_calendar_id="https://cal.example.com/dav/alice/work/",
            remote_display_name="Work",
            sync_enabled=True,
            sync_interval_minutes=60,
            lookback_days=90,
            lookahead_days=365,
            provider_capabilities={"supports_vevent": True},
        )
        assert binding.sync_enabled is True
        assert db.get_external_binding(binding.id).id == binding.id
        assert [b.id for b in db.list_external_bindings(account_id=acct.id)] == [binding.id]
        assert [b.id for b in db.list_external_bindings(calendar_id=cal.id)] == [binding.id]

        # Duplicate active binding rejected by unique partial index
        with pytest.raises(CalendarValidationError):
            db.create_external_binding(
                account_id=acct.id,
                calendar_id=cal.id,
                remote_calendar_id="https://cal.example.com/dav/alice/work/",
            )

        # Disabling sets disabled_at; re-enabling clears it
        disabled = db.update_external_binding(binding.id, {"sync_enabled": False})
        assert disabled.sync_enabled is False
        assert disabled.disabled_at is not None
        reenabled = db.update_external_binding(binding.id, {"sync_enabled": True})
        assert reenabled.sync_enabled is True
        assert reenabled.disabled_at is None

        with pytest.raises(CalendarValidationError):
            db.update_external_binding(binding.id, {"sync_enabled": None})
        with pytest.raises(CalendarValidationError):
            db.update_external_binding(binding.id, {"lookback_days": -1})
        with pytest.raises(CalendarValidationError):
            db.update_external_binding(binding.id, {"sync_interval_minutes": 0})

        # Account-level and binding-level sync events
        ev_verify = db.record_sync_event(
            account_id=acct.id,
            event_type="verify",
            status="succeeded",
            metadata={"http": 207},
        )
        assert ev_verify.binding_id is None
        ev_sync_1 = db.record_sync_event(
            binding_id=binding.id,
            event_type="manual_sync",
            status="succeeded",
            started_at="2026-12-20T10:00:00+00:00",
            finished_at="2026-12-20T10:00:02+00:00",
            items_seen=5,
            items_upserted=3,
            items_tombstoned=1,
            metadata={"partial": False},
        )
        assert ev_sync_1.account_id == acct.id
        ev_sync_2 = db.record_sync_event(
            binding_id=binding.id,
            event_type="auto_sync_on_open",
            status="failed",
            error_message="Network error",
        )
        events = db.list_sync_events(binding.id, limit=1)
        assert [e.id for e in events] == [ev_sync_2.id]
        all_events = db.list_sync_events(binding.id, limit=50)
        assert [e.id for e in all_events] == [ev_sync_2.id, ev_sync_1.id]

        with pytest.raises(CalendarValidationError):
            db.record_sync_event(
                binding_id=binding.id,
                event_type="bad_type",
                status="succeeded",
            )
        with pytest.raises(CalendarValidationError):
            db.record_sync_event(
                binding_id=binding.id,
                event_type="manual_sync",
                status="bad_status",
            )

        # Revoke clears secret_ref and marks status revoked
        revoked = db.revoke_external_account(acct.id)
        assert revoked.status == "revoked"
        assert revoked.revoked_at is not None
        assert revoked.secret_ref is None
        assert db.list_external_accounts(include_revoked=False) == []

        # Soft-deleting binding allows recreating the same remote_calendar_id
        assert db.soft_delete_external_binding(binding.id) is True
        assert db.soft_delete_external_binding(binding.id) is False
        with pytest.raises(CalendarNotFound):
            db.get_external_binding(binding.id)
        replacement = db.create_external_binding(
            account_id=acct.id,
            calendar_id=cal.id,
            remote_calendar_id="https://cal.example.com/dav/alice/work/",
        )
        assert replacement.id != binding.id

        # Soft-deleting account clears secret_ref and cascades soft-delete to bindings
        assert db.soft_delete_external_account(acct.id) is True
        assert db.soft_delete_external_account(acct.id) is False
        with pytest.raises(CalendarNotFound):
            db.get_external_account(acct.id)
        with pytest.raises(CalendarNotFound):
            db.get_external_binding(replacement.id)
        deleted_acct = db.get_external_account(acct.id, include_deleted=True)
        assert deleted_acct.secret_ref is None
        assert deleted_acct.deleted_at is not None

        with db.connection() as conn:
            assert conn.execute("PRAGMA foreign_key_check").fetchall() == []
    finally:
        db.close()

    assert recovery_adapters()[0].validate(db_path) == ()


def test_list_due_external_bindings_filters_eligibility(tmp_path):
    db = LocalCalendarDB(tmp_path / "due.db")
    try:
        cal = db.create_calendar(name="Sync", timezone="UTC")
        active = db.create_external_account(
            provider="caldav",
            display_name="Active",
            server_url="https://a.example.com/dav/",
            status="active",
        )
        verified = db.create_external_account(
            provider="caldav",
            display_name="Verified",
            server_url="https://v.example.com/dav/",
            status="verified",
        )
        reauth = db.create_external_account(
            provider="caldav",
            display_name="Reauth",
            server_url="https://r.example.com/dav/",
            status="reauth_required",
        )
        setup_req = db.create_external_account(
            provider="caldav",
            display_name="Needs Setup",
            server_url="https://s.example.com/dav/",
            secret_ref="recovery:setup_required",
            status="active",
        )
        errored = db.create_external_account(
            provider="caldav",
            display_name="Errored",
            server_url="https://e.example.com/dav/",
            status="error",
        )
        revoked = db.create_external_account(
            provider="caldav",
            display_name="Revoked",
            server_url="https://x.example.com/dav/",
        )
        db.revoke_external_account(revoked.id)

        b_null = db.create_external_binding(
            account_id=active.id,
            calendar_id=cal.id,
            remote_calendar_id="https://a.example.com/dav/1/",
            next_scan_at=None,
        )
        b_past_offset = db.create_external_binding(
            account_id=verified.id,
            calendar_id=cal.id,
            remote_calendar_id="https://v.example.com/dav/2/",
            # 2026-12-20T04:00:00-08:00 == 2026-12-20T12:00:00+00:00 (equal to now)
            next_scan_at="2026-12-20T04:00:00-08:00",
        )
        db.create_external_binding(
            account_id=active.id,
            calendar_id=cal.id,
            remote_calendar_id="https://a.example.com/dav/future/",
            next_scan_at="2026-12-20T12:00:01+00:00",
        )
        db.create_external_binding(
            account_id=active.id,
            calendar_id=cal.id,
            remote_calendar_id="https://a.example.com/dav/disabled/",
            sync_enabled=False,
            next_scan_at=None,
        )
        b_deleted = db.create_external_binding(
            account_id=active.id,
            calendar_id=cal.id,
            remote_calendar_id="https://a.example.com/dav/deleted/",
            next_scan_at=None,
        )
        db.soft_delete_external_binding(b_deleted.id)
        for bad_acct, suffix in (
            (reauth, "reauth"),
            (setup_req, "setup"),
            (errored, "err"),
            (revoked, "rev"),
        ):
            db.create_external_binding(
                account_id=bad_acct.id,
                calendar_id=cal.id,
                remote_calendar_id=f"https://example.com/{suffix}/",
                next_scan_at=None,
            )

        due = db.list_due_external_bindings("2026-12-20T12:00:00+00:00")
        assert [b.id for b in due] == [b_null.id, b_past_offset.id]
    finally:
        db.close()


def test_upsert_preserves_user_data_etags_and_tombstone_rules(tmp_path):
    db = LocalCalendarDB(tmp_path / "sync_items.db")
    try:
        cal = db.create_calendar(name="Remote", timezone="UTC")
        acct = db.create_external_account(
            provider="caldav",
            display_name="Server",
            server_url="https://cal.example.com/dav/",
        )
        b1 = db.create_external_binding(
            account_id=acct.id,
            calendar_id=cal.id,
            remote_calendar_id="https://cal.example.com/dav/c1/",
        )
        b2 = db.create_external_binding(
            account_id=acct.id,
            calendar_id=cal.id,
            remote_calendar_id="https://cal.example.com/dav/c2/",
        )

        # Create non-provider local item in same calendar (must never be tombstoned)
        local_item = db.create_item(
            calendar_id=cal.id,
            kind="event",
            title="Local Meeting",
            start_at="2026-12-10T10:00:00+00:00",
            end_at="2026-12-10T11:00:00+00:00",
        )

        # Insert provider item with recurrence
        ev1 = db.upsert_provider_item(
            binding_id=b1.id,
            source_uid="uid-1",
            title="Initial Title",
            description="v1",
            start_at="2026-12-10T15:00:00+00:00",
            end_at="2026-12-10T16:00:00+00:00",
            timezone="UTC",
            source_etag='"etag-1"',
            source_ctag="ctag-1",
            metadata={"source_href": "/dav/c1/uid-1.ics", "ical_uid": "uid-1"},
            rrule="FREQ=WEEKLY;BYDAY=TH",
            exdate=["2026-12-24T15:00:00+00:00"],
        )
        assert ev1.source_owner == "provider"
        assert ev1.provider_owned is True
        assert db.list_recurrences_for_items([ev1.id])[ev1.id].rrule == "FREQ=WEEKLY;BYDAY=TH"

        # Attach user-owned tags, annotation, tag overlay, and link
        db.update_item(ev1.id, {"local_tags": ["important"]})
        note = db.create_annotation(ev1.id, author_user_id=1, body="Prep slides", tags=["work"])
        db.set_actor_local_tags(ev1.id, author_user_id=1, tags=["focus"])
        link = db.create_link(ev1.id, target_type="note", target_id="n-42", label="Deck")

        # Update provider item: preserves user-owned data, updates provider fields + recurrence
        ev1_updated = db.upsert_provider_item(
            binding_id=b1.id,
            source_uid="uid-1",
            title="Renamed Title",
            description="v2",
            location="Room B",
            start_at="2026-12-10T15:00:00+00:00",
            end_at="2026-12-10T16:30:00+00:00",
            timezone="UTC",
            source_etag='"etag-2"',
            source_ctag="ctag-2",
            metadata={"source_href": "/dav/c1/uid-1.ics", "ical_uid": "uid-1"},
            rrule="FREQ=WEEKLY;BYDAY=TH,FR",
            rdate=["2026-12-15T15:00:00+00:00"],
        )
        assert ev1_updated.id == ev1.id
        assert ev1_updated.title == "Renamed Title"
        assert ev1_updated.description == "v2"
        assert ev1_updated.location == "Room B"
        assert ev1_updated.source_etag == '"etag-2"'
        assert ev1_updated.local_tags == ["important"]
        assert [a.id for a in db.list_annotations(ev1.id)] == [note.id]
        assert db.list_tag_overlays_for_items([ev1.id], author_user_id=1)[ev1.id][0].tags == [
            "focus"
        ]
        assert [lnk.id for lnk in db.list_links(ev1.id)] == [link.id]
        rec = db.list_recurrences_for_items([ev1.id])[ev1.id]
        assert rec.rrule == "FREQ=WEEKLY;BYDAY=TH,FR"
        assert rec.rdate == ["2026-12-15T15:00:00+00:00"]

        # Mismatched calendar_id rejected
        other_cal = db.create_calendar(name="Other", timezone="UTC")
        with pytest.raises(CalendarValidationError):
            db.upsert_provider_item(
                binding_id=b1.id,
                calendar_id=other_cal.id,
                source_uid="uid-bad",
                title="Wrong Cal",
                start_at="2026-12-10T10:00:00+00:00",
            )

        # Additional items for etag and tombstone checks
        ev_override = db.upsert_provider_item(
            binding_id=b1.id,
            source_uid="uid-1::recurrence::2026-12-17T15:00:00+00:00",
            title="Override",
            start_at="2026-12-17T16:00:00+00:00",
            end_at="2026-12-17T17:00:00+00:00",
            source_etag=None,
            metadata={"source_href": "/dav/c1/uid-1.ics"},
        )
        ev_unchanged = db.upsert_provider_item(
            binding_id=b1.id,
            source_uid="uid-unchanged",
            title="Unchanged Multiget",
            start_at="2026-12-12T10:00:00+00:00",
            end_at="2026-12-12T11:00:00+00:00",
            source_etag='"etag-keep"',
            metadata={"source_href": "/dav/c1/unchanged.ics"},
        )
        ev_vanished = db.upsert_provider_item(
            binding_id=b1.id,
            source_uid="uid-vanished",
            title="Vanished Event",
            start_at="2026-12-14T10:00:00+00:00",
            end_at="2026-12-14T11:00:00+00:00",
            source_etag='"etag-gone"',
            metadata={},  # no source_href -> falls back to source_uid in etags map
        )
        ev_outside = db.upsert_provider_item(
            binding_id=b1.id,
            source_uid="uid-outside",
            title="Far Future",
            start_at="2028-06-01T10:00:00+00:00",
            end_at="2028-06-01T11:00:00+00:00",
            source_etag='"etag-future"',
            metadata={"source_href": "/dav/c1/outside.ics"},
        )
        ev_allday_edge = db.upsert_provider_item(
            binding_id=b1.id,
            source_uid="uid-allday-edge",
            title="All-Day At Window End",
            start_at="2026-12-31",
            all_day=True,
            source_etag='"etag-edge"',
            metadata={"source_href": "/dav/c1/edge.ics"},
        )
        ev_ended_series = db.upsert_provider_item(
            binding_id=b1.id,
            source_uid="uid-ended-series",
            title="Ended 2020 Series",
            start_at="2020-01-01T09:00:00+00:00",
            end_at="2020-01-01T09:30:00+00:00",
            source_etag='"etag-old"',
            metadata={"source_href": "/dav/c1/old.ics"},
            rrule="FREQ=DAILY;COUNT=3",
        )
        ev_active_old_series = db.upsert_provider_item(
            binding_id=b1.id,
            source_uid="uid-active-old-series",
            title="Vanished Weekly Series",
            start_at="2020-01-06T09:00:00+00:00",
            end_at="2020-01-06T09:30:00+00:00",
            source_etag='"etag-weekly"',
            metadata={"source_href": "/dav/c1/weekly.ics"},
            rrule="FREQ=WEEKLY;BYDAY=MO",
        )
        ev_other_binding = db.upsert_provider_item(
            binding_id=b2.id,
            source_uid="uid-other",
            title="Other Binding Event",
            start_at="2026-12-14T10:00:00+00:00",
            end_at="2026-12-14T11:00:00+00:00",
            source_etag='"etag-b2"',
            metadata={"source_href": "/dav/c2/other.ics"},
        )

        # Etags map prefers source_href (and non-None etag when shared) with source_uid fallback
        etags = db.list_binding_item_etags(b1.id)
        assert etags == {
            "/dav/c1/uid-1.ics": '"etag-2"',
            "/dav/c1/unchanged.ics": '"etag-keep"',
            "uid-vanished": '"etag-gone"',
            "/dav/c1/outside.ics": '"etag-future"',
            "/dav/c1/edge.ics": '"etag-edge"',
            "/dav/c1/old.ics": '"etag-old"',
            "/dav/c1/weekly.ics": '"etag-weekly"',
        }

        # Tombstone across a >370 day default-style window (455 days)
        tombstoned = db.tombstone_missing_provider_items(
            b1.id,
            seen_source_uids={"uid-1", ev_override.source_uid},
            window_start="2025-10-01T00:00:00+00:00",
            window_end="2026-12-31T00:00:00+00:00",
            now_iso="2026-12-20T12:00:00+00:00",
            preserve_source_hrefs={"/dav/c1/unchanged.ics"},
        )
        assert tombstoned == 2
        assert db.get_item(ev_vanished.id).remote_deleted_at == "2026-12-20T12:00:00+00:00"
        assert (
            db.get_item(ev_active_old_series.id).remote_deleted_at
            == "2026-12-20T12:00:00+00:00"
        )
        assert db.get_item(ev1.id).remote_deleted_at is None
        assert db.get_item(ev_override.id).remote_deleted_at is None
        assert db.get_item(ev_unchanged.id).remote_deleted_at is None
        assert db.get_item(ev_outside.id).remote_deleted_at is None
        assert db.get_item(ev_allday_edge.id).remote_deleted_at is None
        assert db.get_item(ev_ended_series.id).remote_deleted_at is None
        assert db.get_item(ev_other_binding.id).remote_deleted_at is None
        assert db.get_item(local_item.id).remote_deleted_at is None

        # Tombstoned items are excluded from list_binding_item_etags
        assert "uid-vanished" not in db.list_binding_item_etags(b1.id)
        assert "/dav/c1/weekly.ics" not in db.list_binding_item_etags(b1.id)

        # Reappearing UID clears remote_deleted_at
        resurrected = db.upsert_provider_item(
            binding_id=b1.id,
            source_uid="uid-vanished",
            title="Back Again",
            start_at="2026-12-14T10:00:00+00:00",
            end_at="2026-12-14T11:00:00+00:00",
            source_etag='"etag-back"',
        )
        assert resurrected.id == ev_vanished.id
        assert resurrected.remote_deleted_at is None
        assert resurrected.title == "Back Again"
    finally:
        db.close()


def test_secret_ref_validation_rejects_plaintext_without_echoing(tmp_path):
    db = LocalCalendarDB(tmp_path / "secret_ref.db")
    try:
        for bad_ref in ("super-secret-password", "caldav:not-hex", "", "   ", 12345):
            with pytest.raises(CalendarValidationError) as exc_info:
                db.create_external_account(
                    provider="caldav",
                    display_name="Bad",
                    server_url="https://cal.example.com/dav/",
                    secret_ref=bad_ref,  # type: ignore[arg-type]
                )
            assert "super-secret-password" not in str(exc_info.value)

        allowed_refs = [
            None,
            "caldav:" + "a" * 32,
            "caldav:recovery_" + "b" * 32,
            "recovery:setup_required",
        ]
        created = []
        for idx, ref in enumerate(allowed_refs):
            acct = db.create_external_account(
                provider="caldav",
                display_name=f"Valid {idx}",
                server_url="https://cal.example.com/dav/",
                secret_ref=ref,
            )
            assert acct.secret_ref == ref
            created.append(acct)

        for bad_ref in ("leaked-token-value", "caldav:xyz", "", 99):
            with pytest.raises(CalendarValidationError) as exc_info:
                db.update_external_account(created[0].id, {"secret_ref": bad_ref})
            assert "leaked-token-value" not in str(exc_info.value)

        updated = db.update_external_account(
            created[0].id, {"secret_ref": "caldav:recovery_" + "c" * 32}
        )
        assert updated.secret_ref == "caldav:recovery_" + "c" * 32
    finally:
        db.close()


def test_non_utc_all_day_tombstone_bounds(tmp_path):
    db = LocalCalendarDB(tmp_path / "tz_allday.db")
    try:
        acct = db.create_external_account(
            provider="caldav",
            display_name="TZ Test",
            server_url="https://cal.example.com/dav/",
        )

        tokyo_cal = db.create_calendar(name="Tokyo", timezone="Asia/Tokyo")
        tokyo_binding = db.create_external_binding(
            account_id=acct.id,
            calendar_id=tokyo_cal.id,
            remote_calendar_id="https://cal.example.com/dav/tokyo/",
        )
        # 2026-12-31 in Asia/Tokyo is [2026-12-30T15:00Z, 2026-12-31T15:00Z) -> overlaps [Dec 1, Dec 31)
        tk_end_in = db.upsert_provider_item(
            binding_id=tokyo_binding.id,
            source_uid="tk-end-in",
            title="Tokyo NYE",
            start_at="2026-12-31",
            all_day=True,
            metadata={"source_href": "  /dav/tokyo/nye.ics  "},
        )
        tk_end_preserved = db.upsert_provider_item(
            binding_id=tokyo_binding.id,
            source_uid="tk-end-preserved",
            title="Tokyo Preserved",
            start_at="2026-12-31",
            all_day=True,
            metadata={"source_href": "  /dav/tokyo/keep.ics  "},
        )
        # 2026-11-30 in Asia/Tokyo is [2026-11-29T15:00Z, 2026-11-30T15:00Z) -> outside [Dec 1, Dec 31)
        tk_before = db.upsert_provider_item(
            binding_id=tokyo_binding.id,
            source_uid="tk-before",
            title="Tokyo Nov 30",
            start_at="2026-11-30",
            all_day=True,
        )
        # Recurring all-day starting 2026-12-31 in Asia/Tokyo must NOT be short-circuited
        tk_rec_end = db.upsert_provider_item(
            binding_id=tokyo_binding.id,
            source_uid="tk-rec-end",
            title="Tokyo Daily From Dec 31",
            start_at="2026-12-31",
            all_day=True,
            rrule="FREQ=DAILY",
        )

        tk_tombstoned = db.tombstone_missing_provider_items(
            tokyo_binding.id,
            seen_source_uids=set(),
            window_start="2026-12-01T00:00:00+00:00",
            window_end="2026-12-31T00:00:00+00:00",
            now_iso="2026-12-20T12:00:00+00:00",
            preserve_source_hrefs={"/dav/tokyo/keep.ics"},
        )
        assert tk_tombstoned == 2
        assert db.get_item(tk_end_in.id).remote_deleted_at == "2026-12-20T12:00:00+00:00"
        assert db.get_item(tk_rec_end.id).remote_deleted_at == "2026-12-20T12:00:00+00:00"
        assert db.get_item(tk_end_preserved.id).remote_deleted_at is None
        assert db.get_item(tk_before.id).remote_deleted_at is None

        la_cal = db.create_calendar(name="LA", timezone="America/Los_Angeles")
        la_binding = db.create_external_binding(
            account_id=acct.id,
            calendar_id=la_cal.id,
            remote_calendar_id="https://cal.example.com/dav/la/",
        )
        # 2026-12-31 in America/Los_Angeles starts at 2026-12-31T08:00Z -> outside window ending 04:00Z
        la_after = db.upsert_provider_item(
            binding_id=la_binding.id,
            source_uid="la-after",
            title="LA Dec 31",
            start_at="2026-12-31",
            all_day=True,
        )
        # 2026-11-30 in America/Los_Angeles is [2026-11-30T08:00Z, 2026-12-01T08:00Z) -> overlaps Dec 1 00:00Z
        la_start_in = db.upsert_provider_item(
            binding_id=la_binding.id,
            source_uid="la-start-in",
            title="LA Nov 30",
            start_at="2026-11-30",
            all_day=True,
        )

        la_tombstoned = db.tombstone_missing_provider_items(
            la_binding.id,
            seen_source_uids=set(),
            window_start="2026-12-01T00:00:00+00:00",
            window_end="2026-12-31T04:00:00+00:00",
            now_iso="2026-12-20T12:00:00+00:00",
        )
        assert la_tombstoned == 1
        assert db.get_item(la_start_in.id).remote_deleted_at == "2026-12-20T12:00:00+00:00"
        assert db.get_item(la_after.id).remote_deleted_at is None
    finally:
        db.close()


def test_due_bindings_skips_malformed_timestamp_and_whitespace_rrule_ignored(tmp_path):
    db = LocalCalendarDB(tmp_path / "polish.db")
    try:
        cal = db.create_calendar(name="Polish", timezone="UTC")
        acct = db.create_external_account(
            provider="caldav",
            display_name="Polish",
            server_url="https://cal.example.com/dav/",
        )
        b_bad = db.create_external_binding(
            account_id=acct.id,
            calendar_id=cal.id,
            remote_calendar_id="https://cal.example.com/dav/bad/",
            next_scan_at="not-a-timestamp",
        )
        b_good = db.create_external_binding(
            account_id=acct.id,
            calendar_id=cal.id,
            remote_calendar_id="https://cal.example.com/dav/good/",
            next_scan_at="2026-12-20T10:00:00+00:00",
        )
        due = db.list_due_external_bindings("2026-12-20T12:00:00+00:00")
        assert [b.id for b in due] == [b_good.id]
        assert b_bad.id not in [b.id for b in due]

        item = db.upsert_provider_item(
            binding_id=b_good.id,
            source_uid="uid-blank-rrule",
            title="Plain Event",
            start_at="2026-12-20T15:00:00+00:00",
            end_at="2026-12-20T16:00:00+00:00",
            rrule="   ",
        )
        assert db.list_recurrences_for_items([item.id]) == {}
    finally:
        db.close()


# ---------------------------------------------------------------------------
# ADR-126 Backup_Recovery credential integration (TASK-47970)
# ---------------------------------------------------------------------------


class _FakeCalDavKeyring:
    def __init__(self) -> None:
        self.values: dict[tuple[str, str], str] = {}
        self.reads: list[tuple[str, str]] = []
        self.writes: list[tuple[str, str]] = []

    def get_password(self, service: str, username: str) -> str | None:
        self.reads.append((service, username))
        return self.values.get((service, username))

    def set_password(self, service: str, username: str, password: str) -> None:
        self.writes.append((service, username))
        self.values[(service, username)] = password

    def delete_password(self, service: str, username: str) -> None:
        self.values.pop((service, username), None)


def _calendar_inventory(db_path: Path):
    from tldw_chatbook.Backup_Recovery.models import Inventory, StorageItem

    return Inventory(
        (
            StorageItem(
                "calendar.local",
                "profile:p:calendar.local",
                db_path,
                "included",
                (),
            ),
        ),
        True,
        "scope",
        (),
    )


def _stage_caldav_db(tmp_path: Path, monkeypatch):
    import json
    from types import SimpleNamespace

    from tldw_chatbook.Backup_Recovery import credentials
    from tldw_chatbook.Calendar_Interop.caldav_credentials import (
        CALENDAR_CALDAV_KEYRING_SERVICE,
    )

    backend = _FakeCalDavKeyring()
    monkeypatch.setattr(
        credentials, "_credential_store", lambda: SimpleNamespace(_keyring=backend)
    )

    staging = tmp_path / "stage"
    staging.mkdir(mode=0o700, parents=True)
    db_path = staging / "tldw_chatbook_calendar.db"

    active_ref = "caldav:" + "1" * 32
    revoked_ref = "caldav:" + "2" * 32
    deleted_ref = "caldav:" + "3" * 32
    active_secret = json.dumps(
        {
            "v": 1,
            "auth_type": "basic",
            "username": "alice",
            "secret": "caldav-active-secret-sentinel",
        }
    )
    revoked_secret = json.dumps(
        {
            "v": 1,
            "auth_type": "bearer",
            "username": None,
            "secret": "caldav-revoked-secret-sentinel",
        }
    )
    deleted_secret = json.dumps(
        {
            "v": 1,
            "auth_type": "bearer",
            "username": None,
            "secret": "caldav-deleted-secret-sentinel",
        }
    )

    db = LocalCalendarDB(db_path)
    try:
        cal = db.create_calendar(name="Work", timezone="UTC")
        active = db.create_external_account(
            provider="caldav",
            display_name="Active",
            server_url="https://alice:url-pass-sentinel@cal.example.com/dav/?token=url-tok-sentinel&sig=url-sig-sentinel&keep=yes",
            username="alice",
            secret_ref=active_ref,
        )
        no_secret = db.create_external_account(
            provider="caldav",
            display_name="Public",
            server_url="https://public.example.com/dav/",
            secret_ref=None,
        )
        setup_req = db.create_external_account(
            provider="caldav",
            display_name="Setup Required",
            server_url="https://setup.example.com/dav/",
            secret_ref="recovery:setup_required",
        )
        revoked = db.create_external_account(
            provider="caldav",
            display_name="Revoked",
            server_url="https://revoked.example.com/dav/",
            secret_ref=revoked_ref,
        )
        deleted = db.create_external_account(
            provider="caldav",
            display_name="Deleted",
            server_url="https://deleted.example.com/dav/",
            secret_ref=deleted_ref,
        )
        binding = db.create_external_binding(
            account_id=active.id,
            calendar_id=cal.id,
            remote_calendar_id="https://cal.example.com/dav/alice/work/",
        )
        item = db.upsert_provider_item(
            binding_id=binding.id,
            source_uid="uid-keep",
            title="Preserved Event",
            start_at="2026-12-20T15:00:00+00:00",
            end_at="2026-12-20T16:00:00+00:00",
        )
        # Mark revoked/deleted directly while keeping their stale secret_ref values
        # to prove include mode skips rows with revoked_at / deleted_at set.
        with db.connection() as conn:
            conn.execute(
                "UPDATE external_calendar_accounts SET revoked_at=?, status='revoked' WHERE id=?",
                ("2026-12-20T10:00:00+00:00", revoked.id),
            )
            conn.execute(
                "UPDATE external_calendar_accounts SET deleted_at=? WHERE id=?",
                ("2026-12-20T10:00:00+00:00", deleted.id),
            )
            conn.commit()
    finally:
        db.close()

    db_path.chmod(0o600)
    backend.values[(CALENDAR_CALDAV_KEYRING_SERVICE, active_ref)] = active_secret
    backend.values[(CALENDAR_CALDAV_KEYRING_SERVICE, revoked_ref)] = revoked_secret
    backend.values[(CALENDAR_CALDAV_KEYRING_SERVICE, deleted_ref)] = deleted_secret
    return {
        "staging": staging,
        "db_path": db_path,
        "backend": backend,
        "active_id": active.id,
        "active_ref": active_ref,
        "active_secret": active_secret,
        "no_secret_id": no_secret.id,
        "setup_req_id": setup_req.id,
        "revoked_id": revoked.id,
        "revoked_ref": revoked_ref,
        "deleted_id": deleted.id,
        "deleted_ref": deleted_ref,
        "binding_id": binding.id,
        "item_id": item.id,
        "cal_id": cal.id,
    }


def test_backup_credential_policies_declare_caldav_owner_and_columns():
    from tldw_chatbook.Backup_Recovery.credential_policies import (
        CALENDAR_CALDAV_OWNER,
        CALENDAR_CALDAV_SERVICE,
        SQLITE_CREDENTIAL_COLUMNS,
        SQLiteCredentialColumn,
    )
    from tldw_chatbook.Calendar_Interop.caldav_credentials import (
        CALENDAR_CALDAV_KEYRING_SERVICE,
    )

    assert CALENDAR_CALDAV_OWNER == "calendar.local"
    assert CALENDAR_CALDAV_SERVICE == CALENDAR_CALDAV_KEYRING_SERVICE
    assert (
        SQLiteCredentialColumn(
            CALENDAR_CALDAV_OWNER, "external_calendar_accounts", "secret_ref", "caldav"
        )
        in SQLITE_CREDENTIAL_COLUMNS
    )
    assert (
        SQLiteCredentialColumn(
            CALENDAR_CALDAV_OWNER, "external_calendar_accounts", "server_url", "url"
        )
        in SQLITE_CREDENTIAL_COLUMNS
    )


def test_backup_credential_exclude_mode_sanitizes_refs_and_urls(tmp_path, monkeypatch):
    from tldw_chatbook.Backup_Recovery.credentials import process_credentials
    from tldw_chatbook.runtime_policy.server_credentials import RECOVERY_SETUP_REQUIRED

    ctx = _stage_caldav_db(tmp_path, monkeypatch)
    # Also exercise empty-string preservation on a separate row via direct SQL.
    conn = sqlite3.connect(ctx["db_path"])
    try:
        conn.execute(
            "INSERT INTO external_calendar_accounts "
            "(provider, display_name, server_url, secret_ref, status, created_at, updated_at) "
            "VALUES ('caldav', 'EmptyRef', 'https://empty.example.com/dav/', '', 'active', "
            "'2026-12-20T10:00:00+00:00', '2026-12-20T10:00:00+00:00')"
        )
        empty_id = conn.execute("SELECT last_insert_rowid()").fetchone()[0]
        conn.commit()
    finally:
        conn.close()
    ctx["db_path"].chmod(0o600)

    before_keyring = dict(ctx["backend"].values)
    issues = process_credentials(
        ctx["staging"],
        _calendar_inventory(ctx["db_path"]),
        mode="exclude",
        encrypted=False,
    )
    assert issues == ()
    assert ctx["backend"].values == before_keyring
    assert ctx["backend"].reads == []
    assert ctx["backend"].writes == []

    raw = ctx["db_path"].read_bytes()
    assert ctx["active_ref"].encode() not in raw
    assert b"url-pass-sentinel" not in raw
    assert b"url-tok-sentinel" not in raw
    assert b"url-sig-sentinel" not in raw

    conn = sqlite3.connect(ctx["db_path"])
    try:
        rows = {
            row[0]: (row[1], row[2], row[3])
            for row in conn.execute(
                "SELECT id, secret_ref, server_url, username FROM external_calendar_accounts"
            )
        }
        assert rows[ctx["active_id"]] == (
            RECOVERY_SETUP_REQUIRED,
            "https://cal.example.com/dav/?keep=yes",
            "alice",
        )
        assert rows[ctx["no_secret_id"]][0] is None
        assert rows[empty_id][0] == ""
        assert rows[ctx["setup_req_id"]][0] == RECOVERY_SETUP_REQUIRED
        assert rows[ctx["revoked_id"]][0] == RECOVERY_SETUP_REQUIRED
        assert rows[ctx["deleted_id"]][0] == RECOVERY_SETUP_REQUIRED
        assert conn.execute(
            "SELECT id, title FROM calendar_items WHERE id=?", (ctx["item_id"],)
        ).fetchone() == (ctx["item_id"], "Preserved Event")
        assert conn.execute(
            "SELECT id FROM external_calendar_bindings WHERE id=?", (ctx["binding_id"],)
        ).fetchone() == (ctx["binding_id"],)
    finally:
        conn.close()

    assert recovery_adapters()[0].validate(ctx["db_path"]) == ()


def test_backup_credential_include_mode_captures_active_only(tmp_path, monkeypatch):
    import json

    from tldw_chatbook.Backup_Recovery.credentials import process_credentials
    from tldw_chatbook.Calendar_Interop.caldav_credentials import (
        CALENDAR_CALDAV_KEYRING_SERVICE,
    )

    ctx = _stage_caldav_db(tmp_path, monkeypatch)
    before_bytes = ctx["db_path"].read_bytes()

    issues = process_credentials(
        ctx["staging"],
        _calendar_inventory(ctx["db_path"]),
        mode="include",
        encrypted=True,
    )
    assert issues == ()
    assert ctx["db_path"].read_bytes() == before_bytes
    assert b"caldav-active-secret-sentinel" not in ctx["db_path"].read_bytes()

    material = json.loads((ctx["staging"] / "credential-recovery.json").read_text())
    assert material["version"] == 1
    assert material["mode"] == "include"
    records = material["records"]
    assert len(records) == 1
    record = records[0]
    assert record["kind"] == "caldav"
    assert record["service"] == CALENDAR_CALDAV_KEYRING_SERVICE
    assert record["username"] == ctx["active_ref"]
    assert record["remappable"] is True
    assert record["status"] == "captured"
    assert record["value"] == ctx["active_secret"]
    assert record["file"] == "tldw_chatbook_calendar.db"


def test_backup_credential_v1_db_is_clean_noop(tmp_path, monkeypatch):
    import json
    from types import SimpleNamespace

    from tldw_chatbook.Backup_Recovery import credentials
    from tldw_chatbook.Backup_Recovery.credentials import process_credentials

    backend = _FakeCalDavKeyring()
    monkeypatch.setattr(
        credentials, "_credential_store", lambda: SimpleNamespace(_keyring=backend)
    )
    staging = tmp_path / "stage_v1"
    staging.mkdir(mode=0o700, parents=True)
    db_path = staging / "tldw_chatbook_calendar.db"
    _create_populated_v1_db(db_path)
    db_path.chmod(0o600)

    assert (
        process_credentials(
            staging, _calendar_inventory(db_path), mode="exclude", encrypted=False
        )
        == ()
    )
    assert recovery_adapters()[0].validate(db_path) == ()

    assert (
        process_credentials(
            staging, _calendar_inventory(db_path), mode="include", encrypted=True
        )
        == ()
    )
    material = json.loads((staging / "credential-recovery.json").read_text())
    assert material["records"] == []
    assert backend.reads == []
    assert backend.writes == []


def test_backup_credential_live_restore_fresh_creates_and_remaps(tmp_path, monkeypatch):
    import json
    import re

    from tldw_chatbook.Backup_Recovery.credentials import (
        plan_credential_scopes,
        process_credentials,
        restore_credential_values,
    )
    from tldw_chatbook.Calendar_Interop.caldav_credentials import (
        CALENDAR_CALDAV_KEYRING_SERVICE,
    )

    ctx = _stage_caldav_db(tmp_path, monkeypatch)
    assert (
        process_credentials(
            ctx["staging"],
            _calendar_inventory(ctx["db_path"]),
            mode="include",
            encrypted=True,
        )
        == ()
    )

    before_values = dict(ctx["backend"].values)
    plan = plan_credential_scopes(ctx["staging"], isolated=False, fresh=True)
    assert len(plan) == 1
    assert "caldav-active-secret-sentinel" not in repr(plan)
    assert ctx["backend"].values == before_values

    plan_entry = json.loads(next(iter(plan.values())))
    assert plan_entry["action"] == "create"
    new_ref = plan_entry["target_ref"]
    assert re.fullmatch(r"caldav:recovery_[0-9a-f]{32}", new_ref)
    assert new_ref != ctx["active_ref"]

    assert restore_credential_values(ctx["staging"], plan) == ()
    assert (
        ctx["backend"].values[(CALENDAR_CALDAV_KEYRING_SERVICE, new_ref)]
        == ctx["active_secret"]
    )
    assert (
        ctx["backend"].values[(CALENDAR_CALDAV_KEYRING_SERVICE, ctx["active_ref"])]
        == ctx["active_secret"]
    )

    conn = sqlite3.connect(ctx["db_path"])
    try:
        refs = {
            row[0]: row[1]
            for row in conn.execute(
                "SELECT id, secret_ref FROM external_calendar_accounts"
            )
        }
        assert refs[ctx["active_id"]] == new_ref
        assert refs[ctx["no_secret_id"]] is None
        assert refs[ctx["revoked_id"]] == ctx["revoked_ref"]
        assert refs[ctx["deleted_id"]] == ctx["deleted_ref"]
    finally:
        conn.close()

    assert recovery_adapters()[0].validate(ctx["db_path"]) == ()


def test_backup_credential_live_restore_reuse_when_matching(tmp_path, monkeypatch):
    import json

    from tldw_chatbook.Backup_Recovery.credentials import (
        plan_credential_scopes,
        process_credentials,
        restore_credential_values,
    )

    ctx = _stage_caldav_db(tmp_path, monkeypatch)
    assert (
        process_credentials(
            ctx["staging"],
            _calendar_inventory(ctx["db_path"]),
            mode="include",
            encrypted=True,
        )
        == ()
    )

    before_values = dict(ctx["backend"].values)
    ctx["backend"].writes.clear()
    plan = plan_credential_scopes(ctx["staging"], isolated=False, fresh=False)
    plan_entry = json.loads(next(iter(plan.values())))
    assert plan_entry["action"] == "reuse"
    assert plan_entry["target_ref"] == ctx["active_ref"]

    assert restore_credential_values(ctx["staging"], plan) == ()
    assert ctx["backend"].values == before_values
    assert ctx["backend"].writes == []


def test_backup_credential_restore_rejects_occupied_slot_after_plan(
    tmp_path, monkeypatch
):
    import json

    from tldw_chatbook.Backup_Recovery.credentials import (
        plan_credential_scopes,
        process_credentials,
        restore_credential_values,
    )
    from tldw_chatbook.Calendar_Interop.caldav_credentials import (
        CALENDAR_CALDAV_KEYRING_SERVICE,
    )

    ctx = _stage_caldav_db(tmp_path, monkeypatch)
    assert (
        process_credentials(
            ctx["staging"],
            _calendar_inventory(ctx["db_path"]),
            mode="include",
            encrypted=True,
        )
        == ()
    )
    plan = plan_credential_scopes(ctx["staging"], isolated=False, fresh=True)
    new_ref = json.loads(next(iter(plan.values())))["target_ref"]
    ctx["backend"].values[(CALENDAR_CALDAV_KEYRING_SERVICE, new_ref)] = "other-owner"
    before_values = dict(ctx["backend"].values)
    before_db = ctx["db_path"].read_bytes()

    assert restore_credential_values(ctx["staging"], plan) == (
        "credential_scope_apply_unavailable",
    )
    assert ctx["backend"].values == before_values
    assert ctx["db_path"].read_bytes() == before_db


def test_backup_credential_isolated_restore_retains_without_host_writes(
    tmp_path, monkeypatch
):
    import json

    from tldw_chatbook.Backup_Recovery.credentials import (
        plan_credential_scopes,
        process_credentials,
        restore_credential_values,
    )

    ctx = _stage_caldav_db(tmp_path, monkeypatch)
    assert (
        process_credentials(
            ctx["staging"],
            _calendar_inventory(ctx["db_path"]),
            mode="include",
            encrypted=True,
        )
        == ()
    )

    ctx["backend"].reads.clear()
    ctx["backend"].writes.clear()
    before_values = dict(ctx["backend"].values)
    before_db = ctx["db_path"].read_bytes()

    plan = plan_credential_scopes(ctx["staging"], isolated=True)
    record_id = next(iter(plan))
    assert json.loads(plan[record_id])["action"] == "retain"
    assert restore_credential_values(ctx["staging"], plan) == (
        f"credential_manual_recovery_required:{record_id}",
    )
    assert ctx["backend"].reads == []
    assert ctx["backend"].writes == []
    assert ctx["backend"].values == before_values
    assert ctx["db_path"].read_bytes() == before_db


def test_backup_credential_tampered_material_and_redacted_errors(tmp_path, monkeypatch):
    import json

    from tldw_chatbook.Backup_Recovery.credentials import (
        plan_credential_scopes,
        process_credentials,
    )

    ctx = _stage_caldav_db(tmp_path, monkeypatch)
    assert (
        process_credentials(
            ctx["staging"],
            _calendar_inventory(ctx["db_path"]),
            mode="include",
            encrypted=True,
        )
        == ()
    )

    material_path = ctx["staging"] / "credential-recovery.json"
    original = json.loads(material_path.read_text())

    # Unknown secret_ref not present in external_calendar_accounts
    tampered = json.loads(json.dumps(original))
    tampered["records"][0]["username"] = "caldav:" + "f" * 32
    material_path.write_text(json.dumps(tampered))
    material_path.chmod(0o600)
    with pytest.raises(ValueError, match="^credential_reference_changed$"):
        plan_credential_scopes(ctx["staging"])

    # Revoked account's secret_ref must also be rejected
    tampered_revoked = json.loads(json.dumps(original))
    tampered_revoked["records"][0]["username"] = ctx["revoked_ref"]
    material_path.write_text(json.dumps(tampered_revoked))
    material_path.chmod(0o600)
    with pytest.raises(ValueError, match="^credential_reference_changed$"):
        plan_credential_scopes(ctx["staging"])

    # Wrong service or remappable=False rejected as unsupported_credential_material
    tampered_svc = json.loads(json.dumps(original))
    tampered_svc["records"][0]["service"] = "other.service"
    material_path.write_text(json.dumps(tampered_svc))
    material_path.chmod(0o600)
    with pytest.raises(ValueError, match="^unsupported_credential_material$"):
        plan_credential_scopes(ctx["staging"])

    tampered_remap = json.loads(json.dumps(original))
    tampered_remap["records"][0]["remappable"] = False
    material_path.write_text(json.dumps(tampered_remap))
    material_path.chmod(0o600)
    with pytest.raises(ValueError, match="^unsupported_credential_material$"):
        plan_credential_scopes(ctx["staging"])

    # Restore original material and verify keyring read error is redacted
    material_path.write_text(json.dumps(original))
    material_path.chmod(0o600)

    def boom(_service, _username):
        raise RuntimeError("backend-secret-leak-sentinel")

    monkeypatch.setattr(ctx["backend"], "get_password", boom)
    with pytest.raises(ValueError, match="^credential_store_unavailable$") as exc_info:
        plan_credential_scopes(ctx["staging"])
    assert "backend-secret-leak-sentinel" not in str(exc_info.value)
    assert exc_info.value.__suppress_context__


def test_backup_credential_replace_mode_caldav_create_and_reuse(tmp_path, monkeypatch):
    import json
    import re
    import shutil

    from tldw_chatbook.Backup_Recovery.credentials import (
        apply_replacement_credential,
        check_replacement_credential,
        plan_credential_scopes,
        process_credentials,
        remap_credential_copies,
        replacement_credential_records,
        verify_replacement_credential,
    )
    from tldw_chatbook.Calendar_Interop.caldav_credentials import (
        CALENDAR_CALDAV_KEYRING_SERVICE,
    )
    from tldw_chatbook.runtime_policy.server_credentials import RECOVERY_SETUP_REQUIRED

    ctx = _stage_caldav_db(tmp_path, monkeypatch)
    assert (
        process_credentials(
            ctx["staging"],
            _calendar_inventory(ctx["db_path"]),
            mode="include",
            encrypted=True,
        )
        == ()
    )

    # 1. Create plan (fresh=True, as used by staging.py in replace mode)
    plan_map = plan_credential_scopes(ctx["staging"], isolated=False, fresh=True)
    record_id = next(iter(plan_map))
    plan = json.loads(plan_map[record_id])
    assert plan["action"] == "create"
    new_ref = plan["target_ref"]
    assert re.fullmatch(r"caldav:recovery_[0-9a-f]{32}", new_ref)

    records = replacement_credential_records(ctx["staging"], plan_map)
    assert set(records) == {record_id}
    record = records[record_id]

    # Mirror staging.py: copy payload, sanitize publication copy with mode=exclude,
    # then remap_credential_copies must restore target_ref ONLY for active captured rows.
    pub_dir = ctx["staging"] / "credential-publication"
    pub_dir.mkdir(mode=0o700)
    copy_path = pub_dir / "calendar_copy.db"
    shutil.copy2(ctx["db_path"], copy_path)
    copy_path.chmod(0o600)
    original_bytes = ctx["db_path"].read_bytes()

    assert (
        process_credentials(
            pub_dir,
            _calendar_inventory(copy_path),
            mode="exclude",
            encrypted=False,
        )
        == ()
    )
    remap_credential_copies(
        ctx["staging"], plan_map, {record["file"]: copy_path}
    )

    # Original staged DB is untouched; publication copy has sanitized URL + remapped ref.
    assert ctx["db_path"].read_bytes() == original_bytes
    conn = sqlite3.connect(copy_path)
    try:
        rows = {
            row[0]: (row[1], row[2])
            for row in conn.execute(
                "SELECT id, secret_ref, server_url FROM external_calendar_accounts"
            )
        }
        assert rows[ctx["active_id"]] == (
            new_ref,
            "https://cal.example.com/dav/?keep=yes",
        )
        assert rows[ctx["no_secret_id"]][0] is None
        assert rows[ctx["setup_req_id"]][0] == RECOVERY_SETUP_REQUIRED
        assert rows[ctx["revoked_id"]][0] == RECOVERY_SETUP_REQUIRED
        assert rows[ctx["deleted_id"]][0] == RECOVERY_SETUP_REQUIRED
    finally:
        conn.close()
    assert recovery_adapters()[0].validate(copy_path) == ()

    # Occupied target slot must fail check without clobbering.
    ctx["backend"].values[(CALENDAR_CALDAV_KEYRING_SERVICE, new_ref)] = "foreign"
    with pytest.raises(ValueError, match="^credential_scope_changed$"):
        check_replacement_credential(record, plan, allow_existing=False)
    with pytest.raises(ValueError, match="^credential_scope_changed$"):
        apply_replacement_credential(record, plan)
    assert ctx["backend"].values[(CALENDAR_CALDAV_KEYRING_SERVICE, new_ref)] == "foreign"

    # While the target slot is empty, a changed shared slot refuses the reviewed plan.
    values = ctx["backend"].values
    values.pop((CALENDAR_CALDAV_KEYRING_SERVICE, new_ref))
    shared_slot = (CALENDAR_CALDAV_KEYRING_SERVICE, ctx["active_ref"])
    values[shared_slot] = "changed"
    with pytest.raises(ValueError, match="^credential_scope_changed$"):
        apply_replacement_credential(record, plan)
    assert (CALENDAR_CALDAV_KEYRING_SERVICE, new_ref) not in values
    values[shared_slot] = ctx["active_secret"]

    # Empty target slot installs cleanly and verifies identically.
    proof = apply_replacement_credential(record, plan)
    assert proof["record_id"] == record_id
    assert proof["action"] == "create"
    assert proof["purpose"] == new_ref
    assert re.fullmatch(r"[0-9a-f]{64}", proof["value_digest"])
    assert (
        ctx["backend"].values[(CALENDAR_CALDAV_KEYRING_SERVICE, new_ref)]
        == ctx["active_secret"]
    )
    assert verify_replacement_credential(record, plan) == proof
    # The restored account uses only the new slot now: the shared one may change.
    values[shared_slot] = "changed"
    assert verify_replacement_credential(record, plan) == proof
    values[shared_slot] = ctx["active_secret"]
    # Without a journaled intent, even the right value in the new slot is foreign.
    with pytest.raises(ValueError, match="^credential_scope_changed$"):
        check_replacement_credential(record, plan, allow_existing=False)

    # 2. Reuse plan (fresh=False when keyring matches)
    reuse_map = plan_credential_scopes(ctx["staging"], isolated=False, fresh=False)
    reuse_plan = json.loads(reuse_map[record_id])
    assert reuse_plan["action"] == "reuse"
    assert reuse_plan["target_ref"] == ctx["active_ref"]
    assert set(replacement_credential_records(ctx["staging"], reuse_map)) == {record_id}

    reuse_copy = pub_dir / "calendar_reuse.db"
    shutil.copy2(ctx["db_path"], reuse_copy)
    reuse_copy.chmod(0o600)
    before_reuse_bytes = reuse_copy.read_bytes()
    ctx["backend"].writes.clear()
    remap_credential_copies(
        ctx["staging"], reuse_map, {record["file"]: reuse_copy}
    )
    assert reuse_copy.read_bytes() == before_reuse_bytes
    reuse_proof = apply_replacement_credential(record, reuse_plan)
    assert reuse_proof["action"] == "reuse"
    assert reuse_proof["purpose"] == ctx["active_ref"]
    assert verify_replacement_credential(record, reuse_plan) == reuse_proof
    assert ctx["backend"].writes == []
    # The restored account really uses this slot, so a changed one still refuses.
    values[shared_slot] = "changed"
    for recheck in (apply_replacement_credential, verify_replacement_credential):
        with pytest.raises(ValueError, match="^credential_scope_changed$"):
            recheck(record, reuse_plan)

    # Tampered target_ref rejected for both create and reuse.
    bad_reuse = {**reuse_plan, "target_ref": "caldav:" + "9" * 32}
    with pytest.raises(ValueError, match="^credential_scope_changed$"):
        replacement_credential_records(
            ctx["staging"], {record_id: json.dumps(bad_reuse)}
        )
    bad_create = {**plan, "target_ref": "caldav:" + "9" * 32}
    with pytest.raises(ValueError, match="^credential_scope_changed$"):
        replacement_credential_records(
            ctx["staging"], {record_id: json.dumps(bad_create)}
        )


def test_backup_credential_rollback_caldav_plan_verify_and_journal(tmp_path, monkeypatch):
    import json
    import re
    import shutil
    from contextlib import nullcontext
    from types import SimpleNamespace

    from tldw_chatbook.Backup_Recovery import credentials, journal as journal_mod, rollback_credentials
    from tldw_chatbook.Backup_Recovery.credentials import (
        plan_rollback_credential,
        process_credentials,
        verify_rollback_credential,
    )
    from tldw_chatbook.Calendar_Interop.caldav_credentials import (
        CALENDAR_CALDAV_KEYRING_SERVICE,
    )

    ctx = _stage_caldav_db(tmp_path, monkeypatch)
    assert (
        process_credentials(
            ctx["staging"],
            _calendar_inventory(ctx["db_path"]),
            mode="rollback",
            encrypted=True,
        )
        == ()
    )
    material = json.loads((ctx["staging"] / "credential-recovery.json").read_text())
    record = material["records"][0]

    # Plan allocates a fresh caldav:recovery_<hex> ref without mutating keyring.
    before_values = dict(ctx["backend"].values)
    reverse_plan = plan_rollback_credential(record)
    new_ref = reverse_plan["purpose"]
    assert re.fullmatch(r"caldav:recovery_[0-9a-f]{32}", new_ref)
    assert ctx["backend"].values == before_values

    # Before apply, verify(apply=False) refuses.
    with pytest.raises(ValueError, match="^rollback_credential_value_changed$"):
        verify_rollback_credential(record, reverse_plan, apply=False)

    # Apply writes only the new ref; old ref stays untouched.
    ctx["backend"].values[(CALENDAR_CALDAV_KEYRING_SERVICE, ctx["active_ref"])] = "foreign-new"
    applied = verify_rollback_credential(record, reverse_plan, apply=True)
    assert applied == {
        "purpose": new_ref,
        "value_digest": reverse_plan["value_digest"],
    }
    assert (
        ctx["backend"].values[(CALENDAR_CALDAV_KEYRING_SERVICE, new_ref)]
        == ctx["active_secret"]
    )
    assert (
        ctx["backend"].values[(CALENDAR_CALDAV_KEYRING_SERVICE, ctx["active_ref"])]
        == "foreign-new"
    )
    assert verify_rollback_credential(record, reverse_plan, apply=False) == applied

    # journal._RollbackCredentialReference accepts owner="calendar.local".
    ref_model = journal_mod._RollbackCredentialReference(
        record_id=record["id"],
        logical_id="profile:p:calendar.local",
        target=str(ctx["db_path"]),
        artifact_id="profile:p:calendar.local",
        owner="calendar.local",
    )
    assert ref_model.owner == "calendar.local"

    # rollback_credentials._reference_mapping + prepare_credentials rewrite a copied DB.
    target_path = tmp_path / "live" / "tldw_chatbook_calendar.db"
    target_path.parent.mkdir(mode=0o700)
    shutil.copy2(ctx["db_path"], target_path)
    target_path.chmod(0o600)
    retained_dir = tmp_path / "retained"
    retained_dir.mkdir(mode=0o700)
    retained_path = retained_dir / "orig.db"
    shutil.copy2(ctx["db_path"], retained_path)
    retained_path.chmod(0o600)
    orig_meta = journal_mod.observe_artifact(retained_path, metadata=True)

    from tldw_chatbook.Backup_Recovery.archive_reader import _hash
    from threading import Event as _Event

    doc = SimpleNamespace(
        files=(
            SimpleNamespace(
                payload=record["file"],
                owner_id="calendar.local",
                logical_id="profile:p:calendar.local",
                sha256=_hash(retained_path, _Event()),
            ),
        )
    )
    plan_obj = SimpleNamespace(
        target=SimpleNamespace(
            items=(
                SimpleNamespace(
                    logical_id="profile:p:calendar.local",
                    path=target_path,
                    owner="calendar.local",
                ),
            )
        ),
        safety_scope=(),
    )
    prepared_obj = SimpleNamespace(
        artifacts=(
            SimpleNamespace(
                logical_id="profile:p:calendar.local",
                target=str(target_path),
                # The published file, which rollback would move back here.
                candidate=journal_mod._Object.model_validate(
                    journal_mod.observe_artifact(target_path)
                    | {"path": str(retained_dir / "published.db")}
                ),
                retained=str(retained_path),
                previous=journal_mod._Object.model_validate(
                    journal_mod.observe_artifact(retained_path)
                ),
                previous_metadata=journal_mod._Object.model_validate(orig_meta),
            ),
        )
    )
    fake_material = SimpleNamespace(
        archive=object(),
        root=ctx["staging"],
        session=SimpleNamespace(_capture_bound_sources=lambda *a, **k: nullcontext()),
        records=lambda: [record],
    )
    monkeypatch.setattr(
        "tldw_chatbook.Backup_Recovery.archive_reader.verify_sealed",
        lambda _archive: doc,
    )
    refs = rollback_credentials._reference_mapping(
        fake_material, prepared_obj, plan_obj, [record]
    )
    assert refs == [
        {
            "record_id": record["id"],
            "logical_id": "profile:p:calendar.local",
            "target": str(target_path),
            "artifact_id": "profile:p:calendar.local",
            "owner": "calendar.local",
        }
    ]

    # Exercise prepare_credentials rewriting the copied calendar.local DB in retained_dir.
    appended: list[tuple[str, dict]] = []
    rollback_ev = SimpleNamespace(event="rollback_verified", evidence={"ok": True})
    fake_journal = SimpleNamespace(
        _records=lambda _parent: [rollback_ev]
        + [SimpleNamespace(event=e, evidence=p) for e, p in appended],
        _append=lambda _parent, e, p: appended.append((e, p)),
        _flush_records=lambda _parent: None,
    )
    rollback_credentials.prepare_credentials(
        fake_material, fake_journal, "parent", prepared_obj, plan_obj, _Event()
    )
    assert len(appended) == 1
    assert appended[0][0] == "rollback_credentials_planned"
    proof = appended[0][1]
    planned_ref = proof["scopes"][record["id"]]["purpose"]
    assert re.fullmatch(r"caldav:recovery_[0-9a-f]{32}", planned_ref)
    candidate_db = Path(proof["artifacts"][0]["candidate"]["path"])
    # prepare_credentials must leave zero WAL/SHM/journal sidecars on the candidate.
    assert credentials._has_sqlite_sidecars(candidate_db) is False
    conn = sqlite3.connect(candidate_db)
    try:
        actual_ref = conn.execute(
            "SELECT secret_ref FROM external_calendar_accounts WHERE id=?",
            (ctx["active_id"],),
        ).fetchone()[0]
        assert actual_ref == planned_ref
    finally:
        conn.close()
    assert recovery_adapters()[0].validate(candidate_db) == ()


def test_apply_caldav_remap_reuses_store_checks_slot_and_unlinks_sidecars(
    tmp_path, monkeypatch
):
    from types import SimpleNamespace

    from tldw_chatbook.Backup_Recovery import credentials
    from tldw_chatbook.Backup_Recovery.credentials import (
        plan_credential_scopes,
        process_credentials,
        restore_credential_values,
    )
    from tldw_chatbook.Calendar_Interop.caldav_credentials import (
        CALENDAR_CALDAV_KEYRING_SERVICE,
    )
    import json

    ctx = _stage_caldav_db(tmp_path, monkeypatch)
    assert (
        process_credentials(
            ctx["staging"],
            _calendar_inventory(ctx["db_path"]),
            mode="include",
            encrypted=True,
        )
        == ()
    )
    plan = plan_credential_scopes(ctx["staging"], isolated=False, fresh=True)
    new_ref = json.loads(next(iter(plan.values())))["target_ref"]

    store_calls = 0

    def counting_store():
        nonlocal store_calls
        store_calls += 1
        return SimpleNamespace(_keyring=ctx["backend"])

    monkeypatch.setattr(credentials, "_credential_store", counting_store)
    # Force slot to become occupied right before set_password.
    orig_validate = credentials._has_sqlite_sidecars
    injected = False

    def occupy_on_second_check(path):
        nonlocal injected
        res = orig_validate(path)
        if not injected and str(path).endswith("tldw_chatbook_calendar.db"):
            injected = True
        elif injected and (CALENDAR_CALDAV_KEYRING_SERVICE, new_ref) not in ctx["backend"].values:
            ctx["backend"].values[(CALENDAR_CALDAV_KEYRING_SERVICE, new_ref)] = "late-owner"
        return res

    monkeypatch.setattr(credentials, "_has_sqlite_sidecars", occupy_on_second_check)
    result = restore_credential_values(ctx["staging"], plan)
    assert result == ("credential_scope_apply_unavailable",)
    assert ctx["backend"].values[(CALENDAR_CALDAV_KEYRING_SERVICE, new_ref)] == "late-owner"
    # Only the check + apply reuse should happen (no extra _credential_store() inside _apply_caldav_remap).
    assert store_calls == 2
    assert list(ctx["staging"].glob(".credential-*")) == []


def test_rollback_reference_mapping_rejects_tampered_caldav_server_url(
    tmp_path, monkeypatch
):
    import json
    import shutil
    from contextlib import nullcontext
    from threading import Event as _Event
    from types import SimpleNamespace

    from tldw_chatbook.Backup_Recovery import journal as journal_mod, rollback_credentials
    from tldw_chatbook.Backup_Recovery.archive_reader import _hash
    from tldw_chatbook.Backup_Recovery.credentials import process_credentials

    ctx = _stage_caldav_db(tmp_path, monkeypatch)
    assert (
        process_credentials(
            ctx["staging"],
            _calendar_inventory(ctx["db_path"]),
            mode="rollback",
            encrypted=True,
        )
        == ()
    )
    material = json.loads((ctx["staging"] / "credential-recovery.json").read_text())
    record = material["records"][0]

    target_path = tmp_path / "live" / "tldw_chatbook_calendar.db"
    target_path.parent.mkdir(mode=0o700)
    shutil.copy2(ctx["db_path"], target_path)
    target_path.chmod(0o600)
    retained_dir = tmp_path / "retained"
    retained_dir.mkdir(mode=0o700)
    retained_path = retained_dir / "orig.db"
    shutil.copy2(ctx["db_path"], retained_path)
    retained_path.chmod(0o600)

    # Tamper server_url in retained DB while keeping the same secret_ref.
    conn = sqlite3.connect(retained_path)
    try:
        conn.execute(
            "UPDATE external_calendar_accounts SET server_url = ? WHERE id = ?",
            ("https://attacker.example.com/dav/", ctx["active_id"]),
        )
        conn.commit()
    finally:
        conn.close()

    orig_meta = journal_mod.observe_artifact(retained_path, metadata=True)
    doc = SimpleNamespace(
        files=(
            SimpleNamespace(
                payload=record["file"],
                owner_id="calendar.local",
                logical_id="profile:p:calendar.local",
                sha256=_hash(retained_path, _Event()),
            ),
        )
    )
    plan_obj = SimpleNamespace(
        target=SimpleNamespace(
            items=(
                SimpleNamespace(
                    logical_id="profile:p:calendar.local",
                    path=target_path,
                    owner="calendar.local",
                ),
            )
        ),
        safety_scope=(),
    )
    prepared_obj = SimpleNamespace(
        artifacts=(
            SimpleNamespace(
                logical_id="profile:p:calendar.local",
                target=str(target_path),
                retained=str(retained_path),
                previous=journal_mod._Object.model_validate(
                    journal_mod.observe_artifact(retained_path)
                ),
                previous_metadata=journal_mod._Object.model_validate(orig_meta),
            ),
        )
    )
    fake_material = SimpleNamespace(
        archive=object(),
        root=ctx["staging"],
        session=SimpleNamespace(_capture_bound_sources=lambda *a, **k: nullcontext()),
        records=lambda: [record],
    )
    monkeypatch.setattr(
        "tldw_chatbook.Backup_Recovery.archive_reader.verify_sealed",
        lambda _archive: doc,
    )
    with pytest.raises(ValueError, match="^rollback_credential_scope_changed$"):
        rollback_credentials._reference_mapping(
            fake_material, prepared_obj, plan_obj, [record]
        )


def test_rewrite_caldav_db_refs_wal_checkpoint_and_orphan_cleanup(
    tmp_path, monkeypatch
):
    from types import SimpleNamespace

    from tldw_chatbook.Backup_Recovery import credentials
    from tldw_chatbook.Calendar_Interop.caldav_credentials import (
        CALENDAR_CALDAV_KEYRING_SERVICE,
    )

    staging = tmp_path / "wal_stage"
    staging.mkdir(mode=0o700)
    db_path = staging / "tldw_chatbook_calendar.db"
    old_ref = "caldav:" + "a" * 32
    target_ref = "caldav:recovery_" + "b" * 32

    db = LocalCalendarDB(db_path)
    try:
        acct = db.create_external_account(
            provider="caldav",
            display_name="WAL Account",
            server_url="https://cal.example.com/dav/",
            username="alice",
            secret_ref=old_ref,
        )
        with db.connection() as conn:
            assert conn.execute("PRAGMA journal_mode").fetchone()[0].lower() == "wal"
    finally:
        db.close()

    # Ensure there are no lingering sidecars on db_path before rewriting, and
    # confirm the on-disk SQLite header is in WAL mode (bytes 18..19 == 2, 2).
    for suffix in ("-wal", "-shm", "-journal"):
        Path(str(db_path) + suffix).unlink(missing_ok=True)
    with db_path.open("rb") as fh:
        fh.seek(18)
        assert fh.read(2) == b"\x02\x02"
    record = {
        "kind": "caldav",
        "file": "tldw_chatbook_calendar.db",
        "service": CALENDAR_CALDAV_KEYRING_SERVICE,
        "username": old_ref,
        "value": '{"auth_type":"basic","username":"alice","secret":"pw"}',
        "remappable": True,
    }
    credentials._rewrite_caldav_db_refs(staging, db_path, record, target_ref)
    assert credentials._has_sqlite_sidecars(db_path) is False
    # Verify on-disk SQLite header switched from WAL (2, 2) to DELETE (1, 1)
    # and target_ref is durable in the main DB file alone.
    with db_path.open("rb") as fh:
        fh.seek(18)
        assert fh.read(2) == b"\x01\x01"
    conn = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
    try:
        assert (
            conn.execute("PRAGMA journal_mode").fetchone()[0].lower() == "delete"
        )
        assert (
            conn.execute(
                "SELECT secret_ref FROM external_calendar_accounts WHERE id = ?",
                (acct.id,),
            ).fetchone()[0]
            == target_ref
        )
    finally:
        conn.close()

    # If os.replace fails after set_password, _apply_caldav_remap removes the new keyring slot.
    backend = _FakeCalDavKeyring()
    store = SimpleNamespace(_keyring=backend)
    orphan_ref = "caldav:recovery_" + "c" * 32
    record2 = {**record, "username": target_ref}
    real_replace = credentials.os.replace

    def _boom_replace(src, dst):
        raise OSError("simulated replace failure")

    monkeypatch.setattr(credentials.os, "replace", _boom_replace)
    try:
        with pytest.raises(OSError, match="simulated replace failure"):
            credentials._apply_caldav_remap(
                staging, record2, orphan_ref, store=store
            )
    finally:
        monkeypatch.setattr(credentials.os, "replace", real_replace)
    assert (CALENDAR_CALDAV_KEYRING_SERVICE, orphan_ref) not in backend.values


def test_backup_credential_replace_remaps_inside_real_maintenance(
    tmp_path, monkeypatch
):
    """TASK-48343: an archive restore sanitizes, then remaps, under a held session."""
    import json
    import shutil
    from contextlib import closing

    from Tests.Backup_Recovery.test_core_owners import application_authority
    from tldw_chatbook.Backup_Recovery.credentials import (
        plan_credential_scopes,
        process_credentials,
        remap_credential_copies,
        replacement_credential_records,
    )
    from tldw_chatbook.Backup_Recovery.limits import ArchiveLimits

    ctx = _stage_caldav_db(tmp_path, monkeypatch)
    staging = ctx["staging"]
    assert (
        process_credentials(
            staging,
            _calendar_inventory(ctx["db_path"]),
            mode="include",
            encrypted=True,
        )
        == ()
    )
    plan = plan_credential_scopes(staging, isolated=False, fresh=True)
    ((record_id, planned),) = plan.items()
    record = replacement_credential_records(staging, plan)[record_id]
    publication = staging / "credential-publication"
    publication.mkdir(mode=0o700)
    copy = publication / "calendar.db"
    shutil.copyfile(ctx["db_path"], copy)
    copy.chmod(0o600)
    original = ctx["db_path"].read_bytes()

    source = tmp_path / "source.toml"
    source.write_text("original")
    source.chmod(0o600)
    authority = application_authority(tmp_path, source, monkeypatch)
    limits = ArchiveLimits()
    with (
        authority.maintenance(("core", "bootstrap.unbound"), 1) as session,
        session._capture_bound_sources((), staging, limits, limits.expanded_bytes),
    ):
        assert (
            process_credentials(
                publication,
                _calendar_inventory(copy),
                mode="exclude",
                encrypted=False,
            )
            == ()
        )
        remap_credential_copies(staging, plan, {record["file"]: copy})

    assert ctx["db_path"].read_bytes() == original
    with closing(sqlite3.connect(copy)) as db:
        (ref,) = db.execute(
            "SELECT secret_ref FROM external_calendar_accounts WHERE id=?",
            (ctx["active_id"],),
        ).fetchone()
    assert ref == json.loads(planned)["target_ref"]
    assert ref.startswith("caldav:recovery_")
    assert not list(staging.glob(".credential-*"))
