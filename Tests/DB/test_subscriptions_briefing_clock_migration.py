"""ADR-407 clock persistence across real file upgrades, recovery and edits."""

import sqlite3
from contextlib import closing
from datetime import UTC, datetime, timedelta, timezone
from pathlib import Path
from threading import Event

import pytest

from Tests.DB.fixtures.subscriptions_v3 import remove_clock_columns

from tldw_chatbook.Backup_Recovery.sqlite_validation import validate_candidate
from tldw_chatbook.DB.recovery_operations import recovery_adapters
from tldw_chatbook.DB.Subscriptions_DB import NoBriefingSourcesError, SubscriptionsDB
from tldw_chatbook.Subscriptions.watchlist_bundle_service import WatchlistBundleService

pytestmark = [pytest.mark.integration, pytest.mark.bootstrap_profile]
DAILY = dict(
    briefing_cadence_seconds=None,
    briefing_local_time="07:15",
    briefing_timezone="Asia/Kathmandu",
)
NOW = datetime(2026, 12, 16, 4, tzinfo=timezone(timedelta(hours=2)))


def _owner():
    return next(a for a in recovery_adapters() if a.owner_id == "db.subscriptions")


def _catalog(conn):
    return tuple(
        row[0]
        for row in conn.execute(
            "SELECT sql FROM sqlite_schema WHERE sql IS NOT NULL ORDER BY type,name"
        )
    )


def _legacy(path):
    with closing(SubscriptionsDB(path)) as db, db.transaction() as conn:
        conn.execute(
            "INSERT INTO subscriptions (name,type,source,check_frequency) VALUES ('Feed','rss','https://example.org',450)"
        )
        conn.execute(
            "INSERT INTO briefing_presets (name,roster_json) VALUES ('Saved','[]')"
        )
        conn.executemany(
            "INSERT INTO watchlists (name,briefing_cadence_seconds,briefing_selection_mode,default_briefing_preset_id) VALUES (?,?,'curated',1)",
            [("Off", None), ("Day", 86400), ("Custom", 9000)],
        )
        conn.execute(
            "INSERT INTO watchlist_sources (watchlist_id,subscription_id) VALUES (3,1)"
        )
        conn.execute(
            "INSERT INTO briefings (watchlist_id,status,body_markdown,created_at) VALUES (3,'complete','Keep','2026-12-15 08:00:00')"
        )
        conn.execute(
            "INSERT INTO briefings (watchlist_id,status,created_at) VALUES (3,'failed','2026-12-15 09:00:00')"
        )
        # Restore the exact earlier physical shape, checked against the captured catalog.
        remove_clock_columns(conn)
        conn.execute("UPDATE schema_version SET version=3")
        assert (3, _catalog(conn)) in _owner().schema_policy().schema_sql


@pytest.mark.parametrize("recover", [False, True])
def test_v3_legacy_clocks_survive_reopening_and_match_fresh_schema(tmp_path, recover):
    path = tmp_path / "v3.db"
    _legacy(path)
    if recover:
        assert validate_candidate(_owner(), path, Event(), migrate=True) == ()
        with closing(sqlite3.connect(path)) as conn:
            assert conn.execute("SELECT version FROM schema_version").fetchall() == [
                (10,)
            ]
    with closing(SubscriptionsDB(tmp_path / "new.db")) as fresh:
        expected = _catalog(fresh.conn)
    for _ in range(2):
        with closing(SubscriptionsDB(path)) as db:
            assert _catalog(db.conn) == expected
            assert [
                r[0] for r in db.conn.execute("SELECT version FROM schema_version")
            ] == [10]
            rows = [db.get_briefing_schedule(i) for i in (1, 2, 3)]
            assert [r["briefing_cadence_seconds"] for r in rows] == [None, 86400, 9000]
            assert db.list_briefing_schedules() == rows[1:]
            assert all(r["briefing_schedule_revision"] == 0 for r in rows)
            assert all(r["briefing_local_time"] is None for r in rows)
            assert rows[-1]["briefing_selection_mode"] == "curated"
            assert rows[-1]["default_preset_name"] == "Saved"
            assert rows[-1]["last_written_at"] == "2026-12-15 08:00:00"
            assert rows[-1]["last_attempt_at"] == "2026-12-15 09:00:00"
            assert db.get_subscription(1)["check_frequency"] == 450


def test_shipped_v4_sql_failure_rolls_back_schema_data_and_marker(
    tmp_path, monkeypatch
):
    path = tmp_path / "broken.db"
    _legacy(path)
    with closing(sqlite3.connect(path)) as conn:
        old = _catalog(conn)
        rows = conn.execute("SELECT * FROM watchlists").fetchall()
    read = Path.read_text

    def fault(file, *args, **kwargs):
        sql = read(file, *args, **kwargs)
        if file.name == "subscriptions_v3_to_v4_briefing_clock.sql":
            return sql + "\nDELETE FROM missing_table;\n"
        return sql

    monkeypatch.setattr(Path, "read_text", fault)
    db = SubscriptionsDB.__new__(SubscriptionsDB)
    with closing(db), pytest.raises(sqlite3.OperationalError, match="missing_table"):
        db.__init__(path)
    with closing(sqlite3.connect(path)) as conn:
        assert _catalog(conn) == old
        assert conn.execute("SELECT version FROM schema_version").fetchall() == [(3,)]
        assert conn.execute("SELECT * FROM watchlists").fetchall() == rows


def test_daily_slot_backup_restore_edit_and_off_keep_history(tmp_path):
    path = tmp_path / "source.db"
    backup = tmp_path / "backup.db"
    _legacy(path)
    with closing(SubscriptionsDB(path)) as db:
        row = db.set_watchlist_briefing_settings(
            3, **DAILY, now=NOW, expected_revision=0
        )
        assert row["briefing_schedule_revision"] == 1
        assert datetime.fromisoformat(row["briefing_activated_at"]) == NOW.astimezone(
            UTC
        )
        with db.transaction() as conn:
            conn.execute(
                "UPDATE watchlists SET briefing_last_claimed_date='2026-12-17' WHERE id=3"
            )
        saved = db.get_briefing_schedule(3)
        assert db.list_briefing_schedules()[-1] == saved
        with closing(sqlite3.connect(backup)) as target:
            db.conn.backup(target)
    assert validate_candidate(_owner(), backup, Event(), migrate=True) == ()
    with closing(SubscriptionsDB(backup)) as db:
        assert db.get_briefing_schedule(3) == saved
        assert (
            db.set_watchlist_briefing_settings(3, **DAILY, now=NOW + timedelta(days=2))
            == saved
        )
        with pytest.raises(ValueError, match="revision"):
            db.set_watchlist_briefing_settings(
                3,
                selection_mode="auto",
                default_preset_id=None,
                expected_revision=0,
                briefing_cadence_seconds=1,
            )
        assert db.get_briefing_schedule(3) == saved
        edited = db.set_watchlist_briefing_settings(
            3,
            briefing_local_time="08:30",
            briefing_timezone="UTC",
            now=NOW + timedelta(days=2),
        )
        assert edited["briefing_schedule_revision"] == 2
        assert edited["briefing_last_claimed_date"] is None
        assert edited["briefing_activated_at"] != saved["briefing_activated_at"]
        off = db.set_watchlist_briefing_settings(
            3, briefing_cadence_seconds=None, expected_revision=2
        )
        assert off["briefing_schedule_revision"] == 3
        assert all(
            off[key] is None
            for key in (*DAILY, "briefing_activated_at", "briefing_last_claimed_date")
        )
        assert (
            off["default_preset_name"] == "Saved"
            and off["briefing_selection_mode"] == "curated"
        )
        assert (
            off["member_count"] == 1
            and db.get_subscription(1)["check_frequency"] == 450
        )
        assert (
            db.conn.execute(
                "SELECT body_markdown FROM briefings WHERE id=1"
            ).fetchone()[0]
            == "Keep"
        )
        assert db.get_briefing_schedule(99) is None
        assert (
            db.set_watchlist_briefing_settings(3, briefing_cadence_seconds=None) == off
        )


def test_partial_and_mixed_timing_rejected_at_writer_and_sqlite_boundaries():
    with closing(SubscriptionsDB(":memory:")) as db:
        wid = WatchlistBundleService(db).create(name="Morning")["id"]
        with pytest.raises(NoBriefingSourcesError):
            db.set_watchlist_briefing_settings(wid, **DAILY)
        source = db.add_subscription(
            name="Feed", type="rss", source="https://example.org"
        )
        WatchlistBundleService(db).add_source(wid, source)
        before = db.get_briefing_schedule(wid)
        for invalid in [
            {**DAILY, "briefing_cadence_seconds": 120},
            {"briefing_local_time": "07:10"},
            {"briefing_timezone": "UTC"},
            {**DAILY, "briefing_local_time": "24:01"},
            {**DAILY, "briefing_timezone": "Invalid/Zone"},
            {**DAILY, "now": NOW.replace(tzinfo=None)},
        ]:
            with pytest.raises(ValueError):
                db.set_watchlist_briefing_settings(
                    wid, selection_mode="curated", **invalid
                )
            assert db.get_briefing_schedule(wid) == before
        with pytest.raises(sqlite3.IntegrityError), db.transaction() as conn:
            conn.execute(
                "INSERT INTO watchlists (name,briefing_timezone) VALUES ('Broken','UTC')"
            )
        db.set_watchlist_briefing_settings(wid, **DAILY)
        with pytest.raises(sqlite3.IntegrityError), db.transaction() as conn:
            conn.execute("UPDATE watchlists SET briefing_cadence_seconds=1")
        with pytest.raises(sqlite3.IntegrityError), db.transaction() as conn:
            conn.execute("UPDATE watchlists SET briefing_schedule_revision=-1")


@pytest.mark.parametrize("fixed", [True, False])
def test_off_while_globally_disabled_preserves_both_shared_memberships(tmp_path, fixed):
    import json

    from tldw_chatbook.Tools.watchlists_command_service import WatchlistsCommandService

    path = tmp_path / "shared.db"
    _legacy(path)
    with closing(SubscriptionsDB(path)) as db:
        lists = WatchlistBundleService(db)
        lists.add_source(2, 1)
        if fixed:
            db.set_watchlist_briefing_settings(3, **DAILY, now=NOW)
        other = db.get_briefing_schedule(2)
        command = WatchlistsCommandService(
            runtime_source_loader=lambda: "local",
            create_sources_batch=pytest.fail,
            create_collection=pytest.fail,
            update_collection_sources=pytest.fail,
            set_briefing_schedule=db.set_watchlist_briefing_settings,
            briefing_schedules_enabled=lambda: False,
        )
        result = command.set_briefing_schedule(
            {"collection_id": "local:watchlist:3", "cadence": "off"}
        )
        assert json.loads(result)["status"] == "ok"
    with closing(SubscriptionsDB(path)) as db:
        lists = WatchlistBundleService(db)
        assert lists.list_sources(2) == lists.list_sources(3) == [1]
        assert db.list_briefing_schedules() == [other]
        assert db.get_subscription(1)["is_active"]
        assert len(db.list_briefings(3)) == 2
