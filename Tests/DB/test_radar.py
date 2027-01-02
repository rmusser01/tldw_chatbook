"""Research Radar persistence and recovery."""

import sqlite3
from contextlib import closing
from pathlib import Path
from threading import Event

import pytest

from Tests.DB.fixtures.subscriptions_v3 import remove_radar_indexes
from tldw_chatbook.Backup_Recovery import sqlite_validation
from tldw_chatbook.Backup_Recovery.sqlite_validation import validate_candidate
from tldw_chatbook.DB.recovery_operations import recovery_adapters
from tldw_chatbook.DB.Subscriptions_DB import SubscriptionsDB
from tldw_chatbook.DB.research_radar import RadarStore, RadarProfile, Publication

pytestmark = [pytest.mark.integration, pytest.mark.bootstrap_profile]


def test_profiles(tmp_path):
    path = tmp_path / "radar.db"
    with closing(SubscriptionsDB(path)) as db:
        store = RadarStore(db)
        for invalid in (
            {"providers": ()},
            {"providers": ("pubmed",)},
            {"limit": 101},
            {"api_key": "secret"},
            {"limit": False},
        ):
            with pytest.raises(ValueError):
                store.create("Watch", RadarProfile(query="agents", **invalid))
        assert db.conn.execute("SELECT count(*) FROM subscriptions").fetchone()[0] == 0
        profile = RadarProfile(query="agents", exclusions=("news",))
        sid = store.create("Watch", profile)
        db.conn.execute("INSERT INTO radar_progress VALUES (?, 'arxiv', 'abc')", (sid,))
        db.conn.commit()
        store.edit(sid, 1, profile, paused=True, frequency=500)
        assert (
            db.conn.execute("SELECT cursor FROM radar_progress").fetchone()[0] == "abc"
        )
        with pytest.raises(ValueError):
            store.edit(sid, 1, profile, paused=False, frequency=500)
    with closing(SubscriptionsDB(path)) as db:
        store = RadarStore(db)
        saved = store.get(sid)
        assert (saved.profile, saved.revision, saved.paused, saved.frequency) == (
            profile,
            2,
            True,
            500,
        )
        with db.transaction() as conn:
            item = conn.execute(
                "INSERT INTO subscription_items(subscription_id,url,status) VALUES (?,'u','reviewed')",
                (sid,),
            ).lastrowid
        store.edit(sid, 2, RadarProfile(query="new"), paused=False, frequency=500)
        assert not db.conn.execute("SELECT * FROM radar_progress").fetchall()
        assert db.get_item_status(item) == "reviewed"
        db.delete_subscription(sid)
        assert not db.conn.execute("SELECT * FROM radar_profiles").fetchall()


def test_identity():
    with closing(SubscriptionsDB(":memory:")) as db:
        s = RadarStore(db)
        a, b = [
            s.create(name, RadarProfile(query=name)) for name in ("first", "second")
        ]

        def pub(key, doi=None, provider="arxiv", version="1"):
            return Publication(
                provider=provider, record_id=key, title="Same", doi=doi, version=version
            )

        first = s.observe(a, pub("1"))
        other = s.observe(b, pub("1", " https://doi.org/10.1234/X ", "openalex"))
        assert first.work_id != other.work_id
        bridged = s.observe(a, pub("1", "10.1234/x"))
        assert bridged.work_id == other.work_id
        assert s.observe(a, pub("1")).work_id == other.work_id
        assert s.observe(b, pub("1", "10.1234/x", "openalex")) == other
        assert s.observe(a, pub("2")).work_id != other.work_id
        conflict = s.observe(a, pub("1", "10.1234/Y"))
        assert conflict.conflict and conflict.work_id is None
        assert s.observe(a, pub("1", "10.1234/x", version="2")).work_id == other.work_id
        assert (
            db.conn.execute("SELECT count(*) FROM radar_observations").fetchone()[0]
            == 5
        )
        assert (
            db.conn.execute("SELECT count(*) FROM radar_conflicts").fetchone()[0] == 1
        )
        with pytest.raises(RuntimeError), db.transaction(immediate=True):
            s.observe(a, pub("rollback"))
            raise RuntimeError
        assert not db.conn.execute(
            "SELECT 1 FROM radar_aliases WHERE record_id='rollback'"
        ).fetchall()
        db.delete_subscription(a)
        assert s.observe(b, pub("1", "10.1234/x", "openalex")) == other
        assert db.conn.execute("SELECT count(*) FROM radar_works").fetchone()[0] == 1
        assert (
            db.conn.execute("SELECT count(*) FROM radar_observations").fetchone()[0]
            == 1
        )
        assert not db.conn.execute("PRAGMA foreign_key_check").fetchall()


@pytest.mark.parametrize("recovery", [True, False])
def test_v4_upgrade_and_rollback(tmp_path, monkeypatch, recovery):
    from Tests.DB.fixtures.subscriptions_v3 import remove_radar_tables

    path = tmp_path / "v4.db"
    with closing(SubscriptionsDB(path)) as db, db.transaction() as conn:
        conn.execute(
            "INSERT INTO subscriptions(name,type,source) VALUES ('Feed','rss','https://example.org')"
        )
        conn.execute(
            "INSERT INTO watchlists(name,briefing_cadence_seconds) VALUES ('Daily',86400)"
        )
        remove_radar_tables(conn)
        conn.execute("UPDATE schema_version SET version=4")
    original = Path.read_text

    def fail(file, *args, **kwargs):
        sql = original(file, *args, **kwargs)
        return (
            sql + "\nINSERT INTO broken VALUES(1);"
            if file.name.startswith("subscriptions_v4_to_v5")
            else sql
        )

    with monkeypatch.context() as m:
        m.setattr(Path, "read_text", fail)
        with pytest.raises(sqlite3.OperationalError):
            SubscriptionsDB(path)
    with closing(sqlite3.connect(path)) as conn:
        assert conn.execute("SELECT version FROM schema_version").fetchone() == (4,)
        assert not conn.execute(
            "SELECT name FROM sqlite_schema WHERE name LIKE 'radar_%'"
        ).fetchall()
    if recovery:
        owner = next(a for a in recovery_adapters() if a.owner_id == "db.subscriptions")
        assert validate_candidate(owner, path, Event(), migrate=True) == ()
    with closing(SubscriptionsDB(path)) as db:
        assert db.get_subscription(1)["name"] == "Feed"
        assert db.get_briefing_schedule(1)["briefing_cadence_seconds"] == 86400
        assert db.conn.execute("SELECT version FROM schema_version").fetchone()[0] == 11


def test_replay_preserves_source_local_review_states():
    with closing(SubscriptionsDB(":memory:")) as db:
        store = RadarStore(db)
        a, b = [store.create(name, RadarProfile(query=name)) for name in ("a", "b")]
        paper = Publication(
            provider="openalex", record_id="W1", doi="doi:10.1234/XYZ", title="Example"
        )
        with db.transaction() as conn:
            ids = [
                conn.execute(
                    "INSERT INTO subscription_items(subscription_id,url,status) VALUES (?,'https://example.com',?)",
                    (src, status),
                ).lastrowid
                for src, status in ((a, "reviewed"), (b, "new"))
            ]
            work = store.observe(a, paper, item_id=ids[0])
            assert store.observe(b, paper, item_id=ids[1]) == work
            assert store.observe(a, paper) == work
            with pytest.raises(ValueError):
                store.observe(a, paper, item_id=ids[1])
        assert [db.get_item_status(i) for i in ids] == ["reviewed", "new"]
        assert [
            r[0]
            for r in db.conn.execute(
                "SELECT item_id FROM radar_observations ORDER BY source_id"
            )
        ] == ids
        db.delete_subscription(a)
        assert db.get_item_status(ids[1]) == "new"
        assert store.observe(b, paper) == work


@pytest.mark.asyncio
async def test_reserved_source_cannot_run_as_api(monkeypatch):
    from tldw_chatbook.Subscriptions.local_watchlists_service import (
        LocalWatchlistsService,
    )

    with closing(SubscriptionsDB(":memory:")) as db:
        sid = RadarStore(db).create("Watch", RadarProfile(query="agents"))
        source = db.get_subscription(sid)
        assert not source["is_active"]
        service = LocalWatchlistsService(db_factory=lambda: db)
        monkeypatch.setattr(
            service,
            "_items_for_api_source",
            lambda *_: pytest.fail("generic API dispatch"),
        )
        with pytest.raises(ValueError, match="Research Radar"):
            await service._default_run_executor(source, db)


@pytest.mark.parametrize("recovery", [True, False])
def test_v5_analysis_migration_preserves_authorized_profile_and_can_rollback(
    tmp_path, monkeypatch, recovery
):
    path = tmp_path / "v5.db"
    with closing(SubscriptionsDB(path)) as db:
        source = RadarStore(db).create("Lab", RadarProfile(query="agent memory"))
        with db.transaction() as conn:
            for sql in (
                "DROP TABLE radar_passages",
                "DROP TABLE radar_evidence",
                "DROP TABLE radar_pairs",
                "DROP TABLE radar_choices",
                "DROP TABLE radar_days",
                "DROP TABLE radar_events",
                "DROP TABLE radar_jobs",
                "DROP TABLE radar_usage",
                "DROP TABLE radar_analysis_settings",
            ):
                conn.execute(sql)
            remove_radar_indexes(conn)
            conn.execute("UPDATE schema_version SET version=5")
    read = Path.read_text

    def broken(file, *args, **kwargs):
        sql = read(file, *args, **kwargs)
        return (
            sql + "\nINSERT INTO missing VALUES(1);"
            if file.name.startswith("subscriptions_v5_to_v6")
            else sql
        )

    with monkeypatch.context() as m:
        m.setattr(Path, "read_text", broken)
        with pytest.raises(sqlite3.OperationalError):
            SubscriptionsDB(path)
    with closing(sqlite3.connect(path)) as conn:
        assert conn.execute("SELECT version FROM schema_version").fetchone() == (5,)
        assert not conn.execute(
            "SELECT name FROM sqlite_schema WHERE name='radar_jobs'"
        ).fetchall()
    if recovery:
        owner = next(a for a in recovery_adapters() if a.owner_id == "db.subscriptions")
        assert validate_candidate(owner, path, Event(), migrate=True) == ()
    with closing(SubscriptionsDB(path)) as db:
        assert db.conn.execute("SELECT version FROM schema_version").fetchone()[0] == 11
        assert RadarStore(db).get(source).profile.query == "agent memory"
        assert not db.conn.execute("SELECT * FROM radar_analysis_settings").fetchall()


@pytest.mark.parametrize("recovery", [True, False])
def test_v6_upgrade_preserves_prior_evidence_and_never_invents_coverage(
    tmp_path, recovery
):
    path = tmp_path / "v6.db"
    with closing(SubscriptionsDB(path)) as db:
        sid = RadarStore(db).create("Lab", RadarProfile(query="agent memory"))
        with db.transaction() as conn:
            conn.execute(
                "INSERT INTO radar_analysis_settings VALUES(?,?,?,?,?,1)",
                (sid, "local", "m", 5000, 1),
            )
            conn.execute("UPDATE subscriptions SET is_active=1 WHERE id=?", (sid,))
            from Tests.Subscriptions.test_radar_insights import add

            for number, status in enumerate(("pending", "done"), 1):
                item = add(db, sid, "Study", number)
                conn.execute(
                    """INSERT INTO radar_jobs(job_key,source_id,item_id,endpoint,model,created,status,available)
                    VALUES(?,?,?,'local','m',0,?,0)""",
                    (f"old-{number}", sid, item, status),
                )
            remove_radar_indexes(conn)
            conn.execute("DROP TABLE radar_passages")
            conn.execute("DROP TABLE radar_evidence")
            conn.execute("DROP TABLE radar_pairs")
            conn.execute("DROP TABLE radar_choices")
            conn.execute("DROP TABLE radar_days")
            conn.execute("UPDATE schema_version SET version=6")
    if recovery:
        owner = next(a for a in recovery_adapters() if a.owner_id == "db.subscriptions")
        assert validate_candidate(owner, path, Event(), migrate=True) == ()
    with closing(SubscriptionsDB(path)) as db:
        assert db.conn.execute("SELECT version FROM schema_version").fetchone()[0] == 11
        assert db.conn.execute(
            "SELECT enabled FROM radar_analysis_settings WHERE source_id=?", (sid,)
        ).fetchone()[0]
        assert not db.conn.execute("SELECT * FROM radar_days").fetchall()
        from tldw_chatbook.Subscriptions.radar_analysis import AnalysisQueue

        from types import SimpleNamespace

        queue = AnalysisQueue(
            db,
            policy=None,
            route=lambda: SimpleNamespace(ready=True, endpoint="local", model="m"),
            pricing=lambda *_: SimpleNamespace(input_per_mtok=0, output_per_mtok=0),
        )
        from tldw_chatbook.Subscriptions.watchlist_bundle_service import (
            WatchlistBundleService,
        )

        # A migrated queue retains its history, but no list owns this source.
        assert queue.claim() is None
        with pytest.raises(ValueError, match="linked watch"):
            queue.enable(sid, "local", "m", tokens=5000, usd=1)
        bundles = WatchlistBundleService(db)
        bundles.add_source(bundles.create("Recovered")["id"], sid)
        assert queue.claim() is None
        store = RadarStore(db)
        saved = store.get(sid)
        store.edit(sid, saved.revision, saved.profile, frequency=3600, paused=False)
        assert queue.claim() is None
        queue.enable(sid, "local", "m", tokens=5000, usd=1)
        assert queue.claim() is not None
        jobs = db.conn.execute(
            "SELECT job_key,status FROM radar_jobs ORDER BY item_id"
        ).fetchall()
        assert len(jobs) == 2 and jobs[0][0] != "old-1" and jobs[0][1] == "reserved"
        assert tuple(jobs[1]) == ("old-2", "done")


@pytest.mark.parametrize("recovery", [True, False])
def test_v7_pair_upgrade_preserves_private_choices(tmp_path, recovery):
    path = tmp_path / "v7.db"
    with closing(SubscriptionsDB(path)) as db:
        sid = RadarStore(db).create("Review", RadarProfile(query="memory"))
        with db.transaction() as conn:
            conn.execute(
                "INSERT INTO radar_days VALUES (?, '2026-01-01','scope',1,0)", (sid,)
            )
            remove_radar_indexes(conn)
            conn.execute("DROP TABLE radar_passages")
            conn.execute("DROP TABLE radar_evidence")
            conn.execute("DROP TABLE radar_pairs")
            conn.execute("UPDATE schema_version SET version=7")
    if recovery:
        owner = next(a for a in recovery_adapters() if a.owner_id == "db.subscriptions")
        assert validate_candidate(owner, path, Event(), migrate=True) == ()
    with closing(SubscriptionsDB(path)) as db:
        assert db.conn.execute("SELECT version FROM schema_version").fetchone()[0] == 11
        assert db.conn.execute("SELECT complete FROM radar_days").fetchone()[0] == 1
        assert not db.conn.execute("SELECT * FROM radar_pairs").fetchall()


@pytest.mark.parametrize("recovery", [True, False])
def test_v8_upgrade_keeps_legacy_evidence_unknown(tmp_path, recovery):
    from Tests.Subscriptions.test_radar_insights import add
    from tldw_chatbook.Subscriptions.radar_history import history

    path = tmp_path / "legacy-receipts.db"
    with closing(SubscriptionsDB(path)) as db:
        sid = RadarStore(db).create("Lab", RadarProfile(query="sleep"))
        item = add(db, sid, "Old study", 1)
        with db.transaction() as conn:
            remove_radar_indexes(conn)
            conn.execute("DROP TABLE radar_passages")
            conn.execute("DROP TABLE radar_evidence")
            conn.execute("UPDATE schema_version SET version=8")
    if recovery:
        owner = next(a for a in recovery_adapters() if a.owner_id == "db.subscriptions")
        assert validate_candidate(owner, path, Event(), migrate=True) == ()
    with closing(SubscriptionsDB(path)) as db:
        assert db.conn.execute("SELECT version FROM schema_version").fetchone()[0] == 11
        assert "fingerprint unknown" in history(db, item)[0]["title"]
        assert not db.conn.execute("SELECT * FROM radar_evidence").fetchall()
        assert not db.conn.execute("PRAGMA foreign_key_check").fetchall()


@pytest.mark.parametrize("recovery", [True, False])
def test_v9_upgrade_never_invents_report_passages(tmp_path, recovery):
    path = tmp_path / "legacy-reports.db"
    with closing(SubscriptionsDB(path)) as db:
        RadarStore(db).create("Lab", RadarProfile(query="sleep"))
        with db.transaction() as conn:
            remove_radar_indexes(conn)
            conn.execute("DROP TABLE radar_passages")
            conn.execute("UPDATE schema_version SET version=9")
    if recovery:
        owner = next(a for a in recovery_adapters() if a.owner_id == "db.subscriptions")
        assert validate_candidate(owner, path, Event(), migrate=True) == ()
    with closing(SubscriptionsDB(path)) as db:
        assert db.conn.execute("SELECT version FROM schema_version").fetchone()[0] == 11
        assert db.conn.execute("SELECT count(*) FROM radar_profiles").fetchone()[0] == 1
        assert not db.conn.execute("SELECT * FROM radar_passages").fetchall()
        assert not db.conn.execute("PRAGMA foreign_key_check").fetchall()


def test_long_upgrade_scans_a_large_backup_only_twice(tmp_path, monkeypatch):
    """Seven steps once shared one budget, so 5,000 articles could not be restored."""
    from Tests.DB.fixtures.subscriptions_v3 import remove_radar_tables

    path = tmp_path / "large.db"
    with closing(SubscriptionsDB(path)) as db, db.transaction() as conn:
        conn.execute(
            "INSERT INTO subscriptions(name,type,source) VALUES ('Feed','rss','https://example.org')"
        )
        conn.executemany(
            "INSERT INTO subscription_items(subscription_id,url,title,content_hash) VALUES (1,?,'Title',?)",
            ((f"https://example.org/{i}", str(i)) for i in range(1500)),
        )
        remove_radar_tables(conn)
        conn.execute("UPDATE schema_version SET version=4")
    steps = [0]

    def count():
        steps[0] += 1000

    with closing(sqlite3.connect(path)) as conn:
        conn.set_progress_handler(count, 1000)
        conn.execute("PRAGMA foreign_key_check").fetchall()
        conn.execute("PRAGMA quick_check").fetchall()
    # Room for one scan of this data, and for the fixed cost of the checks.
    monkeypatch.setattr(sqlite_validation, "_STEPS_PER_BYTE", 0)
    monkeypatch.setattr(sqlite_validation, "_STEP_BUDGET", steps[0] * 5 // 2)
    scans = []
    check = sqlite_validation._check

    def record(*args, scan=True):
        scans.append(scan)
        return check(*args, scan=scan)

    monkeypatch.setattr(sqlite_validation, "_check", record)
    owner = next(a for a in recovery_adapters() if a.owner_id == "db.subscriptions")
    assert validate_candidate(owner, path, Event(), migrate=True) == ()
    # Source and result are scanned; every step between is still checked.
    assert scans == [True, False, *[False] * 6, True]


RADAR_CHILDREN = (
    ("idx_radar_aliases_work", "radar_aliases", "work_id=?"),
    ("idx_radar_choices_item", "radar_choices", "item_id=?"),
    ("idx_radar_events_item", "radar_events", "item_id=?"),
    ("idx_radar_evidence_change", "radar_evidence", "change_item=?"),
    ("idx_radar_evidence_item", "radar_evidence", "item_id=?"),
    ("idx_radar_jobs_item", "radar_jobs", "item_id=?"),
    ("idx_radar_observations_item", "radar_observations", "item_id=?"),
    (
        "idx_radar_observations_record",
        "radar_observations",
        "provider=? AND record_id=?",
    ),
    ("idx_radar_pairs_first", "radar_pairs", "first_item=?"),
    ("idx_radar_pairs_second", "radar_pairs", "second_item=?"),
)


@pytest.mark.parametrize("recovery", [True, False])
def test_v10_upgrade_indexes_every_cascade_lookup(tmp_path, recovery):
    """Deleting one item probes each child table. No probe may scan it."""
    path = tmp_path / "v10.db"
    with closing(SubscriptionsDB(path)) as db:
        RadarStore(db).create("Lab", RadarProfile(query="sleep"))
        with db.transaction() as conn:
            remove_radar_indexes(conn)
            conn.execute("UPDATE schema_version SET version=10")

    def plan(conn, table, where):
        args = (1,) * where.count("?")
        return " ".join(
            row[3]
            for row in conn.execute(
                f"EXPLAIN QUERY PLAN SELECT rowid FROM {table} WHERE {where}", args
            )
        )

    with closing(sqlite3.connect(path)) as old:
        for _, table, where in RADAR_CHILDREN:
            assert "SCAN" in plan(old, table, where)
    if recovery:
        owner = next(a for a in recovery_adapters() if a.owner_id == "db.subscriptions")
        assert validate_candidate(owner, path, Event(), migrate=True) == ()
    with closing(SubscriptionsDB(path)) as db:
        conn = db.conn
        assert conn.execute("SELECT version FROM schema_version").fetchone()[0] == 11
        assert conn.execute("SELECT count(*) FROM radar_profiles").fetchone()[0] == 1
        # No profile ever runs ANALYZE, so the plan must hold without statistics.
        assert not conn.execute(
            "SELECT 1 FROM sqlite_master WHERE name='sqlite_stat1'"
        ).fetchall()
        for index, table, where in RADAR_CHILDREN:
            assert index in plan(conn, table, where)
