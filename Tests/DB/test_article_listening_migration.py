"""Real historical stores and the constructor-free recovery migration."""

import sqlite3
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from threading import Barrier, Event

import pytest

from tldw_chatbook.Backup_Recovery.sqlite_validation import validate_candidate
from tldw_chatbook.DB.recovery_operations import (
    _SUBSCRIPTIONS_SCHEMA,
    _subscriptions_chachanotes_stamps,
    recovery_adapters,
)
from tldw_chatbook.DB.Subscriptions_DB import SubscriptionsDB


from Tests.DB.historical_subscriptions import catalog, historical_database


def test_custody_witness_has_strict_sql_and_recovery_bounds(tmp_path):
    from tldw_chatbook.DB.subscriptions_schema import listening_issues

    with closing(SubscriptionsDB(tmp_path / "source.db")) as db:
        c = db.conn
        assert "custody_witness" in {
            r[1] for r in c.execute("PRAGMA table_info(article_audio)")
        }
        c.execute(
            "INSERT INTO article_audio(file_key,profile,status) VALUES (?,?, 'pending_delete')",
            ("0" * 32 + ".wav", "a" * 24),
        )
        for value in (None, "1" * 64):
            c.execute("UPDATE article_audio SET custody_witness=?", (value,))
            assert listening_issues(c) == ()
        for value in ("1" * 64 + "\x00" + "X" * 65536, "A" * 64, b"b" * 64, "0" * 63):
            with pytest.raises(sqlite3.IntegrityError):
                c.execute("UPDATE article_audio SET custody_witness=?", (value,))
            c.execute("PRAGMA ignore_check_constraints=ON")
            c.execute("UPDATE article_audio SET custody_witness=?", (value,))
            queries = []
            c.set_trace_callback(queries.append)
            try:
                assert listening_issues(c) == ("invalid_listening_state",)
            finally:
                c.set_trace_callback(None)
            assert not any(
                "SELECT * FROM article_audio" in statement for statement in queries
            )
            c.execute("PRAGMA ignore_check_constraints=OFF")
        c.rollback()


def test_listening_lookups_choose_their_indexes_without_statistics(tmp_path):
    with closing(SubscriptionsDB(tmp_path / "plans.db")) as db:
        c = db.conn
        assert not c.execute(
            "SELECT 1 FROM sqlite_schema WHERE name='sqlite_stat1'"
        ).fetchone()
        for index, query in (
            (
                "idx_article_audio_lru",
                "SELECT generation FROM article_audio WHERE (item_id,profile,speech_hash,converter,voice_hash,"
                "dependency_hash)=(1,'p','s','c','v','d') AND status='ready' ORDER BY last_used DESC,generation DESC",
            ),
            (
                "idx_article_audio_identity",
                "SELECT 1 FROM article_audio WHERE item_id=1",
            ),
            (
                "idx_listening_entries_item",
                "SELECT 1 FROM listening_entries WHERE item_id=1",
            ),
            (
                "idx_listening_entries_artifact",
                "SELECT EXISTS(SELECT 1 FROM listening_entries e WHERE e.artifact=a.generation) "
                "FROM article_audio a WHERE profile='p' ORDER BY generation",
            ),
        ):

            def plan(tail=""):
                # EXPLAIN never re-prepares, so a repeat needs different text to
                # miss the connection's statement cache and see the new schema.
                return " ".join(
                    row[3] for row in c.execute("EXPLAIN QUERY PLAN " + query + tail)
                )

            assert index in plan() and "TEMP B-TREE" not in plan()
            c.execute("BEGIN")
            c.execute(f"DROP INDEX {index}")
            assert index not in plan(" ")
            c.rollback()


def test_triggers_run_on_every_sqlite_the_app_supports(tmp_path):
    """SQLite before 3.38 has no unixepoch(), and every delete compiles a trigger."""
    with closing(SubscriptionsDB(tmp_path / "triggers.db")) as db:
        triggers = db.conn.execute(
            "SELECT sql FROM sqlite_schema WHERE type='trigger' AND name LIKE 'listening%'"
        ).fetchall()
    assert len(triggers) == 2
    assert not any("unixepoch" in row[0] for row in triggers)


@pytest.mark.parametrize("existing", [None, 3, 4])
def test_concurrent_initializers_install_exact_current_schema(tmp_path, existing):
    path = tmp_path / "subscriptions.db"
    if existing:
        historical_database(path, version=existing)
    barrier = Barrier(2)

    def construct():
        barrier.wait(timeout=10)
        with closing(SubscriptionsDB(path)) as db:
            assert (
                db.conn.execute("SELECT version FROM schema_version").fetchall()[0][0]
                == 5
            )
            return catalog(db.conn)

    with ThreadPoolExecutor(2) as pool:
        first, second = pool.map(lambda _: construct(), range(2))
    assert first == second
    assert (5, first) in _SUBSCRIPTIONS_SCHEMA
    assert sum(s.startswith("CREATE TABLE listening_") for s in first) == 2


@pytest.mark.parametrize("version", [3, 4])
@pytest.mark.parametrize("recover", [False, True])
def test_populated_store_keeps_every_row_through_the_upgrade(
    tmp_path, version, recover
):
    path = tmp_path / "historical.db"
    historical_database(path, version=version)
    clock = version == 4
    with closing(sqlite3.connect(path)) as con, con:
        con.execute(
            "INSERT INTO subscriptions(id,name,type,source) VALUES (1,'Feed','rss','https://example.org')"
        )
        con.execute(
            "INSERT INTO subscription_items(id,subscription_id,url,title,content) "
            "VALUES (7,1,'https://example.org/a','Saved','Body')"
        )
        con.execute("INSERT INTO watchlists(id,name) VALUES (2,'Morning')")
        if clock:
            con.execute(
                "UPDATE watchlists SET briefing_local_time='07:15',briefing_timezone='UTC',"
                "briefing_activated_at='2026-12-16T04:00:00+00:00',"
                "briefing_last_claimed_date='2026-12-17',briefing_schedule_revision=3"
            )
        con.execute(
            "INSERT INTO watchlist_sources(watchlist_id,subscription_id) VALUES (2,1)"
        )
        con.execute(
            "INSERT INTO briefings(id,watchlist_id,status,body_markdown) "
            "VALUES (5,2,'complete','Keep [item 7]')"
        )
        tables = [
            row[0]
            for row in con.execute(
                "SELECT name FROM sqlite_schema WHERE type='table' "
                "AND name NOT LIKE '%_fts%' AND name<>'schema_version'"
            )
        ]

        def rows(connection):
            return {
                # v4 appends columns, so compare the ones the old store had.
                name: [
                    tuple(row)[: widths[name]]
                    for row in connection.execute(
                        f"SELECT * FROM {name} ORDER BY rowid"
                    )
                ]
                for name in tables
            }

        widths = {
            name: len(con.execute(f"PRAGMA table_info({name})").fetchall())
            for name in tables
        }
        before = rows(con)
    if recover:
        adapter = next(
            o for o in recovery_adapters() if o.owner_id == "db.subscriptions"
        )
        assert validate_candidate(adapter, path, Event(), migrate=True) == ()
    with closing(SubscriptionsDB(path)) as db:
        assert rows(db.conn) == before
        assert db.conn.execute("SELECT version FROM schema_version").fetchone()[0] == 5
        assert (db.get_briefing_schedule(2)["briefing_local_time"] == "07:15") == clock
        assert db.delete_subscription(1)
        assert not db.conn.execute("SELECT * FROM subscription_items").fetchall()


@pytest.mark.parametrize("version", [3, 4])
def test_migration_failure_preserves_exact_old_store_then_retries(tmp_path, version):
    path = tmp_path / "historical.db"
    historical_database(path, version=version)
    with closing(sqlite3.connect(path)) as con, con:
        before = catalog(con)
        con.execute(
            "CREATE TRIGGER refuse_stamp BEFORE INSERT ON schema_version "
            "WHEN NEW.version = 5 BEGIN SELECT RAISE(ABORT,'test failure'); END"
        )
    with pytest.raises(sqlite3.Error, match="test failure"):
        SubscriptionsDB(path)
    with closing(sqlite3.connect(path)) as con, con:
        con.execute("DROP TRIGGER refuse_stamp")
        assert con.execute("SELECT version FROM schema_version").fetchall() == [
            (version,)
        ]
        assert catalog(con) == before
    with closing(SubscriptionsDB(path)) as db:
        assert db.conn.execute("SELECT version FROM schema_version").fetchone()[0] == 5


def test_recovery_migrates_only_qualified_lineages_and_preserves_stamps(tmp_path):
    adapter = next(o for o in recovery_adapters() if o.owner_id == "db.subscriptions")
    policy = adapter.schema_policy()
    predecessors = [s for v, s in policy.schema_sql if v == 4]
    successors = [s for v, s in policy.schema_sql if v == 5]
    assert len(successors) == len(predecessors) > 1
    for previous, current in zip(predecessors, successors, strict=True):
        assert set(previous) < set(current)
        assert _subscriptions_chachanotes_stamps(
            previous
        ) == _subscriptions_chachanotes_stamps(current)
    path = tmp_path / "historical.db"
    historical_database(path)
    assert validate_candidate(adapter, path, Event(), migrate=True) == ()
    with closing(sqlite3.connect(path)) as con, con:
        assert con.execute("SELECT version FROM schema_version").fetchall() == [(5,)]
        con.execute("CREATE TABLE unexpected(value)")
    assert validate_candidate(adapter, path, Event(), migrate=False)


def test_listening_migration_authorizer_checks_index_target_and_phase():
    from tldw_chatbook.Backup_Recovery.sqlite_validation import _Restrictions

    with closing(sqlite3.connect(":memory:")) as c:
        rules = _Restrictions(c)
        rules.migrating = True
        rules.migration_owner = "db.subscriptions"
        action = sqlite3.SQLITE_CREATE_INDEX
        assert (
            rules.authorize(
                action, "idx_listening_entries_item", "listening_entries", "main", None
            )
            == sqlite3.SQLITE_DENY
        )
        rules.article_listening_migration = True
        assert (
            rules.authorize(
                action, "idx_listening_entries_item", "listening_entries", "main", None
            )
            == sqlite3.SQLITE_OK
        )
        assert (
            rules.authorize(
                action, "idx_listening_entries_item", "subscriptions", "main", None
            )
            == sqlite3.SQLITE_DENY
        )
        assert (
            rules.authorize(
                action,
                "idx_listening_entries_item",
                "listening_entries",
                "main",
                "other",
            )
            == sqlite3.SQLITE_DENY
        )
