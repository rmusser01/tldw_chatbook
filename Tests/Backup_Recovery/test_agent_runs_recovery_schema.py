"""Merged AgentRuns catalogs remain exact, with a bounded legacy migration."""

import sqlite3
from contextlib import closing
from pathlib import Path
from threading import Event

import pytest

from tldw_chatbook.Backup_Recovery.sqlite_validation import validate_candidate
from tldw_chatbook.DB.AgentRuns_DB import AgentRunsDB
from tldw_chatbook.DB.recovery_operations import _AGENT_RUNS_SCHEMA, recovery_adapters

# Literal CREATE statement from the native v19/v20 constructor, before v21.
_HISTORICAL_DEFINITIONS = "CREATE TABLE IF NOT EXISTS agent_definitions (\n                    id TEXT PRIMARY KEY,\n                    name TEXT NOT NULL,\n                    description TEXT NOT NULL DEFAULT '',\n                    instructions TEXT NOT NULL DEFAULT '',\n                    tool_allowlist TEXT NOT NULL DEFAULT '[]',\n                    model TEXT NOT NULL DEFAULT '',\n                    enabled INTEGER NOT NULL DEFAULT 1,\n                    max_wall_seconds REAL,\n                    deleted INTEGER NOT NULL DEFAULT 0,\n                    created_at TEXT NOT NULL,\n                    updated_at TEXT NOT NULL\n                )"

def owner():
    return next(row for row in recovery_adapters() if row.owner_id == "db.agent_runs")


def legacy(path: Path, version=18):
    schema = next(sql for version, sql in _AGENT_RUNS_SCHEMA if version == 18)
    with closing(sqlite3.connect(path)) as connection:
        # This literal catalog is the already qualified actual v18 layout.
        for sql in sorted(schema, key=lambda sql: not sql.startswith("CREATE TABLE")):
            if sql.startswith("CREATE TABLE sqlite_sequence"):
                continue
            if version in (19, 20) and sql.startswith("CREATE TABLE agent_definitions "):
                sql = _HISTORICAL_DEFINITIONS
            connection.execute(sql)
        if version == 20:
            from tldw_chatbook.DB.recovery_operations import (
                _AGENT_WORKTREES_INDEX,
                _AGENT_WORKTREES_TABLE,
            )

            connection.execute(_AGENT_WORKTREES_TABLE)
            connection.execute(_AGENT_WORKTREES_INDEX)
        connection.execute("INSERT INTO schema_version VALUES (?)", (version,))
        connection.execute(
            "INSERT INTO agent_definitions(id,name,created_at,updated_at) VALUES ('kept','Saved preset','then','then')"
        )
        connection.execute(
            "INSERT INTO agent_runs(id,conversation_id,agent_kind,status,result,created_at,updated_at) "
            "VALUES ('retained-run','saved-conversation','primary','completed','saved result','then','then')"
        )
        connection.commit()
    path.chmod(0o600)
    return path


@pytest.mark.parametrize("route", ["legacy", "fresh", "native_migrated", "native_v19", "native_v20"])
def test_exact_agent_catalogs_validate_without_rewriting(tmp_path, route):
    path = tmp_path / "agents.db"
    if route != "fresh":
        legacy(path, {"native_v19": 19, "native_v20": 20}.get(route, 18))
    if route != "legacy":
        from tldw_chatbook.DB.AgentRuns_DB import AgentRunsDB

        database = AgentRunsDB(path)
        database.close()
    before = path.read_bytes()
    assert validate_candidate(owner(), path, Event(), migrate=False) == ()
    assert path.read_bytes() == before


def test_legacy_agent_candidate_migration_preserves_history(tmp_path):
    path = legacy(tmp_path / "agents.db")
    assert validate_candidate(owner(), path, Event(), migrate=True) == ()
    with closing(sqlite3.connect(path)) as connection:
        assert connection.execute(
            "SELECT MAX(version) FROM schema_version"
        ).fetchone() == (AgentRunsDB._CURRENT_SCHEMA_VERSION,)
        assert connection.execute(
            "SELECT id,name,provider,params_json,max_wall_seconds FROM agent_definitions"
        ).fetchall() == [("kept", "Saved preset", "", "{}", None)]
        assert connection.execute(
            "SELECT id,conversation_id,status,result,resolved_provider,resolved_model,resolved_base_url,resolved_params_json FROM agent_runs"
        ).fetchall() == [
            (
                "retained-run",
                "saved-conversation",
                "completed",
                "saved result",
                None,
                None,
                None,
                None,
            )
        ]
    assert validate_candidate(owner(), path, Event(), migrate=False) == ()


@pytest.mark.parametrize(
    "alteration",
    [
        "extra_table",
        "future_version",
        "relabeled_legacy",
        "v21_stamped_v22",
        "v22_stamped_v21",
        "v23_stamped_v22",
    ],
)
def test_unknown_agent_schema_or_version_refuses(tmp_path, alteration):
    path = tmp_path / "agents.db"
    if alteration in {"v21_stamped_v22", "v22_stamped_v21"}:
        catalog_version, stamp = (21, 22) if alteration == "v21_stamped_v22" else (22, 21)
        schema = next(schema for version, schema in _AGENT_RUNS_SCHEMA if version == catalog_version)
        with closing(sqlite3.connect(path)) as connection:
            for sql in sorted(
                schema, key=lambda sql: not sql.startswith("CREATE TABLE")
            ):
                if not sql.startswith("CREATE TABLE sqlite_sequence"):
                    connection.execute(sql)
            connection.execute("INSERT INTO schema_version VALUES (?)", (stamp,))
            connection.commit()
        path.chmod(0o600)
    elif alteration == "relabeled_legacy":
        legacy(path)
    else:
        from tldw_chatbook.DB.AgentRuns_DB import AgentRunsDB

        database = AgentRunsDB(path)
        database.close()
    with closing(sqlite3.connect(path)) as connection:
        if alteration == "extra_table":
            connection.execute("CREATE TABLE unrecognized(payload TEXT)")
        elif alteration == "v23_stamped_v22":
            connection.execute("DELETE FROM schema_version")
            connection.execute("INSERT INTO schema_version VALUES (22)")
        elif alteration not in {"v21_stamped_v22", "v22_stamped_v21"}:
            connection.execute(
                "INSERT INTO schema_version VALUES (?)",
                (
                    21
                    if alteration == "relabeled_legacy"
                    else AgentRunsDB._CURRENT_SCHEMA_VERSION + 1,
                ),
            )
        connection.commit()
    before = path.read_bytes()
    assert validate_candidate(owner(), path, Event(), migrate=True)
    assert path.read_bytes() == before


@pytest.mark.parametrize(
    "case",
    [
        "outside_window",
        "wrong_owner",
        "wrong_table",
        "wrong_index",
        "wrong_database",
        "wrong_reindex",
        "row_delete",
        "unrelated_trigger",
        "writable_schema",
        "other_database_trigger",
    ],
)
def test_agent_migration_authority_is_exact_and_temporary(tmp_path, case):
    from tldw_chatbook.DB.private_sqlite import open_recovery_validation

    path = legacy(tmp_path / "agents.db")
    with open_recovery_validation(
        "db.agent_runs", path, writable=True, with_restrictions=True
    ) as (connection, restrictions):
        restrictions.migrating = case != "outside_window"
        restrictions.migration_owner = (
            "research.local" if case == "wrong_owner" else "db.agent_runs"
        )
        sql = {
            "outside_window": "CREATE TABLE agent_worktrees(run_id TEXT PRIMARY KEY)",
            "wrong_owner": "CREATE TABLE agent_worktrees(run_id TEXT PRIMARY KEY)",
            "wrong_table": "CREATE TABLE unrelated(payload TEXT)",
            "wrong_index": "CREATE INDEX unrelated ON agent_definitions(name)",
            "wrong_database": "CREATE TEMP TABLE agent_worktrees(run_id TEXT PRIMARY KEY)",
            "wrong_reindex": "REINDEX idx_agent_definitions_name",
            "row_delete": "DELETE FROM agent_definitions",
            "unrelated_trigger": "DROP TRIGGER automatic_run_chain_immutable",
            "writable_schema": "PRAGMA writable_schema=ON",
            "other_database_trigger": "CREATE TEMP TRIGGER automatic_chain_root_insert AFTER INSERT ON agent_definitions BEGIN SELECT 1; END",
        }[case]
        with pytest.raises(sqlite3.DatabaseError):
            connection.execute(sql)


def test_agent_migration_cancellation_rolls_back_all_schema_and_rows(
    tmp_path, monkeypatch
):
    from tldw_chatbook.Backup_Recovery import sqlite_validation as validation

    path = legacy(tmp_path / "agents.db")
    before = path.read_bytes()
    cancel = Event()
    native = validation._Restrictions.authorize

    def interrupted(self, action, first, second, database, source):
        if self.migrating and action == sqlite3.SQLITE_ALTER_TABLE:
            cancel.set()
        return native(self, action, first, second, database, source)

    monkeypatch.setattr(validation._Restrictions, "authorize", interrupted)
    assert validate_candidate(owner(), path, cancel, migrate=True) == ("cancelled",)
    assert path.read_bytes() == before
    assert validate_candidate(owner(), path, Event(), migrate=False) == ()


def test_fixed_v21_to_v22_recovery_route_preserves_historical_variants(tmp_path):
    for index, schema in enumerate(
        sql for version, sql in _AGENT_RUNS_SCHEMA if version == 21
    ):
        path = tmp_path / f"predecessor-{index}.db"
        with closing(sqlite3.connect(path)) as connection:
            for sql in sorted(
                schema, key=lambda sql: not sql.startswith("CREATE TABLE")
            ):
                if sql.startswith("CREATE TABLE sqlite_sequence"):
                    continue
                connection.execute(sql)
            connection.execute("INSERT INTO schema_version VALUES (21)")
            connection.execute(
                "INSERT INTO agent_definitions(id,name,max_wall_seconds,provider,params_json,created_at,updated_at) VALUES ('kept','Kept',12.5,'openai','{}','then','then')"
            )
            connection.execute(
                "INSERT INTO automatic_work_chains(id,conversation_id,root_submission_id,limits_json,created_at,last_observed_at) VALUES ('kept-chain','conversation','root','{}',1.0,2.0)"
            )
            connection.execute(
                "INSERT INTO automatic_work_reservations(id,chain_id,owner_id,kind,amount,state,actual_amount,created_at,updated_at) VALUES ('kept-reservation','kept-chain','owner','tokens',25,'settled',17,1.0,2.0)"
            )
            connection.commit()
        path.chmod(0o600)
        assert validate_candidate(owner(), path, Event(), migrate=True) == ()
        with closing(sqlite3.connect(path)) as connection:
            assert connection.execute(
                "SELECT MAX(version) FROM schema_version"
            ).fetchone() == (AgentRunsDB._CURRENT_SCHEMA_VERSION,)
            assert connection.execute(
                "SELECT max_wall_seconds,provider,params_json FROM agent_definitions"
            ).fetchall() == [(12.5, "openai", "{}")]
            assert connection.execute(
                "SELECT id,conversation_id,root_submission_id,limits_json,created_at,last_observed_at,allowance_root_chain_id FROM automatic_work_chains"
            ).fetchall() == [
                ("kept-chain", "conversation", "root", "{}", 1.0, 2.0, None)
            ]
            assert connection.execute(
                "SELECT id,chain_id,owner_id,kind,amount,state,actual_amount,created_at,updated_at FROM automatic_work_reservations"
            ).fetchall() == [
                (
                    "kept-reservation",
                    "kept-chain",
                    "owner",
                    "tokens",
                    25,
                    "settled",
                    17,
                    1.0,
                    2.0,
                )
            ]
            assert not connection.execute("PRAGMA foreign_key_check").fetchall()
        assert validate_candidate(owner(), path, Event(), migrate=False) == ()


def _seed_v31_queued_predecessor(path):
    schema = next(sql for version, sql in _AGENT_RUNS_SCHEMA if version == 31)
    with closing(sqlite3.connect(path)) as conn:
        for sql in sorted(schema, key=lambda sql: not sql.startswith("CREATE TABLE")):
            if not sql.startswith("CREATE TABLE sqlite_sequence"):
                conn.execute(sql)
        conn.executemany("INSERT INTO schema_version VALUES (?)", [(version,) for version in range(4, 32)])
        conn.execute(
            """INSERT INTO automatic_work_chains
               (id, conversation_id, root_submission_id, limits_json, created_at,
                last_observed_at)
               VALUES ('kept-chain', 'chat', 'original', '{}', 1, 2)"""
        )
        conn.execute(
            """INSERT INTO agent_runs
               (id, conversation_id, agent_kind, status, result, created_at, updated_at,
                work_chain_id)
               VALUES ('kept-run', 'chat', 'primary', 'done', 'saved answer', 'then',
                       'then', 'kept-chain')"""
        )
        conn.execute(
            """INSERT INTO agent_run_steps(run_id, seq, payload, created_at)
               VALUES ('kept-run', 10000010, ?, 'then')""",
            ('{"index":10000010,"kind":"agent_run_completed","status":"done"}',),
        )
        conn.commit()
    path.chmod(0o600)


@pytest.mark.parametrize("route", ["fresh", "native", "staged"])
def test_queued_receipt_catalog_accepts_fresh_and_upgraded_databases(tmp_path, route):
    from shutil import copyfile

    from tldw_chatbook.Agents.automatic_work_budget import AutomaticWorkRefused
    from tldw_chatbook.Backup_Recovery.sqlite_validation import (
        normalize_detached_candidate,
        validated_schema_version,
    )

    source = tmp_path / "source.db"
    final = tmp_path / "normalized.db"
    opened = source
    if route != "fresh":
        _seed_v31_queued_predecessor(source)
    if route == "staged":
        prior = source.read_bytes()
        opened = tmp_path / "staged.db"
        copyfile(source, opened)
        opened.chmod(0o600)
        assert validate_candidate(owner(), opened, Event(), migrate=True) == ()
        assert source.read_bytes() == prior
    else:
        with closing(AgentRunsDB(source, reconcile_on_init=False)) as db:
            assert db._CURRENT_SCHEMA_VERSION == 32
            if route == "fresh":
                arguments = {
                    "entry_id": "queued-entry",
                    "run_id": "queued-child",
                    "conversation_id": "chat",
                    "runtime_owner_id": "source-owner",
                    "definition_id": "definition",
                    "definition_fingerprint": "fingerprint",
                    "owner_message_id": "queued-message",
                    "source_parent_message_id": None,
                    "run_fields": {"task": "a task"},
                }
                db.automatic_work.recover(current_owner_id="source-owner")
                receipt, created = db.accept_queued_child(**arguments)
                assert created
                assert db.set_terminal_with_step(
                    receipt.run_id,
                    "done",
                    "queued answer",
                    {"index": 10_000_010, "kind": "agent_run_completed", "status": "done"},
                    queued_receipt=receipt,
                )
    assert owner().validate(opened) == ()
    assert normalize_detached_candidate(owner(), opened, final, Event()) == 32
    assert validated_schema_version(owner(), final, Event()) == 32
    with closing(AgentRunsDB(final, reconcile_on_init=False)) as db:
        if route == "fresh":
            result = db.get_run(receipt.run_id)
            assert result["result"] == "queued answer"
            assert result["launch_origin"] == "queued_user"
            assert result["queued_settled_at"]
            db.automatic_work.recover(current_owner_id="replacement")
            with pytest.raises(AutomaticWorkRefused):
                db.accept_queued_child(**arguments)
            with pytest.raises((ValueError, AutomaticWorkRefused)):
                db.accept_queued_child(**{**arguments, "runtime_owner_id": "replacement"})
        else:
            result = db.get_run("kept-run")
            assert result["result"] == "saved answer"
            assert result["work_chain_id"] == "kept-chain"
            assert result["queued_settled_at"] is None
            assert [step["kind"] for step in result["steps"]] == ["agent_run_completed"]
            with db.connection() as conn:
                assert tuple(conn.execute(
                    "SELECT id, root_submission_id FROM automatic_work_chains"
                ).fetchone()) == ("kept-chain", "original")


def test_queued_receipt_recovery_cancellation_keeps_v31_catalog(tmp_path, monkeypatch):
    from tldw_chatbook.Backup_Recovery import sqlite_validation as validation

    path = tmp_path / "predecessor.db"
    _seed_v31_queued_predecessor(path)
    before = path.read_bytes()
    cancelled = Event()
    original = validation._Restrictions.authorize

    def cancel_on_alter(self, action, first, second, database, source):
        if self.migrating and action == sqlite3.SQLITE_ALTER_TABLE and second == "agent_runs":
            cancelled.set()
        return original(self, action, first, second, database, source)

    monkeypatch.setattr(validation._Restrictions, "authorize", cancel_on_alter)
    assert validate_candidate(owner(), path, cancelled, migrate=True) == ("cancelled",)
    assert path.read_bytes() == before
    assert owner().validate(path) == ()
