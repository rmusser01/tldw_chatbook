"""Queued acceptance and settlement against real AgentRuns storage."""

import sqlite3
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing, contextmanager
from dataclasses import replace
from threading import Barrier

import pytest

from Tests.agent_runs_owner import owned_agent_runs_db
from tldw_chatbook.Agents.automatic_work_budget import AutomaticWorkRefused
from tldw_chatbook.DB.AgentRuns_DB import AgentRunsDB


def accept(db, **overrides):
    fields = {
        "entry_id": "queued-entry",
        "run_id": "queued-run",
        "conversation_id": "conversation",
        "runtime_owner_id": "owner",
        "definition_id": "definition",
        "definition_fingerprint": "fingerprint",
        "owner_message_id": "queued-message",
        "source_parent_message_id": "parent-message",
        "run_fields": {"task": "A delegated task", "budget": {"max_steps": 4}},
    }
    fields.update(overrides)
    return db.accept_queued_child(**fields)


@pytest.fixture
def db(tmp_path):
    with closing(owned_agent_runs_db(tmp_path / "agent_runs.db")) as database:
        database.automatic_work.recover(current_owner_id="owner")
        yield database


def test_duplicate_entry_returns_one_receipt_and_one_chain(db):
    aligned = Barrier(2)

    def launch(run_id):
        with closing(owned_agent_runs_db(db.db_path, reconcile_on_init=False)) as reader:
            aligned.wait(timeout=5)
            return accept(reader, run_id=run_id)

    with ThreadPoolExecutor(max_workers=2) as pool:
        first, second = pool.map(launch, ("first", "second"))

    assert first[0] == second[0]
    assert sorted((first[1], second[1])) == [False, True]
    receipt = first[0]
    row = db.get_run(receipt.run_id)
    assert row["parent_run_id"] is None
    assert row["agent_kind"] == "subagent"
    assert row["launch_origin"] == "queued_user"
    assert row["budget"] == {"max_steps": 4}
    with db.connection() as conn:
        assert conn.execute("SELECT COUNT(*) FROM agent_runs").fetchone()[0] == 1
        assert [
            tuple(r)
            for r in conn.execute(
                "SELECT id, root_submission_id FROM automatic_work_chains"
            )
        ] == [(receipt.work_chain_id, "queued-user:queued-entry")]


def test_commit_failure_leaves_no_run_or_chain(db):
    with db.connection() as conn:
        conn.executescript(
            "CREATE TABLE reject_at_commit (missing_id TEXT REFERENCES agent_runs(id) "
            "DEFERRABLE INITIALLY DEFERRED);"
            "CREATE TRIGGER reject_queued_run AFTER INSERT ON agent_runs "
            "BEGIN INSERT INTO reject_at_commit VALUES ('missing'); END;"
        )

    with pytest.raises(sqlite3.IntegrityError, match="FOREIGN KEY"):
        accept(db)

    with db.connection() as conn:
        assert conn.execute("SELECT COUNT(*) FROM agent_runs").fetchone()[0] == 0
        assert (
            conn.execute("SELECT COUNT(*) FROM automatic_work_chains").fetchone()[0]
            == 0
        )
        assert not conn.in_transaction


@pytest.mark.parametrize(
    "changed",
    [
        {"conversation_id": "other"},
        {"definition_id": "other"},
        {"definition_fingerprint": "different"},
        {"source_parent_message_id": "other"},
        {"owner_message_id": "other"},
        {"runtime_owner_id": "other"},
    ],
)
def test_changed_scope_cannot_reuse_entry(db, changed):
    original, created = accept(db)
    assert created
    with pytest.raises((ValueError, AutomaticWorkRefused)):
        accept(db, **changed)
    assert accept(db) == (original, False)


def test_restart_lookup_is_not_launch_authority(db):
    original, created = accept(db)
    assert created
    with closing(owned_agent_runs_db(db.db_path, reconcile_on_init=False)) as reopened:
        assert (
            reopened.get_queued_child_receipt(
                original.entry_id,
                conversation_id=original.conversation_id,
                runtime_owner_id="owner",
            )
            == original
        )
        reopened.automatic_work.recover(current_owner_id="replacement")
        with pytest.raises(AutomaticWorkRefused):
            accept(reopened)
        with pytest.raises((ValueError, AutomaticWorkRefused)):
            accept(reopened, runtime_owner_id="replacement")


def test_settlement_requires_exact_receipt_and_preserves_first_result(db):
    receipt, _ = accept(db)
    terminal = {"index": 10_000_010, "kind": "agent_run_completed", "status": "done"}
    wrong_receipt = replace(receipt, owner_message_id="wrong-message")
    with pytest.raises((ValueError, AutomaticWorkRefused)):
        db.set_terminal_with_step(
            receipt.run_id,
            "done",
            "wrong result",
            terminal,
            queued_receipt=wrong_receipt,
        )
    assert db.get_run(receipt.run_id)["status"] == "running"
    assert db.set_terminal_with_step(
        receipt.run_id, "done", "confirmed", terminal, queued_receipt=receipt
    )
    assert not db.set_terminal_with_step(
        receipt.run_id, "done", "late", terminal, queued_receipt=receipt
    )
    row = db.get_run_metadata(receipt.run_id)
    assert row["result"] == "confirmed"
    assert row["queued_settled_at"]


def test_shared_memory_receipt_is_visible_in_worker_and_isolated_from_other_stores():
    with (
        closing(AgentRunsDB(":memory:")) as db,
        closing(AgentRunsDB(":memory:")) as other,
        ThreadPoolExecutor(max_workers=1) as pool,
    ):
        db.automatic_work.recover(current_owner_id="owner")
        receipt, _ = pool.submit(accept, db).result(timeout=5)
        assert db.get_run(receipt.run_id)["launch_origin"] == "queued_user"
        assert other.get_run(receipt.run_id) is None


def test_receipt_reads_use_the_queued_entry_index_without_statistics(db):
    """Both receipt queries must choose the index on a database without ANALYZE."""
    accept(db)
    queries = []
    with db.connection() as conn:
        assert not conn.execute(
            "SELECT 1 FROM sqlite_master WHERE name='sqlite_stat1'"
        ).fetchone()
        conn.set_trace_callback(queries.append)
        try:
            db.get_queued_child_receipt(
                "queued-entry", conversation_id="conversation", runtime_owner_id="owner"
            )
        finally:
            conn.set_trace_callback(None)
        lookup = next(query for query in queries if "queued_entry_id=" in query)
        observe = (
            "SELECT o.owner_id, r.id FROM automatic_work_runtime_owner AS o "
            "LEFT JOIN agent_runs AS r ON r.queued_entry_id='queued-entry' "
            "OR r.id='queued-run' WHERE o.singleton=1"
        )
        for query in (lookup, observe):
            plan = [row[3] for row in conn.execute("EXPLAIN QUERY PLAN " + query)]
            assert any("idx_agent_runs_queued_entry" in step for step in plan), plan
            assert not any("SCAN agent_runs" in step or "SCAN r" in step for step in plan), plan


@pytest.mark.parametrize("failure", ["insert", "after_commit"])
def test_only_a_failure_before_commit_is_reported_as_rolled_back(db, monkeypatch, failure):
    ledger = db.automatic_work
    if failure == "insert":
        def refuse(*args, **kwargs):
            raise RuntimeError("insert failed")

        monkeypatch.setattr(ledger, "_create_chain", refuse)
    else:
        transaction = ledger.transaction

        @contextmanager
        def restore_fails(**kwargs):
            with transaction(**kwargs) as conn:
                yield conn
            raise RuntimeError("policy restore failed")

        monkeypatch.setattr(ledger, "transaction", restore_fails)
    proved = []
    with pytest.raises(RuntimeError, match="failed"):
        accept(db, on_rolled_back=lambda: proved.append(True))
    assert proved == ([True] if failure == "insert" else [])
    assert len(db.list_runs("conversation")) == (0 if failure == "insert" else 1)


def test_the_store_and_its_migrations_agree_on_the_version():
    """The store names its version itself, so opening one loads no migration."""
    from tldw_chatbook.DB.agent_runs_schema import QUEUED_RUNS_SCHEMA_VERSION

    assert AgentRunsDB._CURRENT_SCHEMA_VERSION == QUEUED_RUNS_SCHEMA_VERSION == 34
