"""Read-only reconciliation of an accepted or rolled-back queued launch."""

import sqlite3
from contextlib import closing
from dataclasses import replace
from threading import Event

import pytest

from Tests.DB.test_queued_agent_delegation import accept
from tldw_chatbook.DB.AgentRuns_DB import AgentRunsDB

pytestmark = pytest.mark.bootstrap_profile


@pytest.mark.parametrize("temporary", [False, True])
@pytest.mark.parametrize(
    ("case", "expected"),
    [
        ("matching_commit", "already_accepted"),
        ("verified_rollback", "refused"),
        ("absent_without_proof", "uncertain"),
        ("wrong_requested_run", "uncertain"),
        ("wrong_fingerprint", "uncertain"),
        ("unreadable", "uncertain"),
        ("writer_active", "uncertain"),
    ],
)
def test_resume_launch_readback_is_read_only(
    tmp_path, monkeypatch, temporary, case, expected
):
    from tldw_chatbook.Chat.console_queued_delegation import (
        QueuedLaunchAttempt,
        QueuedLaunchIdentity,
        read_queued_launch_outcome,
    )

    with closing(AgentRunsDB(":memory:" if temporary else tmp_path / "runs.sqlite")) as db:
        db.automatic_work.recover(current_owner_id="owner")
        identity = QueuedLaunchIdentity(
            entry_id="queued-entry",
            run_id="queued-run",
            conversation_id="conversation",
            runtime_owner_id="owner",
            definition_id="definition",
            definition_fingerprint="fingerprint",
            owner_message_id="queued-message",
            source_parent_message_id="parent-message",
        )
        if case not in {"verified_rollback", "absent_without_proof"}:
            receipt, created = accept(db)
            assert created
        if case == "wrong_requested_run":
            identity = replace(identity, run_id="different-run")
        elif case == "wrong_fingerprint":
            identity = replace(identity, definition_fingerprint="different")
        attempt = QueuedLaunchAttempt(
            identity=identity, store=db, session_incarnation="session-incarnation",
            cancel=Event(),
        )
        if case != "writer_active":
            attempt.writer_returned(rolled_back=case == "verified_rollback")
        if case in {"unreadable", "writer_active"}:
            def unreadable(*args, **kwargs):
                if case == "writer_active":
                    pytest.fail("readback ran before the writer returned")
                raise sqlite3.OperationalError("unreadable")

            monkeypatch.setattr(db, "read_queued_child_attempt", unreadable)

        def snapshot():
            with db.connection() as conn:
                return tuple(
                    tuple(tuple(row) for row in conn.execute(f"SELECT * FROM {table}"))
                    for table in (
                        "agent_runs", "automatic_work_chains", "automatic_work_reservations"
                    )
                )

        before = snapshot()
        monkeypatch.setattr(
            db, "accept_queued_child",
            lambda **_: pytest.fail("reconciliation cannot accept a launch"),
        )
        outcome = read_queued_launch_outcome(attempt)
        assert outcome.status == expected
        assert outcome.receipt == (receipt if expected == "already_accepted" else None)
        if expected == "uncertain":
            assert outcome.attempt is attempt
        assert snapshot() == before
