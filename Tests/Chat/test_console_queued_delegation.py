"""Temporary Chat Save against queued launches whose outcome is still open."""

import sqlite3
from contextlib import closing
from dataclasses import replace
from threading import Event
from types import SimpleNamespace

import pytest

from Tests.Agents.conftest import join_fleet_children
from Tests.Agents.test_fleet_runtime import FLEET_CFG, make_fleet_service
from Tests.Chat.test_console_chat_store_atomic_promotion import _store
from Tests.DB.test_queued_agent_delegation import accept
from tldw_chatbook.Agents.agent_models import AgentDefinition
from tldw_chatbook.Chat.console_chat_models import ConsoleMessageRole
from tldw_chatbook.Chat.console_queued_delegation import (
    TEMPORARY_SAVE_BLOCKED_COPY,
    QueuedChildLaunchResult,
    QueuedLaunchAttempt,
    QueuedLaunchIdentity,
    TemporarySaveBlocked,
    read_queued_launch_outcome,
    settle_queued_projection,
    start_queued_child,
)
from tldw_chatbook.DB.AgentRuns_DB import AgentRunsDB

pytestmark = pytest.mark.bootstrap_profile


@pytest.fixture
def chat(tmp_path):
    db, _service, store = _store(tmp_path)
    session = store.create_session(title="Private", ephemeral=True)
    store.append_message(session.id, role=ConsoleMessageRole.USER, content="hello")
    with closing(AgentRunsDB(":memory:")) as runs:
        runs.automatic_work.recover(current_owner_id="owner")
        yield SimpleNamespace(db=db, store=store, session=session, runs=runs)
    db.close_connection()


def _attempt(chat):
    return QueuedLaunchAttempt(
        identity=QueuedLaunchIdentity(
            entry_id="queued-entry",
            run_id="queued-run",
            conversation_id="conversation",
            runtime_owner_id="owner",
            definition_id="definition",
            definition_fingerprint="fingerprint",
            owner_message_id="queued-message",
            source_parent_message_id="parent-message",
        ),
        store=chat.runs,
        session_incarnation="incarnation",
        cancel=Event(),
        save_hold=chat.store.temporary_save_fence.hold(chat.session.id),
    )


def _assert_save_refused(chat):
    with pytest.raises(TemporarySaveBlocked, match=TEMPORARY_SAVE_BLOCKED_COPY):
        chat.store.promote_ephemeral_session(chat.session.id)
    assert chat.session.ephemeral
    assert chat.session.persisted_conversation_id is None
    with chat.db.transaction() as cursor:
        assert cursor.execute("SELECT COUNT(*) FROM conversations").fetchone()[0] == 0


def _assert_save_works(chat):
    saved = chat.store.promote_ephemeral_session(chat.session.id)
    assert saved is not None
    assert not chat.session.ephemeral


def test_save_waits_for_a_committed_launch_until_its_projection_settles(chat):
    attempt = _attempt(chat)
    accept(chat.runs)
    _assert_save_refused(chat)

    attempt.writer_returned(rolled_back=False)
    _assert_save_refused(chat)  # the writer returned; nobody has read its outcome

    outcome = read_queued_launch_outcome(attempt)
    assert outcome.status == "already_accepted"
    _assert_save_refused(chat)  # committed, but its transcript row is not settled

    settle_queued_projection(outcome)
    _assert_save_works(chat)


def test_proved_rollback_releases_save(chat):
    attempt = _attempt(chat)
    attempt.writer_returned(rolled_back=True)
    _assert_save_refused(chat)

    assert read_queued_launch_outcome(attempt).status == "refused"
    _assert_save_works(chat)


def test_repeated_unreadable_outcome_keeps_save_fenced(chat, monkeypatch):
    attempt = _attempt(chat)
    accept(chat.runs)
    attempt.writer_returned(rolled_back=True)

    def unreadable(**_):
        raise sqlite3.OperationalError("unreadable")

    with monkeypatch.context() as patch:
        patch.setattr(chat.runs, "read_queued_child_attempt", unreadable)
        for _ in range(3):
            uncertain = read_queued_launch_outcome(attempt)
            assert uncertain.status == "uncertain"
            _assert_save_refused(chat)
            with pytest.raises(ValueError):
                settle_queued_projection(uncertain)

    settle_queued_projection(read_queued_launch_outcome(attempt))
    _assert_save_works(chat)


def test_each_hold_fences_save_on_its_own(chat):
    """A drained child does not release an unresolved attempt, or the reverse."""
    fence = chat.store.temporary_save_fence
    child, attempt = fence.hold(chat.session.id), fence.hold(chat.session.id)
    child.release()
    child.release()
    _assert_save_refused(chat)
    attempt.release()
    _assert_save_works(chat)


def test_active_save_refuses_a_new_launch(chat, monkeypatch):
    seen = []
    promote = chat.store._promote_ephemeral_session_atomically

    def during_save(*args, **kwargs):
        with pytest.raises(RuntimeError, match="save is already in progress"):
            chat.store.temporary_save_fence.hold(chat.session.id)
        seen.append(True)
        return promote(*args, **kwargs)

    monkeypatch.setattr(
        chat.store, "_promote_ephemeral_session_atomically", during_save
    )
    _assert_save_works(chat)
    assert seen == [True]
    # Saved work uses the durable store, so it has nothing to hold.
    assert chat.store.temporary_save_fence.hold(chat.session.id) is None


def test_close_is_not_blocked_and_a_late_release_spares_the_replacement(chat):
    fence, session_id = chat.store.temporary_save_fence, chat.session.id
    original = fence.hold(session_id)
    chat.store.close_session(session_id)

    chat.session = chat.store.create_session(
        title="Replacement", ephemeral=True, session_id=session_id
    )
    chat.store.append_message(
        session_id, role=ConsoleMessageRole.USER, content="hello again"
    )
    replacement = fence.hold(session_id)
    original.release()
    _assert_save_refused(chat)
    replacement.release()
    _assert_save_works(chat)


def test_refused_save_does_not_cancel_the_response_rule_source(chat, monkeypatch):
    calls = []
    monkeypatch.setattr(
        chat.store,
        "invalidate_response_rule_source",
        lambda *args: calls.append(args),
    )
    hold = chat.store.temporary_save_fence.hold(chat.session.id)
    _assert_save_refused(chat)
    assert calls == []
    hold.release()


@pytest.mark.parametrize("status", ["capacity_wait", "refused", "uncertain"])
def test_only_an_accepted_launch_can_settle_a_projection(chat, status):
    attempt = _attempt(chat)
    with pytest.raises(ValueError):
        settle_queued_projection(QueuedChildLaunchResult(status, attempt=attempt))
    _assert_save_refused(chat)


def test_launch_that_starts_after_the_first_check_still_refuses_save(chat, monkeypatch):
    holds = []
    monkeypatch.setattr(
        chat.store,
        "invalidate_response_rule_source",
        lambda *_: holds.append(chat.store.temporary_save_fence.hold(chat.session.id)),
    )
    _assert_save_refused(chat)
    assert len(holds) == 1


@pytest.mark.asyncio
async def test_save_button_explains_the_wait(chat):
    from tldw_chatbook.UI.Console_Modules.session import ConsoleSessionController

    notices = []
    chat.store.active_session_id = chat.session.id
    screen = SimpleNamespace(
        _ensure_console_chat_store=lambda: chat.store,
        app_instance=SimpleNamespace(
            notify=lambda message, **kwargs: notices.append((message, kwargs))
        ),
    )
    chat.store.temporary_save_fence.hold(chat.session.id)
    await ConsoleSessionController._promote_console_temporary_session(screen)
    assert notices == [(TEMPORARY_SAVE_BLOCKED_COPY, {"severity": "warning"})]
    assert chat.session.ephemeral


def _start(chat, attempt, replies, **kwargs):
    service, _model, fleet = make_fleet_service(chat.runs, [], replies, **kwargs)
    result = start_queued_child(
        service, attempt, task="work", definition=AgentDefinition(name="helper"),
        config=FLEET_CFG, api_endpoint="llama_cpp", continuation_durability="ephemeral",
    )
    return service, fleet, result


def _two_holds(chat):
    return replace(
        _attempt(chat), child_hold=chat.store.temporary_save_fence.hold(chat.session.id)
    )


def test_save_waits_for_the_running_child_after_its_projection_settles(chat):
    entered, release = Event(), Event()

    def reply():
        entered.set()
        assert release.wait(5)
        return "done"

    service, _fleet, result = _start(chat, _two_holds(chat), {"work": [reply]})
    assert result.status == "accepted"
    assert entered.wait(5)
    settle_queued_projection(result)
    _assert_save_refused(chat)
    release.set()
    join_fleet_children(service)
    _assert_save_works(chat)


def test_finished_child_still_holds_save_until_its_projection_settles(chat):
    service, _fleet, result = _start(chat, _two_holds(chat), {"work": ["done"]})
    join_fleet_children(service)
    _assert_save_refused(chat)
    settle_queued_projection(result)
    _assert_save_works(chat)


def test_launch_that_wrote_nothing_leaves_save_available(chat):
    attempt = _two_holds(chat)
    attempt.cancel.set()
    _service, _fleet, result = _start(chat, attempt, {})
    assert result.status == "refused"
    _assert_save_works(chat)
