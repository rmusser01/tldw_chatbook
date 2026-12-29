"""TASK-57043: a reply that cannot be saved ends as failed, and so does its chat.

A recovery card takes over a sent message, Continue, Regenerate and Edit &
resend. Retry of a failed reply has none: when the database refused to save how
the new reply ended, the chat stayed marked as running, and the error reached
the screen worker behind the button, which closes the app. Resend did the same
when the broken reply could not be cleared. A reply the app starts itself has no
card either: its chat ended, but the reply stayed streaming.

The controller, agent bridge, store and SQLite files are real. Only the
provider's replies are scripted, and the closing write is refused.
"""

from __future__ import annotations

import sqlite3
import threading

import pytest

from Tests.Chat.test_console_fleet_wake import (
    _close_controller_rig,
    _controller_rig,
    _drain,
    _settle,
    _survivor,
    _terminal_subagent_run,
)
from Tests.Chat.test_console_trace_action_calls import (
    _console,
    _failed_turn,
    _last,
    _stopped_while_held,
)
from Tests.private_profile import private_profile_test
from tldw_chatbook.Chat.console_chat_models import ConsoleRunStatus
from tldw_chatbook.Chat.console_message_actions import ConsoleMessageActionService
from tldw_chatbook.Chat.console_reasoning_prefill_controller import (
    RETRY_NOT_SAVED_COPY,
)
from tldw_chatbook.Chat.console_turn_resend import NOT_CLEARED_COPY, resend_turn

pytestmark = [
    pytest.mark.asyncio,
    pytest.mark.bootstrap_profile,
    pytest.mark.usefixtures("shut_down_console_controllers"),
]

ALWAYS = 99


def _refuse_closing_writes(store, monkeypatch, *, times):
    """Refuse the next ``times`` writes that save how a reply ended."""
    real, left = store._persist_existing_terminal, [times]

    def persist(message, **kwargs):
        if left[0]:
            left[0] -= 1
            raise sqlite3.OperationalError("database is locked")
        return real(message, **kwargs)

    monkeypatch.setattr(store, "_persist_existing_terminal", persist)
    return left


def _status(app):
    return app.controller.run_state_for(app.session.id).status


@pytest.mark.parametrize("times", [1, 2, ALWAYS])
@pytest.mark.parametrize("plain_path", [False, True], ids=["agent", "plain"])
async def test_a_retry_whose_reply_cannot_be_saved_ends_failed_and_can_go_on(
    tmp_path, monkeypatch, plain_path, times
):
    replies = []
    async with _console(
        tmp_path,
        monkeypatch,
        project=False,
        hosted=True,
        plain_path=plain_path,
        replies=replies,
    ) as app:
        reply = await _failed_turn(app, replies)
        left = _refuse_closing_writes(app.store, monkeypatch, times=times)
        rows = len(app.store.messages_for_session(app.session.id))

        await app.controller.retry_message(reply.id)

        assert _status(app) is ConsoleRunStatus.FAILED
        assert app.store.get_message(reply.id).status == "failed"
        said = app.store.messages_for_session(app.session.id)[rows:]
        assert [row.role.value for row in said] == ["system"], said
        # One refused save on the plain path is reported by the stream itself.
        why = (
            "database is locked" if plain_path and times == 1 else RETRY_NOT_SAVED_COPY
        )
        assert why in said[0].content
        assert why in app.controller.run_state_for(app.session.id).visible_copy
        offered = ConsoleMessageActionService().available_actions(
            app.store.get_message(reply.id)
        )
        assert "retry" in [action.action_id for action in offered if action.enabled]

        # The database takes writes again: the same reply can be retried, and
        # the chat takes the next message.
        left[0] = 0
        retried = await app.controller.retry_message(reply.id)
        assert retried.accepted, retried.visible_copy
        assert _status(app) is ConsoleRunStatus.COMPLETED
        assert app.store.get_message(reply.id).status == "complete"
        sent = await app.controller.submit_draft("Next", session_id=app.session.id)
        assert sent.accepted, sent.visible_copy
        assert _status(app) is ConsoleRunStatus.COMPLETED
        assert _last(app, "assistant").status == "complete"


async def test_the_next_message_is_answered_without_a_second_retry(
    tmp_path, monkeypatch
):
    """The unsaved reply is failed, so it is left out of what is sent next."""
    replies = []
    async with _console(
        tmp_path, monkeypatch, project=False, hosted=True, replies=replies
    ) as app:
        reply = await _failed_turn(app, replies)
        left = _refuse_closing_writes(app.store, monkeypatch, times=ALWAYS)
        replies.append({"role": "assistant", "content": "UNSAVED-TEXT"})
        await app.controller.retry_message(reply.id)
        left[0] = 0

        sent = await app.controller.submit_draft("Next", session_id=app.session.id)

        assert sent.accepted, sent.visible_copy
        assert _status(app) is ConsoleRunStatus.COMPLETED
        assert "UNSAVED-TEXT" not in str(app.wire())


async def test_a_retry_that_fails_in_a_background_chat_raises_one_failed_notice(
    tmp_path, monkeypatch
):
    replies = []
    async with _console(
        tmp_path, monkeypatch, project=False, hosted=True, replies=replies
    ) as app:
        reply = await _failed_turn(app, replies)
        _refuse_closing_writes(app.store, monkeypatch, times=ALWAYS)
        notices = []
        app.controller.notify_run_outcome = lambda *raised: notices.append(raised)

        def leave_chat():
            app.store.create_session()

        replies.append(leave_chat)
        await app.controller.retry_message(reply.id)

        assert app.store.active_session_id != app.session.id
        assert notices == [(app.session.id, ConsoleRunStatus.FAILED)]


async def test_a_retry_that_fails_before_it_starts_keeps_an_old_reply_failed(
    tmp_path, monkeypatch
):
    """A reopened chat shows an old failed reply as a complete row."""
    from tldw_chatbook.Chat import console_retry_capture

    async def refuse(*args, **kwargs):
        raise sqlite3.OperationalError("database is locked")

    replies = []
    async with _console(
        tmp_path, monkeypatch, project=False, hosted=True, replies=replies
    ) as app:
        reply = await _failed_turn(app, replies)
        app.store._message_or_raise(reply.id).status = "complete"
        monkeypatch.setattr(console_retry_capture, "stream_retry", refuse)

        result = await app.controller.retry_message(reply.id)

        assert result.visible_copy == RETRY_NOT_SAVED_COPY
        assert _status(app) is ConsoleRunStatus.FAILED


@pytest.mark.parametrize(
    ("ended", "status"),
    [(False, "completed"), (True, "completed"), (True, "stopped")],
)
async def test_a_retry_that_was_saved_ends_as_saved_when_a_later_step_fails(
    tmp_path, monkeypatch, ended, status
):
    """Only a reply that was not saved is failed, and the chat ends either way."""
    from tldw_chatbook.Chat import console_retry_capture

    replies = []
    async with _console(
        tmp_path, monkeypatch, project=False, hosted=True, replies=replies
    ) as app:
        reply = await _failed_turn(app, replies)
        rows = len(app.store.messages_for_session(app.session.id))
        if ended:
            real = console_retry_capture.stream_retry

            async def then_fault(*args, **kwargs):
                await real(*args, **kwargs)
                raise RuntimeError("later fault")

            monkeypatch.setattr(console_retry_capture, "stream_retry", then_fault)
        else:
            save = app.store._persist_existing_terminal

            def save_then_fault(message, **kwargs):
                save(message, **kwargs)
                raise sqlite3.OperationalError("database is locked")

            monkeypatch.setattr(
                app.store, "_persist_existing_terminal", save_then_fault
            )

        if status == "stopped":
            replies.append(_stopped_while_held(app, threading.Event()))
        result = await app.controller.retry_message(reply.id)

        assert result.accepted, result.visible_copy
        assert _status(app).value == status
        assert status.startswith(app.store.get_message(reply.id).status)
        said = [
            m.content for m in app.store.messages_for_session(app.session.id)[rows:]
        ]
        assert said == (["Response stopped by user."] if status == "stopped" else [])


async def test_a_resend_that_cannot_clear_the_broken_reply_can_be_pressed_again(
    tmp_path, monkeypatch
):
    replies = []
    async with _console(
        tmp_path, monkeypatch, project=False, hosted=True, replies=replies
    ) as app:
        await _failed_turn(app, replies)
        user = _last(app, "user")

        rows = [row.id for row in app.store.messages_for_session(app.session.id)]
        app.db.get_connection().execute("PRAGMA busy_timeout = 50")
        other = sqlite3.connect(app.db.db_path)
        other.execute("BEGIN IMMEDIATE")
        try:
            refused = await resend_turn(app.controller, user.id)
        finally:
            other.close()

        assert (refused.accepted, refused.visible_copy) == (False, NOT_CLEARED_COPY)
        assert _status(app) is ConsoleRunStatus.BLOCKED
        now = [row.id for row in app.store.messages_for_session(app.session.id)]
        assert now[: len(rows)] == rows
        resent = await resend_turn(app.controller, user.id)
        assert resent.accepted, resent.visible_copy
        assert _status(app) is ConsoleRunStatus.COMPLETED
        assert _last(app, "assistant").status == "complete"


@private_profile_test
async def test_a_reply_the_app_started_ends_failed_and_waits_for_review(
    tmp_path, monkeypatch, request
):
    chacha, _app, runs_db, store, session, gateway, _bridge, controller = (
        _controller_rig(tmp_path)
    )
    try:
        left = _refuse_closing_writes(store, monkeypatch, times=ALWAYS)
        _parent, run_id = _terminal_subagent_run(runs_db, session.id)
        wake = controller.fleet_wake

        wake.on_fleet_drained(
            _drain(session.id, _survivor(run_id, session_id=session.id))
        )

        assert await _settle(lambda: wake.pause_reason(session.id))
        assert wake.pause_reason(session.id) == "interrupted_work"
        assert not runs_db.get_run(run_id).get("wake_delivered_at")
        assert len(gateway.payloads) == 1
        state = controller.run_state_for(session.id)
        assert state.status is ConsoleRunStatus.FAILED
        assert state.visible_copy == "Automatic follow-up paused. Results are saved."
        reply = store.messages_for_session(session.id)[-1]
        assert (reply.role.value, reply.status) == ("assistant", "failed")
        left[0] = 0
        sent = await controller.submit_draft("Next", session_id=session.id)
        assert sent.accepted, sent.visible_copy
    finally:
        await _close_controller_rig(chacha, runs_db, controller)
