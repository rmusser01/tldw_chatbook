"""TASK-33621.195: two Console windows on one profile, one reply.

Window A sends a reply and its provider call hangs. Window B opens the same
chat from the same SQLite file (its own store, controller and connection, the
production hydration). On dev, B offered Retry anyway and Discard for A's live
reply, and either one destroyed it: B's compare-and-swap succeeded against A's
owner, and A's finished reply ended ``failed`` or ``discarded`` (the two-window
probe of 2026-11-28). Owner decision 2026-11-29: A holds the reply's dispatch
lock until it settles; while it does, B's Retry and Discard are disabled, a new
send from B is refused, and the card and composer say why.
"""

from __future__ import annotations

import asyncio
from types import SimpleNamespace

import pytest

from Tests.Chat.test_console_pending_reply_checkpoint import (
    checkpoints,
    conversation_of,
    databases,
    finish,
    first_turn,
    lock_files,
    relaunch,
    row,
    start_hanging,
    window,
)
from Tests.Chat.test_console_turn_resend import REPLY, _path
from tldw_chatbook.Chat.console_chat_models import ConsoleDispatchRecoveryKind
from tldw_chatbook.DB.ChaChaNotes_DB import CharactersRAGDB

pytestmark = pytest.mark.bootstrap_profile

__all__ = ["databases"]  # the shared fixture

KIND = ConsoleDispatchRecoveryKind
STILL_WRITING = "This reply is still being written in another Console window."
COMPOSER_STILL_WRITING = (
    "Send blocked — this reply is still being written in another Console window"
)


def second_window(console, databases) -> CharactersRAGDB:
    """The same profile's database file, opened by another window."""
    db = CharactersRAGDB(console.db.db_path, client_id="window-b")
    databases.append(db)
    return db


async def _start(console, route: str) -> tuple[asyncio.Task, str]:
    _user_id, reply_id = await first_turn(console)
    if route == "send":
        return await start_hanging(
            console, lambda: console.controller.submit_draft("second question")
        )
    return await start_hanging(
        console, lambda: console.controller.regenerate_message(reply_id)
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("route", ["send", "regenerate"])
async def test_a_second_window_cannot_retry_or_discard_a_reply_still_being_written(
    tmp_path, databases, route
) -> None:
    """AC#2 and AC#9 (case 1 of the 2026-11-28 probe, now for every reply).

    Red on dev: for a normal send B's actions were enabled and its Retry
    anyway CAS took A's owner; for a Regenerate B saw no checkpoint at all.
    """
    console = window(tmp_path, databases)
    task, reply = await _start(console, route)
    [(_assistant, _state, _user, _origin, revision, _rebuild)] = checkpoints(console.db)

    other = await relaunch(second_window(console, databases), conversation_of(console))
    shown = other.store.dispatch_recovery_for_presentation(other.session_id)

    assert shown is not None and shown.assistant_message_id == reply
    assert shown.kind is KIND.DISPATCH_STARTED
    assert shown.visible_copy == STILL_WRITING
    assert [(a.label, a.enabled, a.disabled_reason) for a in shown.actions] == [
        ("Retry anyway", False, STILL_WRITING),
        ("Discard", False, STILL_WRITING),
    ]
    assert other.store.dispatch_recovery_blocks_submission(other.session_id)

    retried = await other.controller.retry_dispatch_recovery(other.session_id)
    discarded = await other.controller.discard_dispatch_recovery(other.session_id)

    assert (retried.accepted, retried.visible_copy) == (False, STILL_WRITING)
    assert (discarded.accepted, discarded.visible_copy) == (False, STILL_WRITING)
    assert other.gateway.calls == 0
    [(_a, state, _u, _o, unchanged, _r)] = checkpoints(console.db)
    assert (state, unchanged) == ("dispatch_started", revision)
    assert row(console.db, reply)["assistant_generation_state"] == "dispatch_started"

    # B's screen polls while A still writes: nothing changes, nothing repaints.
    from tldw_chatbook.UI.Console_Modules.dispatch_recovery import (
        poll_dispatch_liveness,
    )

    screen = SimpleNamespace(
        _console_chat_controller=SimpleNamespace(store=other.store),
        repaints=[],
    )
    screen._sync_native_console_chat_ui = object()
    screen.call_after_refresh = screen.repaints.append
    assert other.store.active_session_id == other.session_id
    assert poll_dispatch_liveness(screen) is False and screen.repaints == []

    result = await finish(console, task)

    assert result.accepted, result.visible_copy
    assert row(console.db, reply)["content"] == REPLY  # nothing lost
    assert row(console.db, reply)["assistant_generation_state"] == "complete"
    assert checkpoints(console.db) == [] and lock_files(console.db) == []

    # B notices the writer finished: the card clears and the row is current.
    assert poll_dispatch_liveness(screen) is False  # at most once a second
    screen._dispatch_liveness_probed_at = 0.0
    assert poll_dispatch_liveness(screen) is True
    assert screen.repaints == [screen._sync_native_console_chat_ui]
    assert other.store.dispatch_recovery_for_session(other.session_id) is None
    assert not other.store.dispatch_recovery_blocks_submission(other.session_id)
    refreshed = next(m for m in _path(other) if m.persisted_message_id == reply)
    assert refreshed.content == REPLY
    assert refreshed.assistant_generation_state == "complete"


@pytest.mark.asyncio
@pytest.mark.parametrize("route", ["send", "regenerate"])
async def test_a_new_message_from_the_second_window_is_refused_and_says_why(
    tmp_path, databases, route
) -> None:
    """AC#8: refused, with the reason on the composer and in the refusal.

    Red on dev: for a Regenerate B's send was admitted under A's streaming
    reply (the new user message's parent was a row still being written).
    """
    from tldw_chatbook.Chat.console_display_state import build_console_disabled_reason

    console = window(tmp_path, databases)
    task, reply = await _start(console, route)
    rows_before = len(
        console.db.get_messages_for_conversation(conversation_of(console), limit=50)
    )
    other = await relaunch(second_window(console, databases), conversation_of(console))

    assert other.controller.send_refusal_copy(other.session_id) == STILL_WRITING
    result = await other.controller.submit_draft(
        "new message", session_id=other.session_id
    )

    assert (result.accepted, result.visible_copy) == (False, STILL_WRITING)
    assert other.gateway.calls == 0
    rows = console.db.get_messages_for_conversation(conversation_of(console), limit=50)
    assert len(rows) == rows_before
    assert not any(
        r["sender"] == "user" and r["content"] == "new message" for r in rows
    )
    assert other.store.dispatch_recovery_held_elsewhere(other.session_id) is True
    assert (
        build_console_disabled_reason(
            action_id="send",
            has_draft=True,
            send_blocked=True,
            dispatch_recovery_blocked=True,
            dispatch_recovery_held_elsewhere=True,
        )
        == COMPOSER_STILL_WRITING
    )

    assert (await finish(console, task)).accepted
    assert row(console.db, reply)["content"] == REPLY


@pytest.mark.asyncio
async def test_a_retry_in_one_window_disables_another_windows_retry(
    tmp_path, databases
) -> None:
    """AC#1: two windows reopen the same crashed reply; one Retry wins.

    Both show Retry anyway enabled (no writer is alive). B presses first and
    holds the lock while its provider call hangs; C's press is refused with
    no provider call, and C's card then says the reply is being written.
    """
    from Tests.Chat.test_console_pending_reply_checkpoint import crash_copy

    console = window(tmp_path, databases)
    task, stale = await _start(console, "regenerate")
    db = crash_copy(console, tmp_path, "crashed", databases)
    await finish(console, task)
    conversation_id = conversation_of(console)
    first = await relaunch(db, conversation_id)
    other_db = CharactersRAGDB(db.db_path, client_id="window-c")
    databases.append(other_db)
    second = await relaunch(other_db, conversation_id)
    assert all(
        a.enabled
        for owner in (first, second)
        for a in owner.store.dispatch_recovery_for_presentation(owner.session_id).actions
    )

    first.gateway.hang = True
    winner = asyncio.create_task(
        first.controller.retry_dispatch_recovery(first.session_id)
    )
    await asyncio.wait_for(first.gateway.started.wait(), 10)
    loser = await second.controller.retry_dispatch_recovery(second.session_id)

    assert (loser.accepted, loser.visible_copy) == (False, STILL_WRITING)
    assert second.gateway.calls == 0
    shown = second.store.dispatch_recovery_for_presentation(second.session_id)
    assert shown is not None and shown.visible_copy == STILL_WRITING
    first.gateway.release.set()
    assert (await asyncio.wait_for(winner, 10)).accepted
    assert first.gateway.calls == 1
    assert row(db, stale)["content"] == REPLY
    assert checkpoints(db) == [] and lock_files(db) == []


@pytest.mark.asyncio
async def test_the_compare_and_swap_still_refuses_when_no_lock_can_be_taken(
    tmp_path, databases, monkeypatch
) -> None:
    """AC#1's guard is the checkpoint CAS: a lock that fails open adds nothing.

    The second window's lock mechanism is broken (it acts as the holder), so
    its claim succeeds, but its compare-and-swap expects the revision it read
    before the first window's Retry and conflicts: no provider call.
    """
    from Tests.Chat.test_console_pending_reply_checkpoint import crash_copy
    from tldw_chatbook.Utils.instance_lock import KeyedLivenessLocks

    console = window(tmp_path, databases)
    task, stale = await _start(console, "regenerate")
    db = crash_copy(console, tmp_path, "crashed", databases)
    await finish(console, task)
    conversation_id = conversation_of(console)
    first = await relaunch(db, conversation_id)
    other_db = CharactersRAGDB(db.db_path, client_id="window-c")
    databases.append(other_db)
    second = await relaunch(other_db, conversation_id)
    first.gateway.hang = True
    winner = asyncio.create_task(
        first.controller.retry_dispatch_recovery(first.session_id)
    )
    await asyncio.wait_for(first.gateway.started.wait(), 10)
    # Only C's mechanism is broken: it no longer sees B's lock.
    real_acquire = KeyedLivenessLocks.acquire
    c_locks = second.store
    monkeypatch.setattr(
        KeyedLivenessLocks,
        "acquire",
        lambda self, reply_id: True
        if self.bound_to(other_db)
        else real_acquire(self, reply_id),
    )

    loser = await second.controller.retry_dispatch_recovery(second.session_id)

    assert loser.accepted is False
    assert second.gateway.calls == 0
    assert c_locks.dispatch_recovery_for_session(second.session_id) is not None
    first.gateway.release.set()
    assert (await asyncio.wait_for(winner, 10)).accepted
    assert first.gateway.calls == 1
    assert row(db, stale)["content"] == REPLY
    assert row(db, stale)["assistant_generation_state"] == "complete"


@pytest.mark.asyncio
@pytest.mark.parametrize("action", ["send", "regenerate", "edit"])
async def test_a_window_opened_before_the_other_reply_started_is_refused_too(
    tmp_path, databases, action
) -> None:
    """AC#8, the stale view: B opened the chat before A's Regenerate began.

    B shows no card, so its gate admits the action; the database refuses it
    (one dispatch owner per conversation). Nothing is written or sent, and a
    Regenerate or Edit & resend re-reads the owner so B's card appears.
    Red before the branch refusal: B's Regenerate raised the store's
    "Resolve pending dispatch ..." error out of its worker.
    """
    console = window(tmp_path, databases)
    user_id, reply_id = await first_turn(console)
    other = await relaunch(second_window(console, databases), conversation_of(console))
    assert other.store.dispatch_recovery_for_session(other.session_id) is None
    task, reply = await start_hanging(
        console, lambda: console.controller.regenerate_message(reply_id)
    )
    rows_before = console.db.get_messages_for_conversation(
        conversation_of(console), limit=50
    )
    b_user, b_reply = _path(other)[:2]

    if action == "send":
        result = await other.controller.submit_draft(
            "from b", session_id=other.session_id
        )
    elif action == "regenerate":
        result = await other.controller.regenerate_message(b_reply.id)
    else:
        result = await other.controller.edit_and_resend_message(b_user.id, "edited")

    assert result.accepted is False
    assert other.gateway.calls == 0
    rows = console.db.get_messages_for_conversation(conversation_of(console), limit=50)
    assert len(rows) == len(rows_before)
    if action != "send":
        assert result.visible_copy == STILL_WRITING
        assert other.store.dispatch_recovery_held_elsewhere(other.session_id)
    assert (await finish(console, task)).accepted
    assert row(console.db, reply)["content"] == REPLY
    assert checkpoints(console.db) == [] and lock_files(console.db) == []
