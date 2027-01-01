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
COMPOSER_STILL_WRITING = "Send blocked — another window is writing a reply"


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
@pytest.mark.parametrize("action", ["send", "regenerate", "edit", "continue"])
async def test_a_window_opened_before_the_other_reply_started_is_refused_too(
    tmp_path, databases, action
) -> None:
    """AC#8, the stale view: B opened the chat before A's Regenerate began.

    B shows no card, so its gate admits the action; the database refuses it
    (one dispatch owner per conversation). Nothing is written or sent, and a
    Regenerate, Edit & resend or Continue re-reads the owner so B's card
    appears. Red before the branch refusal: B's Regenerate raised the store's
    "Resolve pending dispatch ..." error out of its worker, and B's Continue
    said its mix-in attempt could not be saved.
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
    elif action == "continue":
        result = await other.controller.continue_from_message(b_reply.id)
    else:
        result = await other.controller.edit_and_resend_message(b_user.id, "edited")

    # A Continue is refused inside its stream, after its reply row was added:
    # that row fails in this window only, as for every refusal there.
    assert result.accepted is (action == "continue")
    assert other.gateway.calls == 0
    rows = console.db.get_messages_for_conversation(conversation_of(console), limit=50)
    assert len(rows) == len(rows_before)
    if action != "send":
        assert result.visible_copy == STILL_WRITING
        assert other.store.dispatch_recovery_held_elsewhere(other.session_id)
    assert (await finish(console, task)).accepted
    assert row(console.db, reply)["content"] == REPLY
    assert checkpoints(console.db) == [] and lock_files(console.db) == []


async def stale_window(tmp_path, databases, route):
    """B opens the chat; A then starts a send or a Regenerate, which B is
    refused while A writes it. Returns ``(A, B, A's task, A's reply id)``."""
    console = window(tmp_path, databases)
    _user_id, reply_id = await first_turn(console)
    other = await relaunch(second_window(console, databases), conversation_of(console))
    task, reply = await start_hanging(
        console,
        (lambda: console.controller.submit_draft("second question"))
        if route == "send"
        else (lambda: console.controller.regenerate_message(reply_id)),
    )
    refused = await other.controller.regenerate_message(_path(other)[1].id)
    assert refused.visible_copy == STILL_WRITING
    assert reply not in other.store._nodes_by_session[other.session_id]
    return console, other, task, reply


def polling_screen(store) -> SimpleNamespace:
    """The screen's poll seam: a store and a repaint recorder."""
    screen = SimpleNamespace(
        _console_chat_controller=SimpleNamespace(store=store), repaints=[]
    )
    screen._sync_native_console_chat_ui = object()
    screen.call_after_refresh = screen.repaints.append
    return screen


@pytest.mark.asyncio
@pytest.mark.parametrize("press", ["discard", "retry", "finished"])
@pytest.mark.parametrize("route", ["send", "regenerate"])
async def test_a_window_opened_before_a_reply_recovers_it_when_its_writer_dies(
    tmp_path, databases, monkeypatch, route, press
) -> None:
    """Review r3, finding 1: B opened the chat before A's reply began, so A's
    reply row is not in B's tree. A dies (its OS locks go with it; its
    checkpoint stays). B's poll offers the reply for recovery, and the offer
    works: Discard discards it, Retry anyway sends it once.

    Red before the fix: both actions said "That response recovery action is
    unavailable." and Send stayed blocked, because the claim looks the reply up
    in B's own tree and the poll reloaded only the owner. ``finished``: A lives
    and settles, and B's poll shows the saved reply (it showed nothing).
    Review r4: only the missing rows are read, never the whole tree (a long
    chat's tree read took seconds on the UI thread). B's view moves to A's branch as a branch change does (the
    context epoch and the response-rule source); it stayed silent.
    """
    from tldw_chatbook.Chat.console_chat_models import CONSOLE_DISPATCH_UNKNOWN_COPY
    from tldw_chatbook.Chat.console_dispatch_repository import dispatch_locks_for
    from tldw_chatbook.UI.Console_Modules.dispatch_recovery import (
        poll_dispatch_liveness,
    )

    console, other, task, reply = await stale_window(tmp_path, databases, route)
    if press == "finished":
        assert (await finish(console, task)).accepted
    else:
        dispatch_locks_for(console.store).release_all()  # A is killed
    screen = polling_screen(other.store)
    tree_reads: list[tuple] = []
    whole_tree = other.db.get_message_tree_rows_for_conversation_page
    monkeypatch.setattr(
        other.db,
        "get_message_tree_rows_for_conversation_page",
        lambda *a, **k: tree_reads.append(a) or whole_tree(*a, **k),
    )
    epoch = other.store.conversation_context_epoch(other.session_id)
    invalidated: list[str] = []
    real_invalidate = other.store.invalidate_response_rule_source

    def invalidate(session_id, reason):
        invalidated.append(reason)
        return real_invalidate(session_id, reason)

    other.store.invalidate_response_rule_source = invalidate
    try:
        assert poll_dispatch_liveness(screen) is True
        assert tree_reads == []
        assert other.store.conversation_context_epoch(other.session_id) > epoch
        assert invalidated == ["branch_changed"]
        if press == "finished":
            saved = next(m for m in _path(other) if m.persisted_message_id == reply)
            assert (saved.content, saved.assistant_generation_state) == (
                REPLY,
                "complete",
            )
            assert other.store.dispatch_recovery_for_session(other.session_id) is None
            # Review r5: the adopted rows link to their saved parents, as a
            # fresh open's do (Fork refuses a row that is not linked).
            fresh = await relaunch(
                second_window(console, databases), conversation_of(console)
            )
            assert [(m.persisted_message_id, m.parent_message_id) for m in _path(other)] == [
                (m.persisted_message_id, m.parent_message_id) for m in _path(fresh)
            ]
            return
        shown = other.store.dispatch_recovery_for_presentation(other.session_id)
        assert (shown.assistant_message_id, shown.visible_copy) == (
            reply,
            CONSOLE_DISPATCH_UNKNOWN_COPY,
        )
        assert [(a.label, a.enabled) for a in shown.actions] == [
            ("Retry anyway", True),
            ("Discard", True),
        ]

        if press == "discard":
            result = await other.controller.discard_dispatch_recovery(other.session_id)
            assert result.accepted, result.visible_copy
            assert row(console.db, reply)["assistant_generation_state"] == "discarded"
            assert other.gateway.calls == 0
        else:
            result = await other.controller.retry_dispatch_recovery(other.session_id)
            assert result.accepted, result.visible_copy
            assert other.gateway.calls == 1
            assert other.gateway.seen[-1] == console.gateway.seen[-1]  # same request
            assert row(console.db, reply)["content"] == REPLY
            assert row(console.db, reply)["assistant_generation_state"] == "complete"
        assert checkpoints(console.db) == []
        assert other.store.dispatch_recovery_for_session(other.session_id) is None
        assert not other.store.dispatch_recovery_blocks_submission(other.session_id)
    finally:
        task.cancel()  # the killed window's coroutine never runs again
        await asyncio.gather(task, return_exceptions=True)


@pytest.mark.asyncio
@pytest.mark.parametrize("writer", ["dies", "finishes"])
async def test_a_dead_writers_reply_is_announced_when_its_chat_is_not_open(
    tmp_path, databases, writer
) -> None:
    """TASK-49402: the poll read only the open chat, so a reply whose writer
    died stayed unannounced in any other chat. A finished reply is not news.
    """
    from Tests.Chat.test_console_background_recovery_notice import _Notices
    from tldw_chatbook.Chat.console_chat_models import ConsoleRunStatus
    from tldw_chatbook.Chat.console_dispatch_repository import dispatch_locks_for
    from tldw_chatbook.UI.Console_Modules.dispatch_recovery import (
        poll_dispatch_liveness,
    )

    console, other, task, reply = await stale_window(tmp_path, databases, "send")
    other.store.create_session()  # the user looks at another chat
    notices = _Notices(other.controller)
    screen = polling_screen(other.store)
    screen._console_chat_controller = other.controller
    try:
        assert poll_dispatch_liveness(screen) is False
        assert notices.outcomes == []  # A still writes it

        if writer == "finishes":
            assert (await finish(console, task)).accepted
        else:
            dispatch_locks_for(console.store).release_all()  # A is killed
        for _ in range(2):  # announced once, not on every poll
            screen._dispatch_liveness_probed_at = 0.0
            assert poll_dispatch_liveness(screen) is False
        assert screen.repaints == []

        announced = [] if writer == "finishes" else [other.session_id]
        assert notices.outcomes == [(s, ConsoleRunStatus.BLOCKED) for s in announced]
        assert notices.sounds == [("run_failed", s) for s in announced]
        recovery = other.store.dispatch_recovery_for_session(other.session_id)
        assert (recovery and recovery.assistant_message_id) == (
            None if writer == "finishes" else reply
        )
    finally:
        task.cancel()  # the killed window's coroutine never runs again
        await asyncio.gather(task, return_exceptions=True)


@pytest.mark.asyncio
async def test_a_failed_read_while_adopting_the_rows_leaves_the_window_running(
    tmp_path, databases, monkeypatch
) -> None:
    """Review r4, finding 1: the adoption runs inside the screen's 0.25 s
    readiness poll. A read error there must not escape the timer (that ends
    the app): the poll still re-reads the owner, the tree is left as it was,
    and the failure is logged. Red before: the poll raised the read's error.
    Review r5: the poll does not read again, so the card's press does. Once
    the read works, Retry anyway sends once (it said the action was
    unavailable until the chat was reopened).
    """
    import sqlite3

    from tldw_chatbook.Chat.console_dispatch_repository import dispatch_locks_for
    from tldw_chatbook.UI.Console_Modules.dispatch_recovery import (
        poll_dispatch_liveness,
    )

    console, other, task, reply = await stale_window(tmp_path, databases, "send")
    dispatch_locks_for(console.store).release_all()  # A is killed
    rows_before = set(other.store._nodes_by_session[other.session_id])

    def unreadable(*_args, **_kwargs):
        raise sqlite3.OperationalError("disk I/O error")

    monkeypatch.setattr(other.db, "get_conversation_active_cursor", unreadable)
    try:
        assert poll_dispatch_liveness(polling_screen(other.store)) is True
        assert set(other.store._nodes_by_session[other.session_id]) == rows_before
        shown = other.store.dispatch_recovery_for_presentation(other.session_id)
        assert shown.assistant_message_id == reply and not shown.held_elsewhere

        monkeypatch.undo()  # the read works again
        result = await other.controller.retry_dispatch_recovery(other.session_id)
        assert result.accepted, result.visible_copy
        assert other.gateway.calls == 1
        assert row(console.db, reply)["assistant_generation_state"] == "complete"
        assert checkpoints(console.db) == []
    finally:
        task.cancel()  # the killed window's coroutine never runs again
        await asyncio.gather(task, return_exceptions=True)


def hold_before_the_save(other, monkeypatch) -> tuple[asyncio.Event, asyncio.Event]:
    """Hold window B's reply after its branch guard passed, just before its save."""
    from tldw_chatbook.Chat.console_prompt_mixin_service import (
        ConsolePromptMixinService,
    )

    reached, release = asyncio.Event(), asyncio.Event()
    real = ConsolePromptMixinService.accept_attempt

    async def gated(service, *args, **kwargs):
        if service.store is other.store and not release.is_set():
            reached.set()
            await release.wait()
        return await real(service, *args, **kwargs)

    monkeypatch.setattr(ConsolePromptMixinService, "accept_attempt", gated)
    return reached, release


@pytest.mark.asyncio
@pytest.mark.parametrize("route", ["send", "regenerate"])
@pytest.mark.parametrize("action", ["regenerate", "edit", "continue"])
async def test_a_reply_that_passed_the_branch_guard_first_is_refused_too(
    tmp_path, databases, monkeypatch, action, route
) -> None:
    """AC#8, the race: B's action passed the branch guard, then A's reply began.

    B's save finds A's checkpoint and refuses with the reason, and the card
    appears. B's branch ends on its failed reply and the reason, since A's
    checkpoint refuses any branch move. Nothing is sent and A's reply is
    untouched. Red before review r2: B's Regenerate moved its failure row back
    to the original reply through the branch guard, whose "Resolve pending
    dispatch ..." error escaped its worker.
    """
    console = window(tmp_path, databases)
    _user_id, reply_id = await first_turn(console)
    other = await relaunch(second_window(console, databases), conversation_of(console))
    reached, release = hold_before_the_save(other, monkeypatch)
    b_user, b_reply = _path(other)[:2]
    b_task = asyncio.create_task(
        other.controller.regenerate_message(b_reply.id)
        if action == "regenerate"
        else other.controller.continue_from_message(b_reply.id)
        if action == "continue"
        else other.controller.edit_and_resend_message(b_user.id, "edited")
    )
    await asyncio.wait_for(reached.wait(), 10)
    task, reply = await start_hanging(
        console,
        (lambda: console.controller.submit_draft("second question"))
        if route == "send"
        else (lambda: console.controller.regenerate_message(reply_id)),
    )
    rows_before = console.db.get_messages_for_conversation(
        conversation_of(console), limit=50
    )

    release.set()
    result = await asyncio.wait_for(b_task, 10)

    assert result.visible_copy == STILL_WRITING
    assert other.store.dispatch_recovery_held_elsewhere(other.session_id)
    assert other.gateway.calls == 0
    failed, reason = _path(other)[-2:]
    assert (failed.role.value, failed.status, failed.content) == ("assistant", "failed", "")
    assert (reason.role.value, reason.content) == ("system", STILL_WRITING)
    rows = console.db.get_messages_for_conversation(conversation_of(console), limit=50)
    assert rows == rows_before
    assert (await finish(console, task)).accepted
    assert row(console.db, reply)["content"] == REPLY
    assert checkpoints(console.db) == [] and lock_files(console.db) == []


# -- review round (2026-11-29): the gap before the provider call -------------


def hold_before_the_swap(console) -> tuple[asyncio.Event, asyncio.Event]:
    """Hold window A after its checkpoint committed, just before its CAS.

    Everything a reply waits for before its provider call (memory preflight,
    run hooks, trace maintenance, plugin admission) runs in this gap, with the
    reply's ``accepted`` checkpoint already in SQLite.
    """
    reached, release = asyncio.Event(), asyncio.Event()
    real = console.controller._run_durable_db_call

    async def gated(operation, *args, **kwargs):
        if getattr(operation, "__name__", "") == "cas_state" and not release.is_set():
            reached.set()
            await release.wait()
        return await real(operation, *args, **kwargs)

    console.controller._run_durable_db_call = gated
    return reached, release


@pytest.mark.asyncio
@pytest.mark.parametrize("route", ["send", "regenerate"])
async def test_a_reply_waiting_before_its_provider_call_is_still_being_written(
    tmp_path, databases, route
) -> None:
    """AC#9 before the provider: the lock is taken before the checkpoint commits.

    Red before this round (the lock was taken at the CAS): B read A's
    ``accepted`` checkpoint unlocked and offered "Retry response" and
    Discard, and B's Discard turned A's reply into "Response discarded."
    """
    console = window(tmp_path, databases)
    _user_id, reply_id = await first_turn(console)
    reached, release = hold_before_the_swap(console)
    action = (
        (lambda: console.controller.submit_draft("second question"))
        if route == "send"
        else (lambda: console.controller.regenerate_message(reply_id))
    )
    task = asyncio.create_task(action())
    await asyncio.wait_for(reached.wait(), 10)
    [(reply, state, _user, _origin, revision, _rebuild)] = checkpoints(console.db)
    assert state == "accepted" and console.gateway.calls == 1  # the first turn only
    assert len(lock_files(console.db)) == 1

    other = await relaunch(second_window(console, databases), conversation_of(console))
    shown = other.store.dispatch_recovery_for_presentation(other.session_id)

    assert shown is not None and shown.assistant_message_id == reply
    assert shown.kind is KIND.ACCEPTED
    assert shown.visible_copy == STILL_WRITING
    assert [(a.label, a.enabled, a.disabled_reason) for a in shown.actions] == [
        ("Retry response", False, STILL_WRITING),
        ("Discard", False, STILL_WRITING),
    ]
    assert other.controller.send_refusal_copy(other.session_id) == STILL_WRITING
    discarded = await other.controller.discard_dispatch_recovery(other.session_id)
    retried = await other.controller.retry_dispatch_recovery(other.session_id)

    assert (discarded.accepted, discarded.visible_copy) == (False, STILL_WRITING)
    assert (retried.accepted, retried.visible_copy) == (False, STILL_WRITING)
    assert other.gateway.calls == 0
    assert checkpoints(console.db) == [
        (reply, "accepted", _user, _origin, revision, _rebuild)
    ]

    release.set()
    result = await finish(console, task)

    assert result.accepted, result.visible_copy
    assert row(console.db, reply)["content"] == REPLY  # A's reply, intact
    assert row(console.db, reply)["assistant_generation_state"] == "complete"
    assert console.store.dispatch_recovery_for_session(console.session_id) is None
    assert checkpoints(console.db) == [] and lock_files(console.db) == []


def hold_after_the_commit(console, route: str):
    """Hold window A's save thread just after its checkpoint row committed.

    The owner is not published yet: only the lock taken before the commit
    can tell another window that this reply is being written.
    """
    import threading

    committed, release = threading.Event(), threading.Event()
    owner, name = (
        (console.store, "commit_durable_turn")
        if route == "send"
        else (console.store.persistence, "save_conversation_mixin_attempt")
    )
    real = getattr(owner, name)

    def held(*args, **kwargs):
        result = real(*args, **kwargs)
        committed.set()
        release.wait(10)
        return result

    setattr(owner, name, held)
    return committed, release


@pytest.mark.asyncio
@pytest.mark.parametrize("route", ["send", "regenerate"])
async def test_a_checkpoint_is_locked_from_the_moment_it_commits(
    tmp_path, databases, route
) -> None:
    """The lock is reserved before the row commits, not when the owner publishes."""
    console = window(tmp_path, databases)
    _user_id, reply_id = await first_turn(console)
    committed, release = hold_after_the_commit(console, route)
    action = (
        (lambda: console.controller.submit_draft("second question"))
        if route == "send"
        else (lambda: console.controller.regenerate_message(reply_id))
    )
    task = asyncio.create_task(action())
    try:
        assert await asyncio.to_thread(committed.wait, 10)
        [(reply, state, *_rest)] = checkpoints(console.db)
        assert state == "accepted"

        other = await relaunch(
            second_window(console, databases), conversation_of(console)
        )
        shown = other.store.dispatch_recovery_for_presentation(other.session_id)

        assert shown is not None and shown.assistant_message_id == reply
        assert shown.visible_copy == STILL_WRITING
        assert not any(a.enabled for a in shown.actions)
    finally:
        release.set()
    result = await finish(console, task)
    assert result.accepted, result.visible_copy
    assert row(console.db, reply)["content"] == REPLY
    assert checkpoints(console.db) == [] and lock_files(console.db) == []


@pytest.mark.asyncio
async def test_a_stop_whose_settlement_fails_hands_the_reply_to_recovery(
    tmp_path, databases, monkeypatch
) -> None:
    """Stop during the turn commit; the stopped settlement then fails.

    The reply is kept for recovery in this window, so its lock must go: the
    other window offers recovery instead of "still being written".
    """
    console = window(tmp_path, databases)
    await first_turn(console)
    committed, release = hold_after_the_commit(console, "send")
    monkeypatch.setattr(
        console.store, "_settle_dispatch_recovery", lambda *_a, **_k: False
    )
    task = asyncio.create_task(console.controller.submit_draft("second question"))
    try:
        assert await asyncio.to_thread(committed.wait, 10)
        assert console.controller.stop_active_run() is True
    finally:
        release.set()
    await asyncio.wait_for(task, 10)

    [(reply, state, *_rest)] = checkpoints(console.db)
    assert state == "accepted" and console.gateway.calls == 1
    owner = console.store.dispatch_recovery_for_session(console.session_id)
    assert owner is not None and owner.recovery_needed
    assert lock_files(console.db) == []
    other = await relaunch(second_window(console, databases), conversation_of(console))
    shown = other.store.dispatch_recovery_for_presentation(other.session_id)
    assert shown is not None and shown.assistant_message_id == reply
    assert shown.visible_copy != STILL_WRITING
    assert [a.label for a in shown.actions if a.enabled] == ["Retry response", "Discard"]


@pytest.mark.asyncio
async def test_a_failed_turn_commit_leaves_no_lock_behind(
    tmp_path, databases, monkeypatch
) -> None:
    """The reservation is released when the checkpoint never commits."""
    console = window(tmp_path, databases)
    await first_turn(console)

    def refuse(_acceptance):
        raise RuntimeError("disk full")

    monkeypatch.setattr(console.store, "commit_durable_turn", refuse)

    result = await console.controller.submit_draft("second question")

    assert result.accepted is False
    assert console.gateway.calls == 1
    assert lock_files(console.db) == []
    assert console.store._console_dispatch_lock_pins == {}


@pytest.mark.asyncio
async def test_a_cancelled_streaming_regenerate_hands_its_reply_to_recovery(
    tmp_path, databases
) -> None:
    """A worker cancelled outright mid-stream (not Stop) leaves no live lock.

    Red before this round: the owner stayed in flight with its lock file, and
    every other window was told the reply was still being written.
    """
    console = window(tmp_path, databases)
    _user_id, reply_id = await first_turn(console)
    task, reply = await start_hanging(
        console, lambda: console.controller.regenerate_message(reply_id)
    )

    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await asyncio.wait_for(task, 10)

    assert lock_files(console.db) == []
    owner = console.store.dispatch_recovery_for_session(console.session_id)
    assert owner is not None and owner.assistant_message_id == reply
    assert owner.recovery_needed and not owner.in_flight
    other = await relaunch(second_window(console, databases), conversation_of(console))
    shown = other.store.dispatch_recovery_for_presentation(other.session_id)
    assert shown is not None and shown.visible_copy != STILL_WRITING
    assert [a.label for a in shown.actions if a.enabled] == ["Retry anyway", "Discard"]


@pytest.mark.asyncio
async def test_a_regenerate_cancelled_during_its_save_hands_its_reply_to_recovery(
    tmp_path, databases
) -> None:
    """Cancelled while its reply row and checkpoint are being saved.

    The save finishes (it is shielded) and publishes the owner in flight;
    nothing will send it now, so it goes to recovery and its lock is released.
    """
    console = window(tmp_path, databases)
    _user_id, reply_id = await first_turn(console)
    committed, release = hold_after_the_commit(console, "regenerate")
    task = asyncio.create_task(console.controller.regenerate_message(reply_id))
    try:
        assert await asyncio.to_thread(committed.wait, 10)
        task.cancel()
        await asyncio.sleep(0)
    finally:
        release.set()
    with pytest.raises(asyncio.CancelledError):
        await asyncio.wait_for(task, 10)

    [(reply, state, *_rest)] = checkpoints(console.db)
    assert state == "accepted" and console.gateway.calls == 1
    owner = console.store.dispatch_recovery_for_session(console.session_id)
    assert owner is not None and owner.assistant_message_id == reply
    assert owner.recovery_needed and not owner.in_flight
    assert lock_files(console.db) == []
    other = await relaunch(second_window(console, databases), conversation_of(console))
    shown = other.store.dispatch_recovery_for_presentation(other.session_id)
    assert [a.label for a in shown.actions if a.enabled] == ["Retry response", "Discard"]


@pytest.mark.asyncio
async def test_a_finished_send_in_another_tab_keeps_this_tabs_reply_locked(
    tmp_path, databases
) -> None:
    """Two tabs in one window: tab 2's send ends while tab 1's reply is written.

    Tab 2's stream end releases the locks no live owner holds; tab 1's live
    reply must keep its lock, so another window still sees it being written.
    """
    console = window(tmp_path, databases)
    _user_id, reply_id = await first_turn(console)
    task, reply = await start_hanging(
        console, lambda: console.controller.regenerate_message(reply_id)
    )
    console.gateway.hang = False  # tab 1 stays parked; tab 2 streams through
    tab_2 = console.store.create_session(title="Second tab")

    second = await console.controller.submit_draft("tab two", session_id=tab_2.id)

    assert second.accepted, second.visible_copy
    assert len(lock_files(console.db)) == 1
    other = await relaunch(second_window(console, databases), conversation_of(console))
    shown = other.store.dispatch_recovery_for_presentation(other.session_id)
    assert shown is not None and shown.visible_copy == STILL_WRITING
    assert (await finish(console, task)).accepted
    assert row(console.db, reply)["content"] == REPLY
    assert lock_files(console.db) == []


# -- delta review (2026-11-29): an acceptance that ends without an owner -------


def _lock_files_of(db) -> list[str]:
    from pathlib import Path

    directory = Path(db.db_path).parent / "console_dispatch_locks"
    return sorted(p.name for p in directory.iterdir()) if directory.exists() else []


def _checkpoint_states(db) -> list[str]:
    return [
        row[0]
        for row in db.get_connection()
        .execute("SELECT state FROM console_dispatch_checkpoints")
        .fetchall()
    ]


@pytest.mark.asyncio
@pytest.mark.parametrize("held_at", ["in_commit", "before_lock"])
async def test_a_chat_start_cancelled_during_its_commit_leaves_no_lock_behind(
    tmp_path, databases, monkeypatch, held_at
) -> None:
    """Stop and a cancel land while the chat start's commit thread runs.

    The start ends review_required with its checkpoint saved and no owner
    published. Red before the delta fix: the reservation stayed pinned and the
    lock held until the window exited, so another window read the reply as
    still being written and offered nothing, and this window showed no card.
    ``before_lock`` holds the thread before it even takes the lock, so the
    reservation is made after its acceptance has ended.
    """
    from threading import Event

    from Tests.Chat.test_console_chat_start import _native_start_rig
    from tldw_chatbook.Chat import console_native_commit

    controller, store, runs, _source, target, _chain, request = (
        await _native_start_rig(tmp_path)
    )
    entered, release = Event(), Event()
    if held_at == "in_commit":
        original = store.commit_durable_turn

        def held(acceptance):
            entered.set()
            assert release.wait(10)
            return original(acceptance)

        store.commit_durable_turn = held
    else:
        locked = console_native_commit.locked_durable_commit

        def held_before_lock(*args):
            entered.set()
            assert release.wait(10)
            return locked(*args)

        monkeypatch.setattr(
            console_native_commit, "locked_durable_commit", held_before_lock
        )
    start = asyncio.create_task(controller._chat_start.start(request))
    try:
        assert await asyncio.to_thread(entered.wait, 5)
        item = controller._chat_start._active[target.id]
        store.switch_session(target.id)
        assert controller.stop_active_run()
        await asyncio.sleep(0.05)
        item.task.cancel()
        await asyncio.sleep(0.05)
        release.set()
        assert (await start).launch_status == "review_required"
        await asyncio.gather(*controller._chat_start.tasks())

        db = store.persistence.db
        assert _checkpoint_states(db) == ["accepted"]
        assert store.dispatch_recovery_for_session(target.id) is None
        assert _lock_files_of(db) == []
        assert store._console_dispatch_lock_pins == {}

        other = await relaunch(second_window_of(db, databases), request.conversation_id)
        shown = other.store.dispatch_recovery_for_presentation(other.session_id)
        assert shown is not None and shown.visible_copy != STILL_WRITING
        assert [a.label for a in shown.actions if a.enabled] == [
            "Retry response",
            "Discard",
        ]
    finally:
        release.set()
        await asyncio.gather(start, return_exceptions=True)
        await controller.shutdown()
        runs.close()


def second_window_of(db, databases) -> CharactersRAGDB:
    """Another window's connection to the profile database at ``db``."""
    other = CharactersRAGDB(db.db_path, client_id="window-b")
    databases.append(other)
    return other


@pytest.mark.asyncio
async def test_an_autonomous_turn_retired_at_trace_provenance_leaves_no_lock(
    tmp_path, monkeypatch
) -> None:
    """The automatic or queued trace-provenance retire publishes no owner."""
    from typing import Any

    from Tests.Chat.test_console_first_send_atomicity import _controller
    from Tests.Chat.test_console_trace_first_send_atomicity import (
        _fail_trace_request_once,
        _force_capture_on,
        _record_provider_entries,
    )
    from tldw_chatbook.Chat.console_chat_controller import (
        ConsoleRunState,
        ConsoleRunStatus,
        ConsoleSubmissionOrigin,
    )
    from tldw_chatbook.Chat.console_prompt_queue_coordinator import _PromptChain

    db, store, controller, _gateway = _controller(tmp_path)
    _force_capture_on(monkeypatch)
    entries = _record_provider_entries(controller, monkeypatch)
    _fail_trace_request_once("missing_repository", store=store, monkeypatch=monkeypatch)
    coordinator = controller.prompt_queue_coordinator
    registry = coordinator.registry
    begun = registry.begin_chain("session-1", context_epoch=0, expected_revision=0)
    admitted = registry.admit(
        "session-1", text="autonomous queued body", expected_revision=begun.snapshot.revision
    )
    coordinator._chains["session-1"] = _PromptChain()
    controller._set_run_state(
        ConsoleRunState(ConsoleRunStatus.COMPLETED), session_id="session-1"
    )
    submitted: list[Any] = []

    async def submit_queued(text: str, **kwargs: Any):
        result = await controller.submit_draft(
            text,
            session_id=kwargs["session_id"],
            origin=ConsoleSubmissionOrigin.QUEUED,
            queue_entry_id=kwargs["entry_id"],
            queue_authorization=kwargs["authorization"],
        )
        submitted.append(result)
        return result

    coordinator._submit_queued = submit_queued
    assert admitted.entry_id is not None
    await coordinator._drain_waiting("session-1", ConsoleRunStatus.COMPLETED)

    assert [r.terminal_status for r in submitted] == [ConsoleRunStatus.FAILED]
    assert entries == [] and controller._durable_postcommit_continuations == {}
    assert _lock_files_of(db) == []
    assert store._console_dispatch_lock_pins == {}


@pytest.mark.asyncio
async def test_a_manual_trace_provenance_pause_keeps_its_lock_until_cancel(
    tmp_path, monkeypatch
) -> None:
    """The paused card still owns the turn, so its lock stays; Cancel lets go."""
    from Tests.Chat.test_console_first_send_atomicity import _controller
    from Tests.Chat.test_console_trace_first_send_atomicity import (
        _fail_trace_request_once,
        _force_capture_on,
        _record_provider_entries,
    )
    from tldw_chatbook.Utils.instance_lock import KeyedLivenessLocks
    from tldw_chatbook.Chat.console_dispatch_repository import dispatch_lock_directory

    db, store, controller, _gateway = _controller(tmp_path)
    _force_capture_on(monkeypatch)
    _record_provider_entries(controller, monkeypatch)
    _fail_trace_request_once("missing_repository", store=store, monkeypatch=monkeypatch)

    first = await controller.submit_draft("secret durable body", session_id="session-1")
    paused = store.preparation_for_session("session-1")
    assert first.accepted and paused is not None
    other = KeyedLivenessLocks(dispatch_lock_directory(db), object())

    assert other.held_elsewhere(first.assistant_message_id) is True
    assert len(_lock_files_of(db)) == 1

    cancelled = controller.cancel_library_preparation(paused.preparation_id)

    assert cancelled.visible_copy == "Trace recovery canceled."
    assert other.held_elsewhere(first.assistant_message_id) is False
    assert _lock_files_of(db) == []
    assert store._console_dispatch_lock_pins == {}


@pytest.mark.asyncio
async def test_a_paused_turn_whose_chat_closes_leaves_no_lock(
    tmp_path, monkeypatch
) -> None:
    """Closing the chat retires the paused turn without publishing an owner."""
    from Tests.Chat.test_console_first_send_atomicity import _controller
    from Tests.Chat.test_console_trace_first_send_atomicity import (
        _fail_trace_request_once,
        _force_capture_on,
        _record_provider_entries,
    )

    db, store, controller, _gateway = _controller(tmp_path)
    _force_capture_on(monkeypatch)
    _record_provider_entries(controller, monkeypatch)
    _fail_trace_request_once("missing_repository", store=store, monkeypatch=monkeypatch)
    store.create_session(session_id="session-2", title="Chat 2")
    first = await controller.submit_draft("secret durable body", session_id="session-1")
    assert first.accepted and len(_lock_files_of(db)) == 1

    from Tests.Chat.console_close_helpers import close_controller_session

    close_controller_session(controller, "session-1")

    assert controller._durable_postcommit_continuations == {}
    assert _lock_files_of(db) == []
    assert store._console_dispatch_lock_pins == {}


@pytest.mark.asyncio
async def test_a_pending_reply_save_that_raises_leaves_no_lock_or_pin(
    tmp_path, databases, monkeypatch
) -> None:
    """The mix-in save of a pre-provider reply row fails: nothing stays locked."""
    import sqlite3

    console = window(tmp_path, databases)
    _user_id, reply_id = await first_turn(console)
    persistence = console.store.persistence
    original = persistence.save_conversation_mixin_attempt

    def locked_database(*args, **kwargs):
        if kwargs.get("pending_checkpoint") is not None:
            raise sqlite3.OperationalError("database is locked")
        return original(*args, **kwargs)

    monkeypatch.setattr(persistence, "save_conversation_mixin_attempt", locked_database)

    result = await console.controller.regenerate_message(reply_id)

    assert result.visible_copy == (
        "Mix-in attempt could not be saved; response was not sent."
    )
    assert not result.provider_started and console.gateway.calls == 1
    assert lock_files(console.db) == []
    assert console.store._console_dispatch_lock_pins == {}


@pytest.mark.asyncio
async def test_a_failed_send_transition_holds_the_lock_until_recovery_takes_it(
    tmp_path, databases, monkeypatch
) -> None:
    """The checkpoint swap fails: the lock is held until the reply goes to recovery.

    Before the review round a failed transition released the lock at once,
    leaving the accepted checkpoint unlocked while this window still owned it.
    """
    from tldw_chatbook.Chat.console_dispatch_checkpoint import (
        ConsoleDispatchCheckpointState,
    )
    from tldw_chatbook.Chat.console_dispatch_repository import (
        ConsoleDispatchRepository,
        dispatch_lock_directory,
    )
    from tldw_chatbook.Utils.instance_lock import KeyedLivenessLocks

    console = window(tmp_path, databases)
    await first_turn(console)
    real_cas = ConsoleDispatchRepository.cas_state

    def failing_cas(self, transition):
        if transition.new_state is ConsoleDispatchCheckpointState.DISPATCH_STARTED:
            raise RuntimeError("disk I/O error")
        return real_cas(self, transition)

    monkeypatch.setattr(ConsoleDispatchRepository, "cas_state", failing_cas)
    other = KeyedLivenessLocks(dispatch_lock_directory(console.db), object())
    real_mark = console.store.mark_dispatch_recovery_needed
    observed: list[tuple[str, bool]] = []

    def observed_mark(session_id, assistant_message_id, **kwargs):
        observed.append(("before", other.held_elsewhere(assistant_message_id)))
        handed = real_mark(session_id, assistant_message_id, **kwargs)
        observed.append(("after", other.held_elsewhere(assistant_message_id)))
        return handed

    monkeypatch.setattr(console.store, "mark_dispatch_recovery_needed", observed_mark)

    result = await console.controller.submit_draft("second question")

    assert result.provider_started is False
    assert console.gateway.calls == 1
    assert observed[:2] == [("before", True), ("after", False)]
    assert lock_files(console.db) == []
    owner = console.store.dispatch_recovery_for_session(console.session_id)
    assert owner is not None and owner.recovery_needed


# -- second delta review (2026-11-29): release races ---------------------------


def test_a_release_between_a_late_commits_pin_and_its_lock_leaks_nothing(
    tmp_path, databases
) -> None:
    """A release lands after a late commit pinned its reservation, before its lock.

    The acceptance has already ended. Red on the first delta round: the release
    dropped the pin with nothing held yet, then the thread took the lock and its
    own exit found no pin, so the lock stayed held and another window read the
    reply as still being written.
    """
    from tldw_chatbook.Chat.console_dispatch_repository import (
        dispatch_lock_directory,
        dispatch_locks_for,
        release_unowned_dispatch_locks,
    )
    from tldw_chatbook.Chat.console_native_commit import locked_durable_commit
    from tldw_chatbook.Utils.instance_lock import KeyedLivenessLocks

    console = window(tmp_path, databases)
    store = console.store
    locks = dispatch_locks_for(store)
    real_acquire = locks.acquire

    def racing_acquire(key):
        release_unowned_dispatch_locks(store)  # the event loop's release lands here
        return real_acquire(key)

    locks.acquire = racing_acquire
    acceptance = SimpleNamespace(assistant_message_id="late-commit-reply")
    try:
        committed = locked_durable_commit(
            store, lambda _acceptance: "committed", acceptance, lambda: False
        )
    finally:
        locks.acquire = real_acquire

    other = KeyedLivenessLocks(dispatch_lock_directory(console.db), object())
    assert committed == "committed"
    assert not locks.holds("late-commit-reply")
    assert store._console_dispatch_lock_pins == {}
    assert other.held_elsewhere("late-commit-reply") is False
    assert lock_files(console.db) == []


def test_a_release_never_frees_a_reservation_made_after_it_began(
    tmp_path, databases
) -> None:
    """Another chat's commit reserves while a release is already running.

    Red on the first delta round: the release judged ownership from a snapshot
    taken before the reservation, then released the new, live reservation, so
    another window could Discard that reply until its owner was published.
    """
    from tldw_chatbook.Chat.console_dispatch_repository import (
        dispatch_lock_directory,
        dispatch_locks_for,
        release_unowned_dispatch_locks,
        reserve_dispatch_lock,
    )
    from tldw_chatbook.Utils.instance_lock import KeyedLivenessLocks

    console = window(tmp_path, databases)
    store = console.store
    locks = dispatch_locks_for(store)
    real_held_ids = locks.held_ids
    reserved: list[bool | None] = []

    def racing_held_ids():
        if not reserved:  # the other chat's commit thread reserves here
            reserved.append(
                reserve_dispatch_lock(store, "live-reservation", lambda: True)
            )
        return real_held_ids()

    locks.held_ids = racing_held_ids
    try:
        release_unowned_dispatch_locks(store)
    finally:
        locks.held_ids = real_held_ids

    other = KeyedLivenessLocks(dispatch_lock_directory(console.db), object())
    assert reserved == [True]
    assert locks.holds("live-reservation")
    assert "live-reservation" in store._console_dispatch_lock_pins
    assert other.held_elsewhere("live-reservation") is True
    locks.release_all()


@pytest.mark.asyncio
async def test_a_sends_lock_is_held_between_its_commit_and_its_owner(
    tmp_path, databases
) -> None:
    """A normal send, held after its commit returned and before its owner publishes.

    Nothing but the running acceptance keeps this reservation: without it the
    lock was released at the commit's end and taken again when the owner
    published, leaving the accepted checkpoint unlocked in between.
    """
    from tldw_chatbook.Chat.console_dispatch_repository import dispatch_lock_directory
    from tldw_chatbook.Utils.instance_lock import KeyedLivenessLocks

    console = window(tmp_path, databases)
    await first_turn(console)
    store = console.store
    reached, release = asyncio.Event(), asyncio.Event()
    real = store.reconcile_durable_turn_settings

    async def held(*args, **kwargs):
        reached.set()
        await release.wait()
        return await real(*args, **kwargs)

    store.reconcile_durable_turn_settings = held
    task = asyncio.create_task(console.controller.submit_draft("second question"))
    try:
        await asyncio.wait_for(reached.wait(), 10)
        [(reply, state, *_rest)] = checkpoints(console.db)
        other = KeyedLivenessLocks(dispatch_lock_directory(console.db), object())

        assert state == "accepted"
        assert store.dispatch_recovery_for_session(console.session_id) is None
        assert reply in store._console_dispatch_lock_pins
        assert other.held_elsewhere(reply) is True
    finally:
        release.set()
    store.reconcile_durable_turn_settings = real
    result = await finish(console, task)
    assert result.accepted, result.visible_copy
    assert row(console.db, reply)["content"] == REPLY
    assert checkpoints(console.db) == [] and lock_files(console.db) == []


# -- rebase onto #3717 (2026-11-30): one reason per card -----------------------


@pytest.mark.asyncio
@pytest.mark.parametrize("phase", ["accepted", "dispatch_started"])
async def test_a_changed_reply_another_window_writes_shows_only_that_reason(
    tmp_path, databases, monkeypatch, phase
) -> None:
    """Unrebuildable and still being written: the card gives one reason.

    For an ``accepted`` reply #3717's offer replaced this window's "still being
    written" reason on Retry response with its own rebuild reason, so the card
    gave two different reasons. Once dispatch started, Retry anyway is the
    lock's alone.
    """
    from Tests.Chat.test_console_pending_reply_checkpoint import change_the_request

    console = window(tmp_path, databases)
    _user_id, reply_id = await first_turn(console)
    change_the_request(console, monkeypatch, "world_info")
    if phase == "accepted":
        reached, release = hold_before_the_swap(console)
        task = asyncio.create_task(console.controller.regenerate_message(reply_id))
        await asyncio.wait_for(reached.wait(), 10)
        [(reply, *_rest)] = checkpoints(console.db)
        label = "Retry response"
    else:
        task, reply = await start_hanging(
            console, lambda: console.controller.regenerate_message(reply_id)
        )
        release = None
        label = "Retry anyway"

    other = await relaunch(second_window(console, databases), conversation_of(console))
    shown = other.store.dispatch_recovery_for_presentation(other.session_id)

    assert shown is not None and shown.assistant_message_id == reply
    assert shown.visible_copy == STILL_WRITING
    assert [(a.label, a.enabled, a.disabled_reason) for a in shown.actions] == [
        (label, False, STILL_WRITING),
        ("Discard", False, STILL_WRITING),
    ]
    retried = await other.controller.retry_dispatch_recovery(other.session_id)
    discarded = await other.controller.discard_dispatch_recovery(other.session_id)
    assert (retried.accepted, retried.visible_copy) == (False, STILL_WRITING)
    assert (discarded.accepted, discarded.visible_copy) == (False, STILL_WRITING)
    assert other.gateway.calls == 0
    if release is not None:
        release.set()
    assert (await finish(console, task)).accepted
    assert row(console.db, reply)["content"] == REPLY


# -- delta review of the #3717 composition (2026-11-30) --------------------------


async def failed_transition_then_other_window_retries(console, databases, monkeypatch):
    """A's send fails its swap (A's ledger stays, its lock goes); B's Retry writes.

    Returns B's window and B's Retry task, parked inside its provider call.
    """
    from tldw_chatbook.Chat.console_dispatch_checkpoint import (
        ConsoleDispatchCheckpointState,
    )
    from tldw_chatbook.Chat.console_dispatch_repository import (
        ConsoleDispatchRepository,
    )

    await first_turn(console)
    real_cas = ConsoleDispatchRepository.cas_state
    fails = [True]

    def failing_once(self, transition):
        if fails and transition.new_state is ConsoleDispatchCheckpointState.DISPATCH_STARTED:
            fails.pop()
            raise RuntimeError("disk I/O error")
        return real_cas(self, transition)

    monkeypatch.setattr(ConsoleDispatchRepository, "cas_state", failing_once)
    sent = await console.controller.submit_draft("second question")
    assert sent.provider_started is False
    other = await relaunch(second_window(console, databases), conversation_of(console))
    other.gateway.hang = True
    b_task = asyncio.create_task(other.controller.retry_dispatch_recovery(other.session_id))
    await asyncio.wait_for(other.gateway.started.wait(), 10)
    return other, b_task


@pytest.mark.asyncio
async def test_a_live_ledger_and_another_windows_retry_give_one_reason(
    tmp_path, databases, monkeypatch
) -> None:
    """Both can be true at once: this window still holds the request, another writes it.

    After a failed swap this window's ledger lives (its Retry would resume the
    held request) while its lock is gone, and another window's Retry takes it.
    The card must say only "still being written", which holds only because the
    held-elsewhere check comes before #3717's held-request offer.
    """
    from tldw_chatbook.Chat.console_predispatch_block import resumes_exactly

    console = window(tmp_path, databases)
    other, b_task = await failed_transition_then_other_window_retries(
        console, databases, monkeypatch
    )
    try:
        calls = console.gateway.calls
        pressed = await console.controller.retry_dispatch_recovery(console.session_id)
        owner = console.store.dispatch_recovery_for_presentation(console.session_id)

        assert (pressed.accepted, pressed.visible_copy) == (False, STILL_WRITING)
        assert console.gateway.calls == calls
        assert resumes_exactly(console.store, owner) and owner.held_elsewhere
        assert [(a.label, a.enabled, a.disabled_reason) for a in owner.actions] == [
            ("Retry response", False, STILL_WRITING),
            ("Discard", False, STILL_WRITING),
        ]
    finally:
        other.gateway.release.set()
        assert (await asyncio.wait_for(b_task, 10)).accepted


@pytest.mark.asyncio
@pytest.mark.parametrize("stop", ["not_sent", "threshold"])
async def test_a_not_sent_card_another_window_writes_gives_only_that_reason(
    tmp_path, databases, monkeypatch, stop
) -> None:
    """A turn refused before dispatch is noted; then another window's Retry writes it.

    Red before: the "Not sent" presentation replaced the held-elsewhere one,
    so the card read "Not sent — … then Discard and Resend" with Retry and
    Discard disabled for two different reasons. ``threshold`` (review r4): a
    turn that stopped at the compaction threshold (TASK-46522) offers no Send
    without compacting while another window writes it.
    """
    from tldw_chatbook.Chat import console_predispatch_block as block
    from tldw_chatbook.UI.Console_Modules.dispatch_recovery import (
        derive_dispatch_recovery_presentation,
    )

    console = window(tmp_path, databases)
    other, b_task = await failed_transition_then_other_window_retries(
        console, databases, monkeypatch
    )
    owner = console.store.dispatch_recovery_for_presentation(console.session_id)
    note = (
        block.note_predispatch_block
        if stop == "not_sent"
        else block._note_threshold_stop
    )
    try:
        note(owner.assistant_message_id)
        discarded = await console.controller.discard_dispatch_recovery(console.session_id)
        shown = derive_dispatch_recovery_presentation(
            console.store.dispatch_recovery_for_presentation(console.session_id)
        )

        assert (discarded.accepted, discarded.visible_copy) == (False, STILL_WRITING)
        assert shown.visible_copy == STILL_WRITING
        assert [(a.label, a.enabled, a.disabled_reason) for a in shown.actions] == [
            ("Retry response", False, STILL_WRITING),
            ("Discard", False, STILL_WRITING),
        ]
    finally:
        block._NOTED.pop(owner.assistant_message_id, None)
        block._HELD.pop(owner.assistant_message_id, None)
        other.gateway.release.set()
        assert (await asyncio.wait_for(b_task, 10)).accepted
