"""TASK-72960: saying why a branch change was refused leaves a live turn alone.

The refusal re-reads the chat's owner, so that another window's card appears.
The re-read owner is never a live one. While a card's Retry checks its provider,
or a turn waits on its trace card, the run state still allows a send; replacing
that owner ended the Retry, or put a second card up for the paused turn.
"""

from __future__ import annotations

import asyncio
from types import SimpleNamespace

import pytest

from Tests.Chat.test_console_pending_reply_checkpoint import (
    checkpoints,
    conversation_of,
    crash_copy,
    databases,
    finish,
    first_turn,
    relaunch,
    row,
    start_hanging,
    window,
)
from Tests.Chat.test_console_turn_resend import REPLY
from tldw_chatbook.Chat.console_dispatch_repository import (
    DISPATCH_REFUSAL_OVER_COPY,
    branch_move_refused,
)
from tldw_chatbook.DB.ChaChaNotes_DB import CharactersRAGDB
from tldw_chatbook.UI.Console_Modules.message import ConsoleMessageController

pytestmark = pytest.mark.bootstrap_profile

__all__ = ["databases"]  # the shared fixture

PENDING = "Finish or discard the pending response before changing branch."


def _screen(controller) -> SimpleNamespace:
    """The parts of the message controller that a refused move uses."""
    notices: list[str] = []
    screen = SimpleNamespace(
        notices=notices,
        app_instance=SimpleNamespace(notify=lambda text, **_kw: notices.append(text)),
        run_worker=lambda *_args, **_kw: None,
        _ensure_console_chat_controller=lambda: controller,
        _ensure_console_chat_store=lambda: controller.store,
        _sync_native_console_chat_ui=lambda: None,
    )
    screen._warn_branch_move_refused = lambda session_id: (
        ConsoleMessageController._warn_branch_move_refused(screen, session_id)
    )
    return screen


async def test_a_refused_move_does_not_end_a_card_retry(tmp_path, databases) -> None:  # noqa: F811
    console = window(tmp_path, databases)
    _question, answer = await first_turn(console)
    task, reply = await start_hanging(
        console, lambda: console.controller.submit_draft("second question")
    )
    saved_answer = console.store.get_message(answer).persisted_message_id
    db = crash_copy(console, tmp_path, "crashed", databases)
    await finish(console, task)
    crashed = await relaunch(db, conversation_of(console))
    store, controller, chat = crashed.store, crashed.controller, crashed.session_id
    entered, release = asyncio.Event(), asyncio.Event()
    resolve = crashed.gateway.resolve_for_send

    async def held(selection):
        entered.set()
        await release.wait()
        return await resolve(selection)

    crashed.gateway.resolve_for_send = held
    retry = asyncio.create_task(controller.retry_dispatch_recovery(chat))
    await asyncio.wait_for(entered.wait(), 10)
    owner = store.dispatch_recovery_for_session(chat)
    assert owner.in_flight and controller.run_state_for(chat).is_send_allowed
    path = store.active_path_message_ids(chat)
    earlier = next(
        node.id
        for node in store.all_messages_for_session(chat)
        if node.persisted_message_id == saved_answer
    )

    screen = _screen(controller)
    refused = ConsoleMessageController._branch_move_refused(screen, chat, earlier)

    assert refused and screen.notices == [PENDING]
    assert store.active_path_message_ids(chat) == path
    assert store.dispatch_recovery_for_session(chat).in_flight
    release.set()
    result = await asyncio.wait_for(retry, 10)
    assert result.accepted, result.visible_copy
    assert row(db, reply)["content"] == REPLY
    assert checkpoints(db) == []


async def test_the_warning_puts_no_second_card_on_a_paused_turn(
    tmp_path, monkeypatch
) -> None:
    from Tests.Chat.test_console_first_send_atomicity import _controller
    from Tests.Chat.test_console_trace_first_send_atomicity import (
        _fail_trace_request_once,
        _force_capture_on,
        _record_provider_entries,
    )

    _db, store, controller, _gateway = _controller(tmp_path)
    _force_capture_on(monkeypatch)
    _record_provider_entries(controller, monkeypatch)
    _fail_trace_request_once("missing_repository", store=store, monkeypatch=monkeypatch)
    first = await controller.submit_draft("a question", session_id="session-1")
    paused = store.preparation_for_session("session-1")
    assert first.accepted and paused is not None
    assert store.dispatch_recovery_for_presentation("session-1") is None

    screen = _screen(controller)
    screen._warn_branch_move_refused("session-1")

    assert screen.notices == [PENDING]
    assert store.dispatch_recovery_for_presentation("session-1") is None
    controller.cancel_library_preparation(paused.preparation_id)


async def test_the_warning_names_no_pending_response_once_it_has_ended(
    tmp_path,
    databases,  # noqa: F811
) -> None:
    """The other window's reply can settle between the refusal and the re-read."""
    console = window(tmp_path, databases)
    question, _answer = await first_turn(console)
    db = CharactersRAGDB(databases[-1].db_path, client_id="window-b")
    databases.append(db)
    other = await relaunch(db, conversation_of(console))
    other_answer = other.store.active_path_message_ids(other.session_id)[-1]
    task, _reply = await start_hanging(
        other, lambda: other.controller.regenerate_message(other_answer)
    )
    move = console.store.set_active_leaf
    assert branch_move_refused(move, console.session_id, question)
    assert (await finish(other, task)).accepted
    assert checkpoints(db) == []

    screen = _screen(console.controller)
    screen._warn_branch_move_refused(console.session_id)

    assert screen.notices == [DISPATCH_REFUSAL_OVER_COPY]
