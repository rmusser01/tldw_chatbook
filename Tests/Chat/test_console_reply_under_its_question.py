"""A saved turn's reply belongs under its own question.

The user can move to another branch with ``<`` / ``>`` while the turn is being
saved. The reply used to be put under whatever branch was shown,
so the send found an older question above it: the turn was saved, nothing went
to the model, and the chat refused new messages.
"""

from __future__ import annotations

import asyncio

import pytest

from Tests.Chat.test_console_turn_resend import (
    ASSISTANT,
    REPLY,
    SYSTEM,
    _console,
    _path,
)
from Tests.Chat.test_console_turn_resend import databases  # noqa: F401 - fixture

pytestmark = pytest.mark.bootstrap_profile

QUESTION = "third question"


@pytest.mark.parametrize("send", ["first press", "Retry"])
@pytest.mark.parametrize("where", ["earlier reply", "empty start"])
async def test_a_branch_change_during_the_save_keeps_the_reply_with_its_question(
    tmp_path, databases, monkeypatch, send, where  # noqa: F811
):
    console = _console(tmp_path, databases)
    controller, store, chat = console.controller, console.store, console.session_id
    for text in ("one", "two"):
        assert (await controller.submit_draft(text)).accepted
    before = [row.content for row in _path(console)]
    earlier = next(row.id for row in _path(console) if row.role is ASSISTANT)
    commit, loop = store.commit_durable_turn, asyncio.get_running_loop()
    if send == "Retry":

        def locked(*_args, **_kwargs):
            raise RuntimeError("database is locked")

        with monkeypatch.context() as patch:
            patch.setattr(store, "commit_durable_turn", locked)
            assert not (await controller.submit_draft(QUESTION)).accepted
        held = store.preparation_for_session(chat)
    moved = []

    async def move():
        store.set_active_leaf(chat, earlier if where == "earlier reply" else None)
        moved.append(where)

    def commit_while_the_user_moves(*args, **kwargs):
        # The save runs on its own thread; the screen's thread stays free.
        asyncio.run_coroutine_threadsafe(move(), loop).result(10)
        return commit(*args, **kwargs)

    sent = len(console.gateway.seen)
    monkeypatch.setattr(store, "commit_durable_turn", commit_while_the_user_moves)
    if send == "Retry":
        result = await controller.retry_library_preparation(held.preparation_id)
    else:
        result = await controller.submit_draft(QUESTION)
    monkeypatch.setattr(store, "commit_durable_turn", commit)

    assert moved == [where]
    assert result.accepted, result.visible_copy
    assert len(console.gateway.seen) == sent + 1, result.visible_copy
    assert QUESTION in str(console.gateway.seen[-1])
    # Questions and replies only: Retry also leaves a stray "already running" note.
    turns = [row.content for row in _path(console) if row.role is not SYSTEM]
    assert turns == [*before, QUESTION, REPLY]
    saved_leaf = console.db.get_conversation_active_leaf(
        store._session_or_raise(chat).persisted_conversation_id
    )
    assert saved_leaf == _path(console)[-1].persisted_message_id
    following = await controller.submit_draft("fourth")
    assert following.accepted, following.visible_copy


async def test_a_branch_change_as_a_temporary_send_is_accepted(
    tmp_path, databases, monkeypatch  # noqa: F811
):
    """A temporary chat saves no turn, but it waits for the prompt history."""
    console = _console(tmp_path, databases)
    controller, store = console.controller, console.store
    chat = store.create_session(title="Temporary", ephemeral=True).id
    console.session_id = chat
    for text in ("one", "two"):
        assert (await controller.submit_draft(text)).accepted
    before = [row.content for row in _path(console)]
    earlier = next(row.id for row in _path(console) if row.role is ASSISTANT)
    record, moved = controller._record_prompt_history, []

    async def record_while_the_user_moves(*args):
        await record(*args)
        store.set_active_leaf(chat, earlier)
        moved.append(chat)

    with monkeypatch.context() as patch:
        patch.setattr(controller, "_record_prompt_history", record_while_the_user_moves)
        result = await controller.submit_draft(QUESTION)

    assert moved == [chat] and result.accepted, result.visible_copy
    assert QUESTION in str(console.gateway.seen[-1])
    assert [row.content for row in _path(console)] == [*before, QUESTION, REPLY]


async def test_retry_after_a_branch_change_waits_for_the_question(
    tmp_path, databases, monkeypatch  # noqa: F811
):
    """A failed save's card stays up, so the change can come long before Retry."""
    console = _console(tmp_path, databases)
    controller, store, chat = console.controller, console.store, console.session_id
    for text in ("one", "two"):
        assert (await controller.submit_draft(text)).accepted
    earlier = next(row.id for row in _path(console) if row.role is ASSISTANT)

    def locked(*_args, **_kwargs):
        raise RuntimeError("database is locked")

    with monkeypatch.context() as patch:
        patch.setattr(store, "commit_durable_turn", locked)
        assert not (await controller.submit_draft(QUESTION)).accepted
    held = store.preparation_for_session(chat)
    sent = len(console.gateway.seen)
    store.set_active_leaf(chat, earlier)

    refused = await controller.retry_library_preparation(held.preparation_id)

    assert not refused.accepted
    assert len(console.gateway.seen) == sent
    assert store.preparation_for_session(chat).state.value == "paused"
    store.set_active_leaf(chat, held.transient_user_message_id)
    result = await controller.retry_library_preparation(held.preparation_id)
    assert result.accepted, result.visible_copy
    assert len(console.gateway.seen) == sent + 1
    assert QUESTION in str(console.gateway.seen[-1])
