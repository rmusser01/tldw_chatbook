"""Saving a temporary chat after part of it was deleted (TASK-54719).

A mix-in attempt names its question and its reply. A deleted one is not saved,
so its attempt cannot be saved either; before, it made every save fail.
"""

import asyncio

import pytest

from Tests.Chat.test_console_turn_resend import (
    ASSISTANT,
    REPLY,
    USER,
    _console,
    _echo_resender,
    _path,
    _stopped_empty_turn,
)
from Tests.Chat.test_console_turn_resend import (
    databases as databases,  # noqa: PLC0414 - shared fixture
)
from tldw_chatbook.Chat.console_message_actions import is_refused_echo
from tldw_chatbook.Chat.console_message_delete import (
    delete_subtree_for_undo,
    restore_deleted_subtree,
)
from tldw_chatbook.Chat.console_session_settings import ConsoleSessionSettings
from tldw_chatbook.Chat.console_turn_resend import resend_turn

pytestmark = pytest.mark.bootstrap_profile


def _temporary(tmp_path, databases):
    console = _console(tmp_path, databases)
    session = console.store.create_session(
        title="Temporary",
        ephemeral=True,
        settings=ConsoleSessionSettings(provider="llama_cpp", model="test-model"),
    )
    console.session_id = session.id
    return console


def _save(console, kept, *, replaces=None, off_path=()):
    """Save, and check the saved rows and the attempt of each saved reply.

    ``off_path`` holds replies on other branches as (question, reply) pairs.
    """
    conversation_id = console.store.promote_ephemeral_session(console.session_id)
    assert conversation_id
    path = _path(console)
    assert [row.content for row in path] == kept
    others = [
        tuple(console.store.get_message(row.id) for row in pair) for pair in off_path
    ]
    connection = console.db.get_connection()
    rows = connection.execute(
        "SELECT id FROM messages WHERE conversation_id = ?", (conversation_id,)
    ).fetchall()
    assert {row[0] for row in rows} == {
        row.persisted_message_id for row in (*path, *(reply for _, reply in others))
    }
    attempts = connection.execute(
        "SELECT attempt_id, user_message_id, assistant_message_id, "
        "retry_of_attempt_id, replaces_attempt_id FROM console_prompt_mixin_attempts "
        "WHERE conversation_id = ? ORDER BY rowid",
        (conversation_id,),
    ).fetchall()
    answered = [
        (question, reply)
        for question, reply in (*others, *zip(path, path[1:]))
        if question.role is USER and reply.role is ASSISTANT
    ]
    assert [tuple(row) for row in attempts] == [
        (
            reply.metadata.mixin_attempt_id,
            question.persisted_message_id,
            reply.persisted_message_id,
            None,
            replaces if reply is path[-1] else None,
        )
        for question, reply in answered
    ]
    # A reopened chat reads the record through the saved row's own marker.
    for _question, reply in answered:
        replay = console.store.persistence.get_conversation_mixin_attempt(
            conversation_id, assistant_message_id=reply.persisted_message_id
        )
        assert replay.status == "recorded"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("position", "kept"),
    [
        (0, ["edited"]),
        (1, ["first", "edited"]),
        (3, ["first", REPLY, "second", "edited"]),
    ],
    ids=["question", "reply", "last-reply"],
)
async def test_a_temporary_chat_is_saved_after_an_edit(
    tmp_path, databases, position, kept
):
    """An edit drops the turns below it, whose mix-in records stay (TASK-75683)."""
    console = _temporary(tmp_path, databases)
    for draft in ("first", "second"):
        assert (await console.controller.submit_draft(draft)).accepted
    console.store.update_message_content(_path(console)[position].id, "edited")
    assert [row.content for row in _path(console)] == kept

    _save(console, kept)


@pytest.mark.asyncio
async def test_an_edit_above_a_running_reply_is_refused(tmp_path, databases):
    """The edit would remove the reply while it is written (TASK-75683).

    A saved chat refuses it through its dispatch checkpoint; a temporary one has none.
    """
    console = _temporary(tmp_path, databases)
    assert (await console.controller.submit_draft("first")).accepted
    console.gateway.mode = "hang"
    sending = asyncio.create_task(console.controller.submit_draft("second"))
    await asyncio.wait_for(console.gateway.started.wait(), 10)

    for position in (0, 1, 2):
        with pytest.raises(ValueError, match="Wait for response to finish"):
            console.store.update_message_content(
                _path(console)[position].id, "too early"
            )

    console.gateway.mode = "ok"
    console.gateway.release.set()
    assert (await asyncio.wait_for(sending, 10)).accepted
    _save(console, ["first", REPLY, "second", REPLY])


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("position", "kept"),
    [
        (2, ["first", REPLY]),
        (3, ["first", REPLY, "second"]),
    ],
    ids=["question", "reply"],
)
async def test_a_temporary_chat_is_saved_after_a_delete(
    tmp_path, databases, position, kept
):
    console = _temporary(tmp_path, databases)
    for draft in ("first", "second"):
        assert (await console.controller.submit_draft(draft)).accepted
    console.store.delete_message(_path(console)[position].id)

    _save(console, kept)


@pytest.mark.asyncio
async def test_an_undone_delete_keeps_the_attempt(tmp_path, databases):
    console = _temporary(tmp_path, databases)
    for draft in ("first", "second"):
        assert (await console.controller.submit_draft(draft)).accepted
    deleted, _held = delete_subtree_for_undo(console.store, _path(console)[2].id)
    restore_deleted_subtree(console.store, deleted)

    _save(console, ["first", REPLY, "second", REPLY])


@pytest.mark.asyncio
@pytest.mark.parametrize("delete_original", [False, True], ids=["kept", "deleted"])
async def test_a_regenerated_reply_names_the_reply_it_replaced_only_if_that_is_saved(
    tmp_path, databases, delete_original
):
    console = _temporary(tmp_path, databases)
    controller = console.controller
    assert (await controller.submit_draft("first")).accepted
    question, original = _path(console)
    assert (await controller.regenerate_message(original.id)).accepted
    assert _path(console)[1].id != original.id
    if delete_original:
        console.store.delete_message(original.id)
        _save(console, ["first", REPLY])
        return
    # The replaced reply stays on its own branch while a later turn goes.
    assert (await controller.submit_draft("second")).accepted
    console.store.delete_message(_path(console)[2].id)
    _save(
        console,
        ["first", REPLY],
        replaces=original.metadata.mixin_attempt_id,
        off_path=[(question, original)],
    )


@pytest.mark.asyncio
async def test_a_temporary_chat_is_saved_after_a_stopped_turn_was_resent(
    tmp_path, databases
):
    """Resend links its attempt to the one of the empty reply it cleared."""
    console = _temporary(tmp_path, databases)
    await _stopped_empty_turn(console)
    result = await resend_turn(console.controller, _path(console)[0].id)
    assert result.accepted, result.visible_copy

    _save(console, ["hello there", REPLY])


@pytest.mark.asyncio
async def test_a_temporary_chat_is_saved_after_a_cancelled_turn_was_resent(
    tmp_path, databases, monkeypatch
):
    """The folder picker's Cancel comes after the turn's attempt was recorded,
    and Resend is offered once the failed reply is deleted."""
    console = _temporary(tmp_path, databases)
    controller = console.controller

    async def cancelled(**kwargs):
        return controller._refuse_turn_for_project_setup(
            kwargs["assistant_message_id"],
            console.session_id,
            "project_binding_required",
        )

    with monkeypatch.context() as patch:
        patch.setattr(controller, "_run_direct_provider_reply", cancelled)
        assert not (await controller.submit_draft("question")).accepted
    question, failed_reply = _path(console)[:2]
    assert is_refused_echo(question)
    console.store.delete_message(failed_reply.id)
    result = await resend_turn(
        controller, question.id, resend_echo=_echo_resender(console)
    )
    assert result.accepted, result.visible_copy

    _save(console, ["question", REPLY])


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("position", "kept"),
    [
        (2, ["first", REPLY]),
        (3, ["first", REPLY, "second"]),
    ],
    ids=["question", "reply"],
)
async def test_a_temporary_fork_is_saved_after_a_copied_message_was_deleted(
    tmp_path, databases, position, kept
):
    """A fork holds the attempts of its copied turns as history."""
    console = _temporary(tmp_path, databases)
    store = console.store
    for draft in ("first", "second"):
        assert (await console.controller.submit_draft(draft)).accepted
    snapshot = store.stage_fork_snapshot(
        store.issue_fork_fence(_path(console)[-1].id),
        title="Fork",
        fork_session_id="fork",
        fork_conversation_id=None,
        destination_durable=False,
    )
    console.session_id = store.register_fork_snapshot(snapshot).id
    store.delete_message(_path(console)[position].id)

    _save(console, kept)
