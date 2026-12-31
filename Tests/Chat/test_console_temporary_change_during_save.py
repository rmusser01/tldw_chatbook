"""Deleting messages and switching branches while a temporary chat is saved.

The save writes the rows it read at its start, on its own thread, while the
Console stays live. A delete made meanwhile was missing from the saved copy, so
the messages came back; a branch switch was lost the same way (TASK-76327).
"""

import asyncio
import threading
from contextlib import asynccontextmanager

import pytest

from Tests.Chat.test_console_temporary_save_after_delete import _temporary
from Tests.Chat.test_console_turn_resend import (
    ASSISTANT,
    REPLY,
    SYSTEM,
    USER,
    _path,
    _stopped_empty_turn,
)
from Tests.Chat.test_console_turn_resend import (
    databases as databases,  # noqa: PLC0414 - shared fixture
)
from tldw_chatbook.Chat import console_message_delete
from tldw_chatbook.Chat.chat_conversation_service import ChatConversationService
from tldw_chatbook.Chat.chat_persistence_service import ChatPersistenceService
from tldw_chatbook.Chat.console_chat_store import ConsoleChatStore
from tldw_chatbook.Chat.console_conversation_hydration import (
    console_messages_from_conversation_tree,
)
from tldw_chatbook.Chat.console_message_delete import (
    ConsoleDeleteUndoError,
    delete_subtree_off_loop,
    restore_subtree_off_loop,
)
from tldw_chatbook.Chat.console_turn_resend import resend_refused_echo, resend_turn
from tldw_chatbook.DB.ChaChaNotes_DB import CharactersRAGDB

pytestmark = [pytest.mark.bootstrap_profile, pytest.mark.asyncio]


@pytest.fixture
def store(tmp_path):
    db = CharactersRAGDB(tmp_path / "save.sqlite", "save-test")
    yield ConsoleChatStore(persistence=ChatPersistenceService(db))
    db.close_connection()


def _chat(store):
    """A temporary chat: a question with two replies, the second one in view."""
    session = store.create_session(title="t", ephemeral=True)
    question = store.append_message(session.id, role=USER, content="question")
    first = store.append_message(session.id, role=ASSISTANT, content="first")
    second = store.create_sibling(first.id, role=ASSISTANT, content="second")
    assert store.active_leaf(session.id) == second.id
    return session.id, question.id, first.id, second.id


@asynccontextmanager
async def _saving(store, session_id):
    """Run the body where the save has read the rows and is writing them."""
    write = store.persistence.promote_console_conversation_bundle
    reading_done, go_on = threading.Event(), threading.Event()

    def writing(**kwargs):
        reading_done.set()
        assert go_on.wait(30)
        return write(**kwargs)

    store.persistence.promote_console_conversation_bundle = writing
    save = asyncio.create_task(
        asyncio.to_thread(store.promote_ephemeral_session, session_id)
    )
    try:
        assert await asyncio.to_thread(reading_done.wait, 30)
        yield
    finally:
        go_on.set()
        assert await save
        store.persistence.promote_console_conversation_bundle = write


def _assert_saved_as_shown(store, session_id):
    """The database holds the rows of the open chat, and the branch in view.

    A refusal's own System row is on screen only, in every chat.
    """
    db = store.persistence.db
    conversation_id = store._sessions[session_id].persisted_conversation_id
    with db.transaction() as conn:
        rows = conn.execute(
            "SELECT id FROM messages WHERE conversation_id = ? AND deleted = 0",
            (conversation_id,),
        ).fetchall()
    nodes = store._nodes_by_session[session_id]
    assert {row["id"] for row in rows} == {
        node.persisted_message_id
        for node in nodes.values()
        if node.role is not SYSTEM or node.persisted_message_id
    }
    leaf = store.local_command_anchor_leaf(session_id)
    assert db.get_conversation_active_cursor(conversation_id) == (
        nodes[leaf].persisted_message_id if leaf else None,
        None,
    )


def _reopened(db, conversation_id):
    """Read the saved chat into a new store, as a restart does."""
    tree = ChatConversationService(db).get_conversation_tree(
        conversation_id, depth_cap=100, root_limit=100
    )
    leaf, before = db.get_conversation_active_cursor(conversation_id)
    store = ConsoleChatStore(persistence=ChatPersistenceService(db))
    store.restore_persisted_session(
        title="t",
        workspace_id=None,
        persisted_conversation_id=conversation_id,
        all_nodes=console_messages_from_conversation_tree(tree, db=db),
        active_leaf_persisted_id=leaf,
        active_leaf_before_persisted_id=before,
    )
    return store


async def test_a_delete_while_the_chat_is_being_saved_is_refused(store):
    session_id, _question, first, second = _chat(store)

    async with _saving(store, session_id):
        with pytest.raises(ValueError, match="being saved"):
            await delete_subtree_off_loop(store, second)

    assert set(store._nodes_by_session[session_id]) >= {first, second}
    _assert_saved_as_shown(store, session_id)
    await delete_subtree_off_loop(store, second)
    _assert_saved_as_shown(store, session_id)


async def test_a_save_waits_for_a_delete_that_has_started(store, monkeypatch):
    session_id, _question, _first, second = _chat(store)
    write = console_message_delete._write_undoable_subtree
    saves = []

    def deleting(*args):
        save = threading.Thread(
            target=store.promote_ephemeral_session, args=(session_id,)
        )
        save.start()
        saves.append(save)
        save.join(0.5)
        return write(*args)

    monkeypatch.setattr(console_message_delete, "_write_undoable_subtree", deleting)
    await delete_subtree_off_loop(store, second)
    await asyncio.to_thread(saves[0].join, 30)

    assert second not in store._nodes_by_session[session_id]
    _assert_saved_as_shown(store, session_id)


async def test_an_undo_while_the_chat_is_being_saved_can_be_tried_again(store):
    session_id, _question, _first, second = _chat(store)
    deleted, _held = await delete_subtree_off_loop(store, second)

    async with _saving(store, session_id):
        with pytest.raises(ConsoleDeleteUndoError, match="being saved") as refused:
            await restore_subtree_off_loop(store, deleted)
        assert refused.value.retryable

    _assert_saved_as_shown(store, session_id)


async def test_a_save_waits_for_an_undo_that_has_started(store, monkeypatch):
    session_id, _question, _first, second = _chat(store)
    deleted, _held = await delete_subtree_off_loop(store, second)
    reinsert = console_message_delete._reinsert
    saves = []

    def restoring(*args):
        save = threading.Thread(
            target=store.promote_ephemeral_session, args=(session_id,)
        )
        save.start()
        saves.append(save)
        save.join(0.5)
        return reinsert(*args)

    monkeypatch.setattr(console_message_delete, "_reinsert", restoring)
    await restore_subtree_off_loop(store, deleted)
    await asyncio.to_thread(saves[0].join, 30)

    assert second in store._nodes_by_session[session_id]
    _assert_saved_as_shown(store, session_id)


async def test_an_undo_after_the_save_does_not_show_unsaved_messages(store):
    session_id, _question, _first, second = _chat(store)
    deleted, _held = await delete_subtree_off_loop(store, second)
    assert store.promote_ephemeral_session(session_id)

    with pytest.raises(ConsoleDeleteUndoError, match="saved without") as refused:
        await restore_subtree_off_loop(store, deleted)

    assert not refused.value.retryable
    _assert_saved_as_shown(store, session_id)


async def test_a_branch_switch_while_the_chat_is_being_saved_is_kept(store):
    session_id, _question, first, _second = _chat(store)

    async with _saving(store, session_id):
        store.set_active_leaf(session_id, first)

    assert store.active_leaf(session_id) == first
    _assert_saved_as_shown(store, session_id)


@pytest.mark.parametrize("when", ["before", "during"])
async def test_a_rewind_to_the_first_prompt_is_saved(store, when):
    """That position has no message in view: the save must name the prompt."""
    session_id, question, _first, _second = _chat(store)
    if when == "before":
        assert store.set_active_path_before(session_id, question)
    async with _saving(store, session_id):
        if when == "during":
            assert store.set_active_path_before(session_id, question)

    db = store.persistence.db
    conversation_id = store._sessions[session_id].persisted_conversation_id
    assert store.active_leaf(session_id) is None
    assert db.get_conversation_active_cursor(conversation_id) == (
        None,
        store.get_message(question).persisted_message_id,
    )
    reopened = _reopened(db, conversation_id)
    assert reopened.messages_for_session(reopened.active_session_id) == []
    assert reopened._sessions[reopened.active_session_id].draft == "question"


async def test_a_reply_added_during_the_save_does_not_move_the_saved_position(store):
    """It is not in the save; the reply it was to replace is, and stays in view."""
    session_id, _question, _first, second = _chat(store)

    async with _saving(store, session_id):
        added = store.create_sibling(second, role=ASSISTANT, content="third")
        assert store.active_leaf(session_id) == added.id

    conversation_id = store._sessions[session_id].persisted_conversation_id
    assert store.persistence.db.get_conversation_active_cursor(conversation_id) == (
        store.get_message(second).persisted_message_id,
        None,
    )


async def test_a_save_that_ends_during_a_branch_switch_stores_it(store):
    """The switch looks for the saved chat, then moves: the save must not fit between."""
    session_id, _question, first, _second = _chat(store)
    apply = store._apply_active_leaf
    saves = []

    def switching(*args):
        save = threading.Thread(
            target=store.promote_ephemeral_session, args=(session_id,)
        )
        save.start()
        saves.append(save)
        save.join(0.5)
        return apply(*args)

    store._apply_active_leaf = switching
    store.set_active_leaf(session_id, first)
    await asyncio.to_thread(saves[0].join, 30)

    _assert_saved_as_shown(store, session_id)


async def test_a_resend_while_the_chat_is_being_saved_is_refused(tmp_path, databases):
    """Resend first deletes the stopped turn's empty reply."""
    console = _temporary(tmp_path, databases)
    await _stopped_empty_turn(console)
    question = _path(console)[0].id

    async with _saving(console.store, console.session_id):
        result = await resend_turn(console.controller, question)
        assert not result.accepted
        assert "being saved" in result.visible_copy

    _assert_saved_as_shown(console.store, console.session_id)


async def test_a_resend_of_a_refused_question_is_refused_too(store):
    session_id, question, _first, _second = _chat(store)

    async with _saving(store, session_id):
        refusal = await resend_refused_echo(
            store.get_message(question),
            store=store,
            runtime=None,
            composer=None,
            dispatch=None,
        )
        assert "being saved" in refusal

    _assert_saved_as_shown(store, session_id)


@pytest.mark.parametrize("position", [0, 1, 2])
async def test_a_delete_above_a_running_reply_is_refused(tmp_path, databases, position):
    """A saved chat refuses it through its dispatch checkpoint."""
    console = _temporary(tmp_path, databases)
    assert (await console.controller.submit_draft("first")).accepted
    console.gateway.mode = "hang"
    sending = asyncio.create_task(console.controller.submit_draft("second"))
    await asyncio.wait_for(console.gateway.started.wait(), 10)

    try:
        with pytest.raises(ValueError, match="Wait for response to finish"):
            await delete_subtree_off_loop(console.store, _path(console)[position].id)
    finally:
        console.gateway.mode = "ok"
        console.gateway.release.set()
        result = await asyncio.wait_for(sending, 10)

    assert result.accepted
    assert [row.content for row in _path(console)] == ["first", REPLY, "second", REPLY]
    assert console.store.promote_ephemeral_session(console.session_id)
    _assert_saved_as_shown(console.store, console.session_id)
