"""Editing and rating a message in a temporary chat (TASK-75683).

A temporary chat stores nothing, so there is no write that could fail. With a real
database attached the store took "nothing written" for a refused write, and dropped
the change while the Console said "Edited message.".
"""

import threading

import pytest

from tldw_chatbook.Chat.chat_persistence_service import ChatPersistenceService
from tldw_chatbook.Chat.console_chat_models import ConsoleMessageRole
from tldw_chatbook.Chat.console_chat_store import ConsoleChatStore
from tldw_chatbook.DB.ChaChaNotes_DB import CharactersRAGDB
from tldw_chatbook.Provider_Contract.thinking_blocks import (
    DisplayableThinkingBlock,
    ThinkingEnvelope,
)

USER = ConsoleMessageRole.USER
ASSISTANT = ConsoleMessageRole.ASSISTANT


@pytest.fixture
def store(tmp_path):
    db = CharactersRAGDB(tmp_path / "edit.sqlite", "edit-test")
    yield ConsoleChatStore(persistence=ChatPersistenceService(db))
    db.close_connection()


def _chat(store, *, ephemeral=True):
    session = store.create_session(title="t", ephemeral=ephemeral)
    question, reply = (
        store.append_message(session.id, role=role, content=text, persist=True)
        for role, text in ((USER, "old question"), (ASSISTANT, "old reply"))
    )
    assert (reply.persisted_message_id is None) is ephemeral
    return session.id, question.id, reply.id


def _row(store, message_id):
    persisted_id = store.get_message(message_id).persisted_message_id
    assert persisted_id is not None
    return store.persistence.db.get_message_by_id(persisted_id)


def _during_save(store, change):
    """Run ``change`` where the save has read the rows and is writing them."""
    write = store.persistence.promote_console_conversation_bundle

    def writing(**kwargs):
        change()
        return write(**kwargs)

    store.persistence.promote_console_conversation_bundle = writing


@pytest.mark.parametrize("ephemeral", [True, False], ids=["temporary", "saved"])
def test_an_edited_reply_keeps_its_new_text(store, ephemeral):
    _session, question, reply = _chat(store, ephemeral=ephemeral)

    assert store.update_message_content(reply, "new reply").content == "new reply"

    assert store.get_message(reply).content == "new reply"
    assert store.get_message(question).content == "old question"


@pytest.mark.parametrize("ephemeral", [True, False], ids=["temporary", "saved"])
def test_an_edited_question_drops_the_replies_to_its_old_text(store, ephemeral):
    session_id, question, _reply = _chat(store, ephemeral=ephemeral)

    store.update_message_content(question, "new question")

    assert [m.content for m in store.messages_for_session(session_id)] == [
        "new question"
    ]


def test_an_edited_variant_keeps_its_new_text(store):
    _session, _question, reply = _chat(store)
    store.add_variant(reply, "second")

    store.update_message_content(reply, "second, edited")
    assert store.get_message(reply).content == "second, edited"

    assert store.select_variant(reply, 0).content == "old reply"
    assert store.select_variant(reply, 1).content == "second, edited"


def test_a_rating_is_kept(store):
    _session, _question, reply = _chat(store)

    assert store.set_message_feedback(reply, "up").feedback == "up"
    assert store.get_message(reply).feedback == "up"


def test_saving_the_chat_afterwards_keeps_the_changes(store):
    session_id, _question, reply = _chat(store)
    store.update_message_content(reply, "new reply")
    store.set_message_feedback(reply, "down")

    assert store.promote_ephemeral_session(session_id)

    row = _row(store, reply)
    assert (row["content"], row["feedback"]) == ("new reply", "down")


def test_a_saved_chat_whose_write_fails_keeps_its_old_state(store):
    """The refusal stays: the screen must not show what the database does not hold."""
    _session, _question, reply = _chat(store, ephemeral=False)
    store.persistence.update_message_content = lambda **_kwargs: False

    assert store.update_message_content(reply, "new reply").content == "old reply"
    assert store.set_message_feedback(reply, "up").feedback is None

    assert store.get_message(reply).content == "old reply"
    assert store.get_message(reply).feedback is None
    assert _row(store, reply)["content"] == "old reply"


def test_a_save_waits_for_an_edit_that_has_started(store):
    """The save must read the new text, not the text the edit is replacing."""
    session_id, _question, reply = _chat(store)
    update = store._update_message_content
    saves = []

    def editing(message_id, content):
        save = threading.Thread(
            target=store.promote_ephemeral_session, args=(session_id,)
        )
        save.start()
        saves.append(save)
        save.join(0.5)
        assert save.is_alive() and not store._ephemeral_promotion_reservations
        return update(message_id, content)

    store._update_message_content = editing
    store.update_message_content(reply, "new reply")
    saves[0].join(30)

    assert not saves[0].is_alive()
    assert _row(store, reply)["content"] == "new reply"


@pytest.mark.parametrize("change", ["edit", "rating", "thinking"])
def test_a_change_while_the_chat_is_being_saved_is_refused(store, change):
    """The save has read the rows by then; the change would miss the database."""
    session_id, _question, reply = _chat(store)
    block = DisplayableThinkingBlock(
        block_id="b1",
        round_ordinal=0,
        provider="llama_cpp",
        model="test-model",
        protocol="chat_completions",
        source_format="native_reasoning",
        status="complete",
        text="old thought",
    )
    store.replace_message_thinking(reply, ThinkingEnvelope((block,)))
    changes = {
        "edit": lambda text: store.update_message_content(reply, text),
        "rating": lambda _text: store.set_message_feedback(reply, "up"),
        "thinking": lambda text: store.update_message_thinking_block(reply, "b1", text),
    }
    refused = []

    def attempt():
        with pytest.raises(ValueError, match="being saved") as error:
            changes[change]("too early")
        refused.append(error)

    _during_save(store, attempt)
    assert store.promote_ephemeral_session(session_id)
    assert refused
    live = store.get_message(reply)
    assert (live.content, live.feedback) == ("old reply", None)
    assert live.thinking.blocks[0].text == "old thought"

    changes[change]("in time")
    row = _row(store, reply)
    assert {
        "edit": row["content"],
        "rating": row["feedback"],
        "thinking": row["thinking_blocks_json"] or "",
    }[change].count("up" if change == "rating" else "in time")


def test_editing_a_pending_echo_question_without_descendants_is_refused(store):
    """TASK-75683: a pending-echo message itself cannot be edited while held."""
    session = store.create_session(title="Temporary", ephemeral=True)
    question = store.append_message(
        session.id,
        role=USER,
        content="held question",
        awaits_acceptance=True,
    )
    with pytest.raises(ValueError, match="Wait for response to finish"):
        store.update_message_content(question.id, "changed while held")
    assert store.get_message(question.id).content == "held question"
