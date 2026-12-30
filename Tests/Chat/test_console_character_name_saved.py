"""TASK-64511: a new global display name is saved in a character chat's prompt.

The write is refused when the saved roleplay context differs from the live one.
The first send and a fork left the character's name out of the saved context, so
they always differed. A character with a greeting was spared: the greeting saves
the chat, name included, before the first send.
"""

from __future__ import annotations

import json

import pytest

from Tests.Chat.test_console_fork_fresh_lineage import _controller
from Tests.Chat.test_console_persona_template_saved import (
    _SETTINGS,
    _reopen,
    _saved_fork,
)
from tldw_chatbook.Chat.console_chat_models import ConsoleMessageRole
from tldw_chatbook.Chat.console_chat_store import ConsoleChatSession, ConsoleChatStore

pytestmark = pytest.mark.bootstrap_profile

#: Names the saved context cannot hold; the chat must work without them.
_UNSAVABLE = ("Al  raune", "A" * 181)


def _character_chat(
    db,
    store: ConsoleChatStore,
    name: str = "Alraune",
    *,
    template: str = "Guide {{user}} as {{char}}.",
    ephemeral: bool = False,
) -> ConsoleChatSession:
    card_id = db.add_character_card({"name": name})
    session = store.create_session(
        title="Chat with a character",
        settings=_SETTINGS,
        assistant_kind="character",
        assistant_id=str(card_id),
        character_id=card_id,
        character_name=name,
        ephemeral=ephemeral,
    )
    store.seed_character_roleplay(
        session.id,
        system_template=template,
        greeting_template="",
        global_default="Rowan",
    )
    return session


async def _sent_chat(tmp_path, name: str = "Alraune"):
    db, store, controller, _gateway = _controller(tmp_path)
    session = _character_chat(db, store, name)
    result = await controller.submit_draft("hello", session_id=session.id)
    assert result.accepted is True, result
    return db, store, session


async def _assert_new_global_name_is_saved(db, store, session, name: str) -> None:
    assert store.refresh_session_roleplay_projections(session.id, global_default="Sage")

    _store, reopened = await _reopen(db, session.persisted_conversation_id)
    assert reopened.settings.system_prompt == f"Guide Sage as {name}."


@pytest.mark.asyncio
@pytest.mark.parametrize("forked", [False, True])
async def test_a_character_chat_saves_the_name(tmp_path, forked) -> None:
    db, store, chat = await _sent_chat(tmp_path)
    if forked:
        chat = _saved_fork(db, store, chat)

    _store, reopened = await _reopen(db, chat.persisted_conversation_id)
    assert reopened.character_name == "Alraune"
    await _assert_new_global_name_is_saved(db, store, chat, "Alraune")


def _change_saved_context(db, chat: ConsoleChatSession, **changes) -> None:
    row = db.get_conversation_by_id(chat.persisted_conversation_id)
    metadata = json.loads(row["metadata"])
    metadata["console_roleplay_context"].update(changes)
    for key in [key for key, value in changes.items() if value is None]:
        del metadata["console_roleplay_context"][key]
    db.update_conversation(
        row["id"], {"metadata": json.dumps(metadata)}, expected_version=row["version"]
    )


@pytest.mark.asyncio
async def test_a_chat_saved_without_the_character_name_takes_a_new_name(
    tmp_path,
) -> None:
    """Chats from before the fix lack the name; reopening looks it up again."""
    db, _store, chat = await _sent_chat(tmp_path)
    _change_saved_context(db, chat, character_name_snapshot=None)
    store, reopened = await _reopen(db, chat.persisted_conversation_id)
    assert reopened.character_name is None
    reopened.character_name = "Alraune"  # as refresh_resumed_session does

    await _assert_new_global_name_is_saved(db, store, reopened, "Alraune")


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "changes",
    [
        {"character_name_snapshot": "Mandrake"},
        {"character_system_template": "Serve {{user}} as {{char}}."},
        {"user_name_override": "Robin"},
    ],
)
async def test_a_chat_that_changed_elsewhere_keeps_its_saved_prompt(
    tmp_path, changes
) -> None:
    db, store, chat = await _sent_chat(tmp_path)
    _change_saved_context(db, chat, **changes)

    assert not store.refresh_session_roleplay_projections(
        chat.id, global_default="Sage"
    )

    row = db.get_conversation_by_id(chat.persisted_conversation_id)
    assert row["system_prompt"] == "Guide Rowan as Alraune."


@pytest.mark.asyncio
async def test_a_character_without_a_prompt_saves_its_name(tmp_path) -> None:
    db, store, controller, _gateway = _controller(tmp_path)
    chat = _character_chat(db, store, template="")
    result = await controller.submit_draft("hello", session_id=chat.id)
    assert result.accepted is True, result

    _store, reopened = await _reopen(db, chat.persisted_conversation_id)
    assert reopened.character_name == "Alraune"


@pytest.mark.asyncio
@pytest.mark.parametrize("name", _UNSAVABLE)
async def test_an_unusual_character_name_refuses_no_send_or_fork(
    tmp_path, name
) -> None:
    db, store, chat = await _sent_chat(tmp_path, name)
    fork = _saved_fork(db, store, chat)

    await _assert_new_global_name_is_saved(db, store, chat, name)
    await _assert_new_global_name_is_saved(db, store, fork, name)


@pytest.mark.asyncio
@pytest.mark.parametrize("name", _UNSAVABLE)
async def test_an_unusual_character_name_does_not_stop_a_save(tmp_path, name) -> None:
    db, store, _controller_, _gateway = _controller(tmp_path)
    chat = _character_chat(db, store, name, ephemeral=True)
    store.append_message(chat.id, role=ConsoleMessageRole.USER, content="hello")

    assert store.promote_ephemeral_session(chat.id)

    await _assert_new_global_name_is_saved(db, store, chat, name)
