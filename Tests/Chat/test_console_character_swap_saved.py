"""TASK-64631: a character swapped into a saved chat is still there on reopening.

The swap saved the new character's prompt but not which character it was, so the
reopened chat filled the new character's template in with the old one's name.
"""

from __future__ import annotations

from dataclasses import replace
from types import SimpleNamespace

import pytest

from Tests.Chat.test_console_character_name_saved import (
    _UNSAVABLE,
    _character_chat,
    _controller,
)
from Tests.Chat.test_console_persona_template_saved import (
    _SETTINGS,
    _persona_chat,
    _reopen,
)
from tldw_chatbook.UI.Console_Modules.session import (
    CharacterSessionPromptSeed,
    ConsoleSessionController,
)

pytestmark = pytest.mark.bootstrap_profile


def _swap(db, store, session, name: str = "Mandrake", greeting: str = ""):
    """Swap as the character picker does; return the result, warnings and id."""
    card_id = db.add_character_card({"name": name})
    warnings: list[str] = []
    controller = ConsoleSessionController.__new__(ConsoleSessionController)
    controller.app_instance = SimpleNamespace(
        notify=lambda message, **_kwargs: warnings.append(message)
    )
    controller._manual_reaction_overrides = {}
    store.switch_session(session.id)
    seed = CharacterSessionPromptSeed(
        name=name,
        system_template="Serve {{user}} as {{char}}.",
        system_prompt=f"Serve Rowan as {name}.",
        greeting_template=greeting,
        greeting=greeting,
    )
    swapped = controller._swap_console_session_character(
        store, card_id, seed, global_default="Rowan"
    )
    return swapped, warnings, card_id


def _start_chat(db, store, kind: str):
    if kind == "character":
        return _character_chat(db, store)
    if kind == "persona":
        session = _persona_chat(store)
        # As a workspace's default persona does, in both places.
        session.persona_memory_mode = "read_only"
        session.settings = replace(session.settings, persona_memory_mode="read_only")
        return session
    return store.create_session(title="Plain chat", settings=_SETTINGS)


async def _send(controller, session) -> None:
    result = await controller.submit_draft("hello", session_id=session.id)
    assert result.accepted is True, result


async def _assert_character_is_saved(db, session, card_id: int, name: str) -> None:
    row = db.get_conversation_by_id(session.persisted_conversation_id)
    assert (row["assistant_kind"], row["assistant_id"], row["character_id"]) == (
        "character",
        str(card_id),
        card_id,
    )
    assert row["persona_memory_mode"] is None
    assert row["system_prompt"] == f"Serve Rowan as {name}."

    store, reopened = await _reopen(db, session.persisted_conversation_id)
    assert reopened.local_character_id() == card_id
    # refresh_resumed_session looks the name up by that id.
    reopened.character_name = db.get_character_card_by_id(card_id)["name"]
    assert store.refresh_session_roleplay_projections(
        reopened.id, global_default="Sage"
    )
    _store, again = await _reopen(db, session.persisted_conversation_id)
    assert again.settings.system_prompt == f"Serve Sage as {name}."


@pytest.mark.asyncio
@pytest.mark.parametrize("kind", ["character", "persona", "generic"])
async def test_a_swap_in_a_saved_chat_is_there_after_reopening(tmp_path, kind) -> None:
    db, store, controller, _gateway = _controller(tmp_path)
    chat = _start_chat(db, store, kind)
    await _send(controller, chat)

    swapped, warnings, card_id = _swap(db, store, chat)

    assert (swapped, warnings) == (True, [])
    assert chat.settings.character_label == "Mandrake"
    assert chat.settings.persona_memory_mode is None
    await _assert_character_is_saved(db, chat, card_id, "Mandrake")


@pytest.mark.asyncio
async def test_an_older_save_does_not_undo_a_swap_to_a_namesake(tmp_path) -> None:
    """A new character took the old one's name and prompt; only its id differs."""
    db, store, controller, _gateway = _controller(tmp_path)
    chat = _start_chat(db, store, "character")
    await _send(controller, chat)
    _swap(db, store, chat, "Mandrake")
    db.update_character_card(chat.character_id, {"name": "Old"}, expected_version=1)
    before = chat.identity_revision

    swapped, _warnings, card_id = _swap(db, store, chat, "Mandrake")

    assert swapped is True
    assert chat.identity_revision > before  # an older save is then dropped
    row = db.get_conversation_by_id(chat.persisted_conversation_id)
    assert row["character_id"] == card_id


@pytest.mark.asyncio
@pytest.mark.parametrize("name", _UNSAVABLE)
async def test_a_swap_to_an_unusual_character_name_is_saved(tmp_path, name) -> None:
    db, store, controller, _gateway = _controller(tmp_path)
    chat = _start_chat(db, store, "character")
    await _send(controller, chat)

    swapped, warnings, card_id = _swap(db, store, chat, name)

    assert (swapped, warnings) == (True, [])
    await _assert_character_is_saved(db, chat, card_id, name)


@pytest.mark.asyncio
@pytest.mark.parametrize("greeting", ["", "Good evening."])
@pytest.mark.parametrize("kind", ["character", "persona", "generic"])
async def test_a_swap_in_an_unsent_chat_is_saved(tmp_path, kind, greeting) -> None:
    db, store, controller, _gateway = _controller(tmp_path)
    chat = _start_chat(db, store, kind)

    swapped, warnings, card_id = _swap(db, store, chat, greeting=greeting)

    assert (swapped, warnings) == (True, [])
    await _send(controller, chat)
    await _assert_character_is_saved(db, chat, card_id, "Mandrake")


@pytest.mark.asyncio
async def test_a_swap_that_cannot_be_saved_leaves_the_saved_chat_alone(
    tmp_path, monkeypatch
) -> None:
    """The chat then stays on the old character until a later save works."""
    db, store, controller, _gateway = _controller(tmp_path)
    chat = _start_chat(db, store, "character")
    await _send(controller, chat)
    before = db.get_conversation_by_id(chat.persisted_conversation_id)
    update = db.update_conversation

    def refuse_metadata(conversation_id, update_data, expected_version):
        if "metadata" in update_data:
            raise RuntimeError("disk is full")
        return update(conversation_id, update_data, expected_version)

    with monkeypatch.context() as patched:
        patched.setattr(db, "update_conversation", refuse_metadata)
        swapped, warnings, card_id = _swap(db, store, chat)

    assert swapped is False
    assert warnings == [
        "Character changed for this session, but the change could not be saved."
    ]
    assert db.get_conversation_by_id(chat.persisted_conversation_id) == before

    store.set_session_user_display_name_override(
        chat.id, "Wren", global_default="Rowan"
    )
    row = db.get_conversation_by_id(chat.persisted_conversation_id)
    assert row["character_id"] == card_id
    _store, reopened = await _reopen(db, chat.persisted_conversation_id)
    assert reopened.character_name == "Mandrake"
    assert reopened.character_system_template == "Serve {{user}} as {{char}}."
    assert reopened.settings.system_prompt == "Serve Wren as Mandrake."
