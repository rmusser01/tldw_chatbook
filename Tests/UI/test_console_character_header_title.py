"""TASK-33792: the rail's Character header names only the current character.

``ConsoleLeftRail._character_context_title`` fell back to the first loaded
group when no group was current. Once any saved character chat existed, a
generic chat and a persona Chat now both titled the section
"Character · <that character> · N chats", directly above the body's own
"No current character" line. The 2026-10-01 Roleplay review captured it as
"Character · Dungeon Ma…" under a status strip reading
"Persona: Cozy Storyteller" (finding RP-084).

This drives the real Console over a real file-backed ChaChaNotes database that
holds one saved chat with one character. It reads the painted header in the
generic session the Console opens with, after a character Chat now (the header
still names that character and its chat count), and after a persona Chat now.
Both Chat nows go through the production handoff consumer; only the profile
lookup behind it is a stand-in.
"""

from __future__ import annotations

import asyncio
import contextlib
import time
from pathlib import Path

import pytest
from textual.widgets import Static

from Tests.UI.app_factory import _build_test_app
from Tests.UI.test_console_character_avatar import _set_chat_images_setting
from Tests.UI.test_console_native_chat_flow import _configure_native_ready_console
from Tests.UI.test_destination_shells import _wait_for_selector
from Tests.UI.test_product_maturity_gate1_core_loop_screen_adaptation import (
    ConsoleHarness,
)
from tldw_chatbook.Chat.chat_handoff_models import ChatHandoffPayload
from tldw_chatbook.DB.ChaChaNotes_DB import CharactersRAGDB
from tldw_chatbook.UI.Console_Modules.character_context import (
    ConsoleCharacterOperationPhase,
)
from tldw_chatbook.UI.Navigation.pending_handoff_store import HandoffChannel

pytestmark = [pytest.mark.asyncio, pytest.mark.bootstrap_profile]

_CHARACTER = "Dungeon Master"
_PERSONA = "Cozy Storyteller"
_PERSONA_ID = "local-persona-cozy"
_TITLE = "#console-rail-section-title-character"


class _ProfileLookup:
    """The Chat-now profile seam: the real card from the database, one persona."""

    def __init__(self, database: CharactersRAGDB) -> None:
        self._database = database

    async def get_character(self, character_id, mode: str = "local"):
        assert mode == "local"
        return self._database.get_character_card_by_id(int(character_id))

    async def get_persona_profile(self, persona_id, mode: str = "local"):
        assert mode == "local"
        return {
            "id": persona_id,
            "name": _PERSONA,
            "system_prompt": "Tell {{user}} a bedtime story.",
        }


def _handoff(kind: str, record_id: str, name: str) -> ChatHandoffPayload:
    """The payload Roleplay's Chat now stages for a local card."""
    return ChatHandoffPayload(
        source="personas",
        item_type=f"{kind}-card",
        title=name,
        body=f"{kind.title()} summary",
        runtime_backend="local",
        source_owner="local",
        source_selector_state="local",
        metadata={
            "intent": "start_chat",
            "selected_kind": kind,
            "selected_record_id": record_id,
            "selected_name": name,
            "selected_target_id": f"local:{kind}:{record_id}",
            "backend": "local",
        },
    )


@pytest.fixture
def character_chat_database(tmp_path: Path):
    """One character card with one saved local chat, closed after the host."""
    database = CharactersRAGDB(
        tmp_path / "task33792.sqlite", client_id="task33792-header"
    )
    try:
        character_id = database.add_character_card({"name": _CHARACTER})
        assert character_id is not None
        authority = database.get_local_authority_id()
        assert (
            database.add_conversation(
                {
                    "id": "task33792-saved-chat",
                    "character_id": character_id,
                    "assistant_kind": "character",
                    "assistant_id": str(character_id),
                    "assistant_authority_id": authority,
                    "title": "The goblin ambush",
                }
            )
            == "task33792-saved-chat"
        )
        yield database, character_id
    finally:
        database.close()


class _Publications:
    """Wake the test on each Character snapshot the controller hands the screen.

    Wraps the screen callback, not ``_publish`` (the stock Character route
    checks its own methods by identity). The read runs off the event loop, so
    the test awaits this instead of polling with ``pilot.pause()``
    (lessons-testing-evidence, TASK-36530).
    """

    def __init__(self, monkeypatch: pytest.MonkeyPatch, controller) -> None:
        self.controller = controller
        self.changed = asyncio.Event()
        forward = controller._state_changed

        def observe(state) -> None:
            forward(state)
            self.changed.set()

        monkeypatch.setattr(controller, "_state_changed", observe)

    async def settled_header(self, screen, *, current_character_id) -> str:
        """Wait (bounded) for a loaded read of this scope; return the painted title.

        The controller publishes and re-titles the rail in one synchronous
        call, so the title is current once the read is. The verdict is the
        caller's assertion on the returned text.
        """
        controller = self.controller

        def loaded() -> bool:
            state = controller.state
            scope = state.scope_fingerprint
            return (
                state.phase is ConsoleCharacterOperationPhase.IDLE
                and not state.loading
                and not state.error
                and bool(state.groups)
                and scope is not None
                and scope.current_character_id == current_character_id
            )

        deadline = time.monotonic() + 15.0
        while not loaded() and (remaining := deadline - time.monotonic()) > 0:
            self.changed.clear()
            with contextlib.suppress(TimeoutError):
                await asyncio.wait_for(self.changed.wait(), remaining)
        state = controller.state
        assert loaded(), (
            f"no loaded Character read for current character "
            f"{current_character_id!r}: phase={state.phase.value} "
            f"loading={state.loading} error={state.error!r} "
            f"groups={[group.character_label for group in state.groups]} "
            f"scope={state.scope_fingerprint}"
        )
        return str(screen.query_one(_TITLE, Static).content)


async def test_character_header_names_only_the_current_character(
    character_chat_database, monkeypatch
) -> None:
    database, character_id = character_chat_database
    app = _build_test_app()
    app.chachanotes_db = database
    app.character_persona_scope_service = _ProfileLookup(database)
    _configure_native_ready_console(app)
    _set_chat_images_setting(app, "show_character_avatar", False)

    host = ConsoleHarness(app)
    async with host.run_test(size=(160, 45)) as pilot:
        screen = host.screen_stack[-1]
        await _wait_for_selector(screen, pilot, "#console-native-composer")
        publications = _Publications(monkeypatch, screen._character_context)

        # Generic session: the saved chat's character is listed, not current.
        title = await publications.settled_header(screen, current_character_id=None)
        assert [
            group.character_label for group in screen._character_context.state.groups
        ] == [_CHARACTER], "precondition: the saved character chat is listed"
        assert _CHARACTER not in title, f"generic chat header names {title!r}"
        assert title == "Character · none"

        # Character Chat now: the header still names it and its chat count.
        app.pending_handoffs.stage(
            HandoffChannel.CHAT, _handoff("character", str(character_id), _CHARACTER)
        )
        await screen._consume_pending_chat_handoff()
        title = await publications.settled_header(
            screen, current_character_id=character_id
        )
        current = next(
            group
            for group in screen._character_context.state.groups
            if group.is_current
        )
        assert current.character_label == _CHARACTER
        assert current.total >= 1
        assert title == f"Character · {_CHARACTER} · {current.total} chats"

        # Persona Chat now: no character is current, so none is named.
        app.pending_handoffs.stage(
            HandoffChannel.CHAT, _handoff("persona", _PERSONA_ID, _PERSONA)
        )
        await screen._consume_pending_chat_handoff()
        active = screen._session._active_native_console_session()
        assert active is not None and active.assistant_kind == "persona", (
            "precondition: the persona Chat now bound a persona session"
        )
        assert active.assistant_name == _PERSONA
        title = await publications.settled_header(screen, current_character_id=None)
        assert _CHARACTER not in title, f"persona chat header names {title!r}"
        assert title == "Character · none"
