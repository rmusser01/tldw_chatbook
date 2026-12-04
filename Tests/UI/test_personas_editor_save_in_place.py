"""Roleplay P3b Task 1: save-in-place + dirty re-arm.

After Save, both editors now stay open (instead of flipping to the read-only
card) with dirty-tracking re-armed against the just-persisted record. Two
layers of coverage:

- Widget-level: ``mark_saved`` re-baselines the dirty snapshot from the
  CURRENT form (already showing the saved values) without repopulating it,
  and adopts the saved record's ``version`` for the next round trip.
- Screen-level: the character finisher (``_after_character_save``) re-reads
  the just-persisted record over a REAL ``CharactersRAGDB`` before deciding
  whether to stay in the editor, so the test proves the optimistic-lock
  ``version`` genuinely comes from the DB, not a stub.

Mirrors ``Tests/UI/test_personas_character_widgets.py`` /
``test_persona_profile_widgets.py`` for the bare-widget harness, and
``Tests/UI/test_personas_character_world_books_screen.py`` /
``test_personas_dictionaries.py`` for the real-DB screen harness
(``PersonasTestApp`` + routing ``PersonasScreen._character_db``
at a real db - the same seam ``create_character``/``update_character``/
``fetch_character_by_id``/the library-paging loader all read from).
"""

import json

import pytest
from textual.app import App, ComposeResult

# Harness apps load the consolidated widget CSS the real app loads
# (TASK-15450); without it the widgets under test mount unstyled.
from Tests.UI.consolidated_css import ConsolidatedCSSApp
from textual.widgets import Input, Select, Switch, TextArea

import tldw_chatbook.UI.CCP_Modules.ccp_character_handler as character_handler_module
from tldw_chatbook.Character_Chat.character_persona_scope_service import (
    CharacterPersonaScopeService,
)
from tldw_chatbook.Character_Chat.local_character_persona_service import (
    LocalCharacterPersonaService,
)
from tldw_chatbook.DB.ChaChaNotes_DB import CharactersRAGDB
from tldw_chatbook.Widgets.Persona_Widgets.personas_character_editor_widget import (
    PersonasCharacterEditorWidget,
)
from tldw_chatbook.Widgets.Persona_Widgets.persona_profile_editor_widget import (
    PersonaProfileEditorWidget,
)
from tldw_chatbook.Widgets.Persona_Widgets.personas_pane_messages import (
    EditorContentChanged,
)

from Tests.UI.test_personas_dictionaries import PersonasTestApp, patch_character_paging
from Tests.UI.roleplay_frame_harness import start_new

# bootstrap_profile: the screen-level tests mount PersonasScreen, whose
# AppFooterStatus reads config in compose (get_cli_setting). Under the per-test
# config redirect that read fails closed with RecoveryRequired
# ("raw_source_selection_changed"). Those four tests fail that way on dev too
# when run plain, but dev runs this file in no lane; it went red in the UI
# fast lane once Roleplay B3 (TASK-33910.5, R16) put it in the census. Same
# marker as the mounted Roleplay files (test_roleplay_item_list_keys_app.py).
pytestmark = [pytest.mark.bootstrap_profile, pytest.mark.asyncio]


# ===================================================================
# Widget-level: mark_saved re-arms dirty tracking without repopulating.
# ===================================================================


class _CharHost(ConsolidatedCSSApp):
    def __init__(self):
        super().__init__()
        self.dirty = 0

    def compose(self) -> ComposeResult:
        yield PersonasCharacterEditorWidget()

    def on_editor_content_changed(self, message: EditorContentChanged) -> None:
        self.dirty += 1


class _PersonaHost(ConsolidatedCSSApp):
    def __init__(self):
        super().__init__()
        self.dirty = 0

    def compose(self) -> ComposeResult:
        yield PersonaProfileEditorWidget()

    def on_editor_content_changed(self, message: EditorContentChanged) -> None:
        self.dirty += 1


async def test_character_mark_saved_rearms_dirty():
    app = _CharHost()
    async with app.run_test() as pilot:
        ed = app.query_one(PersonasCharacterEditorWidget)
        ed.load_character({"id": 5, "name": "A", "version": 1})
        await pilot.pause()
        ed.query_one("#personas-char-editor-name", Input).value = "A2"  # first edit
        await pilot.pause()
        assert app.dirty == 1

        # Simulate a save landing: new version, re-arm. mark_saved must NOT
        # repopulate the form - the user's saved edit ("A2") stays on screen.
        ed.mark_saved({"id": 5, "name": "A2", "version": 2})
        await pilot.pause()
        assert ed._dirty_posted is False
        assert ed.query_one("#personas-char-editor-name", Input).value == "A2"

        ed.query_one("#personas-char-editor-name", Input).value = "A3"  # second edit
        await pilot.pause()
        assert app.dirty == 2  # re-armed -> re-posted
        assert ed.get_character_data()["version"] == 2  # new optimistic-lock version


async def test_persona_mark_saved_rearms_dirty():
    app = _PersonaHost()
    async with app.run_test() as pilot:
        ed = app.query_one(PersonaProfileEditorWidget)
        ed.load_persona({"id": "p1", "name": "B", "version": 1})
        await pilot.pause()
        ed.query_one("#personas-editor-name", Input).value = "B2"  # first edit
        await pilot.pause()
        assert app.dirty == 1

        ed.mark_saved({"id": "p1", "name": "B", "version": 2})
        await pilot.pause()
        assert ed._dirty_posted is False
        assert ed.query_one("#personas-editor-name", Input).value == "B2"

        ed.query_one("#personas-editor-name", Input).value = "B3"  # second edit
        await pilot.pause()
        assert app.dirty == 2  # re-armed -> re-posted
        assert ed.collect()["version"] == 2  # new optimistic-lock version


# ===================================================================
# Screen-level: character Save stays in the editor, carrying the fresh
# optimistic-lock version from a REAL CharactersRAGDB.
# ===================================================================


@pytest.fixture
def real_char_db(tmp_path):
    db = CharactersRAGDB(tmp_path / "personas_save_in_place.db", "test-client")
    yield db
    db.close_connection()


@pytest.fixture
def route_character_db(monkeypatch, real_char_db):
    """Route character CRUD + library paging (all read via
    ``PersonasScreen._character_db``) at a real DB, so a
    round-tripped Save carries the DB's genuine incremented ``version``."""
    monkeypatch.setattr(
        "tldw_chatbook.UI.Screens.personas_screen.PersonasScreen._character_db", lambda _self: real_char_db
    )
    return real_char_db


async def _mounted(pilot):
    await pilot.pause()
    return pilot.app.screen


class TestCharacterSaveInPlace:
    async def test_create_save_stays_in_editor_and_rearms_dirty(
        self, mock_app_instance, route_character_db
    ):
        app = PersonasTestApp(mock_app_instance)
        async with app.run_test(size=(160, 50)) as pilot:
            screen = await _mounted(pilot)
            await start_new(pilot, via="ctrl+n")
            await pilot.pause()
            assert screen._edit_mode == "create"

            screen.query_one("#personas-char-editor-name", Input).value = "New Hero"
            await pilot.pause()
            await pilot.press("ctrl+s")
            await pilot.pause()
            await pilot.app.workers.wait_for_complete()
            await pilot.pause()

            # (a) the editor center is still displayed - NOT the card.
            assert screen.query_one("#ccp-character-editor-view").display is True
            assert screen.query_one("#ccp-character-card-view").display is False
            # (b) the just-completed save clears the unsaved flag.
            assert screen.state.has_unsaved_changes is False
            # (c) create -> edit (a real row now backs the open session).
            assert screen._edit_mode == "edit"
            # The persisted row carries a real, DB-assigned optimistic-lock
            # version (proves the round trip hit the real db, not a stub).
            saved_id = screen.state.selected_entity_id
            assert saved_id is not None
            record = route_character_db.get_character_card_by_id(int(saved_id))
            assert record is not None
            assert record["version"] == 1

            # (d) a further field edit re-flags has_unsaved_changes.
            screen.query_one("#personas-char-editor-name", Input).value = "New Hero 2"
            await pilot.pause()
            assert screen.state.has_unsaved_changes is True

    async def test_twice_save_preserves_greeting_and_bumps_version(
        self, mock_app_instance, route_character_db
    ):
        """Edit greeting -> Save -> edit again -> Save, both in the SAME
        open editor session (save-in-place). Regression coverage for the
        ``_character_save_inflight`` re-entrant-save guard added alongside
        this test: a flag left stuck ``True`` after the first save would
        silently swallow the second Save, so this proves both round trips
        actually land (distinct greeting text + an advancing optimistic-lock
        ``version``), not just the first."""
        app = PersonasTestApp(mock_app_instance)
        async with app.run_test(size=(160, 50)) as pilot:
            screen = await _mounted(pilot)
            await start_new(pilot, via="ctrl+n")
            await pilot.pause()
            assert screen._edit_mode == "create"

            screen.query_one("#personas-char-editor-name", Input).value = "Twice Saved"
            screen.query_one(
                "#personas-char-editor-first-message", TextArea
            ).text = "Hello there."
            await pilot.pause()
            await pilot.press("ctrl+s")
            await pilot.pause()
            await pilot.app.workers.wait_for_complete()
            await pilot.pause()

            assert screen._edit_mode == "edit"
            assert screen.state.has_unsaved_changes is False
            saved_id = screen.state.selected_entity_id
            assert saved_id is not None
            record = route_character_db.get_character_card_by_id(int(saved_id))
            assert record is not None
            assert record["version"] == 1
            assert record["first_message"] == "Hello there."

            # Second edit + save, in the SAME open session (still id
            # ``saved_id`` - save-in-place never flips to the read-only card
            # between the two saves).
            screen.query_one(
                "#personas-char-editor-first-message", TextArea
            ).text = "Hello again."
            await pilot.pause()
            assert screen.state.has_unsaved_changes is True
            await pilot.press("ctrl+s")
            await pilot.pause()
            await pilot.app.workers.wait_for_complete()
            await pilot.pause()

            assert screen.query_one("#ccp-character-editor-view").display is True
            assert screen.query_one("#ccp-character-card-view").display is False
            assert screen.state.has_unsaved_changes is False
            assert screen._edit_mode == "edit"
            assert screen.state.selected_entity_id == saved_id

            record2 = route_character_db.get_character_card_by_id(int(saved_id))
            assert record2 is not None
            # The version advanced (proves the second Save genuinely ran a
            # persist, not a no-op swallowed by a stuck inflight guard).
            assert record2["version"] == 2
            assert record2["first_message"] == "Hello again."


# ===================================================================
# Screen-level (Roleplay P3b Task 5): persona Save threads is_active/mode/
# personality_traits through _handle_profile_save_requested into a REAL
# CharacterPersonaScopeService(local_service=LocalCharacterPersonaService),
# proving the fields persist (and reload from the JSON store) rather than
# merely round-tripping through a mock.
# ===================================================================


@pytest.fixture
def stub_characters(monkeypatch):
    """Empty character library - only exists so Characters-mode code paths
    don't explode while this suite drives Personas mode (mirrors the
    identically-named fixture in test_personas_dictionaries.py)."""
    monkeypatch.setattr(character_handler_module, "fetch_all_characters", lambda _db: [])
    monkeypatch.setattr(
        character_handler_module, "fetch_character_by_id", lambda _db, character_id: None
    )
    patch_character_paging(monkeypatch)


@pytest.fixture
def real_persona_scope_service(tmp_path):
    """A REAL local persona backend (JSON-file-backed), not a mock - so a
    round-tripped Save carries genuine persisted values."""
    local_service = LocalCharacterPersonaService(
        None, persona_store_path=tmp_path / "personas_save_in_place.json"
    )
    return CharacterPersonaScopeService(
        local_service=local_service, server_service=None
    )


async def _enter_personas_mode(pilot):
    screen = await _mounted(pilot)
    await pilot.click("#personas-mode-personas")
    await pilot.pause()
    await pilot.app.workers.wait_for_complete()
    await pilot.pause()
    return screen


class TestPersonaSaveInPlace:
    async def test_create_save_stays_in_editor_and_persists_new_fields(
        self, mock_app_instance, stub_characters, real_persona_scope_service
    ):
        mock_app_instance.character_persona_scope_service = real_persona_scope_service
        app = PersonasTestApp(mock_app_instance)
        async with app.run_test(size=(160, 50)) as pilot:
            screen = await _enter_personas_mode(pilot)
            await start_new(pilot)
            await pilot.pause()
            assert screen._edit_mode == "create"

            screen.query_one("#personas-editor-name", Input).value = "New Guide"
            screen.query_one(
                "#personas-editor-personality-traits", TextArea
            ).text = "brave, kind"
            screen.query_one(
                "#personas-editor-mode", Select
            ).value = "persistent_scoped"
            screen.query_one("#personas-editor-enabled", Switch).value = False
            await pilot.pause()
            await pilot.press("ctrl+s")
            await pilot.pause()
            await pilot.app.workers.wait_for_complete()
            await pilot.pause()

            # (a) the editor center is still displayed - NOT the card.
            assert screen.query_one("#ccp-persona-editor-view").display is True
            assert screen.query_one("#ccp-persona-card-view").display is False
            # (b) the just-completed save clears the unsaved flag.
            assert screen.state.has_unsaved_changes is False
            # (c) create -> edit (a real row now backs the open session).
            assert screen._edit_mode == "edit"

            saved_id = screen.state.selected_entity_id
            assert saved_id is not None

            # Reload from a FRESH service instance backed by the SAME JSON
            # store - proves the fields genuinely persisted, not just that
            # the in-memory record the screen is holding looks right.
            reloaded_local_service = LocalCharacterPersonaService(
                None,
                persona_store_path=(
                    real_persona_scope_service.local_service.persona_store_path
                ),
            )
            record = reloaded_local_service.get_persona_profile(saved_id)
            assert record["name"] == "New Guide"
            assert record["personality_traits"] == "brave, kind"
            assert record["mode"] == "persistent_scoped"
            assert record["is_active"] is False
            assert record["version"] == 1

            # (d) a further field edit re-flags has_unsaved_changes.
            screen.query_one("#personas-editor-name", Input).value = "New Guide 2"
            await pilot.pause()
            assert screen.state.has_unsaved_changes is True

    async def test_list_editor_save_preserves_local_and_unknown_fields(
        self, mock_app_instance, stub_characters, real_persona_scope_service
    ):
        store_path = real_persona_scope_service.local_service.persona_store_path
        store_path.write_text(
            json.dumps(
                {
                    "profiles": [
                        {
                            "id": "p-1",
                            "name": "Archivist",
                            "description": "Local description",
                            "personality_traits": "calm",
                            "mode": "session_scoped",
                            "is_active": True,
                            "version": 1,
                            "future_extension": {"keep": True},
                        }
                    ],
                    "exemplars": [],
                    "character_exemplars": [],
                    "chat_settings": {},
                    "chat_greeting_selections": {},
                    "chat_presets": [],
                    "character_memories": [],
                }
            ),
            encoding="utf-8",
        )
        local_service = LocalCharacterPersonaService(
            None, persona_store_path=store_path
        )
        real_persona_scope_service.local_service = local_service
        mock_app_instance.character_persona_scope_service = real_persona_scope_service
        app = PersonasTestApp(mock_app_instance)
        async with app.run_test(size=(160, 50)) as pilot:
            screen = await _enter_personas_mode(pilot)
            from Tests.UI.roleplay_frame_harness import select_roleplay_item

            await select_roleplay_item(pilot, screen, "persona:p-1", via="click")
            await pilot.pause()

            from tldw_chatbook.Widgets.Persona_Widgets.personas_pane_messages import (
                EditPersonaProfileRequested,
            )

            screen.post_message(EditPersonaProfileRequested("p-1"))
            await pilot.pause()
            assert screen._edit_mode == "edit"

            screen.query_one(
                "#personas-editor-personality-traits", TextArea
            ).text = "fierce, loyal"
            screen.query_one("#personas-editor-enabled", Switch).value = False
            await pilot.pause()
            await pilot.press("ctrl+s")
            await pilot.pause()
            await pilot.app.workers.wait_for_complete()
            await pilot.pause()

            assert screen.query_one("#ccp-persona-editor-view").display is True
            assert screen.state.has_unsaved_changes is False

            reloaded_local_service = LocalCharacterPersonaService(
                None, persona_store_path=local_service.persona_store_path
            )
            record = reloaded_local_service.get_persona_profile("p-1")
            assert record["personality_traits"] == "fierce, loyal"
            assert record["is_active"] is False
            assert record["mode"] == "session_scoped"  # untouched field preserved
            assert record["description"] == "Local description"
            assert record["future_extension"] == {"keep": True}
            assert record["version"] == 2
