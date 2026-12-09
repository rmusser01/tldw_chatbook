"""Mounted tests for persona profile card and editor widgets."""

import importlib.util

import pytest
from textual.app import App

# Harness apps load the consolidated widget CSS the real app loads
# (TASK-15450); without it the widgets under test mount unstyled.
from Tests.UI.consolidated_css import ConsolidatedCSSApp
from textual.widgets import Button, Input, Select, Static, Switch, TextArea

from tldw_chatbook.tldw_api.character_persona_schemas import (
    LocalPersonaProfileCreate,
)
from tldw_chatbook.Widgets.Persona_Widgets.persona_profile_card_widget import (
    PersonaProfileCardWidget,
)
from tldw_chatbook.Widgets.Persona_Widgets.persona_profile_editor_widget import (
    PersonaProfileEditorWidget,
)
from tldw_chatbook.Widgets.Persona_Widgets.personas_pane_messages import (
    EditorContentChanged,
    EditPersonaProfileRequested,
    PersonaProfileSaveRequested,
)

pytestmark = pytest.mark.asyncio

PROFILE = {
    "id": "p-1",
    "name": "Archivist",
    "description": "Preserve, organize, retrieve",
    "system_prompt": "You are a meticulous archivist.",
}


class WidgetApp(ConsolidatedCSSApp):
    def compose(self):
        yield PersonaProfileCardWidget()
        yield PersonaProfileEditorWidget()


class EditorOnlyApp(ConsolidatedCSSApp):
    """Isolated harness for editor-only tests — keeps card off-screen concerns away."""

    def compose(self):
        yield PersonaProfileEditorWidget()


async def test_card_shows_profile_and_edit_posts_message():
    received = []

    class CaptureApp(WidgetApp):
        def on_edit_persona_profile_requested(
            self, message: EditPersonaProfileRequested
        ) -> None:
            received.append(message.persona_id)

    app = CaptureApp()
    async with app.run_test() as pilot:
        card = pilot.app.query_one(PersonaProfileCardWidget)
        card.show_persona(PROFILE)
        await pilot.pause()
        # Labeled inline rows, matching the character card's vocabulary.
        assert (
            str(pilot.app.query_one("#personas-card-name", Static).renderable)
            == "Name: Archivist"
        )
        assert (
            str(pilot.app.query_one("#personas-card-description", Static).renderable)
            == "Description: Preserve, organize, retrieve"
        )
        assert (
            str(pilot.app.query_one("#personas-card-system-prompt", Static).renderable)
            == "System prompt: You are a meticulous archivist."
        )
        await pilot.click("#personas-card-edit")
        await pilot.pause()
    assert received == ["p-1"]


async def test_persona_editor_and_event_contract_has_no_user_profile_aliases():
    """Persona workbench callables use Persona names without compatibility shims."""
    editor_spec = importlib.util.find_spec(
        "tldw_chatbook.Widgets.Persona_Widgets.persona_profile_editor_widget"
    )
    assert editor_spec is not None
    retired_editor_spec = importlib.util.find_spec(
        "tldw_chatbook.Widgets.Persona_Widgets." + "user_profile_" + "editor_widget"
    )
    assert retired_editor_spec is None

    from tldw_chatbook.Widgets.Persona_Widgets import personas_pane_messages

    assert hasattr(personas_pane_messages, "EditPersonaProfileRequested")
    assert hasattr(personas_pane_messages, "PersonaProfileSaveRequested")
    assert not hasattr(personas_pane_messages, "Edit" + "User" + "ProfileRequested")
    assert not hasattr(personas_pane_messages, "User" + "ProfileSaveRequested")


async def test_card_hides_empty_rows():
    """Empty description/system prompt rows are hidden - no bare labels."""
    app = WidgetApp()
    async with app.run_test() as pilot:
        card = pilot.app.query_one(PersonaProfileCardWidget)
        card.show_persona({"id": "p-1", "name": "Archivist", "description": ""})
        await pilot.pause()
        assert pilot.app.query_one("#personas-card-name", Static).display is True
        assert (
            pilot.app.query_one("#personas-card-description", Static).display is False
        )
        assert (
            pilot.app.query_one("#personas-card-system-prompt", Static).display is False
        )
        # Re-show with values: the rows come back.
        card.show_persona(PROFILE)
        await pilot.pause()
        assert pilot.app.query_one("#personas-card-description", Static).display is True
        assert (
            pilot.app.query_one("#personas-card-system-prompt", Static).display is True
        )


async def test_card_markup_like_content_renders_literally():
    """Profile text with Rich-markup-looking content must not raise at render."""
    app = WidgetApp()
    async with app.run_test() as pilot:
        card = pilot.app.query_one(PersonaProfileCardWidget)
        card.show_persona(
            {"id": "p-1", "name": "[/x]", "description": "[bold]unclosed"}
        )
        await pilot.pause()  # would raise MarkupError at render with markup on
        assert "[/x]" in str(
            pilot.app.query_one("#personas-card-name", Static).renderable
        )


async def test_card_edit_button_lives_in_toolbar_with_shared_classes():
    app = WidgetApp()
    async with app.run_test() as pilot:
        button = pilot.app.query_one("#personas-card-edit", Button)
        assert button.has_class("console-action-secondary")
        toolbar = button.parent
        assert toolbar is not None and toolbar.has_class("ds-toolbar")


async def test_card_edit_disabled_without_persona():
    app = WidgetApp()
    async with app.run_test() as pilot:
        assert pilot.app.query_one("#personas-card-edit", Button).disabled is True


async def test_editor_load_collect_roundtrip():
    app = WidgetApp()
    async with app.run_test() as pilot:
        editor = pilot.app.query_one(PersonaProfileEditorWidget)
        editor.load_persona(PROFILE)
        await pilot.pause()
        assert pilot.app.query_one("#personas-editor-name", Input).value == "Archivist"
        data = editor.collect()
        assert data["name"] == "Archivist"
        assert data["system_prompt"] == "You are a meticulous archivist."
        assert data["id"] == "p-1"


async def test_editor_local_source_roundtrips_local_only_fields():
    app = EditorOnlyApp()
    async with app.run_test() as pilot:
        editor = pilot.app.query_one(PersonaProfileEditorWidget)
        editor.set_runtime_source("local")
        editor.load_persona(
            {
                **PROFILE,
                "personality_traits": "meticulous, dry wit",
            },
            runtime_source="local",
        )
        await pilot.pause()

        assert (
            pilot.app.query_one("#personas-editor-description", TextArea).disabled
            is False
        )
        assert (
            pilot.app.query_one(
                "#personas-editor-personality-traits", TextArea
            ).disabled
            is False
        )
        data = editor.collect()
        assert data["description"] == "Preserve, organize, retrieve"
        assert data["personality_traits"] == "meticulous, dry wit"


async def test_editor_server_source_blocks_and_omits_local_only_fields():
    app = EditorOnlyApp()
    async with app.run_test() as pilot:
        editor = pilot.app.query_one(PersonaProfileEditorWidget)
        editor.load_persona(
            {
                **PROFILE,
                "personality_traits": "meticulous, dry wit",
            },
            runtime_source="server",
        )
        await pilot.pause()

        assert (
            pilot.app.query_one("#personas-editor-description", TextArea).disabled
            is True
        )
        assert (
            pilot.app.query_one(
                "#personas-editor-personality-traits", TextArea
            ).disabled
            is True
        )
        note = pilot.app.query_one("#personas-editor-local-fields-note", Static)
        assert note.display is True
        assert "local-only" in str(note.renderable)
        assert "server" in str(note.renderable)
        data = editor.collect()
        assert "description" not in data
        assert "personality_traits" not in data


async def test_editor_title_uses_persona_terminology():
    app = EditorOnlyApp()
    async with app.run_test() as pilot:
        editor = pilot.app.query_one(PersonaProfileEditorWidget)
        title = editor.query_one(".destination-section", Static)
        assert str(title.renderable) == "Persona Editor"


async def test_editor_new_persona_clears_previous_state():
    app = WidgetApp()
    async with app.run_test() as pilot:
        editor = pilot.app.query_one(PersonaProfileEditorWidget)
        editor.load_persona(PROFILE)
        await pilot.pause()
        editor.new_persona()
        await pilot.pause()
        assert pilot.app.query_one("#personas-editor-name", Input).value == ""
        assert "id" not in editor.collect()


async def test_editor_roundtrips_version():
    app = WidgetApp()
    async with app.run_test() as pilot:
        editor = pilot.app.query_one(PersonaProfileEditorWidget)
        editor.load_persona({**PROFILE, "version": 3})
        await pilot.pause()
        assert editor.collect()["version"] == 3
        editor.new_persona()
        await pilot.pause()
        assert "version" not in editor.collect()


async def test_editor_load_collect_roundtrip_new_fields():
    """Roleplay P3b Task 5: is_active/mode/personality_traits populate on
    load and round-trip through collect()."""
    app = WidgetApp()
    async with app.run_test() as pilot:
        editor = pilot.app.query_one(PersonaProfileEditorWidget)
        editor.load_persona(
            {
                "id": "p-1",
                "name": "Archivist",
                "is_active": False,
                "mode": "persistent_scoped",
                "personality_traits": "meticulous, dry wit",
            }
        )
        await pilot.pause()
        assert pilot.app.query_one("#personas-editor-enabled", Switch).value is False
        assert (
            pilot.app.query_one("#personas-editor-mode", Select).value
            == "persistent_scoped"
        )
        assert (
            pilot.app.query_one("#personas-editor-personality-traits", TextArea).text
            == "meticulous, dry wit"
        )
        data = editor.collect()
        assert data["is_active"] is False
        assert data["mode"] == "persistent_scoped"
        assert data["personality_traits"] == "meticulous, dry wit"


async def test_editor_new_persona_defaults_enabled_and_session_scoped():
    """A fresh/new persona defaults Enabled=True, mode=session_scoped, and
    an empty personality-traits field - matching LocalPersonaProfileCreate's
    defaults."""
    app = WidgetApp()
    async with app.run_test() as pilot:
        editor = pilot.app.query_one(PersonaProfileEditorWidget)
        editor.new_persona()
        await pilot.pause()
        assert pilot.app.query_one("#personas-editor-enabled", Switch).value is True
        assert (
            pilot.app.query_one("#personas-editor-mode", Select).value
            == "session_scoped"
        )
        assert (
            pilot.app.query_one("#personas-editor-personality-traits", TextArea).text
            == ""
        )
        data = editor.collect()
        assert data["is_active"] is True
        assert data["mode"] == "session_scoped"
        assert data["personality_traits"] == ""


async def test_toggling_enabled_switch_marks_dirty():
    """The Enabled Switch participates in dirty tracking exactly like a text
    field: toggling it after a load posts EditorContentChanged."""
    received = []

    class CaptureApp(EditorOnlyApp):
        def on_editor_content_changed(self, message: EditorContentChanged) -> None:
            received.append(message)

    app = CaptureApp()
    async with app.run_test() as pilot:
        editor = pilot.app.query_one(PersonaProfileEditorWidget)
        editor.load_persona(PROFILE)
        await pilot.pause()
        assert received == []

        pilot.app.query_one("#personas-editor-enabled", Switch).value = False
        await pilot.pause()
    assert len(received) == 1


async def test_local_persona_profile_create_schema_accepts_description():
    profile = LocalPersonaProfileCreate(name="x", description="d")
    assert profile.description == "d"


async def test_editor_save_posts_collected_data():
    received = []

    class CaptureApp(EditorOnlyApp):
        def on_persona_profile_save_requested(
            self, message: PersonaProfileSaveRequested
        ) -> None:
            received.append(message.data)

    app = CaptureApp()
    async with app.run_test() as pilot:
        editor = pilot.app.query_one(PersonaProfileEditorWidget)
        editor.new_persona()
        pilot.app.query_one("#personas-editor-name", Input).value = "Mentor"
        await pilot.pause()
        await pilot.click("#personas-editor-save")
        await pilot.pause()
    assert received and received[0]["name"] == "Mentor"


async def test_editor_save_with_empty_name_blocks_and_shows_error():
    received = []

    class CaptureApp(EditorOnlyApp):
        def on_persona_profile_save_requested(
            self, message: PersonaProfileSaveRequested
        ) -> None:
            received.append(message.data)

    app = CaptureApp()
    async with app.run_test() as pilot:
        editor = pilot.app.query_one(PersonaProfileEditorWidget)
        editor.new_persona()
        await pilot.pause()
        await pilot.click("#personas-editor-save")
        await pilot.pause()
        validation = pilot.app.query_one("#personas-editor-validation", Static)
        rendered = str(validation.renderable)
        assert "Name: required" in rendered
        assert "personas-editor-name" not in rendered
    assert received == []


async def test_long_system_prompt_keeps_edit_toolbar_visible():
    """A 60-line system prompt must not push the Edit button off-screen."""
    long_prompt = "\n".join(f"Line {i}: do something useful here." for i in range(60))
    profile_with_long_prompt = {
        "id": "p-long",
        "name": "Verbose Persona",
        "description": "A persona with a very long system prompt.",
        "system_prompt": long_prompt,
    }

    app = WidgetApp()
    async with app.run_test(size=(80, 24)) as pilot:
        card = pilot.app.query_one(PersonaProfileCardWidget)
        card.show_persona(profile_with_long_prompt)
        await pilot.pause()
        # The Edit button must be clickable (visible on screen) even with a long
        # system prompt filling the scrollable body above it.
        await pilot.click("#personas-card-edit")
        await pilot.pause()  # no exception means the button was reachable


async def test_card_empty_state_traits_humanized_mode_status_and_edit_tooltip():
    app = WidgetApp()
    async with app.run_test() as pilot:
        card = pilot.app.query_one(PersonaProfileCardWidget)
        empty = card.query_one("#personas-card-empty", Static)
        body = card.query_one("#personas-card-body")
        edit = card.query_one("#personas-card-edit", Button)

        assert empty.display is True
        assert "No persona loaded. Select one from the library." in str(
            empty.renderable
        )
        assert body.display is False
        assert edit.disabled is True
        assert edit.tooltip == "Select a persona to edit."

        card.show_persona(
            {
                **PROFILE,
                "personality_traits": "Calm, analytical",
                "mode": "persistent_scoped",
                "is_active": False,
            }
        )
        await pilot.pause()
        assert empty.display is False
        assert body.display is True
        assert edit.disabled is False
        assert edit.tooltip is None
        assert (
            str(card.query_one("#personas-card-personality-traits", Static).renderable)
            == "Personality traits: Calm, analytical"
        )
        assert (
            str(card.query_one("#personas-card-mode", Static).renderable)
            == "Mode: Persistent across sessions"
        )
        assert (
            str(card.query_one("#personas-card-status", Static).renderable)
            == "Status: Disabled"
        )


async def test_editor_humanized_mode_labels_visual_headings_and_server_policy_note():
    app = EditorOnlyApp()
    async with app.run_test() as pilot:
        editor = pilot.app.query_one(PersonaProfileEditorWidget)
        mode_select = editor.query_one("#personas-editor-mode", Select)
        pairs = [
            (str(label), value)
            for label, value in mode_select._options
            if value is not Select.NULL
        ]
        assert pairs == [
            ("Session only", "session_scoped"),
            ("Persistent across sessions", "persistent_scoped"),
        ]

        assert (
            str(
                editor.query_one(
                    "#personas-editor-shared-visual-title", Static
                ).renderable
            )
            == "Chat Reactions (Visual Identity)"
        )
        assert (
            str(
                editor.query_one(
                    "#personas-editor-persona-visual-title", Static
                ).renderable
            )
            == "Buddy Operational States (Persona Visual)"
        )

        # Local mode hides server policy note; server mode shows it clearly.
        policy_note = editor.query_one(
            "#personas-editor-policy-rules-server-note", Static
        )
        assert policy_note.display is False
        editor.load_persona(PROFILE, runtime_source="server")
        await pilot.pause()
        assert policy_note.display is True
        assert "local-only" in str(policy_note.renderable)
