"""Mounted tests for the ds-native Personas character card/editor/transcript widgets."""

import pytest
from textual.app import App

# Harness apps load the consolidated widget CSS the real app loads
# (TASK-15450); without it the widgets under test mount unstyled.
from Tests.UI.consolidated_css import ConsolidatedCSSApp
from textual.widgets import Button, Input, Static, TextArea

from tldw_chatbook.Widgets.Persona_Widgets.personas_character_card_widget import (
    PersonasCharacterCardWidget,
)
from tldw_chatbook.Widgets.Persona_Widgets.personas_character_editor_widget import (
    PersonasCharacterEditorWidget,
)
from tldw_chatbook.Widgets.Persona_Widgets.personas_conversation_transcript_widget import (
    PersonasConversationTranscriptWidget,
)
from tldw_chatbook.Widgets.Persona_Widgets.personas_pane_messages import (
    CharacterEditorCancelled,
    CharacterImageUploadRequested,
    CharacterSaveRequested,
    EditCharacterRequested,
    EditorContentChanged,
)

pytestmark = pytest.mark.asyncio

CHARACTER = {
    "id": 7,
    "version": 2,
    "name": "Detective Sam",
    "description": "Noir detective",
    "personality": "Wry, persistent",
    "scenario": "A rainy night office",
    "first_message": "The name's Sam. Who's asking?",
    "system_prompt": "You are a noir detective.",
    "post_history_instructions": "Stay terse.",
    "creator_notes": "Keep it 1940s.",
    "creator": "rmusser",
    "character_version": "1.2",
    "tags": ["noir", "detective"],
    "alternate_greetings": ["Evening.", "You again?"],
    "image": b"\x89PNG-fake",
}

#: The exact key structure the legacy CCPCharacterEditorWidget.get_character_data
#: produced for a loaded V2 card: the loaded record's keys plus the editor's
#: own field keys (note ``first_mes``, the legacy alias the save path maps).
LEGACY_EDITOR_KEYS = set(CHARACTER) | {
    "name",
    "description",
    "personality",
    "scenario",
    "message_example",
    "first_mes",
    "creator_notes",
    "system_prompt",
    "post_history_instructions",
    "creator",
    "character_version",
    "alternate_greetings",
    "tags",
}


class WidgetApp(ConsolidatedCSSApp):
    def compose(self):
        yield PersonasCharacterCardWidget()
        yield PersonasCharacterEditorWidget()
        yield PersonasConversationTranscriptWidget()


# ===== Card =====


class TestCharacterCard:
    async def test_placeholder_shown_and_edit_disabled_before_load(self):
        app = WidgetApp()
        async with app.run_test() as pilot:
            assert pilot.app.query_one("#personas-character-card-empty").display is True
            assert pilot.app.query_one("#personas-character-card-body").display is False
            edit = pilot.app.query_one("#personas-card-edit-character", Button)
            assert edit.disabled is True
            # F-037: the disabled Edit says why.
            assert edit.tooltip == "Select a character to edit."

    async def test_edit_tooltip_explains_unsaved_record_state(self):
        """F-037: an id-less (never-saved) card keeps Edit disabled with a reason."""
        app = WidgetApp()
        async with app.run_test() as pilot:
            card = pilot.app.query_one(PersonasCharacterCardWidget)
            record = dict(CHARACTER)
            record.pop("id")
            card.load_character(record)
            await pilot.pause()
            edit = pilot.app.query_one("#personas-card-edit-character", Button)
            assert edit.disabled is True
            assert edit.tooltip == "This character has no saved record to edit."
            # A saved record re-enables Edit and drops the reason.
            card.load_character(dict(CHARACTER))
            await pilot.pause()
            assert edit.disabled is False
            assert edit.tooltip is None
            card.load_character({})
            await pilot.pause()
            assert pilot.app.query_one("#personas-character-card-empty").display
            assert not pilot.app.query_one("#personas-character-card-body").display
            assert edit.disabled is True
            assert edit.tooltip == "Select a character to edit."

    async def test_load_populates_fields_and_enables_edit(self):
        app = WidgetApp()
        async with app.run_test() as pilot:
            card = pilot.app.query_one(PersonasCharacterCardWidget)
            card.load_character(dict(CHARACTER))
            await pilot.pause()
            assert (
                pilot.app.query_one("#personas-character-card-empty").display is False
            )
            assert pilot.app.query_one("#personas-character-card-body").display is True

            def text(selector: str) -> str:
                return str(pilot.app.query_one(selector, Static).renderable)

            # Each field renders as ONE Static with the label inline.
            assert text("#personas-character-card-name") == "Name: Detective Sam"
            assert text("#personas-character-card-description") == (
                "Description: Noir detective"
            )
            assert "Wry, persistent" in text("#personas-character-card-personality")
            assert "rainy night" in text("#personas-character-card-scenario")
            assert "Who's asking?" in text("#personas-character-card-first-message")
            assert "noir detective" in text("#personas-character-card-system-prompt")
            assert "Stay terse." in text("#personas-character-card-post-history")
            assert "rmusser" in text("#personas-character-card-creator")
            assert "1.2" in text("#personas-character-card-version")
            assert text("#personas-character-card-tags") == "Tags: noir, detective"
            assert "Alternate greetings: 2" in text(
                "#personas-character-card-alt-greetings"
            )
            assert "Evening." in text("#personas-character-card-greeting-preview")
            assert text("#personas-card-avatar-status") == "Avatar: embedded"
            assert (
                pilot.app.query_one("#personas-card-edit-character", Button).disabled
                is False
            )

    async def test_load_accepts_first_mes_alias_and_no_avatar(self):
        app = WidgetApp()
        async with app.run_test() as pilot:
            card = pilot.app.query_one(PersonasCharacterCardWidget)
            data = dict(CHARACTER)
            data.pop("first_message")
            data.pop("image")
            data["first_mes"] = "Aliased greeting."
            card.load_character(data)
            await pilot.pause()
            assert "Aliased greeting." in str(
                pilot.app.query_one(
                    "#personas-character-card-first-message", Static
                ).renderable
            )
            assert (
                str(
                    pilot.app.query_one(
                        "#personas-card-avatar-status", Static
                    ).renderable
                )
                == "Avatar: none"
            )

    async def test_edit_posts_legacy_message(self):
        received = []

        class CaptureApp(WidgetApp):
            def on_edit_character_requested(
                self, message: EditCharacterRequested
            ) -> None:
                received.append(message.character_id)

        app = CaptureApp()
        async with app.run_test() as pilot:
            card = pilot.app.query_one(PersonasCharacterCardWidget)
            card.load_character(dict(CHARACTER))
            await pilot.pause()
            pilot.app.query_one("#personas-card-edit-character", Button).press()
            await pilot.pause()
        assert received == ["7"]

    async def test_default_id_matches_handler_query(self):
        app = WidgetApp()
        async with app.run_test() as pilot:
            widget = pilot.app.query_one("#ccp-character-card-view")
            assert isinstance(widget, PersonasCharacterCardWidget)
            assert hasattr(widget, "load_character")

    async def test_card_has_no_label_widgets(self):
        """Card fields are single inline Statics, not Label+value pairs."""
        from textual.widgets import Label

        app = WidgetApp()
        async with app.run_test() as pilot:
            card = pilot.app.query_one(PersonasCharacterCardWidget)
            assert not list(card.query(Label))

    async def test_empty_field_rows_are_hidden(self):
        """Empty values hide their row entirely - no bare 'Label:' lines.

        'Avatar: none' stays visible (it is informative), and re-loading with
        a value flips a hidden row back on.
        """
        app = WidgetApp()
        async with app.run_test() as pilot:
            card = pilot.app.query_one(PersonasCharacterCardWidget)
            data = dict(CHARACTER)
            data["scenario"] = ""
            data.pop("image")
            card.load_character(data)
            await pilot.pause()
            scenario = pilot.app.query_one("#personas-character-card-scenario", Static)
            assert scenario.display is False
            # Populated rows stay visible.
            assert (
                pilot.app.query_one(
                    "#personas-character-card-description", Static
                ).display
                is True
            )
            # "Avatar: none" is informative and stays visible.
            avatar = pilot.app.query_one("#personas-card-avatar-status", Static)
            assert avatar.display is True
            assert str(avatar.renderable) == "Avatar: none"
            # Re-load with the field populated: the row comes back.
            card.load_character(dict(CHARACTER))
            await pilot.pause()
            assert scenario.display is True
            assert "rainy night" in str(scenario.renderable)

    async def test_empty_greeting_preview_row_is_hidden(self):
        app = WidgetApp()
        async with app.run_test() as pilot:
            card = pilot.app.query_one(PersonasCharacterCardWidget)
            data = dict(CHARACTER)
            data["alternate_greetings"] = []
            card.load_character(data)
            await pilot.pause()
            preview = pilot.app.query_one(
                "#personas-character-card-greeting-preview", Static
            )
            assert preview.display is False

    async def test_load_with_markup_like_content_does_not_raise(self):
        """Field values with Rich-markup-looking text must render literally."""
        app = WidgetApp()
        async with app.run_test() as pilot:
            card = pilot.app.query_one(PersonasCharacterCardWidget)
            data = dict(CHARACTER)
            data["name"] = "[/x]"
            data["description"] = "[bold]unclosed"
            data["tags"] = ["[/tag]"]
            data["alternate_greetings"] = ["[/oops] hi"]
            card.load_character(data)
            await pilot.pause()  # would raise MarkupError at render with markup on
            assert "[/x]" in str(
                pilot.app.query_one("#personas-character-card-name", Static).renderable
            )

    async def test_load_sanitizes_malformed_display_text_without_mutating_card(self):
        app = WidgetApp()
        data = dict(CHARACTER)
        data["name"] = "Detective\ufffdSam"
        data["description"] = "Noir\x00detective"
        data["alternate_greetings"] = ["Evening\u200b."]
        original = dict(data)
        original["alternate_greetings"] = list(data["alternate_greetings"])

        async with app.run_test() as pilot:
            card = pilot.app.query_one(PersonasCharacterCardWidget)
            card.load_character(data)
            await pilot.pause()

            assert (
                str(
                    pilot.app.query_one(
                        "#personas-character-card-name", Static
                    ).renderable
                )
                == "Name: Detective?Sam"
            )
            assert (
                str(
                    pilot.app.query_one(
                        "#personas-character-card-description", Static
                    ).renderable
                )
                == "Description: Noir?detective"
            )
            assert (
                str(
                    pilot.app.query_one(
                        "#personas-character-card-greeting-preview", Static
                    ).renderable
                )
                == "Evening?."
            )

        assert data == original

    async def test_load_handles_malformed_collection_shapes_without_iteration(self):
        calls: list[str] = []

        class DangerousIterable:
            def __iter__(self):
                calls.append("iter")
                yield "unsafe"

        app = WidgetApp()
        data = dict(CHARACTER)
        data["tags"] = "solo"
        data["alternate_greetings"] = {"forged": "greeting"}

        async with app.run_test() as pilot:
            card = pilot.app.query_one(PersonasCharacterCardWidget)
            card.load_character(data)
            await pilot.pause()

            assert (
                str(
                    pilot.app.query_one(
                        "#personas-character-card-tags", Static
                    ).renderable
                )
                == "Tags: solo"
            )
            assert (
                str(
                    pilot.app.query_one(
                        "#personas-character-card-greeting-preview", Static
                    ).renderable
                )
                == "<dict>"
            )

            data["tags"] = DangerousIterable()
            card.load_character(data)
            await pilot.pause()
            assert "<DangerousIterable>" in str(
                pilot.app.query_one("#personas-character-card-tags", Static).renderable
            )

        assert calls == []

    async def test_editor_reload_preserves_terminal_unsafe_source_fields_exactly(self):
        app = WidgetApp()
        data = dict(CHARACTER)
        data["name"] = "Nyx\n\tAdmin\x00[/bold]"
        data["description"] = "Lore\u200b stays exact."

        async with app.run_test() as pilot:
            editor = pilot.app.query_one(PersonasCharacterEditorWidget)
            editor.load_character(data)
            await pilot.pause()
            collected = editor.get_character_data()

        assert collected["name"] == data["name"]
        assert collected["description"] == data["description"]


# ===== Editor =====


class TestCharacterEditor:
    async def test_load_collect_roundtrip_matches_legacy_key_structure(self):
        app = WidgetApp()
        async with app.run_test() as pilot:
            editor = pilot.app.query_one(PersonasCharacterEditorWidget)
            editor.load_character(dict(CHARACTER))
            await pilot.pause()
            assert (
                pilot.app.query_one("#personas-char-editor-name", Input).value
                == "Detective Sam"
            )
            data = editor.get_character_data()
            assert set(data) == LEGACY_EDITOR_KEYS
            assert data["id"] == 7
            assert data["version"] == 2
            assert data["name"] == "Detective Sam"
            assert data["first_mes"] == "The name's Sam. Who's asking?"
            assert data["first_message"] == "The name's Sam. Who's asking?"
            assert data["tags"] == ["noir", "detective"]
            assert data["alternate_greetings"] == ["Evening.", "You again?"]
            assert data["character_version"] == "1.2"
            assert data["creator"] == "rmusser"
            assert data["creator_notes"] == "Keep it 1940s."
            assert data["post_history_instructions"] == "Stay terse."

    async def test_multiline_greeting_survives_untouched_roundtrip(self):
        """A multi-paragraph greeting must not be re-split on an untouched save."""
        app = WidgetApp()
        async with app.run_test() as pilot:
            editor = pilot.app.query_one(PersonasCharacterEditorWidget)
            data = dict(CHARACTER)
            data["alternate_greetings"] = ["para1\n\npara2"]
            editor.load_character(data)
            await pilot.pause()
            collected = editor.get_character_data()
            assert collected["alternate_greetings"] == ["para1\n\npara2"]

    async def test_greeting_update_keeps_embedded_newlines_as_one_entry(self):
        """Updating a single greeting (via the list editor's mutation API,
        Roleplay P3b Task 3) never re-splits it by line - each greeting is a
        discrete list entry, not a line-delimited blob, so embedded blank
        lines within one greeting survive an explicit edit intact."""
        app = WidgetApp()
        async with app.run_test() as pilot:
            editor = pilot.app.query_one(PersonasCharacterEditorWidget)
            data = dict(CHARACTER)
            data["alternate_greetings"] = ["para1\n\npara2"]
            editor.load_character(data)
            await pilot.pause()
            editor._greetings_update(0, "first\n\nsecond")
            collected = editor.get_character_data()
            assert collected["alternate_greetings"] == ["first\n\nsecond"]

    async def test_empty_version_defaults_to_1_0(self):
        """Empty/whitespace Version collects as the new-character default."""
        app = WidgetApp()
        async with app.run_test() as pilot:
            editor = pilot.app.query_one(PersonasCharacterEditorWidget)
            editor.load_character(dict(CHARACTER))
            await pilot.pause()
            pilot.app.query_one("#personas-char-editor-version", Input).value = "   "
            data = editor.get_character_data()
            assert data["character_version"] == "1.0"

    async def test_first_message_edit_updates_both_aliases(self):
        app = WidgetApp()
        async with app.run_test() as pilot:
            editor = pilot.app.query_one(PersonasCharacterEditorWidget)
            editor.load_character(dict(CHARACTER))
            await pilot.pause()
            pilot.app.query_one(
                "#personas-char-editor-first-message", TextArea
            ).text = "New opening line."
            data = editor.get_character_data()
            assert data["first_mes"] == "New opening line."
            # The stale loaded value must not survive in the DB-facing alias.
            assert data["first_message"] == "New opening line."

    async def test_new_character_clears_and_defaults_version(self):
        app = WidgetApp()
        async with app.run_test() as pilot:
            editor = pilot.app.query_one(PersonasCharacterEditorWidget)
            editor.load_character(dict(CHARACTER))
            await pilot.pause()
            editor.new_character()
            await pilot.pause()
            assert pilot.app.query_one("#personas-char-editor-name", Input).value == ""
            assert (
                pilot.app.query_one("#personas-char-editor-version", Input).value
                == "1.0"
            )
            data = editor.get_character_data()
            assert "id" not in data
            assert "version" not in data
            assert data["tags"] == []
            assert data["alternate_greetings"] == []

    async def test_save_posts_legacy_message_with_collected_data(self):
        received = []

        class CaptureApp(WidgetApp):
            def on_character_save_requested(
                self, message: CharacterSaveRequested
            ) -> None:
                received.append(message.character_data)

        app = CaptureApp()
        async with app.run_test() as pilot:
            editor = pilot.app.query_one(PersonasCharacterEditorWidget)
            editor.new_character()
            pilot.app.query_one("#personas-char-editor-name", Input).value = "New Hero"
            pilot.app.query_one(
                "#personas-char-editor-tags", Input
            ).value = "brave, kind"
            await pilot.pause()
            pilot.app.query_one("#personas-char-editor-save", Button).press()
            await pilot.pause()
        assert received and received[0]["name"] == "New Hero"
        assert received[0]["tags"] == ["brave", "kind"]

    async def test_save_with_empty_name_blocks_and_shows_error(self):
        received = []

        class CaptureApp(WidgetApp):
            def on_character_save_requested(
                self, message: CharacterSaveRequested
            ) -> None:
                received.append(message.character_data)

        app = CaptureApp()
        async with app.run_test() as pilot:
            editor = pilot.app.query_one(PersonasCharacterEditorWidget)
            editor.new_character()
            await pilot.pause()
            pilot.app.query_one("#personas-char-editor-save", Button).press()
            await pilot.pause()
            validation = pilot.app.query_one("#personas-char-editor-validation", Static)
            rendered = str(validation.renderable)
            assert "Name: required" in rendered
            assert "personas-char-editor-name" not in rendered
        assert received == []

    async def test_cancel_posts_legacy_message(self):
        received = []

        class CaptureApp(WidgetApp):
            def on_character_editor_cancelled(
                self, message: CharacterEditorCancelled
            ) -> None:
                received.append(message)

        app = CaptureApp()
        async with app.run_test() as pilot:
            pilot.app.query_one("#personas-char-editor-cancel", Button).press()
            await pilot.pause()
        assert len(received) == 1

    async def test_advanced_toggle_shows_and_hides_section(self):
        app = WidgetApp()
        async with app.run_test() as pilot:
            advanced = pilot.app.query_one("#personas-char-editor-advanced")
            toggle = pilot.app.query_one(
                "#personas-char-editor-advanced-toggle", Button
            )
            assert advanced.display is False
            assert str(toggle.label) == "Advanced ▸"
            toggle.press()
            await pilot.pause()
            assert advanced.display is True
            assert str(toggle.label) == "Advanced ▾"
            toggle.press()
            await pilot.pause()
            assert advanced.display is False
            assert str(toggle.label) == "Advanced ▸"

    async def test_load_character_collapses_advanced_section(self):
        """Loading (or starting) a character resets Advanced to collapsed."""
        app = WidgetApp()
        async with app.run_test() as pilot:
            editor = pilot.app.query_one(PersonasCharacterEditorWidget)
            advanced = pilot.app.query_one("#personas-char-editor-advanced")
            toggle = pilot.app.query_one(
                "#personas-char-editor-advanced-toggle", Button
            )
            toggle.press()
            await pilot.pause()
            assert advanced.display is True
            editor.load_character(dict(CHARACTER))
            await pilot.pause()
            assert advanced.display is False
            assert str(toggle.label) == "Advanced ▸"
            toggle.press()
            await pilot.pause()
            editor.new_character()
            await pilot.pause()
            assert advanced.display is False
            assert str(toggle.label) == "Advanced ▸"

    async def test_upload_button_posts_image_upload_request(self):
        received = []

        class CaptureApp(WidgetApp):
            def on_character_image_upload_requested(
                self, message: CharacterImageUploadRequested
            ) -> None:
                received.append(message)

        app = CaptureApp()
        async with app.run_test() as pilot:
            button = pilot.app.query_one("#personas-char-editor-avatar-upload", Button)
            button.press()
            await pilot.pause()
            assert len(received) == 1

    async def test_set_avatar_image_stages_bytes_updates_status_and_marks_dirty(self):
        dirty_events = []

        class CaptureApp(WidgetApp):
            def on_editor_content_changed(self, message: EditorContentChanged) -> None:
                dirty_events.append(message)

        app = CaptureApp()
        async with app.run_test() as pilot:
            editor = pilot.app.query_one(PersonasCharacterEditorWidget)
            record = dict(CHARACTER)
            record.pop("image", None)
            editor.load_character(record)
            await pilot.pause()

            editor.set_avatar_image(b"\x89PNG staged")
            await pilot.pause()

            assert editor.get_character_data()["image"] == b"\x89PNG staged"
            assert (
                str(
                    pilot.app.query_one(
                        "#personas-char-editor-avatar-status", Static
                    ).renderable
                )
                == "Avatar: staged (save to persist)"
            )
            assert (
                pilot.app.query_one("#personas-char-editor-avatar-remove", Button).disabled
                is False
            )
            assert len(dirty_events) == 1

            # After saving, status transitions to embedded.
            saved = dict(editor.get_character_data())
            saved["version"] = 3
            editor.mark_saved(saved)
            await pilot.pause()
            assert (
                str(
                    pilot.app.query_one(
                        "#personas-char-editor-avatar-status", Static
                    ).renderable
                )
                == "Avatar: embedded"
            )

    async def test_default_id_matches_screen_query(self):
        app = WidgetApp()
        async with app.run_test() as pilot:
            widget = pilot.app.query_one("#ccp-character-editor-view")
            assert isinstance(widget, PersonasCharacterEditorWidget)

    async def test_validation_and_save_toolbar_are_outside_scroll_body(self):
        """Validation + Save/Cancel anchor below the scrollable fields region."""
        app = WidgetApp()
        async with app.run_test() as pilot:
            body = pilot.app.query_one("#personas-char-editor-body")
            body_descendants = set(body.query("*"))
            for selector in (
                "#personas-char-editor-validation",
                "#personas-char-editor-save",
                "#personas-char-editor-cancel",
            ):
                assert pilot.app.query_one(selector) not in body_descendants


# ===== Transcript =====


class TestConversationTranscript:
    async def test_load_messages_renders_role_lines(self):
        app = WidgetApp()
        async with app.run_test() as pilot:
            view = pilot.app.query_one(PersonasConversationTranscriptWidget)
            await view.load_messages(
                [
                    {"role": "user", "content": "Hello"},
                    {"role": "assistant", "content": "Hi there"},
                ]
            )
            await pilot.pause()
            lines = list(view.query(".personas-transcript-line"))
            assert len(lines) == 2
            assert "user: Hello" in str(lines[0].renderable)
            assert "personas-transcript-line-user" in lines[0].classes
            assert "assistant: Hi there" in str(lines[1].renderable)
            assert "personas-transcript-line-assistant" in lines[1].classes

    async def test_load_messages_maps_speaker_names(self):
        """speaker_names renders display names; unmapped roles fall back."""
        app = WidgetApp()
        async with app.run_test() as pilot:
            view = pilot.app.query_one(PersonasConversationTranscriptWidget)
            await view.load_messages(
                [
                    {"role": "user", "content": "Hello"},
                    {"role": "assistant", "content": "Hi there"},
                    {"role": "system", "content": "Stay terse."},
                ],
                speaker_names={"user": "You", "assistant": "Detective Sam"},
            )
            await pilot.pause()
            lines = list(view.query(".personas-transcript-line"))
            assert [str(line.renderable) for line in lines] == [
                "You: Hello",
                "Detective Sam: Hi there",
                "system: Stay terse.",
            ]
            # Role classes are unchanged by display-name mapping.
            assert "personas-transcript-line-user" in lines[0].classes
            assert "personas-transcript-line-assistant" in lines[1].classes

    async def test_empty_messages_show_placeholder(self):
        app = WidgetApp()
        async with app.run_test() as pilot:
            view = pilot.app.query_one(PersonasConversationTranscriptWidget)
            await view.load_messages([])
            await pilot.pause()
            assert "No messages" in str(
                pilot.app.query_one("#personas-transcript-empty", Static).renderable
            )

    async def test_double_load_replaces_without_crash(self):
        app = WidgetApp()
        async with app.run_test() as pilot:
            view = pilot.app.query_one(PersonasConversationTranscriptWidget)
            await view.load_messages([{"role": "user", "content": "First"}])
            await view.load_messages(
                [
                    {"role": "user", "content": "Second"},
                    {"role": "assistant", "content": "Reply"},
                ]
            )
            await pilot.pause()
            lines = list(view.query(".personas-transcript-line"))
            assert len(lines) == 2
            assert "Second" in str(lines[0].renderable)
            # The empty-state placeholder never appears alongside lines.
            assert not list(view.query("#personas-transcript-empty"))

    async def test_set_title_updates_header(self):
        app = WidgetApp()
        async with app.run_test() as pilot:
            view = pilot.app.query_one(PersonasConversationTranscriptWidget)
            view.set_title("Case File 7")
            await pilot.pause()
            assert "Case File 7" in str(
                pilot.app.query_one("#personas-transcript-title", Static).renderable
            )

    async def test_markup_like_content_renders_without_raising(self):
        """Message content/titles with Rich-markup-looking text render literally."""
        app = WidgetApp()
        async with app.run_test() as pilot:
            view = pilot.app.query_one(PersonasConversationTranscriptWidget)
            view.set_title("[/bad title]")
            await view.load_messages([{"role": "user", "content": "[/bad]"}])
            await pilot.pause()  # would raise MarkupError at render with markup on
            lines = list(view.query(".personas-transcript-line"))
            assert len(lines) == 1
            assert "user: [/bad]" in str(lines[0].renderable)

    async def test_default_id(self):
        app = WidgetApp()
        async with app.run_test() as pilot:
            assert pilot.app.query_one("#personas-conversation-transcript-view")


# ===== RP-09 / RP-10 / RP-12 / RP-15 / RP-22 / RP-23 / RP-30 / RP-35 =====


class TestRoleplayCharacterUxAudit:
    async def test_card_shows_example_dialogue_and_body_not_focusable(self):
        app = WidgetApp()
        async with app.run_test() as pilot:
            card = pilot.app.query_one(PersonasCharacterCardWidget)
            assert card.query_one("#personas-character-card-body").can_focus is False

            data = dict(CHARACTER)
            data["mes_example"] = "<START>\n{{user}}: Hi\n{{char}}: Hello."
            card.load_character(data)
            await pilot.pause()
            example = card.query_one("#personas-character-card-example-dialogue", Static)
            assert example.display is True
            assert "{{char}}: Hello." in str(example.renderable)

            data.pop("mes_example")
            card.load_character(data)
            await pilot.pause()
            assert example.display is False

    async def test_editor_example_dialogue_prompt_preview_macro_warning_and_clean_labels(
        self,
    ):
        from textual.widgets import Collapsible

        app = WidgetApp()
        async with app.run_test() as pilot:
            editor = pilot.app.query_one(PersonasCharacterEditorWidget)
            data = dict(CHARACTER)
            data["mes_example"] = "{{user}}: Ping\n{{char}}: Pong"
            data["system_prompt"] = "You are {{char}}, speaking to {{user}}."
            editor.load_character(data)
            await pilot.pause()

            # Example dialogue populates from mes_example and persists as message_example.
            collected = editor.get_character_data()
            assert collected["message_example"] == "{{user}}: Ping\n{{char}}: Pong"
            assert collected["mes_example"] == "{{user}}: Ping\n{{char}}: Pong"

            # Prompt preview collapsible exists, defaults collapsed, and resolves macros.
            preview_box = editor.query_one(
                "#personas-char-editor-prompt-preview-collapsible", Collapsible
            )
            assert preview_box.collapsed is True
            body = str(
                editor.query_one(
                    "#personas-char-editor-prompt-preview-body", Static
                ).renderable
            )
            assert "You are Detective Sam, speaking to User." in body
            assert "Example dialogue:\nUser: Ping\nDetective Sam: Pong" in body

            # Inline {{persona}} warning stays hidden until {{persona}} appears.
            warning = editor.query_one("#personas-char-editor-macro-warning", Static)
            assert warning.display is False
            editor.query_one(
                "#personas-char-editor-system-prompt", TextArea
            ).text = "Act as {{persona}}."
            await pilot.pause()
            assert warning.display is True
            assert "{{persona}}" in str(warning.renderable)

            # Empty thumbnails are collapsed by default; Remove is disabled with tooltip when absent.
            assert (
                editor.query_one("#personas-char-editor-avatar-thumb").display is False
            )
            for thumb in editor.query(".personas-char-editor-expr-thumb"):
                assert thumb.display is False

            # No sparkle emoji on Generate buttons.
            for btn in editor.query(Button):
                assert "✨" not in str(btn.label)

            # Without avatar, Remove button is disabled with clear tooltip.
            editor.new_character()
            await pilot.pause()
            remove_btn = editor.query_one(
                "#personas-char-editor-avatar-remove", Button
            )
            assert remove_btn.disabled is True
            assert remove_btn.tooltip == "No avatar to remove."

    async def test_ccp_update_character_honors_version_and_raises_conflict(
        self, tmp_path
    ):
        from tldw_chatbook.DB.ChaChaNotes_DB import CharactersRAGDB, ConflictError
        from tldw_chatbook.UI.CCP_Modules import ccp_character_handler

        db = CharactersRAGDB(tmp_path / "opt_lock.db", "test-client")
        try:
            char_id = db.add_character_card(
                {"name": "LockTester", "description": "v1"}
            )
            card = db.get_character_card_by_id(char_id)
            assert card is not None and card["version"] == 1

            # Concurrent update bumps DB version to 2.
            assert ccp_character_handler.update_character(
                db, char_id, {"description": "v2", "version": 1}
            )
            assert db.get_character_card_by_id(char_id)["version"] == 2

            # Stale version 1 must raise ConflictError instead of silently clobbering.
            with pytest.raises(ConflictError):
                ccp_character_handler.update_character(
                    db, char_id, {"description": "stale", "version": 1}
                )

            # Explicit expected_version parameter also enforces optimistic locking.
            with pytest.raises(ConflictError):
                ccp_character_handler.update_character(
                    db, char_id, {"description": "stale2"}, expected_version=1
                )

            # Omitting version falls back to current DB version for legacy callers.
            assert ccp_character_handler.update_character(
                db, char_id, {"description": "v3"}
            )
            assert db.get_character_card_by_id(char_id)["description"] == "v3"
        finally:
            db.close_connection()

    async def test_character_tts_widget_feedback_captions_and_tooltips(self):
        from uuid import UUID
        from textual.widgets import Select
        from tldw_chatbook.Widgets.Persona_Widgets.personas_character_tts_widget import (
            CharacterTTSPresentationState,
            CharacterTTSProfileOption,
            PersonasCharacterTTSWidget,
        )

        class _TTSApp(ConsolidatedCSSApp):
            def compose(self):
                yield PersonasCharacterTTSWidget(context="editor")
                yield PersonasCharacterTTSWidget(context="card")

        app = _TTSApp()
        async with app.run_test() as pilot:
            editor_tts = pilot.app.query_one(
                "#personas-character-editor-tts", PersonasCharacterTTSWidget
            )
            card_tts = pilot.app.query_one(
                "#personas-character-card-tts", PersonasCharacterTTSWidget
            )

            # Editor context shows immediate-apply caption; card context does not.
            assert list(editor_tts.query(".personas-character-tts-caption"))
            assert not list(card_tts.query(".personas-character-tts-caption"))

            # Disabled state uses clear copy & tooltips.
            assert (
                str(
                    editor_tts.query_one(
                        ".personas-character-tts-status", Static
                    ).renderable
                )
                == "Save this character before assigning a voice."
            )
            for cls in ("preview", "create", "edit", "remove"):
                btn = editor_tts.query_one(f".personas-character-tts-{cls}", Button)
                assert btn.disabled is True
                assert btn.tooltip

            # Selecting an unavailable option explains why instead of silently snapping back.
            unavail_id = UUID("00000000-0000-0000-0000-000000000099")
            editor_tts.apply_state(
                CharacterTTSPresentationState(
                    profiles=(
                        CharacterTTSProfileOption(
                            profile_id=unavail_id,
                            display_name="Broken Voice",
                            availability="unavailable",
                        ),
                    ),
                    selected_profile_id=None,
                    status="Using the global speech default.",
                    controls_enabled=True,
                )
            )
            await pilot.pause()
            selector = editor_tts.query_one(".personas-character-tts-profile", Select)
            selector.value = str(unavail_id)
            await pilot.pause()
            assert selector.value == "__global__"
            status_text = str(
                editor_tts.query_one(
                    ".personas-character-tts-status", Static
                ).renderable
            )
            assert "Cannot assign Broken Voice" in status_text

    async def test_character_tts_existing_assignment_dialog_escape_and_comparison(self):
        from tldw_chatbook.Widgets.Persona_Widgets.character_tts_portability_dialogs import (
            CharacterTTSExistingAssignmentDialog,
        )
        from tldw_chatbook.Widgets.modal_dismissal import SafeModalDismissMixin

        assert issubclass(CharacterTTSExistingAssignmentDialog, SafeModalDismissMixin)
        results: list[object] = []

        class _ModalApp(ConsolidatedCSSApp):
            def on_mount(self) -> None:
                self.push_screen(
                    CharacterTTSExistingAssignmentDialog(
                        current_profile={
                            "display_name": "Old Voice",
                            "provider_id": "openai",
                            "model_id": "tts-1",
                            "voice_id": "alloy",
                        },
                        imported_profile={
                            "display_name": "New Voice",
                            "provider_id": "kokoro",
                            "model_id": "kokoro-v1",
                            "voice_id": "af_bella",
                        },
                    ),
                    callback=results.append,
                )

        app = _ModalApp()
        async with app.run_test() as pilot:
            await pilot.pause()
            details = str(
                pilot.app.screen.query_one(
                    "#character-tts-existing-details", Static
                ).renderable
            )
            assert "Old Voice" in details
            assert "New Voice" in details
            assert "kokoro" in details
            await pilot.press("escape")
            await pilot.pause()
        assert results == [False]

    async def test_character_voice_widget_non_accumulating_sample_and_honest_stubs(
        self,
    ):
        from tldw_chatbook.TTS.audiobook_generator import Character
        from tldw_chatbook.Widgets.TTS.character_voice_widget import (
            CharacterVoiceWidget,
        )

        class _VoiceApp(App[None]):
            def compose(self):
                yield CharacterVoiceWidget(provider="openai", id="cvw")

        app = _VoiceApp()
        async with app.run_test() as pilot:
            widget = pilot.app.query_one("#cvw", CharacterVoiceWidget)
            widget.characters = [
                Character(name="Alice", voice="narrator"),
                Character(name="Bob", voice="alloy"),
            ]
            await pilot.pause()

            # Repeated selection changes must leave sample text alone (TASK-57231)
            # instead of nesting quotes or accumulating prefixes.
            sample_area = widget.query_one("#sample-text-area", TextArea)
            sample_area.text = "Hello, this is a voice sample."
            widget.selected_character_index = 0
            await pilot.pause()
            widget.selected_character_index = 1
            await pilot.pause()
            widget.selected_character_index = 0
            await pilot.pause()
            assert sample_area.text == "Hello, this is a voice sample."

            # Unimplemented Preview and Apply to Selected stubs are honestly disabled.
            preview_btn = widget.query_one("#preview-voice-btn", Button)
            apply_selected_btn = widget.query_one("#apply-selected-btn", Button)
            assert preview_btn.disabled is True
            assert "unavailable" in str(preview_btn.label).lower()
            assert preview_btn.tooltip
            assert apply_selected_btn.disabled is True
            assert "unavailable" in str(apply_selected_btn.label).lower()
            assert apply_selected_btn.tooltip
