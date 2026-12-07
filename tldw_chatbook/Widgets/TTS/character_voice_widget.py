# character_voice_widget.py
# Description: Character voice assignment widget for audiobook generation
#
# Imports
from typing import List, Dict, Optional, Any
from dataclasses import dataclass
from loguru import logger
import re

#
# Third-party imports
from rich.markup import escape
from textual.app import ComposeResult
from textual.containers import Horizontal, Vertical, Container
from textual.content import Content
from textual.markup import MarkupError
from textual.widget import Widget
from textual.widgets import (
    DataTable,
    Button,
    Label,
    Select,
    Input,
    Switch,
    Static,
    Rule,
    Collapsible,
    TextArea,
)
from textual.reactive import reactive
from textual.message import Message

#
# Local imports
from tldw_chatbook.TTS.audiobook_generator import Character
from tldw_chatbook.TTS.legacy_catalogs import legacy_voice_options
from tldw_chatbook.Widgets.recompose_capture_guard import RecomposeCaptureGuard
#
#######################################################################################################################
#
# Events


@dataclass
class CharacterVoiceAssignEvent(Message):
    """Event emitted when character voice is assigned"""

    character_name: str
    voice_id: str
    voice_settings: Optional[Dict[str, Any]] = None


@dataclass
class CharacterDetectionEvent(Message):
    """Event emitted to request character detection"""

    content: str
    auto_assign: bool = False


#######################################################################################################################
#
# Character Voice Widget


class CharacterVoiceWidget(RecomposeCaptureGuard, Widget):
    """Widget for managing character voice assignments"""

    DEFAULT_CSS = """
    /* As tall as its parts: 100% of the group it sits in, which is as tall as
     * its content, was 8 rows. A fixed height would cut the parts that open. */
    CharacterVoiceWidget {
        height: auto;
        width: 100%;
    }
    
    .voice-widget-container {
        height: auto;
        layout: horizontal;
    }
    
    .character-list-section {
        width: 40%;
        padding: 1;
        border-right: solid $primary;
    }
    
    .voice-assignment-section {
        width: 60%;
        height: auto;
        padding: 1;
    }
    
    .character-table {
        height: 20;
        margin: 1 0;
    }
    
    .voice-controls {
        height: auto;
        margin: 1 0;
    }
    
    .voice-assignment-grid {
        grid-size: 2;
        grid-gutter: 1;
        height: auto;
        margin: 1 0;
    }
    
    .character-name-label {
        text-style: bold;
        width: 100%;
    }
    
    .voice-assignment-section Input {
        width: 1fr;
    }
    
    .detection-controls {
        height: auto;
        margin: 1 0;
    }
    
    .sample-text-area {
        height: 10;
        margin: 1 0;
    }
    
    .voice-preview-button {
        margin: 0 1;
    }
    """

    # Reactive properties
    #
    # `characters` intentionally has NO `recompose=True`: `compose()` below
    # never reads `self.characters` (the table is built empty, with only
    # its columns, and populated imperatively by `_refresh_character_table`,
    # called from `watch_characters`). A `recompose=True` here was
    # previously a silent no-op only because the same-object self-assignment
    # bug (task-15479) meant the reactive never actually fired; once fixed
    # to fire correctly (e.g. via `mutate_reactive`), `recompose=True` would
    # tear down and rebuild the whole widget subtree -- discarding the rows
    # `_refresh_character_table` just added (nothing repopulates them after
    # a recompose) and any in-progress UI state (selected voice, sample
    # text, Collapsible expand state) -- on every single add/remove.
    # Confirmed live: with `recompose=True` restored, a fresh
    # `#character-table` query after settling reports `row_count == 0` even
    # though `self.characters` holds the added item.
    characters = reactive(list)
    selected_character_index = reactive(-1)
    voice_assignments = reactive(dict)
    provider = reactive("openai")

    def __init__(self, provider: str = "openai", **kwargs):
        super().__init__(**kwargs)
        self.provider = provider
        self.detected_characters = set()
        self.voice_options = []

    def compose(self) -> ComposeResult:
        """Compose the character voice UI"""
        with Container(classes="voice-widget-container"):
            # Left side - Character list
            with Vertical(classes="character-list-section"):
                yield Label("🎭 Detected Characters", classes="section-title")

                # Detection controls
                with Vertical(classes="detection-controls"):
                    with Horizontal(classes="form-row"):
                        yield Switch(id="auto-detect-switch", value=True)
                        yield Label("Auto-detect characters")

                    yield Button(
                        "🔍 Detect Characters",
                        id="detect-characters-btn",
                        variant="primary",
                    )

                    yield Button(
                        "➕ Add Character", id="add-character-btn", variant="default"
                    )

                # Character table
                character_table = DataTable(
                    id="character-table",
                    classes="character-table",
                    show_cursor=True,
                    cursor_type="row",
                    zebra_stripes=True,
                )
                character_table.add_columns("Character", "Lines", "Voice")
                yield character_table

                # Quick actions
                with Horizontal(classes="form-row"):
                    yield Button(
                        "🗑️ Remove", id="remove-character-btn", variant="warning"
                    )
                    yield Button(
                        "🔄 Reset All", id="reset-voices-btn", variant="warning"
                    )

            # Right side - Voice assignment
            with Vertical(classes="voice-assignment-section"):
                yield Label("🎤 Voice Assignment", classes="section-title")

                # Selected character info
                with Collapsible(title="Character Details", collapsed=False):
                    yield Label(
                        "",
                        id="selected-character-name",
                        classes="character-name-label",
                        markup=False,
                    )

                    # Voice selection
                    with Horizontal(classes="form-row"):
                        yield Label("Voice:", classes="form-label")
                        yield Select(
                            options=[],
                            id="character-voice-select",
                        )

                    # Voice settings (provider-specific)
                    with Collapsible(title="Voice Settings", collapsed=True):
                        # Speed
                        with Horizontal(classes="form-row"):
                            yield Label("Speed:", classes="form-label")
                            yield Input(
                                id="voice-speed-input",
                                value="1.0",
                                placeholder="0.25-4.0",
                            )

                        # Pitch (if supported)
                        with Horizontal(classes="form-row"):
                            yield Label("Pitch:", classes="form-label")
                            yield Input(
                                id="voice-pitch-input",
                                value="0",
                                placeholder="-20 to 20",
                            )

                        # Emotion/Style (if supported)
                        with Horizontal(classes="form-row"):
                            yield Label("Style:", classes="form-label")
                            yield Select(
                                options=[
                                    ("Neutral", "neutral"),
                                    ("Happy", "happy"),
                                    ("Sad", "sad"),
                                    ("Angry", "angry"),
                                    ("Excited", "excited"),
                                    ("Calm", "calm"),
                                ],
                                id="voice-style-select",
                            )

                # Sample text for preview
                yield Label("Sample Text:")
                yield TextArea(
                    id="sample-text-area",
                    classes="sample-text-area",
                    text="Hello, this is a sample of my voice for this character.",
                )

                # Preview controls
                with Horizontal(classes="form-row"):
                    yield Button(
                        "Preview Voice (unavailable)",
                        id="preview-voice-btn",
                        variant="default",
                        classes="voice-preview-button",
                        disabled=True,
                        tooltip="Live audio preview is not available in this audiobook voice editor.",
                    )
                    yield Button(
                        "💾 Save Assignment",
                        id="save-assignment-btn",
                        variant="primary",
                    )

                # Bulk assignment
                with Collapsible(title="Bulk Assignment", collapsed=True):
                    yield Label("Assign voice to multiple characters:")
                    yield Select(options=[], id="bulk-voice-select")
                    with Horizontal(classes="form-row"):
                        yield Button(
                            "Apply to All", id="apply-all-btn", variant="default"
                        )
                        yield Button(
                            "Apply to Selected (unavailable)",
                            id="apply-selected-btn",
                            variant="default",
                            disabled=True,
                            tooltip="Multi-row selection is not yet implemented; use Apply to All or save per character.",
                        )

                # Voice assignment summary
                yield Rule()
                yield Label("Voice Assignments:")
                yield Static(
                    "No assignments yet", id="assignment-summary", markup=False
                )

    def on_mount(self) -> None:
        """Initialize voice options when mounted"""
        self._update_voice_options()

    def watch_provider(self) -> None:
        """Update voice options when provider changes"""
        self._update_voice_options()

    def watch_characters(self) -> None:
        """Refresh the character table when characters change"""
        if self.is_mounted:
            self._refresh_character_table()

    def watch_selected_character_index(self) -> None:
        """Update the assignment UI when selection changes"""
        if self.is_mounted:
            self._update_assignment_ui()

    def _update_voice_options(self) -> None:
        """Update voice options based on current provider"""
        try:
            voice_select = self.query_one("#character-voice-select", Select)
            bulk_select = self.query_one("#bulk-voice-select", Select)
        except Exception as e:
            logger.debug(f"Voice select widgets not ready: {e}")
            return

        if self.provider == "openai":
            self.voice_options = [
                ("Alloy", "alloy"),
                ("Ash", "ash"),
                ("Ballad", "ballad"),
                ("Coral", "coral"),
                ("Echo", "echo"),
                ("Fable", "fable"),
                ("Onyx", "onyx"),
                ("Nova", "nova"),
                ("Sage", "sage"),
                ("Shimmer", "shimmer"),
                ("Verse", "verse"),
            ]
        elif self.provider == "elevenlabs":
            self.voice_options = [
                ("Rachel", "21m00Tcm4TlvDq8ikWAM"),
                ("Domi", "AZnzlk1XvdvUeBnXmlld"),
                ("Bella", "EXAVITQu4vr4xnSDxMaL"),
                ("Antoni", "ErXwobaYiN019PkySvjV"),
                ("Elli", "MF3mGyEYCl7XYWbV9V6O"),
                ("Josh", "TxGEqnHWrfWFTfGW9XjX"),
                ("Arnold", "VR6AewLTigWG4xSOukaG"),
                ("Adam", "pNInz6obpgDQGcFmaJgB"),
                ("Sam", "yoZ06aMxZJJ28mfd3POQ"),
            ]
        elif self.provider == "kokoro":
            self.voice_options = legacy_voice_options("kokoro")
        else:
            self.voice_options = [("Default Voice", "default")]

        # Add narrator option
        self.voice_options.insert(0, ("Use Narrator Voice", "narrator"))

        voice_select.set_options(self.voice_options)
        bulk_select.set_options(self.voice_options)

    def _refresh_character_table(self) -> None:
        """Refresh the character table"""
        try:
            table = self.query_one("#character-table", DataTable)
            table.clear()
        except Exception as e:
            logger.debug(f"Character table not ready: {e}")
            return

        for i, character in enumerate(self.characters):
            # Get assigned voice
            assigned_voice = self.voice_assignments.get(character.name, "narrator")
            voice_label = self._get_voice_label(assigned_voice)

            # Count dialogue lines (simplified)
            line_count = "N/A"  # Would need actual dialogue detection

            # The table reads strings as markup.
            table.add_row(
                escape(character.name),
                line_count,
                escape(str(voice_label)),
                key=str(i),
            )

        # The buttons act on the selected character, so keep it highlighted.
        table.move_cursor(row=max(self.selected_character_index, 0))

    def _refresh_voices(self) -> None:
        """Bring the table, the details and the list of assignments up to date.

        The watchers miss a change when the new characters equal the old ones,
        or when another character gets the selected index.
        """
        self._refresh_character_table()
        self._update_assignment_ui()
        self._update_assignment_summary()

    def _get_voice_label(self, voice_id: str) -> str:
        """Get display label for voice ID"""
        if voice_id == "narrator":
            return "📖 Narrator"

        for label, vid in self.voice_options:
            if vid == voice_id:
                # The Voice lists read labels as markup.
                try:
                    return Content.from_markup(label).plain
                except MarkupError:
                    return label

        return voice_id

    def _update_assignment_ui(self) -> None:
        """Update the assignment UI for selected character"""
        if 0 <= self.selected_character_index < len(self.characters):
            character = self.characters[self.selected_character_index]

            try:
                # Update character name
                name_label = self.query_one("#selected-character-name", Label)
                name_label.update(f"Character: {character.name}")
            except Exception as e:
                logger.debug(f"UI elements not ready: {e}")
                return

            try:
                # Update voice selection
                voice_select = self.query_one("#character-voice-select", Select)
                assigned_voice = self.voice_assignments.get(character.name, "narrator")
                voice_select.value = assigned_voice
            except Exception as e:
                logger.debug(f"Some UI elements not ready: {e}")
        else:
            try:
                # Clear UI
                name_label = self.query_one("#selected-character-name", Label)
                name_label.update("No character selected")
            except Exception as e:
                logger.debug(f"UI elements not ready: {e}")

    def on_data_table_row_selected(self, event: DataTable.RowSelected) -> None:
        """Handle character selection"""
        if event.row_key is not None:
            self.selected_character_index = int(event.row_key.value)

    def on_button_pressed(self, event: Button.Pressed) -> None:
        """Handle button presses"""
        button_id = event.button.id

        if button_id == "detect-characters-btn":
            self._request_character_detection()
        elif button_id == "add-character-btn":
            self._add_character_manually()
        elif button_id == "remove-character-btn":
            self._remove_selected_character()
        elif button_id == "reset-voices-btn":
            self._reset_all_voices()
        elif button_id == "preview-voice-btn":
            self._preview_character_voice()
        elif button_id == "save-assignment-btn":
            self._save_voice_assignment()
        elif button_id == "apply-all-btn":
            self._apply_voice_to_all()
        elif button_id == "apply-selected-btn":
            self._apply_voice_to_selected()

    def _request_character_detection(self) -> None:
        """Request character detection from parent"""
        auto_assign = self.query_one("#auto-detect-switch", Switch).value
        # This would typically get content from the parent widget
        self.post_message(CharacterDetectionEvent("", auto_assign))
        self.app.notify("Character detection requested", severity="information")

    def _add_character_manually(self) -> None:
        """Add a character manually"""
        # In a real implementation, this would show a dialog
        # For now, add a placeholder
        new_character = Character(
            name=f"Character {len(self.characters) + 1}",
            voice="narrator",
            description="Manually added character",
        )
        self.characters.append(new_character)
        # `characters` holds a mutable list; assigning it back to itself
        # (the previous approach) compares equal by identity and never
        # fires `watch_characters`, so the table would silently go stale
        # (task-15479). `mutate_reactive` is the idiom this codebase already
        # uses for forcing a mutated-in-place reactive to re-run its watcher
        # (see settings_screen.py's `_refresh_settings_workspaces_pane`).
        self.mutate_reactive(CharacterVoiceWidget.characters)

    def _remove_selected_character(self) -> None:
        """Remove the selected character"""
        if 0 <= self.selected_character_index < len(self.characters):
            character = self.characters.pop(self.selected_character_index)
            # Remove voice assignment
            if character.name in self.voice_assignments:
                del self.voice_assignments[character.name]

            # Same dead-self-assignment bug as `_add_character_manually`
            # above (task-15479): force the watcher via `mutate_reactive`.
            self.mutate_reactive(CharacterVoiceWidget.characters)
            self.selected_character_index = min(
                self.selected_character_index, len(self.characters) - 1
            )
            self._refresh_voices()

    def _reset_all_voices(self) -> None:
        """Reset all voice assignments to narrator"""
        self.voice_assignments.clear()
        # Same dead-self-assignment shape as `characters` above (task-15479
        # AC #2 grep sweep). No `watch_voice_assignments` exists today, so
        # this was a pure no-op either way; `mutate_reactive` is the correct
        # idiom regardless, and keeps this reactive honest if a watcher is
        # ever added later. The explicit `_refresh_voices()` call right below
        # is what actually keeps the UI in sync today.
        self.mutate_reactive(CharacterVoiceWidget.voice_assignments)
        self._refresh_voices()
        self.app.notify("All voices reset to narrator", severity="information")

    def _preview_character_voice(self) -> None:
        """Preview the selected character's voice"""
        if not (0 <= self.selected_character_index < len(self.characters)):
            self.app.notify("Please select a character", severity="warning")
            return

        character = self.characters[self.selected_character_index]
        voice_select = self.query_one("#character-voice-select", Select)
        voice_id = voice_select.value

        if not voice_id or voice_id == Select.BLANK:
            self.app.notify("Please select a voice", severity="warning")
            return

        # Get sample text
        sample_text = self.query_one("#sample-text-area", TextArea).text.strip()
        if not sample_text:
            sample_text = f"Hello, I am {character.name}."

        # Get voice settings
        self._get_current_voice_settings()

        # This would typically trigger a TTS preview event
        self.app.notify(
            f"Preview: {character.name} with voice {self._get_voice_label(voice_id)}",
            severity="information",
            markup=False,
        )

    def _save_voice_assignment(self) -> None:
        """Save the current voice assignment"""
        if not (0 <= self.selected_character_index < len(self.characters)):
            self.app.notify("Please select a character", severity="warning")
            return

        character = self.characters[self.selected_character_index]
        voice_select = self.query_one("#character-voice-select", Select)
        voice_id = voice_select.value

        if not voice_id or voice_id == Select.BLANK:
            self.app.notify("Please select a voice", severity="warning")
            return

        # Save assignment
        self.voice_assignments[character.name] = voice_id

        # Update character object
        character.voice = voice_id
        character.voice_settings = self._get_current_voice_settings()

        # Emit event
        self.post_message(
            CharacterVoiceAssignEvent(
                character_name=character.name,
                voice_id=voice_id,
                voice_settings=character.voice_settings,
            )
        )

        # Update UI
        self._refresh_voices()

        self.app.notify(
            f"Voice assigned: {character.name} → {self._get_voice_label(voice_id)}",
            severity="success",
            markup=False,
        )

    def _get_current_voice_settings(self) -> Dict[str, Any]:
        """Get current voice settings from UI"""
        settings = {}

        # Speed
        speed_input = self.query_one("#voice-speed-input", Input)
        try:
            settings["speed"] = float(speed_input.value)
        except ValueError:
            settings["speed"] = 1.0

        # Pitch
        pitch_input = self.query_one("#voice-pitch-input", Input)
        try:
            settings["pitch"] = int(pitch_input.value)
        except ValueError:
            settings["pitch"] = 0

        # Style
        style_select = self.query_one("#voice-style-select", Select)
        if style_select.value and style_select.value != Select.BLANK:
            settings["style"] = style_select.value

        return settings

    def _apply_voice_to_all(self) -> None:
        """Apply selected voice to all characters"""
        bulk_select = self.query_one("#bulk-voice-select", Select)
        voice_id = bulk_select.value

        if not voice_id or voice_id == Select.BLANK:
            self.app.notify("Please select a voice", severity="warning")
            return

        for character in self.characters:
            self.voice_assignments[character.name] = voice_id
            character.voice = voice_id

        self._refresh_voices()
        self.app.notify(
            f"Applied {self._get_voice_label(voice_id)} to all characters",
            severity="success",
            markup=False,
        )

    def _apply_voice_to_selected(self) -> None:
        """Report honestly that multi-row selection is not implemented."""
        self.app.notify(
            "Multi-row selection is not yet implemented; use Apply to All or save per character.",
            severity="warning",
        )

    def _update_assignment_summary(self) -> None:
        """Update the assignment summary display"""
        summary = self.query_one("#assignment-summary", Static)

        if not self.voice_assignments:
            summary.update("No assignments yet")
            return

        lines = []
        for char_name, voice_id in self.voice_assignments.items():
            voice_label = self._get_voice_label(voice_id)
            lines.append(f"• {char_name}: {voice_label}")

        summary.update("\n".join(lines))

    def detect_characters_from_text(
        self, text: str, auto_assign: bool = False
    ) -> List[Character]:
        """Detect characters from text content"""
        # Simple implementation - would be more sophisticated in practice
        characters = []
        detected_names = set()

        # Look for dialogue patterns
        dialogue_patterns = [
            r'"[^"]+"\s+said\s+(\w+)',  # "Hello," said John
            r'(\w+)\s+said,?\s+"[^"]+"',  # John said, "Hello"
            r'"[^"]+"\s+(\w+)\s+replied',  # "Hello," John replied
            r'(\w+):\s+"[^"]+"',  # John: "Hello"
        ]

        for pattern in dialogue_patterns:
            matches = re.findall(pattern, text, re.IGNORECASE)
            for match in matches:
                name = match.strip()
                if name and name not in detected_names:
                    detected_names.add(name)
                    characters.append(
                        Character(
                            name=name,
                            voice="narrator",
                            description="Character detected from dialogue",
                        )
                    )

        # Auto-assign voices if requested
        if auto_assign and characters:
            # Distribute available voices among characters
            voice_count = len(self.voice_options) - 1  # Exclude narrator
            for i, character in enumerate(characters):
                if i < voice_count:
                    _, voice_id = self.voice_options[i + 1]  # Skip narrator
                    character.voice = voice_id
                    self.voice_assignments[character.name] = voice_id

        # Speakers that are no longer listed need no voice.
        self.voice_assignments = {
            name: voice
            for name, voice in self.voice_assignments.items()
            if name in detected_names
        }
        self.characters = characters
        self.selected_character_index = 0 if characters else -1
        self._refresh_voices()
        return characters

    def get_voice_assignments(self) -> Dict[str, str]:
        """Get all voice assignments"""
        return self.voice_assignments.copy()

    def get_character_voices(self) -> List[Character]:
        """Get all characters with their voice assignments"""
        return self.characters.copy()
