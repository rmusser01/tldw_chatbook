# Voice_Cloning_Window.py
# Description: Voice Cloning management window for multiple TTS backends
#
# Imports
from typing import Optional, Dict, Any, List
from pathlib import Path
import asyncio
from uuid import uuid4
from loguru import logger

# Textual imports
from textual.app import ComposeResult
from textual.containers import Container, Horizontal, Vertical
from textual.css.query import NoMatches
from textual.widgets import (
    Static,
    Button,
    Label,
    TextArea,
    Select,
    DataTable,
    TabbedContent,
    TabPane,
    Rule,
    Collapsible,
    RichLog,
)
from textual.reactive import reactive
from textual.binding import Binding
from textual import work

# Local imports
from ..TTS.backends.higgs_voice_manager import HiggsVoiceProfileManager
from ..TTS.backends.chatterbox_voice_manager import ChatterboxVoiceManager
from ..TTS.backends.voice_manager_base import VoiceManagerBase
from ..TTS.legacy_catalogs import OMNIVOICE_DEFAULT_VOICES_DIR
from ..TTS.omnivoice_voice_manager import OmniVoiceVoiceManager
from ..config import get_cli_setting
from ..Utils.input_validation import escape_markup
from ..Utils.prune_safe_select import PruneSafeMountMixin
from ..Widgets.enhanced_file_picker import (
    EnhancedFileOpen as FileOpen,
    EnhancedSelectDirectory,
)
from ..Third_Party.textual_fspicker import Filters
from ..Event_Handlers.STTS_Events.stts_events import STTSPlaygroundGenerateEvent
from ..TTS import STTSPlaygroundRequest
from tldw_chatbook.UI.Widgets.table_click_select import DataTableClickSelectMixin

#######################################################################################################################
#
# Voice Cloning Window
#


#: Cloning backends in default-preference order (Higgs stays the default
#: whenever it is installed).
_CLONING_BACKEND_ORDER = ("higgs", "omnivoice", "chatterbox")


def default_cloning_backend(local: Any) -> Optional[str]:
    """Pick the backend the Voice Cloning window should open on.

    Args:
        local: A ``SpeechLocalDependencyAvailability`` snapshot (anything with
            boolean ``higgs``/``omnivoice``/``chatterbox`` attributes).

    Returns:
        The first installed cloning backend in preference order, or None when
        no cloning backend is installed (the window then shows its alert).
    """
    return next(
        (name for name in _CLONING_BACKEND_ORDER if getattr(local, name, False)),
        None,
    )


class VoiceCloningWindow(PruneSafeMountMixin, DataTableClickSelectMixin, Vertical):
    """
    Voice Cloning management view supporting multiple TTS backends.

    A view inside the Lab frame, not a pushed screen. As a screen, choosing
    it from the Speech rail left the destination entirely -- rail, mode
    strip and capability line all gone -- and the way back was a binding
    rather than the rail the user had just clicked. Every other Speech view
    stays in the frame; this one now does too.

    Features:
    - Multi-backend support (Higgs, Chatterbox, GPT-SoVITS)
    - Voice profile management (create, edit, delete, export)
    - Voice testing playground
    - Profile search and filtering
    """

    BINDINGS = [
        Binding("ctrl+n", "new_profile", "New Profile"),
        Binding("ctrl+d", "delete_profile", "Delete Profile"),
        Binding("ctrl+e", "export_profile", "Export Profile"),
        Binding("ctrl+i", "import_profile", "Import Profile"),
        Binding("ctrl+t", "test_voice", "Test Voice"),
        Binding("ctrl+r", "refresh", "Refresh"),
    ]

    DEFAULT_CSS = """
    VoiceCloningWindow {
        height: 1fr;
    }
    
    /* Fills the Lab body. As a pushed screen this was a centred 90%x90%
       box with a thick accent border -- correct for a modal, and wrong
       inside a frame, where it rendered as a dialog floating in the body
       with the rail and header still visible around it. */
    #voice-cloning-container {
        width: 1fr;
        height: 1fr;
        border: none;
        background: transparent;
        padding: 0 1;
    }
    
    .window-title {
        text-align: left;
        text-style: bold;
        color: $text;
        margin: 1;
    }
    
    #backend-selector-container {
        height: 3;
        margin: 1;
        align-vertical: middle;
    }

    #backend-select,
    #test-profile-select {
        width: 1fr;
        min-width: 20;
        margin: 0 1;
    }

    #backend-status {
        width: auto;
        min-width: 12;
    }
    
    #profile-list-container {
        height: 15;
        border: solid $primary;
        margin: 1;
    }
    
    #profile-details-container {
        height: 10;
        border: solid $secondary;
        margin: 1;
        padding: 1;
    }
    
    #action-buttons {
        height: auto;
        margin: 1;
    }

    #action-buttons Button {
        width: auto;
        min-width: 0;
        padding: 0 1;
        margin-right: 1;
    }
    
    .form-group {
        margin-bottom: 1;
    }
    
    .form-label {
        margin-bottom: 0;
        color: $text-muted;
    }
    
    #test-playground {
        border: solid $primary;
        padding: 1;
        margin: 1;
    }
    
    #test-text-input {
        height: 5;
        margin-bottom: 1;
    }
    
    #test-log {
        height: 8;
        border: solid $secondary;
        margin-top: 1;
    }
    
    .status-indicator {
        margin: 0 1;
    }
    
    .profile-count {
        color: $text-muted;
        margin-left: 1;
    }
    
    .no-profiles-message {
        text-align: center;
        color: $text-muted;
        margin: 2;
    }
    
    .loading-container {
        align: center middle;
        height: 100%;
    }
    """

    def __init__(self, embedded: bool = False):
        super().__init__()
        self._embedded = embedded
        self.backend_managers: Dict[str, VoiceManagerBase] = {}
        self.current_backend = reactive("higgs")
        self.selected_profile: Optional[str] = None
        self.profiles_data: List[Dict[str, Any]] = []
        self._loading = False
        # task-19561's `_action_tasks` strong-reference set is gone (tier-2
        # review S20): `_spawn_action` now uses `run_worker`, and Textual's
        # `WorkerManager` both holds the reference AND cancels the work when
        # this widget unmounts -- which the hand-rolled set never did.

    def compose(self) -> ComposeResult:
        """Compose the Voice Cloning UI"""
        with Container(id="voice-cloning-container"):
            yield Label("🎙️ Voice Cloning Manager", classes="window-title")

            # Backend selector
            with Horizontal(id="backend-selector-container"):
                yield Label("Backend:", classes="form-label")
                yield Select(
                    options=[
                        ("Higgs Audio", "higgs"),
                        ("Chatterbox", "chatterbox"),
                        ("OmniVoice", "omnivoice"),
                        ("GPT-SoVITS (Coming Soon)", "gpt-sovits"),
                    ],
                    value="higgs",
                    id="backend-select",
                )
                yield Static("", id="backend-status", classes="status-indicator")

            # Tabbed interface
            with TabbedContent():
                # Profile Management Tab
                with TabPane("Profile Management", id="profiles-tab"):
                    # Profile list
                    with Container(id="profile-list-container"):
                        yield DataTable(id="profile-table")

                    # Profile details
                    with Collapsible(
                        title="Profile Details",
                        collapsed=True,
                        id="profile-details-container",
                    ):
                        yield Static(
                            "Select a profile to view details", id="profile-details"
                        )

                    # Action buttons (two compact rows so all six actions fit
                    # cleanly at both 120x40 and 80x24)
                    with Vertical(id="action-buttons"):
                        with Horizontal(classes="voice-cloning-action-row"):
                            yield Button(
                                "➕ New Profile",
                                id="new-profile-btn",
                                classes="voice-cloning-action-btn",
                                variant="primary",
                            )
                            yield Button(
                                "✏️ Edit",
                                id="edit-profile-btn",
                                classes="voice-cloning-action-btn",
                                disabled=True,
                            )
                            yield Button(
                                "🗑️ Delete",
                                id="delete-profile-btn",
                                classes="voice-cloning-action-btn",
                                disabled=True,
                                variant="error",
                            )
                        with Horizontal(classes="voice-cloning-action-row"):
                            yield Button(
                                "📤 Export",
                                id="export-profile-btn",
                                classes="voice-cloning-action-btn",
                                disabled=True,
                            )
                            yield Button(
                                "📥 Import",
                                id="import-profile-btn",
                                classes="voice-cloning-action-btn",
                            )
                            yield Button(
                                "🔄 Refresh",
                                id="refresh-btn",
                                classes="voice-cloning-action-btn",
                            )

                # Voice Testing Tab
                with TabPane("Voice Testing", id="testing-tab"):
                    with Container(id="test-playground"):
                        yield Label("Test Text:")
                        yield TextArea(
                            "Hello! This is a test of the voice cloning system. "
                            "The quick brown fox jumps over the lazy dog.",
                            id="test-text-input",
                        )

                        with Horizontal():
                            yield Label("Profile:", classes="form-label")
                            yield Select(options=[], id="test-profile-select")

                        with Horizontal(classes="form-group"):
                            yield Button(
                                "🔊 Generate", id="test-generate-btn", variant="primary"
                            )
                            yield Button("▶️ Play", id="test-play-btn", disabled=True)
                            yield Button("💾 Save", id="test-save-btn", disabled=True)

                        yield Label("Test Log:")
                        yield RichLog(id="test-log", highlight=True, markup=True)

            # Close button (hidden when embedded inline in STTSWindow)
            yield Rule(id="voice-cloning-close-rule")
            with Horizontal(id="voice-cloning-close-row"):
                yield Button("Close", id="close-btn", variant="default")

    def _is_embedded_in_stts_window(self) -> bool:
        """Return True when explicitly embedded or mounted inside an STTSWindow frame."""
        return self._embedded or any(
            type(ancestor).__name__ == "STTSWindow" for ancestor in self.ancestors
        )

    async def on_mount(self) -> None:
        """Initialize the window on mount"""
        if self._is_embedded_in_stts_window():
            for widget_id in (
                "#voice-cloning-close-rule",
                "#voice-cloning-close-row",
                "#close-btn",
            ):
                try:
                    self.query_one(widget_id).display = False
                except NoMatches:
                    pass
        # Warn only when no cloning backend is installed. This used to test
        # `tts_processing` (Kokoro + pyaudio), which no cloning backend uses,
        # so the window blocked OmniVoice/Higgs/Chatterbox users with a
        # "Text-to-Speech not available" alert for packages they don't need.
        from .Lab_Modules.lab_speech_status import speech_local_dependency_availability

        backend = default_cloning_backend(
            speech_local_dependency_availability(refresh=True)
        )
        if backend is None:
            from ..Utils.widget_helpers import alert_voice_cloning_not_available

            # Show alert after a short delay to ensure UI is ready
            self.set_timer(0.1, lambda: alert_voice_cloning_not_available(self))
        elif backend != self.current_backend:
            self.current_backend = backend
            self.query_one("#backend-select", Select).value = backend

        # Initialize backend managers
        await self._initialize_backends()

        # Setup profile table
        table = self.query_one("#profile-table", DataTable)
        table.add_columns("Name", "Display Name", "Language", "Created", "Tags")
        table.cursor_type = "row"

        # Load profiles for default backend
        self.set_timer(0.1, self._load_profiles)

    async def _initialize_backends(self) -> None:
        """Initialize available backend managers"""
        try:
            # Initialize Higgs
            higgs_dir = Path(
                get_cli_setting(
                    "HiggsSettings",
                    "voice_samples_dir",
                    "~/.config/tldw_cli/higgs_voices",
                )
            ).expanduser()
            self.backend_managers["higgs"] = HiggsVoiceProfileManager(higgs_dir)

            # Initialize Chatterbox
            chatterbox_dir = Path(
                get_cli_setting(
                    "app_tts",
                    "CHATTERBOX_VOICE_DIR",
                    "~/.config/tldw_cli/chatterbox_voices",
                )
            ).expanduser()
            self.backend_managers["chatterbox"] = ChatterboxVoiceManager(chatterbox_dir)

            # Initialize OmniVoice
            omnivoice_dir = Path(
                get_cli_setting(
                    "OmniVoiceSettings",
                    "voice_samples_dir",
                    OMNIVOICE_DEFAULT_VOICES_DIR,
                )
            ).expanduser()
            self.backend_managers["omnivoice"] = OmniVoiceVoiceManager(omnivoice_dir)

            # GPT-SoVITS placeholder
            # self.backend_managers["gpt-sovits"] = GPTSoVITSVoiceManager(...)

            logger.info(
                f"Initialized {len(self.backend_managers)} voice backend managers"
            )
        except Exception as e:
            logger.error(f"Error initializing backends: {e}")
            self.notify(f"Failed to initialize backends: {e}", severity="error")

    @work(exclusive=True, group="voice-cloning-load-profiles")
    async def _load_profiles(self) -> None:
        """Load profiles for the current backend"""
        if self._loading:
            return

        self._loading = True
        try:
            manager = self.backend_managers.get(self.current_backend)
            if not manager:
                profiles = []
            else:
                # Run the blocking operation in a thread
                profiles = await asyncio.to_thread(manager.list_profiles)

            # Update UI from main thread
            self._update_profile_display(profiles)
        except Exception as e:
            logger.error(f"Error loading profiles: {e}")
            self._update_profile_display([])
        finally:
            self._loading = False

    # Remove the on_worker_state_changed method as it's no longer needed

    def _update_profile_display(self, profiles: List[Dict[str, Any]]) -> None:
        """Update the profile table and selectors"""
        self.profiles_data = profiles

        # Update table
        table = self.query_one("#profile-table", DataTable)
        # Rebuilding moves the cursor to row 0 before the key-based restore
        # below puts it back; declaring the rebuild keeps that transient from
        # being read as a selection (DataTableClickSelectMixin).
        with self.repopulating_table(table):
            table.clear()

            # Update test profile selector
            test_select = self.query_one("#test-profile-select", Select)
            test_options = []

            for profile in profiles:
                # Add to table
                table.add_row(
                    profile["name"],
                    profile["display_name"],
                    profile["language"],
                    profile["created_at"][:10]
                    if len(profile["created_at"]) > 10
                    else profile["created_at"],
                    ", ".join(profile["tags"][:2]) if profile["tags"] else "",
                )

                # Add to test selector
                test_options.append((profile["display_name"], profile["name"]))

            # Update test selector
            test_select.set_options(test_options)

            # Update status
            backend_status = self.query_one("#backend-status", Static)
            backend_status.update(f"[green]{len(profiles)} profiles[/green]")

            # Reset selection
            self.selected_profile = None
            self._update_button_states()

    def on_data_table_row_selected(self, event: DataTable.RowSelected) -> None:
        """Handle profile selection"""
        if event.row_key is not None and event.row_key.value is not None:
            row_index = int(event.row_key.value)
            if 0 <= row_index < len(self.profiles_data):
                profile = self.profiles_data[row_index]
                self.selected_profile = profile["name"]
                self._show_profile_details(profile)
                self._update_button_states()

    def _show_profile_details(self, profile: Dict[str, Any]) -> None:
        """Display detailed profile information"""
        details = self.query_one("#profile-details", Static)

        details_text = f"""[bold]{profile["display_name"]}[/bold]
Name: {profile["name"]}
Language: {profile["language"]}
Created: {profile["created_at"]}
Backend: {profile.get("backend", self.current_backend)}
Tags: {", ".join(profile["tags"]) if profile["tags"] else "None"}

[dim]Description:[/dim]
{profile["description"] if profile["description"] else "No description"}
"""

        if profile.get("audio_duration"):
            details_text += f"\nAudio Duration: {profile['audio_duration']:.1f}s"

        if profile.get("watermarked"):
            details_text += "\n[yellow]⚠️ Audio includes watermark[/yellow]"

        details.update(details_text)

        # Expand details if collapsed
        details_container = self.query_one("#profile-details-container", Collapsible)
        if details_container.collapsed:
            details_container.collapsed = False

    def _update_button_states(self) -> None:
        """Update button states based on selection"""
        has_selection = self.selected_profile is not None

        manager = self.backend_managers.get(self.current_backend)
        self.query_one("#edit-profile-btn", Button).disabled = not (
            has_selection and callable(getattr(manager, "update_profile", None))
        )
        self.query_one("#delete-profile-btn", Button).disabled = not (
            has_selection and manager is not None
        )
        self.query_one("#export-profile-btn", Button).disabled = not (
            has_selection and manager is not None
        )

    def _reset_backend_to_higgs(self) -> None:
        """Reset backend select to higgs"""
        try:
            backend_select = self.query_one("#backend-select", Select)
            backend_select.value = "higgs"
            self.current_backend = "higgs"
        except Exception as e:
            logger.error(f"Failed to reset backend: {e}")

    async def on_select_changed(self, event: Select.Changed) -> None:
        """Handle backend selection change"""
        if event.select.id == "backend-select":
            self.current_backend = event.value
            if event.value == "gpt-sovits":
                self.notify("GPT-SoVITS support coming soon!", severity="information")
                # Reset to previous backend
                await self.call_after_refresh(self._reset_backend_to_higgs)
            else:
                self._load_profiles()

    async def on_button_pressed(self, event: Button.Pressed) -> None:
        """Handle button presses"""
        button_id = event.button.id

        if button_id == "close-btn":
            # Nothing to pop: this is a view. The rail is how you leave.
            self._return_to_playground()

        elif button_id == "new-profile-btn":
            await self._create_new_profile()

        elif button_id == "edit-profile-btn":
            await self._edit_profile()

        elif button_id == "delete-profile-btn":
            await self._delete_profile()

        elif button_id == "export-profile-btn":
            await self._export_profile()

        elif button_id == "import-profile-btn":
            await self._import_profile()

        elif button_id == "refresh-btn":
            self._load_profiles()

        elif button_id == "test-generate-btn":
            await self._test_generate_voice()

        elif button_id == "test-play-btn":
            await self._test_play_audio()

        elif button_id == "test-save-btn":
            await self._test_save_audio()

    async def _create_new_profile(self) -> None:
        """Create a new voice profile"""

        backend = self.current_backend
        manager = self.backend_managers.get(backend)
        if manager is None:
            self.notify("Select an available voice backend", severity="warning")
            return

        def handle_audio_selection(path: Optional[Path]) -> None:
            if path is None:
                return
            from ..Widgets.voice_profile_dialog import VoiceProfileDialog

            def handle_profile_data(data: Dict[str, Any]) -> None:
                arguments = {
                    "profile_name": data["name"],
                    "reference_audio_path": str(path),
                    "display_name": data["display_name"],
                    "language": data["language"],
                    "description": data["description"],
                    "tags": data["tags"],
                }
                if backend == "omnivoice":
                    arguments["reference_text"] = data["reference_text"]
                self._spawn_action(
                    self._create_profile_off_thread(manager, arguments),
                    "voice_cloning_create_profile",
                )

            self.app.push_screen(
                VoiceProfileDialog(
                    str(path),
                    on_submit=handle_profile_data,
                    request_reference_text=backend == "omnivoice",
                )
            )

        self.app.push_screen(
            FileOpen(
                title="Select Reference Audio",
                filters=Filters(
                    (
                        "Audio Files",
                        lambda p: (
                            p.suffix.lower()
                            in {".wav", ".mp3", ".flac", ".ogg", ".m4a", ".aac"}
                        ),
                    ),
                    ("All Files", lambda p: True),
                ),
            ),
            handle_audio_selection,
        )

    async def _edit_profile(self) -> None:
        """Open the supported metadata fields for the selected stored profile."""
        from ..Widgets.voice_profile_dialog import VoiceProfileDialog

        backend = self.current_backend
        manager = self.backend_managers.get(backend)
        name = self.selected_profile
        if not name or not callable(getattr(manager, "update_profile", None)):
            return
        try:
            profile = await asyncio.to_thread(manager.get_profile, name)
        except Exception as exc:
            if self.is_mounted:
                self.notify(
                    f"Failed to load voice profile: {exc}",
                    severity="error",
                    markup=False,
                )
            return
        if not self.is_mounted:
            return
        if profile is None:
            self.notify("The selected voice profile is unavailable", severity="warning")
            return

        def save(data: Dict[str, Any]) -> None:
            changes = {
                field: data[field]
                for field in ("display_name", "language", "description")
            }
            if backend != "omnivoice":
                changes["tags"] = data["tags"]
            self._spawn_action(
                self._run_profile_action(
                    manager.update_profile, name, refresh=True, **changes
                ),
                "voice_cloning_edit_profile",
            )

        self.app.push_screen(
            VoiceProfileDialog(
                profile.get("reference_audio") or "",
                profile_data={**profile, "name": name},
                on_submit=save,
                supports_tags=backend != "omnivoice",
            )
        )

    async def _delete_profile(self) -> None:
        """Delete selected profile"""
        if not self.selected_profile:
            return

        # TASK-32892: this used to define a throwaway `ModalScreen` here whose
        # `compose` read `self.selected_profile` -- `self` being the MODAL, not
        # this window, so the dialog raised `AttributeError` in compose and the
        # Delete action could never show its confirmation. The shared dialog
        # takes the name as a constructed value (and renders it with markup
        # OFF, so a profile called `[old] voice` names itself correctly).
        from tldw_chatbook.Widgets.confirmation_dialog import ConfirmationDialog

        # Qodo review of PR #2799: the first cut of this fix awaited
        # `app.push_screen_wait`, which raises `NoActiveWorker` unless it runs
        # inside a Textual worker -- and NEITHER caller is one
        # (`on_button_pressed` runs on the message pump; `action_delete_profile`
        # spawns a bare `asyncio.create_task`). That just swapped the compose
        # `AttributeError` for a push-time `NoActiveWorker`: still no dialog,
        # still no delete. The callback form has no worker requirement and is
        # what every other dialog in this module already uses.
        #
        # The name is bound HERE, not re-read in the callback: the prompt names
        # one profile and the irreversible half must delete that same one even
        # if the table selection moves while the dialog is up.
        profile = self.selected_profile

        def _on_confirmed(confirmed: Optional[bool]) -> None:
            if not confirmed:
                return
            manager = self.backend_managers.get(self.current_backend)
            if not manager:
                return
            success, message = manager.delete_profile(profile)
            if success:
                self.notify(message, severity="information")
                self._load_profiles()
            else:
                self.notify(message, severity="error")

        self.app.push_screen(
            ConfirmationDialog(
                title="Delete Profile",
                message=f"Delete profile '{profile}'?",
                confirm_label="Delete",
            ),
            _on_confirmed,
        )

    async def _export_profile(self) -> None:
        """Export selected profile"""
        name = self.selected_profile
        manager = self.backend_managers.get(self.current_backend)
        if not name or manager is None:
            return

        def handle_export_path(path: Optional[Path]) -> None:
            if path is not None:
                self._spawn_action(
                    self._run_profile_action(manager.export_profile, name, str(path)),
                    "voice_cloning_export_package",
                )

        self.app.push_screen(
            EnhancedSelectDirectory(
                title="Select Export Directory", context="voice_profile_export"
            ),
            handle_export_path,
        )

    async def _import_profile(self) -> None:
        """Import a selected profile package with the manager that opened the picker."""
        manager = self.backend_managers.get(self.current_backend)
        if manager is None:
            self.notify("Select an available voice backend", severity="warning")
            return

        def handle_import_selection(path: Optional[Path]) -> None:
            if path is not None:
                self._spawn_action(
                    self._run_profile_action(
                        manager.import_profile, str(path), overwrite=False, refresh=True
                    ),
                    "voice_cloning_import_package",
                )

        self.app.push_screen(
            FileOpen(
                title="Select Profile Package",
                filters=Filters(
                    ("Profile Files", lambda p: p.name == "profile.json" or p.is_dir())
                ),
            ),
            handle_import_selection,
        )

    async def _run_profile_action(
        self, operation, *args, refresh=False, **kwargs
    ) -> None:
        """Keep manager file work off the UI loop and refresh the visible list on success."""
        success, message = await asyncio.to_thread(operation, *args, **kwargs)
        if not self.is_mounted:
            return
        self.notify(
            message, severity="information" if success else "error", markup=False
        )
        if success and refresh:
            self._load_profiles()

    async def _create_profile_off_thread(
        self, manager: VoiceManagerBase, create_kwargs: Dict[str, Any]
    ) -> None:
        """Create a profile on a worker thread, then report on the UI thread.

        Args:
            manager: The current backend's voice manager.
            create_kwargs: Keyword arguments for ``manager.create_profile``.
        """
        await self._run_profile_action(
            manager.create_profile, refresh=True, **create_kwargs
        )

    async def _test_generate_voice(self) -> None:
        """Generate test audio with selected profile"""
        test_profile = self.query_one("#test-profile-select", Select).value
        test_text = self.query_one("#test-text-input", TextArea).text

        if not test_profile:
            self.notify("Please select a profile", severity="warning")
            return

        if not test_text.strip():
            self.notify("Please enter test text", severity="warning")
            return

        # Log to test log
        test_log = self.query_one("#test-log", RichLog)
        # `escape_markup`: `#test-log` is `markup=True`, so
        # `RichLog._make_renderable` runs `Text.from_markup` over this line.
        # `test_profile` is a user-chosen voice-profile name -- "Bob [v2]"
        # loses that segment silently, and a name containing "[/" raises
        # `MarkupError` out of a method with no handler, reached from a bare
        # `asyncio.create_task`, so the Test-voice button would just do
        # nothing at all.
        test_log.write(
            f"[yellow]Generating with profile "
            f"'{escape_markup(test_profile)}'...[/yellow]"
        )

        # Post TTS generation event
        # The actual generation will be handled by the STTS event handler
        # Each cloning backend synthesizes its own profiles; OmniVoice's need
        # its transcript-aware loader, never Chatterbox's.
        provider = (
            self.current_backend
            if self.current_backend in {"higgs", "chatterbox", "omnivoice"}
            else "chatterbox"
        )

        # For profile-based voices, format as "profile:name"
        voice = f"profile:{test_profile}"

        event = STTSPlaygroundGenerateEvent(
            STTSPlaygroundRequest(
                operation_id=str(uuid4()),
                provider_id=provider,
                model_id="default",
                text=test_text,
                voice_id=voice,
                response_format="mp3",
                speed=1.0,
                options={"source": "voice_cloning_test"},
            )
        )

        # Post the event to be handled by the main app
        self.app.post_message(event)

        test_log.write("[green]Generation request sent![/green]")

        # Enable play button (actual audio will be handled by STTS handler)
        self.query_one("#test-play-btn", Button).disabled = False

    async def _test_play_audio(self) -> None:
        """Play the generated test audio"""
        # This would be handled by the main STTS audio player
        self.notify(
            "Use the main TTS Playground to play generated audio",
            severity="information",
        )

    async def _test_save_audio(self) -> None:
        """Save the generated test audio"""
        # This would be handled by the main STTS export functionality
        self.notify(
            "Use the main TTS Playground to save generated audio",
            severity="information",
        )

    def _return_to_playground(self) -> None:
        """Switch the Speech destination back to its default view.

        The window used to `pop_screen()` here. Inside a frame there is no
        screen to pop, and doing it anyway would dismiss the whole Speech
        destination.
        """
        window = getattr(self, "parent", None)
        while window is not None and not hasattr(window, "current_view"):
            window = getattr(window, "parent", None)
        if window is not None:
            window.current_view = "playground"

    def _spawn_action(self, coroutine: Any, name: str) -> Any:
        """Start an action coroutine as a Textual worker owned by this widget.

        task-19561: every caller below used a bare `asyncio.create_task`,
        whose result the event loop holds only weakly -- so a garbage
        collection between the keypress and the first await could discard
        the task outright.

        Tier-2 review S20: a strong reference was only half the problem.
        `asyncio.create_task` puts the coroutine OUTSIDE Textual's worker
        registry, and this file has no `on_unmount`, so nothing cancelled a
        live action when the screen went away. Several of these coroutines
        park on `push_screen_wait` (a file picker, a confirm dialog) and
        then touch the DOM on resume -- `_delete_profile` does exactly that
        -- so navigating away mid-dialog resumed them against a detached
        tree and the resulting `NoMatches`/`NoScreen` landed in asyncio's
        default exception handler, i.e. nowhere the user or the logs would
        show it. `run_worker` solves both: `Widget._on_unmount` calls
        `workers.cancel_node(self)`, and the worker machinery reports a
        failure instead of swallowing it. `exit_on_error=False` because
        these are recoverable user actions, not invariants -- the
        `run_worker` default would turn a failed export into an app exit.
        Not `exclusive=True`: an import and a voice test are independent,
        and cancelling one from the other is not the intent.
        """
        return self.run_worker(
            coroutine,
            name=name,
            group="voice-cloning-actions",
            exit_on_error=False,
        )

    def action_new_profile(self) -> None:
        """Create new profile action"""
        self._spawn_action(self._create_new_profile(), "voice_cloning_new_profile")

    def action_delete_profile(self) -> None:
        """Delete profile action"""
        if self.selected_profile:
            self._spawn_action(self._delete_profile(), "voice_cloning_delete_profile")

    def action_export_profile(self) -> None:
        """Export profile action"""
        if self.selected_profile:
            self._spawn_action(self._export_profile(), "voice_cloning_export_profile")

    def action_import_profile(self) -> None:
        """Import profile action"""
        self._spawn_action(self._import_profile(), "voice_cloning_import_profile")

    def action_test_voice(self) -> None:
        """Test voice action"""
        self._spawn_action(self._test_generate_voice(), "voice_cloning_test_voice")

    def action_refresh(self) -> None:
        """Refresh profiles"""
        self._load_profiles()


#
# End of Voice_Cloning_Window.py
#######################################################################################################################
