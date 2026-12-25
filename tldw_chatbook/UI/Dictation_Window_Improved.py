# Dictation_Window_Improved.py
"""
Improved dictation interface with privacy settings and better error handling.
"""

from typing import List, Dict, Any, Callable
from pathlib import Path
from datetime import datetime
import asyncio
import re
import threading
import time
from textual.app import ComposeResult
from textual.containers import Horizontal, Vertical, ScrollableContainer, Container
from textual.widgets import (
    Label,
    Button,
    TextArea,
    Select,
    Input,
    Static,
    Switch,
    Collapsible,
)
from textual.widget import Widget
from textual.reactive import reactive
from textual.binding import Binding
from loguru import logger

# Local imports
from ..config import (
    get_cli_setting,
    get_user_data_dir,
    save_settings_to_cli_config,
)
from ..Audio.dictation_service_lazy import (
    LANGUAGE_ENFORCING_PROVIDERS,
    DictationState,
    LazyLiveDictationService,
)
from ..Event_Handlers.Audio_Events import VoiceCommandEvent
from ..Utils.log_sanitizer import sanitize_trace_credentials_v3
from ..Widgets.audio_troubleshooting_dialog import AudioTroubleshootingDialog
from ..Utils.prune_safe_select import PruneSafeMountMixin


# task-15470: `_persist_settings` used to write straight to config.toml --
# 6-9 sequential `save_setting_to_cli_config` calls, each its own full
# read+atomic-rewrite+cache-reload cycle -- and the buffer-duration input
# fired it on every keystroke that happened to parse. This debounce
# coalesces a burst of edits (a typed duration, several switch flips) into
# one batched write, dispatched off the event loop; `on_unmount` flushes any
# pending write so an edit immediately followed by navigating away or
# quitting is not lost.
DICTATION_SETTINGS_SAVE_DEBOUNCE_SECONDS = 0.6


def dictation_export_directory() -> Path:
    """Return the active user's directory for requested Dictation exports.

    Returns:
        The profile-owned Dictation export directory.
    """
    return get_user_data_dir() / "exports" / "dictation"


_PAUSED_STATUS = "Paused · microphone stays open, new speech is ignored"


def _short_reason(error: Exception) -> str:
    """One short line of an engine error, without the parts likely to be secret.

    A connection error quotes the request URL, which may carry a key, and a
    refused request can quote a whole page. Paths, addresses and `name=value`
    parts are dropped, so the status keeps its four rows.
    """
    # Cut first: this runs on the UI thread, and the patterns are slow on a
    # long unbroken line from a remote server.
    text = str(error).strip().split("\n", 1)[0][:500]
    text = re.sub(r"\S*[/\\@=]\S*", "…", sanitize_trace_credentials_v3(text))
    text = " ".join(text.split()).rstrip(".")
    if not any(char.isalnum() for char in text):
        return "no reason given"
    return text if len(text) <= 80 else f"{text[:79]}…"


class _DictationActionButton(Button):
    """Activate focused Dictation controls with Space and inherited Enter."""

    BINDINGS = [Binding("space", "press", "Press button", show=False)]


class ImprovedDictationWindow(PruneSafeMountMixin, Widget):
    """
    Improved dictation interface with:
    - Privacy-first settings
    - Better error handling
    - Lazy initialization
    - Resource optimization
    """

    BINDINGS = [
        Binding("ctrl+d", "toggle_dictation", "Start/Stop Dictation"),
        Binding("ctrl+p", "pause_dictation", "Pause/Resume"),
        Binding("ctrl+e", "export_transcript", "Export Transcript"),
        Binding("ctrl+c", "copy_transcript", "Copy to Clipboard"),
        Binding("ctrl+shift+c", "clear_transcript", "Clear Transcript"),
        Binding("f1", "show_help", "Help"),
    ]

    DEFAULT_CSS = """
    /* `1fr`, not `100%`. A percentage height is measured against the
       parent and ignores siblings, so the container claimed a full
       viewport's worth beside the Lab chrome and everything below it was
       squeezed: the transcript -- the thing this view exists to show --
       measured FOUR rows of 26, starting at y=24, which is where the
       viewport ends. */
    ImprovedDictationWindow {
        height: 1fr;
        width: 100%;
    }

    .dictation-container {
        height: 1fr;
        layout: vertical;
    }
    
    .dictation-header {
        height: auto;
        padding: 1;
        border-bottom: solid $surface;
    }
    
    .dictation-content {
        height: 1fr;
        layout: horizontal;
    }

    /* The status readouts are a few lines of text, but the container had no
       height, so it split the body with the content: measured at 200x60,
       the header and status took 30 of 54 rows and the transcript -- the
       thing this view exists to show -- got 10. */
    #status-container {
        height: auto;
        max-height: 4;
    }
    
    .transcript-area {
        width: 2fr;
        padding: 1;
        border-right: solid $surface;
    }
    
    .transcript-display {
        height: 1fr;
        padding: 1;
        border: round $surface;
        background: $boost;
    }
    
    .dictation-sidebar {
        width: 1fr;
        padding: 1;
        overflow-y: auto;
    }
    
    .control-section {
        margin-bottom: 2;
    }
    
    .section-title {
        text-style: bold;
        margin-bottom: 1;
    }
    
    /* One line, not a block. Measured on the running screen: this rendered
       as a padded, bordered, full-background box FOUR rows tall, and there
       are two of them -- 8 of a 26-row viewport spent on notices, while 30
       of 34 controls sat below the fold. State is carried by the text and a
       foreground colour instead. */
    .privacy-notice {
        height: 1;
        padding: 0;
        margin: 0;
        border: none;
        background: transparent;
        color: $warning;
    }

    .privacy-enabled {
        background: transparent;
        border: none;
        color: $success;
    }
    
    /* The container clips at four rows: padding, margin and a border left one
       for the text, so a wrapped message lost its second line. */
    .error-message {
        height: auto;
        background: $error;
        padding: 0 1;
    }
    
    .initialization-status {
        height: auto;
        padding: 0 1;
    }
    
    .status-ready {
        background: $success;
    }
    
    .status-error {
        background: $error;
        border: solid $error-darken-1;
    }
    
    .buffer-config {
        margin-top: 1;
    }
    
    .help-text {
        color: $text-muted;
        text-style: italic;
    }
    """

    # Reactive attributes
    is_dictating = reactive(False)
    is_initialized = reactive(False)
    initialization_error = reactive("")
    transcript_text = reactive("")
    word_count = reactive(0)
    duration = reactive(0.0)
    dictation_state = reactive(DictationState.IDLE)

    def __init__(self):
        """Initialize improved dictation window."""
        super().__init__()

        # Lazy service - not initialized until needed
        self.dictation_service = None
        self._retired = False
        self._listening_status = ""
        # An engine error the UI has not shown yet, and what Stop made of it.
        self._segment_error: Exception | None = None
        self._lost_speech = ""
        self._capture_generation = 0
        self._confirmed_provider: str | None = None
        self._checking_route = False

        # Transcript management
        self.transcript_segments = []

        # Settings
        self.settings = self._load_settings()
        if self.settings["provider"] not in dict(self._get_provider_options()).values():
            # Obsolete or remote saved picks must never override local-only mode.
            self.settings["provider"] = "auto"

        # task-15470: debounce state for `_persist_settings` -- see
        # `DICTATION_SETTINGS_SAVE_DEBOUNCE_SECONDS`.
        self._settings_save_timer = None
        self._settings_dirty = False
        self._settings_persist_worker = None
        # Textual posts `Changed` when a Switch or Input is created with a
        # value, and every one of those handlers persists settings -- so
        # merely opening this view wrote a [dictation] section, privacy
        # included, that the user never asked for. The flag is cleared after
        # the first refresh, by which point the mount-time events have been
        # delivered; anything after that is a real edit. Set here, not in
        # `on_mount`, which a pane removed mid-mount never runs (TASK-48551).
        self._settings_are_mounting = True

        # Start time tracking
        self._start_time = None

    def compose(self) -> ComposeResult:
        """Compose the improved dictation UI."""
        with Vertical(classes="dictation-container"):
            # Header
            with Horizontal(classes="dictation-header"):
                yield Label("🎤 Live Dictation", classes="section-title")
                yield Label(
                    "Press Ctrl+D to start/stop • F1 for help", classes="help-text"
                )

            # Status/Error area
            yield Container(id="status-container")

            # Main content area
            with Horizontal(classes="dictation-content"):
                # Transcript area
                with Vertical(classes="transcript-area"):
                    yield Label("Transcript", classes="section-title")
                    yield TextArea(
                        id="transcript-display",
                        classes="transcript-display",
                        read_only=True,
                    )

                    # Control buttons
                    with Horizontal():
                        yield _DictationActionButton(
                            "🎤 Start Dictation",
                            id="dictation-toggle-btn",
                            variant="primary",
                        )
                        yield _DictationActionButton(
                            "⏸️ Pause", id="dictation-pause-btn", disabled=True
                        )
                        yield _DictationActionButton(
                            "🗑️ Clear", id="dictation-clear-btn"
                        )
                        yield _DictationActionButton(
                            "🔧 Troubleshoot", id="troubleshoot-btn"
                        )

                # Sidebar
                with ScrollableContainer(classes="dictation-sidebar"):
                    # Privacy Settings
                    with Collapsible(title="🔒 Privacy Settings", collapsed=False):
                        with Vertical(classes="control-section"):
                            # Privacy status
                            yield Static(
                                self._get_privacy_status_text(),
                                classes="privacy-notice",
                                id="privacy-status",
                            )

                            # "Save transcription history" was here. It
                            # persisted a setting and nothing else:
                            # `_add_to_history` was a `pass` stub, so no
                            # transcript was ever recorded, and the History
                            # list it implied was composed only if the
                            # setting had been on at mount. A switch telling
                            # the user their speech is being kept, when it
                            # is not, is a privacy claim the code did not
                            # honour -- removed rather than left as a
                            # control that does nothing. See task-1331.

                            yield Switch(
                                value=self.settings["privacy"]["local_only"],
                                id="local-only-switch",
                            )
                            yield Label("Local processing only (privacy mode)")

                            yield Switch(
                                value=self.settings["privacy"]["auto_clear_buffer"],
                                id="auto-clear-switch",
                            )
                            yield Label("Auto-clear audio buffer")

                    # Transcription Settings
                    with Collapsible(title="⚙️ Transcription Settings"):
                        with Vertical(classes="control-section"):
                            # Language selection
                            yield Label("Language:")
                            yield Select(
                                options=[
                                    ("English", "en"),
                                    ("Spanish", "es"),
                                    ("French", "fr"),
                                    ("German", "de"),
                                    ("Italian", "it"),
                                    ("Portuguese", "pt"),
                                    ("Russian", "ru"),
                                    ("Chinese", "zh"),
                                    ("Japanese", "ja"),
                                    ("Korean", "ko"),
                                ],
                                value=self.settings.get("language")
                                or "en",  # Ensure never None
                                id="language-select",
                                allow_blank=False,
                            )

                            # Provider selection (filtered by privacy mode)
                            yield Label("Provider:")
                            yield Select(
                                options=self._get_provider_options(),
                                value=self.settings.get("provider")
                                or "auto",  # Ensure never None
                                id="provider-select",
                                allow_blank=False,
                            )

                            # Options
                            yield Switch(
                                value=self.settings.get("punctuation", True),
                                id="punctuation-switch",
                            )
                            yield Label("Auto punctuation")

                            yield Switch(
                                value=self.settings.get("commands", True),
                                id="commands-switch",
                            )
                            yield Label("Voice commands")

                    # Performance Settings
                    with Collapsible(title="🚀 Performance", collapsed=True):
                        with Vertical(classes="control-section"):
                            yield Label("Buffer Duration (ms):")
                            yield Input(
                                value=str(self.settings.get("buffer_duration_ms", 500)),
                                id="buffer-duration-input",
                                type="integer",
                            )
                            yield Static(
                                "Lower = more responsive, Higher = more stable",
                                classes="help-text",
                            )

                    # Statistics
                    with Vertical(classes="control-section"):
                        yield Label("Statistics", classes="section-title")
                        with Vertical(id="stats-display", classes="stats-display"):
                            yield Static("Words: 0", id="word-count")
                            yield Static("Duration: 0:00", id="duration-display")
                            yield Static("Speed: 0 WPM", id="speed-display")
                            yield Static("State: Idle", id="state-display")

                    # Export section
                    with Vertical(classes="control-section"):
                        yield Label("Export", classes="section-title")
                        yield _DictationActionButton(
                            "📋 Copy to Clipboard", id="copy-button"
                        )
                        yield _DictationActionButton(
                            "💾 Save as Text", id="save-text-button"
                        )
                        yield _DictationActionButton(
                            "📝 Save as Markdown", id="save-md-button"
                        )

    def on_mount(self):
        """Initialize on mount."""
        self.call_after_refresh(self._finish_mounting)

        # Update UI based on settings
        self._update_privacy_ui()
        self._show_requested_route()

    def _get_privacy_status_text(self) -> str:
        """Distinguish the requested policy from an acknowledged route."""
        if self._confirmed_provider is not None:
            return (
                "Remote audio"
                if self._confirmed_provider == "remote-whisper"
                else "Local audio"
            )
        return "Unverified"

    def _get_provider_options(self) -> List[tuple]:
        """Get provider options based on privacy settings."""
        options = [
            ("Auto (Local)", "auto"),
            ("Parakeet MLX", "parakeet-mlx"),
            ("Faster Whisper", "faster-whisper"),
            ("Lightning Whisper", "lightning-whisper-mlx"),
        ]
        if not self.settings["privacy"]["local_only"]:
            options.append(("Remote Whisper (sends audio)", "remote-whisper"))
        return options

    def _initialize_service(self) -> bool:
        """Initialize dictation service lazily."""
        if self.dictation_service is not None:
            return True

        try:
            # Show initialization status
            self._show_status("Initializing dictation service...", "info")

            # Create service with current settings
            self.dictation_service = LazyLiveDictationService(
                transcription_provider=self.settings.get("provider", "auto"),
                transcription_model=self.settings.get("model"),
                language=self.settings.get("language", "en"),
                enable_punctuation=self.settings.get("punctuation", True),
                enable_commands=self.settings.get("commands", True),
            )

            # Apply privacy settings
            self.dictation_service.update_privacy_settings(
                self.settings["privacy"], persist=False
            )

            # Set buffer duration
            buffer_ms = self.settings.get("buffer_duration_ms", 500)
            self.dictation_service.set_buffer_duration(buffer_ms)

            self.is_initialized = True
            return True

        except Exception as e:
            self.is_initialized = False
            self.dictation_service = None
            self.initialization_error = type(e).__name__
            self._show_status("Capture blocked. Check provider setup and retry.")
            logger.error("Dictation initialization failed: {}", type(e).__name__)
            return False

    def _show_status(self, message: str, level: str = "info"):
        """Show status message in UI."""
        status_container = self.query_one("#status-container", Container)
        status_container.remove_children()

        if level == "error":
            status_container.mount(
                Static(message, classes="error-message", markup=False)
            )
        elif level == "success":
            status_container.mount(
                Static(
                    message,
                    classes="initialization-status status-ready",
                    markup=False,
                )
            )
        else:
            status_container.mount(
                Static(message, classes="initialization-status", markup=False)
            )

    def on_button_pressed(self, event: Button.Pressed) -> None:
        """Handle button presses."""
        button_id = event.button.id

        if button_id == "dictation-toggle-btn":
            self.action_toggle_dictation()
        elif button_id == "dictation-pause-btn":
            self.action_pause_dictation()
        elif button_id == "dictation-clear-btn":
            self.action_clear_transcript()
        elif button_id == "troubleshoot-btn":
            self._show_troubleshooting()
        elif button_id == "copy-button":
            self.action_copy_transcript()
        elif button_id == "save-text-button":
            self._export_as_text()
        elif button_id == "save-md-button":
            self._export_as_markdown()
        else:
            return
        # STTS forwards bubbled presses to its active child; handled actions
        # already ran here and must not be delivered a second time.
        event.stop()

    def _finish_mounting(self) -> None:
        """Stop treating control changes as mount noise."""
        self._settings_are_mounting = False

    def _persist_settings(self) -> None:
        """Schedule a debounced settings save unless controls are mounting.

        The single gate. Handlers call this rather than `_save_settings`
        directly, so a new handler cannot reintroduce the write-on-open by
        forgetting to check. task-15470: this used to call `_save_settings()`
        directly and synchronously -- 6-9 sequential config.toml
        read-rewrite-reload cycles on the event loop, and the
        buffer-duration input called it once per parsing keystroke. It now
        only marks settings dirty and (re)arms a debounce timer; the actual
        write is one batched atomic mutation, dispatched off the loop by
        `_flush_settings_after_debounce`. `on_unmount` force-flushes any
        pending write.
        """
        if getattr(self, "_settings_are_mounting", False):
            return
        self._settings_dirty = True
        if self._settings_save_timer is not None:
            self._settings_save_timer.stop()
        self._settings_save_timer = self.set_timer(
            DICTATION_SETTINGS_SAVE_DEBOUNCE_SECONDS,
            self._flush_settings_after_debounce,
        )

    def _flush_settings_after_debounce(self) -> None:
        """Debounce timer callback: hand the actual write to a worker."""
        self._settings_save_timer = None
        self._settings_persist_worker = self.run_worker(
            self._persist_settings_off_loop(),
            exclusive=True,
            group="dictation-settings-persist",
        )

    async def _persist_settings_off_loop(self) -> None:
        """Write settings on a worker thread, off the event loop.

        Snapshots `self.settings` here, on the main thread, before handing
        the write to `to_thread` -- a further keystroke/switch can still
        arrive and mutate `self.settings` while this write is in flight, and
        it must not race the worker thread's read of that same dict.

        Clears `_settings_dirty` immediately after taking the snapshot, NOT
        after the write completes (review round, task-15470): the awaited
        `to_thread` call below yields to the event loop, and a further edit
        can land while this write is still in flight. Clearing dirty only
        after the write finished would blindly stamp it False again on
        completion -- clobbering the True a mid-flight edit had just set --
        so a quit landing before that edit's own new debounce timer fires
        would see `dirty=False` and lose it (reproduced: "edit 2 LOST").
        Clearing right here instead means the dirty flag always answers
        "is there an edit newer than the snapshot this worker is holding",
        which a mid-flight edit correctly flips back to True.
        """
        snapshot = self._settings_snapshot()
        self._settings_dirty = False
        await asyncio.to_thread(self._write_settings_snapshot, snapshot)

    def cleanup(self) -> None:
        """Retire this foreground capture without waiting for transcription."""
        if self._retired:
            return
        # Revoke saved callback references before abandon can notify, and before
        # on_unmount yields to a pending settings write.
        self._retired = True
        self.is_dictating = False
        self._release_capture()

    def _release_capture(self) -> None:
        """Detach callbacks before retiring an old route or closing the view."""
        service = self.dictation_service
        if service is None:
            return
        for callback in (
            "on_partial_transcript",
            "on_final_transcript",
            "on_state_change",
            "on_error",
            "on_command",
        ):
            setattr(service, callback, None)
        processor = service.processing_thread
        # A failed Start may own a processor even though is_dictating is False.
        # A completed explicit Stop is already idle and must not stop twice.
        if service.state != DictationState.IDLE or (
            processor is not None and processor.is_alive()
        ):
            service.abandon()

    async def on_unmount(self) -> None:
        """Retire capture and flush a pending debounced settings write.

        Fires both when this view is switched away from (`STTS_Window`'s
        `content_container.remove_children()`) and when the app quits while
        the Dictation view is mounted -- Textual's `App._shutdown` prunes
        every mounted descendant, this widget included. If a debounced
        write is already in flight, waits for it rather than dispatching a
        second writer against the same config file.
        """
        self.cleanup()
        if self._settings_save_timer is not None:
            self._settings_save_timer.stop()
            self._settings_save_timer = None
        worker = self._settings_persist_worker
        if worker is not None and not worker.is_finished:
            try:
                await worker.wait()
            except Exception as error:
                logger.error(
                    "Pending dictation settings write failed: {}",
                    type(error).__name__,
                )
            # Falls through to the dirty re-check below (review round,
            # task-15470) rather than returning here: an edit can land
            # while THIS await was in flight, re-dirtying settings after
            # the awaited worker already took its own snapshot. Returning
            # unconditionally after the wait would silently drop it.
        if self._settings_dirty:
            snapshot = self._settings_snapshot()
            await asyncio.to_thread(self._write_settings_snapshot, snapshot)
            self._settings_dirty = False

    def _route_changed(self) -> None:
        """Stop old capture without flushing queued speech to a previous route."""
        was_active = self.is_dictating
        self._capture_generation += 1
        self._release_capture()
        self.dictation_service = None
        self.is_initialized = False
        self.is_dictating = False
        self._confirmed_provider = None
        self._checking_route = False
        self._reset_capture_controls()
        self._on_state_change(DictationState.IDLE)
        self._persist_settings()
        self._update_privacy_ui()
        self._show_requested_route(was_active)

    @staticmethod
    def _remote_host() -> str:
        """Host only: the configured URL may carry a key in its path or query."""
        from .Wizards.first_run_speech_engine import remote_whisper_host

        remote = get_cli_setting("transcription.remote_whisper", {})
        return remote_whisper_host(remote if isinstance(remote, dict) else {})

    def _show_requested_route(self, was_active: bool = False) -> None:
        """Name the pending request, including a saved remote destination."""
        if was_active and self._lost_speech:
            self._show_status(f"Recording stopped. {self._lost_speech}", "error")
            return
        provider = self.settings["provider"]
        language = self.settings["language"]
        warning = (
            f"Remote Whisper sends audio to {self._remote_host()}"
            if provider == "remote-whisper"
            else f"{provider} (local)"
        )
        stopped = "Recording stopped. " if was_active else ""
        replaces = " and replaces this transcript" if self.transcript_text else ""
        self._show_status(
            f"{stopped}Requested {warning} · {language}. "
            f"Start checks the route before recording{replaces}."
        )

    def on_select_changed(self, event: Select.Changed) -> None:
        """Stage language and provider changes, ignoring stale option resets."""
        field = {"provider-select": "provider", "language-select": "language"}.get(
            event.select.id
        )
        if (
            field
            and isinstance(event.value, str)
            and event.value == event.select.value
            and self.settings[field] != event.value
        ):
            self.settings[field] = event.value
            self._route_changed()

    def on_switch_changed(self, event: Switch.Changed) -> None:
        """Handle switch changes."""
        if event.switch.id == "local-only-switch":
            if self.settings["privacy"]["local_only"] == event.value:
                return
            self.settings["privacy"]["local_only"] = event.value
            provider_select = self.query_one("#provider-select", Select)
            options = self._get_provider_options()
            if self.settings["provider"] not in dict(options).values():
                self.settings["provider"] = "auto"
            provider_select.set_options(options)
            provider_select.value = self.settings["provider"]
            self._route_changed()
        elif event.switch.id == "auto-clear-switch":
            self.settings["privacy"]["auto_clear_buffer"] = event.value
            self._persist_settings()
            if self.dictation_service:
                self.dictation_service.update_privacy_settings(
                    {"auto_clear_buffer": event.value}, persist=False
                )
        elif event.switch.id == "punctuation-switch":
            self.settings["punctuation"] = event.value
            self._persist_settings()
        elif event.switch.id == "commands-switch":
            self.settings["commands"] = event.value
            self._persist_settings()

    def on_input_changed(self, event: Input.Changed) -> None:
        """Handle input changes."""
        if event.input.id == "buffer-duration-input":
            try:
                duration = int(event.value)
                if 100 <= duration <= 2000:
                    self.settings["buffer_duration_ms"] = duration
                    self._persist_settings()
                    if self.dictation_service:
                        self.dictation_service.set_buffer_duration(duration)
            except ValueError:
                pass

    def action_toggle_dictation(self) -> None:
        """Toggle dictation on/off with lazy initialization."""
        if self.is_dictating:
            self._stop_dictation()
        else:
            self._start_dictation()

    def check_action(self, action: str, parameters: tuple[object, ...]) -> bool | None:
        """Leave Ctrl+P to the command palette unless there is something to pause."""
        if action == "pause_dictation" and not self.is_dictating:
            return False
        return super().check_action(action, parameters)

    def action_pause_dictation(self) -> None:
        """Pause or resume dictation."""
        if not self.dictation_service or not self.is_dictating:
            return

        # Check current state to toggle between pause/resume
        if self.dictation_state == DictationState.PAUSED:
            self.dictation_service.resume_dictation()
            pause_btn = self.query_one("#dictation-pause-btn", Button)
            pause_btn.label = "⏸️ Pause"
            self._show_status(self._listening_status, "success")
        else:
            self.dictation_service.pause_dictation()
            pause_btn = self.query_one("#dictation-pause-btn", Button)
            pause_btn.label = "▶️ Resume"
            self._show_status(_PAUSED_STATUS)

    def _start_dictation(self):
        """Start dictation with initialization if needed."""
        if self._retired or self._checking_route:
            return
        provider_select = self.query_one("#provider-select", Select)
        provider = provider_select.value
        language_select = self.query_one("#language-select", Select)
        local_switch = self.query_one("#local-only-switch", Switch)
        language, local_only = language_select.value, local_switch.value
        if (provider, language, local_only) != (
            self.settings["provider"],
            self.settings["language"],
            self.settings["privacy"]["local_only"],
        ):
            self._show_status("Settings pending. Retry Start after the change.")
            return
        # Initialize service if not already done
        if not self._initialize_service():
            return
        service = self.dictation_service

        def confirm() -> str | None:
            try:
                return service.confirm_capture_route(
                    provider=provider, language=language, local_only=local_only
                )
            except Exception as exc:
                logger.warning("Dictation route unverified: {}", type(exc).__name__)
                return None

        if service.needs_transcription_setup:
            self._checking_route = True
            toggle = self.query_one("#dictation-toggle-btn", Button)
            toggle.disabled = True
            self._show_status("Checking transcription route. Microphone off.")

            async def check_before_recording() -> None:
                effective = await asyncio.to_thread(confirm)
                # The page can be torn down during the check, children first.
                if (
                    self._retired
                    or not toggle.is_attached
                    or self.dictation_service is not service
                ):
                    return
                self._checking_route = False
                toggle.disabled = False
                if self.screen is not self.app.screen:
                    self._show_requested_route()
                    return
                # A control can change before its Changed message is handled.
                if (provider, language, local_only) != (
                    provider_select.value,
                    language_select.value,
                    local_switch.value,
                ):
                    return
                self._start_confirmed_capture(effective)

            self.run_worker(
                check_before_recording, group="dictation-route", exclusive=True
            )
            return
        self._start_confirmed_capture(confirm())

    def _start_confirmed_capture(self, effective: str | None) -> None:
        """Open the microphone only for a route acknowledged by its owner."""
        if not effective:
            reason = self.dictation_service.route_block_reason or (
                "This engine could not be checked. See the log, then retry."
            )
            self._release_capture()
            self.dictation_service = None
            self.is_initialized = False
            self._show_status(f"Capture blocked. {reason}")
            return

        self._capture_generation += 1
        self._segment_error = None
        self._lost_speech = ""

        # Update UI
        toggle_btn = self.query_one("#dictation-toggle-btn", Button)
        toggle_btn.label = "🛑 Stop Dictation"
        toggle_btn.variant = "error"

        pause_btn = self.query_one("#dictation-pause-btn", Button)
        pause_btn.disabled = False

        # A retired backend may already hold a callback reference. Bind it to
        # this capture before it crosses the processor/UI thread boundary.
        generation = self._capture_generation

        def current(callback: Callable) -> Callable:
            def publish(*args: Any) -> None:
                if generation == self._capture_generation and not self._retired:
                    callback(*args)

            return publish

        success = self.dictation_service.start_dictation(
            on_partial_transcript=current(self._on_partial_transcript),
            on_final_transcript=current(self._on_final_transcript),
            on_state_change=current(self._on_state_change),
            on_error=current(self._on_error),
            on_command=current(self._on_command),
            save_audio=False,  # Respect privacy settings
        )

        if success:
            self.is_dictating = True
            self._confirmed_provider = effective
            self._update_privacy_ui()
            self._start_time = datetime.now()
            mode = (
                f"Sending audio to {self._remote_host()}"
                if effective == "remote-whisper"
                else "Local audio"
            )
            language = self.settings["language"]
            if language != "en" and effective not in LANGUAGE_ENFORCING_PROVIDERS:
                language = f"{language} not enforced by this engine"
            self._listening_status = f"Listening · {mode} · {effective} · {language}"
            self._show_status(self._listening_status, "success")
        else:
            # A failed service stays in its error state; keep none of it, or
            # the next Start would report a microphone fault as the provider's.
            self._release_capture()
            self.dictation_service = None
            self.is_initialized = False
            why = (
                f". {_short_reason(self._segment_error)}" if self._segment_error else ""
            )
            self._show_status(f"Failed to start dictation{why}", "error")
            # Reset UI
            toggle_btn.label = "🎤 Start Dictation"
            toggle_btn.variant = "primary"
            pause_btn.disabled = True

    def _reset_capture_controls(self) -> None:
        """Restore idle controls after Stop or a route change."""
        toggle_btn = self.query_one("#dictation-toggle-btn", Button)
        toggle_btn.disabled = False
        toggle_btn.label = "🎤 Start Dictation"
        toggle_btn.variant = "primary"

        pause_btn = self.query_one("#dictation-pause-btn", Button)
        pause_btn.disabled = True
        pause_btn.label = "⏸️ Pause"

    def _stop_dictation(self):
        """Stop dictation."""
        if not self.dictation_service:
            return
        result = self.dictation_service.stop_dictation()
        # An error raised while Stop waits, or just before it, has a queued
        # callback that belongs to the old capture and never shows. Say it here.
        if not result.transcription_complete:
            self._lost_speech = (
                "Transcription did not finish in time, so the last words are missing."
            )
        elif self._segment_error is not None:
            self._lost_speech = (
                "Some of the last speech was not transcribed: "
                f"{_short_reason(self._segment_error)}."
            )
        self._capture_generation += 1
        self._confirmed_provider = None
        self._update_privacy_ui()
        self._reset_capture_controls()
        self.is_dictating = False
        # Stop owns the completed result after service privacy cleanup. Queued
        # processor updates from this capture must not overwrite that result.
        self.transcript_text = result.transcript
        self.query_one("#transcript-display", TextArea).load_text(result.transcript)
        self.duration = result.duration
        self.word_count = len(result.transcript.split()) if result.transcript else 0
        self._update_stats()

        # Save to history if enabled

        if self._lost_speech and self.transcript_text:
            self._lost_speech += " Start replaces this transcript."
        self._show_requested_route(was_active=True)

    def _dispatch_dictation_callback(
        self, callback: Callable[..., None], *args: Any
    ) -> bool:
        """Allow publication only on this live widget's UI message loop."""
        generation = self._capture_generation
        if self._retired:
            return False
        if threading.get_ident() != self._thread_id:
            # Nonblocking: explicit Stop may be joining this processor. Re-enter
            # the callback on the UI loop so retirement is checked there too.
            self.call_later(
                self._publish_dictation_callback, generation, callback, args
            )
            return False
        return True

    def _publish_dictation_callback(
        self, generation: int, callback: Callable[..., None], args: tuple[Any, ...]
    ) -> None:
        """Publish a queued update only while its foreground capture still owns it."""
        if self._retired or generation != self._capture_generation:
            return
        callback(*args)

    def _on_partial_transcript(self, text: str):
        """Handle partial transcript updates."""
        if not self._dispatch_dictation_callback(self._on_partial_transcript, text):
            return
        self._update_transcript_display(text, is_partial=True)

    def _on_final_transcript(self, text: str):
        """Handle final transcript segments."""
        if not self._dispatch_dictation_callback(self._on_final_transcript, text):
            return
        self._add_transcript_segment(text)

    def _on_state_change(self, state: str):
        """Handle dictation state changes."""
        if not self._dispatch_dictation_callback(self._on_state_change, state):
            return
        self.dictation_state = state
        state_display = self.query_one("#state-display", Static)
        state_display.update(f"State: {state}")

    def _on_error(self, error: Exception):
        """Handle dictation errors."""
        if threading.get_ident() != self._thread_id or not self.is_dictating:
            self._segment_error = error
        if not self._dispatch_dictation_callback(self._on_error, error):
            return
        if self.is_dictating:
            # Only a segment failed. The route comes first: it must stay visible.
            paused = self.dictation_state == DictationState.PAUSED
            now = _PAUSED_STATUS if paused else self._listening_status
            self._show_status(
                f"{now}. Some speech was not transcribed: {_short_reason(error)}.",
                "error",
            )
            if self._segment_error is error:
                self._segment_error = None
        else:
            self._show_status(f"Error: {_short_reason(error)}", "error")
        logger.error(f"Dictation error: {error}")

    def _on_command(self, command: str):
        """Handle voice commands."""
        if not self._dispatch_dictation_callback(self._on_command, command):
            return
        self.post_message(VoiceCommandEvent(command=command, raw_text=command))
        logger.info(f"Voice command detected: {command}")

    def _update_privacy_ui(self):
        """Update UI based on privacy settings."""
        privacy_status = self.query_one("#privacy-status", Static)
        privacy_status.update(self._get_privacy_status_text())
        privacy_status.set_class(
            self._confirmed_provider not in (None, "remote-whisper"), "privacy-enabled"
        )

    def _show_troubleshooting(self):
        """Show audio troubleshooting dialog."""
        self.app.push_screen(
            AudioTroubleshootingDialog(), callback=self._on_troubleshooting_complete
        )

    def _on_troubleshooting_complete(self, result: bool):
        """Handle troubleshooting dialog completion."""
        if result:
            # The dialog writes only the preferred device. Reloading every
            # setting here could disagree with the visible controls, and then
            # Start would refuse for good.
            lost = ""
            if self.is_dictating:
                self._stop_dictation()
                lost = self._lost_speech
            self._route_changed()
            self._show_status(
                f"Audio settings updated. {lost}".strip(), "error" if lost else "info"
            )

    def action_clear_transcript(self) -> None:
        """Clear the current transcript."""
        try:
            # Clear the display
            transcript_display = self.query_one("#transcript-display", TextArea)
            transcript_display.clear()

            # Clear internal data
            self.transcript_text = ""
            self.word_count = 0
            if self.dictation_service:
                self.dictation_service.transcript_segments = []
                self.dictation_service.current_transcript = ""

            # Update stats
            self._update_stats()

            self.app.notify("Transcript cleared")
        except Exception as e:
            logger.error(f"Error clearing transcript: {e}")

    def action_copy_transcript(self) -> None:
        """Copy transcript to clipboard."""
        try:
            if self.transcript_text:
                import pyperclip

                pyperclip.copy(self.transcript_text)
                self.app.notify(
                    f"Copied {len(self.transcript_text)} characters to clipboard"
                )
            else:
                self.app.notify("No transcript to copy", severity="warning")
        except ImportError:
            # Fallback if pyperclip not available
            self.app.notify("Clipboard not available", severity="error")
        except Exception as e:
            logger.error(f"Error copying transcript: {e}")
            self.app.notify("Failed to copy transcript", severity="error")

    def action_export_transcript(self) -> None:
        """Export transcript to file."""
        if not self.transcript_text:
            self.app.notify("No transcript to export", severity="warning")
            return

        # For now, just save as text
        self._export_as_text()

    def action_show_help(self):
        """Show help dialog."""
        help_text = """
Dictation Help:

Keyboard Shortcuts:
• Ctrl+D: Start/Stop dictation
• Ctrl+P: Pause/Resume while dictating, command palette otherwise
• Ctrl+C: Copy transcript
• Ctrl+E: Export transcript
• Ctrl+Shift+C: Clear transcript

Voice Commands (when enabled):
• "new paragraph": Insert paragraph break
• "new line": Insert line break
• "comma/period/question mark": Insert punctuation
• "clear all": Clear transcript
• "stop dictation": Stop recording

Privacy Settings:
• Local only: microphone audio uses a local engine. Start verifies the route.
• Changing language, provider or privacy stops capture. Start again to record.
• Transcript Storage: Transcripts are not automatically saved unless explicitly exported.
• Auto-clear Buffer: Remove audio data after processing

Performance Tips:
• Lower buffer duration for faster response
• Higher buffer duration for stability
• Use local providers for privacy
        """
        self.app.notify(help_text.strip(), title="Dictation Help", timeout=15)

    def _load_settings(self) -> Dict[str, Any]:
        """Load dictation settings with privacy defaults.

        Normalizes `dictation.provider` on read so a config file saved before
        `_get_provider_options()` was corrected to `"lightning-whisper-mlx"`
        (it used to offer the misspelled `"lightning-whisper"`) still resolves
        to a real dispatch id. This is read-side only -- it does not write
        the normalized value back to config.
        """
        # TASK-22504 follow-up (PR #3089): deferred to this single call site
        # so the stts pre-import route does not pull local_stt_providers at
        # boot (pass ratchet 558); it only runs on a settings read.
        from tldw_chatbook.Utils.local_stt_providers import (  # noqa: PLC0415
            normalize_provider_id,
        )

        settings = {
            "provider": normalize_provider_id(
                get_cli_setting("dictation.provider", "auto") or "auto"
            ),
            "model": get_cli_setting("dictation.model", None),
            "language": get_cli_setting("dictation.language", "en") or "en",
            "punctuation": get_cli_setting("dictation.punctuation", True),
            "commands": get_cli_setting("dictation.commands", True),
            "buffer_duration_ms": get_cli_setting("dictation.buffer_duration_ms", 500)
            or 500,
            "privacy": {
                "local_only": get_cli_setting("dictation.privacy.local_only", True),
                "auto_clear_buffer": get_cli_setting(
                    "dictation.privacy.auto_clear_buffer", True
                ),
            },
        }
        # Ensure no None values for critical settings
        if settings["provider"] is None:
            settings["provider"] = "auto"
        if settings["language"] is None:
            settings["language"] = "en"
        return settings

    def _settings_snapshot(self) -> Dict[str, Any]:
        """Copy the persisted fields off `self.settings`.

        `self.settings` is a plain mutable dict; taking this copy on the
        caller's thread (always the main/event-loop thread -- see
        `_persist_settings_off_loop`) before handing the write to a worker
        thread means the worker never reads `self.settings` directly, so a
        further keystroke/switch arriving while that write is in flight
        cannot race it.
        """
        return {
            "dictation": {
                "provider": self.settings["provider"],
                "model": self.settings.get("model"),
                "language": self.settings["language"],
                "punctuation": self.settings["punctuation"],
                "commands": self.settings["commands"],
                "buffer_duration_ms": self.settings["buffer_duration_ms"],
            },
            "dictation.privacy": dict(self.settings["privacy"]),
        }

    def _write_settings_snapshot(self, snapshot: Dict[str, Any]) -> None:
        """Persist a pre-captured settings snapshot with one atomic write.

        Safe to call from a worker thread: touches only the passed-in
        `snapshot`, never `self.settings`. `save_settings_to_cli_config`
        applies every section/key in `snapshot` under a single config-file
        lock, atomic replace, and cache reload -- the 6-9 sequential
        `save_setting_to_cli_config` calls this replaced each did all three
        independently. Guarded broadly: this now also runs inside a
        `run_worker` coroutine (`_persist_settings_off_loop`), where an
        uncaught exception is fatal to the whole app by default
        (`exit_on_error=True`) -- a config-write hiccup must not crash the
        session.
        """
        try:
            save_settings_to_cli_config(snapshot)
        except Exception:
            logger.error("Failed to persist dictation settings")

    def _save_settings(self):
        """Save dictation settings, synchronously, on this thread.

        Convenience wrapper around `_settings_snapshot` +
        `_write_settings_snapshot` for a caller that is already off the
        event loop (a worker thread via `to_thread`). A caller on the event
        loop that must not block it should go through `_persist_settings`'s
        debounce instead.
        """
        self._write_settings_snapshot(self._settings_snapshot())

    def _update_stats(self):
        """Update statistics display."""
        try:
            # Update word count
            word_count_widget = self.query_one("#word-count", Static)
            word_count_widget.update(f"Words: {self.word_count}")

            # Update duration
            if self._start_time:
                duration = time.time() - self._start_time.timestamp()
                minutes = int(duration // 60)
                seconds = int(duration % 60)
                duration_widget = self.query_one("#duration-display", Static)
                duration_widget.update(f"Duration: {minutes}:{seconds:02d}")

                # Update speed
                if duration > 0:
                    wpm = int((self.word_count / duration) * 60)
                    speed_widget = self.query_one("#speed-display", Static)
                    speed_widget.update(f"Speed: {wpm} WPM")

            # Update state
            state_widget = self.query_one("#state-display", Static)
            state_widget.update(f"State: {self.dictation_state}")

        except Exception as e:
            logger.debug(f"Error updating stats: {e}")

    def _update_transcript_display(self, text: str, is_partial: bool = False):
        """Update the transcript display."""
        try:
            transcript_display = self.query_one("#transcript-display", TextArea)

            # Get segments from service if available
            segments = []
            if self.dictation_service and hasattr(
                self.dictation_service, "transcript_segments"
            ):
                segments = self.dictation_service.transcript_segments

            if is_partial:
                # For partial updates, show current + partial
                full_text = " ".join(seg["text"] for seg in segments)
                if full_text:
                    full_text += " " + text
                else:
                    full_text = text
                transcript_display.load_text(full_text)
            else:
                # For final updates, just show all segments
                full_text = " ".join(seg["text"] for seg in segments)
                transcript_display.load_text(full_text)
                self.transcript_text = full_text
                self.word_count = len(full_text.split()) if full_text else 0

            self._update_stats()

        except Exception as e:
            logger.error(f"Error updating transcript display: {e}")

    def _add_transcript_segment(self, text: str):
        """Add a finalized transcript segment."""
        if text:
            # This is handled by the dictation service now
            self._update_transcript_display("", is_partial=False)

    def _export_as_text(self):
        """Export transcript as text file."""
        from datetime import datetime

        try:
            # Create exports directory
            export_dir = dictation_export_directory()
            export_dir.mkdir(parents=True, exist_ok=True)

            # Generate filename
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            filename = export_dir / f"transcript_{timestamp}.txt"

            # Write file
            with open(filename, "w", encoding="utf-8") as f:
                f.write(self.transcript_text)

            self.app.notify(f"Exported to: {filename.name}", timeout=5)
            logger.info(f"Transcript exported to: {filename}")

        except Exception as e:
            logger.error(f"Error exporting transcript: {e}")
            self.app.notify("Failed to export transcript", severity="error")

    def _export_as_markdown(self):
        """Export transcript as markdown file."""
        from datetime import datetime

        try:
            # Create exports directory
            export_dir = dictation_export_directory()
            export_dir.mkdir(parents=True, exist_ok=True)

            # Generate filename
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            filename = export_dir / f"transcript_{timestamp}.md"

            # Create markdown content
            content = f"""# Dictation Transcript
            
**Date:** {datetime.now().strftime("%Y-%m-%d %H:%M:%S")}  
**Duration:** {self.duration:.1f} seconds  
**Words:** {self.word_count}  
**Speed:** {int((self.word_count / self.duration) * 60) if self.duration > 0 else 0} WPM

---

{self.transcript_text}
"""

            # Write file
            with open(filename, "w", encoding="utf-8") as f:
                f.write(content)

            self.app.notify(f"Exported to: {filename.name}", timeout=5)
            logger.info(f"Transcript exported to: {filename}")

        except Exception as e:
            logger.error(f"Error exporting transcript: {e}")
            self.app.notify("Failed to export transcript", severity="error")

    def _show_troubleshooting(self):
        """Show audio troubleshooting dialog."""
        self.app.push_screen(
            AudioTroubleshootingDialog(), callback=self._on_troubleshooting_complete
        )

    # Include other helper methods from original implementation...
    # (transcript management, export, etc. remain similar)
