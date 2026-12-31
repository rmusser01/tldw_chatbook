# Dictation_Window_Improved.py
"""
Improved dictation interface with privacy settings and better error handling.
"""

from typing import List, Dict, Any, Callable
from pathlib import Path
from datetime import datetime
import asyncio
import threading
import time
from rich.text import Text
from textual.app import ComposeResult
from textual.css.query import NoMatches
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
from ..Audio.dictation_service_lazy import LazyLiveDictationService, DictationState
from ..Event_Handlers.Audio_Events import VoiceCommandEvent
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

#: A setting whose value in the config file is not known; it differs from any value.
_UNKNOWN = object()


#: The languages the view offers.
LANGUAGE_OPTIONS = (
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
)


def dictation_export_directory() -> Path:
    """Return the active user's directory for requested Dictation exports.

    Returns:
        The profile-owned Dictation export directory.
    """
    return get_user_data_dir() / "exports" / "dictation"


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
    
    .error-message {
        background: $error;
        padding: 1;
        margin: 1 0;
        border: round $error-darken-1;
    }
    
    .initialization-status {
        padding: 1;
        margin: 1 0;
        border: round $primary;
    }
    
    .status-ready {
        background: $success;
        border: solid $success-darken-1;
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
        # Chooses the engine off the UI loop, then starts the capture.
        self._start_worker = None
        self._retired = False
        self._capture_generation = 0

        # Transcript management
        self.transcript_segments = []

        # Settings
        self.settings = self._load_settings()
        # What the config file holds as far as this view knows: only a setting
        # that differs from it is written (TASK-45163).
        self._saved_settings: Dict[tuple[str, str], Any] = self._flat_settings()

        # task-15470: debounce state for `_persist_settings` -- see
        # `DICTATION_SETTINGS_SAVE_DEBOUNCE_SECONDS`.
        self._settings_save_timer = None
        self._settings_dirty = False
        self._settings_persist_worker = None
        # The snapshot the running save is writing; empty when none is.
        self._settings_in_flight: Dict[str, Any] = {}
        # The provider, model and language `dictation_service` was built for.
        self._service_engine: tuple[str, str | None, str] | None = None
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
                            privacy_class = (
                                "privacy-enabled"
                                if self.settings["privacy"]["local_only"]
                                else ""
                            )
                            with Container(
                                classes=f"privacy-notice {privacy_class}",
                                id="privacy-status",
                            ):
                                yield Static(self._get_privacy_status_text())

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
                                options=self._get_language_options(),
                                value=self._shown_language(),
                                id="language-select",
                            )

                            # Provider selection (filtered by privacy mode)
                            yield Label("Provider:")
                            yield Select(
                                options=self._get_provider_options(),
                                value=self._shown_provider(),
                                id="provider-select",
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

    def _get_privacy_status_text(self) -> str:
        """Get privacy status description."""
        if self.settings["privacy"]["local_only"]:
            return "🔒 Privacy Mode: All processing happens locally"
        else:
            return "⚠️ Standard Mode: May use cloud services"

    def _get_provider_options(self) -> List[tuple]:
        """Get provider options based on privacy settings."""
        if self.settings["privacy"]["local_only"]:
            # Only local providers in privacy mode
            return [
                ("Auto (Local)", "auto"),
                ("Parakeet ONNX", "parakeet-onnx"),
                ("Parakeet MLX", "parakeet-mlx"),
                ("Faster Whisper", "faster-whisper"),
                ("Lightning Whisper", "lightning-whisper-mlx"),
            ]
        else:
            # All providers available
            return [
                ("Auto", "auto"),
                ("Parakeet ONNX", "parakeet-onnx"),
                ("Parakeet MLX", "parakeet-mlx"),
                ("Faster Whisper", "faster-whisper"),
                ("Lightning Whisper", "lightning-whisper-mlx"),
                ("OpenAI Whisper", "openai-whisper"),
                ("Google Speech", "google-speech"),
            ]

    def _shown_provider(self) -> str:
        """The provider the selector can show for the saved setting.

        `dictation.provider` may hold a value this list does not offer: an
        engine set by hand in config.toml, or a cloud one while local-only is
        on. `Select` raises on such a value, which took the whole view down
        (TASK-45163), so the selector shows Auto instead. Display only: the
        saved setting is left alone until the user picks something.
        """
        saved = self.settings.get("provider") or "auto"
        offered = {value for _label, value in self._get_provider_options()}
        return saved if saved in offered else "auto"

    def _shown_language(self) -> str:
        """The value the language selector shows for the saved setting.

        `dictation.language` is free text in config.toml: `en_US` shows as
        English, and a value the list lacks (`pl`, `auto`) as itself. `Select`
        raises on a value it does not offer (TASK-45163). Display only, as in
        `_shown_provider`.
        """
        from tldw_chatbook.STT.contracts import language_code  # noqa: PLC0415

        saved = str(self.settings.get("language") or "en")
        code = language_code(saved)
        return code if any(code == value for _, value in LANGUAGE_OPTIONS) else saved

    def _get_language_options(self) -> List[tuple]:
        """The offered languages, and the saved one when it is not among them."""
        options: List[tuple] = list(LANGUAGE_OPTIONS)
        shown = self._shown_language()
        if all(shown != value for _, value in options):
            options.append((Text(shown), shown))  # Text: a str is read as markup
        return options

    def on_select_changed(self, event: Select.Changed) -> None:
        """Save a newly picked provider (Console dictation reads it) or language."""
        if event.select.id == "provider-select":
            key, shown = "provider", self._shown_provider()
        elif event.select.id == "language-select":
            key, shown = "language", self._shown_language()
        else:
            return
        # Blank is `set_options` clearing the list, and the shown value is the
        # selector being filled in: neither is the user choosing something.
        if event.value is Select.NULL or event.value == shown:
            return
        self.settings[key] = event.value
        self._persist_settings()

    def _build_dictation_service(self, **kwargs: Any) -> Any:
        """Build the service, on the app's shared executor for Parakeet ONNX.

        That engine refuses to transcribe without the executor, which only
        the app can hand out; the other engines need nothing from it.
        """
        if kwargs["transcription_provider"] == "parakeet-onnx":
            app: Any = self.app
            return app._create_console_dictation_service(**kwargs)
        return LazyLiveDictationService(**kwargs)

    async def _engine_to_run(self) -> tuple[str, str | None, str]:
        """The provider, model and language the next capture should use.

        The controls stay live while the files are read, so a setting changed
        meanwhile, privacy mode above all, starts the choice again.
        """
        while True:
            inputs = self._engine_inputs()
            engine = await asyncio.to_thread(self._choose_engine, *inputs)
            if self._retired or inputs == self._engine_inputs():
                return engine

    def _engine_inputs(self) -> tuple[str, str | None, str, bool]:
        """The settings the engine is chosen by, as they are now."""
        # The service reads the file too, which may be newer than the view.
        local_only = self._privacy_to_apply().get(
            "local_only", get_cli_setting("dictation.privacy.local_only", True)
        )
        return (
            self.settings.get("provider") or "auto",
            self.settings.get("model"),
            str(self.settings.get("language") or "en"),
            bool(local_only),
        )

    @staticmethod
    def _choose_engine(
        provider: str, model: str | None, language: str, local_only: bool
    ) -> tuple[str, str | None, str]:
        """The engine to run for the view's settings; reads files, so off the loop.

        Auto is the engine Console dictation would choose, and so is one that
        privacy mode refuses. The service's own fallback for those is the
        first installed engine: Parakeet ONNX, without the app's executor and
        maybe without a model, so every segment failed (TASK-45163).

        The model is Console's too, except that Console replaces a configured
        faster-whisper model by the small `base` and says so. This view has no
        such notice and runs the configured one, as when that engine is picked,
        unless it is another engine's, left behind when the engine was changed.
        """
        # Deferred, TASK-22504 follow-up (PR #3089): see `_load_settings`.
        from tldw_chatbook.Chat.console_voice_input import (  # noqa: PLC0415
            parakeet_model_override,
            resolve_automatic,
        )
        from tldw_chatbook.Utils.local_stt_providers import (  # noqa: PLC0415
            model_fits_provider,
            provider_is_local,
        )

        if provider == "auto" or (local_only and not provider_is_local(provider)):
            effective = resolve_automatic(language)
            if effective is not None:
                chosen = effective.model
                # `default_model` belongs to the configured engine only.
                if (
                    effective.fast_default_displaced_configured_model
                    and effective.configured_provider in ("", effective.provider)
                    and model_fits_provider(
                        effective.provider, effective.configured_model or ""
                    )
                ):
                    chosen = effective.configured_model
                return effective.provider, chosen, language
        if model and not model_fits_provider(provider, model):
            model = None
        if provider == "parakeet-onnx" and not model:
            model = parakeet_model_override(language)
        return provider, model, language

    async def _initialize_service(self) -> bool:
        """Build the service on first use, and again when its engine changes.

        Returns:
            Whether a service is ready for this view, which may have been
            closed while the engine was being chosen.
        """
        if self.dictation_service is not None and self._service_engine is None:
            return True

        try:
            self._show_status("Initializing dictation service...", "info")
            engine = await self._engine_to_run()
            if self._retired:
                return False
            if self.dictation_service is not None and engine == self._service_engine:
                return True

            # Create service with current settings
            provider, model, language = engine
            self.dictation_service = self._build_dictation_service(
                transcription_provider=provider,
                transcription_model=model,
                language=language,
                enable_punctuation=self.settings.get("punctuation", True),
                enable_commands=self.settings.get("commands", True),
            )

            # The service has read the file, which may be newer than this view.
            self.dictation_service.update_privacy_settings(self._privacy_to_apply())

            # Set buffer duration
            buffer_ms = self.settings.get("buffer_duration_ms", 500)
            self.dictation_service.set_buffer_duration(buffer_ms)

            self._service_engine = engine
            self.is_initialized = True
            self._show_status("Dictation service ready", "success")
            return True

        except Exception as e:
            self.is_initialized = False
            self.initialization_error = str(e)
            self._show_status(f"Initialization failed: {e}", "error")
            logger.error(f"Failed to initialize dictation service: {e}")
            return False

    def _show_status(self, message: str, level: str = "info"):
        """Show status message in UI."""
        # A start that ends after the view was removed finds no container.
        containers = self.query("#status-container")
        if not containers:
            return
        status_container = containers.first(Container)
        status_container.remove_children()

        if level == "error":
            status_container.mount(Static(message, classes="error-message"))
        elif level == "success":
            status_container.mount(
                Static(message, classes="initialization-status status-ready")
            )
        else:
            status_container.mount(Static(message, classes="initialization-status"))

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

        A newer save cancels this one. While its write still waits for a free
        thread, that drops the write, so its settings go back to unsaved for
        the newer save to take; a write that has begun runs to its end.
        """
        snapshot = self._settings_snapshot()
        self._settings_dirty = False
        self._settings_in_flight = snapshot
        begun = threading.Event()

        def write() -> None:
            begun.set()
            self._write_settings_snapshot(snapshot)

        try:
            await asyncio.to_thread(write)
        except asyncio.CancelledError:
            if not begun.is_set():
                self._forget_saved(snapshot)
                self._settings_dirty = True
            raise
        finally:
            if self._settings_in_flight is snapshot:
                self._settings_in_flight = {}

    def cleanup(self) -> None:
        """Retire this foreground capture without waiting for transcription."""
        if self._retired:
            return
        # Revoke saved callback references before abandon can notify, and before
        # on_unmount yields to a pending settings write.
        self._retired = True
        self.is_dictating = False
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

    def on_switch_changed(self, event: Switch.Changed) -> None:
        """Handle switch changes."""
        if event.switch.id == "local-only-switch":
            self.settings["privacy"]["local_only"] = event.value
            self._persist_settings()
            if self.dictation_service:
                self.dictation_service.update_privacy_settings(
                    {"local_only": event.value}
                )
            self._update_privacy_ui()
            # Update provider options
            provider_select = self.query_one("#provider-select", Select)
            provider_select.set_options(self._get_provider_options())
            provider_select.value = self._shown_provider()
        elif event.switch.id == "auto-clear-switch":
            self.settings["privacy"]["auto_clear_buffer"] = event.value
            self._persist_settings()
            if self.dictation_service:
                self.dictation_service.update_privacy_settings(
                    {"auto_clear_buffer": event.value}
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
        starting, self._start_worker = self._start_worker, None
        if self.is_dictating:
            self._stop_dictation()
        elif starting is not None and not starting.is_finished:
            # Pressed again before the microphone opened: that means stop.
            starting.cancel()
            self._show_status("Dictation stopped", "info")
        else:
            self._start_worker = self.run_worker(
                self._start_dictation(), group="dictation-start"
            )

    def action_pause_dictation(self) -> None:
        """Pause or resume dictation."""
        if not self.dictation_service or not self.is_dictating:
            return

        # Check current state to toggle between pause/resume
        if self.dictation_state == DictationState.PAUSED:
            self.dictation_service.resume_dictation()
            pause_btn = self.query_one("#dictation-pause-btn", Button)
            pause_btn.label = "⏸️ Pause"
        else:
            self.dictation_service.pause_dictation()
            pause_btn = self.query_one("#dictation-pause-btn", Button)
            pause_btn.label = "▶️ Resume"

    async def _start_dictation(self) -> None:
        """Start dictation with initialization if needed."""
        # Initialize service if not already done
        if not await self._initialize_service():
            return
        try:
            toggle_btn = self.query_one("#dictation-toggle-btn", Button)
            pause_btn = self.query_one("#dictation-pause-btn", Button)
        except NoMatches:  # the view was removed while the engine was chosen
            return

        self._capture_generation += 1

        # Update UI
        toggle_btn.label = "🛑 Stop Dictation"
        toggle_btn.variant = "error"
        pause_btn.disabled = False

        # Start dictation
        success = self.dictation_service.start_dictation(
            on_partial_transcript=self._on_partial_transcript,
            on_final_transcript=self._on_final_transcript,
            on_state_change=self._on_state_change,
            on_error=self._on_error,
            on_command=self._on_command,
            save_audio=False,  # Respect privacy settings
        )

        if success:
            self.is_dictating = True
            self._start_time = datetime.now()
            self._show_status("Listening...", "success")
        else:
            self._show_status("Failed to start dictation", "error")
            # Reset UI
            toggle_btn.label = "🎤 Start Dictation"
            toggle_btn.variant = "primary"
            pause_btn.disabled = True

    def _stop_dictation(self):
        """Stop dictation."""
        if not self.dictation_service:
            return

        if self.dictation_service.state == DictationState.PAUSED:
            self.dictation_service.resume_dictation()
        result = self.dictation_service.stop_dictation()
        self._capture_generation += 1

        # Update UI
        toggle_btn = self.query_one("#dictation-toggle-btn", Button)
        toggle_btn.label = "🎤 Start Dictation"
        toggle_btn.variant = "primary"

        pause_btn = self.query_one("#dictation-pause-btn", Button)
        pause_btn.disabled = True
        pause_btn.label = "⏸️ Pause"

        self.is_dictating = False
        # Stop owns the completed result after service privacy cleanup. Queued
        # processor updates from this capture must not overwrite that result.
        self.transcript_text = result.transcript
        self.query_one("#transcript-display", TextArea).load_text(result.transcript)
        self.duration = result.duration
        self.word_count = len(result.transcript.split()) if result.transcript else 0
        self._update_stats()

        # Save to history if enabled

        self._show_status("Dictation stopped", "info")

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
        if not self._dispatch_dictation_callback(self._on_error, error):
            return
        self._show_status(f"Error: {error}", "error")
        logger.error(f"Dictation error: {error}")

    def _on_command(self, command: str):
        """Handle voice commands."""
        if not self._dispatch_dictation_callback(self._on_command, command):
            return
        self.post_message(VoiceCommandEvent(command=command, raw_text=command))
        logger.info(f"Voice command detected: {command}")

    def _update_privacy_ui(self):
        """Update UI based on privacy settings."""
        privacy_status = self.query_one("#privacy-status", Container)
        privacy_status.remove_children()
        privacy_status.mount(Static(self._get_privacy_status_text()))

        if self.settings["privacy"]["local_only"]:
            privacy_status.add_class("privacy-enabled")
        else:
            privacy_status.remove_class("privacy-enabled")

    def _show_troubleshooting(self):
        """Show audio troubleshooting dialog."""
        self.app.push_screen(
            AudioTroubleshootingDialog(), callback=self._on_troubleshooting_complete
        )

    def _on_troubleshooting_complete(self, result: bool):
        """Handle troubleshooting dialog completion."""
        if result:
            # The dialog saves only the device, which is none of this view's
            # settings. Reading them again here changed what runs behind the
            # controls on screen, and lost an edit not saved yet (TASK-45163).
            # Reset service to pick up the new device
            if self.dictation_service:
                if self.is_dictating:
                    self._stop_dictation()
                self.dictation_service = None

            self._show_status("Audio settings updated", "info")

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
• Ctrl+P: Pause/Resume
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
• Local Only: All processing on your device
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
        """Take the settings changed here since they were loaded or last taken.

        Only those: writing every field put this view's older values back over
        a newer choice made elsewhere, such as the setup wizard's engine
        (TASK-45163). They count as saved from here on, so an edit undone while
        the write is in flight is written too; a failed write un-counts them.

        `self.settings` is a plain mutable dict; taking this copy on the
        caller's thread (always the main/event-loop thread -- see
        `_persist_settings_off_loop`) before handing the write to a worker
        thread means the worker never reads `self.settings` directly, so a
        further keystroke/switch arriving while that write is in flight
        cannot race it.
        """
        snapshot: Dict[str, Any] = {}
        for (section, key), value in self._flat_settings().items():
            if self._saved_settings.get((section, key), _UNKNOWN) != value:
                snapshot.setdefault(section, {})[key] = value
                self._saved_settings[section, key] = value
        return snapshot

    def _forget_saved(self, snapshot: Dict[str, Any]) -> None:
        """Count a snapshot that was not written as unsaved again."""
        for section, values in snapshot.items():
            for key in values:
                self._saved_settings.pop((section, key), None)

    def _privacy_to_apply(self) -> Dict[str, Any]:
        """The switches a new service must follow over the config file.

        Those flipped here that the file may not hold yet, and every one shown
        as on: the user must get the protection the screen promises.
        """
        chosen = dict(self._settings_in_flight.get("dictation.privacy", {}))
        for key, value in self.settings["privacy"].items():
            saved = self._saved_settings.get(("dictation.privacy", key), _UNKNOWN)
            if value or saved != value:
                chosen[key] = value
        return chosen

    def _flat_settings(self) -> Dict[tuple[str, str], Any]:
        """The persisted fields of `self.settings`, by config section and key."""
        flat = {
            ("dictation", key): self.settings.get(key)
            for key in (
                "provider",
                "model",
                "language",
                "punctuation",
                "commands",
                "buffer_duration_ms",
            )
        }
        for key, value in self.settings["privacy"].items():
            flat["dictation.privacy", key] = value
        return flat

    def adopt_saved_provider(self) -> None:
        """Show an engine saved elsewhere while this view was covered.

        The setup wizard can open over this view from the command palette. A
        pick made here and not saved yet wins over the file.
        """
        worker = self._settings_persist_worker
        if self._settings_are_mounting or (
            worker is not None and not worker.is_finished
        ):
            # Just opened, so already current; or the file is about to change,
            # maybe to this view's own pick. At worst the selector stays old:
            # a save here writes only what was changed here.
            return
        known = self._saved_settings.get(("dictation", "provider"), _UNKNOWN)
        if self.settings["provider"] != known:
            return
        saved = self._load_settings()["provider"]
        if saved == known:
            return
        self._saved_settings["dictation", "provider"] = saved
        self.settings["provider"] = saved
        for select in self.query("#provider-select").results(Select):
            select.value = self._shown_provider()

    def _write_settings_snapshot(self, snapshot: Dict[str, Any]) -> None:
        """Persist a pre-captured settings snapshot with one atomic write.

        Safe to call from a worker thread: touches only the passed-in
        `snapshot`, never `self.settings` (and, when the write fails, single
        keys of `self._saved_settings`). `save_settings_to_cli_config`
        applies every section/key in `snapshot` under a single config-file
        lock, atomic replace, and cache reload -- the 6-9 sequential
        `save_setting_to_cli_config` calls this replaced each did all three
        independently. Guarded broadly: this now also runs inside a
        `run_worker` coroutine (`_persist_settings_off_loop`), where an
        uncaught exception is fatal to the whole app by default
        (`exit_on_error=True`) -- a config-write hiccup must not crash the
        session.
        """
        if not snapshot:
            return
        try:
            failed = save_settings_to_cli_config(snapshot) is False
        except Exception:
            failed = True
        if failed:
            logger.error("Failed to persist dictation settings")
            self._forget_saved(snapshot)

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
