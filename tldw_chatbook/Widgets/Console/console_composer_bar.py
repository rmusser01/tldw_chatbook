"""Console-native composer action row backed by ConsoleDraftTextArea (ADR-375).

Coordinates the bounded Command Deck input surface (`#console-draft-input`,
`ConsoleDraftTextArea`) and pure domain controller (`ConsoleDraftController`)
with responsive action controls (`+ Menu`, `Send` / `Queue` / `Run (Host)` /
`Redirect` / `■ Stop ▾` / `Dictate ▾`), prompt-improvement transactions
(ADR-297), Raw CLI provenance (ADR-094), and bounded undo/redo history.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import TYPE_CHECKING, Any, Literal

from rich.cells import cell_len
from textual import on
from textual.app import ComposeResult
from textual.binding import Binding
from textual.containers import Horizontal
from textual.content import Content
from textual.css.query import NoMatches
from textual.dom import NoScreen
from textual.events import (
    DescendantBlur,
    DescendantFocus,
    Enter,
    Hide,
    Key,
    Leave,
    MouseDown,
)
from textual.message import Message
from textual.message_pump import NoActiveAppError
from textual.widget import Widget
from textual.widgets import Button, Static

from tldw_chatbook.Utils.character_display_text import sanitize_character_display_label
from tldw_chatbook.Utils.input_validation import (
    RAW_CLI_COMMAND_MAX_BYTES,
    escape_markup as escape,
    validate_raw_cli_command,
)

from ...Chat.console_display_state import (
    QUEUE_REASON_PREPARING,
    QUEUE_REASON_RECEIVED_PREPARING,
    ConsoleAttachmentBlock,
    ConsoleBlockedReason,
    format_console_reason_chrome,
)
from ...Chat.console_glyphs import (
    GLYPH_VOICE_RECORDING,  # noqa: F401 -- late-bound owner seam used by console_speech_controls
    GLYPH_VOICE_WORKING,
)
from ...Chat.prompt_history import PromptHistory
from ...UI.Console_Modules import composer_dispatch_gate as _cua_helpers
from ...UI.Console_Modules.composer_dispatch_gate import (
    DEFAULT_QUEUE_CAP,
    SEND_READY_TOOLTIP as _GATE_SEND_READY_TOOLTIP,
    apply_composer_action_state,
    apply_composer_right_cluster_layout,
    compute_inline_advisory_caps,
    derive_composer_right_cluster_plan,
)
from ...UI.Console_Modules.deck_tray import PasteChipProjection
from ...UI.Console_Modules.draft_controller import (
    ComposerDraftSegmentSnapshot,
    ComposerDraftSnapshot,
    ComposerModelProjection,
    ComposerTransactionCheckpoint,
    ComposerTransactionValidationError,  # noqa: F401 -- canonical re-export
    ConsoleComposerUndoHistory,
    ConsoleDraftController,
    ConsoleDraftStash,
    ConsoleRawDraft,  # noqa: F401 -- canonical re-export
    DraftSelection,
    DraftSegmentOrigin,  # noqa: F401 -- canonical re-export
    PasteChip,
    _CollapseState,  # noqa: F401 -- canonical re-export
    _DraftHistorySnapshot,
    _DraftSegment,
    _HistoryStack,
    _PLACEHOLDER_CANDIDATE_PATTERN,  # noqa: F401 -- canonical re-export
    _PLACEHOLDER_MAC_DOMAIN,  # noqa: F401 -- canonical re-export
    _PLACEHOLDER_PATTERN,  # noqa: F401 -- canonical re-export
    _PLACEHOLDER_PREFIX,  # noqa: F401 -- canonical re-export
    _PROJECTION_FINGERPRINT_DOMAIN,  # noqa: F401 -- canonical re-export
    _SNAPSHOT_FINGERPRINT_DOMAIN,  # noqa: F401 -- canonical re-export
    _VALID_COLLAPSE_STATES,  # noqa: F401 -- canonical re-export
    _VALID_DRAFT_ORIGINS,  # noqa: F401 -- canonical re-export
    _clamp_cursor_loc,  # noqa: F401 -- canonical re-export
    _cursor_loc_to_offset,
    _offset_to_cursor_loc,
    _projection_fingerprint,  # noqa: F401 -- canonical re-export
    _snapshot_fingerprint,  # noqa: F401 -- canonical re-export
    classify_console_raw_draft,  # noqa: F401 -- canonical re-export
    history_entry_is_valid as _history_entry_is_valid_impl,
    project_snapshot_with_secret as _project_snapshot_with_secret,
    snapshot_generated_boundaries_are_owned as _snapshot_generated_boundaries_are_owned_impl,
    snapshot_segment_is_paste_block as _snapshot_segment_is_paste_block_impl,
    unescape_console_raw_chat_stash,  # noqa: F401 -- canonical re-export
    validate_apply_parts as _validate_apply_parts_impl,
    validate_snapshot_shape as _validate_snapshot_shape_impl,
    validate_transaction_checkpoint as _validate_transaction_checkpoint_impl,
)
from ...Widgets.glyph_fallback import resolve_chrome_glyphs, resolve_glyph, resolve_glyph_text
from ...config import (
    DEFAULT_CONSOLE_PASTE_COLLAPSE_THRESHOLD,
    MAX_CONSOLE_PASTE_COLLAPSE_THRESHOLD,
    MIN_CONSOLE_PASTE_COLLAPSE_THRESHOLD,
    coerce_bool_setting,
    coerce_int_setting,
)
from .console_draft_text_area import (
    ConsoleDraftTextArea,
    _is_modified_chord,
    _normalize_paste_payload,
)

# TASK-22504: dictation STATE_* constants are loaded lazily on first voice use so
# `console_voice_input` stays off Console first paint.
_CONSOLE_VOICE_STATE_NAMES = (
    "STATE_FINISHING",
    "STATE_IDLE",
    "STATE_LISTENING",
    "STATE_PREPARING",
)

if TYPE_CHECKING:
    from ...Chat.console_voice_input import (
        STATE_FINISHING,
        STATE_IDLE,
        STATE_LISTENING,
        STATE_PREPARING,
    )


def _load_console_voice_states() -> None:
    """Import ``console_voice_input`` and bind dictation state constants once."""
    from ...Chat import console_voice_input as _module

    module_globals = globals()
    for name in _CONSOLE_VOICE_STATE_NAMES:
        module_globals[name] = getattr(_module, name)


_DictationState = Literal["idle", "starting", "recording", "transcribing"]

MIC_SEND_GAP = 1
STOP_ACTION_WIDTH = 10
DICTATE_WIDE_WIDTH = 11
DICTATE_COMPACT_WIDTH = 7
BASE_ACTIONS_WIDTH = 6 + MIC_SEND_GAP + DICTATE_WIDE_WIDTH
ATTACHMENT_ACTIONS_WIDTH = BASE_ACTIONS_WIDTH
REDIRECT_ACTION_WIDTH = 10
REDIRECT_INLINE_MIN_COLS = 116
VOICE_FOLD_MAX_COLS = 94
DICTATE_COMPACT_MAX_COLS = 99
QUEUE_DROP_MAX_COLS = 71
RAW_CLI_DICTATE_INLINE_MIN_COLS = 130

EXPAND_TOKEN_KEY = "ctrl+e"
EXPAND_TOKEN_KEY_LABEL = "Ctrl+E"

_SEND_BUTTON_FIXED_WIDTHS = {
    "Send": 6,
    "Queue": 7,
    "Run (Host)": 12,
    "Arm…": 8,
    "Arm...": 8,
    "Locked": 8,
    "Queue full": 12,
    "Preparing...": 14,
    "Sending...": 12,
}

_RAW_CLI_PRESENTATION = {
    "armed": (
        "RAW CLI · HOST ACCESS",
        "Run (Host)",
        "Run this raw command with host-user authority.",
    ),
    "unarmed": (
        "RAW CLI · NOT ARMED",
        "Arm…",
        "Raw CLI is not armed for this launch. Arm it here, behind its danger "
        "disclosure.",
    ),
    "locked": (
        "RAW CLI · LOCKED",
        "Locked",
        "Raw CLI is Locked. Unlock it in Settings > Privacy & Security, then arm it for this launch.",
    ),
}


def send_button_width_for(label: str) -> int:
    """Return the send control's fixed cell width for the current label mode."""
    clean = str(label or "").strip()
    if clean in _SEND_BUTTON_FIXED_WIDTHS:
        return _SEND_BUTTON_FIXED_WIDTHS[clean]
    return max(6, cell_len(clean) + 2)


class ComposerControlButton(Button):
    """A composer-bar button that yields text focus back to the draft editor."""

    FOCUS_ON_CLICK = False
    BINDINGS = [Binding("space", "press", "Press button", show=False)]

    def _owning_composer(self) -> ConsoleComposerBar | None:
        for node in self.ancestors:
            if isinstance(node, ConsoleComposerBar):
                return node
        return None

    def on_mouse_down(self, event: MouseDown) -> None:
        """Click presses without stranding focus away from the draft editor."""
        composer = self._owning_composer()
        if composer is not None:
            composer.focus_draft_from(None)

    def watch_disabled(self, disabled: bool) -> None:
        """Return focus to the draft editor when a focused button disables."""
        composer = self._owning_composer() if disabled else None
        if composer is not None:
            composer.focus_draft_from(self)
        super().watch_disabled(disabled)

    def on_hide(self, event: Hide) -> None:
        """Return focus to the draft editor before a focused button hides."""
        composer = self._owning_composer()
        if composer is not None:
            composer.focus_draft_from(self)

    def on_key(self, event: Key) -> None:
        """Open the paired split-button popover when Down is pressed on primary."""
        if event.key != "down":
            return
        trigger_id = (
            "#console-stop-menu-trigger"
            if self.id == "console-stop-generation"
            else ("#console-dictation-menu-trigger" if self.id == "console-dictation" else "")
        )
        if not trigger_id:
            return
        composer = self._owning_composer()
        if composer is None:
            return
        try:
            trigger = composer.query_one(trigger_id, Button)
        except NoMatches:
            return
        if trigger.display and not trigger.disabled:
            trigger.press()
            event.stop()
            event.prevent_default()


def _restyle_button_once(button: Button, variant: str, classes: dict[str, bool]) -> None:
    """Apply ``button`` variant and state classes in one stylesheet update."""
    wanted = dict(classes)
    old = button.variant
    if variant != old:
        button.set_reactive(Button.variant, button.validate_variant(variant))
        wanted[f"-{old}"] = False
        wanted[f"-{variant}"] = True
    button.update_classes(wanted)


def _swap_size_class(widget: Widget, prefix: str, wanted: str) -> None:
    """Assign ``wanted`` size class atomically when changed."""
    stale = [
        name for name in widget.classes if name.startswith(prefix) and name != wanted
    ]
    if not stale and widget.has_class(wanted):
        return
    widget.remove_class(*stale)
    setattr(widget.styles, "width" if prefix == "w-" else "height", None)
    widget.add_class(wanted)


def _clear_static_content(widget: Static) -> None:
    """Empty ``widget`` unless it already holds empty ``Content``."""
    current = widget.content
    if isinstance(current, Content) and not current.plain:
        return
    widget.update(Content(""))


def _apply_box_layout_classes(
    widget: Widget,
    *,
    w_cls: str,
    h_cls: str,
    min_width: int = 0,
    min_height: int = 0,
    max_width: int | None = None,
    display: str | None = None,
) -> None:
    """Apply token size classes and inline bounds in a minimal mutation pass."""
    classes = {name for name in widget.classes if not name.startswith(("w-", "h-"))}
    classes.update((w_cls, h_cls))
    if widget.styles.inline.has_rule("width"):
        widget.set_styles(width=None)
    if widget.styles.inline.has_rule("height"):
        widget.set_styles(height=None)
    widget.set_classes(classes)
    widget.styles.min_width = min_width
    widget.styles.min_height = min_height
    if max_width is not None:
        widget.styles.max_width = max_width
    if display is not None:
        widget.styles.display = display


class ConsoleComposerBar(Horizontal):
    """Console Command Deck bottom bar hosting `ConsoleDraftTextArea` and action controls."""

    class DraftChanged(Message):
        """Posted after user-initiated key, paste, or chip-expand draft edits."""

        def __init__(
            self, composer: ConsoleComposerBar, *, is_insertion: bool
        ) -> None:
            super().__init__()
            self.composer = composer
            self.is_insertion = is_insertion

        @property
        def control(self) -> ConsoleComposerBar:
            return self.composer

    class DraftContentChanged(Message):
        """Posted whenever canonical draft content changes from any source."""

        def __init__(self, composer: ConsoleComposerBar, value: str) -> None:
            super().__init__()
            self.composer = composer
            self.value = value

        @property
        def control(self) -> ConsoleComposerBar:
            return self.composer

    class SubmitRequested(Message):
        """Posted when Enter submits from the active draft editor."""

        def __init__(self, composer: ConsoleComposerBar) -> None:
            super().__init__()
            self.composer = composer

        @property
        def control(self) -> ConsoleComposerBar:
            return self.composer

    INTERACTION_CLASSES = ("console-composer-focused", "console-composer-has-draft")
    INTERACTION_STYLED_DESCENDANTS = ("#console-draft-input",)
    DEFAULT_STATUS = "No active Console session."
    DRAFT_PLACEHOLDER = "Ask, / commands, ! shell, or Ctrl+J newline…"
    FOCUS_CUE = "Esc to type"
    PASTE_COLLAPSE_THRESHOLD = DEFAULT_CONSOLE_PASTE_COLLAPSE_THRESHOLD
    PASTE_COLLAPSE_ENABLED = True
    MIN_DRAFT_ROWS = 1
    COMPACT_MAX_DRAFT_ROWS = 3
    MAX_DRAFT_ROWS = 6
    COMPOSER_CHROME_ROWS = 0
    VOICE_CHIP_MIN_WIDTH = 24
    VOICE_CHIP_MAX_WIDTH = 53
    SEND_REASON_MAX_WIDTH = 52
    DRAFT_MIN_RENDER_WIDTH = 32
    LEFT_CLUSTER_WIDTH = 8
    SEND_REASON_MIN_LEGIBLE_WIDTH = 12
    VOICE_CHIP_TRANSCRIBING_LABEL = f"{GLYPH_VOICE_WORKING} Transcribing…"
    VOICE_CHIP_PREPARING_LABEL = f"{GLYPH_VOICE_WORKING} Preparing microphone…"
    FALLBACK_DRAFT_WIDTH = 80
    UNDO_HISTORY_DEPTH_CAP = 100
    UNDO_HISTORY_CHAR_BUDGET = 2_000_000
    UNDO_RECOLLAPSE_CHAR_THRESHOLD = 20_000
    UNDO_STRUCTURED_SEGMENT_CAP = 512
    DICTATION_IDLE_TOOLTIP = (
        "Dictate into the draft with the configured speech-to-text provider."
    )
    SEND_READY_TOOLTIP = "Send the active Console session draft."
    SEND_PRICE_UNAVAILABLE_TOOLTIP = "Next request: cost unavailable"
    ATTACHMENT_INDICATOR_MIN_LEGIBLE_WIDTH = 12
    ATTACHMENT_INDICATOR_MAX_WIDTH = 28
    VOICE_CHIP_MIN_LEGIBLE_WIDTH = 12
    ADVISORY_MARGIN_ALLOWANCE = 2

    # Class-level defaults for `__new__`-built test fixtures.
    _redirect_budgeted: bool = False
    _send_mode: str = "send"
    _actions_total_width: int = BASE_ACTIONS_WIDTH
    _voice_folded_into_menu: bool = False
    _dictation_compact_mode: bool = False
    _auto_speak_enabled: bool = False
    _auto_speak_paused: bool = False
    _hands_free_active: bool = False
    _hands_free_starting: bool = False
    _right_cluster_signature: tuple[object, ...] | None = None
    _collapsed: bool = False
    _run_active: bool = False
    _stop_available: bool = False
    _caller_send_blocked: bool = False
    _dispatch_recovery_blocked: bool = False
    _setup_blocked_reason: ConsoleBlockedReason = ConsoleBlockedReason()
    _queue_blocked_reason: str = ""
    _wake_turn_active: bool = False
    _attachment_block: ConsoleAttachmentBlock | None = None
    _has_pending_attachments: bool = False
    _has_staged_evidence: bool = False
    _emergency_stop_held: bool = False
    _queue_count: int = 0
    _queue_cap: int = DEFAULT_QUEUE_CAP
    _queue_owned: bool | None = None
    _raw_cli_inline_collapsed: bool = False
    _attachment_render_key: tuple[object, ...] | None = None
    _last_attachment_args: tuple[str | None, int, int] = (None, 0, 0)
    _ready_action_tooltip: str = _GATE_SEND_READY_TOOLTIP
    _voice_status_last: tuple | None = None
    _voice_chip_last_width: int = 0
    _draft_focusable: bool = True
    _voice_full_width_preparing: bool = False
    _send_disabled_reason: str = ""
    _send_blocked: bool = False
    _send_label: str = "Send"
    _suppress_editor_messages: bool = False
    _last_emitted_draft_text: str | None = ""
    _last_tray_chip_signature: tuple[object, ...] = ()
    _overflow_badge_last: tuple[bool, str] | None = None
    _cursor_canon_override: int | None = None
    _draft_selection_all: bool = False
    _draft_selection_range: tuple[int, int] | None = None
    _authored_draft_observer: Callable[[str, tuple[int, int]], None] | None = None
    _prompt_history: PromptHistory | None = None
    _improvement_recovery_visible: bool | None = None
    _raw_cli_status_visible: tuple[str, bool] | None = None
    _draft_geometry_signature: tuple[int, ...] | None = None
    _sending_draft_revision: tuple[int, int] | None = None
    _can_save_chatbook: bool = False
    _ephemeral: bool = False
    _dictation_state: _DictationState = "idle"
    _dictation_available: bool = True
    _dictation_unavailable_tooltip: str = ""
    _voice_partial: str = ""
    _voice_elapsed_seconds: int = 0
    _voice_preparing_message: str = ""
    _voice_segment_transcribing: bool = False
    _pending_attachment_label: str | None = None
    _send_price_tooltip_provider: Callable[[str], str | None] | None = None
    _send_price_available_provider: Callable[[str], bool] | None = None
    _sendable_attachment_provider: Callable[[], bool] | None = None
    _raw_cli_authority_provider: Callable[[], str] | None = None
    _send_price_available: bool = False
    _watched_terminal_viewport: Any = None

    def __init__(
        self,
        *,
        collapsed: bool = False,
        collapse_large_pastes: bool = True,
        paste_collapse_threshold: int = DEFAULT_CONSOLE_PASTE_COLLAPSE_THRESHOLD,
        send_price_tooltip_provider: Callable[[str], str | None] | None = None,
        send_price_available_provider: Callable[[str], bool] | None = None,
        sendable_attachment_provider: Callable[[], bool] | None = None,
        raw_cli_authority_provider: Callable[[], str] | None = None,
        **kwargs: Any,
    ) -> None:
        del collapsed
        super().__init__(**kwargs)
        self._send_price_tooltip_provider = send_price_tooltip_provider
        self._send_price_available_provider = send_price_available_provider
        self._sendable_attachment_provider = sendable_attachment_provider
        self._raw_cli_authority_provider = raw_cli_authority_provider
        self._send_price_available = False
        self._collapsed = False
        self.can_focus = False
        self._draft_focusable = True
        self.remove_class(*(name for name in self.classes if name.startswith("h-")))
        self.set_styles(height=None)
        self.add_class("h-1")
        self.styles.min_height = self.MIN_DRAFT_ROWS + self.COMPOSER_CHROME_ROWS
        self.styles.max_height = self.MAX_DRAFT_ROWS + self.COMPOSER_CHROME_ROWS

        self.collapse_large_pastes = coerce_bool_setting(collapse_large_pastes, True)
        self.paste_collapse_threshold = coerce_int_setting(
            paste_collapse_threshold,
            DEFAULT_CONSOLE_PASTE_COLLAPSE_THRESHOLD,
            minimum=MIN_CONSOLE_PASTE_COLLAPSE_THRESHOLD,
            maximum=MAX_CONSOLE_PASTE_COLLAPSE_THRESHOLD,
        )
        self._draft_controller = ConsoleDraftController(
            collapse_large_pastes=self.collapse_large_pastes,
            paste_collapse_threshold=self.paste_collapse_threshold,
        )
        self._cursor_canon_override: int | None = None
        self._authored_draft_observer: Callable[[str, tuple[int, int]], None] | None = None
        self._draft_selection_all = False
        self._draft_selection_range: tuple[int, int] | None = None
        self._undo_stack: list[_DraftHistorySnapshot] = []
        self._redo_stack: list[_DraftHistorySnapshot] = []
        self._coalescing_active = False
        self._last_emitted_draft_text: str | None = ""
        self._last_tray_chip_signature: tuple[object, ...] = ()
        self._overflow_badge_last: tuple[bool, str] | None = None
        self._suppress_editor_messages = False

        self._run_active = False
        self._stop_available = False
        self._queued_prompt_count = 0
        self._queue_paused = False
        self._send_mode = "send"
        self._right_cluster_signature: tuple[object, ...] | None = None
        self._actions_total_width = BASE_ACTIONS_WIDTH
        self._voice_folded_into_menu = False
        self._dictation_compact_mode = False
        self._auto_speak_enabled = False
        self._auto_speak_paused = False
        self._hands_free_active = False
        self._hands_free_starting = False
        self._draft_geometry_signature: tuple[int, ...] | None = None
        self._improvement_recovery_visible: bool | None = None
        self._raw_cli_status_visible: tuple[str, bool] | None = None
        self._attachment_render_key: tuple[object, ...] | None = None
        self._send_button_width = 6
        self._send_label = "Send"
        self._send_blocked = False
        self._caller_send_blocked = False
        self._dispatch_recovery_blocked = False
        self._setup_blocked_reason = ConsoleBlockedReason()
        self._has_pending_attachments = False
        self._has_staged_evidence = False
        self._emergency_stop_held = False
        self._queue_count = 0
        self._queue_cap = DEFAULT_QUEUE_CAP
        self._queue_owned: bool | None = None
        self._raw_cli_inline_collapsed = False
        self._last_attachment_args: tuple[str | None, int, int] = (None, 0, 0)
        self._ready_action_tooltip = _GATE_SEND_READY_TOOLTIP
        self._send_disabled_reason = ""
        self._sending_draft_revision: tuple[int, int] | None = None
        self._can_save_chatbook = False
        self._ephemeral = False
        self._dictation_state: _DictationState = "idle"
        self._dictation_available = True
        self._dictation_unavailable_tooltip = ""
        self._voice_partial = ""
        self._voice_elapsed_seconds = 0
        self._voice_full_width_preparing = False
        self._voice_preparing_message = ""
        self._voice_segment_transcribing = False
        self._pending_attachment_label: str | None = None
        self._prompt_history: PromptHistory | None = None
        self._watched_terminal_viewport: Any = None

    # -- Properties & compatibility accessors --------------------------------

    def _controller_or_init(self) -> ConsoleDraftController:
        ctrl = getattr(self, "_draft_controller", None)
        if ctrl is None:
            ctrl = ConsoleDraftController(
                collapse_large_pastes=getattr(self, "collapse_large_pastes", True),
                paste_collapse_threshold=getattr(
                    self, "paste_collapse_threshold", DEFAULT_CONSOLE_PASTE_COLLAPSE_THRESHOLD
                ),
            )
            self._draft_controller = ctrl
        return ctrl

    @property
    def _raw_cli_prefix_typed(self) -> bool:
        ctrl = getattr(self, "_draft_controller", None)
        return bool(ctrl.raw_cli_prefix_typed) if ctrl is not None else False

    @_raw_cli_prefix_typed.setter
    def _raw_cli_prefix_typed(self, value: bool) -> None:
        self._controller_or_init()._raw_cli_prefix_typed = bool(value)

    @property
    def raw_cli_prefix_typed(self) -> bool:
        """Whether ``! `` was physically typed at draft start and remains intact."""
        return self._controller_or_init().raw_cli_prefix_typed

    @property
    def _raw_cli_prefix_stage_one(self) -> bool:
        return self._controller_or_init()._raw_cli_prefix_stage_one

    @_raw_cli_prefix_stage_one.setter
    def _raw_cli_prefix_stage_one(self, value: bool) -> None:
        self._controller_or_init()._raw_cli_prefix_stage_one = bool(value)

    @property
    def _history_index(self) -> int:
        return self._controller_or_init().history_index

    @_history_index.setter
    def _history_index(self, value: int) -> None:
        self._controller_or_init()._history_index = int(value)

    @property
    def _user_edit_serial(self) -> int:
        return self._controller_or_init().edit_serial

    @_user_edit_serial.setter
    def _user_edit_serial(self, value: int) -> None:
        self._controller_or_init()._edit_serial = int(value)

    @property
    def _draft_generation(self) -> int:
        return self._controller_or_init().generation

    @_draft_generation.setter
    def _draft_generation(self, value: int) -> None:
        self._controller_or_init()._generation = int(value)

    @property
    def _improvement_undo(self) -> ComposerDraftSnapshot | None:
        ctrl = self._controller_or_init()
        state = ctrl._improvement_undo
        return None if state is None else state.snapshot

    @property
    def _placeholder_secret(self) -> bytes:
        return self._controller_or_init()._placeholder_secret

    @property
    def collapse_large_pastes_enabled(self) -> bool:
        """Return whether pasted chunks over the threshold should display compactly."""
        return self.collapse_large_pastes

    @property
    def collapsed(self) -> bool:
        """Deprecated compatibility property: composer collapse was retired (ADR-210)."""
        return False

    @property
    def voice_folded_into_menu(self) -> bool:
        """Whether Dictate/Voice controls are folded into ``[+ Menu]`` at narrow active runs."""
        return bool(self._voice_folded_into_menu)

    @property
    def run_active(self) -> bool:
        """Whether this tab's run is stoppable -- exactly when Stop is shown."""
        return self._run_active

    @property
    def edit_serial(self) -> int:
        """Monotonic count of user-originated draft edits."""
        return self._controller_or_init().edit_serial

    @property
    def generation(self) -> int:
        """Monotonic per-composer scope generation counter."""
        return self._controller_or_init().generation

    @property
    def paste_chips(self) -> tuple[PasteChip, ...]:
        """Ordered tuple of currently staged PasteChip objects."""
        return self._controller_or_init().paste_chips

    def deck_tray_paste_chips(self) -> tuple[PasteChipProjection, ...]:
        """Return Deck Tray projections for all currently staged paste/file chips."""
        return self._controller_or_init().deck_tray_paste_chips()

    @property
    def improvement_undo_available(self) -> bool:
        """Return whether one exact pre-improvement snapshot is available."""
        return self._controller_or_init().improvement_undo_available

    @property
    def draft_focusable(self) -> bool:
        """Whether the draft editor is currently allowed to take keyboard focus."""
        return bool(self._draft_focusable)

    def _draft_editor_or_none(self) -> ConsoleDraftTextArea | None:
        if not self.is_mounted:
            return None
        try:
            return self.query_one("#console-draft-input", ConsoleDraftTextArea)
        except NoMatches:
            return None

    def _draft_editor(self) -> ConsoleDraftTextArea:
        return self.query_one("#console-draft-input", ConsoleDraftTextArea)

    def focus_target_widget(self) -> Widget:
        """Return the active inner draft editor when mounted, else self."""
        return self._draft_editor_or_none() or self

    def focus(self, scroll_visible: bool = True):
        """Forward focus onto the inner ``ConsoleDraftTextArea``."""
        editor = self._draft_editor_or_none()
        if editor is not None:
            editor.focus(scroll_visible=scroll_visible)
        return self

    def blur(self) -> None:
        """Blur the active inner draft editor if focused."""
        try:
            screen = self.screen
        except NoScreen:
            return
        editor = self._draft_editor_or_none()
        if editor is not None and screen.focused is editor:
            screen.set_focus(None)
        elif screen.focused is self:
            screen.set_focus(None)

    @property
    def draft_has_focus(self) -> bool:
        """Whether the draft editor (or container) currently holds screen focus."""
        try:
            focused = self.screen.focused
        except NoScreen:
            return False
        editor = self._draft_editor_or_none()
        return focused is self or (editor is not None and focused is editor)

    def set_draft_focusable(self, focusable: bool) -> None:
        """Set whether the draft editor may take keyboard focus and refresh its cue."""
        allowed = bool(focusable)
        if self._draft_focusable == allowed:
            editor = self._draft_editor_or_none()
            if editor is not None:
                editor.can_focus = allowed
            return
        self._draft_focusable = allowed
        editor = self._draft_editor_or_none()
        if editor is not None:
            editor.can_focus = allowed
        if self.is_mounted:
            self._sync_focus_cue()

    def focus_draft_from(self, control: Widget | None) -> None:
        """Synchronously hand focus to ``#console-draft-input`` from ``control``."""
        try:
            screen = self.screen
        except NoScreen:
            return
        if control is not None and screen.focused is not control:
            return
        editor = self._draft_editor_or_none()
        if (
            self._draft_focusable
            and editor is not None
            and editor.can_focus
            and editor.focusable
        ):
            screen.set_focus(editor, scroll_visible=False)

    def draft_viewport_width(self) -> int:
        """Return the live rendered wrap width of ``#console-draft-input`` in cells."""
        editor = self._draft_editor_or_none()
        if editor is None:
            return self.FALLBACK_DRAFT_WIDTH
        width = int(
            getattr(editor, "wrap_width", 0)
            or editor.content_region.width
            or editor.region.width
            or 0
        )
        return max(8, width) if width > 0 else self.FALLBACK_DRAFT_WIDTH

    def draft_text(self) -> str:
        """Return the canonical native Console draft payload."""
        return self._controller_or_init().canonical_text()

    def has_paste_segments(self) -> bool:
        """Return whether the draft holds staged PasteChips or literal pasted spans."""
        ctrl = self._controller_or_init()
        return bool(ctrl.paste_chips) or bool(ctrl._has_literal_paste)

    def _has_any_draft_content(self) -> bool:
        ctrl = self._controller_or_init()
        return bool(ctrl.text) or any(bool(chip.payload) for chip in ctrl.paste_chips)

    # -- Cursor / selection coordinate helpers -------------------------------

    def _ordered_chips(self) -> list[tuple[int, PasteChip]]:
        return self._controller_or_init()._ordered_chips()

    def _canonical_offset_for_buffer(self, buf_offset: int) -> int:
        shift = sum(
            len(chip.payload)
            for anchor, chip in self._ordered_chips()
            if anchor <= buf_offset
        )
        return buf_offset + shift

    def _buffer_offset_for_canonical(self, canon_offset: int) -> tuple[int, int]:
        """Map canonical offset -> ``(clamped_buffer_offset, snapped_canonical_offset)``."""
        return self._controller_or_init()._buffer_offset_for_canonical(canon_offset)

    @property
    def cursor_index(self) -> int:
        """Return the caret offset into the canonical draft text."""
        ctrl = self._controller_or_init()
        if self._cursor_canon_override is not None:
            return max(0, min(self._cursor_canon_override, len(self.draft_text())))
        editor = self._draft_editor_or_none()
        if editor is not None:
            buf_off = _cursor_loc_to_offset(ctrl.text, editor.cursor_location)
            return self._canonical_offset_for_buffer(buf_off)
        return ctrl._canonical_cursor_index()

    def set_cursor_index(self, index: int) -> None:
        """Position the caret from a canonical draft offset."""
        ctrl = self._controller_or_init()
        clamped = max(0, min(int(index), len(self.draft_text())))
        buf_off, snapped = self._buffer_offset_for_canonical(clamped)
        ctrl._cursor_loc = _offset_to_cursor_loc(ctrl.text, buf_off)
        self._cursor_canon_override = snapped
        editor = self._draft_editor_or_none()
        if editor is not None:
            prev_suppress = editor._suppress_controller_sync
            editor._suppress_controller_sync = True
            try:
                editor.move_cursor(ctrl._cursor_loc)
            finally:
                editor._suppress_controller_sync = prev_suppress
        self._sync_ghost_text_on_editor()

    def position_cursor_from_display_index(self, display_index: int) -> bool:
        """Compatibility helper setting caret from a plain-text display index."""
        ctrl = self._controller_or_init()
        ctrl.clear_raw_cli_stage_one()
        self._coalescing_active = False
        self._clear_draft_selection()
        self.set_cursor_index(max(0, int(display_index)))
        self._sync_interaction_classes()
        return True

    def _clear_draft_selection(self) -> None:
        self._draft_selection_all = False
        self._draft_selection_range = None
        editor = self._draft_editor_or_none()
        if editor is not None and not editor.selection.is_empty:
            prev_suppress = editor._suppress_controller_sync
            editor._suppress_controller_sync = True
            try:
                editor.move_cursor(editor.cursor_location)
            finally:
                editor._suppress_controller_sync = prev_suppress

    def _current_selection(self) -> DraftSelection:
        if self._draft_selection_all:
            return "all"
        if self._draft_selection_range is not None:
            return self._draft_selection_range
        editor = self._draft_editor_or_none()
        if editor is not None and not editor.selection.is_empty:
            start_loc, end_loc = sorted(editor.selection)
            if (
                start_loc == (0, 0)
                and end_loc == editor.document.end
                and not self._controller_or_init().paste_chips
            ):
                return "all"
            ctrl = self._controller_or_init()
            start_off = self._canonical_offset_for_buffer(
                _cursor_loc_to_offset(ctrl.text, start_loc)
            )
            end_off = self._canonical_offset_for_buffer(
                _cursor_loc_to_offset(ctrl.text, end_loc)
            )
            return (start_off, end_off)
        return None

    def select_all_draft(self) -> bool:
        """Select the full draft without mutating it."""
        self._controller_or_init().clear_raw_cli_stage_one()
        if not self.draft_text():
            self._clear_draft_selection()
            return False
        self._draft_selection_all = True
        self._draft_selection_range = None
        ctrl = self._controller_or_init()
        ctrl._cursor_loc = _offset_to_cursor_loc(ctrl.text, len(ctrl.text))
        self._cursor_canon_override = len(self.draft_text())
        self._coalescing_active = False
        editor = self._draft_editor_or_none()
        if editor is not None:
            prev_suppress = editor._suppress_controller_sync
            editor._suppress_controller_sync = True
            try:
                if editor.text:
                    editor.select_all()
                editor.ghost_text = ""
            finally:
                editor._suppress_controller_sync = prev_suppress
        return True

    def has_full_draft_selection(self) -> bool:
        """Return whether the entire visible draft is currently selected."""
        if not self.draft_text():
            return False
        if self._draft_selection_all:
            return True
        editor = self._draft_editor_or_none()
        if editor is not None and not editor.selection.is_empty:
            start_loc, end_loc = sorted(editor.selection)
            return (
                start_loc == (0, 0)
                and end_loc == editor.document.end
                and bool(editor.text)
                and not self._controller_or_init().paste_chips
            )
        return False

    def has_text_selection(self) -> bool:
        """Return whether any partial or full draft selection is active."""
        if not self.draft_text():
            return False
        if self._draft_selection_all or self._draft_selection_range is not None:
            return True
        editor = self._draft_editor_or_none()
        return editor is not None and not editor.selection.is_empty

    # -- Authoring observer, tray & presentation sync ------------------------

    def _notify_authored_draft_observer(self) -> None:
        observer = getattr(self, "_authored_draft_observer", None)
        if observer is not None:
            ctrl = self._controller_or_init()
            observer(self.draft_text(), (ctrl.generation, ctrl.edit_serial))

    def _emit_content_changed_if_needed(self) -> None:
        current = self.draft_text()
        if current == self._last_emitted_draft_text:
            return
        self._last_emitted_draft_text = current
        if self.is_mounted and not self._suppress_editor_messages:
            self.post_message(ConsoleComposerBar.DraftContentChanged(self, current))

    def _sync_deck_tray_if_chips_changed(self) -> None:
        ctrl = self._controller_or_init()
        sig = tuple(
            (chip.chip_id, chip.label, chip.char_count, chip.line_count, chip.origin, chip.expanded)
            for chip in ctrl.paste_chips
        )
        if sig == self._last_tray_chip_signature:
            return
        self._last_tray_chip_signature = sig
        if not self.is_mounted:
            return
        try:
            screen = self.screen
        except NoScreen:
            return
        from .console_deck_tray import sync_console_deck_tray

        if hasattr(screen, "_console_control_bar_sync_scheduled"):
            sync_console_deck_tray(screen)

    def _sync_overflow_badge(self) -> None:
        try:
            badge = self.query_one("#console-draft-overflow", Static)
        except NoMatches:
            return
        editor = self._draft_editor_or_none()
        text = editor.overflow_badge_text() if editor is not None else ""
        visible = bool(text) and not self._voice_full_width_preparing
        key = (visible, text if visible else "")
        if key == self._overflow_badge_last:
            return
        self._overflow_badge_last = key
        if visible:
            badge.update(Content(text))
            badge.styles.display = "block"
        else:
            _clear_static_content(badge)
            badge.styles.display = "none"

    def effective_max_draft_rows(self) -> int:
        """Return the height-adaptive draft row cap (3 compact, 6 standard)."""
        return _cua_helpers.effective_max_draft_rows(
            self, standard=self.MAX_DRAFT_ROWS, compact=self.COMPACT_MAX_DRAFT_ROWS
        )

    def sync_compact_cap(self) -> None:
        """Refresh max-rows cap on ``#console-draft-input`` and bar after viewport resize."""
        cap = self.effective_max_draft_rows()
        editor = self._draft_editor_or_none()
        if editor is not None:
            if editor.max_rows != cap:
                editor.set_max_rows(cap)
            row_count = editor._target_height()
        else:
            row_count = self.MIN_DRAFT_ROWS
        self._apply_draft_height(row_count)
        self._sync_overflow_badge()

    def _apply_draft_height(self, row_count: int) -> None:
        max_rows = self.effective_max_draft_rows()
        if self._draft_geometry_signature is not None and self._shows_draft_being_sent():
            row_count = min(row_count, self._draft_geometry_signature[0])
        row_count = max(self.MIN_DRAFT_ROWS, min(max_rows, row_count))
        recovery_rows = int(self._improvement_undo is not None)
        composer_height = row_count + self.COMPOSER_CHROME_ROWS + recovery_rows
        geometry = (row_count, recovery_rows, composer_height, max_rows)
        if geometry == self._draft_geometry_signature:
            return
        try:
            editor = self.query_one("#console-draft-input", ConsoleDraftTextArea)
            # ds-runtime: Wrapped draft content sets the visible TextArea row count.
            editor.styles.height = row_count
            editor.styles.min_height = row_count
            editor.styles.max_height = max_rows
            expanded = self.query_one("#console-composer-expanded", Horizontal)
            expanded.remove_class(
                *(name for name in expanded.classes if name.startswith("h-"))
            )
            # ds-runtime: Expanded row height matches its draft editor row count.
            expanded.set_styles(height=row_count)
            expanded.styles.min_height = row_count
            expanded.styles.max_height = max_rows
        except NoMatches:
            pass
        self.remove_class(*(name for name in self.classes if name.startswith("h-")))
        # ds-runtime: Total bar height equals editor rows plus recovery row when active.
        self.set_styles(height=composer_height)
        self.styles.min_height = (
            self.MIN_DRAFT_ROWS + self.COMPOSER_CHROME_ROWS + recovery_rows
        )
        self.styles.max_height = max_rows + self.COMPOSER_CHROME_ROWS + recovery_rows
        self._draft_geometry_signature = geometry
        self.refresh(layout=True)

    def _sync_ghost_text_on_editor(self) -> None:
        editor = self._draft_editor_or_none()
        if editor is None:
            return
        ctrl = self._controller_or_init()
        if (
            self._prompt_history is None
            or not self.draft_has_focus
            or self.has_text_selection()
            or ctrl.history_index < 0
        ):
            editor.ghost_text = ""
            return
        at_end = ctrl.cursor_loc == _offset_to_cursor_loc(ctrl.text, len(ctrl.text))
        editor.ghost_text = ctrl.ghost_suffix(ctrl.text, cursor_at_end=at_end)

    def _sync_editor_from_controller(
        self,
        *,
        history_navigating: bool | None = None,
        suppress_changed: bool = True,
        notify_observer: bool = True,
    ) -> None:
        ctrl = self._controller_or_init()
        editor = self._draft_editor_or_none()
        if editor is not None:
            ghost = ""
            if (
                self._prompt_history is not None
                and self.draft_has_focus
                and not self.has_text_selection()
                and ctrl.history_index == 0
                and not history_navigating
            ):
                at_end = ctrl.cursor_loc == _offset_to_cursor_loc(ctrl.text, len(ctrl.text))
                ghost = ctrl.ghost_suffix(ctrl.text, cursor_at_end=at_end)
            editor.load_draft_text(
                ctrl.text,
                cursor_location=ctrl.cursor_loc,
                history_navigating=(
                    ctrl.history_index < 0
                    if history_navigating is None
                    else history_navigating
                ),
                suppress_changed=suppress_changed,
                ghost_text=ghost,
            )
            self._apply_draft_height(editor._target_height())
        else:
            self._apply_draft_height(self.MIN_DRAFT_ROWS)
        self._sync_overflow_badge()
        if notify_observer:
            self._notify_authored_draft_observer()

    def _sync_interaction_classes(self) -> None:
        """Mirror focus and draft presence onto stable CSS classes."""
        focused_cls, has_draft_cls = self.INTERACTION_CLASSES
        wanted = {
            focused_cls: bool(self.has_focus_within),
            has_draft_cls: bool(self._has_any_draft_content()),
        }
        if any(self.has_class(name) != on for name, on in wanted.items()):
            self.update_classes(wanted, update=False)
            self.watch_has_focus(bool(self.has_focus_within))
        self._sync_raw_cli_state()

    def watch_has_focus(self, _has_focus: bool) -> None:
        """Restyle only the bar and ``INTERACTION_STYLED_DESCENDANTS``."""
        nodes: list[Widget] = [self]
        for selector in self.INTERACTION_STYLED_DESCENDANTS:
            nodes.extend(self.query(selector))
        shown = self.visual_style
        try:
            self.app.stylesheet.update_nodes(nodes, animate=True)
        except NoActiveAppError:
            return
        if self.visual_style == shown:
            return
        for node in self.walk_children(Widget):
            if node not in nodes:
                node.notify_style_update()
                node.refresh()

    def _focus_cue_text(self) -> str:
        """Return ``Esc to type`` while focus sits elsewhere and editor can take Esc."""
        if not self._draft_focusable:
            return ""
        try:
            if self.has_focus_within:
                return ""
            focused = self.screen.focused
            if (
                getattr(focused, "id", None) == "console-terminal-viewport"
                and getattr(focused, "input_focused", False)
            ):
                return ""
        except NoScreen:
            return ""
        return self.FOCUS_CUE

    def _sync_focus_cue(self) -> None:
        """Keep ``ConsoleDraftTextArea.unfocused_cue`` aligned with screen focus."""
        try:
            focused = self.screen.focused
        except NoScreen:
            focused = None
        if (
            getattr(focused, "id", None) == "console-terminal-viewport"
            and focused is not self._watched_terminal_viewport
        ):
            self._watched_terminal_viewport = focused
            self.watch(
                focused, "input_focused", lambda *_: self._sync_focus_cue(), init=False
            )
        editor = self._draft_editor_or_none()
        if editor is not None:
            editor.unfocused_cue = self._focus_cue_text()

    # -- Raw CLI provenance & presentation -----------------------------------

    def _begin_raw_cli_mutation(self) -> bool:
        ctrl = self._controller_or_init()
        ctrl.clear_raw_cli_stage_one()
        return ctrl.raw_cli_prefix_typed and ctrl.text.startswith("! ")

    def _finish_raw_cli_mutation(
        self,
        preserve_trusted_prefix: bool,
        *,
        mutation_start: int | None = None,
        replaces_selection: bool = False,
    ) -> None:
        ctrl = self._controller_or_init()
        if mutation_start is not None:
            preserve_trusted_prefix = self._keeps_raw_cli_prefix(
                preserve_trusted_prefix, mutation_start, replaces_selection
            )
        ctrl._raw_cli_prefix_typed = bool(
            preserve_trusted_prefix
            and ctrl.text.startswith("! ")
            and not ctrl._has_pre_prefix_chip(ctrl.paste_chips, ctrl.text)
        )

    @staticmethod
    def _keeps_raw_cli_prefix(preserve: bool, start: int, replaces: bool) -> bool:
        return preserve and not replaces and start >= 2

    def _clear_raw_cli_provenance(self) -> None:
        ctrl = self._controller_or_init()
        ctrl._raw_cli_prefix_stage_one = False
        ctrl._raw_cli_prefix_typed = False

    def raw_cli_draft_authority(self) -> str | None:
        """Return raw-CLI authority for a trusted ``! `` draft, else None."""
        ctrl = self._controller_or_init()
        if not (ctrl.raw_cli_prefix_typed and ctrl.text.startswith("! ")):
            return None
        provider = self._raw_cli_authority_provider
        try:
            authority = provider() if provider is not None else "locked"
        except Exception:  # noqa: BLE001 -- presentation fails closed
            authority = "locked"
        return authority if authority in {"armed", "unarmed"} else "locked"

    def _raw_cli_status_label(self) -> str:
        authority = self.raw_cli_draft_authority()
        return (
            ""
            if authority is None
            else resolve_chrome_glyphs(_RAW_CLI_PRESENTATION[authority][0])
        )

    def refresh_raw_cli_authority(self) -> None:
        """Repaint a raw draft after arming changes elsewhere."""
        if self.raw_cli_draft_authority() is not None:
            self._sync_raw_cli_state()
            self._sync_current_action_state()

    def _sync_after_controller_mutation(
        self,
        *,
        history_navigating: bool | None = False,
        suppress_changed: bool = True,
        sync_editor: bool = True,
    ) -> None:
        self._sync_sending_height_freeze()
        if sync_editor:
            self._sync_editor_from_controller(
                history_navigating=history_navigating, suppress_changed=suppress_changed
            )
        else:
            self._notify_authored_draft_observer()
        self._sync_deck_tray_if_chips_changed()
        self._sync_interaction_classes()
        self._sync_current_action_state()
        self._emit_content_changed_if_needed()

    def _sync_raw_cli_state(self, *, _from_action_sync: bool = False) -> None:
        """Project trusted raw mode into one persistent, text-labeled danger state."""
        ctrl = self._controller_or_init()
        active = ctrl.raw_cli_prefix_typed and ctrl.text.startswith("! ")
        if ctrl._raw_cli_prefix_typed and not active:
            ctrl._raw_cli_prefix_typed = False
        self.set_class(active, "console-raw-cli-danger")
        if not _from_action_sync and (
            (active and self._send_mode != "raw_cli")
            or (not active and self._send_mode == "raw_cli")
        ):
            self._sync_current_action_state()
        label = self._raw_cli_status_label() if active else ""
        show_raw, _show_att, _att_cap = self._inline_advisory_caps(
            active_raw_label=label,
            has_attachment=(
                self._pending_attachment_label is not None
                and not self._deck_tray_owns_attachments()
            ),
        )
        previous_collapsed = self._raw_cli_inline_collapsed
        self._raw_cli_inline_collapsed = bool(active and not show_raw)
        render_key = (label, show_raw)
        if render_key == self._raw_cli_status_visible:
            if previous_collapsed != self._raw_cli_inline_collapsed and not _from_action_sync:
                self._sync_current_action_state()
            return
        try:
            status = self.query_one("#console-raw-cli-status", Static)
        except NoMatches:
            return
        self._raw_cli_status_visible = render_key
        shown = bool(active and show_raw)
        status.set_class(active, "console-raw-cli-danger")
        status.update(Content(label if shown else ""))
        _apply_box_layout_classes(
            status,
            w_cls="w-auto" if shown else "w-0",
            h_cls="h-1" if shown else "h-0",
            min_height=1 if shown else 0,
            display="block" if shown else "none",
        )
        if self._pending_attachment_label is not None:
            att_label, att_count, att_total = self._last_attachment_args
            self.set_pending_attachment_label(att_label, count=att_count, total=att_total)
        if previous_collapsed != self._raw_cli_inline_collapsed and not _from_action_sync:
            self._sync_current_action_state()

    def _refuse_raw_cli_insertion_at(
        self,
        text: str,
        *,
        insert_offset: int,
        replaces_selection: bool,
    ) -> bool:
        ctrl = self._controller_or_init()
        if not text or not self._keeps_raw_cli_prefix(
            ctrl.raw_cli_prefix_typed, insert_offset, replaces_selection
        ):
            return False
        current = ctrl.text
        if not current.startswith("! "):
            return False
        try:
            if len(text) + len(current) - 2 > RAW_CLI_COMMAND_MAX_BYTES:
                raise ValueError("raw CLI command exceeds the 16 KiB UTF-8 limit")
            offset = max(2, min(insert_offset, len(current)))
            validate_raw_cli_command(current[2:offset] + text + current[offset:])
        except ValueError as exc:
            try:
                self.notify(
                    f"Cannot insert: {exc}. Existing draft kept.",
                    severity="warning",
                    markup=False,
                )
            except NoActiveAppError:
                pass
            return True
        return False

    # -- Right-cluster & action-row layout -----------------------------------

    @staticmethod
    def _bounded_button(label: str, *, width: int, **kwargs: Any) -> Button:
        kwargs.setdefault("compact", True)
        button = ComposerControlButton(label, **kwargs)
        button.remove_class(*(name for name in button.classes if name.startswith("w-")))
        button.set_styles(width=None)
        button.add_class(f"w-{width}")
        button.styles.min_width = width
        button.styles.max_width = width
        button.remove_class(*(name for name in button.classes if name.startswith("h-")))
        button.set_styles(height=None)
        button.add_class("h-1")
        button.styles.min_height = 1
        return button

    @staticmethod
    def _set_actions_row_width(actions: Horizontal, width: int) -> None:
        actions.remove_class(*(name for name in actions.classes if name.startswith("w-")))
        # ds-runtime: Responsive cluster planner sets exact action-row cell width.
        actions.set_styles(width=width)
        actions.styles.min_width = width
        actions.styles.max_width = width

    def _deck_tray_owns_attachments(self) -> bool:
        try:
            screen = self.screen
        except Exception:
            return False
        try:
            return bool(screen.query("#console-deck-tray"))
        except Exception:
            return False

    def _composer_viewport_width(self) -> int:
        row_width = self._expanded_row_width()
        own_width = 0
        for box_attr in ("outer_size", "region"):
            try:
                own_width = int(getattr(getattr(self, box_attr, None), "width", 0) or 0)
            except Exception:
                own_width = 0
            if own_width > 0:
                return own_width
        return row_width + 3 if row_width > 0 else 0

    @staticmethod
    def _dictation_button_label(state: _DictationState, *, compact: bool) -> str:
        if compact:
            return {
                "idle": "Mic",
                "starting": "Stop",
                "recording": "Rec",
                "transcribing": "Busy",
            }.get(state, "Mic")
        return {
            "idle": "Dictate",
            "starting": "Cancel",
            "recording": "Dictating",
            "transcribing": f"Dictate{resolve_glyph('…')}",
        }.get(state, "Dictate")

    def _right_cluster_plan(
        self,
        *,
        primary_label: str | None = None,
        gate_mode: str | None = None,
    ) -> dict[str, Any]:
        return derive_composer_right_cluster_plan(
            mode=gate_mode or self._send_mode,
            primary_label=primary_label or self._send_label or "Send",
            viewport_w=self._composer_viewport_width(),
            row_w=self._expanded_row_width(),
            run_active=bool(self._run_active or self._stop_available),
            stop_active=bool(self._stop_available),
            has_active_generation=bool(self._run_active),
            voice_pinned=(
                self._dictation_state != "idle"
                or self._hands_free_active
                or self._hands_free_starting
            ),
            dictation_state=self._dictation_state,
            dictate_compact_max_cols=DICTATE_COMPACT_MAX_COLS,
            voice_fold_max_cols=VOICE_FOLD_MAX_COLS,
            raw_cli_dictate_inline_min_cols=RAW_CLI_DICTATE_INLINE_MIN_COLS,
            redirect_inline_min_cols=REDIRECT_INLINE_MIN_COLS,
            queue_drop_max_cols=QUEUE_DROP_MAX_COLS,
            redirect_action_width=REDIRECT_ACTION_WIDTH,
            stop_action_width=STOP_ACTION_WIDTH,
            left_cluster_width=self.LEFT_CLUSTER_WIDTH,
            draft_min_render_width=self.DRAFT_MIN_RENDER_WIDTH,
            send_button_width_fn=send_button_width_for,
            dictation_label_fn=self._dictation_button_label,
        )

    def _sync_right_cluster_layout(
        self,
        *,
        actions: Horizontal | None = None,
        send_button: Button | None = None,
        primary_label: str | None = None,
        gate_mode: str | None = None,
    ) -> dict[str, Any]:
        """Apply responsive visibility, widths, and 1-col gaps to ``#console-composer-actions``."""
        return apply_composer_right_cluster_layout(
            self,
            actions=actions,
            send_button=send_button,
            primary_label=primary_label,
            gate_mode=gate_mode,
            swap_size_class_fn=_swap_size_class,
            set_actions_row_width_fn=self._set_actions_row_width,
        )

    def _actions_row_width(
        self,
        *,
        attachment_visible: bool | None = None,
        redirect_budgeted: bool | None = None,
    ) -> int:
        del attachment_visible, redirect_budgeted
        return int(self._actions_total_width or self._right_cluster_plan()["total_w"])

    def _redirect_fits(self) -> bool:
        return self._expanded_row_width() >= REDIRECT_INLINE_MIN_COLS

    def _expanded_row_width(self) -> int:
        try:
            row = self.query_one("#console-composer-expanded", Horizontal)
        except NoMatches:
            return 0
        row_width = int(row.content_region.width)
        if row_width > 0:
            return row_width
        return int(self.content_region.width)

    @staticmethod
    def is_text_entry_key(event: Key) -> bool:
        """Return whether ``event`` is plain typing the draft would insert."""
        return (
            event.is_printable
            and event.character is not None
            and not _is_modified_chord(event.key)
        )

    def has_sendable_payload(self) -> bool:
        """Return whether a Send now would carry draft text or a sendable attachment."""
        if self.draft_text().strip():
            return True
        provider = self._sendable_attachment_provider
        return provider is not None and bool(provider())

    def _sync_current_action_state(self) -> None:
        self.sync_action_state(
            has_draft=self.has_sendable_payload(),
            run_active=self._run_active,
            stop_available=self._stop_available,
            can_save_chatbook=self._can_save_chatbook,
            send_blocked=self._caller_send_blocked,
            dispatch_recovery_blocked=self._dispatch_recovery_blocked,
            setup_blocked_reason=self._setup_blocked_reason,
            queue_blocked_reason=self._queue_blocked_reason,
            attachment_block=self._attachment_block,
            ephemeral=self._ephemeral,
            send_label=self._send_label,
            wake_turn_active=self._wake_turn_active,
            has_pending_attachments=self._has_pending_attachments,
            has_staged_evidence=self._has_staged_evidence,
            emergency_stop_held=self._emergency_stop_held,
            queue_count=self._queue_count,
            queue_cap=self._queue_cap,
            queue_owned=self._queue_owned,
        )

    def _inline_advisory_caps(
        self,
        *,
        active_raw_label: str,
        has_attachment: bool,
    ) -> tuple[bool, bool, int]:
        return compute_inline_advisory_caps(
            row_width=self._expanded_row_width(),
            left_cluster_width=self.LEFT_CLUSTER_WIDTH,
            actions_width=self._actions_row_width(attachment_visible=has_attachment),
            advisory_margin_allowance=self.ADVISORY_MARGIN_ALLOWANCE,
            draft_min_render_width=self.DRAFT_MIN_RENDER_WIDTH,
            attachment_min_legible_width=self.ATTACHMENT_INDICATOR_MIN_LEGIBLE_WIDTH,
            attachment_max_width=self.ATTACHMENT_INDICATOR_MAX_WIDTH,
            active_raw_label=active_raw_label,
            has_attachment=has_attachment,
        )

    def _send_reason_width_cap(self) -> int:
        try:
            row = self.query_one("#console-composer-expanded", Horizontal)
        except NoMatches:
            return self.SEND_REASON_MAX_WIDTH
        row_width = int(row.content_region.width)
        if row_width <= 0:
            return self.SEND_REASON_MAX_WIDTH
        reserved = self.LEFT_CLUSTER_WIDTH + self._actions_row_width()
        required_draft_box = max(int(row_width * 0.55), self.DRAFT_MIN_RENDER_WIDTH) + 3  # 2 pad + 1 cursor
        budget = (
            row_width
            - reserved
            - self.ADVISORY_MARGIN_ALLOWANCE
            - required_draft_box
            - self._voice_chip_last_width
        )
        if budget < self.SEND_REASON_MIN_LEGIBLE_WIDTH:
            return 0
        return min(self.SEND_REASON_MAX_WIDTH, budget)

    def _sync_send_disabled_reason(self, reason: str, *, muted: bool) -> None:
        try:
            strip = self.query_one("#console-send-disabled-reason", Static)
        except NoMatches:
            return
        if reason:
            rendered = format_console_reason_chrome(reason, dash=resolve_glyph("—"))
            if self.has_class("console-composer-setup-blocked"):
                reason_content = Content.from_markup(
                    "[@click=app.run_setup_wizard]$reason $arrow[/]",
                    reason=rendered,
                    arrow=resolve_glyph("›"),
                )
            else:
                reason_content = Content(rendered)
            if not isinstance(strip.content, Content) or strip.content != reason_content:
                strip.update(reason_content)
            cap = self._send_reason_width_cap()
        else:
            _clear_static_content(strip)
            cap = 0
        visible = cap > 0
        classes = {name for name in strip.classes if not name.startswith(("w-", "h-"))}
        classes.update(("w-auto", "h-1") if visible else ("w-0", "h-0"))
        idle = "console-send-disabled-reason-idle"
        if muted:
            classes.add(idle)
        else:
            classes.discard(idle)
        if strip.styles.inline.has_rule("width"):
            strip.set_styles(width=None)
        if strip.styles.inline.has_rule("height"):
            strip.set_styles(height=None)
        strip.set_classes(classes)
        strip.styles.min_width = 0
        strip.styles.max_width = cap
        strip.styles.min_height = 1 if visible else 0
        strip.styles.display = (
            "block" if visible and not self._voice_full_width_preparing else "none"
        )

    def _send_price_is_available(self) -> bool:
        provider = self._send_price_available_provider
        if provider is None:
            return True
        try:
            return bool(provider(self.draft_text()))
        except Exception:  # noqa: BLE001
            return True

    def _derive_send_price_tooltip(self) -> str:
        provider = self._send_price_tooltip_provider
        if provider is None:
            return self.SEND_READY_TOOLTIP
        try:
            tooltip = provider(self.draft_text())
        except Exception:  # noqa: BLE001
            return self.SEND_PRICE_UNAVAILABLE_TOOLTIP
        return tooltip or self.SEND_READY_TOOLTIP

    @staticmethod
    def _node_is_send(node: Any | None, send_button: Button) -> bool:
        if node is None:
            return False
        return any(
            candidate is send_button
            for candidate in getattr(node, "ancestors_with_self", ())
        )

    def _pointer_is_on_send(self, send_button: Button) -> bool:
        try:
            under_pointer = self.app.mouse_over
        except Exception:  # noqa: BLE001
            return False
        return self._node_is_send(under_pointer, send_button)

    def _refresh_send_price_for_pointer(self) -> None:
        if not self._send_price_available:
            return
        try:
            send_button = self.query_one("#console-send-message", Button)
        except NoMatches:
            return
        send_button.tooltip = (
            self._derive_send_price_tooltip()
            if self._pointer_is_on_send(send_button)
            else self._ready_action_tooltip
        )

    def on_enter(self, event: Enter) -> None:
        self._refresh_send_price_for_pointer()

    def on_leave(self, event: Leave) -> None:
        self._refresh_send_price_for_pointer()

    def show_send_acknowledged(self, label: str, reason: str) -> None:
        """Render acknowledged Send progress before worker custody finishes."""
        self._send_label = label
        self._send_blocked = True
        self._queue_blocked_reason = reason
        self._sync_current_action_state()

    def _shows_draft_being_sent(self) -> bool:
        """Whether the shown draft is, unedited, the one a send in flight took."""
        ctrl = self._controller_or_init()
        return (
            self._sending_draft_revision == (ctrl.generation, ctrl.edit_serial)
            and self._send_blocked
            and self._queue_blocked_reason
            in (QUEUE_REASON_PREPARING, QUEUE_REASON_RECEIVED_PREPARING)
            and bool(self.draft_text())
        )

    def _sync_sending_height_freeze(self) -> None:
        """Freeze or release ``ConsoleDraftTextArea`` auto-growth around in-flight send."""
        editor = self._draft_editor_or_none()
        if editor is None:
            return
        frozen = (
            self._draft_geometry_signature[0]
            if (self._draft_geometry_signature is not None and self._shows_draft_being_sent())
            else None
        )
        was_frozen = editor._frozen_max_rows
        if frozen != was_frozen:
            editor.set_frozen_max_rows(frozen)
            if frozen is None:
                self._apply_draft_height(editor._target_height())
                self._sync_overflow_badge()

    def note_draft_sending(self, stash: ConsoleDraftStash | None) -> None:
        """Track the in-flight captured revision without shifting height."""
        revision = None if stash is None else (stash.generation, stash.edit_serial)
        if revision == self._sending_draft_revision:
            return
        held = revision is None and self._shows_draft_being_sent()
        self._sending_draft_revision = revision
        self._sync_sending_height_freeze()
        if held and self.is_mounted:
            self.call_after_refresh(self._refresh_frozen_draft_height)

    def _refresh_frozen_draft_height(self) -> None:
        self._sync_sending_height_freeze()
        editor = self._draft_editor_or_none()
        if editor is not None:
            self._apply_draft_height(editor._target_height())
            self._sync_overflow_badge()

    def sync_action_state(
        self,
        *,
        has_draft: bool,
        run_active: bool,
        can_save_chatbook: bool,
        send_blocked: bool = False,
        setup_blocked_reason: str | ConsoleBlockedReason = "",
        ephemeral: bool = False,
        send_label: str = "Send",
        wake_turn_active: bool = False,
        dispatch_recovery_blocked: bool = False,
        queue_blocked_reason: str = "",
        stop_available: bool | None = None,
        attachment_block: ConsoleAttachmentBlock | None = None,
        has_pending_attachments: bool = False,
        has_staged_evidence: bool = False,
        emergency_stop_held: bool = False,
        queue_count: int | None = None,
        queue_cap: int = DEFAULT_QUEUE_CAP,
        queue_owned: bool | None = None,
    ) -> None:
        """Refresh composer action priority and disabled state."""
        applied = apply_composer_action_state(
            self,
            has_draft=has_draft,
            run_active=run_active,
            can_save_chatbook=can_save_chatbook,
            send_blocked=send_blocked,
            setup_blocked_reason=setup_blocked_reason,
            ephemeral=ephemeral,
            send_label=send_label,
            wake_turn_active=wake_turn_active,
            dispatch_recovery_blocked=dispatch_recovery_blocked,
            queue_blocked_reason=queue_blocked_reason,
            stop_available=stop_available,
            attachment_block=attachment_block,
            has_pending_attachments=has_pending_attachments,
            has_staged_evidence=has_staged_evidence,
            emergency_stop_held=emergency_stop_held,
            queue_count=queue_count,
            queue_cap=queue_cap,
            queue_owned=queue_owned,
            send_button_width_fn=send_button_width_for,
            restyle_button_fn=_restyle_button_once,
            raw_cli_presentation=_RAW_CLI_PRESENTATION,
        )
        if applied is None:
            return
        (
            stop_button,
            reason,
            _reason_changed,
            effective_send_blocked,
            _setup_reason_changed,
        ) = applied
        redirect_visible = bool(run_active) and self._redirect_budgeted
        self._sync_send_disabled_reason(reason, muted=not effective_send_blocked)

        stop_label = resolve_glyph_text("■ Stop")
        stop_button.disabled = False
        if str(stop_button.label) != stop_label:
            stop_button.label = stop_label
        stop_variant = "error" if self._stop_available else "default"
        stop_classes = {
            "console-stop-active": self._stop_available,
            "console-stop-idle": not self._stop_available,
            "console-action-disabled": not self._stop_available,
        }
        if (
            stop_button.variant != stop_variant
            or any(stop_button.has_class(k) != v for k, v in stop_classes.items())
        ):
            _restyle_button_once(stop_button, stop_variant, stop_classes)
        stop_button.tooltip = "Stop this tab's run." if self._stop_available else None

        try:
            stop_trigger = self.query_one("#console-stop-menu-trigger", Button)
        except NoMatches:
            stop_trigger = None
        if stop_trigger is not None:
            stop_trigger.disabled = not self._stop_available
            if (
                stop_trigger.variant != stop_variant
                or any(stop_trigger.has_class(k) != v for k, v in stop_classes.items())
            ):
                _restyle_button_once(stop_trigger, stop_variant, stop_classes)
            stop_trigger.tooltip = (
                "Run & sub-agent actions (Redirect, Stop all sub-agents)."
                if self._stop_available
                else None
            )

        try:
            redirect_button = self.query_one("#console-redirect-generation", Button)
        except NoMatches:
            redirect_button = None
        if not run_active:
            self.focus_draft_from(stop_button)
            if stop_trigger is not None:
                self.focus_draft_from(stop_trigger)
        if redirect_button is not None and not redirect_visible:
            self.focus_draft_from(redirect_button)
        if self._raw_cli_prefix_typed:
            self._sync_raw_cli_state(_from_action_sync=True)
        self._sync_sending_height_freeze()

    # -- Voice status & dictation helpers ------------------------------------

    def sync_voice_options_state(
        self,
        *,
        auto_speak_enabled: bool | None = None,
        auto_speak_paused: bool | None = None,
        hands_free_active: bool | None = None,
        hands_free_starting: bool | None = None,
    ) -> None:
        prev_pinned = self._hands_free_active or self._hands_free_starting
        if auto_speak_enabled is not None:
            self._auto_speak_enabled = bool(auto_speak_enabled)
        if auto_speak_paused is not None:
            self._auto_speak_paused = self._auto_speak_enabled and bool(auto_speak_paused)
        if hands_free_active is not None:
            self._hands_free_active = bool(hands_free_active)
        if hands_free_starting is not None:
            self._hands_free_starting = self._hands_free_active and bool(hands_free_starting)
        active = bool(
            self._auto_speak_enabled or self._hands_free_active or self._hands_free_starting
        )
        for selector in ("#console-dictation", "#console-dictation-menu-trigger"):
            try:
                btn = self.query_one(selector, Button)
            except NoMatches:
                continue
            if btn.has_class("console-voice-options-active") != active:
                btn.set_class(active, "console-voice-options-active")
        next_pinned = self._hands_free_active or self._hands_free_starting
        if prev_pinned != next_pinned:
            self._sync_right_cluster_layout()

    def sync_dictation_state(self, state: _DictationState) -> None:
        """Refresh the microphone action for the current one-shot lifecycle."""
        _load_console_voice_states()
        entering_recording = (
            state == "recording" and self._dictation_state != "recording"
        )
        entering_starting = state == "starting" and self._dictation_state != "starting"
        state_changed = state != self._dictation_state
        self._dictation_state = state
        if state_changed:
            self._voice_segment_transcribing = False
            self._sync_right_cluster_layout()
        try:
            button = self.query_one("#console-dictation", Button)
        except NoMatches:
            return
        compact = self._dictation_compact_mode
        tooltips = {
            "idle": self.DICTATION_IDLE_TOOLTIP,
            "starting": f"Preparing the speech model {resolve_glyph('—')} press to cancel.",
            "recording": "Stop dictating and transcribe.",
            "transcribing": f"Transcribing{resolve_glyph('…')}",
        }
        unavailable = state == "idle" and not self._dictation_available
        desired_label = self._dictation_button_label(state, compact=compact)
        if str(button.label) != desired_label:
            button.label = desired_label
        button.tooltip = (
            self._dictation_unavailable_tooltip if unavailable else tooltips[state]
        )
        button.disabled = state == "transcribing"
        desired_variant = "warning" if state == "recording" else "default"
        button.variant = desired_variant
        button.set_class(state == "recording", "console-dictation-recording")
        button.set_class(unavailable, "console-dictation-unavailable")
        try:
            trigger = self.query_one("#console-dictation-menu-trigger", Button)
        except NoMatches:
            trigger = None
        if trigger is not None:
            trigger.variant = desired_variant
            trigger.set_class(state == "recording", "console-dictation-recording")

        if state == "idle":
            self._voice_partial = ""
            self._voice_elapsed_seconds = 0
            self._voice_preparing_message = ""
            self.set_voice_status(STATE_IDLE)
        elif state == "starting":
            if entering_starting:
                self._voice_partial = ""
                self._voice_elapsed_seconds = 0
                self._voice_preparing_message = ""
            self.set_voice_status(
                STATE_PREPARING,
                message=self._voice_preparing_message
                or resolve_chrome_glyphs(self.VOICE_CHIP_PREPARING_LABEL),
            )
        elif state == "recording":
            if entering_recording:
                self._voice_partial = ""
                self._voice_elapsed_seconds = 0
                self._voice_preparing_message = ""
            self.set_voice_status(
                STATE_LISTENING,
                partial=self._voice_partial,
                elapsed_seconds=self._voice_elapsed_seconds,
                segment_transcribing=self._voice_segment_transcribing,
            )
        elif state == "transcribing":
            self.set_voice_status(
                STATE_FINISHING,
                message=resolve_chrome_glyphs(self.VOICE_CHIP_TRANSCRIBING_LABEL),
            )

    def set_dictation_availability(self, *, available: bool, tooltip: str = "") -> None:
        self._dictation_available = bool(available)
        self._dictation_unavailable_tooltip = (
            "" if available else (tooltip or self.DICTATION_IDLE_TOOLTIP)
        )
        self.sync_dictation_state(self._dictation_state)

    def set_voice_preparing_message(self, text: str) -> None:
        _load_console_voice_states()
        if self._dictation_state != "starting":
            return
        self._voice_preparing_message = text
        self.set_voice_status(STATE_PREPARING, message=text)

    def set_voice_partial(self, text: str) -> None:
        _load_console_voice_states()
        if self._dictation_state != "recording":
            return
        self._voice_partial = text
        self._voice_segment_transcribing = False
        self.set_voice_status(
            STATE_LISTENING,
            partial=self._voice_partial,
            elapsed_seconds=self._voice_elapsed_seconds,
        )

    def set_voice_segment_transcribing(self, transcribing: bool) -> None:
        _load_console_voice_states()
        if self._dictation_state != "recording":
            return
        self._voice_segment_transcribing = transcribing
        self.set_voice_status(
            STATE_LISTENING,
            partial=self._voice_partial,
            elapsed_seconds=self._voice_elapsed_seconds,
            segment_transcribing=self._voice_segment_transcribing,
        )

    def tick_voice_elapsed(self) -> None:
        _load_console_voice_states()
        if self._dictation_state != "recording":
            return
        self._voice_elapsed_seconds += 1
        self.set_voice_status(
            STATE_LISTENING,
            partial=self._voice_partial,
            elapsed_seconds=self._voice_elapsed_seconds,
            segment_transcribing=self._voice_segment_transcribing,
        )

    def _voice_chip_width_cap(self) -> int:
        from .console_speech_controls import composer_voice_chip_width_cap

        return composer_voice_chip_width_cap(self)

    def set_voice_status(
        self,
        state: str,
        *,
        partial: str = "",
        elapsed_seconds: int = 0,
        message: str = "",
        segment_transcribing: bool = False,
    ) -> None:
        """Render voice status while retaining this composer's state and widgets."""
        from .console_speech_controls import set_composer_voice_status

        set_composer_voice_status(
            self,
            state,
            partial=partial,
            elapsed_seconds=elapsed_seconds,
            message=message,
            segment_transcribing=segment_transcribing,
        )

    def _sync_full_width_voice_presentation(self, active: bool) -> None:
        from .console_speech_controls import sync_full_width_composer_voice_presentation

        sync_full_width_composer_voice_presentation(self, active)
        self._sync_overflow_badge()

    # -- Prompt-improvement transactions (ADR-297) ---------------------------

    def invalidate_improvement_undo(self) -> None:
        self._controller_or_init().invalidate_improvement_undo()
        self._sync_improvement_recovery()

    def take_improvement_undo_snapshot(self) -> ComposerDraftSnapshot | None:
        ctrl = self._controller_or_init()
        state = ctrl._improvement_undo
        ctrl._improvement_undo = None
        self._sync_improvement_recovery()
        return None if state is None else state.snapshot

    @staticmethod
    def _snapshot_improvement_review_text(snapshot: ComposerDraftSnapshot) -> str:
        return ConsoleDraftController._snapshot_review_text(snapshot)

    def improvement_comparison(self) -> tuple[str, str] | None:
        before = self._improvement_undo
        if before is None:
            return None
        after = self.capture_draft_snapshot()
        return (
            self._snapshot_improvement_review_text(before),
            self._snapshot_improvement_review_text(after),
        )

    def _sync_improvement_recovery(self) -> None:
        visible = self._improvement_undo is not None
        if visible == self._improvement_recovery_visible:
            return
        try:
            recovery = self.query_one("#console-prompt-improvement-recovery", Horizontal)
            undo = self.query_one("#console-prompt-improvement-undo", Button)
            review = self.query_one("#console-prompt-improvement-review", Button)
        except NoMatches:
            return
        recovery.styles.display = "block" if visible else "none"
        undo.disabled = not visible
        review.disabled = not visible
        undo.can_focus = visible
        review.can_focus = visible
        self._improvement_recovery_visible = visible
        editor = self._draft_editor_or_none()
        self._apply_draft_height(editor._target_height() if editor is not None else self.MIN_DRAFT_ROWS)

    @staticmethod
    def _validate_snapshot_shape(snapshot: ComposerDraftSnapshot) -> None:
        _validate_snapshot_shape_impl(snapshot)

    @staticmethod
    def _snapshot_segment_is_paste_block(segment: ComposerDraftSegmentSnapshot) -> bool:
        return _snapshot_segment_is_paste_block_impl(segment)

    @staticmethod
    def _snapshot_generated_boundaries_are_owned(
        segments: tuple[ComposerDraftSegmentSnapshot, ...],
    ) -> bool:
        return _snapshot_generated_boundaries_are_owned_impl(segments)

    def _validated_apply_parts(
        self,
        snapshot: ComposerDraftSnapshot,
        rewritten_model_text: str,
    ) -> tuple[list[_DraftSegment], str]:
        return _validate_apply_parts_impl(
            self._placeholder_secret,
            snapshot,
            rewritten_model_text,
        )

    def capture_draft_snapshot(self) -> ComposerDraftSnapshot:
        """Capture an exact SHA-256-sealed snapshot of the current draft state."""
        ctrl = self._controller_or_init()
        return ctrl.capture_improvement_snapshot(selection=self._current_selection())

    def project_snapshot_for_model(
        self,
        snapshot: ComposerDraftSnapshot,
        *,
        request_nonce: str,
    ) -> ComposerModelProjection:
        """Project improvable text while replacing inline files with opaque tokens."""
        return _project_snapshot_with_secret(
            self._placeholder_secret,
            snapshot,
            request_nonce=request_nonce,
        )

    def validate_improvement(
        self,
        snapshot: ComposerDraftSnapshot,
        rewritten_model_text: str,
    ) -> None:
        self._controller_or_init()._assert_live_snapshot(
            snapshot, current_selection=self._current_selection()
        )
        self._validated_apply_parts(snapshot, rewritten_model_text)

    def apply_improvement(
        self,
        snapshot: ComposerDraftSnapshot,
        rewritten_model_text: str,
    ) -> ComposerDraftSnapshot | None:
        """Atomically apply a validated improvement result or fail closed."""
        applied = self._controller_or_init().apply_snapshot_improvement(
            snapshot,
            rewritten_model_text,
            current_selection=self._current_selection(),
        )
        if applied is None:
            return None
        self._cursor_canon_override = None
        self._clear_draft_selection()
        self._undo_stack = []
        self._redo_stack = []
        self._coalescing_active = False
        self._sync_improvement_recovery()
        self._sync_after_controller_mutation(history_navigating=None)
        return applied

    def replace_snapshot_as_paste(
        self,
        snapshot: ComposerDraftSnapshot,
        text: str,
    ) -> ComposerDraftSnapshot | None:
        """Replace an exact captured snapshot with replacement text via paste rules."""
        applied = self._controller_or_init().replace_snapshot_as_paste(
            snapshot,
            text,
            current_selection=self._current_selection(),
            collapse_large_pastes_enabled=self.collapse_large_pastes_enabled,
        )
        if applied is None:
            return None
        ctrl = self._controller_or_init()
        self._cursor_canon_override = (
            len(text) if (ctrl.paste_chips and text) else None
        )
        self._clear_draft_selection()
        self._undo_stack = []
        self._redo_stack = []
        self._coalescing_active = False
        self._sync_improvement_recovery()
        self._sync_after_controller_mutation(history_navigating=None)
        return applied

    def restore_snapshot(self, snapshot: ComposerDraftSnapshot) -> None:
        """Atomically restore an exact ``ComposerDraftSnapshot`` without calling ``load_draft``."""
        self._validate_snapshot_shape(snapshot)
        self._clear_raw_cli_provenance()
        ctrl = self._controller_or_init()
        stash = ctrl.build_stash_from_segments(snapshot.segments)
        ctrl.restore_stash(stash)
        ctrl._edit_serial = snapshot.edit_serial
        buf_off, snapped = self._buffer_offset_for_canonical(snapshot.cursor_index)
        ctrl._cursor_loc = _offset_to_cursor_loc(ctrl.text, buf_off)
        self._cursor_canon_override = snapped
        self._draft_selection_all = snapshot.selection == "all"
        self._draft_selection_range = (
            snapshot.selection if isinstance(snapshot.selection, tuple) else None
        )
        self._undo_stack = []
        self._redo_stack = []
        self._coalescing_active = False
        self.invalidate_improvement_undo()
        self._sync_after_controller_mutation(history_navigating=None)

    def undo_improvement(self) -> bool:
        """Restore and consume the active one-shot improvement transaction."""
        snapshot = self.take_improvement_undo_snapshot()
        if snapshot is None:
            return False
        self.restore_snapshot(snapshot)
        return True

    def capture_transaction_checkpoint(self) -> ComposerTransactionCheckpoint:
        return ComposerTransactionCheckpoint(
            draft=self.capture_draft_snapshot(),
            undo_stack=tuple(self._undo_stack),
            redo_stack=tuple(self._redo_stack),
            improvement_undo=self._improvement_undo,
            coalescing_active=self._coalescing_active,
        )

    def rollback_transaction(self, checkpoint: ComposerTransactionCheckpoint) -> None:
        _validate_transaction_checkpoint_impl(
            checkpoint, structured_segment_cap=self.UNDO_STRUCTURED_SEGMENT_CAP
        )
        self.restore_snapshot(checkpoint.draft)
        self._undo_stack = list(checkpoint.undo_stack)
        self._redo_stack = list(checkpoint.redo_stack)
        if checkpoint.improvement_undo is not None:
            from ...UI.Console_Modules.draft_controller import _ImprovementUndoState

            ctrl = self._controller_or_init()
            ctrl._improvement_undo = _ImprovementUndoState(
                snapshot=checkpoint.improvement_undo,
                text="",
                cursor_loc=(0, 0),
                paste_chips=(),
                has_literal_paste=False,
            )
        self._coalescing_active = checkpoint.coalescing_active
        self._sync_improvement_recovery()
        self._sync_current_action_state()

    # -- Scope changes, stashes & undo/redo history --------------------------

    def replace_draft_via_completion(self, text: str) -> None:
        """Replace draft from slash completion while remaining Ctrl+Z undoable."""
        self._record_undo_snapshot(coalesce=False)
        banked = self.export_undo_history()
        self.load_draft(text)
        self.restore_undo_history(banked)

    def load_draft(self, text: str, *, defer_action_state: bool = False) -> None:
        """Replace draft text programmatically, clearing undo stacks cleanly."""
        ctrl = self._controller_or_init()
        self._clear_draft_selection()
        self._cursor_canon_override = None
        ctrl.load_text(
            text,
            clear_improvement_undo=True,
            preserve_edit_serial=True,
        )
        self._undo_stack = []
        self._redo_stack = []
        self._coalescing_active = False
        self._sync_improvement_recovery()
        self._sync_editor_from_controller(history_navigating=False, suppress_changed=True)
        self._sync_deck_tray_if_chips_changed()
        self._sync_interaction_classes()
        self._emit_content_changed_if_needed()
        if defer_action_state:
            self.call_later(self._sync_current_action_state)
            return
        self._sync_current_action_state()

    def load_text(self, text: str) -> None:
        """Alias to ``load_draft`` for TextArea-like callers."""
        self.load_draft(text)

    def capture_draft_for_send(self) -> ConsoleDraftStash | None:
        """Capture the current draft + chips + provenance without mutating."""
        ctrl = self._controller_or_init()
        text = self.draft_text()
        if not text:
            ctrl._raw_cli_prefix_stage_one = False
            ctrl._raw_cli_prefix_typed = False
            self._sync_raw_cli_state()
            return None
        return ctrl.capture_stash()

    def capture_draft_stash(self) -> ConsoleDraftStash | None:
        """Alias to ``capture_draft_for_send``."""
        return self.capture_draft_for_send()

    def commit_captured_draft(self, stash: ConsoleDraftStash | None) -> bool:
        """Remove only the exact captured revision after runtime custody acceptance."""
        self.invalidate_improvement_undo()
        if stash is None:
            self.clear_history()
            return True
        if not self._controller_or_init().commit_captured_prefix(stash):
            return False
        self._cursor_canon_override = None
        self._clear_draft_selection()
        self._coalescing_active = False
        self._sync_after_controller_mutation()
        self.clear_history()
        return True

    def retire_captured_drafts(self) -> None:
        ctrl = self._controller_or_init()
        ctrl._spent_generations.append(ctrl._generation)
        ctrl._generation += 1
        ctrl._edit_serial += 1
        ctrl.invalidate_improvement_undo()
        self._sync_improvement_recovery()

    def spend_captured_draft(self, stash: ConsoleDraftStash | None) -> None:
        self._controller_or_init().spend_captured_draft(stash)

    def captured_draft_spent(self, stash: ConsoleDraftStash | None) -> bool:
        return self._controller_or_init().captured_draft_spent(stash)

    def stash_draft_for_send(self) -> ConsoleDraftStash | None:
        stash = self.capture_draft_for_send()
        self.commit_captured_draft(stash)
        return stash

    def stash_raw_cli_draft_for_send(self) -> ConsoleDraftStash | None:
        if not (self._raw_cli_prefix_typed and self.draft_text().startswith("! ")):
            return None
        return self.stash_draft_for_send()

    def restore_stashed_draft(self, stash: ConsoleDraftStash | None) -> None:
        """Prepend a rejected send's stash back ahead of any newly authored text."""
        if stash is None or not stash.segments:
            return
        self._controller_or_init().prepend_stashed_segments(stash)
        self._cursor_canon_override = None
        self._clear_draft_selection()
        self._coalescing_active = False
        self._sync_after_controller_mutation()

    def clear_draft(self, *, record_history: bool = False) -> None:
        """Clear draft buffer and staged chips, recording an undo step if requested."""
        if record_history and self._has_any_draft_content():
            self._record_undo_snapshot(coalesce=False)
        ctrl = self._controller_or_init()
        self._clear_draft_selection()
        self._cursor_canon_override = None
        ctrl.load_text("", clear_improvement_undo=True, preserve_edit_serial=True)
        self._coalescing_active = False
        self._sync_improvement_recovery()
        self._sync_after_controller_mutation()

    def clear_history(self) -> None:
        self._undo_stack = []
        self._redo_stack = []
        self._coalescing_active = False
        self._controller_or_init()._history_index = 0

    @classmethod
    def _history_entry_is_valid(cls, entry: object) -> bool:
        return _history_entry_is_valid_impl(
            entry, structured_segment_cap=cls.UNDO_STRUCTURED_SEGMENT_CAP
        )

    def _make_history_snapshot(self) -> _DraftHistorySnapshot:
        return self._controller_or_init().make_history_snapshot(
            self.cursor_index,
            recollapse_threshold=self.UNDO_RECOLLAPSE_CHAR_THRESHOLD,
            structured_segment_cap=self.UNDO_STRUCTURED_SEGMENT_CAP,
        )

    @classmethod
    def _evict_to_char_budget(cls, stack: list[_DraftHistorySnapshot]) -> None:
        total = sum(len(entry.text) for entry in stack)
        while total > cls.UNDO_HISTORY_CHAR_BUDGET and len(stack) > 1:
            removed = stack.pop(0)
            total -= len(removed.text)

    def _record_undo_snapshot(self, *, coalesce: bool) -> None:
        if coalesce and self._coalescing_active:
            return
        self._undo_stack.append(self._make_history_snapshot())
        if len(self._undo_stack) > self.UNDO_HISTORY_DEPTH_CAP:
            del self._undo_stack[0]
        self._evict_to_char_budget(self._undo_stack)
        self._redo_stack.clear()
        self._coalescing_active = coalesce

    def _apply_history_snapshot(self, snapshot: _DraftHistorySnapshot) -> None:
        self._clear_draft_selection()
        self._cursor_canon_override = (
            self._controller_or_init().apply_history_snapshot_state(
                snapshot,
                recollapse_threshold=self.UNDO_RECOLLAPSE_CHAR_THRESHOLD,
                structured_segment_cap=self.UNDO_STRUCTURED_SEGMENT_CAP,
            )
        )
        self._sync_improvement_recovery()
        self._sync_after_controller_mutation()

    def undo(self) -> bool:
        """Revert the most recent recorded mutation or removed PasteChip."""
        if not self._undo_stack:
            return self.restore_removed_paste_chip() is not None
        ctrl = self._controller_or_init()
        ctrl._edit_serial += 1
        self.invalidate_improvement_undo()
        current = self._make_history_snapshot()
        self._redo_stack.append(current)
        if len(self._redo_stack) > self.UNDO_HISTORY_DEPTH_CAP:
            del self._redo_stack[0]
        self._evict_to_char_budget(self._redo_stack)
        snapshot = self._undo_stack.pop()
        self._apply_history_snapshot(snapshot)
        self._coalescing_active = False
        return True

    def redo(self) -> bool:
        """Reapply the most recently undone composer draft mutation."""
        if not self._redo_stack:
            return False
        ctrl = self._controller_or_init()
        ctrl._edit_serial += 1
        self.invalidate_improvement_undo()
        current = self._make_history_snapshot()
        self._undo_stack.append(current)
        if len(self._undo_stack) > self.UNDO_HISTORY_DEPTH_CAP:
            del self._undo_stack[0]
        self._evict_to_char_budget(self._undo_stack)
        snapshot = self._redo_stack.pop()
        self._apply_history_snapshot(snapshot)
        self._coalescing_active = False
        return True

    def export_undo_history(self) -> ConsoleComposerUndoHistory:
        current = self._make_history_snapshot()
        undo_entries = _HistoryStack(
            list(self._undo_stack),
            current_text=current.text,
            current_segments=current.segments,
            current_cursor=current.cursor_index,
        )
        return (undo_entries, list(self._redo_stack))

    def restore_undo_history(self, history: ConsoleComposerUndoHistory | None) -> None:
        self._clear_raw_cli_provenance()
        undo_entries, redo_entries = history if history is not None else ([], [])
        current_text = getattr(undo_entries, "current_text", None)
        current_segments = getattr(undo_entries, "current_segments", None)
        current_cursor = getattr(undo_entries, "current_cursor", None)
        self._undo_stack = [
            entry for entry in undo_entries if self._history_entry_is_valid(entry)
        ]
        self._redo_stack = [
            entry for entry in redo_entries if self._history_entry_is_valid(entry)
        ]
        self._evict_to_char_budget(self._undo_stack)
        self._evict_to_char_budget(self._redo_stack)
        current = _DraftHistorySnapshot(
            text=current_text if type(current_text) is str else "",
            cursor_index=current_cursor if type(current_cursor) is int else -1,
            segments=current_segments if type(current_segments) is tuple else None,
        )
        if (
            current_segments is not None
            and current_text == self.draft_text()
            and self._history_entry_is_valid(current)
        ):
            ctrl = self._controller_or_init()
            ctrl.restore_stash(ctrl.build_stash_from_segments(current.segments or ()))
            buf_off, snapped = self._buffer_offset_for_canonical(current.cursor_index)
            ctrl._cursor_loc = _offset_to_cursor_loc(ctrl.text, buf_off)
            self._cursor_canon_override = snapped
            self._clear_draft_selection()
            self._sync_editor_from_controller(
                suppress_changed=True, notify_observer=False
            )
            self._sync_deck_tray_if_chips_changed()
            self._sync_interaction_classes()
            self._sync_current_action_state()
        self._coalescing_active = False

    # -- Programmatic editing, paste/file staging & caret operations ---------

    def _sync_mutation_done(
        self,
        ctrl: ConsoleDraftController,
        preserve_raw: bool,
        mutation_start: int,
        replaces_selection: bool,
    ) -> None:
        ctrl._history_index = 0
        ctrl._stashed_live_draft = None
        self._finish_raw_cli_mutation(
            preserve_raw,
            mutation_start=mutation_start,
            replaces_selection=replaces_selection,
        )
        self._sync_after_controller_mutation()

    def _live_editor_buf_offset(self, ctrl: ConsoleDraftController) -> int:
        editor = self._draft_editor_or_none()
        if (
            self._cursor_canon_override is None
            and editor is not None
            and editor.text == ctrl.text
        ):
            ctrl._cursor_loc = editor.cursor_location
        return _cursor_loc_to_offset(ctrl.text, ctrl.cursor_loc)

    def _insert_payload(
        self,
        payload: str,
        *,
        origin: Literal["paste", "file"],
        label: str | None = None,
        stage_if_allowed: bool,
        mark_literal_paste: bool,
    ) -> None:
        ctrl = self._controller_or_init()
        replaces_selection = self.has_text_selection()
        buf_offset = self._live_editor_buf_offset(ctrl)
        if self._refuse_raw_cli_insertion_at(
            payload,
            insert_offset=0 if self.has_full_draft_selection() else buf_offset,
            replaces_selection=replaces_selection,
        ):
            return
        preserve_raw = self._begin_raw_cli_mutation()
        ctrl._edit_serial += 1
        self.invalidate_improvement_undo()
        if not payload:
            self._finish_raw_cli_mutation(preserve_raw)
            self._sync_interaction_classes()
            self._sync_current_action_state()
            return
        self._record_undo_snapshot(coalesce=False)
        if self.has_full_draft_selection():
            ctrl.load_text("", preserve_edit_serial=True)
            self._clear_draft_selection()
            buf_offset = 0
        elif replaces_selection:
            buf_offset = self._delete_selected_range_in_controller()
        in_raw_command = self._keeps_raw_cli_prefix(
            preserve_raw, buf_offset, replaces_selection
        )
        if not in_raw_command and stage_if_allowed:
            insert_canon = self.cursor_index
            before_chip_id = next(
                (
                    chip.chip_id
                    for start, _end, chip in ctrl.chip_canonical_spans()
                    if ctrl._resolved_chip_anchor(chip, len(ctrl.text)) == buf_offset
                    and start >= insert_canon
                ),
                None,
            )
            ctrl.stage_paste_or_file(
                payload,
                origin=origin,
                label=label,
                insert_anchor=buf_offset,
                insert_before_chip_id=before_chip_id,
            )
            self._cursor_canon_override = insert_canon + len(payload)
        else:
            self._apply_literal_insert_in_controller(
                ctrl,
                payload,
                buf_offset,
                mark_literal_paste=mark_literal_paste,
            )
        self._sync_mutation_done(ctrl, preserve_raw, buf_offset, replaces_selection)

    def _apply_literal_insert_in_controller(
        self,
        ctrl: ConsoleDraftController,
        text: str,
        buf_offset: int,
        *,
        mark_literal_paste: bool = False,
    ) -> None:
        """Splice literal text into ``ctrl`` while preserving chip boundary cursor side."""
        self._cursor_canon_override = ctrl.apply_literal_insert(
            text,
            buf_offset,
            cursor_canon=self.cursor_index,
            mark_literal_paste=mark_literal_paste,
        )

    def insert_text(self, text: str) -> None:
        """Insert user-entered text at the current caret without paste collapse."""
        ctrl = self._controller_or_init()
        preserve_raw = self._begin_raw_cli_mutation()
        replaces_selection = self.has_text_selection()
        ctrl._edit_serial += 1
        self.invalidate_improvement_undo()
        if not text:
            self._finish_raw_cli_mutation(preserve_raw)
            self._sync_interaction_classes()
            self._sync_current_action_state()
            return
        self._record_undo_snapshot(coalesce=len(text) == 1 and text.isprintable())
        if self.has_full_draft_selection():
            ctrl.load_text("", preserve_edit_serial=True)
            self._clear_draft_selection()
        elif replaces_selection:
            self._delete_selected_range_in_controller()
        buf_offset = self._live_editor_buf_offset(ctrl)
        self._apply_literal_insert_in_controller(ctrl, text, buf_offset)
        self._sync_mutation_done(ctrl, preserve_raw, buf_offset, replaces_selection)

    def insert_quote(self, text: str) -> None:
        """Insert a transcript selection as a block quote at the caret."""
        if not text.strip():
            return
        quoted = "\n".join(
            f"> {line}" if line.strip() else ">" for line in text.splitlines()
        )
        self.insert_text(quoted)

    def _delete_selected_range_in_controller(self) -> int:
        """Remove active editor selection from controller and return start buf offset."""
        ctrl = self._controller_or_init()
        editor = self._draft_editor_or_none()
        if editor is not None and not editor.selection.is_empty:
            start_off = ctrl.delete_selected_range(*editor.selection)
            self._clear_draft_selection()
            return start_off
        self._clear_draft_selection()
        return _cursor_loc_to_offset(ctrl.text, ctrl.cursor_loc)

    def insert_pasted_text(self, text: str) -> None:
        """Insert pasted text, staging large non-raw chunks as ``PasteChip``s."""
        payload = _normalize_paste_payload(text)
        ctrl = self._controller_or_init()
        self._insert_payload(
            payload,
            origin="paste",
            stage_if_allowed=ctrl.should_collapse_paste(payload),
            mark_literal_paste=True,
        )

    def insert_text_as_paste(self, text: str) -> None:
        """Insert ``text`` through the OS paste staging contract."""
        self.insert_pasted_text(text)

    def insert_file_segment(self, text: str, label: str) -> None:
        """Insert an inline file as a labeled ``PasteChip`` (literal inside raw commands)."""
        self._insert_payload(
            text,
            origin="file",
            label=label,
            stage_if_allowed=True,
            mark_literal_paste=False,
        )

    def expand_paste_chip(self, chip_id: str | None = None) -> bool:
        """Expand the targeted (or latest) ``PasteChip`` back into the draft buffer."""
        ctrl = self._controller_or_init()
        if not ctrl.paste_chips:
            return False
        if chip_id is not None and not any(c.chip_id == chip_id for c in ctrl.paste_chips):
            return False
        self._record_undo_snapshot(coalesce=False)
        result = ctrl.expand_paste_chip(chip_id=chip_id)
        if result is None:
            self._undo_stack.pop()
            return False
        self._cursor_canon_override = None
        self._clear_draft_selection()
        self._coalescing_active = False
        self._sync_improvement_recovery()
        self._sync_after_controller_mutation()
        return True

    def expand_token_at_caret(self) -> bool:
        """Expand the ``PasteChip`` right after/under the caret, else the nearest."""
        ctrl = self._controller_or_init()
        spans = ctrl.chip_canonical_spans()
        if not spans:
            return False
        canon_cursor = self.cursor_index
        for start, end, chip in spans:
            if start <= canon_cursor < end:
                return self.expand_paste_chip(chip_id=chip.chip_id)
        for _start, end, chip in reversed(spans):
            if canon_cursor == end:
                return self.expand_paste_chip(chip_id=chip.chip_id)
        best_id: str | None = None
        best_gap: int | None = None
        for start, end, chip in spans:
            gap_here = min(abs(canon_cursor - start), abs(canon_cursor - end))
            if best_gap is None or gap_here < best_gap:
                best_gap = gap_here
                best_id = chip.chip_id
        return self.expand_paste_chip(chip_id=best_id)

    def remove_paste_chip(self, chip_id: str) -> PasteChip | None:
        """Remove a staged ``PasteChip`` and record it on both undo stack and slot."""
        ctrl = self._controller_or_init()
        if not any(chip.chip_id == chip_id for chip in ctrl.paste_chips):
            return None
        self._record_undo_snapshot(coalesce=False)
        removed = ctrl.remove_paste_chip(chip_id)
        if removed is None:
            self._undo_stack.pop()
            return None
        self._cursor_canon_override = None
        self._coalescing_active = False
        self._sync_improvement_recovery()
        self._sync_after_controller_mutation()
        return removed

    def restore_removed_paste_chip(self) -> PasteChip | None:
        """Restore the most recently removed ``PasteChip`` from its 1-slot buffer."""
        ctrl = self._controller_or_init()
        restored = ctrl.restore_removed_paste_chip()
        if restored is None:
            return None
        self._cursor_canon_override = None
        self._coalescing_active = False
        self._sync_improvement_recovery()
        self._sync_after_controller_mutation()
        return restored

    def _delete_single_side(self, *, backward: bool) -> None:
        ctrl = self._controller_or_init()
        preserve_raw = self._begin_raw_cli_mutation()
        ctrl._edit_serial += 1
        self.invalidate_improvement_undo()
        if self.has_full_draft_selection():
            self._record_undo_snapshot(coalesce=False)
            self.clear_draft()
            return
        canon_cursor = self.cursor_index
        full = self.draft_text()
        if not full or (backward and canon_cursor <= 0) or (not backward and canon_cursor >= len(full)):
            self._finish_raw_cli_mutation(preserve_raw)
            self._sync_interaction_classes()
            self._sync_current_action_state()
            return
        self._record_undo_snapshot(coalesce=False)
        target_chip = next(
            (
                chip
                for start, end, chip in ctrl.chip_canonical_spans()
                if (end == canon_cursor if backward else start == canon_cursor)
            ),
            None,
        )
        if target_chip is not None:
            ctrl._paste_chips = [c for c in ctrl._paste_chips if c.chip_id != target_chip.chip_id]
            new_canon = canon_cursor - len(target_chip.payload) if backward else canon_cursor
            buf_off, snapped = self._buffer_offset_for_canonical(new_canon)
            ctrl._cursor_loc = _offset_to_cursor_loc(ctrl.text, buf_off)
            self._cursor_canon_override = snapped
            self._finish_raw_cli_mutation(
                preserve_raw, mutation_start=buf_off, replaces_selection=False
            )
        else:
            buf_off = self._live_editor_buf_offset(ctrl)
            del_at = buf_off - 1 if backward else buf_off
            if 0 <= del_at < len(ctrl.text):
                new_text = ctrl.text[:del_at] + ctrl.text[del_at + 1 :]
                ctrl._adjust_anchors_for_text_edit(ctrl.text, new_text)
                ctrl._text = new_text
                ctrl._cursor_loc = _offset_to_cursor_loc(new_text, del_at)
                self._cursor_canon_override = None
                self._finish_raw_cli_mutation(
                    preserve_raw, mutation_start=del_at, replaces_selection=False
                )
        self._sync_after_controller_mutation()

    def delete_left(self) -> None:
        """Delete the character or adjacent ``PasteChip`` immediately left of caret."""
        self._delete_single_side(backward=True)

    def delete_right(self) -> None:
        """Delete the character or adjacent ``PasteChip`` immediately right of caret."""
        self._delete_single_side(backward=False)

    def delete_word_left(self) -> bool:
        """Delete the whitespace + word run left of the caret."""
        ctrl = self._controller_or_init()
        preserve_raw = self._begin_raw_cli_mutation()
        ctrl._edit_serial += 1
        self.invalidate_improvement_undo()
        if self.has_full_draft_selection():
            self._record_undo_snapshot(coalesce=False)
            self.clear_draft()
            return True
        span = ctrl.word_left_span(self.cursor_index)
        if span is None:
            self._finish_raw_cli_mutation(preserve_raw)
            return False
        self._record_undo_snapshot(coalesce=False)
        self._delete_canonical_span(*span)
        buf_off = _cursor_loc_to_offset(ctrl.text, ctrl.cursor_loc)
        self._finish_raw_cli_mutation(
            preserve_raw, mutation_start=buf_off, replaces_selection=False
        )
        self._sync_after_controller_mutation()
        return True

    def delete_to_line_start(self) -> bool:
        """Delete from the current logical line start to the caret, keeping tail."""
        ctrl = self._controller_or_init()
        preserve_raw = self._begin_raw_cli_mutation()
        canon_cursor = self.cursor_index
        if canon_cursor == 0:
            self._finish_raw_cli_mutation(preserve_raw)
            return False
        full = self.draft_text()
        chip_ranges = tuple((s, e) for s, e, _ in ctrl.chip_canonical_spans())
        start = _cua_helpers.find_logical_line_start(full, canon_cursor, chip_ranges)
        if start == canon_cursor:
            self._finish_raw_cli_mutation(preserve_raw)
            return False
        ctrl._edit_serial += 1
        self.invalidate_improvement_undo()
        self._record_undo_snapshot(coalesce=False)
        self._clear_draft_selection()
        self._delete_canonical_span(start, canon_cursor)
        buf_off = _cursor_loc_to_offset(ctrl.text, ctrl.cursor_loc)
        self._finish_raw_cli_mutation(
            preserve_raw, mutation_start=buf_off, replaces_selection=False
        )
        self._sync_after_controller_mutation()
        return True

    def _delete_canonical_span(self, start: int, end: int) -> None:
        if start < end:
            self._cursor_canon_override = (
                self._controller_or_init().delete_canonical_span(start, end)
            )

    # -- Caret movement & prompt history -------------------------------------

    def _move_cursor_to(self, index: int) -> bool:
        ctrl = self._controller_or_init()
        ctrl.clear_raw_cli_stage_one()
        self._coalescing_active = False
        self._clear_draft_selection()
        previous = self.cursor_index
        clamped = max(0, min(index, len(self.draft_text())))
        self.set_cursor_index(clamped)
        self._sync_interaction_classes()
        return self.cursor_index != previous

    def move_cursor_left(self) -> bool:
        """Move caret left one character (jumping over a staged ``PasteChip`` atomically)."""
        canon = self.cursor_index
        if canon <= 0:
            return self._move_cursor_to(0)
        for start, end, _ in self._controller_or_init().chip_canonical_spans():
            if start < canon <= end:
                return self._move_cursor_to(start)
        return self._move_cursor_to(canon - 1)

    def move_cursor_right(self) -> bool:
        """Move caret right one character (jumping over a staged ``PasteChip`` atomically)."""
        canon = self.cursor_index
        full_len = len(self.draft_text())
        if canon >= full_len:
            return self._move_cursor_to(full_len)
        for start, end, _ in self._controller_or_init().chip_canonical_spans():
            if start <= canon < end:
                return self._move_cursor_to(end)
        return self._move_cursor_to(canon + 1)

    def move_cursor_up(self) -> bool:
        """Move caret up one visual/logical line."""
        editor = self._draft_editor_or_none()
        if editor is not None:
            if editor.navigator.is_first_wrapped_line(editor.cursor_location):
                return False
            before = editor.cursor_location
            editor.action_cursor_up()
            self._coalescing_active = False
            self._clear_draft_selection()
            self._cursor_canon_override = None
            return editor.cursor_location != before
        ctrl = self._controller_or_init()
        row, col = ctrl.cursor_loc
        if row <= 0:
            return self._move_cursor_to(self.cursor_index)
        lines = ctrl.text.split("\n")
        target_col = min(col, len(lines[row - 1]))
        ctrl._cursor_loc = (row - 1, target_col)
        self._cursor_canon_override = None
        return True

    def move_cursor_down(self) -> bool:
        """Move caret down one visual/logical line."""
        editor = self._draft_editor_or_none()
        if editor is not None:
            if editor.navigator.is_last_wrapped_line(editor.cursor_location):
                return False
            before = editor.cursor_location
            editor.action_cursor_down()
            self._coalescing_active = False
            self._clear_draft_selection()
            self._cursor_canon_override = None
            return editor.cursor_location != before
        ctrl = self._controller_or_init()
        lines = ctrl.text.split("\n")
        row, col = ctrl.cursor_loc
        if row >= len(lines) - 1:
            return self._move_cursor_to(self.cursor_index)
        target_col = min(col, len(lines[row + 1]))
        ctrl._cursor_loc = (row + 1, target_col)
        self._cursor_canon_override = None
        return True

    def move_cursor_home(self) -> bool:
        return self._move_cursor_to(0)

    def move_cursor_end(self) -> bool:
        return self._move_cursor_to(len(self.draft_text()))

    def set_prompt_history(self, history: PromptHistory | None) -> None:
        self._prompt_history = history
        self._controller_or_init().set_prompt_history(history)
        self._sync_ghost_text_on_editor()

    def _ghost_suffix(self) -> str:
        ctrl = self._controller_or_init()
        if (
            self._prompt_history is None
            or ctrl.history_index != 0
            or self.has_text_selection()
        ):
            return ""
        at_end = ctrl.cursor_loc == _offset_to_cursor_loc(ctrl.text, len(ctrl.text))
        return ctrl.ghost_suffix(ctrl.text, cursor_at_end=at_end)

    def accept_ghost_text(self) -> bool:
        suffix = self._ghost_suffix()
        if not suffix:
            return False
        self.insert_text(suffix)
        return True

    def _apply_history_recall_direction(
        self,
        direction: Literal[-1, 1],
        *,
        explicit_chord: bool = False,
    ) -> bool:
        if not explicit_chord and self.has_text_selection():
            return False
        editor = self._draft_editor_or_none()
        if not explicit_chord and editor is not None:
            if direction < 0 and not editor.navigator.is_first_wrapped_line(
                editor.cursor_location
            ):
                return False
            if direction > 0 and not editor.navigator.is_last_wrapped_line(
                editor.cursor_location
            ):
                return False
        ctrl = self._controller_or_init()
        result = ctrl.recall_history(
            direction,
            multiline=("\n" in ctrl.text),
            explicit_chord=explicit_chord,
            current_cursor=ctrl.cursor_loc,
        )
        if result is None:
            return False
        self._cursor_canon_override = None
        self._clear_draft_selection()
        self._undo_stack = []
        self._redo_stack = []
        self._coalescing_active = False
        self._sync_improvement_recovery()
        self._sync_editor_from_controller(
            history_navigating=(result.history_index < 0),
            suppress_changed=True,
        )
        self._sync_deck_tray_if_chips_changed()
        self._sync_interaction_classes()
        self._sync_current_action_state()
        self._emit_content_changed_if_needed()
        return True

    def recall_history_previous(self) -> bool:
        return self._apply_history_recall_direction(-1, explicit_chord=False)

    def recall_history_next(self) -> bool:
        return self._apply_history_recall_direction(1, explicit_chord=False)

    # -- Compatibility key routing for unit-test direct callers --------------

    def _post_draft_changed(self, *, is_insertion: bool) -> None:
        if not self._suppress_editor_messages:
            self.post_message(
                ConsoleComposerBar.DraftChanged(self, is_insertion=is_insertion)
            )

    def handle_console_key(self, event: Key) -> bool:
        """Compatibility key router for tests/callers driving ``handle_console_key`` directly."""
        ctrl = self._controller_or_init()

        completes_raw = (
            ctrl._raw_cli_prefix_stage_one
            and event.is_printable
            and event.character == " "
            and not _is_modified_chord(event.key)
            and ctrl.text == "!"
            and ctrl.cursor_loc == (0, 1)
            and not self.has_text_selection()
        )
        if ctrl._raw_cli_prefix_stage_one and not completes_raw:
            ctrl._raw_cli_prefix_stage_one = False

        if event.key == EXPAND_TOKEN_KEY and self.expand_token_at_caret():
            event.stop()
            event.prevent_default()
            return True
        if event.key in {"ctrl+a", "super+a", "cmd+a", "meta+a"}:
            self.select_all_draft()
            event.stop()
            event.prevent_default()
            return True
        nav_actions = {
            "left": self.move_cursor_left,
            "home": self.move_cursor_home,
            "end": self.move_cursor_end,
        }
        if event.key in nav_actions:
            nav_actions[event.key]()
            event.stop()
            event.prevent_default()
            return True
        if event.key == "right":
            if not self.accept_ghost_text():
                self.move_cursor_right()
            event.stop()
            event.prevent_default()
            return True
        if event.key in {"up", "down"}:
            recalled_or_moved = (
                (self.recall_history_previous() or self.move_cursor_up())
                if event.key == "up"
                else (self.recall_history_next() or self.move_cursor_down())
            )
            if recalled_or_moved:
                event.stop()
                event.prevent_default()
                return True
            return False
        del_actions = {
            "backspace": self.delete_left,
            "ctrl+h": self.delete_left,
            "delete": self.delete_right,
            "ctrl+w": self.delete_word_left,
        }
        if event.key in del_actions:
            del_actions[event.key]()
            self._post_draft_changed(is_insertion=False)
            event.stop()
            event.prevent_default()
            return True
        if event.key in ("shift+enter", "ctrl+j"):
            self.insert_text("\n")
            self._post_draft_changed(is_insertion=True)
            event.stop()
            event.prevent_default()
            return True
        if _cua_helpers.handle_composer_cua_clear_key(self, event):
            return True
        if (
            event.is_printable
            and event.character is not None
            and not _is_modified_chord(event.key)
        ):
            starts_raw = (
                event.character == "!"
                and ctrl.text == ""
                and ctrl.cursor_loc == (0, 0)
                and not ctrl.paste_chips
                and not self.has_text_selection()
            )
            self.insert_text(event.character)
            if starts_raw and ctrl.text == "!":
                ctrl._raw_cli_prefix_stage_one = True
            elif completes_raw and ctrl.text.startswith("! "):
                ctrl._raw_cli_prefix_typed = True
            self._sync_raw_cli_state()
            self._post_draft_changed(is_insertion=True)
            event.stop()
            event.prevent_default()
            return True
        return False

    # -- Editor hook callbacks & TextArea message handlers -------------------

    def _on_editor_before_edit(
        self,
        typed_key: str | None,
        from_paste: bool,
        replaces_selection: bool,
    ) -> None:
        self._controller_or_init()._pending_cursor_canon = self.cursor_index
        coalesce = (
            not from_paste
            and not replaces_selection
            and typed_key is not None
            and len(typed_key) == 1
            and typed_key.isprintable()
        )
        self._record_undo_snapshot(coalesce=coalesce)

    def _on_editor_after_edit(
        self,
        typed_key: str | None,
        from_paste: bool,
    ) -> None:
        del typed_key, from_paste
        ctrl = self._controller_or_init()
        after_canon = ctrl._pending_after_edit_canon
        ctrl._pending_after_edit_canon = None
        if ctrl._paste_chips and after_canon is not None:
            self._cursor_canon_override = max(
                0, min(after_canon, len(ctrl.canonical_text()))
            )
        else:
            self._cursor_canon_override = None
        self._draft_selection_all = False
        self._draft_selection_range = None
        self._sync_sending_height_freeze()
        self._sync_improvement_recovery()
        self._sync_interaction_classes()
        self._notify_authored_draft_observer()

    def _on_editor_selection_moved(self) -> None:
        self._coalescing_active = False
        self._cursor_canon_override = None
        self._draft_selection_all = False
        self._draft_selection_range = None

    def _on_editor_boundary_nav(self, key: str) -> bool:
        """Handle Home/Left/Right when stepping across a ``PasteChip`` boundary."""
        ctrl = self._controller_or_init()
        if not ctrl.paste_chips:
            return False
        if key == "home":
            if any(anchor == 0 for anchor, _ in self._ordered_chips()):
                self.move_cursor_home()
                return True
            return False
        cur = self.cursor_index
        if key == "left":
            if any(
                c_end == cur and c_end > c_start
                for c_start, c_end, _c in ctrl.chip_canonical_spans()
            ):
                return self.move_cursor_left()
            return False
        if key == "right" and self._cursor_canon_override is not None:
            if any(
                c_start == cur and c_end > c_start
                for c_start, c_end, _c in ctrl.chip_canonical_spans()
            ):
                return self.move_cursor_right()
        return False

    def _editor_should_skip_up_down(self) -> bool:
        try:
            screen = self.screen
        except NoScreen:
            return False
        ensure_popup = getattr(screen, "_ensure_console_command_popup_current", None)
        if callable(ensure_popup):
            ensure_popup()
        popup_fn = getattr(screen, "_console_command_popup_or_none", None)
        popup = popup_fn() if callable(popup_fn) else None
        return bool(popup is not None and getattr(popup, "is_open", False))

    def _intercept_editor_paste(self, raw_text: str) -> bool:
        try:
            screen = self.screen
        except NoScreen:
            return False
        return _cua_helpers.handle_console_dropped_paste(screen, raw_text)

    def _validate_editor_paste(
        self,
        payload: str,
        insert_offset: int,
        selection_active: bool,
    ) -> tuple[bool, bool]:
        ctrl = self._controller_or_init()
        if self._refuse_raw_cli_insertion_at(
            payload,
            insert_offset=insert_offset,
            replaces_selection=selection_active,
        ):
            return (False, False)
        if self._keeps_raw_cli_prefix(
            ctrl.raw_cli_prefix_typed, insert_offset, selection_active
        ):
            return (True, False)
        return (True, True)

    @on(ConsoleDraftTextArea.Changed, "#console-draft-input")
    def _on_draft_editor_changed(self, event: ConsoleDraftTextArea.Changed) -> None:
        event.stop()
        editor = self._draft_editor_or_none()
        last_key = getattr(editor, "_last_edit_typed_key", None) if editor else None
        last_paste = bool(getattr(editor, "_last_edit_from_paste", False)) if editor else False
        is_insertion = bool(
            last_paste
            or (
                last_key is not None
                and (last_key == "\n" or (len(last_key) == 1 and last_key.isprintable()))
            )
        )
        if editor is not None:
            self._apply_draft_height(editor._target_height())
            self._sync_overflow_badge()
        self._sync_after_controller_mutation(sync_editor=False)
        self._post_draft_changed(is_insertion=is_insertion)

    @on(ConsoleDraftTextArea.SubmitRequested, "#console-draft-input")
    def _on_draft_editor_submit(self, event: ConsoleDraftTextArea.SubmitRequested) -> None:
        event.stop()
        self.post_message(ConsoleComposerBar.SubmitRequested(self))

    @on(ConsoleDraftTextArea.LargePasteCaptured, "#console-draft-input")
    def _on_draft_editor_large_paste(
        self, event: ConsoleDraftTextArea.LargePasteCaptured
    ) -> None:
        event.stop()
        ctrl = self._controller_or_init()
        self._record_undo_snapshot(coalesce=False)
        editor = self._draft_editor_or_none()
        anchor = event.insert_offset
        buffer_changed = False
        if editor is not None and not editor.selection.is_empty:
            anchor = self._delete_selected_range_in_controller()
            buffer_changed = True
        ctrl.stage_paste_or_file(
            event.text,
            origin="paste",
            insert_anchor=anchor,
        )
        ctrl._edit_serial += 1
        self._cursor_canon_override = self._canonical_offset_for_buffer(anchor) + len(
            event.text
        )
        self._clear_draft_selection()
        self._sync_improvement_recovery()
        if buffer_changed:
            self._sync_after_controller_mutation()
        else:
            self._sync_after_controller_mutation(sync_editor=False)
        self._post_draft_changed(is_insertion=True)

    @on(ConsoleDraftTextArea.ExpandPasteChipRequested, "#console-draft-input")
    def _on_draft_editor_expand_paste(
        self, event: ConsoleDraftTextArea.ExpandPasteChipRequested
    ) -> None:
        event.stop()
        if self.expand_token_at_caret():
            self._post_draft_changed(is_insertion=False)

    @on(ConsoleDraftTextArea.HistoryRecallRequested, "#console-draft-input")
    def _on_draft_editor_history_recall(
        self, event: ConsoleDraftTextArea.HistoryRecallRequested
    ) -> None:
        event.stop()
        if self._prompt_history is not None and not self._prompt_history.entry_texts() and not self._prompt_history._loaded:
            self.run_worker(
                self._load_and_recall_history(
                    event.direction, explicit_chord=event.explicit_chord
                ),
                exclusive=True,
                group="console-prompt-history",
                exit_on_error=False,
            )
            return
        self._apply_history_recall_direction(
            event.direction, explicit_chord=event.explicit_chord
        )

    async def _load_and_recall_history(
        self, direction: Literal[-1, 1], *, explicit_chord: bool
    ) -> None:
        if self._prompt_history is not None:
            await self._prompt_history.load()
        self._apply_history_recall_direction(direction, explicit_chord=explicit_chord)

    @on(ConsoleDraftTextArea.GhostTextAccepted, "#console-draft-input")
    def _on_draft_editor_ghost_accepted(
        self, event: ConsoleDraftTextArea.GhostTextAccepted
    ) -> None:
        event.stop()
        self._sync_interaction_classes()
        self._sync_current_action_state()
        self._notify_authored_draft_observer()
        self._emit_content_changed_if_needed()
        self._post_draft_changed(is_insertion=True)

    @on(ConsoleDraftTextArea.DraftCleared, "#console-draft-input")
    def _on_draft_editor_cleared(self, event: ConsoleDraftTextArea.DraftCleared) -> None:
        event.stop()
        ctrl = self._controller_or_init()
        had_chips = bool(ctrl.paste_chips)
        # Check if anything actually cleared (text clear ran via edit() OR chips remained)
        editor = self._draft_editor_or_none()
        cleared_text = bool(editor is not None and getattr(editor, "_last_edit_typed_key", None) == "__clear_draft__")
        if had_chips and not cleared_text:
            self._record_undo_snapshot(coalesce=False)
        if had_chips:
            ctrl._paste_chips = []
            ctrl._generation += 1
        ctrl._removed_chip_undo = None
        ctrl._raw_cli_prefix_stage_one = False
        ctrl._raw_cli_prefix_typed = False
        self._cursor_canon_override = 0
        self._coalescing_active = False
        self._sync_improvement_recovery()
        self._sync_deck_tray_if_chips_changed()
        self._sync_interaction_classes()
        self._sync_current_action_state()
        self._notify_authored_draft_observer()
        self._emit_content_changed_if_needed()
        if cleared_text or had_chips:
            self._post_draft_changed(is_insertion=False)
            self.notify(
                f"Draft cleared {resolve_glyph('—')} Ctrl+Z to undo",
                severity="information",
                markup=False,
            )

    @on(ConsoleDraftTextArea.CopyWithoutSelection, "#console-draft-input")
    def _on_draft_editor_copy_without_selection(
        self, event: ConsoleDraftTextArea.CopyWithoutSelection
    ) -> None:
        event.stop()
        self.notify("Select text to copy.", severity="information", markup=False)

    @on(ConsoleDraftTextArea.UndoRequested, "#console-draft-input")
    def _on_draft_editor_undo_requested(
        self, event: ConsoleDraftTextArea.UndoRequested
    ) -> None:
        event.stop()
        if self.undo():
            return
        if self.undo_improvement():
            return
        try:
            from .console_deck_tray import undo_last_deck_attachment

            undo_last_deck_attachment(self.screen)
        except Exception:
            return

    @on(ConsoleDraftTextArea.OverflowChanged, "#console-draft-input")
    def _on_draft_editor_overflow_changed(
        self, event: ConsoleDraftTextArea.OverflowChanged
    ) -> None:
        event.stop()
        editor = self._draft_editor_or_none()
        if editor is not None:
            self._apply_draft_height(editor._target_height())
        self._sync_overflow_badge()

    # -- Lifecycle, attachments, session status & compose --------------------

    def on_mount(self) -> None:
        self._watched_terminal_viewport = None
        self._draft_geometry_signature = None
        self._right_cluster_signature = None
        self._improvement_recovery_visible = None
        self._raw_cli_status_visible = None
        self._attachment_render_key = None
        self._overflow_badge_last = None
        editor = self._draft_editor_or_none()
        if editor is not None:
            editor.can_focus = self._draft_focusable
        self._sync_editor_from_controller(
            suppress_changed=True, notify_observer=False
        )
        self.watch(self.screen, "focused", lambda *_: self._sync_focus_cue(), init=False)
        self._sync_focus_cue()
        self._sync_interaction_classes()
        self._sync_improvement_recovery()
        self._sync_current_action_state()
        self.call_after_refresh(self._sync_right_cluster_layout)
        if self._prompt_history is not None:
            self.run_worker(
                self._prompt_history.load(),
                exclusive=False,
                group="console-prompt-history",
                exit_on_error=False,
            )

    def on_resize(self, event: Any) -> None:
        del event
        self._sync_right_cluster_layout()
        self._sync_raw_cli_state()
        if self._pending_attachment_label is not None:
            att_label, att_count, att_total = self._last_attachment_args
            self.set_pending_attachment_label(att_label, count=att_count, total=att_total)
        self._sync_send_disabled_reason(
            self._send_disabled_reason, muted=not self._send_blocked
        )
        if self._voice_status_last is not None:
            (
                voice_state,
                voice_partial,
                voice_elapsed,
                voice_message,
                voice_segment_transcribing,
            ) = self._voice_status_last
            self.set_voice_status(
                voice_state,
                partial=voice_partial,
                elapsed_seconds=voice_elapsed,
                message=voice_message,
                segment_transcribing=voice_segment_transcribing,
            )
        self.sync_compact_cap()

    def on_focus(self) -> None:
        self._sync_interaction_classes()
        self._sync_focus_cue()
        self._sync_ghost_text_on_editor()

    def on_blur(self) -> None:
        self._controller_or_init().clear_raw_cli_stage_one()
        self._sync_interaction_classes()
        self._sync_focus_cue()
        self._sync_ghost_text_on_editor()

    def on_descendant_focus(self, event: DescendantFocus) -> None:
        del event
        self._sync_interaction_classes()
        self._sync_focus_cue()
        self._sync_ghost_text_on_editor()

    def on_descendant_blur(self, event: DescendantBlur) -> None:
        del event
        if not self.draft_has_focus:
            self._controller_or_init().clear_raw_cli_stage_one()
        self._sync_interaction_classes()
        self._sync_focus_cue()
        self._sync_ghost_text_on_editor()

    @on(Button.Pressed, "#console-redirect-generation")
    def _return_focus_from_pressed_redirect(self, event: Button.Pressed) -> None:
        self.focus_draft_from(event.button)

    @on(Button.Pressed, "#console-send-message")
    def _stash_visible_send_draft(self, event: Button.Pressed) -> None:
        del event
        owner = self.screen
        if not hasattr(owner, "_console_pending_send_stash"):
            return
        if owner._console_pending_send_stash is None:
            owner._console_pending_send_stash = self.stash_raw_cli_draft_for_send()

    def sync_prompt_queue_state(self, *, count: int, paused: bool) -> None:
        self._queued_prompt_count = max(0, int(count))
        self._queue_paused = bool(paused)

    def set_collapsed(self, collapsed: bool) -> None:
        del collapsed
        return

    def _rederive_redirect_budget(self) -> None:
        if not self.is_mounted:
            return
        self._sync_right_cluster_layout()

    def sync_session_data(self, session_data: Any | None) -> None:
        """Refresh hidden accessibility/compat session summary text."""
        if session_data is None:
            status = self.DEFAULT_STATUS
        else:
            title = (
                sanitize_character_display_label(
                    getattr(session_data, "title", None),
                    max_characters=500,
                )
                or "Untitled session"
            )
            backend = (
                sanitize_character_display_label(
                    getattr(session_data, "runtime_backend", None),
                    max_characters=100,
                )
                or "local"
            )
            raw_assistant = (
                getattr(session_data, "assistant_id", None)
                or getattr(session_data, "character_name", None)
                or "General"
            )
            assistant = (
                sanitize_character_display_label(raw_assistant, max_characters=180)
                or "General"
            )
            workspace = (
                sanitize_character_display_label(
                    getattr(session_data, "workspace_id", None),
                    max_characters=180,
                )
                or "global"
            )
            status = (
                f"Active session: {title} | Backend: {backend} | "
                f"Assistant: {assistant} | Scope: {workspace}"
            )
        try:
            self.query_one("#console-composer-status", Static).update(Content(status))
        except NoMatches:
            return

    def set_pending_attachment_label(
        self,
        label: str | None,
        *,
        count: int = 0,
        total: int = 0,
    ) -> None:
        """Show or clear the inline pending-attachment badge when tray is absent."""
        normalized = label.strip() if label else None
        prev_has_attachment = self._pending_attachment_label is not None
        self._pending_attachment_label = normalized
        self._last_attachment_args = (normalized, count, total)
        try:
            indicator = self.query_one("#console-attachment-indicator", Static)
            actions = self.query_one("#console-composer-actions", Horizontal)
        except NoMatches:
            return
        deck_owned = self._deck_tray_owns_attachments()
        raw_active_label = (
            self._raw_cli_status_label()
            if (self._raw_cli_prefix_typed and self.draft_text().startswith("! "))
            else ""
        )
        _show_raw, show_att, att_max_width = self._inline_advisory_caps(
            active_raw_label=raw_active_label,
            has_attachment=(normalized is not None and not deck_owned),
        )
        effective_show_att = bool(
            normalized and show_att and not deck_owned and not self._voice_full_width_preparing
        )
        effective_max_width = att_max_width if effective_show_att else 0
        render_key = (
            normalized if not deck_owned else None,
            count if not deck_owned else 0,
            deck_owned,
            self._voice_full_width_preparing,
            effective_show_att,
            effective_max_width,
        )
        if render_key == self._attachment_render_key:
            return
        self._attachment_render_key = render_key
        text = (
            escape(resolve_glyph_text(f"📎 {normalized}"))
            if (normalized and not deck_owned)
            else ""
        )
        if indicator.content != text:
            indicator.update(text)
        _apply_box_layout_classes(
            indicator,
            w_cls="w-auto" if effective_show_att else "w-0",
            h_cls="h-1",
            min_height=1,
            max_width=effective_max_width,
            display="block" if effective_show_att else "none",
        )

        self._set_actions_row_width(actions, self._actions_row_width())
        if self._voice_full_width_preparing:
            self._sync_full_width_voice_presentation(True)
        elif prev_has_attachment != (normalized is not None) and self._raw_cli_prefix_typed:
            self._sync_raw_cli_state()

    @staticmethod
    def _configure_hidden_status(
        widget: Static,
        *,
        h_cls: str = "h-0",
        min_height: int = 0,
        max_width: int | None = None,
    ) -> Static:
        widget.styles.display = "none"
        _apply_box_layout_classes(
            widget,
            w_cls="w-0",
            h_cls=h_cls,
            min_width=0,
            min_height=min_height,
            max_width=max_width,
        )
        return widget

    def compose(self) -> ComposeResult:
        """Build the bounded Option B Command Deck composer row."""
        expanded = Horizontal(
            id="console-composer-expanded",
            classes="console-composer-presentation",
        )
        expanded.styles.display = "block"
        with expanded:
            menu_button = self._bounded_button(
                "+ Menu",
                width=self.LEFT_CLUSTER_WIDTH,
                id="console-composer-menu",
                classes="destination-action-button console-composer-menu-button",
                tooltip=(
                    "Composer menu: prompts, attach, save as Chatbook, "
                    "generate image or caption, impersonate."
                ),
            )
            menu_button.styles.line_pad = 0
            yield menu_button

            editor = ConsoleDraftTextArea(
                self._controller_or_init().text,
                id="console-draft-input",
                classes="console-draft-input w-fill",
                controller=self._controller_or_init(),
                max_rows=self.effective_max_draft_rows(),
                collapse_large_pastes=self.collapse_large_pastes,
                paste_collapse_threshold=self.paste_collapse_threshold,
                placeholder=resolve_chrome_glyphs(self.DRAFT_PLACEHOLDER),
                delegate_undo_redo=True,
                before_edit_callback=self._on_editor_before_edit,
                after_edit_callback=self._on_editor_after_edit,
                selection_moved_callback=self._on_editor_selection_moved,
                boundary_nav_callback=self._on_editor_boundary_nav,
                skip_up_down_if=self._editor_should_skip_up_down,
                paste_interceptor=self._intercept_editor_paste,
                paste_validator=self._validate_editor_paste,
            )
            editor.can_focus = self._draft_focusable
            yield editor

            overflow_badge = Static(
                "",
                id="console-draft-overflow",
                classes="console-draft-overflow",
                markup=False,
            )
            overflow_badge.can_focus = False
            overflow_badge.styles.display = "none"
            yield overflow_badge

            yield self._configure_hidden_status(
                Static("", id="console-composer-recovery", classes="console-composer-recovery")
            )
            yield self._configure_hidden_status(
                Static("", id="console-voice-status", classes="console-voice-status")
            )
            yield self._configure_hidden_status(
                Static(
                    Content(""),
                    id="console-raw-cli-status",
                    classes="console-voice-status console-voice-status-error",
                )
            )
            yield self._configure_hidden_status(
                Static(
                    "",
                    id="console-attachment-indicator",
                    classes="console-attachment-indicator",
                ),
                h_cls="h-1",
                min_height=1,
            )
            yield self._configure_hidden_status(
                Static(
                    self.DEFAULT_STATUS,
                    id="console-composer-status",
                    classes="console-composer-status console-hidden-control",
                )
            )
            disabled_reason = self._configure_hidden_status(
                Static(
                    "",
                    id="console-send-disabled-reason",
                    classes="console-send-disabled-reason",
                ),
                max_width=0,
            )
            disabled_reason.styles.text_overflow = "ellipsis"
            disabled_reason.styles.text_wrap = "nowrap"
            yield disabled_reason

            actions = Horizontal(
                id="console-composer-actions", classes="console-composer-actions"
            )
            self._set_actions_row_width(actions, self._actions_row_width())
            actions.remove_class(*(name for name in actions.classes if name.startswith("h-")))
            actions.set_styles(height=None)
            actions.add_class("h-1")
            actions.styles.min_height = 1
            actions.styles.max_height = 1
            with actions:
                send_button = self._bounded_button(
                    "Send",
                    width=6,
                    id="console-send-message",
                    classes="destination-action-button console-send-button",
                    variant="primary",
                    tooltip=self.SEND_READY_TOOLTIP,
                    disabled=True,
                )
                send_button.styles.line_pad = 0
                yield send_button
                redirect_button = self._bounded_button(
                    "Redirect",
                    width=REDIRECT_ACTION_WIDTH,
                    id="console-redirect-generation",
                    classes="destination-action-button console-redirect-button",
                    tooltip=(
                        "Cut off the current response and re-run this turn "
                        "with your typed correction. Completed tool results "
                        "are kept."
                    ),
                )
                redirect_button.styles.line_pad = 0
                redirect_button.styles.display = "none"
                yield redirect_button
                stop_button = self._bounded_button(
                    resolve_glyph_text("■ Stop"),
                    width=8,
                    id="console-stop-generation",
                    classes="destination-action-button console-stop-button console-split-primary m-left-1",
                    tooltip="Stop this tab's run.",
                )
                stop_button.styles.line_pad = 0
                stop_button.styles.display = "none"
                yield stop_button
                stop_trigger = self._bounded_button(
                    resolve_glyph_text("▾"),
                    width=2,
                    id="console-stop-menu-trigger",
                    classes="destination-action-button console-stop-button console-split-trigger",
                    tooltip="Run & sub-agent actions (Redirect, Stop all sub-agents).",
                )
                stop_trigger.styles.line_pad = 0
                stop_trigger.styles.display = "none"
                yield stop_trigger
                mic_button = self._bounded_button(
                    "Dictate",
                    width=9,
                    id="console-dictation",
                    classes="destination-action-button console-dictation-button console-split-primary m-left-1",
                    tooltip=self.DICTATION_IDLE_TOOLTIP,
                )
                mic_button.styles.line_pad = 0
                yield mic_button
                mic_trigger = self._bounded_button(
                    resolve_glyph_text("▾"),
                    width=2,
                    id="console-dictation-menu-trigger",
                    classes="destination-action-button console-dictation-button console-split-trigger",
                    tooltip="Voice options (Speak replies, Hands-free).",
                )
                mic_trigger.styles.line_pad = 0
                yield mic_trigger

        recovery_row = Horizontal(id="console-prompt-improvement-recovery")
        recovery_row.styles.display = "none"
        with recovery_row:
            yield Static(
                "Draft improved",
                id="console-prompt-improvement-status",
                markup=False,
            )
            undo_button = self._bounded_button(
                "Undo",
                width=8,
                id="console-prompt-improvement-undo",
                classes="destination-action-button",
                tooltip="Restore the draft from before this improvement.",
                disabled=True,
            )
            undo_button.styles.line_pad = 0
            undo_button.can_focus = False
            yield undo_button
            review_button = self._bounded_button(
                "Review changes",
                width=16,
                id="console-prompt-improvement-review",
                classes="destination-action-button",
                tooltip="Compare the original and improved drafts.",
                disabled=True,
            )
            review_button.styles.line_pad = 0
            review_button.can_focus = False
            yield review_button


_IDLE_VOICE_CALLBACKS = tuple(
    (
        name,
        function,
        function.__code__,
        function.__defaults__,
        function.__kwdefaults__,
        tuple((function.__kwdefaults__ or {}).items()),
    )
    for name in ("sync_dictation_state", "set_voice_status")
    for function in (getattr(ConsoleComposerBar, name),)
)
_IDLE_VOICE_LOADER = (
    _load_console_voice_states,
    _load_console_voice_states.__code__,
    _load_console_voice_states.__defaults__,
    _load_console_voice_states.__kwdefaults__,
    tuple((_load_console_voice_states.__kwdefaults__ or {}).items()),
)
