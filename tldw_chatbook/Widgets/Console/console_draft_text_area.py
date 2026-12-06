"""Native Textual 8.x TextArea subclass for the Console composer (ADR-375 Task 11).

Owns CUA plain-text editing, soft wrapping, large-paste interception,
adaptive height growth (1..3 / 1..6) with symmetric overflow cues, and
theme-token placeholder + italic history ghost rendering without polluting
App/Screen global shortcuts (`F6`, `Ctrl+K`, `PageUp`/`PageDown`, `Tab`).
"""

from __future__ import annotations

from collections.abc import Callable, Iterator
from contextlib import contextmanager
from typing import TYPE_CHECKING, Any, ClassVar, Literal

from rich.cells import cell_len
from rich.segment import Segment
from rich.style import Style
from textual import events
from textual.actions import SkipAction
from textual.app import ScreenStackError
from textual.binding import Binding
from textual.content import Content
from textual.dom import NoScreen
from textual.message import Message
from textual.message_pump import NoActiveAppError
from textual.reactive import reactive
from textual.strip import Strip
from textual.style import Style as ContentStyle
from textual.widgets import TextArea
from textual.widgets.text_area import Edit, EditResult, Location

from ...config import DEFAULT_CONSOLE_PASTE_COLLAPSE_THRESHOLD
from ...UI.Console_Modules.composer_dispatch_gate import (
    resolve_widget_placeholder_style,
)
from ..glyph_fallback import resolve_chrome_glyphs, resolve_glyph

if TYPE_CHECKING:
    from ...UI.Console_Modules.draft_controller import ConsoleDraftController

_MULTILINE_PASTE_LINE_THRESHOLD = 6
_CHORD_MODIFIER_PREFIXES = ("alt+", "ctrl+", "super+", "meta+", "cmd+")


def _is_modified_chord(key: str) -> bool:
    """Return True when ``key`` names a non-shift modifier chord."""
    return any(prefix in key for prefix in _CHORD_MODIFIER_PREFIXES)


def _clip_to_cells(text: str, max_cells: int) -> str:
    """Clip ``text`` to fit within ``max_cells`` terminal columns cleanly."""
    if max_cells <= 0 or not text:
        return ""
    acc: list[str] = []
    used = 0
    for ch in text:
        width = cell_len(ch)
        if used + width > max_cells:
            break
        acc.append(ch)
        used += width
    return "".join(acc)


def _normalize_paste_payload(raw_text: str) -> str:
    """Normalize CRLF/CR line endings while preserving raw LF structure."""
    if "\r" not in raw_text:
        return raw_text
    return raw_text.replace("\r\n", "\n").replace("\r", "\n")


class ConsoleDraftTextArea(TextArea, inherit_bindings=False):
    """Compact auto-growing CUA TextArea for the Console composer deck."""

    BINDINGS: ClassVar[list[Binding]] = [
        Binding("up", "cursor_up_or_history", "Cursor up", show=False),
        Binding("down", "cursor_down_or_history", "Cursor down", show=False),
        Binding("left", "cursor_left", "Cursor left", show=False),
        Binding(
            "right",
            "cursor_right_or_accept_ghost",
            "Cursor right or accept suggestion",
            show=False,
        ),
        Binding("alt+up", "history_recall(-1)", "Previous prompt", show=False),
        Binding("alt+down", "history_recall(1)", "Next prompt", show=False),
        Binding("ctrl+left,alt+b", "cursor_word_left", "Word left", show=False),
        Binding("ctrl+right,alt+f", "cursor_word_right", "Word right", show=False),
        Binding("home", "cursor_line_start", "Line start", show=False),
        Binding("end", "cursor_line_end", "Line end", show=False),
        Binding("ctrl+home", "cursor_document_start", "Draft start", show=False),
        Binding("ctrl+end", "cursor_document_end", "Draft end", show=False),
        Binding(
            "ctrl+shift+left",
            "cursor_word_left(True)",
            "Word left select",
            show=False,
        ),
        Binding(
            "ctrl+shift+right",
            "cursor_word_right(True)",
            "Word right select",
            show=False,
        ),
        Binding("shift+home", "cursor_line_start(True)", "Line start select", show=False),
        Binding("shift+end", "cursor_line_end(True)", "Line end select", show=False),
        Binding(
            "ctrl+shift+home",
            "cursor_document_start(True)",
            "Draft start select",
            show=False,
        ),
        Binding(
            "ctrl+shift+end",
            "cursor_document_end(True)",
            "Draft end select",
            show=False,
        ),
        Binding("shift+up", "cursor_up(True)", "Up select", show=False),
        Binding("shift+down", "cursor_down(True)", "Down select", show=False),
        Binding("shift+left", "cursor_left(True)", "Left select", show=False),
        Binding("shift+right", "cursor_right(True)", "Right select", show=False),
        Binding("ctrl+a", "select_all", "Select all", show=False),
        Binding("backspace", "delete_left", "Delete left", show=False),
        Binding(
            "ctrl+w,ctrl+backspace,alt+backspace",
            "delete_word_left",
            "Delete word left",
            show=False,
        ),
        Binding("delete,ctrl+d", "delete_right", "Delete right", show=False),
        Binding(
            "ctrl+delete,alt+delete",
            "delete_word_right",
            "Delete word right",
            show=False,
        ),
        Binding(
            "ctrl+u,super+backspace",
            "delete_to_start_of_line",
            "Delete to line start",
            show=False,
        ),
        Binding("ctrl+shift+backspace", "clear_draft", "Clear draft", show=False),
        Binding("ctrl+x,super+x", "cut", "Cut", show=False),
        Binding("ctrl+c,super+c", "copy", "Copy", show=False),
        Binding("ctrl+v", "paste", "Paste", show=False),
        Binding("ctrl+z,super+z", "undo", "Undo", show=False),
        Binding("ctrl+shift+z,ctrl+shift+Z,ctrl+y,super+y", "redo", "Redo", show=False),
        Binding("ctrl+e", "expand_paste_chip", "Expand paste chip", show=False),
    ]

    max_rows: reactive[int] = reactive(6)
    ghost_text: reactive[str] = reactive("")
    unfocused_cue: reactive[str] = reactive("")

    class SubmitRequested(Message):
        """Posted when bare Enter is pressed inside the draft editor."""

        def __init__(
            self,
            editor: ConsoleDraftTextArea,
            *,
            voice_barge_handled: bool = False,
        ) -> None:
            self.editor = editor
            self.voice_barge_handled = bool(voice_barge_handled)
            super().__init__()

        @property
        def control(self) -> ConsoleDraftTextArea:
            return self.editor

    class LargePasteCaptured(Message):
        """Posted when a paste exceeds threshold or multiline line limits."""

        def __init__(
            self, editor: ConsoleDraftTextArea, text: str, insert_offset: int
        ) -> None:
            self.editor = editor
            self.text = text
            self.insert_offset = insert_offset
            super().__init__()

        @property
        def control(self) -> ConsoleDraftTextArea:
            return self.editor

    class ExpandPasteChipRequested(Message):
        """Posted when Ctrl+E requests expanding the staged paste chip."""

        def __init__(self, editor: ConsoleDraftTextArea) -> None:
            self.editor = editor
            super().__init__()

        @property
        def control(self) -> ConsoleDraftTextArea:
            return self.editor

    class HistoryRecallRequested(Message):
        """Posted when history recall is requested by chord or single-line nav."""

        def __init__(
            self,
            editor: ConsoleDraftTextArea,
            direction: Literal[-1, 1],
            explicit_chord: bool,
        ) -> None:
            self.editor = editor
            self.direction = direction
            self.explicit_chord = explicit_chord
            super().__init__()

        @property
        def control(self) -> ConsoleDraftTextArea:
            return self.editor

    class GhostTextAccepted(Message):
        """Posted when Right at end-of-document accepts the ghost suggestion."""

        def __init__(self, editor: ConsoleDraftTextArea, accepted_text: str) -> None:
            self.editor = editor
            self.accepted_text = accepted_text
            super().__init__()

        @property
        def control(self) -> ConsoleDraftTextArea:
            return self.editor

    class DraftCleared(Message):
        """Posted when Ctrl+Shift+Backspace explicitly clears the draft."""

        def __init__(
            self, editor: ConsoleDraftTextArea, *, cleared_text: bool = False
        ) -> None:
            self.editor = editor
            self.cleared_text = bool(cleared_text)
            super().__init__()

        @property
        def control(self) -> ConsoleDraftTextArea:
            return self.editor

    class CopyWithoutSelection(Message):
        """Posted when Ctrl+C runs cleanly with neither draft nor screen selection."""

        def __init__(self, editor: ConsoleDraftTextArea) -> None:
            self.editor = editor
            super().__init__()

        @property
        def control(self) -> ConsoleDraftTextArea:
            return self.editor

    class UndoRequested(Message):
        """Posted when Ctrl+Z fires with an empty native undo stack."""

        def __init__(self, editor: ConsoleDraftTextArea) -> None:
            self.editor = editor
            super().__init__()

        @property
        def control(self) -> ConsoleDraftTextArea:
            return self.editor

    class OverflowChanged(Message):
        """Posted when visible overflow counts or caret line change."""

        def __init__(
            self,
            editor: ConsoleDraftTextArea,
            lines_above: int,
            lines_below: int,
            total_lines: int,
            current_row: int,
        ) -> None:
            self.editor = editor
            self.lines_above = lines_above
            self.lines_below = lines_below
            self.total_lines = total_lines
            self.current_row = current_row
            super().__init__()

        @property
        def control(self) -> ConsoleDraftTextArea:
            return self.editor

    def __init__(
        self,
        text: str = "",
        *,
        soft_wrap: bool = True,
        tab_behavior: Literal["focus", "indent"] = "focus",
        show_cursor: bool = True,
        show_line_numbers: bool = False,
        highlight_cursor_line: bool = False,
        compact: bool = True,
        max_rows: int = 6,
        collapse_large_pastes: bool = True,
        paste_collapse_threshold: int = DEFAULT_CONSOLE_PASTE_COLLAPSE_THRESHOLD,
        controller: ConsoleDraftController | None = None,
        delegate_undo_redo: bool = False,
        before_key_callback: Callable[[str], None] | None = None,
        before_edit_callback: Callable[[str | None, bool, bool], None] | None = None,
        after_edit_callback: Callable[[str | None, bool], None] | None = None,
        selection_moved_callback: Callable[[], None] | None = None,
        boundary_nav_callback: Callable[[str], bool] | None = None,
        skip_up_down_if: Callable[[], bool] | None = None,
        paste_interceptor: Callable[[str], bool] | None = None,
        paste_validator: Callable[[str, int, bool], tuple[bool, bool]] | None = None,
        placeholder: str | Content = "",
        name: str | None = None,
        id: str | None = None,
        classes: str | None = None,
        disabled: bool = False,
        tooltip: Any = None,
        **kwargs: Any,
    ) -> None:
        self._controller: ConsoleDraftController | None = controller
        self._delegate_undo_redo: bool = bool(delegate_undo_redo)
        self._before_key_callback = before_key_callback
        self._before_edit_callback = before_edit_callback
        self._after_edit_callback = after_edit_callback
        self._selection_moved_callback = selection_moved_callback
        self._boundary_nav_callback = boundary_nav_callback
        self._skip_up_down_if = skip_up_down_if
        self._paste_interceptor = paste_interceptor
        self._paste_validator = paste_validator
        self._applied_height: int | None = None
        self._frozen_max_rows: int | None = None
        self._pending_height_sync: bool = False
        self._reconcile_scheduled: bool = False
        self._last_overflow_state: tuple[int, int, int, int] | None = None
        self._history_navigating: bool = False
        self._suppress_controller_sync: bool = False
        self._suppress_changed_post: bool = False
        self._active_typed_key: str | None = None
        self._active_from_paste: bool = False
        self._active_replaces_selection: bool = False
        self._in_text_mutation: bool = False
        self._last_edit_typed_key: str | None = None
        self._last_edit_from_paste: bool = False

        self.collapse_large_pastes = bool(collapse_large_pastes)
        self.paste_collapse_threshold = max(1, int(paste_collapse_threshold))

        self._suppress_controller_sync = True
        try:
            super().__init__(
                text,
                soft_wrap=soft_wrap,
                tab_behavior=tab_behavior,
                show_cursor=show_cursor,
                show_line_numbers=show_line_numbers,
                highlight_cursor_line=highlight_cursor_line,
                compact=compact,
                placeholder=placeholder,
                name=name,
                id=id,
                classes=classes,
                disabled=disabled,
                tooltip=tooltip,
                **kwargs,
            )
            if controller is not None and self.text == controller.text:
                self.move_cursor(controller.cursor_loc)
        finally:
            self._suppress_controller_sync = False
        self.show_vertical_scrollbar = False
        self.show_horizontal_scrollbar = False
        self.max_rows = max_rows
        self._sync_auto_height()

    @property
    def controller(self) -> ConsoleDraftController | None:
        """Return the optional pure draft domain controller."""
        return self._controller

    @controller.setter
    def controller(self, value: ConsoleDraftController | None) -> None:
        """Attach or replace the optional pure draft domain controller."""
        self._controller = value

    def set_history_navigating(self, active: bool) -> None:
        """Record whether the composer is currently walking prompt history."""
        self._history_navigating = bool(active)

    def _is_history_navigating(self) -> bool:
        if self._controller is not None and self._controller.history_index < 0:
            return True
        return self._history_navigating

    def validate_max_rows(self, value: int) -> int:
        return max(1, int(value))

    def watch_max_rows(self, _old: int, _new: int) -> None:
        self._sync_auto_height()
        self._emit_overflow_if_changed()

    def set_max_rows(self, rows: int) -> None:
        """Update the auto-growth row ceiling and refresh height immediately."""
        self.max_rows = rows
        self._sync_auto_height()
        self._emit_overflow_if_changed()

    def set_frozen_max_rows(self, max_rows: int | None) -> None:
        """Temporarily freeze auto-growth at ``max_rows`` while a send prepares."""
        normalized = None if max_rows is None else max(1, int(max_rows))
        if normalized == self._frozen_max_rows:
            return
        self._frozen_max_rows = normalized
        self._sync_auto_height()
        self._emit_overflow_if_changed()

    def watch_ghost_text(self, _old: str, _new: str) -> None:
        self._line_cache.clear()
        self.refresh()

    def watch_unfocused_cue(self, _old: str, _new: str) -> None:
        self._line_cache.clear()
        self.refresh()

    def post_message(self, message: Message) -> bool:
        """Suppress ``TextArea.Changed`` during programmatic ``load_draft`` syncing."""
        if self._suppress_changed_post and isinstance(message, TextArea.Changed):
            return True
        return super().post_message(message)

    @property
    def total_visual_lines(self) -> int:
        """Return total wrapped visual line count (minimum 1)."""
        wrapped_height = int(getattr(self.wrapped_document, "height", 0) or 0)
        return max(1, wrapped_height, self.document.line_count)

    def _target_height(self) -> int:
        cap = int(self.max_rows)
        if self._frozen_max_rows is not None:
            cap = min(cap, self._frozen_max_rows)
        return max(1, min(cap, self.total_visual_lines))

    def _visible_viewport_rows(self) -> int:
        target_height = self._target_height()
        if (
            not self.is_mounted
            or self._pending_height_sync
            or self.scrollable_content_region.height <= 0
        ):
            return target_height
        return max(1, min(target_height, int(self.scrollable_content_region.height)))

    @property
    def lines_above(self) -> int:
        """Number of wrapped visual lines scrolled above the viewport."""
        if self._pending_height_sync and self.total_visual_lines <= self._target_height():
            return 0
        visible = self._visible_viewport_rows()
        max_above = max(0, self.total_visual_lines - visible)
        return min(max_above, max(0, int(round(self.scroll_y))))

    @property
    def lines_below(self) -> int:
        """Number of wrapped visual lines remaining below the viewport."""
        visible = self._visible_viewport_rows()
        above = self.lines_above
        return max(0, self.total_visual_lines - visible - above)

    def overflow_badge_text(self) -> str:
        """Return symmetric ASCII-safe overflow summary, or empty when unclipped."""
        above = self.lines_above
        below = self.lines_below
        if above > 0 and below > 0:
            return resolve_chrome_glyphs(f"↑ +{above} · ↓ +{below}")
        if above > 0:
            return resolve_chrome_glyphs(f"↑ +{above}")
        if below > 0:
            return resolve_chrome_glyphs(f"↓ +{below}")
        return ""

    @property
    def allow_vertical_scroll(self) -> bool:
        """Allow vertical scrolling when overflowing without rendering a scrollbar."""
        if self._check_disabled():
            return False
        return self.is_scrollable and self.total_visual_lines > self._visible_viewport_rows()

    def _refresh_scrollbars(self) -> None:
        """Keep visual scrollbars hidden; symmetric overflow cues replace them."""
        self.show_horizontal_scrollbar = False
        self.show_vertical_scrollbar = False
        if self._horizontal_scrollbar is not None:
            self._horizontal_scrollbar.display = False
        if self._vertical_scrollbar is not None:
            self._vertical_scrollbar.display = False

    def _schedule_reconcile(self) -> None:
        if not self.is_mounted or self._reconcile_scheduled:
            return
        self._reconcile_scheduled = True
        self.call_after_refresh(self._reconcile_after_height_change)

    def _reconcile_scroll_after_mutation(self) -> None:
        if self.is_mounted and not self._pending_height_sync:
            self.scroll_cursor_visible(animate=False)
        self._schedule_reconcile()

    def _sync_auto_height(self) -> None:
        target_height = self._target_height()
        if self._applied_height != target_height:
            self._applied_height = target_height
            self._pending_height_sync = True
            # ds-runtime: ConsoleDraftTextArea auto-grows 1..max_rows from wrapped lines
            self.styles.height = target_height
            self._schedule_reconcile()

    def _reconcile_after_height_change(self) -> None:
        self._reconcile_scheduled = False
        self._pending_height_sync = False
        if self.total_visual_lines <= self._visible_viewport_rows() and self.scroll_y != 0:
            self.scroll_to(y=0, animate=False)
        self.scroll_cursor_visible(animate=False)
        self._emit_overflow_if_changed()

    def _emit_overflow_if_changed(self) -> None:
        state = (
            self.lines_above,
            self.lines_below,
            self.total_visual_lines,
            int(self.cursor_location[0]),
        )
        if state == self._last_overflow_state:
            return
        self._last_overflow_state = state
        if self.is_mounted:
            self.post_message(self.OverflowChanged(self, *state))

    @contextmanager
    def _edit_context(
        self,
        *,
        typed_key: str | None = None,
        from_paste: bool = False,
        replaces_selection: bool = False,
    ) -> Iterator[None]:
        prev_key = self._active_typed_key
        prev_paste = self._active_from_paste
        prev_sel = self._active_replaces_selection
        self._active_typed_key = typed_key
        self._active_from_paste = from_paste
        self._active_replaces_selection = replaces_selection
        try:
            yield
        finally:
            self._active_typed_key = prev_key
            self._active_from_paste = prev_paste
            self._active_replaces_selection = prev_sel

    def _sync_ghost_from_controller(
        self, controller: Any, cursor_location: Location
    ) -> None:
        """Sync italic ghost completion from ``controller``, suppressing when chips exist."""
        if (
            controller is not None
            and getattr(controller, "_history", None) is not None
            and not getattr(controller, "paste_chips", ())
        ):
            self.ghost_text = controller.ghost_suffix(
                self.text,
                cursor_at_end=(cursor_location == self.document.end),
            )
        else:
            self.ghost_text = ""

    def _sync_controller_after_edit(self) -> None:
        self._history_navigating = False
        controller = self._controller
        if self._suppress_controller_sync:
            return
        if controller is None:
            self.ghost_text = ""
            return
        controller.apply_text_edit(
            self.text,
            self.cursor_location,
            typed_key=self._active_typed_key,
            from_paste=self._active_from_paste,
            replaces_selection=self._active_replaces_selection,
        )
        self._sync_ghost_from_controller(controller, self.cursor_location)

    def load_draft_text(
        self,
        text: str,
        *,
        cursor_location: Location | None = None,
        history_navigating: bool = False,
        suppress_changed: bool = False,
        ghost_text: str = "",
    ) -> None:
        """Replace draft text without feeding back into an attached controller."""
        prev_suppress = self._suppress_controller_sync
        prev_suppress_changed = self._suppress_changed_post
        self._suppress_controller_sync = True
        self._suppress_changed_post = bool(suppress_changed)
        try:
            super().load_text(text)
            if cursor_location is not None:
                self.move_cursor(cursor_location)
        finally:
            self._suppress_controller_sync = prev_suppress
            self._suppress_changed_post = prev_suppress_changed
        self._history_navigating = bool(history_navigating)
        self.ghost_text = ghost_text
        self._sync_auto_height()
        self._reconcile_scroll_after_mutation()
        self._emit_overflow_if_changed()

    def load_text(
        self,
        text: str,
        *,
        suppress_changed: bool = False,
    ) -> None:
        """Load draft text and reset history/ghost/overflow/controller state."""
        prev_suppress = self._suppress_controller_sync
        prev_suppress_changed = self._suppress_changed_post
        self._suppress_controller_sync = True
        self._suppress_changed_post = bool(suppress_changed)
        try:
            super().load_text(text)
        finally:
            self._suppress_controller_sync = prev_suppress
            self._suppress_changed_post = prev_suppress_changed
        self._history_navigating = False
        self.ghost_text = ""
        if self._controller is not None and not prev_suppress:
            self._controller.load_text(text, cursor_loc=self.cursor_location)
            self._sync_ghost_from_controller(self._controller, self.cursor_location)
        self._sync_auto_height()
        self._reconcile_scroll_after_mutation()
        self._emit_overflow_if_changed()

    def edit(self, edit: Edit) -> EditResult:
        selection_was_active = not self.selection.is_empty
        replaces_selection = self._active_replaces_selection or selection_was_active
        self._in_text_mutation = True
        try:
            if not self._suppress_controller_sync and self._before_edit_callback is not None:
                self._before_edit_callback(
                    self._active_typed_key,
                    self._active_from_paste,
                    replaces_selection,
                )
            self._last_edit_typed_key = self._active_typed_key
            self._last_edit_from_paste = self._active_from_paste
            result = super().edit(edit)
            self._active_replaces_selection = replaces_selection
            self._sync_controller_after_edit()
            if not self._suppress_controller_sync and self._after_edit_callback is not None:
                self._after_edit_callback(self._active_typed_key, self._active_from_paste)
            self._reconcile_scroll_after_mutation()
        finally:
            self._in_text_mutation = False
        return result

    def _undo_batch(self, edits: Any) -> None:
        self._in_text_mutation = True
        try:
            super()._undo_batch(edits)
            self._sync_controller_after_edit()
            self._reconcile_scroll_after_mutation()
        finally:
            self._in_text_mutation = False

    def _redo_batch(self, edits: Any) -> None:
        self._in_text_mutation = True
        try:
            super()._redo_batch(edits)
            self._sync_controller_after_edit()
            self._reconcile_scroll_after_mutation()
        finally:
            self._in_text_mutation = False

    def _refresh_size(self) -> None:
        prev_virtual = self.virtual_size
        super()._refresh_size()
        self._sync_auto_height()
        if self.virtual_size != prev_virtual:
            self._reconcile_scroll_after_mutation()
        self._emit_overflow_if_changed()

    def _on_resize(self) -> None:
        self._pending_height_sync = False
        super()._on_resize()
        if self.is_mounted:
            self.scroll_cursor_visible(animate=False)
        self._emit_overflow_if_changed()

    def watch_scroll_y(self, old_value: float, new_value: float) -> None:
        super().watch_scroll_y(old_value, new_value)
        self._emit_overflow_if_changed()

    def _watch_selection(self, previous_selection: Any, selection: Any) -> None:
        super()._watch_selection(previous_selection, selection)
        controller = self._controller
        if not self._in_text_mutation and not self._suppress_controller_sync:
            if controller is not None:
                if self.text == controller.text:
                    controller._cursor_loc = selection.end
                if selection.end != (0, 1):
                    controller.clear_raw_cli_stage_one()
                self._sync_ghost_from_controller(controller, selection.end)
            if self._selection_moved_callback is not None:
                self._selection_moved_callback()
        self._emit_overflow_if_changed()

    def on_mount(self) -> None:
        controller = self._controller
        if (
            controller is not None
            and self.text == controller.text
            and self.cursor_location != controller.cursor_loc
        ):
            prev_suppress = self._suppress_controller_sync
            self._suppress_controller_sync = True
            try:
                self.move_cursor(controller.cursor_loc)
            finally:
                self._suppress_controller_sync = prev_suppress
        self._sync_auto_height()
        self._emit_overflow_if_changed()

    def _on_focus(self, event: events.Focus) -> None:
        self._line_cache.clear()
        super()._on_focus(event)

    def _on_blur(self, event: events.Blur) -> None:
        self._line_cache.clear()
        super()._on_blur(event)
        if self._controller is not None:
            self._controller.clear_raw_cli_stage_one()

    def check_consume_key(self, key: str, character: str | None = None) -> bool:
        if _is_modified_chord(key):
            return False
        return super().check_consume_key(key, character)

    async def _on_key(self, event: events.Key) -> None:
        key = event.key
        barge_handled = key != "escape" and self._before_key_callback is not None
        if barge_handled:
            self._before_key_callback(key)
            event._console_voice_barge_handled = True  # type: ignore[attr-defined]
        if key == "enter":
            event.stop()
            event.prevent_default()
            if not self.read_only:
                self.post_message(
                    self.SubmitRequested(self, voice_barge_handled=barge_handled)
                )
            return
        if key in {"shift+enter", "ctrl+j", "newline"}:
            event.stop()
            event.prevent_default()
            if self.read_only:
                return
            start, end = self.selection
            with self._edit_context(
                typed_key="\n",
                from_paste=False,
                replaces_selection=(start != end),
            ):
                self._replace_via_keyboard("\n", start, end)
            return
        if key == "tab" and self.tab_behavior == "focus":
            return
        if _is_modified_chord(key):
            return
        typed_key = event.character if event.character is not None else key
        selection_active = not self.selection.is_empty
        with self._edit_context(
            typed_key=typed_key,
            from_paste=False,
            replaces_selection=selection_active,
        ):
            await super()._on_key(event)

    def _linear_offset_for_location(self, location: Location) -> int:
        row, col = location
        lines = self.text.split("\n")
        row = max(0, min(row, len(lines) - 1))
        col = max(0, min(col, len(lines[row])))
        return sum(len(lines[idx]) + 1 for idx in range(row)) + col

    def _should_collapse_paste(self, payload: str) -> bool:
        if not self.collapse_large_pastes:
            return False
        return (
            len(payload) > self.paste_collapse_threshold
            or payload.count("\n") >= _MULTILINE_PASTE_LINE_THRESHOLD
        )

    def _intercept_or_paste_text(self, raw_text: str) -> bool:
        """Capture large pastes or insert small pastes with paste provenance."""
        payload = _normalize_paste_payload(raw_text)
        anchor_loc = min(*self.selection)
        insert_offset = self._linear_offset_for_location(anchor_loc)
        selection_active = not self.selection.is_empty
        allow_collapse = True
        if self._paste_validator is not None:
            allowed, allow_collapse = self._paste_validator(
                payload, insert_offset, selection_active
            )
            if not allowed:
                return False
        if allow_collapse and self._should_collapse_paste(payload):
            self.post_message(
                self.LargePasteCaptured(self, payload, insert_offset)
            )
            return True
        with self._edit_context(
            typed_key=None,
            from_paste=True,
            replaces_selection=selection_active,
        ):
            if result := self._replace_via_keyboard(payload, *self.selection):
                self.move_cursor(result.end_location)
        return False

    async def _on_paste(self, event: events.Paste) -> None:
        if self.read_only:
            return
        if self._paste_interceptor is not None and self._paste_interceptor(event.text):
            event.stop()
            event.prevent_default()
            return
        event.stop()
        event.prevent_default()
        if not self._intercept_or_paste_text(event.text):
            self.focus()

    def action_paste(self) -> None:
        """Paste clipboard text through the large-paste interception contract."""
        if self.read_only:
            return
        clipboard = self.app.clipboard
        if not clipboard:
            return
        if self._paste_interceptor is not None and self._paste_interceptor(clipboard):
            return
        self._intercept_or_paste_text(clipboard)

    def _has_screen_text_selection(self) -> bool:
        try:
            screen = self.screen
        except (NoScreen, NoActiveAppError, ScreenStackError, AttributeError):
            return False
        getter = getattr(screen, "get_selected_text", None)
        if not callable(getter):
            return False
        try:
            selected = getter()
        except (NoActiveAppError, ScreenStackError):
            return False
        return isinstance(selected, str) and bool(selected)

    def action_copy(self) -> None:
        """Copy selected draft text, bubble screen selection, else never wipe draft."""
        if self.selected_text:
            self.app.copy_to_clipboard(self.selected_text)
            return
        if self._has_screen_text_selection():
            raise SkipAction()
        self.post_message(self.CopyWithoutSelection(self))

    def action_cut(self) -> None:
        """Cut selected text only (CUA: empty selection is a safe no-op)."""
        if self.read_only:
            return
        start, end = self.selection
        if start == end:
            return
        edit_result = self._delete_via_keyboard(start, end)
        if edit_result is not None:
            self.app.copy_to_clipboard(edit_result.replaced_text)

    def action_delete_to_start_of_line(self) -> None:
        """Delete from current logical line start ``(row, 0)`` to caret, keeping tail."""
        if self.read_only:
            return
        start, end = self.selection
        if start != end:
            self._delete_via_keyboard(start, end)
            return
        row, col = end
        if col <= 0:
            return
        self._delete_via_keyboard((row, 0), (row, col))

    def action_cursor_left(self, select: bool = False) -> None:
        """Step across boundary PasteChips cleanly before moving left in literal text."""
        if (
            not select
            and self.selection.is_empty
            and self._boundary_nav_callback is not None
            and self._boundary_nav_callback("left")
        ):
            return
        super().action_cursor_left(select=select)

    def action_cursor_line_start(self, select: bool = False) -> None:
        """Move cursor to start of current line (column 0 on unwrapped lines)."""
        if not self._has_cursor:
            self.scroll_home()
            return
        if (
            not select
            and self.cursor_location[0] == 0
            and self._boundary_nav_callback is not None
            and self._boundary_nav_callback("home")
        ):
            return
        target = self.get_cursor_line_start_location(smart_home=False)
        self.move_cursor(target, select=select)

    def action_cursor_document_start(self, select: bool = False) -> None:
        """Move cursor to start of the entire draft ``(0, 0)``."""
        if (
            not select
            and self._boundary_nav_callback is not None
            and self._boundary_nav_callback("home")
        ):
            return
        self.move_cursor((0, 0), select=select)

    def action_cursor_document_end(self, select: bool = False) -> None:
        """Move cursor to end of the entire draft ``self.document.end``."""
        self.move_cursor(self.document.end, select=select)

    def action_clear_draft(self) -> None:
        """Clear entire draft via an undoable replace and emit ``DraftCleared``."""
        if self.read_only:
            return
        cleared_text = bool(self.text)
        if cleared_text:
            self.history.checkpoint()
            with self._edit_context(
                typed_key="__clear_draft__",
                from_paste=False,
                replaces_selection=True,
            ):
                self.replace("", (0, 0), self.document.end, maintain_selection_offset=False)
            self.ghost_text = ""
        self.post_message(self.DraftCleared(self, cleared_text=cleared_text))

    def action_undo(self) -> None:
        """Undo buffer edit, or emit ``UndoRequested`` when undo stack is empty."""
        if self.read_only:
            return
        if self._delegate_undo_redo:
            raise SkipAction()
        if self.history.undo_stack:
            self.undo()
            return
        self.post_message(self.UndoRequested(self))

    def action_redo(self) -> None:
        """Redo buffer edit, or delegate to the owning composer history."""
        if self.read_only:
            return
        if self._delegate_undo_redo:
            raise SkipAction()
        super().action_redo()

    def action_expand_paste_chip(self) -> None:
        """Request expansion of the staged paste chip beside the caret."""
        self.post_message(self.ExpandPasteChipRequested(self))

    def action_history_recall(self, direction: int) -> None:
        """Request explicit Alt+Up / Alt+Down prompt-history navigation."""
        step: Literal[-1, 1] = -1 if int(direction) < 0 else 1
        self.post_message(
            self.HistoryRecallRequested(self, direction=step, explicit_chord=True)
        )

    def action_cursor_up_or_history(self) -> None:
        """Recall older history on empty/single-line row 0; navigate normally otherwise."""
        if callable(self._skip_up_down_if) and self._skip_up_down_if():
            raise SkipAction()
        if (
            self.selection.is_empty
            and "\n" not in self.text
            and self.navigator.is_first_wrapped_line(self.cursor_location)
        ):
            self.post_message(
                self.HistoryRecallRequested(self, direction=-1, explicit_chord=False)
            )
            return
        self.action_cursor_up()

    def action_cursor_down_or_history(self) -> None:
        """Recall newer history when history-navigating single-line; else move cursor."""
        if callable(self._skip_up_down_if) and self._skip_up_down_if():
            raise SkipAction()
        if (
            self.selection.is_empty
            and self._is_history_navigating()
            and "\n" not in self.text
            and self.navigator.is_last_wrapped_line(self.cursor_location)
        ):
            self.post_message(
                self.HistoryRecallRequested(self, direction=1, explicit_chord=False)
            )
            return
        self.action_cursor_down()

    def action_cursor_right_or_accept_ghost(self, select: bool = False) -> None:
        """Accept ``ghost_text`` when Right is pressed at document end, else move."""
        if (
            not select
            and not self.read_only
            and self.ghost_text
            and not getattr(self._controller, "paste_chips", ())
            and not self.selected_text
            and self.cursor_location == self.document.end
        ):
            accepted = self.ghost_text
            self.ghost_text = ""
            with self._edit_context(typed_key=None, from_paste=False):
                self.insert(accepted)
            self.post_message(self.GhostTextAccepted(self, accepted))
            return
        if (
            not select
            and self.selection.is_empty
            and self._boundary_nav_callback is not None
            and self._boundary_nav_callback("right")
        ):
            return
        self.action_cursor_right(select=select)

    def _placeholder_rich_style(self) -> Style:
        color_spec = resolve_widget_placeholder_style(self, fallback="dim")
        try:
            return Style.parse(color_spec)
        except Exception:  # noqa: BLE001 - safe fallback on unparseable style
            return Style(dim=True)

    def _render_placeholder_line(self, y: int) -> Strip | None:
        raw_text = (
            self.placeholder.plain
            if isinstance(self.placeholder, Content)
            else str(self.placeholder)
        )
        display_text = resolve_chrome_glyphs(raw_text)
        wrap_width = max(1, self.content_size.width or self.size.width or len(display_text))
        ph_style = ContentStyle.from_rich_style(self._placeholder_rich_style())
        cue = (
            f"{self.unfocused_cue} {resolve_glyph('·')} "
            if (self.unfocused_cue and not self.has_focus)
            else ""
        )
        if cue:
            if y > 0:
                return None
            cue_len = len(cue)
            full = f"{cue}{display_text}"
            content = Content.from_text(_clip_to_cells(full, wrap_width))
            cue_end = min(cue_len, len(content.plain))
            if cue_end > 0:
                content = content.stylize(ContentStyle(bold=True), 0, cue_end)
            if len(content.plain) > cue_end:
                content = content.stylize(ph_style, cue_end, len(content.plain))
            return Strip(content.render_segments(self.visual_style), content.cell_length)

        placeholder_lines = Content.from_text(display_text).wrap(wrap_width)
        if y >= len(placeholder_lines):
            return None
        content = placeholder_lines[y].stylize(ph_style)
        if self._draw_cursor and y == 0:
            theme = self._theme
            cursor_style = theme.cursor_style if theme else None
            if cursor_style:
                content = content.stylize(
                    ContentStyle.from_rich_style(cursor_style), 0, 1
                )
        return Strip(content.render_segments(self.visual_style), content.cell_length)

    def render_line(self, y: int) -> Strip:
        """Render line ``y`` with theme placeholder, focus cue, and italic ghost suffix."""
        if not self.text and self.placeholder:
            placeholder_strip = self._render_placeholder_line(y)
            if placeholder_strip is not None:
                return placeholder_strip

        strip = super().render_line(y)
        last_cue_y = self.total_visual_lines - 1 - self.lines_above
        if (
            self.unfocused_cue
            and not self.has_focus
            and self.text
            and y == last_cue_y
        ):
            cue_suffix = f" {resolve_glyph('·')} {self.unfocused_cue}"
            used_cells = cell_len(strip.text.rstrip())
            cue_cells = cell_len(cue_suffix)
            total_width = strip.cell_length
            base_rich = self.rich_style
            cue_style = Style.combine([base_rich, Style(bold=True)])
            if used_cells + cue_cells <= total_width:
                prefix = strip.crop(0, used_cells)
                cue_strip = Strip([Segment(cue_suffix, cue_style)], cell_length=cue_cells)
                return Strip.join([prefix, cue_strip]).extend_cell_length(
                    total_width, base_rich
                )

        if (
            not self.ghost_text
            or getattr(self._controller, "paste_chips", ())
            or self.selected_text
            or self.cursor_location != self.document.end
        ):
            return strip

        cursor_x, cursor_y = self.wrapped_document.location_to_offset(
            self.cursor_location
        )
        scroll_x, scroll_y = self.scroll_offset
        if cursor_y - scroll_y != y:
            return strip

        total_width = strip.cell_length
        prefix_width = cursor_x - scroll_x
        if prefix_width < 0 or prefix_width >= total_width:
            return strip

        ghost_line = self.ghost_text.splitlines()[0] if "\n" in self.ghost_text else self.ghost_text
        clipped = _clip_to_cells(ghost_line, total_width - prefix_width)
        if not clipped:
            return strip

        base_rich = self.rich_style
        ghost_rich = Style.combine([base_rich, Style(italic=True), self._placeholder_rich_style()])
        theme = self._theme
        cursor_style = theme.cursor_style if (theme and self._draw_cursor) else None
        if cursor_style:
            segments = [Segment(clipped[0], ghost_rich + cursor_style)]
            if len(clipped) > 1:
                segments.append(Segment(clipped[1:], ghost_rich))
        else:
            segments = [Segment(clipped, ghost_rich)]

        prefix = strip.crop(0, prefix_width)
        ghost_strip = Strip(segments, cell_length=cell_len(clipped))
        return Strip.join([prefix, ghost_strip]).extend_cell_length(
            total_width, base_rich
        )
