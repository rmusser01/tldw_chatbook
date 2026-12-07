"""Console-native chat session surface."""

from __future__ import annotations

import asyncio
import inspect
from dataclasses import replace
from types import CoroutineType, FunctionType
from typing import Any, Callable

from tldw_chatbook.Utils.input_validation import escape_markup as _escape_markup
from rich.cells import cell_len
from rich.text import Text
from textual import events
from textual._context import active_message_pump
from textual.app import ComposeResult
from textual.containers import Horizontal, HorizontalScroll, Vertical
from textual.content import Content
from textual.css.query import NoMatches
from textual.message import Message
from textual.widgets import Button, Static

from tldw_chatbook.Chat.console_chat_models import (
    CONSOLE_RUN_MARKER_GLYPHS,
    CONSOLE_RUN_MARKER_MEANINGS,
    ConsoleRunMarker,
)
from tldw_chatbook.Chat.console_chat_store import ConsoleChatSession
from tldw_chatbook.Chat.console_ephemeral import temporary_label
from tldw_chatbook.Chat.console_exchange_capture import (
    temporary_chat_captures_next_send,
)
from tldw_chatbook.Chat.console_glyphs import (
    GLYPH_CLOSE,
    GLYPH_COLLAPSE_LEFT,
    GLYPH_COLLAPSE_RIGHT,
    GLYPH_TEMPORARY,
)
from tldw_chatbook.Widgets.glyph_fallback import resolve_glyph
from tldw_chatbook.Chat.console_onboarding_state import ConsoleSetupCardState
from tldw_chatbook.Utils.console_background_effects import (
    ConsoleBackgroundEffectSettings,
)
from tldw_chatbook.Widgets.Chat_Widgets.chat_task_cards import ChatTaskCards
from tldw_chatbook.Widgets.Console.console_background_effect import (
    ConsoleTranscriptSurface,
    active_console_transcript,
)
from tldw_chatbook.Widgets.Console.console_activity_outcome_notice import (
    ConsoleActivityOutcomeNotice,
)
from tldw_chatbook.UI.Navigation.surface_swap_guard import finish_removal
from tldw_chatbook.Utils.character_display_text import sanitize_character_display_label


CONSOLE_CLOSE_TAB_BUTTON_WIDTH = 3
CONSOLE_CLOSE_TAB_BUTTON_HEIGHT = 1
# RAG-47: at 12, the "Temporary" tab-strip button (9 chars) clipped to
# "Temporar" -- the fixed token width and min/max width bounds below win
# over the CSS `padding: 0 1` (`_agentic_terminal.tcss`
# `#console-new-chat-tab, #console-new-temporary-tab`), and Textual's
# `Button` also reserves its own `line-pad: 1` on each side, so the usable
# label width is `CONSOLE_NEW_TAB_BUTTON_WIDTH - 4`. 12 - 4 = 8, one cell
# short of "Temporary"'s 9; 13 - 4 = 9 fits it exactly. Verified empirically
# by rendering both buttons at this width (see
# ``test_console_session_tab_strip.py``'s width-pin test) -- the shorter
# sibling "New tab" (7 chars) still fits comfortably.
CONSOLE_NEW_TAB_BUTTON_WIDTH = 13
CONSOLE_NEW_TAB_BUTTON_HEIGHT = 1
CONSOLE_SESSION_TAB_DISPLAY_CHARS = 19
CONSOLE_SESSION_TAB_WIDTH = 21
CONSOLE_TRANSCRIPT_TITLE = "Conversation"
CONSOLE_SESSION_TITLE_MAX_CHARACTERS = 500
#: Fleet-UX expert review F2 (task-1232): one-time coach-mark row mounted
#: under the tab strip, hidden until `show_fleet_coachmark` reveals it.
CONSOLE_FLEET_COACHMARK_DISMISS_WIDTH = 3
#: TASK-28028 / TASK-45500.12: symmetric overflow hints flanking the tab strip.
#: Both sides display counted overflow + highest hidden attention marker (e.g.
#: ``◂ ◆ +3`` / ``+3 ◆ ▸``, or double-digit ASCII ``< [!] +10`` / ``+10 [!] >``
#: = 9 cells). Both collapse out of layout (``display = False``) when the strip
#: does not overflow, and stay displayed via ``visibility`` while overflowing so
#: scrolling across left/right overflow boundaries never shifts the tab strip.
CONSOLE_TAB_OVERFLOW_HINT_WIDTH = 9
CONSOLE_TAB_OVERFLOW_RIGHT_WIDTH = CONSOLE_TAB_OVERFLOW_HINT_WIDTH
CONSOLE_TAB_OVERFLOW_LEFT_ID = "console-tab-overflow-left"
CONSOLE_TAB_OVERFLOW_RIGHT_ID = "console-tab-overflow-right"

#: Highest-urgency-first ordering for the overflow badges' hidden marker.
_OVERFLOW_MARKER_PRIORITY: tuple[ConsoleRunMarker, ...] = (
    ConsoleRunMarker.NEEDS_APPROVAL,
    ConsoleRunMarker.FINISHED_FAILED,
    ConsoleRunMarker.RUNNING,
    ConsoleRunMarker.FINISHED_OK,
    ConsoleRunMarker.SUBAGENT_UNSEEN,
)


def _overflow_tooltip(side: str, hidden_count: int, meaning: str) -> str:
    """Build an escaped tooltip describing tabs hidden past a strip edge."""
    noun = "tab" if hidden_count == 1 else "tabs"
    detail = f" ({meaning})" if meaning else ""
    return _escape_markup(
        f"{hidden_count} more {noun} hidden {side}{detail} — "
        "scroll the tab strip (mouse wheel)."
    )


def _session_tab_tooltip(
    session: ConsoleChatSession,
    *,
    active: bool,
    marker: ConsoleRunMarker = ConsoleRunMarker.NONE,
    queued_count: int = 0,
) -> str:
    """Return action copy for a Console session tab.

    Fleet-UX expert review F4 (task-1233): decodes the tab's fleet
    run-marker glyph in context ("Blue Chat — waiting for approval.")
    rather than leaving the reader to infer ● / ◆ / ✓ / ✗ from shape alone.
    ``ConsoleRunMarker.NONE`` (the steady state) adds no suffix at all, so
    an unmarked tab's tooltip is byte-for-byte the pre-task-1233 copy.
    Every tooltip ends in a period, marked or not -- the sidebar's mirrored
    ``_marker_aware_tooltip`` (``console_workspace_context.py``) matches
    this convention (task-1233 review round 1).

    The whole assembled sentence is escaped exactly once, at the end, not
    per-fragment: the tooltip widget renders Rich markup (Textual's
    ``Tooltip`` is a ``Static`` with markup parsing on), so an unescaped
    ``"["`` anywhere in the sentence -- not just in ``session.title`` --
    would be read as a style-tag start. Escaping only the title fragment
    left a sibling bug in the sidebar row tooltip (a literal
    ``"[saved]"`` status badge concatenated in unescaped): an unrecognized
    tag name is silently DROPPED from the rendered text, not shown
    literally. Escaping the fully-assembled sentence once, here, avoids
    that class of bug even though today's fixed vocabulary (the marker
    meaning, "Click again to rename.") happens to contain no brackets.
    """
    display_title = (
        sanitize_character_display_label(
            session.title,
            max_characters=CONSOLE_SESSION_TITLE_MAX_CHARACTERS,
        )
        or "Untitled"
    )
    meaning = CONSOLE_RUN_MARKER_MEANINGS.get(marker, "")
    tail = f" — {meaning}." if meaning else "."
    # DS-04 (TASK-2154.15): the middle-click close accelerator is surfaced
    # here in the tab tooltip; it is documented nowhere else in the UI.
    if active:
        text = (
            f"Active Console tab: {display_title}{tail} Middle-click closes the tab."
        )
    else:
        text = (
            f"Switch to Console tab: {display_title}{tail} Middle-click closes the tab."
        )
    if session.ephemeral:
        # The ◌ glyph carries no meaning on its own; this is where it is
        # decoded, exactly like the run-marker meanings above. CN-02
        # (TASK-2154.13): the decode phrase is byte-for-byte the status
        # strip's Temporary segment so the concept has ONE short name.
        # TASK-37840 (owner decision 2026-10-30): both say "not saved" and
        # whether this chat's next send is captured.
        capture_on = temporary_chat_captures_next_send(
            session.capture_enabled_override, session.next_capture_enabled
        )
        text = f"{text} {temporary_label(capture_on=capture_on)}."
    if queued_count:
        text = f"{text} Queue {queued_count}."
    return _escape_markup(text)


class ConsoleSessionTabButton(Button):
    """Console session tab that closes on middle-click.

    The ✕ close button stays as the visible, keyboard-reachable affordance;
    middle-click is the accelerator so heavy session users avoid precision
    targeting on a 3-cell glyph. ``Button._on_click`` activates on any mouse
    button and stops the event, so the middle-click path must live here.
    """

    # TASK-33622.7: a click switches chats without taking focus, so keys
    # typed straight after it stay in the composer instead of reaching
    # single-letter screen bindings (a "y" opened Trace). Tab still focuses it.
    FOCUS_ON_CLICK = False

    # TASK-375: keep the (middle-truncated) label on one line so its ellipsis
    # renders instead of being word-wrapped onto a hidden second row.
    BUNDLED_CSS = """
    ConsoleSessionTabButton {
        text-wrap: nowrap;
        text-overflow: clip;
    }
    """

    def __init__(
        self,
        *args: Any,
        session_id: str,
        capture_click_record: Callable[[str], Any] | None = None,
        **kwargs: Any,
    ) -> None:
        super().__init__(*args, **kwargs)
        self._session_id = session_id
        #: TASK-33622.7: called with this tab's session id when a left click
        #: lands, before its Pressed message starts its way to the screen.
        self._capture_click_record = capture_click_record
        #: TASK-35640: the record a click took, until that click posts its
        #: own Pressed (see ``post_message``).
        self._click_record_in_flight: Any = None

    async def _on_click(self, event) -> None:
        # TASK-33621.15: both branches prevent the default, because Textual
        # also runs `Button._on_click` (it calls every class's handler along
        # the MRO until the default is prevented). On a middle-click that
        # pressed -- activated -- the tab it closes; on a left click it was a
        # second, no-op press.
        if getattr(event, "button", 1) == 2:
            event.stop()
            event.prevent_default()
            try:
                close_button = self.screen.query_one(
                    f"#console-close-session-tab-{self._session_id}", Button
                )
            except Exception:
                return
            close_button.press()
            return
        if self._capture_click_record is not None:
            self._click_record_in_flight = self._capture_click_record(self._session_id)
        try:
            await super()._on_click(event)
        finally:
            self._click_record_in_flight = None
        event.prevent_default()

    def post_message(self, message: Message) -> bool:
        """Attach the in-flight click record to the Pressed that click posts.

        TASK-35640: the record rides on the message itself, so only the
        handling of that one press can use it; a click that never becomes a
        press (or a press from the keyboard) carries nothing anywhere.
        """
        record = self._click_record_in_flight
        if record is not None and isinstance(message, Button.Pressed):
            self._click_record_in_flight = None
            setattr(message, _CLICK_RECORD_ATTRIBUTE, record)
        return super().post_message(message)


#: The attribute a session tab's ``Button.Pressed`` carries its click record in.
_CLICK_RECORD_ATTRIBUTE = "_console_session_tab_click_record"


def session_tab_click_record(pressed: Button.Pressed) -> Any:
    """The record the click behind ``pressed`` took, or None (TASK-35640).

    Args:
        pressed: A session tab's ``Button.Pressed`` message.

    Returns:
        What ``capture_click_record`` returned for that click, or None when
        the press did not come from a recorded click.
    """
    return getattr(pressed, _CLICK_RECORD_ATTRIBUTE, None)


class ConsoleSessionTabStrip(HorizontalScroll):
    """Session tab strip that maps a plain vertical wheel to horizontal scroll.

    TASK-28028: Textual 8.2.8's base wheel handler only scrolls a
    ``HorizontalScroll`` for shift/ctrl chords -- a plain wheel over this
    height-1 strip fell through to the vertical path, which
    ``overflow-y: hidden`` disables, so tabs pushed off-screen were
    unreachable by wheel. Wheel-down scrolls toward later tabs, wheel-up
    back toward earlier ones, matching the shift-wheel convention the base
    class already defines. The event is stopped only when the strip
    actually moved, so a wheel at an edge still bubbles (e.g. to the
    transcript around it).
    """

    def __init__(self, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        #: Set by ``ConsoleSessionSurface``; invoked whenever the strip's
        #: scroll position OR geometry changes, so the flanking ‹ ›
        #: overflow hints track what is hidden on each side.
        self.on_overflow_state_changed: Callable[[], None] | None = None

    def _on_mouse_scroll_down(self, event: events.MouseScrollDown) -> None:
        if event.ctrl or event.shift:
            super()._on_mouse_scroll_down(event)
            return
        if self._scroll_right_for_pointer(animate=False):
            event.stop()

    def _on_mouse_scroll_up(self, event: events.MouseScrollUp) -> None:
        if event.ctrl or event.shift:
            super()._on_mouse_scroll_up(event)
            return
        if self._scroll_left_for_pointer(animate=False):
            event.stop()

    def watch_scroll_x(self, old_value: float, new_value: float) -> None:
        """Extend the base scrollbar/refresh watcher with hint recomputation.

        Args:
            old_value: The strip's horizontal scroll offset before the change.
            new_value: The strip's horizontal scroll offset after the change.
        """
        super().watch_scroll_x(old_value, new_value)
        if round(old_value) != round(new_value):
            self._notify_overflow_state_changed()

    def _on_resize(self, event: events.Resize) -> None:
        # A resize re-clips the strip: the hidden-on-each-side truth changes
        # even though scroll_x did not. No super() call: ScrollableContainer
        # defines no _on_resize of its own (layout handles the resize).
        del event
        self._notify_overflow_state_changed()

    def _notify_overflow_state_changed(self) -> None:
        callback = self.on_overflow_state_changed
        if callback is not None:
            try:
                callback()
            except Exception:
                # Best effort: the hints are an affordance, never a
                # critical path (same rationale as the scroll scheduling
                # in ``sync_sessions``).
                pass


class ConsoleSessionSurface(Vertical):
    """Host Console transcript/event stream sessions without legacy chat chrome."""

    def __init__(
        self,
        app_instance: Any,
        *,
        background_effect_settings: ConsoleBackgroundEffectSettings | None = None,
        capture_session_tab_click: Callable[[str], Any] | None = None,
        **kwargs: Any,
    ) -> None:
        super().__init__(**kwargs)
        self.app_instance = app_instance
        #: TASK-33622.7: records the composer when a session tab is clicked.
        self._capture_session_tab_click = capture_session_tab_click
        self.background_effect_settings = (
            background_effect_settings or ConsoleBackgroundEffectSettings()
        )
        self._session_sync_lock = asyncio.Lock()
        #: Title of the active conversation/session shown in the transcript
        #: header; ``None`` renders the static section label.
        self._session_title: str | None = None
        #: Per-session run markers from the most recent ``sync_sessions`` pass,
        #: read by ``_sync_tab_overflow_hints`` to surface hidden attention.
        self._session_markers: dict[str, ConsoleRunMarker] = {}

    def compose(self) -> ComposeResult:
        title = Static(
            self._render_transcript_title(),
            id="console-transcript-title",
            classes="destination-section console-transcript-title",
        )
        title.remove_class(*(name for name in title.classes if name.startswith("h-")))
        title.set_styles(height=None)
        title.add_class("h-1")
        title.styles.min_height = 1
        yield title

        yield self._build_tab_strip_row()
        yield self._build_fleet_coachmark()
        yield ChatTaskCards(id="console-task-surface")
        yield ConsoleActivityOutcomeNotice(id="console-activity-outcome-notice")
        yield ConsoleTranscriptSurface(
            self._transcript_background_effect_settings(
                self.background_effect_settings
            ),
            id="console-transcript-surface",
            classes="console-transcript-surface",
        )

    def _build_tab_strip_row(self) -> Horizontal:
        """Build the tab strip row: ‹ hint, the strip, › hint.

        TASK-28028: the row carries the `.console-session-tab-strip` class
        (panel background + bottom margin now live on the row, not the
        strip, so the flanking ‹ › hints sit on the same panel), while the
        strip itself keeps `#console-native-tab-strip` so every existing
        query keeps resolving.
        """
        tab_strip = ConsoleSessionTabStrip(id="console-native-tab-strip")
        tab_strip.remove_class(
            *(name for name in tab_strip.classes if name.startswith("h-"))
        )
        tab_strip.set_styles(height=None)
        tab_strip.add_class("h-1")
        tab_strip.styles.min_height = 1
        tab_strip.styles.max_height = 1
        # The row owns the strip family's bottom margin; the zero-margin
        # utility overrides the shared `#console-native-tab-strip` rule so a
        # margin never eats the row's single line.
        tab_strip.add_class("m-0")
        tab_strip.remove_class(
            *(name for name in tab_strip.classes if name.startswith("w-"))
        )
        tab_strip.set_styles(width=None)
        tab_strip.add_class("w-fill")
        tab_strip.styles.scrollbar_size_horizontal = 0
        tab_strip.on_overflow_state_changed = self._sync_tab_overflow_hints

        strip_row = Horizontal(classes="console-session-tab-strip")
        strip_row.remove_class(
            *(name for name in strip_row.classes if name.startswith("h-"))
        )
        strip_row.set_styles(height=None)
        strip_row.add_class("h-1")
        strip_row.styles.min_height = 1
        strip_row.styles.max_height = 1
        # Children attach via compose_add_child (mirrors the
        # `_build_fleet_coachmark` pattern) because this helper returns the
        # built row rather than yielding through the compose generator.
        # TASK-45500.12 (F-17): New tab & Temporary stay pinned outside the
        # HorizontalScroll so they never scroll off-screen when many tabs open.
        strip_row.compose_add_child(
            self._build_overflow_hint(CONSOLE_TAB_OVERFLOW_LEFT_ID, GLYPH_COLLAPSE_LEFT)
        )
        strip_row.compose_add_child(tab_strip)
        strip_row.compose_add_child(
            self._build_overflow_hint(
                CONSOLE_TAB_OVERFLOW_RIGHT_ID,
                GLYPH_COLLAPSE_RIGHT,
                width=CONSOLE_TAB_OVERFLOW_RIGHT_WIDTH,
                align_right=True,
            )
        )
        strip_row.compose_add_child(self._build_new_tab_button())
        strip_row.compose_add_child(self._build_new_temporary_tab_button())
        return strip_row

    def _build_overflow_hint(
        self,
        hint_id: str,
        glyph: str,
        *,
        width: int = CONSOLE_TAB_OVERFLOW_HINT_WIDTH,
        align_right: bool = False,
    ) -> Static:
        """Build one (initially hidden) fixed-width tab-strip overflow hint."""
        hint = Static(resolve_glyph(glyph), id=hint_id, markup=False)
        hint.tooltip = "More tabs this way — scroll the tab strip (mouse wheel)."
        hint.remove_class(*(name for name in hint.classes if name.startswith("w-")))
        hint.set_styles(width=None)
        hint.add_class(f"w-{width}")
        hint.styles.min_width = width
        hint.styles.max_width = width
        if align_right:
            hint.styles.text_align = "right"
        hint.remove_class(*(name for name in hint.classes if name.startswith("h-")))
        hint.set_styles(height=None)
        hint.add_class("h-1")
        hint.styles.min_height = 1
        hint.styles.max_height = 1
        hint.styles.text_wrap = "nowrap"
        hint.styles.text_overflow = "clip"
        # Collapsed out of layout while the strip does not overflow so short
        # tab strips have zero left indentation and full width. Once the strip
        # overflows, both hints stay displayed and hide per-side with
        # visibility:hidden so scrolling across left/right overflow boundaries
        # never shifts the 1fr strip (Qodo PR #2327 anti-jitter).
        hint.display = False
        hint.styles.visibility = "hidden"
        return hint

    def _sync_tab_overflow_hints(self) -> None:
        """Show symmetric overflow indicators on sides with hidden tabs.

        Both indicators display the count of tabs hidden past that edge plus
        the highest-urgency attention marker among them (e.g. ``◂ +3`` /
        ``◂ ◆ +3`` on the left and ``+3 ▸`` / ``+3 ◆ ▸`` on the right).
        Best-effort by design: toggles ``visibility`` and updates with
        ``layout=False`` so the fixed-width cells never shift the strip's
        region.
        """
        try:
            strip = self.query_one("#console-native-tab-strip", HorizontalScroll)
            left = self.query_one(f"#{CONSOLE_TAB_OVERFLOW_LEFT_ID}", Static)
            right = self.query_one(f"#{CONSOLE_TAB_OVERFLOW_RIGHT_ID}", Static)
        except Exception:
            return
        hidden_right = round(strip.max_scroll_x - strip.scroll_x) > 0
        hidden_left = round(strip.scroll_x) > 0
        overflowing = hidden_left or hidden_right
        viewport = strip.content_region
        hidden_left_count = 0
        hidden_left_markers: set[ConsoleRunMarker] = set()
        hidden_right_count = 0
        hidden_right_markers: set[ConsoleRunMarker] = set()
        session_markers = getattr(self, "_session_markers", {})
        if (hidden_left or hidden_right) and viewport.width > 0:
            visible_left = round(strip.scroll_x)
            visible_right = visible_left + viewport.width
            for child in strip.children:
                child_id = child.id or ""
                if not child_id.startswith("console-session-tab-"):
                    continue
                virtual = child.virtual_region
                if virtual.width <= 0:
                    continue
                session_id = child_id.removeprefix("console-session-tab-")
                marker = session_markers.get(session_id, ConsoleRunMarker.NONE)
                if hidden_left and virtual.x < visible_left:
                    hidden_left_count += 1
                    if marker is not ConsoleRunMarker.NONE:
                        hidden_left_markers.add(marker)
                if hidden_right and virtual.right > visible_right:
                    hidden_right_count += 1
                    if marker is not ConsoleRunMarker.NONE:
                        hidden_right_markers.add(marker)

        top_left_marker = next(
            (m for m in _OVERFLOW_MARKER_PRIORITY if m in hidden_left_markers),
            ConsoleRunMarker.NONE,
        )
        left_arrow = resolve_glyph(GLYPH_COLLAPSE_LEFT)
        if hidden_left_count > 0:
            left_marker_glyph = resolve_glyph(
                CONSOLE_RUN_MARKER_GLYPHS.get(top_left_marker, "")
            )
            left_label = (
                f"{left_arrow} {left_marker_glyph} +{hidden_left_count}"
                if left_marker_glyph
                else f"{left_arrow} +{hidden_left_count}"
            )
            left_meaning = CONSOLE_RUN_MARKER_MEANINGS.get(top_left_marker, "")
            left.tooltip = _overflow_tooltip("left", hidden_left_count, left_meaning)
        else:
            left_label = left_arrow
            left.tooltip = "More tabs this way — scroll the tab strip (mouse wheel)."
        if str(left.content) != left_label:
            left.update(left_label, layout=False)

        top_right_marker = next(
            (m for m in _OVERFLOW_MARKER_PRIORITY if m in hidden_right_markers),
            ConsoleRunMarker.NONE,
        )
        right_arrow = resolve_glyph(GLYPH_COLLAPSE_RIGHT)
        if hidden_right_count > 0:
            right_marker_glyph = resolve_glyph(
                CONSOLE_RUN_MARKER_GLYPHS.get(top_right_marker, "")
            )
            right_label = (
                f"+{hidden_right_count} {right_marker_glyph} {right_arrow}"
                if right_marker_glyph
                else f"+{hidden_right_count} {right_arrow}"
            )
            right_meaning = CONSOLE_RUN_MARKER_MEANINGS.get(top_right_marker, "")
            right.tooltip = _overflow_tooltip("right", hidden_right_count, right_meaning)
        else:
            right_label = right_arrow
            right.tooltip = "More tabs this way — scroll the tab strip (mouse wheel)."
        if str(right.content) != right_label:
            right.update(right_label, layout=False)

        if not overflowing:
            if left.display:
                left.display = False
            if right.display:
                right.display = False
            left.styles.visibility = "hidden"
            right.styles.visibility = "hidden"
        else:
            if not left.display:
                left.display = True
            if not right.display:
                right.display = True
            left.styles.visibility = "visible" if hidden_left else "hidden"
            right.styles.visibility = "visible" if hidden_right else "hidden"

    def _build_fleet_coachmark(self) -> Horizontal:
        """Build the (initially hidden) one-time parallel-agents coach-mark.

        Fleet-UX expert review F2 / Upgrade proposal 1 (task-1232): composed
        every time (mirrors the composer's `#console-clear-attachment`
        pattern of always mounting a `display: none` control and toggling
        it later) so visibility is driven by `show_fleet_coachmark`/
        `hide_fleet_coachmark` calls off real state, never by a one-shot
        value baked in at mount time.
        """
        row = Horizontal(
            id="console-fleet-coachmark",
            classes="console-fleet-coachmark",
        )
        row.remove_class(*(name for name in row.classes if name.startswith("h-")))
        row.set_styles(height=None)
        row.add_class("h-1")
        row.styles.min_height = 1
        row.styles.max_height = 1
        row.styles.display = "none"
        text = Static("", id="console-fleet-coachmark-text")
        text.remove_class(*(name for name in text.classes if name.startswith("w-")))
        text.set_styles(width=None)
        text.add_class("w-fill")
        dismiss = Button(
            resolve_glyph(GLYPH_CLOSE),
            id="console-fleet-coachmark-dismiss",
            compact=True,
        )
        dismiss.tooltip = "Dismiss"
        dismiss.remove_class(
            *(name for name in dismiss.classes if name.startswith("w-"))
        )
        dismiss.set_styles(width=None)
        dismiss.add_class("w-3")
        dismiss.styles.min_width = CONSOLE_FLEET_COACHMARK_DISMISS_WIDTH
        dismiss.styles.max_width = CONSOLE_FLEET_COACHMARK_DISMISS_WIDTH
        # Children are composed via `compose_add_child` rather than a
        # generator `with row: yield ...` block because THIS helper itself
        # returns a plain `Horizontal` (not a generator) so its caller can
        # `yield self._build_fleet_coachmark()` alongside the tab strip's own
        # already-established `with tab_strip: yield ...` pattern.
        row.compose_add_child(text)
        row.compose_add_child(dismiss)
        return row

    def show_fleet_coachmark(self, text: str) -> None:
        """Reveal the one-time parallel-agents coach-mark with the given copy.

        Args:
            text: Plain-text copy to show; rendered via ``rich.text.Text``
                (not markup-parsed) so the copy is safe even if it ever
                contains literal square brackets.
        """
        try:
            banner = self.query_one("#console-fleet-coachmark")
            content = self.query_one("#console-fleet-coachmark-text", Static)
        except Exception:
            return
        content.update(Text(text))
        banner.styles.display = "block"

    def hide_fleet_coachmark(self) -> None:
        """Hide the parallel-agents coach-mark (dismissed, or nothing to show)."""
        try:
            banner = self.query_one("#console-fleet-coachmark")
        except Exception:
            return
        banner.styles.display = "none"

    def _build_new_tab_button(self) -> Button:
        """Return the compact symbolic Console new-session control."""
        button = Button("New tab", id="console-new-chat-tab", compact=True)
        button.FOCUS_ON_CLICK = False  # TASK-33622.7: see ConsoleSessionTabButton
        button.tooltip = "New Console tab"
        button.remove_class(*(name for name in button.classes if name.startswith("w-")))
        button.set_styles(width=None)
        button.add_class("w-13")
        button.styles.min_width = CONSOLE_NEW_TAB_BUTTON_WIDTH
        button.styles.max_width = CONSOLE_NEW_TAB_BUTTON_WIDTH
        button.remove_class(*(name for name in button.classes if name.startswith("h-")))
        button.set_styles(height=None)
        button.add_class("h-1")
        button.styles.min_height = CONSOLE_NEW_TAB_BUTTON_HEIGHT
        button.styles.max_height = CONSOLE_NEW_TAB_BUTTON_HEIGHT
        return button

    def _build_new_temporary_tab_button(self) -> Button:
        """Return the tab-strip control for a chat that is never saved."""
        button = Button("Temporary", id="console-new-temporary-tab", compact=True)
        button.FOCUS_ON_CLICK = False  # TASK-33622.7: see ConsoleSessionTabButton
        button.tooltip = "New temporary Console tab — not saved locally"
        button.remove_class(*(name for name in button.classes if name.startswith("h-")))
        button.remove_class(*(name for name in button.classes if name.startswith("w-")))
        button.set_styles(width=None)
        button.add_class("w-13", "h-1")
        button.styles.min_width = CONSOLE_NEW_TAB_BUTTON_WIDTH
        button.styles.max_width = CONSOLE_NEW_TAB_BUTTON_WIDTH
        button.styles.min_height = CONSOLE_NEW_TAB_BUTTON_HEIGHT
        button.styles.max_height = CONSOLE_NEW_TAB_BUTTON_HEIGHT
        return button

    @classmethod
    def _display_title(cls, title: str, *, prefix_cells: int = 0) -> str:
        """Return a tab label that preserves space for prefixes and close controls.

        TASK-375 originally middle-truncated here ("Long conv…local RAG")
        so a shared first word wouldn't collapse two conversations to the
        same fragment. Fleet-UX expert review F7 (task-1234): the mark
        lands mid-word often enough to read as GARBLED rather than
        truncated ("What is t…ate an."), which live UAT judged the worse
        defect. END-truncation now matches ``derive_console_session_title``
        (``console_chat_models.py``, the auto-title helper this label
        usually renders) -- one truncation convention, not two. TASK-45500.12
        (F-17): ``prefix_cells`` subtracts prefix markers (``Q2 ◌ ● `` etc.)
        from the 19-cell usable budget BEFORE truncating, using terminal cell
        width so prefixes never clip the right end of titles or their ``…``.
        """
        normalized_title = (
            sanitize_character_display_label(
                title,
                max_characters=CONSOLE_SESSION_TITLE_MAX_CHARACTERS,
            )
            or "Untitled"
        )
        budget = max(1, CONSOLE_SESSION_TAB_DISPLAY_CHARS - max(0, prefix_cells))
        if cell_len(normalized_title) <= budget:
            return normalized_title
        if budget <= 1:
            return "…"
        keep_cells = budget - 1  # room for the 1-cell ellipsis
        kept: list[str] = []
        used = 0
        for ch in normalized_title:
            ch_cells = cell_len(ch)
            if used + ch_cells > keep_cells:
                break
            kept.append(ch)
            used += ch_cells
        return f"{''.join(kept).rstrip()}…"

    def _build_session_tab_button(
        self,
        session: ConsoleChatSession,
        *,
        active: bool,
        marker: ConsoleRunMarker = ConsoleRunMarker.NONE,
        queued_count: int = 0,
    ) -> Button:
        """Build a stable-width Console session tab title button."""
        classes = "console-session-tab"
        if active:
            classes = f"{classes} console-session-tab-active"
        button = ConsoleSessionTabButton(
            Content(
                self._tab_label(
                    session.title,
                    marker=marker,
                    ephemeral=session.ephemeral,
                    queued_count=queued_count,
                )
            ),
            id=f"console-session-tab-{session.id}",
            classes=classes,
            compact=True,
            session_id=session.id,
            capture_click_record=self._capture_session_tab_click,
        )
        button.tooltip = _session_tab_tooltip(
            session,
            active=active,
            marker=marker,
            queued_count=queued_count,
        )
        button.remove_class(*(name for name in button.classes if name.startswith("w-")))
        button.set_styles(width=None)
        button.add_class("w-21")
        button.styles.min_width = CONSOLE_SESSION_TAB_WIDTH
        button.styles.max_width = CONSOLE_SESSION_TAB_WIDTH
        button.remove_class(*(name for name in button.classes if name.startswith("h-")))
        button.set_styles(height=None)
        button.add_class("h-1")
        button.styles.min_height = 1
        button.styles.max_height = 1
        return button

    @classmethod
    def _tab_label(
        cls,
        title: str,
        *,
        marker: ConsoleRunMarker = ConsoleRunMarker.NONE,
        ephemeral: bool = False,
        queued_count: int = 0,
    ) -> str:
        """Return the tab label, prefixed with its fleet run-marker glyph.

        Parallel-agents spec PA-T8: sourced from ``CONSOLE_RUN_MARKER_GLYPHS``
        so RUNNING/NEEDS_APPROVAL/FINISHED_OK/FINISHED_FAILED all render here,
        not just the legacy streaming-only glyph. ``ConsoleRunMarker.NONE``'s
        glyph is the empty string, so an unmarked tab gets no stray leading
        space.

        A tab can be both temporary and running (a fleet run started from a
        never-saved chat), so the two markers stack: ``◌ ● Title`` rather
        than one replacing the other.
        """
        prefixes: list[str] = []
        if queued_count:
            prefixes.append(f"Q{queued_count}")
        # Presentation only: never written into session.title, which
        # promotion saves verbatim.
        if ephemeral:
            prefixes.append(resolve_glyph(GLYPH_TEMPORARY))
        glyph = resolve_glyph(CONSOLE_RUN_MARKER_GLYPHS.get(marker, ""))
        if glyph:
            prefixes.append(glyph)
        prefix = f"{' '.join(prefixes)} " if prefixes else ""
        label = cls._display_title(title, prefix_cells=cell_len(prefix))
        return f"{prefix}{label}"

    @staticmethod
    def _resolve_tab_marker(
        session_id: str,
        *,
        streaming_session_id: str | None,
        run_markers: dict[str, ConsoleRunMarker] | None,
    ) -> ConsoleRunMarker:
        """Return the fleet marker to render for a tab.

        ``run_markers`` (keyed by session id, sourced from ``ConsoleChat
        Controller.run_marker_for`` -- parallel-agents spec PA-T8) takes
        precedence when the caller supplies it. Falls back to the legacy
        single-session ``streaming_session_id`` cursor so unit tests that
        drive ``ConsoleSessionSurface.sync_sessions`` directly (without a
        controller) keep working unchanged.
        """
        if run_markers is not None:
            return run_markers.get(session_id, ConsoleRunMarker.NONE)
        if session_id == streaming_session_id:
            return ConsoleRunMarker.RUNNING
        return ConsoleRunMarker.NONE

    def _build_close_tab_button(self, session: ConsoleChatSession) -> Button:
        """Build the compact close control for a Console session tab."""
        close_button = Button(
            resolve_glyph(GLYPH_CLOSE),
            id=f"console-close-session-tab-{session.id}",
            classes="console-session-close-button",
            compact=True,
        )
        close_button.FOCUS_ON_CLICK = False  # TASK-33622.7
        close_button.tooltip = "Close Console tab"
        close_button.remove_class(
            *(name for name in close_button.classes if name.startswith("w-"))
        )
        close_button.set_styles(width=None)
        close_button.add_class("w-3")
        close_button.styles.min_width = CONSOLE_CLOSE_TAB_BUTTON_WIDTH
        close_button.styles.max_width = CONSOLE_CLOSE_TAB_BUTTON_WIDTH
        close_button.remove_class(
            *(name for name in close_button.classes if name.startswith("h-"))
        )
        close_button.set_styles(height=None)
        close_button.add_class("h-1")
        close_button.styles.min_height = CONSOLE_CLOSE_TAB_BUTTON_HEIGHT
        close_button.styles.max_height = CONSOLE_CLOSE_TAB_BUTTON_HEIGHT
        return close_button

    def _desired_tab_child_ids(
        self,
        *,
        sessions: list[ConsoleChatSession],
        active_session_id: str | None,
    ) -> list[str]:
        """Return the expected child ID sequence for the scrollable tab strip."""
        desired_ids: list[str] = []
        for session in sessions:
            desired_ids.append(f"console-session-tab-{session.id}")
            desired_ids.append(f"console-close-session-tab-{session.id}")
        return desired_ids

    def _update_existing_tab_strip(
        self,
        *,
        tab_strip: HorizontalScroll,
        sessions: list[ConsoleChatSession],
        active_session_id: str | None,
        streaming_session_id: str | None = None,
        run_markers: dict[str, ConsoleRunMarker] | None = None,
        queue_counts: dict[str, int] | None = None,
    ) -> None:
        """Update labels, tooltips, and active state without stealing focus."""
        session_by_id = {session.id: session for session in sessions}
        for child in tab_strip.children:
            child_id = child.id or ""
            if child_id.startswith("console-session-tab-"):
                session_id = child_id.removeprefix("console-session-tab-")
                session = session_by_id.get(session_id)
                if session is None or not isinstance(child, Button):
                    continue
                marker = self._resolve_tab_marker(
                    session_id,
                    streaming_session_id=streaming_session_id,
                    run_markers=run_markers,
                )
                child.label = Content(
                    self._tab_label(
                        session.title,
                        marker=marker,
                        ephemeral=session.ephemeral,
                        queued_count=(queue_counts or {}).get(session_id, 0),
                    )
                )
                child.tooltip = _session_tab_tooltip(
                    session,
                    active=session.id == active_session_id,
                    marker=marker,
                    queued_count=(queue_counts or {}).get(session_id, 0),
                )
                child.set_class(
                    session.id == active_session_id,
                    "console-session-tab-active",
                )

    def show_active_session(self, session_id: str | None, title: str | None) -> None:
        """Move the active-tab highlight and header title, mounting nothing.

        TASK-33622.7: a session switch shows its chat at once, before the
        coalescable sync pass reaches ``sync_sessions``, which still owns
        labels, markers, tooltips and any tab that must be mounted.

        Args:
            session_id: Session whose tab is now active.
            title: That session's title for the transcript header.
        """
        self.set_session_title(title)
        try:
            tab_strip = self.query_one("#console-native-tab-strip", HorizontalScroll)
        except NoMatches:
            return
        active_id = f"console-session-tab-{session_id}"
        for child in tab_strip.children:
            if (child.id or "").startswith("console-session-tab-"):
                child.set_class(child.id == active_id, "console-session-tab-active")

    def highlighted_session_id(self) -> str | None:
        """The session whose tab carries the active highlight, if any."""
        try:
            tab_strip = self.query_one("#console-native-tab-strip", HorizontalScroll)
        except NoMatches:
            return None
        for child in tab_strip.children:
            if child.has_class("console-session-tab-active"):
                return (child.id or "").removeprefix("console-session-tab-") or None
        return None

    def _record_mount_churn(self, *, mounted: int = 0, removed: int = 0) -> None:
        """Best-effort tab churn diagnostic hook."""
        try:
            monitor = getattr(self.app_instance, "ui_responsiveness_monitor", None)
            if monitor is not None:
                monitor.record_mounts(
                    "console-tabs",
                    mounted=mounted,
                    removed=removed,
                )
        except Exception:
            return

    def _session_strip_is_attached(self, tab_strip: HorizontalScroll) -> bool:
        """Check that an awaited tab update still owns the attached strip."""
        if (
            not self.is_attached
            or self.app._exit
            or not tab_strip.is_attached
            or self._closing
            or self._closed
            or self._pruning
            or tab_strip._closing
            or tab_strip._closed
            or tab_strip._pruning
        ):
            return False
        try:
            return (
                self.query_one("#console-native-tab-strip", HorizontalScroll)
                is tab_strip
            )
        except NoMatches:
            return False


    async def sync_sessions(
        self,
        *,
        sessions: list[ConsoleChatSession],
        active_session_id: str | None,
        streaming_session_id: str | None = None,
        run_markers: dict[str, ConsoleRunMarker] | None = None,
        queue_counts: dict[str, int] | None = None,
    ) -> None:
        """Render native Console session tabs from controller-owned state.

        Args:
            run_markers: Per-session fleet run marker (parallel-agents spec
                PA-T8), keyed by session id and sourced from
                ``ConsoleChatController.run_marker_for``. When ``None`` (unit
                tests that drive this surface directly, without a
                controller), falls back to the legacy ``streaming_session_id``
                single-session cursor for the RUNNING glyph only.
        """
        if not self.is_attached or self._closing or self._closed or self._pruning:
            return
        active_session = next(
            (session for session in sessions if session.id == active_session_id),
            None,
        )
        self.set_session_title(active_session.title if active_session else None)
        async with self._session_sync_lock:
            if (
                not self.is_attached
                or self.app._exit
                or self._closing
                or self._closed
                or self._pruning
            ):
                return
            try:
                tab_strip = self.query_one(
                    "#console-native-tab-strip", HorizontalScroll
                )
            except NoMatches:
                return
            # A copied pump context does not identify its actual mount task.
            # Eager execution can enter Mount before Textual assigns _task.
            task = asyncio.current_task()
            strip_task = tab_strip._task
            owns_mount = (
                active_message_pump.get(None) is tab_strip
                and task is not None
                and task is strip_task
            )
            if (
                not owns_mount
                and strip_task is None
                and task is not None
                and active_message_pump.get(None) is tab_strip
            ):
                function = inspect.getattr_static(
                    type(tab_strip), "_process_messages", None
                )
                coroutine = task.get_coro()
                frame = coroutine.cr_frame if type(coroutine) is CoroutineType else None
                owns_mount = (
                    type(function) is FunctionType
                    and type(coroutine) is CoroutineType
                    and coroutine.cr_code is function.__code__
                    and frame is not None
                    and frame.f_locals.get("self") is tab_strip
                )
                del frame, coroutine, function
            if not owns_mount:
                await tab_strip._mounted_event.wait()
            if not self._session_strip_is_attached(tab_strip):
                return
            self._session_markers = {
                session.id: self._resolve_tab_marker(
                    session.id,
                    streaming_session_id=streaming_session_id,
                    run_markers=run_markers,
                )
                for session in sessions
            }
            desired_ids = self._desired_tab_child_ids(
                sessions=sessions,
                active_session_id=active_session_id,
            )
            existing_ids = [child.id for child in tab_strip.children]
            if existing_ids == desired_ids:
                self._update_existing_tab_strip(
                    tab_strip=tab_strip,
                    sessions=sessions,
                    active_session_id=active_session_id,
                    streaming_session_id=streaming_session_id,
                    run_markers=run_markers,
                    queue_counts=queue_counts,
                )
                self._sync_tab_overflow_hints()
                return

            appended = (
                len(desired_ids) == len(existing_ids) + 2
                and existing_ids == desired_ids[:-2]
            )
            if appended:
                self._update_existing_tab_strip(
                    tab_strip=tab_strip,
                    sessions=sessions[:-1],
                    active_session_id=active_session_id,
                    streaming_session_id=streaming_session_id,
                    run_markers=run_markers,
                    queue_counts=queue_counts,
                )
                removed_count = 0
            else:
                removed_count = len(tab_strip.children)
                # Each removal or mount can yield to navigation or app shutdown.
                for child in list(tab_strip.children):
                    await finish_removal(child.remove())
                    if not self._session_strip_is_attached(tab_strip):
                        return

            for session in sessions[-1:] if appended else sessions:
                tab = self._build_session_tab_button(
                    session,
                    active=session.id == active_session_id,
                    marker=self._resolve_tab_marker(
                        session.id,
                        streaming_session_id=streaming_session_id,
                        run_markers=run_markers,
                    ),
                    queued_count=(queue_counts or {}).get(session.id, 0),
                )
                if appended:
                    await tab_strip.mount(
                        tab,
                        self._build_close_tab_button(session),
                    )
                else:
                    await tab_strip.mount(tab)
                    if not self._session_strip_is_attached(tab_strip):
                        return
                    await tab_strip.mount(self._build_close_tab_button(session))
                if not self._session_strip_is_attached(tab_strip):
                    return
            self._record_mount_churn(
                mounted=2 if appended else len(desired_ids), removed=removed_count
            )
        # TASK-28028: mounted/removed tabs change what is hidden past each
        # edge even when scroll_x does not move; refresh the ‹ › hints once
        # the new children have laid out (same best-effort rationale as the
        # scroll scheduling below -- surfaces built outside a running app
        # have no message pump).
        try:
            self.call_after_refresh(self._sync_tab_overflow_hints)
        except Exception:
            pass
        if active_session_id is not None:
            try:
                self.call_after_refresh(
                    self._scroll_active_tab_into_view, active_session_id
                )
            except Exception:
                # Best effort only: surfaces built outside a running app
                # (test doubles via __new__) have no message pump to
                # schedule the scroll with.
                pass

    def _scroll_active_tab_into_view(
        self, session_id: str, *, _attempts: int = 20
    ) -> None:
        """Bring the active tab into the strip's visible scroll window.

        TASK-2154.4: freshly mounted tabs still have a zero region when the
        ``call_after_refresh`` scheduled from ``sync_sessions`` fires, and
        ``scroll_to_widget`` on a zero region is a silent no-op. Frame-based
        retries do not help either: the sync storm after a session switch
        keeps re-mounting the strip, so the tab's region stays zero across
        several refresh cycles and the active tab never scrolled into view
        once the strip overflowed (real-app behavior; the surface-level unit
        test laid out fast enough to mask it). Retry on a wall-clock timer
        until the tab is laid out, bounded so a detached/removed tab cannot
        reschedule forever (20 x 50ms = 1s worst case).
        """
        try:
            tab_strip = self.query_one("#console-native-tab-strip", HorizontalScroll)
            tab = tab_strip.query_one(f"#console-session-tab-{session_id}", Button)
        except Exception:
            return
        if tab.region.width == 0:
            if _attempts > 0:
                try:
                    self.set_timer(
                        0.05,
                        lambda: self._scroll_active_tab_into_view(
                            session_id, _attempts=_attempts - 1
                        ),
                    )
                except Exception:
                    # Same best-effort rationale as the call site below.
                    pass
            return
        try:
            tab_strip.scroll_to_widget(tab, animate=False)
        except Exception:
            return
        # The programmatic scroll moved scroll_x without a wheel event; the
        # watcher covers it, but this also catches the no-movement case
        # where layout only just settled (region was zero above).
        self._sync_tab_overflow_hints()

    def set_session_title(self, title: str | None) -> None:
        """Show the active conversation/session title in the transcript header.

        Falls back to the static section label when ``title`` is empty or
        ``None``. Best-effort: a no-op when the header is not mounted.

        Args:
            title: Active conversation/session title, or ``None`` to reset.
        """
        normalized = sanitize_character_display_label(
            title,
            max_characters=CONSOLE_SESSION_TITLE_MAX_CHARACTERS,
        )
        self._session_title = normalized or None
        try:
            header = self.query_one("#console-transcript-title", Static)
            title_content = self._render_transcript_title()
            if header.content != title_content:
                header.update(title_content, layout=False)
        except Exception:
            return

    def _render_transcript_title(self) -> Text:
        """Return the transcript header text for the current session title."""
        # ``getattr`` because tests sometimes drive instances built with
        # ``__new__`` that never ran ``__init__``.
        if getattr(self, "_session_title", None):
            return Text(f"{CONSOLE_TRANSCRIPT_TITLE} | {self._session_title}")
        return Text(CONSOLE_TRANSCRIPT_TITLE)

    def sync_inline_guidance(
        self,
        card_state: ConsoleSetupCardState,
        *,
        provider_action_label: str = "",
        provider_action_tooltip: str = "",
    ) -> None:
        """Keep guidance out of the title and sync the empty transcript card state.

        Args:
            card_state: Setup guidance to display when the transcript is empty.
            provider_action_label: Setup action label; empty hides the action.
            provider_action_tooltip: Tooltip describing the setup action.
        """
        try:
            title = self.query_one("#console-transcript-title", Static)
        except Exception:
            return
        title_content = self._render_transcript_title()
        if title.content != title_content:
            title.update(title_content, layout=False)

        try:
            transcript = active_console_transcript(self)
        except Exception:
            return
        if transcript is None:
            return
        transcript.sync_empty_state(
            card_state,
            provider_action_label=provider_action_label,
            provider_action_tooltip=provider_action_tooltip,
        )

    def sync_background_effect_settings(
        self,
        settings: ConsoleBackgroundEffectSettings,
    ) -> None:
        """Apply updated Console background settings to the mounted transcript surface."""
        self.background_effect_settings = settings
        try:
            surface = self.query_one(
                "#console-transcript-surface",
                ConsoleTranscriptSurface,
            )
        except NoMatches:
            return
        surface.update_settings(self._transcript_background_effect_settings(settings))

    @staticmethod
    def _transcript_background_effect_settings(
        settings: ConsoleBackgroundEffectSettings,
    ) -> ConsoleBackgroundEffectSettings:
        """Return settings safe for the transcript-scoped effect surface."""
        if settings.scope == "transcript":
            return settings
        return replace(settings, enabled=False)
