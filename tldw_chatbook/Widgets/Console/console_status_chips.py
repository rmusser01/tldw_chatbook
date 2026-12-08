"""Console status strip: one clickable text line (provider/model/assistant/
source/tool/approval plus the retrieval-scope, run, rate and cost segments).
The Library policy readout lives in the composer menu (TASK-35160 follow-up):
its segment left the line and the menu's "Library access..." entry opens the
same two-axis policy editor the segment click used to open.

TASK-35160: the strip used to compose ~11 bordered chip widgets -- each with
background, margin, padding and a 34-cell ellipsis cap, roughly 30-40 columns
of overhead that pushed labels off the row. The strip is now ONE focusable
``Static`` rendering a single markup line whose segments are ``[@click]``
spans: the same information as text, hover-underline on actionable segments,
and clicks that post the SAME typed messages the chips posted
(``OpenRequested`` / ``SaveRequested`` / ``ReviewRequested`` /
``ConsoleCostChipPressed``), so ``ChatScreen``'s ``@on`` handlers are
unchanged. The chip widget classes remain as message-carrier namespaces --
their names are the strip's public contract (imports in extensions, tests and
the screen all reference ``ConsoleRunChip.OpenRequested`` and friends).

Keyboard parity: the line is focusable; ``left``/``right`` move a visible
segment cursor, ``home``/``end`` jump, ``enter``/``space`` activate the
cursored segment (the cost breakdown modal's keyboard entry lives here, as
it did on the cost chip). Per-segment tooltips no longer exist (one widget,
one tooltip); segment detail lives in the destinations the segments open.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable

from rich import markup as rich_markup
from rich.cells import cell_len
from textual import events, on
from textual.app import ComposeResult
from textual.binding import Binding
from textual.containers import Horizontal, HorizontalScroll
from textual.css.query import NoMatches
from textual.message import Message
from textual.widgets import Button, Static

from tldw_chatbook.Chat.console_cost_tracker import ConsoleCostState
from tldw_chatbook.Chat.console_display_state import (
    CONSOLE_INSPECTOR_NO_APPROVAL_REASON,
    ConsoleControlState,
    ConsoleRetrievalScopeState,
)
from tldw_chatbook.Chat.console_ephemeral import TEMPORARY_TOOLTIP, temporary_label
from tldw_chatbook.Chat.rag_scope import SCOPE_REASON_EMPTY, scope_empty_notice
from tldw_chatbook.Widgets.Chat_Widgets.chat_approval_card import ChatApprovalCard
from tldw_chatbook.Widgets.Console.console_retrieval_scope_row import (
    UNSCOPED_LABEL as SCOPE_ROW_UNSCOPED_LABEL,
)
from tldw_chatbook.Widgets.glyph_fallback import resolve_chrome_glyphs, resolve_glyph


def _items_word(count: int) -> str:
    """Return the singular/plural scope-unit word for a count."""
    return "item" if count == 1 else "items"


# ---------------------------------------------------------------------------
# Segment message namespaces. These were focusable chip widgets until
# TASK-35160 collapsed the strip into one text line; the classes remain as
# the carriers of the strip's typed activation messages, because every
# ``ChatScreen`` handler, test and extension import references them by name.


class ConsoleApprovalsChip:
    """Approvals segment: activation asks the strip to focus the approval card."""

    class ReviewRequested(Message):
        """Posted when the approvals segment is activated."""


class ConsoleModelChip:
    """Provider/model segment: activation opens Switch model (Alt+M's popover)."""

    class OpenRequested(Message):
        """Posted when a provider/model segment is activated."""


class ConsoleAssistantChip:
    """Assistant segment: activation opens the character picker."""

    class OpenRequested(Message):
        """Posted when the assistant/character segment is activated."""


class ConsoleSystemPromptChip:
    """System-prompt segment: activation opens the system-prompt editor."""

    class OpenRequested(Message):
        """Posted when the system-prompt segment is activated."""


class ConsoleScopeChip:
    """Retrieval-scope segment: activation opens the scope picker."""

    class OpenRequested(Message):
        """Posted when the scope segment is activated."""


class ConsoleSourcesChip:
    """Staged-sources segment: activation opens the Inspector rail."""

    class OpenRequested(Message):
        """Posted when the sources segment is activated from keyboard or mouse."""


class ConsoleToolsChip:
    """Tools-readiness segment: activation opens the Inspector rail."""

    class OpenRequested(Message):
        """Posted when the tools segment is activated from keyboard or mouse."""


class ConsoleEmergencyStopChip:
    """Emergency-stop segments (TASK-33620.1): the hold, then its Clear.

    Only the Clear segment is actionable; it lifts the stop.
    """

    class ClearRequested(Message):
        """Posted when the Clear segment is activated from keyboard or mouse."""


class ConsoleHeldSlotsChip:
    """Tool slots held by unproven cleanups (TASK-41307): opens the list."""

    class OpenRequested(Message):
        """Posted when the held-slots segment is activated."""


class ConsoleRunChip:
    """Active-run segment: activation opens the Inspector rail."""

    class OpenRequested(Message):
        """Posted when the run segment is activated from keyboard or mouse."""


class ConsoleRateChip:
    """Settled tokens-per-second segment (TASK-35100). Display-only -- activation
    belongs to the run segment (Inspector) and cost segment (breakdown modal)."""


class ConsoleTemporaryChip:
    """Temporary-chat segment: activation saves the chat."""

    class SaveRequested(Message):
        """Posted when the temporary segment is activated."""


class ConsoleCostChip:
    """Cost segment: activation opens the cost breakdown modal (task-4)."""

    class ConsoleCostChipPressed(Message):
        """Posted when the cost segment is activated from keyboard or mouse."""


class ConsoleLibraryChip:
    """Library authority segment: activation opens the Library access modal (ADR-079)."""

    class OpenRequested(Message):
        """Posted when the Library segment is activated from keyboard or mouse."""


class ConsoleFlagsOverflowChip:
    """Slot 4 ``+N ▾`` overflow segment: opens the folded flags popover."""

    class OpenRequested(Message):
        """Posted when the ``+N ▾`` overflow segment is activated."""


class ConsoleVoiceFlagChip:
    """Non-default active voice flags segment: opens voice options."""

    class OpenRequested(Message):
        """Posted when a voice status flag is activated."""


from tldw_chatbook.UI.Console_Modules.status_row import (  # noqa: E402
    CONSOLE_CONFIG_UNREADABLE_STRIP_LABEL as CONSOLE_CONFIG_UNREADABLE_STRIP_LABEL,
)


@dataclass(frozen=True)
class StatusSegment:
    """One rendered segment of the single-line status strip.

    Attributes:
        name: Stable identifier (drives the ``[@click]`` action argument and
            the keyboard cursor).
        label: Plain text rendered for the segment (markup-escaped on render).
        visible: ``False`` drops the segment from the line entirely (the old
            chips' display toggles).
        actionable: Whether activation/click posts the segment's message
            (``False`` for read-only segments like the rate badge).
        dim: Low-emphasis styling (inactive counters, normal cost).
        alert: High-emphasis styling (action-required counters, empty scope).
    """

    name: str
    label: str = ""
    visible: bool = True
    actionable: bool = True
    dim: bool = False
    alert: bool = False


class ConsoleStatusText(Static):
    """The whole status strip as one focusable, clickable text line.

    Segments arrive via :meth:`set_segments`; the line re-renders only when
    the composed markup changed. Actionable segments carry a
    ``[@click="open_segment('<name>')"]`` span -- bare content actions
    resolve on this widget (probe-verified on Textual 8.2.8) -- and post the
    legacy chip message classes, so the host screen's handlers are unchanged.
    Keyboard: ``left``/``right`` move a reverse-video cursor across the
    visible segments, ``home``/``end`` jump, ``enter``/``space`` activate.
    """

    can_focus = True

    BINDINGS = [
        Binding("left", "cursor_left", "Previous segment", show=False),
        Binding("right", "cursor_right", "Next segment", show=False),
        Binding("home", "cursor_home", "First segment", show=False),
        Binding("end", "cursor_end", "Last segment", show=False),
        Binding("enter", "activate_segment", "Open segment", show=False),
        Binding("space", "activate_segment", "Open segment", show=False),
        # Wheel parity for keyboard-only users: page the viewport without
        # moving the segment cursor (the cursor walks one segment per key
        # press and scroll-visible -- these move the VIEW itself).
        Binding("shift+right", "viewport_right", "Scroll strip right", show=False),
        Binding("shift+left", "viewport_left", "Scroll strip left", show=False),
    ]

    #: Segment name -> the message class activation posts. The same classes
    #: the chip widgets used to post, so screen handlers are untouched.
    SEGMENT_MESSAGES: dict[str, Callable[[], Message]] = {
        "estop-clear": ConsoleEmergencyStopChip.ClearRequested,
        "held-slots": ConsoleHeldSlotsChip.OpenRequested,
        "temporary": ConsoleTemporaryChip.SaveRequested,
        "run": ConsoleRunChip.OpenRequested,
        "provider": ConsoleModelChip.OpenRequested,
        "model": ConsoleModelChip.OpenRequested,
        "system-prompt": ConsoleSystemPromptChip.OpenRequested,
        "assistant": ConsoleAssistantChip.OpenRequested,
        "sources": ConsoleSourcesChip.OpenRequested,
        "tools": ConsoleToolsChip.OpenRequested,
        "approvals": ConsoleApprovalsChip.ReviewRequested,
        "scope": ConsoleScopeChip.OpenRequested,
        "cost": ConsoleCostChip.ConsoleCostChipPressed,
        "library": ConsoleLibraryChip.OpenRequested,
        "flags-overflow": ConsoleFlagsOverflowChip.OpenRequested,
        "voice-hands-free": ConsoleVoiceFlagChip.OpenRequested,
        "voice-auto-speak": ConsoleVoiceFlagChip.OpenRequested,
    }

    def __init__(self, segments: list[StatusSegment], **kwargs: Any) -> None:
        super().__init__(markup=True, **kwargs)
        self._segments = list(segments)
        #: The cursored segment's NAME, not its index: segments appear and
        #: disappear between syncs (a run ends, tools hide at zero), and an
        #: index cursor would silently jump onto a different segment -- or
        #: index past the visible list and crash the render pass.
        self._cursor_name: str | None = None
        self._rendered_markup: str | None = None
        #: Cell width of the rendered line; ``None`` until the first render.
        self._rendered_width: int | None = None
        # Column spans of the VISIBLE segments in the plain line
        # ``(name, start, end)`` -- click/activation target metadata, and
        # the seam tests use to click individual segments.
        self.segment_spans: list[tuple[str, int, int]] = []

    # -- state ---------------------------------------------------------

    def set_segments(self, segments: list[StatusSegment]) -> None:
        """Replace segment state; re-render only if the composed line changed.

        A cursor on a segment that just vanished resets (there is nothing
        sensible to highlight); a cursor on a segment that only moved
        keeps its position by name.
        """
        self._segments = list(segments)
        if self._cursor_name is not None and not any(
            s.name == self._cursor_name for s in self.visible_segments
        ):
            self._cursor_name = None
        self._rerender()

    @property
    def visible_segments(self) -> list[StatusSegment]:
        """The segments currently on the line, in render order."""
        return [s for s in self._segments if s.visible and s.label]

    def _plain_label(self, segment: StatusSegment) -> str:
        """The segment's on-screen text (before styling), for span tracking."""
        return segment.label

    # -- rendering -----------------------------------------------------

    def _render_line(self) -> str:
        """Compose the markup line and refresh ``segment_spans``."""
        parts: list[str] = []
        spans: list[tuple[str, int, int]] = []
        column = 0
        visible = self.visible_segments
        for segment in visible:
            if column:
                parts.append(f" {resolve_glyph('·')} ")
                column += 3
            plain = self._plain_label(segment)
            # Cell length, not len(): user-data labels (CJK/emoji names)
            # render wide, and click spans must match the RENDERED columns.
            width = cell_len(plain)
            start = column
            column += width
            spans.append((segment.name, start, start + width))
            body = rich_markup.escape(plain)
            if self._cursor_name == segment.name:
                body = f"[reverse]{body}[/reverse]"
            elif segment.dim:
                body = f"[dim]{body}[/dim]"
            elif segment.alert:
                body = f"[bold]{body}[/bold]"
            if segment.actionable and segment.name in self.SEGMENT_MESSAGES:
                # The [@click] meta exists for the HOVER LINK STYLING only;
                # its action is a no-op because dispatch goes through
                # ``_on_click``'s span table (keeping the real action here
                # double-posted wherever the meta broker does resolve).
                body = f"[@click=\"segment_styled('{segment.name}')\"]{body}[/]"
            parts.append(body)
        self.segment_spans = spans
        return "".join(parts)

    def _rerender(self) -> None:
        """Recompose and update the widget when the line actually changed."""
        previous_width = self._rendered_width
        line = self._render_line()
        if line == self._rendered_markup:
            return
        self._rendered_markup = line
        # The line's width IS the strip's scroll range, so a changed width
        # needs a layout pass. A same-width change (a cost tick, a cursor
        # move, an equal-length run copy) repaints in place: during a run it
        # used to request a whole-screen reflow per tick (TASK-33620.15.7).
        width = self.segment_spans[-1][2] if self.segment_spans else 0
        if "\n" in line:
            width = None  # Not one line: its height may change too.
        self._rendered_width = width
        self.update(line, layout=width is None or width != previous_width)

    # -- keyboard ------------------------------------------------------

    def _cursor_names(self) -> list[str]:
        return [segment.name for segment in self.visible_segments]

    @property
    def _cursor(self) -> int:
        """Index of the cursored segment in the visible list (-1 = none)."""
        names = self._cursor_names()
        return names.index(self._cursor_name) if self._cursor_name in names else -1

    def _move_cursor(self, target: int) -> None:
        names = self._cursor_names()
        if not names:
            self._cursor_name = None
            self._rerender()
            return
        clamped = max(0, min(target, len(names) - 1))
        name = names[clamped]
        if name == self._cursor_name:
            return
        self._cursor_name = name
        self._rerender()
        self.scroll_visible(animate=False)
        self._notify_arrows()

    def on_focus(self) -> None:
        """Entering the strip parks the cursor on the first visible segment."""
        if self._cursor_name is None:
            self._move_cursor(0)

    def action_cursor_left(self) -> None:
        """Move the segment cursor one segment left."""
        self._move_cursor(max(0, self._cursor - 1))

    def action_cursor_right(self) -> None:
        """Move the segment cursor one segment right."""
        self._move_cursor(self._cursor + 1)

    def action_cursor_home(self) -> None:
        """Move the segment cursor to the first visible segment."""
        self._move_cursor(0)

    def action_cursor_end(self) -> None:
        """Move the segment cursor to the last visible segment."""
        self._move_cursor(len(self._cursor_names()) - 1)

    def action_viewport_right(self) -> None:
        """Page the strip viewport right without moving the cursor."""
        scroller = self._scroll_container()
        if scroller is not None and scroller.max_scroll_x > 0:
            scroller.scroll_relative(
                x=self.PAGE_COLUMNS, animate=False
            )
            self._notify_arrows()

    def action_viewport_left(self) -> None:
        """Page the strip viewport left without moving the cursor."""
        scroller = self._scroll_container()
        if scroller is not None and scroller.max_scroll_x > 0:
            scroller.scroll_relative(
                x=-self.PAGE_COLUMNS, animate=False
            )
            self._notify_arrows()

    def action_activate_segment(self) -> None:
        """Activate the cursored segment (keyboard parity with the old chips)."""
        if self._cursor_name is not None:
            self._post_for(self._cursor_name)

    # -- activation ----------------------------------------------------

    #: Columns a single wheel tick scrolls the strip's viewport.
    WHEEL_COLUMNS = 8
    #: Columns a click of the ◀ ▶ arrows (or a Shift+arrow press) pages the
    #: strip's viewport.
    PAGE_COLUMNS = 32

    def _scroll_container(self) -> HorizontalScroll | None:
        """The nearest scrolling ancestor (the strip's viewport shell)."""
        ancestor = self.parent
        while ancestor is not None and not isinstance(ancestor, HorizontalScroll):
            ancestor = ancestor.parent
        return ancestor

    def _notify_arrows(self) -> None:
        """Let the strip re-dim its ◀ ▶ arrows after this widget scrolled."""
        ancestor = self.parent
        while ancestor is not None and not isinstance(ancestor, ConsoleStatusChips):
            ancestor = ancestor.parent
        if ancestor is not None:
            ancestor._update_arrow_state()

    def _on_resize(self, event: events.Resize) -> None:
        """Arrows re-evaluate after layout: scroll ranges only exist once
        both the line and its viewport have their real sizes, so the check
        runs one refresh cycle after this resize lands."""
        self.call_after_refresh(self._notify_arrows)

    def _wheel_scroll(self, event: events.MouseScrollDown | events.MouseScrollUp) -> None:
        """Translate a plain vertical wheel tick into horizontal scrolling.

        The strip's viewport only ever scrolls horizontally, so the
        up/down wheel (which a ``HorizontalScroll`` ignores) is remapped:
        down scrolls right, up scrolls left. A tick is a few columns --
        the line is text, not a grid, and the segment cursor (or a
        shift+wheel) remains the precise instruments. When there is
        nothing to scroll the event is left to bubble untouched.
        """
        scroller = self._scroll_container()
        if scroller is None or scroller.max_scroll_x <= 0:
            return
        event.stop()
        columns = self.WHEEL_COLUMNS * max(1, int(round(abs(event.delta_y))))
        if isinstance(event, events.MouseScrollDown):
            scroller.scroll_relative(x=columns, animate=False)
        else:
            scroller.scroll_relative(x=-columns, animate=False)
        self._notify_arrows()

    def _on_mouse_scroll_down(self, event: events.MouseScrollDown) -> None:
        self._wheel_scroll(event)

    def _on_mouse_scroll_up(self, event: events.MouseScrollUp) -> None:
        self._wheel_scroll(event)

    async def _on_click(self, event: events.Click) -> None:
        """Route a click to the segment under the pointer.

        Dispatch goes through OUR span table, not Textual's ``@click`` meta
        broker: the markup stays in the line for the hover link styling, but
        meta dispatch proved unreliable here (the focus-driven cursor
        re-render between mousedown and click can swap the content the
        click's style snapshot pointed at). The span table is authoritative
        -- this widget composed the line.

        ``event.x`` is widget-relative; the spans are line columns and the
        line starts at the widget's left edge, so they align directly.
        """
        event.stop()
        for name, start, end in self.segment_spans:
            if start <= event.x < end:
                self._post_for(name)
                return

    def action_open_segment(self, name: str) -> None:
        """The historical content-action entry point: post the segment's message."""
        self._post_for(name)

    def action_segment_styled(self, name: str) -> None:
        """No-op target of the line's ``[@click]`` meta (hover styling only).

        Dispatch is ``_on_click``'s span table; a real action here double-
        posted wherever Textual's meta broker also resolved the click.
        """

    def _post_for(self, name: str) -> None:
        message_factory = self.SEGMENT_MESSAGES.get(name)
        if message_factory is None:
            return
        self.post_message(message_factory())


class ConsoleStatusChips(Horizontal):
    """Full-width status strip: one clickable text line of Console readiness
    segments (provider/model/assistant/RAG/source/tool/approval plus the
    retrieval-scope, run, rate and cost segments).

    TASK-2154.5 (LY-03): the expanded presentation's inner strip scrolls
    horizontally when the line outgrows the viewport instead of silently
    clipping it -- keyboard reachability comes from the text widget's own
    segment cursor plus focus auto-scroll, mouse from Shift+wheel /
    trackpad swipe; the scrollbar itself is hidden (single-row strip,
    tab-strip precedent).

    Exposes ``sync_state`` so ``ChatScreen`` can refresh the segment labels
    and emphasis after provider/model/source/tool/approval state changes.
    The ``sync_*`` method set and the chip message namespaces are the
    strip's public contract and are preserved from the chip-widget era.
    """

    #: Generic per-segment detail no longer exists on one text widget (T1):
    #: the tooltip teaches interaction, and detail lives in the destinations.
    _LINE_TOOLTIP = (
        "Click a segment to open it · arrows move · Enter opens ·"
        " Shift+arrows scroll."
    )

    def __init__(
        self,
        state: ConsoleControlState,
        *,
        scope_state: ConsoleRetrievalScopeState | None = None,
        ephemeral: bool = False,
        temporary_capture_on: bool = False,
        cost_state: ConsoleCostState | None = None,
        run_copy: str = "",
        next_send_estimate: str = "",
        consequence: str = "",
        focus_mode: bool = False,
        pending_hooks: int = 0,
        model_warning: bool = False,
        auto_speak_enabled: bool = False,
        auto_speak_paused: bool = False,
        hands_free_active: bool = False,
        hands_free_starting: bool = False,
        **kwargs: Any,
    ) -> None:
        """Initialize the strip.

        Args:
            state: Display-state snapshot for the readiness segments.
            scope_state: Display-state snapshot for the "Scope" segment
                (task-10). ``None`` renders as unscoped (hidden).
            ephemeral: Whether the active session is temporary at
                construction time (final-review F1) -- the Temporary segment
                renders on the first frame rather than waiting for a
                post-mount ``sync_temporary_chip`` call.
            temporary_capture_on: Whether that temporary chat's next send
                is captured (TASK-37840), for the same first frame.
            cost_state: Display-state snapshot for the cost segment (task-4,
                PR3 cost ticker) -- same F1 precedent. ``None`` renders
                hidden (non-Console-native contexts have no cost to show).
            run_copy: Active-run copy for the run segment (TASK-2154.18,
                FB-08) -- same F1 precedent. ``""`` renders hidden.
            next_send_estimate: Compact next-send estimate for Slot 3 (``F-10``).
            consequence: Composer inline consequence copy when idle.
            focus_mode: Whether Focus mode (`ADR-071`) is active.
            pending_hooks: Pending hook count shown pinned in Focus mode.
            model_warning: Whether generation/settings save-retry marker applies.
            **kwargs: Additional Textual widget arguments (id/classes).
        """
        classes = kwargs.pop("classes", "")
        # Reuse the existing chip-row class so its CSS continues to apply.
        super().__init__(
            classes=f"console-control-chip-row console-status-chips {classes}".strip(),
            **kwargs,
        )
        self.state = state
        self.scope_state = scope_state
        self.ephemeral = ephemeral
        self.temporary_capture_on = temporary_capture_on
        self._cost_state = cost_state
        self._run_chip_state: tuple[bool, str] = (bool(run_copy), run_copy)
        # TASK-35100: settled-only badge, hidden at mount (nothing has
        # settled yet); the live rate rides the run segment instead.
        self._rate_chip_state: tuple[bool, str, str] = (False, "", "")
        self._config_unreadable = False  # TASK-39145
        self._held_slots = 0  # TASK-41307
        self._next_send_estimate = str(next_send_estimate or "")
        self._consequence = str(consequence or "")
        self._focus_mode = bool(focus_mode)
        self._pending_hooks = max(0, int(pending_hooks or 0))
        self._model_warning = bool(model_warning)
        self._voice_flags: tuple[bool, bool, bool, bool] = (
            bool(auto_speak_enabled),
            bool(auto_speak_enabled and auto_speak_paused),
            bool(hands_free_active),
            bool(hands_free_active and hands_free_starting),
        )
        self._folded_flags: tuple[StatusSegment, ...] = ()
        self._last_measured_width = 0
        # ◀ ▶ mount-layout race budget (see _apply_arrow_state).
        self._arrow_retries = self.ARROW_RETRY_LIMIT
        self.remove_class(*(name for name in self.classes if name.startswith("h-")))
        self.set_styles(height=None)
        self.add_class("h-1")
        self.styles.min_height = 1
        self.styles.max_height = 1

    # -- segment state -> ConsoleStatusText -----------------------------

    def _status_text(self) -> ConsoleStatusText:
        """The one-line text widget (only child of the scroll shell)."""
        return self.query_one("#console-status-text", ConsoleStatusText)

    # -- public read seam (tests, inspector-style consumers) -------------

    def rendered_plain_text(self) -> str:
        """Return the plain text currently rendered by ``#console-status-text``."""
        try:
            line = self._status_text()
        except NoMatches:
            return ""
        renderable = line.renderable
        return (
            renderable.plain if hasattr(renderable, "plain") else str(line.render())
        )

    @property
    def max_scroll_x(self) -> int:
        """Return horizontal overflow scroll range (``0`` when zero-overflow holds)."""
        scroller = self._scroll_scroller()
        return int(scroller.max_scroll_x) if scroller is not None else 0

    @property
    def folded_flags(self) -> tuple[StatusSegment, ...]:
        """Slot 4 non-default flags currently folded inside ``+N ▾``."""
        return self._folded_flags

    def _usable_width(self) -> int:
        """Measure strip width monotonically (independent of arrow display state)."""
        width = int(getattr(self.content_region, "width", 0) or 0)
        if width <= 0:
            width = int(getattr(self.size, "width", 0) or 0)
        if width <= 0:
            try:
                width = int(self.screen.size.width or 0)
            except Exception:
                width = 0
        return width if width > 0 else 120

    def _sync_to_viewport_width(self) -> None:
        measured = self._usable_width()
        if measured != self._last_measured_width:
            self._last_measured_width = measured
            self._refresh_text()

    def segment_text(self, name: str) -> str:
        """The rendered text of one segment, or ``""`` when absent.

        Column-accurate: reads back the plain text between the segment's
        span boundaries in the composed line, so wide-character labels
        report what is actually on screen.
        """
        line = self._status_text()
        renderable = line.renderable
        plain = (
            renderable.plain if hasattr(renderable, "plain") else str(line.render())
        )
        for segment_name, start, end in line.segment_spans:
            if segment_name == name:
                return plain[start:end]
        return ""

    def segment_visible(self, name: str) -> bool:
        """Whether one segment is currently on the line."""
        line = self._status_text()
        return any(
            segment_name == name
            for segment_name, _start, _end in line.segment_spans
        )

    def _run_segment(self) -> StatusSegment:
        label, _tooltip, hidden = self._run_chip_render(*self._run_chip_state)
        return StatusSegment(
            name="run", label=label, visible=not hidden, actionable=True
        )

    def _rate_segment(self) -> StatusSegment:
        label, _tooltip, hidden = self._rate_chip_render(*self._rate_chip_state)
        # Display-only by design: activation belongs to the run segment
        # (Inspector) and the cost segment (breakdown modal).
        return StatusSegment(
            name="rate",
            label=label,
            visible=bool(label) and not hidden,
            actionable=False,
        )

    def _cost_segment(self) -> StatusSegment:
        label, _tooltip, hidden, alert, cold = self._cost_chip_render(
            self._cost_state
        )
        if self._cost_state is not None:
            label = (
                self._cost_state.compact_label
                if self.screen.size.width < 120
                else self._cost_state.label
            )
        return StatusSegment(
            name="cost",
            label=label,
            visible=not hidden,
            actionable=True,
            # Line emphasis is two-valued (alert vs dim): the chip era's
            # third "cold" state carried an info COLOR, which a markup span
            # cannot express token-legally -- cold and normal both read dim,
            # and the state itself stays on the cost state (tooltip/modal).
            dim=bool(self._cost_state) and not alert,
            alert=alert,
        )

    def _temporary_segment(self) -> StatusSegment:
        label, _tooltip, hidden = self._temporary_chip_render(
            self.ephemeral, capture_on=self.temporary_capture_on
        )
        return StatusSegment(
            name="temporary",
            label=resolve_chrome_glyphs(label),
            visible=not hidden,
            actionable=True,
        )

    def _scope_segment(self) -> StatusSegment:
        label, _tooltip, hidden, alert = self._scope_chip_render(self.scope_state)
        return StatusSegment(
            name="scope",
            label=label,
            visible=not hidden,
            actionable=True,
            alert=alert,
        )

    def _build_segments(self) -> list[StatusSegment]:
        """Build the 4 zero-noise slots with whole-slot compaction and overflow folding."""
        from tldw_chatbook.UI.Console_Modules.status_row import (
            build_four_slot_status_segments,
        )

        measured = self._usable_width()
        self._last_measured_width = measured
        run_visible, run_copy = self._run_chip_state
        rate_visible, rate_copy, _rate_tooltip = self._rate_chip_state
        auto_speak_enabled, auto_speak_paused, hands_free_active, hands_free_starting = (
            self._voice_flags
        )
        result = build_four_slot_status_segments(
            self.state,
            usable_width=measured,
            scope_state=self.scope_state,
            ephemeral=self.ephemeral,
            temporary_capture_on=self.temporary_capture_on,
            cost_state=self._cost_state,
            next_send_estimate=self._next_send_estimate,
            run_visible=run_visible,
            run_copy=run_copy,
            consequence=self._consequence,
            rate_visible=rate_visible,
            rate_copy=rate_copy,
            config_unreadable=self._config_unreadable,
            held_slots=self._held_slots,
            focus_mode=self._focus_mode,
            pending_hooks=self._pending_hooks,
            model_warning=self._model_warning,
            auto_speak_enabled=auto_speak_enabled,
            auto_speak_paused=auto_speak_paused,
            hands_free_active=hands_free_active,
            hands_free_starting=hands_free_starting,
        )
        self._folded_flags = tuple(
            StatusSegment(
                name=slot.name,
                label=slot.label,
                visible=slot.visible,
                actionable=slot.actionable,
                dim=slot.dim,
                alert=slot.alert,
            )
            for slot in result.folded_flags
        )
        return [
            StatusSegment(
                name=slot.name,
                label=slot.label,
                visible=slot.visible,
                actionable=slot.actionable,
                dim=slot.dim,
                alert=slot.alert,
            )
            for slot in result.segments
        ]

    def _refresh_text(self) -> None:
        """Rebuild all segments from state and push them at the line."""
        try:
            text_widget = self._status_text()
        except NoMatches:
            return
        text_widget.set_segments(self._build_segments())
        self._update_arrow_state()

    # -- shell ----------------------------------------------------------

    #: Visible only while the line overflows its viewport; each click pages
    #: the line by ``ConsoleStatusText.PAGE_COLUMNS``.
    def _scroll_scroller(self) -> HorizontalScroll | None:
        try:
            return self.query_one("#console-status-chip-scroll", HorizontalScroll)
        except NoMatches:
            return None

    def _page_viewport(self, direction: int) -> None:
        """Page the line's viewport one step left (-1) or right (+1)."""
        scroller = self._scroll_scroller()
        if scroller is None or scroller.max_scroll_x <= 0:
            return
        scroller.scroll_relative(
            x=direction * ConsoleStatusText.PAGE_COLUMNS, animate=False
        )
        self._update_arrow_state()

    #: Re-apply passes allowed while the mount-layout race settles.
    ARROW_RETRY_LIMIT = 5

    def _update_arrow_state(self) -> None:
        """Request an arrow-state refresh on the next refresh cycle.

        Deferred deliberately, and scheduled on the SCROLLER's own message
        pump when one exists: every scroll path (wheel, cursor walk,
        paging, shift+arrows) applies its scroll through that pump, so a
        callback queued there runs strictly after the new position lands.
        Scheduling on the strip raced it and read zeros.
        """
        scroller = self._scroll_scroller()
        target = scroller if scroller is not None else self
        target.call_after_refresh(self._apply_arrow_state)

    def _apply_arrow_state(self) -> None:
        """Dim/disable the arrows at the line's ends; hide them when it fits."""
        try:
            left = self.query_one("#console-status-scroll-left", Button)
            right = self.query_one("#console-status-scroll-right", Button)
        except NoMatches:
            return
        scroller = self._scroll_scroller()
        if scroller is None:
            return
        measured = self._usable_width()
        if measured != self._last_measured_width:
            self._last_measured_width = measured
            text_widget = self._status_text()
            text_widget.set_segments(self._build_segments())
            if self._arrow_retries > 0:
                self._arrow_retries -= 1
                self.call_after_refresh(self._apply_arrow_state)
                return
        # Mount ordering race: the line can report scroll range 0 before its
        # first real layout even when it overflows. The line's own width is
        # the ground truth -- if it exceeds the viewport, one more deferred
        # pass will see the settled range. Bounded: each pass consumes one
        # retry, replenished only by a real segment/resize update.
        line = self._status_text()
        if (
            scroller.max_scroll_x <= 0
            and line.region.width > scroller.content_region.width
        ):
            if self._arrow_retries <= 0:
                return
            self._arrow_retries -= 1
            self.call_after_refresh(self._apply_arrow_state)
            return
        position = max(scroller.scroll_x, scroller.scroll_target_x)
        fits = scroller.max_scroll_x <= 0
        left.display = not fits
        right.display = not fits
        left.disabled = fits or position <= 0
        right.disabled = fits or position >= scroller.max_scroll_x
        self._arrow_retries = self.ARROW_RETRY_LIMIT

    @on(Button.Pressed, "#console-status-scroll-left")
    def _scroll_line_left(self, event: Button.Pressed) -> None:
        """Page the status line left (mouse affordance, TASK-35160)."""
        event.stop()
        self._page_viewport(-1)

    @on(Button.Pressed, "#console-status-scroll-right")
    def _scroll_line_right(self, event: Button.Pressed) -> None:
        """Page the status line right (mouse affordance, TASK-35160)."""
        event.stop()
        self._page_viewport(1)

    def compose(self) -> ComposeResult:
        # TASK-35160 follow-up: the Status collapsible is gone. The strip is
        # one compact text line; hiding it hid information, and the
        # collapse/expand button pair cost a tab stop, a second presentation,
        # and persisted config state for no remaining value. The scroll
        # shell composes directly, flanked by the ◀ ▶ click-to-page arrows.
        left_arrow = Button(resolve_glyph("◀"), id="console-status-scroll-left",
                            classes="console-status-arrow", compact=True)
        right_arrow = Button(resolve_glyph("▶"), id="console-status-scroll-right",
                             classes="console-status-arrow", compact=True)
        for arrow in (left_arrow, right_arrow):
            # Click-only affordances: keyboard users page with Shift+arrows
            # on the line, so the arrows add no tab stops.
            arrow.can_focus = False
            arrow.tooltip = "Scroll the status line."
            arrow.remove_class(
                *(name for name in arrow.classes if name.startswith("w-"))
            )
            arrow.set_styles(width=None)
            # Button's default line_pad would eat both content cells at
            # width 2 and crash the render (chop_cells at width 0) -- the
            # same fix the old collapse button carried.
            arrow.styles.line_pad = 0
        left_arrow.disabled = True  # the line starts at its left end
        left_arrow.display = False
        right_arrow.display = False  # arrow state settles on the first sync

        chip_scroll = HorizontalScroll(id="console-status-chip-scroll")
        # The viewport shell is NOT a tab stop -- the line owns keyboard
        # traversal (segment cursor + shift+arrows viewport paging).
        chip_scroll.can_focus = False
        chip_scroll.remove_class(
            *(name for name in chip_scroll.classes if name.startswith("h-"))
        )
        chip_scroll.set_styles(height=None)
        chip_scroll.add_class("h-1")
        chip_scroll.styles.min_height = 1
        chip_scroll.styles.max_height = 1
        chip_scroll.styles.scrollbar_size_horizontal = 0
        with chip_scroll:
            status_text = ConsoleStatusText(
                self._build_segments(),
                id="console-status-text",
                classes="console-status-text",
            )
            status_text.tooltip = self._LINE_TOOLTIP
            yield status_text
        yield left_arrow
        yield right_arrow
        self._update_arrow_state()

    # -- renders (pure, kept from the chip era; labels + hidden flags) ---

    @staticmethod
    def _run_chip_render(visible: bool, copy: str) -> tuple[str, str, bool]:
        """Pure ``(label, tooltip, hidden)`` render for the run segment.

        Args:
            visible: Whether the viewed session's run status is active
                (the screen owns the ``CONSOLE_ACTIVE_RUN_STATUSES``
                membership call; the widget stays display-only).
            copy: The run's ``visible_copy`` (e.g. "Streaming response.").
        """
        if not visible:
            return "", "", True
        text = copy.strip() or "Working."
        return (
            f"Run: {text}",
            f"Active run: {text} Open the Inspector for run details.",
            False,
        )

    def sync_run_chip(self, visible: bool, copy: str) -> None:
        """Refresh the run segment's visibility and copy (TASK-2154.18, FB-08).

        Deliberately NOT folded into ``sync_state``: run state changes on
        its own cadence (send/stop transitions and the 0.2s transcript
        poll while a run is active), independently of
        ``ConsoleControlState``. Equality-guarded so unchanged ticks are
        free.

        Args:
            visible: Whether the viewed session's run is in an active
                status. Terminal states hide the segment (their ambient
                signals live elsewhere -- see ``ConsoleRunChip``).
            copy: The run's ``visible_copy``; ignored when not visible.
        """
        next_state = (visible, copy if visible else "")
        if next_state == self._run_chip_state:
            return
        self._run_chip_state = next_state
        self._refresh_text()

    @staticmethod
    def _rate_chip_render(
        visible: bool, copy: str, tooltip: str
    ) -> tuple[str, str, bool]:
        """Pure ``(label, tooltip, hidden)`` render for the rate segment.

        TASK-35100 redesign: this segment only ever shows the SETTLED
        figure, in the slot the run segment vacates at terminal -- the
        live rate rides the run segment's copy, so the strip never gains a
        slot while streaming.

        Args:
            visible: Whether the tracker has a settled reading to show.
            copy: The compact label ("80.0 tok/s avg"), from
                ``Chat/console_token_rate.format_rate_chip_settled``.
            tooltip: The detail line (token total, measured window);
                detail lives in the destinations since TASK-35160.
        """
        if not visible:
            return "", "", True
        text = copy.strip()
        if not text:
            return "", "", True
        return (text, tooltip or f"Last response: {text}.", False)

    def sync_rate_chip(self, visible: bool, copy: str, tooltip: str = "") -> None:
        """Refresh the rate segment's visibility and label (TASK-35100).

        Pushed by the screen on its own cadence (the 0.2s transcript
        poll); the whole-line equality guard makes unchanged ticks free.

        Args:
            visible: Whether the tracker has a settled reading to show.
            copy: The compact label; ignored when not visible.
            tooltip: The detail line; carried for API compatibility, not
                rendered (per-segment tooltips ended with TASK-35160).
        """
        next_state = (
            visible,
            copy if visible else "",
            tooltip if visible else "",
        )
        if next_state == self._rate_chip_state:
            return
        self._rate_chip_state = next_state
        self._refresh_text()

    @staticmethod
    def _temporary_chip_render(
        ephemeral: bool, *, capture_on: bool = False
    ) -> tuple[str, str, bool]:
        """Pure ``(label, tooltip, hidden)`` render for the temporary segment.

        Args:
            ephemeral: Whether the active session is temporary.
            capture_on: Whether its next send is captured (TASK-37840: the
                label then reads "capture on" instead of "traces off").

        Returns:
            ``label``: segment text. ``tooltip``: hover text, which is
            where the save affordance is spelled out. ``hidden``: ``True``
            for a normal chat -- a "Saved" segment on every ordinary
            conversation would be noise, and the strip is width-bounded.
        """
        label = temporary_label(capture_on=capture_on)
        return label, TEMPORARY_TOOLTIP, not ephemeral

    def sync_temporary_chip(self, ephemeral: bool, *, capture_on: bool = False) -> bool:
        """Refresh the temporary segment from the active session's flag.

        Separate from ``sync_state`` for the same reason ``sync_scope_chip``
        is: this is pushed from the screen when the active session changes,
        not on every control-bar sync tick. TASK-37840 also pushes it after
        each full Console sync (one runs on return from a dialog), where a
        spent Next send or a Trace Privacy choice changes ``capture_on``.

        Args:
            ephemeral: Whether the active session is temporary.
            capture_on: Whether its next send is captured (TASK-37840).

        Returns:
            True when the segment changed.
        """
        if (ephemeral, capture_on) == (self.ephemeral, self.temporary_capture_on):
            return False
        self.ephemeral = ephemeral
        self.temporary_capture_on = capture_on
        self._refresh_text()
        return True

    @staticmethod
    def _scope_chip_render(
        state: ConsoleRetrievalScopeState | None,
    ) -> tuple[str, str, bool, bool]:
        """Pure ``(label, tooltip, hidden, alert)`` render for the scope segment.

        ``item_count`` is always the EFFECTIVE (post-intersection) count
        (task-13). The tooltip spells the active scope levels out in words
        (TASK-2154.12/TX-03): a single active level reads as "Only
        searching: conversation scope (N items)"; both active levels read
        as the full breakdown with the shared count named in words.

        Args:
            state: Display-state snapshot, or ``None`` (renders unscoped).

        Returns:
            ``label``: segment text. ``tooltip``: detail text (the EMPTY
            branch folds the plain-language cause in; carried for API
            compatibility, not rendered since TASK-35160). ``hidden``:
            ``True`` when unscoped (hidden rather than shown as
            "everything", matching the brief). ``alert``: ``True`` only
            for EMPTY.
        """
        if state is None or (not state.is_scoped and not state.is_empty):
            return SCOPE_ROW_UNSCOPED_LABEL, "", True, False
        if state.is_empty:
            return (
                "Scope: no sources",
                scope_empty_notice(state.cause or SCOPE_REASON_EMPTY),
                False,
                True,
            )
        label = f"Scope: {state.item_count}"
        if state.conv_item_count is not None and state.ws_item_count is not None:
            tooltip = (
                f"Only searching: conversation scope "
                f"({state.conv_item_count} {_items_word(state.conv_item_count)}) "
                f"and workspace scope "
                f"({state.ws_item_count} {_items_word(state.ws_item_count)}) — "
                f"{state.item_count} in both."
            )
        elif state.ws_item_count is not None:
            tooltip = (
                f"Only searching: workspace scope "
                f"({state.ws_item_count} {_items_word(state.ws_item_count)})."
            )
        else:
            tooltip = (
                f"Only searching: conversation scope "
                f"({state.item_count} {_items_word(state.item_count)})."
            )
        return label, tooltip, False, False

    def sync_scope_chip(self, scope_state: ConsoleRetrievalScopeState | None) -> None:
        """Refresh the "Scope" segment from a new snapshot (task-10).

        Deliberately NOT folded into ``sync_state``: pushed directly from
        ``ChatScreen._sync_console_retrieval_scope_row`` with the exact
        same ``ConsoleRetrievalScopeState`` instance passed to the
        Inspector row's own ``sync_state`` in the same call -- one state,
        two renderers, computed once.

        Args:
            scope_state: Updated display-state snapshot to render.
        """
        if scope_state == self.scope_state:
            return
        self.scope_state = scope_state
        self._refresh_text()

    @staticmethod
    def _cost_chip_render(
        state: ConsoleCostState | None,
    ) -> tuple[str, str, bool, bool, bool]:
        """Pure ``(label, tooltip, hidden, alert, cold)`` render for the cost segment.

        Args:
            state: Display-state snapshot, or ``None`` (hides the segment --
                non-Console-native contexts have no cost to show).

        Returns:
            ``label``: segment text (the full ``state.label``; the
            width-aware compact form applies under 120 columns).
            ``tooltip``: hover text
            (carried for API compatibility, not rendered since TASK-35160
            -- the breakdown modal carries the provenance). ``hidden``:
            ``True`` when ``state`` is ``None``. ``alert``/``cold``:
            ``state.alert``/``state.cold``.
        """
        if state is None:
            return "", "", True, False, False
        return state.label, state.tooltip, False, state.alert, state.cold

    def sync_cost_state(self, state: ConsoleCostState | None) -> None:
        """Refresh the cost segment from a new cost-state snapshot (task-4).

        Deliberately NOT folded into ``sync_state`` below, for the same
        reason ``sync_scope_chip`` isn't: cost state is computed and
        pushed on its own cadence (the general control-bar sync tick, but
        independently of whether ``ConsoleControlState`` itself changed),
        so it owns its own equality guard.

        Args:
            state: Updated cost snapshot, or ``None`` to hide the segment.
        """
        if state == self._cost_state:
            return
        self._cost_state = state
        self._refresh_text()

    def on_mount(self) -> None:
        """Re-evaluate 4-slot fit once initial rail/center geometry settles."""
        self.call_after_refresh(self._sync_to_viewport_width)

    def on_resize(self, _event: events.Resize) -> None:
        """Rebuild 4-slot segments against the updated strip width."""
        self._last_measured_width = self._usable_width()
        self._refresh_text()

    def sync_focus_mode(self, focus_mode: bool, *, pending_hooks: int = 0) -> None:
        """Sync Focus mode state (pins Library and Hooks: N per ADR-071)."""
        next_focus = bool(focus_mode)
        next_hooks = max(0, int(pending_hooks or 0))
        if (next_focus, next_hooks) == (self._focus_mode, self._pending_hooks):
            return
        self._focus_mode = next_focus
        self._pending_hooks = next_hooks
        self._refresh_text()

    def sync_voice_flags(
        self,
        *,
        auto_speak_enabled: bool = False,
        auto_speak_paused: bool = False,
        hands_free_active: bool = False,
        hands_free_starting: bool = False,
    ) -> None:
        """Sync non-default voice status flags from composer voice state."""
        next_voice = (
            bool(auto_speak_enabled),
            bool(auto_speak_enabled and auto_speak_paused),
            bool(hands_free_active),
            bool(hands_free_active and hands_free_starting),
        )
        if next_voice == self._voice_flags:
            return
        self._voice_flags = next_voice
        self._refresh_text()

    def sync_consequence(self, text: str) -> None:
        """Sync composer inline consequence text shown in Slot 1 when idle."""
        normalized = str(text or "")
        if normalized == self._consequence:
            return
        self._consequence = normalized
        self._refresh_text()

    def sync_next_send_estimate(self, label: str) -> None:
        """Sync keyboard-accessible Slot 3 next-send estimate (F-10)."""
        normalized = str(label or "")
        if normalized == self._next_send_estimate:
            return
        self._next_send_estimate = normalized
        self._refresh_text()

    def sync_model_warning(self, warning: bool) -> None:
        """Sync ADR-095 persistence-failure warning marker on Slot 2."""
        next_warning = bool(warning)
        if next_warning == self._model_warning:
            return
        self._model_warning = next_warning
        self._refresh_text()

    def sync_config_unreadable(self, shown: bool) -> None:
        """Show or clear the unreadable-config notice segment (TASK-39145)."""
        if shown == self._config_unreadable:
            return
        self._config_unreadable = shown
        self._refresh_text()

    def sync_held_slots(self, count: int) -> None:
        """Show how many tool slots unproven cleanups hold (TASK-41307)."""
        if count == self._held_slots:
            return
        self._held_slots = count
        self._refresh_text()

    def sync_state(self, state: ConsoleControlState) -> None:
        """Refresh segment labels and emphasis from a new snapshot."""
        if state == self.state:
            return
        self.state = state
        self._refresh_text()

    @on(ConsoleApprovalsChip.ReviewRequested)
    def on_approval_review_requested(
        self, event: ConsoleApprovalsChip.ReviewRequested
    ) -> None:
        """Focus the pending approval card in the transcript.

        Falls back to a notification when no approval is pending so the
        keyboard-only path never dead-ends silently.
        """
        event.stop()
        self._focus_pending_approval_card()

    def _focus_pending_approval_card(self) -> None:
        """Scroll the displayed approval card into view and focus its action."""
        try:
            cards = list(self.screen.query("#chat-approval-card"))
        except Exception:
            cards = []
        card = next(
            (
                candidate
                for candidate in cards
                if isinstance(candidate, ChatApprovalCard) and candidate.display
            ),
            None,
        )
        if card is None:
            self.app.notify(CONSOLE_INSPECTOR_NO_APPROVAL_REASON, severity="warning")
            return
        try:
            card.scroll_visible(animate=False)
        except Exception:
            pass
        # `set_batch` (the card's sole production entry point, task-914) is
        # the only body it ever renders, so a displayed card's action is
        # always its "Submit" button.
        try:
            card.focus_first_decision()
        except NoMatches:
            pass
