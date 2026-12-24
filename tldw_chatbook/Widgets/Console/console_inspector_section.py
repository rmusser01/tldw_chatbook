"""Reusable Inspector-style section: header + rows + optional "View all" tail.

Supervisor fleet PR 2b, Task 3 (spec `Docs/superpowers/specs/2026-08-08-
supervisor-agent-fleet-design.md` section 7): the Console rail is evolving
toward a Claude-Code-desktop-style Inspector -- stacked sections sharing one
grammar: a header (title + optional collapse chevron + optional right-
aligned summary), a body of rows, and an optional "View all" tail. This
module ships that grammar once. The Agents section (Task 4) is the first
consumer; Changes/Sources/Workspace sections are filed follow-ups against
the same classes -- **this module carries no Agents-specific vocabulary**.

The caller supplies rows as a sequence of ``InspectorSectionRow`` value
objects, bundled with the header summary into one atomic
``ConsoleInspectorSectionState`` passed to ``sync_state``; the component
owns layout, DOM ids, and the update discipline -- never the data. A single
state object, not independent kwargs, is deliberate (task-3 review round
1): an earlier ``sync_state(*, rows=(), summary="")`` treated an omitted
argument as "clear this", so the natural "just refresh the rows" call
silently wiped an unrelated summary that was never meant to change. One
state value object makes "what is the section's state" one thing, not two
that can drift -- the same discipline ``ConsoleRunInspector`` already uses
for its own ``ConsoleInspectorState``.

Update discipline follows ``ConsoleRunInspector``
(`console_run_inspector.py:152-179`): a structural key (row identity +
summary presence) decides whether a state change can be patched into the
already-mounted row/summary Statics in place, or whether it must fall back
to a wholesale ``refresh(recompose=True)``. Unlike
``ConsoleWorkspaceContextTray`` (`console_workspace_context.py:537-567`,
which deliberately reverted an equality guard because skipping recompose
broke click targeting on its rows), the in-place path here is safe for
click targeting: each mounted row widget carries its own ``row_id`` as a
plain Python attribute (mirroring ``home_rail.py``'s ``button.row_id``
stamp), and the structural key guarantees the same ``row_id`` stays bound
to the same row *widget instance* across an in-place patch -- only the
row's own text/status Statics are mutated, never the widget carrying the
click identity. ``Tests/UI/test_console_inspector_section.py`` proves this
with a test that clicks a row, patches it in place, and clicks it again.
"""

from __future__ import annotations

import asyncio
from collections.abc import Callable
from typing import Any, Sequence

from tldw_chatbook.Utils.input_validation import escape_markup as escape
from textual import events
from textual.app import ComposeResult
from textual.binding import Binding
from textual.containers import Horizontal, Vertical
from textual.css.query import NoMatches, QueryError
from textual.message import Message
from textual.widget import Widget
from textual.widgets import Button, Static

from tldw_chatbook.Chat.console_inspector_state import (
    ROW_INDENT_COLUMNS,
    SECTION_TOGGLE_WIDTH,
    ConsoleInspectorSectionState,
    InspectorSectionRow,
    row_fits_one_line,
)
from tldw_chatbook.Widgets.destination_rail import GLYPH_COLLAPSED, GLYPH_EXPANDED
from tldw_chatbook.Widgets.glyph_fallback import resolve_glyph, resolve_glyph_text
from tldw_chatbook.Widgets.recompose_capture_guard import RecomposeCaptureGuard


#: TASK-31664 AC#3: label the "view all" tail button flips to while a
#: caller-driven refresh is in flight. Pressing "Refresh" could go ~12
#: measured seconds with zero visible change when the landed data matched
#: what was already painted -- ``sync_state``'s own equality guard treats
#: that landing as a no-op BY DESIGN (it only patches on a content change),
#: so this acknowledgment has to live outside it. See ``set_view_all_busy``.
VIEW_ALL_BUSY_LABEL = "Refreshing…"

#: What ``ChatScreen._sync_console_rail_descendant_visibility`` stamps on each
#: descendant of a collapsed Console rail: the display it had before the
#: collapse. The rail's opening restores that display and removes the mark.
CONSOLE_RAIL_PRIOR_DISPLAY = "_console_rail_prior_display"
#: What the same cascade sets on the rail itself while it is collapsed
#: (TASK-38946), so a widget mounted later can tell which rail hides it.
CONSOLE_RAIL_COLLAPSED = "_console_rail_collapsed"


def resolved_primary_text(row: InspectorSectionRow) -> str:
    """The row's primary line as painted in the current glyph mode.

    TASK-34675: only what the row declares as the app's goes through the
    ASCII fallback: the whole line for ``app_text`` copy, else the
    ``leading_marker``/``trailing_marker`` ends. The text between those ends
    is caller text -- a branch, file, check, task or agent name -- and keeps
    every character, including a "✓" or "▸" of its own. Identity while ASCII
    mode is off.

    Args:
        row: The row whose ``primary_text`` to resolve.

    Returns:
        ``row.primary_text`` with its declared markers resolved.
    """
    text = row.primary_text
    if row.app_text:
        return resolve_glyph_text(text)
    head, tail = len(row.leading_marker), len(row.trailing_marker)
    middle = text[head : len(text) - tail]
    return (
        resolve_glyph_text(row.leading_marker)
        + middle
        + resolve_glyph_text(row.trailing_marker)
    )


def hidden_by_console_rail(widget: Widget) -> bool:
    """Whether a collapsed Console rail is hiding ``widget`` (TASK-37000).

    Nothing such a widget does is drawn, yet each layout it requests lays out
    the whole screen. Its owner keeps its state current for readers and
    leaves the DOM work that needs a layout to the rail's opening, which lays
    the rail out anyway.

    TASK-38946: the cascade marks only the widgets present when it runs. A
    widget mounted into the rail afterwards is marked here, on its first ask,
    with the display it has, so the rail's opening restores it and runs its
    held rebuild like any other.

    Args:
        widget: A widget that may sit inside a Console rail.

    Returns:
        True while the rail's collapse cascade holds the widget's display.
    """
    if getattr(widget, CONSOLE_RAIL_PRIOR_DISPLAY, None) is not None:
        return True
    node = widget.parent
    while node is not None:
        if getattr(node, CONSOLE_RAIL_COLLAPSED, False):
            setattr(widget, CONSOLE_RAIL_PRIOR_DISPLAY, bool(widget.display))
            return True
        node = node.parent
    return False


def set_display_under_console_rail(widget: Widget, visible: bool) -> None:
    """Show or hide ``widget``, deferring to a collapsed rail's cascade.

    Inside a collapsed rail a direct write showed the widget in a rail nobody
    sees, laid out the whole screen, and was then undone: the opening restores
    the display recorded at the collapse (TASK-37000: a first send's Agents
    section showed in a rail open throughout and not in one opened after).
    There the preference goes to the cascade's record instead.

    Args:
        widget: The widget to show or hide.
        visible: Whether it should be displayed.
    """
    if hidden_by_console_rail(widget):
        setattr(widget, CONSOLE_RAIL_PRIOR_DISPLAY, bool(visible))
        return
    widget.styles.display = "block" if visible else "none"


def hold_paints(app: Any) -> Callable[[], None]:
    """Hold the app's paints until the returned release runs (TASK-38650).

    A rebuild queued as a Console surface opens can lose to a screen tick
    already woken in the same loop pass (``Timer.pause()`` cannot stop it),
    which paints the rows held while hidden. The release ends the hold once,
    however often it runs. asyncio's ``call_later`` also ends it after 1 s,
    because a pump that drops its callbacks after an error never runs the
    release, and a Textual one-shot timer can skip its only tick.
    ponytail: worst case a 1 s pause in painting, never a freeze.

    Args:
        app: The running Textual app.

    Returns:
        The end-once release.
    """
    loop = asyncio.get_running_loop()  # Raises before the batch opens.
    app._begin_batch()
    ended = False

    def release() -> None:
        nonlocal ended
        if not ended:
            ended = True
            app._end_batch()
            if not app._batch_count and getattr(app, "screen_stack", None):
                app.screen.refresh()

    loop.call_later(1.0, release)
    return release


def hold_paints_until_rebuilt(widget: Widget) -> None:
    """Hold paints until ``widget``'s pump has run the rebuild queued on it.

    ``refresh(recompose=True)`` queues the rebuild with ``call_next``; the
    release queued behind it runs right after it (TASK-38650).

    Args:
        widget: A widget whose rebuild has just been queued.
    """
    widget.call_next(hold_paints(widget.app))


class ConsoleInspectorSection(RecomposeCaptureGuard, Vertical):
    """One Inspector section: header (title + optional chevron + optional
    right-aligned summary), a body of rows, and an optional "View all" tail.

    The section owns its own collapse state (no owning screen needs to
    toggle a body's ``display`` the way ``HomeRail`` does for its section
    Verticals) -- collapsing hides the body but always keeps the header
    painted, so a collapsed section still reads as "N working, M done" on
    the summary line.

    Attributes:
        title: Section title, shown in the header and used to derive the
            chevron tooltip.
        section_id: Stable id fragment folded into every mounted child's
            DOM id and into every posted message -- must be unique among
            sibling sections mounted on the same screen.
        rows: Currently rendered rows (value objects owned by the caller).
        summary: Right-aligned header text (e.g. "3 working, 1 done").
            Empty renders no summary at all.
        collapsible: Whether the header shows a collapse/expand chevron.
            When ``False`` the section is always open and ``open``/
            ``set_open`` have no effect.
        open: Whether the body is currently visible.
        view_all_label: Label for the optional "View all" tail button.
            Empty renders no tail.
        recompose_count: Count of wholesale recomposes taken by
            ``sync_state`` -- test seam mirroring
            ``ConsoleRunInspector.recompose_count`` (Task 5 asserts this
            stays flat across a coalesced burst of non-structural updates).
    """

    class RowActivated(Message):
        """Posted when a clickable row is activated (click, Enter, Space)."""

        def __init__(self, section_id: str, row_id: str) -> None:
            self.section_id = section_id
            self.row_id = row_id
            super().__init__()

    class RowCancelRequested(Message):
        """Posted when a cancellable row's cancel gesture (Delete) fires.

        PR2b Task 5 (per-row cancel). Deliberately a SEPARATE message from
        ``RowActivated`` rather than an overload of it -- a row can be both
        clickable (drill in) and cancellable (stop it) at once, and the two
        must never be conflated into one ambiguous "activate" outcome. This
        module stays generic (see the module docstring): cancelling is a
        plausible action for rows in any future section built on this
        component, not Agents-specific vocabulary.
        """

        def __init__(self, section_id: str, row_id: str) -> None:
            self.section_id = section_id
            self.row_id = row_id
            super().__init__()

    class ViewAllRequested(Message):
        """Posted when the "View all" tail is activated."""

        def __init__(self, section_id: str) -> None:
            self.section_id = section_id
            super().__init__()

    class CollapseToggled(Message):
        """Posted after the section's own open/collapsed state changes.

        The section already applies the new state to its own DOM before
        posting this -- it exists purely so a caller can persist the
        preference (mirroring ``HomeRailPreferences``), not so the caller
        has to apply it.
        """

        def __init__(self, section_id: str, open: bool) -> None:
            self.section_id = section_id
            self.open = open
            super().__init__()

    def __init__(
        self,
        *,
        title: str,
        section_id: str,
        rows: Sequence[InspectorSectionRow] = (),
        summary: str = "",
        notice: str = "",
        collapsible: bool = True,
        open: bool = True,
        max_visible_rows: int | None = None,
        scroll_on_expand: bool = False,
        view_all_label: str = "",
        suppress_summary_when_open: bool = False,
        **kwargs: Any,
    ) -> None:
        """Create an Inspector section.

        Args:
            title: Section title shown in the header.
            section_id: Stable id fragment for this section's DOM ids and
                posted-message payloads; must be unique among sibling
                sections on the same screen.
            rows: Initial rows to render.
            summary: Initial right-aligned header summary; ``""`` renders
                no summary.
            notice: Optional wrapped text after the preview rows.
            collapsible: Whether the header shows a collapse/expand
                chevron. ``False`` forces the section permanently open.
            open: Initial open/collapsed state (ignored, forced ``True``,
                when ``collapsible`` is ``False``).
            max_visible_rows: Optional cap on mounted preview rows; full
                state and summary remain available. None mounts all rows.
            scroll_on_expand: Reveal the action (or section) after opening;
                state refreshes never change the reading position.
            view_all_label: Label for an optional "View all" tail button;
                ``""`` renders no tail.
            suppress_summary_when_open: Hide the header summary while the
                body is visible (TASK-31662, AC#3). Opt-in, and the
                default is off, because whether a summary duplicates its
                own rows is a property of the CALLER's data, not of this
                grammar: the Environment section's "branch ±counts" is
                literally its first two rows, while the fleet section's
                "2 working, 1 done" is an aggregate no row restates. The
                columns the summary gives up go back to the title, which
                is what stops "Environment" painting as "Environm…" at
                ``RAIL_CONTENT_WIDTH_MIN``.
            **kwargs: Forwarded to ``Vertical`` (e.g. ``id``, ``classes``).
        """
        super().__init__(**kwargs)
        self.title = title
        self.section_id = section_id
        self.rows: tuple[InspectorSectionRow, ...] = tuple(rows)
        self.summary = summary
        self.notice = notice
        self.max_visible_rows = max_visible_rows
        self.scroll_on_expand = scroll_on_expand
        self.collapsible = collapsible
        self.open = True if not collapsible else bool(open)
        self.view_all_label = view_all_label
        # TASK-31664 round-1 review (I1 follow-on, surfaced by that fix's
        # own test): a structural row-set change (PENDING -> the real rows,
        # or any row added/removed) recomposes the WHOLE section -- see
        # `sync_state` -- which rebuilds the tail Button from `compose()`
        # and would silently drop an in-flight "Refreshing…" back to
        # "Refresh" if that state lived only as a live widget mutation.
        # Tracked here so `compose()` can consult it on every rebuild;
        # `set_view_all_busy` updates both this and the live widget.
        self._view_all_busy = False
        self.suppress_summary_when_open = bool(suppress_summary_when_open)
        self.remove_class(*(name for name in self.classes if name.startswith("h-")))
        self.set_styles(height=None)
        self.add_class("h-auto")
        self.styles.min_height = 0
        self.add_class("console-inspector-section")
        self.recompose_count = 0
        #: A rebuild a collapsed rail is holding for its opening (TASK-37000).
        self._rail_rebuild_deferred = False

    # -- DOM id helpers -----------------------------------------------

    @property
    def _header_id(self) -> str:
        return f"console-inspector-section-{self.section_id}-header"

    @property
    def _title_id(self) -> str:
        return f"console-inspector-section-{self.section_id}-title"

    @property
    def _summary_id(self) -> str:
        return f"console-inspector-section-{self.section_id}-summary"

    @property
    def _toggle_id(self) -> str:
        return f"console-inspector-section-{self.section_id}-toggle"

    @property
    def _body_id(self) -> str:
        return f"console-inspector-section-{self.section_id}-body"

    @property
    def _notice_id(self) -> str:
        return f"console-inspector-section-{self.section_id}-notice"

    @property
    def _view_all_id(self) -> str:
        return f"console-inspector-section-{self.section_id}-view-all"

    def _row_id_attr(self, index: int) -> str:
        return f"console-inspector-section-{self.section_id}-row-{index}"

    def _row_primary_id(self, index: int) -> str:
        return f"{self._row_id_attr(index)}-primary"

    def _row_secondary_id(self, index: int) -> str:
        return f"{self._row_id_attr(index)}-secondary"

    # -- Compose --------------------------------------------------------

    def compose(self) -> ComposeResult:
        """Render the header, the row body, and the optional tail.

        Returns:
            A ``ComposeResult`` yielding the header ``Horizontal`` (title +
            optional summary + optional chevron), the body ``Vertical`` of
            row widgets, and the optional "View all" ``Button``.
        """
        header = Horizontal(
            id=self._header_id, classes="console-inspector-section-header"
        )
        header.remove_class(*(name for name in header.classes if name.startswith("h-")))
        header.set_styles(height=None)
        header.add_class("h-1")
        header.styles.min_height = 1
        with header:
            title = Static(
                self.title,
                id=self._title_id,
                classes="console-inspector-section-title",
                markup=False,
            )
            title.remove_class(
                *(name for name in title.classes if name.startswith("w-"))
            )
            title.set_styles(width=None)
            title.add_class("w-fill")
            title.styles.min_width = 0
            yield title
            if self.summary:
                summary = Static(
                    self.summary,
                    id=self._summary_id,
                    classes="console-inspector-section-summary",
                    markup=False,
                )
                # Inline, not just the CSS class: geometry must be correct
                # for any host, including a bare test harness that never
                # loads the app's CSS bundle (the CSS class carries the
                # cosmetic color/dim styling only).
                summary.remove_class(
                    *(name for name in summary.classes if name.startswith("w-"))
                )
                summary.set_styles(width=None)
                summary.add_class("w-auto")
                summary.styles.min_width = 0
                summary.remove_class(
                    *(name for name in summary.classes if name.startswith("h-"))
                )
                summary.set_styles(height=None)
                summary.add_class("h-1")
                if self._summary_is_suppressed():
                    summary.styles.display = "none"
                yield summary
            if self.collapsible:
                toggle = Button(
                    self._toggle_label(),
                    id=self._toggle_id,
                    # `console-rail-focus-carrier`: the class that KEYS the
                    # focus-edge rule (TASK-31663). It replaced a
                    # `#console-right-rail Button:focus` ancestor scope,
                    # which taxed every Button in the app -- see
                    # `Tests/Performance/test_textual_css_fastpath.py`.
                    classes=(
                        "console-inspector-section-toggle console-rail-focus-carrier"
                    ),
                    compact=True,
                )
                toggle.tooltip = self._toggle_tooltip()
                toggle.remove_class(
                    *(name for name in toggle.classes if name.startswith("w-"))
                )
                toggle.set_styles(width=None)
                toggle.add_class("w-3")
                toggle.styles.min_width = SECTION_TOGGLE_WIDTH
                toggle.styles.max_width = SECTION_TOGGLE_WIDTH
                toggle.remove_class(
                    *(name for name in toggle.classes if name.startswith("h-"))
                )
                toggle.set_styles(height=None)
                toggle.add_class("h-1")
                yield toggle

        body = Vertical(id=self._body_id, classes="console-inspector-section-body")
        body.remove_class(*(name for name in body.classes if name.startswith("h-")))
        body.set_styles(height=None)
        body.add_class("h-auto")
        body.styles.min_height = 0
        if not self.open:
            body.styles.display = "none"
        with body:
            for index, row in enumerate(self.rows[: self.max_visible_rows]):
                yield self._build_row_widget(row, index)
            if self.notice:
                notice = Static(self.notice, id=self._notice_id, markup=False)
                notice.remove_class(
                    *(name for name in notice.classes if name.startswith("h-"))
                )
                notice.set_styles(height=None)
                notice.add_class("h-auto")
                notice.styles.text_wrap = "wrap"
                yield notice

        if self.view_all_label:
            view_all = Button(
                VIEW_ALL_BUSY_LABEL if self._view_all_busy else self.view_all_label,
                id=self._view_all_id,
                classes=(
                    "console-inspector-section-view-all "
                    "console-rail-focus-carrier"  # see the toggle above
                ),
                compact=True,
            )
            # TASK-31665 AC#5: name the SCOPE. A bare "Refresh" in a rail of
            # stacked sections does not say what it refreshes, and the
            # critique found it reading as a rail-wide (or app-wide)
            # control. The section owns the tail, so the section's title is
            # the honest scope.
            view_all.tooltip = self._view_all_tooltip()
            yield view_all

    def _build_row_widget(
        self, row: InspectorSectionRow, index: int
    ) -> "ConsoleInspectorSectionRow":
        return ConsoleInspectorSectionRow(
            row,
            section_id=self.section_id,
            index=index,
            id=self._row_id_attr(index),
        )

    # -- Collapse ---------------------------------------------------------

    def _summary_is_suppressed(self) -> bool:
        """Whether the header summary should currently be hidden."""
        return self.suppress_summary_when_open and self.open

    def _toggle_label(self) -> str:
        return resolve_glyph(GLYPH_EXPANDED if self.open else GLYPH_COLLAPSED)

    def _toggle_tooltip(self) -> str:
        return f"Collapse {self.title}" if self.open else f"Expand {self.title}"

    def set_open(self, open: bool) -> None:
        """Show or hide the body without recomposing the section.

        The header and its chevron stay painted either way; the summary
        follows ``suppress_summary_when_open`` -- this is the second half
        of that pair, ``compose`` being the first, and skipping it would
        leave the summary in whatever state the section was BUILT in for
        the rest of its life.

        Posts ``CollapseToggled`` so a caller can persist the preference;
        a no-op call (``open`` already matches) posts nothing.

        Args:
            open: Whether the body should be visible.
        """
        if not self.collapsible:
            return
        if open == self.open:
            return
        self.open = open
        if self.is_mounted:
            try:
                body = self.query_one(f"#{self._body_id}", Vertical)
            except (NoMatches, QueryError):
                pass
            else:
                body.styles.display = "block" if open else "none"
            try:
                toggle = self.query_one(f"#{self._toggle_id}", Button)
            except (NoMatches, QueryError):
                pass
            else:
                toggle.label = self._toggle_label()
                toggle.tooltip = self._toggle_tooltip()
            if self.suppress_summary_when_open:
                try:
                    summary = self.query_one(f"#{self._summary_id}", Static)
                except (NoMatches, QueryError):
                    pass  # no summary text -> no Static to reveal
                else:
                    summary.styles.display = (
                        "none" if self._summary_is_suppressed() else "block"
                    )
        self.post_message(self.CollapseToggled(self.section_id, open))
        if open and self.is_mounted and self.scroll_on_expand:
            self.call_after_refresh(self._reveal_expanded_section)

    def _reveal_expanded_section(self) -> None:
        """Reveal the actionable tail inside any enclosing capped scroll area."""
        if not self.is_mounted or not self.open:
            return
        try:
            target = (
                self.query_one(f"#{self._view_all_id}") if self.view_all_label else self
            )
        except (NoMatches, QueryError):
            # Between a rebuild's remove and its mount (TASK-41058). This goes
            # through the section's own queue, so it runs after the rebuild;
            # a rebuild that failed leaves no tail to wait for.
            if self.recompose_in_flight:
                self.call_after_refresh(self._reveal_expanded_section)
            return
        target.scroll_visible(animate=False)

    def set_view_all_busy(self, busy: bool) -> None:
        """Flip the "view all" tail button to a transient acknowledgment.

        TASK-31664 AC#3. Deliberately bypasses ``sync_state``'s rows/summary
        equality guard (see ``VIEW_ALL_BUSY_LABEL``'s module comment): this
        sets the mounted ``Button.label`` directly, so it works even when
        the landed state is byte-identical to what is already painted --
        exactly the case that left Refresh looking dead.

        Round-1 review follow-on: ``busy`` is recorded on ``self`` FIRST,
        unconditionally (even with no tail, or before/without a mount) --
        not just applied to the live widget -- because a structural row-set
        change (e.g. the first real landing after PENDING) recomposes the
        WHOLE section mid-acknowledgment, which rebuilds the tail Button
        from ``compose()`` and would otherwise silently drop "Refreshing…"
        back to "Refresh" the moment anything else about the section
        changed shape. ``compose()`` consults ``self._view_all_busy`` on
        every rebuild, so the label survives.

        Args:
            busy: ``True`` shows ``VIEW_ALL_BUSY_LABEL``; ``False`` restores
                ``view_all_label``. Idempotent either way.
        """
        self._view_all_busy = busy
        if not self.view_all_label or not self.is_mounted:
            return
        try:
            button = self.query_one(f"#{self._view_all_id}", Button)
        except (NoMatches, QueryError):
            return
        button.label = VIEW_ALL_BUSY_LABEL if busy else self.view_all_label
        # Both halves (AC#5): `compose` sets the tooltip on a fresh build,
        # this sets it on a live one, and the two must agree about scope.
        button.tooltip = self._view_all_tooltip()

    def _view_all_tooltip(self) -> str:
        """Tooltip naming what the tail button's action applies to.

        TASK-31665 AC#5. The tail carries no scope in its label ("Refresh",
        "View all"), and the Inspect rail stacks several sections that each
        own one -- so the label alone leaves a user guessing whether the
        control is section-scoped or rail-scoped. Reads the busy state so
        the acknowledgment window says what is being refreshed too.

        Returns:
            ``"<label> — <section title>"``, e.g. ``"Refresh — Environment"``.
        """
        label = VIEW_ALL_BUSY_LABEL if self._view_all_busy else self.view_all_label
        return f"{label} — {self.title}"

    def on_button_pressed(self, event: Button.Pressed) -> None:
        """Route the chevron toggle and the "View all" tail button."""
        if self.collapsible and event.button.id == self._toggle_id:
            event.stop()
            self.set_open(not self.open)
        elif self.view_all_label and event.button.id == self._view_all_id:
            event.stop()
            self.post_message(self.ViewAllRequested(self.section_id))

    # -- Sync -------------------------------------------------------------

    @staticmethod
    def _structural_key(
        rows: tuple[InspectorSectionRow, ...], summary: str, notice: str = ""
    ) -> tuple:
        """Return a key identifying the mounted widget structure for a state.

        Two states with equal keys mount the same row ids, in the same
        order, each in the same LINE SHAPE, with the same summary presence
        (shown vs. hidden) -- they differ at most in row/summary text, row
        status, or row clickability, all of which are safe to patch in
        place.

        The line shape is part of the key (TASK-31662) because it decides
        the row's mounted DOM: a pair that fits shares one line inside a
        ``Horizontal``, a pair that does not is two stacked Statics.
        Patching new text into the wrong shape would either squeeze both
        halves into ``SINGLE_LINE_ROW_BUDGET`` columns or leave a row two
        lines tall to say one thing -- so a shape change recomposes.

        ``clickable`` is deliberately EXCLUDED from this key (task-3 review
        round 2 finding, LOW): ``_apply_row_update`` already re-syncs a
        row's ``clickable``/``can_focus`` attributes unconditionally on
        every patch, structural or not, so including it here bought no
        correctness and only forced an avoidable recompose on a plausible
        fleet transition (a row becoming clickable as an agent goes
        queued -> running) -- exactly the recompose churn Task 5 is
        measured on keeping flat.

        Args:
            rows: Row sequence to fingerprint.
            summary: Header summary text to fingerprint (only its presence
                matters, not its content).
            notice: Explanation text (only its presence matters).

        Returns:
            A hashable structure key.
        """
        return (
            tuple(
                (
                    row.row_id,
                    # Q4: the SAME measurement the row widget makes in
                    # `__init__` -- glyph-resolved, because that is what
                    # gets rendered. Keying on the unresolved text made
                    # this key identical in both glyph modes, so a live
                    # `appearance.ascii_glyphs` flip would patch rows in
                    # place and strand every boundary-width row in the
                    # shape the OTHER mode chose.
                    not row.wrap_secondary
                    and row_fits_one_line(
                        resolved_primary_text(row),
                        row.secondary_text,
                        indent=max(0, row.indent) * ROW_INDENT_COLUMNS,
                    ),
                    # TASK-31665 AC#3: the indent is inline padding written
                    # in `ConsoleInspectorSectionRow.__init__`, so an
                    # in-place patch never revisits it -- a row whose depth
                    # changed while its id and line shape did not would keep
                    # the OLD indent forever. Part of the key, therefore.
                    max(0, row.indent),
                    row.wrap_secondary,
                )
                for row in rows
            ),
            bool(summary),
            bool(notice),
        )

    def sync_state(self, state: ConsoleInspectorSectionState) -> None:
        """Refresh the mounted section from a new atomic state snapshot.

        ``state`` is the section's WHOLE state (rows + summary), not a
        delta -- a caller that wants to refresh only the rows still passes
        the summary it already had. This is deliberate (task-3 review
        round 1, HIGH): an earlier ``sync_state(*, rows=(), summary="")``
        kwargs shape treated an omitted argument as "clear this", so the
        natural "just refresh the rows" call silently wiped an unrelated
        summary. See ``ConsoleInspectorSectionState``'s docstring.

        When the new state is structurally compatible with the current one
        (same row ids in the same order, same summary presence), the
        mounted row/summary Statics are patched in place. Any structural
        change -- rows added/removed/reordered, or the summary
        appearing/disappearing -- recomposes the whole section (counted in
        ``recompose_count``).

        Inside a collapsed Console rail (TASK-37000) the attributes still
        update at once, an in-place patch re-writes copy without a layout, and
        a rebuild waits for the rail's opening (``rebuild_if_deferred``).

        Args:
            state: New rows + header summary, as one atomic snapshot.
        """
        rows = tuple(state.rows)
        summary = state.summary
        notice = state.notice
        if rows == self.rows and summary == self.summary and notice == self.notice:
            return
        previous_rows = self.rows
        previous_summary = self.summary
        previous_notice = self.notice
        same_structure = self._structural_key(
            rows[: self.max_visible_rows], summary, notice
        ) == self._structural_key(
            previous_rows[: self.max_visible_rows], previous_summary, previous_notice
        )
        self.rows = rows
        self.summary = summary
        self.notice = notice
        hidden = self.is_mounted and hidden_by_console_rail(self)
        if (
            self.is_mounted
            and same_structure
            and not self._rail_rebuild_deferred
            and self._apply_state_updates(
                previous_rows, previous_summary, previous_notice, layout=not hidden
            )
        ):
            return
        if hidden:
            self._rail_rebuild_deferred = True
            return
        self._rail_rebuild_deferred = False
        self.recompose_count += 1
        self.refresh(recompose=True)

    def rebuild_if_deferred(self) -> bool:
        """Run the rebuild a collapsed rail held back (TASK-37000).

        The rail's opening cascade calls this once it has shown the section
        again, so the rebuild lands with the opening's own layout.

        Returns:
            True when a rebuild was queued on this widget's message pump.
        """
        if not self._rail_rebuild_deferred:
            return False
        self._rail_rebuild_deferred = False
        if not self.is_mounted:
            return False
        self.recompose_count += 1
        self.refresh(recompose=True)
        return True

    def _apply_state_updates(
        self,
        previous_rows: tuple[InspectorSectionRow, ...],
        previous_summary: str,
        previous_notice: str,
        *,
        layout: bool = True,
    ) -> bool:
        """Patch changed summary/row Statics in place.

        Args:
            previous_rows: The row sequence that produced the mounted rows.
            previous_summary: The summary text that produced the mounted
                summary Static (or the fact it was absent).
            previous_notice: Text that produced the mounted notice.
            layout: Whether re-written copy asks for a layout; ``False``
                inside a collapsed rail, whose opening lays it out.

        Returns:
            ``True`` when every changed widget was found and patched;
            ``False`` when a target was missing (caller falls back to a
            recompose).
        """
        try:
            if self.summary and self.summary != previous_summary:
                self.query_one(f"#{self._summary_id}", Static).update(
                    self.summary, layout=layout
                )
            if self.notice and self.notice != previous_notice:
                self.query_one(f"#{self._notice_id}", Static).update(
                    self.notice, layout=layout
                )
            for index, (row, previous_row) in enumerate(
                zip(
                    self.rows[: self.max_visible_rows],
                    previous_rows[: self.max_visible_rows],
                )
            ):
                self._apply_row_update(index, row, previous_row, layout=layout)
        except (NoMatches, QueryError):
            return False
        return True

    def _apply_row_update(
        self,
        index: int,
        row: InspectorSectionRow,
        previous_row: InspectorSectionRow,
        *,
        layout: bool = True,
    ) -> None:
        """Patch one row widget in place; raises NoMatches/QueryError on a
        missing target so the caller can fall back to a recompose."""
        row_widget = self.query_one(
            f"#{self._row_id_attr(index)}", ConsoleInspectorSectionRow
        )
        # Identity is unchanged by construction (same structural key), but
        # kept authoritative rather than assumed.
        row_widget.row_id = row.row_id
        # `clickable` is NOT part of the structural key (see
        # `_structural_key`'s docstring) -- it can change on an in-place
        # patch, so it and the `can_focus` it drives are always re-synced
        # here, unconditionally, whether or not this specific call's
        # `row.clickable` differs from `previous_row.clickable`.
        row_widget.clickable = row.clickable
        row_widget.can_focus = row.clickable or row.cancellable
        # `cancellable` -- like `clickable` immediately above -- is NOT part
        # of the structural key (same reasoning: a row transitioning
        # running -> done flips it without changing row identity/order), so
        # it too is always re-synced here, unconditionally.
        row_widget.cancellable = row.cancellable
        if (
            row.primary_text, row.leading_marker, row.trailing_marker, row.app_text
        ) != (
            previous_row.primary_text,
            previous_row.leading_marker,
            previous_row.trailing_marker,
            previous_row.app_text,
        ):
            # TASK-31664 I3: resolved at this render seam, not in the
            # (pure) projection that built `row.primary_text` -- see
            # `InspectorSectionRow.primary_text`'s docstring.
            resolved_primary = resolved_primary_text(row)
            row_widget._primary_text = resolved_primary
            self.query_one(f"#{self._row_primary_id(index)}", Static).update(
                resolved_primary, layout=layout
            )
        if row.secondary_text != previous_row.secondary_text:
            row_widget._secondary_text = row.secondary_text
            secondary = self.query_one(f"#{self._row_secondary_id(index)}", Static)
            secondary.update(row.secondary_text, layout=layout)
            # Same mounted shape (the structural key guarantees it), but an
            # empty secondary is HIDDEN rather than blank -- so a row that
            # gains or loses its detail text has to gain or lose the line
            # too, or the new text renders into a `display: none` Static.
            set_display_under_console_rail(secondary, bool(row.secondary_text))
        if row.status != previous_row.status:
            if previous_row.status:
                row_widget.remove_class(
                    f"console-inspector-section-row-{previous_row.status}"
                )
            if row.status:
                row_widget.add_class(f"console-inspector-section-row-{row.status}")
        row_widget._refresh_tooltip()


class ConsoleInspectorSectionRow(Vertical):
    """One row inside a ``ConsoleInspectorSection`` body.

    Always mounts BOTH Statics -- consumers query the secondary by id
    whether or not the row has detail text -- but spends a second LINE on
    the secondary only when it needs one (TASK-31662). Three cases:

    * no ``secondary_text``: one line, the secondary Static hidden. This
      row used to render a blank second line; 25% of the Environment
      section's row-lines were exactly that.
    * a pair that fits ``SINGLE_LINE_ROW_BUDGET``: one line, primary
      ``1fr`` and secondary ``auto`` inside a ``Horizontal`` -- the same
      shape the section HEADER uses for title + summary, so the secondary
      lands flush right.
    * a pair that does not fit: the original two-line stack, uncut. The
      fleet section's rows ("glyph name · elapsed" over "task · N tok")
      live here.

    Which case a row is in is part of ``ConsoleInspectorSection``'s
    structural key, so a row that changes shape recomposes rather than
    being patched into the wrong one. ``clickable`` can still change
    across an in-place patch (re-synced unconditionally by
    ``ConsoleInspectorSection._apply_row_update``).
    """

    BINDINGS = [
        Binding("enter", "activate_row", "Activate row", show=False),
        Binding("space", "activate_row", "Activate row", show=False),
        # PR2b Task 5: Delete, not Enter/Space -- cancelling and drilling in
        # are separate gestures so a row that is both clickable and
        # cancellable never has to arbitrate which one a shared key means.
        Binding("delete", "cancel_row", "Cancel row", show=False),
    ]

    def __init__(
        self,
        row: InspectorSectionRow,
        *,
        section_id: str,
        index: int,
        **kwargs: Any,
    ) -> None:
        super().__init__(classes="console-inspector-section-row", **kwargs)
        self.section_id = section_id
        self.row_id = row.row_id
        self.clickable = row.clickable
        self.cancellable = row.cancellable
        self.can_focus = row.clickable or row.cancellable
        self._index = index
        # TASK-31664 I3: resolved here (render time), not by whatever pure
        # projection built `row.primary_text` -- see
        # `InspectorSectionRow.primary_text`'s docstring.
        self._primary_text = resolved_primary_text(row)
        self._secondary_text = row.secondary_text
        self._wrap_secondary = row.wrap_secondary
        self.indent = max(0, row.indent)
        # Q4: measure what is actually RENDERED. Every ASCII fallback is
        # WIDER than the glyph it replaces (`✓` -> `[x]`, `●` -> `[*]`:
        # 1 cell -> 3; `◉` -> `(rec)`: 1 -> 5), so measuring
        # `row.primary_text` here while rendering `self._primary_text`
        # above one-lined a boundary-width row in `appearance.ascii_glyphs`
        # and let the primary's own `text-overflow` ellipsize it at paint
        # time -- the defect AC#14's cell-measurement fix exists to
        # prevent, reached through the other seam. The fit stays a pure
        # function of the texts it is given; the RESOLUTION belongs here,
        # at the render seam, exactly as TASK-31664 I3 put it for the text.
        self._one_line = not row.wrap_secondary and row_fits_one_line(
            self._primary_text,
            self._secondary_text,
            indent=self.indent * ROW_INDENT_COLUMNS,
        )
        self.remove_class(*(name for name in self.classes if name.startswith("h-")))
        self.set_styles(height=None)
        self.add_class("h-auto")
        # Inline as well as in the CSS: a bare test harness loads neither
        # the app bundle nor the console-owned split sheet, and geometry
        # has to be right for any host (the same reason the header's
        # summary sets its own width/height inline).
        self.styles.min_height = 1
        if self.indent:
            # TASK-31665 AC#3. MARGIN, not padding: the row's `padding: 0 1`
            # lives in the console-owned sheet, which a bare harness never
            # loads, so an inline `padding` write would have had to restate
            # a value it cannot see -- and would then shift an unstyled row
            # by a different amount than a styled one. Margin is additive to
            # whatever padding the host supplies, so the indent is exactly
            # `ROW_INDENT_COLUMNS` per level in BOTH hosts. Inline because
            # the depth is per-row DATA, not a class.
            # ds-runtime: Per-row data nesting depth determines the left indent in terminal columns.
            self.set_styles(margin=(0, 0, 0, self.indent * ROW_INDENT_COLUMNS))
            # Deliberately unstyled today (round-1 review M2): the class is
            # the styling hook containment theming would need -- a guide
            # rule, a muted child colour -- and stamping it here is what
            # makes that a CSS-only change later. The INDENT itself is the
            # margin above, never this class, so no stylesheet is required
            # for the containment cue to work.
            self.add_class("console-inspector-section-row-child")
        if row.status:
            self.add_class(f"console-inspector-section-row-{row.status}")
        self._refresh_tooltip()

    def _refresh_tooltip(self) -> None:
        """Carry the row's full text in a tooltip (TASK-32335).

        The primary can ellipsize at paint time and the secondary is a
        truncated last-step summary; the untruncated pair stays recoverable
        via hover, matching the changed-files rows' convention. Markup is
        escaped because a Textual tooltip is Rich-parsed content and row
        text is user-adjacent (PR-T1 I1's lesson: untrusted text must not
        reach a markup-parsed sink raw).
        """
        parts = [self._primary_text]
        if self._secondary_text:
            parts.append(self._secondary_text)
        self.tooltip = escape("\n".join(parts))

    @property
    def _primary_id(self) -> str:
        return f"console-inspector-section-{self.section_id}-row-{self._index}-primary"

    @property
    def _secondary_id(self) -> str:
        return (
            f"console-inspector-section-{self.section_id}-row-{self._index}-secondary"
        )

    def _make_primary(self) -> Static:
        primary = Static(
            self._primary_text,
            id=self._primary_id,
            classes="console-inspector-section-row-primary",
            markup=False,
        )
        primary.remove_class(
            *(name for name in primary.classes if name.startswith("h-"))
        )
        primary.set_styles(height=None)
        primary.add_class("h-1")
        return primary

    def _make_secondary(self) -> Static:
        secondary = Static(
            self._secondary_text,
            id=self._secondary_id,
            classes="console-inspector-section-row-secondary",
            markup=False,
        )
        secondary.remove_class(
            *(name for name in secondary.classes if name.startswith("h-"))
        )
        secondary.set_styles(height=None)
        secondary.add_class("h-auto" if self._wrap_secondary else "h-1")
        if self._wrap_secondary:
            secondary.styles.text_wrap = "wrap"
        return secondary

    def compose(self) -> ComposeResult:
        """Build the row as one line or two, per the fitter's decision.

        The one-line shape mirrors the section header's own ``1fr``/``auto``
        title-summary split, which is what pins the secondary flush against
        the right edge. The two-line shape always yields the secondary --
        display-suppressed when empty rather than omitted -- because
        consumers query it by id and a missing widget is a crash, not a
        blank.

        Returns:
            The row's child widgets: a ``Horizontal`` wrapping the primary
            and secondary ``Static``s when the row fits one line, otherwise
            the primary and secondary ``Static``s as separate lines.
        """
        if self._one_line:
            line = Horizontal(classes="console-inspector-section-row-line")
            line.remove_class(*(name for name in line.classes if name.startswith("h-")))
            line.set_styles(height=None)
            line.add_class("h-1")
            line.remove_class(*(name for name in line.classes if name.startswith("w-")))
            line.set_styles(width=None)
            line.add_class("w-full")
            with line:
                primary = self._make_primary()
                # `1fr` + `auto` is the header's own title/summary split:
                # the primary takes everything the secondary does not, which
                # is what puts the secondary flush against the right edge.
                primary.remove_class(
                    *(name for name in primary.classes if name.startswith("w-"))
                )
                primary.set_styles(width=None)
                primary.add_class("w-fill")
                primary.styles.min_width = 0
                yield primary
                secondary = self._make_secondary()
                secondary.remove_class(
                    *(name for name in secondary.classes if name.startswith("w-"))
                )
                secondary.set_styles(width=None)
                secondary.add_class("w-auto")
                secondary.styles.min_width = 0
                yield secondary
            return
        yield self._make_primary()
        secondary = self._make_secondary()
        if not self._secondary_text:
            # Mounted (consumers query it by id) but costing no line.
            secondary.styles.display = "none"
        yield secondary

    def on_mouse_down(self, _event: events.MouseDown) -> None:
        """Activate before an owning rail can reflow the row under the pointer."""

        if _event.button == 1 and self.clickable:
            self.post_message(
                ConsoleInspectorSection.RowActivated(self.section_id, self.row_id)
            )

    def action_activate_row(self) -> None:
        if not self.clickable:
            return
        self.post_message(
            ConsoleInspectorSection.RowActivated(self.section_id, self.row_id)
        )

    def action_cancel_row(self) -> None:
        if not self.cancellable:
            return
        self.post_message(
            ConsoleInspectorSection.RowCancelRequested(self.section_id, self.row_id)
        )
