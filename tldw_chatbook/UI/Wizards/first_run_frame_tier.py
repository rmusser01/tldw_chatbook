"""Height tiers for the first-run wizard's frame (TASK-34100.12 slice a).

Textual CSS has no media queries, so the wizard screen carries a tier class
set from Python on mount and on every resize (the tracker's ``-compact`` and
``WideViewportTierMixin`` precedent):

* ``setup-frame-short`` below :data:`SHORT_TIER_BELOW_ROWS` rows. The 3-row
  title and 4-row tracker give way to one header row (:class:`SetupFrameHeader`),
  the nav and the Summary exits take one row each, and the outer border goes,
  so a step keeps about 19 of 24 rows at 80x24 (review finding a11y-01).
* ``setup-frame-tall`` from :data:`TALL_TIER_FROM_ROWS` rows. The panel
  sizes to the shown step up to :data:`TALL_PANEL_CAP_ROWS` rows from a top
  pinned per step (where a full 50-row panel would sit centred; lower on
  Provider), so the nav sits right under the content and nothing moves
  within a step (a11y-04; review r2 ruling B, refined by code review item
  1), and the choice lists grow.

The rules live in ``css/features/_wizards.tcss`` under the ``setup-frame-*``
prefix, which ``build_css.py`` splits into the sheet
``FirstRunSetupWizard.CSS_PATH`` loads, so none of them rides the boot parse
(ADR-097). This module also owns the wizard's minimal focus scroll (a11y-02:
Textual centres a focused widget it cannot fully see) and keeps the focused
control in view when the step viewport changes size (gap-08). Imported only
by ``FirstRunSetupWizard.py``; ``BaseWizard.py`` stays untouched.
"""

from __future__ import annotations

import math
from fractions import Fraction
from pathlib import Path
from typing import Callable, Iterable, Literal
from weakref import WeakKeyDictionary

from rich.text import Text
from textual import on
from textual.app import ComposeResult
from textual.containers import Container, Horizontal
from textual.css.scalar import Unit
from textual.events import Resize
from textual.geometry import Size
from textual.screen import Screen
from textual.widget import Widget
from textual.widgets import OptionList, Static

from tldw_chatbook.UI.Wizards import first_run_setup_state as wizard_state
from tldw_chatbook.UI.Wizards.first_run_provider_list import ProviderChoiceList

#: A terminal shorter than this many rows gets the short layout.
SHORT_TIER_BELOW_ROWS = 30
#: A terminal at least this many rows tall gets the capped panel, pinned at
#: a top row that depends on the terminal's height alone.
TALL_TIER_FROM_ROWS = 50
#: The tall tier's panel cap, outer rows. The tall-tier rule in
#: ``_wizards.tcss`` holds the same number for the frame before the panel
#: is first fitted to its step.
TALL_PANEL_CAP_ROWS = 50
#: Dev's provider-list cap (``$ds-setup-provider-list-max-height: 40vh``): the
#: tall tier's provider list is never shorter (review r2, coordinator ruling A).
PROVIDER_LIST_SHARE = Fraction(2, 5)
#: The tallest section a pick adds under the provider list: a local server's
#: address, "Check again", its "! Nothing is answering at ..." status line,
#: what local discovery looked at, and the collapsed Authentication box --
#: 24 rows with llama.cpp at 100 columns, 26 at 80, where those lines wrap
#: (re-review 2, item 2). Everything else on Provider is measured.
PROVIDER_SECTION_ROWS = 24
#: Spare rows below Provider's tallest section, for the wrapping its 24 rows
#: were not measured at (re-review 2, item 2: 80 columns needs 2 of them).
PROVIDER_SECTION_SLACK_ROWS = 3
#: The step's own rows above the list while the panel has no width yet (only
#: before its first layout): its top padding, the heading, a two-row intro
#: and the filter row (re-review 2, item 2; re-review 3, item 2).
PROVIDER_HEAD_FALLBACK_ROWS = 5
#: From 30 rows up to (not including) this many, the regular tier's Summary
#: is compact too: one-row exits without spacing rows (review r2 R2-4,
#: coordinator ruling C). 120x40 keeps its spaced exits.
SNUG_TIER_BELOW_ROWS = 40

#: The sheet ``build_css.py`` splits the ``setup-frame-*`` rules into; the
#: wizard screen's ``CSS_PATH`` (``MODAL_OWNED_SPLIT_SHEETS``).
FRAME_SHEET = str(
    Path(__file__).resolve().parents[2] / "css" / "screen_modal_setup_frame.tcss"
)

SHORT_TIER_CLASS = "setup-frame-short"
TALL_TIER_CLASS = "setup-frame-tall"
#: The regular tier's lower rows (30-39): only the Summary changes there.
SNUG_TIER_CLASS = "setup-frame-snug"

#: The wizard's helper and status lines: a focused control's reveal shows
#: those directly under it too (review r2 g09v6-r2-F5).
HELPER_LINE_CLASSES = frozenset(
    {
        "setup-probe-status",
        "setup-field-help",
        "setup-step-note",
        "setup-key-hint",
        "setup-endpoint-value",
    }
)

FrameTier = Literal["short", "regular", "tall"]


def preload_frame_sheet(screen: Screen) -> None:
    """Parse the tier sheet before the wizard is pushed, restyling nothing.

    ``push_screen`` would read it through ``App._load_screen_css``, which
    then restyles every node of every screen -- seconds on a rerun from
    Settings with a long Console transcript mounted (the Delete receipt's
    TASK-33628.5.1 measurement). Every rule in the sheet names the wizard's
    own types or ``setup-frame-*`` classes, so no mounted node can match it;
    the wizard's nodes take the rules as they mount. ``parse`` rather than
    ``reparse`` (code review item 5): a plain Textual ``Stylesheet``'s
    ``reparse`` builds a fresh stylesheet with an empty cache and re-parses
    every source (about 160 ms in a minimal test host), while ``parse``
    reuses the cache. In the app it makes no difference either way: TldwCli
    installs ``TieAwareStylesheet``, whose ``reparse`` already shares the
    parse cache (TASK-33120), and a real boot measured both at well under a
    few milliseconds with identical rules (re-review item 5).

    Args:
        screen: The wizard, while it is constructed. Built outside a running
            app (no stylesheet yet), or with a sheet that cannot be read
            here, it leaves the load to ``push_screen``.
    """
    try:
        stylesheet = screen.app.stylesheet
    except Exception:  # noqa: BLE001 - no running app: push_screen loads it
        return
    if stylesheet.has_source(FRAME_SHEET, ""):
        return
    try:
        stylesheet.read(FRAME_SHEET)
        stylesheet.parse()
    except Exception:  # noqa: BLE001 - push_screen reports it as it always did
        stylesheet.source.pop((FRAME_SHEET, ""), None)


def frame_tier(rows: int) -> FrameTier:
    """Name the height tier for a terminal ``rows`` tall.

    Args:
        rows: The screen height in rows.

    Returns:
        ``"short"`` below 30 rows, ``"tall"`` from 50, else ``"regular"``.
    """
    if rows < SHORT_TIER_BELOW_ROWS:
        return "short"
    if rows >= TALL_TIER_FROM_ROWS:
        return "tall"
    return "regular"


def apply_frame_tier(screen: Screen, rows: int) -> None:
    """Set the wizard screen's tier class for a terminal ``rows`` tall.

    A zero height (a screen not laid out yet) leaves the classes alone.
    ``set_class`` restyles only when a class actually changes, so calling
    this on every resize costs nothing between thresholds.

    Args:
        screen: The first-run wizard screen.
        rows: The screen height in rows.
    """
    if rows <= 0:
        return
    tier = frame_tier(rows)
    screen.set_class(tier == "short", SHORT_TIER_CLASS)
    screen.set_class(tier == "tall", TALL_TIER_CLASS)
    screen.set_class(
        tier == "regular" and rows < SNUG_TIER_BELOW_ROWS, SNUG_TIER_CLASS
    )
    for viewport in screen.query(SetupStepViewport).results(SetupStepViewport):
        if tier != "tall":
            viewport.release_panel()  # before the next frame, not after it
        viewport.schedule_fit()  # the cap and room follow the terminal


def tracker_line(items: Iterable[wizard_state.SetupProgressItem]) -> Text:
    """Render the tracker as one line: the step name and every '!' survive.

    Built from the same ``SetupProgressItem`` tuple and ``progress_glyph``
    as ``SetupWizardProgress``, so a change to what the items carry (the
    outcome record, TASK-34100.9) reaches both trackers unchanged. Only the
    active step shows its name; state is text (✓, !, –, the step number),
    with bold and underline as the non-colour cues.

    Args:
        items: The tracker rows for the resolved track.

    Returns:
        The line, e.g. ``✓ ! 3 Model 4 5 6``.
    """
    parts: list[Text] = []
    for index, item in enumerate(items):
        glyph = wizard_state.progress_glyph(item.state, index)
        if item.state == "active":
            parts.append(Text(f"{glyph} {item.title}", style="bold underline"))
        elif item.state == "attention":
            parts.append(Text(glyph, style="bold"))
        else:
            parts.append(Text(glyph))
    return Text(" ").join(parts)


class SetupFrameHeader(Horizontal):
    """The short tier's one header row: the wizard title, then the tracker.

    Composed in every tier and shown only in the short one (the
    ``setup-frame-header`` rules), so a resize across 30 rows never mounts
    or removes anything.
    """

    DEFAULT_CLASSES = "setup-frame-header"

    def __init__(
        self,
        title: str,
        items: tuple[wizard_state.SetupProgressItem, ...],
        **kwargs: object,
    ) -> None:
        """Build the header.

        Args:
            title: The wizard title.
            items: The tracker rows to render.
            **kwargs: Passed to ``Horizontal``.
        """
        super().__init__(**kwargs)
        self._title = title
        self.items = items

    def compose(self) -> ComposeResult:
        yield Static(self._title, classes="setup-frame-header-title", markup=False)
        yield Static(tracker_line(self.items), classes="setup-frame-header-track")

    def set_items(self, items: tuple[wizard_state.SetupProgressItem, ...]) -> None:
        """Re-render the tracker part from new items.

        Args:
            items: The tracker rows to render.
        """
        if items == self.items:
            return
        self.items = items
        for track in self.query(".setup-frame-header-track").results(Static):
            track.update(tracker_line(items))


class SetupFrameBottomRow(Horizontal):
    """One bottom row for the key hints and the small-terminal note.

    The hints are sized to their text and never truncate; the note takes
    what is left and is cut short with an ellipsis (review finding a11y-03:
    the two used to dock separately and the note covered the hints).
    """

    DEFAULT_CLASSES = "setup-frame-bottom"


def reveal_after_refresh(widget: Widget) -> None:
    """Scroll ``widget`` into view with the smallest scroll, after layout.

    Never centres (Textual's ``Screen.set_focus`` does) and never animates,
    so reduce-motion has nothing to honour. A widget already fully in view
    does not move anything, and a widget taller than its viewport shows its
    top. What has to show is the control's group: its row, and the helper
    and status lines under it (review r2 g09v6-r2-F5: at 120x40 the key
    field landed on the step's last row with its help below the fold). The
    provider list's target is its highlighted row: the list scrolls the step
    to that row whenever the highlight moves
    (``ProviderChoiceList.watch_highlighted``), so while the row shows,
    revealing the whole list would only push the step's heading away (review
    r1 g09v-1: Provider opened at 100x30 without its heading).

    A step change focuses a control in a step that was ``display: none``,
    and the refresh this waits for can land before that step has any layout
    (code review item 2: every region still ``Region(0, 0, 0, 0)``, so the
    reveal moved nothing and nothing revealed afterwards). Until the widget
    and its scroll container have a size, the reveal waits for the screen's
    next layout: ``screen_layout_refresh_signal``, which Textual publishes at
    the end of every layout refresh (re-review item 2). Not the next refresh:
    on a step change the tracker's ``recompose`` holds ``App.batch_update``
    across its awaits, and Textual runs after-refresh callbacks then without
    laying out; a 0.5 s timer poll gave up silently under a 0.7 s hold.

    Only the latest call on a screen acts (re-review 2, item 3): two reveals
    landing in one frame -- focus leaving a control and coming back while
    its first reveal still waits for the layout -- each scrolled from
    regions the other's scroll had made stale, one row too far.

    Args:
        widget: The focused widget to reveal.
    """
    try:
        screen = widget.screen
    except Exception:  # noqa: BLE001 - detached: nothing to reveal
        return
    token = _REVEAL_TOKENS.get(screen, 0) + 1
    _REVEAL_TOKENS[screen] = token

    def reveal() -> None:
        if _REVEAL_TOKENS.get(screen) != token:
            return  # a later reveal on this screen supersedes this one
        if screen.focused is not widget or not widget.is_attached:
            return
        scroller = _scroller(widget) or widget.parent
        if not widget.region or (
            isinstance(scroller, Widget) and not scroller.region
        ):
            _after_next_layout(screen, widget, reveal)
            return
        if isinstance(widget, ProviderChoiceList):
            if not screen.can_view_entire(widget) and not _highlight_in_view(widget):
                widget.scroll_visible(animate=False, immediate=True)
            return
        group = control_group(widget)
        if all(screen.can_view_entire(member) for member in group):
            return
        scroller = _scroller(widget)
        if scroller is None or not screen.can_view_entire(scroller):
            widget.scroll_visible(animate=False, immediate=True)
            return
        scroll_to_show(scroller, _rows_of(group), _rows_of([widget]))

    screen.call_after_refresh(reveal)


#: The latest focus reveal asked for on each screen (re-review 2, item 3).
_REVEAL_TOKENS: WeakKeyDictionary[Screen, int] = WeakKeyDictionary()


def _after_next_layout(screen: Screen, widget: Widget, callback: Callable[[], None]) -> None:
    """Call ``callback`` once, after ``screen``'s next layout refresh.

    Textual's ``Signal.subscribe`` appends a node's callbacks, so the node's
    earlier subscription is dropped first: a later call for ``widget``
    replaces the earlier one rather than running beside it.

    Args:
        screen: The screen whose layout is awaited.
        widget: The subscriber; a later call for it replaces this one.
        callback: What to run once the layout has landed.
    """
    signal = screen.screen_layout_refresh_signal

    def once(_screen: Screen) -> None:
        signal.unsubscribe(widget)
        callback()

    signal.unsubscribe(widget)
    signal.subscribe(widget, once)


def control_group(widget: Widget) -> list[Widget]:
    """``widget``'s row, then the helper and status lines under it.

    The row is the control itself, or the horizontal container holding it
    beside its buttons (the key field's Show / Check key row). The lines are
    the row's following siblings that carry a helper or status class
    (:data:`HELPER_LINE_CLASSES`), hidden ones skipped, up to the first that
    does not: a section's own text (Welcome's time line under the track
    choice) is not the control's help.

    Args:
        widget: A focused control.

    Returns:
        The row first, then each line under it that has a size on screen.
    """
    row = widget
    while isinstance(row.parent, Widget) and not row.parent.allow_vertical_scroll:
        if getattr(row.parent.styles.layout, "name", "") != "horizontal":
            break
        row = row.parent
    group = [row]
    parent = row.parent
    if not isinstance(parent, Widget):
        return group
    siblings = list(parent.children)
    for sibling in siblings[siblings.index(row) + 1 :]:
        if not sibling.display:
            continue
        if not HELPER_LINE_CLASSES.intersection(sibling.classes):
            break
        if sibling.region.height:
            group.append(sibling)
    return group


def _scroller(widget: Widget) -> Widget | None:
    """The nearest ancestor that scrolls vertically (the step), if any."""
    for ancestor in widget.ancestors:
        if isinstance(ancestor, Widget) and ancestor.allow_vertical_scroll:
            return ancestor
    return None


def _rows_of(widgets: Iterable[Widget]) -> tuple[int, int]:
    """The screen rows ``widgets`` span: ``(top, bottom)``, bottom exclusive."""
    regions = [widget.region for widget in widgets]
    return min(r.y for r in regions), max(r.bottom for r in regions)


def scroll_to_show(
    scroller: Widget, wanted: tuple[int, int], anchor: tuple[int, int]
) -> None:
    """Scroll ``scroller`` the least that shows ``wanted``, keeping ``anchor``.

    Both are screen rows as laid out now. ``wanted`` that does not fit shows
    as much as it can without pushing ``anchor`` (the focused control, or the
    highlighted provider row) out of view; an anchor taller than the view
    shows its top. Never centres, never animates.

    Args:
        scroller: The scrolling container both live in.
        wanted: ``(top, bottom)`` rows to bring into view.
        anchor: ``(top, bottom)`` rows that must stay in view.
    """
    view = scroller.scrollable_content_region
    offset = int(scroller.scroll_y)
    shift = offset - view.y  # screen row -> the scroller's content row
    want_top, want_bottom = wanted[0] + shift, wanted[1] + shift
    anchor_top, anchor_bottom = anchor[0] + shift, anchor[1] + shift
    top = offset
    if want_bottom > top + view.height:
        top = want_bottom - view.height
    if want_top < top:
        top = want_top
    if anchor_bottom - anchor_top > view.height or anchor_top < top:
        top = anchor_top
    elif anchor_bottom > top + view.height:
        top = anchor_bottom - view.height
    top = max(0, min(top, scroller.max_scroll_y))
    if top != offset:
        scroller.scroll_to(y=top, animate=False, immediate=True)


def _highlighted_rows(choices: OptionList) -> tuple[int, int] | None:
    """The screen rows of ``choices``'s highlighted option, or None."""
    if choices.highlighted is None:
        return None
    try:
        line = choices._index_to_line[choices.highlighted]
        height = choices._heights[choices.highlighted]
    except Exception:  # noqa: BLE001 - not laid out yet
        return None
    y = choices.region.y + choices.gutter.top + line - int(choices.scroll_offset.y)
    return y, y + max(1, height)


def _highlight_in_view(choices: OptionList) -> bool:
    """Whether ``choices``'s highlighted row is painted on screen.

    The same row arithmetic as ``ProviderChoiceList`` uses to keep that row
    on screen (OptionList's own line map).

    Args:
        choices: A focused, laid-out option list.

    Returns:
        ``False`` with no highlight, or when the row is clipped away.
    """
    if choices.highlighted is None:
        return False
    try:
        line = choices._index_to_line[choices.highlighted]
        clip = choices.screen.find_widget(choices).visible_region
    except Exception:  # noqa: BLE001 - not laid out yet: reveal the list
        return False
    y = choices.region.y + choices.gutter.top + line - int(choices.scroll_offset.y)
    return clip.y <= y < clip.bottom


class SetupStepViewport(Container):
    """The wizard's step area; keeps the focused control in view on resize.

    Textual re-lays out on a resize but never scrolls a focused widget back
    into view, and ``focus()`` on the widget that already has focus does
    nothing (gap-08: a 200x50 -> 80x24 resize left the Provider key field
    at y=26, off screen). This area changes size on a terminal resize and
    also when the pinned step error, the busy line or the save status shows
    or hides, so one handler covers all of them.

    In the tall tier the panel, this area and the step are ``auto`` height
    (``_wizards.tcss``), so the panel hugs the shown step in the same layout
    pass and the nav sits right under the content (review r2, coordinator
    ruling B: a fixed 50-row panel left Next 23-31 blank rows under a short
    step at 260x70). What layout cannot know is how many rows the 50-row cap
    leaves the step -- the cap less the frame around it, which changes (a
    pinned error line, Welcome's footer) -- so :meth:`_fit` sets each step's
    ``max-height`` to that budget; the stylesheet's 36 rows hold until then.

    The provider list is the one exception to the cap (review r2, coordinator
    ruling A). It is dev's ``40vh`` for the whole visit -- never shorter, and
    no longer stretched to the step's leftover rows, which changed with
    content that arrives on its own and moved the list under the pointer
    (re-review 2, item 4) -- and a 50-row panel cannot hold dev's list and a picked
    provider's own section (the Authentication box, a local server's address
    and "Check again" rows, Azure's fields) together. So on Provider the
    panel grows past 50 rows, up to the terminal, by exactly what dev's list
    needs; where even the terminal is too short, the list keeps dev's height
    and the step scrolls, as on dev.

    Nothing moves within a step (code review item 1): a centred auto-height
    panel re-centred on every content change, so a double-click on
    llama.cpp at 200x60 picked Baidu Qianfan. The screen aligns to the top
    in the tall tier and :meth:`_place_panel` pins the panel's top per step,
    from the terminal's height alone: ``(available - 50) // 2``, where a
    full 50-row panel would sit centred, and :func:`provider_top` on
    Provider, whose panel may grow past the cap (re-review item 3). A step
    then grows only downward.
    """

    _fit_pending = False
    #: The provider whose section a browse last revealed.
    _revealed_provider = ""
    #: What :meth:`_fit` last set: the step budget, Provider's own budget and
    #: list rows (None off Provider). None while the stylesheet's rules hold.
    _fitted: tuple[int, int | None, int | None] | None = None
    #: The panel's pinned top margin (rows); None while the stylesheet's holds.
    _top: int | None = None
    #: Provider's panel ceiling (rows) while Provider shows; None otherwise.
    _ceiling: int | None = None
    #: The frame rows last measured around the step (the usual 14 until then).
    _frame_rows = 14

    def on_mount(self) -> None:
        container = self.parent
        if isinstance(container, Widget):
            # The panel's content height moves when the frame around the step
            # changes (an error line, Welcome's footer) or another step shows.
            self.watch(container, "virtual_size", self._on_layout, init=False)
            if hasattr(container, "current_step"):
                self.watch(
                    container, "current_step", self._on_step_changed, init=False
                )
                self._place_panel(_step_at(container, container.current_step))
        for step in self.children:
            self._watch_step(step)
        self.schedule_fit()

    def _on_step_changed(self, old: int, new: int) -> None:
        # Before the new step lays out: its first frame already has its top.
        del old
        container = self.parent
        if isinstance(container, Widget):
            self._place_panel(_step_at(container, new))
        self.schedule_fit()

    def _available_rows(self) -> int:
        """Screen rows above the bottom hints row (one row until laid out)."""
        screen = self.screen
        bottom = sum(
            max(1, row.outer_size.height)
            for row in screen.query(SetupFrameBottomRow).results(SetupFrameBottomRow)
            if row.display
        )
        return screen.size.height - bottom

    def _place_panel(self, step: Widget | None) -> None:
        """Pin the panel's top for ``step`` from the terminal's height alone.

        On Provider it also hands the step its whole ceiling at once -- every
        row from the pinned top down to the hints row, less the frame (re-
        review item 1). Waiting for :meth:`_fit` let a pick's key-field reveal
        scroll the step inside the 50-row budget first (Arcee asked for 5
        rows and got 2), and that scroll moved the list between the two
        clicks of a double-click and stayed after the panel grew.
        """
        container = self.parent
        if not isinstance(container, Widget) or not self.screen.has_class(
            TALL_TIER_CLASS
        ):
            return
        available = self._available_rows()
        choices = _shown_provider_list(step)
        provider = choices is not None
        if step is not None and choices is not None:
            top = provider_top(
                available,
                self.screen.size.height,
                self._provider_fixed_rows(step, choices),
            )
        else:
            top = max(0, (available - TALL_PANEL_CAP_ROWS) // 2)
        if top != self._top:
            self._top = top
            # ds-runtime: the panel's top row follows the terminal's measured height.
            container.styles.margin = (top, 0, 0, 0)
        ceiling = available - top if provider else None
        if ceiling != self._ceiling:
            self._ceiling = ceiling
            # ds-runtime: Provider's ceiling follows the terminal's measured height.
            container.styles.max_height = ceiling
        if provider and step is not None and ceiling is not None:
            step.styles.max_height = max(1, ceiling - self._frame_rows)

    def _chrome_rows(self) -> int:
        """The rows the panel always spends around its step.

        Its border and padding, the title, the tracker (or the short tier's
        one-row header) and the nav bar, with the margins between them as
        Textual's vertical layout collapses them (the larger of two that
        meet). Lines that come and go below the step are left out: the
        pinned step error, the busy line, the save status, Welcome's footer.
        Re-review 2 counted the whole measured frame, so a refused Next moved
        Provider's panel up two rows and the click that cleared the error
        moved it back, under the second click of a double-click (re-review
        3, item 1). Until the nav bar first lays out, the last measured frame
        stands in.

        Returns:
            The rows, with no transient line counted.
        """
        container = self.parent
        if not isinstance(container, Widget):
            return self._frame_rows
        rows = container.gutter.height
        below: int | None = None
        laid_out = False
        for child in container.children:
            if child is not self and not _is_frame_chrome(child):
                continue
            if not child.display:
                continue
            margin = child.styles.margin
            rows += margin.top if below is None else max(below, margin.top)
            if child is not self:
                rows += child.outer_size.height
                laid_out = laid_out or (
                    child.has_class("wizard-navigation") and bool(child.outer_size.height)
                )
            below = margin.bottom
        if not laid_out:
            return self._frame_rows
        return rows + (below or 0)

    def _provider_fixed_rows(self, step: Widget, choices: Widget) -> int:
        """Every row of the Provider panel but its list and a picked section.

        The frame's permanent chrome (:meth:`_chrome_rows`; never a line that
        comes and goes below the step) and the step's rows above the list at
        the panel's current width (:meth:`_provider_head_rows`). None of it
        changes with a pick or a status line, so neither does the top (re-
        review 2, item 2: a fixed 42-row reserve, measured at 260 columns,
        left llama.cpp's section 2 rows short at 80x100).

        Args:
            step: The shown Provider step.
            choices: Its provider list.

        Returns:
            The rows, frame included.
        """
        head = self._provider_head_rows(step, choices)
        if head is None:
            head = PROVIDER_HEAD_FALLBACK_ROWS
        return self._chrome_rows() + head

    def _provider_head_rows(self, step: Widget, choices: Widget) -> int | None:
        """The Provider step's rows above its list, at the panel's width now.

        The step's padding and each container's gutter on the way down to
        the list, and every shown widget above the list -- the heading, the
        intro (two rows at 100 columns, one at 200), the found-engine banner
        while it shows, the filter row -- at the width it will wrap at: the
        viewport's, less each container's margins and gutter (the step's
        includes its stable scrollbar gutter). Computed rather than read
        from the last layout (re-review 3, item 2): on a first visit the
        step has never been laid out, and after a resize on another step it
        was laid out at the old width, so Provider's first frame painted a
        row or two off and the first fit moved it about 35 ms later.

        Args:
            step: The Provider step, shown or about to be.
            choices: Its provider list.

        Returns:
            The rows, or None while the viewport has no width.
        """
        width = self.size.width
        path: list[Widget] = []
        node = choices.parent
        while isinstance(node, Widget) and node is not step:
            path.append(node)
            node = node.parent
        if width <= 0 or node is not step:
            return None
        path.append(step)
        path.reverse()
        viewport = self.screen.size
        rows = 0
        for depth, parent in enumerate(path):
            margin = parent.styles.margin
            width -= margin.left + margin.right + parent.gutter.width
            rows += parent.gutter.height
            below = path[depth + 1] if depth + 1 < len(path) else choices
            for sibling in parent.children:
                if sibling is below:
                    break
                if sibling.display:
                    rows += _stacked_rows(sibling, width, viewport)
        return rows

    def on_resize(self, event: Resize) -> None:
        del event
        focused = self.screen.focused
        if focused is not None and self in focused.ancestors:
            reveal_after_refresh(focused)
        self.schedule_fit()

    @on(ProviderChoiceList.Interacted)
    def _on_provider_browsed(self) -> None:
        self.call_after_refresh(self._reveal_browsed_section)

    def _reveal_browsed_section(self) -> None:
        """Bring the section of a provider picked by browsing into view.

        Review r2 g09v6-r2-F4: arrowing onto OpenAI picked it and showed its
        Authentication box without scrolling, so at 120x40 the key field
        stayed below the fold; Enter's pick already scrolls to the field it
        focuses. The section -- everything under the list: the
        Authentication box, a local server's address and "Check again" rows,
        Azure's fields -- gets the same smallest scroll, as far as it goes
        while the list being browsed stays in view: its top edge through the
        highlighted row (TASK-34100.6, G6-BV3-01), or the row alone when
        both cannot fit. Only the list's own Interacted message gets here, so
        a resumed provider never scrolls Provider's first paint.
        """
        shown = next((child for child in self.children if child.display), None)
        choices = _shown_provider_list(shown)
        if shown is None or choices is None or not choices.region:
            return
        picked = str(getattr(shown, "selected_provider_key", "") or "")
        if not picked or picked == self._revealed_provider:
            return
        self._revealed_provider = picked
        if self.screen.focused is not choices:
            return
        section = [
            child
            for child in choices.parent.children
            if child.display
            and child.region.height
            and child.region.y >= choices.region.bottom
        ]
        scroller = _scroller(choices)
        if not section or scroller is None:
            return
        row = _highlighted_rows(choices) or _rows_of([choices])
        anchor = (choices.region.y, row[1])
        if anchor[1] - anchor[0] > scroller.scrollable_content_region.height:
            anchor = row
        scroll_to_show(scroller, _rows_of(section), anchor)

    def _watch_step(self, step: Widget) -> None:
        """Refit when the step's content changes (Provider's section)."""
        watched: set[int] = self.__dict__.setdefault("_watched_steps", set())
        if id(step) not in watched:
            watched.add(id(step))
            self.watch(step, "virtual_size", self._on_layout, init=False)

    def _on_layout(self, old: object, new: object) -> None:
        del old, new
        self.schedule_fit()

    def schedule_fit(self) -> None:
        """Fit the step budget to the panel once the next layout lands."""
        if self._fit_pending or not self.is_attached:
            return
        self._fit_pending = True
        self.call_after_refresh(self._fit)

    def release_panel(self) -> None:
        """Hand the frame's heights back to the stylesheet (left the tall tier)."""
        if self._fitted is None and self._top is None:
            return
        self._fitted = None
        self._top = None
        self._ceiling = None
        container = self.parent
        if isinstance(container, Widget):
            container.styles.max_height = None
            container.styles.margin = None
        for step in self.children:
            step.styles.max_height = None
        for choices in self.query(ProviderChoiceList).results(ProviderChoiceList):
            choices.styles.max_height = None

    def _fit(self) -> None:
        self._fit_pending = False
        container = self.parent
        if not self.is_attached or not isinstance(container, Widget):
            return
        screen = self.screen
        if not screen.has_class(TALL_TIER_CLASS):
            self.release_panel()
            return
        if not container.size.height:
            return
        available = self._available_rows()
        # The rows the panel spends around the step: border, title, tracker,
        # an error or busy line, the nav, Welcome's footer. The panel's
        # virtual height is its whole content even while the cap clips it.
        frame = (
            container.gutter.height
            + container.virtual_size.height
            - self.outer_size.height
        )
        budget = max(1, min(TALL_PANEL_CAP_ROWS, available) - frame)
        self._frame_rows = frame
        shown = next((child for child in self.children if child.display), None)
        self._place_panel(shown)
        choices = _shown_provider_list(shown)
        own: int | None = None
        rows: int | None = None
        if shown is not None and choices is not None:
            self._watch_step(shown)  # a step remounted after a failed compose
            # Dev's 40vh, for the whole visit: sizing the list to the step's
            # leftover rows let content that arrives on its own (local
            # discovery's "Looked on this computer" block) shrink it under the
            # pointer, 31 -> 22 rows at 160x52; the pinned top already leaves
            # the room for the tallest section (re-review 2, item 4).
            rows = math.ceil(screen.size.height * PROVIDER_LIST_SHARE)
            # The whole ceiling, as _place_panel set it before any pick: the
            # panel still hugs the content, so it passes the cap only by what
            # dev's list and the picked section need.
            own = max(budget, available - (self._top or 0) - frame)
        fitted = (budget, own, rows)
        if fitted == self._fitted:
            return
        self._fitted = fitted
        for step in self.children:
            step.styles.max_height = own if step is shown and own else budget
        if choices is not None:
            choices.styles.max_height = rows


def provider_top(available: int, terminal_rows: int, fixed_rows: int) -> int:
    """Provider's pinned top in the tall tier; no pick ever changes it.

    As low as the panel can start while still leaving room for the rows it
    always has (``fixed_rows``), dev's list, and the tallest picked section
    with some slack (:data:`PROVIDER_SECTION_ROWS`,
    :data:`PROVIDER_SECTION_SLACK_ROWS`), so no pick ever needs to lift it
    (ruling A; code review item 1). At 70 rows and below that is row 0; at
    100 rows it is row 13 or 14, below Welcome's 24, where row 0 left about
    19 empty rows below the panel (re-review item 3). It is never below the
    other steps' top, where a full 50-row panel would sit centred: dev's list
    grows with the terminal faster than that does, so from about 200 rows
    Provider started lower than every other step (re-review 2, item 1). The
    cap only adds room below the panel.

    Args:
        available: Rows above the bottom hints row.
        terminal_rows: The terminal's height (dev's list is 40% of it).
        fixed_rows: Every panel row but the list and a picked section: the
            frame, the step's padding and what sits above the list.

    Returns:
        The panel's top row.
    """
    dev_rows = math.ceil(terminal_rows * PROVIDER_LIST_SHARE)
    reserve = (
        fixed_rows + dev_rows + PROVIDER_SECTION_ROWS + PROVIDER_SECTION_SLACK_ROWS
    )
    other_steps_top = (available - TALL_PANEL_CAP_ROWS) // 2
    return max(0, min(available - reserve, other_steps_top))


def _stacked_rows(widget: Widget, width: int, viewport: Size) -> int:
    """The rows ``widget`` takes, margins included, stacked ``width`` columns wide.

    As Textual's layout sizes a border-box widget whose width fills its
    container: a fixed cell height as given, otherwise its content at the
    width left inside its margins and gutter plus that gutter, within any
    cell min/max height. Used for Provider's head (re-review 3, item 2),
    whose widgets are all of that kind.
    """
    styles = widget.styles
    margin = styles.margin
    height = styles.height
    if height is not None and height.unit is Unit.CELLS:
        rows = int(height.value)
    else:
        inner = max(1, width - margin.left - margin.right - widget.gutter.width)
        rows = widget.gutter.height + widget.get_content_height(
            Size(width, viewport.height), viewport, inner
        )
    for bound, pick in ((styles.min_height, max), (styles.max_height, min)):
        if bound is not None and bound.unit is Unit.CELLS:
            rows = pick(rows, int(bound.value))
    return rows + margin.top + margin.bottom


def _is_frame_chrome(widget: Widget) -> bool:
    """Whether ``widget`` is the setup panel's permanent chrome around its step.

    The title, the tracker, the short tier's one-row header and the nav bar
    (re-review 3, item 1); the panel's other rows come and go.
    """
    return isinstance(widget, SetupFrameHeader) or any(
        widget.has_class(name)
        for name in ("wizard-title", "wizard-progress", "wizard-navigation")
    )


def _step_at(container: Widget, index: int) -> Widget | None:
    """The wizard container's step at ``index``, or None."""
    steps = getattr(container, "steps", None) or ()
    return steps[index] if 0 <= index < len(steps) else None


def _shown_provider_list(step: Widget | None) -> ProviderChoiceList | None:
    """The provider list on ``step``, while it is shown; else None."""
    if step is None:
        return None
    for choices in step.query(ProviderChoiceList).results(ProviderChoiceList):
        if choices.display:
            return choices
    return None
