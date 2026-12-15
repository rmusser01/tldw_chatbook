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

import itertools
import math
from fractions import Fraction
from pathlib import Path
from typing import Callable, Iterable, Literal, Mapping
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
#: The tallest section Provider can show under its list: a local server's
#: address, "Check again", its status line, what Find local servers looked
#: at, and both of its collapsibles open ("Don't have a local server yet?"
#: and Authentication) -- 42 rows at 80 columns, 41 at 100, 39 at 220,
#: measured over every provider (re-review 4, item 1; re-review 2's 24 rows
#: left out the open collapsibles and Find's results, so the step scrolled
#: and a pick clamped that scroll under a double-click). Everything else on
#: Provider is measured; ``test_first_run_frame_pointer_stability.py``
#: re-measures this one, so copy that grows it fails a test.
PROVIDER_SECTION_ROWS = 42
#: Spare rows below Provider's tallest section (re-review 2, item 2).
PROVIDER_SECTION_SLACK_ROWS = 3
#: The rows the panel's transient lines can take together, below the step: a
#: pinned step error (up to 3 rows with its margin), the save status (up to
#: 3) and the busy line (1). All three can show at once -- a failed save's
#: status stays, a refused Next's error is not cleared when the next Next
#: starts -- and they measured 7 rows together at 80, 100 and 220 columns
#: (re-review 4, item 1). Provider's pinned top always leaves these rows; its
#: step gives up only the rows a line has actually taken this visit, and
#: never gets them back until the step changes or the terminal resizes.
FRAME_TRANSIENT_ROWS = 7
#: The step's own rows above the list while the panel has no width yet (only
#: before its first layout): its top padding, the heading, a two-row intro
#: and the filter row (re-review 2, item 2; re-review 3, item 2).
PROVIDER_HEAD_FALLBACK_ROWS = 5
#: The class of a line above Provider's list that comes and goes within a
#: visit: the found-engine banner ("✓ Using the … server found at …").
#: Provider's top makes room for it after the clamp to the other steps' top,
#: so the list stays put when it shows (re-review 4, item 2).
ABOVE_LIST_LINE_CLASS = "setup-detected-banner"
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

#: A control's question directly above it (the Search step's "When you
#: chat:"): a focused control's reveal shows it too (CI extras review).
QUESTION_CLASS = "setup-field-label"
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
    field landed on the step's last row with its help below the fold), but
    never at the cost of a step heading in view that the control fits under
    (:func:`scroll_to_show`'s ``keep``; CI extras round). The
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
        scroll_to_show(
            scroller, _rows_of(group), _rows_of([widget]), keep=_heading_row(scroller)
        )

    screen.call_after_refresh(reveal)


def _heading_row(step: Widget) -> int | None:
    """The screen row of ``step``'s heading: its first shown ``.setup-title``."""
    for title in step.query(".setup-title"):
        if title.display and title.region.height:
            return title.region.y
    return None


#: The latest focus reveal asked for on each screen (re-review 2, item 3).
_REVEAL_TOKENS: WeakKeyDictionary[Screen, int] = WeakKeyDictionary()
#: The layout wait each subscriber is owed (TASK-34100.12 final check, item
#: 1), from a counter that never repeats, so a callback still queued from an
#: earlier wait can never pass for a newer one.
_LAYOUT_WAIT_TOKENS: WeakKeyDictionary[Widget, int] = WeakKeyDictionary()
_LAYOUT_WAIT_COUNTER = itertools.count(1)


def run_after_next_layout(
    screen: Screen, subscriber: Widget, callback: Callable[[], None]
) -> None:
    """Call ``callback`` once, after ``screen``'s next layout pass.

    The provider step's key-field reveal waits on this (re-review 5, item
    1). A later call for the same ``subscriber`` replaces an earlier one
    still waiting (:func:`_after_next_layout`).

    Args:
        screen: The screen whose layout is awaited.
        subscriber: Who waits; its latest call is the one that runs.
        callback: What to run once the layout has landed.
    """
    _after_next_layout(screen, subscriber, callback)


def _after_next_layout(screen: Screen, widget: Widget, callback: Callable[[], None]) -> None:
    """Call ``callback`` once, after ``screen``'s next layout refresh.

    Textual's ``Signal.subscribe`` appends a node's callbacks, so the node's
    earlier subscription is dropped first: a later call for ``widget``
    replaces the earlier one rather than running beside it. A published
    signal reaches ``widget`` through ``call_next``, so the callback runs
    some time after the publish; each wait carries a token, and a callback
    whose wait is no longer the subscriber's latest -- it already ran on an
    earlier publish, or a newer wait replaced it while it sat in the queue
    -- does nothing (TASK-34100.12 final check, item 1: two publishes in
    that window ran it twice, and the older callback unsubscribed the newer
    wait and ran in its place).

    Args:
        screen: The screen whose layout is awaited.
        widget: The subscriber; a later call for it replaces this one.
        callback: What to run once the layout has landed.
    """
    signal = screen.screen_layout_refresh_signal
    token = next(_LAYOUT_WAIT_COUNTER)
    _LAYOUT_WAIT_TOKENS[widget] = token

    def once(_screen: Screen) -> None:
        if _LAYOUT_WAIT_TOKENS.get(widget) != token:
            return  # ran already, or a newer wait for this subscriber took over
        del _LAYOUT_WAIT_TOKENS[widget]
        signal.unsubscribe(widget)
        callback()

    signal.unsubscribe(widget)
    signal.subscribe(widget, once)


def control_group(widget: Widget) -> list[Widget]:
    """``widget``'s question, its row, then the helper and status lines under it.

    The row is the control itself, or the horizontal container holding it
    beside its buttons (the key field's Show / Check key row). The question
    is a ``.setup-field-label`` directly above the row (the Search step's
    "When you chat:"; TASK-34100.12 CI extras review). The lines are the
    row's following siblings that carry a helper or status class
    (:data:`HELPER_LINE_CLASSES`), hidden ones skipped, up to the first that
    does not: a section's own text (Welcome's time line under the track
    choice) is not the control's help.

    Args:
        widget: A focused control.

    Returns:
        The question when there is one, the row, then each line under it,
        each with a size on screen.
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
    index = siblings.index(row)
    above = next((s for s in reversed(siblings[:index]) if s.display), None)
    if above is not None and QUESTION_CLASS in above.classes and above.region.height:
        group.insert(0, above)
    for sibling in siblings[index + 1 :]:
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
    scroller: Widget,
    wanted: tuple[int, int],
    anchor: tuple[int, int],
    *,
    keep: int | None = None,
) -> None:
    """Scroll ``scroller`` the least that shows ``wanted``, keeping ``anchor``.

    Both are screen rows as laid out now. ``wanted`` that does not fit shows
    as much as it can without pushing ``anchor`` (the focused control, or the
    highlighted provider row) out of view; an anchor taller than the view
    shows its top. Never centres, never animates.

    ``keep`` is the step heading's row. While the anchor fits under the
    heading, a scroll down that would pass the heading in view stops with
    the heading on the top row, and a scroll up goes on to it; ``wanted``
    shows as far as it fits below (CI extras round: without the search
    extras the Search step's keyword-mode note took the heading away at
    100x30 on first paint, and Tab then Shift+Tab left it off screen,
    though the choice fitted under it). An anchor above the heading never
    triggers it, so it is never cut.

    Args:
        scroller: The scrolling container both live in.
        wanted: ``(top, bottom)`` rows to bring into view.
        anchor: ``(top, bottom)`` rows that must stay in view.
        keep: The heading's row, which stays in view when it can.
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
    if keep is not None:
        keep_top = keep + shift
        fits_under = keep_top <= anchor_top and anchor_bottom - keep_top <= view.height
        if fits_under and keep_top < top and (offset <= keep_top or top < offset):
            top = keep_top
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
    #: Provider's held content: its wrapper, the terminal size and the height.
    _held: tuple[Widget, tuple[int, int], int] | None = None
    #: The most rows transient lines below the step have taken this visit,
    #: and the terminal size that was measured at.
    _transient_held = 0
    _transient_size: tuple[int, int] | None = None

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
        self._let_go_of_provider_content()
        self._transient_held = 0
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

    def _place_panel(
        self, step: Widget | None, assume: Mapping[Widget, bool] | None = None
    ) -> None:
        """Pin the panel's top for ``step`` from the terminal's height alone.

        ``assume`` overrides whether a line above Provider's list shows, for
        a class change CSS has not applied yet (:func:`place_provider_panel_for`).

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
            fixed, above = self._provider_fixed_rows(step, choices, assume)
            top = provider_top(available, self.screen.size.height, fixed, above)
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
            step.styles.max_height = self._provider_room(ceiling)

    def _provider_room(self, ceiling: int) -> int:
        """The rows Provider's step may take under a ``ceiling``-row panel.

        The ceiling less the permanent chrome and the most rows the transient
        lines below the step have taken this visit (:meth:`_fit` keeps that
        high-water mark). A refused Next's line that took two rows from the
        step and gave them back on the next click let the step's scroll clamp
        under a double-click (re-review 4, item 1); now the step's room only
        ever shrinks within a visit, so its scroll can never clamp. Holding
        back all :data:`FRAME_TRANSIENT_ROWS` from the start instead pushed
        keyed providers' key fields below the fold at 200x60, and 9 of 14
        double-clicks there picked the wrong provider; the pinned top keeps
        those rows free wherever the panel starts below row 0.
        """
        return max(1, ceiling - self._chrome_rows() - self._transient_held)

    def _hold_transient_rows(self) -> None:
        """Keep the most rows the transient lines have taken this visit."""
        size = (self.screen.size.width, self.screen.size.height)
        if self._transient_size != size:
            self._transient_size = size
            self._transient_held = 0
        self._transient_held = max(self._transient_held, self._transient_rows())

    def _hold_provider_content(self, step: Widget, choices: Widget) -> None:
        """Never let Provider's content get shorter while it is on screen.

        A pick that swaps a tall section (a local server's, with its
        collapsibles open) for a shorter one shortened the content under a
        scrolled step, so the scroll clamped and the list moved down under
        the second click of a double-click (re-review 4, item 1). The step's
        content wrapper keeps the tallest height it has had this visit as
        its min-height; blank rows under a shorter section are the cost.
        The hold is let go on a step change and when the terminal resizes,
        where wrapping changes anyway.
        """
        wrapper: Widget = choices
        while isinstance(wrapper.parent, Widget) and wrapper.parent is not step:
            wrapper = wrapper.parent
        size = (self.screen.size.width, self.screen.size.height)
        if self._held is not None and (self._held[0] is not wrapper or self._held[1] != size):
            self._let_go_of_provider_content()
            return  # measured again once the layout without the hold lands
        height = wrapper.outer_size.height
        if not height or (self._held is not None and height <= self._held[2]):
            return
        self._held = (wrapper, size, height)
        # ds-runtime: Provider's content keeps the visit's tallest measured height.
        wrapper.styles.min_height = height

    def _let_go_of_provider_content(self) -> None:
        """Drop the hold :meth:`_hold_provider_content` put on Provider's content."""
        if self._held is None:
            return
        wrapper = self._held[0]
        self._held = None
        if wrapper.is_attached:
            wrapper.styles.min_height = None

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
        rows = self._stacked_frame_rows(transient=False)
        return self._frame_rows if rows is None else rows

    def _transient_rows(self) -> int:
        """The rows the lines below the step take now, as laid out.

        Counted from those lines themselves (re-review 4, item 1): the whole
        frame less the chrome read 27 rows on Provider with no line shown,
        once the step overflowed the panel.
        """
        chrome = self._stacked_frame_rows(transient=False)
        frame = self._stacked_frame_rows(transient=True)
        if chrome is None or frame is None:
            return 0
        return max(0, frame - chrome)

    def _stacked_frame_rows(self, *, transient: bool) -> int | None:
        """The panel's rows around its step, stacked as Textual lays them out.

        The border and padding plus each shown chrome widget (and, with
        ``transient``, each shown line below the step), with the margins
        between neighbours collapsed to the larger. None until the nav bar
        first lays out.
        """
        container = self.parent
        if not isinstance(container, Widget):
            return None
        rows = container.gutter.height
        below: int | None = None
        laid_out = False
        for child in container.children:
            if child is not self and not transient and not _is_frame_chrome(child):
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
            return None
        return rows + (below or 0)

    def _provider_fixed_rows(
        self, step: Widget, choices: Widget, assume: Mapping[Widget, bool] | None = None
    ) -> tuple[int, int]:
        """Every row of the Provider panel but its list and a picked section.

        The frame's permanent chrome (:meth:`_chrome_rows`; never a line that
        comes and goes below the step) and the step's rows above the list at
        the panel's current width (:meth:`_provider_head_rows`). None of it
        changes with a pick or a status line, so neither does the top (re-
        review 2, item 2: a fixed 42-row reserve, measured at 260 columns,
        left llama.cpp's section 2 rows short at 80x100). The found-engine
        banner is counted apart (:data:`ABOVE_LIST_LINE_CLASS`), so the top
        can make room for it after its clamp (re-review 4, item 2).

        Args:
            step: The shown Provider step.
            choices: Its provider list.
            assume: Lines above the list taken as shown (True) or hidden.

        Returns:
            The rows without the banner, frame included, and the rows the
            banner takes while it shows.
        """
        head = self._provider_head_rows(step, choices, assume=assume)
        resting = self._provider_head_rows(step, choices, with_banner=False, assume=assume)
        if head is None or resting is None:
            return self._chrome_rows() + PROVIDER_HEAD_FALLBACK_ROWS, 0
        return self._chrome_rows() + resting, head - resting

    def _provider_head_rows(
        self,
        step: Widget,
        choices: Widget,
        *,
        with_banner: bool = True,
        assume: Mapping[Widget, bool] | None = None,
    ) -> int | None:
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
            with_banner: False leaves the found-engine banner out.
            assume: Widgets taken as shown (True) or hidden, whatever their
                CSS says yet.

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
            # Neighbours' margins collapse to the larger, as Textual's vertical
            # layout does (re-review 4, item 5), down to the next container
            # on the way to the list, or the list itself.
            previous: int | None = None
            for sibling in parent.children:
                displayed = (assume or {}).get(sibling, sibling.display)
                shown = displayed and (
                    with_banner or not sibling.has_class(ABOVE_LIST_LINE_CLASS)
                )
                if sibling is not below and not shown:
                    continue
                gap = sibling.styles.margin
                rows += gap.top if previous is None else max(previous, gap.top)
                if sibling is below:
                    break
                rows += _box_rows(sibling, width - gap.left - gap.right, viewport)
                previous = gap.bottom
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
        self._let_go_of_provider_content()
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
        self._hold_transient_rows()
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
            # The whole ceiling, as _place_panel set it before any pick, less
            # the transient lines' rows: the panel still hugs the content, so
            # it passes the cap only by what dev's list and the section need.
            own = self._provider_room(available - (self._top or 0))
            self._hold_provider_content(shown, choices)
        fitted = (budget, own, rows)
        if fitted == self._fitted:
            return
        self._fitted = fitted
        for step in self.children:
            step.styles.max_height = own if step is shown and own else budget
        if choices is not None:
            choices.styles.max_height = rows


def place_provider_panel_for(line: Widget, *, shown: bool) -> None:
    """Place Provider's panel in the same pass that shows or hides ``line``.

    The found-engine banner sits above the provider list, and where the
    panel has the rows, its top moves by the banner's so the list stays put
    (re-review 3, item 1; re-review 4, item 2). The fit that moved it ran
    after the next paint, so for one frame the list painted two rows lower
    (re-review 4, item 3). The provider step calls this right after it
    changes the banner's ``hidden`` class. Textual applies that class's
    styles at once, so ``shown`` only restates what ``display`` already
    says; it keeps the placement independent of that detail.

    Args:
        line: The line above Provider's list that was shown or hidden.
        shown: Whether it now shows.
    """
    viewport = next(
        (node for node in line.ancestors if isinstance(node, SetupStepViewport)), None
    )
    if viewport is None:
        return
    step = next((node for node in line.ancestors if node.parent is viewport), None)
    if isinstance(step, Widget) and step.display:
        viewport._place_panel(step, assume={line: shown})


def provider_top(
    available: int, terminal_rows: int, fixed_rows: int, banner_rows: int = 0
) -> int:
    """Provider's pinned top in the tall tier; no pick ever changes it.

    As low as the panel can start while still leaving room for the rows it
    always has (``fixed_rows``), dev's list, the tallest section Provider
    can show with some slack (:data:`PROVIDER_SECTION_ROWS`,
    :data:`PROVIDER_SECTION_SLACK_ROWS`) and the lines that can show below
    the step (:data:`FRAME_TRANSIENT_ROWS`), so no pick or status line ever
    needs to lift it or squeeze the step (ruling A; code review item 1;
    re-review 4, item 1). Up to about 120 rows that is row 0, as on dev; at
    130 rows it is row 6 or 7. It is never below the other steps' top, where
    a full 50-row panel would sit centred: dev's list grows with the
    terminal faster than that does, so on very tall terminals Provider
    started lower than every other step (re-review 2, item 1). The cap only
    adds room below the panel. The found-engine banner's rows come off after
    that cap: inside it, the clamp swallowed them and the list moved down
    under a double-click on very tall terminals (re-review 4, item 2).

    Args:
        available: Rows above the bottom hints row.
        terminal_rows: The terminal's height (dev's list is 40% of it).
        fixed_rows: Every panel row but the list, a picked section and the
            found-engine banner: the frame, the step's padding and what else
            sits above the list.
        banner_rows: The rows the found-engine banner takes while it shows.

    Returns:
        The panel's top row.
    """
    dev_rows = math.ceil(terminal_rows * PROVIDER_LIST_SHARE)
    reserve = (
        fixed_rows
        + dev_rows
        + PROVIDER_SECTION_ROWS
        + PROVIDER_SECTION_SLACK_ROWS
        + FRAME_TRANSIENT_ROWS
    )
    other_steps_top = (available - TALL_PANEL_CAP_ROWS) // 2
    return max(0, min(available - reserve, other_steps_top) - banner_rows)


def _box_rows(widget: Widget, width: int, viewport: Size) -> int:
    """The rows ``widget``'s box takes ``width`` columns wide, margins excluded.

    As Textual's layout sizes a border-box widget whose width fills the
    ``width`` its margins leave: a fixed cell height as given, otherwise its
    content inside its gutter plus that gutter, within any cell min/max
    height. Used for Provider's head (re-review 3, item 2), whose widgets
    are all of that kind; the caller collapses the margins (re-review 4,
    item 5).
    """
    styles = widget.styles
    height = styles.height
    if height is not None and height.unit is Unit.CELLS:
        rows = int(height.value)
    else:
        inner = max(1, width - widget.gutter.width)
        rows = widget.gutter.height + widget.get_content_height(
            Size(width, viewport.height), viewport, inner
        )
    for bound, pick in ((styles.min_height, max), (styles.max_height, min)):
        if bound is not None and bound.unit is Unit.CELLS:
            rows = pick(rows, int(bound.value))
    return rows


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
