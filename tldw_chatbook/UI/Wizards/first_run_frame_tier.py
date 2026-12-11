"""Height tiers for the first-run wizard's frame (TASK-34100.12 slice a).

Textual CSS has no media queries, so the wizard screen carries a tier class
set from Python on mount and on every resize (the tracker's ``-compact`` and
``WideViewportTierMixin`` precedent):

* ``setup-frame-short`` below :data:`SHORT_TIER_BELOW_ROWS` rows. The 3-row
  title and 4-row tracker give way to one header row (:class:`SetupFrameHeader`),
  the nav and the Summary exits take one row each, and the outer border goes,
  so a step keeps about 19 of 24 rows at 80x24 (review finding a11y-01).
* ``setup-frame-tall`` from :data:`TALL_TIER_FROM_ROWS` rows. The panel is
  capped and centred and the choice lists grow (a11y-04).

The rules live in ``css/features/_wizards.tcss`` under the ``setup-frame-*``
prefix, which ``build_css.py`` splits into the sheet
``FirstRunSetupWizard.CSS_PATH`` loads, so none of them rides the boot parse
(ADR-097). This module also owns the wizard's minimal focus scroll (a11y-02:
Textual centres a focused widget it cannot fully see) and keeps the focused
control in view when the step viewport changes size (gap-08). Imported only
by ``FirstRunSetupWizard.py``; ``BaseWizard.py`` stays untouched.
"""

from __future__ import annotations

from pathlib import Path
from typing import Iterable, Literal

from rich.text import Text
from textual.app import ComposeResult
from textual.containers import Container, Horizontal
from textual.events import Resize
from textual.screen import Screen
from textual.widget import Widget
from textual.widgets import OptionList, Static

from tldw_chatbook.UI.Wizards import first_run_setup_state as wizard_state
from tldw_chatbook.UI.Wizards.first_run_provider_list import ProviderChoiceList

#: A terminal shorter than this many rows gets the short layout.
SHORT_TIER_BELOW_ROWS = 30
#: A terminal at least this many rows tall gets the capped, centred panel.
#: The cap itself (50 rows) is the tall-tier rule in ``_wizards.tcss``.
TALL_TIER_FROM_ROWS = 50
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

FrameTier = Literal["short", "regular", "tall"]


def preload_frame_sheet(screen: Screen) -> None:
    """Parse the tier sheet before the wizard is pushed, restyling nothing.

    ``push_screen`` would read it through ``App._load_screen_css``, which
    then restyles every node of every screen -- seconds on a rerun from
    Settings with a long Console transcript mounted (the Delete receipt's
    TASK-33628.5.1 measurement). Every rule in the sheet names the wizard's
    own types or ``setup-frame-*`` classes, so no mounted node can match it;
    the wizard's nodes take the rules as they mount.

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
        stylesheet.reparse()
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
    top. The provider list's target is its highlighted row: the list scrolls
    the step to that row whenever the highlight moves
    (``ProviderChoiceList.watch_highlighted``), so while the row shows,
    revealing the whole list would only push the step's heading away (review
    r1 g09v-1: Provider opened at 100x30 without its heading).

    Args:
        widget: The focused widget to reveal.
    """
    try:
        screen = widget.screen
    except Exception:  # noqa: BLE001 - detached: nothing to reveal
        return

    def reveal() -> None:
        if screen.focused is not widget or not widget.is_attached:
            return
        if screen.can_view_entire(widget):
            return
        if isinstance(widget, ProviderChoiceList) and _highlight_in_view(widget):
            return
        widget.scroll_visible(animate=False, immediate=True)

    screen.call_after_refresh(reveal)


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
    """

    def on_resize(self, event: Resize) -> None:
        del event
        focused = self.screen.focused
        if focused is not None and self in focused.ancestors:
            reveal_after_refresh(focused)
