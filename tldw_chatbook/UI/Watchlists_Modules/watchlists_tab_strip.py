"""The Watchlists centre header: a one-row section tab strip and, below it, the
snapshot's loading/error/empty/summary line. Both show on every section.

Replaces the left-rail section navigator: the rail now holds the watchlist
tree, which is what the user actually navigates by. The message type and
shape are unchanged from the navigator so the screen's existing handler
keeps working.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from rich.text import Text
from textual.app import ComposeResult
from textual.containers import Horizontal, Vertical
from textual.message import Message
from textual.widget import Widget
from textual.widgets import Button, Static

from ...Utils.input_validation import escape_markup


SECTIONS: tuple[tuple[str, str], ...] = (
    ("items", "Read"),
    ("sources", "Sources"),
    ("runs", "Runs"),
    ("rules", "Rules"),
    ("notifications", "Notifications"),
    ("artifacts", "Briefings"),
    ("overview", "Overview"),
)


#: The operational sections the `Activity` tab stands for.
ACTIVITY_SECTIONS = ("runs", "rules", "notifications", "overview")


class SectionSelected(Message):
    """Posted when the user selects a section."""

    def __init__(self, section_id: str) -> None:
        self.section_id = section_id
        super().__init__()


class WatchlistsTabStrip(Horizontal):
    """Compact one-row tab strip across the top of the centre stack."""

    def __init__(self, active_section: str = "items", **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self.add_class("watchlists-tab-strip")
        self.active_section = active_section
        self.add_class("h-1")
        self.styles.min_height = 1

    def compose(self) -> ComposeResult:
        labels = dict(SECTIONS)
        for section_id in ("items", "sources", "activity", "artifacts"):
            label = "Activity" if section_id == "activity" else labels[section_id]
            tab = Button(
                label,
                id=f"wl-tab-{section_id}",
                compact=True,
                tooltip="6 · Briefings (Artifacts)"
                if section_id == "artifacts"
                else f"Open the {label} section",
            )
            tab.add_class("watchlists-tab")
            if section_id == self.active_section or (
                section_id == "activity" and self.active_section in ACTIVITY_SECTIONS
            ):
                tab.add_class("is-active")
            yield tab

    def show_section(self, section: str) -> None:
        """Move the active mark to ``section``, keeping the mounted tabs."""
        self.active_section = section
        top = "activity" if section in ACTIVITY_SECTIONS else section
        for tab in self.query(Button):
            tab.set_class(tab.id in {f"wl-tab-{top}", f"wl-tab-{section}"}, "is-active")

    def on_button_pressed(self, event: Button.Pressed) -> None:
        button_id = event.button.id or ""
        prefix = "wl-tab-"
        if not button_id.startswith(prefix):
            return
        event.stop()
        target = button_id[len(prefix) :]
        self.post_message(SectionSelected("runs" if target == "activity" else target))


class ActivityTabs(WatchlistsTabStrip):
    """The Activity sections, one row down so the reader's tabs stay short."""

    def compose(self) -> ComposeResult:
        labels = dict(SECTIONS)
        for section_id in ACTIVITY_SECTIONS:
            active = " is-active" if section_id == self.active_section else ""
            yield Button(
                labels[section_id],
                id=f"wl-tab-{section_id}",
                compact=True,
                classes=f"watchlists-tab{active}",
                tooltip=f"Open the {escape_markup(labels[section_id])} section",
            )

    def show_section(self, section: str) -> None:
        """Show this row only on an Activity section, with its tab marked."""
        super().show_section(section)
        self.display = section in ACTIVITY_SECTIONS


class WatchlistsCentreStatus(Vertical):
    """The tab strips, kept for the header's life, above swappable markers."""

    def __init__(self, section: str, markers: list[Widget]) -> None:
        activity = ActivityTabs(active_section=section, id="wl-activity-tabs")
        activity.display = section in ACTIVITY_SECTIONS
        super().__init__(
            WatchlistsTabStrip(active_section=section, id="wl-tabs"),
            activity,
            *markers,
            id="wl-centre-status",
            classes="watchlists-centre-status",
        )

    async def show(self, section: str, markers: list[Widget]) -> None:
        """Mark ``section``'s tab and replace everything below the strips.

        A strip is updated in place, never rebuilt. Rebuilding it lost a tab
        press queued on the old button (`Button.press` posts `Pressed` to the
        button itself), so a click landing as data arrived (TASK-45540) or
        during a section swap (TASK-46020) never switched the section.
        """
        strips = list(self.query(WatchlistsTabStrip))
        for strip in strips:
            strip.show_section(section)
        await self.remove_children(
            [child for child in self.children if child not in strips]
        )
        if markers:
            await self.mount_all(markers)


def snapshot_markers(
    *,
    loaded: bool,
    lookup_error: str | None,
    error_selector: str,
    has_context: bool,
    summary: Callable[[], Text],
    section: str,
) -> list[Widget]:
    """The local snapshot's loading, error, empty or summary marker.

    Keyed on the async snapshot, not on the scoped source rows: the snapshot is
    the screen's only service-health probe. It is what tells "the service is
    unavailable" and "policy denied" from "there are no rows", all of which the
    rows report as empty.

    Args:
        loaded: Whether the snapshot has landed.
        lookup_error: The snapshot's failure copy, if it failed.
        error_selector: The id the failure is shown under.
        has_context: Whether there is any local Watchlists data at all.
        summary: Builds the one-line staging summary; called only to show it.
        section: The section the header is for.

    Returns:
        One widget, plus the Create/Import row for an empty snapshot outside
        Sources.
    """
    if not loaded:
        return [Static("Loading local Watchlists snapshot...", id="wc-loading-state")]
    if lookup_error:
        return [Static(lookup_error, id=error_selector)]
    if has_context:
        # One line, not a second source list. `#wc-watchlists-summary` is the
        # "snapshot finished loading" selector the guard suites wait on.
        return [
            Static(summary(), id="wc-watchlists-summary", classes="destination-section")
        ]
    # TASK-2312, AC#3: this marker renders on every section, so its copy names
    # the app-level noun; a bare "No sources" read like Sources-tab copy that
    # had leaked into Overview or Runs.
    widgets: list[Widget] = [Static("No Watchlists sources yet.", id="wc-empty-state")]
    # TASK-2313, AC#3: the only bootstrap path from a section with no create
    # form of its own. Sources' toolbar already offers the same pair one row
    # below, so it is left out there.
    if section != "sources":
        widgets.append(
            Horizontal(
                # TASK-2303 AC#1: the Sources pane's own verb for the same form.
                Button(
                    "New source",
                    id="wc-empty-create-source",
                    variant="primary",
                    tooltip="Create a Watchlists source that does not exist yet.",
                ),
                Button(
                    "Import OPML",
                    id="wc-empty-import-opml",
                    tooltip="Import sources from an OPML file.",
                ),
                id="wc-empty-actions",
                classes="destination-filter-strip",
            )
        )
    return widgets
