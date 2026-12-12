"""The Watchlists centre header: the section tab strip and what sits below it.

Mounted above the workbench body on every section (task-2513), so the tabs and
the snapshot's own loading/error/empty/summary line are visible everywhere.
"""

from __future__ import annotations

from collections.abc import Callable

from rich.text import Text
from textual.containers import Horizontal, Vertical
from textual.widget import Widget
from textual.widgets import Button, Static

from .watchlists_tab_strip import WatchlistsTabStrip


class WatchlistsCentreStatus(Vertical):
    """The tab strip, kept for the header's life, above swappable markers."""

    def __init__(self, section: str, markers: list[Widget]) -> None:
        super().__init__(
            WatchlistsTabStrip(active_section=section, id="wl-tabs"),
            *markers,
            id="wl-centre-status",
            classes="watchlists-centre-status",
        )

    async def show(self, section: str, markers: list[Widget]) -> None:
        """Mark ``section``'s tab and replace everything below the strip.

        The strip is updated in place, never rebuilt. Rebuilding it lost a tab
        press queued on the old button (`Button.press` posts `Pressed` to the
        button itself), so a click landing as data arrived (TASK-45540) or
        during a section swap (TASK-46020) never switched the section.
        """
        strip = self.query_one("#wl-tabs", WatchlistsTabStrip)
        strip.show_section(section)
        await self.remove_children(
            [child for child in self.children if child is not strip]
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
