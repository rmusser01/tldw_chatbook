"""Watchlists hints shared by the footer, source table and help surfaces."""

from __future__ import annotations

from collections.abc import Callable
from functools import partial

from textual.command import Hit, Hits, Provider
from textual.widgets import DataTable

from ..Workbench.help import WorkbenchHelpPanel, WorkbenchHelpState
from .watchlists_tab_strip import SECTIONS

SOURCE_SHORTCUTS = (
    ("Space", "toggle source"),
    ("Enter", "inspect row"),
    ("Shift+Up/Down", "range"),
    ("v", "visible rows only"),
    ("x", "clear selected, including hidden"),
)
SOURCE_HINT = "Space select  Enter inspect"
_SETUP = (
    "Local → Read or 6 Briefings → Set up a daily briefing. "
    "Name a Watchlist and choose Add feed. Check now fetches stories. "
    "Review the model, then Generate once or Choose a schedule."
)
_COST = (
    "Review makes no model call. Writing can send titles, links and excerpts to a paid model. "
    "Use live example feeds… offers real feeds and recurring costs."
)
_TIMING = (
    "Missing model? Open Settings → Providers & Models. Return with Ctrl+5.",
    "Sources → Next check shows when a feed refreshes. If checks are off, "
    "select the feed in Sources and use Check now.",
    "Briefings use collected stories. No new items means no model call or new text. "
    "After a successful quiet check, use Schedule briefing → Schedule anyway for future arrivals.",
    "Schedules run while the app is open. Daily at a local time keeps your chosen hour "
    "and time zone (e.g. 08:00 America/Los_Angeles), even after manual runs. "
    "Reopen later that day to catch up once. Older days are skipped.",
    "Rolling interval → Every 24 hours counts from the latest attempt or completion, "
    "including manual, quiet and failed attempts. With no history, writing can use quota immediately.",
    "Ctrl+7 → Manage briefings → Open latest or Edit schedule. "
    "Library Reports shows saved text across lists.",
    "Turn off briefing keeps history and feed checks. In Sources press Enter on a feed "
    "to open Inspector → Pause feed checks. Review all lists sharing it. "
    "If hidden, try 100×42 and reopen the Inspector.",
    "F4 Settings → Domain Defaults → Schedules controls scheduled writing across all lists.",
)
_SECTIONS = "1=Read 2=Sources 3=Runs 4=Rules 5=Notifications 6=Briefings 7=Overview"
_READER = (
    ("j/k", "Move between items"),
    ("Space", "Next unread"),
    ("m / s / o", "Toggle read / star / open in browser"),
    ("a / u", "Mark matching unread as read / undo"),
    ("/", "Search"),
    ("Esc", "Back to the list on a narrow screen"),
    ("Filter", "Ignored: restore an item. Arrivals: by date received"),
    ("r", "Refresh all"),
    ("Z", "Article Focus"),
)


def source_table_focused(section: str, focused: object) -> bool:
    """Whether the current focus enables source membership commands."""
    return (
        section == "sources"
        and isinstance(focused, DataTable)
        and focused.id == "sources-table"
    )


def watchlists_help(section: str, focused: object) -> WorkbenchHelpPanel:
    """Build the F1 panel before the modal takes focus."""
    shortcuts = (("n", "New source"), ("?", "Quick help"))
    notes = (_SETUP, _COST, _SECTIONS)
    if section == "artifacts":
        notes += _TIMING
        shortcuts = (("t", "Focus schedule from citations"),) + shortcuts
    if source_table_focused(section, focused):
        notes += ("Click a checkbox to select. Click a name to focus the row.",)
        shortcuts = SOURCE_SHORTCUTS + shortcuts
    elif section == "items":
        shortcuts = _READER + shortcuts
    return WorkbenchHelpPanel(
        WorkbenchHelpState(
            route_id="watchlists_collections",
            title="Watchlists",
            notes_heading="First briefing",
            notes=notes,
            shortcuts=shortcuts
            + (
                ("c / p", "Check now / preview source"),
                ("d", "Delete / ignore"),
                ("F6", "Move between panes and grips"),
                ("z", "Toggle focused side pane"),
                ("[ / ]", "Scope (navigation) / Details (Inspector)"),
            ),
        )
    )


def quick_help(section: str, focused: object) -> str:
    """Summarize the active commands for the question-mark shortcut."""
    if section == "artifacts":
        return (
            "Sources → Next check shows when feeds refresh. Use Schedule briefing "
            "or Edit schedule for text. F1 for timing and Library Reports."
        )
    keys = (
        " ".join(f"{key}={label}" for key, label in SOURCE_SHORTCUTS)
        if source_table_focused(section, focused)
        else "Read: j/k=move space=next-unread m=read/unread s=star o=open "
        "a=mark-matching-read u=undo /=search r=refresh-all Esc=back to list"
    )
    return (
        f"{_SETUP}\n{_SECTIONS} | n=new d=delete/ignore c=check p=preview ?=help | "
        f"{keys} | z=toggle focused side pane Z=Article Focus (Read only) "
        "[=Scope (navigation) ]=Details (Inspector)"
    )


class WatchlistsSourceSelectionCommandProvider(Provider):
    """Expose source-selection commands only while their table owns focus."""

    def commands(self) -> tuple[tuple[str, Callable[[], None], str], ...]:
        screen = self.screen
        if type(screen).__name__ != "WatchlistsCollectionsScreen":
            return ()
        if not source_table_focused(screen.active_section, screen.focused):
            return ()
        return (
            (
                "Sources: Toggle highlighted source",
                screen.action_toggle_focused_source_selection,
                "Toggle the highlighted source (Space)",
            ),
            (
                "Sources: Extend selection up",
                screen.action_extend_source_selection_up,
                "Extend or contract the anchored range (Shift+Up)",
            ),
            (
                "Sources: Extend selection down",
                screen.action_extend_source_selection_down,
                "Extend or contract the anchored range (Shift+Down)",
            ),
            (
                "Sources: Toggle visible sources",
                screen.action_toggle_visible_source_selection,
                "Select or clear filtered rows while preserving hidden selections (v)",
            ),
            (
                "Sources: Clear selected sources",
                screen.action_clear_source_selection,
                "Clear visible and hidden selected sources (x)",
            ),
        )

    async def discover(self) -> Hits:
        for label, callback, help_text in self.commands():
            yield Hit(1.0, label, callback, help=help_text)

    async def search(self, query: str) -> Hits:
        matcher = self.matcher(query)
        for label, callback, help_text in self.commands():
            score = matcher.match(label)
            if score > 0:
                yield Hit(
                    score,
                    matcher.highlight(label),
                    callback,
                    help=help_text,
                )


class WatchlistsNavigationProvider(WatchlistsSourceSelectionCommandProvider):
    """Find every section by name, including the former Artifacts label."""

    def commands(self) -> tuple[tuple[str, Callable[[], None], str], ...]:
        return tuple(
            (
                f"Watchlists: {label}" + (" (Artifacts)" if key == "artifacts" else ""),
                partial(self.screen.action_switch_section, key),
                f"Open {label} ({number})",
            )
            for number, (key, label) in enumerate(SECTIONS, 1)
        )
