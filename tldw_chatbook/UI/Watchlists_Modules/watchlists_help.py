"""Watchlists hints shared by the footer, source table and help surfaces."""

from __future__ import annotations

from textual.widgets import DataTable

from ..Workbench.help import WorkbenchHelpPanel, WorkbenchHelpState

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
    "Name a Watchlist and add feeds. Check now fetches items. "
    "Generate first briefing writes one summary and may use paid quota."
)
_TIMING = (
    "Sources → Next check shows when feeds refresh. Briefings use collected items.",
    "Schedule briefing or Edit schedule sets the next attempt. "
    "Schedules run while the app is open.",
    "Daily at a local time keeps your chosen time zone and can catch up once "
    "that day. Rolling interval (e.g. Every 24 hours) counts from the latest "
    "attempt or completion, including manual runs.",
    "F4 Settings → Domain Defaults → Schedules controls all lists. "
    "Turn off briefing stops one list and keeps feed checks and history.",
    "Open latest reads the last written text. Ctrl+7 → Library Reports "
    "shows briefings across Watchlists.",
)
_SECTIONS = "1=Read 2=Sources 3=Runs 4=Rules 5=Notifications 6=Briefings 7=Overview"
_READER = (
    ("j/k", "Move between items"),
    ("Space", "Next unread"),
    ("l", "Listen to the open article"),
    ("m / s / o", "Toggle read / star / open in browser"),
    ("a / u", "Mark all read / undo"),
    ("/", "Search"),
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


def watchlists_help(
    section: str, focused: object, can_listen: bool = False
) -> WorkbenchHelpPanel:
    """Build the F1 panel before the modal takes focus."""
    shortcuts = (("n", "New source"), ("?", "Quick help"))
    notes = (_SETUP, _SECTIONS)
    if section == "artifacts":
        notes += _TIMING
    if source_table_focused(section, focused):
        notes += ("Click a checkbox to select. Click a name to focus the row.",)
        shortcuts = SOURCE_SHORTCUTS + shortcuts
    elif section == "items":
        reader = tuple(row for row in _READER if can_listen or row[0] != "l")
        shortcuts = reader + shortcuts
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
                ("z", "Toggle focused side pane"),
                ("[ / ]", "Navigation / Inspector"),
            ),
        )
    )


def quick_help(section: str, focused: object, can_listen: bool = False) -> str:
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
        + ("l=listen " if can_listen else "")
        + "a=mark-all-read u=undo /=search r=refresh-all"
    )
    return (
        f"{_SETUP}\n{_SECTIONS} | n=new d=delete/ignore c=check p=preview ?=help | "
        f"{keys} | z=toggle focused side pane Z=Article Focus (Read only) "
        "[=Navigation ]=Inspector | Reader is permanent"
    )
