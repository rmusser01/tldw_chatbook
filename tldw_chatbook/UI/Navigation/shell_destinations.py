"""Master shell destination metadata and route compatibility helpers."""

from __future__ import annotations

from collections.abc import Callable, Iterable, Iterator
from dataclasses import dataclass
from types import MappingProxyType
from typing import Mapping

from tldw_chatbook.Constants import LIBRARY_NAV_CONTEXT_MODE


@dataclass(frozen=True)
class ShellDestination:
    destination_id: str
    label: str
    primary_route: str
    purpose: str
    tooltip: str
    legacy_routes: tuple[str, ...] = ()
    related_routes: tuple[str, ...] = ()
    palette_aliases: tuple[str, ...] = ()
    full_label: str | None = None
    navigation_priority: int = 50

    @property
    def accessible_label(self) -> str:
        return self.full_label or self.label


@dataclass(frozen=True)
class ResolvedShellRoute:
    destination_id: str
    canonical_route: str
    requested_route: str


def iter_navigation_palette_commands(
    tab_ids: Iterable[str],
    tab_command: Callable[[str], tuple[str, str, str]],
    *,
    is_web: bool,
) -> Iterator[tuple[str, str, str]]:
    """Yield navigation commands for the current application surface."""
    yield from map(tab_command, tab_ids)
    if not is_web:
        yield (
            "Open Local Files",
            "local_files",
            "Search and ask about files in an indexed Workspace folder",
        )


SHELL_DESTINATION_ORDER: tuple[ShellDestination, ...] = (
    ShellDestination(
        "home",
        "Home",
        "home",
        "Dashboard, notifications, status, and next actions.",
        "Open dashboard, notifications, and active work.",
        navigation_priority=10,
    ),
    ShellDestination(
        "console",
        "Console",
        "chat",
        "Live agent conversations, approvals, tools, RAG, and runs.",
        "Open the live agent Console.",
        # "coding" is retired as a standalone screen; old links land on Console.
        ("chat", "coding"),
        navigation_priority=20,
    ),
    ShellDestination(
        "library",
        "Library",
        "library",
        "Workspaces, source material, imports, notes, media, conversations, Study, flashcards, quizzes, and Search/RAG.",
        "Browse Workspaces, imports, notes, media, Study, flashcards, quizzes, search, and source material.",
        (
            "notes",
            "media",
            "ingest",
            "search",
            "conversation",
            "study",
            "chunking_lab",
            "prompts",
            "skills",
            "artifacts",
            "chatbooks",
        ),
        navigation_priority=30,
    ),
    ShellDestination(
        "personas",
        # A roleplay-first newcomer finds characters from this label, so it has
        # to be readable cold. "RP&CD" could only be decoded after navigating
        # here and reading the screen title -- i.e. after already guessing right.
        # F-034: "Roleplay" is the one public name everywhere (nav, header,
        # palette); the long "Roleplay & Chat Dictionaries" form is retired.
        "Roleplay",
        "personas",
        "Characters, AI assistant profiles, dictionaries, and lore.",
        "Manage characters, AI personas, text replacements, and lore books.",
        ("ccp", "conversations_characters_prompts", "characters", "roleplay"),
        palette_aliases=("assistant profiles", "AI personas"),
        full_label="Roleplay",
    ),
    ShellDestination(
        "watchlists_collections",
        "Watchlists",
        "watchlists_collections",
        "Monitored sources, runs, alerts, and recovery.",
        "Open Watchlists for monitored sources, runs, alerts, and recovery.",
        ("subscriptions", "subscription"),
        full_label="Watchlists",
        navigation_priority=40,
    ),
    ShellDestination(
        "schedules",
        "Schedules",
        "schedules",
        "When scheduled tasks fire and recurring questions run.",
        "Manage run timing, triggers, and recovery.",
    ),
    ShellDestination(
        "workflows",
        "Workflows",
        "workflows",
        "Reusable procedures, recipes, dry-runs, and outputs.",
        "Build and launch repeatable agent workflows.",
    ),
    ShellDestination(
        "acp",
        "ACP",
        "acp",
        "Agent Client Protocol agents, sessions, runtimes, diffs, and terminals.",
        "Manage ACP agents and sessions.",
    ),
    ShellDestination(
        "lab",
        "Lab",
        "llm",
        "Models, speech, and evaluation runs.",
        "Manage models, speech, and evaluation runs.",
        ("llm_management", "stts", "evals"),
        navigation_priority=45,
    ),
    ShellDestination(
        "logs",
        "Logs",
        "logs",
        "Application logs and diagnostics.",
        "View application logs and diagnostics.",
    ),
    ShellDestination(
        "settings",
        "Settings",
        "settings",
        "Global app preferences, appearance, accounts, and storage.",
        "Configure application preferences.",
        ("stats",),
        palette_aliases=("tools", "mcp", "tool settings"),
    ),
    ShellDestination(
        "research",
        "Research",
        "research_workspace",
        "Grounded workspaces and durable research-run observation.",
        "Open Research Workspace for grounded research and research runs.",
        related_routes=("research",),
        palette_aliases=(
            "research workspace",
            "research runs",
            "research sessions",
            "deep research",
            "notebook",
        ),
        navigation_priority=35,
    ),
    ShellDestination(
        "meetings",
        "Meetings",
        "meetings",
        "Record a call or a room with a live labelled transcript, then file it in the Library.",
        "Record and transcribe a meeting.",
        palette_aliases=("meeting", "record", "transcribe"),
        navigation_priority=75,
    ),
    ShellDestination(
        "plugins",
        "Plugins",
        "plugins",
        "Installed plugins, source-qualified browsing, and marketplaces.",
        "Browse plugins and inspect device installation and workspace activation.",
        palette_aliases=("marketplaces", "plugin repositories"),
    ),
    ShellDestination(
        "kanban",
        "Kanban",
        "kanban",
        "A keyboard-first kanban board of columns and cards over the local Kanban store.",
        "Open the kanban board.",
        palette_aliases=("board", "kanban board"),
        navigation_priority=80,
    ),
    ShellDestination(
        "writing",
        "Writing",
        "writing",
        "Distractionless two-mode prose editor with outline and minimal assistant.",
        "Open the Writing harness.",
        palette_aliases=("manuscript", "chapters", "scenes", "prose"),
        navigation_priority=45,
    ),
    ShellDestination(
        "calendar",
        "Calendar",
        "calendar",
        "Agenda and week calendar over local events, tasks, scheduled runs, and CalDAV calendars.",
        "Open Calendar.",
        palette_aliases=("agenda", "week", "events", "caldav"),
        navigation_priority=78,
    ),
)

_BY_DESTINATION_ID: Mapping[str, ShellDestination] = {
    destination.destination_id: destination for destination in SHELL_DESTINATION_ORDER
}

# Shortcut ownership is a destination contract, not a position in the
# navigation strip. New destinations therefore cannot silently reassign an
# established shortcut by changing ``SHELL_DESTINATION_ORDER``.
# task-32458 (explicit reassignment, not a silent one): the shortcut set
# follows one left-to-right keyboard walk so the strip reads in order --
# ctrl+1..ctrl+9, ctrl+0 across the number row for the first ten
# destinations, then the F-row from its left end (f2, f3, f4, f5, then f7)
# for the rest, because f1 (Help) and f6 (Next Pane) are reserved
# app-globals (ADR-299). Higher F-keys read as an arbitrary jump: the old
# f7..f11 tail scanned as "9, 0, 7, 8, 9, 10, 11" with F10/F11 stranded
# mid-strip. Any change here must update the strip ORDER in lockstep so
# position and shortcut stay aligned. ADR-172 retires the permanent Artifacts
# entry while preserving its Ctrl+6 compatibility binding and every other slot;
# ADR-240 does the same for the MCP destination and Ctrl+9.
SHELL_DESTINATION_SHORTCUTS: Mapping[str, str] = MappingProxyType(
    {
        "home": "ctrl+1",
        "console": "ctrl+2",
        "library": "ctrl+3",
        "personas": "ctrl+4",
        "watchlists_collections": "ctrl+5",
        "schedules": "ctrl+7",
        "workflows": "ctrl+8",
        "acp": "ctrl+0",
        "lab": "f2",
        "logs": "f3",
        "settings": "f4",
        "research": "f5",
        "meetings": "f7",
        "plugins": "f8",
        "kanban": "f9",
        "writing": "f10",
        "calendar": "f11",
    }
)

# ADR-172: a retained hotkey for the retired route, outside permanent navigation.
ARTIFACTS_COMPATIBILITY_SHORTCUT = "ctrl+6"

# ADR-240: retained hotkey for the retired MCP destination, now a
# Settings > Tools & MCP deep-link outside permanent navigation.
MCP_COMPATIBILITY_SHORTCUT = "ctrl+9"

_ROUTABLE_LEGACY_ROUTES = {
    "chunking_lab",
    "chat",
    "notes",
    "media",
    "ingest",
    "search",
    "conversation",
    "study",
    "chatbooks",
    "subscriptions",
    "tools_settings",
    # ADR-240: the MCP destination retired into Settings > Tools & MCP;
    # the legacy "mcp" route id stays routable as its own canonical route,
    # mirroring "tools_settings".
    "mcp",
    "stts",
    "evals",
    "stats",
    # Personas "prompts" mode chip retirement (Task 7): keep the legacy
    # route id as its own canonical route under Library, mirroring "notes".
    "prompts",
    # Standalone Skills tab retirement (Skills sub-project Task 5): keep
    # the legacy route id as its own canonical route under Library,
    # mirroring "notes"/"prompts" above.
    "skills",
}

_CANONICAL_ROUTE_OVERRIDES = {
    "subscription": "subscriptions",
    "llm_management": "llm",
}

_ROUTE_MAP: dict[str, ResolvedShellRoute] = {}

for destination in SHELL_DESTINATION_ORDER:
    _ROUTE_MAP[destination.primary_route] = ResolvedShellRoute(
        destination.destination_id,
        destination.primary_route,
        destination.primary_route,
    )
    if destination.destination_id not in destination.related_routes:
        _ROUTE_MAP[destination.destination_id] = ResolvedShellRoute(
            destination.destination_id,
            destination.primary_route,
            destination.destination_id,
        )
    for related_route in destination.related_routes:
        _ROUTE_MAP[related_route] = ResolvedShellRoute(
            destination.destination_id,
            related_route,
            related_route,
        )
    for legacy_route in destination.legacy_routes:
        canonical_route = _CANONICAL_ROUTE_OVERRIDES.get(
            legacy_route,
            legacy_route
            if legacy_route in _ROUTABLE_LEGACY_ROUTES
            else destination.primary_route,
        )
        _ROUTE_MAP[legacy_route] = ResolvedShellRoute(
            destination.destination_id,
            canonical_route,
            legacy_route,
        )


# ADR-172: preserve both public routes while Library owns browse navigation.
_ROUTE_MAP["artifacts"] = ResolvedShellRoute("library", "library", "artifacts")
_ROUTE_MAP["chatbooks"] = ResolvedShellRoute("library", "chatbooks", "chatbooks")

# ADR-240: the MCP destination retired into Settings > Tools & MCP; both
# public route ids resolve onto the Settings destination.
_ROUTE_MAP["mcp"] = ResolvedShellRoute("settings", "settings", "mcp")
_ROUTE_MAP["tools_settings"] = ResolvedShellRoute(
    "settings", "settings", "tools_settings"
)

# Legacy alias routes that need a default navigation context applied
# when navigated to directly (bare ``NavigateToScreen(route)``, no
# explicit context supplied). Mirrors how ``open_notes_workspace`` builds
# ``{LIBRARY_NAV_CONTEXT_MODE: "notes"}`` for the retired standalone
# Notes tab -- except "prompts" (the retired Personas "prompts" mode
# chip, Task 7), "skills" (the retired standalone Skills tab, Skills
# sub-project Task 5), "search" (the retired standalone Search
# screen, RAG UX v2 PR-1 Task 1), and "media" (the retired standalone
# Media Library screen, task-2851) have no dedicated re-entry action to
# carry that context, so the bare alias route itself must supply it here.
# The retired Customize screen folds into Settings > Theme.
LEGACY_ROUTE_NAV_CONTEXTS: dict[str, dict[str, str]] = {
    "artifacts": {LIBRARY_NAV_CONTEXT_MODE: "artifacts-all"},
    "prompts": {LIBRARY_NAV_CONTEXT_MODE: "prompts"},
    "skills": {LIBRARY_NAV_CONTEXT_MODE: "skills"},
    "search": {LIBRARY_NAV_CONTEXT_MODE: "search"},
    "media": {LIBRARY_NAV_CONTEXT_MODE: "media"},
    "customize": {"category": "theme"},
    # ADR-240: the MCP destination folds into Settings > Tools & MCP.
    "mcp": {"category": "tools"},
    "tools_settings": {"category": "tools"},
}


def get_shell_destination(destination_id: str) -> ShellDestination:
    return _BY_DESTINATION_ID[destination_id]


def registered_shell_route_ids() -> tuple[str, ...]:
    """Return all shell route ids and aliases known to the destination model.

    Returns:
        Sorted route IDs and compatibility aliases that resolve in the shell.
    """

    return tuple(sorted(_ROUTE_MAP))


def resolve_shell_route(route: str) -> ResolvedShellRoute:
    return _ROUTE_MAP.get(route, ResolvedShellRoute(route, route, route))
