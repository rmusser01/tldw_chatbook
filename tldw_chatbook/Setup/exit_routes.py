"""Where finishing or leaving setup may land: a typed route table and its admission.

TASK-34100.20 AC#6 (ADR-217, spec §4.7, §8.1). The wizard dismisses with
``{"completed", "exit_route", "exit_context"}``. ``admit_exit_route`` judges
that payload against ``EXIT_ROUTES`` and returns one of three answers:

- ``ExitNavigate(tab, screen_context, completed)``: open ``tab`` with
  ``screen_context``. The table, never the payload, fixes the destination
  context (Library Import, a new note); only the Settings route takes one
  value from the payload, a category from
  ``REQUIRED_STEP_MANUAL_SETTINGS_CATEGORIES``.
- ``ExitCatalogRefresh()``: setup completed with no route; refresh the model
  catalogs only.
- ``ExitRefused(reason)``: anything else, with a stable reason id. The caller
  logs it through ``describe_refused_exit``; nothing is dropped silently.

``TldwCli._continue_first_run_wizard_result`` in app.py executes the answer
(the deferred focus request, the same-Console return, navigation and the
catalog refresh): those touch the app, this module does not.

Table shape (for TASK-34100.15's setup registry, and the routes TASK-34100.23
and .25 add): one frozen ``ExitRoute`` per route id, keyed by the id the
wizard sends (``None`` for "no route"); each row names its destination tab,
the ``completed`` value it requires, its context rule (``"absent"``,
``"none"`` or ``"settings_category"``) and the fixed destination context. Pure data, no
Textual, so a registry can read it without loading the wizard.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Literal, Union

from tldw_chatbook.Constants import (
    LIBRARY_NAV_CONTEXT_INGEST,
    LIBRARY_NAV_CONTEXT_NOTES_CREATE,
    TAB_CHAT,
    TAB_HOME,
    TAB_LIBRARY,
    TAB_SETTINGS,
)
from tldw_chatbook.Setup.tracks import (
    STEP_APPEARANCE,
    STEP_MODEL,
    STEP_PROTECT,
    STEP_PROVIDER,
    STEP_SPEECH,
    STEP_SUMMARY,
    STEP_TOOLS,
    STEP_VOICE,
    STEP_WELCOME,
)

REQUIRED_STEP_MANUAL_SETTINGS_CATEGORIES: Mapping[str, str] = {
    STEP_WELCOME: "diagnostics",
    STEP_PROVIDER: "providers-models",
    STEP_MODEL: "providers-models",
    STEP_VOICE: "speech-tts",
    STEP_SPEECH: "speech-tts",
    STEP_TOOLS: "advanced-config",
    STEP_APPEARANCE: "appearance",
    STEP_PROTECT: "privacy-security",
    STEP_SUMMARY: "diagnostics",
}

#: Summary's "Write your first note" exit (task-32140). Not a tab id: the
#: table sends it to TAB_LIBRARY with the new-note context.
#: ``first_run_summary_step.EXIT_ROUTE_LIBRARY_NOTES`` holds the same value
#: until TASK-34100.20's step-host slice removes that copy.
EXIT_ROUTE_LIBRARY_NOTES = "library_notes"

ExitContextRule = Literal["absent", "none", "settings_category"]

#: Longest route id a diagnostic repeats.
_MAX_LOGGED_ROUTE_CHARS = 64


@dataclass(frozen=True, slots=True)
class ExitRoute:
    """One admissible exit: the wizard's route id and where it lands.

    Attributes:
        route_id: The ``exit_route`` value the wizard sends (None: no route).
        destination: The tab to open, or None for a catalog refresh only.
        requires_completed: The ``completed`` value the payload must carry.
        context_rule: ``"absent"`` (no context at all), ``"none"`` (no
            context, or an empty dict) or ``"settings_category"`` (exactly
            ``{"category": <known>}``).
        screen_context: The fixed destination context the table supplies.
    """

    route_id: str | None
    destination: str | None
    requires_completed: bool
    context_rule: ExitContextRule = "none"
    screen_context: Mapping[str, object] = field(
        default_factory=lambda: MappingProxyType({})
    )


EXIT_ROUTES: Mapping[str | None, ExitRoute] = MappingProxyType(
    {
        # Dev parity: "no route" takes no context at all, not even the empty
        # dict the tab routes accept (review g08-r1-06).
        None: ExitRoute(None, None, requires_completed=True, context_rule="absent"),
        TAB_CHAT: ExitRoute(TAB_CHAT, TAB_CHAT, requires_completed=True),
        TAB_HOME: ExitRoute(TAB_HOME, TAB_HOME, requires_completed=True),
        # A required step's "set this up in Settings" exit leaves setup
        # unfinished, so it alone carries completed=False.
        TAB_SETTINGS: ExitRoute(
            TAB_SETTINGS,
            TAB_SETTINGS,
            requires_completed=False,
            context_rule="settings_category",
        ),
        # task-32072: "Add your first document" always means Import.
        TAB_LIBRARY: ExitRoute(
            TAB_LIBRARY,
            TAB_LIBRARY,
            requires_completed=True,
            screen_context=MappingProxyType({LIBRARY_NAV_CONTEXT_INGEST: True}),
        ),
        # task-32140: "Write your first note".
        EXIT_ROUTE_LIBRARY_NOTES: ExitRoute(
            EXIT_ROUTE_LIBRARY_NOTES,
            TAB_LIBRARY,
            requires_completed=True,
            screen_context=MappingProxyType({LIBRARY_NAV_CONTEXT_NOTES_CREATE: True}),
        ),
    }
)


@dataclass(frozen=True, slots=True)
class ExitNavigate:
    """Open ``tab`` with ``screen_context``; ``completed`` as the payload said."""

    tab: str
    screen_context: dict[str, object]
    completed: bool


@dataclass(frozen=True, slots=True)
class ExitCatalogRefresh:
    """Setup completed without a route: refresh the model catalogs only."""


@dataclass(frozen=True, slots=True)
class ExitRefused:
    """The payload is not admissible; ``reason`` is a stable id for the log."""

    reason: str


ExitAdmission = Union[ExitNavigate, ExitCatalogRefresh, ExitRefused]


def _context_refusal(route: ExitRoute, context: object) -> str | None:
    if route.context_rule == "absent":
        return None if context is None else "unexpected_context"
    if route.context_rule == "none":
        if context is None or (type(context) is dict and not context):
            return None
        return "unexpected_context"
    if type(context) is not dict or set(context) != {"category"}:
        return "malformed_context"
    category = context.get("category")
    if type(category) is not str:
        return "malformed_context"
    if category not in set(REQUIRED_STEP_MANUAL_SETTINGS_CATEGORIES.values()):
        return "unknown_settings_category"
    return None


def admit_exit_route(
    route_id: object, *, completed: object, context: object
) -> ExitAdmission:
    """Judge a wizard result's exit payload against ``EXIT_ROUTES``.

    Args:
        route_id: The result's ``exit_route``.
        completed: The result's ``completed``.
        context: The result's ``exit_context``.

    Returns:
        ``ExitNavigate``, ``ExitCatalogRefresh`` or ``ExitRefused``.
    """
    if route_id is not None and type(route_id) is not str:
        return ExitRefused("route_not_a_string")
    route = EXIT_ROUTES.get(route_id)
    if route is None:
        return ExitRefused("unknown_route")
    if completed is not route.requires_completed:
        return ExitRefused("completed_mismatch")
    refusal = _context_refusal(route, context)
    if refusal is not None:
        return ExitRefused(refusal)
    if route.destination is None:
        return ExitCatalogRefresh()
    screen_context = dict(route.screen_context)
    if route.context_rule == "settings_category":
        screen_context["category"] = context["category"]  # type: ignore[index]
    return ExitNavigate(route.destination, screen_context, completed=route.requires_completed)


def describe_refused_exit(route_id: object, refused: ExitRefused) -> str:
    """The diagnostic for a refused exit: the route's type, id and the reason.

    Never the context: it can carry whatever the wizard put there. A route id
    is repeated only when it is a string, cut to 64 characters.

    Args:
        route_id: The refused result's ``exit_route``.
        refused: The admission's refusal.

    Returns:
        One log line.
    """
    shown = (
        repr(route_id[:_MAX_LOGGED_ROUTE_CHARS]) if type(route_id) is str else "None"
    )
    return (
        "First-run setup exit refused "
        f"(route_type={type(route_id).__name__}, route={shown}, reason={refused.reason})"
    )
