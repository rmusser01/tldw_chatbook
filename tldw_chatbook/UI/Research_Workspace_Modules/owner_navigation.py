"""Dispatch Research links to the screens that own them."""

from ...Constants import CONSOLE_NAV_CONTEXT_RESEARCH_WORKSPACE
from ...Research_Workspace.owner_links import (
    RESEARCH_OWNER_LINKS,
    can_open_workspace_in_console,
)
from ..Navigation.main_navigation import NavigateToScreen


def navigate_to_research_owner(screen, action, ref) -> None:
    link = RESEARCH_OWNER_LINKS[action]
    if action not in {"console", "agent-task"}:
        screen.post_message(NavigateToScreen(link.route, dict(link.context)))
        return
    if not can_open_workspace_in_console(ref):
        screen.notify(
            "Choose a Local workspace to open its context in Console.",
            severity="warning",
        )
        return
    if screen.controller.selected_ref != ref:
        return
    # A stand-in for a Console that another window has keeps this for its Retry.
    screen.post_message(
        NavigateToScreen(
            link.route,
            {CONSOLE_NAV_CONTEXT_RESEARCH_WORKSPACE: (ref, action == "agent-task")},
        )
    )
