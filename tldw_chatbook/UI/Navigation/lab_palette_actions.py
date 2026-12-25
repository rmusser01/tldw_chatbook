"""Command-palette shortcuts into Lab tasks (ADR-403).

Each entry navigates, or acts in place when its Lab screen is already open.
None starts a download, recording or model request.
"""

from __future__ import annotations

from textual.app import App
from textual.command import CommandPalette

from ...Constants import (
    LIBRARY_NAV_CONTEXT_INGEST,
    TAB_EVALS,
    TAB_LIBRARY,
    TAB_LLM,
    TAB_SETTINGS,
    TAB_STTS,
)
from .main_navigation import NavigateToScreen
from .screen_registry import resolve_screen_route

_LAB_ACTIONS = {
    "lab_provider": (
        "Connect a provider",
        TAB_SETTINGS,
        {"category": "providers-models"},
    ),
    "lab_endpoint": (
        "Connect an existing llama.cpp server",
        TAB_LLM,
        {"lab_action": "connect"},
    ),
    "lab_install": ("Install a local model", TAB_LLM, {"lab_action": "install"}),
    "lab_transcribe": (
        "Transcribe a file in Library",
        TAB_LIBRARY,
        {LIBRARY_NAV_CONTEXT_INGEST: True},
    ),
    "lab_dictate": ("Dictate live", TAB_STTS, {"view": "dictation"}),
    "lab_generate": ("Generate speech", TAB_STTS, {"view": "playground"}),
    "lab_evals": ("Compare models or review experiments", TAB_EVALS, {}),
}

LAB_PALETTE_ENTRIES: dict[str, tuple[str, str]] = {
    key: (f"Lab: {label}", "Open the task without starting work")
    for key, (label, _, _) in _LAB_ACTIONS.items()
}


def open_lab_action(app: App, action_id: str) -> bool:
    """Open a Lab task, in place when its screen is already showing.

    Navigating to the current screen would rebuild it, which cancels a running
    evaluation and drops unsaved work.

    Args:
        app: Application that owns navigation.
        action_id: Palette action id.

    Returns:
        Whether ``action_id`` named a Lab task.
    """
    if action_id not in _LAB_ACTIONS:
        return False
    _, route, context = _LAB_ACTIONS[action_id]
    screen = app.screen
    if isinstance(screen, CommandPalette):
        screen = app.screen_stack[-2]
    target = resolve_screen_route(route)
    show_task = getattr(screen, "show_lab_task", None)
    if (
        target is not None
        and callable(show_task)
        and getattr(screen, "screen_name", None) == target.screen_name
    ):
        show_task()
        apply_context = getattr(screen, "apply_navigation_context", None)
        if context and callable(apply_context):
            apply_context(dict(context))
        return True
    app.post_message(NavigateToScreen(route, dict(context)))
    return True
