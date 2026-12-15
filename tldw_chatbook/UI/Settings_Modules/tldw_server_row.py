"""Settings ▸ Overview's "tldw server" row (TASK-34100.18).

The row says whether chatbook uses a tldw server (spec D3 part 5): its words
come from ``runtime_policy.server_row.present_server_row``, the presenter the
setup Summary paints too, read from the runtime-source owner at every paint
(ADR-033). Its button is the one runtime-source control Settings has: it
keeps the id ``settings-switch-runtime-source``, its handler and the
``ServerSwitchModal`` flow, and moved here from "Advanced / Diagnostics",
where it sat collapsed.

A server in use with no fresh reachability answer reads ``<host> —
checking…`` while :func:`check_server_reachability` runs the existing
capability refresh; the row is repainted from the state that refresh
commits. The row is checked when Overview opens, when Settings comes back
from a dialog (the 5-minute policy window is evaluated then), and after every
committed switch (``SettingsScreen.handle_runtime_backend_changed``).

A repaint updates the row's text and its button's label in place rather than
rebuilding the region: the button usually holds focus right after the switch
dialog closes, and a rebuild would remove the focused control (TASK-39169).
"""

from __future__ import annotations

from functools import partial
from typing import TYPE_CHECKING, Any

from loguru import logger
from textual.app import ComposeResult
from textual.containers import Horizontal
from textual.css.query import QueryError
from textual.widgets import Button, Static

if TYPE_CHECKING:
    from ...runtime_policy.server_row import ServerRow
    from ..Screens.settings_screen import SettingsScreen

#: The row's Static (``settings-overview-<key>``, as every Overview row's id).
ROW_ID = "settings-overview-tldw-server"
#: The row's own region: the Static and its action row.
REGION_ID = "settings-overview-tldw-server-row"
#: The moved control's id, kept from "Advanced / Diagnostics" (AC#3).
BUTTON_ID = "settings-switch-runtime-source"
#: One reachability check at a time per Settings screen.
CHECK_GROUP = "settings-tldw-server-check"
_TOOLTIP = "Choose local-only or bind a tldw server as the runtime source."


def current_row(screen: SettingsScreen) -> ServerRow:
    """The row as the runtime-source owner says it is now.

    Args:
        screen: The Settings screen (its app's runtime policy and config).

    Returns:
        The presenter's row for the current runtime-source state.
    """
    from datetime import datetime, timezone

    from ...runtime_policy.server_row import present_server_row

    try:
        app_config = screen.app_instance.app_config
    except AttributeError:
        app_config = None
    return present_server_row(
        screen._runtime_source_state(), app_config, now=datetime.now(timezone.utc)
    )


def _row_text(row: ServerRow) -> str:
    """"tldw server: <value>", folded as every Overview row is (task-1583)."""
    from ...runtime_policy.server_row import SERVER_ROW_LABEL
    from ..Screens.settings_screen import _fold_long_tokens

    return f"{SERVER_ROW_LABEL}: {_fold_long_tokens(row.value)}"


def compose_region(screen: SettingsScreen) -> ComposeResult:
    """Yield the row's own region for Overview's primary list.

    Args:
        screen: The Settings screen composing Overview.

    Returns:
        The region holding the row and its button.
    """
    from ..Screens.settings_screen import SettingsRegion

    # h-auto: a Vertical's default height is 1fr, which took the rest of the
    # detail pane and pushed Storage & privacy below an empty band.
    yield SettingsRegion(partial(_compose_row, screen), id=REGION_ID, classes="h-auto")


def _compose_row(screen: SettingsScreen) -> ComposeResult:
    row = current_row(screen)
    yield Static(_row_text(row), id=ROW_ID, classes="settings-detail-row", markup=False)
    with Horizontal(classes="settings-action-row"):
        yield Button(row.button_label, id=BUTTON_ID, tooltip=_TOOLTIP)
    if row.check_due:
        # Started once the region is up, as Overview opens.
        screen.call_after_refresh(start_check, screen)


def repaint(screen: SettingsScreen, *, after_switch: bool = False) -> None:
    """Repaint the row in place, and start a reachability check when due.

    Args:
        screen: The Settings screen.
        after_switch: A switch just committed: a server now in use is checked
            again even when an answer under 5 minutes old stands, and a check
            begun before the switch (it answers for the old binding) is
            restarted.
    """
    try:
        static = screen.query_one(f"#{ROW_ID}", Static)
        button = screen.query_one(f"#{BUTTON_ID}", Button)
    except QueryError:
        return  # Overview is not showing; it composes the current row.
    row = current_row(screen)
    static.update(_row_text(row))
    if str(button.label) != row.button_label:
        button.label = row.button_label
        # Button does not re-measure for a new label: without this the
        # longer one painted cut to the old width ("Connect a tldw").
        button.refresh(layout=True)
    if row.check_due or (after_switch and row.in_use):
        start_check(screen, restart=after_switch)


def start_check(screen: SettingsScreen, *, restart: bool = False) -> None:
    """Run the reachability check unless one is running (or ``restart``).

    Args:
        screen: The Settings screen that owns the worker.
        restart: Cancel a running check and start again.
    """
    if not screen.is_attached:
        return
    running = any(
        worker.group == CHECK_GROUP and not worker.is_finished
        for worker in screen.workers
    )
    if running and not restart:
        return
    screen.run_worker(
        _check_then_repaint(screen),
        exclusive=True,
        group=CHECK_GROUP,
        exit_on_error=False,
    )


async def _check_then_repaint(screen: SettingsScreen) -> None:
    await check_server_reachability(screen.app_instance)
    if screen.is_attached:
        # Never starts another check: this worker still counts as running.
        repaint(screen)


async def check_server_reachability(app: Any) -> bool:
    """Run the existing capability refresh: the tldw server row's one check.

    The setup Summary awaits this too (TASK-34100.21), so both surfaces
    measure the server the same way. A coroutine on the event loop, because
    ``RuntimePolicyContext.commit_state`` asserts its owner thread. The
    server client's module costs ~450 ms on its first import (task-285), so
    that import runs on a thread first and the loop never pays it.

    Args:
        app: The running ``TldwCli`` (its ``active_server_capability_service``).

    Returns:
        Whether the refresh ran to its end.
    """
    import asyncio
    from importlib import import_module

    try:
        service = app.active_server_capability_service
    except AttributeError:
        return False
    try:
        await asyncio.to_thread(import_module, "tldw_chatbook.tldw_api")
        await service.refresh()
    except Exception as exc:  # noqa: BLE001 - the row stays "checking"; never crash Settings
        logger.warning(
            "tldw server reachability check failed (exception_category={}).",
            type(exc).__name__,
        )
        return False
    return True


__all__ = [
    "BUTTON_ID",
    "CHECK_GROUP",
    "REGION_ID",
    "ROW_ID",
    "check_server_reachability",
    "compose_region",
    "current_row",
    "repaint",
    "start_check",
]
