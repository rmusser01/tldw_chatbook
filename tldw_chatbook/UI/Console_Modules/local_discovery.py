"""Local-server discovery coordinator for the Console first-run setup card."""

from __future__ import annotations

import asyncio
from typing import TYPE_CHECKING

from loguru import logger
from textual.app import ScreenStackError
from textual.css.query import NoMatches, QueryError
from textual.message_pump import NoActiveAppError

from ...Chat import local_server_discovery
from ...Widgets.Console.console_setup_modal import (
    LOCAL_DISCOVERY_PORTS_LABEL,
    ConsoleSetupModal,
)

if TYPE_CHECKING:
    from ..Screens.chat_screen import ChatScreen

_NO_LOCAL_SERVER_NOTICE = (
    f"No local server answered on localhost ({LOCAL_DISCOVERY_PORTS_LABEL}). "
    "Start one or choose Set up provider."
)


def _setup_modal_or_none(screen: ChatScreen) -> ConsoleSetupModal | None:
    try:
        return screen.query_one("#console-setup-modal", ConsoleSetupModal)
    except (NoMatches, QueryError):
        return None


def _next_generation(screen: ChatScreen) -> int:
    generation = int(getattr(screen, "_console_local_discovery_generation", 0)) + 1
    screen._console_local_discovery_generation = generation
    return generation


def maybe_start_local_discovery(screen: ChatScreen, *, manual: bool = False) -> None:
    """Start the local-server discovery worker while the setup card blocks.

    Background mount-time scans stay quiet when nothing answers; explicit
    user-initiated ``Look again`` clicks surface live scanning and empty
    status feedback. Each launch bumps a generation token so worker
    cancellation or a screen-resume scan can never leave the button stuck
    disabled.
    """
    if screen._console_local_discovery_started:
        return
    screen._console_local_discovery_started = True
    generation = _next_generation(screen)
    if manual:
        modal = _setup_modal_or_none(screen)
        if modal is not None:
            modal.set_local_discovery_status(scanning=True)
    screen.run_worker(
        discover_local_servers_for_setup_card(
            screen, manual=manual, generation=generation
        ),
        exclusive=True,
        group="console-local-server-discovery",
    )


async def discover_local_servers_for_setup_card(
    screen: ChatScreen,
    *,
    manual: bool = False,
    generation: int | None = None,
) -> None:
    """Probe localhost servers and surface the first hit on the setup card."""
    if generation is None:
        generation = int(getattr(screen, "_console_local_discovery_generation", 0))
    try:
        discover = screen.app_instance.console_local_server_discovery
    except AttributeError:
        discover = None
    if not callable(discover):
        discover = local_server_discovery.discover_local_servers
    completed_status: tuple[bool, bool] | None = None
    found_server = None
    try:
        # In its own thread and loop, as the switcher's probe: on the UI
        # thread the recovery guard refused every plain launch's only
        # attempt (raw_operation_provenance_invalid), so "Use detected"
        # never appeared (TASK-33008.3).
        servers = tuple(
            await asyncio.to_thread(
                asyncio.run, discover(screen._provider_readiness_app_config())
            )
            or ()
        )
    except Exception:
        logger.debug("Console local-server discovery failed", exc_info=True)
        if manual:
            completed_status = (False, True)
        return
    else:
        if not servers:
            if manual:
                completed_status = (False, True)
                try:
                    screen.app.notify(
                        _NO_LOCAL_SERVER_NOTICE,
                        severity="information",
                        markup=False,
                    )
                except (NoActiveAppError, ScreenStackError):
                    pass
            return
        completed_status = (False, False)
        found_server = servers[0]
    finally:
        current_generation = int(
            getattr(screen, "_console_local_discovery_generation", 0)
        )
        if current_generation == generation:
            modal = _setup_modal_or_none(screen)
            if modal is not None:
                if completed_status is not None:
                    modal.set_local_discovery_status(
                        scanning=completed_status[0],
                        checked_none=completed_status[1],
                    )
                elif getattr(modal, "_local_discovery_scanning", False):
                    # A cancelled manual scan or a replacing auto-scan must
                    # never leave the Look again button stuck disabled.
                    modal.set_local_discovery_status(
                        scanning=False, checked_none=False
                    )
    if found_server is not None:
        current_generation = int(
            getattr(screen, "_console_local_discovery_generation", 0)
        )
        if current_generation == generation:
            screen._console_detected_local_server = found_server
            screen._sync_console_transcript_guidance()
