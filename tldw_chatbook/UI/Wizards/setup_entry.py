"""The one guarded way into setup (TASK-34100.10 AC#1, AC#16).

Five places used to push ``FirstRunSetupWizard`` their own way. Only
``app.run_setup_wizard`` refused a second wizard, and it said nothing; the
command palette stacked a second wizard over the first. Settings wired the
public result alias, which dropped ``cancel_to_console``, so cancelling a
re-run opened from Settings ▸ Diagnostics landed on the Console (TASK-31813
had wired that rule on the palette only).

Every entry now calls :func:`open_setup_wizard` with its origin. The origin
decides two things: whether this is the launch's first-run setup or a re-run,
and where cancelling it lands. A first run's cancel (Exit setup, finish later)
lands on the Console with its Get started card. A re-run's cancel returns to
the screen it was opened from: Settings, the screen under the palette, or the
Console whose setup-blocked link ran ``app.run_setup_wizard``.

Imported lazily by each entry, so a normal launch never loads it (ADR-097).
"""

from __future__ import annotations

from functools import partial
from typing import Any, Final

from loguru import logger

#: The launch's own offer (``setup_recovery_action == "offer"``).
ORIGIN_BOOT: Final = "boot"
#: "Continue setup?" -> Resume or Start over.
ORIGIN_RECOVERY: Final = "recovery"
#: Settings ▸ Diagnostics ▸ Run Setup Wizard.
ORIGIN_SETTINGS: Final = "settings"
#: Command palette: "Setup: Run setup wizard…".
ORIGIN_PALETTE: Final = "palette"
#: ``app.run_setup_wizard``: the Console's setup-blocked link and any other
#: surface that renders it as an action link.
ORIGIN_ACTION: Final = "action"

FIRST_RUN_ORIGINS: Final = frozenset({ORIGIN_BOOT, ORIGIN_RECOVERY})
RERUN_ORIGINS: Final = frozenset({ORIGIN_SETTINGS, ORIGIN_PALETTE, ORIGIN_ACTION})

#: What a second request says while a wizard is open.
SETUP_ALREADY_OPEN: Final = "Setup is already open."
#: What an origin that catches says when the wizard cannot be built.
SETUP_COULD_NOT_OPEN: Final = (
    "Setup could not open. Try again from Settings ▸ Diagnostics ▸ Run Setup Wizard."
)

_WIZARD_SCREEN_NAME: Final = "FirstRunSetupWizard"


def open_wizard(app: Any) -> Any | None:
    """The setup wizard on ``app``'s screen stack, if one is open.

    Matched by class name, as the boot guard does, so asking never imports
    the wizard module.

    Args:
        app: The running app (or a stand-in with a ``screen_stack``).

    Returns:
        The open wizard screen, or None.
    """
    try:
        stack = app.screen_stack
    except AttributeError:  # a stand-in app without a screen stack
        return None
    for screen in stack or ():
        if type(screen).__name__ == _WIZARD_SCREEN_NAME:
            return screen
    return None


def open_setup_wizard(app: Any, *, origin: str, resume_draft: Any = None) -> bool:
    """Open setup from ``origin``, unless a wizard is already open.

    A second request leaves the open wizard as the active screen (it already
    has focus once the palette or link that asked has closed) and says
    "Setup is already open." A wizard that cannot be built is caught here,
    logged by origin and error type and toasted once, for the re-run origins
    and for boot, whose launch screen then stays with the toast's way back
    (code review 2026-11-28: Settings and boot used to close the app). Only
    recovery lets the error through: its worker reports it and re-offers.

    Args:
        app: The running ``TldwCli``.
        origin: One of the ``ORIGIN_*`` constants.
        resume_draft: The saved draft to resume (recovery origin only).

    Returns:
        True when a wizard was pushed; False when one was already open or
        could not be built.

    Raises:
        ValueError: For an unknown origin, or a draft outside recovery.
        Exception: Whatever building the wizard raised, recovery origin only.
    """
    if origin not in FIRST_RUN_ORIGINS | RERUN_ORIGINS:
        raise ValueError(f"unknown setup origin: {origin!r}")
    if resume_draft is not None and origin != ORIGIN_RECOVERY:
        raise ValueError("only the recovery origin resumes a draft")
    if open_wizard(app) is not None:
        app.notify(SETUP_ALREADY_OPEN)
        return False

    try:
        from tldw_chatbook.UI.Wizards.FirstRunSetupWizard import FirstRunSetupWizard

        if origin in FIRST_RUN_ORIGINS:
            wizard = FirstRunSetupWizard(app, resume_draft=resume_draft)
            # Cancelling the launch's setup lands on the Console (TASK-31813).
            callback = app._handle_first_run_wizard_result
        else:
            wizard = FirstRunSetupWizard(app, rerun=True)
            # Cancelling a re-run leaves the caller's screen alone.
            callback = partial(
                app._handle_first_run_wizard_result, cancel_to_console=False
            )
        app.push_screen(wizard, callback)
    except Exception as exc:
        if origin == ORIGIN_RECOVERY:
            raise
        # The type only: the log sink runs with diagnose=True (frame locals).
        logger.error(
            "Setup wizard could not open (origin={}, error_type={})",
            origin,
            type(exc).__name__,
        )
        app.notify(SETUP_COULD_NOT_OPEN, severity="error")
        return False
    return True
