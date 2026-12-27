"""Ask before a Console reply starts while installed plugins cannot run (TASK-49360).

Plugin authority starts locked in every app run: its passphrase is never
stored. Until it is unlocked, no plugin skill, rule or required hook reaches a
send, and until this module nothing said so. The first Console action that
would start a reply now waits for an answer: unlock, send without plugins, or
not now. One answer covers the rest of the app run.

``Plugins/availability.py`` decides whether there is anything to ask: plugin
storage is never opened on the UI loop, and never at all when no trusted plugin
is enabled where the reply would run.

A new way to start a reply must ask here first. Search for callers of
``submit_draft``, ``accept_received_intent`` and
``recover_provider_continuation``. A phone send has nobody to ask, so
``Chat/console_remote_commands.py`` refuses it instead.

Imported by the first action that starts a reply, never at boot (ADR-097). A
send may be that action, so ``wiring`` and ``sent_draft`` load it on a thread.
"""

from __future__ import annotations

import asyncio
from contextlib import nullcontext
from functools import partial
from importlib import import_module
from typing import Any

from loguru import logger
from textual import on
from textual.app import ComposeResult
from textual.containers import Horizontal, VerticalScroll
from textual.widgets import Button, Label, Static
from textual.worker import WorkerCancelled, WorkerFailed

from tldw_chatbook.Plugins.availability import (
    UnavailablePlugins,
    plugins_settled,
    unavailable_plugins,
)
from tldw_chatbook.UI.Navigation.main_navigation import NavigateToScreen
from tldw_chatbook.Utils.character_display_text import sanitize_character_display_label
from tldw_chatbook.Widgets.confirmation_dialog import (
    ConfirmationDialog,
    await_quit_prompt,
    confirm_quit_discarding_edits,
)

from .sent_draft import PLUGINS_REFUSED, text_on_hold

UNLOCK_LABEL = "Unlock…"
OPEN_LABEL = "Open Plugins"
SEND_WITHOUT_LABEL = "Send without plugins"
NOT_NOW_LABEL = "Not now"
NOT_SENT_NOTICE = f"{PLUGINS_REFUSED} Your text was kept."
NOT_STARTED_NOTICE = "Not started: plugins are not available yet."
RUN_NOT_STARTED = f"{NOT_STARTED_NOTICE} See the Plugins screen (F8)."
ALREADY_ASKING_NOTICE = "Answer the open question about plugins first."

_NAMES_SHOWN = 3
_VANISHED = object()  # The question left the screen unanswered.


class ConsolePluginsLockedDialog(ConfirmationDialog):
    """Unlock (or open Plugins), send without plugins, or not now.

    Escape and a backdrop click mean "not now": they never send. No answer has
    focus when it opens, so a key typed for the composer cannot choose one.
    """

    AUTO_FOCUS = "#confirmation-dialog"

    def __init__(
        self, names: tuple[str, ...], *, can_unlock: bool, can_leave: bool = True
    ) -> None:
        # Leaving closes the dialog underneath, and loses what was typed in it.
        self._can_confirm = can_unlock or can_leave
        super().__init__(
            title="Plugins are locked" if can_unlock else "Plugins are unavailable",
            message=question_copy(names, can_unlock=can_unlock, can_leave=can_leave),
            confirm_label=UNLOCK_LABEL if can_unlock else OPEN_LABEL,
            cancel_label=NOT_NOW_LABEL,
        )

    def compose(self) -> ComposeResult:
        with VerticalScroll(
            id="confirmation-dialog", classes="confirmation-scroll"
        ) as dialog:
            dialog.styles.width = 76  # Room for three buttons.
            dialog.styles.max_width = "95%"
            yield Static(self.title, classes="dialog-title", markup=False)
            yield Label(self.message, classes="dialog-message", markup=False)
            with Horizontal(classes="button-container"):
                yield Button(self.cancel_label, id="cancel-button")
                yield Button(SEND_WITHOUT_LABEL, id="send-without-button")
                if self._can_confirm:
                    yield Button(
                        self.confirm_label, id="confirm-button", variant="primary"
                    )

    @on(Button.Pressed, "#send-without-button")
    def _send_without(self, event: Button.Pressed) -> None:
        event.stop()
        self.dismiss_safe_once("send")


def question_copy(
    names: tuple[str, ...], *, can_unlock: bool, can_leave: bool = True
) -> str:
    """Say which plugins are off and what sending without them leaves out."""
    shown = [
        sanitize_character_display_label(name, max_characters=40) or "Unnamed"
        for name in names[:_NAMES_SHOWN]
    ]
    if len(names) > _NAMES_SHOWN:
        shown.append(f"{len(names) - _NAMES_SHOWN} more")
    listed = f" ({', '.join(shown)})" if shown else ""
    state = (
        f"Plugins enabled here are locked{listed}."
        if can_unlock
        else f"Plugins enabled here cannot run right now{listed}."
    )
    way = (
        "Unlock them with your plugin passphrase, or send without them."
        if can_unlock
        else "Open Plugins to see why, or send without them."
        if can_leave
        else "The Plugins screen says why. You can send without them."
    )
    return (
        f"{state} Their skills, rules and hooks will not apply, including hooks "
        f"marked as required.\n\n{way} Sending without them applies to every "
        "chat until you unlock plugins or restart Chatbook."
    )


async def plugins_answered(
    screen: Any,
    session_id: str | None,
    *,
    store: Any | None = None,
    workspace_id: str | None = None,
    notice: str | None = NOT_STARTED_NOTICE,
    can_leave: bool = True,
    unsent: str | None = None,
) -> bool | None:
    """Whether a reply may start now; asks once per app run when plugins cannot run.

    Await it from a worker or from a send's own task, never on a message pump.

    Args:
        screen: The screen the reply was asked for on, or the app.
        session_id: The chat whose workspace decides which plugins count.
        store: The chat's store, when ``screen`` is not a Console screen.
        workspace_id: The workspace itself, for work that has no chat yet.
        notice: What to say when nothing starts; ``None`` when the caller says it.
        can_leave: Whether an answer may switch to the Plugins screen.
        unsent: Text only the caller still holds, as "edited message". Quitting
            while the question is open asks before discarding it.

    Returns:
        True to go on, False to stop here, or None to stop with nothing new
        opened: the user is leaving the screen, or the question is already open.
    """
    app = getattr(screen, "app_instance", None) or screen.app
    if plugins_settled(app):
        return True
    if workspace_id is None:
        try:
            store = store or screen._ensure_console_chat_store()
            workspace_id = store.session_workspace_id(session_id)
        except KeyError:
            return True  # The chat is gone; the send's own checks say so.
    # Until a question is open to say so, the quit and close-tab warnings count this.
    with text_on_hold(screen, session_id) if unsent else nullcontext():
        lost = await unavailable_plugins(app, workspace_id)
    if lost is None:
        return True
    answer = None
    if vars(app).get("_console_plugin_hold_asking"):  # The question is open.
        notice = notice and ALREADY_ASKING_NOTICE
    elif screen.is_attached:
        app._console_plugin_hold_asking = True
        try:
            answer = await screen.run_worker(
                _ask(screen, lost, can_leave, unsent),
                group="console-plugin-lock-question",
                exit_on_error=False,
            ).wait()
        except (WorkerCancelled, WorkerFailed) as error:
            logger.warning("Plugin question ended early ({})", type(error).__name__)
            if isinstance(error, WorkerCancelled):  # The screen it was about is gone.
                notice = None
        finally:
            app._console_plugin_hold_asking = False
    if answer:
        app._console_plugin_hold_cleared = True
    elif notice:
        app.notify(notice, severity="warning", markup=False)
    return answer


async def require_plugins_answered(
    screen: Any, workspace_id: str, *, error: str = RUN_NOT_STARTED
) -> None:
    """The same question for goal and workflow runs, whose view shows the error."""
    if not await plugins_answered(
        screen, None, workspace_id=workspace_id, notice=None, can_leave=False
    ):
        raise ValueError(error)


def ask_again(app: Any) -> None:
    """Forget this app run's answer, once plugin authority was reset."""
    vars(app).pop("_console_plugin_hold_cleared", None)


async def _ask(
    screen: Any, lost: UnavailablePlugins, can_leave: bool, unsent: str | None
) -> bool | None:
    """Show the question, and the unlock dialog when that is the answer."""
    app = screen.app
    choice = await _answer(
        app,
        ConsolePluginsLockedDialog(
            lost.names, can_unlock=lost.can_unlock, can_leave=can_leave
        ),
        unsent,
    )
    if choice == "send":
        logger.info("Console replies continue without plugins for this app run")
        return True
    if choice is not True:
        # Its own "not now" is False; None is navigation closing every dialog.
        return False if choice is False else None
    if lost.can_unlock:
        await asyncio.to_thread(
            import_module, "tldw_chatbook.Widgets.plugin_review_modal"
        )
        # Loaded by now; by name, so the Console modal inventory sees this launch.
        from tldw_chatbook.Widgets.plugin_review_modal import PluginAuthorityDialog

        dialog = PluginAuthorityDialog(lost.service, "unlock")
        result = await _answer(app, dialog, unsent)
        if result is True:
            return True
        if result is None or result is _VANISHED:
            # Its own Cancel is "not now"; anything else that closed it is not.
            return False if dialog.cancelled else None
        # A restored profile needs the Plugins screen's recovery review.
        if not can_leave:
            return False
    app.post_message(NavigateToScreen("plugins"))
    return None


async def _answer(app: Any, dialog: Any, unsent: str | None) -> Any:
    if unsent:
        dialog.confirm_quit = partial(
            confirm_quit_discarding_edits, dialog, f"Quitting discards your {unsent}."
        )
    try:
        return await await_quit_prompt(
            app, dialog, no_answer=_VANISHED, vanished_notice=None
        )
    except asyncio.CancelledError:
        # The reply was superseded: do not leave a question nobody reads.
        if app.screen is dialog:
            dialog.dismiss(None)
        raise


__all__ = [
    "ConsolePluginsLockedDialog",
    "ask_again",
    "plugins_answered",
    "question_copy",
    "require_plugins_answered",
]
