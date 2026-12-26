"""Ask before a Console reply starts while installed plugins cannot run (TASK-49360).

Plugin authority starts locked in every app run: its passphrase is never
stored. Until it is unlocked, no plugin skill, rule or required hook reaches a
send, and until this module nothing said so. The first Console action that
would start a reply now waits for an answer: unlock, send without plugins, or
not now. One answer covers the rest of the app run.

The check never opens plugin storage on the UI loop, and never at all when no
trusted plugin is enabled where the reply would run. Stored intent read here is
unauthenticated: it only decides whether to ask, never what may run.

Imported by the first action that starts a reply, so it adds nothing to the
ADR-097 boot census.
The composer's send and the queue load it on a worker thread
(``wiring._plugins_answered``).
"""

from __future__ import annotations

import asyncio
from importlib import import_module
from pathlib import Path
from typing import Any

from loguru import logger
from textual import on
from textual.app import ComposeResult
from textual.containers import Horizontal, VerticalScroll
from textual.widgets import Button, Label, Static
from textual.worker import WorkerCancelled, WorkerFailed

from tldw_chatbook.UI.Navigation.main_navigation import NavigateToScreen
from tldw_chatbook.Utils.character_display_text import sanitize_character_display_label
from tldw_chatbook.Widgets.confirmation_dialog import (
    ConfirmationDialog,
    await_quit_prompt,
)

UNLOCK_LABEL = "Unlock…"
OPEN_LABEL = "Open Plugins"
SEND_WITHOUT_LABEL = "Send without plugins"
NOT_NOW_LABEL = "Not now"
NOT_SENT_NOTICE = "Not sent: plugins are not available yet. Your text was kept."
NOT_STARTED_NOTICE = "Not started: plugins are not available yet."
RUN_NOT_STARTED = f"{NOT_STARTED_NOTICE} See the Plugins screen (F8)."
ALREADY_ASKING_NOTICE = "Answer the open question about plugins first."

#: App attributes. ``True``, or the workspace ids found to have nothing to ask.
_CLEARED = "_console_plugin_hold_cleared"
_ASKING = "_console_plugin_hold_asking"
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


def _enabled_plugins(root: Path | None, workspace_id: str) -> tuple[str, ...] | None:
    """Names of the plugins this reply would lose; ``None`` if unreadable."""
    if root is None:
        from tldw_chatbook.config import get_user_data_dir

        root = get_user_data_dir()
    path = Path(root) / "plugins" / "registry.sqlite3"
    if not path.is_file():
        return ()
    from tldw_chatbook.Plugins.registry import PluginRegistry

    try:
        registry = PluginRegistry(path)
        try:
            return registry.enabled_names(workspace_id)
        finally:
            registry.close()
    except Exception as error:  # noqa: BLE001 - e.g. an older schema: ask the owner
        logger.info("Plugin registry not readable yet ({})", type(error).__name__)
        return None


async def plugins_answered(
    screen: Any,
    session_id: str | None,
    *,
    store: Any | None = None,
    workspace_id: str | None = None,
    notice: str | None = NOT_STARTED_NOTICE,
    can_leave: bool = True,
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

    Returns:
        True to go on, False to stop here, or None to stop because the user is
        leaving the screen, so nothing new may open on it.
    """
    app = getattr(screen, "app_instance", None) or screen.app
    cleared = vars(app).get(_CLEARED)
    build = getattr(app, "_build_plugin_service", None)
    if cleared is True or not callable(build):
        return True
    if workspace_id is None:
        try:
            store = store or screen._ensure_console_chat_store()
            workspace_id = store.session_workspace_id(session_id)
        except KeyError:
            return True  # The chat is gone; the send's own checks say so.
    if cleared is None:
        cleared = set()
        setattr(app, _CLEARED, cleared)
    if workspace_id in cleared:
        return True
    service = vars(app).get("_plugin_service")
    root = getattr(service, "profile_root", None)
    names = await asyncio.to_thread(_enabled_plugins, root, workspace_id)
    if names != ():
        # Heavy to import, so not on the UI loop, where the next line runs.
        await asyncio.to_thread(import_module, "tldw_chatbook.Plugins.service")
        service = build()
        try:
            posture = await service.authority_status()
        except Exception as error:  # noqa: BLE001 - unknown is not usable
            logger.warning(
                "Plugin authority state unavailable ({})", type(error).__name__
            )
            posture = "unavailable"
        if posture in {"ready", "ready_reduced"}:
            setattr(app, _CLEARED, True)
            return True
        if names is None:  # The owner has now brought an older schema up to date.
            names = await asyncio.to_thread(_enabled_plugins, root, workspace_id)
    if names == ():
        # Enabling a plugin needs unlocked authority, so this holds all run.
        cleared.add(workspace_id)
        return True
    if vars(app).get(_CLEARED) is True:  # Answered while this one was reading.
        return True
    if vars(app).get(_ASKING):
        app.notify(ALREADY_ASKING_NOTICE, severity="warning", markup=False)
        return False
    setattr(app, _ASKING, True)
    try:
        answer = await screen.run_worker(
            _ask(screen, service, names or (), posture == "locked", can_leave),
            group="console-plugin-lock-question",
            exit_on_error=False,
        ).wait()
    except (WorkerCancelled, WorkerFailed) as error:
        logger.warning("Plugin question ended early ({})", type(error).__name__)
        answer = None
        if isinstance(error, WorkerCancelled):  # The screen it was about is gone.
            notice = None
    finally:
        setattr(app, _ASKING, False)
    if answer:
        setattr(app, _CLEARED, True)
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
    vars(app).pop(_CLEARED, None)


async def _ask(
    screen: Any,
    service: Any,
    names: tuple[str, ...],
    can_unlock: bool,
    can_leave: bool,
) -> bool | None:
    """Show the question, and the unlock dialog when that is the answer."""
    app = screen.app
    choice = await _answer(
        app,
        ConsolePluginsLockedDialog(names, can_unlock=can_unlock, can_leave=can_leave),
    )
    if choice == "send":
        logger.info("Console replies continue without plugins for this app run")
        return True
    if choice is not True:
        # Its own "not now" is False; None is navigation closing every dialog.
        return False if choice is False else None
    if can_unlock:
        from tldw_chatbook.Widgets.plugin_review_modal import PluginAuthorityDialog

        result = await _answer(app, PluginAuthorityDialog(service, "unlock"))
        if result is True:
            return True
        if result is _VANISHED:
            return None
        # Closed: "not now". Its Cancel is also None, so navigation reads the same.
        if result is None:
            return False
        # A restored profile needs the Plugins screen's recovery review.
        if not can_leave:
            return False
    app.post_message(NavigateToScreen("plugins"))
    return None


async def _answer(app: Any, dialog: Any) -> Any:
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
