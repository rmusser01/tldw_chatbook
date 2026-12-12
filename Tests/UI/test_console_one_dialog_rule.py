"""TASK-35902: the one-dialog rule for the rest of the Console's dialog openers.

TASK-34720 made the status-line and Library access dialogs open only from an
uncovered Console, after a typed sentence stacked enough translucent modals
to crash the app with RecursionError. These cases pin the same rule for the
openers that review named: each one opens a single dialog however many of
its activations arrive together, never opens over another dialog, and opens
again once its dialog is closed.
"""

from __future__ import annotations

import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

import pytest
from textual.screen import ModalScreen
from textual.widgets import Button, Static

from Tests.UI.app_factory import _build_test_app
from Tests.UI.test_console_library_controls_workflow import _dialogs_over, _settle
from Tests.UI.test_console_native_chat_flow import _configure_native_ready_console
from Tests.UI.test_console_workspace_files_integration import (
    _install_named_workspace_with_folder,
)
from Tests.UI.test_destination_shells import _wait_for_selector
from Tests.UI.test_product_maturity_gate1_core_loop_screen_adaptation import (
    ConsoleHarness,
)
from tldw_chatbook.UI.Console_Modules import workspace as workspace_module
from tldw_chatbook.UI.Console_Modules.command_handoff import run_console_command
from tldw_chatbook.Widgets.Console.console_composer_menu_modal import (
    ACTION_PROMPTS,
    ConsoleComposerMenuModal,
)
from tldw_chatbook.Widgets.Console.console_prompt_picker_modal import (
    ConsolePromptPickerModal,
)
from tldw_chatbook.Widgets.Console.console_prompts_modal import ConsolePromptsModal
from tldw_chatbook.Widgets.Console.console_session_switcher_modal import (
    ConsoleSessionSwitcherModal,
)
from tldw_chatbook.Widgets.Console.console_settings_modal import ConsoleSettingsModal
from tldw_chatbook.Widgets.Console.console_style_picker_modal import (
    ConsoleStylePickerModal,
)
from tldw_chatbook.Widgets.Console.console_workspace_context import (
    ConsoleWorkspaceContextTray,
)
from tldw_chatbook.Widgets.Console.console_workspace_files_modal import (
    ConsoleWorkspaceFilesModal,
)
from tldw_chatbook.Widgets.Console.console_workspace_switcher_modal import (
    ConsoleWorkspaceSwitcherModal,
)

# The harness mounts the real ChatScreen/config chain (sibling suites' opt-in).
pytestmark = pytest.mark.bootstrap_profile

_FILES_WORKSPACE_ID = "ws-one-dialog"


class _Cover(ModalScreen[None]):
    """Any other dialog over the Console; the opener must not stack on it."""

    def compose(self):
        yield Static("another dialog")


def _press_composer_menu(console) -> None:
    # What one Enter on the focused ☰ button posts.
    console.query_one("#console-composer-menu", Button).press()


def _choose_prompts(console) -> None:
    # The composer menu's "Prompts…" row, as its dismiss callback routes it.
    console._handle_console_composer_menu_choice(ACTION_PROMPTS)


def _send_system_with_args(console) -> None:
    # A sent "/system <args>" that names no saved prompt falls back to the
    # apply-system picker; this is the send path's command hand-off.
    parse = console._console_command_registry.parse("/system no-such-prompt-35902")
    session_id = console._ensure_console_chat_store().active_session_id
    run_console_command(console, parse, session_id, "/system no-such-prompt-35902")


def _open_style_picker(console) -> None:
    # The palette's "Insert image style…" entry.
    console.action_open_console_style_insert()


def _open_session_switcher(console) -> None:
    # Ctrl+K, the palette and /sessions all run this action on the Console.
    console.call_later(console.action_open_console_session_switcher)


def _open_workspace_switcher(console) -> None:
    # Alt+W, the palette, /workspace and the rail's Change button.
    console.action_open_console_workspace_switcher()


def _open_session_settings(console) -> None:
    # Ctrl+O, the palette and /settings.
    console.action_open_console_session_settings()


def _request_workspace_files(console) -> None:
    # The workspace tray's Files control posts this.
    console.post_message(
        ConsoleWorkspaceContextTray.WorkspaceFilesRequested(
            _FILES_WORKSPACE_ID, expected_available=True
        )
    )


@dataclass(frozen=True)
class _Opener:
    fire: Callable[[Any], None]
    dialog: type
    #: ``(module, name)`` of a blocking call the opener makes after its own
    #: early covered-Console check and before its push. The covered case holds
    #: it there and covers the Console meanwhile, so only a check right
    #: before the push can refuse.
    hold: tuple[Any, str] | None = None
    needs_files_workspace: bool = False


_OPENERS = {
    "composer-menu": _Opener(_press_composer_menu, ConsoleComposerMenuModal),
    "prompts": _Opener(_choose_prompts, ConsolePromptsModal),
    "system-args-picker": _Opener(_send_system_with_args, ConsolePromptPickerModal),
    "style-picker": _Opener(_open_style_picker, ConsoleStylePickerModal),
    "session-switcher": _Opener(_open_session_switcher, ConsoleSessionSwitcherModal),
    "workspace-switcher": _Opener(
        _open_workspace_switcher,
        ConsoleWorkspaceSwitcherModal,
        hold=(workspace_module, "_console_workspace_ssh_status_chips"),
    ),
    "session-settings": _Opener(_open_session_settings, ConsoleSettingsModal),
    "workspace-files": _Opener(
        _request_workspace_files,
        ConsoleWorkspaceFilesModal,
        needs_files_workspace=True,
    ),
}


def _hold_call(
    monkeypatch: pytest.MonkeyPatch, module: Any, name: str
) -> tuple[threading.Event, threading.Event]:
    """Make ``module.name`` wait for ``release`` once it has been entered.

    The real function still runs after the wait; only its timing changes.
    """
    real = getattr(module, name)
    entered = threading.Event()
    release = threading.Event()

    def held(*args, **kwargs):
        entered.set()
        release.wait(timeout=30)
        return real(*args, **kwargs)

    monkeypatch.setattr(module, name, held)
    return entered, release


async def _wait_for(pilot, condition: Callable[[], bool], what: str) -> None:
    for _ in range(250):
        if condition():
            return
        await pilot.pause(0.02)
    raise AssertionError(f"timed out waiting for {what}")


def _types(screens) -> list[str]:
    return [type(screen).__name__ for screen in screens]


@pytest.mark.asyncio
@pytest.mark.parametrize("name", list(_OPENERS))
async def test_a_burst_of_one_console_dialog_trigger_opens_one_dialog(
    name: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """TASK-35902: one dialog per burst, none over another dialog, then again.

    Four activations arrive back to back -- what four queued Enters, key
    presses or palette picks deliver before the Console has handled the
    first -- and exactly one dialog may open. While that dialog (or any
    other) covers the Console, further activations open nothing; once it is
    closed, one activation opens the dialog again.
    """
    opener = _OPENERS[name]
    app = _build_test_app()
    _configure_native_ready_console(app)
    if opener.needs_files_workspace:
        service = app.workspace_registry_service
        _install_named_workspace_with_folder(
            service, _FILES_WORKSPACE_ID, "One dialog", tmp_path / "files"
        )
    host = ConsoleHarness(app)

    async with host.run_test(size=(160, 45)) as pilot:
        console = host.screen_stack[-1]
        await _wait_for_selector(console, pilot, "#console-status-text")

        # 1. A burst opens exactly one dialog, of this opener's type.
        for _ in range(4):
            opener.fire(console)
        await _wait_for(
            pilot, lambda: len(_dialogs_over(host, console)) >= 1, f"{name} to open"
        )
        await _settle(pilot)
        dialogs = _dialogs_over(host, console)
        assert len(dialogs) == 1, f"{name} stacked {len(dialogs)}: {_types(dialogs)}"
        assert isinstance(dialogs[0], opener.dialog), _types(dialogs)

        await pilot.press("escape")
        await _wait_for(
            pilot, lambda: host.screen_stack[-1] is console, f"{name} to close"
        )
        await _settle(pilot, rounds=5)

        # 2. Covered by another dialog, a burst opens nothing over it.
        cover = _Cover()
        if opener.hold is None:
            await host.push_screen(cover)
            for _ in range(4):
                opener.fire(console)
        else:
            entered, release = _hold_call(monkeypatch, *opener.hold)
            for _ in range(4):
                opener.fire(console)
            await _wait_for(pilot, entered.is_set, f"{name} to pass its early check")
            await host.push_screen(cover)
            release.set()
        await _settle(pilot)
        covered = _dialogs_over(host, console)
        assert covered == [cover], f"{name} opened over a dialog: {_types(covered)}"

        # 3. The refusal lasts only while a dialog covers the Console.
        await host.pop_screen()
        await _settle(pilot, rounds=5)
        assert host.screen_stack[-1] is console
        opener.fire(console)
        await _wait_for(
            pilot, lambda: len(_dialogs_over(host, console)) >= 1, f"{name} to reopen"
        )
        await _settle(pilot)
        reopened = _dialogs_over(host, console)
        assert len(reopened) == 1, _types(reopened)
        assert isinstance(reopened[0], opener.dialog), _types(reopened)
