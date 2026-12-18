"""TASK-35902: the one-dialog rule for the rest of the Console's dialog openers.

TASK-34720 made the status-line and Library access dialogs open only from an
uncovered Console, after a typed sentence stacked enough translucent modals
to crash the app with RecursionError. These cases pin the same rule for the
openers that review named: each one opens a single dialog however many of
its activations arrive together, never opens over another dialog, and opens
again once its dialog is closed.
"""

from __future__ import annotations

import asyncio
import inspect
import threading
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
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
from tldw_chatbook.UI.Console_Modules.prompts import ConsolePromptsController
from tldw_chatbook.UI.Screens.chat_screen import ChatScreen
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
    #: ``(owner, name)`` of a call the opener awaits after its own early
    #: covered-Console check and before its push. The covered case holds it
    #: there and covers the Console meanwhile, so only a check right before
    #: the push can refuse.
    hold: tuple[Any, str] | None = None
    needs_files_workspace: bool = False


_OPENERS = {
    "composer-menu": _Opener(_press_composer_menu, ConsoleComposerMenuModal),
    "prompts": _Opener(_choose_prompts, ConsolePromptsModal),
    "system-args-picker": _Opener(
        _send_system_with_args,
        ConsolePromptPickerModal,
        hold=(ConsolePromptsController, "_resolve_console_prompt_by_name"),
    ),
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
        hold=(
            workspace_module.ConsoleWorkspaceController,
            "_resolve_workspace_files_visit",
        ),
        needs_files_workspace=True,
    ),
}


def _hold_call(
    monkeypatch: pytest.MonkeyPatch, owner: Any, name: str
) -> tuple[threading.Event, threading.Event, Callable[[], bool]]:
    """Make ``owner.name`` wait for ``release`` once it has been entered.

    The real function still runs after the wait; only its timing changes. A
    coroutine function waits off the event loop, so the app keeps running.
    The third value says whether every held call has returned: wait for it
    before judging the opener. With a fixed settle, a held call that outlived
    it on a loaded machine checked after the cover was gone, so the covered
    case failed on correct code (load ~90) or passed with the check removed.
    """
    real = getattr(owner, name)
    entered = threading.Event()
    release = threading.Event()
    lock = threading.Lock()
    in_flight = [0]

    def enter() -> None:
        with lock:
            in_flight[0] += 1
        entered.set()

    def leave() -> None:
        with lock:
            in_flight[0] -= 1

    if inspect.iscoroutinefunction(real):

        async def held(*args, **kwargs):
            enter()
            try:
                await asyncio.to_thread(release.wait, 30)
                return await real(*args, **kwargs)
            finally:
                leave()

    else:

        def held(*args, **kwargs):
            enter()
            try:
                release.wait(timeout=30)
                return real(*args, **kwargs)
            finally:
                leave()

    monkeypatch.setattr(owner, name, held)
    return entered, release, lambda: entered.is_set() and in_flight[0] == 0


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
            entered, release, returned = _hold_call(monkeypatch, *opener.hold)
            try:
                for _ in range(4):
                    opener.fire(console)
                await _wait_for(
                    pilot, entered.is_set, f"{name} to pass its early check"
                )
                await host.push_screen(cover)
            finally:  # a failed wait must not leave a thread blocked
                release.set()
            await _wait_for(pilot, returned, f"{name}'s held call to return")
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


def _blocked_provider_copy(*, settings_readiness=None) -> str:
    return "No active provider or model is configured."


@pytest.mark.asyncio
async def test_prompts_configure_provider_opens_chat_settings_over_prompts() -> None:
    """PR 4159 review: a dialog's own opener still opens over that dialog.

    The Prompts dialog's "Configure provider / model" opens Chat settings
    while Prompts stays open beneath it (Docs/User_Guide/console/
    chat-basics.md). The one-dialog rule refuses Chat settings over another
    dialog, so Prompts names itself as the dialog it opens over.
    """
    app = _build_test_app()
    _configure_native_ready_console(app)
    host = ConsoleHarness(app)

    async with host.run_test(size=(160, 45)) as pilot:
        console = host.screen_stack[-1]
        await _wait_for_selector(console, pilot, "#console-status-text")
        console._console_provider_blocker_copy = _blocked_provider_copy
        console._open_console_prompts_modal()
        await _wait_for(
            pilot,
            lambda: isinstance(host.screen_stack[-1], ConsolePromptsModal),
            "Prompts to open",
        )
        prompts = host.screen_stack[-1]
        await _wait_for(
            pilot,
            lambda: bool(prompts.query("#console-prompts-configure-provider")),
            "Configure provider / model",
        )

        prompts.query_one("#console-prompts-configure-provider", Button).press()
        await _wait_for(
            pilot,
            lambda: isinstance(host.screen_stack[-1], ConsoleSettingsModal),
            "Chat settings to open over Prompts",
        )
        await _settle(pilot)
        dialogs = _dialogs_over(host, console)
        assert _types(dialogs) == ["ConsolePromptsModal", "ConsoleSettingsModal"]
        assert dialogs[0] is prompts


_TRANSFER_REFUSED = "Chat settings didn't open; your Switch model changes"


@pytest.mark.asyncio
async def test_a_refused_switch_model_hand_off_says_the_changes_were_not_applied(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """PR 4159 review: "More settings…" is never dropped without a word.

    Switch model closes, then Chat settings opens after its model discovery.
    A dialog that covers the Console meanwhile refuses Chat settings (the
    one-dialog rule), which discards the unsaved Switch model draft; the
    user is told so instead of seeing nothing happen.
    """
    app = _build_test_app()
    _configure_native_ready_console(app)
    notices: list[str] = []
    monkeypatch.setattr(app, "notify", lambda message, **_: notices.append(message))
    host = ConsoleHarness(app)

    async with host.run_test(size=(160, 45)) as pilot:
        console = host.screen_stack[-1]
        await _wait_for_selector(console, pilot, "#console-status-text")
        await console.action_open_console_model_popover()
        await _wait_for(
            pilot,
            lambda: bool(host.screen_stack[-1].query("#console-popover-full-settings")),
            "Switch model to open",
        )
        switch_model = host.screen_stack[-1]
        switch_model.query_one("#console-popover-temperature").value = "0.23"
        await pilot.pause()

        cover = _Cover()
        entered, release, _ = _hold_call(
            monkeypatch, ChatScreen, "_providers_models_for_console_settings"
        )
        try:
            switch_model.query_one("#console-popover-full-settings", Button).press()
            await _wait_for(pilot, entered.is_set, "Chat settings discovery")
            await host.push_screen(cover)
        finally:
            release.set()
        await _wait_for(
            pilot,
            lambda: any(_TRANSFER_REFUSED in notice for notice in notices),
            "the refused hand-off notice",
        )
        await _settle(pilot)
        assert _dialogs_over(host, console) == [cover]


@pytest.mark.parametrize(
    ("stack", "expected"),
    [
        (("console", "prompts"), True),
        (("console", "prompts", "other"), False),
        (("console",), False),
        ((), False),
    ],
    ids=["dialog-on-top", "covered-by-another", "dialog-closed", "empty-stack"],
)
def test_a_dialogs_own_opener_opens_only_while_that_dialog_is_on_top(
    stack: tuple[str, ...], expected: bool
) -> None:
    """``_console_may_open_dialog(over)`` reads the top of the stack, nothing else.

    PR 4159 review pass 2: ``[console, prompts]`` lets Prompts' own button
    open Chat settings over it; a third dialog over Prompts refuses it.
    """
    screens = {name: object() for name in ("console", "prompts", "other")}
    fake = SimpleNamespace(
        app=SimpleNamespace(screen_stack=[screens[name] for name in stack]),
        _owns_console_screen_stack=lambda: pytest.fail("over= ignores the Console"),
    )
    assert ChatScreen._console_may_open_dialog(fake, screens["prompts"]) is expected


@pytest.mark.parametrize("owns", [True, False])
def test_without_over_the_console_must_own_the_stack(owns: bool) -> None:
    """No ``over``: the TASK-34720 rule (the Console is on top) decides."""
    fake = SimpleNamespace(app=None, _owns_console_screen_stack=lambda: owns)
    assert ChatScreen._console_may_open_dialog(fake) is owns
