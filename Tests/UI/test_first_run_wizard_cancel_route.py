"""First-run wizard cancellation routing.

UAT (2026-08-31, TASK-31813 triage): Esc-exiting the boot-offered setup
wizard left the user on Home -- the screen the wizard was pushed over --
because a cancelled result carries no route and the handler returned early.
Cancellation must land on the Console workbench; cancelling a Settings /
command-palette RE-RUN must leave the current screen alone.

TASK-34100.10 (AC#1): TASK-31813 wired that re-run rule on the palette only.
Settings passed the public ``handle_first_run_wizard_result`` alias, which
dropped ``cancel_to_console``, so cancelling a Settings re-run still went to
the Console. The Settings-origin cases below pin the button itself.
"""

from __future__ import annotations

from types import SimpleNamespace

from tldw_chatbook.app import TldwCli
from tldw_chatbook.UI.Screens.settings_screen import SettingsScreen
from tldw_chatbook.Constants import TAB_CHAT, TAB_HOME, TAB_SETTINGS


class CancelHarness:
    """Duck-typed app recording the navigation the cancel branch performs."""

    def __init__(self, *, deferred_focus: bool = False, current_tab: str = TAB_HOME):
        self.calls: list[str] = []
        self.posted: list[object] = []
        self.focus_mode = False
        self._deferred_focus_request = deferred_focus
        self.current_tab = current_tab
        self.app_config = {"first_run": {"setup_completed": False}}

    def post_message(self, message) -> None:
        self.posted.append(message)
        name = getattr(message, "screen_name", None)
        self.calls.append(f"post:{name}" if name else "post:?")

    def run_worker(self, work, **_kwargs) -> None:
        self.calls.append("worker")

    def _schedule_startup_model_catalog_refresh(self, **_kwargs) -> None:
        self.calls.append("catalog")

    async def handle_screen_navigation(self, event) -> None:
        self.calls.append(f"navigate:{event.screen_name}")

    # The real result handlers, bound to this harness (an entry point wires
    # one of them as the wizard's dismiss callback).
    def _handle_first_run_wizard_result(self, result, **kwargs) -> None:
        TldwCli._handle_first_run_wizard_result(self, result, **kwargs)

    def handle_first_run_wizard_result(self, result, **kwargs) -> None:
        TldwCli.handle_first_run_wizard_result(self, result, **kwargs)


class EntryHarness(CancelHarness):
    """A harness an entry point can push the wizard onto."""

    def __init__(self, **kwargs) -> None:
        super().__init__(**kwargs)
        self.screen_stack: list[object] = []
        self.pushed: list[tuple[object, object]] = []
        self.notices: list[str] = []

    def push_screen(self, screen, callback=None) -> None:
        self.pushed.append((screen, callback))

    def notify(self, message, **_kwargs) -> None:
        self.notices.append(str(message))


def _cancel_result() -> None:
    return None


def test_cancelled_boot_wizard_routes_to_the_console() -> None:
    app = CancelHarness()

    TldwCli._continue_first_run_wizard_result(app, None)

    assert app.calls == [f"post:{TAB_CHAT}"], app.calls


def test_cancelled_boot_wizard_applies_deferred_focus_request() -> None:
    app = CancelHarness(deferred_focus=True)

    TldwCli._continue_first_run_wizard_result(app, None)

    assert app.focus_mode is True
    assert app._deferred_focus_request is False
    assert app.calls == [f"post:{TAB_CHAT}"], app.calls


def test_cancelled_rerun_leaves_the_current_screen_alone() -> None:
    app = CancelHarness(current_tab=TAB_SETTINGS)

    TldwCli._continue_first_run_wizard_result(
        app, None, cancel_to_console=False
    )

    assert app.calls == [], app.calls
    assert app.posted == []


def test_completed_exit_route_still_navigates_regression_pin() -> None:
    app = CancelHarness()

    TldwCli._continue_first_run_wizard_result(
        app,
        {"completed": True, "exit_route": TAB_HOME, "exit_context": None},
    )

    # The completed path still routes through the navigation worker (the
    # harness records the worker; the real worker navigates to Home).
    assert app.calls == ["worker"], app.calls


def test_interview_wrapper_forwards_cancel_flag() -> None:
    """The public entry must forward cancel_to_console to the continuation."""
    app = CancelHarness()

    TldwCli._handle_first_run_wizard_result(
        app, None, cancel_to_console=False
    )

    assert app.calls == [], app.calls

    TldwCli._handle_first_run_wizard_result(app, None)

    assert app.calls == [f"post:{TAB_CHAT}"], app.calls


def test_public_alias_forwards_the_cancel_flag() -> None:
    """TASK-34100.10 AC#1: the alias Settings used to wire dropped the flag."""
    app = CancelHarness(current_tab=TAB_SETTINGS)

    TldwCli.handle_first_run_wizard_result(app, None, cancel_to_console=False)

    assert app.calls == [], app.calls


def _settings_button_callback(app: EntryHarness):
    """Press Settings ▸ Diagnostics ▸ Run Setup Wizard; return its callback."""
    settings = SimpleNamespace(app=app, app_instance=app)
    SettingsScreen.handle_run_setup_wizard(settings, SimpleNamespace(stop=lambda: None))
    assert len(app.pushed) == 1, app.pushed
    wizard, callback = app.pushed[0]
    assert type(wizard).__name__ == "FirstRunSetupWizard"
    assert wizard.rerun is True
    assert callable(callback)
    return callback


def test_cancelled_settings_rerun_returns_to_settings() -> None:
    """TASK-34100.10 AC#1: cancelling a re-run opened from Settings stays there."""
    app = EntryHarness(current_tab=TAB_SETTINGS)
    callback = _settings_button_callback(app)

    callback(None)

    assert app.calls == [], app.calls
    assert app.posted == []


def test_completed_settings_rerun_still_navigates() -> None:
    """The Settings re-run's Summary exits keep routing (finding 2 pin)."""
    app = EntryHarness(current_tab=TAB_SETTINGS)
    callback = _settings_button_callback(app)

    callback({"completed": True, "exit_route": TAB_HOME, "exit_context": None})

    assert app.calls == ["worker"], app.calls


def test_empty_registered_workspace_keeps_its_tree_node() -> None:
    """UAT triage pin: the tree derives nodes from the registry, not rows.

    A registered workspace with zero conversations must keep its node (with
    the empty status), so the tree never silently drops a workspace the
    user created.
    """
    from tldw_chatbook.Workspaces.workspace_tree_state import (
        build_workspace_tree_state,
    )

    projection = build_workspace_tree_state(
        workspaces=(("ws-empty", "Empty Workspace"),),
        rows=(),
    )

    assert len(projection) == 1
    assert projection[0].workspace_id == "ws-empty"
    assert projection[0].conversations == ()
