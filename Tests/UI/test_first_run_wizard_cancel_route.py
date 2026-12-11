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

import ast
from pathlib import Path
from types import SimpleNamespace

import pytest

from tldw_chatbook.app import TldwCli
from tldw_chatbook.UI.Screens.settings_screen import SettingsScreen
from tldw_chatbook.UI.Wizards import setup_entry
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


_ENTRY_ORIGINS = ("boot", "recovery", "settings", "palette", "action")


@pytest.mark.parametrize("origin", _ENTRY_ORIGINS)
def test_each_origin_keeps_its_own_cancel_route(origin: str) -> None:
    """Review r1 (TEV-g02-05): the entry's contract, origin by origin.

    A first run's cancel lands on the Console; a re-run's leaves the screen it
    was opened from alone.
    """
    app = EntryHarness(current_tab=TAB_SETTINGS)

    assert setup_entry.open_setup_wizard(app, origin=origin) is True

    [(wizard, callback)] = app.pushed
    assert type(wizard).__name__ == "FirstRunSetupWizard"
    first_run = origin in setup_entry.FIRST_RUN_ORIGINS
    assert wizard.rerun is (not first_run)
    callback(None)
    assert app.calls == ([f"post:{TAB_CHAT}"] if first_run else []), app.calls


@pytest.mark.parametrize("origin", _ENTRY_ORIGINS)
def test_a_second_request_from_any_origin_is_refused_and_says_so(origin: str) -> None:
    app = EntryHarness()
    assert setup_entry.open_setup_wizard(app, origin=setup_entry.ORIGIN_PALETTE)
    app.screen_stack.append(app.pushed[0][0])

    assert setup_entry.open_setup_wizard(app, origin=origin) is False

    assert len(app.pushed) == 1, app.pushed
    assert app.notices == [setup_entry.SETUP_ALREADY_OPEN]


def test_the_entry_refuses_an_unknown_origin_and_a_draft_outside_recovery() -> None:
    app = EntryHarness()

    with pytest.raises(ValueError, match="unknown setup origin"):
        setup_entry.open_setup_wizard(app, origin="home")
    with pytest.raises(ValueError, match="only the recovery origin"):
        setup_entry.open_setup_wizard(
            app, origin=setup_entry.ORIGIN_SETTINGS, resume_draft=object()
        )
    assert app.pushed == []


def test_cancelling_the_app_action_rerun_leaves_the_screen_alone() -> None:
    """Review r1 (TEV-g02-04): the Console link's ``app.run_setup_wizard``."""
    app = EntryHarness(current_tab=TAB_SETTINGS)

    TldwCli.action_run_setup_wizard(app)

    [(wizard, callback)] = app.pushed
    assert wizard.rerun is True
    callback(None)
    assert app.calls == [], app.calls
    assert app.notices == []


def test_cancelling_the_boot_offer_lands_on_the_console() -> None:
    app = EntryHarness()

    TldwCli._push_first_run_wizard(app)

    [(wizard, callback)] = app.pushed
    assert wizard.rerun is False
    callback(None)
    assert app.calls == [f"post:{TAB_CHAT}"], app.calls


def test_only_the_guarded_entry_constructs_the_setup_wizard() -> None:
    """Review r1 (TEV-g02-05): no surface may push setup around the guard.

    An AST census of the package: every ``FirstRunSetupWizard(...)`` call is
    in ``UI/Wizards/setup_entry.py``, so a new entry point has to use it.
    """
    package = Path(__file__).resolve().parents[2] / "tldw_chatbook"
    callers: list[str] = []
    for path in sorted(package.rglob("*.py")):
        source = path.read_text(encoding="utf-8")
        if "FirstRunSetupWizard" not in source:
            continue
        for node in ast.walk(ast.parse(source)):
            if not isinstance(node, ast.Call):
                continue
            func = node.func
            name = func.id if isinstance(func, ast.Name) else getattr(func, "attr", "")
            if name == "FirstRunSetupWizard":
                callers.append(f"{path.relative_to(package)}:{node.lineno}")

    assert callers, "the census found no construction at all"
    assert {caller.rsplit(":", 1)[0] for caller in callers} == {
        "UI/Wizards/setup_entry.py"
    }, callers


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
