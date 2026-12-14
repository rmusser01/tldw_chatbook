"""TASK-34100.10 (AC#1, AC#16): one guarded way into setup.

Before this, five entry points pushed ``FirstRunSetupWizard`` their own way.
Only ``app.run_setup_wizard`` checked for a wizard already on the stack, and
it said nothing when it refused; the command palette stacked a second wizard
over the first. Settings wired the public result alias, which dropped
``cancel_to_console``, so cancelling a Settings re-run landed on the Console.

Every entry now goes through ``setup_entry.open_setup_wizard``: a second
request leaves the open wizard where it is and says "Setup is already open.",
and a re-run's cancel returns to the screen it was opened from.
"""

from __future__ import annotations

import time
from collections.abc import Callable
from pathlib import Path

import pytest

from Tests.app_module_patches import patch_app_global
from Tests.UI.app_factory import _build_test_app
from Tests.UI.test_product_maturity_phase1_first_run import (
    _prepare_clean_environment,
    _test_cli_setting,
)

pytestmark = pytest.mark.bootstrap_profile

_SETTLE_SECONDS = 30.0


async def _wait_until(pilot, condition: Callable[[], bool]) -> None:
    deadline = time.monotonic() + _SETTLE_SECONDS
    while time.monotonic() < deadline:
        if condition():
            return
        await pilot.pause(0.05)
    assert condition(), f"condition was not met within {_SETTLE_SECONDS:.0f}s"


def _wizards(app) -> list[object]:
    return [s for s in app.screen_stack if type(s).__name__ == "FirstRunSetupWizard"]


def _spy_notices(monkeypatch, app) -> list[str]:
    notices: list[str] = []
    real_notify = app.notify

    def spy(message, *args, **kwargs):
        notices.append(str(message))
        return real_notify(message, *args, **kwargs)

    monkeypatch.setattr(app, "notify", spy)
    return notices


def _completed_app(monkeypatch, tmp_path: Path):
    _prepare_clean_environment(monkeypatch, tmp_path)
    app = _build_test_app(first_run_setup_completed=True)
    app._initial_tab_value = "chat"
    return app


@pytest.mark.asyncio
async def test_a_second_palette_request_keeps_one_wizard_and_says_so(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    from tldw_chatbook.app import SetupWizardProvider

    app = _completed_app(monkeypatch, tmp_path)
    with patch_app_global("get_cli_setting", side_effect=_test_cli_setting):
        async with app.run_test(size=(140, 40)) as pilot:
            await _wait_until(
                pilot, lambda: type(app.screen).__name__ in ("HomeScreen", "ChatScreen")
            )
            notices = _spy_notices(monkeypatch, app)
            SetupWizardProvider(app.screen).handle_setup_wizard_action(
                "run_setup_wizard"
            )
            await _wait_until(pilot, lambda: len(_wizards(app)) == 1)
            first = _wizards(app)[0]

            SetupWizardProvider(app.screen).handle_setup_wizard_action(
                "run_setup_wizard"
            )
            await pilot.pause(0.3)

            assert _wizards(app) == [first], "the palette stacked a second wizard"
            assert app.screen is first, "the open wizard must stay the active screen"
            assert notices == ["Setup is already open."], notices


@pytest.mark.asyncio
async def test_a_second_app_action_request_says_setup_is_already_open(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """The Console's setup-blocked link runs ``app.run_setup_wizard``."""
    app = _completed_app(monkeypatch, tmp_path)
    with patch_app_global("get_cli_setting", side_effect=_test_cli_setting):
        async with app.run_test(size=(140, 40)) as pilot:
            await pilot.pause(0.3)
            notices = _spy_notices(monkeypatch, app)
            app.action_run_setup_wizard()
            await _wait_until(pilot, lambda: len(_wizards(app)) == 1)
            first = _wizards(app)[0]

            app.action_run_setup_wizard()
            await pilot.pause(0.3)

            assert _wizards(app) == [first]
            assert app.screen is first
            assert notices == ["Setup is already open."], notices


@pytest.mark.asyncio
async def test_cancelling_a_settings_rerun_returns_to_settings(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """AC#1: the real Settings ▸ Diagnostics ▸ Run Setup Wizard button."""
    from textual.widgets import Button

    app = _completed_app(monkeypatch, tmp_path)
    with patch_app_global("get_cli_setting", side_effect=_test_cli_setting):
        async with app.run_test(size=(180, 55)) as pilot:
            await _wait_until(
                pilot, lambda: type(app.screen).__name__ in ("HomeScreen", "ChatScreen")
            )
            await _wait_until(pilot, lambda: len(app.screen.query("#nav-settings")) == 1)
            app.screen.query_one("#nav-settings", Button).press()
            await _wait_until(
                pilot,
                lambda: app.current_tab == "settings"
                and type(app.screen).__name__ == "SettingsScreen",
            )
            settings = app.screen
            await pilot.pause(0.2)
            settings.query_one("#settings-category-diagnostics", Button).press()
            await pilot.pause(0.2)
            settings.query_one("#settings-run-setup-wizard", Button).press()
            await _wait_until(pilot, lambda: len(_wizards(app)) == 1)
            wizard = _wizards(app)[0]
            await _wait_until(pilot, lambda: app.screen is wizard)
            await pilot.pause(0.5)  # let the steps finish mounting

            # The wizard's cancel outcome (Exit setup / finish later) is a
            # dismiss with no result; what follows is the entry's route.
            wizard.dismiss(None)
            await _wait_until(pilot, lambda: not _wizards(app))
            await pilot.pause(0.5)

            assert app.screen is settings
            assert app.current_tab == "settings"


def test_open_wizard_reads_the_stack_by_attribute() -> None:
    """TASK-47115: the stack is read by attribute, not by name (the UI app
    lookup census), and a stand-in without one still answers None."""
    from types import SimpleNamespace

    from tldw_chatbook.UI.Wizards.setup_entry import open_wizard

    wizard = type("FirstRunSetupWizard", (), {})()
    assert open_wizard(SimpleNamespace(screen_stack=[object(), wizard])) is wizard
    assert open_wizard(SimpleNamespace(screen_stack=[object()])) is None
    assert open_wizard(SimpleNamespace(screen_stack=None)) is None
    assert open_wizard(SimpleNamespace()) is None
