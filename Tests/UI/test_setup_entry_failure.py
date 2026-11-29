"""TASK-34100.10 (code review 2026-11-28): setup that cannot open says so, once.

A failure building the wizard was handled differently per origin. Settings
had no guard, so the exception left a Textual handler and closed the app;
the boot offer (``call_after_refresh`` -> ``_push_first_run_wizard``) was the
same. The palette and the app action each toasted "Failed to open setup
wizard: <exception text>"; recovery showed its error and re-offered its
prompt.

``open_setup_wizard`` is now the one place that catches: it logs the origin
and the exception type (never its text) and toasts once, for the re-run
origins and for boot. Boot then leaves the launch's own screen (Home) with
the toast naming the way back. Recovery still lets the error through, so its
worker reports it and re-offers "Continue setup?".
"""

from __future__ import annotations

import asyncio
import time
from collections.abc import Callable
from types import SimpleNamespace

import pytest
from loguru import logger

from Tests.UI.app_factory import _build_test_app
from tldw_chatbook.config import DEFAULT_CONFIG_FROM_TOML
from tldw_chatbook.UI.Wizards import setup_entry

# Two tests boot the real app, which reads the collection-time config source;
# the root conftest hands the shared bootstrap config back after each test.
pytestmark = pytest.mark.bootstrap_profile

_COULD_NOT_OPEN = (
    "Setup could not open. Try again from Settings ▸ Diagnostics ▸ Run Setup Wizard."
)
_SECRET = "the-exception-text-never-reaches-the-log-or-the-toast"
_WIZARD = "tldw_chatbook.UI.Wizards.FirstRunSetupWizard.FirstRunSetupWizard"


def _wizard_that_cannot_be_built(monkeypatch) -> None:
    def refuse(self, *args, **kwargs):
        raise RuntimeError(_SECRET)

    monkeypatch.setattr(f"{_WIZARD}.__init__", refuse)


class _Host:
    """An app stand-in an entry can push onto and toast from."""

    def __init__(self) -> None:
        self.screen_stack: list[object] = []
        self.pushed: list[object] = []
        self.notices: list[tuple[str, str | None]] = []

    def push_screen(self, screen, callback=None) -> None:
        self.pushed.append(screen)

    def notify(self, message, **kwargs) -> None:
        self.notices.append((str(message), kwargs.get("severity")))

    def _handle_first_run_wizard_result(self, result, **kwargs) -> None:
        raise AssertionError("no wizard was pushed, so nothing can finish")


@pytest.fixture
def errors():
    records: list[str] = []
    sink = logger.add(lambda message: records.append(str(message)), level="ERROR")
    yield records
    logger.remove(sink)


@pytest.mark.parametrize(
    "origin",
    [
        setup_entry.ORIGIN_SETTINGS,
        setup_entry.ORIGIN_PALETTE,
        setup_entry.ORIGIN_ACTION,
        setup_entry.ORIGIN_BOOT,
    ],
)
def test_a_wizard_that_cannot_be_built_is_reported_once(
    monkeypatch, errors, origin
) -> None:
    _wizard_that_cannot_be_built(monkeypatch)
    host = _Host()

    assert setup_entry.open_setup_wizard(host, origin=origin) is False

    assert host.pushed == []
    assert host.notices == [(_COULD_NOT_OPEN, "error")]
    [record] = errors
    assert f"origin={origin}" in record and "error_type=RuntimeError" in record
    assert _SECRET not in record


def test_recovery_still_lets_the_error_through_for_its_re_offer(monkeypatch) -> None:
    """``_handle_first_run_recovery_result``'s worker reports it and re-offers."""
    _wizard_that_cannot_be_built(monkeypatch)
    host = _Host()

    with pytest.raises(RuntimeError):
        setup_entry.open_setup_wizard(host, origin=setup_entry.ORIGIN_RECOVERY)

    assert host.notices == []


def test_the_palette_toasts_once_and_not_the_exception_text(monkeypatch) -> None:
    from tldw_chatbook.app import SetupWizardProvider

    _wizard_that_cannot_be_built(monkeypatch)
    host = _Host()

    SetupWizardProvider(SimpleNamespace(app=host)).handle_setup_wizard_action(
        "run_setup_wizard"
    )

    assert host.notices == [(_COULD_NOT_OPEN, "error")]


def test_the_app_action_toasts_once_and_not_the_exception_text(monkeypatch) -> None:
    """The Console's setup-blocked link runs ``app.run_setup_wizard``."""
    from tldw_chatbook.app import TldwCli

    _wizard_that_cannot_be_built(monkeypatch)
    host = _Host()

    TldwCli.action_run_setup_wizard(host)

    assert host.notices == [(_COULD_NOT_OPEN, "error")]


# -- the real app ----------------------------------------------------------

_SETTLE_SECONDS = 30.0  # a boot under machine load; a green run settles in ~3 s


async def _wait_until(pilot, condition: Callable[[], bool], *, context: str) -> None:
    deadline = time.monotonic() + _SETTLE_SECONDS
    while time.monotonic() < deadline:
        if condition():
            return
        await pilot.pause()
        await asyncio.sleep(0.05)
    assert condition(), f"not met within {_SETTLE_SECONDS:.0f} s: {context}"


def _no_provider_keys(monkeypatch) -> None:
    for table in DEFAULT_CONFIG_FROM_TOML["api_settings"].values():
        if isinstance(table, dict) and isinstance(table.get("api_key_env_var"), str):
            monkeypatch.delenv(table["api_key_env_var"], raising=False)


def _spy_notices(monkeypatch, app) -> list[str]:
    seen: list[str] = []
    real_notify = app.notify

    def spy(message, *args, **kwargs):
        seen.append(str(message))
        return real_notify(message, *args, **kwargs)

    monkeypatch.setattr(app, "notify", spy)
    return seen


def _wizards(app) -> list[object]:
    return [s for s in app.screen_stack if type(s).__name__ == "FirstRunSetupWizard"]


@pytest.mark.asyncio
async def test_a_settings_rerun_that_cannot_open_keeps_the_app_on_settings(
    monkeypatch,
) -> None:
    """The real Settings ▸ Diagnostics ▸ Run Setup Wizard button."""
    from textual.widgets import Button

    app = _build_test_app(configured_default="settings")
    app._cli_no_splash = True
    notices = _spy_notices(monkeypatch, app)

    async with app.run_test(size=(180, 55)) as pilot:
        await _wait_until(
            pilot,
            lambda: type(app.screen).__name__ == "SettingsScreen",
            context=f"Settings to open; stack={[type(s).__name__ for s in app.screen_stack]}",
        )
        settings = app.screen
        await pilot.pause(0.2)
        settings.query_one("#settings-category-diagnostics", Button).press()
        await _wait_until(
            pilot,
            lambda: len(settings.query("#settings-run-setup-wizard")) == 1,
            context="the Diagnostics pane to show Run Setup Wizard",
        )
        _wizard_that_cannot_be_built(monkeypatch)

        settings.query_one("#settings-run-setup-wizard", Button).press()
        await _wait_until(
            pilot,
            lambda: _COULD_NOT_OPEN in notices,
            context=f"the toast; notices={notices}, running={app.is_running}",
        )
        await pilot.pause(0.2)

        assert app.is_running
        assert app.screen is settings
        assert _wizards(app) == []
        assert notices.count(_COULD_NOT_OPEN) == 1
        assert not [n for n in notices if _SECRET in n], notices


@pytest.mark.asyncio
async def test_a_boot_offer_that_cannot_open_leaves_home_and_the_way_back(
    monkeypatch,
) -> None:
    """Boot catches too: the launch's screen stays, with the toast's way back."""
    _no_provider_keys(monkeypatch)
    app = _build_test_app(first_run_setup_completed=False)
    app._cli_no_splash = True
    notices = _spy_notices(monkeypatch, app)
    _wizard_that_cannot_be_built(monkeypatch)

    async with app.run_test(size=(140, 40)) as pilot:
        await _wait_until(
            pilot,
            lambda: _COULD_NOT_OPEN in notices,
            context=f"the toast; notices={notices}, "
            f"stack={[type(s).__name__ for s in app.screen_stack]}",
        )
        await pilot.pause(0.2)

        assert app.is_running
        assert type(app.screen).__name__ == "HomeScreen"
        assert _wizards(app) == []
        assert notices.count(_COULD_NOT_OPEN) == 1
