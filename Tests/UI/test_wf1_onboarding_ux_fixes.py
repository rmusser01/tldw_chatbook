"""Targeted UI tests for Workflow #1 (Zero-to-First-Reply Onboarding) UX fixes."""

from __future__ import annotations

import threading

import pytest
from textual.widgets import Button, Static

from Tests.private_profile import private_profile_test
from Tests.UI.test_console_local_server_probe_isolation import (
    ConsoleHarness,
    _blocked_provider_app,
    _wait_for,
)
from Tests.UI.test_settings_category_sweep import (
    DestinationHarness,
    _active_destination_screen,
    _build_test_app,
    _click_settings_category,
    _settle_settings,
)
from tldw_chatbook.UI.Screens.settings_search_index import FIELD_SEARCH_INDEX
from tldw_chatbook.Widgets.Console.console_endpoint_template_modal import (
    ConsoleEndpointTemplateModal,
)
from tldw_chatbook.Widgets.Console.console_setup_modal import (
    CONSOLE_SETUP_MODAL_LOOK_AGAIN_ID,
    ConsoleSetupModal,
)
from tldw_chatbook.state.settings_config_models import SettingsCategoryId


@pytest.mark.asyncio
@private_profile_test
async def test_look_again_surfaces_scanning_and_none_found_feedback(
    monkeypatch, request
) -> None:
    """WF1-2: Explicit 'Look again' click shows live scanning and empty-result feedback
    while mount-time auto-scan stays quiet."""
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    gate = threading.Event()
    calls = 0

    async def fake_discover(_config):
        nonlocal calls
        calls += 1
        if calls >= 2:
            gate.wait(timeout=5.0)
        return ()

    app = _blocked_provider_app()
    app.console_local_server_discovery = fake_discover
    notifications: list[str] = []

    host = ConsoleHarness(app)
    orig_notify = host.notify

    def capture_notify(message, *args, **kwargs):
        notifications.append(str(message))
        return orig_notify(message, *args, **kwargs)

    host.notify = capture_notify  # type: ignore[method-assign]

    async with host.run_test(size=(120, 40)) as pilot:
        console = host.screen_stack[-1]
        modal = console.query_one("#console-setup-modal", ConsoleSetupModal)
        look_again = modal.query_one(f"#{CONSOLE_SETUP_MODAL_LOOK_AGAIN_ID}", Button)
        await _wait_for(lambda: calls >= 1 and look_again.display, pilot)
        # Background mount-time scan stays quiet.
        assert str(look_again.label) == "Look again for a local server"
        assert look_again.disabled is False
        assert notifications == []

        # Explicit user click enters scanning state.
        look_again.press()
        await _wait_for(
            lambda: str(look_again.label) == "Looking for a local server…"
            and look_again.disabled,
            pilot,
        )

        # Unblock empty discovery -> clear "none found" state + port notification.
        gate.set()
        await _wait_for(
            lambda: str(look_again.label) == "Look again — none found"
            and not look_again.disabled,
            pilot,
        )
        assert any("No local server answered" in n for n in notifications)
        assert any("11434" in n for n in notifications)


@pytest.mark.asyncio
@private_profile_test
async def test_settings_custom_endpoints_offers_new_custom_endpoint_modal(
    request,
) -> None:
    """WF1-1: Providers & Models -> Custom endpoints offers 'New custom endpoint…'
    directly in Settings, eliminating the Console-blocked Catch-22."""
    app = _build_test_app()
    host = DestinationHarness(app, "settings")
    async with host.run_test(size=(120, 40)) as pilot:
        await _settle_settings(pilot)
        await _click_settings_category(pilot, "providers-models")
        screen = _active_destination_screen(host)
        disclosure = screen.query_one("#settings-advanced-custom-endpoints")
        disclosure.collapsed = False
        await pilot.pause()

        empty_copy = str(
            screen.query_one("#settings-custom-endpoints-empty", Static).render()
        )
        assert "New custom endpoint" in empty_copy
        assert "Console's Chat settings" not in empty_copy

        new_btn = screen.query_one("#settings-cep-new", Button)
        assert "New custom endpoint" in str(new_btn.label)
        new_btn.press()
        await pilot.pause(0.3)
        assert isinstance(host.screen, ConsoleEndpointTemplateModal)


def test_new_custom_endpoint_is_indexed_in_settings_search() -> None:
    entries = FIELD_SEARCH_INDEX[SettingsCategoryId.PROVIDERS_MODELS]
    assert any(
        widget_id == "settings-cep-new" and "custom endpoint" in label.lower()
        for widget_id, label in entries
    )


@pytest.mark.asyncio
@private_profile_test
async def test_settings_custom_endpoint_use_as_default_updates_chat_defaults(
    request,
) -> None:
    """WF1-1: 'Use as default' persists a named custom endpoint into chat_defaults
    and flips the row button to disabled 'Active default'."""
    from tldw_chatbook.config import save_settings_to_cli_config

    entry_data = {
        "local-proxy": {
            "display_name": "Local Proxy",
            "family": "openai_compatible",
            "base_url": "http://127.0.0.1:4000/v1",
            "models": ["proxy-model"],
        }
    }
    assert save_settings_to_cli_config({"custom_endpoints": entry_data})
    app = _build_test_app()
    app.app_config["custom_endpoints"] = entry_data
    host = DestinationHarness(app, "settings")
    async with host.run_test(size=(120, 40)) as pilot:
        await _settle_settings(pilot)
        await _click_settings_category(pilot, "providers-models")
        screen = _active_destination_screen(host)
        disclosure = screen.query_one("#settings-advanced-custom-endpoints")
        disclosure.collapsed = False
        await pilot.pause()

        use_btn = screen.query_one("#settings-cep-use-local-proxy", Button)
        assert str(use_btn.label) == "Use as default"
        assert use_btn.disabled is False
        use_btn.press()

        await _wait_for(
            lambda: any(
                str(b.label) == "Active default"
                for b in screen.query("#settings-cep-use-local-proxy")
            ),
            pilot,
        )
        updated_btn = screen.query_one("#settings-cep-use-local-proxy", Button)
        assert updated_btn.disabled is True
        assert app.app_config["chat_defaults"]["provider"] == "custom-ep:local-proxy"
        assert app.app_config["chat_defaults"]["model"] == "proxy-model"
