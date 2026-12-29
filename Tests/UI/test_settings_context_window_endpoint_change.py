"""Settings ▸ Providers & Models: a Context window override across an
Endpoint change (TASK-47853).

Live (2026-12-19): a 262,144 override set for a llama.cpp model read
"unknown here" after the Endpoint changed, with no message.
"""

from __future__ import annotations

import pytest
from textual.widgets import Input

from Tests.private_profile import private_profile_test
from Tests.UI.test_settings_advanced_disclosures import _app, _open
from Tests.UI.test_settings_connect_rows import _SIZE, _text
from Tests.UI.test_settings_narrow_layout import _SettingsCssHarness

MODEL = "qwen-27b"


def _llama_app():
    app = _app()
    app.app_config["chat_defaults"] = {"provider": "llama_cpp", "model": MODEL}
    app.app_config["api_settings"] = {
        "llama_cpp": {"api_url": "http://127.0.0.1:8080", "model": MODEL}
    }
    app.app_config["model_capabilities"] = {
        "models": {MODEL: {"context_window": 262144}}
    }
    app.providers_models = {"llama_cpp": [MODEL]}
    return app


async def _endpoint(host, pilot, screen, url):
    screen.query_one("#settings-provider-endpoint-value", Input).value = url
    for _ in range(4):
        await pilot.pause()


async def _pick(pilot, screen, model):
    screen._set_model_field_value(model, quiet=False)  # as a choice does
    for _ in range(4):
        await pilot.pause()


@pytest.mark.asyncio
@private_profile_test
async def test_an_endpoint_edit_keeps_the_models_override(request):
    """The override follows the model: the same model on another server
    keeps its 262,144, before and after Save."""
    host = _SettingsCssHarness(_llama_app(), "settings")
    async with host.run_test(size=_SIZE) as pilot:
        screen = await _open(host, pilot)
        await _endpoint(host, pilot, screen, "http://127.0.0.1:9931")

        window = screen.query_one("#settings-model-context-window", Input)
        assert window.value == "262144"
        assert _text(screen, "#settings-model-context-window-source") == (
            "saved in config"
        )


@pytest.mark.asyncio
@private_profile_test
async def test_the_new_servers_model_says_where_the_override_is_saved(request):
    """Live (2026-12-19): the new server's model read "unknown here" and the
    override seemed gone. It says it is saved for the old model."""
    host = _SettingsCssHarness(_llama_app(), "settings")
    async with host.run_test(size=_SIZE) as pilot:
        screen = await _open(host, pilot)
        await _endpoint(host, pilot, screen, "http://127.0.0.1:9931")
        await _pick(pilot, screen, "Qwen3.5-27B-Q4_K_M.gguf")

        assert _text(screen, "#settings-model-context-window-status") == (
            "unknown here · the Console reads it from the server · the 262,144 "
            "override is saved for qwen-27b, not this model"
        )
        await _pick(pilot, screen, MODEL)
        assert _text(screen, "#settings-model-context-window-source") == (
            "saved in config"
        )


@pytest.mark.asyncio
@private_profile_test
async def test_choosing_another_model_without_an_endpoint_edit_says_nothing_new(
    request,
):
    host = _SettingsCssHarness(_llama_app(), "settings")
    async with host.run_test(size=_SIZE) as pilot:
        screen = await _open(host, pilot)
        await _pick(pilot, screen, "Qwen3.5-27B-Q4_K_M.gguf")

        assert _text(screen, "#settings-model-context-window-status") == (
            "unknown here · the Console reads it from the server"
        )


@pytest.mark.asyncio
@private_profile_test
async def test_revert_forgets_the_note_with_the_endpoint_edit(request):
    """TASK-47853 review round 1: the remembered override outlived Revert, so the
    note stayed on a card whose Endpoint was back to the saved one."""
    from tldw_chatbook.Widgets.confirmation_dialog import ConfirmationDialog

    host = _SettingsCssHarness(_llama_app(), "settings")
    async with host.run_test(size=_SIZE) as pilot:
        screen = await _open(host, pilot)
        await _endpoint(host, pilot, screen, "http://127.0.0.1:9931")
        await _pick(pilot, screen, "Qwen3.5-27B-Q4_K_M.gguf")
        assert "saved for qwen-27b" in _text(
            screen, "#settings-model-context-window-status"
        )

        await pilot.click("#settings-revert-category")
        for _ in range(20):
            await pilot.pause()
            if isinstance(host.screen, ConfirmationDialog):
                break
        await pilot.click("#confirm-button")
        for _ in range(8):
            await pilot.pause()
        assert screen._provider_draft_value("endpoint") is None
        await _pick(pilot, screen, "Qwen3.5-27B-Q4_K_M.gguf")

        assert _text(screen, "#settings-model-context-window-status") == (
            "unknown here · the Console reads it from the server"
        )
