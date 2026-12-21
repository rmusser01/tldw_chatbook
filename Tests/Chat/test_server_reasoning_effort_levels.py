"""TASK-47850: offer only the reasoning-effort levels the server accepts.

Live (2026-12-19, llama.cpp + a reasoning model): Settings ▸ Providers &
Models offered none/low/medium/high/xhigh while the server's ``/props``
``chat_template_caps.reasoning_effort_levels`` listed low/medium/xhigh and
the template rejected "high". The editors' list came only from the static
``_TEMPLATE_SAFE_EFFORTS``; nothing read the reported levels.

These tests feed the real ``/props`` readers (the chat-open window probe and
the send-time reasoning metadata read) through an HTTP mock, then read the
offered list and the wire payload the way the editors and the request do.
"""

from __future__ import annotations

import httpx
import pytest

from tldw_chatbook.Chat import console_provider_support as support
from tldw_chatbook.Chat.console_context_window import (
    ContextWindowCache,
    ContextWindowTarget,
    read_local_reasoning_metadata,
)
from tldw_chatbook.Chat.console_provider_support import (
    reasoning_effort_values_sent,
)

ENDPOINT = "http://127.0.0.1:8080"
EDITOR_LEVELS = ("none", "minimal", "low", "medium", "high", "xhigh")
TODAY = ("none", "low", "medium", "high", "xhigh")


@pytest.fixture(autouse=True)
def _fresh_levels(monkeypatch):
    monkeypatch.setattr(support, "_SERVER_REASONING", {}, raising=False)
    from tldw_chatbook.Utils import egress

    monkeypatch.setattr(egress, "_config_enabled", lambda: True)
    monkeypatch.setattr(egress, "_config_allowed_hosts", frozenset)


def _props(caps: dict) -> dict:
    return {
        "default_generation_settings": {"n_ctx": 262144},
        "chat_template": "{{ messages }}",
        "chat_template_caps": caps,
    }


async def _window_probe(payload: dict) -> None:
    def reply(request: httpx.Request) -> httpx.Response:
        assert request.url.path == "/props"
        return httpx.Response(200, json=payload)

    async with httpx.AsyncClient(transport=httpx.MockTransport(reply)) as client:
        await ContextWindowCache().resolve(
            ContextWindowTarget("llama_cpp", "llama_cpp", ENDPOINT, ""), client
        )


@pytest.mark.asyncio
async def test_reported_levels_narrow_the_offer_after_the_chat_open_probe():
    await _window_probe(
        _props({"supports_reasoning_effort": True,
                "reasoning_effort_levels": ["low", "medium", "xhigh"]})
    )

    offered = reasoning_effort_values_sent(
        "llama_cpp", EDITOR_LEVELS, endpoint=ENDPOINT + "/v1/chat/completions"
    )

    # "none" is the thinking-off switch (enable_thinking=false), not a level.
    assert offered == ("none", "low", "medium", "xhigh")
    # Another server, or a caller that does not know its endpoint, is unchanged.
    assert reasoning_effort_values_sent("llama_cpp", EDITOR_LEVELS) == TODAY
    assert (
        reasoning_effort_values_sent(
            "llama_cpp", EDITOR_LEVELS, endpoint="http://127.0.0.1:9090"
        )
        == TODAY
    )


@pytest.mark.asyncio
async def test_the_send_time_props_read_records_the_levels_too():
    def reply(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200, json=_props({"reasoning_effort_levels": ["low", "xhigh"]})
        )

    async with httpx.AsyncClient(transport=httpx.MockTransport(reply)) as client:
        await read_local_reasoning_metadata(client, ENDPOINT + "/props", headers=None)

    assert reasoning_effort_values_sent(
        "llama_cpp", EDITOR_LEVELS, endpoint=ENDPOINT
    ) == ("none", "low", "xhigh")


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "caps",
    [{}, {"supports_tools": True}, {"reasoning_effort_levels": []},
     {"reasoning_effort_levels": "low"}, {"reasoning_effort_levels": [1, 2]}],
)
async def test_nothing_reported_keeps_todays_list(caps):
    await _window_probe(_props(caps))

    assert (
        reasoning_effort_values_sent("llama_cpp", EDITOR_LEVELS, endpoint=ENDPOINT)
        == TODAY
    )


@pytest.mark.asyncio
async def test_a_later_report_without_levels_forgets_the_old_ones():
    await _window_probe(_props({"reasoning_effort_levels": ["low"]}))
    await _window_probe(_props({}))  # the server restarted with another model

    assert (
        reasoning_effort_values_sent("llama_cpp", EDITOR_LEVELS, endpoint=ENDPOINT)
        == TODAY
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "saved,sent", [("high", None), ("xhigh", "xhigh"), ("none", "none"), (None, None)]
)
async def test_a_send_carries_only_a_level_the_server_accepts(saved, sent):
    """Every Console route builds its selection here, so none sends "high"."""
    from tldw_chatbook.Chat.console_chat_controller import (
        build_console_provider_selection_from_settings,
    )
    from tldw_chatbook.Chat.console_session_settings import ConsoleSessionSettings

    await _window_probe(_props({"reasoning_effort_levels": ["low", "medium", "xhigh"]}))
    settings = ConsoleSessionSettings(
        provider="llama_cpp", model="m", base_url=ENDPOINT, reasoning_effort=saved
    )

    selection = build_console_provider_selection_from_settings(
        settings, app_config={}, workspace_context=None
    )
    other_server = build_console_provider_selection_from_settings(
        ConsoleSessionSettings(
            provider="llama_cpp",
            model="m",
            base_url="http://127.0.0.1:9090",
            reasoning_effort=saved,
        ),
        app_config={},
        workspace_context=None,
    )

    assert selection.reasoning_effort == sent
    assert other_server.reasoning_effort == saved


@pytest.mark.asyncio
async def test_the_settings_model_default_selector_offers_the_reported_levels():
    from tldw_chatbook.UI.Screens.settings_screen import SettingsScreen

    options = SettingsScreen._model_profile_reasoning_effort_options
    assert options("llama_cpp", "m", {}, ENDPOINT) == TODAY
    await _window_probe(_props({"reasoning_effort_levels": ["low", "medium", "xhigh"]}))

    assert options("llama_cpp", "m", {}, ENDPOINT) == ("none", "low", "medium", "xhigh")
    assert options("llama_cpp", "m", {}) == TODAY
