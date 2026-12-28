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

from types import SimpleNamespace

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

    # "none" is the thinking-off switch (enable_thinking=false), not a level;
    # "high" stays, sent as the listed "xhigh" (TASK-47850 review round 1).
    assert offered == ("none", "low", "medium", "high", "xhigh")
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
    ) == ("none", "low", "high", "xhigh")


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
    await _window_probe(_props({"reasoning_effort_levels": ["low", "xhigh"]}))
    await _window_probe(_props({}))  # the server restarted with another model

    assert (
        reasoning_effort_values_sent("llama_cpp", EDITOR_LEVELS, endpoint=ENDPOINT)
        == TODAY
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "saved,sent",
    [("high", "xhigh"), ("xhigh", "xhigh"), ("none", "none"), (None, None),
     ("minimal", None)],
)
async def test_a_send_carries_only_a_level_the_server_accepts(saved, sent):
    """Every Console route builds its selection here, so none sends "high"."""
    from tldw_chatbook.Chat.console_chat_controller import (
        build_console_provider_selection_from_settings,
    )
    from tldw_chatbook.Chat.console_session_settings import ConsoleSessionSettings

    await _window_probe(_props({"reasoning_effort_levels": ["low", "xhigh"]}))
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
    assert other_server.reasoning_effort == saved  # the payload drops minimal


@pytest.mark.bootstrap_profile
@pytest.mark.asyncio
async def test_the_settings_model_default_selector_offers_the_reported_levels():
    from tldw_chatbook.UI.Screens.settings_screen import SettingsScreen

    options = SettingsScreen._model_profile_reasoning_effort_options
    assert options("llama_cpp", "m", {}, ENDPOINT) == TODAY
    await _window_probe(_props({"reasoning_effort_levels": ["low", "medium", "xhigh"]}))

    assert options("llama_cpp", "m", {}, ENDPOINT) == (
        "none", "low", "medium", "high", "xhigh"
    )
    assert options("llama_cpp", "m", {}) == TODAY


@pytest.mark.bootstrap_profile
@pytest.mark.asyncio
async def test_the_settings_selector_reads_the_server_an_override_sends_to(monkeypatch):
    """PR #4333 review round 2: the card passed its saved URL as a chat's own
    Endpoint, over the llama.cpp override a send without one reads."""
    from tldw_chatbook.UI.Screens.settings_screen import SettingsScreen

    override = "http://127.0.0.1:9931"
    monkeypatch.setenv("TLDW_CONSOLE_LLAMA_CPP_BASE_URL", override)
    support.record_server_reasoning_caps(
        override, {"reasoning_effort_levels": ["low", "medium", "xhigh"]}, model="m"
    )
    screen = SettingsScreen.__new__(SettingsScreen)
    config = {"api_settings": {"llama_cpp": {"api_url": ENDPOINT}}}
    shown = {"endpoint": ENDPOINT}
    app = SimpleNamespace(app_config=config)
    monkeypatch.setattr(screen, "app_instance", app, raising=False)
    monkeypatch.setattr(
        screen, "_provider_display_setting_values", lambda: shown, raising=False
    )

    def options():
        return screen._model_profile_enum_options(
            "llama_cpp", "m", "model_profile_reasoning_effort", None
        )

    assert ("high (sent as xhigh)", "high") in options()
    shown["endpoint"] = "http://127.0.0.1:7777"  # typed, not saved: that server
    assert ("high", "high") in options()

# --- TASK-47850 review round 1 -------------------------------------------------------


@pytest.mark.asyncio
async def test_high_is_kept_and_sent_as_xhigh_where_only_xhigh_is_listed():
    """Live (llama.cpp b10430 + Qwen3.8) the template aliases high to xhigh."""
    await _window_probe(_props({"reasoning_effort_levels": ["low", "medium", "xhigh"]}))

    assert support.server_sent_effort("high", ENDPOINT) == "xhigh"
    assert support.server_effort_note("high", ENDPOINT) == " (sent as xhigh)"
    for level in ("low", "medium", "xhigh", "none"):
        assert support.server_sent_effort(level, ENDPOINT) == level
        assert support.server_effort_note(level, ENDPOINT) == ""
    assert support.server_sent_effort("minimal", ENDPOINT) is None
    # No xhigh listed: high is rejected, as before.
    await _window_probe(_props({"reasoning_effort_levels": ["low", "medium"]}))
    assert support.server_sent_effort("high", ENDPOINT) is None
    # Nothing reported: sent as chosen.
    assert support.server_sent_effort("high", "http://127.0.0.1:9090") == "high"


@pytest.mark.bootstrap_profile
@pytest.mark.asyncio
async def test_the_settings_selector_labels_high_with_what_is_sent(monkeypatch):
    from tldw_chatbook.UI.Screens.settings_screen import SettingsScreen

    await _window_probe(_props({"reasoning_effort_levels": ["low", "medium", "xhigh"]}))
    screen = SettingsScreen.__new__(SettingsScreen)
    app = SimpleNamespace(app_config={})
    monkeypatch.setattr(screen, "app_instance", app, raising=False)
    monkeypatch.setattr(
        screen,
        "_provider_display_setting_values",
        lambda: {"endpoint": ENDPOINT},
        raising=False,
    )

    options = screen._model_profile_enum_options(
        "llama_cpp", "m", "model_profile_reasoning_effort", None
    )

    assert ("high (sent as xhigh)", "high") in options
    assert ("xhigh", "xhigh") in options


def _router(reports: dict[str, dict]):
    """A llama.cpp router: each model's own /props?model= answer."""

    def reply(request: httpx.Request) -> httpx.Response:
        assert request.url.path == "/props"
        return httpx.Response(200, json=reports[request.url.params.get("model", "")])

    return httpx.MockTransport(reply)


async def _probe_model(transport, model: str) -> None:
    async with httpx.AsyncClient(transport=transport) as client:
        await ContextWindowCache().resolve(
            ContextWindowTarget("llama_cpp", "llama_cpp", ENDPOINT, model), client
        )


def _selection(model: str, **values):
    from tldw_chatbook.Chat.console_chat_controller import (
        build_console_provider_selection_from_settings,
    )
    from tldw_chatbook.Chat.console_session_settings import (
        build_default_console_session_settings,
    )
    from dataclasses import replace

    config = {"api_settings": {"llama_cpp": {"api_url": ENDPOINT, "max_tokens": 4096}}}
    settings = replace(
        build_default_console_session_settings(config, "llama_cpp", model), **values
    )
    return build_console_provider_selection_from_settings(
        settings, app_config=config, workspace_context=None
    )


@pytest.mark.asyncio
async def test_a_router_keeps_each_models_report_apart():
    """Keyed by server, a 131k reasoner's report reached an 8k model's chat."""
    transport = _router(
        {
            "qwen": {
                "default_generation_settings": {"n_ctx": 131072},
                "chat_template_caps": {"reasoning_effort_levels": ["low", "xhigh"]},
            },
            "small": {
                "default_generation_settings": {"n_ctx": 8192},
                "chat_template_caps": {"supports_tools": True},
            },
        }
    )
    await _probe_model(transport, "qwen")
    await _probe_model(transport, "small")

    assert _selection("qwen").max_tokens == support.REASONING_DEFAULT_MAX_TOKENS
    assert _selection("small").max_tokens == 4096
    assert _selection("qwen", reasoning_effort="medium").reasoning_effort is None
    assert _selection("small", reasoning_effort="medium").reasoning_effort == "medium"
    assert reasoning_effort_values_sent(
        "llama_cpp", EDITOR_LEVELS, endpoint=ENDPOINT, model="small"
    ) == TODAY


@pytest.mark.asyncio
async def test_a_model_swap_uses_the_new_models_levels():
    """The first send after a swap read the old model's levels (stale)."""
    reports = {
        "a": _props({"reasoning_effort_levels": ["low", "medium"]}),
        "b": _props({"reasoning_effort_levels": ["low", "xhigh"]}),
    }
    transport = _router(reports)
    await _probe_model(transport, "a")

    # Swapped to b before its probe answered: a's levels do not apply.
    assert _selection("b", reasoning_effort="xhigh").reasoning_effort == "xhigh"
    # The swap's warm reads b (the settings write warms the new target).
    await _probe_model(transport, "b")
    assert _selection("b", reasoning_effort="medium").reasoning_effort is None
    assert _selection("a", reasoning_effort="medium").reasoning_effort == "medium"


@pytest.mark.asyncio
async def test_the_send_time_read_names_the_model():
    seen = []

    def reply(request: httpx.Request) -> httpx.Response:
        seen.append(dict(request.url.params))
        return httpx.Response(
            200, json=_props({"reasoning_effort_levels": ["low", "medium"]})
        )

    async with httpx.AsyncClient(transport=httpx.MockTransport(reply)) as client:
        await read_local_reasoning_metadata(
            client, ENDPOINT + "/props", headers=None, model="b"
        )

    assert seen == [{"model": "b", "autoload": "false"}]
    assert support.server_sent_effort("xhigh", ENDPOINT, "b") is None
    assert support.server_sent_effort("xhigh", ENDPOINT, "a") == "xhigh"


@pytest.mark.asyncio
async def test_a_chat_with_no_model_reads_the_report_its_send_recorded():
    """TASK-47850 review round 2: the reads record under the model the gateway
    resolved ("server-model"), while a blank-model chat looked up "", so it
    lost both the effort filter and the reasoning budget."""
    import asyncio

    from tldw_chatbook.Chat.console_provider_gateway import ConsoleProviderGateway

    def reply(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/v1/models":
            return httpx.Response(200, json={"data": [{"id": "server-model"}]})
        if request.url.path == "/props":
            assert request.url.params.get("model") == "server-model"
            return httpx.Response(
                200,
                json=_props({"supports_reasoning_effort": True,
                             "reasoning_effort_levels": ["low", "medium"]}),
            )
        return httpx.Response(200, json={"status": "ok"})

    selection = _selection("", reasoning_effort="high")
    assert not (selection.explicit_model or selection.configured_model)
    async with httpx.AsyncClient(transport=httpx.MockTransport(reply)) as client:
        gateway = ConsoleProviderGateway(http_client=client)
        resolution = await gateway.resolve_for_send(selection)
        assert resolution.ready and resolution.model == "server-model"
        while pending := {
            *gateway._context_window_refreshes,
            *gateway._reasoning_metadata_refreshes.values(),
        }:
            await asyncio.gather(*pending)

    after = _selection("", reasoning_effort="high")
    assert after.reasoning_effort is None
    assert after.max_tokens == support.REASONING_DEFAULT_MAX_TOKENS
    # Chat settings, which reads the chat's blank model, sees the same report.
    assert reasoning_effort_values_sent(
        "llama_cpp", EDITOR_LEVELS, endpoint=ENDPOINT, model=""
    ) == ("none", "low", "medium")


def _listing(*models: str) -> httpx.Response:
    return httpx.Response(200, json={"data": [{"id": name} for name in models]})


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("shape", "unread_gets_it"),
    [
        ("plain", True),  # nothing says router, no listing known
        ("one-listed", True),  # /v1/models lists exactly one model
        ("router-role", False),  # the no-model /props answered as a router
        ("two-listed", False),  # /v1/models lists two models
    ],
)
async def test_the_no_model_report_stands_only_for_a_one_model_server(
    shape, unread_gets_it
):
    """TASK-47850 review rounds 2-3. Round 2: a per-model "no reasoning" dropped its
    key, so the lookup fell back to the no-model report. Round 3: on a router
    a model whose own read had not landed got that report too, so an unknown
    8k model was sent 32,768; one under-budgeted send is the lesser harm."""
    no_model = _props({"supports_reasoning_effort": True,
                       "reasoning_effort_levels": ["low", "xhigh"]})
    if shape == "router-role":
        no_model["role"] = "router"
    transport = _router(
        {
            "": no_model,
            "small": {
                "default_generation_settings": {"n_ctx": 8192},
                "chat_template_caps": {"supports_tools": True},
            },
        }
    )
    if shape == "one-listed":
        support.note_server_default_model(ENDPOINT, "qwen", _listing("qwen"))
    if shape == "two-listed":
        support.note_server_default_model(ENDPOINT, "qwen", _listing("qwen", "small"))
    await _probe_model(transport, "")
    await _probe_model(transport, "small")

    # A model that reported no reasoning never reads the no-model report.
    assert _selection("small").max_tokens == 4096
    assert _selection("small", reasoning_effort="medium").reasoning_effort == "medium"
    # A model never read gets it only where it is the server's one model.
    unread = _selection("other", reasoning_effort="medium")
    assert unread.max_tokens == (
        support.REASONING_DEFAULT_MAX_TOKENS if unread_gets_it else 4096
    )
    assert unread.reasoning_effort == (None if unread_gets_it else "medium")


@pytest.mark.bootstrap_profile
@pytest.mark.asyncio
async def test_a_scheme_less_loopback_editor_reads_the_sends_report(monkeypatch):
    """TASK-47850 review round 3: the editors named the server by the raw Endpoint
    text, the send by its normalized URL, so a typed 127.0.0.1:8080 missed."""
    from tldw_chatbook.UI.Screens.settings_screen import SettingsScreen

    await _window_probe(_props({"reasoning_effort_levels": ["low", "medium", "xhigh"]}))
    screen = SettingsScreen.__new__(SettingsScreen)
    app = SimpleNamespace(app_config={})
    monkeypatch.setattr(screen, "app_instance", app, raising=False)
    monkeypatch.setattr(
        screen,
        "_provider_display_setting_values",
        lambda: {"endpoint": "127.0.0.1:8080"},
        raising=False,
    )

    options = screen._model_profile_enum_options(
        "llama_cpp", "m", "model_profile_reasoning_effort", None
    )

    assert ("high (sent as xhigh)", "high") in options
