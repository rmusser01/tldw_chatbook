"""TASK-47851: a reasoning model's default reply budget leaves room to answer.

Live (2026-12-19, llama.cpp + a reasoning model): Max tokens was 4,096, the
value every ``[api_settings.*]`` table in the shipped config template
carries (``Config_Files/default_config.toml``, llama_cpp's ``max_tokens``).
The Console's default chain takes it from that provider table
(``console_session_settings._console_default_layers``, PROVIDER_SCALARS), the
send selection carried it unchanged, and the model spent all of it on
``reasoning_content`` (finish_reason ``length``).

The tests build the send selection the way every Console route does
(``build_console_provider_selection_from_settings``), after the real
``/props`` probe or a real streamed thinking block taught the process that
the model reasons.
"""

from __future__ import annotations

from dataclasses import replace

import httpx
import pytest

from tldw_chatbook.Chat import console_provider_support as support
from tldw_chatbook.Chat.console_chat_controller import (
    build_console_provider_selection_from_settings,
)
from tldw_chatbook.Chat.console_context_window import (
    ContextWindowCache,
    ContextWindowTarget,
)
from tldw_chatbook.Chat.console_session_settings import (
    CONSOLE_SEND_OUTCOMES,
    build_default_console_session_settings,
)

ENDPOINT = "http://127.0.0.1:8080"
FACTORY = {"api_settings": {"llama_cpp": {"api_url": ENDPOINT, "max_tokens": 4096}}}


@pytest.fixture(autouse=True)
def _fresh_process_state(monkeypatch):
    monkeypatch.setattr(support, "_SERVER_REASONING", {}, raising=False)
    monkeypatch.setattr(support, "_REASONING_OBSERVED", set(), raising=False)
    CONSOLE_SEND_OUTCOMES.clear()
    from tldw_chatbook.Utils import egress

    monkeypatch.setattr(egress, "_config_enabled", lambda: True)
    monkeypatch.setattr(egress, "_config_allowed_hosts", frozenset)
    yield
    CONSOLE_SEND_OUTCOMES.clear()


async def _probe(*, n_ctx: int = 262144, reasons: bool = True) -> None:
    caps = {"supports_reasoning_effort": True} if reasons else {"supports_tools": True}
    payload = {"default_generation_settings": {"n_ctx": n_ctx}, "chat_template_caps": caps}

    async with httpx.AsyncClient(
        transport=httpx.MockTransport(lambda request: httpx.Response(200, json=payload))
    ) as client:
        await ContextWindowCache().resolve(
            ContextWindowTarget("llama_cpp", "llama_cpp", ENDPOINT, ""), client
        )


def _sent(app_config: dict, **chat) -> int | None:
    """The Max tokens a send of a new llama.cpp chat (plus ``chat``) carries."""
    settings = replace(
        build_default_console_session_settings(app_config, "llama_cpp", "m"), **chat
    )
    return build_console_provider_selection_from_settings(
        settings, app_config=app_config, workspace_context=None
    ).max_tokens


@pytest.mark.asyncio
async def test_a_server_reported_reasoner_gets_room_to_think_and_answer():
    assert _sent(FACTORY) == 4096  # nothing known about the server yet
    await _probe()

    assert _sent(FACTORY) == support.REASONING_DEFAULT_MAX_TOKENS


@pytest.mark.asyncio
async def test_the_budget_is_bounded_by_the_servers_window():
    await _probe(n_ctx=16384)

    assert _sent(FACTORY) == 8192  # half the window stays for input


@pytest.mark.asyncio
async def test_a_small_window_never_lowers_the_factory_value():
    await _probe(n_ctx=4096)

    assert _sent(FACTORY) == 4096


@pytest.mark.asyncio
async def test_a_server_that_does_not_reason_keeps_the_factory_value():
    await _probe(reasons=False)

    assert _sent(FACTORY) == 4096


def test_observed_thinking_marks_the_model_as_a_reasoner():
    from tldw_chatbook.Chat.console_chat_models import ConsoleMessageRole
    from tldw_chatbook.Chat.console_chat_store import ConsoleChatStore
    from tldw_chatbook.Chat.console_thinking_capture import ThinkingCapture
    from tldw_chatbook.Chat.console_provider_gateway import ProviderThinkingDelta

    assert _sent(FACTORY) == 4096
    store = ConsoleChatStore()
    session = store.create_session(title="reasoner")
    assistant = store.append_message(
        session.id, role=ConsoleMessageRole.ASSISTANT, content=""
    )
    live = ThinkingCapture(assistant_owner_id=assistant.id).observe(
        ProviderThinkingDelta(
            text="maze arithmetic",
            provider="llama_cpp",
            model="m",
            protocol="chat_completions",
            source_format="reasoning_content",
        )
    )
    store.replace_message_thinking(assistant.id, live.envelope)

    assert _sent(FACTORY) == support.REASONING_DEFAULT_MAX_TOKENS
    # Another model on the provider has not been seen thinking.
    other = build_default_console_session_settings(FACTORY, "llama_cpp", "other")
    assert (
        build_console_provider_selection_from_settings(
            other, app_config=FACTORY, workspace_context=None
        ).max_tokens
        == 4096
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "app_config,chat",
    [
        # This chat's own Max tokens.
        (FACTORY, {"max_tokens": 8192}),
        (FACTORY, {"max_tokens": 2048}),
        # A model default (Settings ▸ Providers & Models), even at 4,096.
        (
            {"api_settings": {"llama_cpp": {
                "api_url": ENDPOINT, "max_tokens": 4096,
                "model_defaults": {"m": {"max_tokens": 4096}},
            }}},
            {},
        ),
        # Console's Save as default.
        (
            {**FACTORY, "console": {"provider_defaults": {"llama_cpp": {"max_tokens": 4096}}}},
            {},
        ),
        # Console Behavior's global fallback.
        ({**FACTORY, "chat_defaults": {"max_tokens": 4096}}, {}),
        # A hand-edited provider table value other than the template's.
        ({"api_settings": {"llama_cpp": {"api_url": ENDPOINT, "max_tokens": 6000}}}, {}),
        # Blank: nothing is sent and the server decides.
        ({"api_settings": {"llama_cpp": {"api_url": ENDPOINT}}}, {}),
    ],
)
async def test_an_explicit_max_tokens_is_never_overridden(app_config, chat):
    await _probe()
    expected = build_default_console_session_settings(
        app_config, "llama_cpp", "m"
    ).max_tokens
    expected = chat.get("max_tokens", expected)

    assert _sent(app_config, **chat) == expected


@pytest.mark.asyncio
async def test_a_hosted_provider_keeps_its_value():
    """Hosted presets have their own output caps; this default is local only."""
    await _probe()
    config = {"api_settings": {"openai": {"max_tokens": 4096}}}
    settings = build_default_console_session_settings(config, "openai", "gpt-4.1")
    selection = build_console_provider_selection_from_settings(
        settings, app_config=config, workspace_context=None
    )
    assert selection.max_tokens == 4096


# --- The TASK-47844 copy names the budget the request carried ------------------
#
# Chat settings still shows the 4,096 the provider table holds while a
# reasoning model is sent 32,768; "Raise Max tokens" alone would have a user
# type 8,192 and lower the real budget. The copy says above what.


def _length_stop(request):
    import json

    if json.loads(request.content).get("stream"):
        return httpx.Response(
            200,
            text='data: {"choices":[{"delta":{"reasoning_content":"think"}}]}\n\n'
            'data: {"choices":[{"delta":{},"finish_reason":"length"}]}\n\n'
            "data: [DONE]\n\n",
        )
    return httpx.Response(
        200,
        json={
            "choices": [
                {"message": {"content": "", "reasoning_content": "think"},
                 "finish_reason": "length"}
            ]
        },
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("streaming", [True, False])
async def test_the_direct_llamacpp_stop_names_the_budget_sent(streaming):
    import json

    from tldw_chatbook.Chat.console_provider_gateway import (
        ConsoleProviderGateway,
        ConsoleProviderResolution,
    )
    from tldw_chatbook.Chat.provider_failures import console_failure_copy
    from tldw_chatbook.Provider_Contract import ChatReplyBudgetExhaustedError

    sent = []

    def respond(request):
        sent.append(json.loads(request.content).get("max_tokens"))
        return _length_stop(request)

    async with httpx.AsyncClient(transport=httpx.MockTransport(respond)) as client:
        gateway = ConsoleProviderGateway(http_client=client)
        with pytest.raises(ChatReplyBudgetExhaustedError) as caught:
            async for _item in gateway.stream_chat(
                ConsoleProviderResolution(
                    provider="llama_cpp",
                    execution_key="llama_cpp",
                    model="m",
                    base_url="http://localhost:9099",
                    ready=True,
                    streaming=streaming,
                    max_tokens=32768,
                    thinking_stream_disposition="displayable",
                    thinking_round_trip_version=1,
                ),
                [{"role": "user", "content": "maze"}],
            ):
                pass

    # The unverified 32,000 fallback window caps the reply: the copy names what
    # the wire carried, not the setting.
    (budget,) = sent
    assert 4096 < budget < 32768
    copy = console_failure_copy(caught.value, "Agent run failed")
    assert f"its whole {budget:,}-token Max tokens budget thinking" in copy
    assert f"Raise Max tokens above {budget:,} or lower Reasoning effort" in copy


def test_without_a_known_budget_the_copy_is_unchanged():
    from tldw_chatbook.Provider_Contract import ChatReplyBudgetExhaustedError

    for budget in (None, 0, True, "4096"):
        error = ChatReplyBudgetExhaustedError("llama.cpp", budget=budget)
        assert "used its whole Max tokens budget thinking. Raise Max tokens or" in str(
            error
        )
    plain = ChatReplyBudgetExhaustedError("OpenAI", reasoning=False, budget=4096)
    assert str(plain).endswith("Raise Max tokens above 4,096, then try again.")


@pytest.mark.bootstrap_profile
def test_the_generic_local_stop_names_the_budget_sent(monkeypatch):
    from types import SimpleNamespace
    from unittest.mock import Mock

    from tldw_chatbook.LLM_Calls import LLM_API_Calls_Local as local
    from tldw_chatbook.Provider_Contract import ChatReplyBudgetExhaustedError

    monkeypatch.setattr(
        local,
        "get_runtime_config_snapshot",
        lambda: SimpleNamespace(values={"api_settings": {}}),
    )

    def respond(session, url, **kwargs):
        response = Mock(status_code=200)
        response.headers = {"Content-Type": "application/json"}
        response.json.return_value = {
            "choices": [
                {"message": {"content": "", "reasoning_content": "think"},
                 "finish_reason": "length"}
            ]
        }
        return response

    monkeypatch.setattr("requests.Session.post", respond)
    with pytest.raises(ChatReplyBudgetExhaustedError) as caught:
        local._chat_with_openai_compatible_local_server(
            api_base_url="http://localhost:12345/v1",
            model_name="m",
            input_data=[{"role": "user", "content": "maze"}],
            max_tokens=32768,
            streaming=False,
            provider_name="llama.cpp",
        )
    assert "Raise Max tokens above 32,768" in caught.value.console_copy
