"""Native seed qualification must survive the real Console/common/HTTP route."""

import json
from copy import deepcopy
from dataclasses import fields, replace
from types import SimpleNamespace

import pytest
import requests

from tldw_chatbook.Chat import Chat_Functions
from tldw_chatbook.Chat.Chat_Deps import ChatBadRequestError, ChatProviderError
from tldw_chatbook.Chat.console_provider_gateway import (
    ConsoleProviderGateway,
    ConsoleProviderResolution,
)
from tldw_chatbook.Chat.reasoning_prefill import (
    PrefillCapability,
    PrefillSnapshot,
    PrefillUnsupportedError,
    PrefillValue,
)
from tldw_chatbook.LLM_Calls import deepseek, provider_sessions
from tldw_chatbook.LLM_Calls import reasoning_prefill as native

pytestmark = pytest.mark.bootstrap_profile


SEED = PrefillSnapshot(
    "turn-a", PrefillValue(text=" First,\n\tCANARY-native-π "), "next_send", 1
)
URL = "https://api.deepseek.com/beta"


def target(**changes):
    values = {
        "provider": "deepseek",
        "api_mode": "chat_completions",
        "request_url": URL + "/chat/completions",
        "model": "deepseek-v4-flash",
        "server_version": None,
        "template_sha256": None,
        "served_model_sha256": None,
        "thinking_enabled": None,
        "tools_enabled": False,
        "response_prefill": False,
    }
    values.update(changes)
    return native.build_prefill_target(**values)


def capability(value=None, **changes):
    values = {
        "target": value or target(),
        "status": "supported",
        "reason_code": "qualified",
        "wire_format": "deepseek_prefix",
        "echo": "suffix",
        "supports_tools": False,
        "supports_response_prefill": False,
        "evidence_ref": "test-only",
    }
    values.update(changes)
    return PrefillCapability(**values)


def resolution(**changes):
    values = {
        "provider": "deepseek",
        "execution_key": "deepseek",
        "base_url": URL,
        "model": "deepseek-v4-flash",
        "ready": True,
        "api_key": "test-key",
        "streaming": False,
    }
    values.update(changes)
    return ConsoleProviderResolution(**values)


def test_projection_preserves_literal_and_detaches_all_inputs():
    source = {
        "model": "deepseek-v4-flash",
        "messages": [{"role": "user", "content": "Solve"}],
    }
    wire = native.build_native_prefill_payload(
        source, target=target(), capability=capability(), seed=SEED
    )
    assert wire["messages"][-1] == {
        "role": "assistant",
        "content": "",
        "prefix": True,
        "reasoning_content": SEED.value.text,
    }
    wire["messages"][0]["content"] = "changed"
    assert source["messages"] == [{"role": "user", "content": "Solve"}]


@pytest.mark.parametrize("streaming", [False, True])
def test_real_gateway_common_caller_final_post(monkeypatch, wire_http, streaming):
    gateway = ConsoleProviderGateway(config_provider=dict)
    monkeypatch.setattr(
        gateway, "resolve_reasoning_prefill", lambda value: capability(value)
    )
    selected = resolution(streaming=streaming)
    prepared = gateway.prepare_chat_request(
        selected, [{"role": "user", "content": "Solve"}], reasoning_prefill=SEED
    )
    result = Chat_Functions.chat_api_call(
        **gateway._chat_api_kwargs_from_prepared(selected, prepared)
    )
    if streaming:
        assert "Suffix" in "".join(result)
    else:
        assert result["choices"][0]["message"]["reasoning_content"] == "Suffix"
    assert wire_http.calls[0][0] == URL + "/chat/completions"
    assert wire_http.calls[0][1]["allow_redirects"] is False
    assert wire_http.calls[0][1]["json"]["messages"][-1] == {
        "role": "assistant",
        "content": "",
        "prefix": True,
        "reasoning_content": SEED.value.text,
    }
    assert len(wire_http.calls[0][1]["json"]["messages"]) == 2
    assert SEED.value.text not in repr(prepared)


@pytest.mark.parametrize(
    "change", ["mode", "off", "tools", "answer", "endpoint", "unverified"]
)
def test_projection_refuses_inconsistent_facts(change):
    wanted = target()
    evidence = capability()
    payload = {
        "model": wanted.model,
        "messages": [{"role": "user", "content": "Solve"}],
    }
    if change == "mode":
        wanted = replace(wanted, api_mode="responses")
        evidence = capability(wanted)
    elif change == "off":
        payload["thinking"] = {"type": "disabled"}
    elif change == "tools":
        payload["tools"] = [{"type": "function", "function": {"name": "example"}}]
    elif change == "answer":
        wanted = replace(wanted, response_prefill=True)
    elif change == "endpoint":
        wanted = target(request_url="https://api.deepseek.com/chat/completions")
    else:
        evidence = capability(status="unverified")
    with pytest.raises(PrefillUnsupportedError):
        native.build_native_prefill_payload(
            payload, target=wanted, capability=evidence, seed=SEED
        )


@pytest.fixture
def wire_http(monkeypatch):
    class HTTP:
        def __init__(self):
            self.calls = []
            self.status = 200
            self.error = None
            self.stream_error = None
            self.replacements = []
            self.provider_error = None

        def post(self, url, **kwargs):
            self.calls.append((url, deepcopy(kwargs)))
            if self.error:
                raise self.error
            response = requests.Response()
            response.status_code = self.status
            response._content_consumed = True
            response.headers["Location"] = (
                "https://replacement.invalid/beta/chat/completions"
            )
            if 300 <= self.status < 400 and kwargs.get("allow_redirects", True):
                self.replacements.append(response.headers["Location"])

            body = {
                "choices": [
                    {
                        "index": 0,
                        "message": {
                            "role": "assistant",
                            "content": "Answer",
                            "reasoning_content": "Suffix",
                        },
                        "finish_reason": "stop",
                    }
                ]
            }
            if self.provider_error is not None:
                body = {"error": {"message": self.provider_error}}
            response._content = json.dumps(body).encode()
            if self.status >= 400:
                response.reason = SEED.value.text
                response._content = SEED.value.text.encode()

            def frame(value):
                return f"data: {json.dumps(value)}\n\n".encode()

            def chunks(**kwargs):
                if self.provider_error is not None:
                    yield frame(body)
                    return
                yield frame(
                    {
                        "choices": [
                            {
                                "index": 0,
                                "delta": {
                                    "reasoning_content": "Suffix",
                                    "content": "Answer",
                                },
                                "finish_reason": None,
                            }
                        ]
                    }
                )
                if self.stream_error:
                    raise self.stream_error
                yield frame(
                    {"choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}]}
                )
                yield frame(
                    {
                        "choices": [],
                        "usage": {
                            "prompt_tokens": 3,
                            "completion_tokens": 2,
                            "total_tokens": 5,
                        },
                    }
                )
                yield b"data: [DONE]\n\n"

            response.iter_content = chunks
            return response

    http = HTTP()
    monkeypatch.setattr(provider_sessions, "get_session", lambda *args: http)
    return http


def prepared_gateway(monkeypatch, selected=None, **kwargs):
    gateway = ConsoleProviderGateway(config_provider=dict)
    monkeypatch.setattr(
        gateway,
        "resolve_reasoning_prefill",
        lambda value: capability(
            value, supports_tools=True, supports_response_prefill=True
        ),
    )
    selected = selected or resolution()
    prepared = gateway.prepare_chat_request(
        selected,
        [{"role": "system", "content": "System"}, {"role": "user", "content": "Solve"}],
        reasoning_prefill=SEED,
        **kwargs,
    )
    return gateway, selected, prepared


@pytest.mark.parametrize("streaming", [False, True])
@pytest.mark.asyncio
async def test_actual_async_gateway_retains_native_wire(
    monkeypatch, wire_http, streaming
):
    gateway, selected, prepared = prepared_gateway(
        monkeypatch, resolution(streaming=streaming)
    )
    chunks = [
        item
        async for item in gateway.stream_chat(
            selected, prepared, reasoning_prefill=SEED
        )
    ]
    assert "Answer" in "".join(item for item in chunks if isinstance(item, str))
    from tldw_chatbook.Chat.console_provider_gateway import ProviderThinkingDelta

    thinking = [item for item in chunks if isinstance(item, ProviderThinkingDelta)]
    assert "".join(item.text for item in thinking) == "Suffix"
    assert all(item.prefill_replay_eligible is False for item in thinking)
    assert wire_http.calls[0][0] == URL + "/chat/completions"
    assert (
        wire_http.calls[0][1]["json"]["messages"][-1]["reasoning_content"]
        == SEED.value.text
    )


@pytest.mark.parametrize("where", ["gateway", "http"])
@pytest.mark.parametrize("change", ["url", "normal_route", "model", "mode", "off"])
def test_changed_destination_never_contacts_replacement(
    monkeypatch, wire_http, where, change
):
    gateway, selected, prepared = prepared_gateway(monkeypatch)
    kwargs = gateway._chat_api_kwargs_from_prepared(selected, prepared)
    Chat_Functions.chat_api_call(**kwargs)
    assert len(wire_http.calls) == 1
    wire_http.calls.clear()
    changes = {
        "url": {"base_url": "https://replacement.invalid/beta"},
        "normal_route": {"base_url": "https://api.deepseek.com"},
        "model": {"model": "other-model"},
        "mode": {"api_mode": "responses"},
        "off": {"thinking_effort": "off"},
    }[change]
    with pytest.raises((PrefillUnsupportedError, ChatBadRequestError)):
        if where == "gateway":
            changed = replace(selected, **changes)
            kwargs = gateway._chat_api_kwargs_from_prepared(changed, prepared)
        else:
            kwargs.update(
                {
                    ("api_base_url" if key == "base_url" else key): value
                    for key, value in changes.items()
                }
            )
        Chat_Functions.chat_api_call(**kwargs)
    assert wire_http.calls == []


@pytest.mark.parametrize("streaming", [False, True])
@pytest.mark.parametrize("failure", ["redirect", "http", "retryable", "network", "stream"])
def test_seeded_errors_are_private_and_redirects_never_follow(
    monkeypatch, wire_http, streaming, failure
):
    if failure == "stream" and not streaming:
        pytest.skip("Iteration is streaming-only")
    gateway, selected, prepared = prepared_gateway(
        monkeypatch, resolution(streaming=streaming)
    )
    kwargs = gateway._chat_api_kwargs_from_prepared(selected, prepared)
    control = Chat_Functions.chat_api_call(**kwargs)
    if streaming:
        list(control)
    wire_http.calls.clear()
    if failure == "redirect":
        wire_http.status = 307
    elif failure in {"http", "retryable"}:
        wire_http.status = 400 if failure == "http" else 503
    elif failure == "network":
        wire_http.error = requests.ConnectionError(SEED.value.text)
    else:
        wire_http.stream_error = RuntimeError(SEED.value.text)
    from loguru import logger

    logs = []
    sink = logger.add(lambda event: logs.append(str(event)))
    try:
        with pytest.raises(Exception) as raised:
            result = Chat_Functions.chat_api_call(**kwargs)
            if streaming:
                list(result)
    finally:
        logger.remove(sink)
    import traceback

    assert SEED.value.text not in "".join(traceback.format_exception(raised.value))
    assert SEED.value.text not in "".join(logs)
    assert wire_http.replacements == []
    assert len(wire_http.calls) == 1
    assert wire_http.calls[0][1]["allow_redirects"] is False


def test_combined_native_wire_and_accounting_share_one_owner(monkeypatch, wire_http):
    from tldw_chatbook.Chat.console_history_budget import count_console_messages_tokens
    from tldw_chatbook.Chat.console_prepared_request import thaw_json

    gateway, selected, prepared = prepared_gateway(
        monkeypatch, resolution(reasoning_effort="high"), response_prefill=" Answer:\n"
    )
    Chat_Functions.chat_api_call(
        **gateway._chat_api_kwargs_from_prepared(selected, prepared)
    )
    payload = wire_http.calls[0][1]["json"]
    assert payload["thinking"] == {"type": "enabled"}
    assert payload["reasoning_effort"] == "high"
    assert payload["messages"] == thaw_json(prepared.messages)
    assert payload["messages"][-1] == {
        "role": "assistant",
        "content": " Answer:\n",
        "prefix": True,
        "reasoning_content": SEED.value.text,
    }
    assert prepared.accounting.total_input_tokens == count_console_messages_tokens(
        payload["messages"], selected.model
    )


@pytest.mark.asyncio
async def test_controller_combination_uses_only_native_prefix(monkeypatch, wire_http):
    from tldw_chatbook.Chat.console_chat_controller import ConsoleChatController
    from tldw_chatbook.Chat.console_chat_models import ConsoleMessageRole
    from tldw_chatbook.Chat.console_chat_store import ConsoleChatStore

    gateway = ConsoleProviderGateway(config_provider=dict)
    monkeypatch.setattr(
        gateway,
        "resolve_reasoning_prefill",
        lambda value: capability(value, supports_response_prefill=True),
    )
    store = ConsoleChatStore()
    session = store.ensure_session(title="Native")
    assistant = store.append_message(
        session.id, role=ConsoleMessageRole.ASSISTANT, content=""
    )
    controller = ConsoleChatController(store=store, provider_gateway=gateway)
    result = await controller._run_direct_provider_reply(
        resolution=resolution(),
        provider_messages=[{"role": "user", "content": "Solve"}],
        assistant_message_id=assistant.id,
        prepare_retry=False,
        variant_mode=False,
        prefill="Answer: ",
        prefill_from_one_shot=False,
        one_shot_prefill_revision=None,
        citation_repair_session=None,
        stream_signals=None,
        reasoning_prefill=SEED,
    )
    assert result.accepted
    messages = wire_http.calls[0][1]["json"]["messages"]
    assert len(messages) == 2
    assert messages[-1] == {
        "role": "assistant",
        "content": "Answer: ",
        "prefix": True,
        "reasoning_content": SEED.value.text,
    }


@pytest.mark.parametrize("failure", ["http", "network", "stream"])
def test_private_errors_do_not_retain_raw_exception_context(
    monkeypatch, wire_http, failure
):
    gateway, selected, prepared = prepared_gateway(
        monkeypatch, resolution(streaming=failure == "stream")
    )
    if failure == "http":
        wire_http.status = 400
    elif failure == "network":
        wire_http.error = requests.ConnectionError(SEED.value.text)
    else:
        wire_http.stream_error = ValueError(SEED.value.text)
    with pytest.raises(Exception) as raised:
        result = Chat_Functions.chat_api_call(
            **gateway._chat_api_kwargs_from_prepared(selected, prepared)
        )
        if failure == "stream":
            list(result)
    error = raised.value
    while error is not None:
        assert SEED.value.text not in str(error)
        error = error.__context__


@pytest.mark.parametrize("streaming", [False, True])
def test_no_seed_wire_keeps_ordinary_behavior(monkeypatch, wire_http, streaming):
    gateway = ConsoleProviderGateway(config_provider=dict)
    selected = resolution(streaming=streaming, reasoning_effort="none", model="deepseek-flash")
    original = [{"role": "user", "content": "Ordinary"}]
    prepared = gateway.prepare_chat_request(selected, original)
    result = Chat_Functions.chat_api_call(
        **gateway._chat_api_kwargs_from_prepared(selected, prepared)
    )
    if streaming:
        list(result)
    options = wire_http.calls[0][1]
    assert "allow_redirects" not in options
    assert options["json"]["messages"] == original
    assert "thinking" not in options["json"]
    assert options["json"]["reasoning_effort"] == "none"


@pytest.mark.parametrize(
    "combination", ["tools", "answer", "mode", "off", "normal", "unverified"]
)
def test_gateway_refusals_have_compatible_success_control(
    monkeypatch, wire_http, combination
):
    gateway, selected, prepared = prepared_gateway(monkeypatch)
    Chat_Functions.chat_api_call(
        **gateway._chat_api_kwargs_from_prepared(selected, prepared)
    )
    wire_http.calls.clear()
    monkeypatch.setattr(
        gateway, "resolve_reasoning_prefill", lambda value: capability(value)
    )
    options = {"reasoning_prefill": SEED}
    if combination == "tools":
        options["tools"] = [
            {
                "type": "function",
                "function": {"name": "example", "parameters": {"type": "object"}},
            }
        ]
    elif combination == "answer":
        options["response_prefill"] = "Answer:"
    elif combination == "mode":
        selected = replace(selected, api_mode="responses")
    elif combination == "off":
        selected = replace(selected, thinking_effort="off")
    elif combination == "normal":
        selected = replace(selected, base_url="https://api.deepseek.com")
    else:
        monkeypatch.setattr(
            gateway, "resolve_reasoning_prefill", native.resolve_native_prefill
        )
    with pytest.raises(PrefillUnsupportedError):
        request = gateway.prepare_chat_request(
            selected, [{"role": "user", "content": "Solve"}], **options
        )
        Chat_Functions.chat_api_call(
            **gateway._chat_api_kwargs_from_prepared(selected, request)
        )
    assert wire_http.calls == []


def test_supported_tools_and_default_thinking_are_preserved(monkeypatch, wire_http):
    tools = [
        {
            "type": "function",
            "function": {"name": "example", "parameters": {"type": "object"}},
        }
    ]
    gateway, selected, prepared = prepared_gateway(monkeypatch, tools=tools)
    Chat_Functions.chat_api_call(
        **gateway._chat_api_kwargs_from_prepared(selected, prepared)
    )
    wire = wire_http.calls[0][1]["json"]
    assert wire["tools"] == tools
    assert "thinking" not in wire
    assert "reasoning_effort" not in wire
    assert len(wire["messages"]) == 3


def test_native_input_is_mandatory_and_never_silently_truncated(monkeypatch):
    gateway = ConsoleProviderGateway(config_provider=dict)
    monkeypatch.setattr(
        gateway, "resolve_reasoning_prefill", lambda value: capability(value)
    )
    many = PrefillSnapshot("turn", PrefillValue(text="seed " * 750), "next_send", 2)
    request = gateway.prepare_chat_request(
        resolution(),
        [{"role": "user", "content": "Solve"}],
        reasoning_prefill=many,
        context_window_override_tokens=600,
    )
    assert request.known_overflow
    assert request.messages[-1]["reasoning_content"] == many.value.text


def test_qualification_stays_unverified_for_current_model():
    assert native.resolve_native_prefill(target()).status == "unverified"


@pytest.mark.parametrize(
    "thinking", [{"type": "unknown"}, {"type": "enabled", "other": True}, "enabled"]
)
def test_projection_does_not_guess_malformed_thinking(thinking):
    with pytest.raises(PrefillUnsupportedError):
        native.build_native_prefill_payload(
            {"messages": [{"role": "user", "content": "Solve"}], "thinking": thinking},
            target=target(),
            capability=capability(),
            seed=SEED,
        )


def test_prepared_stream_cannot_switch_provider_while_keeping_deepseek_url(
    monkeypatch, wire_http
):
    gateway, selected, prepared = prepared_gateway(monkeypatch)
    Chat_Functions.chat_api_call(
        **gateway._chat_api_kwargs_from_prepared(selected, prepared)
    )
    wire_http.calls.clear()
    with pytest.raises(PrefillUnsupportedError):
        gateway._chat_api_kwargs_from_prepared(
            replace(selected, execution_key="openai"), prepared
        )
    assert wire_http.calls == []


@pytest.mark.asyncio
async def test_capture_on_records_native_wire_without_runtime_owner(
    monkeypatch, wire_http
):
    import json

    from Tests.Chat.test_console_provider_gateway import _capture_on_prepared_request
    from tldw_chatbook.Chat.console_trace_provenance import (
        ConsoleRequestRoute,
        ConsoleTraceCaptureMode,
    )

    shadows = []
    gateway = ConsoleProviderGateway(
        config_provider=dict, trace_shadow_sink=shadows.append
    )
    monkeypatch.setattr(
        gateway, "resolve_reasoning_prefill", lambda value: capability(value)
    )
    selected = resolution()
    control = _capture_on_prepared_request(gateway, selected)
    assert [
        item
        async for item in gateway.stream_chat(
            selected,
            control,
            route=ConsoleRequestRoute.FRESH,
            capture_mode=ConsoleTraceCaptureMode.CAPTURE_ON,
        )
    ] == ["Answer"]
    shadows.clear()
    wire_http.calls.clear()
    prepared = gateway.prepare_chat_request(
        selected,
        control.semantic,
        reasoning_prefill=SEED,
        route=ConsoleRequestRoute.FRESH,
        capture_mode=ConsoleTraceCaptureMode.CAPTURE_ON,
    )
    assert [
        item
        async for item in gateway.stream_chat(
            selected,
            prepared,
            reasoning_prefill=SEED,
            route=ConsoleRequestRoute.FRESH,
            capture_mode=ConsoleTraceCaptureMode.CAPTURE_ON,
        )
        if isinstance(item, str)
    ] == ["Answer"]
    assert len(shadows) == 1 and shadows[0].available
    captured = json.dumps(shadows[0].boundary_kwargs)
    assert "reasoning_content" in captured
    assert "native_prefill_request" not in captured
    assert "submission_id" not in captured
    assert "reasoning_prefill_capability" not in captured
    assert "test-only" not in captured
    assert (
        wire_http.calls[0][1]["json"]["messages"][-1]["reasoning_content"]
        == SEED.value.text
    )


@pytest.mark.parametrize("effort", ["auto", "Auto", "", "unknown", "HIGH", " high "])
def test_invalid_effort_refuses_before_native_http(monkeypatch, wire_http, effort):
    gateway, selected, prepared = prepared_gateway(monkeypatch)
    Chat_Functions.chat_api_call(
        **gateway._chat_api_kwargs_from_prepared(selected, prepared)
    )
    wire_http.calls.clear()
    with pytest.raises(PrefillUnsupportedError):
        gateway.prepare_chat_request(
            replace(selected, reasoning_effort=effort),
            [{"role": "user", "content": "Solve"}],
            reasoning_prefill=SEED,
        )
    assert wire_http.calls == []


@pytest.mark.parametrize("effort", ["low", "medium", "high", "xhigh", "max", "minimal"])
def test_documented_effort_aliases_are_not_rewritten(monkeypatch, wire_http, effort):
    gateway, selected, prepared = prepared_gateway(
        monkeypatch, resolution(reasoning_effort=effort)
    )
    Chat_Functions.chat_api_call(
        **gateway._chat_api_kwargs_from_prepared(selected, prepared)
    )
    wire = wire_http.calls[0][1]["json"]
    assert wire["reasoning_effort"] == effort
    assert wire["thinking"] == {"type": "enabled"}


@pytest.mark.parametrize("streaming", [False, True])
@pytest.mark.asyncio
async def test_provider_200_error_objects_cannot_echo_seed_into_gateway(
    monkeypatch, wire_http, streaming
):
    from loguru import logger

    gateway, selected, prepared = prepared_gateway(
        monkeypatch, resolution(streaming=streaming)
    )
    assert [
        item
        async for item in gateway.stream_chat(selected, prepared)
        if isinstance(item, str)
    ] == ["Answer"]
    wire_http.provider_error = SEED.value.text
    logs = []
    sink = logger.add(lambda event: logs.append(str(event)))
    try:
        with pytest.raises(ChatProviderError) as raised:
            _ = [item async for item in gateway.stream_chat(selected, prepared)]
        error = raised.value
        while error is not None:
            assert SEED.value.text not in str(error)
            error = error.__context__
        assert SEED.value.text not in "".join(logs)
    finally:
        logger.remove(sink)


def test_common_caller_does_not_drop_native_owner_on_provider_switch(
    monkeypatch, wire_http
):
    gateway, selected, prepared = prepared_gateway(monkeypatch)
    kwargs = gateway._chat_api_kwargs_from_prepared(selected, prepared)
    Chat_Functions.chat_api_call(**kwargs)
    foreign_calls = []

    def foreign_handler(**kwargs):
        foreign_calls.append(kwargs)
        return {"choices": [{"message": {"content": "wrong provider"}}]}

    monkeypatch.setitem(Chat_Functions.API_CALL_HANDLERS, "openai", foreign_handler)
    kwargs["api_endpoint"] = "openai"
    with pytest.raises(PrefillUnsupportedError):
        Chat_Functions.chat_api_call(**kwargs)
    assert foreign_calls == []


def completed_deepseek_request(gateway, selected):
    from tldw_chatbook.Chat.console_prepared_request import (
        CONTINUATION_OWNER_KEY,
        ContinuationOwnerGroup,
        build_console_request,
    )
    from tldw_chatbook.Chat.provider_continuation import (
        ContinuationRestoreTarget,
        ContinuationResult,
        build_native_tool_continuation,
        continuation_round_messages,
    )

    restore = ContinuationRestoreTarget(
        provider="deepseek",
        model=selected.model,
        protocol="chat_completions",
        api_base_url=URL,
    )
    checkpoint = build_native_tool_continuation(
        current=None,
        target=restore,
        assistant_content="",
        reasoning_text=SEED.value.text + "Suffix",
        tool_calls=[
            {
                "id": "call1",
                "function": {"name": "calculator", "arguments": '{"expression":"1+1"}'},
            }
        ],
    )
    round_ = checkpoint.rounds[0]
    checkpoint = replace(
        checkpoint,
        rounds=(
            replace(
                round_,
                calls=(
                    replace(
                        round_.calls[0],
                        state="completed",
                        result=ContinuationResult("2"),
                    ),
                ),
            ),
        ),
    )
    rows = continuation_round_messages(checkpoint.rounds, require_results=True)
    rows[0][CONTINUATION_OWNER_KEY] = "owner"
    semantic = build_console_request(
        [{"role": "user", "content": "Solve"}, *rows],
        continuation_groups=[
            ContinuationOwnerGroup(
                owner_message_id="owner",
                checkpoint=checkpoint,
                rounds=checkpoint.rounds,
            )
        ],
    )
    prepared = gateway.prepare_chat_request(
        selected, semantic, continuation_target=restore
    )
    return prepared


@pytest.mark.parametrize("streaming", [False, True])
@pytest.mark.parametrize("redirect", [False, True])
def test_required_tool_continuation_preserves_prepared_transport(
    monkeypatch, wire_http, streaming, redirect
):
    selected = resolution(streaming=streaming, thinking_effort="high")
    gateway, _, first = prepared_gateway(monkeypatch, selected)
    initial = Chat_Functions.chat_api_call(
        **gateway._chat_api_kwargs_from_prepared(selected, first)
    )
    if streaming:
        list(initial)
    prepared = completed_deepseek_request(gateway, selected)
    monkeypatch.setattr(
        deepseek,
        "get_runtime_config_snapshot",
        lambda: type(
            "Config",
            (),
            {
                "values": {
                    "api_settings": {
                        "deepseek": {"api_base_url": "https://changed.invalid"}
                    }
                }
            },
        )(),
    )
    wire_http.status = 302 if redirect else 200

    def invoke():
        result = Chat_Functions.chat_api_call(
            **gateway._chat_api_kwargs_from_prepared(selected, prepared)
        )
        return list(result) if streaming else result

    if redirect:
        with pytest.raises(ChatProviderError):
            invoke()
    else:
        invoke()
    url, options = wire_http.calls[-1]
    assert url == URL + "/chat/completions"
    assert options["allow_redirects"] is False
    assert options["json"]["reasoning_effort"] == "high"
    assert options["json"]["messages"][-1]["role"] == "tool"
    assert (
        options["json"]["messages"][-2]["reasoning_content"]
        == SEED.value.text + "Suffix"
    )
    assert wire_http.replacements == []


@pytest.mark.parametrize("streaming", [False, True])
@pytest.mark.parametrize(
    "tamper", ["endpoint", "model", "mode", "owner", "lookalike", "messages"]
)
def test_required_continuation_refuses_changed_adapter_inputs(
    monkeypatch, wire_http, streaming, tamper
):
    selected = resolution(streaming=streaming, thinking_effort="high")
    gateway, _, _ = prepared_gateway(monkeypatch, selected)
    prepared = completed_deepseek_request(gateway, selected)
    kwargs = gateway._chat_api_kwargs_from_prepared(selected, prepared)
    if tamper == "endpoint":
        kwargs["api_base_url"] = "https://changed.invalid"
    elif tamper == "model":
        kwargs["model"] = "other-model"
    elif tamper == "mode":
        kwargs["api_mode"] = "responses"
    elif tamper == "owner":
        kwargs["native_prefill_request"] = object()
    elif tamper == "lookalike":
        # Matching fields and the same wire bytes do not confer ownership.
        kwargs["native_prefill_request"] = SimpleNamespace(
            **{field.name: getattr(prepared, field.name) for field in fields(prepared)},
            thaw_messages=prepared.thaw_messages,
        )
    else:
        kwargs["messages_payload"] = [{"role": "user", "content": "changed"}]
    with pytest.raises((PrefillUnsupportedError, ChatBadRequestError)):
        result = Chat_Functions.chat_api_call(**kwargs)
        if streaming:
            list(result)
    assert wire_http.calls == []


@pytest.mark.parametrize("streaming", [False, True])
def test_ordinary_standard_endpoint_continuation_does_not_require_beta(
    monkeypatch, wire_http, streaming
):
    import sys

    standard = "https://api.deepseek.com"
    monkeypatch.setattr(sys.modules[__name__], "URL", standard)
    gateway = ConsoleProviderGateway(config_provider=dict)
    selected = resolution(base_url=standard, streaming=streaming)
    prepared = completed_deepseek_request(gateway, selected)
    assert prepared.reasoning_prefill is None
    result = Chat_Functions.chat_api_call(
        **gateway._chat_api_kwargs_from_prepared(selected, prepared)
    )
    if streaming:
        list(result)
    assert len(wire_http.calls) == 1
    url, options = wire_http.calls[0]
    assert url == standard + "/chat/completions"
    assert options["json"]["messages"][-1]["role"] == "tool"
    assert "prefix" not in options["json"]["messages"][-2]
    assert options["allow_redirects"] is False
