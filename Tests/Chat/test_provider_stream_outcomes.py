"""Public adapter and Console contracts for interrupted or cancelled hosted requests."""

from contextlib import nullcontext
import json
from unittest.mock import patch

import pytest
import requests

from Tests.Chat.test_sensitive_llm_logging import _captured_logs
from Tests.Chat.test_streaming_stop_closes_transport import (
    _chunks_for,
    _streaming_response,
)
from tldw_chatbook.Chat.Chat_Functions import chat_api_call
from tldw_chatbook.Chat.console_provider_gateway import (
    ConsoleProviderGateway,
    ConsoleProviderResolution,
    ConsoleProviderStreamSignals,
)
from tldw_chatbook.LLM_Calls.LLM_API_Calls import chat_with_google
from tldw_chatbook.Provider_Contract import ChatBadRequestError, ChatProviderError
from tldw_chatbook.Utils.sensitive_llm_logging import sensitive_llm_request

pytestmark = pytest.mark.bootstrap_profile

_MESSAGES = [{"role": "user", "content": "hello"}]
_MODEL = {"api_key": "test-key", "model": "test-model"}


@pytest.mark.parametrize(
    "provider",
    [
        "anthropic",
        "cohere",
        "google",
        "huggingface",
        "deepseek",
        "groq",
        "mistral",
        "openrouter",
        "openai",
    ],
)
def test_stop_before_first_chunk_releases_every_opened_response(provider):
    response = _streaming_response(_chunks_for(provider))
    with (
        patch("requests.Session.post", return_value=response) as session_post,
        patch("requests.post", return_value=response) as direct_post,
    ):
        stream = chat_api_call(
            provider, messages_payload=_MESSAGES, streaming=True, **_MODEL
        )
        requests_started = session_post.call_count + direct_post.call_count
        stream.close()
        stream.close()

    assert requests_started in (0, 1)
    assert session_post.call_count + direct_post.call_count == requests_started
    assert response.close.call_count == requests_started


@pytest.mark.parametrize("ending", ["complete", "early-eof", "broken-read"])
@pytest.mark.asyncio
async def test_cohere_gateway_retains_partial_text_and_captures_terminal_outcome(
    ending,
):
    response = _streaming_response([])

    def wire_lines():
        yield _chunks_for("cohere")[0].encode()
        if ending == "complete":
            yield b'data: {"type":"message-end","delta":{"finish_reason":"COMPLETE"}}'
        elif ending == "broken-read":
            raise requests.exceptions.ChunkedEncodingError("connection interrupted")

    response.iter_lines.side_effect = wire_lines
    gateway = ConsoleProviderGateway()
    resolution = ConsoleProviderResolution(
        provider="cohere",
        execution_key="cohere",
        readiness_key="cohere",
        ready=True,
        base_url="",
        streaming=True,
        **_MODEL,
    )
    signals = ConsoleProviderStreamSignals(exchange_capture_enabled=True)
    chunks = []
    try:
        with patch("requests.Session.post", return_value=response) as post:
            stream = gateway.stream_chat(resolution, _MESSAGES, signals=signals)
            with (
                nullcontext()
                if ending == "complete"
                else pytest.raises(ChatProviderError)
            ):
                async for chunk in stream:
                    chunks.append(chunk)
    finally:
        await gateway.aclose()

    assert chunks == ["first"]
    (capture,) = signals.exchange_captures()
    assert capture.status == ("complete" if ending == "complete" else "error")
    assert capture.response["content"] == "first"
    post.assert_called_once()
    response.close.assert_called_once_with()


@pytest.mark.parametrize("stop", [False, True])
def test_cohere_sensitive_stream_logs_only_fragment_counts(stop):
    canary = "private-assistant-output"

    def delta(text):
        return "data: " + json.dumps(
            {"type": "content-delta", "delta": {"message": {"content": {"text": text}}}}
        )

    response = _streaming_response(
        [
            delta(canary),
            delta(" second"),
            'data: {"type":"message-end","delta":{"finish_reason":"COMPLETE"}}',
        ]
    )
    with (
        _captured_logs() as logs,
        sensitive_llm_request(),
        patch("requests.Session.post", return_value=response),
    ):
        stream = chat_api_call(
            "cohere", messages_payload=_MESSAGES, streaming=True, **_MODEL
        )
        chunks = [next(stream)]
        if not stop:
            chunks.extend(stream)
        stream.close()

    assert canary in chunks[0]
    if not stop:
        assert " second" in chunks[1]
        assert chunks.count("data: [DONE]\n\n") == 1
    assert not any(canary in item for item in logs)
    assert any(f"fragments: {1 if stop else 2}" in item.lower() for item in logs)
    response.close.assert_called_once_with()


@pytest.mark.parametrize("dispatcher", [False, True])
@pytest.mark.parametrize(
    "detail", ["The prompt was blocked due to SAFETY", "unsupported model option"]
)
@pytest.mark.parametrize("sensitive", [False, True])
def test_google_400_keeps_the_bounded_provider_reason_according_to_policy(
    dispatcher, detail, sensitive
):
    response = requests.Response()
    response.status_code = 400
    response.url = "https://example.invalid/google"
    response._content = json.dumps({"error": {"message": detail}}).encode()
    response._content_consumed = True
    with (
        patch("requests.Session.post", return_value=response) as post,
        sensitive_llm_request() if sensitive else nullcontext(),
        pytest.raises(ChatBadRequestError) as caught,
    ):
        if dispatcher:
            chat_api_call(
                "google", messages_payload=_MESSAGES, streaming=False, **_MODEL
            )
        else:
            chat_with_google(input_data=_MESSAGES, streaming=False, **_MODEL)
    assert caught.value.status_code == 400
    assert (detail in str(caught.value)) == (not sensitive)
    post.assert_called_once()
