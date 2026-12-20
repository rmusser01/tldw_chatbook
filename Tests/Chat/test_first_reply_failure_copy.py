"""TASK-34100.5 AC#4 (gap-06): a failed first reply says what the provider said.

The bodies below are REAL provider responses, recorded 2026-10-03 with curl
(evidence: .worktrees/setup-wizard-ux-qa/evidence/g5-errors/0[1-4]-*.json):
an expired OpenRouter key, a retired Gemini model id, and an invalid OpenAI
and Anthropic key. Only ``error.message`` may reach the user, capped at 200
characters, scrubbed of key-shaped text and prefixed with the provider name;
each failure category names its own fix, and a stream stall is not an
"unexpected provider error".
"""

from __future__ import annotations

import json

import pytest
import requests

from tldw_chatbook.Chat.Chat_Deps import (
    ChatAuthenticationError,
    ChatBadRequestError,
    ChatProviderError,
)
from tldw_chatbook.Chat.console_provider_gateway import (
    _gateway_sentence,
    _provider_error_copy_with_model_recovery,
    safe_provider_error_copy,
)
from tldw_chatbook.Chat.provider_failures import describe_stream_failure
from tldw_chatbook.Chat.stream_stall_watchdog import StreamStallError


@pytest.mark.asyncio
@pytest.mark.parametrize("image", [True, False], ids=["image-code", "tool-schema"])
async def test_attached_structured_image_verdict_survives_suppressed_chain(image):
    from tldw_chatbook.Chat.console_provider_gateway import (
        ConsoleProviderGateway,
        ConsoleProviderResolution,
    )
    from tldw_chatbook.Chat.provider_error_reason import attach_provider_reason
    from tldw_chatbook.Utils.sensitive_llm_logging import sensitive_llm_request

    response = requests.Response()
    response.status_code = 400
    response._content = json.dumps(
        {
            "error": {
                "code": "invalid_image_format" if image else "generate_image",
                "message": "Invalid request",
                "private": "BODY-CANARY",
            }
        }
    ).encode()
    attached = ChatBadRequestError(status_code=400)
    assert attach_provider_reason(attached, response) is attached
    assert attached.provider_reason == "Invalid request"
    assert not any(
        word in repr(vars(attached))
        for word in ("BODY-CANARY", "invalid_image_format", "generate_image")
    )
    sensitive = ChatBadRequestError(status_code=400)
    with sensitive_llm_request():
        attach_provider_reason(sensitive, response)
    assert not getattr(sensitive, "provider_reason", None)
    assert sensitive.image_input_rejected is False

    def fail(**_kwargs):
        try:
            raise requests.HTTPError(response=response)
        except requests.HTTPError:
            raise attached from None

    gateway = ConsoleProviderGateway(chat_api_call_fn=fail)
    resolution = ConsoleProviderResolution(
        provider="openai",
        base_url="https://api.openai.com/v1",
        model="gpt-4o",
        ready=True,
        execution_key="openai",
        api_key="synthetic-test-key",
        streaming=False,
    )
    with pytest.raises(ChatBadRequestError) as caught:
        _ = [
            chunk
            async for chunk in gateway.stream_chat(
                resolution, [{"role": "user", "content": "q"}]
            )
        ]
    assert caught.value.image_input_rejected is image
    assert str(caught.value) == str(ChatBadRequestError())
    assert "BODY-CANARY" not in caught.value.console_copy


OPENROUTER_EXPIRED_KEY_401 = (
    '{"error":{"message":"API key expired.","code":401,"metadata":{"headers":'
    '{"WWW-Authenticate":"Bearer error=\\"invalid_token\\", '
    'error_description=\\"API key expired\\""}}}}'
)
GEMINI_RETIRED_MODEL_404 = json.dumps(
    {
        "error": {
            "code": 404,
            "message": (
                "This model models/gemini-2.0-flash is no longer available. "
                "Please update your code to use models/gemini-3.8-flash for the "
                "latest features and improvements. We recommend you to use the "
                "Interactions API (https://ai.google.dev/gemini-api/docs/get-started)."
            ),
            "status": "NOT_FOUND",
        }
    }
)
OPENAI_INVALID_KEY_401 = json.dumps(
    {
        "error": {
            "message": (
                "Incorrect API key provided: sk-inval*********************0000. "
                "You can find your API key at "
                "https://platform.openai.com/account/api-keys."
            ),
            "type": "invalid_request_error",
            "code": "invalid_api_key",
            "param": None,
        },
        "status": 401,
    }
)
ANTHROPIC_INVALID_KEY_401 = (
    '{"type":"error","error":{"type":"authentication_error",'
    '"message":"invalid x-api-key"},"request_id":"req_011CffVwrLugJZ2nFTofxCRm"}'
)


def _http_error(status: int, body: str) -> requests.exceptions.HTTPError:
    response = requests.models.Response()
    response.status_code = status
    response._content = body.encode()
    return requests.exceptions.HTTPError(f"{status} Client Error", response=response)


def _raised_from_http(chat_error: Exception, status: int, body: str) -> Exception:
    """Shape of chat_api_call's mapping: raised inside ``except HTTPError``."""
    try:
        try:
            raise _http_error(status, body)
        except requests.exceptions.HTTPError:
            raise chat_error
    except Exception as exc:  # noqa: BLE001 - the mapped exception is the subject
        return exc


def test_expired_openrouter_key_shows_the_providers_reason_and_the_fix() -> None:
    from tldw_chatbook.LLM_Calls.hosted_chat import _raise_http_error

    response = requests.models.Response()
    response.status_code = 401
    response._content = OPENROUTER_EXPIRED_KEY_401.encode()
    with pytest.raises(ChatAuthenticationError) as caught:
        _raise_http_error("openrouter", 401, label="OpenRouter", response=response)

    copy = safe_provider_error_copy("openrouter", caught.value)

    assert copy.startswith("Provider error from OpenRouter: authentication failed.")
    assert "OpenRouter says: “API key expired.”" in copy
    assert "Update the API key" in copy
    # Nothing outside the allowlisted field leaks (echoed headers, codes).
    assert "WWW-Authenticate" not in copy and "invalid_token" not in copy


def test_retired_gemini_model_names_the_404_reason_and_switch_model() -> None:
    exc = _raised_from_http(
        ChatBadRequestError(
            provider="google",
            message="Bad request to google (Status 404).",
            status_code=404,
        ),
        404,
        GEMINI_RETIRED_MODEL_404,
    )

    raw = safe_provider_error_copy("google", exc)
    copy = _provider_error_copy_with_model_recovery(
        raw, model="gemini-2.0-flash", status_code=404
    )

    assert "model or endpoint not found" in copy
    assert "says: “This model models/gemini-2.0-flash is no longer available." in copy
    reason = copy.split("says: “", 1)[1].split("”", 1)[0]
    assert len(reason) <= 200 and reason.endswith("…")
    assert "Alt+M" in copy and "switch model" in copy.lower()


@pytest.mark.parametrize(
    ("provider", "body", "expected"),
    [
        ("openai", OPENAI_INVALID_KEY_401, "Incorrect API key provided: (key hidden)."),
        ("anthropic", ANTHROPIC_INVALID_KEY_401, "invalid x-api-key"),
    ],
)
def test_invalid_key_reason_is_scrubbed_and_only_error_message_is_read(
    provider: str, body: str, expected: str
) -> None:
    exc = _raised_from_http(
        ChatAuthenticationError(provider=provider, message="Auth failed."),
        401,
        body,
    )

    copy = safe_provider_error_copy(provider, exc)

    assert expected in copy
    assert "sk-inval" not in copy and "0000" not in copy
    assert "req_011" not in copy and "authentication_error" not in copy
    assert "Update the API key" in copy


def test_a_severed_chain_never_reads_the_body() -> None:
    """``raise ... from None`` (the sensitive-request policy) stays severed."""
    try:
        try:
            raise _http_error(401, OPENROUTER_EXPIRED_KEY_401)
        except requests.exceptions.HTTPError:
            raise ChatAuthenticationError(provider="openrouter", message="x") from None
    except ChatAuthenticationError as exc:
        copy = safe_provider_error_copy("openrouter", exc)
    assert "says:" not in copy


def test_a_stream_stall_has_its_own_category_and_offers_retry_or_wait() -> None:
    copy = describe_stream_failure(StreamStallError(90, provider="llama_cpp"))

    assert "unexpected provider error" not in copy
    assert "no reply" in copy.lower() or "stopped sending" in copy.lower()
    assert "Retry" in copy
    assert "stream_stall_timeout_seconds" in copy


def test_plain_provider_unavailable_copy_is_unchanged_without_a_body() -> None:
    assert (
        safe_provider_error_copy("openai", ChatProviderError(status_code=503))
        == "Provider error from OpenAI: provider unavailable. Status: 503."
    )


def test_a_trace_persistence_failure_is_not_called_a_provider_error() -> None:
    """TASK-33621.5 AC#4: the run trace read 'unexpected provider error'.

    The agent run records ``describe_stream_failure`` as its error step. A
    trace write that failed before a call went out is a local failure, and
    the request it guarded was not sent.
    """
    from tldw_chatbook.Chat.console_trace_errors import TraceCallPersistenceError

    for exc in (
        TraceCallPersistenceError(),
        TraceCallPersistenceError(reservation_status="unknown"),
    ):
        copy = describe_stream_failure(exc)
        assert "provider error" not in copy
        assert copy == (
            "trace capture could not be saved, so this request was not sent"
        )


@pytest.mark.parametrize(
    ("status", "meaning"),
    [
        (408, "request timed out"),
        (500, "internal server error"),
        (502, "provider unavailable"),
        (503, "provider unavailable"),
        (504, "gateway timed out"),
    ],
)
def test_a_generic_provider_failure_says_what_its_status_means(
    status: int, meaning: str
) -> None:
    """TASK-33621.5 AC#1: a 504 read 'provider unavailable' (an outage)."""
    assert safe_provider_error_copy(
        "openai", ChatProviderError(status_code=status)
    ) == (f"Provider error from OpenAI: {meaning}. Status: {status}.")


def test_a_404_reads_model_not_found_whatever_error_class_carries_it() -> None:
    """Live (fresh profile, Gemini, gemini-2.0-flash, 2026-10-03): the 404
    reached Console as a provider error and read 'provider unavailable.
    Status: 404.' -- an outage -- although Google said the model is retired."""
    exc = _raised_from_http(
        ChatProviderError(
            provider="google",
            message="Error from google (Status 404).",
            status_code=404,
        ),
        404,
        GEMINI_RETIRED_MODEL_404,
    )

    copy = safe_provider_error_copy("google", exc)

    assert "model or endpoint not found" in copy
    assert "provider unavailable" not in copy


def test_the_agent_failure_summary_keeps_the_whole_fix() -> None:
    """Live: the agent step summary was cut at 500 characters, so the 404
    copy ended '...choose another model from the.' and lost its Alt+M fix."""
    from tldw_chatbook.Chat.provider_failures import FAILURE_SUMMARY_MAX_CHARS

    exc = _raised_from_http(
        ChatProviderError(
            provider="google",
            message="Error from google (Status 404).",
            status_code=404,
        ),
        404,
        GEMINI_RETIRED_MODEL_404,
    )
    copy = _provider_error_copy_with_model_recovery(
        safe_provider_error_copy("google", exc),
        model="gemini-2.0-flash",
        status_code=404,
    )
    summary = describe_stream_failure(RuntimeError(copy))

    assert len(summary) <= FAILURE_SUMMARY_MAX_CHARS
    # The wrapper's closing parenthesis ends the copy's last clause (V2-F6).
    assert summary.endswith("(Alt+M: Switch model))"), summary
    assert len(summary) > 500, "the old cut would have dropped the fix"


def test_agent_service_persists_the_whole_404_fix_in_its_error_step(
    tmp_path,
) -> None:
    """Review C-F3: run the real AgentService error path, not the slice by
    hand. Its model call raises the recorded Gemini 404 copy; the run's
    error step -- the summary Console renders as the failure copy -- must
    still end with the Alt+M fix (the old [:500] cut it). The run-log row
    keeps its own shorter, marked truncation; that is storage, not copy."""
    from tldw_chatbook.Agents.agent_models import AgentConfig, RUN_ERROR, STEP_ERROR
    from tldw_chatbook.Agents.agent_service import AgentService
    from tldw_chatbook.Agents.tool_catalog import ToolCatalogRegistry
    from tldw_chatbook.DB.AgentRuns_DB import AgentRunsDB

    exc = _raised_from_http(
        ChatProviderError(
            provider="google",
            message="Error from google (Status 404).",
            status_code=404,
        ),
        404,
        GEMINI_RETIRED_MODEL_404,
    )
    copy = _provider_error_copy_with_model_recovery(
        safe_provider_error_copy("google", exc),
        model="gemini-2.0-flash",
        status_code=404,
    )
    assert len(copy) > 500, "the recorded copy must be longer than the old cut"

    def failing_model_call(**_kwargs):
        raise RuntimeError(copy)

    db = AgentRunsDB(tmp_path / "runs.db", client_id="test")
    service = AgentService(
        db=db, registry=ToolCatalogRegistry(), chat_call=failing_model_call
    )
    run_id, outcome = service.run_turn(
        conversation_id="c",
        messages=[{"role": "user", "content": "hi"}],
        config=AgentConfig(model="gemini-2.0-flash", system_prompt="s"),
        api_endpoint="google",
    )

    assert outcome.status == RUN_ERROR
    errors = [step for step in outcome.steps if step.kind == STEP_ERROR]
    assert errors, outcome.steps
    summary = errors[-1].summary
    assert summary.endswith("(Alt+M: Switch model))"), summary
    assert db.get_run(run_id)["status"] == RUN_ERROR


@pytest.mark.parametrize("with_help", [False, True])
def test_an_agent_failure_reason_that_ends_a_sentence_gets_no_second_period(
    with_help,
) -> None:
    """Live (slow llama.cpp, 2026-10-03): 'Agent run failed: no first token
    after 90 s -- ... or try a smaller model..' -- the wrapper added a period
    to a reason that already ended with one.

    TASK-47902 appended a help label to the stall copy, so that copy no
    longer ends with a period; the bare reason keeps the guard testable."""
    from types import SimpleNamespace

    from tldw_chatbook.Agents.agent_models import RUN_ERROR, STEP_ERROR
    from tldw_chatbook.Chat import provider_failures
    from tldw_chatbook.Chat.console_chat_controller import ConsoleChatController
    from tldw_chatbook.Chat.console_help_links import STALL_HELP

    describe = (
        describe_stream_failure
        if with_help
        else provider_failures._describe_stream_failure
    )
    reason = describe(StreamStallError(90, provider="llama_cpp", first_token=True))
    outcome = SimpleNamespace(
        status=RUN_ERROR,
        steps=[SimpleNamespace(kind=STEP_ERROR, summary=reason)],
        final_text="",
    )

    copy = ConsoleChatController._agent_failure_visible_copy(outcome)

    ending = f"try a smaller model. {STALL_HELP}." if with_help else "smaller model."
    assert copy.endswith(ending), copy
    assert not copy.endswith("..")


def test_the_gateways_own_copy_is_not_wrapped_in_a_second_status() -> None:
    """Review round 2 (V2-F6), live g5-v2-gem: the gateway raises its own
    finished copy with the status attached, and the agent step wrapped it
    again -- 'provider returned HTTP 404 (Provider error from Google Gemini
    ... Status: 404. ... (Alt+M: Switch model).).'"""
    from types import SimpleNamespace

    from tldw_chatbook.Agents.agent_models import RUN_ERROR, STEP_ERROR
    from tldw_chatbook.Chat.console_chat_controller import ConsoleChatController

    raw = _raised_from_http(
        ChatProviderError(
            provider="google",
            message="Error from google (Status 404).",
            status_code=404,
        ),
        404,
        GEMINI_RETIRED_MODEL_404,
    )
    gateway_copy = _provider_error_copy_with_model_recovery(
        safe_provider_error_copy("google", raw),
        model="gemini-2.0-flash",
        status_code=404,
    )
    # The gateway's raise: its copy, the status, and no response -- marked as
    # its own finished sentence, by type (TASK-33621.11), not by its words.
    raised = _gateway_sentence(
        ChatProviderError(gateway_copy, provider="google", status_code=404)
    )
    outcome = SimpleNamespace(
        status=RUN_ERROR,
        steps=[
            SimpleNamespace(kind=STEP_ERROR, summary=describe_stream_failure(raised))
        ],
        final_text="",
    )

    copy = ConsoleChatController._agent_failure_visible_copy(outcome)

    assert "HTTP 404" not in copy, copy
    assert copy.count("404") == 1, copy
    assert ".)" not in copy, copy
    assert copy.endswith("(Alt+M: Switch model)."), copy


def test_a_wrapped_reason_that_ends_a_sentence_keeps_one_period() -> None:
    """V2-F6: a status-carrying error whose own text ends a sentence read
    '... (Something broke.).' once the agent wrapper closed it."""
    from types import SimpleNamespace

    from tldw_chatbook.Agents.agent_models import RUN_ERROR, STEP_ERROR
    from tldw_chatbook.Chat.console_chat_controller import ConsoleChatController

    reason = describe_stream_failure(
        ChatProviderError("Something broke.", provider="x", status_code=500)
    )
    outcome = SimpleNamespace(
        status=RUN_ERROR,
        steps=[SimpleNamespace(kind=STEP_ERROR, summary=reason)],
        final_text="",
    )

    copy = ConsoleChatController._agent_failure_visible_copy(outcome)

    assert (
        copy == "Agent run failed: provider returned HTTP 500 (Something broke)."
    ), copy


# --- Review round 1 -----------------------------------------------------------

#: DeepSeek's 401 body shape: the provider echoes a masked key fragment.
DEEPSEEK_MASKED_KEY_401 = json.dumps(
    {
        "error": {
            "message": "Authentication Fails, Your api key: ****abcd is invalid",
            "type": "authentication_error",
            "param": None,
            "code": "invalid_request_error",
        }
    }
)


def test_a_reason_the_sanitizer_rejects_drops_only_the_reason() -> None:
    """F2: the whole copy -- category, status, fix -- used to collapse to
    'Provider request failed.' whenever the provider's sentence tripped the
    credential sanitizer. Only the reason goes; the rest stays."""
    from tldw_chatbook.LLM_Calls.hosted_chat import _raise_http_error

    response = requests.models.Response()
    response.status_code = 401
    response._content = DEEPSEEK_MASKED_KEY_401.encode()
    with pytest.raises(ChatAuthenticationError) as caught:
        _raise_http_error("deepseek", 401, label="DeepSeek", response=response)

    copy = safe_provider_error_copy("deepseek", caught.value)

    assert copy.startswith("Provider error from DeepSeek: authentication failed.")
    assert "Status: 401." in copy
    assert "Update the API key" in copy
    assert "abcd" not in copy and "****" not in copy


@pytest.mark.parametrize(
    "secret",
    [
        "gsk_abcdefghijklmnopqrstuvwxyz0123456789ABCD",
        "hf_abcdefghijklmnopqrstuvwxyz0123456789",
        "xai-abcdefghijklmnopqrstuvwxyz0123456789",
    ],
)
def test_underscore_and_vendor_prefixed_keys_are_hidden(secret: str) -> None:
    """F3: ``gsk_`` (Groq) and ``hf_`` keys passed both scrubbers."""
    from tldw_chatbook.Chat.console_provider_gateway import (
        _sanitized_provider_diagnostic,
    )
    from tldw_chatbook.Chat.provider_error_reason import safe_provider_reason

    shown = _sanitized_provider_diagnostic(
        safe_provider_reason(f"Invalid API Key {secret}")
    )

    assert secret not in shown
    assert secret[6:20] not in shown


def test_the_exact_credential_is_hidden_even_when_it_has_no_key_shape() -> None:
    """F3: the gateway knows the key it sent; a provider echo of it is
    hidden whatever its shape, and the rest of the copy survives."""
    credential = "plainlocaltoken0123456789"
    body = json.dumps({"error": {"message": f"Token {credential} is not allowed"}})
    exc = _raised_from_http(
        ChatAuthenticationError(provider="openai", message="Auth failed."), 401, body
    )

    copy = safe_provider_error_copy("openai", exc, known_credentials=(credential,))

    assert credential not in copy
    assert copy.startswith("Provider error from OpenAI: authentication failed.")
    assert "Update the API key" in copy


def test_a_sensitive_request_attaches_no_provider_reason() -> None:
    """F3: every other error-detail path honours is_sensitive_llm_request()."""
    from tldw_chatbook.LLM_Calls.hosted_chat import _raise_http_error
    from tldw_chatbook.Utils.sensitive_llm_logging import sensitive_llm_request

    response = requests.models.Response()
    response.status_code = 401
    response._content = OPENROUTER_EXPIRED_KEY_401.encode()
    with sensitive_llm_request(), pytest.raises(ChatAuthenticationError) as caught:
        _raise_http_error("openrouter", 401, label="OpenRouter", response=response)

    assert getattr(caught.value, "provider_reason", None) is None
    assert "says:" not in safe_provider_error_copy("openrouter", caught.value)


def test_the_hosted_transport_carries_a_streamed_error_body_to_the_copy(
    monkeypatch,
) -> None:
    """C-F2: the production raise site. A real error response arrives
    streamed (``stream=True``), so the body is read through ``iter_content``
    -- nothing preloaded into ``_content``."""
    import io

    from tldw_chatbook.LLM_Calls import hosted_chat

    class _Session:
        def mount(self, *_args, **_kwargs):
            return None

        def post(self, *_args, **_kwargs):
            response = requests.models.Response()
            response.status_code = 401
            response.raw = io.BytesIO(OPENROUTER_EXPIRED_KEY_401.encode())
            assert response._content is False  # nothing preloaded
            return response

        def close(self):
            return None

    monkeypatch.setattr(
        hosted_chat, "create_default_session", lambda *a, **k: _Session(), raising=False
    )
    monkeypatch.setattr(
        hosted_chat,
        "create_pooled_default_session",
        lambda *a, **k: _Session(),
        raising=False,
    )
    config = hosted_chat.HostedHTTPTransportConfig(
        provider="openrouter",
        base_url="https://openrouter.ai/api/v1",
        api_key="sk-or-v1-0000000000000000000000000000",
        timeout=12.0,
        retries=0,
        retry_delay=0.0,
        display_name="OpenRouter",
    )

    with pytest.raises(ChatAuthenticationError) as caught:
        hosted_chat.owned_json_post(
            config=config,
            route="chat/completions",
            payload={"model": "openai/gpt-4.1-nano", "messages": []},
            streaming=False,
        )

    copy = safe_provider_error_copy("openrouter", caught.value)
    assert "OpenRouter says: “API key expired.”" in copy


@pytest.mark.asyncio
async def test_the_stream_path_hides_the_sent_key_and_keeps_the_copy() -> None:
    """F3: the gateway threads the credential it resolved into the copy, so an
    echo of it is hidden in place -- the category and fix survive instead of
    the whole line collapsing to 'Provider request failed.'"""
    from tldw_chatbook.Chat.console_provider_gateway import (
        ConsoleProviderGateway,
        ConsoleProviderResolution,
    )

    credential = "plainlocaltoken0123456789"

    def failing_call(**_kwargs):
        error = ChatAuthenticationError(provider="openai", message="Auth failed.")
        error.provider_reason = f"Token {credential} is not allowed"
        raise error

    resolution = ConsoleProviderResolution(
        provider="openai",
        base_url="https://api.openai.com/v1",
        model="gpt-4.1",
        ready=True,
        execution_key="openai",
        api_key=credential,
        streaming=False,
    )
    gateway = ConsoleProviderGateway(chat_api_call_fn=failing_call)

    with pytest.raises(ChatAuthenticationError) as caught:
        _ = [
            item
            async for item in gateway.stream_chat(
                resolution, [{"role": "user", "content": "q"}]
            )
        ]

    assert type(caught.value) is ChatAuthenticationError
    assert caught.value.provider == "openai"
    assert caught.value.status_code == 401
    assert str(caught.value) == str(ChatAuthenticationError())
    assert credential not in describe_stream_failure(caught.value)
    copy = caught.value.console_copy
    assert credential not in copy
    assert "authentication failed" in copy, copy
    assert "(key hidden)" in copy


# --- Review round 2 -----------------------------------------------------------

#: A REAL llama.cpp reply (llama-server 0.5.0 build 11146, Qwen2.5-0.5B,
#: ``-c 8192``), recorded 2026-10-04 with curl for both ``stream: true`` and
#: ``stream: false`` -- the two are byte-identical.
LLAMACPP_CONTEXT_OVERFLOW_400 = (
    '{"error":{"code":400,"message":"request (14030 tokens) exceeds the '
    'available context size (8192 tokens), try increasing it","type":'
    '"exceed_context_size_error","n_prompt_tokens":14030,"n_ctx":8192}}'
)


async def _llamacpp_stream_failure(body: str, status: int = 400):
    """Run the gateway's real llama.cpp stream path against ``body``."""
    import httpx

    from tldw_chatbook.Chat.console_provider_gateway import ConsoleProviderGateway

    requests_seen: list[httpx.Request] = []

    async def handler(request: httpx.Request) -> httpx.Response:
        requests_seen.append(request)
        return httpx.Response(
            status, content=body.encode(), headers={"content-type": "application/json"}
        )

    gateway = ConsoleProviderGateway(
        http_client=httpx.AsyncClient(transport=httpx.MockTransport(handler))
    )

    async def admit():
        return gateway._capture_off_admission(None)

    async def admit_fallback(_endpoint, _payload):
        return gateway._capture_off_admission(None)

    with pytest.raises(Exception) as caught:
        _ = [
            item
            async for item in gateway.stream_llamacpp_chat(
                base_url="http://127.0.0.1:9099",
                model="qwen2.5-0.5b-instruct",
                messages=[{"role": "user", "content": "a very long message"}],
                before_adapter=admit,
                before_fallback_adapter=admit_fallback,
            )
        ]
    return caught.value, requests_seen


@pytest.mark.asyncio
async def test_a_llamacpp_context_overflow_is_sent_once() -> None:
    """V2-F3 (live g5-v2-local): the server refused a 6,202-token request for
    its 4,096-token context, and the stream path's non-streaming fallback sent
    the identical request again 0.8 s later. A context overflow is the same
    with or without streaming, so it is not retried."""
    _exc, sent = await _llamacpp_stream_failure(LLAMACPP_CONTEXT_OVERFLOW_400)

    assert len(sent) == 1


@pytest.mark.asyncio
async def test_a_llamacpp_context_overflow_names_the_server_and_the_fix() -> None:
    """V2-F3: the copy read 'Agent run failed: provider returned HTTP 400
    (request (6202 tokens) exceeds ...)' -- no provider, no category, no fix."""
    exc, _sent = await _llamacpp_stream_failure(LLAMACPP_CONTEXT_OVERFLOW_400)

    copy = describe_stream_failure(exc)

    assert copy.startswith("Provider error from llama.cpp:"), copy
    assert "doesn't fit" in copy
    assert (
        "llama.cpp says: “request (14030 tokens) exceeds the available context "
        "size (8192 tokens), try increasing it”"
    ) in copy
    assert "larger context" in copy and "-c" in copy
    assert "context_window" in copy
    assert "HTTP 400" not in copy


@pytest.mark.asyncio
async def test_a_llamacpp_400_that_is_not_an_overflow_still_falls_back() -> None:
    """Control: the fallback exists for servers that refuse streaming with a
    400; that path is unchanged."""
    _exc, sent = await _llamacpp_stream_failure('{"error": "streaming disabled"}')

    assert len(sent) == 2


@pytest.mark.parametrize(
    ("provider", "exc", "joined"),
    [
        (
            "anthropic",
            _raised_from_http(
                ChatAuthenticationError(provider="anthropic", message="Auth failed."),
                401,
                ANTHROPIC_INVALID_KEY_401,
            ),
            "“invalid x-api-key”. Update the API key",
        ),
        (
            "llama_cpp",
            _raised_from_http(
                ChatBadRequestError(
                    provider="llama_cpp", message="Bad request.", status_code=400
                ),
                400,
                LLAMACPP_CONTEXT_OVERFLOW_400,
            ),
            "try increasing it”. Start the server",
        ),
        (
            "openrouter",
            _raised_from_http(
                ChatAuthenticationError(provider="openrouter", message="Auth failed."),
                401,
                OPENROUTER_EXPIRED_KEY_401,
            ),
            "“API key expired.” Update the API key",
        ),
    ],
)
def test_a_reason_without_final_punctuation_still_ends_its_sentence(
    provider, exc, joined
) -> None:
    """Review round 2 live re-check (g5-r2b-local 05): llama.cpp's reason has no
    final period, so the fix ran on: '... try increasing it” Start the server
    ...'. A reason that ends without punctuation gets a period after its
    closing quote; one that already ends a sentence gets none."""
    copy = safe_provider_error_copy(provider, exc)

    assert joined in copy, copy
    assert ".”." not in copy


# --- TASK-34100.28 AC#7: setup probe failure categories (spec D5) -------------

#: REAL OpenAI 400 for a parameter the model does not take, recorded
#: 2026-12-13 with the repo key (gpt-4.1-mini, ``reasoning_effort: low``; a
#: 400 is not billed). Evidence: .worktrees/setup-wizard-ux-qa/evidence/
#: g21v6-probe400/01-openai-400-reasoning-effort.json.
OPENAI_UNSUPPORTED_PARAMETER_400 = json.dumps(
    {
        "error": {
            "message": "Unrecognized request argument supplied: reasoning_effort",
            "type": "invalid_request_error",
            "param": None,
            "code": None,
        }
    }
)
#: OpenAI's published ``insufficient_quota`` 429 (the repo key has credit, so
#: this one is the documented body, not a live recording).
OPENAI_INSUFFICIENT_QUOTA_429 = json.dumps(
    {
        "error": {
            "message": (
                "You exceeded your current quota, please check your plan and "
                "billing details."
            ),
            "type": "insufficient_quota",
            "param": None,
            "code": "insufficient_quota",
        }
    }
)
#: Google's per-minute free-tier 429 says "exceeded your current quota" too,
#: and is a rate limit (Tests/Chat/test_rate_limit_reads_as_rate_limit.py).
GOOGLE_PER_MINUTE_429 = json.dumps(
    {
        "error": {
            "code": 429,
            "message": (
                "You exceeded your current quota, please check your plan and "
                "billing details. Quota exceeded for metric: generate_content_"
                "free_tier_requests, limit: 5. Please retry in 59.3s."
            ),
            "status": "RESOURCE_EXHAUSTED",
        }
    }
)
#: Ollama's answer for a model it has not pulled, from the OpenAI-compatible
#: endpoint ``chat_with_ollama`` calls (``/v1/chat/completions``): Ollama's
#: openai middleware wraps the message as ``error.message``, so it survives
#: into Console's copy. Its documented shape, not a live recording (no
#: Ollama here). Review round r1: the native ``/api/chat`` string shape this
#: row used before never reaches Console.
OLLAMA_MODEL_NOT_PULLED_404 = json.dumps(
    {
        "error": {
            "message": 'model "llama3.1:8b" not found, try pulling it first',
            "type": "not_found_error",
            "param": None,
            "code": None,
        }
    }
)
#: Review round r1 (F3): a self-hosted 404 is "not downloaded" only when the
#: engine says so. REAL llama.cpp 404 for a path it does not serve (a base URL
#: that doubles /v1: POST /v1/v1/chat/completions), recorded 2026-12-13 from
#: llama-server b11146-7fe450e19 with Qwen2.5-0.5B (evidence:
#: .worktrees/setup-wizard-ux-qa/evidence/g21v6-fx1-llama/
#: 01-llamacpp-wrong-path-404.json).
LLAMACPP_WRONG_PATH_404 = (
    '{"error":{"message":"File Not Found","type":"not_found_error","code":404}}'
)
#: vLLM's 404 for a name its --served-model-name does not list (the shape
#: vLLM's OpenAI server returns; no vLLM server here to record it).
VLLM_UNKNOWN_MODEL_404 = json.dumps(
    {
        "object": "error",
        "message": "The model `qwen-typo` does not exist.",
        "type": "NotFoundError",
        "param": None,
        "code": 404,
    }
)
#: Review round r1 (TE-5): a status other than 400 that names a parameter the
#: probe set is not a probe-only rejection (a constructed OpenAI-compatible
#: 422, and a 429 whose message names the cap).
COMPATIBLE_422_NAMING_MAX_TOKENS = json.dumps(
    {
        "error": {
            "message": "max_tokens must be less than or equal to 4096",
            "type": "invalid_request_error",
            "param": "max_tokens",
        }
    }
)
RATE_LIMIT_429_NAMING_MAX_TOKENS = json.dumps(
    {
        "error": {
            "message": "Rate limit reached for max_tokens per minute. "
            "Please try again in 20s.",
            "type": "requests",
            "code": "rate_limit_exceeded",
        }
    }
)


def _probe_failure(case: str) -> tuple[Exception, str]:
    import httpx

    from tldw_chatbook.Chat.Chat_Deps import ChatRateLimitError
    from tldw_chatbook.LLM_Calls.hosted_chat import _raise_http_error

    if case == "openrouter-expired-401":
        response = requests.models.Response()
        response.status_code = 401
        response._content = OPENROUTER_EXPIRED_KEY_401.encode()
        try:
            _raise_http_error("openrouter", 401, label="OpenRouter", response=response)
        except ChatAuthenticationError as exc:
            return exc, "openrouter"
    if case == "openai-invalid-key-401":
        return _raised_from_http(
            ChatAuthenticationError(provider="openai", message="Auth failed."),
            401,
            OPENAI_INVALID_KEY_401,
        ), "openai"
    if case == "openai-insufficient-quota-429":
        return _raised_from_http(
            ChatRateLimitError(provider="openai", message="Rate limit."),
            429,
            OPENAI_INSUFFICIENT_QUOTA_429,
        ), "openai"
    if case == "google-per-minute-429":
        return _raised_from_http(
            ChatRateLimitError(provider="google", message="Rate limit."),
            429,
            GOOGLE_PER_MINUTE_429,
        ), "google"
    if case == "gemini-retired-404":
        return _raised_from_http(
            ChatProviderError(provider="google", message="Not found.", status_code=404),
            404,
            GEMINI_RETIRED_MODEL_404,
        ), "google"
    if case == "ollama-not-pulled-404":
        return _raised_from_http(
            ChatProviderError(provider="ollama", message="Not found.", status_code=404),
            404,
            OLLAMA_MODEL_NOT_PULLED_404,
        ), "ollama"
    local_404 = {
        "llamacpp-wrong-path-404": ("llama_cpp", LLAMACPP_WRONG_PATH_404),
        "llamacpp-empty-404": ("llama_cpp", ""),
        "vllm-unknown-model-404": ("vllm", VLLM_UNKNOWN_MODEL_404),
    }
    if case in local_404:
        provider, body = local_404[case]
        return _raised_from_http(
            ChatProviderError(provider=provider, message="Not found.", status_code=404),
            404,
            body,
        ), provider
    if case == "compatible-422-names-max-tokens":
        return _raised_from_http(
            ChatProviderError(
                provider="openai", message="Unprocessable.", status_code=422
            ),
            422,
            COMPATIBLE_422_NAMING_MAX_TOKENS,
        ), "openai"
    if case == "rate-limit-429-names-max-tokens":
        return _raised_from_http(
            ChatRateLimitError(provider="openai", message="Rate limit."),
            429,
            RATE_LIMIT_429_NAMING_MAX_TOKENS,
        ), "openai"
    if case in {"llamacpp-refused", "hosted-refused"}:
        request = httpx.Request("POST", "http://127.0.0.1:9099/v1/chat/completions")
        error = httpx.ConnectError("All connection attempts failed", request=request)
        return error, "llama_cpp" if case == "llamacpp-refused" else "openai"
    if case == "first-token-stall":
        return StreamStallError(300.0, "llama_cpp", first_token=True), "llama_cpp"
    if case == "llamacpp-context-overflow-400":
        return _raised_from_http(
            ChatBadRequestError(provider="llama_cpp", message="Bad request."),
            400,
            LLAMACPP_CONTEXT_OVERFLOW_400,
        ), "llama_cpp"
    if case == "openai-unsupported-parameter-400":
        return _raised_from_http(
            ChatBadRequestError(provider="openai", message="Bad request."),
            400,
            OPENAI_UNSUPPORTED_PARAMETER_400,
        ), "openai"
    raise AssertionError(case)


@pytest.mark.parametrize(
    ("case", "probe_parameters", "category"),
    [
        ("openrouter-expired-401", (), "key_rejected"),
        ("openai-invalid-key-401", (), "key_rejected"),
        ("openai-insufficient-quota-429", (), "no_credit"),
        ("google-per-minute-429", (), "rate_limited"),
        ("gemini-retired-404", (), "model_not_found"),
        ("ollama-not-pulled-404", (), "local_model_not_downloaded"),
        # Review round r1 (F3): any other local 404 is not "run ollama pull".
        ("vllm-unknown-model-404", (), "model_not_found"),
        ("llamacpp-empty-404", (), "model_not_found"),
        # A path the server does not serve is not a model problem.
        ("llamacpp-wrong-path-404", (), "other"),
        # Review round r1 (TE-5): only a 400 is a probe-only rejection.
        ("compatible-422-names-max-tokens", ("max_tokens",), "other"),
        ("rate-limit-429-names-max-tokens", ("max_tokens",), "rate_limited"),
        ("llamacpp-refused", (), "local_server_not_answering"),
        ("hosted-refused", (), "other"),
        ("first-token-stall", (), "first_token_too_slow"),
        ("llamacpp-context-overflow-400", ("max_tokens",), "other"),
        (
            "openai-unsupported-parameter-400",
            ("reasoning_effort", "max_tokens"),
            "probe_parameter_rejected",
        ),
        # The session sends that parameter itself: not probe-only.
        ("openai-unsupported-parameter-400", ("max_tokens",), "other"),
    ],
)
def test_a_setup_probe_failure_maps_to_its_d5_category(
    case, probe_parameters, category
) -> None:
    from tldw_chatbook.Chat.console_setup_probe_failures import categorize_failure

    exc, provider = _probe_failure(case)

    assert (
        categorize_failure(exc, provider=provider, probe_parameters=probe_parameters)
        == category
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("in_probe", [True, False], ids=["probe", "normal-send"])
async def test_a_probe_only_400_leaves_no_reply_standing(in_probe) -> None:
    """D5: a 400 naming a parameter only the probe set "says nothing about
    your setup". ``record_status`` ends a model's 'no reply' on ANY status, so
    the gateway skips it for that 400; a normal send's 400 still ends it."""
    from contextlib import nullcontext

    from tldw_chatbook.Chat.console_provider_gateway import (
        ConsoleProviderGateway,
        ConsoleProviderResolution,
    )
    from tldw_chatbook.Chat.console_session_settings import CONSOLE_SEND_OUTCOMES
    from tldw_chatbook.Chat.console_setup_probe_scope import (
        SetupProbeScope,
        probe_scope,
    )

    def refuse(**_kwargs):
        raise _probe_failure("openai-unsupported-parameter-400")[0]

    resolution = ConsoleProviderResolution(
        provider="openai",
        base_url="https://api.openai.com/v1",
        model="gpt-4.1-mini",
        ready=True,
        execution_key="openai",
        api_key="synthetic-test-key",
        streaming=False,
    )
    scope = SetupProbeScope(
        session_id="s-probe", probe_parameters=frozenset({"reasoning_effort"})
    )
    CONSOLE_SEND_OUTCOMES.clear()
    CONSOLE_SEND_OUTCOMES.record_no_reply("openai", "gpt-4.1-mini")
    try:
        with probe_scope(scope) if in_probe else nullcontext():
            with pytest.raises(ChatBadRequestError):
                _ = [
                    item
                    async for item in ConsoleProviderGateway(
                        chat_api_call_fn=refuse
                    ).stream_chat(resolution, [{"role": "user", "content": "q"}])
                ]
        standing = CONSOLE_SEND_OUTCOMES.outcome_for(
            "openai", "gpt-4.1-mini", "synthetic-test-key"
        )
    finally:
        CONSOLE_SEND_OUTCOMES.clear()

    if in_probe:
        assert standing == "no_reply"
        assert scope.readiness_skipped is True
        assert type(scope.failure) is ChatBadRequestError
    else:
        assert standing is None


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("case", "category", "standing"),
    [
        # Review round r1 (TE-1): a probe's 401 and 404 still update the
        # shared ledger, as any send's would (TASK-34100.2 AC#2) ...
        ("openrouter-expired-401", "key_rejected", "unauthorized"),
        ("openai-invalid-key-401", "key_rejected", "unauthorized"),
        ("openai-insufficient-quota-429", "no_credit", None),
        ("google-per-minute-429", "rate_limited", None),
        ("gemini-retired-404", "model_not_found", "not_found"),
        ("ollama-not-pulled-404", "local_model_not_downloaded", "not_found"),
        ("vllm-unknown-model-404", "model_not_found", "not_found"),
        # ... (TE-5) a non-400 naming a parameter the probe set still ends
        # 'no reply' as any status does ...
        ("compatible-422-names-max-tokens", "other", None),
        # ... and only the probe-only 400 leaves 'no reply' standing.
        ("openai-unsupported-parameter-400", "probe_parameter_rejected", "no_reply"),
    ],
)
async def test_the_failure_a_probe_sees_at_the_gateway_keeps_its_category(
    case, category, standing
) -> None:
    """The gateway re-raises a sanitized error that keeps only the provider's
    message, in ``console_copy`` (TASK-34100.5 AC#4): the category is read
    from what the probe scope actually records, not the raw body. The ledger
    changes exactly as a normal send's failure would change it, except for a
    400 naming a parameter only the probe set."""
    from tldw_chatbook.Chat.console_provider_gateway import (
        ConsoleProviderGateway,
        ConsoleProviderResolution,
    )
    from tldw_chatbook.Chat.console_session_settings import CONSOLE_SEND_OUTCOMES
    from tldw_chatbook.Chat.console_setup_probe_failures import categorize_failure
    from tldw_chatbook.Chat.console_setup_probe_scope import (
        SetupProbeScope,
        probe_scope,
    )
    from tldw_chatbook.Provider_Contract import ChatAPIError

    raw, provider = _probe_failure(case)

    def refuse(**_kwargs):
        raise raw

    resolution = ConsoleProviderResolution(
        provider=provider,
        base_url="https://example.invalid/v1",
        model="probe-model",
        ready=True,
        execution_key=provider,
        api_key="synthetic-test-key",
        streaming=False,
    )
    scope = SetupProbeScope(
        session_id="s-probe",
        probe_parameters=frozenset({"reasoning_effort", "max_tokens"}),
    )
    CONSOLE_SEND_OUTCOMES.clear()
    # A first token that never came, earlier: any status but a probe-only
    # 400 ends it (record_status), so the ledger shows the rule either way.
    CONSOLE_SEND_OUTCOMES.record_no_reply(provider, "probe-model")
    try:
        with probe_scope(scope), pytest.raises(ChatAPIError):
            _ = [
                item
                async for item in ConsoleProviderGateway(chat_api_call_fn=refuse).stream_chat(
                    resolution, [{"role": "user", "content": "q"}]
                )
            ]
        after = CONSOLE_SEND_OUTCOMES.outcome_for(
            provider, "probe-model", "synthetic-test-key"
        )
    finally:
        CONSOLE_SEND_OUTCOMES.clear()

    assert after == standing
    assert scope.readiness_skipped is (category == "probe_parameter_rejected")
    assert scope.failure is not None
    assert (
        categorize_failure(
            scope.failure, provider=provider, probe_parameters=scope.probe_parameters
        )
        == category
    )


#: REAL OpenAI 400 for an effort value the model does not take, recorded
#: 2026-12-13 with the repo key (gpt-5.2-pro on /v1/responses, ``reasoning:
#: {effort: low}``; a 400 is not billed). Its message names no parameter;
#: only ``error.param`` does. Evidence: .worktrees/setup-wizard-ux-qa/
#: evidence/g21v6-vr2-probe400/direct-pro-low-effort.txt.
OPENAI_PRO_LOW_EFFORT_400 = json.dumps(
    {
        "error": {
            "message": (
                "Unsupported value: 'low' is not supported with the "
                "'gpt-5.2-pro' model. Supported values are: 'medium', "
                "'high', and 'xhigh'."
            ),
            "type": "invalid_request_error",
            "param": "reasoning.effort",
            "code": "unsupported_value",
        }
    }
)


@pytest.mark.asyncio
# The real OpenAI handler reads its settings through the profile owner.
@pytest.mark.bootstrap_profile
async def test_a_probe_only_400_named_only_by_its_param_leaves_no_reply_standing(
    monkeypatch,
) -> None:
    """Review round r2 (V2-1): the 400 a real gpt-5.2-pro gives the probe's
    effort names the parameter only in ``error.param``. The request goes
    through the real gateway, ``chat_api_call`` and OpenAI handler (only
    ``requests`` is faked, with the recorded body): the param survives the
    gateway's content-free error, the probe names the category, and the
    'no reply' recorded earlier still stands."""
    from tldw_chatbook.Chat.Chat_Functions import chat_api_call
    from tldw_chatbook.Chat.console_provider_gateway import (
        ConsoleProviderGateway,
        ConsoleProviderResolution,
    )
    from tldw_chatbook.Chat.console_session_settings import (
        CONSOLE_SEND_OUTCOMES,
        ConsoleSessionSettings,
    )
    from tldw_chatbook.Chat.console_setup_probe_failures import categorize_failure
    from tldw_chatbook.Chat.console_setup_probe_profile import ProbeReplyPlan
    from tldw_chatbook.Chat.console_setup_probe_scope import (
        SetupProbeScope,
        probe_scope,
    )
    from tldw_chatbook.Provider_Contract import ChatAPIError

    sent: list[tuple[str, dict]] = []

    def post(_session, url, *_args, **kwargs):
        sent.append((url, kwargs.get("json") or json.loads(kwargs.get("data") or "{}")))
        response = requests.Response()
        response.status_code = 400
        response.url = url
        response.reason = "Bad Request"
        response.headers["Content-Type"] = "application/json"
        response._content = OPENAI_PRO_LOW_EFFORT_400.encode()
        return response

    monkeypatch.setattr("requests.Session.post", post)
    resolution = ConsoleProviderResolution(
        provider="openai",
        base_url="https://api.openai.com/v1",
        model="gpt-5.2-pro",
        ready=True,
        execution_key="openai",
        api_key="synthetic-test-key",
        streaming=False,
        max_tokens=1280,
        reasoning_effort="low",
    )
    # The plan the probe sent that day: effort "low" and the thinking cap.
    plan = ProbeReplyPlan(max_tokens=1280, reasoning_effort="low", thinks_anyway=True)
    scope = SetupProbeScope(
        session_id="s-probe",
        probe_parameters=plan.changed_parameters(
            ConsoleSessionSettings(provider="openai", model="gpt-5.2-pro")
        ),
    )
    CONSOLE_SEND_OUTCOMES.clear()
    CONSOLE_SEND_OUTCOMES.record_no_reply("openai", "gpt-5.2-pro")
    try:
        with probe_scope(scope), pytest.raises(ChatAPIError):
            _ = [
                item
                async for item in ConsoleProviderGateway(
                    chat_api_call_fn=chat_api_call, environ={}
                ).stream_chat(resolution, [{"role": "user", "content": "q"}])
            ]
        standing = CONSOLE_SEND_OUTCOMES.outcome_for(
            "openai", "gpt-5.2-pro", "synthetic-test-key"
        )
    finally:
        CONSOLE_SEND_OUTCOMES.clear()

    assert len(sent) == 1 and sent[0][0].endswith("/responses"), sent
    assert sent[0][1]["reasoning"] == {"effort": "low"}
    assert scope.failure is not None
    assert (
        categorize_failure(
            scope.failure, provider="openai", probe_parameters=scope.probe_parameters
        )
        == "probe_parameter_rejected"
    )
    assert scope.readiness_skipped is True
    assert standing == "no_reply"


@pytest.mark.parametrize(
    ("body", "param"),
    [
        (OPENAI_PRO_LOW_EFFORT_400, "reasoning.effort"),
        ('{"error": {"message": "x", "param": "messages[0].content"}}', "messages[0].content"),
        (OPENAI_UNSUPPORTED_PARAMETER_400, None),  # "param": null
        ('{"error": {"message": "x", "param": "not a field, a sentence"}}', None),
        ('{"error": {"message": "x", "param": "' + "a" * 80 + '"}}', None),
        ('{"error": "plain string"}', None),
        ("not json", None),
    ],
)
def test_only_a_field_shaped_error_param_is_kept(body, param) -> None:
    """Review round r2 (V2-1): ``error.param`` is kept for classification
    only, and only when it is shaped like a request field path; it survives
    the hosted adapters' severed chain and the gateway's content-free
    projection, and a sensitive request keeps nothing."""
    from tldw_chatbook.Chat.provider_error_reason import (
        attach_provider_reason,
        param_from_error_body,
    )
    from tldw_chatbook.Provider_Contract import project_provider_error
    from tldw_chatbook.Utils.sensitive_llm_logging import sensitive_llm_request

    assert param_from_error_body(body) == param
    response = requests.Response()
    response.status_code = 400
    response._content = body.encode()
    attached = attach_provider_reason(ChatBadRequestError(status_code=400), response)
    assert getattr(attached, "provider_param", None) == param
    assert project_provider_error(attached, "openai").provider_param == param
    with sensitive_llm_request():
        quiet = attach_provider_reason(ChatBadRequestError(status_code=400), response)
    assert getattr(quiet, "provider_param", None) is None

    # Code review (Minor 2): the bespoke handlers' path (chat_api_call's
    # raise_for_http_error) keeps it too, and also nothing when sensitive.
    from tldw_chatbook.Chat.Chat_Functions import raise_for_http_error

    def bespoke() -> ChatBadRequestError:
        try:
            try:
                raise requests.HTTPError(response=response)
            except requests.HTTPError as http_error:
                raise_for_http_error("openai", http_error, None)
        except ChatBadRequestError as exc:
            return exc
        raise AssertionError("no ChatBadRequestError")

    assert bespoke().provider_param == param
    with sensitive_llm_request():
        quiet_bespoke = bespoke()
    assert getattr(quiet_bespoke, "provider_param", None) is None


#: A 400 naming the reply cap (OpenAI-compatible shape; constructed: the
#: probe's 256 and 1,280 are within every hosted model's limit).
COMPATIBLE_400_NAMING_MAX_TOKENS = json.dumps(
    {
        "error": {
            "message": "max_tokens is too large: 256. This model supports at most 128.",
            "type": "invalid_request_error",
            "param": "max_tokens",
            "code": None,
        }
    }
)
#: A 400 whose message says "reasoning" without naming a parameter.
UNRELATED_400_SAYING_REASONING = json.dumps(
    {
        "error": {
            "message": "The reasoning model is temporarily unavailable for this request.",
            "type": "invalid_request_error",
            "param": None,
            "code": None,
        }
    }
)


@pytest.mark.asyncio
async def test_a_probe_400_naming_the_reply_cap_records_readiness() -> None:
    """Code review (Minor 3), coordinator ruling 2026-12-13 pending owner
    confirmation: a parameter is probe-only only if an ordinary send does not
    carry it, or it is a reasoning field the probe adds or changes. Every
    ordinary send carries a reply cap, so a probe 400 naming ``max_tokens``
    records readiness like any other failure: the earlier 'no reply' ends."""
    from tldw_chatbook.Chat.console_provider_gateway import (
        ConsoleProviderGateway,
        ConsoleProviderResolution,
    )
    from tldw_chatbook.Chat.console_session_settings import (
        CONSOLE_SEND_OUTCOMES,
        ConsoleSessionSettings,
    )
    from tldw_chatbook.Chat.console_setup_probe_failures import categorize_failure
    from tldw_chatbook.Chat.console_setup_probe_profile import probe_reply_plan
    from tldw_chatbook.Chat.console_setup_probe_scope import (
        SetupProbeScope,
        probe_scope,
    )

    raw = _raised_from_http(
        ChatBadRequestError(provider="openai", message="Bad request."),
        400,
        COMPATIBLE_400_NAMING_MAX_TOKENS,
    )

    def refuse(**_kwargs):
        raise raw

    resolution = ConsoleProviderResolution(
        provider="openai",
        base_url="https://api.openai.com/v1",
        model="gpt-4.1-mini",
        ready=True,
        execution_key="openai",
        api_key="synthetic-test-key",
        streaming=False,
        max_tokens=256,
    )
    # The probe's real plan for an ordinary model against a session cap.
    scope = SetupProbeScope(
        session_id="s-probe",
        probe_parameters=probe_reply_plan("openai", "gpt-4.1-mini").changed_parameters(
            ConsoleSessionSettings(provider="openai", model="gpt-4.1-mini", max_tokens=4096)
        ),
    )
    CONSOLE_SEND_OUTCOMES.clear()
    CONSOLE_SEND_OUTCOMES.record_no_reply("openai", "gpt-4.1-mini")
    try:
        with probe_scope(scope), pytest.raises(ChatBadRequestError):
            _ = [
                item
                async for item in ConsoleProviderGateway(chat_api_call_fn=refuse).stream_chat(
                    resolution, [{"role": "user", "content": "q"}]
                )
            ]
        standing = CONSOLE_SEND_OUTCOMES.outcome_for(
            "openai", "gpt-4.1-mini", "synthetic-test-key"
        )
    finally:
        CONSOLE_SEND_OUTCOMES.clear()

    assert scope.readiness_skipped is False
    assert standing is None
    assert (
        categorize_failure(
            scope.failure, provider="openai", probe_parameters=scope.probe_parameters
        )
        == "other"
    )


@pytest.mark.parametrize(
    ("body", "probe_only"),
    [
        # Generic words anywhere on the chain are not a parameter.
        (UNRELATED_400_SAYING_REASONING, False),
        # The provider's own parameter-naming shapes are.
        (OPENAI_UNSUPPORTED_PARAMETER_400, True),
        (
            '{"error": {"message": "Unsupported parameter: \'reasoning_effort\' is not '
            'supported with this model.", "type": "invalid_request_error"}}',
            True,
        ),
        (
            '{"type": "error", "error": {"type": "invalid_request_error", "message": '
            '"thinking.type: Input tag \'disabled\' found using \'type\' does not '
            'match any of the expected tags"}}',
            True,
        ),
    ],
)
def test_only_a_named_parameter_makes_a_400_probe_only(body, probe_only) -> None:
    """Code review (Minor 3): the text fallback matches the provider's
    parameter-naming patterns (an argument or parameter named, a quoted
    name, a leading field path), never a generic word such as "reasoning"
    in a sentence."""
    from tldw_chatbook.Chat.console_setup_probe_failures import (
        is_probe_parameter_rejection,
    )

    exc = _raised_from_http(
        ChatBadRequestError(provider="openai", message="Bad request."), 400, body
    )
    names = {"reasoning_effort", "reasoning", "effort", "thinking", "output_config"}

    assert is_probe_parameter_rejection(exc, names) is probe_only
    # The same through the gateway's content-free error, which keeps the
    # provider's sentence only in its copy.
    projected = ChatBadRequestError(provider="openai", status_code=400)
    projected.console_copy = (
        "Provider error from OpenAI: bad request. Status: 400. OpenAI says: “"
        + json.loads(body)["error"]["message"]
        + "”"
    )
    assert is_probe_parameter_rejection(projected, names) is probe_only
