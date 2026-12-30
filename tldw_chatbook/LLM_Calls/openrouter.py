"""OpenRouter hosted Chat-Completions provider profile (TASK-32851, ADR-062).

Transport, bounded retries, strict SSE framing, streamed usage capture, and
exactly-once resource closure live in :mod:`tldw_chatbook.LLM_Calls.hosted_chat`;
this module owns OpenRouter's request resolution, payload allowlist (including
the ``top_k``/``min_p`` fields and the ``HTTP-Referer``/``X-Title`` attribution
headers its wire contract requires, forwarded through the engine's neutral
``extra_headers`` capability), finish policy, and the legacy consumer surfaces.

Defects the migration fixes match the groq profile's (clean Stop, requested
and forwarded streamed usage, exactly one ``[DONE]``); pinned in
``Tests/LLM_Calls/test_groq_openrouter_migration_characterization.py``.
"""

from __future__ import annotations

import time
from collections.abc import Mapping
from typing import Any

from loguru import logger

from tldw_chatbook.Provider_Contract import (
    ChatAuthenticationError,
    ChatBadRequestError,
    ChatConfigurationError,
    ChatProviderError,
    ChatRateLimitError,
)
from tldw_chatbook.Chat.console_provider_endpoints import builtin_provider_endpoint
from tldw_chatbook.config import (
    get_runtime_config_snapshot,
    resolve_provider_api_key,
)
from tldw_chatbook.LLM_Calls import recovery_review as _provider_recovery
from tldw_chatbook.LLM_Calls.hosted_chat import (
    HostedChatProtocolError,
    HostedChatStream,
    HostedChatTurn,
    HostedHTTPTransportConfig,
    hosted_chat_request,
    unreadable_reply_error,
)
from tldw_chatbook.LLM_Calls.legacy_line_stream import LegacyLineStream
from tldw_chatbook.Metrics.metrics_logger import log_counter, log_histogram
from tldw_chatbook.Utils.sensitive_llm_logging import (
    is_sensitive_llm_request,
    llm_retry_count,
    safe_llm_request_payload_summary,
)


class OpenRouterFinishPolicy:
    """Validate OpenRouter finish and reasoning fields.

    OpenRouter proxies many upstream models and forwards their OpenAI-family
    finish reasons; ``content_filter`` is grouped with the terminal-text
    reasons so a filtered completion is a classified terminal state.
    """

    reasoning_disposition = "proprietary"

    def validate_finish(
        self,
        *,
        finish_reason: object,
        has_text: bool,
        has_calls: bool,
    ) -> str:
        if finish_reason not in {"stop", "tool_calls", "length", "content_filter"}:
            raise HostedChatProtocolError("OpenRouter finish state is malformed.")
        if finish_reason == "tool_calls":
            if not has_calls:
                raise HostedChatProtocolError(
                    "OpenRouter finish state is inconsistent."
                )
        elif finish_reason == "length" and not has_text and not has_calls:
            raise ChatProviderError(
                provider="openrouter",
                message=(
                    "OpenRouter reached the max-tokens limit before writing a reply. "
                    "Raise Max tokens and try again."
                ),
                status_code=400,
            )
        elif has_calls or not has_text:
            raise HostedChatProtocolError("OpenRouter finish state is inconsistent.")
        return finish_reason  # type: ignore[return-value]

    def validate_reasoning_content(self, value: object) -> str | None:
        if value is None:
            return None
        if not isinstance(value, str):
            raise HostedChatProtocolError("OpenRouter reasoning content is malformed.")
        return value


_FINISH_POLICY = OpenRouterFinishPolicy()


# Official response annotations, never universal hosted-parser fields.
# Each is validated, then dropped -- never passed through -- and any other
# unknown key still fails closed (no tolerant profile). TASK-34100.2 AC#16
# recorded real replies (Tests/fixtures/openrouter_live_replies.json): the
# message and stream delta also carry ``refusal`` (null; a refusal's text
# becomes the reply, see ``_surface_refusal``), a reasoning model
# sends ``reasoning_details`` as a list of objects (hosted_chat's
# ``_LIST_OF_OBJECTS_ALLOWANCES`` rule), and a non-streaming tool call numbers
# each ``message.tool_calls`` item with ``index`` (an int in range,
# ``_TOOL_CALL_ALLOWANCE_RULES``). The stream's repeated terminal usage choice
# is ``_OpenRouterWireNormalizer``'s.
_OPENROUTER_RESPONSE_KEYS = frozenset(
    {"provider", "service_tier", "openrouter_metadata"}
)
_OPENROUTER_CHOICE_KEYS = frozenset({"native_finish_reason", "logprobs"})
_OPENROUTER_MESSAGE_KEYS = frozenset({"refusal", "reasoning", "reasoning_details"})
_OPENROUTER_TOOL_CALL_KEYS = frozenset({"index"})


def _surface_refusal(choice: Mapping[str, Any], field: str) -> Mapping[str, Any]:
    """Make a model's refusal its reply text (TASK-34100.2 pre-merge review M-1).

    An OpenAI-family model that declines answers ``content: null`` with its
    reason in ``refusal`` (a stream sends it in ``delta.refusal``). Dropping
    it, as the allowance does, left a reply with no text that the finish
    policy refused as inconsistent: a protocol error in place of the model's
    own words.

    Args:
        choice: One response or stream choice.
        field: ``"message"`` (non-streaming) or ``"delta"`` (streaming).

    Returns:
        ``choice`` itself when it carries no refusal text, else a copy whose
        ``content`` is the refusal and which has no ``refusal`` key.

    Raises:
        HostedChatProtocolError: The refusal is not a string, or it sits
            beside text in the same message or delta.
    """
    body = choice.get(field)
    if not isinstance(body, Mapping) or body.get("refusal") is None:
        return choice  # a null refusal is validated and dropped by the allowance
    refusal = body["refusal"]
    if not isinstance(refusal, str) or body.get("content") not in (None, ""):
        raise HostedChatProtocolError("OpenRouter refusal is malformed.")
    surfaced = {key: value for key, value in body.items() if key != "refusal"}
    surfaced["content"] = refusal
    return {**choice, field: surfaced}


class _OpenRouterWireNormalizer:
    """Keep OpenRouter's content-free repeated terminal usage choice call-local."""

    def __init__(self, *, streaming: bool) -> None:
        self._streaming = streaming
        self._finish: str | None = None
        self._native_finish: str | None = None

    def __call__(self, response: Mapping[str, Any]) -> Mapping[str, Any]:
        choices = response.get("choices")
        if "error" in response or (
            isinstance(choices, list)
            and any(
                isinstance(choice, Mapping) and "error" in choice for choice in choices
            )
        ):
            raise ChatProviderError(
                provider="openrouter",
                message="OpenRouter reported an error during the response.",
                status_code=502,
            )
        if (
            not isinstance(choices, list)
            or len(choices) != 1
            or not isinstance(choices[0], Mapping)
        ):
            return response
        choice = choices[0]
        native = choice.get("native_finish_reason")
        if native is not None and not isinstance(native, str):
            raise HostedChatProtocolError(
                "OpenRouter native finish state is malformed."
            )
        logprobs = choice.get("logprobs")
        if logprobs is not None and not isinstance(logprobs, Mapping):
            raise HostedChatProtocolError("OpenRouter logprobs are malformed.")
        surfaced = _surface_refusal(choice, "delta" if self._streaming else "message")
        if surfaced is not choice:
            choice = surfaced
            response = {**response, "choices": [choice]}
        if not self._streaming:
            return response
        finish = choice.get("finish_reason")
        if self._finish is None:
            if isinstance(finish, str):
                self._finish = finish
                self._native_finish = native
            return response
        # The provider intentionally repeats finish/native_finish in the final
        # usage choice. Validate everything consumed before converting it to
        # the neutral parser's empty-choice accounting frame.
        if response.get("usage") is None:
            return response
        if (
            set(choice) - {"index", "delta", "finish_reason"} - _OPENROUTER_CHOICE_KEYS
            or type(choice.get("index")) is not int  # JSON integers must exclude booleans and subclasses.
            or choice.get("index") != 0
            or finish != self._finish
            or (self._native_finish is not None and native != self._native_finish)
        ):
            raise HostedChatProtocolError(
                "OpenRouter terminal usage choice is malformed."
            )
        delta = choice.get("delta")
        if (
            not isinstance(delta, Mapping)
            or set(delta) - {"role", "content"}
            or ("role" in delta and delta["role"] != "assistant")
            or delta.get("content") not in (None, "")
        ):
            raise HostedChatProtocolError(
                "OpenRouter terminal usage delta is malformed."
            )
        return {**response, "choices": []}


class OpenRouterResponse(dict):
    """Public legacy response dict with the normalized terminal turn attached."""

    def __init__(self, value: dict[str, Any], *, terminal_turn: HostedChatTurn) -> None:
        super().__init__(value)
        self._terminal_turn = terminal_turn

    @property
    def terminal_turn(self) -> HostedChatTurn:
        return self._terminal_turn


def _openrouter_turn_response(turn: HostedChatTurn) -> OpenRouterResponse:
    message = turn.assistant_message
    if message is None:
        raise HostedChatProtocolError("OpenRouter response message is incomplete.")
    response: dict[str, Any] = {
        "choices": [
            {
                "index": 0,
                "message": dict(message),
                "finish_reason": turn.finish_reason,
            }
        ]
    }
    if turn.usage is not None:
        response["usage"] = dict(turn.usage)
    return OpenRouterResponse(response, terminal_turn=turn)


def _log_usage_metrics(model: str, usage: dict[str, Any]) -> None:
    log_histogram(
        "openrouter_api_input_tokens",
        usage.get("prompt_tokens", 0),
        labels={"model": model},
    )
    log_histogram(
        "openrouter_api_output_tokens",
        usage.get("completion_tokens", 0),
        labels={"model": model},
    )
    log_histogram(
        "openrouter_api_total_tokens",
        usage.get("total_tokens", 0),
        labels={"model": model},
    )
    from tldw_chatbook.Chat.session_usage import session_usage  # deferred: boot census (ADR-097)

    session_usage().record_provider_payload(usage, provider="openrouter", model=model)


def _log_error_metrics(model: str, duration: float, exc: BaseException) -> None:
    status_code = getattr(exc, "status_code", None)
    error_type = "http_error" if status_code is not None else exc.__class__.__name__
    labels: dict[str, str] = {"model": model, "error_type": error_type}
    if status_code is not None:
        labels["status_code"] = str(status_code)
    log_counter("openrouter_api_error", labels=labels)
    log_histogram("openrouter_api_error_response_time", duration, labels=labels)


@_provider_recovery.unqualified
def chat_with_openrouter(
    input_data: list[dict[str, Any]],
    model: str | None = None,
    api_key: str | None = None,
    system_message: str | None = None,
    temp: float | None = None,
    streaming: bool | None = False,
    # OpenRouter specific names from your map
    top_p: float | None = None,  # from generic topp
    top_k: int | None = None,  # from generic topk
    min_p: float | None = None,  # from generic minp (OpenRouter uses min_p not minp)
    max_tokens: int | None = None,
    seed: int | None = None,
    stop: str | list[str] | None = None,
    response_format: dict[str, str] | None = None,
    n: int | None = None,
    user: str | None = None,  # from user_identifier
    tools: list[dict[str, Any]] | None = None,
    tool_choice: str | dict[str, Any] | None = None,
    logit_bias: dict[str, float] | None = None,
    presence_penalty: float | None = None,
    frequency_penalty: float | None = None,
    logprobs: bool | None = None,
    top_logprobs: int | None = None,
    custom_prompt_arg: str | None = None,
    api_base_url: str | None = None,
):
    del custom_prompt_arg
    start_time = time.time()
    cli_api_settings = get_runtime_config_snapshot().values.get("api_settings", {})
    openrouter_config = cli_api_settings.get("openrouter", {})
    final_api_key = api_key or resolve_provider_api_key(
        openrouter_config.get("api_key")
    )
    if not final_api_key:
        raise ChatConfigurationError(
            provider="openrouter", message="OpenRouter API Key required."
        )
    # TASK-34100.2.2: the shipped default, in the casing OpenRouter lists.
    current_model = model or openrouter_config.get(
        "model", "meta-llama/llama-3.1-8b-instruct"
    )
    current_temp = (
        temp if temp is not None else float(openrouter_config.get("temperature", 0.7))
    )
    current_streaming_cfg = openrouter_config.get("streaming", False)
    current_streaming = (
        streaming
        if streaming is not None
        else (
            str(current_streaming_cfg).lower() == "true"
            if isinstance(current_streaming_cfg, str)
            else bool(current_streaming_cfg)
        )
    )

    log_counter(
        "openrouter_api_request",
        labels={"model": current_model, "streaming": str(current_streaming)},
    )

    def _coerce_int(value: Any) -> int | None:
        if value is None:
            return None
        try:
            return int(value)
        except (TypeError, ValueError):
            logger.warning(f"Could not cast '{value}' to int. Using default.")
            return None

    current_max_tokens = (
        max_tokens
        if max_tokens is not None
        else _coerce_int(openrouter_config.get("max_tokens"))
    )

    api_messages = []
    if system_message:
        api_messages.append({"role": "system", "content": system_message})
    api_messages.extend(input_data)

    data: dict[str, Any] = {
        "model": current_model,
        "messages": api_messages,
        "stream": current_streaming,
    }
    # Add all other accepted parameters to data if they are not None
    if current_temp is not None:
        data["temperature"] = current_temp
    if top_p is not None:
        data["top_p"] = top_p
    if top_k is not None:
        data["top_k"] = top_k
    if min_p is not None:
        data["min_p"] = min_p  # OpenRouter uses min_p
    if current_max_tokens is not None:
        data["max_tokens"] = current_max_tokens
    if seed is not None:
        data["seed"] = seed
    if stop is not None:
        data["stop"] = stop
    if response_format is not None:
        data["response_format"] = response_format
    if n is not None:
        data["n"] = n
    if user is not None:
        data["user"] = user
    if tools is not None:
        data["tools"] = tools
    if tool_choice is not None:
        data["tool_choice"] = tool_choice
    if logit_bias is not None:
        data["logit_bias"] = logit_bias
    if presence_penalty is not None:
        data["presence_penalty"] = presence_penalty
    if frequency_penalty is not None:
        data["frequency_penalty"] = frequency_penalty
    if logprobs is not None:
        data["logprobs"] = logprobs
    if top_logprobs is not None and data.get("logprobs"):
        data["top_logprobs"] = top_logprobs
    if current_streaming:
        data["stream_options"] = {"include_usage": True}

    base_url = (
        api_base_url
        or openrouter_config.get("api_base_url")
        or builtin_provider_endpoint("openrouter", openrouter_config)
    )
    if not is_sensitive_llm_request():
        # task-2116: allowlisted summary only; see the OpenAI branch in
        # LLM_API_Calls for why a denylist isn't safe here.
        logger.debug(
            "OpenRouter Request Payload (safe fields only): "
            f"{safe_llm_request_payload_summary(data)}"
        )

    config = HostedHTTPTransportConfig(
        provider="openrouter",
        base_url=base_url,
        api_key=final_api_key,
        timeout=180.0 if current_streaming else 120.0,
        retries=llm_retry_count(int(openrouter_config.get("api_retries", 3))),
        retry_delay=float(openrouter_config.get("api_retry_delay", 1)),
        extra_headers={
            "HTTP-Referer": openrouter_config.get("site_url", "http://localhost"),
            "X-Title": openrouter_config.get("site_name", "TLDW-API"),
        },
    )
    try:
        result = hosted_chat_request(
            config=config,
            payload=data,
            streaming=current_streaming,
            finish_policy=_FINISH_POLICY,
            allowed_extra_keys=_OPENROUTER_RESPONSE_KEYS,
            allowed_choice_keys=_OPENROUTER_CHOICE_KEYS,
            allowed_message_keys=_OPENROUTER_MESSAGE_KEYS,
            allowed_tool_call_keys=_OPENROUTER_TOOL_CALL_KEYS,
            wire_normalizer=_OpenRouterWireNormalizer(streaming=current_streaming),
            refused_body_protocol_error=True,  # TASK-34100.5.2
        )
    except HostedChatProtocolError:
        # TASK-34100.5.2: OpenRouter answered; the app could not read it.
        # Not a 502, so it is neither retried nor called an outage.
        error = unreadable_reply_error("openrouter", "OpenRouter")
        _log_error_metrics(current_model, time.time() - start_time, exc=error)
        raise error from None
    except (
        ChatAuthenticationError,
        ChatRateLimitError,
        ChatBadRequestError,
        ChatProviderError,
    ) as exc:
        # The engine converts every transport failure to a typed, redacted
        # Chat error before it reaches here (ADR-062); matching the moonshot
        # exemplar, anything else propagates raw rather than being wrapped.
        _log_error_metrics(current_model, time.time() - start_time, exc=exc)
        raise

    duration = time.time() - start_time
    log_histogram(
        "openrouter_api_response_time",
        duration,
        labels={
            "model": current_model,
            "streaming": str(current_streaming),
        },
    )
    log_counter(
        "openrouter_api_success",
        labels={"model": current_model, "streaming": str(current_streaming)},
    )

    if isinstance(result, HostedChatStream):
        return LegacyLineStream(result, provider="openrouter", label="OpenRouter")
    if result.usage is not None:
        _log_usage_metrics(current_model, result.usage)
    return _openrouter_turn_response(result)
