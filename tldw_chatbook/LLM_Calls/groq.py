"""Groq hosted Chat-Completions provider profile (TASK-32851, ADR-062).

Transport, bounded retries, strict SSE framing, streamed usage capture, and
exactly-once resource closure live in :mod:`tldw_chatbook.LLM_Calls.hosted_chat`;
this module owns Groq's request resolution, payload allowlist, finish policy,
and the legacy consumer surfaces: the shared
:class:`~tldw_chatbook.LLM_Calls.legacy_line_stream.LegacyLineStream`
(newline data lines, one trailing sentinel) and the legacy ``GroqResponse``
choices/usage dict.

Defects the migration fixes, each pinned in
``Tests/LLM_Calls/test_groq_openrouter_migration_characterization.py``:
Stop no longer raises ``RuntimeError`` after ``GeneratorExit`` nor leaks the
response (no sentinel yield inside ``finally``); ``stream_options`` is
requested and the trailing usage chunk is forwarded; a completed stream ends
with exactly one ``[DONE]`` (the old relay emitted the provider's own sentinel
plus a synthetic one); and the metric series name ``groq``.
"""

from __future__ import annotations

import json
import math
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

# https://console.groq.com/docs/quickstart


class GroqFinishPolicy:
    """Validate Groq finish and reasoning fields.

    Groq emits the standard OpenAI finish reasons; ``content_filter`` is
    grouped with the terminal-text reasons so a filtered completion is a
    classified terminal state, not a protocol error.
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
            raise HostedChatProtocolError("Groq finish state is malformed.")
        if finish_reason == "tool_calls":
            if not has_calls:
                raise HostedChatProtocolError("Groq finish state is inconsistent.")
        elif finish_reason == "length" and not has_text and not has_calls:
            raise ChatProviderError(
                provider="groq",
                message=(
                    "Groq reached the max-tokens limit before writing a reply. "
                    "Raise Max tokens and try again."
                ),
                status_code=400,
            )
        elif has_calls or not has_text:
            raise HostedChatProtocolError("Groq finish state is inconsistent.")
        return finish_reason  # type: ignore[return-value]

    def validate_reasoning_content(self, value: object) -> str | None:
        if value is None:
            return None
        if not isinstance(value, str):
            raise HostedChatProtocolError("Groq reasoning content is malformed.")
        return value


_FINISH_POLICY = GroqFinishPolicy()


# Ordinary metadata only; provider-hosted execution remains unsupported.
_GROQ_RESPONSE_KEYS = frozenset({"x_groq", "service_tier", "usage_breakdown"})
_GROQ_STREAM_RESPONSE_KEYS = _GROQ_RESPONSE_KEYS | {"obfuscation"}
_GROQ_CHOICE_KEYS = frozenset({"logprobs"})
_GROQ_MESSAGE_KEYS = frozenset({"reasoning"})
_GROQ_METADATA_KEYS = frozenset({"id", "debug", "seed", "usage"})
_GROQ_STREAM_METADATA_KEYS = _GROQ_METADATA_KEYS | {"error", "usage_breakdown"}
_GROQ_CACHE_KEYS = frozenset({"dram_cached_tokens", "sram_cached_tokens"})
_GROQ_TOKEN_KEYS = frozenset({"prompt_tokens", "completion_tokens", "total_tokens"})
_GROQ_TIME_KEYS = frozenset(
    {"queue_time", "prompt_time", "completion_time", "total_time"}
)


def _normalize_groq_wire(
    response: Mapping[str, Any], *, streaming: bool
) -> Mapping[str, Any]:
    """Reconcile Groq metadata without dropping accounting or terminal errors.

    Args:
        response: Bounded decoded body or SSE event; never mutated.
        streaming: Whether x_groq.usage means completion usage rather than cache metrics.

    Returns:
        A copied envelope with streamed nested usage promoted to ordinary usage.

    Raises:
        HostedChatProtocolError: For malformed metadata or conflicting accounting.
        ChatProviderError: When Groq reports a nested stream failure.
    """
    obfuscation = response.get("obfuscation")
    if obfuscation is not None and not isinstance(obfuscation, str):
        raise HostedChatProtocolError("Groq stream obfuscation is malformed.")
    metadata = response.get("x_groq")
    if metadata is None:
        return response
    allowed = _GROQ_STREAM_METADATA_KEYS if streaming else _GROQ_METADATA_KEYS
    if not isinstance(metadata, Mapping) or set(metadata) - allowed:
        raise HostedChatProtocolError("Groq response metadata is malformed.")
    if not streaming and not isinstance(metadata.get("id"), str):
        raise HostedChatProtocolError("Groq request ID is malformed.")
    for key in ("id", "seed", "debug", "usage_breakdown"):
        value = metadata.get(key)
        if value is None:
            continue
        valid = (
            isinstance(value, str)
            if key == "id"
            else type(value) is int  # JSON integers must exclude booleans and subclasses.
            if key == "seed"
            else isinstance(value, Mapping)
        )
        if not valid:
            raise HostedChatProtocolError("Groq response metadata is malformed.")
    error = metadata.get("error")
    if error is not None:
        if not isinstance(error, str):
            raise HostedChatProtocolError("Groq stream error is malformed.")
        raise ChatProviderError(
            provider="groq",
            message="Groq reported an error during the response.",
            status_code=502,
        )
    nested_usage = metadata.get("usage")
    if nested_usage is None:
        return response
    if not isinstance(nested_usage, Mapping):
        raise HostedChatProtocolError("Groq response usage is malformed.")
    if not streaming:
        if set(nested_usage) - _GROQ_CACHE_KEYS or any(
            value is not None and (type(value) is not int or value < 0)  # JSON integers must exclude booleans and subclasses.
            for value in nested_usage.values()
        ):
            raise HostedChatProtocolError("Groq cache usage is malformed.")
        return response
    if set(nested_usage) - (
        _GROQ_TOKEN_KEYS
        | _GROQ_TIME_KEYS
        | {"completion_tokens_details", "prompt_tokens_details"}
    ):
        raise HostedChatProtocolError("Groq stream usage is malformed.")
    if any(
        type(nested_usage.get(key)) is not int or nested_usage[key] < 0  # JSON integers must exclude booleans and subclasses.
        for key in _GROQ_TOKEN_KEYS
    ):
        raise HostedChatProtocolError("Groq stream usage is malformed.")
    for key in _GROQ_TIME_KEYS:
        value = nested_usage.get(key)
        if value is not None and (
            type(value) not in {int, float} or not math.isfinite(value) or value < 0
        ):
            raise HostedChatProtocolError("Groq stream usage is malformed.")
    for key, counter in (
        ("completion_tokens_details", "reasoning_tokens"),
        ("prompt_tokens_details", "cached_tokens"),
    ):
        detail = nested_usage.get(key)
        if detail is not None and (
            not isinstance(detail, Mapping)
            or set(detail) != {counter}
            or type(detail.get(counter)) is not int  # JSON integers must exclude booleans and subclasses.
            or detail[counter] < 0
        ):
            raise HostedChatProtocolError("Groq stream usage detail is malformed.")
    top_usage = response.get("usage")
    if top_usage is not None and json.dumps(top_usage, sort_keys=True) != json.dumps(
        nested_usage, sort_keys=True
    ):
        raise HostedChatProtocolError("Groq stream usage conflicts.")
    return {**response, "usage": dict(nested_usage)}


class GroqResponse(dict):
    """Public legacy response dict with the normalized terminal turn attached."""

    def __init__(self, value: dict[str, Any], *, terminal_turn: HostedChatTurn) -> None:
        super().__init__(value)
        self._terminal_turn = terminal_turn

    @property
    def terminal_turn(self) -> HostedChatTurn:
        return self._terminal_turn


def _groq_turn_response(turn: HostedChatTurn) -> GroqResponse:
    message = turn.assistant_message
    if message is None:
        raise HostedChatProtocolError("Groq response message is incomplete.")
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
    return GroqResponse(response, terminal_turn=turn)


def _log_usage_metrics(model: str, usage: dict[str, Any]) -> None:
    log_histogram(
        "groq_api_input_tokens", usage.get("prompt_tokens", 0), labels={"model": model}
    )
    log_histogram(
        "groq_api_output_tokens",
        usage.get("completion_tokens", 0),
        labels={"model": model},
    )
    log_histogram(
        "groq_api_total_tokens", usage.get("total_tokens", 0), labels={"model": model}
    )
    from tldw_chatbook.Chat.session_usage import session_usage  # deferred: boot census (ADR-097)

    session_usage().record_provider_payload(usage, provider="groq", model=model)


def _log_error_metrics(model: str, duration: float, exc: BaseException) -> None:
    status_code = getattr(exc, "status_code", None)
    error_type = "http_error" if status_code is not None else exc.__class__.__name__
    labels: dict[str, str] = {"model": model, "error_type": error_type}
    if status_code is not None:
        labels["status_code"] = str(status_code)
    log_counter("groq_api_error", labels=labels)
    log_histogram("groq_api_error_response_time", duration, labels=labels)


@_provider_recovery.unqualified
def chat_with_groq(
    input_data: list[dict[str, Any]],
    model: str | None = None,
    api_key: str | None = None,
    system_message: str | None = None,
    temp: float | None = None,
    maxp: float | None = None,  # top_p
    streaming: bool | None = False,
    max_tokens: int | None = None,
    seed: int | None = None,
    stop: str | list[str] | None = None,
    response_format: dict[str, str] | None = None,
    n: int | None = None,
    user: str | None = None,  # user_identifier
    tools: list[dict[str, Any]] | None = None,
    tool_choice: str | dict[str, Any] | None = None,
    logit_bias: dict[str, float] | None = None,
    presence_penalty: float | None = None,
    frequency_penalty: float | None = None,
    logprobs: bool | None = None,
    top_logprobs: int | None = None,
    custom_prompt_arg: str | None = None,  # Legacy
    api_base_url: str | None = None,
):
    del custom_prompt_arg
    start_time = time.time()
    cli_api_settings = get_runtime_config_snapshot().values.get("api_settings", {})
    groq_config = cli_api_settings.get("groq", {})
    final_api_key = api_key or resolve_provider_api_key(groq_config.get("api_key"))
    if not final_api_key:
        raise ChatConfigurationError(provider="groq", message="Groq API Key required.")

    logger.debug("Groq: API key provided.")

    current_model = model or groq_config.get("model", "llama3-8b-8192")
    current_temp = (
        temp if temp is not None else float(groq_config.get("temperature", 0.2))
    )
    current_top_p = maxp  # Groq uses top_p
    current_streaming_cfg = groq_config.get("streaming", False)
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
        "groq_api_request",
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
        else _coerce_int(groq_config.get("max_tokens"))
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
    if current_temp is not None:
        data["temperature"] = current_temp
    if current_top_p is not None:
        data["top_p"] = current_top_p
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
    if top_logprobs is not None and data.get("logprobs") is True:
        data["top_logprobs"] = top_logprobs
    if current_streaming:
        # Groq is OpenAI-compatible: request the trailing usage chunk so the
        # engine's usage validation (and the Console usage ledger) have it.
        data["stream_options"] = {"include_usage": True}

    base_url = (
        api_base_url
        or groq_config.get("api_base_url")
        or builtin_provider_endpoint("groq", groq_config)
    )
    if not is_sensitive_llm_request():
        # task-2116: allowlisted summary only; see the OpenAI branch in
        # LLM_API_Calls for why a denylist isn't safe here.
        logger.debug(
            "Groq Request Payload (safe fields only): "
            f"{safe_llm_request_payload_summary(data)}"
        )

    config = HostedHTTPTransportConfig(
        provider="groq",
        base_url=base_url,
        api_key=final_api_key,
        timeout=180.0 if current_streaming else 120.0,
        retries=llm_retry_count(int(groq_config.get("api_retries", 3))),
        retry_delay=float(groq_config.get("api_retry_delay", 1)),
    )
    try:
        result = hosted_chat_request(
            config=config,
            payload=data,
            streaming=current_streaming,
            finish_policy=_FINISH_POLICY,
            allowed_extra_keys=(
                _GROQ_STREAM_RESPONSE_KEYS if current_streaming else _GROQ_RESPONSE_KEYS
            ),
            allowed_choice_keys=_GROQ_CHOICE_KEYS,
            allowed_message_keys=_GROQ_MESSAGE_KEYS,
            wire_normalizer=lambda response: _normalize_groq_wire(
                response, streaming=current_streaming
            ),
            refused_body_protocol_error=True,  # TASK-34100.5.2
        )
    except HostedChatProtocolError:
        # TASK-34100.5.2: Groq answered; the app could not read it.
        error = unreadable_reply_error("groq", "Groq")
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
        "groq_api_response_time",
        duration,
        labels={
            "model": current_model,
            "streaming": str(current_streaming),
        },
    )
    log_counter(
        "groq_api_success",
        labels={"model": current_model, "streaming": str(current_streaming)},
    )

    if isinstance(result, HostedChatStream):
        return LegacyLineStream(result, provider="groq", label="Groq")
    if result.usage is not None:
        _log_usage_metrics(current_model, result.usage)
    return _groq_turn_response(result)
