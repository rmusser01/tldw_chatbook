"""DeepSeek hosted Chat-Completions provider profile (TASK-32852, ADR-062).

Transport, bounded retries, strict SSE framing, streamed usage capture, and
exactly-once resource closure live in :mod:`tldw_chatbook.LLM_Calls.hosted_chat`;
this module owns DeepSeek's request resolution, payload allowlist, finish
policy, and the legacy consumer surfaces (the shared ``LegacyLineStream`` and
the legacy ``DeepSeekResponse`` choices/usage dict).

Defects the migration fixes, pinned in
``Tests/LLM_Calls/test_groq_openrouter_migration_characterization.py``:
the sentinel-in-``finally`` Stop leak, unrequested/unforwarded streamed
usage, the duplicated ``[DONE]`` on normal completion, the synthetic
error-chunk yield on stream-read failures (a typed, redacted error now
raises instead), and the wrong metric labels (the old non-streaming path
logged ``mistral_api_*`` series for DeepSeek).

TASK-15677 (ADR-064, DeepSeek dual-API) builds on this profile: its
Responses-API wire mode lands as a mode here rather than on a hand-rolled
handler.
"""

from __future__ import annotations

import time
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
    normalize_hosted_chat_base_url,
)
from tldw_chatbook.LLM_Calls.legacy_line_stream import LegacyLineStream
from tldw_chatbook.Metrics.metrics_logger import log_counter, log_histogram
from tldw_chatbook.Utils.sensitive_llm_logging import (
    is_sensitive_llm_request,
    llm_retry_count,
    safe_llm_request_payload_summary,
)


class DeepSeekFinishPolicy:
    """Validate DeepSeek finish and reasoning fields.

    Interrupted output can have no final text, including when reasoning uses
    the token limit. Preserve its finish state and usage without accepting tools.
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
            raise HostedChatProtocolError("DeepSeek finish state is malformed.")
        if finish_reason == "tool_calls":
            if not has_calls:
                raise HostedChatProtocolError("DeepSeek finish state is inconsistent.")
        elif has_calls or (finish_reason == "stop" and not has_text):
            raise HostedChatProtocolError("DeepSeek finish state is inconsistent.")
        return finish_reason  # type: ignore[return-value]

    def validate_reasoning_content(self, value: object) -> str | None:
        if value is None:
            return None
        if not isinstance(value, str):
            raise HostedChatProtocolError("DeepSeek reasoning content is malformed.")
        return value


_FINISH_POLICY = DeepSeekFinishPolicy()


def _protocol_error(exc: HostedChatProtocolError) -> ChatProviderError:
    # These validator messages contain only host-owned labels, never response values.
    error = ChatProviderError(
        provider="deepseek",
        message=f"DeepSeek response validation failed: {exc}",
        status_code=None,
    )
    error.provider_reason = str(exc)
    return error


class _DeepSeekLineStream(LegacyLineStream):
    def __init__(self, stream: HostedChatStream, *, private_request: bool) -> None:
        super().__init__(stream)
        self._private_request = private_request

    def __next__(self) -> str:
        try:
            return super().__next__()
        except StopIteration:
            raise
        except Exception as exc:
            if not self._private_request:
                if isinstance(exc, HostedChatProtocolError):
                    raise _protocol_error(exc) from None
                raise
        # Raise outside the handler so provider exceptions cannot survive as context.
        raise ChatProviderError(
            provider="deepseek", message="Native prefill stream failed."
        )


class DeepSeekResponse(dict):
    """Public legacy response dict with the normalized terminal turn attached."""

    def __init__(
        self, value: dict[str, Any], *, terminal_turn: HostedChatTurn
    ) -> None:
        super().__init__(value)
        self._terminal_turn = terminal_turn

    @property
    def terminal_turn(self) -> HostedChatTurn:
        return self._terminal_turn


def _deepseek_turn_response(turn: HostedChatTurn) -> DeepSeekResponse:
    message = turn.assistant_message
    if message is None:
        raise HostedChatProtocolError("DeepSeek response message is incomplete.")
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
    return DeepSeekResponse(response, terminal_turn=turn)


def _log_usage_metrics(model: str, usage: dict[str, Any]) -> None:
    log_histogram(
        "deepseek_api_input_tokens", usage.get("prompt_tokens", 0),
        labels={"model": model},
    )
    log_histogram(
        "deepseek_api_output_tokens", usage.get("completion_tokens", 0),
        labels={"model": model},
    )
    log_histogram(
        "deepseek_api_total_tokens", usage.get("total_tokens", 0),
        labels={"model": model},
    )
    from tldw_chatbook.Chat.session_usage import (
        session_usage,  # deferred: boot census (ADR-097)
    )

    session_usage().record_provider_payload(usage, provider="deepseek", model=model)


def _log_error_metrics(model: str, duration: float, exc: BaseException) -> None:
    status_code = getattr(exc, "status_code", None)
    error_type = "http_error" if status_code is not None else exc.__class__.__name__
    labels: dict[str, str] = {"model": model, "error_type": error_type}
    if status_code is not None:
        labels["status_code"] = str(status_code)
    log_counter("deepseek_api_error", labels=labels)
    log_histogram("deepseek_api_error_response_time", duration, labels=labels)


def _validate_private_request(
    payload: dict[str, Any],
    *,
    owner: object,
    base_url: str,
    model: str,
    effort: str | None,
) -> dict[str, Any]:
    from tldw_chatbook.Chat.reasoning_prefill import PrefillUnsupportedError
    from tldw_chatbook.LLM_Calls.reasoning_prefill import (
        build_native_prefill_payload,
        deepseek_prefill_target,
        deepseek_thinking_options,
    )
    from tldw_chatbook.Provider_Contract.provider_continuation import (
        ContinuationRestoreTarget,
        PreparedNativeRequest,
        validate_continuation_execution_target,
    )

    if (
        not isinstance(owner, PreparedNativeRequest)
        or owner.provider != "deepseek"
        or owner.model != model
    ):
        raise PrefillUnsupportedError("Native prefill requires its prepared owner.")
    messages = owner.thaw_messages()
    if payload["messages"] != messages:
        raise PrefillUnsupportedError("Native prefill prepared messages changed.")
    payload.update(deepseek_thinking_options(effort))
    if owner.reasoning_prefill is not None:
        if owner.reasoning_prefill_capability is None:
            raise PrefillUnsupportedError("Native prefill owner is incomplete.")
        target = deepseek_prefill_target(
            request_url=f"{base_url}/chat/completions",
            model=model,
            api_mode="chat_completions",
            effort=effort,
            tools_enabled=bool(payload.get("tools")),
            response_prefill=bool(owner.response_prefill),
        )
        wire = build_native_prefill_payload(
            {**payload, "messages": messages[:-1]},
            target=target,
            capability=owner.reasoning_prefill_capability,
            seed=owner.reasoning_prefill,
            response_prefill=owner.response_prefill,
        )
        if wire["messages"] != messages:
            raise PrefillUnsupportedError("Native prefill prepared messages changed.")
        return wire

    if not owner.continuation_groups:
        raise PrefillUnsupportedError("Native continuation owner is incomplete.")
    restore_target = ContinuationRestoreTarget(
        provider="deepseek",
        model=model,
        protocol="chat_completions",
        api_base_url=base_url,
    )
    try:
        for group in owner.continuation_groups:
            validate_continuation_execution_target(group.checkpoint, restore_target)
    except ValueError:
        raise PrefillUnsupportedError("Native continuation destination changed.") from None
    return payload


@_provider_recovery.unqualified
def chat_with_deepseek(
    input_data: list[dict[str, Any]],
    model: str | None = None,
    api_key: str | None = None,
    system_message: str | None = None,
    temp: float | None = None,
    streaming: bool | None = False,
    topp: float | None = None,  # top_p
    max_tokens: int | None = None,
    seed: int | None = None,
    stop: str | list[str] | None = None,
    logprobs: bool | None = None,
    top_logprobs: int | None = None,
    presence_penalty: float | None = None,
    frequency_penalty: float | None = None,
    response_format: dict[str, str] | None = None,
    n: int | None = None,
    user: str | None = None,
    tools: list[dict[str, Any]] | None = None,
    tool_choice: str | dict[str, Any] | None = None,
    logit_bias: dict[str, float] | None = None,
    custom_prompt_arg: str | None = None,
    api_base_url: str | None = None,
    reasoning_effort: str | None = None,
    api_mode: str | None = None,
    thinking_effort: str | None = None,
    native_prefill_request: object | None = None,
):
    del custom_prompt_arg
    start_time = time.time()
    private_request = native_prefill_request is not None
    cli_api_settings = get_runtime_config_snapshot().values.get("api_settings", {})
    deepseek_config = cli_api_settings.get("deepseek", {})
    final_api_key = api_key or resolve_provider_api_key(deepseek_config.get("api_key"))
    if not final_api_key:
        raise ChatConfigurationError(
            provider="deepseek", message="DeepSeek API Key required."
        )

    logger.debug("DeepSeek: API key provided.")
    current_model = model or deepseek_config.get("model", "deepseek-v4-flash")
    from tldw_chatbook.model_capabilities import (
        deepseek_model_supports_reasoning_effort,
    )

    mode = (
        api_mode
        if api_mode is not None
        else deepseek_config.get("api_mode", "chat_completions")
    )
    if not isinstance(mode, str) or mode.strip().lower() != "chat_completions":
        if private_request:
            from tldw_chatbook.Chat.reasoning_prefill import PrefillUnsupportedError

            raise PrefillUnsupportedError("Native prefill requires Chat Completions.")
        raise ChatConfigurationError(
            provider="deepseek",
            message="DeepSeek Responses is unsupported; select Chat Completions.",
        )
    # Omission preserves the provider default; Console passes its frozen selection.
    effort = reasoning_effort
    if not private_request and effort is not None and (
        not isinstance(effort, str)
        or effort not in {"none", "low", "high", "max"}
        or not deepseek_model_supports_reasoning_effort(current_model)
    ):
        raise ChatConfigurationError(
            provider="deepseek", message="Unsupported DeepSeek reasoning effort or model."
        )
    current_temp = (
        temp if temp is not None else float(deepseek_config.get("temperature", 0.1))
    )
    current_top_p = topp  # DeepSeek uses top_p
    current_streaming_cfg = deepseek_config.get("streaming", False)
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
        "deepseek_api_request",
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
        else _coerce_int(deepseek_config.get("max_tokens"))
    )

    api_messages = []
    if system_message:
        api_messages.append({"role": "system", "content": system_message})
    from tldw_chatbook.LLM_Calls.anthropic_thinking import (
        strip_anthropic_thinking_extras,
    )

    api_messages.extend(strip_anthropic_thinking_extras(input_data))

    data: dict[str, Any] = {
        "model": current_model,
        "messages": api_messages,
        "stream": current_streaming,
    }
    if not private_request and effort is not None:
        data["reasoning_effort"] = effort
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
    if logprobs is not None:
        data["logprobs"] = logprobs  # DeepSeek uses 'logprobs' (boolean)
    if top_logprobs is not None and data.get("logprobs"):
        data["top_logprobs"] = top_logprobs
    if presence_penalty is not None:
        data["presence_penalty"] = presence_penalty
    if frequency_penalty is not None:
        data["frequency_penalty"] = frequency_penalty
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
    if current_streaming:
        data["stream_options"] = {"include_usage": True}

    base_url = (
        api_base_url
        or deepseek_config.get("api_base_url")
        or builtin_provider_endpoint("deepseek", deepseek_config)
    )
    if private_request:
        base_url = normalize_hosted_chat_base_url(base_url, default=base_url)
        data = _validate_private_request(
            data,
            owner=native_prefill_request,
            base_url=base_url,
            model=current_model,
            effort=thinking_effort if thinking_effort is not None else effort,
        )
    if not private_request and not is_sensitive_llm_request():
        # task-2116: allowlisted summary only; see the OpenAI branch in
        # LLM_API_Calls for why a denylist isn't safe here.
        logger.debug(
            "DeepSeek Request Payload (safe fields only): "
            f"{safe_llm_request_payload_summary(data)}"
        )

    config = HostedHTTPTransportConfig(
        provider="deepseek",
        base_url=base_url,
        api_key=final_api_key,
        timeout=180.0 if current_streaming else 120.0,
        retries=0 if private_request else llm_retry_count(int(deepseek_config.get("api_retries", 3))),
        retry_delay=0.0 if private_request else float(deepseek_config.get("api_retry_delay", 1)),
        private_request=private_request,
    )
    try:
        result = hosted_chat_request(
            config=config,
            payload=data,
            streaming=current_streaming,
            finish_policy=_FINISH_POLICY,
            # DeepSeek emits this documented choice field even when disabled.
            # Keep the allowance provider-scoped for both bodies and SSE.
            allowed_choice_keys=frozenset({"logprobs"}),
            # DeepSeek also emits tool indices in whole-response bodies.
            allowed_tool_call_keys=frozenset({"index"}),
        )
    except Exception as exc:
        if private_request:
            private_failure = ChatProviderError(
                provider="deepseek",
                message="Native prefill request failed.",
                status_code=getattr(exc, "status_code", None),
            )
        elif isinstance(exc, HostedChatProtocolError):
            error = _protocol_error(exc)
            _log_error_metrics(current_model, time.time() - start_time, exc=error)
            raise error from None
        else:
            if isinstance(
                exc,
                (ChatAuthenticationError, ChatRateLimitError, ChatBadRequestError, ChatProviderError),
            ):
                _log_error_metrics(current_model, time.time() - start_time, exc=exc)
            raise
    else:
        private_failure = None
    if private_failure is not None:
        _log_error_metrics(current_model, time.time() - start_time, exc=private_failure)
        raise private_failure

    duration = time.time() - start_time
    log_histogram(
        "deepseek_api_response_time",
        duration,
        labels={"model": current_model, "streaming": str(current_streaming)},
    )
    log_counter(
        "deepseek_api_success",
        labels={"model": current_model, "streaming": str(current_streaming)},
    )

    if isinstance(result, HostedChatStream):
        return _DeepSeekLineStream(result, private_request=private_request)
    if result.usage is not None:
        _log_usage_metrics(current_model, result.usage)
    return _deepseek_turn_response(result)
