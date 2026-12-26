"""Wire payload and adapter keyword assembly for Console provider calls."""

from __future__ import annotations

from collections.abc import Mapping
from typing import TYPE_CHECKING, Any, cast

from tldw_chatbook.Metrics.metrics_logger import log_counter
from tldw_chatbook.Provider_Contract.provider_continuation import (
    ContinuationRestoreTarget,
    validate_continuation_restore,
)

from . import console_provider_gateway as gateway
from .console_prepared_request import PreparedProviderRequest, thaw_json
from .console_project_instructions import EPHEMERAL_ORIGIN_KEY
from .console_provider_endpoints import CONFIG_READING_LOCAL_EXECUTION_KEYS, scoped_adapter_base_url
from .console_provider_support import (
    CUSTOM_OPENAI_EXECUTION_KEYS,
    build_local_thinking_payload_fields,
)
from .local_reasoning import (
    ReasoningReplayPolicy,
    reasoning_template_kwargs,
    supports_local_reasoning,
)

if TYPE_CHECKING:
    from .console_provider_gateway import ConsoleProviderGateway


def chat_api_kwargs(
    resolution: gateway.ConsoleProviderResolution,
    messages: list[Mapping[str, Any]],
    tools: list | None = None,
) -> dict[str, Any]:
    # Extract the contiguous LEADING system rows into chat_api_call's
    # `system_message` parameter (PR #1112 Qodo finding 3): Anthropic and
    # Gemini adapters accept system content only via their dedicated
    # parameter and do not honor `role="system"` rows in the message
    # array, so a payload-only system prompt (and the task-1531 folded
    # greeting riding it) would never reach those providers. The
    # OpenAI-compatible adapters prepend `system_message` as a system row
    # themselves when the payload has none, so the extraction is
    # provider-neutral. Mid-array system rows never occur on this path
    # (`_provider_message_payloads` emits user/assistant only).
    #
    # The join deliberately normalizes: each row is `.strip()`ed and the
    # rows are joined with "\n\n". The result is therefore NOT byte-verbatim
    # with respect to the source rows -- but it IS a pure function of them,
    # so the same rows always produce the same bytes. That determinism is
    # what Anthropic prefix caching needs (a stable system block across
    # consecutive turns); see the cache-stability test in
    # Tests/Chat/test_console_provider_gateway.py.
    payload = list(messages)
    system_parts: list[str] = []
    while payload and payload[0].get("role") == "system":
        content = str(payload[0].get("content") or "").strip()
        if content:
            system_parts.append(content)
        payload = payload[1:]
    kwargs = {
        "api_endpoint": resolution.execution_key,
        "system_message": "\n\n".join(system_parts) or None,
        "messages_payload": payload,
        "api_key": resolution.api_key,
        "model": resolution.model,
        "streaming": resolution.streaming,
        "temp": resolution.temperature,
        "topp": resolution.top_p,
        "maxp": resolution.top_p,
        "topk": resolution.top_k,
        "minp": resolution.min_p,
        "max_tokens": resolution.max_tokens,
        "seed": resolution.seed,
        "presence_penalty": resolution.presence_penalty,
        "frequency_penalty": resolution.frequency_penalty,
        "reasoning_effort": resolution.reasoning_effort,
        "reasoning_summary": resolution.reasoning_summary,
        "verbosity": resolution.verbosity,
        "thinking_effort": resolution.thinking_effort,
        "thinking_budget_tokens": resolution.thinking_budget_tokens,
        "tools": tools,
        # None for every non-Anthropic resolution, so the strip below
        # removes the key entirely and other providers' kwargs are byte
        # for byte what they were before prompt caching existed.
        "prompt_caching": resolution.prompt_caching,
    }
    if resolution.execution_key in {"qwencloud", "deepseek"}:
        kwargs["api_mode"] = resolution.api_mode
        kwargs["api_base_url"] = gateway._adapter_api_base_url(resolution)
    elif resolution.execution_key in (
        gateway._ENGINE_EXECUTION_KEYS - CUSTOM_OPENAI_EXECUTION_KEYS
    ):
        # Engine-driven presets outside the custom family (ADR-179,
        # Qodo finding 2): pin the resolved endpoint on the plain-message
        # path too; the custom family keeps its branch below.
        kwargs["api_base_url"] = gateway._adapter_api_base_url(resolution)
    elif (
        resolution.execution_key
        in {
            "anthropic",
            "mistral",
            "mistralai",
        }
        | CUSTOM_OPENAI_EXECUTION_KEYS
        | CONFIG_READING_LOCAL_EXECUTION_KEYS
    ):
        # These adapters otherwise consult process-global config after
        # Console has resolved a provider-scoped endpoint and credential.
        # Pinning the resolved base keeps that pair intact, including the
        # custom aliases and distinct mistral config owners.
        kwargs["api_base_url"] = gateway._adapter_api_base_url(resolution)
        if resolution.execution_key in gateway._CUSTOM_CREDENTIAL_DECISION_PROVIDERS:
            kwargs["api_key_resolved"] = True
    elif gateway._meaningful_adapter_base_url(resolution) is not None:
        # TASK-2117: mirror the prepared-path conditional pin here so the
        # three kwargs builders agree for these providers (the auxiliary
        # path already pins unconditionally).
        kwargs["api_base_url"] = gateway._meaningful_adapter_base_url(resolution)
    return {key: value for key, value in kwargs.items() if value is not None}


def chat_api_kwargs_from_prepared(
    resolution: gateway.ConsoleProviderResolution,
    request: PreparedProviderRequest | None,
    *,
    gateway_instance: ConsoleProviderGateway | None = None,
) -> dict[str, Any]:
    """Build adapter kwargs without re-serializing the prepared payload."""

    if request is None:
        raise TypeError("Prepared provider request is required.")

    kwargs = {
        "api_endpoint": resolution.execution_key,
        "system_message": request.system_message,
        "messages_payload": [thaw_json(item) for item in request.messages_payload],
        "api_key": resolution.api_key,
        "model": resolution.model,
        "streaming": resolution.streaming,
        "temp": resolution.temperature,
        "topp": resolution.top_p,
        "maxp": resolution.top_p,
        "topk": resolution.top_k,
        "minp": resolution.min_p,
        "max_tokens": resolution.max_tokens,
        "seed": resolution.seed,
        "presence_penalty": resolution.presence_penalty,
        "frequency_penalty": resolution.frequency_penalty,
        "reasoning_effort": resolution.reasoning_effort,
        "reasoning_summary": resolution.reasoning_summary,
        "verbosity": resolution.verbosity,
        "thinking_effort": resolution.thinking_effort,
        "thinking_budget_tokens": resolution.thinking_budget_tokens,
        "tools": thaw_json(request.tools) if request.tools else None,
        "response_format": (
            thaw_json(request.response_format)
            if request.response_format is not None
            else None
        ),
        "prompt_caching": resolution.prompt_caching,
    }
    if request.semantic.clean_history_message_index is not None:
        if (
            resolution.execution_key == "anthropic"
            and request.cache_boundary is not None
        ):
            kwargs["console_cache_boundary"] = request.cache_boundary
        else:
            log_counter(
                "console_clean_history_cache_unavailable",
                labels={"reason": "adapter_capability_or_mapping"},
            )
    if request.reasoning_prefill is not None:
        from .reasoning_prefill import PrefillUnsupportedError

        if gateway_instance is None:
            raise PrefillUnsupportedError(
                "Native prefill requires a live provider gateway."
            )
        capability = request.reasoning_prefill_capability
        current_target = gateway_instance._native_prefill_target(
            resolution,
            tools_enabled=bool(request.tools),
            response_prefill=bool(request.response_prefill),
        )
        if capability is None or capability.target != current_target:
            raise PrefillUnsupportedError("Native prefill destination changed.")
        kwargs["native_prefill_request"] = request
        kwargs["api_base_url"] = resolution.base_url
        kwargs["api_mode"] = resolution.api_mode or "chat_completions"
    elif resolution.provider == "deepseek" and request.continuation_groups:
        target = ContinuationRestoreTarget(
            provider=resolution.provider,
            model=resolution.model,
            protocol=resolution.api_mode or "chat_completions",
            api_base_url=resolution.base_url,
            selected_provider=resolution.selected_provider or resolution.provider,
        )
        for group in request.continuation_groups:
            validate_continuation_restore(group.checkpoint, target)
        kwargs["native_prefill_request"] = request
        kwargs["api_base_url"] = resolution.base_url
        kwargs["api_mode"] = resolution.api_mode or "chat_completions"
    local = supports_local_reasoning(
        resolution.execution_key or resolution.provider, resolution.model or ""
    )
    template_options = reasoning_template_kwargs(
        resolution.execution_key or resolution.provider, resolution.reasoning_replay
    )
    if template_options:
        kwargs["chat_template_kwargs"] = template_options
    if local:
        kwargs["api_base_url"] = gateway._adapter_api_base_url(resolution)
        kwargs["api_key_resolved"] = True
    elif resolution.execution_key in {"qwencloud", "deepseek"}:
        kwargs["api_mode"] = kwargs.get("api_mode") or resolution.api_mode
        kwargs["api_base_url"] = gateway._adapter_api_base_url(resolution)
    elif resolution.execution_key in (
        gateway._ENGINE_EXECUTION_KEYS - CUSTOM_OPENAI_EXECUTION_KEYS
    ):
        # Engine-driven presets outside the custom family (ADR-179, Qodo
        # finding 2): pin the resolved endpoint so the engine's
        # record/settings defaults never shadow a session-selected or
        # alias-configured URL. The custom family keeps its own branch
        # below (it also pins the gateway credential decision).
        kwargs["api_base_url"] = gateway._adapter_api_base_url(resolution)
    elif resolution.execution_key in {"moonshot", "zai"}:
        kwargs["api_base_url"] = gateway._adapter_api_base_url(resolution)
        kwargs["request_timeout"] = resolution.request_timeout
        kwargs["request_retries"] = resolution.request_retries
        kwargs["request_retry_delay"] = resolution.request_retry_delay
        if request.continuation_groups:
            kwargs["provider_continuations"] = [
                group.checkpoint for group in request.continuation_groups
            ]
    elif (
        resolution.execution_key
        in {
            "anthropic",
            "mistral",
            "mistralai",
            "vllm",
            "local_vllm",
        }
        | CUSTOM_OPENAI_EXECUTION_KEYS
        | CONFIG_READING_LOCAL_EXECUTION_KEYS
    ):
        kwargs["api_base_url"] = gateway._adapter_api_base_url(resolution)
        if resolution.execution_key in gateway._CUSTOM_CREDENTIAL_DECISION_PROVIDERS:
            kwargs["api_key_resolved"] = True
    elif resolution.execution_key == "openai" and request.response_format is not None:
        # Evaluator-only structured-output requests pin the endpoint that
        # was resolved and capability-checked. Ordinary Console sends have
        # no response_format and retain their existing adapter behavior.
        kwargs["api_base_url"] = gateway._adapter_api_base_url(resolution)
    elif gateway._meaningful_adapter_base_url(resolution) is not None:
        # TASK-2117: the remaining first-party cloud adapters get the
        # resolved endpoint pinned whenever it carries a configured or
        # session-selected URL (unconditional forwarding would shadow the
        # adapters' own fallbacks in the default case -- see helper).
        kwargs["api_base_url"] = gateway._meaningful_adapter_base_url(resolution)
    if scoped_base := scoped_adapter_base_url(resolution.execution_key, resolution.base_url):
        kwargs["api_base_url"] = scoped_base
    if (
        resolution.execution_key in gateway._ENGINE_EXECUTION_KEYS
        and request.continuation_groups
    ):
        # Engine-driven presets (ADR-179, Qodo finding 3): continuation
        # checkpoints ride to the handler for every engine key (the
        # custom-hosted branch above cannot carry them on its own), so a
        # restored round-trip reaches the engine's continuation seam.
        kwargs["provider_continuations"] = [
            group.checkpoint for group in request.continuation_groups
        ]
    return {key: value for key, value in kwargs.items() if value is not None}


def auxiliary_chat_api_kwargs(
    request: gateway.AuxiliaryCompletionRequest,
    resolution: gateway.ConsoleProviderResolution,
) -> dict[str, Any]:
    """Build the isolated, tool-free kwargs for one auxiliary adapter."""

    payload = cast(
        list[dict[str, Any]], gateway._thaw_auxiliary_value(request.messages)
    )
    system_parts: list[str] = []
    while payload and payload[0].get("role") == "system":
        content = cast(str, payload.pop(0).get("content"))
        if content:
            system_parts.append(content)
    kwargs: dict[str, Any] = {
        "api_endpoint": resolution.execution_key,
        "api_base_url": gateway._adapter_api_base_url(resolution),
        "system_message": "\n\n".join(system_parts) or None,
        "messages_payload": payload,
        "api_key": resolution.api_key,
        "model": resolution.model,
        "streaming": False,
        "temp": resolution.temperature,
        "topp": resolution.top_p,
        "maxp": resolution.top_p,
        "topk": resolution.top_k,
        "minp": resolution.min_p,
        "max_tokens": request.max_output_tokens,
        "seed": resolution.seed,
        "presence_penalty": resolution.presence_penalty,
        "frequency_penalty": resolution.frequency_penalty,
        "reasoning_effort": resolution.reasoning_effort,
        "reasoning_summary": resolution.reasoning_summary,
        "verbosity": resolution.verbosity,
        "thinking_effort": resolution.thinking_effort,
        "thinking_budget_tokens": resolution.thinking_budget_tokens,
        "response_format": (
            gateway._thaw_auxiliary_value(request.response_format)
            if request.response_format is not None
            else None
        ),
        "request_timeout": resolution.request_timeout,
        "request_retries": resolution.request_retries,
        "request_retry_delay": resolution.request_retry_delay,
    }
    if resolution.execution_key in {"qwencloud", "deepseek"}:
        kwargs["api_mode"] = resolution.api_mode
        kwargs["api_base_url"] = gateway._adapter_api_base_url(resolution)
    elif resolution.execution_key in (
        gateway._CUSTOM_CREDENTIAL_DECISION_PROVIDERS | {"strata", "polystrata"}
    ):
        kwargs["api_key_resolved"] = True
    return {key: value for key, value in kwargs.items() if value is not None}


def build_llamacpp_chat_payload(
    *,
    native_prefill_request: PreparedProviderRequest | None = None,
    model: str,
    messages: list[Mapping[str, Any]],
    stream: bool,
    temperature: float | None = None,
    top_p: float | None = None,
    min_p: float | None = None,
    top_k: int | None = None,
    max_tokens: int | None = None,
    seed: int | None = None,
    presence_penalty: float | None = None,
    frequency_penalty: float | None = None,
    reasoning_effort: str | None = None,
    thinking_budget_tokens: int | None = None,
    reasoning_replay: ReasoningReplayPolicy | None = None,
) -> dict[str, Any]:
    """Build the OpenAI-compatible llama.cpp chat completion payload.

    Args:
        native_prefill_request: Immutable native owner whose projected last row
            is verified and retained without the legacy answer-prefill toggle.
        model: Model identifier to send to llama.cpp.
        messages: OpenAI-compatible chat messages.
        stream: Whether llama.cpp should stream chunks.
        temperature: Optional sampling temperature.
        top_p: Optional nucleus sampling value.
        min_p: Optional min-p sampling value.
        top_k: Optional top-k sampling value.
        max_tokens: Optional response token limit.
        seed: Optional deterministic generation seed.
        presence_penalty: Optional presence penalty value.
        frequency_penalty: Optional frequency penalty value.
        reasoning_effort: Optional thinking level forwarded as llama.cpp
            ``chat_template_kwargs.reasoning_effort`` (``none`` additionally
            sets ``enable_thinking`` false).
        thinking_budget_tokens: Optional thinking token budget sent as the
            top-level ``reasoning_budget_tokens`` field.

    Returns:
        Request payload for the llama.cpp chat completions endpoint.

    A trailing ``assistant`` message in ``messages`` is a response prefill:
    the Console's response-prefill send path (a one-shot ``/prefill`` or a
    pinned prefill applied to submit/retry/regenerate) appends the pending
    prefill text as the last message so llama.cpp continues generating from
    it. This is distinct from "continue from here", which never sends a
    trailing-assistant message -- it instead appends a synthetic user
    instruction asking the model to continue its prior reply. llama.cpp
    rejects prefilled requests when the chat template's thinking mode is
    enabled (``Assistant response prefill is incompatible with
    enable_thinking``), and forcing the response's opening text is
    incoherent with a thinking-first template regardless. Prefilled
    requests therefore disable thinking mode via ``chat_template_kwargs``,
    which templates that lack the kwarg -- and older servers that drop
    unknown fields -- simply ignore. When both a prefill and explicit
    thinking controls are present the precedence is
    ``prefill > none > effort``: the prefill's ``enable_thinking: False``
    always wins over the requested effort level, and an effort of ``none``
    itself disables thinking.
    """
    from .reasoning_prefill import PrefillUnsupportedError
    from tldw_chatbook.LLM_Calls.reasoning_prefill import build_native_prefill_payload

    payload: dict[str, Any] = {
        "model": model,
        "messages": [
            {
                key: value
                for key, value in message.items()
                if key != EPHEMERAL_ORIGIN_KEY
            }
            for message in messages
        ],
        "stream": stream,
    }
    if temperature is not None:
        payload["temperature"] = temperature
    if top_p is not None:
        payload["top_p"] = top_p
    if min_p is not None:
        payload["min_p"] = min_p
    if top_k is not None:
        payload["top_k"] = top_k
    if max_tokens is not None:
        payload["max_tokens"] = max_tokens
    if seed is not None:
        payload["seed"] = seed
    if presence_penalty is not None:
        payload["presence_penalty"] = presence_penalty
    if frequency_penalty is not None:
        payload["frequency_penalty"] = frequency_penalty
    payload.update(
        build_local_thinking_payload_fields(
            "llama_cpp", reasoning_effort, thinking_budget_tokens
        )
    )
    # A protected v4 history can accompany an ordinary answer prefix.
    # Only a reasoning seed on this turn requires thinking to stay enabled.
    if (
        (
            native_prefill_request is None
            or native_prefill_request.reasoning_prefill is None
        )
        and messages
        and messages[-1].get("role") == "assistant"
    ):
        template_kwargs = dict(payload.get("chat_template_kwargs") or {})
        template_kwargs["enable_thinking"] = False
        payload["chat_template_kwargs"] = template_kwargs
    template_options = reasoning_template_kwargs("llama_cpp", reasoning_replay)
    if template_options:
        payload["chat_template_kwargs"] = {
            **payload.get("chat_template_kwargs", {}),
            **template_options,
        }
    if native_prefill_request is not None:
        owner = native_prefill_request
        if payload["messages"] != [thaw_json(row) for row in owner.messages] or (
            owner.reasoning_prefill is None
            and not any(
                group.checkpoint.schema_version == 4
                for group in owner.continuation_groups
            )
        ):
            raise PrefillUnsupportedError(
                "Native local prefill owner does not match messages."
            )
        if owner.tools:
            payload["tools"] = thaw_json(owner.tools)
        if owner.reasoning_prefill is not None:
            if owner.reasoning_prefill_capability is None:
                raise PrefillUnsupportedError("Native local capability is unavailable.")
            payload["messages"] = payload["messages"][:-1]
            payload = build_native_prefill_payload(
                payload,
                target=owner.reasoning_prefill_capability.target,
                capability=owner.reasoning_prefill_capability,
                seed=owner.reasoning_prefill,
                response_prefill=owner.response_prefill,
            )
    return payload
