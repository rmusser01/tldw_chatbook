"""Exact, content-free native-prefill destination facts and reviewed evidence."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from tldw_chatbook.Chat.console_turn_context import ConsoleTurnConfigurationSnapshot

from tldw_chatbook.Chat.provider_endpoint_contract import resolve_provider_endpoint
from tldw_chatbook.Chat.reasoning_prefill import (
    PrefillCapability,
    PrefillSnapshot,
    PrefillTarget,
    PrefillUnsupportedError,
    PrefillValidationError,
    require_native_prefill,
)


def build_prefill_target(
    *,
    provider: str,
    api_mode: str,
    request_url: str,
    model: str,
    server_version: str | None,
    template_sha256: str | None,
    served_model_sha256: str | None,
    thinking_enabled: bool | None,
    tools_enabled: bool,
    response_prefill: bool,
) -> PrefillTarget:
    """Bind qualification to the validated final HTTP route, never a saved label."""
    endpoint = resolve_provider_endpoint(provider.lower(), request_url)
    if endpoint.errors or not api_mode or not model:
        raise PrefillValidationError("Reasoning prefill target is invalid.")
    identity = json.dumps(
        [endpoint.provider_key, api_mode, endpoint.normalized_input],
        ensure_ascii=True,
        separators=(",", ":"),
    )
    return PrefillTarget(
        provider=endpoint.provider_key,
        api_mode=api_mode,
        endpoint_key=hashlib.sha256(identity.encode("utf-8")).hexdigest(),
        model=model,
        thinking_enabled=thinking_enabled,
        tools_enabled=tools_enabled,
        response_prefill=response_prefill,
        server_version=server_version,
        template_sha256=template_sha256,
        served_model_sha256=served_model_sha256,
    )


def resolve_native_prefill(target: PrefillTarget) -> PrefillCapability:
    """Require exact reviewed deployment and execution facts before admission."""
    qualified_local = PrefillTarget(
        provider="llama_cpp",
        api_mode="chat_completions",
        endpoint_key="97fa2a6b702807efa458d2cec0a5d14d65047ea7675d21a72de2079cd5f6b23b",
        model="local-model",
        thinking_enabled=None,
        tools_enabled=target.tools_enabled,
        response_prefill=False,
        server_version="b10430-4c1a0af40",
        template_sha256="1d35a24a2a63cc600c0cab43628a6df4cd3318e959b03307cf5f9f7e29ecf783",
        served_model_sha256="561c1cee1846c2afe2a2addd40d3dbd654042ff3cbac52703db96c9771bc00b6",
    )
    if target == qualified_local:
        return PrefillCapability(
            target=target,
            status="supported",
            reason_code="exact_console_release_evidence",
            wire_format="llamacpp_reasoning",
            echo="full",
            echo_prefix_rule="strip_leading_ascii_whitespace",
            supports_tools=target.tools_enabled,
            supports_response_prefill=False,
            evidence_ref=(
                "backlog/docs/evidence/reasoning-prefill-2026-09-13/"
                + (
                    "console-release-tools.json"
                    if target.tools_enabled
                    else "console-release-no-tools.json"
                )
            ),
        )
    return PrefillCapability(
        target=target,
        status="unverified",
        reason_code="qualification_required",
        wire_format=None,
        echo=None,
        supports_tools=False,
        supports_response_prefill=False,
        evidence_ref=None,
    )


def prefill_target_from_endpoint(
    configuration: ConsoleTurnConfigurationSnapshot,
    *,
    provider: str,
    endpoint: str | None,
    model: str | None,
    api_mode: str = "chat_completions",
) -> PrefillTarget:
    """Project accepted configuration and an adapter destination into one key."""
    # Keep route selection identical to the existing candidate adapters.
    provider = provider.lower()
    endpoint = str(endpoint or "").rstrip("/")
    if provider in {"llama_cpp", "local_llamacpp", "vllm", "local_vllm"}:
        validated = resolve_provider_endpoint(provider, endpoint)
        request_url = validated.chat_url or ""
    elif api_mode == "chat_completions":
        request_url = (
            endpoint
            if endpoint.endswith("/chat/completions")
            else endpoint + "/chat/completions"
        )
    elif api_mode == "responses":
        request_url = (
            endpoint if endpoint.endswith("/responses") else endpoint + "/responses"
        )
    else:
        request_url = (
            endpoint if endpoint.endswith("/messages") else endpoint + "/messages"
        )
    selection = configuration.provider_selection
    thinking_effort = (
        selection.thinking_effort
        if selection.thinking_effort is not None
        else selection.reasoning_effort
    )
    if provider in {"llama_cpp", "local_llamacpp", "vllm", "local_vllm"}:
        from tldw_chatbook.Chat.console_provider_support import (
            build_local_thinking_payload_fields,
        )

        options = build_local_thinking_payload_fields(
            provider, selection.reasoning_effort, selection.thinking_budget_tokens
        )
        thinking_enabled = options.get("chat_template_kwargs", {}).get(
            "enable_thinking"
        )
    else:
        thinking_enabled = thinking_enabled_from_effort(thinking_effort)
    tools = configuration.tool_configuration
    return build_prefill_target(
        provider=provider,
        api_mode=api_mode,
        request_url=request_url,
        model=model or "",
        server_version=None,
        template_sha256=None,
        served_model_sha256=None,
        thinking_enabled=thinking_enabled,
        tools_enabled=bool(
            tools.get("agent_runtime_enabled")
            and tools.get("native_tool_calls_enabled")
        ),
        response_prefill=bool(
            configuration.session_settings
            and configuration.session_settings.pinned_prefill
        ),
    )


def thinking_enabled_from_effort(effort: str | None) -> bool | None:
    """Preserve provider defaults unless the accepted selection is explicit."""
    if effort is None:
        return None
    if effort in {"none", "off", "disabled"}:
        return False
    if effort in {"enabled", "on", "minimal", "low", "medium", "high", "xhigh", "max"}:
        return True
    raise PrefillUnsupportedError(
        "Native reasoning prefill thinking selection is invalid."
    )


def deepseek_thinking_options(effort: str | None) -> dict[str, object]:
    """Project the user's explicit thinking selection without inferring defaults."""
    enabled = thinking_enabled_from_effort(effort)
    if enabled is None:
        return {}
    options: dict[str, object] = {
        "thinking": {"type": "enabled" if enabled else "disabled"}
    }
    if enabled and effort not in {"enabled", "on"}:
        options["reasoning_effort"] = effort
    return options


def build_native_prefill_payload(
    payload: Mapping[str, object],
    *,
    target: PrefillTarget,
    capability: PrefillCapability,
    seed: PrefillSnapshot,
    response_prefill: str | None = None,
) -> dict[str, object]:
    """Return a detached native wire projection only for exact qualified facts."""
    require_native_prefill(target, capability)
    local = capability.wire_format == "llamacpp_reasoning"
    thinking = payload.get("thinking")
    if "thinking" in payload and (
        not isinstance(thinking, Mapping)
        or set(thinking) != {"type"}
        or thinking.get("type") not in {"enabled", "disabled"}
    ):
        raise PrefillUnsupportedError(
            "Native reasoning prefill thinking setting is invalid."
        )
    actual_thinking = (
        thinking.get("type") == "enabled"
        if isinstance(thinking, Mapping)
        and thinking.get("type") in {"enabled", "disabled"}
        else None
    )
    if local:
        template = payload.get("chat_template_kwargs", {})
        if not isinstance(template, Mapping):
            raise PrefillUnsupportedError(
                "Native reasoning prefill template settings are invalid."
            )
        actual_thinking = template.get("enable_thinking")
        if actual_thinking is not None and not isinstance(actual_thinking, bool):
            raise PrefillUnsupportedError(
                "Native reasoning prefill thinking setting is invalid."
            )
        if template.get("reasoning_effort") == "none":
            actual_thinking = False
        if not all(
            (target.server_version, target.template_sha256, target.served_model_sha256)
        ):
            raise PrefillUnsupportedError(
                "Native reasoning prefill requires current local identity."
            )
    if (
        (target.provider != "llama_cpp" if local else target.provider != "deepseek")
        or target.api_mode != "chat_completions"
        or capability.wire_format not in {"deepseek_prefix", "llamacpp_reasoning"}
        or actual_thinking != target.thinking_enabled
        or bool(payload.get("tools")) != target.tools_enabled
        or bool(response_prefill) != target.response_prefill
        or (payload.get("model") is not None and payload["model"] != target.model)
        or not isinstance(seed, PrefillSnapshot)
        or not seed.value.enabled
    ):
        raise PrefillUnsupportedError(
            "Native reasoning prefill wire facts do not match qualification."
        )
    messages = payload.get("messages")
    if not isinstance(messages, (list, tuple)) or any(
        not isinstance(row, Mapping) or row.get("prefix") is True for row in messages
    ):
        raise PrefillUnsupportedError("Native reasoning prefill messages are invalid.")
    result = _detached(payload)
    result["messages"].append(
        {
            "role": "assistant",
            "content": response_prefill or "",
            **({} if local else {"prefix": True}),
            "reasoning_content": seed.value.text,
        }
    )
    return result


def _detached(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {key: _detached(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_detached(item) for item in value]
    return value


def deepseek_prefill_target(
    *,
    request_url: str,
    model: str,
    api_mode: str | None,
    effort: str | None,
    tools_enabled: bool,
    response_prefill: bool,
) -> PrefillTarget:
    """Validate the explicit beta route and bind final DeepSeek execution facts."""
    from urllib.parse import urlsplit

    if urlsplit(request_url).path.rstrip("/") != "/beta/chat/completions":
        raise PrefillUnsupportedError(
            "Native DeepSeek prefill requires a qualified beta route."
        )
    return build_prefill_target(
        provider="deepseek",
        api_mode=api_mode or "chat_completions",
        request_url=request_url,
        model=model,
        server_version=None,
        template_sha256=None,
        served_model_sha256=None,
        thinking_enabled=thinking_enabled_from_effort(effort),
        tools_enabled=tools_enabled,
        response_prefill=response_prefill,
    )
