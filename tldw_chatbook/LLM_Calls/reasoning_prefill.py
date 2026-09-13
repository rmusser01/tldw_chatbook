"""Exact, content-free native-prefill destination facts. No targets are qualified."""

from __future__ import annotations

import hashlib
import json
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from tldw_chatbook.Chat.console_turn_context import ConsoleTurnConfigurationSnapshot

from tldw_chatbook.Chat.provider_endpoint_contract import resolve_provider_endpoint
from tldw_chatbook.Chat.reasoning_prefill import (
    PrefillCapability,
    PrefillTarget,
    PrefillValidationError,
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
    """Keep execution closed until exact application-owned evidence is present."""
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
    thinking_effort = selection.thinking_effort or selection.reasoning_effort
    thinking_enabled = False if thinking_effort in {"none", "off", "disabled"} else None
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
