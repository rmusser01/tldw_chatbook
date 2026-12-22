"""Provider reasoning metadata, native admission, and generated output projection."""

from __future__ import annotations

import asyncio
import hashlib
from collections.abc import Mapping, Sequence
from dataclasses import replace
from typing import TYPE_CHECKING, Any

from tldw_chatbook.Provider_Contract.provider_continuation import (
    ContinuationConflictError,
    ContinuationOwnerGroup,
    ContinuationRestoreTarget,
    NativeContinuationTarget,
    ProviderContinuationCheckpoint,
    build_native_tool_continuation,
    continuation_round_messages,
    project_provider_continuation,
    validate_continuation_restore,
)
from tldw_chatbook.Provider_Contract.provider_endpoint_contract import (
    normalize_provider_key_for_contract,
    resolve_provider_endpoint,
)
from tldw_chatbook.Provider_Contract.thinking_blocks import THINKING_ENVELOPE_VERSION

from . import console_provider_gateway as gateway
from .console_provider_support import build_local_thinking_payload_fields
from .local_reasoning import (
    reasoning_mode_setting,
    reasoning_override_key,
    resolve_reasoning_policy,
    supports_local_reasoning,
)

if TYPE_CHECKING:
    from .console_prepared_request import PreparedProviderRequest
    from .console_provider_gateway import ConsoleProviderGateway
    from .console_turn_context import ConsoleTurnConfigurationSnapshot
    from .reasoning_prefill import PrefillTarget


def expand_provider_continuation(
    checkpoint: ProviderContinuationCheckpoint,
) -> list[dict[str, Any]]:
    """Project validated recovery state after the host's explicit Resume gate."""
    if checkpoint.native_target is not None or checkpoint.provider == "deepseek":
        return continuation_round_messages(checkpoint.rounds, require_results=False)
    return project_provider_continuation(checkpoint)


def prefill_target_from_endpoint(
    configuration: ConsoleTurnConfigurationSnapshot,
    *,
    provider: str,
    endpoint: str | None,
    model: str | None,
    api_mode: str = "chat_completions",
) -> PrefillTarget:
    """Project accepted configuration and an adapter destination into one key."""
    from tldw_chatbook.LLM_Calls.reasoning_prefill import (
        build_prefill_target,
        thinking_enabled_from_effort,
    )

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


def _prefill_destination(
    configuration: ConsoleTurnConfigurationSnapshot,
    app_config: Mapping[str, Any],
    resolution: gateway.ConsoleProviderResolution | None,
) -> tuple[str, str | None, str | None, str]:
    selection = configuration.provider_selection
    entry = gateway.entry_for(app_config, selection.provider)
    provider = (
        gateway.family_execution_key(entry.family)
        if entry is not None
        else normalize_provider_key_for_contract(selection.provider.lower())
    )
    settings = (
        gateway.custom_endpoint_provider_settings(app_config, selection.provider) or {}
        if entry is not None
        else gateway.console_provider_settings(app_config, provider, strict=True)
    )
    endpoint = gateway.effective_provider_endpoint(
        provider,
        entry.base_url if entry is not None else selection.base_url,
        settings,
    )
    model = (
        configuration.effective_model
        or settings.get("model")
        or settings.get("api_model")
    )
    api_mode = settings.get("api_mode") or "chat_completions"
    if resolution is not None:
        provider = getattr(resolution, "execution_key", None) or resolution.provider
        endpoint = resolution.base_url
        model = resolution.model
        api_mode = getattr(resolution, "api_mode", None) or api_mode
    return provider, endpoint, model, api_mode


def _native_tools_enabled(
    console: Mapping[str, Any], key: str, advertised: bool
) -> bool:
    """Apply the exact endpoint override used when forming the agent policy."""
    overrides = console.get("reasoning_native_tool_overrides", {})
    return advertised or (isinstance(overrides, Mapping) and overrides.get(key) is True)


def native_prefill_tools_supported(
    self: ConsoleProviderGateway,
    configuration: ConsoleTurnConfigurationSnapshot,
    resolution: gateway.ConsoleProviderResolution | None,
) -> bool:
    """Check the live tool observation and the frozen agent protocol if resolved."""
    app_config = self._config_provider() or {}
    provider, endpoint, model, _ = _prefill_destination(
        configuration, app_config, resolution
    )
    key = reasoning_override_key(provider, endpoint or "", model or "")
    cached = self._reasoning_metadata_cache.get(key)
    advertised = bool(cached and gateway.monotonic() < cached[0] and cached[2])
    console = app_config.get("console", {})
    if not _native_tools_enabled(
        console if isinstance(console, Mapping) else {}, key, advertised
    ):
        return False
    if resolution is None:
        return True
    from tldw_chatbook.Agents.native_tools import provider_supports_native_tools

    return provider_supports_native_tools(
        provider, reasoning_replay=resolution.reasoning_replay
    )


def reasoning_prefill_target(
    self: ConsoleProviderGateway,
    configuration: ConsoleTurnConfigurationSnapshot,
    *,
    resolution: gateway.ConsoleProviderResolution | None = None,
) -> PrefillTarget:
    """Project endpoint facts once; asynchronous readiness revalidates them."""
    selection = configuration.provider_selection
    app_config = self._config_provider() or {}
    provider, endpoint, model, api_mode = _prefill_destination(
        configuration, app_config, resolution
    )
    target = prefill_target_from_endpoint(
        configuration,
        provider=provider,
        endpoint=endpoint,
        model=model,
        api_mode=api_mode,
    )
    if normalize_provider_key_for_contract(provider) == "llama_cpp":
        local_resolution = resolution or gateway.ConsoleProviderResolution(
            provider=provider,
            execution_key=provider,
            base_url=endpoint or "",
            model=model,
            ready=True,
            reasoning_effort=selection.reasoning_effort,
        )
        return self._local_prefill_target(
            local_resolution,
            tools_enabled=target.tools_enabled,
            response_prefill=target.response_prefill,
        )
    return target


def local_prefill_target(
    self: ConsoleProviderGateway,
    resolution: gateway.ConsoleProviderResolution,
    *,
    tools_enabled: bool = False,
    response_prefill: bool = False,
) -> PrefillTarget:
    """Project only unexpired server observations, never user/history overrides."""
    from tldw_chatbook.LLM_Calls.reasoning_prefill import build_prefill_target

    provider = normalize_provider_key_for_contract(
        resolution.execution_key or resolution.provider
    )
    key = reasoning_override_key(provider, resolution.base_url, resolution.model or "")
    cached = self._native_metadata_cache.get(key)
    facts = (
        cached[1:] if cached and gateway.monotonic() < cached[0] else (None, None, None)
    )
    options = build_local_thinking_payload_fields(
        provider, resolution.reasoning_effort, resolution.thinking_budget_tokens
    )
    return build_prefill_target(
        provider=provider,
        api_mode=resolution.api_mode or "chat_completions",
        request_url=f"{gateway.normalize_llamacpp_base_url(resolution.base_url).rstrip('/')}/v1/chat/completions",
        model=resolution.model or "",
        server_version=facts[0],
        template_sha256=facts[1],
        served_model_sha256=facts[2],
        thinking_enabled=options.get("chat_template_kwargs", {}).get("enable_thinking"),
        tools_enabled=tools_enabled,
        response_prefill=response_prefill,
    )


async def refresh_native_continuation_identity(
    self: ConsoleProviderGateway, resolution: gateway.ConsoleProviderResolution
) -> None:
    """Renew an expired observation without changing frozen call settings."""
    provider = normalize_provider_key_for_contract(
        resolution.execution_key or resolution.provider
    )
    if provider != "llama_cpp" or self._local_prefill_target(resolution).server_version:
        return
    key = reasoning_override_key(provider, resolution.base_url, resolution.model or "")
    task = self._schedule_reasoning_metadata_refresh(resolution, key)
    if task.get_loop() is asyncio.get_running_loop():
        await asyncio.shield(task)
    elif task.get_loop().is_running():
        # A provider call can live on a different loop from readiness.
        # Await the same bounded probe without moving its HTTP client.
        async def wait_for_observation() -> None:
            await asyncio.shield(task)

        waiter = wait_for_observation()
        try:
            result = asyncio.run_coroutine_threadsafe(waiter, task.get_loop())
        except RuntimeError:
            waiter.close()
            return
        try:
            await asyncio.wait_for(asyncio.wrap_future(result), timeout=2)
        except (TimeoutError, RuntimeError):
            return


def continuation_restore_target(
    self: ConsoleProviderGateway, resolution: gateway.ConsoleProviderResolution
) -> ContinuationRestoreTarget:
    """Resolve current continuation identity through the normal metadata owner."""
    provider = resolution.execution_key or resolution.provider
    native = None
    if normalize_provider_key_for_contract(provider) == "llama_cpp":
        current = self._local_prefill_target(resolution)
        native = NativeContinuationTarget(
            **{
                key: getattr(current, key)
                for key in (
                    "endpoint_key",
                    "server_version",
                    "template_sha256",
                    "served_model_sha256",
                )
            }
        )
    return ContinuationRestoreTarget(
        provider=provider,
        model=resolution.model or "",
        protocol=gateway._thinking_protocol(resolution),
        api_base_url=resolution.base_url,
        selected_provider=resolution.selected_provider or resolution.provider,
        native_target=native,
    )


def validate_local_native_owner(
    self: ConsoleProviderGateway,
    owner: PreparedProviderRequest | None,
    *,
    provider: str,
    base_url: str,
    model: str,
    protocol: str,
    reasoning_effort: str | None,
) -> None:
    """Recheck current metadata at the final local adapter admission boundary."""
    from .reasoning_prefill import PrefillUnsupportedError

    if owner is None:
        return
    current = self._local_prefill_target(
        gateway.ConsoleProviderResolution(
            provider=provider,
            base_url=base_url,
            model=model,
            ready=True,
            api_mode=protocol,
            reasoning_effort=reasoning_effort,
        ),
        tools_enabled=bool(owner.tools),
        response_prefill=bool(owner.response_prefill),
    )
    if owner.reasoning_prefill is not None and (
        owner.reasoning_prefill_capability is None
        or current != owner.reasoning_prefill_capability.target
    ):
        raise PrefillUnsupportedError("Native local prefill destination changed.")
    self._validate_local_continuations(owner.continuation_groups, current, base_url)


def validate_local_continuations(
    groups: Sequence[ContinuationOwnerGroup], current: PrefillTarget, base_url: str
) -> None:
    for group in groups:
        if group.checkpoint.native_target is None:
            continue
        native_target = NativeContinuationTarget(
            **{
                key: getattr(current, key)
                for key in (
                    "endpoint_key",
                    "server_version",
                    "template_sha256",
                    "served_model_sha256",
                )
            }
        )
        validate_continuation_restore(
            group.checkpoint,
            ContinuationRestoreTarget(
                provider=current.provider,
                model=current.model,
                protocol=current.api_mode,
                api_base_url=base_url,
                native_target=native_target,
            ),
        )


def native_prefill_target(
    self: ConsoleProviderGateway,
    resolution: gateway.ConsoleProviderResolution,
    *,
    tools_enabled: bool = False,
    response_prefill: bool = False,
) -> PrefillTarget:
    """Resolve exact candidate facts through the existing adapter route."""
    from .reasoning_prefill import PrefillUnsupportedError
    from tldw_chatbook.LLM_Calls.reasoning_prefill import deepseek_prefill_target

    provider = normalize_provider_key_for_contract(
        resolution.execution_key or resolution.provider
    )
    if provider == "llama_cpp":
        return self._local_prefill_target(
            resolution,
            tools_enabled=tools_enabled,
            response_prefill=response_prefill,
        )
    if provider != "deepseek":
        raise PrefillUnsupportedError(
            "Native reasoning prefill transport is not qualified."
        )
    return deepseek_prefill_target(
        request_url=resolution.base_url.rstrip("/") + "/chat/completions",
        model=resolution.model or "",
        api_mode=resolution.api_mode,
        effort=resolution.thinking_effort
        if resolution.thinking_effort is not None
        else resolution.reasoning_effort,
        tools_enabled=tools_enabled,
        response_prefill=response_prefill,
    )


async def resolve_reasoning_history(
    self: ConsoleProviderGateway,
    resolution: gateway.ConsoleProviderResolution,
    app_config: Mapping[str, object],
) -> gateway.ConsoleProviderResolution:
    """Read bounded optional template metadata; failure never blocks chat."""
    if not supports_local_reasoning(resolution.provider, resolution.model or ""):
        return resolution
    console = app_config.get("console", {})
    console = console if isinstance(console, Mapping) else {}
    mode = reasoning_mode_setting(
        console,
        provider=resolution.provider,
        endpoint=resolution.base_url,
        model=resolution.model or "",
    )
    key = reasoning_override_key(
        resolution.provider, resolution.base_url, resolution.model or ""
    )
    cached = self._reasoning_metadata_cache.get(key)
    now = gateway.monotonic()
    template, native_tools = cached[1:] if cached else (None, False)
    if resolution.ready and (cached is None or now >= cached[0]):
        # task-33081: template metadata is best-effort input to the
        # reasoning policy -- a slow /props or /tokenizer_info must never
        # block the send. Serve the last known facts (defaults on a cold
        # cache, exactly what a failed fetch already produced) and
        # refresh in the background; the next send picks up the facts.
        self._schedule_reasoning_metadata_refresh(resolution, key)
    native_tools = _native_tools_enabled(console, key, native_tools)
    policy = resolve_reasoning_policy(
        mode, template=template, native_tools=native_tools
    )
    self.reasoning_policies[key] = policy
    while len(self.reasoning_policies) > gateway.REASONING_METADATA_CACHE_SIZE:
        self.reasoning_policies.pop(next(iter(self.reasoning_policies)))
    return replace(
        resolution,
        reasoning_replay=policy,
        local_structured_thinking="kimi" not in (resolution.model or "").lower(),
        **(
            {
                "thinking_stream_disposition": "displayable",
                "thinking_round_trip_version": THINKING_ENVELOPE_VERSION,
            }
            if policy.verified
            and resolution.reasoning_effort != "none"
            and "kimi" not in (resolution.model or "").lower()
            else {}
        ),
    )


async def refresh_reasoning_metadata(
    self: ConsoleProviderGateway,
    resolution: gateway.ConsoleProviderResolution,
    key: str,
) -> None:
    from .console_context_window import read_local_reasoning_metadata
    from .local_reasoning import _LOCAL_FAMILIES

    family = _LOCAL_FAMILIES.get(resolution.provider.lower())
    # Ollama exposes Go templates; until reviewed, use its server default.
    route = {
        "llama_cpp": "/props",
        "vllm": "/tokenizer_info",
        "strata": "/props",
        "polystrata": "/props",
    }.get(family)
    if not route:
        return
    base = resolution.base_url.rstrip("/").removesuffix("/chat/completions")
    base = base.removesuffix("/v1")
    cached = self._reasoning_metadata_cache.get(key)
    template, native_tools = cached[1:] if cached else (None, False)

    def observe_identity(build, template, model_path):
        self._native_metadata_cache.pop(key, None)
        if all(
            isinstance(value, str) and value.strip()
            for value in (build, template, model_path)
        ):
            self._native_metadata_cache[key] = (
                gateway.monotonic() + gateway.REASONING_METADATA_TTL_SECONDS,
                build,
                hashlib.sha256(template.encode()).hexdigest(),
                hashlib.sha256(model_path.encode()).hexdigest(),
            )
            while (
                len(self._native_metadata_cache) > gateway.REASONING_METADATA_CACHE_SIZE
            ):
                self._native_metadata_cache.pop(next(iter(self._native_metadata_cache)))

    try:
        template, tools_supported = await read_local_reasoning_metadata(
            self._active_http_client(),
            base + route,
            headers=self._authorization_headers(resolution.api_key),
            # A2 review round 1: a llama.cpp router answers per model.
            model=(
                resolution.model
                if family in {"llama_cpp", "strata", "polystrata"}
                else None
            ),
            **({"observe_identity": observe_identity} if family == "llama_cpp" else {}),
        )
        native_tools = (
            family in {"llama_cpp", "strata", "polystrata"} and tools_supported
        )
        ttl = gateway.REASONING_METADATA_TTL_SECONDS
    except Exception:  # noqa: BLE001 -- background metadata must never raise
        self._native_metadata_cache.pop(key, None)
        # Back off missing routes and keep the last successful facts.
        # Preferences are reapplied per send, never cached with metadata.
        ttl = gateway.REASONING_METADATA_RETRY_SECONDS
    self._reasoning_metadata_cache[key] = (
        gateway.monotonic() + ttl,
        template,
        native_tools,
    )
    while len(self._reasoning_metadata_cache) > gateway.REASONING_METADATA_CACHE_SIZE:
        self._reasoning_metadata_cache.pop(next(iter(self._reasoning_metadata_cache)))


class NativePrefillCallOutput:
    """One completed native call's generated display and protected tool record."""

    def __init__(
        self,
        prepared: PreparedProviderRequest,
        resolution: gateway.ConsoleProviderResolution,
    ):
        from .reasoning_prefill_output import PrefillOutputProjector

        active = [
            group.checkpoint
            for group in prepared.continuation_groups
            if group.checkpoint.state == "active"
        ]
        if len(active) > 1:
            raise ContinuationConflictError("Multiple active continuation owners.")
        self.current = active[0] if active else None
        self.enabled = prepared.reasoning_prefill is not None or (
            self.current is not None
            and self.current.provider in {"llama_cpp", "deepseek"}
        )
        self.projector = None
        native_target = self.current.native_target if self.current else None
        if prepared.reasoning_prefill is not None:
            capability = prepared.reasoning_prefill_capability
            assert capability is not None
            self.projector = PrefillOutputProjector(
                prepared.reasoning_prefill.value.text,
                capability.echo,
                echo_prefix_rule=capability.echo_prefix_rule,
            )
            if capability.target.provider == "llama_cpp":
                native_target = NativeContinuationTarget(
                    **{
                        key: getattr(capability.target, key)
                        for key in (
                            "endpoint_key",
                            "server_version",
                            "template_sha256",
                            "served_model_sha256",
                        )
                    }
                )
        self.target = ContinuationRestoreTarget(
            provider=resolution.execution_key or resolution.provider,
            model=resolution.model or "",
            protocol=gateway._thinking_protocol(resolution),
            api_base_url=resolution.base_url,
            native_target=native_target,
            selected_provider=resolution.selected_provider or resolution.provider,
        )
        self.reasoning = []
        self.answer = []
        self.terminal = False

    def feed(
        self, item: gateway.ProviderStreamItem
    ) -> gateway.ProviderStreamItem | None:
        if not self.enabled:
            return item
        if isinstance(item, gateway.ProviderThinkingDelta):
            self.reasoning.append(item.text)
            if self.projector is not None:
                text = self.projector.feed(item.text)
                return (
                    replace(item, text=text, prefill_replay_eligible=False)
                    if text
                    else None
                )
        elif isinstance(item, str):
            # Returning an answer immediately exposes it to display and storage.
            # Require the declared reasoning echo before crossing that boundary.
            if self.projector is not None and item:
                self.projector.finish()
            self.answer.append(item)
        elif isinstance(item, gateway.ProviderToolCalls):
            self.terminal = True
            return replace(
                item, metadata=self._metadata(item.tool_calls, item.metadata)
            )
        return item

    def _metadata(
        self, calls: tuple[dict, ...], prior: gateway.ProviderTurnMetadata | None = None
    ) -> gateway.ProviderTurnMetadata:
        from .reasoning_prefill import PrefillUnsupportedError

        if not calls and not "".join(self.answer).strip():
            raise PrefillUnsupportedError(
                "Native reasoning response has no final answer."
            )
        if self.projector is not None:
            self.projector.finish()
        candidate = build_native_tool_continuation(
            current=self.current,
            target=self.target,
            assistant_content="".join(self.answer),
            reasoning_text=self.projector.continuation_text
            if self.projector
            else "".join(self.reasoning),
            tool_calls=list(calls),
        )
        if prior is not None and prior.provider_continuation is not None:
            # Hosted adapters also report their terminal usage and canonical
            # checkpoint. The native projection owns the authored boundary.
            if (
                self.target.provider != "deepseek"
                or prior.provider_continuation.provider != "deepseek"
                or prior.provider_continuation.protocol != self.target.protocol
            ):
                raise ValueError("Native continuation has conflicting ownership.")
        return gateway.ProviderTurnMetadata(
            finish_reason=prior.finish_reason
            if prior
            else ("tool_calls" if calls else "stop"),
            provider_continuation=candidate,
            usage=prior.usage if prior else None,
        )

    def finish(self) -> gateway.ProviderToolCalls | None:
        from .reasoning_prefill import PrefillUnsupportedError

        if not self.enabled:
            return None
        if self.projector is not None:
            self.projector.finish()
        if not self.terminal and not "".join(self.answer).strip():
            raise PrefillUnsupportedError(
                "Native reasoning response has no final answer."
            )
        if not self.terminal and self.current is not None:
            return gateway.ProviderToolCalls((), metadata=self._metadata(()))
        return None
