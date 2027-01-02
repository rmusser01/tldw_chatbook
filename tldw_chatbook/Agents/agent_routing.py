"""Pure spawn-target routing for sub-agents (ADR-344, TASK-32477).

Resolution order (each level fills only blanks left above): ad-hoc spawn
args (gated) -> preset fields -> [agents] sub-agent default -> inherit
parent. Params are NEVER inherited from the parent; they resolve through
the six-layer stack in resolve_child_params.
"""
from __future__ import annotations

import fnmatch
from collections.abc import Callable, Mapping
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Any

from tldw_chatbook.Agents.agent_models import AgentDefinition

# Module-level only because ADR-344 defines sampling_params.py as the
# pure, dependency-free leaf shared by presets, registry entries, and this
# resolver; every other Chat import below stays lazy (inside functions) so
# agent_service.py remains the only impure Agents module.
from tldw_chatbook.Provider_Contract.sampling_params import (
    KNOWN_SAMPLING_PARAM_KEYS,
    params_to_dict,
    params_to_tuple,
)

if TYPE_CHECKING:
    from tldw_chatbook.Chat.local_reasoning import ReasoningReplayPolicy

DEFAULT_SUBAGENT_DEFAULT_PROVIDER = ""
DEFAULT_SUBAGENT_DEFAULT_MODEL = ""
DEFAULT_SPAWN_OVERRIDE_ENABLED = False
DEFAULT_SPAWN_OVERRIDE_ALLOWLIST: tuple[str, ...] = ()


@dataclass(frozen=True)
class AgentsRoutingConfig:
    """The ``[agents]`` routing keys, loaded once per run.

    Args:
        subagent_default_provider: Provider id (or ``custom-ep:<slug>``)
            children run on when neither the spawn call nor the preset
            names one; empty falls through to inheriting the parent.
        subagent_default_model: Model fill for the default level; empty
            lets the resolver use the provider's configured model.
        spawn_override_enabled: Master gate for ad-hoc provider/model args
            on the spawn tool itself; ``False`` refuses them with
            ``override_disabled`` before any other check.
        spawn_override_allowlist: ``provider`` or ``provider/glob`` entries
            every ad-hoc override target must match (bare provider allows
            any model; the glob fnmatches the model case-insensitively).
    """

    subagent_default_provider: str = DEFAULT_SUBAGENT_DEFAULT_PROVIDER
    subagent_default_model: str = DEFAULT_SUBAGENT_DEFAULT_MODEL
    spawn_override_enabled: bool = DEFAULT_SPAWN_OVERRIDE_ENABLED
    spawn_override_allowlist: tuple[str, ...] = DEFAULT_SPAWN_OVERRIDE_ALLOWLIST


def _strict_bool(value: object, *, key: str) -> bool:
    """Parse a config boolean strictly (qodo PR-2651 Medium).

    ``bool("false")`` is ``True`` — Python truthiness on a quoted TOML/env
    value silently OPENS an override gate the operator meant to close.

    Args:
        value: The raw config value (real bool from TOML, string from the
            env tier).
        key: Setting name, used in the error message.

    Returns:
        The parsed boolean. Real bools pass through; strings accept
        true/1/yes/on and false/0/no/off (case-insensitive); empty string
        reads as ``False``.

    Raises:
        ValueError: For any other type or unrecognized string — a loud
            configuration error instead of a silently wrong gate.
    """
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        normalized = value.strip().lower()
        if normalized in {"true", "1", "yes", "on"}:
            return True
        if normalized in {"false", "0", "no", "off", ""}:
            return False
    raise ValueError(
        f"[agents] {key} must be a boolean (true/false), got {value!r}"
    )


def load_agents_routing_config() -> AgentsRoutingConfig:
    """Read the [agents] routing keys via the same _setting accessor the
    other agent keys use (Agents/run_log.py).

    Raises:
        ValueError: When ``spawn_override_enabled`` is neither a real
            boolean nor a recognized boolean string.
    """
    from tldw_chatbook.Agents.run_log import _setting

    raw = _setting("spawn_override_allowlist", DEFAULT_SPAWN_OVERRIDE_ALLOWLIST) or ()
    if isinstance(raw, str):
        raw = (raw,)
    return AgentsRoutingConfig(
        subagent_default_provider=str(
            _setting("subagent_default_provider", "") or "").strip(),
        subagent_default_model=str(
            _setting("subagent_default_model", "") or "").strip(),
        spawn_override_enabled=_strict_bool(
            _setting("spawn_override_enabled", False),
            key="spawn_override_enabled",
        ),
        spawn_override_allowlist=tuple(
            str(entry).strip() for entry in raw if str(entry).strip()),
    )


class RoutingError(Exception):
    """A refused spawn routing. ``code`` is machine-readable; ``level``
    names the failing resolution level (override / preset / default)."""

    def __init__(self, code: str, message: str, *, level: str) -> None:
        super().__init__(message)
        self.code = code
        self.level = level


@dataclass(frozen=True)
class SpawnTarget:
    """Where one spawned child runs, fully resolved (ADR-344).

    Args:
        provider: Provider id or ``custom-ep:<slug>`` the child sends
            under — also its per-call ``api_endpoint`` and the snapshot's
            ``resolved_provider``.
        model: Resolved model (inherit fills the parent's model; routed
            levels fill the provider's configured model or refuse).
        base_url: Registry endpoint URL for a ``custom-ep:`` target.
            Preset fallback snapshots also freeze built-in configured/default URLs.
        params: Canonical ``(key, value)`` sampling pairs from the
            six-layer stack — NEVER inherited from the parent.
        source: The resolution level that supplied the provider:
            ``"override"`` | ``"preset"`` | ``"default"`` | ``"inherit"``.
            ``RoutingError.level`` uses the same vocabulary, and an
            ``"inherit"`` result is what lets the spawn path skip the
            readiness gate (the parent's send path already owns it).
    """

    provider: str
    model: str
    base_url: str | None
    params: tuple[tuple[str, object], ...]
    source: str  # "override" | "preset" | "default" | "inherit"
    execution_provider: str = ""


def allowlist_matches(allowlist: tuple[str, ...], provider: str, model: str) -> bool:
    """Bare 'provider' entries match any model; 'provider/glob' entries
    additionally fnmatch the model (case-insensitive)."""
    for entry in allowlist:
        entry_provider, sep, glob = entry.partition("/")
        if entry_provider != provider:
            continue
        if not sep:
            return True
        if model and fnmatch.fnmatchcase(model.lower(), glob.lower()):
            return True
    return False


def _allowlist_covers_provider(allowlist: tuple[str, ...], provider: str) -> bool:
    return any(entry.partition("/")[0] == provider for entry in allowlist)


def _configured_model_for(app_config: Mapping[str, Any], provider: str) -> str:
    """The provider's configured/default model via the Console's one model
    chain; '' when none. Deliberately narrower than the Console core, which
    reads a registry entry's first model (TASK-33004.2): a sub-agent routed
    to a ``custom-ep:`` id without a model fails ``no_model_resolved``."""
    from tldw_chatbook.Chat.console_provider_support import (
        resolve_console_provider_identity,
    )
    from tldw_chatbook.Chat.console_session_settings import configured_provider_model
    from tldw_chatbook.Chat.custom_endpoint_registry import split_custom_endpoint_id
    from tldw_chatbook.Chat.provider_readiness import provider_config_key

    if split_custom_endpoint_id(provider):
        return ""
    api_settings = app_config.get("api_settings")
    if not isinstance(api_settings, Mapping):
        return ""
    for key in dict.fromkeys(
        (
            provider_config_key(provider),
            resolve_console_provider_identity(provider).readiness_key,
        )
    ):
        section = api_settings.get(key)
        if isinstance(section, Mapping):
            model = configured_provider_model(section)
            if model:
                return model
    return ""


def _default_readiness(app_config: Mapping[str, Any], provider: str) -> str | None:
    """None when the provider may be sent to, else the human-readable block.

    Wraps get_provider_readiness (Chat/provider_readiness.py:476) — the same
    readiness the Console send path projects, custom-ep aware per ADR-343: a
    ``custom-ep:<slug>`` id checks its registry entry's FAMILY readiness key
    (a raw custom-ep id is not an api_settings section and would always read
    as "Unknown provider"), and an entry whose declared credential does not
    resolve blocks even when the family is keyless — both mirroring
    console_provider_gateway's resolution seam.
    """
    from tldw_chatbook.Chat.console_provider_support import (
        resolve_console_provider_identity,
    )
    from tldw_chatbook.Chat.console_session_settings import (
        custom_endpoint_missing_key_readiness,
    )
    from tldw_chatbook.Chat.custom_endpoint_registry import (
        entry_for,
        family_execution_key,
    )
    from tldw_chatbook.Chat.provider_readiness import (
        custom_endpoint_family_readiness,
        get_provider_readiness,
    )

    entry = entry_for(app_config, provider)
    identity = resolve_console_provider_identity(
        family_execution_key(entry.family) if entry is not None else provider
    )
    # TASK-34100.4 review (F3): the family slot's stranded key is never the
    # entry's credential; the entry rule below decides.
    readiness = (
        custom_endpoint_family_readiness
        if entry is not None
        else get_provider_readiness
    )(identity.readiness_key, app_config)
    if entry is not None and readiness.ready:
        readiness = (
            custom_endpoint_missing_key_readiness(
                entry, identity.readiness_key, None
            )
            or readiness
        )
    return None if readiness.ready else readiness.user_message


def resolve_child_params(
    app_config: Mapping[str, Any],
    provider: str,
    model: str,
    *,
    preset_params: tuple[tuple[str, object], ...] = (),
) -> tuple[tuple[str, object], ...]:
    """Six-layer stack, highest first: preset params -> per-model profile ->
    console.provider_defaults -> registry entry params -> chat_defaults ->
    api_settings scalars -> function fallbacks. Layers 2-6 are merged by
    build_default_console_session_settings; entry params ride its
    extra_sources seam; preset params overlay last."""
    from tldw_chatbook.Chat.console_session_settings import (
        build_default_console_session_settings,
    )
    from tldw_chatbook.Chat.custom_endpoint_registry import (
        entry_for,
        split_custom_endpoint_id,
    )

    entry_params: dict[str, object] = {}
    if split_custom_endpoint_id(provider):
        entry = entry_for(app_config, provider)
        if entry is not None:
            entry_params = params_to_dict(entry.params)
    extra = (entry_params,) if entry_params else ()
    settings = build_default_console_session_settings(
        app_config, provider, model or None, extra_sources=extra)
    merged = {
        key: getattr(settings, key)
        for key in KNOWN_SAMPLING_PARAM_KEYS
        if getattr(settings, key, None) is not None
    }
    merged.update(params_to_dict(preset_params))
    return params_to_tuple(merged)


def resolve_spawn_target(
    app_config: Mapping[str, Any],
    *,
    parent_provider: str,
    parent_model: str,
    preset: AgentDefinition | None = None,
    override_provider: str = "",
    override_model: str = "",
    routing: AgentsRoutingConfig,
    readiness: Callable[[Mapping[str, Any], str], str | None] | None = None,
) -> SpawnTarget:
    """Resolve where a spawned child runs. Raises RoutingError on refusal."""
    from tldw_chatbook.Chat.console_provider_support import (
        resolve_console_provider_identity,
        supported_console_provider_readiness_keys,
    )
    from tldw_chatbook.Chat.custom_endpoint_registry import (
        entry_for,
        split_custom_endpoint_id,
    )

    override_provider = (override_provider or "").strip()
    override_model = (override_model or "").strip()
    if (override_provider or override_model) and not routing.spawn_override_enabled:
        raise RoutingError(
            "override_disabled",
            "ad-hoc provider/model args are disabled "
            "([agents] spawn_override_enabled = false)",
            level="override")
    if override_provider and not _allowlist_covers_provider(
            routing.spawn_override_allowlist, override_provider):
        raise RoutingError(
            "provider_not_allowlisted",
            f"provider '{override_provider}' is not in spawn_override_allowlist",
            level="override")

    if override_provider:
        provider, source = override_provider, "override"
    elif preset is not None and preset.provider:
        provider, source = preset.provider, "preset"
    elif routing.subagent_default_provider:
        provider, source = routing.subagent_default_provider, "default"
    else:
        provider, source = parent_provider, "inherit"

    # Provider validity is checked before model fill so a routed-to phantom
    # provider/endpoint reports itself (unknown_provider/unknown_endpoint_slug)
    # instead of the secondary no_model_resolved. A target that IS the
    # parent's own provider skips the plain-provider check for the same
    # reason it skips the readiness gate below: the child then fails or
    # succeeds exactly where the parent would, and embedded/headless runs
    # drive AgentService against scripted provider ids (e.g. test doubles)
    # that no readiness key knows. A dangling custom-ep slug still refuses
    # even on inherit -- the console resolved the parent's entry at send
    # time, so a missing one is a real registry change worth reporting.
    base_url: str | None = None
    if split_custom_endpoint_id(provider):
        entry = entry_for(app_config, provider)
        if entry is None:
            raise RoutingError(
                "unknown_endpoint_slug",
                f"registry has no endpoint '{provider}'",
                level=source)
        base_url = entry.base_url
    elif provider != parent_provider:
        identity = resolve_console_provider_identity(provider)
        if (
            identity.display_key.startswith("custom-ep:")
            or identity.readiness_key
            not in set(supported_console_provider_readiness_keys())
        ):
            raise RoutingError(
                "unknown_provider",
                f"'{provider}' is not a known provider id",
                level=source)

    # Apply [agents] subagent_default_model only when the resolved provider
    # came from the default level, matches subagent_default_provider, or
    # inherited the parent while no subagent_default_provider is set.
    use_default_model = (
        source == "default"
        or (
            bool(routing.subagent_default_provider)
            and provider == routing.subagent_default_provider
        )
        or (not routing.subagent_default_provider and source == "inherit")
    )
    model = (
        override_model
        or (preset.model if preset is not None else "")
        or (routing.subagent_default_model if use_default_model else "")
    )
    if not model and provider == parent_provider:
        model = parent_model
    if not model and source != "inherit":
        model = _configured_model_for(app_config, provider)
        if not model:
            raise RoutingError(
                "no_model_resolved",
                f"target provider '{provider}' has no configured/default "
                "model; set one or name a model",
                level=source)

    # Final (provider, model) glob check runs for EVERY ad-hoc override —
    # including a model-only override or one that explicitly repeats the
    # parent provider. Gating it on provider != parent_provider would let a
    # restricted model ride in through the same-provider seam (qodo PR-2651
    # review, High).
    if (override_provider or override_model) and not allowlist_matches(
            routing.spawn_override_allowlist, provider, model):
        raise RoutingError(
            "provider_not_allowlisted",
            f"final target '{provider}/{model}' matches no allowlist entry",
            level="override")

    # Readiness gates only NEW targets. When the child lands on the parent's
    # own provider -- plain inherit, or an override/preset that resolves back
    # to it -- the parent's own send path already owns that provider's
    # readiness: the child fails or succeeds exactly where the parent would.
    # Re-checking here would additionally refuse every spawn in embedded or
    # headless runs that never configure a credential (the fleet harness
    # drives AgentService against scripted chats on 'groq' with no key),
    # without protecting anything the parent has not already exposed.
    if provider != parent_provider:
        check = readiness if readiness is not None else _default_readiness
        blocked = check(app_config, provider)
        if blocked is not None:
            raise RoutingError("provider_not_ready", blocked, level=source)

    params = resolve_child_params(
        app_config,
        provider,
        model,
        preset_params=preset.params if preset is not None else (),
    )
    return SpawnTarget(
        provider=provider, model=model, base_url=base_url, params=params, source=source
    )


def execution_provider_for_target(app_config: Mapping[str, Any], provider: str) -> str:
    """Keep raw registry identity distinct from the execution family."""
    from tldw_chatbook.Chat.console_provider_support import (
        resolve_console_provider_identity,
    )
    from tldw_chatbook.Chat.custom_endpoint_registry import (
        entry_for,
        family_execution_key,
    )

    entry = entry_for(app_config, provider)
    family = family_execution_key(entry.family) if entry is not None else provider
    identity = resolve_console_provider_identity(family)
    if entry is not None:
        from tldw_chatbook.Chat.console_provider_gateway import (
            apply_custom_endpoint_engine_swap,
        )

        identity = apply_custom_endpoint_engine_swap(identity, entry, app_config)
    return identity.execution_key or family


def freeze_spawn_target(
    app_config: Mapping[str, Any],
    target: SpawnTarget,
    *,
    selected_endpoint: str | None = None,
) -> SpawnTarget:
    """Freeze execution and its configured/default or owned selected endpoint."""
    from tldw_chatbook.Chat.console_provider_endpoints import (
        DEFAULT_LLAMACPP_BASE_URL,
        console_own_table_endpoint,
        effective_provider_endpoint,
    )
    from tldw_chatbook.Chat.console_provider_support import (
        resolve_console_provider_identity,
    )
    from tldw_chatbook.config import provider_settings_for_key
    from tldw_chatbook.provider_registry import RECORDS_BY_KEY

    execution = execution_provider_for_target(app_config, target.provider)
    base_url = target.base_url or selected_endpoint
    if base_url is None:
        identity = resolve_console_provider_identity(execution)
        try:
            settings = provider_settings_for_key(
                app_config.get("api_settings"), identity.readiness_key
            )
            if identity.uses_direct_llama_path:
                # Honor configured [api_settings.llama_cpp] endpoint aliases
                # before falling back to the Console direct-path default.
                base_url = (
                    effective_provider_endpoint(identity.readiness_key, None, settings)
                    or DEFAULT_LLAMACPP_BASE_URL
                )
            elif execution == "qwencloud":
                from tldw_chatbook.LLM_Calls.qwencloud_url import (
                    normalize_qwencloud_base_url,
                )

                base_url = normalize_qwencloud_base_url(settings.get("api_base_url"))
            else:
                # TASK-40300 review r14ep-rev5: the endpoint a Console send
                # to ``execution`` uses (MLX-LM's host and port, an
                # adapter's own table), not only Console's table.
                base_url = console_own_table_endpoint(
                    execution,
                    app_config,
                    effective_provider_endpoint(identity.readiness_key, None, settings),
                    settings,
                )
                record = RECORDS_BY_KEY.get(execution)
                if base_url is None and record is not None:
                    base_url = record.default_base_url
        except ValueError as exc:
            raise RoutingError(
                "provider_not_ready",
                "fallback endpoint settings are invalid",
                level=target.source,
            ) from exc
    if base_url:
        # TASK-40300 review I1: a frozen endpoint the contract refuses would
        # otherwise reach the adapter through the run's dispatch overlay.
        from tldw_chatbook.Chat.custom_endpoint_registry import split_custom_endpoint_id
        from tldw_chatbook.Provider_Contract.provider_endpoint_contract import (
            endpoint_refusal,
        )

        identity = resolve_console_provider_identity(execution)
        refusal = endpoint_refusal(
            "llama_cpp" if identity.uses_direct_llama_path else identity.readiness_key,
            base_url,
            custom_endpoint=bool(split_custom_endpoint_id(target.provider)),
        )
        if refusal:
            raise RoutingError("provider_not_ready", refusal, level=target.source)
    return SpawnTarget(
        target.provider, target.model, base_url, target.params, target.source, execution
    )


def resolve_child_reasoning_replay(
    app_config: Mapping[str, Any],
    *,
    provider: str,
    model: str,
    execution_provider: str = "",
    base_url: str | None = None,
    parent: ReasoningReplayPolicy | None = None,
):
    """Resolve a local sub-agent's reasoning and native-tool policy from config.

    Mirrors the config-side lookup in
    ``ConsoleProviderGateway._resolve_reasoning_history`` so cross-provider
    or different-model local sub-agents honor
    ``[console].reasoning_native_tool_overrides`` and
    ``[console].reasoning_history*`` instead of degrading to text-fence
    tool calling.

    Args:
        app_config: Loaded application configuration mapping.
        provider: Target provider id or ``custom-ep:<slug>``.
        model: Target model identifier.
        execution_provider: Pre-resolved execution provider key, if known.
        base_url: Target endpoint URL, if already resolved.
        parent: Policy of the run this target serves. A mode the conversation
            set with Include or Exclude outranks the saved setting here too.

    Returns:
        A ``ReasoningReplayPolicy`` for supported local reasoning transports,
        or ``None`` for non-local providers or unparseable endpoints.
    """
    from tldw_chatbook.Chat.local_reasoning import (
        reasoning_mode_setting,
        reasoning_override_key,
        resolve_reasoning_policy,
        supports_local_reasoning,
    )

    execution = execution_provider or execution_provider_for_target(
        app_config, provider
    )
    if not supports_local_reasoning(execution, model):
        return None
    endpoint = base_url
    if endpoint is None:
        from tldw_chatbook.Chat.custom_endpoint_registry import (
            entry_for,
            split_custom_endpoint_id,
        )

        if split_custom_endpoint_id(provider):
            entry = entry_for(app_config, provider)
            if entry is not None:
                endpoint = entry.base_url
    if not endpoint:
        try:
            endpoint = freeze_spawn_target(
                app_config,
                SpawnTarget(provider, model, None, (), "default"),
            ).base_url
        except (RoutingError, ValueError):
            endpoint = None
    endpoint = endpoint or ""
    raw_console = app_config.get("console")
    console = raw_console if isinstance(raw_console, Mapping) else {}
    try:
        mode = reasoning_mode_setting(
            console,
            provider=execution,
            endpoint=endpoint,
            model=model,
        )
        key = reasoning_override_key(execution, endpoint, model)
    except ValueError:
        return None
    overrides = console.get("reasoning_native_tool_overrides", {})
    native_tools = bool(
        isinstance(overrides, Mapping) and overrides.get(key) is True
    )
    policy = resolve_reasoning_policy(mode, template=None, native_tools=native_tools)
    if parent is not None and parent.source == "conversation":
        policy = replace(policy, mode=parent.mode, source=parent.source)
    return policy


def resolve_preset_fallback_targets(
    app_config: Mapping[str, Any],
    preset: AgentDefinition | None,
    *,
    primary_provider: str,
    primary_model: str,
    readiness: Callable[[Mapping[str, Any], str], str | None] | None = None,
) -> tuple:
    """Freeze explicit preset targets before child admission, retaining skips."""
    from .agent_models import validate_fallback_models
    from .fallback_chain import FallbackCandidate
    from .native_tools import provider_supports_native_tools

    if preset is None or not preset.fallback_models:
        return ()
    errors = validate_fallback_models(preset.fallback_models)
    if errors:
        raise RoutingError("invalid_fallback_models", "; ".join(errors), level="preset")
    check = readiness or _default_readiness
    candidates = []
    for index, (provider, model) in enumerate(preset.fallback_models, start=1):
        try:
            # Readiness is recorded separately so unavailable entries remain visible.
            target = resolve_spawn_target(
                app_config,
                parent_provider=primary_provider,
                parent_model=primary_model,
                preset=AgentDefinition(
                    name=preset.name,
                    instructions=preset.instructions,
                    provider=provider,
                    model=model,
                    params=preset.params,
                ),
                routing=AgentsRoutingConfig(),
                readiness=lambda _cfg, _provider: None,
            )
            target = freeze_spawn_target(app_config, target)
            execution = target.execution_provider
            try:
                reason = check(app_config, provider)
            except Exception as exc:  # noqa: BLE001 - probes only narrow readiness
                reason = f"readiness check failed ({type(exc).__name__})"
            native = provider_supports_native_tools(execution)
            candidates.append(
                FallbackCandidate(
                    provider, native, reason is None, reason or "", model, index, target
                )
            )
        except RoutingError as exc:
            candidates.append(
                FallbackCandidate(provider, False, False, exc.code, model, index)
            )
    return tuple(candidates)


MAX_SPAWN_OVERRIDE_MODELS_PER_PROVIDER = 16


def _saved_provider_models_for(
    app_config: Mapping[str, Any],
    provider: str,
) -> tuple[str, ...]:
    """Return saved model ids for a non-custom-ep provider from ``[providers]``.

    Resolves ``provider`` against ``app_config["providers"]`` using the
    registry record's canonical ``config_key`` first, then provider/record
    identities and case-insensitive / normalized key matches, deduplicated
    in order and excluding shipped placeholder sample ids.
    """
    from collections.abc import Sequence

    from tldw_chatbook.Chat.console_provider_support import (
        resolve_console_provider_identity,
    )
    from tldw_chatbook.Chat.provider_readiness import provider_config_key
    from tldw_chatbook.config import SHIPPED_SAMPLE_MODEL_IDS
    from tldw_chatbook.provider_registry import RECORDS_BY_KEY

    providers_table = app_config.get("providers")
    if not isinstance(providers_table, Mapping) or not providers_table:
        return ()

    provider_stripped = provider.strip()
    if not provider_stripped:
        return ()

    normalized = provider_config_key(provider_stripped)
    record = (
        RECORDS_BY_KEY.get(provider_stripped)
        or RECORDS_BY_KEY.get(provider_stripped.lower())
        or RECORDS_BY_KEY.get(normalized)
    )
    if record is None:
        exec_key = resolve_console_provider_identity(provider_stripped).execution_key
        record = RECORDS_BY_KEY.get(exec_key)

    exact_keys: list[str] = []
    match_tokens: set[str] = {tok for tok in (provider_stripped.lower(), normalized) if tok}
    if record is not None:
        for candidate_key in (
            record.config_key,
            provider_stripped,
            record.key,
            record.display_name,
        ):
            if candidate_key and candidate_key not in exact_keys:
                exact_keys.append(candidate_key)
        match_tokens.update(
            tok
            for tok in (
                record.config_key.lower(),
                record.key.lower(),
                record.display_name.lower(),
                provider_config_key(record.config_key),
                provider_config_key(record.key),
            )
            if tok
        )
    else:
        exact_keys.append(provider_stripped)

    matched_table_keys: list[Any] = []
    seen_table_keys: set[Any] = set()
    for key in exact_keys:
        if key in providers_table and key not in seen_table_keys:
            seen_table_keys.add(key)
            matched_table_keys.append(key)
    for table_key in providers_table:
        if table_key in seen_table_keys or not isinstance(table_key, str):
            continue
        table_key_stripped = table_key.strip()
        if not table_key_stripped:
            continue
        if (
            table_key_stripped.lower() in match_tokens
            or provider_config_key(table_key_stripped) in match_tokens
        ):
            seen_table_keys.add(table_key)
            matched_table_keys.append(table_key)

    models: list[str] = []
    seen_models: set[str] = set()
    for table_key in matched_table_keys:
        raw_models = providers_table.get(table_key)
        if not isinstance(raw_models, Sequence) or isinstance(raw_models, (str, bytes)):
            continue
        for item in raw_models:
            if not isinstance(item, str):
                continue
            model_name = item.strip()
            if (
                not model_name
                or model_name in SHIPPED_SAMPLE_MODEL_IDS
                or model_name in seen_models
            ):
                continue
            seen_models.add(model_name)
            models.append(model_name)
    return tuple(models)


def build_spawn_override_targets(
    app_config: Mapping[str, Any],
    routing: AgentsRoutingConfig,
) -> tuple[tuple[str, tuple[str, ...]], ...]:
    """Enumerate allowlisted ``(provider, models)`` pairs for spawn overrides."""
    from collections.abc import Sequence

    from tldw_chatbook.Chat.custom_endpoint_registry import (
        entry_for,
        split_custom_endpoint_id,
    )

    targets: list[tuple[str, tuple[str, ...]]] = []
    seen_providers: set[str] = set()
    for allowlist_entry in routing.spawn_override_allowlist:
        provider = allowlist_entry.partition("/")[0]
        if not provider or provider in seen_providers:
            continue
        seen_providers.add(provider)
        if split_custom_endpoint_id(provider):
            registry_entry = entry_for(app_config, provider)
            candidates: Sequence[str] = (
                registry_entry.models if registry_entry is not None else ()
            )
        else:
            configured = _configured_model_for(app_config, provider).strip()
            saved = _saved_provider_models_for(app_config, provider)
            candidates = (configured, *saved) if configured else saved

        allowed_models: list[str] = []
        seen_models: set[str] = set()
        for raw_model in candidates:
            if not isinstance(raw_model, str):
                continue
            model = raw_model.strip()
            if not model or model in seen_models:
                continue
            if not allowlist_matches(routing.spawn_override_allowlist, provider, model):
                continue
            seen_models.add(model)
            allowed_models.append(model)
            if len(allowed_models) >= MAX_SPAWN_OVERRIDE_MODELS_PER_PROVIDER:
                break
        targets.append((provider, tuple(allowed_models)))
    return tuple(targets)
