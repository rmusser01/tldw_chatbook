"""Pure runtime-enforcement helpers for Console per-session ``disabled_tools``."""

from __future__ import annotations

from collections.abc import Collection, Mapping, Sequence
from typing import Any


def _split_disabled(
    session_disabled_tools: Collection[str],
) -> tuple[frozenset[str], frozenset[str], frozenset[str]]:
    """Lazily split canonical disabled tool IDs while rejecting bare strings."""
    if isinstance(session_disabled_tools, (str, bytes)):
        raise TypeError(
            "session_disabled_tools must be a collection of canonical tool ids, not str or bytes"
        )
    if not session_disabled_tools:
        return frozenset(), frozenset(), frozenset()
    from tldw_chatbook.Chat.console_tool_overrides import split_disabled_tool_ids

    return split_disabled_tool_ids(session_disabled_tools)


def disabled_runtime_tool_names(
    session_disabled_tools: Collection[str],
) -> frozenset[str]:
    """Return toggleable disabled runtime tool names (excluding find_tools/load_tools)."""
    from tldw_chatbook.Agents.agent_models import FIND_TOOLS_NAME, LOAD_TOOLS_NAME

    _, _, runtime_names = _split_disabled(session_disabled_tools)
    return runtime_names - {FIND_TOOLS_NAME, LOAD_TOOLS_NAME}


def split_disabled_tool_categories(
    session_disabled_tools: Collection[str],
) -> tuple[frozenset[str], frozenset[str], frozenset[str]]:
    """Return ``(valid_disabled_ids, mcp_hub_tool_ids, disabled_runtime_names)``."""
    valid_disabled, disabled_mcp_ids, _runtime_names = _split_disabled(
        session_disabled_tools
    )
    return valid_disabled, disabled_mcp_ids, disabled_runtime_tool_names(valid_disabled)


def filter_mcp_names_with_suppressed(
    mcp_names: tuple[str, ...],
    mcp_provider: Any,
    session_disabled_tools: Collection[str],
) -> tuple[tuple[str, ...], tuple[str, ...]]:
    """Return ``(kept_mcp_names, suppressed_mcp_names)`` under session overrides."""
    if not session_disabled_tools or not mcp_names:
        return mcp_names, ()
    kept = filter_mcp_names_by_disabled_tools(
        mcp_names, mcp_provider, session_disabled_tools
    )
    kept_set = frozenset(kept)
    return kept, tuple(name for name in mcp_names if name not in kept_set)


def filter_names_by_persona_policy(
    names: tuple[str, ...], persona_policy: Any
) -> tuple[str, ...]:
    """Filter non-skill tool names through a parsed persona tool policy."""
    if not names or not getattr(persona_policy, "kinds", None):
        return names
    from tldw_chatbook.Agents.persona_policy import evaluate_tool_policy

    return tuple(
        name
        for name in names
        if evaluate_tool_policy(
            persona_policy, rule_kind="mcp_tool", tool_name=name
        ).advertised
    )


def collect_mcp_hub_tool_ids(
    mcp_provider: Any | None, names: Collection[str]
) -> dict[str, str]:
    """Map advertised MCP LLM names in ``names`` to canonical ``mcp:<hub_id>`` keys."""
    if mcp_provider is None or not names:
        return {}
    mapping: dict[str, str] = {}
    for name in names:
        hub_id = mcp_hub_tool_id(mcp_provider, name)
        if hub_id:
            mapping[name] = f"mcp:{hub_id}"
    return mapping


def catalog_entry_is_disabled(
    entry_id: str,
    entry_name: str,
    entry_source: str,
    *,
    valid_disabled: frozenset[str],
    disabled_mcp_ids: frozenset[str],
    disabled_runtime: frozenset[str],
    mcp_tool_ids: Mapping[str, str] = (),
) -> bool:
    """Return True if a catalog entry matches any valid session-disabled tool key."""
    from tldw_chatbook.Agents.agent_models import SPAWN_TOOL_NAME

    if entry_id in valid_disabled:
        return True
    if entry_source and f"{entry_source}:{entry_name}" in valid_disabled:
        return True
    if entry_source == "raw_shell" and "raw_shell:shell_exec" in valid_disabled:
        return True
    if disabled_mcp_ids:
        mapped_id = mcp_tool_ids.get(entry_name) if mcp_tool_ids else None
        if isinstance(mapped_id, str):
            hub_id = mapped_id[4:] if mapped_id.startswith("mcp:") else mapped_id
            if hub_id in disabled_mcp_ids or mapped_id in valid_disabled:
                return True
    return entry_name == SPAWN_TOOL_NAME and SPAWN_TOOL_NAME in disabled_runtime


def disabled_mcp_tool_ids_from_config(source: Any) -> frozenset[str]:
    """Extract canonical MCP hub tool IDs (``<server>::<name>``) from a config/context."""
    raw_disabled = getattr(source, "disabled_tools", ()) if source is not None else ()
    if not raw_disabled:
        return frozenset()
    _, disabled_mcp_ids, _ = _split_disabled(raw_disabled)
    return disabled_mcp_ids


def prospective_hook_mcp_kwargs(configuration: Any) -> dict[str, Any]:
    """Build optional ``_compose_mcp_provider`` kwargs for prospective hook admission."""
    kwargs: dict[str, Any] = {}
    skill_max = getattr(configuration, "skill_context_maximum", {}) or {}
    if skill_max.get("_plugin_requirement_ceiling") or any(
        row.get("plugin_owned") for row in skill_max.get("available_skills", ())
    ):
        kwargs["plugin_maximum"] = skill_max
    disabled_mcp_ids = disabled_mcp_tool_ids_from_config(configuration)
    if disabled_mcp_ids:
        kwargs["disabled_tool_ids"] = disabled_mcp_ids
    return kwargs


def mcp_hub_tool_id(
    mcp_provider: Any, llm_name: str, *, _seen: set[int] | None = None
) -> str | None:
    """Resolve the canonical hub tool id (``<server>::<name>``) for an MCP entry."""
    if mcp_provider is None:
        return None
    seen = _seen if _seen is not None else set()
    provider_id = id(mcp_provider)
    if provider_id in seen:
        return None
    seen.add(provider_id)
    entries = getattr(mcp_provider, "_entry_by_llm_name", None)
    if isinstance(entries, Mapping):
        entry = entries.get(llm_name)
        if isinstance(entry, tuple) and entry:
            hub_id = getattr(entry[0], "tool_id", None)
            if isinstance(hub_id, str) and hub_id:
                return hub_id
    owners = getattr(mcp_provider, "owners", None)
    if isinstance(owners, Mapping):
        owner = owners.get(llm_name)
        if owner is not None:
            hub_id = mcp_hub_tool_id(owner, llm_name, _seen=seen)
            if hub_id is not None:
                return hub_id
    wrapped = getattr(mcp_provider, "_provider", None)
    if wrapped is not None:
        hub_id = mcp_hub_tool_id(wrapped, llm_name, _seen=seen)
        if hub_id is not None:
            return hub_id
    sub_providers = getattr(mcp_provider, "_providers", None) or getattr(
        mcp_provider, "providers", None
    )
    if sub_providers:
        for provider in sub_providers:
            hub_id = mcp_hub_tool_id(provider, llm_name, _seen=seen)
            if hub_id is not None:
                return hub_id
    return None


def filter_mcp_names_by_disabled_tools(
    mcp_names: tuple[str, ...],
    mcp_provider: Any,
    session_disabled_tools: Collection[str],
) -> tuple[str, ...]:
    """Filter advertised MCP LLM names whose canonical hub tool IDs are disabled."""
    _, disabled_mcp_ids, _ = _split_disabled(session_disabled_tools)
    if not disabled_mcp_ids or not mcp_names:
        return mcp_names
    return tuple(
        name
        for name in mcp_names
        if mcp_hub_tool_id(mcp_provider, name) not in disabled_mcp_ids
    )


def narrow_legacy_allowed_tools(
    allowed: tuple[str, ...],
    builtin_names: tuple[str, ...],
    skill_names: tuple[str, ...],
    session_disabled_tools: Collection[str],
) -> tuple[str, ...]:
    """Narrow a pure 2-arg legacy allow-list tuple without building a registry."""
    from tldw_chatbook.Agents.agent_models import (
        FIND_TOOLS_NAME,
        LOAD_TOOLS_NAME,
        SPAWN_TOOL_NAME,
    )

    valid_disabled, _, runtime_names = _split_disabled(session_disabled_tools)
    disabled_runtime = runtime_names - {FIND_TOOLS_NAME, LOAD_TOOLS_NAME}
    if not valid_disabled and not disabled_runtime:
        return allowed
    builtin_set = frozenset(builtin_names)
    skill_set = frozenset(skill_names)
    return tuple(
        name
        for name in allowed
        if not (name in builtin_set and f"builtin:{name}" in valid_disabled)
        and not (name in skill_set and f"skill:{name}" in valid_disabled)
        and not (name == SPAWN_TOOL_NAME and SPAWN_TOOL_NAME in disabled_runtime)
    )


def narrow_catalog_names_by_disabled_tools(
    registry: Any,
    allowed_tools: tuple[str, ...],
    builtin_names: tuple[str, ...],
    local_names: tuple[str, ...],
    session_disabled_tools: Collection[str],
    *,
    mcp_provider: Any | None = None,
    canvas_provider: Any | None = None,
    preview_canvas_profile_snapshot: Any | None = None,
) -> tuple[
    tuple[str, ...],
    tuple[str, ...],
    tuple[str, ...],
    frozenset[str],
    frozenset[str],
]:
    """Apply narrow-only session ``disabled_tools`` over catalog and runtime names."""
    from tldw_chatbook.Agents.agent_models import (
        FIND_TOOLS_NAME,
        LOAD_TOOLS_NAME,
        SPAWN_TOOL_NAME,
    )

    valid_disabled, disabled_mcp_ids, runtime_names = _split_disabled(
        session_disabled_tools
    )
    disabled_runtime = runtime_names - {FIND_TOOLS_NAME, LOAD_TOOLS_NAME}
    if not valid_disabled and not disabled_runtime:
        return allowed_tools, builtin_names, local_names, frozenset(), frozenset()

    id_by_name: dict[str, str] = {}
    source_by_name: dict[str, str] = {}
    for entry in registry.list_catalog():
        id_by_name.setdefault(entry.name, entry.id)
        source_by_name.setdefault(entry.name, entry.source)
    if canvas_provider is None and preview_canvas_profile_snapshot is not None:
        from tldw_chatbook.Agents.canvas_tool_provider import build_canvas_tool_catalog

        for entry in build_canvas_tool_catalog():
            id_by_name.setdefault(entry.name, entry.id)
            source_by_name.setdefault(entry.name, entry.source)

    def _is_disabled_name(name: str) -> bool:
        if id_by_name.get(name) in valid_disabled:
            return True
        source = source_by_name.get(name)
        if source and f"{source}:{name}" in valid_disabled:
            return True
        if source == "raw_shell" and "raw_shell:shell_exec" in valid_disabled:
            return True
        if disabled_mcp_ids and mcp_hub_tool_id(mcp_provider, name) in disabled_mcp_ids:
            return True
        return name == SPAWN_TOOL_NAME and SPAWN_TOOL_NAME in disabled_runtime

    filtered_allowed = tuple(
        name for name in allowed_tools if not _is_disabled_name(name)
    )
    allowed_set = frozenset(filtered_allowed)
    filtered_builtins = tuple(name for name in builtin_names if name in allowed_set)
    filtered_locals = tuple(name for name in local_names if name in allowed_set)
    return (
        filtered_allowed,
        filtered_builtins,
        filtered_locals,
        valid_disabled,
        disabled_runtime,
    )


def narrow_catalog_and_skills_by_disabled_tools(
    registry: Any,
    allowed_tools: tuple[str, ...],
    builtin_names: tuple[str, ...],
    local_names: tuple[str, ...],
    skill_names: frozenset[str],
    session_disabled_tools: Collection[str],
    *,
    mcp_provider: Any | None = None,
    canvas_provider: Any | None = None,
    preview_canvas_profile_snapshot: Any | None = None,
) -> tuple[tuple[str, ...], tuple[str, ...], tuple[str, ...], frozenset[str]]:
    """Narrow pre-built catalog outputs plus resolved ``skill_names``."""
    allowed_tools, builtin_names, local_names, valid_disabled, _ = (
        narrow_catalog_names_by_disabled_tools(
            registry,
            allowed_tools,
            builtin_names,
            local_names,
            session_disabled_tools,
            mcp_provider=mcp_provider,
            canvas_provider=canvas_provider,
            preview_canvas_profile_snapshot=preview_canvas_profile_snapshot,
        )
    )
    filtered_skills = frozenset(
        name
        for name in skill_names
        if name in allowed_tools and f"skill:{name}" not in valid_disabled
    )
    return allowed_tools, builtin_names, local_names, filtered_skills


def disabled_skills_from_turn_context(turn_context: Any) -> frozenset[str]:
    """Return canonical disabled skill names extracted from a frozen turn context."""
    raw_disabled_tools = (
        getattr(turn_context, "disabled_tools", ()) if turn_context is not None else ()
    )
    if not raw_disabled_tools:
        return frozenset()
    valid_disabled, _, _ = _split_disabled(raw_disabled_tools)
    return frozenset(
        tool_id[len("skill:") :]
        for tool_id in valid_disabled
        if tool_id.startswith("skill:")
    )


def disabled_skill_refusal(
    skill_name: str, disabled_skills: frozenset[str]
) -> str | None:
    """Return the Inspector tool-override refusal message if ``skill_name`` is disabled."""
    if skill_name in disabled_skills:
        return (
            f"Skill '{skill_name}' is disabled for this chat — "
            "re-enable it in Inspector → Tools to run it."
        )
    return None


def _split_leading_word(text: str) -> tuple[str, str]:
    for index, character in enumerate(text):
        if character.isspace():
            return text[:index], text[index + 1 :]
    return text, ""


async def preflight_disabled_skill_refusal(
    controller: Any,
    provider_messages: Sequence[Mapping[str, Any]],
    turn_context: Any = None,
    *,
    invocation_source: str | None = None,
) -> str | None:
    """Refuse leading or embedded ``$skill`` mentions disabled for this session."""
    disabled_skills = disabled_skills_from_turn_context(turn_context)
    if (
        not disabled_skills
        or getattr(controller, "_skills_service", None) is None
        or not getattr(controller, "_skill_substitution_enabled", True)
    ):
        return None
    final_content: str | None = None
    for message in reversed(provider_messages):
        if message.get("role") == "user":
            raw_content = message.get("content")
            if isinstance(raw_content, str):
                final_content = raw_content
            break
    if final_content is None:
        return None
    source_content = final_content if invocation_source is None else invocation_source
    from .console_skill_resolver import (
        MENTION_SIGIL,
        find_embedded_mentions,
        resolve_skill_command,
    )

    if MENTION_SIGIL not in source_content:
        return None
    frozen_context = (
        getattr(turn_context, "skill_context_maximum", None) or {}
        if turn_context is not None
        else {}
    )
    context = (
        frozen_context
        if frozen_context.get("backend") == "local"
        else await controller._skills_service.get_context(mode="local")
    )
    detection_candidates = controller._skill_candidates_from_context(
        context
    ) + controller._skill_blocked_candidates_from_context(context)

    stripped_content = source_content.lstrip()
    if stripped_content.startswith(MENTION_SIGIL):
        word, rest = _split_leading_word(stripped_content)
        name = word[len(MENTION_SIGIL) :]
        if name:
            resolution = resolve_skill_command(name, rest, detection_candidates)
            if resolution.kind == "resolved":
                return disabled_skill_refusal(resolution.name, disabled_skills)

    names = frozenset(candidate.name for candidate in detection_candidates)
    for mention in find_embedded_mentions(source_content, names):
        if (refusal := disabled_skill_refusal(mention.name, disabled_skills)) is not None:
            return refusal
    return None


def session_tool_override_refusal(store: Any, session_id: str) -> str | None:
    """Return actionable Send refusal copy when session tool overrides block."""
    session = next((item for item in store.sessions() if item.id == session_id), None)
    if session is not None and session.tool_overrides.blocks_send:
        from .console_tool_overrides import tool_override_send_refusal_reason

        return (
            tool_override_send_refusal_reason(session.tool_overrides)
            or "Tool overrides are unavailable before sending."
        )
    return None


def narrow_composed_run_catalog(
    registry: Any,
    allowed_tools: tuple[str, ...],
    builtin_names: tuple[str, ...],
    local_names: tuple[str, ...],
    suppressed_mcp_names: tuple[str, ...],
    session_disabled_tools: Collection[str],
    pre_override_sink: list | None = None,
    *,
    mcp_provider: Any = None,
    canvas_provider: Any = None,
    preview_canvas_profile_snapshot: Any = None,
) -> tuple[tuple[str, ...], tuple[str, ...], tuple[str, ...]]:
    """Record pre-override memory inputs and narrow composed catalog tuples."""
    if pre_override_sink is not None:
        pre_override_sink.append((allowed_tools + suppressed_mcp_names, suppressed_mcp_names))
    if not session_disabled_tools:
        return allowed_tools, builtin_names, local_names
    allowed_tools, builtin_names, local_names, _, _ = narrow_catalog_names_by_disabled_tools(
        registry,
        allowed_tools,
        builtin_names,
        local_names,
        session_disabled_tools,
        mcp_provider=mcp_provider,
        canvas_provider=canvas_provider,
        preview_canvas_profile_snapshot=preview_canvas_profile_snapshot,
    )
    return allowed_tools, builtin_names, local_names


def narrow_first_request_cached_catalog(
    has_cached_catalog: bool,
    pre_override_sink: list,
    registry: Any,
    allowed_tools: tuple[str, ...],
    builtin_names: tuple[str, ...],
    local_names: tuple[str, ...],
    skill_names: frozenset[str],
    session_disabled_tools: Collection[str],
    *,
    mcp_provider: Any = None,
    canvas_provider: Any = None,
    preview_canvas_profile_snapshot: Any = None,
) -> tuple[tuple[str, ...], tuple[str, ...], tuple[str, ...], frozenset[str], tuple[str, ...], tuple[str, ...]]:
    """Resolve pre-override surface memory seeds and narrow cached catalogs."""
    pre_allowed_for_memory, pre_suppressed_mcp = (
        pre_override_sink[0] if pre_override_sink else (allowed_tools, ())
    )
    if has_cached_catalog and session_disabled_tools:
        allowed_tools, builtin_names, local_names, skill_names = narrow_catalog_and_skills_by_disabled_tools(
            registry,
            allowed_tools,
            builtin_names,
            local_names,
            skill_names,
            session_disabled_tools,
            mcp_provider=mcp_provider or registry,
            canvas_provider=canvas_provider,
            preview_canvas_profile_snapshot=preview_canvas_profile_snapshot,
        )
    return (
        allowed_tools,
        builtin_names,
        local_names,
        skill_names,
        pre_allowed_for_memory,
        pre_suppressed_mcp,
    )
