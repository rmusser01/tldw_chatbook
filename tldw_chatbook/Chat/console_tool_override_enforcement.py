"""Pure runtime-enforcement helpers for Console per-session ``disabled_tools``."""

from __future__ import annotations

from collections.abc import Collection, Mapping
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

    id_by_name = {entry.name: entry.id for entry in registry.list_catalog()}
    if canvas_provider is None and preview_canvas_profile_snapshot is not None:
        from tldw_chatbook.Agents.canvas_tool_provider import build_canvas_tool_catalog

        for entry in build_canvas_tool_catalog():
            id_by_name.setdefault(entry.name, entry.id)

    filtered_allowed = tuple(
        name
        for name in allowed_tools
        if id_by_name.get(name) not in valid_disabled
        and not (
            disabled_mcp_ids
            and mcp_hub_tool_id(mcp_provider, name) in disabled_mcp_ids
        )
        and not (name == SPAWN_TOOL_NAME and SPAWN_TOOL_NAME in disabled_runtime)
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
