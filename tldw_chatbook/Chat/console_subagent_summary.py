"""Pure sub-agent routing summary helpers for the Console Run Inspector."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

CONSOLE_INSPECTOR_CONFIGURE_SUBAGENTS_ID = "console-inspector-configure-subagents"
CONSOLE_INSPECTOR_CONFIGURE_SUBAGENTS_LABEL = "Configure sub-agents"


def _coerce_config_bool(value: Any, default: bool = False) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        norm = value.strip().lower()
        if norm in {"true", "1", "yes", "on"}:
            return True
        if norm in {"false", "0", "no", "off", ""}:
            return False
    return default


def subagent_routing_inspector_summary(
    app_config: Any,
) -> tuple[str | None, str]:
    """Derive a concise pre-send Sub-agents row ``(value, status)`` from ``app_config``.

    Pure and import-free so it stays off the Console boot-budget ratchet and
    performs zero disk or DB I/O. Returns ``(None, "ready")`` on stock chats
    where neither Full agent tools nor sub-agent routing is configured.
    """
    if not isinstance(app_config, Mapping) or not app_config:
        return None, "ready"
    tools_cfg = app_config.get("tools")
    agents_cfg = app_config.get("agents")
    console_cfg = app_config.get("console")
    tools_map = tools_cfg if isinstance(tools_cfg, Mapping) else {}
    agents_map = agents_cfg if isinstance(agents_cfg, Mapping) else {}
    console_map = console_cfg if isinstance(console_cfg, Mapping) else {}

    full_tools = _coerce_config_bool(tools_map.get("full_agent_tools_enabled"), False)
    default_provider = str(agents_map.get("subagent_default_provider") or "").strip()
    default_model = str(agents_map.get("subagent_default_model") or "").strip()
    override_enabled = _coerce_config_bool(
        agents_map.get("spawn_override_enabled"), False
    )
    raw_max_subagents = console_map.get("agent_max_subagents", 2)
    try:
        max_subagents = (
            int(raw_max_subagents)
            if not isinstance(raw_max_subagents, bool)
            else 2
        )
    except (TypeError, ValueError):
        max_subagents = 2

    has_routing = bool(default_provider or default_model or override_enabled)
    if not has_routing and not full_tools:
        return None, "ready"

    target = ""
    if default_provider:
        provider_label = default_provider
        resolved_model = default_model
        if default_provider.startswith("custom-ep:"):
            slug = default_provider[len("custom-ep:") :]
            custom_eps = app_config.get("custom_endpoints")
            entry = custom_eps.get(slug) if isinstance(custom_eps, Mapping) else None
            if isinstance(entry, Mapping):
                display = str(entry.get("display_name") or "").strip()
                if display:
                    provider_label = display
                if not resolved_model:
                    resolved_model = str(entry.get("model") or "").strip()
                    if not resolved_model:
                        models = entry.get("models")
                        if isinstance(models, (list, tuple)):
                            for candidate in models:
                                candidate_str = str(candidate or "").strip()
                                if candidate_str:
                                    resolved_model = candidate_str
                                    break
        elif not resolved_model:
            api_settings = app_config.get("api_settings")
            if isinstance(api_settings, Mapping):
                section = api_settings.get(default_provider)
                if not isinstance(section, Mapping) and default_provider == "mlx_lm":
                    section = api_settings.get("local_mlx_lm")
                if isinstance(section, Mapping):
                    resolved_model = str(section.get("model") or "").strip()
        target = (
            f"{provider_label} · {resolved_model}"
            if resolved_model
            else provider_label
        )

    if not full_tools:
        suffix = (
            f" · → {target}"
            if target
            else (" · ad-hoc" if override_enabled else "")
        )
        return f"Off (enable Full agent tools){suffix}", "blocked"

    if max_subagents <= 0:
        return "Disabled (0 helpers/run)", "blocked"

    if target:
        suffix = " · ad-hoc" if override_enabled else ""
        return f"→ {target}{suffix}", "ready"
    if override_enabled:
        return "Inherit chat · ad-hoc on", "ready"
    if default_model:
        return f"Inherit provider · {default_model}", "ready"
    return "Inherit chat model", "ready"


def append_subagent_inspector_entries(
    rows: list[Any],
    actions: list[Any],
    summary: str,
    status: str,
    *,
    row_cls: type[Any],
    action_cls: type[Any],
) -> None:
    """Append the optional Sub-agents inspector row and recovery action."""
    if not summary:
        return
    rows.append(row_cls("Sub-agents", summary, status=status))
    if status != "ready":
        actions.append(
            action_cls(
                widget_id=CONSOLE_INSPECTOR_CONFIGURE_SUBAGENTS_ID,
                label=CONSOLE_INSPECTOR_CONFIGURE_SUBAGENTS_LABEL,
                enabled=True,
            )
        )
