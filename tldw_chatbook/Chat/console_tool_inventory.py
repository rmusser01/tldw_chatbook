"""Pure off-loop Console tool inventory projection and lazy schema sizing."""

from __future__ import annotations

import asyncio
from collections.abc import Callable, Collection, Mapping, Sequence
from contextlib import contextmanager
import dataclasses
from dataclasses import dataclass
from enum import Enum
import inspect
import json
import os
from pathlib import Path
from typing import Any, Iterator, Literal

from loguru import logger

from tldw_chatbook.Backup_Recovery.bootstrap import RecoveryRequired
from tldw_chatbook.Chat.console_ephemeral import tool_blocked_reason
from tldw_chatbook.Chat.console_tool_overrides import (
    NON_TOGGLEABLE_TOOL_IDS,
    ConsoleSessionToolOverrides,
    ToolOverrideReadStatus,
    mcp_canonical_tool_id,
)
from tldw_chatbook.MCP.permission_store import (
    BUILTIN_TOOL_SERVER_KEY,
    EffectiveToolState,
    GatedToolRef,
    resolve_builtin_state,
    resolve_effective_state,
)
from tldw_chatbook.MCP.readiness import BUILTIN_SERVER_KEY

#: Fixed group IDs in display order.
GROUP_ID_LOCAL = "local"
GROUP_ID_BUILTIN = "builtin"
GROUP_ID_RUNTIME = "runtime"
GROUP_ID_SKILL = "skill"
CORRUPT_OVERRIDES_WARNING = (
    "Stored session tool overrides are corrupt; recovery required."
)

_DISCONNECTED_MCP_NOTICE = "Not connected — connect in Settings → Tools & MCP"
_DEGRADED_GROUP_NOTICE = "Unavailable — retry"
_AGENT_TOOLS_OFF_DETAIL = "Agent tools are turned off for this mode."
_KILL_SWITCH_DETAIL = "Global MCP tool kill switch is active."
#: TASK-47862: each names the control that fixes it; the tool-details modal's
#: Settings button opens that workspace there.
NO_FOLDER_LOCK_DETAIL = "No folder is bound to this chat's workspace. Folders belong to a named workspace: add or create one in Settings ▸ Workspaces."
READ_ONLY_LOCK_DETAIL = "This workspace's folders are read-only. Press Allow write on one in Settings ▸ Workspaces."
_LIGHT_SURFACE_DETAIL = "Requires Full agent tools (Settings → Tools & MCP)."
_PERMISSION_DENY_DETAIL = "Set to Off in Settings → Tools & MCP permissions."
_PERSONA_DENY_DETAIL = "Disallowed by this workspace's persona policy."

_MUTATING_LOCAL_PATH_TOOLS: frozenset[str] = frozenset(
    {"fs_write", "fs_edit", "fs_patch", "fs_delete", "fs_mkdir"}
)

_CJK_RANGES: tuple[tuple[int, int], ...] = (
    (0x3000, 0x303F),
    (0x3040, 0x30FF),
    (0x3400, 0x4DBF),
    (0x4E00, 0x9FFF),
    (0xAC00, 0xD7AF),
    (0xF900, 0xFAFF),
    (0xFF00, 0xFFEF),
)


class ToolLockReason(Enum):
    """Non-session lock reason preventing a tool from running in this chat."""

    EPHEMERAL_SESSION = "ephemeral_session"
    KILL_SWITCH = "kill_switch"
    AGENT_TOOLS_DISABLED = "agent_tools_disabled"
    CONFIG_GATE_OFF = "config_gate_off"
    NO_ADMITTED_ROOTS = "no_admitted_roots"
    READ_ONLY_BINDING = "read_only_binding"
    SHELL_NOT_ARMED = "shell_not_armed"
    LIGHT_SURFACE = "light_surface"
    MCP_DISCONNECTED = "mcp_disconnected"
    SHADOWED_BY_PROVIDER = "shadowed_by_provider"
    PERMISSION_DENY = "permission_deny"
    PERSONA_POLICY_DENY = "persona_policy_deny"


#: TASK-47862: locks fixed in Settings ▸ Workspaces, mapped to the Settings
#: deep-link ``focus`` key (``workspace_folder_bindings.FOCUS_*``).
WORKSPACE_FOLDER_LOCK_FOCUS: dict[ToolLockReason, str] = {
    ToolLockReason.NO_ADMITTED_ROOTS: "add_folder",
    ToolLockReason.READ_ONLY_BINDING: "allow_write",
}


@dataclass(frozen=True, slots=True)
class ConsoleToolItem:
    """Single tool row projected for the Console Inspector Tools section."""

    canonical_id: str
    display_name: str
    group_id: str
    source_label: str
    session_disabled: bool = False
    lock_reason: ToolLockReason | None = None
    lock_detail: str | None = None
    settings_editable: bool = False
    is_plumbing: bool = False
    permission_verdict: Literal["allow", "ask", "deny", "unknown"] = "unknown"
    permission_origin: str = ""
    risk_tags: tuple[str, ...] = ()
    admitted_roots: tuple[str, ...] = ()
    description: str = ""
    input_schema: Mapping[str, Any] | None = None

    @property
    def availability(
        self,
    ) -> Literal["plumbing", "locked", "disabled_by_session", "enabled"]:
        """Effective visual availability state (plumbing > locked > override > enabled)."""
        if self.is_plumbing:
            return "plumbing"
        if self.lock_reason is not None:
            return "locked"
        return "disabled_by_session" if self.session_disabled else "enabled"


@dataclass(frozen=True, slots=True)
class ConsoleToolGroup:
    """Collapsible provider/source group inside the Inspector Tools section."""

    group_id: str
    title: str
    items: tuple[ConsoleToolItem, ...] = ()
    empty_notice: str | None = None
    degraded_notice: str | None = None


@dataclass(frozen=True, slots=True)
class ConsoleToolInventorySnapshot:
    """Immutable snapshot of projected Console tools and session overrides."""

    status: Literal["pending", "ready", "partial", "unavailable"]
    surface_banner: str = ""
    groups: tuple[ConsoleToolGroup, ...] = ()
    active_count: int = 0
    toggleable_count: int = 0
    override_count: int = 0
    stale_override_count: int = 0
    override_read_status: ToolOverrideReadStatus = ToolOverrideReadStatus.ABSENT
    save_error: str | None = None
    warnings: tuple[str, ...] = ()

    def apply_overrides(
        self, overrides: ConsoleSessionToolOverrides
    ) -> ConsoleToolInventorySnapshot:
        """Return a new snapshot with ``overrides`` applied optimistically in memory."""
        return apply_overrides_to_snapshot(self, overrides)


def format_mcp_server_group_title(server_key: str) -> str:
    """Format a user-facing MCP group header from a canonical MCP server key.

    Args:
        server_key: MCP server identifier such as ``builtin:tldw_chatbook``
            or ``local:image-mcp``.

    Returns:
        Clean group title prefixed with ``MCP — ``.
    """
    if server_key == BUILTIN_SERVER_KEY:
        return "MCP — Built-in Server"
    if ":" in server_key:
        return f"MCP — {server_key.split(':', 1)[1]}"
    return f"MCP — {server_key}"


def _degraded_prefixes_for_groups(groups: Sequence[ConsoleToolGroup]) -> tuple[str, ...]:
    """Return canonical ID prefixes whose inventory source degraded."""
    prefixes: list[str] = []
    for group in groups:
        if group.degraded_notice is None:
            continue
        if group.group_id == GROUP_ID_LOCAL:
            prefixes.extend(("local:", "raw_shell:", "virtual_cli:"))
        elif group.group_id == GROUP_ID_BUILTIN:
            prefixes.extend(
                (
                    "builtin:",
                    "library:",
                    "library_rag:",
                    "canvas:",
                    "personal-context:",
                    "profile:",
                    "code_review:",
                    "archive_recovery:",
                )
            )
        elif group.group_id == GROUP_ID_RUNTIME:
            prefixes.append("runtime:")
        elif group.group_id == GROUP_ID_SKILL:
            prefixes.append("skill:")
        elif group.group_id.startswith("mcp"):
            if group.group_id == "mcp":
                prefixes.extend(("mcp:", "plugin_mcp:"))
            else:
                prefixes.append(f"{group.group_id}::")
    return tuple(prefixes)


def apply_overrides_to_snapshot(
    snapshot: ConsoleToolInventorySnapshot,
    overrides: ConsoleSessionToolOverrides,
) -> ConsoleToolInventorySnapshot:
    """Recompute per-item ``session_disabled`` and summary counts without I/O.

    Preserves each item's ``lock_reason`` orthogonally and leaves plumbing
    entries enabled/immutable.

    Args:
        snapshot: Existing tool inventory snapshot.
        overrides: Session override snapshot to project onto ``snapshot``.

    Returns:
        Updated :class:`ConsoleToolInventorySnapshot`.
    """
    disabled_ids = overrides.disabled_tools
    updated_groups: list[ConsoleToolGroup] = []
    known_ids: set[str] = set()
    active_count = 0
    toggleable_count = 0

    for group in snapshot.groups:
        updated_items: list[ConsoleToolItem] = []
        for item in group.items:
            known_ids.add(item.canonical_id)
            target_disabled = False if item.is_plumbing else (item.canonical_id in disabled_ids)
            updated_item = (
                dataclasses.replace(item, session_disabled=target_disabled)
                if item.session_disabled != target_disabled
                else item
            )
            if not updated_item.is_plumbing and updated_item.lock_reason is None:
                toggleable_count += 1
                if not updated_item.session_disabled:
                    active_count += 1
            updated_items.append(updated_item)
        updated_groups.append(dataclasses.replace(group, items=tuple(updated_items)))

    groups_tuple = tuple(updated_groups)
    if snapshot.status == "unavailable":
        stale_count = 0
    else:
        degraded_prefixes = (
            _degraded_prefixes_for_groups(groups_tuple)
            if snapshot.status == "partial"
            else ()
        )
        stale_count = sum(
            1
            for tool_id in disabled_ids
            if tool_id not in known_ids
            and not any(tool_id.startswith(prefix) for prefix in degraded_prefixes)
        )

    return dataclasses.replace(
        snapshot,
        groups=groups_tuple,
        active_count=active_count,
        toggleable_count=toggleable_count,
        override_count=len(disabled_ids),
        stale_override_count=stale_count,
        override_read_status=overrides.read_status,
    )


def _fallback_char_tokens(text: str) -> int:
    """Return a conservative character-weighted token estimate for ``text``."""
    if not text:
        return 0
    cjk = 0
    if not text.isascii():
        for ch in text:
            code = ord(ch)
            if any(lo <= code <= hi for lo, hi in _CJK_RANGES):
                cjk += 1
    ascii_other = len(text) - cjk
    return max(1, int((ascii_other * 0.25 + cjk * 1.0) * 1.2))


def estimate_tool_schema_tokens(
    item: ConsoleToolItem,
    *,
    tokenizer_fn: Callable[[str], int] | None = None,
) -> tuple[int, bool]:
    """Lazily estimate token cost for a single tool's description and schema.

    Args:
        item: Tool row whose metadata/schema to serialize on demand.
        tokenizer_fn: Optional warmed callable mapping serialized schema JSON
            to an exact token count.

    Returns:
        ``(tokens, is_estimated)`` where ``is_estimated`` is ``False`` only
        when ``tokenizer_fn`` succeeded.
    """
    payload = json.dumps(
        {
            "name": item.display_name,
            "description": item.description or "",
            "parameters": dict(item.input_schema) if item.input_schema is not None else {},
        },
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    )
    if tokenizer_fn is not None:
        try:
            counted = int(tokenizer_fn(payload))
            if counted >= 0:
                return max(1, counted), False
        except Exception:  # noqa: BLE001 -- degrade to fallback estimate on tokenizer error
            logger.debug("Single-tool schema tokenizer failed; falling back to estimate.")
    return _fallback_char_tokens(payload), True


@contextmanager
def _producer_operation(service: Any | None) -> Iterator[None]:
    """Enter ADR-126 ``_producer_lifetime.operation()`` when exposed by ``service``."""
    lifetime = getattr(service, "_producer_lifetime", None)
    operation = getattr(lifetime, "operation", None)
    if callable(operation):
        with operation():
            yield
    else:
        yield


def _safe_verdict(raw_state: str) -> Literal["allow", "ask", "deny", "unknown"]:
    if raw_state in ("allow", "ask", "deny"):
        return raw_state
    return "unknown"


def _first_lock(
    *checks: tuple[bool, ToolLockReason, str | None, bool],
    default_editable: bool = True,
) -> tuple[ToolLockReason | None, str | None, bool]:
    """Return the first triggered lock ``(reason, detail, settings_editable)``."""
    for triggered, reason, detail, editable in checks:
        if triggered:
            return reason, detail, editable
    return None, None, default_editable


def _make_item(
    *,
    canonical_id: str,
    display_name: str,
    group_id: str,
    source_label: str,
    eff_state: EffectiveToolState,
    disabled_tools: frozenset[str],
    lock: tuple[ToolLockReason | None, str | None, bool],
    description: str,
    input_schema: Mapping[str, Any] | None,
    risk_tags: tuple[str, ...] = (),
    admitted_roots: tuple[str, ...] = (),
    is_plumbing: bool = False,
) -> ConsoleToolItem:
    lock_reason, lock_detail, settings_editable = lock
    return ConsoleToolItem(
        canonical_id=canonical_id,
        display_name=display_name,
        group_id=group_id,
        source_label=source_label,
        session_disabled=False if is_plumbing else (canonical_id in disabled_tools),
        lock_reason=lock_reason,
        lock_detail=lock_detail,
        settings_editable=settings_editable,
        is_plumbing=is_plumbing,
        permission_verdict="allow" if is_plumbing else _safe_verdict(eff_state.state),
        permission_origin="plumbing" if is_plumbing else eff_state.origin,
        risk_tags=risk_tags,
        admitted_roots=admitted_roots,
        description=description,
        input_schema=input_schema,
    )


def _tool_gate_flag(
    tools_cfg: Mapping[str, Any] | None,
    key: str,
    default: bool,
) -> bool:
    from tldw_chatbook.config import coerce_bool_setting, get_cli_setting

    if tools_cfg is not None and key in tools_cfg:
        return coerce_bool_setting(tools_cfg.get(key), default)
    return coerce_bool_setting(get_cli_setting("tools", key, default), default)


def _console_gate_flag(
    console_cfg: Mapping[str, Any] | None,
    key: str,
    default: bool,
) -> bool:
    from tldw_chatbook.config import coerce_bool_setting, get_cli_setting

    if console_cfg is not None and key in console_cfg:
        return coerce_bool_setting(console_cfg.get(key), default)
    return coerce_bool_setting(get_cli_setting("console", key, default), default)


def _format_surface_banner(
    *,
    agent_tools_enabled: bool,
    full_surface: bool,
    ephemeral: bool,
    admitted_roots: Sequence[str] | None = (),
    any_write_binding: bool,
    workspace_banner: str | None,
) -> str:
    roots = tuple(admitted_roots or ())
    if not agent_tools_enabled:
        return "Agent tools off"
    if workspace_banner:
        ws_part = workspace_banner
    elif roots:
        mode = "rw" if any_write_binding else "ro"
        if len(roots) == 1:
            ws_part = f"Local: {roots[0]} ({mode})"
        else:
            ws_part = f"Local: {len(roots)} folders ({mode})"
    else:
        ws_part = "Private scratch"
    banner = f"{ws_part} · {'Full' if full_surface else 'Light'}"
    return f"{banner} · Temporary" if ephemeral else banner


def _capture_mcp_sources(
    service: Any | None,
    *,
    capture_catalog: bool = False,
) -> tuple[Any | None, bool]:
    """Capture stock MCP source receivers + identities when running on stock service."""
    if service is None:
        return None, False
    from tldw_chatbook.MCP import console_snapshot

    try:
        if capture_catalog and console_snapshot.standard_console_catalog_sources(
            service
        ):
            return (
                console_snapshot._CapturedSources(service, capture_catalog=True),
                False,
            )
        if console_snapshot.standard_console_sources(service):
            return (
                console_snapshot._CapturedSources(service, capture_catalog=False),
                False,
            )
    except RecoveryRequired:
        return None, True
    return None, False


def _read_mcp_and_permission_state(
    service: Any | None,
    *,
    permission_payload: Mapping[str, Any] | None,
    kill_switch: bool | None,
    mcp_records: Sequence[Mapping[str, Any]] | None,
    mcp_builtin_inventory: Mapping[str, Any] | None,
    mcp_error: str | None,
    captured_sources: Any | None = None,
) -> tuple[
    bool,
    dict[str, Any],
    list[dict[str, Any]],
    dict[str, Any] | None,
    str | None,
    bool,
]:
    """Read kill switch, permission payload, external servers, and built-in inventory."""
    from tldw_chatbook.MCP import console_snapshot

    resolved_kill_switch = bool(kill_switch) if kill_switch is not None else False
    resolved_payload = dict(permission_payload) if permission_payload is not None else {}
    resolved_records = (
        [dict(row) for row in mcp_records] if mcp_records is not None else []
    )
    resolved_builtin_inv = (
        dict(mcp_builtin_inventory) if mcp_builtin_inventory is not None else None
    )
    resolved_mcp_error = mcp_error
    permission_unreadable = bool(
        service is None and resolved_mcp_error is not None and permission_payload is None
    )

    if service is None:
        return (
            resolved_kill_switch,
            resolved_payload,
            resolved_records,
            resolved_builtin_inv,
            resolved_mcp_error,
            permission_unreadable,
        )

    try:
        with _producer_operation(service):
            if captured_sources is not None:
                captured_sources.require_current()

            if permission_payload is None:
                if captured_sources is not None:
                    try:
                        loaded = captured_sources.read_permission_payload()
                        captured_sources.require_current()
                        if isinstance(loaded, Mapping):
                            resolved_payload = dict(loaded)
                    except RecoveryRequired:
                        raise
                    except Exception:  # noqa: BLE001 -- fail closed permission state
                        permission_unreadable = True
                else:
                    store = getattr(service, "permission_store", None)
                    load_fn = getattr(store, "load", None)
                    if callable(load_fn):
                        try:
                            loaded = load_fn()
                            if isinstance(loaded, Mapping):
                                resolved_payload = dict(loaded)
                        except Exception:  # noqa: BLE001 -- fail closed permission state
                            permission_unreadable = True

            if kill_switch is None:
                if (
                    captured_sources is not None
                    and permission_payload is None
                    and not permission_unreadable
                ):
                    resolved_kill_switch = bool(
                        resolved_payload.get("kill_switch", False)
                    )
                else:
                    getter = getattr(service, "get_kill_switch", None)
                    if callable(getter):
                        try:
                            resolved_kill_switch = bool(getter())
                            if captured_sources is not None:
                                captured_sources.require_current()
                        except RecoveryRequired:
                            raise
                        except Exception:  # noqa: BLE001 -- fail closed when live switch read fails
                            resolved_kill_switch = True

            local_service = getattr(service, "local_service", None)
            if mcp_records is None and resolved_mcp_error is None:
                if captured_sources is not None:
                    try:
                        captured_sources.require_current()
                        captured_sources.local._require_allowed(
                            "mcp.external_profiles.list.local"
                        )
                        bundle, receipt = console_snapshot._checked_read(
                            captured_sources.store,
                            lambda: captured_sources.catalog_reader(
                                _captured_load=captured_sources.store_loader
                            ),
                        )
                        captured_sources.require_current()
                        if receipt != captured_sources.store_identity:
                            raise RecoveryRequired("mcp_source_selection_changed")
                        catalog = [
                            {
                                **profile,
                                "discovery_snapshot": bundle["discovery_snapshots"].get(
                                    str(profile["profile_id"]).strip()
                                ),
                            }
                            for profile in bundle["profiles"]
                        ]
                        client = getattr(captured_sources.local, "client", None)
                        active_sessions = (
                            getattr(client, "sessions", {})
                            if client is not None
                            else {}
                        )
                        projector = captured_sources.method_bindings["local.projection"]
                        resolved_records = [
                            dict(row)
                            for row in (
                                projector(catalog, active_sessions=active_sessions) or ()
                            )
                            if isinstance(row, Mapping)
                        ]
                        captured_sources.require_current()
                    except RecoveryRequired:
                        raise
                    except Exception as exc:  # noqa: BLE001 -- partial degradation
                        logger.warning(
                            "Inspector captured MCP external server read failed (exception_type={})",
                            type(exc).__name__,
                        )
                        resolved_mcp_error = _DEGRADED_GROUP_NOTICE
                else:
                    ext_fn = getattr(local_service, "get_external_servers", None)
                    if callable(ext_fn):
                        try:
                            resolved_records = [
                                dict(row)
                                for row in (ext_fn() or ())
                                if isinstance(row, Mapping)
                            ]
                        except Exception as exc:  # noqa: BLE001 -- partial degradation
                            logger.warning(
                                "Inspector MCP external server read failed (exception_type={})",
                                type(exc).__name__,
                            )
                            resolved_mcp_error = _DEGRADED_GROUP_NOTICE

            if (
                mcp_builtin_inventory is None
                and resolved_mcp_error is None
                and (captured_sources is not None or local_service is not None)
            ):
                inv_fn = (
                    captured_sources.inventory_reader
                    if captured_sources is not None
                    else getattr(local_service, "get_inventory", None)
                )
                if callable(inv_fn):
                    try:
                        if captured_sources is not None:
                            captured_sources.require_current()
                        inv = inv_fn()
                        if captured_sources is not None:
                            captured_sources.require_current()
                        if isinstance(inv, Mapping):
                            resolved_builtin_inv = dict(inv)
                    except RecoveryRequired:
                        raise
                    except Exception as exc:  # noqa: BLE001 -- partial degradation
                        logger.warning(
                            "Inspector MCP built-in inventory read failed (exception_type={})",
                            type(exc).__name__,
                        )
                        resolved_mcp_error = _DEGRADED_GROUP_NOTICE
    except (RecoveryRequired, Exception) as exc:  # noqa: BLE001 -- partial degradation
        if not isinstance(exc, RecoveryRequired):
            logger.warning(
                "Inspector MCP lifetime read failed (exception_type={})",
                type(exc).__name__,
            )
        resolved_mcp_error = _DEGRADED_GROUP_NOTICE
        permission_unreadable = permission_payload is None

    return (
        resolved_kill_switch,
        resolved_payload,
        resolved_records,
        resolved_builtin_inv,
        resolved_mcp_error,
        permission_unreadable,
    )


def _resolve_hub_states(
    service: Any | None,
    payload: Mapping[str, Any],
    hub_tools: Sequence[Any],
    *,
    profile_id: str,
    permission_unreadable: bool,
    captured_sources: Any | None = None,
) -> dict[tuple[str, str], EffectiveToolState]:
    """Resolve permission verdicts reusing ``service.effective_tool_states``."""
    if not hub_tools:
        return {}
    if permission_unreadable:
        return {
            (tool.server_key, tool.name): EffectiveToolState(
                state="unknown", origin="unavailable"
            )
            for tool in hub_tools
        }
    if service is not None:
        if captured_sources is not None:
            try:
                with _producer_operation(service):
                    captured_sources.require_current()
                    resolved = captured_sources.permission_call(
                        lambda owner: captured_sources.effective_reader(
                            list(hub_tools),
                            profile_id=profile_id,
                            _captured_permission_store=owner,
                            _captured_execution_log=captured_sources.log_owner,
                        )
                    )
                    captured_sources.require_current()
                    return dict(resolved)
            except RecoveryRequired:
                return {
                    (tool.server_key, tool.name): EffectiveToolState(
                        state="unknown", origin="unavailable"
                    )
                    for tool in hub_tools
                }
            except Exception as exc:  # noqa: BLE001 -- fall back cleanly to store payload
                logger.debug(
                    "captured effective_tool_states fallback to resolve_effective_state (type={})",
                    type(exc).__name__,
                )
        effective_fn = getattr(service, "effective_tool_states", None)
        if callable(effective_fn):
            try:
                with _producer_operation(service):
                    return dict(effective_fn(list(hub_tools), profile_id=profile_id))
            except RecoveryRequired:
                return {
                    (tool.server_key, tool.name): EffectiveToolState(
                        state="unknown", origin="unavailable"
                    )
                    for tool in hub_tools
                }
            except Exception as exc:  # noqa: BLE001 -- fall back cleanly to store payload
                logger.debug(
                    "effective_tool_states fallback to resolve_effective_state (type={})",
                    type(exc).__name__,
                )
    return {
        (tool.server_key, tool.name): resolve_effective_state(
            dict(payload), tool, profile_id=profile_id
        )
        for tool in hub_tools
    }


def _apply_persona_policy(
    tool_name: str,
    *,
    rule_kind: str,
    state: EffectiveToolState,
    persona_policy: Any,
) -> tuple[bool, EffectiveToolState]:
    """Apply persona narrowing + confirmation floor cleanly."""
    from tldw_chatbook.Agents.persona_policy import (
        evaluate_tool_policy,
        persona_floor_state,
    )

    if not getattr(persona_policy, "kinds", None):
        return True, state
    verdict = evaluate_tool_policy(
        persona_policy, rule_kind=rule_kind, tool_name=tool_name
    )
    if rule_kind == "mcp_tool":
        floored = persona_floor_state(state, persona_policy, tool_name)
    elif verdict.requires_confirmation and state.state == "allow":
        floored = EffectiveToolState(state="ask", origin="persona_policy")
    else:
        floored = state
    return verdict.advertised, floored


def _safe_cwd_root() -> Path:
    cwd = Path(os.path.abspath("."))
    return cwd if cwd.exists() else Path("/tmp")


def _supplemental_local_specs() -> dict[str, tuple[str, dict[str, Any], tuple[str, ...]]]:
    """Public fallback metadata for gated-off local tools (ask_user, deep search, characters)."""
    from tldw_chatbook.Agents.ask_user_questions import (
        ASK_USER_DESCRIPTION,
        ASK_USER_PARAMETERS,
    )

    try:
        from tldw_chatbook.Tools.web_tool_impls import SEARCH_ENGINES

        engines = list(SEARCH_ENGINES)
    except Exception:  # noqa: BLE001
        engines = ["duckduckgo"]
    try:
        from tldw_chatbook.Tools.character_tool_service import EDITABLE_FIELDS

        fields = list(EDITABLE_FIELDS)
    except Exception:  # noqa: BLE001
        fields = ["name", "description", "personality", "scenario", "first_mes", "tags"]

    return {
        "ask_user": (ASK_USER_DESCRIPTION, ASK_USER_PARAMETERS, ()),
        "web_deep_search": (
            "Multi-query web research with synthesis and citations.",
            {
                "type": "object",
                "properties": {
                    "question": {"type": "string", "description": "The research question."},
                    "engine": {"type": "string", "enum": engines},
                    "max_results": {"type": "integer", "minimum": 1},
                },
                "required": ["question"],
            },
            (),
        ),
        "character_search": (
            "Search or list the user's local character cards.",
            {
                "type": "object",
                "properties": {
                    "query": {"type": "string"},
                    "limit": {"type": "integer", "minimum": 1, "maximum": 25},
                    "offset": {"type": "integer", "minimum": 0},
                },
                "additionalProperties": False,
            },
            (),
        ),
        "character_get": (
            "Read one local character card's editable fields.",
            {
                "type": "object",
                "properties": {
                    "id": {"type": "integer", "minimum": 1},
                    "field": {"type": "string", "enum": fields},
                    "offset": {"type": "integer", "minimum": 0},
                },
                "required": ["id"],
                "additionalProperties": False,
            },
            (),
        ),
        "character_save": (
            "Create or update a local character card after user confirmation.",
            {
                "type": "object",
                "properties": {
                    "id": {"type": "integer", "minimum": 1},
                    "expected_version": {"type": "integer", "minimum": 1},
                },
                "additionalProperties": False,
            },
            ("mutates",),
        ),
    }


def _build_local_group(
    *,
    service: Any | None,
    captured_sources: Any | None = None,
    permission_payload: Mapping[str, Any],
    permission_unreadable: bool,
    profile_id: str,
    persona_policy: Any,
    disabled_tools: frozenset[str],
    agent_tools_enabled: bool,
    ephemeral: bool,
    kill_switch: bool,
    full_surface: bool,
    local_tools_enabled: bool,
    tools_config: Mapping[str, Any] | None,
    admitted_roots: Sequence[str] | None = (),
    any_write_binding: bool,
    raw_shell_permitted: bool,
    raw_shell_armed: bool,
    local_error: str | None,
) -> tuple[ConsoleToolGroup, set[str], bool]:
    """Build Group 1 (Workspace / Local) and return known local names + degradation flag."""
    if local_error is not None:
        return (
            ConsoleToolGroup(
                group_id=GROUP_ID_LOCAL,
                title="Workspace / Local",
                items=(),
                degraded_notice=_DEGRADED_GROUP_NOTICE,
            ),
            set(),
            True,
        )

    from tldw_chatbook.Agents.local_tool_provider import (
        ASK_USER_DEFAULT_ENABLED,
        ASK_USER_GATE_KEY,
        CHARACTER_TOOLS_DEFAULT_ENABLED,
        CHARACTER_TOOLS_GATE_KEY,
        LOCAL_SERVER_KEY,
        LOCAL_SERVER_LABEL,
        PATH_AUTHORITY_TOOL_NAMES,
        WEB_DEEP_SEARCH_GATE_KEY,
        LocalToolProvider,
    )
    from tldw_chatbook.Agents.plain_chat_tool_surface import LIGHT_SURFACE_LOCAL_OPT_INS
    from tldw_chatbook.Agents.raw_shell_tool_provider import (
        RAW_SHELL_TOOL_NAME,
        RawShellToolProvider,
        raw_shell_schema,
        resolve_raw_shell_state,
    )
    from tldw_chatbook.Agents.session_todo_store import SessionTodoStore
    from tldw_chatbook.Agents.virtual_cli_provider import (
        VIRTUAL_CLI_TOOL_NAME,
        VirtualCliProvider,
    )
    from tldw_chatbook.MCP.hub_tool_catalog import HubTool

    root_aliases = tuple(admitted_roots or ())
    no_roots = len(root_aliases) == 0

    try:
        provider_root = _safe_cwd_root()
        local_provider = LocalToolProvider(
            workspace_root=provider_root,
            todo_store=SessionTodoStore(),
            ask_user=lambda _questions: {},
        )
        vcli_provider = VirtualCliProvider(workspace_root=provider_root)
    except Exception as exc:  # noqa: BLE001 -- partial degradation
        logger.warning(
            "Inspector local provider projection failed (exception_type={})",
            type(exc).__name__,
        )
        return (
            ConsoleToolGroup(
                group_id=GROUP_ID_LOCAL,
                title="Workspace / Local",
                items=(),
                degraded_notice=_DEGRADED_GROUP_NOTICE,
            ),
            set(),
            True,
        )

    hub_by_key: dict[tuple[str, str], HubTool] = {}
    spec_entries: list[tuple[str, str, Mapping[str, Any] | None, tuple[str, ...]]] = []
    seen_local_names: set[str] = set()

    for entry in local_provider.list_catalog():
        schema = local_provider.load_schema(entry.id)
        hub = local_provider.hub_tool_for(entry.name)
        hub_by_key[(hub.server_key, hub.name)] = hub
        spec_entries.append((entry.name, schema.description, schema.parameters, hub.tags))
        seen_local_names.add(entry.name)

    for supp_name, (supp_desc, supp_schema, supp_tags) in _supplemental_local_specs().items():
        if supp_name in seen_local_names:
            continue
        hub = HubTool(
            server_key=LOCAL_SERVER_KEY,
            server_label=LOCAL_SERVER_LABEL,
            source="local",
            name=supp_name,
            description=supp_desc,
            input_schema=supp_schema,
            tags=supp_tags,
            stale=False,
            executable=True,
        )
        hub_by_key[(hub.server_key, hub.name)] = hub
        spec_entries.append((supp_name, supp_desc, supp_schema, supp_tags))
        seen_local_names.add(supp_name)

    raw_shell_hub = RawShellToolProvider.hub_tool()
    hub_by_key[(raw_shell_hub.server_key, raw_shell_hub.name)] = raw_shell_hub
    vcli_hubs = list(vcli_provider.hub_tools())
    for hub in vcli_hubs:
        hub_by_key[(hub.server_key, hub.name)] = hub

    states = _resolve_hub_states(
        service,
        permission_payload,
        list(hub_by_key.values()),
        profile_id=profile_id,
        permission_unreadable=permission_unreadable,
        captured_sources=captured_sources,
    )

    local_gate_checks = {
        "ask_user": (
            _tool_gate_flag(tools_config, ASK_USER_GATE_KEY, ASK_USER_DEFAULT_ENABLED),
            f"Turned off in Settings ([tools] {ASK_USER_GATE_KEY}).",
        ),
        "web_deep_search": (
            _tool_gate_flag(tools_config, WEB_DEEP_SEARCH_GATE_KEY, False),
            f"Opt-in disabled in Settings ([tools] {WEB_DEEP_SEARCH_GATE_KEY}).",
        ),
    }
    character_tools_on = _tool_gate_flag(
        tools_config, CHARACTER_TOOLS_GATE_KEY, CHARACTER_TOOLS_DEFAULT_ENABLED
    )
    local_master_detail = (
        "Local tools master switch ([console] local_tools_enabled) is Off."
    )

    items: list[ConsoleToolItem] = []
    known_names: set[str] = set()

    for name, desc, schema_dict, tags in spec_entries:
        known_names.add(name)
        is_path_tool = name in PATH_AUTHORITY_TOOL_NAMES
        raw_state = (
            EffectiveToolState(state="allow", origin="gate_exempt")
            if name == "ask_user"
            else states.get(
                (LOCAL_SERVER_KEY, name),
                EffectiveToolState(state="ask", origin="global_default"),
            )
        )
        persona_ok, eff_state = _apply_persona_policy(
            name, rule_kind="mcp_tool", state=raw_state, persona_policy=persona_policy
        )
        specific_gate = local_gate_checks.get(
            name,
            (character_tools_on, f"Turned off in Settings ([tools] {CHARACTER_TOOLS_GATE_KEY}).")
            if name.startswith("character_")
            else (True, ""),
        )
        eph_reason = tool_blocked_reason(name, source="local", ephemeral=ephemeral)
        lock = _first_lock(
            (not agent_tools_enabled, ToolLockReason.AGENT_TOOLS_DISABLED, _AGENT_TOOLS_OFF_DETAIL, False),
            (eph_reason is not None, ToolLockReason.EPHEMERAL_SESSION, eph_reason, False),
            (kill_switch, ToolLockReason.KILL_SWITCH, _KILL_SWITCH_DETAIL, True),
            (not local_tools_enabled, ToolLockReason.CONFIG_GATE_OFF, local_master_detail, True),
            (not specific_gate[0], ToolLockReason.CONFIG_GATE_OFF, specific_gate[1], True),
            (is_path_tool and no_roots, ToolLockReason.NO_ADMITTED_ROOTS, NO_FOLDER_LOCK_DETAIL, False),
            (
                is_path_tool
                and name in _MUTATING_LOCAL_PATH_TOOLS
                and bool(root_aliases)
                and not any_write_binding,
                ToolLockReason.READ_ONLY_BINDING,
                READ_ONLY_LOCK_DETAIL,
                False,
            ),
            (
                not full_surface and name != "ask_user" and name not in LIGHT_SURFACE_LOCAL_OPT_INS,
                ToolLockReason.LIGHT_SURFACE,
                _LIGHT_SURFACE_DETAIL,
                True,
            ),
            (eff_state.state == "deny" and name != "ask_user", ToolLockReason.PERMISSION_DENY, _PERMISSION_DENY_DETAIL, True),
            (not persona_ok, ToolLockReason.PERSONA_POLICY_DENY, _PERSONA_DENY_DETAIL, False),
        )
        items.append(
            _make_item(
                canonical_id=f"local:{name}",
                display_name=name,
                group_id=GROUP_ID_LOCAL,
                source_label="Local",
                eff_state=eff_state,
                disabled_tools=disabled_tools,
                lock=lock,
                risk_tags=tuple(tags),
                admitted_roots=root_aliases if is_path_tool else (),
                description=desc,
                input_schema=schema_dict,
            )
        )

    # raw_shell:shell_exec (permitted in Light surface once armed)
    known_names.add(RAW_SHELL_TOOL_NAME)
    rs_raw = states.get(
        (raw_shell_hub.server_key, raw_shell_hub.name),
        EffectiveToolState(state="ask", origin="global_default"),
    )
    rs_clamped = EffectiveToolState(state=resolve_raw_shell_state(rs_raw), origin=rs_raw.origin)
    rs_persona_ok, rs_eff = _apply_persona_policy(
        RAW_SHELL_TOOL_NAME, rule_kind="mcp_tool", state=rs_clamped, persona_policy=persona_policy
    )
    rs_schema = raw_shell_schema(f"raw_shell:{RAW_SHELL_TOOL_NAME}")
    shell_detail = (
        "Host shell requires persistent permission and session arming."
        if not raw_shell_permitted
        else "Raw host shell is not armed for this session."
    )
    rs_eph = tool_blocked_reason(
        RAW_SHELL_TOOL_NAME, source="raw_shell", ephemeral=ephemeral
    )
    rs_lock = _first_lock(
        (not agent_tools_enabled, ToolLockReason.AGENT_TOOLS_DISABLED, _AGENT_TOOLS_OFF_DETAIL, False),
        (rs_eph is not None, ToolLockReason.EPHEMERAL_SESSION, rs_eph, False),
        (kill_switch, ToolLockReason.KILL_SWITCH, _KILL_SWITCH_DETAIL, True),
        (not local_tools_enabled, ToolLockReason.CONFIG_GATE_OFF, local_master_detail, True),
        (not (raw_shell_permitted and raw_shell_armed), ToolLockReason.SHELL_NOT_ARMED, shell_detail, not raw_shell_permitted),
        (rs_eff.state == "deny", ToolLockReason.PERMISSION_DENY, _PERMISSION_DENY_DETAIL, True),
        (not rs_persona_ok, ToolLockReason.PERSONA_POLICY_DENY, _PERSONA_DENY_DETAIL, False),
    )
    items.append(
        _make_item(
            canonical_id=f"raw_shell:{RAW_SHELL_TOOL_NAME}",
            display_name=RAW_SHELL_TOOL_NAME,
            group_id=GROUP_ID_LOCAL,
            source_label="Raw Shell",
            eff_state=rs_eff,
            disabled_tools=disabled_tools,
            lock=rs_lock,
            risk_tags=tuple(raw_shell_hub.tags),
            description=rs_schema.description,
            input_schema=rs_schema.parameters,
        )
    )

    # virtual_cli:virtual_cli
    known_names.add(VIRTUAL_CLI_TOOL_NAME)
    vcli_schema = vcli_provider.load_schema(f"virtual_cli:{VIRTUAL_CLI_TOOL_NAME}")
    vcli_states = [
        states.get(
            (hub.server_key, hub.name),
            EffectiveToolState(state="ask", origin="global_default"),
        )
        for hub in vcli_hubs
    ]
    if vcli_states and all(st.state == "deny" for st in vcli_states):
        vcli_raw = EffectiveToolState(state="deny", origin=vcli_states[0].origin)
    elif vcli_states and all(st.state == "allow" for st in vcli_states):
        vcli_raw = EffectiveToolState(state="allow", origin=vcli_states[0].origin)
    else:
        vcli_raw = EffectiveToolState(
            state="ask",
            origin=(vcli_states[0].origin if vcli_states else "global_default"),
        )
    vcli_persona_ok, vcli_eff = _apply_persona_policy(
        VIRTUAL_CLI_TOOL_NAME, rule_kind="mcp_tool", state=vcli_raw, persona_policy=persona_policy
    )
    vcli_eph = tool_blocked_reason(
        VIRTUAL_CLI_TOOL_NAME, source="virtual_cli", ephemeral=ephemeral
    )
    vcli_lock = _first_lock(
        (not agent_tools_enabled, ToolLockReason.AGENT_TOOLS_DISABLED, _AGENT_TOOLS_OFF_DETAIL, False),
        (vcli_eph is not None, ToolLockReason.EPHEMERAL_SESSION, vcli_eph, False),
        (kill_switch, ToolLockReason.KILL_SWITCH, _KILL_SWITCH_DETAIL, True),
        (not local_tools_enabled, ToolLockReason.CONFIG_GATE_OFF, local_master_detail, True),
        (no_roots, ToolLockReason.NO_ADMITTED_ROOTS, NO_FOLDER_LOCK_DETAIL, False),
        (not full_surface, ToolLockReason.LIGHT_SURFACE, _LIGHT_SURFACE_DETAIL, True),
        (vcli_eff.state == "deny", ToolLockReason.PERMISSION_DENY, "All Virtual CLI commands are set to Off in Settings.", True),
        (not vcli_persona_ok, ToolLockReason.PERSONA_POLICY_DENY, _PERSONA_DENY_DETAIL, False),
    )
    items.append(
        _make_item(
            canonical_id=f"virtual_cli:{VIRTUAL_CLI_TOOL_NAME}",
            display_name=VIRTUAL_CLI_TOOL_NAME,
            group_id=GROUP_ID_LOCAL,
            source_label="Virtual CLI",
            eff_state=vcli_eff,
            disabled_tools=disabled_tools,
            lock=vcli_lock,
            admitted_roots=root_aliases,
            description=vcli_schema.description,
            input_schema=vcli_schema.parameters,
        )
    )

    return (
        ConsoleToolGroup(group_id=GROUP_ID_LOCAL, title="Workspace / Local", items=tuple(items)),
        known_names,
        False,
    )


def _profile_schema_models() -> dict[str, tuple[str, Any]]:
    from tldw_profile_core import (
        ProfileGetRequest,
        ProfilePromoteRequest,
        ProfileProposeRequest,
        ProfileSearchRequest,
        ProfileUpdateRequest,
    )

    return {
        "profile_search": ("Search profile context visible to this agent.", ProfileSearchRequest),
        "profile_get": ("Get one visible profile record by ID.", ProfileGetRequest),
        "profile_propose": ("Propose a reviewable profile change.", ProfileProposeRequest),
        "profile_update": ("Apply an explicit current-user profile correction.", ProfileUpdateRequest),
        "profile_promote": (
            "Propose promoting workspace context to the global profile.",
            ProfilePromoteRequest,
        ),
    }


def _code_review_schema_models() -> dict[str, tuple[str, Any]]:
    from tldw_chatbook.Agents.code_review_tool_provider import (
        GuideArguments,
        PrepareArguments,
        ReadArguments,
        ReleaseArguments,
        SubmitArguments,
    )

    return {
        "code_review_guide": (
            "Load stage instructions and participant preset options for multi-model code review.",
            GuideArguments,
        ),
        "code_review_prepare": (
            "Capture review target sources and allocate reviewer and verifier child slots.",
            PrepareArguments,
        ),
        "code_review_read": (
            "Read captured review sources, summaries, indexes, reports, batches, or checkpoints.",
            ReadArguments,
        ),
        "code_review_submit": (
            "Submit role-owned code review findings, coverage, dispositions, checks, or completion.",
            SubmitArguments,
        ),
        "code_review_release": (
            "Release and discard an active multi-model code review.",
            ReleaseArguments,
        ),
    }


def _build_builtin_app_group(
    *,
    permission_payload: Mapping[str, Any],
    permission_unreadable: bool,
    profile_id: str,
    persona_policy: Any,
    disabled_tools: frozenset[str],
    agent_tools_enabled: bool,
    ephemeral: bool,
    kill_switch: bool,
    full_surface: bool,
    tools_config: Mapping[str, Any] | None,
    library_assistant_allowed: bool,
    library_direct_tools_enabled: bool,
    canvas_available: bool,
    profile_provider_available: bool,
    archive_recovery_available: bool,
    builtin_error: str | None,
) -> tuple[ConsoleToolGroup, set[str], bool]:
    """Build Group 2 (Builtin & App)."""
    if builtin_error is not None:
        return (
            ConsoleToolGroup(
                group_id=GROUP_ID_BUILTIN,
                title="Builtin & App",
                items=(),
                degraded_notice=_DEGRADED_GROUP_NOTICE,
            ),
            set(),
            True,
        )

    from tldw_chatbook.Agents.archive_recovery_tool_provider import (
        ArchiveRecoveryToolProvider,
    )
    from tldw_chatbook.Agents.builtin_tool_gate import tool_ref
    from tldw_chatbook.Agents.canvas_tool_provider import (
        CANVAS_MUTATION_TOOL_NAMES,
        CANVAS_SOURCE,
        build_canvas_tool_catalog,
        load_canvas_tool_schema,
    )
    from tldw_chatbook.Agents.code_review_models import (
        CODE_REVIEW_DEFAULT_ENABLED,
        CODE_REVIEW_GATE_KEY,
    )
    from tldw_chatbook.Agents.code_review_tool_provider import CODE_REVIEW_TOOL_NAMES
    from tldw_chatbook.Agents.library_rag_tool_provider import (
        LibraryRagToolProvider,
        RAG_TOOL_NAME,
    )
    from tldw_chatbook.Agents.profile_tool_provider import ProfileToolProvider
    from tldw_chatbook.Agents.tool_catalog import (
        ALWAYS_ON_BUILTIN_NAMES,
        PROFILE_RESERVED_TOOL_NAMES,
        build_gateable_tool,
        gateable_builtin_tools,
    )
    from tldw_chatbook.Library.library_tool_contract import LIBRARY_TOOL_DESCRIPTORS
    from tldw_chatbook.Tools.tool_executor import CalculatorTool, DateTimeTool

    items: list[ConsoleToolItem] = []
    known_names: set[str] = set()
    always_on_map = {t.name: t for t in (CalculatorTool(), DateTimeTool())}
    agent_off_check = (
        not agent_tools_enabled,
        ToolLockReason.AGENT_TOOLS_DISABLED,
        _AGENT_TOOLS_OFF_DETAIL,
        False,
    )

    def _resolve_b_state(ref: GatedToolRef) -> EffectiveToolState:
        if permission_unreadable:
            return EffectiveToolState(state="unknown", origin="unavailable")
        return resolve_builtin_state(dict(permission_payload), ref, profile_id=profile_id)

    # 1. Always-on built-ins
    for name in ALWAYS_ON_BUILTIN_NAMES:
        tool = always_on_map[name]
        known_names.add(name)
        ref = tool_ref(tool)
        persona_ok, eff_state = _apply_persona_policy(
            name, rule_kind="mcp_tool", state=_resolve_b_state(ref), persona_policy=persona_policy
        )
        lock = _first_lock(
            agent_off_check,
            (eff_state.state == "deny", ToolLockReason.PERMISSION_DENY, _PERMISSION_DENY_DETAIL, True),
            (not persona_ok, ToolLockReason.PERSONA_POLICY_DENY, _PERSONA_DENY_DETAIL, False),
        )
        items.append(
            _make_item(
                canonical_id=f"builtin:{name}",
                display_name=name,
                group_id=GROUP_ID_BUILTIN,
                source_label="Builtin",
                eff_state=eff_state,
                disabled_tools=disabled_tools,
                lock=lock,
                risk_tags=tuple(ref.tags),
                description=tool.description,
                input_schema=tool.parameters,
            )
        )

    # 2. Gateable built-ins (always listed so gate-off state is visible)
    for entry in gateable_builtin_tools():
        name = entry.tool_name
        known_names.add(name)
        gate_on = _tool_gate_flag(tools_config, entry.gate_key, False)
        desc = entry.blurb
        params: Mapping[str, Any] | None = None
        tags: tuple[str, ...] = ()
        try:
            tool = build_gateable_tool(entry)
            desc = tool.description
            params = tool.parameters
            ref = tool_ref(tool)
            tags = tuple(ref.tags)
        except Exception as exc:  # noqa: BLE001 -- keep entry visible if optional dep absent
            logger.debug(
                "Gateable builtin {} instantiated via metadata fallback (type={})",
                name,
                type(exc).__name__,
            )
            ref = GatedToolRef(
                server_key=BUILTIN_TOOL_SERVER_KEY,
                name=name,
                description=desc,
                input_schema=None,
                tags=tags,
            )
        persona_ok, eff_state = _apply_persona_policy(
            name, rule_kind="mcp_tool", state=_resolve_b_state(ref), persona_policy=persona_policy
        )
        eph_reason = tool_blocked_reason(name, source="builtin", ephemeral=ephemeral)
        lock = _first_lock(
            agent_off_check,
            (eph_reason is not None, ToolLockReason.EPHEMERAL_SESSION, eph_reason, False),
            (not gate_on, ToolLockReason.CONFIG_GATE_OFF, f"Turned off in Settings ([tools] {entry.gate_key}).", True),
            (eff_state.state == "deny", ToolLockReason.PERMISSION_DENY, _PERMISSION_DENY_DETAIL, True),
            (not persona_ok, ToolLockReason.PERSONA_POLICY_DENY, _PERSONA_DENY_DETAIL, False),
        )
        items.append(
            _make_item(
                canonical_id=f"builtin:{name}",
                display_name=name,
                group_id=GROUP_ID_BUILTIN,
                source_label="Builtin",
                eff_state=eff_state,
                disabled_tools=disabled_tools,
                lock=lock,
                risk_tags=tags,
                description=desc,
                input_schema=params,
            )
        )

    # 3. Direct Library tools (library:*) + bounded RAG fallback (library_rag:*)
    lib_blocked_check = (
        not library_assistant_allowed,
        ToolLockReason.CONFIG_GATE_OFF,
        "Assistant Library access is blocked for this conversation.",
        False,
    )
    for name, descriptor in LIBRARY_TOOL_DESCRIPTORS.items():
        known_names.add(name)
        persona_ok, eff_state = _apply_persona_policy(
            name,
            rule_kind="mcp_tool",
            state=EffectiveToolState(state="allow", origin="library_policy"),
            persona_policy=persona_policy,
        )
        lock = _first_lock(
            agent_off_check,
            lib_blocked_check,
            (
                not library_direct_tools_enabled,
                ToolLockReason.CONFIG_GATE_OFF,
                "Direct Library tools are off ([console] direct_library_tools).",
                True,
            ),
            (not persona_ok, ToolLockReason.PERSONA_POLICY_DENY, _PERSONA_DENY_DETAIL, False),
        )
        items.append(
            _make_item(
                canonical_id=f"library:{name}",
                display_name=name,
                group_id=GROUP_ID_BUILTIN,
                source_label="Library",
                eff_state=eff_state,
                disabled_tools=disabled_tools,
                lock=lock,
                risk_tags=("mutates",) if getattr(descriptor, "mutates", False) else (),
                description=descriptor.description,
                input_schema=descriptor.input_schema,
            )
        )

    rag_provider = LibraryRagToolProvider(lambda: None)
    rag_schema = rag_provider.load_schema(f"{LibraryRagToolProvider.SOURCE}:{RAG_TOOL_NAME}")
    known_names.add(RAG_TOOL_NAME)
    rag_persona_ok, rag_eff = _apply_persona_policy(
        RAG_TOOL_NAME,
        rule_kind="mcp_tool",
        state=EffectiveToolState(state="allow", origin="library_policy"),
        persona_policy=persona_policy,
    )
    rag_lock = _first_lock(
        agent_off_check,
        lib_blocked_check,
        (
            library_direct_tools_enabled,
            ToolLockReason.CONFIG_GATE_OFF,
            "Direct Library tools are enabled; RAG fallback applies when direct tools are off.",
            True,
        ),
        (not rag_persona_ok, ToolLockReason.PERSONA_POLICY_DENY, _PERSONA_DENY_DETAIL, False),
    )
    items.append(
        _make_item(
            canonical_id=f"{LibraryRagToolProvider.SOURCE}:{RAG_TOOL_NAME}",
            display_name=RAG_TOOL_NAME,
            group_id=GROUP_ID_BUILTIN,
            source_label="Library RAG",
            eff_state=rag_eff,
            disabled_tools=disabled_tools,
            lock=rag_lock,
            description=rag_schema.description,
            input_schema=rag_schema.parameters,
        )
    )

    # 4. App families: Canvas, Personal Context, Code Review, Archive Recovery
    for entry in build_canvas_tool_catalog():
        name = entry.name
        known_names.add(name)
        schema = load_canvas_tool_schema(entry.id, None)
        persona_ok, eff_state = _apply_persona_policy(
            name,
            rule_kind="mcp_tool",
            state=EffectiveToolState(state="allow", origin="canvas_scope"),
            persona_policy=persona_policy,
        )
        lock = _first_lock(
            agent_off_check,
            (not full_surface, ToolLockReason.LIGHT_SURFACE, _LIGHT_SURFACE_DETAIL, True),
            (not canvas_available, ToolLockReason.CONFIG_GATE_OFF, "Canvas runtime is unavailable in this session.", False),
            (not persona_ok, ToolLockReason.PERSONA_POLICY_DENY, _PERSONA_DENY_DETAIL, False),
        )
        items.append(
            _make_item(
                canonical_id=f"{CANVAS_SOURCE}:{name}",
                display_name=name,
                group_id=GROUP_ID_BUILTIN,
                source_label="Canvas",
                eff_state=eff_state,
                disabled_tools=disabled_tools,
                lock=lock,
                risk_tags=("mutates",) if name in CANVAS_MUTATION_TOOL_NAMES else (),
                description=schema.description,
                input_schema=schema.parameters,
            )
        )

    profile_models = _profile_schema_models()
    for name in sorted(PROFILE_RESERVED_TOOL_NAMES):
        known_names.add(name)
        desc, model_cls = profile_models[name]
        persona_ok, eff_state = _apply_persona_policy(
            name,
            rule_kind="mcp_tool",
            state=EffectiveToolState(state="allow", origin="profile_scope"),
            persona_policy=persona_policy,
        )
        lock = _first_lock(
            agent_off_check,
            (ephemeral, ToolLockReason.EPHEMERAL_SESSION, "Personal Context tools are not available in a temporary chat.", False),
            (kill_switch, ToolLockReason.KILL_SWITCH, _KILL_SWITCH_DETAIL, True),
            (not full_surface, ToolLockReason.LIGHT_SURFACE, _LIGHT_SURFACE_DETAIL, True),
            (not profile_provider_available, ToolLockReason.CONFIG_GATE_OFF, "Personal Context is unavailable for this chat.", False),
            (not persona_ok, ToolLockReason.PERSONA_POLICY_DENY, _PERSONA_DENY_DETAIL, False),
        )
        items.append(
            _make_item(
                canonical_id=f"{ProfileToolProvider.SOURCE}:{name}",
                display_name=name,
                group_id=GROUP_ID_BUILTIN,
                source_label="Profile",
                eff_state=eff_state,
                disabled_tools=disabled_tools,
                lock=lock,
                risk_tags=("mutates",)
                if name in {"profile_propose", "profile_update", "profile_promote"}
                else (),
                description=desc,
                input_schema=model_cls.model_json_schema(),
            )
        )

    code_review_on = _tool_gate_flag(
        tools_config, CODE_REVIEW_GATE_KEY, CODE_REVIEW_DEFAULT_ENABLED
    )
    review_models = _code_review_schema_models()
    for name in sorted(CODE_REVIEW_TOOL_NAMES):
        known_names.add(name)
        tool_desc, model_cls = review_models[name]
        schema_dict = model_cls.model_json_schema()
        persona_ok, eff_state = _apply_persona_policy(
            name,
            rule_kind="mcp_tool",
            state=EffectiveToolState(state="allow", origin="review_scope"),
            persona_policy=persona_policy,
        )
        cr_eph = tool_blocked_reason(name, source="code_review", ephemeral=ephemeral)
        lock = _first_lock(
            agent_off_check,
            (cr_eph is not None, ToolLockReason.EPHEMERAL_SESSION, cr_eph, False),
            (not code_review_on, ToolLockReason.CONFIG_GATE_OFF, f"Turned off in Settings ([tools] {CODE_REVIEW_GATE_KEY}).", True),
            (not full_surface, ToolLockReason.LIGHT_SURFACE, _LIGHT_SURFACE_DETAIL, True),
            (not persona_ok, ToolLockReason.PERSONA_POLICY_DENY, _PERSONA_DENY_DETAIL, False),
        )
        items.append(
            _make_item(
                canonical_id=f"code_review:{name}",
                display_name=name,
                group_id=GROUP_ID_BUILTIN,
                source_label="Code Review",
                eff_state=eff_state,
                disabled_tools=disabled_tools,
                lock=lock,
                description=str(schema_dict.get("description") or tool_desc),
                input_schema=schema_dict,
            )
        )

    recovery_provider = ArchiveRecoveryToolProvider(None, None)
    for entry in recovery_provider.list_catalog():
        name = entry.name
        known_names.add(name)
        schema = recovery_provider.load_schema(entry.id)
        persona_ok, eff_state = _apply_persona_policy(
            name,
            rule_kind="mcp_tool",
            state=EffectiveToolState(state="allow", origin="recovery_scope"),
            persona_policy=persona_policy,
        )
        lock = _first_lock(
            agent_off_check,
            (ephemeral, ToolLockReason.EPHEMERAL_SESSION, "Archive recovery is not available in a temporary chat.", False),
            (not full_surface, ToolLockReason.LIGHT_SURFACE, _LIGHT_SURFACE_DETAIL, True),
            (not archive_recovery_available, ToolLockReason.CONFIG_GATE_OFF, "Archive recovery is unavailable for this chat.", False),
            (not persona_ok, ToolLockReason.PERSONA_POLICY_DENY, _PERSONA_DENY_DETAIL, False),
        )
        items.append(
            _make_item(
                canonical_id=entry.id,
                display_name=name,
                group_id=GROUP_ID_BUILTIN,
                source_label="Archive Recovery",
                eff_state=eff_state,
                disabled_tools=disabled_tools,
                lock=lock,
                description=schema.description if schema is not None else entry.one_line_description,
                input_schema=schema.parameters if schema is not None else None,
            )
        )

    return (
        ConsoleToolGroup(group_id=GROUP_ID_BUILTIN, title="Builtin & App", items=tuple(items)),
        known_names,
        False,
    )


def _build_runtime_group(
    *,
    persona_policy: Any,
    disabled_tools: frozenset[str],
    agent_tools_enabled: bool,
    full_surface: bool,
    runtime_flags: Mapping[str, bool] | None,
    runtime_error: str | None,
) -> tuple[ConsoleToolGroup, set[str], bool]:
    """Build Group 3 (Agent / Runtime)."""
    if runtime_error is not None:
        return (
            ConsoleToolGroup(
                group_id=GROUP_ID_RUNTIME,
                title="Agent / Runtime",
                items=(),
                degraded_notice=_DEGRADED_GROUP_NOTICE,
            ),
            set(),
            True,
        )

    from tldw_chatbook.Agents.agent_models import (
        DISCARD_AGENT_WORKTREE_TOOL_NAME,
        FIND_TOOLS_NAME,
        FORK_CHAT_TOOL_NAME,
        INSTALL_SKILL_TOOL_NAME,
        LOAD_TOOLS_NAME,
        MERGE_AGENT_WORKTREE_TOOL_NAME,
        NEW_CHAT_TOOL_NAME,
        RUN_SKILL_SCRIPT_TOOL_NAME,
    )
    from tldw_chatbook.Agents.fleet_message_tools import (
        LIST_PEER_AGENTS_SCHEMA,
        READ_AGENT_MESSAGES_SCHEMA,
        REPORT_TO_SUPERVISOR_SCHEMA,
        SEND_TO_PEER_SCHEMA,
    )
    from tldw_chatbook.Agents.tool_catalog import (
        CHECK_AGENTS_SCHEMA,
        DISCARD_AGENT_WORKTREE_SCHEMA,
        FIND_TOOLS_SCHEMA,
        FORK_CHAT_TOOL_SCHEMA,
        INSTALL_SKILL_TOOL_SCHEMA,
        LOAD_TOOLS_SCHEMA,
        MERGE_AGENT_WORKTREE_SCHEMA,
        NEW_CHAT_TOOL_SCHEMA,
        PREPARE_MANAGED_SKILL_PROMOTION_TOOL_SCHEMA,
        RUN_LOG_SLICE_TOOL_SCHEMA,
        RUN_LOG_STATS_TOOL_SCHEMA,
        RUN_SKILL_SCRIPT_TOOL_SCHEMA,
        SEARCH_RUN_LOG_TOOL_SCHEMA,
        SEND_TO_AGENT_SCHEMA,
        SKILL_FILE_TOOL_SCHEMA,
        SPAWN_TOOL_SCHEMA,
        WAIT_AGENTS_SCHEMA,
    )

    schemas = (
        SPAWN_TOOL_SCHEMA,
        FIND_TOOLS_SCHEMA,
        LOAD_TOOLS_SCHEMA,
        WAIT_AGENTS_SCHEMA,
        CHECK_AGENTS_SCHEMA,
        SEND_TO_AGENT_SCHEMA,
        MERGE_AGENT_WORKTREE_SCHEMA,
        DISCARD_AGENT_WORKTREE_SCHEMA,
        READ_AGENT_MESSAGES_SCHEMA,
        REPORT_TO_SUPERVISOR_SCHEMA,
        LIST_PEER_AGENTS_SCHEMA,
        SEND_TO_PEER_SCHEMA,
        SKILL_FILE_TOOL_SCHEMA,
        INSTALL_SKILL_TOOL_SCHEMA,
        PREPARE_MANAGED_SKILL_PROMOTION_TOOL_SCHEMA,
        RUN_SKILL_SCRIPT_TOOL_SCHEMA,
        FORK_CHAT_TOOL_SCHEMA,
        NEW_CHAT_TOOL_SCHEMA,
        SEARCH_RUN_LOG_TOOL_SCHEMA,
        RUN_LOG_STATS_TOOL_SCHEMA,
        RUN_LOG_SLICE_TOOL_SCHEMA,
    )
    plumbing_names = {FIND_TOOLS_NAME, LOAD_TOOLS_NAME}
    risk_mutating = {
        INSTALL_SKILL_TOOL_NAME,
        RUN_SKILL_SCRIPT_TOOL_NAME,
        MERGE_AGENT_WORKTREE_TOOL_NAME,
        DISCARD_AGENT_WORKTREE_TOOL_NAME,
        FORK_CHAT_TOOL_NAME,
        NEW_CHAT_TOOL_NAME,
    }
    flag_map = dict(runtime_flags or {})

    items: list[ConsoleToolItem] = []
    known_names: set[str] = set()

    for schema in schemas:
        name = schema.name
        known_names.add(name)
        canonical_id = f"runtime:{name}"
        is_plumbing = name in plumbing_names or canonical_id in NON_TOGGLEABLE_TOOL_IDS
        persona_ok, eff_state = _apply_persona_policy(
            name,
            rule_kind="mcp_tool",
            state=EffectiveToolState(state="allow", origin="runtime"),
            persona_policy=persona_policy,
        )
        lock: tuple[ToolLockReason | None, str | None, bool] = (None, None, False)
        if not is_plumbing:
            lock = _first_lock(
                (not agent_tools_enabled, ToolLockReason.AGENT_TOOLS_DISABLED, _AGENT_TOOLS_OFF_DETAIL, False),
                (name in flag_map and not flag_map[name], ToolLockReason.CONFIG_GATE_OFF, "Runtime feature gate is disabled for this session.", False),
                (not full_surface, ToolLockReason.LIGHT_SURFACE, _LIGHT_SURFACE_DETAIL, True),
                (not persona_ok, ToolLockReason.PERSONA_POLICY_DENY, _PERSONA_DENY_DETAIL, False),
                default_editable=False,
            )
        items.append(
            _make_item(
                canonical_id=canonical_id,
                display_name=name,
                group_id=GROUP_ID_RUNTIME,
                source_label="Runtime",
                eff_state=eff_state,
                disabled_tools=disabled_tools,
                lock=lock,
                is_plumbing=is_plumbing,
                risk_tags=("mutates",) if name in risk_mutating else (),
                description=schema.description,
                input_schema=schema.parameters,
            )
        )

    return (
        ConsoleToolGroup(group_id=GROUP_ID_RUNTIME, title="Agent / Runtime", items=tuple(items)),
        known_names,
        False,
    )


def _build_skills_group(
    *,
    skills_context: Mapping[str, Any] | None,
    skills_error: str | None,
    collision_names: set[str],
    persona_policy: Any,
    disabled_tools: frozenset[str],
    agent_tools_enabled: bool,
    ephemeral: bool,
    full_surface: bool,
) -> tuple[ConsoleToolGroup | None, set[str], bool]:
    """Build Group 4 (Skills), returning ``None`` when zero local skills exist."""
    if skills_error is not None:
        return (
            ConsoleToolGroup(
                group_id=GROUP_ID_SKILL,
                title="Skills",
                items=(),
                degraded_notice=_DEGRADED_GROUP_NOTICE,
            ),
            set(),
            True,
        )
    if not isinstance(skills_context, Mapping):
        return None, set(), False

    available = [
        row
        for row in (skills_context.get("available_skills") or ())
        if isinstance(row, Mapping) and str(row.get("name") or "").strip()
    ]
    blocked = [
        row
        for row in (skills_context.get("blocked_skills") or ())
        if isinstance(row, Mapping) and str(row.get("name") or "").strip()
    ]
    all_rows = available + blocked
    if not all_rows:
        return None, set(), False

    name_counts: dict[str, int] = {}
    for row in available:
        if row.get("trust_blocked", False) or row.get("disable_model_invocation", False):
            continue
        display_name = str(row["name"]).strip()
        tool_name = str(row.get("tool_name") or display_name).strip()
        name_counts[tool_name] = name_counts.get(tool_name, 0) + 1

    items: list[ConsoleToolItem] = []
    skill_names: set[str] = set()
    seen_ids: set[str] = set()

    for row in all_rows:
        display_name = str(row["name"]).strip()
        tool_name = str(row.get("tool_name") or display_name).strip()
        canonical_id = f"skill:{tool_name}"
        if canonical_id in seen_ids:
            continue
        seen_ids.add(canonical_id)
        skill_names.add(tool_name)

        trust_blocked = bool(row.get("trust_blocked", False)) or (row in blocked)
        disable_model_invocation = bool(row.get("disable_model_invocation", False))
        plugin_owned = bool(row.get("plugin_owned", False))
        collides = tool_name in collision_names or name_counts.get(tool_name, 0) > 1
        base_state = (
            EffectiveToolState(state="deny", origin="skill_trust")
            if trust_blocked
            else EffectiveToolState(state="allow", origin="skill_trust")
        )
        persona_ok, eff_state = _apply_persona_policy(
            tool_name, rule_kind="skill", state=base_state, persona_policy=persona_policy
        )
        lock = _first_lock(
            (not agent_tools_enabled, ToolLockReason.AGENT_TOOLS_DISABLED, _AGENT_TOOLS_OFF_DETAIL, False),
            (ephemeral, ToolLockReason.EPHEMERAL_SESSION, tool_blocked_reason(tool_name, source="skill", ephemeral=True), False),
            (trust_blocked, ToolLockReason.CONFIG_GATE_OFF, "Skill needs review in Library → Skills before use.", True),
            (disable_model_invocation, ToolLockReason.CONFIG_GATE_OFF, "Skill has disable_model_invocation enabled", False),
            (collides, ToolLockReason.SHADOWED_BY_PROVIDER, "Shadowed by an existing built-in, local, or duplicate skill name.", False),
            (not full_surface, ToolLockReason.LIGHT_SURFACE, _LIGHT_SURFACE_DETAIL, True),
            (not persona_ok, ToolLockReason.PERSONA_POLICY_DENY, _PERSONA_DENY_DETAIL, False),
        )
        items.append(
            _make_item(
                canonical_id=canonical_id,
                display_name=display_name,
                group_id=GROUP_ID_SKILL,
                source_label="Plugin Skill" if plugin_owned else "Skill",
                eff_state=eff_state,
                disabled_tools=disabled_tools,
                lock=lock,
                description=str(row.get("description") or ""),
                input_schema=None,
            )
        )

    return (
        ConsoleToolGroup(group_id=GROUP_ID_SKILL, title="Skills", items=tuple(items)),
        skill_names,
        False,
    )


def _build_mcp_groups(
    *,
    service: Any | None,
    captured_sources: Any | None = None,
    permission_payload: Mapping[str, Any],
    permission_unreadable: bool,
    profile_id: str,
    persona_policy: Any,
    disabled_tools: frozenset[str],
    agent_tools_enabled: bool,
    ephemeral: bool,
    kill_switch: bool,
    full_surface: bool,
    mcp_records: Sequence[Mapping[str, Any]],
    mcp_builtin_inventory: Mapping[str, Any] | None,
    mcp_error: str | None,
    owned_plugin_profile_ids: Collection[str],
    collision_names: set[str],
) -> tuple[list[ConsoleToolGroup], bool]:
    """Build Group 5+ (MCP subgroups per configured server)."""
    if mcp_error is not None:
        return (
            [
                ConsoleToolGroup(
                    group_id="mcp",
                    title="MCP",
                    items=(),
                    degraded_notice=_DEGRADED_GROUP_NOTICE,
                )
            ],
            True,
        )

    from tldw_chatbook.Agents.plain_chat_tool_surface import PLUGIN_MCP_SOURCE
    from tldw_chatbook.Chat.console_configuration_capture import (
        CONSOLE_MCP_BUILTIN_RAW_NAME_EXCLUSIONS,
    )
    from tldw_chatbook.MCP.hub_tool_catalog import (
        DIRECT_RUNTIME_UNAVAILABLE_TOOLS,
        HubTool,
        builtin_tools_from_inventory,
        local_tools_from_record,
    )
    from tldw_chatbook.MCP.tool_naming import llm_tool_name

    owned_plugins = frozenset(owned_plugin_profile_ids)
    server_buckets: dict[str, tuple[list[HubTool], bool, bool]] = {}

    if isinstance(mcp_builtin_inventory, Mapping):
        builtin_tools = [
            tool
            for tool in builtin_tools_from_inventory(dict(mcp_builtin_inventory))
            if tool.name not in DIRECT_RUNTIME_UNAVAILABLE_TOOLS
        ]
        if builtin_tools:
            server_buckets[BUILTIN_SERVER_KEY] = (builtin_tools, True, False)

    for record in mcp_records:
        profile_name = str(record.get("profile_id") or "").strip()
        if not profile_name or profile_name in {"__local__", "__virtual_cli__"}:
            continue
        is_plugin = record.get("plugin_owner") is not None
        if is_plugin and profile_name not in owned_plugins:
            continue
        server_buckets[f"local:{profile_name}"] = (
            local_tools_from_record(dict(record)),
            bool(record.get("is_connected")),
            is_plugin,
        )

    all_hub_tools = [
        hub for tools, _connected, _is_plugin in server_buckets.values() for hub in tools
    ]
    states = _resolve_hub_states(
        service,
        permission_payload,
        all_hub_tools,
        profile_id=profile_id,
        permission_unreadable=permission_unreadable,
        captured_sources=captured_sources,
    )
    ordered_keys = sorted(
        server_buckets,
        key=lambda key: (0 if key == BUILTIN_SERVER_KEY else 1, key),
    )

    groups: list[ConsoleToolGroup] = []
    for server_key in ordered_keys:
        tools, connected, is_plugin = server_buckets[server_key]
        group_title = format_mcp_server_group_title(server_key)
        group_id = f"mcp:{server_key}"

        if not tools and not connected:
            groups.append(
                ConsoleToolGroup(
                    group_id=group_id,
                    title=group_title,
                    items=(),
                    empty_notice=_DISCONNECTED_MCP_NOTICE,
                )
            )
            continue

        items: list[ConsoleToolItem] = []
        for hub in tools:
            llm_name = llm_tool_name(hub.server_key, hub.name)
            raw_state = states.get(
                (hub.server_key, hub.name),
                EffectiveToolState(state="ask", origin="global_default"),
            )
            persona_ok, eff_state = _apply_persona_policy(
                llm_name, rule_kind="mcp_tool", state=raw_state, persona_policy=persona_policy
            )
            if persona_ok:
                persona_ok, eff_state = _apply_persona_policy(
                    hub.name, rule_kind="mcp_tool", state=eff_state, persona_policy=persona_policy
                )
            shadowed = (
                hub.server_key == BUILTIN_SERVER_KEY
                and hub.name in CONSOLE_MCP_BUILTIN_RAW_NAME_EXCLUSIONS
            ) or llm_name in collision_names
            light_blocked = not full_surface and (
                hub.server_key == BUILTIN_SERVER_KEY or is_plugin
            )
            lock = _first_lock(
                (not agent_tools_enabled, ToolLockReason.AGENT_TOOLS_DISABLED, _AGENT_TOOLS_OFF_DETAIL, False),
                (ephemeral, ToolLockReason.EPHEMERAL_SESSION, tool_blocked_reason(hub.name, source="mcp", ephemeral=True), False),
                (kill_switch, ToolLockReason.KILL_SWITCH, _KILL_SWITCH_DETAIL, True),
                (light_blocked, ToolLockReason.LIGHT_SURFACE, _LIGHT_SURFACE_DETAIL, True),
                (eff_state.state == "deny", ToolLockReason.PERMISSION_DENY, _PERMISSION_DENY_DETAIL, True),
                (shadowed, ToolLockReason.SHADOWED_BY_PROVIDER, "Shadowed by a native Console provider with the same capability.", False),
                (hub.stale or not connected, ToolLockReason.MCP_DISCONNECTED, _DISCONNECTED_MCP_NOTICE, True),
                (not persona_ok, ToolLockReason.PERSONA_POLICY_DENY, _PERSONA_DENY_DETAIL, False),
            )
            source_label = (
                "Plugin MCP"
                if is_plugin or hub.source == PLUGIN_MCP_SOURCE
                else ("MCP Built-in" if hub.server_key == BUILTIN_SERVER_KEY else "MCP")
            )
            items.append(
                _make_item(
                    canonical_id=mcp_canonical_tool_id(hub.server_key, hub.name),
                    display_name=hub.name,
                    group_id=group_id,
                    source_label=source_label,
                    eff_state=eff_state,
                    disabled_tools=disabled_tools,
                    lock=lock,
                    risk_tags=tuple(hub.tags),
                    description=hub.description,
                    input_schema=hub.input_schema,
                )
            )

        groups.append(
            ConsoleToolGroup(group_id=group_id, title=group_title, items=tuple(items))
        )

    return groups, False


def _read_optional_app_service(app: Any | None, getter: Any) -> Any | None:
    if app is None:
        return None
    try:
        return getter(app)
    except AttributeError:
        return None


def build_console_tool_inventory(
    *,
    app: Any | None = None,
    session_id: str | None = None,
    overrides: ConsoleSessionToolOverrides | None = None,
    ephemeral: bool = False,
    agent_tools_enabled: bool = True,
    full_agent_tools: bool | None = None,
    tools_config: Mapping[str, Any] | None = None,
    console_config: Mapping[str, Any] | None = None,
    kill_switch: bool | None = None,
    unified_mcp_service: Any | None = None,
    permission_payload: Mapping[str, Any] | None = None,
    profile_id: str = "default",
    persona_policy_rules: Sequence[Mapping[str, Any]] | Any | None = None,
    admitted_roots: Sequence[str] | None = (),
    any_write_binding: bool | None = None,
    workspace_banner: str | None = None,
    raw_cli_runtime: Any | None = None,
    raw_shell_permitted: bool | None = None,
    raw_shell_armed: bool | None = None,
    library_assistant_allowed: bool = True,
    library_direct_tools_enabled: bool | None = None,
    canvas_available: bool = True,
    profile_provider_available: bool = True,
    archive_recovery_available: bool = True,
    skills_context: Mapping[str, Any] | None = None,
    skills_error: str | None = None,
    mcp_records: Sequence[Mapping[str, Any]] | None = None,
    mcp_builtin_inventory: Mapping[str, Any] | None = None,
    mcp_error: str | None = None,
    owned_plugin_profile_ids: Collection[str] = (),
    runtime_flags: Mapping[str, bool] | None = None,
    local_error: str | None = None,
    builtin_error: str | None = None,
    runtime_error: str | None = None,
    save_error: str | None = None,
    _captured_mcp_sources: Any | None = None,
) -> ConsoleToolInventorySnapshot:
    """Project all Console tool families into an immutable inspector snapshot.

    Reads MCP / permission state inside ``service._producer_lifetime.operation()``
    and delegates permission resolution to ``resolve_builtin_state``,
    ``service.effective_tool_states``, and ``evaluate_tool_policy``.

    Returns:
        Frozen :class:`ConsoleToolInventorySnapshot` ready for rendering.
    """
    del session_id
    from tldw_chatbook.Agents.agent_models import RUNTIME_TOOL_NAMES
    from tldw_chatbook.Agents.builtin_tool_gate import (
        LOCAL_TOOLS_DEFAULT_ENABLED,
        LOCAL_TOOLS_MASTER_KEY,
    )
    from tldw_chatbook.Agents.persona_policy import (
        PersonaToolPolicy,
        parse_persona_policy_from_rules,
    )
    from tldw_chatbook.Agents.plain_chat_tool_surface import (
        FULL_AGENT_TOOLS_DEFAULT_ENABLED,
        FULL_AGENT_TOOLS_GATE_KEY,
        full_agent_tools_enabled,
    )
    from tldw_chatbook.Agents.tool_catalog import (
        CANVAS_RESERVED_TOOL_NAMES,
        CODE_REVIEW_RESERVED_TOOL_NAMES,
        LIBRARY_RESERVED_TOOL_NAMES,
        PROFILE_RESERVED_TOOL_NAMES,
        RECOVERY_RESERVED_TOOL_NAMES,
    )

    active_overrides = overrides or ConsoleSessionToolOverrides()
    effective_mcp_error = mcp_error
    if effective_mcp_error is not None:
        service = None
        captured_mcp = None
    else:
        service = (
            unified_mcp_service
            if unified_mcp_service is not None
            else _read_optional_app_service(app, lambda a: a.unified_mcp_service)
        )
        captured_mcp = _captured_mcp_sources
    shell_runtime = (
        raw_cli_runtime
        if raw_cli_runtime is not None
        else _read_optional_app_service(app, lambda a: a.raw_cli_runtime)
    )

    if full_agent_tools is not None:
        full_surface = bool(full_agent_tools)
    elif tools_config is not None:
        full_surface = _tool_gate_flag(
            tools_config, FULL_AGENT_TOOLS_GATE_KEY, FULL_AGENT_TOOLS_DEFAULT_ENABLED
        )
    else:
        full_surface = full_agent_tools_enabled()

    local_tools_enabled = _console_gate_flag(
        console_config, LOCAL_TOOLS_MASTER_KEY, LOCAL_TOOLS_DEFAULT_ENABLED
    )
    direct_library = (
        bool(library_direct_tools_enabled)
        if library_direct_tools_enabled is not None
        else _console_gate_flag(console_config, "direct_library_tools", True)
    )

    if raw_shell_permitted is not None and raw_shell_armed is not None:
        shell_permitted = bool(raw_shell_permitted)
        shell_armed = bool(raw_shell_armed)
    elif shell_runtime is not None:
        try:
            shell_permitted = getattr(shell_runtime, "permitted", False) is True
            shell_armed = shell_permitted and (
                getattr(shell_runtime, "armed", False) is True
            )
        except Exception:  # noqa: BLE001 -- broken runtime reads locked
            shell_permitted = False
            shell_armed = False
    else:
        shell_permitted = bool(raw_shell_permitted) if raw_shell_permitted is not None else False
        shell_armed = bool(raw_shell_armed) if raw_shell_armed is not None else False

    if isinstance(persona_policy_rules, PersonaToolPolicy):
        persona_policy = persona_policy_rules
    elif persona_policy_rules:
        persona_policy = parse_persona_policy_from_rules(persona_policy_rules)
    else:
        persona_policy = PersonaToolPolicy()

    normalized_roots = tuple(admitted_roots or ())
    effective_any_write = (
        bool(any_write_binding)
        if any_write_binding is not None
        else bool(normalized_roots)
    )

    if captured_mcp is None and service is not None and effective_mcp_error is None:
        captured_mcp, capture_degraded = _capture_mcp_sources(
            service, capture_catalog=False
        )
        if capture_degraded:
            effective_mcp_error = _DEGRADED_GROUP_NOTICE
            service = None
            captured_mcp = None

    (
        resolved_kill_switch,
        resolved_payload,
        resolved_records,
        resolved_builtin_inv,
        resolved_mcp_error,
        permission_unreadable,
    ) = _read_mcp_and_permission_state(
        None if effective_mcp_error is not None else service,
        permission_payload=permission_payload,
        kill_switch=kill_switch,
        mcp_records=mcp_records,
        mcp_builtin_inventory=mcp_builtin_inventory,
        mcp_error=effective_mcp_error,
        captured_sources=captured_mcp,
    )
    downstream_service = None if resolved_mcp_error is not None else service
    downstream_captured = None if resolved_mcp_error is not None else captured_mcp

    local_group, local_names, local_degraded = _build_local_group(
        service=downstream_service,
        captured_sources=downstream_captured,
        permission_payload=resolved_payload,
        permission_unreadable=permission_unreadable,
        profile_id=profile_id,
        persona_policy=persona_policy,
        disabled_tools=active_overrides.disabled_tools,
        agent_tools_enabled=agent_tools_enabled,
        ephemeral=ephemeral,
        kill_switch=resolved_kill_switch,
        full_surface=full_surface,
        local_tools_enabled=local_tools_enabled,
        tools_config=tools_config,
        admitted_roots=normalized_roots,
        any_write_binding=effective_any_write,
        raw_shell_permitted=shell_permitted,
        raw_shell_armed=shell_armed,
        local_error=local_error,
    )

    builtin_group, builtin_names, builtin_degraded = _build_builtin_app_group(
        permission_payload=resolved_payload,
        permission_unreadable=permission_unreadable,
        profile_id=profile_id,
        persona_policy=persona_policy,
        disabled_tools=active_overrides.disabled_tools,
        agent_tools_enabled=agent_tools_enabled,
        ephemeral=ephemeral,
        kill_switch=resolved_kill_switch,
        full_surface=full_surface,
        tools_config=tools_config,
        library_assistant_allowed=library_assistant_allowed,
        library_direct_tools_enabled=direct_library,
        canvas_available=canvas_available,
        profile_provider_available=profile_provider_available,
        archive_recovery_available=archive_recovery_available,
        builtin_error=builtin_error,
    )

    runtime_group, runtime_names, runtime_degraded = _build_runtime_group(
        persona_policy=persona_policy,
        disabled_tools=active_overrides.disabled_tools,
        agent_tools_enabled=agent_tools_enabled,
        full_surface=full_surface,
        runtime_flags=runtime_flags,
        runtime_error=runtime_error,
    )

    base_collision_names = (
        local_names
        | builtin_names
        | set(LIBRARY_RESERVED_TOOL_NAMES)
        | set(PROFILE_RESERVED_TOOL_NAMES)
        | set(CANVAS_RESERVED_TOOL_NAMES)
        | set(CODE_REVIEW_RESERVED_TOOL_NAMES)
        | set(RECOVERY_RESERVED_TOOL_NAMES)
        | set(RUNTIME_TOOL_NAMES)
        | runtime_names
    )

    skills_group, skill_names, skills_degraded = _build_skills_group(
        skills_context=skills_context,
        skills_error=skills_error,
        collision_names=base_collision_names,
        persona_policy=persona_policy,
        disabled_tools=active_overrides.disabled_tools,
        agent_tools_enabled=agent_tools_enabled,
        ephemeral=ephemeral,
        full_surface=full_surface,
    )

    mcp_groups, mcp_degraded = _build_mcp_groups(
        service=downstream_service,
        captured_sources=downstream_captured,
        permission_payload=resolved_payload,
        permission_unreadable=permission_unreadable,
        profile_id=profile_id,
        persona_policy=persona_policy,
        disabled_tools=active_overrides.disabled_tools,
        agent_tools_enabled=agent_tools_enabled,
        ephemeral=ephemeral,
        kill_switch=resolved_kill_switch,
        full_surface=full_surface,
        mcp_records=resolved_records,
        mcp_builtin_inventory=resolved_builtin_inv,
        mcp_error=resolved_mcp_error,
        owned_plugin_profile_ids=owned_plugin_profile_ids,
        collision_names=(base_collision_names | skill_names),
    )

    groups: list[ConsoleToolGroup] = [local_group, builtin_group, runtime_group]
    if skills_group is not None:
        groups.append(skills_group)
    groups.extend(mcp_groups)

    degraded_flags = [
        local_degraded,
        builtin_degraded,
        runtime_degraded,
        skills_degraded,
        mcp_degraded,
    ]
    if all(degraded_flags):
        status: Literal["pending", "ready", "partial", "unavailable"] = "unavailable"
    elif any(degraded_flags):
        status = "partial"
    else:
        status = "ready"

    warnings: list[str] = []
    if permission_unreadable:
        warnings.append("Permission store could not be read; verdicts shown as unknown.")
    if active_overrides.read_status == ToolOverrideReadStatus.CORRUPT:
        warnings.append(CORRUPT_OVERRIDES_WARNING)

    banner = _format_surface_banner(
        agent_tools_enabled=agent_tools_enabled,
        full_surface=full_surface,
        ephemeral=ephemeral,
        admitted_roots=normalized_roots,
        any_write_binding=effective_any_write,
        workspace_banner=workspace_banner,
    )

    return apply_overrides_to_snapshot(
        ConsoleToolInventorySnapshot(
            status=status,
            surface_banner=banner,
            groups=tuple(groups),
            save_error=save_error,
            warnings=tuple(warnings),
        ),
        active_overrides,
    )


async def gather_console_tool_inventory(
    *,
    app: Any | None = None,
    session_id: str | None = None,
    unified_mcp_service: Any | None = None,
    skills_scope_service: Any | None = None,
    preparation_reads: set[Any] | None = None,
    creator: object | None = None,
    require_current: Callable[[], None] | None = None,
    **kwargs: Any,
) -> ConsoleToolInventorySnapshot:
    """Gather tool inventory completely off the UI loop via ``run_preparation_read``.

    Executes Skills and MCP external catalog/permission reads strictly inside
    the finite preparation worker callback (never awaiting them on the caller's
    event loop), wrapped in ``_producer_operation(service)`` and
    ``MCP/console_snapshot.py`` source-capture guards.
    """
    from tldw_chatbook.Chat.console_preparation_reads import run_preparation_read

    service = (
        unified_mcp_service
        if unified_mcp_service is not None
        else _read_optional_app_service(app, lambda a: a.unified_mcp_service)
    )
    skills_svc = (
        skills_scope_service
        if skills_scope_service is not None
        else _read_optional_app_service(app, lambda a: a.skills_scope_service)
    )

    skills_context = kwargs.pop("skills_context", None)
    skills_error = kwargs.pop("skills_error", None)
    mcp_records = kwargs.pop("mcp_records", None)
    mcp_error = kwargs.pop("mcp_error", None)

    want_catalog = mcp_records is None and mcp_error is None
    captured_mcp, capture_degraded = _capture_mcp_sources(
        service, capture_catalog=want_catalog
    )

    def _run_sync(*, force_mcp_degraded: bool = False) -> ConsoleToolInventorySnapshot:
        resolved_skills_ctx = skills_context
        resolved_skills_err = skills_error
        if (
            resolved_skills_ctx is None
            and resolved_skills_err is None
            and skills_svc is not None
        ):
            get_context = getattr(skills_svc, "get_context", None)
            if callable(get_context):
                try:
                    raw_res = get_context(mode="local")
                    raw_ctx = (
                        asyncio.run(raw_res)
                        if inspect.isawaitable(raw_res)
                        else raw_res
                    )
                    resolved_skills_ctx = (
                        dict(raw_ctx) if isinstance(raw_ctx, Mapping) else {}
                    )
                except Exception as exc:  # noqa: BLE001 -- partial degradation
                    logger.warning(
                        "Off-loop skill inventory read failed (exception_type={})",
                        type(exc).__name__,
                    )
                    resolved_skills_err = _DEGRADED_GROUP_NOTICE

        mcp_degraded_now = force_mcp_degraded or capture_degraded
        resolved_mcp_records = mcp_records
        resolved_mcp_error = (
            _DEGRADED_GROUP_NOTICE
            if mcp_degraded_now and mcp_error is None
            else mcp_error
        )
        if (
            resolved_mcp_records is None
            and resolved_mcp_error is None
            and service is not None
        ):
            catalog_fn = (
                captured_mcp.catalog_callback
                if captured_mcp is not None and captured_mcp.catalog_callback is not None
                else getattr(service, "local_external_catalog", None)
            )
            if callable(catalog_fn):
                try:
                    with _producer_operation(service):
                        if captured_mcp is not None:
                            captured_mcp.require_current()
                        raw_res = catalog_fn()
                        raw_records = (
                            asyncio.run(raw_res)
                            if inspect.isawaitable(raw_res)
                            else raw_res
                        )
                        if captured_mcp is not None:
                            captured_mcp.require_current()
                    resolved_mcp_records = [
                        dict(row)
                        for row in (raw_records or ())
                        if isinstance(row, Mapping)
                    ]
                except RecoveryRequired:
                    resolved_mcp_error = _DEGRADED_GROUP_NOTICE
                except Exception as exc:  # noqa: BLE001 -- partial degradation
                    logger.warning(
                        "Off-loop MCP catalog read failed (exception_type={})",
                        type(exc).__name__,
                    )
                    resolved_mcp_error = _DEGRADED_GROUP_NOTICE

        mcp_degraded_now = mcp_degraded_now or (resolved_mcp_error is not None)
        return build_console_tool_inventory(
            app=app,
            session_id=session_id,
            unified_mcp_service=None if mcp_degraded_now else service,
            skills_context=resolved_skills_ctx,
            skills_error=resolved_skills_err,
            mcp_records=() if mcp_degraded_now and resolved_mcp_records is None else resolved_mcp_records,
            mcp_error=resolved_mcp_error,
            _captured_mcp_sources=None if mcp_degraded_now else captured_mcp,
            **kwargs,
        )

    read_reads = preparation_reads if preparation_reads is not None else set()
    read_creator = creator if creator is not None else object()
    caller_require_current = require_current or (lambda: None)
    mcp_capture_failed = [False]

    def _combined_require_current() -> None:
        caller_require_current()
        if captured_mcp is not None:
            try:
                captured_mcp.require_current()
            except RecoveryRequired:
                mcp_capture_failed[0] = True
                raise

    try:
        return await run_preparation_read(
            _run_sync,
            creator=read_creator,
            session_id=session_id,
            reads=read_reads,
            require_current=_combined_require_current,
        )
    except RecoveryRequired:
        if not mcp_capture_failed[0]:
            raise
        return await run_preparation_read(
            lambda: _run_sync(force_mcp_degraded=True),
            creator=read_creator,
            session_id=session_id,
            reads=read_reads,
            require_current=caller_require_current,
        )
