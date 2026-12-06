"""Pure per-session narrow-only Console tool override contracts and codec."""

from __future__ import annotations

from collections.abc import Collection
from dataclasses import dataclass
from enum import Enum
import json
import re

from tldw_chatbook.Utils.input_validation import StrictJSONError, strict_json_loads

TOOL_OVERRIDES_SCHEMA_VERSION = 1
MAX_DISABLED_TOOLS = 512
MAX_TOOL_ID_LENGTH = 256
NON_TOGGLEABLE_TOOL_IDS: frozenset[str] = frozenset(
    {"runtime:find_tools", "runtime:load_tools"}
)

_ALLOWED_NON_MCP_SOURCES: frozenset[str] = frozenset(
    {
        "builtin",
        "local",
        "raw_shell",
        "virtual_cli",
        "canvas",
        "library",
        "library_rag",
        "personal-context",
        "plugin_mcp",
        "profile",
        "code_review",
        "archive_recovery",
        "skill",
        "runtime",
    }
)
_SEGMENT_RE = re.compile(r"^[A-Za-z0-9._/@:-]+$")


class ToolOverrideReadStatus(Enum):
    """Hydration and integrity state of a session's stored tool overrides."""

    ABSENT = "absent"
    VALID = "valid"
    UNHYDRATED = "unhydrated"
    CORRUPT = "corrupt"


class ToolOverrideConflictError(RuntimeError):
    """Raised when a CAS write sees a stale revision or invalid override state."""


@dataclass(frozen=True, slots=True)
class ConsoleSessionToolOverrides:
    """Immutable per-session narrow-only tool disable overrides."""

    disabled_tools: frozenset[str] = frozenset()
    revision: int = 0
    read_status: ToolOverrideReadStatus = ToolOverrideReadStatus.ABSENT
    error_detail: str | None = None

    @property
    def blocks_send(self) -> bool:
        """True when persistence state must fail closed before Send."""
        return self.read_status in {
            ToolOverrideReadStatus.UNHYDRATED,
            ToolOverrideReadStatus.CORRUPT,
        }


def mcp_canonical_tool_id(server_key: str, raw_tool_name: str) -> str:
    """Build the canonical override key for an MCP hub tool.

    Args:
        server_key: Canonical MCP server identifier (e.g. ``builtin:tldw_chatbook``).
        raw_tool_name: Tool name exposed by that server.

    Returns:
        Canonical override key formatted as ``mcp:<server_key>::<raw_tool_name>``.
    """
    return f"mcp:{server_key}::{raw_tool_name}"


def is_valid_canonical_tool_id(tool_id: str) -> bool:
    """Return True when ``tool_id`` is a valid toggleable canonical tool key.

    Args:
        tool_id: Candidate canonical tool key.

    Returns:
        True if ``tool_id`` is well-formed and toggleable; False otherwise.
    """
    if not isinstance(tool_id, str) or not tool_id or len(tool_id) > MAX_TOOL_ID_LENGTH:
        return False
    if tool_id in NON_TOGGLEABLE_TOOL_IDS:
        return False
    if any(ch.isspace() or ord(ch) < 32 for ch in tool_id):
        return False
    if tool_id.startswith("mcp:"):
        body = tool_id[4:]
        if "::" not in body:
            return False
        server_key, raw_name = body.split("::", 1)
        return bool(
            server_key
            and raw_name
            and "::" not in raw_name
            and _SEGMENT_RE.match(server_key)
            and _SEGMENT_RE.match(raw_name)
        )
    if "::" in tool_id or ":" not in tool_id:
        return False
    source, name = tool_id.split(":", 1)
    return bool(
        source in _ALLOWED_NON_MCP_SOURCES
        and name
        and ":" not in name
        and _SEGMENT_RE.match(name)
    )


def split_disabled_tool_ids(
    disabled_tools: Collection[str],
) -> tuple[frozenset[str], frozenset[str], frozenset[str]]:
    """Partition valid disabled keys into ``(all_ids, mcp_hub_tool_ids, runtime_names)``.

    Args:
        disabled_tools: Collection of candidate canonical tool keys.

    Returns:
        Tuple of ``(all_valid_ids, mcp_hub_tool_ids, runtime_tool_names)``.
    """
    valid = frozenset(k for k in disabled_tools if is_valid_canonical_tool_id(k))
    mcp_hub_ids = frozenset(k[4:] for k in valid if k.startswith("mcp:"))
    runtime_names = frozenset(k[8:] for k in valid if k.startswith("runtime:"))
    return valid, mcp_hub_ids, runtime_names


def encode_tool_overrides(overrides: ConsoleSessionToolOverrides) -> str:
    """Serialize validated overrides to deterministic JSON.

    Args:
        overrides: Override snapshot to serialize.

    Returns:
        Compact deterministic ASCII JSON string.

    Raises:
        ValueError: If overrides are unhydrated/corrupt, exceed the entry cap,
            or contain any invalid or non-toggleable tool ID.
    """
    if overrides.read_status in {
        ToolOverrideReadStatus.UNHYDRATED,
        ToolOverrideReadStatus.CORRUPT,
    }:
        raise ValueError("Cannot serialize unhydrated or corrupt tool overrides")
    disabled = sorted(overrides.disabled_tools)
    if len(disabled) > MAX_DISABLED_TOOLS:
        raise ValueError(f"Too many disabled tools (max {MAX_DISABLED_TOOLS})")
    for item in disabled:
        if not is_valid_canonical_tool_id(item):
            raise ValueError(f"Invalid canonical tool id: {item!r}")
    return json.dumps(
        {"v": TOOL_OVERRIDES_SCHEMA_VERSION, "disabled": disabled},
        separators=(",", ":"),
        ensure_ascii=True,
    )


def decode_tool_overrides(
    raw_json: str | None, *, revision: int = 0
) -> ConsoleSessionToolOverrides:
    """Strictly parse stored override JSON; malformed payloads fail closed as CORRUPT.

    Args:
        raw_json: Raw JSON string from persistence, or ``None`` if absent.
        revision: Storage CAS revision associated with the loaded payload.

    Returns:
        Parsed :class:`ConsoleSessionToolOverrides`. Never raises on corrupt input;
        returns ``CORRUPT`` with empty ``disabled_tools`` and ``error_detail`` instead.
    """
    if raw_json is None:
        return ConsoleSessionToolOverrides(
            disabled_tools=frozenset(),
            revision=revision,
            read_status=ToolOverrideReadStatus.ABSENT,
        )
    if not isinstance(raw_json, str):
        return ConsoleSessionToolOverrides(
            revision=revision,
            read_status=ToolOverrideReadStatus.CORRUPT,
            error_detail="Stored tool overrides must be a JSON string.",
        )
    try:
        payload = strict_json_loads(raw_json)
    except (StrictJSONError, ValueError, TypeError) as exc:
        return ConsoleSessionToolOverrides(
            revision=revision,
            read_status=ToolOverrideReadStatus.CORRUPT,
            error_detail=f"Invalid tool overrides JSON: {exc}",
        )
    if not isinstance(payload, dict) or set(payload.keys()) != {"v", "disabled"}:
        return ConsoleSessionToolOverrides(
            revision=revision,
            read_status=ToolOverrideReadStatus.CORRUPT,
            error_detail="Unexpected tool overrides JSON structure.",
        )
    version = payload.get("v")
    if type(version) is not int or version != TOOL_OVERRIDES_SCHEMA_VERSION:
        return ConsoleSessionToolOverrides(
            revision=revision,
            read_status=ToolOverrideReadStatus.CORRUPT,
            error_detail="Unsupported tool overrides schema version.",
        )
    disabled_raw = payload.get("disabled")
    if not isinstance(disabled_raw, list) or len(disabled_raw) > MAX_DISABLED_TOOLS:
        return ConsoleSessionToolOverrides(
            revision=revision,
            read_status=ToolOverrideReadStatus.CORRUPT,
            error_detail="Invalid disabled tool list.",
        )
    seen: set[str] = set()
    for entry in disabled_raw:
        if not is_valid_canonical_tool_id(entry) or entry in seen:
            return ConsoleSessionToolOverrides(
                revision=revision,
                read_status=ToolOverrideReadStatus.CORRUPT,
                error_detail=f"Invalid or duplicate tool override entry: {entry!r}",
            )
        seen.add(entry)
    return ConsoleSessionToolOverrides(
        disabled_tools=frozenset(seen),
        revision=revision,
        read_status=ToolOverrideReadStatus.VALID,
    )


def with_tool_toggled(
    overrides: ConsoleSessionToolOverrides,
    canonical_id: str,
    *,
    disabled: bool | None = None,
) -> ConsoleSessionToolOverrides:
    """Return a new override snapshot with ``canonical_id`` toggled or set.

    Args:
        overrides: Current override snapshot.
        canonical_id: Valid toggleable canonical tool key.
        disabled: Optional explicit target state (``None`` flips current state).

    Returns:
        Updated snapshot (or ``overrides`` unchanged if target matches current state).

    Raises:
        ValueError: If ``overrides`` blocks send, ``canonical_id`` is invalid/plumbing,
            or adding the entry exceeds ``MAX_DISABLED_TOOLS``.
    """
    if overrides.blocks_send:
        raise ValueError("Cannot toggle while tool overrides are unhydrated or corrupt")
    if not is_valid_canonical_tool_id(canonical_id):
        raise ValueError(f"Non-toggleable or invalid tool id: {canonical_id!r}")
    currently_disabled = canonical_id in overrides.disabled_tools
    target = (not currently_disabled) if disabled is None else bool(disabled)
    if target == currently_disabled:
        return overrides
    updated = (
        overrides.disabled_tools | {canonical_id}
        if target
        else overrides.disabled_tools - {canonical_id}
    )
    if len(updated) > MAX_DISABLED_TOOLS:
        raise ValueError(f"Too many disabled tools (max {MAX_DISABLED_TOOLS})")
    return ConsoleSessionToolOverrides(
        disabled_tools=updated,
        revision=overrides.revision + 1,
        read_status=ToolOverrideReadStatus.VALID if updated else ToolOverrideReadStatus.ABSENT,
    )


def with_group_toggled(
    overrides: ConsoleSessionToolOverrides,
    canonical_ids: Collection[str],
    *,
    disabled: bool,
) -> ConsoleSessionToolOverrides:
    """Bulk-disable or bulk-enable all valid toggleable IDs in a group.

    Args:
        overrides: Current override snapshot.
        canonical_ids: Candidate canonical tool IDs (non-toggleable IDs are skipped).
        disabled: ``True`` to disable all valid IDs; ``False`` to re-enable them.

    Returns:
        Updated snapshot (or ``overrides`` unchanged if no effective change occurs).

    Raises:
        ValueError: If ``overrides`` blocks send or result exceeds ``MAX_DISABLED_TOOLS``.
    """
    if overrides.blocks_send:
        raise ValueError("Cannot toggle while tool overrides are unhydrated or corrupt")
    valid = frozenset(k for k in canonical_ids if is_valid_canonical_tool_id(k))
    updated = (
        overrides.disabled_tools | valid
        if disabled
        else overrides.disabled_tools - valid
    )
    if updated == overrides.disabled_tools:
        return overrides
    if len(updated) > MAX_DISABLED_TOOLS:
        raise ValueError(f"Too many disabled tools (max {MAX_DISABLED_TOOLS})")
    return ConsoleSessionToolOverrides(
        disabled_tools=updated,
        revision=overrides.revision + 1,
        read_status=ToolOverrideReadStatus.VALID if updated else ToolOverrideReadStatus.ABSENT,
    )


def reset_tool_overrides(
    overrides: ConsoleSessionToolOverrides,
) -> ConsoleSessionToolOverrides:
    """Clear all disabled tools (also clears CORRUPT recovery state).

    Args:
        overrides: Current override snapshot.

    Returns:
        Empty override snapshot with ``read_status=ABSENT`` and incremented revision.
    """
    return ConsoleSessionToolOverrides(
        disabled_tools=frozenset(),
        revision=overrides.revision + 1,
        read_status=ToolOverrideReadStatus.ABSENT,
    )


def tool_override_send_refusal_reason(
    overrides: ConsoleSessionToolOverrides,
) -> str | None:
    """Return distinct fail-closed Send refusal copy when overrides block Send.

    Args:
        overrides: Session override snapshot to inspect.

    Returns:
        Actionable user-facing refusal message for ``UNHYDRATED`` or
        ``CORRUPT`` states, or ``None`` when Send is not blocked.
    """
    if overrides.read_status is ToolOverrideReadStatus.UNHYDRATED:
        return "Tool overrides are still loading; wait and Send again."
    if overrides.read_status is ToolOverrideReadStatus.CORRUPT:
        return (
            "Stored tool overrides are corrupt; Recovery required — "
            "reset tool overrides before sending."
        )
    return None
