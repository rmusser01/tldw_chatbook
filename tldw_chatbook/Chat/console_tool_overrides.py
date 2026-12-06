"""Pure per-session narrow-only Console tool override helpers and re-exports."""

from __future__ import annotations

from collections.abc import Collection

from tldw_chatbook.Chat.console_chat_models import (
    MAX_DISABLED_TOOLS as MAX_DISABLED_TOOLS,
    MAX_TOOL_ID_LENGTH as MAX_TOOL_ID_LENGTH,
    NON_TOGGLEABLE_TOOL_IDS as NON_TOGGLEABLE_TOOL_IDS,
    TOOL_OVERRIDES_SCHEMA_VERSION as TOOL_OVERRIDES_SCHEMA_VERSION,
    ConsoleSessionToolOverrides as ConsoleSessionToolOverrides,
    ToolOverrideConflictError as ToolOverrideConflictError,
    ToolOverrideReadStatus as ToolOverrideReadStatus,
    decode_tool_overrides as decode_tool_overrides,
    encode_tool_overrides as encode_tool_overrides,
    is_valid_canonical_tool_id as is_valid_canonical_tool_id,
    mcp_canonical_tool_id as mcp_canonical_tool_id,
    split_disabled_tool_ids as split_disabled_tool_ids,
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


__all__ = [
    "TOOL_OVERRIDES_SCHEMA_VERSION",
    "MAX_DISABLED_TOOLS",
    "MAX_TOOL_ID_LENGTH",
    "NON_TOGGLEABLE_TOOL_IDS",
    "ToolOverrideReadStatus",
    "ToolOverrideConflictError",
    "ConsoleSessionToolOverrides",
    "mcp_canonical_tool_id",
    "is_valid_canonical_tool_id",
    "split_disabled_tool_ids",
    "encode_tool_overrides",
    "decode_tool_overrides",
    "with_tool_toggled",
    "with_group_toggled",
    "reset_tool_overrides",
    "tool_override_send_refusal_reason",
]
