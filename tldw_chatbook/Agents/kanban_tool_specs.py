"""The six local Kanban tool specs (TASK-43781).

A module of its own rather than more lines in ``local_tool_provider``: that
module is pinned by the size ratchet, and six specs plus their tables belong
with the feature. The provider owns only the ``[tools]`` gate and forwards
the service here.
"""

from __future__ import annotations

from types import MappingProxyType

from tldw_chatbook.Tools.kanban_tool_service import KanbanToolService

from .local_tool_provider import (
    LocalApprovalEffect,
    LocalToolExposure,
    LocalToolSpec,
    ToolExecutionPolicy,
)
#: ``[tools] kanban_tools_enabled``, default OFF (opt-in). Mutating tools
#: still ask through the mutates floor.
KANBAN_TOOLS_GATE_KEY = "kanban_tools_enabled"
KANBAN_TOOLS_DEFAULT_ENABLED = False

#: Read tools first, then mutating ones: ``read_only`` slices on this count.
KANBAN_TOOL_NAMES: tuple[str, ...] = (
    "kanban_list_boards",
    "kanban_list_cards",
    "kanban_get_card",
    "kanban_move_card",
    "kanban_update_card",
    "kanban_add_comment",
)
KANBAN_READ_TOOL_COUNT = 3

#: Every Kanban tool acts on the user's own local store, never a worktree.
_WORKTREE_EFFECT = "none"


def kanban_specs(
    kanban_service: KanbanToolService, *, read_only: bool = False
) -> list[LocalToolSpec]:
    """The six Console-only local Kanban specs, three reads then three writes.

    The mutating tools are omitted whenever either side says read-only:
    the ``read_only`` argument, or the service's own flag (which the
    Console wiring sets for a temporary chat, whose changes must not
    reach the durable store).

    Args:
        kanban_service: Sync facade over ``LocalKanbanService``.
        read_only: Also omit the three mutating tools.
    """
    console_only = LocalToolExposure.CONSOLE_ONLY
    reads = [
        LocalToolSpec(
            worktree_effect=_WORKTREE_EFFECT,
            name="kanban_list_boards",
            description="List the user's local Kanban boards.",
            parameters={
                "type": "object",
                "properties": {
                    "include_archived": {"type": "boolean", "default": False},
                },
                "additionalProperties": False,
            },
            handler=kanban_service.list_boards,
            exposure=console_only,
            approval_effects=(LocalApprovalEffect.PRIVATE_READ,),
            tags=(),
        ),
        LocalToolSpec(
            worktree_effect=_WORKTREE_EFFECT,
            name="kanban_list_cards",
            description=(
                "List cards on a local Kanban board (optionally one list_id) "
                "with the board's lists (id, name, position)."
            ),
            parameters={
                "type": "object",
                "properties": {
                    "board_id": {"type": "integer", "minimum": 1},
                    "list_id": {"type": "integer", "minimum": 1},
                    "include_archived": {"type": "boolean", "default": False},
                },
                "required": ["board_id"],
                "additionalProperties": False,
            },
            handler=kanban_service.list_cards,
            exposure=console_only,
            approval_effects=(LocalApprovalEffect.PRIVATE_READ,),
            tags=(),
        ),
        LocalToolSpec(
            worktree_effect=_WORKTREE_EFFECT,
            name="kanban_get_card",
            description="Fetch a single local Kanban card by card_id.",
            parameters={
                "type": "object",
                "properties": {"card_id": {"type": "integer", "minimum": 1}},
                "required": ["card_id"],
                "additionalProperties": False,
            },
            handler=kanban_service.get_card,
            exposure=console_only,
            approval_effects=(LocalApprovalEffect.PRIVATE_READ,),
            tags=(),
        ),
    ]
    if read_only or kanban_service.read_only:
        return reads
    mutating = dict(
        exposure=console_only,
        approval_effects=(LocalApprovalEffect.MUTATES_LOCAL,),
        execution_policy=ToolExecutionPolicy.DEFINITIVE_AFTER_START,
        tags=("mutates",),
    )
    return reads + [
        LocalToolSpec(
            worktree_effect=_WORKTREE_EFFECT,
            name="kanban_move_card",
            description="Move a local Kanban card to another list (column).",
            parameters={
                "type": "object",
                "properties": {
                    "card_id": {"type": "integer", "minimum": 1},
                    "target_list_id": {"type": "integer", "minimum": 1},
                    "position": {"type": "integer", "minimum": 0},
                },
                "required": ["card_id", "target_list_id"],
                "additionalProperties": False,
            },
            handler=kanban_service.move_card,
            **mutating,
        ),
        LocalToolSpec(
            worktree_effect=_WORKTREE_EFFECT,
            name="kanban_update_card",
            description=(
                "Update a local Kanban card's title, description, priority, or "
                "metadata (optional expected_version for optimistic locking)."
            ),
            parameters={
                "type": "object",
                "properties": {
                    "card_id": {"type": "integer", "minimum": 1},
                    "title": {"type": "string", "minLength": 1, "maxLength": 500},
                    "description": {"type": "string", "maxLength": 50_000},
                    "priority": {
                        "type": "string",
                        "enum": ["low", "medium", "high", "urgent"],
                    },
                    "metadata": {"type": "object"},
                    "expected_version": {"type": "integer", "minimum": 1},
                },
                "required": ["card_id"],
                "additionalProperties": False,
            },
            handler=kanban_service.update_card,
            **mutating,
        ),
        LocalToolSpec(
            worktree_effect=_WORKTREE_EFFECT,
            name="kanban_add_comment",
            description="Add a comment to a local Kanban card.",
            parameters={
                "type": "object",
                "properties": {
                    "card_id": {"type": "integer", "minimum": 1},
                    "content": {"type": "string", "minLength": 1, "maxLength": 20_000},
                },
                "required": ["card_id", "content"],
                "additionalProperties": False,
            },
            handler=kanban_service.add_comment,
            **mutating,
        ),
    ]
