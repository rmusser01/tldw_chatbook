"""What the Console's Tools chip says once a send is planned (TASK-47904).

The chip read "Tools: 3 available" while the request carried no tools: it
counted the configured tools, and after planning it showed only a count, or
nothing at all when that count was zero. The planner now hands the chip what
the send carries, the size of those schemas, and why the send carries fewer
tools than the chat has.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

#: The two cases of ``plain_chat_tool_surface.SMALL_WINDOW_NOTE`` ("a small
#: or not-yet-known context window"), short enough for the status strip,
#: which has no tooltip.
WINDOW_UNKNOWN = "context window not yet known"
WINDOW_TOO_SMALL = "context window too small"


@dataclass(frozen=True, slots=True)
class ToolSurfaceSelection:
    """The tools one planned send carries.

    Attributes:
        sent: Tool schemas the request carries, runtime tools included.
        schema_tokens: Their measured size on the wire.
        shortfall: Why the send carries fewer tools than the chat has; empty
            when it carries all of them.
    """

    sent: int
    schema_tokens: int = 0
    shortfall: str = ""


def select_tool_surface(plan: Any, resolution: Any) -> ToolSurfaceSelection:
    """Describe what ``plan``'s first request carries, for the Tools chip.

    Args:
        plan: The send's ``ConsoleFirstRequestPlan``.
        resolution: The send's provider resolution; its ``context_window``
            says whether the window was verified.

    Returns:
        The selection. A chat tool the request leaves out (it carries only
        the discovery tools, a smaller set, or none) sets ``shortfall``.
    """
    from tldw_chatbook.Agents.agent_service import catalog_schema_tokens
    from tldw_chatbook.Agents.agent_models import MESSAGE_TOOL_NAMES

    schemas = plan.schemas
    carried = tuple(schemas.runtime_schemas) + tuple(schemas.active_schemas)
    sent_names = {schema.name for schema in carried}
    allowed = frozenset(plan.allowed_tools)
    try:
        withheld = any(
            entry.name in allowed
            and entry.name not in MESSAGE_TOOL_NAMES
            and entry.name not in sent_names
            for entry in plan.registry.list_catalog()
        )
    except Exception:  # noqa: BLE001 -- a chip never breaks a send
        withheld = False
    config = plan.config
    try:
        tokens = catalog_schema_tokens(
            carried,
            model=config.model,
            api_endpoint=plan.api_endpoint,
            native_tools=config.native_tools,
            reasoning_replay=config.reasoning_replay,
        )
    except Exception:  # noqa: BLE001 -- the size is shown only when measured
        tokens = 0
    verified = getattr(getattr(resolution, "context_window", None), "verified", False)
    shortfall = (WINDOW_TOO_SMALL if verified is True else WINDOW_UNKNOWN) if withheld else ""
    return ToolSurfaceSelection(len(carried), tokens, shortfall)


def selected_tools_text(selection: ToolSurfaceSelection) -> str:
    """The chip text after planning, without the ``Tools:`` prefix.

    Returns ``"—"`` (the chip hides) only when the chat has no tools at all.
    """
    from .cost_display import format_token_count

    if not selection.sent:
        return f"none sent ({selection.shortfall})" if selection.shortfall else "—"
    count = (
        f"{selection.sent} sent ({selection.shortfall})"
        if selection.shortfall
        else f"{selection.sent} offered"
    )
    if selection.schema_tokens <= 0:
        return count
    return f"{count} · {format_token_count(selection.schema_tokens)} tokens"
