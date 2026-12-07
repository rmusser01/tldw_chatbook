"""Fresh host authority at the actual MCP tools/call transport handoff."""

from __future__ import annotations

from collections.abc import Awaitable, Callable, Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass

from .tool_results import MCPDispatchObservation, current_dispatch, observe_dispatch

type CurrentCheck = Callable[[], None]
type NativeCheck = Callable[[], Awaitable[object]]


class ToolDispatchRefused(PermissionError):
    """A live host check refused before handing the call to the transport."""


@dataclass(frozen=True)
class _ToolCheck:
    observation: MCPDispatchObservation
    current: CurrentCheck | None
    native: NativeCheck | None


_checks: ContextVar[tuple[_ToolCheck, ...]] = ContextVar("mcp_wire_checks", default=())


@contextmanager
def tool_dispatch_check(
    *, current: CurrentCheck | None = None, native: NativeCheck | None = None
) -> Iterator[None]:
    """Bind a check to this call's observation, including an owned request child."""
    observation = current_dispatch()
    token = _checks.set((*_checks.get(), _ToolCheck(observation, current, native)))
    try:
        with observe_dispatch(observation):
            yield
    finally:
        _checks.reset(token)


async def require_tool_dispatch(observation: MCPDispatchObservation) -> None:
    """Finish native validation, then recheck live state immediately before sending."""
    from tldw_chatbook.Agents.mcp_tool_provider import check_mcp_invocation_policies

    current_checks = []
    try:
        # Recheck the innermost connection first and the outer automatic-work
        # authority last. All receive their live-state check after every await.
        for check in reversed(_checks.get()):
            if check.observation is not observation:
                continue
            if check.native is not None:
                receipt = await check.native()
                if callable(receipt):
                    current_checks.append(receipt)
            if check.current is not None:
                current_checks.append(check.current)
        check_mcp_invocation_policies()
        for current in current_checks:
            current()
    except Exception:
        raise ToolDispatchRefused("mcp_tool_authority_revoked") from None
