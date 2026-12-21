"""Recovery admission for local Radar requests (ADR-126 and ADR-420)."""

from __future__ import annotations

import asyncio
import inspect

from ..Backup_Recovery.activation import execution_allowed, execution_scope

OWNERS = ("config", "db.subscriptions")


def active(db) -> bool:
    """Check admission before reserving capacity or resolving a route."""
    return execution_allowed(OWNERS, db.db_path)


async def invoke(db, call, *args, **kwargs):
    """Hold admission across the actual effect, even if its waiter is cancelled."""
    if not inspect.iscoroutinefunction(call):

        def send():
            with execution_scope(OWNERS, db.db_path) as allowed:
                if not allowed:
                    raise PermissionError("Review restored subscriptions and settings")
                return call(*args, **kwargs)

        result = await asyncio.to_thread(send)
        if not inspect.isawaitable(result):
            return result
    else:
        result = None

    from ..Scheduling.scheduler.loop import _OffLoopExecutionScope

    scope = _OffLoopExecutionScope(OWNERS, db.db_path)
    try:
        if not await asyncio.to_thread(scope.enter):
            if inspect.iscoroutine(result):
                result.close()
            raise PermissionError("Review restored subscriptions and settings")
        return await (result if result is not None else call(*args, **kwargs))
    finally:
        await asyncio.to_thread(scope.release)
