"""Recovery admission for local Radar requests (ADR-126 and ADR-420)."""

from __future__ import annotations

import asyncio
import inspect

from ..Backup_Recovery.activation import execution_allowed, execution_scope
from .db_offload import run_db_off_loop

OWNERS = ("config", "db.subscriptions")


def active(db) -> bool:
    """Check admission before reserving capacity or resolving a route."""
    return execution_allowed(OWNERS, db.db_path)


async def invoke(db, call, *args, before_call=None, **kwargs):
    """Hold admission across the actual effect, even if its waiter is cancelled."""
    if not inspect.iscoroutinefunction(call):
        loop = asyncio.get_running_loop()

        def send():
            with execution_scope(OWNERS, db.db_path) as allowed:
                if not allowed:
                    raise PermissionError("Review restored subscriptions and settings")
                if before_call is not None:
                    # A private in-memory connection lives on the event loop.
                    if db.is_memory_db:
                        check = run_db_off_loop(db, before_call)
                        approved = asyncio.run_coroutine_threadsafe(
                            check, loop
                        ).result()
                    else:
                        approved = before_call()
                    if not approved:
                        raise PermissionError("Analysis approval changed")
                return call(*args, **kwargs)

        if before_call is not None and not db.is_memory_db:
            result = await run_db_off_loop(db, send)
        else:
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
        if result is not None:
            return await result
        if before_call is not None and not await run_db_off_loop(db, before_call):
            raise PermissionError("Analysis approval changed")
        return await call(*args, **kwargs)
    finally:
        await asyncio.to_thread(scope.release)
