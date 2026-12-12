"""One bounded wait for the Watchlists UI tests."""

from __future__ import annotations

import asyncio
import time
from collections.abc import Callable

_LIMIT_SECONDS = 20.0


async def wait_until(pilot, predicate: Callable[[], object]) -> bool:
    """Pause until ``predicate()`` holds; return whether it did in time.

    Bounded by time, not by a number of ``pilot.pause()`` calls. A bare pause
    returns at once while the process is idle, and it is idle while it waits
    on a thread or a helper process, so on a loaded machine a fixed count ran
    out before the work it waited for could finish (TASK-46080). The bare
    pause stays, ahead of each check: it lets what is already queued finish.
    """
    deadline = time.monotonic() + _LIMIT_SECONDS
    while True:
        await pilot.pause()
        if predicate():
            return True
        if time.monotonic() >= deadline:
            return False
        await asyncio.sleep(0.02)


async def until(pilot, predicate: Callable[[], object], what: str) -> None:
    """``wait_until``, failing the test by name when it does not happen."""
    assert await wait_until(pilot, predicate), f"timed out waiting for {what}"
