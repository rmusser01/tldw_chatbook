"""Hold a widget inside its removal window (TASK-47106).

Textual 8.2.8 removes a node in this order: it marks the subtree
``_pruning``, closes the node's queue (``_closing``), lets its children
leave one by one, and only then dispatches Unmount, which cancels the
node's own workers. ``is_mounted`` and ``is_attached`` stay True throughout.
``hold_exit`` keeps one child from leaving, so the window (the other
children gone, the node not yet unmounted) stays open until ``gate`` is set.
"""

from __future__ import annotations

import asyncio
from collections.abc import Callable


def hold_exit(node, gate: asyncio.Event) -> None:
    """Make ``node`` wait for ``gate`` before it leaves the DOM."""
    native = node._message_loop_exit

    async def held() -> None:
        await gate.wait()
        await native()

    node._message_loop_exit = held


async def until(
    predicate: Callable[[], object],
    message: str = "the condition never held",
    timeout: float = 5,
) -> None:
    """Yield to the loop until ``predicate()`` holds.

    Raises:
        AssertionError: ``message``, once ``timeout`` seconds pass first.
    """
    try:
        async with asyncio.timeout(timeout):
            while not predicate():
                await asyncio.sleep(0.005)
    except TimeoutError:
        raise AssertionError(f"after {timeout}s: {message}") from None
