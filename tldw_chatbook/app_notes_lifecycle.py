"""Settle the application-owned Notes runtime without constructing it on teardown."""

import asyncio


async def shutdown_notes_sync_runtime(self) -> None:
    """Settle the application-owned lasting-sync runtime exactly once."""

    # TASK-21108: a runtime that was never built was never started, so
    # there is nothing to settle -- and reading the lazy property here
    # would construct one purely to shut it down.
    if getattr(self, "_notes_sync_runtime_owner", None) is None:
        return
    task = getattr(self, "_notes_sync_runtime_shutdown_task", None)
    if task is None:
        task = asyncio.create_task(
            self.notes_sync_runtime_owner.shutdown(),
            name="shutdown_notes_sync_runtime",
        )
        self._notes_sync_runtime_shutdown_task = task
    await asyncio.shield(task)
