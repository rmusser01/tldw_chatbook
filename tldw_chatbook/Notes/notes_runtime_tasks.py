"""Task accounting and draft-store work for the existing Notes runtime owner."""

from __future__ import annotations

import asyncio
from collections.abc import Callable
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from .notes_sync_runtime import NotesSyncRuntimeOwner


async def run_draft_recovery(
    self: NotesSyncRuntimeOwner, operation: Callable[..., Any], *args: object
) -> Any:
    """Retain the native write through cancellation and ordinary shutdown."""
    if self._closing:
        raise RuntimeError("Draft recovery is shutting down.")
    task = self._register_task("note_drafts")
    try:
        return await self._maintenance_offload(operation, *args)
    finally:
        self._finish_task("note_drafts", task)


def register_task(self: NotesSyncRuntimeOwner, root_id: str) -> asyncio.Task[object]:
    """Make this coroutine's store work visible to settle()/shutdown.

    task-21101 review round: pause_root, resume_root, and review_setup
    touch the held-connection store but were invisible to settle(), so
    _shutdown_once could close the store while their pool thread held a
    checked-out connection. Unlike _admit_task, registration does not
    gate on _closed_roots -- resume_root must run on a closed root, and
    pause_root closes its own root as it starts.
    """

    task = asyncio.current_task()
    if task is None:
        raise RuntimeError("runtime_task_required")
    self._active_tasks.setdefault(root_id, set()).add(task)
    return task

def finish_task(self: NotesSyncRuntimeOwner, root_id: str, task: asyncio.Task[object]) -> None:
    tasks = self._active_tasks.get(root_id)
    if tasks is None:
        return
    tasks.discard(task)
    if not tasks:
        self._active_tasks.pop(root_id, None)
