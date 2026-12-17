"""The Personas library's row reload after a delete, and the delete latch that spans it (TASK-47523)."""

from __future__ import annotations

import asyncio
from typing import Any

from textual.worker import Worker, WorkerCancelled


async def _wait_unless_superseded(worker: Worker[Any]) -> None:
    """Wait for ``worker``; a newer exclusive run cancelling it counts as done.

    So a caller's toast follows the redraw, unless a newer reload superseded
    the waited one; that reload then redraws on its own, after the wait ends.

    Textual's ``Worker.wait()`` also reports the WAITER's own cancellation as
    ``WorkerCancelled``. Swallowing that let a cancelled bulk delete run its
    tail on a removed screen (TASK-47523), so it is re-raised here.
    """
    try:
        await worker.wait()
    except WorkerCancelled:
        task = asyncio.current_task()
        if task is not None and task.cancelling():
            raise asyncio.CancelledError from None


async def _refresh_kind_rows(screen: Any, kind: str) -> None:
    """Reload ``screen``'s library rows for the deleted items' ``kind`` (F-040).

    ``PersonasScreen._refresh_rows_after_delete`` is an alias of it.

    Args:
        screen: The Personas screen whose rows are reloaded.
        kind: "character", "persona", "dictionary" or "lore".
    """
    if kind == "character":
        await screen.character_handler.refresh_character_list()
    elif kind == "persona":
        # Both persona deletes (bulk and single) wait here, holding the delete
        # latch through the list read (HTTP in server mode): intended, since
        # the deleted rows stay listed until the read ends. A newer reload
        # (mode button, Retry) supersedes the wait and so releases the latch.
        await _wait_unless_superseded(screen._refresh_profile_rows_worker())
    elif kind == "dictionary":
        await screen._render_dictionary_rows(query=screen.state.search_query)
    elif kind == "lore":
        await screen._render_lore_rows(query=screen.state.search_query)


def _delete_still_finishing(screen: Any) -> bool:
    """Whether a delete still holds ``screen``'s delete latch; if so, say so.

    The Delete entry points ask this before the unsaved guard, so a Delete
    pressed meanwhile opens no discard dialog, drops no edits and bumps no
    import intent (TASK-47523).
    """
    if screen._delete_dialog_active:
        screen._notify("A delete is still finishing.", "warning")
    return screen._delete_dialog_active
