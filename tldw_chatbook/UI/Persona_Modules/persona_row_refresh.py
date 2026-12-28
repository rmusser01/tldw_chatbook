"""The Personas library's row reload after a delete (and the latch that spans it, TASK-47523) or an import."""

from __future__ import annotations

import asyncio
from typing import Any

from textual.css.query import QueryError
from textual.worker import Worker, WorkerCancelled

from tldw_chatbook.UI.Persona_Modules.roleplay_list_window_state import (
    MODE_FOR_KIND,
    ListAnchor,
)
from tldw_chatbook.Widgets.Persona_Widgets.personas_library_pane import (
    PersonasLibraryPane,
)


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


def _anchor_in_place(screen: Any) -> ListAnchor | None:
    """Where the user stands in the live list, for a reload that keeps it there.

    None when the rows on screen are another list's (a typed search or a new
    sort is still on its way) or no list's (a server reload blanked them): a
    place in those means nothing in the list that lands.
    """
    if not screen._window_state.shows(screen._list_fence()):
        return None
    try:
        return screen.query_one(PersonasLibraryPane).list_anchor()
    except QueryError:
        return None


async def _refresh_kind_rows(
    screen: Any, kind: str, *, keep_place: bool = False
) -> None:
    """Reload ``screen``'s library rows for the deleted or imported items' ``kind`` (F-040).

    ``PersonasScreen._refresh_rows_after_delete`` is an alias of it.

    Args:
        screen: The Personas screen whose rows are reloaded.
        kind: "character", "persona", "dictionary" or "lore".
        keep_place: Leave the user's view and cursor of a dictionary or lore
            list where they are (a character write always does). Dictionaries
            are then read through every loaded row and one more.
            ponytail: their service caps a read at 1000 rows; past that, page it.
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
        await screen._render_dictionary_rows(
            query=screen.state.search_query, keep_place=keep_place
        )
    elif kind == "lore":
        await screen._render_lore_rows(
            query=screen.state.search_query, keep_place=keep_place
        )


async def _list_unselected_import(screen: Any, kind: str) -> None:
    """Add an import that was not selected to the list on screen, in place (TASK-50587).

    Not to another kind's list, a screen already left, or the server's
    characters: none of those holds an item saved here.
    """
    listed = screen._library_render_snapshot_is_current(
        expected_mode=MODE_FOR_KIND[kind]
    )
    if listed and (kind != "character" or screen._local_character_actions_allowed()):
        await _refresh_kind_rows(screen, kind, keep_place=True)


def _delete_still_finishing(screen: Any) -> bool:
    """Whether a delete still holds ``screen``'s delete latch; if so, say so.

    The Delete entry points ask this before the unsaved guard, so a Delete
    pressed meanwhile opens no discard dialog, drops no edits and bumps no
    import intent (TASK-47523).
    """
    if screen._delete_dialog_active:
        screen._notify("A delete is still finishing.", "warning")
    return screen._delete_dialog_active
