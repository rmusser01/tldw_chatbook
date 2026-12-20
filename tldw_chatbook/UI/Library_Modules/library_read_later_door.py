"""The Read later door: every way into the Read later review set.

TASK-34000.36: Home's read-it-later link (TASK-32910), Sets' "Review
read-later (N)", the picker's own row for a Read later set and the Media
rail's auto-resume all land here, so the set catches up with the read-later
store the same way each time. ``LibraryScreen`` imports this module lazily,
when a door is used: nothing at compose time needs it (review r1 M4).

Each function takes the ``LibraryScreen`` it acts on as ``screen``.
"""

from __future__ import annotations

from typing import Any, Callable

from loguru import logger

from ...Library.library_shell_state import LIBRARY_ROW_BROWSE_MEDIA
from .canvas_sync import _sync_library_canvas


async def open_read_later_review_set(screen: Any, set_id: str | None = None) -> None:
    """Open the Read later review set in the Reader.

    Every Read later door lands here: Home's read-it-later link
    (TASK-32910), Sets' "Review read-later (N)", and the picker's own row
    for a Read later set (``set_id``). TASK-34000.36 fix rounds 1-4:
    - the set resumes through :func:`resume_read_later_review_set`,
      caught up with the read-later store (AC#7);
    - one is built only when there is none to resume;
    - Media's Select mode is left first (task-31233), with its discard
      announced, or "]" is dead in the Reader;
    - focus lands in the opened item (TASK-38981).

    A failure is said out loud. If the user moves on while it loads (the
    navigation, the Media row, the Reader's item or an unsaved form
    changes), it stands down quietly: nothing is written, opened or
    focused (final review I1). Select mode is left only once the open can
    go ahead (M5).

    Args:
        screen: The Library screen.
        set_id: The picker row's set; ``None`` resumes the rolling one.
    """
    generation = screen._library_navigation_context_generation
    reader_item = screen._media_state.reader_session.selected_id
    stood_down = False

    def still_wanted() -> bool:
        # Final nits (N2): once it says no it stays no, so a condition
        # that flips back cannot revive a door that stood down.
        nonlocal stood_down
        stood_down = stood_down or not (
            generation == screen._library_navigation_context_generation
            and screen._library_selected_row_id == LIBRARY_ROW_BROWSE_MEDIA
            and screen._media_state.reader_session.selected_id == reader_item
            and not screen._library_media_editor_dirty()
        )
        return not stood_down

    try:
        resumed = await resume_read_later_review_set(
            screen, set_id, reopen=set_id is not None, still_wanted=still_wanted
        )
        if not still_wanted():
            return
        landing, cap_notice = resumed if resumed is not None else (None, None)
        pairs = [] if landing is not None else await screen._review_read_later_pairs()
        if not still_wanted():
            return
        opening = landing if landing is not None else (pairs[0][0] if pairs else None)
        if opening is not None and screen._review_set_service() is not None:
            leave_media_select_mode_for_reader(screen)
            screen._arm_stage_pick_landing("media", f"local:media:{opening}")
        if landing is not None:
            screen._open_library_media_viewer(f"local:media:{landing}")
            say_read_later_cap_notice(screen, cap_notice)
            return
        screen._create_and_open_review_set("Read later", "read_later", pairs)
    except Exception:
        logger.opt(exception=True).warning("read-later review set failed")
        screen._notify_review_set(
            "Couldn't open your read-later items.", severity="error"
        )


def leave_media_select_mode_for_reader(screen: Any) -> None:
    """Leave Media's Select mode before a Reader open that does not use it.

    task-31233: the Reader opened over Select mode leaves "]" dead. The
    selection is not consumed, so its discard is announced (task-2853
    AC4; TASK-34000.36 fix round 4, R1/R5).
    """
    if getattr(screen._media_state, "select_mode", False):
        screen._exit_library_media_select_mode(announce_discard=True)
        _sync_library_canvas(screen, "media")


async def resume_read_later_review_set(
    screen: Any,
    set_id: str | None = None,
    *,
    reopen: bool = False,
    still_wanted: Callable[[], bool] | None = None,
    retire_when_empty: bool = False,
) -> tuple[int, str | None] | None:
    """Resume a Read later set, caught up with the store: the one place.

    TASK-34000.36 fix rounds 3-5: Home, Sets' "Review read-later", the
    picker's own row and the rail auto-resume all come here, so the set
    catches up with the read-later store the same way each time it is
    opened. Titles are looked up only for saved ids some candidate set
    does not pin yet (X1), and nothing is written when nothing changed
    (R3). When the cap leaves saved items out, the caller says so once a
    session, after it has opened the set (R4; final nits N3).

    Args:
        screen: The Library screen.
        set_id: Resume this set if it is a Read later set; ``None``
            resumes the rolling one (``resume_rolling_set``).
        reopen: Clear a completion stamp, as picking a set does.
        still_wanted: Checked after the reads, before the write: when it
            says no, nothing is written (final review I1).
        retire_when_empty: With nothing saved for later, stop ``set_id``
            being active -- only it, never a set activated since (final
            review M3; final nits N1).

    Returns:
        ``(backing_id, cap_notice)``: the item at the resumed set's
        cursor, and the cap notice to say once the set is open (``None``
        when uncut or already said). ``None`` when no Read later set was
        resumed.
    """
    from tldw_chatbook.Library.review_set_state import REVIEW_SET_CAP

    service = screen._review_set_service()
    lister = getattr(
        screen.app_instance.media_db,  # a typed attribute (TASK-36942.4)
        "list_read_it_later_media_ids",
        None,
    )
    if service is None or not callable(lister):
        return None
    if set_id is not None:
        chosen = await screen._run_library_service_call(
            service.get_review_set, set_id, isolate_in_worker=True
        )
        if chosen is None or chosen.origin != "read_later":
            return None
        candidates = (chosen,)
    else:
        candidates = await screen._run_library_service_call(
            service.rolling_candidates, "read_later", isolate_in_worker=True
        )
        if not candidates:
            return None  # nothing to resume: the caller builds one (review r1 M5)
    # Every saved id (uncapped): an older saved item is kept, never dropped.
    saved_ids = [
        int(bid)
        for bid in await screen._run_library_service_call(lister, isolate_in_worker=True)
    ]
    if not saved_ids:
        if retire_when_empty and set_id is not None:
            await screen._run_library_service_call(
                service.deactivate_set, set_id, isolate_in_worker=True
            )
        return None
    # Fix round 5 (X1): titles for every saved id SOME candidate lacks --
    # the one resumed is decided only after its catch-up, so an id pinned
    # by the other candidate alone must still be appendable.
    pinned = set.intersection(*({i.backing_media_id for i in c.items} for c in candidates))
    new_ids = [bid for bid in saved_ids if bid not in pinned][: REVIEW_SET_CAP + 1]
    titles = dict(await screen._order_selected_review_pairs(tuple(new_ids))) if new_ids else {}
    if still_wanted is not None and not still_wanted():
        return None
    if set_id is None:
        resumed, truncated = await screen._run_library_service_call(
            service.resume_rolling_set,
            "read_later",
            saved_ids,
            titles,
            isolate_in_worker=True,
            cap=REVIEW_SET_CAP,
        )
    else:
        resumed, truncated = await screen._run_library_service_call(
            service.resume_set,
            set_id,
            saved_ids,
            titles,
            isolate_in_worker=True,
            cap=REVIEW_SET_CAP,
            reopen=reopen,
        )
    if resumed is None:
        return None
    cap_notice = (
        f"Showing {len(resumed.items)} of {len(saved_ids)} saved items."
        if truncated
        else None
    )
    return resumed.items[resumed.cursor].backing_media_id, cap_notice


def say_read_later_cap_notice(screen: Any, cap_notice: str | None) -> None:
    """Say the Read later cap notice once a session, after an open (N3).

    The latch lives on the screen (fix round 4, R4).
    """
    if cap_notice and not getattr(screen, "_read_later_cap_noticed", False):
        screen._read_later_cap_noticed = True
        screen._notify_review_set(cap_notice)
