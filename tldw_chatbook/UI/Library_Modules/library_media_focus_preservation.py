"""Carry Media focus across a results-only recompose (TASK-37360).

The Media filter stays mounted while ``LibraryMediaResults`` recomposes, so
Textual's ``_reset_focus`` can land on that retained chrome when a row or a
results control is pruned. These helpers record that landing with the control
it took focus off, carry it (a row by its ``media_id``) across the repaint and
restore it passively (without firing a user selection). A landing so recorded
is not the user's focus: it is not kept, and the default restores move off it
as they move off a pane grip.

``focus_library_pane`` (F6 and Shift+F6 on any Library page) is not about Media;
it lives here because ``library_screen.py`` is at its line limit.

Imported lazily by their callers (the Media controller, and the Library
screen's focus handler and F6 actions), never at module scope: they run only
on focus work, and the screen pre-import pass would otherwise pay for them at
startup (``test_screen_preimport_payload_budget``, ADR-097).
"""

from __future__ import annotations

from typing import Any

from textual.css.query import NoMatches, QueryError
from textual.widget import Widget

from tldw_chatbook.Widgets.Library.library_browse_reader_shell import (
    LIBRARY_BROWSE_READER_SHELL_ID,
)
from tldw_chatbook.Widgets.workbench_focus import focus_relative_workbench_pane

#: Retained focusable Media chrome controls outside ``LibraryMediaResults`` that
#: can receive Textual's ``_reset_focus`` when results recompose prunes a row.
MEDIA_RETAINED_CHROME_RESET_IDS: frozenset[str] = frozenset(
    {
        "library-media-filter",
        "library-media-filter-clear",
        "library-media-scope-clear",
        "library-media-review-sets",
    }
)


def note_media_reset_landing(
    owner: Any, removed: Any, landing: Any, *, browse_media_id: str
) -> None:
    """Record a reset that parked focus on retained Media chrome.

    Called right after Textual's ``_reset_focus`` moved focus off ``removed``.
    The default restore and the browse-state sync then put focus back on the
    removed control (or its row) instead of keeping the filter box, where the
    next printable key would land as filter text.
    """
    if (
        owner._media_state.view == "trash"
        and owner._library_selected_row_id == browse_media_id
    ):
        if _trash_selector(removed):
            count_trash_user_focus(removed)
        # The landing is Textual's, whenever its event is handled (TASK-50412).
        owner._library_notes_programmatic_focus_target = landing
    removed_id = getattr(removed, "id", None)
    if (
        landing is None
        or not removed_id
        or getattr(landing, "id", None) not in MEDIA_RETAINED_CHROME_RESET_IDS
        or owner._library_selected_row_id != browse_media_id
    ):
        return
    media_state = owner._media_state
    media_id = getattr(removed, "media_id", None)
    media_state.pending_row_focus = (media_id, f"#{removed_id}", True)
    media_state.pending_row_focus_reset_target = landing


def parked_media_selector(owner: Any, row_finder: Any) -> str | None:
    """Selector of the control Textual's reset parked focus off, if it did.

    TASK-73519: that control is newer than the one a restore captured when its
    rebuild was asked for; a row chosen since lost focus to "Edit metadata". A
    row is found by its record, as its position may name another one now.
    """
    parked = owner._media_state.parked_focus_identity(owner.focused)
    if parked is None:
        return None
    media_id = owner._media_state.pending_row_focus[0]
    row = media_id and row_finder(owner.query(".library-media-row"), media_id)
    return f"#{row.id}" if row else parked


def build_emptied_page_focus_callback(
    owner: Any,
    browse_controller: Any,
    applied: Any,
    empty_page_focus: Any,
    grip_class: str,
) -> Any:
    """Build a guarded emptied-page focus callback bound to current page ownership."""
    empty_page_result = browse_controller.applied_result
    empty_page_generation = owner._library_list_entry_focus_generation

    def empty_page_is_current() -> bool:
        current_focus = owner.focused
        return (
            browse_controller.applied_result is empty_page_result
            and applied == browse_controller.requested_scope
            and not browse_controller.loading
            and not browse_controller.retained_items
            and owner._media_state.view == "list"
            and empty_page_generation == owner._library_list_entry_focus_generation
            and not owner._library_pending_list_entry_focus
            and not owner._media_state.find_focus_pending
            and (
                current_focus is empty_page_focus
                or current_focus is None
                or not current_focus.is_attached
                or current_focus.has_class(grip_class)
            )
        )

    def land_emptied_page() -> None:
        if empty_page_is_current():
            owner._land_library_media_emptied_page(is_current=empty_page_is_current)

    return land_emptied_page


def _held_outside_media_panes(owner: Any, focused: Any) -> bool:
    """Whether the user's click or Tab put focus outside Media's panes (r2 N2).

    The rail search box or the nav bar, say: a restore queued before that input
    leaves it, as ``_land_library_media_emptied_page`` does. Textual's reset
    onto a grip or a rail control chose nothing, so it is not held (TASK-43528).
    """
    screen = getattr(owner, "_screen", owner)  # the Media controller's screen
    if focused is None or focused is not getattr(screen, "_library_input_focus", None):
        return False
    if not getattr(focused, "is_attached", False):
        return False
    ids = {node.id for node in focused.ancestors_with_self}
    return LIBRARY_BROWSE_READER_SHELL_ID not in ids or "library-rail" in ids


def _focus_preserved_media_target(owner: Any, target: Widget) -> None:
    """Focus one resolved Media target passively without firing user selection."""
    if getattr(owner, "_library_pending_list_entry_focus", False) or getattr(
        getattr(owner, "_media_state", None), "find_focus_pending", False
    ):
        return
    focused = getattr(owner, "focused", None)
    if not getattr(target, "focusable", False) or focused is target:
        return
    if _held_outside_media_panes(owner, focused):
        return
    # Review r1 M2: a click or key on the chrome Textual's reset parked focus
    # on withdrew the carry and kept that chrome as its target, so it is the
    # user's now; a restore queued before that input leaves it. A carry the
    # app spent clears both, and its restore still moves (TASK-45086).
    media_state = getattr(owner, "_media_state", None)
    if (
        focused is not None
        and media_state is not None
        and media_state.pending_row_focus is None
        and focused is media_state.pending_row_focus_reset_target
    ):
        return
    owner._library_notes_programmatic_focus_target = target
    try:
        set_focus = getattr(owner, "set_focus", None)
        if callable(set_focus):
            set_focus(target, scroll_visible=False)
        else:
            target.focus()
    finally:
        if (
            getattr(owner, "focused", None) is not target
            and getattr(owner, "_library_notes_programmatic_focus_target", None) is target
        ):
            owner._library_notes_programmatic_focus_target = None


def restore_preserved_media_control(owner: Any, selector: str) -> None:
    """Restore passive focus onto a rebuilt Media control without firing user selection."""
    if getattr(owner, "_library_pending_list_entry_focus", False) or getattr(
        getattr(owner, "_media_state", None), "find_focus_pending", False
    ):
        return
    try:
        target = owner.query_one(selector, Widget)
    except (NoMatches, QueryError):
        return
    _focus_preserved_media_target(owner, target)


def _trash_selector(focused: Any) -> str | None:
    """Return the selector of a control inside Trash, or None."""
    if any(node.id == "library-media-trash-canvas" for node in focused.ancestors):
        return f"#{focused.id}" if focused.id else None
    return None


def note_trash_choice(owner: Any, focused: Any) -> None:
    """Remember a Trash control the user chose, at the move's own generation."""
    if owner._media_state.view == "trash" and (selector := _trash_selector(focused)):
        owner._media_state.trash_chosen = (
            selector,
            owner._notes_state.focus_intent_generation,
        )


def wanted_trash_focus(media_state: Any, generation: int) -> str | None:
    """Return the Trash control that should have focus after a rebuild.

    Args:
        media_state: The Media state, holding the app's claim and the choice.
        generation: The current focus generation.

    Returns:
        The app's own target while no user move is newer than its claim, else
        the control the user's latest move chose, else None (that move left
        Trash, so nothing may take focus back).
    """
    if media_state.trash_focus_authority_generation == generation:
        return media_state.trash_focus_identity
    selector, chosen_at = media_state.trash_chosen or (None, None)
    return selector if chosen_at == generation else None


def user_moved_since(owner: Any, generation: int) -> bool:
    """Return whether the user moved focus after ``generation``.

    Focus put back on a pane grip where it was only parked, as when the terminal
    window regains focus, raises the generation but is nobody's move. With the
    window in the background nothing has focus, and the last move still stands.
    """
    current = owner._notes_state.focus_intent_generation
    if current == generation:
        return False
    _, chosen_at = owner._media_state.trash_chosen or (None, None)
    return (
        owner.focused is None
        or chosen_at == current
        or owner._library_focus_is_held()
    )


def focus_library_pane(owner: Any, direction: int) -> None:
    """Move to the next or previous pane at once, as the user's own move.

    ``Widget.focus()`` only queues the move, so an app move already queued
    could still land after it (TASK-50412).

    Args:
        owner: The Library screen.
        direction: 1 for the next pane (F6), -1 for the previous (Shift+F6).

    Returns:
        None.
    """
    owner._mark_library_notes_user_interaction()
    targets = owner._library_workbench_focus_targets()
    target = focus_relative_workbench_pane(
        owner, targets, direction=direction, immediate=True
    )
    owner._library_input_focus = target


def count_trash_user_focus(focused: Any, owner: Any = None) -> None:
    """Count a user's focus move from Trash that the screen has not counted.

    The screen counts a move when it handles the queued focus event. That can be
    after the app's own Trash focus move runs, or never, when a rebuild removes
    the control first. Counting it here makes the app's older move give way.
    A control outside Trash counts only when a click, Tab or F6 put focus there.

    Args:
        focused: The Library control that has focus, or is losing it to a
            rebuild.
        owner: Optional owning Library screen (falls back to ``focused.screen``).

    Returns:
        None.
    """
    if focused is None or (owner is None and not getattr(focused, "is_attached", False)):
        return
    owner = owner if owner is not None else getattr(focused, "screen", None)
    media_state = getattr(owner, "_media_state", None)
    if owner is None or media_state is None:
        return
    by_input = focused is owner._library_input_focus
    by_app = focused is owner._library_notes_programmatic_focus_target
    if (
        focused is media_state.counted_focus
        or owner._notes_state.resize_settling
        or not (by_input or (_trash_selector(focused) and not by_app))
    ):
        return
    media_state.counted_focus = focused
    owner._notes_state.focus_intent_generation += 1
    note_trash_choice(owner, focused)


def handle_library_focus_reset(
    owner: Any,
    focused: Any,
    reset_landing: Any,
    *,
    browse_notes_id: str,
    browse_media_id: str,
    grip_class: str,
) -> bool:
    """Classify Textual ``_reset_focus`` landings and retain/clear Media row restore."""
    media_state = owner._media_state
    media_state.counted_focus = focused
    is_retained_media_reset = (
        focused is not None
        and focused is reset_landing
        and owner._library_selected_row_id == browse_media_id
        and focused.id in MEDIA_RETAINED_CHROME_RESET_IDS
    )
    if is_retained_media_reset and media_state.pending_row_focus is not None:
        media_state.pending_row_focus_reset_target = focused
    elif (
        focused is not None
        and focused is not owner._library_notes_programmatic_focus_target
        # Review r1 M2: a focus event on the chrome the reset parked focus on
        # (its own, late or repeated) is no move elsewhere; it keeps the carry,
        # or the target a user's withdrawal left them.
        and focused is not media_state.pending_row_focus_reset_target
    ):
        media_state.pending_row_focus = None
        media_state.pending_row_focus_reset_target = None
    return focused is not None and (
        (
            owner._library_selected_row_id == browse_notes_id
            and focused.has_class(grip_class)
        )
        or (
            owner._library_selected_row_id == browse_media_id
            and focused is reset_landing
            and not owner._library_entry_row_landed
            and (
                focused.has_class(grip_class)
                or focused.id in MEDIA_RETAINED_CHROME_RESET_IDS
            )
        )
    )


def resolve_preserved_media_row_focus(
    owner: Any,
    focused: Any,
    focus_identity: str | None,
    focused_media_id: Any,
    preserved_focus: bool,
) -> tuple[str | None, Any, bool]:
    """Carry a row's media_id across a loading recompose reset onto retained chrome."""
    media_state = owner._media_state
    if focused_media_id and preserved_focus and focus_identity:
        media_state.pending_row_focus = (focused_media_id, focus_identity, True)
        media_state.pending_row_focus_reset_target = None
        return focus_identity, focused_media_id, preserved_focus
    saved = media_state.pending_row_focus
    if (
        preserved_focus
        and saved is not None
        and focused is not None
        and (
            focused is media_state.pending_row_focus_reset_target
            or (
                focused is getattr(owner, "_library_reset_landing", None)
                and focused.id in MEDIA_RETAINED_CHROME_RESET_IDS
            )
        )
    ):
        saved_media_id, saved_identity, saved_preserved = saved
        return saved_identity, saved_media_id, saved_preserved
    media_state.pending_row_focus = None
    media_state.pending_row_focus_reset_target = None
    return focus_identity, focused_media_id, preserved_focus


def restore_preserved_media_row(
    owner: Any,
    row_finder: Any,
    focused_media_id: Any,
    focus_identity: str | None,
    preserved_focus: bool,
) -> None:
    """Restore focus onto a rebuilt Media row by stable media_id, falling back to selector."""
    rows = owner.query(".library-media-row")
    row = row_finder(rows, focused_media_id)
    media_state = getattr(owner, "_media_state", None)
    loading = bool(
        getattr(getattr(owner, "_library_media_browse_controller", None), "loading", False)
    )
    # Each restore reads a withdrawal (the kept target) before it is spent.
    if row is not None:
        if preserved_focus:
            _focus_preserved_media_target(owner, row)
        else:
            row.focus()
        if media_state is not None:
            media_state.pending_row_focus = None
            media_state.pending_row_focus_reset_target = None
    elif loading and not rows:
        # Rows are pruned while a mutation refresh is still loading; keep the
        # saved identity until the settled results recompose mounts rows.
        return
    elif focus_identity:
        if preserved_focus:
            restore_preserved_media_control(owner, focus_identity)
        else:
            owner._focus_library_control(focus_identity)
        if media_state is not None:
            media_state.pending_row_focus = None
            media_state.pending_row_focus_reset_target = None
    elif media_state is not None:
        media_state.pending_row_focus = None
        media_state.pending_row_focus_reset_target = None


def note_trash_focused_grip_click(
    owner: Any, *, browse_media_id: str, grip_class: str
) -> None:
    """Bump focus-intent generation on a click over an already-focused Trash grip."""
    target = owner._library_input_focus
    if (
        target is not None
        and target is owner.focused
        and target.has_class(grip_class)
        and owner._library_selected_row_id == browse_media_id
        and owner._media_state.view == "trash"
    ):
        # TASK-49907: a click on the focused grip posts no focus event.
        owner._notes_state.focus_intent_generation += 1


def is_trash_reset_landing(
    owner: Any, focused: Any, reset_landing: Any, *, browse_media_id: str
) -> bool:
    """Whether ``focused`` is Textual's own Trash reset landing (TASK-49907)."""
    return bool(
        focused is reset_landing
        and focused is not owner._library_input_focus
        and owner._library_selected_row_id == browse_media_id
        and owner._media_state.view == "trash"
    )
