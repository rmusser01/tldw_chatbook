"""Post-recompose callback plumbing for canvas-scoped Library updates.

task-15457. A Library screen handler that recomposed the WHOLE screen could
schedule its follow-up work -- almost always "focus the control the user
should now be on" -- with ``screen.call_after_refresh(...)``: both the
recompose and the callback are driven by the screen's own message pump, and
``Screen._on_timer_update`` runs the recompose via ``call_next`` BEFORE it
runs ``_invoke_and_clear_callbacks``, so the ordering is guaranteed.

A canvas-scoped update breaks that guarantee. ``canvas.refresh(recompose=
True)`` is serviced by the CANVAS's pump (its ``_on_idle`` ->
``_check_recompose``), while ``screen.call_after_refresh`` still queues onto
the screen's callback list -- two independent pumps with no ordering between
them. Reproduced while converting the notes sort/filter strips: every
converted site's focus follow-up ran against the OLD children (or after they
were removed), leaving DOM focus stranded on an unrelated widget outside the
canvas instead of the strip's opener.

This mixin restores the ordering by hanging the follow-up on the widget that
actually does the work: the callback is stored on the canvas instance and
fired from its own ``recompose()``, immediately after the new children are
mounted. Storing it on the INSTANCE (not a screen-side dict keyed by widget
id) is deliberate -- the recompose-lifecycle rule from the July programme:
fresh widgets must carry current state, and per-widget bookkeeping that lives
anywhere else goes stale the moment a widget is replaced.
"""

from __future__ import annotations

import dataclasses
from typing import Any, Callable, Optional

from loguru import logger
from textual.css.query import NoMatches
from textual.events import Key
from textual.widgets import Button


class PostRecomposeCallback:
    """Mixin: run one queued callback right after this widget recomposes.

    Cooperative with ``RecomposeCaptureGuard`` -- both override
    ``recompose()`` and chain through ``super()``, so a canvas can use both
    (list them in whatever order; each does its own work around the shared
    ``super().recompose()``).
    """

    #: Class-level default so the attribute is readable before any queue call
    #: and on any subclass that never queues one.
    _post_recompose_callback: Optional[Callable[[], None]] = None

    def queue_after_recompose(self, callback: Optional[Callable[[], None]]) -> None:
        """Queue ``callback`` to run once, after the next recompose.

        A second call before that recompose replaces the first: the pending
        callback is always the most recent caller's intent, matching how a
        second ``refresh(recompose=True)`` supersedes the first.

        Args:
            callback: Zero-argument callable, or ``None`` to clear.

        Returns:
            None.
        """
        self._post_recompose_callback = callback

    def queue_default_after_recompose(
        self, callback: Callable[[], None]
    ) -> None:
        """Queue a DEFAULT follow-up without evicting an action's intent.

        A default follow-up (the notes/media focus-identity restores, the
        notes list's scroll-offset restore) is what a sync carries when it
        named no ``then`` of its own -- best-effort work, not a
        supersession. ``queue_after_recompose`` REPLACES, so installing one
        over a pending callback silently dropped the owner's intent
        (task-31567 lost a receipt's "land on Undo"; task-32539 lost the
        Notes one to the Trash reload every delete starts).

        So COMPOSE instead of replacing: the default runs first, the
        pending callback runs last and therefore wins on focus. Skipping
        the default instead would cost two things this composition keeps --
        the non-focus work in it (the scroll offset), and every later
        default for a canvas whose pending callback never got a recompose
        to clear it.

        ``finally``, not a bare sequence -- the shape Qodo forced onto the
        sibling seam (``_queue_library_media_viewer_follow_up``) on #2473,
        NOT the unhardened ``preserve_same_id_focus_after_recompose`` below.
        A raising default (a restore querying a widget that recomposed away)
        would otherwise take the action's intent down with it, and
        ``recompose`` logs a failed callback at DEBUG only, so the intent
        would vanish without a trace. The exception still propagates to
        ``recompose``; only the ordering guarantee changes.

        Args:
            callback: Zero-argument default follow-up.

        Returns:
            None.
        """
        pending = self._post_recompose_callback
        if pending is None:
            self.queue_after_recompose(callback)
            return

        def default_then_pending(
            _default: Callable[[], None] = callback,
            _pending: Callable[[], None] = pending,
        ) -> None:
            try:
                _default()
            finally:
                _pending()

        self.queue_after_recompose(default_then_pending)

    @property
    def has_pending_recompose_callback(self) -> bool:
        """Whether a follow-up is already queued for the next recompose.

        ``queue_after_recompose`` REPLACES, so a caller that would install a
        best-effort follow-up (rather than an intentional supersession) has
        to ask first or it silently evicts the owner's -- task-31567 lost a
        bulk-delete receipt's "land on Undo" intent that way.

        Returns:
            ``True`` while a callback is queued for the next recompose.
        """
        return self._post_recompose_callback is not None

    def preserve_same_id_focus_after_recompose(self) -> None:
        """Replace a focused child with its newly composed same-ID owner."""
        focused = self.app.focused
        focused_id = getattr(focused, "id", None)
        if not self.is_attached or focused is None or not focused_id:
            return
        belongs_to_canvas = self in focused.ancestors
        if focused.parent is None and not belongs_to_canvas:
            try:
                self.query_one(f"#{focused_id}")
            except NoMatches:
                return
            belongs_to_canvas = True
        if not belongs_to_canvas:
            return

        pending = self._post_recompose_callback
        self.screen.set_focus(None)

        def restore_focused_child_after_recompose() -> None:
            live_focus = self.app.focused
            if not (
                live_focus is not None
                and live_focus is not focused
                and live_focus.parent is not None
            ):
                try:
                    self.query_one(f"#{focused_id}").focus()
                except NoMatches:
                    pass
            if pending is not None:
                pending()

        self.queue_after_recompose(restore_focused_child_after_recompose)

    def _after_recompose(self) -> None:
        """Subclass hook: post-compose wiring, run BEFORE the queued callback.

        ``on_mount`` fires once, when the widget itself mounts -- a
        ``refresh(recompose=True)`` remounts only its CHILDREN, so any
        wiring that hook performs has to be re-run here. Ordered ahead of
        the callback deliberately: a queued follow-up focuses or measures a
        child, and must see it in its final, post-wiring form (for the notes
        canvas that means after ``apply_compact_presentation`` has rewritten
        the compact labels).
        """
        return None

    async def recompose(self) -> None:
        """Recompose, then re-wire and fire the queued callback.

        A press queued below a removed child is kept by every removal
        (``tldw_chatbook.keep_queued_messages``, TASK-41703/42014/42150).
        """
        await super().recompose()  # type: ignore[misc]
        callback = self._post_recompose_callback
        # Cleared unconditionally: a callback that itself queues another one
        # (or raises) must not be re-run by the next recompose, and a
        # callback whose recompose never happened must not fire against some
        # unrelated LATER one.
        self._post_recompose_callback = None
        # ``Widget.recompose`` early-returns without touching the children
        # when the widget is detached or being pruned. Nothing was rebuilt,
        # so neither the re-wiring nor the follow-up has a tree to act on --
        # and a follow-up that focuses a child of a detached widget is
        # actively wrong, not merely useless.
        if not self.is_attached or getattr(self, "_pruning", False):
            return
        self._after_recompose()
        if callback is None:
            return
        # A newer recompose is already queued: this widget's children are
        # about to be replaced again, so firing the follow-up now would run it
        # against a tree that is already stale. Textual re-arms
        # ``_recompose_required`` whenever ``refresh(recompose=True)`` is
        # called, which is exactly what a second ``sync_state`` landing while
        # this recompose was awaiting ``mount_all`` does -- the shape the
        # notes canvas's own ``_apply_post_compose_state`` guard was added for
        # (list -> loading -> editor row press). Re-queue instead of dropping,
        # so the follow-up runs once, against the final children.
        if getattr(self, "_recompose_required", False):
            self._post_recompose_callback = callback
            return
        try:
            callback()
        except Exception:
            logger.debug("Library post-recompose callback failed")


def follow_notes_focus(screen: Any) -> Callable[[Any], Any]:
    """Return a function that moves a Notes focus identity along with the focus.

    TASK-49587: a Notes repaint captures an identity when it is asked for and
    puts focus back there when it is done, which undid a click or key that came
    in between. Call this when the repaint is asked for, and the result right
    before the restore. If focus was put elsewhere since, the identity then
    names that control or, once the repaint has replaced it, its successor: by
    role, or by id for a control that has no role. The list is then scrolled to
    that control after the restore.

    Args:
        screen: The Library screen, or a controller that holds it.

    Returns:
        A function from the captured identity to the one to restore. It returns
        the captured one if the newer control is gone or cannot take focus, and
        if nobody moved, except that it completes one that has no role.
    """
    owner = getattr(screen, "_screen", screen)
    asked_on = getattr(owner, "focus_place", None)

    def name(control: Any) -> Any:
        return owner._library_notes_semantic_role(control) or getattr(
            control, "id", None
        )

    def follow(identity: Any) -> Any:
        place = getattr(owner, "focus_place", None)
        if place is None:
            return identity
        # By name: if two requests share a repaint, the newer one's restore has
        # just put focus on the widget that replaced ``asked_on``.
        moved = name(place) != name(asked_on)
        # Nobody moved. An identity without a role goes on, to be completed:
        # its control has none, or focus was parked when it was captured.
        if not moved and (
            identity.semantic_role or getattr(asked_on, "is_attached", False)
        ):
            return identity
        role = owner._library_notes_semantic_role(place)
        if place.id and (not role or place is owner.focused):
            role = f"context-action:{place.id}"  # resolved by id, on any pane
        newer = dataclasses.replace(
            identity,
            semantic_role=role,
            note_id=getattr(place, "note_id", None) or identity.note_id,
        )
        if identity.stage == "rail" and place is not owner.focused:
            # The offset is the rail's: scroll to the control instead.
            newer = dataclasses.replace(newer, stage="notes", scroll_offset=None)
        target = owner._library_notes_role_target(newer)
        if target is None or not target.focusable:
            return identity

        def show() -> None:
            if owner.focused is target:  # an action may have moved it on
                target.scroll_visible(animate=False)

        if moved:
            # Behind the restore's own scroll: the old offset may hide it.
            owner.call_later(owner.call_after_refresh, show)
        return newer

    return follow


def key_waits_for_notes_repaint(screen: Any, event: Key) -> bool:
    """Hold a key back while a Notes repaint has focus parked.

    TASK-49587: such a key is meant for the control the repaint gives focus
    back to, not for the neighbour Textual parked focus on. So it is sent again
    once the repaint is done, unless the user clicked something in the
    meantime. Every key the screen gets waits, or the next one would overtake a
    waiting Tab. Shift+F6 never comes here: it is a priority binding.

    Args:
        screen: The Library screen, from its ``on_key`` or its Tab action.
        event: The key. It is stopped if it has to wait.

    Returns:
        Whether the key waits; ``False`` leaves it to the caller.
    """
    if screen.focused is screen.focus_place:
        return False
    clicked = screen._library_input_focus

    def send_again() -> None:
        if screen.is_active and screen._library_input_focus in (None, clicked):
            # From the app, as the driver does it: a message stops bubbling at
            # its sender, and here that would be the canvas.
            screen.app.post_message(event.copy().set_sender(screen.app))

    for canvas in screen.query("#library-note-work-pane, #library-notes-canvas"):
        if not canvas._pruning and (  # else it may never run the callback
            canvas._recompose_required or getattr(canvas, "recompose_in_flight", False)
        ):
            canvas.call_next(send_again)
            event.stop()
            event.prevent_default()
            return True
    return False


def library_row_button(*args: Any, **kwargs: Any) -> Button:
    """Build a Library list ROW button with no press flash (task-31945).

    Textual's ``Button._on_click`` drops any click that lands while the
    previous press's 0.2s ``-active`` flash is still on the widget (``if
    not self.has_class("-active"): self.press()``). A list row is clicked
    in fast succession all the time -- ☐ and then the same row's title,
    which is what critique #5 did and read as "only the one-cell checkbox
    is a target" -- so the second click was simply lost. A row has no use
    for a press flash anyway: the marker flip (select mode) or the item
    loading into the Reader (browse mode) is the feedback.

    task-31631 fixed this on the Media rows with a literal at that one
    construction site; the conversations, notes and prompts rows kept the
    default and dropped the same clicks. Every Library LIST row now builds
    through this helper -- the four browse canvases the task names, plus
    the notes TREE row and the skills row, which have the same shape and
    the same bug -- so the press behaviour is one decision in one place
    rather than literals that drift apart.

    Args:
        *args: Positional ``Button`` arguments (the label).
        **kwargs: Keyword ``Button`` arguments (id, classes, compact, ...).

    Returns:
        The ``Button``, with its active-effect duration zeroed. A plain
        ``Button`` on purpose -- a subclass would change what every
        ``Button`` type selector in the CSS bundle and every
        ``query(Button)`` in the app sees.
    """
    button = Button(*args, **kwargs)
    button.active_effect_duration = 0
    return button


def keep_list_focus(
    screen: Any,
    canvas: Any,
    work: Any,
    carrier: Any,
    follow_up: Optional[Callable[[], Any]],
    landing: bool,
) -> tuple[Any, Optional[Callable[[], Any]]]:
    """Let the Notes list settle its focus before the full-pane page beside it does.

    TASK-56843: a sync repaints both, each by itself and in any order, and its
    follow-up is queued on the Work pane. If that runs while the list is being
    rebuilt, it finds no row and goes on to the page's own control, such as
    Import. And a page that updates in place never runs it. So a list that the
    reader has open there puts focus back itself, and the follow-up waits for that.
    It also keeps its own place: the follow-up knows the page's scroll offset only.

    Args:
        screen: The Library screen, or a controller that holds it.
        canvas: The Notes list.
        work: The Work pane, which shows the page.
        carrier: The one of the two that is to run the follow-up.
        follow_up: The follow-up, if the sync has one.
        landing: Whether the follow-up may put focus on a row of the new list.

    Returns:
        The pane to queue a follow-up on, and that follow-up.
    """
    owner = getattr(screen, "_screen", screen)
    place = getattr(owner, "focus_place", None)
    removed, *_ = canvas.focus_before_prune or (None,)  # by a rebuild still going on
    in_list = place is not None and (place is removed or canvas in place.ancestors)
    identity = screen._capture_library_notes_focus_identity()
    if identity.scroll_offset is None:  # the page is being rebuilt
        # Without one, the restore would scroll the list to the focus.
        identity = dataclasses.replace(identity, scroll_offset=(0, 0))
    follow = follow_notes_focus(screen)
    for listing in canvas.query("#library-notes-list"):
        if listing.size:
            in_view = (
                place is None
                or listing not in place.ancestors
                # ``can_view_partial`` denies it for a row that is being removed,
                # and right after a scroll ``region`` is still the old place.
                or place.virtual_region.overlaps(listing.window_region)
            )
            canvas.list_place = (listing, in_view)
        elif given := getattr(listing, "list_place", None):
            canvas.list_place = given  # no layout yet: what it was to do itself

    def restore() -> None:
        newer = follow(identity)
        if owner._library_notes_role_target(newer) is None:
            newer = dataclasses.replace(newer, semantic_role="filter")  # row gone
        screen._restore_library_notes_after_targeted_sync(newer)
        # Focus selects a box's text, and the next letter would take its place.
        old, *_ = canvas.focus_before_prune or (None,)
        box = owner.focused
        if hasattr(old, "selection") and box is not None and box.id == old.id:
            box.call_later(setattr, box, "selection", old.selection)

    def restore_then_follow_up() -> None:
        try:
            restore()
        finally:
            if follow_up is not None:
                follow_up()

    def follow_up_after_the_list() -> None:
        listed = canvas._post_recompose_callback
        if listed is None:
            follow_up()
        else:  # it is not rebuilt yet: run behind what it has queued
            canvas.queue_after_recompose(follow_up)
            canvas.queue_default_after_recompose(listed)

    if in_list or landing:
        if not (work._recompose_required or work.recompose_in_flight):
            return canvas, restore_then_follow_up  # the page updates in place
        canvas.queue_default_after_recompose(restore)
    return carrier, follow_up and follow_up_after_the_list


def put_list_back(canvas: Any) -> None:
    """Scroll a rebuilt Notes list to where the reader had left the one before.

    TASK-56843: ``keep_list_focus`` says which one that is. The new list has no
    layout yet, and a rebuild of the Work pane beside it can hold that up.

    Args:
        canvas: The Notes list canvas, which calls this after each rebuild.
    """
    place = getattr(canvas, "list_place", None)
    if not canvas._recompose_required:  # else the next rebuild needs it as well
        canvas.list_place = None
    listing = next(iter(canvas.query("#library-notes-list")), None)
    if place is None or listing is None:
        return
    listing.list_place = place

    def settle() -> None:
        if listing.list_place is None or not listing.size:
            return
        before, follows = listing.list_place
        listing.list_place = None
        now = {"animate": False, "immediate": True, "force": True}  # no scrollbar yet
        listing.scroll_to(y=before.scroll_offset.y, **now)
        focused = canvas.screen.focused
        if follows and focused is not None and listing in focused.ancestors:
            listing.scroll_to_widget(focused, **now)

    canvas.watch(listing, "virtual_size", settle)
