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
from bisect import insort
from functools import partial
from typing import Any, Callable, Optional

from loguru import logger
from textual.css.query import NoMatches
from textual.events import Key
from textual.widgets import Button, Input, TextArea

from ..adaptive_pane_shell import AdaptivePaneGrip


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


def _focus_name(screen: Any, control: Any) -> Any:
    """Return what a repaint finds a Notes control by: its focus role, or its id."""
    return screen._library_notes_semantic_role(control) or getattr(control, "id", None)


def follow_notes_focus(screen: Any, asked_on: Any = None) -> Callable[[Any], Any]:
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
        asked_on: What had focus when the user asked for the repaint, if focus
            can have moved since. Without it, what has focus now.

    Returns:
        A function from the captured identity to the one to restore. It returns
        the captured one if the newer control is gone or cannot take focus, and
        if nobody moved, except that it completes one that has no role.
    """
    owner = getattr(screen, "_screen", screen)
    asked_on = asked_on or getattr(owner, "focus_place", None)

    def follow(identity: Any) -> Any:
        place = getattr(owner, "focus_place", None)
        if place is None:
            return identity
        # By name: if two requests share a repaint, the newer one's restore has
        # just put focus on the widget that replaced ``asked_on``.
        moved = _focus_name(owner, place) != _focus_name(owner, asked_on)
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


def sync_notes_layout(screen: Any) -> None:
    """Fit the Notes panes to the window, which is no move of the user's focus.

    In a small window ``n`` closes the list, and the layout then moves focus to
    the list's grip. Nobody chose that grip (TASK-51367).

    Args:
        screen: The Library screen, or a controller that holds it.
    """
    owner = getattr(screen, "_screen", screen)
    place = getattr(owner, "focus_place", None)
    screen._sync_library_notes_reader_layout_from_shell()
    if isinstance(getattr(owner, "focused", None), AdaptivePaneGrip):
        owner.focus_place = place


#: Keys that only move focus or tick a row, so the next key can follow at once.
_QUICK_KEYS = frozenset(
    "up down left right home end pageup pagedown tab shift+tab slash f6 shift+f6 space"
    .split()
)
#: How long Enter does nothing on a grip that has focus although nobody chose it.
_UNCHOSEN_GRIP_SECONDS = 1.0
_NOTES_PANES = (
    "library-note-work-pane",
    "library-notes-canvas",
    "library-note-import-canvas",
)


def repaints(canvas: Any) -> bool:
    """Return whether ``canvas`` is about to replace its controls, or does so now."""
    return canvas._recompose_required or getattr(canvas, "recompose_in_flight", False)


def repainting_notes_canvas(note_work: Any, listing: Any) -> Any:
    """Return the canvas whose repaint a follow-up in the work pane has to wait for.

    That is the pane, unless it keeps the import page or one of the folder sync
    pages. Those repaint by themselves, and only if they have something new to
    show. A focus restore queued on the pane then ran one repaint late: after
    Enter on Import, focus went back to Cancel (TASK-49587).

    Args:
        note_work: The work pane, already synced.
        listing: The list, which every sync repaints.

    Returns:
        The work pane, the import page, or the list if neither of them repaints.
    """
    for page in note_work.query("#library-note-import-canvas"):
        if page._pruning or note_work._recompose_required:
            break  # the pane replaces it
        if repaints(page):
            return page
    return note_work if repaints(note_work) else listing


class WaitingKeys:
    """Has the keys typed in Library Notes act one after the other (TASK-49587).

    The app hands a key to the control that has focus at that moment. That can
    be the wrong one:

    - A repaint removes the focused control, and Textual parks focus on a
      neighbour until the repaint is done. A key typed then, or just before, is
      meant for the control that gets focus back.
    - ``focus()`` only queues the move, so a key that comes right behind Down
      or ``/`` still goes to the old control.

    So a key waits until the repaint is done and the key before it has taken
    effect. A click on a control drops the keys that wait and the one they wait
    for, and a dialog those that wait. A key is dropped too if it would do what
    nobody asked for: what is typed at the list while a note opens must not end
    up in that note.
    """

    def __init__(self, screen: Any) -> None:
        self._screen = screen
        self._keys: list[Key] = []
        self._sent: Optional[Key] = None  # on its way, no longer in the line
        #: The control that the first key is for, or got the one on its way.
        self._aim: Any = None
        #: What had focus when the key that came up last was handed out. A click
        #: or another key can be faster than that key's way up.
        self.typed_on: Any = None
        #: A grip nobody chose, what had focus before, and when a key was first
        #: dropped there with nothing running.
        self._parked: Optional[tuple[Any, Any, float]] = None

    def drop(self, clicked: Any) -> None:
        """Drop the keys if the user clicked a control after them."""
        if clicked is None:
            return
        self._keys.clear()
        if self._sent:  # still on its way up, it would act on that control
            self._sent.stop().prevent_default()
            self._sent = None

    def hold(self, event: Key) -> bool:
        """Keep a key back if it has to wait.

        Args:
            event: The key. The app asks before it hands the key out, so none
                overtakes a waiting one. The screen's ``on_key`` asks again, and
                so does the app when the key has come up to it: a repaint can
                start in between.

        Returns:
            Whether the key waits. The caller must then leave it alone.
        """
        if event.key == "ctrl+q" or event._no_default_action:  # or dropped
            return False
        screen, waiting = self._screen, bool(self._keys or self._sent)
        came_up, again = event.is_forwarded, event is self._sent
        if came_up:
            self.typed_on = getattr(event, "typed_on", None)
        else:
            # Noted as it is handed out: focus can be elsewhere when it has
            # come up. Once more if it waited: focus can have moved by then.
            event.typed_on = screen.focus_place
            if not waiting:
                self._aim = self._name(event.typed_on)
        # Typed before all that wait, if any do.
        first = came_up or again or not waiting
        if first and not self._wait(event):
            if again and came_up and self._misses(event):
                event.stop().prevent_default()
                return True
            if self._comes_too_early(event):
                event.stop().prevent_default()
                return True
            # It acts now. The next key waits until it has, except in a field,
            # where keys act in order anyway. If this one came up while others
            # wait, it was typed before them: then they wait for it.
            ahead = waiting if came_up else not self._in_a_field()
            if ahead and not again and screen._library_notes_workflow_active():
                self._follow(event)
            return False
        if again:
            self._sent = None
        if came_up:
            event.stop()
            event.prevent_default()
            # From the app, as the driver does it: a message stops bubbling at
            # its sender, and here that would be the screen.
            typed = event.time
            event = event.copy().set_sender(screen.app)
            event.time = typed
        insort(self._keys, event, key=lambda key: key.time)
        return True

    def _wait(self, event: Key) -> bool:
        """Have ``_send`` run after the repaint that ``event`` has to wait for.

        Returns:
            Whether there is one. A canvas that is closing takes no callback.
        """
        screen, focused = self._screen, self._screen.focused
        if focused is not screen.focus_place:  # parked
            panes = screen.query(", ".join(f"#{pane}" for pane in _NOTES_PANES))
        elif event.key in ("f6", "shift+f6") or (
            event.key == "slash" and not self._in_a_field()
        ):  # these need a control of the list
            panes = screen.query("#library-notes-canvas")
        else:
            panes = getattr(focused, "ancestors", ())
        for pane in panes:
            if (
                pane.id in _NOTES_PANES
                and repaints(pane)
                # Behind the keys that this repaint keeps in the pane's queue.
                and self._after(pane, partial(self._behind, pane.ancestors, self._send))
            ):
                return True
        return False

    def _comes_too_early(self, key: Key) -> bool:
        """Return whether ``key`` was typed before its control has focus.

        TASK-51367: after ``n`` or Undo there are moments without a repaint in
        which focus is still parked on a pane's grip. Enter closed that pane, for
        good, and a letter of the new note's title ran a command of the list.

        If nothing runs any more and focus stays on that grip, it works again
        after a second: a key must not be dead for good.
        """
        screen, press = self._screen, key.key in ("enter", "space")
        if (
            not (press or key.is_printable)
            or self._in_a_field()
            or not screen._library_notes_workflow_active()
        ):
            return False
        running = {worker.group for worker in screen.workers if not worker.is_finished}
        changing = "library_note_mutation" in running
        # "n" first goes to the New note page, like a press on a rail row.
        switching = "library_rail_row_switch" in running
        if not press:
            return switching or (changing and screen._notes_state.create_running)
        grip, place = screen.focused, screen.focus_place
        if grip is place or not isinstance(grip, AdaptivePaneGrip):
            return False
        if changing or switching:
            self._parked = None
            return True
        if self._parked is None or self._parked[:2] != (grip, place):
            self._parked = (grip, place, key.time)
        return key.time - self._parked[2] < _UNCHOSEN_GRIP_SECONDS

    def _in_a_field(self) -> bool:
        return isinstance(self._screen.focused, (Input, TextArea))

    def _name(self, control: Any) -> tuple[Any, Any]:
        # With the note: the rows of the Trash are named by their position.
        name = _focus_name(self._screen, control) or control
        return name, getattr(control, "note_id", None)

    def _misses(self, key: Key) -> bool:
        """Return whether focus has moved and ``key`` would act on what has it now."""
        focused = self._screen.focused
        if self._name(focused) == self._aim:
            return False
        if self._in_a_field():
            # Not for this text: that of a note which has opened since, for
            # example. Keys it has no use for still act.
            uses = focused._bindings.key_to_bindings
            return key.is_printable or key.key == "enter" or key.key in uses
        # r and x restore and delete the note of a focused Trash row.
        return key.key in ("enter", "space", "r", "x")

    def _behind(self, queues: list[Any], then: Callable[[], Any]) -> None:
        """Go up queue by queue, behind all that is on its way, then call."""
        while queues:
            if self._after(queues.pop(0), partial(self._behind, queues, then)):
                return
        self._screen.app.call_later(then)

    @staticmethod
    def _after(queue: Any, step: Callable[[], Any]) -> bool:
        """Call ``step`` once ``queue`` has worked through what it holds.

        Or once it has ended: an error in a handler, which the app survives
        (TASK-33621.13), leaves a queue that takes callbacks but never runs them.
        The keys would then wait for good.

        Returns:
            Whether the queue took it. One that is closing or has ended does not.
        """
        task = queue._task
        fired = False

        def once(_ended: Any = None) -> None:
            nonlocal fired
            if fired:
                return
            fired = True
            if task is not None:
                task.remove_done_callback(once)
            step()

        if not queue.is_running or not queue.call_later(once):
            return False
        if task is not None:  # the app has none outside of tests
            task.add_done_callback(once)
        return True

    async def _send(self) -> None:
        """Send the first key, unless a repaint is in the way again."""
        screen, keys = self._screen, self._keys
        app = screen.app
        if not screen.is_active:
            keys.clear()
        if self._sent or not keys or self._wait(keys[0]):
            return
        field = self._in_a_field()
        if field:
            keys[:] = [key for key in keys if not self._misses(key)]
        while keys and self._misses(keys[0]):
            keys.pop(0)
        while keys:
            key = self._sent = keys.pop(0)
            # Text needs no following: it all goes to the field, in order.
            text = field and (
                key.is_printable
                or (key.key == "enter" and isinstance(screen.focused, TextArea))
            )
            if not text:
                # What was typed after any other key is for what that key
                # brings, such as a note or a dialog, and that is not there yet.
                if key.key in ("escape", "ctrl+n") or not (
                    field or key.key in _QUICK_KEYS
                ):
                    keys.clear()
                self._follow(key)
            try:
                await app.on_event(key)  # in the app's own queue, like any key
            except BaseException:
                if text and self._sent is key:
                    self._sent = None
                raise
            if not text or key is not self._sent:  # else it waits again
                return
            self._sent = None

    def _follow(self, key: Key) -> None:
        """Send the next key once ``key``, handed out now, has taken effect.

        That is twice up: a key goes up to the app, which runs its binding, and
        the press of a button that follows from it goes up to its handler.
        """
        screen = self._screen

        async def next_key() -> None:
            if key is self._sent:  # else it waits again
                self._sent = None
                self._aim = self._name(screen.focus_place)
                await self._send()

        self._sent, self._aim = key, self._name(screen.focused)
        queues = 2 * (screen.focused or screen).ancestors_with_self
        screen.app.call_later(self._behind, queues, next_key)


def repaint_if_notes_tree_moved(canvas: Any) -> None:
    """Repaint a just mounted Notes list if the tree changed after it was built.

    TASK-59871: opening Notes starts the folder and note reads before the list
    is mounted. A read that ends in between finds no list to repaint, so the
    list kept painting "Loading folders…" until something else repainted it.
    Checked here because every path that builds a list ends in its mount. A list
    of server notes has no tree and may be repainted once for nothing.

    Args:
        canvas: The Notes list, from its ``on_mount``. The work pane, which
            shares that hook, shows no tree.
    """
    current = getattr(canvas.screen, "_build_library_notes_tree_projection", None)
    if (
        canvas.id == "library-notes-canvas"
        and current is not None
        and current() != canvas.tree_projection
    ):
        canvas.screen._sync_library_notes_tree_canvas_if_present()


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
