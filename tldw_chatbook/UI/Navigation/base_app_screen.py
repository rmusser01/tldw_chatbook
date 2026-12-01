"""Base screen class for all application screens."""

import inspect
from typing import TYPE_CHECKING, Any, ClassVar, Dict, Optional
from loguru import logger

from rich.text import Text
from textual.binding import Binding
from textual.content import Content
from textual.message import Message
from textual.app import ComposeResult
from textual.css.match import match
from textual.css.parse import parse_selectors
from textual.css.query import QueryError
from textual.css.tokenizer import TokenError
from textual.geometry import Region
from textual.screen import Screen
from textual.containers import Container
from textual.widgets import Static

from .main_navigation import MainNavigationBar

if TYPE_CHECKING:
    from textual.widget import Widget

    from tldw_chatbook.app import TldwCli


def _static_content_unchanged(current: Any, new: Any) -> bool:
    """Return True only when ``current`` and ``new`` are provably identical.

    Checks exact types so mixed or subclassed renderables are never skipped:
    - ``str``: direct string equality.
    - ``textual.content.Content``: ``plain`` AND ``spans`` equality
      (``Content.__eq__`` ignores ``spans``, TASK-36012).
    - ``rich.text.Text``: ``plain``, ``spans``, AND ``style`` equality.
    - Any other or mixed type: returns ``False`` (always repaint).

    Args:
        current: Existing value from ``widget.content``.
        new: Candidate content to render.

    Returns:
        ``True`` if painting ``new`` is guaranteed to be a no-op.
    """
    current_type = type(current)
    new_type = type(new)
    if current_type is not new_type:
        return False
    if current_type is str:
        return bool(current == new)
    if current_type is Content:
        return bool(current.plain == new.plain and current.spans == new.spans)
    if current_type is Text:
        return bool(
            current.plain == new.plain
            and current.spans == new.spans
            and current.style == new.style
            and (
                current.justify,
                current.overflow,
                current.no_wrap,
                current.end,
                current.tab_size,
            )
            == (
                new.justify,
                new.overflow,
                new.no_wrap,
                new.end,
                new.tab_size,
            )
        )
    return False


def repaint_static(
    widget: Static,
    content: Any,
    *,
    layout: bool = False,
    skip_unchanged: bool = True,
) -> bool:
    """Repaint a ``Static`` widget safely, defaulting to ``layout=False``.

    Args:
        widget: Target ``Static`` widget (or compatible test double).
        content: New content/renderable to pass to ``widget.update``.
        layout: Whether to trigger a layout pass. Defaults to ``False`` so
            timer-path repaints of fixed-size boxes do not arm whole-screen
            reflows. Pass ``layout=True`` explicitly when the widget's box
            depends on content size (e.g. ``height: auto``).
        skip_unchanged: When ``True`` (the default), skip ``widget.update``
            if ``widget.content`` is provably identical (including styles and
            spans) to ``content``.

    Returns:
        ``True`` if ``widget.update(...)`` was called; ``False`` if skipped.
    """
    if skip_unchanged:
        current = getattr(widget, "content", None)
        if _static_content_unchanged(current, content):
            return False
    widget.update(content, layout=layout)
    return True


def _validate_exclusive_worker_group(group: str) -> str:
    """Validate that an exclusive worker names an explicit non-default group.

    Args:
        group: Candidate worker group name.

    Returns:
        The validated group name.

    Raises:
        ValueError: If ``group`` is not a non-empty string or is ``"default"``.
    """
    if not isinstance(group, str) or not group.strip() or group == "default":
        raise ValueError(
            "Exclusive workers must specify an explicit non-empty, non-'default' "
            f"group (got {group!r}); prefer self.run_exclusive_worker(..., group=...)."
        )
    return group


class BaseAppScreen(Screen):
    """
    Base screen class for all application screens.
    Provides common functionality like navigation bar and state management.
    """

    class ContentsRebuilt(Message):
        """Report completion of a primary screen's child reconstruction."""

        def __init__(self, screen: "BaseAppScreen") -> None:
            super().__init__()
            self.screen = screen

    BUNDLED_CSS = """
    BaseAppScreen {
        background: $background;
    }

    #screen-content {
        width: 100%;
        height: 1fr;
        min-height: 0;
        padding-top: 0;
    }
    """

    #: task-31825: below this shell height, DestinationHeader's stacked
    #: title/subtitle/status block (5 of 24 rows at the 80x24 floor --
    #: measured live in task-31419) gives up its subtitle row. Pinned to
    #: the floor tests' own 24 so "at/below the floor" and "compact" mean
    #: the same terminal size everywhere in this program.
    _DESTINATION_HEADER_COMPACT_FLOOR_HEIGHT = 24

    #: Textual's own breakpoint mechanism (`Screen._on_resize` ->
    #: `update_classes`, evaluated on every resize). ``compose`` sets the
    #: first value itself, so the screen's first resize finds nothing to
    #: change and does not restyle the tree (TASK-48431). Every screen shares
    #: this base, so every DestinationHeader user gets the trigger with no
    #: per-screen code (`.shell-header-compact .workbench-header` in
    #: components/_workbench.tcss is the only other half of the wiring),
    #: except ChatScreen, which empties its own copy and applies these from
    #: `on_resize`, restyling only what their rules style (TASK-38950).
    VERTICAL_BREAKPOINTS = [
        (0, "shell-header-compact"),
        (_DESTINATION_HEADER_COMPACT_FLOOR_HEIGHT + 1, "shell-header-normal"),
    ]

    #: Roleplay frame B0 (the shared adaptive-pane-shell ADR): the opt-in Tab region. ``None`` -- every
    #: route in B0 -- keeps Textual's stock app-wide Tab walk exactly. A
    #: selector string (Roleplay sets ``"#screen-content, #screen-content *"``
    #: in B3) confines Tab/Shift+Tab to it while focus is inside; from chrome
    #: (nav bar, footer) the walk stays app-wide so the bar remains
    #: traversable -- the Library task-32052 / Console TASK-2154.11 rule as one
    #: shared seam.
    TAB_REGION: ClassVar[str | None] = None

    #: TASK-49587: the control focus was last PUT on, by a click, a key or the
    #: app. ``focused`` differs from it while focus is cleared, or parked:
    #: Textual moves it to a neighbour, which nobody chose, when the focused
    #: control is removed, hidden, disabled or blurred (``_reset_focus``).
    focus_place: "Widget | None" = None


    def __init_subclass__(cls, **kwargs: Any) -> None:
        """Reject an invalid ``TAB_REGION`` when the subclass is defined.

        Roleplay frame B3 (a B0 carry-over): the selector used to be parsed
        on the first Tab press, inside a binding action, where an error
        becomes an app exit. Only a class that sets ``TAB_REGION`` itself is
        checked; an inherited value was checked on the class that set it.

        Args:
            **kwargs: Forwarded to ``Screen.__init_subclass__`` (the
                DOMNode/Widget keywords such as ``inherit_bindings``).

        Raises:
            TypeError: ``TAB_REGION`` is neither ``None`` nor a selector
                string that parses to at least one selector.
        """
        super().__init_subclass__(**kwargs)
        region = cls.__dict__.get("TAB_REGION")
        if region is None:
            return
        try:
            selectors = parse_selectors(region) if isinstance(region, str) else ()
        except TokenError as error:
            raise TypeError(
                f"{cls.__qualname__}.TAB_REGION is not a valid selector: {region!r}"
            ) from error
        if not selectors:
            raise TypeError(
                f"{cls.__qualname__}.TAB_REGION must be a non-empty selector"
                f" string or None, not {region!r}"
            )

    BINDINGS = [
        # Replaces Screen's ("tab", "app.focus_next") and ("shift+tab",
        # "app.focus_previous") through DOMNode._merge_bindings (a later class
        # wins per key). Non-priority like Screen's: a priority Tab here would
        # preempt every screen's own on_key Tab trap (lessons-textual).
        # ChatScreen and LibraryScreen re-declare tab and keep theirs. Never
        # gate region_focus_* off in check_action: once this replaces
        # Screen's binding there is no fall-through, so False kills Tab.
        Binding("tab", "region_focus_next", "Focus Next", show=False),
        Binding("shift+tab", "region_focus_previous", "Focus Previous", show=False),
        # Re-spread the rest of Screen.BINDINGS: App._show_generic_screen_help
        # renders F1 from getattr(screen, "BINDINGS") on ten screens, and
        # PersonasScreen and ChatScreen spread this list; without it the
        # "Copy selected text" row would vanish from their help.
        *(
            binding
            for binding in Screen.BINDINGS
            if binding.key not in ("tab", "shift+tab")
        ),
    ]

    def __init__(self, app_instance: "TldwCli", screen_name: str, **kwargs):
        super().__init__(**kwargs)
        self.app_instance = app_instance
        self.screen_name = screen_name
        self.state_data: Dict[str, Any] = {}
        #: (source, shortcuts) persisted so footer hints survive recompose.
        self._footer_shortcut_registration: Optional[tuple] = None
        #: task-2854: the value handed to this screen's own ``MainNavigationBar``
        #: as ``active``/``active_route``. Defaults to ``screen_name`` -- today's
        #: behavior for every screen. A screen whose route is folded under
        #: another destination in ``shell_destinations.py`` for label/search
        #: purposes ONLY (e.g. Study is folded under Library, but renders none
        #: of Library's chrome -- no rail, no Library canvas) can override this
        #: to a value that resolves to no real destination (``""``), so its nav
        #: bar shows no highlighted tab instead of falsely claiming the owning
        #: destination is still on screen. The fold itself stays intact for
        #: every other consumer (Home's "Opens:" labels, the command palette's
        #: search aliases, screen routing) -- only this screen's OWN composed
        #: nav bar's highlight is affected.
        self.nav_bar_active: str = screen_name

        logger.debug(f"Initializing {self.__class__.__name__} screen: {screen_name}")

    repaint_static = staticmethod(repaint_static)

    def run_exclusive_worker(
        self,
        work: Any,
        *,
        group: str,
        name: str | None = "",
        description: str = "",
        exit_on_error: bool = True,
        start: bool = True,
        thread: bool = False,
    ) -> Any:
        """Schedule an exclusive worker with a mandatory, named group.

        Args:
            work: Coroutine, callable, or awaitable to run as a worker.
            group: Explicit non-empty, non-``"default"`` worker group name.
            name: Optional worker name.
            description: Optional worker description.
            exit_on_error: Forwarded to ``run_worker``.
            start: Forwarded to ``run_worker``.
            thread: Forwarded to ``run_worker``.

        Returns:
            The created Textual ``Worker`` instance.
        """
        try:
            validated_group = _validate_exclusive_worker_group(group)
        except ValueError:
            if inspect.iscoroutine(work):
                work.close()
            raise
        return self.run_worker(
            work,
            name=name,
            group=validated_group,
            description=description,
            exit_on_error=exit_on_error,
            start=start,
            exclusive=True,
            thread=thread,
        )

    def run_worker(
        self,
        work: Any,
        name: str | None = "",
        group: str = "default",
        description: str = "",
        exit_on_error: bool = True,
        start: bool = True,
        exclusive: bool = False,
        thread: bool = False,
    ) -> Any:
        """Schedule a Textual worker, refusing ungrouped ``exclusive=True`` calls."""
        if exclusive:
            try:
                group = _validate_exclusive_worker_group(group)
            except ValueError:
                if inspect.iscoroutine(work):
                    work.close()
                raise
        return super().run_worker(
            work,
            name=name,
            group=group,
            description=description,
            exit_on_error=exit_on_error,
            start=start,
            exclusive=exclusive,
            thread=thread,
        )

    def refresh(
        self,
        *regions: Region,
        repaint: bool = True,
        layout: bool = False,
        recompose: bool = False,
    ) -> "BaseAppScreen":
        """Recompose, releasing any stale mouse capture first.

        ``Widget.recompose()`` (what ``refresh(recompose=True)`` schedules)
        unconditionally removes and remounts every child. If ``App.
        mouse_captured`` currently points at one of those children -- e.g. an
        ``Input`` mid click/selection whose ``MouseUp`` hasn't arrived yet
        (plausible over textual-serve's websocket transport, where down/up
        travel as independently-timed messages) -- ``Input`` has no
        ``_on_hide`` handler to release the mouse on removal (unlike
        ``TextArea``/``ScrollBar``, Textual's other two mouse-capturing
        widgets, which both do). The result: ``mouse_captured`` is left
        referencing a removed widget forever. From then on EVERY mouse event
        anywhere in the app -- routed through ``Screen._forward_event``/
        ``_handle_mouse_move``, both of which special-case ``if self.app.
        mouse_captured: ... self.find_widget(widget)`` -- hits ``NoWidget``
        and is silently swallowed, permanently breaking click dispatch
        app-wide (keyboard input is unaffected: it never consults
        ``mouse_captured``). Only a real screen switch self-heals this,
        because ``App.push_screen``/``switch_screen``/``_replace_screen``
        already defensively call ``capture_mouse(None)`` before swapping
        screens -- but a same-screen ``BaseAppScreen`` content recompose
        (used throughout, e.g. the Library skills/prompts/notes in-canvas
        editors reopening via ``self.refresh(recompose=True)``) never got
        that same protection, so the app can get stuck with no screen switch
        able to fire either. Releasing the capture here, mirroring that
        existing Textual idiom, closes the gap at its root: any widget about
        to be recomposed away is released *before* it can be orphaned.

        task-31946 put the KEYBOARD focus capture/restore here too. Tier-2
        review S19 moved it one level down, into ``recompose()`` itself --
        see that method's docstring. This override keeps only the
        capture-time mouse release, which is deliberately separate: it has
        to fire the moment ``refresh()`` is CALLED, before the deferred
        teardown, which is the whole point of task-627's two-stage guard.
        """
        if recompose and self.is_running:
            try:
                self.app.capture_mouse(None)
            except Exception:
                logger.debug(
                    "Mouse-capture release before recompose skipped.", exc_info=True
                )
        return super().refresh(
            *regions, repaint=repaint, layout=layout, recompose=recompose
        )

    def set_focus(
        self,
        widget: "Widget | None",
        scroll_visible: bool = True,
        from_app_focus: bool = False,
    ) -> None:
        """Focus ``widget`` unless it is detached or being removed (TASK-34000.26).

        Textual 8.2.8 accepts a focus write onto a widget that ``App._prune``
        has already marked ``_pruning`` (``Screen.set_focus`` checks only
        ``focusable``, which reads ``visible`` and never ``_pruning``) and
        leaves ``screen.focused`` on it after the detach; every non-priority
        key then dispatches into a dead message pump and the keyboard is gone
        until a click (review finding S-10; mechanism in
        ``verify/nl-v-s-10/textual-dead-focus-mechanism.out``).

        A refused write leaves focus where it was, so a caller that checks
        ``self.focused is widget`` sees "not landed" and retries against the
        live tree (the Library's list-entry arm does exactly that). A ``None``
        write is always honoured. ``_pruning`` is private Textual state:
        listed in ``lessons-textual.md`` (TASK-23025 entry) with the other
        readers.

        A write that lands also becomes ``focus_place`` (TASK-49587), and so
        does one refused while focus is parked: a key asked for it just before
        a repaint took its target. Clearing focus leaves that alone.

        Args:
            widget: The widget to focus, or ``None`` to clear focus.
            scroll_visible: Forwarded to ``Screen.set_focus``.
            from_app_focus: Forwarded to ``Screen.set_focus``.
        """
        if widget is not None and (
            getattr(widget, "_pruning", False) or not widget.is_attached
        ):
            logger.debug(
                "Refused a focus write onto a widget being removed: {}",
                getattr(widget, "id", None) or type(widget).__name__,
            )
            if self.focused is not self.focus_place:
                self.focus_place = widget
            return
        super().set_focus(widget, scroll_visible, from_app_focus)
        if widget is not None and self.focused is widget:  # it can be refused
            self.focus_place = widget

    def _reset_focus(
        self, widget: "Widget", avoiding: "list[Widget] | None" = None
    ) -> None:
        """Park focus as Textual does, but leave ``focus_place`` (TASK-49587)."""
        place = self.focus_place
        super()._reset_focus(widget, avoiding)
        self.focus_place = place

    def _queue_focus_restore_after_recompose(self, previous: Optional[str]) -> None:
        """Re-post the restore behind everything else this refresh queued."""
        self.call_after_refresh(self.restore_focus_after_recompose, previous)

    def _focus_identity_for_recompose(self) -> Optional[str]:
        """Id selector of whatever holds focus right now, or ``None``.

        ``None`` means "restore nothing", and covers both cases where a
        restore would be wrong rather than merely unhelpful: the screen had
        no focus to lose (a recompose that starts unfocused should not
        seize the keyboard), or the focused widget has no id and therefore
        cannot be identified again after the remount. Subclasses narrow
        this further -- the Library refuses to record a reader pane GRIP,
        which is where Textual dumps focus by accident and never a target
        worth restoring.
        """
        widget_id = getattr(self.focused, "id", None)
        return f"#{widget_id}" if widget_id else None

    def restore_focus_after_recompose(self, previous: Optional[str]) -> None:
        """Re-focus the equivalent widget after a recompose (task-31946).

        Only acts when the recompose actually LOST focus: an explicit
        follow-up that already focused something real (the Library's
        ``then=`` callbacks, a canvas-scoped restore) wins untouched, which
        is also what keeps this from double-firing with the Media restore
        ``LibraryScreen`` runs from its own override of this method.

        Order of preference:

        1. the same-id widget, when the remount produced one again (the
           overwhelmingly common case -- a recompose rebuilds the same
           tree) and it is still ``focusable``; ``Screen.set_focus``
           silently NO-OPS on a widget whose ``focusable`` is False, so a
           row that came back disabled must fall through rather than count
           as success;
        2. otherwise the first focusable widget INSIDE ``#screen-content``
           -- the defined fallback. Scoped to the content area on purpose
           (PR L review item 1): ``focus_chain[0]`` is the
           ``MainNavigationBar``'s first tab on every screen, where a
           blind Enter LEAVES THE SCREEN -- a key that was inert before
           this seam existed. Nothing screen-recomposes a ``LabScreen``
           today (``lab_frame.py`` re-lays its rail without a recompose),
           but its body mounts in a later ``call_after_refresh``, so a
           future recompose would find the captured id absent and land
           here -- on ``LabModeStrip``'s chips, where Enter switches Lab
           mode. Narrower than leaving the screen; excluding the chips
           is a follow-up if that path ever fires.
           The bare ``focus_chain[0]`` remains the last resort for a
           screen whose content area holds nothing focusable at all;
           mounted and keyboard-reachable still beats ``None``.

        ``scroll_visible=False``: this restores FOCUS, never scroll
        position (PR F measured the default re-scrolling a Media row back
        into view and reinstating a restore the user's wheel had cancelled).

        Args:
            previous: Identity from ``_focus_identity_for_recompose``, or
                ``None`` to leave focus alone.
        """
        if previous is None or not self.is_running:
            return
        focused = self.focused
        if focused is not None and focused.is_attached:
            return
        try:
            target = self.query_one(previous)
        except QueryError:
            target = None
        if target is None or not target.focusable:
            target = self._first_focusable_in_content()
        if target is not None:
            self.set_focus(target, scroll_visible=False)

    def _first_focusable_in_content(self) -> "Widget | None":
        """The fallback target: first focusable widget under content.

        Falls back to the screen's own first focusable widget only when
        the content area holds none (or has not been composed yet) --
        see ``restore_focus_after_recompose`` for why the nav bar must
        not be the first choice.
        """
        chain = self.focus_chain
        content = next(iter(self.query("#screen-content")), None)
        if content is not None:
            inside = next((w for w in chain if content in w.ancestors), None)
            if inside is not None:
                return inside
        return next(iter(chain), None)

    def arrival_focus_target(self) -> "Widget | None":
        """Where Tab lands when this opted-in screen has nothing focused.

        ``_move_region_focus`` consults it while ``TAB_REGION`` is set and
        nothing holds focus, or focus sits on a content control the layout
        has hidden (outside the focus chain). First paint is still ``AUTO_FOCUS``'s (the App's
        by default, which the nav bar's mount settling expects); a screen
        that lands its own arrival names the same widget here (Roleplay,
        frame slice B3). An override returns a widget in this screen's
        ``focus_chain`` (displayed, enabled, with every ancestor displayed)
        inside ``TAB_REGION``, or ``None`` to fall back to the region walk.
        A target outside the region or outside the focus chain is ignored
        the same way: the default can return the nav bar when the content
        holds nothing focusable yet, and ``focusable`` alone passes a widget
        under a ``display: none`` container.

        Returns:
            ``_first_focusable_in_content()`` by default.
        """
        return self._first_focusable_in_content()

    def action_region_focus_next(self) -> None:
        """Tab: confined to ``TAB_REGION`` when set, else Textual's own walk."""
        self._move_region_focus(1)

    def action_region_focus_previous(self) -> None:
        """Shift+Tab: the reverse of ``action_region_focus_next``."""
        self._move_region_focus(-1)

    def _move_region_focus(self, direction: int) -> "Widget | None":
        """Move focus one step, inside ``TAB_REGION`` while focus is in it.

        Args:
            direction: ``1`` for Tab, ``-1`` for Shift+Tab.

        Returns:
            The newly focused widget, or ``None``.
        """
        region = self.TAB_REGION
        if region is None:
            # Exactly what Screen's binding ran: App.action_focus_next is
            # ``self.screen.focus_next()``, and this binding only fires while
            # this screen is ``app.screen``. Kept as the App call so a future
            # TldwCli override still applies on every non-opted route.
            if direction > 0:
                self.app.action_focus_next()
            else:
                self.app.action_focus_previous()
            return self.focused
        focused = self.focused
        selector_set = parse_selectors(region)
        chain = self.focus_chain
        # A content control outside the chain counts as no focus: hiding the
        # pane that held focus leaves it on a hidden sibling, not on None
        # (Textual's _reset_focus; lessons-textual TASK-41129), and Tab must
        # not walk on from a control nobody can see (Roleplay frame B3, I1).
        if focused is None or (focused not in chain and match(selector_set, focused)):
            target = self.arrival_focus_target()
            # Only a target inside the region and in the focus chain: the
            # default hook falls back to the screen's first focusable widget
            # (often the nav bar) when the content holds nothing focusable
            # yet, and ``focusable`` reads visibility, not an ancestor's
            # ``display`` (a target in a hidden pane would focus unseen).
            if target is not None and target in chain and match(selector_set, target):
                self.set_focus(target)
                return self.focused
            selector = region
        elif match(selector_set, focused):
            # The same predicate Screen._move_focus filters with, so "inside"
            # and "walk" can never disagree.
            selector = region
        else:
            selector = "*"
        if direction > 0:
            return self.focus_next(selector)
        return self.focus_previous(selector)

    async def recompose(self) -> None:
        """Release any mouse capture again immediately before the actual
        teardown -- task-627.

        ``refresh(recompose=True)`` (overridden above) already releases
        capture at the moment it is CALLED, but Textual's own
        ``Widget.refresh(recompose=True)`` only *schedules* the real
        teardown (``self.call_next(self._check_recompose)``) -- it runs on
        a LATER iteration of the message loop, not synchronously. Live UAT
        (task-627) reproduced the exact "every mouse click silently
        swallowed app-wide" symptom the ``refresh()`` guard above was
        supposed to prevent: reproduced headlessly by injecting a NEW
        ``capture_mouse()`` call in that exact window (after ``refresh()``
        released the OLD capture, before the deferred recompose actually
        ran) and confirming ``App.mouse_captured`` was left pointing at the
        (now torn-down) widget afterward -- i.e. a real, exploitable gap:
        anything that captures the mouse in that window (a MouseDown on an
        Input/TextArea/ScrollBar arriving as a separately-timed message --
        entirely plausible over a laggy transport where down/up travel
        independently, as this app's textual-serve-driven UAT sessions do)
        leaks exactly like the original bug, since the earlier guard only
        ever checks capture state once, at ``refresh()``-call time.

        Overriding ``recompose()`` itself -- the coroutine Textual's
        deferred ``_check_recompose`` actually calls to perform the
        teardown -- releases capture as the very first synchronous
        statement of that same coroutine. asyncio only yields control at
        ``await`` points, so nothing else in the event loop can run between
        this release and ``super().recompose()`` initiating the real
        ``remove()``/``mount_all()`` teardown below it: this NARROWS the
        window to the teardown drain itself, it does not close it entirely
        (post-review correction, task-627: an EARLIER draft of this
        docstring overclaimed "closed entirely" -- a code-review probe
        proved that wrong). ``super().recompose()``'s own
        ``query_children("*")...remove()`` await lets each child's message
        pump drain before it's actually pruned; a message ALREADY queued on
        a CHILD's own pump before this method ever ran (e.g. a forwarded
        MouseDown not yet dispatched) can still be processed DURING that
        drain -- ``Input._on_mouse_down`` calls ``capture_mouse()``
        unconditionally, and ``Widget.capture_mouse()`` has no attachment
        guard, so it happily re-captures a widget that is mid-removal.
        Recomposing ALWAYS removes and remounts every child regardless of
        which specific widget currently holds capture (mirrors the
        `refresh()` guard's own reasoning), so the pre-teardown release
        above stays unconditional rather than trying to identify whether
        the captured widget is actually a descendant.

        The sweep below closes that residual gap: once ``recompose()`` has
        fully finished (removal AND remount both done), a capture that
        landed during the drain is by definition now pointing at a
        NO-LONGER-ATTACHED widget (nothing legitimately mounted during
        remount would already be captured) -- ``is_attached`` distinguishes
        that stale case from a widget a *later*, entirely unrelated
        interaction has since legitimately captured (which must be left
        alone).

        **Focus restore lives here, not in ``refresh()`` (tier-2 review
        S19).** task-31946 built the capture/restore pair as "the ONE seam"
        but put it in ``refresh(recompose=True)``, which is only one of the
        two doors into a recompose: nine production call sites reach the
        teardown by awaiting ``recompose()`` directly (``workflows_screen``,
        three ``Library_Modules``, and six in ``library_screen``), and every
        one of them lost ``screen.focused`` with no restore queued.
        ``Widget.refresh(recompose=True)`` schedules ``_check_recompose``,
        which calls exactly this coroutine, so capturing here covers BOTH
        doors by construction -- and it reads focus at teardown time rather
        than at ``refresh()``-call time, which is strictly more accurate.
        The two-hop queue order below is unchanged and still load-bearing.

        **Refused, before anything is torn down, when it could never
        finish (TASK-34000.4).** Awaited on the message pump of a widget
        this recompose removes, the teardown waits for that pump and that
        pump waits for the teardown: the Library's Media "Export…" froze
        the whole app that way, Ctrl+Q included. See
        ``surface_swap_guard`` for the exact predicate.

        Raises:
            SurfaceSwapSelfAwaitError: If awaited from a handler, or a
                ``call_later`` callback, on a widget below one of this
                screen's children.
        """
        if self.is_attached and not self._pruning:
            # Imported here, not at module top: this module is resident at
            # ``_ui_ready`` and the ADR-097 ui-ready module census has no
            # headroom; the guard is only needed once a screen recomposes.
            from .surface_swap_guard import ensure_surface_swap_not_self_awaited

            # The same set ``Widget.recompose`` removes; an unattached or
            # pruning screen removes nothing and returns at once.
            ensure_surface_swap_not_self_awaited(
                self.query_children("*").exclude(".-textual-system"),
                seam=f"{type(self).__name__}.recompose",
            )
        try:
            monitor = getattr(self.app_instance, "ui_responsiveness_monitor", None)
            if monitor is not None:
                monitor.record_refresh("screen_recompose")
        except Exception:  # noqa: BLE001, S110 - diagnostics cannot interfere with teardown
            pass
        self.release_mouse_capture_for_teardown()
        focus_identity = (
            self._focus_identity_for_recompose() if self.is_running else None
        )
        await super().recompose()
        self.sweep_stale_mouse_capture()
        if focus_identity is not None:
            # TWO hops on purpose. ``call_after_refresh`` posts an
            # ``InvokeLater`` message, so callbacks run in POST order -- and
            # a caller queues its own post-recompose work (via
            # ``call_after_refresh`` right after ``self.refresh(recompose=
            # True)``) BEFORE this coroutine ever runs. Posting the real
            # restore from inside a first hop puts it at the BACK of that
            # queue, so the restore always runs after the caller's own
            # passes. Concretely (PR L review item 3): the Library's
            # stage-visibility pass hides containers, and a widget that
            # becomes hidden BLURS ITSELF (``Widget._on_hide`` -> ``blur()``),
            # so a restore that landed before it would put focus straight
            # back to ``None``. ``Widget.focusable`` reads ``visible``,
            # which cannot see a hide that has not happened yet -- ordering
            # is the only fix.
            self.call_after_refresh(
                self._queue_focus_restore_after_recompose, focus_identity
            )
        self.post_message(self.ContentsRebuilt(self))

    def children_safe_to_await_removing(self, parent: "Widget") -> "tuple[Widget, ...]":
        """Return ``parent``'s children for a removal this coroutine will await.

        The region-scoped twin of ``recompose``'s own refusal (TASK-34000.4):
        a screen that swaps one host's children instead of rebuilding itself
        asks here first, so the swap cannot be awaited from the pump of a
        widget inside the children it removes.

        Args:
            parent: The host whose children are about to be removed.

        Returns:
            ``parent``'s current children, in order.

        Raises:
            SurfaceSwapSelfAwaitError: If awaited on the message pump of a
                widget below one of those children.
        """
        from .surface_swap_guard import ensure_surface_swap_not_self_awaited

        outgoing = tuple(parent.children)
        ensure_surface_swap_not_self_awaited(
            outgoing, seam=f"{type(self).__name__} child swap of {parent!r}"
        )
        return outgoing

    def release_mouse_capture_for_teardown(self) -> None:
        """Release any mouse capture before removing widgets.

        Extracted from ``recompose`` (task-15475) so a screen that tears
        widgets down WITHOUT a screen recompose -- a region-scoped swap, which
        several screens now do instead of rebuilding themselves -- gets the
        same protection. The captured widget is not identified first: any
        teardown can orphan it, and ``Input`` has no ``_on_hide`` to release
        the mouse on removal, so the release stays unconditional exactly as
        ``recompose``'s own reasoning above requires.
        """
        if not self.is_running:
            return
        try:
            self.app.capture_mouse(None)
        except Exception:
            logger.debug("Mouse-capture release before teardown skipped.")

    def sweep_stale_mouse_capture(self) -> None:
        """Drop a capture left pointing at a no-longer-attached widget.

        The other half of ``release_mouse_capture_for_teardown``: a MouseDown
        already queued on a child's own pump can capture that child DURING the
        removal drain, after the pre-teardown release has run. ``is_attached``
        distinguishes that stale case from a capture a later, unrelated
        interaction legitimately holds (which must be left alone).
        """
        if not self.is_running:
            return
        captured = self.app.mouse_captured
        if captured is not None and not captured.is_attached:
            try:
                self.app.capture_mouse(None)
            except Exception:
                logger.debug("Stale post-teardown mouse-capture sweep skipped.")

    def compose(self) -> ComposeResult:
        """Compose the screen with navigation bar and content."""
        # Imported locally (not at module level): `AppFooterStatus` imports
        # `UI.Navigation.shortcut_context`, and `UI/Navigation/__init__.py`
        # eagerly imports THIS module -- a module-level import here would be
        # a circular import (base_app_screen -> AppFooterStatus ->
        # UI.Navigation package init -> base_app_screen, partially
        # initialized).
        from ...Widgets.AppFooterStatus import AppFooterStatus

        # TASK-48431: name the height class before any child mounts. Left to the
        # first resize (`Screen._on_resize`), it restyled the whole tree right
        # after the screen's resume had styled it.
        breakpoints = sorted(self.VERTICAL_BREAKPOINTS or [], reverse=True)
        height = self.app.size.height
        active = next((name for floor, name in breakpoints if height >= floor), None)
        self.update_classes(
            {name: name == active for _, name in breakpoints}, update=False
        )

        # Navigation bar at the top. task-2854: uses ``nav_bar_active`` (which
        # defaults to ``screen_name``, see ``__init__``), not ``screen_name``
        # directly, so a screen can opt out of a misleading destination
        # highlight without touching every other screen's behavior.
        yield MainNavigationBar(
            active=self.nav_bar_active, active_route=self.nav_bar_active
        )

        # Content area below navigation
        with Container(id="screen-content"):
            yield from self._compose_content_or_failure()

        # Per-screen footer status bar (task-264): the App only ever mounts
        # ONE Footer-equivalent widget on its DEFAULT screen (app.py's own
        # compose()), which is occluded the moment any BaseAppScreen is
        # pushed on top -- `App.query_one`/`query` always resolve against
        # `App.default_screen` by design (see `App._get_dom_base`), so a
        # caller doing `self.app.query_one(AppFooterStatus)` from within a
        # pushed screen silently updates an invisible widget. Composing an
        # `AppFooterStatus` here gives every screen its OWN instance that
        # `self.query_one(AppFooterStatus)` (queried against the screen
        # itself) correctly resolves.
        footer = AppFooterStatus(
            id="screen-footer-status",
            # task-17653: the footer token counter is retired — the Console
            # cost chip is the single token/cost surface, so no screen arms
            # the counter (chat used to, leaving it one write away from
            # duplicating the chip).
            show_token_count=False,
        )
        # Screen-level recompose (settings' recompose=True reactives,
        # library/chat `refresh(recompose=True)` calls) re-runs THIS method
        # and replaces the footer with a fresh instance -- re-seed the
        # persisted registration so hints survive recompose. Safe pre-mount:
        # `set_workbench_shortcuts` updates child Statics the footer holds
        # as instance attributes.
        registration = getattr(self, "_footer_shortcut_registration", None)
        if registration is not None:
            footer.set_workbench_shortcuts(
                source=registration[0], shortcuts=registration[1]
            )
        yield footer

    def _compose_content_or_failure(self) -> ComposeResult:
        """Compose this screen's content, degrading to an error panel on failure.

        A destination that cannot build its own body must not take the app
        down with it. Textual composes a screen inside its mount pipeline, so
        an exception raised in ``compose_content`` is NOT raised back to
        whoever called ``switch_screen`` -- Textual records it on the App and
        exits the process. The navigation handler's try/except therefore
        cannot see it, and this is the only place that can.

        Concretely: the MCP canvases read ``Select.NULL`` (Textual 8+) while
        composing, so on an older Textual clicking MCP killed the whole app.

        Widgets already yielded before the failure stay mounted -- a partly
        built screen with a visible explanation beats a dead application.

        Returns:
            The subclass's content, or an error panel describing the failure.
        """
        try:
            yield from self.compose_content()
        except Exception as exc:
            logger.opt(exception=True).error(
                "Screen content failed to compose "
                f"(screen={self.screen_name!r}, exception_category={type(exc).__name__})."
            )
            yield Container(
                Static(
                    f"This screen failed to load.\n\n"
                    f"{type(exc).__name__}: {exc}\n\n"
                    "The rest of the app is unaffected -- use the navigation "
                    "bar above to go elsewhere. Details are in the log.",
                    id="screen-content-error-message",
                ),
                id="screen-content-error",
            )

    def compose_content(self) -> ComposeResult:
        """Override in subclasses to provide screen-specific content."""
        yield Container()  # Default empty container

    def register_footer_shortcuts(self, *, source: str, shortcuts: tuple) -> None:
        """Register a workbench shortcut set with this screen's footer.

        The registration is persisted on the screen so it survives a
        screen-level recompose (which replaces the footer widget -- see
        ``compose()``). Screens with a STATIC hint set should use this
        instead of talking to the footer directly; a screen whose context is
        dynamic and re-registered on every state transition (personas) may
        still drive ``set_shortcut_context`` itself.

        Args:
            source: Context owner tag (e.g. "console"); scopes clears.
            shortcuts: ``((key, label), ...)`` pairs to render; a third
                ``False`` marks a key that does nothing here (no hint at all).
        """
        registration = (source, tuple(shortcuts))
        self._footer_shortcut_registration = registration
        footer = self._footer_status()
        if footer is not None:
            footer.set_workbench_shortcuts(
                source=registration[0], shortcuts=registration[1]
            )

    def clear_footer_shortcuts(self, *, source: str) -> None:
        """Clear this screen's footer hints if ``source`` still owns them.

        Mirrors ``AppFooterStatus.clear_shortcut_context``'s source guard for
        the persisted copy, so a stale suspend cannot drop a newer owner's
        registration.
        """
        registration = getattr(self, "_footer_shortcut_registration", None)
        if registration is not None and registration[0] == source:
            self._footer_shortcut_registration = None
        footer = self._footer_status()
        if footer is not None:
            footer.clear_shortcut_context(source=source)

    def _footer_status(self):
        """This screen's own AppFooterStatus, or None before compose."""
        from ...Widgets.AppFooterStatus import AppFooterStatus  # noqa: PLC0415 -- circular (see compose)

        try:
            return self.query_one(AppFooterStatus)
        except QueryError:
            return None

    def save_state(self) -> Dict[str, Any]:
        """Save the current state of the screen."""
        # Override in subclasses to save specific state
        return self.state_data

    def restore_state(self, state: Dict[str, Any]) -> None:
        """Restore a previously saved state."""
        # Override in subclasses to restore specific state
        self.state_data = state

    def on_mount(self) -> None:
        """Called when the screen is mounted.

        MRO contract: Textual's dispatcher invokes EVERY ``on_mount`` defined
        along the MRO for one Mount event, so a subclass handler must NOT
        call ``super().on_mount()`` -- that runs the parent handler a second
        time. A parent whose ``on_mount`` mounts widgets crashes with
        ``DuplicateIds`` when duplicated (TASK-2610: Lab > Speech). This base
        handler must therefore also stay idempotent: today it only logs, and
        anything heavier added here will run once per subclass that still
        carries a legacy ``super().on_mount()`` call.
        """
        logger.info(f"Screen {self.screen_name} mounted")

    # TASK-24452 note: an `on_screen_suspend` override briefly lived here
    # releasing a screen-owned Buddy view's mouse capture (Qodo #2402
    # finding 3 -- reusable screens suspend instead of unmounting, so an
    # unmount-time release stops covering them). PR #2407 then moved the
    # Buddy overlay's lifetime to an app-level owner
    # (`UI/Navigation/persona_buddy_overlay.py`): screens no longer hold a
    # `_persona_buddy_view` at all, the owner's `is_current` fence rejects
    # interaction the moment `app.screen` changes, its retire/invalid paths
    # release capture per view, and Textual's own `switch_screen` calls
    # `capture_mouse(None)` before every swap. The concern is covered at
    # the owner; a screen-level hook would read an attribute that no
    # longer exists.

    def on_unmount(self) -> None:
        """Called when the screen is unmounted.

        MRO contract (TASK-31418, same rule as ``on_mount`` above): Textual's
        dispatcher invokes EVERY ``on_unmount`` defined along the MRO for one
        Unmount event, so a subclass handler must NOT call
        ``super().on_unmount()`` -- that runs this body a second time.
        Harmless today because this handler only logs, but the next
        non-idempotent teardown added here (a close, a release, a decrement)
        would double-fire in every subclass that still carries a
        ``super().on_unmount()`` call. Probed on Textual 8.2.8 with a
        two-level ``Screen`` subclass: base fired twice per unmount
        (``['child', 'base', 'base']``); the same double-fire was confirmed
        for ``on_mount`` and ``on_screen_resume``. See
        ``backlog/docs/lessons-textual.md`` for the full probe.
        """
        logger.info(f"Screen {self.screen_name} unmounted")
