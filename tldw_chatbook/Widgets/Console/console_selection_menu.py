"""Floating selection-action menu (console selection phase 1).

Mounted on the owning SCREEN at an absolute offset (the same anchoring
mechanism Textual's own tooltips use); NOT a ModalScreen (modals are
layer-centered and cannot anchor at a cell) and NOT a docked transcript
child. Live-spike round 3: the previous ``dock: top`` + ``styles.offset``
combination painted the menu translated by the offset while clipping it to
the un-translated dock slot -- the user saw one button, and hit-tests used
the un-translated region so the other buttons were unclickable. Mounting on
the screen with ``absolute_offset`` folds the position into the widget's
region, so paint, clipping, and hit-testing all agree. Post-layout the
menu clamps itself inside the OWNING TRANSCRIPT's visible box -- never the
bare screen -- because the composer + status bar live below the transcript
(a screen-clamped bottom release painted the menu over them; live spike
2026-08-16).

Escape and click-outside dismiss with no side effects (task-16211 modal
contract, recorded by ADR-068). Keyboard navigation: up/down cycles the
action buttons (skipping disabled ones), Enter activates the focused one,
Escape closes.

Phase 3 task 2: when ``feedback_available`` (selection in agent output)
the menu also offers ``Request changes | LGTM | Comment``; without an
active run the first two render disabled with a dim hint line (Comment
stays reachable).
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from functools import partial, wraps
from inspect import iscoroutinefunction
from typing import TYPE_CHECKING, Any, ClassVar
from weakref import WeakSet

from rich.text import Text
from textual import on
from textual.app import ComposeResult
from textual.binding import Binding
from textual.containers import Vertical
from textual.dom import DOMNode, NoScreen
from textual.events import Click, Key, Resize
from textual.geometry import Offset, Region
from textual.message import Message
from textual.widget import Widget
from textual.widgets import Button, Static


if TYPE_CHECKING:  # pragma: no cover - typing only
    from textual.screen import Screen
    from textual.signal import Signal

# --- Transcript input ownership (ADR-365) -----------------------------------
# Lives here, not in its own module, to keep the UI-ready module census
# (ADR-097) flat: this module is already resident with every importer.


@dataclass(eq=False)
class TranscriptInputVisit:
    """One published view of a store activation."""

    published_at: float
    is_current: Callable[[], bool]


def _managed_transcript(node: object) -> Any:
    while isinstance(node, DOMNode):
        if getattr(node, "_transcript_surface", None) is not None:
            return node
        if (owner := getattr(node, "_transcript_input_owner", None)) is not None:
            node = owner
        else:
            node = node.parent
    return None


def _current_visit(owner: Any) -> TranscriptInputVisit | None:
    visit = getattr(owner, "_transcript_input_visit", None)
    return visit if visit is not None and visit.is_current() else None


def transcript_action_current(message: Message, receiver: Widget | None = None) -> bool:
    """Check the input's original visit, including after it bubbles."""
    origin = getattr(message, "_transcript_input_visit", None)
    if origin is not None:
        return origin.is_current()
    owner = (
        _managed_transcript(message._sender)
        or _managed_transcript(message.control)
        or _managed_transcript(receiver)
    )
    if owner is None:
        return True
    visit = _current_visit(owner)
    if visit is None or message.time < visit.published_at:
        return False
    message._transcript_input_visit = visit
    return True


def transcript_callback(
    node: Widget, callback: Callable[..., Any], *args: Any, **kwargs: Any
) -> Callable[[], Any]:
    """Preserve the visit when Textual schedules a transcript effect."""
    invoke = partial(callback, *args, **kwargs)
    owner = _managed_transcript(node)
    if owner is None:
        return invoke
    visit = _current_visit(owner)

    def run() -> Any:
        if visit is not None and visit.is_current():
            return invoke()
        return None

    return run


def guard_transcript_action(method):
    """Check a Console handler before it consumes a queued action."""

    def allowed(widget: Widget, message: Message) -> bool:
        if transcript_action_current(message, widget):
            return True
        # Mid-switch no visit is published: skip only this handler and let the
        # key reach screen bindings (the transcript's own are off in
        # ``check_action``). Known edge, accepted: a key still bubbling when
        # the next visit publishes can reach a transcript binding, which then
        # acts on the newly projected session.
        if not isinstance(message, Key) or _current_visit(_managed_transcript(widget)):
            message.stop().prevent_default()
        return False

    if iscoroutinefunction(method):

        @wraps(method)
        async def handle(widget, message):
            if allowed(widget, message):
                return await method(widget, message)
            return None
    else:

        @wraps(method)
        def handle(widget, message):
            if allowed(widget, message):
                return method(widget, message)
            return None

    return handle


def transcript_focus(
    node: Widget, target: Widget, *, scroll_visible: bool = True
) -> None:
    """Defer focus only while the requesting transcript visit is current."""
    if _managed_transcript(node) is None:
        target.focus(scroll_visible=scroll_visible)
        return
    screen = node.screen

    def set_focus() -> None:
        if target.is_attached and target.display:
            screen.set_focus(target, scroll_visible=scroll_visible)

    node.app.call_later(transcript_callback(node, set_focus))


#: Every constructed, not-yet-collected selection menu (TASK-21119).
#:
#: Registration happens in ``__init__`` -- synchronously, and strictly BEFORE
#: the widget can be attached to the DOM -- so the registry can never MISS a
#: mounted menu. That direction is the load-bearing one: an under-reporting
#: registry would silently stop dismissal. It CAN over-report (a menu built
#: but never mounted, or removed before its ``Unmount`` ran), which is why
#: liveness is never read from the registry itself: ``selection_menus_on_
#: screen`` re-derives it from the DOM (``menu.screen``), and over-reporting
#: only costs the walk the fix was avoiding. Weak references keep abandoned
#: menus from pinning widget trees in memory.
_LIVE_SELECTION_MENUS: "WeakSet[ConsoleSelectionMenu]" = WeakSet()


def selection_menus_on_screen(screen: "Screen[object]") -> list["ConsoleSelectionMenu"]:
    """Selection menus currently attached under ``screen``.

    The O(1)-ish replacement for ``screen.query(ConsoleSelectionMenu)`` (a
    full-screen DOM walk) on the per-press dismissal path. At most one menu
    is ever mounted, so the candidate set is tiny; each candidate's
    attachment is confirmed against the live DOM (``menu.screen``), never
    against bookkeeping, so a stale registry entry cannot produce a phantom
    menu -- and a detached menu (``NoScreen``) drops out on its own.

    Args:
        screen: The screen whose subtree is being inspected.

    Returns:
        The attached menus, in unspecified order (callers dismiss all of
        them).
    """
    menus: list[ConsoleSelectionMenu] = []
    for menu in _LIVE_SELECTION_MENUS:
        if menu.parent is None:
            continue  # never mounted, or already detached (cheap arm)
        try:
            if menu.screen is screen:
                menus.append(menu)
        except NoScreen:
            continue  # attached to an orphaned subtree mid-teardown
    return menus


#: Shrink-guard class: added by the measured clamp when the owner box is
#: shorter than even the compact menu; drops the container border and the
#: hint line (3 rows) before scrolling. All actions remain reachable.
_SHRUNK_CLASS = "shrunk-for-short-owner"

#: Shown (dim, inside the menu) and carried on the disabled buttons'
#: tooltips when Request changes / LGTM are run-gated (phase 3 task 2).
_NO_RUN_HINT = "No active run — start a run to send review feedback"


class ConsoleSelectionQuoteRequested(Message):
    """Bubbled when the user adds the active selection as a quote to the chat."""

    def __init__(self, quote: str) -> None:
        super().__init__()
        self.quote = quote


class ConsoleSideChatRequested(Message):
    """Bubbled when the user opens an ephemeral side chat about a selection.

    Console selection phase 2: the transcript posts this after the menu's
    "More Details" (``mode="more-details"``) or "Ask in Side Chat"
    (``mode="ask"``) action; the owning ``ChatScreen`` resolves config +
    gateway and pushes ``ConsoleSideChatModal``.
    """

    MODE_MORE_DETAILS = "more-details"
    MODE_ASK = "ask"

    def __init__(self, quote: str, mode: str) -> None:
        super().__init__()
        self.quote = quote
        self.mode = mode


class ConsoleTraceCopyRequested(Message):
    """Copy a captured response target, or its entire source chat."""

    def __init__(
        self,
        session_id: str,
        *,
        message_id: str | None = None,
        source_message_ids: tuple[str, ...] | None = None,
    ) -> None:
        super().__init__()
        self.session_id = session_id
        self.message_id = message_id
        self.source_message_ids = source_message_ids


class ConsoleSelectionNoteRequested(Message):
    """Bubbled when the user saves the active selection as a note.

    task-18156 Task 6 (maintainer request): the transcript posts this after
    the menu's "Create note" action; the owning ``ChatScreen`` derives a
    title from the full selection and writes it through the Notes service.
    Available for EVERY selection -- notes are not review
    feedback, so there is no row-kind or run gating.
    """

    def __init__(
        self,
        quote: str,
        *,
        source_session_id: str | None = None,
        open_note: bool = False,
    ) -> None:
        super().__init__()
        self.quote = quote
        self.source_session_id = source_session_id
        self.open_note = open_note


class ConsoleSelectionFeedbackRequested(Message):
    """Bubbled when the user sends review feedback about a selection.

    Console selection phase 3: the transcript posts this after the menu's
    "Request changes" / "LGTM" / "Comment" actions on a selection in agent
    output; the owning ``ChatScreen`` composes the structured feedback
    message (action header + quoted selection + optional comment) and
    routes it as the next user message via the prompt queue.
    """

    ACTION_REQUEST_CHANGES = "request-changes"
    ACTION_LGM = "lgm"
    ACTION_COMMENT = "comment"

    def __init__(
        self, action: str, quote: str, anchor_message_id: str | None = None
    ) -> None:
        super().__init__()
        self.action = action
        self.quote = quote
        # task-17169: the id of the row the selection came from. Durable
        # feedback needs an anchor the quote cannot provide -- quoted text
        # does not survive a re-render or identify WHICH message it came
        # from when the same text appears twice. None for callers that
        # have no origin row (the feedback is still dispatched; only the
        # audit record is skipped).
        self.anchor_message_id = anchor_message_id


class ConsoleSelectionMenu(Vertical):
    """Floating stacked menu anchored at the selection release cell."""

    can_focus = True

    BUNDLED_CSS = """
    ConsoleSelectionMenu {
        position: absolute;
        /* Live spike 2026-08-16: textual 8.2.8's vertical layout excludes
           position:absolute children from sibling stacking but still feeds
           their height into the fr denominator -- mounted on the screen, the
           menu shrank the 1fr #screen-content sibling by its own height and
           floated the composer above dead rows (the "black bar").
           overlay:screen is the style that removes an overlay from the
           container's flow math entirely. */
        overlay: screen;
        width: auto;
        height: auto;
        border: round $primary;
        background: $surface;
        padding: 0 1;
    }
    /* One row per action (clamp-fix review): the library Button chrome
       (line-pad 1 + tall bottom border) stacked 3 rows per button, so the
       6-action feedback variant measured ~24 rows and towered over short
       transcripts, bleeding past the owner-box clamp onto the composer.
       !important is load-bearing: the library's variant/hover/disabled
       rules re-assert border-top/bottom at equal-or-higher specificity. */
    ConsoleSelectionMenu Button {
        height: 1 !important;
        min-height: 1 !important;
        border: none !important;
        border-top: none !important;
        border-bottom: none !important;
        padding: 0 1 !important;
    }
    /* ANSI color mode (increment review): the library's disabled rule
       (Button:ansi.-style-flat:disabled, specificity (0,3,1)) beats the
       generic compact rule above ((0,0,2)) -- both !important, so
       specificity decides -- and re-grew tall borders on the run-gated
       pair (2-row border-only boxes, labels clipped, 11-row menu). Per-ID
       rules ((1,0,1)) beat any class/pseudo stack textual throws. Applied
       to ALL action IDs, not just the two gated ones: any action may
       end up disabled, and every action must stay one row in every state
       and color mode. */
    ConsoleSelectionMenu #console-selection-copy,
    ConsoleSelectionMenu #console-selection-copy-all,
    ConsoleSelectionMenu #console-selection-copy-all-messages,
    ConsoleSelectionMenu #console-selection-full-message,
    ConsoleSelectionMenu #console-selection-add-to-chat,
    ConsoleSelectionMenu #console-selection-more-details,
    ConsoleSelectionMenu #console-selection-ask-side-chat,
    ConsoleSelectionMenu #console-selection-create-note,
    ConsoleSelectionMenu #console-selection-create-note-go,
    ConsoleSelectionMenu #console-selection-request-changes,
    ConsoleSelectionMenu #console-selection-lgm,
    ConsoleSelectionMenu #console-selection-comment {
        border: none !important;
        border-top: none !important;
        border-bottom: none !important;
    }
    ConsoleSelectionMenu #console-selection-feedback-hint {
        color: $text-muted;
        text-style: dim;
        width: auto;
    }
    /* Shrink guard for boxes shorter than even the compact menu: the
       measured clamp adds this class, trading the container border and
       the hint line for 3 more usable rows, with scrolling if the actions
       still cannot all fit. */
    ConsoleSelectionMenu.shrunk-for-short-owner {
        border: none;
        overflow-y: auto;
    }
    ConsoleSelectionMenu.shrunk-for-short-owner #console-selection-feedback-hint {
        display: none;
    }
    """

    BINDINGS: ClassVar[list[Binding]] = [Binding("escape", "dismiss", show=False)]

    class CopySelection(Message):
        """User chose 'Copy selection' for the active selection."""

    class CopyAll(Message):
        """Copy the source captured by this menu, independent of later selection."""

        def __init__(
            self,
            session_id: str | None,
            message_id: str | None,
            source_message_ids: tuple[str, ...] | None = None,
        ) -> None:
            super().__init__()
            self.session_id = session_id
            self.message_id = message_id
            self.source_message_ids = source_message_ids

    class CopyAllMessages(CopyAll):
        """Copy the whole captured source chat."""

    class SelectFullMessage(Message):
        """Extend only the message-body selection that opened this menu."""

        def __init__(self, row_id: str | None, session_id: str | None) -> None:
            super().__init__()
            self.row_id = row_id
            self.session_id = session_id

    class AddToChat(Message):
        """User chose 'Add to chat' for the active selection."""

    class MoreDetails(Message):
        """User chose 'More Details' (auto-send side chat) for the selection."""

    class AskInSideChat(Message):
        """User chose 'Ask in Side Chat' (freeform) for the selection."""

    class CreateNote(Message):
        """User chose 'Create note' for the active selection."""

        def __init__(
            self,
            *,
            row_id: str | None = None,
            session_id: str | None = None,
            open_note: bool = False,
        ) -> None:
            super().__init__()
            self.row_id = row_id
            self.session_id = session_id
            self.open_note = open_note

    class RequestChanges(Message):
        """User chose 'Request changes' review feedback for the selection.

        Phase 3 task 2: posted only when a run is active (run-gated); the
        owning transcript composes the structured feedback message.
        """

    class Lgm(Message):
        """User chose 'LGTM' review feedback for the selection (run-gated)."""

    class Comment(Message):
        """User chose 'Comment' feedback for the selection (always enabled)."""

    def __init__(
        self,
        *,
        screen_x: int,
        screen_y: int,
        has_add_to_chat: bool = True,
        owner: Widget | None = None,
        feedback_available: bool = False,
        run_active: bool = False,
        selection_top: int | None = None,
        has_copy_all: bool = False,
        has_copy_all_messages: bool = False,
        has_select_full_message: bool = False,
        source_session_id: str | None = None,
        source_message_ids: tuple[str, ...] | None = None,
        response_message_id: str | None = None,
        selection_row_id: str | None = None,
        note_disabled_reason: str = "",
    ) -> None:
        """Anchor the menu at screen coordinates.

        Args:
            screen_x: X anchor (in cells) in SCREEN coordinates -- the
                release column of the drag.
            screen_y: Y anchor in screen coordinates; the caller passes
                ``release_row + 1`` so the menu sits just below the release
                cell.
            has_add_to_chat: Whether to offer the "Add to chat" action.
            owner: The widget that owns the selection lifecycle (the
                ``ConsoleTranscript``). The menu mounts on the SCREEN, so
                its action/dismissal messages are POSTED DIRECTLY to the
                owner instead of bubbling -- screen-level bubbling would
                never reach the transcript's handlers. ``None`` falls back
                to normal bubbling (bare test harnesses).
            feedback_available: Whether the selection sits in agent output
                (tool/diff rows), offering the review-feedback actions.
            run_active: Whether a console run is currently active; when
                False, Request changes / LGTM render disabled with the
                no-run hint (Comment stays enabled).
            selection_top: Screen y of the selected row's top, used ONLY by
                the measured clamp's bottom-overflow placement (the menu
                hops entirely above the row so its highlight strip stays
                visible); NOT part of the anchor. ``None`` (no row, or its
                region unmeasured) keeps the plain bottom-pinned clamp.
            has_copy_all: Offer copying the enclosing response trace.
            has_copy_all_messages: Offer copying the complete source chat.
            has_select_full_message: Offer selecting the complete message body.
            source_session_id: Owning chat identity captured when the menu opens.
            source_message_ids: User/assistant path captured when the menu opens.
            response_message_id: Enclosing assistant response identity.
            selection_row_id: Original selectable body widget identifier.
            note_disabled_reason: Source policy restriction for both note actions.
        """
        super().__init__(id="console-selection-menu")
        self._anchor = (screen_x, screen_y)
        self._owner = owner
        self._transcript_input_owner = owner
        self._restore_focus = transcript_callback(self, self._restore_previous_focus)
        self._has_add_to_chat = has_add_to_chat
        self._feedback_available = feedback_available
        self._run_active = run_active
        self._selection_top = selection_top
        self._has_copy_all = has_copy_all
        self._has_copy_all_messages = has_copy_all_messages
        self._has_select_full_message = has_select_full_message
        self._source_session_id = source_session_id
        self._source_message_ids = source_message_ids
        self._response_message_id = response_message_id
        self._selection_row_id = selection_row_id
        self._note_disabled_reason = note_disabled_reason
        self._clamp_bounds: Region | None = None
        self._layout_refresh_signal: Signal[Screen] | None = None
        #: Widget holding focus before the menu grabbed it (captured in
        #: ``on_mount`` BEFORE focusing the first button); ``None`` =
        #: nothing was focused (or the capture raced teardown), so unmount
        #: falls back to the composer.
        self._previous_focus: Widget | None = None
        #: False once a dismissal says focus has already moved on deliberately
        #: (`dismiss_menu`); unmount then leaves it where it is.
        self._restore_focus_on_unmount = True
        # TASK-21119: register BEFORE any mount can happen. Textual delivers
        # ``Mount`` asynchronously (the widget's own message pump), so an
        # ``on_mount`` registration would leave a window in which the menu is
        # already in the DOM but invisible to the screen's dismissal gate.
        _LIVE_SELECTION_MENUS.add(self)

    @staticmethod
    def _group_header(label: str, group_id: str) -> Static:
        """Build a compact dim section divider for one non-empty action group."""
        return Static(
            Text(f"─ {label}", style="dim"),
            id=f"console-selection-group-{group_id}",
            classes="console-selection-group",
        )

    def compose(self) -> ComposeResult:
        """Build grouped selection actions in keyboard navigation order.

        Yields:
            Compact section dividers, action buttons, and the no-run hint when
            feedback is available. A section header is yielded only when its
            group contains at least one mounted action button.
        """
        copy_buttons: list[Button] = [
            Button("Copy selection", id="console-selection-copy", variant="primary")
        ]
        if self._has_copy_all:
            button = Button("Copy response trace", id="console-selection-copy-all")
            button.tooltip = (
                "Copy this response's thinking, tools, full results, and answer."
            )
            copy_buttons.append(button)
        if self._has_copy_all_messages:
            button = Button(
                "Copy full chat", id="console-selection-copy-all-messages"
            )
            button.tooltip = (
                "Copy this chat's active branch, including every response trace."
            )
            copy_buttons.append(button)
        if self._has_select_full_message:
            button = Button("Select full message", id="console-selection-full-message")
            button.tooltip = (
                "Select the complete message body, including offscreen text."
            )
            copy_buttons.append(button)
        if copy_buttons:
            yield self._group_header("Copy", "copy")
            yield from copy_buttons

        chat_buttons: list[Button] = []
        if self._has_add_to_chat:
            chat_buttons.append(Button("Add to chat", id="console-selection-add-to-chat"))
        chat_buttons.append(Button("More Details", id="console-selection-more-details"))
        chat_buttons.append(
            Button("Ask in Side Chat", id="console-selection-ask-side-chat")
        )
        if chat_buttons:
            yield self._group_header("Chat", "chat")
            yield from chat_buttons

        note_buttons: list[Button] = []
        for label, button_id, help_text in (
            (
                "Create Note",
                "console-selection-create-note",
                "Save the complete selection and stay in Console.",
            ),
            (
                "Create+Go to Note",
                "console-selection-create-note-go",
                "Create a note from the selection and open it in Library > Notes.",
            ),
        ):
            button = Button(
                label, id=button_id, disabled=bool(self._note_disabled_reason)
            )
            button.tooltip = self._note_disabled_reason or help_text
            note_buttons.append(button)
        if note_buttons:
            yield self._group_header("Notes", "notes")
            yield from note_buttons

        if self._feedback_available:
            gated = not self._run_active
            request = Button(
                "Request changes",
                id="console-selection-request-changes",
                disabled=gated,
            )
            lgm = Button("LGTM", id="console-selection-lgm", disabled=gated)
            if gated:
                request.tooltip = _NO_RUN_HINT
                lgm.tooltip = _NO_RUN_HINT
            review_buttons = [
                request,
                lgm,
                # Comment is never run-gated: it routes the same way but stays
                # reachable without an active run (phase 3: routing only).
                Button("Comment", id="console-selection-comment"),
            ]
            yield self._group_header("Review", "review")
            yield from review_buttons
            if gated:
                yield Static(_NO_RUN_HINT, id="console-selection-feedback-hint")

    def on_mount(self) -> None:

        # Capture the pre-mount focus holder BEFORE focusing a menu button:
        # a drag that started from a focused transcript must return focus
        # there on dismissal, not be pulled into the composer (final review).
        try:
            self._previous_focus = self.screen.focused
        except Exception:  # noqa: BLE001 - capture is best-effort during odd teardown
            self._previous_focus = None
        # A capped menu may keep its size when the transcript grows, so
        # its own Resize event cannot report every change to owner bounds.
        self._layout_refresh_signal = self.screen.screen_layout_refresh_signal
        self._layout_refresh_signal.subscribe(self, self._on_screen_layout_refresh)
        self.absolute_offset = Offset(*self._anchor)
        # Only this widget knows its real extent (border + padding +
        # buttons); pull the anchor back inside the OWNING TRANSCRIPT's
        # visible box once layout has measured it, or a release near the
        # transcript's bottom edge anchors the lower buttons over the
        # composer below it (live spike 2026-08-16; pilot/OutOfBounds;
        # real terminal: unreachable and overlapping).
        self.call_after_refresh(self._clamp_within_owner)
        # Skip disabled buttons (run-gated feedback actions): focusing one
        # would drop focus entirely (disabled widgets are not focusable).
        buttons = [b for b in self.query(Button) if b.display and not b.disabled]
        if buttons:
            # scroll_visible=False: focusing must not scroll the screen to
            # the menu (it shifted the transcript out from under the
            # selection when the menu mounted).
            transcript_focus(self, buttons[0], scroll_visible=False)
        else:
            transcript_focus(self, self, scroll_visible=False)

    def on_resize(self, _event: Resize) -> None:
        """Re-clamp after late CSS measurement changes the menu's extent.

        Args:
            _event: Textual resize notification; only the settled extent matters.
        """
        self.call_after_refresh(self._clamp_within_owner)

    def _on_screen_layout_refresh(self, _screen: Screen) -> None:
        self._clamp_within_owner()

    def _clamp_within_owner(self) -> None:
        """Shift the anchor so the measured menu fits its clamp box.

        The clamp box is the OWNING TRANSCRIPT's visible region (the
        composer + status bar live below it, so the transcript box ends
        above the screen edge -- clamping to SCREEN bounds painted the menu
        over the composer on bottom-of-transcript releases, live spike
        2026-08-16). Ownerless menus (bare test harnesses) fall back to the
        screen bounds.

        Never cover the selection you just made (live spike 2026-08-16
        8:48): when the menu overflows the box bottom, pinning it to the
        box bottom lands it ON TOP of the selected row -- the reverse-video
        highlight strip (the evidence of the selection) hides behind the
        menu. If ``selection_top`` is known and the whole menu fits above
        the row, place it there instead -- preferring a one-row gap (bottom
        exactly at ``selection_top - 1``), then touching the row's top when
        the gap alone does not fit, and only then falling back to the
        bottom pin. The row top is clamped to the box so a stale sample
        can never place the menu outside the owner.
        Ordering with the shrink guard below is stable: the guard fires
        only when the menu is taller than the whole box -- in that case it
        can never fit above the selection either (``selection_top`` is at
        most the box bottom), so the measure -> shrink -> re-measure passes
        never fight this placement.
        """
        if self.parent is None or not self.is_attached:
            return
        region = self.region
        if not region:
            return
        owner = self._owner
        bounds: Region | None = None
        if owner is not None and owner.is_attached:
            owner_region = owner.region
            if owner_region:
                bounds = owner_region
        if bounds is None:
            screen_size = self.screen.size
            bounds = Region(0, 0, screen_size.width, screen_size.height)
        if bounds != self._clamp_bounds:
            self._clamp_bounds = bounds
            if self.has_class(_SHRUNK_CLASS):
                # Remeasure the full menu in the new space. Cache the bounds
                # first so the resulting layout does not undo a needed cap.
                self.remove_class(_SHRUNK_CLASS)
                for header in self.query(".console-selection-group"):
                    header.display = True
                self.styles.max_height = None
                self.call_after_refresh(self._clamp_within_owner)
                return
        # Shrink guard (clamp-fix review): a box shorter than even the
        # compact menu cannot contain it at ANY offset -- trade the
        # container border + hint line + section headers for more usable rows,
        # then re-measure in a fresh layout pass. If the actions still cannot
        # all fit, constrain the menu height and let it scroll.
        if region.height > bounds.height and not self.has_class(_SHRUNK_CLASS):
            self.add_class(_SHRUNK_CLASS)
            for header in self.query(".console-selection-group"):
                header.display = False
            self.call_after_refresh(self._clamp_within_owner)
            return
        if region.height > bounds.height:
            self.styles.max_height = bounds.height
            self.call_after_refresh(self._clamp_within_owner)
            return
        shift_x = max(0, region.right - bounds.right)
        shift_y = max(0, region.bottom - bounds.bottom)
        if not shift_x and not shift_y:
            return
        # Use the measured position so repeated callbacks before the next
        # layout cannot apply the same correction to the anchor twice.
        x = max(bounds.x, region.x - shift_x)
        y = max(bounds.y, region.y - shift_y)
        # Bottom overflow: hop entirely above the selected row when the
        # whole menu fits between the box top and the row top; the row (and
        # its highlight strip, which lives inside the row widget) stays
        # visible. Placement: exclusive bottom at ``selection_top - 1`` --
        # the menu's last occupied cell is one row clear of the row top
        # (Region.bottom is exclusive; the gap keeps the highlight strip
        # visually separated). Horizontal clamp unchanged.
        if shift_y and self._selection_top is not None:
            # Defensive bound (review follow-up): the row top is sampled
            # pre-mount; a stale or beyond-the-box sample must never pull
            # the menu outside the owner box -- clamp the effective row top
            # so the containment invariant holds unconditionally.
            selection_top = min(self._selection_top, bounds.bottom)
            above_y = selection_top - 1 - region.height
            if above_y < bounds.y:
                # No room for the one-row gap: abut the row (touching)
                # before giving up -- pinning to the box bottom instead
                # would land the menu ON the highlight this branch exists
                # to keep visible (reachable on boxes <= ~2x menu height).
                above_y = selection_top - region.height
            if above_y >= bounds.y:
                y = above_y
        self._anchor = (x, y)
        offset = Offset(*self._anchor)
        if self.absolute_offset != offset:
            self.absolute_offset = offset
            # absolute_offset is not reactive; update painting and hit tests.
            self.refresh(layout=True)

    @guard_transcript_action
    def on_key(self, event: Key) -> None:
        """Keyboard navigation: arrows and Tab/Shift+Tab cycle actions; Escape closes.

        Escape is handled here (not only via BINDINGS) because ancestor
        widgets -- ``ConsoleTranscript.on_key`` stops Escape for its
        clear-selection action during bubbling, before binding dispatch
        would consult this menu's BINDINGS. The focused widget's
        ``on_key`` runs first in the bubble chain (a menu button or the
        menu itself), so handling the key here is what actually fires in
        the real transcript context. Tab/Shift+Tab are trapped here so focus
        never leaks behind the open menu.
        """
        if event.key == "escape":
            event.stop()
            event.prevent_default()
            self.action_dismiss()
            return
        if event.key in ("up", "down", "tab", "shift+tab"):
            event.stop()
            event.prevent_default()
            # Skip disabled buttons (run-gated Request changes / LGTM):
            # focusing a disabled widget is a no-op that DROPS focus, which
            # would strand keyboard navigation.
            buttons = [b for b in self.query(Button) if b.display and not b.disabled]
            if not buttons:
                return
            focused = next((b for b in buttons if b.has_focus), buttons[0])
            index = buttons.index(focused)
            step = 1 if event.key in ("down", "tab") else -1
            transcript_focus(self, buttons[(index + step) % len(buttons)])

    def _post(self, message: Message) -> None:
        (self._owner if self._owner is not None else self).post_message(message)

    @on(Button.Pressed, "#console-selection-copy")
    @guard_transcript_action
    def _copy_selection(self, _event: Button.Pressed) -> None:
        self._post(self.CopySelection())

    @on(Button.Pressed, "#console-selection-copy-all")
    def _copy_all(self) -> None:
        self._post(
            self.CopyAll(
                self._source_session_id,
                self._response_message_id,
                self._source_message_ids,
            )
        )

    @on(Button.Pressed, "#console-selection-copy-all-messages")
    def _copy_all_messages(self) -> None:
        self._post(
            self.CopyAllMessages(
                self._source_session_id, None, self._source_message_ids
            )
        )

    @on(Button.Pressed, "#console-selection-full-message")
    def _select_full_message(self) -> None:
        self._post(
            self.SelectFullMessage(self._selection_row_id, self._source_session_id)
        )

    @on(Button.Pressed, "#console-selection-add-to-chat")
    @guard_transcript_action
    def _add_to_chat(self, _event: Button.Pressed) -> None:
        self._post(self.AddToChat())

    @on(Button.Pressed, "#console-selection-more-details")
    @guard_transcript_action
    def _more_details(self, _event: Button.Pressed) -> None:
        self._post(self.MoreDetails())

    @on(Button.Pressed, "#console-selection-ask-side-chat")
    @guard_transcript_action
    def _ask_side_chat(self, _event: Button.Pressed) -> None:
        self._post(self.AskInSideChat())

    @on(Button.Pressed, "#console-selection-create-note")
    @guard_transcript_action
    def _create_note(self, _event: Button.Pressed) -> None:
        self._post(
            self.CreateNote(
                row_id=self._selection_row_id, session_id=self._source_session_id
            )
        )

    @on(Button.Pressed, "#console-selection-create-note-go")
    @guard_transcript_action
    def _create_note_go(self, _event: Button.Pressed) -> None:
        self._post(
            self.CreateNote(
                row_id=self._selection_row_id,
                session_id=self._source_session_id,
                open_note=True,
            )
        )

    @on(Button.Pressed, "#console-selection-request-changes")
    @guard_transcript_action
    def _request_changes(self, _event: Button.Pressed) -> None:
        self._post(self.RequestChanges())

    @on(Button.Pressed, "#console-selection-lgm")
    @guard_transcript_action
    def _lgm(self, _event: Button.Pressed) -> None:
        self._post(self.Lgm())

    @on(Button.Pressed, "#console-selection-comment")
    @guard_transcript_action
    def _comment(self, _event: Button.Pressed) -> None:
        self._post(self.Comment())

    class Dismissed(Message):
        """Escape dismissal: the owning transcript clears the selection UI."""

    def action_dismiss(self) -> None:
        self.dismiss_menu()

    def dismiss_menu(self, *, restore_focus: bool = True) -> None:
        """Close the menu and clear the selection UI, as Escape does.

        Same keyword as the row menus' ``dismiss_menu``, so a caller can fold
        any focus-taking Console menu the same way.

        Args:
            restore_focus: False when focus has already moved on deliberately
                -- a typed letter took it to the draft (TASK-33622.3) -- so
                unmount must not pull it back to the pre-menu holder.
        """
        self._restore_focus_on_unmount = restore_focus
        self._post(self.Dismissed())
        self.remove()

    @guard_transcript_action
    def _on_click(self, event: Click) -> None:
        event.stop()  # clicks inside the menu must not clear anything
        # A click on the menu that did NOT land on one of its action
        # buttons (border/padding/label areas) is a popover dismissal:
        # clear the selection UI so the next click reaches the row.
        node = event.control
        while node is not None and node is not self:
            if isinstance(node, Button):
                return
            node = node.parent
        self._post(self.Dismissed())
        self.remove()

    def _on_unmount(self) -> None:
        if self._layout_refresh_signal is not None:
            self._layout_refresh_signal.unsubscribe(self)
            self._layout_refresh_signal = None
        # Best-effort registry prune (TASK-21119): dropping the entry keeps
        # the candidate set small, but correctness never depends on it --
        # ``selection_menus_on_screen`` re-checks attachment, and the weak
        # reference expires on its own if this hook is skipped in teardown.
        _LIVE_SELECTION_MENUS.discard(self)
        if self._restore_focus_on_unmount:
            self._restore_focus()

    def _restore_previous_focus(self) -> None:
        """Return focus to the widget that held it before the menu mounted.

        ``on_mount`` captured ``screen.focused`` before the menu grabbed
        focus; every dismissal path (escape, click-outside, add-to-chat
        cleanup) funnels through removal, so unmount is the single restore
        seam. The captured widget is restored when it is still mounted on
        the same screen -- a drag that started from a focused transcript
        must return focus there on Escape, not be pulled into the
        composer. Otherwise focus falls back to the console composer.
        Skips quietly when the fallback finds no composer (bare
        transcript/test harnesses) or when the screen is already gone
        during teardown (``self.screen`` raises NoScreen).
        """
        try:
            screen = self.screen
        except Exception:  # noqa: BLE001 - focus restore is best-effort during teardown
            return
        previous = self._previous_focus
        if previous is not None and previous is not self and previous.is_mounted:
            try:
                if previous.screen is screen:
                    transcript_focus(self, previous, scroll_visible=False)
                    return
            except Exception:  # noqa: BLE001, S110 - previous detached during teardown
                pass
        for composer in screen.query("#console-native-composer"):
            transcript_focus(self, composer, scroll_visible=False)
            return
