"""Retained owners for Library landing and Study handoff entry surfaces."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable

from tldw_chatbook.Utils.input_validation import escape_markup
from textual.app import ComposeResult
from textual.containers import Horizontal, Vertical
from textual.widgets import Button, Static

from tldw_chatbook.Library.library_shell_state import (
    LIBRARY_CANVAS_KIND_NOTES_CREATE,
    LIBRARY_ROW_BROWSE_SEARCH,
    LIBRARY_ROW_CREATE_NOTE,
    LIBRARY_ROW_INGEST_MEDIA,
)
from tldw_chatbook.Library.library_rail_state import LibraryLifecycle
from tldw_chatbook.UI.destination_recovery import (
    DestinationRecoveryState,
    load_failure_callout,
    sync_load_failure_callout,
)
from tldw_chatbook.Widgets.Library.library_canvas_sync import PostRecomposeCallback


@dataclass(frozen=True)
class LibraryLandingRecentItem:
    """Display data and stable dispatch identity for one landing recent row."""

    source_type: str
    record_id: str
    title: str
    source_label: str


@dataclass(frozen=True)
class LibraryLandingContinueAction:
    """Display copy and fixed route identity for the landing Continue action."""

    label: str
    row_id: str
    adjustment: str = ""


@dataclass(frozen=True)
class LibraryLandingAttentionAction:
    """Display copy and fixed recovery identity for one current issue."""

    message: str
    action_label: str
    action_kind: str


@dataclass(frozen=True)
class LibraryLandingCanvasState:
    """Complete display snapshot for the retained Library landing canvas."""

    purpose: str
    counts_line: str
    continue_action: LibraryLandingContinueAction | None = None
    attention_action: LibraryLandingAttentionAction | None = None
    # task-31632 (critique #5 P1): the source-snapshot failure, painted as
    # ONE recovery callout with its own Retry. While it is set the hub
    # withholds Continue -- it was the wall's only control and it led out
    # of Library -- and ``counts_line`` stays empty, because the callout
    # already carries what failed and why.
    load_failure: DestinationRecoveryState | None = None
    recent_items: tuple[LibraryLandingRecentItem, ...] = ()
    lifecycle: LibraryLifecycle = LibraryLifecycle.EXPANDED
    lifecycle_status: str = ""
    show_retry: bool = False
    show_explore: bool = False
    # task-32072: the Get started steps are live controls that unlock in
    # sequence, so the canvas needs the two facts that gate them.
    has_any_content: bool = False
    #: Whether a search result is actually STAGEABLE -- the same condition
    #: `_stage_library_rag_result_in_console` enforces (review of PR #2531):
    #: results alone unlocked the step, and pressing it then answered with the
    #: staging refusal instead of Console, because nothing was selected.
    search_result_selected: bool = False


@dataclass(frozen=True)
class LibraryStudyHandoffCanvasState:
    """Complete display snapshot for one retained Study handoff canvas."""

    header: str
    purpose: str
    context: str
    owner: str
    recovery: str
    blocked: bool
    button_label: str
    button_id: str
    action_label: str


class _RetainedSyncCallback(PostRecomposeCallback):
    """Complete a targeted in-place sync through the mixin's single slot."""

    def _complete_targeted_sync(self) -> None:
        callback: Callable[[], None] | None = self._post_recompose_callback
        self._post_recompose_callback = None
        if callback is not None:
            callback()


class LibraryLandingCanvas(_RetainedSyncCallback, Vertical):
    """Retain the landing actions while counts and recent rows change."""

    def __init__(self, state: LibraryLandingCanvasState, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self.state = state
        self._deferred_sync_guard: Callable[[], bool] | None = None
        self._deferred_sync_serial = 0
        self.add_class("w-fill")
        self.styles.min_width = 0

    def set_deferred_sync_guard(self, guard: Callable[[], bool] | None) -> None:
        """Set the route/generation predicate for the next deferred row sync."""
        self._deferred_sync_guard = guard

    def _deferred_sync_is_current(self, serial: int) -> bool:
        """Return whether deferred work still owns this attached canvas."""
        return (
            serial == self._deferred_sync_serial
            and self.is_attached
            and not getattr(self, "_pruning", False)
            and (self._deferred_sync_guard is None or self._deferred_sync_guard())
        )

    def _discard_stale_deferred_sync(self, serial: int) -> None:
        """Clear only the callback owned by the latest now-stale sync."""
        if serial == self._deferred_sync_serial:
            self.queue_after_recompose(None)

    @staticmethod
    def _action_button(
        label: str,
        tooltip: str,
        row_id: str,
        target_id: str,
        button_id: str,
    ) -> Button:
        action = Button(
            label,
            id=button_id,
            classes="library-hub-action console-action-subdued",
            compact=True,
            tooltip=tooltip,
        )
        action.row_id = row_id
        action.target_kind = "canvas"
        action.target_id = target_id
        return action

    @staticmethod
    def _recent_button(item: LibraryLandingRecentItem) -> Button:
        recent = Button(
            f"{item.source_label} · {escape_markup(item.title)}",
            id=f"library-hub-recent-{item.source_type}",
            classes="library-hub-recent console-action-subdued",
            compact=True,
            tooltip=f"Open {item.source_label.lower()}: {item.title}",
        )
        recent.source_type = item.source_type
        recent.record_id = item.record_id
        # task-32461 fix round 1: carried so a refused open can name what was
        # pressed, beside the (source_type, record_id) pair it already routes on.
        recent.record_title = item.title
        return recent

    @staticmethod
    def _continue_button(action: LibraryLandingContinueAction) -> Button:
        button = Button(
            escape_markup(action.label),
            id="library-hub-continue",
            classes="library-hub-continue console-action-primary",
            compact=True,
            tooltip="Resume this Library view.",
        )
        button.row_id = action.row_id
        return button

    @staticmethod
    def _attention_button(action: LibraryLandingAttentionAction) -> Button:
        button = Button(
            escape_markup(action.action_label),
            id="library-hub-attention-action",
            classes="library-hub-attention-action console-action-subdued",
            compact=True,
            tooltip=f"{action.action_label}: {action.message}",
        )
        button.action_kind = action.action_kind
        return button

    @staticmethod
    def _continue_action(
        state: LibraryLandingCanvasState,
    ) -> LibraryLandingContinueAction | None:
        """Return the Continue to offer, or ``None`` while sources failed.

        task-31632 AC#3: Continue was the service wall's ONLY control and it
        led away from Library. A load failure owns the canvas's recovery --
        one callout, one Retry -- so this is the single place the rule lives,
        shared by compose, the widget-set key, and the in-place sync.
        """
        if state.load_failure is not None:
            return None
        return state.continue_action

    @staticmethod
    def _is_get_started(state: LibraryLandingCanvasState) -> bool:
        return state.lifecycle in (
            LibraryLifecycle.UNKNOWN,
            LibraryLifecycle.STARTER,
        )

    @classmethod
    def _widget_set_key(cls, state: LibraryLandingCanvasState) -> tuple[bool, ...]:
        return (
            cls._is_get_started(state),
            state.show_retry,
            state.show_explore,
            cls._continue_action(state) is not None,
            state.attention_action is not None,
            state.load_failure is not None,
            bool(state.recent_items),
        )

    @staticmethod
    def _status(value: str, widget_id: str) -> Static:
        status = Static(value, id=widget_id, classes="library-hub-meta", markup=False)
        status.display = bool(value)
        return status

    @staticmethod
    def _failure_callout(failure: DestinationRecoveryState) -> ComposeResult:
        """Compose the one load-failure callout, shared by both landing modes.

        Qodo PR G finding 5: a source-snapshot failure is valid regardless
        of lifecycle, so Get-started mode composes this too -- ABOVE the
        starter content, which stays. This is the same callout the returning
        (non-Get-started) landing has always painted; only the caller site
        differs per mode.

        PR M carry I1: the widget itself is the shared
        ``load_failure_callout`` -- the browse row and the Media canvas
        paint the same one, from the same builder.
        """
        yield load_failure_callout(
            failure,
            id="library-hub-load-failure",
            copy_id="library-hub-load-failure-copy",
            retry_id="library-source-retry",
        )

    def compose(self) -> ComposeResult:
        get_started = self._is_get_started(self.state)
        failure = self.state.load_failure
        if get_started and failure is not None:
            yield from self._failure_callout(failure)
        if get_started:
            yield Static(
                "Get started",
                id="library-hub-heading",
                classes="destination-section",
                markup=False,
            )
        yield Static(
            self.state.purpose,
            id="library-canvas-landing",
            classes="destination-purpose",
            markup=False,
        )
        yield self._status(
            self.state.lifecycle_status,
            "library-hub-lifecycle-status",
        )
        if get_started:
            yield from self._compose_get_started_steps()
            with Horizontal(id="library-hub-actions", classes="ds-toolbar"):
                yield self._action_button(
                    "Import…",
                    "Add files, links, and transcripts to your Library.",
                    LIBRARY_ROW_INGEST_MEDIA,
                    "ingest-media",
                    "library-hub-action-import",
                )
                yield self._action_button(
                    "New note",
                    "Create a new note.",
                    LIBRARY_ROW_CREATE_NOTE,
                    LIBRARY_CANVAS_KIND_NOTES_CREATE,
                    "library-hub-action-new-note",
                )
                if self.state.show_explore:
                    yield Button("Explore all tools", id="library-hub-explore-all")
            if self.state.show_retry:
                yield Button("Retry source check", id="library-hub-retry-evidence")
            return
        if failure is not None:
            # The same ``.ds-recovery-callout`` grammar as the "Needs
            # attention" row below, tinted by severity: ``.is-blocked`` is
            # the repo-wide error tint, so a timeout the next attempt may
            # beat never paints like a hard failure.
            yield from self._failure_callout(failure)
        continue_action = self._continue_action(self.state)
        workbench = Vertical(id="library-hub-workbench")
        workbench.add_class("h-auto")
        with workbench:
            primary_col = Vertical(id="library-hub-col-primary")
            primary_col.add_class("h-auto")
            with primary_col:
                if continue_action is not None:
                    yield Static(
                        "Continue",
                        id="library-hub-continue-heading",
                        classes="destination-section",
                        markup=False,
                    )
                    yield self._continue_button(continue_action)
                    adjustment = self._status(
                        continue_action.adjustment,
                        "library-hub-continue-adjustment",
                    )
                    yield adjustment
                if self.state.attention_action is not None:
                    yield Static(
                        "Needs attention",
                        id="library-hub-attention-heading",
                        classes="destination-section",
                        markup=False,
                    )
                    with Horizontal(
                        id="library-hub-attention",
                        classes="ds-recovery-callout",
                    ):
                        yield Static(
                            self.state.attention_action.message,
                            id="library-hub-attention-copy",
                            markup=False,
                        )
                        yield self._attention_button(self.state.attention_action)
                if self.state.recent_items:
                    yield Static(
                        "From your Library",
                        id="library-hub-from-library-heading",
                        classes="destination-section",
                        markup=False,
                    )
                    recents = Vertical(id="library-hub-recents")
                    recents.add_class("h-auto")
                    with recents:
                        for item in self.state.recent_items:
                            yield self._recent_button(item)
            secondary_col = Vertical(id="library-hub-col-secondary")
            secondary_col.add_class("h-auto")
            with secondary_col:
                yield Static(
                    self.state.counts_line,
                    id="library-hub-counts",
                    classes="library-hub-meta",
                    markup=False,
                )
                yield Static(
                    "Quick actions",
                    id="library-hub-quick-actions-heading",
                    classes="destination-section",
                    markup=False,
                )
                with Horizontal(id="library-hub-actions", classes="ds-toolbar"):
                    yield self._action_button(
                        "Import…",
                        "Add files, links, and transcripts to your Library.",
                        LIBRARY_ROW_INGEST_MEDIA,
                        "ingest-media",
                        "library-hub-action-import",
                    )
                    yield self._action_button(
                        "New note",
                        "Create a new note.",
                        LIBRARY_ROW_CREATE_NOTE,
                        LIBRARY_CANVAS_KIND_NOTES_CREATE,
                        "library-hub-action-new-note",
                    )
                    yield self._action_button(
                        "Search",
                        "Search everything in the Library.",
                        LIBRARY_ROW_BROWSE_SEARCH,
                        "search",
                        "library-hub-action-search",
                    )
                    if self.state.show_explore:
                        yield Button("Explore all tools", id="library-hub-explore-all")
        if self.state.show_retry:
            yield Button("Retry source check", id="library-hub-retry-evidence")

    def _sync_responsive_classes(self) -> None:
        """Apply wide 2-column workbench (LIB-28) and narrow step-wrap (LIB-22) classes."""
        parent = getattr(self, "parent", None)
        parent_width = getattr(getattr(parent, "content_size", None), "width", 0) or 0
        width = max(self.content_size.width, parent_width)
        if width <= 0:
            width = getattr(getattr(self.screen, "size", None), "width", 0) or 0
        if width <= 0:
            return
        self.set_class(
            width >= 100 and not self._is_get_started(self.state),
            "library-is-wide",
        )
        for strip in self.query("#library-hub-steps"):
            strip.set_class(width < 52, "library-is-narrow")

    def on_mount(self) -> None:
        self._sync_responsive_classes()

    def on_resize(self) -> None:
        """Adapt Starter steps wrap at narrow widths (LIB-22) and 2-col layout at ultrawide (LIB-28)."""
        self._sync_responsive_classes()

    #: task-32072: "1 Add · 2 Find · 3 Use" named three steps and gave a
    #: control for only the first, so a first-timer had no path from "I
    #: imported something" to "find it" and "use it in Console". Each step is
    #: a control now, and each one that is not usable yet says why and what
    #: to do first -- the same line, never colour alone.
    _GET_STARTED_STEPS = (
        ("import", "Import a file", "Add files, links, and transcripts."),
        ("find", "Find it", "Search everything you have added."),
        ("use", "Use it in Console", "Send a search result to Console as evidence."),
    )

    def _get_started_step_block(self, step: str) -> str:
        """Return why a step cannot run yet, and the step that unlocks it."""
        if step == "find" and not self.state.has_any_content:
            return "Find it needs something to search — Import a file first."
        if step == "use" and not self.state.search_result_selected:
            if not self.state.has_any_content:
                return "Use it in Console needs a search result — Import a file first."
            return "Use it in Console needs a search result — run Find it and pick one."
        return ""

    def _compose_get_started_steps(self) -> ComposeResult:
        """Compose the three sequenced Get started controls and one reason."""
        strip = Horizontal(id="library-hub-steps", classes="ds-toolbar")
        strip.add_class("h-auto")
        blocks: list[str] = []
        with strip:
            for step, label, tooltip in self._GET_STARTED_STEPS:
                block = self._get_started_step_block(step)
                if block:
                    blocks.append(block)
                button = Button(
                    label,
                    id=f"library-hub-step-{step}",
                    classes="library-hub-action console-action-subdued",
                    compact=True,
                    tooltip=block or tooltip,
                )
                # TASK-716: a disabled Button never emits Pressed, so the
                # explanation would be unreachable. Keep it pressable and let
                # the handler say the same thing the hint below says.
                button.set_class(bool(block), "library-source-action-blocked")
                yield button
        yield Static(
            blocks[0] if blocks else "",
            id="library-hub-steps-hint",
            classes="library-hub-meta",
            markup=False,
        )

    def _sync_load_failure(self, failure: DestinationRecoveryState) -> None:
        """Patch the one load-failure callout's copy and tint in place."""
        sync_load_failure_callout(self.query_one("#library-hub-load-failure"), failure)

    def sync_state(self, state: LibraryLandingCanvasState) -> None:
        """Patch stable fields or defer through an owned recomposition."""
        previous_key = self._widget_set_key(self.state)
        self.state = state
        self._deferred_sync_serial += 1
        self._sync_responsive_classes()
        # Pending and active recomposition own both children and publication.
        if (
            self._recompose_required
            or self.lock.is_locked
            or self._widget_set_key(state) != previous_key
        ):
            self.refresh(recompose=True)
            return
        purpose = self.query_one("#library-canvas-landing", Static)
        purpose.update(state.purpose)
        lifecycle_status = self.query_one("#library-hub-lifecycle-status", Static)
        lifecycle_status.update(state.lifecycle_status)
        lifecycle_status.display = bool(state.lifecycle_status)
        if state.load_failure is not None:
            self._sync_load_failure(state.load_failure)
        if self._is_get_started(state):
            blocks: list[str] = []
            for step, _label, tooltip in self._GET_STARTED_STEPS:
                block = self._get_started_step_block(step)
                if block:
                    blocks.append(block)
                button = self.query_one(f"#library-hub-step-{step}", Button)
                button.set_class(bool(block), "library-source-action-blocked")
                button.tooltip = block or tooltip
            self.query_one("#library-hub-steps-hint", Static).update(
                blocks[0] if blocks else ""
            )
            self._complete_targeted_sync()
            return
        self.query_one("#library-hub-counts", Static).update(state.counts_line)
        continue_action = self._continue_action(state)
        if continue_action is not None:
            continue_button = self.query_one("#library-hub-continue", Button)
            continue_button.label = escape_markup(continue_action.label)
            continue_button.row_id = continue_action.row_id
            adjustment = self.query_one("#library-hub-continue-adjustment", Static)
            adjustment.update(continue_action.adjustment)
            adjustment.display = bool(continue_action.adjustment)
        if state.attention_action is not None:
            attention_copy = self.query_one("#library-hub-attention-copy", Static)
            attention_copy.update(state.attention_action.message)
            attention_button = self.query_one("#library-hub-attention-action", Button)
            attention_button.label = escape_markup(state.attention_action.action_label)
            attention_button.tooltip = (
                f"{state.attention_action.action_label}: "
                f"{state.attention_action.message}"
            )
            attention_button.action_kind = state.attention_action.action_kind
        if state.recent_items:
            self.call_later(self._replace_recent_rows, self._deferred_sync_serial)
            return
        self._complete_targeted_sync()

    async def _replace_recent_rows(self, serial: int | None = None) -> None:
        """Converge queued replacements on the latest state after each await."""
        serial = self._deferred_sync_serial if serial is None else serial
        if not self._deferred_sync_is_current(serial):
            self._discard_stale_deferred_sync(serial)
            return
        recents_matches = list(self.query("#library-hub-recents"))
        if not self.is_mounted or len(recents_matches) != 1:
            self._discard_stale_deferred_sync(serial)
            return
        recents = recents_matches[0]
        if not isinstance(recents, Vertical):
            self._discard_stale_deferred_sync(serial)
            return
        if not self._deferred_sync_is_current(serial):
            self._discard_stale_deferred_sync(serial)
            return
        await recents.remove_children()
        if not self._deferred_sync_is_current(serial):
            self._discard_stale_deferred_sync(serial)
            return
        recent_items = self.state.recent_items
        if recent_items:
            await recents.mount(*(self._recent_button(item) for item in recent_items))
        if not self._deferred_sync_is_current(serial):
            self._discard_stale_deferred_sync(serial)
            return
        if recent_items != self.state.recent_items:
            self.call_later(self._replace_recent_rows, serial)
            return
        self._complete_targeted_sync()


class LibraryStudyHandoffCanvas(_RetainedSyncCallback, Vertical):
    """Retain a Study handoff action while source readiness changes."""

    def __init__(self, state: LibraryStudyHandoffCanvasState, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self.state = state
        self.add_class("w-fill")
        self.styles.min_width = 0

    def compose(self) -> ComposeResult:
        yield Static(
            self.state.header,
            id="library-active-mode-title",
            classes="destination-section",
        )
        yield Static(self.state.purpose, id="library-study-handoff-purpose")
        context = Static(self.state.context, id="library-study-handoff-context")
        context.display = bool(self.state.context)
        yield context
        yield Static(self.state.owner, id="library-study-handoff-owner")
        recovery = Static(self.state.recovery, id="library-study-handoff-recovery")
        recovery.set_class(bool(self.state.recovery), "ds-info-callout")
        yield recovery
        toolbar = Horizontal(id="library-study-handoff-actions", classes="ds-toolbar")
        toolbar.add_class("h-auto")
        with toolbar:
            yield Button(
                "‹ Back",
                id="library-study-handoff-back",
                classes="library-canvas-action",
                compact=True,
                tooltip="Return to Library landing.",
            )
            yield Button(
                self.state.button_label,
                id=self.state.button_id,
                classes="library-canvas-action console-action-primary",
                compact=True,
                tooltip=(
                    f"Open {self.state.action_label} with the current Library "
                    "source snapshot, or globally when none is available."
                ),
            )

    def on_button_pressed(self, event: Button.Pressed) -> None:
        """Handle the visible Back button on Study staging canvases (LIB-23)."""
        if event.button.id == "library-study-handoff-back":
            event.stop()
            action = getattr(self.screen, "action_library_handoff_back", None)
            if callable(action):
                self.screen.run_worker(action(), exclusive=False)

    def sync_state(self, state: LibraryStudyHandoffCanvasState) -> None:
        """Patch handoff copy and callout styling without replacing the action."""
        self.state = state
        self.query_one("#library-active-mode-title", Static).update(state.header)
        self.query_one("#library-study-handoff-purpose", Static).update(state.purpose)
        context = self.query_one("#library-study-handoff-context", Static)
        context.update(state.context)
        context.display = bool(state.context)
        self.query_one("#library-study-handoff-owner", Static).update(state.owner)
        recovery = self.query_one("#library-study-handoff-recovery", Static)
        recovery.update(state.recovery)
        recovery.set_class(bool(state.recovery), "ds-info-callout")
        recovery.remove_class("is-blocked")
        self._complete_targeted_sync()
