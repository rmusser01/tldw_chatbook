"""Visible Console prompt-queue presentation and draft dispatch authority.

The registry and coordinator in :mod:`tldw_chatbook.Chat` own queue state and
draining.  This module owns the UI boundary: content-free presentation,
optimistic queue admission, and synchronous transfer into app-owned runtime
custody before the accepted composer revision is committed.

``ConsolePromptQueueUIController`` deliberately owns no DOM.  Its dependencies
are named, late-bound callables supplied by ``wiring.py`` so tests and runtime
session switches are observed at call time rather than frozen at construction.
"""

from __future__ import annotations

import asyncio
import contextlib
from collections.abc import Awaitable, Callable
from contextlib import AbstractContextManager
from dataclasses import dataclass, field, replace
from enum import Enum
from typing import Any, TYPE_CHECKING

from loguru import logger
from rich.cells import cell_len
from textual.app import ComposeResult
from textual.containers import Horizontal
from textual.css.query import NoMatches
from textual.message import Message
from textual.widget import Widget
from textual.widgets import Button, Static

from tldw_chatbook.Chat.console_chat_models import (
    ConsoleControllerActivity,
    ConsoleMessageRole,
)
from tldw_chatbook.Chat.console_display_state import (
    CONSOLE_BLOCKER_PROVIDER_SETUP,
    QUEUE_REASON_FULL,
    QUEUE_REASON_PREPARING,
    QUEUE_REASON_RECEIVED_PREPARING,
    QUEUE_REASON_RUN_HOLD,
    SEND_LABEL_SENDING,
    ConsoleBlockedReason,
    console_blocked_reason,
)
from tldw_chatbook.Chat.message_metadata import is_user_turn
from tldw_chatbook.Chat.console_prompt_queue import (
    MAX_CONSOLE_QUEUE_ENTRIES,
    NAMED_QUEUE_REQUIRES_ACTIVE_QUEUE,
    PromptQueueEntryPhase,
    PromptQueueMode,
    PromptQueueMutationResult,
    PromptQueuePauseReason,
    PromptQueueSnapshot,
    QueueMutationStatus,
    make_prompt_preview,
)
from tldw_chatbook.Utils.character_display_text import sanitize_character_display_label
from tldw_chatbook.Utils.input_validation import escape_markup

if TYPE_CHECKING:  # pragma: no cover - typing only
    from tldw_chatbook.Chat.console_turn_context import ConsoleTurnConfigurationSnapshot
    from tldw_chatbook.Widgets.Console.console_composer_bar import ConsoleDraftStash


def commit_queued_draft_transaction(
    session_id: str,
    stash: "ConsoleDraftStash | None",
    *,
    composer: Any,
    visible_session_id: str | None,
    undo_histories: dict[str, Any],
    store: Any,
    sync_command_popup: Callable[[], None],
    notify: Callable[[str], None] | None = None,
    _captured_inputs: Any = None,
) -> None:
    """Clear only the admitted draft while keeping unsent text out of history.

    TASK-33620.15.2: the sent-draft commit takes it out, so a hidden chat
    keeps what was typed after it, and a draft that cannot leave is
    announced as queued instead of left there silently.
    """
    from .sent_draft import take_out_sent_draft

    undo_histories.pop(session_id, None)
    take_out_sent_draft(
        session_id,
        stash,
        composer=composer,
        visible_session_id=visible_session_id,
        store=store,
        undo_histories=undo_histories,
        notify=notify or (lambda _text: None),
        verb="queued",
        captured_inputs=_captured_inputs,
    )
    if visible_session_id == session_id and composer is not None:
        sync_command_popup()


#: Assistant-message statuses each typed queue retry action can re-run.
_RECOVERY_TURN_STATUSES: dict[str, frozenset[str]] = {
    "retry-failed": frozenset({"failed"}),
    "retry-stopped": frozenset({"stopped", "interrupted"}),
}
#: Cells of the failed turn's prompt the one-row shelf names it by.
RECOVERY_TURN_PREVIEW_CELLS = 32


@dataclass(frozen=True, slots=True)
class ConsoleQueueRecoveryTurn:
    """The exact paused-queue turn a typed retry action re-runs."""

    message_id: str
    preview: str = field(repr=False)


class ConsolePromptDispatchStatus(str, Enum):
    """Typed outcome returned to every visible/programmatic send caller."""

    SENT = "sent"
    QUEUED = "queued"
    REFUSED = "refused"
    #: Parked behind a hook review that a worker now owns: neither sent nor
    #: refused yet, and still cancellable (TASK-33621.28).
    AWAITING_REVIEW = "awaiting_review"


@dataclass(frozen=True, slots=True)
class ConsolePromptDispatchResult:
    """Content-free result of one draft dispatch attempt."""

    status: ConsolePromptDispatchStatus
    session_id: str = ""
    detail: str = ""

    @property
    def accepted(self) -> bool:
        """Return whether the caller may truthfully say the draft was accepted."""

        return self.status in (
            ConsolePromptDispatchStatus.SENT,
            ConsolePromptDispatchStatus.QUEUED,
        )


@dataclass(frozen=True, slots=True)
class ConsolePromptQueuePresentation:
    """Immutable projection consumed by queue widgets.

    It never carries a full prompt body: ``next_preview`` and a failed turn's
    name inside ``state_label`` are bounded one-line ``make_prompt_preview``
    renderings only.
    """

    revision: int
    count: int
    send_label: str
    send_enabled: bool
    send_tooltip: str
    shelf_visible: bool
    state_label: str
    paused: bool
    next_preview: str
    pause_label: str
    primary_action: str
    pause_enabled: bool
    turn_recovery_id: str | None = field(default=None, repr=False)
    manage_enabled: bool = True
    #: The agent chosen for the unsent draft; "" is Main.
    next_agent: str = ""
    results_held: bool = False


#: TASK-33621.2: the widest unsent-turn summary that leaves whole Restore and
#: Discard buttons on an 80-column shelf (80 - 9 - 15, less a margin).
TURN_RECOVERY_SUMMARY_CELLS = 52


#: ADR-137: what the head of the queue waits for.
_WAIT_LABELS = {
    "fleet": "Waiting for a free agent",
    "runtime_child": "Waiting for a free agent",
    "primary": "Waiting for main-agent capacity",
}
#: An accepted request whose launch or transcript row is unsettled.
AGENT_REVIEW_LABELS = {
    "unsaved": "Agent request not saved",
    "unconfirmed": "Agent start not confirmed",
}
RESULTS_HELD_COPY = "Results ready; queued prompts have priority"
AGENT_NAME_CELLS = 20
#: Manage beside Keep draining, the shelf's widest pair, and a gap.
SHELF_BUTTON_CELLS = 28


def queue_state_label(snapshot: PromptQueueSnapshot, agent_review: str | None) -> str:
    """Name an agent-related hold, or return "" when there is none."""
    if agent_review is not None:
        return AGENT_REVIEW_LABELS[agent_review]
    head = snapshot.entries[0] if snapshot.entries else None
    if head is None or snapshot.mode is not PromptQueueMode.DRAINING:
        return ""
    return _WAIT_LABELS.get(head.wait_reason or "", "")


def turn_recovery_label(
    reason: str, *, budget: int = TURN_RECOVERY_SUMMARY_CELLS
) -> str:
    """Return the unsent-turn summary: the refusal reason, fitted to ``budget``.

    Args:
        reason: The controller's refusal copy, or "" when none was retained.
        budget: Cells the label may use on the shelf.

    Returns:
        ``Not sent: <reason>`` (ellipsized), or the generic label. A reason
        that already starts "Not sent" is not prefixed twice (TASK-33621.4).
    """
    text = " ".join(str(reason or "").split()).rstrip(".")
    for lead in ("Not sent:", "Not sent —"):
        if text.startswith(lead):
            text = text[len(lead) :].lstrip()
    if not text:
        return "Unsent turn needs attention"
    label = f"Not sent: {text}"
    return label if len(label) <= budget else label[: budget - 1].rstrip() + "…"


def derive_prompt_queue_presentation(
    snapshot: PromptQueueSnapshot,
    activity: ConsoleControllerActivity,
    *,
    composer_collapsed: bool = False,
    dispatch_recovery_blocked: bool = False,
    turn_recovery_id: str | None = None,
    turn_recovery_reason: str = "",
    failed_turn_preview: str | None = None,
    sending: bool = False,
    next_agent: str = "",
    results_held: bool = False,
    agent_review: str | None = None,
    refusal: str = "",
) -> ConsolePromptQueuePresentation:
    """Derive exact visible queue vocabulary from bounded previews only.

    No full prompt body is read here.

    Args:
        snapshot: Body-free queue snapshot for the session.
        activity: The session's controller activity; a live accepted turn or
            an occupied agent slot decides the Send/Queue/Preparing label.
        composer_collapsed: True hides the shelf whatever its state.
        dispatch_recovery_blocked: True when a response recovery blocks the
            queue; the shelf shows a disabled Resume. The recovery's own
            actions live only on the #console-dispatch-recovery card: the
            shelf never carries them (TASK-33625.5).
        turn_recovery_id: An unsent turn needing attention. It outranks every
            other state and keeps the shelf visible with no queued entries.
        turn_recovery_reason: Why that turn was refused; the shelf states it
            in place of the generic label (TASK-33621.2).
        failed_turn_preview: Bounded one-line preview of the prompt whose turn
            failed and paused the queue (the caller's ``make_prompt_preview``),
            or ``None`` when the newest assistant message on the active
            transcript is not failed (no turn failed, or the failed attempt
            is off-path, as after a failed regeneration). ``""`` is a failed
            turn whose preceding user prompt is missing or has no previewable
            text (only whitespace or control characters, or only
            attachments); the shelf then shows a bare "Turn failed" with
            Retry. A FAILED pause given ``None`` offers Resume, because a
            Retry there could only refuse (TASK-33621.19).
        sending: An Enter is acknowledged on screen but not yet admitted
            (TASK-33620.5): Send reads "Sending..." and refuses, and its
            reason is the queue's, never the empty-draft copy.
        next_agent: The named agent chosen for the unsent draft, or "". It
            keeps the shelf visible, so the choice is never out of sight.
        results_held: Agent results are ready and wait for this queue.
        agent_review: ``"unsaved"`` or ``"unconfirmed"`` while an accepted
            agent request holds the queue (ADR-137), even with no entries.
        refusal: Why the first prompt's agent could not start, or "".

    Returns:
        The immutable shelf/composer presentation: Send label and gate, shelf
        visibility, state label, next waiting preview, and primary action and
        its label.
    """

    count = snapshot.total_count
    queue_owned = activity.accepted_live_turn or count > 0
    # TASK-33620.4: a refusing state's tooltip is also the composer's reason
    # strip copy (its own queue slot, never the provider-setup one), so it
    # names the actual wait and fits the strip's 52-cell budget. Only a
    # prompt-chain turn is ever queue-accepted: regenerate / continue / an
    # agent wake occupy the slot with no chain, so no queue opens behind them.
    if sending and not activity.occupies_slot and not queue_owned:
        send_label = SEND_LABEL_SENDING
        send_enabled = False
        send_tooltip = QUEUE_REASON_PREPARING
    elif activity.occupies_slot and not queue_owned:
        send_label = "Preparing..."
        send_enabled = False
        send_tooltip = (
            QUEUE_REASON_PREPARING
            if activity.preparing_before_acceptance
            else QUEUE_REASON_RUN_HOLD
        )
    elif queue_owned and count >= MAX_CONSOLE_QUEUE_ENTRIES:
        send_label = "Queue full"
        send_enabled = False
        send_tooltip = QUEUE_REASON_FULL
    elif queue_owned:
        send_label = "Queue"
        send_enabled = True
        send_tooltip = (
            "Queue this draft for the chosen agent."
            if next_agent
            else "Queue this draft after the current turn."
        )
    else:
        send_label = "Send"
        send_enabled = not next_agent
        send_tooltip = (
            "Agents take prompts only during a reply; use Main"
            if next_agent
            else "Send the active Console session draft."
        )

    if snapshot.mode is PromptQueueMode.PAUSED:
        if (
            snapshot.pause_reason is PromptQueuePauseReason.FAILED
            and failed_turn_preview is not None
        ):
            state_label = (
                f'Turn failed: "{failed_turn_preview}"'
                if failed_turn_preview
                else "Turn failed"
            )
            pause_label = "Retry"
            primary_action = "retry-failed"
        elif snapshot.pause_reason is PromptQueuePauseReason.STOPPED:
            state_label = "Turn stopped"
            pause_label = "Resume next"
            primary_action = "resume-next"
        elif snapshot.pause_reason is PromptQueuePauseReason.CONTEXT_CHANGED:
            state_label = "Context changed"
            pause_label = "Review"
            primary_action = "review"
        elif snapshot.pause_reason is PromptQueuePauseReason.DISPATCH_REFUSED:
            state_label = f"Start refused: {refusal}" if refusal else "Start refused"
            pause_label = "Try again"
            primary_action = "toggle-pause"
        elif snapshot.pause_reason is PromptQueuePauseReason.EMERGENCY_STOP:
            # TASK-33620.1.1: drains again by itself once the stop is cleared.
            state_label = "Emergency stop"
            pause_label = "Resume"
            primary_action = "toggle-pause"
        else:
            state_label = "Paused"
            pause_label = "Resume"
            primary_action = "toggle-pause"
    elif snapshot.mode is PromptQueueMode.PAUSE_AFTER_TURN:
        state_label = "Pausing"
        pause_label = "Keep draining"
        primary_action = "toggle-pause"
    elif any(
        entry.phase is PromptQueueEntryPhase.STARTING for entry in snapshot.entries
    ):
        state_label = "Starting..."
        pause_label = "Pause"
        primary_action = "toggle-pause"
    else:
        state_label = queue_state_label(snapshot, None) or "Draining"
        pause_label = "Pause"
        primary_action = "toggle-pause"

    next_preview = next(
        (
            entry.preview
            for entry in snapshot.entries
            if entry.phase is PromptQueueEntryPhase.WAITING
        ),
        "",
    )
    if turn_recovery_id is not None:
        # An empty queue drops the "Queue 0/10 · " prefix (sync_presentation).
        prefix = len(f"Queue {count}/{MAX_CONSOLE_QUEUE_ENTRIES} · ") if count else 0
        state_label = turn_recovery_label(
            turn_recovery_reason, budget=TURN_RECOVERY_SUMMARY_CELLS - prefix
        )
        pause_label = ""
        primary_action = "turn-recovery"
        pause_enabled = False
    elif dispatch_recovery_blocked:
        state_label = "Paused for response recovery"
        pause_label = "Resume"
        primary_action = "toggle-pause"
        pause_enabled = False
    elif agent_review is not None:
        state_label = queue_state_label(snapshot, agent_review)
        pause_label = "Resume"
        primary_action = "toggle-pause"
        pause_enabled = True
    elif next_agent and not count:
        state_label = (
            f"Next prompt goes to {next_agent}"
            if queue_owned
            else f"{next_agent} can't be queued during this reply"
            if activity.occupies_slot
            else f"{next_agent} takes prompts only during a reply"
        )
        pause_label = "Use Main"
        primary_action = "draft-agent"
        pause_enabled = True
    else:
        pause_enabled = count > 0
    return ConsolePromptQueuePresentation(
        revision=snapshot.revision,
        count=count,
        send_label=send_label,
        send_enabled=send_enabled,
        send_tooltip=send_tooltip,
        shelf_visible=bool(
            count > 0 or turn_recovery_id is not None or agent_review or next_agent
        )
        and not composer_collapsed,
        state_label=state_label,
        paused=snapshot.mode is PromptQueueMode.PAUSED,
        next_preview=next_preview,
        pause_label=pause_label,
        primary_action=primary_action,
        pause_enabled=pause_enabled,
        turn_recovery_id=turn_recovery_id,
        manage_enabled=count > 0 or agent_review is not None,
        next_agent=next_agent if primary_action != "draft-agent" else "",
        results_held=results_held and count > 0,
    )


class ConsolePromptQueueRegion(Widget):
    """Always-mounted one-row queue shelf directly above the composer."""

    # Every byte below is parsed at boot (ADR-097's boot CSS ratchet), so
    # nothing here restates what already holds (TASK-33621.19). The
    # #console-prompt-queue-row Horizontal has no rule: its own defaults
    # (1fr x 1fr, horizontal layout) fill this region, which max-height
    # clamps to one row. No min-height sits beside a fixed `height: 1`:
    # it could never take effect. The two Buttons keep Button's own
    # `width: auto` (label + line-pad): fixed widths clipped 'Manage' to
    # 'Mana' and 'Keep draining' to 'Keep' (TASK-33625.4). min-width 8
    # undoes Button's 16; Pause's 15 keeps its short labels one size.
    BUNDLED_CSS = """
    ConsolePromptQueueRegion {
        display: none;
        height: 1;
        max-height: 1;
        width: 100%;
        background: $panel;
        color: $text;
    }

    ConsolePromptQueueRegion.-visible {
        display: block;
    }

    #console-prompt-queue-summary {
        width: auto;
        min-width: 20;
        height: 1;
        color: $warning;
    }

    #console-prompt-queue-preview {
        width: 1fr;
        height: 1;
        color: $text-muted;
        text-overflow: ellipsis;
    }

    #console-prompt-queue-manage {
        min-width: 8;
        height: 1;
        padding: 0 1;
    }

    #console-prompt-queue-pause {
        min-width: 15;
        height: 1;
        padding: 0 1;
    }

    ConsolePromptQueueRegion.-narrow #console-prompt-queue-preview {
        display: none;
    }

    /* TASK-33621.19: a narrow shelf's summary (the named 'Turn failed: "..."'
       is its longest label) truncates instead of pushing Retry off-screen.
       TASK-33625.4: it also gives up its min-width 20. The shelf spans the
       Console shell (rails open or not), so this only binds in a terminal
       under 47 columns, where Manage + Keep draining (27 cells) now stay
       whole instead of painting 'Keep dra'. */
    ConsolePromptQueueRegion.-narrow #console-prompt-queue-summary {
        width: 1fr;
        min-width: 0;
        text-wrap: nowrap;
        text-overflow: ellipsis;
    }
    """

    class ManageRequested(Message):
        """Request the focused manager for this shelf's owning session."""

        def __init__(self, session_id: str, revision: int) -> None:
            super().__init__()
            self.session_id = session_id
            self.revision = revision

    class PauseRequested(Message):
        """Request the presentation's pause/resume action."""

        def __init__(self, session_id: str, revision: int) -> None:
            super().__init__()
            self.session_id = session_id
            self.revision = revision

    def __init__(
        self,
        *args: Any,
        on_manage_requested: Callable[[str, int], None] | None = None,
        on_primary_requested: Callable[[str, int, str], None] | None = None,
        **kwargs: Any,
    ) -> None:
        super().__init__(*args, **kwargs)
        self._session_id = ""
        self._presentation: ConsolePromptQueuePresentation | None = None
        self._last_render_key: tuple[Any, ...] | None = None
        self._summary_cells = 0
        self._on_manage_requested = on_manage_requested
        self._on_primary_requested = on_primary_requested

    def compose(self) -> ComposeResult:
        with Horizontal(id="console-prompt-queue-row"):
            yield Static("", id="console-prompt-queue-summary", markup=False)
            yield Static("", id="console-prompt-queue-preview", markup=False)
            yield Button("Manage", id="console-prompt-queue-manage")
            yield Button("Pause", id="console-prompt-queue-pause")

    def sync_presentation(
        self,
        session_id: str,
        presentation: ConsolePromptQueuePresentation,
    ) -> bool:
        """Apply a projection once; unchanged revision/presentation is a no-op."""

        key = (session_id, presentation)
        if key == self._last_render_key:
            return False
        self._last_render_key = key
        self._session_id = session_id
        self._presentation = presentation
        was_visible = self.has_class("-visible")
        self.set_class(presentation.shelf_visible, "-visible")
        try:
            summary = self.query_one("#console-prompt-queue-summary", Static)
            preview = self.query_one("#console-prompt-queue-preview", Static)
            manage = self.query_one("#console-prompt-queue-manage", Button)
            pause = self.query_one("#console-prompt-queue-pause", Button)
        except NoMatches:
            return True
        summary_text = (
            f"Queue {presentation.count}/{MAX_CONSOLE_QUEUE_ENTRIES} · "
            f"{presentation.state_label}"
            if presentation.count
            else presentation.state_label
        )
        if presentation.next_agent:
            summary_text = f"To {presentation.next_agent} · {summary_text}"
        self._summary_cells = cell_len(summary_text)
        self._sync_narrow()
        preview_text = (
            f" · {RESULTS_HELD_COPY}" if presentation.results_held else ""
        ) + (
            f' · Next: "{presentation.next_preview}"'
            if presentation.next_preview
            else ""
        )
        # TASK-33620.15.7: a send moves the revision and the Send-button
        # fields of this projection on every run, which the shelf does not
        # draw; only copy the shelf shows may request a whole-screen layout.
        copy_changed = was_visible != presentation.shelf_visible
        if summary.content != summary_text:
            summary.update(summary_text)
            copy_changed = True
        if preview.content != preview_text:
            preview.update(preview_text)
            copy_changed = True
        if presentation.primary_action == "turn-recovery":
            manage_label = "Restore"
            manage.disabled = False
            manage.tooltip = "Restore this unsent turn."
            pause_label = "Discard"
            pause.disabled = False
            pause.tooltip = "Discard this unsent turn."
        elif presentation.primary_action == "draft-agent":
            manage_label = "Change"
            manage.disabled = False
            manage.tooltip = "Choose another agent for this draft."
            pause_label = presentation.pause_label
            pause.disabled = False
            pause.tooltip = "Give this draft to Main instead."
        else:
            manage_label = "Manage"
            manage.disabled = not presentation.manage_enabled
            manage.tooltip = "Open the prompt queue manager."
            pause_label = presentation.pause_label
            pause.disabled = not presentation.pause_enabled
            pause.tooltip = f"{presentation.pause_label} this session's prompt queue."
        relabel_manage = manage.label != manage_label
        relabel_pause = pause.label != pause_label
        manage.label = manage_label
        pause.label = pause_label
        if copy_changed or relabel_manage or relabel_pause:
            self.refresh(layout=True)
        # A Button caches its box model per its OWN layout count, so a new
        # label keeps the old width unless the Button itself is re-laid
        # out: 'Pause' -> 'Keep draining' painted 'Keep' (TASK-33625.4).
        if relabel_manage:
            manage.refresh(layout=True)
        if relabel_pause:
            pause.refresh(layout=True)
        return True

    def on_resize(self) -> None:
        """Drop the optional preview before actions can collide."""

        self._sync_narrow()

    def _sync_narrow(self) -> None:
        """A summary too long to fit beside the buttons is cut, not they."""
        limit = max(92, self._summary_cells + SHELF_BUTTON_CELLS)
        self.set_class(self.size.width < limit, "-narrow")

    def on_button_pressed(self, event: Button.Pressed) -> None:
        presentation = self._presentation
        if presentation is None:
            return
        if event.button.id == "console-prompt-queue-manage":
            event.stop()
            if (
                presentation.primary_action == "turn-recovery"
                and presentation.turn_recovery_id is not None
                and self._on_primary_requested is not None
            ):
                self._on_primary_requested(
                    self._session_id,
                    presentation.revision,
                    f"turn-recovery:restore:{presentation.turn_recovery_id}",
                )
            elif (
                presentation.primary_action == "draft-agent"
                and self._on_primary_requested is not None
            ):
                self._on_primary_requested(
                    self._session_id, presentation.revision, "draft-agent:change"
                )
            elif self._on_manage_requested is not None:
                self._on_manage_requested(self._session_id, presentation.revision)
            else:
                self.post_message(
                    self.ManageRequested(self._session_id, presentation.revision)
                )
        elif event.button.id == "console-prompt-queue-pause":
            event.stop()
            if (
                presentation.primary_action == "turn-recovery"
                and presentation.turn_recovery_id is not None
                and self._on_primary_requested is not None
            ):
                self._on_primary_requested(
                    self._session_id,
                    presentation.revision,
                    f"turn-recovery:discard:{presentation.turn_recovery_id}",
                )
            elif (
                presentation.primary_action == "draft-agent"
                and self._on_primary_requested is not None
            ):
                self._on_primary_requested(
                    self._session_id, presentation.revision, "draft-agent:main"
                )
            elif presentation.primary_action == "review":
                if self._on_manage_requested is not None:
                    self._on_manage_requested(self._session_id, presentation.revision)
                else:
                    self.post_message(
                        self.ManageRequested(self._session_id, presentation.revision)
                    )
            elif self._on_primary_requested is not None:
                self._on_primary_requested(
                    self._session_id,
                    presentation.revision,
                    presentation.primary_action,
                )
            else:
                self.post_message(
                    self.PauseRequested(self._session_id, presentation.revision)
                )


def _named_if_left(store: Any, session_id: str, text: str) -> str:
    """Name the chat a warning is about when it is not open (TASK-49402)."""
    if store.active_session_id == session_id:
        return text
    title = next((row.title for row in store.sessions() if row.id == session_id), "")
    title = escape_markup(sanitize_character_display_label(title, max_characters=500))
    return f"{title}: {text}" if title else text


class ConsolePromptQueueUIController:
    """Join queue admission and normal chain launch behind one dispatcher."""

    def __init__(
        self,
        *,
        chat_controller_accessor: Callable[[], Any],
        capture_configuration: Callable[[str], "ConsoleTurnConfigurationSnapshot"],
        ensure_active_session: Callable[[], None],
        blocked_reason_accessor: Callable[[], str | ConsoleBlockedReason],
        setup_blocked_reason_accessor: Callable[[], str],
        append_system_message: Callable[[str], Awaitable[None]],
        notify: Callable[[str, str], None],
        focus_composer: Callable[[], None],
        note_follow_intent: Callable[[], None],
        launch_chain: Callable[[str, str], str],
        commit_captured_draft: Callable[[str, "ConsoleDraftStash | None"], None],
        commit_queued_draft: Callable[[str, "ConsoleDraftStash | None"], None],
        turn_recovery_ids: Callable[[str], tuple[str, ...]],
        restore_turn_recovery: Callable[[str], Any],
        discard_turn_recovery: Callable[[str], bool],
        load_recovered_turn: Callable[[str], None],
        edit_refusal: Callable[[str], str],
        sync_ui: Callable[[], Awaitable[None]],
        guardian_checker_getter: Callable[[], Any] | None = None,
        append_captured_system_message: Callable[[str, str], Awaitable[None]] | None = None,
        turn_recovery_reason: Callable[[str], str] = lambda _session_id: "",
        choose_draft_agent: Callable[[str], Awaitable[None]] | None = None,
        sending_accessor: Callable[[str], bool] | None = None,
        precapture: (
            Callable[[str], Awaitable[Callable[[], AbstractContextManager[None]]]]
            | None
        ) = None,
        capture_configuration_async: Callable[
            [str, Any], Awaitable["ConsoleTurnConfigurationSnapshot"]
        ]
        | None = None,
        launch_chain_async: Callable[
            [str, str, "ConsoleDraftStash | None", Any], Awaitable[str]
        ]
        | None = None,
    ) -> None:
        """Wire the dispatcher to its owners.

        Args:
            blocked_reason_accessor: The send gate, coded with the blocker
                it stopped on (``ChatScreen._console_send_gate``); a plain
                sentence is uncoded.
            precapture: TASK-33620.15. Reads a send's service-owned turn
                authority off the UI pump and returns the context in which
                ``capture_configuration``/``launch_chain`` use it. ``None``
                captures everything inline, as before.
        """
        self._precapture = precapture
        self._chat_controller_accessor = chat_controller_accessor
        self._capture_configuration = capture_configuration
        self._capture_configuration_async = capture_configuration_async
        self._async_capture_sync_source = capture_configuration
        self._ensure_active_session = ensure_active_session
        self._blocked_reason_accessor = blocked_reason_accessor
        self._setup_blocked_reason_accessor = setup_blocked_reason_accessor
        self._append_system_message = append_system_message
        self._notify = notify
        self._focus_composer = focus_composer
        self._note_follow_intent = note_follow_intent
        self._launch_chain = launch_chain
        self._launch_chain_async = launch_chain_async
        self._async_launch_sync_source = launch_chain
        self._commit_captured_draft = commit_captured_draft
        self._commit_queued_draft = commit_queued_draft
        self._turn_recovery_ids = turn_recovery_ids
        self._turn_recovery_reason = turn_recovery_reason
        self._choose_draft_agent = choose_draft_agent
        self._restore_turn_recovery = restore_turn_recovery
        self._discard_turn_recovery = discard_turn_recovery
        self._load_recovered_turn = load_recovered_turn
        self._edit_refusal = edit_refusal
        self._sync_ui = sync_ui
        self._sending_accessor = sending_accessor
        self._guardian_checker_getter = guardian_checker_getter
        self._append_captured_system_message = append_captured_system_message

    async def handle_primary_intent(
        self,
        session_id: str,
        *,
        action: str,
        expected_revision: int,
        on_recovery_complete: Callable[[], None] | None = None,
    ) -> None:
        """Apply the shelf's state-specific primary action and repaint.

        Response recovery actions (retry_response, retry_anyway, discard,
        send_uncompacted) come only from the #console-dispatch-recovery card;
        the shelf never offers them (TASK-33625.5).

        Args:
            session_id: Session whose recovery or queue action is requested.
            action: Recovery action or prompt-queue mutation to apply.
            expected_revision: Queue revision used to reject stale mutations.
            on_recovery_complete: Optional synchronous callback for response
                recovery actions (retry_response, retry_anyway, discard,
                send_uncompacted). Runs after the action exits, including
                refusal, error or cancellation, and before repainting. Other
                actions do not invoke it.

        Raises:
            Exception: Propagates action failures. Completion or repaint failures
                propagate if no action failure is already being preserved.
            asyncio.CancelledError: Propagates action cancellation. Cancellation
                during completion or repaint also propagates unless preserving
                an earlier action failure or cancellation.
        """

        if action.startswith("turn-recovery:"):
            await self._handle_turn_recovery_intent(session_id, action)
            return
        if action == "draft-agent:change" and self._choose_draft_agent is not None:
            await self._choose_draft_agent(session_id)
            return
        if action == "draft-agent:main":
            try:
                self._chat_controller_accessor().store.set_session_queue_target(
                    session_id, None
                )
            except KeyError:
                return  # The chat closed under the press.
            await self._sync_ui()
            self._focus_composer()  # The button it was on is gone.
            return
        if action in {"retry_response", "retry_anyway", "discard", "send_uncompacted"}:
            action_error: BaseException | None = None
            try:
                controller = self._chat_controller_accessor()
                result = (
                    await controller.discard_dispatch_recovery(session_id)
                    if action == "discard"
                    # TASK-46522: the card's Retry with the Ask hold's answer.
                    else await controller.retry_dispatch_recovery(
                        session_id, without_compacting=True
                    )
                    if action == "send_uncompacted"
                    else await controller.retry_dispatch_recovery(session_id)
                )
                if not result.accepted:
                    self._notify(
                        _named_if_left(
                            controller.store,
                            session_id,
                            result.visible_copy
                            or "That recovery action is unavailable.",
                        ),
                        "warning",
                    )
                elif result.queue_notice:
                    # The response settled, but the prompts queued behind it
                    # stopped at a context review (TASK-33621.19).
                    self._notify(result.queue_notice, "warning")
            except (Exception, asyncio.CancelledError) as exc:
                action_error = exc
                raise
            finally:
                # Controller cleanup releases the model-owned action claim,
                # including cancellation. Release this click before repainting.
                try:
                    if on_recovery_complete is not None:
                        on_recovery_complete()
                    await self._sync_ui()
                except (Exception, asyncio.CancelledError) as exc:
                    if action_error is None:
                        raise
                    logger.warning(
                        "Recovery repaint failed during action unwind ({})",
                        type(exc).__name__,
                    )
            return
        if action == "toggle-pause":
            await self.handle_pause_intent(
                session_id, expected_revision=expected_revision
            )
            return
        result = await self.recover(
            session_id,
            action=action,
            expected_revision=expected_revision,
        )
        if not result.applied and result.status is not QueueMutationStatus.UNCHANGED:
            self._notify(
                result.detail or "That prompt queue action is unavailable.",
                "warning",
            )
        elif result.detail:
            # A Retry/Resume next stopped at a context review says why.
            self._notify(result.detail, "warning")
        await self._sync_ui()

    async def _handle_turn_recovery_intent(self, session_id: str, action: str) -> None:
        """Apply one exact, body-free runtime recovery action."""

        operation, separator, turn_id = action.removeprefix("turn-recovery:").partition(
            ":"
        )
        recovery_ids = self._turn_recovery_ids(session_id)
        oldest_id = recovery_ids[0] if recovery_ids else None
        if (
            not separator
            or operation not in {"restore", "discard"}
            or not turn_id
            or oldest_id != turn_id
        ):
            self._notify("That unsent turn is no longer available.", "warning")
            await self._sync_ui()
            return
        if operation == "restore":
            try:
                self._restore_turn_recovery(turn_id)
            except Exception as error:
                from tldw_chatbook.Chat.console_unsent_turn import (
                    ConsoleRestoreNeedsComposerError,
                )

                # Storage cleanup may fail; keep recovery available for retry.
                self._notify(
                    "Send or clear the text in the composer first, then press Restore."
                    if isinstance(error, ConsoleRestoreNeedsComposerError)
                    else "That unsent turn could not be restored safely.",
                    "warning",
                )
                await self._sync_ui()
                return
            self._load_recovered_turn(session_id)
            await self._sync_ui()
            self._focus_composer()
            return
        try:
            discarded = self._discard_turn_recovery(turn_id)
        except Exception:
            self._notify(
                "That unsent turn could not be discarded safely. Try again.", "warning"
            )
            await self._sync_ui()
            return
        if not discarded:
            self._notify("That unsent turn is no longer available.", "warning")
        await self._sync_ui()

    async def handle_pause_intent(
        self, session_id: str, *, expected_revision: int
    ) -> None:
        """Apply a shelf pause intent, report refusal, and repaint.

        An accepted result can still carry ``detail``: a Resume that the
        coordinator stopped at a context review (TASK-33621.19). That notice
        is shown too, so the press does not look dead.
        """

        result = await self.toggle_pause(
            session_id, expected_revision=expected_revision
        )
        if result.status is QueueMutationStatus.STALE_REVISION:
            self._notify(
                "The prompt queue changed. Review it and try again.", "warning"
            )
        elif not result.applied and result.status is not QueueMutationStatus.UNCHANGED:
            self._notify(
                result.detail or "That prompt queue action is unavailable.",
                "warning",
            )
        elif result.detail:
            self._notify(result.detail, "warning")
        await self._sync_ui()

    def presentation_for(
        self, session_id: str, *, composer_collapsed: bool = False
    ) -> ConsolePromptQueuePresentation:
        """Return a body-free presentation for one session."""

        controller = self._chat_controller_accessor()
        snapshot = controller.prompt_queue_registry.snapshot(session_id)
        activity = controller.activity_for(session_id)
        recovery_ids = self._turn_recovery_ids(session_id)
        turn_recovery_id = recovery_ids[0] if recovery_ids else None
        failed_turn = (
            self.recovery_turn(session_id, action="retry-failed")
            if snapshot.mode is PromptQueueMode.PAUSED
            and snapshot.pause_reason is PromptQueuePauseReason.FAILED
            else None
        )
        presentation = derive_prompt_queue_presentation(
            snapshot,
            activity,
            composer_collapsed=composer_collapsed,
            dispatch_recovery_blocked=(
                controller.prompt_queue_coordinator.dispatch_recovery_blocks_queue(
                    session_id
                )
            ),
            turn_recovery_id=turn_recovery_id,
            turn_recovery_reason=(
                self._turn_recovery_reason(session_id) if turn_recovery_id else ""
            ),
            failed_turn_preview=(
                failed_turn.preview if failed_turn is not None else None
            ),
            sending=bool(
                self._sending_accessor and self._sending_accessor(session_id)
            ),
            next_agent=self.draft_agent(session_id),
            results_held=snapshot.total_count > 0 and self.results_held(session_id),
            agent_review=self.agent_review(session_id),
            refusal=self.refusal(session_id),
        )
        runtime = getattr(controller, "_hooks_v2_runtime", None)
        if runtime is not None and runtime.has_received_intents(
            session_id, unpromoted_only=True
        ):
            return replace(
                presentation,
                send_label="Preparing...",
                send_enabled=False,
                send_tooltip=QUEUE_REASON_RECEIVED_PREPARING,
            )
        if controller._chat_start.is_prepared(session_id):
            return replace(
                presentation,
                send_label="Send",
                send_enabled=True,
                send_tooltip="Send this draft and withdraw the prepared background start.",
            )
        if controller._chat_start.is_accepted(session_id):
            # Native starts own no FIFO chain; they have already been accepted.
            return replace(
                presentation, send_label="Running", send_enabled=False, send_tooltip=""
            )
        return presentation

    def draft_agent(self, session_id: str) -> str:
        """The named agent chosen for this chat's unsent draft, or ""."""
        sessions = self._chat_controller_accessor().store.sessions()
        session = next((item for item in sessions if item.id == session_id), None)
        if session is None or session.queued_target_definition_id is None:
            return ""
        return make_prompt_preview(
            session.queued_target_name or "Named agent", cell_budget=AGENT_NAME_CELLS
        )

    def agent_review(self, session_id: str) -> str | None:
        """Which unsettled agent request holds this chat's queue, if any."""
        queue = self._chat_controller_accessor().prompt_queue_coordinator
        if not getattr(queue, "has_delegations", False):
            return None
        return queue.delegations.review_kind(session_id)

    def refusal(self, session_id: str) -> str:
        """Why the first agent prompt could not start, or ""."""
        queue = self._chat_controller_accessor().prompt_queue_coordinator
        if not getattr(queue, "has_delegations", False):
            return ""
        return queue.delegations.refusal(session_id)

    def results_held(self, session_id: str) -> bool:
        """Whether agent results wait only because prompts are queued."""
        wake = getattr(self._chat_controller_accessor(), "fleet_wake", None)
        return wake is not None and wake.held_for_queue(session_id)

    async def agents(self) -> tuple[tuple[str, str], ...]:
        """The enabled agents as (definition ID, name), read off the UI loop."""
        from tldw_chatbook.DB.base_db import run_owned_db_call

        controller = self._chat_controller_accessor()
        bridge = getattr(controller, "_agent_bridge", None)
        database = getattr(bridge, "_db", None)
        if database is None or getattr(controller, "_disposed", False):
            raise RuntimeError("agent runtime unavailable")
        # Retained: quit waits for this read even if nobody else does.
        rows = await asyncio.shield(
            controller._retain_maintenance_task(
                run_owned_db_call(
                    database, database.list_agent_definitions, enabled_only=True
                )
            )
        )
        return tuple((str(row["id"]), str(row["name"])) for row in rows)

    def set_target(
        self,
        session_id: str,
        entry_id: str,
        *,
        definition_id: str | None,
        display_name: str,
        expected_revision: int,
    ) -> PromptQueueMutationResult:
        """Give one waiting prompt to Main or a named agent."""
        return self._chat_controller_accessor().prompt_queue_coordinator.set_target(
            session_id,
            entry_id=entry_id,
            definition_id=definition_id,
            display_name=display_name,
            expected_revision=expected_revision,
        )

    def recovery_turn(
        self, session_id: str, *, action: str
    ) -> ConsoleQueueRecoveryTurn | None:
        """Return the exact turn a paused queue's retry ``action`` re-runs.

        A paused queue gates every other generation in its session, so the
        turn that paused it is the transcript's newest assistant message.
        Only that message is a retry target: an older failure elsewhere in
        the conversation did not pause this queue. TASK-33621.19: a FAILED
        pause with no failed turn used to offer Retry, which then refused
        with "No matching stopped or failed turn is available."

        Args:
            session_id: Session owning the paused queue.
            action: ``"retry-failed"`` or ``"retry-stopped"``.

        Returns:
            The newest assistant message and a one-line preview of the
            prompt it answered, or ``None`` when that message is not in a
            status ``action`` can retry.
        """

        statuses = _RECOVERY_TURN_STATUSES.get(action)
        if statuses is None:
            return None
        target = None
        try:
            messages = (
                self._chat_controller_accessor().store.iter_messages_newest_first(
                    session_id
                )
            )
            for item in messages:
                if target is None:
                    if item.role is not ConsoleMessageRole.ASSISTANT:
                        continue
                    if str(item.status) not in statuses:
                        return None
                    target = item
                elif is_user_turn(item):
                    return ConsoleQueueRecoveryTurn(
                        target.id,
                        make_prompt_preview(
                            item.content, cell_budget=RECOVERY_TURN_PREVIEW_CELLS
                        ),
                    )
        except KeyError:
            return None
        return None if target is None else ConsoleQueueRecoveryTurn(target.id, "")

    def snapshot(self, session_id: str) -> PromptQueueSnapshot:
        """Return the immutable body-free snapshot for a pinned session."""

        return self._chat_controller_accessor().prompt_queue_registry.snapshot(
            session_id
        )

    def _latest_result(
        self, session_id: str, result: PromptQueueMutationResult
    ) -> PromptQueueMutationResult:
        """Pair an awaited recovery status with its final body-free revision."""

        latest = self.snapshot(session_id)
        if latest is result.snapshot:
            return result
        return PromptQueueMutationResult(
            result.status,
            latest,
            entry_id=result.entry_id,
            detail=result.detail,
        )

    def read_waiting_text(
        self, session_id: str, entry_id: str, *, expected_revision: int
    ) -> Any:
        """Materialize one selected edit target under a revision fence."""

        return self._chat_controller_accessor().prompt_queue_registry.read_waiting_text(
            session_id,
            entry_id=entry_id,
            expected_revision=expected_revision,
        )

    def _capture_user_configuration(self, session_id: str) -> Any:
        """Issue actor provenance only from user queue/edit event producers."""
        return self._with_user_origin(
            session_id, self._capture_configuration(session_id)
        )

    def _with_user_origin(self, session_id: str, configuration: Any) -> Any:
        controller = self._chat_controller_accessor()
        runtime = getattr(controller, "_archive_recovery_runtime", None)
        if runtime is None:
            owner = getattr(getattr(controller, "app", None), "console_runtime", None)
            if owner is not None:
                runtime = owner.ensure_archive_recovery()
        if runtime is None or configuration is None:
            return configuration
        from tldw_chatbook.Chat.console_configuration_preparation import (
            stamp_queue_user_origin,
        )

        # The stamp registers this exact copy in the capture's witness; the
        # queued seal accepts only it.
        return stamp_queue_user_origin(
            configuration, runtime.issue_user_proof(session_id)
        )

    async def edit_waiting(
        self,
        session_id: str,
        entry_id: str,
        *,
        text: str,
        expected_revision: int,
    ) -> PromptQueueMutationResult:
        """Edit one waiting entry in the pinned session.

        The configuration is captured through the same path a queued Send uses
        (``_capture_configuration_for_dispatch``): the managed Console runtime
        refuses the synchronous capture (TASK-42950). A refused capture comes
        back as an INVALID result carrying the reason, so the manager keeps the
        typed text. Like a send, the capture first waits for the one-time
        tools check (TASK-43755): its config write would stale the snapshot.
        """

        if detail := self._edit_refusal(text):
            return PromptQueueMutationResult(
                QueueMutationStatus.INVALID,
                self.snapshot(session_id),
                detail=detail,
            )
        runtime = getattr(self._chat_controller_accessor(), "_hooks_v2_runtime", None)
        if runtime is not None and runtime.tools_check_is_pending():  # TASK-45330
            from tldw_chatbook.Agents.full_agent_tools_upgrade import (
                EDIT_CHECK_PENDING_COPY,
                FullAgentToolsCheckPending,
            )

            try:
                await runtime.hold_for_tools_check(copy=EDIT_CHECK_PENDING_COPY)
            except FullAgentToolsCheckPending as error:
                return PromptQueueMutationResult(
                    QueueMutationStatus.INVALID,
                    self.snapshot(session_id),
                    detail=str(error),
                )
        try:
            configuration = await self._capture_configuration_for_dispatch(session_id)
        except (RuntimeError, ValueError) as exc:
            if self._capture_configuration_async is None:
                raise
            return PromptQueueMutationResult(
                QueueMutationStatus.INVALID,
                self.snapshot(session_id),
                detail=_preparation_refusal_detail(exc),
            )
        return self._chat_controller_accessor().edit_queued_prompt(
            session_id,
            entry_id=entry_id,
            text=text,
            expected_revision=expected_revision,
            configuration=configuration,
        )

    def move_waiting(
        self,
        session_id: str,
        entry_id: str,
        *,
        position: int,
        expected_revision: int,
    ) -> PromptQueueMutationResult:
        """Move one waiting entry to a zero-based waiting-list position."""

        return self._chat_controller_accessor().move_queued_prompt(
            session_id,
            entry_id=entry_id,
            new_index=position,
            expected_revision=expected_revision,
        )

    def remove_waiting(
        self, session_id: str, entry_id: str, *, expected_revision: int
    ) -> PromptQueueMutationResult:
        """Remove one waiting entry from the pinned session."""

        return self._chat_controller_accessor().remove_queued_prompt(
            session_id,
            entry_id=entry_id,
            expected_revision=expected_revision,
        )

    def clear_waiting(
        self, session_id: str, *, expected_revision: int
    ) -> PromptQueueMutationResult:
        """Clear waiting entries without touching a locked Starting entry."""

        return self._chat_controller_accessor().clear_queued_prompts(
            session_id, expected_revision=expected_revision
        )

    async def toggle_pause(
        self, session_id: str, *, expected_revision: int
    ) -> PromptQueueMutationResult:
        """Apply the shelf/manager's exact pause, keep-draining, or resume intent."""

        controller = self._chat_controller_accessor()
        snapshot = controller.prompt_queue_registry.snapshot(session_id)
        if snapshot.revision != expected_revision:
            return PromptQueueMutationResult(
                QueueMutationStatus.STALE_REVISION, snapshot
            )
        if snapshot.mode is PromptQueueMode.PAUSED:
            result = await controller.resume_prompt_queue(session_id)
            return self._latest_result(session_id, result)
        if snapshot.mode is PromptQueueMode.PAUSE_AFTER_TURN:
            return controller.keep_prompt_queue_draining(
                session_id, expected_revision=expected_revision
            )
        return controller.pause_prompt_queue_after_turn(
            session_id, expected_revision=expected_revision
        )

    def context_review(self, session_id: str) -> tuple[int | None, int]:
        """Return queue-baseline and current epochs for explicit review copy."""

        controller = self._chat_controller_accessor()
        snapshot = controller.prompt_queue_registry.snapshot(session_id)
        return (
            snapshot.expected_context_epoch,
            controller.store.conversation_context_epoch(session_id),
        )

    async def recover(
        self,
        session_id: str,
        *,
        action: str,
        expected_revision: int,
        reviewed_context_epoch: int | None = None,
    ) -> PromptQueueMutationResult:
        """Run one explicit paused-queue recovery action for a pinned session."""

        controller = self._chat_controller_accessor()
        snapshot = controller.prompt_queue_registry.snapshot(session_id)
        if snapshot.revision != expected_revision:
            return PromptQueueMutationResult(
                QueueMutationStatus.STALE_REVISION, snapshot
            )
        if action == "resume-next":
            result = await controller.skip_and_resume_prompt_queue(session_id)
            return self._latest_result(session_id, result)
        if action == "use-current-context":
            if reviewed_context_epoch is None:
                return PromptQueueMutationResult(
                    QueueMutationStatus.INVALID,
                    snapshot,
                    detail="Review the current context before using it.",
                )
            if (
                controller.store.conversation_context_epoch(session_id)
                != reviewed_context_epoch
            ):
                return PromptQueueMutationResult(
                    QueueMutationStatus.INVALID,
                    snapshot,
                    detail=(
                        "The conversation changed since review. Review the "
                        "current context again."
                    ),
                )
            result = await controller.use_current_context_and_resume_prompt_queue(
                session_id,
                expected_revision=expected_revision,
                reviewed_context_epoch=reviewed_context_epoch,
            )
            return self._latest_result(session_id, result)
        # TASK-33621.19: retry exactly the turn the shelf/manager named.
        turn = self.recovery_turn(session_id, action=action)
        if action in _RECOVERY_TURN_STATUSES and turn is None:
            return PromptQueueMutationResult(
                QueueMutationStatus.INVALID,
                snapshot,
                detail="No matching stopped or failed turn is available.",
            )
        if action == "retry-failed" and turn is not None:
            result = await controller.retry_failed_queue_turn(turn.message_id)
            return self._latest_result(session_id, result)
        if action == "retry-stopped" and turn is not None:
            result = await controller.retry_stopped_queue_turn(turn.message_id)
            return self._latest_result(session_id, result)
        return PromptQueueMutationResult(
            QueueMutationStatus.INVALID,
            snapshot,
            detail="Unknown prompt queue recovery action.",
        )

    async def _capture_configuration_for_dispatch(
        self, session_id: str, expected_controller: Any = None
    ) -> "ConsoleTurnConfigurationSnapshot":
        """Prepare production snapshots while preserving injected sync callbacks."""
        sync_callback = self._capture_configuration
        if (
            self._capture_configuration_async is None
            or sync_callback is not self._async_capture_sync_source
        ):
            return self._capture_user_configuration(session_id)
        from tldw_chatbook.Backup_Recovery.bootstrap import RecoveryRequired

        controller = expected_controller or self._chat_controller_accessor()
        callback = self._capture_configuration_async
        context = await callback(session_id, controller)
        if (
            self._chat_controller_accessor() is not controller
            or self._capture_configuration_async is not callback
            or self._capture_configuration is not sync_callback
        ):
            raise RecoveryRequired("console_snapshot_owner_changed")
        return self._with_user_origin(session_id, context)

    async def dispatch(
        self,
        draft: str,
        *,
        session_id: str | None = None,
        stash: "ConsoleDraftStash | None" = None,
        _captured_inputs: Any = None,
    ) -> ConsolePromptDispatchResult:
        """Send now, queue behind accepted work, or refuse without draft loss.

        ``session_id`` pins visible composer sends to the chat that owned the
        captured draft. Other callers retain the active-session fallback.

        TASK-33620.15: a pinned send that will build a turn reads its
        service-owned turn authority on a worker thread, after the send gate
        and before the session-pinned gates. Keys flow during that await, so
        the gate, which reads the VISIBLE chat, is read first: in the stretch
        where the hook gate checked that this send's chat is the visible one.
        """
        callbacks = (
            self._launch_chain_async,
            self._commit_captured_draft,
            self._commit_queued_draft,
        )
        guardian_redacted = False
        # Guardian pre-send check (ADR-204 contract 4). This hook runs at
        # the very head of dispatch -- BEFORE the blocked-reason refusal
        # gate below, and therefore BEFORE ADR-345 ``UserPromptSubmit``
        # hooks fire: the verified hook-emission call site lives far
        # downstream in ``Chat.console_chat_controller._submit_draft_body``
        # (the "UserPromptSubmit" ``fire_async``), which dispatch reaches
        # only via ``_stage_normal_chain`` -> ``_launch_chain`` -> the
        # controller submit chain. Consequences, pinned by
        # ``Tests/Guardian/test_dispatch_seam.py``: a Guardian ``block``
        # short-circuits the send before any user hook runs; a checker
        # ``allow`` still counts the typed intent ahead of the hooks; a
        # later hook block never un-counts the hit. The hook-emission
        # point itself is untouched.
        guardian_checker = (
            self._guardian_checker_getter()
            if self._guardian_checker_getter is not None
            else None
        )
        captured_gate: tuple[ConsoleBlockedReason, str] | None = None
        if guardian_checker is not None:
            if not session_id:
                self._ensure_active_session()
                session_id = self._chat_controller_accessor().store.active_session_id or ""
            if not session_id:
                return ConsolePromptDispatchResult(
                    ConsolePromptDispatchStatus.REFUSED,
                    detail="A chat could not be prepared. Your draft is preserved.",
                )
            # Snapshot visible setup authority before Guardian's first await.
            # Refusal still follows Guardian (typed intent) and precedes hooks.
            captured_gate = (
                console_blocked_reason(self._blocked_reason_accessor()),
                self._setup_blocked_reason_accessor().strip(),
            )
            try:
                guardian_result = await guardian_checker.check(draft, session_id=session_id)
            except Exception:  # noqa: BLE001 - ADR204 preserves sends on checker failure
                # Fail-open belt-and-suspenders (ADR-204 contract 5): the
                # checker's own fail-open owns the loud part; this guard
                # only guarantees a broken checker can never eat a send.
                logger.opt(exception=True).warning(
                    "Guardian checker raised at the dispatch seam; send proceeds"
                )
                guardian_result = None
            guardian_action = (
                guardian_result.get("action") if guardian_result else None
            )
            if guardian_action == "block":
                # Route through the same refusal plumbing as the blocked
                # reason below: system row, warning notification, refocus,
                # REFUSED result with the rule's notice as the detail.
                guardian_notice = guardian_result.get("notice")
                guardian_detail = (
                    guardian_notice["text"]
                    if guardian_notice
                    else "Guardian declined this message."
                )
                await self._append_owned_dispatch_message(guardian_detail, session_id)
                if self._chat_controller_accessor().store.active_session_id == session_id:
                    self._notify(guardian_detail, "warning")
                    self._focus_composer()
                return ConsolePromptDispatchResult(
                    ConsolePromptDispatchStatus.REFUSED, session_id=session_id, detail=guardian_detail
                )
            if guardian_action == "redact":
                # Rewrite the draft in memory; the send continues with the
                # redacted text (notify notices were already surfaced by
                # the checker itself).
                redacted = guardian_result.get("redacted_draft")
                if isinstance(redacted, str) and redacted:
                    draft = redacted
                    guardian_redacted = True

        gate = captured_gate[0] if captured_gate is not None else console_blocked_reason(self._blocked_reason_accessor())
        if gate:
            setup_reason = captured_gate[1] if captured_gate is not None else self._setup_blocked_reason_accessor().strip()
            # TASK-33621.11 (TASK-38331): the setup sentence stands in for the
            # gate's only when the gate stopped on provider setup -- by its
            # code. A dead "Library Search/RAG" prefix match let a provider
            # gap hide the evidence blocker the gate actually stopped on.
            setup_row = bool(setup_reason) and gate.code == CONSOLE_BLOCKER_PROVIDER_SETUP
            visible = setup_reason if setup_row else gate.text
            await self._append_owned_dispatch_message(visible, session_id)
            if session_id is None or self._chat_controller_accessor().store.active_session_id == session_id:
                if setup_row:
                    self._notify(visible, "warning")
                self._focus_composer()
            return ConsolePromptDispatchResult(
                ConsolePromptDispatchStatus.REFUSED, detail=visible
            )

        controller = self._chat_controller_accessor()
        runtime = getattr(controller, "_hooks_v2_runtime", None)
        if runtime is not None and runtime.tools_check_is_pending():  # TASK-45330
            from tldw_chatbook.Agents.full_agent_tools_upgrade import FullAgentToolsCheckPending

            try:  # TASK-43755: the queue entry stays; the refusal is named.
                await runtime.hold_for_tools_check()
            except FullAgentToolsCheckPending as error:
                self._notify(str(error), "warning")
                return ConsolePromptDispatchResult(
                    ConsolePromptDispatchStatus.REFUSED, detail=str(error)
                )
        scope = (
            runtime._first_send_source_scope_async()
            if runtime is not None
            else contextlib.nullcontext()
        )
        async with scope:
            prepared: Callable[[], AbstractContextManager[None]] = contextlib.nullcontext
            if (
                session_id is not None
                and self._precapture is not None
                and (
                    self._capture_configuration_async is None
                    or self._capture_configuration is not self._async_capture_sync_source
                )
                and self._dispatch_builds_turn(session_id)
            ):
                prepared = await self._precapture(session_id)
            if session_id is None:
                self._ensure_active_session()
            controller = self._chat_controller_accessor()
            if session_id is None:
                session_id = controller.store.active_session_id or ""
            chat_start = getattr(controller, "_chat_start", None)
            if chat_start is not None:
                await chat_start.withdraw_for_manual(session_id)

            def require_pressed_current():
                if _captured_inputs is None:
                    return
                from tldw_chatbook.Widgets.Console.console_composer_bar import (
                    ConsoleDraftStash,
                )
                from .sent_draft import as_typed

                image_only = stash is None and not draft and not _captured_inputs.draft
                if not image_only and (
                    type(stash) is not ConsoleDraftStash
                    or (stash.text != draft and not guardian_redacted)
                    or as_typed(stash).text != _captured_inputs.draft
                ):
                    raise RuntimeError("Pressed Console draft changed.")
                if (
                    self._chat_controller_accessor() is not controller
                    or any(
                        original is not current
                        for original, current in zip(
                            callbacks,
                            (
                                self._launch_chain_async,
                                self._commit_captured_draft,
                                self._commit_queued_draft,
                            ),
                        )
                    )
                    or not controller.store.session_inputs_are_current(
                        _captured_inputs, include_draft=False
                    )
                ):
                    raise RuntimeError("Pressed Console inputs or callbacks changed.")

            def queue_kwargs():
                if _captured_inputs is None:
                    return {}
                from tldw_chatbook.Chat.console_chat_controller import (
                    ConsoleChatController,
                )
                from tldw_chatbook.Chat.console_received_dispatch import own_methods

                def before_admission():
                    require_pressed_current()
                    # ADR-356 rule 4 (TASK-41643): no code identity.
                    if type(
                        controller
                    ) is not ConsoleChatController or not own_methods(
                        controller, ("queue_prompt",)
                    ):
                        raise RuntimeError("Pressed Console queue source changed.")

                before_admission()
                return {"_before_admission": before_admission}

            named = self._draft_agent_inputs(controller, session_id, stash, _captured_inputs)

            snapshot = controller.prompt_queue_registry.snapshot(session_id)
            activity = controller.activity_for(session_id)

            if activity.preparing_before_acceptance and snapshot.total_count == 0:
                detail = "Preparing the current turn. Queueing becomes available once it is accepted."
                self._notify(detail, "warning")
                return ConsolePromptDispatchResult(
                    ConsolePromptDispatchStatus.REFUSED,
                    session_id=session_id,
                    detail=detail,
                )

            if activity.accepted_live_turn or snapshot.total_count > 0:
                try:
                    with prepared():
                        configuration = await self._capture_configuration_for_dispatch(
                            session_id, controller
                        )
                except (RuntimeError, ValueError) as exc:
                    if self._capture_configuration_async is None:
                        raise
                    detail = _preparation_refusal_detail(exc)
                    self._notify(detail, "warning")
                    return ConsolePromptDispatchResult(
                        ConsolePromptDispatchStatus.REFUSED,
                        session_id=session_id,
                        detail=detail,
                    )
                try:
                    queued = await controller.queue_prompt(
                        session_id,
                        text=draft,
                        expected_revision=snapshot.revision,
                        configuration=configuration,
                        **queue_kwargs(),
                        **({"_captured_inputs": named} if named is not None else {}),
                    )
                except (RuntimeError, ValueError) as exc:
                    if _captured_inputs is None:
                        raise
                    detail = _preparation_refusal_detail(exc)
                    self._notify(detail, "warning")
                    return ConsolePromptDispatchResult(
                        ConsolePromptDispatchStatus.REFUSED,
                        session_id=session_id,
                        detail=detail,
                    )
                if queued.status is QueueMutationStatus.REROUTE_NORMAL_SEND:
                    if named is not None:
                        return self._refuse_idle_agent(session_id)
                    return await self._stage_normal_chain(
                        controller,
                        session_id,
                        draft,
                        stash,
                        prepared,
                        _captured_inputs=_captured_inputs,
                        _require_pressed_current=require_pressed_current,
                        _queue_kwargs=queue_kwargs,
                        _allow_transformed_draft=guardian_redacted,
                    )
                if queued.applied:
                    if named is not None:
                        controller.store.release_session_queue_target(named)
                    if _captured_inputs is None:
                        self._commit_queued_draft(session_id, stash)
                    else:
                        self._commit_queued_draft(
                            session_id, stash, _captured_inputs=_captured_inputs
                        )
                    await self._sync_ui()
                    return ConsolePromptDispatchResult(
                        ConsolePromptDispatchStatus.QUEUED, session_id=session_id
                    )
                return self._refuse_queue_mutation(queued, session_id, stash)

            refusal = controller.send_refusal_copy(session_id)
            if refusal:
                self._notify(refusal, "warning")
                return ConsolePromptDispatchResult(
                    ConsolePromptDispatchStatus.REFUSED,
                    session_id=session_id,
                    detail=refusal,
                )
            if named is not None:
                return self._refuse_idle_agent(session_id)
            return await self._stage_normal_chain(
                controller,
                session_id,
                draft,
                stash,
                prepared,
                _captured_inputs=_captured_inputs,
                _require_pressed_current=require_pressed_current,
                _queue_kwargs=queue_kwargs,
                _allow_transformed_draft=guardian_redacted,
            )


    async def _append_owned_dispatch_message(self, text: str, session_id: str | None) -> None:
        if session_id and self._append_captured_system_message is not None:
            await self._append_captured_system_message(text, session_id)
        elif session_id is None or self._chat_controller_accessor().store.active_session_id == session_id:
            await self._append_system_message(text)

    @staticmethod
    def _draft_agent_inputs(
        controller: Any, session_id: str, stash: Any, captured_inputs: Any
    ) -> Any:
        """The draft's captured inputs, if the user chose an agent for it.

        Text sent without a draft (review feedback) has no such choice.
        """
        inputs = captured_inputs
        read = getattr(controller.store, "session_input_snapshot", None)
        if inputs is None and stash is not None and callable(read):
            inputs = read(session_id)
        return inputs if getattr(inputs, "target_definition_id", None) else None

    def _refuse_idle_agent(self, session_id: str) -> ConsolePromptDispatchResult:
        """Keep a named agent's prompt when there is no queue to put it in."""
        self._notify(NAMED_QUEUE_REQUIRES_ACTIVE_QUEUE, "warning")
        return ConsolePromptDispatchResult(
            ConsolePromptDispatchStatus.REFUSED,
            session_id=session_id,
            detail=NAMED_QUEUE_REQUIRES_ACTIVE_QUEUE,
        )

    def _dispatch_builds_turn(self, session_id: str) -> bool:
        """Whether ``dispatch`` would now capture a turn rather than refuse it.

        TASK-33620.15: the preparing gate, read-only, so a send it refuses
        is refused at once. The rarer refusal copy (emergency stop, the
        parallel-run cap, recovery) is evaluated once, after the read, where
        ``dispatch`` always did.
        """
        controller = self._chat_controller_accessor()
        snapshot = controller.prompt_queue_registry.snapshot(session_id)
        activity = controller.activity_for(session_id)
        return not (activity.preparing_before_acceptance and snapshot.total_count == 0)

    async def _stage_normal_chain(
        self,
        controller: Any,
        session_id: str,
        draft: str,
        stash: "ConsoleDraftStash | None",
        prepared: Callable[[], AbstractContextManager[None]] = contextlib.nullcontext,
        *,
        _captured_inputs=None,
        _require_pressed_current=None,
        _queue_kwargs=None,
        _allow_transformed_draft=False,
    ) -> ConsolePromptDispatchResult:
        # Re-check the controller gate at the exact manual/queue boundary.
        # An accepted-turn race is retried as queue admission once, while a
        # pre-acceptance run is refused and the draft is restored.
        activity = controller.activity_for(session_id)
        if activity.preparing_before_acceptance:
            detail = (
                "Preparing the current turn. Queueing becomes available once it "
                "is accepted."
            )
            self._notify(detail, "warning")
            return ConsolePromptDispatchResult(
                ConsolePromptDispatchStatus.REFUSED,
                session_id=session_id,
                detail=detail,
            )
        if activity.accepted_live_turn:
            snapshot = controller.prompt_queue_registry.snapshot(session_id)
            try:
                with prepared():
                    configuration = await self._capture_configuration_for_dispatch(
                        session_id, controller
                    )
            except (RuntimeError, ValueError) as exc:
                if self._capture_configuration_async is None:
                    raise
                detail = _preparation_refusal_detail(exc)
                self._notify(detail, "warning")
                return ConsolePromptDispatchResult(
                    ConsolePromptDispatchStatus.REFUSED,
                    session_id=session_id,
                    detail=detail,
                )
            try:
                queued = await controller.queue_prompt(
                    session_id,
                    text=draft,
                    expected_revision=snapshot.revision,
                    configuration=configuration,
                    **(_queue_kwargs() if _queue_kwargs is not None else {}),
                )
            except (RuntimeError, ValueError) as exc:
                if _captured_inputs is None:
                    raise
                detail = _preparation_refusal_detail(exc)
                self._notify(detail, "warning")
                return ConsolePromptDispatchResult(
                    ConsolePromptDispatchStatus.REFUSED,
                    session_id=session_id,
                    detail=detail,
                )
            if queued.applied:
                if _captured_inputs is None:
                    self._commit_queued_draft(session_id, stash)
                else:
                    self._commit_queued_draft(
                        session_id, stash, _captured_inputs=_captured_inputs
                    )
                await self._sync_ui()
                return ConsolePromptDispatchResult(
                    ConsolePromptDispatchStatus.QUEUED, session_id=session_id
                )
            if queued.status is not QueueMutationStatus.REROUTE_NORMAL_SEND:
                return self._refuse_queue_mutation(queued, session_id, stash)
        self._note_follow_intent()
        try:
            if (
                self._launch_chain_async is not None
                and self._launch_chain is self._async_launch_sync_source
            ):
                if _captured_inputs is None:
                    await self._launch_chain_async(draft, session_id, stash, controller)
                else:
                    _require_pressed_current()
                    await self._launch_chain_async(
                        draft,
                        session_id,
                        stash,
                        controller,
                        _captured_inputs=_captured_inputs,
                        **({"_allow_transformed_draft": True} if _allow_transformed_draft else {}),
                    )
            elif _captured_inputs is not None:
                raise RuntimeError("Pressed Console launch changed.")
            else:
                with prepared():
                    prepare_native = getattr(
                        controller, "prepare_reasoning_prefill_admission", None
                    )
                    if callable(prepare_native):
                        configuration = await self._capture_configuration_for_dispatch(
                            session_id, controller
                        )
                        await prepare_native(session_id, configuration)
                    self._launch_chain(draft, session_id)
        except (RuntimeError, ValueError) as exc:
            detail = _preparation_refusal_detail(exc)
            self._notify(detail, "warning")
            return ConsolePromptDispatchResult(
                ConsolePromptDispatchStatus.REFUSED,
                session_id=session_id,
                detail=detail,
            )
        if _captured_inputs is None:
            self._commit_captured_draft(session_id, stash)
        return ConsolePromptDispatchResult(
            ConsolePromptDispatchStatus.SENT, session_id=session_id
        )

    def _refuse_queue_mutation(
        self,
        result: PromptQueueMutationResult,
        session_id: str,
        stash: "ConsoleDraftStash | None",
    ) -> ConsolePromptDispatchResult:
        from tldw_chatbook.Chat.console_prompt_queue import queue_refusal_copy

        detail = queue_refusal_copy(result)  # shared with the received route
        self._notify(detail, "warning")
        return ConsolePromptDispatchResult(
            ConsolePromptDispatchStatus.REFUSED,
            session_id=session_id,
            detail=detail,
        )


__all__ = [
    "ConsolePromptDispatchResult",
    "ConsolePromptDispatchStatus",
    "ConsolePromptQueuePresentation",
    "ConsolePromptQueueRegion",
    "ConsolePromptQueueUIController",
    "ConsoleQueueRecoveryTurn",
    "commit_queued_draft_transaction",
    "derive_prompt_queue_presentation",
]


def _preparation_refusal_detail(error: RuntimeError | ValueError) -> str:
    """Keep the internal preparation reason out of the composer notice."""
    # TASK-42655: shared with the received route (TASK-33621.230).
    from tldw_chatbook.Chat.console_received_dispatch import (
        preparation_refusal_copy,
    )

    return preparation_refusal_copy(error)
