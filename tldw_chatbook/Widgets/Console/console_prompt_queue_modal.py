"""Focused, session-pinned manager for the Console prompt queue."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from loguru import logger
from textual import on
from textual.app import ComposeResult
from textual.binding import Binding
from textual.containers import Horizontal, Vertical, VerticalScroll
from textual.css.query import NoMatches
from textual.screen import ModalScreen
from tldw_chatbook.Utils.input_validation import escape_markup
from textual.widgets import Button, Static, TextArea

from tldw_chatbook.Chat.console_prompt_queue import (
    MAX_CONSOLE_QUEUE_ENTRIES,
    MAX_CONSOLE_QUEUED_PROMPT_LENGTH,
    PromptQueueEntryPhase,
    PromptQueueMode,
    PromptQueueMutationResult,
    PromptQueuePauseReason,
    PromptQueueSnapshot,
    QueueMutationStatus,
)
from tldw_chatbook.Utils.input_validation import validate_text_input
from tldw_chatbook.Widgets.cancel_confirmation_dialog import (
    CancelConfirmationDialog,
)
from tldw_chatbook.Widgets.modal_dismissal import SafeModalDismissMixin

if TYPE_CHECKING:
    from tldw_chatbook.UI.Console_Modules.prompt_queue import (
        ConsoleQueueRecoveryTurn,
    )


BACKGROUND_TASKS_COPY = (
    "Background tasks may still be running when the next prompt starts."
)


def _queue_state_text(
    snapshot: PromptQueueSnapshot,
    failed_turn_preview: str | None,
    agent_review: str | None = None,
) -> str:
    """Name the queue's state in words (TASK-33621.19: never as a button)."""

    from tldw_chatbook.UI.Console_Modules.prompt_queue import queue_state_label

    if label := queue_state_label(snapshot, agent_review):
        return label
    if snapshot.mode is PromptQueueMode.PAUSE_AFTER_TURN:
        return "Pausing after this turn"
    if snapshot.mode is not PromptQueueMode.PAUSED:
        return "Draining"
    reason = snapshot.pause_reason
    if reason is PromptQueuePauseReason.FAILED and failed_turn_preview is not None:
        return (
            f'Paused · Turn failed: "{failed_turn_preview}"'
            if failed_turn_preview
            else "Paused · Turn failed"
        )
    return {
        PromptQueuePauseReason.STOPPED: "Paused · Turn stopped",
        PromptQueuePauseReason.CONTEXT_CHANGED: "Paused · Context changed",
        PromptQueuePauseReason.DISPATCH_REFUSED: "Paused · Start refused",
        PromptQueuePauseReason.EMERGENCY_STOP: "Paused · Emergency stop",
    }.get(reason, "Paused")


class ConsolePromptQueueModal(SafeModalDismissMixin, ModalScreen[None]):
    """Manage one queue without ever retargeting to the viewed Console tab."""

    BINDINGS = [
        Binding("escape", "request_safe_cancel", "Close", show=False),
        Binding("j", "select_next", "Next", show=False),
        Binding("k", "select_previous", "Previous", show=False),
        Binding("e", "edit", "Edit", show=False),
        Binding("a", "choose_agent", "Agent", show=False),
        Binding("u", "move_up", "Move up", show=False),
        Binding("d", "move_down", "Move down", show=False),
        Binding("x", "remove", "Remove", show=False),
    ]
    SAFE_MODAL_CONTENT = "#console-prompt-queue-dialog"

    DEFAULT_CSS = """
    ConsolePromptQueueModal {
        align: center middle;
        background: $background 75%;
    }

    #console-prompt-queue-dialog {
        width: 76;
        max-width: 96%;
        height: 22;
        max-height: 92%;
        min-height: 18;
        background: $panel;
        border: solid $primary;
        padding: 1;
    }

    #console-prompt-queue-manager-title {
        height: 1;
        color: $accent;
        text-style: bold;
    }

    #console-prompt-queue-manager-state {
        height: auto;
        color: $text-muted;
    }

    #console-prompt-queue-manager-feedback {
        height: 1;
        color: $text-muted;
    }

    #console-prompt-queue-manager-agents {
        display: none;
        height: auto;
        color: $text-muted;
    }

    #console-prompt-queue-manager-feedback.-warning {
        color: $warning;
    }

    #console-prompt-queue-manager-list {
        height: 1fr;
        min-height: 3;
        border-top: solid $primary-background-lighten-2;
        border-bottom: solid $primary-background-lighten-2;
        padding: 0;
    }

    .console-prompt-queue-entry-row {
        height: 1;
        width: 100%;
    }

    .console-prompt-queue-entry-select {
        width: 1fr;
        height: 1;
        min-height: 1;
        content-align: left middle;
        padding: 0 1;
    }

    .console-prompt-queue-entry-phase {
        width: auto;
        max-width: 50%;
        height: 1;
        color: $text-muted;
        text-overflow: ellipsis;
    }

    .console-prompt-queue-entry-row.-selected {
        background: $primary-background;
    }

    #console-prompt-queue-edit-input {
        display: none;
        height: 3;
        border: solid $accent;
    }

    #console-prompt-queue-edit-input.-visible {
        display: block;
    }

    .console-prompt-queue-actions {
        height: 3;
        width: 100%;
        align-horizontal: left;
    }

    .console-prompt-queue-actions Button {
        height: 3;
        min-width: 8;
        padding: 0 1;
    }
    """

    def __init__(
        self,
        *,
        session_id: str,
        revision: int,
        queue_controller: Any,
    ) -> None:
        super().__init__()
        self.session_id = session_id
        self._revision = revision
        self._queue_controller = queue_controller
        self._snapshot = queue_controller.snapshot(session_id)
        self._selected_entry_id = (
            self._snapshot.entries[0].entry_id if self._snapshot.entries else None
        )
        self._editing_entry_id: str | None = None
        #: The queued text as it was when the edit began (TASK-31701, Qodo
        #: #2425 finding 2): the dirtiness baseline when the CURRENT queue
        #: text cannot be re-read -- queue processing can move the
        #: revision, claim, or remove the entry while the modal is open,
        #: and a failed read must not make a genuinely modified edit look
        #: clean (navigation would discard text the save path also
        #: refuses, leaving the user no copy).
        self._editing_baseline_text: str | None = None
        self._saving = False
        self._reviewed_context_epoch: int | None = None
        self._render_key: tuple[Any, ...] | None = None

    def compose(self) -> ComposeResult:
        with Vertical(id="console-prompt-queue-dialog"):
            yield Static("Prompt queue", id="console-prompt-queue-manager-title")
            yield Static("", id="console-prompt-queue-manager-state", markup=False)
            yield Static("", id="console-prompt-queue-manager-feedback")
            yield VerticalScroll(id="console-prompt-queue-manager-list")
            yield Static("", id="console-prompt-queue-manager-agents", markup=False)
            yield TextArea(id="console-prompt-queue-edit-input")
            # Item actions / queue actions / recovery (TASK-33621.19): an
            # action that does not apply to the current state is hidden; a
            # disabled one carries its reason as a tooltip.
            with Horizontal(classes="console-prompt-queue-actions"):
                yield Button("Edit", id="console-prompt-queue-edit")
                yield Button("Save", id="console-prompt-queue-save")
                yield Button("Agent", id="console-prompt-queue-agent")
                yield Button("Up", id="console-prompt-queue-up")
                yield Button("Down", id="console-prompt-queue-down")
                yield Button("Remove", id="console-prompt-queue-remove")
                yield Button("Clear", id="console-prompt-queue-clear")
            with Horizontal(classes="console-prompt-queue-actions"):
                yield Button("Pause", id="console-prompt-queue-toggle-pause")
                yield Button("Resume next", id="console-prompt-queue-resume-next")
                yield Button("Review", id="console-prompt-queue-review-context")
                yield Button("Use current", id="console-prompt-queue-use-context")
                yield Button("Close", id="console-prompt-queue-close")
            with Horizontal(
                id="console-prompt-queue-recovery-actions",
                classes="console-prompt-queue-actions",
            ):
                yield Button("Retry failed", id="console-prompt-queue-retry-failed")
                yield Button("Retry stopped", id="console-prompt-queue-retry-stopped")

    def on_mount(self) -> None:
        self._apply_snapshot(self._snapshot, force=True)
        self.set_interval(0.2, self._poll_snapshot)

    async def _poll_snapshot(self) -> None:
        # Re-derive every tick: the retry target is transcript state that
        # never bumps the queue revision (TASK-33621.19); the render key
        # keeps an unchanged state a no-op.
        self._apply_snapshot(self._queue_controller.snapshot(self.session_id))

    def _recovery_turns(
        self, snapshot: PromptQueueSnapshot
    ) -> tuple[ConsoleQueueRecoveryTurn | None, ConsoleQueueRecoveryTurn | None]:
        """Return the (failed, stopped) turn the paused queue can retry."""

        reason = (
            snapshot.pause_reason if snapshot.mode is PromptQueueMode.PAUSED else None
        )
        failed = (
            self._queue_controller.recovery_turn(self.session_id, action="retry-failed")
            if reason is PromptQueuePauseReason.FAILED
            else None
        )
        stopped = (
            self._queue_controller.recovery_turn(
                self.session_id, action="retry-stopped"
            )
            if reason is PromptQueuePauseReason.STOPPED
            else None
        )
        return failed, stopped

    def _apply_snapshot(
        self, snapshot: PromptQueueSnapshot, *, force: bool = False
    ) -> None:
        """Render a new body-free revision while preserving entry identity."""

        failed_turn, stopped_turn = self._recovery_turns(snapshot)
        agent_review = self._queue_controller.agent_review(self.session_id)
        results_held = snapshot.total_count > 0 and self._queue_controller.results_held(
            self.session_id
        )
        refusal = self._queue_controller.refusal(self.session_id)
        key = (
            snapshot.revision,
            snapshot.entries,
            snapshot.mode,
            snapshot.pause_reason,
            failed_turn,
            stopped_turn,
            agent_review,
            results_held,
            refusal,
        )
        if not force and key == self._render_key:
            return
        if self._render_key is not None and snapshot.revision != self._revision:
            self._reviewed_context_epoch = None
        self._render_key = key
        self._snapshot = snapshot
        self._revision = snapshot.revision
        entry_ids = tuple(entry.entry_id for entry in snapshot.entries)
        if self._selected_entry_id not in entry_ids:
            self._selected_entry_id = entry_ids[0] if entry_ids else None
        try:
            state = self.query_one("#console-prompt-queue-manager-state", Static)
            listing = self.query_one(
                "#console-prompt-queue-manager-list", VerticalScroll
            )
            pause = self.query_one("#console-prompt-queue-toggle-pause", Button)
            resume_next = self.query_one("#console-prompt-queue-resume-next", Button)
            edit_button = self.query_one("#console-prompt-queue-edit", Button)
            save_button = self.query_one("#console-prompt-queue-save", Button)
            up_button = self.query_one("#console-prompt-queue-up", Button)
            down_button = self.query_one("#console-prompt-queue-down", Button)
            remove_button = self.query_one("#console-prompt-queue-remove", Button)
            clear_button = self.query_one("#console-prompt-queue-clear", Button)
            agent_button = self.query_one("#console-prompt-queue-agent", Button)
            hint = self.query_one("#console-prompt-queue-manager-agents", Static)
            retry_failed = self.query_one("#console-prompt-queue-retry-failed", Button)
            retry_stopped = self.query_one(
                "#console-prompt-queue-retry-stopped", Button
            )
            review = self.query_one("#console-prompt-queue-review-context", Button)
            use_current = self.query_one("#console-prompt-queue-use-context", Button)
            recovery_row = self.query_one(
                "#console-prompt-queue-recovery-actions", Horizontal
            )
        except NoMatches:
            return
        paused = snapshot.mode is PromptQueueMode.PAUSED
        reason = snapshot.pause_reason if paused else None
        # TASK-33621.19: Retry is offered only for the exact turn that
        # paused the queue (``failed_turn``/``stopped_turn`` above); a FAILED
        # pause with no failed turn is a plain pause whose action is Resume.
        state.update(
            f"Queue {snapshot.total_count}/{MAX_CONSOLE_QUEUE_ENTRIES} · "
            + _queue_state_text(
                snapshot,
                failed_turn.preview if failed_turn is not None else None,
                agent_review,
            )
            + (f": {refusal}" if refusal else "")
        )
        from tldw_chatbook.UI.Console_Modules.prompt_queue import RESULTS_HELD_COPY

        delegated = any(entry.target_definition_id for entry in snapshot.entries)
        hints = [
            *([f"{RESULTS_HELD_COPY}."] if results_held else ()),
            *([BACKGROUND_TASKS_COPY] if delegated else ()),
        ]
        hint.update("\n".join(hints))
        hint.display = bool(hints)
        # A recovery pause is resolved by its own actions below; the
        # generic toggle would only restate the state as a dead button.
        recovery_pause = failed_turn is not None or reason in {
            PromptQueuePauseReason.STOPPED,
            PromptQueuePauseReason.CONTEXT_CHANGED,
        }
        pause.display = bool(agent_review) or (
            snapshot.total_count > 0 and not recovery_pause
        )
        pause.label = (
            "Resume"
            if agent_review
            else "Try again"
            if reason is PromptQueuePauseReason.DISPATCH_REFUSED
            else "Resume"
            if paused
            else "Keep draining"
            if snapshot.mode is PromptQueueMode.PAUSE_AFTER_TURN
            else "Pause"
        )
        pause.tooltip = (
            "Settle the last agent's request, then continue."
            if agent_review
            else "Send the next waiting prompt now."
            if paused
            else "Continue draining after this turn."
            if snapshot.mode is PromptQueueMode.PAUSE_AFTER_TURN
            else "Pause the queue after the current turn."
        )
        resume_next.display = failed_turn is not None or (
            reason is PromptQueuePauseReason.STOPPED
        )
        resume_next.tooltip = (
            "Leave that turn as it is and send the next waiting prompt."
        )
        retry_failed.display = failed_turn is not None
        retry_failed.tooltip = "Run the failed turn again, then keep draining."
        retry_stopped.display = stopped_turn is not None
        retry_stopped.tooltip = "Regenerate the stopped turn, then keep draining."
        recovery_row.display = failed_turn is not None or stopped_turn is not None
        review.display = reason is PromptQueuePauseReason.CONTEXT_CHANGED
        use_current.display = review.display
        selected = next(
            (
                entry
                for entry in snapshot.entries
                if entry.entry_id == self._selected_entry_id
            ),
            None,
        )
        selected_waiting = bool(
            selected is not None and selected.phase is PromptQueueEntryPhase.WAITING
        )
        selected_index = self._selected_index()
        locked = "Select a waiting prompt; a Starting prompt is locked."
        edit_button.disabled = not selected_waiting
        edit_button.tooltip = (
            "Edit the selected prompt." if selected_waiting else locked
        )
        save_button.display = self._editing_entry_id is not None
        can_retarget = selected is not None and selected.can_edit_target
        agent_button.disabled = not can_retarget
        agent_button.tooltip = (
            "Choose who gets the selected prompt."
            if can_retarget
            else "Automatic prompts always go to Main."
            if selected_waiting
            else locked
        )
        up_button.disabled = not selected_waiting or selected_index == 0
        up_button.tooltip = (
            locked
            if not selected_waiting
            else "Already first in line."
            if selected_index == 0
            else "Move the selected prompt earlier."
        )
        last = selected_index is None or selected_index >= snapshot.waiting_count - 1
        down_button.disabled = not selected_waiting or last
        down_button.tooltip = (
            locked
            if not selected_waiting
            else "Already last in line."
            if last
            else "Move the selected prompt later."
        )
        remove_button.disabled = not selected_waiting
        remove_button.tooltip = (
            "Discard the selected prompt." if selected_waiting else locked
        )
        clear_button.disabled = (
            snapshot.waiting_count == 0 and agent_review != "unsaved"
        )
        clear_button.tooltip = (
            "Discard every waiting prompt."
            if snapshot.waiting_count
            else "Stop trying to add the agent's request to this chat."
            if agent_review == "unsaved"
            else "No waiting prompts to clear."
        )
        use_current.disabled = self._reviewed_context_epoch is None
        use_current.tooltip = (
            "Review the current context first."
            if use_current.disabled
            else "Adopt the reviewed context and resume."
        )
        listing.remove_children()
        for entry in snapshot.entries:
            row = Horizontal(
                Button(
                    # TASK-32802.4: the preview is literal text now, and
                    # Button.label markup-parses on Textual 8 whatever the
                    # widget's markup flag says, so the escape belongs here.
                    # TASK-33621.19: people count from 1.
                    f"{entry.position + 1}. {escape_markup(entry.preview)}",
                    id=f"console-prompt-queue-entry-{entry.entry_id}",
                    classes="console-prompt-queue-entry-select",
                ),
                Static(
                    f"{entry.target_display_name} · "
                    + (
                        "Starting..."
                        if entry.phase is PromptQueueEntryPhase.STARTING
                        else "Waiting"
                    ),
                    classes="console-prompt-queue-entry-phase",
                    markup=False,
                ),
                classes="console-prompt-queue-entry-row",
            )
            row.set_class(
                entry.entry_id == self._selected_entry_id,
                "-selected",
            )
            listing.mount(row)
        self.call_after_refresh(self._restore_selection_focus)

    def _restore_selection_focus(self) -> None:
        if self._editing_entry_id is not None:
            try:
                edit = self.query_one("#console-prompt-queue-edit-input", TextArea)
            except NoMatches:
                pass
            else:
                if edit.has_class("-visible"):
                    edit.focus()
                    return
        if self._selected_entry_id is None:
            return
        try:
            self.query_one(
                f"#console-prompt-queue-entry-{self._selected_entry_id}", Button
            ).focus()
        except NoMatches:
            pass

    def _selected_index(self) -> int | None:
        waiting = [
            entry
            for entry in self._snapshot.entries
            if entry.phase is PromptQueueEntryPhase.WAITING
        ]
        for index, entry in enumerate(waiting):
            if entry.entry_id == self._selected_entry_id:
                return index
        return None

    def _show_feedback(self, text: str, *, warning: bool = False) -> None:
        feedback = self.query_one("#console-prompt-queue-manager-feedback", Static)
        feedback.update(text)
        feedback.set_class(warning, "-warning")

    def _gone(self) -> bool:
        return not self.is_attached or self._pruning or self._closing

    def _accept_mutation(self, result: PromptQueueMutationResult) -> bool:
        if self._gone():
            # A queue action (a resume drains whole turns) can finish after
            # the manager closed; its widgets are gone (TASK-33621.19), and
            # a close drops them before it detaches the manager (TASK-47106).
            return result.status in {
                QueueMutationStatus.APPLIED,
                QueueMutationStatus.UNCHANGED,
            }
        if result.status in {
            QueueMutationStatus.APPLIED,
            QueueMutationStatus.UNCHANGED,
        }:
            # An accepted Resume/Retry the coordinator stopped at a context
            # review carries why in ``detail`` (TASK-33621.19).
            self._show_feedback(result.detail or "", warning=bool(result.detail))
            self._apply_snapshot(result.snapshot, force=True)
            return True
        self._apply_snapshot(result.snapshot, force=True)
        copy = {
            QueueMutationStatus.STALE_REVISION: "Queue changed. Review it and try again.",
            QueueMutationStatus.LOCKED: "Starting prompts cannot be changed.",
            QueueMutationStatus.NOT_FOUND: "That prompt is no longer queued.",
            QueueMutationStatus.INVALID: result.detail
            or "That queue action is unavailable.",
        }.get(result.status, result.detail or "Queue action refused.")
        self._show_feedback(copy, warning=True)
        return False

    def action_select_next(self) -> None:
        """Select the next queue entry, wrapping at the end."""

        self._select_offset(1)

    def action_select_previous(self) -> None:
        """Select the previous queue entry, wrapping at the beginning."""

        self._select_offset(-1)

    def _select_offset(self, offset: int) -> None:
        entries = self._snapshot.entries
        if not entries:
            return
        ids = [entry.entry_id for entry in entries]
        try:
            index = ids.index(self._selected_entry_id)
        except ValueError:
            index = 0
        self._selected_entry_id = ids[(index + offset) % len(ids)]
        self._apply_snapshot(self._snapshot, force=True)

    def action_edit(self) -> None:
        """Begin editing the selected waiting prompt."""

        self._begin_edit()

    def action_choose_agent(self) -> None:
        """Choose who gets the selected waiting prompt."""

        entry_id = self._selected_entry_id
        if entry_id and not self.query_one("#console-prompt-queue-agent").disabled:
            self.run_worker(
                self._choose_agent(entry_id),
                exclusive=True,
                group="console-prompt-queue-confirm",
            )

    async def _choose_agent(self, entry_id: str) -> None:
        from tldw_chatbook.Widgets.Console.console_queue_agent_modal import (
            ConsoleQueueAgentModal,
        )

        try:
            agents = await self._queue_controller.agents()
        except Exception as exc:  # noqa: BLE001 - a failed read keeps the target
            logger.warning(
                "queue agents unavailable error_type={}", type(exc).__name__
            )
            if not self._gone():
                self._show_feedback("Agents could not be read.", warning=True)
            return
        if self._gone():
            return
        current = next(
            (
                entry.target_definition_id
                for entry in self._snapshot.entries
                if entry.entry_id == entry_id
            ),
            None,
        )
        choice = await self.app.push_screen_wait(
            ConsoleQueueAgentModal(agents, current=current)
        )
        if choice is not None:
            # The entry is pinned, so a queue that moved meanwhile is no reason
            # to refuse; one that started or left is refused by its ID.
            self._accept_mutation(
                self._queue_controller.set_target(
                    self.session_id,
                    entry_id,
                    definition_id=choice[0],
                    display_name=choice[1],
                    expected_revision=self._queue_controller.snapshot(
                        self.session_id
                    ).revision,
                )
            )
        self.call_after_refresh(self._restore_selection_focus)

    def action_move_up(self) -> None:
        """Move the selected waiting prompt one position earlier."""

        self._move_selected(-1)

    def action_move_down(self) -> None:
        """Move the selected waiting prompt one position later."""

        self._move_selected(1)

    def action_remove(self) -> None:
        """Request confirmation before removing the selected prompt."""

        self.run_worker(
            self._confirm_remove_selected(),
            exclusive=True,
            group="console-prompt-queue-confirm",
        )

    @on(Button.Pressed)
    async def handle_button(self, event: Button.Pressed) -> None:
        button_id = event.button.id or ""
        if button_id.startswith("console-prompt-queue-entry-"):
            event.stop()
            self._selected_entry_id = button_id.removeprefix(
                "console-prompt-queue-entry-"
            )
            self._apply_snapshot(self._snapshot, force=True)
            return
        handlers = {
            "console-prompt-queue-edit": self._begin_edit,
            "console-prompt-queue-agent": self.action_choose_agent,
            "console-prompt-queue-up": lambda: self._move_selected(-1),
            "console-prompt-queue-down": lambda: self._move_selected(1),
        }
        handler = handlers.get(button_id)
        if button_id == "console-prompt-queue-save":
            event.stop()
            # Off the pump: the capture can wait (TASK-42950), and Close,
            # Escape must stay live meanwhile. Closing cancels the worker
            # before it writes anything.
            if not self._saving:
                self.run_worker(
                    self._save_edit(), group="console-prompt-queue-save"
                )
        elif handler is not None:
            event.stop()
            handler()
        elif button_id == "console-prompt-queue-close":
            event.stop()
            await self.request_safe_cancel(source="visible")
        elif button_id == "console-prompt-queue-remove":
            event.stop()
            self.run_worker(
                self._confirm_remove_selected(),
                exclusive=True,
                group="console-prompt-queue-confirm",
            )
        elif button_id == "console-prompt-queue-clear":
            event.stop()
            self.run_worker(
                self._confirm_clear_waiting(),
                exclusive=True,
                group="console-prompt-queue-confirm",
            )
        elif button_id == "console-prompt-queue-toggle-pause":
            event.stop()
            # TASK-33621.19: Resume/Retry drain whole turns. An app-owned
            # worker outlives the manager, so closing it no longer cancels
            # the queued turn in flight; ``_accept_mutation`` then no-ops.
            self.app.run_worker(
                self._toggle_pause(), group="console-prompt-queue-modal"
            )
        elif button_id in {
            "console-prompt-queue-resume-next",
            "console-prompt-queue-retry-failed",
            "console-prompt-queue-retry-stopped",
            "console-prompt-queue-use-context",
        }:
            event.stop()
            action = {
                "console-prompt-queue-resume-next": "resume-next",
                "console-prompt-queue-retry-failed": "retry-failed",
                "console-prompt-queue-retry-stopped": "retry-stopped",
                "console-prompt-queue-use-context": "use-current-context",
            }[button_id]
            self.app.run_worker(
                self._recover(action), group="console-prompt-queue-modal"
            )
        elif button_id == "console-prompt-queue-review-context":
            event.stop()
            baseline, current = self._queue_controller.context_review(self.session_id)
            self._reviewed_context_epoch = current
            use_current = self.query_one("#console-prompt-queue-use-context", Button)
            use_current.disabled = False
            use_current.tooltip = "Adopt the reviewed context and resume."
            self._show_feedback(
                f"Context review: queued baseline {baseline}; current {current}. "
                "Use current now adopts that reviewed version."
            )

    async def confirm_quit(self) -> bool:
        """Ask before Ctrl+Q discards an unsaved queue edit (TASK-33622.10).

        The Console quit prompt counts queued prompts, not this edit's text,
        and the count can be 0 while the edit is the user's only copy (see
        ``has_unsaved_edit``) -- so ask here, before that prompt.

        Returns:
            True to let the quit proceed; False to keep editing.
        """
        if not self.has_unsaved_edit():
            return True
        from tldw_chatbook.Widgets.confirmation_dialog import (
            confirm_quit_discarding_edits,
        )

        return await confirm_quit_discarding_edits(
            self, "Your edit to a queued prompt is not saved."
        )

    def has_unsaved_edit(self) -> bool:
        """Report whether the open edit view holds text the queue does not.

        TASK-31701: consumed by ``ChatScreen.flush_pending_work`` to veto
        navigation while a dirty edit is open -- the navigation seam
        dismisses pushed screens before switching, which would silently
        discard the typed text. Only a REAL divergence counts: an edit
        view showing the entry's current text loses nothing when
        dismissed. When the current queue text cannot be re-read (queue
        processing moved the revision, claimed, or removed the entry
        while the modal was open -- Qodo #2425 finding 2), dirtiness is
        judged against the baseline captured when the edit began: the
        save path refuses those states too, so navigation is the user's
        ONLY copy of the modified text.

        Returns:
            ``True`` when an edit is open and its text differs from the
            queued entry's current text (or, when that is unreadable,
            from the edit's opening baseline).
        """
        if self._editing_entry_id is None:
            return False
        try:
            edit = self.query_one("#console-prompt-queue-edit-input", TextArea)
        except NoMatches:
            return False
        result = self._queue_controller.read_waiting_text(
            self.session_id,
            self._editing_entry_id,
            expected_revision=self._revision,
        )
        if result.status is QueueMutationStatus.APPLIED and result.text is not None:
            return edit.text != result.text
        if self._editing_baseline_text is not None:
            return edit.text != self._editing_baseline_text
        # No readable current text and no baseline (defensive; _begin_edit
        # always records one): protect any typed text rather than lose it.
        return bool(edit.text)

    def _begin_edit(self) -> None:
        entry_id = self._selected_entry_id
        if entry_id is None:
            return
        result = self._queue_controller.read_waiting_text(
            self.session_id,
            entry_id,
            expected_revision=self._revision,
        )
        if result.status is not QueueMutationStatus.APPLIED or result.text is None:
            self._apply_snapshot(
                self._queue_controller.snapshot(self.session_id), force=True
            )
            self._show_feedback(
                "That prompt changed before editing. Review the queue and try again.",
                warning=True,
            )
            return
        edit = self.query_one("#console-prompt-queue-edit-input", TextArea)
        self._editing_entry_id = entry_id
        self._editing_baseline_text = result.text
        edit.text = result.text
        edit.add_class("-visible")
        self.query_one("#console-prompt-queue-save", Button).display = True
        edit.focus()

    async def _save_edit(self) -> None:
        if self._editing_entry_id is None or self._saving:
            return
        self._saving = True
        try:
            await self._save_edit_locked()
        finally:
            self._saving = False

    async def _save_edit_locked(self) -> None:
        entry_id = self._editing_entry_id
        if entry_id is None:
            return
        edit = self.query_one("#console-prompt-queue-edit-input", TextArea)
        if not validate_text_input(
            edit.text,
            max_length=MAX_CONSOLE_QUEUED_PROMPT_LENGTH,
            allow_html=False,
        ):
            self._show_feedback(
                "Prompt blocked: remove unsafe markup or shorten it before saving.",
                warning=True,
            )
            return
        text = edit.text
        try:
            result = await self._queue_controller.edit_waiting(
                self.session_id,
                entry_id,
                text=text,
                expected_revision=self._revision,
            )
        except Exception:  # noqa: BLE001 - a worker error would end the app
            logger.exception("Queue manager edit save failed unexpectedly")
            self.app.notify(
                "Could not save the edit. Your text is kept; try Save again.",
                title="Queue edit failed",
                severity="warning",
                markup=False,
            )
            return
        if self._editing_entry_id == entry_id and result.status in {
            QueueMutationStatus.APPLIED,
            QueueMutationStatus.UNCHANGED,
        }:
            if edit.text == text:
                self._editing_entry_id = None
                self._editing_baseline_text = None
                edit.text = ""
                edit.remove_class("-visible")
            else:
                # Text typed while the save ran is unsaved: keep editing it
                # against the text that was just stored.
                self._editing_entry_id = result.entry_id or entry_id
                self._editing_baseline_text = text
        self._accept_mutation(result)

    def _move_selected(self, offset: int) -> None:
        index = self._selected_index()
        if index is None or self._selected_entry_id is None:
            return
        waiting_count = self._snapshot.waiting_count
        new_index = max(0, min(waiting_count - 1, index + offset))
        result = self._queue_controller.move_waiting(
            self.session_id,
            self._selected_entry_id,
            position=new_index,
            expected_revision=self._revision,
        )
        self._accept_mutation(result)

    async def _confirm_remove_selected(self) -> None:
        entry_id = self._selected_entry_id
        revision = self._revision
        if entry_id is None:
            return
        confirmed = await self.app.push_screen_wait(
            CancelConfirmationDialog(
                title="Remove queued prompt?",
                message="This unsent prompt will be discarded.",
                confirm_text="Remove",
                cancel_text="Keep",
            )
        )
        if not confirmed:
            self.call_after_refresh(self._restore_selection_focus)
            return
        result = self._queue_controller.remove_waiting(
            self.session_id,
            entry_id,
            expected_revision=revision,
        )
        self._accept_mutation(result)

    async def _confirm_clear_waiting(self) -> None:
        revision = self._revision
        review = self._queue_controller.agent_review(self.session_id)
        waiting = self._snapshot.waiting_count
        if waiting == 0 and review != "unsaved":
            return
        confirmed = await self.app.push_screen_wait(
            CancelConfirmationDialog(
                title="Clear waiting prompts?" if waiting else "Clear this request?",
                message=(
                    f"Discard {waiting} unsent prompt(s)? "
                    "A Starting prompt is not affected."
                    if waiting
                    else ""
                )
                + (
                    " The last agent's request will not be added to this chat. "
                    "The agent keeps running."
                    if review == "unsaved"
                    else ""
                ),
                confirm_text="Clear waiting" if waiting else "Clear request",
                cancel_text="Keep queue",
            )
        )
        if not confirmed:
            self.call_after_refresh(self._restore_selection_focus)
            return
        result = self._queue_controller.clear_waiting(
            self.session_id, expected_revision=revision
        )
        self._accept_mutation(result)

    async def _toggle_pause(self) -> None:
        result = await self._queue_controller.toggle_pause(
            self.session_id, expected_revision=self._revision
        )
        self._accept_mutation(result)

    async def _recover(self, action: str) -> None:
        result = await self._queue_controller.recover(
            self.session_id,
            action=action,
            expected_revision=self._revision,
            reviewed_context_epoch=(
                self._reviewed_context_epoch
                if action == "use-current-context"
                else None
            ),
        )
        self._accept_mutation(result)


__all__ = ["ConsolePromptQueueModal"]
