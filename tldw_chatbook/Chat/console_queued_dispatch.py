"""Send a chat's named queue entries to their agents.

The queue's own drain asks this owner to launch a claimed entry. It then does
exactly one of three things: records the accepted request in the transcript and
lets the queue go on, waits for a slot, or leaves the entry for the user.

Everything here runs on the queue's event loop. Only the "a slot is free"
signal arrives from other threads.
"""

from __future__ import annotations

import asyncio
import contextvars
from collections.abc import Callable
from contextlib import suppress
from dataclasses import dataclass, field, replace
from typing import TYPE_CHECKING, Any, Literal

from loguru import logger

from tldw_chatbook.Agents import agent_service
from tldw_chatbook.Chat.console_chat_models import ConsoleRunStatus
from tldw_chatbook.Chat.console_prompt_queue import (
    PromptQueueMode,
    PromptQueueMutationResult,
    PromptQueuePauseReason,
    QueueMutationStatus,
)
from tldw_chatbook.Chat.console_queued_delegation import (
    read_queued_launch_outcome,
    settle_queued_projection,
)
from tldw_chatbook.Chat.console_queued_projection import (
    QueuedProjectionElsewhere,
    QueuedProjectionStale,
    project_queued_delegation,
)
from tldw_chatbook.Chat.console_turn_preparation import ConsoleTurnPreparationState
from tldw_chatbook.app_services import read_console_runtime

if TYPE_CHECKING:
    from tldw_chatbook.Chat.console_chat_controller import ConsoleChatController
    from tldw_chatbook.Chat.console_prompt_queue import (
        PromptQueueClaim,
        PromptQueueSnapshot,
        QueuedPrompt,
    )
    from tldw_chatbook.Chat.console_prompt_queue_coordinator import (
        ConsolePromptQueueCoordinator,
    )
    from tldw_chatbook.Chat.console_queued_delegation import (
        QueuedChildLaunchResult,
        QueuedLaunchAttempt,
    )

Blocker = Literal["fleet", "runtime_child", "primary"]

#: A send to Main in one of these has a last row in the chat that may yet go.
_UNSENT = frozenset(
    {
        ConsoleTurnPreparationState.PREPARING,
        ConsoleTurnPreparationState.READY,
        ConsoleTurnPreparationState.COMMITTING,
        ConsoleTurnPreparationState.PAUSED,
    }
)

LAUNCH_UNCONFIRMED_NOTICE = (
    "Could not confirm whether the agent started. Nothing new was started."
)
ROW_UNSAVED_NOTICE = (
    "The agent started, but its request is not in the chat yet. Resume tries again "
    "from the message it was asked at. Manage, Clear gives up on adding it."
)
ROW_STALE_NOTICE = (
    "The agent started, but this chat was changed in another window, so its request "
    "cannot be added here. Manage, Clear gives up on adding it."
)
RECONCILED_NOTICE = "Checked the last agent. Resume to continue the queue."
#: What to change before "Try again" can work, by launch refusal code.
REFUSAL_COPY = {
    "agent_runtime_off": "agents are not available in this chat",
    "background_agents_off": "background agents are off in config.toml [agents]",
    "chat_moved_on": (
        "this chat was changed in another window. Copy your queued prompts, then close "
        "and reopen it"
    ),
    "chat_not_saved": "this chat is not saved yet",
    "chat_saving": "this chat is being saved",
    "child_start_hook_refused": "a hook blocked this agent",
    "definition_unavailable": "that agent is turned off or deleted",
    "recovery_incomplete": (
        "earlier agent work could not be checked. Use Main, or restart Chatbook once "
        "this chat is saved"
    ),
    "hooks_unavailable": "a required hook did not start",
    "managed_plugins_unsupported": "agents cannot use this chat's managed plugins",
    "project_binding_required": "choose this chat's project folder first",
    "project_instructions_declined": "project instructions were declined",
    "provider_unavailable": "this chat's model is not ready",
    "queued_acceptance_rolled_back": "it could not be saved. If that repeats, restart Chatbook",
    "reply_elsewhere": (
        "a reply is still being written in another window. Try again when it ends"
    ),
    "reply_unfinished": (
        "this chat's last reply is unfinished. Retry or discard it first"
    ),
    "send_blocked": "this chat's last send is unfinished. Finish or cancel it first",
    "skill_task_unsupported": "agents cannot run skills",
    "staged_sources": "remove attachments or staged sources first",
    "tool_overrides_unavailable": "this chat's tool settings cannot be read",
    "workspace_unavailable": "this chat's workspace is not available",
    **dict.fromkeys(
        ("queued_claim_changed", "queued_sources_changed"),
        "this chat or the agent changed while it started",
    ),
    **dict.fromkeys(
        (
            "invalid_fallback_models",
            "no_model_resolved",
            "provider_not_allowlisted",
            "provider_not_ready",
            "unknown_endpoint_slug",
            "unknown_provider",
        ),
        "this agent's own model is not ready",
    ),
}

_LIVE = frozenset(
    {
        ConsoleRunStatus.VALIDATING,
        ConsoleRunStatus.STREAMING,
        ConsoleRunStatus.CHECKING_CITATIONS,
        ConsoleRunStatus.RETRYING,
    }
)
_ANSWERED = frozenset({QueueMutationStatus.APPLIED, QueueMutationStatus.UNCHANGED})


@dataclass(slots=True, eq=False)
class _Wait:
    """One head entry's interest in one kind of slot."""

    entry_id: str
    target: str | None
    blocker: Blocker
    #: The slots it listens to; None if they were already gone.
    source: object | None
    #: Callable from any thread; reaches the queue on its own loop.
    notify: Callable[[], None] = lambda: None
    unsubscribe: Callable[[], None] = lambda: None
    #: Signals so far, and how many the last attempt already accounts for.
    signals: int = 0
    tried: int = 0


@dataclass(slots=True, eq=False)
class _Review:
    """A launch that may have started, or whose transcript row is missing."""

    attempt: QueuedLaunchAttempt
    prompt: QueuedPrompt = field(repr=False)
    #: The accepted result; None while it is unknown whether an agent started.
    result: QueuedChildLaunchResult | None = field(default=None, repr=False)
    reading: bool = False
    #: The words for why the row is missing, once a try has failed.
    notice: str = ROW_UNSAVED_NOTICE


@dataclass(slots=True, eq=False)
class _Launch:
    #: The drain that started it was stopped, so nothing may follow it.
    abandoned: bool = False


class QueuedDispatch:
    """Own the launches, waits and reviews of every chat's named entries."""

    def __init__(self, queue: ConsolePromptQueueCoordinator) -> None:
        self._queue = queue
        self._host: ConsoleChatController | None = None
        self._waits: dict[str, _Wait] = {}
        self._reviews: dict[str, _Review] = {}
        self._launches: dict[str, _Launch] = {}
        #: The last refusal in each chat: the prompt as it was, and the code.
        self._refusals: dict[str, tuple[QueuedPrompt, str]] = {}

    def bind(self, host: ConsoleChatController) -> None:
        """Use the controller that owns the chats, agents and background tasks."""
        self._host = host

    # --- the drain's two questions ------------------------------------------

    def hold_head(self, session_id: str, snapshot: PromptQueueSnapshot) -> bool | None:
        """Get the head the slot this chat does not hold, before it is claimed.

        Returns:
            None to claim now, True to look at the queue again, or False when
            it waits and this drain is over.
        """
        live = self._queue._run_status(session_id) in _LIVE
        if not live and self._queue.registry.head_is_named(session_id):
            return None
        if live or not self._queue._can_reacquire_slot(session_id):
            return self._wait(session_id, "primary")
        return self._queue.registry.reserve(
            session_id, expected_revision=snapshot.revision
        ).applied

    async def dispatch(self, session_id: str, claim: PromptQueueClaim) -> bool:
        """Launch one claimed entry; return whether the queue goes on.

        The launch is its own task: a cancelled drain must not lose the answer
        to whether an agent started.
        """
        queue, entry_id = self._queue, claim.prompt.entry_id
        code = self._held_back(session_id, claim.prompt)
        self._refused(session_id, claim.prompt, code)
        if (
            self._host is None
            or not queue.can_delegate(session_id, entry_id)
            or code
        ):
            self._return(session_id, entry_id, PromptQueuePauseReason.DISPATCH_REFUSED)
            return False
        launch = self._launches[session_id] = _Launch()
        self._host._fleet_wake._notify_ui(session_id)
        task = self._host._retain_maintenance_task(
            self._launch(session_id, claim, launch)
        )
        try:
            return await asyncio.shield(task)
        except asyncio.CancelledError:
            launch.abandoned = True
            if task.done() and not (
                task.cancelled() or task.exception()
            ) and task.result():
                self._stop_after(session_id)  # It answered too late to be told.
            raise

    def _held_back(self, session_id: str, prompt: QueuedPrompt) -> str:
        """Why this chat cannot give the prompt to an agent now, or ""."""
        request = prompt.custody_request
        # What the composer holds is no part of a prompt from the phone.
        from_phone = request is not None and request.input_origin == "command"
        if not from_phone and self._queue._has_staged_rider(session_id):
            return "staged_sources"
        # Either one's row is the chat's last, and may yet be removed.
        if self.blocked_send(session_id):
            return "send_blocked"
        store = self._host.store if self._host is not None else None
        if store is None or not store.dispatch_recovery_blocks_submission(session_id):
            return ""
        if store.dispatch_recovery_held_elsewhere(session_id):
            return "reply_elsewhere"
        return "reply_unfinished"

    def blocked_send(self, session_id: str, entry_id: str | None = None) -> bool:
        """Whether a send to Main is still unsent, for one entry or at all.

        That is one at its decision card, or one Retry has taken off it.
        """
        found = (
            self._host.store.preparation_for_session(session_id)
            if self._host is not None
            else None
        )
        return (
            found is not None
            and found.state in _UNSENT
            and entry_id in (None, found.queue_entry_id)
        )

    def refusal(self, session_id: str) -> str:
        """Why the head prompt's agent was refused, or "" when that is not known."""
        refused, code = self._refusals.get(session_id, (None, ""))
        snapshot = self._queue.registry.snapshot(session_id)
        if (
            refused is None
            or snapshot.pause_reason is not PromptQueuePauseReason.DISPATCH_REFUSED
            or not snapshot.entries
        ):
            return ""
        head = self._queue.registry.claimed_or_waiting_prompt(
            session_id, snapshot.entries[0].entry_id
        )
        if (
            head is None
            or (head.entry_id, head.target_definition_id, head.text)
            != (refused.entry_id, refused.target_definition_id, refused.text)
        ):
            return ""
        return REFUSAL_COPY.get(code, "")

    def _refused(self, session_id: str, prompt: QueuedPrompt, code: str) -> None:
        self._refusals[session_id] = (prompt, code)

    def forget_refusal(self, session_id: str) -> None:
        """Main tried the prompt since, so an older refusal explains nothing."""
        self._refusals.pop(session_id, None)

    def active(self) -> bool:
        """Whether any chat's queue is launching an agent or waits for a slot."""
        return bool(self._launches or self._waits)

    def launching(self, session_id: str) -> bool:
        """Whether the claim belongs to a launch that has not answered yet."""
        return session_id in self._launches

    def stop(self, session_id: str) -> None:
        """Pause the queue once the current launch, if any, has answered."""
        launch = self._launches.get(session_id)
        if launch is not None:
            launch.abandoned = True

    def pause_for_stop_all(self, conversation_id: str) -> None:
        """Pause a queue that could replace the agents Stop all cancels."""
        registry = self._queue.registry
        for session in self._host.store.sessions() if self._host else ():
            snapshot = registry.snapshot(session.id)
            if self._host._agent_conversation_id(
                session.id
            ) == conversation_id and any(
                entry.target_definition_id for entry in snapshot.entries
            ):
                self._queue.request_pause_after_turn(
                    session.id, expected_revision=snapshot.revision
                )

    def _stop_after(self, session_id: str) -> None:
        self._queue._pause_or_finish(
            session_id,
            PromptQueuePauseReason.STOPPED,
            self._queue._run_status(session_id),
        )

    async def _launch(
        self, session_id: str, claim: PromptQueueClaim, launch: _Launch
    ) -> bool:
        from tldw_chatbook.Chat.console_prompt_queue_coordinator import (
            _AUTHORIZATION_KEY,
            QueueGenerationAuthorization,
        )

        queue, prompt = self._queue, claim.prompt
        wait = self._waits.get(session_id)
        if wait is not None:
            wait.tried = wait.signals
        try:
            result = await self._host.submit_queued_agent(
                session_id=session_id,
                claim=claim,
                authorization=QueueGenerationAuthorization(
                    queue, session_id, _key=_AUTHORIZATION_KEY
                ),
            )
        except Exception as exc:  # noqa: BLE001 - raised before any attempt exists
            logger.warning("queued dispatch raised error_type={}", type(exc).__name__)
            result = None
        finally:
            if self._launches.get(session_id) is launch:
                del self._launches[session_id]

        self._host._fleet_wake._notify_ui(session_id)
        if not self._owns(session_id, prompt):
            if result is not None and result.attempt is not None:
                self._abandon(session_id, _Review(result.attempt, prompt), result)
            return False
        chain = queue._chains.get(session_id)
        if chain is not None:
            chain.current_entry_id = None
        if result is not None and result.status == "uncertain":
            self._review(session_id, _Review(result.attempt, prompt))
            return False
        if result is not None and result.receipt is not None:
            queue._settle_queued_claim(session_id, prompt.entry_id)
            if not self._project(session_id, _Review(result.attempt, prompt, result)):
                return False
            if launch.abandoned:
                self._stop_after(session_id)
                return False
            queue._changed(session_id)
            return True

        # Nothing started, so the entry is the user's again.
        if launch.abandoned or (
            result is not None and result.reason == "queued_launch_stopped"
        ):
            self._return(session_id, prompt.entry_id, PromptQueuePauseReason.STOPPED)
        elif result is not None and result.status == "capacity_wait":
            if queue.registry.snapshot(session_id).mode is PromptQueueMode.DRAINING:
                return self._wait(session_id, result.wait_reason)
            self._return(session_id, prompt.entry_id, PromptQueuePauseReason.MANUAL)
        elif result is not None and result.reason == "emergency_stop":
            self._return(
                session_id, prompt.entry_id, PromptQueuePauseReason.EMERGENCY_STOP
            )
            queue._emergency_stop_paused.add(session_id)
            await queue._resume_if_stop_cleared(session_id)
        else:
            self._refused(session_id, prompt, result.reason if result else "")
            self._return(
                session_id, prompt.entry_id, PromptQueuePauseReason.DISPATCH_REFUSED
            )
        return False

    def _owns(self, session_id: str, prompt: QueuedPrompt) -> bool:
        registry = self._queue.registry
        return (
            not self._queue._shutting_down
            and registry.owns_claimed_prompt(session_id, prompt)
            and not registry.snapshot(session_id).closing
        )

    def _return(
        self, session_id: str, entry_id: str, reason: PromptQueuePauseReason
    ) -> PromptQueueMutationResult:
        queue = self._queue
        result = queue.registry.return_claim_to_head(
            session_id,
            entry_id=entry_id,
            reason=reason,
            expected_revision=queue.registry.snapshot(session_id).revision,
        )
        self._finish(session_id)
        return result

    def _finish(self, session_id: str) -> None:
        """End this drain. Without one, a Resume press ran no turn to announce."""
        queue = self._queue
        queue._finish_visible_terminal(
            session_id,
            queue._run_status(session_id),
            quiet=session_id not in queue._chains,
        )

    # --- waiting for a slot -------------------------------------------------

    def waiting(self, session_id: str) -> bool:
        """Whether this chat's next entry waits for a slot."""
        return session_id in self._waits

    def _wait(self, session_id: str, blocker: Blocker) -> bool:
        """Leave the head waiting; return whether to try once more now.

        A new wait is always tried again: a slot freed before it subscribed
        announced itself to nobody. An old one only if it was signalled since.
        """
        queue = self._queue
        held = queue.registry.hold_for_capacity(
            session_id,
            reason=blocker,
            expected_revision=queue.registry.snapshot(session_id).revision,
        )
        if not held.applied:
            if held.snapshot.closing:
                return False  # The chat closed while the queue looked for a slot.
            raise RuntimeError("queue could not wait for capacity")
        head = held.snapshot.entries[0]
        source = self._source(session_id, blocker)
        wait = self._waits.get(session_id)
        if (
            wait is None
            or source is None
            or source is not wait.source
            or (wait.entry_id, wait.target, wait.blocker)
            != (head.entry_id, head.target_definition_id, blocker)
        ):
            self._drop_wait(session_id)
            wait = _Wait(head.entry_id, head.target_definition_id, blocker, source)
            self._waits[session_id] = wait
            self._subscribe(session_id, wait)
            again = True
        else:
            again = wait.signals != wait.tried
            wait.tried = wait.signals
        if again:
            queue._changed(session_id)
        else:
            queue._finish_visible_terminal(session_id, queue._run_status(session_id))
        return again

    def _source(self, session_id: str, blocker: Blocker) -> object | None:
        if blocker == "primary":
            return self
        bridge = self._host._agent_bridge
        if blocker == "runtime_child":
            return bridge.runtime_capacity
        return bridge._fleet_coordinators.get(
            self._host._agent_conversation_id(session_id)
        )

    def _subscribe(self, session_id: str, wait: _Wait) -> None:
        loop, context = asyncio.get_running_loop(), contextvars.copy_context()

        def released() -> None:
            # The releasing worker's own authority must not reach the queue.
            with suppress(RuntimeError):  # The loop has closed.
                loop.call_soon_threadsafe(
                    self._signal, session_id, wait, context=context
                )

        wait.notify = released
        # ``notify_primary`` finds the "primary" ones itself. A fleet that is
        # gone lost its last agent, which the retry sees.
        if wait.blocker == "runtime_child":
            wait.unsubscribe = wait.source.subscribe_child_availability(released)
        elif wait.blocker == "fleet" and wait.source is not None:
            wait.unsubscribe = wait.source.subscribe_availability(released)

    def _signal(self, session_id: str, wait: _Wait) -> None:
        if wait.blocker == "primary" and (
            self._queue._run_status(session_id) in _LIVE
            or not self._queue.registry.head_is_named(session_id)
            and not self._queue._can_reacquire_slot(session_id)
        ):
            return
        wait.signals += 1
        if self._waits.get(session_id) is wait:
            self._kick(session_id)

    def notify_primary(self) -> None:
        """Start the heads that wait for a Main slot and can now have one.

        Looking for a slot can itself change a chat's activity and call this
        again, so it happens in ``_signal``, on a later turn of the loop.
        """
        for wait in tuple(self._waits.values()):
            if wait.blocker == "primary":
                wait.notify()

    def refresh_capacity(self) -> None:
        """Apply saved limits at once if an entry waits, not at the next launch."""
        if not self._waits or self._host is None:
            return
        bridge = self._host._agent_bridge
        if bridge is not None:
            max_live = agent_service.coerce_max_live_subagents(
                agent_service.setting(
                    agent_service.MAX_LIVE_SUBAGENTS_KEY,
                    agent_service.DEFAULT_MAX_LIVE_SUBAGENTS,
                )
            )
            for fleet in tuple(bridge._fleet_coordinators.values()):
                if fleet.max_live != max_live:
                    fleet.set_max_live(max_live)
            bridge.runtime_capacity._refresh_limits()
        self.notify_primary()

    def _drop_wait(self, session_id: str) -> None:
        wait = self._waits.pop(session_id, None)
        if wait is not None:
            wait.unsubscribe()

    def _kick(self, session_id: str) -> None:
        """Drain a waiting queue again, unless something already runs it."""
        queue = self._queue
        if self._host is None or queue._shutting_down or session_id in queue._chains:
            return
        snapshot = queue.registry.snapshot(session_id)
        if (
            snapshot.mode is PromptQueueMode.DRAINING
            and snapshot.waiting_count
            and not snapshot.claimed_count
            and not snapshot.closing
        ):
            queue._begin_resumed_chain(session_id)
            self._host._retain_maintenance_task(
                queue._drain_waiting(session_id, queue._run_status(session_id))
            )

    def queue_changed(self, session_id: str) -> None:
        """End a wait whose entry the user moved, retargeted, paused or removed."""
        wait = self._waits.get(session_id)
        if wait is None:
            return
        snapshot = self._queue.registry.snapshot(session_id)
        head = snapshot.entries[0] if snapshot.entries else None
        if (
            head is not None
            and (head.entry_id, head.target_definition_id)
            == (wait.entry_id, wait.target)
            and snapshot.mode is not PromptQueueMode.PAUSED
            and not snapshot.closing
        ):
            return
        self._drop_wait(session_id)
        self._kick(session_id)

    # --- unfinished launches ------------------------------------------------

    def in_review(self, session_id: str) -> bool:
        """Whether an unfinished launch still holds this chat's queue."""
        return session_id in self._reviews

    def review_kind(self, session_id: str) -> Literal["unsaved", "unconfirmed"] | None:
        """What an unfinished launch still needs: its row, or an answer."""
        review = self._reviews.get(session_id)
        if review is None:
            return None
        return "unconfirmed" if review.result is None else "unsaved"

    def _review(self, session_id: str, review: _Review) -> None:
        queue = self._queue
        self._reviews[session_id] = review
        queue.registry.hold_for_review(
            session_id,
            expected_revision=queue.registry.snapshot(session_id).revision,
        )
        self._finish(session_id)

    def _write_row(
        self, session_id: str, review: _Review, *, adopt_only: bool = False
    ) -> bool:
        store = self._host.store
        self._tell_phone(review)
        if (
            store._session_or_raise(session_id).incarnation_id
            != review.attempt.session_incarnation
        ):
            raise RuntimeError("queued request belongs to a closed chat")
        row = project_queued_delegation(
            store,
            session_id,
            review.result.receipt,
            expected_native_leaf_id=review.attempt.source_leaf_id,
            text=review.prompt.text,
            agent=review.prompt.target_display_name,
            adopt_only=adopt_only,
        )
        return row is not None

    def _tell_phone(self, review: _Review) -> None:
        """Settle the receipt of a prompt that came from the phone, once."""
        request = review.prompt.custody_request
        runtime = read_console_runtime(getattr(self._host, "app", None))
        if runtime is not None and request is not None:
            runtime._observe_remote_custody(
                request.turn_id,
                state="accepted",
                native_id=review.result.receipt.run_id,
            )

    def _project(self, session_id: str, review: _Review) -> bool:
        """Write the accepted request's row, or keep it for Resume or Clear."""
        try:
            self._write_row(session_id, review)
        except Exception as exc:  # noqa: BLE001 - the agent runs; only the row waits
            logger.warning(
                "delegated request row was not written error_type={}",
                type(exc).__name__,
            )
            review.notice = (
                ROW_STALE_NOTICE
                if isinstance(exc, QueuedProjectionStale)
                else ROW_UNSAVED_NOTICE
            )
            # Until it is there, no branch can show its result either.
            self._unwritten.add(review.result.receipt.run_id)
            self._review(session_id, review)
            return False
        self._unwritten.discard(review.result.receipt.run_id)
        settle_queued_projection(review.result)
        return True

    @property
    def _unwritten(self) -> set[str]:
        return self._host._fleet_wake.unwritten_requests

    def _end_review(self, session_id: str) -> PromptQueueMutationResult:
        queue = self._queue
        del self._reviews[session_id]
        ended = queue.registry.end_review(
            session_id,
            expected_revision=queue.registry.snapshot(session_id).revision,
        )
        queue._changed(session_id)
        queue.retry_wakes()
        return ended

    async def reconcile(self, session_id: str) -> PromptQueueMutationResult | None:
        """Settle an unfinished launch before Resume does anything else.

        Returns:
            None when the ordinary Resume should go on, else its answer.
        """
        review, registry = self._reviews.get(session_id), self._queue.registry
        if review is None or self._queue._maintenance_paused:
            return None

        def refuse(detail: str) -> PromptQueueMutationResult:
            return PromptQueueMutationResult(
                QueueMutationStatus.INVALID,
                registry.snapshot(session_id),
                detail=detail,
            )

        if review.result is not None:
            if not self._project(session_id, review):
                return refuse(review.notice)
            ended = self._end_review(session_id)
            return None if ended.snapshot.waiting_count else ended

        if review.reading:
            return refuse(LAUNCH_UNCONFIRMED_NOTICE)
        review.reading = True
        try:
            # Retained: quit waits for this read even if nobody else does.
            result = await asyncio.shield(
                self._host._retain_maintenance_task(
                    asyncio.to_thread(read_queued_launch_outcome, review.attempt)
                )
            )
        finally:
            review.reading = False
        if self._reviews.get(session_id) is not review or not self._owns(
            session_id, review.prompt
        ):
            return refuse("")
        if result.status == "uncertain":
            return refuse(LAUNCH_UNCONFIRMED_NOTICE)
        if result.receipt is None:
            del self._reviews[session_id]
            returned = self._return(
                session_id,
                review.prompt.entry_id,
                PromptQueuePauseReason.DISPATCH_REFUSED,
            )
            return replace(returned, detail=RECONCILED_NOTICE)
        self._queue._settle_queued_claim(session_id, review.prompt.entry_id)
        review.result = result
        if not self._project(session_id, review):
            return refuse(review.notice)
        return replace(self._end_review(session_id), detail=RECONCILED_NOTICE)

    def clear(
        self, session_id: str, *, expected_revision: int
    ) -> PromptQueueMutationResult:
        """Clear unsent entries, and give up on a row that was never written.

        A launch that may have started stays: only Resume can settle it.
        """
        cleared = self._queue.registry.clear_waiting(
            session_id, expected_revision=expected_revision
        )
        review = self._reviews.get(session_id)
        if cleared.status not in _ANSWERED or review is None or review.result is None:
            return cleared
        run_id = review.result.receipt.run_id
        try:
            if self._write_row(session_id, review, adopt_only=True):
                self._unwritten.discard(run_id)
        except QueuedProjectionElsewhere:
            self._unwritten.discard(run_id)  # Saved; another branch shows it.
        except Exception as exc:  # noqa: BLE001 - it may have been saved
            logger.warning(
                "delegated request row could not be read error_type={}",
                type(exc).__name__,
            )
            return replace(cleared, detail=review.notice)
        settle_queued_projection(review.result)
        return self._end_review(session_id)

    def close(self, session_id: str) -> None:
        """Let go of a chat's queue as it closes, without starting anything."""
        self._drop_wait(session_id)
        self._refusals.pop(session_id, None)
        self._launches.pop(session_id, None)  # It settles its own answer.
        review = self._reviews.pop(session_id, None)
        if review is not None:
            self._abandon(session_id, review, review.result)

    def close_all(self) -> None:
        for session_id in {*self._waits, *self._launches, *self._reviews}:
            self.close(session_id)

    def _abandon(
        self,
        session_id: str,
        review: _Review,
        result: QueuedChildLaunchResult | None,
    ) -> None:
        """Make one last try for the row, then free the chat's Save.

        An outcome nobody can confirm keeps its hold: an agent may be running.
        """
        if result is None or result.status == "uncertain":
            if review.attempt.save_hold is None:
                return
            result = read_queued_launch_outcome(review.attempt)
        if result.receipt is None:
            return
        review.result = result
        try:
            self._write_row(session_id, review)
        except Exception:  # noqa: BLE001 - the chat is closing
            if review.attempt.save_hold is None:  # A private chat is gone for good.
                self._unwritten.add(result.receipt.run_id)
        else:
            self._unwritten.discard(result.receipt.run_id)
        settle_queued_projection(result)


def refresh_prompt_queue_capacity(app: Any) -> None:
    """Tell the Console's queue, if there is one, that limits were saved.

    Args:
        app: The app whose Console runtime owns the queue.
    """
    runtime = read_console_runtime(app)
    controller = getattr(runtime, "chat_controller", None)
    queue = getattr(controller, "prompt_queue_coordinator", None)
    if queue is not None:
        queue.delegations.refresh_capacity()
