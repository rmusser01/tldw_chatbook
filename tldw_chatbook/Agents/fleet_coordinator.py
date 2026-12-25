"""Pure state machine for concurrent sub-agent handles.

No DB, Textual, app, or I/O imports — stdlib only (threading, dataclasses, uuid,
typing) plus loguru and agent_models constants. The impure thread-launching lives in
agent_service. Thread-safe: every public method holds a Lock.
"""

from __future__ import annotations

import copy
import dataclasses
import json
import threading
import uuid
from typing import TYPE_CHECKING, Callable

from loguru import logger

from tldw_chatbook.Agents.agent_models import (
    RUN_DONE,
    RUN_ERROR,
    RUN_STUCK,
)

if TYPE_CHECKING:
    from .fleet_messages import MessageInbox, MessageSender

FLEET_STARTED = "fleet_started"
FLEET_FINISHED = "fleet_finished"

#: PR3b Task 4 (spec SS6, finished-agent continuation). Which terminal
#: statuses leave a transcript worth retaining: done/stuck/error are all
#: states a supervisor may want to continue from ("you stalled -- try
#: this"). Cancelled and superseded are deliberately absent: the user
#: killed it, or it was replaced -- resuming either would undo an explicit
#: human decision.
RETAINED_TRANSCRIPT_STATUSES = frozenset({RUN_DONE, RUN_STUCK, RUN_ERROR})

#: Default retention caps ([agents] retained_transcripts /
#: retained_transcript_max_chars -- read by the BRIDGE's coordinator
#: factory beside max_live; this pure module never reads config itself).
#: Count cap: oldest-evicted-first. Char cap: an oversize transcript is
#: NOT retained at all (coordinator ruling #2 -- truncation could split
#: native pairs and silently change the child's memory). A cap of 0 (or
#: below) retains nothing.
DEFAULT_RETAINED_TRANSCRIPTS = 5
DEFAULT_RETAINED_TRANSCRIPT_MAX_CHARS = 200_000

# ADR-129: refuse new admission instead of dropping accepted corrections.
MAX_QUEUED_STEERING_ENTRIES = 32
MAX_QUEUED_STEERING_CHARS = 64_000
MAX_PRUNED_IDENTITIES = 256


@dataclasses.dataclass(frozen=True)
class FleetEvent:
    """Event emitted by FleetCoordinator on handle state changes.

    Attributes:
        kind: Event type (FLEET_STARTED or FLEET_FINISHED).
        handle_id: The handle this event concerns.
        run_id: The run_id attached to the handle, if any.
        agent: The agent name attached to the handle, if any.
        status: The status of the handle at event time.
    """

    kind: str
    handle_id: str
    run_id: str | None
    agent: str | None
    status: str


@dataclasses.dataclass
class FleetHandle:
    """Track state and metadata for a concurrent sub-agent task.

    Attributes:
        handle_id: Unique identifier for this handle.
        run_id: The agent run ID, attached later via attach_run().
        agent: The agent name, if specified at reserve time.
        task: Human-readable task description.
        status: Current status (initially "running").
        result: Result string on completion (empty until finish).
        error: Error message on failure (empty until finish).
        started_at: Timestamp when handle was created.
        finished_at: Timestamp when handle reached terminal status.
        total_tokens: This child's run-budget counter from its own
            ``RunOutcome.total_tokens``; may include estimates and cache
            weighting. Zero until ``finish()`` records it. The service
            separately persists known completed counters as
            ``agent_runs.budget_tokens`` for historical inspection.
    """

    handle_id: str
    run_id: str | None
    agent: str | None
    task: str
    status: str
    result: str = ""
    error: str = ""
    started_at: float = 0.0
    finished_at: float | None = None
    total_tokens: int = 0
    # PR3b Task 1 (steering). How many posted steering entries are queued
    # for this child, still awaiting its next drain boundary -- the
    # panel's honest "queued (N)" figure (spec SS6 latency honesty).
    # Stored state lives in the coordinator's mailbox dict, never here:
    # this field is COMPUTED onto the copies ``get()``/``snapshot()``
    # return, so a stale handle copy can never disagree with the mailbox.
    queued_steering: int = 0
    # TASK-28238 phase 2 T7 Qodo round, finding 7. The isolation mode this
    # child was spawned/resumed with (``None`` or ``"worktree"``) --
    # recorded here so `_retain_locked` can copy it onto the
    # ``RetainedTranscript`` at retention time, letting a LATER resume
    # re-admit a fresh worktree instead of silently sharing the tree.
    isolation: str | None = None
    # Number left unread when the child finished; survives retention claiming
    # the mailbox. Availability is computed on snapshots because eviction can
    # make a previously recoverable transcript unavailable.
    undelivered_steering: int = 0
    can_resume: bool = False
    # Admitted per-run ceiling for a lineage that has encountered a definition
    # cap. This is deliberately not the mutable configured definition value.
    definition_wall_seconds: float | None = None
    managed_required: bool = False
    managed_pin: str | None = dataclasses.field(default=None, repr=False)
    managed_resume_ceiling: object = dataclasses.field(default=None, repr=False)
    managed_resume_pin: str | None = dataclasses.field(default=None, repr=False)
    managed_resume_run_id: str | None = None
    managed_resume_handle_id: str | None = None
    # Its run is only in a Temporary Chat's memory (TASK-41285). A turn whose own
    # steps are saved must not be told its task, nor the two steer each other.
    private: bool = False
    # Frozen run selection; no endpoint credentials or sampling parameters.
    resolved_provider: str | None = None
    resolved_model: str | None = None


@dataclasses.dataclass(frozen=True)
class PrunedFleetIdentity:
    """Payload-free terminal identity for an honest, non-resuming refusal."""

    handle_id: str
    run_id: str | None
    status: str


@dataclasses.dataclass(frozen=True)
class RetainedTranscript:
    """A finished child's coherent transcript, kept for continuation.

    PR3b Task 4 (spec SS6). Captured at finish time from the child's own
    ``RunOutcome.final_messages`` (the last drain-boundary prefix, so it
    can never end inside a split native batch) plus whatever steering the
    child never got to drain. IN-MEMORY ONLY -- cross-restart resurrection
    is explicitly out of scope (spec SS6), and after a restart the
    supervisor is told the transcript is gone.

    Attributes:
        handle_id: The finished child's fleet handle id.
        run_id: Its agent-run id, if one was ever attached (the id a
            completion notice speaks; ``resumed_from_run_id`` records it
            on the resumed row).
        agent: The agent-definition NAME the child was spawned from, or
            ``None`` for a plain spawn. Continuation re-resolves it
            against the CURRENT roster (coordinator ruling #1) -- the
            definition itself is deliberately not snapshotted here.
        task: The original task text (the resumed handle reuses it).
        status: The terminal status at retention time (done/stuck/error).
        messages: The coherent transcript (copies; see ``get_retained``).
        steering: The undelivered ``(source, text)`` mailbox remnant,
            claimed at retention time -- a resume seeds these (original
            labels) before the new supervisor message.
        retained_at: Coordinator-clock timestamp of the retention.
        isolation: The original child's isolation mode (``None`` or
            ``"worktree"``), copied off its ``FleetHandle`` at retention
            time (TASK-28238 phase 2 T7 Qodo round, finding 7) -- a resume
            reads this to re-admit a fresh worktree instead of silently
            sharing the tree. Defaults to ``None`` for backward
            compatibility with any coordination state that predates this
            field.
    """

    handle_id: str
    run_id: str | None
    agent: str | None
    task: str
    status: str
    messages: tuple[dict, ...]
    steering: tuple[tuple[str, str], ...]
    retained_at: float
    steering_with_causes: tuple[tuple[str, str, str | None], ...] = ()
    isolation: str | None = None
    definition_wall_seconds: float | None = None
    managed_required: bool = False
    managed_pin: str | None = dataclasses.field(default=None, repr=False)


class FleetCoordinator:
    """State machine managing concurrent sub-agent task handles.

    Enforces live-task cap, emits events on state changes, and ensures
    idempotent finish (first-writer-wins: late finishes to already-terminal
    handles are ignored).
    """

    def __init__(
        self,
        max_live: int,
        clock: Callable[[], float],
        *,
        retained_transcripts: int = DEFAULT_RETAINED_TRANSCRIPTS,
        retained_transcript_max_chars: int = DEFAULT_RETAINED_TRANSCRIPT_MAX_CHARS,
        on_reserve: Callable[[], None] | None = None,
        message_inbox: MessageInbox | None = None,
    ) -> None:
        """Initialize the coordinator.

        Args:
            max_live: Maximum number of concurrently live handles.
            clock: Callable returning a float timestamp (for testing).
            retained_transcripts: How many finished children's transcripts
                to keep for continuation (oldest evicted first); 0 keeps
                none.
            retained_transcript_max_chars: Serialized-size ceiling above
                which a transcript is NOT retained (ruling #2: refuse,
                never truncate); 0 retains none.
            on_reserve: Best-effort observer invoked after a successful
                reservation is visible. Observer failures never unwind an
                already-admitted handle.
            message_inbox: Optional conversation-owned progress inbox.
        """
        self._message_inbox = message_inbox
        self._progress_senders: dict[str, MessageSender] = {}
        self._peer_messengers: dict[str, PeerMessenger] = {}
        self._revoked_message_handles: set[str] = set()
        self._max_live = max_live
        self._clock = clock
        self._lock = threading.Lock()  # No reentrant calls, lock to catch bugs
        # Terminal admission fence. Existing children remain visible and may
        # settle normally, but no caller can reserve another child after a
        # conversation/app close has begun.
        self._fenced = False
        self._handles: dict[str, FleetHandle] = {}
        self._live_ids: set[str] = set()  # handle_ids with status != terminal
        self._events: list[FleetEvent] = []
        # PR3b Task 1: per-child steering mailboxes, keyed by handle id.
        # Guarded by the same lock as every other public method. A key
        # exists only while entries are queued (drain pops the whole
        # list), and dies with its handle in prune_terminal.
        self._steering: dict[str, list[tuple[str, str, str | None]]] = {}
        # PR3b Task 4: retained transcripts of finished children, keyed by
        # handle id, insertion-ordered (Python dicts) so eviction is
        # oldest-first. DELIBERATELY SEPARATE from `_handles`:
        # `prune_terminal` drops terminal handles at every turn start, and
        # a finished child must stay continuable past that (Task 2's
        # concern (a)). Run-id resolution scans the values -- the store is
        # capped at `retained_transcripts`, so a scan is O(cap).
        self._retained_transcripts_cap = retained_transcripts
        self._retained_transcript_max_chars = retained_transcript_max_chars
        self._retained: dict[str, RetainedTranscript] = {}
        self._on_reserve = on_reserve
        self._availability_observers: frozenset[Callable[[], None]] = frozenset()
        self._pruned_identities: dict[str, PrunedFleetIdentity] = {}

    def reserve(
        self,
        task: str,
        agent: str | None,
        *,
        isolation: str | None = None,
        definition_wall_seconds: float | None = None,
        resolved_provider: str | None = None,
        resolved_model: str | None = None,
        private: bool = False,
    ) -> FleetHandle | None:
        """Reserve a slot for a new task, returning a handle or None if at cap.

        Emits FLEET_STARTED event on success.

        Args:
            task: Human-readable task description.
            agent: Agent name, if applicable.
            isolation: The isolation mode this child launches under
                (``None`` or ``"worktree"``) -- recorded on the handle so
                a later retention/resume can see it (finding 7).
            resolved_provider: Frozen provider selection for this child.
            resolved_model: Frozen model selection for this child.
            private: Whether the child's run is only in a Temporary Chat's
                memory.

        Returns:
            A copy of the new FleetHandle if a slot is available, else
            None. A copy -- not the live, internally-stored object -- for
            the same reason `get()`/`snapshot()` return copies: it stops
            a caller from racing a concurrent `finish()`/`attach_run()`
            by reading a mutating object instead of a point-in-time
            snapshot. Every current consumer reads only the immutable
            `.handle_id` off the returned handle, or re-fetches a fresh
            copy via `get()` when it needs live state (e.g. `run_id`
            attached later) -- so this is safe.
        """
        with self._lock:
            if self._fenced or len(self._live_ids) >= self._max_live:
                return None

            handle_id = uuid.uuid4().hex
            started_at = self._clock()
            handle = FleetHandle(
                handle_id=handle_id,
                run_id=None,
                agent=agent,
                task=task,
                status="running",
                result="",
                error="",
                started_at=started_at,
                finished_at=None,
                isolation=isolation,
                definition_wall_seconds=definition_wall_seconds,
                resolved_provider=resolved_provider,
                resolved_model=resolved_model,
                private=private,
            )
            self._handles[handle_id] = handle
            self._live_ids.add(handle_id)
            self._events.append(
                FleetEvent(
                    kind=FLEET_STARTED,
                    handle_id=handle_id,
                    run_id=None,
                    agent=agent,
                    status="running",
                )
            )
            # Admission observers run before the coordinator lock is
            # released. A close fence that acquires this lock afterward is
            # therefore guaranteed to observe the matching lifecycle
            # revision. Observers must not re-enter the coordinator; failures
            # are isolated because the handle is already admitted.
            if self._on_reserve is not None:
                try:
                    self._on_reserve()
                except Exception:  # noqa: BLE001 -- observer cannot unwind admission
                    pass
            return dataclasses.replace(handle)

    def fence(self) -> None:
        """Refuse new reservations without disturbing live work.

        A fence is terminal once cancellation or shutdown begins. Before that
        boundary, the bridge may withdraw an exact-generation provisional fence
        with :meth:`abort_fence` if its lifecycle-revision recheck fails.
        Cancellation and terminal draining remain separate operations so
        existing handles keep their honest state until their workers settle.
        """
        with self._lock:
            self._fenced = True

    def abort_fence(self) -> None:
        """Reopen admission when an unfired provisional close is withdrawn.

        Exact generation ownership is enforced by the bridge before it calls
        this low-level seam. No cancellation has begun on this path; existing
        handles keep running and future reservations become legal again.
        """

        with self._lock:
            self._fenced = False

    def set_managed_custody(
        self,
        handle_id: str,
        *,
        required: bool,
        pin: str | None = None,
        resume_ceiling=None,
        resume_pin=None,
        resume_run_id=None,
        resume_handle_id=None,
    ) -> None:
        """Attach host-only restrictions to this existing live execution owner."""
        with self._lock:
            handle = self._handles.get(handle_id)
            if handle is None or handle_id not in self._live_ids:
                raise ValueError("managed fleet owner unavailable")
            if handle.managed_pin is not None and pin != handle.managed_pin:
                raise ValueError("managed fleet pin already captured")
            handle.managed_required = required
            handle.managed_pin = pin
            handle.managed_resume_ceiling = (
                None if resume_ceiling is None else dict(resume_ceiling)
            )
            handle.managed_resume_pin = resume_pin
            handle.managed_resume_run_id = resume_run_id
            handle.managed_resume_handle_id = resume_handle_id

    def attach_run(self, handle_id: str, run_id: str) -> None:
        """Attach a run ID to an existing handle.

        Args:
            handle_id: The handle's ID.
            run_id: The run ID to attach.
        """
        with self._lock:
            if handle_id in self._handles and handle_id in self._live_ids:
                if handle_id in self._progress_senders:
                    return  # A reporting capability has frozen this run identity.
                self._handles[handle_id].run_id = run_id

    def set_resolved_target(self, run_id: str, provider: str, model: str) -> bool:
        """Publish a persisted fallback selection for its exact live child."""
        with self._lock:
            for handle_id in self._live_ids:
                handle = self._handles[handle_id]
                if handle.run_id == run_id:
                    handle.resolved_provider = provider
                    handle.resolved_model = model
                    return True
        return False

    @property
    def message_inbox(self) -> MessageInbox | None:
        """Return the injected progress owner without allocating an inbox."""
        return self._message_inbox

    def bind_progress_sender(
        self, handle_id: str, *, parent_run_id: str, chain_id: str | None
    ) -> MessageSender | None:
        """Bind once to an exact live, attached child under coordinator ownership.

        Queue preparation releases coordinator custody before waiting on SQL.
        Unknown, terminal, mismatched, invalid, or closed owners yield no sender.
        """
        if self._message_inbox is None:
            return None
        from .fleet_messages import MessageError, MessageIdentity

        with self._lock:
            if (
                self._fenced or self._message_inbox is None
                or handle_id not in self._live_ids
                or handle_id in self._revoked_message_handles
            ):
                return None
            handle = self._handles.get(handle_id)
            if handle is None or handle.run_id is None:
                return None
            identity = MessageIdentity(
                handle_id,
                handle.run_id,
                parent_run_id,
                chain_id,
                handle.agent or "agent",
            )
            existing = self._progress_senders.get(handle_id)
            inbox = self._message_inbox
        # The queue may be waiting on another inbox's durable SQL. Retain no
        # coordinator lock through that preparation, then recheck exact custody.
        if existing is not None:
            if not existing._is_bound_to(identity):
                return None
            sender = existing
        else:
            try:
                sender = inbox.sender(identity)
            except MessageError:
                return None
        with self._lock:
            if (
                not self._fenced
                and self._message_inbox is inbox
                and handle_id in self._live_ids
                and handle_id not in self._revoked_message_handles
                and self._handles.get(handle_id) is handle
                and handle.run_id == identity.run_id
                and self._progress_senders.get(handle_id) is existing
            ):
                self._progress_senders[handle_id] = sender
                return sender
        if existing is None:
            sender.close()
        return None

    def bind_peer_messenger(
        self, handle_id: str, *, parent_run_id: str, chain_id: str | None
    ) -> PeerMessenger | None:
        """Bind exact child authority, sharing its report sender allowance."""
        if chain_id is None:
            return None
        sender = self.bind_progress_sender(
            handle_id, parent_run_id=parent_run_id, chain_id=chain_id
        )
        if sender is None:
            return None
        with self._lock:
            if self._fenced or self._progress_senders.get(handle_id) is not sender:
                return None
            existing = self._peer_messengers.get(handle_id)
            if existing is None:
                existing = PeerMessenger(self, sender)
                self._peer_messengers[handle_id] = existing
            return existing

    def revoke_child_messages(self, handle_id: str) -> None:
        """Revoke late report/peer callbacks as soon as cancellation begins."""
        with self._lock:
            if handle_id not in self._handles:
                return
            self._revoked_message_handles.add(handle_id)
            self._peer_messengers.pop(handle_id, None)
            sender = self._progress_senders.pop(handle_id, None)
            if sender is not None:
                sender.close()

    def post_steering(self, handle_id: str, source: str, text: str) -> bool:
        """Queue one steering entry for a LIVE child (PR3b Task 1, spec SS6).

        Steering never cancels and never restarts (spec SS3 invariant 4):
        this only appends to the child's mailbox; the child consumes it at
        its own next protocol-coherent drain boundary
        (``agent_runtime.run_agent_loop``'s pre-model-call drain).

        Text validation (non-empty, ``MAX_STEERING_CHARS``) is the
        PRODUCERS' job at their own boundaries -- ``send_to_agent`` (Task
        2) and the panel input (Task 3) each need their own user-facing
        refusal copy, which a silent bool here could not carry. The label
        is likewise not this method's concern: the drain point renders it
        via ``format_steering_message``, so raw ``(source, text)`` pairs
        are what the mailbox holds.

        Args:
            handle_id: The target child's handle id.
            source: ``STEERING_SOURCE_SUPERVISOR`` or
                ``STEERING_SOURCE_USER``.
            text: The steering message body (raw, unlabeled).

        Returns:
            True when queued. False for a full queue, unknown handle or a TERMINAL
            one -- a finished child has no next model turn to deliver at,
            and the caller must say so instead of queueing into a void
            (Task 2's terminal branch upgrades that refusal into
            finished-agent continuation).
        """
        with self._lock:
            if handle_id not in self._handles or handle_id not in self._live_ids:
                return False
            pending = self._steering.get(handle_id, ())
            if (
                len(pending) >= MAX_QUEUED_STEERING_ENTRIES
                or sum(len(body) for _, body, _cause in pending) + len(text)
                > MAX_QUEUED_STEERING_CHARS
            ):
                return False
            self._steering.setdefault(handle_id, []).append((source, text, None))
            return True

    def post_steering_with_cause(
        self,
        handle_id: str,
        source: str,
        text: str,
        source_event_id: str,
    ) -> bool:
        """Queue steering with its durable causal event identity."""
        with self._lock:
            if handle_id not in self._handles or handle_id not in self._live_ids:
                return False
            pending = self._steering.get(handle_id, ())
            if (
                len(pending) >= MAX_QUEUED_STEERING_ENTRIES
                or sum(len(body) for _, body, _cause in pending) + len(text)
                > MAX_QUEUED_STEERING_CHARS
            ):
                return False
            self._steering.setdefault(handle_id, []).append(
                (source, text, source_event_id)
            )
            return True

    def drain_steering(self, handle_id: str) -> list[tuple[str, str]]:
        """Return-and-clear this child's queued steering, atomically.

        One locked pop: a concurrent ``post_steering`` either lands before
        the pop (and is returned here) or after it (and waits for the next
        drain) -- an entry is never lost or delivered twice.

        Args:
            handle_id: The child's handle id.

        Returns:
            The queued ``(source, text)`` entries in posting order; empty
            for an unknown handle or an empty mailbox.
        """
        with self._lock:
            return [
                (source, text)
                for source, text, _cause in self._steering.pop(handle_id, [])
            ]

    def drain_steering_with_causes(
        self, handle_id: str
    ) -> list[tuple[str, str, str | None]]:
        """Return-and-clear causal steering entries for the runtime seam."""
        with self._lock:
            return self._steering.pop(handle_id, [])

    def finish(
        self,
        handle_id: str,
        status: str,
        result: str = "",
        error: str = "",
        total_tokens: int = 0,
        transcript: "list[dict] | None" = None,
    ) -> None:
        """Mark a handle as finished with terminal status.

        Idempotent: if the handle is already terminal, this call is ignored
        (first-writer-wins). This protects abandoned children from overwriting
        a coordinator-issued cancellation after a timeout.

        Emits FLEET_FINISHED event only if the handle transitions to terminal.

        Args:
            handle_id: The handle's ID.
            status: Terminal status to record.
            result: Result string (ignored if already terminal).
            error: Error message (ignored if already terminal).
            total_tokens: PR2b Task 5 -- this child's measured cumulative
                token spend (``RunOutcome.total_tokens``), recorded onto the
                handle for the rail's cost rollup. Ignored if already
                terminal, like ``result``/``error``. Defaults to 0 for
                every pre-existing caller (abandonment, thread-start
                failure) that has no outcome to report a real figure from.
            transcript: PR3b Task 4 -- the child's coherent
                ``RunOutcome.final_messages``, retained ATOMICALLY with
                this terminal transition (same critical section) when the
                status is retainable and the transcript fits the caps.
                Atomic on purpose, not merely convenient (Qodo finding on
                the plan PR #1773): a separate post-``finish`` retention
                call leaves a window where the child answers as terminal
                but ``get_retained`` still misses -- a ``send_to_agent``
                continuation racing that window would refuse a child that
                is genuinely continuable microseconds later. Under one
                lock, any observer that sees the terminal status also sees
                the retention. ``None`` (every pre-existing caller --
                abandonment, thread-start failure, plain finishes) retains
                nothing and leaves the mailbox remnant untouched (Task 1's
                pinned survive-until-prune window). First-writer-wins
                covers retention too: a late finish-with-transcript on an
                already-cancelled handle is wholly ignored, so a
                user-cancelled child can never be retained by its own
                straggling teardown.
        """
        with self._lock:
            if handle_id not in self._handles:
                return

            # First-writer-wins: ignore if handle is no longer live.
            # This check is based on liveness, not status vocabulary, so it
            # protects against any status (e.g., "timeout") that a Task 6
            # abandonment handler might use, not just the closed set in
            # TERMINAL_RUN_STATUSES.
            if handle_id not in self._live_ids:
                return

            handle = self._handles[handle_id]

            # Serialize terminalization with progress admission before releasing
            # the handle. Closing a disposed inbox capability remains harmless.
            self._peer_messengers.pop(handle_id, None)
            sender = self._progress_senders.pop(handle_id, None)
            if sender is not None:
                sender.close()

            # Transition to terminal
            finished_at = self._clock()
            handle.status = status
            handle.result = result
            handle.error = error
            handle.finished_at = finished_at
            handle.total_tokens = total_tokens
            handle.undelivered_steering = len(self._steering.get(handle_id, ()))
            self._live_ids.discard(handle_id)

            # Emit event with current run_id and agent
            self._events.append(
                FleetEvent(
                    kind=FLEET_FINISHED,
                    handle_id=handle_id,
                    run_id=handle.run_id,
                    agent=handle.agent,
                    status=status,
                )
            )

            # PR3b Task 4: retention, in the SAME critical section as the
            # transition above -- see the `transcript` arg docstring.
            if transcript is not None:
                self._retain_locked(handle_id, transcript)
        self._notify_available()

    def forget(self, handle_id: str) -> None:
        """Drop a finished handle whose child never existed, with no trace.

        ``finish`` comes first, so the slot's release is announced as usual.
        """
        with self._lock:
            if handle_id in self._live_ids:
                return
            self._handles.pop(handle_id, None)
            self._steering.pop(handle_id, None)
            self._revoked_message_handles.discard(handle_id)
            self._events = [
                event for event in self._events if event.handle_id != handle_id
            ]

    def subscribe_availability(
        self, callback: Callable[[], None]
    ) -> Callable[[], None]:
        """Observe a finished handle or a raised cap, outside the lock.

        The callback runs on whichever thread finished the handle. It only
        prompts another ``reserve``: the child's own resources may still be
        draining.

        Returns:
            A function that stops the notifications.
        """
        with self._lock:
            self._availability_observers |= {callback}

        def unsubscribe() -> None:
            with self._lock:
                self._availability_observers -= {callback}

        return unsubscribe

    def _notify_available(self) -> None:
        # Replaced whole under the lock, so a plain read sees one complete set.
        for callback in self._availability_observers:
            try:
                callback()
            except Exception:  # noqa: BLE001 - observers cannot undo a finish
                logger.warning("Fleet availability observer failed")

    def get(self, handle_id: str) -> FleetHandle | None:
        """Retrieve a handle by ID.

        Returns a copy to prevent external mutation.

        Args:
            handle_id: The handle's ID.

        Returns:
            A copy of the handle, or None if not found.
        """
        with self._lock:
            if handle_id not in self._handles:
                return None
            return self._copy_with_queued(self._handles[handle_id])

    def private_live(self) -> bool:
        """Whether a child still uses a Temporary Chat's in-memory run store."""
        with self._lock:
            return any(self._handles[live].private for live in self._live_ids)

    def snapshot(self) -> list[FleetHandle]:
        """Return a snapshot of all handles.

        Returns copies to prevent external mutation.

        Returns:
            A list of copies of all FleetHandle objects.
        """
        with self._lock:
            return [self._copy_with_queued(h) for h in self._handles.values()]

    def durable_handle_map(self) -> dict[str, str]:
        """Snapshot process handles that still have a durable run identity.

        Returns:
            A new handle-id to run-id mapping. No transcript or task content
            is exposed.
        """
        with self._lock:
            mapping = {
                handle_id: entry.run_id
                for handle_id, entry in self._retained.items()
                if entry.run_id
            }
            mapping.update(
                {
                    handle_id: handle.run_id
                    for handle_id, handle in self._handles.items()
                    if handle.run_id
                }
            )
            return mapping

    def _copy_with_queued(self, handle: FleetHandle) -> FleetHandle:
        """A point-in-time copy carrying the CURRENT mailbox depth.

        Caller must hold ``self._lock``. ``queued_steering`` is computed
        from the mailbox here rather than stored on the live handle, so
        the copies ``get()``/``snapshot()`` return can never disagree with
        what ``drain_steering`` would actually deliver.
        """
        return dataclasses.replace(
            handle,
            queued_steering=len(self._steering.get(handle.handle_id, ())),
            can_resume=handle.handle_id in self._retained,
            managed_resume_ceiling=(
                None
                if handle.managed_resume_ceiling is None
                else dict(handle.managed_resume_ceiling)
            ),
        )

    @property
    def max_live(self) -> int:
        """The configured live-handle cap.

        Exposed (read-only) so an owner holding this coordinator across
        turns -- ``ConsoleAgentBridge``, since PR3a-1 Task 6a -- can tell
        whether ``[agents] max_live_subagents`` still matches the cap this
        instance was built with, without rebuilding it blindly and
        orphaning the live children it is currently accounting for.
        """
        return self._max_live

    def set_max_live(self, max_live: int) -> None:
        """Re-size the live cap in place (PR3a-1 Task 6a).

        A cross-turn owner re-reads ``[agents] max_live_subagents`` every
        turn, and a user can change it mid-conversation. Re-sizing beats
        replacing the coordinator: a replacement would drop every live
        handle from the only surface that can see or stop it -- a silent
        loss of exactly the survivors this PR exists to keep visible --
        whereas re-sizing keeps them and applies the new cap to the NEXT
        ``reserve()``. Lowering the cap below the current live count never
        cancels anything: it simply refuses new reservations until enough
        children finish, which is the same back-pressure a full fleet
        already applies.

        Args:
            max_live: The new cap.
        """
        with self._lock:
            raised = max_live > self._max_live
            self._max_live = max_live
        if raised:
            self._notify_available()

    @property
    def retained_transcripts(self) -> int:
        """The configured retention COUNT cap (read-only, like max_live)."""
        return self._retained_transcripts_cap

    @property
    def retained_transcript_max_chars(self) -> int:
        """The configured retention SIZE cap (read-only, like max_live)."""
        return self._retained_transcript_max_chars

    def set_retention_caps(
        self, retained_transcripts: int, retained_transcript_max_chars: int
    ) -> None:
        """Re-size the retention caps in place (the ``set_max_live`` shape).

        The cross-turn owner (the bridge's coordinator factory) re-reads
        ``[agents] retained_transcripts`` / ``retained_transcript_max_chars``
        every turn; re-sizing beats replacing the coordinator for the same
        reason ``set_max_live`` does -- a replacement would drop the
        retained transcripts along with every live handle. Lowering the
        count cap evicts oldest-first immediately; the char cap governs
        only FUTURE retentions (already-retained transcripts were measured
        against the cap in force when they were captured).

        Args:
            retained_transcripts: The new count cap; 0 keeps nothing new
                and evicts everything currently held.
            retained_transcript_max_chars: The new size ceiling.
        """
        with self._lock:
            self._retained_transcripts_cap = retained_transcripts
            self._retained_transcript_max_chars = retained_transcript_max_chars
            self._evict_over_cap_locked()

    def _evict_over_cap_locked(self) -> None:
        """Drop oldest retained entries until within the count cap.

        Caller must hold ``self._lock``. Insertion order IS age order
        (retain appends; nothing reorders), so the dict's first key is
        always the oldest entry.
        """
        cap = max(self._retained_transcripts_cap, 0)
        while len(self._retained) > cap:
            oldest = next(iter(self._retained))
            del self._retained[oldest]

    def retain_transcript(self, handle_id: str, messages: "list[dict] | None") -> bool:
        """Retain a finished child's coherent transcript for continuation.

        The standalone seam over ``_retain_locked``. Production retention
        rides ``finish(..., transcript=...)`` instead -- ATOMIC with the
        terminal transition, closing the terminal-but-unretained window a
        separate post-finish call would open (see ``finish``'s
        ``transcript`` docstring). This method exists for callers that
        already hold a terminal handle (and for tests of the retention
        rules themselves); it runs the exact same checks and claim.

        The mailbox claim is Task 1's pinned window
        (``test_undrained_entries_survive_finish_until_prune_terminal``):
        the remnant still exists between ``finish()`` and
        ``prune_terminal()``, and retention CLAIMS it into the entry, so
        the fleet row's "queued (N)" honestly reads 0 for a finished
        child and a resume can replay the entries the child never saw.

        Args:
            handle_id: The finished child's handle id.
            messages: The child's ``RunOutcome.final_messages`` -- the
                coherent transcript -- or ``None`` when the run died
                without producing one (a raise before the loop returned).

        Returns:
            True when retained. False -- and nothing stored, mailbox
            untouched -- for: an unknown or still-live handle; a terminal
            status outside ``RETAINED_TRANSCRIPT_STATUSES`` (cancelled/
            superseded: the user killed it or it was replaced); a missing
            transcript; an oversize one (ruling #2: refuse, never
            truncate); or caps of 0.
        """
        with self._lock:
            return self._retain_locked(handle_id, messages)

    def _retain_locked(self, handle_id: str, messages: "list[dict] | None") -> bool:
        """The retention rules + claim. Caller must hold ``self._lock``."""
        handle = self._handles.get(handle_id)
        if handle is None or handle_id in self._live_ids:
            return False
        if handle.status not in RETAINED_TRANSCRIPT_STATUSES:
            return False
        if messages is None or handle.managed_required and handle.managed_pin is None:
            return False
        if self._retained_transcripts_cap <= 0:
            return False
        if self._retained_transcript_max_chars <= 0:
            return False

        def retained_json_value(value):
            from tldw_chatbook.Provider_Contract.thinking_blocks import (
                ThinkingEnvelope,
                dump_thinking_blocks_json,
            )

            if isinstance(value, ThinkingEnvelope):
                # Measure the canonical body; its private repr omits all text.
                return json.loads(dump_thinking_blocks_json(value))
            return str(value)

        try:
            size = len(
                json.dumps(
                    {
                        "messages": messages,
                        "steering": self._steering.get(handle_id, ()),
                        **(
                            {"managed_pin": handle.managed_pin}
                            if handle.managed_pin is not None
                            else {}
                        ),
                    },
                    default=retained_json_value,
                )
            )
            if size > self._retained_transcript_max_chars:
                return False
            retained_messages = tuple(copy.deepcopy(messages))
        except Exception:  # noqa: BLE001 — unmeasurable or uncopyable history
            # Refuse before claiming any unread steering or replacing history.
            return False
        steering_with_causes = tuple(self._steering.pop(handle_id, []))
        steering = tuple(
            (source, text) for source, text, _cause in steering_with_causes
        )
        self._retained[handle_id] = RetainedTranscript(
            handle_id=handle_id,
            run_id=handle.run_id,
            agent=handle.agent,
            task=handle.task,
            status=handle.status,
            messages=retained_messages,
            steering=steering,
            retained_at=self._clock(),
            steering_with_causes=steering_with_causes,
            isolation=handle.isolation,
            definition_wall_seconds=handle.definition_wall_seconds,
            managed_required=handle.managed_required,
            managed_pin=handle.managed_pin,
        )
        self._evict_over_cap_locked()
        return True

    def get_retained(self, target_id: str) -> RetainedTranscript | None:
        """Resolve a retained transcript by handle id, then by run id.

        Same vocabulary order as live resolution (Task 2's pin): the
        handle id is the primary vocabulary, so a pathological collision
        (one child's run id equals another's handle id) lands on the
        handle-id owner.

        Args:
            target_id: A retained child's handle id, or its run id.

        Returns:
            A copy of the entry (fresh message dicts, so a reader's
            mutation can never corrupt the store), or ``None``.
        """
        with self._lock:
            entry = self._find_retained_locked(target_id)
            if entry is None:
                return None
            return dataclasses.replace(entry, messages=copy.deepcopy(entry.messages))

    def retained_run_id(self, target_id: str) -> str | None:
        """Name a retained child's run without reading its transcript.

        Args:
            target_id: A retained child's handle id, or its run id.

        Returns:
            The run id, or ``None`` when nothing is retained or it has none.
        """
        with self._lock:
            entry = self._find_retained_locked(target_id)
            return None if entry is None else entry.run_id

    def _find_retained_locked(self, target_id: str) -> RetainedTranscript | None:
        entry = self._retained.get(target_id)
        if entry is not None:
            return entry
        return next(
            (
                candidate
                for candidate in self._retained.values()
                if candidate.run_id == target_id
            ),
            None,
        )

    def get_pruned_identity(self, target_id: str) -> PrunedFleetIdentity | None:
        """Resolve recent pruned identity by handle ID, then run ID.

        Records are immutable and bounded to the last 256 pruned handles.
        They contain no transcript and never authorize continuation.
        """
        with self._lock:
            identity = self._pruned_identities.get(target_id)
            if identity is not None:
                return identity
            return next(
                (
                    entry
                    for entry in self._pruned_identities.values()
                    if entry.run_id == target_id
                ),
                None,
            )

    def prune_terminal(self) -> int:
        """Forget every already-terminal handle. Returns how many went.

        PR3a-1 Task 6a. Until this PR a coordinator lived for exactly one
        turn, so "never forget a handle" cost nothing and bought
        ``_pending_handles``' "a vanished handle counts as finished"
        safety. A per-CONVERSATION coordinator lives for the whole
        process, so without pruning ``_handles`` would grow without bound
        across a long conversation and ``snapshot()`` would hand the fleet
        panel every child the conversation has ever run.

        Call it only BETWEEN turns, from the owner, never mid-turn: a
        handle this turn still holds an id for (``my_handle_ids``,
        ``_fleet_cancels``) must stay resolvable for the whole turn --
        ``_settle_fleet``/``wait_agents``/``check_agents`` all resolve
        ids through ``get()``. Live handles are never pruned, so a
        survivor of an earlier turn is untouched by construction.

        Returns:
            The number of handles dropped.
        """
        with self._lock:
            terminal = [
                handle_id
                for handle_id in self._handles
                if handle_id not in self._live_ids
            ]
            for handle_id in terminal:
                handle = self._handles.pop(handle_id)
                self._pruned_identities[handle_id] = PrunedFleetIdentity(
                    handle_id, handle.run_id, handle.status
                )
                # PR3b Task 1: the mailbox dies with its handle. An
                # undelivered remnant is claimed BEFORE this point by Task
                # 4's retention (retain_transcript runs at finish time,
                # from run_child's finally); by prune time it is garbage.
                self._steering.pop(handle_id, None)
                self._revoked_message_handles.discard(handle_id)
            while len(self._pruned_identities) > MAX_PRUNED_IDENTITIES:
                del self._pruned_identities[next(iter(self._pruned_identities))]
            # No production consumer drains these advisory events. Their
            # lifetime follows the handles, not the whole conversation.
            pruned = set(terminal)
            self._events = [
                event for event in self._events if event.handle_id not in pruned
            ]
            return len(terminal)

    def live_count(self) -> int:
        """Return the number of live (non-terminal) handles.

        Returns:
            Count of handles not in terminal status.
        """
        with self._lock:
            return len(self._live_ids)

    def drain_events(self) -> list[FleetEvent]:
        """Return and clear all pending events.

        Returns:
            A list of FleetEvent objects, clearing the internal queue.
        """
        with self._lock:
            events = self._events
            self._events = []
            return events

    def all_finished(self) -> bool:
        """Check if all handles are in terminal status.

        Returns:
            True if no live (non-terminal) handles exist.
        """
        with self._lock:
            return len(self._live_ids) == 0


@dataclasses.dataclass(frozen=True, eq=False)
class PeerMessenger:
    """Exact child capability; no supervisor routing or terminal continuation."""

    _coordinator: FleetCoordinator
    _sender: MessageSender

    def _check_locked(self) -> None:
        from .fleet_messages import MessageError

        fleet = self._coordinator
        handle_id = self._sender._identity.handle_id
        if (
            fleet._fenced
            or handle_id not in fleet._live_ids
            or fleet._peer_messengers.get(handle_id) is not self
            or fleet._progress_senders.get(handle_id) is not self._sender
        ):
            raise MessageError("unavailable")
        self._sender._state_locked()

    def _siblings_locked(self) -> list[tuple[FleetHandle, MessageSender]]:
        from .fleet_messages import MessageError

        self._check_locked()
        source = self._sender._identity
        siblings = []
        for handle_id, sender in self._coordinator._progress_senders.items():
            identity = sender._identity
            if (
                handle_id == source.handle_id
                or handle_id not in self._coordinator._live_ids
                or sender._inbox is not self._sender._inbox
                or identity.parent_run_id != source.parent_run_id
                or identity.chain_id != source.chain_id
            ):
                continue
            try:
                sender._state_locked()
            except MessageError:
                continue
            handle = self._coordinator._handles.get(handle_id)
            if handle is not None and handle.run_id == identity.run_id:
                siblings.append((handle, sender))
        return siblings

    def list(self) -> list[dict[str, str]]:
        """Return body-free attached siblings under exact live owner authority.

        Returns:
            Handle IDs, agent names and status for eligible live siblings.

        Raises:
            MessageError: The bound sender or coordinator authority is revoked.
        """
        fleet = self._coordinator
        store = self._sender._inbox._store
        while True:
            with fleet._lock:
                if store._lock.acquire(blocking=False):
                    try:
                        return [
                            {
                                "handle_id": handle.handle_id,
                                "agent": sender._identity.agent,
                                "status": handle.status,
                            }
                            for handle, sender in self._siblings_locked()
                        ]
                    finally:
                        store._lock.release()
            # A durable writer in another chat must not hold fleet custody.
            # Waiting grants no authority; the next attempt rechecks all owners.
            store.wait_for_writer()

    def send(self, handle_id: object, message: object) -> str:
        """Admit peer steering and sender allowance atomically, without eviction.

        Args:
            handle_id: Exact live sibling handle returned by list().
            message: Nonblank untrusted text within the existing message limit.

        Returns:
            Generated message ID acknowledging queued delivery, not consumption.

        Raises:
            MessageError: Invalid or oversized text, unavailable sibling or
                sender authority, full recipient queue, or exhausted allowance.
        """
        from .fleet_messages import (
            MAX_ENVELOPE_CHARS,
            MAX_IDENTITY_CHARS,
            MAX_MESSAGE_CHARS,
            MessageError,
            _json,
            _validate_text,
        )

        target = _validate_text(handle_id, MAX_IDENTITY_CHARS)
        body = _validate_text(message, MAX_MESSAGE_CHARS, size_code="message_too_large")
        message_id = uuid.uuid4().hex
        identity = self._sender._identity
        metadata = {
            "message_id": message_id,
            "handle_id": identity.handle_id,
            "run_id": identity.run_id,
            "parent_run_id": identity.parent_run_id,
            "chain_id": identity.chain_id,
        }
        if (
            len(_json({**metadata, "recipient_handle_id": target, "body": body}))
            > MAX_ENVELOPE_CHARS
        ):
            raise MessageError("message_too_large")
        source = "peer:" + _json(metadata)
        fleet = self._coordinator
        store = self._sender._inbox._store
        # Keep steering and allowance atomic under coordinator then queue custody.
        while True:
            with fleet._lock:
                if store._lock.acquire(blocking=False):
                    try:
                        siblings = self._siblings_locked()
                        if not any(
                            handle.handle_id == target for handle, _sender in siblings
                        ):
                            raise MessageError("unavailable")
                        state = self._sender._allowance_locked(body)
                        pending = fleet._steering.get(target, ())
                        if (
                            len(pending) >= MAX_QUEUED_STEERING_ENTRIES
                            or sum(len(text) for _, text, _cause in pending) + len(body)
                            > MAX_QUEUED_STEERING_CHARS
                        ):
                            raise MessageError("queue_full")
                        fleet._steering.setdefault(target, []).append(
                            (source, body, "peer-message:" + message_id)
                        )
                        state.accepted_count += 1
                        state.accepted_chars += len(body)
                        return message_id
                    finally:
                        store._lock.release()
            store.wait_for_writer()
