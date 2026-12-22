"""Exact launch custody and read-only recovery for queued delegation."""

from __future__ import annotations

import sqlite3
from dataclasses import dataclass, field
from threading import Event, Lock
from typing import TYPE_CHECKING, Any, Literal

from tldw_chatbook.Agents.automatic_work_budget import AutomaticWorkRefused
from tldw_chatbook.Agents.queued_child_launch import launch_queued_child

if TYPE_CHECKING:
    from tldw_chatbook.Agents.agent_models import QueuedChildReceipt
    from tldw_chatbook.Agents.agent_service import AgentService
    from tldw_chatbook.Chat.console_chat_store import ConsoleChatSession, ConsoleChatStore
    from tldw_chatbook.DB.AgentRuns_DB import AgentRunsDB

TEMPORARY_SAVE_BLOCKED_COPY = (
    "Wait for background agent activity to finish before saving."
)


class TemporarySaveBlocked(RuntimeError):
    """Save must wait for queued work owned by this Temporary Chat."""

    def __init__(self) -> None:
        super().__init__(TEMPORARY_SAVE_BLOCKED_COPY)


@dataclass(frozen=True, slots=True, eq=False)
class TemporarySaveHold:
    """One reason an exact Temporary Chat cannot be saved yet."""

    session: ConsoleChatSession = field(repr=False)
    _fence: TemporarySaveFence = field(repr=False)

    def release(self) -> None:
        """Drop this hold only. Repeated calls do nothing."""
        self._fence._release(self)


class TemporarySaveFence:
    """Exclude Save while queued work still depends on a chat's private store.

    Holds are separate from child capacity: a launch whose outcome is unknown
    keeps its hold after its worker resources are gone. They share the store's
    promotion lock, so a hold and a save reservation cannot both succeed.
    """

    def __init__(self, store: ConsoleChatStore) -> None:
        self._store = store
        self._holds: set[TemporarySaveHold] = set()

    def hold(self, session_id: str) -> TemporarySaveHold | None:
        """Hold the live Temporary Chat, or return None for a saved chat.

        Raises:
            KeyError: If the session is not live.
            RuntimeError: If a save of this chat is already in progress.
        """
        store = self._store
        with store._ephemeral_promotion_lock:
            session = store._sessions[session_id]
            if session_id in store._ephemeral_promotion_reservations:
                raise RuntimeError("Temporary chat save is already in progress.")
            if not session.ephemeral:
                return None
            hold = TemporarySaveHold(session, self)
            self._holds.add(hold)
            return hold

    def require_unheld(self, session: ConsoleChatSession) -> None:
        """Refuse a save while any hold names this exact session object."""
        with self._store._ephemeral_promotion_lock:
            if any(hold.session is session for hold in self._holds):
                raise TemporarySaveBlocked

    def _release(self, hold: TemporarySaveHold) -> None:
        with self._store._ephemeral_promotion_lock:
            self._holds.discard(hold)


@dataclass(frozen=True, slots=True)
class QueuedLaunchIdentity:
    """Fields captured by the native owner before its acceptance write."""

    entry_id: str
    run_id: str
    conversation_id: str
    runtime_owner_id: str
    definition_id: str
    definition_fingerprint: str
    owner_message_id: str
    source_parent_message_id: str | None


@dataclass(frozen=True, slots=True, eq=False)
class QueuedLaunchAttempt:
    """Process-local identity and the original writer's retirement evidence."""

    identity: QueuedLaunchIdentity
    store: AgentRunsDB = field(repr=False)
    session_incarnation: str
    cancel: Event = field(repr=False)
    save_hold: TemporarySaveHold | None = field(default=None, repr=False)
    child_hold: TemporarySaveHold | None = field(default=None, repr=False)
    _writer_lock: Lock = field(default_factory=Lock, init=False, repr=False)
    _writer_rolled_back: bool | None = field(default=None, init=False, repr=False)

    def writer_returned(self, *, rolled_back: bool) -> None:
        """Publish retirement once. Only the original writer calls this."""
        with self._writer_lock:
            if self._writer_rolled_back is not None:
                raise RuntimeError("queued launch writer already retired")
            object.__setattr__(self, "_writer_rolled_back", rolled_back)

    def writer_rollback_observation(self) -> bool | None:
        with self._writer_lock:
            return self._writer_rolled_back


@dataclass(frozen=True, slots=True)
class QueuedChildLaunchResult:
    status: Literal["accepted", "already_accepted", "capacity_wait", "refused", "uncertain"]
    receipt: QueuedChildReceipt | None = None
    wait_reason: Literal["fleet", "runtime_child"] | None = None
    reason: str = ""
    attempt: QueuedLaunchAttempt | None = field(default=None, repr=False)


def read_queued_launch_outcome(attempt: QueuedLaunchAttempt) -> QueuedChildLaunchResult:
    """Resolve the exact retired writer's attempt without writing or launching.

    Proof that nothing was accepted releases the attempt's Save hold. Every
    other outcome keeps it.
    """
    uncertain = QueuedChildLaunchResult(
        "uncertain", reason="queued_launch_unconfirmed", attempt=attempt
    )
    rolled_back = attempt.writer_rollback_observation()
    if rolled_back is None:
        return uncertain
    identity = attempt.identity
    try:
        receipt = attempt.store.read_queued_child_attempt(
            entry_id=identity.entry_id,
            run_id=identity.run_id,
            conversation_id=identity.conversation_id,
            runtime_owner_id=identity.runtime_owner_id,
            definition_id=identity.definition_id,
            definition_fingerprint=identity.definition_fingerprint,
            owner_message_id=identity.owner_message_id,
            source_parent_message_id=identity.source_parent_message_id,
        )
    except (AutomaticWorkRefused, OSError, RuntimeError, ValueError, sqlite3.Error):
        return uncertain
    if receipt is not None:
        return QueuedChildLaunchResult("already_accepted", receipt=receipt, attempt=attempt)
    if rolled_back:
        if attempt.save_hold is not None:
            attempt.save_hold.release()
        return QueuedChildLaunchResult(
            "refused", reason="queued_acceptance_rolled_back", attempt=attempt
        )
    return uncertain


def settle_queued_projection(result: QueuedChildLaunchResult) -> None:
    """Let Save proceed once an accepted request's transcript row is settled.

    Settled means written, or retired by Clear with no write in flight.
    """
    if result.status not in {"accepted", "already_accepted"} or result.attempt is None:
        raise ValueError("only an accepted launch has a projection to settle")
    if result.attempt.save_hold is not None:
        result.attempt.save_hold.release()


def start_queued_child(
    service: AgentService, attempt: QueuedLaunchAttempt, **launch: Any
) -> QueuedChildLaunchResult:
    """Launch on the worker that owns ``attempt`` and classify what happened.

    ``launch`` is passed to :func:`launch_queued_child`. Both Save holds must
    already be taken: the child hold ends when its native resources are gone.
    """
    child_hold = attempt.child_hold
    start = launch_queued_child(
        service,
        attempt,
        on_drained=child_hold.release if child_hold is not None else None,
        **launch,
    )
    if start.status == "unconfirmed":
        return read_queued_launch_outcome(attempt)
    if start.receipt is None and attempt.save_hold is not None:
        attempt.save_hold.release()
    return QueuedChildLaunchResult(
        start.status, start.receipt, start.wait_reason, start.reason, attempt
    )
