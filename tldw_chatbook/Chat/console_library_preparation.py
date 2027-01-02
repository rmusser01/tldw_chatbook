"""Frozen Library preparation delegated from the size-governed controller."""

from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Callable
from types import MappingProxyType
from typing import TYPE_CHECKING, Literal

from loguru import logger

from tldw_chatbook.Chat.library_preparation import (
    LIBRARY_PREPARATION_EVENT_KIND,
    LibraryPreparationContribution,
    decode_library_preparation_event,
    library_preparation_event_for_outcome,
)
from tldw_chatbook.Library.library_rag_service import LibraryRagSearchRequest
from tldw_chatbook.UI.Views.RAGSearch.search_handoff import (
    build_library_rag_evidence_bundle,
)

from .console_turn_preparation import (
    ConsolePreparationPauseKind,
    ConsolePreparationTransition,
    ConsoleTurnPreparation,
    ConsoleTurnPreparationState,
)

if TYPE_CHECKING:
    from .console_chat_controller import (
        ConsoleChatController,
        ConsolePreparationOutcome,
    )
    from .console_chat_models import ConsoleDispatchRecoveryState
    from .console_dispatch_checkpoint import ConsoleDispatchCheckpoint
    from .console_provider_gateway import ConsoleProviderStreamSignals
    from .console_turn_context import ConsoleTurnExecutionContext

#: TASK-33621.51: a paused search's error code -> the reason its "Send once
#: without Library" record keeps (the card already says it; the turn now too).
_BYPASS_REASONS = MappingProxyType(
    {
        "library_retrieval_timeout": "timed_out",
        "library_retrieval_stopped": "stopped",
        "library_retrieval_failed": "failed",
    }
)


def preparation_contribution(
    controller: ConsoleChatController,
    outcome: Literal["zero_matches", "bypassed", "evidence_sent"],
    preparation: ConsoleTurnPreparation,
    *,
    result_count: int = 0,
    bypass_reason: str | None = None,
    search_kind: str | None = None,
) -> LibraryPreparationContribution:
    """Build the bounded record the send's durable acceptance writes.

    Args:
        controller: The Console chat controller that prepared the send.
        outcome: What the Automatic Library search did for this send.
        preparation: The send's READY preparation.
        result_count: Evidence references the send carries (evidence only).
        bypass_reason: Why a bypassed send's search paused, when known.
        search_kind: ``"keyword"`` when the search fell back to keyword
            search without the RAG extras (TASK-34100.35).

    Returns:
        The contribution, owned by the send's USER message.
    """
    event = library_preparation_event_for_outcome(
        outcome,
        attempt_id=preparation.attempt_id,
        result_count=result_count,
        source_types=controller._frozen_rag_source_types(
            preparation.execution_context
        ),
        bypass_reason=bypass_reason,
        search_kind=search_kind,
    )
    assert event is not None
    return LibraryPreparationContribution(event=event)


def bypass_contribution(
    controller: ConsoleChatController, ready: ConsoleTurnPreparation
) -> LibraryPreparationContribution:
    """Record a "Send once without Library", keeping why its search paused.

    Args:
        controller: The Console chat controller holding the paused outcome.
        ready: The preparation the bypass has just moved to READY.

    Returns:
        A ``bypassed`` contribution; its reason is None for an unknown code.
    """
    paused = controller._preparation_outcomes.get(ready.preparation_id)
    reason = _BYPASS_REASONS.get(str(getattr(paused, "error_code", None) or ""))
    return preparation_contribution(
        controller, "bypassed", ready, bypass_reason=reason
    )


async def retry_searches_library(
    controller: ConsoleChatController,
    session_id: str,
    recovery: ConsoleDispatchRecoveryState,
) -> bool:
    """Whether the Retry of an Automatic turn searches, as the send could.

    A send never searches for a message that starts with ``/`` or ``$``, or for
    one with no text, so its Retry does not either. Nor does the Retry of a
    Regenerate or Edit & resend, which searched nothing (TASK-33621.195). Nor does the Retry of a turn
    sent by "Send once without Library" (TASK-33621.83): a saved turn's
    acceptance wrote that choice; a temporary chat's checkpoint holds it. A
    choice that cannot be read refuses the Retry, which must never search
    against it.

    Args:
        controller: The Console chat controller retrying the turn.
        session_id: The turn's session.
        recovery: The turn's claimed dispatch owner.

    Returns:
        True when the turn's Retry searches the Library.

    Raises:
        _DispatchRecoveryRefusal: The turn's record could not be read.
    """

    from .console_chat_controller import _DispatchRecoveryRefusal
    from .console_chat_models import (
        CONSOLE_DISPATCH_UNREADABLE_REASON,
        ConsoleDispatchRecoveryKind,
        ConsoleSubmissionOrigin,
    )
    from .console_pending_reply_checkpoint import is_pending_reply_checkpoint
    from .console_preparation_reads import run_preparation_read

    checkpoint = recovery.checkpoint
    if is_pending_reply_checkpoint(checkpoint):
        # TASK-33621.195 (owner decision 2026-11-30, "Send it exactly"): a
        # Regenerate or Edit & resend searched no Library, so its Retry
        # resends exactly the request it sent.
        return False
    if not controller._ordinary_library_text(
        controller.store.get_message(checkpoint.user_message_id).content,
        ConsoleSubmissionOrigin(checkpoint.origin),
        has_pending_attachment=False,  # decides nothing: only text is searched
    ):
        return False
    if recovery.kind in {
        ConsoleDispatchRecoveryKind.EPHEMERAL_ACCEPTED,
        ConsoleDispatchRecoveryKind.EPHEMERAL_DISPATCH_STARTED,
    }:
        return not checkpoint.library_bypassed
    database = getattr(controller.store.persistence, "db", None)

    def read() -> bool:
        return not any(
            decode_library_preparation_event(row.payload_json).outcome == "bypassed"
            for row in database.get_trajectory_rows(checkpoint.conversation_id)
            if row.event_kind == LIBRARY_PREPARATION_EVENT_KIND
            and row.message_id == checkpoint.user_message_id
        )

    try:
        if getattr(database, "is_memory_db", False):
            return read()  # its connection belongs to this thread
        from functools import partial

        from tldw_chatbook.Backup_Recovery.participants import run_finite_local_worker

        # The read opens the pool thread's ChaChaNotes connection; the finite
        # wrapper retires it so a backup's local pause can drain
        # (TASK-34100.16.1.5).
        return await run_preparation_read(
            partial(run_finite_local_worker, read),
            creator=controller,
            session_id=session_id,
            reads=controller._preparation_reads,
            require_current=lambda: None,
        )
    except Exception:  # noqa: BLE001 -- any unread choice refuses alike
        raise _DispatchRecoveryRefusal(CONSOLE_DISPATCH_UNREADABLE_REASON) from None


#: Retry Library records being written: the loop holds a task weakly.
_PENDING_RECORDS: set[asyncio.Task[None]] = set()


class RetryLibraryRecord:
    """Replace a Retry's turn record once its request goes out (TASK-33621.83).

    The owner decided on 2026-11-29 that the Retry of an Automatic turn
    searches the Library again, so the turn's outcome line must say what the
    Retry sent. The record is replaced when the gateway reports the Retry's
    request dispatched (``provider_dispatch_callback``), so a Retry that is
    never sent (a refused trace reservation, a Stop before dispatch) changes
    nothing. The write runs as a task of its own: a Stop of the Retry cannot
    cut it between its commit and the revision the outcome lines read. The
    projection keeps one record per turn, so the first send's is replaced,
    not added to.
    """

    def __init__(
        self,
        controller: ConsoleChatController,
        session_id: str,
        checkpoint: ConsoleDispatchCheckpoint,
        payload: str,
    ) -> None:
        self._controller = controller
        self._session_id = session_id
        self._user_id = checkpoint.user_message_id
        self._conversation_id = checkpoint.conversation_id
        self._payload = payload
        self._armed = False
        self._task: asyncio.Task[None] | None = None

    @classmethod
    def for_retry(
        cls,
        controller: ConsoleChatController,
        session_id: str,
        checkpoint: ConsoleDispatchCheckpoint,
        attempt_id: str,
        turn_context: ConsoleTurnExecutionContext,
        sent: int | None,
        search_kind: str | None = None,
    ) -> RetryLibraryRecord | None:
        """Build the record a Retry's search leaves, if it leaves one.

        Args:
            controller: The Console chat controller retrying the turn.
            session_id: The turn's session.
            checkpoint: The turn's dispatch checkpoint (its saved USER message).
            attempt_id: The Retry's Library attempt.
            turn_context: The Retry's frozen execution context.
            sent: Evidence references the Retry carries, or None when it did
                not search.
            search_kind: ``"keyword"`` when the Retry's search fell back to
                keyword search without the RAG extras (TASK-34100.35), so the
                replaced record keeps the mark.

        Returns:
            The record, or None when nothing is recorded (no search, or a
            temporary chat, whose turns have no saved record).
        """
        from tldw_chatbook.Chat.library_preparation import (
            encode_library_preparation_event,
        )

        if (
            sent is None
            or getattr(controller.store.persistence, "db", None) is None
            or controller.store.session_is_ephemeral(session_id)
        ):
            return None
        event = library_preparation_event_for_outcome(
            "evidence_sent" if sent else "zero_matches",
            attempt_id=attempt_id,
            result_count=sent,
            source_types=controller._frozen_rag_source_types(turn_context),
            search_kind=search_kind,
        )
        assert event is not None
        return cls(
            controller, session_id, checkpoint, encode_library_preparation_event(event)
        )

    def arm(self, signals: ConsoleProviderStreamSignals) -> Callable[[], Awaitable[None]]:
        """Return the Retry's ``before_provider_dispatch``.

        It runs after the Retry's capture wiring set its own dispatch report
        on ``signals`` and chains this record onto it, so both run each time
        a provider call goes out.

        Args:
            signals: The run signals the Retry streams with.

        Returns:
            The callback to pass as ``before_provider_dispatch``.
        """

        async def chain() -> None:
            if self._armed:
                return
            self._armed = True
            previous = signals.provider_dispatch_callback
            loop = asyncio.get_running_loop()

            def report() -> None:
                loop.call_soon_threadsafe(self._start)
                if previous is not None:
                    previous()

            signals.provider_dispatch_callback = report

        return chain

    def _start(self) -> None:
        if self._task is None:
            self._task = asyncio.get_running_loop().create_task(self._write())
            _PENDING_RECORDS.add(self._task)
            self._task.add_done_callback(_PENDING_RECORDS.discard)

    async def settle(self) -> None:
        """Wait for a record write the Retry started, if it started one."""
        if self._task is not None:
            await asyncio.shield(self._task)

    def _replace(self) -> None:
        database = self._controller.store.persistence.db
        with database.transaction(immediate=True) as conn:
            conn.execute(
                "DELETE FROM message_trajectory_metadata "
                "WHERE message_id = ? AND event_kind = ?",
                (self._user_id, LIBRARY_PREPARATION_EVENT_KIND),
            )
            conn.execute(
                "INSERT INTO message_trajectory_metadata("
                "message_id, conversation_id, turn_id, seq, event_kind, payload_json"
                ") SELECT ?, ?, ?, COALESCE(MAX(seq), 0) + 1, ?, ? "
                "FROM message_trajectory_metadata WHERE conversation_id = ?",
                (
                    self._user_id,
                    self._conversation_id,
                    self._user_id,
                    LIBRARY_PREPARATION_EVENT_KIND,
                    self._payload,
                    self._conversation_id,
                ),
            )

    async def _write(self) -> None:
        try:
            await self._controller._run_durable_db_call(self._replace)
        except Exception as error:  # noqa: BLE001 -- the request went out regardless
            logger.warning(
                "Console Retry Library record not replaced | exception_type={}",
                type(error).__name__,
            )
        finally:
            session = next(
                (
                    item
                    for item in self._controller.store.sessions()
                    if item.id == self._session_id
                ),
                None,
            )
            if session is not None:
                session.library_outcome_revision += 1  # the lines read it again


async def prepare_library_for_turn(
    controller: ConsoleChatController, preparation_id: str
) -> ConsolePreparationOutcome:
    """Run one frozen automatic retrieval attempt and CAS its result."""

    from .console_chat_controller import ConsolePreparationOutcome

    preparation = controller._preparation_by_id(preparation_id)
    if preparation is None:
        raise KeyError(preparation_id)
    if preparation.state is not ConsoleTurnPreparationState.PREPARING:
        existing = controller._preparation_outcomes.get(preparation_id)
        if existing is not None and existing.attempt_id == preparation.attempt_id:
            return existing
        return ConsolePreparationOutcome(
            preparation_id=preparation.preparation_id,
            attempt_id=preparation.attempt_id,
            state=preparation.state,
            evidence_bundle=None,
            contribution=None,
            error_code=None,
        )

    authority = preparation.execution_context.library_authority
    request = LibraryRagSearchRequest(
        query=preparation.executed_draft,
        source_types=controller._frozen_rag_source_types(preparation.execution_context),
        mode="rag",
        top_k=controller._frozen_rag_top_k(preparation.execution_context),
        include_citations=True,
        scope=controller._automatic_scope_for_authority(authority),
    )
    # TASK-33621.20: bounded, shown ("Searching Library…") and stoppable.
    from .console_library_search import automatic_search_outcome, outcome_search_kind

    result, error_code = await automatic_search_outcome(
        controller, preparation.session_id, request
    )
    results = tuple(getattr(result, "results", ()) or ()) if result else ()
    status = str(getattr(result, "status", "") or "") if result else ""
    if error_code is None and status not in {"ready", "empty"}:
        error_code = "library_retrieval_failed"
    bundle = None
    if error_code is None and results:
        try:
            bundle = build_library_rag_evidence_bundle(
                results, query=preparation.executed_draft
            )
        except Exception as exc:  # noqa: BLE001 -- TASK-58147: no Retry stays PREPARING
            logger.warning(
                "Console Library results unusable | exception_type={}",
                type(exc).__name__,
            )
            error_code = "library_retrieval_failed"
    if error_code is not None:
        logger.warning("Console Library preparation paused | error_code={}", error_code)
        paused = controller.store.compare_and_set_preparation(
            preparation.session_id,
            ConsolePreparationTransition(
                preparation_id=preparation.preparation_id,
                expected_state=ConsoleTurnPreparationState.PREPARING,
                new_state=ConsoleTurnPreparationState.PAUSED,
                pause_kind=ConsolePreparationPauseKind.RETRIEVAL,
                new_attempt_id=None,
            ),
        )
        current = paused or controller._preparation_by_id(preparation_id)
        if current is None:
            outcome = ConsolePreparationOutcome(
                preparation_id=preparation.preparation_id,
                attempt_id=preparation.attempt_id,
                state=ConsoleTurnPreparationState.CANCELLED,
                evidence_bundle=None,
                contribution=None,
                error_code=None,
            )
            return outcome
        outcome = ConsolePreparationOutcome(
            preparation_id=current.preparation_id,
            attempt_id=current.attempt_id,
            state=current.state,
            evidence_bundle=None,
            contribution=None,
            error_code=error_code if paused is not None else None,
        )
        controller._preparation_outcomes[preparation_id] = outcome
        return outcome

    ready = controller.store.compare_and_set_preparation(
        preparation.session_id,
        ConsolePreparationTransition(
            preparation_id=preparation.preparation_id,
            expected_state=ConsoleTurnPreparationState.PREPARING,
            new_state=ConsoleTurnPreparationState.READY,
            pause_kind=None,
            new_attempt_id=None,
        ),
    )
    current = ready or controller._preparation_by_id(preparation_id)
    if current is None:
        outcome = ConsolePreparationOutcome(
            preparation_id=preparation.preparation_id,
            attempt_id=preparation.attempt_id,
            state=ConsoleTurnPreparationState.CANCELLED,
            evidence_bundle=None,
            contribution=None,
            error_code=None,
        )
        return outcome
    # TASK-33621.51: every completed search leaves a record on the turn: how
    # many evidence references it sent, or that it found none.
    sent = len(bundle.references) if bundle is not None else 0
    contribution = (
        preparation_contribution(
            controller,
            "evidence_sent" if sent else "zero_matches",
            current,
            result_count=sent,
            # TASK-34100.35: the turn says a keyword fallback ran.
            search_kind=outcome_search_kind(result),
        )
        if ready is not None
        else None
    )
    outcome = ConsolePreparationOutcome(
        preparation_id=current.preparation_id,
        attempt_id=current.attempt_id,
        state=current.state,
        evidence_bundle=bundle if ready is not None else None,
        contribution=contribution,
        error_code=None,
    )
    controller._preparation_outcomes[preparation_id] = outcome
    return outcome
