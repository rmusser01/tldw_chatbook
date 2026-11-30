"""Frozen Library preparation delegated from the size-governed controller."""

from __future__ import annotations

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
) -> LibraryPreparationContribution:
    """Build the bounded record the send's durable acceptance writes.

    Args:
        controller: The Console chat controller that prepared the send.
        outcome: What the Automatic Library search did for this send.
        preparation: The send's READY preparation.
        result_count: Evidence references the send carries (evidence only).
        bypass_reason: Why a bypassed send's search paused, when known.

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
    one with no text, so its Retry does not either. Nor does the Retry of a turn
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
    from .console_preparation_reads import run_preparation_read

    checkpoint = recovery.checkpoint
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
        return await run_preparation_read(
            read,
            creator=controller,
            session_id=session_id,
            reads=controller._preparation_reads,
            require_current=lambda: None,
        )
    except Exception:  # noqa: BLE001 -- any unread choice refuses alike
        raise _DispatchRecoveryRefusal(CONSOLE_DISPATCH_UNREADABLE_REASON) from None


def retry_record_writer(
    controller: ConsoleChatController,
    session_id: str,
    checkpoint: object,
    attempt_id: str,
    turn_context: object,
    sent: int | None,
):
    """Return what a Retry's request does to its turn's record when it goes out.

    TASK-33621.83 (owner decision 2026-11-29): the Retry of an Automatic turn
    searches the Library again, so its turn's outcome line must say what the
    Retry sent, not what the first send did. The record is replaced as the
    Retry's request starts out (``before_provider_dispatch``), so a Retry
    refused while it prepares changes nothing; the projection keeps one
    record per turn, so the first send's is replaced, not added to.

    Args:
        controller: The Console chat controller retrying the turn.
        session_id: The turn's session.
        checkpoint: The turn's dispatch checkpoint (its saved USER message).
        attempt_id: The Retry's Library attempt.
        turn_context: The Retry's frozen execution context.
        sent: Evidence references the Retry carries, or None when it did not
            search.

    Returns:
        An awaitable callback, or None when nothing is recorded (no search,
        or a temporary chat, whose turns have no saved record).
    """
    from tldw_chatbook.Chat.library_preparation import (
        encode_library_preparation_event,
    )

    database = getattr(controller.store.persistence, "db", None)
    if sent is None or database is None or controller.store.session_is_ephemeral(
        session_id
    ):
        return None
    payload = encode_library_preparation_event(
        library_preparation_event_for_outcome(
            "evidence_sent" if sent else "zero_matches",
            attempt_id=attempt_id,
            result_count=sent,
            source_types=controller._frozen_rag_source_types(turn_context),
        )
    )
    user_id, conversation_id = checkpoint.user_message_id, checkpoint.conversation_id

    def replace() -> None:
        with database.transaction(immediate=True) as conn:
            conn.execute(
                "DELETE FROM message_trajectory_metadata "
                "WHERE message_id = ? AND event_kind = ?",
                (user_id, LIBRARY_PREPARATION_EVENT_KIND),
            )
            conn.execute(
                "INSERT INTO message_trajectory_metadata("
                "message_id, conversation_id, turn_id, seq, event_kind, payload_json"
                ") SELECT ?, ?, ?, COALESCE(MAX(seq), 0) + 1, ?, ? "
                "FROM message_trajectory_metadata WHERE conversation_id = ?",
                (
                    user_id,
                    conversation_id,
                    user_id,
                    LIBRARY_PREPARATION_EVENT_KIND,
                    payload,
                    conversation_id,
                ),
            )

    async def record() -> None:
        try:
            await controller._run_durable_db_call(replace)
        except Exception as error:  # noqa: BLE001 -- the request goes out regardless
            logger.warning(
                "Console Retry Library record not replaced | exception_type={}",
                type(error).__name__,
            )
            return
        session = next(
            (item for item in controller.store.sessions() if item.id == session_id),
            None,
        )
        if session is not None:
            session.library_outcome_revision += 1  # the lines read it again

    return record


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
    from .console_library_search import automatic_search_outcome

    result, error_code = await automatic_search_outcome(
        controller, preparation.session_id, request
    )
    results = tuple(getattr(result, "results", ()) or ()) if result else ()
    status = str(getattr(result, "status", "") or "") if result else ""
    if error_code is None and status not in {"ready", "empty"}:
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

    bundle = (
        build_library_rag_evidence_bundle(
            results,
            query=preparation.executed_draft,
        )
        if results
        else None
    )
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
