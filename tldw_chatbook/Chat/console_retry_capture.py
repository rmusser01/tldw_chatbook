"""Capture-On dispatch for Retry, Retry anyway and Retry response.

ADR-337 amendment 2026-11-29 (owner-approved; TASK-42555, TASK-33621.171). A
Retry used to dispatch with no turn preparation, so it was sent with Capture
Off whatever the chat's policy, and later captured messages could stop at the
trace card. It is now traced as a new run of its turn: it freezes the
Capture-On request an action does (:mod:`console_action_capture`), on the RETRY
route. A shape the trace cannot record is refused with copy before anything
changes; a refusal before dispatch sends nothing, leaves the failed reply as it
was and brings its recovery card back as it was (TASK-33621.209).
"""

from __future__ import annotations

import asyncio
import re
from collections.abc import Awaitable, Callable, Sequence
from dataclasses import replace
from typing import TYPE_CHECKING, Any

from tldw_chatbook.Chat import console_action_capture
from tldw_chatbook.Chat.console_action_capture import (
    ACTION_NOT_SENT_COPY,
    MIXIN_UNAVAILABLE_COPY,
    TEMPORARY_CAPTURE_COPY,
    TRACE_REFUSED_COPY,
    HookContextRow,
    _dispatch_may_have_started,
    _fail_unsent,
    _freeze_request,
    _holds_nothing,
    _hook_context,
    _OnceSent,
    _settle_refused_call,
    _since,
    _stream_uncaptured,
    _turn_undo,
    saved_rows,
    turn_user_id,
)
from tldw_chatbook.Chat.console_dispatch_checkpoint import (
    ConsoleDispatchCheckpointState,
)
from tldw_chatbook.Chat.console_trace_errors import TraceCallPersistenceError
from tldw_chatbook.Chat.console_trace_provenance import (
    ConsoleTraceCaptureMode,
    TraceProvenancePersistenceError,
)

if TYPE_CHECKING:
    from tldw_chatbook.Chat.console_chat_controller import (
        ConsoleChatController,
        ConsoleSubmitResult,
    )


_DISPATCH_IDENTIFIER_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9._:-]{0,199}\Z", re.ASCII)


def retry_checkpoint_cas_completed(
    controller: ConsoleChatController,
    session_id: str,
    claimed: Any,
    *,
    expected_attempt_id: str | None,
) -> bool:
    """Detect an exact Retry CAS even if a local wrapper raises afterward."""

    before = claimed.checkpoint
    current = controller.store.dispatch_recovery_for_session(session_id)
    after = current.checkpoint if current is not None else None
    if (
        before is None
        or after is None
        or current.assistant_message_id != claimed.assistant_message_id
        or before.state
        not in {
            ConsoleDispatchCheckpointState.ACCEPTED,
            ConsoleDispatchCheckpointState.DISPATCH_STARTED,
        }
        or type(expected_attempt_id) is not str
        or _DISPATCH_IDENTIFIER_RE.fullmatch(expected_attempt_id) is None
        or expected_attempt_id == before.attempt_id
    ):
        return False

    def step(checkpoint: Any, state: Any) -> Any:
        return replace(
            checkpoint,
            state=state,
            checkpoint_revision=checkpoint.checkpoint_revision + 1,
            assistant_message_version=checkpoint.assistant_message_version + 1,
        )

    started = ConsoleDispatchCheckpointState.DISPATCH_STARTED
    moved = replace(before, attempt_id=expected_attempt_id)
    if before.state is started:
        return after == step(moved, started)
    # ADR-079 (2026-11-30): a Retry response's press rotates its attempt and
    # its request going out starts it; its own mix-in save marks the row.
    authority = replace(before.frozen_authority, attempt_id=expected_attempt_id)
    rotated = step(replace(moved, frozen_authority=authority), before.state)
    after = replace(
        after, mixin_snapshot_schema_version=rotated.mixin_snapshot_schema_version
    )
    return after in (rotated, step(rotated, started))


class ProviderEntryGate:
    """A Retry's start, run once on the controller's loop as its request goes out.

    ADR-079 and its 2026-11-30 amendment (owner decision 14). The gateway runs
    it after the trace's dispatch commit, before the adapter; on the agent
    path its own run's calls carry it until one runs it. Every exit of its
    press, a rebuilt or a held one, marks it ``refused``, and an unstarted
    gate checks that on the controller's loop, so an agent worker that
    outlives its press never starts or sends (TASK-33621.209 review round 2;
    Retry anyway, whose gate writes nothing, TASK-33621.225; a held Retry
    response, TASK-33621.223). Once started, the run's later calls go out
    (review round 3). ``then`` runs once it has started: a Retry's Library
    record (TASK-33621.83), armed only once the request may have gone out. A
    held Retry response's ``start`` is its move to dispatch_started, which
    refuses itself when its own write fails. ``reply``: the pressed card's
    reply, whose Send without compacting offer ends as ``start`` begins and
    comes back if ``start`` fails (TASK-46522); every recovery press reaches
    the provider through a gate.
    """

    at_provider_entry = True

    def __init__(
        self,
        start: Callable[[], Awaitable[None]] | None = None,
        *,
        then: Callable[[], Awaitable[None]] | None = None,
        reply: str | None = None,
    ):
        self._start, self._then, self._reply = start, then, reply
        self._loop = asyncio.get_running_loop()
        self._written = self.refused = False

    async def __call__(self) -> None:
        if self._written:  # started: the run's later calls go out (review round 3)
            return
        if asyncio.get_running_loop() is not self._loop:  # the agent bridge's
            if not self._loop.is_running():
                raise RuntimeError("The Console stopped before provider entry.")
            future = asyncio.run_coroutine_threadsafe(self(), self._loop)
            return await asyncio.wrap_future(future)
        # Unstarted, and its press ended (review round 2) or its write was
        # refused. The press marks it on this loop, so the two never interleave.
        if self.refused:
            raise TraceCallPersistenceError(reservation_status="not_established")
        offered = False
        if self._reply is not None:  # its request may go out from here on
            from tldw_chatbook.Chat import console_predispatch_block as offer

            offered = offer.forget_threshold_stop(self._reply)
        try:
            if self._start is not None:
                await self._start()
        except Exception:
            # Its start failed: nothing went out, so the card keeps the offer,
            # even when the write committed before the failure and the card
            # now reads delivery unknown. A ``then`` that raises below (the
            # Library record's arm) leaves it ended: conservative.
            if offered:
                offer.restore_threshold_stop(self._reply)
            raise
        if self.refused:  # its press ended while it started (review round 3)
            raise TraceCallPersistenceError(reservation_status="not_established")
        self._written = True
        if self._then is not None:
            await self._then()

    @property
    def started(self) -> bool:
        """Whether its start finished, so its run's calls may go out."""
        return self._written


class RetryDispatchCheckpoint(ProviderEntryGate):
    """A Retry response's move to ``dispatch_started``, as its request goes out.

    The press only rotates the accepted checkpoint's attempt, which the mix-in
    attempt save and the trace's call binding need. A Retry response that
    stops before its request goes out (the trace refused it, its task was
    cancelled) keeps an accepted card that offers Retry response
    (TASK-33621.209). The write names its own press's attempt.
    """

    def __init__(
        self,
        store: Any,
        session_id: str,
        reply_id: str,
        attempt_id: str,
        *,
        then: Callable[[], Awaitable[None]] | None = None,
    ):
        async def start() -> None:
            if (
                store.transition_dispatch_recovery_for_retry(
                    session_id,
                    assistant_message_id=reply_id,
                    new_attempt_id=attempt_id,
                    expected_attempt_id=attempt_id,  # its own press's, not later
                )
                is None
            ):
                # The checkpoint changed under it (a later press rotated it, or
                # another writer): nothing went out. Both reply paths hand a
                # trace refusal back, and stream_retry passes it on (review A-m1).
                self.refused = True
                raise TraceCallPersistenceError(reservation_status="not_established")

        super().__init__(start, then=then, reply=reply_id)


def held_entry_gate(
    enter: Callable[[], Awaitable[None]], reply: str
) -> ProviderEntryGate:
    """A held Retry response's gate: its start is ``enter``, the move to
    ``dispatch_started``, which refuses itself when its own write fails.

    Moved from ``resume_durable_postcommit`` (TASK-46522); behaviour unchanged.

    Args:
        enter: The accepted turn's provider-entry checkpoint write.
        reply: The pressed card's reply.

    Returns:
        The gate the press's request goes out through.
    """

    async def start() -> None:
        try:
            await enter()
        except Exception:
            # Its own write failed: nothing went out (review round 1).
            gate.refused = True
            raise TraceCallPersistenceError(
                reservation_status="not_established"
            ) from None

    gate = ProviderEntryGate(start, reply=reply)
    return gate


def freeze_retry_capture(
    controller: ConsoleChatController,
    session_id: str,
    assistant_message_id: str,
    *,
    prefill: str | None = None,
    hook_rows: Sequence[object] = (),
) -> tuple[tuple[ConsoleTraceCaptureMode, Any], str | None]:
    """Freeze a Retry's capture mode at its press and check its shape.

    Args:
        controller: The Console controller.
        session_id: The retried reply's chat.
        assistant_message_id: The retried reply.
        prefill: The chat's pinned response prefill, which the Retry sends.
        hook_rows: What the prompt hooks added to this Retry's request. A
            UserPromptSubmit hook's context row is sent and captured
            (TASK-33620.1.18.1.9); any other row refuses the Retry.

    Returns:
        The frozen mode, which :func:`stream_retry` dispatches with, and
        refusal copy when the trace cannot record the Retry. The copy is None
        when it may be sent: with Capture Off, or captured.
    """
    from tldw_chatbook.Chat.console_chat_models import ConsoleMessageRole

    capture = console_action_capture._capture_mode(controller, session_id)
    if capture[0] is ConsoleTraceCaptureMode.CAPTURE_OFF:
        return capture, None
    if controller.store.session_is_ephemeral(session_id):
        return capture, TEMPORARY_CAPTURE_COPY
    rows = controller.store.messages_for_session(session_id)
    position = next(i for i, row in enumerate(rows) if row.id == assistant_message_id)
    if (
        # A captured send with a pinned prefill stops at its second message
        # (TASK-42583).
        prefill
        # Its request leaves out what comes after it (TASK-42586).
        or _goes_on(controller, session_id, assistant_message_id)
        # A call belongs to a saved user turn.
        or not any(row.role is ConsoleMessageRole.USER for row in rows[:position])
        # A plugin hook's input rows, which a new send cannot trace either.
        or any(not isinstance(row, HookContextRow) for row in hook_rows)
    ):
        return capture, ACTION_NOT_SENT_COPY
    return capture, None


def _goes_on(controller: ConsoleChatController, session_id: str, reply_id: str) -> bool:
    """Whether the active branch has a later message after the reply."""
    from tldw_chatbook.Chat.console_chat_models import ConsoleMessageRole

    rows = controller.store.messages_for_session(session_id)
    position = next(i for i, row in enumerate(rows) if row.id == reply_id)
    return any(
        row.role is ConsoleMessageRole.USER or _answered(controller, row)
        for row in rows[position + 1 :]
    )


def _answered(controller: ConsoleChatController, row: Any) -> bool:
    """Whether a row is a reply that did not fail and holds something."""
    from tldw_chatbook.Chat.console_chat_models import ConsoleMessageRole

    return (
        row.role is ConsoleMessageRole.ASSISTANT
        and "failed" not in (row.status, row.assistant_generation_state)
        and not _holds_nothing(controller, row.id)
    )


def _close_replaced_calls(
    persistence: Any, conversation_id: str | None, turn_id: str | None
) -> None:
    """Close the turn's killed calls: the user confirmed sending it again."""
    from datetime import datetime, timezone

    from tldw_chatbook.Chat.console_trace_settlement import (
        ConsoleTraceSettlementCoordinator,
    )

    if conversation_id is not None and turn_id is not None:
        ConsoleTraceSettlementCoordinator(
            persistence.console_trace_repository
        ).close_unknown_deliveries(
            persistence.db,
            conversation_id=conversation_id,
            turn_id=turn_id,
            occurred_at=datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
        )


def _keep_failed_reply(
    controller: ConsoleChatController,
    session_id: str,
    before: Any,
    copy: str = ACTION_NOT_SENT_COPY,
) -> ConsoleSubmitResult:
    """Put back the failed reply of a Retry that was not sent."""
    from loguru import logger

    from tldw_chatbook.Chat.console_chat_controller import (
        ConsoleRunState,
        ConsoleRunStatus,
        ConsoleSubmitResult,
    )

    store = controller.store
    try:
        if store.get_message(before.id).status != "failed":
            try:  # The agent path cleared the row for the Retry's reply.
                if before.content:
                    store.append_stream_chunk(before.id, before.content)
                if before.thinking is not None:
                    store.replace_message_thinking(before.id, before.thinking)
            finally:
                store.mark_message_failed(before.id)
    except KeyError:
        return controller._session_closed_result(session_id=session_id)
    except Exception as error:  # noqa: BLE001 -- settle the run whatever failed
        logger.bind(error_type=type(error).__name__).warning("retry_reply_not_restored")
    controller._set_run_state(ConsoleRunState.blocked(copy), session_id=session_id)
    return ConsoleSubmitResult(
        False,
        False,
        copy,
        session_id=session_id,
        terminal_status=ConsoleRunStatus.BLOCKED,
    )


async def stream_retry(
    controller: ConsoleChatController,
    *,
    capture: tuple[ConsoleTraceCaptureMode, Any],
    trace_source_messages: Sequence[Any] | None = None,
    notes: Sequence[str] = (),
    **stream: Any,
) -> ConsoleSubmitResult:
    """Stream a Retry's reply, traced under Capture On as a run of its turn.

    Args:
        controller: The Console controller dispatching the Retry.
        capture: The capture mode frozen at the press, as a send freezes its
            own, so a policy changed while the Retry prepares does not count.
        trace_source_messages: The saved rows a Retry of a failed reply read,
            before transforms. None for Retry anyway or a rebuilt Retry
            response, whose saved rows are read here: their request may
            already carry what its Library search found.
        notes: Skipped-skill notes, shown once the request goes out.
        **stream: The Retry's ``_stream_assistant_response`` arguments.

    Returns:
        The stream's result. A Retry of a failed reply that the trace refused
        before dispatch is not accepted and keeps its failed reply.

    Raises:
        TraceCallPersistenceError: When the trace refuses a Retry anyway or
            Retry response before dispatch; the caller puts its card back.
    """
    from tldw_chatbook.Chat.console_prompt_mixin_models import (
        MixinSnapshotUnavailableError,
    )

    turn_context = stream["turn_context"]
    session_id = turn_context.session_id
    assistant_id = stream["assistant_message_id"]
    recovering = trace_source_messages is None
    mode, snapshot = capture
    try:
        before = controller.store.get_message(assistant_id)
        path = controller.store.active_path_message_ids(session_id)
    except KeyError:
        return controller._session_closed_result(session_id=session_id)
    if assistant_id not in path or (
        # The trace relies on the press's check. A pending card lets no message
        # or branch switch in, and its Retry's attempt is saved already.
        not recovering
        and mode is ConsoleTraceCaptureMode.CAPTURE_ON
        and _goes_on(controller, session_id, assistant_id)
    ):
        # The branch was switched while the Retry prepared.
        from tldw_chatbook.Chat.console_turn_resend import TURN_CHANGED_COPY

        return _keep_failed_reply(controller, session_id, before, TURN_CHANGED_COPY)
    if mode is ConsoleTraceCaptureMode.CAPTURE_OFF:
        if getattr(stream.get("before_provider_dispatch"), "at_provider_entry", False):
            # A refused start comes back on the agent path too (review round 2).
            stream = stream | {"propagate_trace_call_persistence_errors": True}
        return await _stream_uncaptured(controller, stream, snapshot, notes)
    user_id = turn_user_id(controller, session_id, assistant_id)
    undo = _turn_undo(
        controller,
        session_id,
        user_id,
        root_id=assistant_id,
        previous_leaf_id=None,
        note_ids=(),
        copy=ACTION_NOT_SENT_COPY,
        kept_copy=TRACE_REFUSED_COPY,
    )

    def fail_stopped() -> ConsoleSubmitResult:
        return _fail_unsent(
            controller,
            session_id,
            assistant_id,
            undo.kept_copy,
            recovering=recovering,
        )

    def refused(exc: Exception | None = None) -> ConsoleSubmitResult:
        _settle_refused_call(controller, undo, exc)
        if _since(controller, undo, dispatched=True):
            # An earlier call of this Retry's run was sent.
            return fail_stopped()
        if recovering:
            controller._preflight_block_copies[assistant_id] = undo.copy
            raise exc or TraceCallPersistenceError(reservation_status="not_established")
        return _keep_failed_reply(controller, session_id, before)

    try:
        if recovering:
            await controller._run_durable_db_call(
                _close_replaced_calls,
                controller.store.persistence,
                undo.conversation_id,
                undo.turn_id,
            )
            trace_source_messages = saved_rows(
                controller._provider_messages_for_session(
                    session_id,
                    before_message_id=assistant_id,
                    annotate_ids=True,
                    turn_context=turn_context,
                )
            )
        context = _hook_context(stream)
        provider_messages, request = _freeze_request(
            controller,
            snapshot,
            stream,
            user_id=user_id,
            trace_source_messages=trace_source_messages,
        )
        once = _OnceSent(
            controller, stream, snapshot, context=context, notes=notes
        )
    except MixinSnapshotUnavailableError:
        # As the reply path refuses its own composition; nothing was sent.
        return controller._block_context_preflight(
            session_id=session_id,
            assistant_message_id=assistant_id,
            visible_copy=MIXIN_UNAVAILABLE_COPY,
        )
    except Exception as exc:  # noqa: BLE001 -- a normal send refuses the same way
        from loguru import logger

        logger.bind(error_type=type(exc).__name__).warning("retry_trace_request_failed")
        return refused()
    try:
        return await controller._stream_assistant_response(
            **(stream | {"provider_messages": provider_messages}),
            capture_mode_override=mode,
            trace_request=request,
            # The agent path raises a refused call's error instead of settling
            # it, so a refusal before dispatch keeps the reply or the card.
            propagate_trace_call_persistence_errors=True,
        )
    except TraceProvenancePersistenceError:
        return refused()
    except TraceCallPersistenceError as exc:
        if getattr(stream.get("before_provider_dispatch"), "refused", False):
            raise  # its start was refused: nothing went out, the card comes back
        if not _dispatch_may_have_started(exc):
            return refused(exc)
        once.use_up_choice()
        if recovering:
            raise  # its delivery is unknown: the card stays
        return fail_stopped()


def keep_unsent_recovery_card(
    self, gate, session_id: str, assistant_message_id: str, visible_copy: str
) -> None:
    """Raise so a recovery Retry's card stays when its run failed before entry.

    A Retry's request that never reached provider entry (its start gate never
    ran) sent nothing, so a recovery card offering that Retry keeps its card
    and checkpoint; only a settled turn deletes them (TASK-33621.235; ADR-079,
    owner decision 14). A Retry whose request went out, or a reply with no
    card, returns and fails as before.
    """
    if not getattr(gate, "at_provider_entry", False) or gate.started:
        return
    card = self.store.dispatch_recovery_for_session(session_id)
    if (
        card is not None
        and card.recovery_needed
        and card.assistant_message_id == assistant_message_id
    ):
        self._block_context_preflight(  # raises for a card
            session_id=session_id,
            assistant_message_id=assistant_message_id,
            visible_copy=visible_copy,
        )


__all__ = [
    "ProviderEntryGate",
    "RetryDispatchCheckpoint",
    "freeze_retry_capture",
    "held_entry_gate",
    "keep_unsent_recovery_card",
    "stream_retry",
]
