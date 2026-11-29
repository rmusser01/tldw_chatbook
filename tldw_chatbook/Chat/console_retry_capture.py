"""Capture-On dispatch for Retry, Retry anyway and Retry response.

ADR-337 amendment 2026-11-29 (owner-approved; TASK-42555, TASK-33621.171). A
Retry used to dispatch with no turn preparation, so it was sent with Capture
Off whatever the chat's policy, and later captured messages could stop at the
trace card. It is now traced as a new run of its turn: it freezes the
Capture-On request an action does (:mod:`console_action_capture`), on the RETRY
route. A shape the trace cannot record is refused with copy before anything
changes; a refusal before dispatch sends nothing and leaves the failed reply,
or the recovery card, as it was.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING, Any

from tldw_chatbook.Chat.console_action_capture import (
    ACTION_NOT_SENT_COPY,
    MIXIN_UNAVAILABLE_COPY,
    TEMPORARY_CAPTURE_COPY,
    TRACE_REFUSED_COPY,
    HookContextRow,
    _capture_mode,
    _dispatch_may_have_started,
    _fail_unsent,
    _freeze_request,
    _settle_hook_row,
    _settle_refused_call,
    _show_hook_row,
    _since,
    _stream_uncaptured,
    _turn_undo,
    _use_up_next_send_choice,
    _withhold_hook_context,
    saved_rows,
    turn_user_id,
)
from tldw_chatbook.Chat.console_trace_provenance import (
    ConsoleTraceCaptureMode,
    TraceProvenancePersistenceError,
)

if TYPE_CHECKING:
    from tldw_chatbook.Chat.console_chat_controller import (
        ConsoleChatController,
        ConsoleSubmitResult,
    )


def retry_capture_refusal(
    controller: ConsoleChatController,
    session_id: str,
    assistant_message_id: str,
    *,
    prefill: str | None = None,
    hook_rows: Sequence[object] = (),
) -> str | None:
    """Return refusal copy for a Retry the trace cannot record, if any.

    Args:
        controller: The Console controller.
        session_id: The retried reply's chat.
        assistant_message_id: The retried reply.
        prefill: The chat's pinned response prefill, which the Retry sends.
        hook_rows: What the prompt hooks added to this Retry's request. A
            UserPromptSubmit hook's context is withheld instead.

    Returns:
        None when the Retry may be sent: with Capture Off, or captured.
    """
    from tldw_chatbook.Chat.console_chat_models import ConsoleMessageRole

    mode, _snapshot = _capture_mode(controller, session_id)
    if mode is ConsoleTraceCaptureMode.CAPTURE_OFF:
        return None
    if controller.store.session_is_ephemeral(session_id):
        return TEMPORARY_CAPTURE_COPY
    rows = controller.store.messages_for_session(session_id)
    position = next(i for i, row in enumerate(rows) if row.id == assistant_message_id)
    if (
        # A captured send with a pinned prefill stops at its second message
        # (TASK-42583).
        prefill
        # Its request leaves out the turns after it (TASK-42586).
        or any(row.role is ConsoleMessageRole.USER for row in rows[position + 1 :])
        # A call belongs to a saved user turn.
        or not any(row.role is ConsoleMessageRole.USER for row in rows[:position])
        # A plugin hook's input rows, which a new send cannot trace either.
        or any(not isinstance(row, HookContextRow) for row in hook_rows)
    ):
        return ACTION_NOT_SENT_COPY
    return None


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
    controller: ConsoleChatController, session_id: str, before: Any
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
    controller._set_run_state(
        ConsoleRunState.blocked(ACTION_NOT_SENT_COPY), session_id=session_id
    )
    return ConsoleSubmitResult(
        False,
        False,
        ACTION_NOT_SENT_COPY,
        session_id=session_id,
        terminal_status=ConsoleRunStatus.BLOCKED,
    )


async def stream_retry(
    controller: ConsoleChatController,
    *,
    trace_source_messages: Sequence[Any] | None = None,
    **stream: Any,
) -> ConsoleSubmitResult:
    """Stream a Retry's reply, traced under Capture On as a run of its turn.

    Args:
        controller: The Console controller dispatching the Retry.
        trace_source_messages: The saved rows a Retry of a failed reply read,
            before transforms. None for Retry anyway or a rebuilt Retry
            response, whose saved rows are read here: their request may
            already carry what its Library search found.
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
    from tldw_chatbook.Chat.console_trace_errors import TraceCallPersistenceError

    turn_context = stream["turn_context"]
    session_id = turn_context.session_id
    assistant_id = stream["assistant_message_id"]
    mode, snapshot = _capture_mode(controller, session_id)
    if mode is ConsoleTraceCaptureMode.CAPTURE_OFF:
        # It follows the chat's capture mode, so it uses up a one-time choice.
        _use_up_next_send_choice(controller, session_id, snapshot)
        return await _stream_uncaptured(controller, stream)
    recovering = trace_source_messages is None
    user_id = turn_user_id(controller, session_id, assistant_id)
    before = controller.store.get_message(assistant_id)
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

    hook_row: str | None = None

    def fail_stopped() -> ConsoleSubmitResult:
        _use_up_next_send_choice(controller, session_id, snapshot)
        return _fail_unsent(controller, session_id, assistant_id, undo.kept_copy)

    def refused(exc: Exception | None = None) -> ConsoleSubmitResult:
        _settle_refused_call(controller, undo, exc)
        if _since(controller, undo, dispatched=True):
            # An earlier call of this Retry's run was sent.
            return fail_stopped()
        if recovering:
            controller._preflight_block_copies[assistant_id] = undo.copy
            raise exc or TraceCallPersistenceError(reservation_status="not_established")
        unsent = _keep_failed_reply(controller, session_id, before)
        _settle_hook_row(controller, hook_row, unsent)
        return unsent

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
        context = _withhold_hook_context(stream)
        provider_messages, request = _freeze_request(
            controller,
            snapshot,
            stream,
            user_id=user_id,
            trace_source_messages=trace_source_messages,
        )
        hook_row = _show_hook_row(
            controller, session_id, assistant_id, context, withheld=True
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
    result = None
    try:
        result = await controller._stream_assistant_response(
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
        if not _dispatch_may_have_started(exc):
            return refused(exc)
        if recovering:
            raise  # its delivery is unknown: the card stays
        return fail_stopped()
    except BaseException:
        _use_up_next_send_choice(controller, session_id, snapshot)
        raise
    finally:
        _settle_hook_row(controller, hook_row, result)
    _use_up_next_send_choice(controller, session_id, snapshot)
    return result


__all__ = ["retry_capture_refusal", "stream_retry"]
