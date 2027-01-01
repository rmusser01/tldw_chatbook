"""Settle a Stop pressed while the agent reply sets up (TASK-33621.22).

Between "console agent reply start" and the provider call, the agent reply
composes its tools (the row reads "Connecting tools…"), waits for trace
maintenance, moves the durable dispatch checkpoint from ACCEPTED to
DISPATCH_STARTED and builds the profile tools. Stop cancels the reply's task.
Only two places used to settle that cancellation: the bridge call after this
window and the checkpoint move itself. A Stop anywhere else raised a bare
``CancelledError`` out of the reply. The stream wrapper then retired the run's
cancel event, so the accepted turn's handler took the Stop for a failure, and
the turn's preparation kept the tab's send slot. Every later send was refused
("Draft or chat changed; Send again.") until restart.

:class:`PreProviderSetupStop` wraps the window. While it is open,
``stop_active_run`` leaves settlement to it, as it already did while the
checkpoint move drains: settling an ACCEPTED durable checkpoint synchronously
fails closed and showed "Response recovery failed". An explicit lifecycle cancellation (Stop, close or shutdown sets the run's
own cancel event) is suppressed at the window's edge, and :meth:`settle`
records it as Stopped. Only user Stop earns the transcript marker:

* An ACCEPTED durable checkpoint settles directly as stopped, through the
  store's accepted-turn settlement, so no provider dispatch is invented.
* Any other row settles through ``_mark_stream_stopped``, as a Stop during the
  checkpoint move does. A Retry (or a variant) enters the window with its row
  still showing the previous outcome, a failed reply, until the reply prepares
  it for the new attempt; a Stop before that leaves the row as it was, so Retry
  is offered again, and still stops the run.

A settlement that cannot complete raises ``ConsoleDispatchSettlementError``, and
the accepted-turn handler retains the turn for recovery. Any other cancellation
propagates unchanged.
"""

from __future__ import annotations

import asyncio
import threading
from contextlib import ExitStack
from functools import partial
from types import TracebackType
from typing import TYPE_CHECKING, Any

from loguru import logger

from tldw_chatbook.Provider_Contract.thinking_blocks import read_thinking_blocks_json
from tldw_chatbook.Utils.persistent_diagnostics import persist_failure

from .console_chat_models import (
    ConsoleDispatchRecoveryKind,
    ConsoleMessageRole,
    ConsoleRunState,
    ConsoleRunStatus,
    ConsoleSubmissionOrigin,
)

if TYPE_CHECKING:
    from .console_chat_controller import ConsoleSubmitResult

#: The run-state copy every other agent-reply Stop shows.
STOPPED_COPY = "Response stopped."
#: The transcript record an explicit user Stop leaves (TASK-337 AC3).
USER_STOP_RECORD = "Response stopped by user."
#: Beside it when the database refused to save the stopped reply.
STOP_NOT_SAVED_COPY = (
    "The stopped reply could not be saved yet. Your next message tries again."
)
#: When it cannot be, because another writer changed or deleted that row first.
STOP_CHANGED_COPY = (
    "The stopped reply was not saved: it was changed elsewhere. That version is kept."
)
STOP_DELETED_COPY = (
    "The stopped reply was not saved: it was deleted elsewhere. "
    "Close and reopen this chat to go on."
)


class AcceptedStopAuthority:
    """Snapshot publication authority without extending a native lease."""

    def __init__(self, controller: Any, session_id: str) -> None:
        self.store = controller.store
        self.persistence = self.store.persistence
        self.database = getattr(self.persistence, "db", None)
        self.session = next(
            (row for row in self.store.sessions() if row.id == session_id), None
        )

    def _same_owners(self, controller: Any) -> bool:
        """The snapshotted store, persistence and database still own the controller."""
        return (
            controller.store is self.store
            and self.store.persistence is self.persistence
            and getattr(self.persistence, "db", None) is self.database
            and self.session is not None
        )

    def is_current(self, controller: Any) -> bool:
        return self._same_owners(controller) and any(
            row is self.session for row in self.store.sessions()
        )

    def closed_in_place(self, controller: Any) -> bool:
        """Return whether the session was closed, with no successor owner.

        The same store, persistence and database still own the controller,
        and no session with this id remains, so a closed-session result can
        reach no successor (TASK-39138).
        """
        return self._same_owners(controller) and all(
            row.id != self.session.id for row in self.store.sessions()
        )

    def live_ephemeral_acceptance(
        self, preparation: Any, recovery: Any, assistant_id: str
    ) -> bool:
        """Prove this exact process-local acceptance still owns terminalization."""
        from .console_dispatch_checkpoint import ConsoleDispatchCheckpointState
        from .console_turn_preparation import ConsoleTurnPreparationState

        if self.session is None or preparation is None or recovery is None:
            return False
        store = self.store
        with store.durable_preparation_lock:
            return (
                store.persistence is self.persistence
                and getattr(self.persistence, "db", None) is self.database
                and any(row is self.session for row in store.sessions())
                and self.session.ephemeral
                and store.preparation_for_session(self.session.id) is preparation
                and preparation.state is ConsoleTurnPreparationState.ACCEPTED
                and store.dispatch_recovery_for_session(self.session.id) is recovery
                and recovery.kind is ConsoleDispatchRecoveryKind.EPHEMERAL_ACCEPTED
                and recovery.preparation_id == preparation.preparation_id
                and recovery.assistant_message_id == assistant_id
                and recovery.runtime_active
                and not recovery.recovery_needed
                and not recovery.in_flight
                and recovery.checkpoint is not None
                and recovery.checkpoint.state is ConsoleDispatchCheckpointState.ACCEPTED
            )

    def accepted_before_dispatch(self, continuation: Any, assistant_id: str) -> bool:
        """Prove no dispatch from this captured owner's exact ACCEPTED state."""
        from .console_dispatch_checkpoint import ConsoleDispatchCheckpointState
        from .console_turn_preparation import ConsoleTurnPreparationState

        if (
            continuation is None
            or self.session is None
            or continuation.session_id != self.session.id
            or continuation.commit.assistant_message_id != assistant_id
        ):
            return False
        store = self.store
        preparation_id = continuation.preparation_id
        commit = continuation.commit
        try:
            with store.durable_preparation_lock:
                preparation = store.preparation_for_session(continuation.session_id)
                recovery = store.dispatch_recovery_for_session(continuation.session_id)
                return (
                    store.persistence is self.persistence
                    and getattr(self.persistence, "db", None) is self.database
                    and any(row is self.session for row in store.sessions())
                    and preparation is not None
                    and preparation.preparation_id == preparation_id
                    and preparation.state is ConsoleTurnPreparationState.ACCEPTED
                    and store.durable_acceptance_fingerprint_for(preparation_id)
                    == continuation.fingerprint
                    and store.durable_turn_commit_for(
                        preparation_id, fingerprint=continuation.fingerprint
                    )
                    is commit
                    and recovery is not None
                    and recovery.assistant_message_id == assistant_id
                    and recovery.preparation_id == preparation_id
                    and recovery.kind is ConsoleDispatchRecoveryKind.ACCEPTED
                    and not recovery.in_flight
                    and recovery.checkpoint == commit.checkpoint
                    and commit.checkpoint.state
                    is ConsoleDispatchCheckpointState.ACCEPTED
                )
        except Exception:  # noqa: BLE001 - unavailable original proof stays conservative.
            return False


class PreProviderSetupStop:
    """Own a Stop that lands in one agent reply's pre-provider setup window.

    Use it as an async context manager around the window, then call
    :meth:`settle` when :attr:`stopped` is set. Entering registers the reply's
    assistant row in the controller's ``_replies_in_pre_provider_setup``, which
    tells ``stop_active_run`` to cancel the reply instead of settling the row
    itself. The registration lasts until the window closes without a Stop, or
    until :meth:`settle` finishes, so a repeated Stop never races the
    settlement.

    Args:
        controller: The ``ConsoleChatController`` running the reply.
        assistant_message_id: The reply's assistant row.
        cancel_event: The run's own cancel event; ``_signal_stop`` sets it for
            Stop, close and shutdown.
        prepares_row: True for a Retry or a variant, whose row the reply
            prepares for the new attempt inside the window; the reply sets
            :attr:`row_prepared` once it has.
        accepted_content: User-authored direct prefill to retain on a stopped
            accepted row; never provider output.
    """

    def __init__(
        self,
        controller: Any,
        assistant_message_id: str,
        cancel_event: threading.Event,
        *,
        prepares_row: bool = False,
        accepted_content: str = "",
    ) -> None:
        self._controller = controller
        self._assistant_message_id = assistant_message_id
        self._cancel_event = cancel_event
        self._prepares_row = prepares_row
        self._accepted_content = accepted_content
        #: True once lifecycle cancellation ended the window; settlement is due.
        self.stopped = False
        #: True once a Retry or variant row was prepared for the new attempt.
        self.row_prepared = False

    def _registrations(self) -> set[str]:
        return self._controller._replies_in_pre_provider_setup

    async def __aenter__(self) -> PreProviderSetupStop:
        self._registrations().add(self._assistant_message_id)
        return self

    async def __aexit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        traceback: TracebackType | None,
    ) -> bool:
        if (
            exc_type is not None
            and issubclass(exc_type, asyncio.CancelledError)
            and self._cancel_event.is_set()
        ):
            # Keep the registration: settle() still owns this Stop.
            self.stopped = True
            return True
        self._registrations().discard(self._assistant_message_id)
        return False

    async def settle(self, session_id: str) -> ConsoleSubmitResult:
        """Record the Stop on the reply's row and return the reply's result.

        Args:
            session_id: The session that owns the reply.

        Returns:
            The stopped result the reply returns. The accepted turn then
            settles its preparation, which frees the tab's send slot.

        Raises:
            ConsoleDispatchSettlementError: The row could not settle; the
                accepted-turn handler retains the turn for recovery.
        """
        controller = self._controller
        assistant_id = self._assistant_message_id
        try:
            recovery = controller.store.dispatch_recovery_for_session(session_id)
            accepted = (
                recovery is not None
                and recovery.assistant_message_id == assistant_id
                and recovery.kind is ConsoleDispatchRecoveryKind.ACCEPTED
                and not recovery.in_flight
            )
            # Content-free: which settlement a Stop in this window took.
            logger.info(
                "Console Stop settled in pre-provider setup | checkpoint={}",
                "accepted" if accepted else "dispatch_started_or_none",
            )
            if accepted:
                return await self._settle_accepted(session_id)
            from . import console_chat_controller as _source_controller

            try:
                # A Retry stopped before its row was prepared leaves the row
                # as it was ("failed"); marking it stopped would be refused,
                # and the run would never be stopped.
                stopped = controller._mark_stream_stopped(
                    assistant_id,
                    visible_copy=STOPPED_COPY,
                    prepare_retry=self._prepares_row,
                    retry_prepared=self.row_prepared,
                )
            except KeyError:
                return controller._session_closed_result(session_id=session_id)
            return _source_controller.ConsoleSubmitResult(
                True,
                True,
                stopped.content,
                terminal_status=controller.run_state_for(session_id).status,
                provider_started=False,
            )
        finally:
            self._registrations().discard(assistant_id)

    async def _settle_accepted(self, session_id: str) -> ConsoleSubmitResult:
        """Settle an ACCEPTED durable checkpoint as stopped, never as sent."""
        from . import console_chat_controller as _source_controller
        from .console_chat_store import ConsoleDispatchSettlementError
        from .console_native_commit import (
            accepted_terminal_state_matches,
            settle_accepted_durable_turn_owned,
        )

        controller = self._controller
        store = controller.store
        assistant_id = self._assistant_message_id
        preparation = store.preparation_for_session(session_id)
        fingerprint = (
            store.durable_acceptance_fingerprint_for(preparation.preparation_id)
            if preparation is not None
            else None
        )
        if fingerprint is None or fingerprint.assistant_message_id != assistant_id:
            raise ConsoleDispatchSettlementError(
                "Stopped turn has no matching durable acceptance."
            )
        commit = store.durable_turn_commit_for(
            preparation.preparation_id, fingerprint=fingerprint
        )
        if self._accepted_content:
            continuation = controller._durable_postcommit_continuations.get(
                preparation.preparation_id
            )
            if (
                continuation is None
                or continuation.fingerprint != fingerprint
                or continuation.commit is not commit
                or continuation.prefill != self._accepted_content
            ):
                raise ConsoleDispatchSettlementError(
                    "Stopped prefill no longer matches its accepted continuation."
                )
        authority = AcceptedStopAuthority(controller, session_id)
        completion = await settle_accepted_durable_turn_owned(
            store,
            preparation.preparation_id,
            fingerprint=fingerprint,
            terminal_state="stopped",
            content=self._accepted_content,
            persistence=authority.persistence,
            database=authority.database,
            expected_accepted_prefill=self._accepted_content,
        )
        settled = (
            completion.settled and completion.error is None
        ) or accepted_terminal_state_matches(
            store,
            preparation.preparation_id,
            fingerprint=fingerprint,
            commit=commit,
            terminal_state="stopped",
            content=self._accepted_content,
        )
        current = authority.is_current(controller)
        if not settled and current:
            raise ConsoleDispatchSettlementError(
                "Stopped turn could not settle before provider dispatch."
            )
        if current:
            publish_stopped_run(controller, assistant_id, session_id, STOPPED_COPY)
        else:
            controller._deferred_user_stop_markers.discard(assistant_id)
        return _source_controller.ConsoleSubmitResult(
            True,
            current,
            self._accepted_content,
            session_id=session_id,
            user_message_id=commit.user_message_id,
            assistant_message_id=assistant_id,
            terminal_status=(
                ConsoleRunStatus.STOPPED if settled else ConsoleRunStatus.BLOCKED
            ),
            preparation_id=preparation.preparation_id,
            provider_started=False,
        )


def _accepted_pre_stream_stop_target(
    controller: Any, session_id: str, *, blocking: bool
) -> tuple[asyncio.Task[Any], str] | None:
    """Find the exact accepted submit and assistant before provider setup takes over."""
    from .console_turn_preparation import ConsoleTurnPreparationState

    if (
        session_id in controller._active_stream_tasks
        and session_id in controller._active_cancel_events
        and (
            controller._active_assistant_message_ids.get(session_id)
            in controller._replies_in_pre_provider_setup
            or controller._active_assistant_message_ids.get(session_id)
            in controller._pending_dispatch_transitions
        )
    ):
        return None
    store = controller.store
    with ExitStack() as locks:
        submit_lock = controller._active_submit_tasks_lock
        if not submit_lock.acquire(blocking=blocking):
            return None
        locks.callback(submit_lock.release)
        if controller._ordinary_native_commit_tasks(session_id):
            return None
        preparation_lock = store.durable_preparation_lock
        if not preparation_lock.acquire(blocking=blocking):
            return None
        locks.callback(preparation_lock.release)
        if controller.store is not store:
            return None
        preparation = store.preparation_for_session(session_id)
        if (
            preparation is None
            or preparation.state is not ConsoleTurnPreparationState.ACCEPTED
        ):
            return None
        continuation = controller._durable_postcommit_continuations.get(
            preparation.preparation_id
        )
        recovery = store.dispatch_recovery_for_session(session_id)
        ephemeral = AcceptedStopAuthority(
            controller, session_id
        ).live_ephemeral_acceptance(
            preparation, recovery, recovery.assistant_message_id if recovery else ""
        )
        if not ephemeral:
            if (
                continuation is None
                or continuation.session_id != session_id
                or store.durable_acceptance_fingerprint_for(preparation.preparation_id)
                != continuation.fingerprint
                or store.durable_turn_commit_for(
                    preparation.preparation_id, fingerprint=continuation.fingerprint
                )
                is not continuation.commit
                or recovery is None
                or recovery.kind is not ConsoleDispatchRecoveryKind.ACCEPTED
                or recovery.assistant_message_id
                != continuation.commit.assistant_message_id
                or recovery.preparation_id != preparation.preparation_id
                or recovery.checkpoint != continuation.commit.checkpoint
                or recovery.in_flight
                or not recovery.runtime_active
                or recovery.recovery_needed
            ):
                return None
        tasks = tuple(
            task
            for task, owner_session in controller._active_submit_tasks.items()
            if owner_session == session_id
            and controller._active_submit_preparations.get(task)
            == preparation.preparation_id
            and not task.done()
        )
        try:
            current = asyncio.current_task()
        except RuntimeError:
            current = None
        if len(tasks) != 1 or tasks[0] is current:
            return None
        assistant_id = recovery.assistant_message_id
        if ephemeral and (
            controller._active_stream_tasks.get(session_id) is not tasks[0]
            or controller._active_assistant_message_ids.get(session_id) != assistant_id
            or session_id in controller._active_cancel_events
        ):
            return None
        return tasks[0], assistant_id


def accepted_pre_stream_stop_available(controller: Any, session_id: str) -> bool:
    """Project the accepted Stop owner without waiting on its locks."""
    target = _accepted_pre_stream_stop_target(controller, session_id, blocking=False)
    return target is not None and not target[0].cancelling()


def request_accepted_pre_stream_stop(
    controller: Any, session_id: str, *, record_user_stop: bool
) -> bool:
    """Cancel only the live accepted submit before a stream owner takes over."""
    target = _accepted_pre_stream_stop_target(controller, session_id, blocking=True)
    if target is None:
        return False
    task, assistant_id = target
    # Stream registration precedes ledger/project startup. Keep this exact
    # accepted task's settlement ownership until the actual reply takes over.
    controller._replies_in_pre_provider_setup.add(assistant_id)
    controller._active_cancel_events.setdefault(session_id, threading.Event())
    controller._signal_stop(
        session_id=session_id, reason="user" if record_user_stop else "shutdown"
    )
    controller.prompt_queue_coordinator.pause_for_stop(session_id)
    if record_user_stop:
        controller._deferred_user_stop_markers.add(assistant_id)
    controller._cancel_task_on_owner_loop(task)
    return True


async def settle_accepted_pre_stream_stop(
    controller: Any, continuation: Any
) -> ConsoleSubmitResult:
    """Settle the cancelled accepted continuation and retire its early signal."""
    from .console_chat_controller import ConsoleSubmitResult
    from .console_chat_store import ConsoleDispatchSettlementError

    session_id = continuation.session_id
    assistant_id = continuation.commit.assistant_message_id
    cancel_event = controller._active_cancel_events.get(session_id)
    authority = AcceptedStopAuthority(controller, session_id)
    stop = PreProviderSetupStop(
        controller, assistant_id, cancel_event or threading.Event()
    )
    try:
        return await stop.settle(session_id)
    except ConsoleDispatchSettlementError:
        if authority.is_current(controller):
            controller._restore_dispatch_recovery_after_settlement_failure(
                session_id, assistant_id
            )
        if (
            authority.is_current(controller)
            and continuation.origin is ConsoleSubmissionOrigin.QUEUED
        ):
            controller.prompt_queue_coordinator.retain_durable_acceptance(session_id)
        return ConsoleSubmitResult(
            True,
            authority.is_current(controller),
            "Accepted turn is retained for recovery.",
            session_id=session_id,
            user_message_id=continuation.commit.user_message_id,
            assistant_message_id=assistant_id,
            terminal_status=ConsoleRunStatus.BLOCKED,
            origin=continuation.origin,
            queue_entry_id=continuation.queue_entry_id,
            committed_context_epoch=continuation.committed_context_epoch,
            preparation_id=continuation.preparation_id,
            provider_started=False,
        )
    finally:
        controller._deferred_user_stop_markers.discard(assistant_id)
        if (
            cancel_event is not None
            and controller._active_cancel_events.get(session_id) is cancel_event
        ):
            controller._active_cancel_events.pop(session_id, None)
            controller._active_stop_reasons.pop(session_id, None)


def _was_saved(message: Any, version: Any) -> bool:
    """Whether a save that raised had been committed all the same."""
    return (
        message.generation_projection_quarantined
        or message.provider_continuation_message_version != version
    )


def stop_reply(controller: Any, reply_id: str, *, must_save: bool = False) -> Any:
    """Mark a reply stopped, and stop it on screen even if that is not saved.

    The next send in the chat saves it, see :func:`save_stopped_replies`. A
    recovery card's reply still raises, and so does any refused save with
    ``must_save``: closing a tab reports it and keeps the tab (TASK-57812).

    Args:
        controller: The ``ConsoleChatController`` that ran the reply.
        reply_id: The reply's assistant row.
        must_save: Raise instead of keeping the text on screen only.

    Returns:
        A snapshot of the stopped reply.
    """
    from .console_action_capture import end_unsaved_reply
    from .console_chat_store import ConsoleDispatchSettlementError

    store = controller.store
    notify_unsaved = False
    notify_session_id: str | None = None
    with store._generation_owner_scope(reply_id):
        message = store._message_or_raise(reply_id)
        # First, because the store refuses a quarantined reply before it looks.
        store._validate_can_mark_terminal(message)
        version = message.provider_continuation_message_version
        try:
            return store.mark_message_stopped(reply_id)
        except (ConsoleDispatchSettlementError, ValueError):
            raise  # a recovery card owns it, or it had ended already
        except Exception as exc:
            if must_save:
                raise
            # A store that cannot read either may call the reply stopped although
            # nothing was saved, so its status decides nothing here.
            session_id = store.session_id_for_message(reply_id)
            owner = store.dispatch_recovery_for_session(session_id)
            if owner is not None and owner.assistant_message_id == reply_id:
                raise ConsoleDispatchSettlementError(
                    "The stopped reply could not be saved."
                ) from exc
            if _was_saved(message, version):
                persist_failure("console", "stop_saved_then_failed", exc)
            else:
                persist_failure("console", "stop_not_saved", exc)
                controller._unsaved_stopped_replies.add(reply_id)
                end_unsaved_reply(store, reply_id, "stopped")
                notify_unsaved = True
                notify_session_id = session_id
    if notify_unsaved and notify_session_id is not None:
        store.append_message(
            notify_session_id,
            role=ConsoleMessageRole.SYSTEM,
            content=STOP_NOT_SAVED_COPY,
        )
    return store.get_message(reply_id)


def discard_stopped_replies(controller: Any, session_id: str | None) -> None:
    """Drop unsaved stopped reply ids for a session whose close fence is irreversible."""
    unsaved_stopped = getattr(controller, "_unsaved_stopped_replies", None)
    if not isinstance(unsaved_stopped, set):
        return
    msg_sessions = getattr(controller.store, "_message_session_index", {})
    for reply_id in tuple(unsaved_stopped):
        if msg_sessions.get(reply_id) == session_id:
            unsaved_stopped.discard(reply_id)


async def save_stopped_replies(
    controller: Any,
    session_id: str | None,
    preparation_id: str | None = None,
    *,
    closing: bool = False,
) -> None:
    """Save this chat's stopped replies that the database refused before.

    A captured request is built from the saved rows, so without this the next
    one would carry an empty reply, or be refused; and closing the tab would
    lose the text (TASK-57812). Off the event loop: a locked database is
    waited for. Stop cancels a send that waits here, but not a tab close. A
    cancelled Retry of a prepared send gets its card back.

    A deleted reply stays queued, because Undo may bring it back. One that was
    changed or deleted elsewhere is given up, and the chat says so.
    """
    store = controller.store
    reply_ids = [
        reply_id
        for reply_id in tuple(getattr(controller, "_unsaved_stopped_replies", ()))
        if store._message_session_index.get(reply_id) == session_id
    ]
    if not reply_ids:
        return
    save = partial(_save_stopped_replies, controller, reply_ids)
    from tldw_chatbook.Backup_Recovery.participants import run_finite_local_worker

    from .console_preparation_reads import run_preparation_read

    try:
        if closing:
            await controller._run_durable_db_call(save)
            return  # a new row would change the chat that is being closed
        if not controller._durable_db_call_offloadable():
            changed = await controller._run_durable_db_call(save)
        else:
            changed = await run_preparation_read(
                partial(run_finite_local_worker, save),
                creator=controller,
                session_id=session_id,
                reads=controller._preparation_reads,
                require_current=lambda: None,
            )
    except asyncio.CancelledError:
        if preparation_id is not None:
            from .console_turn_preparation import ConsolePreparationPauseKind

            controller._pause_prepared_commit(
                preparation_id, ConsolePreparationPauseKind.PERSISTENCE
            )
        raise
    for reply_id, row in changed.items():
        # Not deleted here meanwhile, nor told by another send.
        if (
            reply_id in store._message_session_index
            and reply_id in controller._unsaved_stopped_replies
        ):
            _give_up_reply(controller, session_id, reply_id, row)


def _text_changed_elsewhere(message: Any, row: Any) -> bool:
    """Whether another writer finished this reply, or saved its own text in it.

    The row of a retried or regenerated reply still holds the text that the new
    attempt replaces; that text is not another writer's.
    """
    content, thinking_json = row.get("content"), row.get("thinking_blocks_json")
    if not content and not thinking_json:
        state = row.get("assistant_generation_state")
        return state not in {None, "pending", "streaming", "failed"}
    thinking = read_thinking_blocks_json(thinking_json)
    held = (content or "", thinking.envelope, thinking.opaque_json)
    return held != message.replaced_text


def _save_stopped_replies(controller: Any, reply_ids: list[str]) -> dict[str, Any]:
    """Save what still can be.

    Returns:
        The saved row (``None``: deleted) of each reply another writer changed.
    """
    from tldw_chatbook.DB.ChaChaNotes_DB import ConflictError

    store, changed = controller.store, {}
    for reply_id in reply_ids:
        message = version = None
        try:
            with store._generation_owner_scope(reply_id):
                if reply_id not in controller._unsaved_stopped_replies:
                    continue
                message = store._message_or_raise(reply_id)
                version = message.provider_continuation_message_version
                if (
                    message.status == "stopped"
                    and not message.generation_projection_quarantined
                ):
                    try:
                        store._persist_terminal_generation(message)
                    except ConflictError:
                        if message.persisted_message_id is None:
                            changed[reply_id] = None
                            continue
                        row = store.persistence.db.get_message_by_id(
                            message.persisted_message_id
                        )
                        if row is None or _text_changed_elsewhere(message, row):
                            changed[reply_id] = row
                            continue
                        # The other writer saved no text of its own, so none is lost.
                        version = row["version"]
                        message.provider_continuation_message_version = version
                        store._persist_terminal_generation(message)
                controller._unsaved_stopped_replies.discard(reply_id)
        except KeyError:
            controller._unsaved_stopped_replies.discard(reply_id)
            continue  # deleted meanwhile
        except Exception as exc:  # noqa: BLE001 -- the send meets the same fault
            if message is None or not _was_saved(message, version):
                persist_failure("console", "stop_not_saved", exc)
                continue
            persist_failure("console", "stop_saved_then_failed", exc)
            controller._unsaved_stopped_replies.discard(reply_id)
    return changed


def _give_up_reply(
    controller: Any, session_id: str | None, reply_id: str, row: Any
) -> None:
    """Show what another writer saved over a stopped reply, and say so.

    A deleted one stays on screen: a question that waits unsent may hang below it.
    """
    store = controller.store
    if row is not None:
        with store._generation_owner_scope(reply_id):
            store._reconcile_terminal_message_from_row(
                store._message_or_raise(reply_id), row
            )
            store._recompute_active_path(session_id)
            store._bump_payload_revision(session_id)
            store._bump_conversation_context_epoch(session_id)
    controller._unsaved_stopped_replies.discard(reply_id)
    store.append_message(
        session_id,
        role=ConsoleMessageRole.SYSTEM,
        content=STOP_DELETED_COPY if row is None else STOP_CHANGED_COPY,
    )


def publish_stopped_run(
    controller: Any,
    assistant_message_id: str,
    session_id: str | None,
    visible_copy: str,
) -> None:
    """Publish a settled Stop: the run state, then the user's Stop record.

    The one place both Stop settlements publish from (the controller's
    ``_mark_stream_stopped`` and an ACCEPTED checkpoint settled here), so the
    two cannot drift apart.

    Args:
        controller: The ``ConsoleChatController`` that ran the reply.
        assistant_message_id: The stopped reply's assistant row.
        session_id: The session that owns the row; ``None`` when it was closed
            under the run, which leaves nothing to record the Stop in.
        visible_copy: The STOPPED run-state copy.
    """
    controller._set_run_state(
        ConsoleRunState(ConsoleRunStatus.STOPPED, visible_copy),
        session_id=session_id,
    )
    markers = controller._deferred_user_stop_markers
    if assistant_message_id in markers:
        markers.discard(assistant_message_id)
        if session_id is not None:
            controller.store.append_message(
                session_id, role=ConsoleMessageRole.SYSTEM, content=USER_STOP_RECORD
            )


def has_stoppable_work(controller: Any, session_id: str) -> bool:
    """Whether ``stop_active_run`` would stop real work for ``session_id``.

    Covers what Stop acts on except session-attributed preparation reads: a
    repaint's next-send preview runs those too, and Stop cancels them, but
    they are no run or send (TASK-47790). Read it before Stop changes state.
    It mirrors ``stop_active_run``'s real-work branches; a new branch there
    belongs here too, with a case in
    Tests/Chat/test_console_stop_work_contract.py, which pins each predicate.
    """
    from .console_turn_preparation import ConsoleTurnPreparationState

    if not session_id:
        return False
    if controller.is_stop_allowed or controller.activity_for(session_id).occupies_slot:
        return True  # rules, a stream, a Library search, a continuation, the slot
    if controller._interrupt_host.pending_round_count(session_id, kind="hook_review"):
        return True
    runtime = getattr(controller, "_hooks_v2_runtime", None)
    if (
        runtime is not None
        and getattr(runtime, "_chat_controller", None) is controller
        and runtime.has_received_intents(session_id)
    ):
        return True
    preparation = controller.store.preparation_for_session(session_id)
    if preparation is not None and (
        preparation.state is ConsoleTurnPreparationState.ACCEPTED
    ):
        return True
    start = controller._chat_start._active.get(session_id)  # an agent chat start
    if start is not None and start.task is not None and not start.task.done():
        return True
    repair = controller._active_citation_repair_sessions.get(session_id)
    if (
        repair is not None
        and not repair.selection_committed
        and repair.phase
        in {
            "checking",
            "repair_streaming",
        }
    ):
        return True
    # A stream task alone is not here: every stream Stop stops is a STREAMING
    # run (``is_stop_allowed``) or a streaming row, and an accepted submit's
    # task is its ACCEPTED preparation. Counting the task made a Stop that
    # cancelled only a read report work and skip its warning.
    return bool(
        controller._ordinary_native_commit_tasks(session_id)
        or controller._active_streaming_assistant_message_id() is not None
    )


def stop_for_user(controller: Any, session_id: str) -> tuple[bool, bool]:
    """Run the Console's Stop for ``session_id`` and say whether to warn.

    ``stop_active_run()`` also cancels session-attributed preparation reads (a
    repaint's preview) and returns True for them, though they are no work to
    stop, so :func:`has_stoppable_work` is asked first, before Stop changes
    state (TASK-47790; moved out of the screen's Stop handler by TASK-47817).

    Args:
        controller: The ``ConsoleChatController``, or ``None`` with no runtime.
        session_id: The active session, ``""`` when there is none.

    Returns:
        ``(stopped, nothing_to_stop)``: whether ``stop_active_run()`` acted,
        and whether to warn "No active Console run to stop." -- unless Stop
        both acted and found real work.
    """
    if controller is None:
        return False, True
    work = has_stoppable_work(controller, session_id)
    stopped = bool(controller.stop_active_run())
    return stopped, not (stopped and work)


def request_stop_outcome(
    controller: Any, session_id: str | None, *, preparing: bool
) -> tuple[bool, tuple[str, str] | None]:
    """Return ``(stopped, (message, severity) | None)`` for a Console Stop press."""
    if session_id is None:
        stopped = controller is not None and bool(controller.stop_active_run())
        warn = not stopped
    else:
        stopped, nothing_to_stop = stop_for_user(controller, session_id)
        warn = nothing_to_stop and not (stopped and preparing)
    if warn:
        return stopped, ("No active Console run to stop.", "warning")
    if stopped and preparing:
        return True, ("Stopping send…", "information")
    return stopped, None
