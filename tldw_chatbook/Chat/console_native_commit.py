"""Retain ordinary Console save and terminal work through cancellation."""

from __future__ import annotations

import asyncio
import contextlib
import contextvars
import json
import logging
import threading
import time
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from tldw_chatbook.Utils.persistent_diagnostics import persist_event, persist_failure

if TYPE_CHECKING:
    from tldw_chatbook.DB.ChaChaNotes_DB import TrajectoryRowWrite

    from .console_chat_controller import (
        ConsoleChatController,
        _DurablePostcommitContinuation,
        _OrdinaryNativeCommitOwner,
    )
    from .console_chat_models import ConsoleChatMessage
    from .console_chat_store import (
        ConsoleChatStore,
        ConsoleDurableAcceptanceFingerprint,
        ConsoleDurableTurnCommit,
    )
    from .console_dispatch_checkpoint import ConsoleDurableTurnAcceptance


@dataclass(frozen=True, slots=True)
class ConsoleNativeCommitCompletion:
    """Actual callback outcome after its operation-owned cleanup has retired."""

    commit: ConsoleDurableTurnCommit | None
    error: BaseException | None
    caller_cancelled: bool


@dataclass(frozen=True, slots=True)
class ConsoleNativeSettlementCompletion:
    """Actual accepted settlement outcome after native cleanup has retired."""

    settled: bool
    error: BaseException | None
    caller_cancelled: bool


@dataclass(frozen=True, slots=True)
class _ConsoleNativeBinding:
    """Pure original-source binding for one synchronous Console callback."""

    store: ConsoleChatStore
    turn_owner: object
    persistence: object
    database: object
    settlement_helper: Callable[..., bool] | None = None
    expected_accepted_prefill: str = ""


_native_commit_binding: contextvars.ContextVar[_ConsoleNativeBinding | None] = (
    contextvars.ContextVar("console_native_commit_binding", default=None)
)


async def _run_owned_native_call[Result](
    binding: _ConsoleNativeBinding,
    callback: Callable[[], Result],
) -> tuple[Result | None, BaseException | None, bool]:
    """Retire one synchronous Console callback on its original source."""
    store, persistence, database = (
        binding.store,
        binding.persistence,
        binding.database,
    )

    def invoke_bound() -> Result:
        if (
            store.persistence is not persistence
            or getattr(persistence, "db", None) is not database
        ):
            raise RuntimeError("Durable Console persistence owner changed.")
        token = _native_commit_binding.set(binding)
        try:
            return callback()
        finally:
            _native_commit_binding.reset(token)

    try:
        memory_backed = bool(getattr(database, "is_memory_db", False))
    except BaseException as error:  # noqa: BLE001 - transport exact failure and cancellation after physical retirement.
        return None, error, False
    if memory_backed:
        try:
            return invoke_bound(), None, False
        except BaseException as error:  # noqa: BLE001 - transport exact failure and cancellation after physical retirement.
            return None, error, False

    submit_resolved = threading.Event()
    submitted = False

    def invoke() -> Result | None:
        # submit() can enqueue a wrapper before thread creation raises. Only a
        # successfully returned Future permits this wrapper to touch storage.
        submit_resolved.wait()
        if not submitted:
            return None
        if (
            store.persistence is not persistence
            or getattr(persistence, "db", None) is not database
        ):
            raise RuntimeError("Durable Console persistence owner changed.")
        from tldw_chatbook.DB.base_db import operation_owned_connection
        from tldw_chatbook.DB.ChaChaNotes_DB import CharactersRAGDB

        with operation_owned_connection(database):
            if type(database) is CharactersRAGDB and not database.is_memory_db:
                from tldw_chatbook.Backup_Recovery.participants import core_operation

                with core_operation(database):
                    return invoke_bound()
            return invoke_bound()

    try:
        context = contextvars.copy_context()
        future = asyncio.get_running_loop().run_in_executor(None, context.run, invoke)
    except BaseException as error:  # noqa: BLE001 - transport exact failure and cancellation after physical retirement.
        submit_resolved.set()
        return None, error, False
    submitted = True
    submit_resolved.set()

    caller_cancelled = False
    while not future.done():
        try:
            await asyncio.shield(future)
        except asyncio.CancelledError as error:
            # A callback can raise this exact error even if the task retains an
            # earlier cancellation count. Only cancellation of the await marks
            # the caller; consume the original callback exception below.
            if future.done() and not future.cancelled() and future.exception() is error:
                break
            caller_cancelled = True
        except BaseException:  # noqa: BLE001 - transport exact failure and cancellation after physical retirement.
            break
    try:
        return future.result(), None, caller_cancelled
    except BaseException as error:  # noqa: BLE001 - transport exact failure and cancellation after physical retirement.
        return None, error, caller_cancelled


#: TASK-33620.15.4: per store (by id, live only while its commit runs), when
#: each ordinary durable turn commit now in flight began (monotonic seconds).
_DURABLE_COMMITS_IN_FLIGHT: dict[int, list[float]] = {}


@contextlib.contextmanager
def durable_commit_window(store: object) -> Iterator[None]:
    """Mark a send's durable turn commit in flight on ``store`` until it ends.

    TASK-33620.15.4 (measured live 2026-10-23): the commit's ~10 statements
    run on a worker thread for 140-180 ms while the send waits for them, and
    UI-loop work in that window lengthened it (warm sends reached the
    provider 31 ms later when the Console painted during it). The Console
    reads this window (``durable_commit_started_at``) to keep its syncs
    quiet while it is open. It is keyed by store, not session, so any
    session's commit opens it for the whole Console. Ends on success,
    failure and cancellation alike.

    Args:
        store: The Console store whose turn is being committed.
    """
    key, started = id(store), time.monotonic()
    starts = _DURABLE_COMMITS_IN_FLIGHT.setdefault(key, [])
    starts.append(started)
    try:
        yield
    finally:
        starts.remove(started)
        if not starts and _DURABLE_COMMITS_IN_FLIGHT.get(key) is starts:
            del _DURABLE_COMMITS_IN_FLIGHT[key]


def durable_commit_started_at(store: object) -> float | None:
    """When ``store``'s earliest in-flight durable commit began, or None."""
    starts = _DURABLE_COMMITS_IN_FLIGHT.get(id(store))
    return min(starts) if starts else None


async def commit_durable_turn_owned(
    store: ConsoleChatStore,
    acceptance: ConsoleDurableTurnAcceptance,
    owned: Callable[[], bool] | None = None,
) -> ConsoleNativeCommitCompletion:
    """Finish the captured save before reporting any caller cancellation.

    Args:
        store: Original store whose callback and persistence binding are captured.
        acceptance: Exact already-admitted ordinary turn.
        owned: Whether the acceptance still owns the turn (the reply lock's
            reservation, ``locked_durable_commit``).

    Returns:
        The original callback result or error, plus observed caller cancellation.
        This outcome does not establish rollback or permission authority.
    """
    try:
        persistence = store.persistence
        database = getattr(persistence, "db", None)
        callback = store.commit_durable_turn
    except BaseException as error:  # noqa: BLE001 - transport exact failure and cancellation after physical retirement.
        return ConsoleNativeCommitCompletion(None, error, False)
    binding = _ConsoleNativeBinding(store, acceptance, persistence, database)
    with durable_commit_window(store):
        return ConsoleNativeCommitCompletion(
            *await _run_owned_native_call(
                binding,
                lambda: locked_durable_commit(store, callback, acceptance, owned),
            )
        )


def locked_durable_commit(store, callback, acceptance, owned=None):
    """Take the reply's dispatch lock, then commit its checkpoint (TASK-33621.195).

    Another window must never read this turn's ``accepted`` checkpoint unlocked
    while this window still prepares to send it. The reservation lives while
    ``owned`` says the acceptance still owns the turn (see
    ``_controller_accept_durable_turn``); a failed commit, or one that finishes
    after its acceptance ended (a cancelled chat start), releases it here.
    """
    from .console_dispatch_repository import (
        dispatch_reservation_owned,
        end_dispatch_lock_reservation,
        reserve_dispatch_lock,
    )

    reply_id = acceptance.assistant_message_id
    reserved = reserve_dispatch_lock(store, reply_id, owned)
    if reserved is None:
        raise RuntimeError("Another window is writing this reply.")
    committed = False
    try:
        result = callback(acceptance)
        committed = True
        return result
    finally:
        # Never a lock an earlier save of this turn still holds (reserved False).
        if reserved and not (committed and dispatch_reservation_owned(owned)):
            end_dispatch_lock_reservation(store, reply_id)


async def settle_accepted_durable_turn_owned(
    store: ConsoleChatStore,
    preparation_id: str,
    *,
    fingerprint: ConsoleDurableAcceptanceFingerprint,
    terminal_state: str,
    content: str,
    persistence: object,
    database: object,
    metadata_json: str | None = None,
    expected_accepted_prefill: str = "",
) -> ConsoleNativeSettlementCompletion:
    """Retire the exact accepted terminal write without blocking the owner loop.

    Args:
        store: Original store retaining the accepted turn.
        preparation_id: Exact accepted preparation.
        fingerprint: Immutable original acceptance owner.
        terminal_state: Only stopped or failed.
        content: Assistant terminal content.
        persistence: Original persistence captured by the controller owner.
        database: Original database captured by the controller owner.
        metadata_json: Optional terminal metadata object.
        expected_accepted_prefill: Exact authored seed from the retained direct
            continuation; every other accepted settlement requires empty content.

    Returns:
        Actual settlement/refusal or error, plus observed caller cancellation.
    """
    try:
        callback = store.settle_accepted_durable_turn
        # Retain the moved body alongside the original callback. Python still
        # binds that actual callback's live defaults at its original invocation.
        settlement_helper = _store_settle_accepted_durable_turn
    except BaseException as error:  # noqa: BLE001 - transport exact failure and cancellation after physical retirement.
        return ConsoleNativeSettlementCompletion(False, error, False)

    def settle() -> bool:
        if metadata_json is None:
            return callback(
                preparation_id,
                fingerprint=fingerprint,
                terminal_state=terminal_state,
                content=content,
            )
        return callback(
            preparation_id,
            fingerprint=fingerprint,
            terminal_state=terminal_state,
            content=content,
            metadata_json=metadata_json,
        )

    binding = _ConsoleNativeBinding(
        store,
        fingerprint,
        persistence,
        database,
        settlement_helper,
        expected_accepted_prefill,
    )
    result, error, cancelled = await _run_owned_native_call(binding, settle)
    return ConsoleNativeSettlementCompletion(bool(result), error, cancelled)




if TYPE_CHECKING:
    from .console_chat_controller import (
        AgentChatStartAuthorization,
        Any,
        CitationRepairContract,
        ConsoleChatMessage,
        ConsoleChatSession,
        ConsolePreparationOutcome,
        ConsoleProviderResolution,
        ConsoleSubmissionOrigin,
        ConsoleSubmitResult,
        ConsoleTurnExecutionContext,
        ConsoleTurnPreparation,
        MessageAttachment,
        TerminalCitationFinalizer,
        _PreparedSendContinuation,
    )
    from .console_chat_store import (
        ConsolePromotionTransactionContribution,
        ProviderContinuationCheckpoint,
        Sequence,
    )


def _controller_ordinary_native_commit_tasks(
    self, session_id: str | None = None
) -> tuple[asyncio.Task[Any], ...]:
    """Return exact save owners which must retire before storage teardown."""
    if not getattr(self, "_ordinary_native_commits", None):
        return ()
    with self._active_submit_tasks_lock:
        return tuple(
            dict.fromkeys(
                owner.task
                for owner in self._ordinary_native_commits.values()
                if session_id is None or owner.session.id == session_id
            )
        )


def _ordinary_native_stop_owners(
    controller: ConsoleChatController, session_id: str
) -> Iterator[_OrdinaryNativeCommitOwner]:
    return (
        owner
        for owner in controller._ordinary_native_commits.values()
        if owner.session.id == session_id
        and not owner.task.done()
        and controller._ordinary_native_commit_current(owner)
    )


def ordinary_native_commit_stop_available(
    controller: ConsoleChatController, session_id: str
) -> bool:
    """Read the current native save owner without waiting on its lock."""
    if not controller._ordinary_native_commits:
        return False
    lock = controller._active_submit_tasks_lock
    if not lock.acquire(blocking=False):
        return False
    try:
        return any(
            not owner.explicit_stop
            for owner in _ordinary_native_stop_owners(controller, session_id)
        )
    finally:
        lock.release()


def request_ordinary_native_commit_stop(
    controller: ConsoleChatController, session_id: str
) -> bool:
    """Stop at the existing save or postcommit settlement boundary."""
    if not controller._ordinary_native_commits:
        return False
    cancel = set()
    with controller._active_submit_tasks_lock:
        owners = tuple(_ordinary_native_stop_owners(controller, session_id))
        for owner in owners:
            owner.explicit_stop = True
            preparation_id = owner.acceptance.preparation_id
            if preparation_id in controller._durable_postcommit_continuations:
                # Accepted effects must finish before the same owner settles Stop.
                owner.caller_cancelled = True
            else:
                cancel.add(owner.task)
    if not owners:
        return False
    controller._signal_stop(session_id=session_id)
    controller.prompt_queue_coordinator.pause_for_stop(session_id)
    try:
        current = asyncio.current_task()
    except RuntimeError:
        current = None
    for task in cancel:
        if task is not current:
            controller._cancel_task_on_owner_loop(task)
    return True


def _controller_ordinary_native_commit_retirements(
    self, session_id: str | None = None
) -> tuple[asyncio.Future[None], ...]:
    """Observe only the exact native lifetime, independent of provider work."""
    if not getattr(self, "_ordinary_native_commits", None):
        return ()
    with self._active_submit_tasks_lock:
        return tuple(
            owner.retired
            for owner in self._ordinary_native_commits.values()
            if session_id is None or owner.session.id == session_id
        )


def _controller_ordinary_native_commit_owner(self, preparation_id: str):
    if not getattr(self, "_ordinary_native_commits", None):
        return None
    with self._active_submit_tasks_lock:
        return self._ordinary_native_commits.get(preparation_id)


def _controller_register_ordinary_native_commit(self, session, acceptance):
    from . import console_chat_controller as _source_controller
    task = _source_controller.asyncio.current_task()
    if task is None:
        raise RuntimeError("An ordinary save requires its submit owner.")
    store = self.store
    persistence = store.persistence
    owner = _source_controller._OrdinaryNativeCommitOwner(
        store,
        persistence,
        getattr(persistence, "db", None),
        session,
        acceptance,
        task,
        _source_controller.asyncio.get_running_loop().create_future(),
    )
    with self._active_submit_tasks_lock:
        if acceptance.preparation_id in self._ordinary_native_commits:
            raise RuntimeError("An ordinary save is already owned.")
        store._retain_native_commit_owner(acceptance.preparation_id, owner)
        self._ordinary_native_commits[acceptance.preparation_id] = owner
    return owner


def _controller_release_ordinary_native_commit(
    self, owner, *, only_if_not_cancelled: bool = False
) -> bool:
    if owner is None:
        return True
    preparation_id = owner.acceptance.preparation_id
    with self._active_submit_tasks_lock:
        if only_if_not_cancelled and (owner.caller_cancelled or owner.explicit_stop):
            return False
        if self._ordinary_native_commits.get(preparation_id) is not owner:
            return True
        owner.store._release_native_commit_owner(preparation_id, owner)
        self._ordinary_native_commits.pop(preparation_id)
        if not owner.retired.done():
            owner.retired.set_result(None)
    return True


def _controller_ordinary_native_commit_current(self, owner):
    return (
        self.store is owner.store
        and owner.store.persistence is owner.persistence
        and getattr(owner.persistence, "db", None) is owner.database
        and next(
            (row for row in owner.store.sessions() if row.id == owner.session.id),
            None,
        )
        is owner.session
    )


def _controller_retain_original_native_commit_recovery(self, owner, commit=None):
    """Keep actual original acceptance without touching successor state."""
    from . import console_chat_controller as _source_controller
    preparation_id = owner.acceptance.preparation_id
    store = owner.store
    fingerprint = store.durable_acceptance_fingerprint_for(preparation_id)
    if commit is None and fingerprint is not None:
        commit = store.durable_turn_commit_for(
            preparation_id, fingerprint=fingerprint
        )
    if commit is not None and (
        store.persistence is owner.persistence
        and getattr(owner.persistence, "db", None) is owner.database
        and any(row is owner.session for row in store.sessions())
    ):
        try:
            store.publish_durable_turn_identity(owner.session.id, commit)
            store.publish_durable_recovery_owner(owner.session.id, commit)
        except Exception as error:  # noqa: BLE001 - preserve accepted durable recovery and report only the exception type.
            _source_controller.logger.warning(
                "Original saved turn retained (exception_type={})",
                type(error).__name__,
            )
    return _source_controller.ConsoleSubmitResult(
        commit is not None,
        False,
        "Saved turn retained for recovery."
        if commit is not None
        else "Prepared turn owner changed; draft kept.",
        session_id=owner.session.id,
        user_message_id=commit.user_message_id
        if commit is not None
        else owner.acceptance.user_message_id,
        assistant_message_id=commit.assistant_message_id
        if commit is not None
        else None,
        terminal_status=_source_controller.ConsoleRunStatus.BLOCKED,
        blocker=_source_controller.ConsoleSubmitBlocker.OWNER_CHANGED,
        preparation_id=preparation_id,
        provider_started=False,
    )


def publish_failed_turn_recovery_owner(
    store: ConsoleChatStore, continuation: _DurablePostcommitContinuation
) -> None:
    """Give a saved turn that failed before dispatch its recovery owner, once.

    Owner publication already registers one for this reply, with the turn's citation
    finalizer armed, so nothing is published again after it (TASK-22617). Another
    reply's owner does not count: the store decides whether it yields.

    Args:
        store: The store that saved the turn.
        continuation: The turn's frozen postcommit continuation.

    Raises:
        RuntimeError: If another reply's owner still holds the chat.
    """
    session_id, commit = continuation.session_id, continuation.commit
    recovery = store.dispatch_recovery_for_session(session_id)
    if (
        recovery is not None
        and recovery.assistant_message_id == commit.assistant_message_id
    ):
        return
    store.publish_durable_recovery_owner(
        session_id,
        commit,
        # This creates the live reply: without the mark, a resumed turn refuses its
        # repaired citation body.
        defer_terminal_persistence=continuation.citation_repair_session is not None,
    )


def accepted_terminal_state_matches(
    store: ConsoleChatStore,
    preparation_id: str,
    *,
    fingerprint: ConsoleDurableAcceptanceFingerprint,
    commit: ConsoleDurableTurnCommit | None,
    terminal_state: str,
    content: str,
) -> bool:
    """Reconcile the original terminal outcome after native physical retirement.

    A callback or owned connection cleanup can raise after the real write.
    Check the original owner and its complete terminal projection, never replay.
    """
    from loguru import logger

    from .console_chat_models import ConsoleMessageRole

    if commit is None:
        return False
    try:
        with store.durable_preparation_lock:
            if (
                store.durable_acceptance_fingerprint_for(preparation_id) != fingerprint
                or store.durable_turn_commit_for(
                    preparation_id, fingerprint=fingerprint
                ) is not commit
            ):
                return False
            assistant = store.get_message(commit.assistant_message_id)
            recovery = store.dispatch_recovery_for_session(fingerprint.session_id)
            return (
                assistant.id == commit.assistant_message_id
                and assistant.persisted_message_id == commit.assistant_message_id
                and assistant.parent_message_id == commit.user_message_id
                and assistant.role is ConsoleMessageRole.ASSISTANT
                and assistant.status == terminal_state
                and assistant.assistant_generation_state == terminal_state
                and assistant.content == content
                and (
                    recovery is None
                    or recovery.assistant_message_id != commit.assistant_message_id
                )
            )
    except Exception as error:  # noqa: BLE001 - preserve recovery on uncertain original state.
        logger.warning(
            "Accepted turn settlement reconciliation failed (exception_type={})",
            type(error).__name__,
        )
        return False


async def _build_trace_request_owned(
    controller: ConsoleChatController,
    owner: _OrdinaryNativeCommitOwner,
    preparation: ConsoleTurnPreparation,
    build: Callable[[], Any],
) -> Any:
    """Write a saved turn's trace record without blocking the owner loop.

    TASK-49401: the record needs the write lock, so another connection's write
    held the whole UI for as long as it lasted.

    Args:
        controller: The controller that accepted the turn.
        owner: The turn's save owner, still registered: Stop, close and quit
            wait for this write as they wait for the save. A caller cancelled
            during it is noted there.
        preparation: The turn's preparation.
        build: The synchronous record builder.

    Returns:
        The frozen request, or None with capture off.

    Raises:
        Exception: Whatever the builder raised.
    """
    from .console_trace_provenance import ConsoleTraceCaptureMode

    if preparation.capture_mode is ConsoleTraceCaptureMode.CAPTURE_OFF:
        return build()  # Writes nothing.

    def build_on_original_store() -> Any:
        if controller.store is not owner.store:
            raise RuntimeError("Durable Console store changed.")
        return build()

    request, error, cancelled = await _run_owned_native_call(
        _ConsoleNativeBinding(
            owner.store, owner.acceptance, owner.persistence, owner.database
        ),
        build_on_original_store,
    )
    owner.caller_cancelled |= cancelled or owner.explicit_stop
    if error is not None:
        raise error
    return request


def _store_trajectory_rows_for_message(
    self, message: ConsoleChatMessage
) -> list[TrajectoryRowWrite]:
    """Build one persisted message's sidecar rows from memory, once.

    Opens the message's turn, or joins the open one, and claims its stashed
    tool and event rows: the caller must write what it is given.
    """
    from tldw_chatbook.DB.ChaChaNotes_DB import TrajectoryRowWrite

    from .console_chat_models import ConsoleMessageRole

    # LOAD-BEARING invariant (final review): this write is TERMINAL.
    # The row snapshots ``self._trajectory_timing`` at write time and
    # the ``_trajectory_written_ids`` guard below makes every later
    # flush a no-op. ``completed_at``/``model``/``provider`` therefore
    # land ONLY if usage/timing is attached (via
    # ``record_trajectory_timing``) BEFORE the terminal persist mark.
    # A future path that persists first will silently lose those
    # facts -- there is no update, only a dropped write.
    if message.id in self._trajectory_written_ids:
        return []
    if message.role not in (
        ConsoleMessageRole.USER,
        ConsoleMessageRole.ASSISTANT,
    ):
        return []
    if message.persisted_message_id is None:
        return []
    session_id = self._message_session_index.get(message.id)
    session = self._sessions.get(session_id) if session_id else None
    conversation_id = session.persisted_conversation_id if session is not None else None
    if conversation_id is None:
        return []
    turn_id = self._trajectory_turn_id(session_id, message)
    timing = self._trajectory_timing.get(message.id, {})
    event_kind = "user" if message.role is ConsoleMessageRole.USER else "assistant"
    message_row = TrajectoryRowWrite(
        message_id=message.persisted_message_id,
        conversation_id=conversation_id,
        turn_id=turn_id,
        seq=None,
        event_kind=event_kind,
        # User records get a step-start only (spec: no token
        # boundaries on the user's own action); assistant rows
        # carry whatever the controller's capture armed --
        # NULL timing when nothing was armed (never fabricated).
        step_started_at=(
            time.time() if event_kind == "user" else timing.get("step_started_at")
        ),
        first_token_at=timing.get("first_token_at"),
        completed_at=timing.get("completed_at"),
        model=timing.get("model"),
        provider=timing.get("provider"),
        payload_json=(
            json.dumps(
                {
                    "trace_version": 2,
                    "model_status": timing.get("model_status"),
                }
            )
            if event_kind == "assistant" and timing.get("step_started_at") is not None
            else None
        ),
    )
    rows: list[TrajectoryRowWrite] = [message_row] if event_kind == "user" else []
    pending = self._pending_trajectory_tool_rows.pop(message.id, None)
    for entry in pending or ():
        rows.extend(
            self._trajectory_tool_rows(
                message_id=message.persisted_message_id,
                conversation_id=conversation_id,
                turn_id=turn_id,
                payload_json=entry["payload_json"],
                captured_at=entry["captured_at"],
            )
        )
    pending_events = self._pending_trajectory_event_rows.pop(message.id, None)
    for entry in pending_events or ():
        rows.append(
            TrajectoryRowWrite(
                message_id=message.persisted_message_id,
                conversation_id=conversation_id,
                turn_id=turn_id,
                seq=None,
                event_kind=entry["event_kind"],
                step_started_at=entry["captured_at"],
                payload_json=entry["payload_json"],
            )
        )
    if event_kind == "assistant":
        rows.append(message_row)
    return rows


def _claim_user_message_rows(
    store: ConsoleChatStore, commit: ConsoleDurableTurnCommit
) -> None:
    """Stop the steps that publish a turn from writing its message's own rows.

    They run on the event loop, and the writer can wait for the lock ten times
    over. ``_user_message_rows`` must take the rows once the message is published.
    """
    store._trajectory_written_ids.add(commit.user_message_id)


def _user_message_rows(
    store: ConsoleChatStore, commit: ConsoleDurableTurnCommit
) -> list[TrajectoryRowWrite]:
    """Take the claimed rows of a published message; memory only, never raises.

    Taking them also opens the turn, which the reply's record later joins, and
    marks them written, so nothing writes them again while they wait.
    """
    from loguru import logger

    store._trajectory_written_ids.discard(commit.user_message_id)
    try:
        rows = _store_trajectory_rows_for_message(
            store, store._message_or_raise(commit.user_message_id)
        )
        if rows:
            store._trajectory_written_ids.add(commit.user_message_id)
        return rows
    except Exception as error:  # noqa: BLE001 - an observation never fails its turn.
        logger.warning(
            "Saved message not recorded (exception_type={})", type(error).__name__
        )
        return []


async def _save_user_message_rows(
    controller: ConsoleChatController,
    owner: _OrdinaryNativeCommitOwner,
    rows: list[TrajectoryRowWrite],
    *,
    refused: bool,
) -> None:
    """Write a turn's own trajectory rows once its end has been published.

    Best effort. The writer can wait for the lock ten times over, so the chat
    never waits for it: it runs in the background, where a backup waits for it
    and a quit gives it the usual grace. A writer still waiting then keeps the
    process alive until the lock clears or the app's exit watchdog ends it.

    A quit already under way no longer looks for new background work, so the rows
    are awaited there, unless the database just ``refused`` this turn a write:
    waiting on that lock again would keep the app open for minutes.
    """
    from loguru import logger

    quitting = controller._shutdown_requested.is_set()
    if not rows or (quitting and refused):
        return

    async def save() -> None:
        _, error, _ = await _run_owned_native_call(
            _ConsoleNativeBinding(
                owner.store, owner.acceptance, owner.persistence, owner.database
            ),
            lambda: owner.store.write_trajectory_rows(rows),
        )
        if error is not None:
            logger.warning(
                "Saved message not recorded (exception_type={})", type(error).__name__
            )

    if quitting:
        await save()
    else:
        controller._retain_maintenance_task(save())


def _drop_replaced_continuation(
    controller: ConsoleChatController, preparation_id: str
) -> None:
    """Forget a turn whose store was replaced while it was being written.

    A chat replaced inside its own store is not handled: its turn would stay open
    until the app restarts. Only ``ConsoleChatStore.restore_state`` does that, and
    the app never calls it.

    A continuation left behind would hold the reply's dispatch lock, so another
    window could never offer the turn for recovery. The original store keeps its
    own record of the turn.
    """
    with controller.store.durable_preparation_lock:
        current = controller._durable_postcommit_continuations.pop(preparation_id, None)
        if current is not None:
            controller._release_retired_prepared_evidence(current)


def _forget_live_turn(
    controller: ConsoleChatController, store: ConsoleChatStore, continuation: Any
) -> None:
    """Drop an ended turn's live state; its owner must be released already.

    Retry response then builds a turn left to its recovery card again, instead of
    resuming one that has no trace request.
    """
    preparation_id = continuation.preparation_id
    controller._settle_accepted_preparation(preparation_id)
    with store.durable_preparation_lock:
        current = controller._durable_postcommit_continuations.pop(preparation_id, None)
        if current is not None:
            controller._release_retired_prepared_evidence(current)
            store.retire_durable_acceptance(preparation_id, continuation.fingerprint)
    store.release_durable_postcommit_activity(preparation_id)


def _end_before_dispatch(
    controller: ConsoleChatController, owner: _OrdinaryNativeCommitOwner, session_id: str
) -> tuple[str, Any, str, str]:
    """Return a turn's end as (saved state, run status, reply text, visible copy)."""
    from . import console_chat_controller as _source_controller

    status = _source_controller.ConsoleRunStatus
    if not owner.explicit_stop and not (
        owner.caller_cancelled
        and controller._accepted_cancellation_was_requested(session_id)
    ):
        content = "Accepted turn failed before provider dispatch."
        return "failed", status.FAILED, content, content
    # TASK-40312: a close reports what every other close path does; the saved
    # reply keeps "Response stopped.".
    closing = session_id in controller._session_close_generations
    content = "Response stopped."
    return (
        "stopped",
        status.STOPPED,
        content,
        _source_controller.SESSION_CLOSED_COPY if closing else content,
    )


async def close_turn_failed_before_publication(
    controller: ConsoleChatController,
    owner: _OrdinaryNativeCommitOwner | None,
    continuation: Any,
) -> ConsoleSubmitResult:
    """Close in SQLite a saved turn that failed before the chat was told of it.

    TASK-49400: its checkpoint otherwise stays the chat's active dispatch, and
    every later send in the chat is refused. A turn that cannot be closed is
    left to its recovery card, which is then the chat's only way on.

    TASK-49401: the closing write runs off the event loop. ``owner`` stays
    registered until it ends, so Stop, close, quit and a cancelled caller wait
    for this one outcome and none of them settles the turn a second time. A Stop,
    close or quit that came before this call ends the turn as stopped, not failed.

    Args:
        controller: The controller that accepted the turn.
        owner: The turn's save owner, still registered; released here, or by the
            caller if the store was replaced.
        continuation: The turn's frozen postcommit continuation, whose
            preparation is still COMMITTING.

    Returns:
        FAILED, or STOPPED, once the reply is saved so and its checkpoint is gone;
        BLOCKED when the turn is left to its recovery card.

    Raises:
        RuntimeError: If ``owner`` is None: nothing would make Stop, close or
            quit wait for the turn's end.
    """
    from loguru import logger

    from . import console_chat_controller as _source_controller

    if owner is None:
        raise RuntimeError("An autonomous turn is closed by its save's owner.")
    store, commit = owner.store, continuation.commit
    session_id = continuation.session_id
    preparation_id = continuation.preparation_id
    terminal, status, content, visible_copy = _end_before_dispatch(
        controller, owner, session_id
    )

    def report(step: str, error: BaseException) -> None:
        logger.warning(
            "Failed turn not closed cleanly (step={}, exception_type={})",
            step,
            type(error).__name__,
        )

    def attempt(step: str, action: Callable[[], Any]) -> Any:
        """Run one step; its failure must not stop the turn from ending."""
        try:
            return action()
        except Exception as error:  # noqa: BLE001
            report(step, error)
            return None

    if continuation.origin is _source_controller.ConsoleSubmissionOrigin.QUEUED:
        entry_id = continuation.queue_entry_id
        if entry_id is None or not (
            controller.prompt_queue_coordinator.acknowledge_durable_acceptance(
                session_id,
                entry_id=entry_id,
                preparation_id=preparation_id,
                context_epoch=continuation.committed_context_epoch,
            )
        ):
            controller.prompt_queue_coordinator.retain_durable_acceptance(session_id)
    controller._transition_preparation(
        preparation_id,
        _source_controller.ConsoleTurnPreparationState.COMMITTING,
        _source_controller.ConsoleTurnPreparationState.ACCEPTED,
    )
    native = continuation.turn_context.reasoning_prefill
    if native is not None:
        controller.release_reasoning_prefill(session_id, native.submission_id)
    if commit.first_persist:
        # If this fails partway, the chat may need reopening before it can send.
        attempt(
            "identity", lambda: store.publish_durable_turn_identity(session_id, commit)
        )
    _claim_user_message_rows(store, commit)
    if not attempt(
        "owners",
        lambda: store.publish_durable_turn_owners(session_id, commit),
    ):
        # Its card can still discard a turn whose reply never reached the chat.
        attempt(
            "checkpoint",
            lambda: store.publish_durable_dispatch_checkpoint(
                session_id, commit.checkpoint, in_flight=False
            ),
        )
    rows = _user_message_rows(store, commit)
    completion = await settle_accepted_durable_turn_owned(
        store,
        preparation_id,
        fingerprint=continuation.fingerprint,
        terminal_state=terminal,
        content=content,
        persistence=owner.persistence,
        database=owner.database,
    )
    owner.caller_cancelled |= completion.caller_cancelled
    if completion.error is not None:
        report("settlement", completion.error)
    settled = (
        completion.settled and completion.error is None
    ) or accepted_terminal_state_matches(
        store,
        preparation_id,
        fingerprint=continuation.fingerprint,
        commit=commit,
        terminal_state=terminal,
        content=content,
    )
    result = _source_controller.ConsoleSubmitResult(
        True,
        True,
        visible_copy,
        session_id=session_id,
        user_message_id=commit.user_message_id,
        assistant_message_id=commit.assistant_message_id,
        terminal_status=status
        if settled
        else _source_controller.ConsoleRunStatus.BLOCKED,
        blocker=None
        if settled
        else _source_controller.ConsoleSubmitBlocker.SETTLEMENT_FAILED,
        origin=continuation.origin,
        queue_entry_id=continuation.queue_entry_id,
        committed_context_epoch=continuation.committed_context_epoch,
        preparation_id=preparation_id,
        provider_started=False,
    )
    if not controller._ordinary_native_commit_current(owner):
        # Never publish this turn's end into a store that replaced its own.
        _drop_replaced_continuation(controller, preparation_id)
        if not settled:
            result = controller._retain_original_native_commit_recovery(owner, commit)
        await _save_user_message_rows(controller, owner, rows, refused=not settled)
        return result
    controller._release_ordinary_native_commit(owner)
    # A background chat's failure notice names this turn, not the one before it.
    controller._ordinary_outcome_ids[session_id] = f"turn:{preparation_id}"
    controller._ordinary_outcome_assistant_ids[session_id] = commit.assistant_message_id
    if settled:
        controller._set_run_state(
            _source_controller.ConsoleRunState(status, visible_copy),
            session_id=session_id,
        )
    else:
        controller._restore_dispatch_recovery_after_settlement_failure(
            session_id, commit.assistant_message_id
        )
    _forget_live_turn(controller, store, continuation)
    await _save_user_message_rows(controller, owner, rows, refused=not settled)
    return result


async def _controller_settle_cancelled_native_commit(self, owner, continuation):
    """Settle an exact ACCEPTED owner without crossing provider dispatch."""
    from . import console_chat_controller as _source_controller
    from .console_native_commit import settle_accepted_durable_turn_owned
    commit = continuation.commit
    session_id = continuation.session_id
    terminal, status, content, report = _end_before_dispatch(self, owner, session_id)
    completion = await settle_accepted_durable_turn_owned(
        owner.store,
        continuation.preparation_id,
        fingerprint=continuation.fingerprint,
        terminal_state=terminal,
        content=content,
        persistence=owner.persistence,
        database=owner.database,
    )
    owner.caller_cancelled |= completion.caller_cancelled
    settled = (completion.settled and completion.error is None) or accepted_terminal_state_matches(
        owner.store,
        continuation.preparation_id,
        fingerprint=continuation.fingerprint,
        commit=commit,
        terminal_state=terminal,
        content=content,
    )
    if not self._ordinary_native_commit_current(owner):
        _drop_replaced_continuation(self, continuation.preparation_id)
        if not settled:
            return self._retain_original_native_commit_recovery(owner, commit)
        # The original terminal write completed. Do not resurrect its
        # deleted ACCEPTED checkpoint or publish into a replacement store.
        return _source_controller.ConsoleSubmitResult(
            True,
            False,
            report,
            session_id=session_id,
            user_message_id=commit.user_message_id,
            assistant_message_id=commit.assistant_message_id,
            terminal_status=status,
            origin=continuation.origin,
            queue_entry_id=continuation.queue_entry_id,
            committed_context_epoch=continuation.committed_context_epoch,
            preparation_id=continuation.preparation_id,
            provider_started=False,
        )
    if completion.error is not None:
        _source_controller.logger.warning(
            "Accepted turn settlement failed (exception_type={})",
            type(completion.error).__name__,
        )
    if not settled:
        owner.store.mark_dispatch_recovery_needed(
            session_id, commit.assistant_message_id
        )
        self._set_run_state(
            _source_controller.ConsoleRunState.blocked("Accepted turn is retained for recovery."),
            session_id=session_id,
        )
        return _source_controller.ConsoleSubmitResult(
            True,
            False,
            "Accepted turn is retained for recovery.",
            session_id=session_id,
            user_message_id=commit.user_message_id,
            assistant_message_id=commit.assistant_message_id,
            terminal_status=_source_controller.ConsoleRunStatus.BLOCKED,
            blocker=_source_controller.ConsoleSubmitBlocker.SETTLEMENT_FAILED,
            origin=continuation.origin,
            queue_entry_id=continuation.queue_entry_id,
            committed_context_epoch=continuation.committed_context_epoch,
            preparation_id=continuation.preparation_id,
            provider_started=False,
        )
    self._set_run_state(
        _source_controller.ConsoleRunState(status, report),
        session_id=session_id,
    )
    native = continuation.turn_context.reasoning_prefill
    if native is not None:  # Never sent, so the next message can still use it.
        self.release_reasoning_prefill(session_id, native.submission_id)
    self._release_ordinary_native_commit(owner)
    _forget_live_turn(self, owner.store, continuation)
    return _source_controller.ConsoleSubmitResult(
        True,
        False,
        report,
        session_id=session_id,
        user_message_id=commit.user_message_id,
        assistant_message_id=commit.assistant_message_id,
        terminal_status=status,
        origin=continuation.origin,
        queue_entry_id=continuation.queue_entry_id,
        committed_context_epoch=continuation.committed_context_epoch,
        preparation_id=continuation.preparation_id,
        provider_started=False,
    )


async def _controller_accept_durable_turn(
    self,
    *,
    session: ConsoleChatSession,
    preparation: ConsoleTurnPreparation,
    preparation_outcome: ConsolePreparationOutcome | None,
    prepared_continuation: _PreparedSendContinuation | None,
    echoed_user: ConsoleChatMessage,
    staged_title: str,
    staged_attachments: tuple[MessageAttachment, ...],
    resolution: ConsoleProviderResolution,
    provider_messages: list[dict[str, Any]],
    trace_source_messages: tuple[dict[str, Any], ...],
    retry_messages: list[dict[str, Any]],
    prefill: str | None,
    prefill_from_one_shot: bool,
    one_shot_prefill_revision: int | None,
    skill_bindings: tuple[Any, ...],
    skill_bundle_block: str,
    citation_repair_contract: CitationRepairContract | None,
    terminal_citation_finalizer: TerminalCitationFinalizer | None,
    turn_context: ConsoleTurnExecutionContext,
    origin: ConsoleSubmissionOrigin,
    queue_entry_id: str | None,
    committed_context_epoch: int,
    custody_acceptance_hook: Callable[[], None] | None,
    hook_context: str = "",
    _require_mixin_current: Callable[[], None] | None = None,
    _mixin_observation_revision: int | None = None,
    chat_start_authorization: AgentChatStartAuthorization | None = None,
) -> ConsoleSubmitResult:
    """Commit one durable owner, then enter its idempotent effect chain."""
    from . import console_chat_controller as _source_controller
    if chat_start_authorization is not None:
        required_action = self._native_start_project_required_action(
            session, resolution, turn_context
        )
        if required_action is not None:
            chat_start_authorization.withdrawal_reason = required_action
            return _source_controller.ConsoleSubmitResult(
                False,
                False,
                "Background start needs project setup.",
                session_id=session.id,
            )
    staged_identity = self.store.staged_durable_turn_identity_for(
        preparation.preparation_id
    )
    identity = self.store.stage_durable_turn_identity(
        session.id,
        preparation.preparation_id,
        title=staged_identity.title
        if staged_identity is not None
        else staged_title,
    )
    owner_ids = self.store.stage_durable_turn_owner_ids(
        session.id,
        preparation.preparation_id,
        user_message_id=echoed_user.id,
    )
    # This used to read `echoed_user.parent_message_id`, which is the
    # PERSISTED parent id that `_persist_new_message` assigns -- and this
    # echo was appended with `persist=False`, so it was ALWAYS None. Every
    # checkpointed turn was therefore written as a fresh DB root, forking
    # the conversation away from its own history on the second send
    # (TASK-22060).
    #
    # Resolve the nearest PERSISTED ancestor from the store's own tree
    # bookkeeping instead -- the identical walk `_persist_new_message`
    # performs, so the two persistence paths agree by construction rather
    # than by coincidence. `None` is not an error here: it is the
    # documented "true persisted root" answer, which is exactly what the
    # store does with it, and `insert_with_messages` validates a parent
    # only when one is given.
    parent_message_id = self.store.durable_parent_for_message(echoed_user.id)
    contributions = (
        (preparation_outcome.contribution,)
        if preparation_outcome is not None
        and preparation_outcome.contribution is not None
        else ()
    )
    continuation_gate = self.prompt_queue_coordinator.continuation_contribution(
        session.id, queue_entry_id
    )
    if continuation_gate is not None:
        contributions = (*contributions, continuation_gate)
    from .console_prompt_mixin_service import MixinAttemptContribution
    from .console_prompt_mixins import MixinAttemptWrite

    contributions = (
        *contributions,
        MixinAttemptContribution(
            MixinAttemptWrite(
                preparation.attempt_id,
                owner_ids.user_message_id,
                owner_ids.assistant_message_id,
                turn_context.prompt_mixins,
            )
        ),
    )
    acceptance = _source_controller.ConsoleDurableTurnAcceptance(
        conversation_id=identity.conversation_id,
        user_message_id=owner_ids.user_message_id,
        assistant_message_id=owner_ids.assistant_message_id,
        parent_message_id=parent_message_id,
        user_content=preparation.executed_draft,
        attachments=tuple(
            {
                "position": attachment.position,
                "data": attachment.data,
                "mime_type": attachment.mime_type,
                "display_name": attachment.display_name,
            }
            for attachment in staged_attachments
        ),
        preparation_id=preparation.preparation_id,
        attempt_id=preparation.attempt_id,
        origin=origin.value,
        queue_entry_id=queue_entry_id,
        frozen_authority=turn_context.library_authority,
        resolved_destination=turn_context.resolved_destination,
        reconstructability=_source_controller.send_reconstructability(
            preparation=preparation,
            echoed_user=echoed_user,
            sent_messages=provider_messages,
            saved_messages=retry_messages,
            skill_bindings=skill_bindings,
            mixins=turn_context.prompt_mixins.items,
            prepared=prepared_continuation,
            prefilled=prefill is not None or prefill_from_one_shot or turn_context.reasoning_prefill is not None,
            hook_owner=getattr(self, "_hooks_v2_submissions", {}).get(
                asyncio.current_task()
            ),
        ),
        contributions=contributions,
        continuation_receipt=self.prompt_queue_coordinator.continuation_receipt(
            session.id, queue_entry_id
        ),
        machine_followup_receipt=self.prompt_queue_coordinator.machine_followup_receipt(
            session.id, queue_entry_id
        ),
        agent_chat_start_attempt_id=(
            chat_start_authorization.request.attempt_id
            if chat_start_authorization
            else None
        ),
        agent_chat_start=(
            echoed_user.metadata.agent_chat_start
            if chat_start_authorization
            else None
        ),
        handoff_draft_revision=session.agent_handoff_revision
        if session.agent_handoff_state == "pending"
        else None,
    )
    from .console_send_diagnostics import record_send_stage
    native_owner = (
        self._register_ordinary_native_commit(session, acceptance)
        if chat_start_authorization is None
        else None
    )
    # TASK-33621.195: the reply's lock is reserved before its checkpoint commits
    # and lives while this acceptance owns the turn: until it returns, or while
    # it leaves a retained postcommit continuation (a paused turn whose card
    # still owns it). However it ends without publishing an owner, the release
    # in the finally below lets the lock go.
    acceptance_running = [True]
    commit_store = (
        self.store
        if chat_start_authorization is None
        else chat_start_authorization.store
    )

    def acceptance_owns_turn() -> bool:
        return acceptance_running[0] or (
            preparation.preparation_id in self._durable_postcommit_continuations
        )

    try:
        if chat_start_authorization is not None:
            if not await self._chat_start.accept(chat_start_authorization):
                return _source_controller.ConsoleSubmitResult(
                    False,
                    False,
                    "Background start was withdrawn.",
                    session_id=session.id,
                )
        elif not await self.store.drain_agent_handoff(session.id):
            return _source_controller.ConsoleSubmitResult(
                False, False, "Draft custody is unconfirmed.", session_id=session.id
            )
        if _require_mixin_current is not None:
            _require_mixin_current()
        record_send_stage("durable_commit")
        try:
            # TASK-22205: the ~10-statement BEGIN IMMEDIATE turn commit runs
            # off the event loop; the await is the dispatch-ordering barrier.
            if chat_start_authorization is not None:
                # Capture the exact store/database before the first await. Stop
                # may cancel its awaiter, but cannot detach this physical owner.
                from tldw_chatbook.DB.base_db import run_owned_db_call
                owned_store = chat_start_authorization.store
                owned_database = owned_store.persistence.db
                async def commit_owned_start():
                    # TASK-33621.195: the reply's lock, then its checkpoint.
                    callback = owned_store.commit_durable_turn
                    if getattr(owned_database, "is_memory_db", False):
                        return locked_durable_commit(
                            owned_store, callback, acceptance, acceptance_owns_turn
                        )
                    return await run_owned_db_call(
                        owned_database,
                        locked_durable_commit,
                        owned_store,
                        callback,
                        acceptance,
                        acceptance_owns_turn,
                    )
                chat_start_authorization.commit_worker = _source_controller.asyncio.create_task(
                    commit_owned_start()
                )
                commit = await _source_controller.asyncio.shield(
                    chat_start_authorization.commit_worker
                )
            else:
                from .console_native_commit import commit_durable_turn_owned
                if not self._ordinary_native_commit_current(native_owner):
                    return self._retain_original_native_commit_recovery(
                        native_owner
                    )
                completion = await commit_durable_turn_owned(
                    native_owner.store, acceptance, acceptance_owns_turn
                )
                native_owner.caller_cancelled = (
                    completion.caller_cancelled or native_owner.explicit_stop
                )
                native_owner.commit_error = completion.error
                commit = completion.commit
                if completion.error is not None:
                    fingerprint = (
                        native_owner.store.durable_acceptance_fingerprint_for(
                            preparation.preparation_id
                        )
                    )
                    recovered = (
                        native_owner.store.durable_turn_commit_for(
                            preparation.preparation_id, fingerprint=fingerprint
                        )
                        if fingerprint is not None
                        else None
                    )
                    if recovered is None:
                        raise completion.error
                    commit = recovered
                if commit is None:
                    raise RuntimeError(
                        "The ordinary save returned no committed owner."
                    )
                if not self._ordinary_native_commit_current(native_owner):
                    if custody_acceptance_hook is not None:
                        custody_acceptance_hook()
                    return self._retain_original_native_commit_recovery(
                        native_owner, commit
                    )
        except Exception as exc:  # noqa: BLE001 -- a failed commit is a retry, not a crash
            record_send_stage("durable_commit", "failed", error=exc)
            from tldw_chatbook.Agents.hooks_v2.continuations import (
                ContinuationAdmissionRefused,
            )
            if (
                native_owner is not None
                and not self._ordinary_native_commit_current(native_owner)
            ):
                return self._retain_original_native_commit_recovery(native_owner)
            if isinstance(exc, ContinuationAdmissionRefused):
                self._release_ordinary_native_commit(native_owner)
                # This exception originated inside the rolled-back transaction.
                # A generic persistence failure has no such certainty.
                cleanup_owner = self._preparation_by_id(preparation.preparation_id)
                owned_echo = bool(
                    cleanup_owner is not None
                    and cleanup_owner.session_id == session.id
                    and cleanup_owner.transient_user_message_id == echoed_user.id
                    and cleanup_owner.state is _source_controller.ConsoleTurnPreparationState.PAUSED
                )
                before_cleanup = self.store.conversation_context_epoch(session.id)
                self._abandon_preparation(preparation.preparation_id)
                try:
                    self.store.get_message(echoed_user.id)
                    echo_removed = False
                except KeyError:
                    echo_removed = True
                if (
                    owned_echo
                    and echo_removed
                    and self._preparation_by_id(preparation.preparation_id) is None
                ):
                    self.prompt_queue_coordinator.acknowledge_machine_rollback(
                        session.id,
                        queue_entry_id,
                        before_cleanup,
                        self.store.conversation_context_epoch(session.id),
                    )
                return self._block(
                    session.id, "Hook continuation is no longer current."
                )
            from tldw_chatbook.Agents.run_hooks import prompt_handed_off

            prompt_handed_off(required_write_ok=False)
            # TASK-22251: the user-facing copy stays deliberately generic, but
            # something must record WHICH failure occurred. `commit_durable_turn`
            # is a multi-step transaction -- conversation create, Library-policy
            # write, workspace validation, checkpoint insert -- and swallowing
            # the exception collapsed every one of them into a single sentence.
            # Two distinct causes ("Workspace registry is required for workspace
            # conversations" and "Unknown workspace: <id>") were previously
            # indistinguishable, and each needed a temporary print inside this
            # method to identify. Type only, never the message: an exception
            # string here can carry conversation or workspace identifiers.
            _source_controller.logger.warning(
                "Durable turn commit failed; turn refused (exception_type={})",
                type(exc).__name__,
            )
            if native_owner is not None:
                native_owner.store.pause_unreserved_failed_commit(
                    preparation.preparation_id, preparation.attempt_id
                )
                if native_owner.explicit_stop:  # TASK-33621.59: Stop wins
                    stopped = _controller_stop_failed_commit(
                        self, native_owner, preparation, origin, queue_entry_id
                    )
                    if stopped is not None:
                        return stopped
            return _source_controller.ConsoleSubmitResult(
                False,
                False,
                "Couldn't save the prepared turn. Retry or cancel.",
                session_id=session.id,
                user_message_id=echoed_user.id,
                origin=origin,
                queue_entry_id=queue_entry_id,
                preparation_id=preparation.preparation_id,
            )
        if chat_start_authorization is not None and (
            not self._chat_start.authorizes(chat_start_authorization, session.id)
            or self._agent_bridge is not chat_start_authorization.bridge
            or self._fleet_wake.runtime_owner_id
            != chat_start_authorization.runtime_owner_id
        ):
            raise PermissionError("chat start commit owner changed")
        if acceptance.handoff_draft_revision is not None:
            self.store.publish_agent_handoff_consumed(
                session.id, acceptance.handoff_draft_revision
            )
        if chat_start_authorization is not None:
            await self._chat_start.confirm_receipt(
                chat_start_authorization, commit.checkpoint
            )
        if origin is _source_controller.ConsoleSubmissionOrigin.MANUAL:
            self.prompt_mixin_service().publish_accepted_usage(
                session.id, turn_context.prompt_mixins,
                observed_revision=_mixin_observation_revision,
            )
        # The durable turn now exists even if later publication needs recovery.
        # Arm once here; replaying postcommit effects must not rearm a settled turn.
        self._arm_run_hooks_stop(session.id)
        if custody_acceptance_hook is not None:
            custody_acceptance_hook()
        record_send_stage("durable_commit", "succeeded")
        fingerprint = self.store.durable_acceptance_fingerprint_for(
            preparation.preparation_id
        )
        if fingerprint is None:
            raise RuntimeError("Durable acceptance fingerprint is unavailable.")
        citation_repair_session = (
            _source_controller.ConsoleCitationRepairSession(
                contract=citation_repair_contract,
                resolution=resolution,
            )
            if citation_repair_contract is not None
            else None
        )
        from tldw_chatbook.Agents.run_hooks import pending_prompt_handoff

        continuation = _source_controller._DurablePostcommitContinuation(
            preparation_id=preparation.preparation_id,
            fingerprint=fingerprint,
            session_id=session.id,
            origin=origin,
            queue_entry_id=queue_entry_id,
            hook_continuation=acceptance.continuation_receipt is not None,
            machine_followup=acceptance.machine_followup_receipt is not None,
            clean_draft=preparation.executed_draft,
            commit=commit,
            echoed_user_id=echoed_user.id,
            resolution=resolution,
            provider_messages=provider_messages,
            trace_source_messages=trace_source_messages,
            trace_capture_mode=preparation.capture_mode,
            trace_request=None,
            prefill=prefill,
            prefill_from_one_shot=prefill_from_one_shot,
            one_shot_prefill_revision=one_shot_prefill_revision,
            skill_bindings=skill_bindings,
            skill_bundle_block=skill_bundle_block,
            citation_repair_session=citation_repair_session,
            turn_context=turn_context,
            prepared=prepared_continuation,
            committed_context_epoch=committed_context_epoch,
            stream_signals=self._admit_capture_policy(
                session.id,
                origin,
                frozen_capture_enabled=(
                    preparation.capture_mode
                    is _source_controller.ConsoleTraceCaptureMode.CAPTURE_ON
                ),
                frozen_pii_redaction_enabled=preparation.pii_redaction_enabled,
                frozen_pii_ruleset_revision_id=(preparation.pii_ruleset_revision_id),
                frozen_next_trace_privacy_revision=(
                    preparation.next_trace_privacy_revision
                ),
            ),
            terminal_citation_finalizer=terminal_citation_finalizer,
            hook_context=hook_context,
            hook_handoff=pending_prompt_handoff(),
        )
        if native_owner is None:
            # An agent's start is saved under its own owner. From here Stop, close,
            # quit and a cancelled caller must find who ends its turn, as for a send.
            native_owner = self._register_ordinary_native_commit(session, acceptance)
        with self.store.durable_preparation_lock:
            self.store.validate_durable_acceptance_fingerprint(fingerprint)
            existing = self._durable_postcommit_continuations.get(
                preparation.preparation_id
            )
            if existing is not None and existing.fingerprint != fingerprint:
                raise RuntimeError("Durable continuation owner changed.")
            self._durable_postcommit_continuations[preparation.preparation_id] = (
                continuation
            )
            if continuation.hook_handoff is not None:
                continuation.hook_handoff.deferred = True
        trace_request = trace_error = None
        try:
            trace_request = await _build_trace_request_owned(
                self,
                native_owner,
                preparation,
                lambda: self._build_durable_trace_request(
                    preparation=preparation,
                    resolution=resolution,
                    provider_messages=self._provider_messages_with_prefill(
                        provider_messages,
                        prefill,
                    ),
                    trace_source_messages=trace_source_messages,
                    echoed_user_id=echoed_user.id,
                    committed_user_id=commit.user_message_id,
                    route=(
                        _source_controller.ConsoleRequestRoute.DIRECT_PREFILL
                        if prefill
                        else _source_controller.ConsoleRequestRoute.FRESH
                    ),
                ),
            )
        except Exception as exc:  # noqa: BLE001 - its type is logged where it is handled.
            trace_error = exc
        if not self._ordinary_native_commit_current(native_owner):
            _drop_replaced_continuation(self, preparation.preparation_id)
            _claim_user_message_rows(native_owner.store, commit)
            result = self._retain_original_native_commit_recovery(native_owner, commit)
            await _save_user_message_rows(
                self,
                native_owner,
                _user_message_rows(native_owner.store, commit),
                refused=trace_error is not None,
            )
            return result
        if trace_error is not None:
            if (
                native_owner.caller_cancelled
                and origin is _source_controller.ConsoleSubmissionOrigin.MANUAL
            ):
                # Stop, close or quit wins over the lost record (TASK-33621.59): the
                # turn ends here like any other cancelled one, without a trace card.
                # A queued or agent-started turn has none, so it is closed below.
                record_send_stage("trace_provenance", "failed", error=trace_error)
                # The lock that refused the record may still be held.
                _claim_user_message_rows(native_owner.store, commit)
                refused = True
                try:
                    result = await self.resume_durable_postcommit(
                        preparation.preparation_id,
                        continue_to_provider=native_owner.commit_error is None,
                    )
                    refused = (
                        result.terminal_status
                        is _source_controller.ConsoleRunStatus.BLOCKED
                    )
                    return result
                finally:
                    await _save_user_message_rows(
                        self,
                        native_owner,
                        _user_message_rows(native_owner.store, commit),
                        refused=refused,
                    )
            result = await self._handle_durable_trace_provenance_failure(
                continuation, trace_error, native_owner
            )
            return (
                _source_controller.replace(result, should_clear_draft=False)
                if native_owner.caller_cancelled
                or native_owner.commit_error is not None
                else result
            )
        if trace_request is not None:
            with self.store.durable_preparation_lock:
                current = self._durable_postcommit_continuations.get(
                    preparation.preparation_id
                )
                if current is not continuation:
                    raise RuntimeError("Durable continuation owner changed.")
                continuation = _source_controller.replace(continuation, trace_request=trace_request)
                self._durable_postcommit_continuations[
                    preparation.preparation_id
                ] = continuation
        if chat_start_authorization is not None:
            # Uncancelled, the start's own owner carries it on, as before.
            self._release_ordinary_native_commit(
                native_owner, only_if_not_cancelled=True
            )
        if native_owner.commit_error is not None:
            return await self.resume_durable_postcommit(
                preparation.preparation_id, continue_to_provider=False
            )
        return await self.resume_durable_postcommit(preparation.preparation_id)
    finally:
        self._release_ordinary_native_commit(native_owner)
        acceptance_running[0] = False
        from .console_dispatch_repository import release_unowned_dispatch_locks

        release_unowned_dispatch_locks(commit_store)


def _store_pause_unreserved_failed_commit(
    self: ConsoleChatStore, preparation_id: str, attempt_id: str
) -> bool:
    """Pause a send whose durable commit failed before its reservation.

    TASK-33621.53; the body of ``ConsoleChatStore.pause_unreserved_failed_commit``.
    The store's ``_pause_failed_durable_commit_locked`` pauses a failed commit
    only once it holds the reservation. A failure before that -- the store's
    preflight ("Durable identity owner changed." and its siblings) or the
    caller's "no committed owner" check -- left the preparation COMMITTING,
    which neither the card nor the shelf can end, so the conversation refused
    every later send. Take the same pause, and only while nothing else owns
    the commit: no reservation in flight, no commit recorded, and the exact
    attempt still COMMITTING.

    Args:
        self: The store that ran the failed commit.
        preparation_id: The failed send's preparation.
        attempt_id: The attempt that failed; a newer attempt is left alone.

    Returns:
        True when the preparation is now PAUSED(PERSISTENCE).
    """
    from loguru import logger

    from .console_turn_preparation import (
        ConsolePreparationPauseKind,
        ConsolePreparationTransition,
        ConsoleTurnPreparationState,
    )

    with self._preparation_lock:
        if (
            preparation_id in self._durable_commit_in_flight
            or preparation_id in self._durable_commit_by_preparation
        ):
            return False
        current = self._preparations_by_id.get(preparation_id)
        if current is None or current.attempt_id != attempt_id:
            return False
        paused = self.compare_and_set_preparation(
            current.session_id,
            ConsolePreparationTransition(
                preparation_id=preparation_id,
                expected_state=ConsoleTurnPreparationState.COMMITTING,
                new_state=ConsoleTurnPreparationState.PAUSED,
                pause_kind=ConsolePreparationPauseKind.PERSISTENCE,
                new_attempt_id=None,
            ),
        )
    if paused is None:
        return False
    logger.bind(
        session_id=current.session_id, preparation_id=preparation_id
    ).warning("console_durable_turn_commit_failed_before_reservation")
    return True


def _controller_stop_failed_commit(self, owner, preparation, origin, queue_entry_id):
    """Settle a send stopped during its failed durable commit as stopped.

    TASK-33621.59, owner decision 2026-10-29: Stop wins. The failed commit has
    paused the send as PERSISTENCE -- the store's own pause inside its
    reservation, or ``pause_unreserved_failed_commit`` before it -- and that
    pause's card offered Retry send although the user had asked to stop. The
    send is cancelled instead, as the card's Cancel send would: its echo goes
    and its text is put back as the draft. The result carries the restored
    draft revision, so the runtime puts the send's attachments back with it.

    Args:
        self: The controller whose ordinary save failed.
        owner: That save's native commit owner, explicitly stopped.
        preparation: The failed send's preparation.
        origin: The send's submission origin.
        queue_entry_id: The send's queue entry, if any.

    Returns:
        The STOPPED refusal, or None when the send is no longer exactly that
        attempt's PERSISTENCE pause; it then stays paused for its card.
    """
    from . import console_chat_controller as _source_controller
    from .console_turn_preparation import (
        SEND_STOPPED_COPY,
        ConsolePreparationPauseKind,
        ConsoleTurnPreparationState,
    )
    from .console_unsent_turn import held_question_saved

    preparation_id = preparation.preparation_id
    current = self.store.preparation_by_id(preparation_id)
    if (
        current is None
        or current.attempt_id != preparation.attempt_id
        or current.state is not ConsoleTurnPreparationState.PAUSED
        or current.pause_kind is not ConsolePreparationPauseKind.PERSISTENCE
    ):
        return None
    # The physical save is over; the store refuses to cancel under its owner.
    self._release_ordinary_native_commit(owner)
    cancelled = self.store.cancel_preparation(
        current.session_id,
        preparation_id,
        expected_state=ConsoleTurnPreparationState.PAUSED,
    )
    if cancelled is None:
        return None
    self._drop_preparation(
        preparation_id,
        expected_states=frozenset({ConsoleTurnPreparationState.CANCELLED}),
    )
    copy = SEND_STOPPED_COPY
    if held_question_saved(self.store, current):  # TASK-67411: Continue sent it
        copy = "Send stopped; the message is already in this chat."
    self._set_run_state(
        _source_controller.ConsoleRunState(
            _source_controller.ConsoleRunStatus.STOPPED, copy
        ),
        session_id=current.session_id,
    )
    return _source_controller.ConsoleSubmitResult(
        False,
        False,
        copy,
        session_id=current.session_id,
        terminal_status=_source_controller.ConsoleRunStatus.STOPPED,
        origin=origin,
        queue_entry_id=queue_entry_id,
        preparation_id=preparation_id,
        cancelled_draft_revision=cancelled.cancelled_draft_revision,
    )


def _store_retain_native_commit_owner(self, preparation_id: str, owner: object) -> None:
    """Protect queued cleanup with the controller's exact custody token."""
    if owner is None:
        raise TypeError("native commit owner must not be None")
    with self._preparation_lock:
        preparation = self._preparations_by_id.get(preparation_id)
        if preparation is None or preparation.session_id not in self._sessions:
            raise RuntimeError("Durable preparation is unavailable.")
        current = self._native_commit_owners_by_preparation.get(preparation_id)
        if current is owner:
            return
        if current is not None:
            raise RuntimeError("Durable native commit owner changed.")
        self._native_commit_owners_by_preparation[preparation_id] = owner


def _store_release_native_commit_owner(self, preparation_id: str, owner: object) -> bool:
    """Release cleanup protection only for this same retired operation."""
    with self._preparation_lock:
        if (
            owner is None
            or self._native_commit_owners_by_preparation.get(preparation_id)
            is not owner
        ):
            return False
        self._native_commit_owners_by_preparation.pop(preparation_id)
        return True


def _store_settle_accepted_durable_turn(
    self,
    preparation_id: str,
    *,
    fingerprint: ConsoleDurableAcceptanceFingerprint,
    terminal_state: str,
    content: str,
    metadata_json: str | None = None,
) -> bool:
    """Settle one live durable acceptance cancelled before provider entry.

        Args:
            preparation_id: Exact preparation retaining this committed turn.
            fingerprint: Original app-lifetime acceptance owner.
            terminal_state: Only stopped or failed; dispatch is never invented.
            content: Assistant terminal content.
            metadata_json: Optional terminal metadata object.

        Returns:
            True only after the existing atomic assistant/checkpoint settlement.
            A refused or failed claim preserves its recovery owner.
        """
    from . import console_chat_store as _source_store
    if not isinstance(fingerprint, _source_store.ConsoleDurableAcceptanceFingerprint):
        raise TypeError("fingerprint must be ConsoleDurableAcceptanceFingerprint")
    if terminal_state not in {"stopped", "failed"}:
        raise ValueError("Accepted turns may only settle as stopped or failed.")
    if preparation_id != fingerprint.preparation_id:
        return False
    from .console_native_commit import _ConsoleNativeBinding, _native_commit_binding
    binding = _native_commit_binding.get()
    if binding is not None and binding.store is self:
        if binding.turn_owner != fingerprint:
            return False
    else:
        persistence = self.persistence
        binding = _ConsoleNativeBinding(
            self, fingerprint, persistence, getattr(persistence, "db", None)
        )
    session_id = fingerprint.session_id
    assistant_id = fingerprint.assistant_message_id
    with self._generation_owner_scope(assistant_id):
        with self._preparation_lock:
            if (
                self.persistence is not binding.persistence
                or getattr(binding.persistence, "db", None) is not binding.database
            ):
                return False
            commit = self._durable_commit_by_preparation.get(preparation_id)
            preparation = self._preparations_by_id.get(preparation_id)
            session = self._sessions.get(session_id)
            current = self._dispatch_recoveries_by_session.get(session_id)
            if (
                self._durable_fingerprint_by_preparation.get(preparation_id)
                != fingerprint
                or commit is None
                or preparation is None
                or session is None
                or self._preparations_by_session.get(session_id) is not preparation
                or preparation.session_id != session_id
                or preparation.state is not _source_store.ConsoleTurnPreparationState.ACCEPTED
                or preparation.attempt_id != fingerprint.attempt_id
                or preparation.origin != fingerprint.origin
                or preparation.queue_entry_id != fingerprint.queue_entry_id
                or commit.identity.conversation_id != fingerprint.conversation_id
                or session.persisted_conversation_id != fingerprint.conversation_id
                or commit.user_message_id != fingerprint.user_message_id
                or commit.assistant_message_id != assistant_id
                or current is None
                or current.kind is not _source_store.ConsoleDispatchRecoveryKind.ACCEPTED
                or current.in_flight
                or not current.runtime_active
                or current.recovery_needed
                or current.preparation_id != preparation_id
                or current.conversation_id != fingerprint.conversation_id
                or current.assistant_message_id != assistant_id
                or current.checkpoint != commit.checkpoint
                or commit.checkpoint.state
                is not _source_store.ConsoleDispatchCheckpointState.ACCEPTED
                or commit.checkpoint.user_message_version
                != commit.user_message_version
                or commit.checkpoint.assistant_message_version
                != commit.assistant_message_version
                or assistant_id in self._generation_attempt_tokens
                or session_id in self._dispatch_recovery_generation_tokens
            ):
                return False
            nodes = self._nodes_by_session.get(session_id, {})
            user = nodes.get(fingerprint.user_message_id)
            assistant = nodes.get(assistant_id)
            if (
                user is None
                or assistant is None
                or user.role is not _source_store.ConsoleMessageRole.USER
                or assistant.role is not _source_store.ConsoleMessageRole.ASSISTANT
                or user.persisted_message_id != fingerprint.user_message_id
                or assistant.persisted_message_id != assistant_id
                or self._message_session_index.get(user.id) != session_id
                or self._message_session_index.get(assistant.id) != session_id
                or assistant.content not in {"", binding.expected_accepted_prefill}
                or "".join(
                    self._stream_chunks_by_message.get(assistant_id, [assistant.content])
                ) != binding.expected_accepted_prefill
            ):
                return False
            self._dispatch_recovery_message_baselines[session_id] = self._snapshot(
                assistant
            )
            claimed = current.with_in_flight(True)
            self._dispatch_recoveries_by_session[session_id] = claimed
        settled = False
        try:
            settled = self._settle_dispatch_recovery(
                session_id,
                assistant_message_id=assistant_id,
                terminal_state=terminal_state,
                content=content,
                metadata_json=metadata_json,
                _native_binding=binding,
            )
            return settled
        finally:
            if not settled:
                # Release only our exact claim, never a replacement owner.
                with self._preparation_lock:
                    if (
                        self._dispatch_recoveries_by_session.get(session_id)
                        is claimed
                    ):
                        self._release_dispatch_recovery_action(
                            session_id, assistant_id
                        )
                        restored = self._dispatch_recoveries_by_session[session_id]
                        self._dispatch_recoveries_by_session[session_id] = (
                            restored.with_runtime_truth(
                                runtime_active=False, recovery_needed=True
                            )
                        )
                        if (
                            restored.checkpoint is not None
                            and restored.checkpoint.origin == "queued"
                            and restored.checkpoint.queue_entry_id is not None
                        ):
                            self._dispatch_recovery_queue_hydration_pending.add(
                                session_id
                            )
                from .console_dispatch_repository import (
                    release_unowned_dispatch_locks,
                )

                release_unowned_dispatch_locks(self)


def _store_settle_dispatch_recovery(
    self,
    session_id: str,
    *,
    assistant_message_id: str,
    terminal_state: str,
    content: str,
    metadata_json: str | None = None,
    provider_continuation_json: str | None = None,
    provider_continuation: ProviderContinuationCheckpoint | None = None,
    contributions: Sequence[ConsolePromotionTransactionContribution] = (),
    on_durable_commit: Callable[[], object] | None = None,
    _native_binding: _ConsoleNativeBinding | None = None,
) -> bool:
    """Settle dispatch state while holding its generation owner."""
    from . import console_chat_store as _source_store

    def refused(status: str) -> bool:
        """Log which check refused the settlement, and refuse it."""
        persist_event(
            "console",
            "reply_settlement_refused",
            level=logging.WARNING,
            operation=terminal_state,
            status=status,
        )
        return False

    with self._preparation_lock:
        current = self._dispatch_recoveries_by_session.get(session_id)
        if (
            current is None
            or not current.in_flight
            or current.assistant_message_id != assistant_message_id
            or current.checkpoint is None
        ):
            return refused("not_claimed")
        checkpoint = current.checkpoint
        ephemeral = current.kind in {
            _source_store.ConsoleDispatchRecoveryKind.EPHEMERAL_ACCEPTED,
            _source_store.ConsoleDispatchRecoveryKind.EPHEMERAL_DISPATCH_STARTED,
        }
    if terminal_state == "discarded":
        self._invalidate_generation_attempt_locked(assistant_message_id)
    try:
        message = self._message_or_raise(assistant_message_id)
    except KeyError:
        message = None
    receipt_metadata_before: (
        tuple[_source_store.MessageMetadata | None, _source_store.VideoGenerationMetadata | None] | None
    ) = None
    terminal_receipt_id: str | None = None
    if (
        not ephemeral
        and terminal_state in {"complete", "failed"}
        and message is None
    ):
        return refused("message_missing")
    if (
        not ephemeral
        and terminal_state in {"complete", "failed"}
        and message is not None
    ):
        merged_metadata = (
            _source_store.json.loads(metadata_json) if metadata_json is not None else None
        )
        if merged_metadata is not None and type(merged_metadata) is not dict:
            raise _source_store.ConsoleDispatchSettlementError(
                "Terminal metadata must be an object."
            )
        receipt_metadata_before = self._terminal_metadata_snapshot(message)
        terminal_receipt_id = self._ensure_terminal_receipt(message.id)
        receipt_metadata_json = (
            message.video_metadata.to_json()
            if message.video_metadata is not None
            else message.metadata.to_json()
            if message.metadata is not None
            else None
        )
        # The caller may have joined Canvas cards or other local sidecars
        # that have not yet been published on the live message.
        if merged_metadata is None:
            merged_metadata = _source_store.json.loads(receipt_metadata_json or "{}")
        merged_metadata["terminal_receipt_id"] = terminal_receipt_id
        metadata_json = _source_store.json.dumps(
            merged_metadata, ensure_ascii=False, allow_nan=False
        )
    elif message is not None:
        self._pending_terminal_receipts.pop(message.id, None)
    committed_message_version: int | None = None
    if not ephemeral:
        persistence = _native_binding.persistence if _native_binding is not None else self.persistence
        repository = getattr(
            persistence,
            "console_dispatch_repository",
            None,
        )
        if repository is None:
            if message is not None and receipt_metadata_before is not None:
                self._restore_terminal_metadata(
                    message,
                    receipt_metadata_before,
                )
            return refused("repository_missing")
        try:
            if _native_binding is not None and (
                _native_binding.store is not self
                or self.persistence is not _native_binding.persistence
                or getattr(_native_binding.persistence, "db", None) is not _native_binding.database
            ):
                raise RuntimeError("Durable Console persistence owner changed.")
            result = repository.settle_with_assistant(
                _source_store.ConsoleAssistantSettlement(
                    assistant_message_id=assistant_message_id,
                    expected_checkpoint_state=checkpoint.state,
                    expected_checkpoint_revision=checkpoint.checkpoint_revision,
                    expected_user_message_version=checkpoint.user_message_version,
                    expected_assistant_message_version=(
                        checkpoint.assistant_message_version
                    ),
                    terminal_state=terminal_state,
                    content=content,
                    metadata_json=metadata_json,
                    terminal_receipt_id=terminal_receipt_id,
                    usage_json=(
                        message.usage.to_json()
                        if message is not None and message.usage is not None
                        else None
                    ),
                    provider_continuation_json=provider_continuation_json,
                    thinking_blocks_json=(
                        _source_store.dump_thinking_blocks_json(message.thinking)
                        if message is not None
                        else None
                    ),
                    contributions=tuple(contributions),
                )
            )
        except Exception as error:
            # TASK-32801.3: this is the terminal-settlement write. The
            # rollback below is correct and the caller's retry queue picks
            # the turn up again, but the failure itself left no trace
            # anywhere -- so a turn that never settles is indistinguishable
            # from one that settled cleanly, in the log and to the user.
            _source_store.logger.warning(
                "Console terminal settlement failed; rolled back and "
                "returning False (session_id={}, assistant_message_id={}, "
                "terminal_state={})",
                session_id,
                assistant_message_id,
                terminal_state,
            )
            if message is not None and receipt_metadata_before is not None:
                self._restore_terminal_metadata(
                    message,
                    receipt_metadata_before,
                )
            persist_failure("console", "reply_settlement_failed", error)
            return False
        if result.status is not _source_store.ConsoleDispatchResultStatus.COMMITTED:
            if message is not None and receipt_metadata_before is not None:
                self._restore_terminal_metadata(
                    message,
                    receipt_metadata_before,
                )
            return refused(result.status.value)
        committed_message_version = result.committed_message_version
        if message is not None and terminal_receipt_id is not None:
            self._commit_terminal_receipt(message.id)
        if on_durable_commit is not None:
            on_durable_commit()
    if message is not None:
        message.content = content
        message.status = terminal_state
        message.assistant_generation_state = terminal_state
        if metadata_json is not None and message.video_metadata is None:
            restored_metadata = _source_store.MessageMetadata.from_json(metadata_json)
            if restored_metadata is not None:
                message.metadata = restored_metadata
        message.provider_continuation = provider_continuation
        message.provider_continuation_message_version = committed_message_version
        message.provider_continuation_actions_enabled = False
        self._stream_chunks_by_message.pop(message.id, None)
        self._stream_materialized_counts.pop(message.id, None)
        self._bump_payload_revision(session_id)
    with self._preparation_lock:
        if self._dispatch_recoveries_by_session.get(session_id) is not current:
            raise RuntimeError("Dispatch recovery owner changed during settlement.")
        self._dispatch_recoveries_by_session.pop(session_id, None)
        self._dispatch_recovery_message_baselines.pop(session_id, None)
        self._dispatch_recovery_generation_tokens.pop(session_id, None)
        self._dispatch_recovery_queue_hydration_pending.discard(session_id)
    from .console_dispatch_repository import release_dispatch_lock

    release_dispatch_lock(self, assistant_message_id)  # TASK-33621.195: settled
    return True
