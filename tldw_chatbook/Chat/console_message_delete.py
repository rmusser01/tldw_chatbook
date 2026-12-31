"""Scoped Console message deletion: confirmation scope and exact subtree Undo.

TASK-33628.2 (Console UX review G1-02). Deleting a Console message removes
the message AND every message beneath it in the conversation tree. This
module owns the two facts the UI needs to make that safe:

* :class:`ConsoleDeleteScope` -- what one confirmed Delete would remove, and
  the copy that states it (the selected row's confirmation, the confirm
  button, and the counted receipt).
* :class:`ConsoleDeletedSubtree` -- everything needed to put exactly those
  messages back: the live node objects (same native ids, so selection,
  speech state and caches keyed by id stay valid), their tree position, the
  previous active leaf and durable cursor, and the committed tombstone
  versions that a version-checked undelete must still match.

The capture/restore pair works directly on the store's tree-registration
primitives -- the ones ``ConsoleChatStore._delete_message`` itself tears
down -- because ``console_chat_store.py`` is held by a size ratchet
(``Tests/Architecture/test_module_size_ratchet.py``) and must not grow.

TASK-33628.5: the Console's Delete and Undo run their durable halves off the
event loop (:func:`delete_subtree_off_loop`, :func:`restore_subtree_off_loop`)
-- a 3,000-message subtree held the loop for up to 1.8 s. The store is UI
thread state, so only the database work moves: the store's fork-source and
voice-promotion fences are taken on the loop before it starts and released
there once its result is applied, and the recovered-media hold is opened in
the thread that tombstones (it is per-thread). The synchronous
:func:`delete_subtree_for_undo`/:func:`restore_deleted_subtree` remain for
callers that are not on an event loop. Each save registers with
``console_durable_writes``, so app teardown waits for it before it ends the
store, and a Delete or Undo started once teardown has begun is refused.
"""

from __future__ import annotations

import asyncio
import contextvars
import functools
from contextlib import ExitStack, nullcontext
from dataclasses import dataclass, replace
from typing import Any, Callable, Mapping, TypeVar
from uuid import uuid4

from loguru import logger

from ..DB.ChaChaNotes_DB import ConflictError
from . import console_durable_writes as durable_writes
from .console_chat_models import ConsoleChatMessage
from .console_ephemeral import (
    BEING_SAVED_COPY,
    change_ordered_with_save,
    message_change_outside_save,
    refuse_change_above_running_turn,
)


class ConsoleDeleteUndoError(RuntimeError):
    """Undo was refused; the message is user-facing copy.

    Attributes:
        retryable: Nothing changed and the refusal may be transient (a busy
            database, a pending dispatch), so Undo can be offered again.
    """

    def __init__(self, message: str, *, retryable: bool = False) -> None:
        super().__init__(message)
        self.retryable = retryable


def _messages(count: int) -> str:
    return "message" if count == 1 else "messages"


def console_delete_receipt_copy(count: int) -> str:
    """Return the receipt for ``count`` removed messages.

    Args:
        count: How many transcript messages the delete removed.

    Returns:
        The receipt copy, singular for one message.
    """
    if count == 1:
        return "Deleted message from transcript."
    return f"Deleted {count} messages from transcript."


@dataclass(frozen=True)
class ConsoleDeleteScope:
    """What confirming Delete on ``message_id`` removes.

    Attributes:
        message_id: Native id of the selected message.
        subtree_ids: The selected message plus every descendant (all
            branches), as the store would tombstone them.
        off_branch_count: How many of those sit on other branches, out of
            view on the active path.
    """

    message_id: str
    subtree_ids: tuple[str, ...]
    off_branch_count: int = 0

    @property
    def removed_count(self) -> int:
        """Return how many messages the confirmed Delete removes."""
        return len(self.subtree_ids)

    @property
    def prompt(self) -> str:
        """Return the scoped question shown on the selected row."""
        later = self.removed_count - 1
        if later <= 0:
            return "Delete this message?"
        branches = (
            f" ({self.off_branch_count} on other branches)"
            if self.off_branch_count
            else ""
        )
        return f"Delete this message and {later} later {_messages(later)}{branches}?"

    @property
    def guide(self) -> str:
        """Return the row legend while the confirmation is pending."""
        kept = "it" if self.removed_count == 1 else "them"
        return (
            f"{self.prompt} {self.confirm_label} to confirm, Cancel to keep "
            f"{kept}. Undo is offered right after."
        )

    @property
    def confirm_label(self) -> str:
        """Return the confirm button label, naming the real count."""
        return f"Delete {self.removed_count} {_messages(self.removed_count)}"


def console_delete_scope(store: Any, message_id: str) -> ConsoleDeleteScope:
    """Measure what deleting ``message_id`` would remove right now.

    Args:
        store: The Console store holding the message.
        message_id: Native id of the selected message.

    Returns:
        The subtree the delete would tombstone, and how much of it sits off
        the active branch.

    Raises:
        KeyError: The message is no longer in the store.
    """
    subtree = tuple(store.subtree_message_ids(message_id))
    active = set(
        store.active_path_message_ids(store.session_id_for_message(message_id))
    )
    return ConsoleDeleteScope(
        message_id=message_id,
        subtree_ids=subtree,
        off_branch_count=sum(1 for node_id in subtree if node_id not in active),
    )


@dataclass(frozen=True)
class ConsoleDeletedSubtree:
    """Evidence needed to undo one confirmed subtree delete exactly."""

    session_id: str
    root_id: str
    parent_id: str | None
    sibling_index: int
    nodes: tuple[ConsoleChatMessage, ...]
    parents: Mapping[str, str | None]
    on_active_path: bool
    previous_active_leaf: str | None
    conversation_id: str | None
    previous_cursor: tuple[str | None, str | None] | None
    restored_tree_ids: frozenset[str]
    pending_persistence_ids: frozenset[str]
    failed_retry_ids: frozenset[str]
    variant_restored_ids: frozenset[str]
    speech_revisions: Mapping[str, int]
    completion_generations: Mapping[str, int]
    tool_markers: tuple[tuple[str | None, ConsoleChatMessage], ...]
    tombstones: tuple[tuple[str, int], ...] = ()
    receipt_id: str | None = None
    temporary: bool = False

    @property
    def count(self) -> int:
        """Return how many messages the delete removed."""
        return len(self.nodes)

    @property
    def node_ids(self) -> tuple[str, ...]:
        """Return the removed native ids, parent first."""
        return tuple(node.id for node in self.nodes)


def capture_deleted_subtree(store: Any, message_id: str) -> ConsoleDeletedSubtree:
    """Snapshot the subtree rooted at ``message_id`` BEFORE it is deleted.

    Args:
        store: The Console store about to delete the subtree.
        message_id: Native id of the subtree's root message.

    Returns:
        Everything Undo needs to re-register the subtree exactly; its
        ``tombstones`` stay empty until :func:`with_committed_tombstones`.

    Raises:
        KeyError: The message is no longer in the store.
    """
    session_id = store.session_id_for_message(message_id)
    nodes_by_id = store._nodes_by_session.get(session_id, {})
    children = store._children_by_parent.get(session_id, {})
    parent_id = store._native_parent_by_message.get(message_id)
    siblings = children.get(parent_id, [])
    # Pre-order that keeps each parent's child order, so re-registration
    # rebuilds every child list exactly as it was.
    ordered: list[ConsoleChatMessage] = []
    parents: dict[str, str | None] = {}
    stack: list[tuple[str, str | None]] = [(message_id, parent_id)]
    while stack:
        node_id, node_parent = stack.pop()
        ordered.append(nodes_by_id[node_id])
        parents[node_id] = node_parent
        stack.extend((child, node_id) for child in reversed(children.get(node_id, [])))
    ids = set(parents)
    session = store._sessions.get(session_id)
    conversation_id = getattr(session, "persisted_conversation_id", None)
    database = getattr(store.persistence, "db", None) if store.persistence else None
    cursor_reader = getattr(database, "get_conversation_active_cursor", None)
    previous_cursor = (
        tuple(cursor_reader(conversation_id))
        if conversation_id is not None and callable(cursor_reader)
        else None
    )
    return ConsoleDeletedSubtree(
        session_id=session_id,
        root_id=message_id,
        parent_id=parent_id,
        sibling_index=(
            siblings.index(message_id) if message_id in siblings else len(siblings)
        ),
        nodes=tuple(ordered),
        parents=parents,
        on_active_path=message_id in store.active_path_message_ids(session_id),
        previous_active_leaf=store._active_leaf_by_session.get(session_id),
        conversation_id=conversation_id,
        previous_cursor=previous_cursor,
        restored_tree_ids=frozenset(ids & store._restored_tree_message_ids),
        pending_persistence_ids=frozenset(ids & store._pending_persistence_message_ids),
        failed_retry_ids=frozenset(ids & store._failed_retry_message_ids),
        variant_restored_ids=frozenset(ids & store._variant_restored_message_ids),
        speech_revisions={
            node_id: store._message_speech_revisions.get(node_id, 0) for node_id in ids
        },
        completion_generations={
            node_id: store._message_completion_generations.get(node_id, 0)
            for node_id in ids
        },
        tool_markers=tuple(store._tool_markers_by_session.get(session_id, ())),
        temporary=getattr(session, "ephemeral", False),
    )


def with_committed_tombstones(
    store: Any,
    deleted: ConsoleDeletedSubtree,
    *,
    committed_ids: tuple[str, ...] | None = None,
) -> ConsoleDeletedSubtree:
    """Record the tombstone versions the delete just committed.

    Args:
        store: The Console store the delete ran on.
        deleted: The pre-delete capture.
        committed_ids: The persisted ids the durable delete tombstoned. The
            DB deletes its whole ``parent_message_id`` subtree, which can hold
            rows that are never store nodes (tool-role rows, empty rows), so
            these -- not the captured nodes -- are what Undo must restore.
            ``None`` falls back to the captured nodes' persisted ids.

    Returns:
        ``deleted`` carrying the committed ``(message_id, version)``
        tombstones, or ``deleted`` unchanged when nothing was persisted.
    """
    database = getattr(store.persistence, "db", None) if store.persistence else None
    persisted = (
        list(committed_ids) if committed_ids is not None else _node_saved_ids(deleted)
    )
    tombstones = _committed_tombstones(database, persisted)
    return deleted if tombstones is None else replace(deleted, tombstones=tombstones)


def _node_saved_ids(deleted: ConsoleDeletedSubtree) -> list[str]:
    """The captured nodes' saved ids (read on the event loop)."""
    return [
        node.persisted_message_id for node in deleted.nodes if node.persisted_message_id
    ]


def _committed_tombstones(
    database: Any, persisted: list[str]
) -> tuple[tuple[str, int], ...] | None:
    """Read the committed ``(id, version)`` tombstones; reads no store state.

    Returns:
        The tombstones, or ``None`` when nothing was saved or the database
        cannot say.
    """
    reader = getattr(database, "get_message_tombstones", None)
    if not persisted or not callable(reader):
        return None
    return tuple(
        (str(row["message_id"]), int(row["version"])) for row in reader(persisted)
    )


def delete_subtree_for_undo(
    store: Any, message_id: str
) -> tuple[ConsoleDeletedSubtree, tuple[str, ...]]:
    """Delete ``message_id`` and its subtree, keeping what Undo needs.

    While Undo is possible, the controller retains failed retry inputs and
    recovered-media reference release is held back. If the delete stands,
    call ``console_subtree_delete.finalize_subtree_delete`` with the snapshot's
    session and native ids and release the returned persisted ids.

    Args:
        store: The Console store to delete from.
        message_id: Native id of the subtree's root message.

    Returns:
        The Undo snapshot, and the persisted ids whose reference release
        was held back.

    Raises:
        ValueError: The temporary chat is being saved, or a reply is running below.
        Exception: Whatever ``store.delete_message`` raised.
    """
    from . import console_subtree_delete as subtree

    session_id = store.session_id_for_message(message_id)
    with (
        message_change_outside_save(store, message_id),
        store._fork_source_transition(session_id),
    ):
        refuse_change_above_running_turn(
            store, session_id, message_id, changing="deleting"
        )
        store.invalidate_response_rule_source(session_id, "source_deleted")
        store._bump_display_revision_for_message(message_id)
        plan = subtree.plan_subtree_delete(store, message_id)
        deleted = capture_deleted_subtree(store, message_id)
        deleted, rows, held = _write_undoable_subtree(
            type(store), store.persistence, plan, deleted
        )
        subtree.apply_subtree_delete(
            store, plan, rows, for_undo=True, undo_open=bool(deleted.receipt_id)
        )
        return deleted, held


def _write_undoable_subtree(
    store_type: type, persistence: Any, plan: Any, deleted: ConsoleDeletedSubtree
) -> tuple[ConsoleDeletedSubtree, list[dict[str, Any]], tuple[str, ...]]:
    """Write tombstones and their Undo together and retain media references during the choice."""
    from . import console_subtree_delete as subtree

    db = getattr(persistence, "db", None)
    receipt_id = (
        str(uuid4())
        if plan.anchor and plan.conversation_id and db is not None
        else None
    )
    hold = getattr(persistence, "hold_recovered_media_release", None)
    with hold() if callable(hold) else nullcontext(None) as held:
        rows = subtree.write_subtree_delete(
            store_type, persistence, plan, undo_receipt_id=receipt_id
        )
    tombstones = tuple((str(row["message_id"]), int(row["version"])) for row in rows)
    return (
        replace(
            deleted, tombstones=tombstones, receipt_id=receipt_id if rows else None
        ),
        rows,
        tuple(held or ()),
    )


def restore_deleted_subtree(store: Any, deleted: ConsoleDeletedSubtree) -> None:
    """Put exactly the deleted messages back, durably and in memory.

    The durable half is one version-checked transaction: every tombstone
    must still be at the version this delete wrote, or nothing changes.

    Args:
        store: The Console store the delete ran on.
        deleted: The snapshot :func:`delete_subtree_for_undo` returned.

    Raises:
        ConsoleDeleteUndoError: The conversation changed so Undo is unsafe.
    """
    session_id = deleted.session_id
    with ExitStack() as fences:
        fences.enter_context(change_ordered_with_save(store, session_id))
        _check_restorable(store, deleted)
        fences.enter_context(store._fork_source_transition(session_id))
        if deleted.tombstones:
            restorer = _restorer(store)
            try:
                with store._dispatch_branch_mutation(session_id):
                    restored_rows = _restore_committed(
                        store.persistence, restorer, deleted
                    )
            except Exception as exc:  # noqa: BLE001 - mapped to user-facing copy
                raise _undo_error(deleted, exc) from exc
            _rebind_versions(deleted, restored_rows)
        _reinsert(store, deleted)
        if deleted.on_active_path and not deleted.tombstones:
            store._persist_active_leaf(session_id, deleted.previous_active_leaf)
    _reconcile_restored(store, deleted)


def _check_restorable(store: Any, deleted: ConsoleDeletedSubtree) -> None:
    """Refuse an Undo the conversation can no longer take back."""
    session_id = deleted.session_id
    if session_id not in store._sessions:
        raise ConsoleDeleteUndoError("This conversation is no longer open.")
    if deleted.temporary:  # nothing would write the restored messages
        if not store._sessions[session_id].ephemeral:
            raise ConsoleDeleteUndoError(
                "This chat was saved without these messages, so they can't be restored."
            )
        if session_id in store._ephemeral_promotion_reservations:
            raise ConsoleDeleteUndoError(BEING_SAVED_COPY, retryable=True)
    live_nodes = store._nodes_by_session.get(session_id, {})
    if deleted.parent_id is not None and deleted.parent_id not in live_nodes:
        raise ConsoleDeleteUndoError(
            "The message these belonged under is gone, so they can't be restored."
        )
    if any(node_id in store._message_session_index for node_id in deleted.node_ids):
        raise ConsoleDeleteUndoError("These messages are already back.")


def _restorer(store: Any) -> Callable[..., Any]:
    restorer = getattr(store.persistence, "restore_message_subtree", None)
    if not callable(restorer):
        raise ConsoleDeleteUndoError("Saved messages can't be restored here.")
    return restorer


def _restore_kwargs(deleted: ConsoleDeletedSubtree) -> dict[str, Any]:
    return {
        "tombstones": deleted.tombstones,
        "conversation_id": deleted.conversation_id,
        "active_cursor": deleted.previous_cursor if deleted.on_active_path else None,
    }


def _restore_committed(
    persistence: Any, restorer: Callable[..., Any], deleted: ConsoleDeletedSubtree
) -> Any:
    if deleted.receipt_id is None:
        return restorer(**_restore_kwargs(deleted))
    from .console_delete_receipts import settle_delete_receipt

    rows = settle_delete_receipt(persistence, deleted.receipt_id, "undo")
    if rows is None:
        raise ConflictError("This Undo choice has already closed.")
    return rows


def _undo_error(
    deleted: ConsoleDeletedSubtree, exc: BaseException
) -> ConsoleDeleteUndoError:
    """Map a durable-undelete failure to the copy Undo shows."""
    if isinstance(exc, ConflictError):  # a tombstone moved since the delete
        return ConsoleDeleteUndoError(
            "These messages changed after they were deleted, so Undo "
            "can't restore them."
        )
    if isinstance(exc, ValueError):  # pending dispatch owns the branch
        return ConsoleDeleteUndoError(str(exc), retryable=True)
    # A storage refusal: nothing changed.
    logger.bind(conversation_id=deleted.conversation_id).warning(
        "Console delete Undo failed in storage: {}", type(exc).__name__
    )
    return ConsoleDeleteUndoError(
        "Undo couldn't finish; the messages are still deleted. Try "
        "Undo again, or choose Done to keep the delete.",
        retryable=True,
    )


def _reconcile_restored(store: Any, deleted: ConsoleDeletedSubtree) -> None:
    """Project the restored rows to Sync v2; best-effort, as for deletes."""
    if (
        deleted.receipt_id is None
        and deleted.tombstones
        and deleted.conversation_id is not None
    ):
        try:
            store._reconcile_restored_chat_sync_intents(
                deleted.session_id, deleted.conversation_id
            )
        except Exception:  # noqa: BLE001 - projection is best-effort, as for deletes
            logger.warning("Failed to project restored Console messages to Sync v2")


_Result = TypeVar("_Result")
_Settled = TypeVar("_Settled")


async def run_durable_off_loop(
    database: Any,
    call: Callable[[], _Result],
    settle: Callable[[_Result | None, BaseException | None], _Settled],
    *,
    store: Any = None,
    read_only: bool = False,
) -> _Settled:
    """Run ``call`` off the event loop; ``settle`` its outcome on the loop.

    ``settle(result, error)`` runs exactly once, on the event-loop thread, as
    soon as ``call`` finishes -- even when the task awaiting this coroutine
    was cancelled meanwhile. Cancelling a task does not stop the thread
    already running ``call`` (lessons-testing-evidence: "Cancelling a
    Textual worker does not cancel its underlying thread"), so what
    ``settle`` applies and releases -- the store's view of the write, the
    store's fences -- always is, and never before the write has finished.

    A ``:memory:`` ChaChaNotes database is thread-local: another thread would
    open an empty one. ``call`` runs inline for it (the ``_run_fork_io``
    precedent), as it does with no database. Off the loop, ``call`` runs
    through ``run_finite_local_worker``, so the pool thread keeps no
    ChaChaNotes connection a backup's local pause could not drain
    (TASK-34100.16.1.5).

    Args:
        database: The ChaChaNotes database ``call`` writes, if any.
        call: The durable work; it must read no UI-thread state.
        settle: Receives ``call``'s result or the exception it raised.
        store: The Console store the work is for; app teardown waits for
            ``settle`` before it ends that store.
        read_only: Retire a lookup handle without a WAL checkpoint.

    Returns:
        What ``settle`` returned.

    Raises:
        Exception: What ``settle`` raised.
    """
    from ..Backup_Recovery.participants import run_finite_local_worker

    if database is None or getattr(database, "is_memory_db", False):
        try:
            result = call()
        except Exception as exc:  # noqa: BLE001 - handed to settle
            return settle(None, exc)
        return settle(result, None)
    loop = asyncio.get_running_loop()
    outcome: asyncio.Future[_Settled] = loop.create_future()

    def finished(work: asyncio.Future[_Result]) -> None:
        error = asyncio.CancelledError() if work.cancelled() else work.exception()
        try:
            value = settle(None if error is not None else work.result(), error)
        except BaseException as exc:  # noqa: BLE001 - handed to the awaiter
            if not outcome.done():
                outcome.set_exception(exc)
        else:
            if not outcome.done():
                outcome.set_result(value)

    def retrieved(done: asyncio.Future[_Settled]) -> None:
        # An awaiter cancelled meanwhile never reads the outcome.
        if not done.cancelled():
            done.exception()

    def owned_call() -> _Result:
        from ..DB.base_db import operation_owned_connection

        with operation_owned_connection(database, read_only=read_only):
            return call()

    work = loop.run_in_executor(
        None,
        functools.partial(
            contextvars.copy_context().run, run_finite_local_worker, owned_call
        ),
    )
    work.add_done_callback(finished)
    outcome.add_done_callback(retrieved)
    if store is not None:
        durable_writes.track(store, outcome)
    return await asyncio.shield(outcome)


async def delete_subtree_off_loop(
    store: Any, message_id: str
) -> tuple[ConsoleDeletedSubtree, tuple[str, ...]]:
    """:func:`delete_subtree_for_undo` with its durable write off the loop.

    The store's fork-source and voice-promotion fences are taken here, on
    the event loop, before anything is read, and released there once the
    write's result has been applied to the store. The recovered-media hold
    opens in the thread that tombstones, so it holds exactly that delete's
    references.

    Args:
        store: The Console store to delete from.
        message_id: Native id of the subtree's root message.

    Returns:
        The Undo snapshot, and the persisted ids whose reference release
        was held back.

    Raises:
        ConsoleClosingError: The app is closing; nothing was started.
        KeyError: The message is no longer in the store.
        ValueError: A reply or a pending dispatch owns the branch.
        Exception: Whatever the durable delete raised; nothing changed.
    """
    from . import console_subtree_delete as subtree

    durable_writes.admit(store)
    if store._sessions[store.session_id_for_message(message_id)].ephemeral:
        # Nothing to write, and no await for a save of the chat to start in.
        return delete_subtree_for_undo(store, message_id)
    fences = ExitStack()
    with ExitStack() as unwind:
        unwind.push(fences)
        fences.enter_context(
            store._fork_source_transition(store.session_id_for_message(message_id))
        )
        plan = subtree.plan_subtree_delete(store, message_id)
        deleted = capture_deleted_subtree(store, message_id)
        unwind.pop_all()
    persistence = store.persistence
    database = getattr(persistence, "db", None) if persistence is not None else None
    store_type = type(store)
    abandoned = applied = False

    def durable() -> tuple[
        ConsoleDeletedSubtree, list[dict[str, Any]], tuple[str, ...]
    ]:
        return _write_undoable_subtree(store_type, persistence, plan, deleted)

    def settle(
        result: tuple[ConsoleDeletedSubtree, list[dict[str, Any]], tuple[str, ...]]
        | None,
        error: BaseException | None,
    ) -> tuple[ConsoleDeletedSubtree, tuple[str, ...]]:
        nonlocal applied
        with fences:
            if error is not None:
                raise error
            assert result is not None
            undo, rows, held = result
            subtree.apply_subtree_delete(
                store, plan, rows, for_undo=not abandoned, undo_open=bool(undo.receipt_id)
            )
            applied = True
        return undo, held

    try:
        return await run_durable_off_loop(database, durable, settle, store=store)
    except asyncio.CancelledError:
        # The write still settles on the loop. With no caller to receive
        # the Undo snapshot, finalize once, whichever side completed first.
        abandoned = True
        if applied:
            subtree.finalize_subtree_delete(store, plan.session_id, plan.subtree_ids)
        raise


async def restore_subtree_off_loop(store: Any, deleted: ConsoleDeletedSubtree) -> None:
    """:func:`restore_deleted_subtree` with its durable undelete off the loop.

    Args:
        store: The Console store the delete ran on.
        deleted: The snapshot :func:`delete_subtree_off_loop` returned.

    Raises:
        ConsoleDeleteUndoError: Undo is unsafe or did not finish.
    """
    try:
        durable_writes.admit(store)
    except durable_writes.ConsoleClosingError as exc:
        raise ConsoleDeleteUndoError(
            "Chatbook is closing, so Undo can't run. The messages stay deleted."
        ) from exc
    if not deleted.tombstones:
        restore_deleted_subtree(store, deleted)
        return
    _check_restorable(store, deleted)
    session_id = deleted.session_id
    fences = ExitStack()
    fences.enter_context(store._fork_source_transition(session_id))
    with ExitStack() as unwind:
        unwind.push(fences)
        restorer = _restorer(store)
        unwind.pop_all()
    database = getattr(store.persistence, "db", None)
    session = store._sessions.get(session_id)
    conversation_id = getattr(session, "persisted_conversation_id", None)
    branch_transaction = type(store)._dispatch_branch_transaction
    persistence = store.persistence

    def durable() -> Any:
        with branch_transaction(database, conversation_id):
            return _restore_committed(persistence, restorer, deleted)

    def settle(rows: Any, error: BaseException | None) -> None:
        with fences:
            if error is not None:
                raise _undo_error(deleted, error) from error
            _rebind_versions(deleted, rows)
            try:
                _check_restorable(store, deleted)
            except ConsoleDeleteUndoError as exc:  # changed while it was saving
                raise ConsoleDeleteUndoError(
                    "The messages were restored, but this chat changed "
                    "meanwhile. Reopen it to see them."
                ) from exc
            _reinsert(store, deleted)
        _reconcile_restored(store, deleted)

    await run_durable_off_loop(database, durable, settle, store=store)


def _rebind_versions(deleted: ConsoleDeletedSubtree, rows: Any) -> None:
    """Teach restored nodes the versions the undelete committed.

    Delete and undelete each bump a row's version, so a node that cached its
    pre-delete version would fail its next version-checked write (Regenerate,
    a manual variant) with ConflictError and lose that generation.
    """
    versions = {
        str(row["message_id"]): int(row["version"]) for row in rows or () if row
    }
    for node in deleted.nodes:
        version = versions.get(node.persisted_message_id or "")
        if (
            version is not None
            and type(node.provider_continuation_message_version) is int
        ):
            node.provider_continuation_message_version = version


def _reinsert(store: Any, deleted: ConsoleDeletedSubtree) -> None:
    session_id = deleted.session_id
    for node in deleted.nodes:
        store._register_tree_node(
            session_id, node, parent_native_id=deleted.parents[node.id]
        )
    siblings = store._children_by_parent[session_id][deleted.parent_id]
    siblings.remove(deleted.root_id)
    siblings.insert(min(deleted.sibling_index, len(siblings)), deleted.root_id)
    store._restored_tree_message_ids.update(deleted.restored_tree_ids)
    store._pending_persistence_message_ids.update(deleted.pending_persistence_ids)
    store._failed_retry_message_ids.update(deleted.failed_retry_ids)
    store._variant_restored_message_ids.update(deleted.variant_restored_ids)
    store._message_speech_revisions.update(deleted.speech_revisions)
    store._message_completion_generations.update(deleted.completion_generations)
    restored = set(deleted.node_ids)
    current = store._tool_markers_by_session.get(session_id, [])
    live = {id(marker) for _anchor, marker in current}
    captured = {id(marker) for _anchor, marker in deleted.tool_markers}
    markers = [
        (anchor, marker)
        for anchor, marker in deleted.tool_markers
        if anchor in restored or id(marker) in live
    ] + [(anchor, marker) for anchor, marker in current if id(marker) not in captured]
    for anchor, marker in markers:
        if anchor in restored:
            store._message_session_index[marker.id] = session_id
    if markers:
        store._tool_markers_by_session[session_id] = markers
    if deleted.on_active_path:
        store._active_leaf_by_session[session_id] = deleted.previous_active_leaf
    store._recompute_active_path(session_id)
    store._bump_payload_revision(session_id)
    if deleted.on_active_path:
        store._bump_conversation_context_epoch(session_id)
