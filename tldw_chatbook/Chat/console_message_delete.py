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

TASK-33628.3: both counts are the rows the durable delete removes. The
database delete tombstones every live row beneath the selected one, and some
are never transcript nodes -- a tool-role row, an empty row, a hidden flat
root -- so the scope reads them with the statement the delete runs
(``CharactersRAGDB.get_message_subtree_ids``, from the seeds the delete is
given) and the receipt counts the committed tombstones, which are exactly
what Undo restores.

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
from typing import Any, Callable, Iterable, Mapping, TypeVar

from loguru import logger

from ..DB.ChaChaNotes_DB import ConflictError
from . import console_durable_writes as durable_writes
from .console_chat_models import ConsoleChatMessage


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
    """Return the last-action copy for ``count`` removed messages.

    ``count`` is every row the delete removed (TASK-33628.3), including saved
    rows the transcript never shows, such as a tool result or an empty reply.
    The wording still says "from transcript", as it did before: changing it
    to the receipt heading's "Deleted N messages." waits for TASK-42242, which
    makes the test that pins it runnable, and is TASK-33628.31.

    Args:
        count: How many messages the delete removed: its transcript
            messages, saved or not, plus the other saved rows it removed.

    Returns:
        The copy, singular for one message.
    """
    if count == 1:
        return "Deleted message from transcript."
    return f"Deleted {count} messages from transcript."


def _never_shown(
    row_ids: Iterable[str] | None, shown_row_ids: Iterable[str | None]
) -> tuple[str, ...]:
    """Return the saved rows in ``row_ids`` beyond the subtree's own nodes.

    The durable delete tombstones every live row beneath the selected one by
    saved parent link: a tool-role row (never a store node), an empty row
    (dropped when the chat is opened) and a hidden flat root are among them
    (TASK-33628.3), and so is a row the transcript's tree hangs elsewhere
    (TASK-33628.29).

    Args:
        row_ids: The saved rows the delete tombstones (or would).
        shown_row_ids: The saved ids of the subtree's transcript nodes.

    Returns:
        The rest, in ``row_ids`` order.
    """
    shown = set(shown_row_ids)
    return tuple(row_id for row_id in row_ids or () if row_id not in shown)


@dataclass(frozen=True)
class ConsoleDeleteScope:
    """What confirming Delete on ``message_id`` removes.

    Attributes:
        message_id: Native id of the selected message.
        subtree_ids: The selected message plus every descendant (all
            branches) in the transcript's tree.
        off_branch_count: How many of those sit on other branches, out of
            view on the active path.
        hidden_row_ids: Saved rows the durable delete also tombstones beyond
            the subtree's transcript nodes (TASK-33628.3), read with the
            statement the delete runs: tool-role rows, empty rows, hidden flat
            roots -- and, where the transcript's tree disagrees with the saved
            parent links, rows it shows elsewhere (TASK-33628.29).
    """

    message_id: str
    subtree_ids: tuple[str, ...]
    off_branch_count: int = 0
    hidden_row_ids: tuple[str, ...] = ()

    @property
    def removed_count(self) -> int:
        """Return how many messages the confirmed Delete removes.

        Every transcript node in the subtree, saved or not, plus every other
        saved row the durable delete tombstones.
        """
        return len(self.subtree_ids) + len(self.hidden_row_ids)

    def same_rows(self, other: ConsoleDeleteScope) -> bool:
        """Return whether ``other`` removes exactly the rows this one does."""
        return set(self.subtree_ids) == set(other.subtree_ids) and set(
            self.hidden_row_ids
        ) == set(other.hidden_row_ids)

    @property
    def prompt(self) -> str:
        """Return the scoped question shown on the selected row.

        It names how many removed messages sit on other branches, and how
        many the transcript does not show (owner decision 2026-12-11), in
        one note; a count of none is left out.
        """
        later = self.removed_count - 1
        if later <= 0:
            return "Delete this message?"
        notes = [
            f"{count} {label}"
            for count, label in (
                (self.off_branch_count, "on other branches"),
                (len(self.hidden_row_ids), "not shown"),
            )
            if count
        ]
        note = f" ({', '.join(notes)})" if notes else ""
        return f"Delete this message and {later} later {_messages(later)}{note}?"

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

    Reads the database on the calling thread; the Console's Delete flow uses
    :func:`console_delete_scope_off_loop`.

    Args:
        store: The Console store holding the message.
        message_id: Native id of the selected message.

    Returns:
        The subtree the delete would tombstone, how much of it sits off the
        active branch, and the saved rows beneath it the transcript never
        shows.

    Raises:
        KeyError: The message is no longer in the store.
        Exception: Whatever the database read raised.
    """
    scope, _tree, hidden_rows = _scope_reading(store, message_id)
    return replace(scope, hidden_row_ids=hidden_rows())


#: How many times the off-loop scope is measured again when the transcript's
#: tree moved during its read, before Delete gives up and says so.
_SCOPE_READ_ATTEMPTS = 3


async def console_delete_scope_off_loop(
    store: Any, message_id: str
) -> ConsoleDeleteScope:
    """:func:`console_delete_scope` with its database read off the event loop.

    The tree is read on the loop first; only the read of the saved rows
    moves (inline for a ``:memory:`` database, as for the delete itself).
    The tree can change while that read runs (a turn added under the
    message), so it is read again afterwards and the scope measured again
    if it moved (TASK-33628.3 review): a stale tree half would count, and a
    confirm would then delete, rows the user was never shown.

    Args:
        store: The Console store holding the message.
        message_id: Native id of the selected message.

    Returns:
        What :func:`console_delete_scope` returns, for a tree that held
        still across its read.

    Raises:
        KeyError: The message is no longer in the store.
        RuntimeError: The tree kept changing across every read.
        Exception: Whatever the database read raised.
    """
    persistence = store.persistence
    database = getattr(persistence, "db", None) if persistence is not None else None
    for _attempt in range(_SCOPE_READ_ATTEMPTS):
        scope, tree, hidden_rows = _scope_reading(store, message_id)

        def settle(
            hidden: tuple[str, ...] | None,
            error: BaseException | None,
            scope: ConsoleDeleteScope = scope,
        ) -> ConsoleDeleteScope:
            if error is not None:
                raise error
            return replace(scope, hidden_row_ids=hidden or ())

        measured = await run_durable_off_loop(database, hidden_rows, settle)
        if _scope_reading(store, message_id)[1] == tree:
            return measured
    raise RuntimeError("The conversation kept changing while Delete read it.")


def _scope_reading(
    store: Any, message_id: str
) -> tuple[ConsoleDeleteScope, tuple[Any, ...], Callable[[], tuple[str, ...]]]:
    """Read the tree half of a scope, and bind the read of its hidden rows.

    Returns:
        The scope without hidden rows; everything that read took from the
        store (to tell whether the tree moved since); and a call that reads
        the hidden rows, which reads no store state, so it may run on any
        thread.

    Raises:
        KeyError: The message is no longer in the store.
    """
    from . import console_subtree_delete as subtree

    subtree_ids = tuple(store.subtree_message_ids(message_id))
    active = set(
        store.active_path_message_ids(store.session_id_for_message(message_id))
    )
    scope = ConsoleDeleteScope(
        message_id=message_id,
        subtree_ids=subtree_ids,
        off_branch_count=sum(1 for node_id in subtree_ids if node_id not in active),
    )
    seeds, anchor, scan_conversation_id = subtree.subtree_seeds(
        store, message_id, subtree_ids
    )
    persistence = store.persistence

    def hidden_rows() -> tuple[str, ...]:
        rows = subtree.read_subtree_rows(
            persistence, anchor, seeds, scan_conversation_id
        )
        return _never_shown(rows, seeds)

    return scope, (scope, seeds, anchor, scan_conversation_id), hidden_rows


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

    @property
    def count(self) -> int:
        """Return how many messages the delete removed.

        Every removed transcript node, saved or not, plus every other
        committed tombstone (TASK-33628.3) -- exactly what Undo puts back.
        """
        return len(self.nodes) + len(
            _never_shown(
                (row_id for row_id, _version in self.tombstones),
                (node.persisted_message_id for node in self.nodes),
            )
        )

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

    Recovered-media reference release is held back while Undo is possible;
    the held message ids are returned so the caller can release them once
    the delete is final.

    Args:
        store: The Console store to delete from.
        message_id: Native id of the subtree's root message.

    Returns:
        The Undo snapshot, and the persisted ids whose reference release
        was held back.

    Raises:
        Exception: Whatever ``store.delete_message`` raised.
    """
    deleted = capture_deleted_subtree(store, message_id)
    hold = getattr(store.persistence, "hold_recovered_media_release", None)
    with hold() if callable(hold) else nullcontext(None) as held:
        store.delete_message(message_id)
    # The hold collects exactly the ids this thread's delete tombstoned.
    committed = tuple(held) if held is not None else None
    return (
        with_committed_tombstones(store, deleted, committed_ids=committed),
        committed or (),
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
    _check_restorable(store, deleted)
    session_id = deleted.session_id
    with store._fork_source_transition(session_id):
        if deleted.tombstones:
            restorer = _restorer(store)
            try:
                with store._dispatch_branch_mutation(session_id):
                    restored_rows = restorer(**_restore_kwargs(deleted))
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
    if deleted.tombstones and deleted.conversation_id is not None:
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
    precedent), as it does with no database.

    Args:
        database: The ChaChaNotes database ``call`` writes, if any.
        call: The durable work; it must read no UI-thread state.
        settle: Receives ``call``'s result or the exception it raised.
        store: The Console store the work is for; app teardown waits for
            ``settle`` before it ends that store.

    Returns:
        What ``settle`` returned.

    Raises:
        Exception: What ``settle`` raised.
    """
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

    work = loop.run_in_executor(
        None, functools.partial(contextvars.copy_context().run, call)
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
    fences = ExitStack()
    with ExitStack() as unwind:
        unwind.push(fences)
        fences.enter_context(
            store._fork_source_transition(store.session_id_for_message(message_id))
        )
        plan = subtree.plan_subtree_delete(store, message_id)
        deleted = capture_deleted_subtree(store, message_id)
        fallback_ids = _node_saved_ids(deleted)
        unwind.pop_all()
    persistence = store.persistence
    database = getattr(persistence, "db", None) if persistence is not None else None
    store_type = type(store)

    def durable() -> tuple[list[dict[str, Any]], tuple[str, ...] | None, Any]:
        hold = getattr(persistence, "hold_recovered_media_release", None)
        with hold() if callable(hold) else nullcontext(None) as held:
            tombstones = subtree.write_subtree_delete(store_type, persistence, plan)
        # The hold collects exactly the ids this thread's delete tombstoned.
        committed = tuple(held) if held is not None else None
        persisted = list(committed) if committed is not None else fallback_ids
        return tombstones, committed, _committed_tombstones(database, persisted)

    def settle(
        result: tuple[list[dict[str, Any]], tuple[str, ...] | None, Any] | None,
        error: BaseException | None,
    ) -> tuple[ConsoleDeletedSubtree, tuple[str, ...]]:
        with fences:
            if error is not None:
                raise error
            assert result is not None
            tombstones, committed, rows = result
            subtree.apply_subtree_delete(store, plan, tombstones)
        undo = deleted if rows is None else replace(deleted, tombstones=rows)
        return undo, committed or ()

    return await run_durable_off_loop(database, durable, settle, store=store)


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
    _check_restorable(store, deleted)
    session_id = deleted.session_id
    fences = ExitStack()
    fences.enter_context(store._fork_source_transition(session_id))
    if not deleted.tombstones:
        with fences:
            _reinsert(store, deleted)
            if deleted.on_active_path:
                store._persist_active_leaf(session_id, deleted.previous_active_leaf)
        return
    with ExitStack() as unwind:
        unwind.push(fences)
        restorer = _restorer(store)
        unwind.pop_all()
    database = getattr(store.persistence, "db", None)
    session = store._sessions.get(session_id)
    conversation_id = getattr(session, "persisted_conversation_id", None)
    branch_transaction = type(store)._dispatch_branch_transaction
    kwargs = _restore_kwargs(deleted)

    def durable() -> Any:
        with branch_transaction(database, conversation_id):
            return restorer(**kwargs)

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
