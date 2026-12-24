"""Write the transcript row of one accepted, user-delegated request.

The agent has already started when this runs, so a row that cannot be written
is an error to repair, never a reason to start the agent again.
"""

from __future__ import annotations

from contextlib import nullcontext
from typing import TYPE_CHECKING, Any

from tldw_chatbook.Chat.console_chat_models import ConsoleMessageRole
from tldw_chatbook.Chat.message_metadata import (
    MAX_DELEGATED_AGENT_LENGTH,
    MESSAGE_ORIGIN_QUEUED_DELEGATION,
    MessageMetadata,
)

if TYPE_CHECKING:
    from tldw_chatbook.Agents.agent_models import QueuedChildReceipt
    from tldw_chatbook.Chat.console_chat_models import ConsoleChatMessage
    from tldw_chatbook.Chat.console_chat_store import ConsoleChatStore


class QueuedProjectionConflict(RuntimeError):
    """The chat no longer has the place this request was accepted for."""


class QueuedProjectionStale(QueuedProjectionConflict):
    """Another window moved the saved chat, so no retry here can succeed."""


class QueuedProjectionElsewhere(QueuedProjectionConflict):
    """The row is saved, but on a branch the chat does not show now."""


def chat_moved_on(conn: Any, conversation_id: str, leaf_id: str | None) -> bool:
    """Whether another window moved the saved chat past ``leaf_id``.

    An unset cursor says nothing: older chats never stored one.
    """
    row = conn.execute(
        "SELECT active_leaf_message_id FROM conversations WHERE id = ? AND deleted = 0",
        (conversation_id,),
    ).fetchone()
    return row is None or row[0] not in (None, leaf_id)


def project_queued_delegation(
    store: ConsoleChatStore,
    session_id: str,
    receipt: QueuedChildReceipt,
    *,
    expected_native_leaf_id: str | None,
    text: str,
    agent: str = "",
    adopt_only: bool = False,
) -> ConsoleChatMessage | None:
    """Append the accepted request under its reserved ID, once.

    Runs on the owner loop without yielding, so nothing else can move this
    window's chat meanwhile. A retry returns the row an earlier try wrote.

    Args:
        store: The store that owns the chat.
        session_id: The chat the request was accepted in.
        receipt: The committed acceptance.
        expected_native_leaf_id: The chat's last message at acceptance, not
            counting unsaved System rows.
        text: The exact request text.
        agent: The agent's display name, for the row's label.
        adopt_only: Show a row an earlier try saved, but write none.

    Returns:
        The transcript row, or None if ``adopt_only`` found none.

    Raises:
        QueuedProjectionConflict: If the chat moved on, here or in another
            window, or the reserved ID holds something else. Nothing changed.
        Exception: Any storage failure. Nothing changed unless the commit's
            own answer was lost, which a retry finds.
    """
    session = store._session_or_raise(session_id)
    message_id = receipt.owner_message_id
    metadata = MessageMetadata(
        origin=MESSAGE_ORIGIN_QUEUED_DELEGATION,
        delegated_run_id=receipt.run_id,
        delegated_agent=agent[:MAX_DELEGATED_AGENT_LENGTH],
    )
    conversation_id = session.persisted_conversation_id
    db = None if session.ephemeral else getattr(store.persistence, "db", None)
    if not session.ephemeral and (
        db is None or conversation_id != receipt.conversation_id
    ):
        raise QueuedProjectionConflict("chat_changed")

    node = store._nodes_by_session.get(session_id, {}).get(message_id)
    if node is not None:
        if node.content != text or not _same_origin(node.metadata, metadata):
            raise QueuedProjectionConflict("row_differs")
        return store._snapshot(node)
    if adopt_only and db is None:
        return None
    leaf_id = store.active_leaf(session_id)
    # A refusal or notice shown meanwhile is a local row, not the chat moving on.
    moved_on = store.local_command_anchor_leaf(session_id) != expected_native_leaf_id
    if moved_on and not adopt_only:
        raise QueuedProjectionConflict("chat_moved_on")

    # The store's row lock comes first: its stream worker takes the two in
    # that order.
    updated_at, appended = session.updated_at, False
    with store._pending_row_insert_lock:
        try:
            with db.transaction(immediate=True) if db else nullcontext() as conn:
                saved = conn is not None and _saved_row_exists(conn, receipt, text)
                if adopt_only and not saved:
                    return None
                if adopt_only and moved_on:
                    raise QueuedProjectionElsewhere("saved_off_path")  # Reload shows it.
                if conn is not None and not saved:
                    _require_cursor(conn, receipt)
                store.append_message(
                    session_id,
                    role=ConsoleMessageRole.USER,
                    content=text,
                    persist=conn is not None and not saved,
                    metadata=metadata,
                    message_id=message_id,
                )
                appended = True
                node = store._nodes_by_session[session_id][message_id]
                if saved:
                    node.persisted_message_id = message_id
                    node.parent_message_id = receipt.source_parent_message_id
                elif conn is not None and _cursor(conn, receipt) != (message_id, None):
                    # The ordinary cursor write only logs its failure.
                    raise RuntimeError("delegated row's cursor was not saved")
        except BaseException:
            if appended:
                store._rollback_new_tree_node(
                    session_id,
                    message_id,
                    previous_active_leaf=leaf_id,
                    previous_updated_at=updated_at,
                )
            raise
    return store._snapshot(node)


def _same_origin(found: MessageMetadata | None, wanted: MessageMetadata) -> bool:
    """Compare the delegation only; the store may add its own row facts."""
    return found is not None and (found.origin, found.delegated_run_id) == (
        wanted.origin,
        wanted.delegated_run_id,
    )


def _is_request_row(row: Any, receipt: QueuedChildReceipt) -> bool:
    """Whether a stored row is the one this receipt reserved."""
    return (
        row["conversation_id"],
        row["parent_message_id"],
        row["sender"],
        row["deleted"],
    ) == (
        receipt.conversation_id,
        receipt.source_parent_message_id,
        ConsoleMessageRole.USER.value,
        0,
    ) and _same_origin(
        MessageMetadata.from_json(row["metadata_json"]),
        MessageMetadata(
            origin=MESSAGE_ORIGIN_QUEUED_DELEGATION, delegated_run_id=receipt.run_id
        ),
    )


def request_is_saved(conn: Any, receipt: QueuedChildReceipt) -> bool:
    """Whether the chat still holds this exact request (TASK-41284).

    After a restart nobody has the request's text, so everything but the text
    must match.
    """
    row = _stored_row(conn, receipt)
    return row is not None and _is_request_row(row, receipt)


def _stored_row(conn: Any, receipt: QueuedChildReceipt) -> Any:
    return conn.execute(
        "SELECT conversation_id, parent_message_id, sender, content, "
        "metadata_json, deleted FROM messages WHERE id = ?",
        (receipt.owner_message_id,),
    ).fetchone()


def _saved_row_exists(conn: Any, receipt: QueuedChildReceipt, text: str) -> bool:
    """Whether an earlier try committed this exact row."""
    row = _stored_row(conn, receipt)
    if row is None:
        return False
    if row["content"] != text or not _is_request_row(row, receipt):
        raise QueuedProjectionConflict("row_differs")
    return True


def _cursor(conn: Any, receipt: QueuedChildReceipt) -> tuple[str | None, str | None]:
    row = conn.execute(
        "SELECT active_leaf_message_id, active_leaf_before_message_id "
        "FROM conversations WHERE id = ? AND deleted = 0",
        (receipt.conversation_id,),
    ).fetchone()
    if row is None:
        raise QueuedProjectionConflict("chat_changed")
    return row[0], row[1]


def _require_cursor(conn: Any, receipt: QueuedChildReceipt) -> None:
    """Refuse when another window moved the saved chat."""
    if chat_moved_on(conn, receipt.conversation_id, receipt.source_parent_message_id):
        raise QueuedProjectionStale("chat_moved_on")
