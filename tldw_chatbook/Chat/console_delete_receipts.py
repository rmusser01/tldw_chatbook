"""Durable local Undo for an ordinary Console message deletion (ADR-367)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Literal


@dataclass(frozen=True)
class PendingDeleteReceipt:
    """The exact committed versions and cursor a restarted Console can restore."""

    receipt_id: str
    conversation_id: str
    title: str
    active_cursor: tuple[str | None, str | None] | None
    tombstones: tuple[tuple[str, int], ...]


def record_delete_receipt(
    database: Any,
    receipt_id: str,
    conversation_id: str,
    anchor_id: str,
    active_cursor: tuple[str | None, str | None] | None,
    tombstones: list[dict[str, Any]],
) -> None:
    """Record the Undo offer inside the transaction that tombstoned the subtree."""
    leaf, before = active_cursor or (None, None)
    with database.transaction() as conn:
        conn.execute(
            "INSERT INTO chat_sync_undo_receipts "
            "(receipt_id, conversation_id, anchor_id, restore_cursor, "
            "previous_active_leaf_id, previous_active_before_message_id) VALUES (?, ?, ?, ?, ?, ?)",
            (
                receipt_id,
                conversation_id,
                anchor_id,
                active_cursor is not None,
                leaf,
                before,
            ),
        )
        conn.executemany(
            "INSERT INTO chat_sync_undo_items(receipt_id, message_id, tombstone_version) VALUES (?, ?, ?)",
            ((receipt_id, row["message_id"], row["version"]) for row in tombstones),
        )


def pending_delete_receipt(
    database: Any,
    *,
    conversation_id: str | None = None,
    receipt_id: str | None = None,
) -> PendingDeleteReceipt | None:
    """Return the oldest open choice or look up a specific receipt."""
    with database.transaction() as conn:
        row = conn.execute(
            "SELECT r.*, c.title FROM chat_sync_undo_receipts r "
            "LEFT JOIN conversations c ON c.id = r.conversation_id "
            "WHERE (? IS NULL OR r.conversation_id = ?) AND (? IS NULL OR r.receipt_id = ?) "
            "ORDER BY r.rowid LIMIT 1",
            (conversation_id, conversation_id, receipt_id, receipt_id),
        ).fetchone()
        if row is None:
            return None
        tombstones = tuple(
            (item[0], item[1])
            for item in conn.execute(
                "SELECT message_id, tombstone_version FROM chat_sync_undo_items "
                "WHERE receipt_id = ? ORDER BY message_id",
                (row["receipt_id"],),
            )
        )
        cursor = (
            (row["previous_active_leaf_id"], row["previous_active_before_message_id"])
            if row["restore_cursor"]
            else None
        )
        return PendingDeleteReceipt(
            row["receipt_id"],
            row["conversation_id"],
            row["title"] or "Untitled chat",
            cursor,
            tombstones,
        )


def settle_delete_receipt(
    persistence: Any,
    receipt_id: str,
    choice: Literal["undo", "done"],
) -> list[dict[str, Any]] | None:
    """Restore the versioned rows or release their tombstones once, in one transaction."""
    from .console_chat_store import ConsoleChatStore

    if choice not in ("undo", "done"):
        raise ValueError("Choose Undo or Done.")
    db = persistence.db
    with db.transaction(immediate=True) as conn:
        receipt = pending_delete_receipt(db, receipt_id=receipt_id)
        if receipt is None:
            return None
        if choice == "undo":
            with ConsoleChatStore._dispatch_branch_transaction(
                db, receipt.conversation_id
            ):
                rows = persistence.restore_message_subtree(
                    conversation_id=receipt.conversation_id,
                    tombstones=receipt.tombstones,
                    active_cursor=receipt.active_cursor,
                )
        else:
            rows = [
                {
                    "message_id": message_id,
                    "conversation_id": receipt.conversation_id,
                    "version": version,
                }
                for message_id, version in receipt.tombstones
            ]
        # The native owner sees the restored rows and outstanding offer together.
        # While either transaction is open a competing sync cannot publish.
        conn.execute(
            "DELETE FROM chat_sync_undo_items WHERE receipt_id = ?", (receipt_id,)
        )
        conn.execute(
            "DELETE FROM chat_sync_undo_receipts WHERE receipt_id = ?", (receipt_id,)
        )
        return rows
