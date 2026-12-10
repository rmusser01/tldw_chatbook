"""Transactional Notes first-link capture and permanent deletion checks."""

from __future__ import annotations

import json
import os
import sqlite3
from pathlib import Path
from threading import RLock
from typing import TYPE_CHECKING
from weakref import WeakValueDictionary

if TYPE_CHECKING:
    from tldw_chatbook.Notes.notes_publication import NotesPublication


# Ordinary editors can use separate database handles. Only a writer attached
# in this process can prove their live credential without a network call.
_writers: WeakValueDictionary[tuple[int, int, int], NotesPublication] = (
    WeakValueDictionary()
)
_writers_lock = RLock()


def register_first_link_writer(writer: NotesPublication) -> None:
    """Share credential authority with other ordinary editors on the same file."""
    with _writers_lock:
        _writers[(os.getpid(), *writer.identity)] = writer


def _source_link(cursor: sqlite3.Cursor, db_path: str) -> sqlite3.Row | None:
    """Read the enrollment only if this is still its exact physical library."""
    row = cursor.execute(
        """SELECT binding_id,source_dev,source_ino,phase FROM note_sync_first_links
           JOIN note_sync_publish_bindings USING(binding_id)""",
    ).fetchone()
    if row is None:
        return None
    try:
        source = Path(db_path).stat()
    except FileNotFoundError:
        return None
    if (row["source_dev"], row["source_ino"]) != (source.st_dev, source.st_ino):
        return None
    return row


def note_sync_contents(note: sqlite3.Row) -> dict[str, str]:
    return {
        k: note[k]
        for k in ("title", "content", "conversation_id", "message_id")
        if note[k] is not None
    }


def journal_first_link_change(
    cursor: sqlite3.Cursor,
    binding_id: int,
    note_id: str,
    operation: str,
) -> None:
    if operation == "unverified":
        note = cursor.execute(
            "SELECT version,deleted FROM notes WHERE id=?", (note_id,)
        ).fetchone()
    else:
        note = cursor.execute("SELECT * FROM notes WHERE id=?", (note_id,)).fetchone()
    if note is not None:
        # The baseline hook also runs before later edits. It must never replace
        # the immutable mutation already captured at that local version.
        cursor.execute(
            """INSERT INTO note_sync_first_link_changes
               (binding_id,local_note_id,local_version,operation,deleted,payload_json)
               VALUES(?,?,?,?,?,?) ON CONFLICT(binding_id,local_note_id,local_version) DO NOTHING""",
            (
                binding_id,
                note_id,
                note["version"],
                operation,
                note["deleted"],
                json.dumps(note_sync_contents(note))
                if operation != "unverified"
                else "{}",
            ),
        )


def capture_first_link_change(
    cursor: sqlite3.Cursor,
    db_path: str,
    note_id: str,
    operation: str,
    *,
    writer: NotesPublication | None = None,
) -> bool:
    """Journal only under an authenticated writer. Otherwise retain a content-free review marker."""
    link = _source_link(cursor, db_path)
    if link is None:
        return False
    binding = link["binding_id"]
    with _writers_lock:
        authority = _writers.get((os.getpid(), link["source_dev"], link["source_ino"]))
        if (
            authority is None
            or authority.binding_id != binding
            or writer is not None
            and (
                writer.binding_id != binding
                or writer.provider is not authority.provider
            )
        ):
            journal_first_link_change(cursor, binding, note_id, "unverified")
            return True
        cursor.execute("SAVEPOINT notes_capture_authority")
        try:
            with authority.capture_source():
                authority._check_owner(cursor)
                if (
                    link["phase"] == "complete"
                    and not cursor.execute(
                        "SELECT 1 FROM note_sync_first_link_changes WHERE binding_id=? AND local_note_id=? LIMIT 1",
                        (binding, note_id),
                    ).fetchone()
                ):
                    if operation != "baseline":
                        authority._capture_bound(
                            cursor, note_id, operation, defer_invalid_create=True
                        )
                else:
                    journal_first_link_change(cursor, binding, note_id, operation)
        except (ValueError, PermissionError, FileNotFoundError):
            cursor.execute("ROLLBACK TO notes_capture_authority")
            journal_first_link_change(cursor, binding, note_id, "unverified")
        finally:
            cursor.execute("RELEASE notes_capture_authority")
    return True


def purge_first_link_change(cursor: sqlite3.Cursor, db_path: str, note_id: str) -> None:
    """Erase captured bytes on every connection and fence the selected linked source only."""
    cursor.execute(
        "DELETE FROM note_sync_first_link_changes WHERE local_note_id=?", (note_id,)
    )
    cursor.execute(
        """UPDATE note_sync_first_links SET review_object_id=NULL,checkpoint_revision=checkpoint_revision+1
           WHERE review_object_id=? OR EXISTS (
               SELECT 1 FROM note_sync_collision_reviews r WHERE r.binding_id=note_sync_first_links.binding_id
               AND r.object_id=note_sync_first_links.review_object_id AND r.incoming_local_id=?)""",
        (note_id, note_id),
    )
    link = _source_link(cursor, db_path)
    if link is not None:
        cursor.execute(
            "INSERT OR IGNORE INTO note_sync_first_link_purges(binding_id,local_note_id) VALUES(?,?)",
            (link["binding_id"], note_id),
        )


def local_purge_requires_confirmation(
    cursor: sqlite3.Cursor, local_id: str, *, require_unenrolled: bool
) -> bool:
    """An ordinary local confirmation cannot erase an enrolled row, including an enrollment race."""
    return bool(
        cursor.execute(
            """SELECT 1 FROM (
              SELECT server_profile_id,authenticated_principal_id,dataset_id,object_id,local_note_id
              FROM note_sync_replica_heads WHERE local_note_id=?
              UNION ALL
              SELECT server_profile_id,authenticated_principal_id,dataset_id,object_id,local_note_id
              FROM note_sync_publish_objects JOIN note_sync_publish_bindings USING(binding_id)
              WHERE local_note_id=? AND purged=0
           ) AS claimed JOIN note_sync_replica_rows USING(local_note_id)
           LEFT JOIN note_sync_purge_scopes s USING(server_profile_id,authenticated_principal_id,dataset_id)
           WHERE (? OR s.scope_id IS NOT NULL) AND NOT EXISTS (
               SELECT 1 FROM note_sync_purge_items i WHERE i.scope_id=s.scope_id
               AND i.local_note_id=claimed.local_note_id AND i.object_id=claimed.object_id) LIMIT 1""",
            (local_id, local_id, int(require_unenrolled)),
        ).fetchone()
    )


def prepare_note_purge(
    cursor: sqlite3.Cursor,
    db_path: str,
    note_id: str,
    version: int,
    *,
    require_unenrolled: bool,
) -> None:
    """Fence an enrolled hard delete, then retire this note's local sync state."""
    if version >= 95 and local_purge_requires_confirmation(
        cursor, note_id, require_unenrolled=require_unenrolled
    ):
        from .ChaChaNotes_DB import ConflictError

        raise ConflictError(
            "This enrolled Note requires cross-device deletion confirmation.",
            entity="notes",
            entity_id=note_id,
        )
    if version >= 94:
        purge_first_link_change(cursor, db_path, note_id)
    if version >= 93:
        cursor.execute(
            "DELETE FROM note_sync_collision_reviews WHERE local_note_id=? OR incoming_local_id=?",
            (note_id, note_id),
        )
    if version >= 92:
        cursor.execute(
            "DELETE FROM note_sync_publish_intents WHERE local_note_id=?", (note_id,)
        )
        cursor.execute(
            "UPDATE note_sync_publish_objects SET purged=1 WHERE local_note_id=?",
            (note_id,),
        )
    if version >= 91:
        # Match the cascade even when a maintenance connection has
        # disabled foreign keys. Old heads must never own a reused ID.
        cursor.execute(
            "DELETE FROM note_sync_replica_rows WHERE local_note_id=?", (note_id,)
        )
