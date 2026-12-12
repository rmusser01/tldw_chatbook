"""Reserve a device sequence in the same transaction as its outgoing product change."""

import sqlite3


def reserve_device_sequence(
    cursor: sqlite3.Cursor, scope: tuple[str, str, str, str]
) -> int:
    """Share the server's per-device namespace and adopt the existing Notes high-water mark."""
    return cursor.execute(
        """INSERT INTO sync_native_device_sequences
               (server_profile_id, authenticated_principal_id, dataset_id, device_id, last_sequence)
           VALUES (?,?,?,?,1 + COALESCE((
               SELECT last_sequence FROM note_sync_publish_bindings WHERE
               (server_profile_id, authenticated_principal_id, dataset_id, device_id)=(?,?,?,?)
           ), 0))
           ON CONFLICT(server_profile_id, authenticated_principal_id, dataset_id, device_id)
           DO UPDATE SET last_sequence=max(last_sequence + 1, excluded.last_sequence)
           RETURNING last_sequence""",
        (*scope, *scope),
    ).fetchone()[0]
