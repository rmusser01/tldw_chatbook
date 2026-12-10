"""Native reads for the primary attachment stored on a ChaChaNotes message."""

from __future__ import annotations

import sqlite3
from collections.abc import Sequence
from typing import Any


def primary_name_sql(schema_version: int) -> str:
    """Historical message rows have no stored display name."""
    return (
        "attachment_display_name"
        if schema_version >= 97
        else "NULL AS attachment_display_name"
    )


def read_primary_attachments(
    cursor: sqlite3.Cursor, message_ids: Sequence[str], schema_version: int
) -> dict[str, dict[str, Any]]:
    """Read only requested primary blobs and optional names in bounded batches."""
    ids = [str(message_id) for message_id in message_ids if message_id]
    result = {}
    for start in range(0, len(ids), 500):
        batch = ids[start : start + 500]
        placeholders = ",".join("?" for _ in batch)
        rows = cursor.execute(
            f"""SELECT id, image_data, image_mime_type, {primary_name_sql(schema_version)}
                FROM messages WHERE id IN ({placeholders}) AND image_data IS NOT NULL""",
            batch,
        )
        for key, data, mime, name in rows:
            fields = {"image_data": data, "image_mime_type": mime}
            if name:
                fields["attachment_display_name"] = name
            result[key] = fields
    return result
