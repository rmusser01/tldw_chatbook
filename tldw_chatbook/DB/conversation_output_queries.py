"""Parameterized reads behind the Console Outputs section (TASK-38935).

They live here because ``ChaChaNotes_DB.py`` is at its size limit. Both only
read, and neither selects any message or note body.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from tldw_chatbook.DB.ChaChaNotes_DB import CharactersRAGDB

# ORDER BY makes the planner choose idx_msgs_conv_ts over the other indexes that
# start with conversation_id; without statistics it has nothing else to go by.
# The cast keeps the stored text, which the connection would turn into a datetime.
_REPLY_TIMES = """
SELECT id, CAST(timestamp AS TEXT) FROM messages
WHERE conversation_id = ? AND deleted = 0
ORDER BY timestamp
"""

_LINKED_NOTES = """
SELECT n.id, n.title, n.created_at,
       (SELECT MIN(substr(mk.keyword, length('message:') + 1))
        FROM note_keywords mnk JOIN keywords mk ON mk.id = mnk.keyword_id
        WHERE mnk.note_id = n.id AND mk.deleted = 0
          AND mk.keyword LIKE 'message:_%') AS message_id
FROM keywords k
JOIN note_keywords nk ON nk.keyword_id = k.id
JOIN notes n ON n.id = nk.note_id
WHERE k.keyword = ? AND k.deleted = 0 AND n.deleted = 0
"""


def reply_times(db: CharactersRAGDB, conversation_id: str) -> dict[str, str]:
    """Read when each message of a conversation was saved.

    Args:
        db: The conversation's ChaChaNotes database.
        conversation_id: The saved conversation's ID.

    Returns:
        Timestamps by message ID, on every branch, without deleted messages.

    Raises:
        CharactersRAGDBError: If the database cannot be read.
    """
    rows = db.execute_query(_REPLY_TIMES, (conversation_id,)).fetchall()
    return {row[0]: row[1] for row in rows}


def linked_notes(db: CharactersRAGDB, conversation_id: str) -> list[dict[str, Any]]:
    """Read every note a Console save linked to a conversation.

    The link is the keyword ``conversation:<id>`` that
    ``console_note_provenance_keywords`` writes. Unlike
    ``get_notes_for_keyword`` this has no 50-note limit.

    Args:
        db: The Notes database.
        conversation_id: The saved conversation's ID.

    Returns:
        ``id``, ``title``, ``created_at`` and ``message_id`` of each note that is
        not deleted, in no set order. ``message_id`` comes from the note's
        ``message:<id>`` keyword and is ``None`` without one.

    Raises:
        CharactersRAGDBError: If the database cannot be read.
    """
    keyword = f"conversation:{conversation_id}"
    return [dict(row) for row in db.execute_query(_LINKED_NOTES, (keyword,)).fetchall()]
