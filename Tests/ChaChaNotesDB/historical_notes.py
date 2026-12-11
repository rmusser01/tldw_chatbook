"""Seed Notes rows without making historical catalogs resemble current storage."""

from datetime import datetime, timezone
from uuid import uuid4


def seed_historical_note(database, title: str, content: str) -> str:
    """Insert a pre-language Note with its real installed triggers and defaults."""
    note_id = str(uuid4())
    stamp = datetime.now(timezone.utc).isoformat()
    with database.transaction() as cursor:
        assert "content_language" not in {
            row[1] for row in cursor.execute("PRAGMA table_info(notes)")
        }
        cursor.execute(
            "INSERT INTO notes(id,title,content,created_at,last_modified,client_id,version,deleted) VALUES(?,?,?,?,?,?,1,0)",
            (note_id, title, content, stamp, stamp, database.client_id),
        )
    return note_id


def update_historical_note(
    database, note_id: str, values: dict, expected_version: int
) -> None:
    """Update the sole historical body fixture without a current writer seam."""
    assert set(values) == {"content"}
    with database.transaction() as cursor:
        assert "content_language" not in {
            row[1] for row in cursor.execute("PRAGMA table_info(notes)")
        }
        result = cursor.execute(
            "UPDATE notes SET content=?,version=version+1,last_modified=?,client_id=? WHERE id=? AND version=?",
            (
                values["content"],
                datetime.now(timezone.utc).isoformat(),
                database.client_id,
                note_id,
                expected_version,
            ),
        )
        assert result.rowcount == 1
