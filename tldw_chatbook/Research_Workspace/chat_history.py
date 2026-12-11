"""Read one page of saved local workspace messages without loading attachment bytes."""

from dataclasses import dataclass

from ..DB.base_db import operation_owned_connection
from ..DB.ChaChaNotes_DB import CharactersRAGDB
from .contracts import QualifiedWorkspaceRef, WorkspaceDataSource

PAGE_SIZE = 50


@dataclass(frozen=True, slots=True)
class SavedMessage:
    message_id: str
    title: str
    sender: str
    text: str


def saved_messages(
    db: CharactersRAGDB, ref: QualifiedWorkspaceRef, offset: int
) -> tuple[list[SavedMessage], bool]:
    """Read live, settled text only from the selected local workspace."""
    if ref.data_source is not WorkspaceDataSource.LOCAL or offset < 0:
        raise ValueError("Select a local workspace")
    with operation_owned_connection(db, read_only=True), db.transaction() as cursor:
        rows = cursor.execute(
            """SELECT m.id, c.title, m.sender, substr(m.content,1,8192) AS preview
               FROM conversations c JOIN messages m ON m.conversation_id=c.id
               WHERE c.scope_type='workspace' AND c.workspace_id=? AND c.deleted=0
                 AND c.runtime_backend='local' AND c.discovery_owner='general_chat'
                 AND m.deleted=0 AND m.content!='' AND m.role!='tool'
                 AND (m.assistant_generation_state IS NULL OR m.assistant_generation_state='complete')
               ORDER BY c.last_modified DESC,c.id,m.timestamp,m.id LIMIT ? OFFSET ?""",
            (ref.workspace_id, PAGE_SIZE + 1, offset),
        ).fetchall()
    return [
        SavedMessage(
            row["id"], row["title"] or "Untitled", row["sender"], row["preview"]
        )
        for row in rows[:PAGE_SIZE]
    ], len(rows) > PAGE_SIZE
