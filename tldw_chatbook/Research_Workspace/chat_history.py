"""Read one page of saved local workspace messages without loading attachment bytes."""

from dataclasses import dataclass
import json
import sqlite3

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


def _preview(cursor: sqlite3.Cursor, row: sqlite3.Row) -> str:
    """Render passive saved history as plain text, without opening files or links."""
    from ..Sync_Interop.research_chat_tools import capture_tools
    from ..Workspaces.research_chat_citations import _stored, validate_citations

    lines = [row["preview"] or ""]
    if row["primary_file"]:
        lines.append(
            f"File · {row['attachment_display_name'] or row['image_mime_type']}"
        )
    for name, mime in cursor.execute(
        "SELECT display_name,mime_type FROM message_attachments WHERE message_id=? ORDER BY position LIMIT 15",
        (row["id"],),
    ):
        lines.append(f"File · {name or mime}")
    try:
        tools = capture_tools(cursor, row["id"]) or {}
        for call in tools.get("calls", []):
            fn = call["function"]
            lines.append(f"Recorded call · {fn['name']} · {str(fn['arguments'])[:512]}")
            if call["id"] in tools.get("results", {}):
                value = tools["results"][call["id"]]
                label = "Failed" if call["id"] in tools.get("failed", ()) else "Result"
                lines.append(f"{label} · {json.dumps(value, ensure_ascii=False)[:512]}")
        if "tool_call_id" in tools:
            lines.append(f"Recorded result · {tools['tool_call_id']}")
        cards = _stored(cursor, row["id"])
        if cards is not None:
            validate_citations(
                dict(
                    sender=row["sender"],
                    content=row["preview"],
                    citations=cards,
                    deleted=False,
                )
            )
            for i, source in enumerate(cards["sources"], 1):
                page = (
                    f" · p. {source['pageNumber']}" if source.get("pageNumber") else ""
                )
                lines.append(
                    f"[{source.get('citationIndex') or i}] {source['title']}{page} · {source['excerpt'][:512]}"
                )
    except (ValueError, KeyError, TypeError):
        lines.append("Some message details are unavailable.")
    return "\n".join(lines)[:16384]


def saved_messages(
    db: CharactersRAGDB, ref: QualifiedWorkspaceRef, offset: int
) -> tuple[list[SavedMessage], bool]:
    """Read live, settled history only from the selected local workspace."""
    if ref.data_source is not WorkspaceDataSource.LOCAL or offset < 0:
        raise ValueError("Select a local workspace")
    with operation_owned_connection(db, read_only=True), db.transaction() as cursor:
        rows = cursor.execute(
            """SELECT m.id, c.title, m.sender, substr(m.content,1,8192) AS preview,
                      m.image_data IS NOT NULL AS primary_file,m.image_mime_type,m.attachment_display_name
               FROM conversations c JOIN messages m ON m.conversation_id=c.id
               WHERE c.scope_type='workspace' AND c.workspace_id=? AND c.deleted=0
                 AND c.runtime_backend='local' AND c.discovery_owner='general_chat'
                 AND m.deleted=0 AND (m.content!='' OR m.image_data IS NOT NULL OR
                       EXISTS(SELECT 1 FROM research_chat_message_details WHERE message_id=m.id))
                 AND (m.role!='tool' OR EXISTS(SELECT 1 FROM research_chat_message_details
                             WHERE message_id=m.id AND tools_json IS NOT NULL))
                 AND (m.assistant_generation_state IS NULL OR m.assistant_generation_state='complete')
               ORDER BY c.last_modified DESC,c.id,m.timestamp,m.id LIMIT ? OFFSET ?""",
            (ref.workspace_id, PAGE_SIZE + 1, offset),
        ).fetchall()
        return [
            SavedMessage(
                row["id"],
                row["title"] or "Untitled",
                row["sender"],
                _preview(cursor, row),
            )
            for row in rows[:PAGE_SIZE]
        ], len(rows) > PAGE_SIZE
