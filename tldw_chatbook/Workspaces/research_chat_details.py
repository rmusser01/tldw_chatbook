"""Native message data for the separately enrolled Research Chat exchange."""

from sqlite3 import Connection, Cursor

from ..Sync_Interop.chat_attachments import native_files, verify_bytes
from ..Sync_Interop.reading_contract import ReadingBookmarkHold
from ..Sync_Interop.research_chat_contract import attachment_scope, encoded
from .research_source_sync import _Dependency


FileMap = dict[str, tuple[bytes, ...]]


def capture_details(
    conn: Connection,
    chat: Cursor,
    workspace: str,
    row,
    message: dict,
    files: FileMap | None,
    remaining: int,
) -> int:
    """Collect only user-portable fields. Never serialize a provider checkpoint."""
    from ..Sync_Interop.research_chat_tools import capture_tools
    from .research_chat_citations import capture_citations

    mid = row["id"]
    if row["has_files"]:
        primary = chat.execute(
            "SELECT id,image_data,image_mime_type,attachment_display_name FROM messages WHERE id=?",
            (mid,),
        ).fetchone()
        manifest, contents = native_files(
            chat,
            primary,
            enabled=True,
            scope=attachment_scope(workspace, row["conversation_id"]),
        )
        remaining -= sum(map(len, contents))
        if remaining < 0 or not manifest:
            raise ValueError("Invalid Research Chat files")
        message["attachments"] = manifest
        if files is not None:
            files[mid] = contents
    if tools := capture_tools(chat, mid):
        message["tools"] = tools
    if citations := capture_citations(conn, chat, workspace, mid):
        message["citations"] = citations
    return remaining


def stage_files(chat: Cursor, uid: str, files: FileMap) -> None:
    """Persist the exact original bytes alongside the immutable conditional mutation."""
    chat.executemany(
        "INSERT INTO research_chat_pending_files VALUES(?,?,?,?)",
        (
            (uid, mid, i, data)
            for mid, contents in files.items()
            for i, data in enumerate(contents)
        ),
    )


def staged_files(chat: Cursor, request: dict) -> FileMap:
    """Read and verify the ordered slots frozen when the request was created."""
    files = {}
    for msg in request["record"]["messages"]:
        if "attachments" in msg:
            contents = tuple(
                row[0]
                for row in chat.execute(
                    "SELECT data FROM research_chat_pending_files WHERE uid=? AND message_id=? ORDER BY position",
                    (request["id"], msg["id"]),
                )
            )
            verify_bytes(msg["attachments"], contents)
            files[msg["id"]] = contents
    return files


def check_citation_targets(conn: Connection, record: dict) -> None:
    """A staged request may outlive the workspace membership of a cited source."""
    from .research_chat_citations import check_citations

    for m in record["messages"]:
        if "citations" in m:
            check_citations(conn, record["workspace_id"], m["citations"])


def check_targets(conn: Connection, chat: Cursor, record: dict) -> None:
    """Check native citation dependencies and preserve private checkpoint ownership."""
    from ..Sync_Interop.research_chat_tools import check_install_tools

    try:
        check_citation_targets(conn, record)
        for m in record["messages"]:
            if (
                not m["deleted"]
                and chat.execute(
                    "SELECT 1 FROM messages WHERE id=? AND provider_continuation_json IS NOT NULL",
                    (m["id"],),
                ).fetchone()
            ):
                check_install_tools(chat, m["id"], m.get("tools"))
    except ValueError as exc:
        raise _Dependency("message_details_unavailable") from exc


def native_data(message: dict, files: FileMap) -> tuple[dict, list[dict]]:
    """Verify every slot before writing any native data."""
    manifest = message.get("attachments", [])
    contents = files.get(message["id"], ())
    try:
        verify_bytes(manifest, contents)
    except ValueError as exc:
        raise ReadingBookmarkHold("Research Chat files are incomplete") from exc
    primary = dict(
        image_data=contents[0] if manifest else None,
        image_mime_type=manifest[0]["mime_type"] if manifest else None,
        attachment_display_name=manifest[0]["display_name"] if manifest else None,
    )
    extra = [
        dict(
            position=i,
            data=contents[i],
            mime_type=f["mime_type"],
            display_name=f["display_name"] or "",
        )
        for i, f in enumerate(manifest)
        if i
    ]
    return primary, extra


def save_details(chat: Cursor, message: dict) -> None:
    """Save passive history only. No Console permissions or replay state are created."""
    mid = message["id"]
    if "tools" not in message and "citations" not in message:
        chat.execute(
            "DELETE FROM research_chat_message_details WHERE message_id=?", (mid,)
        )
        return
    chat.execute(
        """INSERT INTO research_chat_message_details(message_id,tools_json,citations_json)
           VALUES(?,?,?) ON CONFLICT(message_id) DO UPDATE SET
           tools_json=excluded.tools_json, citations_json=excluded.citations_json""",
        (
            mid,
            *(
                encoded(message[k]).decode() if k in message else None
                for k in ("tools", "citations")
            ),
        ),
    )
