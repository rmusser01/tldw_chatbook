"""Passive Research Chat citations linked to an acknowledged workspace source set."""

from __future__ import annotations

import json
import re
from typing import TYPE_CHECKING
from urllib.parse import quote
from uuid import UUID

if TYPE_CHECKING:
    import sqlite3

    from tldw_chatbook.DB.ChaChaNotes_DB import CharactersRAGDB
    from .registry_service import LocalWorkspaceRegistryService

_REQUIRED = {"originalId", "mediaId", "type", "sourceType", "title", "excerpt"}
_OPTIONAL = {"url", "snapshotMediaId", "originalVersion", "pageNumber", "citationIndex"}
_KINDS = ("text", "pdf", "document", "website", "audio", "video")
_MAX_ENCODED = 262_144
_MAX_REFERENCES = 64
_MAX_INTEGER = 2**53 - 1
_UNSAFE_CONTROL = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f-\x9f]")


def _positive(value: object) -> bool:
    return type(value) is int and 0 < value <= _MAX_INTEGER


def _uuid(value: object) -> bool:
    return isinstance(value, str) and len(value) == 36 and str(UUID(value)) == value


def _text(value: object, limit: int) -> bool:
    return (
        isinstance(value, str)
        and 0 < len(value) <= limit
        and not _UNSAFE_CONTROL.search(value)
        and bool(value.strip())
        and len(value.encode("utf-16-le")) <= limit * 2
    )


def _check_source(row: dict, *, portable: bool) -> None:
    required = _REQUIRED | {"source_id"} if portable else _REQUIRED
    if not isinstance(row, dict) or not required <= row.keys() <= required | _OPTIONAL:
        raise ValueError("Invalid workspace citation fields")
    media = row["mediaId"]
    valid_id = _uuid if portable else _positive
    if not valid_id(media) or (portable and not _uuid(row["source_id"])):
        raise ValueError("Invalid workspace citation identity")
    # A separate original or snapshot cannot be resolved through this association.
    for field in ("originalId", "snapshotMediaId"):
        ref = row.get(field)
        if ref is not None and (not valid_id(ref) or ref != media):
            raise ValueError("Unresolved workspace citation pointer")
    if (
        row["type"] not in _KINDS
        or not _text(row["title"], 512)
        or not _text(row["excerpt"], 100_000)
        or (row["sourceType"] is not None and not _text(row["sourceType"], 512))
        or any(
            row.get(k) is not None and not _positive(row[k])
            for k in ("pageNumber", "citationIndex", "originalVersion")
        )
    ):
        raise ValueError("Invalid workspace citation snapshot")
    url = row.get("url")
    if url is not None and url != "":
        from pydantic import AnyHttpUrl

        if (
            not _text(url, 4096)
            or not url.lower().startswith(("https://", "http://"))
            or "\\" in url
            or any(c.isspace() for c in url)
        ):
            raise ValueError("Invalid workspace citation URL")
        try:
            parsed = AnyHttpUrl(url)
        except ValueError:
            raise ValueError("Invalid workspace citation URL") from None
        if parsed.username is not None or parsed.password is not None:
            raise ValueError("Credentials cannot travel in workspace citation URLs")


def _check_payload(citations: dict, *, portable: bool) -> None:
    if (
        not isinstance(citations, dict)
        or citations.keys() != {"origin", "sources"}
        or citations["origin"] != "knowledge_qa"
        or not isinstance(citations["sources"], list)
        or not 1 <= len(citations["sources"]) <= _MAX_REFERENCES
    ):
        raise ValueError("Invalid workspace citation list")
    for row in citations["sources"]:
        _check_source(row, portable=portable)
    # Match the native workspace Chat reader's encodeURIComponent ceiling.
    text = json.dumps(citations, ensure_ascii=False, separators=(",", ":"))
    if len(text) > _MAX_ENCODED or len(quote(text, safe="~()*!.'-")) > _MAX_ENCODED:
        raise ValueError("Workspace citations exceed their size limit")


def validate_citations(message: dict) -> None:
    """Reject citations outside a settled assistant response."""
    if "citations" not in message:
        return
    sender = message.get("sender")
    if (
        message.get("deleted") is not False
        or not isinstance(sender, str)
        or sender.casefold() not in {"assistant", "ai", "bot"}
        or not isinstance(message.get("content"), str)
        or not message["content"].strip()
    ):
        raise ValueError("Only an assistant answer may carry citations")
    _check_payload(message["citations"], portable=True)


def _translate(
    citations: dict, links: dict[int, tuple[str, str]], *, to_native: bool
) -> dict:
    """Translate exact source and Media pairs. Leave source order and excerpt bytes intact."""
    _check_payload(citations, portable=to_native)
    reverse = {pair: key for key, pair in links.items()}
    sources = []
    for source in citations["sources"]:
        row = dict(source)
        try:
            if to_native:
                target = reverse[row.pop("source_id"), row["mediaId"]]
            else:
                row["source_id"], target = links[row["mediaId"]]
        except KeyError:
            raise ValueError("Workspace citation source unavailable") from None
        for field in ("mediaId", "originalId", "snapshotMediaId"):
            if row.get(field) is not None:
                row[field] = target
        sources.append(row)
    result = {"origin": "knowledge_qa", "sources": sources}
    _check_payload(result, portable=not to_native)
    return result


def _links(conn, workspace_id: str) -> dict[int, tuple[str, str]]:
    """Require the source owner's accepted order, selection and exact Media associations."""
    from tldw_chatbook.Chat.rag_scope import parse_scope
    from tldw_chatbook.Sync_Interop.research_source_contract import (
        MAX_SOURCES,
        fingerprint,
        validate_record,
    )
    from .research_source_sync import _workspace

    native = _workspace(conn, workspace_id)
    receipt = conn.execute(
        """SELECT r.payload_hash FROM research_sync_state s
           JOIN research_sync_receipts r USING(uid,head)
           WHERE s.uid=? AND s.pending_id IS NULL
           AND NOT EXISTS(SELECT 1 FROM research_sync_reviews v WHERE v.uid=s.uid)""",
        (workspace_id,),
    ).fetchone()
    if not receipt:
        raise ValueError("Workspace citation sources need synchronization")
    rows = conn.execute(
        """SELECT s.item_id,s.transfer_policy,a.uid,a.media_uid FROM research_workspace_sources s
           LEFT JOIN research_sync_associations a ON a.membership_id=s.membership_id AND a.workspace_uid=?
           WHERE s.workspace_id=? ORDER BY s.position,s.created_at,s.item_id,s.membership_id LIMIT ?""",
        (workspace_id, native, MAX_SOURCES + 1),
    ).fetchall()
    links = {}
    for row in rows:
        item = int(row["item_id"])
        if (
            not _positive(item)
            or str(item) != row["item_id"]
            or item in links
            or row["transfer_policy"] == "local-only"
        ):
            raise ValueError("Unavailable workspace citation source")
        links[item] = (row["uid"], row["media_uid"])
    selection = None
    scope = conn.execute(
        "SELECT payload FROM workspace_rag_scopes WHERE workspace_id=?", (native,)
    ).fetchone()
    if scope:
        raw = json.loads(scope[0])
        parsed = parse_scope(raw)
        targets = {r["item_id"] for r in rows}
        if (
            parsed is None
            or len(parsed.items) != len(raw["items"])
            or any(
                i.source_type != "media" or i.source_id not in targets
                for i in parsed.items
            )
        ):
            raise ValueError("Unavailable workspace citation scope")
        if parsed.empty_is_scoped or parsed.items:
            selected = {i.source_id for i in parsed.items}
            selection = [a for key, (a, _) in links.items() if str(key) in selected]
    record = validate_record(
        {
            "v": 1,
            "sources": [{"id": a, "media_id": m} for a, m in links.values()],
            "selection": selection,
        }
    )
    if fingerprint(record) != receipt["payload_hash"]:
        raise ValueError("Workspace citation source set changed")
    return links


def check_citations(
    conn: sqlite3.Connection, workspace_id: str, citations: dict | None
) -> None:
    """Reject an unresolved association before installing any message details."""
    if citations is not None:
        _translate(citations, _links(conn, workspace_id), to_native=True)


def _checked_object(pairs: list[tuple[str, object]]) -> dict:
    result = dict(pairs)
    if len(result) != len(pairs):
        raise ValueError("Ambiguous workspace citation data")
    return result


def _stored(chat, mid: str) -> dict | None:
    row = chat.execute(
        """SELECT CASE WHEN length(CAST(citations_json AS BLOB))<=? THEN citations_json END
           FROM research_chat_message_details WHERE message_id=?
           AND citations_json IS NOT NULL""",
        (_MAX_ENCODED, mid),
    ).fetchone()
    if not row:
        return None
    try:
        citations = json.loads(row[0], object_pairs_hook=_checked_object)
    except (TypeError, ValueError, RecursionError):
        raise ValueError("Invalid stored workspace citation data") from None
    if not isinstance(citations, dict):
        raise ValueError("Invalid stored workspace citation data")
    return citations


def capture_citations(
    conn: sqlite3.Connection, chat: sqlite3.Cursor, workspace_id: str, mid: str
) -> dict | None:
    """Read only passive, source-checked citation history from this Chat transaction."""
    citations = _stored(chat, mid)
    check_citations(conn, workspace_id, citations)
    return citations


def _message_workspace(conn, chat, native: str, mid: str) -> str:
    row = conn.execute(
        "SELECT uid, binding FROM workspace_sync_ids CROSS JOIN workspace_sync_home WHERE native_id=?",
        (native,),
    ).fetchone()
    if (
        not row
        or chat.execute(
            "SELECT 1 FROM research_chat_home WHERE binding<>?", (row["binding"],)
        ).fetchone()
        or not chat.execute(
            """SELECT 1 FROM messages m JOIN conversations c ON c.id=m.conversation_id
           WHERE m.id=? AND c.scope_type='workspace' AND c.workspace_id=?
             AND c.runtime_backend='local' AND c.discovery_owner='general_chat'
             AND c.deleted=0 AND m.deleted=0 AND m.role='assistant' AND trim(m.content)!=''
             AND lower(m.sender) IN ('assistant','ai','bot')
             AND (m.assistant_generation_state IS NULL OR m.assistant_generation_state='complete')
             AND NOT EXISTS(SELECT 1 FROM rag_message_trace_owners t WHERE t.message_id=m.id AND t.state='active')""",
            (mid, native),
        ).fetchone()
    ):
        raise ValueError("A saved workspace assistant answer is required")
    return row[0]


def save_citations(
    registry: LocalWorkspaceRegistryService,
    chat_db: CharactersRAGDB,
    workspace_id: str,
    mid: str,
    citations: dict,
) -> None:
    """Save recorded references for a local workspace answer using native Media IDs.

    An explicit snapshot remains separate from provider execution and governed RAG traces.
    """
    with (
        registry.db.transaction(immediate=True) as conn,
        chat_db.transaction(immediate=True) as chat,
    ):
        workspace = _message_workspace(conn, chat, workspace_id, mid)
        wire = _translate(citations, _links(conn, workspace), to_native=False)
        chat.execute(
            """INSERT INTO research_chat_message_details(message_id,citations_json) VALUES(?,?)
               ON CONFLICT(message_id) DO UPDATE SET citations_json=excluded.citations_json""",
            (
                mid,
                json.dumps(
                    wire, ensure_ascii=False, sort_keys=True, separators=(",", ":")
                ),
            ),
        )


def read_citations(
    registry: LocalWorkspaceRegistryService,
    chat_db: CharactersRAGDB,
    workspace_id: str,
    mid: str,
) -> dict | None:
    """Return recorded excerpts with this workspace's current native Media IDs."""
    with registry.db.transaction() as conn, chat_db.transaction() as chat:
        workspace = _message_workspace(conn, chat, workspace_id, mid)
        wire = _stored(chat, mid)
        if wire is None:
            return None
        return _translate(wire, _links(conn, workspace), to_native=True)
