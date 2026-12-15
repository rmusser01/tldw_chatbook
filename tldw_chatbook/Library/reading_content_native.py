"""Lossless projections and writes for the native Collections annotation and relationship tables."""

from __future__ import annotations

import json
import sqlite3
from typing import TYPE_CHECKING
from uuid import UUID

from tldw_chatbook.Sync_Interop.reading_contract import ReadingBookmarkHold
from .collections_capture_models import (
    CaptureIdentity,
    CapturePageRequest,
    CollectionsCaptureError,
    highlight_text_mismatch,
)
from .reading_bookmark_owner import _encode

if TYPE_CHECKING:
    from .collections_capture_models import CaptureOfflineCopy
    from .collections_capture_repository import CollectionsCaptureRepository
    from .collections_offline_store import CollectionsOfflineStore
    from .reading_content_targets import NativeReadingTargets


# References to local table and column names below only come from this catalog.
TABLES = {
    "highlight": ("collection_capture_highlights", "highlight_id", "highlight_id"),
    "saved_search": ("collection_capture_saved_searches", "search_id", "search_id"),
    "note_link": ("collection_capture_note_links", "link_id", "link_id"),
    "media_source": ("collection_capture_items", "capture_id", "media_capture_id"),
    "kept_copy": ("collection_capture_offline_files", "capture_id", "copy_capture_id"),
}

_PARENT = """SELECT r.local_id, r.portable_id, c.text_content
             FROM reading_bookmark_records r JOIN reading_bookmark_rows w USING(authority_key,local_id)
             JOIN collection_capture_items c ON c.authority_key=r.authority_key AND c.capture_id=r.local_id
             WHERE r.authority_key=? AND r.acknowledged_hash IS NOT NULL AND r.head IS NOT NULL
             AND c.purge_state IS NULL AND NOT EXISTS (SELECT 1 FROM reading_bookmark_receipts t
             WHERE t.authority_key=r.authority_key AND t.portable_id=r.portable_id AND t.payload_hash IS NULL)"""


def search_request(authority: str, query: dict) -> CapturePageRequest:
    """Accept only query definitions that the ordinary Collections reader can execute in full."""
    if (
        type(query.get("v")) is not int
        or query["v"] != 1
        or query.keys()
        - {
            "v",
            "text",
            "status",
            "favorite",
            "tags",
            "domain",
            "date_from",
            "date_to",
            "sort",
            "page",
        }
    ):
        raise ReadingBookmarkHold("unsupported_query")
    status = query.get("status")
    statuses = (
        () if status is None else (status,) if isinstance(status, str) else status
    )
    sort = query.get("sort") if query.get("sort") is not None else "created_desc"
    if not isinstance(sort, str):
        raise ReadingBookmarkHold("unsupported_query")
    try:
        return CapturePageRequest(
            authority_key=authority,
            search=query["text"] if query.get("text") is not None else "",
            statuses=statuses,
            favorite=query.get("favorite"),
            tags=query["tags"] if query.get("tags") is not None else (),
            domain=query.get("domain"),
            date_from=query.get("date_from"),
            date_to=query.get("date_to"),
            sort={"created_asc": "saved_asc", "created_desc": "saved_desc"}.get(
                sort, sort
            ),
            page=query.get("page", 1),
        )
    except CollectionsCaptureError:
        raise ReadingBookmarkHold("unsupported_query") from None


def _query(request: CapturePageRequest) -> dict:
    sort = {"saved_desc": "created_desc", "saved_asc": "created_asc"}.get(
        request.sort, request.sort
    )
    query = {"v": 1, "text": request.search, "sort": sort}
    if request.statuses:
        query["status"] = (
            request.statuses[0]
            if len(request.statuses) == 1
            else list(request.statuses)
        )
    if request.tags:
        query["tags"] = list(request.tags)
    if request.page != 1:
        query["page"] = request.page
    for key in ("favorite", "domain", "date_from", "date_to"):
        if (value := getattr(request, key)) is not None:
            query[key] = value
    return query


def _detached(record, parent) -> bool:
    anchor = record["anchor"]
    if anchor is None:
        return record["state"] == "detached" or highlight_text_mismatch(
            record["quote"], None, parent["text_content"]
        )
    if anchor.keys() - {
        "strategy",
        "start",
        "end",
        "content_hash_ref",
        "context_before",
        "context_after",
    }:
        raise ReadingBookmarkHold("unsupported_anchor")
    strategy = anchor.get("strategy")
    if strategy not in ("exact_offset", "fuzzy_quote"):
        raise ReadingBookmarkHold("unsupported_anchor")
    start, end = anchor.get("start"), anchor.get("end")
    for value in (start, end):
        if value is not None and (type(value) is not int or value < 0):
            raise ReadingBookmarkHold("unsupported_anchor")
    if (strategy == "exact_offset" and start is None) or (
        start is not None and end is not None and end < start
    ):
        raise ReadingBookmarkHold("unsupported_anchor")
    if any(
        anchor.get(field) is not None and not isinstance(anchor[field], str)
        for field in ("content_hash_ref", "context_before", "context_after")
    ):
        raise ReadingBookmarkHold("unsupported_anchor")
    return record["state"] == "detached" or highlight_text_mismatch(
        record["quote"], anchor, parent["text_content"]
    )


class NativeReadingContent:
    """Project and install children within the existing authority's open transaction."""

    def __init__(
        self,
        repo: CollectionsCaptureRepository,
        targets: NativeReadingTargets | None,
        copy_store: CollectionsOfflineStore | None,
    ) -> None:
        self.repo = repo
        self.authority = repo.authority_key
        self.targets = targets
        self.copy_store = copy_store

    def parent(
        self, conn: sqlite3.Connection, value: str, *, portable: bool
    ) -> sqlite3.Row | None:
        field = "r.portable_id" if portable else "r.local_id"
        return conn.execute(
            f"{_PARENT} AND {field}=?", (self.authority, value)
        ).fetchone()

    def row(self, conn: sqlite3.Connection, key: str | None) -> sqlite3.Row | None:
        if key is None:
            return None
        kind, _, value = key.partition(":")
        if kind not in TABLES or not value:
            raise ValueError("Invalid local Reading List content key")
        table, field, _ = TABLES[kind]
        if kind == "highlight":
            sql = """SELECT h.*, c.color FROM collection_capture_highlights h
                     LEFT JOIN reading_content_highlight_colors c USING(authority_key,highlight_id)
                     WHERE h.authority_key=? AND h.highlight_id=?"""
        elif kind == "media_source":
            sql = """SELECT capture_id, media_authority_key, media_item_id, created_at
                     FROM collection_capture_items WHERE authority_key=? AND capture_id=?
                     AND purge_state IS NULL AND media_item_id IS NOT NULL AND media_authority_key IS NOT NULL"""
        else:
            sql = f"SELECT * FROM {table} WHERE authority_key=? AND {field}=?"  # nosec B608
            if kind == "kept_copy":
                sql += " AND state='ready'"
        return conn.execute(sql, (self.authority, value)).fetchone()

    def page(self, conn: sqlite3.Connection, after: str, limit: int) -> list[str]:
        rows = conn.execute(
            """SELECT 'highlight:' || highlight_id AS key FROM collection_capture_highlights
               WHERE authority_key=:owner AND key>:after
               UNION SELECT 'saved_search:' || search_id AS key FROM collection_capture_saved_searches
               WHERE authority_key=:owner AND key>:after
               UNION SELECT 'note_link:' || link_id AS key FROM collection_capture_note_links
               WHERE authority_key=:owner AND key>:after
               UNION SELECT 'media_source:' || capture_id AS key FROM collection_capture_items
               WHERE authority_key=:owner AND key>:after AND media_item_id IS NOT NULL AND purge_state IS NULL
               UNION SELECT 'kept_copy:' || capture_id AS key FROM collection_capture_offline_files
               WHERE authority_key=:owner AND key>:after AND state='ready'
               UNION SELECT local_key AS key FROM reading_content_records WHERE authority_key=:owner AND key>:after
               ORDER BY 1 LIMIT :limit""",
            {"owner": self.authority, "after": after, "limit": limit},
        )
        return [r[0] for r in rows]

    def record(self, conn: sqlite3.Connection, key: str, row: sqlite3.Row) -> dict:
        kind = key.partition(":")[0]
        base = {"v": 1, "kind": kind}
        if kind == "saved_search":
            try:
                search = self.repo._saved_search_from_row(row)
            except CollectionsCaptureError:
                raise ReadingBookmarkHold("unsupported_query") from None
            return {
                **base,
                "name": search.name,
                "created_at": search.created_at,
                "query": _query(search.request),
            }
        parent = self.parent(conn, row["capture_id"], portable=False)
        if parent is None:
            raise ReadingBookmarkHold("missing_bookmark")
        base["bookmark"] = parent["portable_id"]
        if kind == "kept_copy":
            return {
                **base,
                "media_type": row["media_type"],
                "size": row["actual_size"],
                "digest": row["content_hash"],
            }
        base["created_at"] = row["created_at"]
        if kind == "highlight":
            try:
                anchor = (
                    json.loads(row["anchor_json"])
                    if row["anchor_json"] is not None
                    else None
                )
            except (ValueError, TypeError):
                raise ReadingBookmarkHold("unsupported_anchor") from None
            return {
                **base,
                "quote": row["quote"],
                "note": row["note"],
                "color": row["color"],
                "anchor": anchor,
                "state": "detached"
                if row["detached"]
                or highlight_text_mismatch(row["quote"], anchor, parent["text_content"])
                else "active",
            }
        if kind == "note_link":
            domain, auth, local = (
                "notes.note",
                row["note_authority_key"],
                row["note_id"],
            )
        else:
            domain, auth, local = (
                "media.item",
                row["media_authority_key"],
                row["media_item_id"],
            )
        target = self.targets.portable(domain, auth, local) if self.targets else None
        if target is None:
            raise ReadingBookmarkHold("missing_target")
        return {**base, "target": {"domain": domain, "object": target}}

    def target(self, record: dict) -> tuple[str, str]:
        target = record["target"]
        resolved = (
            self.targets.local(target["domain"], target["object"])
            if self.targets
            else None
        )
        if resolved is None:
            raise ReadingBookmarkHold("missing_target")
        return resolved

    def local_key(self, conn: sqlite3.Connection, uid: str, record: dict) -> str:
        """Find the native slot or unique collision. Callers decide whether the slot may be adopted."""
        kind = record["kind"]
        if kind == "saved_search":
            collision = conn.execute(
                "SELECT search_id FROM collection_capture_saved_searches WHERE authority_key=? AND name=?",
                (self.authority, record["name"]),
            ).fetchone()
            local = collision[0] if collision else f"search-{UUID(uid).hex}"
        else:
            parent = self.parent(conn, record["bookmark"], portable=True)
            if parent is None:
                raise ReadingBookmarkHold("missing_bookmark")
            local = parent["local_id"]
            if kind == "highlight":
                local = f"highlight-{UUID(uid).hex}"
            elif kind == "note_link":
                auth, note = self.target(record)
                collision = conn.execute(
                    """SELECT link_id FROM collection_capture_note_links
                       WHERE authority_key=? AND capture_id=? AND note_authority_key=? AND note_id=?""",
                    (self.authority, local, auth, note),
                ).fetchone()
                local = collision[0] if collision else f"link-{UUID(uid).hex}"
        return f"{kind}:{local}"

    def install(
        self,
        conn: sqlite3.Connection,
        key: str,
        record: dict,
        staged_copy: CaptureOfflineCopy | None,
    ) -> None:
        kind, _, local = key.partition(":")
        if kind != record["kind"]:
            raise ReadingBookmarkHold("identity_conflict")
        authority, now = self.authority, self.repo._clock()
        if kind == "saved_search":
            request = search_request(authority, record["query"])
            if record["name"] != record["name"].strip() or not record["name"]:
                raise ReadingBookmarkHold("unsupported_query")
            conn.execute(
                """INSERT INTO collection_capture_saved_searches
                   (authority_key,search_id,name,query_json,created_at,updated_at) VALUES(?,?,?,?,?,?)
                   ON CONFLICT(authority_key,search_id) DO UPDATE SET name=excluded.name,query_json=excluded.query_json,
                   created_at=excluded.created_at,updated_at=excluded.updated_at,revision=revision+1""",
                (
                    authority,
                    local,
                    record["name"],
                    self.repo._request_json(request),
                    record["created_at"],
                    now,
                ),
            )
            return
        parent = self.parent(conn, record["bookmark"], portable=True)
        if parent is None:
            raise ReadingBookmarkHold("missing_bookmark")
        capture = parent["local_id"]
        if kind == "highlight":
            detached = _detached(record, parent)
            conn.execute(
                """INSERT INTO collection_capture_highlights
                   (authority_key,highlight_id,capture_id,quote,note,anchor_json,detached,created_at,updated_at)
                   VALUES(?,?,?,?,?,?,?,?,?) ON CONFLICT(authority_key,highlight_id) DO UPDATE SET
                   capture_id=excluded.capture_id,quote=excluded.quote,note=excluded.note,anchor_json=excluded.anchor_json,
                   detached=excluded.detached,created_at=excluded.created_at,updated_at=excluded.updated_at,revision=revision+1""",
                (
                    authority,
                    local,
                    capture,
                    record["quote"],
                    record["note"],
                    _encode(record["anchor"]) if record["anchor"] is not None else None,
                    detached,
                    record["created_at"],
                    now,
                ),
            )
            if record["color"] is None:
                conn.execute(
                    "DELETE FROM reading_content_highlight_colors WHERE authority_key=? AND highlight_id=?",
                    (authority, local),
                )
            else:
                conn.execute(
                    """INSERT INTO reading_content_highlight_colors VALUES(?,?,?)
                       ON CONFLICT(authority_key,highlight_id) DO UPDATE SET color=excluded.color""",
                    (authority, local, record["color"]),
                )
        elif kind == "note_link":
            auth, note = self.target(record)
            conn.execute(
                """INSERT INTO collection_capture_note_links
                   (authority_key,link_id,capture_id,note_authority_key,note_id,created_at) VALUES(?,?,?,?,?,?)
                   ON CONFLICT(authority_key,link_id) DO UPDATE SET capture_id=excluded.capture_id,
                   note_authority_key=excluded.note_authority_key,note_id=excluded.note_id,created_at=excluded.created_at""",
                (authority, local, capture, auth, note, record["created_at"]),
            )
        elif kind == "media_source":
            if local != capture:
                raise ReadingBookmarkHold("identity_conflict")
            auth, media = self.target(record)
            conn.execute(
                """UPDATE collection_capture_items SET media_authority_key=?, media_item_id=?, updated_at=?,
                   revision=revision+1 WHERE authority_key=? AND capture_id=? AND purge_state IS NULL""",
                (auth, media, now, authority, capture),
            )
        else:
            if local != capture:
                raise ReadingBookmarkHold("identity_conflict")
            if staged_copy is None or self.copy_store is None:
                raise ReadingBookmarkHold("needs_bytes")
            installed = self.copy_store.publish_verified_copy(conn, staged_copy)
            if (
                installed.identity,
                installed.content_hash,
                installed.size,
                installed.media_type,
            ) != (
                CaptureIdentity(authority, capture),
                record["digest"],
                record["size"],
                record["media_type"],
            ):
                raise ReadingBookmarkHold("copy_descriptor_changed")
