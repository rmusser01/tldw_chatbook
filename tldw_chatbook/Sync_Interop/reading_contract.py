"""Portable v1 projection of a native personal Reading List bookmark."""

from __future__ import annotations

from datetime import datetime
from hashlib import sha256
import json
from urllib.parse import urlsplit
from uuid import UUID

FEATURE = "reading_bookmarks_v1"
ROUTE = "/api/v1/sync/reading"
FIELDS = frozenset(
    (
        "url",
        "canonical_url",
        "title",
        "summary",
        "note",
        "status",
        "favorite",
        "tags",
        "published_at",
        "read_at",
        "created_at",
    )
)
STATES = frozenset(("saved", "reading", "read", "archived"))


class ReadingBookmarkHold(ValueError):
    """One bookmark needs review while unrelated bookmarks may proceed."""

    def __init__(self, reason: str, *, portable_id: str | None = None) -> None:
        super().__init__(reason)
        self.portable_id = portable_id


def portable_id(value: str) -> str:
    if not isinstance(value, str) or str(UUID(value)) != value:
        raise ValueError("Invalid portable bookmark identity")
    return value


def _text(value, limit):
    if (
        not isinstance(value, str)
        or "\0" in value
        or len(value.encode("utf-8")) > limit
    ):
        raise ValueError("Unsupported bookmark text")
    return value


def _token(value, limit):
    if not _text(value, limit) or any(ord(ch) < 32 or ord(ch) == 127 for ch in value):
        raise ValueError("Invalid Reading List token")
    return value


def validate_bookmark(record: dict) -> dict:
    """Return a lossless field projection with a deterministic order for the tag set."""
    if not isinstance(record, dict) or record.keys() != FIELDS:
        raise ValueError("Unexpected bookmark fields")
    for key in ("url", "canonical_url"):
        url = _token(record[key], 8192)
        parts = urlsplit(url)
        if (
            parts.scheme not in ("http", "https")
            or not parts.hostname
            or parts.username is not None
            or parts.password is not None
            or " " in url
            or "\\" in url
        ):
            raise ValueError("Unsupported bookmark URL")
        _ = parts.port  # Validate the optional port without rewriting the URL.
    for key, limit in (
        ("title", 4096),
        ("summary", 1024 * 1024),
        ("note", 1024 * 1024),
    ):
        if record[key] is not None:
            _text(record[key], limit)
    if (
        not isinstance(record["status"], str)
        or record["status"] not in STATES
        or type(record["favorite"]) is not bool
    ):
        raise ValueError("Invalid bookmark reading state")
    for key in ("created_at", "published_at", "read_at"):
        value = record[key]
        if value is not None or key == "created_at":
            datetime.fromisoformat(_token(value, 64).replace("Z", "+00:00"))
    tags = record["tags"]
    if not isinstance(tags, list) or len(tags) > 128:
        raise ValueError("Invalid bookmark tags")
    if any(_token(tag, 256) != tag.strip() for tag in tags) or len(
        {tag.casefold() for tag in tags}
    ) != len(tags):
        raise ValueError("Unsupported or duplicate bookmark tag")
    return {**record, "tags": sorted(tags, key=lambda tag: (tag.casefold(), tag))}


def bookmark_hash(record: dict) -> str:
    encoded = json.dumps(
        validate_bookmark(record),
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    )
    return "sha256:" + sha256(encoded.encode("utf-8")).hexdigest()


def check_scope(body: dict, scope: dict) -> None:
    if not isinstance(body, dict) or any(
        body.get(key) != value for key, value in scope.items()
    ):
        raise ValueError("Reading List response belongs to another enrollment")


def read_item(
    item: dict, *, validate=validate_bookmark
) -> tuple[str, str, dict | None]:
    if not isinstance(item, dict) or "record" not in item:
        raise ValueError("Invalid Reading List response")
    obj = portable_id(item.get("id"))
    head = _token(item.get("head"), 256)
    return (
        obj,
        head,
        None if item["record"] is None else validate(item["record"]),
    )


def read_page(
    body: dict,
    scope: dict,
    *,
    after: str | None,
    limit: int,
    validate=validate_bookmark,
):
    """Verify the whole page before the first native apply."""
    check_scope(body, scope)
    rows, held = body.get("items"), body.get("held")
    if (
        not isinstance(rows, list)
        or len(rows) > limit
        or type(held) is not int
        or held < 0
        or "next" not in body
    ):
        raise ValueError("Invalid Reading List page")
    items = [read_item(row, validate=validate) for row in rows]
    if len({row[0] for row in items}) != len(items):
        raise ValueError("Duplicate portable bookmark on a page")
    cursor = body["next"]
    if cursor is not None and (
        _token(cursor, 2048) == after or (not items and not held)
    ):
        raise ValueError("Invalid Reading List continuation")
    return items, cursor, held
