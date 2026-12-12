"""The ordered, parent-bound attachment contract for personal Chat messages."""

from __future__ import annotations

import hashlib
import json
import re
import sqlite3
from uuid import NAMESPACE_URL, uuid5

from tldw_chatbook.Chat.attachment_metadata import portable_name

from .chat_capture import ChatSyncHold, MESSAGE

FEATURE = "chat_message_attachments_v2"
MAX_COUNT = 16
MAX_TOTAL_BYTES = 32 * 1024 * 1024
MAX_IMAGE_BYTES = 5 * 1024 * 1024
_MIME = re.compile(r"[a-z0-9][a-z0-9!#$&^_.+\-]*/[a-z0-9][a-z0-9!#$&^_.+\-]*")
_FIELDS = {"attachment_id", "display_name", "mime_type", "size_bytes", "sha256"}


def attachment_id(dataset: str, message: str, position: int, digest: str) -> str:
    """Derive a retry-stable identity bound to one dataset, message and slot."""
    key = json.dumps(
        [dataset, MESSAGE, message, position, digest],
        ensure_ascii=False,
        separators=(",", ":"),
    )
    return str(uuid5(NAMESPACE_URL, key))


def validate_manifest(files: object, dataset: str, message: str) -> None:
    if not isinstance(files, list) or not 1 <= len(files) <= MAX_COUNT:
        raise ChatSyncHold("chat_attachment_manifest_invalid")
    total = 0
    for position, item in enumerate(files):
        if not isinstance(item, dict) or set(item) != _FIELDS:
            raise ChatSyncHold("chat_attachment_manifest_invalid")
        digest, size, mime = item["sha256"], item["size_bytes"], item["mime_type"]
        if (
            not isinstance(digest, str)
            or re.fullmatch(r"[0-9a-f]{64}", digest) is None
            or item["attachment_id"]
            != attachment_id(dataset, message, position, digest)
            or not isinstance(mime, str)
            or len(mime) > 255
            or _MIME.fullmatch(mime) is None
            or not portable_name(item["display_name"])
            or type(size) is not int
            or size < 0
            or mime.startswith("image/")
            and not 0 < size <= MAX_IMAGE_BYTES
        ):
            raise ChatSyncHold("chat_attachment_manifest_invalid")
        total += size
    if total > MAX_TOTAL_BYTES:
        raise ChatSyncHold("chat_attachment_limit")


def native_files(
    cursor: sqlite3.Cursor, row: sqlite3.Row, *, enabled: bool, scope: str | None = None
) -> tuple[list[dict], tuple[bytes, ...]]:
    """Read native slots only, requiring a complete, bounded, contiguous aggregate."""
    primary = row["image_data"]
    sizes = cursor.execute(
        "SELECT COUNT(*),COALESCE(SUM(length(data)),0) FROM message_attachments WHERE message_id=?",
        (row["id"],),
    ).fetchone()
    primary_name = (
        row["attachment_display_name"]
        if "attachment_display_name" in row.keys()
        else None
    )
    if (
        primary is None
        and row["image_mime_type"] is None
        and not sizes[0]
        and not primary_name
    ):
        return [], ()
    if not enabled:
        raise ChatSyncHold("chat_attachment_dependency")
    if primary is None:
        raise ChatSyncHold("chat_attachment_manifest_invalid")
    if sizes[0] >= MAX_COUNT or len(primary) + sizes[1] > MAX_TOTAL_BYTES:
        raise ChatSyncHold("chat_attachment_limit")
    dataset = (
        scope
        or cursor.execute("SELECT dataset_id FROM chat_sync_binding").fetchone()[0]
    )
    slots = [(0, primary, row["image_mime_type"], primary_name)]
    slots.extend(
        cursor.execute(
            "SELECT position,data,mime_type,display_name FROM message_attachments WHERE message_id=? ORDER BY position",
            (row["id"],),
        )
    )
    files, contents = [], []
    for index, (position, data, mime, name) in enumerate(slots):
        if index != position or not isinstance(data, bytes):
            raise ChatSyncHold("chat_attachment_manifest_invalid")
        digest = hashlib.sha256(data).hexdigest()
        files.append(
            dict(
                attachment_id=attachment_id(dataset, row["id"], index, digest),
                display_name=name or None,
                mime_type=mime,
                size_bytes=len(data),
                sha256=digest,
            )
        )
        contents.append(data)
    validate_manifest(files, dataset, row["id"])
    return files, tuple(contents)


def verify_bytes(files: list[dict], contents: tuple[bytes, ...]) -> None:
    if len(files) != len(contents) or any(
        type(data) is not bytes
        or len(data) != item["size_bytes"]
        or hashlib.sha256(data).hexdigest() != item["sha256"]
        for item, data in zip(files, contents, strict=True)
    ):
        raise ChatSyncHold("chat_attachment_bytes_unverified")
