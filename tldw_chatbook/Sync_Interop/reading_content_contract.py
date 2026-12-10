"""Lossless wire validation for independently revisioned Reading List children."""

from __future__ import annotations

from datetime import datetime
from hashlib import sha256
import json
import re

from .reading_contract import (
    ROUTE as BOOKMARK_ROUTE,
    _text,
    _token,
    portable_id,
    read_item,
)

FEATURE = "reading_content_v1"
ROUTE = BOOKMARK_ROUTE + "/content"
_FIELDS = {
    "highlight": {
        "bookmark",
        "quote",
        "note",
        "color",
        "anchor",
        "state",
        "created_at",
    },
    "saved_search": {"name", "query", "created_at"},
    "note_link": {"bookmark", "target", "created_at"},
    "media_source": {"bookmark", "target", "created_at"},
    "kept_copy": {"bookmark", "media_type", "size", "digest"},
}


def _json(record: dict) -> bytes:
    return json.dumps(
        record,
        ensure_ascii=False,
        allow_nan=False,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")


def validate_content(record: dict) -> dict:
    """Check the portable envelope while leaving embedded query and anchor languages intact."""
    if (
        not isinstance(record, dict)
        or type(record.get("v")) is not int
        or record["v"] != 1
    ):
        raise ValueError("Unsupported Reading List content version")
    kind = record.get("kind")
    if (
        not isinstance(kind, str)
        or kind not in _FIELDS
        or record.keys() != {"v", "kind"} | _FIELDS[kind]
    ):
        raise ValueError("Unexpected Reading List content fields")
    if "bookmark" in record:
        portable_id(record["bookmark"])
    if "created_at" in record:
        datetime.fromisoformat(_token(record["created_at"], 64).replace("Z", "+00:00"))
    if kind == "highlight":
        if not _text(record["quote"], 1024 * 1024) or record["state"] not in (
            "active",
            "detached",
        ):
            raise ValueError("Invalid Reading List highlight")
        if record["note"] is not None:
            _text(record["note"], 1024 * 1024)
        if record["color"] is not None:
            _token(record["color"], 256)
        if record["anchor"] is not None and not isinstance(record["anchor"], dict):
            raise ValueError("Invalid Reading List anchor")
    elif kind == "saved_search":
        if not _text(record["name"], 4096) or not isinstance(record["query"], dict):
            raise ValueError("Invalid Reading List saved search")
    elif kind in ("note_link", "media_source"):
        target = record["target"]
        domain = "notes.note" if kind == "note_link" else "media.item"
        if (
            not isinstance(target, dict)
            or target.keys() != {"domain", "object"}
            or target["domain"] != domain
        ):
            raise ValueError("Invalid Reading List target")
        _token(target["object"], 512)
    else:
        if type(record["size"]) is not int or not 0 <= record["size"] < 2**63:
            raise ValueError("Invalid Reading List copy length")
        if not re.fullmatch(r"sha256:[0-9a-f]{64}", _token(record["digest"], 71)):
            raise ValueError("Invalid Reading List copy digest")
        if not re.fullmatch(
            r"[A-Za-z0-9!#$%&'*+.^_`|~-]+/[A-Za-z0-9!#$%&'*+.^_`|~-]+",
            _token(record["media_type"], 255),
        ):
            raise ValueError("Invalid Reading List copy media type")
    if len(_json(record)) > 3 * 1024 * 1024:
        raise ValueError("Reading List content exceeds the transfer limit")
    return record


def content_hash(record: dict) -> str:
    """Hash the full validated payload, including opaque fields in anchors or queries."""
    return "sha256:" + sha256(_json(validate_content(record))).hexdigest()


def read_content_item(item: dict) -> tuple[str, str, dict | None]:
    return read_item(item, validate=validate_content)
