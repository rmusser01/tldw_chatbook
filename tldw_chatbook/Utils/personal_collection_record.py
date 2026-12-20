"""Pure personal-collection and portable-id validation shared by DB recovery and sync."""

from __future__ import annotations

from datetime import datetime
import re
from uuid import UUID, uuid4

from .sync_record_digest import encoded as _encoded, fingerprint
from .timestamps import utc_now_iso

MAX_MEMBERS = 10_000
MAX_BYTES = 8 * 1024 * 1024
MEMBER_DOMAINS = {
    "note": "notes.note",
    "media": "media.item",
    "conversation": "chat.conversation",
    "bookmark": "reading.bookmark",
    "capture": "reading.bookmark",
}
_RECORD = {"v", "name", "description", "created_at", "archived", "members"}
_MEMBER = {"id", "source_type", "title", "created_at", "target"}
_OBJECT_ID = re.compile(r"[A-Za-z0-9][A-Za-z0-9._:@+-]{0,511}")


def portable_id(value: str) -> str:
    """Require a canonical UUID string for portable sync identities."""
    if not isinstance(value, str) or str(UUID(value)) != value:
        raise ValueError("Invalid portable bookmark identity")
    return value


def reading_text(value: object, limit: int) -> str:
    if (
        not isinstance(value, str)
        or "\0" in value
        or len(value.encode("utf-8")) > limit
    ):
        raise ValueError("Unsupported bookmark text")
    return value


def reading_token(value: object, limit: int) -> str:
    if not reading_text(value, limit) or any(
        ord(ch) < 32 or ord(ch) == 127 for ch in value
    ):
        raise ValueError("Invalid Reading List token")
    return value


def validate_head_reference(uid: object, head: object) -> tuple[str, str]:
    """Validate a portable object id and head token for recovery and sync."""
    return portable_id(uid), reading_token(head, 256)


def _text(value: object, limit: int) -> str:
    if (
        not isinstance(value, str)
        or "\0" in value
        or len(value.encode("utf-8")) > limit
    ):
        raise ValueError("Invalid personal collection text")
    return value


def _timestamp(value: object) -> None:
    stamp = _text(value, 64)
    try:
        datetime.fromisoformat(stamp.replace("Z", "+00:00"))
    except ValueError:
        raise ValueError("Invalid personal collection date") from None


def _validate_member(member: dict) -> None:
    if not isinstance(member, dict) or member.keys() != _MEMBER:
        raise ValueError("Invalid personal collection member fields")
    uid = member["id"]
    if not isinstance(uid, str) or str(UUID(uid)) != uid:
        raise ValueError("Invalid personal collection member identity")
    kind = _text(member["source_type"], 256)
    if not kind.strip() or any(ord(char) < 32 or ord(char) == 127 for char in kind):
        raise ValueError("Invalid personal collection member type")
    _text(member["title"], 16_384)
    _timestamp(member["created_at"])
    target = validate_target(member["target"])
    if target is not None and MEMBER_DOMAINS.get(kind.casefold()) != target["domain"]:
        raise ValueError("The reference does not match the member type")


def validate_target(target: object) -> dict[str, str] | None:
    """Return a portable reference or an unresolved member's null target."""
    if target is None:
        return None
    if not isinstance(target, dict) or target.keys() != {"domain", "object"}:
        raise ValueError("Invalid personal collection reference fields")
    if (
        not isinstance(target["domain"], str)
        or target["domain"] not in MEMBER_DOMAINS.values()
    ):
        raise ValueError("Unknown personal collection reference domain")
    if not isinstance(target["object"], str) or not _OBJECT_ID.fullmatch(
        target["object"]
    ):
        raise ValueError("Invalid portable object identifier")
    return {"domain": target["domain"], "object": target["object"]}


def validate_record(record: dict) -> dict:
    """Validate one complete record before any native mutation, preserving exact text."""
    if not isinstance(record, dict) or record.keys() != _RECORD:
        raise ValueError("Invalid personal collection fields")
    if (
        type(record["v"]) is not int
        or record["v"] != 1
        or type(record["archived"]) is not bool
    ):
        raise ValueError("Unsupported personal collection version or lifecycle")
    if not _text(record["name"], 4096).strip():
        raise ValueError("A personal collection needs a name")
    _text(record["description"], 1024 * 1024)
    _timestamp(record["created_at"])
    members = record["members"]
    if not isinstance(members, list) or len(members) > MAX_MEMBERS:
        raise ValueError("Invalid personal collection membership")
    seen = set()
    text_size = len(record["description"].encode("utf-8"))
    for member in members:
        _validate_member(member)
        if member["id"] in seen:
            raise ValueError("Repeated personal collection member identity")
        seen.add(member["id"])
        text_size += len(member["title"].encode("utf-8"))
        if text_size > MAX_BYTES:
            raise ValueError("Personal collection exceeds the transfer limit")
    if len(_encoded(record)) > MAX_BYTES:
        raise ValueError("Personal collection exceeds the transfer limit")
    return record


def new_record(name: str, description: str = "") -> dict:
    """Create an active, empty collection for the normal editor."""
    return validate_record(
        {
            "v": 1,
            "name": name,
            "description": description,
            "created_at": utc_now_iso(),
            "archived": False,
            "members": [],
        }
    )


def new_member(source_type: str, title: str, target: dict | None = None) -> dict:
    """Create a member with its own identity and an optional portable reference."""
    member = {
        "id": str(uuid4()),
        "source_type": source_type,
        "title": title,
        "created_at": utc_now_iso(),
        "target": target,
    }
    _validate_member(member)
    return member


__all__ = [
    "MAX_BYTES",
    "MAX_MEMBERS",
    "MEMBER_DOMAINS",
    "_encoded",
    "_text",
    "_timestamp",
    "_validate_member",
    "fingerprint",
    "new_member",
    "new_record",
    "portable_id",
    "reading_text",
    "reading_token",
    "validate_head_reference",
    "validate_record",
    "validate_target",
]
