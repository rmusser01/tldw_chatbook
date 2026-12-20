"""Wire format for an editable personal collection with ordered, inert membership."""

from __future__ import annotations

from ..Utils.personal_collection_record import (
    MAX_BYTES,
    MAX_MEMBERS,
    MEMBER_DOMAINS,
    _encoded,
    _text,
    _timestamp,
    _validate_member,
    fingerprint,
    new_member,
    new_record,
    validate_record,
    validate_target,
)

FEATURE = "personal_collections_v1"
ROUTE = "/api/v1/sync/personal-collections"

__all__ = [
    "FEATURE",
    "MAX_BYTES",
    "MAX_MEMBERS",
    "MEMBER_DOMAINS",
    "ROUTE",
    "_encoded",
    "_text",
    "_timestamp",
    "_validate_member",
    "fingerprint",
    "new_member",
    "new_record",
    "validate_record",
    "validate_target",
]
