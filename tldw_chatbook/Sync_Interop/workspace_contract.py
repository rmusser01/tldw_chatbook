"""Portable metadata of a named workspace in the authenticated owner's library."""

from ..Utils.sync_record_digest import encoded, fingerprint as fingerprint

FEATURE = "owned_workspaces_v1"
ROUTE = "/api/v1/sync/owned-workspaces"
MAX_BYTES = 64 * 1024


def validate_record(record: dict) -> dict:
    """Validate an exact native projection before hashing or materialization."""
    if not isinstance(record, dict) or record.keys() != {
        "v",
        "name",
        "description",
        "archived",
    }:
        raise ValueError("Invalid workspace fields")
    if (
        type(record["v"]) is not int
        or record["v"] != 1
        or type(record["archived"]) is not bool
    ):
        raise ValueError("Invalid workspace version or archive state")
    for key in ("name", "description"):
        text = record[key]
        if not isinstance(text, str) or text != text.strip() or "\x00" in text:
            raise ValueError("Unrepresentable workspace text")
    if not record["name"] or len(encoded(record)) > MAX_BYTES:
        raise ValueError("Invalid workspace name or size")
    return record
