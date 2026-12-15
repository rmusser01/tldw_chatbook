"""A workspace's explicit links to enrolled canonical Notes and their portable metadata."""

from ..Research_Workspace.quick_notes import _is_provenance_keyword
from ..Utils.sync_record_digest import encoded
from ..Utils.sync_record_digest import fingerprint as fingerprint
from .reading_contract import portable_id

FEATURE = "research_workspace_quick_notes_v1"
ROUTE = "/api/v1/sync/research-workspace-quick-notes"
MAX_NOTES = 4096


def _token(value, limit):
    if (
        not isinstance(value, str)
        or not 0 < len(value) <= limit
        or value.strip() != value
        or "\0" in value
    ):
        raise ValueError("Invalid Quick Note identifier or keyword")
    return value


def _values(values, count, length):
    if not isinstance(values, list) or len(values) > count:
        raise ValueError("Invalid Quick Note metadata list")
    for value in values:
        _token(value, length)
    if values != sorted(set(values)):
        raise ValueError("Quick Note metadata must be distinct and ordered")
    return values


def validate_record(record: dict) -> dict:
    """Validate the whole link set before accepting removals or metadata changes."""
    if (
        not isinstance(record, dict)
        or record.keys() != {"v", "notes"}
        or type(record["v"]) is not int
        or record["v"] != 1
    ):
        raise ValueError("Invalid workspace Quick Notes record")
    notes = record["notes"]
    if not isinstance(notes, list) or len(notes) > MAX_NOTES:
        raise ValueError("Invalid workspace Quick Notes list")
    last = ""
    for item in notes:
        if not isinstance(item, dict) or item.keys() != {
            "note_id",
            "tags",
            "sources",
            "messages",
        }:
            raise ValueError("Invalid workspace Quick Note link")
        note_id = _token(item["note_id"], 1024)
        if note_id <= last:
            raise ValueError("Quick Note links must be distinct and ordered")
        last = note_id
        tags = _values(item["tags"], 50, 200)
        folded = {tag.casefold() for tag in tags}
        if len(tags) != len(folded) or any(_is_provenance_keyword(tag) for tag in tags):
            raise ValueError("Invalid portable Quick Note tags")
        for source in _values(item["sources"], 100, 36):
            portable_id(source)
        _values(item["messages"], 20, 1024)
    if len(encoded(record)) > 1024 * 1024:
        raise ValueError("Workspace Quick Notes exceed the sync size limit")
    return record
