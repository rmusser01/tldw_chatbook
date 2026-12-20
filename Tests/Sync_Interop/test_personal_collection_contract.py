"""The collection document is an ordered set of inert, portable references."""

from copy import deepcopy
from uuid import uuid4

import pytest

from tldw_chatbook.Sync_Interop.personal_collection_contract import (
    fingerprint,
    new_member,
    new_record,
    validate_record,
    validate_target,
)


def test_round_trip_preserves_member_order_and_unresolved_labels():
    doc = new_record("Research", "Line one\r\nδ")
    unresolved = new_member("unrecognized.entry", "  Original 🪶 label  ")
    note = new_member("note", "", {"domain": "notes.note", "object": str(uuid4())})
    doc["members"] = [unresolved, note]
    assert validate_record(doc) == doc
    assert validate_record(doc)["members"][0]["target"] is None
    assert fingerprint(doc) == fingerprint(deepcopy(doc))
    assert fingerprint(doc) != fingerprint({**doc, "members": [note, unresolved]})


def test_conflicting_or_device_local_identifiers_cannot_be_published():
    doc = new_record("Research")
    row = new_member("note", "Label")
    with pytest.raises(ValueError):
        validate_record({**doc, "members": [row, row]})
    for target in (
        {"domain": "notes.note", "object": "/home/notes"},
        {"domain": "file", "object": "owner"},
        {"domain": "notes.note", "object": "https://local/foo"},
    ):
        with pytest.raises(ValueError):
            validate_record({**doc, "members": [{**row, "target": target}]})
        with pytest.raises(ValueError):
            validate_target(target)
    for change in (
        {"v": True},
        {"archived": 1},
        {"name": "  "},
        {"device_path": "private"},
    ):
        with pytest.raises(ValueError):
            validate_record({**doc, **change})


def test_portable_target_validation_can_be_used_before_legacy_import():
    target = {"domain": "notes.note", "object": "note-123"}
    assert validate_target(None) is None
    result = validate_target(target)
    assert result == target and result is not target


def test_unknown_types_stay_unresolved_and_known_types_match_their_portable_domain():
    target = {"domain": "reading.bookmark", "object": "one"}
    assert new_member("capture", "Article", target)["target"] == target
    for kind in ("future.kind", "note"):
        with pytest.raises(ValueError, match="member type"):
            new_member(kind, "Label", target)


def test_collection_and_member_creation_write_canonical_millisecond_utc():
    import re

    for row in (new_record("Research"), new_member("note", "Log")):
        assert re.fullmatch(
            r"\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}\.\d{3}Z", row["created_at"]
        )
