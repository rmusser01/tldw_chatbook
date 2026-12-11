"""The personal workspace capability represents only native, portable metadata."""

import pytest

from tldw_chatbook.Sync_Interop.workspace_contract import fingerprint, validate_record


RECORD = {
    "v": 1,
    "name": "Field notes",
    "description": "Part I\n資料",
    "archived": False,
}


def test_workspace_preserves_authored_text_and_archive_in_receipts():
    assert validate_record(dict(RECORD)) == RECORD
    assert fingerprint(dict(reversed(list(RECORD.items())))) == fingerprint(RECORD)
    assert fingerprint({**RECORD, "archived": True}) != fingerprint(RECORD)


@pytest.mark.parametrize(
    "fields",
    [
        {"archived": 1},
        {"v": True},
        {"name": " "},
        {"description": None},
        {"name": " padded"},
        {"description": "資料" * 14000},
        {"description": "after\x00null"},
        {"source_ids": []},
        {"assistant_defaults": {}},
        {"folder": "/private"},
        {"share_members": ["other"]},
    ],
)
def test_workspace_rejects_unrepresentable_data_and_foreign_fields(fields):
    with pytest.raises(ValueError):
        validate_record({**RECORD, **fields})
