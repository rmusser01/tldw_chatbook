from uuid import uuid4

import pytest

from tldw_chatbook.Sync_Interop.reading_content_contract import (
    content_hash,
    validate_content,
)


def test_future_query_and_anchor_survive_wire_validation():
    future = {"v": 4, "any": [{"inside": ["a", None, True]}]}
    created = "2026-12-10T16:01:02Z"
    search = dict(
        v=1, kind="saved_search", name=" Café ", query=future, created_at=created
    )
    highlight = dict(
        v=1,
        kind="highlight",
        bookmark=str(uuid4()),
        quote=" a\r\n",
        note="",
        color=None,
        anchor={"strategy": "future", "coords": [1, 2]},
        state="detached",
        created_at=created,
    )
    for record in [search, highlight]:
        assert validate_content(record) == record
        assert content_hash(record) == content_hash(
            dict(reversed(list(record.items())))
        )


def test_copy_descriptor_contains_only_a_digest_length_and_type():
    record = dict(
        v=1,
        kind="kept_copy",
        bookmark=str(uuid4()),
        size=3,
        media_type="text/plain",
        digest="sha256:" + "1" * 64,
    )
    assert validate_content(record) == record
    for change in (
        {"path": "/other/file"},
        {"size": True},
        {"size": -1},
        {"digest": "md5:abc"},
        {"media_type": "bad\nheader"},
    ):
        with pytest.raises(ValueError):
            validate_content({**record, **change})
