from copy import deepcopy
from uuid import uuid4

import pytest


def record():
    return dict(
        url="https://example.org/story?src=original",
        canonical_url="https://example.org/story",
        title="Café",
        summary=None,
        note="One paragraph.\n\nNext.",
        status="reading",
        favorite=True,
        tags=["Travel", "animals"],
        created_at="2026-12-10T02:03:04Z",
        read_at=None,
        published_at=None,
    )


def test_bookmark_identity_is_independent_of_its_url_and_hash_preserves_authored_data():
    from tldw_chatbook.Sync_Interop.reading_contract import (
        bookmark_hash,
        portable_id,
        validate_bookmark,
    )

    item = record()
    assert portable_id(str(uid := uuid4())) == str(uid)
    assert validate_bookmark(item) == {**item, "tags": ["animals", "Travel"]}
    assert item["tags"] == ["Travel", "animals"]
    assert bookmark_hash(item) == bookmark_hash(
        {**item, "tags": list(reversed(item["tags"]))}
    )
    assert bookmark_hash(item) != bookmark_hash({**item, "summary": ""})
    assert bookmark_hash(item) != bookmark_hash({**item, "note": "Edited"})


@pytest.mark.parametrize(
    "patch",
    [
        {"favorite": 1},
        {"url": "file:///home/user/private"},
        {"canonical_url": "https://a:b@example.org/"},
        {"status": "purged"},
        {"tags": ["News", "news"]},
        {"owner_id": "other"},
        {"note": {"html": "x"}},
    ],
)
def test_invalid_or_out_of_scope_bookmark_cannot_be_materialized(patch):
    from tldw_chatbook.Sync_Interop.reading_contract import validate_bookmark

    with pytest.raises(ValueError):
        validate_bookmark({**record(), **patch})


def test_page_is_scoped_bounded_and_cannot_repeat_records_or_skip_an_empty_page():
    from tldw_chatbook.Sync_Interop.reading_contract import read_page

    scope = dict(dataset_id="personal", device_id="desktop", owner_epoch=str(uuid4()))
    obj = dict(id=str(uuid4()), head="revision-1", record=record())
    page = dict(**scope, items=[obj], next="opaque", held=0)
    assert read_page(page, scope, after=None, limit=2)[1:] == ("opaque", 0)
    for patch in (
        {"owner_epoch": str(uuid4())},
        {"items": [obj, obj]},
        {"items": [obj] * 3},
        {"next": "previous"},
        {"held": True},
        {"items": [], "next": "new", "held": 0},
    ):
        with pytest.raises(ValueError):
            read_page({**deepcopy(page), **patch}, scope, after="previous", limit=2)
