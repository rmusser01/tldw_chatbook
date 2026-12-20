"""Cross-product identity and selection rules for Research source lists."""

from uuid import UUID

import pytest


def uid(i):
    return str(UUID(int=i))


def record(selection=None):
    return {
        "v": 1,
        "sources": [{"id": uid(i), "media_id": uid(i + 10)} for i in (1, 2)],
        "selection": selection,
    }


def test_implicit_empty_subset_and_explicit_all_have_distinct_receipts():
    from tldw_chatbook.Sync_Interop.research_source_contract import (
        fingerprint,
        validate_record,
    )

    states = [record(selected) for selected in (None, [], [uid(2)], [uid(1), uid(2)])]
    assert [validate_record(state) for state in states] == states
    assert len({fingerprint(state) for state in states}) == 4


@pytest.mark.parametrize(
    "change",
    [
        {"v": True},
        {"workspace_id": "native-1"},
        {"selection": [uid(3)]},
        {"selection": [uid(2), uid(1)]},
        {"selection": [uid(1), uid(1)]},
        {"sources": [{"id": uid(1), "media_id": "4"}]},
        {
            "sources": [
                {"id": uid(1), "media_id": uid(2)},
                {"id": uid(1), "media_id": uid(3)},
            ]
        },
        {
            "sources": [
                {"id": uid(1), "media_id": uid(3)},
                {"id": uid(2), "media_id": uid(3)},
            ]
        },
        {"sources": [{"id": uid(1), "media_id": uid(2), "url": "private"}]},
        {"sources": [{"id": uid(i), "media_id": uid(i)} for i in range(4097)]},
    ],
)
def test_invalid_list_cannot_partially_replace_workspace(change):
    from tldw_chatbook.Sync_Interop.research_source_contract import validate_record

    with pytest.raises(ValueError):
        validate_record({**record(), **change})
