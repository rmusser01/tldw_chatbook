"""Quick Note metadata never supplies canonical content or a native source ID."""

import pytest


def item(note_id="home-note", **changes):
    return {"note_id": note_id, "tags": [], "sources": [], "messages": [], **changes}


@pytest.mark.parametrize(
    "notes",
    [
        [
            item(
                tags=["Café"],
                sources=["00000000-0000-0000-0000-000000000001"],
                messages=["message-1"],
            )
        ],
        [item("1"), item("9")],
        [item(tags=["research-receipt-proof:project-alpha"])],
        [],
    ],
)
def test_workspace_note_refs_and_metadata_survive_validation(notes):
    from tldw_chatbook.Sync_Interop.research_quick_note_contract import validate_record

    record = {"v": 1, "notes": notes}
    assert validate_record(record) == record


@pytest.mark.parametrize(
    "notes",
    [
        [item("b"), item("a")],
        [item(), item()],
        [item(" ")],
        [item(tags=["B", "a", "b"])],
        [item(sources=["local-membership-1"])],
        [item(tags=["research-receipt-proof:" + "a" * 64])],
        [item(content="shadow copy")],
        [item(tags=["one", " two"])],
        [item(messages=[str(n) for n in range(21)])],
        [item("n\x00")],
        [item(tags=["tag"] * 51)],
    ],
)
def test_quick_notes_hold_an_unrepresentable_workspace(notes):
    from tldw_chatbook.Sync_Interop.research_quick_note_contract import validate_record

    with pytest.raises(ValueError):
        validate_record({"v": 1, "notes": notes})


def test_large_utf8_workspace_is_held_before_exchange():
    from tldw_chatbook.Sync_Interop.research_quick_note_contract import validate_record

    record = {
        "v": 1,
        "notes": [item(str(i).zfill(4), tags=["🪨" * 200]) for i in range(1400)],
    }
    with pytest.raises(ValueError, match="size limit"):
        validate_record(record)
