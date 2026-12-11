"""A workspace transcript must be complete before it can replace an earlier version."""

import pytest

from tldw_chatbook.Sync_Interop.research_chat_contract import (
    portable_id,
    timestamp,
    validate_record,
)


def _thread():
    stamp = timestamp("2026-12-11 12:00:00")
    first = dict(
        id="one",
        parent_message_id=None,
        sender="user",
        content="hello",
        timestamp=stamp,
        deleted=False,
    )
    reply = dict(
        first,
        id="two",
        parent_message_id="one",
        sender="assistant",
        content="hello back",
    )
    return dict(
        v=1,
        workspace_id=portable_id("parent"),
        id="chat",
        title="test",
        state="in-progress",
        created_at=stamp,
        deleted=False,
        messages=[first, reply],
    )


def test_parent_edges_and_utc_are_independent_of_the_native_backend():
    graph = _thread()
    assert validate_record(graph) == graph
    assert graph["created_at"] == timestamp("2026-12-11T04:00:00-08:00")
    graph["messages"][0].update(deleted=True, content="")
    assert validate_record(graph) == graph


@pytest.mark.parametrize(
    "override",
    [
        dict(id="one"),
        dict(parent_message_id="two"),
        dict(parent_message_id="foreign"),
        dict(deleted=True),
        dict(deleted=0),
        dict(timestamp="yesterday"),
        dict(metadata="secret"),
        dict(sender=""),
        dict(content=None),
    ],
)
def test_incomplete_or_ambiguous_transcript_is_rejected(override):
    graph = _thread()
    graph["messages"][1].update(override)
    with pytest.raises(ValueError):
        validate_record(graph)


def test_reject_cycles_unsorted_messages_and_residual_deleted_content():
    graph = _thread()
    graph["messages"][0]["parent_message_id"] = "two"
    with pytest.raises(ValueError):
        validate_record(graph)
    graph = _thread()
    graph["messages"].reverse()
    with pytest.raises(ValueError):
        validate_record(graph)
    graph = _thread()
    graph.update(deleted=True, state=None, messages=[])
    with pytest.raises(ValueError):
        validate_record(graph)
