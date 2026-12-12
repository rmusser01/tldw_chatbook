"""Console Delete counts the rows the database delete tombstones (TASK-33628.3).

The Console's Delete confirmation and its receipt counted the in-memory tree
(``ConsoleChatStore.subtree_message_ids``), while
``CharactersRAGDB.soft_delete_message_subtree`` tombstones every live row it
reaches by ``parent_message_id`` (plus the hidden flat roots the Console seeds
it with). Three kinds of row are never store nodes, so "Delete N messages" and
"Deleted N messages" understated what was removed:

* a ``role='tool'`` row (``_ingest_full_tree`` never registers one);
* an empty row (``console_messages_from_conversation_tree`` drops it and
  re-parents its children to the nearest kept ancestor);
* a hidden tool or empty root later in a legacy flat chain (TASK-33628.7).

Every case runs the real ``ConsoleChatStore`` over the real
``ChatPersistenceService`` and an in-memory ``CharactersRAGDB``, and compares
the counts with the rows the database actually tombstoned.
"""

from __future__ import annotations

from typing import Any

import pytest

from tldw_chatbook.Chat.chat_conversation_service import ChatConversationService
from tldw_chatbook.Chat.chat_persistence_service import ChatPersistenceService
from tldw_chatbook.Chat.console_chat_store import ConsoleChatStore
from tldw_chatbook.Chat.console_conversation_hydration import (
    console_messages_from_conversation_tree,
)
from tldw_chatbook.Chat.console_message_delete import (
    ConsoleDeleteScope,
    console_delete_receipt_copy,
    console_delete_scope,
    delete_subtree_for_undo,
    restore_deleted_subtree,
)
from tldw_chatbook.DB.ChaChaNotes_DB import CharactersRAGDB

# The real Console store goes through config-participant admission, which the
# per-test sandbox refuses (RecoveryRequired); keep the collection-time profile.
pytestmark = pytest.mark.bootstrap_profile

#: ``(id, role, parent, content)``; an empty ``content`` is saved as an empty
#: row, as builds before ``add_message`` refused one did.
Row = tuple[str, str, str | None, str]


def _row(message_id: str, role: str, parent: str | None, content: str = "") -> Row:
    return (message_id, role, parent, content or f"{message_id} text")


def _empty(message_id: str, parent: str | None) -> Row:
    return (message_id, "assistant", parent, "")


def _seed(db: CharactersRAGDB, rows: list[Row], leaf: str) -> str:
    conversation_id = db.add_conversation({"title": "Delete counts rows"})
    for index, (message_id, role, parent, content) in enumerate(rows):
        db.add_message(
            {
                "id": message_id,
                "conversation_id": conversation_id,
                "sender": role,
                "role": role,
                "content": content or "placeholder",
                "parent_message_id": parent,
                "timestamp": f"2026-12-11T00:00:{index:02d}.000000+00:00",
            }
        )
        if not content:
            # add_message now refuses an empty row; older builds saved them.
            db.update_message(message_id, {"content": ""}, 1, preserve_descendants=True)
    db.set_conversation_active_cursor(
        conversation_id, active_leaf_message_id=leaf, before_message_id=None
    )
    return conversation_id


def _open_store(db: CharactersRAGDB, conversation_id: str) -> tuple[Any, str, dict]:
    tree = ChatConversationService(db).get_conversation_tree(
        conversation_id, depth_cap=10_000, root_limit=10_000
    )
    store = ConsoleChatStore(persistence=ChatPersistenceService(db))
    session = store.restore_persisted_session(
        title="Delete counts rows",
        workspace_id=None,
        persisted_conversation_id=conversation_id,
        all_nodes=console_messages_from_conversation_tree(tree, db=db),
        active_leaf_persisted_id=db.get_conversation_active_cursor(conversation_id)[0],
    )
    native = {
        node.persisted_message_id: node.id
        for node in store._nodes_by_session[session.id].values()
    }
    return store, session.id, native


def _row_states(
    db: CharactersRAGDB, conversation_id: str
) -> dict[str, tuple[int, int]]:
    """Return every row's ``(deleted, version)``, deleted rows included."""
    with db.transaction() as conn:
        rows = conn.execute(
            "SELECT id, deleted, version FROM messages WHERE conversation_id = ?",
            (conversation_id,),
        ).fetchall()
    return {row["id"]: (int(row["deleted"]), int(row["version"])) for row in rows}


def _visible(store: Any, session_id: str) -> list[str | None]:
    return [m.persisted_message_id for m in store.messages_for_session(session_id)]


#: A tool row between two assistant rounds, as a tool-calling turn is saved:
#: the follow-up answer hangs under the tool result.
_TOOL_MID_CHAIN = [
    _row("u1", "user", None),
    _row("a1", "assistant", "u1"),
    _row("t1", "tool", "a1"),
    _row("a2", "assistant", "t1"),
    _row("u2", "user", "a2"),
    _row("a3", "assistant", "u2"),
]
#: A tool result saved as a leaf beside the next prompt.
_TOOL_LEAF = [
    _row("u1", "user", None),
    _row("a1", "assistant", "u1"),
    _row("t1", "tool", "a1"),
    _row("u2", "user", "a1"),
    _row("a2", "assistant", "u2"),
]
#: An empty reply row with the conversation continuing beneath it.
_EMPTY_MID_CHAIN = [
    _row("u1", "user", None),
    _row("a1", "assistant", "u1"),
    _empty("x1", "a1"),
    _row("u2", "user", "x1"),
    _row("a2", "assistant", "u2"),
]
#: A legacy flat conversation (every parent NULL) with a hidden tool root.
_FLAT_WITH_TOOL_ROOT = [
    _row("f0", "user", None),
    _row("f1", "assistant", None),
    _row("t1", "tool", None),
    _row("f2", "user", None),
    _row("f3", "assistant", None),
]
#: Both kinds of hidden row in one threaded conversation.
_TOOL_AND_EMPTY = [
    _row("u1", "user", None),
    _row("a1", "assistant", "u1"),
    _row("t1", "tool", "a1"),
    _row("u2", "user", "a1"),
    _empty("x1", "u2"),
    _row("a2", "assistant", "u2"),
]
#: No hidden row: the counts agreed before this task and must still agree.
_PLAIN = [
    _row("u1", "user", None),
    _row("a1", "assistant", "u1"),
    _row("u2", "user", "a1"),
    _row("a2", "assistant", "u2"),
]

_CASES = [
    pytest.param(
        _TOOL_MID_CHAIN,
        "a3",
        "u1",
        set("u1 a1 t1 a2 u2 a3".split()),
        id="tool-row-mid-chain",
    ),
    pytest.param(_TOOL_LEAF, "a2", "a1", {"a1", "t1", "u2", "a2"}, id="tool-row-leaf"),
    pytest.param(
        _EMPTY_MID_CHAIN, "a2", "a1", {"a1", "x1", "u2", "a2"}, id="empty-row-mid-chain"
    ),
    pytest.param(
        _FLAT_WITH_TOOL_ROOT,
        "f3",
        "f1",
        {"f1", "t1", "f2", "f3"},
        id="flat-hidden-tool-root",
    ),
    pytest.param(
        _TOOL_AND_EMPTY,
        "a2",
        "a1",
        {"a1", "t1", "u2", "x1", "a2"},
        id="tool-and-empty-rows",
    ),
    pytest.param(_PLAIN, "a2", "u2", {"u2", "a2"}, id="no-hidden-rows"),
]


@pytest.mark.parametrize(("rows", "leaf", "target", "removed"), _CASES)
def test_delete_scope_and_receipt_count_the_rows_the_delete_tombstones(
    rows, leaf, target, removed
):
    """AC#1: the confirmation and receipt state the tombstoned row count."""
    db = CharactersRAGDB(":memory:", "delete-counts")
    conversation_id = _seed(db, rows, leaf)
    store, _session_id, native = _open_store(db, conversation_id)

    scope = console_delete_scope(store, native[target])
    deleted, _held = delete_subtree_for_undo(store, native[target])

    tombstoned = {
        message_id
        for message_id, (flag, _version) in _row_states(db, conversation_id).items()
        if flag
    }
    assert tombstoned == removed
    # "Delete N messages" before, "Deleted N messages" after: both N are the
    # rows the delete removed, hidden tool and empty rows included.
    assert scope.removed_count == len(tombstoned)
    assert scope.confirm_label == f"Delete {len(tombstoned)} messages"
    assert deleted.count == len(tombstoned)


#: The confirmation names how many removed rows the transcript does not show
#: (owner decision 2026-12-11), from the same count the preview read; with
#: none hidden it says nothing more. The u1 delete in the mid-chain shape also
#: reaches a1, which the transcript hangs on another branch.
_PROMPTS = [
    pytest.param(
        _TOOL_MID_CHAIN,
        "a3",
        "u1",
        "Delete this message and 5 later messages (1 on other branches, 1 not shown)?",
        "Deleted 6 messages from transcript.",
        id="tool-row-mid-chain",
    ),
    pytest.param(
        _TOOL_LEAF,
        "a2",
        "a1",
        "Delete this message and 3 later messages (1 not shown)?",
        "Deleted 4 messages from transcript.",
        id="tool-row-leaf",
    ),
    pytest.param(
        _EMPTY_MID_CHAIN,
        "a2",
        "a1",
        "Delete this message and 3 later messages (1 not shown)?",
        "Deleted 4 messages from transcript.",
        id="empty-row-mid-chain",
    ),
    pytest.param(
        _FLAT_WITH_TOOL_ROOT,
        "f3",
        "f1",
        "Delete this message and 3 later messages (1 not shown)?",
        "Deleted 4 messages from transcript.",
        id="flat-hidden-tool-root",
    ),
    pytest.param(
        _TOOL_AND_EMPTY,
        "a2",
        "a1",
        "Delete this message and 4 later messages (2 not shown)?",
        "Deleted 5 messages from transcript.",
        id="tool-and-empty-rows",
    ),
    pytest.param(
        _PLAIN,
        "a2",
        "u2",
        "Delete this message and 1 later message?",
        "Deleted 2 messages from transcript.",
        id="no-hidden-rows",
    ),
    pytest.param(
        _PLAIN,
        "a2",
        "a2",
        "Delete this message?",
        "Deleted message from transcript.",
        id="one-message",
    ),
]


@pytest.mark.parametrize(("rows", "leaf", "target", "prompt", "receipt"), _PROMPTS)
def test_the_confirmation_names_rows_the_transcript_does_not_show(
    rows, leaf, target, prompt, receipt
):
    """Owner decision 2026-12-11: "(N not shown)" when, and only when, N > 0.

    The last-action copy counts the same rows. It keeps its "from transcript"
    wording until TASK-33628.31 (after TASK-42242) aligns it with the receipt.
    """
    db = CharactersRAGDB(":memory:", "delete-counts")
    conversation_id = _seed(db, rows, leaf)
    store, _session_id, native = _open_store(db, conversation_id)

    scope = console_delete_scope(store, native[target])
    deleted, _held = delete_subtree_for_undo(store, native[target])

    assert scope.prompt == prompt
    assert ("not shown" in scope.prompt) is bool(scope.hidden_row_ids)
    assert console_delete_receipt_copy(deleted.count) == receipt


def test_a_scope_names_off_branch_and_unshown_rows_in_one_note():
    """Both notes share one parenthesis, other branches first."""
    scope = ConsoleDeleteScope(
        message_id="m1",
        subtree_ids=("m1", "m2", "m3"),
        off_branch_count=2,
        hidden_row_ids=("t1",),
    )

    assert scope.prompt == (
        "Delete this message and 3 later messages (2 on other branches, 1 not shown)?"
    )
    assert scope.confirm_label == "Delete 4 messages"


@pytest.mark.parametrize(("rows", "leaf", "target", "removed"), _CASES)
def test_undo_restores_exactly_the_rows_the_delete_tombstoned(
    rows, leaf, target, removed
):
    """AC#2: Undo puts back the tombstoned rows, and touches no other row."""
    db = CharactersRAGDB(":memory:", "delete-counts")
    conversation_id = _seed(db, rows, leaf)
    store, session_id, native = _open_store(db, conversation_id)
    before = _row_states(db, conversation_id)
    shown = _visible(store, session_id)

    deleted, held = delete_subtree_for_undo(store, native[target])
    after_delete = _row_states(db, conversation_id)
    tombstoned = {mid for mid, (flag, _version) in after_delete.items() if flag}
    assert tombstoned == removed
    assert {mid for mid, _version in deleted.tombstones} == tombstoned
    assert set(held) == tombstoned

    restore_deleted_subtree(store, deleted)

    restored = _row_states(db, conversation_id)
    for message_id, (flag, version) in before.items():
        assert flag == 0
        # A delete and an undelete each bump the version once; a row the
        # delete did not tombstone is untouched by either.
        bumps = 2 if message_id in tombstoned else 0
        assert restored[message_id] == (0, version + bumps), message_id
    assert _visible(store, session_id) == shown
    reopened, reopened_session, _native = _open_store(db, conversation_id)
    assert _visible(reopened, reopened_session) == shown
