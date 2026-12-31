"""Console message Delete states its real scope on the row and can be undone.

TASK-33628.2 (Console UX review 2026-09-29, finding G1-02). Delete removes
the selected message AND every later message beneath it. Before this task
the first activation only recorded a blocked action that the collapsed
Inspector showed, the receipt said "Deleted message from transcript." in
the singular whatever the count, nothing could bring the rows back, and a
media-free delete raised a spurious recovered-media cleanup warning.

Each case drives the real ``ChatScreen`` and Console store with a temporary
ChaChaNotes file shared by ``ChatPersistenceService`` and the trace maintenance
worker. Assertions read the painted text via ``Screen._compositor.render_strips()``.
"""

from __future__ import annotations

import asyncio
import threading
import time
from typing import Any

import pytest
from textual.widgets import Button

from Tests.UI.app_factory import attach_chachanotes_db
from Tests.UI.test_console_native_chat_flow import _wait_for_selector
from Tests.UI.test_destination_shells import _build_test_app
from Tests.UI.test_product_maturity_gate1_core_loop_screen_adaptation import (
    ConsoleHarness,
)
from tldw_chatbook.Chat.chat_conversation_service import ChatConversationService
from tldw_chatbook.Chat.chat_persistence_service import ChatPersistenceService
from tldw_chatbook.Chat.console_chat_models import ConsoleMessageRole
from tldw_chatbook.Chat.console_chat_store import ConsoleChatStore
from tldw_chatbook.Chat.console_conversation_hydration import (
    console_messages_from_conversation_tree,
)
from tldw_chatbook.Widgets.Console import ConsoleTranscript

# The real ChatScreen/store goes through config-participant admission, which the
# per-test sandbox refuses (RecoveryRequired); keep the collection-time profile.
pytestmark = pytest.mark.bootstrap_profile

_TURNS = 5
_CLEANUP_WARNING = "recovered-media reference cleanup is pending"


def _painted(host: Any) -> str:
    """Return the text actually painted on the active screen."""
    return "\n".join(strip.text for strip in host.screen._compositor.render_strips())


async def _wait_until(pilot: Any, predicate: Any, *, timeout: float = 5.0) -> None:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if predicate():
            await pilot.pause()
            return
        await pilot.pause(0.05)
    assert predicate()


def _deleted_flags(db: Any, conversation_id: str) -> dict[str, int]:
    with db.transaction() as conn:
        rows = conn.execute(
            "SELECT id, deleted FROM messages WHERE conversation_id = ?",
            (conversation_id,),
        ).fetchall()
    return {row["id"]: int(row["deleted"]) for row in rows}


def _tree_nodes(db: Any, conversation_id: str) -> list[Any]:
    tree = ChatConversationService(db).get_conversation_tree(
        conversation_id, depth_cap=10_000, root_limit=10_000
    )
    return console_messages_from_conversation_tree(tree, db=db)


@pytest.mark.asyncio
@pytest.mark.parametrize("choice", ["undo", "escape"])
async def test_console_recovers_an_open_delete_and_settles_the_saved_choice(
    tmp_path, choice
):
    from Tests.Chat.test_console_message_delete_persistence import (
        _CHAIN,
        _open_store,
        _seed,
    )
    from tldw_chatbook.Chat.chat_conversation_scope_service import ChatConversationScopeService
    from tldw_chatbook.Chat.console_delete_receipts import pending_delete_receipt
    from tldw_chatbook.Chat.console_message_delete import delete_subtree_off_loop
    from tldw_chatbook.DB.ChaChaNotes_DB import CharactersRAGDB

    path = tmp_path / "session.sqlite"
    previous_db = CharactersRAGDB(path, "test-client")
    conversation_id = _seed(previous_db, _CHAIN)
    previous_store, _, native = _open_store(previous_db, conversation_id)
    await delete_subtree_off_loop(previous_store, native["c2"])
    previous_db.close_connection()

    app = _build_test_app()
    db = attach_chachanotes_db(app, db_path=path)
    service = ChatConversationService(db)
    app.local_chat_conversation_service = service
    app.chat_conversation_scope_service = ChatConversationScopeService(
        local_service=service, server_service=None,
    )
    host = ConsoleHarness(app)
    async with host.run_test(size=(128, 42)) as pilot:
        await _wait_until(
            pilot, lambda: bool(host.screen.query("#console-delete-receipt"))
        )
        await _wait_until(pilot, lambda: "Delete undo" in _painted(host))
        if choice == "undo":
            host.screen.query_one("#console-delete-receipt-undo", Button).press()
        else:
            await pilot.press("escape")
        await _wait_until(pilot, lambda: pending_delete_receipt(db) is None)
        await _wait_until(
            pilot, lambda: not host.screen.query("#console-delete-receipt")
        )
        flags = _deleted_flags(db, conversation_id)
        assert (flags["c2"], flags["c3"]) == ((0, 0) if choice == "undo" else (1, 1))
        if choice == "undo":
            await _wait_until(
                pilot, lambda: "c3 text" in _painted(host)
            )


async def _open_persisted_conversation(console: Any, db: Any) -> dict[str, Any]:
    """Persist five turns and open them in the mounted Console."""
    conversation_id = ChatConversationService(db).create_conversation(
        id="delete-undo-conversation",
        title="Delete undo",
        scope_type="global",
        state="in-progress",
    )
    persisted: list[str] = []
    parent = None
    for index in range(_TURNS * 2):
        role = "user" if index % 2 == 0 else "assistant"
        parent = db.add_message(
            {
                "id": f"delete-undo-{index}",
                "conversation_id": conversation_id,
                "parent_message_id": parent,
                "sender": role,
                "role": role,
                "content": f"Turn {index // 2 + 1} {role} text",
                "timestamp": f"2026-09-30T00:00:{index:02d}.000000+00:00",
            }
        )
        persisted.append(parent)
    assert db.set_conversation_active_cursor(
        conversation_id, active_leaf_message_id=persisted[-1], before_message_id=None
    )
    store = console._ensure_console_chat_store()
    assert isinstance(store.persistence, ChatPersistenceService)
    assert store.persistence.db is db
    session = store.restore_persisted_session(
        title="Delete undo",
        workspace_id=None,
        persisted_conversation_id=conversation_id,
        all_nodes=_tree_nodes(db, conversation_id),
        active_leaf_persisted_id=persisted[-1],
    )
    await console._sync_native_console_chat_ui()
    native = {
        message.persisted_message_id: message.id
        for message in store.messages_for_session(session.id)
    }
    return {
        "conversation_id": conversation_id,
        "persisted": persisted,
        "native": [native[message_id] for message_id in persisted],
        "session_id": session.id,
        "store": store,
    }


async def _wait_for_restored_transcript(
    console: Any, pilot: Any, host: Any, root_id: str
) -> ConsoleTranscript:
    """Wait for Undo to close its receipt and select the restored subtree.

    SQLite and the store can both finish before the transcript accepts the
    restored rows. Selecting another reply sooner can lose that selection.
    """
    transcript = console.query_one("#console-native-transcript", ConsoleTranscript)
    await _wait_until(
        pilot,
        lambda: host.screen is console and transcript.selected_message_id == root_id,
    )
    return transcript


async def _arm_delete_from_more(console: Any, pilot: Any, message_id: str) -> None:
    """Select one row, then choose More… › Delete through the real menu."""
    transcript = console.query_one("#console-native-transcript", ConsoleTranscript)
    # A coalesced Console sync can return before the restored transcript
    # arrives. Selecting an absent message is a no-op.
    await _wait_until(pilot, lambda: transcript.display_message(message_id) is not None)
    transcript.select_message(message_id)
    await console._sync_native_console_chat_ui()
    opener = f"#console-message-action-more-{message_id}"
    await _wait_for_selector(console, pilot, opener)
    console.query_one(opener, Button).press()
    await _wait_for_selector(console, pilot, "#console-message-more-delete")
    console.query_one("#console-message-more-delete", Button).press()
    await pilot.pause()
    await console._sync_native_console_chat_ui()
    await pilot.pause()


@pytest.mark.asyncio
@pytest.mark.parametrize("size", [(80, 24), (235, 52)])
async def test_delete_confirms_scope_on_row_then_undo_restores_exact_subtree(
    size, tmp_path
):
    """AC#1/#3/#4/#6: scoped in-row confirmation, counted receipt, exact Undo."""
    app = _build_test_app()
    db = attach_chachanotes_db(app, db_path=tmp_path / "delete-undo.sqlite")
    notices: list[tuple[str, dict[str, Any]]] = []
    app.notify = lambda message, **kwargs: notices.append((str(message), kwargs))
    host = ConsoleHarness(app)

    async with host.run_test(size=size) as pilot:
        console = host.screen_stack[-1]
        await _wait_for_selector(console, pilot, "#console-native-transcript")
        seeded = await _open_persisted_conversation(console, db)
        store = seeded["store"]
        session_id = seeded["session_id"]
        conversation_id = seeded["conversation_id"]
        original_ids = [m.id for m in store.messages_for_session(session_id)]
        assert original_ids == seeded["native"]
        target = seeded["native"][2]  # Turn 2's user prompt: 8 messages from here.

        await _arm_delete_from_more(console, pilot, target)

        confirm = f"#console-message-action-delete-confirm-{target}"
        cancel = f"#console-message-action-delete-cancel-{target}"
        await _wait_for_selector(console, pilot, confirm)
        await _wait_until(
            pilot,
            lambda: "Delete this message and 7 later messages?" in _painted(host),
        )
        painted = _painted(host)
        # The scope and both controls are painted on the selected row itself;
        # the Inspector is collapsed and was never opened.
        assert "Delete 8 messages" in painted
        assert "Cancel" in painted
        for selector in (confirm, cancel):
            button = console.query_one(selector, Button)
            assert button.region.area > 0
            assert host.screen.region.contains_region(button.region)
        assert [m.id for m in store.messages_for_session(session_id)] == original_ids
        assert set(_deleted_flags(db, conversation_id).values()) == {0}

        console.query_one(confirm, Button).press()
        await _wait_until(
            pilot, lambda: bool(host.screen.query("#console-delete-receipt"))
        )
        receipt_text = _painted(host)
        assert "Deleted 8 messages" in receipt_text
        assert "Deleted message from transcript." not in receipt_text
        flags = _deleted_flags(db, conversation_id)
        assert [flags[pid] for pid in seeded["persisted"]] == [0, 0] + [1] * 8
        assert [m.id for m in store.messages_for_session(session_id)] == (
            original_ids[:2]
        )

        host.screen.query_one("#console-delete-receipt-undo", Button).press()
        await _wait_until(
            pilot,
            lambda: set(_deleted_flags(db, conversation_id).values()) == {0},
        )
        await _wait_until(
            pilot,
            lambda: (
                [m.id for m in store.messages_for_session(session_id)] == original_ids
            ),
        )
        assert db.get_conversation_active_cursor(conversation_id) == (
            seeded["persisted"][-1],
            None,
        )
        transcript = await _wait_for_restored_transcript(console, pilot, host, target)
        assert [m.id for m in transcript._messages if m.id in original_ids] == (
            original_ids
        )

    assert not any(_CLEANUP_WARNING in message for message, _ in notices), notices

    # Reopen the conversation from storage in a fresh store: the restored
    # rows and the previous active branch are durable, not just in memory.
    reopened = ConsoleChatStore(persistence=ChatPersistenceService(db))
    session = reopened.restore_persisted_session(
        title="Delete undo",
        workspace_id=None,
        persisted_conversation_id=conversation_id,
        all_nodes=_tree_nodes(db, conversation_id),
        active_leaf_persisted_id=db.get_conversation_active_cursor(conversation_id)[0],
    )
    assert [
        m.persisted_message_id for m in reopened.messages_for_session(session.id)
    ] == seeded["persisted"]


@pytest.mark.asyncio
async def test_cancel_or_moving_selection_clears_pending_delete(tmp_path):
    """AC#2: Cancel, or selecting another message, removes nothing."""
    app = _build_test_app()
    db = attach_chachanotes_db(app, db_path=tmp_path / "delete-undo.sqlite")
    host = ConsoleHarness(app)

    async with host.run_test(size=(160, 48)) as pilot:
        console = host.screen_stack[-1]
        await _wait_for_selector(console, pilot, "#console-native-transcript")
        seeded = await _open_persisted_conversation(console, db)
        store = seeded["store"]
        session_id = seeded["session_id"]
        original_ids = [m.id for m in store.messages_for_session(session_id)]
        target, other = seeded["native"][4], seeded["native"][1]
        confirm = f"#console-message-action-delete-confirm-{target}"

        await _arm_delete_from_more(console, pilot, target)
        await _wait_for_selector(console, pilot, confirm)
        assert "Delete this message and 5 later messages?" in _painted(host)

        console.query_one(
            f"#console-message-action-delete-cancel-{target}", Button
        ).press()
        await _wait_until(pilot, lambda: not console.query(confirm))
        await _wait_for_selector(
            console, pilot, f"#console-message-action-more-{target}"
        )
        assert "later messages?" not in _painted(host)
        assert console._pending_console_delete_message_id is None

        # Moving the selection away -- through the transcript's own selection
        # path, with no extra screen sync -- clears it; coming back shows the
        # ordinary row, not a stale confirmation (caught live at 80x24).
        await _arm_delete_from_more(console, pilot, target)
        await _wait_for_selector(console, pilot, confirm)
        transcript = console.query_one("#console-native-transcript", ConsoleTranscript)
        transcript.select_message(other)
        await _wait_until(pilot, lambda: not console.query(confirm))
        assert console._pending_console_delete_message_id is None
        transcript.select_message(target)
        await _wait_for_selector(
            console, pilot, f"#console-message-action-more-{target}"
        )
        assert not console.query(confirm)
        assert "later messages?" not in _painted(host)

        # Esc on the focused confirmation clears the selection, and with it
        # the pending delete.
        await _arm_delete_from_more(console, pilot, target)
        await _wait_for_selector(console, pilot, confirm)
        cancel = f"#console-message-action-delete-cancel-{target}"
        await _wait_until(pilot, lambda: console.query_one(cancel, Button).has_focus)
        await pilot.press("escape")
        await _wait_until(pilot, lambda: not console.query(confirm))
        transcript.select_message(target)
        await _wait_for_selector(
            console, pilot, f"#console-message-action-more-{target}"
        )
        assert not console.query(confirm)
        assert console._pending_console_delete_message_id is None

        assert [m.id for m in store.messages_for_session(session_id)] == original_ids
        assert set(_deleted_flags(db, seeded["conversation_id"]).values()) == {0}


async def _open_rows(
    console: Any, db: Any, rows: list[tuple[str, str, str | None]], leaf: str
) -> dict[str, Any]:
    """Persist ``(id, role, parent)`` rows as one tree and open it."""
    conversation_id = ChatConversationService(db).create_conversation(
        id=f"delete-undo-{leaf}",
        title="Delete undo",
        scope_type="global",
        state="in-progress",
    )
    for index, (message_id, role, parent) in enumerate(rows):
        db.add_message(
            {
                "id": message_id,
                "conversation_id": conversation_id,
                "parent_message_id": parent,
                "sender": role,
                "role": role,
                "content": f"{message_id} text",
                "timestamp": f"2026-09-30T00:00:{index:02d}.000000+00:00",
            }
        )
    assert db.set_conversation_active_cursor(
        conversation_id, active_leaf_message_id=leaf, before_message_id=None
    )
    store = console._ensure_console_chat_store()
    session = store.restore_persisted_session(
        title="Delete undo",
        workspace_id=None,
        persisted_conversation_id=conversation_id,
        all_nodes=_tree_nodes(db, conversation_id),
        active_leaf_persisted_id=leaf,
    )
    await console._sync_native_console_chat_ui()
    native = {
        node.persisted_message_id: node.id
        for node in store._nodes_by_session[session.id].values()
    }
    return {
        "conversation_id": conversation_id,
        "native": native,
        "session_id": session.id,
        "store": store,
    }


def _tree_shape(store: Any, session_id: str) -> dict[str, Any]:
    """Return the store's tree registration for one session."""
    return {
        "children": {
            parent: list(children)
            for parent, children in store._children_by_parent[session_id].items()
        },
        "parents": {
            node_id: store._native_parent_by_message.get(node_id)
            for node_id in store._nodes_by_session[session_id]
        },
        "leaf": store._active_leaf_by_session.get(session_id),
        "path": list(store.active_path_message_ids(session_id)),
    }


async def _confirm_delete(console: Any, pilot: Any, host: Any, message_id: str) -> None:
    await _arm_delete_from_more(console, pilot, message_id)
    confirm = f"#console-message-action-delete-confirm-{message_id}"
    await _wait_for_selector(console, pilot, confirm)
    console.query_one(confirm, Button).press()
    await _wait_until(pilot, lambda: bool(host.screen.query("#console-delete-receipt")))


@pytest.mark.asyncio
async def test_confirm_rearms_when_the_subtree_changed_while_pending(tmp_path):
    """Confirm deletes only the scope the user saw; a changed subtree re-asks."""
    app = _build_test_app()
    db = attach_chachanotes_db(app, db_path=tmp_path / "delete-undo.sqlite")
    notices: list[str] = []
    app.notify = lambda message, **kwargs: notices.append(str(message))
    host = ConsoleHarness(app)

    async with host.run_test(size=(160, 48)) as pilot:
        console = host.screen_stack[-1]
        await _wait_for_selector(console, pilot, "#console-native-transcript")
        rows = [
            (f"m{i}", "user" if i % 2 == 0 else "assistant", f"m{i - 1}" if i else None)
            for i in range(6)
        ]
        seeded = await _open_rows(console, db, rows, "m5")
        native, store = seeded["native"], seeded["store"]
        confirm = f"#console-message-action-delete-confirm-{native['m2']}"

        await _arm_delete_from_more(console, pilot, native["m2"])
        await _wait_for_selector(console, pilot, confirm)
        assert "Delete 4 messages" in str(console.query_one(confirm, Button).label)

        # Something else removes the last turn while the confirmation shows.
        store.delete_message(native["m4"])
        console.query_one(confirm, Button).press()
        await pilot.pause(0.3)

        flags = _deleted_flags(db, seeded["conversation_id"])
        assert (flags["m2"], flags["m3"]) == (0, 0), flags
        assert not host.screen.query("#console-delete-receipt")
        await _wait_until(
            pilot,
            lambda: (
                bool(console.query(confirm))
                and "Delete 2 messages" in str(console.query_one(confirm, Button).label)
            ),
        )
        assert any("changed" in notice for notice in notices), notices


@pytest.mark.asyncio
async def test_branched_undo_restores_sibling_order_and_selection(tmp_path):
    """AC#3 on a branched tree: off-branch copy, exact position, reselection."""
    app = _build_test_app()
    db = attach_chachanotes_db(app, db_path=tmp_path / "delete-undo.sqlite")
    host = ConsoleHarness(app)

    async with host.run_test(size=(160, 48)) as pilot:
        console = host.screen_stack[-1]
        await _wait_for_selector(console, pilot, "#console-native-transcript")
        rows = [
            ("u1", "user", None),
            ("a1", "assistant", "u1"),
            # The active branch is the FIRST sibling: a naive re-append on
            # Undo would move it to the end.
            ("u2a", "user", "a1"),
            ("a2a", "assistant", "u2a"),
            ("u2b", "user", "a1"),
            ("a2b", "assistant", "u2b"),
        ]
        seeded = await _open_rows(console, db, rows, "a2a")
        native, store, session_id = (
            seeded["native"],
            seeded["store"],
            seeded["session_id"],
        )
        before = _tree_shape(store, session_id)
        assert before["children"][native["a1"]] == [native["u2a"], native["u2b"]]

        # Deleting a1 would also take the off-path branch u2b/a2b.
        await _arm_delete_from_more(console, pilot, native["a1"])
        await _wait_for_selector(
            console, pilot, f"#console-message-action-delete-confirm-{native['a1']}"
        )
        await _wait_until(
            pilot,
            lambda: (
                "Delete this message and 4 later messages (2 on other branches)?"
                in _painted(host)
            ),
        )
        console.query_one(
            f"#console-message-action-delete-cancel-{native['a1']}", Button
        ).press()
        await pilot.pause()

        await _confirm_delete(console, pilot, host, native["u2a"])
        assert _tree_shape(store, session_id) != before
        host.screen.query_one("#console-delete-receipt-undo", Button).press()
        await _wait_until(
            pilot,
            lambda: set(_deleted_flags(db, seeded["conversation_id"]).values()) == {0},
        )
        await _wait_for_restored_transcript(console, pilot, host, native["u2a"])
        assert _tree_shape(store, session_id) == before


@pytest.mark.asyncio
async def test_done_keeps_the_delete_without_a_cleanup_warning(tmp_path):
    """AC#4 on the path that releases references: Undo focused, Esc is Done."""
    app = _build_test_app()
    db = attach_chachanotes_db(app, db_path=tmp_path / "delete-undo.sqlite")
    notices: list[str] = []
    app.notify = lambda message, **kwargs: notices.append(str(message))
    host = ConsoleHarness(app)

    async with host.run_test(size=(160, 48)) as pilot:
        console = host.screen_stack[-1]
        await _wait_for_selector(console, pilot, "#console-native-transcript")
        rows = [
            ("u1", "user", None),
            ("a1", "assistant", "u1"),
            ("u2", "user", "a1"),
            ("a2", "assistant", "u2"),
        ]
        seeded = await _open_rows(console, db, rows, "a2")

        await _confirm_delete(console, pilot, host, seeded["native"]["u2"])
        undo = host.screen.query_one("#console-delete-receipt-undo", Button)
        await _wait_until(pilot, lambda: undo.has_focus)
        await pilot.press("escape")
        await _wait_until(
            pilot, lambda: not host.screen.query("#console-delete-receipt")
        )
        await pilot.pause(0.3)

        assert _deleted_flags(db, seeded["conversation_id"]) == {
            "u1": 0,
            "a1": 0,
            "u2": 1,
            "a2": 1,
        }
    assert not any(_CLEANUP_WARNING in notice for notice in notices), notices


@pytest.mark.asyncio
async def test_a_transient_undo_failure_keeps_undo_on_offer(monkeypatch, tmp_path):
    """A busy database is not "these messages changed": Undo can be retried."""
    import sqlite3

    app = _build_test_app()
    db = attach_chachanotes_db(app, db_path=tmp_path / "delete-undo.sqlite")
    notices: list[str] = []
    app.notify = lambda message, **kwargs: notices.append(str(message))
    host = ConsoleHarness(app)

    async with host.run_test(size=(160, 48)) as pilot:
        console = host.screen_stack[-1]
        await _wait_for_selector(console, pilot, "#console-native-transcript")
        rows = [
            ("u1", "user", None),
            ("a1", "assistant", "u1"),
            ("u2", "user", "a1"),
            ("a2", "assistant", "u2"),
        ]
        seeded = await _open_rows(console, db, rows, "a2")
        conversation_id = seeded["conversation_id"]
        await _confirm_delete(console, pilot, host, seeded["native"]["u2"])

        real_restore = db.restore_message_subtree
        attempts: list[int] = []

        def locked_once(tombstones):
            attempts.append(1)
            if len(attempts) == 1:
                raise sqlite3.OperationalError("database is locked")
            return real_restore(tombstones)

        monkeypatch.setattr(db, "restore_message_subtree", locked_once)
        host.screen.query_one("#console-delete-receipt-undo", Button).press()
        await _wait_until(pilot, lambda: any("still deleted" in n for n in notices))
        assert not any("changed after they were deleted" in n for n in notices)
        assert _deleted_flags(db, conversation_id)["u2"] == 1
        await _wait_until(
            pilot, lambda: bool(host.screen.query("#console-delete-receipt"))
        )

        host.screen.query_one("#console-delete-receipt-undo", Button).press()
        await _wait_until(
            pilot, lambda: set(_deleted_flags(db, conversation_id).values()) == {0}
        )
        assert len(attempts) == 2


@pytest.mark.asyncio
async def test_undo_keeps_original_attempt_previews(tmp_path):
    """Undo brings back each reply's "View original attempt" (PR #2941 review).

    Delete used to clear the session's original-attempt cache and the
    replies' availability flags BEFORE deleting, and Undo restored neither:
    a restored reply lost its preview, and so did replies outside the
    deleted subtree. The cache is in-memory only, so nothing could rebuild it.
    """
    from tldw_chatbook.Chat.console_chat_models import (
        ConsoleCitationNoticeCode,
        ConsoleCitationPhase,
        ConsoleCitationPresentation,
    )

    app = _build_test_app()
    db = attach_chachanotes_db(app, db_path=tmp_path / "delete-undo.sqlite")
    host = ConsoleHarness(app)

    async with host.run_test(size=(160, 48)) as pilot:
        console = host.screen_stack[-1]
        await _wait_for_selector(console, pilot, "#console-native-transcript")
        rows = [
            ("u1", "user", None),
            ("a1", "assistant", "u1"),
            ("u2", "user", "a1"),
            ("a2", "assistant", "u2"),
        ]
        seeded = await _open_rows(console, db, rows, "a2")
        native, store = seeded["native"], seeded["store"]
        controller = console._ensure_console_chat_controller()
        # a2 is inside the deleted subtree; a1 is outside it.
        for reply in ("a1", "a2"):
            store.set_citation_presentation(
                native[reply],
                ConsoleCitationPresentation(
                    phase=ConsoleCitationPhase.SELECTED,
                    notice_code=ConsoleCitationNoticeCode.REPAIRED,
                ),
            )
            controller._remember_original_attempt(native[reply], f"{reply} original")
        await console._sync_native_console_chat_ui()

        await _confirm_delete(console, pilot, host, native["u2"])
        host.screen.query_one("#console-delete-receipt-undo", Button).press()
        await _wait_until(
            pilot,
            lambda: set(_deleted_flags(db, seeded["conversation_id"]).values()) == {0},
        )
        transcript = await _wait_for_restored_transcript(
            console, pilot, host, native["u2"]
        )

        for reply in ("a1", "a2"):
            node = store.get_message(native[reply])
            assert node.citation_presentation.original_attempt_available, reply
            assert (
                controller.original_attempt_for_message(native[reply])
                == f"{reply} original"
            )
        # And the restored reply offers it again where the user looks for it.
        transcript.select_message(native["a2"])
        await console._sync_native_console_chat_ui()
        opener = f"#console-message-action-more-{native['a2']}"
        await _wait_for_selector(console, pilot, opener)
        console.query_one(opener, Button).press()
        await _wait_for_selector(
            console, pilot, "#console-message-more-view-original-attempt"
        )
        # The menu posts its focus change after mounting. Escape is handled
        # by the focused widget, which can still be the composer at mount.
        menu = console.query_one("#console-message-more-menu")
        await _wait_until(pilot, lambda: menu.has_focus_within)
        await pilot.press("escape")
        await _wait_until(
            pilot, lambda: not console.query("#console-message-more-view-original-attempt")
        )

        # Done makes the delete final: the deleted reply's preview goes with it.
        await _confirm_delete(console, pilot, host, native["u2"])
        host.screen.query_one("#console-delete-receipt-done", Button).press()
        await _wait_until(
            pilot, lambda: not host.screen.query("#console-delete-receipt")
        )
        await _wait_until(pilot, lambda: native["a2"] not in controller._original_attempts)


@pytest.mark.asyncio
async def test_a_temporary_chat_being_saved_refuses_delete_and_keeps_a_swipe(tmp_path):
    """TASK-76327: the save has read the rows, so a delete would miss it."""
    app = _build_test_app()
    db = attach_chachanotes_db(app, db_path=tmp_path / "delete-undo.sqlite")
    notices: list[str] = []
    app.notify = lambda message, **kwargs: notices.append(str(message))
    host = ConsoleHarness(app)

    async with host.run_test(size=(160, 48)) as pilot:
        console = host.screen_stack[-1]
        await _wait_for_selector(console, pilot, "#console-native-transcript")
        store = console._ensure_console_chat_store()
        session = store.create_session(title="t", ephemeral=True)
        store.append_message(session.id, role=ConsoleMessageRole.USER, content="q")
        first = store.append_message(
            session.id, role=ConsoleMessageRole.ASSISTANT, content="first"
        )
        second = store.create_sibling(
            first.id, role=ConsoleMessageRole.ASSISTANT, content="second"
        )
        await console._sync_native_console_chat_ui()
        await _arm_delete_from_more(console, pilot, second.id)
        confirm = f"#console-message-action-delete-confirm-{second.id}"
        await _wait_for_selector(console, pilot, confirm)

        write = store.persistence.promote_console_conversation_bundle
        reading_done, go_on = threading.Event(), threading.Event()

        def writing(**kwargs):
            reading_done.set()
            assert go_on.wait(30)
            return write(**kwargs)

        store.persistence.promote_console_conversation_bundle = writing
        save = asyncio.create_task(
            asyncio.to_thread(store.promote_ephemeral_session, session.id)
        )
        try:
            await _wait_until(pilot, reading_done.is_set)
            console.query_one(confirm, Button).press()
            await _wait_until(pilot, lambda: notices)
            assert notices == ["This chat is being saved. Try again in a moment."]
            await _wait_until(
                pilot, lambda: not host.screen.query("#console-delete-receipt")
            )
            assert store.get_message(second.id).content == "second"
            swipe = f"#console-message-action-variant-previous-{second.id}"
            await _wait_for_selector(console, pilot, swipe)
            console.query_one(swipe, Button).press()
            await _wait_until(
                pilot, lambda: store.active_leaf(session.id) == first.id
            )
        finally:
            go_on.set()
            conversation_id = await save

        assert set(_deleted_flags(db, conversation_id).values()) == {0}
        assert db.get_conversation_active_cursor(conversation_id) == (
            store.get_message(first.id).persisted_message_id,
            None,
        )
