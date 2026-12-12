"""Console Delete states the rows it removes, hidden ones included (TASK-33628.3).

The scoped confirmation ("Delete this message and N later messages?",
"Delete N messages"), the receipt ("Deleted N messages") and the Undo notice
("Restored N messages") counted the Console's in-memory tree. The database
delete tombstones every live row beneath the selected one, and a saved
``role='tool'`` row or an empty row is never a Console node, so on a chat
holding either the copy understated what was removed.

Every case drives the real ``ChatScreen`` with the real Console store bound to
a real ``ChatPersistenceService`` over a ChaChaNotes database -- in memory,
except where the read must really leave the event loop -- and reads what was
PAINTED.
"""

from __future__ import annotations

import asyncio
import sqlite3
import threading
import time
from typing import Any

import pytest
from textual.widgets import Button

from Tests.UI.app_factory import attach_chachanotes_db
from Tests.UI.test_console_message_delete_off_loop import _Gate, _until
from Tests.UI.test_console_message_delete_undo import (
    _painted,
    _tree_nodes,
    _wait_until,
)
from Tests.UI.test_console_native_chat_flow import _wait_for_selector
from Tests.UI.test_destination_shells import _build_test_app
from Tests.UI.test_product_maturity_gate1_core_loop_screen_adaptation import (
    ConsoleHarness,
)
from tldw_chatbook.Chat.chat_conversation_service import ChatConversationService
from tldw_chatbook.Chat.console_chat_models import ConsoleMessageRole
from tldw_chatbook.DB.ChaChaNotes_DB import CharactersRAGDB
from tldw_chatbook.UI.Console_Modules.message_delete import (
    handle_console_delete_action,
)
from tldw_chatbook.Widgets.Console import ConsoleTranscript

# The real ChatScreen/store goes through config-participant admission, which the
# per-test sandbox refuses (RecoveryRequired); keep the collection-time profile.
pytestmark = pytest.mark.bootstrap_profile

#: ``(id, role, parent, content)``: a tool result saved beside the next prompt,
#: and an empty reply row (a failed attempt) beside the real reply. Neither is
#: ever a Console node, and the database delete takes both.
_ROWS = [
    ("u1", "user", None, "u1 text"),
    ("a1", "assistant", "u1", "a1 text"),
    ("t1", "tool", "a1", "t1 tool result"),
    ("u2", "user", "a1", "u2 text"),
    ("x1", "assistant", "u2", ""),
    ("a2", "assistant", "u2", "a2 text"),
]


async def _arm_delete(console: Any, pilot: Any, message_id: str) -> None:
    """Select one row, then choose More… › Delete through the real menu.

    ``select_message`` does nothing until the transcript holds the row, and
    the opened chat reaches the transcript on a later refresh. The shared
    ``_arm_delete_from_more`` selects at once and so failed 5 of 10 runs of
    ``test_branched_undo_restores_sibling_order_and_selection`` on dev under
    load; in every failed run here the row was not yet held at select time.
    So wait for the row first.
    """
    transcript = console.query_one("#console-native-transcript", ConsoleTranscript)
    await _wait_until(
        pilot,
        lambda: transcript._message_by_id(message_id) is not None,
        timeout=15.0,
    )
    transcript.select_message(message_id)
    await console._sync_native_console_chat_ui()
    opener = f"#console-message-action-more-{message_id}"
    await _wait_for_selector(console, pilot, opener, timeout=15.0)
    console.query_one(opener, Button).press()
    await _wait_for_selector(
        console, pilot, "#console-message-more-delete", timeout=15.0
    )
    console.query_one("#console-message-more-delete", Button).press()
    await pilot.pause()
    await console._sync_native_console_chat_ui()
    await pilot.pause()


def _row_states(db: Any, conversation_id: str) -> dict[str, tuple[int, int]]:
    """Return every row's ``(deleted, version)``, deleted rows included."""
    with db.transaction() as conn:
        rows = conn.execute(
            "SELECT id, deleted, version FROM messages WHERE conversation_id = ?",
            (conversation_id,),
        ).fetchall()
    return {row["id"]: (int(row["deleted"]), int(row["version"])) for row in rows}


async def _open(console: Any, db: Any) -> tuple[str, dict[str, str]]:
    conversation_id = ChatConversationService(db).create_conversation(
        id="delete-counts-rows",
        title="Delete counts rows",
        scope_type="global",
        state="in-progress",
    )
    for index, (message_id, role, parent, content) in enumerate(_ROWS):
        db.add_message(
            {
                "id": message_id,
                "conversation_id": conversation_id,
                "parent_message_id": parent,
                "sender": role,
                "role": role,
                "content": content or "placeholder",
                "timestamp": f"2026-12-11T00:00:{index:02d}.000000+00:00",
            }
        )
        if not content:
            # add_message now refuses an empty row; older builds saved them.
            db.update_message(message_id, {"content": ""}, 1, preserve_descendants=True)
    assert db.set_conversation_active_cursor(
        conversation_id, active_leaf_message_id="a2", before_message_id=None
    )
    store = console._ensure_console_chat_store()
    session = store.restore_persisted_session(
        title="Delete counts rows",
        workspace_id=None,
        persisted_conversation_id=conversation_id,
        all_nodes=_tree_nodes(db, conversation_id),
        active_leaf_persisted_id="a2",
    )
    await console._sync_native_console_chat_ui()
    native = {
        node.persisted_message_id: node.id
        for node in store._nodes_by_session[session.id].values()
    }
    # Preconditions: the transcript shows four rows; the tool row and the
    # empty row are saved but never Console nodes.
    assert [m.persisted_message_id for m in store.messages_for_session(session.id)] == [
        "u1",
        "a1",
        "u2",
        "a2",
    ]
    assert not {"t1", "x1"} & set(native)
    return conversation_id, native


@pytest.mark.asyncio
async def test_delete_confirmation_receipt_and_undo_count_every_removed_row():
    """AC#1 and AC#2 on a chat with a tool row and an empty row."""
    app = _build_test_app()
    db = attach_chachanotes_db(app)
    notices: list[str] = []
    app.notify = lambda message, **kwargs: notices.append(str(message))
    host = ConsoleHarness(app)

    async with host.run_test(size=(160, 48)) as pilot:
        console = host.screen_stack[-1]
        await _wait_for_selector(console, pilot, "#console-native-transcript")
        conversation_id, native = await _open(console, db)
        before = _row_states(db, conversation_id)
        target = native["a1"]

        # The confirmation counts the rows the delete will remove: a1, the
        # tool row, u2, the empty row and a2.
        await _arm_delete(console, pilot, target)
        confirm = f"#console-message-action-delete-confirm-{target}"
        await _wait_for_selector(console, pilot, confirm)
        assert str(console.query_one(confirm, Button).label) == "Delete 5 messages"
        # Two of them are never on screen, and the question says so (owner
        # decision 2026-12-11).
        await _wait_until(
            pilot,
            lambda: (
                "Delete this message and 4 later messages (2 not shown)?"
                in _painted(host)
            ),
        )
        assert _row_states(db, conversation_id) == before

        console.query_one(confirm, Button).press()
        await _wait_until(
            pilot, lambda: bool(host.screen.query("#console-delete-receipt-undo"))
        )
        # ... and the receipt counts the rows it did remove.
        assert "Deleted 5 messages" in _painted(host)
        assert console._last_console_action.visible_copy == (
            "Deleted 5 messages from transcript."
        )
        after_delete = _row_states(db, conversation_id)
        tombstoned = {mid for mid, (flag, _version) in after_delete.items() if flag}
        assert tombstoned == {"a1", "t1", "u2", "x1", "a2"}

        host.screen.query_one("#console-delete-receipt-undo", Button).press()
        await _wait_until(
            pilot, lambda: not host.screen.query("#console-delete-receipt-box")
        )
        # Undo restored exactly the tombstoned rows: each was deleted and
        # undeleted (two version bumps); no other row was touched.
        restored = _row_states(db, conversation_id)
        assert restored == {
            mid: (0, version + (2 if mid in tombstoned else 0))
            for mid, (_flag, version) in before.items()
        }
        assert any("Restored 5 messages" in notice for notice in notices), notices


_SCOPE_READ_FAILED = "Delete couldn't check what it would remove"


@pytest.mark.asyncio
async def test_a_hidden_row_added_after_arming_makes_confirm_ask_again():
    """AC#1: confirm removes only the count the user saw, hidden rows included.

    The new tool row is written straight to the database, so the Console's
    tree does not change: only the rows the delete would tombstone do.
    """
    app = _build_test_app()
    db = attach_chachanotes_db(app)
    notices: list[str] = []
    app.notify = lambda message, **kwargs: notices.append(str(message))
    host = ConsoleHarness(app)

    async with host.run_test(size=(160, 48)) as pilot:
        console = host.screen_stack[-1]
        await _wait_for_selector(console, pilot, "#console-native-transcript")
        conversation_id, native = await _open(console, db)
        target = native["a1"]
        confirm = f"#console-message-action-delete-confirm-{target}"
        await _arm_delete(console, pilot, target)
        await _wait_for_selector(console, pilot, confirm)
        assert str(console.query_one(confirm, Button).label) == "Delete 5 messages"

        db.add_message(
            {
                "id": "t2",
                "conversation_id": conversation_id,
                "parent_message_id": "u2",
                "sender": "tool",
                "role": "tool",
                "content": "t2 tool result",
            }
        )
        console.query_one(confirm, Button).press()
        await _wait_until(pilot, lambda: any("changed" in n for n in notices))
        assert not set(f for f, _v in _row_states(db, conversation_id).values()) - {0}
        assert not host.screen.query("#console-delete-receipt")
        await _wait_until(
            pilot,
            lambda: (
                bool(console.query(confirm))
                and str(console.query_one(confirm, Button).label) == "Delete 6 messages"
            ),
        )

        console.query_one(confirm, Button).press()
        await _wait_until(
            pilot, lambda: bool(host.screen.query("#console-delete-receipt-undo"))
        )
        assert "Deleted 6 messages" in _painted(host)
        tombstoned = {
            mid for mid, (flag, _v) in _row_states(db, conversation_id).items() if flag
        }
        assert tombstoned == {"a1", "t1", "u2", "x1", "a2", "t2"}


@pytest.mark.asyncio
async def test_a_failed_scope_read_arms_nothing_and_deletes_nothing(monkeypatch):
    """A count Delete cannot read is never shown, and never acted on."""
    app = _build_test_app()
    db = attach_chachanotes_db(app)
    notices: list[str] = []
    app.notify = lambda message, **kwargs: notices.append(str(message))
    host = ConsoleHarness(app)

    def locked(*_args: Any, **_kwargs: Any) -> list[str]:
        raise sqlite3.OperationalError("database is locked")

    async with host.run_test(size=(160, 48)) as pilot:
        console = host.screen_stack[-1]
        await _wait_for_selector(console, pilot, "#console-native-transcript")
        conversation_id, native = await _open(console, db)
        before = _row_states(db, conversation_id)
        target = native["a1"]
        confirm = f"#console-message-action-delete-confirm-{target}"
        real_read = db.get_message_subtree_ids

        # Arming: no confirmation, and the user is told why.
        monkeypatch.setattr(db, "get_message_subtree_ids", locked)
        await _arm_delete(console, pilot, target)
        await _wait_until(pilot, lambda: any(_SCOPE_READ_FAILED in n for n in notices))
        assert not console.query(confirm)
        assert console._pending_console_delete_message_id is None

        # Confirming: nothing is deleted, and the confirmation stays.
        monkeypatch.setattr(db, "get_message_subtree_ids", real_read)
        await _arm_delete(console, pilot, target)
        await _wait_for_selector(console, pilot, confirm)
        notices.clear()
        monkeypatch.setattr(db, "get_message_subtree_ids", locked)
        console.query_one(confirm, Button).press()
        await _wait_until(pilot, lambda: any(_SCOPE_READ_FAILED in n for n in notices))
        await pilot.pause(0.2)
        assert not host.screen.query("#console-delete-receipt")
        assert console._pending_console_delete_message_id == target
        assert _row_states(db, conversation_id) == before


@pytest.mark.asyncio
async def test_the_scope_is_read_off_the_loop_and_a_moved_selection_wins(tmp_path):
    """The read leaves the event loop; what happens meanwhile is not undone.

    On a file database the arm reads its rows on another thread. A confirm
    whose read is still running when the user selects another message (the
    next sync drops the confirmation) must not delete anything when the read
    comes back.
    """
    db = CharactersRAGDB(tmp_path / "delete-counts.db", "delete-counts")
    app = _build_test_app()
    app.chachanotes_db = db
    app.notify = lambda *args, **kwargs: None
    host = ConsoleHarness(app)

    async with host.run_test(size=(160, 48)) as pilot:
        loop_thread = threading.get_ident()
        console = host.screen_stack[-1]
        await _wait_for_selector(console, pilot, "#console-native-transcript")
        conversation_id, native = await _open(console, db)
        before = _row_states(db, conversation_id)
        target = native["a1"]
        confirm = f"#console-message-action-delete-confirm-{target}"
        transcript = console.query_one("#console-native-transcript", ConsoleTranscript)
        await _wait_until(pilot, lambda: transcript._message_by_id(target) is not None)
        transcript.select_message(target)
        await _wait_until(pilot, lambda: transcript.selected_message_id == target)
        controller = console._message

        # Arm: the rows are read off the loop, and nothing is armed until then.
        arm_gate = _Gate(db, "get_message_subtree_ids", loop_thread)
        arming = asyncio.create_task(
            handle_console_delete_action(controller, "delete", target)
        )
        await _until(arm_gate.entered.is_set, "the arm's row read to start")
        assert arm_gate.thread != loop_thread
        assert console._pending_console_delete_message_id is None
        arm_gate.release.set()
        assert await arming is True
        await _wait_for_selector(console, pilot, confirm, timeout=15.0)
        assert str(console.query_one(confirm, Button).label) == "Delete 5 messages"

        # Confirm, then move away while its read is held.
        confirm_gate = _Gate(db, "get_message_subtree_ids", loop_thread)
        confirming = asyncio.create_task(
            handle_console_delete_action(controller, "delete-confirm", target)
        )
        try:
            await _until(confirm_gate.entered.is_set, "the confirm's row read to start")
            transcript.select_message(native["u1"])
            # A sync already in flight can absorb the first one; the move is
            # what this waits for, not a sync count.
            deadline = time.monotonic() + 15.0
            while console._pending_console_delete_message_id is not None:
                assert time.monotonic() < deadline, "the move never dropped it"
                await console._sync_native_console_chat_ui()
                await pilot.pause(0.05)
            assert confirm_gate.thread != loop_thread
            assert not confirming.done()
        finally:
            confirm_gate.release.set()
        assert await confirming is True
        await pilot.pause(0.2)

        assert not host.screen.query("#console-delete-receipt")
        assert _row_states(db, conversation_id) == before


class _HoldFirst:
    """Hold the first off-loop call of one database method; let later ones run."""

    def __init__(self, db: CharactersRAGDB, name: str, loop_thread: int) -> None:
        self.entered = threading.Event()
        self.release = threading.Event()
        self.calls = 0
        real = getattr(db, name)

        def held(*args: Any, **kwargs: Any) -> Any:
            self.calls += 1
            if self.calls == 1 and threading.get_ident() != loop_thread:
                self.entered.set()
                assert self.release.wait(60), f"{name} gate never released"
            return real(*args, **kwargs)

        setattr(db, name, held)


async def _open_on_file(
    tmp_path: Any, notices: list[str]
) -> tuple[Any, CharactersRAGDB]:
    db = CharactersRAGDB(tmp_path / "delete-counts.db", "delete-counts")
    app = _build_test_app()
    app.chachanotes_db = db
    app.notify = lambda message, **kwargs: notices.append(str(message))
    return ConsoleHarness(app), db


async def _arm_on_file(console: Any, pilot: Any, target: str) -> None:
    """Select ``target`` and arm its Delete through the controller."""
    transcript = console.query_one("#console-native-transcript", ConsoleTranscript)
    await _wait_until(pilot, lambda: transcript._message_by_id(target) is not None)
    transcript.select_message(target)
    await _wait_until(pilot, lambda: transcript.selected_message_id == target)
    assert await handle_console_delete_action(console._message, "delete", target)
    confirm = f"#console-message-action-delete-confirm-{target}"
    await _wait_for_selector(console, pilot, confirm, timeout=15.0)
    assert str(console.query_one(confirm, Button).label) == "Delete 5 messages"


@pytest.mark.asyncio
@pytest.mark.parametrize("persist", [False, True], ids=["unsaved", "saved"])
async def test_a_turn_added_while_confirm_reads_its_rows_asks_again(tmp_path, persist):
    """Review M1: the transcript's own rows are checked again after the read.

    A turn lands under the armed message while the confirm reads its saved
    rows off the loop. Unsaved, the read cannot see it; saved, the read sees
    it as a row the transcript does not show. Either way confirm must ask
    again with the count it now removes, not delete six rows after showing
    five.
    """
    notices: list[str] = []
    host, db = await _open_on_file(tmp_path, notices)

    async with host.run_test(size=(160, 48)) as pilot:
        loop_thread = threading.get_ident()
        console = host.screen_stack[-1]
        await _wait_for_selector(console, pilot, "#console-native-transcript")
        conversation_id, native = await _open(console, db)
        before = _row_states(db, conversation_id)
        target = native["a1"]
        confirm = f"#console-message-action-delete-confirm-{target}"
        await _arm_on_file(console, pilot, target)
        store = console._ensure_console_chat_store()

        gate = _HoldFirst(db, "get_message_subtree_ids", loop_thread)
        confirming = asyncio.create_task(
            handle_console_delete_action(console._message, "delete-confirm", target)
        )
        await _until(gate.entered.is_set, "the confirm's row read to start")
        added = store.append_message(
            store.session_id_for_message(target),
            role=ConsoleMessageRole.USER,
            content="One more question.",
            persist=persist,
        )
        assert added.id in store.subtree_message_ids(target)
        gate.release.set()
        assert await confirming is True
        await pilot.pause(0.2)

        assert not host.screen.query("#console-delete-receipt")
        assert any("changed" in n for n in notices), notices
        flags = _row_states(db, conversation_id)
        assert not {mid for mid, (flag, _v) in flags.items() if flag}
        assert {mid: state for mid, state in flags.items() if mid in before} == before
        await _wait_until(
            pilot,
            lambda: (
                bool(console.query(confirm))
                and str(console.query_one(confirm, Button).label) == "Delete 6 messages"
            ),
        )
        await _wait_until(
            pilot,
            lambda: (
                "Delete this message and 5 later messages (2 not shown)?"
                in _painted(host)
            ),
        )


@pytest.mark.asyncio
async def test_a_confirm_whose_read_outlives_a_cancel_and_re_arm_deletes_nothing(
    tmp_path,
):
    """Review M3: a re-armed confirmation supersedes an earlier confirm.

    The user confirms, then cancels and arms the same message again while
    the first confirm is still reading its rows. The pending message is the
    same again, but the confirmation on screen is a new one: the first
    confirm must not delete.
    """
    notices: list[str] = []
    host, db = await _open_on_file(tmp_path, notices)

    async with host.run_test(size=(160, 48)) as pilot:
        loop_thread = threading.get_ident()
        console = host.screen_stack[-1]
        await _wait_for_selector(console, pilot, "#console-native-transcript")
        conversation_id, native = await _open(console, db)
        before = _row_states(db, conversation_id)
        target = native["a1"]
        controller = console._message
        await _arm_on_file(console, pilot, target)
        first_scope = controller._console_delete_scope

        gate = _HoldFirst(db, "get_message_subtree_ids", loop_thread)
        confirming = asyncio.create_task(
            handle_console_delete_action(controller, "delete-confirm", target)
        )
        await _until(gate.entered.is_set, "the confirm's row read to start")
        assert await handle_console_delete_action(controller, "delete-cancel", target)
        assert await handle_console_delete_action(controller, "delete", target)
        rearmed = controller._console_delete_scope
        assert rearmed is not first_scope and rearmed.same_rows(first_scope)
        gate.release.set()
        assert await confirming is True
        await pilot.pause(0.2)

        assert not host.screen.query("#console-delete-receipt")
        assert _row_states(db, conversation_id) == before
        assert controller._pending_console_delete_message_id == target
        assert controller._console_delete_scope is rearmed


async def _select_and_arm(console: Any, pilot: Any, target: str, label: str) -> None:
    """Select ``target`` and arm its Delete through the controller."""
    transcript = console.query_one("#console-native-transcript", ConsoleTranscript)
    await _wait_until(pilot, lambda: transcript._message_by_id(target) is not None)
    transcript.select_message(target)
    await _wait_until(pilot, lambda: transcript.selected_message_id == target)
    assert await handle_console_delete_action(console._message, "delete", target)
    confirm = f"#console-message-action-delete-confirm-{target}"
    await _wait_for_selector(console, pilot, confirm, timeout=15.0)
    assert str(console.query_one(confirm, Button).label) == label


@pytest.mark.asyncio
async def test_a_tree_that_moves_during_every_read_gives_up_after_three(
    monkeypatch,
):
    """Delta review 1: the re-measure is bounded, and its refusal deletes nothing.

    Each read of the saved rows adds a turn under the armed message, so the
    tree never holds still across a read. The confirm reads three times,
    then refuses with the read-failure notice; the armed confirmation is
    left as it was, and a later confirm asks again with the new count.
    """
    app = _build_test_app()
    db = attach_chachanotes_db(app)
    notices: list[str] = []
    app.notify = lambda message, **kwargs: notices.append(str(message))
    host = ConsoleHarness(app)

    async with host.run_test(size=(160, 48)) as pilot:
        console = host.screen_stack[-1]
        await _wait_for_selector(console, pilot, "#console-native-transcript")
        conversation_id, native = await _open(console, db)
        before = _row_states(db, conversation_id)
        target = native["a1"]
        controller = console._message
        store = console._ensure_console_chat_store()
        session_id = store.session_id_for_message(target)
        await _select_and_arm(console, pilot, target, "Delete 5 messages")
        armed = controller._console_delete_scope

        real_read = db.get_message_subtree_ids
        reads: list[str] = []

        def moving_read(*args: Any, **kwargs: Any) -> list[str]:
            # A :memory: read runs inline on the loop, so this append is
            # made where the store expects one.
            reads.append(
                store.append_message(
                    session_id,
                    role=ConsoleMessageRole.USER,
                    content=f"Turn added during read {len(reads) + 1}.",
                ).id
            )
            return real_read(*args, **kwargs)

        monkeypatch.setattr(db, "get_message_subtree_ids", moving_read)
        assert await handle_console_delete_action(controller, "delete-confirm", target)
        await pilot.pause(0.2)

        assert len(reads) == 3
        assert any(_SCOPE_READ_FAILED in n for n in notices), notices
        assert not host.screen.query("#console-delete-receipt")
        assert _row_states(db, conversation_id) == before
        assert controller._pending_console_delete_message_id == target
        assert controller._console_delete_scope is armed

        # The tree now holds three more turns: a later confirm asks again.
        monkeypatch.setattr(db, "get_message_subtree_ids", real_read)
        notices.clear()
        assert await handle_console_delete_action(controller, "delete-confirm", target)
        await pilot.pause(0.2)
        assert any("changed" in n for n in notices), notices
        assert not host.screen.query("#console-delete-receipt")
        assert _row_states(db, conversation_id) == before
        confirm = f"#console-message-action-delete-confirm-{target}"
        await _wait_until(
            pilot,
            lambda: (
                bool(console.query(confirm))
                and str(console.query_one(confirm, Button).label) == "Delete 8 messages"
            ),
        )


@pytest.mark.asyncio
async def test_a_turn_saved_while_confirm_reads_its_rows_is_counted_once(
    monkeypatch,
):
    """Delta review 2: the re-check compares the seeds, not only the tree.

    An unsaved turn under the armed message is saved while the confirm reads
    its rows. The tree's ids do not change, but its saved row is now in the
    read; measured against the old seeds it would count twice, as a
    transcript message and as a row the transcript does not show. Delete
    must remove the six it showed and say six.
    """
    app = _build_test_app()
    db = attach_chachanotes_db(app)
    notices: list[str] = []
    app.notify = lambda message, **kwargs: notices.append(str(message))
    host = ConsoleHarness(app)

    async with host.run_test(size=(160, 48)) as pilot:
        console = host.screen_stack[-1]
        await _wait_for_selector(console, pilot, "#console-native-transcript")
        conversation_id, native = await _open(console, db)
        target = native["a1"]
        store = console._ensure_console_chat_store()
        unsaved = store.append_message(
            store.session_id_for_message(target),
            role=ConsoleMessageRole.USER,
            content="A turn not saved yet.",
        )
        assert unsaved.persisted_message_id is None
        await console._sync_native_console_chat_ui()
        await _select_and_arm(console, pilot, target, "Delete 6 messages")

        real_read = db.get_message_subtree_ids
        saved: list[str | None] = []

        def saving_read(*args: Any, **kwargs: Any) -> list[str]:
            if not saved:
                saved.append(
                    store.persist_message_if_needed(unsaved.id).persisted_message_id
                )
            return real_read(*args, **kwargs)

        monkeypatch.setattr(db, "get_message_subtree_ids", saving_read)
        assert await handle_console_delete_action(
            console._message, "delete-confirm", target
        )
        assert saved and saved[0] is not None
        # Counted twice, the scope would differ from the armed one and ask
        # again with "Delete 7 messages".
        assert not any("changed" in n for n in notices), (
            notices,
            str(
                console._message._console_delete_scope
                and console._message._console_delete_scope.confirm_label
            ),
        )
        await _wait_until(
            pilot, lambda: bool(host.screen.query("#console-delete-receipt-undo"))
        )
        assert "Deleted 6 messages" in _painted(host)
        tombstoned = {
            mid for mid, (flag, _v) in _row_states(db, conversation_id).items() if flag
        }
        assert tombstoned == {"a1", "t1", "u2", "x1", "a2", saved[0]}
