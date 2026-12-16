"""Unsettled reasoning pin edits must block new turns until reviewed."""

import asyncio
from threading import Event
from types import SimpleNamespace

import pytest
from textual.app import App
from textual.screen import Screen
from textual.worker import WorkerCancelled

from Tests.Chat.test_console_dispatch_recovery import (
    _authority,
    _database,
    _restored_store,
)
from Tests.Chat.test_reasoning_prefill_lifecycle import SeedGateway
from tldw_chatbook.Chat.console_chat_controller import ConsoleChatController
from tldw_chatbook.Chat.reasoning_prefill import PrefillValue
from tldw_chatbook.Chat.reasoning_prefill_persistence import ReasoningPrefillRepository
from tldw_chatbook.DB.ChaChaNotes_DB import ConflictError
from tldw_chatbook.UI.Console_Modules.reasoning_prefill import (
    inspector_rows,
    open_editor,
)

pytestmark = pytest.mark.bootstrap_profile
PIN = PrefillValue(text="Private pin")


@pytest.fixture
async def pinned_chat(tmp_path, monkeypatch):
    db, cid, _ = _database(tmp_path / "pin.sqlite")
    try:
        ReasoningPrefillRepository(db).write(cid, PIN, expected_version=1)
        store, session_id = _restored_store(db, cid)
        assert store.reasoning_prefill_state(session_id).pinned_value == PIN
        gateway = SeedGateway()
        gateway.release[0].set()
        controller = ConsoleChatController(
            store=store,
            provider_gateway=gateway,
            provider="llama_cpp",
            model="test-model",
            base_url="http://127.0.0.1:9099",
            agent_runtime_enabled=False,
        )

        async def authority(*args):
            return _authority()

        monkeypatch.setattr(controller, "_capture_turn_library_authority", authority)
        try:
            yield controller, session_id, cid
        finally:
            await controller.shutdown()
    finally:
        db.close()


@pytest.mark.parametrize("queue", [False, True], ids=["manual", "queue"])
@pytest.mark.parametrize(
    "draft",
    [None, PrefillValue(text=PIN.text, enabled=False)],
    ids=["clear", "disable"],
)
async def test_failed_pin_edit_blocks_new_turn_until_refresh(pinned_chat, draft, queue):
    controller, session_id, cid = pinned_chat
    store = controller.store
    db = store.persistence.db
    db.update_conversation(cid, {"title": "Renamed"}, expected_version=2)
    with pytest.raises(ConflictError):
        await store.save_reasoning_prefill_pin(session_id, draft)

    state = store.reasoning_prefill_state(session_id)
    assert state.pinned_value == draft
    assert store.persistence.read_reasoning_prefill(cid)[0].value == PIN
    if queue:
        registry = controller.prompt_queue_registry
        chain = registry.begin_chain(
            session_id,
            context_epoch=store.conversation_context_epoch(session_id),
            expected_revision=0,
        )
        assert chain.applied
        revision = chain.snapshot.revision
        refused = await controller.queue_prompt(
            session_id, text="Hello", expected_revision=revision
        )
        assert not refused.applied
        assert "prefill" in refused.detail
        assert registry.snapshot(session_id).total_count == 0
    else:
        refused = await controller.submit_draft("Hello", session_id=session_id)
        assert not refused.accepted and not refused.should_clear_draft
        assert "prefill" in refused.visible_copy
    assert store.messages_for_session(session_id) == []
    assert controller.provider_gateway.seeds == []
    assert state.inspect()["reservation_count"] == 0
    screen = SimpleNamespace(
        _console_chat_store=store, _ensure_console_chat_controller=lambda: controller
    )
    (row,) = inspector_rows(screen, session_id)
    assert row.status == "blocked" and PIN.text not in row.text
    assert "Refresh / review" in row.recovery

    await store.refresh_reasoning_prefill_pin(
        session_id, expected_revision=state.editor_revision, origin_current=lambda: True
    )
    assert state.pinned_value == PIN
    if queue:
        accepted = await controller.queue_prompt(
            session_id, text="Hello", expected_revision=revision
        )
        assert accepted.applied
        assert state.snapshot(accepted.entry_id).value == PIN
    else:
        accepted = await controller.submit_draft("Hello", session_id=session_id)
        assert accepted.accepted
        assert controller.provider_gateway.seeds[0].value == PIN


@pytest.mark.parametrize("operation", ["save", "refresh", "sync"])
async def test_pin_worker_retires_only_its_own_handle(pinned_chat, operation):
    controller, session_id, _ = pinned_chat
    store = controller.store
    db = store.persistence.db
    original = db.get_connection()
    if operation == "sync":
        from tldw_chatbook.Sync_Interop.chat_outbox_producer import (
            ChatSyncV2OutboxProducer,
        )

        store.sync_v2_server_profile_id = "test"
        store.sync_v2_chat_producer = ChatSyncV2OutboxProducer(
            state_repository=None, source=db
        )
    if operation == "refresh":
        await store.refresh_reasoning_prefill_pin(
            session_id,
            expected_revision=store.reasoning_prefill_state(session_id).editor_revision,
            origin_current=lambda: True,
        )
    else:
        await store.save_reasoning_prefill_pin(session_id, None)
    assert db.get_connection() is original
    assert db.registered_connection_count() == 1


async def test_unmounted_editor_drains_cancelled_clear_before_refresh(
    pinned_chat, monkeypatch
):
    controller, session_id, cid = pinned_chat
    store = controller.store
    status = store.reasoning_prefill_pin_status(session_id)
    entered, release, finished = Event(), Event(), Event()
    write = store.persistence.write_reasoning_prefill

    def held_write(*args, **kwargs):
        try:
            entered.set()
            assert release.wait(10)
            return write(*args, **kwargs)
        finally:
            finished.set()

    monkeypatch.setattr(store.persistence, "write_reasoning_prefill", held_write)

    class Host(Screen):
        _console_chat_store = store

        def _ensure_console_chat_controller(self):
            return controller

    class Harness(App):
        def on_mount(self):
            self.push_screen(Host())

    async with Harness().run_test(size=(120, 40)) as pilot:
        host = pilot.app.screen
        open_editor(host, session_id=session_id)
        await pilot.pause()
        modal = pilot.app.screen
        worker = modal.run_worker(modal._submit("pinned", "clear"))
        try:
            assert await asyncio.to_thread(entered.wait, 5)
            await pilot.app.pop_screen()
            await pilot.pause()
            assert worker.is_cancelled
            drained_early = worker.is_finished
            pending_rows = inspector_rows(host, session_id)
            blocked = await controller.submit_draft("Hello", session_id=session_id)
        finally:
            release.set()
            assert await asyncio.to_thread(finished.wait, 5)
        with pytest.raises(WorkerCancelled):
            await worker.wait()
        assert not drained_early
        assert not blocked.accepted
        assert pending_rows[0].status == "blocked"
        assert status.save_status == "failed"
        assert store.persistence.read_reasoning_prefill(cid)[0].value is None
        open_editor(host, session_id=session_id)
        await pilot.pause()
        await pilot.app.screen._review()
        assert status.save_status == "clean"
        assert status.metadata_status == "absent"
        assert inspector_rows(host, session_id) == ()


async def test_cancelled_staging_keeps_temporary_pin_usable(pinned_chat, monkeypatch):
    controller, _, _ = pinned_chat
    store = controller.store
    session = store.create_session(ephemeral=True)
    entered, release = Event(), Event()
    original = store._write_reasoning_prefill_save

    def pause_staging(request):
        entered.set()
        assert release.wait(10)
        return original(request)

    monkeypatch.setattr(store, "_write_reasoning_prefill_save", pause_staging)
    task = asyncio.create_task(store.save_reasoning_prefill_pin(session.id, PIN))
    try:
        assert await asyncio.to_thread(entered.wait, 5)
        task.cancel()
    finally:
        release.set()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert store.reasoning_prefill_pin_status(session.id).save_status == "staged"
    assert store.reasoning_prefill_state(session.id).pinned_value == PIN
