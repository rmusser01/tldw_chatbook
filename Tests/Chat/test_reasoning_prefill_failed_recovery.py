"""A failed native prefill cannot silently become an unseeded replay on reopen."""

import json
from types import SimpleNamespace
from uuid import uuid4

import pytest

from Tests.Chat.test_console_dispatch_recovery import (
    _authority,
    _database,
    _restored_store,
)
from Tests.Chat.test_console_prompt_mixin_retry import capture_mode
from Tests.Chat.test_console_turn_resend import (
    _controller,
    _live_db_rows,
    _path,
    _restore,
)
from Tests.Chat.test_reasoning_prefill_lifecycle import SeedGateway
from tldw_chatbook.Chat.console_chat_models import ConsoleMessageRole
from tldw_chatbook.Chat.console_turn_resend import resend_turn
from tldw_chatbook.Chat.reasoning_prefill import PrefillValue

pytestmark = [pytest.mark.bootstrap_profile, pytest.mark.asyncio]


class _FailOnce(SeedGateway):
    """Fail with optional partial content, then allow a replay to finish."""

    def __init__(self, *, empty):
        super().__init__(fail_call=0)
        self.empty = empty
        self.capture_modes = []
        self.release[0].set()
        self.release[1].set()

    async def stream_chat(self, resolution, messages, **kwargs):
        self.capture_modes.append(kwargs["capture_mode"].value)
        async for chunk in super().stream_chat(resolution, messages, **kwargs):
            if not self.empty or len(self.seeds) > 1:
                yield chunk


def _open(db, conversation_id, gateway, monkeypatch):
    store, session_id = _restored_store(db, conversation_id)
    console = SimpleNamespace(
        db=db,
        store=store,
        session_id=session_id,
        controller=_controller(store, gateway),
    )

    async def authority(*args):
        return _authority(attempt_id=str(uuid4()))

    monkeypatch.setattr(
        console.controller, "_capture_turn_library_authority", authority
    )
    return console


@pytest.mark.parametrize("action", ["retry", "resend"])
@pytest.mark.parametrize("capture_on", [False, True])
async def test_cold_failed_seed_refuses_before_replay_or_cleanup(
    tmp_path, monkeypatch, action, capture_on
):
    capture_mode(monkeypatch, capture_on)
    db, conversation_id, _ = _database(tmp_path / "failed.sqlite")
    gateway = _FailOnce(empty=action == "resend")
    console = _open(db, conversation_id, gateway, monkeypatch)
    try:
        seed = PrefillValue(text="Private next send")
        console.store.reasoning_prefill_state(console.session_id).set_next(seed)
        result = await console.controller.submit_draft("Hello")
        assert len(gateway.seeds) == 1 and gateway.seeds[0].value == seed, result
        assert gateway.capture_modes == ["capture_on" if capture_on else "capture_off"]
        assert console.store.dispatch_recovery_for_session(console.session_id) is None
        await console.controller.shutdown()

        console = _restore(db, conversation_id)
        console.controller.provider_gateway = gateway
        console.store.reasoning_prefill_state(console.session_id).set_pinned(
            PrefillValue(text="Different pin")
        )
        before = _path(console)
        user, reply = before[:2]
        assert user.role is ConsoleMessageRole.USER
        assert (reply.status, reply.assistant_generation_state) == (
            "complete",
            "failed",
        )
        assert reply.content == ("" if action == "resend" else "reply-1")
        durable = _live_db_rows(console)
        assert (reply.persisted_message_id, user.persisted_message_id) in durable
        if action == "retry":
            result = await console.controller.retry_message(reply.id)
        else:
            result = await resend_turn(console.controller, user.id)
        assert not result.accepted, result
        assert "Regenerate" in result.visible_copy and "Discard" in result.visible_copy
        assert len(gateway.seeds) == 1
        assert _path(console) == before
        assert _live_db_rows(console) == durable
        metadata = _assistant_metadata(db, conversation_id)
        assert seed.text not in metadata
        assert json.loads(metadata)["reasoning_prefill_retry_required"] is True
    finally:
        await console.controller.shutdown()
        db.close()


def _assistant_metadata(db, conversation_id):
    return next(
        row["metadata_json"]
        for row in db.get_messages_for_conversation(conversation_id, limit=100)
        if row["role"] == "assistant"
    )


@pytest.mark.parametrize("seeded", [False, True])
async def test_exact_warm_retry_and_unseeded_cold_retry_clear_failure_state(
    tmp_path, monkeypatch, seeded
):
    db, conversation_id, _ = _database(tmp_path / "retry.sqlite")
    gateway = _FailOnce(empty=False)
    console = _open(db, conversation_id, gateway, monkeypatch)
    try:
        original_pin = PrefillValue(text="Original pin")
        if seeded:
            await console.store.save_reasoning_prefill_pin(
                console.session_id, original_pin
            )
        await console.controller.submit_draft("Hello")
        assert len(gateway.seeds) == 1
        if seeded:
            assert gateway.seeds[0].value == original_pin
            metadata = json.loads(_assistant_metadata(db, conversation_id))
            assert metadata["reasoning_prefill_retry_required"] is True
        else:
            assert gateway.seeds == [None]
            await console.controller.shutdown()
            console = _open(db, conversation_id, gateway, monkeypatch)
        console.store.reasoning_prefill_state(console.session_id).set_pinned(
            PrefillValue(text="Different pin")
        )
        reply = _path(console)[1]
        assert reply.assistant_generation_state == "failed"
        result = await console.controller.retry_message(reply.id)
        assert result.accepted, result
        assert gateway.seeds == [gateway.seeds[0], gateway.seeds[0]]
        assert (
            console.store.get_message(reply.id).assistant_generation_state == "complete"
        )
        metadata = json.loads(_assistant_metadata(db, conversation_id))
        assert "reasoning_prefill_retry_required" not in metadata
    finally:
        await console.controller.shutdown()
        db.close()


async def test_resend_keeps_failure_rows_if_seed_released_during_preflight(
    tmp_path, monkeypatch
):
    db, conversation_id, _ = _database(tmp_path / "released.sqlite")
    gateway = _FailOnce(empty=True)
    console = _open(db, conversation_id, gateway, monkeypatch)
    try:
        controller = console.controller
        state = console.store.reasoning_prefill_state(console.session_id)
        state.set_next(PrefillValue(text="Initial seed"))
        await controller.submit_draft("Hello")
        before = _path(console)
        assert before[-1].role is ConsoleMessageRole.SYSTEM
        original = controller._submission_hook_input

        async def release_during_replay(*args):
            rows = await original(*args)
            assert controller.release_reasoning_prefill(
                console.session_id, gateway.seeds[0].submission_id
            )
            return rows

        monkeypatch.setattr(controller, "_submission_hook_input", release_during_replay)
        result = await resend_turn(controller, before[0].id)
        assert _path(console) == before
        assert state.inspect()["reservation_count"] == 0
        assert not result.accepted and "Regenerate" in result.visible_copy
        assert len(gateway.seeds) == 1
    finally:
        await console.controller.shutdown()
        db.close()


async def test_agent_capture_refusal_restores_seed_requirement_before_reopen(
    tmp_path, monkeypatch
):
    from contextlib import closing

    import httpx

    from Helper_Scripts.QA import reasoning_prefill as qa
    from Tests.Chat.test_console_chat_controller_exchanges import _choose_capture_on
    from Tests.integration.test_reasoning_prefill_end_to_end import CONFIG
    from Tests.integration.test_reasoning_prefill_final_fixes import responder
    from tldw_chatbook.Chat.console_trace_errors import TraceCallPersistenceError
    from tldw_chatbook.DB.ChaChaNotes_DB import CharactersRAGDB

    posted = []

    class RefuseCapture:
        refused = False

        def reserve(self):
            self.refused = True
            raise TraceCallPersistenceError(
                boundary=self, reservation_status="not_established"
            )

    async with httpx.AsyncClient(
        transport=httpx.MockTransport(responder(posted))
    ) as client:
        gateway = qa.qualification_gateway(CONFIG, client=client)
        async with qa.qualification_runtime(CONFIG, tmp_path, gateway, tools=True) as h:
            session = h.store.create_session()
            qa.configure_session(
                h, session.id, "llama_cpp", "local-model", streaming=False
            )
            gateway.candidate = await qa.capture_target(h, session.id)
            state = h.store.reasoning_prefill_state(session.id)
            state.set_next(PrefillValue(text="Seed"))
            gateway.fail_next_request = True
            await h.controller.submit_draft("Compute 1+1", session_id=session.id)
            failed = qa._last_assistant(h, session.id)
            assert not gateway.fail_next_request and failed.status == "failed"
            assert failed.metadata.reasoning_prefill_retry_required
            conversation_id = session.persisted_conversation_id
            database_path = h.database.db_path
            boundary = RefuseCapture()
            _choose_capture_on(h.store, session.id)
            monkeypatch.setattr(gateway, "_normalized_writes_enabled", lambda: True)
            monkeypatch.setattr(
                gateway, "_trace_call_boundary_factory", lambda *_: boundary
            )
            result = await h.controller.retry_message(failed.id)
            assert boundary.refused and not result.accepted, result
            assert "trace capture could not start" in result.visible_copy
            assert not posted
            restored = h.store.get_message(failed.id)
            assert restored.status == "failed"
            assert restored.metadata.reasoning_prefill_retry_required
            metadata = json.loads(_assistant_metadata(h.database, conversation_id))
            assert metadata["reasoning_prefill_retry_required"] is True

        with closing(CharactersRAGDB(database_path, "reopen")) as db:
            reopened = _restore(db, conversation_id)
            try:
                reopened.controller.provider_gateway = gateway
                reply = _path(reopened)[1]
                assert reply.persisted_message_id == failed.persisted_message_id
                result = await reopened.controller.retry_message(reply.id)
                assert not result.accepted and "Regenerate" in result.visible_copy
                assert not posted
            finally:
                await reopened.controller.shutdown()


async def test_synchronous_delete_undo_preserves_failed_seed_for_retry(
    tmp_path, monkeypatch
):
    from tldw_chatbook.Chat.console_message_delete import (
        delete_subtree_for_undo,
        restore_deleted_subtree,
    )

    db, conversation_id, _ = _database(tmp_path / "undo.sqlite")
    gateway = _FailOnce(empty=False)
    console = _open(db, conversation_id, gateway, monkeypatch)
    try:
        state = console.store.reasoning_prefill_state(console.session_id)
        state.set_next(PrefillValue(text="Retry this turn"))
        await console.controller.submit_draft("Hello")
        reply = _path(console)[1]
        assert reply.status == "failed"
        (original,) = gateway.seeds
        assert original is not None
        deleted, _held = delete_subtree_for_undo(console.store, reply.id)
        restore_deleted_subtree(console.store, deleted)
        result = await console.controller.retry_message(reply.id)
        assert result.accepted, result
        assert gateway.seeds == [original, original]
        assert state.next_value is None
        assert state.inspect()["reservation_count"] == 0
    finally:
        await console.controller.shutdown()
        db.close()


@pytest.mark.parametrize("choice", ["undo", "done"])
async def test_delete_receipt_keeps_failed_prefill_reserved_until_final(
    tmp_path, monkeypatch, choice
):
    import asyncio

    from textual.app import App
    from textual.widgets import Button

    from tldw_chatbook.Chat.console_message_actions import ConsoleMessageActionService
    from tldw_chatbook.UI.Console_Modules.message_delete import (
        handle_console_delete_action,
    )

    db, conversation_id, _ = _database(tmp_path / "receipt.sqlite")
    gateway = _FailOnce(empty=False)
    console = _open(db, conversation_id, gateway, monkeypatch)
    try:
        state = console.store.reasoning_prefill_state(console.session_id)
        original = PrefillValue(text="Retry this turn")
        state.set_next(original)
        await console.controller.submit_draft("Hello")
        user, reply = _path(console)[:2]
        assert reply.status == "failed"
        (accepted,) = gateway.seeds
        assert accepted.value == original
        assert state.inspect()["next_leased"]

        # Mount the real receipt. Only the surrounding transcript's refresh
        # and cache invalidation are absent from this host.
        async def refresh():
            pass

        app = App()
        host = SimpleNamespace(
            app_instance=app,
            push_screen=app.push_screen,
            _pending_console_delete_message_id=None,
            _console_message_action_service=ConsoleMessageActionService(),
            _ensure_console_chat_store=lambda: console.store,
            _ensure_console_chat_controller=lambda: console.controller,
            _sync_native_console_chat_ui=refresh,
            _invalidate_console_fork_image_selections=lambda _ids: None,
            _invalidate_console_persisted_rows_cache=lambda: None,
            _console_original_attempt_previews={},
        )
        async with app.run_test() as pilot:
            # Removing the parent also removes the failed response.
            await handle_console_delete_action(host, "delete", user.id)
            await handle_console_delete_action(host, "delete-confirm", user.id)
            receipt = app.screen
            selector = f"#console-delete-receipt-{choice}"
            async with asyncio.timeout(30):
                while not receipt.query(selector):
                    await pilot.pause(0.02)
            assert not _live_db_rows(console)
            assert state.preview_snapshot() is None
            assert state.snapshot(accepted.submission_id) == accepted
            receipt.query_one(selector, Button).press()
            async with asyncio.timeout(30):
                while app.screen is receipt or (
                    choice == "done" and state.inspect()["reservation_count"]
                ):
                    await pilot.pause(0.02)

        if choice == "done":
            assert not _live_db_rows(console)
            assert state.preview_snapshot().value == original
            return

        assert (reply.persisted_message_id, user.persisted_message_id) in _live_db_rows(
            console
        )
        newer = PrefillValue(text="Next question only")
        state.set_next(newer)
        retry = await console.controller.retry_message(reply.id)
        assert retry.accepted, retry
        assert gateway.seeds == [accepted, accepted]
        assert console.store.get_message(reply.id).status == "complete"
        assert state.inspect()["reservation_count"] == 0
        assert state.preview_snapshot().value == newer
    finally:
        await console.controller.shutdown()
        db.close()
