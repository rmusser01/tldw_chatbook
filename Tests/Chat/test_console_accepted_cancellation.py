"""Accepted submit cancellation must wait for its real ledger worker."""

from __future__ import annotations

import asyncio
import sqlite3
import threading

import pytest

from Tests.Chat.test_console_agent_swap import (
    _controller,
    _disable_project_instructions_for_legacy_agent_swap_tests,  # noqa: F401
)
from Tests.fixtures.agent_dispatch_resources import owned_agent_databases  # noqa: F401
from tldw_chatbook.Chat.console_chat_models import ConsoleRunStatus
from tldw_chatbook.Chat.message_metadata import MessageMetadata

pytestmark = pytest.mark.bootstrap_profile


class _HeldLedger:
    """Observe the original callback and its actual worker-owned close."""

    def __init__(self, database, monkeypatch, *, failure=False, hold_call=1):
        self.entered = threading.Event()
        self.release = threading.Event()
        self.closed = threading.Event()
        self.retiring = threading.Event()
        self.close_release = threading.Event()
        self.close_release.set()
        self.connections = []
        self.calls = 0
        creator_thread = threading.get_ident()
        create = database.automatic_work.create_chain
        close = database.close
        self.original_create = create
        self.original_close = close

        def held_create(*args, **kwargs):
            result = create(*args, **kwargs)
            self.calls += 1
            if self.calls != hold_call:
                return result
            self.connections.append(database._thread_local.conn)
            self.entered.set()
            assert self.release.wait(5), "test did not release the ledger callback"
            if failure:
                raise sqlite3.OperationalError("held ledger failed")
            return result

        def observed_close(*args, **kwargs):
            observed = any(
                database._thread_local.conn is item for item in self.connections
            )
            if observed and threading.get_ident() != creator_thread:
                self.retiring.set()
                assert self.close_release.wait(5), "test did not release native close"
            result = close(*args, **kwargs)
            if observed and threading.get_ident() != creator_thread:
                self.closed.set()
            return result

        monkeypatch.setattr(database.automatic_work, "create_chain", held_create)
        monkeypatch.setattr(database, "close", observed_close)

    async def wait_until_entered(self):
        assert await asyncio.to_thread(self.entered.wait, 5)

    async def finish(self, pending):
        self.release.set()
        assert await asyncio.to_thread(self.closed.wait, 5)
        return await pending

    async def retire(self):
        self.release.set()
        self.close_release.set()
        if self.entered.is_set():
            assert await asyncio.to_thread(self.closed.wait, 5)
            _assert_native_closed(self)


def _assert_native_closed(barrier):
    assert len(barrier.connections) == 1
    with pytest.raises(sqlite3.ProgrammingError, match="closed"):
        sqlite3.Connection.in_transaction.__get__(barrier.connections[0])


@pytest.mark.asyncio
@pytest.mark.parametrize("enabled", [False, True], ids=["direct", "agent"])
@pytest.mark.parametrize("failure", [False, True], ids=["return", "failure"])
@pytest.mark.parametrize("action", ["cancel", "stop", "cancel_then_stop"])
async def test_accepted_cancellation_waits_for_native_retirement_and_keeps_user(
    tmp_path, monkeypatch, enabled, failure, action
):
    controller, store, database = _controller(
        tmp_path, [["must not dispatch"]], enabled=enabled
    )
    barrier = _HeldLedger(database, monkeypatch, failure=failure)
    pending = asyncio.create_task(controller.submit_draft("accepted input"))
    try:
        await barrier.wait_until_entered()
        session = store.ensure_session()
        original = store.dispatch_recovery_for_session(session.id)
        assert original is not None
        assert original.checkpoint.state.value == "accepted"
        assert not original.in_flight
        assert controller.provider_gateway.calls == 0
        if action != "stop":
            pending.cancel()
            await asyncio.sleep(0)
            pending.cancel()
        if action != "cancel":
            assert controller.stop_active_run(record_user_stop=False)
        done, _pending = await asyncio.wait({pending}, timeout=0.05)
        assert not done, "accepted turn settled while its native callback was live"
        live = store.dispatch_recovery_for_session(session.id)
        assert live.assistant_message_id == original.assistant_message_id
        assert not live.recovery_needed
        assert not barrier.closed.is_set()
        result = await barrier.finish(pending)
        _assert_native_closed(barrier)
        assert result.accepted
        assert result.provider_started is False
        assert result.user_message_id == original.checkpoint.user_message_id
        assert result.assistant_message_id == original.assistant_message_id
        assert controller.provider_gateway.calls == 0
        user = store.persistence.db.get_message_by_id(
            original.checkpoint.user_message_id
        )
        assert user["content"] == "accepted input"
        assert not user["deleted"]
        assistant = store.persistence.db.get_message_by_id(
            original.assistant_message_id
        )
        if action == "cancel":
            assert result.terminal_status is ConsoleRunStatus.BLOCKED
            recovery = store.dispatch_recovery_for_presentation(session.id)
            assert recovery.recovery_needed
            assert recovery.checkpoint == original.checkpoint
            assert {item.action_id.value for item in recovery.actions} == {
                "retry_response",
                "discard",
            }
            assert assistant["assistant_generation_state"] == "accepted"
            metadata = MessageMetadata.from_json(assistant["metadata_json"])
            assert metadata is None or not metadata.terminal_receipt_id
        else:
            assert result.terminal_status is ConsoleRunStatus.STOPPED
            assert (
                controller.run_state_for(session.id).status is ConsoleRunStatus.STOPPED
            )
            assert store.dispatch_recovery_for_session(session.id) is None
            assert assistant["assistant_generation_state"] == "discarded"
            assert store.preparation_for_session(session.id) is None
            assert (
                original.preparation_id
                not in controller._durable_postcommit_continuations
            )
            assert original.preparation_id not in store._durable_active_postcommit
    finally:
        await barrier.retire()
        await asyncio.gather(pending, return_exceptions=True)
        await controller.shutdown()
        database.close()
        store.persistence.db.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("recovery_action", ["retry", "discard", "cold_reload"])
async def test_cancelled_accepted_turn_recovers_same_durable_owners_only_on_intent(
    tmp_path, monkeypatch, recovery_action
):
    controller, store, database = _controller(tmp_path, [["retried"]], enabled=False)
    barrier = _HeldLedger(database, monkeypatch)
    pending = asyncio.create_task(controller.submit_draft("saved user"))
    try:
        await barrier.wait_until_entered()
        session = store.ensure_session()
        original = store.dispatch_recovery_for_session(session.id)
        pending.cancel()
        # Native close is a distinct boundary after the callback returns.
        barrier.close_release.clear()
        barrier.release.set()
        assert await asyncio.to_thread(barrier.retiring.wait, 5)
        done, _pending = await asyncio.wait({pending}, timeout=0.05)
        assert not done, "accepted recovery was published before native close"
        assert not store.dispatch_recovery_for_session(session.id).recovery_needed
        barrier.close_release.set()
        result = await barrier.finish(pending)
        assert result.provider_started is False
        _assert_native_closed(barrier)
        assert controller.provider_gateway.calls == 0
        if recovery_action == "cold_reload":
            recovered = (
                store.persistence.console_dispatch_repository.reconcile_for_session(
                    original.conversation_id
                )
            )
            assert recovered.kind.value == "accepted"
            assert recovered.checkpoint == original.checkpoint
            assert controller.provider_gateway.calls == 0
            return
        if recovery_action == "retry":
            recovered = await controller.retry_dispatch_recovery(session.id)
            assert controller.provider_gateway.calls == 1
        else:
            recovered = await controller.discard_dispatch_recovery(session.id)
            assert controller.provider_gateway.calls == 0
        assert recovered.accepted
        assert recovered.user_message_id == original.checkpoint.user_message_id
        assert recovered.assistant_message_id == original.assistant_message_id
        assert store.dispatch_recovery_for_session(session.id) is None
        assert (
            store.persistence.db.get_message_by_id(recovered.user_message_id)["content"]
            == "saved user"
        )
    finally:
        await barrier.retire()
        await asyncio.gather(pending, return_exceptions=True)
        await controller.shutdown()
        database.close()
        store.persistence.db.close()


@pytest.mark.asyncio
async def test_uncancelled_ledger_failure_retains_accepted_checkpoint_without_dispatch(
    tmp_path, monkeypatch
):
    controller, store, database = _controller(tmp_path, [], enabled=False)
    barrier = _HeldLedger(database, monkeypatch, failure=True)
    pending = asyncio.create_task(controller.submit_draft("saved user"))
    try:
        await barrier.wait_until_entered()
        session = store.ensure_session()
        original = store.dispatch_recovery_for_session(session.id)
        result = await barrier.finish(pending)
        _assert_native_closed(barrier)
        assert result.accepted
        assert result.provider_started is False
        assert result.terminal_status is ConsoleRunStatus.BLOCKED
        assert controller.provider_gateway.calls == 0
        assert store.dispatch_recovery_for_presentation(session.id).checkpoint == (
            original.checkpoint
        )
    finally:
        await barrier.retire()
        await asyncio.gather(pending, return_exceptions=True)
        await controller.shutdown()
        database.close()
        store.persistence.db.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("action", ["cancel", "stop"])
async def test_live_accepted_retry_cancellation_keeps_its_exact_owner(
    tmp_path, monkeypatch, action
):
    controller, store, database = _controller(tmp_path, [], enabled=False)
    first = _HeldLedger(database, monkeypatch)
    pending = asyncio.create_task(controller.submit_draft("saved user"))
    retry = None
    second = None
    try:
        await first.wait_until_entered()
        session = store.ensure_session()
        original = store.dispatch_recovery_for_session(session.id)
        pending.cancel()
        assert (await first.finish(pending)).provider_started is False
        # Undo only this test's first wrapper before holding the next real call.
        monkeypatch.setattr(
            database.automatic_work, "create_chain", first.original_create
        )
        monkeypatch.setattr(database, "close", first.original_close)
        second = _HeldLedger(database, monkeypatch)
        retry = asyncio.create_task(controller.retry_dispatch_recovery(session.id))
        await second.wait_until_entered()
        claimed = store.dispatch_recovery_for_session(session.id)
        assert claimed.in_flight
        assert claimed.checkpoint.state.value == "accepted"
        if action == "stop":
            assert controller.stop_active_run(record_user_stop=False)
        else:
            retry.cancel()
        done, _pending = await asyncio.wait({retry}, timeout=0.05)
        assert not done
        result = await second.finish(retry)
        assert result.accepted
        assert result.provider_started is False
        assert result.assistant_message_id == original.assistant_message_id
        assert controller.provider_gateway.calls == 0
        if action == "stop":
            assert result.terminal_status is ConsoleRunStatus.STOPPED
            assert store.dispatch_recovery_for_session(session.id) is None
        else:
            assert result.terminal_status is ConsoleRunStatus.BLOCKED
            assert store.dispatch_recovery_for_presentation(session.id).checkpoint == (
                original.checkpoint
            )
    finally:
        for barrier in (first, second):
            if barrier is not None:
                await barrier.retire()
        await asyncio.gather(
            *(task for task in (pending, retry) if task is not None),
            return_exceptions=True,
        )
        await controller.shutdown()
        database.close()
        store.persistence.db.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("queue_projection_failure", [False, True])
async def test_stop_of_real_accepted_queue_entry_does_not_resume_later_work(
    tmp_path, monkeypatch, queue_projection_failure
):
    controller, store, database = _controller(
        tmp_path, [["root"], ["later response"]], enabled=True
    )
    barrier = _HeldLedger(database, monkeypatch, hold_call=2)
    root_entered, root_release = threading.Event(), threading.Event()
    stream = controller.provider_gateway.stream_chat

    async def held_root(*args, **kwargs):
        first = controller.provider_gateway.calls == 0
        async for chunk in stream(*args, **kwargs):
            yield chunk
        if first:
            root_entered.set()
            assert await asyncio.to_thread(root_release.wait, 5)

    monkeypatch.setattr(controller.provider_gateway, "stream_chat", held_root)
    pending = asyncio.create_task(controller.run_prompt_chain("manual root"))
    try:
        assert await asyncio.to_thread(root_entered.wait, 5)
        session = store.ensure_session()
        for text in ("accepted queued input", "later queued input"):
            snapshot = controller.prompt_queue_registry.snapshot(session.id)
            assert controller.queue_prompt(
                session.id, text=text, expected_revision=snapshot.revision
            ).applied
        root_release.set()
        await barrier.wait_until_entered()
        original = store.dispatch_recovery_for_session(session.id)
        assert original.checkpoint.origin == "queued"
        assert original.checkpoint.state.value == "accepted"
        assert controller.provider_gateway.calls == 1
        if queue_projection_failure:
            coordinator = controller.prompt_queue_coordinator
            notified = False

            def failing_notification(session_id):
                nonlocal notified
                if (
                    not notified
                    and store.dispatch_recovery_for_session(session_id) is None
                    and session_id not in coordinator._dispatch_recoveries
                ):
                    notified = True
                    raise RuntimeError("queue projection failed")

            monkeypatch.setattr(
                coordinator, "on_activity_changed", failing_notification
            )
        assert controller.stop_active_run()
        if queue_projection_failure:
            with pytest.raises(RuntimeError, match="queue projection failed"):
                await barrier.finish(pending)
            assert notified
        else:
            await barrier.finish(pending)
        _assert_native_closed(barrier)
        assert controller.provider_gateway.calls == 1
        snapshot = controller.prompt_queue_registry.snapshot(session.id)
        assert snapshot.mode.value == "paused"
        assert snapshot.waiting_count == 1
        assert snapshot.claimed_count == 0
        assert store.dispatch_recovery_for_session(session.id) is None
        assistant = store.persistence.db.get_message_by_id(
            original.assistant_message_id
        )
        assert assistant["assistant_generation_state"] == "discarded"
        assert (
            store.persistence.db.get_message_by_id(original.checkpoint.user_message_id)[
                "content"
            ]
            == "accepted queued input"
        )
        assert original.preparation_id not in store._durable_active_postcommit
        if queue_projection_failure:
            return
        assert (await controller.resume_prompt_queue(session.id)).applied
        assert controller.provider_gateway.calls == 2
        assert controller.prompt_queue_registry.snapshot(session.id).total_count == 0
    finally:
        root_release.set()
        await barrier.retire()
        await asyncio.gather(pending, return_exceptions=True)
        await controller.shutdown()
        database.close()
        store.persistence.db.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("enabled", [False, True], ids=["direct", "agent"])
async def test_ephemeral_ledger_failure_remains_a_handled_blocked_result(
    tmp_path, monkeypatch, enabled
):
    controller, store, database = _controller(tmp_path, [], enabled=enabled)
    session = controller.new_session(ephemeral=True)
    create = database.automatic_work.create_chain

    def failing_ledger(*args, **kwargs):
        create(*args, **kwargs)
        raise sqlite3.OperationalError("ephemeral ledger failed")

    monkeypatch.setattr(database.automatic_work, "create_chain", failing_ledger)
    try:
        result = await controller.submit_draft("ephemeral user")
        assert not result.accepted
        assert result.visible_copy == "Run history could not be saved. Try again."
        assert controller.run_state_for(session.id).status is ConsoleRunStatus.BLOCKED
        assert controller.provider_gateway.calls == 0
    finally:
        await controller.shutdown()
        database.close()
        store.persistence.db.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("action", ["shutdown", "switch_session", "replacement_send"])
async def test_cancelled_callback_keeps_captured_session_until_worker_finishes(
    tmp_path, monkeypatch, action
):
    controller, store, database = _controller(tmp_path, [], enabled=False)
    barrier = _HeldLedger(database, monkeypatch)
    pending = asyncio.create_task(controller.submit_draft("captured user"))
    shutdown = None
    try:
        await barrier.wait_until_entered()
        session = store.ensure_session()
        original = store.dispatch_recovery_for_session(session.id)
        if action == "shutdown":
            shutdown = asyncio.create_task(controller.shutdown())
            done, _pending = await asyncio.wait({shutdown}, timeout=0.05)
            assert not done, "shutdown abandoned an accepted native worker"
        else:
            if action == "switch_session":
                other = store.create_session(title="other session")
                assert store.active_session_id == other.id
                assert not controller.stop_active_run()
            pending.cancel()
            if action == "replacement_send":
                replacement = await controller.submit_draft("must not replace")
                assert not replacement.accepted
        result = await barrier.finish(pending)
        assert result.session_id == session.id
        assert result.assistant_message_id == original.assistant_message_id
        assert result.provider_started is False
        assert result.terminal_status is ConsoleRunStatus.BLOCKED
        assert controller.provider_gateway.calls == 0
        assert (
            store.persistence.console_dispatch_repository.reconcile_for_session(
                original.conversation_id
            ).checkpoint
            == original.checkpoint
        )
        if shutdown is not None:
            await shutdown
    finally:
        await barrier.retire()
        await asyncio.gather(
            *(task for task in (pending, shutdown) if task is not None),
            return_exceptions=True,
        )
        await controller.shutdown()
        database.close()
        store.persistence.db.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("action", ["user_stop", "cancel_text", "changed_user"])
async def test_preentry_stop_intent_and_atomic_discard_guards_remain_exact(
    tmp_path, monkeypatch, action
):
    controller, store, database = _controller(tmp_path, [], enabled=False)
    barrier = _HeldLedger(database, monkeypatch)
    pending = asyncio.create_task(controller.submit_draft("saved user"))
    try:
        await barrier.wait_until_entered()
        session = store.ensure_session()
        original = store.dispatch_recovery_for_session(session.id)
        if action == "cancel_text":
            pending.cancel("Response stopped by user.")
        else:
            assert controller.stop_active_run()
            assert controller.stop_active_run(record_user_stop=False)
        if action == "changed_user":
            user = store.persistence.db.get_message_by_id(
                original.checkpoint.user_message_id
            )
            assert store.persistence.db.update_message(
                user["id"],
                {"content": "newer user edit"},
                user["version"],
                preserve_descendants=True,
            )
        result = await barrier.finish(pending)
        assert result.accepted
        assert result.provider_started is False
        assert controller.provider_gateway.calls == 0
        markers = [
            message.content
            for message in store.messages_for_session(session.id)
            if message.role.value == "system"
        ]
        if action == "user_stop":
            assert result.terminal_status is ConsoleRunStatus.STOPPED
            assert markers.count("Response stopped by user.") == 1
            assert store.dispatch_recovery_for_session(session.id) is None
        else:
            assert result.terminal_status is ConsoleRunStatus.BLOCKED
            assert markers.count("Response stopped by user.") == 0
            assert store.dispatch_recovery_for_session(session.id) is not None
            assistant = store.persistence.db.get_message_by_id(
                original.assistant_message_id
            )
            assert assistant["assistant_generation_state"] == "accepted"
    finally:
        await barrier.retire()
        await asyncio.gather(pending, return_exceptions=True)
        await controller.shutdown()
        database.close()
        store.persistence.db.close()
