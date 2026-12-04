"""Actual Console ledger callbacks retire newly opened executor handles."""

from __future__ import annotations

import asyncio
import sqlite3
import threading
from concurrent.futures import ThreadPoolExecutor

import pytest

from Tests.Chat.test_console_agent_bridge import _bridge, _run
from Tests.Chat.test_console_agent_swap import (
    _controller,
    _disable_project_instructions_for_legacy_agent_swap_tests,  # noqa: F401
)
from Tests.Chat.test_console_fleet_wake import (
    _controller_rig,
    _drain,
    _settle,
    _survivor,
    _terminal_subagent_run,
)
from Tests.Chat.test_console_personal_context_snapshot import _ProfileContextBuilder
from Tests.fixtures.agent_dispatch_resources import owned_agent_databases  # noqa: F401
from tldw_chatbook.Agents.execution_capacity import WorkOrigin
from tldw_chatbook.Chat.console_chat_models import ConsoleMessageRole, ConsoleRunStatus

pytestmark = pytest.mark.bootstrap_profile


def _preview_controller(tmp_path, monkeypatch):
    controller, store, database = _controller(tmp_path, [], enabled=True)
    builder = _ProfileContextBuilder()

    async def context_builder(_service=None):
        return builder

    monkeypatch.setattr(controller, "_personal_context_builder", context_builder)
    return controller, store.ensure_session(), database, builder


def _preview_handles(database):
    from tldw_chatbook.Tools import workspace_file_roots

    workspace = workspace_file_roots._default_registry_instance.db
    return tuple(owner._thread_local.conn for owner in (database, workspace))


@pytest.mark.asyncio
@pytest.mark.parametrize("failure", [False, True])
async def test_actual_context_preview_retires_new_native_worker_handles(
    tmp_path, monkeypatch, failure
):
    controller, session, database, builder = _preview_controller(tmp_path, monkeypatch)
    preview = controller._agent_bridge.build_personal_context_preview_snapshot
    captured = []
    creator = database._held_connection()

    def observed_preview(**kwargs):
        result = preview(**kwargs)
        captured.extend(_preview_handles(database))
        if failure:
            raise sqlite3.OperationalError("disposable preview failure")
        return result

    monkeypatch.setattr(
        controller._agent_bridge,
        "build_personal_context_preview_snapshot",
        observed_preview,
    )
    try:
        snapshot = await controller.build_context_snapshot(
            "question", session_id=session.id
        )
        assert len(captured) == 2
        assert controller.provider_gateway.calls == 0
        if failure:
            assert not snapshot.personal_context_snapshot.serialized_block
        else:
            assert snapshot.personal_context_snapshot is builder.snapshot
        assert sqlite3.Connection.in_transaction.__get__(creator) is False
        for connection in captured:
            with pytest.raises(sqlite3.ProgrammingError, match="closed"):
                sqlite3.Connection.in_transaction.__get__(connection)
    finally:
        await controller.shutdown()
        database.close()
        controller.store.persistence.db.close()


@pytest.mark.asyncio
async def test_cancelled_context_preview_retains_handles_until_native_return(
    tmp_path, monkeypatch
):
    controller, session, database, _builder = _preview_controller(tmp_path, monkeypatch)
    preview = controller._agent_bridge.build_personal_context_preview_snapshot
    entered, release, returned = (threading.Event() for _ in range(3))
    captured = []

    def held_preview(**kwargs):
        result = preview(**kwargs)
        captured.extend(_preview_handles(database))
        entered.set()
        try:
            assert release.wait(5)
            return result
        finally:
            returned.set()

    monkeypatch.setattr(
        controller._agent_bridge,
        "build_personal_context_preview_snapshot",
        held_preview,
    )
    pending = asyncio.create_task(
        controller.build_context_snapshot("question", session_id=session.id)
    )
    try:
        assert await asyncio.to_thread(entered.wait, 5)
        pending.cancel()
        with pytest.raises(asyncio.CancelledError):
            await pending
        assert not returned.is_set()
        assert len(captured) == 2
        for connection in captured:
            assert sqlite3.Connection.in_transaction.__get__(connection) is False
        assert controller._maintenance_background, "native preview lost its owning task"
        release.set()
        assert await _settle(lambda: not controller._maintenance_background)
        for connection in captured:
            with pytest.raises(sqlite3.ProgrammingError, match="closed"):
                sqlite3.Connection.in_transaction.__get__(connection)
        assert controller.provider_gateway.calls == 0
    finally:
        native_workers = tuple(controller._maintenance_background)
        release.set()
        assert await asyncio.to_thread(returned.wait, 5)
        await asyncio.gather(pending, return_exceptions=True)
        await asyncio.gather(*native_workers)
        await controller.shutdown()
        database.close()
        controller.store.persistence.db.close()


@pytest.mark.asyncio
async def test_context_preview_preserves_preexisting_worker_borrowers(
    tmp_path, monkeypatch
):
    from tldw_chatbook.Tools import workspace_file_roots

    controller, session, database, builder = _preview_controller(tmp_path, monkeypatch)
    pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="borrowed-preview")
    loop = asyncio.get_running_loop()
    loop.set_default_executor(pool)

    def acquire():
        workspace = workspace_file_roots._default_registry_factory().db
        return tuple(owner._held_connection() for owner in (database, workspace))

    def retire():
        database.close()
        workspace_file_roots._default_registry_instance.db.close()

    try:
        borrowed = await loop.run_in_executor(pool, acquire)
        snapshot = await controller.build_context_snapshot(
            "question", session_id=session.id
        )
        assert snapshot.personal_context_snapshot is builder.snapshot
        for connection in borrowed:
            assert sqlite3.Connection.in_transaction.__get__(connection) is False
        assert controller.provider_gateway.calls == 0
    finally:
        await controller.shutdown()
        await loop.run_in_executor(pool, retire)
        pool.shutdown(wait=True)
        database.close()
        controller.store.persistence.db.close()


@pytest.mark.asyncio
async def test_preview_assertion_failure_waits_for_actual_native_retirement(
    tmp_path, monkeypatch
):
    import sys

    module = sys.modules[__name__]
    factory = _preview_controller
    retirement_entered, release_retirement, creator_cleanup = (
        threading.Event() for _ in range(3)
    )
    cleanup_started = asyncio.Event()
    creator = threading.current_thread()

    def observed_controller(*args, **kwargs):
        controller, session, database, builder = factory(*args, **kwargs)
        close = database.close
        shutdown = controller.shutdown

        async def observed_shutdown():
            cleanup_started.set()
            await shutdown()

        monkeypatch.setattr(controller, "shutdown", observed_shutdown)

        def held_retirement():
            if threading.current_thread() is creator:
                creator_cleanup.set()
            else:
                retirement_entered.set()
                assert release_retirement.wait(5)
            close()

        monkeypatch.setattr(database, "close", held_retirement)
        return controller, session, database, builder

    async def assertion_failure(*_args, **_kwargs):
        return False

    monkeypatch.setattr(module, "_preview_controller", observed_controller)
    monkeypatch.setattr(module, "_settle", assertion_failure)
    original_case = asyncio.create_task(
        test_cancelled_context_preview_retains_handles_until_native_return(
            tmp_path, monkeypatch
        )
    )
    try:
        assert await asyncio.to_thread(retirement_entered.wait, 5)
        with pytest.raises(TimeoutError):
            await asyncio.wait_for(cleanup_started.wait(), timeout=0.5)
        assert not creator_cleanup.is_set(), (
            "creator cleanup preceded worker retirement"
        )
        assert not original_case.done()
    finally:
        release_retirement.set()
        with pytest.raises(AssertionError):
            await original_case
    assert creator_cleanup.is_set()


def test_legacy_bridge_root_retires_handles_after_actual_reply(tmp_path, monkeypatch):
    bridge, database, store, session, assistant = _bridge(tmp_path, [["reply"]])
    captured, outcomes = [], []
    creator = database._held_connection()
    reply = bridge.run_reply

    def observed_reply(**kwargs):
        result = reply(**kwargs)
        captured.extend(_preview_handles(database))
        return result

    monkeypatch.setattr(bridge, "run_reply", observed_reply)

    def actual_root():
        outcomes.append(_run(bridge, store, session, assistant))

    runner = threading.Thread(target=actual_root, name="owned-legacy-bridge-root")
    runner.start()
    runner.join(10)
    try:
        assert not runner.is_alive()
        assert outcomes[0].status == "done"
        assert len(captured) == 2
        for connection in captured:
            with pytest.raises(sqlite3.ProgrammingError, match="closed"):
                sqlite3.Connection.in_transaction.__get__(connection)
        assert sqlite3.Connection.in_transaction.__get__(creator) is False
    finally:
        runner.join(10)
        assert not runner.is_alive()
        bridge.close_all_progress()
        database.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("failure", [False, True])
async def test_actual_console_chain_callback_retires_native_worker_handle(
    tmp_path, monkeypatch, failure
):
    controller, _store, database = _controller(tmp_path, [["reply"]], enabled=False)
    ledger = database.automatic_work
    create_chain = ledger.create_chain
    captured = []

    def observed(*args, **kwargs):
        result = create_chain(*args, **kwargs)
        captured.append(database._held_connection())
        if failure:
            raise sqlite3.OperationalError("disposable callback failure")
        return result

    monkeypatch.setattr(ledger, "create_chain", observed)
    try:
        result = await controller.submit_draft("hello")
        assert result.accepted
        assert len(captured) == 1
        assert controller.provider_gateway.calls == (0 if failure else 1)
        with pytest.raises(sqlite3.ProgrammingError, match="closed"):
            sqlite3.Connection.in_transaction.__get__(captured[0])
    finally:
        await controller.shutdown()
        database.close()
        controller.store.persistence.db.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("operation", ["create_chain", "snapshot"])
async def test_cancelled_console_ledger_waiter_keeps_handle_until_worker_settles(
    tmp_path, monkeypatch, operation
):
    controller, _store, database = _controller(
        tmp_path, [["must not dispatch"]], enabled=False
    )
    session = controller.store.ensure_session()
    chain_id = (
        database.automatic_work.create_chain(
            controller._agent_conversation_id(session.id),
            root_submission_id="held-snapshot",
        )
        if operation == "snapshot"
        else None
    )
    callback, close = getattr(database.automatic_work, operation), database.close
    entered, release, returned, closed = (threading.Event() for _ in range(4))
    captured = []

    def held_callback(*args, **kwargs):
        result = callback(*args, **kwargs)
        captured.append(database._held_connection())
        entered.set()
        try:
            assert release.wait(5)
            return result
        finally:
            returned.set()

    def observed_close():
        owned = getattr(database._thread_local, "conn", None)
        close()
        if captured and owned is captured[0]:
            with pytest.raises(sqlite3.ProgrammingError, match="closed"):
                sqlite3.Connection.in_transaction.__get__(owned)
            closed.set()

    monkeypatch.setattr(database.automatic_work, operation, held_callback)
    monkeypatch.setattr(database, "close", observed_close)
    assistant = controller.store.append_message(
        session.id, role=ConsoleMessageRole.ASSISTANT, content=""
    )
    (
        resolution,
        turn_context,
    ) = await controller._capture_and_resolve_turn_execution_context(session.id)
    send = asyncio.create_task(
        controller._stream_assistant_response_inner(
            resolution=resolution,
            provider_messages=[{"role": "user", "content": "hello"}],
            assistant_message_id=assistant.id,
            turn_context=turn_context,
            work_origin=WorkOrigin.AUTOMATIC
            if operation == "snapshot"
            else WorkOrigin.MANUAL,
            work_chain_id=chain_id,
        )
    )
    try:
        assert await asyncio.to_thread(entered.wait, 5)
        send.cancel()
        with pytest.raises(asyncio.CancelledError):
            await send
        assert sqlite3.Connection.in_transaction.__get__(captured[0]) is False
        assert not returned.is_set()
        release.set()
        assert await asyncio.to_thread(closed.wait, 5), "worker handle never closed"
        assert controller.provider_gateway.calls == 0
    finally:
        release.set()
        assert await asyncio.to_thread(returned.wait, 5)
        await asyncio.gather(send, return_exceptions=True)
        assert await asyncio.to_thread(closed.wait, 5), (
            "worker retirement did not settle"
        )
        await controller.shutdown()
        database.close()
        controller.store.persistence.db.close()


@pytest.mark.asyncio
async def test_console_finite_callback_preserves_preexisting_worker_handle(tmp_path):
    controller, _store, database = _controller(tmp_path, [["reply"]], enabled=False)
    pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="borrowed-console-db")
    loop = asyncio.get_running_loop()
    loop.set_default_executor(pool)
    try:
        connection = await loop.run_in_executor(pool, database._held_connection)
        assert (await controller.submit_draft("hello")).accepted
        assert sqlite3.Connection.in_transaction.__get__(connection) is False
    finally:
        await controller.shutdown()
        await loop.run_in_executor(pool, database.close)
        pool.shutdown(wait=True)
        database.close()
        controller.store.persistence.db.close()


@pytest.mark.asyncio
async def test_actual_wake_snapshot_callback_retires_native_worker_handle(
    tmp_path, monkeypatch
):
    chacha, _store, database, _bridge, session, gateway, _capacity, controller = (
        _controller_rig(tmp_path)
    )
    chain = database.automatic_work.create_chain(session.id, root_submission_id="wake")
    _root, child = _terminal_subagent_run(
        database, session.id, result="done", work_chain_id=chain
    )
    snapshot = database.automatic_work.snapshot
    captured, main = [], threading.current_thread()

    def observed_snapshot(*args, **kwargs):
        result = snapshot(*args, **kwargs)
        if threading.current_thread() is not main:
            captured.append(database._held_connection())
        return result

    monkeypatch.setattr(database.automatic_work, "snapshot", observed_snapshot)
    try:
        controller.fleet_wake.on_fleet_drained(
            _drain(session.id, _survivor(child, session_id=session.id))
        )
        assert await _settle(lambda: len(gateway.payloads) == 1)
        assert await _settle(lambda: not controller.fleet_wake.has_pending(session.id))
        assert captured
        for connection in captured:
            with pytest.raises(sqlite3.ProgrammingError, match="closed"):
                sqlite3.Connection.in_transaction.__get__(connection)
    finally:
        await controller.shutdown()
        database.close()
        chacha.close()


@pytest.mark.asyncio
async def test_actual_automatic_snapshot_failure_retires_native_worker_handle(
    tmp_path, monkeypatch
):
    controller, store, database = _controller(
        tmp_path, [["must not dispatch"]], enabled=False
    )
    session = store.ensure_session()
    chain = database.automatic_work.create_chain(
        controller._agent_conversation_id(session.id),
        root_submission_id="failed-snapshot",
    )
    snapshot = database.automatic_work.snapshot
    captured = []

    def failed_snapshot(*args, **kwargs):
        snapshot(*args, **kwargs)
        captured.append(database._held_connection())
        raise sqlite3.OperationalError("disposable snapshot failure")

    monkeypatch.setattr(database.automatic_work, "snapshot", failed_snapshot)
    assistant = store.append_message(
        session.id, role=ConsoleMessageRole.ASSISTANT, content=""
    )
    (
        resolution,
        turn_context,
    ) = await controller._capture_and_resolve_turn_execution_context(session.id)
    try:
        await controller._stream_assistant_response_inner(
            resolution=resolution,
            provider_messages=[{"role": "user", "content": "automatic work"}],
            assistant_message_id=assistant.id,
            turn_context=turn_context,
            work_origin=WorkOrigin.AUTOMATIC,
            work_chain_id=chain,
        )
        assert controller.run_state.status is ConsoleRunStatus.BLOCKED
        assert controller.provider_gateway.calls == 0
        assert len(captured) == 1
        with pytest.raises(sqlite3.ProgrammingError, match="closed"):
            sqlite3.Connection.in_transaction.__get__(captured[0])
    finally:
        await controller.shutdown()
        database.close()
        store.persistence.db.close()
