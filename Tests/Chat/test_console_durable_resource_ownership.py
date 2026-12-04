"""Finite Console test creators retire without closing native borrowers."""

import asyncio
import sqlite3
import threading

import pytest

from Tests.Chat.test_console_first_send_atomicity import _controller
from Tests.fixtures.console_durable_resources import console_database_owners
from tldw_chatbook.DB.base_db import operation_owned_connection
from tldw_chatbook.DB.ChaChaNotes_DB import CharactersRAGDB


def _assert_closed(connection):
    with pytest.raises(sqlite3.ProgrammingError, match="closed"):
        sqlite3.Connection.in_transaction.__get__(connection)


@pytest.mark.asyncio
async def test_original_test_creator_and_controller_retire_after_body_failure(
    tmp_path, monkeypatch
):
    with pytest.raises(RuntimeError, match="test body failed"):
        async with console_database_owners(monkeypatch, tmp_path):
            database, _store, controller, _gateway = _controller(tmp_path)
            connection = database.get_connection()
            raise RuntimeError("test body failed")
    _assert_closed(connection)
    assert database.registered_connection_count() == 0
    assert controller._disposed


@pytest.mark.asyncio
async def test_preexisting_shared_native_borrower_remains_live(tmp_path, monkeypatch):
    borrowed = CharactersRAGDB(tmp_path / "shared.sqlite", client_id="borrowed")
    native = borrowed.get_connection()
    try:
        async with console_database_owners(monkeypatch, tmp_path):
            owned = CharactersRAGDB(tmp_path / "shared.sqlite", client_id="owned")
            owned_native = owned.get_connection()
        _assert_closed(owned_native)
        assert native.execute("SELECT 1").fetchone()[0] == 1
        assert borrowed.registered_connection_count() == 1
    finally:
        borrowed.close()


@pytest.mark.asyncio
async def test_foreign_native_handle_refusal_preserves_owner_and_cleans_unrelated(
    tmp_path, monkeypatch
):
    entered, release, retired = threading.Event(), threading.Event(), threading.Event()
    native = []
    thread = None
    blocked = safe = None
    try:
        with pytest.raises(AssertionError, match="worker-owned handles"):
            async with console_database_owners(monkeypatch, tmp_path):
                blocked = CharactersRAGDB(
                    tmp_path / "blocked.sqlite", client_id="blocked"
                )
                creator = blocked.get_connection()
                safe = CharactersRAGDB(tmp_path / "safe.sqlite", client_id="safe")
                safe_native = safe.get_connection()

                def worker():
                    with operation_owned_connection(blocked):
                        native.append(blocked.get_connection())
                        entered.set()
                        assert release.wait(5)
                    retired.set()

                thread = threading.Thread(target=worker)
                thread.start()
                assert await asyncio.to_thread(entered.wait, 5)
        _assert_closed(safe_native)
        assert creator.execute("SELECT 1").fetchone()[0] == 1
        assert blocked.registered_connection_count() == 2
    finally:
        release.set()
        if thread is not None:
            await asyncio.to_thread(thread.join, 5)
            assert not thread.is_alive()
            assert retired.is_set()
            _assert_closed(native[0])
        if blocked is not None:
            blocked.close()
        if safe is not None:
            safe.close()


@pytest.mark.asyncio
async def test_controller_drain_failure_leaves_its_creator_live_only(
    tmp_path, monkeypatch
):
    database = None
    shutdown = None
    try:
        with pytest.raises(RuntimeError, match="shutdown failed"):
            async with console_database_owners(monkeypatch, tmp_path):
                database, _store, controller, _gateway = _controller(tmp_path)
                shutdown = controller.shutdown
                connection = database.get_connection()
                safe = CharactersRAGDB(tmp_path / "safe.sqlite", client_id="safe")
                safe_native = safe.get_connection()

                async def failed_shutdown():
                    raise RuntimeError("shutdown failed")

                monkeypatch.setattr(controller, "shutdown", failed_shutdown)
        _assert_closed(safe_native)
        assert connection.execute("SELECT 1").fetchone()[0] == 1
    finally:
        if shutdown is not None:
            await shutdown()
        if database is not None:
            database.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("boundary", ["cas", "reconcile"])
async def test_original_thread_test_failure_retires_worker_before_creator(
    tmp_path, monkeypatch, boundary
):
    from Tests.Chat import test_console_dispatch_recovery as original_tests
    from tldw_chatbook.Chat.console_chat_store import ConsoleChatStore

    natives, threads = [], set()
    creator = threading.current_thread()
    get = CharactersRAGDB.get_connection

    def observed_get(owner):
        native = get(owner)
        if threading.current_thread() is not creator:
            natives.append(native)
            threads.add(threading.current_thread())
        return native

    monkeypatch.setattr(CharactersRAGDB, "get_connection", observed_get)
    if boundary == "cas":
        eligibility = ConsoleChatStore.fork_eligibility

        def failed_eligibility(*args, **kwargs):
            eligibility(*args, **kwargs)
            raise RuntimeError("original test body failed")

        monkeypatch.setattr(ConsoleChatStore, "fork_eligibility", failed_eligibility)
        run_test = original_tests.test_dispatch_retry_cas_gap_rejects_fork_until_runtime_owner_is_published
    else:
        start = original_tests._start
        calls = 0

        def failed_second_start(*args, **kwargs):
            nonlocal calls
            result = start(*args, **kwargs)
            calls += 1
            if calls == 2:
                raise RuntimeError("original test body failed")
            return result

        monkeypatch.setattr(original_tests, "_start", failed_second_start)
        run_test = original_tests.test_dispatch_reconcile_read_apply_is_atomic_with_new_durable_publish
    async with console_database_owners(monkeypatch, tmp_path):
        with pytest.raises(RuntimeError, match="original test body failed"):
            run_test(tmp_path, monkeypatch)
        assert natives and threads
        assert all(not thread.is_alive() for thread in threads)
        for native in natives:
            _assert_closed(native)


@pytest.mark.asyncio
async def test_first_join_timeout_still_attempts_every_started_recovery_thread(
    tmp_path, monkeypatch
):
    from Tests.Chat import test_console_dispatch_recovery as original_tests
    from tldw_chatbook.Chat.console_chat_store import ConsoleChatStore

    threads, joined = {}, []
    release = threading.Event()
    init_thread = threading.Thread.__init__
    join_thread = threading.Thread.join
    close = CharactersRAGDB.close_connection
    publish = ConsoleChatStore.publish_durable_dispatch_checkpoint

    def observed_thread(thread, *args, **kwargs):
        init_thread(thread, *args, **kwargs)
        target = kwargs.get("target")
        if getattr(target, "__name__", "") in {
            "reconcile_runtime",
            "publish_new_owner",
        }:
            threads[target.__name__] = thread

    def observed_join(thread, timeout=None):
        if thread in threads.values():
            joined.append(thread)
            return join_thread(thread, 0.05)
        return join_thread(thread, timeout)

    def held_native_close(owner):
        if threading.current_thread() is threads.get("reconcile_runtime"):
            assert release.wait(5)
        return close(owner)

    def held_publish(*args, **kwargs):
        result = publish(*args, **kwargs)
        if threading.current_thread() is threads.get("publish_new_owner"):
            assert release.wait(5)
        return result

    monkeypatch.setattr(threading.Thread, "__init__", observed_thread)
    monkeypatch.setattr(threading.Thread, "join", observed_join)
    monkeypatch.setattr(CharactersRAGDB, "close_connection", held_native_close)
    monkeypatch.setattr(
        ConsoleChatStore, "publish_durable_dispatch_checkpoint", held_publish
    )
    async with console_database_owners(monkeypatch, tmp_path):
        try:
            with pytest.raises((AssertionError, ExceptionGroup)):
                original_tests.test_dispatch_reconcile_read_apply_is_atomic_with_new_durable_publish(
                    tmp_path, monkeypatch
                )
            assert set(threads) == {"reconcile_runtime", "publish_new_owner"}
            assert set(joined) == set(threads.values())
            assert all(thread.is_alive() for thread in threads.values())
        finally:
            release.set()
            for thread in threads.values():
                join_thread(thread, 5)
                assert not thread.is_alive()
