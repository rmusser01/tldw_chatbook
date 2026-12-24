"""TASK-40608 D1: on Windows an owned call keeps its Console handle open.

Opening a private SQLite connection on Windows re-verifies the folder chain and
the database's sidecar files with native handles, so an owned call that opened
and closed one per call paid that every time. The handle now stays in its
worker thread's cache. ``retire_held_connections`` closes the idle ones at a
local pause, at app quit, in ``close_settled_core_cache``, in the Console's
``retire_agent_runs_db`` and when the agent settings panel is left; a handle
whose store object is gone is closed the next time any handle is held. POSIX
keeps the per-call close.
"""

from __future__ import annotations

import os
import sqlite3
import threading
from concurrent.futures import ThreadPoolExecutor

import pytest

from Tests.agent_runs_owner import owned_agent_runs_db
from tldw_chatbook.Backup_Recovery import storage_admission as storage
from tldw_chatbook.Backup_Recovery.participants import close_settled_core_cache
from tldw_chatbook.Backup_Recovery import held_connections
from tldw_chatbook.Backup_Recovery.held_connections import (
    held_connection_count,
    retire_held_connections,
)
from tldw_chatbook.DB.base_db import operation_owned_connection
from tldw_chatbook.DB.ChaChaNotes_DB import CharactersRAGDB
from tldw_chatbook.DB.Library_Collections_DB import LibraryCollectionsDB
from tldw_chatbook.DB.Workspace_DB import WorkspaceDB

pytestmark = pytest.mark.bootstrap_profile

windows_only = pytest.mark.skipif(os.name != "nt", reason="handles are held on Windows only")


def _connection(db):
    return db.get_connection() if type(db) is CharactersRAGDB else db._held_connection()


def _close(db):
    retire_held_connections(db)
    if type(db) is CharactersRAGDB:
        db.close_connection()
    else:
        db.close()


def _closed(connection) -> bool:
    try:
        connection.execute("SELECT 1")
    except sqlite3.ProgrammingError:
        return True
    return False


@pytest.fixture(autouse=True)
def no_held_connections_leak(monkeypatch):
    """Every test starts and ends with no held handle from another test.

    Holding is off under pytest by default (``held_connections._holding``);
    these tests select the app's rule through its environment override.
    """
    monkeypatch.setenv(held_connections.HOLD_ENVIRONMENT_VARIABLE, "1")
    assert retire_held_connections()
    yield
    assert retire_held_connections(), "a held handle was still in use at teardown"
    assert held_connection_count() == 0


@windows_only
@pytest.mark.parametrize(
    "database_type",
    [CharactersRAGDB, pytest.param(owned_agent_runs_db, id="AgentRunsDB"), WorkspaceDB],
)
def test_an_owned_call_keeps_its_handle_and_the_next_call_reuses_it(
    tmp_path, database_type
):
    db = database_type(tmp_path / "held.sqlite", "held")
    _close(db)

    def call():
        with operation_owned_connection(db):
            connection = _connection(db)
            assert connection.execute("SELECT 1").fetchone()[0] == 1
            return connection

    try:
        with ThreadPoolExecutor(max_workers=1) as executor:
            first = executor.submit(call).result(timeout=20)
            assert not _closed(first)
            assert held_connection_count() == 1
            second = executor.submit(call).result(timeout=20)
            assert second is first, "the second owned call opened a new handle"
            assert held_connection_count() == 1
            assert retire_held_connections(db)
            assert _closed(first)
            third = executor.submit(call).result(timeout=20)
            assert third is not first and not _closed(third)
    finally:
        _close(db)


@pytest.mark.skipif(os.name == "nt", reason="the per-call close is the POSIX contract")
def test_posix_still_closes_the_handle_an_owned_call_opened(tmp_path):
    db = WorkspaceDB(tmp_path / "posix.sqlite", "posix")
    db.close()

    def call():
        with operation_owned_connection(db):
            return db._held_connection()

    with ThreadPoolExecutor(max_workers=1) as executor:
        connection = executor.submit(call).result(timeout=20)
    assert _closed(connection)
    assert held_connection_count() == 0


@windows_only
def test_other_stores_and_memory_stores_keep_the_per_call_close(tmp_path):
    collections = LibraryCollectionsDB(tmp_path / "collections.sqlite", "per-call")
    collections.close()

    def call():
        with operation_owned_connection(collections):
            return collections._held_connection()

    with ThreadPoolExecutor(max_workers=1) as executor:
        connection = executor.submit(call).result(timeout=20)
    assert _closed(connection)
    assert held_connection_count() == 0


@windows_only
def test_a_handle_in_use_is_not_retired(tmp_path):
    db = WorkspaceDB(tmp_path / "busy.sqlite", "busy")
    db.close()
    entered, release = threading.Event(), threading.Event()
    seen = {}

    def first_call():
        with operation_owned_connection(db):
            seen["connection"] = db._held_connection()

    def running_call():
        with operation_owned_connection(db):
            entered.set()
            assert release.wait(20)
            return db._held_connection().execute("SELECT 1").fetchone()[0]

    def open_transaction():
        seen["connection"].execute("BEGIN")

    def roll_back():
        seen["connection"].rollback()

    try:
        with ThreadPoolExecutor(max_workers=1) as executor:
            executor.submit(first_call).result(timeout=20)
            future = executor.submit(running_call)
            assert entered.wait(20)
            assert not retire_held_connections(db), "closed under a running owned call"
            assert not _closed(seen["connection"])
            release.set()
            assert future.result(timeout=20) == 1

            executor.submit(open_transaction).result(timeout=20)
            assert not retire_held_connections(db), "closed inside a transaction"
            executor.submit(roll_back).result(timeout=20)
            assert retire_held_connections(db)
            assert _closed(seen["connection"])
    finally:
        release.set()
        _close(db)


@windows_only
def test_a_handle_whose_worker_thread_ended_is_closed_by_the_next_hold(tmp_path):
    db = WorkspaceDB(tmp_path / "ended.sqlite", "ended")
    db.close()
    seen = []

    def call():
        with operation_owned_connection(db):
            seen.append(db._held_connection())

    try:
        worker = threading.Thread(target=call)
        worker.start()
        worker.join(20)
        assert held_connection_count() == 1 and not _closed(seen[0])
        with ThreadPoolExecutor(max_workers=1) as executor:
            executor.submit(call).result(timeout=20)
            assert _closed(seen[0]), "the ended worker's handle stayed open"
            assert held_connection_count() == 1
    finally:
        _close(db)


@windows_only
@pytest.mark.parametrize(
    "database_type",
    [CharactersRAGDB, pytest.param(owned_agent_runs_db, id="AgentRunsDB"), WorkspaceDB],
)
def test_a_handle_whose_store_was_dropped_is_closed_by_the_next_hold(
    tmp_path, database_type
):
    """A store nothing refers to any more cannot leave a handle open for good.

    A settings panel makes its own store, runs owned calls on pool threads and
    drops the store. The pool threads live on, so the "worker ended" sweep
    never reached those handles: each stayed open with its storage lease until
    the next pause or quit and counted toward the cap.
    """
    import gc

    seen = []

    def call(db):
        with operation_owned_connection(db):
            seen.append(_connection(db))

    with ThreadPoolExecutor(max_workers=1) as executor:
        dropped = database_type(tmp_path / "dropped.sqlite", "dropped")
        _close(dropped)
        executor.submit(call, dropped).result(timeout=20)
        assert held_connection_count() == 1 and not _closed(seen[0])
        del dropped
        gc.collect()
        other = WorkspaceDB(tmp_path / "other.sqlite", "other")
        other.close()
        try:
            executor.submit(call, other).result(timeout=20)
            assert _closed(seen[0]), "the dropped store's handle stayed open"
            assert held_connection_count() == 1
        finally:
            _close(other)


@windows_only
def test_a_handle_left_inside_a_transaction_is_not_held(tmp_path):
    """The per-call close rolls an abandoned transaction back; holding would not.

    A held handle inside a transaction is never retired, so it would also
    block every later pause drain until its thread ended.
    """
    db = WorkspaceDB(tmp_path / "abandoned.sqlite", "abandoned")
    db.close()
    seen = {}

    def call():
        with operation_owned_connection(db):
            seen["connection"] = db._held_connection()
            seen["connection"].execute("BEGIN")

    try:
        with ThreadPoolExecutor(max_workers=1) as executor:
            executor.submit(call).result(timeout=20)
        assert _closed(seen["connection"]), "a handle inside a transaction was held"
        assert held_connection_count() == 0
    finally:
        _close(db)


@windows_only
def test_a_counted_operation_keeps_its_handle_from_being_retired(tmp_path):
    """A plain (not owned) operation running on the handle's thread is use too."""
    from tldw_chatbook.Backup_Recovery.participants import core_operation

    db = WorkspaceDB(tmp_path / "counted.sqlite", "counted")
    db.close()
    entered, release = threading.Event(), threading.Event()
    seen = {}

    def first_call():
        with operation_owned_connection(db):
            seen["connection"] = db._held_connection()

    def counted_operation():
        with core_operation(db):
            entered.set()
            assert release.wait(20)
            return seen["connection"].execute("SELECT 1").fetchone()[0]

    try:
        with ThreadPoolExecutor(max_workers=1) as executor:
            executor.submit(first_call).result(timeout=20)
            future = executor.submit(counted_operation)
            assert entered.wait(20)
            assert not retire_held_connections(db), "closed under a counted operation"
            assert not _closed(seen["connection"])
            release.set()
            assert future.result(timeout=20) == 1
            assert retire_held_connections(db)
            assert _closed(seen["connection"])
    finally:
        release.set()
        _close(db)


@windows_only
def test_a_handle_with_an_open_cursor_reservation_is_not_retired(tmp_path):
    """A cursor that still reserves the connection is use too."""
    db = CharactersRAGDB(tmp_path / "cursor.sqlite", "cursor")
    _close(db)
    seen = {}

    def first_call():
        with operation_owned_connection(db):
            seen["connection"] = db.get_connection()

    def reserve():
        seen["token"] = seen["connection"]._begin_cursor_use()

    def release():
        seen["connection"]._end_cursor_use(seen["token"])

    try:
        with ThreadPoolExecutor(max_workers=1) as executor:
            executor.submit(first_call).result(timeout=20)
            executor.submit(reserve).result(timeout=20)
            assert seen["token"] is not None, "the control: a reservation exists"
            assert not retire_held_connections(db), "closed under a cursor reservation"
            assert not _closed(seen["connection"])
            executor.submit(release).result(timeout=20)
            assert retire_held_connections(db)
            assert _closed(seen["connection"])
    finally:
        _close(db)


@windows_only
def test_a_new_operation_is_refused_while_its_threads_handle_is_being_closed(
    tmp_path, monkeypatch
):
    """Finding a handle idle and closing it are one step for its thread.

    At quit and at an owner's close no pause refuses new operations. One that
    started on the handle's thread between the idle test and the close used a
    handle that was closed under it. The thread is now reserved as retiring
    for the close, which is the refusal an owner's own close already gives.
    """
    from tldw_chatbook.Backup_Recovery.bootstrap import RecoveryRequired
    from tldw_chatbook.Backup_Recovery.participants import core_operation

    db = WorkspaceDB(tmp_path / "closing.sqlite", "closing")
    db.close()
    seen, observed = {}, {}

    def call():
        with operation_owned_connection(db):
            seen["connection"] = db._held_connection()
            seen["thread"] = threading.current_thread()

    def late_operation():
        try:
            with core_operation(db):
                return "admitted"
        except RecoveryRequired as error:
            return str(error)

    real_close = held_connections._close_held

    try:
        with ThreadPoolExecutor(max_workers=1) as executor:

            def closing(connection, owner):
                participant = owner._maintenance_participant
                with storage._lock:
                    observed["reserved"] = seen["thread"] in participant.retiring_threads
                observed["late"] = executor.submit(late_operation).result(timeout=20)
                return real_close(connection, owner)

            executor.submit(call).result(timeout=20)
            monkeypatch.setattr(held_connections, "_close_held", closing)
            assert retire_held_connections(db)
            monkeypatch.setattr(held_connections, "_close_held", real_close)
            assert observed == {"reserved": True, "late": "core_connection_retiring"}
            assert _closed(seen["connection"])
            with storage._lock:
                assert not db._maintenance_participant.retiring_threads
            assert executor.submit(late_operation).result(timeout=20) == "admitted"
    finally:
        _close(db)


@windows_only
def test_quitting_the_app_closes_idle_held_handles(tmp_path):
    """The quit path retires what owned calls left open on worker threads."""
    import asyncio
    from types import SimpleNamespace

    from tldw_chatbook.app_sqlite_retirement import retire_app_sqlite_handles

    db = WorkspaceDB(tmp_path / "quit.sqlite", "quit")
    db.close()
    seen = {}

    def call():
        with operation_owned_connection(db):
            seen["connection"] = db._held_connection()

    try:
        with ThreadPoolExecutor(max_workers=1) as executor:
            executor.submit(call).result(timeout=20)
            assert held_connection_count() == 1
            asyncio.run(retire_app_sqlite_handles(SimpleNamespace()))
            assert _closed(seen["connection"]), "quit left an idle held handle open"
            assert held_connection_count() == 0
    finally:
        _close(db)


@windows_only
def test_the_agent_settings_panel_closes_what_its_workers_left_open(tmp_path):
    """Leaving the panel closes its store's handles on the pool threads too.

    Its unmount closes the UI thread's own connection. The handles its owned
    calls opened on pool threads are held on Windows, and nothing else closes
    them promptly once the panel has dropped its store.
    """
    import time

    from tldw_chatbook.Widgets.settings_agents_panel import close_owned_runs_db

    db = owned_agent_runs_db(tmp_path / "agent_runs.db", reconcile_on_init=False)
    seen = {}

    def call():
        with operation_owned_connection(db):
            seen["connection"] = db._held_connection()

    with ThreadPoolExecutor(max_workers=1) as executor:
        executor.submit(call).result(timeout=20)
        assert held_connection_count() == 1 and not _closed(seen["connection"])
        close_owned_runs_db(db)
        deadline = time.monotonic() + 20
        while held_connection_count() and time.monotonic() < deadline:
            time.sleep(0.01)
        assert _closed(seen["connection"]), "the pool thread's handle stayed open"
        assert held_connection_count() == 0


@windows_only
def test_the_cap_falls_back_to_the_per_call_close(tmp_path, monkeypatch):
    monkeypatch.setattr(held_connections, "_HELD_CONNECTIONS_MAX", 0)
    db = WorkspaceDB(tmp_path / "cap.sqlite", "cap")
    db.close()

    def call():
        with operation_owned_connection(db):
            return db._held_connection()

    with ThreadPoolExecutor(max_workers=1) as executor:
        connection = executor.submit(call).result(timeout=20)
    assert _closed(connection)
    assert held_connection_count() == 0


@windows_only
def test_a_local_pause_closes_idle_held_handles_and_then_drains(tmp_path):
    import asyncio
    import time

    from tldw_chatbook.Backup_Recovery.participants import retire_current_thread_caches

    db = WorkspaceDB(tmp_path / "pause.sqlite", "pause")
    db.close()
    seen = {}

    def call():
        with operation_owned_connection(db):
            seen["connection"] = db._held_connection()

    async def pause_and_drain():
        pause = storage._begin_local_pause()
        try:
            assert not pause.drain(time.monotonic()), "a held handle must block the drain"
            retire_current_thread_caches(pause)
            assert _closed(seen["connection"])
            assert pause.drain(time.monotonic() + 5)
        finally:
            pause.resume()

    try:
        with ThreadPoolExecutor(max_workers=1) as executor:
            executor.submit(call).result(timeout=20)
            assert not _closed(seen["connection"])
            asyncio.run(pause_and_drain())
            # After resume the worker opens a fresh handle.
            executor.submit(call).result(timeout=20)
            assert not _closed(seen["connection"])
    finally:
        _close(db)


@windows_only
def test_no_handle_is_held_once_storage_is_paused(tmp_path):
    import time

    db = WorkspaceDB(tmp_path / "paused.sqlite", "paused")
    connection = db._held_connection()
    pause = storage._begin_local_pause()
    try:
        assert not held_connections.hold_operation_connection(db, connection)
        assert held_connection_count() == 0
    finally:
        db.close()
        assert pause.drain(time.monotonic() + 5)
        pause.resume()


@windows_only
def test_the_owner_close_retires_held_handles_first(tmp_path):
    db = WorkspaceDB(tmp_path / "owner-close.sqlite", "owner-close")
    db.close()
    seen = {}

    def call():
        with operation_owned_connection(db):
            seen["connection"] = db._held_connection()

    with ThreadPoolExecutor(max_workers=1) as executor:
        executor.submit(call).result(timeout=20)
        assert not _closed(seen["connection"])
        assert close_settled_core_cache(db)
        assert _closed(seen["connection"])
        assert held_connection_count() == 0


@windows_only
def test_the_project_index_accepts_a_held_registry_handle(tmp_path):
    """Its per-operation close proof must not refuse a handle held on purpose.

    Before this the first index operation on a worker without a cached handle
    raised ``index_registry_retirement_unproven``, which refused every later
    index operation and failed the app's shutdown.
    """
    from tldw_chatbook.Backup_Recovery.held_connections import is_held_connection
    from tldw_chatbook.Workspaces.project_index.runtime import (
        project_index_registry_connections,
    )

    db = WorkspaceDB(tmp_path / "index-registry.sqlite", "index-registry")
    db.close()
    seen = {}

    def operation():
        with project_index_registry_connections(db):
            seen["connection"] = db._held_connection()
            seen["connection"].execute("SELECT 1").fetchone()

    try:
        with ThreadPoolExecutor(max_workers=1) as executor:
            executor.submit(operation).result(timeout=20)
            assert is_held_connection(seen["connection"])
            executor.submit(operation).result(timeout=20)  # reuses it, still no refusal
            assert retire_held_connections(db)
            assert not is_held_connection(seen["connection"])
    finally:
        _close(db)


@pytest.mark.parametrize(
    ("pinned", "override", "under_pytest", "expected_on_windows"),
    [
        (None, None, False, True),  # the app
        (None, None, True, False),  # the suite's default
        (None, "1", True, True),
        (None, "true", True, True),
        (None, "0", False, False),
        (None, "false", False, False),
        (None, "", False, False),
        (True, "0", True, True),
        (False, "1", False, False),
    ],
)
def test_holding_is_the_app_default_and_off_under_pytest(
    monkeypatch, pinned, override, under_pytest, expected_on_windows
):
    """The app holds on Windows; the suite does not unless a test asks.

    Most tests of a finite operation pin the per-call close and lease
    release. With handles held, 68 of them failed on Windows only in the
    first 324 files compared with dev (2026-11-22).
    """
    monkeypatch.setattr(held_connections, "_HOLD_OPERATION_CONNECTIONS", pinned)
    if override is None:
        monkeypatch.delenv(held_connections.HOLD_ENVIRONMENT_VARIABLE, raising=False)
    else:
        monkeypatch.setenv(held_connections.HOLD_ENVIRONMENT_VARIABLE, override)
    if under_pytest:
        monkeypatch.setenv("PYTEST_CURRENT_TEST", "a test")
    else:
        monkeypatch.delenv("PYTEST_CURRENT_TEST", raising=False)
    expected = pinned if pinned is not None else expected_on_windows and os.name == "nt"
    assert held_connections._holding() is expected


def test_a_failed_entry_does_not_leave_the_thread_marked_inside_a_call(
    tmp_path, monkeypatch
):
    """An owned call that fails while entering is not a call still running.

    The thread's "inside a call on this store" mark was set before the entry
    was recorded, outside the ``try``. A failure there left the mark, and
    every later owned call on that store and thread ran as a nested one: its
    new handle was never retired or held.
    """
    from tldw_chatbook.Backup_Recovery import participants
    from tldw_chatbook.DB import base_db

    db = WorkspaceDB(tmp_path / "entry.sqlite", "entry")
    try:

        def broken(database):
            raise RuntimeError("entry failed")

        with monkeypatch.context() as failing:
            failing.setattr(participants, "owned_call_entered", broken)
            with pytest.raises(RuntimeError, match="entry failed"):
                with operation_owned_connection(db):
                    pass
        assert id(db) not in getattr(base_db._OPERATION_OWNERS, "ids", set())
    finally:
        db.close()


def test_the_project_index_still_proves_a_per_call_close(tmp_path, monkeypatch):
    """With handles not held, the original close proof is unchanged."""
    from tldw_chatbook.Workspaces.project_index.runtime import (
        project_index_registry_connections,
    )

    monkeypatch.setattr(held_connections, "_HOLD_OPERATION_CONNECTIONS", False)
    db = WorkspaceDB(tmp_path / "index-proof.sqlite", "index-proof")
    db.close()
    seen = {}

    def operation():
        with project_index_registry_connections(db):
            seen["connection"] = db._held_connection()

    with ThreadPoolExecutor(max_workers=1) as executor:
        executor.submit(operation).result(timeout=20)
    assert _closed(seen["connection"])
    assert held_connection_count() == 0


@windows_only
def test_a_handle_whose_thread_is_already_retiring_is_left_open(tmp_path):
    """The fifth busy rule: an owner's own close holds the reservation, so the handle is not ours to close."""
    db = WorkspaceDB(tmp_path / "retiring.sqlite", "retiring")
    db.close()
    seen = {}

    def call():
        with operation_owned_connection(db):
            seen["connection"] = db._held_connection()
            seen["thread"] = threading.current_thread()

    try:
        with ThreadPoolExecutor(max_workers=1) as executor:
            executor.submit(call).result(timeout=20)
            retiring = db._maintenance_participant.retiring_threads
            with storage._lock:
                retiring.add(seen["thread"])
            try:
                assert retire_held_connections(db) is False
                assert not _closed(seen["connection"]), "a handle its own thread is closing was closed"
                assert held_connection_count() == 1
                with storage._lock:
                    assert seen["thread"] in retiring, "another close's reservation was released"
            finally:
                with storage._changed:
                    retiring.discard(seen["thread"])
                    storage._changed.notify_all()
            assert retire_held_connections(db) is True
            assert _closed(seen["connection"])
    finally:
        _close(db)


@windows_only
def test_no_reservation_is_taken_while_storage_is_paused(tmp_path, monkeypatch):
    """The pause's own thread: the pause refuses new operations itself, with the reason callers retry on."""
    import time

    db = WorkspaceDB(tmp_path / "paused.sqlite", "paused")
    db.close()
    seen, observed = {}, {}

    def call():
        with operation_owned_connection(db):
            seen["connection"] = db._held_connection()
            seen["thread"] = threading.current_thread()

    real_close = held_connections._close_held

    def closing(connection, owner):
        with storage._lock:
            observed["reserved"] = seen["thread"] in owner._maintenance_participant.retiring_threads
        return real_close(connection, owner)

    try:
        with ThreadPoolExecutor(max_workers=1) as executor:
            executor.submit(call).result(timeout=20)
            pause = storage._begin_local_pause()
            try:
                monkeypatch.setattr(held_connections, "_close_held", closing)
                assert retire_held_connections(db) is True
                monkeypatch.setattr(held_connections, "_close_held", real_close)
                assert observed == {"reserved": False}
                assert _closed(seen["connection"])
                assert pause.drain(time.monotonic() + 5)
            finally:
                pause.resume()
    finally:
        _close(db)


def test_a_handle_whose_store_is_gone_leaves_the_registry_it_joined():
    """The fallback of ``_close_held``: only a handle that carries its registry can leave it."""

    class Registry:
        def __init__(self):
            self.left = []

        def unregister(self, connection):
            self.left.append(connection)

    class Joined(sqlite3.Connection):
        _quiescence_registry = None

    registry = Registry()
    joined = sqlite3.connect(":memory:", factory=Joined)
    joined._quiescence_registry = registry
    assert held_connections._close_held(joined, None) is True
    assert registry.left == [joined] and _closed(joined)

    plain = sqlite3.connect(":memory:")
    assert held_connections._close_held(plain, None) is True
    assert _closed(plain) and registry.left == [joined]


def test_asking_whether_a_handle_is_held_never_waits_for_a_retire():
    """The event loop and the UI thread ask before handing a retire to a thread."""
    import inspect

    from tldw_chatbook.Chat import console_activity_receipts
    from tldw_chatbook.Widgets import settings_agents_panel

    holding, release = threading.Event(), threading.Event()

    def hold_the_lock():
        with held_connections._HELD_LOCK:
            holding.set()
            release.wait(30)

    holder = threading.Thread(target=hold_the_lock, name="test-held-lock", daemon=True)
    holder.start()
    try:
        assert holding.wait(20)
        with ThreadPoolExecutor(max_workers=1) as executor:
            assert executor.submit(held_connections.any_held_connection).result(timeout=10) is False
    finally:
        release.set()
        holder.join(20)
    for module in (console_activity_receipts, settings_agents_panel):
        source = inspect.getsource(module)
        assert "any_held_connection" in source and "held_connection_count" not in source, module.__name__


@windows_only
def test_a_retire_on_another_thread_reserves_even_while_storage_is_paused(tmp_path, monkeypatch):
    """Only the pause's own thread can end it: any other retire could see it end while it closes."""
    import time

    db = WorkspaceDB(tmp_path / "paused-elsewhere.sqlite", "paused-elsewhere")
    db.close()
    seen, observed = {}, {}

    def call():
        with operation_owned_connection(db):
            seen["connection"] = db._held_connection()
            seen["thread"] = threading.current_thread()

    real_close = held_connections._close_held

    def closing(connection, owner):
        with storage._lock:
            observed["reserved"] = seen["thread"] in owner._maintenance_participant.retiring_threads
        return real_close(connection, owner)

    try:
        with ThreadPoolExecutor(max_workers=1) as executor, ThreadPoolExecutor(max_workers=1) as elsewhere:
            executor.submit(call).result(timeout=20)
            pause = storage._begin_local_pause()
            try:
                monkeypatch.setattr(held_connections, "_close_held", closing)
                assert elsewhere.submit(retire_held_connections, db).result(timeout=20) is True
                monkeypatch.setattr(held_connections, "_close_held", real_close)
                assert observed == {"reserved": True}
                assert _closed(seen["connection"])
                with storage._lock:
                    assert not db._maintenance_participant.retiring_threads
                assert pause.drain(time.monotonic() + 5)
            finally:
                pause.resume()
    finally:
        _close(db)
