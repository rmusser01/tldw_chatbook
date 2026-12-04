"""Upstream held service caches retain the backup borrower lifetime contract."""

import sqlite3
import threading
import time
from contextlib import closing

import pytest

from tldw_chatbook.Backup_Recovery import storage_admission as storage
from tldw_chatbook.Backup_Recovery.participants import (
    core_operation,
    retire_current_thread_caches,
)
from tldw_chatbook.DB.private_sqlite import connect_private_sqlite
from Tests.Backup_Recovery.test_participant_lifetimes import local_root as _local_root
from Tests.conftest import _StorageLeaseGuard

local_root = _local_root


def _refuse_live_leases():
    """A pause drains every live lease in the process, not only this test's."""
    if leases := _StorageLeaseGuard._live():
        where = sorted(_StorageLeaseGuard._describe(lease) for lease in leases)
        pytest.fail(
            f"{len(where)} storage lease(s) left live by earlier work in this "
            f"process: {where}",
            pytrace=False,
        )


@pytest.fixture(autouse=True)
def no_live_lease():
    """Fail at setup, naming the leases, where a drain would only time out."""
    _refuse_live_leases()


def test_setup_names_a_lease_left_live(tmp_path, local_root):
    path = tmp_path / "left.sqlite"
    with closing(connect_private_sqlite("db.base", path)):
        with pytest.raises(pytest.fail.Exception, match="1 storage lease") as refusal:
            _refuse_live_leases()
    assert str(path) in str(refusal.value)
    _refuse_live_leases()


@pytest.fixture(params=["writing", "research", "events", "notes_device"])
def held_service(request, tmp_path, local_root):
    path = tmp_path / "held.sqlite"
    if request.param == "writing":
        from tldw_chatbook.Writing_Interop.local_writing_service import LocalWritingService

        owner = LocalWritingService(path)
        getter = owner._connect
    elif request.param == "research":
        from tldw_chatbook.Research_Interop.local_research_service import LocalResearchService

        owner = LocalResearchService(path)
        getter = owner._connect
    elif request.param == "events":
        from tldw_chatbook.Notifications.event_state_repository import EventStateRepository

        owner = EventStateRepository(path)
        getter = owner._held_connection
    else:
        from tldw_chatbook.Notes.notes_device_state_store import NotesDeviceStateStore

        owner = NotesDeviceStateStore(path)
        getter = owner._get_connection
    try:
        yield owner, getter
    finally:
        owner.close()


def test_current_thread_cache_retires_and_reopens(held_service):
    _owner, get = held_service
    connection = get()
    pause = storage._begin_local_pause()
    try:
        retire_current_thread_caches(pause)
        with pytest.raises(sqlite3.ProgrammingError, match="closed"):
            connection.execute("SELECT 1")
        assert pause.drain(time.monotonic() + 1)
    finally:
        pause.resume()
    reopened = get()
    assert reopened is not connection
    assert reopened.execute("SELECT 1").fetchone()[0] == 1


@pytest.mark.parametrize("borrower", ["transaction", "operation"])
def test_admitted_borrower_defers_cache_retirement(held_service, borrower):
    owner, get = held_service
    connection = get()
    operation = pause = None
    try:
        if borrower == "operation":
            operation = core_operation(owner)
            operation.__enter__()
        else:
            connection.execute("BEGIN")
        pause = storage._begin_local_pause()
        retire_current_thread_caches(pause)
        assert connection.execute("SELECT 1").fetchone()[0] == 1
        assert not pause.drain(time.monotonic())
        if operation is not None:
            operation.__exit__(None, None, None)
            operation = None
        else:
            connection.rollback()
        retire_current_thread_caches(pause)
        assert pause.drain(time.monotonic() + 1)
    finally:
        if operation is not None:
            operation.__exit__(None, None, None)
        if pause is not None:
            pause.resume()


def test_foreign_thread_cache_remains_owned_by_its_worker(held_service):
    _owner, get = held_service
    entered, release = threading.Event(), threading.Event()
    failures = []

    def worker():
        try:
            with closing(get()) as connection:
                entered.set()
                assert release.wait(5)
                assert connection.execute("SELECT 1").fetchone()[0] == 1
        except BaseException as error:
            failures.append(error)

    thread = threading.Thread(target=worker)
    pause = None
    thread.start()
    try:
        assert entered.wait(5)
        pause = storage._begin_local_pause()
        retire_current_thread_caches(pause)
        assert not pause.drain(time.monotonic())
        release.set()
        thread.join(5)
        assert not failures
        assert not thread.is_alive()
        assert pause.drain(time.monotonic() + 1)
    finally:
        release.set()
        thread.join(5)
        if pause is not None:
            pause.resume()
