"""TASK-33621.195: the per-reply dispatch lock (owner decision 2026-11-29).

``Utils.instance_lock.KeyedLivenessLocks``, built as the Console store builds
it (``dispatch_lock_directory`` beside the database).

The lock is the liveness signal a second Console window reads before it offers
or claims Retry or Discard. These tests pin its contract on real files and a
real second process: another holder is seen, a dead holder is not, settled
locks leave no file, stale files are reused or removed, and an in-memory
database has its own process-local answer.
"""

from __future__ import annotations

import os
import signal
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from tldw_chatbook.Chat.console_dispatch_repository import (
    CONSOLE_DISPATCH_LOCK_DIRECTORY as LOCK_DIRECTORY_NAME,
    dispatch_lock_directory as lock_directory_for,
)
from tldw_chatbook.Utils.instance_lock import (
    KeyedLivenessLocks,
    keyed_lock_file_name as lock_file_name,
)


def ConsoleDispatchLocks(db) -> KeyedLivenessLocks:  # noqa: N802 -- the window's locks
    """One window's per-reply locks, as the Console store builds them."""
    return KeyedLivenessLocks(lock_directory_for(db), db)

REPLY = "assistant-reply-1"


def _db(tmp_path: Path) -> SimpleNamespace:
    """The two attributes the locks read from a CharactersRAGDB."""
    return SimpleNamespace(is_memory_db=False, db_path=tmp_path / "ChaChaNotes.db")


class _MemoryDB:
    """An in-memory CharactersRAGDB's one attribute the locks read."""

    is_memory_db = True


def _lock_path(tmp_path: Path, reply: str = REPLY) -> Path:
    return tmp_path / LOCK_DIRECTORY_NAME / lock_file_name(reply)


def _files(tmp_path: Path) -> list[str]:
    directory = tmp_path / LOCK_DIRECTORY_NAME
    return sorted(os.listdir(directory)) if directory.exists() else []


def test_the_lock_directory_sits_beside_the_database(tmp_path: Path) -> None:
    assert lock_directory_for(_db(tmp_path)) == tmp_path / LOCK_DIRECTORY_NAME
    assert lock_directory_for(SimpleNamespace(is_memory_db=True)) is None


def test_another_window_sees_the_holder_and_cannot_take_the_lock(tmp_path) -> None:
    db = _db(tmp_path)
    writer, other = ConsoleDispatchLocks(db), ConsoleDispatchLocks(db)

    assert writer.acquire(REPLY) is True
    assert writer.holds(REPLY) and not writer.held_elsewhere(REPLY)
    assert other.held_elsewhere(REPLY) is True
    assert other.acquire(REPLY) is False
    assert not other.holds(REPLY)
    assert _files(tmp_path) == [lock_file_name(REPLY)]

    writer.release(REPLY)

    assert other.held_elsewhere(REPLY) is False
    assert other.acquire(REPLY) is True
    other.release(REPLY)


def test_a_released_lock_leaves_no_file(tmp_path) -> None:
    locks = ConsoleDispatchLocks(_db(tmp_path))
    assert locks.acquire(REPLY)
    assert _lock_path(tmp_path).exists()

    locks.release(REPLY)
    locks.release(REPLY)  # idempotent

    assert _files(tmp_path) == []
    assert locks.held_ids() == ()


def test_a_stale_unlocked_file_is_reused_then_removed(tmp_path) -> None:
    (tmp_path / LOCK_DIRECTORY_NAME).mkdir()
    _lock_path(tmp_path).write_bytes(b"")  # a crashed window's leftover
    locks = ConsoleDispatchLocks(_db(tmp_path))

    assert locks.acquire(REPLY) is True
    assert _files(tmp_path) == [lock_file_name(REPLY)]
    locks.release(REPLY)
    assert _files(tmp_path) == []


def test_a_probe_removes_a_stale_unlocked_file(tmp_path) -> None:
    (tmp_path / LOCK_DIRECTORY_NAME).mkdir()
    _lock_path(tmp_path).write_bytes(b"")

    assert ConsoleDispatchLocks(_db(tmp_path)).held_elsewhere(REPLY) is False
    assert _files(tmp_path) == []


def test_first_use_sweeps_stale_files_but_keeps_held_ones(tmp_path) -> None:
    db = _db(tmp_path)
    holder = ConsoleDispatchLocks(db)
    assert holder.acquire("held-reply")
    (tmp_path / LOCK_DIRECTORY_NAME / lock_file_name("stale-1")).write_bytes(b"")
    (tmp_path / LOCK_DIRECTORY_NAME / lock_file_name("stale-2")).write_bytes(b"")

    sweeper = ConsoleDispatchLocks(db)
    assert sweeper.acquire(REPLY)

    assert _files(tmp_path) == sorted(
        [lock_file_name("held-reply"), lock_file_name(REPLY)]
    )
    sweeper.release(REPLY)
    holder.release("held-reply")
    assert _files(tmp_path) == []


_CHILD = """
import sys, time
import portalocker
handle = open(sys.argv[1], "a+b")
portalocker.lock(handle, portalocker.LockFlags.EXCLUSIVE | portalocker.LockFlags.NON_BLOCKING)
print("locked", flush=True)
time.sleep(120)
"""


@pytest.mark.skipif(os.name == "nt", reason="SIGKILL is the POSIX crash")
def test_a_killed_holder_releases_the_lock(tmp_path) -> None:
    """Another process holds the reply; a SIGKILL ends it as a crash would."""
    path = _lock_path(tmp_path)
    path.parent.mkdir()
    child = subprocess.Popen(
        [sys.executable, "-c", _CHILD, str(path)],
        stdout=subprocess.PIPE,
        text=True,
    )
    try:
        assert child.stdout is not None
        assert child.stdout.readline().strip() == "locked"
        window = ConsoleDispatchLocks(_db(tmp_path))
        assert window.held_elsewhere(REPLY) is True
        assert window.acquire(REPLY) is False

        child.send_signal(signal.SIGKILL)
        child.wait(timeout=10)

        assert window.held_elsewhere(REPLY) is False
        assert _files(tmp_path) == []  # the dead holder's file is gone
        assert window.acquire(REPLY) is True
        window.release(REPLY)
    finally:
        if child.poll() is None:
            child.kill()
            child.wait(timeout=10)
        if child.stdout is not None:
            child.stdout.close()


def test_a_broken_mechanism_fails_open_like_the_instance_lock(tmp_path) -> None:
    """No lock can be taken: act as the holder, never refuse the user."""
    (tmp_path / LOCK_DIRECTORY_NAME).mkdir()
    _lock_path(tmp_path).mkdir()  # a directory where the lock file belongs
    locks = ConsoleDispatchLocks(_db(tmp_path))

    assert locks.acquire(REPLY) is True
    assert locks.holds(REPLY)
    assert ConsoleDispatchLocks(_db(tmp_path)).held_elsewhere(REPLY) is False
    locks.release(REPLY)
    assert not locks.holds(REPLY)


def test_an_in_memory_database_uses_a_process_local_registry(tmp_path) -> None:
    shared = _MemoryDB()
    first, second = ConsoleDispatchLocks(shared), ConsoleDispatchLocks(shared)
    unrelated = ConsoleDispatchLocks(_MemoryDB())

    assert first.directory is None
    assert first.acquire(REPLY) is True
    assert second.held_elsewhere(REPLY) is True
    assert second.acquire(REPLY) is False
    assert unrelated.held_elsewhere(REPLY) is False  # another database

    first.release(REPLY)

    assert second.held_elsewhere(REPLY) is False
    assert second.acquire(REPLY) is True
    second.release_all()
    assert second.held_ids() == ()
    assert not (tmp_path / LOCK_DIRECTORY_NAME).exists()  # no files in memory


# -- review round (2026-11-29): races, probes, fail-open --------------------


def test_a_racer_that_locks_a_removed_file_retries_on_the_live_path(
    tmp_path, monkeypatch
) -> None:
    """The holder releases (unlink-under-lock) between the racer's open and lock.

    The racer then holds a lock on a file no longer at the path. Without the
    post-lock inode re-check it would report the key held while a third
    window creates a fresh file and takes the key too: two writers.
    """
    import portalocker

    db = _db(tmp_path)
    holder, racer, third = (ConsoleDispatchLocks(db) for _ in range(3))
    assert holder.acquire(REPLY)
    real_lock = portalocker.lock
    raced: list[bool] = []

    def lock_after_the_holder_lets_go(handle, flags):
        # Only the racer's acquire opens for append ("a+b"); its first-use
        # sweep probes the same file read-write ("r+b") and must not race.
        if not raced and "a" in handle.mode and handle.name == str(_lock_path(tmp_path)):
            raced.append(True)
            holder.release(REPLY)  # removes the file the racer just opened
        return real_lock(handle, flags)

    monkeypatch.setattr(portalocker, "lock", lock_after_the_holder_lets_go)

    assert racer.acquire(REPLY) is True
    monkeypatch.setattr(portalocker, "lock", real_lock)

    assert raced == [True]
    assert _lock_path(tmp_path).exists()  # the racer's lock is on the live file
    assert third.held_elsewhere(REPLY) is True
    assert third.acquire(REPLY) is False
    racer.release(REPLY)
    assert _files(tmp_path) == []


def test_a_stale_holder_never_removes_a_newer_holders_file(tmp_path) -> None:
    """Someone deletes the file from outside; a new window takes the key.

    The old holder's release must not unlink the new holder's file, or a
    fourth window could create another and hold the key alongside it.
    """
    db = _db(tmp_path)
    stale, newer, fourth = (ConsoleDispatchLocks(db) for _ in range(3))
    assert stale.acquire(REPLY)
    _lock_path(tmp_path).unlink()  # removed behind the holder's back
    assert newer.acquire(REPLY) is True

    stale.release(REPLY)

    assert _lock_path(tmp_path).exists()
    assert fourth.held_elsewhere(REPLY) is True
    assert fourth.acquire(REPLY) is False
    newer.release(REPLY)
    assert _files(tmp_path) == []


def test_a_probe_tries_once_and_never_sleeps(tmp_path, monkeypatch) -> None:
    """The Console probes on the event loop (a 1 s poll, hydration, the sweep).

    A held lock used to cost four attempts and three 10 ms sleeps per probe.
    """
    import time

    import portalocker

    db = _db(tmp_path)
    holder, other = ConsoleDispatchLocks(db), ConsoleDispatchLocks(db)
    assert holder.acquire(REPLY)
    real_lock = portalocker.lock
    attempts: list[int] = []
    sleeps: list[float] = []
    monkeypatch.setattr(
        portalocker,
        "lock",
        lambda handle, flags: (attempts.append(1), real_lock(handle, flags))[1],
    )
    monkeypatch.setattr(time, "sleep", sleeps.append)

    assert other.held_elsewhere(REPLY) is True

    assert (len(attempts), sleeps) == (1, [])
    holder.release(REPLY)


def test_failing_open_is_logged_once_with_the_exception_type_only(
    tmp_path, monkeypatch
) -> None:
    """A broken mechanism still never refuses, but it is no longer silent."""
    from loguru import logger

    (tmp_path / LOCK_DIRECTORY_NAME).mkdir()
    for key in (REPLY, "assistant-reply-2"):
        _lock_path(tmp_path, key).mkdir()  # a directory where the file belongs
    messages: list[str] = []
    sink = logger.add(lambda message: messages.append(str(message)), level="WARNING")
    try:
        locks = ConsoleDispatchLocks(_db(tmp_path))
        assert locks.acquire(REPLY) is True
        assert locks.acquire("assistant-reply-2") is True
    finally:
        logger.remove(sink)

    [line] = [m for m in messages if "Keyed liveness lock unavailable" in m]
    assert "(IsADirectoryError)" in line or "(PermissionError)" in line
    assert str(tmp_path) not in line and lock_file_name(REPLY) not in line


def test_one_store_builds_one_lock_registry_across_threads(
    tmp_path, monkeypatch
) -> None:
    """Two threads ask a fresh store for its locks at once: one registry."""
    import threading
    import time

    from tldw_chatbook.Chat import console_dispatch_repository as repository

    built: list[object] = []

    class SlowLocks(KeyedLivenessLocks):
        def __init__(self, directory, scope) -> None:
            built.append(self)
            time.sleep(0.05)  # widen the window an unguarded check-then-set has
            super().__init__(directory, scope)

    monkeypatch.setattr(repository, "KeyedLivenessLocks", SlowLocks)
    store = SimpleNamespace(
        persistence=SimpleNamespace(db=_db(tmp_path)),
        _preparation_lock=threading.RLock(),
    )
    seen: list[object] = []
    threads = [
        threading.Thread(target=lambda: seen.append(repository.dispatch_locks_for(store)))
        for _ in range(2)
    ]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(5)

    assert len(built) == 1
    assert seen == [store._console_dispatch_locks] * 2


def test_a_finished_send_in_one_tab_keeps_another_tabs_live_lock(tmp_path) -> None:
    """``release_unowned_dispatch_locks`` releases only what no live owner holds.

    Tab 1's reply is still being written (a live owner), tab 3's reply is
    reserved while its checkpoint commits; tab 2's send just settled (its
    owner is gone). Tab 2's stream end must release tab 2's lock only.
    """
    import threading

    from tldw_chatbook.Chat.console_dispatch_repository import (
        acquire_dispatch_lock,
        release_unowned_dispatch_locks,
        reserve_dispatch_lock,
    )

    db = _db(tmp_path)
    store = SimpleNamespace(
        persistence=SimpleNamespace(db=db),
        _preparation_lock=threading.RLock(),
        _dispatch_recoveries_by_session={
            "tab-1": SimpleNamespace(
                assistant_message_id="reply-1",
                in_flight=False,
                runtime_active=True,
                recovery_needed=False,
            ),
        },
    )
    assert acquire_dispatch_lock(store, "reply-1")
    assert acquire_dispatch_lock(store, "reply-2")  # tab 2's settled send
    assert reserve_dispatch_lock(store, "reply-3") is True

    release_unowned_dispatch_locks(store)

    other = ConsoleDispatchLocks(db)
    assert other.held_elsewhere("reply-1") is True
    assert other.held_elsewhere("reply-3") is True
    assert other.held_elsewhere("reply-2") is False
    assert _files(tmp_path) == sorted(
        [lock_file_name("reply-1"), lock_file_name("reply-3")]
    )
    store._console_dispatch_locks.release_all()


def test_an_acquire_that_loses_every_inode_race_is_contention_not_fail_open(
    tmp_path, monkeypatch
) -> None:
    """Every attempt locks a file another holder just removed.

    It used to return True with no OS lock and log nothing, so another window
    then saw the reply as not held. It is contention: refuse, as a held lock.
    """
    from loguru import logger

    from tldw_chatbook.Utils import instance_lock

    db = _db(tmp_path)
    racer, other = ConsoleDispatchLocks(db), ConsoleDispatchLocks(db)
    monkeypatch.setattr(instance_lock, "_same_file", lambda _handle, _path: False)
    messages: list[str] = []
    sink = logger.add(lambda message: messages.append(str(message)), level="WARNING")
    try:
        assert racer.acquire(REPLY) is False
    finally:
        logger.remove(sink)

    assert not racer.holds(REPLY) and racer.held_ids() == ()
    assert not [m for m in messages if "Keyed liveness lock unavailable" in m]
    monkeypatch.undo()
    assert other.acquire(REPLY) is True  # nothing was left held
    other.release(REPLY)


def test_contended_acquire_followed_by_oserror_does_not_log_fail_open(
    tmp_path, monkeypatch
) -> None:
    """When attempt 0 hits contention and attempt 1 hits OSError, acquire returns False without warning."""
    import builtins

    from loguru import logger
    import portalocker

    db = _db(tmp_path)
    locks = ConsoleDispatchLocks(db)
    calls = {"open": 0}
    real_open = builtins.open

    def flaky_open(file, *args, **kwargs):
        if str(file).startswith(str(tmp_path)):
            calls["open"] += 1
            if calls["open"] >= 2:
                raise OSError("transient dir error")
        return real_open(file, *args, **kwargs)

    def always_locked(_handle, _flags):
        raise portalocker.exceptions.AlreadyLocked("contended")

    monkeypatch.setattr(builtins, "open", flaky_open)
    monkeypatch.setattr(portalocker, "lock", always_locked)
    messages: list[str] = []
    sink = logger.add(lambda message: messages.append(str(message)), level="WARNING")
    try:
        assert locks.acquire(REPLY) is False
    finally:
        logger.remove(sink)
    assert not locks.holds(REPLY)
    assert not [m for m in messages if "Keyed liveness lock unavailable" in m]


def test_release_unowned_dispatch_locks_works_with_lock_free_store(tmp_path) -> None:
    """``release_unowned_dispatch_locks`` uses ``_store_guard`` like every sibling helper."""
    from tldw_chatbook.Chat.console_dispatch_repository import (
        acquire_dispatch_lock,
        release_unowned_dispatch_locks,
    )

    db = _db(tmp_path)
    store = SimpleNamespace(
        persistence=SimpleNamespace(db=db),
        _dispatch_recoveries_by_session={},
    )
    assert acquire_dispatch_lock(store, "reply-lock-free")
    release_unowned_dispatch_locks(store)
    assert store._console_dispatch_locks.held_ids() == ()


@pytest.mark.asyncio
async def test_discard_dispatch_recovery_cancellation_releases_claimed_lock() -> None:
    """Cancelling ``discard_dispatch_recovery`` mid-prerequisite releases the claim and OS lock."""
    import asyncio
    from unittest.mock import AsyncMock

    from tldw_chatbook.Chat.console_chat_controller import ConsoleChatController

    released: list[tuple[str, str]] = []
    claimed = SimpleNamespace(
        assistant_message_id="reply-cancel",
        preparation_id="prep-1",
        checkpoint=None,
        queue_entry_id=None,
    )
    store = SimpleNamespace(
        claim_dispatch_recovery_action=lambda _sid, _act: claimed,
        release_dispatch_recovery_action=lambda sid, mid: released.append((sid, mid)),
    )
    controller = object.__new__(ConsoleChatController)
    controller.store = store
    controller._recovery_has_live_postcommit_continuation = lambda _sid, _rec: True
    controller.resume_durable_postcommit = AsyncMock(
        side_effect=asyncio.CancelledError()
    )

    with pytest.raises(asyncio.CancelledError):
        await controller.discard_dispatch_recovery("sess-1")

    assert released == [("sess-1", "reply-cancel")]
