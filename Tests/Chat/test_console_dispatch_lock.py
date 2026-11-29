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
