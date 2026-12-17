"""Sweep stale TTS profile backup temp files; hold the folder while ours may exist.

ADR-126, TASK-47530 amendment. On POSIX every backup takes a shared ``flock``
on the folder descriptor it already holds (``descriptors["parent"]``) before
its ``mkstemp``, and keeps it until that descriptor closes. A retained uncertain
backup keeps the descriptor, so its lock lasts until its process exits, and the
kernel drops it then. A backup that wins the folder's exclusive lock therefore
knows that no live or retained backup in any process can still reference a temp
file there, and deletes this backup name's leftovers before it creates its own.
The sweep never opens a temp file. Windows backups hold no folder descriptor,
so there is no lock and no sweep on Windows.
"""

from __future__ import annotations

import re
import stat
import time
from collections.abc import Callable
from typing import TYPE_CHECKING

from tldw_chatbook.TTS.profile_errors import ProfileRepositoryError
from tldw_chatbook.Utils.platform_files import fcntl, os

if TYPE_CHECKING:
    from tldw_chatbook.TTS.profile_repository import _BackupNativeState

#: ``tempfile._RandomNameSequence``: eight characters from this alphabet
#: (CPython 3.12-3.14). The backup's own mkstemp call pins it in the tests.
_MKSTEMP_RANDOM = "[a-z0-9_]{8}"
_TEMP_SUFFIX = r"\.backup"
#: A backup temp file's name for any backup name. Destinations may not take it,
#: so the sweep can never delete a published backup. It ignores case because a
#: case-insensitive file system keeps an existing entry's case; the sweep's own
#: match stays case-sensitive, as mkstemp only makes lower-case names.
_ANY_TEMP_NAME = re.compile(
    r"\..+\." + _MKSTEMP_RANDOM + _TEMP_SUFFIX, re.DOTALL | re.IGNORECASE
)
#: The sweep may spend this share of the time the backup has left when the
#: sweep starts; deleting stale files can wait for a later backup, the backup
#: itself cannot.
_SWEEP_TIME_SHARE = 0.1
#: Entries scanned between two clock reads, so the sweep overruns its share by
#: at most 16 entries' work. Measured on APFS: 64 us per stale file's lstat and
#: unlink, 35 ns per clock read; a network share adds round trips (not measured).
_CLOCK_EVERY = 16


def is_temp_name(name: str) -> bool:
    """Return whether ``name`` has the hidden temp shape of any backup."""

    return _ANY_TEMP_NAME.fullmatch(name) is not None


def hold_backup_folder(
    operation: _BackupNativeState, remaining: Callable[[], float]
) -> None:
    """Sweep this backup name's stale temp files, then hold the folder shared.

    Args:
        operation: The backup's native record. Its folder descriptor carries
            the lock, so a retained record keeps the lock until process exit.
        remaining: Seconds the backup has left.

    Raises:
        ProfileRepositoryError: ``backup_failed`` when the folder stays locked
            exclusively past the backup's deadline.
    """

    descriptor = operation.descriptors.get("parent")
    if descriptor is None:
        return  # Windows: no folder descriptor to lock
    try:
        fcntl.flock(descriptor, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
        pass  # a backup in some process holds the folder, or no flock here
    else:
        failed = _sweep(descriptor, operation, remaining)
        if failed:
            from loguru import logger

            # Types and a count only: an error's text may hold the folder path.
            logger.warning(
                "TTS profile backup temp sweep failed; error_type={} failures={}",
                type(failed[0]).__name__,
                len(failed),
            )
    while True:
        try:
            fcntl.flock(descriptor, fcntl.LOCK_SH | fcntl.LOCK_NB)
            return
        except BlockingIOError:
            # Never go on unlocked: a later sweep could delete our live file.
            if remaining() <= 0:
                raise ProfileRepositoryError("backup_failed") from None
            time.sleep(0.005)
        except OSError:
            return  # no flock on this filesystem


def _sweep(
    descriptor: int, operation: _BackupNativeState, remaining: Callable[[], float]
) -> list[Exception]:
    """Delete stale temp files; return the failures, first one first."""

    from tldw_chatbook.Backup_Recovery import storage_admission as storage
    from tldw_chatbook.TTS.profile_repository import _reserved_store_paths

    failed: list[Exception] = []
    try:
        name = operation.destination.path.name
        shape = re.compile(re.escape(f".{name}.") + _MKSTEMP_RANDOM + _TEMP_SUFFIX)
        # The live store may itself sit here under a temp-shaped name: any
        # profile path is accepted. Fail closed if one cannot be identified.
        store = set()
        for path in _reserved_store_paths(operation.active_path):
            try:
                info = os.stat(path)
            except FileNotFoundError:
                continue
            store.add((info.st_dev, info.st_ino))
        with storage._changed:
            # Never delete a file a record in this process still holds, even
            # one whose backup could not take the shared lock.
            held = {
                path.name
                for raw in storage._raw_operations
                if (path := getattr(raw, "temporary_path", None)) is not None
            }
        stop_below = remaining() * (1 - _SWEEP_TIME_SHARE)
        with os.scandir(descriptor) as entries:
            for index, entry in enumerate(entries, 1):
                if index % _CLOCK_EVERY == 0 and remaining() < stop_below:
                    break  # the backup keeps its time; a later sweep goes on
                if entry.name in held or not shape.fullmatch(entry.name):
                    continue
                try:
                    info = os.stat(entry.name, dir_fd=descriptor, follow_symlinks=False)
                    if (
                        stat.S_ISREG(info.st_mode)
                        and info.st_nlink == 1
                        and info.st_uid == os.geteuid()
                        and (info.st_dev, info.st_ino) not in store
                    ):
                        os.unlink(entry.name, dir_fd=descriptor)
                except FileNotFoundError:
                    pass  # already gone
                except Exception as error:
                    failed.append(error)
    except Exception as error:
        failed.append(error)
    return failed
