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

from tldw_chatbook.Utils.platform_files import fcntl, os

if TYPE_CHECKING:
    from tldw_chatbook.TTS.profile_repository import _BackupNativeState

#: ``tempfile._RandomNameSequence``: eight characters from this alphabet
#: (CPython 3.12-3.14). The backup's own mkstemp call pins it in the tests.
_MKSTEMP_RANDOM = "[a-z0-9_]{8}"


def hold_backup_folder(
    operation: _BackupNativeState, check_deadline: Callable[[], None]
) -> None:
    """Sweep this backup name's stale temp files, then hold the folder shared.

    Args:
        operation: The backup's native record. Its folder descriptor carries
            the lock, so a retained record keeps the lock until process exit.
        check_deadline: Raises once the backup's time is up.

    Raises:
        ProfileRepositoryError: From ``check_deadline``, when another backup's
            sweep keeps the folder past the deadline.
    """

    descriptor = operation.descriptors.get("parent")
    if descriptor is None:
        return  # Windows: no folder descriptor to lock
    try:
        fcntl.flock(descriptor, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
        pass  # a backup in some process holds the folder, or no flock here
    else:
        try:
            _sweep(descriptor, operation.destination.path.name)
        except Exception as error:
            from loguru import logger

            logger.warning(
                "TTS profile backup temp sweep failed; error_type={}",
                type(error).__name__,
            )
    while True:
        try:
            fcntl.flock(descriptor, fcntl.LOCK_SH | fcntl.LOCK_NB)
            return
        except BlockingIOError:
            check_deadline()  # another backup is sweeping this folder
            time.sleep(0.005)
        except OSError:
            return  # no flock on this filesystem, so no sweep can take it either


def _sweep(descriptor: int, name: str) -> None:
    from tldw_chatbook.Backup_Recovery import storage_admission as storage

    shape = re.compile(re.escape(f".{name}.") + _MKSTEMP_RANDOM + r"\.backup")
    with storage._changed:
        # Never delete a file a record in this process still holds, even one
        # whose backup could not take the shared lock.
        held = {
            path.name
            for raw in storage._raw_operations
            if (path := getattr(raw, "temporary_path", None)) is not None
        }
    for entry in os.listdir(descriptor):
        if entry in held or not shape.fullmatch(entry):
            continue
        info = os.stat(entry, dir_fd=descriptor, follow_symlinks=False)
        if (
            stat.S_ISREG(info.st_mode)
            and info.st_nlink == 1
            and info.st_uid == os.geteuid()
        ):
            os.unlink(entry, dir_fd=descriptor)
