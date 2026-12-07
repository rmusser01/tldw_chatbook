"""Advisory per-profile instance lock.

Detection only — a second instance gets a warning toast, never a lock-out
(the owner runs concurrent instances deliberately; permission/settings
stores are last-write-wins by design). The OS lock, not the file's
existence, is the liveness signal: locks vanish with the process, so stale
files never false-positive. The lock file is deliberately never unlinked —
unlinking races a third instance onto a fresh inode and splits the lock.

Maintenance exclusion is a separate cooperative protocol in
``Backup_Recovery.admission``. This status is never evidence that a legacy
process has retired its writers or honors maintenance admission.

``KeyedLivenessLocks`` (TASK-33621.195) applies the same liveness rule to one
lock file per key -- the Console's per-reply dispatch locks: the window writing
a reply holds its lock, another window reads it before Retry or Discard. Unlike
the instance lock, those files are removed when released (see the class).

This module is intentionally dependency-light (stdlib + portalocker +
loguru only) and takes a plain ``Path`` rather than importing anything from
``tldw_chatbook.config`` or ``tldw_chatbook.app`` -- that keeps its unit
tests hermetic against a ``tmp_path`` with no risk of touching a live user
config.
"""

from __future__ import annotations

import hashlib
import os
import threading
import time
import weakref
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import BinaryIO

import portalocker
from portalocker import LockFlags
from loguru import logger

_LOCK_FILENAME = ".instance.lock"


@dataclass
class InstanceLockStatus:
    acquired: bool
    handle: BinaryIO | None = None
    written_pid: int | None = None
    holder_pid: int | None = None
    holder_since: str | None = None


def acquire_profile_instance_lock(user_data_dir: Path) -> InstanceLockStatus:
    """Try to take an advisory exclusive lock beside the profile's data dir.

    NEVER blocks (uses ``LockFlags.NON_BLOCKING``), NEVER raises, and NEVER
    prevents boot -- any unexpected error is swallowed and reported as
    ``acquired=True`` so a broken lock mechanism can never produce a false
    "second instance" warning.

    Returns:
        An ``InstanceLockStatus``. When ``acquired`` is True and ``handle``
        is not None, the caller must keep the handle referenced for the
        life of the process -- closing (or garbage-collecting) it releases
        the OS lock immediately.
    """
    lock_path = Path(user_data_dir) / _LOCK_FILENAME
    try:
        handle = lock_path.open("a+b")
    except OSError as exc:
        logger.debug("instance lock unavailable ({}): {}", type(exc).__name__, exc)
        return InstanceLockStatus(acquired=True)

    try:
        portalocker.lock(handle, LockFlags.EXCLUSIVE | LockFlags.NON_BLOCKING)
    except portalocker.exceptions.AlreadyLocked:
        # Genuine contention only (POSIX locker: EACCES/EAGAIN). Mirrors
        # Model_Artifacts/leases.py:250-262, which draws the exact same
        # line for the exact same reason: portalocker.exceptions.LockException
        # (the broader class -- ENOLCK, EOPNOTSUPP, EBADF, NFS EOFError, ...)
        # means the locking MECHANISM failed, not that someone else holds the
        # lock, so it must fall through to the generic `except Exception`
        # below and report `acquired=True`. Catching the broader
        # BaseLockException here instead would fold "flock unsupported on
        # this filesystem" into "someone else has it" -- a permanent false
        # "Profile already open" warning on every boot for anyone on such a
        # filesystem, which is exactly the false warning this module exists
        # to avoid.
        holder_pid, holder_since = _read_holder(lock_path)
        handle.close()
        return InstanceLockStatus(
            acquired=False, holder_pid=holder_pid, holder_since=holder_since
        )
    except Exception as exc:
        # Any other unexpected failure -- portalocker.exceptions.LockException
        # (locking mechanism broken/unsupported), permissions weirdness,
        # platform quirks, ... -- must never block boot or produce a false
        # warning.
        logger.debug("instance lock error ({}): {}", type(exc).__name__, exc)
        handle.close()
        return InstanceLockStatus(acquired=True)

    pid = os.getpid()
    try:
        handle.seek(0)
        handle.truncate()
        handle.write(
            f"{pid}\n{datetime.now(timezone.utc).isoformat()}\n".encode("utf-8")
        )
        handle.flush()
    except OSError:
        pass  # body is informational; the lock itself is the signal
    return InstanceLockStatus(acquired=True, handle=handle, written_pid=pid)


def _read_holder(lock_path: Path) -> tuple[int | None, str | None]:
    try:
        lines = lock_path.read_text(encoding="utf-8", errors="replace").splitlines()
        pid = int(lines[0]) if lines and lines[0].strip().isdigit() else None
        since = lines[1].strip() if len(lines) > 1 else None
        return pid, since
    except (OSError, ValueError):
        # `str.isdigit()` accepts non-ASCII digit-like characters (e.g. the
        # superscript "²") that `int()` rejects with ValueError -- a
        # corrupted/hand-edited lock-file body must degrade to "unknown
        # holder", not escape this always-safe module's AlreadyLocked
        # handler and leak the caller's fd (acquire_profile_instance_lock
        # closes `handle` only *after* this call returns).
        return None, None


_KEYED_LOCK_SUFFIX = ".lock"
_KEYED_LOCK_FLAGS = LockFlags.EXCLUSIVE | LockFlags.NON_BLOCKING
#: Attempts before a lock counts as held: another holder's probe or sweep holds
#: a lock for microseconds, a real holder for as long as its work.
_KEYED_LOCK_ATTEMPTS = 4
_KEYED_LOCK_PAUSE_SECONDS = 0.01

_keyed_memory_mutex = threading.Lock()
#: Scope (an in-memory database) -> {key: holding KeyedLivenessLocks}.
_keyed_memory_holders: "weakref.WeakKeyDictionary[object, dict[str, KeyedLivenessLocks]]" = (
    weakref.WeakKeyDictionary()
)


def keyed_lock_file_name(key: str) -> str:
    """Return the lock file name for one key (a digest: any key is a safe name)."""
    digest = hashlib.sha256(key.encode("utf-8")).hexdigest()
    return digest[:40] + _KEYED_LOCK_SUFFIX


def _same_file(handle: BinaryIO, path: Path) -> bool:
    try:
        held = os.fstat(handle.fileno())
        current = os.stat(path)
    except OSError:
        return False
    return (held.st_dev, held.st_ino) == (current.st_dev, current.st_ino)


def _unlock_and_close(handle: BinaryIO) -> None:
    try:
        portalocker.unlock(handle)
    except Exception:  # noqa: BLE001 -- closing the file releases it anyway
        pass
    try:
        handle.close()
    except OSError:
        pass


def _remove_locked(handle: BinaryIO, path: Path) -> None:
    """Remove ``path`` while ``handle`` holds its lock, then release it.

    POSIX removes the file before releasing the lock, so no other holder can
    lock this file afterwards. Windows (portalocker's ``msvcrt.locking``
    locker) cannot delete an open file, so it releases first and deletes best
    effort; a file another holder's probe holds open stays, unlocked, for the
    next sweep.
    """
    if os.name != "nt" and _same_file(handle, path):
        try:
            os.unlink(path)
        except OSError:
            pass
    _unlock_and_close(handle)
    if os.name == "nt":
        try:
            os.unlink(path)
        except OSError:
            pass


class KeyedLivenessLocks:
    """One process owner's exclusive OS locks, one file per key.

    The holder keeps each key's file locked (non-blocking, exclusive) until it
    releases it; another holder -- another holder, in this process or another
    -- sees it held. A crash releases every lock with the process.

    Files never pile up: a release removes its file, a probe that finds a stale
    unlocked file removes it, and the first acquire sweeps every unlocked file
    left behind (a crash, or a Windows delete another holder's open probe
    refused). POSIX removes a file while still holding its lock, and an
    acquire re-checks that the file it locked is still the one at the path,
    so a removal racing an acquire cannot leave two holders. On Windows
    portalocker locks with ``msvcrt.locking`` (its default locker, not
    ``LockFileEx``), and an open file cannot be deleted, so a release unlocks
    first and deletes best effort.

    As ``acquire_profile_instance_lock`` does, a broken mechanism (an
    unsupported filesystem, permissions) never refuses: the caller is told it
    holds the key, without an OS lock, and the first such failure is logged
    (exception type only). Only an acquire retries a brief contention, since
    another holder's probe or sweep holds a lock for microseconds and a real
    holder for as long as its work. A probe tries once: it runs on the event
    loop, and a probe that meets another's probe answers "held", which the
    caller's next probe corrects.

    Args:
        directory: Where the lock files live, or ``None`` for an in-process
            registry (a scope no other process can open, such as an
            in-memory database), with the same holds / held-elsewhere answers.
        scope: The object the in-process registry is keyed by.
    """

    def __init__(self, directory: Path | None, scope: object) -> None:
        self._scope = scope
        self._directory = directory
        #: Key -> locked file, or ``None`` when held without an OS lock
        #: (in memory, or a broken mechanism that fails open).
        self._held: dict[str, BinaryIO | None] = {}
        self._mutex = threading.RLock()
        self._swept = False
        self._fail_open_logged = False

    @property
    def directory(self) -> Path | None:
        """The lock directory, or ``None`` for the in-process registry."""
        return self._directory

    def bound_to(self, scope: object) -> bool:
        """Whether these locks belong to ``scope``."""
        return self._scope is scope

    def holds(self, key: str) -> bool:
        """Whether this holder holds the key's lock."""
        with self._mutex:
            return key in self._held

    def held_ids(self) -> tuple[str, ...]:
        """The keys whose locks this holder holds."""
        with self._mutex:
            return tuple(self._held)

    def acquire(self, key: str) -> bool:
        """Take the key's lock for this holder.

        Returns:
            ``True`` when this holder holds it (already, or now, or without an
            OS lock because the mechanism failed); ``False`` when another
            holder holds it, or released and removed it under every attempt
            (the race is contention, so it never fails open).
        """
        with self._mutex:
            if key in self._held:
                return True
            if self._directory is None:
                return self._acquire_in_memory(key)
            self._sweep_once()
            path = self._directory / keyed_lock_file_name(key)
            contended = False
            last_error: Exception | None = None
            for _attempt in range(_KEYED_LOCK_ATTEMPTS):
                if contended:
                    time.sleep(_KEYED_LOCK_PAUSE_SECONDS)
                try:
                    self._directory.mkdir(mode=0o700, exist_ok=True)
                    handle = open(path, "a+b")  # noqa: SIM115 -- held until release
                except OSError as error:
                    last_error = error
                    break
                try:
                    portalocker.lock(handle, _KEYED_LOCK_FLAGS)
                except portalocker.exceptions.AlreadyLocked:
                    handle.close()
                    contended = True
                    continue
                except Exception as error:  # noqa: BLE001 -- a broken mechanism fails open
                    handle.close()
                    last_error = error
                    break
                if _same_file(handle, path):
                    self._held[key] = handle
                    return True
                # Another holder removed this file between open and lock: it
                # was held a moment ago, so this is contention, never fail-open.
                _unlock_and_close(handle)
                contended = True
            if contended:
                return False
            if last_error is not None:
                self._log_fail_open(last_error)
            self._held[key] = None
            return True

    def release(self, key: str) -> None:
        """Release the key's lock and remove its file, if this holder holds it."""
        with self._mutex:
            if key not in self._held:
                return
            handle = self._held.pop(key)
            if self._directory is None:
                with _keyed_memory_mutex:
                    try:
                        holders = _keyed_memory_holders.get(self._scope)
                    except TypeError:
                        holders = None
                    if holders is not None and holders.get(key) is self:
                        del holders[key]
                return
            if handle is not None:
                _remove_locked(
                    handle, self._directory / keyed_lock_file_name(key)
                )

    def release_all(self) -> None:
        """Release every lock this holder holds (teardown)."""
        for key in self.held_ids():
            self.release(key)

    def held_elsewhere(self, key: str) -> bool:
        """Whether another holder holds the key's lock right now.

        A stale unlocked file found here is removed.
        """
        with self._mutex:
            if key in self._held:
                return False
            if self._directory is None:
                with _keyed_memory_mutex:
                    try:
                        holders = _keyed_memory_holders.get(self._scope, {})
                    except TypeError:  # cannot be weakly referenced: no registry
                        return False
                    holder = holders.get(key)
                return holder is not None and holder is not self
            return self._probe(self._directory / keyed_lock_file_name(key))

    def _log_fail_open(self, error: BaseException) -> None:
        """Log, once per holder, that keys are held without an OS lock."""
        if self._fail_open_logged:
            return
        self._fail_open_logged = True
        logger.warning(
            "Keyed liveness lock unavailable ({}); holding keys without an OS lock",
            type(error).__name__,
        )

    def _acquire_in_memory(self, key: str) -> bool:
        with _keyed_memory_mutex:
            try:
                holders = _keyed_memory_holders.setdefault(self._scope, {})
            except TypeError:  # an object that cannot be weakly referenced
                self._held[key] = None
                return True
            holder = holders.get(key)
            if holder is not None and holder is not self:
                return False
            holders[key] = self
        self._held[key] = None
        return True

    @staticmethod
    def _probe(path: Path) -> bool:
        """Whether another holder holds ``path``'s lock; one attempt, no wait."""
        try:
            handle = open(path, "r+b")  # noqa: SIM115 -- closed below
        except OSError:
            return False
        try:
            portalocker.lock(handle, _KEYED_LOCK_FLAGS)
        except portalocker.exceptions.AlreadyLocked:
            handle.close()
            return True
        except Exception:  # noqa: BLE001 -- no liveness evidence: not held
            handle.close()
            return False
        _remove_locked(handle, path)
        return False

    def _sweep_once(self) -> None:
        if self._swept or self._directory is None:
            return
        self._swept = True
        try:
            names = [
                entry.name
                for entry in os.scandir(self._directory)
                if entry.name.endswith(_KEYED_LOCK_SUFFIX) and entry.is_file(follow_symlinks=False)
            ]
        except OSError:
            return
        for name in names:
            self._probe(self._directory / name)
