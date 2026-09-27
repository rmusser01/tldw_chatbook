"""Cooperative, installation-scoped serialization and local purge admission.

These synchronous guards belong in workers, never across network awaits.
Production constructors use them; provider read leases remain outstanding. Acquire
the lifecycle guard before any owner SQL transaction and keep it through custody
activation; recovery verifies committed authority instead of ordinary admission.
"""

from __future__ import annotations

import asyncio
import hashlib
import math
import sqlite3
import threading
import time
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING

import portalocker

from tldw_chatbook.Utils.platform_files import os
from tldw_chatbook.Utils.private_paths import (
    open_private_binary,
    open_private_text_append_stream,
)

from .key_protector import ProfileLockedError
from .purge_models import PersonalContextOwner, PersonalContextPurgeJournalRecord

if TYPE_CHECKING:
    from tldw_chatbook.Sync_Interop.sync_state_repository import SyncStateRepository


class PersonalContextLifecycleError(ProfileLockedError):
    """Bounded failure of the locking or durable discovery boundary."""

    reason_code = "personal_context_lifecycle_unavailable"

    def __init__(self) -> None:
        super().__init__("personal_context_lifecycle_unavailable")


class PersonalContextLifecycleBusy(ProfileLockedError):
    """Retryable contention; the caller has not been admitted."""

    reason_code = "personal_context_lifecycle_busy"

    def __init__(self) -> None:
        super().__init__("personal_context_lifecycle_busy")


class PersonalContextPurgeFenced(ProfileLockedError):
    """Ordinary content admission is closed by authenticated control state."""

    reason_code = "personal_context_purge_fenced"

    def __init__(self) -> None:
        super().__init__(self.reason_code)


@dataclass
class _PathGuard:
    lock: threading.RLock = field(default_factory=threading.RLock)
    holder: tuple | None = None


_GUARDS: dict[str, _PathGuard] = {}
_GUARDS_LOCK = threading.Lock()
_GUARDS_PID = os.getpid()


def _guard_for(path: str) -> _PathGuard:
    global _GUARDS_PID, _GUARDS_LOCK, _GUARDS
    if _GUARDS_PID != os.getpid():
        # A fork must not inherit Python reentrancy or a locked registry mutex.
        _GUARDS_PID = os.getpid()
        _GUARDS_LOCK = threading.Lock()
        _GUARDS = {}
    with _GUARDS_LOCK:
        return _GUARDS.setdefault(path, _PathGuard())


def _holder() -> tuple:
    try:
        task = asyncio.current_task()
    except RuntimeError:
        task = None
    return threading.get_ident(), task


def _identity(stat) -> tuple[int, int]:
    return stat.st_dev, stat.st_ino


class PersonalContextLifecycle:
    """Serialize one installation independently of selected profile or peer.

    Args:
        state_repository: Fixed durable installation registry, resolved by the
            caller before lazy profile bootstrap. Admission never initializes it.
        timeout: Total bounded acquisition budget in seconds.
    """

    def __init__(
        self, *, state_repository: SyncStateRepository, timeout: float = 5
    ) -> None:
        if (
            type(timeout) not in {int, float}
            or not math.isfinite(timeout)
            or not 0 <= timeout <= 60
        ):
            raise PersonalContextLifecycleError()
        self.state_repository = state_repository
        self._timeout = timeout

    @staticmethod
    def _lock_path(owner: PersonalContextOwner) -> Path:
        if not isinstance(owner, PersonalContextOwner):
            raise PersonalContextLifecycleError()
        canonical = Path(owner.canonical_db_path)
        digest = hashlib.sha256(os.fsencode(owner.canonical_db_path)).hexdigest()
        return canonical.parent / f".personal-context-lifecycle-{digest}.lock"

    @contextmanager
    def mutation(self, owner: PersonalContextOwner) -> Iterator[None]:
        """Hold serialization only; fenced recovery is allowed inside this guard.

        Reentry is exclusive-holder-only, on the same thread AND asyncio task.
        Lock files are never unlinked or replaced. Existing directories are
        required; provisioning a new durable namespace belongs to bootstrap.
        """

        path = self._lock_path(owner)
        guard = _guard_for(owner.canonical_db_path)
        deadline = time.monotonic() + self._timeout
        if not guard.lock.acquire(timeout=self._timeout):
            raise PersonalContextLifecycleBusy()
        try:
            token = _holder()
            if guard.holder is not None:
                if guard.holder != token:
                    raise PersonalContextLifecycleBusy()
                yield
                return
            try:
                handle = open_private_text_append_stream(path)
                try:
                    with open_private_binary(path) as opened:
                        if not opened.result.verified_private or _identity(
                            os.fstat(handle.fileno())
                        ) != _identity(os.fstat(opened.stream.fileno())):
                            raise PersonalContextLifecycleError()
                    self._acquire_os_lock(handle, deadline)
                    if _identity(os.fstat(handle.fileno())) != _identity(
                        os.stat(path, follow_symlinks=False)
                    ):
                        raise PersonalContextLifecycleError()
                except BaseException:
                    handle.close()
                    raise
            except (PersonalContextLifecycleBusy, PersonalContextLifecycleError):
                raise
            except (
                OSError,
                RuntimeError,
                ValueError,
                TypeError,
                portalocker.exceptions.LockException,
            ):
                raise PersonalContextLifecycleError() from None
            guard.holder = token
            acquisition_pid = os.getpid()
            try:
                yield
            finally:
                guard.holder = None
                try:
                    # flock's open description is inherited across fork. A
                    # child's teardown may close its copy, never unlock the
                    # still-active parent's description.
                    if os.getpid() == acquisition_pid:
                        portalocker.unlock(handle)
                except (OSError, RuntimeError, portalocker.exceptions.LockException):
                    raise PersonalContextLifecycleError() from None
                finally:
                    handle.close()
        finally:
            guard.lock.release()

    @staticmethod
    def _acquire_os_lock(handle, deadline: float) -> None:
        while True:
            try:
                portalocker.lock(
                    handle,
                    portalocker.LockFlags.EXCLUSIVE
                    | portalocker.LockFlags.NON_BLOCKING,
                )
                return
            except portalocker.exceptions.AlreadyLocked:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise PersonalContextLifecycleBusy() from None
                time.sleep(min(0.025, remaining))

    def committed_records(
        self, owner: PersonalContextOwner
    ) -> tuple[PersonalContextPurgeJournalRecord, ...]:
        """Authenticate existing path-first discovery, never creating a registry.

        SQL and atomic fence verification stay in the SyncState owner. Pin the
        private registry across discovery to detect namespace replacement. No
        reader transaction spans key custody I/O.
        """

        with self.mutation(owner):
            try:
                if not self.state_repository.is_durable:
                    raise PersonalContextLifecycleError()
                path = self.state_repository.db_path
                with open_private_binary(path) as opened:
                    if not opened.result.verified_private:
                        raise PersonalContextLifecycleError()
                    pinned_identity = os.fstat(opened.stream.fileno())
                    records = (
                        self.state_repository.list_personal_context_purge_journals(
                            owner=owner,
                            existing_only=True,
                            expected_identity=pinned_identity,
                        )
                    )
                    if _identity(pinned_identity) != _identity(
                        os.stat(path, follow_symlinks=False)
                    ):
                        raise PersonalContextLifecycleError()
                return records
            except (
                OSError,
                RuntimeError,
                ValueError,
                TypeError,
                LookupError,
                sqlite3.Error,
            ):
                raise PersonalContextLifecycleError() from None

    def assert_admissible(
        self, owner: PersonalContextOwner, *, generation: int | None = None
    ) -> None:
        """Close ordinary content admission for every pending or terminal fence.

        Generation validity is checked here; equality against trusted canonical
        metadata belongs to the owning transaction at production integration.
        No caller-supplied newer generation can reopen a terminal installation.
        """

        if generation is not None and (type(generation) is not int or generation < 0):
            raise PersonalContextLifecycleError()
        if self.committed_records(owner):
            raise PersonalContextPurgeFenced()
