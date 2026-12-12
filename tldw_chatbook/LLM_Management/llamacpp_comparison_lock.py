"""Same-profile lifetime interlock for serving and comparison starts."""

from __future__ import annotations

import os
import platform
import stat
from contextlib import ExitStack
from pathlib import Path

import portalocker

from tldw_chatbook.Backup_Recovery.bootstrap import RecoveryRequired
from tldw_chatbook.Backup_Recovery.native_files import pinned_directory
from tldw_chatbook.Backup_Recovery.profile_paths import LLAMACPP_COMPARISONS_DIRECTORY
from tldw_chatbook.Backup_Recovery.storage_admission import acquire_storage
from tldw_chatbook.Utils.private_paths import (
    open_private_lock_stream,
    secure_private_directory,
)


class ComparisonLockError(RuntimeError):
    """A fixed failure category for active-run admission."""


def comparison_host_supported() -> bool:
    """The profile interlock applies where the comparison lane is supported."""
    return platform.system() == "Darwin" and platform.machine() == "arm64"


def comparison_root() -> Path:
    """Resolve this profile's nonportable private comparison directory."""
    from tldw_chatbook.config import get_user_data_dir

    return get_user_data_dir() / LLAMACPP_COMPARISONS_DIRECTORY


class ComparisonRunLock:
    """Hold a native nonblocking lock until the lifecycle owner closes it."""

    def __init__(self, resources: ExitStack) -> None:
        self._resources = resources

    @classmethod
    def acquire(cls, *, exclusive: bool, root: Path | None = None) -> ComparisonRunLock:
        """Take the checked profile lock in shared or exclusive mode."""
        with ExitStack() as resources:
            try:
                root = comparison_root() if root is None else root.absolute()
                resources.enter_context(acquire_storage(root))
                try:
                    root.lstat()
                except FileNotFoundError:
                    if not secure_private_directory(
                        root, create=True, application_owned=True
                    ).verified_private:
                        raise ComparisonLockError("storage_unavailable") from None
                    with pinned_directory(root.parent) as parent:
                        os.fsync(parent)
                folder = resources.enter_context(pinned_directory(root))
                directory = os.fstat(folder)
                if (
                    directory.st_uid != os.geteuid()
                    or stat.S_IMODE(directory.st_mode) != 0o700
                ):
                    raise ComparisonLockError("storage_unavailable")
                lock_path = root / "active-run.lock"
                stream = resources.enter_context(open_private_lock_stream(lock_path))
                mode = portalocker.LOCK_EX if exclusive else portalocker.LOCK_SH
                portalocker.lock(stream, mode | portalocker.LOCK_NB)
                held, named = os.fstat(stream.fileno()), lock_path.lstat()
                current = root.lstat()
                if (
                    not stat.S_ISREG(named.st_mode)
                    or held.st_uid != os.geteuid()
                    or stat.S_IMODE(held.st_mode) != 0o600
                    or (held.st_dev, held.st_ino) != (named.st_dev, named.st_ino)
                    or (directory.st_dev, directory.st_ino)
                    != (current.st_dev, current.st_ino)
                ):
                    raise ComparisonLockError("storage_unavailable")
                return cls(resources.pop_all())
            except portalocker.exceptions.AlreadyLocked:
                raise ComparisonLockError("busy") from None
            except (OSError, RecoveryRequired, portalocker.exceptions.LockException):
                raise ComparisonLockError("storage_unavailable") from None

    def close(self) -> None:
        """Release the exact lock FD and its private-profile admission."""
        self._resources.close()
