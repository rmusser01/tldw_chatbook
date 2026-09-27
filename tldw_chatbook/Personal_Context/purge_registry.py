"""Fixed installation control-state composition, independent of selected peers.

Fresh provisioning is explicit. Ordinary/recovery composition only opens an
existing authenticated registry and never repairs it or substitutes memory.
Production repository construction consumes this boundary before content keys.
"""

from __future__ import annotations

import sqlite3
import stat
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

from tldw_chatbook.runtime_policy.server_parity_state import SYNC_STATE_DB_FILENAME
from tldw_chatbook.Sync_Interop.sync_state_repository import SyncStateRepository
from tldw_chatbook.Utils.platform_files import os
from tldw_chatbook.Utils.private_paths import (
    PrivatePathStatus,
    lexical_path,
    secure_private_directory,
    verify_trusted_directory,
)

from .key_protector import build_purge_receipt_key_protector
from .lifecycle import PersonalContextLifecycle, PersonalContextLifecycleError
from .purge_journal import PurgeReceiptProtector
from .purge_models import PersonalContextOwner

_RECEIPT_DIRECTORY = "personal_context_purge_receipts"


@dataclass(frozen=True)
class PersonalContextPurgeRegistry:
    """One independently protected durable registry and its shared lifecycle."""

    state_repository: SyncStateRepository
    receipt_protector: PurgeReceiptProtector
    lifecycle: PersonalContextLifecycle
    receipt_directory_identity: tuple[int, int]


def _paths(
    data_dir: str | os.PathLike[str], canonical_db_path: str | os.PathLike[str]
) -> tuple[Path, Path, PersonalContextOwner]:
    if os.fspath(data_dir) == ":memory:" or os.fspath(canonical_db_path) == ":memory:":
        raise PersonalContextLifecycleError()
    root = lexical_path(data_dir)
    posture = verify_trusted_directory(
        root, allow_shared_sticky=False, synchronize_parents=True
    )
    if posture.status != PrivatePathStatus.TRUSTED_DIRECTORY:
        raise PersonalContextLifecycleError()
    # This sentinel is discovery-only. Path-first authentication ignores it;
    # canonical identity/generation admission belongs to the owning transaction.
    owner = PersonalContextOwner(str(canonical_db_path), "registry-discovery")
    if Path(owner.canonical_db_path).parent != root.resolve():
        raise PersonalContextLifecycleError()
    return root / SYNC_STATE_DB_FILENAME, root / _RECEIPT_DIRECTORY, owner


def _check_directory_identity(path: Path, expected: tuple[int, int] | None) -> None:
    """Reject namespace replacement since the checked durable walk."""

    metadata = os.stat(path, follow_symlinks=False)
    if expected is None or (metadata.st_dev, metadata.st_ino) != expected:
        raise PersonalContextLifecycleError()


def _build(
    path: Path,
    directory: Path,
    *,
    client_id: str,
    passphrase_provider: Callable[[], str | None] | None,
) -> PersonalContextPurgeRegistry:
    posture = verify_trusted_directory(
        directory, allow_shared_sticky=False, synchronize_parents=True
    )
    get_uid = getattr(os, "geteuid", None)
    if posture.status != PrivatePathStatus.TRUSTED_DIRECTORY or not callable(get_uid):
        raise PersonalContextLifecycleError()
    metadata = os.stat(directory, follow_symlinks=False)
    if (
        not stat.S_ISDIR(metadata.st_mode)
        or metadata.st_uid != get_uid()
        or stat.S_IMODE(metadata.st_mode) & 0o077
    ):
        raise PersonalContextLifecycleError()
    _check_directory_identity(directory, posture.directory_identity)
    receipt_protector = PurgeReceiptProtector(
        build_purge_receipt_key_protector(
            private_directory=directory, passphrase_provider=passphrase_provider
        )
    )
    state = SyncStateRepository(
        path, client_id, purge_receipt_protector=receipt_protector
    )
    _check_directory_identity(directory, posture.directory_identity)
    return PersonalContextPurgeRegistry(
        state,
        receipt_protector,
        PersonalContextLifecycle(state_repository=state),
        posture.directory_identity,
    )


def open_purge_registry(
    *,
    data_dir: str | os.PathLike[str],
    canonical_db_path: str | os.PathLike[str],
    client_id: str = "personal-context",
    passphrase_provider: Callable[[], str | None] | None = None,
) -> PersonalContextPurgeRegistry:
    """Authenticate existing local control state without any lazy SQL repair.

    Pending/terminal records are returned for recovery, not treated as ordinary
    profile admission. Every content caller must subsequently check lifecycle
    admission with trusted canonical metadata while retaining the outer guard.
    """

    try:
        path, directory, owner = _paths(data_dir, canonical_db_path)
        registry = _build(
            path,
            directory,
            client_id=client_id,
            passphrase_provider=passphrase_provider,
        )
        registry.lifecycle.committed_records(owner)
        _check_directory_identity(directory, registry.receipt_directory_identity)
        return registry
    except (OSError, RuntimeError, ValueError, TypeError, sqlite3.Error, ImportError):
        raise PersonalContextLifecycleError() from None


def provision_purge_registry(
    *,
    data_dir: str | os.PathLike[str],
    canonical_db_path: str | os.PathLike[str],
    client_id: str = "personal-context",
    passphrase_provider: Callable[[], str | None] | None = None,
) -> PersonalContextPurgeRegistry:
    """Explicit fresh-install provisioning; never recreate required old state.

    Requires canonical DB, registry and receipt directory all to be absent.
    Interrupted/legacy installations need explicit resolution; ordinary startup
    must call open_purge_registry, not this initializer. No content keys load.
    """

    try:
        path, directory, owner = _paths(data_dir, canonical_db_path)
        # Serialization does not require receipt custody or SQL discovery.
        guard = PersonalContextLifecycle(state_repository=SyncStateRepository(path))
        with guard.mutation(owner):
            databases = (Path(owner.canonical_db_path), path)
            sidecars = tuple(
                database.with_name(database.name + suffix)
                for database in databases
                for suffix in ("-wal", "-shm", "-journal")
            )
            for selected in (*databases, directory, *sidecars):
                try:
                    os.stat(selected, follow_symlinks=False)
                except FileNotFoundError:
                    continue
                raise PersonalContextLifecycleError()
            posture = secure_private_directory(
                directory,
                create=True,
                application_owned=True,
                synchronize_parents=True,
            )
            if not posture.verified_private:
                raise PersonalContextLifecycleError()
            registry = _build(
                path,
                directory,
                client_id=client_id,
                passphrase_provider=passphrase_provider,
            )
            registry.state_repository.provision_personal_context_purge_registry()
            # Publish SQLite's namespace as well as the independent custody dir.
            posture = secure_private_directory(
                path.parent,
                create=False,
                application_owned=True,
                synchronize_parents=True,
            )
            if not posture.verified_private:
                raise PersonalContextLifecycleError()
            registry.lifecycle.committed_records(owner)
            _check_directory_identity(directory, registry.receipt_directory_identity)
            return registry
    except (OSError, RuntimeError, ValueError, TypeError, sqlite3.Error, ImportError):
        raise PersonalContextLifecycleError() from None
