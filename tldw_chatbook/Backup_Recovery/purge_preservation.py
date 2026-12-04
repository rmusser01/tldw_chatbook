"""Veto same-installation replacements that cannot preserve purge authority."""

from contextlib import ExitStack, closing, contextmanager
from pathlib import Path
import sqlite3
import stat
from time import monotonic

from tldw_chatbook.Utils.platform_files import os

CANONICAL_LEAF = "tldw_chatbook_personal_context.db"
REGISTRY_LEAF = "tldw_chatbook_sync_state.db"
PROOF_OWNERS = frozenset({"personal_context.repository", "runtime.sync_state"})
PROOF_PRESENT = "personal_context_purge_proof_present"
PROOF_UNAVAILABLE = "personal_context_purge_proof_unavailable"
_SIDECARS = ("-wal", "-shm", "-journal")
_RECEIPTS = "personal_context_purge_receipts"


def canonical_purge_issue(connection: sqlite3.Connection) -> str | None:
    """Inspect only after an exact canonical catalog has been established."""
    has_fence = connection.execute(
        "SELECT 1 FROM sqlite_schema WHERE type = 'table' AND name = 'canonical_purge_fence'"
    ).fetchone()
    if (
        has_fence
        and connection.execute("SELECT 1 FROM canonical_purge_fence LIMIT 1").fetchone()
    ):
        return PROOF_PRESENT
    # Local Remove Profile also sets destroyed, but keeps its manifest
    # identity. Global barrier application erases that identity.
    if connection.execute(
        "SELECT 1 FROM profile_meta WHERE destroyed IS NOT 0 "
        "AND COALESCE(current_manifest_version, '') = '' LIMIT 1"
    ).fetchone():
        return PROOF_PRESENT
    return None


def _canonical_issues(path: Path) -> tuple[str, ...]:
    from tldw_chatbook.DB.private_sqlite import connect_private_sqlite
    from tldw_chatbook.DB.recovery_sqlite import _validate_sqlite
    from tldw_chatbook.Personal_Context.recovery import (
        VERSION_QUERY,
        canonical_storage_catalogs,
    )

    catalogs = tuple(sorted(canonical_storage_catalogs()))
    with closing(
        connect_private_sqlite(
            "recovery.personal_context.repository", path, read_only=True
        )
    ) as connection:
        connection.execute("BEGIN")
        issues = _validate_sqlite(
            connection,
            tuple(sorted({version for version, _ in catalogs})),
            catalogs,
            version_query=VERSION_QUERY,
        )
        if not issues and (issue := canonical_purge_issue(connection)):
            return (issue,)
        return issues


def _proof_path(path: Path) -> bool:
    leaf = next(
        (
            path.name.removesuffix(suffix)
            for suffix in _SIDECARS
            if path.name.endswith(suffix)
        ),
        path.name,
    )
    return leaf in (CANONICAL_LEAF, REGISTRY_LEAF)


def _lock_roots(plan, prepared) -> tuple[Path, ...]:
    moves = {Path(row.target) for row in prepared.artifacts}
    paths = {path for _, path in (*plan.restore, *plan.retire)}
    paths.update(
        item.path
        for item in plan.target.items
        if item.path is not None
        and any(item.path == target or target in item.path.parents for target in moves)
    )
    paths.update(moves)
    paths.update(
        Path(row.source.path)
        for row in prepared.rollback_sources
        if row.owner_id in PROOF_OWNERS
    )
    roots = {path.parent for path in paths if _proof_path(path)}
    if any(
        any(
            part == _RECEIPTS or part.startswith(".personal-context-lifecycle-")
            for part in path.parts
        )
        or any(path == root or path in root.parents for root in roots)
        for path in moves
    ):
        raise ValueError(PROOF_UNAVAILABLE)
    return tuple(sorted(roots))


def _file_present(path: Path) -> bool:
    try:
        info = path.lstat()
    except FileNotFoundError:
        return False
    if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1:
        raise ValueError(PROOF_UNAVAILABLE)
    return True


def _check_live_root(root: Path, prepared, *, recovering: bool) -> None:
    from tldw_chatbook.Sync_Interop.recovery import recovery_adapters
    from .journal import _matches

    (sync_adapter,) = recovery_adapters()
    for leaf, validate in (
        (REGISTRY_LEAF, sync_adapter.validate),
        (CANONICAL_LEAF, _canonical_issues),
    ):
        path = root / leaf
        if _file_present(path):
            issues = validate(path)
            if issues:
                raise ValueError(
                    PROOF_PRESENT if PROOF_PRESENT in issues else PROOF_UNAVAILABLE
                )
            continue
        if (
            recovering
            and any(
                item.target == str(path)
                and item.retained
                and item.previous is not None
                and _matches(item.previous, item.retained)
                for item in prepared.artifacts
            )
            and any(row.source.path == str(path) for row in prepared.rollback_sources)
        ):
            # The native move is in flight. The authenticated snapshot must be
            # checked before either direction can publish/restore this original.
            continue
        if any(os.path.lexists(str(path) + suffix) for suffix in _SIDECARS) or (
            leaf == REGISTRY_LEAF and os.path.lexists(root / _RECEIPTS)
        ):
            raise ValueError(PROOF_UNAVAILABLE)


@contextmanager
def _held_lifecycle_lock(root: Path, session):
    """Pin purge's lock, or prove native exclusion of its first creation."""
    from tldw_chatbook.Personal_Context.lifecycle import PersonalContextLifecycle
    from tldw_chatbook.Personal_Context.purge_models import PersonalContextOwner

    from .native_files import pinned_directory
    from .storage_admission import _contains_capture_path

    if root.resolve(strict=True) != root:
        raise ValueError(PROOF_UNAVAILABLE)
    owner = PersonalContextOwner(str(root / CANONICAL_LEAF), "restore-discovery")
    path = PersonalContextLifecycle._lock_path(owner)
    if path.parent != root or not _contains_capture_path(session._roots, path):
        raise ValueError(PROOF_UNAVAILABLE)
    with pinned_directory(root) as parent:
        try:
            fd = os.open(
                path.name, os.O_RDWR | os.O_NOFOLLOW | os.O_NONBLOCK, dir_fd=parent
            )
        except FileNotFoundError:
            # Purge cannot create the lock without ordinary admission at this
            # exact path, and its stream retains that admission until close.
            # Creating it here would change the reviewed directory fingerprint.
            yield
            return
        with os.fdopen(fd, "r+b") as handle:
            info = os.fstat(handle.fileno())
            if (
                not stat.S_ISREG(info.st_mode)
                or info.st_nlink != 1
                or info.st_mode & 0o077
                or info.st_uid != os.geteuid()
            ):
                raise ValueError(PROOF_UNAVAILABLE)
            # The ordinary lifecycle stream holds ordinary storage admission,
            # which cannot nest inside maintenance. Use its same OS lock on
            # the pinned native file, without an ordinary admission lease.
            PersonalContextLifecycle._acquire_os_lock(handle, monotonic())
            named = os.stat(path.name, dir_fd=parent, follow_symlinks=False)
            if (named.st_dev, named.st_ino) != (info.st_dev, info.st_ino):
                raise ValueError(PROOF_UNAVAILABLE)
            yield


@contextmanager
def guard_replacement(plan, prepared, session, *, recovering: bool = False):
    """Hold the canonical lifecycle lock across all native moves and reversal."""
    from tldw_chatbook.Personal_Context.lifecycle import (
        PersonalContextLifecycleBusy,
        PersonalContextLifecycleError,
    )
    from .storage_admission import _contains_capture_path

    roots = _lock_roots(plan, prepared)
    if not roots:
        yield
        return
    session._check()
    if any(
        not _contains_capture_path(session._roots, root / leaf)
        for root in roots
        for leaf in (REGISTRY_LEAF, CANONICAL_LEAF)
    ):
        raise ValueError(PROOF_UNAVAILABLE)
    with ExitStack() as locks:
        try:
            for root in roots:
                locks.enter_context(_held_lifecycle_lock(root, session))
            # A read-only live SQLite open may still create WAL/SHM entries.
            # Inspect the existing private main+WAL snapshot under both locks.
            with session._discovery_reads(private_sqlite=True):
                for root in roots:
                    _check_live_root(root, prepared, recovering=recovering)
        except PersonalContextLifecycleBusy:
            raise ValueError("personal_context_restore_lifecycle_busy") from None
        except (PersonalContextLifecycleError, OSError, sqlite3.Error):
            raise ValueError(PROOF_UNAVAILABLE) from None
        yield


def verify_rollback_proof(material, cancel) -> None:
    """Check the exact original payloads, including SQLite data captured from WAL."""
    from .archive_reader import verify_sealed

    originals = {
        row.logical_id: row.owner_id
        for row in material.prepared.rollback_sources
        if row.owner_id in PROOF_OWNERS
    }
    if not originals:
        return
    files = {
        row.logical_id: row
        for row in verify_sealed(material.archive, cancel).files
        if row.logical_id in originals
    }
    if files.keys() != originals.keys():
        raise ValueError(PROOF_UNAVAILABLE)
    for key, payload in files.items():
        if payload.owner_id != originals[key]:
            raise ValueError(PROOF_UNAVAILABLE)
        _verify_private_payload(
            payload.owner_id, material.root / payload.payload, cancel
        )


def verify_incoming_proof(prepared, cancel) -> None:
    """Recheck sealed staging before publication, including historical resumes."""
    from .journal import _matches

    owners = {
        CANONICAL_LEAF: "personal_context.repository",
        REGISTRY_LEAF: "runtime.sync_state",
    }
    for item in prepared.artifacts:
        owner = owners.get(Path(item.target).name)
        if owner is None or item.candidate is None:
            continue
        path = item.candidate.path
        if _matches(item.candidate, path):
            _verify_private_payload(owner, Path(path), cancel)
        elif not _matches(item.candidate, item.target):
            # A moved candidate was already checked at its held live path.
            raise ValueError(PROOF_UNAVAILABLE)


def _verify_private_payload(owner_id: str, path: Path, cancel) -> None:
    from .owner_registry import install_adapters
    from .sqlite_validation import validate_candidate

    owner = next(owner for owner in install_adapters() if owner.owner_id == owner_id)
    issues = validate_candidate(owner, path, cancel, migrate=False)
    if issues:
        raise ValueError(
            PROOF_PRESENT if PROOF_PRESENT in issues else PROOF_UNAVAILABLE
        )
