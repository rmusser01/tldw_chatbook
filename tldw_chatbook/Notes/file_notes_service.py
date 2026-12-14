"""Disk-authoritative filesystem operations for a single File Notes root."""

from __future__ import annotations

import errno
import hashlib
import os
import stat
import tempfile
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass, replace
from functools import wraps
from pathlib import Path
from threading import RLock, current_thread
from typing import TYPE_CHECKING, BinaryIO, Literal, TypeVar, cast

from loguru import logger

from tldw_chatbook.Notes.file_notes_replica import (
    FileNotesReplica,
    ReplicaFileInfo,
    ReplicaRevisionInfo,
    REVISION_HISTORY_DEFAULT_LIMIT,
    REVISION_HISTORY_MAX_LIMIT,
)
from tldw_chatbook.Notes.file_notes_session_owner import (
    FileNotesSessionOwner,
    SessionBinding,
    SessionChange,
)
from tldw_chatbook.Utils.atomic_file_ops import HARD_LINK_UNSUPPORTED_ERRNOS
from tldw_chatbook.Utils.file_durability import (
    flush_file,
    fsync_parent_directory,
)
from tldw_chatbook.Utils.path_validation import get_safe_relative_path

if TYPE_CHECKING:
    from .recovery_review import NotesRecoveryReview

MAX_FILE_BYTES = 8_000_000
MAX_FILE_CHARS = 2_000_000
INTERACTIVE_FILE_CHARS = 200_000
LARGE_FILE_EXCERPT_CHARS = 100_000
EXACT_EXPORT_CHUNK_BYTES = 64 * 1024
SUPPORTED_EXTENSIONS = frozenset({".md", ".markdown", ".txt", ".text"})
#: How many revisions one bounded history read returns, newest first. The
#: default and its ceiling are defined once beside the replica's listing
#: API so the two layers cannot drift (PR #3016 review finding 5).
REVISION_HISTORY_LIMIT = REVISION_HISTORY_DEFAULT_LIMIT
#: The ``replica_warning`` a scan or reconcile reports while a restored
#: pairing awaits review; the workspace offers the pairing review on it.
ACTIVATION_WARNING = "Recovery activation required; replica refresh is inactive"
UTF8_BOM = b"\xef\xbb\xbf"

OperationStatus = Literal[
    "ok",
    "offline",
    "unsafe",
    "unsupported",
    "missing",
    "exists",
    "readonly",
    "conflict",
    "replica-error",
    "error",
]
_ServiceMethod = TypeVar("_ServiceMethod", bound=Callable[..., object])


def _serialized(method: _ServiceMethod) -> _ServiceMethod:
    @wraps(method)
    def wrapper(
        service: FileNotesService,
        *args: object,
        **kwargs: object,
    ) -> object:
        if method.__name__ not in {"session_changes", "close"}:
            with (
                service._session_owner._maintenance_operation(current_thread()),
                service._operation_lock,
            ):
                if method.__name__ in {"scan", "open_file", "reconcile"}:
                    with service._replica_execution_scope() as allowed:
                        previous = service._inspection_refresh_allowed
                        service._inspection_refresh_allowed = allowed
                        try:
                            if method.__name__ == "reconcile" and not allowed:
                                scan = FileNotesService.scan.__wrapped__(service)
                                return ReconcileResult(
                                    status=scan.status,
                                    entries=scan.entries,
                                    offline=scan.offline,
                                    replica_warning=ACTIVATION_WARNING,
                                )
                            return method(service, *args, **kwargs)
                        finally:
                            service._inspection_refresh_allowed = previous
                return method(service, *args, **kwargs)
        with service._operation_lock:
            return method(service, *args, **kwargs)

    return cast(_ServiceMethod, wrapper)


@dataclass(frozen=True)
class FileNoteEntry:
    """One supported regular file discovered below the selected root."""

    relative_path: str
    size: int
    mtime_ns: int
    content_hash: str
    editable: bool
    read_only_reason: str | None = None


@dataclass(frozen=True)
class OpenedFileNote:
    """Exact disk baseline and editable body for one opened note."""

    root: str
    relative_path: str
    body: str
    preserved_prefix: bytes
    content_hash: str
    newline: Literal["\n", "\r\n"]
    has_final_newline: bool
    size: int
    mtime_ns: int
    editable: bool
    read_only_reason: str | None
    protected: bool
    raw_bytes: bytes
    character_count: int
    is_excerpt: bool
    replica_warning: str | None = None

    @property
    def frontmatter_lines(self) -> int:
        """Return how many lines of YAML frontmatter are hidden from `body`.

        ``preserved_prefix`` holds the BOM (if any) followed by the
        frontmatter block ``_parse_opened`` split off, and
        ``_serialize_body`` writes it back untouched -- so the editor
        hides text it is faithfully preserving, with nothing on screen
        saying so (task-32264). This is the fact the editor needs to say
        it; ``0`` means there is no frontmatter.
        """
        block = self.preserved_prefix.removeprefix(UTF8_BOM)
        return len(block.splitlines()) if block else 0


@dataclass(frozen=True)
class OperationResult:
    """Typed result for an expected filesystem or recovery outcome."""

    status: OperationStatus
    relative_path: str
    destination_path: str | None = None
    content_hash: str | None = None
    replica_warning: str | None = None
    message: str | None = None

    @property
    def succeeded(self) -> bool:
        """Return whether the disk mutation completed."""
        return self.status == "ok"


@dataclass(frozen=True)
class ScanResult:
    """Supported files currently visible under the selected root."""

    status: Literal["ok", "offline"]
    entries: tuple[FileNoteEntry, ...] = ()
    offline: bool = False
    replica_warning: str | None = None


@dataclass(frozen=True)
class ReconcileResult:
    """Disk scan plus root-scoped replica projection changes."""

    status: Literal["ok", "offline"]
    entries: tuple[FileNoteEntry, ...] = ()
    created: tuple[str, ...] = ()
    modified: tuple[str, ...] = ()
    deleted: tuple[str, ...] = ()
    offline: bool = False
    replica_warning: str | None = None
    # task-11: True when the discovery signature matched the previous
    # reconcile and this result is the cached projection with empty change
    # sets. Pollers use it to back off; one-off callers keep the historical
    # default (False) and treat every result as fresh activity.
    vault_unchanged: bool = False


@dataclass(frozen=True)
class RevisionHistoryResult:
    """Bounded revision listing for one replicated file."""

    entries: tuple[ReplicaRevisionInfo, ...] = ()
    replica_warning: str | None = None


@dataclass(frozen=True)
class _ObservedFile:
    relative_path: str
    size: int
    mtime_ns: int
    device: int = 0
    inode: int = 0


class ScanCancelled(Exception):
    """Raised when a caller abandons a scan while it is still walking.

    task-32121: ``scan`` holds the service's operation lock for its whole
    run, so a scan of an enormous tree (a home directory picked by
    accident) kept the lock long after the UI had given up on it, and
    every later folder change queued behind it for the rest of the
    session. The caller now hands in a cancel check and the walk stops
    cooperatively -- releasing the lock -- instead of running to the end.
    """


#: How many walked entries pass before ``scan`` reports progress again.
SCAN_PROGRESS_INTERVAL = 200

#: task-11: bounded-walk limits, mirroring the sync watcher's discovery
#: bounds (``notes_sync_runtime``'s ``ImportBounds`` max_files/max_entries/
#: max_depth). Truncation semantics: once ``WALK_MAX_FILES`` supported
#: files (or ``WALK_MAX_ENTRIES`` total directory entries) have been
#: observed, the walk stops early, the overflow is logged, and the run
#: proceeds with the observed prefix -- sorted lexicographic DFS makes
#: that prefix deterministic, so the discovery signature stays stable
#: across ticks. A truncated walk folds into ``had_walk_error`` so the
#: deletion diff never mistakes the invisible tail for deletions, and
#: directories nested deeper than ``WALK_MAX_DEPTH`` are not descended
#: into at all. Changes entirely beyond the caps are invisible to this
#: service, exactly as they are invisible to the sync watcher.
WALK_MAX_FILES = 1_000
WALK_MAX_ENTRIES = 10_000
WALK_MAX_DEPTH = 32


class FileNotesService:
    """Operate on one canonical notes root while disk remains authoritative."""

    def __init__(
        self,
        root: str | os.PathLike[str],
        replica: FileNotesReplica | None,
        *,
        operation_lock: RLock | None = None,
        session_owner: FileNotesSessionOwner | None = None,
        session_binding: SessionBinding | None = None,
    ) -> None:
        """Bind the service to one canonical root and optional SQLite replica.

        Args:
            root: Filesystem directory kept authoritative by this service.
            replica: Optional SQLite search and recovery replica.
            operation_lock: Optional lock shared by services using one replica.
            session_owner: Optional process owner for session-change publication.
            session_binding: Root generation used to reject late publications.

        Raises:
            ValueError: If only one session dependency is supplied or the
                binding belongs to another root.
        """
        self.root = Path(root).expanduser().resolve(strict=False)
        self.root_key = str(self.root)
        self._replica = replica
        self._operation_lock = operation_lock or RLock()
        if (session_owner is None) != (session_binding is None):
            raise ValueError(
                "session_owner and session_binding must be supplied together"
            )
        if session_owner is None:
            session_owner = FileNotesSessionOwner()
            session_binding = session_owner.select_root(self.root)
        assert session_binding is not None
        if session_binding.root_key != self.root_key:
            raise ValueError("session binding belongs to another File Notes root")
        self._session_owner = session_owner
        self._session_binding = session_binding
        self._entry_cache: dict[str, FileNoteEntry] = {}
        self._pending_replica_moves: dict[str, str] = {}
        self._hidden_tombstones_swept = False
        self._inspection_refresh_allowed = False
        # task-11: the signature gate's private state. The signature is the
        # previous finished walk's (path, device, inode, size, mtime_ns)
        # inventory; ``_last_reconcile_result`` is that walk's successful
        # CLEAN projection (a warning-carrying pass is never cached -- see
        # ``reconcile``), replayed with emptied change sets while the vault
        # stays still. Only ``reconcile`` writes either field -- ``scan``
        # deliberately does not seed them, because the first reconcile
        # after a scan must still run the full replica diff (external
        # deletions while the surface was closed are caught there).
        self._last_walk_signature: tuple[object, ...] | None = None
        self._last_reconcile_result: ReconcileResult | None = None
        # task-11 (review M4): one-shot-per-episode truncation logging --
        # the poll would otherwise re-log a bounded vault every pass.
        self._walk_truncation_logged = False
        with session_owner._lock:
            session_owner._maintenance_file_sources.add(self)

    @contextmanager
    def _replica_execution_scope(self):
        """Keep the selected folder and installed replica admitted in this worker."""
        from tldw_chatbook.Backup_Recovery.activation import execution_scope

        if self._replica is not None and not isinstance(
            self._replica, FileNotesReplica
        ):
            yield False
            return
        replica_path = (
            Path(self._replica.db_path)
            if self._replica is not None and not self._replica.is_memory_db
            else None
        )
        owners = ("notes.file_notes",)
        with (
            execution_scope(owners, self.root) as root_allowed,
            execution_scope(owners, replica_path) as replica_allowed,
        ):
            allowed = root_allowed and replica_allowed
            if allowed:
                from .recovery_review import file_paths, require_pairing

                try:
                    require_pairing("notes.file_notes", file_paths(self))
                except (PermissionError, ValueError):
                    allowed = False
            yield allowed

    @_serialized
    def preview_recovery(self) -> NotesRecoveryReview:
        """Compare current disk bytes and the retained replica without refreshing it."""
        from .recovery_review import review_pairing

        return review_pairing("notes.file_notes", self, self.root)

    @_serialized
    def approve_recovery(self, review: NotesRecoveryReview) -> NotesRecoveryReview:
        """Recheck complete pairing evidence and approve only File Notes."""
        from .recovery_review import review_pairing

        return review_pairing("notes.file_notes", self, self.root, expected=review)

    @property
    @_serialized
    def session_changes(self) -> tuple[SessionChange, ...]:
        """Return owner-wide changes for the current root session.

        Returns:
            An immutable snapshot of the owner's current-root session history.
        """
        snapshot = self._session_owner.snapshot(self._session_binding)
        return tuple(item.change for item in snapshot.changes)

    @_serialized
    def close(self) -> None:
        """Close the bound replica after any active service operation."""
        replica = self._replica
        self._replica = None
        if replica is not None:
            replica.close()

    def _hidden_file_still_on_disk(self, relative_path: str) -> bool:
        """Whether the dot-directory rule merely HID this path (task-32552).

        The one question both forget sites ask, because forgetting a row is
        destructive: a tombstone row is where a deleted file's ``raw_bytes``
        live (``FileNotesReplica.mark_deleted`` retains them and
        ``get_restore_bytes`` is their only reader), so dropping it destroys
        the user's only way back through **Restore**. A hidden path that is
        STILL ON DISK was never deleted -- the new rule just stopped visiting
        it, and its row is stale index, not a recovery copy. A hidden path
        that is gone was genuinely deleted, and its tombstone is the last
        copy there is. Anything unresolvable (``_safe_path`` rejects ``.git``
        and symlink traversal) counts as "cannot confirm", which keeps it.

        Args:
            relative_path: File path relative to the notes root.

        Returns:
            ``True`` only for a path under a dot-directory that is still
            present on disk.
        """
        if not _under_hidden_directory(relative_path):
            return False
        try:
            return os.path.lexists(self._safe_path(relative_path))
        except (ValueError, OSError):
            return False

    def _forget_hidden_tombstones(self) -> str | None:
        """Drop tombstones for files the dot-directory rule hid (task-32552).

        The reconcile below forgets a hidden file the walk stops reporting,
        but only while the replica still lists it as active: ``old_files`` is
        ``list_active_files``, so a row a build without the dot-directory
        rule had already tombstoned is never revisited and "Recently deleted"
        names it forever -- for a file that is still on disk, which Restore
        would then refuse as "exists". Both read seams sweep those rows.

        A one-shot migration, not a standing pass: after it runs, the only
        hidden tombstones this build creates are the ones it deliberately
        KEPT (a hidden file genuinely deleted -- see
        ``_hidden_file_still_on_disk``), and re-examining those forever would
        be a `lexists` per row per scan for no possible change.

        Returns:
            A replica warning, or ``None``.
        """
        replica = self._replica
        if replica is None or self._hidden_tombstones_swept:
            return None
        try:
            for relative_path in replica.list_deleted(self.root_key):
                if self._hidden_file_still_on_disk(relative_path):
                    replica.forget_file(self.root_key, relative_path)
        except Exception as error:
            # Not marked done: a transient replica error must not cost the
            # migration for the life of the service. Retrying is safe --
            # ``forget_file`` on a row already gone is a no-op.
            return _replica_warning(error)
        self._hidden_tombstones_swept = True
        return None

    @_serialized
    def scan(
        self,
        *,
        should_cancel: Callable[[], bool] | None = None,
        on_progress: Callable[[int], None] | None = None,
    ) -> ScanResult:
        """Scan supported regular files without following symlinks.

        Args:
            should_cancel: Optional check consulted between directories and
                between files. When it returns True the scan stops and the
                operation lock is released instead of being held to the end.
            on_progress: Optional callback receiving the number of
                directory entries seen so far, called every
                :data:`SCAN_PROGRESS_INTERVAL` entries and once at the end
                of the walk.

        Returns:
            Current file entries and any replica warning.

        Raises:
            ScanCancelled: If ``should_cancel`` returned True mid-scan.
        """
        if not self._root_is_online():
            return ScanResult(status="offline", offline=True)

        entries: list[FileNoteEntry] = []
        warning: str | None = (
            self._forget_hidden_tombstones()
            if self._inspection_refresh_allowed
            else ACTIVATION_WARNING
        )
        observed, uncertain_paths, _ = self._walk_candidates(
            should_cancel=should_cancel,
            on_progress=on_progress,
        )
        replica = self._replica
        rowids: dict[str, int | None] = {}
        version = 0
        if (
            observed
            and self._inspection_refresh_allowed
            and type(replica) is FileNotesReplica
        ):
            try:
                version, rowids = replica._scan_search_rows(
                    self.root_key, observed.keys()
                )
            except Exception:
                pass  # The existing per-file write still reports replica failures.
        for relative_path, observed_file in observed.items():
            if should_cancel is not None and should_cancel():
                raise ScanCancelled()
            try:
                entry, replica_warning = self._scan_entry(
                    relative_path,
                    refresh_replica=self._inspection_refresh_allowed,
                    scan_replica=replica,
                    scan_version=version,
                    scan_rowid=rowids.get(relative_path),
                )
            except (OSError, ValueError):
                entries.append(_unreadable_entry(observed_file))
                continue
            entries.append(entry)
            warning = _merge_warnings(warning, replica_warning)
        entries.extend(
            FileNoteEntry(
                relative_path=relative_path,
                size=0,
                mtime_ns=0,
                content_hash="",
                editable=False,
                read_only_reason="unreadable",
            )
            for relative_path in uncertain_paths
        )
        entries.sort(key=lambda entry: entry.relative_path)
        self._entry_cache = {entry.relative_path: entry for entry in entries}
        return ScanResult(
            status="ok",
            entries=tuple(entries),
            replica_warning=warning,
        )

    @_serialized
    def open_file(self, relative_path: str) -> OpenedFileNote:
        """Read a supported file from disk and record its exact-byte replica.

        Args:
            relative_path: File path relative to the configured notes root.

        Returns:
            The decoded note body and exact on-disk metadata.

        Raises:
            FileNotFoundError: If the notes root or file is unavailable.
            ValueError: If the path or file content is unsafe or unsupported.
            OSError: If the file cannot be read.
        """
        if not self._root_is_online():
            raise FileNotFoundError(f"File Notes root is offline: {self.root}")
        opened = self._load_file(relative_path)
        protected = False
        warning: str | None = None
        if self._replica is not None:
            try:
                protected = self._replica.is_protected(
                    self.root_key,
                    opened.relative_path,
                )
            except Exception as error:
                warning = _replica_warning(error)
        warning = _merge_warnings(
            warning,
            self._upsert_opened(opened)
            if self._inspection_refresh_allowed
            else ACTIVATION_WARNING,
        )
        return _replace_opened(
            opened,
            protected=protected,
            replica_warning=warning,
        )

    @_serialized
    def save_file(
        self,
        opened: OpenedFileNote,
        body: str,
        *,
        session_key: str,
    ) -> OperationResult:
        """Atomically save an editable body after exact hash checks.

        Args:
            opened: Snapshot returned by :meth:`open_file`.
            body: Replacement note body.
            session_key: Editing-session identifier for protected checkpoints.

        Returns:
            Save status, resulting hash, and any replica warning.
        """
        relative_path = opened.relative_path
        if opened.root != self.root_key:
            return _result(
                "unsafe", relative_path, "Opened note belongs to another root"
            )
        if not opened.editable:
            return _result("readonly", relative_path, opened.read_only_reason)
        if not self._root_is_online():
            return _result("offline", relative_path)
        try:
            path = self._safe_path(relative_path)
            current_bytes, current_stat = _read_regular_file(path)
        except ValueError as error:
            return _result("unsafe", relative_path, str(error))
        except FileNotFoundError:
            return _result("missing", relative_path)
        except OSError as error:
            return _result("error", relative_path, str(error))

        current_hash = _digest(current_bytes)
        if current_hash != opened.content_hash:
            return _result("conflict", relative_path, "Disk bytes changed")

        new_bytes = _serialize_body(opened, body)
        if len(body) > MAX_FILE_CHARS or len(new_bytes) > MAX_FILE_BYTES:
            return _result("readonly", relative_path, "Edited content exceeds limits")

        warning: str | None = None
        protected = opened.protected
        if self._replica is not None:
            try:
                protected = self._replica.is_protected(
                    self.root_key,
                    relative_path,
                )
            except Exception as error:
                warning = _replica_warning(error)
                if opened.protected:
                    return _result(
                        "replica-error",
                        relative_path,
                        "Protected path status is unavailable",
                        warning=warning,
                    )
        if protected:
            if self._replica is None:
                return _result(
                    "replica-error",
                    relative_path,
                    "Protected saves require the replica",
                )
            if not session_key:
                return _result(
                    "replica-error",
                    relative_path,
                    "Protected saves require an editing session key",
                )
            try:
                self._replica.checkpoint(
                    self.root_key,
                    relative_path,
                    current_bytes,
                    content_hash=current_hash,
                    session_key=session_key,
                )
            except Exception as error:
                return _result(
                    "replica-error",
                    relative_path,
                    "Could not commit the protected pre-edit checkpoint",
                    warning=_replica_warning(error),
                )

        temporary_path: str | None = None
        try:
            descriptor, temporary_path = tempfile.mkstemp(
                prefix=f"{path.name}.",
                suffix=".tmp",
                dir=path.parent,
            )
            with os.fdopen(descriptor, "wb") as temporary:
                temporary.write(new_bytes)
                temporary.flush()
                file_mode = stat.S_IMODE(current_stat.st_mode)
                fchmod = getattr(os, "fchmod", None)
                if fchmod is not None:
                    fchmod(temporary.fileno(), file_mode)
                # task-32896: not Utils.atomic_file_ops -- that helper
                # publishes as soon as it has the bytes, leaving no seam for
                # the content-hash recheck two lines below (nor for the
                # preserved file mode). The barriers are added in place so
                # the recheck survives.
                flush_file(temporary.fileno())
            if fchmod is None:
                os.chmod(temporary_path, file_mode)

            rechecked_bytes, _ = _read_regular_file(path)
            if _digest(rechecked_bytes) != opened.content_hash:
                return _result("conflict", relative_path, "Disk bytes changed")
            os.replace(temporary_path, path)
            temporary_path = None
            fsync_parent_directory(path.parent)
        except FileNotFoundError:
            return _result("missing", relative_path)
        except OSError as error:
            return _result("error", relative_path, str(error))
        finally:
            if temporary_path is not None:
                try:
                    os.unlink(temporary_path)
                except OSError as error:
                    logger.warning(
                        "Could not remove File Notes temporary file '{}': {}",
                        temporary_path,
                        error,
                    )

        new_hash = _digest(new_bytes)
        return self._finish_published_file(
            "modified",
            relative_path,
            path,
            new_bytes,
            content_hash=new_hash,
            warning=warning,
        )

    @_serialized
    def save_copy(
        self,
        opened: OpenedFileNote,
        body: str,
        destination_path: str,
    ) -> OperationResult:
        """Save an opened note's exact format to a new path without clobbering.

        Args:
            opened: Snapshot whose encoding and frontmatter are preserved.
            body: Note body to write.
            destination_path: New path relative to the notes root.

        Returns:
            Copy status, resulting hash, and any replica warning.
        """
        if opened.root != self.root_key:
            return _result(
                "unsafe",
                destination_path,
                "Opened note belongs to another root",
            )
        if not opened.editable:
            return _result("readonly", destination_path, opened.read_only_reason)
        if not self._root_is_online():
            return _result("offline", destination_path)
        try:
            path = self._safe_path(destination_path)
        except ValueError as error:
            return _result("unsafe", destination_path, str(error))
        if not self._is_supported(path):
            return _result("unsupported", destination_path)

        raw_bytes = _serialize_body(opened, body)
        if len(body) > MAX_FILE_CHARS or len(raw_bytes) > MAX_FILE_BYTES:
            return _result(
                "readonly", destination_path, "Edited content exceeds limits"
            )

        flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL
        flags |= getattr(os, "O_NOFOLLOW", 0)
        try:
            descriptor = os.open(path, flags, 0o666)
        except FileExistsError:
            return _result("exists", destination_path)
        except OSError as error:
            if error.errno in {errno.ELOOP, errno.ENOTDIR}:
                return _result("unsafe", destination_path, str(error))
            return _result("error", destination_path, str(error))
        try:
            with os.fdopen(descriptor, "wb") as destination:
                destination.write(raw_bytes)
        except OSError as error:
            try:
                os.unlink(path)
            except OSError:
                pass
            return _result("error", destination_path, str(error))

        content_hash = _digest(raw_bytes)
        return self._finish_published_file(
            "created",
            destination_path,
            path,
            raw_bytes,
            content_hash=content_hash,
        )

    @_serialized
    def export_exact_file(
        self,
        opened: OpenedFileNote,
        destination_path: str,
    ) -> OperationResult:
        """Stream the current exact source bytes to one absent root path.

        The source digest is compared with the opened baseline after streaming
        to a same-directory temporary file. Only a matching stream is linked
        to the absent destination, so a changed source never publishes a
        partial copy and an existing destination is never replaced.

        Args:
            opened: Exact disk baseline returned by :meth:`open_file`.
            destination_path: New path relative to the notes root.

        Returns:
            Export status and the exact streamed content hash.
        """
        if opened.root != self.root_key:
            return _result(
                "unsafe",
                destination_path,
                "Opened note belongs to another root",
            )
        if not self._root_is_online():
            return _result("offline", destination_path)
        try:
            source_path = self._safe_path(opened.relative_path)
            destination = self._safe_path(destination_path)
        except ValueError as error:
            return _result("unsafe", destination_path, str(error))
        if not self._is_supported(destination):
            return _result("unsupported", destination_path)

        source_flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0)
        try:
            source_descriptor = os.open(source_path, source_flags)
        except FileNotFoundError:
            return _result("missing", destination_path)
        except OSError as error:
            if error.errno in {errno.ELOOP, errno.ENOTDIR}:
                return _result("unsafe", destination_path, str(error))
            return _result("error", destination_path, str(error))

        temporary_descriptor = -1
        temporary_path: str | None = None
        digest = hashlib.sha256()
        try:
            source_stat = os.fstat(source_descriptor)
            if not stat.S_ISREG(source_stat.st_mode):
                return _result(
                    "unsafe",
                    destination_path,
                    f"unsafe non-regular file: {opened.relative_path}",
                )
            try:
                temporary_descriptor, temporary_path = tempfile.mkstemp(
                    prefix=f".{destination.name}.",
                    suffix=".tmp",
                    dir=destination.parent,
                )
            except OSError as error:
                return _result("error", destination_path, str(error))
            assert temporary_path is not None
            with os.fdopen(source_descriptor, "rb") as source:
                source_descriptor = -1
                with os.fdopen(temporary_descriptor, "wb") as target:
                    temporary_descriptor = -1
                    while chunk := source.read(EXACT_EXPORT_CHUNK_BYTES):
                        target.write(chunk)
                        digest.update(chunk)
                    target.flush()
                    fchmod = getattr(os, "fchmod", None)
                    if fchmod is not None:
                        fchmod(target.fileno(), stat.S_IMODE(source_stat.st_mode))
                    # task-32896: not Utils.atomic_file_ops -- this streams
                    # from an open source fd rather than holding the bytes,
                    # and rechecks source identity before publishing.
                    flush_file(target.fileno())
            if fchmod is None:
                os.chmod(temporary_path, stat.S_IMODE(source_stat.st_mode))
            content_hash = digest.hexdigest()
            current_source_stat = os.lstat(source_path)
            source_identity = (
                source_stat.st_dev,
                source_stat.st_ino,
                source_stat.st_size,
                source_stat.st_mtime_ns,
            )
            current_source_identity = (
                current_source_stat.st_dev,
                current_source_stat.st_ino,
                current_source_stat.st_size,
                current_source_stat.st_mtime_ns,
            )
            if (
                content_hash != opened.content_hash
                or current_source_identity != source_identity
            ):
                return _result(
                    "conflict",
                    destination_path,
                    "Source bytes changed during exact export",
                )
            try:
                os.link(temporary_path, destination, follow_symlinks=False)
            except FileExistsError:
                return _result("exists", destination_path)
            except OSError as error:
                if error.errno in {errno.ELOOP, errno.ENOTDIR}:
                    return _result("unsafe", destination_path, str(error))
                return _result("error", destination_path, str(error))
            # Every handler above returns, so reaching here means the link
            # published; persist the directory entry that names it.
            fsync_parent_directory(destination.parent)
        except OSError as error:
            return _result("error", destination_path, str(error))
        finally:
            if source_descriptor >= 0:
                os.close(source_descriptor)
            if temporary_descriptor >= 0:
                os.close(temporary_descriptor)
            if temporary_path is not None:
                try:
                    os.unlink(temporary_path)
                except OSError as error:
                    logger.warning(
                        "Could not remove a File Notes export temporary: {}",
                        type(error).__name__,
                    )

        self._record_session_change(SessionChange("created", destination_path))
        return OperationResult(
            status="ok",
            relative_path=destination_path,
            content_hash=content_hash,
        )

    @_serialized
    def create_file(self, relative_path: str, body: str = "") -> OperationResult:
        """Create one supported UTF-8 file with an exclusive filesystem open.

        Args:
            relative_path: New file path relative to the notes root.
            body: Initial UTF-8 note content.

        Returns:
            Creation status, resulting hash, and any replica warning.
        """
        if not self._root_is_online():
            return _result("offline", relative_path)
        try:
            path = self._safe_path(relative_path)
        except ValueError as error:
            return _result("unsafe", relative_path, str(error))
        if not self._is_supported(path):
            return _result("unsupported", relative_path)
        raw_bytes = body.encode("utf-8")
        if len(body) > MAX_FILE_CHARS or len(raw_bytes) > MAX_FILE_BYTES:
            return _result("readonly", relative_path, "Content exceeds limits")

        flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL
        flags |= getattr(os, "O_NOFOLLOW", 0)
        try:
            descriptor = os.open(path, flags, 0o666)
        except FileExistsError:
            return _result("exists", relative_path)
        except OSError as error:
            if error.errno in {errno.ELOOP, errno.ENOTDIR}:
                return _result("unsafe", relative_path, str(error))
            return _result("error", relative_path, str(error))
        try:
            with os.fdopen(descriptor, "wb") as destination:
                destination.write(raw_bytes)
        except OSError as error:
            try:
                os.unlink(path)
            except OSError:
                pass
            return _result("error", relative_path, str(error))

        content_hash = _digest(raw_bytes)
        return self._finish_published_file(
            "created",
            relative_path,
            path,
            raw_bytes,
            content_hash=content_hash,
        )

    @_serialized
    def move_file(
        self,
        relative_path: str,
        destination_path: str,
    ) -> OperationResult:
        """Move a file without clobbering by linking then unlinking the source.

        Args:
            relative_path: Existing file path relative to the notes root.
            destination_path: New path relative to the notes root.

        Returns:
            Move status and any replica warning.
        """
        if not self._root_is_online():
            return _result("offline", relative_path, destination=destination_path)
        try:
            source = self._safe_path(relative_path)
            destination = self._safe_path(destination_path)
            if not self._is_supported(source) or not self._is_supported(destination):
                return _result(
                    "unsupported",
                    relative_path,
                    destination=destination_path,
                )
            source_stat = os.lstat(source)
            if not stat.S_ISREG(source_stat.st_mode):
                return _result(
                    "unsafe",
                    relative_path,
                    "Source is not a regular file",
                    destination=destination_path,
                )
        except ValueError as error:
            return _result(
                "unsafe",
                relative_path,
                str(error),
                destination=destination_path,
            )
        except FileNotFoundError:
            return _result("missing", relative_path, destination=destination_path)
        except OSError as error:
            return _result(
                "error",
                relative_path,
                str(error),
                destination=destination_path,
            )
        try:
            os.link(source, destination, follow_symlinks=False)
        except FileExistsError:
            return _result("exists", relative_path, destination=destination_path)
        except OSError as error:
            return _result(
                "error",
                relative_path,
                str(error),
                destination=destination_path,
            )
        try:
            os.unlink(source)
        except OSError as error:
            rollback_error: OSError | None = None
            try:
                os.unlink(destination)
            except OSError as caught:
                rollback_error = caught
            message = str(error)
            if rollback_error is not None:
                message = f"{message}; destination rollback failed: {rollback_error}"
            return _result(
                "error",
                relative_path,
                message,
                destination=destination_path,
            )

        warning: str | None = None
        try:
            moved = self._load_file(destination_path)
        except (OSError, ValueError) as error:
            warning = f"Replica refresh failed: {error}"
        else:
            warning = self._move_opened(relative_path, moved)
        self._pending_replica_moves.pop(destination_path, None)
        for pending_source, pending_destination in tuple(
            self._pending_replica_moves.items()
        ):
            if pending_destination == relative_path:
                self._pending_replica_moves[pending_source] = destination_path
        if warning is None:
            self._pending_replica_moves.pop(relative_path, None)
        else:
            self._pending_replica_moves[relative_path] = destination_path
        self._record_session_change(
            SessionChange("moved", relative_path, destination_path)
        )
        return OperationResult(
            status="ok",
            relative_path=relative_path,
            destination_path=destination_path,
            replica_warning=warning,
        )

    @_serialized
    def delete_file(
        self,
        relative_path: str,
        *,
        expected_hash: str | None = None,
    ) -> OperationResult:
        """Commit a recovery tombstone, recheck bytes, and only then unlink.

        Args:
            relative_path: File path relative to the notes root.
            expected_hash: Optional digest required to match current disk bytes.

        Returns:
            Deletion status, deleted-content hash, and any replica warning.
        """
        if not self._root_is_online():
            return _result("offline", relative_path)
        try:
            path = self._safe_path(relative_path)
            if not self._is_supported(path):
                return _result("unsupported", relative_path)
            observed_stat = os.lstat(path)
            if not stat.S_ISREG(observed_stat.st_mode):
                return _result("unsafe", relative_path, "Not a regular file")
            if self._replica is None:
                return _result(
                    "replica-error",
                    relative_path,
                    "Delete requires the recovery replica",
                )
            raw_bytes, file_stat = _read_regular_file(path)
        except ValueError as error:
            return _result("unsafe", relative_path, str(error))
        except FileNotFoundError:
            return _result("missing", relative_path)
        except OSError as error:
            return _result("error", relative_path, str(error))

        content_hash = _digest(raw_bytes)
        if expected_hash is not None and content_hash != expected_hash:
            return _result("conflict", relative_path, "Disk bytes changed")
        decoded_text = _decode_for_replica(raw_bytes)
        try:
            self._replica.upsert_file(
                self.root_key,
                relative_path,
                raw_bytes,
                content_hash=content_hash,
                decoded_text=decoded_text,
                size=len(raw_bytes),
                mtime_ns=file_stat.st_mtime_ns,
            )
            self._replica.prepare_deletion(
                self.root_key,
                relative_path,
                raw_bytes,
                content_hash=content_hash,
                decoded_text=decoded_text,
            )
        except Exception as error:
            return _result(
                "replica-error",
                relative_path,
                "Could not commit deletion recovery data",
                warning=_replica_warning(error),
            )

        try:
            rechecked_bytes, _ = _read_regular_file(path)
        except (OSError, ValueError) as error:
            warning = self._clear_tombstone(relative_path)
            return _result(
                "error",
                relative_path,
                str(error),
                warning=warning,
            )
        if _digest(rechecked_bytes) != content_hash:
            warning = self._clear_tombstone(relative_path)
            return _result(
                "conflict",
                relative_path,
                "Disk bytes changed",
                warning=warning,
            )
        try:
            os.unlink(path)
        except OSError as error:
            warning = self._clear_tombstone(relative_path)
            return _result(
                "error",
                relative_path,
                str(error),
                warning=warning,
            )

        self._record_session_change(SessionChange("deleted", relative_path))
        return OperationResult(
            status="ok",
            relative_path=relative_path,
            content_hash=content_hash,
        )

    @_serialized
    def restore_file(self, relative_path: str) -> OperationResult:
        """Restore exact tombstoned bytes with an exclusive filesystem create.

        Args:
            relative_path: Tombstoned file path relative to the notes root.

        Returns:
            Restore status, resulting hash, and any replica warning.
        """
        if not self._root_is_online():
            return _result("offline", relative_path)
        if self._replica is None:
            return _result(
                "replica-error",
                relative_path,
                "Restore requires the recovery replica",
            )
        try:
            path = self._safe_path(relative_path)
        except ValueError as error:
            return _result("unsafe", relative_path, str(error))
        if not self._is_supported(path):
            return _result("unsupported", relative_path)
        try:
            raw_bytes = self._replica.get_restore_bytes(
                self.root_key,
                relative_path,
            )
        except Exception as error:
            return _result(
                "replica-error",
                relative_path,
                "Could not load restore bytes",
                warning=_replica_warning(error),
            )
        if raw_bytes is None:
            return _result("missing", relative_path, "No tombstone exists")

        return self._restore_bytes(relative_path, path, raw_bytes)

    def _load_revision(
        self,
        relative_path: str,
        destination_path: str,
        *,
        kind: str,
        session_key: str | None,
        revision_id: int | None = None,
    ) -> tuple[OperationResult | None, bytes, str]:
        """Load one verified revision for publication.

        Args:
            relative_path: Revision's file path relative to the notes root.
            destination_path: Publication target, for refusal results.
            kind: Revision kind (``pre_edit`` or ``delete``).
            session_key: Coalescing session identifier; ``None`` selects the
                newest deletion revision.
            revision_id: Exact revision row selecting one specific deletion
                among several (PR #3016 review finding 2).

        Returns:
            A refusal result, or ``None`` plus the revision's exact bytes and
            their recorded digest (which the bytes were verified against).
        """
        if self._replica is None:
            return (
                _result(
                    "replica-error",
                    destination_path,
                    "Revision recovery requires the replica",
                ),
                b"",
                "",
            )
        try:
            self._safe_path(relative_path)
            destination = self._safe_path(destination_path)
        except ValueError as error:
            return _result("unsafe", destination_path, str(error)), b"", ""
        if not self._is_supported(destination):
            return _result("unsupported", destination_path), b"", ""
        try:
            revision = self._replica.get_revision(
                self.root_key,
                relative_path,
                kind=kind,
                session_key=session_key,
                revision_id=revision_id,
            )
        except Exception as error:
            return (
                _result(
                    "replica-error",
                    destination_path,
                    "Could not load revision bytes",
                    warning=_replica_warning(error),
                ),
                b"",
                "",
            )
        if revision is None:
            return (
                _result(
                    "missing",
                    destination_path,
                    "Revision not found",
                ),
                b"",
                "",
            )
        raw_bytes = revision.raw_bytes
        if len(raw_bytes) > MAX_FILE_BYTES:
            return (
                _result(
                    "readonly",
                    destination_path,
                    "Revision exceeds size limits",
                ),
                b"",
                "",
            )
        if _digest(raw_bytes) != revision.content_hash:
            return (
                _result(
                    "conflict",
                    destination_path,
                    "Revision bytes do not match the stored hash",
                ),
                b"",
                "",
            )
        return None, raw_bytes, revision.content_hash

    @_serialized
    def list_revision_history(
        self,
        relative_path: str,
        *,
        limit: int = REVISION_HISTORY_LIMIT,
    ) -> RevisionHistoryResult:
        """List one file's stored revisions, most recent first, bounded.

        Args:
            relative_path: File path relative to the notes root.
            limit: Maximum number of entries returned; clamped to at most
                :data:`REVISION_HISTORY_MAX_LIMIT` before the replica is
                asked (PR #3016 review finding 3).

        Returns:
            Bounded revision entries and any replica warning.
        """
        if self._replica is None or limit <= 0:
            warning = None if self._replica is not None else "Replica unavailable"
            return RevisionHistoryResult(replica_warning=warning)
        bounded_limit = min(limit, REVISION_HISTORY_MAX_LIMIT)
        try:
            return RevisionHistoryResult(
                entries=tuple(
                    self._replica.list_revisions(
                        self.root_key,
                        relative_path,
                        limit=bounded_limit,
                    )
                )
            )
        except Exception as error:
            return RevisionHistoryResult(replica_warning=_replica_warning(error))

    @_serialized
    def verify_revision(
        self,
        relative_path: str,
        *,
        kind: str,
        session_key: str | None,
        revision_id: int | None = None,
    ) -> OperationResult:
        """Compare one revision's stored bytes with its recorded digest.

        Args:
            relative_path: File path relative to the notes root.
            kind: Revision kind (``pre_edit`` or ``delete``).
            session_key: Coalescing session identifier; ``None`` selects the
                deletion revision.
            revision_id: Exact revision row (from ``list_revision_history``)
                selecting one specific deletion among several (PR #3016
                review finding 2).

        Returns:
            Verification status with a reason for every refusal.
        """
        if self._replica is None:
            return _result(
                "replica-error",
                relative_path,
                "Revision verification requires the replica",
            )
        try:
            verified = self._replica.verify_revision(
                self.root_key,
                relative_path,
                kind=kind,
                session_key=session_key,
                revision_id=revision_id,
            )
        except Exception as error:
            return _result(
                "replica-error",
                relative_path,
                "Could not read the revision",
                warning=_replica_warning(error),
            )
        if verified is None:
            return _result("missing", relative_path, "Revision not found")
        if not verified:
            return _result(
                "conflict",
                relative_path,
                "Revision bytes do not match the stored hash",
            )
        return OperationResult(status="ok", relative_path=relative_path)

    @_serialized
    def export_revision_file(
        self,
        relative_path: str,
        destination_path: str,
        *,
        kind: str,
        session_key: str | None,
        revision_id: int | None = None,
    ) -> OperationResult:
        """Exact-export one revision to an absent path, never replacing it.

        Mirrors :meth:`export_exact_file`: bytes stream to a same-directory
        temporary file whose digest must equal the revision's recorded digest
        before an ``os.link`` publishes it, so an existing destination is
        never replaced and a corrupted revision never publishes a copy.

        Args:
            relative_path: Revision's file path relative to the notes root.
            destination_path: New path relative to the notes root.
            kind: Revision kind (``pre_edit`` or ``delete``).
            session_key: Coalescing session identifier; ``None`` selects the
                newest deletion revision -- the current tombstone's own
                snapshot (PR #3016 review finding 2).
            revision_id: Exact revision row (from ``list_revision_history``)
                selecting one specific deletion among several.

        Returns:
            Export status, the exact exported content hash, and a
            durability warning when the published folder entry could not be
            fsync-confirmed (the file itself is published and recorded).
        """
        if not self._root_is_online():
            return _result("offline", destination_path)
        refusal, raw_bytes, expected_hash = self._load_revision(
            relative_path,
            destination_path,
            kind=kind,
            session_key=session_key,
            revision_id=revision_id,
        )
        if refusal is not None:
            return refusal
        assert isinstance(raw_bytes, bytes)
        try:
            destination = self._safe_path(destination_path)
        except ValueError as error:
            return _result("unsafe", destination_path, str(error))

        temporary_descriptor = -1
        temporary_path: str | None = None
        durability_warning: str | None = None
        digest = hashlib.sha256()
        try:
            try:
                temporary_descriptor, temporary_path = tempfile.mkstemp(
                    prefix=f".{destination.name}.",
                    suffix=".tmp",
                    dir=destination.parent,
                )
            except OSError as error:
                return _result("error", destination_path, str(error))
            assert temporary_path is not None
            with os.fdopen(temporary_descriptor, "wb") as target:
                temporary_descriptor = -1
                target.write(raw_bytes)
                digest.update(raw_bytes)
                target.flush()
                fchmod = getattr(os, "fchmod", None)
                if fchmod is not None:
                    fchmod(target.fileno(), 0o644)
                flush_file(target.fileno())
            if fchmod is None:
                os.chmod(temporary_path, 0o644)
            content_hash = digest.hexdigest()
            if content_hash != expected_hash:
                return _result(
                    "conflict",
                    destination_path,
                    "Revision bytes do not match the stored hash",
                )
            try:
                os.link(temporary_path, destination, follow_symlinks=False)
            except FileExistsError:
                return _result("exists", destination_path)
            except OSError as error:
                if error.errno in {errno.ELOOP, errno.ENOTDIR}:
                    return _result("unsafe", destination_path, str(error))
                return _result("error", destination_path, str(error))
            # Every handler above returns, so reaching here means the link
            # PUBLISHED: the destination now exists with verified bytes. A
            # parent-fsync failure past this point is therefore a durability
            # warning about a published file, not a failed export (PR #3016
            # review finding 9): reporting it as an error would leave an
            # unrecorded file behind and a retry that can only return
            # ``exists``.
            try:
                fsync_parent_directory(destination.parent)
            except OSError as error:
                durability_warning = (
                    "Exported exactly, but the folder entry is not "
                    f"fsync-confirmed: {error}"
                )
                logger.warning(
                    "File Notes revision export published without a confirmed "
                    "parent fsync: {}",
                    error,
                )
        except OSError as error:
            return _result("error", destination_path, str(error))
        finally:
            if temporary_descriptor >= 0:
                os.close(temporary_descriptor)
            if temporary_path is not None:
                try:
                    os.unlink(temporary_path)
                except OSError as error:
                    logger.warning(
                        "Could not remove a File Notes revision export temporary: {}",
                        type(error).__name__,
                    )

        self._record_session_change(SessionChange("created", destination_path))
        return OperationResult(
            status="ok",
            relative_path=destination_path,
            content_hash=content_hash,
            replica_warning=durability_warning,
        )

    @_serialized
    def restore_revision(
        self,
        relative_path: str,
        destination_path: str,
        *,
        kind: str,
        session_key: str | None,
        revision_id: int | None = None,
    ) -> OperationResult:
        """Restore one revision to an absent path with an exclusive create.

        Args:
            relative_path: File path relative to the notes root.
            destination_path: New path relative to the notes root.
            kind: Revision kind (``pre_edit`` or ``delete``).
            session_key: Coalescing session identifier; ``None`` selects the
                newest deletion revision -- the current tombstone's own
                snapshot (PR #3016 review finding 2).
            revision_id: Exact revision row (from ``list_revision_history``)
                selecting one specific deletion among several.

        Returns:
            Restore status, resulting hash, and any replica warning.
        """
        if not self._root_is_online():
            return _result("offline", destination_path)
        refusal, raw_bytes, _expected_hash = self._load_revision(
            relative_path,
            destination_path,
            kind=kind,
            session_key=session_key,
            revision_id=revision_id,
        )
        if refusal is not None:
            return refusal
        assert isinstance(raw_bytes, bytes)
        try:
            path = self._safe_path(destination_path)
        except ValueError as error:
            return _result("unsafe", destination_path, str(error))

        return self._restore_bytes(destination_path, path, raw_bytes)

    def _restore_bytes(
        self, relative_path: str, path: Path, raw_bytes: bytes
    ) -> OperationResult:
        # A public restore target must never expose an empty placeholder. A
        # private staging directory also preserves the normal new-file mode
        # (0666 filtered by the current umask) without widening temp access.
        warning = None
        try:
            with tempfile.TemporaryDirectory(
                prefix=".tldw-restore-", dir=path.parent, ignore_cleanup_errors=True
            ) as staging_dir:
                staged = Path(staging_dir) / "content.tmp"
                descriptor = os.open(
                    staged,
                    os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_BINARY", 0),
                    0o666,
                )
                with os.fdopen(descriptor, "wb") as output:
                    output.write(raw_bytes)
                    output.flush()
                    flush_file(output.fileno())
                _publish_restored_note(staged, path)
        except FileExistsError:
            return _result(
                "exists",
                relative_path,
                "Destination already exists; restore never replaces a file",
            )
        except FileNotFoundError:
            return _result("missing", relative_path, "Parent directory is missing")
        except OSError as error:
            if error.errno in {errno.ELOOP, errno.ENOTDIR}:
                return _result("unsafe", relative_path, str(error))
            return _result("error", relative_path, str(error))

        try:
            fsync_parent_directory(path.parent)
        except OSError as error:
            # The bytes are already visible. Keep session/replica bookkeeping
            # and report the directory durability uncertainty separately.
            warning = f"Restored, but the folder entry is not fsync-confirmed: {error}"
        return self._finish_published_file(
            "restored",
            relative_path,
            path,
            raw_bytes,
            content_hash=_digest(raw_bytes),
            warning=warning,
        )

    @_serialized
    def enforce_retention(self) -> OperationResult:
        """Apply the ADR-351 retention bounds for this service's root.

        Returns:
            Retention status and any replica warning.
        """
        if self._replica is None:
            return _result(
                "replica-error",
                self.root_key,
                "Retention requires the recovery replica",
            )
        try:
            self._replica.enforce_retention(self.root_key)
        except Exception as error:
            return _result(
                "replica-error",
                self.root_key,
                "Could not enforce replica retention",
                warning=_replica_warning(error),
            )
        return OperationResult(status="ok", relative_path=self.root_key)

    @_serialized
    def reconcile(self) -> ReconcileResult:
        """Project external create/modify/delete changes into the replica.

        task-11: the walk runs first so its (path, device, inode, size,
        mtime_ns) signature can gate everything after it. When the
        signature matches the previous CLEAN reconcile and no replica
        move is still pending, the second lstat/read pass, the
        ``list_active_files`` read, the diff, and the sort are all skipped
        and the cached projection is replayed with empty change sets. A
        pass with a warning, uncertain file read, or incomplete walk is a
        degraded projection -- rows it should have written may be missing --
        so it never arms the gate: the next tick re-runs the full pass and self-heals the
        moment the replica recovers, exactly as the pre-gate code's
        every-tick re-diff did. Pending replica moves always force the
        full pass -- their retry can make progress without any disk
        movement.

        Returns:
            Reconciled entries, external change sets, and any replica warning.
        """
        if not self._root_is_online():
            return ReconcileResult(status="offline", offline=True)

        observed, uncertain_paths, had_walk_error = self._walk_candidates()
        signature = self._walk_signature(observed, had_walk_error)
        if (
            signature == self._last_walk_signature
            and self._last_reconcile_result is not None
            and not self._pending_replica_moves
            and not uncertain_paths
            and not had_walk_error
        ):
            previous = self._last_reconcile_result
            return replace(
                previous,
                created=(),
                modified=(),
                deleted=(),
                vault_unchanged=True,
            )
        self._last_walk_signature = signature

        old_files: dict[str, ReplicaFileInfo] | None = None
        warning: str | None = self._forget_hidden_tombstones()
        if self._replica is not None:
            try:
                old_files = {
                    item.relative_path: item
                    for item in self._replica.list_active_files(self.root_key)
                }
            except Exception as error:
                warning = _merge_warnings(warning, _replica_warning(error))
        else:
            warning = _merge_warnings(warning, "Replica unavailable")

        pending_move_entries: dict[str, FileNoteEntry] = {}
        pending_move_sources: set[str] = set()
        if old_files is not None and self._replica is not None:
            for source_path, destination_path in tuple(
                self._pending_replica_moves.items()
            ):
                if source_path not in old_files:
                    self._pending_replica_moves.pop(source_path, None)
                    continue
                source_info = old_files[source_path]
                if source_path in observed:
                    moved_info, move_warning = self._materialize_pending_move(
                        source_path,
                        fallback_mtime_ns=source_info.mtime_ns,
                    )
                    warning = _merge_warnings(warning, move_warning)
                    if moved_info is not None:
                        old_files[moved_info.relative_path] = moved_info
                    continue
                if destination_path not in observed:
                    if had_walk_error:
                        continue
                    moved_info, move_warning = self._materialize_pending_move(
                        source_path,
                        fallback_mtime_ns=source_info.mtime_ns,
                    )
                    warning = _merge_warnings(warning, move_warning)
                    if moved_info is None:
                        pending_move_sources.add(source_path)
                        continue
                    old_files.pop(source_path, None)
                    old_files[moved_info.relative_path] = moved_info
                    continue
                try:
                    moved, move_warning = self._scan_entry(
                        destination_path, refresh_replica=True, moved_from=source_path
                    )
                except (OSError, ValueError):
                    pending_move_sources.add(source_path)
                    continue
                if move_warning is not None:
                    warning = _merge_warnings(warning, move_warning)
                    pending_move_sources.add(source_path)
                    pending_move_entries[destination_path] = moved
                    continue
                self._pending_replica_moves.pop(source_path, None)
                old_files.pop(source_path, None)
                old_files[destination_path] = ReplicaFileInfo(
                    relative_path=destination_path,
                    content_hash=moved.content_hash,
                    size=moved.size,
                    mtime_ns=moved.mtime_ns,
                )

        entries: list[FileNoteEntry] = []
        created: list[str] = []
        modified: list[str] = []
        for relative_path, observed_file in observed.items():
            pending_move = pending_move_entries.get(relative_path)
            if pending_move is not None:
                entries.append(pending_move)
                continue
            previous = None if old_files is None else old_files.get(relative_path)
            cached = self._entry_cache.get(relative_path)
            replica_matches = (
                previous is not None
                and previous.size == observed_file.size
                and previous.mtime_ns == observed_file.mtime_ns
            )
            cache_matches = (
                cached is not None
                and cached.size == observed_file.size
                and cached.mtime_ns == observed_file.mtime_ns
            )
            unchanged = replica_matches or (old_files is None and cache_matches)
            if unchanged:
                if cache_matches:
                    assert cached is not None
                    entries.append(cached)
                else:
                    assert previous is not None
                    oversized = observed_file.size > MAX_FILE_BYTES
                    entries.append(
                        FileNoteEntry(
                            relative_path=relative_path,
                            size=observed_file.size,
                            mtime_ns=observed_file.mtime_ns,
                            content_hash=previous.content_hash,
                            editable=not oversized,
                            read_only_reason=("too-many-bytes" if oversized else None),
                        )
                    )
                continue

            try:
                entry, replica_warning = self._scan_entry(
                    relative_path, refresh_replica=True
                )
            except (OSError, ValueError):
                entries.append(_unreadable_entry(observed_file))
                uncertain_paths.add(relative_path)
                continue
            entries.append(entry)
            warning = _merge_warnings(warning, replica_warning)
            if previous is None:
                if old_files is not None:
                    created.append(relative_path)
            elif entry.content_hash != previous.content_hash:
                modified.append(relative_path)

        entries.extend(
            FileNoteEntry(
                relative_path=relative_path,
                size=0,
                mtime_ns=0,
                content_hash="",
                editable=False,
                read_only_reason="unreadable",
            )
            for relative_path in uncertain_paths
            if relative_path not in observed
        )
        deleted: list[str] = []
        if old_files is not None and not had_walk_error:
            missing = sorted(
                set(old_files) - set(observed) - uncertain_paths - pending_move_sources
            )
            for relative_path in missing:
                try:
                    assert self._replica is not None
                    if self._hidden_file_still_on_disk(relative_path):
                        # task-32552: indexed before dot-directories were
                        # hidden, and STILL ON DISK -- so it is forgotten,
                        # not tombstoned as "Recently deleted". A hidden
                        # path that is gone falls through and is tombstoned
                        # as before: that row is the user's only copy.
                        self._replica.forget_file(self.root_key, relative_path)
                        continue
                    self._replica.mark_deleted(self.root_key, relative_path)
                except Exception as error:
                    warning = _merge_warnings(warning, _replica_warning(error))
                    continue
                deleted.append(relative_path)
        entries.sort(key=lambda entry: entry.relative_path)
        self._entry_cache = {entry.relative_path: entry for entry in entries}
        result = ReconcileResult(
            status="ok",
            entries=tuple(entries),
            created=tuple(sorted(created)),
            modified=tuple(sorted(modified)),
            deleted=tuple(deleted),
            replica_warning=warning,
        )
        # task-11: cache the full pass's projection next to the signature
        # it was computed from, so an unchanged next tick can replay it.
        # Only a complete, certain result may arm the gate. A failed replica
        # read, unreadable file, or truncated walk is degraded. Freezing it
        # would keep the replica missing rows until the next real vault change.
        # Dropping the cache forces the full pass again, which self-heals
        # on the first healthy tick just as the pre-gate every-tick
        # re-diff did.
        self._last_reconcile_result = (
            result
            if (
                result.replica_warning is None
                and not uncertain_paths
                and not had_walk_error
            )
            else None
        )
        return result

    @_serialized
    def protect_path(
        self,
        relative_path: str,
        *,
        is_prefix: bool = False,
    ) -> OperationResult:
        """Enable future pre-edit checkpoints for a file or folder prefix.

        Args:
            relative_path: Exact file path or folder prefix.
            is_prefix: Whether ``relative_path`` identifies a folder prefix.

        Returns:
            Protection status and any replica warning.
        """
        if self._replica is None:
            return _result("replica-error", relative_path)
        try:
            if relative_path or not is_prefix:
                self._safe_path(relative_path)
            self._replica.protect(
                self.root_key,
                relative_path,
                is_prefix=is_prefix,
            )
        except ValueError as error:
            return _result("unsafe", relative_path, str(error))
        except Exception as error:
            return _result(
                "replica-error",
                relative_path,
                warning=_replica_warning(error),
            )
        return OperationResult(status="ok", relative_path=relative_path)

    @_serialized
    def unprotect_path(
        self,
        relative_path: str,
        *,
        is_prefix: bool = False,
    ) -> OperationResult:
        """Stop future checkpoints without removing existing revisions.

        Args:
            relative_path: Exact file path or folder prefix.
            is_prefix: Whether ``relative_path`` identifies a folder prefix.

        Returns:
            Unprotection status and any replica warning.
        """
        if self._replica is None:
            return _result("replica-error", relative_path)
        try:
            if relative_path or not is_prefix:
                self._safe_path(relative_path)
            self._replica.unprotect(
                self.root_key,
                relative_path,
                is_prefix=is_prefix,
            )
        except ValueError as error:
            return _result("unsafe", relative_path, str(error))
        except Exception as error:
            return _result(
                "replica-error",
                relative_path,
                warning=_replica_warning(error),
            )
        return OperationResult(status="ok", relative_path=relative_path)

    def _walk_candidates(
        self,
        *,
        should_cancel: Callable[[], bool] | None = None,
        on_progress: Callable[[int], None] | None = None,
    ) -> tuple[dict[str, _ObservedFile], set[str], bool]:
        observed: dict[str, _ObservedFile] = {}
        uncertain_paths: set[str] = set()
        had_walk_error = False
        truncated = False
        # Every entry the walk reports, not just the supported files kept:
        # a folder picked by accident is mostly things this service ignores,
        # and a progress count that barely moves is worse than none.
        seen = 0
        reported = 0

        def collect_error(error: OSError) -> None:
            nonlocal had_walk_error
            had_walk_error = True

        for current, directory_names, file_names in os.walk(
            self.root,
            followlinks=False,
            onerror=collect_error,
        ):
            # task-32121: the only place a runaway walk can be stopped --
            # os.walk itself is uninterruptible inside one directory.
            if should_cancel is not None and should_cancel():
                raise ScanCancelled()
            seen += len(directory_names) + len(file_names)
            if on_progress is not None and seen - reported >= SCAN_PROGRESS_INTERVAL:
                reported = seen
                on_progress(reported)
            # task-11: entry-count bound. Breaking out of os.walk is safe --
            # it is a lazy generator over scandir iterators -- and it leaves
            # ``observed`` holding the deterministic sorted prefix. The
            # warning is one-shot per truncation episode (review M4): the
            # poll would otherwise re-log it every pass.
            if seen > WALK_MAX_ENTRIES:
                had_walk_error = True
                truncated = True
                if not self._walk_truncation_logged:
                    self._walk_truncation_logged = True
                    logger.warning(
                        "File Notes walk bounded at {} entries; "
                        "the vault is truncated for this pass",
                        WALK_MAX_ENTRIES,
                    )
                break
            current_path = Path(current)
            # task-32552 AC#2: one rule, every dot-directory is hidden --
            # ``.git`` as before, and ``.obsidian``/``.trash``, which used
            # to differ only by whether they happened to hold a Markdown
            # file (critique #3: ``.trash`` listed, ``.obsidian`` not).
            directory_names[:] = sorted(
                name
                for name in directory_names
                if not name.startswith(".") and not _is_symlink(current_path / name)
            )
            # task-11: depth bound -- children of a directory already at
            # WALK_MAX_DEPTH relative parts would exceed the watcher's
            # discovery depth, so they are not descended into.
            if (
                directory_names
                and len(current_path.relative_to(self.root).parts) >= WALK_MAX_DEPTH
            ):
                had_walk_error = True
                truncated = True
                if not self._walk_truncation_logged:
                    self._walk_truncation_logged = True
                    logger.warning(
                        "File Notes walk bounded at depth {}; "
                        "the vault is truncated for this pass",
                        WALK_MAX_DEPTH,
                    )
                directory_names[:] = []
            for name in sorted(file_names):
                # A flat folder is ONE walk yield, so the check above never
                # comes round again: two stats per file is the slow half,
                # and it runs with the operation lock held (review round 2).
                if should_cancel is not None and should_cancel():
                    raise ScanCancelled()
                path = current_path / name
                if not self._is_supported(path) or _is_symlink(path):
                    continue
                relative_path = path.relative_to(self.root).as_posix()
                try:
                    file_stat = os.lstat(path)
                except OSError:
                    uncertain_paths.add(relative_path)
                    continue
                if not stat.S_ISREG(file_stat.st_mode):
                    continue
                observed[relative_path] = _ObservedFile(
                    relative_path=relative_path,
                    size=file_stat.st_size,
                    mtime_ns=file_stat.st_mtime_ns,
                    device=file_stat.st_dev,
                    inode=file_stat.st_ino,
                )
                # task-11: file-count bound, same truncation contract as
                # the entry bound above -- the flag exits BOTH loops, and
                # the warning is one-shot per truncation episode (M4).
                if len(observed) >= WALK_MAX_FILES:
                    had_walk_error = True
                    truncated = True
                    if not self._walk_truncation_logged:
                        self._walk_truncation_logged = True
                        logger.warning(
                            "File Notes walk bounded at {} files; "
                            "the vault is truncated for this pass",
                            WALK_MAX_FILES,
                        )
                    break
            else:
                continue
            break  # file-count bound reached: leave os.walk as well
        if not truncated:
            # A complete walk closes the truncation episode, so a later
            # regression over the bound logs once again.
            self._walk_truncation_logged = False
        if on_progress is not None:
            on_progress(seen)
        return dict(sorted(observed.items())), uncertain_paths, had_walk_error

    @staticmethod
    def _walk_signature(
        observed: dict[str, _ObservedFile],
        had_walk_error: bool,
    ) -> tuple[object, ...]:
        """Build the per-root discovery signature from one finished walk.

        task-11: one ``(path, device, inode, size, mtime_ns)`` tuple per
        observed file. DELIBERATE NARROWING, not a mirror: the sync
        watcher's ``_discovery_signature`` (``notes_sync_runtime.py``)
        carries ``modified_ns`` AND ``changed_ns`` (ctime), but this
        signature feeds a projection whose own freshness checks --
        ``replica_matches``/``cache_matches`` below -- compare only size
        and mtime, and the replica schema (``files`` table) stores no
        ctime to compare against either. Carrying ctime here would burn
        full passes that still conclude "unchanged" (a metadata-only
        ctime bump with no size/mtime movement), so the signature is
        narrowed to the same blindness class the pre-task comparison
        already had; device/inode still make vault-internal renames
        visible even when size and mtime survive the move. Computed from
        the walk that had to run anyway, so the gate costs no extra
        stats. A walk that errored or truncated appends a marker so
        recovering from that state always re-runs the full reconcile.
        """
        signature: tuple[object, ...] = tuple(
            (
                relative_path,
                item.device,
                item.inode,
                item.size,
                item.mtime_ns,
            )
            for relative_path, item in observed.items()
        )
        if had_walk_error:
            signature += (("walk-incomplete",),)
        return signature

    def _scan_entry(
        self,
        relative_path: str,
        *,
        refresh_replica: bool,
        moved_from: str | None = None,
        scan_replica: FileNotesReplica | None = None,
        scan_version: int | tuple[int, int] | None = None,
        scan_rowid: int | None = None,
    ) -> tuple[FileNoteEntry, str | None]:
        """Read one pinned file; only notes within the editor limit need parsing."""
        path = self._safe_path(relative_path)
        with _open_regular_file(path) as (source, file_stat):
            if file_stat.st_size <= MAX_FILE_BYTES:
                raw = source.read(file_stat.st_size + 1)
                _check_scanned_file(source, file_stat, len(raw))
                opened = _parse_opened(self.root_key, relative_path, raw, file_stat)
                warning = None
                if moved_from is not None:
                    warning = self._move_opened(moved_from, opened)
                elif refresh_replica:
                    skip_upsert = False
                    if (
                        scan_replica is not None
                        and scan_rowid is not None
                        and scan_version is not None
                        and relative_path not in self._pending_replica_moves
                    ):
                        decoded_text = _decode_for_replica(opened.raw_bytes)
                        if decoded_text is not None:
                            try:
                                skip_upsert = scan_replica._matches_scanned_file(
                                    self.root_key,
                                    relative_path,
                                    opened.raw_bytes,
                                    content_hash=opened.content_hash,
                                    decoded_text=decoded_text,
                                    mtime_ns=opened.mtime_ns,
                                    rowid=scan_rowid,
                                    version=scan_version,
                                )
                            except Exception:
                                pass  # Fall through to the existing repair and warning path.
                    if not skip_upsert:
                        warning = self._upsert_opened(opened)
                return _entry_from_opened(opened), warning

            def chunks() -> Iterator[bytes]:
                count = 0
                while chunk := source.read(EXACT_EXPORT_CHUNK_BYTES):
                    count += len(chunk)
                    if count > file_stat.st_size:
                        raise OSError("File changed during scan")
                    yield chunk
                _check_scanned_file(source, file_stat, count)

            content_hash = None
            warning = None
            if refresh_replica:
                if moved_from is None:
                    _, warning = self._materialize_pending_move(
                        relative_path, fallback_mtime_ns=file_stat.st_mtime_ns
                    )
                if self._replica is None:
                    warning = "Replica unavailable"
                elif warning is None:
                    try:
                        content_hash = self._replica.upsert_file_stream(
                            self.root_key,
                            relative_path,
                            chunks(),
                            size=file_stat.st_size,
                            mtime_ns=file_stat.st_mtime_ns,
                            moved_from=moved_from,
                        )
                    except Exception as error:
                        warning = _replica_warning(error)
                        source.seek(0)
            if content_hash is None:
                digest = hashlib.sha256()
                for chunk in chunks():
                    digest.update(chunk)
                content_hash = digest.hexdigest()
        return FileNoteEntry(
            relative_path=relative_path,
            size=file_stat.st_size,
            mtime_ns=file_stat.st_mtime_ns,
            content_hash=content_hash,
            editable=False,
            read_only_reason="too-many-bytes",
        ), warning

    def _load_file(self, relative_path: str) -> OpenedFileNote:
        path = self._safe_path(relative_path)
        if not self._is_supported(path):
            raise ValueError(f"Unsupported File Notes extension: {relative_path}")
        file_stat = os.lstat(path)
        if not stat.S_ISREG(file_stat.st_mode):
            raise ValueError(f"unsafe non-regular file: {relative_path}")
        raw_bytes, file_stat = _read_regular_file(path)
        return _parse_opened(
            self.root_key,
            relative_path,
            raw_bytes,
            file_stat,
        )

    def _safe_path(self, relative_path: str) -> Path:
        if not isinstance(relative_path, str) or not relative_path:
            raise ValueError("unsafe empty relative path")
        if "\x00" in relative_path:
            raise ValueError("unsafe relative path")
        candidate_path = Path(relative_path)
        if candidate_path.as_posix() != relative_path:
            raise ValueError(f"unsafe non-canonical path: {relative_path}")
        if candidate_path.is_absolute():
            raise ValueError("unsafe absolute path")
        parts = candidate_path.parts
        if not parts or any(part in {"", ".", ".."} for part in parts):
            raise ValueError("unsafe path traversal")

        current = self.root
        for part in parts:
            if part == ".git":
                raise ValueError("unsafe .git path")
            current = current / part
            try:
                file_stat = os.lstat(current)
            except FileNotFoundError:
                continue
            if stat.S_ISLNK(file_stat.st_mode):
                raise ValueError(f"symlink traversal is not allowed: {relative_path}")

        resolved = current.resolve(strict=False)
        if get_safe_relative_path(current, self.root) is None:
            raise ValueError(f"unsafe path outside root: {relative_path}")
        try:
            resolved.relative_to(self.root)
        except ValueError as error:
            raise ValueError(f"unsafe path outside root: {relative_path}") from error
        return current

    def _root_is_online(self) -> bool:
        try:
            return (
                self.root.is_dir()
                and not self.root.is_symlink()
                and os.access(self.root, os.R_OK | os.X_OK)
            )
        except OSError:
            return False

    @staticmethod
    def _is_supported(path: Path) -> bool:
        return path.suffix.lower() in SUPPORTED_EXTENSIONS

    def _finish_published_file(
        self,
        action: Literal["created", "modified", "restored"],
        relative_path: str,
        path: Path,
        raw_bytes: bytes,
        *,
        content_hash: str,
        warning: str | None = None,
    ) -> OperationResult:
        self._record_session_change(SessionChange(action, relative_path))
        try:
            file_stat = path.stat()
        except OSError as error:
            warning = _merge_warnings(
                warning,
                f"Replica update deferred: {error}",
            )
        else:
            warning = _merge_warnings(
                warning,
                self._upsert_bytes(
                    relative_path,
                    raw_bytes,
                    content_hash=content_hash,
                    file_stat=file_stat,
                ),
            )
        return OperationResult(
            status="ok",
            relative_path=relative_path,
            content_hash=content_hash,
            replica_warning=warning,
        )

    def _record_session_change(self, change: SessionChange) -> None:
        self._session_owner.record_change(self._session_binding, change)

    def _bind_session_owner(
        self,
        owner: FileNotesSessionOwner,
        binding: SessionBinding,
    ) -> None:
        """Bind a scanned, unpublished service to the process session owner."""
        if binding.root_key != self.root_key:
            raise ValueError("session binding belongs to another File Notes root")
        self._session_owner = owner
        self._session_binding = binding
        with owner._lock:
            owner._maintenance_file_sources.add(self)

    def _upsert_opened(self, opened: OpenedFileNote) -> str | None:
        return self._upsert_bytes(
            opened.relative_path,
            opened.raw_bytes,
            content_hash=opened.content_hash,
            mtime_ns=opened.mtime_ns,
        )

    def _move_opened(
        self,
        source_path: str,
        opened: OpenedFileNote,
    ) -> str | None:
        if self._replica is None:
            return "Replica unavailable"
        try:
            self._replica.move_file(
                self.root_key,
                source_path,
                opened.relative_path,
                opened.raw_bytes,
                content_hash=opened.content_hash,
                decoded_text=_decode_for_replica(opened.raw_bytes),
                size=opened.size,
                mtime_ns=opened.mtime_ns,
            )
        except Exception as error:
            return _replica_warning(error)
        return None

    def _materialize_pending_move(
        self,
        source_path: str,
        *,
        fallback_mtime_ns: int,
    ) -> tuple[ReplicaFileInfo | None, str | None]:
        destination_path = self._pending_replica_moves.get(source_path)
        if destination_path is None:
            return None, None
        if self._replica is None:
            return None, "Replica unavailable"

        try:
            moved, warning = self._scan_entry(
                destination_path, refresh_replica=True, moved_from=source_path
            )
        except FileNotFoundError:
            try:
                retained_bytes = self._replica.get_bytes(
                    self.root_key,
                    source_path,
                )
                if retained_bytes is None:
                    return (
                        None,
                        "Replica update deferred: retained move source is unavailable",
                    )
                retained_hash = _digest(retained_bytes)
                self._replica.move_file(
                    self.root_key,
                    source_path,
                    destination_path,
                    retained_bytes,
                    content_hash=retained_hash,
                    decoded_text=_decode_for_replica(retained_bytes),
                    size=len(retained_bytes),
                    mtime_ns=fallback_mtime_ns,
                )
            except Exception as error:
                return None, _replica_warning(error)
            moved_info = ReplicaFileInfo(
                relative_path=destination_path,
                content_hash=retained_hash,
                size=len(retained_bytes),
                mtime_ns=fallback_mtime_ns,
            )
        except (OSError, ValueError) as error:
            return None, f"Replica update deferred: {error}"
        else:
            if warning is not None:
                return None, warning
            moved_info = ReplicaFileInfo(
                relative_path=destination_path,
                content_hash=moved.content_hash,
                size=moved.size,
                mtime_ns=moved.mtime_ns,
            )

        self._pending_replica_moves.pop(source_path, None)
        return moved_info, None

    def _upsert_bytes(
        self,
        relative_path: str,
        raw_bytes: bytes,
        *,
        content_hash: str,
        file_stat: os.stat_result | None = None,
        mtime_ns: int | None = None,
    ) -> str | None:
        if self._replica is None:
            return "Replica unavailable"
        observed_mtime_ns = file_stat.st_mtime_ns if file_stat is not None else mtime_ns
        if observed_mtime_ns is None:
            raise ValueError("mtime_ns is required for replica upsert")
        _, pending_warning = self._materialize_pending_move(
            relative_path,
            fallback_mtime_ns=observed_mtime_ns,
        )
        if pending_warning is not None:
            return pending_warning
        try:
            self._replica.upsert_file(
                self.root_key,
                relative_path,
                raw_bytes,
                content_hash=content_hash,
                decoded_text=_decode_for_replica(raw_bytes),
                size=len(raw_bytes),
                mtime_ns=observed_mtime_ns,
            )
        except Exception as error:
            return _replica_warning(error)
        return None

    def _clear_tombstone(self, relative_path: str) -> str | None:
        try:
            assert self._replica is not None
            self._replica.clear_tombstone(self.root_key, relative_path)
        except Exception as error:
            return _replica_warning(error)
        return None


def _unreadable_entry(observed: _ObservedFile) -> FileNoteEntry:
    return FileNoteEntry(
        relative_path=observed.relative_path,
        size=observed.size,
        mtime_ns=observed.mtime_ns,
        content_hash="",
        editable=False,
        read_only_reason="unreadable",
    )


def _parse_opened(
    root: str,
    relative_path: str,
    raw_bytes: bytes,
    file_stat: os.stat_result,
) -> OpenedFileNote:
    prefix = UTF8_BOM if raw_bytes.startswith(UTF8_BOM) else b""
    content = raw_bytes[len(prefix) :]
    frontmatter_end = _frontmatter_end(content)
    if frontmatter_end is not None:
        prefix += content[:frontmatter_end]
        body_bytes = content[frontmatter_end:]
    else:
        body_bytes = content
    reason: str | None = None
    body = ""
    character_count = 0
    is_excerpt = False
    newline: Literal["\n", "\r\n"] = "\n"
    has_final_newline = False
    try:
        decoded_content = content.decode("utf-8")
        body_text = body_bytes.decode("utf-8")
    except UnicodeDecodeError:
        decoded_content = ""
        body_text = ""
        reason = "undecodable-utf8"

    if reason is None:
        character_count = len(decoded_content)
        body_character_count = len(body_text)
        newline, mixed = _body_newline(body_text, prefix)
        body = body_text.replace("\r\n", "\n")
        has_final_newline = body.endswith("\n")
        if mixed:
            reason = "mixed-newlines"
        elif character_count > MAX_FILE_CHARS:
            reason = "too-many-chars"
        elif len(raw_bytes) > MAX_FILE_BYTES:
            reason = "too-many-bytes"
        elif body_character_count > INTERACTIVE_FILE_CHARS:
            reason = "interactive-limit"
        if body_character_count > INTERACTIVE_FILE_CHARS:
            body = body[:LARGE_FILE_EXCERPT_CHARS]
            is_excerpt = True
    elif len(raw_bytes) > MAX_FILE_BYTES:
        reason = "too-many-bytes"

    if len(raw_bytes) > MAX_FILE_BYTES:
        reason = "too-many-bytes"
        body = ""
        is_excerpt = False

    return OpenedFileNote(
        root=root,
        relative_path=relative_path,
        body=body,
        preserved_prefix=prefix,
        content_hash=_digest(raw_bytes),
        newline=newline,
        has_final_newline=has_final_newline,
        size=len(raw_bytes),
        mtime_ns=file_stat.st_mtime_ns,
        editable=reason is None,
        read_only_reason=reason,
        protected=False,
        raw_bytes=raw_bytes,
        character_count=character_count,
        is_excerpt=is_excerpt,
    )


def _frontmatter_end(content: bytes) -> int | None:
    lines = content.splitlines(keepends=True)
    if not lines or _line_without_ending(lines[0]) != b"---":
        return None
    offset = len(lines[0])
    for line in lines[1:]:
        offset += len(line)
        if _line_without_ending(line) in {b"---", b"..."}:
            return offset
    return None


def _line_without_ending(line: bytes) -> bytes:
    if line.endswith(b"\r\n"):
        return line[:-2]
    if line.endswith(b"\n") or line.endswith(b"\r"):
        return line[:-1]
    return line


def _body_newline(
    body: str,
    prefix: bytes,
) -> tuple[Literal["\n", "\r\n"], bool]:
    crlf_count = body.count("\r\n")
    without_crlf = body.replace("\r\n", "")
    has_bare_lf = "\n" in without_crlf
    has_bare_cr = "\r" in without_crlf
    mixed = has_bare_cr or (crlf_count > 0 and has_bare_lf)
    if crlf_count:
        return "\r\n", mixed
    if has_bare_lf:
        return "\n", mixed
    return ("\r\n" if b"\r\n" in prefix else "\n"), mixed


def _serialize_body(opened: OpenedFileNote, body: str) -> bytes:
    normalized = body.replace("\r\n", "\n").replace("\r", "\n")
    if opened.has_final_newline and not normalized.endswith("\n"):
        normalized += "\n"
    elif not opened.has_final_newline and normalized.endswith("\n"):
        normalized = normalized.rstrip("\n")
    if opened.newline == "\r\n":
        normalized = normalized.replace("\n", "\r\n")
    return opened.preserved_prefix + normalized.encode("utf-8")


def _publish_restored_note(staged: Path, destination: Path) -> None:
    """Publish complete staged bytes without claiming or replacing a destination."""
    if os.name == "nt":
        # Windows rename refuses an existing destination, including on FAT.
        os.rename(staged, destination)
        return
    try:
        os.link(staged, destination, follow_symlinks=False)
    except OSError as error:
        if (
            not isinstance(error, PermissionError)
            and error.errno not in HARD_LINK_UNSUPPORTED_ERRNOS
        ):
            raise
        # Some mounted filesystems support an exclusive rename but no hard
        # links. Never fall back to creating a visible empty destination.
        from tldw_chatbook.Backup_Recovery.native_platform import rename_noreplace

        parent_fd = os.open(destination.parent, os.O_RDONLY | os.O_DIRECTORY)
        try:
            relative_source = str(staged.relative_to(destination.parent))
            rename_noreplace(parent_fd, relative_source, parent_fd, destination.name)
        except AttributeError as unavailable:
            raise OSError(
                errno.ENOTSUP, "Exclusive restore publication unavailable"
            ) from unavailable
        finally:
            os.close(parent_fd)


@contextmanager
def _open_regular_file(path: Path) -> Iterator[tuple[BinaryIO, os.stat_result]]:
    flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_NONBLOCK", 0)
    with os.fdopen(os.open(path, flags), "rb") as source:
        file_stat = os.fstat(source.fileno())
        if not stat.S_ISREG(file_stat.st_mode):
            raise ValueError(f"unsafe non-regular file: {path}")
        yield source, file_stat


def _check_scanned_file(source: BinaryIO, initial: os.stat_result, size: int) -> None:
    current = os.fstat(source.fileno())
    if size != initial.st_size or (
        current.st_size,
        current.st_mtime_ns,
        current.st_ctime_ns,
    ) != (initial.st_size, initial.st_mtime_ns, initial.st_ctime_ns):
        raise OSError("File changed during scan")


def _read_regular_file(path: Path) -> tuple[bytes, os.stat_result]:
    with _open_regular_file(path) as (source, file_stat):
        return source.read(), file_stat


def _entry_from_opened(opened: OpenedFileNote) -> FileNoteEntry:
    return FileNoteEntry(
        relative_path=opened.relative_path,
        size=opened.size,
        mtime_ns=opened.mtime_ns,
        content_hash=opened.content_hash,
        editable=opened.editable,
        read_only_reason=opened.read_only_reason,
    )


def _replace_opened(
    opened: OpenedFileNote,
    *,
    protected: bool,
    replica_warning: str | None,
) -> OpenedFileNote:
    return replace(
        opened,
        protected=protected,
        replica_warning=replica_warning,
    )


def _decode_for_replica(raw_bytes: bytes) -> str | None:
    try:
        return raw_bytes.decode("utf-8")
    except UnicodeDecodeError:
        return None


def _digest(raw_bytes: bytes) -> str:
    return hashlib.sha256(raw_bytes).hexdigest()


def _under_hidden_directory(relative_path: str) -> bool:
    """Whether any directory component of ``relative_path`` starts with a dot."""
    return any(part.startswith(".") for part in relative_path.split("/")[:-1])


def _is_symlink(path: Path) -> bool:
    try:
        return path.is_symlink()
    except OSError:
        return True


def _replica_warning(error: Exception) -> str:
    return f"Replica unavailable: {error}"


def _merge_warnings(*warnings: str | None) -> str | None:
    unique = tuple(dict.fromkeys(warning for warning in warnings if warning))
    return "; ".join(unique) if unique else None


def _result(
    status: OperationStatus,
    relative_path: str,
    message: str | None = None,
    *,
    destination: str | None = None,
    warning: str | None = None,
) -> OperationResult:
    return OperationResult(
        status=status,
        relative_path=relative_path,
        destination_path=destination,
        replica_warning=warning,
        message=message,
    )
