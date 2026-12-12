"""Device-local, bounded history for completed llama.cpp profile comparisons."""

from __future__ import annotations

import os
import stat
import time
from collections.abc import Callable, Iterator
from contextlib import contextmanager, nullcontext, suppress
from pathlib import Path
from typing import Annotated, Literal
from uuid import UUID

import portalocker
from pydantic import BaseModel, ConfigDict, Field

from tldw_chatbook.Backup_Recovery.bootstrap import RecoveryRequired
from tldw_chatbook.Backup_Recovery.native_files import pinned_directory
from tldw_chatbook.Backup_Recovery.profile_paths import LLAMACPP_COMPARISONS_DIRECTORY
from tldw_chatbook.Backup_Recovery.storage_admission import acquire_storage
from tldw_chatbook.Utils.input_validation import strict_json_loads
from tldw_chatbook.Utils.local_process_pins import canonical_uuid4
from tldw_chatbook.Utils.private_paths import (
    PrivateFileWritePrecondition,
    atomic_private_write_bytes,
    lexical_path,
    open_private_binary,
    open_private_lock_stream,
    secure_private_directory,
)

from .llamacpp_profile_comparison import ComparisonResult, ComparisonSubmission

_RESULTS_FILE = "results.json"
_LOCK_FILE = "results.lock"
_MAX_RESULTS = 20
_MAX_RESULT_BYTES = 24 * 1024
_MAX_CATALOG_BYTES = 512 * 1024
_MAX_REVISION = 2**63 - 1
_LOCK_TIMEOUT = 2.0
_UNAVAILABLE = "Private comparison history is unavailable."
_DAMAGED = "Private comparison history is damaged."
_BUSY = "Private comparison history is busy. Try again."
_STALE = "Comparison history changed. Reload and try again."


class ComparisonStoreError(RuntimeError):
    """A path-private storage failure suitable for display in the Lab."""


class ComparisonConflict(ComparisonStoreError):
    """The requested revision or existing result conflicts with the mutation."""


class ComparisonCatalog(BaseModel):
    """An immutable, newest-first view of one catalog revision."""

    model_config = ConfigDict(
        strict=True, extra="forbid", frozen=True, hide_input_in_errors=True
    )

    version: Literal[1] = 1
    revision: Annotated[int, Field(ge=0, le=_MAX_REVISION)] = 0
    results: Annotated[
        tuple[ComparisonResult, ...], Field(max_length=_MAX_RESULTS)
    ] = ()


def _identity(info: os.stat_result) -> tuple[int, int]:
    return info.st_dev, info.st_ino


def _private_file(info: os.stat_result) -> bool:
    return (
        stat.S_ISREG(info.st_mode)
        and stat.S_IMODE(info.st_mode) == 0o600
        and info.st_uid == os.geteuid()
        and info.st_nlink == 1
    )


def _read_payload(path: Path) -> tuple[bytes | None, PrivateFileWritePrecondition]:
    try:
        before = path.lstat()
    except FileNotFoundError:
        return None, PrivateFileWritePrecondition.missing()
    if not _private_file(before):
        raise ComparisonStoreError(_UNAVAILABLE)
    with open_private_binary(path) as opened:
        current = os.fstat(opened.stream.fileno())
        if (
            not opened.result.verified_private
            or not _private_file(current)
            or _identity(current) != _identity(before)
        ):
            raise ComparisonStoreError(_UNAVAILABLE)
        payload = opened.stream.read(_MAX_CATALOG_BYTES + 1)
        latest = path.lstat()
        if not _private_file(latest) or _identity(latest) != _identity(current):
            raise ComparisonStoreError(_UNAVAILABLE)
    if len(payload) > _MAX_CATALOG_BYTES:
        raise ComparisonStoreError(_DAMAGED)
    return payload, PrivateFileWritePrecondition(_identity(current))


def _result_bytes(result: ComparisonResult) -> bytes:
    encoded = result.model_dump_json().encode("utf-8")
    if len(encoded) > _MAX_RESULT_BYTES:
        raise ComparisonStoreError(
            "Comparison result exceeds the private history limit."
        )
    return encoded


def _read_catalog(path: Path) -> tuple[ComparisonCatalog, PrivateFileWritePrecondition]:
    payload, expected = _read_payload(path)
    if payload is None:
        return ComparisonCatalog(), expected
    try:
        data = strict_json_loads(payload.decode("utf-8"), max_depth=12, max_nodes=16384)
        if type(data) is not dict or type(data.get("version")) is not int:
            raise ComparisonStoreError(_DAMAGED)
        if data["version"] > 1:
            raise ComparisonStoreError(
                "Comparison history belongs to a newer Chatbook version."
            )
        if set(data) != {"version", "revision", "results"}:
            raise ComparisonStoreError(_DAMAGED)
        catalog = ComparisonCatalog.model_validate_json(payload)
        ids = {row.result_id for row in catalog.results}
        if not catalog.revision or len(ids) != len(catalog.results):
            raise ComparisonStoreError(_DAMAGED)
        for row in catalog.results:
            _result_bytes(row)
    except ValueError:
        raise ComparisonStoreError(_DAMAGED) from None
    return catalog, expected


def _matches_payload(path: Path, payload: bytes, verify: Callable[[], None]) -> bool:
    try:
        verify()
        actual, _ = _read_payload(path)
        verify()
    except (OSError, RecoveryRequired, ComparisonStoreError):
        return False
    return actual == payload


def _commit(
    path: Path,
    expected: PrivateFileWritePrecondition,
    revision: int,
    rows: tuple[ComparisonResult, ...],
    verify: Callable[[], None],
    submission: ComparisonSubmission | None = None,
) -> ComparisonCatalog:
    if revision >= _MAX_REVISION:
        raise ComparisonStoreError("Comparison history revision limit reached.")
    updated = ComparisonCatalog(revision=revision + 1, results=rows)
    payload = updated.model_dump_json().encode("utf-8")
    if len(payload) > _MAX_CATALOG_BYTES:
        raise ComparisonStoreError("Comparison history exceeds its storage limit.")

    @contextmanager
    def publication() -> Iterator[None]:
        verify()
        uncertain = None
        with submission.publication() if submission is not None else nullcontext():
            try:
                yield
            except OSError as exc:
                if submission is None or not _matches_payload(path, payload, verify):
                    raise
                uncertain = exc
        if uncertain is not None:
            raise uncertain

    try:
        posture = atomic_private_write_bytes(
            path,
            payload,
            target_precondition=expected,
            publication_scope=publication,
        )
        if not posture.verified_private:
            raise ComparisonStoreError(_UNAVAILABLE)
    except (OSError, RecoveryRequired, ComparisonStoreError):
        # The atomic replacement can precede a failure to report or flush it.
        # Resolve the outcome while the catalog is still exclusively locked.
        if not _matches_payload(path, payload, verify):
            raise ComparisonStoreError(_UNAVAILABLE) from None
    return updated


class ComparisonRepository:
    """Store completed comparisons under the active user's private data root."""

    def __init__(self, root: Path | None = None) -> None:
        self._root = lexical_path(root) if root is not None else None

    @property
    def root(self) -> Path:
        """Return the device-local directory that owns the comparison data."""
        if self._root is not None:
            return self._root
        from tldw_chatbook.config import get_user_data_dir

        return get_user_data_dir() / LLAMACPP_COMPARISONS_DIRECTORY

    @contextmanager
    def _locked(
        self, *, create: bool = False
    ) -> Iterator[tuple[Path, Callable[[], None]] | None]:
        if os.name != "posix":
            raise ComparisonStoreError(_UNAVAILABLE)
        deadline = time.monotonic() + _LOCK_TIMEOUT
        try:
            root = self.root
            with acquire_storage(root):
                try:
                    root.lstat()
                except FileNotFoundError:
                    if not create:
                        yield None
                        return
                    posture = secure_private_directory(
                        root, create=True, application_owned=True
                    )
                    if not posture.verified_private:
                        raise ComparisonStoreError(_UNAVAILABLE) from None
                    with pinned_directory(root.parent) as parent:
                        os.fsync(parent)
                with pinned_directory(root) as folder:
                    info = os.fstat(folder)
                    if (
                        info.st_uid != os.geteuid()
                        or stat.S_IMODE(info.st_mode) != 0o700
                        or _identity(info) != _identity(root.lstat())
                    ):
                        raise ComparisonStoreError(_UNAVAILABLE)
                    lock_path = root / _LOCK_FILE
                    with suppress(FileNotFoundError):
                        if not _private_file(lock_path.lstat()):
                            raise ComparisonStoreError(_UNAVAILABLE)
                    with open_private_lock_stream(lock_path) as stream:
                        while True:
                            try:
                                portalocker.lock(
                                    stream, portalocker.LOCK_EX | portalocker.LOCK_NB
                                )
                                break
                            except portalocker.exceptions.AlreadyLocked:
                                remaining = deadline - time.monotonic()
                                if remaining <= 0:
                                    raise ComparisonStoreError(_BUSY) from None
                                time.sleep(min(0.025, remaining))
                        held = os.fstat(stream.fileno())

                        def verify() -> None:
                            entry = lock_path.lstat()
                            named_folder = root.lstat()
                            if (
                                not _private_file(held)
                                or not _private_file(entry)
                                or _identity(held) != _identity(entry)
                                or _identity(info) != _identity(named_folder)
                                or stat.S_IMODE(named_folder.st_mode) != 0o700
                                or named_folder.st_uid != os.geteuid()
                            ):
                                raise ComparisonStoreError(_UNAVAILABLE)

                        verify()
                        yield root / _RESULTS_FILE, verify
                        verify()
        except (OSError, RecoveryRequired, portalocker.exceptions.LockException):
            raise ComparisonStoreError(_UNAVAILABLE) from None

    def list(self) -> ComparisonCatalog:
        """Return the validated catalog or an empty view for an absent catalog."""
        with self._locked() as locked:
            return _read_catalog(locked[0])[0] if locked else ComparisonCatalog()

    def publish(
        self, result: ComparisonResult, submission: ComparisonSubmission
    ) -> ComparisonCatalog:
        """Commit a completed result once and prune older results under the lock."""
        try:
            if type(result) is not ComparisonResult:
                raise ValueError
            result = ComparisonResult.model_validate(result)
            encoded = _result_bytes(result)
        except ValueError:
            raise ComparisonStoreError("Invalid comparison result.") from None
        with self._locked(create=True) as locked:
            assert locked is not None
            path, verify = locked
            current, expected = _read_catalog(path)
            for row in current.results:
                if row.result_id == result.result_id:
                    if _result_bytes(row) != encoded:
                        raise ComparisonConflict("Comparison result ID already exists.")
                    verify()
                    if not submission.published:
                        with submission.publication():
                            pass
                    return current
            rows = (result, *current.results[: _MAX_RESULTS - 1])
            return _commit(path, expected, current.revision, rows, verify, submission)

    def delete(
        self, result_id: str | UUID, *, expected_revision: int
    ) -> ComparisonCatalog:
        """Delete one retained result using the revision displayed to the user."""
        if (
            type(expected_revision) is not int
            or not 0 <= expected_revision <= _MAX_REVISION
        ):
            raise ComparisonConflict(_STALE)
        try:
            if type(result_id) not in (str, UUID):
                raise ValueError
            canonical_id = canonical_uuid4(str(result_id))
        except ValueError:
            raise ComparisonStoreError("Invalid comparison result ID.") from None
        with self._locked() as locked:
            if locked is None:
                if expected_revision:
                    raise ComparisonConflict(_STALE)
                return ComparisonCatalog()
            path, verify = locked
            current, expected = _read_catalog(path)
            if current.revision != expected_revision:
                raise ComparisonConflict(_STALE)
            rows = tuple(
                row for row in current.results if row.result_id != canonical_id
            )
            if len(rows) == len(current.results):
                return current
            return _commit(path, expected, current.revision, rows, verify)
