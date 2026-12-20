"""Private exact managed-model references for the llama.cpp Lab."""

from __future__ import annotations

import os
import stat
import time
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from threading import Lock
from typing import Annotated, ContextManager, Literal

import portalocker
from pydantic import BaseModel, ConfigDict, Field, ValidationError

from tldw_chatbook.Backup_Recovery.bootstrap import RecoveryRequired
from tldw_chatbook.Backup_Recovery.native_files import pinned_directory
from tldw_chatbook.Backup_Recovery.profile_paths import LLAMACPP_ASSOCIATIONS_DIRECTORY
from tldw_chatbook.Backup_Recovery.storage_admission import acquire_storage
from tldw_chatbook.Model_Artifacts import ArtifactRef
from tldw_chatbook.Utils.input_validation import strict_json_loads
from tldw_chatbook.Utils.private_paths import (
    PrivateFileWritePrecondition,
    atomic_private_write_bytes,
    lexical_path,
    open_private_binary,
    open_private_lock_stream,
    secure_private_directory,
)

from .llamacpp_profiles import (
    LlamaCppProfileDocumentV1,
    LlamaCppProfileValidationError,
    LlamaCppTuning,
    validate_llamacpp_profile_id,
)
from .llamacpp_runtimes import RuntimeCatalog, RuntimeRef

_MAX_ROWS = 128
_MAX_DOCUMENT = 256 * 1024
_MAX_WATERMARK = 4 * 1024
_MAX_REVISION = 2**63 - 1
_MAX_COMPONENT = 255
_LOCK_SECONDS = 2.0
_LOCK = Lock()
_PRIMARY = "associations.json"
_PREVIOUS = "previous.json"
_WATERMARK = "revision.json"
_LOCK_FILE = "associations.lock"
_UNAVAILABLE = "Private saved setup storage is unavailable."
_DAMAGED = "Saved setup storage is damaged. Reload or recover the previous revision."
_BUSY = "Saved setup storage is busy. Reload and try again."


class LlamaCppAssociationError(RuntimeError):
    """A path-private failure suitable for the Lab."""


class LlamaCppAssociationConflict(LlamaCppAssociationError):
    """The expected saved setup revision is stale."""


class LlamaCppAssociationDamaged(LlamaCppAssociationError):
    """The primary needs an explicit recovery action."""


def _validate_ref(reference: ArtifactRef) -> None:
    if type(reference) is not ArtifactRef or any(
        len(component) > _MAX_COMPONENT for component in reference.to_dict().values()
    ):
        raise ValueError("Invalid managed model reference.")


@dataclass(frozen=True, slots=True)
class LlamaCppAssociation:
    """The exact model and optional references the user chose to remember."""

    model_ref: ArtifactRef
    profile_id: str | None
    runtime_ref: RuntimeRef | None

    def __post_init__(self) -> None:
        _validate_ref(self.model_ref)
        if self.profile_id is not None:
            validate_llamacpp_profile_id(self.profile_id)
        if self.runtime_ref is not None and type(self.runtime_ref) is not RuntimeRef:
            raise ValueError("Invalid registered runtime reference.")


@dataclass(frozen=True, slots=True)
class LlamaCppAssociationDocumentV1:
    """One complete revision of the saved setups."""

    version: Literal[1]
    revision: int
    associations: tuple[LlamaCppAssociation, ...]

    def find(self, model_ref: ArtifactRef | None) -> LlamaCppAssociation | None:
        """Look up the full reference without matching names or falling back."""
        return next(
            (row for row in self.associations if row.model_ref == model_ref), None
        )


@dataclass(frozen=True, slots=True)
class LlamaCppAssociationResolution:
    """The saved row, its current tuning, and the owners that cannot resolve it."""

    row: LlamaCppAssociation
    tuning: LlamaCppTuning | None
    unresolved: tuple[Literal["model", "profile", "runtime"], ...]


def resolve_association(
    row: LlamaCppAssociation,
    *,
    managed_models: frozenset[ArtifactRef],
    profiles: LlamaCppProfileDocumentV1,
    runtimes: RuntimeCatalog,
) -> LlamaCppAssociationResolution:
    """Resolve current owner evidence without acquiring launch authority."""
    missing: list[Literal["model", "profile", "runtime"]] = []
    if row.model_ref not in managed_models:
        missing.append("model")
    tuning: LlamaCppTuning | None = LlamaCppTuning()
    if row.profile_id is not None:
        profile = next(
            (item for item in profiles.profiles if item.profile_id == row.profile_id),
            None,
        )
        if profile is None:
            missing.append("profile")
            tuning = None
        else:
            tuning = profile.tuning
    if row.runtime_ref is not None and not any(
        item.ref == row.runtime_ref and item.status in {"registered", "executable"}
        for item in runtimes.records
    ):
        missing.append("runtime")
    return LlamaCppAssociationResolution(row, tuning, tuple(missing))


_Revision = Annotated[int, Field(ge=0, le=_MAX_REVISION)]


class _StrictPayload(BaseModel):
    model_config = ConfigDict(
        strict=True, extra="forbid", frozen=True, hide_input_in_errors=True
    )


class _ModelRef(_StrictPayload):
    artifact_id: Annotated[str, Field(max_length=_MAX_COMPONENT)]
    revision: Annotated[str, Field(max_length=_MAX_COMPONENT)]
    variant: Annotated[str, Field(max_length=_MAX_COMPONENT)]


class _Row(_StrictPayload):
    model_ref: _ModelRef
    profile_id: Annotated[str, Field(max_length=36)] | None
    runtime_ref: RuntimeRef | None


class _Watermark(_StrictPayload):
    version: Literal[1]
    revision: _Revision


class _Document(_Watermark):
    associations: Annotated[list[_Row], Field(max_length=_MAX_ROWS)]


def _safe_file(info: os.stat_result) -> bool:
    return (
        stat.S_ISREG(info.st_mode)
        and stat.S_IMODE(info.st_mode) == 0o600
        and info.st_uid == os.geteuid()
        and info.st_nlink == 1
    )


def _identity(info: os.stat_result) -> tuple[int, int]:
    return info.st_dev, info.st_ino


def _read(path: Path, limit: int) -> dict:
    before = path.lstat()
    if not _safe_file(before):
        raise LlamaCppAssociationError(_UNAVAILABLE)
    try:
        with open_private_binary(path) as opened:
            current = os.fstat(opened.stream.fileno())
            if (
                not opened.result.verified_private
                or not _safe_file(current)
                or _identity(current) != _identity(before)
            ):
                raise LlamaCppAssociationError(_UNAVAILABLE)
            payload = opened.stream.read(limit + 1)
        if len(payload) > limit:
            raise LlamaCppAssociationDamaged(_DAMAGED)
        data = strict_json_loads(payload.decode("utf-8"), max_depth=8, max_nodes=2048)
        if type(data) is not dict or type(data.get("version")) is not int:
            raise LlamaCppAssociationDamaged(_DAMAGED)
        if data["version"] > 1:
            raise LlamaCppAssociationError(
                "Saved setups belong to a newer Chatbook version."
            )
        return data
    except (UnicodeError, ValueError, RecursionError):
        raise LlamaCppAssociationDamaged(_DAMAGED) from None


def _read_document(path: Path) -> LlamaCppAssociationDocumentV1:
    try:
        record = _Document.model_validate(_read(path, _MAX_DOCUMENT))
        rows = tuple(
            LlamaCppAssociation(
                ArtifactRef(**row.model_ref.model_dump()),
                row.profile_id,
                row.runtime_ref,
            )
            for row in record.associations
        )
        if len({row.model_ref for row in rows}) != len(rows):
            raise ValueError("duplicate managed model reference")
        return LlamaCppAssociationDocumentV1(
            1, record.revision, tuple(sorted(rows, key=lambda row: row.model_ref))
        )
    except (ValueError, LlamaCppProfileValidationError):
        raise LlamaCppAssociationDamaged(_DAMAGED) from None


def _encode_document(document: LlamaCppAssociationDocumentV1) -> _Document:
    return _Document(
        version=1,
        revision=document.revision,
        associations=[
            _Row(
                model_ref=_ModelRef(**row.model_ref.to_dict()),
                profile_id=row.profile_id,
                runtime_ref=row.runtime_ref,
            )
            for row in document.associations
        ],
    )


def _target(path: Path) -> PrivateFileWritePrecondition:
    try:
        info = path.lstat()
    except FileNotFoundError:
        return PrivateFileWritePrecondition.missing()
    if not _safe_file(info):
        raise LlamaCppAssociationError(_UNAVAILABLE)
    return PrivateFileWritePrecondition(_identity(info))


def _write(
    path: Path,
    payload: bytes,
    expected: PrivateFileWritePrecondition,
    *,
    publication_scope: Callable[[], ContextManager[None]] | None = None,
) -> None:
    result = atomic_private_write_bytes(
        path,
        payload,
        target_precondition=expected,
        publication_scope=publication_scope,
    )
    if not result.verified_private:
        raise LlamaCppAssociationError(_UNAVAILABLE)


class LlamaCppAssociationRepository:
    """Bounded versioned saved setups with compare-and-swap updates."""

    def __init__(self, root: Path | None = None) -> None:
        self._root = lexical_path(root) if root is not None else None

    @property
    def root(self) -> Path:
        """Resolve this repository under the active user's data directory."""
        if self._root is not None:
            return self._root
        from tldw_chatbook.config import get_user_data_dir

        return get_user_data_dir() / LLAMACPP_ASSOCIATIONS_DIRECTORY

    @contextmanager
    def _locked(self, *, create: bool = False) -> Iterator[Path | None]:
        if os.name != "posix":
            raise LlamaCppAssociationError(_UNAVAILABLE)
        deadline = time.monotonic() + _LOCK_SECONDS
        if not _LOCK.acquire(timeout=_LOCK_SECONDS):
            raise LlamaCppAssociationError(_BUSY)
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
                        raise LlamaCppAssociationError(_UNAVAILABLE) from None
                    with pinned_directory(root.parent) as parent:
                        os.fsync(parent)
                with pinned_directory(root) as folder:
                    info = os.fstat(folder)
                    if (
                        info.st_uid != os.geteuid()
                        or stat.S_IMODE(info.st_mode) != 0o700
                        or _identity(info) != _identity(root.lstat())
                    ):
                        raise LlamaCppAssociationError(_UNAVAILABLE)
                    lock_path = root / _LOCK_FILE
                    _target(lock_path)
                    with open_private_lock_stream(lock_path) as stream:
                        while True:
                            try:
                                portalocker.lock(
                                    stream, portalocker.LOCK_EX | portalocker.LOCK_NB
                                )
                            except portalocker.exceptions.AlreadyLocked:
                                remaining = deadline - time.monotonic()
                                if remaining <= 0:
                                    raise LlamaCppAssociationError(_BUSY) from None
                                time.sleep(min(0.025, remaining))
                            else:
                                break
                        lock_info = os.fstat(stream.fileno())
                        if (
                            not _safe_file(lock_info)
                            or _identity(lock_info) != _identity(lock_path.lstat())
                            or _identity(info) != _identity(root.lstat())
                        ):
                            raise LlamaCppAssociationError(_UNAVAILABLE)
                        yield root
        except (OSError, RecoveryRequired, portalocker.exceptions.LockException):
            raise LlamaCppAssociationError(_UNAVAILABLE) from None
        finally:
            _LOCK.release()

    @staticmethod
    def _revision(root: Path) -> int:
        try:
            return _Watermark.model_validate(
                _read(root / _WATERMARK, _MAX_WATERMARK)
            ).revision
        except (FileNotFoundError, ValidationError, LlamaCppAssociationDamaged):
            raise LlamaCppAssociationError(
                "Saved setup revision information is damaged."
            ) from None

    @classmethod
    def _current(cls, root: Path | None) -> tuple[LlamaCppAssociationDocumentV1, int]:
        if root is not None:
            try:
                document = _read_document(root / _PRIMARY)
            except FileNotFoundError:
                with os.scandir(root) as entries:
                    if any(entry.name != _LOCK_FILE for entry in entries):
                        raise LlamaCppAssociationDamaged(_DAMAGED) from None
            else:
                watermark = cls._revision(root)
                if not 0 < document.revision <= watermark:
                    raise LlamaCppAssociationError(
                        "Saved setup revision information is damaged."
                    )
                return document, watermark
        return LlamaCppAssociationDocumentV1(1, 0, ()), 0

    def load(self) -> LlamaCppAssociationDocumentV1:
        """Load the validated current revision."""
        with self._locked() as root:
            return self._current(root)[0]

    @staticmethod
    def _commit(
        root: Path,
        current: LlamaCppAssociationDocumentV1,
        watermark: int,
        rows: tuple[LlamaCppAssociation, ...],
        *,
        recovering: bool = False,
        publication_scope: Callable[[], ContextManager[None]] | None = None,
    ) -> LlamaCppAssociationDocumentV1:
        if watermark >= _MAX_REVISION:
            raise LlamaCppAssociationError("Saved setup revision limit reached.")
        if len(rows) > _MAX_ROWS:
            raise LlamaCppAssociationError(
                "Saved setups are full. Forget one and retry."
            )
        updated = LlamaCppAssociationDocumentV1(1, watermark + 1, rows)
        encoded = _encode_document(updated).model_dump_json().encode("utf-8")
        if len(encoded) > _MAX_DOCUMENT:
            raise LlamaCppAssociationError("Saved setup document limit reached.")
        primary, previous, counter = (
            root / _PRIMARY,
            root / _PREVIOUS,
            root / _WATERMARK,
        )
        now = _target(primary)
        last = _target(previous)
        revision = _target(counter)
        if not recovering:
            _write(previous, _encode_document(current).model_dump_json().encode(), last)
        _write(
            counter,
            _Watermark(version=1, revision=updated.revision).model_dump_json().encode(),
            revision,
        )
        _write(primary, encoded, now, publication_scope=publication_scope)
        return updated

    def _change(
        self,
        reference: ArtifactRef,
        row: LlamaCppAssociation | None,
        expected_revision: int,
        publication_scope: Callable[[], ContextManager[None]] | None,
    ) -> LlamaCppAssociationDocumentV1:
        _validate_ref(reference)
        if (
            type(expected_revision) is not int
            or not 0 <= expected_revision <= _MAX_REVISION
        ):
            raise ValueError("Invalid saved setup revision.")
        with self._locked(create=row is not None) as root:
            current, watermark = self._current(root)
            if current.revision != expected_revision:
                raise LlamaCppAssociationConflict(
                    "Saved setups changed. Reload and try again."
                )
            rows = {item.model_ref: item for item in current.associations}
            if row is not None:
                rows[reference] = row
            elif reference in rows:
                del rows[reference]
            else:
                return current
            assert root is not None
            return self._commit(
                root,
                current,
                watermark,
                tuple(rows[key] for key in sorted(rows)),
                publication_scope=publication_scope,
            )

    def remember(
        self,
        row: LlamaCppAssociation,
        *,
        expected_revision: int,
        publication_scope: Callable[[], ContextManager[None]] | None = None,
    ) -> LlamaCppAssociationDocumentV1:
        """Save or replace one exact setup at the displayed revision."""
        if type(row) is not LlamaCppAssociation:
            raise ValueError("Invalid saved setup.")
        return self._change(row.model_ref, row, expected_revision, publication_scope)

    def forget(
        self,
        model_ref: ArtifactRef,
        *,
        expected_revision: int,
        publication_scope: Callable[[], ContextManager[None]] | None = None,
    ) -> LlamaCppAssociationDocumentV1:
        """Forget an exact reference without acting on any other owner."""
        return self._change(model_ref, None, expected_revision, publication_scope)

    def recover_previous(
        self,
        *,
        publication_scope: Callable[[], ContextManager[None]] | None = None,
    ) -> LlamaCppAssociationDocumentV1:
        """Republish a validated previous record above the intact watermark."""
        with self._locked() as root:
            try:
                self._current(root)
            except LlamaCppAssociationDamaged:
                assert root is not None
            else:
                raise LlamaCppAssociationError(
                    "Saved setup storage is already readable."
                )
            watermark = self._revision(root)
            try:
                previous = _read_document(root / _PREVIOUS)
            except FileNotFoundError:
                raise LlamaCppAssociationError(
                    "No previous saved setup revision is available."
                ) from None
            if previous.revision >= watermark or (
                previous.revision == 0 and previous.associations
            ):
                raise LlamaCppAssociationError(
                    "The previous saved setup revision is invalid."
                )
            return self._commit(
                root,
                previous,
                watermark,
                previous.associations,
                recovering=True,
                publication_scope=publication_scope,
            )
