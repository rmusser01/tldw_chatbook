"""Private durable restore intent; record labels never release admission (ADR-126)."""

from __future__ import annotations

import hashlib
import json
import stat
from collections.abc import Callable, Iterable, Mapping
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, fields
from itertools import chain
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator

from tldw_chatbook.Utils.platform_files import os

from .admission import Admission, fcntl
from .archive_models import Metadata
from .bootstrap import MAX_RECORD, _read
from .limits import RECOVERY_RECORD_BYTES
from .native_files import (
    _close_owned,
    create_private_directory,
    flush_directory,
    pinned_directory,
)
from .native_platform import flush_file
from .qualification import qualified_for

MAX_EVENTS = 100_000


class _Evidence(BaseModel):
    model_config = ConfigDict(strict=True, extra="forbid")


class _Object(_Evidence):
    path: str
    device: int = Field(ge=0)
    inode: int = Field(ge=0)
    kind: Literal["file", "directory"]
    sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    size: int = Field(ge=0, le=1024**4)

    @field_validator("path")
    @classmethod
    def absolute_path(cls, value):
        path = Path(value)
        if (
            not path.is_absolute()
            or (".." in value and ".." in path.parts)
            or "\0" in value
        ):
            raise ValueError("artifact_path_invalid")
        return value


class _Directory(_Evidence):
    path: str
    device: int = Field(ge=0)
    inode: int = Field(ge=0)

    @field_validator("path")
    @classmethod
    def absolute_path(cls, value):
        return _Object.absolute_path(value)


class _DirectoryState(_Directory):
    mode: int = Field(ge=0, le=0o777)
    mtime_ns: int = Field(ge=0)
    ctime_ns: int = Field(ge=0)


class _DirectoryRestore(_Evidence):
    logical_id: str
    owner_id: str
    previous: _DirectoryState
    parent: _Directory
    applied: Metadata


class _DirectoryIntent(_Evidence):
    logical_id: str
    before: _DirectoryState
    applied: Metadata


class _DirectoryProgress(_Evidence):
    logical_id: str
    observed: _DirectoryState


class _Artifact(_Evidence):
    logical_id: str = Field(min_length=1, max_length=1024)
    candidate: _Object | None
    target: str
    previous: _Object | None
    retained: str | None
    previous_metadata: _Object | None = None
    action: Literal["publish", "retire", "container"] = "publish"
    rollback_requires_owner: bool = False
    rollback_projection_roots: list[_Object] = Field(
        default_factory=list, max_length=MAX_EVENTS
    )
    parents: list[_Directory] = Field(default_factory=list, max_length=3)

    @field_validator("target", "retained")
    @classmethod
    def absolute_path(cls, value):
        return _Object.absolute_path(value) if value is not None else value


class _PublicationContext(_Evidence):
    bootstrap_root: str
    namespaces: list[str] = Field(min_length=1, max_length=4096)
    selectors: list[str] = Field(min_length=1, max_length=4096)
    archive_digest: str = Field(pattern=r"^[0-9a-f]{64}$")
    plan_digest: str = Field(pattern=r"^[0-9a-f]{64}$")
    descriptor: _Object


class _CandidateReceipt(_Evidence):
    local_plan: _Object | None = None
    stage: _Object
    descriptor: _Object
    archive_digest: str = Field(pattern=r"^[0-9a-f]{64}$")
    manifest_digest: str = Field(pattern=r"^[0-9a-f]{64}$")
    plan_digest: str = Field(pattern=r"^[0-9a-f]{64}$")


class _PrepublicationAbort(_Evidence):
    candidate_digest: str = Field(pattern=r"^[0-9a-f]{64}$")
    prepared_digest: str | None = Field(default=None, pattern=r"^[0-9a-f]{64}$")
    target_fingerprint: str = Field(pattern=r"^[0-9a-f]{64}$")
    publication: _PublicationContext


class _RollbackSource(_Evidence):
    logical_id: str = Field(min_length=1, max_length=1024)
    owner_id: str = Field(min_length=1, max_length=256)
    source: _Object
    sidecars: dict[str, _Object] = Field(max_length=2)
    artifacts: list[str] = Field(min_length=1, max_length=MAX_EVENTS)


class _SqliteRollback(_RollbackSource):
    schema_version: int = Field(ge=0)
    payload_size: int = Field(ge=0, le=1024**4)
    payload_digest: str = Field(pattern=r"^[0-9a-f]{64}$")


class _SafetySource(_Evidence):
    logical_id: str = Field(min_length=1, max_length=1024)
    owner_id: str = Field(min_length=1, max_length=256)
    source: _Object


class _Rollback(_Evidence):
    ciphertext: _Object
    sealed_digest: str = Field(pattern=r"^[0-9a-f]{64}$")
    manifest_digest: str = Field(pattern=r"^[0-9a-f]{64}$")
    coverage: dict[str, str]
    sqlite_groups: list[_SqliteRollback] = Field(
        default_factory=list, max_length=MAX_EVENTS
    )
    projection_groups: list[_Object] = Field(
        default_factory=list, max_length=MAX_EVENTS
    )
    credential_issues: list[str] = Field(default_factory=list, max_length=4096)
    safety_sources: list[_SafetySource] = Field(
        default_factory=list, max_length=MAX_EVENTS
    )


class _Progress(_Evidence):
    logical_id: str
    observed: _Object
    directories: list[_DirectoryState] = Field(
        default_factory=list, max_length=MAX_EVENTS
    )


class _IsolatedProfile(_Evidence):
    source_profile: str = Field(min_length=1, max_length=256)
    profile_id: str = Field(pattern=r"^[0-9a-f]{32}$")
    installation_id: str = Field(pattern=r"^[0-9a-f]{32}$")
    config: str
    data: str

    @field_validator("config", "data")
    @classmethod
    def absolute_path(cls, value):
        return _Object.absolute_path(value)


class _RetainedCredentials(_Evidence):
    ciphertext: _Object
    plaintext_digest: str = Field(pattern=r"^[0-9a-f]{64}$")
    manifest_digest: str = Field(pattern=r"^[0-9a-f]{64}$")


class _ReplacementProfile(_Evidence):
    config: str
    installation_id: str = Field(pattern=r"^[0-9a-f]{32}$")

    @field_validator("config")
    @classmethod
    def absolute_path(cls, value):
        return _Object.absolute_path(value)


class _Prepared(_Evidence):
    generation: str = Field(min_length=1, max_length=256)
    mode: Literal["isolated", "replace"]
    isolated_profiles: list[_IsolatedProfile] = Field(
        default_factory=list, max_length=4096
    )
    retained_credentials: _RetainedCredentials | None = None
    replacement_profiles: list[_ReplacementProfile] = Field(
        default_factory=list, max_length=4096
    )
    safety_sources: list[_SafetySource] = Field(
        default_factory=list, max_length=MAX_EVENTS
    )
    credential_scopes: dict[str, str] = Field(default_factory=dict, max_length=10000)
    credential_material: _Object | None = None
    incoming_credentials: _RetainedCredentials | None = None
    artifacts: list[_Artifact] = Field(default_factory=list, max_length=MAX_EVENTS)
    rollback_sources: list[_RollbackSource] = Field(
        default_factory=list, max_length=MAX_EVENTS
    )
    publication: _PublicationContext | None = None
    directory_metadata: list[_DirectoryRestore] = Field(
        default_factory=list, max_length=MAX_EVENTS
    )
    installed_paths: list[_Directory] = Field(
        default_factory=list, max_length=MAX_EVENTS
    )


def _artifact_digest(rows: list[tuple]) -> str:
    """Hash ordered observation rows without reading their recorded paths."""
    return hashlib.sha256(json.dumps(rows, separators=(",", ":")).encode()).hexdigest()


@dataclass(frozen=True)
class _ArtifactObservationLimits:
    """Numeric resource ceilings only; no path, membership or observed authority."""

    entry_count: int
    total_file_bytes: int
    total_relative_characters: int
    maximum_relative_length: int
    maximum_depth: int
    maximum_component_length: int

    @property
    def file_read_size(self) -> int:
        """Use smaller transient chunks for an already bounded single entry."""
        if self.entry_count == 1:
            return 4096
        return 64 * 1024

    def __post_init__(self):
        if (
            any(
                type(getattr(self, field.name)) is not int
                or getattr(self, field.name) < 0
                for field in fields(self)
            )
            or self.entry_count > MAX_EVENTS
            or self.total_file_bytes > 1024**4
            or self.maximum_depth > MAX_EVENTS
            or self.maximum_component_length == 0
        ):
            raise ValueError("artifact_limits_invalid")


def _artifact_component_limit(fd):
    """Use only the actual supported bounded descriptor backend and native limit."""
    # WindowsOS.scandir eagerly materializes listdir. Never route around that
    # native wrapper or claim its names were admitted one at a time.
    if getattr(os, "name", None) != "posix" or not hasattr(os, "fpathconf"):
        raise ValueError("artifact_bounded_enumeration_unavailable")
    try:
        limit = os.fpathconf(fd, "PC_NAME_MAX")
    except (OSError, ValueError):
        raise ValueError("artifact_bounded_enumeration_unavailable") from None
    if type(limit) is not int or limit <= 0:
        raise ValueError("artifact_bounded_enumeration_unavailable")
    return limit


def _qualify_artifact_enumeration(fd, custody):
    """Qualify actual descriptor iterator creation/retirement before effects."""
    limit = _artifact_component_limit(fd)
    iterator = os.scandir(fd)
    custody.directory_iterators.append(iterator)
    custody.close_directory_iterator(iterator)
    info = os.fstat(fd)
    if any(
        type(value) is not int or not 0 <= value <= 2**64 - 1
        for value in (info.st_dev, info.st_ino)
    ):
        raise ValueError("artifact_physical_scalar_unrepresentable")
    return limit


def observe_artifact(
    path: Path,
    *,
    metadata: bool = False,
    _custody=None,
    _limits=None,
    _read_buffer=None,
) -> dict:
    """Read bounded no-follow file/tree identity and bytes for local reconciliation.

    Modes are deliberately separate from content identity: native publication
    normalizes private modes before rename, and final metadata is validated later.
    Directory evidence includes every child and empty directory, never just names
    from an intended payload list.
    """
    if _limits is not None and (
        type(_limits) is not _ArtifactObservationLimits or _custody is None
    ):
        raise ValueError("artifact_limits_invalid")
    # A reusable byte workspace changes no identity, custody, limit or hash
    # proof. Its caller has priced every fixed read count and partial view.
    if (_read_buffer is not None) and (
        type(_read_buffer) is not tuple
        or len(_read_buffer) != 3
        or type(_read_buffer[0]) is not bytearray
        or len(_read_buffer[0]) != 65536
        or type(_read_buffer[1]) is not memoryview
        or _read_buffer[1].obj is not _read_buffer[0]
        or len(_read_buffer[1]) != 65536
        or _read_buffer[1].format != "B"
        or type(_read_buffer[2]) is not list
        or len(_read_buffer[2]) != 1
        or _read_buffer[2][0] is not _read_buffer[1]
        or _limits is None
        or not hasattr(os, "readv")
    ):
        raise ValueError("artifact_read_buffer_invalid")
    file_read_size = _limits.file_read_size if _limits is not None else 64 * 1024
    count, total = 0, 0
    observed = {}
    # Each complete name census has its own bounded counters. They describe
    # retained names, not a replenishable materialization allowance.
    scans = (
        {"read": [1, 0], "immediate": [1, 0], "final": [1, 0]}
        if _limits is not None
        else None
    )

    def names_at(fd, relative, phase):
        if _limits is None:
            return sorted(os.listdir(fd))
        if _artifact_component_limit(fd) > _limits.maximum_component_length:
            raise ValueError("artifact_bounded_enumeration_unavailable")
        names = []
        iterator = os.scandir(fd)
        _custody.directory_iterators.append(iterator)
        try:
            for entry in iterator:
                name = entry.name
                length = len(relative) + 1 + len(name)
                depth = relative.count("/") + 1
                census = scans[phase]
                if (
                    len(name) > _limits.maximum_component_length
                    or census[0] >= _limits.entry_count
                    or length > _limits.maximum_relative_length
                    or depth > _limits.maximum_depth
                    or census[1] + length > _limits.total_relative_characters
                ):
                    raise ValueError("artifact_limit")
                census[0] += 1
                census[1] += length
                names.append(name)
        finally:
            _custody.close_directory_iterator(iterator)
        names.sort()
        return names

    def identity(info):
        return (
            info.st_dev,
            info.st_ino,
            info.st_size,
            info.st_mtime_ns,
            info.st_ctime_ns,
            info.st_mode,
        )

    def recheck(fd, relative):
        expected, names = observed[relative]
        if identity(os.fstat(fd)) != expected:
            raise ValueError("artifact_changed")
        if names is not None:
            if names_at(fd, relative, "final") != names:
                raise ValueError("artifact_changed")
            for name in names:
                child = os.open(
                    name, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK, dir_fd=fd
                )
                if _custody is not None:
                    _custody.fds.append(child)
                try:
                    recheck(child, relative + "/" + name)
                finally:
                    _close_owned(child, _custody)

    def read(fd, relative, device):
        nonlocal count, total
        before = os.fstat(fd)
        names = None
        count += 1
        if _limits is not None:
            if count > _limits.entry_count:
                raise ValueError("artifact_limit")
            if any(
                type(value) is not int or not 0 <= value <= 2**64 - 1
                for value in (before.st_dev, before.st_ino)
            ):
                raise ValueError("artifact_physical_scalar_unrepresentable")
        if (
            count > MAX_EVENTS
            or before.st_dev != device
            or before.st_uid != os.geteuid()
        ):
            raise ValueError("artifact_unverified")
        if stat.S_ISREG(before.st_mode):
            if before.st_nlink != 1 or before.st_size > 256 * 1024**3:
                raise ValueError("artifact_unverified")
            if _limits is not None and (
                before.st_size < 0 or before.st_size > _limits.total_file_bytes - total
            ):
                raise ValueError("artifact_limit")
            digest = hashlib.sha256()
            size = 0
            while True:
                if _read_buffer is None:
                    chunk = os.read(fd, file_read_size)
                else:
                    chunk_size = os.readv(fd, _read_buffer[2])
                    if chunk_size < min(65536, before.st_size - size):
                        raise ValueError("artifact_changed")
                    chunk = (
                        _read_buffer[1]
                        if chunk_size == 65536
                        else _read_buffer[1][:chunk_size]
                    )
                if not chunk:
                    break
                size += len(chunk)
                total += len(chunk)
                if size > before.st_size or total > 1024**4:
                    raise ValueError("artifact_limit")
                digest.update(chunk)
            rows = [(relative, "file", size, digest.hexdigest())]
            kind = "file"
        elif stat.S_ISDIR(before.st_mode):
            names = names_at(fd, relative, "read")
            if len(names) > MAX_EVENTS - count:
                raise ValueError("artifact_limit")
            rows = [(relative, "directory")]
            kind = "directory"
            for name in names:
                child = os.open(
                    name, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK, dir_fd=fd
                )
                if _custody is not None:
                    _custody.fds.append(child)
                try:
                    _, child_rows = read(child, relative + "/" + name, device)
                    rows.extend(child_rows)
                finally:
                    _close_owned(child, _custody)
            if names != names_at(fd, relative, "immediate"):
                raise ValueError("artifact_changed")
        else:
            raise ValueError("artifact_unverified")
        if metadata:
            rows[0] += (stat.S_IMODE(before.st_mode), before.st_mtime_ns)
        after = os.fstat(fd)
        if identity(before) != identity(after):
            raise ValueError("artifact_changed")
        observed[relative] = identity(after), names
        return kind, rows

    pinned = (
        pinned_directory(path.parent)
        if _custody is None
        else pinned_directory(path.parent, _custody=_custody)
    )
    with pinned as parent:
        fd = os.open(
            path.name, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK, dir_fd=parent
        )
        if _custody is not None:
            _custody.fds.append(fd)
        try:
            before = os.fstat(fd)
            kind, rows = read(fd, "", before.st_dev)
            recheck(fd, "")
            named = os.stat(path.name, dir_fd=parent, follow_symlinks=False)
            if (named.st_dev, named.st_ino) != (before.st_dev, before.st_ino):
                raise ValueError("artifact_changed")
        finally:
            _close_owned(fd, _custody)
    return _Object(
        path=str(path),
        device=before.st_dev,
        inode=before.st_ino,
        kind=kind,
        size=total,
        sha256=_artifact_digest(rows),
    ).model_dump()


def _matches(
    expected: _Object,
    path: str,
    *,
    metadata: bool = False,
    cancel=None,
    _read_budget=None,
    _custody=None,
) -> bool:
    owned_custody = None
    try:
        from .mobile_preview_budget import read_options

        budget, custody = read_options(_read_budget, _custody)
        if budget is None:
            actual = observe_artifact(Path(path), metadata=metadata)
        else:
            from .mobile_builtin_preservation import _preservation_budget
            from .mobile_rollback_io import observation
            from .storage_admission import _CaptureFileDescriptors

            _preservation_budget(budget)
            if custody is None:
                budget.reserve(512)
                custody = owned_custody = _CaptureFileDescriptors(None)
            elif type(custody) is not _CaptureFileDescriptors:
                raise TypeError("invalid_mobile_preservation_custody")
            budget.reserve(2048 + 16 * len(path))
            if cancel is None:
                from threading import Event

                cancel = Event()
            actual = observation(Path(path), budget, custody, cancel, metadata=metadata)
    except (OSError, ValueError, RecursionError):
        return False
    finally:
        if owned_custody is not None:
            owned_custody.retire()
    return {
        key: value for key, value in actual.items() if key != "path"
    } == expected.model_dump(exclude={"path"})


def _absent(path: str) -> bool:
    try:
        with pinned_directory(Path(path).parent) as parent:
            os.stat(Path(path).name, dir_fd=parent, follow_symlinks=False)
    except FileNotFoundError:
        # An absent parent could be a disconnected volume. It is not proof that
        # an artifact is absent under the reviewed mounted parent.
        try:
            with pinned_directory(Path(path).parent):
                return True
        except OSError:
            return False
    except OSError:
        return False
    return False


def _states(prepared: _Prepared, *, logical_id: str | None = None) -> dict[str, str]:
    result = {}
    created = {
        item.target: item
        for item in prepared.artifacts
        if item.action == "container" and item.candidate is not None
    }

    def target_absent(path):
        # Moving a created folder back takes its contents' parent away. Once that
        # folder is in staging again and proved gone from its target, nothing is
        # beneath it. Any other missing parent still proves nothing.
        if _absent(path):
            return True
        folder = created.get(str(Path(path).parent))
        return (
            folder is not None
            and _matches(folder.candidate, folder.candidate.path)
            and target_absent(folder.target)
        )

    for item in prepared.artifacts:
        if logical_id is not None and item.logical_id != logical_id:
            continue
        candidate_present = item.candidate is not None and _matches(
            item.candidate, item.candidate.path
        )
        previous = item.previous_metadata or item.previous
        container_present = False
        if item.action == "container" and item.candidate is not None:
            try:
                with pinned_directory(Path(item.target)) as fd:
                    info = os.fstat(fd)
                    children = {
                        Path(other.target).relative_to(item.target).parts[0]
                        for other in prepared.artifacts
                        if Path(item.target) in Path(other.target).parents
                    }
                    container_present = (info.st_dev, info.st_ino) == (
                        item.candidate.device,
                        item.candidate.inode,
                    ) and set(os.listdir(fd)) <= children
            except OSError:
                pass

        def old_at(
            path, previous=previous, metadata=item.previous_metadata is not None
        ):
            return previous is not None and _matches(previous, path, metadata=metadata)

        old_present = (
            old_at(item.target) if item.previous else target_absent(item.target)
        )
        if (
            (candidate_present or item.action == "retire")
            and old_present
            and (item.retained is None or _absent(item.retained))
        ):
            state = "staged"
        elif (
            (candidate_present or item.action == "retire")
            and _absent(item.target)
            and item.retained
            and old_at(item.retained)
        ):
            state = "retired"
        elif (
            item.candidate is not None
            and _absent(item.candidate.path)
            and (
                container_present
                if item.action == "container"
                else _matches(item.candidate, item.target)
            )
            and (
                old_at(item.retained)
                if item.previous and item.retained
                else item.previous is None
            )
        ):
            state = "published"
        else:
            state = "uncertain"
        result[item.logical_id] = state
    return result


class _MoveChild(_Directory):
    mode: int = Field(ge=0)
    owner: int = Field(ge=0)
    size: int = Field(ge=0)
    links: int = Field(ge=0)
    mtime_ns: int
    ctime_ns: int


class _MoveParent(_Evidence):
    state: _DirectoryState
    children: dict[str, _MoveChild] = Field(max_length=MAX_EVENTS)


class _MoveIntent(_Evidence):
    logical_id: str
    step: Literal[
        "retire",
        "publish",
        "unpublish",
        "restore",
        "credential_retire",
        "credential_publish",
        "credential_unpublish",
    ]
    source: _Object
    destination: str
    parents: list[_MoveParent] = Field(min_length=1, max_length=2)


class _MoveObserved(_Evidence):
    intent_digest: str = Field(pattern=r"^[0-9a-f]{64}$")
    moved: bool
    directories: list[_DirectoryState] = Field(max_length=MAX_EVENTS)


class _RollbackStarted(_Evidence):
    prepared_digest: str = Field(pattern=r"^[0-9a-f]{64}$")
    rollback_digest: str = Field(pattern=r"^[0-9a-f]{64}$")
    generation: str = Field(pattern=r"^[0-9a-f]{32}$")
    profiles: list[_ReplacementProfile] = Field(min_length=1, max_length=4096)
    retained_credential_scopes: list[str] = Field(max_length=10000)


class _RollbackCredentialScope(_Evidence):
    purpose: str
    material_digest: str = Field(pattern=r"^[0-9a-f]{64}$")
    value_digest: str = Field(pattern=r"^[0-9a-f]{64}$")


class _RollbackCredentialReference(_Evidence):
    record_id: str = Field(pattern=r"^[0-9a-f]{64}$")
    logical_id: str
    target: str
    artifact_id: str
    owner: Literal["mcp.targets", "calendar.local"]


class _RollbackCredentialArtifact(_Evidence):
    logical_id: str
    candidate: _Object
    metadata: _Object


class _RollbackCredentialPlan(_Evidence):
    rollback_digest: str = Field(pattern=r"^[0-9a-f]{64}$")
    previous_digest: str = Field(pattern=r"^[0-9a-f]{64}$")
    material_digest: str = Field(pattern=r"^[0-9a-f]{64}$")
    scopes: dict[str, _RollbackCredentialScope] = Field(min_length=1, max_length=10000)
    references: list[_RollbackCredentialReference] = Field(
        min_length=1, max_length=10000
    )
    artifacts: list[_RollbackCredentialArtifact] = Field(
        min_length=1, max_length=MAX_EVENTS
    )


class _RollbackCredentialApplied(_Evidence):
    plan_digest: str = Field(pattern=r"^[0-9a-f]{64}$")
    record_id: str = Field(pattern=r"^[0-9a-f]{64}$")
    purpose: str
    value_digest: str = Field(pattern=r"^[0-9a-f]{64}$")


class _OriginalsValidated(_Evidence):
    credential_plan_digest: str | None = Field(default=None, pattern=r"^[0-9a-f]{64}$")
    rollback_started_digest: str = Field(pattern=r"^[0-9a-f]{64}$")
    artifacts: list[_Object] = Field(max_length=MAX_EVENTS)
    directories: list[_DirectoryState] = Field(max_length=MAX_EVENTS)


class _RollbackActivation(_Evidence):
    generation: str = Field(pattern=r"^[0-9a-f]{32}$")
    selectors: list[str] = Field(min_length=1, max_length=4096)
    owners: list[str] = Field(min_length=1, max_length=4096)
    originals_digest: str = Field(pattern=r"^[0-9a-f]{64}$")
    records: list[_Object] = Field(min_length=1, max_length=20000)


class _RolledBack(_Evidence):
    generation: str
    activation_digest: str = Field(pattern=r"^[0-9a-f]{64}$")


class _Installed(_Evidence):
    plan_digest: str = Field(pattern=r"^[0-9a-f]{64}$")
    descriptor_digest: str = Field(pattern=r"^[0-9a-f]{64}$")
    manifest_digest: str = Field(pattern=r"^[0-9a-f]{64}$")
    artifacts: list[_Object] = Field(max_length=MAX_EVENTS)


def _evidence_digest(evidence: dict) -> str:
    return hashlib.sha256(
        json.dumps(evidence, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()


class _ActivationRecorded(_Evidence):
    generation: str = Field(min_length=1, max_length=256)
    plan_digest: str = Field(pattern=r"^[0-9a-f]{64}$")
    installed_digest: str = Field(pattern=r"^[0-9a-f]{64}$")
    selectors: list[str] = Field(min_length=1, max_length=4096)
    owners: list[str] = Field(min_length=1, max_length=4096)
    records: list[_Object] = Field(min_length=3, max_length=MAX_EVENTS)


class _CatalogRecorded(_Evidence):
    generation: str
    activation_digest: str = Field(pattern=r"^[0-9a-f]{64}$")
    records: list[_Object] = Field(min_length=1, max_length=4096)


class _CredentialIntent(_Evidence):
    plan_digest: str = Field(pattern=r"^[0-9a-f]{64}$")
    descriptor_digest: str = Field(pattern=r"^[0-9a-f]{64}$")
    material: _Object
    scopes: dict[str, str] = Field(min_length=1, max_length=10000)


class _CredentialApplied(_Evidence):
    record_id: str = Field(pattern=r"^[0-9a-f]{64}$")
    action: Literal["create", "retain", "reuse"]
    purpose: str
    value_digest: str


class _CredentialsComplete(_Evidence):
    intent_digest: str = Field(pattern=r"^[0-9a-f]{64}$")
    applied_digest: str = Field(pattern=r"^[0-9a-f]{64}$")


class _Committed(_Evidence):
    generation: str = Field(min_length=1, max_length=256)
    activation_digest: str = Field(pattern=r"^[0-9a-f]{64}$")
    catalog_digest: str | None = Field(default=None, pattern=r"^[0-9a-f]{64}$")
    credential_digest: str | None = Field(default=None, pattern=r"^[0-9a-f]{64}$")


_MOBILE_OWNERS = ("db.chachanotes.primary", "db.workspaces", "db.agent_runs")
# Installed targets in owner order, shared by pricing, publication and replay.
_MOBILE_TARGET_VERSIONS = (101, 18, 34)
# A finished import keeps the versions it was recorded with after an app update.
_MOBILE_RECORDED_VERSIONS = (_MOBILE_TARGET_VERSIONS, (101, 16, 34), (101, 16, 33))


def _mobile_version_current(target, version):
    """An owner may upgrade a finished import's database, up to the installed schema."""
    installed = dict(zip(_MOBILE_OWNERS, _MOBILE_TARGET_VERSIONS, strict=True))
    return version in range(target.schema_version, installed[target.owner_id] + 1)


class _MobileWitness(_Evidence):
    path: str
    device: int | None = Field(ge=0)
    inode: int | None = Field(ge=0)
    mode: int | None = Field(ge=0)

    @field_validator("path")
    @classmethod
    def absolute_path(cls, value):
        return _Object.absolute_path(value)


class _MobileTarget(_Evidence):
    owner_id: Literal["db.chachanotes.primary", "db.workspaces", "db.agent_runs"]
    witnesses: list[_MobileWitness] = Field(min_length=2, max_length=256)
    sidecars: list[_MobileWitness] = Field(min_length=3, max_length=3)


class _MobileSelectorReview(_Evidence):
    selector: str
    fingerprint: str | None = Field(pattern=r"^[0-9a-f]{64}$")
    witnesses: list[_MobileWitness] = Field(min_length=2, max_length=256)
    destination_identity: str | None = Field(pattern=r"^[0-9a-f]{64}$")
    targets: list[_MobileTarget] = Field(max_length=3)

    @field_validator("selector")
    @classmethod
    def absolute_path(cls, value):
        return _Object.absolute_path(value)


class _MobileCredentialReview(_Evidence):
    purpose: Literal["legacy", "canonical"]
    issues: list[str] = Field(max_length=10000)

    @field_validator("issues")
    @classmethod
    def manual_only(cls, values):
        import re

        if values != sorted(set(values)) or any(
            not re.fullmatch(r"credential_manual_recovery_required:[0-9a-f]{64}", value)
            for value in values
        ):
            raise ValueError("mobile_credential_review_invalid")
        return values


class _MobileRef(_Evidence):
    sequence: int = Field(ge=0, lt=MAX_EVENTS)
    sha256: str = Field(pattern=r"^[0-9a-f]{64}$")


class _MobilePredecessor(_Evidence):
    operation_id: str = Field(min_length=1, max_length=256)
    control_root: str
    claim_path: str
    claim: _Object
    rolled_back: _MobileRef

    @field_validator("control_root", "claim_path")
    @classmethod
    def absolute_path(cls, value):
        return _Object.absolute_path(value)


class _MobileSuccessor(_Evidence):
    version: Literal[1] = 1
    rolled_back: _MobileRef
    operation_id: str = Field(min_length=1, max_length=256)
    control_root: str
    claim_path: str
    prepared: _MobileRef

    @field_validator("control_root", "claim_path")
    @classmethod
    def absolute_path(cls, value):
        return _Object.absolute_path(value)


class _MobilePrepared(_Evidence):
    predecessor: _MobilePredecessor | None = None
    mode: Literal["mobile_consolidation"] = "mobile_consolidation"
    bootstrap_root: str
    namespaces: list[str] = Field(min_length=1, max_length=4096)
    source_selector: str
    target_selector: str
    source_fingerprint: str = Field(pattern=r"^[0-9a-f]{64}$")
    inventory_digest: str = Field(pattern=r"^[0-9a-f]{64}$")
    selector_fingerprints: list[str] = Field(min_length=2, max_length=2)
    selector_review: list[_MobileSelectorReview] = Field(
        default_factory=list, max_length=4096
    )
    credential_review: list[_MobileCredentialReview] = Field(
        default_factory=list, max_length=2
    )
    targets: list[_MobileTarget] = Field(min_length=3, max_length=3)

    @field_validator("bootstrap_root", "source_selector", "target_selector")
    @classmethod
    def absolute_path(cls, value):
        return _Object.absolute_path(value)


class _MobileSourceClaim(_Evidence):
    version: Literal[1] = 1
    operation_id: str = Field(min_length=1, max_length=256)
    control_root: str
    claim_path: str
    source_dir: str
    source_fingerprint: str = Field(pattern=r"^[0-9a-f]{64}$")
    source_witnesses: list[_MobileWitness] = Field(min_length=2, max_length=256)
    destination_identity: str = Field(pattern=r"^[0-9a-f]{64}$")
    targets: list[_MobileTarget] = Field(min_length=3, max_length=3)

    @field_validator("control_root", "claim_path", "source_dir")
    @classmethod
    def absolute_path(cls, value):
        return _Object.absolute_path(value)


class _MobileCaptureIntent(_Evidence):
    credential_issues: list[str] = Field(default_factory=list, max_length=10000)
    purpose: Literal["legacy", "canonical"]
    destination: str
    source_fingerprint: str = Field(pattern=r"^[0-9a-f]{64}$")
    inventory_digest: str = Field(pattern=r"^[0-9a-f]{64}$")
    destination_identity: str = Field(pattern=r"^[0-9a-f]{64}$")

    @field_validator("destination")
    @classmethod
    def absolute_path(cls, value):
        return _Object.absolute_path(value)


class _MobileCaptureStaged(_Evidence):
    purpose: Literal["legacy", "canonical"]
    temporary: _Object
    destination_parent: _MobileWitness
    temporary_parent: _MobileWitness
    manifest_digest: str = Field(pattern=r"^[0-9a-f]{64}$")
    partition_digest: str = Field(pattern=r"^[0-9a-f]{64}$")


class _MobileCaptureVerified(_Evidence):
    purpose: Literal["legacy", "canonical"]
    archive: _Object
    manifest_digest: str = Field(pattern=r"^[0-9a-f]{64}$")
    partition_digest: str = Field(pattern=r"^[0-9a-f]{64}$")


class _MobileHistoryIntent(_Evidence):
    location: str
    publication: str
    temporary: str
    parent: _MobileWitness
    source_fingerprint: str = Field(pattern=r"^[0-9a-f]{64}$")
    destination_identity: str = Field(pattern=r"^[0-9a-f]{64}$")
    manifest_digest: str = Field(pattern=r"^[0-9a-f]{64}$")
    members_digest: str = Field(pattern=r"^[0-9a-f]{64}$")

    @field_validator("location", "publication", "temporary")
    @classmethod
    def absolute_path(cls, value):
        return _Object.absolute_path(value)


class _MobileHistoryObject(_Evidence):
    intent_digest: str = Field(pattern=r"^[0-9a-f]{64}$")
    artifact: _Object


class _MobileEmptySource(_Evidence):
    source_fingerprint: str = Field(pattern=r"^[0-9a-f]{64}$")


class _MobileCaptureFinal(_Evidence):
    purpose: Literal["legacy", "canonical"]
    verified: _MobileRef


class _MobileTargetFinal(_MobileTarget):
    schema_version: Literal[101, 16, 18, 33, 34]


class _MobileOwnerFinal(_Evidence):
    owner_id: Literal["db.chachanotes.primary", "db.workspaces", "db.agent_runs"]
    master_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    entry_count: int = Field(ge=0, le=2**63 - 1)
    entries_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    command_history_count: int | None = Field(ge=0, le=2**63 - 1)


class _MobileCommitted(_Evidence):
    model_config = ConfigDict(strict=True, extra="forbid", frozen=True)
    version: int = Field(ge=1, le=1)
    kind: Literal["imported", "no_data"]
    source_fingerprint: str = Field(pattern=r"^[0-9a-f]{64}$")
    destination_identity: str = Field(pattern=r"^[0-9a-f]{64}$")
    prepared: _MobileRef
    claim: _MobileRef
    captures: list[_MobileCaptureFinal] = Field(min_length=1, max_length=2)
    targets: list[_MobileTargetFinal] = Field(min_length=3, max_length=3)
    owners: list[_MobileOwnerFinal] = Field(max_length=3)
    history: _MobileRef | None
    pending: _Object
    bootstrap: _Directory


def _mobile_ref(record):
    return {
        "sequence": record.sequence,
        "sha256": hashlib.sha256(_encoded(record)).hexdigest(),
    }


def _mobile_referenced(reference, records, event):
    if reference.sequence >= len(records):
        raise ValueError("mobile_terminal_reference_invalid")
    record = records[reference.sequence]
    if record.event != event or reference.model_dump() != _mobile_ref(record):
        raise ValueError("mobile_terminal_reference_invalid")
    return record


def _validate_mobile_committed(value, prior, prepared, witnesses):
    from .bootstrap import _key

    claim = _mobile_referenced(value.claim, prior, "mobile_claim_observed")
    _mobile_referenced(value.prepared, prior, "mobile_prepared")
    intended = next(row for row in prior if row.event == "mobile_claim_intended")
    if (
        value.prepared.sequence != 0
        or value.source_fingerprint != prepared.source_fingerprint
        or value.destination_identity != intended.evidence["destination_identity"]
        or claim.evidence["path"] != intended.evidence["claim_path"]
        or value.bootstrap.path != prepared.bootstrap_root
        or value.pending.path
        != str(
            Path(prepared.bootstrap_root)
            / ("pending-" + _key(prior[0].operation_id) + ".json")
        )
        or value.pending.kind != "file"
        or value.kind == "no_data"
        and not any(row.event == "mobile_source_empty" for row in prior)
        or value.kind == "imported"
        and any(row.event == "mobile_source_empty" for row in prior)
        or tuple(row.owner_id for row in value.targets) != _MOBILE_OWNERS
        or tuple(row.schema_version for row in value.targets)
        not in _MOBILE_RECORDED_VERSIONS
        or tuple(row.owner_id for row in value.owners)
        != (_MOBILE_OWNERS if value.kind == "imported" else ())
    ):
        raise ValueError("mobile_terminal_scope_invalid")
    for target, original in zip(value.targets, prepared.targets, strict=True):
        if (
            [row.model_dump() for row in target.witnesses]
            != [witnesses[row.path] for row in original.witnesses]
            or target.witnesses[-1].inode is None
            or [row.model_dump() for row in target.sidecars]
            != list(_mobile_sidecar_state(prior, target.owner_id).values())
        ):
            raise ValueError("mobile_terminal_target_invalid")
        _validate_mobile_sidecars(target.witnesses[-1].path, target.sidecars)
    expected = ("legacy", "canonical") if value.kind == "imported" else ("canonical",)
    if tuple(row.purpose for row in value.captures) != expected:
        raise ValueError("mobile_terminal_capture_invalid")
    for capture in value.captures:
        record = _mobile_referenced(capture.verified, prior, "mobile_capture_verified")
        if record.evidence["purpose"] != capture.purpose:
            raise ValueError("mobile_terminal_capture_invalid")
    history = [row for row in prior if row.event == "mobile_history_verified"]
    if (value.history is None) != (not history):
        raise ValueError("mobile_terminal_history_invalid")
    if value.history is not None:
        _mobile_referenced(value.history, prior, "mobile_history_verified")
    for owner in value.owners:
        if (owner.command_history_count is None) != (owner.owner_id != "db.agent_runs"):
            raise ValueError("mobile_terminal_owner_invalid")


class _MobilePathIntent(_Evidence):
    before: _MobileWitness
    kind: Literal["directory", "database"]
    temporary: str | None = None


class _MobilePathStaged(_Evidence):
    target: str
    temporary: _MobileWitness
    parent: _MobileWitness


class _MobilePathObserved(_Evidence):
    after: _MobileWitness


class _MobileOwner(_Evidence):
    owner_id: Literal["db.chachanotes.primary", "db.workspaces", "db.agent_runs"]
    path: str

    @field_validator("path")
    @classmethod
    def absolute_path(cls, value):
        return _Object.absolute_path(value)


class _MobileSidecars(_Evidence):
    owner_id: Literal["db.chachanotes.primary", "db.workspaces", "db.agent_runs"]
    phase: Literal["recovered", "retired"]
    witnesses: list[_MobileWitness] = Field(min_length=3, max_length=3)


def _mobile_sidecar_state(records, owner_id):
    prepared = _MobilePrepared.model_validate(records[0].evidence)
    target = next(target for target in prepared.targets if target.owner_id == owner_id)
    result = {row.path: row.model_dump() for row in target.sidecars}
    for record in records:
        if (
            record.event == "mobile_mode_observed"
            and record.evidence["after"]["path"] in result
        ):
            row = record.evidence["after"]
            result[row["path"]] = row
        if (
            record.event == "mobile_sidecars_observed"
            and record.evidence["owner_id"] == owner_id
        ):
            result = {row["path"]: row for row in record.evidence["witnesses"]}
    return result


def _validate_mobile_sidecars(path, rows):
    if tuple(row.path for row in rows) != tuple(
        path + suffix for suffix in ("-wal", "-shm", "-journal")
    ):
        raise ValueError("mobile_sidecar_scope_invalid")
    for row in rows:
        if row.inode is None:
            if (row.device, row.mode) != (None, None):
                raise ValueError("mobile_sidecar_witness_invalid")
        elif row.device is None or row.mode is None or not stat.S_ISREG(row.mode):
            raise ValueError("mobile_sidecar_witness_invalid")


def _mobile_active_owner(records):
    for record in reversed(records):
        if record.event == "mobile_owner_opened":
            return record.evidence
        if record.event == "mobile_owner_retired":
            return None
    return None


def _mobile_state(records):
    """Replay only typed path transitions; owner records never prove a batch commit."""
    prepared = _MobilePrepared.model_validate(records[0].evidence)
    witnesses = {
        row.path: row.model_dump()
        for target in prepared.targets
        for row in target.witnesses
    }
    for record in records:
        if record.event in {"mobile_path_observed", "mobile_mode_observed"}:
            row = record.evidence["after"]
            if row["path"] in witnesses:
                witnesses[row["path"]] = row
    if any(row.event.startswith("mobile_rollback_") for row in records):
        from .mobile_rollback_records import replay_witnesses

        replay_witnesses(records, witnesses)
    return prepared, witnesses


def _validate_mobile(event, evidence, prior):
    if event == "mobile_successor_intended":
        from .mobile_lineage import _validate_successor

        return _validate_successor(evidence, prior)
    if event.startswith("mobile_rollback_") or event == "mobile_rolled_back":
        from .mobile_rollback_records import validate_rollback

        return validate_rollback(event, evidence, prior)
    if any(
        row.event in {"mobile_rollback_started", "mobile_rolled_back"} for row in prior
    ):
        raise ValueError("mobile_rollback_direction_frozen")
    models = {
        "mobile_prepared": _MobilePrepared,
        "mobile_path_intended": _MobilePathIntent,
        "mobile_path_staged": _MobilePathStaged,
        "mobile_claim_intended": _MobileSourceClaim,
        "mobile_claim_observed": _Object,
        "mobile_capture_intended": _MobileCaptureIntent,
        "mobile_capture_staged": _MobileCaptureStaged,
        "mobile_capture_verified": _MobileCaptureVerified,
        "mobile_source_empty": _MobileEmptySource,
        "mobile_history_intended": _MobileHistoryIntent,
        "mobile_history_staged": _MobileHistoryObject,
        "mobile_history_observed": _MobileHistoryObject,
        "mobile_history_verified": _MobileHistoryObject,
        "mobile_path_observed": _MobilePathObserved,
        "mobile_owner_opened": _MobileOwner,
        "mobile_owner_retired": _MobileOwner,
        "mobile_mode_intended": _MobileWitness,
        "mobile_mode_observed": _MobilePathObserved,
        "mobile_sidecars_observed": _MobileSidecars,
        "mobile_committed": _MobileCommitted,
    }
    if event not in models:
        raise ValueError("journal_transition_invalid")
    value = models[event].model_validate(dict(evidence))
    if not prior:
        if event != "mobile_prepared":
            raise ValueError("journal_transition_invalid")
        if tuple(row.owner_id for row in value.targets) != _MOBILE_OWNERS:
            raise ValueError("mobile_owner_scope_invalid")
        seen = {}
        targets = []
        for target in value.targets:
            path = Path(target.witnesses[-1].path)
            expected = tuple(reversed((path, *path.parents)))
            if tuple(Path(row.path) for row in target.witnesses) != expected:
                raise ValueError("mobile_witness_chain_invalid")
            _validate_mobile_sidecars(str(path), target.sidecars)
            targets.extend((str(path), *(row.path for row in target.sidecars)))
            for row in target.witnesses:
                fields = (row.device, row.inode, row.mode)
                if any(v is None for v in fields) and fields != (None, None, None):
                    raise ValueError("mobile_witness_invalid")
                if seen.setdefault(row.path, row) != row:
                    raise ValueError("mobile_witness_conflict")
        if len(set(targets)) != 12:
            raise ValueError("mobile_target_alias")
    else:
        if prior[0].event != "mobile_prepared" or event == "mobile_prepared":
            raise ValueError("journal_transition_invalid")
        prepared, witnesses = _mobile_state(prior)
        if any(row.event == "mobile_committed" for row in prior):
            raise ValueError("mobile_operation_terminal")
        last = prior[-1]
        if last.event in {
            "mobile_history_intended",
            "mobile_history_staged",
            "mobile_history_observed",
        }:
            intent = next(
                row.evidence for row in prior if row.event == "mobile_history_intended"
            )
            expected_event = {
                "mobile_history_intended": "mobile_history_staged",
                "mobile_history_staged": "mobile_history_observed",
                "mobile_history_observed": "mobile_history_verified",
            }[last.event]
            if event != expected_event or value.intent_digest != _evidence_digest(
                intent
            ):
                raise ValueError("mobile_history_unsettled")
            expected_path = (
                intent["temporary"]
                if event == "mobile_history_staged"
                else intent["publication"]
            )
            if (
                value.artifact.path != expected_path
                or value.artifact.kind != "directory"
            ):
                raise ValueError("mobile_history_scope_invalid")
            if last.event != "mobile_history_intended" and value.artifact.model_dump(
                exclude={"path"}
            ) != {
                key: item
                for key, item in last.evidence["artifact"].items()
                if key != "path"
            }:
                raise ValueError("mobile_history_changed")
        elif event == "mobile_history_intended":
            claims = [
                row.evidence for row in prior if row.event == "mobile_claim_intended"
            ]
            captures = [
                row.evidence for row in prior if row.event == "mobile_capture_verified"
            ]
            if (
                _mobile_active_owner(prior) is not None
                or last.event not in {"mobile_capture_verified", "mobile_owner_retired"}
                or any(row.event == event for row in prior)
                or len(claims) != 1
                or {row["purpose"] for row in captures} != {"legacy", "canonical"}
                or value.source_fingerprint != prepared.source_fingerprint
                or value.destination_identity != claims[0]["destination_identity"]
                or value.manifest_digest
                != next(
                    row["manifest_digest"]
                    for row in captures
                    if row["purpose"] == "legacy"
                )
                or Path(value.location).parts[-4:]
                != (
                    "agent_history",
                    "imports",
                    value.destination_identity,
                    value.source_fingerprint,
                )
                or Path(value.publication)
                not in (Path(value.location), *list(Path(value.location).parents)[:3])
                or Path(value.publication).parent != Path(value.parent.path)
                or Path(value.temporary).parent != Path(value.parent.path)
                or Path(value.temporary).name
                != ".mobile-history-"
                + hashlib.sha256(claims[0]["operation_id"].encode()).hexdigest()
                or value.parent.inode is None
            ):
                raise ValueError("mobile_history_scope_invalid")
        elif last.event == "mobile_claim_intended":
            encoded = json.dumps(
                last.evidence, sort_keys=True, separators=(",", ":")
            ).encode()
            artifact_rows = [
                ("", "file", len(encoded), hashlib.sha256(encoded).hexdigest())
            ]
            digest = hashlib.sha256(
                json.dumps(artifact_rows, separators=(",", ":")).encode()
            ).hexdigest()
            if (
                event != "mobile_claim_observed"
                or value.path != last.evidence["claim_path"]
                or value.kind != "file"
                or value.size != len(encoded)
                or value.sha256 != digest
            ):
                raise ValueError("mobile_claim_unverified")
        elif last.event == "mobile_capture_intended":
            intent = last.evidence
            if (
                event != "mobile_capture_staged"
                or value.purpose != intent["purpose"]
                or value.temporary.kind != "file"
                or Path(value.destination_parent.path)
                != Path(intent["destination"]).parent
                or Path(value.temporary_parent.path)
                != Path(value.temporary.path).parent
                or Path(value.temporary_parent.path).parent
                != Path(value.destination_parent.path)
                or not Path(value.temporary_parent.path).name.startswith(
                    ".backup-write-"
                )
            ):
                raise ValueError("mobile_capture_unverified")
        elif last.event == "mobile_capture_staged":
            intent = prior[-2].evidence
            expected = {**last.evidence["temporary"], "path": intent["destination"]}
            if (
                event != "mobile_capture_verified"
                or value.purpose != intent["purpose"]
                or value.archive.model_dump() != expected
                or value.manifest_digest != last.evidence["manifest_digest"]
                or value.partition_digest != last.evidence["partition_digest"]
            ):
                raise ValueError("mobile_capture_unverified")
        elif last.event == "mobile_path_intended":
            before = last.evidence["before"]
            temporary = last.evidence.get("temporary")
            if temporary is not None:
                expected_mode = (
                    stat.S_IFDIR | 0o700
                    if last.evidence["kind"] == "directory"
                    else stat.S_IFREG | 0o600
                )
                if (
                    event != "mobile_path_staged"
                    or value.target != before["path"]
                    or value.temporary.path != temporary
                    or value.temporary.inode is None
                    or value.temporary.mode != expected_mode
                    or value.parent.model_dump()
                    != witnesses[str(Path(before["path"]).parent)]
                    or value.temporary.device != value.parent.device
                ):
                    raise ValueError("mobile_creation_unverified")
            else:
                if event != "mobile_path_observed":
                    raise ValueError("mobile_creation_unsettled")
                if value.after.path != before["path"] or any(
                    item is None
                    for item in (
                        value.after.device,
                        value.after.inode,
                        value.after.mode,
                    )
                ):
                    raise ValueError("mobile_creation_unverified")
                check = (
                    stat.S_ISDIR
                    if last.evidence["kind"] == "directory"
                    else stat.S_ISREG
                )
                if not check(value.after.mode):
                    raise ValueError("mobile_creation_kind_invalid")
        elif last.event == "mobile_path_staged":
            expected = {**last.evidence["temporary"], "path": last.evidence["target"]}
            if event != "mobile_path_observed" or value.after.model_dump() != expected:
                raise ValueError("mobile_creation_unverified")
        elif last.event == "mobile_mode_intended":
            expected = {**last.evidence, "mode": stat.S_IFREG | 0o600}
            if event != "mobile_mode_observed" or value.after.model_dump() != expected:
                raise ValueError("mobile_mode_unsettled")
        elif (owner := _mobile_active_owner(prior)) is not None:
            if event == "mobile_mode_intended":
                before = value.model_dump()
                allowed = {
                    owner["path"]: witnesses[owner["path"]],
                    **_mobile_sidecar_state(prior, owner["owner_id"]),
                }
                if (
                    before != allowed.get(before["path"])
                    or before["inode"] is None
                    or not stat.S_ISREG(before["mode"])
                    or stat.S_IMODE(before["mode"]) == 0o600
                ):
                    raise ValueError("mobile_mode_unreviewed")
            elif event == "mobile_sidecars_observed":
                if value.owner_id != owner["owner_id"]:
                    raise ValueError("mobile_sidecar_scope_invalid")
                _validate_mobile_sidecars(owner["path"], value.witnesses)
            elif event != "mobile_owner_retired" or value.model_dump() != owner:
                raise ValueError("mobile_owner_not_retired")
        elif event == "mobile_committed":
            if last.event != "mobile_owner_retired":
                raise ValueError("mobile_terminal_owners_not_retired")
            _validate_mobile_committed(value, prior, prepared, witnesses)
        elif event == "mobile_claim_intended":
            if (
                last.event != "mobile_prepared"
                or value.operation_id != prior[0].operation_id
                or value.source_fingerprint != prepared.source_fingerprint
                or value.targets != prepared.targets
            ):
                raise ValueError("mobile_claim_scope_invalid")
        elif event == "mobile_source_empty":
            if (
                last.event != "mobile_claim_observed"
                or value.source_fingerprint != prepared.source_fingerprint
            ):
                raise ValueError("mobile_empty_source_unverified")
        elif event == "mobile_capture_intended":
            expected_purpose = (
                "legacy" if last.event == "mobile_claim_observed" else "canonical"
            )
            if (
                last.event
                not in {
                    "mobile_claim_observed",
                    "mobile_source_empty",
                    "mobile_capture_verified",
                }
                or last.event == "mobile_capture_verified"
                and last.evidence["purpose"] != "legacy"
                or value.purpose != expected_purpose
                or value.source_fingerprint != prepared.source_fingerprint
                or value.inventory_digest != prepared.inventory_digest
                or value.credential_issues
                != next(
                    (
                        row.issues
                        for row in prepared.credential_review
                        if row.purpose == value.purpose
                    ),
                    [],
                )
                or value.destination_identity
                != next(
                    row.evidence["destination_identity"]
                    for row in prior
                    if row.event == "mobile_claim_intended"
                )
            ):
                raise ValueError("mobile_capture_scope_invalid")
        elif event == "mobile_path_intended":
            if (
                witnesses.get(value.before.path) != value.before.model_dump()
                or value.before.inode is not None
            ):
                raise ValueError("mobile_creation_unreviewed")
            if value.temporary is not None:
                import re

                prefix = (
                    ".mobile-create-"
                    + hashlib.sha256(prior[0].operation_id.encode()).hexdigest()
                    + "-"
                )
                temporary = Path(value.temporary)
                if temporary.parent != Path(
                    value.before.path
                ).parent or not re.fullmatch(
                    re.escape(prefix) + r"[0-9a-f]{32}", temporary.name
                ):
                    raise ValueError("mobile_creation_temporary_invalid")
            leaves = {target.witnesses[-1].path for target in prepared.targets}
            if (value.kind == "database") != (value.before.path in leaves):
                raise ValueError("mobile_creation_kind_invalid")
            parent = witnesses.get(str(Path(value.before.path).parent))
            if parent is None or parent["inode"] is None:
                raise ValueError("mobile_creation_parent_missing")
        elif event == "mobile_owner_opened":
            target = next(
                row for row in prepared.targets if row.owner_id == value.owner_id
            )
            if (
                value.path != target.witnesses[-1].path
                or witnesses[value.path]["inode"] is None
            ):
                raise ValueError("mobile_owner_scope_invalid")
        else:
            raise ValueError("journal_transition_invalid")
    return value.model_dump(
        exclude={"predecessor"}
        if event == "mobile_prepared" and "predecessor" not in evidence
        else set()
    )


class _Event(_Evidence):
    version: Literal[1] = 1
    operation_id: str
    sequence: int = Field(ge=0, lt=MAX_EVENTS)
    previous: str
    event: Literal[
        "mobile_prepared",
        "mobile_path_intended",
        "mobile_path_staged",
        "mobile_claim_intended",
        "mobile_claim_observed",
        "mobile_capture_intended",
        "mobile_capture_staged",
        "mobile_capture_verified",
        "mobile_source_empty",
        "mobile_history_intended",
        "mobile_history_staged",
        "mobile_history_observed",
        "mobile_history_verified",
        "mobile_path_observed",
        "mobile_owner_opened",
        "mobile_owner_retired",
        "mobile_mode_intended",
        "mobile_mode_observed",
        "mobile_sidecars_observed",
        "mobile_committed",
        "mobile_successor_intended",
        "mobile_rollback_started",
        "mobile_rollback_stage_intended",
        "mobile_rollback_stage_observed",
        "mobile_rollback_move_intended",
        "mobile_rollback_move_observed",
        "mobile_rollback_metadata_intended",
        "mobile_rollback_metadata_observed",
        "mobile_rolled_back",
        "candidate_staged",
        "prepublication_aborted",
        "prepared",
        "rollback_verified",
        "publication_started",
        "artifact_retired",
        "artifact_published",
        "installed_validated",
        "activation_recorded",
        "catalog_registered",
        "credential_intended",
        "credential_applied",
        "credentials_completed",
        "committed",
        "move_intended",
        "move_observed",
        "rollback_started",
        "originals_validated",
        "rollback_activation_recorded",
        "rolled_back",
        "rollback_metadata_started",
        "rollback_metadata_applied",
        "rollback_credentials_planned",
        "rollback_credential_applied",
        "directory_metadata_started",
        "directory_metadata_applied",
    ]
    evidence: dict


def _identity(info: os.stat_result) -> tuple:
    return (
        info.st_dev,
        info.st_ino,
        info.st_mode,
        info.st_size,
        info.st_mtime_ns,
        info.st_ctime_ns,
    )


def _encoded(record: _Event) -> bytes:
    return json.dumps(
        record.model_dump(), sort_keys=True, separators=(",", ":")
    ).encode()


_CREDENTIAL_PLAN_EVENTS = {
    "rollback_credentials_planned",
    "rollback_credential_applied",
}


def _unapplied_credentials(rows):
    """Record IDs of the latest rollback credential plan with no receipt yet."""
    missing = set()
    for row in rows:
        if row.event == "rollback_credentials_planned":
            missing = set(row.evidence["scopes"])
        elif row.event == "rollback_credential_applied":
            missing.discard(row.evidence["record_id"])
    return missing


def _validate(
    event: str,
    evidence: Mapping[str, object],
    prior: list[_Event],
    *,
    historical: bool = False,
    validate_prepared: Callable[[dict], _Prepared] = _Prepared.model_validate,
) -> dict:
    if event.startswith("mobile_") or (prior and prior[0].event == "mobile_prepared"):
        return _validate_mobile(event, evidence, prior)
    unapplied = event == "rollback_started" and _unapplied_credentials(prior)
    if event not in _CREDENTIAL_PLAN_EVENTS and not any(
        row.event == "rollback_started" for row in prior
    ):
        # ADR-435: until rollback_started, planning or writing rollback
        # credentials moves no file, so a forward row follows as if they were
        # not there.
        prior = [row for row in prior if row.event not in _CREDENTIAL_PLAN_EVENTS]
    events = [record.event for record in prior]
    lifecycle = [
        value
        for value in events
        if value
        not in {
            "candidate_staged",
            "credential_intended",
            "credential_applied",
            "credentials_completed",
            "move_intended",
            "move_observed",
        }
    ]
    prepared_record = next((row for row in prior if row.event == "prepared"), None)
    allowed = (
        {"candidate_staged", "prepared"}
        if not prior
        else (
            {"prepared"}
            if events == ["candidate_staged"]
            else {"rollback_verified", "publication_started"}
            if lifecycle == ["prepared"]
            else {"publication_started"}
            if lifecycle == ["prepared", "rollback_verified"]
            else {
                "artifact_retired",
                "artifact_published",
                "installed_validated",
                "directory_metadata_started",
                "directory_metadata_applied",
            }
            if "publication_started" in events
            else set()
        )
    )
    if (
        events
        and events[-1] == "rollback_verified"
        and prepared_record.evidence.get("credential_scopes")
    ):
        allowed = {"credential_intended"}
    if events and events[-1] in {"credential_intended", "credential_applied"}:
        allowed = {"credential_applied", "credentials_completed"}
    if events and events[-1] == "credentials_completed":
        allowed = {"publication_started"}
    if events and events[-1] == "committed":
        allowed = set()
    elif events and events[-1] == "activation_recorded":
        allowed = (
            {"catalog_registered"}
            if prepared_record.evidence.get("isolated_profiles")
            else {"committed"}
        )
    elif events and events[-1] == "catalog_registered":
        allowed = {"committed"}
    elif events and events[-1] == "installed_validated":
        allowed.add("activation_recorded")
    rolling = "rollback_started" in events
    if "publication_started" in events and not rolling and "committed" not in events:
        allowed.add("move_intended")
    if (
        prepared_record is not None
        and prepared_record.evidence["mode"] == "replace"
        and "rollback_verified" in events
        and not rolling
        and "committed" not in events
    ):
        allowed.add("rollback_started")
    if rolling:
        allowed = {
            "move_intended",
            "rollback_metadata_started",
            "rollback_metadata_applied",
            "originals_validated",
        }
        if events[-1] == "originals_validated":
            allowed = {"rollback_activation_recorded"}
        elif events[-1] == "rollback_activation_recorded":
            allowed = {"rolled_back"}
        elif events[-1] == "rolled_back":
            allowed = set()
    if events and events[-1] == "move_intended":
        allowed = {"move_observed"}
    if (
        prepared_record is not None
        and prepared_record.evidence["mode"] == "replace"
        and "rollback_verified" in events
        and not any(value in events for value in ("committed", "rolled_back"))
        and events[-1] != "move_intended"
    ):
        allowed.add("rollback_credentials_planned")
        if "rollback_credentials_planned" in events:
            allowed.add("rollback_credential_applied")
    if events in (["candidate_staged"], ["candidate_staged", "prepared"]):
        allowed.add("prepublication_aborted")
    if events and events[-1] == "prepublication_aborted":
        allowed = set()
    if event not in allowed:
        raise ValueError("journal_transition_invalid")
    if unapplied:
        raise ValueError("rollback_credential_application_incomplete")
    if (
        event == "publication_started"
        and prepared_record.evidence["mode"] == "replace"
        and "rollback_verified" not in events
    ):
        raise ValueError("rollback_required")
    model = {
        "move_intended": _MoveIntent,
        "move_observed": _MoveObserved,
        "rollback_started": _RollbackStarted,
        "originals_validated": _OriginalsValidated,
        "rollback_activation_recorded": _RollbackActivation,
        "rolled_back": _RolledBack,
        "rollback_credentials_planned": _RollbackCredentialPlan,
        "rollback_credential_applied": _RollbackCredentialApplied,
        "rollback_metadata_started": _DirectoryIntent,
        "rollback_metadata_applied": _DirectoryProgress,
        "candidate_staged": _CandidateReceipt,
        "prepublication_aborted": _PrepublicationAbort,
        "prepared": _Prepared,
        "rollback_verified": _Rollback,
        "artifact_retired": _Progress,
        "artifact_published": _Progress,
        "installed_validated": _Installed,
        "activation_recorded": _ActivationRecorded,
        "catalog_registered": _CatalogRecorded,
        "credential_intended": _CredentialIntent,
        "credential_applied": _CredentialApplied,
        "credentials_completed": _CredentialsComplete,
        "committed": _Committed,
        "directory_metadata_started": _DirectoryIntent,
        "directory_metadata_applied": _DirectoryProgress,
    }.get(event, _Evidence)
    try:
        validate = validate_prepared if model is _Prepared else model.model_validate
        validated = validate(dict(evidence))
        if event in {
            "move_intended",
            "move_observed",
            "rollback_started",
            "originals_validated",
            "rollback_activation_recorded",
            "rolled_back",
            "rollback_metadata_started",
            "rollback_metadata_applied",
            "rollback_credentials_planned",
            "rollback_credential_applied",
        }:
            _validate_reverse_evidence(
                event,
                validated,
                prior,
                prepared_record,
                validate_prepared(prepared_record.evidence),
                historical=historical,
            )
        elif isinstance(validated, _PrepublicationAbort):
            receipt = _CandidateReceipt.model_validate(prior[0].evidence)
            if (
                validated.candidate_digest != _evidence_digest(prior[0].evidence)
                or validated.publication.plan_digest != receipt.plan_digest
                or validated.publication.archive_digest != receipt.archive_digest
                or validated.publication.descriptor != receipt.descriptor
                or validated.prepared_digest
                != (
                    _evidence_digest(prepared_record.evidence)
                    if prepared_record
                    else None
                )
                or (
                    prepared_record is not None
                    and (
                        prepared_record.evidence["mode"] != "replace"
                        or validated.publication
                        != validate_prepared(prepared_record.evidence).publication
                    )
                )
            ):
                raise ValueError("prepublication_abort_unverified")
        elif isinstance(validated, _Rollback):
            prepared = validate_prepared(prepared_record.evidence)
            if validated.safety_sources != prepared.safety_sources:
                raise ValueError("rollback_safety_coverage_mismatch")
            expected_projections = {
                row.path: row
                for artifact in prepared.artifacts
                for row in artifact.rollback_projection_roots
            }
            observed_projections = {
                row.path: row for row in validated.projection_groups
            }
            if (
                len(observed_projections) != len(validated.projection_groups)
                or observed_projections != expected_projections
            ):
                raise ValueError("rollback_projection_coverage_mismatch")
            if validated.sqlite_groups or validated.projection_groups:
                coverage = {
                    row.logical_id
                    for row in prepared.artifacts
                    if row.previous is not None
                } | {row.logical_id for row in prepared.directory_metadata}
                if set(validated.coverage) != coverage:
                    raise ValueError("rollback_coverage_mismatch")
            if validated.sqlite_groups:
                if not prepared.rollback_sources:
                    raise ValueError("rollback_sqlite_coverage_mismatch")
                expected = {row.logical_id: row for row in prepared.rollback_sources}
                observed = {
                    row.logical_id: _RollbackSource.model_validate(
                        {
                            key: value
                            for key, value in row.model_dump().items()
                            if key in _RollbackSource.model_fields
                        }
                    )
                    for row in validated.sqlite_groups
                }
                if (
                    len(observed) != len(validated.sqlite_groups)
                    or observed != expected
                ):
                    raise ValueError("rollback_sqlite_coverage_mismatch")
            elif prepared.rollback_sources or any(
                row.rollback_requires_owner for row in prepared.artifacts
            ):
                raise ValueError("rollback_sqlite_owner_receipt_required")
            if validated.credential_issues != sorted(set(validated.credential_issues)):
                raise ValueError("rollback_credential_issues_invalid")
        elif isinstance(validated, _ActivationRecorded):
            prepared = validate_prepared(prepared_record.evidence)
            if (
                prepared.publication is None
                or validated.generation != prepared.generation
                or validated.plan_digest != prepared.publication.plan_digest
                or validated.installed_digest != _evidence_digest(prior[-1].evidence)
                or validated.selectors != sorted(set(validated.selectors))
                or not set(validated.selectors) <= set(prepared.publication.selectors)
                or validated.owners != sorted(set(validated.owners))
                or any(
                    not owner or len(owner) > 256 or "\0" in owner
                    for owner in validated.owners
                )
                or len({item.path for item in validated.records})
                != len(validated.records)
                or any(item.kind != "file" for item in validated.records)
            ):
                raise ValueError("activation_context_invalid")
            for selector in validated.selectors:
                _Object.absolute_path(selector)
        elif isinstance(validated, _CatalogRecorded):
            prepared = validate_prepared(prepared_record.evidence)
            if (
                validated.generation != prepared.generation
                or validated.activation_digest != _evidence_digest(prior[-1].evidence)
                or len(validated.records) != len(prepared.isolated_profiles)
                or len({row.path for row in validated.records})
                != len(validated.records)
            ):
                raise ValueError("catalog_context_invalid")
        elif isinstance(validated, _CredentialIntent):
            prepared = validate_prepared(prepared_record.evidence)
            if (
                validated.material != prepared.credential_material
                or validated.scopes != prepared.credential_scopes
                or validated.plan_digest != prepared.publication.plan_digest
                or validated.descriptor_digest != prepared.publication.descriptor.sha256
                or "rollback_verified" not in events
            ):
                raise ValueError("credential_intent_invalid")
        elif isinstance(validated, _CredentialApplied):
            intent = next(
                row.evidence for row in prior if row.event == "credential_intended"
            )
            planned = json.loads(intent["scopes"].get(validated.record_id, "{}"))
            if (
                validated.action != planned.get("action")
                or validated.purpose
                != planned.get("purpose", planned.get("target_ref", ""))
                or any(
                    row.event == "credential_applied"
                    and row.evidence["record_id"] == validated.record_id
                    for row in prior
                )
                or (validated.action == "retain" and validated.value_digest != "")
                or (
                    validated.action in {"create", "reuse"}
                    and (
                        len(validated.value_digest) != 64
                        or any(
                            c not in "0123456789abcdef" for c in validated.value_digest
                        )
                    )
                )
            ):
                raise ValueError("credential_application_invalid")
        elif isinstance(validated, _CredentialsComplete):
            intent = next(
                row.evidence for row in prior if row.event == "credential_intended"
            )
            applied = {
                row.evidence["record_id"]: row.evidence
                for row in prior
                if row.event == "credential_applied"
            }
            if (
                set(applied) != set(intent["scopes"])
                or validated.intent_digest != _evidence_digest(intent)
                or validated.applied_digest != _evidence_digest(applied)
            ):
                raise ValueError("credential_application_incomplete")
        elif isinstance(validated, _Committed):
            activation = next(
                row for row in prior if row.event == "activation_recorded"
            )
            catalog = next(
                (row for row in prior if row.event == "catalog_registered"), None
            )
            credential = next(
                (row for row in prior if row.event == "credentials_completed"), None
            )
            if (
                validated.credential_digest
                != (_evidence_digest(credential.evidence) if credential else None)
                or validated.generation != activation.evidence["generation"]
                or validated.activation_digest != _evidence_digest(activation.evidence)
                or validated.catalog_digest
                != (_evidence_digest(catalog.evidence) if catalog else None)
            ):
                raise ValueError("commit_context_invalid")
        elif isinstance(validated, (_DirectoryIntent, _DirectoryProgress)):
            prepared = validate_prepared(prepared_record.evidence)
            item = next(
                (
                    item
                    for item in prepared.directory_metadata
                    if item.logical_id == validated.logical_id
                ),
                None,
            )
            if item is None or any(
                row.event == event
                and row.evidence["logical_id"] == validated.logical_id
                for row in prior
            ):
                raise ValueError("directory_metadata_progress_invalid")
            observed = (
                validated.before
                if isinstance(validated, _DirectoryIntent)
                else validated.observed
            )
            if (observed.path, observed.device, observed.inode) != (
                item.previous.path,
                item.previous.device,
                item.previous.inode,
            ):
                raise ValueError("directory_metadata_progress_invalid")
            if isinstance(validated, _DirectoryIntent):
                expected_before = item.previous
                for record in prior:
                    if record.event in {"artifact_retired", "artifact_published"}:
                        for value in record.evidence.get("directories", []):
                            if value["path"] == item.previous.path:
                                expected_before = _DirectoryState.model_validate(value)
                if (
                    validated.applied != item.applied
                    or validated.before != expected_before
                ):
                    raise ValueError("directory_metadata_progress_invalid")
            elif not any(
                row.event == "directory_metadata_started"
                and row.evidence["logical_id"] == validated.logical_id
                for row in prior
            ) or (observed.mode, observed.mtime_ns) != (
                item.applied.mode,
                item.applied.mtime_ns,
            ):
                raise ValueError("directory_metadata_progress_invalid")
        elif isinstance(validated, _Installed):
            receipt = next(
                (row for row in prior if row.event == "candidate_staged"), None
            )
            if receipt is None:
                raise ValueError("installed_context_invalid")
            if (
                any(
                    getattr(validated, key) != receipt.evidence[key]
                    for key in ("plan_digest", "manifest_digest")
                )
                or validated.descriptor_digest
                != receipt.evidence["descriptor"]["sha256"]
            ):
                raise ValueError("installed_context_invalid")
            prepared = validate_prepared(prepared_record.evidence)
            completed = {
                row.evidence["logical_id"]
                for row in prior
                if row.event == "directory_metadata_applied"
            }
            if (
                not {item.logical_id for item in prepared.directory_metadata}
                <= completed
            ):
                raise ValueError("directory_metadata_progress_invalid")
            expected = {
                item.path: (item.device, item.inode)
                for item in prepared.installed_paths
            }
            observed = {
                item.path: (item.device, item.inode) for item in validated.artifacts
            }
            retirement_only = False
            if not expected:
                retirement_ids = {item.logical_id for item in prepared.artifacts}
                retired = [
                    row.evidence["logical_id"]
                    for row in prior
                    if row.event == "artifact_retired"
                ]
                rollback = next(
                    (row.evidence for row in prior if row.event == "rollback_verified"),
                    None,
                )
                # An authenticated absence can require only removals. Each real
                # retirement still needs rollback coverage and completed progress.
                retirement_only = (
                    prepared.mode == "replace"
                    and prepared.publication is not None
                    and bool(retirement_ids)
                    and not prepared.directory_metadata
                    and all(
                        item.action == "retire"
                        and item.candidate is None
                        and item.previous is not None
                        and item.previous_metadata is not None
                        and item.retained is not None
                        for item in prepared.artifacts
                    )
                    and set(retired) == retirement_ids
                    and len(retired) == len(retirement_ids)
                    and rollback is not None
                    and set(rollback["coverage"]) == retirement_ids
                    and not any(row.event == "artifact_published" for row in prior)
                )
            if (
                not expected
                and not retirement_only
                or expected != observed
                or len(observed) != len(validated.artifacts)
            ):
                raise ValueError("installed_objects_invalid")
        elif isinstance(validated, _Prepared):
            artifacts = validated.artifacts
            metadata = validated.directory_metadata
            if (
                len({item.logical_id for item in metadata}) != len(metadata)
                or len({item.previous.path for item in metadata}) != len(metadata)
                or any(
                    item.parent.path != str(Path(item.previous.path).parent)
                    for item in metadata
                )
            ):
                raise ValueError("directory_metadata_mapping_invalid")
            if len({item.logical_id for item in artifacts}) != len(artifacts) or len(
                {item.target for item in artifacts}
            ) != len(artifacts):
                raise ValueError("duplicate_artifact")
            if any(
                (item.candidate is None) != (item.action == "retire")
                or item.candidate is not None
                and item.candidate.path == item.target
                or item.previous
                and item.previous.path != item.target
                or (item.previous is None) != (item.retained is None)
                for item in artifacts
            ):
                raise ValueError("artifact_mapping_invalid")
        elif isinstance(validated, _Progress):
            items = {
                item.logical_id: item
                for item in validate_prepared(prepared_record.evidence).artifacts
            }
            item = items.get(validated.logical_id)
            if item is None or any(
                row.event == event
                and row.evidence["logical_id"] == validated.logical_id
                for row in prior
                if row.event in {"artifact_retired", "artifact_published"}
            ):
                raise ValueError("artifact_progress_invalid")
            if (
                event == "artifact_retired"
                and item.previous is None
                or event == "artifact_published"
                and item.candidate is None
            ):
                raise ValueError("artifact_progress_invalid")
            expected_directories = {
                directory.previous.path: (
                    directory.previous.device,
                    directory.previous.inode,
                )
                for directory in validate_prepared(
                    prepared_record.evidence
                ).directory_metadata
                if directory.previous.path == str(Path(item.target).parent)
            }
            observed_directories = {
                directory.path: (directory.device, directory.inode)
                for directory in validated.directories
            }
            if expected_directories != observed_directories or len(
                validated.directories
            ) != len(observed_directories):
                raise ValueError("directory_metadata_progress_invalid")
            expected = (
                item.previous_metadata
                if event == "artifact_retired"
                else item.candidate
            )
            destination = item.retained if event == "artifact_retired" else item.target
            if (
                expected is None
                or validated.observed.path != destination
                or validated.observed.model_dump(exclude={"path"})
                != expected.model_dump(exclude={"path"})
            ):
                raise ValueError("artifact_progress_invalid")
        return validated.model_dump()
    except (ValidationError, TypeError, ValueError):
        raise ValueError("journal_evidence_invalid") from None


def _validate_reverse_evidence(
    event, value, prior, prepared_record, prepared, *, historical=False
):
    items = {item.logical_id: item for item in prepared.artifacts}
    rolling = next((row for row in prior if row.event == "rollback_started"), None)
    if event == "move_intended":
        item = items.get(value.logical_id)
        if item is None or (
            value.step in {"unpublish", "restore"}
            or value.step.startswith("credential_")
        ) != (rolling is not None):
            raise ValueError("move_context_invalid")
        if value.step.startswith("credential_"):
            candidates = [
                entry
                for row in prior
                if row.event == "rollback_credentials_planned"
                for entry in _RollbackCredentialPlan.model_validate(
                    row.evidence
                ).artifacts
                if entry.logical_id == item.logical_id
            ]
            latest = next((entry for entry in reversed(candidates)), None)
            if value.step == "credential_retire" and latest is not None:
                source, source_path, target = item.previous, item.target, item.retained
            elif value.step == "credential_publish" and latest is not None:
                source, source_path, target = (
                    latest.candidate,
                    latest.candidate.path,
                    item.target,
                )
            elif value.step == "credential_unpublish":
                source = next(
                    (
                        entry.candidate
                        for entry in candidates
                        if entry.candidate.path == value.destination
                    ),
                    None,
                )
                source_path, target = item.target, value.destination
            else:
                raise ValueError("move_mapping_invalid")
        else:
            source, target = {
                "retire": (item.previous, item.retained),
                "publish": (item.candidate, item.target),
                "unpublish": (
                    item.candidate,
                    item.candidate.path if item.candidate else None,
                ),
                "restore": (item.previous, item.target),
            }[value.step]
            source_path = (
                item.target
                if value.step == "unpublish"
                else item.retained
                if value.step == "restore"
                else source.path
                if source
                else None
            )
        if (
            source is None
            or value.source.model_dump(exclude={"path"})
            != source.model_dump(exclude={"path"})
            or value.source.path != source_path
            or value.destination != target
        ):
            raise ValueError("move_mapping_invalid")
        paths = {str(Path(source_path).parent), str(Path(target).parent)}
        if {p.state.path for p in value.parents} != paths or len(value.parents) != len(
            paths
        ):
            raise ValueError("move_parent_invalid")
        for parent in value.parents:
            for name, child in parent.children.items():
                if Path(name).name != name or child.path != str(
                    Path(parent.state.path) / name
                ):
                    raise ValueError("move_child_invalid")
    elif event == "move_observed":
        if prior[
            -1
        ].event != "move_intended" or value.intent_digest != _evidence_digest(
            prior[-1].evidence
        ):
            raise ValueError("move_context_invalid")
        expected = {
            row.previous.path: (row.previous.device, row.previous.inode)
            for row in prepared.directory_metadata
        }
        if {row.path: (row.device, row.inode) for row in value.directories} != expected:
            raise ValueError("move_directory_invalid")
    elif event == "rollback_credentials_planned":
        rollback = next(row for row in prior if row.event == "rollback_verified")
        if value.rollback_digest != _evidence_digest(
            rollback.evidence
        ) or value.previous_digest != _evidence_digest(prior[-1].evidence):
            raise ValueError("rollback_credential_plan_invalid")
        artifact_ids = {row.logical_id for row in value.artifacts}
        if (
            len(artifact_ids) != len(value.artifacts)
            or {row.record_id for row in value.references} != set(value.scopes)
            or len(value.references) != len(value.scopes)
            or artifact_ids != {row.artifact_id for row in value.references}
        ):
            raise ValueError("rollback_credential_plan_invalid")
        for row in value.artifacts:
            item = items.get(row.logical_id)
            if (
                item is None
                or item.previous is None
                or row.candidate.path != row.metadata.path
                or (row.candidate.device, row.candidate.inode, row.candidate.kind)
                != (row.metadata.device, row.metadata.inode, row.metadata.kind)
                or row.candidate.device != item.previous.device
                or Path(item.retained).parent not in Path(row.candidate.path).parents
                or row.candidate.kind != item.previous.kind
            ):
                raise ValueError("rollback_credential_plan_invalid")
        for row in value.references:
            item = items[row.artifact_id]
            if not (
                Path(row.target) == Path(item.target)
                or item.previous.kind == "directory"
                and Path(item.target) in Path(row.target).parents
            ):
                raise ValueError("rollback_credential_plan_invalid")
        for scope in value.scopes.values():
            import re

            if (
                re.fullmatch(
                    r"(?:recovery_[0-9a-f]{32}_[A-Za-z0-9_.-]+|caldav:recovery_[0-9a-f]{32})",
                    scope.purpose,
                )
                is None
            ):
                raise ValueError("rollback_credential_plan_invalid")
    elif event == "rollback_credential_applied":
        plan = next(
            row
            for row in reversed(prior)
            if row.event == "rollback_credentials_planned"
        )
        expected = plan.evidence["scopes"].get(value.record_id)
        phase = prior[prior.index(plan) + 1 :]
        if (
            expected is None
            or value.plan_digest != _evidence_digest(plan.evidence)
            or value.purpose != expected["purpose"]
            or value.value_digest != expected["value_digest"]
            or any(
                row.event == event and row.evidence["record_id"] == value.record_id
                for row in phase
            )
        ):
            raise ValueError("rollback_credential_value_invalid")
    elif event == "rollback_started":
        rollback = next(row for row in prior if row.event == "rollback_verified")
        if (
            value.prepared_digest != _evidence_digest(prepared_record.evidence)
            or value.rollback_digest != _evidence_digest(rollback.evidence)
            or value.generation == prepared.generation
            or {row.config for row in value.profiles}
            != {row.config for row in prepared.replacement_profiles}
            or len(value.profiles) != len(prepared.replacement_profiles)
            or {row.installation_id for row in value.profiles}
            & {row.installation_id for row in prepared.replacement_profiles}
            or len({row.installation_id for row in value.profiles})
            != len(value.profiles)
        ):
            raise ValueError("rollback_context_invalid")
        if value.retained_credential_scopes != sorted(prepared.credential_scopes):
            raise ValueError("rollback_credential_context_invalid")
    elif event == "originals_validated":
        expected = {
            item.target: item.previous_metadata
            for item in prepared.artifacts
            if item.previous is not None
        }
        credential = next(
            (
                row
                for row in reversed(prior)
                if row.event == "rollback_credentials_planned"
            ),
            None,
        )
        if value.credential_plan_digest != (
            _evidence_digest(credential.evidence) if credential else None
        ):
            raise ValueError("rollback_credential_plan_invalid")
        if credential:
            for row in _RollbackCredentialPlan.model_validate(
                credential.evidence
            ).artifacts:
                expected[items[row.logical_id].target] = row.metadata.model_copy(
                    update={"path": items[row.logical_id].target}
                )
            if _unapplied_credentials(prior):
                raise ValueError("rollback_credential_application_incomplete")
        if (
            value.rollback_started_digest != _evidence_digest(rolling.evidence)
            or {row.path: row for row in value.artifacts} != expected
            or len(value.artifacts) != len(expected)
        ):
            raise ValueError("originals_evidence_invalid")
        originals = {
            row.previous.path: row.previous for row in prepared.directory_metadata
        }
        if (
            len(value.directories) != len(originals)
            or {row.path for row in value.directories} != set(originals)
            or any(
                (row.device, row.inode, row.mode, row.mtime_ns)
                != (
                    originals[row.path].device,
                    originals[row.path].inode,
                    originals[row.path].mode,
                    originals[row.path].mtime_ns,
                )
                for row in value.directories
            )
        ):
            raise ValueError("original_metadata_invalid")
    elif event == "rollback_activation_recorded":
        # Historical copied records cannot authorize execution. Validate their
        # recorded owner syntax without importing services or today's owner set.
        # Live journal admission retains the installed-owner equality check.
        if historical:
            owners = sorted(set(value.owners))
            if any(not owner or len(owner) > 256 or "\0" in owner for owner in owners):
                raise ValueError("rollback_activation_invalid")
        else:
            from .owner_registry import install_adapters

            owners = sorted(
                {row.owner_id for row in install_adapters() if row.activation_required}
            )

        if (
            value.generation != rolling.evidence["generation"]
            or value.originals_digest != _evidence_digest(prior[-1].evidence)
            or len({row.path for row in value.records}) != len(value.records)
            or any(row.kind != "file" for row in value.records)
            or value.selectors
            != sorted(row["config"] for row in rolling.evidence["profiles"])
            or value.owners != owners
        ):
            raise ValueError("rollback_activation_invalid")
    elif event == "rolled_back":
        if value.generation != rolling.evidence[
            "generation"
        ] or value.activation_digest != _evidence_digest(prior[-1].evidence):
            raise ValueError("rollback_terminal_invalid")
    elif event in {"rollback_metadata_started", "rollback_metadata_applied"}:
        credential = next(
            (
                row
                for row in reversed(prior)
                if row.event == "rollback_credentials_planned"
            ),
            None,
        )
        if credential:
            prior = prior[prior.index(credential) + 1 :]
        item = next(
            (
                row
                for row in prepared.directory_metadata
                if row.logical_id == value.logical_id
            ),
            None,
        )
        if item is None or any(
            row.event == event and row.evidence["logical_id"] == value.logical_id
            for row in prior
        ):
            raise ValueError("rollback_metadata_invalid")
        if event == "rollback_metadata_started":
            if (
                value.before.path != item.previous.path
                or value.applied.mode != item.previous.mode
                or value.applied.mtime_ns != item.previous.mtime_ns
                or (value.before.device, value.before.inode)
                != (item.previous.device, item.previous.inode)
            ):
                raise ValueError("rollback_metadata_invalid")
        elif (
            not any(
                row.event == "rollback_metadata_started"
                and row.evidence["logical_id"] == value.logical_id
                for row in prior
            )
            or value.observed.path != item.previous.path
            or (
                value.observed.device,
                value.observed.inode,
                value.observed.mode,
                value.observed.mtime_ns,
            )
            != (
                item.previous.device,
                item.previous.inode,
                item.previous.mode,
                item.previous.mtime_ns,
            )
        ):
            raise ValueError("rollback_metadata_invalid")


def parse_event_records(
    operation_id: str,
    members: Iterable[tuple[str, dict]],
    *,
    historical: bool = False,
) -> list[_Event]:
    """Parse ordered records without opening any path or constructing authority.

    Args:
        operation_id: Expected operation identity, supplied independently of rows.
        members: Bounded ordered member names and already decoded JSON objects.
        historical: Check inert copied history; never discover live owner state.

    Returns:
        Strictly validated events, including transition and hash-chain evidence.

    Raises:
        ValueError: The sequence, schema, identity, or event evidence is invalid.
    """
    if (
        type(operation_id) is not str  # noqa: E721 - Match native journal identity validation.
        or not 0 < len(operation_id) <= 256
        or "\0" in operation_id
    ):
        raise ValueError("operation_id_invalid")
    return _extend_records(operation_id, [], members, historical=historical)


def _extend_records(
    operation_id: str,
    accepted: list[_Event],
    members: Iterable[tuple[str, dict]],
    *,
    historical: bool = False,
) -> list[_Event]:
    """Parse the members that follow ``accepted`` exactly as a full parse would."""
    records = list(accepted)
    previous = hashlib.sha256(_encoded(records[-1])).hexdigest() if records else ""
    prepared = None

    def validate_prepared(evidence):
        # Nearly every later record is checked against the ``prepared`` record,
        # and a log has only one: validate it once per parse.
        nonlocal prepared
        if prepared is None or prepared[0] != evidence:
            prepared = evidence, _Prepared.model_validate(evidence)
        return prepared[1]

    for index, (name, value) in enumerate(members, start=len(records)):
        if index >= MAX_EVENTS:
            raise ValueError("journal_limit")
        if name != f"{index:06d}.json":
            raise ValueError("journal_sequence_invalid")
        if not isinstance(value, dict):
            raise ValueError("record_version")
        if type(value.get("version")) is not int or value["version"] != 1:  # noqa: E721 - JSON bool is not an integer
            raise ValueError("record_version")
        record = _Event.model_validate(value)
        if (
            record.operation_id != operation_id
            or record.sequence != index
            or record.previous != previous
        ):
            raise ValueError("journal_sequence_invalid")
        _validate(
            record.event,
            record.evidence,
            records,
            historical=historical,
            validate_prepared=validate_prepared,
        )
        records.append(record)
        previous = hashlib.sha256(_encoded(record)).hexdigest()
    return records


# What ``Journal._parsed`` holds, for every journal in share_parsed_records().
_shared_parses: ContextVar[dict] = ContextVar("shared_journal_parses")


@contextmanager
def share_parsed_records():
    """Let journals opened in this block reuse the records another one parsed.

    One backup discovers its sources in several passes, and each pass opens new
    journals for the same completed Replace. Every read still opens and checks
    each record file and refuses a changed log (``_parse_ordinary_records``).
    """
    token = _shared_parses.set({})
    try:
        yield
    finally:
        _shared_parses.reset(token)


class Journal:
    """Serialize local records under a stable lock and retain incomplete writes.

    Reopening existing evidence never repairs files or clears bootstrap pointers.
    The caller supplies a locally chosen private control root, never an archive
    locator. A missing, corrupt, or interrupted sequence remains recovery-required.
    """

    def __init__(self, root: Path, operation_id: str):
        if (
            type(operation_id) is not str  # noqa: E721 - Exact identity type is part of native admission.
            or not 0 < len(operation_id) <= 256
            or "\0" in operation_id
        ):
            raise ValueError("operation_id_invalid")
        allowed, reason = qualified_for("admission", root)
        if not allowed:
            raise OSError(reason)
        self.operation_id = operation_id
        self.root = root / (
            "operation-" + hashlib.sha256(operation_id.encode()).hexdigest()
        )
        try:
            create_private_directory(self.root)
        except FileExistsError:
            pass
        else:
            with pinned_directory(self.root) as parent:
                Admission._create_lock(parent, "journal.lock")
                flush_directory(parent)
        with pinned_directory(self.root) as parent:
            info = os.fstat(parent)
            if info.st_uid != os.geteuid() or info.st_mode & 0o077:
                raise ValueError("journal_not_private")
            self._identity = info.st_dev, info.st_ino
        # TASK-40310: the members last read with the events they parsed to, and
        # each record this journal flushed with the identity it had then.
        self._parsed: dict[Path, tuple[list[tuple[str, str]], list[_Event]]] = {}
        self._flushed: dict[str, tuple] = {}

    @classmethod
    def _open_existing(cls, root, operation_id, *, _budget, _custody):
        """Observe existing native history without any creation fallback."""
        if (
            cls is not Journal
            or type(operation_id) is not str
            or not 0 < len(operation_id) <= 256
            or "\0" in operation_id
        ):
            raise ValueError("operation_id_invalid")
        if _custody.close_failed:
            raise OSError("capture_resource_close_failed")
        allowed, reason = qualified_for("admission", root)
        if not allowed:
            raise OSError(reason)
        _budget.reserve(4096 + 32 * len(str(root)) + 8 * len(operation_id))
        path = root / ("operation-" + hashlib.sha256(operation_id.encode()).hexdigest())
        with _custody.pinned_directory(path) as parent:
            info = os.fstat(parent)
            if info.st_uid != os.geteuid() or info.st_mode & 0o077:
                raise ValueError("journal_not_private")
            journal = object.__new__(Journal)
            journal.operation_id, journal.root = operation_id, path
            journal._identity = info.st_dev, info.st_ino
        return journal

    @contextmanager
    def _locked(self, *, exclusive: bool, _custody=None):
        from .mobile_journal_frame import _current
        from .mobile_preview_budget import read_options

        _, _custody = read_options(custody=_custody)

        frame = _current(self)
        if frame is not None:
            if exclusive:
                raise ValueError("mobile_nested_journal_write_forbidden")
            # The lexical native owner still holds the actual exclusive lock.
            # Installed capture checks may read that same frame without opening
            # a second flock and blocking their own operation.
            frame.check()
            yield frame.parent
            frame.check()
            return
        pin = pinned_directory if _custody is None else _custody.pinned_directory
        with pin(self.root) as parent:
            info = os.fstat(parent)
            if (info.st_dev, info.st_ino) != self._identity or info.st_mode & 0o077:
                raise ValueError("journal_identity_changed")
            lock = os.open(
                "journal.lock", os.O_RDWR | os.O_NOFOLLOW | os.O_NONBLOCK, dir_fd=parent
            )
            if _custody is not None:
                _custody.fds.append(lock)
            try:
                info = os.fstat(lock)
                if (
                    not stat.S_ISREG(info.st_mode)
                    or info.st_nlink != 1
                    or info.st_uid != os.geteuid()
                    or info.st_mode & 0o077
                ):
                    raise ValueError("journal_lock_invalid")
                fcntl.flock(lock, fcntl.LOCK_EX if exclusive else fcntl.LOCK_SH)
                named = os.stat("journal.lock", dir_fd=parent, follow_symlinks=False)
                if (named.st_dev, named.st_ino) != (info.st_dev, info.st_ino):
                    raise ValueError("journal_lock_changed")
                yield parent
            finally:
                if _custody is None:
                    os.close(lock)
                else:
                    _custody.close_descriptor(lock)
                    _custody.fds.remove(lock)

    def _records(self, parent: int, *, _budget=None, _custody=None) -> list[_Event]:
        from .mobile_journal_frame import _current
        from .mobile_preview_budget import read_options

        _budget, _custody = read_options(_budget, _custody)

        frame = _current(self, parent)
        if frame is not None:
            if _budget is not None and _budget is not frame.budget:
                raise ValueError("mobile_native_budget_changed")
            frame.verify()
            return frame.records
        return self._parse_records(parent, _budget=_budget, _custody=_custody)

    def _parse_records(self, parent: int, *, _budget=None, _custody=None):
        """Read current records under the ordinary lock or the native held custody."""
        info = os.fstat(parent)
        if (info.st_dev, info.st_ino) != self._identity:
            raise ValueError("journal_directory_changed")
        claim_present = False
        if _budget is not None:
            if _custody is None:
                raise ValueError("mobile_native_custody_required")
            names = []
            iterator = os.scandir(parent)
            _custody.directory_iterators.append(iterator)
            try:
                for entry in iterator:
                    if entry.name == "mobile-source-claim.json":
                        claim_present = True
                        continue
                    if entry.name in {
                        "journal.lock",
                        "verified-manifest.json",
                        "restore-plan.json",
                    }:
                        continue
                    _budget.value(entry.name)
                    _budget.container(1)
                    names.append(entry.name)
                    if len(names) > MAX_EVENTS:
                        raise ValueError("journal_limit")
            finally:
                _custody.close_directory_iterator(iterator)
            names.sort()
        else:
            names = sorted(
                name
                for name in os.listdir(parent)
                if name
                not in {"journal.lock", "verified-manifest.json", "restore-plan.json"}
            )
        if _budget is None and "mobile-source-claim.json" in names:
            claim_present = True
            names.remove("mobile-source-claim.json")
        if len(names) > MAX_EVENTS:
            raise ValueError("journal_limit")

        def members():
            for index, name in enumerate(names):
                if name != f"{index:06d}.json":
                    raise ValueError("journal_sequence_invalid")
                raw = _read(
                    parent,
                    name,
                    max_bytes=RECOVERY_RECORD_BYTES,
                    _budget=_budget,
                    _custody=_custody,
                )
                if _budget is not None:
                    _budget.value(raw, text_copies=4)
                yield name, raw

        stream = members()
        if _budget is not None:
            records = parse_event_records(self.operation_id, stream)
        else:
            first = next(stream, None)
            if first is not None:
                stream = chain((first,), stream)
            value = first[1] if first is not None else None
            event = value.get("event") if isinstance(value, dict) else None
            # Native history always revalidates the full chain.
            if isinstance(event, str) and event.startswith("mobile_"):
                records = parse_event_records(self.operation_id, stream)
            else:
                records = self._parse_ordinary_records(stream)
        from .mobile_lineage import _validate_local_claim

        _validate_local_claim(self, parent, records, claim_present, _budget, _custody)
        return records

    def _parse_ordinary_records(self, members_stream):
        # Every record is read and checked on every call. Parsing is a pure
        # function of the ordered members, so only the members from the first
        # one that differs from the last read are parsed again (TASK-40310).
        # Members compare as unescaped JSON text: dict equality would take 1 for
        # 1.0 or true, and escaped text an emoji for two lone surrogates, which
        # the strict parse refuses. The last read may be another journal's: see
        # share_parsed_records().
        parsed = _shared_parses.get(self._parsed)
        known, events = parsed.get(self.root, ([], []))
        members: list[tuple[str, str]] = []

        def read():
            for name, value in members_stream:
                members.append((name, json.dumps(value, ensure_ascii=False)))
                yield name, value

        stream = read()
        same = 0
        for member in stream:
            if same < len(known) and members[-1] == known[same]:
                same += 1
                continue
            records = _extend_records(
                self.operation_id, events[:same], chain((member,), stream)
            )
            break
        else:
            records = events[:same]
        parsed[self.root] = members, records
        return list(records)

    def record(self, event: str, evidence: Mapping[str, object]) -> None:
        """Flush one strictly typed exclusive record; failed writes remain evidence."""
        if event.startswith("mobile_"):
            raise ValueError("mobile_native_session_required")
        if event in {
            "prepublication_aborted",
            "move_intended",
            "move_observed",
            "rollback_started",
            "originals_validated",
            "rollback_activation_recorded",
            "rolled_back",
            "rollback_metadata_started",
            "rollback_metadata_applied",
            "rollback_credentials_planned",
            "rollback_credential_applied",
        }:
            raise ValueError("recovery_execution_required")
        if event in {
            "credential_intended",
            "credential_applied",
            "credentials_completed",
        }:
            raise ValueError("credential_held_application_required")
        if event == "rollback_verified" and evidence.get("safety_sources"):
            raise ValueError("rollback_held_capture_required")
        if event == "catalog_registered":
            raise ValueError("catalog_finalization_required")
        if event == "rollback_verified" and (
            evidence.get("sqlite_groups") or evidence.get("projection_groups")
        ):
            raise ValueError("rollback_held_capture_required")
        with self._locked(exclusive=True) as parent:
            self._append(parent, event, evidence)

    @staticmethod
    def _flush_record(
        parent: int, name: str, expected: dict, *, max_bytes: int = MAX_RECORD
    ) -> None:
        """Reestablish durability of a complete but possibly unflushed record."""
        fd = os.open(name, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK, dir_fd=parent)
        try:
            before = os.fstat(fd)
            if _read(parent, name, max_bytes=max_bytes) != expected:
                raise ValueError("durable_record_changed")
            named = os.stat(name, dir_fd=parent, follow_symlinks=False)
            if _identity(named) != _identity(before):
                raise ValueError("durable_record_changed")
            flush_file(fd)
            if _identity(os.fstat(fd)) != _identity(before) or _identity(
                os.stat(name, dir_fd=parent, follow_symlinks=False)
            ) != _identity(before):
                raise ValueError("durable_record_changed")
        finally:
            os.close(fd)

    def _flush_records(self, parent: int) -> None:
        """Revalidate and flush accepted history under the held journal lock.

        A record this journal already flushed is skipped while its file identity
        and its parsed record are both unchanged (TASK-40310).
        """
        for row in self._records(parent):
            name = f"{row.sequence:06d}.json"
            seen = _identity(os.stat(name, dir_fd=parent, follow_symlinks=False)), row
            ordinary = not row.event.startswith("mobile_")
            if ordinary and self._flushed.get(name) == seen:
                continue
            self._flush_record(
                parent, name, row.model_dump(), max_bytes=RECOVERY_RECORD_BYTES
            )
            if ordinary:
                self._flushed[name] = seen
        flush_directory(parent)

    def _append(
        self,
        parent: int,
        event: str,
        evidence: Mapping[str, object],
        *,
        _budget=None,
        _custody=None,
    ) -> None:
        """Append while the caller retains this operation's exclusive lock."""
        records = self._records(parent, _budget=_budget, _custody=_custody)
        if _budget is not None:
            _budget.value(evidence, text_copies=4)
        validated = _validate(event, evidence, records)
        record = _Event(
            operation_id=self.operation_id,
            sequence=len(records),
            previous=hashlib.sha256(_encoded(records[-1])).hexdigest()
            if records
            else "",
            event=event,
            evidence=validated,
        )
        encoded = _encoded(record)
        if len(encoded) > RECOVERY_RECORD_BYTES:
            raise ValueError("journal_record_limit")
        Admission._write_new_record(parent, f"{len(records):06d}.json", encoded)
        flush_directory(parent)

    def prepare_publication(
        self,
        candidate,
        plan,
        *,
        bootstrap_root,
        namespaces,
        selectors,
        generation,
        replacement_profiles=(),
        incoming_credentials=None,
        _source_archive=None,
        _source_read_budget=None,
        _source_journal=None,
        _source_session=None,
        _source_cancel=None,
    ):
        """Bind an explicit local publication context; never infer its scope."""
        from .publication import _prepare

        source_options = {}
        if any(
            value is not None
            for value in (
                _source_archive,
                _source_read_budget,
                _source_journal,
                _source_session,
                _source_cancel,
            )
        ):
            source_options = {
                "_source_archive": _source_archive,
                "_source_read_budget": _source_read_budget,
                "_source_journal": _source_journal,
                "_source_session": _source_session,
                "_source_cancel": _source_cancel,
            }
        _prepare(
            self,
            candidate,
            plan,
            bootstrap_root,
            namespaces,
            selectors,
            generation,
            replacement_profiles=replacement_profiles,
            incoming_credentials=incoming_credentials,
            **source_options,
        )

    def record_candidate(self, stage, plan, archive):
        """Durably bind successful staging to the independently verified archive."""
        from .archive_reader import verify_sealed
        from .publication import _descriptor, _plan_digest
        from .restore_plan import recheck_targets

        verify_sealed(archive)
        if plan.archive_digest != archive.digest:
            raise ValueError("archive_plan_mismatch")
        with self._locked(exclusive=True) as parent:
            recheck_targets(plan)
            _descriptor(stage, plan)
            from .limits import ArchiveLimits

            if len(archive.manifest_bytes) > ArchiveLimits().manifest_bytes:
                raise ValueError("manifest_limit")
            try:
                Admission._write_new_record(
                    parent, "verified-manifest.json", archive.manifest_bytes
                )
            except FileExistsError:
                from .archive_reader import _regular

                with _regular(self.root / "verified-manifest.json") as stream:
                    if (
                        stream.read(ArchiveLimits().manifest_bytes + 1)
                        != archive.manifest_bytes
                    ):
                        raise ValueError("verified_manifest_changed") from None
                    flush_file(stream.fileno())
            flush_directory(parent)
            from .plan_records import save_plan

            local_plan = save_plan(self, parent, plan)
            self._append(
                parent,
                "candidate_staged",
                {
                    "local_plan": local_plan,
                    "stage": observe_artifact(stage),
                    "descriptor": observe_artifact(stage / "candidate.json"),
                    "archive_digest": archive.digest,
                    "manifest_digest": hashlib.sha256(
                        archive.manifest_bytes
                    ).hexdigest(),
                    "plan_digest": _plan_digest(plan),
                },
            )

    def validate_installed(self, candidate, plan):
        """Prove installed bytes and metadata without releasing recovery admission."""
        from .publication import _validate_installed

        return _validate_installed(self, candidate, plan)

    def verify_rollback(self, path, *, password, work_root, cancel, coverage):
        """Authenticate exact raw rollback coverage without persisting its secret."""
        from .publication import _verify_rollback

        _verify_rollback(self, path, password, work_root, cancel, coverage)

    def artifact_states(self) -> dict[str, str]:
        """Classify staged/published/uncertain objects without mutating either name."""
        with self._locked(exclusive=False) as parent:
            records = self._records(parent)
            if not records:
                raise ValueError("journal_preparation_missing")
            prepared = next((row for row in records if row.event == "prepared"), None)
            if prepared is None:
                raise ValueError("journal_preparation_missing")
            return _states(_Prepared.model_validate(prepared.evidence))

    def recover(self) -> str:
        """Read local evidence without cleanup, publication, or fence changes."""
        try:
            with self._locked(exclusive=False) as parent:
                records = self._records(parent)
                if records and records[-1].event == "prepared":
                    states = _states(_Prepared.model_validate(records[-1].evidence))
                    if all(state == "staged" for state in states.values()):
                        return "prepared"
        except (OSError, ValueError, RuntimeError):
            return "recovery_required"
        return "recovery_required"
