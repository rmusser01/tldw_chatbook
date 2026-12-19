"""Device-local registration and exact launch claims for llama.cpp executables."""

from __future__ import annotations

import hashlib
import os
import re
import stat
from collections.abc import Callable, Mapping
from contextlib import contextmanager, nullcontext
from dataclasses import dataclass, field
from pathlib import Path
from threading import Event
from typing import TYPE_CHECKING, Annotated, ContextManager, Iterator, Literal
from uuid import uuid4

import portalocker
import psutil
from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    ValidationError,
    field_validator,
    model_validator,
)

from tldw_chatbook.Backup_Recovery.bootstrap import RecoveryRequired
from tldw_chatbook.Backup_Recovery.native_files import (
    flush_directory,
    pinned_directory,
    rename_noreplace,
)
from tldw_chatbook.Backup_Recovery.profile_paths import (
    LLAMACPP_RUNTIME_DIRECTORY as RUNTIME_DIRECTORY,
)
from tldw_chatbook.Utils.input_validation import strict_json_loads
from tldw_chatbook.Utils.local_process_pins import (
    ProcessPin,
    canonical_uuid4,
    child_group_absent,
)
from tldw_chatbook.Utils.path_validation import validate_path_simple
from tldw_chatbook.Utils.private_paths import (
    PrivateFileWritePrecondition,
    atomic_private_write_bytes,
    lexical_path,
    open_private_binary,
    open_private_lock_stream,
    secure_private_directory,
    unlink_private_file,
)

if TYPE_CHECKING:
    from .llamacpp_runtime_bundle import ReleasePin


_MAX_DOCUMENT = 1024 * 1024
_MAX_INSTALL_MANIFEST = 512 * 1024
INSTALLS_DIRECTORY = "installs"
INSTALL_MANIFEST = "manifest.json"
_MAX_RECORDS = 64
_MAX_QUALIFICATION_CONTEXTS = 128
_MAX_TOMBSTONES = 8
_REGISTRY_VERSION = 2
_MAX_CLAIMS = 64
_MAX_CLAIM_BYTES = 8 * 1024
_CLAIM_TEMP = re.compile(r"\.[a-f0-9-]{36}\.json\.[a-f0-9]{16}\.tmp\Z")
_MAX_LOCATOR = 4096
_MAX_BINARY = 512 * 1024 * 1024
_DIGEST = Annotated[str, Field(pattern=r"^[a-f0-9]{64}$")]
_LEAF = Annotated[str, Field(pattern=r"^[A-Za-z0-9_][A-Za-z0-9._+-]{0,255}$")]
_FLAG = Annotated[str, Field(pattern=r"^--?[A-Za-z0-9][A-Za-z0-9_-]{0,61}$")]
_BUILD = Annotated[str, Field(pattern=r"^b[0-9]{1,12}( \([a-f0-9]{7,64}\))?$")]
_REVISION = Annotated[int, Field(ge=0, le=2**63 - 1)]
RuntimeStatus = Literal["registered", "executable", "changed", "unavailable"]


# Only admit the server's established launch settings from the parent. The
# managed loader gets no plugin paths, library injection or ambient credentials.
_MANAGED_LAUNCH_ENV = frozenset(
    {
        "LLAMA_ARG_N_GPU_LAYERS",
        "LLAMA_ARG_CTX_SIZE",
        "LLAMA_ARG_THREADS",
        "LLAMA_ARG_N_PARALLEL",
        "LLAMA_ARG_FLASH_ATTN",
        "LLAMA_ARG_CACHE_TYPE_K",
        "LLAMA_ARG_CACHE_TYPE_V",
        "LLAMA_ARG_BATCH",
        "LLAMA_ARG_UBATCH",
        "LLAMA_ARG_DEVICE",
        "LLAMA_ARG_SPLIT_MODE",
        "LLAMA_ARG_MAIN_GPU",
        "LLAMA_ARG_TENSOR_SPLIT",
        "LLAMA_ARG_SSL_CERT_FILE",
        "LLAMA_ARG_SSL_KEY_FILE",
        "LLAMA_ARG_API_PREFIX",
        "LLAMA_API_KEY",
        "LLAMA_ARG_API_KEY_FILE",
        "LLAMA_ARG_MMPROJ",
        "LLAMA_ARG_HOST",
        "LLAMA_ARG_PORT",
    }
)


def managed_launch_environment(environment: Mapping[str, str]) -> dict[str, str]:
    """Use a minimal OS environment and known llama.cpp server settings."""
    return {
        "PATH": os.defpath,
        "LANG": "C",
        "LC_ALL": "C",
        **{
            key: value
            for key, value in environment.items()
            if key in _MANAGED_LAUNCH_ENV
        },
    }


class RuntimeRegistryError(RuntimeError):
    """A path-free refusal suitable for a Lab status message."""


class _DocumentError(RuntimeRegistryError):
    pass


class _StrictModel(BaseModel):
    model_config = ConfigDict(strict=True, extra="forbid", frozen=True)


class RuntimeRef(_StrictModel):
    """Opaque identity of one observed executable generation."""

    runtime_id: str
    fingerprint: _DIGEST

    _validate_id = field_validator("runtime_id")(canonical_uuid4)


class QualificationContext(_StrictModel):
    """The exact model bytes and effective settings, shared across builds."""

    model_sha256: _DIGEST
    settings_sha256: _DIGEST

    @property
    def key(self) -> str:
        return hashlib.sha256(
            f"llama.cpp qualification v1:{self.model_sha256}:{self.settings_sha256}".encode(
                "ascii"
            )
        ).hexdigest()


class RuntimeQualificationReceipt(_StrictModel):
    """Bounded inference evidence for an exact owned runtime generation."""

    ref: RuntimeRef
    context: QualificationContext
    build: _BUILD
    claim_id: str
    context_tokens: Annotated[int, Field(gt=0, le=2**31 - 1)] | None = None
    slots: Annotated[int, Field(gt=0, le=2**16)] | None = None

    _validate_claim_id = field_validator("claim_id")(canonical_uuid4)


@dataclass(frozen=True)
class RuntimeQualificationHistory:
    """The current and previous distinct known-good builds for one context."""

    context: QualificationContext
    receipts: tuple[RuntimeQualificationReceipt, ...]


@dataclass(frozen=True)
class RuntimeView:
    """Safe registration facts for the Lab."""

    ref: RuntimeRef
    status: RuntimeStatus
    build: str | None
    flags: tuple[str, ...] | None
    flags_complete: bool = False
    flash_attention_values: bool | None = None
    release_tag: str | None = None


@dataclass(frozen=True)
class RuntimeCatalog:
    """One revision of the path-free registry projection."""

    revision: int = 0
    records: tuple[RuntimeView, ...] = ()
    selected: RuntimeRef | None = None
    history: tuple[RuntimeQualificationHistory, ...] = ()
    pending_removals: int = 0


class _FileStamp(_StrictModel):
    device: int
    inode: int
    size: int
    mtime_ns: int
    ctime_ns: int
    mode: int

    @classmethod
    def observed(cls, info: os.stat_result) -> _FileStamp:
        return cls(
            device=info.st_dev,
            inode=info.st_ino,
            size=info.st_size,
            mtime_ns=info.st_mtime_ns,
            ctime_ns=info.st_ctime_ns,
            mode=info.st_mode,
        )


class _InstalledStamp(_StrictModel):
    tag: Annotated[str, Field(pattern=r"^b[0-9]{1,12}$")]
    tree_stamp: _DIGEST


class _InstallManifest(_StrictModel):
    version: Literal[1]
    ref: RuntimeRef
    release: dict[str, object]


class _Registration(_StrictModel):
    ref: RuntimeRef
    locator: str | None = Field(default=None, repr=False)
    resolved: str | None = Field(default=None, repr=False)
    stamp: _FileStamp | None = Field(default=None, repr=False)
    installed: _InstalledStamp | None = None
    build: _BUILD | None = None
    flags: list[_FLAG] | None = Field(default=None, max_length=256)
    flags_complete: bool | None = None
    flash_attention_values: bool | None = None

    @model_validator(mode="after")
    def _one_owner(self) -> _Registration:
        paths = (self.locator, self.resolved, self.stamp)
        if self.installed is None:
            if any(value is None for value in paths):
                raise ValueError("incomplete custom runtime identity")
        elif any(value is not None for value in paths):
            raise ValueError("an installed runtime cannot specify a locator")
        return self

    @field_validator("locator", "resolved")
    @classmethod
    def _absolute_locator(cls, value: str | None) -> str | None:
        if value is None:
            return None
        if (
            not Path(value).is_absolute()
            or "\0" in value
            or len(os.fsencode(value)) > _MAX_LOCATOR
        ):
            raise ValueError("invalid private executable locator")
        return value


class _RemovalTombstone(_StrictModel):
    """Namespace and immutable member identities recorded before cleanup."""

    ref: RuntimeRef
    device: int
    parent_inode: int
    directory_inode: int
    members: dict[_LEAF, _FileStamp] = Field(min_length=1, max_length=2048)


_QualificationPair = Annotated[
    list[RuntimeQualificationReceipt], Field(min_length=1, max_length=2)
]


class _Registry(_StrictModel):
    version: Literal[2] = _REGISTRY_VERSION
    revision: _REVISION = 0
    records: list[_Registration] = Field(default_factory=list, max_length=_MAX_RECORDS)
    selected: RuntimeRef | None = None
    qualification_contexts: dict[_DIGEST, _QualificationPair] = Field(
        default_factory=dict, max_length=_MAX_QUALIFICATION_CONTEXTS
    )
    tombstones: dict[str, _RemovalTombstone] = Field(
        default_factory=dict, max_length=_MAX_TOMBSTONES
    )

    @model_validator(mode="after")
    def _references_exist(self) -> _Registry:
        refs = {record.ref for record in self.records}
        ids = {ref.runtime_id for ref in refs}
        if len(ids) != len(self.records):
            raise ValueError("duplicate runtime ID")
        if self.selected is not None and self.selected not in refs:
            raise ValueError("invalid runtime selection")
        for key, receipts in self.qualification_contexts.items():
            if len({item.ref for item in receipts}) != len(receipts) or any(
                item.context.key != key or item.ref not in refs for item in receipts
            ):
                raise ValueError("invalid runtime qualification history")
        if any(
            key != item.ref.runtime_id or key in ids
            for key, item in self.tombstones.items()
        ):
            raise ValueError("invalid runtime deletion tombstone")
        return self


class _Revision(_StrictModel):
    revision: _REVISION


class _RuntimePin(_StrictModel):
    version: Literal[1] = 1
    ref: RuntimeRef
    process: ProcessPin
    server_launch: bool = False
    purpose: Literal["serving", "comparison"] = "serving"
    artifacts: list[list[Annotated[str, Field(min_length=1, max_length=256)]]] = Field(
        default_factory=list, max_length=32
    )

    @field_validator("artifacts")
    @classmethod
    def _exact_artifact_refs(cls, refs: list[list[str]]) -> list[list[str]]:
        if any(len(ref) != 3 for ref in refs):
            raise ValueError("invalid persisted artifact identity")
        return refs


def _read_json(path: Path, limit: int) -> object:
    try:
        info = path.lstat()
        if not stat.S_ISREG(info.st_mode) or stat.S_IMODE(info.st_mode) != 0o600:
            raise _DocumentError("Private runtime storage is unavailable.")
        with open_private_binary(path) as opened:
            held = os.fstat(opened.stream.fileno())
            if not opened.result.verified_private or (held.st_dev, held.st_ino) != (
                info.st_dev,
                info.st_ino,
            ):
                raise _DocumentError("Private runtime storage is unavailable.")
            payload = opened.stream.read(limit + 1)
        if len(payload) > limit:
            raise ValueError("document is oversized")
        return strict_json_loads(payload.decode("utf-8"))
    except FileNotFoundError:
        raise
    except (OSError, ValueError):
        raise _DocumentError(
            "Runtime storage is damaged. Recover or use a manual executable."
        ) from None


def _read_model(path: Path, model: type[_StrictModel], limit: int = _MAX_DOCUMENT):
    value = _read_json(path, limit)
    if isinstance(value, dict) and model in {_Registry, _RuntimePin}:
        version = value.get("version")
        if model is _Registry and type(version) is int:
            if version > _REGISTRY_VERSION:
                raise RuntimeRegistryError(
                    "Runtime storage belongs to a newer Chatbook version."
                )
            if (
                version == 1
                and set(value) == set(model.model_fields) - {"tombstones"}
                and value["qualification_contexts"] == {}
            ):
                value = value | {"version": _REGISTRY_VERSION, "tombstones": {}}
        if model is _RuntimePin:
            # Existing markers still protect the exact process from removal.
            # Records predating server-launch evidence never authorize receipts.
            value = {"server_launch": False, "purpose": "serving"} | value
        if type(version) is not int or set(value) != set(model.model_fields):
            raise _DocumentError(
                "Runtime storage is damaged. Recover or use a manual executable."
            )
    try:
        return model.model_validate(value)
    except ValidationError:
        raise _DocumentError(
            "Runtime storage is damaged. Recover or use a manual executable."
        ) from None


def _write_model(
    path: Path,
    value: _StrictModel,
    limit: int = _MAX_DOCUMENT,
    *,
    expected: PrivateFileWritePrecondition | None = None,
    publication_scope: Callable[[], ContextManager[None]] | None = None,
) -> None:
    payload = value.model_dump_json().encode("utf-8")
    if len(payload) > limit:
        raise RuntimeRegistryError("The runtime storage limit has been reached.")
    result = atomic_private_write_bytes(
        path, payload, target_precondition=expected, publication_scope=publication_scope
    )
    if not result.verified_private:
        raise RuntimeRegistryError("Private runtime storage is unavailable.")


def _private_directory(path: Path, *, create: bool = False) -> tuple[int, int]:
    try:
        info = path.lstat()
    except FileNotFoundError:
        if not create:
            raise
        result = secure_private_directory(path, create=True, application_owned=True)
        if not result.verified_private:
            raise RuntimeRegistryError(
                "Private runtime storage is unavailable."
            ) from None
        with pinned_directory(path.parent) as parent:
            os.fsync(parent)
        info = path.lstat()
    if (
        not stat.S_ISDIR(info.st_mode)
        or info.st_uid != os.geteuid()
        or stat.S_IMODE(info.st_mode) != 0o700
    ):
        raise RuntimeRegistryError("Private runtime storage is unavailable.")
    with pinned_directory(path) as directory:
        opened = os.fstat(directory)
        if (opened.st_dev, opened.st_ino) != (info.st_dev, info.st_ino):
            raise RuntimeRegistryError("Private runtime storage changed.")
    return info.st_dev, info.st_ino


def _checked_path(locator: Path) -> tuple[Path, _FileStamp]:
    resolved = locator.resolve(strict=True)
    stamp = _FileStamp.observed(resolved.lstat())
    if (
        not stat.S_ISREG(stamp.mode)
        or not os.access(resolved, os.X_OK)
        or stamp.size > _MAX_BINARY
    ):
        raise RuntimeRegistryError(
            "Select an executable regular file within the size limit."
        )
    return resolved, stamp


def _observe(locator: Path) -> tuple[Path, _FileStamp, str]:
    try:
        resolved, stamp = _checked_path(locator)
        digest = hashlib.sha256()
        flags = os.O_RDONLY | os.O_NONBLOCK | os.O_NOFOLLOW
        with os.fdopen(os.open(resolved, flags), "rb") as stream:
            if _FileStamp.observed(os.fstat(stream.fileno())) != stamp:
                raise RuntimeRegistryError(
                    "The executable changed while it was checked."
                )
            remaining = stamp.size
            while remaining:
                chunk = stream.read(min(1024 * 1024, remaining))
                if not chunk:
                    raise RuntimeRegistryError(
                        "The executable changed while it was checked."
                    )
                remaining -= len(chunk)
                digest.update(chunk)
            if _FileStamp.observed(os.fstat(stream.fileno())) != stamp:
                raise RuntimeRegistryError(
                    "The executable changed while it was checked."
                )
        if _checked_path(locator) != (resolved, stamp):
            raise RuntimeRegistryError("The executable changed while it was checked.")
    except (OSError, ValueError, RuntimeError) as exc:
        if isinstance(exc, RuntimeRegistryError):
            raise
        raise RuntimeRegistryError("The executable is unavailable.") from None
    return resolved, stamp, digest.hexdigest()


def _read_install_manifest(bundle: Path) -> _InstallManifest:
    """Read the immutable manifest without changing its read-only permissions."""
    with pinned_directory(bundle) as parent:
        flags = os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK
        with os.fdopen(os.open(INSTALL_MANIFEST, flags, dir_fd=parent), "rb") as file:
            before = os.fstat(file.fileno())
            if (
                not stat.S_ISREG(before.st_mode)
                or stat.S_IMODE(before.st_mode) != 0o400
                or before.st_uid != os.geteuid()
                or before.st_nlink != 1
                or before.st_size > _MAX_INSTALL_MANIFEST
            ):
                raise ValueError("invalid install manifest")
            data = file.read(_MAX_INSTALL_MANIFEST + 1)
            after = os.stat(INSTALL_MANIFEST, dir_fd=parent, follow_symlinks=False)
            if len(data) != before.st_size or _FileStamp.observed(
                before
            ) != _FileStamp.observed(after):
                raise ValueError("changed install manifest")
    return _InstallManifest.model_validate(strict_json_loads(data.decode("utf-8")))


def _read_managed_release(directory: Path, ref: RuntimeRef) -> ReleasePin:
    from .llamacpp_runtime_bundle import ReleasePin

    manifest = _read_install_manifest(directory)
    pin = ReleasePin.model_validate(manifest.release)
    if manifest.ref != ref or pin.fingerprint != ref.fingerprint:
        raise ValueError("install manifest identity changed")
    return pin


def _current_install(record: _Registration, root: Path, *, hash_contents: bool) -> Path:
    from .llamacpp_runtime_bundle import validate_bundle

    expected = record.installed
    assert expected is not None
    directory = root / INSTALLS_DIRECTORY / record.ref.runtime_id
    try:
        pin = _read_managed_release(directory, record.ref)
        executable, stamp = validate_bundle(pin, directory, hash_contents=hash_contents)
        if pin.tag != expected.tag or stamp != expected.tree_stamp:
            raise ValueError("install stamps changed")
    except (OSError, ValueError):
        raise RuntimeRegistryError(
            "The installed runtime changed or is unavailable. Install the release again."
        ) from None
    if hash_contents and not pin.host_supported():
        raise RuntimeRegistryError(
            "The installed runtime is unavailable on this system."
        )
    return executable


def _assert_current(record: _Registration, root: Path, *, hash_contents: bool) -> Path:
    if record.installed is not None:
        return _current_install(record, root, hash_contents=hash_contents)
    assert record.locator is not None
    try:
        locator = Path(record.locator)
        resolved, stamp, digest = (
            _observe(locator)
            if hash_contents
            else (*_checked_path(locator), record.ref.fingerprint)
        )
    except (OSError, ValueError, RuntimeError):
        raise RuntimeRegistryError(
            "The registered executable is unavailable. Register it again after recovery."
        ) from None
    if (
        str(resolved) != record.resolved
        or stamp != record.stamp
        or digest != record.ref.fingerprint
    ):
        raise RuntimeRegistryError(
            "The registered executable changed. Register the new generation."
        )
    return resolved


def _qualification_child_live(root: Path, receipt: RuntimeQualificationReceipt) -> bool:
    claims = root / "claims"
    try:
        _private_directory(claims)
        pin = _read_model(
            claims / f"{receipt.claim_id}.json", _RuntimePin, _MAX_CLAIM_BYTES
        )
        marker = pin.process
        if (
            not pin.server_launch
            or pin.purpose != "serving"
            or pin.ref != receipt.ref
            or marker.claim_id != receipt.claim_id
            or marker.owner_pid != os.getpid()
            or marker.child_pid is None
            or marker.child_birth is None
        ):
            return False
        process = psutil.Process(marker.child_pid)
        return (
            marker.owner_birth == psutil.Process(marker.owner_pid).create_time()
            and marker.child_birth == process.create_time()
            and process.is_running()
            and process.status() != psutil.STATUS_ZOMBIE
        )
    except (FileNotFoundError, psutil.Error, OSError):
        return False


def _check_qualified_build(
    root: Path, record: _Registration, receipt: RuntimeQualificationReceipt
) -> None:
    tag, _, commit = receipt.build.partition(" (")
    commit = commit.removesuffix(")")
    if record.installed is not None:
        directory = root / INSTALLS_DIRECTORY / record.ref.runtime_id
        try:
            pin = _read_managed_release(directory, record.ref)
        except (OSError, ValueError):
            raise RuntimeRegistryError(
                "The installed runtime changed during qualification."
            ) from None
        matches = tag == pin.tag and bool(commit) and pin.commit.startswith(commit)
    elif record.build is not None:
        checked_tag, _, checked_commit = record.build.partition(" (")
        checked_commit = checked_commit.removesuffix(")")
        matches = tag == checked_tag and (
            not checked_commit
            or bool(commit)
            and (checked_commit.startswith(commit) or commit.startswith(checked_commit))
        )
    else:
        matches = True
    if not matches:
        raise RuntimeRegistryError(
            "The running build differs from the registered runtime."
        )


class RuntimeRepository:
    """Strict, revisioned local registry and interprocess launch claims."""

    def __init__(self, root: Path | None = None) -> None:
        self._root = lexical_path(root) if root is not None else None

    @property
    def root(self) -> Path:
        if self._root is not None:
            return self._root
        from tldw_chatbook.config import get_user_data_dir

        return get_user_data_dir() / RUNTIME_DIRECTORY

    @contextmanager
    def _lock(self, *, create: bool) -> Iterator[Path | None]:
        if os.name != "posix":
            raise RuntimeRegistryError(
                "Private runtime storage is unavailable on this platform."
            )
        try:
            root = self.root
            # Refuse a substituted device store even when the shared primitive
            # could follow a trusted system link higher in the path.
            if not create and not os.path.lexists(root):
                yield None
                return
            identity = _private_directory(root, create=create)
            with open_private_lock_stream(root / "registry.lock") as lock:
                portalocker.lock(lock, portalocker.LOCK_EX | portalocker.LOCK_NB)
                if _private_directory(root) != identity:
                    raise RuntimeRegistryError("Private runtime storage changed.")
                held, named = os.fstat(lock.fileno()), (root / "registry.lock").lstat()
                if (held.st_dev, held.st_ino) != (named.st_dev, named.st_ino):
                    raise RuntimeRegistryError("Private runtime storage changed.")
                yield root
        except portalocker.exceptions.LockException:
            raise RuntimeRegistryError(
                "Runtime storage is busy. Reload and try again."
            ) from None
        except (OSError, RecoveryRequired):
            raise RuntimeRegistryError(
                "Private runtime storage is unavailable. Reload or use a manual executable."
            ) from None

    @staticmethod
    def _read_registry(root: Path) -> _Registry:
        primary = root / "registry.json"
        try:
            document = _read_model(primary, _Registry)
        except FileNotFoundError:
            if any(item.name != "registry.lock" for item in root.iterdir()):
                raise _DocumentError(
                    "Runtime storage is missing. Recover or use a manual executable."
                ) from None
            return _Registry()
        if document.revision == 0:
            raise _DocumentError(
                "Runtime storage is damaged. Recover or use a manual executable."
            )
        RuntimeRepository._watermark(root, document)
        return document

    @staticmethod
    def _watermark(root: Path, current: _Registry) -> int:
        try:
            highest = _read_model(root / "revision.json", _Revision).revision
        except FileNotFoundError:
            if current.revision == 0:
                return 0
            raise _DocumentError("Runtime revision information is missing.") from None
        if highest < current.revision or highest >= 2**63 - 1:
            raise _DocumentError("Runtime revision information is invalid.")
        return highest

    @classmethod
    def _commit(
        cls,
        root: Path,
        current: _Registry,
        *,
        recovering: bool = False,
        publication_scope: Callable[[], ContextManager[None]] | None = None,
        **changes,
    ) -> _Registry:
        revision = cls._watermark(root, current) + 1
        payload = current.model_dump() | changes | {"revision": revision}
        try:
            updated = _Registry.model_validate(payload)
        except ValidationError:
            raise RuntimeRegistryError(
                "The runtime registry limit or selection is invalid."
            ) from None
        if len(updated.model_dump_json().encode("utf-8")) > _MAX_DOCUMENT:
            raise RuntimeRegistryError("The runtime storage limit has been reached.")
        if not recovering:
            _write_model(root / "previous.json", current)
        _write_model(root / "revision.json", _Revision(revision=revision))
        _write_model(
            root / "registry.json", updated, publication_scope=publication_scope
        )
        return updated

    @staticmethod
    def _find(document: _Registry, ref: RuntimeRef) -> _Registration:
        for record in document.records:
            if record.ref == ref:
                return record
        raise RuntimeRegistryError(
            "The registered runtime is no longer available. Reload the list."
        )

    @staticmethod
    def _at_revision(root: Path, expected: int) -> _Registry:
        document = RuntimeRepository._read_registry(root)
        if type(expected) is not int or document.revision != expected:
            raise RuntimeRegistryError(
                "Runtime storage changed. Reload the list and try again."
            )
        return document

    @staticmethod
    def _catalog(document: _Registry, root: Path) -> RuntimeCatalog:
        rows = []
        for record in document.records:
            try:
                if record.installed is None:
                    assert record.locator is not None
                    resolved, stamp = _checked_path(Path(record.locator))
                    current = (str(resolved), stamp) == (record.resolved, record.stamp)
                else:
                    _current_install(record, root, hash_contents=False)
                    current = True
                status = (
                    ("executable" if record.build is not None else "registered")
                    if current
                    else "changed"
                )
            except RuntimeRegistryError:
                status = "changed" if record.installed is not None else "unavailable"
            except (OSError, ValueError, RuntimeError):
                status = "unavailable"
            current = status in {"registered", "executable"}
            # Old registrations can carry flags from the pre-capability parser.
            flags_verified = (
                current
                and record.flags_complete is not None
                and record.flags is not None
            )
            rows.append(
                RuntimeView(
                    record.ref,
                    status,
                    record.build if current else None,
                    tuple(record.flags or ()) if flags_verified else None,
                    flags_verified and record.flags_complete is True,
                    record.flash_attention_values if flags_verified else None,
                    record.installed.tag if record.installed is not None else None,
                )
            )
        return RuntimeCatalog(
            document.revision,
            tuple(rows),
            document.selected,
            tuple(
                RuntimeQualificationHistory(receipts[0].context, tuple(receipts))
                for receipts in document.qualification_contexts.values()
            ),
            len(document.tombstones),
        )

    def load(self) -> RuntimeCatalog:
        """Project one committed revision without exposing private locators."""
        with self._lock(create=False) as root:
            document = self._read_registry(root) if root is not None else _Registry()
        return self._catalog(document, root) if root is not None else RuntimeCatalog()

    def observe(self) -> RuntimeCatalog:
        """Refresh read-only UI evidence without contending for a launch lock."""
        try:
            root = self.root
            if not os.path.lexists(root):
                return RuntimeCatalog()
            identity = _private_directory(root)
            document = self._read_registry(root)
            if _private_directory(root) != identity:
                raise RuntimeRegistryError("Private runtime storage changed.")
            return self._catalog(document, root)
        except (OSError, RecoveryRequired):
            raise RuntimeRegistryError(
                "Private runtime storage is unavailable. Reload or use a manual executable."
            ) from None

    def refuse_owned_path(self, path: Path) -> None:
        """Require managed-store membership to pass through registry authority."""
        try:
            root = self.root
            if not os.path.lexists(root):
                return
            resolved = path.expanduser().resolve()
            # APFS can retain an alias's capitalization even after resolve().
            root_stat = root.stat()
            if (
                resolved.is_relative_to(root.resolve())
                or lexical_path(path).is_relative_to(lexical_path(root))
                or any(
                    os.path.samestat(parent.stat(), root_stat)
                    for parent in resolved.parents
                    if parent.exists()
                )
            ):
                raise RuntimeRegistryError(
                    "Select an owned runtime through the runtime registry."
                )
        except RuntimeRegistryError:
            raise
        except (OSError, ValueError, RuntimeError):
            # The manual launcher retains its ordinary file validation.
            return

    def register_custom(self, path: Path, *, expected_revision: int) -> RuntimeRef:
        """Remember exactly the observed user-chosen executable without running it."""
        try:
            locator = validate_path_simple(
                str(path.expanduser()),
                probe_existing=False,
                reject_shell_metacharacters=False,
            ).absolute()
        except (ValueError, OSError):
            raise RuntimeRegistryError("Select a valid executable path.") from None
        self.refuse_owned_path(locator)
        resolved, stamp, digest = _observe(locator)
        ref = RuntimeRef(runtime_id=str(uuid4()), fingerprint=digest)
        try:
            record = _Registration(
                ref=ref, locator=str(locator), resolved=str(resolved), stamp=stamp
            )
        except ValidationError:
            raise RuntimeRegistryError(
                "The executable locator exceeds the registry limits."
            ) from None
        with self._lock(create=True) as root:
            current = self._at_revision(root, expected_revision)
            _assert_current(record, root, hash_contents=False)
            self._commit(
                root,
                current,
                records=[
                    *(entry.model_dump() for entry in current.records),
                    record.model_dump(),
                ],
            )
        return ref

    def _initialize_install_store(self) -> Path:
        # Establish the empty registry before introducing staging or installer
        # entries. A missing registry in an initialized store still fails closed.
        with self._lock(create=True) as root:
            assert root is not None
            current = self._read_registry(root)
            if current.revision == 0:
                self._commit(root, current)
            return root

    @staticmethod
    def _publish_install(bundle: Path, target: Path) -> None:
        with (
            pinned_directory(bundle.parent) as source,
            pinned_directory(target.parent) as dest,
            pinned_directory(bundle) as directory,
        ):
            # Darwin needs write permission on a directory when changing its
            # parent. The owned parent and registry lock fence the rename.
            os.fchmod(directory, 0o700)
            try:
                rename_noreplace(source, bundle.name, dest, target.name)
            finally:
                os.fchmod(directory, 0o500)
            flush_directory(directory)
            flush_directory(dest)
            flush_directory(source)

    def _commit_install(
        self, ref: RuntimeRef, bundle: Path, pin: ReleasePin, cancel: Event
    ) -> RuntimeRef | None:
        """Publish and record a verified staging bundle in one registry transaction."""
        from .llamacpp_runtime_bundle import validate_bundle

        if cancel.is_set():
            return None
        if _read_managed_release(bundle, ref) != pin:
            raise RuntimeRegistryError("The staged install manifest changed.")
        _, staged_stamp = validate_bundle(pin, bundle, hash_contents=True)
        with self._lock(create=False) as root:
            if root is None or root != bundle.parent.parent.parent:
                raise RuntimeRegistryError("The runtime store is unavailable.")
            if (
                bundle.parent.name != ref.runtime_id
                or bundle.parent.parent.name != "staging"
            ):
                raise RuntimeRegistryError(
                    "The install is outside its staging operation."
                )
            current = self._read_registry(root)
            if len(current.records) >= _MAX_RECORDS:
                raise RuntimeRegistryError("The runtime registry is full.")
            if ref.runtime_id in current.tombstones or any(
                row.ref.runtime_id == ref.runtime_id for row in current.records
            ):
                raise RuntimeRegistryError("The install identity is already in use.")
            if validate_bundle(pin, bundle, hash_contents=False)[1] != staged_stamp:
                raise RuntimeRegistryError("The verified staging bundle changed.")
            if cancel.is_set():
                return None
            target = root / INSTALLS_DIRECTORY / ref.runtime_id
            self._publish_install(bundle, target)
            if cancel.is_set():
                return None
            _, published_stamp = validate_bundle(pin, target, hash_contents=False)
            if published_stamp != staged_stamp:
                raise RuntimeRegistryError("The verified staging bundle changed.")
            entry = _Registration(
                ref=ref,
                installed=_InstalledStamp(tag=pin.tag, tree_stamp=published_stamp),
            )
            if cancel.is_set():
                return None
            self._commit(
                root,
                current,
                records=[
                    *(row.model_dump() for row in current.records),
                    entry.model_dump(),
                ],
            )
        return ref

    def _intact_install(self, fingerprint: str) -> RuntimeRef | None:
        """Check for an intact exact pin without consuming a process claim."""
        with self._lock(create=False) as root:
            if root is None:
                return None
            document = self._read_registry(root)
        for row in document.records:
            if row.installed is None or row.ref.fingerprint != fingerprint:
                continue
            try:
                _current_install(row, root, hash_contents=True)
            except RuntimeRegistryError:
                continue
            with self._lock(create=False) as current_root:
                if current_root != root or row not in self._read_registry(root).records:
                    raise RuntimeRegistryError(
                        "The installed runtime record changed. Retry the install."
                    )
                _current_install(row, root, hash_contents=False)
            return row.ref
        return None

    def select_next(
        self,
        ref: RuntimeRef | None,
        *,
        expected_revision: int,
        publication_scope: Callable[[], ContextManager[None]] | None = None,
    ) -> RuntimeCatalog:
        """Choose a registered generation or return the next launch to manual input."""
        with self._lock(create=True) as root:
            current = self._at_revision(root, expected_revision)
            if ref is not None:
                _assert_current(self._find(current, ref), root, hash_contents=False)
            updated = self._commit(
                root, current, selected=ref, publication_scope=publication_scope
            )
        return self._catalog(updated, root)

    def record_qualified(
        self,
        receipt: RuntimeQualificationReceipt,
        *,
        expected_revision: int,
        is_current: Callable[[], bool] | None = None,
        publication_scope: Callable[[], ContextManager[None]] | None = None,
    ) -> RuntimeCatalog:
        """Record fresh owned inference while retaining the previous distinct build."""
        with self._lock(create=False) as root:
            if root is None:
                raise RuntimeRegistryError("There is no runtime to qualify.")
            document = self._at_revision(root, expected_revision)
            record = self._find(document, receipt.ref)
            identity = _private_directory(root)
        _assert_current(record, root, hash_contents=True)

        with self._lock(create=False) as current_root:
            if current_root != root or _private_directory(root) != identity:
                raise RuntimeRegistryError("The runtime storage changed.")
            current = self._at_revision(root, expected_revision)
            _assert_current(record, root, hash_contents=False)
            _check_qualified_build(root, record, receipt)

            def admit_receipt() -> None:
                if not _qualification_child_live(root, receipt):
                    raise RuntimeRegistryError(
                        "The exact runtime process is no longer live."
                    )
                if is_current is not None and not is_current():
                    raise RuntimeRegistryError(
                        "The verified server changed during qualification."
                    )

            @contextmanager
            def publish_receipt() -> Iterator[None]:
                # Process evidence can require filesystem and OS calls. Check
                # before holding the app's short publication scope.
                admit_receipt()
                with publication_scope() if publication_scope else nullcontext():
                    yield

            admit_receipt()
            key = receipt.context.key
            contexts = current.qualification_contexts
            if key not in contexts and len(contexts) >= _MAX_QUALIFICATION_CONTEXTS:
                raise RuntimeRegistryError(
                    "Qualification history is full. Forget a context before qualifying another."
                )
            earlier = (
                item for item in contexts.get(key, []) if item.ref != receipt.ref
            )
            distinct = next(earlier, None)
            retained = [receipt] if distinct is None else [receipt, distinct]
            updated = self._commit(
                root,
                current,
                qualification_contexts=contexts | {key: retained},
                publication_scope=publish_receipt,
            )
        return self._catalog(updated, root)

    def rollback(
        self, context: QualificationContext, *, expected_revision: int
    ) -> RuntimeCatalog:
        """Select the newest usable qualified generation for one exact context."""
        with self._lock(create=False) as root:
            if root is None:
                raise RuntimeRegistryError("There is no qualified runtime history.")
            document = self._at_revision(root, expected_revision)
            identity = _private_directory(root)
            candidates = tuple(
                self._find(document, receipt.ref)
                for receipt in document.qualification_contexts.get(context.key, [])
                if receipt.ref != document.selected
            )
        if not candidates:
            raise RuntimeRegistryError(
                "There is no other qualified runtime for this model and configuration."
            )
        for record in candidates:
            try:
                _assert_current(record, root, hash_contents=True)
            except RuntimeRegistryError:
                continue
            with self._lock(create=False) as current_root:
                if current_root != root or _private_directory(root) != identity:
                    raise RuntimeRegistryError("The runtime storage changed.")
                current = self._at_revision(root, expected_revision)
                try:
                    _assert_current(record, root, hash_contents=False)
                except RuntimeRegistryError:
                    continue
                updated = self._commit(root, current, selected=record.ref)
            return self._catalog(updated, root)
        raise RuntimeRegistryError(
            "The retained qualified runtimes are unavailable. Select an available runtime."
        )

    def forget_history(
        self, context: QualificationContext, *, expected_revision: int
    ) -> RuntimeCatalog:
        """Drop both retained inference receipts for the named model and settings."""
        with self._lock(create=False) as root:
            if root is None:
                raise RuntimeRegistryError("There is no qualified runtime history.")
            current = self._at_revision(root, expected_revision)
            contexts = current.qualification_contexts.copy()
            if contexts.pop(context.key, None) is None:
                raise RuntimeRegistryError("This qualification history is unavailable.")
            updated = self._commit(root, current, qualification_contexts=contexts)
        return self._catalog(updated, root)

    @staticmethod
    def _check_removable(current: _Registry, ref: RuntimeRef, *, mode: str) -> None:
        if current.selected == ref:
            raise RuntimeRegistryError(
                f"Choose a different runtime before {mode} this one."
            )
        if any(
            receipt.ref == ref
            for receipts in current.qualification_contexts.values()
            for receipt in receipts
        ):
            raise RuntimeRegistryError(
                "This runtime is retained for rollback. Forget its qualification history first."
            )

    def remove_owned(
        self, ref: RuntimeRef, *, expected_revision: int
    ) -> RuntimeCatalog:
        """Tombstone an unused managed generation before removing its owned files."""
        from .llamacpp_runtime_removal import capture_removal

        with self._lock(create=False) as root:
            if root is None:
                raise RuntimeRegistryError("The installed runtime is unavailable.")
            current = self._at_revision(root, expected_revision)
            record = self._find(current, ref)
            if record.installed is None:
                raise RuntimeRegistryError(
                    "Unregister an external executable to remove its registration."
                )
            pins = self._pins(root)
            if any(pin.ref.runtime_id == ref.runtime_id for pin in pins):
                raise RuntimeRegistryError("This runtime is still in use.")
            self._check_removable(current, ref, mode="removing")
            if len(current.tombstones) >= _MAX_TOMBSTONES:
                raise RuntimeRegistryError("Retry pending runtime removal first.")
            tombstone = capture_removal(root, record)
            updated = self._commit(
                root,
                current,
                records=[row.model_dump() for row in current.records if row.ref != ref],
                tombstones=current.tombstones | {ref.runtime_id: tombstone},
            )
            updated = self._reconcile_removals_locked(
                root, updated, {pin.ref.runtime_id for pin in pins}
            )
        return self._catalog(updated, root)

    def reconcile_removals(self) -> RuntimeCatalog:
        """Resume admitted removals and report retained cleanup without creating a store."""
        with self._lock(create=False) as root:
            if root is None:
                return RuntimeCatalog()
            current = self._read_registry(root)
            if current.tombstones:
                pinned = {pin.ref.runtime_id for pin in self._pins(root)}
                current = self._reconcile_removals_locked(root, current, pinned)
        return self._catalog(current, root)

    def _reconcile_removals_locked(
        self, root: Path, current: _Registry, pinned: set[str]
    ) -> _Registry:
        from .llamacpp_runtime_removal import reclaim_removal

        eligible = current.tombstones.keys() - pinned
        if not eligible:
            return current
        # Once the first member is unlinked, neither registry revision may
        # restore launch authority for that generation.
        _write_model(root / "previous.json", current)
        remaining = current.tombstones.copy()
        for runtime_id in sorted(eligible):
            if reclaim_removal(root, remaining[runtime_id]):
                del remaining[runtime_id]
        if remaining == current.tombstones:
            return current
        return self._commit(root, current, tombstones=remaining)

    def _pins(self, root: Path) -> list[_RuntimePin]:
        directory = root / "claims"
        if not os.path.lexists(directory):
            return []
        _private_directory(directory)
        pins = []
        for count, path in enumerate(directory.iterdir(), 1):
            # Crash leftovers from atomic writes are inert. Their names are
            # generated by the shared atomic private-file writer.
            if count > 2 * _MAX_CLAIMS:
                raise RuntimeRegistryError(
                    "The runtime process claim limit has been reached."
                )
            if _CLAIM_TEMP.fullmatch(path.name):
                continue
            try:
                pin = _read_model(path, _RuntimePin, _MAX_CLAIM_BYTES)
            except FileNotFoundError:
                # The exact owner can retire a proved-dead claim concurrently.
                continue
            if path.name != f"{pin.process.claim_id}.json":
                raise RuntimeRegistryError("Runtime process claims are damaged.")
            if pin.process.can_retire():
                unlink_private_file(path)
            else:
                pins.append(pin)
        return pins

    def has_retained_server(self, *, include_serving: bool) -> bool:
        """Check bounded process pins after acquiring the profile launch lock."""
        with self._lock(create=False) as root:
            if root is None:
                return False
            return any(
                pin.purpose == "comparison"
                or (include_serving and (pin.server_launch or bool(pin.artifacts)))
                for pin in self._pins(root)
            )

    def recover(self) -> RuntimeCatalog:
        """Restore the previous validated revision after an explicit request."""
        with self._lock(create=False) as root:
            if root is None:
                raise RuntimeRegistryError("There is no registry revision to recover.")
            try:
                self._read_registry(root)
            except _DocumentError:
                pass
            else:
                raise RuntimeRegistryError("The current runtime registry is readable.")
            if self._pins(root):
                raise RuntimeRegistryError(
                    "A runtime may still be in use. Stop it before recovery."
                )
            try:
                previous = _read_model(root / "previous.json", _Registry)
            except FileNotFoundError:
                raise RuntimeRegistryError(
                    "There is no validated registry revision to recover."
                ) from None
            updated = self._commit(root, previous, recovering=True)
            if updated.tombstones:
                updated = self._reconcile_removals_locked(root, updated, set())
        return self._catalog(updated, root)

    def unregister(self, ref: RuntimeRef, *, expected_revision: int) -> RuntimeCatalog:
        """Forget a custom locator once selection and process claims permit it."""
        with self._lock(create=False) as root:
            if root is None:
                raise RuntimeRegistryError("The registered runtime is unavailable.")
            current = self._at_revision(root, expected_revision)
            record = self._find(current, ref)
            if record.installed is not None:
                raise RuntimeRegistryError("Installed runtimes cannot be unregistered.")
            if any(pin.ref == ref for pin in self._pins(root)):
                raise RuntimeRegistryError("This runtime is still in use.")
            self._check_removable(current, ref, mode="unregistering")
            updated = self._commit(
                root,
                current,
                records=[row.model_dump() for row in current.records if row.ref != ref],
            )
        return self._catalog(updated, root)

    def resolve_for_launch(
        self, ref: RuntimeRef, *, require_selected: bool = False
    ) -> RuntimeUse:
        """Pin the exact registration before revalidating its file off the UI thread."""
        marker = ProcessPin.begin()
        with self._lock(create=False) as root:
            if root is None:
                raise RuntimeRegistryError("The registered runtime is unavailable.")
            document = self._read_registry(root)
            if require_selected and document.selected != ref:
                raise RuntimeRegistryError(
                    "The selected runtime changed. Reload the list."
                )
            record = self._find(document, ref)
            if len(self._pins(root)) >= _MAX_CLAIMS:
                raise RuntimeRegistryError(
                    "The runtime process claim limit has been reached."
                )
            claims = root / "claims"
            identity = _private_directory(claims, create=True)
            pin = _RuntimePin(ref=ref, process=marker)
            _write_model(
                claims / f"{marker.claim_id}.json",
                pin,
                _MAX_CLAIM_BYTES,
                expected=PrivateFileWritePrecondition.missing(),
            )
            use = RuntimeUse(RuntimeRepository(root), record, pin, claims, identity)
        try:
            use.revalidate()
        except BaseException:
            try:
                use.close()
            except RuntimeRegistryError:
                # A failed retirement leaves the durable claim conservative.
                pass
            raise
        return use

    def store_probe(
        self,
        use: RuntimeUse,
        build: str | None,
        flags: tuple[str, ...] | None,
        *,
        expected_revision: int,
        flags_complete: bool = False,
        flash_attention_values: bool | None = None,
    ) -> None:
        """Publish typed evidence only for an unchanged registration and revision."""
        use.revalidate()
        with use._repository._lock(create=False) as root:
            if root is None or root != self.root:
                raise RuntimeRegistryError(
                    "The runtime registry changed. Reload the list."
                )
            current = self._at_revision(root, expected_revision)
            record = self._find(current, use.ref)
            _assert_current(record, root, hash_contents=False)
            rows = [
                row.model_dump()
                | {
                    "build": build,
                    "flags": list(flags) if flags is not None else None,
                    "flags_complete": flags is not None and flags_complete,
                    "flash_attention_values": flash_attention_values if flags else None,
                }
                if row.ref == use.ref
                else row.model_dump()
                for row in current.records
            ]
            self._commit(root, current, records=rows)


@dataclass(eq=False)
class RuntimeUse:
    """Private worker handle that owns one exact pre-spawn claim."""

    _repository: RuntimeRepository = field(repr=False)
    _record: _Registration = field(repr=False)
    _pin: _RuntimePin = field(repr=False)
    _directory: Path = field(repr=False)
    _claims_identity: tuple[int, int] = field(repr=False)

    @property
    def ref(self) -> RuntimeRef:
        return self._record.ref

    @property
    def executable(self) -> Path:
        if self._record.installed is None:
            assert self._record.resolved is not None
            return Path(self._record.resolved)
        return _current_install(
            self._record, self._repository.root, hash_contents=False
        )

    @property
    def repository(self) -> RuntimeRepository:
        """The concrete profile registry that holds this exact runtime pin."""
        return self._repository

    @property
    def installed_tag(self) -> str | None:
        """Return the tag of this exact verified installation, if managed."""
        installed = self._record.installed
        return installed.tag if installed is not None else None

    @property
    def checked_build(self) -> str | None:
        """Return the recorded build evidence of this exact generation."""
        return self._record.build

    @property
    def working_directory(self) -> Path | None:
        """Use the reviewed sibling libraries for managed launches only."""
        if self._record.installed is None:
            return None
        return self._repository.root / INSTALLS_DIRECTORY / self.ref.runtime_id

    def launch_environment(self, environment: Mapping[str, str]) -> Mapping[str, str]:
        """Admit known server settings on a minimal managed process environment."""
        if self._record.installed is None:
            return environment
        return managed_launch_environment(environment)

    @property
    def marker(self) -> ProcessPin:
        return self._pin.process

    @property
    def _path(self) -> Path:
        return self._directory / f"{self.marker.claim_id}.json"

    def _verify_directory(self) -> None:
        if _private_directory(self._directory) != self._claims_identity:
            raise RuntimeRegistryError("Runtime process claim storage changed.")

    def revalidate(self, *, hash_contents: bool = True) -> None:
        """Recheck the resolved file and original locator without a registry lock."""
        _assert_current(
            self._record, self._repository.root, hash_contents=hash_contents
        )

    def prepare_spawn(
        self,
        artifact_refs: list[list[str]] | None = None,
        *,
        purpose: Literal["serving", "comparison"] = "serving",
    ) -> None:
        """Write spawn intent again before any subsequent child of this probe."""
        if not self.child_group_gone():
            raise RuntimeRegistryError("The previous executable check is still in use.")
        marker = self.marker.model_copy(update={"child_pid": None, "child_birth": None})
        self._update(
            marker,
            artifact_refs,
            server_launch=artifact_refs is not None,
            purpose=purpose,
        )
        self.revalidate()

    def record_child(self, pid: int) -> ProcessPin:
        """Publish the child birth and return it for model-store-local pins."""
        marker = self.marker.with_child(pid)
        # Hold the observed child ID even when durable publication fails.
        self._pin = self._pin.model_copy(update={"process": marker})
        self._update(marker)
        return marker

    def _update(
        self,
        marker: ProcessPin,
        artifact_refs: list[list[str]] | None = None,
        *,
        server_launch: bool | None = None,
        purpose: Literal["serving", "comparison"] | None = None,
    ) -> None:
        values = self._pin.model_dump() | {"process": marker}
        if server_launch is not None:
            values["server_launch"] = server_launch
        if purpose is not None:
            values["purpose"] = purpose
        if artifact_refs is not None:
            values["artifacts"] = artifact_refs
        try:
            updated = _RuntimePin.model_validate(values)
        except ValidationError:
            raise RuntimeRegistryError(
                "Runtime process claim information exceeds its limits."
            ) from None
        try:
            # The owning worker is the sole writer for this already-published
            # marker. Registry readers see either complete revision of it.
            self._verify_directory()
            observed = self._path.lstat()
            stored = _read_model(self._path, _RuntimePin, _MAX_CLAIM_BYTES)
            if stored.ref != self.ref or stored.process.claim_id != marker.claim_id:
                raise RuntimeRegistryError("The runtime process claim changed.")
            _write_model(
                self._path,
                updated,
                _MAX_CLAIM_BYTES,
                expected=PrivateFileWritePrecondition(
                    (observed.st_dev, observed.st_ino)
                ),
            )
        except (OSError, RecoveryRequired):
            raise RuntimeRegistryError(
                "The runtime process claim could not be written."
            ) from None
        self._pin = updated

    def child_group_gone(self) -> bool:
        pid = self.marker.child_pid
        return pid is None or child_group_absent(pid)

    def close(self) -> None:
        """Retire this exact intent after the caller has proved the child exited."""
        if not self.child_group_gone():
            return
        try:
            self._verify_directory()
            stored = _read_model(self._path, _RuntimePin, _MAX_CLAIM_BYTES)
            if (
                stored.ref != self.ref
                or stored.process.claim_id != self.marker.claim_id
            ):
                raise RuntimeRegistryError("The runtime process claim changed.")
            unlink_private_file(self._path)
        except FileNotFoundError:
            return
        except (OSError, RecoveryRequired):
            raise RuntimeRegistryError(
                "The runtime process claim could not be released."
            ) from None
