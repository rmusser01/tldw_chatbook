"""Reviewed release pins and private llama.cpp bundle extraction (ADR-378)."""

from __future__ import annotations

import errno
import hashlib
import json
import os
import platform
import re
import stat
import tarfile
import zlib
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from functools import lru_cache
from importlib.resources import files
from pathlib import Path
from threading import Event
from typing import Annotated, BinaryIO, Literal, Self

from pydantic import BaseModel, ConfigDict, Field, StringConstraints, model_validator

from tldw_chatbook.Backup_Recovery.native_files import pinned_directory
from tldw_chatbook.Utils.file_durability import flush_file
from tldw_chatbook.Utils.input_validation import strict_json_loads

_MAX_ARCHIVE = 512 * 1024**2
_MAX_EXPANDED = 2 * 1024**3
_MAX_MEMBER = 256 * 1024**2
_MAX_MEMBERS = 2_048
_MAX_PATH = 256
_MAX_RATIO = 100
_MAX_LINK_DEPTH = 8
_MAX_CATALOG = 1024**2
_CHUNK = 256 * 1024
_BLOCK = tarfile.BLOCKSIZE
_TAR_END = bytes(_BLOCK)
_MANIFEST = "manifest.json"

_REPOSITORY = "ggml-org/llama.cpp"
_WEB_BASE = f"https://github.com/{_REPOSITORY}"
_API_BASE = f"https://api.github.com/repos/{_REPOSITORY}"

_Leaf = Annotated[
    str,
    StringConstraints(strict=True, pattern=r"\A[A-Za-z0-9_][A-Za-z0-9._+-]{0,255}\z"),
]
_Tag = Annotated[str, StringConstraints(strict=True, pattern=r"\Ab[0-9]{1,12}\z")]
_Commit = Annotated[str, StringConstraints(strict=True, pattern=r"\A[0-9a-f]{40}\z")]
_SHA256 = Annotated[str, StringConstraints(strict=True, pattern=r"\A[0-9a-f]{64}\z")]
_OSVersion = Annotated[
    str, StringConstraints(strict=True, pattern=r"\A[0-9]{1,3}(\.[0-9]{1,3}){1,2}\z")
]
_SystemPath = Annotated[
    str,
    StringConstraints(
        strict=True,
        max_length=_MAX_PATH,
        pattern=r"\A(?:/usr/lib/|/System/Library/Frameworks/)[A-Za-z0-9./_+-]+\z",
    ),
]


class RuntimeBundleError(ValueError):
    """A reviewed runtime archive or its installed bundle did not pass verification."""


class RuntimeBundleCancelled(RuntimeBundleError):
    """Extraction was cancelled before publication."""


class ReleaseMember(BaseModel):
    """One reviewed archive leaf. A library alias names its immediate archive target."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    path: _Leaf
    size: int = Field(default=0, ge=0, le=_MAX_MEMBER, strict=True)
    sha256: _SHA256 | None = None
    link_target: _Leaf | None = None

    @model_validator(mode="after")
    def _one_kind(self) -> Self:
        if self.link_target is None:
            if self.sha256 is None:
                raise ValueError("A regular member requires a reviewed digest.")
        elif (
            self.sha256 is not None
            or self.size != 0
            or not self.path.endswith(".dylib")
            or not self.link_target.endswith(".dylib")
        ):
            raise ValueError("Only size-free reviewed library aliases are supported.")
        return self


class ReleasePin(BaseModel):
    """An official release asset and the reviewed contents of its installed bundle."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    pin_id: _Leaf
    tag: _Tag
    commit: _Commit
    release_id: int = Field(gt=0, strict=True)
    asset_id: int = Field(gt=0, strict=True)
    asset_name: _Leaf
    archive_size: int = Field(ge=1, le=_MAX_ARCHIVE, strict=True)
    archive_sha256: _SHA256
    archive_root: _Leaf
    executable: _Leaf
    minimum_os: _OSVersion
    members: tuple[ReleaseMember, ...] = Field(
        min_length=2, max_length=_MAX_MEMBERS - 1
    )
    repository: Literal["ggml-org/llama.cpp"] = _REPOSITORY
    operating_system: Literal["darwin"] = "darwin"
    architecture: Literal["arm64"] = "arm64"
    backend: Literal["cpu"] = "cpu"
    archive_format: Literal["tar.gz"] = "tar.gz"
    qualification: Literal["pending"] = "pending"
    license: Literal["MIT"] = "MIT"
    license_paths: tuple[_Leaf, ...] = Field(
        default=("LICENSE",), min_length=1, max_length=16
    )
    system_dependencies: tuple[_SystemPath, ...] = Field(default=(), max_length=64)
    loader_rpath: Literal["@loader_path"] = "@loader_path"

    @model_validator(mode="after")
    def _reviewed_layout(self) -> Self:
        if (
            self.archive_root != f"llama-{self.tag}"
            or self.asset_name != f"llama-{self.tag}-bin-macos-arm64.tar.gz"
            or self.pin_id != f"{self.tag}-macos-arm64-cpu"
        ):
            raise ValueError(
                "The release pin does not match the supported asset layout."
            )

        paths = {_MANIFEST}
        for member in self.members:
            folded = member.path.casefold()
            if (
                folded in paths
                or len(self.archive_root) + 1 + len(member.path) > _MAX_PATH
            ):
                raise ValueError(
                    "The release pin contains a duplicate or oversized name."
                )
            paths.add(folded)

        originals = {
            member.path: member for member in self.members if member.link_target is None
        }
        for path in (self.executable, *self.license_paths):
            if path not in originals or originals[path].size == 0:
                raise ValueError(
                    "The executable and upstream licenses must be regular members."
                )

        limit = min(_MAX_EXPANDED, self.archive_size * _MAX_RATIO)
        if self.expanded_size > limit or self._tar_body_size + 2 * _BLOCK > limit:
            raise ValueError("The release pin exceeds the expansion limit.")
        return self

    def _installed_members(self) -> dict[str, ReleaseMember]:
        """Resolve the reviewed aliases without following filesystem links."""
        members = {member.path: member for member in self.members}
        installed = {}
        for name, member in members.items():
            visited = {name}
            while target := member.link_target:
                if (
                    target in visited
                    or target not in members
                    or len(visited) > _MAX_LINK_DEPTH
                ):
                    raise ValueError(
                        "The release pin contains an invalid library alias chain."
                    )
                visited.add(target)
                member = members[target]
            installed[name] = member
        return installed

    @property
    def _tar_body_size(self) -> int:
        return _BLOCK * (1 + len(self.members)) + sum(
            (member.size + _BLOCK - 1) // _BLOCK * _BLOCK for member in self.members
        )

    @property
    def expanded_size(self) -> int:
        """Return the total private payload size, including every library copy."""
        return sum(member.size for member in self._installed_members().values())

    @property
    def executable_sha256(self) -> str:
        """Return the independently pinned server binary digest."""
        member = self._installed_members()[self.executable]
        assert member.sha256 is not None
        return member.sha256

    @property
    def fingerprint(self) -> str:
        """Return a deterministic identity for the release and immutable payload."""
        digest = hashlib.sha256()
        metadata = self.model_dump(mode="json", exclude={"members"})
        for key in ("license_paths", "system_dependencies"):
            metadata[key].sort()
        digest.update(_frame("llama.cpp managed bundle v1"))
        digest.update(
            _frame(json.dumps(metadata, sort_keys=True, separators=(",", ":")))
        )
        archive_entries = {member.path: member for member in self.members}
        for name, member in sorted(self._installed_members().items()):
            assert member.sha256 is not None
            for value in (
                name,
                "regular",
                str(_installed_mode(self, name)),
                str(member.size),
                member.sha256,
                archive_entries[name].link_target or "",
            ):
                digest.update(_frame(value))
        return digest.hexdigest()

    @property
    def archive_url(self) -> str:
        return f"{_API_BASE}/releases/assets/{self.asset_id}"

    @property
    def release_api_url(self) -> str:
        return f"{_API_BASE}/releases/{self.release_id}"

    @property
    def tag_api_url(self) -> str:
        return f"{_API_BASE}/git/refs/tags/{self.tag}"

    @property
    def release_url(self) -> str:
        return f"{_WEB_BASE}/releases/tag/{self.tag}"

    @property
    def browser_download_url(self) -> str:
        return f"{_WEB_BASE}/releases/download/{self.tag}/{self.asset_name}"

    def host_supported(self) -> bool:
        """Check whether this system can install the candidate for qualification."""
        if platform.system() != "Darwin" or platform.machine() != self.architecture:
            return False
        version = platform.mac_ver()[0]
        if not re.fullmatch(r"[0-9]{1,3}(?:\.[0-9]{1,3}){1,2}", version):
            return False
        return _version_tuple(version) >= _version_tuple(self.minimum_os)


class _ReleaseCatalog(BaseModel):
    model_config = ConfigDict(extra="forbid")

    version: Literal[1]
    pins: tuple[ReleasePin, ...] = Field(min_length=1, max_length=16)

    @model_validator(mode="after")
    def _unique(self) -> Self:
        if len({pin.pin_id for pin in self.pins}) != len(self.pins):
            raise ValueError("The catalog contains duplicate release pins.")
        return self


@lru_cache(maxsize=1)
def load_release_pins() -> tuple[ReleasePin, ...]:
    """Load the packaged versioned list of Chatbook-reviewed release pins."""
    try:
        with (
            files(__package__)
            .joinpath("llamacpp_runtime_releases.json")
            .open("rb") as source
        ):
            payload = source.read(_MAX_CATALOG + 1)
        if len(payload) > _MAX_CATALOG:
            raise ValueError("catalog limit")
        return _ReleaseCatalog.model_validate(
            strict_json_loads(payload.decode("utf-8"))
        ).pins
    except (OSError, ValueError):
        raise RuntimeBundleError(
            "The reviewed llama.cpp release catalog is unavailable."
        ) from None


def _version_tuple(version: str) -> tuple[int, ...]:
    parts = tuple(map(int, version.split(".")))
    return parts + (0,) * (3 - len(parts))


def _frame(value: str) -> bytes:
    data = value.encode("utf-8")
    return len(data).to_bytes(4, "big") + data


def _installed_mode(pin: ReleasePin, name: str) -> int:
    return 0o500 if name == pin.executable else 0o400


def _check_cancel(cancel: Event | None) -> None:
    if cancel is not None and cancel.is_set():
        raise RuntimeBundleCancelled("The runtime installation was cancelled.")


def _stamp(info: os.stat_result) -> tuple[int, ...]:
    return (
        info.st_dev,
        info.st_ino,
        info.st_mode,
        info.st_size,
        info.st_mtime_ns,
        info.st_ctime_ns,
    )


@contextmanager
def _open_reader(parent: int, name: str) -> Iterator[BinaryIO]:
    flags = os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK
    with os.fdopen(os.open(name, flags, dir_fd=parent), "rb") as stream:
        yield stream


class _GzipTarReader:
    """Read one gzip stream with byte budgets for both input and expanded tar."""

    def __init__(self, source: BinaryIO, pin: ReleasePin, cancel: Event) -> None:
        self._source = source
        self._compressed = pin.archive_size
        self._expanded = min(
            _MAX_EXPANDED,
            pin.archive_size * _MAX_RATIO,
            pin._tar_body_size + tarfile.RECORDSIZE,
        )
        self._decoder = zlib.decompressobj(zlib.MAX_WBITS | 16)
        self._cancel = cancel

    def read(self, size: int) -> bytes:
        content = bytearray()
        while len(content) < size and not self._decoder.eof:
            _check_cancel(self._cancel)
            packed = self._decoder.unconsumed_tail
            if not packed and self._compressed:
                packed = self._source.read(min(_CHUNK, self._compressed))
                if not packed:
                    raise RuntimeBundleError(
                        "The compressed runtime archive is incomplete."
                    )
                self._compressed -= len(packed)
            expanded = self._decoder.decompress(
                packed, min(size - len(content), self._expanded + 1)
            )
            if len(expanded) > self._expanded:
                raise RuntimeBundleError(
                    "The runtime archive exceeded its expansion limit."
                )
            self._expanded -= len(expanded)
            content.extend(expanded)
            if self._decoder.eof:
                if self._compressed or self._decoder.unused_data:
                    raise RuntimeBundleError(
                        "The runtime archive contains trailing gzip data."
                    )
            elif not packed and not expanded:
                raise RuntimeBundleError(
                    "The compressed runtime archive is incomplete."
                )
        return bytes(content)


def _tar_header(raw: bytes) -> tarfile.TarInfo:
    if (
        len(raw) != _BLOCK
        or raw[257:265] != tarfile.POSIX_MAGIC
        or raw[156:157] not in (tarfile.REGTYPE, tarfile.DIRTYPE, tarfile.SYMTYPE)
    ):
        raise RuntimeBundleError(
            "The runtime archive contains an unexpected tar header."
        )
    # TarInfo truncates strings at their first NUL. The remainder must be padding.
    for field in (raw[:100], raw[157:257], raw[345:500]):
        if any(field.partition(b"\0")[2]):
            raise RuntimeBundleError(
                "The runtime archive contains an invalid member name."
            )
    info = tarfile.TarInfo.frombuf(raw, "utf-8", "strict")
    if info.mode & ~0o777 or (not info.isfile() and info.size):
        raise RuntimeBundleError("The runtime archive contains an unsafe member.")
    if info.isdir() and (
        raw[345:500].strip(b"\0") or raw[:100].rstrip(b"\0").endswith(b"//")
    ):
        raise RuntimeBundleError(
            "The runtime archive contains an unexpected directory."
        )
    return info


def _digest_bytes(
    source: BinaryIO | _GzipTarReader,
    size: int,
    cancel: Event | None = None,
    destination: BinaryIO | None = None,
) -> str:
    digest = hashlib.sha256()
    while size:
        _check_cancel(cancel)
        part = source.read(min(size, _CHUNK))
        if not part:
            raise RuntimeBundleError("The runtime archive or member is incomplete.")
        size -= len(part)
        digest.update(part)
        if destination is not None:
            destination.write(part)
    return digest.hexdigest()


def _write_member(
    source: BinaryIO | _GzipTarReader,
    root: int,
    name: str,
    member: ReleaseMember,
    mode: int,
    cancel: Event,
) -> None:
    _check_cancel(cancel)
    flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW
    with os.fdopen(os.open(name, flags, 0o600, dir_fd=root), "wb") as output:
        if _digest_bytes(source, member.size, cancel, output) != member.sha256:
            raise RuntimeBundleError(
                "A runtime payload member failed its SHA-256 check."
            )
        output.flush()
        os.fchmod(output.fileno(), mode)
        flush_file(output.fileno())


def _populate_bundle(
    pin: ReleasePin, source: BinaryIO, root: int, cancel: Event
) -> None:
    tar = _GzipTarReader(source, pin, cancel)
    prefix = pin.archive_root + "/"
    first = _tar_header(tar.read(_BLOCK))
    if not first.isdir() or first.name != pin.archive_root or first.linkname:
        raise RuntimeBundleError("The runtime archive root is unexpected.")

    remaining = {prefix + member.path: member for member in pin.members}
    for _ in pin.members:
        info = _tar_header(tar.read(_BLOCK))
        member = remaining.pop(info.name, None)
        if member is None:
            raise RuntimeBundleError(
                "The runtime archive layout differs from the reviewed pin."
            )
        if member.link_target is not None:
            if not info.issym() or info.linkname != member.link_target:
                raise RuntimeBundleError(
                    "A runtime library link differs from the reviewed pin."
                )
        else:
            if not info.isfile() or info.linkname or info.size != member.size:
                raise RuntimeBundleError(
                    "A runtime payload member differs from the reviewed pin."
                )
            _write_member(
                tar,
                root,
                member.path,
                member,
                _installed_mode(pin, member.path),
                cancel,
            )
            padding = (-info.size) % _BLOCK
            if tar.read(padding) != bytes(padding):
                raise RuntimeBundleError(
                    "The runtime archive contains invalid member padding."
                )

    if tar.read(_BLOCK) != _TAR_END or tar.read(_BLOCK) != _TAR_END:
        raise RuntimeBundleError(
            "The runtime archive contains extra members or no end marker."
        )
    while trailer := tar.read(_CHUNK):
        if any(trailer):
            raise RuntimeBundleError("The runtime archive contains trailing tar data.")

    originals = pin._installed_members()
    for member in pin.members:
        if member.link_target is not None:
            target = originals[member.path]
            with _open_reader(root, target.path) as library:
                _write_member(library, root, member.path, target, 0o400, cancel)


def extract_verified_bundle(
    pin: ReleasePin,
    archive_file: Path,
    bundle_dir: Path,
    cancel: Event,
    *,
    on_verified: Callable[[], None] | None = None,
) -> None:
    """Verify the exact archive, then create its payload in a new private directory.

    Args:
        pin: The reviewed release and archive layout.
        archive_file: The staged archive within a trusted absolute directory.
        bundle_dir: A fresh absolute path within the installer's private staging.
        cancel: The installer's cancellation signal.
        on_verified: Called after archive integrity is confirmed, before extraction.

    Raises:
        RuntimeBundleError: Integrity, layout, or private-file verification failed.
        RuntimeBundleCancelled: The installer cancelled the operation.

    The caller owns staging cleanup and writes the final manifest before sealing
    the bundle directory. Payload files are individually verified and sealed here.
    """
    try:
        _check_cancel(cancel)
        with pinned_directory(archive_file.parent) as archive_parent:
            with _open_reader(archive_parent, archive_file.name) as archive:
                archive_info = os.fstat(archive.fileno())
                if (
                    not stat.S_ISREG(archive_info.st_mode)
                    or archive_info.st_uid != os.geteuid()
                    or archive_info.st_nlink != 1
                    or archive_info.st_size != pin.archive_size
                ):
                    raise RuntimeBundleError(
                        "The staged runtime archive has an unexpected size or type."
                    )
                if (
                    _digest_bytes(archive, pin.archive_size, cancel)
                    != pin.archive_sha256
                ):
                    raise RuntimeBundleError(
                        "The runtime archive failed its pinned SHA-256 check."
                    )
                if _stamp(os.fstat(archive.fileno())) != _stamp(archive_info):
                    raise RuntimeBundleError(
                        "The staged runtime archive changed during verification."
                    )
                _check_cancel(cancel)
                if on_verified is not None:
                    on_verified()
                archive.seek(0)
                with pinned_directory(bundle_dir.parent) as parent:
                    os.mkdir(bundle_dir.name, mode=0o700, dir_fd=parent)
                    root = os.open(
                        bundle_dir.name,
                        os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW,
                        dir_fd=parent,
                    )
                    try:
                        info = os.fstat(root)
                        if (
                            info.st_uid != os.geteuid()
                            or stat.S_IMODE(info.st_mode) != 0o700
                        ):
                            raise RuntimeBundleError(
                                "The runtime staging directory is not private."
                            )
                        _populate_bundle(pin, archive, root, cancel)
                    finally:
                        os.close(root)
                if _stamp(os.fstat(archive.fileno())) != _stamp(archive_info):
                    raise RuntimeBundleError(
                        "The staged runtime archive changed during verification."
                    )
                _check_cancel(cancel)
    except OSError as exc:
        if exc.errno in (errno.ENOSPC, errno.EDQUOT):
            raise RuntimeBundleError(
                "There is insufficient free space for the runtime bundle."
            ) from None
        raise RuntimeBundleError(
            "The runtime bundle could not be staged privately."
        ) from None
    except (tarfile.HeaderError, UnicodeError, zlib.error):
        raise RuntimeBundleError(
            "The reviewed runtime archive could not be decoded."
        ) from None


def _validate_tree(
    pin: ReleasePin, root: int, root_info: os.stat_result, *, hash_contents: bool
) -> str:
    members = pin._installed_members()
    pending = members.keys() | {_MANIFEST}
    observed = {}
    with os.scandir(root) as entries:
        for entry in entries:
            name = entry.name
            if name not in pending:
                raise RuntimeBundleError("The installed runtime bundle layout changed.")
            pending.remove(name)
            info = entry.stat(follow_symlinks=False)
            member = members.get(name)
            if (
                not stat.S_ISREG(info.st_mode)
                or info.st_uid != root_info.st_uid
                or info.st_dev != root_info.st_dev
                or info.st_nlink != 1
                or stat.S_IMODE(info.st_mode) != _installed_mode(pin, name)
                or (member is not None and info.st_size != member.size)
            ):
                raise RuntimeBundleError("An installed runtime member changed.")
            observed[name] = _stamp(info)
            if hash_contents and member is not None:
                with _open_reader(root, name) as source:
                    if _stamp(os.fstat(source.fileno())) != observed[name]:
                        raise RuntimeBundleError("An installed runtime member changed.")
                    if _digest_bytes(source, member.size) != member.sha256:
                        raise RuntimeBundleError(
                            "An installed runtime member failed its SHA-256 check."
                        )
                    if _stamp(os.fstat(source.fileno())) != observed[name]:
                        raise RuntimeBundleError("An installed runtime member changed.")
    if pending:
        raise RuntimeBundleError("The installed runtime bundle is incomplete.")

    digest = hashlib.sha256()
    for name, stamp in sorted(observed.items()):
        if _stamp(os.stat(name, dir_fd=root, follow_symlinks=False)) != stamp:
            raise RuntimeBundleError("An installed runtime member changed.")
        digest.update(_frame(name))
        for value in stamp:
            digest.update(_frame(str(value)))
    return digest.hexdigest()


def validate_bundle(
    pin: ReleasePin, bundle_dir: Path, *, hash_contents: bool
) -> tuple[Path, str]:
    """Return the exact server path and a metadata stamp for the sealed bundle.

    Args:
        pin: Trusted release evidence for this installed generation.
        bundle_dir: The private, sealed absolute directory for this generation.
        hash_contents: Verify every reviewed payload digest when opening for use.

    Returns:
        The server path and stamp of the exact observed files. The stamp does not
        include directory timestamps, so publishing by rename preserves it.

    Raises:
        RuntimeBundleError: The immutable layout or payload failed verification.
    """
    try:
        with pinned_directory(bundle_dir) as root:
            root_info = os.fstat(root)
            if (
                root_info.st_uid != os.geteuid()
                or stat.S_IMODE(root_info.st_mode) != 0o500
            ):
                raise RuntimeBundleError("The installed runtime directory changed.")
            stamp = _validate_tree(pin, root, root_info, hash_contents=hash_contents)
            if _stamp(bundle_dir.lstat()) != _stamp(root_info):
                raise RuntimeBundleError("The installed runtime directory changed.")
            return bundle_dir / pin.executable, stamp
    except OSError:
        raise RuntimeBundleError(
            "The installed runtime bundle is unavailable."
        ) from None
