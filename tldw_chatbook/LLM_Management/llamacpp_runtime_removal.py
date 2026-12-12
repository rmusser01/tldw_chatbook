"""Identity-bound removal of retired llama.cpp runtime bundles."""

from __future__ import annotations

import hashlib
import os
import stat
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

from tldw_chatbook.Backup_Recovery.native_files import flush_directory, pinned_directory

from .llamacpp_runtime_bundle import _frame, _stamp
from .llamacpp_runtimes import (
    INSTALL_MANIFEST,
    INSTALLS_DIRECTORY,
    RuntimeRegistryError,
    _FileStamp,
    _private_directory,
    _read_managed_release,
    _Registration,
    _RemovalTombstone,
)


@contextmanager
def _open_install_directory(parent: int, name: str) -> Iterator[int]:
    fd = os.open(name, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW, dir_fd=parent)
    try:
        yield fd
    finally:
        os.close(fd)


def _identity(info: os.stat_result) -> tuple[int, int]:
    return info.st_dev, info.st_ino


def _same_directory(parent: int, name: str, expected: tuple[int, int]) -> None:
    named = os.stat(name, dir_fd=parent, follow_symlinks=False)
    if not stat.S_ISDIR(named.st_mode) or _identity(named) != expected:
        raise OSError("runtime directory changed")


def capture_removal(root: Path, record: _Registration) -> _RemovalTombstone:
    """Observe the registered immutable tree while pinning both directory handles."""
    installs = root / INSTALLS_DIRECTORY
    name = record.ref.runtime_id
    assert record.installed is not None
    try:
        parent_identity = _private_directory(installs)
        with (
            pinned_directory(installs) as parent,
            _open_install_directory(parent, name) as directory,
        ):
            info = os.fstat(directory)
            identity = _identity(info)
            if (
                _identity(os.fstat(parent)) != parent_identity
                or info.st_dev != parent_identity[0]
                or info.st_uid != os.geteuid()
                or stat.S_IMODE(info.st_mode) != 0o500
            ):
                raise ValueError("runtime directory changed")
            pin = _read_managed_release(installs / name, record.ref)
            if pin.tag != record.installed.tag:
                raise ValueError("runtime release changed")
            expected = {member.path for member in pin.members} | {INSTALL_MANIFEST}
            observed = {}
            with os.scandir(directory) as files:
                for entry in files:
                    if entry.name not in expected:
                        raise ValueError("runtime member changed")
                    member = entry.stat(follow_symlinks=False)
                    if (
                        not stat.S_ISREG(member.st_mode)
                        or member.st_nlink != 1
                        or member.st_uid != info.st_uid
                        or member.st_dev != info.st_dev
                    ):
                        raise ValueError("runtime member changed")
                    expected.remove(entry.name)
                    observed[entry.name] = member
            if expected:
                raise ValueError("runtime bundle incomplete")
            stamp = hashlib.sha256()
            for leaf, member in sorted(observed.items()):
                stamp.update(_frame(leaf))
                for value in _stamp(member):
                    stamp.update(_frame(str(value)))
            if stamp.hexdigest() != record.installed.tree_stamp:
                raise ValueError("runtime tree changed")
            _same_directory(parent, name, identity)
            return _RemovalTombstone(
                ref=record.ref,
                device=info.st_dev,
                parent_inode=parent_identity[1],
                directory_inode=info.st_ino,
                members={
                    leaf: _FileStamp.observed(member)
                    for leaf, member in observed.items()
                },
            )
    except (OSError, ValueError):
        raise RuntimeRegistryError(
            "The installed runtime changed or is unavailable. Its files were preserved."
        ) from None


def _matches_member(expected: _FileStamp | None, info: os.stat_result) -> bool:
    return (
        expected is not None
        and stat.S_ISREG(info.st_mode)
        and info.st_uid == os.geteuid()
        and info.st_nlink == 1
        and _FileStamp.observed(info) == expected
    )


def _remove_members(
    parent: int, name: str, directory: int, tombstone: _RemovalTombstone
) -> None:
    info = os.fstat(directory)
    identity = (tombstone.device, tombstone.directory_inode)
    if (
        _identity(info) != identity
        or info.st_uid != os.geteuid()
        or stat.S_IMODE(info.st_mode) not in {0o500, 0o700}
    ):
        raise OSError("retired runtime directory changed")
    # Inspect all survivors before touching any of them. Unexpected files and
    # substituted entries leave the tombstone available for explicit retry.
    surviving = []
    with os.scandir(directory) as files:
        for entry in files:
            expected = tombstone.members.get(entry.name)
            if not _matches_member(expected, entry.stat(follow_symlinks=False)):
                raise OSError("retired runtime member changed")
            surviving.append(entry.name)
    _same_directory(parent, name, identity)
    os.fchmod(directory, 0o700)
    try:
        for leaf in sorted(surviving):
            _same_directory(parent, name, identity)
            member = os.stat(leaf, dir_fd=directory, follow_symlinks=False)
            if not _matches_member(tombstone.members[leaf], member):
                raise OSError("retired runtime member changed")
            os.unlink(leaf, dir_fd=directory)
        flush_directory(directory)
    finally:
        os.fchmod(directory, 0o500)
    _same_directory(parent, name, identity)
    os.rmdir(name, dir_fd=parent)


def reclaim_removal(root: Path, tombstone: _RemovalTombstone) -> bool:
    """Resume a committed deletion, retaining residual files on uncertainty."""
    installs = root / INSTALLS_DIRECTORY
    name = tombstone.ref.runtime_id
    expected = (tombstone.device, tombstone.parent_inode)
    try:
        if _private_directory(installs) != expected:
            return False
        with pinned_directory(installs) as parent:
            if _identity(os.fstat(parent)) != expected:
                return False
            try:
                os.stat(name, dir_fd=parent, follow_symlinks=False)
            except FileNotFoundError:
                pass
            else:
                with _open_install_directory(parent, name) as directory:
                    _remove_members(parent, name, directory, tombstone)
            flush_directory(parent)
    except (OSError, RuntimeRegistryError):
        return False
    return True
