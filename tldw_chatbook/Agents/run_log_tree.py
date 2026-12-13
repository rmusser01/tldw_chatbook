"""The run-log writer's directories, created and opened without following links.

``RunLogWriter`` checks its base and run directories against the agent path
rule (``is_within`` and the sensitive-path context) and then creates them and
writes ``.gitignore``, the segments and ``MANIFEST`` under them. Acting on a
checked path BY PATH leaves a window: anything that can write in the root can
put a link where the checked directory was, and the action follows it out of
the root (TASK-44941).

Where the platform has descriptor-relative calls, this module closes that
window. The root is held open, and each directory below it is created and
opened relative to its held parent with ``O_NOFOLLOW | O_DIRECTORY``; each file
is opened relative to the held run directory with ``O_NOFOLLOW``. A link at any
step, or anything that is not a directory (or not a regular file at a leaf),
raises :class:`RunLogPathChanged` before a byte is written, and the writer goes
inactive. Writes walk the chain again from the root every time and compare
each directory with the identity pinned at bind, so a directory replaced after
bind (by a link or by another directory) is not written into either. A file
with more than one hard link is refused too: appending to it would write into
whatever else it is linked to.

Platforms without those calls take the fallback: the same steps by path, each
preceded by an ``lstat`` that refuses a link (on Windows, any name-surrogate
reparse point, junctions included) and compares the pins. Windows is that
platform: ``os.supports_dir_fd`` is empty there and there is no
``O_NOFOLLOW``. The fallback narrows the window to the time between that
``lstat`` and the call after it; it does not close it. A swap inside that
window is followed, as it was before TASK-44941. The writer keeps working
there rather than going inactive.

Only the standard library is used, and nothing here logs: the writer decides
what to report.
"""

from __future__ import annotations

import errno
import os
import stat
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path

#: ``open`` errors that mean "a link, or not the kind of entry expected":
#: ELOOP/EMLINK for a link under ``O_NOFOLLOW`` (EMLINK on the BSDs), ENOTDIR
#: for a non-directory under ``O_DIRECTORY``, EISDIR for a directory at a file
#: leaf, ENXIO for a FIFO with no reader under ``O_NONBLOCK``.
_CHANGED_ERRNOS = frozenset(
    code
    for code in (
        errno.ELOOP,
        getattr(errno, "EMLINK", None),
        errno.ENOTDIR,
        errno.EISDIR,
        errno.ENXIO,
    )
    if code is not None
)


class RunLogPathChanged(OSError):
    """A step of the writer's chain is a link, the wrong kind, or not what was pinned."""


Identity = tuple[int, int]


def no_follow_supported() -> bool:
    """Whether every step can be taken relative to a held directory.

    Checked on every call, not frozen at import, so tests can take the
    fallback on a platform that has these calls. Each flag is required by
    name: a missing ``O_NOFOLLOW`` must select the fallback, never become a
    zero flag that silently follows links.

    Returns:
        ``True`` on POSIX platforms with ``dir_fd`` support for ``open``,
        ``mkdir``, ``stat``, ``rename`` and ``rmdir``, ``listdir`` on a
        descriptor, and the ``O_NOFOLLOW``/``O_DIRECTORY``/``O_NONBLOCK``/
        ``O_NOCTTY`` flags; ``False`` elsewhere (Windows).
    """
    return (
        all(
            hasattr(os, flag)
            for flag in ("O_NOFOLLOW", "O_DIRECTORY", "O_NONBLOCK", "O_NOCTTY")
        )
        and {os.open, os.mkdir, os.stat, os.rename, os.rmdir} <= os.supports_dir_fd
        and os.stat in os.supports_follow_symlinks
        and os.listdir in os.supports_fd
    )


def is_single_component(name: str) -> bool:
    """Whether ``name`` names one entry directly inside a directory.

    A multi-part name would let a descriptor-relative call walk its middle
    parts, and those it follows if they are links. A Windows drive-relative
    name (``C:x``) would leave the parent altogether.
    """
    return (
        bool(name)
        and name not in (".", "..")
        and "/" not in name
        and "\\" not in name
        and "\0" not in name
        and not Path(name).drive
        and not Path(name).is_absolute()
    )


@dataclass(frozen=True)
class BoundTree:
    """The writer's chain as bound: ``root / base_name / run_name``, with pins.

    Attributes:
        root: The resolved confinement root (the trust anchor).
        base_name: The log directory's name inside ``root``.
        run_name: The run directory's name inside the log directory.
        base_identity: ``(st_dev, st_ino)`` of the log directory at bind.
        run_identity: ``(st_dev, st_ino)`` of the run directory at bind.
    """

    root: Path
    base_name: str
    run_name: str
    base_identity: Identity
    run_identity: Identity

    @property
    def run_path(self) -> Path:
        """The run directory's lexical path (what ``RunLogWriter.log_dir`` holds)."""
        return self.root / self.base_name / self.run_name


@dataclass
class HeldDirectory:
    """One directory of the chain: its lexical path and identity, plus its
    descriptor where the platform has descriptor-relative calls."""

    path: Path
    identity: Identity
    fd: int | None = None


def _identity(entry: os.stat_result) -> Identity:
    return (entry.st_dev, entry.st_ino)


#: Windows reparse tags with this bit set are name surrogates, which redirect a
#: path: symlinks (0xA000000C) and junctions (0xA0000003). Other reparse points,
#: such as OneDrive's cloud-file placeholders (0x9000xxxA), are the entry itself,
#: and refusing them would stop the writer in every synced folder.
_NAME_SURROGATE_TAG_BIT = 0x20000000


def _is_link(entry: os.stat_result) -> bool:
    """A symlink, or (on Windows) a junction or other name-surrogate reparse point."""
    return stat.S_ISLNK(entry.st_mode) or bool(
        getattr(entry, "st_file_attributes", 0) & stat.FILE_ATTRIBUTE_REPARSE_POINT
        and getattr(entry, "st_reparse_tag", 0) & _NAME_SURROGATE_TAG_BIT
    )


def _changed(error: OSError, what: Path) -> OSError:
    if error.errno in _CHANGED_ERRNOS:
        return RunLogPathChanged(error.errno, f"run log {what.name!r} is not usable")
    return error


def _directory_flags() -> int:
    return os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW


def _lstat_directory(path: Path, pin: Identity | None = None) -> os.stat_result:
    """Fallback check: ``path`` is a real directory (and the pinned one)."""
    entry = os.lstat(path)
    if _is_link(entry) or not stat.S_ISDIR(entry.st_mode):
        raise RunLogPathChanged(errno.ELOOP, f"run log {path.name!r} is not usable")
    if pin is not None and _identity(entry) != pin:
        raise RunLogPathChanged(errno.ESTALE, f"run log {path.name!r} was replaced")
    return entry


@contextmanager
def held_root(root: Path) -> Iterator[HeldDirectory]:
    """Hold the confinement root open, creating it first if it is missing.

    The root is the trust anchor: it arrives resolved, and what is above it
    is outside what the writer guards. Missing parents are created by path,
    as ``Path.mkdir(parents=True)`` on the log directory used to. Its own
    last component is still refused if it has become a link.

    Args:
        root: The resolved confinement root.

    Yields:
        The held root.

    Raises:
        RunLogPathChanged: ``root`` is a link or not a directory.
        OSError: It could not be created or opened.
    """
    if not no_follow_supported():
        try:
            entry = _lstat_directory(root)
        except FileNotFoundError:
            root.mkdir(parents=True, exist_ok=True)
            entry = _lstat_directory(root)
        yield HeldDirectory(root, _identity(entry))
        return
    try:
        fd = os.open(root, _directory_flags())
    except FileNotFoundError:
        root.mkdir(parents=True, exist_ok=True)
        try:
            fd = os.open(root, _directory_flags())
        except OSError as error:
            raise _changed(error, root) from None
    except OSError as error:
        raise _changed(error, root) from None
    try:
        yield HeldDirectory(root, _identity(os.fstat(fd)), fd)
    finally:
        os.close(fd)


@contextmanager
def child_directory(
    parent: HeldDirectory,
    name: str,
    *,
    create_mode: int | None = None,
    pin: Identity | None = None,
) -> Iterator[HeldDirectory]:
    """Create (optionally) and hold ``parent / name`` without following a link.

    Args:
        parent: The held parent directory.
        name: One path component.
        create_mode: Mode to create the directory with when it is missing;
            ``None`` never creates it.
        pin: Identity the directory must still have.

    Yields:
        The held directory.

    Raises:
        RunLogPathChanged: The entry is a link, not a directory, or not the
            pinned directory.
        FileNotFoundError: It is missing and ``create_mode`` is ``None``.
        OSError: Creating or opening it failed otherwise.
    """
    if not is_single_component(name):
        raise ValueError("run log directory name must be one path component")
    path = parent.path / name
    if parent.fd is None:
        if create_mode is not None:
            try:
                _lstat_directory(path)
            except FileNotFoundError:
                try:
                    os.mkdir(path, create_mode)
                except FileExistsError:
                    pass
        yield HeldDirectory(path, _identity(_lstat_directory(path, pin)))
        return
    if create_mode is not None:
        try:
            os.mkdir(name, create_mode, dir_fd=parent.fd)
        except FileExistsError:
            pass
    try:
        fd = os.open(name, _directory_flags(), dir_fd=parent.fd)
    except OSError as error:
        raise _changed(error, path) from None
    try:
        identity = _identity(os.fstat(fd))
        if pin is not None and identity != pin:
            raise RunLogPathChanged(errno.ESTALE, f"run log {name!r} was replaced")
        yield HeldDirectory(path, identity, fd)
    finally:
        os.close(fd)


@contextmanager
def held_run_directory(tree: BoundTree) -> Iterator[HeldDirectory]:
    """Walk ``root -> base -> run`` again, checking each directory's pin.

    Args:
        tree: The chain as bound.

    Yields:
        The held run directory.

    Raises:
        RunLogPathChanged: A directory is now a link or a different directory.
        OSError: A directory could not be opened.
    """
    with held_root(tree.root) as root:
        with child_directory(root, tree.base_name, pin=tree.base_identity) as base:
            with child_directory(base, tree.run_name, pin=tree.run_identity) as run:
                yield run


def create_new_text(
    parent: HeldDirectory, name: str, text: str, *, opener=None, mode: int = 0o666
) -> bool:
    """Create ``parent / name`` holding ``text``, only if no entry has that name.

    An existing entry of any kind, a link included, is left as it is.

    Args:
        parent: The held directory.
        name: One path component.
        text: UTF-8 text to write.
        opener: The fallback's ``open()`` opener (sets the mode there).
        mode: Creation mode on the descriptor path.

    Returns:
        ``True`` if the file was created, ``False`` if the name existed.
    """
    path = parent.path / name
    if parent.fd is None:
        if os.path.lexists(path):
            return False
        try:
            # Text mode, as before TASK-44941: Windows keeps its CRLF file.
            with open(path, "x", encoding="utf-8", opener=opener) as handle:
                handle.write(text)
        except FileExistsError:
            return False
        return True
    try:
        # O_EXCL refuses an existing entry, a link included, without following it.
        fd = os.open(
            name,
            os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW,
            mode,
            dir_fd=parent.fd,
        )
    except FileExistsError:
        return False
    try:
        _write_all(fd, text.encode("utf-8"))
    finally:
        os.close(fd)
    return True


def _write_all(fd: int, payload: bytes) -> None:
    view = memoryview(payload)
    while view:
        view = view[os.write(fd, view) :]


def _check_appendable(fd: int, path: Path) -> None:
    entry = os.fstat(fd)
    if not stat.S_ISREG(entry.st_mode) or entry.st_nlink > 1:
        raise RunLogPathChanged(errno.ELOOP, f"run log {path.name!r} is not usable")


def append_bytes(
    tree: BoundTree,
    name: str,
    payload: bytes,
    *,
    sync: bool = False,
    opener=None,
    mode: int = 0o666,
) -> None:
    """Append ``payload`` to ``name`` in the bound run directory.

    Args:
        tree: The chain as bound.
        name: The file's name (a segment or ``MANIFEST``).
        payload: Bytes to append (may be empty, to ``fsync`` only).
        sync: ``fsync`` after writing.
        opener: The fallback's ``open()`` opener (sets the mode there).
        mode: Creation mode on the descriptor path.

    Raises:
        RunLogPathChanged: A directory or the file is a link, was replaced,
            or the file is not a regular file with one link.
        OSError: The write failed otherwise.
    """
    if not is_single_component(name):
        raise ValueError("run log file name must be one path component")
    with held_run_directory(tree) as run:
        path = run.path / name
        if run.fd is None:
            try:
                if _is_link(os.lstat(path)):
                    raise RunLogPathChanged(
                        errno.ELOOP, f"run log {name!r} is not usable"
                    )
            except FileNotFoundError:
                pass
            with open(path, "ab", opener=opener) as handle:
                _check_appendable(handle.fileno(), path)
                handle.write(payload)
                handle.flush()
                if sync:
                    os.fsync(handle.fileno())
            return
        try:
            fd = os.open(
                name,
                os.O_WRONLY
                | os.O_APPEND
                | os.O_CREAT
                | os.O_NOFOLLOW
                | os.O_NONBLOCK
                | os.O_NOCTTY,
                mode,
                dir_fd=run.fd,
            )
        except OSError as error:
            raise _changed(error, path) from None
        try:
            _check_appendable(fd, path)
            _write_all(fd, payload)
            if sync:
                os.fsync(fd)
        finally:
            os.close(fd)


def names(directory: HeldDirectory) -> list[str]:
    """The entry names in a held directory (by descriptor where available)."""
    if directory.fd is None:
        return os.listdir(directory.path)
    return os.listdir(directory.fd)


def entry_exists(parent: HeldDirectory, name: str) -> bool:
    """Whether ``parent / name`` exists, a dangling link included."""
    if parent.fd is None:
        return os.path.lexists(parent.path / name)
    try:
        os.stat(name, dir_fd=parent.fd, follow_symlinks=False)
    except FileNotFoundError:
        return False
    return True


def rename_entry(
    source: HeldDirectory, name: str, target: HeldDirectory, new_name: str
) -> None:
    """Rename ``source / name`` to ``target / new_name``.

    ``rename`` never follows a link at either final component; with held
    parents, neither directory can be swapped for a link either.
    """
    if source.fd is None or target.fd is None:
        os.rename(source.path / name, target.path / new_name)
        return
    os.rename(name, new_name, src_dir_fd=source.fd, dst_dir_fd=target.fd)


def remove_empty_directory(parent: HeldDirectory, name: str) -> None:
    """Remove the empty directory ``parent / name`` (``rmdir`` never follows a link)."""
    if parent.fd is None:
        os.rmdir(parent.path / name)
        return
    os.rmdir(name, dir_fd=parent.fd)
