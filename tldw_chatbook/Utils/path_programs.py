"""Find a program on ``PATH`` without ever choosing one from the current directory.

``shutil.which`` is not safe for a program the app is about to start. On Windows
it puts the current directory in front of every search, also when it is given an
explicit ``path=``, unless the environment variable
``NoDefaultCurrentDirectoryInExePath`` is set, and Windows does not set it for the
app. On every system it accepts relative and empty ``PATH`` entries, which mean
the current directory again. The app process's current directory is the folder
it was launched from (or, for a profile launch via
``Backup_Recovery.isolated_restore.select_profile``, the profile config's
folder), normally a folder an agent can write to. Making the answer absolute
(``os.path.abspath``, ``Path.resolve``) only gives the planted file's full path.

Measured on Windows 10, Python 3.12.10, on 2026-11-29 with harmless stand-ins
(TASK-43260): with a copy of ``whoami.exe`` saved as ``git.exe`` in the current
directory, ``shutil.which("git")`` returned ``.\\git.EXE``; with only a two-line
text file saved as ``git.cmd`` there, it returned ``.\\git.CMD``, and that text
file ran when started by the absolute path made from the answer.

:func:`find_path_program` therefore does the search itself:

- It splits ``PATH`` and keeps only fully qualified entries: an absolute POSIX
  path, or on Windows a path with both a drive (or UNC share) and a root.
  ``C:tools`` (relative to drive C's current directory) and ``\\tools`` (relative
  to the current drive) are dropped, although Python 3.12's ``ntpath.isabs``
  calls the second absolute. Empty entries and ``.`` are dropped.
- It skips an entry that names the current directory, compared by file identity
  as well as by spelling, so the guarantee is about the folder and not about how
  ``PATH`` spells it.
- On Windows it looks only for ``<name>.exe``. ``CreateProcess`` starts an
  ``.exe`` itself; ``.bat`` and ``.cmd`` files run through ``cmd.exe``, which
  parses the arguments again by rules Python's quoting does not follow, and
  ``PATHEXT`` is an environment variable any launcher can extend.
- It does not consult ``NoDefaultCurrentDirectoryInExePath`` or set any
  environment variable.

It does not defend against a writable directory that ``PATH`` names absolutely
(for example an activated virtual environment inside the project): that is the
user's own search order, and Windows and every shell would start the same file.
"""

from __future__ import annotations

import ntpath
import os
import posixpath
import re
import stat
import sys

__all__ = ["find_path_program", "is_fully_qualified_directory"]

#: One path component made of the characters program names use, with no
#: separator, drive or stream colon, leading dot, or trailing dot or space.
_PLAIN_PROGRAM_NAME = re.compile(
    r"[A-Za-z0-9][A-Za-z0-9_+-]*(?:\.[A-Za-z0-9_+-]+)*", re.ASCII
)


def is_fully_qualified_directory(entry: str, *, windows: bool) -> bool:
    """Say whether ``entry`` names one directory whatever the current directory is.

    Args:
        entry: One ``PATH`` entry.
        windows: Judge it by Windows path rules (``True``) or POSIX rules.

    Returns:
        ``True`` for an absolute POSIX path, or a Windows path with both a drive
        or UNC share and a root. ``False`` for everything that depends on the
        current directory or the current drive, and for an empty entry.
    """
    if not entry:
        return False
    if windows:
        drive, root, _tail = ntpath.splitroot(entry)
        return bool(drive) and bool(root)
    return posixpath.isabs(entry)


def _program_file_name(name: str, *, windows: bool) -> str:
    if not isinstance(name, str) or not _PLAIN_PROGRAM_NAME.fullmatch(name):
        raise ValueError("a PATH program is named by one plain file name")
    if windows and not name.lower().endswith(".exe"):
        return name + ".exe"
    return name


class _CurrentDirectory:
    """The current directory, captured once per search, for comparison only."""

    def __init__(self) -> None:
        try:
            self._spelling: str | None = os.path.normcase(os.getcwd())
        except OSError:
            self._spelling = None
        try:
            identity = os.stat(os.curdir)
            self._identity: os.stat_result | None = (
                None if identity.st_ino == 0 and identity.st_dev == 0 else identity
            )
        except OSError:
            self._identity = None

    def is_named_by(self, entry: str) -> bool:
        if self._spelling is not None:
            if os.path.normcase(os.path.normpath(entry)) == self._spelling:
                return True
        if self._identity is None:
            return False
        try:
            return os.path.samestat(os.stat(entry), self._identity)
        except (OSError, ValueError):
            return False


def _is_program_file(candidate: str, *, windows: bool) -> bool:
    try:
        status = os.stat(candidate)
    except (OSError, ValueError):  # ValueError: a NUL inside the PATH entry
        return False
    if not stat.S_ISREG(status.st_mode):
        return False
    return windows or os.access(candidate, os.X_OK)


def find_path_program(name: str, *, path: str | None = None) -> str | None:
    """Return the absolute path of program ``name`` from the fully qualified ``PATH`` entries.

    Unlike ``shutil.which``, the answer never comes from the current directory,
    from a relative, drive-relative or empty ``PATH`` entry, or (on Windows) from
    a batch file. See the module docstring for why.

    Args:
        name: The program's file name without a directory, such as ``"git"``.
            On Windows ``.exe`` is added unless the name already ends with it.
        path: The search path, ``os.pathsep``-separated. Defaults to the
            ``PATH`` environment variable, or ``os.defpath`` when that is unset.

    Returns:
        The path of the first matching regular file (on POSIX, one this process
        may execute), joined from its ``PATH`` entry, or ``None`` when there is
        none. The path is absolute because only fully qualified entries are
        searched; it is not resolved through symlinks.

    Raises:
        ValueError: ``name`` is not one plain program file name.
    """
    windows = sys.platform == "win32"
    file_name = _program_file_name(name, windows=windows)
    if path is None:
        path = os.environ.get("PATH")
        if path is None:
            path = os.defpath
    here = _CurrentDirectory()
    seen: set[str] = set()
    for entry in path.split(os.pathsep):
        if not is_fully_qualified_directory(entry, windows=windows):
            continue
        key = os.path.normcase(entry)
        if key in seen:
            continue
        seen.add(key)
        if here.is_named_by(entry):
            continue
        candidate = os.path.join(entry, file_name)
        if _is_program_file(candidate, windows=windows):
            return candidate
    return None
