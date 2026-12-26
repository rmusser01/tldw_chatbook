"""Start Windows' own command-line programs by absolute path, never by bare name.

``CreateProcess`` looks for a program named without a path in the directory of the
running executable, then in the process's current directory, and only then in the
system directory. A ``taskkill.exe`` lying in the folder the app was started from
(a cloned repository, a downloads folder) would therefore run, with the user's
rights, in place of the system's. The environment variable
``NoDefaultCurrentDirectoryInExePath`` takes the current directory out of that
search, but Windows does not set it; some shells and launchers do, which hides
the fault from tests run under them. Measured on Windows 10 with a harmless
stand-in on 2026-11-29 (TASK-43170).

The system directory is asked of Windows (``GetSystemDirectoryW``), not read from
``%SystemRoot%``: an environment variable is whatever the launching process, a
wrapper script or this process's own code last set it to, and the Win32 answer is
none of those. Measured the same day: with ``SystemRoot`` and ``windir`` pointed
at another folder, the call still answered ``C:\\WINDOWS\\system32``.

A program that is not there is an ``OSError``. Nothing here falls back to the
bare name.
"""

from __future__ import annotations

import errno
import os
import re
import subprocess

__all__ = ["system_program", "taskkill_process_tree", "windows_program"]

#: One path component, nothing Win32 would reinterpret (a separator, a drive or
#: stream colon, a trailing dot or space), and only the kind of file
#: ``CreateProcess`` starts directly.
_PLAIN_EXE_NAME = re.compile(r"[A-Za-z0-9_-]+\.exe", re.ASCII)


def _system_directory() -> str:
    """Return the Windows system directory as the Win32 API reports it.

    Returns:
        The directory's path, for example ``C:\\WINDOWS\\system32``.

    Raises:
        OSError: The call failed, or this is not Windows.
    """
    import ctypes

    load = getattr(ctypes, "WinDLL", None)
    if load is None:
        raise OSError(
            errno.ENOSYS, "the Windows system directory exists only on Windows"
        )
    from ctypes import wintypes

    # kernel32 is already loaded in every Win32 process, and ctypes loads a
    # bare DLL name from the default DLL directories only, which do not include
    # the current directory. A private handle keeps the prototype below from
    # being changed by other users of the shared ``ctypes.windll.kernel32``.
    get_system_directory = load("kernel32", use_last_error=True).GetSystemDirectoryW
    get_system_directory.argtypes = [wintypes.LPWSTR, wintypes.UINT]
    get_system_directory.restype = wintypes.UINT
    size = 260
    for _attempt in range(2):
        buffer = ctypes.create_unicode_buffer(size)
        length = get_system_directory(buffer, size)
        if length == 0:
            raise ctypes.WinError(ctypes.get_last_error())
        if length < size:
            return buffer.value
        size = length + 1  # too small: the call answered the size it needs
    raise OSError(errno.ENAMETOOLONG, "the Windows system directory did not fit")


def system_program(name: str) -> str:
    """Return the absolute path of one of Windows' own programs.

    Args:
        name: The program's file name, such as ``"taskkill.exe"``: one plain
            component ending in ``.exe``, with no directory part.

    Returns:
        The path of that file inside the Windows system directory.

    Raises:
        ValueError: ``name`` is not a plain ``.exe`` file name.
        OSError: The system directory could not be determined, or holds no such
            file. The caller must treat that as "could not start"; there is no
            fallback to the bare name.
    """
    if not isinstance(name, str) or not _PLAIN_EXE_NAME.fullmatch(name):
        raise ValueError("a system program is named by a plain .exe file name")
    directory = _system_directory()
    if not os.path.isabs(directory):
        raise OSError(errno.ENOENT, "the Windows system directory is not absolute")
    path = os.path.join(directory, name)
    if not os.path.isfile(path):
        raise FileNotFoundError(errno.ENOENT, "no such Windows system program", path)
    return path


def windows_program(name: str) -> str:
    """Return the absolute path of a program in the Windows directory.

    Derives the Windows directory from :func:`_system_directory` (Win32
    ``GetSystemDirectoryW``) rather than trusting ``%SystemRoot%`` or
    ``%windir%``.

    Args:
        name: The program's file name, such as ``"explorer.exe"``: one plain
            component ending in ``.exe``, with no directory part.

    Returns:
        The path of that file inside the Windows directory.

    Raises:
        ValueError: ``name`` is not a plain ``.exe`` file name.
        OSError: The Windows directory could not be determined, or holds no
            such file.
    """
    if not isinstance(name, str) or not _PLAIN_EXE_NAME.fullmatch(name):
        raise ValueError("a Windows program is named by a plain .exe file name")
    system_dir = _system_directory()
    if not os.path.isabs(system_dir):
        raise OSError(errno.ENOENT, "the Windows system directory is not absolute")
    directory = os.path.dirname(os.path.normpath(system_dir))
    if not directory or not os.path.isabs(directory):
        raise OSError(errno.ENOENT, "the Windows directory is not absolute")
    path = os.path.join(directory, name)
    if not os.path.isfile(path):
        raise FileNotFoundError(errno.ENOENT, "no such Windows program", path)
    return path


def _environment_for_system_programs(system_directory: str) -> dict[str, str]:
    """Return this process's environment with Windows' own locations restored.

    ``SystemRoot`` and ``SystemDrive`` are derived from the system directory,
    whatever this process's environment says or lacks. They are not decoration:
    without ``SystemDrive``, ``taskkill /F /T`` took 1.1 to 1.5 s instead of
    0.15 to 0.2 s (measured 2026-11-29), which is longer than the one second
    both callers allow, so the kill was cut off and the tree survived.

    Args:
        system_directory: The Windows system directory.

    Returns:
        A new mapping; every other variable is passed through unchanged.
    """
    restored = {"SYSTEMROOT", "SYSTEMDRIVE"}  # names are case-insensitive
    environment = {
        name: value
        for name, value in os.environ.items()
        if name.upper() not in restored
    }
    environment["SystemRoot"] = os.path.dirname(system_directory)
    environment["SystemDrive"] = os.path.splitdrive(system_directory)[0]
    return environment


def taskkill_process_tree(pid: int, *, timeout: float = 1.0) -> None:
    """Ask Windows' own ``taskkill.exe`` to end ``pid`` and its descendants.

    The program is started by its absolute path, with the system directory as
    its current directory and with ``SystemRoot`` and ``SystemDrive`` set from
    that directory, so neither the search for it nor the program itself depends
    on the folder the app was started from or on those two variables. Its exit
    status is not examined: an attempted kill is not proof that the tree is
    gone, and both callers establish that separately.

    Args:
        pid: The root process of the tree.
        timeout: Seconds to wait for ``taskkill.exe`` to finish.

    Raises:
        OSError: The system's ``taskkill.exe`` is missing or could not be started.
        subprocess.TimeoutExpired: It did not finish within ``timeout``.
    """
    program = system_program("taskkill.exe")
    directory = os.path.dirname(program)
    subprocess.run(
        [program, "/F", "/T", "/PID", str(int(pid))],
        executable=program,
        cwd=directory,
        env=_environment_for_system_programs(directory),
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        check=False,
        timeout=timeout,
    )
