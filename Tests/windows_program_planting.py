"""Plant a harmless stand-in for a program in the current directory (Windows tests).

Windows looks for a program named without a path in the current directory, and
``shutil.which`` puts that directory in front of ``PATH`` on Windows, also when it
is given ``path=``. Both stop when ``NoDefaultCurrentDirectoryInExePath`` is set.
Windows does not set it for the app, but Git Bash and the agent's PowerShell on the
development machine do, which hides the fault from tests run under them, so
:func:`planted_program` removes it in the test process (``os.environ`` is what
``CreateProcess`` receives).

Two stand-ins, neither of which does anything but identify itself:

- ``"exe"``: a copy of Windows' own ``whoami.exe`` saved as ``<name>.exe``.
- ``"cmd"``: a text file saved as ``<name>.cmd`` that writes a marker file next to
  itself. ``shutil.which`` returns it too, and started by that path it runs
  through ``cmd.exe``: a text file is enough, no binary is needed.

Before yielding, the plant proves it bites in this process: ``shutil.which(name)``
answers with it, and starting that answer runs it. Without that control, "the
stand-in did not run" would hold on any code.

Every process started while the plant is in place is recorded with the program
Windows loaded: each is created suspended, asked for its own image path, and then
resumed. The answer is the kernel's, not a reading of the arguments, and it is
not lost to a process that exits first (the image path of an exited process
cannot be read: error 31, measured in TASK-43170).
"""

from __future__ import annotations

import ntpath
import os
import shutil
import subprocess
import sys
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path

import pytest

windows_only = pytest.mark.skipif(
    sys.platform != "win32",
    reason=(
        "only Windows searches the current directory for a program named without a "
        "path, and only there does shutil.which put that directory first"
    ),
)

_CREATE_SUSPENDED = 0x00000004
_MARKER = "planted-program-ran.marker"


def system32() -> Path:
    """The system directory as this test process's environment names it."""
    return Path(os.environ["SystemRoot"]) / "System32"


def _kernel32():
    import ctypes
    from ctypes import wintypes

    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel32.QueryFullProcessImageNameW.argtypes = [
        wintypes.HANDLE,
        wintypes.DWORD,
        wintypes.LPWSTR,
        ctypes.POINTER(wintypes.DWORD),
    ]
    kernel32.QueryFullProcessImageNameW.restype = wintypes.BOOL
    kernel32.ResumeThread.argtypes = [wintypes.HANDLE]
    kernel32.ResumeThread.restype = wintypes.DWORD
    return kernel32


def _image_of(kernel32, process_handle: int) -> str:
    import ctypes
    from ctypes import wintypes

    buffer = ctypes.create_unicode_buffer(32768)
    size = wintypes.DWORD(len(buffer))
    if not kernel32.QueryFullProcessImageNameW(
        process_handle, 0, buffer, ctypes.byref(size)
    ):
        raise ctypes.WinError(ctypes.get_last_error())
    return buffer.value


@dataclass(frozen=True)
class Started:
    """One process this test process started."""

    image: str
    command_line: str
    current_directory: str | None
    pid: int


@contextmanager
def recording_process_starts():
    """Record the program Windows loads for each process started in the block.

    ``subprocess`` and asyncio both start processes through
    ``_winapi.CreateProcess``.
    """
    import _winapi

    kernel32 = _kernel32()
    create_process = _winapi.CreateProcess
    started: list[Started] = []

    def recording_create_process(*arguments):
        arguments = list(arguments)
        arguments[5] |= _CREATE_SUSPENDED
        process, thread, pid, thread_id = create_process(*arguments)
        try:
            started.append(
                Started(
                    image=_image_of(kernel32, int(process)),
                    command_line=str(arguments[1]),
                    current_directory=arguments[7],
                    pid=pid,
                )
            )
        except BaseException:
            kernel32.ResumeThread(int(thread))
            _winapi.CloseHandle(int(thread))
            _winapi.CloseHandle(int(process))
            raise
        kernel32.ResumeThread(int(thread))
        return process, thread, pid, thread_id

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(_winapi, "CreateProcess", recording_create_process)
        yield started


def _same_file(candidate, path: Path) -> bool:
    try:
        return os.path.samefile(candidate, path)
    except (OSError, ValueError, TypeError):
        return False


@dataclass
class Plant:
    """A stand-in planted in the current directory, and what was started since."""

    name: str
    kind: str
    directory: Path
    path: Path
    started: list[Started]

    @property
    def marker(self) -> Path:
        return self.directory / _MARKER

    def is_the_plant(self, candidate) -> bool:
        """Whether ``candidate`` (a path, possibly relative) is the stand-in."""
        return _same_file(candidate, self.path)

    def programs_started(self) -> list[str]:
        return [start.image for start in self.started]

    def assert_never_ran(self) -> None:
        """Neither Windows nor ``cmd.exe`` started the stand-in."""
        loaded = [s for s in self.started if _same_file(s.image, self.path)]
        assert not loaded, (
            f"the stand-in planted in the current directory ran: {loaded}"
        )
        named = [
            s
            for s in self.started
            if str(self.path).lower() in s.command_line.lower()
            or (
                ntpath.basename(s.image).lower() == "cmd.exe"
                and self.path.name.lower() in s.command_line.lower()
            )
        ]
        assert not named, f"a process was started with the stand-in: {named}"
        assert not self.marker.exists(), "the planted batch file ran"


def _plant_file(name: str, directory: Path, kind: str) -> Path:
    directory.mkdir(parents=True, exist_ok=True)
    if kind == "exe":
        path = directory / f"{name}.exe"
        shutil.copyfile(system32() / "whoami.exe", path)
    elif kind == "cmd":
        path = directory / f"{name}.cmd"
        path.write_text(
            f'@echo off\r\n> "%~dp0{_MARKER}" echo ran\r\n', encoding="ascii"
        )
    else:  # pragma: no cover - a test's own parameter
        raise ValueError(kind)
    return path


@contextmanager
def planted_program(name: str, directory: Path, *, kind: str = "exe"):
    """Plant a stand-in ``name`` in ``directory``, make it current, and prove it bites.

    Args:
        name: The program the code under test looks up, such as ``"git"``.
        directory: Where to plant it; it becomes the current directory.
        kind: ``"exe"`` (a copy of ``whoami.exe``) or ``"cmd"`` (a batch text file).

    Yields:
        The :class:`Plant`. Its ``started`` list records every process started
        after the control, until the block ends.
    """
    path = _plant_file(name, directory, kind)
    with pytest.MonkeyPatch.context() as patch, recording_process_starts() as started:
        patch.chdir(directory)
        patch.delenv("NoDefaultCurrentDirectoryInExePath", raising=False)
        chosen = shutil.which(name)
        assert chosen is not None and _same_file(chosen, path), (
            "control failed: shutil.which did not pick the stand-in planted in the "
            f"current directory ({chosen!r}), so this test could not fail"
        )
        subprocess.run(
            [os.path.abspath(chosen)],
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            check=False,
            timeout=60,
        )
        if kind == "exe":
            ran = len(started) == 1 and _same_file(started[0].image, path)
        else:
            ran = (directory / _MARKER).exists()
        assert ran, (
            "control failed: starting what shutil.which answered did not run the "
            f"stand-in: {started}"
        )
        (directory / _MARKER).unlink(missing_ok=True)
        started.clear()
        yield Plant(name, kind, directory, path, started)
