"""Reveal a local file in the host's file manager (TASK-34000.32, L-22).

Moved from ``UI/Screens/local_files_screen.py`` (``_reveal_file``) so the
Library Media reader can offer the same action without importing a screen.
Both callers import it inside the function that uses it (ADR-097: no new
pre-imported module).

Every path goes through ``Utils/path_validation.validate_browsing_path``
(NUL and absolute-path checks; CLAUDE.md's rule for file paths) before a
``stat`` or a command sees it (TASK-34000.32 pre-flight P5). Commands are
argv lists and no shell runs: an absolute path cannot start with ``-``, so
it cannot pass as an option to ``open``; ``as_uri`` percent-encodes the
quote the ``gdbus`` argument wraps it in. Known limit, unchanged from the
moved code: Windows ``explorer /select,`` can misparse a path containing a
comma.
"""

from __future__ import annotations

import os
import shutil
import stat
import subprocess
import sys
from collections.abc import Iterable
from pathlib import Path

from .path_validation import validate_browsing_path


def file_manager_reveal_label() -> str:
    """The reveal action's label on this host, or "" when it has none.

    Returns:
        "Show in Finder" on macOS, "Show in folder" on Windows and on Linux
        with ``gdbus`` (the FileManager1 D-Bus call), "" otherwise.
    """
    if sys.platform == "darwin":
        return "Show in Finder"
    if sys.platform == "win32":
        return "Show in folder"
    if sys.platform.startswith("linux") and shutil.which("gdbus"):
        return "Show in folder"
    return ""


def existing_regular_file(candidates: Iterable[str]) -> str:
    """The first candidate naming an existing regular file, or "".

    Blocking (``stat``): call it off the event loop. A directory, a FIFO or
    a broken link never qualifies.

    Args:
        candidates: Absolute paths, in preference order.

    Returns:
        The first qualifying path, or "".
    """
    for candidate in candidates:
        try:
            path = validate_browsing_path(candidate)
            if stat.S_ISREG(os.stat(path).st_mode):
                return str(path)
        except (OSError, ValueError):
            continue
    return ""


def reveal_in_file_manager(path: Path) -> bool:
    """Ask the host file manager to select ``path``.

    Args:
        path: An absolute path the caller already checked.

    Returns:
        False when this host has no reveal command or it reported failure.

    Raises:
        ValueError: ``validate_browsing_path`` refused the path (relative,
            or carrying a NUL).
    """
    path = validate_browsing_path(path)
    if sys.platform == "win32":
        explorer = Path(os.environ.get("SystemRoot", "C:/Windows")) / "explorer.exe"
        subprocess.Popen(
            [str(explorer), "/select,", str(path)],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
    elif sys.platform == "darwin":
        subprocess.Popen(
            ["/usr/bin/open", "-R", str(path)],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
    elif sys.platform.startswith("linux") and (gdbus := shutil.which("gdbus")):
        return (
            subprocess.run(
                [
                    gdbus,
                    "call",
                    "--session",
                    "--dest",
                    "org.freedesktop.FileManager1",
                    "--object-path",
                    "/org/freedesktop/FileManager1",
                    "--method",
                    "org.freedesktop.FileManager1.ShowItems",
                    f"['{path.as_uri()}']",
                    "",
                ],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                timeout=5,
                check=False,
            ).returncode
            == 0
        )
    else:
        return False
    return True
